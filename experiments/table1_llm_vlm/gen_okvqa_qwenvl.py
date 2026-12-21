# Copyright (c) 2026 CEA (Commissariat à l'énergie atomique et aux énergies alternatives)
# Authors: Aymen Bouguerra, Fabio Arnez, Alexandra Gomez-Villa, Chokri Mraidha
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Table 1 cell generator: W8A8 fake quantization followed by the 100-step wikitext-2 QAT (see the README, Table 1).
"""Matched-accuracy VLM PTQ on OK-VQA — Qwen2.5-VL-3B-Instruct W8A8.

Same recipe philosophy as `gen_llm_triviaqa_qat_matched.py`:
  * Apply fake-quant ONLY to the language-model decoder linears (skip vision
    tower, projector, embed/lm_head, norms).
  * W8 per-channel symmetric, A8 per-token DYNAMIC asymmetric (fp32 inside _q_a)
  * PTQ-only (no QAT) — at this size we can't fit fp32 trainable weights;
    matched-acc is hit at PTQ alone with the per-token dynamic A scheme.

Open-ended VQA EM scoring against the 10 ground-truth answers (normalized).
Capture mean/min per-token chosen-prob during generation as Dis AUC features.

Outputs npz schema-compatible with the LLM TriviaQA matched-acc files.
"""
import os, re, string, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from datasets import load_dataset
from tqdm import tqdm

DEVICE = 'cuda:0'
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
W_BITS = 8
A_BITS = 8

N_VAL  = int(os.environ.get('N_VAL', 800))
MAX_NEW = 16
EVAL_BATCH = 1     # VLM batched generation has dynamic image-token counts; keep =1 for safety

OUT_NPZ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'vlm_qwen25vl_3b_okvqa_qat_matched_w8a8.npz')

USER_TEMPLATE = "Answer the question with a single word or short phrase only.\n\nQuestion: {q}"


# =====================================================================
# Fake-quant: per-channel sym W8, per-token dynamic asym A8
# =====================================================================
class FakeQuantLinear(nn.Module):
    def __init__(self, lin: nn.Linear, w_bits=W_BITS, a_bits=A_BITS):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.clone())
        self.w_qmax = 2 ** (w_bits - 1) - 1
        self.w_qmin = -(2 ** (w_bits - 1))
        self.a_qmax = 2 ** a_bits - 1
        self.a_qmin = 0
        self.mode = "quantize"

    def _q_w(self, w):
        with torch.no_grad():
            s = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / self.w_qmax
        s = s.to(w.dtype)
        wq = torch.round(w / s).clamp(self.w_qmin, self.w_qmax)
        return w + (wq * s - w).detach()

    def _q_a(self, x):
        if self.mode == "bypass":
            return x
        x_dtype = x.dtype
        x_f = x.float()
        with torch.no_grad():
            a_min = x_f.detach().amin(dim=-1, keepdim=True)
            a_max = x_f.detach().amax(dim=-1, keepdim=True)
            rng = (a_max - a_min).clamp_min(1e-6)
            scale = rng / (self.a_qmax - self.a_qmin)
            zp = torch.round(self.a_qmin - a_min / scale)
        q = torch.round(x_f / scale + zp).clamp(self.a_qmin, self.a_qmax)
        dq = ((q - zp) * scale).to(x_dtype)
        return x + (dq - x).detach()

    def forward(self, x):
        return F.linear(self._q_a(x), self._q_w(self.weight), self.bias)


def replace_linears_in_lm(model):
    """Replace Linear layers ONLY inside the language-model decoder.

    Skips vision tower, visual projector, embed_tokens, lm_head, norms.
    """
    skip_substr = ('lm_head', 'embed_tokens', 'norm', 'rotary_emb',
                   'visual', 'vision_tower', 'visual_proj', 'merger',
                   'patch_embed')

    def rec(m, prefix=""):
        for name, child in list(m.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if any(s in full for s in skip_substr):
                rec(child, full); continue
            if isinstance(child, nn.Linear):
                fq = FakeQuantLinear(child).to(child.weight.device).to(child.weight.dtype)
                setattr(m, name, fq)
            else:
                rec(child, full)
    rec(model)


def count_fakequant(model):
    return sum(1 for _ in model.modules() if isinstance(_, FakeQuantLinear))


def set_mode(model, mode):
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            m.mode = mode


# =====================================================================
# OK-VQA EM scoring
# =====================================================================
def normalize(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def vqa_match(pred, gt_answers):
    """OK-VQA-style: pred matches if normalize(pred) appears in normalize(gt) for ≥1 of the 10 gt."""
    p = normalize(pred)
    if not p: return False
    for a in gt_answers:
        na = normalize(a)
        if not na: continue
        if p == na or (p in na) or (na in p and len(na) > 1):
            return True
    return False


# =====================================================================
# Generation w/ per-token confidence capture
# =====================================================================
@torch.no_grad()
def vlm_generate(model, processor, image, question, max_new=MAX_NEW, hidden_dim=None):
    """Run greedy generation, return text + per-token chosen-prob + last-token hidden.

    Hidden state is captured at the last prompt position (decision state), pre-generation.
    """
    msgs = [{"role": "user",
             "content": [{"type": "image", "image": image},
                         {"type": "text", "text": USER_TEMPLATE.format(q=question)}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt',
                       padding=True, truncation=True).to(DEVICE)
    T_in = inputs.input_ids.shape[1]
    out = model.generate(
        **inputs,
        max_new_tokens=max_new, do_sample=False, num_beams=1,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        return_dict_in_generate=True, output_scores=True, output_hidden_states=True,
        temperature=1.0)
    new_ids = out.sequences[0, T_in:]                     # (T_new,)
    H_DIM = hidden_dim if hidden_dim else model.config.hidden_size
    if new_ids.numel() == 0:
        return "", 0.0, 0.0, np.zeros(H_DIM, np.float32)
    scores = torch.stack(out.scores, dim=0)              # (T_new, 1, V)
    probs = F.softmax(scores, dim=-1)
    chosen = probs[:, 0, :].gather(-1, new_ids.unsqueeze(-1)).squeeze(-1)
    chosen_np = chosen.float().cpu().numpy()
    # last-token hidden at the FIRST generation step (decision state)
    # out.hidden_states is a tuple over generation steps; each entry is tuple of (n_layers+1)
    # tensors of shape (B, T, D). Step-0 has T == prompt length.
    try:
        h0 = out.hidden_states[0][-1]   # last layer at step 0: (B, T_in, D)
        last_h = h0[0, -1, :].float().cpu().numpy()
    except Exception:
        last_h = np.zeros(H_DIM, np.float32)
    # truncate at eos
    eos_id = processor.tokenizer.eos_token_id
    ids_l = new_ids.tolist()
    try:
        k = ids_l.index(eos_id)
    except ValueError:
        k = len(ids_l)
    if k == 0:
        return "", 0.0, 0.0, last_h
    pred = processor.tokenizer.decode(ids_l[:k], skip_special_tokens=True)
    pred = pred.strip().split('\n')[0].strip()
    cb = chosen_np[:k]
    return pred, float(cb.mean()), float(cb.min()), last_h


def eval_vqa(model, processor, items, tag):
    preds, mc, mn, correct, hids = [], [], [], [], []
    H_DIM = model.config.hidden_size if hasattr(model.config, 'hidden_size') else 2048
    for ex in tqdm(items, desc=tag):
        try:
            p, m, n, h = vlm_generate(model, processor, ex['image'], ex['question'], hidden_dim=H_DIM)
        except Exception as e:
            print(f"\n  WARN: {e}")
            p, m, n, h = "", 0.0, 0.0, np.zeros(H_DIM, np.float32)
        preds.append(p); mc.append(m); mn.append(n); hids.append(h)
        correct.append(vqa_match(p, ex['answers']))
    return (preds, np.array(mc, np.float32), np.array(mn, np.float32),
            np.array(correct), np.stack(hids))


# =====================================================================
# Main
# =====================================================================
def main(args):
    global N_VAL
    if args.smoke:
        N_VAL = 16
        print(f"[SMOKE MODE] N_VAL={N_VAL}")
    if os.path.exists(OUT_NPZ) and not args.overwrite and not args.smoke:
        print(f"[cached] {OUT_NPZ} — pass --overwrite to redo")
        return

    print(f"[*] Loading OK-VQA val")
    ds = load_dataset('lmms-lab/OK-VQA', split='val2014', trust_remote_code=True)
    items = []
    for ex in ds:
        if not ex.get('image') or not ex.get('question') or not ex.get('answers'):
            continue
        items.append({'image': ex['image'].convert('RGB'),
                      'question': ex['question'],
                      'answers': list(ex['answers'])})
        if len(items) >= N_VAL: break
    print(f"  N items: {len(items)}")

    print(f"[*] Loading {MODEL_ID}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    model.eval()

    print(f"[*] Teacher pass (FP16)")
    t0 = time.time()
    t_preds, t_mc, t_mn, t_correct, t_hidden = eval_vqa(model, processor, items, "FP16")
    teacher_em = float(t_correct.mean())
    print(f"  teacher VQA-EM: {100*teacher_em:.2f}%   [{time.time()-t0:.1f}s]")

    print(f"[*] Wrapping LLM decoder linears with FakeQuant W8A8")
    replace_linears_in_lm(model)
    n_fq = count_fakequant(model)
    print(f"  FakeQuantLinear count: {n_fq}")
    model = model.to(DEVICE).to(torch.float16)
    model.eval()
    set_mode(model, "quantize")
    torch.cuda.empty_cache()
    import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'deploy_cells')); import wikitext_qat as _wtq
    _wtq.qat(model, processor.tokenizer, FakeQuantLinear, DEVICE)

    print(f"[*] Student pass (W8A8)")
    t0 = time.time()
    s_preds, s_mc, s_mn, s_correct, s_hidden = eval_vqa(model, processor, items, "W8A8")
    student_em = float(s_correct.mean())
    print(f"  student VQA-EM: {100*student_em:.2f}%  Δ={100*(student_em-teacher_em):+.2f}pp   [{time.time()-t0:.1f}s]")

    dis = np.array([normalize(a) != normalize(b) for a, b in zip(t_preds, s_preds)])
    IC = (~t_correct) & s_correct
    CI = t_correct & (~s_correct)
    print(f"  flips: dis={int(dis.sum())} IC={int(IC.sum())} CI={int(CI.sum())} flip(CI|IC)={int((IC|CI).sum())}")

    np.savez_compressed(
        OUT_NPZ,
        questions=np.array([it['question'] for it in items], dtype=object),
        aliases=np.array([it['answers'] for it in items], dtype=object),
        t_preds=np.array(t_preds, dtype=object),
        s_preds=np.array(s_preds, dtype=object),
        t_correct=t_correct, s_correct=s_correct,
        dis=dis,
        t_mean_conf=t_mc, t_min_conf=t_mn,
        s_mean_conf=s_mc, s_min_conf=s_mn,
        t_hidden=t_hidden.astype(np.float32),
        s_hidden=s_hidden.astype(np.float32),
        teacher_em=teacher_em, student_em=student_em, ptq_em=student_em,
    )
    print(f"[*] Saved {OUT_NPZ}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
