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
"""Matched-acc AI2D on LLaVA-1.5-7B, W8A8 fake-quant.

AI2D = "ARC for VLMs" — image-grounded 4-way diagram MCQA from AI2 (same lab as ARC).
3088 test samples, all with images, all 4-choice. Cleaner than ScienceQA mixed-choice for
the canonical 4-way letter pipeline.

Same recipe as `gen_lvlm_llava_scienceqa_qat_matched.py`:
  * W8 per-channel sym + A8 per-token DYNAMIC asym fake-quant
  * Skip vision tower / multi_modal_projector / lm_head / embed / norm
  * PTQ-only
  * TWO-PHASE (PHASE=teacher then PHASE=student) to dodge load-time OOM peak on 24GB
"""
import os, sys, time, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, LlavaForConditionalGeneration
from datasets import load_dataset
from tqdm import tqdm

DEVICE = 'cuda:0'
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
W_BITS, A_BITS = int(os.environ.get('W_BITS', 8)), int(os.environ.get('A_BITS', 8))
N_QS = int(os.environ.get('N_QS', 3088))
BATCH = int(os.environ.get('BATCH', 4))
PHASE = os.environ.get('PHASE', 'all')  # 'teacher', 'student', 'all'

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
OUT_NPZ = os.path.join(DATA_DIR, 'lvlm_llava15_7b_ai2d_qat_matched_w8a8.npz')
TEACHER_TMP_NPZ = os.path.join(DATA_DIR, 'lvlm_llava15_7b_ai2d_teacher_tmp.npz')

LETTERS = ['A', 'B', 'C', 'D']


# ===== fake-quant =====
class FakeQuantLinear(nn.Module):
    def __init__(self, lin, w_bits=W_BITS, a_bits=A_BITS):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.clone())
        self.w_qmax = 2**(w_bits-1) - 1; self.w_qmin = -(2**(w_bits-1))
        self.a_qmax = 2**a_bits - 1; self.a_qmin = 0

    def _q_w(self, w):
        with torch.no_grad():
            s = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / self.w_qmax
        s = s.to(w.dtype)
        wq = torch.round(w / s).clamp(self.w_qmin, self.w_qmax)
        return w + (wq * s - w).detach()

    def _q_a(self, x):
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


def replace_decoder_linears(model):
    target = None
    for path in ['language_model.model', 'model.language_model', 'language_model']:
        cur = model
        try:
            for p in path.split('.'):
                cur = getattr(cur, p)
            target = cur; print(f"  decoder root: {path} -> {type(cur).__name__}")
            break
        except AttributeError:
            continue
    if target is None:
        raise RuntimeError("could not find LLaVA language_model decoder")
    skip = ('lm_head', 'embed_tokens', 'norm')
    n = 0
    def rec(m, prefix=""):
        nonlocal n
        for name, child in list(m.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if any(s in full for s in skip):
                rec(child, full); continue
            if isinstance(child, nn.Linear):
                fq = FakeQuantLinear(child).to(child.weight.device).to(child.weight.dtype)
                setattr(m, name, fq); n += 1
            else:
                rec(child, full)
    rec(target)
    return n


def get_letter_ids(tok):
    ids = []
    for L in LETTERS:
        tid = tok.encode(' ' + L, add_special_tokens=False)
        if len(tid) != 1:
            tid = tok.encode(L, add_special_tokens=False)
        ids.append(tid[0] if tid else 0)
    return ids


def build_prompt(q, options):
    opts = '\n'.join(f"{LETTERS[i]}. {c}" for i, c in enumerate(options))
    return (f"USER: <image>\nAnswer with just the letter.\n\nQuestion: {q}\n\nOptions:\n{opts}\n\n"
            f"Answer: ASSISTANT:")


@torch.no_grad()
def eval_pass(model, processor, examples, letter_ids, tag):
    tok = processor.tokenizer
    tok.padding_side = 'left'
    preds, correct = [], []
    probs_all, hid_all = [], []
    s_mean, s_min = [], []
    for i in tqdm(range(0, len(examples), BATCH), desc=tag):
        batch = examples[i:i+BATCH]
        prompts = [build_prompt(ex['question'], ex['options']) for ex in batch]
        images  = [ex['image'] for ex in batch]
        inputs = processor(images=images, text=prompts, return_tensors='pt', padding=True).to(DEVICE, torch.float16)
        inputs['input_ids']      = inputs['input_ids'].long()
        inputs['attention_mask'] = inputs['attention_mask'].long()
        out = model(**inputs, output_hidden_states=True)
        last_logits = out.logits[:, -1, :]
        letter_logits = last_logits[:, letter_ids]
        probs4 = torch.softmax(letter_logits, dim=-1)
        last_h = out.hidden_states[-1][:, -1, :].float().cpu().numpy()
        probs_np = probs4.float().cpu().numpy()
        for j, ex in enumerate(batch):
            pi = int(np.argmax(probs_np[j]))
            preds.append(LETTERS[pi])
            gt_letter = LETTERS[int(ex['answer'])]
            correct.append(int(LETTERS[pi] == gt_letter))
            p = probs_np[j]
            s_mean.append(float(p[pi]))
            sorted_p = np.sort(p)[::-1]
            s_min.append(float(sorted_p[0] - sorted_p[1]))
        probs_all.append(probs_np); hid_all.append(last_h)
    return dict(
        pred=np.array(preds, dtype=object),
        correct=np.array(correct).astype(bool),
        probs=np.concatenate(probs_all).astype(np.float32),
        hidden=np.concatenate(hid_all).astype(np.float32),
        s_mean=np.array(s_mean, dtype=np.float32),
        s_min=np.array(s_min, dtype=np.float32),
    )


def load_examples():
    print('loading AI2D test (lmms-lab/ai2d)...')
    ds = load_dataset('lmms-lab/ai2d', split='test', trust_remote_code=True)
    examples = []
    for ex in ds:
        try: ans = int(ex['answer'])
        except Exception: continue
        if ans < 0 or ans > 3: continue
        # options field may be a stringified list — try eval_safe
        opts = ex['options']
        if isinstance(opts, str):
            try:
                import ast
                opts = ast.literal_eval(opts)
            except Exception:
                opts = [opts]
        if not isinstance(opts, (list, tuple)) or len(opts) != 4: continue
        examples.append({
            'question': ex['question'], 'options': list(opts),
            'answer': ans, 'image': ex['image'].convert('RGB'),
        })
    rng = np.random.default_rng(SEED); rng.shuffle(examples)
    examples = examples[:N_QS]
    print(f'  N={len(examples)} (filtered to 4-choice with valid answer)')
    return examples


def main():
    print(f'phase={PHASE}  loading processor...')
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    letter_ids = get_letter_ids(processor.tokenizer)
    print(f'  letter token ids ({LETTERS}): {letter_ids}')

    examples = load_examples()

    if PHASE in ('teacher', 'all'):
        print('=== teacher FP16 ===')
        t0 = time.time()
        model_fp = LlavaForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float16).to(DEVICE).eval()
        fp = eval_pass(model_fp, processor, examples, letter_ids, 'FP16')
        print(f'  T_acc={100*fp["correct"].mean():.2f}%  ({time.time()-t0:.1f}s)')
        np.savez_compressed(
            TEACHER_TMP_NPZ,
            t_pred=fp['pred'], t_correct=fp['correct'],
            t_probs=fp['probs'], t_hidden=fp['hidden'],
            t_mean_conf=fp['s_mean'], t_min_conf=fp['s_min'],
        )
        print(f'  wrote teacher checkpoint -> {TEACHER_TMP_NPZ}')
        del model_fp, fp
        gc.collect(); torch.cuda.empty_cache()
        if PHASE == 'teacher': return

    if PHASE in ('student', 'all'):
        print('=== student W8A8 fake-quant on LM decoder ===')
        t0 = time.time()
        model_q = LlavaForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float16).to(DEVICE).eval()
        n_fq = replace_decoder_linears(model_q)
        print(f'  {n_fq} FakeQuantLinear layers in LM decoder')
        import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'deploy_cells')); import wikitext_qat as _wtq
        _wtq.qat(model_q, processor.tokenizer, FakeQuantLinear, DEVICE)
        q = eval_pass(model_q, processor, examples, letter_ids, 'W8A8')
        print(f'  S_acc={100*q["correct"].mean():.2f}%  ({time.time()-t0:.1f}s)')
        del model_q
        gc.collect(); torch.cuda.empty_cache()

        if not os.path.exists(TEACHER_TMP_NPZ):
            raise RuntimeError(f"teacher checkpoint missing: {TEACHER_TMP_NPZ}")
        tz = np.load(TEACHER_TMP_NPZ, allow_pickle=True)
        fp = {'pred': tz['t_pred'], 'correct': tz['t_correct'],
              'probs': tz['t_probs'], 'hidden': tz['t_hidden'],
              's_mean': tz['t_mean_conf'], 's_min': tz['t_min_conf']}
        print(f'  Δ={100*(q["correct"].mean()-fp["correct"].mean()):+.2f}pp')

        dis = fp['pred'] != q['pred']
        IC = dis & q['correct'] & (~fp['correct'])
        CI = dis & fp['correct'] & (~q['correct'])
        print(f'  flips={int(dis.sum())}  IC={int(IC.sum())}  CI={int(CI.sum())}')

        np.savez_compressed(
            OUT_NPZ,
            t_pred=fp['pred'], s_pred=q['pred'],
            t_correct=fp['correct'], s_correct=q['correct'],
            t_probs=fp['probs'], s_probs=q['probs'],
            t_hidden=fp['hidden'], s_hidden=q['hidden'],
            s_mean_conf=q['s_mean'], s_min_conf=q['s_min'],
            t_mean_conf=fp['s_mean'], t_min_conf=fp['s_min'],
        )
        print(f'  wrote {OUT_NPZ}')


if __name__ == '__main__':
    main()
