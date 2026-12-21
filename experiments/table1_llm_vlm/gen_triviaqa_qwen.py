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
"""Matched-accuracy LLM QAT on TriviaQA — Qwen2.5-1.5B (base) W8A8.

Recipe (super-light, no distillation, no proxy adaptation):
  * W8 per-channel symmetric (static, derived from weights)
  * A8 per-token DYNAMIC asymmetric (computed at runtime)
  * QAT = pure CE next-token LM loss on a generic pretraining-style corpus
    (wikitext-2-raw-v1) — same loss style the model was originally trained
    with. NO distillation. NO TriviaQA-train (no proxy adaptation).
  * ~100 steps, LR 1e-6 — just enough to nudge fake-quant rounding.

Speed: batched generation (EVAL_BATCH) + batched QAT (QAT_BATCH).

Outputs npz schema-compatible with `llm_qwen1.5b_triviaqa_flips.npz`.
"""
import os, re, string, time, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm

DEVICE = 'cuda:0'
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-1.5B"
W_BITS = 8
A_BITS = 8

N_VAL  = int(os.environ.get('N_VAL', 1500))
MAX_NEW = 32
EVAL_BATCH_FP = 16
EVAL_BATCH_FQ = 16

# Super-light QAT
QAT_STEPS = 100
QAT_LR    = 1e-6
QAT_BATCH = 4
QAT_GA    = 1
QAT_SEQ   = 512
GRAD_CLIP = 1.0

OUT_NPZ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'llm_qwen1.5b_triviaqa_qat_matched_w8a8.npz')

PROMPT = "Answer the following trivia question with a short phrase.\n\nQuestion: {q}\nAnswer:"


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
        # fp32 arithmetic: fp16 division by a small per-token range can overflow
        # when computing a_min/scale (zp) or x/scale, producing inf/nan that
        # propagate through residuals in batched/left-padded inputs.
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


def replace_linears(module, skip_substr=('lm_head', 'embed_tokens', 'norm')):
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
    rec(module)


def set_mode(model, mode):
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            m.mode = mode


# =====================================================================
# EM scoring
# =====================================================================
def normalize(s):
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def match_any(pred, aliases):
    p = normalize(pred)
    for a in aliases:
        na = normalize(a)
        if not na: continue
        if p == na or (na in p) or (p in na and len(p) > 2):
            return True
    return False


@torch.no_grad()
def batched_generate(model, tok, questions, batch_size, tag="gen"):
    """Batched greedy generation w/ left-padding. Returns preds, mean_conf, min_conf per question."""
    prompts = [PROMPT.format(q=q) for q in questions]
    preds, mean_c, min_c, hids = [], [], [], []
    H_DIM = model.config.hidden_size
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    # ensure left padding for causal-LM batched generation
    prev_side = tok.padding_side
    tok.padding_side = 'left'

    for i in tqdm(range(0, len(prompts), batch_size), desc=tag):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=512)
        input_ids = enc.input_ids.to(DEVICE)
        attn = enc.attention_mask.to(DEVICE)
        T_in = input_ids.shape[1]
        out = model.generate(
            input_ids, attention_mask=attn,
            max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
            pad_token_id=pad_id,
            return_dict_in_generate=True, output_scores=True, output_hidden_states=True, temperature=1.0)
        new_ids = out.sequences[:, T_in:]                         # (B, MAX_NEW)
        # out.scores: tuple of MAX_NEW tensors, each (B, V). stack -> (MAX_NEW, B, V)
        scores = torch.stack(out.scores, dim=0)                   # (MAX_NEW, B, V)
        probs = F.softmax(scores, dim=-1)                         # (MAX_NEW, B, V)
        # gather chosen-token probs: (MAX_NEW, B)
        chosen = probs.gather(-1, new_ids.t().unsqueeze(-1)).squeeze(-1).t()  # (B, MAX_NEW)
        chosen_np = chosen.float().cpu().numpy()
        # Last-token hidden at decision step (step 0, last layer, last position)
        try:
            h0 = out.hidden_states[0][-1]   # (B, T_in, D)
            last_h = h0[:, -1, :].float().cpu().numpy()
        except Exception:
            last_h = np.zeros((new_ids.shape[0], H_DIM), dtype=np.float32)
        for b in range(new_ids.shape[0]):
            ids_b = new_ids[b].tolist()
            # truncate at first eos_id occurrence (gen used eos as pad)
            try:
                k = ids_b.index(eos_id)
            except ValueError:
                k = len(ids_b)
            if k == 0:
                preds.append("")
                mean_c.append(0.0); min_c.append(0.0)
                hids.append(last_h[b])
                continue
            text = tok.decode(ids_b[:k], skip_special_tokens=True)
            text = text.split('\n')[0].strip()
            text = re.split(r'(?<=[.!?])\s', text)[0].strip()
            cb = chosen_np[b, :k]
            preds.append(text)
            mean_c.append(float(cb.mean()))
            min_c.append(float(cb.min()))
            hids.append(last_h[b])

    tok.padding_side = prev_side
    return preds, mean_c, min_c, np.stack(hids).astype(np.float32)


def eval_em(model, tok, questions, aliases_list, tag, batch_size):
    preds, mc, mn, hids = batched_generate(model, tok, questions, batch_size=batch_size, tag=tag)
    correct = np.array([match_any(p, a) for p, a in zip(preds, aliases_list)])
    return preds, mc, mn, correct, hids


# =====================================================================
# QAT training data: wikitext-2-raw-v1 train, packed into fixed-length chunks
# =====================================================================
def build_lm_chunks(tok, texts, seq_len=QAT_SEQ, n_chunks=2000):
    big = "\n\n".join(t for t in texts if t and t.strip())
    ids = tok(big, add_special_tokens=False).input_ids
    chunks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        chunks.append(ids[i:i + seq_len])
        if len(chunks) >= n_chunks:
            break
    return chunks


# =====================================================================
# Main
# =====================================================================
def main(args):
    global N_VAL, QAT_STEPS
    if args.smoke:
        N_VAL = 32; QAT_STEPS = 8
        print(f"[SMOKE MODE] N_VAL={N_VAL} QAT_STEPS={QAT_STEPS}")
    if os.path.exists(OUT_NPZ) and not args.overwrite and not args.smoke:
        print(f"[cached] {OUT_NPZ} — pass --overwrite to redo")
        return

    print(f"[*] Loading TriviaQA rc.nocontext")
    ds_val = load_dataset('trivia_qa', 'rc.nocontext', split='validation', trust_remote_code=True)

    val_q, val_aliases = [], []
    for ex in ds_val:
        aliases = ex['answer']['normalized_aliases'] + ex['answer'].get('aliases', [])
        if not aliases or not ex['answer']['value']:
            continue
        aliases = list(aliases) + [ex['answer']['value']]
        val_q.append(ex['question']); val_aliases.append(aliases)
        if len(val_q) >= N_VAL: break
    print(f"  val items: {len(val_q)}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    # ---------------- FP16 teacher pass ----------------
    print(f"[*] Loading {MODEL_ID} FP16 (teacher pass)")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    model.eval()
    t_preds, t_mean_c, t_min_c, t_correct, t_hidden = eval_em(model, tok, val_q, val_aliases, "teacher", EVAL_BATCH_FP)
    teacher_em = float(t_correct.mean())
    print(f"  teacher EM: {100*teacher_em:.2f}%   [{time.time()-t0:.1f}s]")
    torch.cuda.empty_cache()

    # ---------------- Wrap with fake-quant for student ----------------
    print(f"[*] Wrapping student with FakeQuant W8A8 (per-ch sym W, per-token dyn A)")
    replace_linears(model)
    model = model.to(DEVICE).to(torch.float16)
    model.eval()

    if args.eval_ptq_first:
        t0 = time.time()
        set_mode(model, "quantize")
        s_preds_p, s_mc_p, s_mn_p, s_corr_p, _ = eval_em(model, tok, val_q, val_aliases, "PTQ-eval", EVAL_BATCH_FQ)
        ptq_em = float(s_corr_p.mean())
        print(f"  PTQ-only EM: {100*ptq_em:.2f}%  Δ={100*(ptq_em-teacher_em):+.2f}pp   [{time.time()-t0:.1f}s]")
        del s_preds_p, s_mc_p, s_mn_p, s_corr_p
        torch.cuda.empty_cache()
    else:
        ptq_em = float('nan')

    # ---------------- QAT: super-light pure CE LM on wikitext-2 ----------------
    print(f"[*] QAT: {QAT_STEPS} steps  LR={QAT_LR}  batch={QAT_BATCH}  ga={QAT_GA}  seq={QAT_SEQ}")
    print(f"    corpus: wikitext-2-raw-v1 train  loss: pure CE next-token (NO distillation)")
    set_mode(model, "quantize")

    ds_train = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    chunks = build_lm_chunks(tok, ds_train['text'], seq_len=QAT_SEQ, n_chunks=2000)
    print(f"    LM chunks built: {len(chunks)} × {QAT_SEQ} tok")

    for p in model.parameters(): p.requires_grad_(False)
    qat_params = []
    for m in model.modules():
        if isinstance(m, FakeQuantLinear):
            m.weight.requires_grad_(True)
            qat_params.append(m.weight)
    print(f"    trainable param tensors: {len(qat_params)}")

    for p in qat_params:
        p.data = p.data.float()
    torch.cuda.empty_cache()

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(qat_params, lr=QAT_LR, betas=(0.9, 0.95), weight_decay=0.0)
        print(f"    using bnb.PagedAdamW8bit")
    except Exception as e:
        print(f"    bnb unavailable ({e}); falling back to torch AdamW")
        opt = torch.optim.AdamW(qat_params, lr=QAT_LR, betas=(0.9, 0.95), weight_decay=0.0)

    warmup = max(5, QAT_STEPS // 20)
    def lr_at(step):
        if step < warmup: return step / max(1, warmup)
        prog = (step - warmup) / max(1, QAT_STEPS - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler('cuda')

    model.eval()
    rng = np.random.default_rng(0)
    losses = []
    t0 = time.time()
    for step in range(QAT_STEPS):
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        for ga in range(QAT_GA):
            idx = rng.integers(0, len(chunks), QAT_BATCH)
            batch = [chunks[i] for i in idx]
            inp = torch.tensor(batch, dtype=torch.long, device=DEVICE)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = model(inp).logits.float()
            ce = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                inp[:, 1:].reshape(-1),
                reduction='mean')
            loss = ce / QAT_GA
            scaler.scale(loss).backward()
            ce_acc += float(ce.detach().cpu()) / QAT_GA
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(qat_params, GRAD_CLIP)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(ce_acc)
        if step % 10 == 0 or step == QAT_STEPS - 1:
            elapsed = time.time() - t0
            print(f"  step {step:3d}  CE={ce_acc:.4f}  "
                  f"lr={opt.param_groups[0]['lr']:.2e}  elapsed={elapsed:.0f}s")
    print(f"  QAT done in {time.time()-t0:.1f}s")

    for p in qat_params:
        p.data = p.data.half()
    model.eval()
    torch.cuda.empty_cache()

    # ---------------- Eval QAT student ----------------
    print(f"[*] Eval QAT student on TriviaQA val")
    t0 = time.time()
    set_mode(model, "quantize")
    s_preds, s_mean_c, s_min_c, s_correct, s_hidden = eval_em(model, tok, val_q, val_aliases, "QAT-eval", EVAL_BATCH_FQ)
    student_em = float(s_correct.mean())
    print(f"  QAT student EM: {100*student_em:.2f}%  "
          f"Δ={100*(student_em-teacher_em):+.2f}pp   [{time.time()-t0:.1f}s]")

    # ---------------- Flip analysis ----------------
    dis = np.array([normalize(a) != normalize(b) for a, b in zip(t_preds, s_preds)])
    IC = (~t_correct) & s_correct
    CI = t_correct & (~s_correct)
    print(f"  flips: dis={int(dis.sum())} IC={int(IC.sum())} CI={int(CI.sum())} "
          f"flip(CI|IC)={int((IC|CI).sum())}")

    # ---------------- Save ----------------
    np.savez_compressed(
        OUT_NPZ,
        questions=np.array(val_q, dtype=object),
        aliases=np.array(val_aliases, dtype=object),
        t_preds=np.array(t_preds, dtype=object),
        s_preds=np.array(s_preds, dtype=object),
        t_correct=t_correct, s_correct=s_correct,
        dis=dis,
        t_mean_conf=np.array(t_mean_c, dtype=np.float32),
        t_min_conf=np.array(t_min_c, dtype=np.float32),
        s_mean_conf=np.array(s_mean_c, dtype=np.float32),
        s_min_conf=np.array(s_min_c, dtype=np.float32),
        t_hidden=t_hidden, s_hidden=s_hidden,
        train_losses=np.array(losses, dtype=np.float32),
        teacher_em=teacher_em, student_em=student_em, ptq_em=ptq_em,
    )
    print(f"[*] Saved {OUT_NPZ}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--eval-ptq-first', action='store_true', default=False,
                   help="Also evaluate PTQ-only baseline (off by default for speed)")
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
