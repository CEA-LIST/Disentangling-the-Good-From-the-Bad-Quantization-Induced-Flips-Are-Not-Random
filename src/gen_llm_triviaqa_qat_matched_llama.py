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

"""Matched-accuracy LLM QAT on TriviaQA — Llama-3.2-3B-Instruct W8A8.

Same recipe as `gen_llm_triviaqa_qat_matched.py` (Qwen2.5-1.5B), swapped to Llama:
  * W8 per-channel symmetric, A8 per-token DYNAMIC asymmetric (fp32 inside _q_a)
  * QAT: 100 steps pure CE next-token LM on wikitext-2-raw-v1 (no distill, no proxy)
  * Chat-template prompt because this is an Instruct model

Outputs npz schema-compatible with `llm_qwen1.5b_triviaqa_qat_matched_w8a8.npz`.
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

MODEL_ID = "unsloth/Llama-3.2-3B-Instruct"
W_BITS = 8
A_BITS = 8

N_VAL  = 1500
MAX_NEW = 32
EVAL_BATCH_FP = 8
EVAL_BATCH_FQ = 8

QAT_STEPS = 100
QAT_LR    = 1e-6
QAT_BATCH = 1
QAT_GA    = 4
QAT_SEQ   = 256
GRAD_CLIP = 1.0

OUT_NPZ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'llm_llama3b_triviaqa_qat_matched_w8a8.npz')

USER_TEMPLATE = "Answer the following trivia question with a short phrase only — no explanation.\n\nQuestion: {q}"


# =====================================================================
# Fake-quant: per-channel sym W8, per-token dynamic asym A8 (fp32 internally)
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


def build_prompt(tok, question):
    msgs = [{"role": "user", "content": USER_TEMPLATE.format(q=question)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def batched_generate(model, tok, questions, batch_size, tag="gen"):
    """Batched greedy generation w/ left-padding. Returns preds, mean_conf, min_conf, last_hidden per question."""
    prompts = [build_prompt(tok, q) for q in questions]
    preds, mean_c, min_c, hids = [], [], [], []
    H_DIM = model.config.hidden_size
    pad_id = tok.pad_token_id
    eos_ids = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.update(tok.eos_token_id)
        else:
            eos_ids.add(tok.eos_token_id)
    eot = tok.convert_tokens_to_ids('<|eot_id|>')
    if eot is not None and eot != tok.unk_token_id:
        eos_ids.add(eot)

    prev_side = tok.padding_side
    tok.padding_side = 'left'

    for i in tqdm(range(0, len(prompts), batch_size), desc=tag):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors='pt', padding=True, truncation=True, max_length=1024)
        input_ids = enc.input_ids.to(DEVICE)
        attn = enc.attention_mask.to(DEVICE)
        T_in = input_ids.shape[1]
        out = model.generate(
            input_ids, attention_mask=attn,
            max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
            pad_token_id=pad_id,
            eos_token_id=list(eos_ids) if eos_ids else None,
            return_dict_in_generate=True, output_scores=True, output_hidden_states=True,
            temperature=1.0)
        new_ids = out.sequences[:, T_in:]
        scores = torch.stack(out.scores, dim=0)
        probs = F.softmax(scores, dim=-1)
        chosen = probs.gather(-1, new_ids.t().unsqueeze(-1)).squeeze(-1).t()
        chosen_np = chosen.float().cpu().numpy()
        # Last-token hidden at decision step (step 0, last layer, last position)
        try:
            h0 = out.hidden_states[0][-1]   # (B, T_in, D)
            last_h = h0[:, -1, :].float().cpu().numpy()
        except Exception:
            last_h = np.zeros((new_ids.shape[0], H_DIM), dtype=np.float32)
        for b in range(new_ids.shape[0]):
            ids_b = new_ids[b].tolist()
            k = len(ids_b)
            for j, t in enumerate(ids_b):
                if t in eos_ids:
                    k = j; break
            if k == 0:
                preds.append(""); mean_c.append(0.0); min_c.append(0.0)
                hids.append(last_h[b])
                continue
            text = tok.decode(ids_b[:k], skip_special_tokens=True)
            text = text.split('\n')[0].strip()
            text = re.split(r'(?<=[.!?])\s', text)[0].strip()
            cb = chosen_np[b, :k]
            preds.append(text); mean_c.append(float(cb.mean())); min_c.append(float(cb.min()))
            hids.append(last_h[b])

    tok.padding_side = prev_side
    return preds, mean_c, min_c, np.stack(hids).astype(np.float32)


def eval_em(model, tok, questions, aliases_list, tag, batch_size):
    preds, mc, mn, hids = batched_generate(model, tok, questions, batch_size=batch_size, tag=tag)
    correct = np.array([match_any(p, a) for p, a in zip(preds, aliases_list)])
    return preds, mc, mn, correct, hids


# =====================================================================
# QAT data: wikitext-2-raw-v1 train, packed into fixed-length chunks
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

    print(f"[*] Loading {MODEL_ID} FP16 (teacher pass)")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    model.eval()
    t_preds, t_mean_c, t_min_c, t_correct, t_hidden = eval_em(model, tok, val_q, val_aliases, "teacher", EVAL_BATCH_FP)
    teacher_em = float(t_correct.mean())
    print(f"  teacher EM: {100*teacher_em:.2f}%   [{time.time()-t0:.1f}s]")
    torch.cuda.empty_cache()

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

    if args.skip_qat:
        print(f"[*] --skip-qat → PTQ-only result is the matched-acc student")
        s_preds, s_mean_c, s_min_c, s_correct, s_hidden = eval_em(model, tok, val_q, val_aliases, "PTQ-final", EVAL_BATCH_FQ)
        student_em = float(s_correct.mean())
        print(f"  PTQ student EM: {100*student_em:.2f}%  Δ={100*(student_em-teacher_em):+.2f}pp")
        losses = []
        dis = np.array([normalize(a) != normalize(b) for a, b in zip(t_preds, s_preds)])
        IC = (~t_correct) & s_correct
        CI = t_correct & (~s_correct)
        print(f"  flips: dis={int(dis.sum())} IC={int(IC.sum())} CI={int(CI.sum())} flip(CI|IC)={int((IC|CI).sum())}")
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
            teacher_em=teacher_em, student_em=student_em, ptq_em=student_em,
        )
        print(f"[*] Saved {OUT_NPZ}")
        return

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

    # gradient checkpointing to fit 3B fp32 trainable weights on 24GB
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if hasattr(model, 'config'):
            model.config.use_cache = False
        print(f"    gradient checkpointing enabled")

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

    print(f"[*] Eval QAT student on TriviaQA val")
    t0 = time.time()
    set_mode(model, "quantize")
    s_preds, s_mean_c, s_min_c, s_correct, s_hidden = eval_em(model, tok, val_q, val_aliases, "QAT-eval", EVAL_BATCH_FQ)
    student_em = float(s_correct.mean())
    print(f"  QAT student EM: {100*student_em:.2f}%  "
          f"Δ={100*(student_em-teacher_em):+.2f}pp   [{time.time()-t0:.1f}s]")

    dis = np.array([normalize(a) != normalize(b) for a, b in zip(t_preds, s_preds)])
    IC = (~t_correct) & s_correct
    CI = t_correct & (~s_correct)
    print(f"  flips: dis={int(dis.sum())} IC={int(IC.sum())} CI={int(CI.sum())} "
          f"flip(CI|IC)={int((IC|CI).sum())}")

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
    p.add_argument('--eval-ptq-first', action='store_true', default=False)
    p.add_argument('--skip-qat', action='store_true', default=False,
                   help="Skip QAT loop (use when PTQ-only is already matched-acc)")
    p.add_argument('--smoke', action='store_true')
    main(p.parse_args())
