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
"""Matched-acc ARC (Easy + Challenge mixed) on Qwen2.5-1.5B-Instruct, W8A8 fake-quant.

Same recipe as gen_llm_arc_matched_llama.py — only MODEL_ID changes.
Smaller model is expected to give more student/teacher disagreement (more flips),
which lifts HGB-OOF combined Dis AUC out of small-N regime.

Saves npz with the eval_standalone_flip schema:
  t_pred, s_pred (letter), t_correct, s_correct
  t_probs, s_probs (B,4) over A/B/C/D
  t_hidden, s_hidden (B, H) last layer at last prompt position
  s_mean_conf / s_min_conf / t_mean_conf / t_min_conf
"""
import os, sys, time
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

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
W_BITS, A_BITS = 8, 8
N_QS = int(os.environ.get('N_QS', 3500))
BATCH = int(os.environ.get('BATCH', 16))

OUT_NPZ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data', 'llm_qwen15b_arcmixed_qat_matched_w8a8.npz')

USER_TEMPLATE = "Answer with just the letter.\n\nQuestion: {q}\n\nOptions:\n{opts}\n\nAnswer:"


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


# ===== prompt + scoring =====
def build_prompt(tok, q, choices_text, choices_label):
    opts = '\n'.join(f"{l}. {t}" for l, t in zip(choices_label, choices_text))
    msgs = [{"role": "user", "content": USER_TEMPLATE.format(q=q, opts=opts)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_letter_ids(tok):
    ids = []
    for L in ['A', 'B', 'C', 'D']:
        tid = tok.encode(' ' + L, add_special_tokens=False)
        if len(tid) != 1:
            tid = tok.encode(L, add_special_tokens=False)
        ids.append(tid[0] if tid else 0)
    return ids


@torch.no_grad()
def eval_pass(model, tok, examples, letter_ids, tag):
    L = ['A', 'B', 'C', 'D']
    tok.padding_side = 'left'
    preds, correct = [], []
    probs_all, hid_all = [], []
    s_mean, s_min = [], []
    for i in tqdm(range(0, len(examples), BATCH), desc=tag):
        batch = examples[i:i+BATCH]
        prompts = [build_prompt(tok, ex['question'], ex['choices']['text'], ex['choices']['label'])
                   for ex in batch]
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(DEVICE)
        out = model(**enc, output_hidden_states=True)
        last_logits = out.logits[:, -1, :]
        letter_logits = last_logits[:, letter_ids]
        probs = torch.softmax(letter_logits, dim=-1)
        last_h = out.hidden_states[-1][:, -1, :].float().cpu().numpy()
        probs_np = probs.float().cpu().numpy()
        for j, ex in enumerate(batch):
            pi = int(probs_np[j].argmax())
            preds.append(L[pi])
            correct.append(int(L[pi] == ex['answerKey']))
            p = probs_np[j]
            s_mean.append(float(p[pi]))
            sorted_p = np.sort(p)[::-1]
            s_min.append(float(sorted_p[0] - sorted_p[1]))  # margin top1-top2 (lower=less confident)
        probs_all.append(probs_np); hid_all.append(last_h)
    return dict(
        pred=np.array(preds, dtype=object),
        correct=np.array(correct).astype(bool),
        probs=np.concatenate(probs_all).astype(np.float32),
        hidden=np.concatenate(hid_all).astype(np.float32),
        s_mean=np.array(s_mean, dtype=np.float32),
        s_min=np.array(s_min, dtype=np.float32),
    )


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = get_letter_ids(tok)

    # Load mixed Easy + Challenge
    print('loading ARC-Easy + ARC-Challenge test...')
    de = load_dataset('ai2_arc', 'ARC-Easy', split=os.environ.get('ARC_SPLIT', 'test'), trust_remote_code=True)
    dc = load_dataset('ai2_arc', 'ARC-Challenge', split=os.environ.get('ARC_SPLIT', 'test'), trust_remote_code=True)
    examples = [ex for ex in de if len(ex['choices']['label']) == 4 and ex['answerKey'] in ['A','B','C','D']]
    examples += [ex for ex in dc if len(ex['choices']['label']) == 4 and ex['answerKey'] in ['A','B','C','D']]
    rng = np.random.default_rng(SEED)
    rng.shuffle(examples)
    examples = examples[:N_QS]
    print(f'  N={len(examples)}')

    print('=== teacher FP16 ===')
    t0 = time.time()
    model_fp = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(DEVICE).eval()
    fp = eval_pass(model_fp, tok, examples, letter_ids, 'FP16')
    print(f'  T_acc={100*fp["correct"].mean():.2f}%  ({time.time()-t0:.1f}s)')
    del model_fp; torch.cuda.empty_cache()

    print('=== student W8A8 fake-quant ===')
    t0 = time.time()
    model_q = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(DEVICE).eval()
    replace_linears(model_q.model)  # decoder only; lm_head stays fp16
    import sys as _sys, os as _os; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'deploy_cells')); import wikitext_qat as _wtq
    _wtq.qat(model_q, tok, FakeQuantLinear, DEVICE)
    n_fq = sum(1 for m in model_q.modules() if isinstance(m, FakeQuantLinear))
    print(f'  {n_fq} FakeQuantLinear layers')
    q = eval_pass(model_q, tok, examples, letter_ids, 'W8A8')
    print(f'  S_acc={100*q["correct"].mean():.2f}%  Δ={100*(q["correct"].mean()-fp["correct"].mean()):+.2f}pp  ({time.time()-t0:.1f}s)')
    del model_q; torch.cuda.empty_cache()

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
        s_mean_conf=q['s_mean'], s_min_conf=q['s_min'],  # eval_standalone_flip schema
        t_mean_conf=fp['s_mean'], t_min_conf=fp['s_min'],
    )
    print(f'  wrote {OUT_NPZ}')


if __name__ == '__main__':
    main()
