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

"""Table 1, Gen-VLM and LLM rows (Dis AUC T1 / T2 / T3, mean +- sd over the configurations of each family).
Cells (W8A8 fake quantization + the 100-step wikitext-2 QAT; generators in ../experiments/table1_llm_vlm/):
  LLMs      Qwen2.5-1.5B ARC, Llama-3.2-3B ARC (4 choices), Qwen2.5-1.5B TriviaQA (open-ended)
  Gen VLMs  LLaVA-1.5-7B AI2D (4 choices), Qwen2.5-VL-3B OK-VQA (open-ended)
Each family is scored with two feature sets, one per row (never mixed within a row):
  spectral  the per-configuration evaluators of the paper: multiple choice -> src/eval_teaser_recipe_llm.py, open-ended ->
            src/eval_teaser_recipe_open.py on the first answer token.  The open-ended cells store the hidden state after the final
            norm (the last entry of generate's hidden_states), so it is read through the head as stored, without a second norm.
  extended  score_bank.py on the cells written by make_bank_cells.py.  Multiple choice: row-centred log letter probabilities (same
            softmax, linear in the hidden state).  Open-ended: the first-token logits restricted to every token that is the top-1 or
            top-2 first token of either model on some item; IC / CI = the answer-level exact-match flips (as for the spectral
            evaluator), so flips whose first token is unchanged are kept.
Table 1 prints, per family, the row with the higher T1 mean (ties: T3).
Usage: python families_llm_vlm.py <cell dir> <lm_head cache dir> <work dir>   (writes <work dir>/families_llm_vlm.json)"""
import contextlib, io, json, os, subprocess, sys, tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src')); sys.path.insert(0, HERE)
os.environ.setdefault('HEAD', 'max')
import eval_teaser_recipe_llm as L                                          # noqa: E402
import eval_teaser_recipe_open as O                                         # noqa: E402
import score_bank as SB                                                     # noqa: E402

D, HEADS, WORK = sys.argv[1:4]
RAW, BANK, OUT = (os.path.join(WORK, s) for s in ('raw', 'bank', 'scores'))
for p in (RAW, BANK, OUT): os.makedirs(p, exist_ok=True)
FAMILIES = {'LLMs': [('llm_qwen15b_arcmixed_qat_matched_w8a8.npz', None),
                     ('llm_llama3b_arcmixed_qat_matched_w8a8.npz', None),
                     ('llm_qwen1.5b_triviaqa_qat_matched_w8a8.npz', 'qwen25_1p5b_base_lm_head_norm.npz')],
            'Gen VLMs': [('lvlm_llava15_7b_ai2d_qat_matched_w8a8.npz', None),
                         ('vlm_qwen25vl_3b_okvqa_qat_matched_w8a8.npz', 'qwen25vl_3b_lm_head_norm.npz')]}
TIERS = ('T1', 'T2', 'T3')
DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
O.rms_norm = lambda x, gamma, eps: x                                        # open-ended cells store the post-norm state


def spectral(fn, head):
    path = os.path.join(D, fn); res = {}
    for tier in TIERS:
        with contextlib.redirect_stdout(io.StringIO()):
            if head:
                r = O.run(path, os.path.join(HEADS, head), mode='auto', cell_kind='llm', tier=tier)
            else:
                tmpd = tempfile.mkdtemp(); disp = os.path.join(tmpd, fn)
                np.savez(disp, **L.adapt_npz(path))
                try:
                    r = L.run(disp, use_preproj=False, tier=tier)
                finally:
                    os.unlink(disp); os.rmdir(tmpd)
        res[tier] = float(r['auc_best'])
    return res


def write_raw(fn, F_b, F_q, L_b, L_q, b, q, t, **extra):
    np.savez(os.path.join(RAW, fn), F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32), L_b=L_b.astype(np.float32),
             L_q=L_q.astype(np.float32), b_preds=b.astype(np.int64), q_preds=q.astype(np.int64), targets=t.astype(np.int64), **extra)


@torch.no_grad()
def raw_open(fn, head):
    z = np.load(os.path.join(D, fn), allow_pickle=True); h = np.load(os.path.join(HEADS, head), allow_pickle=True)
    W = torch.from_numpy(h['lm_head'][:].astype(np.float32)).to(DEV)
    Hb, Hq = (torch.from_numpy(z[k].astype(np.float32)).to(DEV) for k in ('t_hidden', 's_hidden'))
    top2 = lambda H: torch.cat([(H[i:i + 512] @ W.T).topk(2, -1).indices for i in range(0, len(H), 512)])
    Tb, Tq = top2(Hb), top2(Hq)
    S = torch.unique(torch.cat([Tb.flatten(), Tq.flatten()])); pos = {int(v): k for k, v in enumerate(S.tolist())}
    Lb, Lq = (Hb @ W[S].T).cpu().numpy(), (Hq @ W[S].T).cpu().numpy()
    b = np.array([pos[int(v)] for v in Tb[:, 0].tolist()]); q = np.array([pos[int(v)] for v in Tq[:, 0].tolist()])
    tc, sc = z['t_correct'].astype(bool), z['s_correct'].astype(bool)
    write_raw(fn, Hb.cpu().numpy(), Hq.cpu().numpy(), Lb, Lq, b, q, np.where(tc, b, np.where(sc, q, -1)), t_correct=tc, s_correct=sc)


def raw_mcqa(fn):
    a = L.adapt_npz(os.path.join(D, fn)); c = lambda X: X - X.mean(1, keepdims=True)
    write_raw(fn, a['F_b'], a['F_q'], c(a['L_b']), c(a['L_q']), a['b_preds'], a['q_preds'], a['targets'])


def extended(fn):
    d = SB.load(os.path.join(BANK, fn)); r = np.load(os.path.join(RAW, fn))
    if 't_correct' in r.files:                                              # open-ended: answer-level exact-match flips
        tc, sc = r['t_correct'].astype(bool), r['s_correct'].astype(bool)
        ci = tc & ~sc; m = ci | (~tc & sc); y = ci[m].astype(int)
        blk = SB.H.make_blocks(d, set(SB.ALL7))
        t1 = np.hstack([blk['conf_q'], blk['spectral'], SB.bank_mq_only.build(d)])
        banks = {'T1b': t1, 'T2b': np.hstack([t1, blk['vb']]),
                 'T3b': np.hstack([blk[k] for k in SB.ALL7] + [SB.bank_prototypes.build(d), SB.bank_emergence.build(d)])}
        banks = {k: np.nan_to_num(np.asarray(X, np.float32)[m], nan=0., posinf=0., neginf=0.) for k, X in banks.items()}
    else:
        banks, y, _ = SB.cell_banks(d, fn)
    sd = SB.seeds_for(len(y))
    return {k[:2]: max(float(np.mean([SB.cv(X, y, d['C'], s) for s in sd])), float(np.mean([SB.cv(X, y, d['C'], s, 'lr') for s in sd])))
            for k, X in banks.items()}


for fam in FAMILIES.values():
    for fn, head in fam:
        if not os.path.exists(os.path.join(RAW, fn)):
            raw_open(fn, head) if head else raw_mcqa(fn)
cells = [fn for fam in FAMILIES.values() for fn, _ in fam]
subprocess.run([sys.executable, os.path.join(HERE, 'make_bank_cells.py'), BANK] + [os.path.join(RAW, f) for f in cells], check=True)

result = {}
for fam, members in FAMILIES.items():
    per = {}
    for fn, head in members:
        dst = os.path.join(OUT, fn[:-4] + '.json')
        if not os.path.exists(dst):
            json.dump({'spectral': spectral(fn, head), 'extended': extended(fn)}, open(dst, 'w'), indent=1)
        per[fn] = json.load(open(dst))
    rows = {}
    for fs in ('spectral', 'extended'):
        V = np.array([[per[fn][fs][t] for t in TIERS] for fn, _ in members])
        rows[fs] = dict(mean=V.mean(0).tolist(), sd=V.std(0, ddof=1).tolist(), cells=V.tolist())
        print(f'{fam:8s} {fs:8s} ' + '  '.join('/'.join(f'{x:.3f}' for x in v) for v in V) + '   row ' +
              ' / '.join(f'{m:.3f}' for m in V.mean(0)) + '   sd ' + ' / '.join(f'{s:.2f}' for s in V.std(0, ddof=1)), flush=True)
    sel = max(rows, key=lambda k: (rows[k]['mean'][0], rows[k]['mean'][2]))
    result[fam] = dict(selected=sel, n=len(members), rows=rows, cells=[fn for fn, _ in members])
    print(f'{fam:8s} Table 1 row: {sel}', flush=True)
json.dump(result, open(os.path.join(WORK, 'families_llm_vlm.json'), 'w'), indent=1)
