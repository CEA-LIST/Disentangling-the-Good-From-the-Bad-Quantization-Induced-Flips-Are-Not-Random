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

"""Upgraded feature bank (feature_bank/; paper appendix "Upgraded feature bank"), applied UNIFORMLY to any
cell with one fixed protocol, never selected per cell.

Tiers (features from model outputs only; targets are used solely to form the IC-vs-CI label):
  T1b = M_q only:  bank_blocks blocks conf_q + spectral  +  bank_mq_only (M_q-only SVD-emergence / prototype features)
  T2b = T1b + cached V_b block ('vb', bank_blocks tier T2)
  T3b = all bank_blocks blocks (conf_q, spectral, dual_logit, dual_proto, vb, ladder_pair, referee)
        + bank_prototypes (empirical prototypes) + bank_emergence (cross-basis emergence)
Head: class-count-adaptive (hc_modeling rule, C only): C >= 300 -> L1-logistic (C_reg .04), else HGB 400 / depth 6 / lr .05,
class-balanced, standardised on the training fold; stratified 5-fold OOF on the IC|CI flips; seeds 0-4 if n < 2000 else 0;
AUC reported as max(a, 1 - a).  HEAD=max (default, the paper's protocol): each tier takes the larger mean AUC of that head and
LR(C=0.1); HEAD=adaptive: the head alone.  Usage: python score_bank.py <cell.npz> [...] [--out DIR]   (one <cell>__s0.json per cell; run_pool.py-compatible)"""
import json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
BANK_PATH = os.environ.get('BANK_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'feature_bank'))
sys.path.insert(0, BANK_PATH)
import bank_blocks as H          # noqa: E402
import bank_mq_only, bank_prototypes, bank_emergence  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ALL7 = ['conf_q', 'spectral', 'dual_logit', 'dual_proto', 'vb', 'ladder_pair', 'referee']


def load(path):
    z = np.load(path, allow_pickle=True); d = {k: z[k] for k in z.files}
    for k in ('F_b', 'F_q', 'L_b', 'L_q'):
        d[k] = d[k].astype(np.float32)
    Tn = d['text_emb'].astype(np.float32) if 'text_emb' in d else H.recover_text_emb(d['F_b'], d['L_b'])
    d['Tn'] = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-8)
    d['C'] = int(d['L_q'].shape[1])
    return d


HEAD = os.environ.get('HEAD', 'max'); assert HEAD in ('adaptive', 'max')


def cv(X, y, C, seed, head=None):
    head = head or ('l1' if C >= 300 else 'hgb')
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-8
        clf = (LogisticRegression(penalty='l1', solver='liblinear', C=0.04, class_weight='balanced', max_iter=3000) if head == 'l1'
               else LogisticRegression(C=0.1, max_iter=1500, solver='liblinear') if head == 'lr'
               else HistGradientBoostingClassifier(max_iter=400, max_depth=6, learning_rate=0.05,
                                                   class_weight='balanced', random_state=seed))
        clf.fit((X[tr] - mu) / sd, y[tr]); p[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    a = roc_auc_score(y, p)
    return max(a, 1 - a)


def cell_banks(d, name=''):
    """T1b / T2b / T3b banks of one loaded cell restricted to its IC|CI flips -> (banks or None, y, res).
    Features are built on the whole cell (SVD bases and prototypes are cell-level, unsupervised) and then restricted."""
    C = d['C']; b, q, t = d['b_preds'], d['q_preds'], d['targets']
    fl = b != q; ci = fl & (b == t); ic = fl & (q == t); m = ic | ci; y = ci[m].astype(int)
    res = dict(cell=name, C=C, N=int(m.sum()), IC=int(ic.sum()), CI=int(ci.sum()),
               delta=float(100 * ((q == t).mean() - (b == t).mean())), scorer='score_bank (feature_bank bank, uniform)')
    if y.sum() < 6 or (1 - y).sum() < 6:
        return None, y, res
    blk = H.make_blocks(d, set(ALL7))
    t1 = np.hstack([blk['conf_q'], blk['spectral'], bank_mq_only.build(d)])
    banks = {'T1b': t1, 'T2b': np.hstack([t1, blk['vb']]),
             'T3b': np.hstack([blk[k] for k in ALL7] + [bank_prototypes.build(d), bank_emergence.build(d)])}
    banks = {k: np.nan_to_num(np.asarray(X, np.float32)[m], nan=0., posinf=0., neginf=0.) for k, X in banks.items()}
    return banks, y, res


def seeds_for(n):
    return (0, 1, 2, 3, 4) if n < 2000 else (0,)


def score(path):
    t0 = time.time(); d = load(path)
    banks, y, res = cell_banks(d, os.path.basename(path))
    if banks is None:
        res['ok'] = False; return res
    for k, Xs in banks.items():
        if HEAD == 'max':
            res[f'{k}_head'] = float(np.mean([cv(Xs, y, d['C'], s) for s in seeds_for(len(y))]))
            res[f'{k}_lr'] = float(np.mean([cv(Xs, y, d['C'], s, 'lr') for s in seeds_for(len(y))]))
            res[k] = max(res[f'{k}_head'], res[f'{k}_lr'])
        else:
            res[k] = float(np.mean([cv(Xs, y, d['C'], s) for s in seeds_for(len(y))]))
    res.update(ok=True, runtime_s=time.time() - t0)
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('cells', nargs='+'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.environ.get('OUT', 'scores_bank'))   # run_pool.py interface (seed unused: fixed protocol)
    args = ap.parse_args(); out = args.out; os.makedirs(out, exist_ok=True)
    for p in args.cells:
        dst = os.path.join(out, os.path.basename(p)[:-4] + '__s0.json')
        if os.path.exists(dst):
            continue
        r = score(p)
        json.dump(r, open(dst + '.tmp', 'w'), indent=1); os.replace(dst + '.tmp', dst)
        print(f"{r['cell'][:60]:60s} N={r['N']:5d} C={r['C']:4d} " + (f"T1b {r['T1b']:.3f} T2b {r['T2b']:.3f} T3b {r['T3b']:.3f}"
              if r.get('ok') else 'skip (too few flips)') + f"  [{r.get('runtime_s', 0):.0f}s]", flush=True)
