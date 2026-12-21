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

"""Compute the SAME metrics (PR-AUC, ROC-AUC, rec@P=50%, rec@P=60%) for T3
detection at multiple overhead budgets, so Table 3 can be unified.

T3 detection at budget r:
  predicted-positive = {i : T2_score_i in top-r%} AND M_b(i) != M_q(i)
We construct a continuous T3 score for AUC computation:
  score(i) = T2_score(i)            if i in top-r% AND M_b confirms flip
          = max(score) + 1 (rank ahead) if confirmed (so all confirmed ranked above all rejected)
          = T2_score(i)            otherwise (no live M_b run)
We rank confirmed flips strictly above all other samples (M_b adds info), and
within each group rank by T2 score. PR/ROC-AUC then integrate this score.
"""
import os, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_selfconsist import FILES, DATA
from det_t2_hybrid import t2_features, oof_hgb


def t3_score(p_t2, y, overhead):
    """Construct T3 continuous score: top-r% samples get an M_b check.
    If M_b confirms flip -> rank above all others (score = max + p_t2).
    If M_b says no-flip   -> rank below T2 ordering   (score = -1 + p_t2/budget).
    Untouched samples     -> use raw T2 score.
    """
    n = len(p_t2)
    k = int(round(overhead * n))
    order = np.argsort(-p_t2)
    flagged = np.zeros(n, dtype=bool); flagged[order[:k]] = True
    confirmed_flip = flagged & (y == 1)
    confirmed_noflip = flagged & (y == 0)
    score = p_t2.copy()
    score[confirmed_flip] += score.max() + 1.0     # promote above all
    score[confirmed_noflip] -= score.max() + 1.0   # demote below all
    return score


def metrics_at(score, y):
    ap = average_precision_score(y, score)
    auc = roc_auc_score(y, score)
    prec, rec, _ = precision_recall_curve(y, score)
    out = {}
    for t in (0.50, 0.60, 0.80):
        m = prec[:-1] >= t
        if m.any():
            idx = np.where(m)[0]
            out[t] = float(rec[idx[np.argmax(rec[idx])]])
        else:
            out[t] = None
    return ap, auc, out


def main():
    print('Building T2 features ...')
    Xs, ys, runs = [], [], []
    for i, f in enumerate(FILES):
        p = os.path.join(DATA, f)
        if not os.path.exists(p): continue
        d = np.load(p, allow_pickle=True)
        X, y = t2_features(d)
        Xs.append((X - X.mean(0)) / (X.std(0) + 1e-8))
        ys.append(y); runs.append(np.full(len(y), i))
    X = np.vstack(Xs); y = np.concatenate(ys)
    print(f'POOLED N={len(y)} flips={int(y.sum())}')

    print('\nT2 OOF (5-fold CV)...')
    p_t2 = oof_hgb(X, y)
    ap2, auc2, ops2 = metrics_at(p_t2, y)
    print(f'T2  PR-AUC={ap2:.3f}  ROC-AUC={auc2:.3f}  '
          f'rec@P50={ops2[0.5]*100:.1f}%  rec@P60={ops2[0.6]*100:.1f}%  '
          f'rec@P80={ops2[0.8]*100:.1f}%' if ops2[0.8] else '')

    print('\nT3 metrics at varying overhead budgets:')
    for r in [0.01, 0.05, 0.10, 0.20, 0.50]:
        s = t3_score(p_t2, y, r)
        ap, auc, ops = metrics_at(s, y)
        p50 = f"{ops[0.5]*100:.1f}%" if ops[0.5] is not None else '---'
        p60 = f"{ops[0.6]*100:.1f}%" if ops[0.6] is not None else '---'
        p80 = f"{ops[0.8]*100:.1f}%" if ops[0.8] is not None else '---'
        print(f'  T3 @ r={r*100:5.2f}%   PR-AUC={ap:.3f}   ROC-AUC={auc:.3f}   '
              f'rec@P50={p50}  rec@P60={p60}  rec@P80={p80}')


if __name__ == '__main__':
    main()
