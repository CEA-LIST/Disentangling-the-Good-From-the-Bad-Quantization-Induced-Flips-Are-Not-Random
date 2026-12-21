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

"""Table 3 gate (Algorithm 1) and its pieces, shared by gains_cell.py.  Upgraded banks (score_bank.py: T1b = M_q only,
T2b = T1b + cached V_b, T3b with live M_b features); gate = two heads, rho_det (HGB on 1[flip], all inputs) x rho_dis (HGB on 1[CI],
flipped inputs), cross-fitted on the same 5 folds, HGB 400 / 6 / .05 balanced; T1 / T2 = second-best class of p_q on the flagged
inputs (best of 80 flag rates), T2 = the larger of the T1 and T2 gains; T3@r: from T2's output, M_b runs on the top r of that
M_b-free gate only and the T3 gate gives y_b to its top-k fraction (k best of 51).
Usage (the four light-QAT cells, CV seeds): python gains_gate.py <cell dir> [n_seeds]   (env SEED0, NJOBS; JSON to $OUT)"""
import json, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('ACC_GAIN_SRC', os.path.join(os.path.dirname(H), 'src')))
sys.path.insert(0, H)
import acc_gain_reproducible as A  # noqa: E402
import score_bank as SB           # noqa: E402

RS = [0.01, 0.05, 0.10, 0.17, 0.20, 0.50, 0.70]
GRID = np.linspace(0.005, 0.40, 80)                                    # = acc_gain_reproducible.best_gain


def composed(X, flip, ci, seed):
    hgb = lambda: HistGradientBoostingClassifier(max_iter=400, max_depth=6, learning_rate=0.05, random_state=seed,
                                                 class_weight='balanced')
    out = np.zeros(len(flip))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, flip):
        ft = tr[flip[tr] == 1]
        out[te] = hgb().fit(X[tr], flip[tr]).predict_proba(X[te])[:, 1] * hgb().fit(X[ft], ci[ft]).predict_proba(X[te])[:, 1]
    return out


def best(q, rep, t, p):
    return max(((((np.where(p >= np.quantile(p, 1 - r), rep, q) == t).mean() - (q == t).mean()) * 100, r) for r in GRID))


def cell(path, seed):
    d = {k: v for k, v in np.load(path, allow_pickle=True).items()}
    norm = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-8)
    nz = lambda X: np.nan_to_num(np.asarray(X, np.float64), nan=0., posinf=0., neginf=0.)
    dl = SB.load(path); blk = SB.H.make_blocks(dl, set(SB.ALL7))
    t1 = nz(np.hstack([blk['conf_q'], blk['spectral'], SB.bank_mq_only.build(dl)]))
    X1 = norm(t1); X2 = norm(np.hstack([t1, nz(blk['vb'])]))
    X3 = norm(nz(np.hstack([blk[k] for k in SB.ALL7] + [SB.bank_prototypes.build(dl), SB.bank_emergence.build(dl)])))
    b, q, t = d['b_preds'], d['q_preds'], d['targets']
    fl = (b != q).astype(int); ci = (fl.astype(bool) & (b == t)).astype(int)
    r1 = A.second_best(d)
    p1, p2, p3 = composed(X1, fl, ci, seed), composed(X2, fl, ci, seed), composed(X3, fl, ci, seed)
    g1, rr1 = best(q, r1, t, p1); g2, rr2 = best(q, r1, t, p2)
    pg, rg = (p2, rr2) if g2 > g1 else (p1, rr1)                            # T2 = the larger of the T1 and T2 gates
    m = pg >= np.quantile(pg, 1 - rg); base = np.where(m, r1, q)             # T2's output
    out = dict(T1=g1, T2=max(g1, g2))
    for r in RS:
        mb = np.where(pg >= np.quantile(pg, 1 - r))[0]; order = mb[np.argsort(-p3[mb])]   # M_b runs on these only
        g3 = -1e9
        for k in np.linspace(0, 1, 51):
            sel = order[:int(round(k * len(order)))]; fin = base.copy(); fin[sel] = b[sel]
            g3 = max(g3, ((fin == t).mean() - (q == t).mean()) * 100)
        out[f'T3@{int(r * 100)}'] = g3
    oracle = q.copy(); oracle[ci == 1] = b[ci == 1]
    out['oracle'] = ((oracle == t).mean() - (q == t).mean()) * 100
    return out


if __name__ == '__main__':
    from joblib import Parallel, delayed
    D = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seeds = list(range(int(os.environ.get('SEED0', '0')), int(os.environ.get('SEED0', '0')) + n))
    jobs = [(f, s) for s in seeds for f in A.FILES]
    res = Parallel(n_jobs=int(os.environ.get('NJOBS', '10')))(delayed(cell)(os.path.join(D, f), s) for f, s in jobs)
    per = {}
    for (f, s), r in zip(jobs, res):
        per.setdefault(s, []).append(r)
    means = {k: np.array([np.mean([r[k] for r in per[s]]) for s in seeds]) for k in res[0]}
    for k, v in means.items():
        print(f'{k:8s} mean {v.mean():+.2f}  sd {v.std():.2f}  [{v.min():+.2f},{v.max():+.2f}]', flush=True)
    if os.environ.get('OUT'):
        json.dump(dict({k: v.tolist() for k, v in means.items()}, _seeds=seeds), open(os.environ['OUT'], 'w'), indent=1)
