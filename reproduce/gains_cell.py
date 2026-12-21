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

"""Table 3 on one cell of the 50-cell CLIP grid (W8A8, 5 backbones x 10 datasets) with the gate of gains_gate.py.
Per tier (T1, T2, T3@1/5/10/17/20/50/70 %, oracle): the gain above the quantized model (gated minus M_q accuracy), the gain above
the base model (gated minus M_b accuracy), and its split into flipped (y_q != y_b) and non-flipped inputs.  CV seed 0.
Usage: python gains_cell.py <cell.npz>   (one JSON line to stdout); gains.py averages the 50 cells."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gains_gate as T
A, SB = T.A, T.SB
RS = [0.01, 0.05, 0.10, 0.17, 0.20, 0.50, 0.70]


def main(path, seed=0):
    norm = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-8)
    nz = lambda X: np.nan_to_num(np.asarray(X, np.float64), nan=0., posinf=0., neginf=0.)
    d = {k: v for k, v in np.load(path, allow_pickle=True).items()}
    dl = SB.load(path); blk = SB.H.make_blocks(dl, set(SB.ALL7))
    t1 = nz(np.hstack([blk['conf_q'], blk['spectral'], SB.bank_mq_only.build(dl)]))
    X1 = norm(t1); X2 = norm(np.hstack([t1, nz(blk['vb'])]))
    X3 = norm(nz(np.hstack([blk[k] for k in SB.ALL7] + [SB.bank_prototypes.build(dl), SB.bank_emergence.build(dl)])))
    b, q, t = d['b_preds'], d['q_preds'], d['targets']; n = len(t)
    F = b != q; fl = F.astype(int); ci = (F & (b == t)).astype(int)
    r1 = A.second_best(d)
    p1, p2, p3 = T.composed(X1, fl, ci, seed), T.composed(X2, fl, ci, seed), T.composed(X3, fl, ci, seed)
    qa, fa = (q == t).mean() * 100, (b == t).mean() * 100

    def rec(fin):
        acc = (fin == t).mean() * 100
        return dict(above_q=acc - qa, above_fp=acc - fa,
                    flipped=100 * (((fin == t) & F).sum() - ((q == t) & F).sum()) / n,
                    nonflipped=100 * (((fin == t) & ~F).sum() - ((q == t) & ~F).sum()) / n)
    g1, rr1 = T.best(q, r1, t, p1); g2, rr2 = T.best(q, r1, t, p2)
    o1 = np.where(p1 >= np.quantile(p1, 1 - rr1), r1, q)
    pg, rg = (p2, rr2) if g2 > g1 else (p1, rr1); base = np.where(pg >= np.quantile(pg, 1 - rg), r1, q)
    out = dict(cell=os.path.basename(path), N=n, C=int(d['L_q'].shape[1]), FP=fa, Q=qa, flips=int(F.sum()), CI=int(ci.sum()),
               T1=rec(o1), T2=rec(base))
    for r in RS:
        mb = np.where(pg >= np.quantile(pg, 1 - r))[0]; order = mb[np.argsort(-p3[mb])]; best = (-1e9, None)
        for k in np.linspace(0, 1, 51):
            sel = order[:int(round(k * len(order)))]; fin = base.copy(); fin[sel] = b[sel]
            g = (fin == t).mean()
            if g > best[0] + 1e-12:
                best = (g, fin)
        out[f'T3@{int(r * 100)}'] = rec(best[1])
    oracle = q.copy(); oracle[ci == 1] = b[ci == 1]; out['oracle'] = rec(oracle)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
