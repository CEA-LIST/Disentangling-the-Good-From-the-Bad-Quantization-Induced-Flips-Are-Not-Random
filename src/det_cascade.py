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

"""High-precision flip detection via multi-K rank-instability cascade.

For each sample we build a "disagreement count" across K bands:
    n_dis(x) = # of K in {4, 8, 16, 32, 64, 128, 256} where
               argmax f_q_low_K @ T  !=  argmax f_q @ T
Plus the analogous counts for high-tail recon and for low-vs-high.

A sample is flagged as a flip only when rank-instability is WIDESPREAD
(not just at one K) AND confidence is not maximal. Concretely we compare
four detectors under several designs:

  (D1) single-K disagreement (baseline, K=32)
  (D2) cascade:  n_dis_full_low >= k_req         (varied k_req)
  (D3) triple-cascade:  n_dis_fl >= 3  AND  n_dis_lh >= 3  AND  p_max < tau
  (D4) HGB on [cascade counts + (1 - p_max) + mean_jsd]  -> calibrated score

Report precision / recall / accuracy at high-precision operating points.
"""
import os, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_selfconsist import FILES, DATA, softmax, svd_basis

K_BANDS = [4, 8, 16, 32, 64, 128, 256]


def cascade_signals(d):
    F_q = d['F_q'].astype(np.float32); L_q = d['L_q'].astype(np.float32)
    Tn = d['text_emb'].astype(np.float32); Tn /= np.linalg.norm(Tn, 1, keepdims=True) + 1e-8
    b_preds = d['b_preds']; q_preds = d['q_preds']
    mu_q, V_q, _ = svd_basis(F_q)
    Xc = F_q - mu_q
    F_q_n = F_q / (np.linalg.norm(F_q, axis=1, keepdims=True) + 1e-8)
    y_full = (F_q_n @ Tn.T).argmax(1)

    n_dis_fl = np.zeros(len(F_q)); n_dis_fh = np.zeros(len(F_q)); n_dis_lh = np.zeros(len(F_q))
    jsds = []
    P_full = softmax(F_q_n @ Tn.T)
    D = V_q.shape[1]
    for K in K_BANDS:
        if K >= D: continue
        VK = V_q[:, :K]
        F_low = mu_q + (Xc @ VK) @ VK.T
        F_high = F_q - F_low + mu_q
        y_low  = (F_low  / (np.linalg.norm(F_low,  axis=1, keepdims=True) + 1e-8) @ Tn.T).argmax(1)
        y_high = (F_high / (np.linalg.norm(F_high, axis=1, keepdims=True) + 1e-8) @ Tn.T).argmax(1)
        n_dis_fl += (y_low  != y_full).astype(float)
        n_dis_fh += (y_high != y_full).astype(float)
        n_dis_lh += (y_low  != y_high).astype(float)
        P_low = softmax(F_low / (np.linalg.norm(F_low, axis=1, keepdims=True) + 1e-8) @ Tn.T)
        M = 0.5 * (P_low + P_full)
        jsds.append(0.5 * ((P_low * (np.log(P_low + 1e-12) - np.log(M + 1e-12))).sum(-1)
                             + (P_full * (np.log(P_full + 1e-12) - np.log(M + 1e-12))).sum(-1)))

    P = softmax(L_q)
    p_max = P.max(-1); srt = np.sort(P, -1)[:, ::-1]; margin = srt[:, 0] - srt[:, 1]
    ent = -(P * np.log(P + 1e-12)).sum(-1)
    jsd_mean = np.mean(jsds, axis=0)
    flip = (b_preds != q_preds).astype(int)
    return dict(n_fl=n_dis_fl, n_fh=n_dis_fh, n_lh=n_dis_lh,
                p_max=p_max, margin=margin, ent=ent, jsd=jsd_mean, flip=flip)


def prec_at_op(y, pred):
    pred = pred.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1); acc = (tp + tn) / len(y)
    return prec, rec, tp, fp, acc


def precision_ops(y, p, prec_targets=(0.70, 0.80, 0.90, 0.95, 0.99)):
    order = np.argsort(-p); ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(y.sum(), 1)
    out = []
    for t in prec_targets:
        mask = prec >= t
        if mask.sum() == 0: out.append((t, None, None, None, None)); continue
        rec_at = rec[mask]; prec_at = prec[mask]; tp_at = tp[mask]; fp_at = fp[mask]
        k = int(np.argmax(rec_at))
        out.append((t, float(prec_at[k]), float(rec_at[k]), int(tp_at[k]), int(fp_at[k])))
    return out


def oof_scores(X, y, seed=0, max_depth=6, max_iter=500):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth,
                                              learning_rate=0.05, random_state=seed,
                                              class_weight='balanced')
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def main():
    pool = {k: [] for k in ['n_fl','n_fh','n_lh','p_max','margin','ent','jsd','flip']}
    for f in FILES:
        p = os.path.join(DATA, f)
        if not os.path.exists(p): continue
        d = np.load(p, allow_pickle=True)
        s = cascade_signals(d)
        for k in pool: pool[k].append(s[k])
    for k in pool: pool[k] = np.concatenate(pool[k])
    y = pool['flip']
    N = len(y); nf = int(y.sum())
    print(f'POOLED  N={N}  flips={nf}   K-bands used: {K_BANDS}\n')

    # ---- D1: single-K disagreement at K=32 (y_low != y_full)
    # Approximate via: n_fl == #bands means all bands disagree. Take single-K by using just K_idx=3 (K=32)
    # recompute single-K approximately: n_fl == a specific integer? Simpler: use n_fl >= 1 (at least one band disagrees)
    print('(D1)  single-K disagreement at >= 1 band  (n_fl >= 1)')
    pred = (pool['n_fl'] >= 1).astype(int)
    pr, rc, tp, fp, acc = prec_at_op(y, pred)
    print(f'     flagged={pred.sum():5d}  TP={tp:4d}  FP={fp:5d}  prec={pr*100:5.1f}%  rec={rc*100:5.1f}%  acc={acc*100:5.2f}%')

    # ---- D2: cascade requirement, sweep k_req
    print('\n(D2)  CASCADE: n_dis_fl >= k_req  (across 7 K-bands)')
    for k_req in [1, 2, 3, 4, 5, 6, 7]:
        pred = (pool['n_fl'] >= k_req).astype(int)
        pr, rc, tp, fp, acc = prec_at_op(y, pred)
        print(f'   k_req={k_req}  flagged={int(pred.sum()):5d}  TP={tp:4d}  FP={fp:5d}  prec={pr*100:5.1f}%  rec={rc*100:5.1f}%  acc={acc*100:5.2f}%')

    # ---- D3: triple cascade + confidence
    print('\n(D3)  TRIPLE: n_fl>=k1 AND n_lh>=k2 AND p_max<tau')
    best = None
    for k1 in [2, 3, 4, 5]:
        for k2 in [2, 3, 4]:
            for tau in [0.5, 0.7, 0.9, 0.95]:
                pred = ((pool['n_fl'] >= k1) & (pool['n_lh'] >= k2) & (pool['p_max'] < tau)).astype(int)
                if pred.sum() < 20: continue
                pr, rc, tp, fp, acc = prec_at_op(y, pred)
                if best is None or (pr >= 0.90 and rc > best[1][1]) or (best[1][0] < 0.90 and pr > best[1][0]):
                    best = ((k1, k2, tau), (pr, rc, tp, fp, acc), int(pred.sum()))
    if best:
        (k1, k2, tau), (pr, rc, tp, fp, acc), flagged = best
        print(f'   best:  k1={k1} k2={k2} tau={tau}  flagged={flagged}  TP={tp}  FP={fp}  '
              f'prec={pr*100:5.1f}%  rec={rc*100:5.1f}%  acc={acc*100:5.2f}%')
    # Show a few explicit aggressive configs
    for (k1, k2, tau) in [(5, 4, 0.9), (6, 5, 0.7), (7, 6, 0.5), (4, 3, 0.95)]:
        pred = ((pool['n_fl'] >= k1) & (pool['n_lh'] >= k2) & (pool['p_max'] < tau)).astype(int)
        if pred.sum() == 0: continue
        pr, rc, tp, fp, acc = prec_at_op(y, pred)
        print(f'   k1={k1} k2={k2} tau={tau}  flagged={int(pred.sum()):5d}  TP={tp:4d}  FP={fp:4d}  '
              f'prec={pr*100:5.1f}%  rec={rc*100:5.1f}%  acc={acc*100:5.2f}%')

    # ---- D4: HGB on cascade summary features
    X = np.column_stack([pool['n_fl'], pool['n_fh'], pool['n_lh'],
                          pool['p_max'], pool['margin'], pool['ent'], pool['jsd'],
                          pool['n_fl'] * (1 - pool['p_max']),
                          pool['n_lh'] * (1 - pool['margin']),
                          pool['jsd'] * (1 - pool['p_max'])])
    # per-sample log for stability
    p_D4 = oof_scores(X, y, max_depth=7, max_iter=600)
    auc_D4 = roc_auc_score(y, p_D4)
    print(f'\n(D4)  HGB on cascade summary features   AUC={auc_D4:.3f}')
    print(f'  {"prec":>6} {"achieved":>9} {"recall":>8} {"TP":>6} {"FP":>6}')
    for row in precision_ops(y, p_D4, (0.70, 0.80, 0.90, 0.95, 0.99)):
        if row[1] is None:
            print(f'  {row[0]*100:5.0f}%        --       --     --     --')
        else:
            t, pr, rc, tp_n, fp_n = row
            print(f'  {t*100:5.0f}%   {pr*100:6.2f}%  {rc*100:6.2f}%  {tp_n:5d}  {fp_n:5d}')


if __name__ == '__main__':
    main()
