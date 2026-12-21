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

"""T2 detection: T1 (M_q HYBRID-K spectral) + cached V_b basis features.

T2 still does NOT touch M_b at inference; only uses cached SVD basis V_b and
classifier-head W_b that were stored once at calibration time.
T2 features added on top of T1:
  - conc_{B,K}(x) = ||V_b[:,:K]^T (f_q(x) - mu_b)||^2 / ||f_q(x) - mu_b||^2
    at each K in HYBRID_K  (does the quantized feature live in the baseline subspace?)
  - V_b-reconstructed head response: head( V_b[:,:K] V_b[:,:K]^T (f_q - mu_b) + mu_b )
    softmax stats at q_pred  (would the baseline head support q_pred from a low-rank V_b recon?)
"""
import os, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_selfconsist import FILES, DATA, softmax, svd_basis
from det_rich_hybrid import rich_spectral_hybrid, HYBRID_K


def t2_features(d):
    """T1 hybrid features + V_b basis features."""
    X1, y = rich_spectral_hybrid(d)

    F_q = d['F_q'].astype(np.float32); F_b = d['F_b'].astype(np.float32)
    Tn = d['text_emb'].astype(np.float32); Tn /= np.linalg.norm(Tn, 1, keepdims=True) + 1e-8
    q_preds = d['q_preds']

    # baseline SVD (cached at calibration)
    mu_b, V_b, s_b = svd_basis(F_b)
    Xc_q = F_q - mu_b
    proj_b = Xc_q @ V_b
    cum_b = np.cumsum(proj_b ** 2, 1); total_b = (Xc_q ** 2).sum(1, keepdims=True) + 1e-12
    s_cum_b = cum_b / total_b
    iso_b = (proj_b ** 2) / total_b
    D = V_b.shape[1]

    # V_b subspace concentration of M_q feature at each HYBRID K
    feats_concB = []
    for K in HYBRID_K:
        if K < D:
            feats_concB.append(s_cum_b[:, K - 1])
            feats_concB.append(iso_b[:, K - 1])
    feats_concB = np.column_stack(feats_concB)

    # V_b-reconstructed head response: project f_q onto V_b's first K, push through head
    # softmax max and prob at q_pred (a coarse "would baseline head pull q_pred from low-K?")
    feats_recB = []
    for K in HYBRID_K[::3]:  # subsample to keep feat count manageable
        if K >= D: continue
        VK = V_b[:, :K]
        F_low = mu_b + (Xc_q @ VK) @ VK.T
        F_Ln = F_low / (np.linalg.norm(F_low, axis=1, keepdims=True) + 1e-8)
        P_L = softmax(F_Ln @ Tn.T)
        pmax_L = P_L.max(-1)
        p_at_q = P_L[np.arange(len(P_L)), q_preds]
        feats_recB.append(pmax_L)
        feats_recB.append(p_at_q)
        feats_recB.append((P_L.argmax(1) == q_preds).astype(float))
    feats_recB = np.column_stack(feats_recB)

    X2 = np.hstack([X1, feats_concB, feats_recB])
    return X2, y


def oof_hgb(X, y, seed=0, max_depth=8, max_iter=900, lr=0.04):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth,
                                              learning_rate=lr, random_state=seed,
                                              class_weight='balanced')
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def loro(X, y, run_id, seed=0, max_depth=8, max_iter=900, lr=0.04):
    pred = np.zeros(len(y))
    for r in np.unique(run_id):
        tr = run_id != r; te = run_id == r
        clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth,
                                              learning_rate=lr, random_state=seed,
                                              class_weight='balanced')
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict_proba(X[te])[:, 1]
    return pred


def prec_ops(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    out = {}
    for t in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        mask = prec[:-1] >= t
        if mask.any():
            idx = np.where(mask)[0]; k = idx[np.argmax(rec[idx])]
            out[t] = (float(prec[k]), float(rec[k]))
        else:
            out[t] = None
    return out


def main():
    print('Building T2 (T1 hybrid + V_b cached) features ...')
    Xs, ys, runs = [], [], []
    for i, f in enumerate(FILES):
        p = os.path.join(DATA, f)
        if not os.path.exists(p): continue
        d = np.load(p, allow_pickle=True)
        X, y = t2_features(d)
        Xs.append((X - X.mean(0)) / (X.std(0) + 1e-8))
        ys.append(y); runs.append(np.full(len(y), i))
        print(f'  {f[:60]:60s}  X.shape={X.shape}  flips={int(y.sum())}')
    X = np.vstack(Xs); y = np.concatenate(ys); run_id = np.concatenate(runs)
    prior = y.mean()
    print(f'\nPOOLED  N={len(y)}  flips={int(y.sum())}  prior={prior:.4f}  n_feats={X.shape[1]}')

    print('\n=== T2 V1  Stratified 5-fold CV  ===')
    p_cv = oof_hgb(X, y)
    ap = average_precision_score(y, p_cv); auc = roc_auc_score(y, p_cv)
    print(f'  AP={ap:.3f}   AUROC={auc:.3f}')
    ops = prec_ops(y, p_cv)
    for t, v in ops.items():
        if v is None: print(f'    prec>={int(t*100)}% UNREACHABLE')
        else:
            pr, rc = v
            print(f'    prec>={int(t*100)}% : prec={pr*100:5.1f}% rec={rc*100:5.1f}%')

    print('\n=== T2 V2  Leave-one-run-out (LORO)  ===')
    p_loro = loro(X, y, run_id)
    ap_l = average_precision_score(y, p_loro); auc_l = roc_auc_score(y, p_loro)
    print(f'  POOLED LORO  AP={ap_l:.3f}   AUROC={auc_l:.3f}')
    ops = prec_ops(y, p_loro)
    for t, v in ops.items():
        if v is None: print(f'    LORO prec>={int(t*100)}% UNREACHABLE')
        else:
            pr, rc = v
            print(f'    LORO prec>={int(t*100)}% : prec={pr*100:5.1f}% rec={rc*100:5.1f}%')


if __name__ == '__main__':
    main()
