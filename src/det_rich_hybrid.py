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

"""HYBRID-K version of det_rich_spectral. Replaces FINE_K (10 sparse-ish values)
with a HYBRID K-grid: dense at low rank, sparse at high rank.

HYBRID_K = [1..32] every integer, then 1.5x sparse to D-1 (~28 values for D=512).
"""
import os, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_selfconsist import FILES, DATA, softmax, svd_basis
from det_cascade import cascade_signals

# HYBRID K-grid: every integer in [1, 32], then 1.5x sparse to D-1.
# For D=512 this is ~28 values (denser at low K than FINE_K's 10).
HYBRID_K = sorted(set(list(range(1, 33))
                      + [40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 480]))


def kurtosis(x, axis=-1):
    m = x.mean(axis, keepdims=True); s = x.std(axis, keepdims=True) + 1e-8
    return ((x - m) ** 4).mean(axis) / (s[..., 0] ** 4) - 3.0


def skew(x, axis=-1):
    m = x.mean(axis, keepdims=True); s = x.std(axis, keepdims=True) + 1e-8
    return ((x - m) ** 3).mean(axis) / (s[..., 0] ** 3)


def rich_spectral_hybrid(d):
    F_q = d['F_q'].astype(np.float32); L_q = d['L_q'].astype(np.float32)
    Tn = d['text_emb'].astype(np.float32); Tn /= np.linalg.norm(Tn, 1, keepdims=True) + 1e-8
    b_preds = d['b_preds']; q_preds = d['q_preds']

    P = softmax(L_q); p_max = P.max(-1); srt = np.sort(P, -1)[:, ::-1]
    margin = srt[:, 0] - srt[:, 1]; ent = -(P * np.log(P + 1e-12)).sum(-1)
    top3 = srt[:, :3].sum(-1); top5 = srt[:, :5].sum(-1)
    lmax = L_q.max(-1); lmean = L_q.mean(-1); lstd = L_q.std(-1)

    mu, V, s = svd_basis(F_q)
    Xc = F_q - mu
    proj = Xc @ V
    cum = np.cumsum(proj ** 2, 1); total = cum[:, -1:] + 1e-12
    s_cum = cum / total
    iso = (proj ** 2) / total
    D = V.shape[1]

    x2 = proj ** 2
    PR = (x2.sum(1) ** 2) / ((x2 ** 2).sum(1) + 1e-12)

    def k_thr(thr):
        m = s_cum >= thr
        out = np.full(len(F_q), D)
        for i in range(len(F_q)):
            ix = np.where(m[i])[0]
            if len(ix): out[i] = ix[0] + 1
        return out.astype(float)
    K90 = k_thr(0.90); K95 = k_thr(0.95); K99 = k_thr(0.99)

    log_abs_proj = np.log(np.abs(proj) + 1e-6)
    proj_skew = skew(log_abs_proj, axis=1)
    proj_kurt = kurtosis(log_abs_proj, axis=1)
    proj_logmean = log_abs_proj.mean(1)
    proj_logstd = log_abs_proj.std(1)

    def band(a, b):
        a, b = min(a, D), min(b, D)
        return iso[:, a:b].sum(1)
    e_lo = band(0, 16); e_mid = band(16, 64); e_hi = band(64, D)
    ratio_lo_mid = e_lo / (e_mid + 1e-8)
    ratio_mid_hi = e_mid / (e_hi + 1e-8)
    ratio_lo_hi = e_lo / (e_hi + 1e-8)

    p_full = softmax(F_q / (np.linalg.norm(F_q, axis=1, keepdims=True) + 1e-8) @ Tn.T)
    pmax_full = p_full.max(-1)
    y_full = p_full.argmax(1)

    perK_feats = []
    stable = np.zeros(len(F_q))
    for K in HYBRID_K:
        if K >= D: continue
        VK = V[:, :K]
        F_low = mu + (Xc @ VK) @ VK.T
        F_Ln = F_low / (np.linalg.norm(F_low, axis=1, keepdims=True) + 1e-8)
        logits_L = F_Ln @ Tn.T
        P_L = softmax(logits_L)
        y_L = P_L.argmax(1)
        pmax_L = P_L.max(-1)
        srtL = np.sort(P_L, -1)[:, ::-1]; margin_L = srtL[:, 0] - srtL[:, 1]
        M = 0.5 * (P_L + p_full)
        jsd = 0.5 * ((P_L * (np.log(P_L + 1e-12) - np.log(M + 1e-12))).sum(-1)
                     + (p_full * (np.log(p_full + 1e-12) - np.log(M + 1e-12))).sum(-1))
        cos_K = (F_low * F_q).sum(1) / (np.linalg.norm(F_low, axis=1) * np.linalg.norm(F_q, axis=1) + 1e-8)
        pdrop = pmax_full - pmax_L
        stable += (y_L == y_full).astype(float)
        perK_feats.extend([pmax_L, margin_L, jsd, cos_K, pdrop])
        F_high = F_q - F_low + mu
        F_Hn = F_high / (np.linalg.norm(F_high, axis=1, keepdims=True) + 1e-8)
        P_H = softmax(F_Hn @ Tn.T); pmax_H = P_H.max(-1)
        y_H = P_H.argmax(1)
        perK_feats.extend([pmax_H, (y_H != y_full).astype(float), (y_L != y_H).astype(float)])

    feats_base = np.column_stack([
        p_max, margin, top3, top5, ent, lmax, lmean, lstd,
    ])
    feats_spec = np.column_stack([
        PR, K90, K95, K99,
        proj_skew, proj_kurt, proj_logmean, proj_logstd,
        ratio_lo_mid, ratio_mid_hi, ratio_lo_hi,
        stable,
    ])
    fine_sc = []
    for K in HYBRID_K:
        if K < D:
            fine_sc.append(s_cum[:, K - 1])
            fine_sc.append(iso[:, K - 1])
    feats_fineK = np.column_stack(fine_sc)
    feats_perK = np.column_stack(perK_feats)

    X = np.hstack([feats_base, feats_spec, feats_fineK, feats_perK])
    y = (b_preds != q_preds).astype(int)

    cas = cascade_signals(d)
    X = np.hstack([X, np.column_stack([cas['n_fl'], cas['n_fh'], cas['n_lh'], cas['jsd']])])
    conj = np.column_stack([
        cas['n_fl'] * (1 - p_max),
        cas['n_lh'] * (1 - margin),
        cas['jsd'] * (1 - p_max),
        ent * cas['n_fl'],
        (cas['n_fl'] >= 4).astype(float) * (1 - p_max),
        (cas['n_lh'] >= 3).astype(float) * (1 - margin),
        stable * (1 - p_max),
        PR * (1 - p_max),
    ])
    X = np.hstack([X, conj])
    return X, y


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
    unique_runs = np.unique(run_id)
    per_run = {}
    for r in unique_runs:
        tr = run_id != r; te = run_id == r
        clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth,
                                              learning_rate=lr, random_state=seed,
                                              class_weight='balanced')
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pred[te] = p
        per_run[int(r)] = (y[te].copy(), p.copy())
    return pred, per_run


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
    print(f'HYBRID K-grid ({len(HYBRID_K)} values): {HYBRID_K}')
    print('Building rich-hybrid features...')
    Xs, ys, runs = [], [], []
    for i, f in enumerate(FILES):
        p = os.path.join(DATA, f)
        if not os.path.exists(p): continue
        d = np.load(p, allow_pickle=True)
        X, y = rich_spectral_hybrid(d)
        Xs.append((X - X.mean(0)) / (X.std(0) + 1e-8))
        ys.append(y); runs.append(np.full(len(y), i))
        print(f'  {f[:60]:60s}  X.shape={X.shape}  flips={int(y.sum())}')
    X = np.vstack(Xs); y = np.concatenate(ys); run_id = np.concatenate(runs)
    prior = y.mean()
    print(f'\nPOOLED  N={len(y)}  flips={int(y.sum())}  prior={prior:.4f}  n_feats={X.shape[1]}')

    print('\n=== V1  Stratified 5-fold CV  ===')
    p_cv = oof_hgb(X, y)
    ap = average_precision_score(y, p_cv); auc = roc_auc_score(y, p_cv)
    print(f'  AP={ap:.3f}   AUROC={auc:.3f}')
    ops = prec_ops(y, p_cv)
    for t, v in ops.items():
        if v is None: print(f'    prec>={int(t*100)}% UNREACHABLE')
        else:
            pr, rc = v
            print(f'    prec>={int(t*100)}% : prec={pr*100:5.1f}% rec={rc*100:5.1f}%')

    print('\n=== V2  Leave-one-run-out (LORO)  ===')
    p_loro, per_run = loro(X, y, run_id)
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
