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

"""T1 standalone eval with EVERY integer K in [1, D-1] for sK_q + dis_K features.

Default sparse-K grid in eval_teaser_recipe.py: 10 values {8..500}.
This script:  K = 1, 2, 3, ..., D-1 (so 2*(D-1) extra features).
Compare to sparse to measure the K-grid lift.

Usage: python eval_allk.py <npz_path> [--max-k N]   # max-k caps it for speed
"""
import os, sys, argparse, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def _auc(y, s): a = roc_auc_score(y, s); return max(a, 1 - a)


def svd_basis(F):
    mu = F.mean(0); Fc = F - mu
    _, _, Vt = np.linalg.svd(Fc, full_matrices=False)
    return mu, Vt.T


def build_T1(npz, K_grid):
    z = np.load(npz)
    targets, b_preds, q_preds = z['targets'], z['b_preds'], z['q_preds']
    L_q, F_q = z['L_q'].astype(np.float32), z['F_q'].astype(np.float32)
    if 'text_emb' in z.files:
        Tn = z['text_emb']; Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-8)
        head_mode = 'clip'
    else:
        W_head, *_ = np.linalg.lstsq(F_q, L_q, rcond=None)
        Tn = W_head.T; head_mode = 'cnn-lstsq'

    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    idx_flip = np.where(IC | CI)[0]
    y = IC[idx_flip].astype(int)
    if y.sum() < 5 or len(y) - y.sum() < 5: return None
    fp_acc, q_acc = (b_preds==targets).mean(), (q_preds==targets).mean()
    Pq = np.exp(L_q - L_q.max(1,keepdims=True)); Pq = Pq/Pq.sum(1,keepdims=True)
    pmax_q = Pq.max(1)
    s2 = np.sort(Pq,1)[:, -2:]; m_q = s2[:,1]-s2[:,0]
    mu_q, V_q = svd_basis(F_q); D = V_q.shape[1]
    K_grid = [k for k in K_grid if 1 <= k < D]
    sp_block = []; idx_all = np.arange(len(targets))

    # Cumulative reconstruction trick: instead of reprojecting from scratch each K,
    # rank-K reconstruction = mu + sum_{i<K} (Fc @ v_i)(v_i)^T
    # Build incrementally: F_K_centered_running gets updated by adding rank-1 components
    Fc = F_q - mu_q
    proj = Fc @ V_q  # (N, D) — coefficients on each PC
    F_K = mu_q.copy()[None, :].repeat(len(targets), 0)  # start at K=0 = mean

    # We need K from 1 to max(K_grid). Walk in order.
    K_grid_sorted = sorted(set(K_grid))
    last_k = 0
    for K in K_grid_sorted:
        if K > last_k:
            # Add components from (last_k+1)...K (column indices last_k..K-1)
            for j in range(last_k, K):
                F_K = F_K + np.outer(proj[:, j], V_q[:, j])
            last_k = K
        if head_mode=='clip':
            F_Kn = F_K / (np.linalg.norm(F_K, axis=1, keepdims=True)+1e-8)
            L_K = F_Kn @ Tn.T
        else:
            L_K = F_K @ Tn.T
        P_K = np.exp(L_K - L_K.max(1,keepdims=True)); P_K = P_K/P_K.sum(1,keepdims=True)
        sK_q = P_K[idx_all, q_preds]
        dis = (L_K.argmax(1) != q_preds).astype(np.float32)
        sp_block.append(np.stack([sK_q, dis], 1))
    sp_block = np.concatenate(sp_block, 1)
    X = np.concatenate([np.stack([pmax_q, m_q], 1), sp_block], 1)[idx_flip]
    return X, y, fp_acc, q_acc, len(y), int(y.sum()), int(len(y)-y.sum()), D


def cv_lr_hgb(X, y, n_seeds=20):
    aucs_l, aucs_h = [], []
    for s in range(n_seeds):
        try:
            tr, te = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=s)
        except Exception:
            tr, te = train_test_split(np.arange(len(y)), test_size=0.30, random_state=s)
        sc = StandardScaler().fit(X[tr])
        Xz_tr = sc.transform(X[tr]); Xz_te = sc.transform(X[te])
        try:
            lr = LogisticRegression(C=0.1, max_iter=1500, solver='liblinear').fit(Xz_tr, y[tr])
            aucs_l.append(_auc(y[te], lr.decision_function(Xz_te)))
        except Exception: pass
        try:
            hg = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05,
                                                 random_state=s).fit(X[tr], y[tr])
            aucs_h.append(_auc(y[te], hg.predict_proba(X[te])[:,1]))
        except Exception: pass
    return float(np.mean(aucs_l)) if aucs_l else float('nan'), \
           float(np.mean(aucs_h)) if aucs_h else float('nan')


SPARSE_K = [8, 16, 32, 64, 96, 128, 192, 256, 384, 500]
DENSE_K = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]


def all_k(D, max_k=None):
    hi = D - 1
    if max_k: hi = min(hi, max_k)
    return list(range(1, hi + 1))


def hybrid_k(D):
    """All integers 1..D/4, then sparse log-spaced in [D/4, D-1].
    Concentrates feature density where the disentanglement signal lives (low rank)
    and avoids LR overfitting from too many redundant high-rank features."""
    cut = max(1, D // 4)
    lows = list(range(1, cut + 1))           # every integer 1..D/4
    # sparse high-K: log-ish spacing 1.5x steps from cut to D-1
    highs = []
    k = int(cut * 1.5)
    while k < D - 1:
        highs.append(k)
        k = int(k * 1.5)
    highs.append(D - 1)
    return lows + sorted(set(highs))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('--max-k', type=int, default=None,
                    help='cap K (default = D-1); useful to bound R50 D=2048')
    args = ap.parse_args()
    name = os.path.basename(args.npz).replace('.npz', '')
    print(f'\n=== {name} ===', flush=True)

    # First sparse for reference
    out_sparse = build_T1(args.npz, SPARSE_K)
    if out_sparse is None:
        print('SKIP: insufficient flips'); sys.exit(0)
    X_sp, y, fp, q, N, ic, ci, D = out_sparse
    a_l, a_h = cv_lr_hgb(X_sp, y)
    best_sp = max(a_l, a_h)
    print(f'  Δ={100*(q-fp):+.2f}pp  N={N} IC={ic} CI={ci}  D={D}', flush=True)
    print(f'  SPARSE (10 K)  : LR={a_l:.3f}  HGB={a_h:.3f}  best={best_sp:.3f}  feats={X_sp.shape[1]}', flush=True)

    # Dense canonical
    t0 = time.time()
    out_dense = build_T1(args.npz, DENSE_K)
    X_d, *_ = out_dense
    a_l, a_h = cv_lr_hgb(X_d, y)
    best_d = max(a_l, a_h)
    print(f'  DENSE  (16 K)  : LR={a_l:.3f}  HGB={a_h:.3f}  best={best_d:.3f}  feats={X_d.shape[1]}  Δsparse={best_d-best_sp:+.3f}  [{time.time()-t0:.0f}s]', flush=True)

    # All-K (every integer)
    K_full = all_k(D, max_k=args.max_k)
    t0 = time.time()
    out_full = build_T1(args.npz, K_full)
    X_f, *_ = out_full
    a_l, a_h = cv_lr_hgb(X_f, y)
    best_f = max(a_l, a_h)
    print(f'  ALL-K  ({len(K_full)} K): LR={a_l:.3f}  HGB={a_h:.3f}  best={best_f:.3f}  feats={X_f.shape[1]}  Δsparse={best_f-best_sp:+.3f}  [{time.time()-t0:.0f}s]', flush=True)

    # HYBRID: dense low-K, sparse high-K
    K_hyb = hybrid_k(D)
    t0 = time.time()
    out_h = build_T1(args.npz, K_hyb)
    X_h, *_ = out_h
    a_l, a_h = cv_lr_hgb(X_h, y)
    best_h = max(a_l, a_h)
    print(f'  HYBRID ({len(K_hyb)} K): LR={a_l:.3f}  HGB={a_h:.3f}  best={best_h:.3f}  feats={X_h.shape[1]}  Δsparse={best_h-best_sp:+.3f}  [{time.time()-t0:.0f}s]', flush=True)
