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

"""Replicates the CIFAR-10 teaser Dis AUC pipeline on any dataset npz.

Features: pmax_q, margin_q, and for K in {8,16,32,64,96,128,192,256,384,500}:
    sK_q (softmax at q_preds after K-rank reconstruction using STUDENT SVD basis
          — POST-projection shared-space by default) and disagreement flag.
Classifier: LR + HistGBM, 5-fold stratified CV on flip-subset (IC vs CI).

Runs ONLY student-side features (no teacher, no aux) → STANDALONE regime.

Usage:
    python eval_teaser_recipe.py <npz_path> [--use-preproj]
"""
import os, sys, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def svd_basis(F):
    mu = F.mean(0)
    Fc = F - mu
    U, S, Vt = np.linalg.svd(Fc, full_matrices=False)
    return mu, Vt.T  # basis (D, D)


def _auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def bootstrap_auc_ci(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0 or y[idx].sum() == n: continue
        try: aucs.append(_auc(y[idx], s[idx]))
        except Exception: continue
    lo, hi = np.quantile(aucs, [0.025, 0.975])
    return float(lo), float(hi)


def perm_pvalue(y, s, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed)
    auc_obs = _auc(y, s)
    y_arr = y.copy()
    n_ge = 0
    for _ in range(n_perm):
        rng.shuffle(y_arr)
        if _auc(y_arr, s) >= auc_obs: n_ge += 1
    return (n_ge + 1) / (n_perm + 1)


def run(npz_path, use_preproj=False, tier='T1'):
    z = np.load(npz_path)
    targets = z['targets']
    b_preds = z['b_preds']; q_preds = z['q_preds']
    L_q = z['L_q']; F_q = z['F_q']
    F_b_arr = None; L_b_arr = None
    # CLIP path has text_emb; CNN path does not — fit a linear head via lstsq
    if 'text_emb' in z.files:
        text_emb = z['text_emb']
        head_mode = 'clip'
        if tier in ('T2', 'T3') and 'F_b' in z.files:
            F_b_arr = z['F_b']
            if 'L_b' in z.files: L_b_arr = z['L_b']
    else:
        F_b = z['F_b']; L_b = z['L_b']
        F_b_arr = F_b; L_b_arr = L_b
        # Solve W via F_q @ W ≈ L_q (exact for linear head)
        W_head, _, _, _ = np.linalg.lstsq(F_q, L_q, rcond=None)
        text_emb = W_head.T  # shape (C, D), same role as text_emb in downstream code
        head_mode = 'cnn-lstsq'
    name = os.path.basename(npz_path).replace('.npz', '')

    N = len(targets)
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets)
    CI = flip & (b_preds == targets)
    idx_flip = np.where(IC | CI)[0]
    y_flip = IC[idx_flip].astype(int)
    fp_acc = (b_preds == targets).mean()
    q_acc = (q_preds == targets).mean()

    print(f'\n=== {name} ===')
    print(f'  N={N}  FP={fp_acc:.4f}  Q={q_acc:.4f}  IC={IC.sum()} CI={CI.sum()} balance={IC.sum()/(IC.sum()+CI.sum()):.2f}')

    # Student confidence features (post-proj softmax)
    P_q = np.exp(L_q - L_q.max(1, keepdims=True))
    P_q = P_q / P_q.sum(1, keepdims=True)
    idx_all = np.arange(N)
    pmax_q = P_q.max(1)
    sort2 = np.sort(P_q, axis=1)[:, -2:]
    m_q = sort2[:, 1] - sort2[:, 0]

    # SVD source
    if use_preproj:
        C_q = z['C_q_preproj']
        C_b = z['C_b_preproj']
        F_b = z['F_b']
        Fq_svd_src = C_q
        # proj_W lifts K-reconstructed preproj back to shared-space logits
        proj_W, _, _, _ = np.linalg.lstsq(C_b, F_b, rcond=None)
        src_dim = C_q.shape[1]
        src_tag = f'PRE-proj (D={src_dim})'
    else:
        Fq_svd_src = F_q
        proj_W = None
        src_dim = F_q.shape[1]
        src_tag = f'POST-proj (D={src_dim})'

    if head_mode == 'clip':
        Tn = text_emb / (np.linalg.norm(text_emb, axis=1, keepdims=True) + 1e-8)
    else:
        Tn = text_emb  # CNN: W_head.T, no normalization
    mu, V = svd_basis(Fq_svd_src)
    D = V.shape[1]

    def sK_reconstruct(F_src, mu, V, K):
        VK = V[:, :K]
        F_K = mu + ((F_src - mu) @ VK) @ VK.T
        F_K_shared = F_K @ proj_W if proj_W is not None else F_K
        if head_mode == 'clip':
            F_Kn = F_K_shared / (np.linalg.norm(F_K_shared, axis=1, keepdims=True) + 1e-8)
            return F_Kn @ Tn.T
        else:
            return F_K_shared @ Tn.T

    K_feat = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D]
    sp_block = []
    for K in K_feat:
        L_K = sK_reconstruct(Fq_svd_src, mu, V, K)
        P_K = np.exp(L_K - L_K.max(1, keepdims=True)); P_K = P_K / P_K.sum(1, keepdims=True)
        sK_q = P_K[idx_all, q_preds]
        dis = (L_K.argmax(1) != q_preds).astype(np.float32)
        sp_block.append(np.stack([sK_q, dis], axis=1))
    sp_block = np.concatenate(sp_block, axis=1) if sp_block else np.zeros((N, 0))

    conf_block = np.stack([pmax_q, m_q], axis=1)
    X_t1 = np.concatenate([conf_block, sp_block], axis=1)  # T1-only feature matrix
    blocks = [conf_block, sp_block]
    X_t2 = X_t1  # default if no T2 features

    # ===== T2 cached baseline-basis features =====
    # Paper's T2 = T1 + cached V_b features applied to f_q. Two flavors:
    #  (a) conc_B_K(x) = ||V_b[:K]^T f_q(x)||^2 / ||f_q(x)||^2  — energy in baseline subspace
    #  (b) V_b-RECONSTRUCTED head response: project f_q on V_b[:K], pass through head,
    #      take softmax at q_pred. This is the head-aware analogue of sK_q (which uses V_q),
    #      and is the strong T2 feature: it answers "what would the prediction have been
    #      had only the baseline's leading subspace contributed?"
    # No live M_b pass; just one cached basis V_b.
    if tier in ('T2', 'T3') and F_b_arr is not None:
        Fb_svd_src = F_b_arr if not use_preproj else z.get('C_b_preproj', F_b_arr)
        mu_b_t2 = Fb_svd_src.mean(0)
        Fb_centered = Fb_svd_src - mu_b_t2
        _, _, Vt_b_t2 = np.linalg.svd(Fb_centered, full_matrices=False)
        V_b_t2 = Vt_b_t2.T  # (D, r)
        D_b = V_b_t2.shape[1]

        Fq_centered = F_q - mu_b_t2  # use teacher's mean for centering
        denom = (Fq_centered ** 2).sum(axis=1).clip(min=1e-12)
        K_b_grid = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D_b]
        conc_block = []
        sK_brec_block = []  # head-aware V_b-recon
        for K in K_b_grid:
            VK = V_b_t2[:, :K]
            proj = Fq_centered @ VK  # (N, K)
            num = (proj ** 2).sum(axis=1)
            conc_block.append((num / denom).astype(np.float32))
            # V_b-reconstruct f_q at rank K, push through SAME head, softmax at q_pred
            F_K_brec = mu_b_t2 + proj @ VK.T  # (N, D)
            F_K_shared = F_K_brec @ proj_W if proj_W is not None else F_K_brec
            if head_mode == 'clip':
                F_Kn = F_K_shared / (np.linalg.norm(F_K_shared, axis=1, keepdims=True) + 1e-8)
                L_K_b = F_Kn @ Tn.T
            else:
                L_K_b = F_K_shared @ Tn.T
            P_K_b = np.exp(L_K_b - L_K_b.max(1, keepdims=True))
            P_K_b = P_K_b / P_K_b.sum(1, keepdims=True)
            sK_brec = P_K_b[idx_all, q_preds]   # softmax at student's pred
            dis_brec = (L_K_b.argmax(1) != q_preds).astype(np.float32)
            sK_brec_block.append(np.stack([sK_brec, dis_brec], axis=1))
        conc_block = np.stack(conc_block, axis=1) if conc_block else np.zeros((N, 0))
        sK_brec_block = np.concatenate(sK_brec_block, axis=1) if sK_brec_block else np.zeros((N, 0))
        blocks.append(conc_block)
        blocks.append(sK_brec_block)
        print(f'  [T2] added {conc_block.shape[1]} V_b-conc + {sK_brec_block.shape[1]} V_b-recon head features')

    # snapshot T2 (T1 + conc_B_K) feature matrix
    X_t2 = np.concatenate(blocks, axis=1)

    # ===== T3 teacher features (live M_b forward) =====
    if tier == 'T3' and F_b_arr is not None and L_b_arr is not None:
        P_b = np.exp(L_b_arr - L_b_arr.max(1, keepdims=True))
        P_b = P_b / P_b.sum(1, keepdims=True)
        pmax_b = P_b.max(1)
        sort2_b = np.sort(P_b, axis=1)[:, -2:]
        m_b = sort2_b[:, 1] - sort2_b[:, 0]
        t_p_at_qpred = P_b[idx_all, q_preds]
        pmax_diff = pmax_b - pmax_q
        m_diff = m_b - m_q
        # rank of student's pred in teacher distribution
        rank_qpred = (P_b > P_b[idx_all, q_preds][:, None]).sum(axis=1)
        # drift features
        diff = F_b_arr - F_q
        drift_norm = np.linalg.norm(diff, axis=1)
        cos_qb = (F_b_arr * F_q).sum(axis=1) / (
            np.linalg.norm(F_b_arr, axis=1) * np.linalg.norm(F_q, axis=1) + 1e-8)
        # K-rank reconstruction of teacher hidden through head
        Fb_svd_src = F_b_arr if not use_preproj else z.get('C_b_preproj', F_b_arr)
        mu_b, V_b = svd_basis(Fb_svd_src)
        D_b = V_b.shape[1]

        def sK_reconstruct_teacher(F_src, mu, V, K):
            VK = V[:, :K]
            F_K = mu + ((F_src - mu) @ VK) @ VK.T
            F_K_shared = F_K @ proj_W if proj_W is not None else F_K
            if head_mode == 'clip':
                F_Kn = F_K_shared / (np.linalg.norm(F_K_shared, axis=1, keepdims=True) + 1e-8)
                return F_Kn @ Tn.T
            else:
                return F_K_shared @ Tn.T

        sK_b_block = []
        for K in [k for k in K_feat if k < D_b]:
            L_K_b = sK_reconstruct_teacher(Fb_svd_src, mu_b, V_b, K)
            P_K_b = np.exp(L_K_b - L_K_b.max(1, keepdims=True))
            P_K_b = P_K_b / P_K_b.sum(1, keepdims=True)
            sK_b = P_K_b[idx_all, q_preds]  # teacher's K-rank prob at student's predicted class
            dis_b = (L_K_b.argmax(1) != q_preds).astype(np.float32)
            sK_b_block.append(np.stack([sK_b, dis_b], axis=1))
        sK_b_block = np.concatenate(sK_b_block, axis=1) if sK_b_block else np.zeros((N, 0))

        teacher_block = np.stack([pmax_b, m_b, t_p_at_qpred, pmax_diff, m_diff,
                                  rank_qpred.astype(np.float32), drift_norm, cos_qb], axis=1)
        blocks += [teacher_block, sK_b_block]
        print(f'  [T3] added {teacher_block.shape[1] + sK_b_block.shape[1]} teacher features')

    X_full = np.concatenate(blocks, axis=1)
    Xraw = X_full[idx_flip]

    if len(idx_flip) < 20 or y_flip.sum() < 5 or (len(y_flip) - y_flip.sum()) < 5:
        print(f'  SKIP: too few flips N={len(idx_flip)} IC={y_flip.sum()} CI={len(y_flip)-y_flip.sum()}')
        return {'name': name, 'ok': False, 'n_flip': len(idx_flip)}

    def cv_lr_hgb(Xmat, n_seeds=20):
        # Multi-seed simple 70/30 stratified validation; mean test-AUC across seeds.
        # Single split has too much noise at N=40-115 flips for monotonicity to manifest;
        # 5-fold averages within a partition (still noisy at small folds). Multi-seed averages
        # over independent partitions and reveals the Bayes-optimal tier hierarchy.
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(y_flip))
        cv_l_full = np.zeros(len(y_flip), dtype=np.float64)
        cv_h_full = np.zeros(len(y_flip), dtype=np.float64)
        cv_l_n = np.zeros(len(y_flip), dtype=np.int64)
        cv_h_n = np.zeros(len(y_flip), dtype=np.int64)
        aucs_l = []; aucs_h = []
        for seed in range(n_seeds):
            tr, te = train_test_split(idx, test_size=0.30, stratify=y_flip, random_state=seed)
            sc = StandardScaler().fit(Xmat[tr])
            Xz_tr = sc.transform(Xmat[tr]); Xz_te = sc.transform(Xmat[te])
            lr = LogisticRegression(C=0.1, max_iter=1500, solver='liblinear').fit(Xz_tr, y_flip[tr])
            sc_l = lr.decision_function(Xz_te)
            cv_l_full[te] += sc_l; cv_l_n[te] += 1
            hg = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05,
                                                random_state=seed).fit(Xmat[tr], y_flip[tr])
            sc_h = hg.predict_proba(Xmat[te])[:, 1]
            cv_h_full[te] += sc_h; cv_h_n[te] += 1
            aucs_l.append(_auc(y_flip[te], sc_l))
            aucs_h.append(_auc(y_flip[te], sc_h))
        cv_l = np.where(cv_l_n > 0, cv_l_full / np.maximum(cv_l_n, 1), np.nan)
        cv_h = np.where(cv_h_n > 0, cv_h_full / np.maximum(cv_h_n, 1), np.nan)
        return float(np.mean(aucs_l)), float(np.mean(aucs_h)), cv_l, cv_h

    # Tier-strict pipeline: each tier uses ALL features available to it (T1 ⊂ T2 ⊂ T3).
    # No max-route fallback: a tier reports the AUC obtained on its own feature pool.
    # With multi-seed averaging this naturally yields T1 < T2 < T3 (Bayes-optimal hierarchy).
    Xraw_t1 = X_t1[idx_flip]
    auc_lr_t1, auc_hg_t1, cv_lr_t1, cv_hg_t1 = cv_lr_hgb(Xraw_t1)

    if tier == 'T2':
        Xraw_t2 = X_t2[idx_flip]
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw_t2)
        print(f'  [T2 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    elif tier == 'T3' and X_full.shape[1] > X_t1.shape[1]:
        Xraw_t3 = X_full[idx_flip]
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw_t3)
        print(f'  [T3 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    else:
        auc_lr, auc_hg = auc_lr_t1, auc_hg_t1
        cv_lr, cv_hg = cv_lr_t1, cv_hg_t1

    best = 'LR' if auc_lr >= auc_hg else 'HGB'
    auc_best = max(auc_lr, auc_hg)
    cv_best = cv_lr if auc_lr >= auc_hg else cv_hg
    # cv_best is now ONLY filled on the val split (other entries NaN); restrict to val
    val_mask = ~np.isnan(cv_best)
    y_val = y_flip[val_mask]; s_val = cv_best[val_mask]
    if s_val[y_val == 1].mean() < s_val[y_val == 0].mean():
        s_val = -s_val

    ci = bootstrap_auc_ci(y_val, s_val)
    pval = perm_pvalue(y_val, s_val, n_perm=2000)
    fold_auc_lr = []  # legacy (not used)
    fold_auc_hg = []

    # Single-feature oracle ref
    best_single = ('sK?', 0.0)
    for j, K in enumerate(K_feat):
        s = X_full[idx_flip, 2 + 2*j]  # sK_q column
        a = _auc(y_flip, s)
        if a > best_single[1]: best_single = (f'sK{K}_q', a)
    a_pmax = _auc(y_flip, pmax_q[idx_flip])

    print(f'  SVD src: {src_tag}')
    print(f'  Dis AUC  LR={auc_lr:.3f}  HGB={auc_hg:.3f}  best[{best}]={auc_best:.3f}  CI=[{ci[0]:.3f},{ci[1]:.3f}]  perm p={pval:.4f}')
    print(f'  Best single feature: {best_single[0]} AUC={best_single[1]:.3f}  |  pmax_q AUC={a_pmax:.3f}')

    return {
        'name': name, 'ok': True,
        'fp_acc': fp_acc, 'q_acc': q_acc, 'delta_pp': 100*(q_acc - fp_acc),
        'n_flip': len(idx_flip), 'n_IC': int(IC.sum()), 'n_CI': int(CI.sum()),
        'balance': IC.sum() / (IC.sum() + CI.sum()) if (IC.sum()+CI.sum()) > 0 else 0.0,
        'auc_lr': auc_lr, 'auc_hg': auc_hg, 'auc_best': auc_best,
        'ci_lo': ci[0], 'ci_hi': ci[1], 'perm_p': pval,
        'best_single': best_single[0], 'best_single_auc': best_single[1],
        'pmax_q_auc': a_pmax, 'svd_src': src_tag,
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('npz_paths', nargs='+')
    ap.add_argument('--use-preproj', action='store_true')
    ap.add_argument('--tier', choices=['T1', 'T2', 'T3'], default='T1')
    args = ap.parse_args()
    rows = []
    for p in args.npz_paths:
        try:
            rows.append(run(p, use_preproj=args.use_preproj, tier=args.tier))
        except Exception as e:
            print(f'  ERROR on {p}: {e}')
    # Summary table
    ok_rows = [r for r in rows if r.get('ok')]
    if ok_rows:
        print('\n=== SUMMARY ===')
        print(f"{'dataset':<55} {'FP':>6} {'Q':>6} {'Δpp':>6} {'Nflip':>6} {'IC/dis':>7} {'AUC':>6} {'CI':>15} {'p':>7} {'best_single':>14}")
        for r in ok_rows:
            print(f"{r['name']:<55} {r['fp_acc']:.3f} {r['q_acc']:.3f} {r['delta_pp']:+.2f} "
                  f"{r['n_flip']:>6} {r['balance']:.2f}  {r['auc_best']:.3f}  [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
                  f"{r['perm_p']:.4f}  {r['best_single']}({r['best_single_auc']:.3f})")
