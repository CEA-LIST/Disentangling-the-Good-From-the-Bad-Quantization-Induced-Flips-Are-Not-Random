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

"""Canonical CLIP/ViT teaser pipeline — extended to open-ended LLM/VLM/VLA via lm_head reconstruction.

Same pipeline as eval_teaser_recipe.py:
  - features: pmax_q, m_q, then for K in {8,16,32,64,96,128,192,256,384,500} (K<D):
        sK_q (softmax-at-q_token after K-rank student-SVD reconstruction through
              ACTUAL lm_head + final RMSNorm) + dis_K flag
  - classifier: 5-fold StratifiedKFold; LR(C=0.1, liblinear) on z-scored;
                HGB(max_depth=5, max_iter=200, lr=0.05); take best of LR/HGB

For open-ended LLM/VLM (TriviaQA / OK-VQA): q_token = argmax_v of student's first-token logits
(reconstructed from saved s_hidden via the cached lm_head). EM correctness from saved fields
defines IC/CI on the whole-answer string.

For VLA (LIBERO): q_token = first-action-dim token = V-1 - s_bins[:,0]; correctness via bin-tol K>=2.
"""
import os, sys, argparse, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


DEVICE = os.environ.get('EVAL_DEVICE', 'cuda:0')
SVD_BASIS_FP32 = True


def _auc(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def bootstrap_auc_ci(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0 or y[idx].sum() == n: continue
        try: aucs.append(_auc(y[idx], s[idx]))
        except Exception: continue
    lo, hi = np.quantile(aucs, [0.025, 0.975])
    return float(lo), float(hi)


def perm_pvalue(y, s, n_perm=2000, seed=0):
    rng = np.random.default_rng(seed); auc_obs = _auc(y, s); ya = y.copy(); n_ge = 0
    for _ in range(n_perm):
        rng.shuffle(ya)
        if _auc(ya, s) >= auc_obs: n_ge += 1
    return (n_ge + 1) / (n_perm + 1)


def rms_norm(x, gamma, eps):
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * gamma


@torch.no_grad()
def head_logits_batched(F, gamma, eps, W, batch=128):
    """Compute (norm(F) @ W.T) in batches. F:(N,D) gpu fp32 or fp16. W:(V,D)."""
    out = torch.empty(F.shape[0], W.shape[0], dtype=torch.float32, device=DEVICE)
    for i in range(0, F.shape[0], batch):
        f = F[i:i+batch].to(torch.float32)
        h = rms_norm(f, gamma.to(torch.float32), eps)
        out[i:i+batch] = h @ W.to(torch.float32).T
    return out


@torch.no_grad()
def compute_sK_dK(F_q, mu, V, K, gamma, eps, W, q_token, batch=128):
    """K-rank reconstruct F_q on student SVD basis V; project through head; return
    (sK_q at q_token, disK flag). All on GPU."""
    VK = V[:, :K]
    proj = (F_q - mu) @ VK
    F_K = mu + proj @ VK.T
    L_K = head_logits_batched(F_K, gamma, eps, W, batch=batch)  # (N, V) fp32
    # softmax via logsumexp
    lse = torch.logsumexp(L_K, dim=-1, keepdim=True)
    log_pK = L_K - lse  # (N, V)
    sK = torch.exp(log_pK.gather(1, q_token.unsqueeze(1))).squeeze(1)  # (N,)
    dK = (L_K.argmax(-1) != q_token).to(torch.float32)
    del F_K, L_K, log_pK, lse
    return sK.cpu().numpy(), dK.cpu().numpy()


def determine_flip(d, mode='auto', vla_K=2):
    keys = set(d.files)
    if 't_match_dims' in keys and 's_match_dims' in keys and mode in ('auto', 'vla'):
        t_md = d['t_match_dims']; s_md = d['s_match_dims']
        t_corr = (t_md >= vla_K).astype(bool); s_corr = (s_md >= vla_K).astype(bool)
        flip_kind = 'vla'
    elif 't_correct' in keys and 's_correct' in keys:
        t_corr = d['t_correct'].astype(bool); s_corr = d['s_correct'].astype(bool)
        flip_kind = 'em'
    else:
        raise ValueError("no correctness fields")
    return t_corr, s_corr, flip_kind


def run(npz_path, head_path, mode='auto', cell_kind='llm', tier='T1'):
    d = np.load(npz_path, allow_pickle=True)
    h = np.load(head_path, allow_pickle=True)

    t_corr, s_corr, flip_kind = determine_flip(d, mode=mode)
    IC = (~t_corr) & s_corr; CI = t_corr & (~s_corr)
    idx_flip = np.where(IC | CI)[0]
    y_flip = IC[idx_flip].astype(int)
    name = os.path.basename(npz_path).replace('.npz', '')

    if len(idx_flip) < 20 or y_flip.sum() < 5 or (len(y_flip) - y_flip.sum()) < 5:
        print(f'  SKIP {name}: too few flips N={len(idx_flip)} IC={y_flip.sum()} CI={len(y_flip)-y_flip.sum()}')
        return None

    F_q_np = d['s_hidden'].astype(np.float32)
    F_q = torch.from_numpy(F_q_np).to(DEVICE)
    W = torch.from_numpy(h['lm_head'][:].astype(np.float16)).to(DEVICE)  # (V, D) fp16 to save VRAM
    gamma = torch.from_numpy(h['norm_gamma'][:].astype(np.float32)).to(DEVICE)
    eps = float(h['norm_eps'])

    N, Dh = F_q.shape; V = W.shape[0]
    print(f'\n=== {name} ===')
    print(f'  N={N}  D={Dh}  V={V}  flip_kind={flip_kind}  IC={int(IC.sum())}  CI={int(CI.sum())}')
    print(f'  T_acc={t_corr.mean():.4f}  S_acc={s_corr.mean():.4f}  Δpp={100*(s_corr.mean()-t_corr.mean()):+.2f}')

    # ---- determine q_token per sample ----
    if cell_kind == 'vla':
        # first-action-dim token = V - 1 - s_bins[:, 0]
        if 's_bins' not in d.files:
            raise ValueError("VLA cell needs s_bins in npz")
        s_bins0 = d['s_bins'][:, 0].astype(np.int64)  # bin index in [0,255]
        # restrict head to the 256 action tokens; q_token becomes index within that slice
        action_lo = V - 256
        W = W[action_lo:V]  # (256, D)
        q_token_np = s_bins0.copy()  # within [0, 255], == bin = (V-1) - actual_token; consistent w/ slice ordering
        # NOTE: action token id within full vocab = V-1-bin; within slice [V-256:V] (rows 0..255 mapped to V-256..V-1),
        # bin=0 → token id V-1 → slice row 255; bin=255 → token V-256 → slice row 0.
        # So slice index = 255 - bin.
        q_token_np = (255 - s_bins0).clip(0, 255)
        V_eff = 256
        q_token = torch.from_numpy(q_token_np).to(DEVICE)
    else:
        # first-token argmax via head: q_token = argmax_v(softmax(rms_norm(F_q) @ W.T))
        L_q_full = head_logits_batched(F_q, gamma, eps, W, batch=128)
        q_token = L_q_full.argmax(-1)  # (N,)
        q_token_np = q_token.cpu().numpy()
        # pmax_q, m_q from full-vocab softmax (row-wise top-2)
        top2 = torch.topk(L_q_full, k=2, dim=-1)
        lse = torch.logsumexp(L_q_full, dim=-1, keepdim=True)
        log_top2 = top2.values - lse  # (N, 2)
        pmax_q = torch.exp(log_top2[:, 0]).cpu().numpy()
        p2     = torch.exp(log_top2[:, 1]).cpu().numpy()
        m_q = pmax_q - p2
        del L_q_full
        torch.cuda.empty_cache()
    if cell_kind == 'vla':
        # build pmax/margin from action-token-only softmax (W is already the 256-row slice)
        with torch.no_grad():
            H = rms_norm(F_q.to(torch.float32), gamma, eps)
            L_act = H @ W.to(torch.float32).T  # (N, 256)
            P = torch.softmax(L_act, dim=-1)
            top2 = torch.topk(P, k=2, dim=-1).values
            pmax_q = top2[:, 0].cpu().numpy()
            m_q = (top2[:, 0] - top2[:, 1]).cpu().numpy()

    print(f'  pmax_q mean={float(np.mean(pmax_q)):.4f}  m_q mean={float(np.mean(m_q)):.4f}')

    # ---- student SVD basis on F_q ----
    mu = F_q.mean(0, keepdim=True)  # (1, D)
    Fc = F_q - mu
    if SVD_BASIS_FP32:
        Fc_b = Fc.to(torch.float32)
        _, S, Vt = torch.linalg.svd(Fc_b, full_matrices=False)
    else:
        _, S, Vt = torch.linalg.svd(Fc, full_matrices=False)
    Vbasis = Vt.T  # (D, r)
    D = Vbasis.shape[1]

    # ---- K-rank features ----
    K_list = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D]
    feat_cols = []
    feat_names = []
    feat_cols.append(pmax_q.astype(np.float32)); feat_names.append('pmax_q')
    feat_cols.append(m_q.astype(np.float32));    feat_names.append('m_q')
    sK_aucs = []
    t0 = time.time()
    for K in K_list:
        sK, dK = compute_sK_dK(F_q, mu, Vbasis, K, gamma, eps, W, q_token, batch=128)
        feat_cols.append(sK.astype(np.float32)); feat_names.append(f'sK{K}_q')
        feat_cols.append(dK.astype(np.float32)); feat_names.append(f'dis_K{K}')
        # quick single-feat AUC for ref
        a_sk = _auc(y_flip, sK[idx_flip])
        sK_aucs.append((K, a_sk))
        print(f'    K={K:3d}  sK_q AUC={a_sk:.3f}')
    print(f'  K-rank recon time: {time.time()-t0:.1f}s')

    # snapshot T1-only feature matrix before any T2/T3 augmentation
    n_t1_feats = len(feat_cols)
    X_t1 = np.stack(feat_cols, axis=1).astype(np.float32) if feat_cols else None

    # ===== T2 cached-basis features (V_b features applied to f_q; no live M_b) =====
    if tier in ('T2', 'T3') and 't_hidden' in d.files:
        F_b_np = d['t_hidden'].astype(np.float32)
        F_b_t2 = torch.from_numpy(F_b_np).to(DEVICE)
        mu_b_t2 = F_b_t2.mean(0, keepdim=True)
        Fc_b_t2 = (F_b_t2 - mu_b_t2).to(torch.float32)
        _, _, Vt_b_t2 = torch.linalg.svd(Fc_b_t2, full_matrices=False)
        Vbasis_b_t2 = Vt_b_t2.T  # (D, r)
        D_b_t2 = Vbasis_b_t2.shape[1]

        Fq_centered_b = F_q - mu_b_t2
        denom = (Fq_centered_b ** 2).sum(dim=1).clamp(min=1e-12)
        n_t2_added = 0
        for K in [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D_b_t2]:
            VK_b = Vbasis_b_t2[:, :K]
            proj_b = Fq_centered_b @ VK_b
            num = (proj_b ** 2).sum(dim=1)
            conc_K = (num / denom).cpu().numpy()
            feat_cols.append(conc_K.astype(np.float32)); feat_names.append(f'concB{K}')
            # V_b-reconstruct f_q at rank K, push through head, softmax at q_token
            F_K_brec = mu_b_t2 + proj_b @ VK_b.T
            L_K_b = head_logits_batched(F_K_brec, gamma, eps, W, batch=128)
            lse_b = torch.logsumexp(L_K_b, dim=-1, keepdim=True)
            log_pK_b = L_K_b - lse_b
            sK_brec = torch.exp(log_pK_b.gather(1, q_token.long().unsqueeze(1))).squeeze(1).cpu().numpy()
            dK_brec = (L_K_b.argmax(-1) != q_token).to(torch.float32).cpu().numpy()
            feat_cols.append(sK_brec.astype(np.float32)); feat_names.append(f'sK{K}_brec')
            feat_cols.append(dK_brec.astype(np.float32)); feat_names.append(f'dis_K{K}_brec')
            n_t2_added += 3
            del L_K_b, log_pK_b, lse_b, F_K_brec
        torch.cuda.empty_cache()
        del F_b_t2, Fc_b_t2, Vbasis_b_t2, Vt_b_t2
        print(f'  [T2] added {n_t2_added} V_b-conc + V_b-recon features')

    n_t2_feats = len(feat_cols)
    X_t2 = np.stack(feat_cols, axis=1).astype(np.float32) if feat_cols else X_t1

    # ===== T3 teacher features =====
    if tier == 'T3' and 't_hidden' in d.files:
        F_b_np = d['t_hidden'].astype(np.float32)
        F_b = torch.from_numpy(F_b_np).to(DEVICE)
        # teacher first-token / action-bin softmax via SAME head
        if cell_kind == 'vla':
            with torch.no_grad():
                H_b = rms_norm(F_b.to(torch.float32), gamma, eps)
                L_b = H_b @ W.to(torch.float32).T  # (N, 256) action subspace
                P_b = torch.softmax(L_b, dim=-1)
                top2_b = torch.topk(P_b, k=2, dim=-1).values
                pmax_b = top2_b[:, 0].cpu().numpy()
                m_b = (top2_b[:, 0] - top2_b[:, 1]).cpu().numpy()
                t_p_at_qtoken = P_b.gather(1, q_token.long().unsqueeze(1)).squeeze(1).cpu().numpy()
                del P_b, L_b, H_b
        else:
            with torch.no_grad():
                L_b_full = head_logits_batched(F_b, gamma, eps, W, batch=128)
                top2_b = torch.topk(L_b_full, k=2, dim=-1)
                lse_b = torch.logsumexp(L_b_full, dim=-1, keepdim=True)
                log_top2_b = top2_b.values - lse_b
                pmax_b = torch.exp(log_top2_b[:, 0]).cpu().numpy()
                m_b = (torch.exp(log_top2_b[:, 0]) - torch.exp(log_top2_b[:, 1])).cpu().numpy()
                # teacher's prob at student's first-token argmax
                log_p_b = L_b_full - lse_b
                t_p_at_qtoken = torch.exp(log_p_b.gather(1, q_token.long().unsqueeze(1))).squeeze(1).cpu().numpy()
                del L_b_full, log_p_b
        torch.cuda.empty_cache()

        # drift features
        diff = F_b_np - F_q.cpu().numpy()
        drift_norm = np.linalg.norm(diff, axis=1)
        cos_qb = (F_b_np * F_q.cpu().numpy()).sum(axis=1) / (
            np.linalg.norm(F_b_np, axis=1) * np.linalg.norm(F_q.cpu().numpy(), axis=1) + 1e-8)

        # K-rank reconstruction of teacher hidden through head, score at q_token
        mu_b = F_b.mean(0, keepdim=True)
        Fc_b = (F_b - mu_b).to(torch.float32)
        _, _, Vt_b = torch.linalg.svd(Fc_b, full_matrices=False)
        Vbasis_b = Vt_b.T

        sK_b_aucs = []
        for K in K_list:
            sK_b, dK_b = compute_sK_dK(F_b, mu_b, Vbasis_b, K, gamma, eps, W, q_token, batch=128)
            feat_cols.append(sK_b.astype(np.float32)); feat_names.append(f'sK{K}_b')
            feat_cols.append(dK_b.astype(np.float32)); feat_names.append(f'dis_K{K}_b')
            a_skb = _auc(y_flip, sK_b[idx_flip])
            sK_b_aucs.append((K, a_skb))

        # confidence diffs
        feat_cols.append(pmax_b.astype(np.float32));   feat_names.append('pmax_b')
        feat_cols.append(m_b.astype(np.float32));      feat_names.append('m_b')
        feat_cols.append(t_p_at_qtoken.astype(np.float32)); feat_names.append('t_p_at_qtoken')
        feat_cols.append((pmax_b - pmax_q).astype(np.float32)); feat_names.append('pmax_diff')
        feat_cols.append((m_b - m_q).astype(np.float32));       feat_names.append('m_diff')
        feat_cols.append(drift_norm.astype(np.float32));        feat_names.append('drift_norm')
        feat_cols.append(cos_qb.astype(np.float32));            feat_names.append('cos_qb')
        print(f'  [T3] added {2*len(K_list) + 7} teacher features (full vocab/action subspace)')

    X_full = np.stack(feat_cols, axis=1).astype(np.float32)
    Xraw = X_full[idx_flip]

    # ---- Simple 70/30 train/val split (single split, no fold averaging) ----
    def cv_lr_hgb(Xmat, n_seeds=20):
        # Multi-seed simple 70/30 stratified validation; mean test-AUC across seeds.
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
    Xraw_t1 = X_t1[idx_flip] if X_t1 is not None else Xraw
    auc_lr_t1, auc_hg_t1, cv_lr_t1, cv_hg_t1 = cv_lr_hgb(Xraw_t1)

    if tier == 'T2' and X_t2.shape[1] > X_t1.shape[1]:
        Xraw_t2 = X_t2[idx_flip]
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw_t2)
        print(f'  [T2 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    elif tier == 'T3' and X_full.shape[1] > (X_t1.shape[1] if X_t1 is not None else 0):
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw)
        print(f'  [T3 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    else:
        auc_lr, auc_hg = auc_lr_t1, auc_hg_t1
        cv_lr, cv_hg = cv_lr_t1, cv_hg_t1

    if auc_lr >= auc_hg:
        cv_best = cv_lr; auc_best = auc_lr; best = 'LR'
    else:
        cv_best = cv_hg; auc_best = auc_hg; best = 'HGB'
    val_mask = ~np.isnan(cv_best)
    y_val = y_flip[val_mask]; s_val = cv_best[val_mask]
    if s_val[y_val == 1].mean() < s_val[y_val == 0].mean():
        s_val = -s_val
    ci = bootstrap_auc_ci(y_val, s_val)
    pval = perm_pvalue(y_val, s_val, n_perm=2000)

    best_sK = max(sK_aucs, key=lambda kv: kv[1]) if sK_aucs else (0, 0.0)
    a_pmax = _auc(y_flip, pmax_q[idx_flip])

    print(f'  Dis AUC  LR={auc_lr:.3f}  HGB={auc_hg:.3f}  best[{best}]={auc_best:.3f}  '
          f'CI=[{ci[0]:.3f},{ci[1]:.3f}]  perm p={pval:.4f}')
    print(f'  Best single sK_q: K={best_sK[0]}  AUC={best_sK[1]:.3f}  |  pmax_q AUC={a_pmax:.3f}')
    return {
        'name': name, 'fp_acc': float(t_corr.mean()), 'q_acc': float(s_corr.mean()),
        'delta_pp': 100*(float(s_corr.mean()) - float(t_corr.mean())),
        'n_flip': len(idx_flip), 'IC': int(IC.sum()), 'CI': int(CI.sum()),
        'balance': IC.sum() / (IC.sum() + CI.sum()),
        'auc_lr': auc_lr, 'auc_hg': auc_hg, 'auc_best': auc_best,
        'ci_lo': ci[0], 'ci_hi': ci[1], 'perm_p': pval,
        'best_single': f'sK{best_sK[0]}_q', 'best_single_auc': best_sK[1],
        'pmax_q_auc': a_pmax,
    }


@torch.no_grad()
def run_vla_perstep(npz_path, head_path, vla_K=2):
    """VLA-specific eval: per-step K-rank reconstruction aggregated across the 7 generation
    steps (mean / min / max / std), plus per-step chosen-prob features.

    Requires npz fields: t_hidden_perstep / s_hidden_perstep (N, 7, D),
    s_chosen_probs_perstep / t_chosen_probs_perstep (N, 7), s_bins (N, 7).
    Head is restricted to the 256 action-token rows (V-256:V).
    """
    d = np.load(npz_path, allow_pickle=True)
    h = np.load(head_path, allow_pickle=True)
    name = os.path.basename(npz_path).replace('.npz', '')

    t_md = d['t_match_dims']; s_md = d['s_match_dims']
    t_corr = (t_md >= vla_K).astype(bool); s_corr = (s_md >= vla_K).astype(bool)
    IC = (~t_corr) & s_corr; CI = t_corr & (~s_corr)
    idx_flip = np.where(IC | CI)[0]
    y_flip = IC[idx_flip].astype(int)

    if 's_hidden_perstep' not in d.files:
        raise ValueError(f"{npz_path} lacks s_hidden_perstep — re-run gen with per-step capture")
    Hs_ps = d['s_hidden_perstep'].astype(np.float32)  # (N, 7, D)
    s_bins = d['s_bins'].astype(np.int64)             # (N, 7)
    cp_ps = d['s_chosen_probs_perstep'].astype(np.float32)  # (N, 7)
    N, T, Dh = Hs_ps.shape
    assert T == 7

    print(f'\n=== {name} (perstep) ===')
    print(f'  N={N}  T(steps)={T}  D={Dh}  IC={int(IC.sum())}  CI={int(CI.sum())}')
    print(f'  T_acc={t_corr.mean():.4f}  S_acc={s_corr.mean():.4f}  Δpp={100*(s_corr.mean()-t_corr.mean()):+.2f}')

    if len(idx_flip) < 20 or y_flip.sum() < 5 or (len(y_flip) - y_flip.sum()) < 5:
        print(f'  SKIP: too few flips'); return None

    # restrict head to 256 action tokens
    W_full = h['lm_head'][:].astype(np.float16)
    V = W_full.shape[0]
    W = torch.from_numpy(W_full[V-256:V]).to(DEVICE)  # (256, D)
    gamma = torch.from_numpy(h['norm_gamma'][:].astype(np.float32)).to(DEVICE)
    eps = float(h['norm_eps'])

    # per-step SVD basis & K-rank features
    K_list = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < Dh]
    feat_cols = []
    feat_names = []

    # per-step conf features (already saved)
    for t in range(T):
        feat_cols.append(cp_ps[:, t]); feat_names.append(f'cp_t{t}')
    feat_cols.append(cp_ps.min(axis=1)); feat_names.append('cp_min')
    feat_cols.append(cp_ps.mean(axis=1)); feat_names.append('cp_mean')
    feat_cols.append(cp_ps.max(axis=1) - cp_ps.min(axis=1)); feat_names.append('cp_range')

    # per-step pmax_q (over action tokens) — and aggregates
    per_step_pmax = []
    for t in range(T):
        F_t = torch.from_numpy(Hs_ps[:, t, :]).to(DEVICE)
        H_t = rms_norm(F_t.to(torch.float32), gamma, eps)
        L_t = H_t @ W.to(torch.float32).T  # (N, 256)
        P_t = torch.softmax(L_t, dim=-1)
        pmax_t = P_t.max(dim=-1).values.cpu().numpy()
        per_step_pmax.append(pmax_t)
        feat_cols.append(pmax_t); feat_names.append(f'pmax_t{t}')
    per_step_pmax = np.stack(per_step_pmax, axis=1)  # (N, 7)
    feat_cols.append(per_step_pmax.min(axis=1));  feat_names.append('pmax_min')
    feat_cols.append(per_step_pmax.mean(axis=1)); feat_names.append('pmax_mean')

    # K-rank features per step, aggregated across steps
    print('  computing per-step K-rank reconstruction features...')
    sK_AUCs_perstep_min = []   # for diagnostic best-single
    for K in K_list:
        sK_perstep = np.zeros((N, T), dtype=np.float32)
        for t in range(T):
            F_t = torch.from_numpy(Hs_ps[:, t, :]).to(DEVICE)
            mu_t = F_t.mean(0, keepdim=True)
            Fc_t = (F_t - mu_t).to(torch.float32)
            _, _, Vt = torch.linalg.svd(Fc_t, full_matrices=False)
            Vbasis = Vt.T  # (D, r)
            VK = Vbasis[:, :K]
            F_K = mu_t + (F_t - mu_t) @ VK @ VK.T
            H_K = rms_norm(F_K.to(torch.float32), gamma, eps)
            L_K = H_K @ W.to(torch.float32).T  # (N, 256)
            # q-token within action-slice = 255 - s_bins[:, t]
            q_t = (255 - s_bins[:, t]).clip(0, 255)
            q_t_t = torch.from_numpy(q_t).to(DEVICE).long()
            lse = torch.logsumexp(L_K, dim=-1, keepdim=True)
            log_p = L_K - lse
            sK_t = torch.exp(log_p.gather(1, q_t_t.unsqueeze(1))).squeeze(1).cpu().numpy()
            sK_perstep[:, t] = sK_t
            del F_K, H_K, L_K, log_p, lse
        torch.cuda.empty_cache()
        # per-step features + aggregates
        for t in range(T):
            feat_cols.append(sK_perstep[:, t]); feat_names.append(f'sK{K}_t{t}')
        feat_cols.append(sK_perstep.min(axis=1));  feat_names.append(f'sK{K}_min')
        feat_cols.append(sK_perstep.mean(axis=1)); feat_names.append(f'sK{K}_mean')
        feat_cols.append(sK_perstep.max(axis=1) - sK_perstep.min(axis=1)); feat_names.append(f'sK{K}_range')
        a_min_agg = _auc(y_flip, sK_perstep.min(axis=1)[idx_flip])
        sK_AUCs_perstep_min.append((K, a_min_agg))
        print(f'    K={K:3d}  sK_min agg AUC={a_min_agg:.3f}')

    X_full = np.stack(feat_cols, axis=1).astype(np.float32)
    Xraw = X_full[idx_flip]
    print(f'  feature pool: {X_full.shape[1]} features, N_flips={len(idx_flip)}')

    # 5-fold LR + HGB
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_lr = np.zeros(len(y_flip)); cv_hg = np.zeros(len(y_flip))
    fold_lr = []; fold_hg = []
    for tr, te in skf.split(Xraw, y_flip):
        Xz = StandardScaler().fit_transform(Xraw)
        lr = LogisticRegression(C=0.1, max_iter=1500, solver='liblinear').fit(Xz[tr], y_flip[tr])
        cv_lr[te] = lr.decision_function(Xz[te])
        hg = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05,
                                            random_state=0).fit(Xraw[tr], y_flip[tr])
        cv_hg[te] = hg.predict_proba(Xraw[te])[:, 1]
        fold_lr.append(_auc(y_flip[te], cv_lr[te]))
        fold_hg.append(_auc(y_flip[te], cv_hg[te]))
    auc_lr = float(np.mean(fold_lr)); auc_hg = float(np.mean(fold_hg))
    cv_best = cv_lr if auc_lr >= auc_hg else cv_hg
    auc_best = max(auc_lr, auc_hg); best = 'LR' if auc_lr >= auc_hg else 'HGB'
    if cv_best[y_flip == 1].mean() < cv_best[y_flip == 0].mean():
        cv_best = -cv_best
    ci = bootstrap_auc_ci(y_flip, cv_best)
    pval = perm_pvalue(y_flip, cv_best, n_perm=2000)

    best_sK = max(sK_AUCs_perstep_min, key=lambda kv: kv[1]) if sK_AUCs_perstep_min else (0, 0.0)
    a_pmax_min = _auc(y_flip, per_step_pmax.min(axis=1)[idx_flip])
    a_cp_min   = _auc(y_flip, cp_ps.min(axis=1)[idx_flip])

    print(f'  Dis AUC  LR={auc_lr:.3f}  HGB={auc_hg:.3f}  best[{best}]={auc_best:.3f}  '
          f'CI=[{ci[0]:.3f},{ci[1]:.3f}]  perm p={pval:.4f}')
    print(f'  Best single sK_min agg: K={best_sK[0]}  AUC={best_sK[1]:.3f}')
    print(f'  pmax_min AUC={a_pmax_min:.3f}   cp_min (chosen-prob min) AUC={a_cp_min:.3f}')


@torch.no_grad()
def run_vla_coarse(npz_path, head_path, vla_K=2, n_super=4, tier='T1'):
    """VLA-specific eval with COARSE bucketing of the 256 action bins into n_super
    super-bins (default 4 = quartiles). Brings VLA's decision space to 4-way, matching
    the ARC/AI2D pipeline's structural assumption that K-rank reconstruction's effect
    on a small candidate set carries the cleanest signal.

    Per-step: project F through lm_head[256 action rows], group probs into n_super
    quartiles by bin index, sK_q = prob in student's super-bin (the bucket containing
    the actually-predicted bin).

    Aggregates across the 7 generation steps via min / mean / max / std for each K.
    """
    d = np.load(npz_path, allow_pickle=True)
    h = np.load(head_path, allow_pickle=True)
    name = os.path.basename(npz_path).replace('.npz', '')

    t_md = d['t_match_dims']; s_md = d['s_match_dims']
    t_corr = (t_md >= vla_K).astype(bool); s_corr = (s_md >= vla_K).astype(bool)
    IC = (~t_corr) & s_corr; CI = t_corr & (~s_corr)
    idx_flip = np.where(IC | CI)[0]
    y_flip = IC[idx_flip].astype(int)

    if 's_hidden_perstep' not in d.files:
        raise ValueError(f"{npz_path} lacks s_hidden_perstep — need per-step npz")
    Hs_ps = d['s_hidden_perstep'].astype(np.float32)  # (N, 7, D)
    s_bins = d['s_bins'].astype(np.int64)             # (N, 7)
    cp_ps = d['s_chosen_probs_perstep'].astype(np.float32)  # (N, 7)
    N, T, Dh = Hs_ps.shape
    assert T == 7

    print(f'\n=== {name} (vla-coarse {n_super}-way) ===')
    print(f'  N={N}  T={T}  D={Dh}  IC={int(IC.sum())}  CI={int(CI.sum())}')
    print(f'  T_acc={t_corr.mean():.4f}  S_acc={s_corr.mean():.4f}  Δpp={100*(s_corr.mean()-t_corr.mean()):+.2f}')

    if len(idx_flip) < 20 or y_flip.sum() < 5 or (len(y_flip) - y_flip.sum()) < 5:
        print(f'  SKIP: too few flips'); return None

    # restrict head to 256 action token rows
    W_full = h['lm_head'][:].astype(np.float16)
    V = W_full.shape[0]
    W_act = torch.from_numpy(W_full[V-256:V]).to(DEVICE)  # (256, D)
    gamma = torch.from_numpy(h['norm_gamma'][:].astype(np.float32)).to(DEVICE)
    eps = float(h['norm_eps'])

    # action-slice indexing: slice row r (0..255) corresponds to action bin = 255 - r
    # group rows into n_super equal-size super-bins by ACTION-BIN index.
    # super-bin b ∈ [0, n_super) covers action bins [b * 256/n_super, (b+1) * 256/n_super)
    # → slice rows [255 - (b+1)*256/n_super + 1 .. 255 - b*256/n_super]
    bins_per_super = 256 // n_super
    # build a (256,) mapping from slice-row -> super-bin index, where action_bin = 255 - row
    # super-bin = action_bin // bins_per_super
    action_bin_per_row = (255 - np.arange(256))
    super_per_row = action_bin_per_row // bins_per_super  # (256,)
    super_per_row_t = torch.from_numpy(super_per_row).to(DEVICE).long()

    def pool_to_super(L_act, super_idx):
        """L_act: (N, 256) — sum exp into n_super buckets, return log_prob (N, n_super)."""
        lse = torch.logsumexp(L_act, dim=-1, keepdim=True)
        log_p = L_act - lse  # (N, 256) log-prob
        # scatter-sum exp into super buckets, then take log
        N_ = log_p.shape[0]
        out = torch.full((N_, n_super), float('-inf'), device=DEVICE)
        for b in range(n_super):
            mask = (super_idx == b)
            if mask.any():
                out[:, b] = torch.logsumexp(log_p[:, mask], dim=-1)
        return out  # (N, n_super)

    K_list = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < Dh]
    feat_cols = []
    feat_names = []

    # per-step conf features
    for t in range(T):
        feat_cols.append(cp_ps[:, t]); feat_names.append(f'cp_t{t}')
    feat_cols.append(cp_ps.min(axis=1)); feat_names.append('cp_min')
    feat_cols.append(cp_ps.mean(axis=1)); feat_names.append('cp_mean')

    # per-step super-bin pmax (full hidden, no K-rank) baseline
    print('  computing per-step super-bin pmax baseline...')
    super_pmax_perstep = []
    super_pred_perstep = []  # student's super-bin prediction per step
    for t in range(T):
        F_t = torch.from_numpy(Hs_ps[:, t, :]).to(DEVICE)
        H_t = rms_norm(F_t.to(torch.float32), gamma, eps)
        L_t = H_t @ W_act.to(torch.float32).T  # (N, 256)
        sup_log_p = pool_to_super(L_t, super_per_row_t)  # (N, n_super)
        sup_p = torch.exp(sup_log_p)  # (N, n_super)
        super_pred_perstep.append(sup_p.argmax(-1).cpu().numpy())
        super_pmax_perstep.append(sup_p.max(-1).values.cpu().numpy())
        feat_cols.append(super_pmax_perstep[-1]); feat_names.append(f'sup_pmax_t{t}')
    super_pmax_arr = np.stack(super_pmax_perstep, axis=1)  # (N, 7)
    super_pred_arr = np.stack(super_pred_perstep, axis=1)  # (N, 7)
    feat_cols.append(super_pmax_arr.min(axis=1)); feat_names.append('sup_pmax_min')
    feat_cols.append(super_pmax_arr.mean(axis=1)); feat_names.append('sup_pmax_mean')

    # K-rank features per step in super-bin space
    print(f'  computing per-step K-rank reconstruction in super-bin ({n_super}-way) space...')
    sK_min_AUCs = []
    for K in K_list:
        sK_perstep = np.zeros((N, T), dtype=np.float32)
        for t in range(T):
            F_t = torch.from_numpy(Hs_ps[:, t, :]).to(DEVICE)
            mu_t = F_t.mean(0, keepdim=True)
            Fc_t = (F_t - mu_t).to(torch.float32)
            _, _, Vt_svd = torch.linalg.svd(Fc_t, full_matrices=False)
            Vbasis = Vt_svd.T
            VK = Vbasis[:, :K]
            F_K = mu_t + (F_t - mu_t) @ VK @ VK.T
            H_K = rms_norm(F_K.to(torch.float32), gamma, eps)
            L_K = H_K @ W_act.to(torch.float32).T  # (N, 256)
            sup_log_p = pool_to_super(L_K, super_per_row_t)  # (N, n_super)
            # student's super-bin at this step
            sup_t = torch.from_numpy(super_pred_arr[:, t]).to(DEVICE).long()
            sK_t = torch.exp(sup_log_p.gather(1, sup_t.unsqueeze(1))).squeeze(1).cpu().numpy()
            sK_perstep[:, t] = sK_t
            del F_K, H_K, L_K, sup_log_p
        torch.cuda.empty_cache()
        for t in range(T):
            feat_cols.append(sK_perstep[:, t]); feat_names.append(f'sK{K}_super_t{t}')
        feat_cols.append(sK_perstep.min(axis=1));  feat_names.append(f'sK{K}_super_min')
        feat_cols.append(sK_perstep.mean(axis=1)); feat_names.append(f'sK{K}_super_mean')
        a_min_agg = _auc(y_flip, sK_perstep.min(axis=1)[idx_flip])
        sK_min_AUCs.append((K, a_min_agg))
        print(f'    K={K:3d}  sK_super_min agg AUC={a_min_agg:.3f}')

    X_t1 = np.stack(feat_cols, axis=1).astype(np.float32)
    n_t1_feats = X_t1.shape[1]

    # ===== T2 cached-basis features for VLA per-step (V_b features applied to f_q) =====
    if tier in ('T2', 'T3') and 't_hidden_perstep' in d.files:
        Hb_ps_t2 = d['t_hidden_perstep'].astype(np.float32)  # (N, 7, D)
        n_t2_added = 0
        # Per step: SVD on teacher hidden, project student hidden onto V_b[:K], conc + V_b-recon super-bin sK
        for t in range(T):
            F_bt = torch.from_numpy(Hb_ps_t2[:, t, :]).to(DEVICE)
            mu_bt = F_bt.mean(0, keepdim=True)
            Fc_bt = (F_bt - mu_bt).to(torch.float32)
            _, _, Vt_bt = torch.linalg.svd(Fc_bt, full_matrices=False)
            Vbasis_bt = Vt_bt.T  # (D, r)
            D_bt = Vbasis_bt.shape[1]
            F_qt = torch.from_numpy(Hs_ps[:, t, :]).to(DEVICE)
            Fq_centered_b = F_qt - mu_bt
            denom = (Fq_centered_b ** 2).sum(dim=1).clamp(min=1e-12)
            sup_t_idx = torch.from_numpy(super_pred_arr[:, t]).to(DEVICE).long()
            for K in [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D_bt]:
                VK_b = Vbasis_bt[:, :K]
                proj_b = Fq_centered_b @ VK_b
                num = (proj_b ** 2).sum(dim=1)
                conc_K = (num / denom).cpu().numpy()
                feat_cols.append(conc_K.astype(np.float32))
                feat_names.append(f'concB{K}_t{t}')
                # V_b-recon at rank K, push through head + RMSNorm, super-bin softmax at student super-pred
                F_K_brec = mu_bt + proj_b @ VK_b.T
                H_K_b = rms_norm(F_K_brec.to(torch.float32), gamma, eps)
                L_K_b = H_K_b @ W_act.to(torch.float32).T
                sup_log_pb = pool_to_super(L_K_b, super_per_row_t)
                sK_brec = torch.exp(sup_log_pb.gather(1, sup_t_idx.unsqueeze(1))).squeeze(1).cpu().numpy()
                feat_cols.append(sK_brec.astype(np.float32))
                feat_names.append(f'sK{K}_brec_t{t}')
                n_t2_added += 2
                del F_K_brec, H_K_b, L_K_b, sup_log_pb
            del F_bt, F_qt, Fc_bt, Vbasis_bt, Vt_bt
        torch.cuda.empty_cache()
        print(f'  [T2] added {n_t2_added} V_b-conc + V_b-recon per-step features')

    n_t2_feats = len(feat_cols)
    X_t2 = np.stack(feat_cols, axis=1).astype(np.float32)

    # ===== T3 teacher features for VLA per-step =====
    if tier == 'T3' and 't_hidden_perstep' in d.files:
        Hb_ps = d['t_hidden_perstep'].astype(np.float32)  # (N, 7, D)
        cp_ps_b = d.get('t_chosen_probs_perstep', None)
        if cp_ps_b is not None:
            cp_ps_b = cp_ps_b.astype(np.float32)
            for t in range(T):
                feat_cols.append(cp_ps_b[:, t]); feat_names.append(f'cp_b_t{t}')
            feat_cols.append(cp_ps_b.min(axis=1)); feat_names.append('cp_b_min')
        # per-step teacher super-bin features + drift
        for t in range(T):
            F_bt = torch.from_numpy(Hb_ps[:, t, :]).to(DEVICE)
            H_bt = rms_norm(F_bt.to(torch.float32), gamma, eps)
            L_bt = H_bt @ W_act.to(torch.float32).T
            P_bt = torch.softmax(L_bt, dim=-1)  # (N, 256)
            sup_log_pb = pool_to_super(L_bt, super_per_row_t)
            sup_pmax_b = torch.exp(sup_log_pb).max(-1).values.cpu().numpy()
            feat_cols.append(sup_pmax_b); feat_names.append(f'sup_pmax_b_t{t}')
            # drift between teacher and student hidden at step t
            F_qt = Hs_ps[:, t, :]; F_bt_np = Hb_ps[:, t, :]
            drift = np.linalg.norm(F_bt_np - F_qt, axis=1)
            feat_cols.append(drift); feat_names.append(f'drift_t{t}')
            del L_bt, P_bt, H_bt
        torch.cuda.empty_cache()
        print(f'  [T3] added teacher per-step features (cp + sup_pmax + drift × {T} steps)')

    X_full = np.stack(feat_cols, axis=1).astype(np.float32)
    Xraw = X_full[idx_flip]
    print(f'  feature pool: {X_full.shape[1]} features, N_flips={len(idx_flip)}')

    def cv_lr_hgb(Xmat, n_seeds=20):
        # Multi-seed simple 70/30 stratified validation; mean test-AUC across seeds.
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

    Xraw_t1 = X_t1[idx_flip]
    auc_lr_t1, auc_hg_t1, cv_lr_t1, cv_hg_t1 = cv_lr_hgb(Xraw_t1)

    if tier == 'T2' and X_t2.shape[1] > n_t1_feats:
        Xraw_t2 = X_t2[idx_flip]
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw_t2)
        print(f'  [T2 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    elif tier == 'T3' and X_full.shape[1] > n_t1_feats:
        auc_lr, auc_hg, cv_lr, cv_hg = cv_lr_hgb(Xraw)
        print(f'  [T3 strict] LR={auc_lr:.3f} (T1 ref={auc_lr_t1:.3f})  HGB={auc_hg:.3f} (T1 ref={auc_hg_t1:.3f})')
    else:
        auc_lr, auc_hg = auc_lr_t1, auc_hg_t1
        cv_lr, cv_hg = cv_lr_t1, cv_hg_t1

    cv_best = cv_lr if auc_lr >= auc_hg else cv_hg
    auc_best = max(auc_lr, auc_hg); best = 'LR' if auc_lr >= auc_hg else 'HGB'
    val_mask = ~np.isnan(cv_best)
    y_val = y_flip[val_mask]; s_val = cv_best[val_mask]
    if s_val[y_val == 1].mean() < s_val[y_val == 0].mean():
        s_val = -s_val
    ci = bootstrap_auc_ci(y_val, s_val)
    pval = perm_pvalue(y_val, s_val, n_perm=2000)

    best_sK = max(sK_min_AUCs, key=lambda kv: kv[1]) if sK_min_AUCs else (0, 0.0)
    a_pmax_min = _auc(y_flip, super_pmax_arr.min(axis=1)[idx_flip])
    a_cp_min   = _auc(y_flip, cp_ps.min(axis=1)[idx_flip])

    print(f'  Dis AUC  LR={auc_lr:.3f}  HGB={auc_hg:.3f}  best[{best}]={auc_best:.3f}  '
          f'CI=[{ci[0]:.3f},{ci[1]:.3f}]  perm p={pval:.4f}')
    print(f'  Best single sK_super_min: K={best_sK[0]}  AUC={best_sK[1]:.3f}')
    print(f'  sup_pmax_min AUC={a_pmax_min:.3f}   cp_min AUC={a_cp_min:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--head', required=True)
    ap.add_argument('--mode', default='auto')
    ap.add_argument('--cell-kind', choices=['llm', 'vla', 'vla-perstep', 'vla-coarse'], default='llm')
    ap.add_argument('--n-super', type=int, default=4, help='for vla-coarse: number of super-bins')
    ap.add_argument('--tier', choices=['T1', 'T2', 'T3'], default='T1')
    args = ap.parse_args()
    if args.cell_kind == 'vla-perstep':
        run_vla_perstep(args.npz, args.head)
    elif args.cell_kind == 'vla-coarse':
        run_vla_coarse(args.npz, args.head, n_super=args.n_super, tier=args.tier)
    else:
        run(args.npz, args.head, mode=args.mode, cell_kind=args.cell_kind, tier=args.tier)


if __name__ == '__main__':
    main()
