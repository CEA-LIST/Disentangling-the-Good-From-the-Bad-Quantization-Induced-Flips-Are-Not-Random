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

"""Flip detection with intra-M_q rank self-consistency features.

For each sample compute three M_q-internal predictions:
  y_low_K  = argmax of low-rank (top-K)  reconstruction vs text
  y_high_K = argmax of high-rank (tail)  reconstruction vs text
  y_full   = argmax of full f_q          (the deployed prediction)

Self-consistency flags / soft scores per K band:
  dis_full_low    = (y_full != y_low_K)
  dis_full_high   = (y_full != y_high_K)
  dis_low_high    = (y_low_K != y_high_K)
  cos_low_full    = cos(f_q_low_K, f_q)
  cos_high_full   = cos(f_q_high_K, f_q)
  jsd_low_full    = JS divergence between softmax on low-rank and softmax on full

Added to the T1 bank; re-run DET + high-precision operating points.
"""
import os, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, roc_auc_score

DATA = '/path/to/repo/data'
FILES = [
    'clip_ViT_B_16_openai_cifar10_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_16_openai_stl10_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_16_openai_pets_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_16_openai_flowers_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_32_openai_cifar10_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_32_openai_pets_qat_cc3m_contrast_preproj_w8a8.npz',
    'clip_ViT_B_32_openai_flowers_qat_cc3m_contrast_preproj_w8a8.npz',
]

K_BANDS = [8, 16, 32, 64, 128, 256]


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x); return e / e.sum(-1, keepdims=True)


def svd_basis(F):
    mu = F.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(F - mu, full_matrices=False)
    return mu, vt.T, s


def build_features(d, with_sc=True):
    F_q = d['F_q'].astype(np.float32)
    F_b = d['F_b'].astype(np.float32)
    L_q = d['L_q'].astype(np.float32)
    targets = d['targets']
    b_preds = d['b_preds']; q_preds = d['q_preds']
    Tn = d['text_emb'].astype(np.float32)
    Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-8)

    P = softmax(L_q); p_max = P.max(-1)
    srt = np.sort(P, -1)[:, ::-1]; margin = srt[:, 0] - srt[:, 1]
    ent = -(P * np.log(P + 1e-12)).sum(-1)

    mu_q, V_q, s_q = svd_basis(F_q)
    Xc = F_q - mu_q
    proj_q = Xc @ V_q
    cum = np.cumsum(proj_q ** 2, axis=1); total = cum[:, -1:] + 1e-12
    s_cum = cum / total

    D = V_q.shape[1]

    def recon(K_low, high=False):
        VK = V_q[:, :K_low]
        F_low = mu_q + (Xc @ VK) @ VK.T
        if high:
            return F_q - F_low + mu_q  # tail part + mean (so it stays a meaningful vector)
        return F_low

    def norm(F):
        return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)

    y_full = (norm(F_q) @ Tn.T).argmax(1)

    sc_feats = []
    if with_sc:
        for K in K_BANDS:
            if K >= D: continue
            F_low = recon(K, False)
            F_high = recon(K, True)
            logits_low = norm(F_low) @ Tn.T
            logits_high = norm(F_high) @ Tn.T
            y_low = logits_low.argmax(1); y_high = logits_high.argmax(1)
            P_low = softmax(logits_low); P_high = softmax(logits_high)
            p_full_full = softmax(norm(F_q) @ Tn.T)
            dis_fl = (y_full != y_low).astype(float)
            dis_fh = (y_full != y_high).astype(float)
            dis_lh = (y_low != y_high).astype(float)
            # soft: margins
            plow_max = P_low.max(-1); phigh_max = P_high.max(-1)
            # JS div between P_low and P_full
            M = 0.5 * (P_low + p_full_full)
            jsd_lf = 0.5 * ((P_low * (np.log(P_low + 1e-12) - np.log(M + 1e-12))).sum(-1)
                              + (p_full_full * (np.log(p_full_full + 1e-12) - np.log(M + 1e-12))).sum(-1))
            cos_lf = (F_low * F_q).sum(1) / (np.linalg.norm(F_low, axis=1) * np.linalg.norm(F_q, axis=1) + 1e-8)
            cos_hf = (F_high * F_q).sum(1) / (np.linalg.norm(F_high, axis=1) * np.linalg.norm(F_q, axis=1) + 1e-8)
            sc_feats.extend([dis_fl, dis_fh, dis_lh, plow_max, phigh_max, jsd_lf, cos_lf, cos_hf])

    # K_emerge
    K_grid = np.unique(np.round(np.logspace(0, np.log10(D - 1), 30)).astype(int))
    K_grid = K_grid[(K_grid >= 1) & (K_grid < D)]
    matches = np.zeros((len(targets), len(K_grid)), dtype=bool)
    for j, K in enumerate(K_grid):
        VK = V_q[:, :K]
        F_K = mu_q + (Xc @ VK) @ VK.T
        F_Kn = F_K / (np.linalg.norm(F_K, axis=1, keepdims=True) + 1e-8)
        matches[:, j] = (F_Kn @ Tn.T).argmax(1) == q_preds
    rev = np.minimum.accumulate(matches[:, ::-1], axis=1)[:, ::-1]
    K_em = np.full(len(targets), K_grid[-1])
    for i in range(len(targets)):
        ix = np.where(rev[i])[0]
        if len(ix): K_em[i] = K_grid[ix[0]]

    T1 = [p_max, margin, ent, K_em.astype(float), np.log1p(K_em.astype(float))]
    for K in [4, 8, 16, 32, 64, 128, 256, 384]:
        if K < D:
            T1.append(s_cum[:, K - 1])
            T1.append((proj_q[:, K - 1] ** 2) / total[:, 0])
    base = np.column_stack(T1)

    if with_sc and sc_feats:
        sc = np.column_stack(sc_feats)
        full = np.hstack([base, sc])
    else:
        full = base

    flip = (b_preds != q_preds).astype(int)
    return base, full, flip


def oof_scores(X, y, seed=0):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=400, max_depth=5,
                                              learning_rate=0.05, random_state=seed)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def precision_target_thresholds(y, p, prec_targets=(0.80, 0.90, 0.95, 0.99)):
    """Find threshold achieving >= target precision; report recall at that point."""
    order = np.argsort(-p)
    ys = y[order]; ps = p[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(y.sum(), 1)
    out = []
    for t in prec_targets:
        mask = prec >= t
        if mask.sum() == 0:
            out.append((t, None, None, None, None, None))
            continue
        # take the highest-recall point satisfying precision >= t
        rec_at = rec[mask]; prec_at = prec[mask]; tp_at = tp[mask]
        fp_at = fp[mask]; thr_at = ps[mask]
        k = int(np.argmax(rec_at))
        out.append((t, prec_at[k], rec_at[k], int(tp_at[k]), int(fp_at[k]), float(thr_at[k])))
    return out


def main():
    all_base, all_full, all_y = [], [], []
    per_run = []
    for f in FILES:
        path = os.path.join(DATA, f)
        if not os.path.exists(path): continue
        d = np.load(path, allow_pickle=True)
        base, full, y = build_features(d)
        # per-run z-score for pooling
        bz = (base - base.mean(0)) / (base.std(0) + 1e-8)
        fz = (full - full.mean(0)) / (full.std(0) + 1e-8)
        all_base.append(bz); all_full.append(fz); all_y.append(y)
        per_run.append((f, base, full, y))

    X_base = np.vstack(all_base); X_full = np.vstack(all_full); y = np.concatenate(all_y)

    p_base = oof_scores(X_base, y)
    p_full = oof_scores(X_full, y)
    auc_base = roc_auc_score(y, p_base); auc_full = roc_auc_score(y, p_full)
    print(f'POOLED  N={len(y)}  flips={int(y.sum())}')
    print(f'  DET AUC  T1(base)={auc_base:.3f}   T1+self-consist={auc_full:.3f}')
    print('\n  Operating points at PRECISION target (pooled, T1+self-consist):')
    print(f'  {"prec":>6} {"achieved":>9} {"recall":>8} {"TP":>6} {"FP":>6} {"thr":>6}')
    for (t, pr, rc, tp_n, fp_n, thr) in precision_target_thresholds(y, p_full):
        if pr is None:
            print(f'  {t*100:5.0f}%       --       --     --     --     --')
        else:
            print(f'  {t*100:5.0f}%   {pr*100:6.2f}%  {rc*100:6.2f}%  {tp_n:5d}  {fp_n:5d}  {thr:.3f}')
    print('\n  Operating points BASE T1 only (for comparison):')
    for (t, pr, rc, tp_n, fp_n, thr) in precision_target_thresholds(y, p_base):
        if pr is None:
            print(f'  {t*100:5.0f}%       --       --     --     --     --')
        else:
            print(f'  {t*100:5.0f}%   {pr*100:6.2f}%  {rc*100:6.2f}%  {tp_n:5d}  {fp_n:5d}  {thr:.3f}')

    print('\n\n=== PER-RUN  (T1+self-consist) ===')
    for (f, base, full, y_) in per_run:
        p = oof_scores(full, y_)
        auc = roc_auc_score(y_, p)
        short = f.replace('clip_ViT_', '').replace('_openai', '').replace('_qat_cc3m_contrast_preproj_w8a8.npz', '')
        print(f'\n{short}  N={len(y_)}  flips={int(y_.sum())}  AUC={auc:.3f}')
        for (t, pr, rc, tp_n, fp_n, thr) in precision_target_thresholds(y_, p):
            if pr is None:
                print(f'  prec>={t*100:3.0f}%   UNREACHABLE')
            else:
                print(f'  prec>={t*100:3.0f}%   achieved={pr*100:5.1f}%  recall={rc*100:5.1f}%  TP={tp_n}/{int(y_.sum())}  FP={fp_n}')


if __name__ == '__main__':
    main()
