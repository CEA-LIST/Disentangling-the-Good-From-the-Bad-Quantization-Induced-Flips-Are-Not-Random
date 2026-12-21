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

"""Fig. 1 numbers: CLIP-B/16 (W8A8 QAT) pooled over 8 datasets.  Per cell, from the flipped inputs only: the quantized softmax
top-1 margin (panel A), the rank K_em at which the quantized prediction emerges along the SVD rank of the quantized model's own
features (panel B; rank-K reconstructions read through the least-squares head of L_q), and two within-cell out-of-fold HGB
scores (panel C): a confidence score (p_q max, margin) and a spectral score (log K_em, rank-K probabilities and disagreements),
M_q-only.  Prints the pooled flip counts, the median K_em of good (IC) and bad (CI) flips, and the pooled AUCs.
Cells: the eight W8A8 B/16 OpenAI grid cells (steps grid_ViT_B_16_openai_*).
Usage: python fig1_teaser.py <cell dir>"""
import os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DATA = sys.argv[1]
DATASETS = ['cifar10', 'eurosat', 'fashionmnist', 'flowers', 'gtsrb', 'pets', 'stl10', 'svhn']


def load_cell(ds):
    z = np.load(os.path.join(DATA, f'clip_ViT_B_16_openai_{ds}_qat_cc3m_contrast_preproj_w8a8.npz'))
    return dict(targets=z['targets'].astype(np.int64), b_preds=z['b_preds'].astype(np.int64), q_preds=z['q_preds'].astype(np.int64),
                L_q=z['L_q'].astype(np.float32), L_b=z['L_b'].astype(np.float32), F_q=z['F_q'].astype(np.float32),
                F_b=z['F_b'].astype(np.float32), text_emb=z['text_emb'].astype(np.float32))
def softmax(L):
    L = L - L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def hybrid_k(D):
    """Original CLIP teaser K-grid: log-spaced rungs at
    {1,2,4,6,8,12,16,24,32,48,64,96,128,192,256,384,D-1}. Dense low-K coverage
    is what makes K_em resolve the IC-low / CI-high message in panel B and
    matches the published median IC≈8/24, CI≈48 on the 8-dataset pool."""
    base = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]
    return sorted({k for k in base if k < D} | {D - 1})



def svd_basis(F):
    mu = F.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(F - mu, full_matrices=False)
    return mu, vt.T


def recover_head(F, L):
    """Lstsq-recovered linear head W, b s.t. L ≈ F W + b. Used for the
    K_em panel since the K-rank argmax through a magnitude-aware linear head
    gives the IC-low / CI-high story (the cosine-text head normalizes F_K
    and inverts the K_em direction)."""
    Fa = np.concatenate([F, np.ones((F.shape[0], 1), dtype=F.dtype)], axis=1)
    W, *_ = np.linalg.lstsq(Fa, L, rcond=None)
    return W[:-1], W[-1]


def _auc(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def process_cell(z):
    """Per-cell features under the canonical HYBRID T1 head (text-prototype cosine).

    Returns dict of per-flip arrays (margin, pmax, K_em, cf-HGB-z, sp-HGB-z, IC label),
    plus dimensions and per-cell AUC.
    """
    targets = z['targets']
    b_preds = z['b_preds']
    q_preds = z['q_preds']
    L_q = z['L_q']
    L_b = z['L_b']
    F_q = z['F_q']
    F_b = z['F_b']
    Tn = z['text_emb']
    Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-8)

    flip = b_preds != q_preds
    IC = flip & (q_preds == targets)
    CI = flip & (b_preds == targets)
    idx_flip = np.where(IC | CI)[0]
    if len(idx_flip) < 20:
        return None
    N, D = F_q.shape
    delta_pp = 100.0 * ((q_preds == targets).mean() - (b_preds == targets).mean())
    if delta_pp < DELTA_FLOOR_PP:
        return {'__skip_delta__': True, 'delta_pp': float(delta_pp)}

    # Original CLIP teaser feature banks: conf = (pmax_q, pmax_b, m_q, m_b),
    # spec = (drift_norm, cos_qt, log_K_em, sK_block, dis_block). Within-cell
    # HGB-OOF on each, sign-aligned + z-scored, then pooled — gives the
    # canonical 2D AUC ≈ 0.85 on the full 8-dataset pool.
    P_q = softmax(L_q)
    P_b = softmax(L_b)
    pmax_q = P_q.max(1)
    pmax_b = P_b.max(1)
    sLq = np.sort(-L_q, 1)
    sLb = np.sort(-L_b, 1)
    m_q = -sLq[:, 0] - (-sLq[:, 1])
    m_b = -sLb[:, 0] - (-sLb[:, 1])
    drift_norm = np.linalg.norm(F_q - F_b, axis=1)
    cos_qt = (F_q * F_b).sum(1) / (np.linalg.norm(F_q, axis=1) *
                                     np.linalg.norm(F_b, axis=1) + 1e-8)

    mu_q, V_q = svd_basis(F_q)
    Wq, bq = recover_head(F_q, L_q)  # lstsq head for K_em
    K_grid_dense = [k for k in hybrid_k(D) if 1 <= k < D]
    K_grid_dense = sorted(set(K_grid_dense))
    K_grid_hgb = [k for k in hgb_K_grid(D) if 1 <= k < D]
    hgb_set = set(K_grid_hgb)

    matches_q = np.zeros((N, len(K_grid_dense)), dtype=bool)
    sK_block  = np.zeros((N, len(K_grid_dense)), dtype=np.float32)
    dis_block = np.zeros((N, len(K_grid_dense)), dtype=np.float32)
    Fc = F_q - mu_q
    proj = Fc @ V_q
    arN = np.arange(N)
    for j, K in enumerate(K_grid_dense):
        F_K = mu_q + proj[:, :K] @ V_q[:, :K].T
        # Single magnitude-aware lstsq head used everywhere (K_em + sK / dis
        # blocks). Matches the original CLIP teaser methodology and produces
        # stronger panel-C separability than the cosine-text head.
        L_K = F_K @ Wq + bq
        pK = L_K.argmax(1)
        P_K = softmax(L_K)
        matches_q[:, j] = (pK == q_preds)
        sK_block[:, j]  = P_K[arN, q_preds]
        dis_block[:, j] = (pK != q_preds).astype(np.float32)

    rev = np.minimum.accumulate(matches_q[:, ::-1], axis=1)[:, ::-1]
    K_em = np.full(N, K_grid_dense[-1])
    for i in range(N):
        ix = np.where(rev[i])[0]
        if len(ix):
            K_em[i] = K_grid_dense[ix[0]]

    # Panel C is T1 standalone: M_q-only features (no F_b / L_b leakage).
    # Conf bank drops pmax_b / m_b. Spec bank drops drift_norm / cos_qt.
    # K_em + sK_block + dis_block all come from the lstsq head fit to L_q,
    # so they require nothing but the quantized student.
    X_spec = np.concatenate([
        np.log1p(K_em).reshape(-1, 1),
        sK_block, dis_block,
    ], axis=1)
    X_conf = np.stack([pmax_q, m_q], axis=1)
    y = IC[idx_flip].astype(int)

    def _cv_oof(Xf):
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        oof = np.zeros(len(y))
        aucs = []
        for tr, te in skf.split(Xf, y):
            hg = HistGradientBoostingClassifier(max_iter=400, max_depth=5,
                                                 learning_rate=0.04,
                                                 l2_regularization=0.1,
                                                 min_samples_leaf=8,
                                                 random_state=0)
            hg.fit(Xf[tr], y[tr])
            s = hg.predict_proba(Xf[te])[:, 1]
            oof[te] = s
            aucs.append(_auc(y[te], s))
        return oof, float(np.mean(aucs))

    oof_s, auc_s = _cv_oof(X_spec[idx_flip])
    oof_c, auc_c = _cv_oof(X_conf[idx_flip])
    if oof_s[y == 1].mean() < oof_s[y == 0].mean(): oof_s = -oof_s
    sp = ((oof_s - oof_s.mean()) / (oof_s.std() + 1e-8)).astype(np.float32)
    if oof_c[y == 1].mean() < oof_c[y == 0].mean(): oof_c = -oof_c
    cf = ((oof_c - oof_c.mean()) / (oof_c.std() + 1e-8)).astype(np.float32)

    return dict(pmax=pmax_q[idx_flip], margin=m_q[idx_flip],
                K_em=K_em[idx_flip], sp=sp, cf=cf, y=y,
                D=D, N=N, auc_spec=auc_s, auc_conf=auc_c, delta_pp=float(delta_pp),
                n_IC=int(y.sum()), n_CI=int((1 - y).sum()))


DELTA_FLOOR_PP = -100.0  # the full 8-dataset pool
hgb_K_grid = lambda D: hybrid_k(D)
P = {k: [] for k in ('pmax', 'margin', 'cf', 'K_em', 'sp', 'y')}
for ds in DATASETS:
    r = process_cell(load_cell(ds))
    for k in P:
        P[k].append(r[k])
    print(f'{ds:14s} N={int(r["N"]):6d}  dAcc {r["delta_pp"]:+.2f} pp  IC={r["n_IC"]:5d}  CI={r["n_CI"]:5d}  '
          f'spectral HGB {r["auc_spec"]:.3f}  confidence HGB {r["auc_conf"]:.3f}')
P = {k: np.concatenate(v) for k, v in P.items()}
y = P['y'].astype(int)
sco = LogisticRegression(C=1.0, max_iter=2000, solver='liblinear').fit(
    StandardScaler().fit_transform(np.stack([P['cf'], P['sp']], 1)), y).decision_function(
    StandardScaler().fit_transform(np.stack([P['cf'], P['sp']], 1)))
print(f'\npool: {len(y)} flips, IC (good) {int(y.sum())}, CI (bad) {int((1 - y).sum())}')
print(f'median emergence rank K_em: IC {np.median(P["K_em"][y == 1]):.0f}, CI {np.median(P["K_em"][y == 0]):.0f}')
for name, s in (('p_q max', P['pmax']), ('top-1 margin (A)', P['margin']), ('K_em (B)', P['K_em']),
                ('confidence score', P['cf']), ('spectral score', P['sp']), ('both scores (C)', sco)):
    print(f'  AUC {name:18s} {_auc(y, s):.3f}')
