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

"""Rigorous, reusable Dis-AUC bank_blocks for the dis_flips project.

Dis-AUC task: among FLIPPED samples (b_pred != q_pred), predict CI (b correct,
q wrong) vs IC (q correct, b wrong) using ONLY model outputs (never `targets`).

Tiers (inference-time access):
  T1  = Mq only            : conf_q + spectral (SVD on F_q)
  T2  = + cached V_b basis : + vb concentration
  T3  = + live Mb outputs  : + dual_logit (both models) + dual_proto (both + protos)

Modular feature blocks -> any experiment selects a subset. All blocks are
fixed-dim per sample and dimension-free in #classes, so heads pool across cells.

Eval: per-cell stratified 5-fold CV OOF Dis-AUC on flips (AUC-flip guarded),
plus pooled-CV and leave-one-cell-out (LOCO) transfer, plus permutation p.
"""
import os, sys, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)

def svd_basis(F):
    mu = F.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(F - mu, full_matrices=False)
    return mu, vt.T, s

def recover_text_emb(F_b, L_b):
    Fn = F_b / (np.linalg.norm(F_b, axis=1, keepdims=True) + 1e-8)
    T_T, *_ = np.linalg.lstsq(Fn, L_b, rcond=None)
    T = T_T.T; T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-8)
    return T.astype(np.float32)

# ---- canonical loadable full-schema cells -------------------------------------
CELLS = {
    'eurosat_w8a8'  : 'clip_b16_eurosat_w8a8_matched.npz',
    'fmnist_w8a8'   : 'clip_b16_fmnist_w8a8_matched.npz',
    'svhn_w8a8'     : 'clip_b16_svhn_w8a8_matched.npz',
    'gtsrb43_w8a8'  : 'clip_b16_gtsrb_w8a8_matched.npz',           # 43 classes
    'gtsrb43_w6a6'  : 'clip_ViT_B_16_openai_gtsrb_qat_cc3m_contrast_preproj_w6a6.npz',  # 43 cls, many flips
    'cifar10_w6a6'  : 'clip_ViT_B_16_openai_cifar10_qat_cc3m_contrast_preproj_w6a6.npz',
    'eurosat_w6a6'  : 'clip_ViT_B_16_openai_eurosat_qat_cc3m_contrast_preproj_w6a6.npz',
    'fmnist_w6a6'   : 'clip_ViT_B_16_openai_fashionmnist_qat_cc3m_contrast_preproj_w6a6.npz',
    'svhn_w6a6'     : 'clip_ViT_B_16_openai_svhn_qat_cc3m_contrast_preproj_w6a6.npz',
    'cifar100_w8a8' : 'clip_b16_cifar100_w8a8_matched.npz',        # 100 classes (regenerated)
    # larger regenerated cells (full/zero-shot splits -> many more flips):
    'cifar100_big'  : 'clip_b16_cifar100_w8a8_big.npz',            # 100 cls, ~60k imgs
    'gtsrb_big'     : 'clip_b16_gtsrb_w8a8_big.npz',               # 43 cls, 12.6k
    'eurosat_big'   : 'clip_b16_eurosat_w8a8_big.npz',
    'svhn_big'      : 'clip_b16_svhn_w8a8_big.npz',
    'fmnist_big'    : 'clip_b16_fmnist_w8a8_big.npz',
    'imagenet1k_big': 'clip_b16_imagenet1k_w8a8_big.npz',          # 1000 classes!
}
HIGHCLASS = {'gtsrb43_w8a8', 'gtsrb43_w6a6', 'cifar100_w8a8',
             'cifar100_big', 'gtsrb_big', 'imagenet1k_big'}

K_LIST = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384]


def load_cell(name):
    path = os.path.join(DATA, CELLS[name])
    d0 = np.load(path, allow_pickle=True); d = {k: d0[k] for k in d0.files}
    F_b, L_b = d['F_b'].astype(np.float32), d['L_b'].astype(np.float32)
    if 'text_emb' in d:
        Tn = d['text_emb'].astype(np.float32)
    else:
        Tn = recover_text_emb(F_b, L_b)
    Tn = Tn / (np.linalg.norm(Tn, axis=1, keepdims=True) + 1e-8)
    d['Tn'] = Tn
    return d


def _rank_of(P, cls):
    """rank (0=best) of class `cls` in each row of P (higher prob = better)."""
    N = len(cls)
    order = np.argsort(-P, axis=1)
    rank = np.empty(N, np.float32)
    # position of cls in the sorted order
    pos = (order == cls[:, None]).argmax(1)
    return pos.astype(np.float32)


def make_blocks(d, blocks):
    """Return dict block_name -> (N, k_block) array. `blocks` is a set of names."""
    F_q = d['F_q'].astype(np.float32); F_b = d['F_b'].astype(np.float32)
    L_q = d['L_q'].astype(np.float32); L_b = d['L_b'].astype(np.float32)
    Tn = d['Tn']; N, C = L_q.shape
    P_q = softmax(L_q); P_b = softmax(L_b)
    qp = L_q.argmax(1); bp = L_b.argmax(1)
    ar = np.arange(N)
    out = {}

    if 'conf_q' in blocks:
        srt = np.sort(P_q, -1)[:, ::-1]
        out['conf_q'] = np.column_stack([
            P_q.max(-1), srt[:, 0] - srt[:, 1], -(P_q * np.log(P_q + 1e-12)).sum(-1),
            srt[:, 1], srt[:, 2] if C > 2 else srt[:, 1],
            L_q.max(-1), L_q.mean(-1), L_q.std(-1),
        ]).astype(np.float32)

    if 'spectral' in blocks:
        mu_q, V_q, sv = svd_basis(F_q); Xc = F_q - mu_q; proj = Xc @ V_q
        D = V_q.shape[1]
        Tc = Tn[qp]
        feats = []
        cum = np.cumsum(proj ** 2, 1); tot = cum[:, -1:] + 1e-12
        s_cum = cum / tot; iso = proj ** 2 / tot
        x2 = proj ** 2; PR = (x2.sum(1) ** 2) / ((x2 ** 2).sum(1) + 1e-12)
        def kthr(t):
            m = s_cum >= t; out_ = np.full(N, D, np.float32)
            idx = m.argmax(1); has = m.any(1); out_[has] = idx[has] + 1; return out_
        stable = np.zeros(N, np.float32)
        emg = np.full(N, len(K_LIST), np.float32)
        for ki, K in enumerate(K_LIST):
            if K >= D: continue
            VK = V_q[:, :K]; F_low = mu_q + (Xc @ VK) @ VK.T
            F_Ln = F_low / (np.linalg.norm(F_low, axis=1, keepdims=True) + 1e-8)
            cos_q = (F_Ln * Tc).sum(1)
            P_L = softmax(F_Ln @ Tn.T); yL = P_L.argmax(1)
            match = (yL == qp).astype(np.float32)
            feats += [cos_q, P_L.max(-1), match]
            stable += match
            newly = (emg == len(K_LIST)) & (match > 0)
            emg[newly] = ki
        band = lambda a, b: iso[:, min(a, D):min(b, D)].sum(1)
        feats += [PR, kthr(.90), kthr(.95), kthr(.99), stable, emg,
                  band(0, 16), band(16, 64), band(64, D),
                  band(0, 16) / (band(16, 64) + 1e-8),
                  band(16, 64) / (band(64, D) + 1e-8)]
        out['spectral'] = np.column_stack(feats).astype(np.float32)

    if 'dual_logit' in blocks:
        srt_b = np.sort(P_b, -1)[:, ::-1]
        Lq_qp, Lq_bp = L_q[ar, qp], L_q[ar, bp]
        Lb_qp, Lb_bp = L_b[ar, qp], L_b[ar, bp]
        Pq_qp, Pq_bp = P_q[ar, qp], P_q[ar, bp]
        Pb_qp, Pb_bp = P_b[ar, qp], P_b[ar, bp]
        M = 0.5 * (P_q + P_b)
        js = 0.5 * ((P_q * (np.log(P_q + 1e-12) - np.log(M + 1e-12))).sum(1)
                    + (P_b * (np.log(P_b + 1e-12) - np.log(M + 1e-12))).sum(1))
        kl_bq = (P_b * (np.log(P_b + 1e-12) - np.log(P_q + 1e-12))).sum(1)
        out['dual_logit'] = np.column_stack([
            P_b.max(-1), srt_b[:, 0] - srt_b[:, 1], -(P_b * np.log(P_b + 1e-12)).sum(-1),
            Pq_bp, Pb_qp,                              # cross reads
            Lq_qp - Lq_bp, Lb_bp - Lb_qp,              # own candidate margins
            (Lb_bp + Lq_bp) - (Lb_qp + Lq_qp),         # ensemble logit tiebreak
            (Pb_bp + Pq_bp) - (Pb_qp + Pq_qp),         # ensemble prob tiebreak
            P_b.max(-1) - P_q.max(-1),                 # confidence gap
            _rank_of(P_b, qp) / C, _rank_of(P_q, bp) / C,
            js, kl_bq,
            (_rank_of(P_b, qp) <= 1).astype(np.float32),   # qp in b top2
            (_rank_of(P_q, bp) <= 1).astype(np.float32),   # bp in q top2
            (_rank_of(P_b, qp) <= 2).astype(np.float32),
            Pb_bp, Pb_qp, Pq_qp, Pq_bp,
        ]).astype(np.float32)

    if 'dual_proto' in blocks:
        Fqn = F_q / (np.linalg.norm(F_q, axis=1, keepdims=True) + 1e-8)
        Fbn = F_b / (np.linalg.norm(F_b, axis=1, keepdims=True) + 1e-8)
        Fav = Fqn + Fbn; Fav = Fav / (np.linalg.norm(Fav, axis=1, keepdims=True) + 1e-8)
        pq, pb = Tn[qp], Tn[bp]
        cq_q = (Fqn * pq).sum(1); cq_b = (Fqn * pb).sum(1)
        cb_q = (Fbn * pq).sum(1); cb_b = (Fbn * pb).sum(1)
        ca_q = (Fav * pq).sum(1); ca_b = (Fav * pb).sum(1)
        Sq = Fqn @ Tn.T; Sb = Fbn @ Tn.T; Sa = Fav @ Tn.T
        def topmarg(S):
            s = np.sort(S, 1)[:, ::-1]; return s[:, 0], s[:, 0] - s[:, 1]
        tq, mq_ = topmarg(Sq); tb, mb_ = topmarg(Sb); ta, ma_ = topmarg(Sa)
        diff = F_q - F_b
        dnorm = np.linalg.norm(diff, axis=1)
        cos_fq_fb = (F_q * F_b).sum(1) / (np.linalg.norm(F_q, 1) * np.linalg.norm(F_b, 1) + 1e-8) \
            if False else (Fqn * Fbn).sum(1)
        # drift projected onto (proto_bp - proto_qp): >0 means drift moved toward bp
        dirbq = pb - pq
        drift_proj = (diff * dirbq).sum(1) / (np.linalg.norm(dirbq, axis=1) + 1e-8)
        out['dual_proto'] = np.column_stack([
            cq_q, cq_b, cb_q, cb_b, ca_q, ca_b,
            cb_b - cb_q, ca_b - ca_q, cq_b - cq_q,     # prototype tiebreaks (b vs q proto)
            tq, mq_, tb, mb_, ta, ma_,
            dnorm, cos_fq_fb, drift_proj,
            (Sa.argmax(1) == bp).astype(np.float32),   # ensemble-feature picks bp
            (Sa.argmax(1) == qp).astype(np.float32),
        ]).astype(np.float32)

    if 'ladder_pair' in blocks:
        # Does the TRUE candidate emerge at low SVD rank? (paper's mechanism,
        # applied to the specific {bp,qp} pair, for both models' feature ladders.)
        pq, pb = Tn[qp], Tn[bp]
        Kg = [2, 4, 8, 16, 32, 64, 128, 256]
        feats = []
        for Fx in (F_q, F_b):
            mu, V, _ = svd_basis(Fx); Xc = Fx - mu; D = V.shape[1]
            gpre = None; area = np.zeros(N, np.float32); cross = np.full(N, len(Kg), np.float32)
            first = None
            for ki, K in enumerate(Kg):
                if K >= D: K = D - 1
                VK = V[:, :K]; Flow = mu + (Xc @ VK) @ VK.T
                Fn = Flow / (np.linalg.norm(Flow, axis=1, keepdims=True) + 1e-8)
                g = (Fn * pb).sum(1) - (Fn * pq).sum(1)   # >0 favors bp (true if CI)
                if first is None: first = g
                feats.append(g); area += g
                newly = (cross == len(Kg)) & (g > 0)
                cross[newly] = ki
            last = g
            feats += [area / len(Kg), cross, last - first]   # low->high rank trend
        out['ladder_pair'] = np.column_stack(feats).astype(np.float32)

    if 'referee' in blocks:
        eng_b = np.log(np.exp(L_b - L_b.max(1, keepdims=True)).sum(1)) + L_b.max(1)
        eng_q = np.log(np.exp(L_q - L_q.max(1, keepdims=True)).sum(1)) + L_q.max(1)
        Fqn = F_q / (np.linalg.norm(F_q, axis=1, keepdims=True) + 1e-8)
        Fbn = F_b / (np.linalg.norm(F_b, axis=1, keepdims=True) + 1e-8)
        Fav = Fqn + Fbn; Fav = Fav / (np.linalg.norm(Fav, axis=1, keepdims=True) + 1e-8)
        pq, pb = Tn[qp], Tn[bp]
        Sa = Fav @ Tn.T; sa = np.sort(Sa, 1)[:, ::-1]
        ca_b = (Fav * pb).sum(1); ca_q = (Fav * pq).sum(1)
        out['referee'] = np.column_stack([
            eng_b, eng_q, eng_b - eng_q,
            sa[:, 0], sa[:, 0] - sa[:, 1],                 # ensemble confidence
            ca_b - ca_q,                                   # ensemble candidate gap
            (Sa.argmax(1) == bp).astype(np.float32) - (Sa.argmax(1) == qp).astype(np.float32),
            # ensemble ranks of the two candidates
            _rank_of(Sa, bp) / C, _rank_of(Sa, qp) / C,
        ]).astype(np.float32)

    if 'vb' in blocks:
        mu_b, V_b, _ = svd_basis(F_b); Xc_b = F_q - mu_b
        norm = (Xc_b * Xc_b).sum(1) + 1e-8; feats = []
        for K in [16, 32, 64, 128]:
            if K >= V_b.shape[1]: continue
            VK = V_b[:, :K]; proj = Xc_b @ VK
            feats.append((proj * proj).sum(1) / norm)
            F_low = mu_b + proj @ VK.T
            F_Ln = F_low / (np.linalg.norm(F_low, axis=1, keepdims=True) + 1e-8)
            P_L = softmax(F_Ln @ Tn.T)
            feats += [P_L.max(-1), (P_L.argmax(1) == qp).astype(np.float32)]
        out['vb'] = np.column_stack(feats).astype(np.float32)

    return out


TIER_BLOCKS = {
    'T1': ['conf_q', 'spectral'],
    'T2': ['conf_q', 'spectral', 'vb'],
    'T3': ['conf_q', 'spectral', 'vb', 'dual_logit', 'dual_proto'],
}


def build_X(d, blocks):
    bd = make_blocks(d, set(blocks))
    return np.hstack([bd[b] for b in blocks if b in bd]).astype(np.float32)


def flips_ci(d):
    b, q, t = d['b_preds'], d['q_preds'], d['targets']
    fl = b != q
    ci = (fl & (b == t)).astype(int)   # CI=1 (b right, q wrong); IC=0 among flips
    return fl, ci


def _znorm(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def make_clf(kind='hgb', seed=0):
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=400, max_depth=6, learning_rate=0.05,
                                              class_weight='balanced', random_state=seed)
    if kind == 'hgb_big':
        return HistGradientBoostingClassifier(max_iter=900, max_depth=8, learning_rate=0.04,
                                              class_weight='balanced', random_state=seed,
                                              l2_regularization=1.0)
    raise ValueError(kind)


def dis_auc_cell(d, blocks, kind='hgb', seed=0, folds=5):
    fl, ci = flips_ci(d)
    X = _znorm(build_X(d, blocks))[fl]; y = ci[fl]
    if y.sum() < 8 or (1 - y).sum() < 8:
        return None
    p = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = make_clf(kind, seed); clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, p); auc = max(auc, 1 - auc)
    return dict(auc=auc, n_ic=int((1 - y).sum()), n_ci=int(y.sum()), p=p, y=y)


def perm_p(y, s, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    a0 = max(roc_auc_score(y, s), 1 - roc_auc_score(y, s)); ge = 0
    ya = y.copy()
    for _ in range(B):
        rng.shuffle(ya); a = roc_auc_score(ya, s)
        if max(a, 1 - a) >= a0: ge += 1
    return (ge + 1) / (B + 1)


def run(cells=None, tier='T3', blocks=None, kind='hgb', with_perm=False, quiet=False):
    if cells is None:
        cells = [c for c in CELLS if os.path.exists(os.path.join(DATA, CELLS[c]))]
    if blocks is None:
        blocks = TIER_BLOCKS[tier]
    res = {}
    for c in cells:
        try:
            d = load_cell(c)
        except Exception as e:
            if not quiet: print(f'  {c:16s} LOAD-FAIL {str(e)[:40]}'); continue
        r = dis_auc_cell(d, blocks, kind)
        if r is None:
            if not quiet: print(f'  {c:16s} too few flips'); continue
        if with_perm: r['perm_p'] = perm_p(r['y'], r['p'])
        res[c] = r
        hc = ' *HC*' if c in HIGHCLASS else ''
        pp = f" p={r['perm_p']:.4f}" if with_perm else ''
        if not quiet:
            print(f'  {c:16s} Dis-AUC={r["auc"]:.3f}  IC/CI={r["n_ic"]}/{r["n_ci"]}{pp}{hc}')
    if res:
        aucs = [r['auc'] for r in res.values()]
        hc = [res[c]['auc'] for c in res if c in HIGHCLASS]
        if not quiet:
            print(f'  {"MEAN":16s} {np.mean(aucs):.3f}   min={np.min(aucs):.3f}   '
                  f'>=0.9: {sum(a>=0.9 for a in aucs)}/{len(aucs)}'
                  + (f'   highclass-mean={np.mean(hc):.3f}' if hc else ''))
    return res
