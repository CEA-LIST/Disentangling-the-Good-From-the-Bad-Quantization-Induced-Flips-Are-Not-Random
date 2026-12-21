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

"""Emergence / SVD-rank-ladder features for Dis-AUC (approach: "emergence").

Core mechanism (the paper's): for a flip between bp=b_pred and qp=q_pred, the
TRUE class tends to emerge in LOW-rank feature reconstructions for good flips
(IC) but only in the high-rank tail for bad flips (CI). We therefore reconstruct
F_q and F_b at a fine grid of SVD ranks K and, at each K, measure the bp-vs-qp
preference and the low-rank confidence in BOTH cosine space and softmax-logit
space, then summarize the resulting K-curves. We additionally use CROSS-BASIS
reconstruction (reconstruct F_q under M_b's SVD basis and vice-versa) which
turns out to carry strong complementary signal on svhn / gtsrb.

Only model outputs are used: F_b, F_q, text prototypes Tn, and the two model
predictions b_preds / q_preds. Ground-truth `targets` is NEVER read.

build(d) -> (N, k) float32 feature matrix over ALL N samples.
"""
import numpy as np

# SVD rank grid (dense at low rank where emergence happens; feature dim d=512).
KGRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]


def _svd_parts(F):
    mu = F.mean(0, keepdims=True)
    Fc = F - mu
    _, s, vt = np.linalg.svd(Fc, full_matrices=False)
    V = vt.T                       # (d, r)
    A = Fc @ V                     # (N, r) projection coefficients
    return mu, V, s, A


def _softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def _rank_of(P, cls):
    thr = P[np.arange(len(cls)), cls][:, None]
    return (P > thr).sum(1).astype(np.float32)


def _ladder(F, V, mu, A, Tn, bp, qp, Kgrid, scale=100.0):
    """Per-K curves for a low-rank reconstruction of F under basis V (mu, A must
    be computed against the SAME mu/V; for cross-basis pass the other model's
    mu/V and A = (F - mu_other) @ V_other).

    Returns (N, G) arrays:
      diff_cos  : cos(recon, proto_bp) - cos(recon, proto_qp)      (cosine space)
      diff_p    : softmax(scale*cos)[bp] - softmax(...)[qp]        (logit space)
      rk_bp/rk_qp : rank position (0=top1) of bp / qp at each K
      top1conf  : (top1 - top2) cosine margin of the recon at each K
      margin_tq : max(cos_bp,cos_qp) - overall top1 cos  (0 <=> a pair member wins)
    """
    N, d = F.shape
    G = len(Kgrid)
    Ns = np.arange(N)
    W = V.T @ Tn.T                         # (r, C)
    mu_dot = (mu @ Tn.T).ravel()           # (C,)
    mv = (mu @ V).ravel()                  # (r,)
    mu_sq = float((mu ** 2).sum())

    diff_cos = np.empty((N, G), np.float32)
    diff_p   = np.empty((N, G), np.float32)
    rk_bp    = np.empty((N, G), np.float32)
    rk_qp    = np.empty((N, G), np.float32)
    top1conf = np.empty((N, G), np.float32)
    margin_tq = np.empty((N, G), np.float32)

    acc_dot = np.tile(mu_dot, (N, 1)).astype(np.float32)   # running (N,C) dot w/ protos
    acc_norm = np.full(N, mu_sq, np.float32)               # running |recon|^2
    prev = 0
    for g, K in enumerate(Kgrid):
        blk = slice(prev, K)
        acc_dot = acc_dot + A[:, blk] @ W[blk, :]
        acc_norm = acc_norm + 2.0 * (A[:, blk] * mv[None, blk]).sum(1) + (A[:, blk] ** 2).sum(1)
        prev = K
        inv_len = 1.0 / np.sqrt(np.maximum(acc_norm, 1e-8))
        cos_all = acc_dot * inv_len[:, None]               # (N, C)
        cbp = cos_all[Ns, bp]; cqp = cos_all[Ns, qp]
        diff_cos[:, g] = cbp - cqp
        P = _softmax(scale * cos_all)
        diff_p[:, g] = P[Ns, bp] - P[Ns, qp]
        rk_bp[:, g] = _rank_of(cos_all, bp)
        rk_qp[:, g] = _rank_of(cos_all, qp)
        part = np.partition(cos_all, -2, axis=1)
        top1conf[:, g] = part[:, -1] - part[:, -2]
        margin_tq[:, g] = np.maximum(cbp, cqp) - part[:, -1]
    return dict(diff_cos=diff_cos, diff_p=diff_p, rk_bp=rk_bp, rk_qp=rk_qp,
                top1conf=top1conf, margin_tq=margin_tq)


def _summarize(curve):
    """Full summary of a (N,G) K-curve: raw values + per-K deviation from the
    full-rank value + area + low/high band contrast. Both the raw and the
    (raw - full_rank) encodings are kept: trees exploit the explicit centering,
    which measurably helps svhn / gtsrb."""
    N, G = curve.shape
    full = curve[:, -1:]
    lo = curve[:, :max(1, G // 3)].mean(1, keepdims=True)
    hi = curve[:, -max(1, G // 3):].mean(1, keepdims=True)
    return np.hstack([
        curve,                       # raw K-curve
        curve - full,                # deviation of each rank from full-rank value
        curve.mean(1, keepdims=True),  # area under the curve
        lo - hi,                     # low-rank vs high-rank band contrast
    ]).astype(np.float32)


def _emergence_rank(rk_curve, thr=0):
    """Normalized first grid-index at which cls reaches top-(thr+1)."""
    G = rk_curve.shape[1]
    hit = rk_curve <= thr
    first = np.argmax(hit, axis=1).astype(np.float32)
    first[~hit.any(1)] = G
    return first[:, None] / G


def _block(c, kinds):
    out = []
    if 'cos' in kinds:
        out.append(_summarize(c['diff_cos']))
    if 'p' in kinds:
        out.append(_summarize(c['diff_p']))
    if 'conf' in kinds:
        out.append(_summarize(c['top1conf']))
        out.append(_summarize(c['margin_tq']))
    if 'rk' in kinds:
        out.append(_summarize(c['rk_bp']))
        out.append(_summarize(c['rk_qp']))
        out.append(_summarize(c['rk_bp'] - c['rk_qp']))
        out.append(_emergence_rank(c['rk_bp'], 0))
        out.append(_emergence_rank(c['rk_qp'], 0))
    return np.hstack(out)


def build(d):
    """Return (N, k) emergence features from model outputs only (no targets)."""
    Fb = np.asarray(d['F_b'], np.float32)
    Fq = np.asarray(d['F_q'], np.float32)
    Tn = np.asarray(d['Tn'], np.float32)
    bp = np.asarray(d['b_preds']).astype(int)
    qp = np.asarray(d['q_preds']).astype(int)

    mub, Vb, _, Ab = _svd_parts(Fb)
    muq, Vq, _, Aq = _svd_parts(Fq)

    # own-basis reconstructions
    Cq = _ladder(Fq, Vq, muq, Aq, Tn, bp, qp, KGRID)   # F_q under M_q's spectrum
    Cb = _ladder(Fb, Vb, mub, Ab, Tn, bp, qp, KGRID)   # F_b under M_b's spectrum
    # cross-basis reconstructions (does the pair emerge under the OTHER spectrum?)
    Aqb = (Fq - mub) @ Vb
    Abq = (Fb - muq) @ Vq
    Cqb = _ladder(Fq, Vb, mub, Aqb, Tn, bp, qp, KGRID)  # F_q under M_b's spectrum
    Cbq = _ladder(Fb, Vq, muq, Abq, Tn, bp, qp, KGRID)  # F_b under M_q's spectrum

    X = np.hstack([
        _block(Cq,  ['conf', 'cos', 'rk']),
        _block(Cb,  ['rk']),
        _block(Cqb, ['conf', 'cos', 'p']),
        _block(Cbq, ['conf', 'cos', 'p']),
    ]).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
