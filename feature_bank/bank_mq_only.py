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

"""bank_mq_only.py -- T1 (M_q-ONLY) Dis-AUC feature builder.

Approach name: "t1only-spectral-emergence"

Uses ONLY the quantized model's outputs: F_q (image features), L_q (logits) and
Tn (text prototypes).  It NEVER touches F_b, L_b, b_preds or targets.

Task reduction: on a flip, decide whether M_q's own prediction qp is CORRECT
(IC, label 0) or WRONG (CI, label 1) -- i.e. a label-free, baseline-free
misclassification detector for the quantized model.

Key idea: quantization corrupts the tail (high-rank) directions of the CLIP
feature.  We build the global SVD basis of F_q and reconstruct every sample at a
ladder of ranks K, re-projecting onto the text prototypes to get rank-K logits.
A robust (likely-correct) prediction has its class qp *emerge early* and stay the
argmax with a growing margin; a fragile (likely-wrong) prediction only wins at
high rank, relying on noisy tail energy.  Features summarise this emergence
(hard rank + soft prob mass), the rank-K margin trajectory of qp vs its runner-up,
the per-band contribution of each SVD band to that margin, the noise-energy
spectrum (band fractions / participation ratio / spectral centroid), the shape of
the sorted prototype-similarity vector, and the sample's position inside the
text-prototype subspace.
"""
import numpy as np


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _prep(d):
    Fq = np.asarray(d["F_q"], np.float32)
    Tn = np.asarray(d["Tn"], np.float32)
    # qp = M_q's own prediction, derived straight from its logits (q-side output).
    qp = np.asarray(d["L_q"], np.float32).argmax(1).astype(int)
    N = len(qp)
    mu = Fq.mean(0)
    Fc = Fq - mu
    # global SVD basis of the quantized features
    _, s, Vt = np.linalg.svd(Fc, full_matrices=False)
    V = Vt.T
    A = Fc @ V                                       # (N, r) per-sample PC coords
    r = V.shape[1]
    base = mu @ Tn.T                                 # (C,)
    G = V.T @ Tn.T                                   # (r, C)  PC -> class coupling
    munorm2 = float(mu @ mu)
    mv = mu @ V                                      # (r,)
    Fn = Fq / (np.linalg.norm(Fq, axis=1, keepdims=True) + 1e-8)
    Sfull = Fn @ Tn.T                               # exact cosine-sim logits (/100)
    return dict(qp=qp, N=N, V=V, A=A, r=r, base=base, G=G,
                munorm2=munorm2, mv=mv, Sfull=Sfull, Tn=Tn, Fn=Fn)


def _S_at_K(P, K):
    """Rank-K reconstruction cosine-sim logits, via cumulative PC contributions."""
    A = P["A"]
    raw = P["base"][None, :] + A[:, :K] @ P["G"][:K, :]
    nrm2 = P["munorm2"] + 2 * (A[:, :K] * P["mv"][None, :K]).sum(1) + (A[:, :K] ** 2).sum(1)
    return raw / np.sqrt(np.maximum(nrm2, 1e-12))[:, None]


def _emerge(P, Ks):
    N, qp, nK = P["N"], P["qp"], len(Ks)
    is_arg = np.zeros((N, nK)); rankqp = np.zeros((N, nK))
    for j, K in enumerate(Ks):
        S = _S_at_K(P, K); order = np.argsort(-S, 1)
        rk = (order == qp[:, None]).argmax(1)
        rankqp[:, j] = rk; is_arg[:, j] = (rk == 0)
    emerge = np.full(N, nK, np.float32)
    for j in range(nK):
        got = (is_arg[:, j] == 1) & (emerge == nK); emerge[got] = j
    return np.column_stack([emerge, is_arg.mean(1), rankqp.mean(1), rankqp.max(1)])


def _margin(P, Ks):
    N, qp, ar, nK = P["N"], P["qp"], np.arange(P["N"]), len(Ks)
    marg = np.zeros((N, nK))
    for j, K in enumerate(Ks):
        S = _S_at_K(P, K); qv = S[ar, qp]; Sm = S.copy(); Sm[ar, qp] = -1e9
        marg[:, j] = qv - Sm.max(1)
    return np.column_stack([marg[:, 0], marg[:, nK // 2], marg[:, -1],
                            marg.min(1), marg.max(1), marg[:, -1] - marg[:, 0]])


def _qpprob(P, Ks):
    N, qp, ar, nK = P["N"], P["qp"], np.arange(P["N"]), len(Ks)
    pq = np.zeros((N, nK))
    for j, K in enumerate(Ks):
        pq[:, j] = _softmax(100 * _S_at_K(P, K))[ar, qp]
    return np.column_stack([pq[:, 0], pq[:, nK // 3], pq[:, 2 * nK // 3], pq[:, -1],
                            pq.min(1), pq.mean(1), pq[:, -1] - pq[:, 0]])


def _energy(P, bands):
    A = P["A"]; e = A ** 2; tot = e.sum(1) + 1e-12; feats = []
    for (a, b) in bands:
        feats.append(e[:, a:b].sum(1) / tot)
    feats.append((e.sum(1) ** 2) / ((e ** 2).sum(1) + 1e-12))          # participation ratio
    idx = np.arange(P["r"])[None, :]
    feats.append((e * idx).sum(1) / (e.sum(1) + 1e-12))                # spectral centroid
    return np.column_stack(feats)


def _band(P, bands):
    A, G, N, qp, ar = P["A"], P["G"], P["N"], P["qp"], np.arange(P["N"])
    Sm = P["Sfull"].copy(); Sm[ar, qp] = -1e9; q2 = Sm.argmax(1)      # full-rank runner-up
    dd = []
    for (a, b) in bands:
        dqp = (A[:, a:b] * G[a:b, qp].T).sum(1)
        dq2 = (A[:, a:b] * G[a:b, q2].T).sum(1)
        dd.append(dqp - dq2)
    D = np.column_stack(dd)
    headfrac = np.abs(D[:, :2]).sum(1) / (np.abs(D).sum(1) + 1e-12)
    return np.column_stack([D, headfrac])


def _simshape(P):
    S = P["Sfull"]; srt = np.sort(S, 1)[:, ::-1]; t1 = srt[:, 0]
    r = lambda k: srt[:, min(k, srt.shape[1] - 1)]                   # fewer than 5 classes: rank clamped to the last class
    feats = [t1, r(1), r(2), t1 - r(1), t1 - r(2), t1 - r(4),
             srt[:, :5].mean(1), S.std(1), S.mean(1)]
    for dlt in (0.02, 0.05, 0.10):
        feats.append((S >= (t1[:, None] - dlt)).sum(1).astype(np.float32))
    return np.column_stack(feats)


def _proto(P):
    Tn = P["Tn"]
    _, _, Vtt = np.linalg.svd(Tn - Tn.mean(0, keepdims=True), full_matrices=False)
    B = Vtt.T[:, :min(Tn.shape[0] - 1, Tn.shape[1])]
    proj = P["Fn"] @ B
    inn = (proj ** 2).sum(1)                                          # energy inside class subspace
    S = P["Sfull"]
    return np.column_stack([1.0 - inn, inn, S.sum(1), np.abs(S).mean(1)])


_KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
_BANDS = [(0, 4), (4, 16), (16, 64), (64, 256), (256, 512)]


def build(d):
    """Return (N, k) float32 features computed ONLY from F_q, L_q, Tn."""
    P = _prep(d)
    Ks = [k for k in _KS if k <= P["r"]]
    bands = [(a, min(b, P["r"])) for (a, b) in _BANDS if a < P["r"]]
    X = np.hstack([_emerge(P, Ks), _margin(P, Ks), _qpprob(P, Ks),
                   _energy(P, bands), _band(P, bands),
                   _simshape(P), _proto(P)])
    return np.nan_to_num(X.astype(np.float32), nan=0., posinf=0., neginf=0.)
