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

"""bank_prototypes.py -- Empirical-prototype features for Dis-AUC.

APPROACH: "empirical prototypes + text-prototype crowdedness".

Idea in brief
-------------
The Dis-AUC task asks which of the two candidate classes -- bp (full-precision
argmax) or qp (quantized argmax) -- is the true one, using ONLY model outputs.
The CLIP text prototypes Tn give noisy per-class anchors (logits are exactly
100*cos(feature, Tn)). We instead build DATA-DRIVEN class centroids ("empirical
prototypes") by averaging the L2-normalized image features of every sample a
model assigns to a class (predictions only -- never targets). These denoised
centroids act as a more accurate reference classifier that breaks the bp-vs-qp
tie better than the raw text-prototype logits, especially in high-class,
crowded label spaces (CIFAR-100, GTSRB-43). We add prototype "crowdedness"
features: how densely packed the neighbourhood of the bp / qp text prototypes
is, which flags confusable regions where flips concentrate.

All features are computed from model outputs only (F_b, F_q, Tn, b_preds,
q_preds). Targets are never touched.

The 11 features
---------------
Empirical-prototype tie-breakers (5):
  eam        ensemble empirical margin  cos(Fav, mu_a[bp]) - cos(Fav, mu_a[qp])
  emq        quantized empirical margin cos(Fq,  mu_q[qp]) - cos(Fq,  mu_q[bp])
  emb        base      empirical margin cos(Fb,  mu_b[bp]) - cos(Fb,  mu_b[qp])
  erank_qp   rank of qp under the ensemble empirical classifier
  erank_diff rank(qp) - rank(bp) under that classifier (>0 favours bp -> CI)
Text-prototype crowdedness (6):
  crowd_bp / crowd_qp  mean cos of bp/qp prototype to its 5 nearest prototypes
  crowd_bp-crowd_qp    crowdedness asymmetry between the two candidates
  nn1_bp / nn1_qp      cos to the single nearest other prototype
  ppsim                cos(proto_bp, proto_qp): how similar the two candidates are
"""
import numpy as np


def _norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _emp_protos(F, labels, C):
    """Normalized data-driven centroid per (predicted) class label."""
    Fn = _norm(F)
    mu = np.zeros((C, Fn.shape[1]), np.float32)
    cnt = np.zeros(C, np.float32)
    np.add.at(mu, labels, Fn)
    np.add.at(cnt, labels, 1.0)
    return _norm(mu / (cnt[:, None] + 1e-8))


def build(d):
    """Return (N, 11) float32 prototype features. Model outputs only."""
    F_b, F_q, Tn = d['F_b'], d['F_q'], d['Tn']
    bp, qp, C = d['b_preds'], d['q_preds'], int(d['C'])
    Fbn, Fqn = _norm(F_b), _norm(F_q)
    Favr = Fbn + Fqn            # unnormalized ensemble feature
    Fav = _norm(Favr)
    ar = np.arange(len(bp))

    # ensemble text-prototype self-labels -> a more accurate reference classifier
    Ca = Fav @ Tn.T
    lab_a = Ca.argmax(1)

    # empirical (data-driven) prototypes
    mub = _emp_protos(F_b, bp, C)
    muq = _emp_protos(F_q, qp, C)
    mua = _emp_protos(Favr, lab_a, C)
    Eb = Fbn @ mub.T
    Eq = Fqn @ muq.T
    Ea = Fav @ mua.T

    eam = Ea[ar, bp] - Ea[ar, qp]
    emq = Eq[ar, qp] - Eq[ar, bp]
    emb = Eb[ar, bp] - Eb[ar, qp]
    erank_qp = (Ea > Ea[ar, qp][:, None]).sum(1)
    erank_bp = (Ea > Ea[ar, bp][:, None]).sum(1)
    erank_diff = erank_qp - erank_bp

    # text-prototype crowdedness
    PP = Tn @ Tn.T
    np.fill_diagonal(PP, -1.0)
    PPs = np.sort(PP, axis=1)[:, ::-1]
    k = min(5, C - 1)
    crowd = PPs[:, :k].mean(1)
    nn1 = PPs[:, 0]
    ppsim = np.sum(Tn[bp] * Tn[qp], axis=1)

    feats = np.stack([
        eam, emq, emb, erank_diff, erank_qp,
        crowd[bp], crowd[qp], crowd[bp] - crowd[qp], nn1[bp], nn1[qp], ppsim,
    ], axis=1).astype(np.float32)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
