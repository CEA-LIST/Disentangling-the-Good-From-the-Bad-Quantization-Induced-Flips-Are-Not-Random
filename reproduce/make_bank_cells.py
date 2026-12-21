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

"""Adapter for the LLM / VLM classification cells: writes each zero-shot classification cell in the form the upgraded bank (score_bank.py) reads,
with its label-word head embedded exactly in the bank's cosine head: W = the label-word rows (least squares of L_b on F_b,
which is exact because L = h W^T), R = max_c |w_c|, text_emb_c = [w_c, sqrt(R^2 - |w_c|^2)] / R, F = [h, 0].
Then cos(F, text_emb_c) = (h . w_c) / (|h| R): the same class ranking as the model's logits on every input.
Usage: python make_bank_cells.py <out dir> <zero-shot npz> ..."""
import os, sys
import numpy as np

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for p in sys.argv[2:]:
    z = np.load(p); Fb, Fq, Lb, Lq = (z[k].astype(np.float64) for k in ('F_b', 'F_q', 'L_b', 'L_q'))
    W = np.linalg.lstsq(Fb, Lb, rcond=None)[0].T                       # (C, D)
    res = np.abs(Fq @ W.T - Lq).max() / np.abs(Lq).max()
    nw = np.linalg.norm(W, axis=1); R = nw.max()
    T = np.hstack([W, np.sqrt(np.maximum(R ** 2 - nw ** 2, 0))[:, None]]) / R
    pad = lambda F: np.hstack([F, np.zeros((len(F), 1))]).astype(np.float32)
    cos = lambda F: (pad(F) / np.linalg.norm(pad(F), axis=1, keepdims=True)) @ T.T
    agree_b = ((cos(Fb).argmax(1)) == z['b_preds']).mean(); agree_q = ((cos(Fq).argmax(1)) == z['q_preds']).mean()
    np.savez(os.path.join(out, os.path.basename(p)), targets=z['targets'], b_preds=z['b_preds'], q_preds=z['q_preds'],
             L_b=z['L_b'], L_q=z['L_q'], F_b=pad(Fb), F_q=pad(Fq), text_emb=T.astype(np.float32))
    print(f'{os.path.basename(p):28s} C={len(W)} D={W.shape[1]} rel.resid {res:.1e}  cosine argmax = b_pred {agree_b:.4f}, = q_pred {agree_q:.4f}')
