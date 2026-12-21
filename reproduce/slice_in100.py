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

"""ImageNet-100 grid cells, sliced from the regenerated ImageNet-1k cells exactly as the
slicers (src/imagenet100_subset.py, src/imagenet100_b32.py) do: 100 classes chosen by
np.random.RandomState(0).choice(1000, 100, replace=False) (sorted), samples of those classes kept,
labels remapped, and both models' predictions recomputed over the 100 text prototypes
(logits = 100 * cos(f, t)).  Features are unchanged.  Generic over backbone and bit-width."""
import glob, os, sys
import numpy as np

GRID = sys.argv[1] if len(sys.argv) > 1 else 'cells_grid'


def unit(A):
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)


for src in sorted(glob.glob(os.path.join(GRID, '*_imagenet1k_val50k_qat_cc3m_contrast_preproj_w*.npz'))):
    out = src.replace('_imagenet1k_val50k_', '_imagenet100_')
    if os.path.exists(out):
        continue
    d = np.load(src)
    t_full = d['targets']
    chosen = np.sort(np.random.RandomState(0).choice(1000, 100, replace=False))
    cmap = {c: i for i, c in enumerate(chosen)}
    keep = np.isin(t_full, chosen)
    F_q, F_b = d['F_q'][keep].astype(np.float32), d['F_b'][keep].astype(np.float32)
    Tn = unit(d['text_emb'][chosen].astype(np.float32))
    L_q = 100 * unit(F_q) @ Tn.T
    L_b = 100 * unit(F_b) @ Tn.T
    t = np.array([cmap[x] for x in t_full[keep]], dtype=np.int64)
    b, q = L_b.argmax(1).astype(np.int64), L_q.argmax(1).astype(np.int64)
    extra = {k: d[k][keep] for k in ('C_b_preproj', 'C_q_preproj') if k in d.files}
    tmp = out + '.tmp.npz'
    np.savez_compressed(tmp, targets=t, b_preds=b, q_preds=q, L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                        F_b=F_b, F_q=F_q, text_emb=d['text_emb'][chosen].astype(np.float32), **extra)
    os.replace(tmp, out)
    fl = b != q
    print(f"{os.path.basename(out)}: N={len(t)} dacc={100*((q==t).mean()-(b==t).mean()):+.2f} "
          f"IC={(fl&(q==t)).sum()} CI={(fl&(b==t)).sum()}", flush=True)
