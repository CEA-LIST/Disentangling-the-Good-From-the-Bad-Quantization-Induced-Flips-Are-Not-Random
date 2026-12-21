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

"""Per-sample inference FLOPs of the Table 3 gate, counted from the feature-builder code as implemented (T1 bank = conf_q +
spectral + bank_mq_only, T2 bank = T1 bank + vb; two HGB heads of 400 trees, depth 6): dominant matmuls at 2 flops per MAC; the
SVD bases and the head fit are one-time calibration and not counted; a tree costs at most `depth` comparisons.  Denominator: one
M_q forward = the open_clip image-tower FLOPs of the cell's backbone at 224 px.
Usage: python gate_flops.py <json dir of gains_cell.py>   (prints the mean / min / max over the cells)"""
import glob, json, os, sys
import numpy as np

FWD = {'ViT_B_32': 4.41e9, 'ViT_B_16': 17.58e9, 'ViT_L_14': 81.08e9}     # open_clip image tower, FLOPs at 224 px
DIM = {'ViT_B_32': 512, 'ViT_B_16': 512, 'ViT_L_14': 768}                # CLIP embedding width D
K_SPEC = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384]                 # rank ladder of the spectral block
K_T1 = [1, 2, 4, 8, 16, 32, 64, 128, 256]                                  # rank ladder of bank_mq_only
K_VB = [16, 32, 64, 128]                                                    # rank ladder of the vb block
TREES, DEPTH = 400, 6


def t1_bank(D, C):
    spectral = 2 * D * D + sum(2 * (2 * D * K) + 2 * D * C for K in K_SPEC if K < D)   # Xc @ V_q; per K: (Xc @ VK) @ VK.T, F_Ln @ Tn.T
    t1only = 2 * D * D + 2 * D * C                                                         # A = Fc @ V; Sfull = Fn @ Tn.T
    t1only += 3 * sum(2 * K * C for K in K_T1 if K <= D)                                   # rank-K logits, in emerge / margin / qpprob
    t1only += 2 * D * min(C - 1, D)                                                        # prototype-subspace projection
    return spectral + t1only                                                               # conf_q: O(C) only


def vb(D, C):
    return sum(2 * (2 * D * K) + 2 * D * C for K in K_VB if K < D)


def overhead(cell, C):
    """(T1, T2) gate FLOPs in % of one M_q forward for a cell file name and its class count."""
    bb = next(k for k in FWD if k in cell); D, heads = DIM[bb], 2 * TREES * DEPTH
    return 100 * (t1_bank(D, C) + heads) / FWD[bb], 100 * (t1_bank(D, C) + vb(D, C) + heads) / FWD[bb]


if __name__ == '__main__':
    o = np.array([overhead(r['cell'], r['C']) for r in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))))])
    for i, k in enumerate(('T1', 'T2')):
        print(f'{k}: mean {o[:, i].mean():.4f} %  min {o[:, i].min():.4f} %  max {o[:, i].max():.4f} % of one M_q forward')
