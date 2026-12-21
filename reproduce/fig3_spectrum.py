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

"""Fig. 3 numbers: per rank band of the full-precision basis V_b (bands 1-7, 8-31, 32-127, 128-511), the signed change of
feature energy E[(f_q . v_k)^2] - E[(f_b . v_k)^2] summed over the band, as % of the total baseline energy, against isotropic
noise carrying the same total drift energy E||f_q - f_b||^2 spread evenly over the directions; plus, per band, the drift energy
over the band's own baseline energy.  Centred features.  Cell: CLIP-B/16 W8A8 PTQ, CIFAR-10 (step fig3_cell).
Usage: python fig3_spectrum.py <cell.npz>"""
import sys
import numpy as np

d = np.load(sys.argv[1]); Fb = d['F_b'].astype(np.float64); Fq = d['F_q'].astype(np.float64)
Fb -= Fb.mean(0, keepdims=True); Fq -= Fq.mean(0, keepdims=True)
_, _, Vt = np.linalg.svd(Fb, full_matrices=False)
Eb = ((Fb @ Vt.T) ** 2).sum(0); Eq = ((Fq @ Vt.T) ** 2).sum(0); Ed = (((Fq - Fb) @ Vt.T) ** 2).sum(0)
n = len(Eb); edges = [1, 8, 32, 128, n]; sl = [slice(edges[i] - 1, edges[i + 1] - 1) for i in range(4)]
width = np.array([edges[i + 1] - edges[i] for i in range(4)])
noise = Ed.sum() * width / width.sum() / Eb.sum()
for i, s in enumerate(sl):
    q = (Eq[s].sum() - Eb[s].sum()) / Eb.sum()
    print(f'ranks {edges[i]:3d}-{edges[i + 1] - 1:3d}  quantization {100 * q:+6.1f}%   isotropic noise {100 * noise[i]:+6.1f}%   '
          f'drift / band energy {Ed[s].sum() / Eb[s].sum():.2f}x')
