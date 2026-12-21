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

"""Table 2: mean over the canonical pool and the four repeat draws of the outputs of detection_pool.py.
Usage: python detection.py <canon.txt> <d1.txt> <d2.txt> <d3.txt> <d4.txt>"""
import re, sys
import numpy as np

rows = {}
for p in sys.argv[1:]:
    for l in open(p):
        m = re.match(r'(T1|T2|T3 @ r=[\d.]+%)\s+PR-AUC=([\d.]+)\s+ROC-AUC=([\d.]+)\s+rec@P50=([\d.]+)%\s+rec@P60=([\d.]+)%', l)
        if m:
            rows.setdefault(m.group(1), []).append([float(x) for x in m.groups()[1:]])
print(f'{len(sys.argv) - 1} pools')
for k, v in rows.items():
    a = np.mean(v, 0)
    print(f'{k:14s} PR-AUC {a[0]:.3f}  ROC-AUC {a[1]:.3f}  rec@P50 {a[2]:.1f}%  rec@P60 {a[3]:.1f}%   (n={len(v)})')
