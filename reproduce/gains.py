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

"""Table 3 (LaTeX) from the per-cell JSON of gains_cell.py: mean over the 50 CLIP cells of the gain above the quantized
model and above the base model, and the compute overhead in % of one M_q forward (T1 / T2: the gate's FLOPs, gate_flops.py, mean over the cells;
T3@r: one M_b forward on r % of the inputs; oracle: M_b on the CI inputs).  Usage: python gains.py <json dir> <out.tex>"""
import glob, json, os, sys
import numpy as np
from gate_flops import overhead

H = os.path.dirname(os.path.abspath(__file__))
R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.json')))]
assert len(R) == 50, len(R)
RS = [1, 5, 10, 17, 20, 50, 70]
cols = ['T1', 'T2'] + [f'T3@{r}' for r in RS] + ['oracle']
m = lambda k, f: np.mean([r[k][f] for r in R])
row = lambda f: ' & '.join(f'${m(k, f):+.2f}$' for k in cols)
gate = np.mean([overhead(r['cell'], r['C']) for r in R], 0)
oracle_fwd = np.mean([r['CI'] / r['N'] for r in R])
print('oracle M_b fwd', oracle_fwd, {k: (round(m(k, 'above_q'), 2), round(m(k, 'above_fp'), 2)) for k in cols})
open(sys.argv[2], 'w').write(
    '\\begin{tabular}{@{}l' + 'c' * len(cols) + '@{}}\n\\toprule\n'
    '& T1 & T2 & \\multicolumn{7}{c}{T3 ($M_b$ on the flagged $r\\%$ only)} & Oracle \\\\\n'
    '\\cmidrule(lr){4-10}\n'
    'Repair & 2nd-best & 2nd-best & \\multicolumn{7}{c}{$\\hat y_b$} & $\\hat y_b$ \\\\\n'
    'Flag rate & best & best & ' + ' & '.join(f'${r}\\%$' for r in RS) + ' & --- \\\\\n\\midrule\n'
    '\\multicolumn{11}{@{}l}{\\emph{Top-1 accuracy gain (pp)}} \\\\\n'
    '\\quad above the quantized model & ' + row('above_q') + ' \\\\\n'
    '\\quad above the base model (FP) & ' + row('above_fp') + ' \\\\\n'
    'Compute overhead (\\% of $M_q$) & ' + f'${gate[0]:.3f}$ & ${gate[1]:.3f}$ & ' + ' & '.join(f'${r}$' for r in RS) + f' & ${100 * oracle_fwd:.1f}$ \\\\\n'
    '\\bottomrule\n\\end{tabular}\n')
print('wrote', sys.argv[2])
