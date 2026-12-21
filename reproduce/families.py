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

"""Table 1 (Dis AUC by family, T1 / T2 / T3) and the per-backbone numbers behind Fig. 6, from the score files of the steps:
  CLIP (5 backbones x 10 datasets, W8A8)  mean +- sd over the 50 cells of results/scores_bank/grid_final (STL-10 excluded);
                                          per backbone: the means of Fig. 6
  Gen VLMs, LLMs                          the row families_llm_vlm.py selects (LLaVA-1.5-7B AI2D, Qwen2.5-VL-3B OK-VQA;
                                          Qwen2.5-1.5B / Llama-3.2-3B ARC, Qwen2.5-1.5B TriviaQA)
  ViT-B/16 (Full-FT)                      families_pooled.py BANK=bank: three cells pooled with a cell ID
  CNN ResNet-50 (Full-FT)                 families_pooled.py: mean of the three per-cell scores
Usage: python families.py <grid_final dir> <families_llm_vlm.json> <families_pooled vit.json> <families_pooled cnn.json>"""
import glob, json, os, sys
import numpy as np

grid, llm_vlm, vit, cnn = sys.argv[1:5]
T = ('T1b', 'T2b', 'T3b')
ms = lambda v: ' & '.join(f'${m:.3f}\\,{{\\pm}}\\,.{int(round(100 * s)):02d}$' for m, s in zip(v.mean(0), v.std(0, ddof=1)))
cl = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(grid, '*_w8a8__s0.json')))]
cl = [c for c in cl if c.get('ok') and 'stl10' not in c['cell']]
assert len(cl) == 50, len(cl)
V = np.array([[c[t] for t in T] for c in cl])
rows = [('VLMs (5 X CLIP)', 50, ms(V))]
print('Fig. 6, per backbone (mean T1 / T2 / T3 over 10 datasets):')
for bb in sorted({c['cell'].split('_qat')[0].rsplit('_', 1)[0] for c in cl}):
    v = np.array([[c[t] for t in T] for c in cl if c['cell'].startswith(bb + '_')])
    print(f'  {bb:36s} n={len(v)}  ' + '  '.join(f'{x:.3f}' for x in v.mean(0)))
LV = json.load(open(llm_vlm))
for lab in ('Gen VLMs', 'LLMs'):
    v = np.array(LV[lab]['rows'][LV[lab]['selected']]['cells'])
    rows.append((lab, len(v), ms(v)))
pv = [r for k, r in json.load(open(vit)).items() if k.endswith('|vit')][0]
rows.insert(2, ('ViT-B/16', 3, ' & '.join(f"${pv['pooled'][t]['best']:.3f}$" for t in ('T1', 'T2', 'T3'))))
pc = [r for k, r in json.load(open(cnn)).items() if k.endswith('|r50')][0]
rows.insert(3, ('CNN R-50', 3, ' & '.join(f"${pc['mean_of_cells'][t]:.3f}$" for t in ('T1', 'T2', 'T3'))))
print('\nTable 2 (family & # & T1 & T2 & T3):')
for lab, n, v in rows:
    print(f'{lab} & {n} & {v} \\\\')
