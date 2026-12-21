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

"""Offline wrapper for src/gen_clip_cc3m_contrast_lowcls.py (used for the STL-10 cells of the
detection pool and the teaser figure).  Same env interface as the original (MODEL, PRETRAINED,
DATASET, BITS, N_ITERS, LR, BATCH); data sources re-pointed exactly as in gen_clip_offline.
"""
import os, sys
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.environ.get('DISFLIPS_SRC', f'{HOME}/src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_clip_cc3m_contrast_lowcls as G
from gen_clip_offline import CC3MTarStream, apply_pixparse   # also sets up gen_clip_5vlm, harmless

G.CACHE_ROOT = os.environ.get('DISFLIPS_CACHE', f'{HOME}/reproduce/data/torchvision')
G.DATA = os.environ.get('OUT_DIR', f'{HOME}/reproduce/cells_grid')
if os.environ.get('CC3M_MODE', 'tar') == 'pixparse':
    apply_pixparse(G)
else:
    G.CC3MStream = CC3MTarStream
os.makedirs(G.DATA, exist_ok=True)

if __name__ == '__main__':
    import random, numpy as np, torch
    _seed = int(os.environ.get('SEED', '0'))   # 0 = the original script's seed; other values only for ensemble members
    torch.manual_seed(_seed); np.random.seed(_seed); random.seed(_seed)
    G.main()
