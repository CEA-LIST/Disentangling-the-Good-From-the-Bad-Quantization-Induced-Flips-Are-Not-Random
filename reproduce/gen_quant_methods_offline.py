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

"""Offline wrapper for src/gen_clip_quant_methods.py (Table 4 block (a): GPTQ / SmoothQuant / RTN cells): import the
offline-patched gen_clip_5vlm first (same data sources as the grid; CC3M_MODE=pixparse + CC3M_SHARD_IDS=0,1 + TF32_CONV=0
= the exact original configuration), then run gen_clip_quant_methods unchanged.
Env as the original (METHOD, MODEL, PRETRAINED, DATASET, W_BITS, A_BITS, GROUP, NCAL, ALPHA) plus OUT_DIR."""
import os, runpy, sys
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
SRC = os.environ.get('DISFLIPS_SRC', f'{HOME}/src')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, SRC)
import gen_clip_offline  # noqa: F401  (patches gen_clip_5vlm in sys.modules: CACHE_ROOT, DATA=OUT_DIR, CC3M source, TF32)
runpy.run_path(os.path.join(SRC, 'gen_clip_quant_methods.py'), run_name='__main__')
