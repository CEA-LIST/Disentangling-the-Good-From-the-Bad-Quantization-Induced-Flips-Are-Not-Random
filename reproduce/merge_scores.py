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

"""Score directory of the CLIP grid with its ImageNet cells taken from a second run: every *.json of <base dir> whose
name contains <filter>, with the same-named files of <override dir> replacing them (the ImageNet-1k / ImageNet-100 cells
regenerated at QAT lr 5e-6 by the in1k_lr5_* steps).
Usage: python merge_scores.py <base dir> <override dir> <out dir> [<filter>]"""
import glob, os, shutil, sys

base, over, out = sys.argv[1:4]
filt = sys.argv[4] if len(sys.argv) > 4 else ''
os.makedirs(out, exist_ok=True)
n_base = n_over = 0
for src_dir in (base, over):
    for f in sorted(glob.glob(os.path.join(src_dir, '*.json'))):
        if filt in os.path.basename(f):
            shutil.copy2(f, os.path.join(out, os.path.basename(f)))
            if src_dir == base:
                n_base += 1
            else:
                n_over += 1
print(f'{out}: {n_base} files from {base}, {n_over} replaced or added from {over}')
