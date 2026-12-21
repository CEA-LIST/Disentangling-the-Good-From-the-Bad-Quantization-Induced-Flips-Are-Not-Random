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

"""Fig. 2 numbers: per dataset, the good (IC) and bad (CI) flips at matched accuracy (W8A8 QAT) and the flip share of the full
evaluation set.  CLIP-B/16 cells: flips are b_pred != q_pred, IC = the quantized model right and the full-precision model wrong,
CI the reverse.  LLM / VLM cells (schema t_correct / s_correct): flips are changes of the predicted answer, IC / CI by correctness.
Rows sorted by flip share within each group, as in the figure.
Usage: python fig2_flips.py <CLIP cell dir> <LLM / VLM cell dir>"""
import os, sys
import numpy as np

CLIP_DIR, MM_DIR = sys.argv[1:3]
CLIP = [('CIFAR-10', 'cifar10'), ('CIFAR-100', 'cifar100'), ('EuroSAT', 'eurosat'), ('GTSRB', 'gtsrb'), ('Pets', 'pets'),
        ('FashionMNIST', 'fashionmnist'), ('SVHN', 'svhn'), ('Flowers-102', 'flowers'), ('ImageNet-1k', 'imagenet1k_val50k')]
MM = [('OK-VQA', 'vlm_qwen25vl_3b_okvqa_qat_matched_w8a8.npz'), ('AI2D', 'lvlm_llava15_7b_ai2d_qat_matched_w8a8.npz'),
      ('TriviaQA', 'llm_llama3b_triviaqa_qat_matched_w8a8.npz'), ('ARC', 'llm_qwen15b_arcmixed_qat_matched_w8a8.npz')]


def clip_cell(p):
    d = np.load(p, allow_pickle=True)
    y, pb, pq = (d[k].astype(int) for k in ('targets', 'b_preds', 'q_preds'))
    fl = pb != pq
    return len(y), int((fl & (pq == y)).sum()), int((fl & (pb == y)).sum())


def mm_cell(p):
    d = np.load(p, allow_pickle=True); k = set(d.files)
    tc = d['t_correct'].astype(bool).reshape(-1); sc = d['s_correct'].astype(bool).reshape(-1)
    if {'t_preds', 's_preds'} <= k:
        fl = np.asarray(d['t_preds']).reshape(-1) != np.asarray(d['s_preds']).reshape(-1)
    elif {'t_pred', 's_pred'} <= k:
        fl = np.asarray(d['t_pred']).reshape(-1) != np.asarray(d['s_pred']).reshape(-1)
    else:
        fl = tc != sc
    return len(tc), int((~tc & sc & fl).sum()), int((tc & ~sc & fl).sum())


for title, rows in (('CLIP-B/16', [(n, clip_cell(os.path.join(CLIP_DIR, f'clip_ViT_B_16_openai_{d}_qat_cc3m_contrast_preproj_w8a8.npz'))) for n, d in CLIP]),
                    ('LLM / VLM', [(n, mm_cell(os.path.join(MM_DIR, f))) for n, f in MM])):
    print(title)
    for n, (N, ic, ci) in sorted(rows, key=lambda r: -(r[1][1] + r[1][2]) / r[1][0]):
        print(f'  {n:13s} N={N:6d}  IC {ic:5d} ({100 * ic / N:5.2f}%)  CI {ci:5d} ({100 * ci / N:5.2f}%)  flips {100 * (ic + ci) / N:5.2f}%')
