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

"""Table 4 (LaTeX) from the TSVs of deployment_gate.py (one per deployment cell, default configuration).
Pool: |dAcc| <= 5 pp, >= 200 flips, FP accuracy >= 25 %.  Blocks: (a) CLIP cells with |dAcc| < 1 pp on which T1 ends >= 1 pp above
FP; (b) CLIP cells with a 2-5 pp drop on which T3 ends above FP; (c) non-CLIP cells meeting (a) or (b).  Each block is ranked by
its T1 gain, five rows in (a) and (c), three in (b).  A row whose full T1 or T3 gain exceeds the flip-repair ceiling CI / N prints
(and is ranked on) the gains on flipped inputs only, with their bootstrap p; every printed gain must have p = 0 over the 2,000
resamples (asserted).  Usage: python deployment.py <tsv dir> <out.tex>"""
import csv, glob, os, sys

H = os.path.dirname(os.path.abspath(__file__))
MO = 'TRT'
NAMES = {
    'b32_gptq_w8a8': ('CLIP-B/32', 'GPTQ W8A8'), 'b16_gptq_w8a8': ('CLIP-B/16', 'GPTQ W8A8'),
    'b16_quarot_gptq_w8a8': ('CLIP-B/16', 'QuaRot+GPTQ W8A8'), 'b16_spin_gptq_w8a8': ('CLIP-B/16', 'SpinQ+GPTQ W8A8'),
    'b16_gptq_w6a6': ('CLIP-B/16', 'GPTQ W6A6'), 'b16_rot_gptq_w6a6': ('CLIP-B/16', 'RandRot+GPTQ W6A6'),
    'b16_quarot_gptq_w4a8': ('CLIP-B/16', 'QuaRot+GPTQ W4A8'), 'b32_smoothq_w8a8': ('CLIP-B/32', 'SmoothQ W8A8'),
    'b32_awq_w8': ('CLIP-B/32', 'AWQ W8 (w-only)'), 'b32_awq_w6': ('CLIP-B/32', 'AWQ W6'),
    'l14_bnb_int8': ('CLIP-L/14', 'bnb-INT8 W8'), 'b16_bnb_int8': ('CLIP-B/16', 'bnb-INT8 W8'),
    'b16_quarot_rtn_w8a8': ('CLIP-B/16', 'QuaRot+RTN W8A8'), 'b16_rot_gptq_w8a8': ('CLIP-B/16', 'RandRot+GPTQ W8A8'),
    'r50_ffqat_w8a8': ('ResNet-50 / GTSRB', 'FF-QAT W8A8'), 'vit_ffqat_w8a8': ('ViT-B/16 / GTSRB', 'FF-QAT W8A8'),
}
MOREC = {'int8_sq': 'INT8 SmoothQ W8A8', 'int4_awq': 'INT4-AWQ W4A16', 'w4a8_awq': 'W4A8-AWQ', 'int8': 'INT8 W8A8',
         'fp8': 'FP8 W8A8', 'fp8_pcpt': 'FP8 W8A8 per-ch./tok.', 'int8_wo': 'INT8 W8A16', 'int4_wo': 'INT4 W4A16',
         'nvfp4': 'NVFP4 W4A4', 'nvfp4_awq': 'NVFP4-AWQ W4A4', 'w4a8_nvfp4': 'W4A8 NVFP4/FP8'}
QW = {'int8sq': 'int8_sq', 'int8': 'int8', 'fp8': 'fp8', 'int4awq': 'int4_awq', 'w4a8awq': 'w4a8_awq', 'int8wo': 'int8_wo',
      'int4wo': 'int4_wo', 'fp8pcpt': 'fp8_pcpt'}
DS = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'eurosat': 'EuroSAT', 'fashionmnist': 'FashionMNIST',
      'flowers102': 'Flowers-102', 'pets': 'Pets', 'stl10': 'STL-10', 'gtsrb': 'GTSRB', 'agnews': 'AG News', 'dbpedia': 'DBpedia-14', 'sst2': 'SST-2'}


QSHORT = {'INT8 SmoothQ W8A8': 'INT8-SQ', 'INT4-AWQ W4A16': 'INT4-AWQ', 'INT8 W8A8': 'INT8', 'FP8 W8A8': 'FP8',
          'FP8 W8A8 per-ch./tok.': 'FP8-pc', 'INT8 W8A16': 'INT8-WO', 'INT4 W4A16': 'INT4-WO', 'NVFP4 W4A4': 'NVFP4',
          'NVFP4-AWQ W4A4': 'NVFP4-AWQ', 'W4A8 NVFP4/FP8': 'W4A8-NVFP4', 'AWQ W8 (w-only)': 'AWQ W8', 'bnb-INT8 W8': 'bnb-INT8'}


def short(lab):                                                         # -> (model, data, quant) for the compact layout
    model, q = name(lab)
    model, data = model.split(' / ') if ' / ' in model else (model, 'GTSRB')
    for k, v in QSHORT.items():
        if q.endswith(k):
            q = q[:-len(k)] + v
    return model, {'FashionMNIST': 'F-MNIST', 'DBpedia-14': 'DBpedia'}.get(data, data), q


def name(lab):
    if lab in NAMES:
        return NAMES[lab]
    if lab.startswith('clip_'):
        _, m, _, _, rk = lab.split('_', 4)
        return 'CLIP-' + m.upper()[0] + '/' + m[1:], MO + ' ' + MOREC[rk]
    if lab.startswith('qwen2vl2b_'):
        return 'Qwen2-VL-2B / CIFAR-10', MO + ' ' + MOREC[QW[lab.split('_mo_')[1]]]
    if lab.startswith(('r50_gtsrb_s', 'vit_gtsrb_s')):
        bb, rk = lab.split('_s0_mo_')
        return {'r50_gtsrb': 'ResNet-50 / GTSRB', 'vit_gtsrb': 'ViT-B/16 / GTSRB'}[bb], MO + ' ' + MOREC[rk]
    if lab.endswith('_ffqat'):
        bb, ds, _ = lab.split('_')
        return {'r50': 'ResNet-50', 'vit': 'ViT-B/16'}[bb] + ' / ' + DS[ds], 'FF-QAT W8A8'
    if lab.endswith('_qat'):
        m, ds, _ = lab.split('_')
        return {'llama3b': 'Llama-3.2-3B', 'qwen15b': 'Qwen2.5-1.5B', 'llava7b': 'LLaVA-1.5-7B',
                'qwenvl3b': 'Qwen2.5-VL-3B'}[m] + ' / ' + DS[ds], 'W8A8 QAT'
    m, ds = lab.split('_', 1)
    return {'llava7b': 'LLaVA-1.5-7B', 'qwenvl3b': 'Qwen2.5-VL-3B'}[m] + ' / ' + DS[ds], 'bnb-INT8 W8'


cells = []
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.tsv'))):
    r = next(csv.DictReader(open(p), delimiter='\t'))
    assert r['gate'] == 'bank+sb+t3all+comp+t3c0.2' and 'T3_gf_p' in r, (p, r['gate'])
    d, n, ci = float(r['Delta_pp']), int(r['N']), int(r['CI'])
    r.update(d=d, t1=float(r['T1_g']), t3=float(r['T3_g']), cap=100 * ci / n, clip=r['label'].startswith(('clip_', 'b16_', 'b32_', 'l14_')),
             rot=any(k in r['label'] for k in ('quarot', 'spin', 'rot_gptq', '_rot_')))
    if abs(d) <= 5 and int(r['flips']) >= 200 and float(r['FP']) >= 0.25:
        cells.append(r)
for r in cells:
    r['dag'] = max(r['t1'], r['t3']) > r['cap']                      # full gain above the flip-repair ceiling CI / N
    if r['dag']:                                                     # -> gains on flipped inputs only, with their own p
        r.update(t1=float(r['T1_g_flip']), t3=float(r['T3_g_flip']), T1_p=r['T1_gf_p'], T3_p=r['T3_gf_p'])
valid = cells
is_a = lambda r: abs(r['d']) < 1 and r['d'] + r['t1'] >= 1.0 - 1e-9
is_b = lambda r: -5 <= r['d'] <= -2 and r['d'] + r['t3'] > 0
T1 = lambda r: -r['t1']
A = sorted([r for r in valid if r['clip'] and is_a(r)], key=T1)[:5]
B = sorted([r for r in valid if r['clip'] and is_b(r)], key=T1)[:3]
D = []
C = sorted([r for r in valid if not r['clip'] and (is_a(r) or is_b(r))], key=T1)[:5]
for blk, cand in (('a', [r for r in valid if r['clip'] and is_a(r)]), ('b', [r for r in valid if r['clip'] and is_b(r)]),
                  ('c', [r for r in valid if not r['clip'] and (is_a(r) or is_b(r))])):
    for i, r in enumerate(sorted(cand, key=T1)):
        print(f"CAND ({blk}) {i + 1:2d} {r['label']:34s} T1={r['t1']:+.2f} T3={r['t3']:+.2f} d={r['d']:+.2f}{' flip-only' if r['dag'] else ''}")
llm = lambda r: r['label'].split('_')[0] in ('llama3b', 'qwen15b', 'llava7b', 'qwenvl3b')
flipcap = llm
assert all(r['dag'] == flipcap(r) for r in A + B + C + D)               # caption: LLM / VLM rows of (c)
print(f'pool {len(cells)}, above the CI/N ceiling {sum(r["dag"] for r in cells)}; rows (a) {len(A)} (b) {len(B)} (c) {len(C)} (d) {len(D)}')

f2 = lambda s: f'{float(s):.3f}'
th = lambda x: f'{int(x):,}'.replace(',', '{,}')
gain = lambda g, d: f'$\\mathbf{{{g:+.2f}}}$' if d + g > 0 else f'${g:+.2f}$'
pv = lambda p: 'pend.' if p == 'pending' else '$<\\!10^{-4}$' if float(p) < 1e-4 else f'${float(p):.4f}$'
rows = []
for title, blk in (('(a) Little or no damage on CLIP / GTSRB ($|\\Delta|<1$\\,pp)', A),
                   ('(b) CLIP / GTSRB deployment with a $2$--$5$\\,pp drop', B), ('(c) Cross-architecture deployment', C),
                   ('(d) Rotation quantizers on CLIP-B/16 / GTSRB', D)):
    if not blk:
        continue
    if rows:
        rows.append('\\midrule')
    rows.append(f'\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\')
    for r in blk:
        assert float(r['T1_p']) == 0 and float(r['T3_p']) == 0, r['label']
        model, q = name(r['label'])
        print(f"{title[:3]} {model:24s} {q:28s} d={r['d']:+.2f} T1={r['t1']:+.2f} ({r['d'] + r['t1']:+.2f} vs FP) "
              f"T3={r['t3']:+.2f} ({r['d'] + r['t3']:+.2f} vs FP) ceiling {r['cap']:.2f}{'  DAGGER' if r['dag'] else ''}")
        model, data, q = short(r['label'])
        assert blk is C or data == 'GTSRB'
        data = data if blk is C else ''                                 # (a) / (b) / (d): GTSRB in the block title
        rows.append(f"{model} & {data + ' / ' + q if data else q} & ${r['d']:+.2f}$ & {r['T3_good_after']} ({th(r['IC'])}) & {r['T3_bad_after']} ({th(r['CI'])}) & "
                    f"${f2(r['DetPR'])}\\;({int(r['flips']) / int(r['N']):.3f})$ & ${f2(r['Dis_T1'])}$ & ${f2(r['Dis_T3'])}$ & "
                    f"{gain(r['t1'], r['d'])} & {gain(r['t3'], r['d'])} \\\\")
open(sys.argv[2], 'w').write(
    '\\begin{tabular}{@{}llcrrrrrrr@{}}\n\\toprule\n'
    '      &      & Quant.\\ loss & \\multicolumn{2}{c}{Flips after (before)} & PR-AUC &  \\multicolumn{2}{c}{Dis AUC} & T1 gain & T3 gain \\\\\n'
    '\\cmidrule(lr){4-5} \\cmidrule(lr){7-8}\n'
    'Model & Data / Quant & $\\Delta$ (pp) & Good & Bad & (random) & T1 & T3 & (pp) & (pp) \\\\\n\\midrule\n'
    + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')
print('wrote', sys.argv[2])
