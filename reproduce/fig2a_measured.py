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

"""Fig. 9 of the paper (Appendix J): the measured counterpart of Fig. 4(a), which is a schematic of closed-form curves
(added in answer to questions during the exchanges at NeurIPS 2026).

Along the principal directions v_k of the centred full-precision features (basis V_b, as Fig. 3), per configuration:
  feature variance    lambda_k = E[(f_b . v_k)^2]
  quantization error  nu_k     = E[((f_q - f_b) . v_k)^2]
both divided by the configuration's total feature variance, and their ratio as an SNR, 10 log10(lambda_k / nu_k) dB.
Configurations of a group are averaged in log space over 40 log-spaced rank bins (mean = geometric mean over datasets).
Printed per group: SNR per rank band (1-7, 8-31, 32-127, 128-511) and the rank from which the mean error stays above the
mean variance (the start of the "tail" of Fig. 4(a)).  With --out, also draws the two-panel figure (needs matplotlib).

Groups (CLIP-B/16 W8A8):
  PTQ  min-max PTQ, the generator of the Fig. 3 cell on CIFAR-10, CIFAR-100, EuroSAT, GTSRB (steps fig3_cell, fig2a_ptq_*)
  QAT  the CLIP grid cells of nine datasets: the eight non-ImageNet ones of Fig. 2 and STL-10 (steps grid_ViT_B_16_openai_*)
Usage: python fig2a_measured.py [cells_fig3] [cells_grid] [--out fig2a_measured.pdf]"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('ptq_dir', nargs='?', default='cells_fig3'); ap.add_argument('grid_dir', nargs='?', default='cells_grid')
ap.add_argument('--out', default=None)
opt = ap.parse_args()
GROUPS = [
    ('(a) PTQ: rounding drowns the tail', 'W8A8 min-max PTQ, 4 datasets',
     [os.path.join(opt.ptq_dir, f'clip_ViT_B_16_openai_{d}_s0_ptq_w8a8.npz') for d in ('cifar10', 'cifar100', 'eurosat', 'gtsrb')]),
    ('(b) QAT: the same after fine-tuning', 'W8A8 QAT (CLIP grid), 9 datasets',
     [os.path.join(opt.grid_dir, f'clip_ViT_B_16_openai_{d}_qat_cc3m_contrast_preproj_w8a8.npz')
      for d in ('cifar10', 'cifar100', 'eurosat', 'fashionmnist', 'flowers', 'gtsrb', 'pets', 'stl10', 'svhn')]),
]
NBINS, BANDS = 40, [(1, 7), (8, 31), (32, 127), (128, 511)]


def spectra(path):
    d = np.load(path); Fb = d['F_b'].astype(np.float64); Fq = d['F_q'].astype(np.float64)
    Fb -= Fb.mean(0, keepdims=True); Fq -= Fq.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Fb, full_matrices=False)
    lam = ((Fb @ Vt.T) ** 2).mean(0); nu = (((Fq - Fb) @ Vt.T) ** 2).mean(0)
    keep = lam > lam[0] * 1e-9
    return lam[keep] / lam.sum(), nu[keep] / lam.sum()


curves = []
for title, sub, cells in GROUPS:
    S = [spectra(c) for c in cells]; D = min(len(l) for l, _ in S)
    edges = np.unique(np.round(np.logspace(0, np.log10(D), NBINS + 1)).astype(int) - 1); edges[0] = 0; edges[-1] = D
    kc = np.sqrt((edges[:-1] + 1) * edges[1:])
    b = lambda v: np.array([v[a:e].mean() for a, e in zip(edges[:-1], edges[1:])])
    L = np.log10([b(l[:D]) for l, _ in S]); N = np.log10([b(n[:D]) for _, n in S])
    lm, nm = L.mean(0), N.mean(0); above = nm > lm
    cross = next((i for i in range(len(lm)) if above[i:].all()), None); kx = None
    if cross is not None:
        kx = float(kc[0])
        if cross > 0:                                                # crossing rank: log-linear interpolation of the gap
            g0, g1 = (nm - lm)[cross - 1], (nm - lm)[cross]
            kx = float(10 ** (np.log10(kc[cross - 1]) + (np.log10(kc[cross]) - np.log10(kc[cross - 1])) * (-g0) / (g1 - g0)))
    print(f'{title}  [{sub}]')
    for lo, hi in BANDS:
        per = [10 * np.log10(l[lo - 1:min(hi, D)].sum() / n[lo - 1:min(hi, D)].sum()) for l, n in S]
        print(f'  ranks {lo:3d}-{hi:3d}  SNR {np.mean(per):+5.1f} dB  (datasets {min(per):+5.1f} to {max(per):+5.1f})')
    print('  error stays above variance from rank', 'never' if kx is None else f'{kx:.0f}')
    curves.append((title, sub, kc, L, N, kx, D))

if opt.out:
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
                         'font.size': 7, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'text.color': '#111827',
                         'axes.labelcolor': '#111827', 'xtick.color': '#6b7280', 'ytick.color': '#6b7280'})
    BAD, FP_COL, Q_COL = '#dc2626', '#334155', '#7c3aed'
    fig, axes = plt.subplots(2, 2, figsize=(4.9, 2.9), sharex='col', gridspec_kw=dict(height_ratios=[1.9, 1]))
    for j, (title, sub, kc, L, N, kx, D) in enumerate(curves):
        top, bot = axes[0][j], axes[1][j]
        for ax in (top, bot):
            if kx is not None:
                ax.axvspan(kx, D, color=BAD, alpha=0.08, lw=0)
            ax.set_xscale('log'); ax.set_xlim(1, D)
        for M, col, ls in ((L, FP_COL, '-'), (N, Q_COL, '--')):
            top.fill_between(kc, 10 ** M.min(0), 10 ** M.max(0), color=col, alpha=0.12, lw=0)
            top.plot(kc, 10 ** M.mean(0), color=col, lw=1.4, ls=ls)
        top.set_yscale('log'); top.minorticks_off()
        top.set_title(title, fontsize=7.5, weight='bold', pad=12)
        top.text(0.5, 1.015, sub, transform=top.transAxes, ha='center', va='bottom', fontsize=6, color='#6b7280')
        hi = 10 ** max(L.max(), N.max()); top.set_ylim(10 ** min(L.min(), N.min()) / 1.5, hi * 6)
        top.text(1.3, hi * 2.6, 'leading: class-level evidence\n' + r'feature variance $\lambda_k$', fontsize=5.8, color=FP_COL, va='center')
        top.text(1.3, 10 ** N.min(0)[:16].min() / 2.5, 'quantization error $\\nu_k$\n($f_q - f_b$)', fontsize=6, color=Q_COL, va='top')
        if kx is not None:
            right = kx * 1.08 > D / 3.5                              # too close to the edge: align the label on the right
            top.text(D * 0.96 if right else kx * 1.08, hi * 1.2, f'tail:\nerror >\nvariance\n($k\\geq${int(round(kx))})', fontsize=6,
                     color=BAD, va='top', ha='right' if right else 'left')
        snr = 10 * (L - N)
        bot.fill_between(kc, snr.min(0), snr.max(0), color=BAD, alpha=0.12, lw=0)
        bot.plot(kc, snr.mean(0), color=BAD, lw=1.2); bot.axhline(0, color='0.35', lw=0.6, ls=':')
        bot.set_xticks([1, 10, 100]); bot.set_xticklabels(['1', '10', '100']); bot.minorticks_off()
        bot.set_xlabel('principal direction $k$ (by variance)', labelpad=1)
    axes[0][0].set_ylabel('energy (share of total variance)', labelpad=2)
    axes[1][0].set_ylabel('SNR (dB)\n' + r'$10\log_{10}\lambda_k/\nu_k$', labelpad=2)
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.8)
    fig.savefig(opt.out, bbox_inches='tight'); print('wrote', opt.out)
