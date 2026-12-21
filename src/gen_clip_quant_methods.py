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

"""Multi-method PTQ deployment cells for CLIP-B/32.

Sibling to gen_clip_awq.py. Adds three QAT-like / SOTA PTQ recipes that share
the same pipeline (per-input-channel calibration, group-wise weight quant) but
differ in how the scale s is computed and (for SmoothQuant) whether activations
are quantised:

  METHOD=rtn          - Round-to-nearest. No calibration, s=1, group-wise W{W_BITS}
                         weights. Baseline.
  METHOD=smoothquant  - Per-input-channel s = (act_max^alpha) / (w_max^(1-alpha)),
                         normalised. Group-wise W{W_BITS} weights + per-token
                         dynamic A8 activation quant on Linear (the standard
                         SmoothQuant runtime).
  METHOD=gptq         - GPTQ on Linear layers: Hessian H = X^T X from CC3M
                         activations, quantise weight columns sequentially with
                         inverse-Hessian error compensation. Conv2d stays AWQ-RTN.

Same NPZ schema as gen_clip_awq.py so the existing T1/T3 pipeline reads it
unchanged. Output: clip_<MODEL>_<PRETRAINED>_<DATASET>_<METHOD>_w<W_BITS>.npz

Env: METHOD=rtn|smoothquant|gptq  W_BITS=6  GROUP=128  NCAL=128  ALPHA=0.5
     A_BITS=8 (only for smoothquant; 0 disables activation quant)
"""
import os, copy, random, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_clip_5vlm as G

DEV = G.DEV
DATA = G.DATA
METHOD = os.environ.get('METHOD', 'rtn').lower()
ALPHA = float(os.environ.get('ALPHA', '0.5'))
NCAL = int(os.environ.get('NCAL', '128'))
W_BITS = int(os.environ.get('W_BITS', '6'))
A_BITS = int(os.environ.get('A_BITS', '8'))   # smoothquant only
GROUP = int(os.environ.get('GROUP', '128'))
QW_LO = -(2 ** (W_BITS - 1)); QW_HI = (2 ** (W_BITS - 1)) - 1
QA_HI = (2 ** (A_BITS - 1)) - 1 if A_BITS > 0 else 0


def quant_w_groupwise(w):
    """Group-wise symmetric weight quant along input dim (canonical AWQ/GPTQ
    deployment kernel). Falls back to per-output-channel when group divides badly."""
    if GROUP > 0 and w.shape[1] % GROUP == 0:
        out_f, in_f = w.shape
        g = w.view(out_f, in_f // GROUP, GROUP)
        w_max = g.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
        ws = w_max / QW_HI
        w_int = (g / ws).round().clamp(QW_LO, QW_HI)
        return (w_int * ws).view(out_f, in_f)
    w_max = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    ws = w_max / QW_HI
    w_int = (w / ws).round().clamp(QW_LO, QW_HI)
    return w_int * ws


class QLin(nn.Module):
    """Linear with per-input-channel scale + group-wise W quant. METHOD-agnostic.
    Activation quant (per-token dynamic A8) is enabled only when QA_HI>0."""
    def __init__(self, lin, do_act_quant=False):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(lin.bias.data.clone(), requires_grad=False) if lin.bias is not None else None
        self.register_buffer('scale', torch.ones(lin.in_features, device=lin.weight.device))
        self.do_act_quant = do_act_quant

    def quantize(self):
        w_scaled = self.weight.data * self.scale.unsqueeze(0)
        self.weight.data.copy_(quant_w_groupwise(w_scaled))

    def forward(self, x):
        x = x / self.scale
        if self.do_act_quant and QA_HI > 0:
            # Per-token dynamic symmetric A8 (the standard SmoothQuant runtime).
            x_max = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            s = x_max / QA_HI
            x = (x / s).round().clamp(-QA_HI - 1, QA_HI) * s
        return F.linear(x, self.weight, self.bias)


class QConv(nn.Module):
    """Conv2d with per-input-channel scale + per-output-channel W quant.
    Used by every method (Conv2d is just the patch embed for ViT-B/32)."""
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(conv.bias.data.clone(), requires_grad=False) if conv.bias is not None else None
        self.register_buffer('scale', torch.ones(conv.in_channels, device=conv.weight.device))

    def quantize(self):
        w_scaled = self.weight.data * self.scale.view(1, -1, 1, 1)
        w_max = w_scaled.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        ws = w_max / QW_HI
        w_int = (w_scaled / ws).round().clamp(QW_LO, QW_HI)
        self.weight.data.copy_(w_int * ws)

    def forward(self, x):
        x = x / self.scale.view(1, -1, 1, 1)
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def replace_quant(visual, do_act_quant_lin):
    for name, m in list(visual.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            pn, _, at = name.rpartition('.')
            par = visual.get_submodule(pn) if pn else visual
            new = (QLin(m, do_act_quant=do_act_quant_lin) if isinstance(m, nn.Linear) else QConv(m)).to(DEV)
            setattr(par, at, new)
    return visual


def collect_act_stats(visual, loader, n_batches):
    """Per-input-channel activation magnitude for SmoothQuant / RTN(scale=1) /
    AWQ-style scale fitting. Plus per-layer flattened input matrix X for GPTQ."""
    mag, x_flat = {}, {}
    hooks = []

    def hk(name, is_conv):
        def f(mod, inp, _):
            x = inp[0].detach()
            if is_conv:
                m = x.abs().mean(dim=(0, 2, 3))
            else:
                xf = x.reshape(-1, x.shape[-1])
                m = xf.abs().mean(dim=0)
                if METHOD == 'gptq':
                    # Accumulate Hessian-prep matrix only for Linear.
                    cur = x_flat.get(name)
                    x_flat[name] = xf.float().cpu() if cur is None else torch.cat([cur, xf.float().cpu()], 0)
            m = m.float().cpu()
            mag[name] = m if name not in mag else (mag[name] + m) / 2
        return f

    for n_, m in visual.named_modules():
        if isinstance(m, QLin):
            hooks.append(m.register_forward_hook(hk(n_, False)))
        elif isinstance(m, QConv):
            hooks.append(m.register_forward_hook(hk(n_, True)))

    visual.eval()
    with torch.no_grad():
        seen = 0
        for b in loader:
            x = b[0] if isinstance(b, (tuple, list)) else b['img']
            visual(x.to(DEV))
            seen += 1
            if seen >= n_batches:
                break

    for h in hooks: h.remove()
    return mag, x_flat


def apply_awq_scale(visual, mag):
    """AWQ: s_i = act_mag^alpha (no weight term), clipped + normalised."""
    for n_, m in visual.named_modules():
        if isinstance(m, (QLin, QConv)):
            a = mag.get(n_)
            if a is None: continue
            s = a.clamp_min(1e-4).pow(ALPHA)
            s = s / s.mean().clamp_min(1e-8)
            s = s.clamp(1e-2, 1e2).to(DEV)
            m.scale.data.copy_(s); m.quantize()


def apply_smoothquant_scale(visual, mag):
    """SmoothQuant: s_i = act_max^alpha / w_max^(1-alpha), clipped + normalised."""
    for n_, m in visual.named_modules():
        if isinstance(m, QLin):
            a = mag.get(n_)
            if a is None: continue
            w_max = m.weight.data.abs().amax(dim=0).clamp_min(1e-8).cpu()
            s = (a.clamp_min(1e-4).pow(ALPHA) / w_max.pow(1 - ALPHA)).clamp_min(1e-4)
            s = s / s.mean().clamp_min(1e-8)
            s = s.clamp(1e-2, 1e2).to(DEV)
            m.scale.data.copy_(s); m.quantize()
        elif isinstance(m, QConv):
            a = mag.get(n_)
            if a is None: continue
            s = a.clamp_min(1e-4).pow(ALPHA)
            s = s / s.mean().clamp_min(1e-8)
            s = s.clamp(1e-2, 1e2).to(DEV)
            m.scale.data.copy_(s); m.quantize()


def apply_rtn(visual):
    """RTN: identity scale, just quantise."""
    for n_, m in visual.named_modules():
        if isinstance(m, (QLin, QConv)):
            m.quantize()


def gptq_quantize_layer(W, X, percdamp=0.01):
    """Standard GPTQ: column-by-column quant with inverse-Hessian error
    compensation. W: (out, in). X: (n, in) calibration inputs.
    Returns dequantized W of same shape, group-wise symmetric W{W_BITS}.
    """
    out_f, in_f = W.shape
    H = (X.t() @ X).to(DEV)  # (in, in)
    # Damping for invertibility.
    diag = torch.arange(in_f, device=DEV)
    H[diag, diag] += percdamp * H[diag, diag].mean().clamp_min(1e-6)
    # Cholesky inverse factor.
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)  # upper triangular
    except Exception:
        # Fallback: skip GPTQ correction (RTN only).
        return quant_w_groupwise(W).to(W.device)

    Wq = W.clone().to(DEV)
    Q = torch.zeros_like(Wq)

    if GROUP > 0 and in_f % GROUP == 0:
        n_groups = in_f // GROUP
    else:
        n_groups = 1

    # Process columns; quant scale per (out_channel, group).
    for gi in range(n_groups):
        c0 = gi * (in_f // n_groups); c1 = c0 + (in_f // n_groups)
        # Compute group scale on the running Wq window.
        block = Wq[:, c0:c1]
        w_max = block.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        ws = w_max / QW_HI

        for j in range(c0, c1):
            w = Wq[:, j]
            d = Hinv[j, j]
            q = (w / ws[:, 0]).round().clamp(QW_LO, QW_HI)
            q_dq = q * ws[:, 0]
            err = (w - q_dq) / d
            # Update remaining columns in this block to compensate.
            if j + 1 < c1:
                Wq[:, j + 1:c1] -= err.unsqueeze(1) * Hinv[j, j + 1:c1].unsqueeze(0)
            Q[:, j] = q_dq

    return Q.to(W.device)


def apply_gptq(visual, x_flat):
    """GPTQ on Linear layers; Conv2d falls back to RTN."""
    for n_, m in visual.named_modules():
        if isinstance(m, QLin):
            X = x_flat.get(n_)
            if X is None or X.shape[0] < 16:
                # Fallback to RTN if no calibration.
                m.quantize()
                continue
            # Cap calibration matrix size for memory.
            if X.shape[0] > 4096:
                idx = torch.randperm(X.shape[0])[:4096]
                X = X[idx]
            try:
                Wq = gptq_quantize_layer(m.weight.data, X)
                m.weight.data.copy_(Wq)
            except Exception as e:
                print(f'  GPTQ failed on {n_}: {e}; falling back to RTN', flush=True)
                m.quantize()
        elif isinstance(m, QConv):
            m.quantize()


def main():
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    MODEL = G.MODEL; PRETRAINED = G.PRETRAINED; DATASET = G.DATASET
    safe = MODEL.replace('-', '_')
    print(f'{METHOD.upper()} deployment cell  {MODEL}/{PRETRAINED}  on {DATASET}  W{W_BITS}'
          + (f'A{A_BITS}' if METHOD == 'smoothquant' else 'A16')
          + f'  alpha={ALPHA}  NCAL={NCAL}', flush=True)

    import open_clip
    use_qg = (PRETRAINED == 'openai')
    try:
        model, _, preproc = open_clip.create_model_and_transforms(
            MODEL, pretrained=PRETRAINED, force_quick_gelu=use_qg)
    except TypeError:
        model, _, preproc = open_clip.create_model_and_transforms(
            MODEL, pretrained=PRETRAINED)
    model = model.to(DEV).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tok = open_clip.get_tokenizer(MODEL)

    ds_eval, classnames, prompt_set = G.build_eval_dataset(preproc)
    print(f'  N_classes={len(classnames)}  N_test={len(ds_eval)}', flush=True)
    text_emb = G.build_text(model, tok, classnames, prompt_set)
    from torch.utils.data import DataLoader
    eval_loader = DataLoader(ds_eval, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    print(f'FP eval on {DATASET}...', flush=True)
    Cb_pre, Fb_proj, L_b, targets = G.eval_full(model.visual, text_emb, eval_loader)
    b_preds = L_b.argmax(1); fp_acc = (b_preds == targets).mean()
    print(f'  FP acc = {fp_acc:.4f}', flush=True)

    print(f'Building {METHOD.upper()} visual...', flush=True)
    visual_q = copy.deepcopy(model.visual).to(DEV)
    # All methods get per-token dynamic A8 when A_BITS>0; matches the W8A8
    # convention used in the rest of the paper.
    do_aq = (A_BITS > 0)
    visual_q = replace_quant(visual_q, do_act_quant_lin=do_aq)

    if METHOD == 'rtn':
        print('Skipping calibration (RTN baseline).', flush=True)
        apply_rtn(visual_q)
    else:
        print(f'Calibrating on CC3M ({NCAL} samples)...', flush=True)
        BATCH = 16
        n_batches = max(1, NCAL // BATCH)
        cc3m_calib = G.CC3MStream(preproc, n_max=NCAL + 50)
        cc3m_loader = DataLoader(cc3m_calib, batch_size=BATCH, num_workers=2, collate_fn=G.collate)
        mag, x_flat = collect_act_stats(visual_q, ((x, y) for x, y in cc3m_loader), n_batches=n_batches)
        if METHOD == 'smoothquant':
            apply_smoothquant_scale(visual_q, mag)
        elif METHOD == 'awq':
            apply_awq_scale(visual_q, mag)
        elif METHOD == 'gptq':
            apply_gptq(visual_q, x_flat)
        else:
            print(f'Unknown METHOD={METHOD}; aborting.', file=sys.stderr); return 1

    print(f'Post-{METHOD.upper()} eval...', flush=True)
    Cq_pre, Fq_proj, L_q, _ = G.eval_full(visual_q, text_emb, eval_loader)
    q_preds = L_q.argmax(1); q_acc = (q_preds == targets).mean()
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    print(f'  {METHOD.upper()} acc = {q_acc:.4f}  Δ={100*(q_acc-fp_acc):+.2f}pp  '
          f'flips={flip.sum()} IC={IC.sum()} CI={CI.sum()}', flush=True)

    suffix = f'{METHOD}_w{W_BITS}' + (f'a{A_BITS}' if A_BITS > 0 else '')
    out = os.path.join(DATA, f'clip_{safe}_{PRETRAINED}_{DATASET}_{suffix}.npz')
    np.savez_compressed(out, targets=targets.astype(np.int64), b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
                         L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                         F_b=Fb_proj.astype(np.float32), F_q=Fq_proj.astype(np.float32),
                         C_b_preproj=Cb_pre.astype(np.float32), C_q_preproj=Cq_pre.astype(np.float32),
                         text_emb=text_emb.cpu().numpy().astype(np.float32))
    print(f'  wrote {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
