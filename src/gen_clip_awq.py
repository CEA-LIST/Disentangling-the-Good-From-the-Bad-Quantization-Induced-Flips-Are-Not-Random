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

"""End-to-end AWQ deployment cell for CLIP-B/32 (OpenAI).

Drop-in replacement for gen_clip_5vlm.py's QAT recipe with the canonical AWQ
(activation-aware weight quantization) PTQ recipe:

  1. Hook input activations of every Linear / Conv2d in the visual tower,
     accumulate per-input-channel L2 magnitudes on a small CC3M calibration set.
  2. Per layer, compute scaling s_i = clip(act_mag_i ^ alpha, 1e-4, 1e4) and
     normalise so prod(s) over output channels is roughly 1 (avoids drift).
  3. Apply  W <- W * s ;  module folds 1/s into its forward pass on the input.
  4. Quantise scaled W to W4 per-output-channel symmetric (no activation quant).

Defaults: ALPHA=0.5 (AWQ canonical), W4 weights only, A16 activations (FP16
production stack), NCAL=128 CC3M images. No training iterations. Saves an NPZ
in the same schema as the QAT generator so the existing T1/T3 pipeline can read
it without modification.

Env:
  MODEL=ViT-B-32 PRETRAINED=openai DATASET=cifar10
  ALPHA=0.5 W_BITS=4 NCAL=128
"""
import os, copy, random, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_clip_5vlm as G   # reuse data loaders, eval, text builder

DEV = G.DEV
DATA = G.DATA
ALPHA = float(os.environ.get('ALPHA', '0.5'))
NCAL = int(os.environ.get('NCAL', '128'))
W_BITS = int(os.environ.get('W_BITS', '4'))
GROUP = int(os.environ.get('GROUP', '128'))   # 0 = per-output-channel, >0 = group size along input dim
QW_LO = -(2 ** (W_BITS - 1)); QW_HI = (2 ** (W_BITS - 1)) - 1


class AWQLin(nn.Module):
    """Linear with AWQ activation scaling and W4 weight quant.
    out = (x / s) @ (W * s).quantize().T + b   ==   x @ W.T + b   in the limit.
    """
    def __init__(self, lin):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(lin.bias.data.clone(), requires_grad=False) if lin.bias is not None else None
        # Per-input-channel scale; populated by AWQ pass.
        self.register_buffer('scale', torch.ones(lin.in_features, device=lin.weight.device))
        # Per-output-channel weight quant scale.
        self.register_buffer('w_scale', torch.ones(lin.out_features, 1, device=lin.weight.device))

    def quantize(self):
        # Apply scale to weight columns then quantise.
        w_scaled = self.weight.data * self.scale.unsqueeze(0)
        if GROUP > 0 and w_scaled.shape[1] % GROUP == 0:
            # Group-wise along input dim (canonical AWQ): each (out_channel, group)
            # gets its own scale. Reshape -> (out, n_groups, GROUP).
            out_f, in_f = w_scaled.shape
            g = w_scaled.view(out_f, in_f // GROUP, GROUP)
            w_max = g.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
            ws = w_max / QW_HI
            w_int = (g / ws).round().clamp(QW_LO, QW_HI)
            w_dq = (w_int * ws).view(out_f, in_f)
        else:
            # Per-output-channel symmetric.
            w_max = w_scaled.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
            ws = w_max / QW_HI
            w_int = (w_scaled / ws).round().clamp(QW_LO, QW_HI)
            w_dq = w_int * ws
        self.weight.data.copy_(w_dq)

    def forward(self, x):
        # input is divided by scale to compensate the weight scaling baked in.
        return F.linear(x / self.scale, self.weight, self.bias)


class AWQConv(nn.Module):
    """Conv2d with AWQ per-input-channel activation scaling and W4 weight quant."""
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(conv.bias.data.clone(), requires_grad=False) if conv.bias is not None else None
        self.register_buffer('scale', torch.ones(conv.in_channels, device=conv.weight.device))
        self.register_buffer('w_scale', torch.ones(conv.out_channels, 1, 1, 1, device=conv.weight.device))

    def quantize(self):
        # weight shape: (out, in, kH, kW). Scale along input dim.
        w_scaled = self.weight.data * self.scale.view(1, -1, 1, 1)
        w_max = w_scaled.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        ws = w_max / QW_HI
        w_int = (w_scaled / ws).round().clamp(QW_LO, QW_HI)
        w_dq = w_int * ws
        self.weight.data.copy_(w_dq)
        self.w_scale.data.copy_(ws)

    def forward(self, x):
        x = x / self.scale.view(1, -1, 1, 1)
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def replace_awq(visual):
    for name, m in list(visual.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            pn, _, at = name.rpartition('.')
            par = visual.get_submodule(pn) if pn else visual
            setattr(par, at, (AWQLin(m) if isinstance(m, nn.Linear) else AWQConv(m)).to(DEV))
    return visual


def awq_calibrate(visual, loader, n_batches):
    """Accumulate per-input-channel activation magnitudes via forward hooks."""
    stats = {}
    hooks = []

    def hk(name, is_conv):
        def f(mod, inp, _):
            x = inp[0].detach()
            if is_conv:
                # x: (B, C, H, W) -> per-C abs mean
                mag = x.abs().mean(dim=(0, 2, 3))
            else:
                # x: (..., C) -> per-C abs mean across all leading dims
                mag = x.abs().reshape(-1, x.shape[-1]).mean(dim=0)
            mag = mag.float().cpu()
            if name in stats:
                # exponential moving max (use mean of mean across batches)
                stats[name] = (stats[name] + mag) / 2
            else:
                stats[name] = mag
        return f

    for n_, m in visual.named_modules():
        if isinstance(m, AWQLin):
            hooks.append(m.register_forward_hook(hk(n_, False)))
        elif isinstance(m, AWQConv):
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

    # Apply AWQ scaling per layer.
    for n_, m in visual.named_modules():
        if not isinstance(m, (AWQLin, AWQConv)):
            continue
        mag = stats.get(n_)
        if mag is None:
            continue
        s = mag.clamp_min(1e-4).pow(ALPHA)
        # Normalise so geometric mean is 1; keeps activation magnitudes in range.
        s = s / s.mean().clamp_min(1e-8)
        s = s.clamp(1e-2, 1e2).to(DEV)
        m.scale.data.copy_(s)
        m.quantize()


def main():
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    MODEL = G.MODEL
    PRETRAINED = G.PRETRAINED
    DATASET = G.DATASET
    safe = MODEL.replace('-', '_')
    print(f'AWQ deployment cell  {MODEL}/{PRETRAINED}  on {DATASET}  W{W_BITS}A16  alpha={ALPHA}  NCAL={NCAL}', flush=True)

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

    print('Building AWQ visual...', flush=True)
    visual_q = copy.deepcopy(model.visual).to(DEV)
    visual_q = replace_awq(visual_q)

    print(f'Calibrating AWQ on CC3M ({NCAL} samples)...', flush=True)
    BATCH = 16
    n_batches = max(1, NCAL // BATCH)
    cc3m_calib = G.CC3MStream(preproc, n_max=NCAL + 50)
    cc3m_loader = DataLoader(cc3m_calib, batch_size=BATCH, num_workers=2, collate_fn=G.collate)
    awq_calibrate(visual_q, ((x, y) for x, y in cc3m_loader), n_batches=n_batches)

    print('Post-AWQ eval...', flush=True)
    Cq_pre, Fq_proj, L_q, _ = G.eval_full(visual_q, text_emb, eval_loader)
    q_preds = L_q.argmax(1); q_acc = (q_preds == targets).mean()
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    print(f'  AWQ acc = {q_acc:.4f}  Δ={100*(q_acc-fp_acc):+.2f}pp  flips={flip.sum()} IC={IC.sum()} CI={CI.sum()}', flush=True)

    out = os.path.join(DATA, f'clip_{safe}_{PRETRAINED}_{DATASET}_awq_w{W_BITS}.npz')
    np.savez_compressed(out, targets=targets.astype(np.int64), b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
                         L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                         F_b=Fb_proj.astype(np.float32), F_q=Fq_proj.astype(np.float32),
                         C_b_preproj=Cb_pre.astype(np.float32), C_q_preproj=Cq_pre.astype(np.float32),
                         text_emb=text_emb.cpu().numpy().astype(np.float32))
    print(f'  wrote {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
