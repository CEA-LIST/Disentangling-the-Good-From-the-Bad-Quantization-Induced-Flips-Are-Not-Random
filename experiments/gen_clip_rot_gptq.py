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

"""QuaRot-proper for CLIP-B/16: orthogonal rotation (incoherence) + GPTQ weight
rounding, vs the min-max RTN control.
With GPTQ compensating the weight-rounding error, the rotated arm should
match or beat min-max on Delta-acc, not lose to it.

Same quant surface as the RTN cells (conv1 RTN + MLP c_fc/c_proj; attn is read
directly by nn.MultiheadAttention and is not quantized). The ONLY change from the
RTN arms is that c_fc/c_proj weights are rounded with GPTQ (error-feedback along
input columns, per-output-channel symmetric scale, dynamic per-token activations).

Arms produced: norot_gptq, rot_gptq  at W8A8 and W6A6.
Rotation fusion is copied verbatim from gen_clip_rotation_cells.py (exact, gated).
"""
import os, sys, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPRO_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, REPRO_SRC)
from gen_clip_b16_eurosat_w8a8 import (t_log, encode_text_prototypes,
                                       forward_features, DEV, DATA, CACHE)
from gen_clip_b16_multi_w8a8 import CONFIGS, load_dataset, subset
import torchvision, open_clip
from gen_clip_b16_multi_w8a8 import wrap_rgb

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_clip_rotgptq')
ABITS = int(os.environ.get('ABITS', '0'))  # 0 = same as weight bits
os.makedirs(OUT, exist_ok=True)


# ---------------- quant modules ----------------
class FakeQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, lo, hi):
        return (x / scale).round().clamp(lo, hi) * scale
    @staticmethod
    def backward(ctx, g):
        return g, None, None, None


class QLinear(nn.Module):
    def __init__(self, lin, bits):
        super().__init__()
        self.hi = 2 ** (bits - 1) - 1
        self.lo = -self.hi - 1
        ab = ABITS or bits
        self.a_hi = 2 ** (ab - 1) - 1
        self.a_lo = -self.a_hi - 1
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        self.collecting = False
        self.gptq_done = False
        self.register_buffer('w_scale', torch.zeros(self.weight.shape[0], 1))
        self.H = None
        self.nsamples = 0

    def forward(self, x):
        s_a = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / self.a_hi
        x_q = FakeQuant.apply(x, s_a, self.a_lo, self.a_hi)
        if self.collecting:
            x2 = x_q.detach().reshape(-1, x_q.shape[-1]).float()
            if self.H is None:
                self.H = torch.zeros(x2.shape[1], x2.shape[1], device=x2.device)
            self.H += x2.t() @ x2
            self.nsamples += x2.shape[0]
        if self.gptq_done:
            w_q = self.weight            # already on grid
        else:
            s_w = self.weight.detach().abs().amax(1, keepdim=True).clamp_min(1e-8) / self.hi
            w_q = FakeQuant.apply(self.weight, s_w, self.lo, self.hi)
        return F.linear(x_q, w_q, self.bias)


class QConv2d(nn.Module):
    def __init__(self, conv, bits):
        super().__init__()
        self.hi = 2 ** (bits - 1) - 1
        self.lo = -self.hi - 1
        ab = ABITS or bits
        self.a_hi = 2 ** (ab - 1) - 1
        self.a_lo = -self.a_hi - 1
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None

    def forward(self, x):
        s_a = x.detach().abs().max().clamp_min(1e-8) / self.a_hi
        x_q = FakeQuant.apply(x, s_a, self.a_lo, self.a_hi)
        w = self.weight
        s_w = w.detach().abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-8) / self.hi
        w_q = FakeQuant.apply(w, s_w, self.lo, self.hi)
        return F.conv2d(x_q, w_q, self.bias, stride=self.stride,
                        padding=self.padding, dilation=self.dilation, groups=self.groups)


def quantize_visual(visual, bits):
    n = 0
    for name, m in list(visual.named_modules()):
        if isinstance(m, (QLinear, QConv2d)):
            continue
        if isinstance(m, nn.Linear):
            pname, _, attr = name.rpartition('.')
            parent = visual.get_submodule(pname) if pname else visual
            setattr(parent, attr, QLinear(m, bits).to(DEV)); n += 1
        elif isinstance(m, nn.Conv2d):
            pname, _, attr = name.rpartition('.')
            parent = visual.get_submodule(pname) if pname else visual
            setattr(parent, attr, QConv2d(m, bits).to(DEV)); n += 1
    return n


# ---------------- Hadamard (proper QuaRot rotation) ----------------
def _paley_h12():
    p = 11
    qr = set((i * i) % p for i in range(1, p))
    def chi(a):
        a %= p
        return 0 if a == 0 else (1 if a in qr else -1)
    S = np.array([[chi(i - j) for j in range(p)] for i in range(p)], dtype=np.float64)
    for s1 in (1, -1):
        for s2 in (1, -1):
            H = np.ones((12, 12))
            H[1:, 0] = s1
            H[1:, 1:] = S + s2 * np.eye(p)
            if np.allclose(H @ H.T, 12 * np.eye(12)):
                return H
    raise RuntimeError('no H12')


def hadamard_768(device):
    from scipy.linalg import hadamard as syl
    H64 = syl(64).astype(np.float64)
    H12 = _paley_h12()
    H = np.kron(H64, H12)                      # 768 x 768, entries +-1
    H = H / np.sqrt(768.0)
    return torch.tensor(H, dtype=torch.float32, device=device)


# ---------------- SpinQuant (learned residual-stream rotation) ----------------
@torch.no_grad()
def collect_stream_acts(visual, loader, max_tokens=20000):
    """Collect residual-stream activations (resblock inputs) that R1 rotates."""
    buf = []
    def pre_hook(m, inp):
        x = inp[0].detach()
        buf.append(x.reshape(-1, x.shape[-1]).float())
    hs = [blk.register_forward_pre_hook(pre_hook) for blk in visual.transformer.resblocks]
    n = 0
    for x, _ in loader:
        visual(x.to(DEV)); n += 1
        if sum(b.shape[0] for b in buf) > max_tokens or n >= 6:
            break
    for h in hs:
        h.remove()
    X = torch.cat(buf, 0)
    if X.shape[0] > max_tokens:
        idx = torch.randperm(X.shape[0], device=X.device)[:max_tokens]
        X = X[idx]
    return X


def learn_spinquant_rotation(X, d, steps=300, lr=0.02):
    """Learn an orthogonal R (SpinQuant R1) minimizing the per-token peak
    magnitude of the rotated residual stream (incoherence -> smaller act-quant
    scale). R = matrix_exp(A - A^T), A a learned generator."""
    A = torch.zeros(d, d, device=X.device, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    base = X.abs().amax(1).mean().item()
    for _ in range(steps):
        R = torch.matrix_exp(A - A.t())
        loss = (X @ R).abs().amax(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        R = torch.matrix_exp(A - A.t())
        final = (X @ R).abs().amax(1).mean().item()
        ortho = (R.t() @ R - torch.eye(d, device=X.device)).abs().max().item()
    t_log(f'SpinQuant: peak |act| {base:.3f} -> {final:.3f}, orthogonality err {ortho:.2e}')
    return R.detach()


# ---------------- rotation fusion (verbatim) ----------------
class Rotate(nn.Module):
    def __init__(self, Q):
        super().__init__(); self.register_buffer('Q', Q)
    def forward(self, x):
        return x @ self.Q


class GenRMS(nn.Module):
    def __init__(self, u, eps):
        super().__init__(); self.register_buffer('u', u); self.eps = eps; self.d = u.numel()
    def forward(self, x):
        xc = x - ((x @ self.u) / self.d).unsqueeze(-1) * self.u
        var = xc.pow(2).mean(-1, keepdim=True)
        return xc * torch.rsqrt(var + self.eps)


@torch.no_grad()
def fuse_and_rotate(visual, Q):
    d = Q.shape[0]; Qt = Q.t().contiguous()
    u = (Q.t() @ torch.ones(d, device=Q.device))
    visual.ln_pre = nn.Sequential(visual.ln_pre, Rotate(Q)).to(DEV)
    for blk in visual.transformer.resblocks:
        for ls_name, writer in [('ls_1', blk.attn.out_proj), ('ls_2', blk.mlp.c_proj)]:
            ls = getattr(blk, ls_name, None)
            if ls is not None and not isinstance(ls, nn.Identity):
                g = ls.gamma.data
                writer.weight.data = g[:, None] * writer.weight.data
                if writer.bias is not None:
                    writer.bias.data = g * writer.bias.data
                setattr(blk, ls_name, nn.Identity())
        g, b, eps = blk.ln_1.weight.data, blk.ln_1.bias.data, blk.ln_1.eps
        W = blk.attn.in_proj_weight.data
        blk.attn.in_proj_bias.data += W @ b
        blk.attn.in_proj_weight.data = (W * g[None, :]) @ Q
        blk.ln_1 = GenRMS(u.clone(), eps).to(DEV)
        blk.attn.out_proj.weight.data = Qt @ blk.attn.out_proj.weight.data
        if blk.attn.out_proj.bias is not None:
            blk.attn.out_proj.bias.data = Qt @ blk.attn.out_proj.bias.data
        g, b, eps = blk.ln_2.weight.data, blk.ln_2.bias.data, blk.ln_2.eps
        W = blk.mlp.c_fc.weight.data
        blk.mlp.c_fc.bias.data += W @ b
        blk.mlp.c_fc.weight.data = (W * g[None, :]) @ Q
        blk.ln_2 = GenRMS(u.clone(), eps).to(DEV)
        blk.mlp.c_proj.weight.data = Qt @ blk.mlp.c_proj.weight.data
        if blk.mlp.c_proj.bias is not None:
            blk.mlp.c_proj.bias.data = Qt @ blk.mlp.c_proj.bias.data
    g, b, eps = visual.ln_post.weight.data, visual.ln_post.bias.data, visual.ln_post.eps
    P = visual.proj.data
    out_bias = P.t() @ b
    visual.proj.data = Qt @ (g[:, None] * P)
    visual.ln_post = GenRMS(u.clone(), eps).to(DEV)
    visual.register_forward_hook(lambda m, i, o: o + out_bias.to(o.dtype))
    return visual


# ---------------- GPTQ ----------------
@torch.no_grad()
def gptq_quant(W, H, hi, lo, blocksize=128, percdamp=0.10):
    W = W.clone().float()
    rows, cols = W.shape
    scale = (W.abs().amax(1, keepdim=True) / hi).clamp_min(1e-8)  # rows x 1
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0; W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H)).clamp_min(1e-8)
    idx = torch.arange(cols, device=W.device)
    H[idx, idx] += damp
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)   # upper: Hinv = U^T U
    Q = torch.zeros_like(W)
    s = scale.squeeze(1)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(cnt):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = (w / s).round().clamp(lo, hi) * s
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, scale


@torch.no_grad()
def apply_gptq(visual, calib_loader, percdamp=0.10):
    qlins = [m for _, m in visual.named_modules() if isinstance(m, QLinear)]
    for m in qlins:
        m.collecting = True; m.H = None; m.nsamples = 0
    for x, _ in calib_loader:
        visual(x.to(DEV))
    ng = 0
    for m in qlins:
        m.collecting = False
        if m.nsamples == 0:            # never called (attn out_proj under MHA)
            continue
        Q, sc = gptq_quant(m.weight.data, m.H, m.hi, m.lo, percdamp=percdamp)
        m.weight.data = Q.to(m.weight.dtype)
        m.w_scale.data = sc.to(m.w_scale.dtype)
        m.gptq_done = True
        m.H = None; ng += 1
    return ng


# ---------------- calibration set (disjoint from eval) ----------------
def calib_loader(datasets, preprocess, n_eval, n_calib_each, batch):
    subs = []
    for name in datasets:
        ds = load_dataset(name, preprocess, None)          # full
        n = len(ds)
        rng0 = np.random.default_rng(0)
        eval_idx = set(rng0.choice(n, min(n_eval, n), replace=False).tolist()) if n > n_eval else set(range(n))
        pool = [i for i in range(n) if i not in eval_idx]
        rng = np.random.default_rng(777)
        take = rng.choice(len(pool), min(n_calib_each, len(pool)), replace=False)
        subs.append(Subset(ds, [pool[i] for i in take]))
    from torch.utils.data import ConcatDataset
    cds = ConcatDataset(subs)
    return DataLoader(cds, batch_size=batch, shuffle=True, num_workers=2)


# ---------------- driver ----------------
@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-eval', type=int, default=4000)
    ap.add_argument('--n-calib-each', type=int, default=96)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--bits', type=int, nargs='+', default=[8, 6])
    ap.add_argument('--arms', nargs='+', default=['norot_rtn', 'rot_rtn', 'norot_gptq', 'rot_gptq'])
    ap.add_argument('--rot', choices=['random', 'hadamard', 'spinquant'], default='hadamard')
    ap.add_argument('--percdamp', type=float, default=0.10)
    ap.add_argument('--datasets', nargs='+', default=['eurosat', 'gtsrb', 'svhn', 'fmnist'])
    opt = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    t_log('load CLIP-B/16 OpenAI (quick_gelu)')
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-16-quickgelu', pretrained='openai', cache_dir=CACHE)
    tokenizer = open_clip.get_tokenizer('ViT-B-16-quickgelu')
    model = model.to(DEV).eval().float()

    d = model.visual.proj.shape[0]
    cloader = calib_loader(opt.datasets, preprocess, opt.n_eval, opt.n_calib_each, opt.batch)
    t_log(f'calibration pool: {len(cloader.dataset)} images')

    ROT_TAG = {'hadamard': 'quarot', 'spinquant': 'spin', 'random': 'rot'}[opt.rot]
    if opt.rot == 'hadamard':
        Q = hadamard_768(DEV)
        t_log(f'rotation = Hadamard H64xH12 (QuaRot), d={d}')
    elif opt.rot == 'spinquant':
        with torch.enable_grad():
            X = collect_stream_acts(model.visual, cloader)
            Q = learn_spinquant_rotation(X, d)
        t_log(f'rotation = SpinQuant learned, d={d}')
    else:
        g = torch.Generator().manual_seed(0)
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        Q = Q.to(DEV).float()
        t_log(f'rotation = random orthogonal (d={d})')

    # validation gate: rotated FP tower reproduces stock logits
    vis_rot_fp = fuse_and_rotate(copy.deepcopy(model.visual), Q).eval()
    x = torch.randn(8, 3, 224, 224, device=DEV)
    f0, f1 = model.visual(x).float(), vis_rot_fp(x).float()
    rel = (f0 - f1).abs().max().item() / f0.abs().max().item()
    t_log(f'VALIDATION GATE: rotated-FP rel max|Δ|={rel:.2e}')
    assert rel < 1e-3, 'rotation fusion not exact'
    del vis_rot_fp

    # precompute text prototypes + eval loaders once
    Ts, loaders, F_bs, L_bs, tgs, accbs = {}, {}, {}, {}, {}, {}
    for name, classes, templates in CONFIGS:
        if name not in opt.datasets:
            continue
        Ts[name] = encode_text_prototypes(model, tokenizer, classes, templates)
        ds = load_dataset(name, preprocess, opt.n_eval)
        loaders[name] = DataLoader(ds, batch_size=opt.batch, shuffle=False, num_workers=2, pin_memory=True)
        F_b, L_b, targets = forward_features(model.visual, Ts[name], loaders[name])
        F_bs[name], L_bs[name], tgs[name] = F_b, L_b, targets
        accbs[name] = (L_b.argmax(1) == targets).mean()
        t_log(f'{name} FP acc={accbs[name]*100:.2f}%  N={len(targets)}')

    for bits in opt.bits:
        for arm in opt.arms:
            arm_out = (ROT_TAG + arm[3:]) if arm.startswith('rot') else arm   # rot_gptq -> quarot_gptq / spin_gptq
            t_log(f'=== building {arm_out} W{bits}A{bits} ===')
            v = copy.deepcopy(model.visual)
            if arm.startswith('rot'):
                v = fuse_and_rotate(v, Q)
            quantize_visual(v, bits); v.eval()
            if arm.endswith('gptq'):
                ng = apply_gptq(v, cloader, percdamp=opt.percdamp)
                t_log(f'{arm_out} W{bits}: GPTQ applied to {ng} linears')
            else:
                t_log(f'{arm_out} W{bits}: RTN (no GPTQ)')
            for name in opt.datasets:
                out = os.path.join(OUT, f'clip_b16_{name}_{arm_out}_w{bits}a{ABITS or bits}.npz')
                if os.path.exists(out):
                    t_log(f'{name}/{arm_out}/w{bits}: [skip]'); continue
                F_q, L_q, _ = forward_features(v, Ts[name], loaders[name])
                q_preds = L_q.argmax(1); tg = tgs[name]; bp = L_bs[name].argmax(1)
                acc_q = (q_preds == tg).mean()
                flips = bp != q_preds
                ic = int((flips & (q_preds == tg)).sum()); ci = int((flips & (bp == tg)).sum())
                print(f'{name}/{arm_out}/w{bits}: acc_b={accbs[name]*100:.2f} acc_q={acc_q*100:.2f} '
                      f'D={100*(acc_q-accbs[name]):+.2f}pp flips={int(flips.sum())} IC={ic} CI={ci}', flush=True)
                np.savez_compressed(
                    out, F_b=F_bs[name].astype(np.float32), F_q=F_q.astype(np.float32),
                    L_b=L_bs[name].astype(np.float32), L_q=L_q.astype(np.float32),
                    b_preds=bp.astype(np.int64), q_preds=q_preds.astype(np.int64),
                    targets=tg.astype(np.int64), text_emb=Ts[name].cpu().numpy().astype(np.float32))
            del v
            torch.cuda.empty_cache()
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
