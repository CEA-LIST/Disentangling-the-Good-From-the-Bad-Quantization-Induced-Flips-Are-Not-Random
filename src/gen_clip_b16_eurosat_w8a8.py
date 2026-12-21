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

"""Generate CLIP-B/16 W8A8 EuroSAT cell with light CC3M-contrastive QAT.

Recipe (matches the canonical paper's "cocolight / cc3m-contrast" QAT):
  1. Replace every nn.Linear / nn.Conv2d in the visual encoder with a STE
     fake-quant module (per-channel sym int8 weights, per-token sym int8
     dynamic activations, learnable activation scale).  MultiheadAttention's
     in_proj_weight is left FP (matches the reference recipe).
  2. Run 100 iterations of symmetric InfoNCE between the quantized image
     embedding and the FP text embedding on CC3M image-caption pairs
     (batch 64, AdamW lr=1e-6).  This is the "light" CC3M-QAT step.
  3. Eval the trained quantized visual on EuroSAT zero-shot, save full
     spectral-schema .npz under data/.

Run:
  python src/gen_clip_b16_eurosat_w8a8.py --n-eval 8000 --qat-iters 100
"""
import os, sys, time, copy, io, tarfile, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, Subset
import torchvision
from PIL import Image

import open_clip


DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CACHE = '/path/to/clip_cache'
CC3M_TAR = '/path/to/cc3m/cc3m_shards_00000.tar'

EUROSAT_CLASSES = [
    'Annual Crop Land', 'Forest', 'Herbaceous Vegetation Land', 'Highway',
    'Industrial Buildings', 'Pasture Land', 'Permanent Crop Land',
    'Residential Buildings', 'River', 'Sea or Lake'
]
EUROSAT_TEMPLATES = ['a centered satellite photo of {}.']

Q_LO, Q_HI = -127, 127


def t_log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------- STE fake-quant modules (QAT-friendly, FP weights trainable) ----------

class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, lo, hi):
        return (x / scale).round().clamp(lo, hi) * scale
    @staticmethod
    def backward(ctx, g):
        return g, None, None, None


def per_channel_w_quant(w, dim=0):
    other = tuple(d for d in range(w.dim()) if d != dim)
    s = w.detach().abs().amax(dim=other, keepdim=True).clamp_min(1e-8) / Q_HI
    return FakeQuantSTE.apply(w, s, Q_LO, Q_HI)


class QuantLinear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
    def forward(self, x):
        # per-token (last-dim) sym int8 dynamic activation
        s_a = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-8) / Q_HI
        x_q = FakeQuantSTE.apply(x, s_a, Q_LO, Q_HI)
        w_q = per_channel_w_quant(self.weight, dim=0)
        return F.linear(x_q, w_q, self.bias)


class QuantConv2d(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None
    def forward(self, x):
        s_a = x.detach().abs().max().clamp_min(1e-8) / Q_HI
        x_q = FakeQuantSTE.apply(x, s_a, Q_LO, Q_HI)
        w_q = per_channel_w_quant(self.weight, dim=0)
        return F.conv2d(x_q, w_q, self.bias,
                         stride=self.stride, padding=self.padding,
                         dilation=self.dilation, groups=self.groups)


def replace_with_quant(visual):
    """Replace every Linear and Conv2d with STE fake-quant. Leave MHA in_proj
    FP (matches the canonical CC3M-QAT recipe in gen_clip_qat_coco_imagenet.py)."""
    n_lin = n_conv = 0
    for name, m in list(visual.named_modules()):
        if isinstance(m, nn.Linear):
            pname, _, attr = name.rpartition('.')
            parent = visual.get_submodule(pname) if pname else visual
            setattr(parent, attr, QuantLinear(m).to(DEV)); n_lin += 1
        elif isinstance(m, nn.Conv2d):
            pname, _, attr = name.rpartition('.')
            parent = visual.get_submodule(pname) if pname else visual
            setattr(parent, attr, QuantConv2d(m).to(DEV)); n_conv += 1
    return n_lin, n_conv


# ---------- CC3M tar loader ----------

class CC3MTarStream(IterableDataset):
    """Iterate (image_tensor, caption_string) pairs from a CC3M webdataset tar."""
    def __init__(self, tar_path, transform, n_max=10000):
        self.tar_path = tar_path
        self.tfm = transform
        self.n_max = n_max
    def __iter__(self):
        count = 0
        # group jpg+txt by basename
        with tarfile.open(self.tar_path, 'r') as tf:
            buf = {}
            for member in tf:
                if not member.isfile(): continue
                base, _, ext = member.name.rpartition('.')
                if ext not in ('jpg', 'txt'): continue
                f = tf.extractfile(member)
                if f is None: continue
                if ext == 'jpg':
                    buf.setdefault(base, {})['jpg'] = f.read()
                elif ext == 'txt':
                    buf.setdefault(base, {})['txt'] = f.read().decode('utf-8', errors='ignore')
                if 'jpg' in buf.get(base, {}) and 'txt' in buf[base]:
                    rec = buf.pop(base)
                    try:
                        img = Image.open(io.BytesIO(rec['jpg'])).convert('RGB')
                        yield self.tfm(img), rec['txt']
                        count += 1
                        if count >= self.n_max: return
                    except Exception:
                        continue


def collate_pairs(batch):
    imgs = torch.stack([b[0] for b in batch])
    txts = [b[1] for b in batch]
    return imgs, txts


# ---------- Data + model ----------

def load_eurosat(preprocess, n_max=None, seed=0):
    root = os.path.join(DATA, 'eurosat_torchvision')
    os.makedirs(root, exist_ok=True)
    ds = torchvision.datasets.EuroSAT(root=root, transform=preprocess, download=True)
    if n_max and len(ds) > n_max:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), n_max, replace=False).tolist()
        ds = Subset(ds, idx)
    return ds


@torch.no_grad()
def encode_text_prototypes(model, tokenizer, classes, templates):
    embs = []
    for c in classes:
        prompts = [t.format(c) for t in templates]
        tokens = tokenizer(prompts).to(DEV)
        e = model.encode_text(tokens).float()
        e = e / e.norm(dim=-1, keepdim=True)
        embs.append(e.mean(0) / e.mean(0).norm())
    return torch.stack(embs)


@torch.no_grad()
def forward_features(visual, T, loader, scale=100.0):
    F_all, L_all, y_all = [], [], []
    for i, (x, y) in enumerate(loader):
        x = x.to(DEV)
        f = visual(x).float()
        fn = f / f.norm(dim=-1, keepdim=True)
        logits = scale * fn @ T.T
        F_all.append(f.cpu()); L_all.append(logits.cpu()); y_all.append(y)
        if (i + 1) % 50 == 0:
            t_log(f'    batch {i+1}/{len(loader)}')
    return (torch.cat(F_all).numpy(),
            torch.cat(L_all).numpy(),
            torch.cat(y_all).numpy())


def cc3m_qat(model, visual_q, tokenizer, preproc, n_iters=100, batch=64, lr=1e-6):
    """100-iteration symmetric InfoNCE between quantized image embedding
    and FP text embedding. Updates only `visual_q.parameters()` (the FP
    weights of the STE QuantLinear/QuantConv2d modules)."""
    train_ds = CC3MTarStream(CC3M_TAR, preproc, n_max=n_iters * batch + 256)
    loader = DataLoader(train_ds, batch_size=batch, num_workers=2,
                         collate_fn=collate_pairs, drop_last=True)
    opt = torch.optim.AdamW(
        [p for p in visual_q.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-4)
    # Keep both modules in eval() mode (no dropout/no stochastic depth);
    # gradients still flow through the STE quantizers because the FP weight
    # parameters have requires_grad=True.
    visual_q.eval(); model.eval()
    for p in model.parameters(): p.requires_grad_(False)

    step = 0
    losses = []
    for imgs, txts in loader:
        if step >= n_iters: break
        imgs = imgs.to(DEV)
        with torch.no_grad():
            tokens = tokenizer(txts).to(DEV)
            t_emb = model.encode_text(tokens).float()
            t_emb = t_emb / t_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        i_emb = visual_q(imgs).float()
        i_emb = i_emb / i_emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        logits = 100.0 * i_emb @ t_emb.T
        labels = torch.arange(len(imgs), device=DEV)
        loss = (F.cross_entropy(logits, labels) +
                 F.cross_entropy(logits.T, labels)) / 2
        if not torch.isfinite(loss):
            t_log(f'  step {step}: non-finite loss={loss.item()}, skipping')
            step += 1; continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(visual_q.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if (step + 1) % 10 == 0 or step == 0:
            t_log(f'  QAT step {step+1}/{n_iters}  loss={loss.item():.4f}  '
                  f'mean10={np.mean(losses[-10:]):.4f}')
        step += 1


def main(n_eval=8000, n_calib=1024, batch=64, qat_iters=100, qat_lr=1e-6, qat_batch=32):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    t_log(f'device={DEV} n_eval={n_eval} batch={batch} qat_iters={qat_iters}')

    t_log('load CLIP-B/16 OpenAI (quick_gelu=True)')
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-16-quickgelu', pretrained='openai', cache_dir=CACHE)
    tokenizer = open_clip.get_tokenizer('ViT-B-16-quickgelu')
    model = model.to(DEV).eval()

    t_log('encode EuroSAT text prototypes')
    T = encode_text_prototypes(model, tokenizer, EUROSAT_CLASSES, EUROSAT_TEMPLATES)
    t_log(f'T shape={T.shape}')

    t_log('load EuroSAT')
    ds = load_eurosat(preprocess, n_max=n_eval, seed=0)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    t_log(f'EuroSAT N={len(ds)}')

    # FP baseline forward
    t_log('FP forward')
    F_b, L_b, targets = forward_features(model.visual, T, loader)
    b_preds = L_b.argmax(1)
    acc_b = (b_preds == targets).mean()
    t_log(f'FP acc={acc_b*100:.3f}%')

    # Build QAT-style W8A8 visual
    t_log('build W8A8 STE fake-quant visual (Linear + Conv2d only; MHA in_proj FP)')
    visual_q = copy.deepcopy(model.visual).to(DEV)
    n_lin, n_conv = replace_with_quant(visual_q)
    n_trainable = sum(p.numel() for p in visual_q.parameters() if p.requires_grad)
    t_log(f'replaced {n_lin} Linear, {n_conv} Conv2d  |  {n_trainable/1e6:.1f} M FP params')

    # Pre-QAT eval (sanity)
    t_log('pre-QAT W8A8 forward')
    visual_q.eval()
    F_q0, L_q0, _ = forward_features(visual_q, T, loader)
    acc_q0 = (L_q0.argmax(1) == targets).mean()
    t_log(f'pre-QAT W8A8 acc={acc_q0*100:.3f}%  Δ={(acc_q0-acc_b)*100:+.3f}pp')

    # Light CC3M-contrastive QAT
    t_log(f'CC3M-light QAT  iters={qat_iters} batch={qat_batch} lr={qat_lr:g}')
    cc3m_qat(model, visual_q, tokenizer, preprocess,
             n_iters=qat_iters, batch=qat_batch, lr=qat_lr)

    # Post-QAT eval
    t_log('post-QAT W8A8 forward')
    visual_q.eval()
    F_q, L_q, _ = forward_features(visual_q, T, loader)
    q_preds = L_q.argmax(1)
    acc_q = (q_preds == targets).mean()
    delta = (acc_q - acc_b) * 100
    t_log(f'post-QAT W8A8 acc={acc_q*100:.3f}%  Δ={delta:+.3f}pp')

    if abs(delta) > 1.0:
        t_log(f'WARNING: |Δ|={abs(delta):.2f}pp > 1pp — not matched-accuracy regime')

    out = os.path.join(DATA, 'clip_b16_eurosat_w8a8_matched.npz')
    np.savez_compressed(
        out,
        F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32),
        L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
        b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
        targets=targets.astype(np.int64),
        text_emb=T.cpu().numpy().astype(np.float32),
    )
    t_log(f'wrote {out} ({os.path.getsize(out)/1024/1024:.1f} MB)')

    flips = b_preds != q_preds
    ic = flips & (q_preds == targets)
    ci = flips & (b_preds == targets)
    print(f'\nN={len(targets)}  acc_b={acc_b*100:.3f}%  acc_q={acc_q*100:.3f}%  Δ={delta:+.3f}pp')
    print(f'flips={flips.sum()}  IC={ic.sum()}  CI={ci.sum()}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-eval', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--qat-iters', type=int, default=100)
    ap.add_argument('--qat-batch', type=int, default=32)
    ap.add_argument('--qat-lr', type=float, default=1e-6)
    args = ap.parse_args()
    main(n_eval=args.n_eval, batch=args.batch, qat_batch=args.qat_batch,
         qat_iters=args.qat_iters, qat_lr=args.qat_lr)
