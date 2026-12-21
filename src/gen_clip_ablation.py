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

"""CLIP QAT vs PTQ vs regularization ablation — multi-seed.

MODE ∈ {qat, ptq, gauss, dropout, dropblock}
  qat       — COCO InfoNCE fake-quant fine-tune (super-light, existing recipe)
  ptq       — static calibrate on COCO images, no fine-tune
  gauss     — add N(0, (σ·std(W))²) noise to visual.Linear weights
  dropout   — inference-time dropout on visual features before projection
  dropblock — token-dropout in transformer resblocks

SEED: controls stochastic reg + QAT dataloader order.
FP32 teacher model is identical across all modes (cached open_clip download).

Writes: data/clip_{safe_model}_{pretrained}_{dataset}_s{seed}_{mode}_w{bits}a{bits}.npz
"""
import os, json, random, copy
from PIL import Image
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import open_clip
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BITS = int(os.environ.get('BITS', '8'))
Q_LO = -(2 ** (BITS - 1)); Q_HI = (2 ** (BITS - 1)) - 1
MODEL = os.environ.get('MODEL', 'ViT-B-16')
PRETRAINED = os.environ.get('PRETRAINED', 'openai')
DATASET = os.environ.get('DATASET', 'cifar10').lower()
MODE = os.environ.get('MODE', 'qat').lower()
SEED = int(os.environ.get('SEED', '0'))
N_ITERS = int(os.environ.get('N_ITERS', '100'))
LR = float(os.environ.get('LR', '1e-6'))
BATCH = int(os.environ.get('BATCH', '64'))
STRENGTH = float(os.environ.get('STRENGTH', '-1'))
OUT_SUFFIX = os.environ.get('OUT_SUFFIX', '')

COCO_ROOT = '/path/to/coco2014'
ANNO = f'{COCO_ROOT}/annotations/captions_train2014.json'
IMG_DIR = f'{COCO_ROOT}/train2014'


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, lo, hi):
        q = (x / scale).round().clamp(lo, hi) * scale
        ctx.save_for_backward(x, scale); ctx.lo = lo; ctx.hi = hi
        return q
    @staticmethod
    def backward(ctx, g):
        x, scale = ctx.saved_tensors
        mask = ((x / scale >= ctx.lo) & (x / scale <= ctx.hi)).float()
        return g * mask, None, None, None


class QuantLinear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        w_max = self.weight.data.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        self.register_parameter('w_scale', nn.Parameter(w_max / Q_HI))
    def forward(self, x):
        act_s = F.softplus(self.act_scale) + 1e-6
        x_q = FakeQuantSTE.apply(x, act_s, Q_LO, Q_HI)
        w_s = self.w_scale.clamp_min(1e-8)
        w_q = FakeQuantSTE.apply(self.weight, w_s, Q_LO, Q_HI)
        return F.linear(x_q, w_q, self.bias)


class QuantConv2d(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        w_max = self.weight.data.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        self.register_parameter('w_scale', nn.Parameter(w_max / Q_HI))
    def forward(self, x):
        act_s = F.softplus(self.act_scale) + 1e-6
        x_q = FakeQuantSTE.apply(x, act_s, Q_LO, Q_HI)
        w_s = self.w_scale.clamp_min(1e-8)
        w_q = FakeQuantSTE.apply(self.weight, w_s, Q_LO, Q_HI)
        return F.conv2d(x_q, w_q, self.bias, stride=self.stride, padding=self.padding,
                         dilation=self.dilation, groups=self.groups)


def replace_visual_with_quant(visual):
    for name, m in list(visual.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            pname, _, attr = name.rpartition('.')
            parent = visual.get_submodule(pname) if pname else visual
            new = (QuantLinear(m) if isinstance(m, nn.Linear) else QuantConv2d(m)).to(DEV)
            setattr(parent, attr, new)
    return visual


def calibrate_scales(visual, loader, n=4):
    hooks = []; stats = {}
    def hk(name):
        def f(mod, inp, _):
            stats[name] = max(stats.get(name, 0), inp[0].detach().abs().amax().item())
        return f
    for n_, m in visual.named_modules():
        if isinstance(m, (QuantLinear, QuantConv2d)):
            hooks.append(m.register_forward_hook(hk(n_)))
    visual.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n: break
            visual(x.to(DEV))
    for h in hooks: h.remove()
    for n_, m in visual.named_modules():
        if isinstance(m, (QuantLinear, QuantConv2d)):
            scale = max(stats.get(n_, 1.0) / Q_HI, 1e-4)
            m.act_scale.data.fill_(float(np.log(np.exp(scale) - 1 + 1e-8)))


# ============ Regularization applied to FP32 visual copy ============

def apply_gauss_visual(visual, sigma_rel, seed):
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    with torch.no_grad():
        for m in visual.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                std = m.weight.data.std().item()
                noise = torch.randn(m.weight.shape, generator=g, device=DEV, dtype=m.weight.dtype) * sigma_rel * std
                m.weight.data.add_(noise)


class InferenceDropout(nn.Module):
    def __init__(self, p): super().__init__(); self.p = p
    def forward(self, x):
        if self.p <= 0: return x
        mask = (torch.rand_like(x) > self.p).float() / (1 - self.p)
        return x * mask


def apply_dropout_visual(visual, p):
    """Wrap visual forward to apply InferenceDropout before returning features."""
    drop = InferenceDropout(p).to(DEV)
    orig_forward = visual.forward
    def wrap(x, *a, **kw):
        f = orig_forward(x, *a, **kw)
        return drop(f)
    visual.forward = wrap


def apply_dropblock_visual(visual, p):
    """Apply token-dropout inside each CLIP transformer resblock output."""
    drop = InferenceDropout(p).to(DEV)
    # open_clip ViT: visual.transformer.resblocks
    if hasattr(visual, 'transformer') and hasattr(visual.transformer, 'resblocks'):
        for blk in visual.transformer.resblocks:
            orig = blk.forward
            def make_wrap(f):
                def wrap(x, *a, **kw): return drop(f(x, *a, **kw))
                return wrap
            blk.forward = make_wrap(orig)


# ============ Datasets & eval ============

class COCOCaptionsDataset(Dataset):
    def __init__(self, anno_path, img_dir, transform, n_max=20000):
        with open(anno_path) as f: j = json.load(f)
        self.img_dir = img_dir; self.tfm = transform
        id2fn = {img['id']: img['file_name'] for img in j['images']}
        self.items = []
        rng = random.Random(42)
        anns = j['annotations']; rng.shuffle(anns)
        for a in anns[:n_max]:
            fn = id2fn.get(a['image_id'])
            if fn: self.items.append((fn, a['caption']))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        fn, cap = self.items[i]
        img = Image.open(os.path.join(self.img_dir, fn)).convert('RGB')
        return self.tfm(img), cap


def eval_clip_zs(visual, text_emb, loader):
    visual.eval()
    L, T, Fbuf = [], [], []
    with torch.no_grad():
        for x, y in loader:
            f = visual(x.to(DEV))
            f_n = F.normalize(f, dim=-1)
            logits = 100 * f_n @ text_emb.T
            L.append(logits.cpu().numpy()); T.append(y.numpy()); Fbuf.append(f.cpu().numpy())
    return np.concatenate(L).argmax(1), np.concatenate(L), np.concatenate(Fbuf), np.concatenate(T)


def build_eval_ds(name, preproc):
    from torchvision.datasets import CIFAR10, CIFAR100, EuroSAT, GTSRB
    import numpy as np
    CACHE = '/path/to/datasets_cache'
    if name == 'cifar10':
        ds = CIFAR10(CACHE, train=False, download=True, transform=preproc)
    elif name == 'cifar100':
        ds = CIFAR100(CACHE, train=False, download=True, transform=preproc)
    elif name == 'eurosat':
        full = EuroSAT(CACHE, download=True, transform=preproc)
        rng = np.random.default_rng(0); idx = np.arange(len(full)); rng.shuffle(idx)
        cut = int(0.7 * len(full))
        ds = torch.utils.data.Subset(full, idx[cut:].tolist())
        ds.classes = full.classes
    elif name == 'gtsrb':
        ds = GTSRB(CACHE, split='test', download=True, transform=preproc)
        ds.classes = [f'traffic sign class {i}' for i in range(43)]
    else:
        raise ValueError(name)
    return ds


# ============ Main ============

def main():
    safe_model = MODEL.replace('/', '-').replace('-','_')
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

    print(f'CLIP ablation {MODEL}/{PRETRAINED}  dataset={DATASET}  mode={MODE}  seed={SEED}  W{BITS}A{BITS}', flush=True)

    model, _, preproc = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.to(DEV).eval()
    tokenizer = open_clip.get_tokenizer(MODEL)

    ds = build_eval_ds(DATASET, preproc)
    classes = ds.classes
    templates = ['a photo of a {}', 'a picture of a {}', 'an image of a {}']
    prompts = [t.format(c.replace('_', ' ')) for c in classes for t in templates]
    with torch.no_grad():
        tok = tokenizer(prompts).to(DEV)
        emb = model.encode_text(tok).float()
        emb = emb.view(len(classes), len(templates), -1).mean(1)
        text_emb = F.normalize(emb, dim=-1)

    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4)

    print('FP32 eval...')
    b_preds, L_b, F_b, targets = eval_clip_zs(model.visual, text_emb, loader)
    fp_acc = (b_preds == targets).mean()
    print(f'  FP32 acc = {fp_acc:.4f}', flush=True)

    # Clone visual for mode application
    visual_q = copy.deepcopy(model.visual).to(DEV)

    if MODE in ('qat', 'ptq'):
        visual_q = replace_visual_with_quant(visual_q)
        coco_calib_ds = COCOCaptionsDataset(ANNO, IMG_DIR, preproc, n_max=2000)
        calib_loader = DataLoader(coco_calib_ds, batch_size=BATCH, shuffle=False, num_workers=4,
            collate_fn=lambda b: (torch.stack([x[0] for x in b]), torch.zeros(len(b), dtype=torch.long)))
        calibrate_scales(visual_q, calib_loader, n=4)

        if MODE == 'qat':
            print(f'QAT COCO InfoNCE {N_ITERS} iters LR={LR}...', flush=True)
            coco_train = COCOCaptionsDataset(ANNO, IMG_DIR, preproc, n_max=N_ITERS * BATCH + 500)
            train_loader = DataLoader(coco_train, batch_size=BATCH, shuffle=True, num_workers=4,
                generator=torch.Generator().manual_seed(SEED),
                collate_fn=lambda b: (torch.stack([x[0] for x in b]), [x[1] for x in b]))
            opt = torch.optim.AdamW(visual_q.parameters(), lr=LR, weight_decay=1e-4)
            it = iter(train_loader)
            for step in range(N_ITERS):
                try: x, caps = next(it)
                except StopIteration:
                    it = iter(train_loader); x, caps = next(it)
                x = x.to(DEV)
                with torch.no_grad():
                    tok = tokenizer(caps).to(DEV)
                    te = F.normalize(model.encode_text(tok).float(), dim=-1)
                img_f = visual_q(x)
                img_n = F.normalize(img_f, dim=-1)
                logits = 100 * img_n @ te.T
                labels = torch.arange(x.shape[0], device=DEV)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 20 == 0 or step == N_ITERS - 1:
                    print(f'  step {step+1}/{N_ITERS}  loss={loss.item():.4f}', flush=True)

    elif MODE == 'gauss':
        sigma = 0.02 if STRENGTH < 0 else STRENGTH
        print(f'Gaussian weight noise σ_rel={sigma}', flush=True)
        apply_gauss_visual(visual_q, sigma, SEED)

    elif MODE == 'dropout':
        p = 0.05 if STRENGTH < 0 else STRENGTH
        print(f'Inference dropout on visual output p={p}', flush=True)
        apply_dropout_visual(visual_q, p)

    elif MODE == 'dropblock':
        p = 0.03 if STRENGTH < 0 else STRENGTH
        print(f'Token dropout in resblocks p={p}', flush=True)
        apply_dropblock_visual(visual_q, p)

    else:
        raise ValueError(MODE)

    print(f'{MODE} eval...')
    q_preds, L_q, F_q, _ = eval_clip_zs(visual_q, text_emb, loader)
    q_acc = (q_preds == targets).mean()
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    print(f'  {MODE} acc = {q_acc:.4f}  Δ={100*(q_acc-fp_acc):+.2f}pp  flips={flip.sum()} IC={IC.sum()} CI={CI.sum()}', flush=True)

    out = os.path.join(DATA, f'clip_{safe_model}_{PRETRAINED}_{DATASET}_s{SEED}_{MODE}{OUT_SUFFIX}_w{BITS}a{BITS}.npz')
    np.savez_compressed(out, targets=targets.astype(np.int64),
        b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
        L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
        F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32),
        text_emb=text_emb.cpu().numpy(), fp_acc=float(fp_acc), q_acc=float(q_acc),
        mode=MODE, seed=SEED, strength=float(STRENGTH))
    print(f'  wrote {out}')


if __name__ == '__main__':
    main()
