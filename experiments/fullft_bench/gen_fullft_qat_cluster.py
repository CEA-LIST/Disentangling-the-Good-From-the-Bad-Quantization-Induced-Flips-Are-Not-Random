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

"""Proper FP fine-tune + QAT pipeline (apples-to-apples with CLIP CC3M-QAT story).

Stage 1: Replace ImageNet head with target-size head. Fine-tune FULL backbone
         + head on target dataset at FP32 for FP_EPOCHS. This is the TRUE FP
         baseline — no longer frozen-backbone linear-probe.

Stage 2: From the FP checkpoint, replace convs/linears with QAT fake-quant,
         static-calibrate activations, then fine-tune for Q_ITERS with fake-quant
         active. This is proper QAT from a real FP baseline.

Expect |Δ|<1pp at W8A8 if everything is configured right.

DATASET ∈ {pets, flowers, imagenette, eurosat, svhn, gtsrb, fashionmnist, cifar10}
BACKBONE ∈ {r18, r50, vit, vit_b32, vit_l16}
"""
import os
import os, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.datasets import CIFAR10, CIFAR100, OxfordIIITPet, Flowers102, EuroSAT, SVHN, GTSRB, FashionMNIST, ImageFolder

DATA = os.environ.get('OUT_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cells')
CKPT_DIR = os.environ.get('CKPT_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ckpts')
os.makedirs(DATA, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
JOBID = os.environ.get('SLURM_JOB_ID', str(os.getpid()))
BITS = int(os.environ.get('BITS', '8'))
Q_LO = -(2 ** (BITS - 1)); Q_HI = (2 ** (BITS - 1)) - 1
DATASET = os.environ.get('DATASET', 'pets').lower()
BACKBONE = os.environ.get('BACKBONE', 'r18').lower()
FP_EPOCHS = int(os.environ.get('FP_EPOCHS', '5'))
FP_LR = float(os.environ.get('FP_LR', '1e-4'))
Q_ITERS = int(os.environ.get('Q_ITERS', '200'))
Q_LR = float(os.environ.get('Q_LR', '1e-5'))
BATCH = int(os.environ.get('BATCH', '64'))
CACHE = os.environ.get('DISFLIPS_CACHE', './datasets_cache')


# ============ BN fold + Quant modules (same as gen_lp_qat_static) ============

def fold_bn_into_conv(model):
    fused = 0
    for name, m in list(model.named_modules()):
        if not isinstance(m, nn.Conv2d): continue
        pname, _, _ = name.rpartition('.')
        parent = model.get_submodule(pname) if pname else model
        siblings = list(parent.named_children())
        try: idx = [i for i, (n, c) in enumerate(siblings) if c is m][0]
        except IndexError: continue
        if idx + 1 < len(siblings):
            nxt_name, nxt = siblings[idx + 1]
            if isinstance(nxt, nn.BatchNorm2d):
                W = m.weight.data
                bias = m.bias.data if m.bias is not None else torch.zeros(W.shape[0], device=W.device)
                gamma = nxt.weight.data; beta = nxt.bias.data
                mu = nxt.running_mean; var = nxt.running_var; eps = nxt.eps
                std = (var + eps).sqrt()
                W_new = W * (gamma / std).reshape(-1, 1, 1, 1)
                b_new = (bias - mu) * gamma / std + beta
                m.weight.data = W_new
                if m.bias is None: m.bias = nn.Parameter(b_new)
                else: m.bias.data = b_new
                setattr(parent, nxt_name, nn.Identity())
                fused += 1
    print(f'  folded {fused} BN into conv', flush=True)
    return model


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, lo, hi):
        q = (x / scale).round().clamp(lo, hi) * scale
        ctx.save_for_backward(x, scale); ctx.lo = lo; ctx.hi = hi
        return q
    @staticmethod
    def backward(ctx, g):
        x, scale = ctx.saved_tensors
        m = ((x / scale >= ctx.lo) & (x / scale <= ctx.hi)).float()
        return g * m, None, None, None


class QLin(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.data.clone())
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        w_max = self.weight.data.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        self.w_scale = nn.Parameter(w_max / Q_HI)
        self.register_buffer('act_scale', torch.tensor(1.0))
    def forward(self, x):
        x_q = FakeQuantSTE.apply(x, self.act_scale.clamp_min(1e-8), Q_LO, Q_HI)
        w_q = FakeQuantSTE.apply(self.weight, self.w_scale.clamp_min(1e-8), Q_LO, Q_HI)
        return F.linear(x_q, w_q, self.bias)


class QConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None
        w_max = self.weight.data.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
        self.w_scale = nn.Parameter(w_max / Q_HI)
        self.register_buffer('act_scale', torch.tensor(1.0))
    def forward(self, x):
        x_q = FakeQuantSTE.apply(x, self.act_scale.clamp_min(1e-8), Q_LO, Q_HI)
        w_q = FakeQuantSTE.apply(self.weight, self.w_scale.clamp_min(1e-8), Q_LO, Q_HI)
        return F.conv2d(x_q, w_q, self.bias, stride=self.stride, padding=self.padding,
                         dilation=self.dilation, groups=self.groups)


def replace_qat(model):
    for name, m in list(model.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            pn, _, at = name.rpartition('.')
            par = model.get_submodule(pn) if pn else model
            setattr(par, at, (QLin(m) if isinstance(m, nn.Linear) else QConv(m)).to(DEVICE))
    return model


def calibrate_static(model, loader, n_batches=8, is_transformer=False, pct=99.99):
    samples = {}; maxes = {}
    hooks = []
    def hk(name):
        def f(mod, inp, _):
            a = inp[0].detach().abs()
            if is_transformer:
                maxes[name] = max(maxes.get(name, 0.0), a.amax().item())
            else:
                flat = a.flatten()
                if flat.numel() > 200000:
                    flat = flat[torch.randint(0, flat.numel(), (200000,), device=flat.device)]
                samples.setdefault(name, []).append(flat.cpu())
        return f
    for n_, m in model.named_modules():
        if isinstance(m, (QLin, QConv)):
            hooks.append(m.register_forward_hook(hk(n_)))
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n_batches: break
            model(x.to(DEVICE))
    for h in hooks: h.remove()
    n_set = 0
    for n_, m in model.named_modules():
        if isinstance(m, (QLin, QConv)):
            if is_transformer:
                s = max(maxes.get(n_, 1.0) / Q_HI, 1e-6)
            else:
                lst = samples.get(n_, None)
                if lst is None: continue
                a = torch.cat(lst)
                s = max(torch.quantile(a, pct/100.0).item() / Q_HI, 1e-6)
            m.act_scale.fill_(float(s))
            n_set += 1
    print(f'  static-calibrated {n_set} layers', flush=True)


# ============ Backbone with replaceable head ============

def build_backbone(name, n_classes):
    if name == 'r50':
        m = models.resnet50(weights='IMAGENET1K_V2')
        feat_dim = m.fc.in_features
        m.fc = nn.Linear(feat_dim, n_classes)
        return m, feat_dim, 'fc', False
    if name == 'r18':
        m = models.resnet18(weights='IMAGENET1K_V1')
        feat_dim = m.fc.in_features
        m.fc = nn.Linear(feat_dim, n_classes)
        return m, feat_dim, 'fc', False
    if name == 'vit':
        m = models.vit_b_16(weights='IMAGENET1K_V1')
        feat_dim = m.heads.head.in_features
        m.heads.head = nn.Linear(feat_dim, n_classes)
        return m, feat_dim, 'heads.head', True
    if name == 'vit_b32':
        m = models.vit_b_32(weights='IMAGENET1K_V1')
        feat_dim = m.heads.head.in_features
        m.heads.head = nn.Linear(feat_dim, n_classes)
        return m, feat_dim, 'heads.head', True
    if name == 'vit_l16':
        m = models.vit_l_16(weights='IMAGENET1K_V1')
        feat_dim = m.heads.head.in_features
        m.heads.head = nn.Linear(feat_dim, n_classes)
        return m, feat_dim, 'heads.head', True
    raise ValueError(name)


def build_dataset(name, transform, train):
    if name == 'cifar10':  return CIFAR10(CACHE, train=train, download=True, transform=transform)
    if name == 'cifar100': return CIFAR100(CACHE, train=train, download=True, transform=transform)
    if name == 'pets':     return OxfordIIITPet(CACHE, split='trainval' if train else 'test', download=True, transform=transform)
    if name == 'flowers':  return Flowers102(CACHE, split='train' if train else 'test', download=True, transform=transform)
    if name == 'eurosat':
        full = EuroSAT(CACHE, download=True, transform=transform)
        rng = np.random.default_rng(0); idx = np.arange(len(full)); rng.shuffle(idx)
        cut = int(0.7 * len(full))
        return torch.utils.data.Subset(full, idx[:cut].tolist() if train else idx[cut:].tolist())
    if name == 'svhn':     return SVHN(CACHE, split='train' if train else 'test', download=True, transform=transform)
    if name == 'gtsrb':    return GTSRB(CACHE, split='train' if train else 'test', download=True, transform=transform)
    if name == 'fashionmnist':
        import torchvision.transforms as T
        tfm_rgb = T.Compose([T.Lambda(lambda im: im.convert('RGB'))] + list(transform.transforms))
        return FashionMNIST(CACHE, train=train, download=True, transform=tfm_rgb)
    if name == 'imagenette':
        return ImageFolder(f'{CACHE}/imagenette2-320/{"train" if train else "val"}', transform=transform)
    if name == 'stl10':
        from torchvision.datasets import STL10
        return STL10(CACHE, split='train' if train else 'test', download=True, transform=transform)
    if name == 'dtd':
        from torchvision.datasets import DTD
        return DTD(CACHE, split='train' if train else 'test', partition=1, download=True, transform=transform)
    if name in ('imagewoof', 'pcam'):
        return HFImageDataset(name, transform, train)
    if name == 'resisc45':
        from datasets import load_dataset
        split = 'train' if train else 'test'
        d = load_dataset('timm/resisc45', split=split, cache_dir=f'{CACHE}/hf_cache')
        class _Wrap(torch.utils.data.Dataset):
            def __init__(self, ds, t): self.ds=ds; self.t=t
            def __len__(self): return len(self.ds)
            def __getitem__(self, i):
                ex = self.ds[i]; img = ex.get('image') or ex.get('img')
                if img.mode != 'RGB': img = img.convert('RGB')
                return self.t(img), int(ex['label'])
        return _Wrap(d, transform)
    if name == 'fgvc_aircraft':
        from torchvision.datasets import FGVCAircraft
        split = 'trainval' if train else 'test'
        return FGVCAircraft(CACHE, split=split, annotation_level='variant',
                              download=False, transform=transform)
    if name == 'stanford_cars':
        from datasets import load_dataset
        split = 'train' if train else 'test'
        d = load_dataset('tanganke/stanford_cars', split=split,
                          cache_dir=f'{CACHE}/hf_cache')
        class _W(torch.utils.data.Dataset):
            def __init__(self, ds, t): self.ds=ds; self.t=t
            def __len__(self): return len(self.ds)
            def __getitem__(self, i):
                ex = self.ds[i]; img = ex.get('image') or ex.get('img')
                if img.mode != 'RGB': img = img.convert('RGB')
                return self.t(img), int(ex['label'])
        return _W(d, transform)
    if name == 'cub200':
        from datasets import load_dataset
        repo = 'Multimodal-Fatima/CUB_train' if train else 'Multimodal-Fatima/CUB_test'
        d = load_dataset(repo, split='train' if train else 'test',
                          cache_dir=f'{CACHE}/hf_cache')
        class _W(torch.utils.data.Dataset):
            def __init__(self, ds, t): self.ds=ds; self.t=t
            def __len__(self): return len(self.ds)
            def __getitem__(self, i):
                ex = self.ds[i]; img = ex.get('image') or ex.get('img')
                if img.mode != 'RGB': img = img.convert('RGB')
                return self.t(img), int(ex['label'])
        return _W(d, transform)
    raise ValueError(name)


class HFImageDataset(torch.utils.data.Dataset):
    """Wrap a HuggingFace dataset with image+label fields."""
    def __init__(self, name, transform, train):
        from datasets import load_dataset
        if name == 'imagewoof':
            split = 'train' if train else 'validation'
            self.ds = load_dataset('frgfm/imagewoof', '320px', split=split,
                                     cache_dir=f'{CACHE}/hf_cache')
        elif name == 'pcam':
            split = 'train' if train else 'test'
            d = load_dataset('1aurent/PatchCamelyon', split=split,
                              cache_dir=f'{CACHE}/hf_cache')
            # subsample to keep per-cell cost bounded; PCAM has 262k train / 32k test
            n_keep = 12000 if train else 6000
            if len(d) > n_keep:
                rng = np.random.default_rng(0)
                idx = rng.choice(len(d), n_keep, replace=False).tolist()
                d = d.select(idx)
            self.ds = d
        else:
            raise ValueError(name)
        self.transform = transform
    def __len__(self): return len(self.ds)
    def __getitem__(self, i):
        ex = self.ds[i]
        img = ex.get('image') or ex.get('img')
        if img.mode != 'RGB': img = img.convert('RGB')
        return self.transform(img), int(ex['label'])


def num_classes(name):
    return {'cifar10': 10, 'cifar100': 100, 'pets': 37, 'flowers': 102, 'eurosat': 10,
            'svhn': 10, 'gtsrb': 43, 'fashionmnist': 10, 'imagenette': 10,
            'stl10': 10, 'imagewoof': 10, 'pcam': 2, 'dtd': 47,
            'resisc45': 45, 'fgvc_aircraft': 100,
            'stanford_cars': 196, 'cub200': 200}[name]


def grab_feat_hook(model, head_name):
    """Hook on the classifier to capture its INPUT (pre-classifier features)."""
    feat_buf = {}
    def hk(mod, inp, out):
        feat_buf['x'] = inp[0].detach()
    head = model.get_submodule(head_name)
    handle = head.register_forward_hook(hk)
    return feat_buf, handle


def run_eval(model, loader, head_name):
    model.eval()
    feat_buf, handle = grab_feat_hook(model, head_name)
    feats, logits, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(DEVICE))
            feats.append(feat_buf['x'].cpu().numpy())
            logits.append(out.cpu().float().numpy())
            targets.append(np.asarray(y) if isinstance(y, (list, np.ndarray)) else y.numpy())
    handle.remove()
    F_arr = np.concatenate(feats); L = np.concatenate(logits); T = np.concatenate(targets)
    return L.argmax(1), L, F_arr, T


def deployed_head(module):
    """Return (W, b) of a classifier head as deployed: fake-quant weights for
    QLin, raw weights for nn.Linear."""
    if isinstance(module, QLin):
        s = module.w_scale.data.clamp_min(1e-8)
        W = ((module.weight.data / s).round().clamp(Q_LO, Q_HI) * s)
    else:
        W = module.weight.data
    b = module.bias.data if module.bias is not None else torch.zeros(W.shape[0], device=W.device)
    return W.cpu().numpy().astype(np.float32), b.cpu().numpy().astype(np.float32)


def main():
    safe = f'{BACKBONE}_{DATASET}'
    n_cls = num_classes(DATASET)
    out_qat = os.path.join(DATA, f'{safe}_fullft_qat_w{BITS}a{BITS}.npz')
    out_ptq = os.path.join(DATA, f'{safe}_fullft_ptq_w{BITS}a{BITS}.npz')
    if os.path.exists(out_qat) and os.path.exists(out_ptq):
        print(f'[skip] {safe} W{BITS}A{BITS}: both cells exist', flush=True)
        return
    print(f'FullFT-QAT  Backbone={BACKBONE}  Dataset={DATASET}  W{BITS}A{BITS}  '
          f'FP_EPOCHS={FP_EPOCHS} FP_LR={FP_LR}  Q_ITERS={Q_ITERS} Q_LR={Q_LR}  BATCH={BATCH}', flush=True)

    model, feat_dim, head_name, is_transformer = build_backbone(BACKBONE, n_cls)
    model = model.to(DEVICE)

    img_size = 224
    train_tfm = transforms.Compose([
        transforms.Resize(img_size + 32), transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize(img_size + 32), transforms.CenterCrop(img_size),
        transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds_tr = build_dataset(DATASET, train_tfm, train=True)
    ds_te = build_dataset(DATASET, val_tfm, train=False)
    loader_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
    loader_te = DataLoader(ds_te, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    print(f'  N_train={len(ds_tr)}  N_test={len(ds_te)}  n_classes={n_cls}  feat_dim={feat_dim}', flush=True)

    # ---- Stage 1: FP fine-tune full model (cached across bit-widths,
    #      per-epoch resume checkpoint for preemption tolerance) ----
    fp_ckpt = os.path.join(CKPT_DIR, f'{safe}_fp.pt')
    fp_resume = os.path.join(CKPT_DIR, f'{safe}_fp_resume.pt')
    if os.path.exists(fp_ckpt):
        print(f'FP checkpoint found, loading {fp_ckpt}', flush=True)
        model.load_state_dict(torch.load(fp_ckpt, map_location=DEVICE))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=FP_LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FP_EPOCHS)
        start_ep = 0
        if os.path.exists(fp_resume):
            st = torch.load(fp_resume, map_location=DEVICE)
            model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
            sched.load_state_dict(st['sched']); start_ep = st['ep']
            print(f'FP resume checkpoint found, continuing from epoch {start_ep}', flush=True)
        print(f'FP fine-tune epochs {start_ep}->{FP_EPOCHS} (LR={FP_LR})...', flush=True)
        for ep in range(start_ep, FP_EPOCHS):
            model.train()
            loss_sum = 0; n_seen = 0
            for x, y in loader_tr:
                x = x.to(DEVICE); y = y.to(DEVICE).long()
                out = model(x); loss = F.cross_entropy(out, y)
                opt.zero_grad(); loss.backward(); opt.step()
                loss_sum += loss.item() * x.size(0); n_seen += x.size(0)
            sched.step()
            model.eval()
            correct = 0; n = 0
            with torch.no_grad():
                for x, y in loader_te:
                    p = model(x.to(DEVICE)).argmax(1).cpu()
                    correct += (p == y).sum().item(); n += len(y)
            acc = correct / n
            print(f'  epoch {ep+1}/{FP_EPOCHS}: train_loss={loss_sum/n_seen:.4f}  val_acc={acc:.4f}', flush=True)
            tmp = f'{fp_resume}.tmp.{JOBID}'
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                        'sched': sched.state_dict(), 'ep': ep + 1}, tmp)
            os.replace(tmp, fp_resume)
        tmp = f'{fp_ckpt}.tmp.{JOBID}'
        torch.save(model.state_dict(), tmp); os.replace(tmp, fp_ckpt)
        if os.path.exists(fp_resume):
            os.remove(fp_resume)
        print(f'  saved FP checkpoint {fp_ckpt}', flush=True)

    # ---- Final FP eval (cached so every cell of this (backbone,dataset)
    #      embeds byte-identical baseline arrays) ----
    fp_eval = os.path.join(CKPT_DIR, f'{safe}_fp_eval.npz')
    if os.path.exists(fp_eval):
        z = np.load(fp_eval)
        b_preds, L_b, F_b, targets = z['b_preds'], z['L_b'], z['F_b'], z['targets']
        fp_acc = (b_preds == targets).mean()
        print(f'  FP eval loaded from cache, acc = {fp_acc:.4f}', flush=True)
    else:
        print('Final FP eval...', flush=True)
        b_preds, L_b, F_b, targets = run_eval(model, loader_te, head_name)
        fp_acc = (b_preds == targets).mean()
        _tmp = f'{fp_eval}.tmp.{JOBID}.npz'
        np.savez_compressed(_tmp, b_preds=b_preds.astype(np.int64),
                             L_b=L_b.astype(np.float32), F_b=F_b.astype(np.float32),
                             targets=targets.astype(np.int64))
        os.replace(_tmp, fp_eval)
        print(f'  FP acc = {fp_acc:.4f}', flush=True)

    # ---- Stage 2: QAT from FP checkpoint ----
    print(f'Building W{BITS}A{BITS} QAT backbone from FP checkpoint...', flush=True)
    model_q = copy.deepcopy(model)
    if BACKBONE in ('r50', 'r18'):
        model_q = fold_bn_into_conv(model_q)
    model_q = replace_qat(model_q)
    calibrate_static(model_q, loader_tr, n_batches=8, is_transformer=is_transformer)

    print('Pre-QAT eval (= the PTQ cell)...', flush=True)
    p_pre, L_pre, F_pre, _ = run_eval(model_q, loader_te, head_name)
    ptq_acc = (p_pre == targets).mean()
    fl_p = p_pre != b_preds
    print(f'  pre-QAT acc = {ptq_acc:.4f}  Δ={100*(ptq_acc-fp_acc):+.2f}pp  '
          f'flips={fl_p.sum()} IC={(fl_p & (p_pre == targets)).sum()} CI={(fl_p & (b_preds == targets)).sum()}', flush=True)
    head_w_b, head_b_b = deployed_head(model.get_submodule(head_name))
    head_w_p, head_b_p = deployed_head(model_q.get_submodule(head_name))
    _tmp = f'{out_ptq}.tmp.{JOBID}.npz'
    np.savez_compressed(_tmp, targets=targets.astype(np.int64),
                         b_preds=b_preds.astype(np.int64), q_preds=p_pre.astype(np.int64),
                         L_b=L_b.astype(np.float32), L_q=L_pre.astype(np.float32),
                         F_b=F_b.astype(np.float32), F_q=F_pre.astype(np.float32),
                         head_w_b=head_w_b, head_b_b=head_b_b,
                         head_w_q=head_w_p, head_b_q=head_b_p,
                         head_act_scale=float(model_q.get_submodule(head_name).act_scale),
                         fp_acc=float(fp_acc), q_acc=float(ptq_acc))
    os.replace(_tmp, out_ptq)
    print(f'  wrote {out_ptq}', flush=True)

    print(f'QAT fine-tune {Q_ITERS} iters (LR={Q_LR})...', flush=True)
    opt_q = torch.optim.AdamW(model_q.parameters(), lr=Q_LR, weight_decay=1e-4)
    model_q.train()
    it = iter(loader_tr)
    for step in range(Q_ITERS):
        try: x, y = next(it)
        except StopIteration:
            it = iter(loader_tr); x, y = next(it)
        x = x.to(DEVICE); y = y.to(DEVICE).long()
        out = model_q(x); loss = F.cross_entropy(out, y)
        opt_q.zero_grad(); loss.backward(); opt_q.step()
        if step % 25 == 0 or step == Q_ITERS - 1:
            print(f'  step {step+1}/{Q_ITERS}  loss={loss.item():.4f}', flush=True)

    print('Final QAT eval...', flush=True)
    q_preds, L_q, F_q, _ = run_eval(model_q, loader_te, head_name)
    q_acc = (q_preds == targets).mean()
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    print(f'  QAT acc = {q_acc:.4f}  Δ={100*(q_acc-fp_acc):+.2f}pp  flips={flip.sum()} IC={IC.sum()} CI={CI.sum()}', flush=True)

    head_w_qat, head_b_qat = deployed_head(model_q.get_submodule(head_name))
    _tmp = f'{out_qat}.tmp.{JOBID}.npz'
    np.savez_compressed(_tmp, targets=targets.astype(np.int64),
                         b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
                         L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                         F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32),
                         head_w_b=head_w_b, head_b_b=head_b_b,
                         head_w_q=head_w_qat, head_b_q=head_b_qat,
                         head_act_scale=float(model_q.get_submodule(head_name).act_scale),
                         fp_acc=float(fp_acc), q_acc=float(q_acc))
    os.replace(_tmp, out_qat)
    print(f'  wrote {out_qat}', flush=True)


if __name__ == '__main__':
    torch.manual_seed(0); np.random.seed(0)
    main()
