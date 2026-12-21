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

"""5-VLM generalist: CLIP-B/32, B/16, L/14 (OpenAI), SigLIP-B/16, DFN-CLIP-B/16.

CC3M InfoNCE light QAT, dataset-agnostic.

Env:
  MODEL          - open_clip name (default ViT-B-16)
  PRETRAINED     - openai / dfn2b / webli / ...
  DATASET        - one of: cifar10, cifar100, pets, flowers, eurosat, svhn, gtsrb,
                   fashionmnist, imagenette, imagenet1k_val40k
                   (imagenet100 is sliced post-hoc from imagenet1k_val40k)
  N_ITERS, LR, BATCH

Saves: clip_<safe_model>_<pretrained>_<dataset>_qat_cc3m_contrast_preproj_w<B>a<B>.npz
"""
import os, io, copy, random, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
import open_clip
from torchvision.datasets import (CIFAR10, CIFAR100, OxfordIIITPet, Flowers102,
                                    EuroSAT, ImageFolder, SVHN, GTSRB, FashionMNIST)
from torch.utils.data import Dataset, DataLoader, IterableDataset
from datasets import load_dataset

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
DEV = torch.device('cuda')
BITS = int(os.environ.get('BITS', '8'))
W_BITS = int(os.environ.get('W_BITS', BITS))
A_BITS = int(os.environ.get('A_BITS', BITS))
Q_LO = -(2 ** (BITS - 1)); Q_HI = (2 ** (BITS - 1)) - 1   # legacy symmetric (kept for output filename suffix)
QW_LO, QW_HI = -(2 ** (W_BITS - 1)), (2 ** (W_BITS - 1)) - 1
QA_LO, QA_HI = -(2 ** (A_BITS - 1)), (2 ** (A_BITS - 1)) - 1
MODEL = os.environ.get('MODEL', 'ViT-B-16')
PRETRAINED = os.environ.get('PRETRAINED', 'openai')
N_ITERS = int(os.environ.get('N_ITERS', '50'))
LR = float(os.environ.get('LR', '1e-6'))
BATCH = int(os.environ.get('BATCH', '32'))
DATASET = os.environ.get('DATASET', 'cifar10').lower()
CACHE_ROOT = '/path/to/datasets_cache'

IS_SIGLIP = 'SigLIP' in MODEL


# ----- Quant ------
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
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        w_max = self.weight.data.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        self.w_scale = nn.Parameter(w_max / QW_HI)
    def forward(self, x):
        a = F.softplus(self.act_scale) + 1e-6
        return F.linear(FakeQuantSTE.apply(x, a, QA_LO, QA_HI),
                         FakeQuantSTE.apply(self.weight, self.w_scale.clamp_min(1e-8), QW_LO, QW_HI), self.bias)


class QConv(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None
        self.act_scale = nn.Parameter(torch.tensor(1.0))
        w_max = self.weight.data.abs().amax(dim=(1,2,3), keepdim=True).clamp_min(1e-8)
        self.w_scale = nn.Parameter(w_max / QW_HI)
    def forward(self, x):
        a = F.softplus(self.act_scale) + 1e-6
        return F.conv2d(FakeQuantSTE.apply(x, a, QA_LO, QA_HI),
                         FakeQuantSTE.apply(self.weight, self.w_scale.clamp_min(1e-8), QW_LO, QW_HI),
                         self.bias, self.stride, self.padding, self.dilation, self.groups)


def replace_qat(visual):
    for name, m in list(visual.named_modules()):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            pn, _, at = name.rpartition('.')
            par = visual.get_submodule(pn) if pn else visual
            setattr(par, at, (QLin(m) if isinstance(m, nn.Linear) else QConv(m)).to(DEV))
    return visual


def calibrate(visual, loader, n=4):
    hooks, stats = [], {}
    def hk(name):
        def f(mod, inp, _):
            stats[name] = max(stats.get(name, 0), inp[0].detach().abs().amax().item())
        return f
    for n_, m in visual.named_modules():
        if isinstance(m, (QLin, QConv)):
            hooks.append(m.register_forward_hook(hk(n_)))
    visual.eval()
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= n: break
            x = b[0] if isinstance(b, (tuple, list)) else b['img']
            visual(x.to(DEV))
    for h in hooks: h.remove()
    for n_, m in visual.named_modules():
        if isinstance(m, (QLin, QConv)):
            sc = max(stats.get(n_, 1.0) / QA_HI, 1e-4)
            m.act_scale.data.fill_(float(np.log(np.exp(sc) - 1 + 1e-8)))


# ----- Data ------
class CC3MStream(IterableDataset):
    def __init__(self, tfm, n_max=10000):
        self.tfm = tfm; self.n_max = n_max
    def __iter__(self):
        ds = load_dataset('pixparse/cc3m-wds', split='train', streaming=True)
        count = 0
        for ex in ds:
            if count >= self.n_max: break
            try:
                img = ex['jpg'] if isinstance(ex['jpg'], Image.Image) else Image.open(io.BytesIO(ex['jpg'])).convert('RGB')
                img = img.convert('RGB') if img.mode != 'RGB' else img
                yield self.tfm(img), ex['txt']
                count += 1
            except Exception:
                continue


class _HFEvalDataset(Dataset):
    def __init__(self, repo, config, split, preproc, n_max=None):
        if config:
            d = load_dataset(repo, config, split=split, cache_dir=f'{CACHE_ROOT}/hf_cache')
        else:
            d = load_dataset(repo, split=split, cache_dir=f'{CACHE_ROOT}/hf_cache')
        if n_max and len(d) > n_max:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(d), n_max, replace=False).tolist()
            d = d.select(idx)
        self.d = d; self.preproc = preproc
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        ex = self.d[i]; img = ex.get('image') or ex.get('img')
        if img.mode != 'RGB': img = img.convert('RGB')
        return self.preproc(img), int(ex['label'])


class ImageNetVal(Dataset):
    """Full 50k HF Imagenet-1k_validation (or arbitrary index slice)."""
    def __init__(self, tfm, indices):
        self.ds = load_dataset('Tsomaros/Imagenet-1k_validation', split='validation',
                                 cache_dir=f'{CACHE_ROOT}/hf_cache')
        self.indices = indices; self.tfm = tfm
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        ex = self.ds[int(self.indices[i])]
        img = ex['image']
        if img.mode != 'RGB': img = img.convert('RGB')
        return self.tfm(img), int(ex['label'])


def build_eval_dataset(preproc):
    if DATASET == 'cifar10':
        ds = CIFAR10(CACHE_ROOT, train=False, download=True, transform=preproc)
        return ds, ds.classes, 'natural'
    if DATASET == 'cifar100':
        ds = CIFAR100(CACHE_ROOT, train=False, download=True, transform=preproc)
        return ds, ds.classes, 'natural'
    if DATASET == 'pets':
        ds = OxfordIIITPet(CACHE_ROOT, split='test', download=True, transform=preproc)
        return ds, ds.classes, 'pets'
    if DATASET == 'flowers':
        ds = Flowers102(CACHE_ROOT, split='test', download=True, transform=preproc)
        return ds, _FLOWERS_NAMES, 'flowers'
    if DATASET == 'eurosat':
        ds = EuroSAT(CACHE_ROOT, download=True, transform=preproc)
        return ds, ds.classes, 'eurosat'
    if DATASET == 'svhn':
        ds = SVHN(CACHE_ROOT, split='test', download=True, transform=preproc)
        return ds, ['0','1','2','3','4','5','6','7','8','9'], 'svhn'
    if DATASET == 'gtsrb':
        ds = GTSRB(CACHE_ROOT, split='test', download=True, transform=preproc)
        return ds, _GTSRB_NAMES, 'gtsrb'
    if DATASET == 'fashionmnist':
        import torchvision.transforms as T
        class _FM(FashionMNIST):
            def __getitem__(self, i):
                x, y = super().__getitem__(i); return x.convert('RGB') if hasattr(x, 'convert') else x, y
        ds = _FM(CACHE_ROOT, train=False, download=True,
                  transform=T.Compose([T.Lambda(lambda im: im.convert('RGB'))] + list(preproc.transforms)))
        names = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
        return ds, names, 'fashion'
    if DATASET == 'imagenette':
        ds = ImageFolder(f'{CACHE_ROOT}/imagenette2-320/val', transform=preproc)
        wnid2name = {
            'n01440764': 'tench', 'n02102040': 'English springer spaniel',
            'n02979186': 'cassette player', 'n03000684': 'chainsaw', 'n03028079': 'church',
            'n03394916': 'French horn', 'n03417042': 'garbage truck', 'n03425413': 'gas pump',
            'n03445777': 'golf ball', 'n03888257': 'parachute',
        }
        return ds, [wnid2name[c] for c in ds.classes], 'natural'
    if DATASET in ('imagenet1k_val50k', 'imagenet1k_val40k'):
        from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
        # Full 50k val (canonical); legacy alias imagenet1k_val40k now also reads full 50k
        ds = ImageNetVal(preproc, list(range(50000)))
        return ds, list(IMAGENET_CLASSNAMES), 'imagenet'
    raise ValueError(DATASET)


# ----- Forward paths -----
def encode_preproj_clip(visual, x):
    """Standard CLIP visual transformer with class token + ln_post + proj."""
    vt = visual
    x = vt.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([vt.class_embedding.to(x.dtype) +
                     torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
    x = x + vt.positional_embedding.to(x.dtype)
    x = vt.patch_dropout(x) if hasattr(vt, 'patch_dropout') else x
    x = vt.ln_pre(x); x = vt.transformer(x)
    cls = x[:, 0, :]; cls_pre = vt.ln_post(cls)
    img_emb = cls_pre @ vt.proj if vt.proj is not None else cls_pre
    return cls_pre, img_emb


def encode_siglip(visual, x):
    """SigLIP visual: use the model's own forward then return (None, projected).
    open_clip's SigLIP returns the projected embedding via .forward."""
    img_emb = visual(x)  # already projected (D = head dim)
    return img_emb, img_emb  # cls_pre dummy = same as projected


def encode_image(visual, x):
    if IS_SIGLIP: return encode_siglip(visual, x)
    if not hasattr(visual, 'conv1'):
        # Timm-wrapped visuals (EVA02, etc.) — use the model's own forward
        return encode_siglip(visual, x)
    return encode_preproj_clip(visual, x)


def eval_full(visual, text_emb, loader):
    visual.eval()
    Cpre, Fproj, L_all, T_all = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            cls_pre, img_emb = encode_image(visual, x.to(DEV))
            f_n = F.normalize(img_emb.float(), dim=-1)
            logits = 100 * f_n @ text_emb.T
            Cpre.append(cls_pre.float().cpu().numpy())
            Fproj.append(img_emb.float().cpu().numpy())
            L_all.append(logits.cpu().numpy())
            T_all.append(np.asarray(y) if isinstance(y, (list, np.ndarray)) else y.numpy())
    return (np.concatenate(Cpre), np.concatenate(Fproj),
             np.concatenate(L_all), np.concatenate(T_all))


# ----- Text prompts -----
PROMPTS = {
    'natural':  ['a photo of a {}', 'a picture of a {}', 'an image of a {}',
                 'a blurry photo of a {}', 'a low-res photo of a {}'],
    'pets':     ['a photo of a {}, a type of pet.'],
    'flowers':  ['a photo of a {}, a type of flower.'],
    'eurosat':  ['a centered satellite photo of {}.', 'a centered satellite photo of a {}.',
                 'a centered satellite photo of the {}.'],
    'svhn':     ['a photo of the number: "{}".'],
    'gtsrb':    ['a zoomed in photo of a "{}" traffic sign.', 'a centered photo of a "{}" traffic sign.'],
    'fashion':  ['a photo of a {}.', 'an image of a {}.'],
}


def build_text(model, tok, classnames, prompt_set='natural'):
    if prompt_set == 'imagenet':
        from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES
        templates = [t for t in OPENAI_IMAGENET_TEMPLATES]
        is_callable = True
    else:
        templates = PROMPTS.get(prompt_set, PROMPTS['natural'])
        is_callable = False
    zs = []
    with torch.no_grad():
        for cn in classnames:
            if is_callable:
                texts = [t(cn) for t in templates]
            else:
                texts = [t.format(cn.replace('_', ' ')) for t in templates]
            tokens = tok(texts).to(DEV)
            emb = model.encode_text(tokens).float()
            emb = F.normalize(emb, dim=-1).mean(0); emb = F.normalize(emb, dim=0)
            zs.append(emb)
    return torch.stack(zs)


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    caps = [b[1] for b in batch]
    return xs, caps


def run_qat_once(batch_size, n_iters):
    """One full QAT pass with given batch & iters; raise on OOM."""
    safe = MODEL.replace('-', '_')
    use_qg = (PRETRAINED == 'openai')
    print(f'{MODEL}/{PRETRAINED}  CC3M InfoNCE QAT → {DATASET}  N_ITERS={n_iters} LR={LR} BATCH={batch_size}', flush=True)
    try:
        model, _, preproc = open_clip.create_model_and_transforms(
            MODEL, pretrained=PRETRAINED, force_quick_gelu=use_qg)
    except TypeError:
        model, _, preproc = open_clip.create_model_and_transforms(
            MODEL, pretrained=PRETRAINED)
    model = model.to(DEV).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tok = open_clip.get_tokenizer(MODEL)

    ds_eval, classnames, prompt_set = build_eval_dataset(preproc)
    print(f'  N_classes={len(classnames)}  N_test={len(ds_eval)}  IS_SIGLIP={IS_SIGLIP}', flush=True)
    text_emb = build_text(model, tok, classnames, prompt_set)
    eval_loader = DataLoader(ds_eval, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    print(f'FP eval on {DATASET}...', flush=True)
    Cb_pre, Fb_proj, L_b, targets = eval_full(model.visual, text_emb, eval_loader)
    b_preds = L_b.argmax(1); fp_acc = (b_preds == targets).mean()
    print(f'  FP acc = {fp_acc:.4f}  preproj={Cb_pre.shape[1]}  proj={Fb_proj.shape[1]}', flush=True)

    print('Building QAT visual...', flush=True)
    visual_q = copy.deepcopy(model.visual).to(DEV)
    visual_q = replace_qat(visual_q)

    cc3m_ds = CC3MStream(preproc, n_max=max(3000, n_iters * batch_size + 500))
    cc3m_loader = DataLoader(cc3m_ds, batch_size=batch_size, num_workers=2, collate_fn=collate)
    print('Calibrating act scales on CC3M...', flush=True)
    calib_stream = CC3MStream(preproc, n_max=batch_size * 6)
    calib_loader = DataLoader(calib_stream, batch_size=batch_size, num_workers=2, collate_fn=collate)
    calibrate(visual_q, ((x, y) for x, y in calib_loader), n=4)

    print('Pre-QAT eval...', flush=True)
    _, _, L_pre, _ = eval_full(visual_q, text_emb, eval_loader)
    print(f'  pre-QAT acc = {(L_pre.argmax(1) == targets).mean():.4f}', flush=True)

    print(f'CC3M InfoNCE QAT {n_iters} iters, LR={LR}, BATCH={batch_size}...', flush=True)
    opt = torch.optim.AdamW(visual_q.parameters(), lr=LR, weight_decay=1e-4)
    it = iter(cc3m_loader); visual_q.train()
    for step in range(n_iters):
        try: x, caps = next(it)
        except StopIteration:
            it = iter(cc3m_loader); x, caps = next(it)
        x = x.to(DEV)
        with torch.no_grad():
            tokens = tok(caps).to(DEV)
            te = model.encode_text(tokens).float()
            te = F.normalize(te, dim=-1)
        _, img_f = encode_image(visual_q, x)
        img_n = F.normalize(img_f.float(), dim=-1)
        logits = 100 * img_n @ te.T
        labels = torch.arange(x.shape[0], device=DEV)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 15 == 0 or step == n_iters - 1:
            print(f'  step {step+1}/{n_iters}  loss={loss.item():.4f}', flush=True)

    print('Post-QAT eval...', flush=True)
    Cq_pre, Fq_proj, L_q, _ = eval_full(visual_q, text_emb, eval_loader)
    q_preds = L_q.argmax(1); q_acc = (q_preds == targets).mean()
    flip = q_preds != b_preds
    IC = flip & (q_preds == targets); CI = flip & (b_preds == targets)
    print(f'  QAT acc = {q_acc:.4f}  Δ={100*(q_acc-fp_acc):+.2f}pp  flips={flip.sum()} IC={IC.sum()} CI={CI.sum()}', flush=True)

    tag = os.environ.get('OUT_TAG', '')   # 'ptq', 'gauss_matched', etc. (empty = default QAT)
    if tag == 'ptq':
        out = os.path.join(DATA, f'clip_{safe}_{PRETRAINED}_{DATASET}_qat_cc3m_contrast_preproj_ptq_w{W_BITS}a{A_BITS}.npz')
    elif tag == 'gauss_matched':
        out = os.path.join(DATA, f'clip_{safe}_{PRETRAINED}_{DATASET}_gauss_matched_w{W_BITS}a{A_BITS}.npz')
    else:
        out = os.path.join(DATA, f'clip_{safe}_{PRETRAINED}_{DATASET}_qat_cc3m_contrast_preproj_w{W_BITS}a{A_BITS}.npz')
    np.savez_compressed(out, targets=targets.astype(np.int64), b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
                         L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                         F_b=Fb_proj.astype(np.float32), F_q=Fq_proj.astype(np.float32),
                         C_b_preproj=Cb_pre.astype(np.float32), C_q_preproj=Cq_pre.astype(np.float32),
                         text_emb=text_emb.cpu().numpy().astype(np.float32))
    print(f'  wrote {out}', flush=True)


def main():
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    bs, ni = BATCH, N_ITERS
    last_err = None
    for attempt in range(4):
        try:
            run_qat_once(bs, ni); return 0
        except torch.cuda.OutOfMemoryError as e:
            last_err = e
            torch.cuda.empty_cache()
            new_bs = max(4, bs // 2); new_ni = ni * 2
            print(f'  [OOM] attempt {attempt+1}: BATCH {bs}->{new_bs}, ITERS {ni}->{new_ni}', flush=True)
            bs, ni = new_bs, new_ni
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                last_err = e
                torch.cuda.empty_cache()
                new_bs = max(4, bs // 2); new_ni = ni * 2
                print(f'  [OOM-RT] attempt {attempt+1}: BATCH {bs}->{new_bs}, ITERS {ni}->{new_ni}', flush=True)
                bs, ni = new_bs, new_ni
            else:
                raise
    print(f'FAILED after retries: {last_err}', flush=True); return 1


# ----- Class names -----
_GTSRB_NAMES = [
    'red and white circle 20 kph speed limit', 'red and white circle 30 kph speed limit',
    'red and white circle 50 kph speed limit', 'red and white circle 60 kph speed limit',
    'red and white circle 70 kph speed limit', 'red and white circle 80 kph speed limit',
    'end / de-restriction of 80 kph speed limit', 'red and white circle 100 kph speed limit',
    'red and white circle 120 kph speed limit', 'red and white circle red car and black car no passing',
    'red and white circle red truck and black car no passing',
    'red and white triangle road intersection warning', 'white and yellow diamond priority road',
    'red and white upside down triangle yield right-of-way', 'stop',
    'empty red and white circle', 'red and white circle no truck entry',
    'red circle with white horizonal stripe no entry', 'red and white triangle with exclamation mark warning',
    'red and white triangle with black left curve approaching warning',
    'red and white triangle with black right curve approaching warning',
    'red and white triangle with black double curve approaching warning',
    'red and white triangle rough / bumpy road warning', 'red and white triangle car skidding / slipping warning',
    'red and white triangle with merging / narrow lanes warning', 'red and white triangle with person digging / construction / road work warning',
    'red and white triangle with traffic light approaching warning',
    'red and white triangle with person walking warning', 'red and white triangle with child and person walking warning',
    'red and white triangle with bicyle warning', 'red and white triangle with snowflake / ice warning',
    'red and white triangle with deer warning', 'white circle with gray strike bar no speed limit',
    'blue circle with white right turn arrow mandatory', 'blue circle with white left turn arrow mandatory',
    'blue circle with white forward arrow mandatory',
    'blue circle with white forward or right turn arrow mandatory',
    'blue circle with white forward or left turn arrow mandatory',
    'blue circle with white keep right arrow mandatory', 'blue circle with white keep left arrow mandatory',
    'blue circle with white arrows indicating a traffic circle', 'white circle with gray strike bar indicating no passing for cars has ended',
    'white circle with gray strike bar indicating no passing for trucks has ended',
]
_FLOWERS_NAMES = [
    'pink primrose', 'hard-leaved pocket orchid', 'canterbury bells', 'sweet pea', 'english marigold',
    'tiger lily', 'moon orchid', 'bird of paradise', 'monkshood', 'globe thistle', 'snapdragon',
    "colt's foot", 'king protea', 'spear thistle', 'yellow iris', 'globe-flower', 'purple coneflower',
    'peruvian lily', 'balloon flower', 'giant white arum lily', 'fire lily', 'pincushion flower',
    'fritillary', 'red ginger', 'grape hyacinth', 'corn poppy', 'prince of wales feathers',
    'stemless gentian', 'artichoke', 'sweet william', 'carnation', 'garden phlox', 'love in the mist',
    'mexican aster', 'alpine sea holly', 'ruby-lipped cattleya', 'cape flower', 'great masterwort',
    'siam tulip', 'lenten rose', 'barbeton daisy', 'daffodil', 'sword lily', 'poinsettia', 'bolero deep blue',
    'wallflower', 'marigold', 'buttercup', 'oxeye daisy', 'common dandelion', 'petunia', 'wild pansy',
    'primula', 'sunflower', 'pelargonium', 'bishop of llandaff', 'gaura', 'geranium', 'orange dahlia',
    'pink-yellow dahlia', 'cautleya spicata', 'japanese anemone', 'black-eyed susan', 'silverbush',
    'californian poppy', 'osteospermum', 'spring crocus', 'bearded iris', 'windflower', 'tree poppy',
    'gazania', 'azalea', 'water lily', 'rose', 'thorn apple', 'morning glory', 'passion flower', 'lotus',
    'toad lily', 'anthurium', 'frangipani', 'clematis', 'hibiscus', 'columbine', 'desert-rose', 'tree mallow',
    'magnolia', 'cyclamen', 'watercress', 'canna lily', 'hippeastrum', 'bee balm', 'ball moss', 'foxglove',
    'bougainvillea', 'camellia', 'mallow', 'mexican petunia', 'bromelia', 'blanket flower', 'trumpet creeper',
    'blackberry lily'
]


if __name__ == '__main__':
    sys.exit(main())
