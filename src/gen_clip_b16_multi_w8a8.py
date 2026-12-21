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

"""Generate CLIP-B/16 W8A8 cells on EuroSAT, GTSRB, SVHN, FashionMNIST.

Single QAT pass on CC3M (matches gen_clip_b16_eurosat_w8a8.py); then FP +
post-QAT forwards on each dataset, saving one .npz per cell.
"""
import os, sys, time, copy, io, tarfile, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, Subset
import torchvision
from torchvision import transforms
from PIL import Image
import open_clip

# Reuse STE modules from the EuroSAT script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_clip_b16_eurosat_w8a8 import (
    QuantLinear, QuantConv2d, replace_with_quant,
    CC3MTarStream, collate_pairs, encode_text_prototypes,
    forward_features, cc3m_qat, t_log,
    DEV, DATA, CACHE,
)

EUROSAT_CLASSES = [
    'Annual Crop Land', 'Forest', 'Herbaceous Vegetation Land', 'Highway',
    'Industrial Buildings', 'Pasture Land', 'Permanent Crop Land',
    'Residential Buildings', 'River', 'Sea or Lake'
]
EUROSAT_TEMPLATES = ['a centered satellite photo of {}.']

GTSRB_CLASSES = [
    'red and white circle 20 kph speed limit',
    'red and white circle 30 kph speed limit',
    'red and white circle 50 kph speed limit',
    'red and white circle 60 kph speed limit',
    'red and white circle 70 kph speed limit',
    'red and white circle 80 kph speed limit',
    'end / de-restriction of 80 kph speed limit',
    'red and white circle 100 kph speed limit',
    'red and white circle 120 kph speed limit',
    'red and white circle red car and black car no passing',
    'red and white circle red truck and black car no passing',
    'red and white triangle road intersection warning',
    'white and yellow diamond priority road',
    'red and white upside down triangle yield right-of-way',
    'stop',
    'empty red and white circle',
    'red and white circle no truck entry',
    'red circle with white horizonal stripe no entry',
    'red and white triangle with exclamation mark warning',
    'red and white triangle with black left curve approaching warning',
    'red and white triangle with black right curve approaching warning',
    'red and white triangle with black double curve approaching warning',
    'red and white triangle rough / bumpy road warning',
    'red and white triangle car skidding / slipping warning',
    'red and white triangle with merging / narrow lanes warning',
    'red and white triangle with person digging / construction / road work warning',
    'red and white triangle with traffic light approaching warning',
    'red and white triangle with person walking warning',
    'red and white triangle with child and person walking warning',
    'red and white triangle with bicyle warning',
    'red and white triangle with snowflake / ice warning',
    'red and white triangle with deer warning',
    'white circle with gray strike bar no speed limit',
    'blue circle with white right turn arrow mandatory',
    'blue circle with white left turn arrow mandatory',
    'blue circle with white forward arrow mandatory',
    'blue circle with white forward or right turn arrow mandatory',
    'blue circle with white forward or left turn arrow mandatory',
    'blue circle with white keep right arrow mandatory',
    'blue circle with white keep left arrow mandatory',
    'blue circle with white mandatory traffic circle',
    'white circle with gray strike bar end of no passing zone',
    'white circle with gray strike bar end of no passing zone for trucks',
]
GTSRB_TEMPLATES = ['a zoomed in photo of a "{}" traffic sign.']

SVHN_CLASSES = [str(i) for i in range(10)]
SVHN_TEMPLATES = ['a photo of the number: "{}".']

FMNIST_CLASSES = [
    'T-shirt or top', 'trousers', 'pullover', 'dress', 'coat',
    'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot',
]
FMNIST_TEMPLATES = ['a photo of a {}.']


def to_rgb(img):
    return img.convert('RGB') if img.mode != 'RGB' else img


def wrap_rgb(preprocess):
    return transforms.Compose([transforms.Lambda(to_rgb), preprocess])


def subset(ds, n_max, seed=0):
    if n_max and len(ds) > n_max:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), n_max, replace=False).tolist()
        return Subset(ds, idx)
    return ds


def load_dataset(name, preprocess, n_max, seed=0):
    if name == 'eurosat':
        root = os.path.join(DATA, 'eurosat_torchvision')
        os.makedirs(root, exist_ok=True)
        ds = torchvision.datasets.EuroSAT(root=root, transform=preprocess, download=True)
    elif name == 'gtsrb':
        root = os.path.join(DATA, 'gtsrb_torchvision')
        os.makedirs(root, exist_ok=True)
        ds = torchvision.datasets.GTSRB(root=root, split='test', transform=preprocess, download=True)
    elif name == 'svhn':
        root = os.path.join(DATA, 'svhn_torchvision')
        os.makedirs(root, exist_ok=True)
        ds = torchvision.datasets.SVHN(root=root, split='test', transform=preprocess, download=True)
    elif name == 'fmnist':
        root = os.path.join(DATA, 'fmnist_torchvision')
        os.makedirs(root, exist_ok=True)
        ds = torchvision.datasets.FashionMNIST(root=root, train=False, transform=wrap_rgb(preprocess), download=True)
    else:
        raise ValueError(name)
    return subset(ds, n_max, seed)


CONFIGS = [
    ('eurosat', EUROSAT_CLASSES, EUROSAT_TEMPLATES),
    ('gtsrb',   GTSRB_CLASSES,   GTSRB_TEMPLATES),
    ('svhn',    SVHN_CLASSES,    SVHN_TEMPLATES),
    ('fmnist',  FMNIST_CLASSES,  FMNIST_TEMPLATES),
]


def eval_dataset(name, classes, templates, model, tokenizer, visual_q, preprocess,
                 n_eval, batch):
    t_log(f'=== {name.upper()} ===')
    T = encode_text_prototypes(model, tokenizer, classes, templates)
    t_log(f'{name} T shape={T.shape}')
    ds = load_dataset(name, preprocess, n_eval)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, pin_memory=True)
    t_log(f'{name} N={len(ds)}')

    t_log(f'{name} FP forward')
    F_b, L_b, targets = forward_features(model.visual, T, loader)
    b_preds = L_b.argmax(1)
    acc_b = (b_preds == targets).mean()
    t_log(f'{name} FP acc={acc_b*100:.3f}%')

    t_log(f'{name} post-QAT W8A8 forward')
    visual_q.eval()
    F_q, L_q, _ = forward_features(visual_q, T, loader)
    q_preds = L_q.argmax(1)
    acc_q = (q_preds == targets).mean()
    delta = (acc_q - acc_b) * 100
    t_log(f'{name} W8A8 acc={acc_q*100:.3f}%  Δ={delta:+.3f}pp')

    out = os.path.join(DATA, f'clip_b16_{name}_w8a8_matched.npz')
    np.savez_compressed(
        out,
        F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32),
        L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
        b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
        targets=targets.astype(np.int64),
        text_emb=T.cpu().numpy().astype(np.float32),
    )
    t_log(f'{name} wrote {out} ({os.path.getsize(out)/1024/1024:.1f} MB)')
    flips = b_preds != q_preds
    ic = flips & (q_preds == targets)
    ci = flips & (b_preds == targets)
    print(f'{name}: N={len(targets)} acc_b={acc_b*100:.2f}% acc_q={acc_q*100:.2f}% '
          f'Δ={delta:+.2f}pp flips={flips.sum()} IC={ic.sum()} CI={ci.sum()}')


def main(n_eval=4000, batch=64, qat_iters=30, qat_lr=1e-6, qat_batch=32):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    t_log(f'device={DEV} n_eval={n_eval} batch={batch} qat_iters={qat_iters}')

    t_log('load CLIP-B/16 OpenAI (quick_gelu=True)')
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-16-quickgelu', pretrained='openai', cache_dir=CACHE)
    tokenizer = open_clip.get_tokenizer('ViT-B-16-quickgelu')
    model = model.to(DEV).eval()

    t_log('build W8A8 STE fake-quant visual')
    visual_q = copy.deepcopy(model.visual).to(DEV)
    n_lin, n_conv = replace_with_quant(visual_q)
    t_log(f'replaced {n_lin} Linear, {n_conv} Conv2d')

    t_log(f'CC3M-light QAT  iters={qat_iters} batch={qat_batch} lr={qat_lr:g}')
    cc3m_qat(model, visual_q, tokenizer, preprocess,
             n_iters=qat_iters, batch=qat_batch, lr=qat_lr)

    for name, classes, templates in CONFIGS:
        eval_dataset(name, classes, templates, model, tokenizer, visual_q,
                      preprocess, n_eval, batch)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-eval', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--qat-iters', type=int, default=30)
    ap.add_argument('--qat-batch', type=int, default=32)
    ap.add_argument('--qat-lr', type=float, default=1e-6)
    args = ap.parse_args()
    main(n_eval=args.n_eval, batch=args.batch, qat_batch=args.qat_batch,
         qat_iters=args.qat_iters, qat_lr=args.qat_lr)
