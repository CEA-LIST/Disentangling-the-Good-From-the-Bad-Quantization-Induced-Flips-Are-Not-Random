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

"""Offline wrapper around the paper's grid generator (src/gen_clip_5vlm.py).

The generator itself is unchanged; this module only re-points its data sources so the
identical recipe runs on a compute node without network access:
  DISFLIPS_CACHE  torchvision dataset root (default data/torchvision)
  CC3M_TAR        local CC3M webdataset shard (replaces the HF streaming loader; CC3M_MODE=tar)
  CC3M_MODE       'tar' (default): CC3MTarStream over CC3M_TAR.
                  'pixparse': keep the ORIGINAL CC3MStream class and HF streaming code path; only
                  load_dataset('pixparse/cc3m-wds', streaming=True) is redirected to the first
                  CC3M_SHARD_IDS (default '0,288') locally cached shards of that same repo; DataLoader
                  worker k streams the k-th listed shard.
  IMAGENET_VAL    ImageFolder root of the ImageNet-1k validation set (1000 wnid dirs)
  OUT_DIR         where the .npz cell is written
All other env vars (MODEL, PRETRAINED, DATASET, BITS, W_BITS, A_BITS, N_ITERS, LR, BATCH,
OUT_TAG) are read by gen_clip_5vlm exactly as before.
"""
import io, os, sys, tarfile
import torch as _torch
# TF32_CONV=0 reproduces the original FP numerics exactly (fp_numerics_probe: |dL_b| 1e-5, b_agree 1.0); the default
# (cuDNN TF32 on) leaves a ~2e-4 relative offset that quantization amplifies.
if os.environ.get('TF32_CONV', '1') == '0':
    _torch.backends.cudnn.allow_tf32 = False
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_clip_5vlm as G

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
G.CACHE_ROOT = os.environ.get('DISFLIPS_CACHE', f'{HOME}/reproduce/data/torchvision')
G.DATA = os.environ.get('OUT_DIR', f'{HOME}/reproduce/cells_grid')
CC3M_TAR = os.environ.get('CC3M_TAR', f'{HOME}/reproduce/data/cc3m_shards_00000.tar')
IMAGENET_VAL = os.environ.get('IMAGENET_VAL', f'{HOME}/reproduce/data/imagenet_1k_val_reorg')
os.makedirs(G.DATA, exist_ok=True)


class CC3MTarStream(IterableDataset):
    """(image_tensor, caption) pairs from a CC3M webdataset tar; same interface as CC3MStream."""
    def __init__(self, tfm, n_max=10000):
        self.tfm = tfm; self.n_max = n_max
    def __iter__(self):
        count = 0
        with tarfile.open(CC3M_TAR, 'r') as tf:
            buf = {}
            for member in tf:
                if not member.isfile():
                    continue
                base, _, ext = member.name.rpartition('.')
                if ext not in ('jpg', 'txt'):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                if ext == 'jpg':
                    buf.setdefault(base, {})['jpg'] = f.read()
                else:
                    buf.setdefault(base, {})['txt'] = f.read().decode('utf-8', errors='ignore')
                if 'jpg' in buf.get(base, {}) and 'txt' in buf[base]:
                    rec = buf.pop(base)
                    try:
                        img = Image.open(io.BytesIO(rec['jpg'])).convert('RGB')
                        yield self.tfm(img), rec['txt']
                        count += 1
                        if count >= self.n_max:
                            return
                    except Exception:
                        continue


class ImageNetValFolder(Dataset):
    """ImageFolder over the 1000 wnid dirs; sorted-wnid order == open_clip.IMAGENET_CLASSNAMES."""
    def __init__(self, tfm, indices):
        from torchvision.datasets import ImageFolder
        self.ds = ImageFolder(IMAGENET_VAL, transform=tfm)
        assert len(self.ds.classes) == 1000, len(self.ds.classes)
        self.indices = [i for i in indices if i < len(self.ds)]
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.ds[int(self.indices[i])]


def apply_pixparse(mod):
    """Keep mod's ORIGINAL CC3MStream; redirect its load_dataset('pixparse/cc3m-wds', streaming=True) to locally
    cached shards of that same repo (CC3M_SHARD_IDS, default '0,288' = the contiguous DataLoader-worker split of
    the 576 hub shards that older `datasets` releases used; each worker k streams shard _IDS[k])."""
    snap = os.environ.get('CC3M_PIXPARSE', f'{os.path.expanduser("~")}/.cache/huggingface/hub/datasets--pixparse--cc3m-wds/'
                          'snapshots/46f3d69f840e59d77d52e8decfe5baec97e94c7f')
    ids = [int(i) for i in os.environ.get('CC3M_SHARD_IDS', '0,288').split(',')]
    shards = [f'{snap}/cc3m-train-{i:04d}.tar' for i in ids]
    assert all(os.path.exists(f) for f in shards), shards
    orig = mod.load_dataset
    def _load_dataset(path, *a, **k):
        if path == 'pixparse/cc3m-wds':
            return orig('webdataset', data_files={'train': shards}, split=k.get('split', 'train'),
                        streaming=k.get('streaming', True))
        return orig(path, *a, **k)
    mod.load_dataset = _load_dataset
    print(f'[offline] CC3M: original CC3MStream over pixparse shards {[os.path.basename(f) for f in shards]}', flush=True)


CC3M_MODE = os.environ.get('CC3M_MODE', 'tar')
if CC3M_MODE == 'pixparse':
    apply_pixparse(G)
else:
    G.CC3MStream = CC3MTarStream
G.ImageNetVal = ImageNetValFolder

# QAT_VARIANT=lsq: hypothesis test only (not the paper's code). Learned Step-size Quantization (Esser et al. 2020):
# the scale gets the LSQ gradient (round(x/s) - x/s in range, lo/hi when clipped) times g = 1/sqrt(numel * Qp);
# the paper's FakeQuantSTE returns None for the scale (scales fixed after calibration).
if os.environ.get('QAT_VARIANT', '') == 'lsq':
    import torch as _t

    class _LSQ(_t.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale, lo, hi):
            v = x / scale
            ctx.save_for_backward(v, scale); ctx.lo, ctx.hi = lo, hi
            return v.round().clamp(lo, hi) * scale

        @staticmethod
        def backward(ctx, g):
            v, scale = ctx.saved_tensors
            lo, hi = ctx.lo, ctx.hi
            inr = (v >= lo) & (v <= hi)
            gx = g * inr.to(g.dtype)
            ds = _t.where(inr, v.round() - v, _t.where(v < lo, _t.full_like(v, lo), _t.full_like(v, hi)))
            gs = g * ds / ((v.numel() * max(abs(hi), 1)) ** 0.5)
            if scale.numel() == 1:
                gs = gs.sum().reshape(scale.shape)
            else:   # per-channel weight scale: reduce over all dims except the channel dim
                dims = [d for d in range(gs.dim()) if scale.shape[d] == 1]
                gs = gs.sum(dim=dims, keepdim=True)
            return gx, gs, None, None
    G.FakeQuantSTE = _LSQ
    print('[offline] QAT_VARIANT=lsq (hypothesis test)', flush=True)

# FORCE_QG=1 (QuickGELU test): gen_clip_5vlm forces QuickGELU only for `openai`, so dfn2b (trained with QuickGELU)
# ran plain GELU in the originals; this opt-in switch builds every open_clip model with force_quick_gelu=True instead.
if os.environ.get('FORCE_QG', '') == '1':
    _cmt = G.open_clip.create_model_and_transforms

    def _cmt_qg(*a, **k):
        k['force_quick_gelu'] = True
        return _cmt(*a, **k)
    G.open_clip.create_model_and_transforms = _cmt_qg
    print('[offline] FORCE_QG=1: open_clip force_quick_gelu=True', flush=True)

if __name__ == '__main__':
    sys.exit(G.main())
