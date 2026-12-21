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

"""Offline wrapper for src/gen_clip_ablation.py (Table 7 CLIP CIFAR-10 row; spectrum sidebar cell).
Only change: COCO captions (not available) -> the CC3M shard, via a map-style dataset with the same
interface and the same seeded shuffle (random.Random(42)) as the original COCOCaptionsDataset.
Also: torchvision root -> DISFLIPS_CACHE, output dir -> OUT_DIR.  Documented deviation.
COCO_LOCAL=<dir>: use the original COCO train2014 calibration instead.
DROPBLOCK_SEQFIRST=1: token-dropout mask drawn in sequence-first memory order (identity search).
COCO_RNG_SEED=1 / COCO_CALIB_SHUFFLE=1: seed-dependent calibration candidates (identity search)."""
import io, os, sys, tarfile
if os.environ.get('TF32_CONV', '1') == '0':   # fp32 cuDNN conv: the numerics of the B/16 originals
    import torch as _t; _t.backends.cudnn.allow_tf32 = False
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
SRC = os.environ.get('DISFLIPS_SRC', f'{HOME}/src')
TV = os.environ.get('DISFLIPS_CACHE', f'{HOME}/reproduce/data/torchvision')
OUT = os.environ.get('OUT_DIR', f'{HOME}/reproduce/cells_ablation'); os.makedirs(OUT, exist_ok=True)
CC3M_TAR = os.environ.get('CC3M_TAR', f'{HOME}/reproduce/data/cc3m_shards_00000.tar')

path = os.path.join(SRC, 'gen_clip_ablation.py')
src = open(path).read()
start = src.index('class COCOCaptionsDataset(Dataset):'); end = src.index('def eval_clip_zs')
CC3M_CLASS = '''class COCOCaptionsDataset(Dataset):
    """CC3M substitute for COCO captions (same interface, same Random(42) shuffle of the pairs)."""
    def __init__(self, anno_path, img_dir, transform, n_max=20000):
        import tarfile as _tf
        self.tfm = transform; buf = {}; pairs = []
        with _tf.open(%r, 'r') as tf:
            for m in tf:
                if not m.isfile(): continue
                base, _, ext = m.name.rpartition('.')
                if ext not in ('jpg', 'txt'): continue
                f = tf.extractfile(m)
                buf.setdefault(base, {})[ext] = f.read()
                if 'jpg' in buf[base] and 'txt' in buf[base]:
                    r = buf.pop(base); pairs.append((r['jpg'], r['txt'].decode('utf-8', errors='ignore')))
        rng = random.Random(42); rng.shuffle(pairs)
        self.items = pairs[:n_max]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        import io as _io
        jpg, cap = self.items[i]
        return self.tfm(Image.open(_io.BytesIO(jpg)).convert('RGB')), cap


''' % CC3M_TAR
COCO_LOCAL = os.environ.get('COCO_LOCAL')   # the ORIGINAL COCO train2014 calibration (captions json + the images it selects)
if COCO_LOCAL:
    src = src.replace("COCO_ROOT = '/path/to/coco2014'", f'COCO_ROOT = {COCO_LOCAL!r}')
    assert f'COCO_ROOT = {COCO_LOCAL!r}' in src
else:
    src = src[:start] + CC3M_CLASS + src[end:]
if os.environ.get('COCO_RNG_SEED') == '1':      # P1: COCO annotation shuffle seeded by the run's SEED
    o = "rng = random.Random(42)"; assert src.count(o) == 1; src = src.replace(o, "rng = random.Random(SEED)")
if os.environ.get('COCO_CALIB_SHUFFLE') == '1':  # P2: calibration loader shuffled by the seeded torch RNG
    o = "calib_loader = DataLoader(coco_calib_ds, batch_size=BATCH, shuffle=False,"
    assert src.count(o) == 1; src = src.replace(o, "calib_loader = DataLoader(coco_calib_ds, batch_size=BATCH, shuffle=True,")
if os.environ.get('DROPBLOCK_SEQFIRST') == '1':
    # token-dropout mask drawn in (L, N, D) memory order, as a sequence-first transformer (older open_clip) would via
    # torch.rand_like on its resblock output; applied to our batch-first (N, L, D) output.  Same p, same RNG stream.
    o = "                def wrap(x, *a, **kw): return drop(f(x, *a, **kw))"
    n = ("                def wrap(x, *a, **kw):\n"
         "                    y = f(x, *a, **kw)\n"
         "                    if drop.p <= 0 or y.dim() != 3: return drop(y)\n"
         "                    m = (torch.rand(y.shape[1], y.shape[0], y.shape[2], device=y.device, dtype=y.dtype) > drop.p).to(y.dtype) / (1 - drop.p)\n"
         "                    return y * m.permute(1, 0, 2)")
    assert src.count(o) == 1; src = src.replace(o, n)
n1 = src.count("'/path/to/datasets_cache'")
src = src.replace("'/path/to/datasets_cache'", repr(TV))
src = src.replace("DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')", f'DATA = {OUT!r}')
print(f'[gen_clip_ablation_offline] COCO -> {COCO_LOCAL or "CC3M " + CC3M_TAR}; seqfirst dropblock '
      f'{os.environ.get("DROPBLOCK_SEQFIRST") == "1"}; torchvision root x{n1}; OUT={OUT}', flush=True)
sys.path.insert(0, SRC)
exec(compile(src, path, 'exec'), {'__name__': '__main__', '__file__': path})
