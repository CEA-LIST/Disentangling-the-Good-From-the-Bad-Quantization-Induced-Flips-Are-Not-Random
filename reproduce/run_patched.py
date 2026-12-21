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

"""Run an ORIGINAL generator script unchanged except for a fixed table of data-location
substitutions needed on an offline compute node.  Every substitution that fires is printed, so
each regenerated cell's log states exactly how its run differed from the original machine.

usage:  OUT_DIR=... python run_patched.py <script.py> [script args...]

Substitutions (text-level, applied to the script source before exec):
  1. '/path/to/datasets_cache'      -> torchvision root (DISFLIPS_CACHE)
  2. DATA = <repo>/data                          -> DATA = OUT_DIR
  3. load_dataset('Tsomaros/Imagenet-1k_validation', ...) -> local ImageNet-val folder, same
     class-sorted order as the HF source (verified: its first labels are all 0; 50/class)
  4. script-era HF ids -> parquet mirrors with identical rows:
       'trivia_qa' -> 'mandarjoshi/trivia_qa', 'ai2_arc' -> 'allenai/ai2_arc',
       'wikitext' -> 'Salesforce/wikitext'
  5. trust_remote_code=True removed from load_dataset(...) calls (datasets>=4 rejects it)
  6. COCO_ROOT captions (absent) -> CC3M shard reader (documented deviation; gen_clip_ablation only)
  7. if EVAL_DATA is set: the evaluators' hard-coded cell directory -> EVAL_DATA (also in PATCH_MODULES)
  2b. if OUT_BASE is set: every `<repo root>` expression (dirname(dirname(abspath(__file__)))) -> OUT_BASE,
      so outputs land in OUT_BASE/data/ whatever variable the script uses
Runtime patches: torch.hub.load('chenyaofo/...') served from the local hub cache (source='local');
datasets.load_dataset('<org>/<name>', ...) served from the local hub snapshot (offline; the Arrow
cache is built inside the job).
"""
import os, re, sys

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
TV = os.environ.get('DISFLIPS_CACHE', f'{HOME}/reproduce/data/torchvision')
OUT = os.environ.get('OUT_DIR', f'{HOME}/reproduce/cells')
IMNET = os.environ.get('IMAGENET_VAL', f'{HOME}/reproduce/data/imagenet_1k_val_reorg')
CC3M_TAR = os.environ.get('CC3M_TAR', f'{HOME}/reproduce/data/cc3m_shards_00000.tar')
os.makedirs(OUT, exist_ok=True)

script = os.path.abspath(sys.argv[1])
src = open(script).read()
applied = []


def sub(pattern, repl, label, regex=False):
    global src
    n = len(re.findall(pattern, src)) if regex else src.count(pattern)
    if n:
        src = re.sub(pattern, repl, src) if regex else src.replace(pattern, repl)
        applied.append(f'{label} (x{n})')


sub("'/path/to/datasets_cache'", repr(TV), '1 torchvision root')
OLD_DATA = '/path/to/repo/data'
EVAL_DATA = os.environ.get('EVAL_DATA')
if EVAL_DATA:   # evaluators' hard-coded cell directory -> folder of regenerated cells
    sub(repr(OLD_DATA), repr(EVAL_DATA), '7 evaluator data dir -> EVAL_DATA')
    sub('"' + OLD_DATA + '"', repr(EVAL_DATA), '7 evaluator data dir -> EVAL_DATA')
    sub(OLD_DATA + '/', EVAL_DATA.rstrip('/') + '/', '7b evaluator output/input files under the data dir -> EVAL_DATA')
sub('/path/to/datasets_cache', TV, '1 torchvision root (f-string)')
sub(r"DATA\s*=\s*os\.path\.join\(os\.path\.dirname\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\),\s*'data'\)",
    f'DATA = {OUT!r}', '2 output dir', regex=True)
OUT_BASE = os.environ.get('OUT_BASE')
if OUT_BASE:  # scripts that write to <repo>/data/... through other variables (DATA_OUT, DATA_DIR, OUT_NPZ)
    os.makedirs(os.path.join(OUT_BASE, 'data'), exist_ok=True)
    sub('os.path.dirname(os.path.dirname(os.path.abspath(__file__)))', repr(OUT_BASE), '2b output root -> OUT_BASE')
sub(r"load_dataset\(\s*'Tsomaros/Imagenet-1k_validation'[^)]*\)", '_offline_imagenet_val()', '3 ImageNet val', regex=True)
sub("load_dataset('trivia_qa'", "load_dataset('mandarjoshi/trivia_qa'", '4 trivia_qa parquet')
sub("load_dataset('ai2_arc'", "load_dataset('allenai/ai2_arc'", '4 ai2_arc parquet')
sub("load_dataset('wikitext'", "load_dataset('Salesforce/wikitext'", '4 wikitext parquet')
sub(r"(load_dataset\([^)]*?),\s*trust_remote_code=True", r'\1', '5 drop trust_remote_code', regex=True)
sub(r"COCO_ROOT\s*=\s*'[^']*'", "COCO_ROOT = '__CC3M__'", '6 COCO -> CC3M (deviation)', regex=True)

PRELUDE = r'''
import os as _os
if _os.environ.get('TF32_CONV', '1') == '0':   # fp32 cuDNN conv (reproduced the original FP numerics on the CLIP cells)
    import torch as _torch_tf32; _torch_tf32.backends.cudnn.allow_tf32 = False
def _offline_imagenet_val():
    """HF-datasets-like view of the local ImageNet val: class-sorted, same as the HF source."""
    from PIL import Image as _Image
    root = %(imnet)r
    classes = sorted(d for d in _os.listdir(root) if _os.path.isdir(_os.path.join(root, d)))
    items = []
    for ci, c in enumerate(classes):
        for fn in sorted(_os.listdir(_os.path.join(root, c))):
            items.append((_os.path.join(root, c, fn), ci))
    class _DS:
        def __init__(self, it): self.it = it
        def __len__(self): return len(self.it)
        def __getitem__(self, i):
            p, y = self.it[i]; return {'image': _Image.open(p), 'label': y}
        def select(self, idx): return _DS([self.it[i] for i in idx])
    return _DS(items)
try:
    # HF datasets offline: resolve a hub id to its already-downloaded snapshot dir and load from
    # there, so the Arrow preparation happens inside the job.
    import datasets as _datasets
    from huggingface_hub import snapshot_download as _snap
    _ld = _datasets.load_dataset
    _LEGACY = {'trivia_qa': 'mandarjoshi/trivia_qa', 'ai2_arc': 'allenai/ai2_arc', 'wikitext': 'Salesforce/wikitext'}
    def _load_dataset_local(path, *a, **k):
        k.pop('trust_remote_code', None)
        path = _LEGACY.get(path, path)
        if isinstance(path, str) and '/' in path and not _os.path.exists(path):
            try:
                path = _snap(path, repo_type='dataset', local_files_only=True)
            except Exception:
                return _ld(path, *a, **k)
            cfg = a[0] if a else k.get('name')
            cdir = _os.path.join(path, cfg) if cfg else None
            if cdir and _os.path.isdir(cdir):
                # partially-downloaded multi-config repo: read this config's parquet shards directly
                import glob as _glob
                files = sorted(_glob.glob(_os.path.join(cdir, '*.parquet')))
                splits = {}
                for f in files:
                    splits.setdefault(_os.path.basename(f).split('-')[0], []).append(f)
                if splits:
                    k.pop('name', None)
                    return _ld('parquet', data_files=splits, *a[1:], **k)
        return _ld(path, *a, **k)
    _datasets.load_dataset = _load_dataset_local
except Exception:
    pass
try:
    import torch as _torch
    _hub_load = _torch.hub.load
    def _hub_load_offline(repo, model, *a, **k):
        if isinstance(repo, str) and repo.startswith('chenyaofo/'):
            d = _os.path.expanduser('~/.cache/torch/hub/chenyaofo_pytorch-cifar-models_master')
            for kk in ('trust_repo', 'force_reload', 'skip_validation', 'source'): k.pop(kk, None)
            return _hub_load(d, model, *a, source='local', **k)
        return _hub_load(repo, model, *a, **k)
    _torch.hub.load = _hub_load_offline
except Exception:
    pass
''' % dict(imnet=IMNET)

print('[run_patched] script:', script, flush=True)
print('[run_patched] substitutions applied:', '; '.join(applied) or 'none', flush=True)
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
# Helper modules imported by the script that also hard-code the old dataset path (e.g. gen_fullft_qat
# for gen_fullft_ablation): load them with substitution 1 applied and register them in sys.modules.
import types as _types
if os.environ.get('HF_TOKENIZER_LOCAL') == '1':
    # opt-in (transformers 4.57.x offline bug: AutoTokenizer.from_pretrained(<hub id>) calls the Hub API even with
    # HF_HUB_OFFLINE=1): resolve hub ids to the local cached snapshot; files and tokenizer are unchanged.
    import transformers as _tf
    from huggingface_hub import snapshot_download as _snap
    _tok_orig = _tf.AutoTokenizer.from_pretrained
    def _tok_local(name, *a, **k):
        if isinstance(name, str) and not os.path.isdir(name):
            try:
                name = _snap(name, local_files_only=True)
            except Exception:
                pass
        return _tok_orig(name, *a, **k)
    _tf.AutoTokenizer.from_pretrained = _tok_local
    print('[run_patched] AutoTokenizer ids resolved to local snapshots (HF_TOKENIZER_LOCAL=1)', flush=True)
for _mod in filter(None, os.environ.get('PATCH_MODULES', '').split(',')):
    _mp = os.path.join(os.path.dirname(script), _mod + '.py')
    if not os.path.exists(_mp):   # helper lives in the original src/ tree (script is a wrapper next to it)
        _mp = os.path.join(os.environ.get('DISFLIPS_SRC', f'{HOME}/src'), _mod + '.py')
    _ms = open(_mp).read()
    _n = _ms.count("'/path/to/datasets_cache'")
    _ms = _ms.replace("'/path/to/datasets_cache'", repr(TV))
    if EVAL_DATA:
        _n += _ms.count(OLD_DATA)
        _ms = _ms.replace(repr(OLD_DATA), repr(EVAL_DATA)).replace('"' + OLD_DATA + '"', repr(EVAL_DATA))
    _m = _types.ModuleType(_mod); _m.__file__ = _mp
    sys.modules[_mod] = _m
    exec(compile(_ms, _mp, 'exec'), _m.__dict__)
    print(f'[run_patched] helper module {_mod}: torchvision root substituted (x{_n})', flush=True)
code = compile(PRELUDE + '\n' + src, script, 'exec')
g = {'__name__': '__main__', '__file__': script}
exec(code, g)
