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

"""full-FT ResNet-50 / ViT-B/16 cells under NVIDIA TensorRT Model Optimizer (ModelOpt) recipes
M_b = the full-precision fine-tuned checkpoint of the Full-FT cross-architecture family (gen_fullft_ablation.py, App. K.3:
<backbone>_<dataset>_s<seed>_fp.pt, the checkpoints of the Full-FT generator).  Model, transforms, datasets, feature hook
and evaluation are src/gen_fullft_qat.py's (build_backbone, build_dataset, run_eval), imported unchanged; only the dataset root is
pointed at the local cache.  M_q = modelopt.torch.quantization.quantize(copy of M_b, <recipe>, forward_loop) calibrated on 512
training images (seed 777, disjoint from the test split): simulated quantization with ModelOpt's stock recipes, no TensorRT engine.
torchvision ViT uses nn.MultiheadAttention, whose projections ModelOpt does not wrap, so its attention projections stay in full
precision (MLP linears, patch embedding and head are quantized), as in the CLIP cells.  Output schema = the Table 4 FF-QAT cells
(targets, b_preds, q_preds, L_b, L_q, F_b, F_q, fp_acc, q_acc).
Usage: PYTHONPATH=~/deploy_pkgs ~/.venv/bin/python gen_ff_modelopt.py --backbone r50 --dataset gtsrb --seed 0 [--recipes ...]"""
import argparse, copy, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import gen_fullft_qat as FQ                                     # noqa: E402
import modelopt.torch.quantization as mtq                       # noqa: E402

FQ.CACHE = os.path.join(HERE, '..', 'data', 'ff_cache')
CKPT = os.path.join(HERE, '..', 'data', 'ff_ckpts')
OUT = os.path.join(HERE, 'results_ff_modelopt'); os.makedirs(OUT, exist_ok=True)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RECIPES = {'int8_sq': 'INT8_SMOOTHQUANT_CFG', 'int8': 'INT8_DEFAULT_CFG', 'fp8': 'FP8_DEFAULT_CFG',
           'int4_awq': 'INT4_AWQ_CFG', 'w4a8_awq': 'W4A8_AWQ_BETA_CFG', 'nvfp4': 'NVFP4_DEFAULT_CFG',
           'int8_wo': 'INT8_WEIGHT_ONLY_CFG', 'int4_wo': 'INT4_BLOCKWISE_WEIGHT_ONLY_CFG', 'fp8_pcpt': 'FP8_PER_CHANNEL_PER_TOKEN_CFG',
           'w4a8_nvfp4': 'W4A8_NVFP4_FP8_CFG', 'nvfp4_awq': 'NVFP4_AWQ_LITE_CFG'}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', choices=['r50', 'vit'], required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--recipes', nargs='+', default=list(RECIPES))
    ap.add_argument('--n-calib', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    opt = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)

    model, _, head_name, _ = FQ.build_backbone(opt.backbone, FQ.num_classes(opt.dataset))
    model.load_state_dict(torch.load(os.path.join(CKPT, f'{opt.backbone}_{opt.dataset}_s{opt.seed}_fp.pt'), map_location='cpu'))
    model = model.to(DEV).eval()
    tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])   # = the generator's val_tfm
    ds_te = FQ.build_dataset(opt.dataset, tfm, train=False)
    ds_tr = FQ.build_dataset(opt.dataset, tfm, train=True)
    cal = Subset(ds_tr, np.random.default_rng(777).choice(len(ds_tr), opt.n_calib, replace=False).tolist())
    lte = DataLoader(ds_te, batch_size=opt.batch, shuffle=False, num_workers=4, pin_memory=True)
    lcal = DataLoader(cal, batch_size=opt.batch, shuffle=False, num_workers=4)
    b_preds, L_b, F_b, targets = FQ.run_eval(model, lte, head_name)
    fp_acc = (b_preds == targets).mean()
    print(f'{opt.backbone}/{opt.dataset}/s{opt.seed}: FP acc {fp_acc:.4f} N={len(targets)}', flush=True)

    for rk in opt.recipes:
        out = os.path.join(OUT, f'{opt.backbone}_{opt.dataset}_s{opt.seed}_mo_{rk}.npz')
        if os.path.exists(out):
            continue
        def loop(m):
            for x, _ in lcal:
                m(x.to(DEV))
        try:
            mq = mtq.quantize(copy.deepcopy(model), getattr(mtq, RECIPES[rk]), loop).eval()
            q_preds, L_q, F_q, _ = FQ.run_eval(mq, lte, head_name)
        except Exception as e:                                   # e.g. a recipe that needs a CUDA-extension build
            print(f'FAILED {rk}: {type(e).__name__}: {str(e)[:200]}', flush=True); continue
        q_acc = (q_preds == targets).mean(); flip = q_preds != b_preds
        print(f'  mo_{rk}: acc {q_acc:.4f} d={100 * (q_acc - fp_acc):+.2f}pp flips={int(flip.sum())} '
              f'IC={int((flip & (q_preds == targets)).sum())} CI={int((flip & (b_preds == targets)).sum())}', flush=True)
        np.savez_compressed(out, targets=targets.astype(np.int64), b_preds=b_preds.astype(np.int64),
                            q_preds=q_preds.astype(np.int64), L_b=L_b.astype(np.float32), L_q=L_q.astype(np.float32),
                            F_b=F_b.astype(np.float32), F_q=F_q.astype(np.float32), fp_acc=float(fp_acc), q_acc=float(q_acc))
        del mq; torch.cuda.empty_cache()
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
