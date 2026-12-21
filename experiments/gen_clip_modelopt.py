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

"""CLIP cells (B/16, B/32, L/14) under NVIDIA TensorRT Model Optimizer (ModelOpt) recipes.

Everything except the quantizer is gen_clip_rot_gptq.py, imported unchanged: the model (OpenAI CLIP, quickgelu; --model), the eval
sets (4,000 per dataset), the calibration pool disjoint from them (96 per dataset, seed 777), the FP pass, the cell schema and
the file names.  The quantizer is modelopt.torch.quantization.quantize(visual, <recipe>, forward_loop) on a fresh copy of the
visual tower, calibrated on that pool: simulated (fake) quantization with ModelOpt's stock recipes, as used to export models to
TensorRT / TensorRT-LLM; no TensorRT engine is built.  nn.MultiheadAttention reads its projection weights directly, so, as in
the other CLIP deployment cells, attention projections stay in full precision; conv1 and the MLP linears are quantized.
The calibration pool is always drawn from --datasets (all four by default); --eval-datasets restricts which cells are written.
Usage: PYTHONPATH=~/deploy_pkgs python gen_clip_modelopt.py [--model b32|b16|l14] [--recipes ...] [--eval-datasets gtsrb]"""
import copy, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_clip_rot_gptq as G                                   # noqa: E402
from gen_clip_rot_gptq import (t_log, encode_text_prototypes, forward_features, DEV, CACHE, CONFIGS, load_dataset,
                               calib_loader)                  # noqa: E402
import open_clip                                                # noqa: E402
import modelopt.torch.quantization as mtq                       # noqa: E402

RECIPES = {'int8_sq': 'INT8_SMOOTHQUANT_CFG', 'int8': 'INT8_DEFAULT_CFG', 'fp8': 'FP8_DEFAULT_CFG',
           'int4_awq': 'INT4_AWQ_CFG', 'w4a8_awq': 'W4A8_AWQ_BETA_CFG', 'nvfp4': 'NVFP4_DEFAULT_CFG',

           'int8_wo': 'INT8_WEIGHT_ONLY_CFG', 'int4_wo': 'INT4_BLOCKWISE_WEIGHT_ONLY_CFG', 'fp8_pcpt': 'FP8_PER_CHANNEL_PER_TOKEN_CFG',
           'mxfp8': 'MXFP8_DEFAULT_CFG', 'mxint8': 'MXINT8_DEFAULT_CFG', 'mxfp4': 'MXFP4_DEFAULT_CFG',
           'w4a8_nvfp4': 'W4A8_NVFP4_FP8_CFG', 'nvfp4_awq': 'NVFP4_AWQ_LITE_CFG'}
MODELS = {'b16': 'ViT-B-16-quickgelu', 'b32': 'ViT-B-32-quickgelu', 'l14': 'ViT-L-14-quickgelu'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_clip_modelopt'); os.makedirs(OUT, exist_ok=True)


@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-eval', type=int, default=4000)
    ap.add_argument('--n-calib-each', type=int, default=96)
    ap.add_argument('--batch', type=int, default=32)     # 8 GB laptop GPU (64 runs out of memory)
    ap.add_argument('--recipes', nargs='+', default=list(RECIPES))
    ap.add_argument('--datasets', nargs='+', default=['eurosat', 'gtsrb', 'svhn', 'fmnist'])     # calibration pool
    ap.add_argument('--eval-datasets', nargs='+', default=None)                                  # cells written (default: all)
    ap.add_argument('--model', choices=list(MODELS), default='b16')
    opt = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    ev = opt.eval_datasets or opt.datasets
    model, _, preprocess = open_clip.create_model_and_transforms(MODELS[opt.model], pretrained='openai', cache_dir=CACHE)
    tokenizer = open_clip.get_tokenizer(MODELS[opt.model])
    model = model.to(DEV).eval().float()
    cloader = calib_loader(opt.datasets, preprocess, opt.n_eval, opt.n_calib_each, opt.batch)
    t_log(f'calibration pool: {len(cloader.dataset)} images')

    Ts, loaders, F_bs, L_bs, tgs, accbs = {}, {}, {}, {}, {}, {}
    for name, classes, templates in CONFIGS:
        if name not in ev:
            continue
        Ts[name] = encode_text_prototypes(model, tokenizer, classes, templates)
        loaders[name] = DataLoader(load_dataset(name, preprocess, opt.n_eval), batch_size=opt.batch, shuffle=False,
                                   num_workers=2, pin_memory=True)
        F_bs[name], L_bs[name], tgs[name] = forward_features(model.visual, Ts[name], loaders[name])
        accbs[name] = (L_bs[name].argmax(1) == tgs[name]).mean()
        t_log(f'{name} FP acc={accbs[name] * 100:.2f}%  N={len(tgs[name])}')

    for rk in opt.recipes:
        todo = [n for n in ev if not os.path.exists(os.path.join(OUT, f'clip_{opt.model}_{n}_mo_{rk}.npz'))]
        if not todo:
            continue
        v = copy.deepcopy(model.visual).eval()

        def forward_loop(m):
            for x, _ in cloader:
                m(x.to(DEV))
        v = mtq.quantize(v, getattr(mtq, RECIPES[rk]), forward_loop)    # calibration is forward-only (no autograd)
        v.eval(); t_log(f'=== ModelOpt {RECIPES[rk]} applied ===')
        for name in todo:
            F_q, L_q, _ = forward_features(v, Ts[name], loaders[name])
            q_preds = L_q.argmax(1); tg = tgs[name]; bp = L_bs[name].argmax(1)
            flips = bp != q_preds; acc_q = (q_preds == tg).mean()
            print(f'{opt.model}/{name}/mo_{rk}: acc_b={accbs[name] * 100:.2f} acc_q={acc_q * 100:.2f} D={100 * (acc_q - accbs[name]):+.2f}pp '
                  f'flips={int(flips.sum())} IC={int((flips & (q_preds == tg)).sum())} CI={int((flips & (bp == tg)).sum())}', flush=True)
            np.savez_compressed(os.path.join(OUT, f'clip_{opt.model}_{name}_mo_{rk}.npz'),
                                F_b=F_bs[name].astype(np.float32), F_q=F_q.astype(np.float32),
                                L_b=L_bs[name].astype(np.float32), L_q=L_q.astype(np.float32),
                                b_preds=bp.astype(np.int64), q_preds=q_preds.astype(np.int64), targets=tg.astype(np.int64),
                                text_emb=Ts[name].cpu().numpy().astype(np.float32))
        del v; torch.cuda.empty_cache()
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
