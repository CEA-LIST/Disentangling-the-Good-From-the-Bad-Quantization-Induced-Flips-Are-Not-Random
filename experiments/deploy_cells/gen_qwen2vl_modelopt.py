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

"""Qwen2-VL-2B-Instruct zero-shot CIFAR-10 under deployment quantizers, on a local 8 GB GPU.  zero-shot classification readout
(prompt listing the label words, first-token label head, h = last-layer hidden state at the answer position, L = h W^T).
FP16 pass once (cached), then per quantizer a fresh model, quantized on the language model only:
  mo_int8sq / mo_int8 / mo_fp8 / mo_int4awq / mo_w4a8awq / mo_nvfp4 : NVIDIA ModelOpt mtq.quantize with INT8_SMOOTHQUANT_CFG /
                                    INT8_DEFAULT_CFG / FP8_DEFAULT_CFG / INT4_AWQ_CFG / W4A8_AWQ_BETA_CFG / NVFP4_DEFAULT_CFG,
                                    calibrated on 512 CIFAR-10 train images (visual tower and lm_head excluded)
  ao_int8dyn                      : torchao Int8DynamicActivationInt8WeightConfig on the language-model linears
  bnb_int8 / bnb_nf4              : transformers BitsAndBytesConfig (8-bit / 4-bit NF4), visual tower kept in fp16
Writes cells_qwen2vl/qwen2vl2b_cifar10_<quant>.npz in the schema of gen_zeroshot_cls.py.
Usage: PYTHONPATH=~/deploy_pkgs python gen_qwen2vl_modelopt.py <quant> [<quant> ...]"""
import os, sys, time
import numpy as np
import torch
import torchvision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from zeroshot_labels import LABELS, first_ids                 # noqa: E402

MID = 'Qwen/Qwen2-VL-2B-Instruct'; DEV = 'cuda:0'
OUT = os.environ.get('OUT_DIR', os.path.join(os.path.dirname(HERE), 'cells_qwen2vl')); os.makedirs(OUT, exist_ok=True)
TV = os.environ.get('TV_ROOT', os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'torchvision'))
BATCH = int(os.environ.get('BATCH', 32)); NCAL = 512
WORDS = LABELS['cifar10']
PROMPT = 'What is shown in this image? Answer with just one of: ' + ', '.join(WORDS) + '.'
torch.manual_seed(42); np.random.seed(42)


def items(train=False, n=None):
    ds = torchvision.datasets.CIFAR10(TV, train=train, download=True)
    idx = range(len(ds)) if n is None else np.random.default_rng(0).choice(len(ds), n, replace=False)
    return [(ds[i][0].convert('RGB').resize((224, 224), resample=3), int(ds[i][1])) for i in idx]


def load(quant=None):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, BitsAndBytesConfig
    kw = dict(dtype=torch.float16, device_map={'': DEV}, low_cpu_mem_usage=True)
    if quant == 'bnb_int8':
        kw['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=['visual', 'lm_head'])
    elif quant == 'bnb_nf4':
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16,
                                                        llm_int8_skip_modules=['visual', 'lm_head'])
    model = Qwen2VLForConditionalGeneration.from_pretrained(MID, **kw).eval()
    proc = AutoProcessor.from_pretrained(MID); proc.tokenizer.padding_side = 'left'
    return model, proc


def enc(proc, batch):
    msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    e = proc(text=[txt] * len(batch), images=[im for im, _ in batch], return_tensors='pt', padding=True)
    return {k: (v.to(DEV, torch.float16) if v.is_floating_point() else v.to(DEV)) for k, v in e.items()}


@torch.no_grad()
def run(model, proc, data, ids, tag):
    W = model.get_output_embeddings().weight[ids].float(); F, L = [], []; t0 = time.time()
    for i in range(0, len(data), BATCH):
        h = model(**enc(proc, data[i:i + BATCH]), output_hidden_states=True).hidden_states[-1][:, -1, :].float()
        F.append(h.cpu().numpy()); L.append((h @ W.T).cpu().numpy())
        if (i // BATCH) % 50 == 0: print(f'  {tag}: {i + BATCH}/{len(data)} [{time.time() - t0:.0f}s]', flush=True)
    return np.concatenate(F).astype(np.float32), np.concatenate(L).astype(np.float32)


def lm_filter(name):
    return 'visual' not in name and 'lm_head' not in name


def quantize(model, proc, quant, cal):
    if quant.startswith('mo_'):
        import copy
        import modelopt.torch.quantization as mtq
        cfg = copy.deepcopy({'mo_int8sq': mtq.INT8_SMOOTHQUANT_CFG, 'mo_int8': mtq.INT8_DEFAULT_CFG, 'mo_fp8': mtq.FP8_DEFAULT_CFG,
                             'mo_int4awq': mtq.INT4_AWQ_CFG, 'mo_w4a8awq': mtq.W4A8_AWQ_BETA_CFG, 'mo_nvfp4': mtq.NVFP4_DEFAULT_CFG,
                             'mo_int8wo': mtq.INT8_WEIGHT_ONLY_CFG, 'mo_int4wo': mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG,
                             'mo_fp8pcpt': mtq.FP8_PER_CHANNEL_PER_TOKEN_CFG, 'mo_mxfp8': mtq.MXFP8_DEFAULT_CFG,
                             'mo_mxint8': mtq.MXINT8_DEFAULT_CFG, 'mo_mxfp4': mtq.MXFP4_DEFAULT_CFG}[quant])
        cfg['quant_cfg'] += [{'quantizer_name': '*visual*', 'enable': False}, {'quantizer_name': '*lm_head*', 'enable': False}]  # ModelOpt 0.47 list format

        def loop(m):
            with torch.no_grad():
                for i in range(0, len(cal), BATCH):
                    m(**enc(proc, cal[i:i + BATCH]))
        return mtq.quantize(model, cfg, forward_loop=loop)
    if quant == 'ao_int8dyn':
        from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
        quantize_(model, Int8DynamicActivationInt8WeightConfig(), filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear) and lm_filter(fqn))
        return model
    return model                                      # bnb: quantized at load


def main(quants):
    test = items(False); y = np.array([c for _, c in test], dtype=np.int64)
    fp = os.path.join(OUT, 'fp16_cache.npz')
    if os.path.exists(fp):
        z = np.load(fp); F_b, L_b, ids = z['F_b'], z['L_b'], list(z['ids'])
    else:
        model, proc = load(); ids = first_ids(proc.tokenizer, WORDS)
        F_b, L_b = run(model, proc, test, ids, 'FP16'); np.savez(fp, F_b=F_b, L_b=L_b, ids=np.array(ids))
        del model; torch.cuda.empty_cache()
    b = L_b.argmax(1); print(f'FP16 acc {100 * (b == y).mean():.2f}%', flush=True)
    cal = items(True, NCAL)
    for q in quants:
        out = os.path.join(OUT, f'qwen2vl2b_cifar10_{q}.npz')
        if os.path.exists(out): print('[cached]', out); continue
        model, proc = load(q if q.startswith('bnb') else None)
        model = quantize(model, proc, q, cal)
        F_q, L_q = run(model, proc, test, ids, q); qp = L_q.argmax(1); fl = b != qp
        print(f'{q}: acc {100 * (qp == y).mean():.2f}%  dAcc {100 * ((qp == y).mean() - (b == y).mean()):+.2f}pp  flips {int(fl.sum())}  '
              f'IC {int((fl & (qp == y)).sum())}  CI {int((fl & (b == y)).sum())}', flush=True)
        np.savez_compressed(out, targets=y, b_preds=b, q_preds=qp, L_b=L_b, L_q=L_q, F_b=F_b, F_q=F_q,
                            label_words=np.array(WORDS), label_ids=np.array(ids))
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    main(sys.argv[1:])
