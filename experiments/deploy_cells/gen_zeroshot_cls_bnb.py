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

"""the zero-shot classification cells (gen_zeroshot_cls.py: tasks, prompts, label-word heads, pools,
readout) with bnb-INT8 W8 as the quantizer (the deployment quantizer of Table 4's gen-VLM row): the FP16 pass as in gen_zeroshot_cls.py, then
the model reloaded with BitsAndBytesConfig(load_in_8bit=True) (real INT8 inference, no QAT; lm_head stays fp16, so the
label-word head is the same) and the same readout.  Writes zsbnb_<model>_<task>_bnb8.npz in the schema of gen_zeroshot_cls.py.
Usage: MODEL=qwenvl3b|llava7b TASK=cifar10|eurosat OUT_DIR=.. python run_patched.py experiments/deploy_cells/gen_zeroshot_cls_bnb.py"""
import gc, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_zeroshot_cls as G                                   # noqa: E402  (module-level setup reads MODEL / TASK)
from zeroshot_labels import MEAN_HEAD, first_ids, name_ids  # noqa: E402

OUT_NPZ = os.path.join(os.environ['OUT_DIR'], f'zsbnb_{G.MODEL}_{G.TASK}_bnb8.npz')


def load_bnb():
    from transformers import BitsAndBytesConfig
    cfg = BitsAndBytesConfig(load_in_8bit=True)
    if G.MODEL == 'qwenvl3b':
        from transformers import Qwen2_5_VLForConditionalGeneration as M
    else:
        from transformers import LlavaForConditionalGeneration as M
    return M.from_pretrained(G.MODELS[G.MODEL], quantization_config=cfg, dtype=torch.float16, device_map={'': G.DEVICE}).eval()


def main():
    if os.path.exists(OUT_NPZ):
        print('[cached]', OUT_NPZ); return
    items = G.load_task(); y = np.array([lab for _, lab in items], dtype=np.int64)
    model, proc, tok = G.load_model(); ids = name_ids(tok, G.WORDS) if G.TASK in MEAN_HEAD else first_ids(tok, G.WORDS)
    print(f'{G.MODEL} {G.TASK}: N={len(items)} classes={len(G.WORDS)}', flush=True)
    F_b, L_b = G.eval_pass(model, proc, tok, items, ids, 'FP16'); b = L_b.argmax(1)
    print(f'  FP16 acc {100 * (b == y).mean():.2f}%', flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    model = load_bnb()
    F_q, L_q = G.eval_pass(model, proc, tok, items, ids, 'bnb-INT8'); q = L_q.argmax(1); flip = b != q
    print(f'  bnb-INT8 acc {100 * (q == y).mean():.2f}%  dAcc {100 * ((q == y).mean() - (b == y).mean()):+.2f}pp  flips {int(flip.sum())}  '
          f'IC {int((flip & (q == y)).sum())}  CI {int((flip & (b == y)).sum())}', flush=True)
    os.makedirs(os.environ['OUT_DIR'], exist_ok=True)
    np.savez_compressed(OUT_NPZ, targets=y, b_preds=b, q_preds=q, L_b=L_b, L_q=L_q, F_b=F_b, F_q=F_q,
                        label_words=np.array(G.WORDS), label_ids=np.array(ids, dtype=object))
    print('  wrote', OUT_NPZ)


if __name__ == '__main__':
    main()
