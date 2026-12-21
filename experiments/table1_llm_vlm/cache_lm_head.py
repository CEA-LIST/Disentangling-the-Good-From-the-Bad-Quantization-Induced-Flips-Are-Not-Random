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

"""Cache lm_head weight + final RMSNorm parameters for downstream teaser recon.

Used by eval_teaser_recipe_open.py to project K-rank-reconstructed last-layer hidden
states through the model's classifier head — same head the model used for the saved
s_hidden → first-token logits.
"""
import os, sys, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM


# kind: 'causal' = AutoModelForCausalLM; 'qwen25vl' = Qwen2_5_VLForConditionalGeneration;
# 'remote' = AutoModelForCausalLM with trust_remote_code=True; 'llava15' = LlavaForConditionalGeneration
CACHES = {
    'llama3b':       ('unsloth/Llama-3.2-3B-Instruct',  'llama3b_lm_head_norm.npz',     'causal'),
    'qwen25_1p5b':   ('Qwen/Qwen2.5-1.5B-Instruct',     'qwen25_1p5b_lm_head_norm.npz', 'causal'),
    'qwen25_1p5b_base': ('Qwen/Qwen2.5-1.5B',          'qwen25_1p5b_base_lm_head_norm.npz', 'causal'),   # TriviaQA cell
    'qwen25vl_3b':   ('Qwen/Qwen2.5-VL-3B-Instruct',    'qwen25vl_3b_lm_head_norm.npz', 'qwen25vl'),
    'openvla_7b':    ('openvla/openvla-7b',             'openvla_7b_lm_head_norm.npz',  'remote'),
    'llava15_7b':    ('llava-hf/llava-1.5-7b-hf',       'llava15_7b_lm_head_norm.npz',  'llava15'),
}

CACHE_DIR = os.environ.get('LM_HEAD_CACHE', 'lm_head_cache')


def grab_head_norm(model):
    """Walk common HF model layouts. Returns (W_lm_head [V,D], gamma [D], eps)."""
    # find lm_head
    if hasattr(model, 'lm_head') and isinstance(model.lm_head, torch.nn.Linear):
        W = model.lm_head.weight.detach().cpu().float().numpy()
    elif hasattr(model, 'language_model') and hasattr(model.language_model, 'lm_head'):
        W = model.language_model.lm_head.weight.detach().cpu().float().numpy()
    else:
        raise RuntimeError("could not locate lm_head")
    # find final norm
    norm_mod = None
    for path in ['model.norm', 'model.final_layer_norm', 'language_model.model.norm',
                 'language_model.norm']:
        cur = model
        try:
            for p in path.split('.'):
                cur = getattr(cur, p)
            norm_mod = cur; break
        except AttributeError:
            continue
    if norm_mod is None:
        # last resort: walk
        for n, m in model.named_modules():
            if n.endswith('.norm') and hasattr(m, 'weight') and len(m.weight.shape) == 1:
                norm_mod = m; break
    if norm_mod is None:
        raise RuntimeError("could not locate final norm")
    gamma = norm_mod.weight.detach().cpu().float().numpy()
    eps = float(getattr(norm_mod, 'variance_epsilon', getattr(norm_mod, 'eps', 1e-6)))
    return W, gamma, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=list(CACHES.keys()) + ['all'])
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    keys = list(CACHES.keys()) if args.which == 'all' else [args.which]
    for k in keys:
        model_id, fname, kind = CACHES[k]
        out = os.path.join(CACHE_DIR, fname)
        if os.path.exists(out):
            print(f'  {k}: already cached at {out}'); continue
        print(f'  {k}: loading {model_id} (kind={kind}) ...')
        if kind == 'qwen25vl':
            from transformers import Qwen2_5_VLForConditionalGeneration
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16, device_map='cpu')
        elif kind == 'llava15':
            from transformers import LlavaForConditionalGeneration
            model = LlavaForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16, device_map='cpu')
        elif kind == 'remote':
            from transformers import AutoModelForVision2Seq
            model = AutoModelForVision2Seq.from_pretrained(
                model_id, dtype=torch.float16, device_map='cpu',
                trust_remote_code=True, attn_implementation='eager',
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map='cpu')
        W, g, eps = grab_head_norm(model)
        del model
        print(f'    lm_head: {W.shape}  norm gamma: {g.shape}  eps={eps}')
        np.savez_compressed(out, lm_head=W.astype(np.float16), norm_gamma=g.astype(np.float32), norm_eps=eps)
        print(f'    wrote {out}  size={os.path.getsize(out)/1e6:.1f}MB')


if __name__ == '__main__':
    main()
