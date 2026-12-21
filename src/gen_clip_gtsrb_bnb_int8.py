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

"""CLIP-L/14 + CLIP-B/16 / GTSRB bnb-INT8 zero-shot.

GTSRB = 43 traffic-sign classes. Uses tanganke/gtsrb HF dataset (clean image/label).
"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_patch  # noqa
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor, BitsAndBytesConfig
from datasets import load_dataset
from PIL import Image

torch.manual_seed(42); np.random.seed(42)
DEVICE = 'cuda:0'
DATA_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
BATCH = int(os.environ.get('BATCH', '32'))

GTSRB_CLASSES = [  # 43 GTSRB sign names (German Traffic Sign Recognition Benchmark)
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
    'white circle with gray strike bar indicating no passing for cars has ended',
    'white circle with gray strike bar indicating no passing for trucks has ended',
]


def text_features(model, proc, classes, prompt='a centered photo of a traffic sign: {}'):
    prompts = [prompt.format(c) for c in classes]
    tok = proc.tokenizer(prompts, padding=True, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        out = model.text_model(**tok)
        pooled = out[1] if isinstance(out, tuple) else out.pooler_output
        tf = model.text_projection(pooled).float().cpu()
    return tf / (tf.norm(dim=-1, keepdim=True) + 1e-8)


@torch.no_grad()
def eval_full(model, loader, text_feats, logit_scale, n_val, tag=''):
    model.eval()
    F_all, L_all, T_all = [], [], []
    n = 0; t0 = time.time()
    text_feats_dev = text_feats.to(DEVICE).half()
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        vout = model.vision_model(pixel_values=x)
        pooled = vout[1] if isinstance(vout, tuple) else vout.pooler_output
        ifeat = model.visual_projection(pooled)
        ifeat_n = ifeat / (ifeat.norm(dim=-1, keepdim=True) + 1e-8)
        logits = (ifeat_n @ text_feats_dev.T) * logit_scale
        F_all.append(ifeat.float().cpu().numpy())
        L_all.append(logits.float().cpu().numpy()); T_all.append(y.numpy())
        n += x.shape[0]
        if n >= n_val: break
    return (np.concatenate(F_all)[:n_val], np.concatenate(L_all)[:n_val],
            np.concatenate(T_all)[:n_val])


def make_loader(ds, proc):
    def collate(batch):
        imgs = []; ys = []
        for ex in batch:
            img = ex['image']
            if hasattr(img, 'convert') and img.mode != 'RGB': img = img.convert('RGB')
            imgs.append(img); ys.append(int(ex['label']))
        px = proc(images=imgs, return_tensors='pt')['pixel_values']
        return px, torch.tensor(ys, dtype=torch.long)
    return DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4, collate_fn=collate)


def run(model_id, out_name):
    out_path = os.path.join(DATA_OUT, out_name)
    if os.path.exists(out_path) and os.environ.get('OVERWRITE', '0') != '1':
        print(f'[cached] {out_path}'); return
    print(f'\n=== {model_id} | tanganke/gtsrb', flush=True)
    ds = load_dataset('tanganke/gtsrb', split='test')
    n_val = len(ds)
    print(f'  ds N={n_val}  C={len(GTSRB_CLASSES)}', flush=True)
    proc = CLIPProcessor.from_pretrained(model_id)

    print(f'[*] FP16 teacher', flush=True)
    t_model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float16).to(DEVICE).eval()
    logit_scale = float(t_model.logit_scale.exp())
    tf_t = text_features(t_model, proc, GTSRB_CLASSES)
    loader = make_loader(ds, proc)
    t0 = time.time()
    Fb, Lb, T = eval_full(t_model, loader, tf_t, logit_scale, n_val, tag='FP16')
    b_preds = Lb.argmax(1); fp_acc = float((b_preds == T).mean())
    print(f'  teacher acc = {fp_acc:.4f}  [{time.time()-t0:.1f}s]', flush=True)
    del t_model; torch.cuda.empty_cache()

    print(f'[*] bnb-INT8 student', flush=True)
    bnb = BitsAndBytesConfig(load_in_8bit=True,
        llm_int8_skip_modules=['visual_projection', 'text_projection', 'logit_scale'])
    s_model = CLIPModel.from_pretrained(model_id, quantization_config=bnb,
        torch_dtype=torch.float16, device_map={'': DEVICE}).eval()
    logit_scale_s = float(s_model.logit_scale.exp())
    tf_s = text_features(s_model, proc, GTSRB_CLASSES)
    loader2 = make_loader(ds, proc)
    t0 = time.time()
    Fq, Lq, _ = eval_full(s_model, loader2, tf_s, logit_scale_s, n_val, tag='INT8')
    q_preds = Lq.argmax(1); q_acc = float((q_preds == T).mean())
    print(f'  INT8 acc = {q_acc:.4f}  Δ={(q_acc-fp_acc)*100:+.2f}pp  [{time.time()-t0:.1f}s]', flush=True)
    del s_model; torch.cuda.empty_cache()

    flip = b_preds != q_preds
    IC = flip & (q_preds == T) & (b_preds != T); CI = flip & (b_preds == T) & (q_preds != T)
    print(f'  flips={int(flip.sum())} IC={int(IC.sum())} CI={int(CI.sum())}', flush=True)
    np.savez_compressed(out_path,
        targets=T.astype(np.int64), b_preds=b_preds.astype(np.int64), q_preds=q_preds.astype(np.int64),
        F_b=Fb.astype(np.float32), F_q=Fq.astype(np.float32),
        L_b=Lb.astype(np.float32), L_q=Lq.astype(np.float32))
    print(f'  wrote {out_path}', flush=True)


def main():
    for m, n in [('openai/clip-vit-base-patch16','clip_b16_bnb_int8_gtsrb.npz'),
                 ('openai/clip-vit-large-patch14','clip_l14_bnb_int8_gtsrb.npz')]:
        try: run(m, n)
        except Exception as e:
            print(f'  CELL FAIL {m}: {type(e).__name__}: {e}', flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
