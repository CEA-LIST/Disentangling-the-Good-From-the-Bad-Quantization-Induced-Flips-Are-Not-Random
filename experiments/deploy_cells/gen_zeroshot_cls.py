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

"""LLM / generative-VLM cells as zero-shot classification over a fixed set of label words.  The readout is the analogue of CLIP's zero-shot head: one fixed class set per task, each class read through the
lm_head row of the first token of its label word (zeroshot_labels.py), so a class means the same thing on every input.
MODEL=qwen15b | llama3b (TASK = agnews, dbpedia, sst2) or MODEL=qwenvl3b | llava7b (TASK = cifar10, eurosat).
Pool: every labelled item of every split, shuffled (seed 42), first N_MAX (20,000); texts cut to their first 1,000 characters;
images resized to 224 x 224 (the CLIP grid's input size; the LLaVA processor then resizes to 336).
Quantization: the W8 per-channel / A8 per-token dynamic fake quantization of the decoder linears of the existing generators
(lm_head, embeddings, norms and the vision tower / projector stay fp16) + the paper's 100-step wikitext-2 QAT (wikitext_qat.qat).
Readout at the answer position (last prompt token): h = last-layer hidden state (post final norm), L = h @ W_label^T in fp32
(W_label = lm_head rows of the label words), prediction = argmax L.  A flip is a change of the predicted label.
Writes zs_<model>_<task>.npz in the schema of src/eval_teaser_recipe.py (targets, b_preds, q_preds, L_b, L_q, F_b, F_q)."""
import os, sys, time, gc
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get('DISFLIPS_SRC', os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wikitext_qat                     # noqa: E402
import datasets                         # noqa: E402  (load_dataset resolved at call time: run_patched.py offline mapping)
from zeroshot_labels import LABELS, MEAN_HEAD, first_ids, name_ids  # noqa: E402

MODELS = {'qwen15b': 'Qwen/Qwen2.5-1.5B-Instruct', 'llama3b': 'unsloth/Llama-3.2-3B-Instruct',
          'qwenvl3b': 'Qwen/Qwen2.5-VL-3B-Instruct', 'llava7b': 'llava-hf/llava-1.5-7b-hf'}
MODEL, TASK = os.environ['MODEL'], os.environ['TASK']
VISION = MODEL in ('qwenvl3b', 'llava7b')
N_MAX = int(os.environ.get('N_MAX', 20000))
BATCH = int(os.environ.get('BATCH', 16))
WB, AB = int(os.environ.get('W_BITS', 8)), int(os.environ.get('A_BITS', 8))
TV = os.environ.get('DISFLIPS_CACHE', os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'torchvision'))
DEVICE = 'cuda:0'
OUT_NPZ = os.path.join(os.environ.get('OUT_DIR', os.path.join(HERE, 'data')), f'zs_{MODEL}_{TASK}.npz')
torch.manual_seed(42); np.random.seed(42)

WORDS = LABELS[TASK]
PROMPT = {
    'agnews': ('Classify the topic of this news article as one of: World, Sports, Business, Science.\n\n'
               'Article: {text}\n\nAnswer with just the topic.'),
    'dbpedia': ('Classify the subject of this encyclopedia entry as one of: ' + ', '.join(LABELS['dbpedia']) + '.\n\n'
                'Entry: {text}\n\nAnswer with just the category.'),
    'sst2': ('Is the sentiment of this movie review positive or negative?\n\nReview: {text}\n\n'
             'Answer with just one word: positive or negative.'),
    'cifar10': 'What is shown in this image? Answer with just one of: ' + ', '.join(LABELS['cifar10']) + '.',
    'eurosat': ('This is a satellite image. What land cover does it show? Answer with just one of: '
                + ', '.join(LABELS['eurosat']) + '.'),
    'stl10': 'What is shown in this image? Answer with just one of: ' + ', '.join(LABELS['stl10']) + '.',
    'cifar100': 'What is shown in this image? Answer with its name.',
    'pets': 'What breed of cat or dog is shown in this image? Answer with its name.',
    'flowers102': 'What type of flower is shown in this image? Answer with its name.',
    'fashionmnist': 'What clothing item is shown in this image? Answer with just one of: ' + ', '.join(LABELS['fashionmnist']) + '.',
}[TASK]


def load_task():
    """-> list of (text or PIL image, label) over every labelled split, shuffled (seed 42), first N_MAX."""
    items = []
    if TASK == 'agnews':
        for sp in ('train', 'test'):
            for ex in datasets.load_dataset('fancyzhx/ag_news', split=sp):
                items.append((ex['text'], int(ex['label'])))
    elif TASK == 'dbpedia':
        for sp in ('train', 'test'):
            for ex in datasets.load_dataset('fancyzhx/dbpedia_14', split=sp):
                items.append((f"{ex['title'].strip()}. {ex['content'].strip()}", int(ex['label'])))
    elif TASK == 'sst2':
        for sp in ('train', 'validation'):              # the test split has no labels
            for ex in datasets.load_dataset('stanfordnlp/sst2', split=sp):
                items.append((ex['sentence'].strip(), int(ex['label'])))
    elif TASK in ('cifar10', 'eurosat', 'stl10', 'cifar100', 'pets', 'flowers102', 'fashionmnist'):
        import torchvision
        if TASK == 'cifar10':
            dss = [torchvision.datasets.CIFAR10(TV, train=t, download=False) for t in (True, False)]
        elif TASK == 'cifar100':
            dss = [torchvision.datasets.CIFAR100(TV, train=t, download=False) for t in (True, False)]
        elif TASK == 'stl10':
            dss = [torchvision.datasets.STL10(TV, split=sp, download=False) for sp in ('train', 'test')]
        elif TASK == 'pets':
            dss = [torchvision.datasets.OxfordIIITPet(TV, split=sp, download=False) for sp in ('trainval', 'test')]
        elif TASK == 'flowers102':
            dss = [torchvision.datasets.Flowers102(TV, split=sp, download=False) for sp in ('train', 'val', 'test')]
        elif TASK == 'fashionmnist':
            dss = [torchvision.datasets.FashionMNIST(TV, train=t, download=False) for t in (True, False)]
        else:
            dss = [torchvision.datasets.EuroSAT(TV, download=False)]
        refs = [(k, i) for k, ds in enumerate(dss) for i in range(len(ds))]
        rng = np.random.default_rng(42); rng.shuffle(refs)
        out = []
        for k, i in refs[:N_MAX]:
            img, lab = dss[k][i]
            out.append((img.convert('RGB').resize((224, 224), resample=3), int(lab)))   # 3 = bicubic
        return out
    else:
        raise ValueError(TASK)
    rng = np.random.default_rng(42); rng.shuffle(items)
    return [(t[:1000], y) for t, y in items[:N_MAX]]


def load_model():
    if MODEL in ('qwen15b', 'llama3b'):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        proc = AutoTokenizer.from_pretrained(MODELS[MODEL]); tok = proc
        model = AutoModelForCausalLM.from_pretrained(MODELS[MODEL], dtype=torch.float16)
    elif MODEL == 'qwenvl3b':
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(MODELS[MODEL]); tok = proc.tokenizer
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODELS[MODEL], dtype=torch.float16)
    else:
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        proc = AutoProcessor.from_pretrained(MODELS[MODEL]); tok = proc.tokenizer
        model = LlavaForConditionalGeneration.from_pretrained(MODELS[MODEL], dtype=torch.float16)
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id
    tok.padding_side = 'left'
    return model.to(DEVICE).eval(), proc, tok


def quantize(model):
    """Fake-quantize the decoder linears with the existing generators' class -> the class (for the QAT)."""
    if MODEL in ('qwen15b', 'llama3b'):
        import gen_llm_arc_matched_llama as A
        fq, root, skip = A.FakeQuantLinear, model.model, ('lm_head', 'embed_tokens', 'norm')
    elif MODEL == 'qwenvl3b':
        import gen_vlm_okvqa_qat_matched as Q
        fq, root = Q.FakeQuantLinear, model
        skip = ('lm_head', 'embed_tokens', 'norm', 'rotary_emb', 'visual', 'vision_tower', 'visual_proj', 'merger', 'patch_embed')
    else:
        import gen_lvlm_llava_ai2d_qat_matched as V
        fq, skip = V.FakeQuantLinear, ('lm_head', 'embed_tokens', 'norm')
        root = next(r for r in (getattr(getattr(model, 'model', None), 'language_model', None),
                                getattr(model, 'language_model', None)) if r is not None)
    n = 0

    def rec(m, prefix=''):
        nonlocal n
        for name, child in list(m.named_children()):
            full = f'{prefix}.{name}' if prefix else name
            if any(s in full for s in skip):
                rec(child, full); continue
            if isinstance(child, torch.nn.Linear):
                setattr(m, name, fq(child, w_bits=WB, a_bits=AB).to(child.weight.device).to(child.weight.dtype)); n += 1
            else:
                rec(child, full)
    rec(root)
    for m in model.modules():
        if hasattr(m, 'mode'): m.mode = 'quantize'
    print(f'  {n} fake-quant linears (W{WB}A{AB})', flush=True)
    return fq


def prompts(proc, tok, batch):
    if MODEL in ('qwen15b', 'llama3b'):
        return [tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(text=x)}], tokenize=False,
                                        add_generation_prompt=True) for x, _ in batch]
    if MODEL == 'qwenvl3b':
        msg = [{'role': 'user', 'content': [{'type': 'image', 'image': None}, {'type': 'text', 'text': PROMPT}]}]
        return [proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)] * len(batch)
    return [f'USER: <image>\n{PROMPT} ASSISTANT:'] * len(batch)        # the LLaVA-1.5 format of the existing generators


@torch.no_grad()
def eval_pass(model, proc, tok, items, ids, tag):
    E = model.get_output_embeddings().weight
    W = (torch.stack([E[i].float().mean(0) for i in ids]) if isinstance(ids[0], list)   # MEAN_HEAD tasks
         else E[ids].float())                                  # (C, D) label-word rows of lm_head
    F_l, L_l, agree = [], [], []
    t0 = time.time()
    for i in range(0, len(items), BATCH):
        batch = items[i:i + BATCH]
        if VISION:
            enc = proc(text=prompts(proc, tok, batch), images=[x for x, _ in batch], return_tensors='pt', padding=True)
        else:
            enc = tok(prompts(proc, tok, batch), return_tensors='pt', padding=True, add_special_tokens=False)
        enc = {k: (v.to(DEVICE, torch.float16) if v.is_floating_point() else v.to(DEVICE)) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1][:, -1, :].float()
        L = h @ W.T
        if not isinstance(ids[0], list):
            agree.append((L.argmax(1) == out.logits[:, -1, ids].float().argmax(1)).cpu().numpy())
        F_l.append(h.cpu().numpy()); L_l.append(L.cpu().numpy())
        if (i // BATCH) % 100 == 0:
            print(f'  {tag}: {i + len(batch)}/{len(items)} [{time.time() - t0:.0f}s]', flush=True)
    F, L = np.concatenate(F_l), np.concatenate(L_l)
    if agree:
        print(f'  {tag}: argmax(h W^T) = argmax(model logits) on {100 * np.concatenate(agree).mean():.2f}% of items', flush=True)
    return F.astype(np.float32), L.astype(np.float32)


def main():
    if os.path.exists(OUT_NPZ):
        print('[cached]', OUT_NPZ); return
    items = load_task()
    y = np.array([lab for _, lab in items], dtype=np.int64)
    model, proc, tok = load_model()
    ids = first_ids(tok, WORDS)
    print(f'{MODEL} {TASK}: N={len(items)}  classes={len(WORDS)}  first tokens={[tok.decode([i]) for i in ids]}', flush=True)
    F_b, L_b = eval_pass(model, proc, tok, items, ids, 'FP16')
    b = L_b.argmax(1); print(f'  FP16 acc {100 * (b == y).mean():.2f}%', flush=True)
    fq = quantize(model)
    wikitext_qat.qat(model, tok, fq, DEVICE)
    F_q, L_q = eval_pass(model, proc, tok, items, ids, f'W{WB}A{AB}')
    q = L_q.argmax(1)
    flip = b != q
    print(f'  W{WB}A{AB} acc {100 * (q == y).mean():.2f}%  dAcc {100 * ((q == y).mean() - (b == y).mean()):+.2f}pp  '
          f'flips {int(flip.sum())}  IC {int((flip & (q == y)).sum())}  CI {int((flip & (b == y)).sum())}', flush=True)
    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, targets=y, b_preds=b, q_preds=q, L_b=L_b, L_q=L_q, F_b=F_b, F_q=F_q,
                        label_words=np.array(WORDS), label_ids=np.array(ids))
    print('  wrote', OUT_NPZ)


if __name__ == '__main__':
    main()
