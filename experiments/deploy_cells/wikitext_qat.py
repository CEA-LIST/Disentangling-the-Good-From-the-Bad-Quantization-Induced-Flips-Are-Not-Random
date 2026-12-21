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

"""The paper's LLM QAT (App. K, "LLM PTQ and QAT"): the fake-quantized model is fine-tuned for 100 steps with plain next-token
cross-entropy on wikitext-2, without distillation and without task data.  This is the QAT block of
src/gen_llm_triviaqa_qat_matched_llama.py, unchanged (100 steps, lr 1e-6, batch 1 x 4 accumulation, 256-token chunks of
wikitext-2-raw-v1 train, paged AdamW-8bit, 5-step warm-up then cosine, gradient clip 1.0, fp16 autocast with fp32 master
weights, gradient checkpointing), factored out so the generators whose original version stopped at PTQ (ARC, OK-VQA, AI2D:
"PTQ-only, at this size we can't fit fp32 trainable weights" on a 24 GB card) can run it on an 80 GB card.
Only the weights of the fake-quantized linears train; everything else is frozen.
qat(model, tok, fq_cls, device, lm=None): lm = the causal-LM module that takes input_ids and returns .logits (the language
model of a VLM; default model)."""
import math, time
import numpy as np
import torch
import torch.nn.functional as F

QAT_STEPS = int(__import__('os').environ.get('QAT_STEPS', 100))
QAT_LR = 1e-6
QAT_BATCH = 1
QAT_GA = 4
QAT_SEQ = 256
GRAD_CLIP = 1.0


def build_lm_chunks(tok, texts, seq_len=QAT_SEQ, n_chunks=2000):
    big = "\n\n".join(t for t in texts if t and t.strip())
    ids = tok(big, add_special_tokens=False).input_ids
    chunks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        chunks.append(ids[i:i + seq_len])
        if len(chunks) >= n_chunks:
            break
    return chunks


def qat(model, tok, fq_cls, device, lm=None):
    lm = lm if lm is not None else model
    print(f"[*] QAT: {QAT_STEPS} steps  LR={QAT_LR}  batch={QAT_BATCH}  ga={QAT_GA}  seq={QAT_SEQ}")
    print(f"    corpus: wikitext-2-raw-v1 train  loss: pure CE next-token (NO distillation)")
    import datasets                    # resolved at call time (run_patched.py serves hub ids from local snapshots)
    ds_train = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    chunks = build_lm_chunks(tok, ds_train['text'], seq_len=QAT_SEQ, n_chunks=2000)
    print(f"    LM chunks built: {len(chunks)} x {QAT_SEQ} tok")

    for p in model.parameters(): p.requires_grad_(False)
    qat_params = []
    for m in model.modules():
        if isinstance(m, fq_cls):
            m.weight.requires_grad_(True)
            qat_params.append(m.weight)
    print(f"    trainable param tensors: {len(qat_params)}")
    for p in qat_params:
        p.data = p.data.float()
    torch.cuda.empty_cache()

    if hasattr(lm, 'gradient_checkpointing_enable'):
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if hasattr(lm, 'config'):
            lm.config.use_cache = False
        print(f"    gradient checkpointing enabled")

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(qat_params, lr=QAT_LR, betas=(0.9, 0.95), weight_decay=0.0)
        print(f"    using bnb.PagedAdamW8bit")
    except Exception as e:
        print(f"    bnb unavailable ({e}); falling back to torch AdamW")
        opt = torch.optim.AdamW(qat_params, lr=QAT_LR, betas=(0.9, 0.95), weight_decay=0.0)

    warmup = max(5, QAT_STEPS // 20)

    def lr_at(step):
        if step < warmup: return step / max(1, warmup)
        prog = (step - warmup) / max(1, QAT_STEPS - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler('cuda')

    model.eval()
    rng = np.random.default_rng(0)
    losses = []
    t0 = time.time()
    for step in range(QAT_STEPS):
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        for ga in range(QAT_GA):
            idx = rng.integers(0, len(chunks), QAT_BATCH)
            inp = torch.tensor([chunks[i] for i in idx], dtype=torch.long, device=device)
            with torch.amp.autocast('cuda', dtype=torch.float16):
                logits = lm(input_ids=inp).logits.float()
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1), reduction='mean')
            scaler.scale(ce / QAT_GA).backward()
            ce_acc += float(ce.detach().cpu()) / QAT_GA
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(qat_params, GRAD_CLIP)
        scaler.step(opt); scaler.update(); sched.step()
        losses.append(ce_acc)
        if step % 10 == 0 or step == QAT_STEPS - 1:
            print(f"  step {step:3d}  CE={ce_acc:.4f}  lr={opt.param_groups[0]['lr']:.2e}  elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"  QAT done in {time.time() - t0:.1f}s")

    for p in qat_params:
        p.data = p.data.half()
        p.requires_grad_(False)
    if hasattr(lm, 'gradient_checkpointing_disable'):
        lm.gradient_checkpointing_disable()
        if hasattr(lm, 'config'):
            lm.config.use_cache = True
    model.eval()
    del opt
    torch.cuda.empty_cache()
    return np.array(losses, dtype=np.float32)
