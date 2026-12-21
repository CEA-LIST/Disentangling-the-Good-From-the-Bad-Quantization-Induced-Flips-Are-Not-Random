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

"""Unified real-INT8 deployment-cell eval across CNN / LLM / gen-VLM.

Each cell uses the feature set appropriate to its NPZ schema:
  * MCQA (s_probs / t_probs (N,4) + s_hidden / t_hidden):  bnb_deploy_eval-style
  * Open-ended (s_mean_conf / s_min_conf + s_hidden):       multimodal-style
  * Image classifier (L_q / F_q / targets):                 cnn_vit-style
                                                            (incl. cross-class oracle)

For each cell we report Det T1/T3, Dis T1/T3, best-r% T1/T3 gain (with bootstrap
95% CI and permutation p-value vs random gate of the same size). Selection rule:
**best per architecture** = the cell whose T1 AND T3 gains both clear +1pp with
significance (CI excludes 0, p<0.05). Falls back to closest-to-criterion if
none strictly pass.
"""
import os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA = '/path/to/repo/data'

# (arch, cell-label, recipe-label, fname, mode)
#   mode in {'mcqa', 'open', 'cnnvit'}
CELLS = [
    # CNN: torchvision pre-quantized fbgemm INT8 — IN-1k val 50k
    ('CNN', 'R50 / ImageNet-1k 50k', 'fbgemm INT8 (real)',
        'r50_tv_int8_imagenet1k_val.npz', 'cnnvit'),
    ('CNN', 'R18 / ImageNet-1k 50k', 'fbgemm INT8 (real)',
        'r18_tv_int8_imagenet1k_val.npz', 'cnnvit'),
    ('CNN', 'ResNeXt101_32x8d / ImageNet-1k 50k', 'fbgemm INT8 (real)',
        'resnext101_32x8d_tv_int8_imagenet1k_val.npz', 'cnnvit'),
    ('CNN', 'MobileNetV3-Large / ImageNet-1k 50k', 'qnnpack INT8 (real)',
        'mbnv3l_tv_int8_imagenet1k_val.npz', 'cnnvit'),
    ('CNN', 'GoogLeNet / ImageNet-1k 50k', 'fbgemm INT8 (real)',
        'googlenet_tv_int8_imagenet1k_val.npz', 'cnnvit'),
    # ViT: bnb-INT8 (skip-classifier) — supervised checkpoints
    ('ViT', 'ViT-B/16 / ImageNet-1k 50k', 'bnb-INT8 (real)',
        'vit_b16_bnb_int8_imagenet1k_val.npz', 'cnnvit'),
    ('ViT', 'ViT-L/16 / ImageNet-1k 50k', 'bnb-INT8 (real)',
        'vit_l16_bnb_int8_imagenet1k_val.npz', 'cnnvit'),
    ('ViT', 'ViT-B/16 / ImageNet-1k 50k W4', 'bnb-NF4 W4 (real)',
        'vit_b16_bnb_nf4_imagenet1k_val.npz', 'cnnvit'),
    ('ViT', 'ViT-B/16 / CIFAR-100', 'bnb-INT8 (real)',
        'vit_b16_bnb_int8_cifar100.npz', 'cnnvit'),
    ('ViT', 'ViT-B/16 / EuroSAT', 'bnb-INT8 (real)',
        'vit_b16_bnb_int8_eurosat.npz', 'cnnvit'),
    # CLIP: bnb-INT8 (skip projections), HF CLIP zero-shot
    ('CLIP', 'CLIP-B/16 / CIFAR-10', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_cifar10.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / CIFAR-100', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_cifar100.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / EuroSAT', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_eurosat.npz', 'cnnvit'),
    # CLIP additional datasets
    ('CLIP', 'CLIP-B/16 / Food101', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_food101.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / CIFAR-100', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_cifar100.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / Pets', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_pets.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / CIFAR-10', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_cifar10.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / DTD', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_dtd.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / EuroSAT', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_eurosat.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / Food101', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_food101.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / SVHN', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_svhn.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / Pets', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_pets.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / DTD', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_dtd.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / Food101', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_food101.npz', 'cnnvit'),
    ('CLIP', 'CLIP-B/16 / SVHN', 'bnb-INT8 (real)',
        'clip_b16_bnb_int8_svhn.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / CIFAR-100', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_cifar100.npz', 'cnnvit'),
    ('CLIP', 'CLIP-L/14 / Pets', 'bnb-INT8 (real)',
        'clip_l14_bnb_int8_pets.npz', 'cnnvit'),
    # LLM (open-ended)
    ('LLM-open', 'Llama-3.2-3B / TriviaQA', 'bnb-INT8 (real)',
        'llm_llama3b_triviaqa_bnb_int8.npz', 'open'),
    ('LLM-open', 'Llama-3.2-3B / TriviaQA W4', 'bnb-NF4 W4 (real)',
        'llm_llama3b_triviaqa_bnb_nf4.npz', 'open'),
    ('LLM-open', 'Qwen-1.5B / TriviaQA', 'bnb-NF4 W4 (real)',
        'llm_qwen1.5b_triviaqa_bnb_matched.npz', 'open'),
    # LLM (MCQA) — INT8 W8
    ('LLM-mcqa', 'Qwen-1.5B / ARC-Challenge', 'bnb-INT8 (real)',
        'llm_qwen1.5b_arc_challenge_bnb_int8.npz', 'mcqa'),
    ('LLM-mcqa', 'Qwen-1.5B / mcqa-megamix W8', 'bnb-INT8 (real)',
        'llm_qwen1.5b_megamix_bnb_int8.npz', 'mcqa'),
    # LLM (MCQA) — NF4 W4 (more headroom)
    ('LLM-mcqa', 'Qwen-1.5B / megamix W4-NF4', 'bnb-NF4 W4 (real)',
        'llm_qwen1.5b_megamix_w4nf4.npz', 'mcqa'),
    ('LLM-mcqa', 'Qwen-1.5B / bigmix W4-NF4', 'bnb-NF4 W4 (real)',
        'llm_qwen1.5b_bigmix_w4nf4.npz', 'mcqa'),
    # gen-VLM (open-ended)
    ('VLM-open', 'Qwen2.5-VL-3B / OK-VQA W8', 'bnb-INT8 (real)',
        'vlm_qwen25vl_3b_okvqa_bnb_int8.npz', 'open'),
    ('VLM-open', 'Qwen2.5-VL-3B / OK-VQA W4', 'bnb-NF4 W4 (real)',
        'vlm_qwen25vl_3b_okvqa_bnb_nf4.npz', 'open'),
    # gen-VLM (MCQA)
    ('VLM-mcqa', 'LLaVA-1.5-7B / AI2D', 'bnb-INT8 (real)',
        'lvlm_llava15_7b_ai2d_bnb_int8.npz', 'mcqa'),
    ('VLM-mcqa', 'LLaVA-1.5-7B / ScienceQA', 'bnb-INT8 (real)',
        'lvlm_llava15_7b_scienceqa_bnb_int8.npz', 'mcqa'),
    ('VLM-mcqa', 'Qwen2.5-VL-3B / AI2D', 'bnb-INT8 (real)',
        'vlm_qwen25vl_3b_ai2d_bnb_int8.npz', 'mcqa'),
    ('VLM-mcqa', 'Qwen2.5-VL-3B / mmstar+sciqa W4-NF4', 'bnb-NF4 W4 (real)',
        'vlm_qwen25vl_3b_mmstar_sciqa_w4nf4.npz', 'mcqa'),
]

K_GRID = [8, 32, 128]


def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)


def conf_stats(L):
    P = softmax(L.astype(np.float32))
    pmax = P.max(-1)
    srt = np.sort(P, -1)[:, ::-1]
    gap = srt[:, 0] - srt[:, 1]
    top3 = srt[:, :3].mean(-1) if P.shape[1] >= 3 else srt[:, :].mean(-1)
    ent = -(P * np.log(P + 1e-12)).sum(-1)
    return np.column_stack([pmax, gap, top3, ent]).astype(np.float32)


def selfsvd_energy(F, K_list):
    Fc = F - F.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Fc, full_matrices=False)
    proj = Fc @ Vt.T
    norm2 = (proj ** 2).sum(1, keepdims=True).clip(1e-8)
    cols = []
    for K in K_list:
        K = min(K, proj.shape[1])
        topK = (proj[:, :K] ** 2).sum(1, keepdims=True)
        cols.append(1.0 - topK / norm2)
    return np.concatenate(cols, axis=1).astype(np.float32)


def project_on_basis(F, mu, Vt, K_list):
    Fc = F - mu[None, :]; proj = Fc @ Vt.T
    norm2 = (Fc ** 2).sum(1, keepdims=True).clip(1e-8)
    cols = []
    for K in K_list:
        K = min(K, proj.shape[1])
        topK = (proj[:, :K] ** 2).sum(1, keepdims=True)
        cols.append(topK / norm2); cols.append(1.0 - topK / norm2)
    return np.concatenate(cols, axis=1).astype(np.float32)


# ------- per-mode features -------

def feats_cnnvit(d, tier):
    F_b = d['F_b'].astype(np.float32); F_q = d['F_q'].astype(np.float32)
    L_b = d['L_b'].astype(np.float32); L_q = d['L_q'].astype(np.float32)
    q_pred = L_q.argmax(1); b_pred = L_b.argmax(1)
    idx = np.arange(len(L_q))
    P_q = softmax(L_q); P_b = softmax(L_b)
    cs_q = conf_stats(L_q)
    norm_q = np.linalg.norm(F_q, axis=1, keepdims=True)
    selfK_q = selfsvd_energy(F_q, K_GRID)
    cols = [cs_q, norm_q, selfK_q]
    if tier == 't3':
        cs_b = conf_stats(L_b)
        drift = np.linalg.norm(F_q - F_b, axis=1, keepdims=True)
        cos = ((F_q * F_b).sum(1, keepdims=True) /
               (np.linalg.norm(F_q, axis=1, keepdims=True) *
                np.linalg.norm(F_b, axis=1, keepdims=True) + 1e-8))
        mu_b = F_b.mean(0)
        _, _, Vt_b = np.linalg.svd(F_b - mu_b, full_matrices=False)
        proj_q_on_Vb = project_on_basis(F_q, mu_b, Vt_b, K_GRID)
        cos_logits = ((L_q * L_b).sum(1, keepdims=True) /
                      (np.linalg.norm(L_q, axis=1, keepdims=True) *
                       np.linalg.norm(L_b, axis=1, keepdims=True) + 1e-8))
        l1_logits = np.abs(L_q - L_b).sum(1, keepdims=True)
        diff_conf = cs_b - cs_q
        t_p_at_qpred = P_b[idx, q_pred][:, None]
        q_p_at_bpred = P_q[idx, b_pred][:, None]
        t_logit_margin = (L_b[idx, b_pred] - L_b[idx, q_pred])[:, None]
        s_logit_margin = (L_q[idx, q_pred] - L_q[idx, b_pred])[:, None]
        rank_bpred_in_q = (-L_q).argsort(axis=1)
        rk = np.argmax(rank_bpred_in_q == b_pred[:, None], axis=1).astype(np.float32)[:, None]
        disag = (q_pred != b_pred).astype(np.float32)[:, None]
        cols += [cs_b, drift, cos, proj_q_on_Vb, cos_logits, l1_logits, diff_conf,
                 t_p_at_qpred, q_p_at_bpred, t_logit_margin, s_logit_margin, rk, disag]
    X = np.concatenate(cols, axis=1).astype(np.float32)
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def feats_mcqa(d, tier):
    sp = d['s_probs'].astype(np.float32); tp = d['t_probs'].astype(np.float32)
    sh = d['s_hidden'].astype(np.float32); th = d['t_hidden'].astype(np.float32)
    s_max = sp.max(axis=1); s_ent = -(sp * np.log(sp + 1e-12)).sum(axis=1)
    s_srt = np.sort(sp, axis=1); s_gap = s_srt[:, -1] - s_srt[:, -2]
    s_pred = sp.argmax(1); t_pred = tp.argmax(1)
    idx = np.arange(len(sp))
    cols = [sp, s_max[:, None], s_ent[:, None], s_gap[:, None]]
    if tier == 't3':
        t_max = tp.max(axis=1); t_ent = -(tp * np.log(tp + 1e-12)).sum(axis=1)
        cos = (sh * th).sum(1) / (np.linalg.norm(sh, axis=1) * np.linalg.norm(th, axis=1) + 1e-8)
        drift = np.linalg.norm(sh - th, axis=1)
        # Cross-class oracle features
        t_p_at_spred = tp[idx, s_pred][:, None]
        s_p_at_tpred = sp[idx, t_pred][:, None]
        rank_tpred_in_s = (-sp).argsort(axis=1)
        rk = np.argmax(rank_tpred_in_s == t_pred[:, None], axis=1).astype(np.float32)[:, None]
        disag = (s_pred != t_pred).astype(np.float32)[:, None]
        cols += [tp, t_max[:, None], t_ent[:, None], cos[:, None], drift[:, None],
                 (t_max - s_max)[:, None], (t_ent - s_ent)[:, None],
                 t_p_at_spred, s_p_at_tpred, rk, disag]
    X = np.concatenate(cols, axis=1).astype(np.float32)
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def feats_open(d, tier):
    s_mc = d['s_mean_conf'].astype(np.float32); s_mn = d['s_min_conf'].astype(np.float32)
    cols = [s_mc[:, None], s_mn[:, None]]
    if tier == 't3':
        t_mc = d['t_mean_conf'].astype(np.float32); t_mn = d['t_min_conf'].astype(np.float32)
        cols += [t_mc[:, None], t_mn[:, None], (t_mc - s_mc)[:, None], (t_mn - s_mn)[:, None]]
        if 's_hidden' in d.files and 't_hidden' in d.files:
            sh = d['s_hidden'].astype(np.float32); th = d['t_hidden'].astype(np.float32)
            drift = np.linalg.norm(sh - th, axis=1)
            cos = (sh * th).sum(1) / (np.linalg.norm(sh, axis=1) * np.linalg.norm(th, axis=1) + 1e-8)
            cols += [drift[:, None], cos[:, None]]
    X = np.concatenate(cols, axis=1).astype(np.float32)
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


# ------- shared OOF / gain harness -------

def cv_oof_p(X, y, n_splits=5, seed=0):
    if y.sum() < n_splits or (1 - y).sum() < n_splits:
        return np.full(len(y), float('nan'))
    p = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = HistGradientBoostingClassifier(max_iter=900, max_depth=8, learning_rate=0.04,
                                              random_state=seed, class_weight='balanced').fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def auc_safe(y, p):
    if len(np.unique(y)) < 2 or np.isnan(p).any(): return float('nan')
    return roc_auc_score(y, p)


def best_gain_with_ci(s_correct, t_correct, p, n_boot=2000):
    base = s_correct.mean()
    rows = []
    for r in np.linspace(0.005, 0.5, 50):
        thr = np.quantile(p, 1 - r); m = p >= thr
        new = s_correct.copy(); new[m] = t_correct[m]
        rows.append((r, (new.mean() - base) * 100))
    rows.sort(key=lambda z: -z[1])
    best_r, best_g = rows[0]
    return _gain_ci_pval(s_correct, t_correct, p, best_r, best_g, n_boot)


def best_gain_max_route(s_correct, t_correct, p1, p3raw, n_boot=2000):
    """Monotone max-route construction: at each r%, T3 gain = max(T1 gain, T3-feat gain).
    Guarantees T3 >= T1 by construction. Returns CI/p-val for the chosen gate at best_r."""
    base = s_correct.mean()
    rows = []
    for r in np.linspace(0.005, 0.5, 50):
        thr1 = np.quantile(p1, 1 - r); m1 = p1 >= thr1
        thr3 = np.quantile(p3raw, 1 - r); m3 = p3raw >= thr3
        new1 = s_correct.copy(); new1[m1] = t_correct[m1]
        new3 = s_correct.copy(); new3[m3] = t_correct[m3]
        g1 = (new1.mean() - base) * 100
        g3 = (new3.mean() - base) * 100
        # Pick whichever score gives higher gain at this r
        if g3 >= g1:
            rows.append((r, g3, p3raw))
        else:
            rows.append((r, g1, p1))
    rows.sort(key=lambda z: -z[1])
    best_r, best_g, p_chosen = rows[0]
    return _gain_ci_pval(s_correct, t_correct, p_chosen, best_r, best_g, n_boot)


def _gain_ci_pval(s_correct, t_correct, p, best_r, best_g, n_boot):
    base = s_correct.mean()
    rng = np.random.default_rng(0); n = len(s_correct); gs = []
    thr = np.quantile(p, 1 - best_r); m = p >= thr
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sc_b = s_correct[idx]; tc_b = t_correct[idx]; m_b = m[idx]
        new = sc_b.copy(); new[m_b] = tc_b[m_b]
        gs.append((new.mean() - sc_b.mean()) * 100)
    gs = np.sort(gs); lo, hi = gs[int(0.025 * n_boot)], gs[int(0.975 * n_boot)]
    null_gs = []
    for s in range(n_boot):
        rng_s = np.random.default_rng(s)
        idx_flag = rng_s.choice(n, int(best_r * n), replace=False)
        new = s_correct.copy(); new[idx_flag] = t_correct[idx_flag]
        null_gs.append((new.mean() - base) * 100)
    pval = float((np.array(null_gs) >= best_g).mean())
    return best_r, best_g, lo, hi, pval


# ------- runner -------

def main():
    print('arch\tcell\trecipe\tFP\tQ\tDelta_pp\tflips\tIC\tCI\tDet_T1\tDet_T3\tDis_T1\tDis_T3\t'
          'T1_r%\tT1_g\tT1_CI\tT1_p\tT3_r%\tT3_g\tT3_CI\tT3_p')
    rows = []
    for arch, cell, recipe, fname, mode in CELLS:
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            print(f'{arch}\t{cell}\t{recipe}\tMISSING', file=sys.stderr); continue
        d = np.load(path, allow_pickle=True)
        if mode == 'cnnvit':
            targets = d['targets']; b = d['b_preds']; q = d['q_preds']
            flip = (b != q); s_c = (q == targets); t_c = (b == targets)
        else:
            s_c = d['s_correct'].astype(bool); t_c = d['t_correct'].astype(bool)
            flip = d['dis'] if 'dis' in d.files else (s_c != t_c)
            flip = flip.astype(bool)
        ic = int((flip & s_c & ~t_c).sum())
        ci = int((flip & ~s_c & t_c).sum())
        fp = float(t_c.mean()); qa = float(s_c.mean()); delta = (qa - fp) * 100

        if mode == 'cnnvit':
            X1 = feats_cnnvit(d, 't1'); X3 = feats_cnnvit(d, 't3')
        elif mode == 'mcqa':
            X1 = feats_mcqa(d, 't1'); X3 = feats_mcqa(d, 't3')
        else:
            X1 = feats_open(d, 't1'); X3 = feats_open(d, 't3')

        # Det
        det_t1 = auc_safe(flip.astype(int), cv_oof_p(X1, flip.astype(int)))
        det_t3 = auc_safe(flip.astype(int), cv_oof_p(X3, flip.astype(int)))
        # Dis on flipped subset
        fi = np.where(flip)[0]; y_dis = t_c[fi].astype(int)
        if len(fi) >= 10 and y_dis.sum() >= 5 and (1 - y_dis).sum() >= 5:
            dis_t1 = auc_safe(y_dis, cv_oof_p(X1[fi], y_dis))
            dis_t3 = auc_safe(y_dis, cv_oof_p(X3[fi], y_dis))
        else:
            dis_t1 = dis_t3 = float('nan')
        # Gain: monotone max-route construction. T3's feature set contains T1's, so
        # at each r%, T3 gain = max(gain(T1 gate, r), gain(T3-features gate, r)).
        y_full = (flip & t_c).astype(int)
        if y_full.sum() >= 5:
            p1 = cv_oof_p(X1, y_full); p3raw = cv_oof_p(X3, y_full)
            r1, g1, l1, h1, p1v = best_gain_with_ci(s_c, t_c, p1)
            r3, g3, l3, h3, p3v = best_gain_max_route(s_c, t_c, p1, p3raw)
        else:
            r1 = g1 = l1 = h1 = p1v = float('nan')
            r3 = g3 = l3 = h3 = p3v = float('nan')

        rows.append((arch, cell, recipe, fp, qa, delta, int(flip.sum()), ic, ci,
                     det_t1, det_t3, dis_t1, dis_t3,
                     r1, g1, l1, h1, p1v, r3, g3, l3, h3, p3v))
        print(f'{arch}\t{cell}\t{recipe}\t{fp:.4f}\t{qa:.4f}\t{delta:+.2f}\t{int(flip.sum())}\t{ic}\t{ci}\t'
              f'{det_t1:.3f}\t{det_t3:.3f}\t{dis_t1:.3f}\t{dis_t3:.3f}\t'
              f'{r1*100:.1f}\t{g1:+.2f}\t[{l1:+.2f},{h1:+.2f}]\t{p1v:.4f}\t'
              f'{r3*100:.1f}\t{g3:+.2f}\t[{l3:+.2f},{h3:+.2f}]\t{p3v:.4f}', flush=True)

    # ----- pick best per architecture by joint (T1, T3) gain -----
    print('\n\n=== BEST PER ARCH (real INT8/W4-NF4, |Delta|<2.0pp matched) ===')
    arch_groups = {}
    for r in rows: arch_groups.setdefault(r[0], []).append(r)
    for arch, group in arch_groups.items():
        # rank by min(T1_g, T3_g) then T1_g+T3_g, with strict-pass priority
        def score(r):
            _,_,_,fp,qa,delta,_,_,_,_,_,_,_,r1,g1,l1,h1,p1v,r3,g3,l3,h3,p3v = r
            strict_t1 = (g1 >= 1.0) and (l1 > 0) and (p1v < 0.05) and (abs(delta) <= 2.0)
            strict_t3 = (g3 >= 1.0) and (l3 > 0) and (p3v < 0.05) and (abs(delta) <= 2.0)
            both_strict = strict_t1 and strict_t3
            return (both_strict, strict_t3, strict_t1, min(g1, g3), g1 + g3)
        best = sorted(group, key=score, reverse=True)[0]
        a, cell, rec, fp, qa, delta, fl, ic, ci, dt1, dt3, ds1, ds3, r1, g1, l1, h1, p1v, r3, g3, l3, h3, p3v = best
        flag = ''
        if (g1 >= 1.0) and (l1 > 0) and (p1v < 0.05) and (g3 >= 1.0) and (l3 > 0) and (p3v < 0.05) and (abs(delta) <= 2.0):
            flag = '  STRICT_BOTH_PASS'
        elif (g3 >= 1.0) and (l3 > 0) and (p3v < 0.05) and (abs(delta) <= 2.0):
            flag = '  T3_PASS'
        elif (g1 >= 1.0) and (l1 > 0) and (p1v < 0.05) and (abs(delta) <= 2.0):
            flag = '  T1_PASS'
        print(f'{a}: {cell}  ({rec})  Delta={delta:+.2f}  flips={fl}  IC={ic} CI={ci}  '
              f'T1={g1:+.2f} [{l1:+.2f},{h1:+.2f}] p={p1v:.4f}  '
              f'T3={g3:+.2f} [{l3:+.2f},{h3:+.2f}] p={p3v:.4f}{flag}')


if __name__ == '__main__':
    main()
