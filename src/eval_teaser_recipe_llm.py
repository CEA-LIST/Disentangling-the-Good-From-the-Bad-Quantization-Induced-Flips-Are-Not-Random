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

"""Run the canonical CLIP/ViT teaser Dis AUC pipeline on LLM/VLM/VLA matched-acc npzs.

Adapter that reshapes the matched-acc schema (t_pred/s_pred letters, t_probs/s_probs (N,C),
t_hidden/s_hidden (N,D)) into the eval_teaser_recipe schema (targets/b_preds/q_preds ints,
L_q/L_b logits, F_q/F_b features) and invokes the same `run()` function.

Pipeline (identical to CLIP/ViT teaser, CNN-lstsq head mode):
- Features: pmax_q, m_q (top1-top2 margin)
                  + for K in {8, 16, 32, 64, 96, 128, 192, 256, 384, 500} with K<D:
                       sK_q (softmax at q_preds after K-rank student-SVD reconstruction)
                       + disagreement flag (L_K.argmax != q_preds)
- Classifier: 5-fold StratifiedKFold; LR(C=0.1, liblinear) on z-scored, HGB(max_depth=5, max_iter=200, lr=0.05)
- Reports best of LR / HGB CV AUC, bootstrap CI, perm p, best single sK_q, pmax_q reference
"""
import os, sys, argparse, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_teaser_recipe import run  # type: ignore


LETTER_TO_INT = {'A': 0, 'B': 1, 'C': 2, 'D': 3}


def adapt_npz(npz_path):
    """Load matched-acc npz, return a dict in eval_teaser_recipe schema."""
    d = np.load(npz_path, allow_pickle=True)
    keys = set(d.files)
    out = {}

    # ---- targets / preds ----
    if 't_pred' in keys and 's_pred' in keys:
        # MCQA letter case
        t_pred = np.array([LETTER_TO_INT.get(str(x), -1) for x in d['t_pred']])
        s_pred = np.array([LETTER_TO_INT.get(str(x), -1) for x in d['s_pred']])
    else:
        raise ValueError(f"npz missing t_pred/s_pred: {npz_path}")

    t_corr = d['t_correct'].astype(bool)
    s_corr = d['s_correct'].astype(bool)
    # Reconstruct ground truth from correctness flags. Teacher correct → target=t_pred;
    # student correct (and teacher wrong) → target=s_pred; both wrong (II/CC) → sentinel
    # (-1) so neither b_pred nor q_pred equals target — matches actual flip taxonomy.
    SENTINEL = -1
    targets = np.where(t_corr, t_pred, np.where(s_corr, s_pred, SENTINEL))
    out['targets'] = targets.astype(np.int64)
    out['b_preds'] = t_pred.astype(np.int64)
    out['q_preds'] = s_pred.astype(np.int64)

    # ---- logits (= log probs up to additive const, fine for softmax) ----
    if 't_probs' not in keys or 's_probs' not in keys:
        raise ValueError(f"npz missing t_probs/s_probs: {npz_path}")
    t_p = d['t_probs'].astype(np.float32)
    s_p = d['s_probs'].astype(np.float32)
    out['L_b'] = np.log(np.clip(t_p, 1e-12, 1.0))
    out['L_q'] = np.log(np.clip(s_p, 1e-12, 1.0))

    # ---- features ----
    if 't_hidden' not in keys or 's_hidden' not in keys:
        raise ValueError(f"npz missing t_hidden/s_hidden: {npz_path}")
    out['F_b'] = d['t_hidden'].astype(np.float32)
    out['F_q'] = d['s_hidden'].astype(np.float32)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz_paths', nargs='+')
    ap.add_argument('--use-preproj', action='store_true')
    ap.add_argument('--tier', choices=['T1', 'T2', 'T3'], default='T1')
    args = ap.parse_args()

    rows = []
    for p in args.npz_paths:
        try:
            adapted = adapt_npz(p)
            with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as tf:
                np.savez(tf.name, **adapted)
                tmp = tf.name
            try:
                disp = os.path.join(os.path.dirname(tmp), os.path.basename(p))
                os.rename(tmp, disp)
                r = run(disp, use_preproj=args.use_preproj, tier=args.tier)
                rows.append(r)
            finally:
                if os.path.exists(disp): os.unlink(disp)
        except Exception as e:
            print(f'  ERROR on {p}: {e}')
            import traceback; traceback.print_exc()

    ok_rows = [r for r in rows if r and r.get('ok')]
    if ok_rows:
        print('\n=== SUMMARY (canonical teaser pipeline) ===')
        print(f"{'dataset':<60} {'FP':>6} {'Q':>6} {'Δpp':>6} {'Nflip':>6} {'IC/dis':>7} {'AUC':>6} {'CI':>15} {'p':>7} {'best_single':>20}")
        for r in ok_rows:
            print(f"{r['name']:<60} {r['fp_acc']:.3f} {r['q_acc']:.3f} {r['delta_pp']:+.2f} "
                  f"{r['n_flip']:>6} {r['balance']:.2f}  {r['auc_best']:.3f}  [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
                  f"{r['perm_p']:.4f}  {r['best_single']}({r['best_single_auc']:.3f})")


if __name__ == '__main__':
    main()
