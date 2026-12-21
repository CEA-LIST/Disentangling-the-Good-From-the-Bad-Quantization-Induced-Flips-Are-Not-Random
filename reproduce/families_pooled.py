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

"""Table 1 (tab:crossarch) CNN / ViT rows with the protocol of the paper's rows:
the families are the three Full-FT W8A8 cells GTSRB, CIFAR-10 and EuroSAT per backbone;
  * CNN R-50 row = mean of the three per-cell T1/T2/T3 scores (the report's per-cell table averages to the published row);
  * ViT-B/16 row = the three cells POOLED into one flip pool with a one-hot cell ID and one head per tier,
    30 seeds x 5-fold stratified CV, max(mean LR, mean HGB).
Tier features are the grid recipe's own (eval_teaser_recipe + hybrid_k, exactly as score_grid_v2.py builds them),
captured per cell by a hook in its CV function; the heads are that recipe's heads (LR C=0.1 liblinear on standardised
features, HGB 200 / depth 5 / lr .05).  Both aggregations are printed for both backbones.
BANK=bank swaps in the score_bank.py tier banks (uniform method upgrade) under the same pooled protocol.
Usage: python families_pooled.py <cell dir> [<cell dir> ...]   (JSON to $OUT)"""
import contextlib, io, json, os, sys, types
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC = os.environ.get('DISFLIPS_SRC', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
sys.path.insert(0, SRC)
from eval_allk import hybrid_k  # noqa: E402

src = open(os.path.join(SRC, 'eval_teaser_recipe.py')).read()
for a, b in [("K_feat = [k for k in [8, 16, 32, 64, 96, 128, 192, 256, 384, 500] if k < D]",
              "K_feat = [k for k in hybrid_k(D) if k < D]"),                      # = score_grid_v2
             ("pval = perm_pvalue(y_val, s_val, n_perm=2000)", "pval = perm_pvalue(y_val, s_val, n_perm=500)"),
             ("    def cv_lr_hgb(Xmat, n_seeds=20):\n",
              "    def cv_lr_hgb(Xmat, n_seeds=20):\n        _CAPTURE.append((np.array(Xmat, copy=True), np.array(y_flip, copy=True)))\n")]:
    assert src.count(a) == 1, a[:60]
    src = src.replace(a, b)
ETR = types.ModuleType('etr_capture'); ETR.__dict__.update(hybrid_k=hybrid_k, _CAPTURE=[])
exec(compile(src, 'eval_teaser_recipe.py[hybrid_k, capture]', 'exec'), ETR.__dict__)
CAP = ETR.__dict__['_CAPTURE']
DS = ('gtsrb', 'cifar10', 'eurosat')


def auc(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def pooled_cv(X, y, n_seeds=30):
    lr_a, hg_a = [], []
    for seed in range(n_seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1500, solver='liblinear')).fit(X[tr], y[tr])
            lr_a.append(auc(y[te], lr.decision_function(X[te])))
            hg = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=seed).fit(X[tr], y[tr])
            hg_a.append(auc(y[te], hg.predict_proba(X[te])[:, 1]))
    return float(np.mean(lr_a)), float(np.mean(hg_a))


out = {}
for d in sys.argv[1:]:
    for bb in ('r50', 'vit'):
        cells = [os.path.join(d, f'{bb}_{ds}_fullft_qat_w8a8.npz') for ds in DS]
        if not all(os.path.exists(c) for c in cells):
            continue
        row = {'cells': cells, 'per_cell': {}, 'pooled': {}}
        USE_BANK = os.environ.get('BANK', 'paper') == 'bank'    # BANK=bank: score_bank.py tier banks, same pooled protocol
        if USE_BANK:
            import score_bank as SBm
            bb_cache = {}
            for c in cells:
                d_ = SBm.load(c); bk_, y_, r_ = SBm.cell_banks(d_, os.path.basename(c)); bb_cache[c] = (bk_, y_, r_)
        for tier in ('T1', 'T2', 'T3'):
            mats = []
            for c in cells:
                if USE_BANK:
                    bk_, y_, r_ = bb_cache[c]
                    row['per_cell'].setdefault(os.path.basename(c), {})[tier] = float('nan')
                    row['per_cell'][os.path.basename(c)].update(N=int(r_['N']), delta=float(r_['delta']))
                    mats.append((bk_[tier + 'b'], y_)); continue
                CAP.clear()
                with contextlib.redirect_stdout(io.StringIO()):
                    r = ETR.run(c, use_preproj=False, tier=tier)
                row['per_cell'].setdefault(os.path.basename(c), {})[tier] = r['auc_best']
                row['per_cell'][os.path.basename(c)].update(N=int(r['n_flip']), delta=float(r['delta_pp']))
                mats.append(CAP[-1])
            dims = {m[0].shape[1] for m in mats}
            assert len(dims) == 1, f'feature widths differ across cells: {dims}'
            X = np.vstack([m[0] for m in mats]); y = np.concatenate([m[1] for m in mats]).astype(int)
            onehot = np.zeros((len(y), len(mats))); o = 0
            for j, m in enumerate(mats):
                onehot[o:o + len(m[1]), j] = 1; o += len(m[1])
            X = np.nan_to_num(np.hstack([X, onehot]))
            a_lr, a_hg = pooled_cv(X, y)
            row['pooled'][tier] = dict(lr=a_lr, hgb=a_hg, best=max(a_lr, a_hg), N=int(len(y)))
        pc = row['per_cell']
        row['mean_of_cells'] = {t: float(np.mean([pc[c][t] for c in pc])) for t in ('T1', 'T2', 'T3')}
        key = f'{d}|{bb}'; out[key] = row
        print(f"== {key}")
        for c, v in pc.items():
            print(f"   {c:36s} N={v['N']:4d} dAcc {v['delta']:+.2f}  T1 {v['T1']:.3f} T2 {v['T2']:.3f} T3 {v['T3']:.3f}")
        m = row['mean_of_cells']; p = row['pooled']
        print(f"   mean of cells              T1 {m['T1']:.3f} T2 {m['T2']:.3f} T3 {m['T3']:.3f}")
        print(f"   pooled + cell one-hot (N={p['T1']['N']}) T1 {p['T1']['best']:.3f} T2 {p['T2']['best']:.3f} T3 {p['T3']['best']:.3f}", flush=True)
if os.environ.get('OUT'):
    json.dump(out, open(os.environ['OUT'], 'w'), indent=1)
