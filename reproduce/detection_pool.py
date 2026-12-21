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

"""Table 2 (flip detection) on one pool of seven CLIP cells (src/det_selfconsist.FILES): the detection features of
src/det_rich_spectral.py (T1) and src/det_t2_hybrid.py (T2, + cached V_b), each extended by the M_q-only block of the feature
bank (feature_bank/bank_mq_only.py, built from F_q, L_q and the text prototypes only); per-cell standardisation, pooled cells,
HGB 900 / depth 8 / lr .04 under stratified 5-fold out-of-fold; T3 = live M_b on the top-r % flagged by T2.  Prints PR-AUC,
ROC-AUC and recall at precision 50 / 60 %.  The table is the mean over the canonical pool and four repeat draws (detection.py).
Usage: python detection_pool.py <cell dir holding the seven pool cells>   (text to stdout)"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('DISFLIPS_SRC', os.path.join(os.path.dirname(HERE), 'src')))
sys.path.insert(0, HERE)
from det_selfconsist import FILES                      # noqa: E402
from det_rich_spectral import rich_spectral, oof_hgb   # noqa: E402
from det_t2_hybrid import t2_features                  # noqa: E402
from det_t3_metrics import t3_score, metrics_at        # noqa: E402
import score_bank as SB                                # noqa: E402
import bank_mq_only                                    # noqa: E402  (BANK_DIR on sys.path via score_bank)

DIR = sys.argv[1]
z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-8)
X1s, X2s, ys = [], [], []
for f in FILES:
    p = os.path.join(DIR, f)
    d = np.load(p, allow_pickle=True)
    X1, y = rich_spectral(d); X2, y2 = t2_features(d)
    assert np.array_equal(y, y2)
    E = np.nan_to_num(np.asarray(bank_mq_only.build(SB.load(p)), np.float64), nan=0., posinf=0., neginf=0.)
    X1s.append(z(np.hstack([X1, E]))); X2s.append(z(np.hstack([X2, E]))); ys.append(y)
    print(f'  {f[:60]:60s} T1 {X1.shape[1]}+{E.shape[1]}  T2 {X2.shape[1]}+{E.shape[1]}  flips={int(y.sum())}', flush=True)
X1 = np.vstack(X1s); X2 = np.vstack(X2s); y = np.concatenate(ys)
print(f'POOLED  N={len(y)}  flips={int(y.sum())}  prior={y.mean():.4f}', flush=True)


def line(tag, s):
    ap, auc, ops = metrics_at(s, y)
    f = lambda v: f'{v * 100:.1f}%' if v is not None else '---'
    print(f'{tag:14s} PR-AUC={ap:.3f}  ROC-AUC={auc:.3f}  rec@P50={f(ops[0.5])}  rec@P60={f(ops[0.6])}', flush=True)


p1 = oof_hgb(X1, y); line('T1', p1)
p2 = oof_hgb(X2, y); line('T2', p2)
for r in (0.01, 0.05, 0.10, 0.20, 0.50):
    line(f'T3 @ r={r * 100:g}%', t3_score(p2, y, r))
