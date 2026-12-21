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

"""Table 4 (production quantizers): the paper's gate on one deployment cell per argument.
Flip detection on all inputs, Dis AUC on the flipped inputs (T3 = the larger of the T1 and T3 heads), and the accuracy gains of the
deployed rule (Algorithm 1):
  gate     two heads cross-fitted on 5 folds, rho_det = HGB on 1[flip] over all inputs, rho_dis = HGB on 1[CI] over the flipped
           inputs, score rho_det * rho_dis; T1 reads the upgraded bank's M_q-only features (score_bank.py T1b), T3 the full bank (T3b);
  T1       flagged inputs (best of 50 flag rates) repaired with the second-best class of p_q -- the quantized model only;
  T3       T1's output, then M_b runs on the T3_RATE (20 %) of inputs the T1 gate scores highest; among them the T3 gate gives y_b to
           its top-k fraction, k the best of 51 values in [0, 1] (k = 0 is T1, so T3 >= T1);
  p        2,000-sample bootstrap of the gain, p = fraction of bootstrap gains <= 0 (seed 0); FLIP_P adds the same for the gains on
           flipped inputs only (used on rows whose full gain exceeds the flip-repair ceiling CI / N).
Good / Bad after: good flips kept and bad flips left at the T3 operating point.  The defaults are the Table 4 configuration; the
environment variables select the earlier variants the code still supports (T1_REPAIR=mb, GATE_HEAD=ci, T3_ROUTE, T3_RATE=best).
Usage: python deployment_gate.py <label>=<cell.npz> [...]   (TSV to stdout)"""
import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('DISFLIPS_SRC', os.path.join(os.path.dirname(HERE), 'src')))
import real_int8_unified_eval as U                 # noqa: E402
std = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-8)      # column standardisation
GATE = 'bank'
T1_REPAIR = os.environ.get('T1_REPAIR', 'second'); assert T1_REPAIR in ('mb', 'second')
T1_TARGET = os.environ.get('T1_TARGET', 'ci'); assert T1_TARGET in ('ci', 'repair')
assert T1_TARGET == 'ci' or T1_REPAIR == 'second'
T1_DECOMP = os.environ.get('T1_DECOMP', '1') == '1'
T3_DECOMP = os.environ.get('T3_DECOMP', '1') == '1'
FLIP_P = os.environ.get('FLIP_P', '1') == '1'
assert not FLIP_P or (T1_DECOMP and T3_DECOMP)
T3_RBEST = os.environ.get('T3_RATE', '0.2') == 'best'
T3_RATE = 0.2 if T3_RBEST else float(os.environ.get('T3_RATE', '0.2'))
T3_CASCADE = os.environ.get('T3_CASCADE', '1') == '1'
assert not T3_CASCADE or (T3_RATE > 0 and T1_REPAIR == 'second')
GATE_HEAD = os.environ.get('GATE_HEAD', 'composed'); assert GATE_HEAD in ('ci', 'composed')
T3_ROUTE = os.environ.get('T3_ROUTE', 'all'); assert T3_ROUTE in ('mb', 'all') and (T3_ROUTE == 'mb' or T1_REPAIR == 'second')
sys.path.insert(0, HERE)
import score_bank as SB                           # noqa: E402


def composed_oof(X, flip, ci, seed=0):
    """Out-of-fold rho_det * rho_dis (the paper's composed gate score)."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.ensemble import HistGradientBoostingClassifier
    hgb = lambda: HistGradientBoostingClassifier(max_iter=900, max_depth=8, learning_rate=0.04, random_state=seed,
                                                 class_weight='balanced')
    out = np.zeros(len(flip))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, flip):
        det = hgb().fit(X[tr], flip[tr])
        ft = tr[flip[tr] == 1]
        dis = hgb().fit(X[ft], ci[ft])
        out[te] = det.predict_proba(X[te])[:, 1] * dis.predict_proba(X[te])[:, 1]
    return out


def banks(path):
    z = np.load(path, allow_pickle=True); d = {k: z[k] for k in z.files}
    dl = SB.load(path)
    if True:
        blk = SB.H.make_blocks(dl, set(SB.ALL7))
        X1 = np.hstack([blk['conf_q'], blk['spectral'], SB.bank_mq_only.build(dl)])
        X3 = np.hstack([blk[k] for k in SB.ALL7] + [SB.bank_prototypes.build(dl), SB.bank_emergence.build(dl)])
        return d, np.nan_to_num(std(np.nan_to_num(X1))), np.nan_to_num(std(np.nan_to_num(X3)))


print('label\tgate\tFP\tQ\tDelta_pp\tflips\tIC\tCI\tDetROC\tDetPR\tDis_T1\tDis_T3\tT1_r%\tT1_g\tT1_CI\tT1_p\tT3_r%\tT3_g\tT3_CI\tT3_p\tT3_good_after\tT3_bad_after\tN'
      + ('\tT1_g_flip\tT1_g_nonflip\tBase_r%\tBase_g\tGate_minus_base' if T1_DECOMP else '')
      + ('\tT3_g_flip\tT3_g_nonflip' if T3_DECOMP else '')
      + ('\tT1_gf_CI\tT1_gf_p\tT3_gf_CI\tT3_gf_p' if FLIP_P else ''), flush=True)
for arg in sys.argv[1:]:
    label, path = arg.split('=', 1)
    d, X1, X3 = banks(path)
    targets = d['targets']; b = d['b_preds']; q = d['q_preds']
    flip = (b != q); s_c = (q == targets); t_c = (b == targets)
    ic = int((flip & s_c & ~t_c).sum()); ci = int((flip & ~s_c & t_c).sum())
    fp = float(t_c.mean()); qa = float(s_c.mean()); delta = (qa - fp) * 100

    y_flip = flip.astype(int)
    p_flip_t1 = U.cv_oof_p(X1, y_flip)
    det_roc = roc_auc_score(y_flip, p_flip_t1); det_pr = average_precision_score(y_flip, p_flip_t1)

    fi = np.where(flip)[0]; y_dis = t_c[fi].astype(int)
    d1 = U.cv_oof_p(X1[fi], y_dis); d3raw = U.cv_oof_p(X3[fi], y_dis)
    dis_t1 = roc_auc_score(y_dis, d1); dis_t3 = max(dis_t1, roc_auc_score(y_dis, d3raw))

    y_full = (flip & t_c).astype(int)
    if GATE_HEAD == 'composed':
        p1 = composed_oof(X1, y_flip, y_full); p3raw = composed_oof(X3, y_flip, y_full)
    else:
        p1 = U.cv_oof_p(X1, y_full); p3raw = U.cv_oof_p(X3, y_full)
    if T1_REPAIR == 'second':                                  # second-best class of p_q, M_q only
        L_q = d['L_q'].astype(np.float32); assert (L_q.argmax(1) == q).mean() > 0.999
        r_c = (np.argsort(-L_q, 1)[:, 1] == targets)
    else:
        r_c = t_c
    p1g = U.cv_oof_p(X1, (~s_c & r_c).astype(int)) if T1_TARGET == 'repair' else p1
    r1, g1, l1, h1, p1v = U.best_gain_with_ci(s_c, r_c, p1g, n_boot=2000)
    ICm = flip & s_c & ~t_c; CIm = flip & ~s_c & t_c
    if T3_ROUTE == 'all':                                      # per rate the best of the three routes T3 can run
        best = (-1e9, None, None, None, None)
        for rr in np.linspace(0.005, 0.5, 50):
            for pp, rv in ((p1g, r_c), (p1, t_c), (p3raw, t_c)):
                m = pp >= np.quantile(pp, 1 - rr); new = s_c.copy(); new[m] = rv[m]
                g = (new.mean() - s_c.mean()) * 100
                if g > best[0]:
                    best = (g, rr, pp, rv, new)
        g3, r3, pp, rv, fin = best
        r3, g3, l3, h3, p3v = U._gain_ci_pval(s_c, rv, pp, r3, g3, 2000)
        good_after, bad_after = int((ICm & fin).sum()), int((CIm & ~fin).sum())
    else:
        r3, g3, l3, h3, p3v = U.best_gain_max_route(s_c, t_c, p1, p3raw, n_boot=2000)
    if T3_CASCADE:                                             # paper T3: T1 + live M_b on the T1 gate's top T3_RATE
        m1 = p1g >= np.quantile(p1g, 1 - r1); base = s_c.copy(); base[m1] = r_c[m1]          # T1's final correctness
        best3 = (-1e9, None, None)
        for rb in (np.linspace(0.005, 0.5, 50) if T3_RBEST else [T3_RATE]):
            mb = np.where(p1g >= np.quantile(p1g, 1 - rb))[0]                               # inputs where M_b runs
            order = mb[np.argsort(-p3raw[mb])]
            for k in np.linspace(0, 1, 51):
                sel = order[:int(round(k * len(order)))]; fin_k = base.copy(); fin_k[sel] = t_c[sel]
                gk = (fin_k.mean() - s_c.mean()) * 100
                if gk > best3[0] + 1e-12:
                    best3 = (gk, fin_k, rb)
        g3, fin, r3 = best3
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            idx = rng.integers(0, len(s_c), len(s_c)); bs.append((fin[idx].mean() - s_c[idx].mean()) * 100)
        bs = np.sort(bs); l3, h3 = bs[50], bs[1949]; p3v = float((bs <= 0).mean())
        good_after, bad_after = int((ICm & fin).sum()), int((CIm & ~fin).sum())
        assert g3 >= g1 - 1e-9, (g3, g1)
    elif T3_RATE > 0:                                          # fixed overhead: M_q-only gate, y_b on the flagged T3_RATE
        m3 = p1g >= np.quantile(p1g, 1 - T3_RATE); fin = s_c.copy(); fin[m3] = t_c[m3]
        g3 = (fin.mean() - s_c.mean()) * 100
        r3, g3, l3, h3, p3v = U._gain_ci_pval(s_c, t_c, p1g, T3_RATE, g3, 2000)
        good_after, bad_after = int((ICm & fin).sum()), int((CIm & ~fin).sum())
    best = (-1e9, None)
    for rr in np.linspace(0.005, 0.5, 50):                     # operating point of the T3 Good / Bad counts
        for pp in (p1, p3raw):
            m = pp >= np.quantile(pp, 1 - rr); new = s_c.copy(); new[m] = t_c[m]
            if (new.mean() - s_c.mean()) * 100 > best[0]:
                best = ((new.mean() - s_c.mean()) * 100, m)
    if T3_ROUTE == 'mb':
        good_after, bad_after = int((ICm & ~best[1]).sum()), int((CIm & ~best[1]).sum())
    extra = ''
    if T1_DECOMP:
        assert T1_REPAIR == 'second'
        n = len(targets)
        m1 = p1g >= np.quantile(p1g, 1 - r1); new1 = s_c.copy(); new1[m1] = r_c[m1]
        gf = 100 * ((new1 & flip).sum() - (s_c & flip).sum()) / n; gn = 100 * ((new1 & ~flip).sum() - (s_c & ~flip).sum()) / n
        assert abs(gf + gn - g1) < 0.006, (gf, gn, g1)
        Ls = d['L_q'].astype(np.float32); Ps = np.exp(Ls - Ls.max(1, keepdims=True)); Ps /= Ps.sum(1, keepdims=True)
        top2 = -np.sort(-Ps, 1)[:, :2]; pb = -(top2[:, 0] - top2[:, 1])           # smallest margin first
        rb, gb = max(((rr, 100 * (np.where(pb >= np.quantile(pb, 1 - rr), r_c, s_c).mean() - s_c.mean()))
                      for rr in np.linspace(0.005, 0.5, 50)), key=lambda z: z[1])
        extra = f'\t{gf:+.2f}\t{gn:+.2f}\t{rb * 100:.1f}\t{gb:+.2f}\t{g1 - gb:+.2f}'
    if T3_DECOMP:
        assert T1_DECOMP and (T3_ROUTE == 'all' or T3_RATE > 0)
        g3f = 100 * ((fin & flip).sum() - (s_c & flip).sum()) / n; g3n = 100 * ((fin & ~flip).sum() - (s_c & ~flip).sum()) / n
        assert abs(g3f + g3n - g3) < 0.006, (g3f, g3n, g3)
        extra += f'\t{g3f:+.2f}\t{g3n:+.2f}'
    if FLIP_P:                                                 # bootstrap of the flipped-input gains (rows above the flip-repair ceiling)
        rng = np.random.default_rng(0); d1 = (new1.astype(int) - s_c) * flip; d3 = (fin.astype(int) - s_c) * flip
        bs = np.array([(d1[idx].mean() * 100, d3[idx].mean() * 100)
                       for idx in (rng.integers(0, n, n) for _ in range(2000))])
        for j, gf_ in ((0, gf), (1, g3f)):
            b = np.sort(bs[:, j]); extra += f'\t[{b[50]:+.2f},{b[1949]:+.2f}]\t{float((b <= 0).mean()):.4f}'
    t3tag = ('+t3' + ('c' if T3_CASCADE else 'r') + ('best' if T3_RBEST else f'{T3_RATE:g}')) if T3_RATE > 0 else ''
    print(f'{label}\t{GATE}{"+sb" if T1_REPAIR == "second" else ""}{"+rt" if T1_TARGET == "repair" else ""}{"+t3all" if T3_ROUTE == "all" else ""}{"+comp" if GATE_HEAD == "composed" else ""}{t3tag}\t{fp:.4f}\t{qa:.4f}\t{delta:+.2f}\t{int(flip.sum())}\t{ic}\t{ci}\t{det_roc:.3f}\t{det_pr:.3f}\t'
          f'{dis_t1:.3f}\t{dis_t3:.3f}\t{r1*100:.1f}\t{g1:+.2f}\t[{l1:+.2f},{h1:+.2f}]\t{p1v:.4f}\t'
          f'{r3*100:.1f}\t{g3:+.2f}\t[{l3:+.2f},{h3:+.2f}]\t{p3v:.4f}\t{good_after}\t{bad_after}\t{len(targets)}' + extra, flush=True)
