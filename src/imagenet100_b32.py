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

"""B/32 OA ImageNet-100 subset from CC3M QAT + pre-projection SVD analysis + save for teaser."""
import os, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
F = 'clip_ViT_B_32_openai_imagenet1k_val40k_qat_cc3m_contrast_w8a8.npz'
NC = int(os.environ.get('NC', '100'))
SEED = int(os.environ.get('SEED', '0'))


def auc_(y, s):
    a = roc_auc_score(y, s); return max(a, 1 - a)


def cv(X, y, model='lr'):
    y = np.asarray(y).astype(int)
    if X.ndim == 1: X = X.reshape(-1, 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    aucs = []
    for tr, te in skf.split(X, y):
        if model == 'lr':
            Xs = StandardScaler().fit_transform(X)
            clf = LogisticRegression(C=0.1, max_iter=1500, solver='liblinear')
            clf.fit(Xs[tr], y[tr]); s = clf.decision_function(Xs[te])
        else:
            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5,
                                                   learning_rate=0.05, random_state=0)
            clf.fit(X[tr], y[tr]); s = clf.predict_proba(X[te])[:, 1]
        aucs.append(auc_(y[te], s))
    return float(np.mean(aucs))


def svd_basis(F):
    mu = F.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(F - mu, full_matrices=False)
    return mu, vt.T


def main():
    d = np.load(os.path.join(DATA, F), allow_pickle=True)
    F_q = d['F_q'].astype(np.float32); F_b = d['F_b'].astype(np.float32)
    C_q = d['C_q_preproj'].astype(np.float32); C_b = d['C_b_preproj'].astype(np.float32)
    text_emb_full = d['text_emb'].astype(np.float32)
    targets_full = d['targets']

    rng = np.random.RandomState(SEED)
    chosen = np.sort(rng.choice(1000, NC, replace=False))
    class_map = {c: i for i, c in enumerate(chosen)}
    keep = np.isin(targets_full, chosen)
    print(f'B/32 OA  selected={NC} classes  subset_samples={keep.sum()}/{len(targets_full)}', flush=True)

    F_q_s = F_q[keep]; F_b_s = F_b[keep]
    C_q_s = C_q[keep]; C_b_s = C_b[keep]
    targets_s = np.array([class_map[t] for t in targets_full[keep]])
    text_s = text_emb_full[chosen]
    Tn = text_s / (np.linalg.norm(text_s, axis=1, keepdims=True) + 1e-8)

    Fq_n = F_q_s / (np.linalg.norm(F_q_s, axis=1, keepdims=True) + 1e-8)
    Fb_n = F_b_s / (np.linalg.norm(F_b_s, axis=1, keepdims=True) + 1e-8)
    L_q_s = 100 * Fq_n @ Tn.T; L_b_s = 100 * Fb_n @ Tn.T
    q_preds = L_q_s.argmax(1); b_preds = L_b_s.argmax(1)
    fp_acc = (b_preds == targets_s).mean(); q_acc = (q_preds == targets_s).mean()
    flip = b_preds != q_preds
    IC = flip & (q_preds == targets_s); CI = flip & (b_preds == targets_s)
    idx_IC = np.where(IC)[0]; idx_CI = np.where(CI)[0]
    idx_flip = np.where(flip & (IC | CI))[0]
    y_flip = IC[idx_flip].astype(int)
    bal = min(IC.sum(), CI.sum()) / max(1, max(IC.sum(), CI.sum()))
    print(f'  FP={fp_acc:.4f}  Q={q_acc:.4f}  Δ={100*(fp_acc-q_acc):+.2f}pp')
    print(f'  IC={IC.sum()} CI={CI.sum()}  bal={bal:.2f}  N_flip={len(idx_flip)}', flush=True)

    # Recover projection W from teacher
    proj_W, _, _, _ = np.linalg.lstsq(C_b_s, F_b_s, rcond=None)

    for tag, Fq_src, Fb_src, use_W in [('POST-proj 512-d', F_q_s, F_b_s, False),
                                         ('PRE-proj 768-d', C_q_s, C_b_s, True)]:
        mu, V = svd_basis(Fq_src)
        D = V.shape[1]
        Ks = sorted(set([k for k in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, D - 1] if k < D]))
        N = Fq_src.shape[0]; idx = np.arange(N)
        matches = np.zeros((N, len(Ks)), dtype=bool)
        for j, K in enumerate(Ks):
            VK = V[:, :K]
            F_K = mu + ((Fq_src - mu) @ VK) @ VK.T
            F_K_shared = F_K @ proj_W if use_W else F_K
            F_Kn = F_K_shared / (np.linalg.norm(F_K_shared, axis=1, keepdims=True) + 1e-8)
            L_K = F_Kn @ Tn.T
            matches[:, j] = (L_K.argmax(1) == q_preds)
        rev = np.minimum.accumulate(matches[:, ::-1], axis=1)[:, ::-1]
        K_em = np.full(N, Ks[-1])
        for i in range(N):
            idxs = np.where(rev[i])[0]
            if len(idxs): K_em[i] = Ks[idxs[0]]
        med_IC = int(np.median(K_em[idx_IC])); med_CI = int(np.median(K_em[idx_CI]))
        print(f'\n--- {tag}  D={D} ---')
        print(f'  K_emerge medians  IC={med_IC}  CI={med_CI}  ratio={med_CI/max(med_IC,1):.2f}x')

        # Dis AUC
        P_q = np.exp(L_q_s - L_q_s.max(1, keepdims=True)); P_q = P_q / P_q.sum(1, keepdims=True)
        pmax = P_q.max(1); s2 = np.sort(-L_q_s, axis=1)[:, :2]; mg = -s2[:,0]-(-s2[:,1])
        feats = [np.stack([pmax, mg], axis=1)]
        for K in [8, 16, 32, 64, 96, 128, 192, 256, 384]:
            if K >= D: continue
            VK = V[:, :K]
            F_K = mu + ((Fq_src - mu) @ VK) @ VK.T
            F_K_shared = F_K @ proj_W if use_W else F_K
            F_Kn = F_K_shared / (np.linalg.norm(F_K_shared, axis=1, keepdims=True) + 1e-8)
            L_K = F_Kn @ Tn.T
            P_K = np.exp(L_K - L_K.max(1, keepdims=True)); P_K = P_K / P_K.sum(1, keepdims=True)
            feats.append(np.stack([P_K[idx, q_preds], (L_K.argmax(1) != q_preds).astype(np.float32)], axis=1))
        X = np.concatenate(feats, axis=1)[idx_flip]
        a_lr = cv(X, y_flip, 'lr'); a_hgb = cv(X, y_flip, 'hgb')
        print(f'  Dis AUC  LR={a_lr:.3f}  HGB={a_hgb:.3f}  best={max(a_lr,a_hgb):.3f}')

        edges = np.array([1, 4, 16, 64, 256, D])
        h_IC = np.histogram(K_em[idx_IC], bins=edges)[0]
        h_CI = np.histogram(K_em[idx_CI], bins=edges)[0]
        print(f'  distribution (% of subset):')
        for i in range(len(edges)-1):
            pc_IC = 100 * h_IC[i] / N; pc_CI = 100 * h_CI[i] / N
            print(f'    [{edges[i]:4d}, {edges[i+1]:4d})  IC {pc_IC:5.2f}%   CI {pc_CI:5.2f}%')

    # Save subset
    out = os.path.join(DATA, f'clip_B32_OA_imagenet{NC}_subset_from_cc3m.npz')
    np.savez_compressed(out, targets=targets_s, b_preds=b_preds, q_preds=q_preds,
                         L_b=L_b_s.astype(np.float32), L_q=L_q_s.astype(np.float32),
                         F_b=F_b_s.astype(np.float32), F_q=F_q_s.astype(np.float32),
                         C_b_preproj=C_b_s.astype(np.float32), C_q_preproj=C_q_s.astype(np.float32),
                         text_emb=text_s.astype(np.float32), chosen_classes=chosen)
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()
