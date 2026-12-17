"""k5 (R3): CV khoi khi y, x doc lap. n=900 deu tren [0,1]^2, p=5.
Khoi g x g, g in {2 (bo-mot-khoi), 3, 5, 10} va gap ngau nhien. Bo hoc: kNN(x), kNN(s), phan hoach(x) (o rong -> trung binh tap huan).
Can kriging: R2 'u' cua kriging thong thuong (OK) voi hiep phuong sai dung = 1 - E[rui ro OK]/E[rui ro co so]  (can tren cua R2 u cho moi bo lam tron tuyen tinh theo x).
Them: ty le bac bo kiem dinh t cho PI (kNN) duoi CV khoi.
Truong: LB; Matern 5/2 range .1; Matern 5/2 range .3."""
import time, numpy as np
from scipy.spatial import cKDTree
from chung import cov, chol, std, folds_random, folds_block, knn_cv, r2, risk_OK, W_mean, risk_formula, part_pred
t0 = time.time()
out = open('ket_qua/k5_cv_khoi.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

n, p, R = 900, 5, 20; k = int(round(n ** 0.3)); h = 2 * n ** (-1 / 8)
pr('# n=%d p=%d R=%d k=%d; cot: truong cach_chia | R2 kNN(x) | R2 kNN(s) | R2 phanhoach(x) | R2 u OK (can) | ty le bac bo PI kNN' % (n, p, R, k))
for kind, rho in (('LB', 0), ('M52', 0.1), ('M52', 0.3)):
    for split in ('ngaunhien', 2, 3, 5, 10):
        res = []
        for rep in range(R):
            rng = np.random.default_rng([rep, int(rho * 10), len(kind)])
            s = rng.random((n, 2)); C = cov(s, kind, rho if rho else 0.3); L = chol(C)
            G = L @ rng.standard_normal((n, p + 1)); y = G[:, 0]; X = std(G[:, 1:])
            f = folds_random(n, rng) if split == 'ngaunhien' else folds_block(s, split, rng)
            hk, b = knn_cv(X, y, f, k); hs, _ = knn_cv(s, y, f, k)
            hp = np.empty(n); D = np.zeros((n, p))
            for j in np.unique(f):
                te = f == j; tr = ~te; hp[te] = part_pred(X[tr], y[tr], X[te], h)
                T = cKDTree(X[tr])
                for c in range(p):
                    Z = X[te].copy(); Z[:, c] = rng.permutation(Z[:, c])
                    D[te, c] = (y[te] - y[tr][T.query(Z, k=k)[1]].mean(1)) ** 2 - (y[te] - hk[te]) ** 2
            t = D.mean(0) / (D.std(0) / np.sqrt(n))
            rok = risk_OK(C, C, f, 0.0).mean(); rb = risk_formula(W_mean(f), C).mean()
            res.append([r2(y, hk, b), r2(y, hs, b), r2(y, hp, b), 1 - rok / rb, (t > 1.645).mean()])
        m = np.mean(res, 0); se = np.std(res, 0) / np.sqrt(R)
        pr('%s rho=%.1f %s | %.3f (%.3f) | %.3f | %.3f | %.3f | %.2f' % (kind, rho, split, m[0], se[0], m[1], m[2], m[3], m[4]))
pr('# thoi gian %.1f s' % (time.time() - t0))
