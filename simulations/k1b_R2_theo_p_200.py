"""k1b (Bang R2p): R = 200 lan lap o moi n, bao cao sai so chuan Monte Carlo cua
khoang cach R2(s) - R2(x) (tinh tren hieu theo tung lan lap, cap doi). Thiet ke nhu k1: d=2, s deu tren [0,1]^2,
y va x_1..x_6 doc lap cung loai (LB hoac Matern 5/2 tam 0.3), kNN k = round(n^0.3), chia ngau nhien 5 gap.
Hai muc nhieu (sigma = 0 va 0.5) dung chung mot bo truong trong moi lan lap (cap doi). MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from chung import std, folds_random, knn_cv, r2
t0 = time.time(); P = [1, 2, 3, 4, 5, 6]; R = 200
out = open('ket_qua/k1b_R2_theo_p_200.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
def fields_both(s, rng, q):
    D = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2)); r = np.sqrt((s ** 2).sum(1))
    out = {}
    K = 0.5 * (r[:, None] + r[None] - D); K[np.diag_indices_from(K)] += 1e-9 * np.trace(K) / len(K)
    out['LB'] = np.linalg.cholesky(K) @ rng.standard_normal((len(s), q)); del K
    Dr = D / .3 * 5 ** .5; K = (1 + Dr + Dr * Dr / 3) * np.exp(-Dr); del Dr
    K[np.diag_indices_from(K)] += 1e-9 * np.trace(K) / len(K)
    out['M52'] = np.linalg.cholesky(K) @ rng.standard_normal((len(s), q)); return out
pr('# k1b: R=%d; cot: truong sigma n R R2_s(se) | khoang cach R2(s)-R2(x) theo p=1..6 (se) | V/(V+s2)' % R)
res = {}
for n in (200, 800, 3200, 6400):
    k = int(round(n ** 0.3)); acc = {(kd, sg): [] for kd in ('LB', 'M52') for sg in (0.0, 0.5)}
    for rep in range(R):
        rng = np.random.default_rng([n, rep, 2026, 12, 16])
        s = rng.random((n, 2)); G = fields_both(s, rng, 7); eps = rng.standard_normal(n); f = folds_random(n, rng)
        for kd in ('LB', 'M52'):
            Xs = [std(G[kd][:, 1:1 + p]) for p in P]
            for sg in (0.0, 0.5):
                y = G[kd][:, 0] + sg * eps; row = [r2(y, *knn_cv(s, y, f, k))]
                for X in Xs: row.append(r2(y, *knn_cv(X, y, f, k)))
                v = G[kd][:, 0].var(); row.append(v / (v + sg ** 2)); acc[(kd, sg)].append(row)
        if rep % 20 == 19: print('  n=%d rep=%d t=%.0f s' % (n, rep + 1, time.time() - t0), flush=True)
    for (kd, sg), L in acc.items():
        A = np.array(L); gap = A[:, [0]] - A[:, 1:7]; se = lambda v: v.std(0, ddof=1) / np.sqrt(len(v))
        pr('%s sigma=%.1f n=%d R=%d R2_s=%.3f(%.3f) | gap ' % (kd, sg, n, R, A[:, 0].mean(), se(A[:, 0])) +
           ' '.join('p%d=%.3f(%.3f)' % (p, gap[:, i].mean(), se(gap[:, i])) for i, p in enumerate(P)) +
           ' | V/(V+s2)=%.3f' % A[:, 7].mean())
    pr('# thoi gian den n=%d: %.0f s' % (n, time.time() - t0))
