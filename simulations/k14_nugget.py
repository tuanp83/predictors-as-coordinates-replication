"""k14 (Menh de che do co nugget): tren MOT lan the hien co dinh (d=2, luoi 96x96, p=5 truong Matern 5/2 tam .3,
Y Matern 5/2 doc lap, sigma=0), so
  R2_omega(tau) = Var m_tau(x) / V  (cong thuc Bayes, tinh bang Monte Carlo theo S va e)
voi R2 danh gia cheo ngau nhien 5 gap cua kNN (n=6400 vi tri lay deu tren cac diem luoi, x = X(s)+tau e),
va gioi han tam quan trong E(m(x)-m(x~))^2 / V voi PI_1/V cua kNN. tau^2 / Var X_j in {0, .05, .3, 1}.
MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.spatial import cKDTree
from matern_grid import matern_sampler
from chung import folds_random
t0 = time.time(); out = open('ket_qua/k14_nugget.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
m = 96; smp, _ = matern_sampler(m); rng = np.random.default_rng([14, 1216])
F = smp(rng, 6).reshape(6, -1).T          # (m*m, 6): cot 0 = Y, cot 1..5 = X
F = (F - F.mean(0)) / F.std(0)            # chuan hoa theo luoi (V_omega cua Y = 1)
Yg, Xg = F[:, 0], F[:, 1:]; G = len(Yg); V = Yg.var()
def m_tau(Z, tau, chunk=500):
    """m_tau(z) = sum_g Y(g) phi(z - X(g)) / sum_g phi(z - X(g)) (S deu tren luoi)."""
    outv = np.empty(len(Z))
    for i in range(0, len(Z), chunk):
        d2 = ((Z[i:i + chunk, None, :] - Xg[None]) ** 2).sum(2); w = -d2 / (2 * tau * tau); w -= w.max(1, keepdims=True)
        e = np.exp(w); outv[i:i + chunk] = e @ Yg / e.sum(1)
    return outv
pr('# k14: luoi %dx%d, p=5, V=%.3f; cot: tau^2 | R2 cong thuc (se) | R2 CV kNN (se, 10 lan) | gioi han PI/V (se) | PI_1/V kNN (se)' % (m, m, V))
for tau2 in (0., .05, .3, 1.):
    tau = np.sqrt(tau2); M = 3000
    if tau2 > 0:
        S = rng.integers(G, size=M); x = Xg[S] + tau * rng.standard_normal((M, 5)); mx = m_tau(x, tau)
        R2f = mx.var() / V; se_f = np.sqrt(2 / M) * R2f
        S2 = rng.integers(G, size=M); xt = x.copy(); xt[:, 0] = Xg[S2, 0] + tau * rng.standard_normal(M); mt = m_tau(xt, tau)
        PIf = ((mx - mt) ** 2).mean() / V; se_p = ((mx - mt) ** 2).std() / np.sqrt(M) / V
    else:
        R2f, se_f, PIf, se_p = 1.0, 0., np.nan, np.nan
    n = 6400; k = int(round(n ** .4)); r2s, pis = [], []
    for rep in range(10):
        S = rng.integers(G, size=n); x = Xg[S] + tau * rng.standard_normal((n, 5)); y = Yg[S]; f = folds_random(n, rng)
        h = np.empty(n); b = np.empty(n); D = np.empty(n)
        for g in range(5):
            te = f == g; tr = ~te; T = cKDTree(x[tr]); h[te] = y[tr][T.query(x[te], k=k)[1]].mean(1); b[te] = y[tr].mean()
            Z = x[te].copy(); Z[:, 0] = rng.permutation(Z[:, 0]); D[te] = (y[te] - y[tr][T.query(Z, k=k)[1]].mean(1)) ** 2 - (y[te] - h[te]) ** 2
        r2s.append(1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum()); pis.append(D.mean() / V)
    r2s, pis = np.array(r2s), np.array(pis)
    pr('tau2=%.2f | %.3f (%.3f) | %.3f (%.3f) | %.3f (%.3f) | %.3f (%.3f)   (%.0f s)' % (tau2, R2f, se_f, r2s.mean(), r2s.std(ddof=1) / np.sqrt(10), PIf, se_p, pis.mean(), pis.std(ddof=1) / np.sqrt(10), time.time() - t0))
pr('# thoi gian %.1f s' % (time.time() - t0))
