"""k16 (Dinh ly thm:extra, ExtraTrees max_features=1): tren CUNG lan the hien co dinh voi k7/k10/k15
(d=1, Brown, p=3, luoi 2^17, seed 20261213), sigma=0. Bo hoc: sklearn ExtraTreesRegressor(n_estimators=100,
max_features=1, bootstrap=False, min_samples_leaf=5), thiet lap Bang tab:rung; x la gia tri tho X(s).
Bao cao theo n: R2 chia ngau nhien, E_n/V (= n^-1 sum (y-yhat)^2 / V vi sigma=0), PI_j/V, bac bo t,
ty le cay co goc cat theo j. Tinh hang so c_{omega,eta} cua chung minh (M=100 co dinh va M->inf) va cac
thanh phan cua no. MOT tien trinh, BLAS mot luong, n_jobs=1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from sklearn.ensemble import ExtraTreesRegressor
t0 = time.time()
out = open('ket_qua/k16_extratrees.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var(); p = 3; M = 100; K = 5
pr('k16: Brown d=1, p=3, luoi 2^17, sigma=0, V_omega=%.4f; ExtraTrees M=%d, max_features=1, min_samples_leaf=5, K=%d' % (V, M, K))

# hang so cua chung minh
ist = int(np.argmax(Yg)); Ys = Yg[ist]
pr('s* = %.5f, Y* = %.4f' % ((ist + .5) / G, Ys))
for j in range(p):
    x = Xg[:, j]; m, Mx = x.min(), x.max(); R = Mx - m; a = x[ist]
    best = None
    for eta in R * np.array([.005, .01, .02, .05, .1, .15, .2]):
        th = np.linspace(m + eta, Mx - eta, 4001); q = ((np.abs(th - a) >= eta).mean() * (R - 2 * eta)) / R
        Ceta = np.abs(x - a) >= eta
        if not Ceta.any() or q <= 0: continue
        Dl = Ys - Yg[Ceta].max(); lam = min((x > Mx - eta).mean(), (x < m + eta).mean())
        res = {}
        for name, tau in (('M=100', 1 / M), ('M->inf', q / (3 * p))):
            B = (Yg > Ys - tau * Dl / 2).mean(); res[name] = B * lam * (tau * Dl / 2) ** 2 / (2 * K) / V
        if best is None or res['M->inf'] > best[1]['M->inf']: best = (eta / R, res, q, Dl / np.sqrt(V), lam)
    e, res, q, Dl, lam = best
    pr('j=%d: a=X_j(s*) o vi tri %.3f trong [m_j,M_j]; eta/R=%.3f, q=%.3f, Delta/sqrt(V)=%.3f, lambda=%.4f; c/V: M=100 %.2e, M->inf %.2e'
       % (j + 1, (a - m) / R, e, q, Dl, lam, res['M=100'], res['M->inf']))

def run(n, seed):
    rg = np.random.default_rng(seed); idx = rg.choice(G, n, replace=False); x = Xg[idx]; y = Yg[idx]
    f = rg.permutation(n) % K; h = np.empty(n); b = np.empty(n); D = np.zeros((n, p)); root = np.zeros(p); leafroot = 0.
    for g in range(K):
        te = f == g; tr = ~te
        et = ExtraTreesRegressor(n_estimators=M, max_features=1, bootstrap=False, min_samples_leaf=5,
                                 n_jobs=1, random_state=int(rg.integers(2 ** 31))).fit(x[tr], y[tr])
        h[te] = et.predict(x[te]); b[te] = y[tr].mean()
        rf = np.array([e.tree_.feature[0] for e in et.estimators_]); root += np.bincount(rf[rf >= 0], minlength=p) / M / K; leafroot += (rf < 0).mean() / K
        for j in range(p):
            Z = x[te].copy(); Z[:, j] = rg.permutation(Z[:, j]); D[te, j] = (y[te] - et.predict(Z)) ** 2 - (y[te] - h[te]) ** 2
    R2 = 1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum(); En = ((y - h) ** 2).mean() / V
    t = D.mean(0) / (D.std(0) / np.sqrt(n))
    return R2, En, D.mean(0) / V, t, root, leafroot

pr('Cot: n | lan lap | R2 ngau nhien | E_n/V | PI_j/V (j=1,2,3) | t trung binh | bac bo t | ty le goc theo j')
for n, Rr in ((500, 10), (2000, 10), (8000, 6), (32000, 3), (64000, 2), (128000, 1)):
    rs = [run(n, 7000 + 31 * r + n) for r in range(Rr)]
    R2 = np.array([r[0] for r in rs]); En = np.array([r[1] for r in rs]); PI = np.array([r[2] for r in rs])
    T = np.array([r[3] for r in rs]); RT = np.array([r[4] for r in rs]); LR = np.mean([r[5] for r in rs])
    se = PI.std(0, ddof=1) / np.sqrt(Rr) if Rr > 1 else np.full(p, np.nan)
    pr('%6d | %2d | %.3f | %.3f | %s | %s | %s | %s   (%.0f s)' % (
        n, Rr, R2.mean(), En.mean(), ' '.join('%.3f(%.3f)' % (a, s) for a, s in zip(PI.mean(0), se)),
        ' '.join('%.1f' % v for v in T.mean(0)), ' '.join('%.2f' % v for v in (T > 1.645).mean(0)),
        ' '.join('%.2f' % v for v in RT.mean(0)), time.time() - t0) + '  goc la: %.3f' % LR)
pr('Tong thoi gian %.0f s' % (time.time() - t0))
