"""k19 (Dinh ly rung CART, can duoi tung bien): cung lan the hien k16 (d=1, Brown, p=3, luoi 2^17, sigma=0).
(1) Tieu chi goc quan the Delta_j(theta) = P_L P_R (m_L - m_R)^2 tren luoi: diem cuc dai theta*_j, khoang cach toi
    gia tri cuc dai dia phuong thu hai (do duy nhat), vi tri X_j(s*). (2) RandomForestRegressor(max_features=1,
    min_samples_leaf=5, bootstrap=True, 100 cay) theo n: nguong goc cua cac cay cat goc theo j (trung vi, IQR so
    voi theta*_j), PI_j/V, E_n/V. MOT tien trinh, BLAS mot luong, n_jobs=1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from sklearn.ensemble import RandomForestRegressor
t0 = time.time(); out = open('ket_qua/k19_cart_goc.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var(); p = 3; M = 100; K = 5; ist = int(np.argmax(Yg))
pr('k19: Brown d=1, p=3, luoi 2^17, sigma=0, V=%.4f; s*=%.4f' % (V, (ist + .5) / G))
theta = {}
for j in range(p):
    o = np.argsort(Xg[:, j]); xs = Xg[o, j]; ys = Yg[o]; c = np.cumsum(ys); S = c[-1]
    k = np.arange(1, G); PL = k / G; SL = c[:-1] / G; D = (SL - PL * S / G) ** 2 / (PL * (1 - PL))
    i = int(np.argmax(D)); th = (xs[i] + xs[i + 1]) / 2; theta[j] = th; R = xs[-1] - xs[0]
    # cuc dai thu hai: ngoai lan can 2% khoang gia tri
    far = np.abs((xs[:-1] + xs[1:]) / 2 - th) > .02 * R
    pr('j=%d: theta*=%.4f (vi tri tuong doi %.3f), Delta*/V=%.4f, cuc dai ngoai lan can 2%%: %.4f (ty le %.3f); X_j(s*) vi tri %.3f, |theta*-X_j(s*)|/R=%.3f'
       % (j + 1, th, (th - xs[0]) / R, D[i] / V, D[far].max() / V, D[far].max() / D[i], (Xg[ist, j] - xs[0]) / R, abs(th - Xg[ist, j]) / R))
pr('Cot: n | lan lap | E_n/V | PI_j/V | ty le goc theo j | nguong goc theo j: (trung vi - theta*)/R, IQR/R')
for n, Rr in ((500, 6), (2000, 6), (8000, 4), (32000, 2)):
    res = []
    for r in range(Rr):
        rg = np.random.default_rng(9000 + 17 * r + n); idx = rg.choice(G, n, replace=False); x = Xg[idx]; y = Yg[idx]
        f = rg.permutation(n) % K; h = np.empty(n); D = np.zeros((n, p)); thr = {j: [] for j in range(p)}; root = np.zeros(p)
        for g in range(K):
            te = f == g; tr = ~te
            rf = RandomForestRegressor(n_estimators=M, max_features=1, min_samples_leaf=5, n_jobs=1,
                                       random_state=int(rg.integers(2 ** 31))).fit(x[tr], y[tr])
            h[te] = rf.predict(x[te])
            for e in rf.estimators_:
                fj = e.tree_.feature[0]
                if fj >= 0: thr[fj].append(e.tree_.threshold[0]); root[fj] += 1 / M / K
            for j in range(p):
                Z = x[te].copy(); Z[:, j] = rg.permutation(Z[:, j]); D[te, j] = (y[te] - rf.predict(Z)) ** 2 - (y[te] - h[te]) ** 2
        res.append((((y - h) ** 2).mean() / V, D.mean(0) / V, root, thr))
    En = np.mean([a[0] for a in res]); PI = np.mean([a[1] for a in res], 0); RT = np.mean([a[2] for a in res], 0)
    s = []
    for j in range(p):
        tt = np.concatenate([a[3][j] for a in res]); R = Xg[:, j].max() - Xg[:, j].min()
        q = np.quantile(tt, [.25, .5, .75]); s.append('%+.3f/%.3f' % ((q[1] - theta[j]) / R, (q[2] - q[0]) / R))
    pr('%6d | %d | %.3f | %s | %s | %s   (%.0f s)' % (n, Rr, En, ' '.join('%.3f' % v for v in PI), ' '.join('%.2f' % v for v in RT), ' '.join(s), time.time() - t0))
