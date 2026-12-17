"""k18 (Dinh ly gioi han chinh xac cua PI_j cho ExtraTrees, lop (E')): Brown d=1, p=5 (pH=2,5>2d: don anh), luoi 2^17,
seed 20261218, sigma=0. Gioi han P_j = E (Y(S) - mbar(S,S'))^2, mbar = trung binh theo cay cua Y(T*), T* la vi tri
ma cay quan the (nguong deu tren khoang cua cac diem luoi trong nut, toa do deu) dua x~ toi (nut con mot diem luoi).
Uoc luong tren 1000 cap (S,S'), 200 cay quan the (M->inf) va 100 cay dau (M=100). So voi PI_j/V cua sklearn
ExtraTreesRegressor(100 cay, max_features=1, bootstrap=False, min_samples_leaf=5) theo n. MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from sklearn.ensemble import ExtraTreesRegressor
t0 = time.time(); out = open('ket_qua/k18_extra_gioihan.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; p = 5; rng = np.random.default_rng(20261218)
W = np.cumsum(rng.standard_normal((G, p + 1)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]; V = Yg.var()
pr('k18: Brown d=1, p=%d, luoi 2^17, sigma=0, V=%.4f' % (p, V))

def pop_tree(Q, seed):
    """Tra ve chi so diem luoi T* cho tung diem truy van Q (m x p) trong cay quan the hat giong seed."""
    res = np.empty(len(Q), np.int64); stack = [(1, np.arange(G), np.arange(len(Q)))]
    while stack:
        pid, idx, qi = stack.pop()
        if len(qi) == 0: continue
        if len(idx) == 1: res[qi] = idx[0]; continue
        g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, pid % (2 ** 63), pid // (2 ** 63)])))
        perm = g.permutation(p); u = g.random(); Xi = Xg[idx]
        lo, hi = Xi.min(0), Xi.max(0); nc = [c for c in perm if hi[c] > lo[c]]
        if not nc: res[qi] = idx[0]; continue
        c = nc[0]; th = lo[c] + u * (hi[c] - lo[c])
        lm = Xi[:, c] <= th; ql = Q[qi, c] <= th
        stack.append((2 * pid, idx[lm], qi[ql])); stack.append((2 * pid + 1, idx[~lm], qi[~ql]))
    return res

rp = np.random.default_rng(18); S = rp.integers(G, size=1000); S2 = rp.integers(G, size=1000)
Qs = []
for j in range(p):
    Z = Xg[S].copy(); Z[:, j] = Xg[S2, j]; Qs.append(Z)
Q = np.vstack(Qs); NT = 200; YT = np.empty((NT, len(Q)))
for b in range(NT): YT[b] = Yg[pop_tree(Q, 5000 + b)]
pr('# cay quan the xong (%.0f s)' % (time.time() - t0))
lim_inf, lim_100 = [], []
for j in range(p):
    sl = slice(j * 1000, (j + 1) * 1000); y = Yg[S]
    lim_inf.append(((y - YT[:, sl].mean(0)) ** 2).mean() / V); lim_100.append(((y - YT[:100, sl].mean(0)) ** 2).mean() / V)
pr('Gioi han P_j/V, M->inf (200 cay): ' + ' '.join('%.3f' % v for v in lim_inf))
pr('Gioi han P_j/V, M=100:            ' + ' '.join('%.3f' % v for v in lim_100))
pr('Cot: n | lan lap | E_n/V | PI_j/V (j=1..5)')
for n, Rr in ((2000, 4), (8000, 3), (32000, 2), (128000, 1)):
    res = []
    for r in range(Rr):
        rg = np.random.default_rng(800 + 13 * r + n); idx = rg.choice(G, n, replace=False); x = Xg[idx]; y = Yg[idx]
        f = rg.permutation(n) % 5; h = np.empty(n); D = np.zeros((n, p))
        for g in range(5):
            te = f == g; tr = ~te
            et = ExtraTreesRegressor(n_estimators=100, max_features=1, bootstrap=False, min_samples_leaf=5, n_jobs=1,
                                     random_state=int(rg.integers(2 ** 31))).fit(x[tr], y[tr])
            h[te] = et.predict(x[te])
            for j in range(p):
                Z = x[te].copy(); Z[:, j] = rg.permutation(Z[:, j]); D[te, j] = (y[te] - et.predict(Z)) ** 2 - (y[te] - h[te]) ** 2
        res.append((((y - h) ** 2).mean() / V, D.mean(0) / V))
    pr('%6d | %d | %.3f | %s   (%.0f s)' % (n, Rr, np.mean([a[0] for a in res]), ' '.join('%.3f' % v for v in np.mean([a[1] for a in res], 0)), time.time() - t0))
