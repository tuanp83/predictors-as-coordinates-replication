"""k20: lap lai Bang tab:codinh phan A (kNN) va B (rung trung tam) voi R=20 lan lap moi n<=64000, cung lan the hien (seed 20261213), kem sai so chuan. MOT tien trinh."""

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.spatial import cKDTree
from chung import cov_LB, chol
t0 = time.time()
out = open('ket_qua/k20_lap20.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()

def bounds(Xg, Yg, rng, M, tau, kq=200):
    """L, U, T, chi so khong duy nhat, tren tap vi tri Xg (G x p), Yg (G)."""
    G, p = Xg.shape; T = cKDTree(Xg)
    i = rng.integers(G, size=M); i2 = rng.integers(G, size=M)
    res = []
    for j in range(p):
        Z = Xg[i].copy(); Z[:, j] = Xg[i2, j]
        dd, idx = T.query(Z, k=kq)
        ok = dd <= dd[:, :1] + tau
        Yn = np.where(ok, Yg[idx], np.nan)
        lo, hi = np.nanmin(Yn, 1), np.nanmax(Yn, 1); y0 = Yg[i]
        L = np.maximum.reduce([lo - y0, y0 - hi, 0 * y0]) ** 2
        U = np.maximum((y0 - lo) ** 2, (y0 - hi) ** 2)
        Tv = (y0 - Yg[idx[:, 0]]) ** 2
        same = (idx[:, 0] == i).mean()          # ti le diem gan nhat chinh la S
        full = ok[:, -1].mean()                 # ti le tran kq (Gamma_tau rong)
        res.append((L.mean(), U.mean(), Tv.mean(), same, full, dd[:, 0].mean()))
    return np.array(res)

def pi_knn(Xp, Yp, rng, n, sig, K=5):
    G, p = Xp.shape; idx = rng.choice(G, size=n, replace=False)
    x = Xp[idx]; y = Yp[idx] + sig * rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    f = rng.permutation(n) % K; k = int(round(n ** 0.4))
    d = np.zeros((n, p)); base = np.empty(n); e0 = np.empty(n)
    for g in range(K):
        te = f == g; tr = ~te; T = cKDTree(x[tr])
        h = y[tr][T.query(x[te], k=k)[1]].mean(1); e0[te] = (y[te] - h) ** 2; base[te] = (y[te] - y[tr].mean()) ** 2
        for j in range(p):
            Z = x[te].copy(); Z[:, j] = rng.permutation(Z[:, j])
            d[te, j] = (y[te] - y[tr][T.query(Z, k=k)[1]].mean(1)) ** 2 - e0[te]
    PI = d.mean(0); t = PI / (d.std(0) / np.sqrt(n))
    return PI, t, e0.mean(), base.mean()

from scipy.stats import norm
# ---------------- Phan A: d = 1 ----------------
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0)
Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var()
pr('PHAN A: d=1, Brown, p=3, luoi G=%d, mot lan the hien co dinh; V_omega=%.4f' % (G, V))
for sig in (0.0, 0.3):
    pr('  kNN sigma=%.1f: n | k | R | PI_j/V (j=1,2,3) (se tung j) | ty le bac bo' % sig)
    for n in (500, 2000, 8000, 32000, 64000):
        R = 20; rr = [pi_knn(Xg, Yg, np.random.default_rng([n, r, int(10 * sig), 20]), n, sig) for r in range(R)]
        PI = np.array([x[0] for x in rr]) / V; tt = np.array([x[1] for x in rr]); se = PI.std(0, ddof=1) / np.sqrt(R)
        pr('    n=%5d k=%3d R=%d | %.3f %.3f %.3f | (%.3f %.3f %.3f) | %.2f   (%.0f s)' % (n, int(round(n ** .4)), R, *PI.mean(0), *se, (tt > 1.645).mean(), time.time() - t0))
def leaves(Uq, coords, k):
    lo = np.zeros_like(Uq); hi = np.ones_like(Uq); node = np.ones(len(Uq), np.int64); r = np.arange(len(Uq))
    for _ in range(k):
        j = coords[node]; mid = .5 * (lo[r, j] + hi[r, j]); right = Uq[r, j] >= mid
        lo[r[right], j[right]] = mid[right]; hi[r[~right], j[~right]] = mid[~right]; node = 2 * node + right
    return node

def forest_fit(Utr, ytr, rngf, k, M=20):
    trees = []
    for b in range(M):
        c = rngf.integers(p, size=2 ** (k + 1)); l = leaves(Utr, c, k)
        s = np.bincount(l, ytr, minlength=2 ** (k + 1)); n_ = np.bincount(l, minlength=2 ** (k + 1)); trees.append((c, s, n_))
    ybar = ytr.mean()
    def pred(Uq):
        P = np.zeros(len(Uq)); NE = np.zeros(len(Uq))
        for c, s, n_ in trees:
            l = leaves(Uq, c, k); ne = n_[l] > 0; P += np.where(ne, s[l] / np.maximum(n_[l], 1), ybar); NE += ne
        return P / M, NE / M
    return pred

def run(n, seed):
    rg = np.random.default_rng(seed); idx = rg.choice(G, n, replace=False); u = U[idx]; y = Yg[idx]; s = loc[idx]
    k = int(np.floor(np.log2(n / 8))); res = {}
    for kind in ('nn', 'khoi'):
        f = rg.permutation(n) % 5 if kind == 'nn' else np.minimum((s * 5).astype(int), 4)
        h = np.empty(n); b = np.empty(n); D = np.zeros((n, p)); NEf = np.zeros((n, p))
        for g in range(5):
            te = f == g; tr = ~te; pred = forest_fit(u[tr], y[tr], rg, k)
            h[te], _ = pred(u[te]); b[te] = y[tr].mean()
            if kind == 'nn':
                for j in range(p):
                    Z = u[te].copy(); Z[:, j] = rg.permutation(Z[:, j]); pz, ne = pred(Z)
                    D[te, j] = (y[te] - pz) ** 2 - (y[te] - h[te]) ** 2; NEf[te, j] = ne
        R2 = 1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum()
        if kind == 'nn':
            t = D.mean(0) / (D.std(0) / np.sqrt(n)); res['nn'] = (R2, D.mean(0) / V, NEf.mean(0), (t > 1.645).mean())
        else: res['khoi'] = R2
    return res, k

pr('Rung trung tam, cung truong; cot: n | k | R | R2 ngau nhien (se) | PI_j/V (se) | ty le la khong rong | bac bo | R2 5 khoi (se)')
U = norm.cdf((Xg - Xg.mean(0)) / Xg.std(0)); p = 3; loc = (np.arange(G) + .5) / G
for n in (500, 2000, 8000, 32000, 64000):
    R = 20; rr = [run(n, [n, r, 10, 20]) for r in range(R)]; k = rr[0][1]
    R2 = np.array([x[0]['nn'][0] for x in rr]); PI = np.array([x[0]['nn'][1] for x in rr]); NE = np.mean([x[0]['nn'][2] for x in rr], 0)
    rej = np.mean([x[0]['nn'][3] for x in rr]); Rk = np.array([x[0]['khoi'] for x in rr]); s = lambda A: A.std(0, ddof=1) / np.sqrt(R)
    pr('  n=%5d k=%2d R=%d | %.3f (%.3f) | %.3f %.3f %.3f (%.3f %.3f %.3f) | %.3f %.3f %.3f | %.2f | %.3f (%.3f)   (%.0f s)' % (n, k, R, R2.mean(), s(R2), *PI.mean(0), *s(PI), *NE, rej, Rk.mean(), s(Rk), time.time() - t0))
pr('# thoi gian %.1f s' % (time.time() - t0))
