"""k10 (Dinh ly rungR0): rung trung tam (lop R0) tren CUNG lan the hien co dinh voi k7 phan A
(d=1, Brown, p=3, luoi 2^17, seed 20261213). Phi co dinh: x -> Phi((x - TB luoi)/sd luoi), khong phu thuoc mau.
Do sau k = floor(log2(n/8)), 20 cay. Bao cao: R2 chia ngau nhien (du doan -> 1), PI_j/V (du doan -> 1),
ty le cay co o chua x~ KHONG rong (co che chung minh, du doan -> 0), R2 chia 5 khoi lien tiep (du doan -> 0)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.stats import norm
t0 = time.time()
out = open('ket_qua/k10_rung_R0_co_dinh_truong.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var(); U = norm.cdf((Xg - Xg.mean(0)) / Xg.std(0)); p = 3
loc = (np.arange(G) + .5) / G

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

pr('Rung trung tam, cung truong voi k7 phan A; V_omega=%.4f. Cot: n | k | R2 ngau nhien | PI_j/V (j=1,2,3) | ty le cay o x~ khong rong (j=1,2,3) | bac bo t | R2 5 khoi' % V)
for n, R in ((500, 20), (2000, 12), (8000, 6), (32000, 3), (64000, 2)):
    rr = [run(n, [n, r, 10]) for r in range(R)]; k = rr[0][1]
    R2 = np.mean([a[0]['nn'][0] for a in rr]); PI = np.mean([a[0]['nn'][1] for a in rr], 0); NE = np.mean([a[0]['nn'][2] for a in rr], 0)
    rej = np.mean([a[0]['nn'][3] for a in rr]); Rk = np.mean([a[0]['khoi'] for a in rr])
    pr('n=%5d R=%2d k=%2d | %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f | %.2f | %.3f   (%.0f s)' % (n, R, k, R2, *PI, *NE, rej, Rk, time.time() - t0))
pr('# thoi gian %.1f s' % (time.time() - t0))
