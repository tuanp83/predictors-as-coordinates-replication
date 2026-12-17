"""k11 (Dinh ly rungR0, kiem so lon hon k10): rung trung tam (lop R0) tren MOT lan the hien co dinh,
d=1, Brown, p=3 (pH=1.5>1), luoi 2^20 (min hon k10: 2^17), seed 20261214. Lan the hien KHAC k10.
Thuat toan giong het k10: Phi co dinh (chuan hoa theo luoi roi lay ham phan phoi chuan), do sau
k = floor(log2(n/8)), 20 cay, chia ngau nhien 5 gap va chia 5 khoi lien tiep.
Bao cao: R2 ngau nhien (du doan -> 1), PI_j/V (du doan -> 1), ty le cay co o chua x~ khong rong (du doan -> 0),
R2 chia khoi (du doan -> 0). MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.stats import norm
t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
out = open(os.path.join(here, 'ket_qua', 'k11_rung_R0_luoi_min.txt'), 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 20; rng = np.random.default_rng(20261214)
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

pr('k11: rung trung tam, luoi 2^20, lan the hien moi; V_omega=%.4f. Cot: n | k | R2 ngau nhien | PI_j/V (j=1,2,3) | ty le cay o x~ khong rong | bac bo t | R2 5 khoi' % V)
for n, R in ((64000, 1), (256000, 1), (512000, 1)):
    rr = [run(n, [n, r, 11]) for r in range(R)]; k = rr[0][1]
    R2 = np.mean([a[0]['nn'][0] for a in rr]); PI = np.mean([a[0]['nn'][1] for a in rr], 0); NE = np.mean([a[0]['nn'][2] for a in rr], 0)
    rej = np.mean([a[0]['nn'][3] for a in rr]); Rk = np.mean([a[0]['khoi'] for a in rr])
    pr('n=%6d R=%d k=%2d | %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f | %.2f | %.3f   (%.0f s)' % (n, R, k, R2, *PI, *NE, rej, Rk, time.time() - t0))
pr('# thoi gian %.1f s' % (time.time() - t0))
