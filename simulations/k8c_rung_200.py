"""k8c (Bang rung): phan (c) cua k8 voi R = 200 lan lap o n = 400 va n = 1600,
bao cao trung binh va sai so chuan Monte Carlo. Thiet ke, bo hoc va tham so giu nguyen nhu k8 (c).
MOT tien trinh, BLAS mot luong, n_jobs=1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from chung import cov_LB, chol, std, folds_random, folds_block
t0 = time.time()
out = open('ket_qua/k8c_rung_200.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
# ---------------- bo hoc: fit(Xtr, ytr, seed) -> ham du bao ----------------
def f_knn(X, y, seed):
    k = int(round(len(y) ** .4)); T = cKDTree(X)
    return lambda Z: y[T.query(Z, k=k)[1]].mean(1)
def f_et(X, y, seed):
    m = ExtraTreesRegressor(n_estimators=100, max_features=1, bootstrap=False, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(X, y)
    return m.predict
def f_rf(X, y, seed):
    m = RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(X, y)
    return m.predict
def f_honest(X, y, seed, M=100):
    rng = np.random.default_rng(seed); trees = []
    for b in range(M):
        p = rng.permutation(len(y)); I1, I2 = p[:len(y) // 2], p[len(y) // 2:]
        t = DecisionTreeRegressor(max_features=0.33, min_samples_leaf=5, random_state=int(rng.integers(1 << 30))).fit(X[I1], y[I1])
        l2 = t.apply(X[I2]); nl = t.tree_.node_count
        s = np.bincount(l2, y[I2], minlength=nl); c = np.bincount(l2, minlength=nl)
        val = np.where(c > 0, s / np.maximum(c, 1), y[I2].mean()); trees.append((t, val))
    return lambda Z: np.mean([v[t.apply(Z)] for t, v in trees], 0)
def f_centered(X, y, seed, M=100):
    """Rung trung tam (Biau 2012): moi nut chon toa do ngau nhien, chia o trung diem; do sau k: 2^k ~ n/8.
    Dau vao duoc dua ve [0,1]^p bang Phi (X da chuan hoa toan cuc, khong dung y). La rong -> trung binh huan luyen."""
    rng = np.random.default_rng(seed); n, p = X.shape; k = max(1, int(np.floor(np.log2(n / 8))))
    coords = rng.integers(p, size=(M, 2 ** (k + 1)))
    def leaf(Z, c):
        U = norm.cdf(Z); lo = np.zeros_like(U); hi = np.ones_like(U); node = np.ones(len(U), int)
        for _ in range(k):
            j = c[node]; r = np.arange(len(U)); mid = .5 * (lo[r, j] + hi[r, j]); right = U[r, j] >= mid
            lo[r[right], j[right]] = mid[right]; hi[r[~right], j[~right]] = mid[~right]; node = 2 * node + right
        return node
    tabs = []
    for b in range(M):
        l = leaf(X, coords[b]); s = np.bincount(l, y, minlength=2 ** (k + 1)); c = np.bincount(l, minlength=2 ** (k + 1))
        tabs.append(np.where(c > 0, s / np.maximum(c, 1), y.mean()))
    return lambda Z: np.mean([tabs[b][leaf(Z, coords[b])] for b in range(M)], 0)
HOC = (('kNN', f_knn), ('rung trung tam', f_centered), ('ExtraTrees K=1', f_et), ('rung trung thuc', f_honest), ('rung Breiman', f_rf))

def cv(F, y, f, fit, seed, perm_rng=None):
    n = len(y); h = np.empty(n); b = np.empty(n); D = None
    if perm_rng is not None: D = np.zeros((n, F.shape[1]))
    for g in np.unique(f):
        te = f == g; tr = ~te; pred = fit(F[tr], y[tr], seed + int(g))
        h[te] = pred(F[te]); b[te] = y[tr].mean()
        if perm_rng is not None:
            for j in range(F.shape[1]):
                Z = F[te].copy(); Z[:, j] = perm_rng.permutation(Z[:, j]); D[te, j] = (y[te] - pred(Z)) ** 2 - (y[te] - h[te]) ** 2
    R2 = 1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum()
    if D is None: return R2
    base = ((y - b) ** 2).mean(); t = D.mean(0) / (D.std(0) / np.sqrt(n))
    return R2, (D.mean(0) / base).mean(), (t > 1.645).mean()


pr('(c) Levy-Brown d=2, p=5, y doc lap x, sigma=0. Cot: R2(x) | R2(s) | PI/co so | bac bo t>1.645 | R2 khoi 5x5 (x); (se)')
for n, R in ((400, 200), (1600, 200)):
    res = {lab: [] for lab, _ in HOC}
    for r in range(R):
        rng = np.random.default_rng([n, r, 8, 1216]); s = rng.random((n, 2)); F = chol(cov_LB(s)) @ rng.standard_normal((n, 6))
        y = F[:, 0]; X = std(F[:, 1:]); S2 = std(s); fr = folds_random(n, rng); fb = folds_block(s, 5, rng)
        for lab, fit in HOC:
            a = cv(X, y, fr, fit, 100 * r, np.random.default_rng([r, 7])); b = cv(S2, y, fr, fit, 100 * r); c = cv(X, y, fb, fit, 100 * r)
            res[lab].append((a[0], b, a[1], a[2], c))
        if r % 10 == 9: print('  n=%d rep=%d t=%.0f s' % (n, r + 1, time.time() - t0), flush=True)
    for lab, _ in HOC:
        A = np.array(res[lab]); m = A.mean(0); se = A.std(0, ddof=1) / np.sqrt(len(A))
        pr('  n=%4d R=%3d %-16s | ' % (n, R, lab) + ' | '.join('%.3f(%.3f)' % (m[i], se[i]) for i in range(5)))
    pr('# thoi gian %.1f s' % (time.time() - t0))
