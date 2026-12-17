"""k8 (Muc rung ngau nhien): 
 (a) ExtraTrees cua sklearn voi max_features=1, bootstrap=False: cau truc cay (la cua moi diem) co doi khi doi y khong?
     So voi RandomForest (Breiman).  -> kiem dieu kien 'duong chia khong dung y' cua Menh de kriging-rung.
 (b) Menh de kriging-rung: rui ro CV ky vong (theo Y) cua ExtraTrees(max_features=1) = (1/n) sum a_i' K a_i,
     voi trong so tinh tu la cay; so voi Monte Carlo (fit lai rung cho moi Y moi).
 (c) So sanh bo hoc khi y doc lap x (Levy-Brown, d=2, p=5): kNN, rung trung tam (centered, duong chia khong dung du lieu),
     ExtraTrees(max_features=1), rung trung thuc (honest: chia tren mot nua, gia tri la tu nua kia), rung Breiman.
     Chi so: R2(x), R2(s), PI/co so, ty le bac bo t>1.645, R2 chia khoi 5x5."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from chung import cov_LB, chol, std, folds_random, folds_block
t0 = time.time()
out = open('ket_qua/k8_rung_ngau_nhien.txt', 'w')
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

# ---------------- (a) cau truc khong doi theo y ----------------
rng = np.random.default_rng(1)
n = 400; s = rng.random((n, 2)); L = chol(cov_LB(s)); X = std(L @ rng.standard_normal((n, 5)))
y1, y2 = L @ rng.standard_normal(n), rng.standard_normal(n) ** 3
for lab, M in (('ExtraTrees max_features=1', lambda: ExtraTreesRegressor(n_estimators=50, max_features=1, bootstrap=False, min_samples_leaf=5, random_state=3, n_jobs=1)),
               ('RandomForest (Breiman)', lambda: RandomForestRegressor(n_estimators=50, max_features=0.33, min_samples_leaf=5, random_state=3, n_jobs=1))):
    A1 = M().fit(X, y1).apply(X); A2 = M().fit(X, y2).apply(X)
    pr('(a) %-26s: ty le (diem, cay) cung nut la khi doi y: %.4f' % (lab, (A1 == A2).mean()))

# ---------------- (b) cong thuc kriging cho ExtraTrees K=1 ----------------
def W_forest(X, f, seed, M=50):
    n = len(X); W = np.zeros((n, n))
    for g in np.unique(f):
        te = np.where(f == g)[0]; tr = np.where(f != g)[0]
        m = ExtraTreesRegressor(n_estimators=M, max_features=1, bootstrap=False, min_samples_leaf=5, random_state=seed + int(g), n_jobs=1).fit(X[tr], np.zeros(len(tr)) + rng.standard_normal(len(tr)))
        Atr = m.apply(X[tr]); Ate = m.apply(X[te])
        for b in range(M):
            same = (Ate[:, b][:, None] == Atr[:, b][None]); W[np.ix_(te, tr)] += same / same.sum(1, keepdims=True) / M
    return W
for kind_f, lab in ((folds_random(n, np.random.default_rng(5)), 'ngau nhien'), (folds_block(s, 5, np.random.default_rng(5)), 'khoi 5x5')):
    for sig in (0., .5):
        K = cov_LB(s) + sig ** 2 * np.eye(n); W = W_forest(X, kind_f, 11)
        A = np.eye(n) - W; formula = np.einsum('ij,jk,ik->i', A, K, A).mean()
        Lk = chol(K); mc = []
        rmc = np.random.default_rng(99)
        for r in range(150):
            yy = Lk @ rmc.standard_normal(n); h = np.empty(n)
            for g in np.unique(kind_f):
                te = kind_f == g; tr = ~te
                h[te] = ExtraTreesRegressor(n_estimators=50, max_features=1, bootstrap=False, min_samples_leaf=5, random_state=11 + int(g), n_jobs=1).fit(X[tr], yy[tr]).predict(X[te])
            mc.append(((yy - h) ** 2).mean())
        mc = np.array(mc)
        pr('(b) chia %-10s sigma=%.1f: cong thuc %.5f | MC %.5f (se %.5f) | |chenh|/se = %.2f' % (lab, sig, formula, mc.mean(), mc.std() / np.sqrt(len(mc)), abs(formula - mc.mean()) / (mc.std() / np.sqrt(len(mc)))))
pr('# thoi gian (a)-(b) %.1f s' % (time.time() - t0))

# ---------------- (c) so sanh bo hoc ----------------
pr('(c) Levy-Brown d=2, p=5, y doc lap x, sigma=0. Cot: R2(x) | R2(s) | PI/co so | bac bo t>1.645 | R2 khoi 5x5 (x)')
for n, R in ((400, 12), (1600, 4)):
    res = {lab: [] for lab, _ in HOC}
    for r in range(R):
        rng = np.random.default_rng([n, r, 8]); s = rng.random((n, 2)); F = chol(cov_LB(s)) @ rng.standard_normal((n, 6))
        y = F[:, 0]; X = std(F[:, 1:]); S2 = std(s); fr = folds_random(n, rng); fb = folds_block(s, 5, rng)
        for lab, fit in HOC:
            a = cv(X, y, fr, fit, 100 * r, np.random.default_rng(r)); b = cv(S2, y, fr, fit, 100 * r); c = cv(X, y, fb, fit, 100 * r)
            res[lab].append((a[0], b, a[1], a[2], c))
    for lab, _ in HOC:
        m = np.array(res[lab]).mean(0); pr('  n=%4d R=%2d %-16s | %.3f | %.3f | %.3f | %.2f | %.3f' % ((n, R, lab) + tuple(m)))
    pr('# thoi gian %.1f s' % (time.time() - t0))
