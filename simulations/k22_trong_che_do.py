"""k22: (A) khoi TRONG che do (p-1)H>d cho Bang tab:doichung:
Matern 5/2 (H=1, tam 0.3), d=2, p=5, (p-1)H=4>2, y doc lap x, sigma=0, rung Breiman nhu k21; PI, CPI, LOCO, SMDA.
Du kien ghi TRUOC khi chay (theo Nhan xet rem:loco): LOCO giam ve 0 khi n tang; CPI giam manh; PI tu do van duong.
(B) PIMP (Altmann va cs. 2010): hoan vi vec to y S=50 lan, hoc lai, tam quan trong hoan vi ngoai gap cua tung bien;
p_j = (1 + #{null_j >= quan sat_j})/(S+1) (uoc luong phi tham so cua bai goc); bac bo khi p_j <= 0.05.
Du kien ghi TRUOC: hoan vi y pha cau truc khong gian cua y, nen PIMP cung bac bo sai nhieu.
Bao cao moi ket qua, ke ca trai du kien. MOT tien trinh, BLAS mot luong, n_jobs=1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
import sys, time, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from chung import cov_M52, chol, std, folds_random
t0 = time.time()
A_R = [int(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else [100, 100]
P_R = [int(a) for a in sys.argv[2].split(',')] if len(sys.argv) > 2 else [40, 20]
S_PIMP = int(sys.argv[3]) if len(sys.argv) > 3 else 50
TAG = sys.argv[4] if len(sys.argv) > 4 else 'chinh'
R_LIST = list(zip([400, 1600], A_R))
out = open('ket_qua/k22_trong_che_do_%s.txt' % TAG, 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()

def proj_tree(Z, j, left, right, feat, thr, lsum, lcnt, ybar):
    """Du bao cua mot cay khi bo bien j: tong y / tong so diem tren cac la dat duoc khi bo qua cac nut chia theo j.
    Duyet nut theo chi so (sklearn danh so cha truoc con), vector hoa theo diem kiem tra."""
    nn = len(left); reach = np.zeros((nn, Z.shape[0]), bool); reach[0] = True; s = np.zeros(Z.shape[0]); c = np.zeros(Z.shape[0])
    for node in range(nn):
        rch = reach[node]
        if not rch.any(): continue
        if left[node] == -1:
            s += rch * lsum[node]; c += rch * lcnt[node]
        elif feat[node] == j:
            reach[left[node]] |= rch; reach[right[node]] |= rch
        else:
            go = Z[:, feat[node]] <= thr[node]; reach[left[node]] |= rch & go; reach[right[node]] |= rch & ~go
    return np.where(c > 0, s / np.maximum(c, 1), ybar)

def fit_rf(X, y, seed):
    return RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(X, y)

def smda_pred(m, Xtr, ytr, Z, j):
    P = np.zeros(len(Z)); ybar = ytr.mean()
    for t in m.estimators_:
        tr = t.tree_; l = t.apply(Xtr); nn = tr.node_count
        lsum = np.bincount(l, ytr, minlength=nn); lcnt = np.bincount(l, minlength=nn).astype(np.float64)
        P += proj_tree(Z, j, tr.children_left.astype(np.int64), tr.children_right.astype(np.int64), tr.feature.astype(np.int64),
                       tr.threshold, lsum, lcnt, ybar)
    return P / len(m.estimators_)

def one(n, r):
    rng = np.random.default_rng([n, r, 22, 1217]); s = rng.random((n, 2)); F = chol(cov_M52(s)) @ rng.standard_normal((n, 6))
    y = F[:, 0]; X = std(F[:, 1:]); p = X.shape[1]; f = folds_random(n, rng); prng = np.random.default_rng([r, 22])
    D = {k: np.zeros((n, p)) for k in ('PI', 'CPI', 'LOCO', 'SMDA')}; base = np.empty(n)
    for g in np.unique(f):
        te = f == g; tr = ~te; m = fit_rf(X[tr], y[tr], 100 * r + int(g)); h = m.predict(X[te]); e0 = (y[te] - h) ** 2
        base[te] = (y[te] - y[tr].mean()) ** 2
        for j in range(p):
            Z = X[te].copy(); Z[:, j] = prng.permutation(Z[:, j]); D['PI'][te, j] = (y[te] - m.predict(Z)) ** 2 - e0
            o = np.delete(np.arange(p), j)
            cell = DecisionTreeRegressor(min_samples_leaf=20, random_state=0).fit(X[te][:, o], X[te][:, j]).apply(X[te][:, o])
            Z = X[te].copy(); zj = Z[:, j].copy()
            for c in np.unique(cell):
                ii = np.where(cell == c)[0]; zj[ii] = zj[prng.permutation(ii)]
            Z[:, j] = zj; D['CPI'][te, j] = (y[te] - m.predict(Z)) ** 2 - e0
            m2 = fit_rf(X[tr][:, o], y[tr], 100 * r + int(g) + 50); D['LOCO'][te, j] = (y[te] - m2.predict(X[te][:, o])) ** 2 - e0
            D['SMDA'][te, j] = (y[te] - smda_pred(m, X[tr], y[tr], X[te], j)) ** 2 - e0
    res = {}
    for k, d in D.items():
        t = d.mean(0) / (d.std(0) / np.sqrt(n)); res[k] = ((d.mean(0) / base.mean()).mean(), (t > 1.645).mean())
    return res

pr('k22 (A): Matern 5/2 tam 0.3, d=2, p=5, y doc lap x, sigma=0, rung Breiman. Cot: thuoc do | TB (thuoc do / rui ro co so) (se) | ty le bac bo t>1.645 tren 5 bien (se)')
for n, R in R_LIST:
    A = {k: [] for k in ('PI', 'CPI', 'LOCO', 'SMDA')}
    for r in range(R):
        res = one(n, r)
        for k in A: A[k].append(res[k])
        if r % 5 == 4: print('  n=%d rep=%d t=%.0f s' % (n, r + 1, time.time() - t0), flush=True)
    for k in A:
        M = np.array(A[k]); m = M.mean(0); se = M.std(0, ddof=1) / np.sqrt(R)
        pr('  n=%4d R=%3d %-5s | %.3f (%.3f) | %.3f (%.3f)' % (n, R, k, m[0], se[0], m[1], se[1]))
    pr('# thoi gian %.1f s' % (time.time() - t0))

def cv_pi(X, y, f, r, prng):
    n, p = X.shape; d = np.zeros((n, p))
    for g in np.unique(f):
        te = f == g; tr = ~te; m = fit_rf(X[tr], y[tr], 100 * r + int(g)); e0 = (y[te] - m.predict(X[te])) ** 2
        for j in range(p):
            Z = X[te].copy(); Z[:, j] = prng.permutation(Z[:, j]); d[te, j] = (y[te] - m.predict(Z)) ** 2 - e0
    return d.mean(0)

pr('k22 (B): PIMP, Matern 5/2, d=2, p=5, S=%d hoan vi y. Cot: n | R | ty le bac bo p_j<=0.05 tren 5 bien (se) | ' % S_PIMP)
for n, R in zip([400, 1600], P_R):
    rej = []; rejt = []
    for r in range(R):
        rng = np.random.default_rng([n, r, 22, 1217]); s = rng.random((n, 2)); F = chol(cov_M52(s)) @ rng.standard_normal((n, 6))
        y = F[:, 0]; X = std(F[:, 1:]); f = folds_random(n, rng); prng = np.random.default_rng([r, 2205])
        obs = cv_pi(X, y, f, r, prng)
        null = np.array([cv_pi(X, prng.permutation(y), f, r, prng) for _ in range(S_PIMP)])
        pj = (1 + (null >= obs).sum(0)) / (S_PIMP + 1); rej.append((pj <= 0.05).mean())
        print('  PIMP n=%d rep=%d t=%.0f s' % (n, r + 1, time.time() - t0), flush=True)
    rej = np.array(rej)
    pr('  n=%4d R=%3d PIMP | %.3f (%.3f)' % (n, R, rej.mean(), rej.std(ddof=1) / np.sqrt(R) if R > 1 else 0))
    pr('# thoi gian %.1f s' % (time.time() - t0))
