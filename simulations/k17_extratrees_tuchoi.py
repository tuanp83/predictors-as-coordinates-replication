"""k17 (Dinh ly nhat quan ExtraTrees): cung lan the hien k16. Voi moi n, khop ExtraTrees (100 cay, max_features=1,
bootstrap=False, min_samples_leaf=5) tren 80% mau; voi 2000 diem truy van moi (vi tri deu), theo duong di trong
moi cay va dem: ty le (cay, diem) gap mot nut bi bo phep chia (la co >= 2k diem) o do sau <= 3 va <= 6; do sau
trung binh cua la; khoang cach vi tri lon nhat tu diem truy van toi diem huan luyen trong la (trung vi, phan vi 90).
MOT tien trinh, BLAS mot luong, n_jobs=1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from sklearn.ensemble import ExtraTreesRegressor
t0 = time.time(); out = open('ket_qua/k17_extratrees_tuchoi.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]; loc = (np.arange(G) + .5) / G
k = 5; M = 100
pr('k17: Brown d=1, p=3, luoi 2^17; ExtraTrees M=%d, min_samples_leaf=%d; 2000 diem truy van' % (M, k))
pr('Cot: n | bo chia o do sau<=3 | <=6 | do sau la TB | khoang cach vi tri lon nhat trong la: trung vi, phan vi 90')
for n in (500, 2000, 8000, 32000, 128000):
    rg = np.random.default_rng(100 + n); idx = rg.choice(G, n, replace=False); tr = idx[rg.random(n) < .8]
    et = ExtraTreesRegressor(n_estimators=M, max_features=1, bootstrap=False, min_samples_leaf=k, n_jobs=1,
                             random_state=int(rg.integers(2 ** 31))).fit(Xg[tr], Yg[tr])
    q = rg.integers(G, size=2000); Z = Xg[q]
    r3 = r6 = 0.; dep = []; dist = []
    for e in et.estimators_:
        T = e.tree_; P = e.decision_path(Z).tocsr(); lf = e.apply(Z); lftr = e.apply(Xg[tr])
        rej = (T.children_left == -1) & (T.n_node_samples >= 2 * k)
        depth = np.zeros(T.node_count, int)
        for v in range(T.node_count):
            if T.children_left[v] != -1: depth[T.children_left[v]] = depth[T.children_right[v]] = depth[v] + 1
        hit3 = np.zeros(len(q), bool); hit6 = np.zeros(len(q), bool)
        for i in range(len(q)):
            nodes = P.indices[P.indptr[i]:P.indptr[i + 1]]
            rr = nodes[rej[nodes]]
            if len(rr): hit3[i] = (depth[rr] <= 3).any(); hit6[i] = (depth[rr] <= 6).any()
        r3 += hit3.mean() / M; r6 += hit6.mean() / M; dep.append(depth[lf].mean())
        # khoang cach vi tri: voi 200 diem truy van dau
        o = np.argsort(lftr); sl = lftr[o]; st = loc[tr][o]
        for i in range(200):
            a, b = np.searchsorted(sl, lf[i]), np.searchsorted(sl, lf[i], 'right'); dist.append(np.abs(st[a:b] - loc[q[i]]).max())
    dist = np.array(dist)
    pr('%6d | %.4f | %.4f | %.1f | %.4f %.4f   (%.0f s)' % (n, r3, r6, np.mean(dep), np.median(dist), np.quantile(dist, .9), time.time() - t0))
