"""k4 (Dinh ly R2 va co che): tam quan trong hoan vi (PI) khi y va x doc lap, gap ngau nhien 5.
 (a) co che ngoai gia: khoang cach tu x_kiemtra va tu x~ (cot j bi hoan vi trong gap kiem tra) toi x huan luyen gan nhat;
 (b) kNN: PI_j / rui ro co so, thong ke t, ty le bac bo (t>1.645) trung binh qua j;
 (c) uoc luong phan hoach (o lap phuong canh h_n = 2 n^{-1/8} tren x chuan hoa; o rong -> trung binh tap huan):
     R2 va PI_j / rui ro co so (Dinh ly: -> V/(V+s2) = 1 khi khong nhieu; hoi tu cham);
 (d) LOCO kNN: R2(tat ca) - R2(bo x_j).  Du doan: -> 0 khi (p-1)H > d (M52 p=5; LB p=6), toi han LB p=5."""
import time, numpy as np
from scipy.spatial import cKDTree
from chung import fields, std, folds_random, knn_cv, r2, part_pred
t0 = time.time()
out = open('ket_qua/k4_tam_quan_trong.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

def one(n, kind, p, rng):
    s = rng.random((n, 2)); G = fields(s, kind, rng, p + 1); y = G[:, 0]; X = std(G[:, 1:])
    f = folds_random(n, rng); k = int(round(n ** 0.3)); h = 2 * n ** (-1 / 8)
    hk = np.empty(n); hp = np.empty(n); b = np.empty(n)
    dk = np.zeros((n, p)); dp = np.zeros((n, p)); dist0 = np.empty(n); distp = np.zeros((n, p))
    for j in range(5):
        te = f == j; tr = ~te; T = cKDTree(X[tr])
        dd, idx = T.query(X[te], k=k); hk[te] = y[tr][idx].mean(1); dist0[te] = dd[:, 0]
        hp[te] = part_pred(X[tr], y[tr], X[te], h); b[te] = y[tr].mean()
        for c in range(p):
            Z = X[te].copy(); Z[:, c] = rng.permutation(Z[:, c])
            dd, idx = T.query(Z, k=k); distp[te, c] = dd[:, 0]
            dk[te, c] = (y[te] - y[tr][idx].mean(1)) ** 2 - (y[te] - hk[te]) ** 2
            dp[te, c] = (y[te] - part_pred(X[tr], y[tr], Z, h)) ** 2 - (y[te] - hp[te]) ** 2
    base = ((y - b) ** 2).mean()
    tk = dk.mean(0) / (dk.std(0) / np.sqrt(n)); tp = dp.mean(0) / (dp.std(0) / np.sqrt(n) + 1e-300)
    loco = [r2(y, hk, b) - r2(y, *knn_cv(np.delete(X, c, 1), y, f, k)) for c in range(p)]
    return [np.median(dist0), np.median(distp), r2(y, hk, b), (dk.mean(0) / base).mean(), tk.mean(), (tk > 1.645).mean(),
            r2(y, hp, b), (dp.mean(0) / base).mean(), (tp > 1.645).mean(), np.mean(loco)]

pr('# cot: truong p n R | med dist(x,train) | med dist(x~,train) | kNN: R2, PI/coso, t trung binh, ty le bac bo | phan hoach: R2, PI/coso, ty le bac bo | LOCO kNN')
for kind, p in (('LB', 5), ('LB', 6), ('M52', 5)):
    for n, R in ((200, 100), (400, 100), (800, 60), (1600, 30), (3200, 12), (6400, 4)):
        res = np.array([one(n, kind, p, np.random.default_rng([n, rep, p, len(kind)])) for rep in range(R)])
        m = res.mean(0); se = res.std(0) / np.sqrt(R)
        pr('%s p=%d n=%d R=%d | %.3f | %.3f | kNN %.3f %.3f %.1f %.2f | phanhoach %.3f %.3f %.2f | LOCO %.4f' % ((kind, p, n, R) + tuple(m)), '(se LOCO %.4f)' % se[-1])
pr('# thoi gian %.1f s' % (time.time() - t0))
