"""k6b (R4, phan hoc may): co mau va luc cua cac kiem dinh dua tren bo hoc, luoi m=24 (n=576), p=5, sigma=.5.
Thong ke G = R2_kNN(s,x) - R2_kNN(s) (gap ngau nhien 5, k=round(n^.3)); (s,x) chuan hoa tung cot.
Kiem dinh:  (a) OLS t cua y tren x1;  (b) t cua PI(x1) voi kNN tren x (kieu thu7, mot phia 5%);
 (c) hoan vi iid cac hang x (B=49);  (d) hoan vi x trong khoi 4x4 diem luoi (B=49);
 (e) MC phia y cho G, mo hinh dung (B=99) [chinh xac];  (f) MC phia y cho tuong phan Laplace (B=99).
Luc (chi (e),(f)): y = beta*X1 + Y + sigma*eps. So lan lap nho (R=200 co mau, R=100 luc)."""
import time, numpy as np
from scipy.spatial import cKDTree
from chung import cov, chol, std
t0 = time.time()
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open('ket_qua/k6b_kiem_dinh_hocmay.txt', 'a') as out: out.write(s + '\n')
m = 24; n = m * m; u = (np.arange(m) + .5) / m; S = np.array([(a, b) for a in u for b in u]); p = 5; sig = .5
k = int(round(n ** .3))
def lap(V):
    V = V.reshape(m, m, -1); return (V[1:-1, 1:-1] - .25 * (V[:-2, 1:-1] + V[2:, 1:-1] + V[1:-1, :-2] + V[1:-1, 2:])).reshape((m - 2) ** 2, -1)
def Wmat(F, f):
    W = np.zeros((n, n))
    for j in range(5):
        te = np.where(f == j)[0]; tr = np.where(f != j)[0]; idx = cKDTree(F[tr]).query(F[te], k=k)[1]
        W[te[:, None], tr[idx]] = 1 / k
    return W
def Wbase(f):
    W = np.zeros((n, n))
    for j in range(5):
        te = f == j; tr = f != j; W[np.ix_(te, tr)] = 1 / tr.sum()
    return W
def Gstat(Wsx, Ws, Wb, Y):  # Y: n x B
    rb = ((Y - Wb @ Y) ** 2).sum(0)
    return (((Y - Ws @ Y) ** 2).sum(0) - ((Y - Wsx @ Y) ** 2).sum(0)) / rb
Ss = std(S); LY = chol(cov(S, 'LB')); LX = LY
blk = (np.minimum((S[:, 0] * 6).astype(int), 5) * 6 + np.minimum((S[:, 1] * 6).astype(int), 5))
def one(beta, rng, full):
    X = LX @ rng.standard_normal((n, p)); Y = LY @ rng.standard_normal(n)
    y = beta * X[:, 0] + Y + sig * rng.standard_normal(n); Xs = std(X)
    f = rng.permutation(n) % 5
    Ws, Wb = Wmat(Ss, f), Wbase(f); Wsx = Wmat(np.c_[Ss, Xs], f)
    G = Gstat(Wsx, Ws, Wb, y[:, None])[0]
    Ystar = LY @ rng.standard_normal((n, 99)) + sig * rng.standard_normal((n, 99))
    pe = (1 + (Gstat(Wsx, Ws, Wb, Ystar) >= G).sum()) / 100
    Dx = lap(X[:, :1])[:, 0]; rho = lambda V: np.abs(Dx @ lap(V)) / np.sqrt((Dx @ Dx) * (lap(V) ** 2).sum(0))
    pf = (1 + (rho(Ystar) >= rho(y[:, None])[0]).sum()) / 100
    if not full: return [pe <= .05, pf <= .05]
    Xd = np.c_[np.ones(n), X[:, 0]]; bh = np.linalg.lstsq(Xd, y, rcond=None)[0]; e = y - Xd @ bh
    ta = abs(bh[1] / np.sqrt(e @ e / (n - 2) * np.linalg.inv(Xd.T @ Xd)[1, 1])) > 1.96
    Wx = Wmat(Xs, f); h = Wx @ y; D = np.empty(n)
    for j in range(5):
        te = np.where(f == j)[0]; tr = np.where(f != j)[0]; Z = Xs[te].copy(); Z[:, 0] = rng.permutation(Z[:, 0])
        idx = cKDTree(Xs[tr]).query(Z, k=k)[1]; D[te] = (y[te] - y[tr][idx].mean(1)) ** 2 - (y[te] - h[te]) ** 2
    tb = D.mean() / (D.std() / np.sqrt(n)) > 1.645
    Gc = [Gstat(Wmat(np.c_[Ss, Xs[rng.permutation(n)]], f), Ws, Wb, y[:, None])[0] for _ in range(49)]
    def pblk():
        idx = np.arange(n)
        for b in range(36):
            ii = np.where(blk == b)[0]; idx[ii] = rng.permutation(ii)
        return idx
    Gd = [Gstat(Wmat(np.c_[Ss, Xs[pblk()]], f), Ws, Wb, y[:, None])[0] for _ in range(49)]
    pc = (1 + (np.array(Gc) >= G).sum()) / 50; pd = (1 + (np.array(Gd) >= G).sum()) / 50
    return [ta, tb, pc <= .05, pd <= .05, pe <= .05, pf <= .05]
if __name__ == '__main__':
    rng = np.random.default_rng(99)
    R = 200; r = np.mean([one(0., rng, True) for _ in range(R)], 0)
    pr('CO MAU (H0, Y,X Levy-Brown, sigma=.5, n=576, R=%d):' % R)
    pr('  (a) OLS-t %.3f | (b) PI-t kNN %.3f | (c) hoan vi iid %.3f | (d) hoan vi trong khoi %.3f | (e) MC cho G %.3f | (f) MC Laplace %.3f' % tuple(r))
    pr('  sai so chuan nhi thuc o muc 0.05: %.3f' % np.sqrt(.05 * .95 / R))
    for beta in (.25, .5, 1.):
        r = np.mean([one(beta, rng, False) for _ in range(100)], 0)
        pr('LUC beta=%.2f (R=100): (e) MC cho G %.2f | (f) MC Laplace %.2f' % (beta, r[0], r[1]))
    pr('# thoi gian %.1f s' % (time.time() - t0))
