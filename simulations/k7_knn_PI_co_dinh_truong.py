"""k7 (Dinh ly knnPI): tam quan trong hoan vi cua kNN tren MOT lan the hien co dinh cua truong (co dieu kien theo omega).
So sanh PI_j (trung binh qua cac thiet ke) voi
  L = E dist(Y(S), [min_G Y, max_G Y])^2   (can duoi cua dinh ly),
  U = E max((Y(S)-min_G Y)^2, (Y(S)-max_G Y)^2)   (can tren),
  T = E (Y(S) - Y(T(S,S')))^2, T = vi tri co anh gan x~ nhat (gioi han du doan khi phep chieu duy nhat),
  V = phuong sai khong gian cua Y (gioi han cua bo phan hoach, Dinh ly PI).
G = tap cac vi tri luoi co |X(t)-x~| <= d* + tau (xap xi tap chieu Gamma).
Phan A: d=1, Brown, p=3 (pH=1.5>1), luoi 2^17. Phan B: d=2, Levy-Brown, p=5, tap vi tri 1600 luoi + 3600 diem ngau nhien.
Chia ngau nhien 5 gap, k = round(n^0.4)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.spatial import cKDTree
from chung import cov_LB, chol
t0 = time.time()
out = open('ket_qua/k7_knn_PI_co_dinh_truong.txt', 'w')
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

# ---------------- Phan A: d = 1 ----------------
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0)
Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var()
pr('PHAN A: d=1, Brown, p=3, luoi G=%d, mot lan the hien co dinh; V_omega=%.4f' % (G, V))
for tau in (0.002, 0.01):
    b = bounds(Xg, Yg, np.random.default_rng(1), 20000, tau)
    for j in range(3):
        pr('  tau=%.3f j=%d: L=%.4f U=%.4f T=%.4f | P(diem gan nhat = S)=%.4f | P(Gamma_tau tran 200 diem)=%.3f | TB d*=%.4f' % ((tau, j) + tuple(b[j])))
for sig in (0.0, 0.3):
    pr('  sigma=%.1f (nhieu deu): n | k | PI_j/V (j=1,2,3) | TB t_j | ty le bac bo t>1.645 | rui ro mo hinh - sigma^2 | rui ro co so' % sig)
    for n, R in ((500, 40), (2000, 30), (8000, 15), (32000, 6), (64000, 4)):
        rr = [pi_knn(Xg, Yg, np.random.default_rng([n, r, int(10 * sig)]), n, sig) for r in range(R)]
        PI = np.array([a[0] for a in rr]); tt = np.array([a[1] for a in rr])
        pr('    n=%5d k=%3d | %.3f %.3f %.3f (se %.3f) | %.1f | %.2f | %.4f | %.4f' % (n, int(round(n ** .4)), *(PI.mean(0) / V), PI.std(0).max() / np.sqrt(R) / V, tt.mean(), (tt > 1.645).mean(), np.mean([a[2] for a in rr]) - sig ** 2, np.mean([a[3] for a in rr])))
pr('# thoi gian phan A %.1f s' % (time.time() - t0))

# ---------------- Phan B: d = 2, Levy-Brown, p = 5 ----------------
rng = np.random.default_rng(20261214); m = 40
u = (np.arange(m) + .5) / m; S = np.vstack([np.array([(a, b) for a in u for b in u]), rng.random((3600, 2))])
F = chol(cov_LB(S)) @ rng.standard_normal((len(S), 6)); Yp, Xp = F[:, 0], F[:, 1:]
V = Yp.var()
pr('PHAN B: d=2, Levy-Brown, p=5, tap vi tri %d diem, mot lan the hien; V_omega=%.4f' % (len(S), V))
for tau in (0.01, 0.03):
    b = bounds(Xp, Yp, np.random.default_rng(2), 20000, tau)
    pr('  tau=%.2f TB theo j: L=%.4f U=%.4f T=%.4f | P(diem gan nhat = S)=%.4f | P(tran)=%.3f | TB d*=%.3f' % ((tau,) + tuple(b.mean(0))))
pr('  sigma=0: n | PI_j/V trung binh theo j (min, max) | TB t | bac bo | rui ro mo hinh')
for n, R in ((400, 30), (1200, 20), (3600, 10)):
    rr = [pi_knn(Xp, Yp, np.random.default_rng([n, r, 7]), n, 0.) for r in range(R)]
    PI = np.array([a[0] for a in rr]).mean(0) / V; tt = np.array([a[1] for a in rr])
    pr('    n=%4d | %.3f (%.3f, %.3f) | %.1f | %.2f | %.4f' % (n, PI.mean(), PI.min(), PI.max(), tt.mean(), (tt > 1.645).mean(), np.mean([a[2] for a in rr])))
pr('# thoi gian %.1f s' % (time.time() - t0))
