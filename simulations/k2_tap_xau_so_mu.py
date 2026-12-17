"""k2 (Bo de phu, can dinh luong): E Leb B(r,delta) <= C r^{p - d/H - eta},
B(r,delta) = {s : ton tai t, |t-s|>=delta, |X(t)-X(s)|<=r}.
Kiem do doc log-log cua ty le diem xau theo r.
 (a) d=1, chuyen dong Brown vao R^p (H=1/2): so mu du doan p-2 (p=3 ->1, p=4 ->2; p=1: khong giam; p=2: toi han).
 (b) d=1, Matern 5/2 range .2 (H=1): so mu p-1.
 (c) d=2, Matern 5/2 range .3 tren luoi 64x64 (H=1): so mu p-2 (do phan giai tho, chi tham khao).
Luu y: day la CAN TREN; do doc thuc te cho biet can co chat khong."""
import time, numpy as np
from chung import chol, cov_M52
t0 = time.time()
out = open('ket_qua/k2_tap_xau_so_mu.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

def far_min(S, X, idx, delta):
    """rho(s) = min_{|t-s|>=delta} |X(t)-X(s)| cho s = S[idx]."""
    res = np.empty(len(idx))
    for a in range(0, len(idx), 256):
        I = idx[a:a + 256]
        D = ((X[I][:, None, :] - X[None, :, :]) ** 2).sum(2)
        far = np.sqrt(((S[I][:, None, :] - S[None, :, :]) ** 2).sum(2)) >= delta
        D[~far] = np.inf; res[a:a + 256] = np.sqrt(D.min(1))
    return res

def run(label, S, gen, P, R, rs, delta, nsub, Hd):
    rng = np.random.default_rng(len(label))
    F = {p: np.zeros(len(rs)) for p in P}
    for rep in range(R):
        Xall = gen(rng, max(P)); idx = rng.choice(len(S), nsub, replace=False)
        for p in P:
            rho = far_min(S, Xall[:, :p], idx, delta)
            F[p] += (rho[:, None] <= rs[None]).mean(0) / R
    pr('##', label, 'R=%d delta=%.2f nsub=%d' % (R, delta, nsub))
    pr('r: ' + ' '.join('%.3f' % r for r in rs))
    for p in P:
        ok = (F[p] > 0.002) & (F[p] < 0.6)
        sl = np.polyfit(np.log(rs[ok]), np.log(F[p][ok]), 1)[0] if ok.sum() >= 3 else np.nan
        pr('p=%d  F(r): ' % p + ' '.join('%.4f' % v for v in F[p]), '| doc log-log = %.2f ; du doan p - d/H = %.1f' % (sl, p - Hd))

# (a) Brown d=1
n = 8192; S1 = (np.arange(1, n + 1) / n)[:, None]
genB = lambda rng, q: np.cumsum(rng.standard_normal((n, q)), 0) / np.sqrt(n)
run('(a) Brown d=1, n=8192', S1, genB, [1, 2, 3, 4], 40, np.geomspace(0.04, 0.4, 8), 0.1, 2048, 2)
# (b) Matern 5/2 d=1
n2 = 4096; S2 = (np.arange(n2) / (n2 - 1))[:, None]; L2 = chol(cov_M52(S2, 0.2))
genM = lambda rng, q: L2 @ rng.standard_normal((n2, q))
run('(b) Matern5/2 d=1 range .2, n=4096', S2, genM, [1, 2, 3, 4], 40, np.geomspace(0.02, 0.4, 8), 0.1, 2048, 1)
# (c) Matern 5/2 d=2, luoi 64x64
g = 64; u = (np.arange(g) + .5) / g; S3 = np.array([(a, b) for a in u for b in u]); L3 = chol(cov_M52(S3, 0.3))
genM2 = lambda rng, q: L3 @ rng.standard_normal((g * g, q))
run('(c) Matern5/2 d=2 range .3, luoi 64x64', S3, genM2, [2, 3, 4, 5], 20, np.geomspace(0.1, 0.8, 8), 0.15, 1024, 2)
pr('# thoi gian %.1f s' % (time.time() - t0))
