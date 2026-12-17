"""k15 (Dinh ly rung co la toi thieu, lop R1-min): tren CUNG lan the hien co dinh voi k7/k10
(d=1, Brown, p=3, luoi 2^17, seed 20261213), sigma=0. Cay phan cap ngau nhien thuan trong khong gian Phi
(Phi co dinh nhu k10): o moi nut chon toa do deu, diem chia DEU trong canh cua o; tham so cua moi nut sinh
tu (hat giong cay, ma nut) nen cay mau va cay "quan the" dung CHUNG mot phan cap. Du bao tai z: trung binh y
huan luyen trong o sau nhat chua z co >= k_n diem huan luyen, k_n = round(n^0.5). Rung M=20 cay, cung cac cay
cho moi gap va moi n.
Bao cao theo n: R2 chia ngau nhien (-> 1), PI_j/V (-> P_j/V), bac bo t, R2 5 khoi.
Gioi han P_j = E (Y(S) - (1/M) sum_b m_b(S,S'))^2, m_b = trung binh Y tren o sau nhat chua x~ co >= 1 diem luoi
(xap xi "mu_omega > 0" tren luoi 2^17), uoc luong tren 20000 cap (S,S').
MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import time, numpy as np
from scipy.stats import norm
t0 = time.time()
out = open('ket_qua/k15_rung_la_toi_thieu.txt', 'w')
def pr(s): print(s, flush=True); out.write(s + '\n'); out.flush()
G = 2 ** 17; rng = np.random.default_rng(20261213)
W = np.cumsum(rng.standard_normal((G, 4)) / np.sqrt(G), 0); Yg, Xg = W[:, 0], W[:, 1:]
V = Yg.var(); U = norm.cdf((Xg - Xg.mean(0)) / Xg.std(0)); p = 3; M = 20
loc = (np.arange(G) + .5) / G
def node_param(seed, pid, lo, hi):
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, pid])))
    c = int(g.integers(p)); a = g.random(); return c, lo[c] + a * (hi[c] - lo[c])

class Tree:
    """Phan cap chung theo (seed, ma nut). Luu nut co >= kmin diem; chi tach nut co >= max(kmin, 2) diem.
    Du bao tai z: trung binh y trong nut sau nhat chua z duoc luu."""
    def __init__(s, Utr, ytr, seed, kmin):
        C, T, N, Sm, L, R = [], [], [], [], [], []
        stack = [(1, np.arange(len(Utr)), np.zeros(p), np.ones(p), -1, 0)]
        while stack:
            pid, idx, lo, hi, par, side = stack.pop()
            if len(idx) < kmin: continue
            k = len(C); C.append(-1); T.append(0.); N.append(len(idx)); Sm.append(ytr[idx].sum()); L.append(-1); R.append(-1)
            if par >= 0: (L if side == 0 else R)[par] = k
            if len(idx) < max(kmin, 2): continue
            c, thr = node_param(seed, pid, lo, hi); C[k] = c; T[k] = thr
            r = Utr[idx, c] >= thr; hl = hi.copy(); hl[c] = thr; lr = lo.copy(); lr[c] = thr
            stack.append((2 * pid, idx[~r], lo, hl, k, 0)); stack.append((2 * pid + 1, idx[r], lr, hi, k, 1))
        s.C, s.T, s.N, s.S, s.L, s.R = map(np.array, (C, T, N, Sm, L, R)); s.n_nodes = len(C)
    def pred(s, Uq):
        cur = np.zeros(len(Uq), np.int64); act = np.ones(len(Uq), bool); r = np.arange(len(Uq))
        while act.any():
            a = r[act]; c = s.C[cur[a]]; leaf = c < 0
            go = np.where(Uq[a, np.maximum(c, 0)] >= s.T[cur[a]], s.R[cur[a]], s.L[cur[a]]); go[leaf] = -1
            stop = go < 0; cur[a[~stop]] = go[~stop]; act[a[stop]] = False
        return s.S[cur] / s.N[cur], None

seeds = [1000 + b for b in range(M)]
# gioi han tren luoi
pr('k15: Brown d=1, p=3, luoi 2^17, sigma=0, V_omega=%.4f, M=%d cay, k_n=round(n^0.5)' % (V, M))
popT = [Tree(U, Yg, sd, 1) for sd in seeds]; pr('# cay quan the xong (%.0f s), so nut trung binh %.0f' % (time.time() - t0, np.mean([T.n_nodes for T in popT])))
rp = np.random.default_rng(15); S = rp.integers(G, size=20000); S2 = rp.integers(G, size=20000)
P = []
for j in range(p):
    Z = U[S].copy(); Z[:, j] = U[S2, j]; mb = np.mean([T.pred(Z)[0] for T in popT], 0); P.append(((Yg[S] - mb) ** 2).mean() / V)
pr('Gioi han P_j/V (j=1,2,3): %.3f %.3f %.3f   (%.0f s)' % (*P, time.time() - t0))

def run(n, seed):
    rg = np.random.default_rng(seed); idx = rg.choice(G, n, replace=False); u = U[idx]; y = Yg[idx]; s = loc[idx]
    kmin = int(round(n ** .5)); res = {}
    for kind in ('nn', 'khoi'):
        f = rg.permutation(n) % 5 if kind == 'nn' else np.minimum((s * 5).astype(int), 4)
        h = np.empty(n); b = np.empty(n); D = np.zeros((n, p))
        for g in range(5):
            te = f == g; tr = ~te; Ts = [Tree(u[tr], y[tr], sd, kmin) for sd in seeds]
            pred = lambda Q: np.mean([T.pred(Q)[0] for T in Ts], 0)
            h[te] = pred(u[te]); b[te] = y[tr].mean()
            if kind == 'nn':
                for j in range(p):
                    Z = u[te].copy(); Z[:, j] = rg.permutation(Z[:, j]); D[te, j] = (y[te] - pred(Z)) ** 2 - (y[te] - h[te]) ** 2
        R2 = 1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum()
        if kind == 'nn':
            t = D.mean(0) / (D.std(0) / np.sqrt(n)); res['nn'] = (R2, D.mean(0) / V, (t > 1.645).mean())
        else: res['khoi'] = R2
    return res

pr('Cot: n | lan lap | k_n | R2 ngau nhien | PI_j/V (j=1,2,3) | bac bo t | R2 5 khoi')
for n, R in ((500, 10), (2000, 6), (8000, 4), (32000, 2), (64000, 1)):
    rr = [run(n, [n, r, 15]) for r in range(R)]
    R2 = np.mean([a['nn'][0] for a in rr]); PI = np.mean([a['nn'][1] for a in rr], 0); rej = np.mean([a['nn'][2] for a in rr]); Rk = np.mean([a['khoi'] for a in rr])
    pr('n=%5d R=%2d k=%3d | %.3f | %.3f %.3f %.3f | %.2f | %.3f   (%.0f s)' % (n, R, int(round(n ** .5)), R2, *PI, rej, Rk, time.time() - t0))
pr('# thoi gian %.1f s' % (time.time() - t0))
