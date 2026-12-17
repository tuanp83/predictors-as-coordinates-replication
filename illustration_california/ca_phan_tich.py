"""Minh họa công khai (California Housing, theo KE_HOACH.md); chép từ minh_hoa/m2_phan_tich.py, chỉ đổi phần dữ liệu.
Bản gốc: Minh họa S1 — bước 2: x thật và x giả (trường Gauss độc lập với y) trên 695 huyện.

Theo đúng KE_HOACH_GHI_TRUOC.md. Một tiến trình, một luồng BLAS, n_jobs=1.
Dùng: python m2_phan_tich.py <y_col> <R> <B> [nhan]
  ví dụ: m2_phan_tich.py y_lnVA 100 199 chinh ;  m2_phan_tich.py y_lnVA 3 19 thu
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors

T0 = time.time()
YCOL = "y_lnval"
R = int(sys.argv[1]) if len(sys.argv) > 1 else 3
B = int(sys.argv[2]) if len(sys.argv) > 2 else 19
NHAN = sys.argv[3] if len(sys.argv) > 3 else "thu"
HERE = Path(__file__).resolve().parent
OUT = HERE / "ket_qua"
C = pd.read_csv(HERE / "du_lieu_tai/CaliforniaHousing/cal_housing.data", header=None,
                names=["lon", "lat", "age", "rooms", "bedrooms", "pop", "hh", "inc", "val"])
C = C.iloc[np.sort(np.random.default_rng(20261217).choice(len(C), 2000, replace=False))].reset_index(drop=True)
lat0 = np.deg2rad(C.lat.mean())
S = np.column_stack([6371.0 * np.deg2rad(C.lon) * np.cos(lat0), 6371.0 * np.deg2rad(C.lat)])
S = S - S.min(0)
XCOLS = ["inc", "age", "ln_rooms_hh", "ln_bedrooms_hh", "ln_pop", "ln_occ"]
C["ln_rooms_hh"] = np.log(C.rooms / C.hh); C["ln_bedrooms_hh"] = np.log(C.bedrooms / C.hh)
C["ln_pop"] = np.log(C["pop"]); C["ln_occ"] = np.log(C["pop"] / C.hh); C["y_lnval"] = np.log(C.val)
D = C
MO_PHONG = False
y = D["y_lnval"].to_numpy()
X = D[XCOLS].to_numpy()
n, p = X.shape
K = 5
KNN_K = 10
BLOCKS = [50, 100, 200]
rng0 = np.random.default_rng(20261213)
log = []


def say(s=""):
    print(s, flush=True)
    log.append(s)


def z(a):
    return (a - a.mean(0)) / a.std(0)


# ---------- Matérn + nugget, hợp lý cực đại (hồ sơ theo mu, sigma2) ----------
DM = cdist(S, S)


def matern(d, rho, nu):
    t = d / rho
    if nu == 0.5:
        return np.exp(-t)
    if nu == 1.5:
        a = np.sqrt(3) * t
        return (1 + a) * np.exp(-a)
    a = np.sqrt(5) * t
    return (1 + a + a * a / 3) * np.exp(-a)


def nll(theta, v, nu):
    rho, eta = np.exp(theta)
    C = matern(DM, rho, nu) + eta * np.eye(n)
    try:
        cf = cho_factor(C, lower=True)
    except np.linalg.LinAlgError:
        return 1e10
    one = np.ones(n)
    Ci1, Civ = cho_solve(cf, one), cho_solve(cf, v)
    mu = (one @ Civ) / (one @ Ci1)
    r = v - mu
    s2 = r @ cho_solve(cf, r) / n
    return 0.5 * n * np.log(s2) + np.sum(np.log(np.diag(cf[0])))


def fit_matern(v):
    best = None
    for nu in (0.5, 1.5, 2.5):
        for r0 in (30.0, 150.0):
            for e0 in (0.1,):
                o = minimize(nll, np.log([r0, e0]), args=(v, nu), method="L-BFGS-B",
                             bounds=[(np.log(2.0), np.log(3000.0)), (np.log(1e-4), np.log(20.0))])
                if best is None or o.fun < best[0]:
                    best = (o.fun, nu, *np.exp(o.x))
    _, nu, rho, eta = best
    C = matern(DM, rho, nu) + eta * np.eye(n)
    cf = cho_factor(C, lower=True)
    one = np.ones(n)
    mu = (one @ cho_solve(cf, v)) / (one @ cho_solve(cf, one))
    r = v - mu
    s2 = r @ cho_solve(cf, r) / n
    Lc = cholesky(s2 * C, lower=True)
    return dict(nu=nu, rho=rho, eta=eta, s2=s2, mu=mu, L=Lc, nll=best[0])


# ---------- phần chia ----------
fold_rand = rng0.permutation(np.arange(n) % K)


def fold_block(b, rng):
    bid = np.floor(S[:, 0] / b).astype(int) * 100000 + np.floor(S[:, 1] / b).astype(int)
    u = np.unique(bid)
    m = dict(zip(u, rng.permutation(np.arange(len(u)) % K)))
    return np.array([m[i] for i in bid])


fold_blk = {b: fold_block(b, np.random.default_rng(1000 + b)) for b in BLOCKS}


def r2(yv, yh):
    return 1 - np.sum((yv - yh) ** 2) / np.sum((yv - yv.mean()) ** 2)


def rf():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=1.0 / 3,
                                 n_jobs=1, random_state=7)


def knn_S(F, folds):
    """Ma trận làm trơn ngoài phần của kNN: yhat = Sm @ y (F đã chuẩn hóa)."""
    Sm = np.zeros((n, n))
    for k in range(K):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        nb = NearestNeighbors(n_neighbors=KNN_K).fit(F[tr]).kneighbors(F[te], return_distance=False)
        for a, i in enumerate(te):
            Sm[i, tr[nb[a]]] = 1.0 / KNN_K
    return Sm


def cv(F, folds, learner, yv, pi_cols=None, rng=None):
    """R² ngoài phần; nếu pi_cols: t ngây thơ của tầm quan trọng hoán vị ngoài phần."""
    yh = np.zeros(n)
    dd = {j: np.zeros(n) for j in (pi_cols or [])}
    for k in range(K):
        te, tr = folds == k, folds != k
        if learner == "rf":
            m = rf().fit(F[tr], yv[tr])
            pr = m.predict
        else:
            nbm = NearestNeighbors(n_neighbors=KNN_K).fit(F[tr])
            ytr = yv[tr]
            pr = lambda A: ytr[nbm.kneighbors(A, return_distance=False)].mean(1)
        yh[te] = pr(F[te])
        for j in (pi_cols or []):
            Fp = F[te].copy()
            Fp[:, j] = rng.permutation(Fp[:, j])
            dd[j][te] = (yv[te] - pr(Fp)) ** 2 - (yv[te] - yh[te]) ** 2
    t = {j: dd[j].mean() / dd[j].std(ddof=1) * np.sqrt(n) for j in dd}
    return r2(yv, yh), t


# ---------- tương phản kiểu Laplace trên đồ thị 6 láng giềng ----------
nb6 = NearestNeighbors(n_neighbors=7).fit(S).kneighbors(S, return_distance=False)[:, 1:]
W = np.zeros((n, n))
W[np.repeat(np.arange(n), 6), nb6.ravel()] = 1 / 6
Lap = np.eye(n) - W


def corr_cols(A, b):
    A = A - A.mean(0)
    b = b - b.mean(0)
    return (A.T @ b) / np.sqrt(np.outer((A * A).sum(0), (b * b).sum(0)))


# ---------- mô hình y và mẫu y* dưới H0 ----------
say(f"S1 minh hoa | y={YCOL} | n={n} | R={R} | B={B} | nhan={NHAN}")
my = fit_matern(z(y))
if MO_PHONG:
    y = my["mu"] + my["L"] @ np.random.default_rng(4242).standard_normal(n)
    say("y thay bang mot ban mo phong tu Matern da uoc luong (chan doan bo sung, ngoai ke hoach ghi truoc)")
    my = fit_matern(z(y))
say(f"Matern y (chuan hoa): nu={my['nu']}, rho={my['rho']:.1f} km, nugget/tran={my['eta']:.3f}")
Ystar = my["mu"] + my["L"] @ np.random.default_rng(99).standard_normal((n, B))
LY = Lap @ Ystar
yz = z(y)
Ly = Lap @ yz

mx = []
for j, c in enumerate(XCOLS):
    m = fit_matern(z(X[:, j]))
    mx.append(m)
    say(f"Matern {c}: nu={m['nu']}, rho={m['rho']:.1f} km, nugget/tran={m['eta']:.3f}")


def mc_test(Fz):
    """p-values của T1 (R² kNN ngoài phần) và T2 (max|corr(Ly,Lx_j)|), cùng corr từng biến."""
    Sm = knn_S(Fz, fold_rand)
    t1 = r2(yz, Sm @ yz)
    H = Sm @ Ystar
    t1s = 1 - ((Ystar - H) ** 2).sum(0) / ((Ystar - Ystar.mean(0)) ** 2).sum(0)
    LX = Lap @ Fz
    cj = corr_cols(LX, Ly[:, None])[:, 0]
    cjs = np.abs(corr_cols(LX, LY))  # p x B
    t2, t2s = np.abs(cj).max(), cjs.max(0)
    pv = lambda T, Ts: (1 + np.sum(Ts >= T)) / (len(Ts) + 1)
    pj = [pv(abs(cj[j]), cjs[j]) for j in range(Fz.shape[1])]
    return dict(T1=t1, p1=pv(t1, t1s), T2=t2, p2=pv(t2, t2s), corr_j=cj, p_j=pj)


Sz = z(S)
Xz = z(X)

# ---------- x thật ----------
say("\n=== x THAT ===")
rows = []
for name, F in [("s", Sz), ("x", Xz), ("s+x", np.hstack([Sz, Xz]))]:
    for L in ("rf", "knn"):
        rr, t = cv(F, fold_rand, L, yz, pi_cols=(list(range(F.shape[1])) if L == "rf" else None),
                   rng=np.random.default_rng(5))
        rb = {b: cv(F, fold_blk[b], L, yz)[0] for b in BLOCKS}
        rows.append(dict(tap=name, hoc=L, R2_ngau_nhien=rr, **{f"R2_khoi{b}": rb[b] for b in BLOCKS}))
        if t:
            nm = (["sx", "sy"] if name != "x" else []) + (XCOLS if name != "s" else [])
            say(f"t PI ngay tho ({L}, {name}): " + ", ".join(f"{a}={t[i]:.1f}" for i, a in enumerate(nm)))
TR = pd.DataFrame(rows)
say(TR.round(3).to_string(index=False))
mt = mc_test(Xz)
say(f"MC phia y: T1 (R2 kNN tren x)={mt['T1']:.3f}, p={mt['p1']:.3f}; T2 max|corr(Ly,Lx)|={mt['T2']:.3f}, p={mt['p2']:.3f}")
for j, c in enumerate(XCOLS):
    say(f"  {c}: corr(Ly,Lx)={mt['corr_j'][j]:+.3f}, p={mt['p_j'][j]:.3f}")
TR.to_csv(OUT / f"ca_{YCOL}_{NHAN}_x_that.csv", index=False)

# ---------- x giả ----------
say("\n=== x GIA (6 truong Gauss doc lap voi y, tham so Matern cua tung x that) ===")
res = []
for r in range(R):
    g = np.random.default_rng(10_000 + r)
    G = np.column_stack([m["L"] @ g.standard_normal(n) for m in mx])
    Gz = z(G)
    out = dict(lap=r)
    for L in ("rf", "knn"):
        rr, t = cv(Gz, fold_rand, L, yz, pi_cols=list(range(p)), rng=np.random.default_rng(20_000 + r))
        out[f"{L}_R2_ngau_nhien"] = rr
        out[f"{L}_ty_le_t_196"] = np.mean([t[j] > 1.96 for j in range(p)])
        out[f"{L}_t_tb"] = np.mean(list(t.values()))
        for b in BLOCKS:
            out[f"{L}_R2_khoi{b}"] = cv(Gz, fold_blk[b], L, yz)[0]
    mtg = mc_test(Gz)
    out.update(p1=mtg["p1"], p2=mtg["p2"], T1=mtg["T1"], T2=mtg["T2"],
               pj_min=min(mtg["p_j"]), naive_corr_rej=np.mean(
                   [abs(np.corrcoef(Gz[:, j], yz)[0, 1]) * np.sqrt(n) > 1.96 for j in range(p)]))
    res.append(out)
    if r < 3 or (r + 1) % 10 == 0:
        say(f"  lap {r + 1}/{R}: rf R2={out['rf_R2_ngau_nhien']:.3f}, khoi200={out['rf_R2_khoi200']:.3f}, "
            f"ty le t>1.96={out['rf_ty_le_t_196']:.2f}, p1={out['p1']:.3f}, p2={out['p2']:.3f} ({time.time() - T0:.0f}s)")
G = pd.DataFrame(res)
G.to_csv(OUT / f"ca_{YCOL}_{NHAN}_x_gia.csv", index=False)

say("\nTom tat x gia (trung vi qua cac lan lap; ty le = trung binh):")
say(G.drop(columns="lap").median().round(3).to_string())
r2s = TR.query("tap=='s' and hoc=='rf'").R2_ngau_nhien.item()
r2s_k = TR.query("tap=='s' and hoc=='knn'").R2_ngau_nhien.item()
tc1 = G.rf_R2_ngau_nhien.median() >= 0.5 * r2s
tc2 = G.rf_ty_le_t_196.mean() >= 0.5
tc3 = G.rf_R2_khoi200.median() <= 0.5 * G.rf_R2_ngau_nhien.median()
rej1, rej2 = (G.p1 <= 0.05).mean(), (G.p2 <= 0.05).mean()
se = np.sqrt(0.05 * 0.95 / max(R, 1))
say("\n=== TIEU CHI GHI TRUOC (rung ngau nhien) ===")
say(f"TC1 R2 gia: trung vi R2(x gia)={G.rf_R2_ngau_nhien.median():.3f} vs 0.5*R2(s)={0.5 * r2s:.3f} -> {'DAT' if tc1 else 'KHONG DAT'}")
say(f"TC2 PI gia: ty le t>1.96={G.rf_ty_le_t_196.mean():.3f} (nguong 0.5) -> {'DAT' if tc2 else 'KHONG DAT'}")
say(f"TC3 chia khoi: trung vi R2 khoi200={G.rf_R2_khoi200.median():.3f} vs 0.5*R2 ngau nhien={0.5 * G.rf_R2_ngau_nhien.median():.3f} -> {'DAT' if tc3 else 'KHONG DAT'}")
say(f"TC4 MC dung muc: bac bo 5% T1={rej1:.3f}, T2={rej2:.3f} (nguong 0.10; sai so MC ~{se:.3f}) -> T1 {'DAT' if rej1 <= 0.10 else 'KHONG DAT'}, T2 {'DAT' if rej2 <= 0.10 else 'KHONG DAT'}")
say(f"Tham khao kNN: trung vi R2(x gia)={G.knn_R2_ngau_nhien.median():.3f} vs R2(s)={r2s_k:.3f}; ty le t>1.96={G.knn_ty_le_t_196.mean():.3f}; khoi200={G.knn_R2_khoi200.median():.3f}")
say(f"Tham khao: kiem dinh tuong quan ngay tho |r|sqrt(n)>1.96 bac bo {G.naive_corr_rej.mean():.3f}; min p tung bien MC <=0.05: {(G.pj_min <= 0.05).mean():.3f} (khong hieu chinh boi)")
say(f"Thoi gian: {time.time() - T0:.0f}s")
(OUT / f"ca_{YCOL}_{NHAN}.txt").write_text("\n".join(log) + "\n")
