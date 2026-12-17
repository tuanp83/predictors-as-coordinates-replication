"""m4: du lieu tong hop de tai lap quy trinh minh hoa ma khong phan phoi so lieu mat.
Giu vi tri (diem dai dien huyen) va 5 bien x tu nguon mo; thay hai bien dich (ln VA, ln VA/lao dong) bang mot ban
sinh tu mo hinh Matern + nugget da uoc luong (hop ly cuc dai, cung ham nhu m2), dua ve trung binh va do lech chuan
cua bien goc. Bo cot so doanh nghiep. Ghi du_lieu/huyen_2023_tong_hop.csv. MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "du_lieu/huyen_2023.csv")
S = D[["sx_km", "sy_km"]].to_numpy(); DM = cdist(S, S); n = len(S)
def matern(d, rho, nu):
    t = d / rho
    if nu == 0.5: return np.exp(-t)
    if nu == 1.5: a = np.sqrt(3) * t; return (1 + a) * np.exp(-a)
    a = np.sqrt(5) * t; return (1 + a + a * a / 3) * np.exp(-a)
def nll(theta, v, nu):
    rho, eta = np.exp(theta); C = matern(DM, rho, nu) + eta * np.eye(n)
    try: cf = cho_factor(C, lower=True)
    except np.linalg.LinAlgError: return 1e10
    one = np.ones(n); mu = (one @ cho_solve(cf, v)) / (one @ cho_solve(cf, one)); r = v - mu
    return 0.5 * n * np.log(r @ cho_solve(cf, r) / n) + np.sum(np.log(np.diag(cf[0])))
def fit_sim(v, rng):
    best = None
    for nu in (0.5, 1.5, 2.5):
        for r0 in (20.0, 80.0, 300.0):
            for e0 in (0.05, 0.5):
                o = minimize(nll, np.log([r0, e0]), args=(v, nu), method="L-BFGS-B",
                             bounds=[(np.log(2.0), np.log(3000.0)), (np.log(1e-4), np.log(20.0))])
                if best is None or o.fun < best[0]: best = (o.fun, nu, *np.exp(o.x))
    _, nu, rho, eta = best; C = matern(DM, rho, nu) + eta * np.eye(n); cf = cho_factor(C, lower=True); one = np.ones(n)
    mu = (one @ cho_solve(cf, v)) / (one @ cho_solve(cf, one)); r = v - mu; s2 = r @ cho_solve(cf, r) / n
    g = mu + cholesky(s2 * C, lower=True) @ rng.standard_normal(n)
    return g, (nu, rho, eta)
rng = np.random.default_rng(20261216); OUT = D.drop(columns=["so_DN"]).copy()
for c in ("y_lnVA", "y_lnVA_L"):
    v = D[c].to_numpy(); zv = (v - v.mean()) / v.std(); g, par = fit_sim(zv, rng)
    OUT[c] = v.mean() + v.std() * (g - g.mean()) / g.std()
    print(c, "Matern nu=%.1f rho=%.1f km nugget/tran=%.3f; tuong quan voi ban goc: %.3f" % (par + (np.corrcoef(OUT[c], v)[0, 1],)))
OUT.to_csv(HERE / "du_lieu/huyen_2023_tong_hop.csv", index=False)
print("da ghi du_lieu/huyen_2023_tong_hop.csv", OUT.shape)
