"""Chẩn đoán bổ sung (ngoài kế hoạch ghi trước): vì sao kiểm định MC phía y với T1 lệch mức?
y sinh từ Matérn ước lượng của ln VA (tham số 'đúng'). So sánh mô phỏng y* với
(a) tham số đúng (oracle) và (b) tham số ước lượng lại từ chính y (plug-in, như m2).
J bản y khác nhau x M bộ trường giả. Chỉ kNN và T2 (không có rừng ngẫu nhiên). Một tiến trình.
Dùng: python m3_chan_doan_mc.py J M B
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import sys, time, types
from pathlib import Path
import numpy as np

J, M, B = (int(a) for a in sys.argv[1:4])
HERE = Path(__file__).resolve().parent
src = (HERE / "m2_phan_tich.py").read_text()
# lấy phần định nghĩa hàm và đồ thị của m2 (trước mục 'mô hình y'), để dùng đúng cùng mã
head = src.split("# ---------- mô hình y và mẫu y* dưới H0 ----------")[0]
g = {"__file__": str(HERE / "m2_phan_tich.py")}
sys.argv = ["m2", "y_lnVA", "0", "0", "m3"]
exec(compile(head, "m2_head", "exec"), g)
n, z, fit_matern, knn_S, fold_rand, Lap, corr_cols, r2 = (g[k] for k in
    ("n", "z", "fit_matern", "knn_S", "fold_rand", "Lap", "corr_cols", "r2"))
X, y0 = g["X"], g["y"]
T0 = time.time()
m_true = fit_matern(z(y0))
mx = [fit_matern(z(X[:, j])) for j in range(X.shape[1])]
log = [f"m3 | J={J} M={M} B={B} | Matern dung: nu={m_true['nu']}, rho={m_true['rho']:.1f}, eta={m_true['eta']:.3f}"]
pv = lambda T, Ts: (1 + np.sum(Ts >= T)) / (len(Ts) + 1)
# trường giả và ma trận kNN dùng chung cho mọi bản y
GS, SM, LXS = [], [], []
for r in range(M):
    rg = np.random.default_rng(10_000 + r)
    Gz = z(np.column_stack([m["L"] @ rg.standard_normal(n) for m in mx]))
    SM.append(knn_S(Gz, fold_rand)); LXS.append(Lap @ Gz)
rej = {k: [] for k in ("o1", "o2", "p1", "p2")}
for jy in range(J):
    yj = m_true["mu"] + m_true["L"] @ np.random.default_rng(5000 + jy).standard_normal(n)
    yz = z(yj); Ly = Lap @ yz
    mp = fit_matern(yz)
    for tag, mm in (("o", m_true), ("p", mp)):
        Ys = mm["mu"] + mm["L"] @ np.random.default_rng(777 + jy).standard_normal((n, B))
        LY = Lap @ Ys
        a1 = a2 = 0
        for Sm, LX in zip(SM, LXS):
            t1 = r2(yz, Sm @ yz); H = Sm @ Ys
            t1s = 1 - ((Ys - H) ** 2).sum(0) / ((Ys - Ys.mean(0)) ** 2).sum(0)
            t2 = np.abs(corr_cols(LX, Ly[:, None])[:, 0]).max(); t2s = np.abs(corr_cols(LX, LY)).max(0)
            a1 += pv(t1, t1s) <= 0.05; a2 += pv(t2, t2s) <= 0.05
        rej[tag + "1"].append(a1 / M); rej[tag + "2"].append(a2 / M)
    log.append(f"y {jy+1}: plug-in nu={mp['nu']}, rho={mp['rho']:.1f}, eta={mp['eta']:.3f} | bac bo T1 oracle={rej['o1'][-1]:.2f} plugin={rej['p1'][-1]:.2f} | T2 oracle={rej['o2'][-1]:.2f} plugin={rej['p2'][-1]:.2f} ({time.time()-T0:.0f}s)")
    print(log[-1], flush=True)
log.append("Ty le bac bo 5% trung binh qua cac ban y (sai so chuan qua ban y):")
for k, nm in (("o1", "T1 oracle"), ("p1", "T1 plug-in"), ("o2", "T2 oracle"), ("p2", "T2 plug-in")):
    a = np.array(rej[k]); log.append(f"  {nm}: {a.mean():.3f} (se {a.std(ddof=1)/np.sqrt(len(a)):.3f}; min {a.min():.2f}, max {a.max():.2f})")
log.append(f"Thoi gian: {time.time()-T0:.0f}s")
(HERE / "ket_qua" / f"m3_chan_doan_mc_J{J}_M{M}.txt").write_text("\n".join(log) + "\n")
print("\n".join(log[-6:]))
