"""k3 (Menh de bieu dien kriging + can duoi): voi bo lam tron tuyen tinh theo x (kNN, trong so chi phu thuoc (X,s)),
Y doc lap voi X, hiep phuong sai C_Y, nhieu sigma^2:
  E[rui ro CV | X,s] = (1/n) sum_i a_i' (C_Y + sigma^2 I) a_i ,  a_i = e_i - w_i  (sum w_i = 1),
va >= rui ro kriging thong thuong (OK) tung diem. Kiem: co dinh X, s; mo phong M lan Y; so trung binh Monte Carlo
cua rui ro CV kNN (tinh bang cKDTree, khong dung W) voi cong thuc; kiem can duoi tung diem."""
import time, numpy as np
from scipy.spatial import cKDTree
from chung import cov, chol, fields, std, folds_random, folds_block, knn_cv, W_knn, W_mean, risk_formula, risk_OK
t0 = time.time()
out = open('ket_qua/k3_bieu_dien_kriging.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

n, k, M = 400, 5, 3000
rng = np.random.default_rng(2026)
s = rng.random((n, 2)); X = std(fields(s, 'LB', rng, 5))
pr('# n=%d, k=%d, X: 5 truong LB doc lap (mot ban ve co dinh), M=%d ban ve Y' % (n, k, M))
for ykind in ('LB', 'M52'):
    C = cov(s, ykind); L = chol(C)
    for sig in (0.0, 0.5):
        K = C + sig ** 2 * np.eye(n)
        for fname in ('ngau_nhien', 'khoi5x5'):
            f = folds_random(n, np.random.default_rng(1)) if fname == 'ngau_nhien' else folds_block(s, 5, np.random.default_rng(1))
            Wx, Ws, Wb = W_knn(X, f, k), W_knn(s, f, k), W_mean(f)
            rx, rs_, rb = risk_formula(Wx, K), risk_formula(Ws, K), risk_formula(Wb, K)
            rok = risk_OK(K, C, f, sig ** 2)
            mc = np.zeros(3); r2l = []; ee = []
            Z = np.random.default_rng(7)
            for m in range(M):
                y = L @ Z.standard_normal(n) + sig * Z.standard_normal(n)
                hx, b = knn_cv(X, y, f, k); hs, _ = knn_cv(s, y, f, k)
                e = np.array([((y - hx) ** 2).mean(), ((y - hs) ** 2).mean(), ((y - b) ** 2).mean()])
                mc += e / M; r2l.append(1 - e[0] / e[2]); ee.append(e)
            pr('%s sigma=%.1f %s:' % (ykind, sig, fname),
               'kNN(x): cong thuc=%.5f MC=%.5f | kNN(s): %.5f / %.5f | trung binh tap huan: %.5f / %.5f | OK=%.5f' %
               (rx.mean(), mc[0], rs_.mean(), mc[1], rb.mean(), mc[2], rok.mean()))
            sd = np.std(ee, 0) / np.sqrt(M)
            pr('    sai so chuan MC: kNN(x) %.5f, kNN(s) %.5f, co so %.5f ; |cong thuc-MC|/se = %.2f, %.2f, %.2f' % (sd[0], sd[1], sd[2], abs(rx.mean()-mc[0])/sd[0], abs(rs_.mean()-mc[1])/sd[1], abs(rb.mean()-mc[2])/sd[2]))
            pr('    min_i[rui ro kNN(x)_i - OK_i] = %.2e ; min_i[kNN(s)_i - OK_i] = %.2e ; R2 u (1-E/E)=%.3f ; E[R2] MC=%.3f ; R2 cua OK=%.3f' %
               ((rx - rok).min(), (rs_ - rok).min(), 1 - rx.mean() / rb.mean(), np.mean(r2l), 1 - rok.mean() / rb.mean()))
            # khoang cach vi tri tu diem kiem tra toi cac lang gieng (trong so) cam sinh
            D = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2))
            pr('    khoang cach vi tri trung binh toi lang gieng: theo x = %.3f, theo s = %.3f' % ((Wx * D).sum(1).mean(), (Ws * D).sum(1).mean()))
pr('# thoi gian %.1f s' % (time.time() - t0))
