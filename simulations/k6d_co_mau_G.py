"""k6d: kiem tra lai co mau cua kiem dinh MC phia y cho thong ke hoc may G = R2_kNN(s,x) - R2_kNN(s)
(k6b cho 0.090 voi R=200, lech 2.7 sai so chuan). R=1000, hat giong khac. Ly thuyet (Menh de MC): dung 0.05."""
import time, numpy as np
from chung import cov, chol, std
import k6b_kiem_dinh_hocmay as K  # chi dung ham; phan chinh cua k6b nam duoi __main__
t0 = time.time(); rng = np.random.default_rng(4242); R = 1000
rej = np.mean([K.one(0., rng, False) for _ in range(R)], 0)
s = 'Y,X LB sigma=.5 n=576 R=%d: MC cho G %.4f | MC Laplace %.4f (se %.4f)\n# thoi gian %.1f s\n' % (R, rej[0], rej[1], np.sqrt(.05 * .95 / R), time.time() - t0)
open('ket_qua/k6d_co_mau_G.txt', 'w').write(s); print(s)
