"""Ham dung chung cho kiem tra so khung S1. MOT tien trinh, BLAS mot luong."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.spatial import cKDTree

def cov_LB(s):
    """Hiep phuong sai Levy-Brown: 0.5(|s|+|t|-|s-t|)."""
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2)); r = np.sqrt((s ** 2).sum(1))
    return 0.5 * (r[:, None] + r[None] - d)

def cov_M52(s, rho=0.3):
    d = np.sqrt(((s[:, None] - s[None]) ** 2).sum(2)) / rho
    return (1 + 5 ** .5 * d + 5 * d * d / 3) * np.exp(-5 ** .5 * d)

def cov(s, kind, rho=0.3):
    if kind == 'LB': return cov_LB(s)
    if kind == 'M52': return cov_M52(s, rho)
    raise ValueError(kind)

def chol(K):
    return np.linalg.cholesky(K + 1e-9 * np.trace(K) / len(K) * np.eye(len(K)))

def fields(s, kind, rng, q, rho=0.3):
    """q truong Gauss doc lap cung loai tai cac vi tri s (n x q)."""
    return chol(cov(s, kind, rho)) @ rng.standard_normal((len(s), q))

def std(A):
    A = np.asarray(A, float)
    return (A - A.mean(0)) / A.std(0)

def folds_random(n, rng, K=5):
    return rng.permutation(n) % K

def folds_block(s, g, rng, K=5):
    """Khoi g x g; neu g*g <= K: bo-mot-khoi; nguoc lai gan ngau nhien cac khoi vao K gap."""
    c = np.minimum((s[:, 0] * g).astype(int), g - 1) * g + np.minimum((s[:, 1] * g).astype(int), g - 1)
    if g * g <= K: return c
    return (rng.permutation(g * g) % K)[c]

def knn_cv(F, y, f, k):
    """Du bao ngoai mau kNN (trung binh k lang gieng) theo gap f. Tra ve du bao va trung binh tap huan."""
    h = np.empty(len(y)); b = np.empty(len(y))
    for j in np.unique(f):
        te = f == j; tr = ~te
        idx = cKDTree(F[tr]).query(F[te], k=k)[1]
        if k == 1: idx = idx[:, None]
        h[te] = y[tr][idx].mean(1); b[te] = y[tr].mean()
    return h, b

def r2(y, h, b):
    return 1 - ((y - h) ** 2).sum() / ((y - b) ** 2).sum()

def W_knn(F, f, k):
    n = len(F); W = np.zeros((n, n))
    for j in np.unique(f):
        te = np.where(f == j)[0]; tr = np.where(f != j)[0]
        idx = cKDTree(F[tr]).query(F[te], k=k)[1]
        for a, i in enumerate(te): W[i, tr[idx[a]]] = 1 / k
    return W

def W_mean(f):
    n = len(f); W = np.zeros((n, n))
    for j in np.unique(f):
        te = f == j; tr = f != j; W[np.ix_(te, tr)] = 1 / tr.sum()
    return W

def risk_formula(W, K):
    A = np.eye(len(W)) - W
    return np.einsum('ij,jk,ik->i', A, K, A)          # vector a_i' K a_i

def risk_OK(K, C, f, s2):
    """Rui ro kriging thong thuong voi nhieu: du bao y_i tu y_tr, K = C + s2 I (C: hiep phuong sai tong quat hoa)."""
    n = len(K); r = np.empty(n)
    for j in np.unique(f):
        te = np.where(f == j)[0]; tr = np.where(f != j)[0]; m = len(tr)
        A = np.zeros((m + 1, m + 1)); A[:m, :m] = K[np.ix_(tr, tr)]; A[:m, m] = 1; A[m, :m] = 1
        B = np.zeros((m + 1, len(te))); B[:m] = C[np.ix_(tr, te)]; B[m] = 1
        Wt = np.linalg.solve(A, B)[:m]                  # trong so (m x |te|), tong = 1
        for a, i in enumerate(te):
            av = np.zeros(n); av[i] = 1; av[tr] -= Wt[:, a]
            r[i] = av @ K @ av
    return r


def part_pred(Xtr, ytr, Xq, h):
    ctr = np.floor(Xtr / h).astype(np.int64); cq = np.floor(Xq / h).astype(np.int64)
    allc = np.vstack([ctr, cq]); _, inv = np.unique(allc, axis=0, return_inverse=True); inv = inv.ravel()
    itr, iq = inv[:len(ctr)], inv[len(ctr):]
    sm = np.bincount(itr, ytr, minlength=inv.max() + 1); ct = np.bincount(itr, minlength=inv.max() + 1)
    return np.where(ct[iq] > 0, sm[iq] / np.maximum(ct[iq], 1), ytr.mean())

