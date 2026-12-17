"""Matern 5/2 field on a regular grid by circulant embedding (functions copied verbatim from the authors' helper module)."""
import numpy as np
def matern(r, rho=.3):
    x = np.sqrt(5) * r / rho; return (1 + x + x * x / 3) * np.exp(-x)

def matern_sampler(m, rho=.3, ext=12):
    """Nhung tuan hoan tren xuyen chu ky ext (=12: C(ext/2) ~ 1e-20, tranh 'gay khuc' o diem quan lai,
    vi bien do tan so cao cua Matern rat nho va Delta^2 chi doc tan so cao). Moi FFT phuc cho 2 truong doc lap."""
    N = ext * m; h = 1 / m; k = np.minimum(np.arange(N), N - np.arange(N)) * h
    C = matern(np.sqrt(k[:, None] ** 2 + k[None] ** 2), rho); lam = np.fft.fft2(C).real
    neg = lam.min() / lam.max(); lam = np.maximum(lam, 0); sq = np.sqrt(lam / (N * N))
    def f(rng, R):
        outF = np.empty((R, m, m))
        for r in range(0, R, 2):
            F = np.fft.fft2(sq * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))))
            outF[r] = F.real[:m, :m]
            if r + 1 < R: outF[r + 1] = F.imag[:m, :m]
        return outF
    return f, neg

