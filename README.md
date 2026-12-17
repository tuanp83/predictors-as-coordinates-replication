# Replication code: When predictors become coordinates

Code for the simulations, numerical checks and illustrations in

> A. T. Pham, *When Predictors Become Coordinates: Out-of-Sample Fit and Permutation Importance under Strong Spatial Dependence* (manuscript submitted to the Journal of Machine Learning Research).

This repository contains code only. Results, tables and figures are produced by running the scripts.

## Requirements

Simulations and the illustrations were run with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, scikit-learn 1.6.1 and pandas 2.3.3. The figure script also needs matplotlib. `illustration_vietnam/m1_dung_du_lieu.py` additionally needs geopandas.

```
pip install -r requirements.txt
```

All runs use **one process** and single-threaded linear algebra (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `MKL_NUM_THREADS=1`; the scripts set these themselves) and `n_jobs=1`. Running times are reported in the Online Appendix.

## Simulations and numerical checks (`simulations/`)

Run each script from inside `simulations/`; output goes to `simulations/ket_qua/`. Seeds are fixed in the scripts. Comments in the code are in Vietnamese (without diacritics).

| Script | Paper |
|---|---|
| `chung.py`, `matern_grid.py` | shared helpers (covariances, Gaussian field simulation, folds) |
| `k1b_R2_theo_p_200.py` | Table 2: gap $R^2(s)-R^2(x)$ of kNN by $p$ |
| `k20_lap20.py` | Table 3, parts (A) and (B): kNN and centered forest on a fixed realization |
| `k10_rung_R0_co_dinh_truong.py` | Table 3, part (C) |
| `k11_rung_R0_luoi_min.py` | Online Appendix: centered forest on a finer grid |
| `k7_knn_PI_co_dinh_truong.py` | kNN importance versus the bounds $L_\omega$, $U_\omega$ (Theorem on kNN importance) |
| `k8c_rung_200.py` | Table 4: five learners when $y\perp x$ |
| `k8_rung_ngau_nhien.py` | Online Appendix: tree structure of ExtraTrees vs Breiman forests; kriging formula for forests |
| `k21_doi_chung_PI.py` | Table 5, Lévy Brownian block: PI, CPI, LOCO, Sobol-MDA (run with `200 200`) |
| `k22_trong_che_do.py` | Table 5, Matérn block and PIMP row (run with `200,200 100,50 50 chinh`) |
| `k6b_kiem_dinh_hocmay.py` | Table 6: learner-based tests and $y$-side Monte Carlo tests |
| `k6d_co_mau_G.py` | Table 6 caption: rerun of the two Monte Carlo cells under $H_0$ |
| `k15_rung_la_toi_thieu.py` | Figure 1(a) and Online Appendix: forest with a minimum leaf size |
| `k18_extra_gioihan.py`, `k18b_saiso_gioihan.py` | Figure 1(b) and Online Appendix: exact limit for ExtraTrees |
| `ve_hinh_PI_theo_n.py` | Figure 1 (reads the outputs of k15, k18, k18b; writes `simulations/figures/`) |
| `k2_tap_xau_so_mu.py` | Online Appendix: exponent of the near-coincidence set |
| `k3_bieu_dien_kriging.py` | Online Appendix: kriging representation of the cross-validation risk |
| `k4_tam_quan_trong.py` | Online Appendix: mechanism of permutation importance (extrapolation) |
| `k5_cv_khoi.py` | Online Appendix: spatial blocking |
| `k14_nugget.py` | Online Appendix: regime with a nugget |
| `k16_extratrees.py` | Online Appendix: ExtraTrees lower bound on a fixed realization |
| `k17_extratrees_tuchoi.py` | Online Appendix: paths of query points in ExtraTrees |
| `k19_cart_goc.py` | Online Appendix: CART forests, root threshold and conditions (B1)–(B2) |

## Illustration on Vietnamese districts (`illustration_vietnam/`)

| Script | Role |
|---|---|
| `m1_dung_du_lieu.py` | aggregates the gridded open covariates (VIIRS Black Marble night lights, TROPOMI NO2) and OpenStreetMap expressway and industrial-zone layers to the 695 GADM 4.1 districts, and merges the district responses; writes `du_lieu/huyen_2023.csv`. It expects, in a local data directory (paths at the top of the script), the monthly gridded VIIRS Black Marble and TROPOMI NO2 panels, the OpenStreetMap-derived expressway and industrial-zone layers, the GADM 4.1 boundaries and the confidential district responses; these inputs are not included |
| `m2_phan_tich.py` | main analysis: real covariates and placebo Gaussian fields, random and blocked cross-validation, permutation importance, $y$-side Monte Carlo tests. Runs used: `y_lnVA 100 199 chinh` and `y_lnVA_L 30 199 phu` |
| `m3_chan_doan_mc.py` | additional diagnostic of the Monte Carlo test level (`40 25 99`) |
| `m4_du_lieu_tong_hop.py` | builds the synthetic data set distributed with the paper |

The two responses (district value added and value added per worker) are aggregated from confidential enterprise-level survey data and are **not** distributed. To run `m2_phan_tich.py` and `m3_chan_doan_mc.py` without them, copy the synthetic data set submitted with the paper (`districts_2023_synthetic.csv`, same columns) to `illustration_vietnam/du_lieu/huyen_2023.csv`. The synthetic data set also contains the five district-level covariates, so `m1_dung_du_lieu.py` is not needed for this. With the synthetic responses the pipeline runs end to end, but it does not reproduce the numbers reported for the real responses.

## Illustration on the California housing data (`illustration_california/`)

`ca_phan_tich.py` (run with `100 199 chinh`) uses the California housing data of Pace and Barry (1997). Download `cal_housing.tgz` from https://ndownloader.figshare.com/files/5976036 (SHA-256 `aaa5c9a6afe2225cc2aed2723682ae403280c4a3695a2ddda4ffb5d8215ea681`) and extract it to `illustration_california/du_lieu_tai/`, so that `du_lieu_tai/CaliforniaHousing/cal_housing.data` exists.

## License

MIT License (see `LICENSE`).
