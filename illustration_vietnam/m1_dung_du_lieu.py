"""Minh họa S1 — bước 1: dựng dữ liệu cấp huyện GADM 4.1, năm 2023.

y : ln VA doanh nghiệp (VES 2023, tổng theo huyện); ln VA/lao động (phụ).
x thật: ln bức xạ đèn đêm VIIRS 2023 (lưới 0,05°), NO2 TROPOMI 2023 (lưới 0,1°),
        ln(1+km cao tốc đang khai thác 31/12/2023) (b6), khoảng cách tới cao tốc
        đã mở trước 31/12/2023, ln(1+ha vùng KCN trên OSM).
Ô lưới gán vào huyện theo tâm ô nằm trong đa giác; huyện không chứa tâm ô nào nhận
ô gần tâm huyện nhất. Không dùng chỉ số 'district' trong panel.npz.
Chạy: cần geopandas, một tiến trình.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

HOME = Path.home()
DN = HOME / "Data-NCKH"
OUT = Path(__file__).resolve().parent / "du_lieu"
CRS = "EPSG:32648"
NAM = "2023"

H = gpd.read_file(HOME / "Downloads/du_lieu_hanh_chinh_GSO/gadm41_VNM_2.json")[["GID_2", "NAME_1", "NAME_2", "geometry"]]
H = H.to_crs(CRS)
DAO = {"HoàngSa", "TrườngSa", "CônĐảo", "PhúQuốc", "KiênHải", "LýSơn", "BạchLongVĩ", "CôTô", "CồnCỏ", "PhúQuý"}
H["dao"] = H["NAME_2"].isin(DAO)
c = H.geometry.representative_point()
H["sx_km"], H["sy_km"] = c.x / 1000, c.y / 1000


def gop_luoi(f, nam, ten):
    z = np.load(f, allow_pickle=True)
    m = np.array([s.startswith(nam) for s in z["months"]])
    v = np.nanmean(np.where(np.isfinite(z["rad"][m]), z["rad"][m], np.nan), axis=0)
    P = gpd.GeoDataFrame({ten: v}, geometry=gpd.points_from_xy(z["lon"], z["lat"]), crs="EPSG:4326").to_crs(CRS)
    P = P[np.isfinite(P[ten])]
    J = gpd.sjoin(P, H[["GID_2", "geometry"]], predicate="within")
    g = J.groupby("GID_2")[ten].mean()
    s = H["GID_2"].map(g)
    thieu = s.isna()
    pts = gpd.GeoDataFrame(geometry=c[thieu].values, crs=CRS)
    nn = gpd.sjoin_nearest(pts, P[[ten, "geometry"]], how="left")
    nn = nn[~nn.index.duplicated()]
    s[thieu] = nn[ten].values
    return s.values, int(m.sum()), int(thieu.sum())


H["viirs"], nthang_v, thieu_v = gop_luoi(DN / "VIIRS_BlackMarble/grid005/panel.npz", NAM, "viirs")
H["no2"], nthang_n, thieu_n = gop_luoi(DN / "TROPOMI_NO2/grid01/panel.npz", NAM, "no2")

# cao tốc
P6 = pd.read_csv(DN / "KCN_CaoToc/ket_qua/cao_toc_panel_huyen_nam.csv")
km = P6[P6.nam == int(NAM)].set_index("GID_2")["km_khai_thac"]
H["km_cao_toc"] = H["GID_2"].map(km).fillna(0.0)
M = gpd.read_file(DN / "KCN_CaoToc/ket_qua/osm_cao_toc.gpkg", layer="motorway_co_ngay").to_crs(CRS)
M = M[M["ngay_mo_dau"] <= pd.Timestamp(f"{NAM}-12-31")]
H["kc_cao_toc_km"] = c.distance(M.geometry.union_all()).values / 1000
O = pd.read_csv(DN / "KCN_CaoToc/ket_qua/osm_chi_so_huyen.csv")
H["kcn_ha"] = H["GID_2"].map(O.set_index("GID_2")["kcn_osm_ha"]).fillna(0.0)

# VES
V = pd.read_csv(DN / f"VES_ket_qua/{NAM}/huyen/va_huyen_GADM_{NAM}.csv")
H = H.merge(V[["GID_2", "VA", "L_cuoi", "so_DN"]], on="GID_2", how="left")

D = pd.DataFrame(H.drop(columns="geometry"))
ok = (~D.dao) & (D.VA > 0) & (D.L_cuoi > 0) & (D.viirs > 0) & D.no2.notna()
D = D[ok].copy()
D["y_lnVA"] = np.log(D.VA)
D["y_lnVA_L"] = np.log(D.VA / D.L_cuoi)
D["x_ln_viirs"] = np.log(D.viirs)
D["x_no2"] = D.no2 / 1e15 if D.no2.median() > 1e10 else D.no2
D["x_ln_km_cao_toc"] = np.log1p(D.km_cao_toc)
D["x_kc_cao_toc"] = D.kc_cao_toc_km
D["x_ln_kcn_ha"] = np.log1p(D.kcn_ha)
cols = ["GID_2", "NAME_1", "NAME_2", "sx_km", "sy_km", "y_lnVA", "y_lnVA_L",
        "x_ln_viirs", "x_no2", "x_ln_km_cao_toc", "x_kc_cao_toc", "x_ln_kcn_ha", "so_DN"]
D[cols].to_csv(OUT / f"huyen_{NAM}.csv", index=False, encoding="utf-8-sig")

with open(OUT / f"huyen_{NAM}_GHI_CHU.txt", "w") as fh:
    fh.write(f"Huyen GADM: {len(H)}; dao bo: {int(H.dao.sum())}; giu (VA>0, L>0, VIIRS>0, co NO2): {len(D)}\n")
    fh.write(f"VIIRS: {nthang_v} thang {NAM}; huyen lay o gan nhat: {thieu_v}\n")
    fh.write(f"NO2: {nthang_n} thang {NAM}; huyen lay o gan nhat: {thieu_n}; trung vi goc {H.no2.median():.4g}\n")
    fh.write(D[cols[3:]].describe().T.round(3).to_string() + "\n")
    fh.write("Tuong quan:\n" + D[cols[5:12]].corr().round(2).to_string() + "\n")
print(open(OUT / f"huyen_{NAM}_GHI_CHU.txt").read())
