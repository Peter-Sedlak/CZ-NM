"""
CZ-NM Regional - High-Resolution Land-Use (CORINE 100m + ESA WorldCover 10m)
& Soil Hydraulics (ISRIC SoilGrids v2.0 250m) Static Geodata Builder

Enriches data/static/static_processed.npz (already upgraded to Copernicus DEM GLO-90) with:
  1. Seamless CORINE Land Cover 2018 (100m, EEA39) + ESA WorldCover 2021 (10m) fallback
     for Kaliningrad, Belarus, Ukraine, and any CORINE NoData gaps:
     - Fractional area-averaged z0_lu, albedo_summer/winter, veg_max/min, lai_max/min,
       rs_min (stomatal resistance), urb_frac (urban fraction), refined fr_land (100m water),
       and dominant WRF-IGBP lu_index (1..20).
  2. ISRIC SoilGrids v2.0 (250m, 100% pan-European coverage including Kaliningrad/Belarus/Ukraine):
     - Area-averaged sand, clay, and soil organic carbon (soc) across 0-5cm & 15-30cm depths.
     - Continuous Cosby (1984) + CLM5 organic-carbon pedotransfer hydraulics:
       soil_thsat, soil_thfc, soil_thwilt, soil_psisat, soil_ksat, soil_bexp, and USDA soil_type (1..12).
"""

import os
import sys
import time
import shutil
import tarfile
import argparse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.platform_paths import configure_cuda_env, default_static_cache_root
configure_cuda_env()

import numpy as np
import cupy as cp
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, P_TOP, P_REF, STATIC_FILENAME
)
from src.vertical_coords import VerticalCoordinate
from src.build_static_copernicus import LambertProjector

CORINE_URL = "https://eurac-eo.s3.eu-west-1.amazonaws.com/CLC2018/corine_lcl_20180101000000.tif"
WORLDCOVER_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"
SOILGRIDS_BASE = "https://files.isric.org/soilgrids/latest/data"
WPS_BASE_URL = "https://www2.mmm.ucar.edu/wrf/src/wps_files"

_CACHE_ROOT = default_static_cache_root()
CORINE_CACHE_DIR = _CACHE_ROOT / "corine_2018"
WORLDCOVER_CACHE_DIR = _CACHE_ROOT / "worldcover_2021"
SOILGRIDS_CACHE_DIR = _CACHE_ROOT / "soilgrids_250m"
WPS_MODIS_CACHE_DIR = _CACHE_ROOT / "wps_modis"


# =============================================================================
# CORINE CLC 2018 (Grid_Code 1..44) -> Physical Noah-MP / WRF-IGBP Parameter LUT
# Columns: (z0_lu [m], alb_sum, alb_win, veg_max, veg_min, lai_max, lai_min,
#           rs_min [s/m], urb_frac, is_water, igbp_id [1..20])
# =============================================================================
CORINE_LUT = np.zeros((45, 11), dtype=np.float64)
_CLC_SPEC = {
    # Artificial surfaces
    1:  (0.90, 0.150, 0.160, 0.15, 0.10, 0.6, 0.3, 400.0, 0.92, 0.0, 13),  # 111 Continuous urban
    2:  (0.65, 0.160, 0.170, 0.38, 0.22, 1.4, 0.6, 260.0, 0.65, 0.0, 13),  # 112 Discontinuous urban
    3:  (0.75, 0.170, 0.180, 0.12, 0.08, 0.5, 0.2, 400.0, 0.88, 0.0, 13),  # 121 Industrial/commercial
    4:  (0.35, 0.150, 0.160, 0.20, 0.12, 0.8, 0.4, 300.0, 0.75, 0.0, 13),  # 122 Road & rail
    5:  (0.55, 0.160, 0.170, 0.10, 0.05, 0.4, 0.2, 350.0, 0.85, 0.0, 13),  # 123 Port areas
    6:  (0.15, 0.180, 0.190, 0.45, 0.30, 1.5, 0.8, 160.0, 0.50, 0.0, 13),  # 124 Airports
    7:  (0.20, 0.220, 0.220, 0.12, 0.08, 0.4, 0.2, 260.0, 0.35, 0.0, 16),  # 131 Mineral extraction
    8:  (0.20, 0.200, 0.200, 0.18, 0.10, 0.6, 0.3, 240.0, 0.35, 0.0, 16),  # 132 Dump sites
    9:  (0.25, 0.210, 0.210, 0.15, 0.08, 0.5, 0.2, 260.0, 0.45, 0.0, 16),  # 133 Construction
    10: (0.35, 0.165, 0.175, 0.72, 0.45, 2.8, 1.2,  95.0, 0.25, 0.0, 10),  # 141 Green urban
    11: (0.25, 0.175, 0.185, 0.70, 0.42, 2.4, 1.0,  95.0, 0.20, 0.0, 10),  # 142 Sport & leisure
    # Agricultural areas
    12: (0.12, 0.190, 0.170, 0.82, 0.22, 3.4, 0.5,  65.0, 0.00, 0.0, 12),  # 211 Non-irrigated arable
    13: (0.12, 0.180, 0.170, 0.88, 0.28, 3.8, 0.6,  55.0, 0.00, 0.0, 12),  # 212 Permanently irrigated
    14: (0.10, 0.150, 0.150, 0.85, 0.20, 3.6, 0.4,  50.0, 0.00, 0.0, 12),  # 213 Rice fields
    15: (0.25, 0.185, 0.185, 0.68, 0.30, 2.4, 0.8,  90.0, 0.00, 0.0, 14),  # 221 Vineyards
    16: (0.35, 0.175, 0.180, 0.75, 0.38, 3.0, 1.0,  85.0, 0.00, 0.0, 14),  # 222 Fruit trees
    17: (0.32, 0.180, 0.180, 0.68, 0.50, 2.6, 1.8, 110.0, 0.00, 0.0, 14),  # 223 Olive groves
    18: (0.08, 0.190, 0.180, 0.86, 0.50, 3.0, 1.2,  70.0, 0.00, 0.0, 10),  # 231 Pastures
    19: (0.20, 0.185, 0.175, 0.80, 0.32, 3.2, 0.8,  75.0, 0.00, 0.0, 14),  # 241 Annual/permanent crops
    20: (0.18, 0.185, 0.175, 0.82, 0.35, 3.3, 0.9,  72.0, 0.05, 0.0, 14),  # 242 Complex cultivation
    21: (0.25, 0.175, 0.170, 0.84, 0.42, 3.6, 1.2,  80.0, 0.02, 0.0, 14),  # 243 Ag + natural veg
    22: (0.40, 0.165, 0.170, 0.80, 0.45, 3.5, 1.5,  95.0, 0.00, 0.0,  8),  # 244 Agro-forestry
    # Forests & semi-natural
    23: (0.85, 0.140, 0.160, 0.92, 0.40, 5.0, 1.0, 100.0, 0.00, 0.0,  4),  # 311 Broad-leaved forest
    24: (0.95, 0.110, 0.120, 0.90, 0.82, 4.8, 4.0, 140.0, 0.00, 0.0,  1),  # 312 Coniferous forest
    25: (0.90, 0.125, 0.140, 0.91, 0.62, 4.9, 2.5, 120.0, 0.00, 0.0,  5),  # 313 Mixed forest
    26: (0.08, 0.200, 0.190, 0.78, 0.40, 2.5, 0.9,  75.0, 0.00, 0.0, 10),  # 321 Natural grassland
    27: (0.22, 0.160, 0.170, 0.72, 0.50, 2.6, 1.5, 120.0, 0.00, 0.0,  7),  # 322 Moors & heathland
    28: (0.25, 0.170, 0.175, 0.68, 0.48, 2.4, 1.5, 130.0, 0.00, 0.0,  7),  # 323 Sclerophyllous veg
    29: (0.45, 0.150, 0.160, 0.80, 0.48, 3.4, 1.5, 110.0, 0.00, 0.0,  8),  # 324 Transitional woodland
    30: (0.02, 0.300, 0.300, 0.05, 0.03, 0.2, 0.1, 300.0, 0.00, 0.0, 16),  # 331 Beaches/dunes/sands
    31: (0.25, 0.240, 0.260, 0.05, 0.03, 0.2, 0.1, 400.0, 0.00, 0.0, 16),  # 332 Bare rock
    32: (0.15, 0.220, 0.230, 0.30, 0.18, 1.0, 0.5, 180.0, 0.00, 0.0, 16),  # 333 Sparsely vegetated
    33: (0.12, 0.140, 0.150, 0.20, 0.10, 0.6, 0.3, 220.0, 0.00, 0.0, 16),  # 334 Burnt areas
    34: (0.02, 0.600, 0.750, 0.00, 0.00, 0.1, 0.1, 500.0, 0.00, 0.0, 15),  # 335 Glaciers/perp snow
    # Wetlands
    35: (0.15, 0.140, 0.150, 0.78, 0.45, 2.8, 1.0,  65.0, 0.00, 0.0, 11),  # 411 Inland marshes
    36: (0.15, 0.135, 0.145, 0.75, 0.45, 2.5, 1.0,  70.0, 0.00, 0.0, 11),  # 412 Peatbogs
    37: (0.10, 0.150, 0.155, 0.65, 0.35, 2.0, 0.8,  80.0, 0.00, 0.0, 11),  # 421 Salt marshes
    38: (0.02, 0.220, 0.220, 0.05, 0.02, 0.2, 0.1, 300.0, 0.00, 0.0, 11),  # 422 Salines
    39: (0.01, 0.140, 0.140, 0.05, 0.02, 0.2, 0.1, 200.0, 0.00, 0.5, 11),  # 423 Intertidal flats
    # Water bodies
    40: (0.0002, 0.080, 0.080, 0.0, 0.0, 0.0, 0.0, 100.0, 0.00, 1.0, 17),  # 511 Water courses
    41: (0.0002, 0.080, 0.080, 0.0, 0.0, 0.0, 0.0, 100.0, 0.00, 1.0, 17),  # 512 Water bodies
    42: (0.0002, 0.080, 0.080, 0.0, 0.0, 0.0, 0.0, 100.0, 0.00, 1.0, 17),  # 521 Coastal lagoons
    43: (0.0002, 0.080, 0.080, 0.0, 0.0, 0.0, 0.0, 100.0, 0.00, 1.0, 17),  # 522 Estuaries
    44: (0.0002, 0.080, 0.080, 0.0, 0.0, 0.0, 0.0, 100.0, 0.00, 1.0, 17),  # 523 Sea and ocean
}
for _k, _v in _CLC_SPEC.items():
    CORINE_LUT[_k] = _v

# ESA WorldCover 2021 (10m) -> equivalent CORINE class ID (1..44)
WC_TO_CORINE = np.zeros(105, dtype=np.int16)
WC_TO_CORINE[10] = 25   # Tree cover -> Mixed forest
WC_TO_CORINE[20] = 29   # Shrubland -> Transitional woodland-shrub
WC_TO_CORINE[30] = 26   # Grassland -> Natural grassland
WC_TO_CORINE[40] = 12   # Cropland -> Non-irrigated arable
WC_TO_CORINE[50] = 2    # Built-up -> Discontinuous urban
WC_TO_CORINE[60] = 32   # Bare / sparse -> Sparsely vegetated
WC_TO_CORINE[70] = 34   # Snow and ice -> Glaciers/snow
WC_TO_CORINE[80] = 44   # Permanent water -> Water
WC_TO_CORINE[90] = 35   # Herbaceous wetland -> Inland marshes
WC_TO_CORINE[95] = 35   # Mangroves -> Inland marshes
WC_TO_CORINE[100] = 27  # Moss and lichen -> Moors/heathland


def download_file(url: str, dst: Path, min_size: int = 1000, timeout: int = 60):
    if dst.exists() and dst.stat().st_size >= min_size:
        return "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CZ-NM-Regional/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 19)
            tmp.replace(dst)
            return "downloaded"
        except urllib.error.HTTPError as e:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if e.code == 404:
                return "404"
            if attempt == 2:
                raise
            time.sleep(1.0 + attempt)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(1.0 + attempt)
    return "failed"


def classify_usda_soil(sand_frac: np.ndarray, clay_frac: np.ndarray) -> np.ndarray:
    """
    Exact USDA Soil Texture Triangle -> CZ-NM LSM USDA class (1..12):
      1=Sand, 2=Loamy Sand, 3=Sandy Loam, 4=Silt Loam, 5=Silt, 6=Loam,
      7=Sandy Clay Loam, 8=Silty Clay Loam, 9=Clay Loam, 10=Sandy Clay,
      11=Silty Clay, 12=Clay
    """
    s = np.clip(sand_frac * 100.0, 0.0, 100.0)
    c = np.clip(clay_frac * 100.0, 0.0, 100.0)
    si = np.clip(100.0 - s - c, 0.0, 100.0)
    out = np.full(s.shape, 6, dtype=np.int32)  # default Loam (6)

    # Exact USDA boundaries (evaluated general -> specific)
    out[(si >= 50.0) & (c >= 12.0) & (c < 27.0)] = 4      # Silt Loam
    out[(si >= 50.0) & (si < 80.0) & (c < 12.0)] = 4      # Silt Loam
    out[(si >= 80.0) & (c < 12.0)] = 5                    # Silt
    out[(c >= 7.0) & (c < 20.0) & (s > 52.0) & ((s - 2.0 * c) > 30.0)] = 3  # Sandy Loam
    out[(c < 7.0) & (si < 50.0) & (s > 43.0)] = 3         # Sandy Loam
    out[(c >= 20.0) & (c < 35.0) & (si < 28.0) & (s > 45.0)] = 7  # Sandy Clay Loam
    out[(c >= 27.0) & (c < 40.0) & (s > 20.0) & (s <= 45.0)] = 9  # Clay Loam
    out[(c >= 27.0) & (c < 40.0) & (s <= 20.0)] = 8       # Silty Clay Loam
    out[(c >= 35.0) & (s >= 45.0)] = 10                   # Sandy Clay
    out[(c >= 40.0) & (si >= 40.0)] = 11                  # Silty Clay
    out[(c >= 40.0) & (s < 45.0) & (si < 40.0)] = 12      # Clay
    # Loamy Sand & Sand (strictest sand corners)
    out[((s - c) >= 70.0) & ((s + 0.5 * c) >= 85.0) & ((s - 1.5 * c) < 85.0)] = 2  # Loamy Sand
    out[((s - 1.5 * c) >= 85.0)] = 1                      # Sand
    return out


def compute_soil_hydraulics(sand_f: np.ndarray, clay_f: np.ndarray, soc_gkg: np.ndarray):
    """
    Cosby (1984) mineral pedotransfer + CLM5 Lawrence & Slater (2008) organic matter blend.
    Returns (th_sat, th_fc, th_wilt, psi_sat [m], k_sat [m/s], b_exp, usda_class).
    """
    s = np.clip(sand_f, 0.02, 0.96).astype(np.float64)
    c = np.clip(clay_f, 0.02, 0.80).astype(np.float64)
    soc = np.clip(soc_gkg, 0.0, 250.0).astype(np.float64)

    # Mineral Cosby (1984) equations
    thsat_m = 0.489 - 0.126 * s
    b_m = 2.91 + 15.9 * c
    psisat_m = 0.01 * (10.0 ** (1.88 - 1.31 * s))  # [m]
    ksat_m = 7.0556e-6 * (10.0 ** (-0.60 + 1.26 * s - 0.64 * c))  # [m/s]

    # Organic carbon peat blending (CLM5 standard; capped <= 0.45 for stability)
    f_om = np.clip(soc / 130.0, 0.0, 0.45)
    th_sat = (1.0 - f_om) * thsat_m + f_om * 0.78
    b_exp = (1.0 - f_om) * b_m + f_om * 2.70
    psi_sat = (1.0 - f_om) * psisat_m + f_om * 0.012
    # Geometric mean for K_sat blending
    k_sat = np.exp((1.0 - f_om) * np.log(np.maximum(ksat_m, 1e-8)) + f_om * np.log(2.8e-5))

    # Field capacity (33 kPa -> 3.36 m) and Wilting point (1500 kPa -> 152.9 m)
    th_fc = th_sat * np.power(np.clip(psi_sat / 3.36, 1e-4, 0.95), 1.0 / b_exp)
    th_wilt = th_sat * np.power(np.clip(psi_sat / 152.9, 1e-5, 0.90), 1.0 / b_exp)

    # Physical bounds matching LSM numerical stability
    th_sat = np.clip(th_sat, 0.36, 0.72)
    th_fc = np.clip(th_fc, 0.10, th_sat - 0.05)
    th_wilt = np.clip(th_wilt, 0.025, th_fc - 0.04)
    psi_sat = np.clip(psi_sat, 0.03, 0.90)
    k_sat = np.clip(k_sat, 5.0e-7, 1.5e-4)
    b_exp = np.clip(b_exp, 3.0, 12.5)
    usda = classify_usda_soil(s, c)

    return (
        th_sat.astype(np.float32),
        th_fc.astype(np.float32),
        th_wilt.astype(np.float32),
        psi_sat.astype(np.float32),
        k_sat.astype(np.float32),
        b_exp.astype(np.float32),
        usda,
    )


def process_corine_and_worldcover(lat_grid: np.ndarray, lon_grid: np.ndarray, proj: LambertProjector, workers: int = 12, fr_land_hint: np.ndarray = None):
    """
    1. Area-averages CORINE 2018 100m across EEA39 onto CZ-NM 2.0 km Lambert grid.
    2. Detects any cells missing CORINE data (Kaliningrad, Belarus, Ukraine, border gaps),
       downloads the overlapping 3x3 deg ESA WorldCover 2021 10m tiles, and seamlessly
       splices them in using the identical physical parameter LUT.
    """
    t0 = time.perf_counter()
    # Only stream Europe-only CORINE 2018 (EPSG:3035) if the domain overlaps EEA39 Europe;
    # domains outside Europe (Americas, Asia, SH, open Atlantic) use global ESA WorldCover 10m directly!
    overlaps_europe = (
        float(lat_grid.max()) >= 26.0
        and float(lat_grid.min()) <= 72.0
        and float(lon_grid.max()) >= -26.0
        and float(lon_grid.min()) <= 46.0
    )
    if overlaps_europe:
        corine_tif = CORINE_CACHE_DIR / "corine_lcl_20180101000000.tif"
        st = download_file(CORINE_URL, corine_tif, min_size=100_000_000, timeout=180)
        print(f"[LandUse] CORINE 2018 100m ({st}): {corine_tif}")
    else:
        corine_tif = None
        print("[LandUse] Domain outside Europe (EEA39) -> skipping CORINE, using global ESA WorldCover 2021 10m.")

    # Accumulators for fractional area averaging (10 continuous parameters + IGBP vote counts)
    # 0:log(z0), 1:alb_sum, 2:alb_win, 3:veg_max, 4:veg_min, 5:lai_max, 6:lai_min, 7:rs_min, 8:urb_frac, 9:water
    acc = np.zeros((10, TOTAL_2D), dtype=np.float64)
    cnt = np.zeros(TOTAL_2D, dtype=np.int64)
    igbp_votes = np.zeros((TOTAL_2D, 21), dtype=np.int32)

    def _accumulate_classes(flat_idx: np.ndarray, clc_codes: np.ndarray):
        valid = (clc_codes >= 1) & (clc_codes <= 44)
        if not np.any(valid):
            return
        fi = flat_idx[valid]
        cc = clc_codes[valid]
        p = CORINE_LUT[cc]  # (N, 11)
        cnt[:] += np.bincount(fi, minlength=TOTAL_2D)
        acc[0] += np.bincount(fi, weights=np.log(np.maximum(p[:, 0], 1e-4)), minlength=TOTAL_2D)
        for col in range(1, 10):
            acc[col] += np.bincount(fi, weights=p[:, col], minlength=TOTAL_2D)
        igbp = p[:, 10].astype(np.int32)
        np.add.at(igbp_votes, (fi, igbp), 1)

    if corine_tif is not None and corine_tif.exists():
        with rasterio.open(corine_tif) as src:
            tr_to_3035 = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            tr_to_4326 = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            in_eu_pts = (lat_grid >= 25.0) & (lat_grid <= 73.0) & (lon_grid >= -28.0) & (lon_grid <= 48.0)
            xs_dom, ys_dom = tr_to_3035.transform(lon_grid[in_eu_pts], lat_grid[in_eu_pts])
            fin_xy = np.isfinite(xs_dom) & np.isfinite(ys_dom)
            if np.any(fin_xy):
                pad_m = 10000.0
                win = from_bounds(
                    float(xs_dom[fin_xy].min()) - pad_m,
                    float(ys_dom[fin_xy].min()) - pad_m,
                    float(xs_dom[fin_xy].max()) + pad_m,
                    float(ys_dom[fin_xy].max()) + pad_m,
                    src.transform,
                ).round_offsets().round_lengths()
                r0 = max(0, int(win.row_off))
                c0 = max(0, int(win.col_off))
                r1 = min(src.height, int(win.row_off + win.height))
                c1 = min(src.width, int(win.col_off + win.width))
                nrows, ncols = max(0, r1 - r0), max(0, c1 - c0)
            else:
                r0 = c0 = nrows = ncols = 0
            cor_stride = 3 if DX >= 8000.0 else 1
            print(f"[LandUse] Streaming CORINE 100m window: {nrows} x {ncols} px (stride={cor_stride})...")

            chunk_h = 1200
            xs_1d = src.transform.c + (np.arange(c0, c0 + ncols, cor_stride, dtype=np.float64) + 0.5) * src.transform.a if ncols > 0 else np.empty(0)
            for dy in range(0, nrows, chunk_h):
                h = min(chunk_h, nrows - dy)
                sub_win = rasterio.windows.Window(c0, r0 + dy, ncols, h)
                block = src.read(1, window=sub_win)[::cor_stride, ::cor_stride]
                valid_px = (block >= 1) & (block <= 44)
                if not np.any(valid_px):
                    continue
                ys_1d = src.transform.f + (np.arange(r0 + dy, r0 + dy + h, cor_stride, dtype=np.float64) + 0.5) * src.transform.e
                x2d, y2d = np.meshgrid(xs_1d, ys_1d)
                lo, la = tr_to_4326.transform(x2d[valid_px], y2d[valid_px])
                ti, tj = proj.latlon_to_grid_ij(la, lo)
                inb = (ti >= 0) & (ti < NX_STRIDE) & (tj >= 0) & (tj < NY_STRIDE)
                if not np.any(inb):
                    continue
                fi = tj[inb].astype(np.int64) * NX_STRIDE + ti[inb].astype(np.int64)
                _accumulate_classes(fi, block[valid_px][inb].astype(np.int32))
                if ((dy // chunk_h) + 1) % 5 == 0 or (dy + h) == nrows:
                    print(f"  CORINE rows {dy+h:5d}/{nrows} ({time.perf_counter()-t0:.1f}s)")

    # Identify cells with missing or partial CORINE coverage (skip open ocean when DEM hint available)
    min_cor_px = 40 if DX >= 8000.0 else 120
    need_wc = (cnt < min_cor_px)
    if fr_land_hint is not None and DX >= 8000.0:
        need_wc &= (fr_land_hint >= 0.01)
    n_need = int(np.sum(need_wc))
    print(f"[LandUse] CORINE complete ({time.perf_counter()-t0:.1f}s). Cells needing ESA WorldCover 10m fill: {n_need} ({100.0*n_need/TOTAL_2D:.2f}%)")

    if n_need > 0:
        # Determine exact 3x3 deg WorldCover tiles overlapping missing cells
        lat_m = lat_grid[need_wc]
        lon_m = lon_grid[need_wc]
        wc_tiles = sorted({
            (int(np.floor(la / 3.0)) * 3, int(np.floor(lo / 3.0)) * 3)
            for la, lo in zip(lat_m, lon_m)
        })
        print(f"[LandUse] Fetching {len(wc_tiles)} ESA WorldCover 2021 10m tiles: {wc_tiles}")

        wc_paths = []
        def _dl_wc(lat_t, lon_t):
            ns = "N" if lat_t >= 0 else "S"
            ew = "E" if lon_t >= 0 else "W"
            fname = f"ESA_WorldCover_10m_2021_v200_{ns}{abs(lat_t):02d}{ew}{abs(lon_t):03d}_Map.tif"
            url = f"{WORLDCOVER_BASE}/{fname}"
            dst = WORLDCOVER_CACHE_DIR / fname
            res = download_file(url, dst, min_size=50_000, timeout=120)
            return (res, dst)

        with ThreadPoolExecutor(max_workers=min(workers, 8)) as ex:
            for res, dst in ex.map(lambda t: _dl_wc(t[0], t[1]), wc_tiles):
                if res in ("cached", "downloaded"):
                    wc_paths.append(dst)
                    print(f"  WorldCover [{res:10s}] {dst.name}")
                else:
                    print(f"  WorldCover [{res:10s}] {dst.name} (ocean/missing)")

        # Accumulate WorldCover ONLY into cells where CORINE is incomplete (need_wc).
        # Use native 10m (stride=1) when DX < 150m so 30-100m cells get ~9-100 pixels with zero empty-bin ocean holes!
        acc_wc = np.zeros((10, TOTAL_2D), dtype=np.float64)
        cnt_wc = np.zeros(TOTAL_2D, dtype=np.int64)
        igbp_wc = np.zeros((TOTAL_2D, 21), dtype=np.int32)
        stride = 15 if DX >= 8000.0 else (1 if DX < 150.0 else 5)
        lat_lo_dom, lat_hi_dom = float(lat_grid.min()) - 0.02, float(lat_grid.max()) + 0.02
        lon_lo_dom, lon_hi_dom = float(lon_grid.min()) - 0.02, float(lon_grid.max()) + 0.02

        for wpath in wc_paths:
            with rasterio.open(wpath) as src:
                H, W = src.height, src.width
                tr = src.transform
                # Restrict read window to the exact domain bounding box (essential for fast native 10m stride=1)
                c_start = max(0, int(np.floor((lon_lo_dom - tr.c) / tr.a)))
                c_end = min(W, int(np.ceil((lon_hi_dom - tr.c) / tr.a)))
                r_start = max(0, int(np.floor((lat_hi_dom - tr.f) / tr.e)))
                r_end = min(H, int(np.ceil((lat_lo_dom - tr.f) / tr.e)))
                if c_end <= c_start or r_end <= r_start:
                    continue
                cw = c_end - c_start
                lons_1d = tr.c + (np.arange(c_start, c_end, stride, dtype=np.float64) + 0.5) * tr.a
                chunk_rows = 1500 if stride == 1 else 3000
                for r0 in range(r_start, r_end, chunk_rows):
                    rh = min(chunk_rows, r_end - r0)
                    blk = src.read(1, window=rasterio.windows.Window(c_start, r0, cw, rh))[::stride, ::stride]
                    lats_1d = tr.f + (np.arange(r0, r0 + rh, stride, dtype=np.float64) + 0.5) * tr.e
                    lo2, la2 = np.meshgrid(lons_1d, lats_1d)
                    ti, tj = proj.latlon_to_grid_ij(la2, lo2)
                    inb = (ti >= 0) & (ti < NX_STRIDE) & (tj >= 0) & (tj < NY_STRIDE)
                    if not np.any(inb):
                        continue
                    fi_all = tj[inb].astype(np.int64) * NX_STRIDE + ti[inb].astype(np.int64)
                    # Restrict to cells that actually need WorldCover fill!
                    mask_need = need_wc[fi_all]
                    if not np.any(mask_need):
                        continue
                    fi = fi_all[mask_need]
                    raw_wc = blk[inb][mask_need]
                    clc_eq = WC_TO_CORINE[np.clip(raw_wc, 0, 104)]
                    valid = (clc_eq >= 1) & (clc_eq <= 44)
                    if not np.any(valid):
                        continue
                    fi = fi[valid]
                    p = CORINE_LUT[clc_eq[valid]]
                    cnt_wc[:] += np.bincount(fi, minlength=TOTAL_2D)
                    acc_wc[0] += np.bincount(fi, weights=np.log(np.maximum(p[:, 0], 1e-4)), minlength=TOTAL_2D)
                    for col in range(1, 10):
                        acc_wc[col] += np.bincount(fi, weights=p[:, col], minlength=TOTAL_2D)
                    np.add.at(igbp_wc, (fi, p[:, 10].astype(np.int32)), 1)

        # Blend CORINE (where partial along border) + WorldCover seamlessly!
        # When DX < 150m, native 10m WorldCover is much sharper than 100m CORINE -> prioritize WorldCover cleanly
        has_wc = cnt_wc > 0
        if DX < 150.0:
            eff_cnt = np.where(has_wc, cnt_wc.astype(np.float64), cnt.astype(np.float64))
            for col in range(10):
                acc[col] = np.where(has_wc, acc_wc[col], acc[col])
            igbp_votes = np.where(has_wc[:, None], igbp_wc, igbp_votes)
        else:
            wc_scale = 0.25  # 100m^2 / 50m^2 area weight ratio
            eff_cnt = cnt.astype(np.float64) + np.where(has_wc, cnt_wc * wc_scale, 0.0)
            for col in range(10):
                acc[col] = acc[col] + np.where(has_wc, acc_wc[col] * wc_scale, 0.0)
            igbp_votes = igbp_votes + (igbp_wc // 4)
        cnt_eff = eff_cnt
    else:
        cnt_eff = cnt.astype(np.float64)

    # Normalize fractional averages; any remaining uncovered cells (far open ocean) -> Water (IGBP 17)
    has_any = cnt_eff > 1.0e-6
    out = {}
    z0_lu = np.full(TOTAL_2D, 0.0002, dtype=np.float32)
    z0_lu[has_any] = np.exp(acc[0, has_any] / cnt_eff[has_any]).astype(np.float32)
    out["z0_lu"] = np.clip(z0_lu, 0.0002, 1.50)

    names = ["albedo_summer", "albedo_winter", "veg_max", "veg_min", "lai_max", "lai_min", "rs_min", "urb_frac", "water_frac"]
    defaults = [0.08, 0.08, 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 1.0]
    for col, (nm, dval) in enumerate(zip(names, defaults), start=1):
        arr = np.full(TOTAL_2D, dval, dtype=np.float32)
        arr[has_any] = (acc[col, has_any] / cnt_eff[has_any]).astype(np.float32)
        out[nm] = arr

    lu_index = np.full(TOTAL_2D, 17, dtype=np.int32)
    lu_index[has_any] = np.argmax(igbp_votes[has_any], axis=1).astype(np.int32)
    lu_index[lu_index == 0] = 17
    out["lu_index"] = lu_index
    out["fr_land_lu"] = np.clip(1.0 - out["water_frac"], 0.0, 1.0).astype(np.float32)

    print(
        f"[LandUse] Complete in {time.perf_counter()-t0:.1f}s | "
        f"urb_frac max={out['urb_frac'].max():.2f}, mean(land)={out['urb_frac'][out['fr_land_lu']>=0.5].mean():.3f} | "
        f"rs_min=[{out['rs_min'].min():.0f}, {out['rs_min'].max():.0f}] | "
        f"land_frac={float((out['fr_land_lu']>=0.5).mean()):.4f}"
    )
    return out


def process_soilgrids_250m(lat_grid: np.ndarray, lon_grid: np.ndarray, fr_land: np.ndarray, lu_index: np.ndarray, proj: LambertProjector, workers: int = 24):
    """
    Downloads ISRIC SoilGrids v2.0 250m tiles overlapping CZ-NM (sand, clay, soc at
    0-5cm and 15-30cm), area-averages onto 2.0 km Lambert cells, fills urban/coastal
    NoData via nearest valid soil EDT, and computes Cosby (1984) + CLM5 hydraulics.
    """
    t0 = time.perf_counter()
    tr_to_igh = Transformer.from_crs("EPSG:4326", "+proj=igh +datum=WGS84 +no_defs", always_xy=True)
    tr_to_4326 = Transformer.from_crs("+proj=igh +datum=WGS84 +no_defs", "EPSG:4326", always_xy=True)

    xs_dom, ys_dom = tr_to_igh.transform(lon_grid, lat_grid)
    x_min, x_max = float(xs_dom.min()) - 5000.0, float(xs_dom.max()) + 5000.0
    y_min, y_max = float(ys_dom.min()) - 5000.0, float(ys_dom.max()) + 5000.0

    SOILGRIDS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    layers = [
        ("sand", "0-5cm"), ("sand", "15-30cm"),
        ("clay", "0-5cm"), ("clay", "15-30cm"),
        ("soc",  "0-5cm"), ("soc",  "15-30cm"),
    ]
    results = {}

    for var, depth in layers:
        t_l = time.perf_counter()
        vrt_name = f"{var}_{depth}_mean.vrt"
        vrt_path = SOILGRIDS_CACHE_DIR / vrt_name
        download_file(f"{SOILGRIDS_BASE}/{var}/{vrt_name}", vrt_path, min_size=100_000, timeout=60)

        root = ET.fromstring(vrt_path.read_bytes())
        gt = [float(x) for x in root.find("GeoTransform").text.split(",")]
        gx0, gdx, _, gy0, _, gdy = gt
        px_min = int(np.floor((x_min - gx0) / gdx)) - 4
        px_max = int(np.ceil((x_max - gx0) / gdx)) + 4
        py_min = int(np.floor((y_max - gy0) / gdy)) - 4
        py_max = int(np.ceil((y_min - gy0) / gdy)) + 4

        band = root.find("VRTRasterBand")
        tile_relpaths = []
        for cs in band.findall("ComplexSource"):
            dst = cs.find("DstRect")
            rx = int(float(dst.attrib["xOff"]))
            ry = int(float(dst.attrib["yOff"]))
            rw = int(float(dst.attrib["xSize"]))
            rh = int(float(dst.attrib["ySize"]))
            if rx + rw >= px_min and rx <= px_max and ry + rh >= py_min and ry <= py_max:
                tile_relpaths.append(cs.find("SourceFilename").text.lstrip("./"))

        # Parallel download of overlapping tiles
        local_tiles = []
        n_dl = n_c = 0
        def _dl_sg(rel):
            url = f"{SOILGRIDS_BASE}/{var}/{rel}"
            dst_p = SOILGRIDS_CACHE_DIR / var / rel
            st = download_file(url, dst_p, min_size=1000, timeout=45)
            return st, dst_p

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_dl_sg, rel) for rel in tile_relpaths]
            for fut in as_completed(futs):
                st, dst_p = fut.result()
                if st == "downloaded":
                    n_dl += 1
                    local_tiles.append(dst_p)
                elif st == "cached":
                    n_c += 1
                    local_tiles.append(dst_p)

        # Area-average SoilGrids 250m pixels onto Lambert cells (subsampled on coarse 12 km grid)
        sg_stride = 4 if DX >= 8000.0 else 1
        sum_v = np.zeros(TOTAL_2D, dtype=np.float64)
        cnt_v = np.zeros(TOTAL_2D, dtype=np.int64)
        for tp in local_tiles:
            with rasterio.open(tp) as src:
                arr = src.read(1)[::sg_stride, ::sg_stride]
                nodata = src.nodata
                H, W = arr.shape
                tr = src.transform
                valid = (arr > 0) & (arr < 32000)
                if nodata is not None:
                    valid &= (arr != nodata)
                if not np.any(valid):
                    continue
                xs_1d = tr.c + (np.arange(W, dtype=np.float64) * sg_stride + 0.5) * tr.a
                ys_1d = tr.f + (np.arange(H, dtype=np.float64) * sg_stride + 0.5) * tr.e
                x2, y2 = np.meshgrid(xs_1d, ys_1d)
                lo, la = tr_to_4326.transform(x2[valid], y2[valid])
                ti, tj = proj.latlon_to_grid_ij(la, lo)
                inb = (ti >= 0) & (ti < NX_STRIDE) & (tj >= 0) & (tj < NY_STRIDE)
                if not np.any(inb):
                    continue
                fi = tj[inb].astype(np.int64) * NX_STRIDE + ti[inb].astype(np.int64)
                vals = arr[valid][inb].astype(np.float64)
                sum_v += np.bincount(fi, weights=vals, minlength=TOTAL_2D)
                cnt_v += np.bincount(fi, minlength=TOTAL_2D)

        mean_2d = np.full(TOTAL_2D, np.nan, dtype=np.float32)
        ok = cnt_v > 0
        mean_2d[ok] = (sum_v[ok] / cnt_v[ok]).astype(np.float32)

        # Fill urban/rock/coastal land cells with nearest valid SoilGrids soil cell (or loam default on pure-ocean boxes)
        m2 = mean_2d.reshape((NY_STRIDE, NX_STRIDE))
        valid_2d = np.isfinite(m2)
        if np.any(valid_2d):
            idx_nn = distance_transform_edt(~valid_2d, return_distances=False, return_indices=True)
            filled = m2[idx_nn[0], idx_nn[1]].ravel()
        else:
            default_val = {"sand": 400.0, "clay": 220.0, "soc": 150.0}.get(var, 250.0)
            filled = np.full(TOTAL_2D, default_val, dtype=np.float32)
        results[(var, depth)] = filled
        land_m = fr_land >= 0.5
        lm_str = f"{float(filled[land_m].mean()):.1f}" if np.any(land_m) else "ocean"
        print(
            f"[SoilGrids] {var:4s} {depth:7s}: tiles={len(local_tiles)} (dl={n_dl}, cached={n_c}) | "
            f"land mean={lm_str} ({time.perf_counter()-t_l:.1f}s)"
        )

    # Blend topsoil (0-5cm, 30%) + root zone (15-30cm, 70%)
    # Units: sand/clay are g/kg (divide by 1000 -> fraction), soc is dg/kg (divide by 10 -> g/kg)
    sand_f = (0.30 * results[("sand", "0-5cm")] + 0.70 * results[("sand", "15-30cm")]) / 1000.0
    clay_f = (0.30 * results[("clay", "0-5cm")] + 0.70 * results[("clay", "15-30cm")]) / 1000.0
    soc_gkg = (0.30 * results[("soc", "0-5cm")] + 0.70 * results[("soc", "15-30cm")]) / 10.0

    # Ensure sand + clay <= 0.98
    tot_sc = sand_f + clay_f
    over = tot_sc > 0.98
    if np.any(over):
        sand_f[over] *= 0.98 / tot_sc[over]
        clay_f[over] *= 0.98 / tot_sc[over]

    th_sat, th_fc, th_wilt, psi_sat, k_sat, b_exp, usda = compute_soil_hydraulics(sand_f, clay_f, soc_gkg)
    print(
        f"[SoilGrids] Complete in {time.perf_counter()-t0:.1f}s | "
        f"sand=[{sand_f.min():.2f},{sand_f.max():.2f}] clay=[{clay_f.min():.2f},{clay_f.max():.2f}] "
        f"th_sat=[{th_sat.min():.3f},{th_sat.max():.3f}] th_fc=[{th_fc.min():.3f},{th_fc.max():.3f}] "
        f"th_wilt=[{th_wilt.min():.3f},{th_wilt.max():.3f}]"
    )
    return {
        "soil_sand": sand_f.astype(np.float32),
        "soil_clay": clay_f.astype(np.float32),
        "soil_soc": soc_gkg.astype(np.float32),
        "soil_thsat": th_sat,
        "soil_thfc": th_fc,
        "soil_thwilt": th_wilt,
        "soil_psisat": psi_sat,
        "soil_ksat": k_sat,
        "soil_bexp": b_exp,
        "soil_type": usda.astype(np.int32),
    }


def _ensure_wps_archive(filename: str) -> Path:
    """Locate or auto-download an official NCAR WPS static MODIS archive (zero login)."""
    WPS_MODIS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = WPS_MODIS_CACHE_DIR / filename
    if cached.exists() and cached.stat().st_size > 10_000:
        return cached
    # Reuse archive already downloaded by Global/tools if present
    global_copy = Path(__file__).resolve().parents[2] / "Global" / "output" / filename
    if global_copy.exists() and global_copy.stat().st_size > 10_000:
        return global_copy
    print(f"[MODIS-WPS] Downloading {filename} from NCAR WPS...")
    download_file(f"{WPS_BASE_URL}/{filename}", cached, min_size=10_000, timeout=180)
    return cached


def _read_wps_geogrid_patch(tar_path: Path, lat_deg: np.ndarray, lon_deg: np.ndarray):
    """
    Reads the NCAR WPS geogrid `index` metadata inside `tar_path`, unpacks ONLY tiles
    overlapping the domain bounding box, and returns bilinearly sampled values on
    `(lat_deg, lon_deg)` with shape `(NZ_cat, N)` or `(N,)` plus valid weight `den`.
    """
    with tarfile.open(tar_path, "r:bz2") as tar:
        members = tar.getmembers()
        idx_member = next((m for m in members if m.isfile() and m.name.endswith("/index") or m.name == "index"), None)
        if idx_member is None:
            raise RuntimeError(f"Missing geogrid index inside {tar_path}")
        meta = {}
        for line in tar.extractfile(idx_member).read().decode("ascii", errors="ignore").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip().lower()] = v.strip().strip('"').strip("'")

        dx = float(meta["dx"])
        dy = float(meta["dy"])
        known_x = float(meta.get("known_x", "1.0"))
        known_y = float(meta.get("known_y", "1.0"))
        known_lat = float(meta["known_lat"])
        known_lon = float(meta["known_lon"])
        tile_x = int(meta["tile_x"])
        tile_y = int(meta["tile_y"])
        if "tile_z" in meta:
            tile_z = int(meta["tile_z"])
        elif "tile_z_end" in meta:
            tile_z = int(meta["tile_z_end"]) - int(meta.get("tile_z_start", "1")) + 1
        elif "category_max" in meta and "category_min" in meta:
            tile_z = int(meta["category_max"]) - int(meta["category_min"]) + 1
        else:
            tile_z = 1
        bdr = int(meta.get("tile_bdr", "0"))
        wordsize = int(meta.get("wordsize", "2"))
        signed = meta.get("signed", "no").lower() in ("yes", "true", "1")
        endian = ">" if meta.get("endian", "big").lower().startswith("b") else "<"
        scale = float(meta.get("scale_factor", "1.0"))
        if meta.get("units", "").lower().startswith("percent"):
            scale *= 0.01
        missing_val = float(meta.get("missing_value", "-999999"))
        row_order = meta.get("row_order", "bottom_top").lower()

        if wordsize == 1:
            dt = np.dtype("i1" if signed else "u1")
        elif wordsize == 2:
            dt = np.dtype(f"{endian}{'i2' if signed else 'u2'}")
        elif wordsize == 4:
            dt = np.dtype(f"{endian}{'i4' if signed else 'u4'}")
        else:
            raise ValueError(f"Unsupported WPS wordsize={wordsize}")

        # Determine global grid size & auto-infer tile_z from first tile buffer if needed
        nlon = int(round(360.0 / abs(dx)))
        nlat = int(round(180.0 / abs(dy)))
        tile_plane_bytes = dt.itemsize * (tile_y + 2 * bdr) * (tile_x + 2 * bdr)
        for m in members:
            if not m.isfile():
                continue
            base = m.name.split("/")[-1]
            if base != "index" and "." in base and "-" in base and m.size >= tile_plane_bytes:
                if m.size % tile_plane_bytes == 0:
                    tile_z = m.size // tile_plane_bytes
                break

        # Map domain lat/lon -> continuous 0-based geogrid indices (gx, gy)
        # In WPS geogrid: lat(gy) = known_lat + (gy + 1 - known_y) * dy_signed
        #                 lon(gx) = known_lon + (gx + 1 - known_x) * dx
        dy_signed = -abs(dy) if row_order == "top_bottom" else abs(dy)
        # Verify row_order against known_lat sign: if known_lat > 0 and known_y == 1 -> top_bottom
        if known_lat > 45.0 and known_y <= 2.0:
            dy_signed = -abs(dy)
        elif known_lat < -45.0 and known_y <= 2.0:
            dy_signed = abs(dy)

        fy_all = (lat_deg - known_lat) / dy_signed + (known_y - 1.0)
        fx_all = (((lon_deg - known_lon) % 360.0) / abs(dx)) + (known_x - 1.0)
        fx_all = fx_all % float(nlon)
        fy_all = np.clip(fy_all, 0.0, float(nlat - 1) - 1e-4)

        r0 = int(np.clip(np.floor(float(np.min(fy_all))) - 2, 0, nlat - 1))
        r1 = int(np.clip(np.ceil(float(np.max(fy_all))) + 3, r0 + 1, nlat))
        # Handle normal non-dateline regional domain cleanly (or full globe if wrapping)
        lon_span = float(np.max(lon_deg) - np.min(lon_deg))
        if lon_span > 180.0:
            c0, c1 = 0, nlon
        else:
            c0 = int(np.clip(np.floor(float(np.min(fx_all))) - 2, 0, nlon - 1))
            c1 = int(np.clip(np.ceil(float(np.max(fx_all))) + 3, c0 + 1, nlon))

        sub = np.full((tile_z, r1 - r0, c1 - c0), np.nan, dtype=np.float32)
        for m in members:
            if not m.isfile():
                continue
            base = m.name.split("/")[-1]
            if base == "index" or "." not in base or "-" not in base:
                continue
            px, py = base.split(".")
            tx0, tx1 = int(px.split("-")[0]) - 1, int(px.split("-")[1])
            ty0, ty1 = int(py.split("-")[0]) - 1, int(py.split("-")[1])
            if tx1 <= c0 or tx0 >= c1 or ty1 <= r0 or ty0 >= r1:
                continue
            buf = tar.extractfile(m).read()
            raw = np.frombuffer(buf, dtype=dt).reshape(tile_z, tile_y + 2 * bdr, tile_x + 2 * bdr)
            inner = raw[:, bdr : bdr + tile_y, bdr : bdr + tile_x] if bdr > 0 else raw
            oy0, oy1 = max(ty0, r0), min(ty1, r1)
            ox0, ox1 = max(tx0, c0), min(tx1, c1)
            sl = inner[:, oy0 - ty0 : oy1 - ty0, ox0 - tx0 : ox1 - tx0].astype(np.float32)
            bad = np.isclose(sl, missing_val, atol=0.5)
            sl = np.where(bad, np.nan, sl * scale)
            sub[:, oy0 - r0 : oy1 - r0, ox0 - c0 : ox1 - c0] = sl

    # Coastal-normalized bilinear sampling on patch
    fy = np.clip(fy_all - r0, 0.0, float(sub.shape[1] - 1) - 1e-4)
    fx = np.clip(fx_all - c0, 0.0, float(sub.shape[2] - 1) - 1e-4)
    i0 = np.floor(fy).astype(np.int32)
    j0 = np.floor(fx).astype(np.int32)
    i1 = np.minimum(i0 + 1, sub.shape[1] - 1)
    j1 = np.minimum(j0 + 1, sub.shape[2] - 1)
    wy = (fy - i0).astype(np.float32)
    wx = (fx - j0).astype(np.float32)
    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    out_val = np.empty((tile_z, lat_deg.size), dtype=np.float32)
    out_den = np.empty((tile_z, lat_deg.size), dtype=np.float32)
    for k in range(tile_z):
        sl = sub[k]
        ok = np.isfinite(sl)
        sc = np.where(ok, sl, 0.0)
        mc = ok.astype(np.float32)
        num = w00 * sc[i0, j0] + w10 * sc[i0, j1] + w01 * sc[i1, j0] + w11 * sc[i1, j1]
        den = w00 * mc[i0, j0] + w10 * mc[i0, j1] + w01 * mc[i1, j0] + w11 * mc[i1, j1]
        out_val[k] = np.where(den > 0.05, num / np.maximum(den, 1e-4), np.nan)
        out_den[k] = den
    if tile_z == 1:
        return out_val[0], out_den[0]
    return out_val, out_den


def process_modis_wps_climatology(lat_grid: np.ndarray, lon_grid: np.ndarray, zs: np.ndarray, fr_land: np.ndarray, lu: dict):
    """
    Fuses official NCAR WPS 12-month MODIS Albedo, 12-month MODIS GreenFrac, 12-month MODIS LAI,
    MODIS Maximum Snow Albedo (SNOALB), and Annual Deep-Soil Temperature (SOILTEMP) with
    high-resolution CORINE 100m / ESA WorldCover 10m spatial structure.
    """
    t0 = time.perf_counter()
    is_land = fr_land >= 0.5
    centers_doy = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5], dtype=np.float32)
    # High-res structural seasonal curves (used both as fallback & 40% high-res sharpness anchor)
    # Sign-aware hemisphere phase (NH peak ~Jul 25, SH peak ~Jan 25)
    hem_sign = np.where(lat_grid >= 0.0, 1.0, -1.0).astype(np.float32)
    elev_lag = np.clip((zs - 800.0) / 2200.0, 0.0, 1.0).astype(np.float32)

    alb_hi = np.empty((12, TOTAL_2D), dtype=np.float32)
    veg_hi = np.empty((12, TOTAL_2D), dtype=np.float32)
    lai_hi = np.empty((12, TOTAL_2D), dtype=np.float32)
    for mo in range(12):
        s_raw = 0.5 * (1.0 - hem_sign * np.cos(2.0 * np.pi * (centers_doy[mo] - 25.0) / 365.0))
        s_eff = np.clip(s_raw * (1.0 - 0.18 * elev_lag), 0.0, 1.0).astype(np.float32)
        alb_hi[mo] = lu["albedo_winter"] + s_eff * (lu["albedo_summer"] - lu["albedo_winter"])
        veg_hi[mo] = lu["veg_min"] + s_eff * (lu["veg_max"] - lu["veg_min"])
        lai_hi[mo] = lu["lai_min"] + s_eff * (lu["lai_max"] - lu["lai_min"])

    f_woody = np.clip((lu["z0_lu"] - 0.20) / 0.60, 0.0, 1.0).astype(np.float32)
    sn_hi = np.clip((1.0 - lu["urb_frac"]) * (0.78 - 0.36 * f_woody) + lu["urb_frac"] * 0.48, 0.32, 0.82).astype(np.float32)
    td_ana = np.clip(250.0 + 48.0 * np.cos(np.radians(lat_grid)) - 0.0065 * np.maximum(zs, 0.0), 220.0, 315.0).astype(np.float32)

    # 1. 12-Month MODIS Snow-Free Albedo (albedo_modis.tar.bz2)
    alb_m, _ = _read_wps_geogrid_patch(_ensure_wps_archive("albedo_modis.tar.bz2"), lat_grid, lon_grid)
    alb_m = np.where((alb_m > 0.03) & (alb_m <= 0.85), alb_m, np.nan)
    with np.errstate(all="ignore"):
        alb_ann = np.nanmean(alb_m, axis=0)
    alb_monthly = np.empty((12, TOTAL_2D), dtype=np.float32)
    for mo in range(12):
        m_val = np.where(np.isfinite(alb_m[mo]), alb_m[mo], np.where(np.isfinite(alb_ann), alb_ann, alb_hi[mo]))
        fused = np.clip(0.60 * m_val + 0.40 * alb_hi[mo], 0.07, 0.50)
        alb_monthly[mo] = np.where(is_land, fused, 0.08).astype(np.float32)

    # 2. 12-Month MODIS Green Vegetation Fraction (greenfrac_fpar_modis_5m.tar.bz2)
    veg_m, _ = _read_wps_geogrid_patch(_ensure_wps_archive("greenfrac_fpar_modis_5m.tar.bz2"), lat_grid, lon_grid)
    # Guard percent vs fraction units cleanly
    if np.nanmax(veg_m) > 1.5:
        veg_m = veg_m * 0.01
    veg_m = np.where((veg_m >= 0.0) & (veg_m <= 1.0), veg_m, np.nan)
    veg_monthly = np.empty((12, TOTAL_2D), dtype=np.float32)
    for mo in range(12):
        m_val = np.where(np.isfinite(veg_m[mo]), veg_m[mo], veg_hi[mo])
        fused = np.clip(0.60 * m_val + 0.40 * veg_hi[mo], 0.0, 1.0)
        veg_monthly[mo] = np.where(is_land, fused, 0.0).astype(np.float32)

    # 3. 12-Month MODIS Leaf Area Index (lai_modis_10m.tar.bz2)
    lai_m, _ = _read_wps_geogrid_patch(_ensure_wps_archive("lai_modis_10m.tar.bz2"), lat_grid, lon_grid)
    lai_m = np.where((lai_m >= 0.0) & (lai_m <= 10.0), lai_m, np.nan)
    lai_monthly = np.empty((12, TOTAL_2D), dtype=np.float32)
    for mo in range(12):
        m_val = np.where(np.isfinite(lai_m[mo]), lai_m[mo], lai_hi[mo])
        fused = np.clip(0.60 * m_val + 0.40 * lai_hi[mo], 0.05, 6.5)
        lai_monthly[mo] = np.where(is_land, fused, 0.0).astype(np.float32)

    # 4. MODIS Maximum Snow Albedo (SNOALB, maxsnowalb_modis.tar.bz2)
    sn_m, _ = _read_wps_geogrid_patch(_ensure_wps_archive("maxsnowalb_modis.tar.bz2"), lat_grid, lon_grid)
    sn_m = np.where((sn_m > 0.15) & (sn_m <= 0.90), sn_m, np.nan)
    snoalb = np.where(
        is_land,
        np.clip(np.where(np.isfinite(sn_m), 0.60 * sn_m + 0.40 * sn_hi, sn_hi), 0.28, 0.84),
        0.84,
    ).astype(np.float32)

    # 5. Annual Mean Deep-Soil Temperature (SOILTEMP, soiltemp_1deg.tar.bz2)
    # NCAR WPS soiltemp_1deg is reduced to sea level -> apply exact WRF real.exe -0.0065*zs lapse rate!
    td_m, _ = _read_wps_geogrid_patch(_ensure_wps_archive("soiltemp_1deg.tar.bz2"), lat_grid, lon_grid)
    td_sl = np.where((td_m > 200.0) & (td_m < 330.0), td_m, np.nan)
    soiltemp = np.where(
        np.isfinite(td_sl),
        np.clip(td_sl - 0.0065 * np.maximum(zs, 0.0), 220.0, 315.0),
        td_ana,
    ).astype(np.float32)

    if np.any(is_land):
        print(
            f"[MODIS-WPS] 12-mo Albedo/GreenFrac/LAI + SNOALB + SOILTEMP built in {time.perf_counter()-t0:.1f}s | "
            f"Alb(Jan/Jul)={alb_monthly[0,is_land].mean():.3f}/{alb_monthly[6,is_land].mean():.3f} | "
            f"Veg(Jan/Jul)={veg_monthly[0,is_land].mean():.2f}/{veg_monthly[6,is_land].mean():.2f} | "
            f"LAI(Jan/Jul)={lai_monthly[0,is_land].mean():.2f}/{lai_monthly[6,is_land].mean():.2f} | "
            f"SNOALB={snoalb[is_land].mean():.3f} | SOILTEMP={soiltemp[is_land].mean():.1f} K"
        )
    return {
        "albedo_monthly": alb_monthly,
        "veg_monthly": veg_monthly,
        "lai_monthly": lai_monthly,
        "snoalb": snoalb,
        "soiltemp": soiltemp,
    }


def main():
    p = argparse.ArgumentParser(description="Build CORINE 100m + ESA WorldCover 10m + SoilGrids 250m static geodata.")
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()

    t_all = time.perf_counter()
    regional_root = Path(__file__).resolve().parent.parent
    static_dir = regional_root / "data" / "static"
    static_path = static_dir / STATIC_FILENAME
    if not static_path.exists():
        raise FileNotFoundError(f"Missing {static_path}; run build_static_copernicus.py first.")

    with np.load(static_path) as base:
        payload = {k: np.array(base[k]) for k in base.files}

    lat_grid = payload["lat"].reshape(TOTAL_2D).astype(np.float64)
    lon_grid = payload["lon"].reshape(TOTAL_2D).astype(np.float64)
    zs = payload["zs"].reshape(TOTAL_2D).astype(np.float32)
    sigma_h = payload.get("sigma_h", np.zeros(TOTAL_2D, dtype=np.float32)).reshape(TOTAL_2D).astype(np.float32)
    fr_cop = payload["fr_land"].reshape(TOTAL_2D).astype(np.float32)

    proj = LambertProjector()

    # 1. CORINE 100m + ESA WorldCover 10m
    lu = process_corine_and_worldcover(lat_grid, lon_grid, proj, workers=args.workers, fr_land_hint=fr_cop)

    # Fuse crisp 100m CORINE/WorldCover water bodies (inland lakes + coastlines) with Copernicus DEM fr_land:
    # Keep outermost 4 rim cells matching existing boundary mask cleanly
    fr_lu = lu["fr_land_lu"]
    jj, ii = np.meshgrid(np.arange(NY_STRIDE), np.arange(NX_STRIDE), indexing="ij")
    dist_edge = np.minimum(np.minimum(ii, NX_STRIDE - 1 - ii), np.minimum(jj, NY_STRIDE - 1 - jj)).astype(np.float32)
    w_rim = np.clip((dist_edge - 2.0) / 4.0, 0.0, 1.0).ravel()
    fr_fused = np.clip(w_rim * fr_lu + (1.0 - w_rim) * fr_cop, 0.0, 1.0).astype(np.float32)

    # Combine CORINE/WorldCover vegetation/urban aerodynamic z0_lu with Copernicus 90m subgrid orography
    z0_oro = np.minimum(0.0020 * sigma_h, 0.65).astype(np.float32)
    z0_combined = np.where(
        fr_fused >= 0.5,
        np.clip(lu["z0_lu"] + z0_oro, 0.01, 1.50),
        0.0002,
    ).astype(np.float32)

    # 2. ISRIC SoilGrids v2.0 250m
    sg = process_soilgrids_250m(lat_grid, lon_grid, fr_fused, lu["lu_index"], proj, workers=args.workers)

    # 3. 12-Month MODIS Albedo, GreenFrac, LAI + SNOALB + SOILTEMP (NCAR WPS + CORINE/WorldCover fusion)
    modis_clim = process_modis_wps_climatology(lat_grid, lon_grid, zs, fr_fused, lu)

    # Update payload
    payload["fr_land"] = fr_fused
    payload["z0"] = z0_combined
    payload["z0_lu"] = lu["z0_lu"]
    payload["lu_index"] = lu["lu_index"]
    payload["urb_frac"] = lu["urb_frac"]
    payload["rs_min"] = lu["rs_min"]
    payload["veg_max"] = lu["veg_max"]
    payload["veg_min"] = lu["veg_min"]
    payload["lai_max"] = lu["lai_max"]
    payload["lai_min"] = lu["lai_min"]
    payload["albedo_summer"] = lu["albedo_summer"]
    payload["albedo_winter"] = lu["albedo_winter"]
    payload.update(sg)
    payload.update(modis_clim)

    # Sanity check: zero NaNs across all keys
    for k, arr in payload.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values in {k}!")

    tmp_out = static_dir / f"{Path(STATIC_FILENAME).stem}_full_tmp.npz"
    np.savez(tmp_out, **payload)
    tmp_out.replace(static_path)
    print(f"\n=== ALL HIGH-RES STATIC GEODATA SAVED -> {static_path} ===")
    print(f"Size: {static_path.stat().st_size / (1024**2):.1f} MB | Keys ({len(payload)}): {sorted(payload.keys())}")
    print(f"Total elapsed: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
