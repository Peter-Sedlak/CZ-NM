"""
Regional/Historic/lbc_bridge_historic.py - Unified GPU Reanalysis -> CZ-NM Lambert LBC/IC Bridge

Converts standardized ReanalysisFrame lists from ANY historic reanalysis source:
  - CERRA   (5.5 km native Lambert Europe, 1984-present)
  - ERA5    (0.25 deg global lat/lon, 1940-present)
  - 20CRv3  (1.0 deg global lat/lon, 1836-2015)

onto ANY fixed or relocatable CZ-NM Lambert domain (NH or SH, any dx/nx/ny/nz) with:
  1. Exact bilinear horizontal interpolation (lat/lon with wrap OR native Lambert projection)
  2. Pure-water / pure-land EDT coastal SST & skin-temperature separation (zero coastal smearing)
  3. Hypsometric terrain surface-pressure adjustment (source orography -> Copernicus 90m terrain)
  4. 2-pass exact hydrostatic 3D pressure integration & log-p vertical interpolation on GPU
  5. Exact Earth-to-Lambert grid wind rotation (consistent with grid_lambert.cu in NH & SH)
  6. Multi-layer soil depth interpolation + snowpack SWE + optional ERA5 t=0 cloud warm-start
  7. Compact pre-packed rim + top-sponge LBC keyframes for seq_i > 0 (tiny disk footprint)
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cupy as cp
import numpy as np
from pyproj import Proj
from scipy.ndimage import distance_transform_edt

from src.domain_config import (
    CP,
    DX,
    DY,
    GRAV,
    HALO,
    KAPPA,
    NSOIL,
    NX,
    NX_STRIDE,
    NY,
    NY_STRIDE,
    NZ,
    P_REF,
    P_TOP,
    RD,
    SOIL_Z_MID,
    STAND_LON,
    STATIC_FILENAME,
    TOP_SPONGE_LEVELS,
    TOTAL_2D,
    TRUELAT1,
    TRUELAT2,
    NVRTC_DEFINES,
)
from src.lbc_ingestor import build_rim_mapping


_BRIDGE_CUDA = r"""
#include "common.cuh"

extern "C" {

__global__ void kernel_bilinear_gather_3d(
    const float* __restrict__ src_3d,   // [NLEV, NY_S * NX_S]
    int nlev,
    int n2d_s,
    const int*   __restrict__ i00,      // [TOTAL_2D]
    const int*   __restrict__ i10,
    const int*   __restrict__ i01,
    const int*   __restrict__ i11,
    const float* __restrict__ w00,
    const float* __restrict__ w10,
    const float* __restrict__ w01,
    const float* __restrict__ w11,
    float*       __restrict__ dst_3d    // [NLEV, TOTAL_2D]
) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= TOTAL_2D) return;
    int a00 = i00[col], a10 = i10[col], a01 = i01[col], a11 = i11[col];
    float b00 = w00[col], b10 = w10[col], b01 = w01[col], b11 = w11[col];
    for (int k = 0; k < nlev; ++k) {
        const float* sl = src_3d + (size_t)k * n2d_s;
        dst_3d[(size_t)k * TOTAL_2D + col] =
            b00 * sl[a00] + b10 * sl[a10] + b01 * sl[a01] + b11 * sl[a11];
    }
}

__global__ void kernel_vinterp_logp_plev(
    const float* __restrict__ p_src_1d,  // [NLEV] ascending Pa (top-down: 5000 .. 100000)
    const float* __restrict__ v_src_3d,  // [NLEV, TOTAL_2D]
    int nlev,
    const float* __restrict__ p_tgt_3d,  // [NZ, TOTAL_2D]
    float*       __restrict__ v_tgt_3d,  // [NZ, TOTAL_2D]
    int extrap_lapse_t                   // 1 for temperature (6.5 K/km below bottom plev), 0 clamp
) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= TOTAL_2D) return;

    float p_top_s = p_src_1d[0];
    float p_bot_s = p_src_1d[nlev - 1];
    float lp_bot_s = logf(p_bot_s);
    float v_top_s = v_src_3d[col];
    float v_bot_s = v_src_3d[(size_t)(nlev - 1) * TOTAL_2D + col];
    // Estimate local lower-level lapse rate dT/d(ln p) = R*gamma/g * T for underground/high-pressure extrap
    float dtdlnp_bot = 0.0f;
    if (extrap_lapse_t != 0 && nlev >= 2) {
        // Standard 6.5 K/km -> dT/d(ln p) = (Rd * 0.0065 / g) * T_bot ~ 0.19026 * T_bot
        dtdlnp_bot = 0.19026f * fmaxf(v_bot_s, 200.0f);
    }

    for (int kt = 0; kt < NZ; ++kt) {
        int out_idx = kt * TOTAL_2D + col;
        float pt = fmaxf(p_tgt_3d[out_idx], 100.0f);
        if (pt <= p_top_s) {
            v_tgt_3d[out_idx] = v_top_s;
            continue;
        }
        if (pt >= p_bot_s) {
            if (extrap_lapse_t != 0) {
                float dlp = logf(pt) - lp_bot_s;
                v_tgt_3d[out_idx] = fminf(fmaxf(v_bot_s + dtdlnp_bot * dlp, 160.0f), 340.0f);
            } else {
                v_tgt_3d[out_idx] = v_bot_s;
            }
            continue;
        }
        // Binary search in ascending p_src_1d
        int lo = 0, hi = nlev - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (p_src_1d[mid] <= pt) lo = mid;
            else hi = mid;
        }
        float lp0 = logf(p_src_1d[lo]);
        float lp1 = logf(p_src_1d[hi]);
        float w = (logf(pt) - lp0) / fmaxf(lp1 - lp0, 1.0e-6f);
        float v0 = v_src_3d[(size_t)lo * TOTAL_2D + col];
        float v1 = v_src_3d[(size_t)hi * TOTAL_2D + col];
        v_tgt_3d[out_idx] = v0 + w * (v1 - v0);
    }
}

__global__ void kernel_hydrostatic_integrate_p(
    const float* __restrict__ ps_2d,     // [TOTAL_2D]
    const float* __restrict__ t_3d,      // [NZ, TOTAL_2D]
    const float* __restrict__ qv_3d,     // [NZ, TOTAL_2D]
    const float* __restrict__ z3d_w,     // [NZ, TOTAL_2D]
    float*       __restrict__ p_out_3d   // [NZ, TOTAL_2D]
) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= TOTAL_2D) return;

    float p_curr = fmaxf(ps_2d[col], 30000.0f);
    p_out_3d[col] = p_curr;
    float tv_prev = fmaxf(t_3d[col], 160.0f) * (1.0f + 0.608f * fmaxf(qv_3d[col], 0.0f));
    float z_prev = z3d_w[col];

    for (int k = 1; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col;
        float z_k = z3d_w[idx];
        float dz = fmaxf(z_k - z_prev, 1.0f);
        float tv_k = fmaxf(t_3d[idx], 160.0f) * (1.0f + 0.608f * fmaxf(qv_3d[idx], 0.0f));
        float tv_mid = 0.5f * (tv_prev + tv_k);
        p_curr = fmaxf(p_curr * expf(-GRAV * dz / (RD * tv_mid)), 500.0f);
        p_out_3d[idx] = p_curr;
        tv_prev = tv_k;
        z_prev = z_k;
    }
}

} // extern "C"
"""


def _compute_us_std_base_state(z3d_w_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytic US Standard Atmosphere base state matching Regional/src/dycore.py."""
    t0, gam, zt, tt = 288.15, 0.0065, 11000.0, 216.65
    exp_s = GRAV / (RD * gam)
    ptrop = float(P_REF) * (tt / t0) ** exp_s
    z = z3d_w_np.astype(np.float64)
    p_base = np.where(
        z <= zt,
        float(P_REF) * np.power(np.maximum(1.0 - (gam / t0) * z, 0.05), exp_s),
        ptrop * np.exp((-GRAV / (RD * tt)) * (z - zt)),
    ).astype(np.float32)
    t_base = np.where(z <= zt, t0 - gam * z, tt).astype(np.float32)
    th_base = (t_base * np.power(float(P_REF) / np.maximum(p_base, 100.0), KAPPA)).astype(np.float32)
    return p_base, th_base


def _bilinear_weights_latlon(
    lat_1d: np.ndarray,
    lon_1d: np.ndarray,
    lat_c: np.ndarray,
    lon_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bilinear gather indices & weights from ascending regular (lat_1d, lon_1d) -> child grid."""
    ny_s, nx_s = int(lat_1d.size), int(lon_1d.size)
    # Shift child longitudes by +-360 so they land inside [lon_1d[0], lon_1d[-1]]
    lon_mid = 0.5 * (float(lon_1d[0]) + float(lon_1d[-1]))
    lon_adj = lon_mid + (((lon_c.astype(np.float64) - lon_mid + 180.0) % 360.0) - 180.0)

    # Support slightly non-uniform or uniform monotonic coordinates via searchsorted
    lat64 = lat_1d.astype(np.float64)
    lon64 = lon_1d.astype(np.float64)
    if float(lat_c.min()) < lat64[0] - 0.5 or float(lat_c.max()) > lat64[-1] + 0.5:
        raise ValueError(f"Child lat [{lat_c.min():.2f},{lat_c.max():.2f}] outside source [{lat64[0]:.2f},{lat64[-1]:.2f}]")
    if float(lon_adj.min()) < lon64[0] - 0.5 or float(lon_adj.max()) > lon64[-1] + 0.5:
        raise ValueError(f"Child lon [{lon_adj.min():.2f},{lon_adj.max():.2f}] outside source [{lon64[0]:.2f},{lon64[-1]:.2f}]")

    lat_cl = np.clip(lat_c.astype(np.float64), lat64[0], lat64[-1])
    lon_cl = np.clip(lon_adj, lon64[0], lon64[-1])

    iy1 = np.clip(np.searchsorted(lat64, lat_cl, side="right"), 1, ny_s - 1)
    iy0 = iy1 - 1
    ty = ((lat_cl - lat64[iy0]) / np.maximum(lat64[iy1] - lat64[iy0], 1e-9)).astype(np.float32)

    ix1 = np.clip(np.searchsorted(lon64, lon_cl, side="right"), 1, nx_s - 1)
    ix0 = ix1 - 1
    tx = ((lon_cl - lon64[ix0]) / np.maximum(lon64[ix1] - lon64[ix0], 1e-9)).astype(np.float32)

    i00 = (iy0 * nx_s + ix0).astype(np.int32)
    i10 = (iy0 * nx_s + ix1).astype(np.int32)
    i01 = (iy1 * nx_s + ix0).astype(np.int32)
    i11 = (iy1 * nx_s + ix1).astype(np.int32)
    w00 = ((1.0 - tx) * (1.0 - ty)).astype(np.float32)
    w10 = (tx * (1.0 - ty)).astype(np.float32)
    w01 = ((1.0 - tx) * ty).astype(np.float32)
    w11 = (tx * ty).astype(np.float32)
    return i00, i10, i01, i11, w00, w10, w01, w11


def _bilinear_weights_cerra_lcc(
    lat_2d_s: np.ndarray,
    lon_2d_s: np.ndarray,
    lcc_meta: Dict,
    lat_c: np.ndarray,
    lon_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bilinear gather weights from CERRA 5.5 km native Lambert grid -> child grid."""
    ny_s, nx_s = lat_2d_s.shape
    proj = Proj(
        proj="lcc",
        lat_1=float(lcc_meta["lat_1"]),
        lat_2=float(lcc_meta["lat_2"]),
        lat_0=float(lcc_meta["lat_0"]),
        lon_0=float(lcc_meta["lon_0"]),
        a=float(lcc_meta.get("r_earth", 6371229.0)),
        b=float(lcc_meta.get("r_earth", 6371229.0)),
    )
    x_ll, y_ll = proj(float(lon_2d_s[0, 0]), float(lat_2d_s[0, 0]))
    x_ur, y_ur = proj(float(lon_2d_s[-1, -1]), float(lat_2d_s[-1, -1]))
    dx_fit = (x_ur - x_ll) / max(nx_s - 1, 1)
    dy_fit = (y_ur - y_ll) / max(ny_s - 1, 1)

    px, py = proj(lon_c.astype(np.float64), lat_c.astype(np.float64))
    fx = (px - x_ll) / dx_fit
    fy = (py - y_ll) / dy_fit
    if float(fx.min()) < -0.5 or float(fx.max()) > (nx_s - 0.5) or float(fy.min()) < -0.5 or float(fy.max()) > (ny_s - 0.5):
        raise ValueError(
            f"Target domain extends outside CERRA footprint! "
            f"fx=[{fx.min():.1f},{fx.max():.1f}] (0..{nx_s-1}), fy=[{fy.min():.1f},{fy.max():.1f}] (0..{ny_s-1})"
        )
    fx = np.clip(fx, 0.0, nx_s - 1.0001)
    fy = np.clip(fy, 0.0, ny_s - 1.0001)
    ix0 = np.floor(fx).astype(np.int32)
    iy0 = np.floor(fy).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, nx_s - 1)
    iy1 = np.minimum(iy0 + 1, ny_s - 1)
    tx = (fx - ix0).astype(np.float32)
    ty = (fy - iy0).astype(np.float32)

    i00 = (iy0 * nx_s + ix0).astype(np.int32)
    i10 = (iy0 * nx_s + ix1).astype(np.int32)
    i01 = (iy1 * nx_s + ix0).astype(np.int32)
    i11 = (iy1 * nx_s + ix1).astype(np.int32)
    w00 = ((1.0 - tx) * (1.0 - ty)).astype(np.float32)
    w10 = (tx * (1.0 - ty)).astype(np.float32)
    w01 = ((1.0 - tx) * ty).astype(np.float32)
    w11 = (tx * ty).astype(np.float32)
    return i00, i10, i01, i11, w00, w10, w01, w11


def _fill_edt(arr2d: np.ndarray, valid_mask: np.ndarray, fallback_val: float = 285.0) -> np.ndarray:
    if not np.any(valid_mask):
        return np.full(arr2d.shape, fallback_val, dtype=np.float32)
    if np.all(valid_mask):
        return arr2d.astype(np.float32, copy=False)
    idx = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
    return arr2d[idx[0], idx[1]].astype(np.float32)


def _compute_davies_weights(nx: int, ny: int, nbdy: int) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    d = np.minimum(np.minimum(ii, nx - 1 - ii), np.minimum(jj, ny - 1 - jj))
    w = np.where(d == 0, 1.0, np.where(d < nbdy, 0.5 * (1.0 + np.cos(np.pi * d / float(nbdy))), 0.0))
    return np.ascontiguousarray(w, dtype=np.float32)


def build_historic_lbcs(
    frames: List[Dict],
    lbc_out_dir: Path,
    nbdy: int = 12,
) -> List[Path]:
    """
    Interpolate standardized historic ReanalysisFrames onto the active CZ-NM Lambert grid on GPU
    and write `lbc_tNNN.npz` keyframes ready for DycoreEngine / LBCIngestor / LSMEngine.
    """
    t_all = time.perf_counter()
    if not frames:
        raise ValueError("No reanalysis frames supplied to build_historic_lbcs.")

    lbc_out_dir = Path(lbc_out_dir)
    lbc_out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in lbc_out_dir.glob("lbc_t*.npz"):
        try:
            old_f.unlink()
        except OSError:
            pass

    regional_root = Path(__file__).resolve().parent.parent
    src_dir = regional_root / "src"
    static_path = regional_root / "data" / "static" / STATIC_FILENAME
    if not static_path.exists():
        raise FileNotFoundError(f"Missing static geodata file: {static_path}")

    with np.load(static_path) as st:
        lat_c = np.asarray(st["lat"], dtype=np.float32).reshape(TOTAL_2D)
        lon_c = np.asarray(st["lon"], dtype=np.float32).reshape(TOTAL_2D)
        zs_c = np.asarray(st["zs"], dtype=np.float32).reshape(TOTAL_2D)
        z3d_w_c = np.asarray(st["z_3d_w"], dtype=np.float32).reshape((NZ, TOTAL_2D))
        fr_land_c = np.asarray(st["fr_land"], dtype=np.float32).reshape(TOTAL_2D)

    # Exact child Lambert wind-rotation angles matching grid_lambert.cu (both NH & SH!)
    t1_r, t2_r = np.radians(TRUELAT1), np.radians(TRUELAT2)
    if abs(t1_r - t2_r) < 1e-7:
        n_cone = np.sin(t1_r)
    else:
        n_cone = np.log(np.cos(t1_r) / np.cos(t2_r)) / np.log(
            np.tan(0.25 * np.pi + 0.5 * t2_r) / np.tan(0.25 * np.pi + 0.5 * t1_r)
        )
    if abs(n_cone) < 1e-4:
        n_cone = 1e-4 if n_cone >= 0.0 else -1e-4
    dlam_c = np.radians(((lon_c.astype(np.float64) - float(STAND_LON) + 180.0) % 360.0) - 180.0)
    alpha_c = n_cone * dlam_c
    d_cosa = cp.asarray(np.cos(alpha_c), dtype=cp.float32)
    d_sina = cp.asarray(np.sin(alpha_c), dtype=cp.float32)

    p_base_np, th_base_np = _compute_us_std_base_state(z3d_w_c)
    d_pbase = cp.asarray(p_base_np, dtype=cp.float32)
    d_z3d_w = cp.asarray(z3d_w_c, dtype=cp.float32)
    d_zs_c = cp.asarray(zs_c, dtype=cp.float32)

    davies_2d = _compute_davies_weights(NX, NY, nbdy)
    rim_cols, _ = build_rim_mapping(davies_2d)
    d_rim_cols = cp.asarray(rim_cols, dtype=cp.int32)
    top_k0 = NZ - TOP_SPONGE_LEVELS

    # Compile GPU bridge kernels
    from src.gpu_backend import compile_raw_module
    mod = compile_raw_module(_BRIDGE_CUDA, include_dirs=(src_dir,), defines=NVRTC_DEFINES)
    k_gather = mod.get_function("kernel_bilinear_gather_3d")
    k_vinterp = mod.get_function("kernel_vinterp_logp_plev")
    k_hydro = mod.get_function("kernel_hydrostatic_integrate_p")
    thr = (256,)
    blk = ((TOTAL_2D + 255) // 256,)

    # Dynamic source-grid binding (supports homogeneous runs AND hybrid CERRA-IC + ERA5-LBC runs!)
    grid_state: Dict = {"sig": None}

    def _bind_source_grid(fr: Dict) -> None:
        if fr["grid_type"] == "lcc":
            ny_cur, nx_cur = fr["lat_2d"].shape
            sig = ("lcc", ny_cur, nx_cur)
        else:
            ny_cur, nx_cur = int(fr["lat_1d"].size), int(fr["lon_1d"].size)
            sig = ("latlon", ny_cur, nx_cur, float(fr["lat_1d"][0]), float(fr["lon_1d"][0]))
        if grid_state["sig"] == sig:
            return
        if fr["grid_type"] == "lcc":
            i00, i10, i01, i11, w00, w10, w01, w11 = _bilinear_weights_cerra_lcc(
                fr["lat_2d"], fr["lon_2d"], fr["lcc_meta"], lat_c, lon_c
            )
        else:
            i00, i10, i01, i11, w00, w10, w01, w11 = _bilinear_weights_latlon(
                fr["lat_1d"], fr["lon_1d"], lat_c, lon_c
            )
        grid_state.update({
            "sig": sig,
            "ny_s": ny_cur, "nx_s": nx_cur, "n2d_s": ny_cur * nx_cur,
            "i00": i00, "i10": i10, "i01": i01, "i11": i11,
            "w00": w00, "w10": w10, "w01": w01, "w11": w11,
            "d_i00": cp.asarray(i00, dtype=cp.int32),
            "d_i10": cp.asarray(i10, dtype=cp.int32),
            "d_i01": cp.asarray(i01, dtype=cp.int32),
            "d_i11": cp.asarray(i11, dtype=cp.int32),
            "d_w00": cp.asarray(w00, dtype=cp.float32),
            "d_w10": cp.asarray(w10, dtype=cp.float32),
            "d_w01": cp.asarray(w01, dtype=cp.float32),
            "d_w11": cp.asarray(w11, dtype=cp.float32),
        })
        zs_flat = np.ascontiguousarray(fr["zs_src"], dtype=np.float32).ravel()
        zs_on_c = (w00 * zs_flat[i00] + w10 * zs_flat[i10] + w01 * zs_flat[i01] + w11 * zs_flat[i11]).astype(np.float32)
        lsm_s_cur = fr["lsm_src"]
        grid_state["zs_src_on_c"] = zs_on_c
        grid_state["d_dz_oro"] = d_zs_c - cp.asarray(zs_on_c, dtype=cp.float32)
        grid_state["water_pure"] = lsm_s_cur < 0.05
        grid_state["land_pure"] = lsm_s_cur >= 0.50

        # True coastal/open ocean mask (<= 15 m ASL) & physical distance in km so sea SST never
        # extrapolates hundreds of km inland onto elevated lakes/rivers (e.g. Baltic SST -> Czech reservoirs).
        ocean_src = (lsm_s_cur < 0.05) & (np.asarray(fr["zs_src"], dtype=np.float32) <= 15.0)
        grid_state["ocean_src"] = ocean_src
        if np.any(ocean_src):
            if "lat_2d" in fr:
                lat_tmp = np.asarray(fr["lat_2d"], dtype=np.float64)
                dlat_s = float(np.median(np.abs(np.diff(lat_tmp, axis=0)))) if lat_tmp.shape[0] > 1 else 0.05
            else:
                lat_tmp = np.asarray(fr["lat_1d"], dtype=np.float64)
                dlat_s = float(np.median(np.abs(np.diff(lat_tmp)))) if lat_tmp.size > 1 else 0.25
            dx_src_km = max(dlat_s * 111.1, 1.0)
            dist_sea_s = (distance_transform_edt(~ocean_src) * dx_src_km).astype(np.float32)
            dist_sea_flat = dist_sea_s.ravel()
            dist_sea_c = (w00 * dist_sea_flat[i00] + w10 * dist_sea_flat[i10] + w01 * dist_sea_flat[i01] + w11 * dist_sea_flat[i11]).astype(np.float32)
            grid_state["is_coastal_sea"] = (dist_sea_c <= 35.0) & (zs_c <= 15.0)
        else:
            grid_state["is_coastal_sea"] = np.zeros(TOTAL_2D, dtype=bool)

    def _gather_2d_np(arr2d_s: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(arr2d_s, dtype=np.float32).ravel()
        return (
            grid_state["w00"] * flat[grid_state["i00"]]
            + grid_state["w10"] * flat[grid_state["i10"]]
            + grid_state["w01"] * flat[grid_state["i01"]]
            + grid_state["w11"] * flat[grid_state["i11"]]
        ).astype(np.float32)

    def _gather_3d_gpu(arr3d_s: np.ndarray) -> cp.ndarray:
        nlev = arr3d_s.shape[0]
        n2d_cur = grid_state["n2d_s"]
        d_src = cp.asarray(np.ascontiguousarray(arr3d_s, dtype=np.float32).reshape((nlev, n2d_cur)))
        d_dst = cp.empty((nlev, TOTAL_2D), dtype=cp.float32)
        k_gather(
            blk, thr,
            (
                d_src, np.int32(nlev), np.int32(n2d_cur),
                grid_state["d_i00"], grid_state["d_i10"], grid_state["d_i01"], grid_state["d_i11"],
                grid_state["d_w00"], grid_state["d_w10"], grid_state["d_w01"], grid_state["d_w11"],
                d_dst,
            ),
        )
        return d_dst

    fr0 = frames[0]
    _bind_source_grid(fr0)
    start_dt: datetime = fr0["valid_dt"]
    exported_paths: List[Path] = []

    src_tags = sorted({fr["source"].upper() for fr in frames})
    src_desc = "+".join(src_tags)
    print(
        f"[Historic LBC Bridge] Interpolating {len(frames)} {src_desc} frames "
        f"({grid_state['nx_s']}x{grid_state['ny_s']}x{len(fr0['p_levels_pa'])} -> {NX}x{NY}x{NZ}, nbdy={nbdy})...",
        flush=True,
    )

    for seq_i, fr in enumerate(frames):
        t_f = time.perf_counter()
        _bind_source_grid(fr)
        zs_src_on_c = grid_state["zs_src_on_c"]
        d_dz_oro = grid_state["d_dz_oro"]
        water_pure = grid_state["water_pure"]
        land_pure = grid_state["land_pure"]
        valid_sec = float((fr["valid_dt"] - start_dt).total_seconds())
        fh = int(round(valid_sec / 3600.0))

        # 1. Clean land/sea skin temperature (tg) & 2m temperature (t2m)
        skt_s = fr["skt"]
        t2m_s = fr["t2m"]
        sst_s = fr.get("sst")
        ocean_src = grid_state["ocean_src"]
        is_coastal_sea = grid_state["is_coastal_sea"]
        if sst_s is not None and np.any(np.isfinite(sst_s) & ocean_src):
            water_t_src = _fill_edt(sst_s, ocean_src & np.isfinite(sst_s) & (sst_s > 260.0), fallback_val=285.0)
        elif sst_s is not None and np.any(np.isfinite(sst_s)):
            water_t_src = _fill_edt(sst_s, np.isfinite(sst_s) & (sst_s > 260.0), fallback_val=285.0)
        else:
            water_t_src = _fill_edt(skt_s, water_pure & np.isfinite(skt_s) & (skt_s > 260.0), fallback_val=285.0)
        land_t_src = _fill_edt(skt_s, land_pure & np.isfinite(skt_s) & (skt_s > 180.0), fallback_val=280.0)

        t2m_c = (_gather_2d_np(t2m_s) - 0.0065 * (zs_c - zs_src_on_c)).astype(np.float32)
        t2m_c = np.clip(t2m_c, 185.0, 340.0)

        # Physical inland lake/river water equilibrium temperature (local ~18 cm mid-soil blended with T2m)
        # prevents distant Baltic/North/Adriatic SST from cooling inland reservoirs & rivers!
        tg_inland_lake = np.clip(t2m_c, 273.5, 305.0)
        if fr.get("soil_t") is not None and len(fr["soil_t"]) >= 1:
            depths_tmp = np.asarray(fr.get("soil_depths_m", [0.05, 0.20]), dtype=np.float32)
            k_mid = int(np.argmin(np.abs(depths_tmp - 0.18))) if len(depths_tmp) == len(fr["soil_t"]) else min(1, len(fr["soil_t"]) - 1)
            st_mid_s = fr["soil_t"][k_mid]
            st_mid_clean = _fill_edt(st_mid_s, land_pure & np.isfinite(st_mid_s) & (st_mid_s > 180.0), fallback_val=283.0)
            st_mid_c = np.clip(_gather_2d_np(st_mid_clean) - 0.0065 * (zs_c - zs_src_on_c), 200.0, 335.0)
            tg_inland_lake = np.clip(0.75 * st_mid_c + 0.25 * t2m_c, 273.5, 305.0).astype(np.float32)

        tg_water = np.where(is_coastal_sea, _gather_2d_np(water_t_src), tg_inland_lake)
        tg_land = _gather_2d_np(land_t_src) - 0.0065 * (zs_c - zs_src_on_c)
        tg_c = np.where(fr_land_c >= 0.5, tg_land, tg_water).astype(np.float32)
        tg_c = np.clip(tg_c, 190.0, 340.0)

        # 2. Hypsometric terrain surface pressure adjustment (source orography -> Copernicus 90m terrain)
        d_ps_src = cp.asarray(_gather_2d_np(fr["ps"]), dtype=cp.float32)
        d_t2m_c = cp.asarray(t2m_c, dtype=cp.float32)
        # Local mean virtual temperature across elevation offset dz = zs_c - zs_src
        d_tv_mean = cp.clip(d_t2m_c + cp.float32(0.5 * 0.0065) * d_dz_oro, cp.float32(190.0), cp.float32(335.0))
        d_ps_c = cp.clip(d_ps_src * cp.exp(cp.float32(-GRAV / RD) * d_dz_oro / d_tv_mean), cp.float32(30000.0), cp.float32(109000.0))

        # 3. Horizontal bilinear gather of 3D pressure-level fields onto child columns on GPU
        d_plev = cp.asarray(fr["p_levels_pa"], dtype=cp.float32)
        nlev = int(d_plev.size)
        d_T_h = _gather_3d_gpu(fr["T"])
        d_qv_h = cp.clip(_gather_3d_gpu(fr["qv"]), cp.float32(1.0e-7), cp.float32(0.05))
        d_uE_h = _gather_3d_gpu(fr["u"])
        d_vE_h = _gather_3d_gpu(fr["v"])

        # 4. Two-pass exact hydrostatic 3D pressure integration + log-p vertical interpolation
        d_p_tgt = cp.maximum(d_pbase * (d_ps_c / cp.maximum(d_pbase[0], cp.float32(10000.0)))[None, :], cp.float32(1000.0))
        d_T_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
        d_qv_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
        for _pass in range(2):
            k_vinterp(blk, thr, (d_plev, d_T_h, np.int32(nlev), d_p_tgt, d_T_3d, np.int32(1)))
            k_vinterp(blk, thr, (d_plev, d_qv_h, np.int32(nlev), d_p_tgt, d_qv_3d, np.int32(0)))
            k_hydro(blk, thr, (d_ps_c, d_T_3d, d_qv_3d, d_z3d_w, d_p_tgt))

        # Final pass: interpolate T, qv, u_E, v_E onto exact hydrostatic p_tgt
        k_vinterp(blk, thr, (d_plev, d_T_h, np.int32(nlev), d_p_tgt, d_T_3d, np.int32(1)))
        k_vinterp(blk, thr, (d_plev, d_qv_h, np.int32(nlev), d_p_tgt, d_qv_3d, np.int32(0)))
        d_uE_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
        d_vE_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
        k_vinterp(blk, thr, (d_plev, d_uE_h, np.int32(nlev), d_p_tgt, d_uE_3d, np.int32(0)))
        k_vinterp(blk, thr, (d_plev, d_vE_h, np.int32(nlev), d_p_tgt, d_vE_3d, np.int32(0)))

        # 5. Rotate Earth-relative (u_E, v_E) -> CZ-NM Lambert grid-relative (u_M, v_M)
        #    Exact match to grid_lbc.cu: u_M = u_E*cos - v_E*sin, v_M = u_E*sin + v_E*cos
        d_u_3d = d_uE_3d * d_cosa[None, :] - d_vE_3d * d_sina[None, :]
        d_v_3d = d_uE_3d * d_sina[None, :] + d_vE_3d * d_cosa[None, :]

        # 6. Potential temperature & pressure perturbation
        d_th_3d = cp.clip(d_T_3d * cp.power(cp.float32(P_REF) / cp.maximum(d_p_tgt, cp.float32(100.0)), cp.float32(KAPPA)), cp.float32(170.0), cp.float32(800.0))
        d_pp_3d = (d_p_tgt - d_pbase).astype(cp.float32)
        d_qv_3d = cp.clip(d_qv_3d, cp.float32(1.0e-7), cp.float32(0.05))
        cp.cuda.Stream.null.synchronize()

        out_path = lbc_out_dir / f"lbc_t{fh:03d}.npz"
        if seq_i == 0:
            payload = {
                "fhour": np.int32(fh),
                "valid_sec": np.float64(valid_sec),
                "u": cp.asnumpy(d_u_3d).ravel(),
                "v": cp.asnumpy(d_v_3d).ravel(),
                "theta": cp.asnumpy(d_th_3d).ravel(),
                "p_prime": cp.asnumpy(d_pp_3d).ravel(),
                "qv": cp.asnumpy(d_qv_3d).ravel(),
                "p_base": p_base_np.ravel(),
                "theta_base": th_base_np.ravel(),
                "davies_weights": davies_2d,
                "ps": cp.asnumpy(d_ps_c).ravel(),
                "tg": tg_c.ravel(),
                "t2m": t2m_c.ravel(),
            }
            # Optional t=0 snowpack SWE [kg/m^2]
            if fr.get("snow_we") is not None:
                swe_s = _fill_edt(fr["snow_we"], land_pure & np.isfinite(fr["snow_we"]), fallback_val=0.0)
                swe_c = np.where(fr_land_c >= 0.5, np.clip(_gather_2d_np(swe_s), 0.0, 5000.0), 0.0).astype(np.float32)
                payload["snow_we"] = swe_c.ravel()

            # Optional t=0 multi-layer soil interpolation onto CZ-NM 6 layers (SOIL_Z_MID)
            if fr.get("soil_t") is not None and fr.get("soil_depths_m") is not None and len(fr["soil_depths_m"]) >= 2:
                depths_s = np.asarray(fr["soil_depths_m"], dtype=np.float32)
                ns_in = len(depths_s)
                st_c_in = np.empty((ns_in, TOTAL_2D), dtype=np.float32)
                for ks in range(ns_in):
                    st_clean = _fill_edt(fr["soil_t"][ks], land_pure & np.isfinite(fr["soil_t"][ks]) & (fr["soil_t"][ks] > 180.0), fallback_val=280.0)
                    st_c_in[ks] = np.clip(_gather_2d_np(st_clean) - 0.0065 * (zs_c - zs_src_on_c), 200.0, 335.0)
                soil_t_6 = np.empty((NSOIL, TOTAL_2D), dtype=np.float32)
                for k6, z6 in enumerate(SOIL_Z_MID):
                    if z6 <= depths_s[0]:
                        soil_t_6[k6] = st_c_in[0]
                    elif z6 >= depths_s[-1]:
                        soil_t_6[k6] = st_c_in[-1]
                    else:
                        hi = int(np.searchsorted(depths_s, z6))
                        lo = hi - 1
                        w = (z6 - depths_s[lo]) / max(depths_s[hi] - depths_s[lo], 1e-5)
                        soil_t_6[k6] = (1.0 - w) * st_c_in[lo] + w * st_c_in[hi]
                payload["soil_t"] = soil_t_6.ravel()

            if fr.get("soil_m") is not None and fr.get("soil_depths_m") is not None and len(fr["soil_depths_m"]) >= 2:
                depths_s = np.asarray(fr["soil_depths_m"], dtype=np.float32)
                ns_in = len(depths_s)
                sm_c_in = np.empty((ns_in, TOTAL_2D), dtype=np.float32)
                for ks in range(ns_in):
                    sm_clean = _fill_edt(fr["soil_m"][ks], land_pure & np.isfinite(fr["soil_m"][ks]) & (fr["soil_m"][ks] > 0.01), fallback_val=0.28)
                    sm_c_in[ks] = np.clip(_gather_2d_np(sm_clean), 0.03, 0.65)
                soil_m_6 = np.empty((NSOIL, TOTAL_2D), dtype=np.float32)
                for k6, z6 in enumerate(SOIL_Z_MID):
                    if z6 <= depths_s[0]:
                        soil_m_6[k6] = sm_c_in[0]
                    elif z6 >= depths_s[-1]:
                        soil_m_6[k6] = sm_c_in[-1]
                    else:
                        hi = int(np.searchsorted(depths_s, z6))
                        lo = hi - 1
                        w = (z6 - depths_s[lo]) / max(depths_s[hi] - depths_s[lo], 1e-5)
                        soil_m_6[k6] = (1.0 - w) * sm_c_in[lo] + w * sm_c_in[hi]
                payload["soil_m"] = soil_m_6.ravel()

                # Texture-consistent Soil Moisture Index (SMI) from source LSM native hydraulics:
                # Prevents GFS/20CRv3/CERRA volumetric soil_m (wp~0.095-0.15) from falling below
                # SoilGrids 250m wilting point (wp~0.19-0.21) and artificially wilting summer vegetation!
                src_tag = str(fr.get("source", "")).strip().lower()
                _src_hyd = {
                    "gfs":     (0.095, 0.305, 0.450),  # GFS Noah-MP STATSGO Europe loam
                    "gfs_anl": (0.095, 0.305, 0.450),  # GFS f000 analysis (Noah-MP)
                    "fnl":     (0.095, 0.305, 0.450),  # NCEP GDAS/FNL Final Analysis (Noah/Noah-MP)
                    "20crv3":  (0.100, 0.310, 0.450),  # NOAA 20CRv3 Noah
                    "cerra":   (0.170, 0.335, 0.460),  # CERRA SURFEX/ISBA Europe loam (matches SoilGrids scale)
                    "era5":    (0.171, 0.323, 0.439),  # ECMWF HTESSEL medium loam (IFS Table 8.8)
                }
                wp_s, fc_s, sat_s = _src_hyd.get(src_tag, (0.120, 0.310, 0.445))
                ad_s = max(0.35 * wp_s, 0.015)
                s_lo = -(wp_s - soil_m_6) / max(wp_s - ad_s, 1.0e-3)
                s_mid = (soil_m_6 - wp_s) / max(fc_s - wp_s, 1.0e-3)
                s_hi = 1.0 + (soil_m_6 - fc_s) / max(sat_s - fc_s, 1.0e-3)
                soil_smi_6 = np.clip(
                    np.where(soil_m_6 < wp_s, s_lo, np.where(soil_m_6 <= fc_s, s_mid, s_hi)),
                    -1.0,
                    2.0,
                ).astype(np.float32)
                payload["soil_smi"] = soil_smi_6.ravel()
                payload["soil_source"] = np.array(src_tag or "historic")

            # Optional ERA5 t=0 cloud liquid/ice warm-start
            if fr.get("qc") is not None and fr.get("qi") is not None:
                d_qc_h = _gather_3d_gpu(fr["qc"])
                d_qi_h = _gather_3d_gpu(fr["qi"])
                d_qc_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
                d_qi_3d = cp.empty((NZ, TOTAL_2D), dtype=cp.float32)
                k_vinterp(blk, thr, (d_plev, d_qc_h, np.int32(nlev), d_p_tgt, d_qc_3d, np.int32(0)))
                k_vinterp(blk, thr, (d_plev, d_qi_h, np.int32(nlev), d_p_tgt, d_qi_3d, np.int32(0)))
                payload["qc"] = cp.asnumpy(cp.clip(d_qc_3d, 0.0, 0.015)).astype(np.float32).ravel()
                payload["qi"] = cp.asnumpy(cp.clip(d_qi_3d, 0.0, 0.015)).astype(np.float32).ravel()

            np.savez(out_path, **payload)
        else:
            # Compact pre-packed Davies rim + top-sponge keyframe (consumed natively by LBCIngestor!)
            np.savez(
                out_path,
                fhour=np.int32(fh),
                valid_sec=np.float64(valid_sec),
                u_rim=cp.asnumpy(cp.ascontiguousarray(d_u_3d[:, d_rim_cols])).ravel(),
                v_rim=cp.asnumpy(cp.ascontiguousarray(d_v_3d[:, d_rim_cols])).ravel(),
                th_rim=cp.asnumpy(cp.ascontiguousarray(d_th_3d[:, d_rim_cols])).ravel(),
                pp_rim=cp.asnumpy(cp.ascontiguousarray(d_pp_3d[:, d_rim_cols])).ravel(),
                qv_rim=cp.asnumpy(cp.ascontiguousarray(d_qv_3d[:, d_rim_cols])).ravel(),
                u_top=cp.asnumpy(cp.ascontiguousarray(d_u_3d[top_k0:, :])).ravel(),
                v_top=cp.asnumpy(cp.ascontiguousarray(d_v_3d[top_k0:, :])).ravel(),
                ps=cp.asnumpy(d_ps_c).ravel(),
                tg=tg_c.ravel(),
            )
        exported_paths.append(out_path)
        print(
            f"  [Historic LBC] +{fh:03d}h ({fr['valid_dt']:%Y-%m-%d %H}Z) -> {out_path.name} "
            f"({out_path.stat().st_size/(1024**2):.1f} MB in {time.perf_counter()-t_f:.2f}s)",
            flush=True,
        )

    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    print(f"[Historic LBC Bridge] All {len(exported_paths)} keyframes built in {time.perf_counter()-t_all:.1f}s -> {lbc_out_dir}", flush=True)
    return exported_paths
