"""
Regional/LES/lbc_bridge_les.py - 3-Source LBC & IC Generator for 400 m LES

Supports:
  1. cznm_nest : Interpolates directly from ANY CZ-NM NetCDF archive (CE-3km, CE-2km, or historic
                 regional parent) onto ANY fixed or relocatable 400 m LES domain — including exact
                 Lambert vector wind rotation, hydrostatic surface-pressure terrain adjustment,
                 log-p vertical interpolation onto 400 m Copernicus terrain, and 6-class warm-start
                 hydrometeors (qc, qr, qi, qs, qg, qh) at t=0!
  2. icon_d2   : Live DWD ICON-D2 (2.2 km, 65 levels) via get_icon_d2 + LBCPipeline(icon_model="icon-d2").
  3. icon_eu   : DWD ICON-EU (6.5 km, 74 levels) fallback for custom domains outside ICON-D2.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import cupy as cp
import numpy as np
from netCDF4 import Dataset
from pyproj import Proj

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
    REF_LAT,
    REF_LON,
    SOIL_Z_MID,
    STAND_LON,
    STATIC_FILENAME,
    TOP_SPONGE_LEVELS,
    TOTAL_2D,
    TRUELAT1,
    TRUELAT2,
    NVRTC_DEFINES,
)
from src.vertical_coords import VerticalCoordinate
from src.lbc_ingestor import build_rim_mapping


def _decode_nc_times(ds: Dataset) -> List[datetime]:
    raw = ds.variables["Times"][:]
    out: List[datetime] = []
    for row in raw:
        s = b"".join(row).decode("ascii", errors="ignore").strip()
        out.append(datetime.strptime(s, "%Y-%m-%d_%H:%M:%S"))
    return out


def _bilinear_weights_from_lcc(
    parent_ds: Dataset,
    xlat_p: np.ndarray,
    xlon_p: np.ndarray,
    lat_c: np.ndarray,
    lon_c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact bilinear interpolation indices & weights from parent Lambert grid -> child 400 m grid."""
    ny_p, nx_p = xlat_p.shape
    t1 = float(parent_ds.TRUELAT1)
    t2 = float(parent_ds.TRUELAT2)
    slon = float(parent_ds.STAND_LON)
    proj = Proj(proj="lcc", lat_1=t1, lat_2=t2, lat_0=t1, lon_0=slon, a=6370000.0, b=6370000.0)
    x_ll, y_ll = proj(float(xlon_p[0, 0]), float(xlat_p[0, 0]))
    x_ur, y_ur = proj(float(xlon_p[-1, -1]), float(xlat_p[-1, -1]))
    dx_fit = (x_ur - x_ll) / max(nx_p - 1, 1)
    dy_fit = (y_ur - y_ll) / max(ny_p - 1, 1)

    px, py = proj(lon_c.astype(np.float64), lat_c.astype(np.float64))
    fx = (px - x_ll) / dx_fit
    fy = (py - y_ll) / dy_fit

    if float(fx.min()) < -0.5 or float(fx.max()) > (nx_p - 0.5) or float(fy.min()) < -0.5 or float(fy.max()) > (ny_p - 0.5):
        raise ValueError(
            f"Child LES domain extends outside parent NetCDF footprint! "
            f"fx=[{fx.min():.1f},{fx.max():.1f}] (parent 0..{nx_p-1}), "
            f"fy=[{fy.min():.1f},{fy.max():.1f}] (parent 0..{ny_p-1})"
        )

    fx = np.clip(fx, 0.0, nx_p - 1.0001)
    fy = np.clip(fy, 0.0, ny_p - 1.0001)
    ix0 = np.floor(fx).astype(np.int32)
    iy0 = np.floor(fy).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, nx_p - 1)
    iy1 = np.minimum(iy0 + 1, ny_p - 1)
    tx = (fx - ix0).astype(np.float32)
    ty = (fy - iy0).astype(np.float32)

    i00 = (iy0 * nx_p + ix0).astype(np.int32)
    i10 = (iy0 * nx_p + ix1).astype(np.int32)
    i01 = (iy1 * nx_p + ix0).astype(np.int32)
    i11 = (iy1 * nx_p + ix1).astype(np.int32)
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    return i00, i10, i01, i11, w00, w10, w01, w11


def build_les_lbcs_from_cznm_nc(
    parent_nc: Path,
    lbc_out_dir: Path,
    start_hour: int = 0,
    max_hours: float = 24,
    lbc_cadence_min: int = 30,
    nbdy: int = 24,
    start_min: int = 0,
) -> Tuple[str, str, List[int]]:
    """
    Generate lbc_tNNN[mMM].npz keyframes for the active 400 m LES domain from a parent CZ-NM
    (CE-3km / CE-2km / custom historic) NetCDF archive.

    Supports sub-hourly (30-min / 15-min) LBC cadences, exact analytic Lambert wind rotation,
    3D parent inversion-preserving ridge PSFC + polytropic valley extrapolation, exact
    hyd_base_corr hydrostatic integration, time-varying rim hydrometeors (qc..qg), and
    compact pre-packed rim+top keyframes for seq_i > 0 (25 MB vs 600 MB/frame!).

    Returns (date_str, init_str, exported_minutes).
    """
    t0 = time.perf_counter()
    parent_nc = Path(parent_nc)
    lbc_out_dir = Path(lbc_out_dir)
    lbc_out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale LBC keyframes so old hourly/30m files never mix
    for old_f in lbc_out_dir.glob("lbc_t*.npz"):
        try:
            old_f.unlink()
        except OSError:
            pass

    regional_root = Path(__file__).resolve().parent.parent
    src_dir = regional_root / "src"
    static_path = regional_root / "data" / "static" / STATIC_FILENAME
    if not static_path.exists():
        raise FileNotFoundError(f"Missing child LES static file: {static_path}")

    with np.load(static_path) as st:
        lat_c = np.asarray(st["lat"], dtype=np.float32).reshape(TOTAL_2D)
        lon_c = np.asarray(st["lon"], dtype=np.float32).reshape(TOTAL_2D)
        zs_c = np.asarray(st["zs"], dtype=np.float32).reshape(TOTAL_2D)
        z3d_w_c = np.asarray(st["z_3d_w"], dtype=np.float32).reshape((NZ, TOTAL_2D))
        fr_land_c = np.asarray(st["fr_land"], dtype=np.float32).reshape(TOTAL_2D)

    # Child Lambert wind-rotation angles (exact match to grid_lambert.cu: sina = +sin(alpha))
    t1_c, t2_c = np.radians(TRUELAT1), np.radians(TRUELAT2)
    n_c = np.sin(t1_c) if abs(t1_c - t2_c) < 1e-7 else (
        np.log(np.cos(t1_c) / np.cos(t2_c)) / np.log(np.tan(0.25 * np.pi + 0.5 * t2_c) / np.tan(0.25 * np.pi + 0.5 * t1_c))
    )
    alpha_c = n_c * np.radians(lon_c.astype(np.float64) - float(STAND_LON))
    cosa_c = np.cos(alpha_c).astype(np.float32)
    sina_c = np.sin(alpha_c).astype(np.float32)

    # Compile GPU vertical log-p interpolation & Davies weights from Regional/src/grid_lbc.cu
    from src.gpu_backend import compile_raw_module_file
    mod_lbc = compile_raw_module_file(src_dir / "grid_lbc.cu", include_dirs=(src_dir,), defines=NVRTC_DEFINES)
    k_vinterp = mod_lbc.get_function("kernel_vertical_interp_logp_column")
    k_davies = mod_lbc.get_function("kernel_compute_davies_weights_2d")

    th2 = (16, 16)
    bl2 = ((NX_STRIDE + 15) // 16, (NY_STRIDE + 15) // 16)

    d_davies = cp.zeros(NX * NY, dtype=cp.float32)
    k_davies(((NX + 15) // 16, (NY + 15) // 16), th2, (d_davies, np.int32(NX), np.int32(NY), np.int32(nbdy)))
    davies_np = cp.asnumpy(d_davies).astype(np.float32)
    rim_cols_np, _ = build_rim_mapping(davies_np)
    d_rim_cols = cp.asarray(rim_cols_np, dtype=cp.int32)
    top_k0 = NZ - TOP_SPONGE_LEVELS

    # Child reference base state (exact continuous 1000 hPa standard atmosphere)
    d_z3d_w = cp.asarray(z3d_w_c, dtype=cp.float32)
    T0, GAMMA, Z_TROP = 288.15, 0.0065, 11000.0
    T_TROP = T0 - GAMMA * Z_TROP
    EXP = GRAV / (RD * GAMMA)
    P_TROP = P_REF * (T_TROP / T0) ** EXP
    d_p_base_3d = cp.where(
        d_z3d_w <= Z_TROP,
        P_REF * (1.0 - GAMMA * d_z3d_w / T0) ** EXP,
        P_TROP * cp.exp(-GRAV * (d_z3d_w - Z_TROP) / (RD * T_TROP)),
    ).astype(cp.float32)
    d_th_base_3d = (
        cp.where(d_z3d_w <= Z_TROP, T0 - GAMMA * d_z3d_w, T_TROP) * (100000.0 / d_p_base_3d) ** KAPPA
    ).astype(cp.float32)

    exported_hours: List[int] = []

    with Dataset(str(parent_nc), "r") as ds:
        dt_times = _decode_nc_times(ds)
        t_start_dt = dt_times[0] + timedelta(hours=int(start_hour), minutes=int(start_min))
        t_end_dt = t_start_dt + timedelta(minutes=int(round(float(max_hours) * 60.0)))

        xlat_p = np.asarray(ds.variables["XLAT"][0], dtype=np.float32)
        xlon_p = np.asarray(ds.variables["XLONG"][0], dtype=np.float32)
        hgt_p = np.asarray(ds.variables["HGT"][0], dtype=np.float32)
        nz_p = int(ds.variables["P"].shape[1])

        # Exact analytic parent Lambert rotation angles (WRF sign convention: cosa=+cos(a), sina=-sin(a))
        # Immune to missing COSALPHA/SINALPHA or uninitialized fill values from export_simulation().
        t1_p, t2_p = np.radians(float(ds.TRUELAT1)), np.radians(float(ds.TRUELAT2))
        n_p = np.sin(t1_p) if abs(t1_p - t2_p) < 1e-7 else (
            np.log(np.cos(t1_p) / np.cos(t2_p))
            / np.log(np.tan(0.25 * np.pi + 0.5 * t2_p) / np.tan(0.25 * np.pi + 0.5 * t1_p))
        )
        alpha_p = n_p * np.radians(xlon_p.astype(np.float64) - float(ds.STAND_LON))
        cosa_p = np.cos(alpha_p).astype(np.float32)
        sina_p = (-np.sin(alpha_p)).astype(np.float32)

        i00, i10, i01, i11, w00, w10, w01, w11 = _bilinear_weights_from_lcc(ds, xlat_p, xlon_p, lat_c, lon_c)
        d_i00, d_i10, d_i01, d_i11 = cp.asarray(i00), cp.asarray(i10), cp.asarray(i01), cp.asarray(i11)
        d_w00, d_w10, d_w01, d_w11 = cp.asarray(w00), cp.asarray(w10), cp.asarray(w01), cp.asarray(w11)
        d_cosa_c, d_sina_c = cp.asarray(cosa_c), cp.asarray(sina_c)

        # Coastal-safe wet/dry parent land-mask weights (prevents soil/SST bleeding across coasts!)
        parent_is_land = None
        if "LANDMASK" in ds.variables:
            parent_is_land = np.asarray(ds.variables["LANDMASK"][0], dtype=np.float32) >= 0.5
        elif "XLAND" in ds.variables:
            parent_is_land = np.asarray(ds.variables["XLAND"][0], dtype=np.float32) < 1.5

        def _build_masked_weights(mask_2d: np.ndarray):
            from scipy.ndimage import distance_transform_edt
            m_flat = mask_2d.ravel()
            m00 = np.where(m_flat[i00], w00, 0.0)
            m10 = np.where(m_flat[i10], w10, 0.0)
            m01 = np.where(m_flat[i01], w01, 0.0)
            m11 = np.where(m_flat[i11], w11, 0.0)
            wsum = m00 + m10 + m01 + m11
            valid = wsum > 1.0e-5
            inv = np.where(valid, 1.0 / np.maximum(wsum, 1.0e-5), 0.0)
            nn_flat = None
            if np.any(mask_2d) and np.any(~valid):
                ny_p_m, nx_p_m = mask_2d.shape
                idx_nn = distance_transform_edt(~mask_2d, return_distances=False, return_indices=True)
                iy_base = i00 // nx_p_m
                ix_base = i00 % nx_p_m
                nn_flat = (idx_nn[0, iy_base, ix_base] * nx_p_m + idx_nn[1, iy_base, ix_base]).astype(np.int32)
            return (
                cp.asarray((m00 * inv).astype(np.float32)),
                cp.asarray((m10 * inv).astype(np.float32)),
                cp.asarray((m01 * inv).astype(np.float32)),
                cp.asarray((m11 * inv).astype(np.float32)),
                cp.asarray(valid),
                cp.asarray(nn_flat) if nn_flat is not None else None,
            )

        land_w_pack = _build_masked_weights(parent_is_land) if (parent_is_land is not None and np.any(parent_is_land)) else None
        water_w_pack = _build_masked_weights(~parent_is_land) if (parent_is_land is not None and np.any(~parent_is_land)) else None

        def interp2d_gpu(arr2d: np.ndarray) -> cp.ndarray:
            flat = cp.asarray(np.ascontiguousarray(arr2d, dtype=np.float32)).ravel()
            return d_w00 * flat[d_i00] + d_w10 * flat[d_i10] + d_w01 * flat[d_i01] + d_w11 * flat[d_i11]

        def interp2d_masked_gpu(arr2d: np.ndarray, want_land: bool) -> cp.ndarray:
            pack = land_w_pack if want_land else water_w_pack
            if pack is None:
                return interp2d_gpu(arr2d)
            mw00, mw10, mw01, mw11, mvalid, mnn = pack
            flat = cp.asarray(np.ascontiguousarray(arr2d, dtype=np.float32)).ravel()
            val = mw00 * flat[d_i00] + mw10 * flat[d_i10] + mw01 * flat[d_i01] + mw11 * flat[d_i11]
            if mnn is not None:
                val = cp.where(mvalid, val, flat[mnn])
            else:
                val = cp.where(mvalid, val, interp2d_gpu(arr2d))
            return val

        def interp3d_gpu(arr3d: np.ndarray) -> cp.ndarray:
            nz_in = arr3d.shape[0]
            flat = cp.asarray(np.ascontiguousarray(arr3d, dtype=np.float32)).reshape((nz_in, -1))
            return (
                d_w00[None, :] * flat[:, d_i00]
                + d_w10[None, :] * flat[:, d_i10]
                + d_w01[None, :] * flat[:, d_i01]
                + d_w11[None, :] * flat[:, d_i11]
            )

        def interp3d_masked_gpu(arr3d: np.ndarray, want_land: bool) -> cp.ndarray:
            pack = land_w_pack if want_land else water_w_pack
            if pack is None:
                return interp3d_gpu(arr3d)
            mw00, mw10, mw01, mw11, mvalid, mnn = pack
            nz_in = arr3d.shape[0]
            flat = cp.asarray(np.ascontiguousarray(arr3d, dtype=np.float32)).reshape((nz_in, -1))
            val = (
                mw00[None, :] * flat[:, d_i00]
                + mw10[None, :] * flat[:, d_i10]
                + mw01[None, :] * flat[:, d_i01]
                + mw11[None, :] * flat[:, d_i11]
            )
            if mnn is not None:
                val = cp.where(mvalid[None, :], val, flat[:, mnn])
            else:
                val = cp.where(mvalid[None, :], val, interp3d_gpu(arr3d))
            return val

        d_hgt_p_on_c = interp2d_gpu(hgt_p)
        d_zs_c = cp.asarray(zs_c, dtype=cp.float32)

        # True coastal/open ocean mask (<= 35 km from low-elevation parent sea AND child zs <= 15 m ASL)
        # so inland rivers/reservoirs never inherit distant sea SST or cold-biased parent lake pixels!
        dx_p_km = max(float(getattr(ds, "DX", 2000.0)) / 1000.0, 0.1)
        if parent_is_land is not None:
            ocean_p = (~parent_is_land) & (hgt_p <= 15.0)
        else:
            ocean_p = np.zeros_like(hgt_p, dtype=bool)
        if np.any(ocean_p):
            from scipy.ndimage import distance_transform_edt as _edt_les
            dist_sea_p_km = (_edt_les(~ocean_p) * dx_p_km).astype(np.float32)
            d_dist_sea_c = interp2d_gpu(dist_sea_p_km)
            d_is_coastal_sea = (d_dist_sea_c <= 35.0) & (d_zs_c <= 15.0)
        else:
            d_is_coastal_sea = cp.zeros(TOTAL_2D, dtype=bool)
        d_dh = d_zs_c - d_hgt_p_on_c  # child terrain - parent terrain [m]

        # Parent 3D node heights [nz_p, TOTAL_2D] bottom-up for exact inversion-preserving ridge PSFC (d_dh > 0)
        d_z_p_on_c = None
        if "PHB" in ds.variables:
            phb_p = np.asarray(ds.variables["PHB"][0, :nz_p], dtype=np.float32)
            d_z_p_on_c = interp3d_gpu(phb_p / np.float32(GRAV))

        pb_p = np.asarray(ds.variables["PB"][0], dtype=np.float32)
        cosa_p_f = cp.asarray(cosa_p, dtype=cp.float32)
        sina_p_f = cp.asarray(sina_p, dtype=cp.float32)

        # Select parent timesteps matching lbc_cadence_min within [t_start_dt, t_end_dt]
        # Supports 30-min / 15-min / 60-min cadences directly!
        cad_min = max(1, int(lbc_cadence_min))
        selected: List[Tuple[int, int]] = []  # (nc_idx, rel_min)
        for ti, dt_cur in enumerate(dt_times):
            if dt_cur < t_start_dt or dt_cur > t_end_dt:
                continue
            dt_min = int(round((dt_cur - t_start_dt).total_seconds() / 60.0))
            if dt_min % cad_min == 0:
                selected.append((ti, dt_min))

        if len(selected) < 2:
            # Fallback: use every parent frame in [t_start_dt, t_end_dt]
            selected = [
                (ti, int(round((dt_cur - t_start_dt).total_seconds() / 60.0)))
                for ti, dt_cur in enumerate(dt_times)
                if t_start_dt <= dt_cur <= t_end_dt
            ]
        if len(selected) < 2:
            raise RuntimeError(f"Need >=2 parent frames in {parent_nc} within [{t_start_dt}, {t_end_dt}], found {len(selected)}")

        date_str = t_start_dt.strftime("%Y%m%d")
        init_str = t_start_dt.strftime("%H%M") if t_start_dt.minute != 0 else t_start_dt.strftime("%H")
        print(
            f"[LES Bridge] Interpolating {len(selected)} LBCs ({cad_min}-min cadence, nbdy={nbdy}) from {parent_nc.name} "
            f"({xlat_p.shape[1]}x{xlat_p.shape[0]}x{nz_p} -> {NX}x{NY}x{NZ} @ {DX:.0f}m)...",
            flush=True,
        )

        for seq_i, (ti, dt_min) in enumerate(selected):
            tf0 = time.perf_counter()
            p_tot_p = np.asarray(ds.variables["P"][ti], dtype=np.float32) + pb_p
            th_p = np.asarray(ds.variables["T"][ti], dtype=np.float32) + 300.0
            t_k_p = th_p * (np.maximum(p_tot_p, 100.0) / 100000.0) ** KAPPA
            qv_p = np.maximum(np.asarray(ds.variables["QVAPOR"][ti], dtype=np.float32), 0.0)

            u_st = np.asarray(ds.variables["U"][ti], dtype=np.float32)
            v_st = np.asarray(ds.variables["V"][ti], dtype=np.float32)
            u_g_p = 0.5 * (u_st[:, :, :-1] + u_st[:, :, 1:])
            v_g_p = 0.5 * (v_st[:, :-1, :] + v_st[:, 1:, :])

            # Rotate parent grid winds -> Earth (East, North) -> child Lambert grid (u_c, v_c)
            d_ug_p = cp.asarray(u_g_p, dtype=cp.float32)
            d_vg_p = cp.asarray(v_g_p, dtype=cp.float32)
            d_ue_p = d_ug_p * cosa_p_f[None, :, :] - d_vg_p * sina_p_f[None, :, :]
            d_vn_p = d_ug_p * sina_p_f[None, :, :] + d_vg_p * cosa_p_f[None, :, :]
            del d_ug_p, d_vg_p

            # Horizontal bilinear interp -> child grid (reversed top->bottom to match grid_lbc.cu convention!)
            d_p_h = interp3d_gpu(p_tot_p)[::-1].copy()
            d_t_h = interp3d_gpu(t_k_p)[::-1].copy()
            d_qv_h = interp3d_gpu(qv_p)[::-1].copy()
            d_ue_h = (
                d_w00[None, :] * d_ue_p.reshape((nz_p, -1))[:, d_i00]
                + d_w10[None, :] * d_ue_p.reshape((nz_p, -1))[:, d_i10]
                + d_w01[None, :] * d_ue_p.reshape((nz_p, -1))[:, d_i01]
                + d_w11[None, :] * d_ue_p.reshape((nz_p, -1))[:, d_i11]
            )[::-1].copy()
            d_vn_h = (
                d_w00[None, :] * d_vn_p.reshape((nz_p, -1))[:, d_i00]
                + d_w10[None, :] * d_vn_p.reshape((nz_p, -1))[:, d_i10]
                + d_w01[None, :] * d_vn_p.reshape((nz_p, -1))[:, d_i01]
                + d_w11[None, :] * d_vn_p.reshape((nz_p, -1))[:, d_i11]
            )[::-1].copy()
            del d_ue_p, d_vn_p

            # Rotate Earth winds -> child Lambert grid (exact match to grid_lbc.cu: uM = uE*c - vN*s, vM = uE*s + vN*c)
            d_u_h = d_ue_h * d_cosa_c[None, :] - d_vn_h * d_sina_c[None, :]
            d_v_h = d_ue_h * d_sina_c[None, :] + d_vn_h * d_cosa_c[None, :]
            del d_ue_h, d_vn_h

            # Hydrostatically adjust parent PSFC to finer 400m Copernicus terrain:
            #  - d_dh <= 0 (deep valleys): polytropic lapse extrapolation below parent terrain
            #  - d_dh > 0  (mountain ridges): exact 3D log-p interpolation along parent PHB/g (preserves inversions!)
            d_psfc_p = interp2d_gpu(np.asarray(ds.variables["PSFC"][ti], dtype=np.float32))
            d_t2_p = interp2d_gpu(np.asarray(ds.variables["T2"][ti], dtype=np.float32))
            d_q2_p = cp.maximum(interp2d_gpu(np.asarray(ds.variables["Q2"][ti], dtype=np.float32)), 0.0)
            d_tv_sfc = cp.maximum(d_t2_p * (1.0 + 0.608 * d_q2_p), 200.0)
            d_tv_mean = cp.maximum(d_tv_sfc - 0.5 * 0.0065 * d_dh, 190.0)
            d_psfc_poly = d_psfc_p * cp.exp(-(GRAV * d_dh) / (RD * d_tv_mean))
            if d_z_p_on_c is not None:
                # Bottom-up parent pressure p_bot_up = d_p_h[::-1]
                d_p_bu = d_p_h[::-1]
                d_psfc_3d = d_psfc_poly.copy()
                # Vectorized bracket search over lowest 25 parent levels (covers up to ~3 km AGL)
                k_scan = min(nz_p - 1, 25)
                for kp in range(k_scan):
                    z0 = d_z_p_on_c[kp]
                    z1 = d_z_p_on_c[kp + 1]
                    in_br = (d_dh > 0.0) & (d_zs_c >= z0) & (d_zs_c <= z1)
                    frac = cp.clip((d_zs_c - z0) / cp.maximum(z1 - z0, 1.0), 0.0, 1.0)
                    p_br = cp.exp(cp.log(cp.maximum(d_p_bu[kp], 100.0)) * (1.0 - frac) + cp.log(cp.maximum(d_p_bu[kp + 1], 100.0)) * frac)
                    d_psfc_3d = cp.where(in_br, p_br, d_psfc_3d)
                d_psfc_c = cp.clip(d_psfc_3d, 40000.0, 108000.0).astype(cp.float32)
            else:
                d_psfc_c = cp.clip(d_psfc_poly, 40000.0, 108000.0).astype(cp.float32)

            # Exact 3-iteration fixed-point compressible moist hydrostatic vertical interpolation
            # matching dycore_rk3_hevi.cu (including hyd_base_corr & polytropic valley extrapolation below parent surface!)
            d_p_parent_sfc = cp.maximum(d_p_h[-1], 1000.0)
            d_t_parent_sfc = d_t_h[-1]
            poly_exp = np.float32(RD * 0.0065 / GRAV)

            d_pbase_sfc = d_p_base_3d[0]
            dps_syn = d_psfc_c - d_pbase_sfc
            d_pprime_c = (dps_syn[None, :] * (d_p_base_3d / d_pbase_sfc[None, :])).astype(cp.float32)
            d_target_p = (d_p_base_3d + d_pprime_c).astype(cp.float32)

            d_u_c = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
            d_v_c = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
            d_t_c = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
            d_qv_c = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)

            def _apply_valley_extrap(d_t_arr, d_qv_arr, d_p_tgt):
                below = d_p_tgt > d_p_parent_sfc[None, :]
                t_ext = d_t_parent_sfc[None, :] * cp.power(cp.maximum(d_p_tgt / d_p_parent_sfc[None, :], 0.5), poly_exp)
                d_t_out = cp.where(below, cp.clip(t_ext, 180.0, 340.0), d_t_arr)
                tc = d_t_out - 273.15
                es = 611.2 * cp.exp((17.67 * tc) / cp.maximum(tc + 243.5, 50.0))
                qs = (0.622 * es) / cp.maximum(d_p_tgt - 0.378 * es, 1000.0)
                d_qv_out = cp.where(below, cp.minimum(cp.maximum(d_qv_arr, 0.0), qs), cp.maximum(d_qv_arr, 0.0))
                return d_t_out, d_qv_out

            for _ in range(3):
                k_vinterp(bl2, th2, (d_p_h, d_t_h, np.int32(nz_p), d_target_p, d_t_c))
                k_vinterp(bl2, th2, (d_p_h, d_qv_h, np.int32(nz_p), d_target_p, d_qv_c))
                d_t_c, d_qv_pos = _apply_valley_extrap(d_t_c, d_qv_c, d_target_p)
                d_th_tmp = d_t_c * (100000.0 / cp.maximum(d_target_p, 1000.0)) ** KAPPA

                d_pprime_c[0] = dps_syn
                for k in range(NZ - 1):
                    dz_k = d_z3d_w[k + 1] - d_z3d_w[k]
                    t_b0 = d_th_base_3d[k] * (d_p_base_3d[k] / 100000.0) ** KAPPA
                    rho_b0 = d_p_base_3d[k] / (RD * t_b0)
                    p_tot0 = cp.maximum(d_p_base_3d[k] + d_pprime_c[k], 1000.0)
                    t_act0 = d_th_tmp[k] * (p_tot0 / 100000.0) ** KAPPA
                    rho_act0 = p_tot0 / (RD * t_act0 * (1.0 + 0.608 * d_qv_pos[k]))
                    pp_pred = d_pprime_c[k] + dz_k * GRAV * (rho_b0 - rho_act0)

                    t_b1 = d_th_base_3d[k + 1] * (d_p_base_3d[k + 1] / 100000.0) ** KAPPA
                    rho_b1 = d_p_base_3d[k + 1] / (RD * t_b1)
                    p_tot1 = cp.maximum(d_p_base_3d[k + 1] + pp_pred, 1000.0)
                    t_act1 = d_th_tmp[k + 1] * (p_tot1 / 100000.0) ** KAPPA
                    rho_act1 = p_tot1 / (RD * t_act1 * (1.0 + 0.608 * d_qv_pos[k + 1]))
                    # Exact discrete base-state correction matching dycore_rk3_hevi.cu:639-641
                    hyd_base_corr = -((d_p_base_3d[k + 1] - d_p_base_3d[k]) + 0.5 * (rho_b0 + rho_b1) * GRAV * dz_k)
                    d_pprime_c[k + 1] = d_pprime_c[k] + 0.5 * dz_k * GRAV * ((rho_b0 - rho_act0) + (rho_b1 - rho_act1)) + hyd_base_corr

                d_target_p = (d_p_base_3d + d_pprime_c).astype(cp.float32)

            # Final interpolation of u, v, T, qv at exact converged hydrostatic pressure
            k_vinterp(bl2, th2, (d_p_h, d_u_h, np.int32(nz_p), d_target_p, d_u_c))
            k_vinterp(bl2, th2, (d_p_h, d_v_h, np.int32(nz_p), d_target_p, d_v_c))
            k_vinterp(bl2, th2, (d_p_h, d_t_h, np.int32(nz_p), d_target_p, d_t_c))
            k_vinterp(bl2, th2, (d_p_h, d_qv_h, np.int32(nz_p), d_target_p, d_qv_c))
            d_t_c, d_qv_c = _apply_valley_extrap(d_t_c, d_qv_c, d_target_p)

            d_th_c = (d_t_c * (100000.0 / cp.maximum(d_target_p, 1000.0)) ** KAPPA).astype(cp.float32)
            # Final exact discrete hydrostatic rebalance pass matching dycore_rk3_hevi.cu
            d_pprime_c[0] = dps_syn
            for k in range(NZ - 1):
                dz_k = d_z3d_w[k + 1] - d_z3d_w[k]
                t_b0 = d_th_base_3d[k] * (d_p_base_3d[k] / 100000.0) ** KAPPA
                rho_b0 = d_p_base_3d[k] / (RD * t_b0)
                p_tot0 = cp.maximum(d_p_base_3d[k] + d_pprime_c[k], 1000.0)
                t_act0 = d_th_c[k] * (p_tot0 / 100000.0) ** KAPPA
                rho_act0 = p_tot0 / (RD * t_act0 * (1.0 + 0.608 * d_qv_c[k]))
                t_b1 = d_th_base_3d[k + 1] * (d_p_base_3d[k + 1] / 100000.0) ** KAPPA
                rho_b1 = d_p_base_3d[k + 1] / (RD * t_b1)
                hyd_base_corr = -((d_p_base_3d[k + 1] - d_p_base_3d[k]) + 0.5 * (rho_b0 + rho_b1) * GRAV * dz_k)
                pp_next = d_pprime_c[k] + dz_k * GRAV * (rho_b0 - rho_act0) + hyd_base_corr
                for _it in range(2):
                    p_tot1 = cp.maximum(d_p_base_3d[k + 1] + pp_next, 1000.0)
                    t_act1 = d_th_c[k + 1] * (p_tot1 / 100000.0) ** KAPPA
                    rho_act1 = p_tot1 / (RD * t_act1 * (1.0 + 0.608 * d_qv_c[k + 1]))
                    pp_next = d_pprime_c[k] + 0.5 * dz_k * GRAV * ((rho_b0 - rho_act0) + (rho_b1 - rho_act1)) + hyd_base_corr
                d_pprime_c[k + 1] = pp_next
            d_target_p = (d_p_base_3d + d_pprime_c).astype(cp.float32)
            d_pp_c = d_pprime_c.astype(cp.float32)

            # Coastal-safe wet/dry masked skin & 2m temperature (lapse-adjusted over land;
            # inland rivers/lakes use local parent mid-soil + T2m equilibrium instead of sea SST!)
            tsk_raw = np.asarray(ds.variables["TSK"][ti], dtype=np.float32)
            t2_raw = np.asarray(ds.variables["T2"][ti], dtype=np.float32)
            d_tsk_land = interp2d_masked_gpu(tsk_raw, want_land=True)
            d_tsk_water = interp2d_masked_gpu(tsk_raw, want_land=False)
            d_t2_land = interp2d_masked_gpu(t2_raw, want_land=True)
            d_t2_water = interp2d_masked_gpu(t2_raw, want_land=False)
            d_t2_land_adj = cp.clip(d_t2_land - 0.0065 * d_dh, 210.0, 335.0)
            if "TSLB" in ds.variables:
                tslb_cur = np.asarray(ds.variables["TSLB"][ti], dtype=np.float32)
                k_mid = 2 if tslb_cur.shape[0] >= 5 else min(1, tslb_cur.shape[0] - 1)
                d_tsoil_mid = cp.clip(interp2d_masked_gpu(tslb_cur[k_mid], want_land=True) - 0.0065 * d_dh, 200.0, 335.0)
                d_inland_lake_t = cp.clip(cp.float32(0.75) * d_tsoil_mid + cp.float32(0.25) * d_t2_land_adj, 273.5, 305.0)
            else:
                d_inland_lake_t = cp.clip(d_t2_land_adj, 273.5, 305.0)
            d_fr_c = cp.asarray(fr_land_c, dtype=cp.float32)
            d_water_eff = cp.where(d_is_coastal_sea, d_tsk_water, d_inland_lake_t)
            d_t2_water_eff = cp.where(d_is_coastal_sea, d_t2_water, d_t2_land_adj)
            d_tsk_c = cp.where(d_fr_c >= 0.5, cp.clip(d_tsk_land - 0.0065 * d_dh, 210.0, 335.0), d_water_eff).astype(cp.float32)
            d_t2_c = cp.where(d_fr_c >= 0.5, d_t2_land_adj, d_t2_water_eff).astype(cp.float32)

            # Compact pre-packed rim+top LBCs for seq_i > 0 (~25 MB/frame vs ~600 MB/frame -> ideal for 30-min cadence!)
            if seq_i == 0:
                save_dict = {
                    "u": cp.asnumpy(d_u_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "v": cp.asnumpy(d_v_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "theta": cp.asnumpy(d_th_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "qv": cp.asnumpy(d_qv_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "p_prime": cp.asnumpy(d_pp_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "p_base": cp.asnumpy(d_p_base_3d).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "theta_base": cp.asnumpy(d_th_base_3d).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "ps": cp.asnumpy(d_psfc_c).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "tg": cp.asnumpy(d_tsk_c).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "t2m": cp.asnumpy(d_t2_c).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "davies_weights": davies_np.reshape((NY, NX)),
                    "fhour": np.float32(dt_min / 60.0),
                    "fmin": np.int32(dt_min),
                    "valid_sec": np.float64(dt_min * 60.0),
                }
                # Non-hydrostatic w warm-start for active-storm sub-km nests (eliminates step-1 convergence acoustic bomb!)
                if "W" in ds.variables:
                    w_st = np.asarray(ds.variables["W"][ti], dtype=np.float32)
                    w_m_p = 0.5 * (w_st[:-1] + w_st[1:]) if w_st.shape[0] == nz_p + 1 else w_st[:nz_p]
                    d_w_h = interp3d_gpu(w_m_p)[::-1].copy()
                    d_w_c = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
                    k_vinterp(bl2, th2, (d_p_h, d_w_h, np.int32(nz_p), d_target_p, d_w_c))
                    d_w_c[0, :] = 0.0
                    d_w_c[NZ - 1, :] = 0.0
                    save_dict["w"] = cp.asnumpy(d_w_c).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32)
                    del d_w_h, d_w_c
            else:
                save_dict = {
                    "u_rim": cp.asnumpy(d_u_c[:, d_rim_cols]).astype(np.float32),
                    "v_rim": cp.asnumpy(d_v_c[:, d_rim_cols]).astype(np.float32),
                    "th_rim": cp.asnumpy(d_th_c[:, d_rim_cols]).astype(np.float32),
                    "pp_rim": cp.asnumpy(d_pp_c[:, d_rim_cols]).astype(np.float32),
                    "qv_rim": cp.asnumpy(d_qv_c[:, d_rim_cols]).astype(np.float32),
                    "u_top": cp.asnumpy(d_u_c[top_k0:, :]).astype(np.float32),
                    "v_top": cp.asnumpy(d_v_c[top_k0:, :]).astype(np.float32),
                    "ps": cp.asnumpy(d_psfc_c).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "tg": cp.asnumpy(d_tsk_c).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32),
                    "fhour": np.float32(dt_min / 60.0),
                    "fmin": np.int32(dt_min),
                    "valid_sec": np.float64(dt_min * 60.0),
                }

            # Time-varying lateral boundary hydrometeors (packed rim [NZ, n_rim] for ALL 6 species incl. hail!)
            d_q_tmp = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
            for qkey, nc_var in (("qc", "QCLOUD"), ("qr", "QRAIN"), ("qi", "QICE"), ("qs", "QSNOW"), ("qg", "QGRAUP"), ("qh", "QHAIL")):
                if nc_var in ds.variables:
                    q_raw = np.maximum(np.asarray(ds.variables[nc_var][ti], dtype=np.float32), 0.0)
                    if float(q_raw.max()) > 1.0e-8:
                        d_qh = interp3d_gpu(q_raw)[::-1].copy()
                        k_vinterp(bl2, th2, (d_p_h, d_qh, np.int32(nz_p), d_target_p, d_q_tmp))
                        d_q_pos = cp.maximum(d_q_tmp, 0.0)
                        save_dict[f"{qkey}_rim"] = cp.asnumpy(d_q_pos[:, d_rim_cols]).astype(np.float32)
                        if seq_i == 0:
                            save_dict[qkey] = cp.asnumpy(d_q_pos).reshape((NZ, NY_STRIDE, NX_STRIDE)).astype(np.float32)
                    else:
                        save_dict[f"{qkey}_rim"] = np.zeros((NZ, rim_cols_np.size), dtype=np.float32)
                else:
                    save_dict[f"{qkey}_rim"] = np.zeros((NZ, rim_cols_np.size), dtype=np.float32)

            if seq_i == 0:
                # Coastal-safe land-only soil temperature, moisture & snowpack interpolation
                if "TSLB" in ds.variables:
                    tslb_p = np.asarray(ds.variables["TSLB"][ti], dtype=np.float32)
                    d_tslb = interp3d_masked_gpu(tslb_p, want_land=True) - cp.where(d_fr_c >= 0.5, 0.0065 * d_dh, 0.0)[None, :]
                    save_dict["soil_t"] = cp.asnumpy(cp.clip(d_tslb, 220.0, 335.0)).reshape((NSOIL, NY_STRIDE, NX_STRIDE)).astype(np.float32)
                else:
                    save_dict["soil_t"] = np.repeat(save_dict["tg"][None, :, :], NSOIL, axis=0).astype(np.float32)
                if "SMOIS" in ds.variables:
                    smois_p = np.asarray(ds.variables["SMOIS"][ti], dtype=np.float32)
                    save_dict["soil_m"] = cp.asnumpy(cp.clip(interp3d_masked_gpu(smois_p, want_land=True), 0.03, 0.50)).reshape((NSOIL, NY_STRIDE, NX_STRIDE)).astype(np.float32)
                else:
                    save_dict["soil_m"] = np.full((NSOIL, NY_STRIDE, NX_STRIDE), 0.25, dtype=np.float32)

                snow_we_np = None
                snow_h_np = None
                if "SNOWH" in ds.variables:
                    snow_h_np = cp.asnumpy(cp.maximum(interp2d_masked_gpu(np.asarray(ds.variables["SNOWH"][ti], dtype=np.float32), want_land=True), 0.0)).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32)
                if "SNOW" in ds.variables:
                    snow_we_np = cp.asnumpy(cp.maximum(interp2d_masked_gpu(np.asarray(ds.variables["SNOW"][ti], dtype=np.float32), want_land=True), 0.0)).reshape((NY_STRIDE, NX_STRIDE)).astype(np.float32)
                elif snow_h_np is not None:
                    snow_we_np = (snow_h_np * 180.0).astype(np.float32)
                if snow_we_np is not None:
                    save_dict["snow_we"] = snow_we_np
                    # Cap land skin temperature <= 273.15 K wherever significant snowpack exists
                    land_snow = (fr_land_c.reshape((NY_STRIDE, NX_STRIDE)) >= 0.5) & (snow_we_np > 0.05)
                    save_dict["tg"] = np.where(land_snow, np.minimum(save_dict["tg"], 273.15), save_dict["tg"]).astype(np.float32)
                if snow_h_np is not None:
                    save_dict["snow_h"] = snow_h_np
                    if snow_we_np is not None:
                        save_dict["snow_rho"] = np.where(
                            snow_h_np > 1.0e-3,
                            np.clip(snow_we_np / np.maximum(snow_h_np, 1.0e-4), 80.0, 450.0),
                            180.0,
                        ).astype(np.float32)

            hh, mm = divmod(int(dt_min), 60)
            fname = f"lbc_t{hh:03d}.npz" if mm == 0 else f"lbc_t{hh:03d}m{mm:02d}.npz"
            out_npz = lbc_out_dir / fname
            np.savez(out_npz, **save_dict)
            exported_hours.append(dt_min)
            print(f"  -> Saved {out_npz.name} (parent step {ti}, +{dt_min}m, {time.perf_counter()-tf0:.2f}s)", flush=True)

    print(f"[LES Bridge] Generated {len(exported_hours)} LBC keyframes in {time.perf_counter()-t0:.1f}s -> {lbc_out_dir}")
    return date_str, init_str, exported_hours
