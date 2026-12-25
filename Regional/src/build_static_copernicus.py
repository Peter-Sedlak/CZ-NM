"""
CZ-NM Regional - Copernicus DEM GLO-90 (90m) High-Resolution Static Geodata Builder
Downloads 1 deg x 1 deg Copernicus DEM GLO-90 GeoTIFF tiles from AWS Open Data
(https://copernicus-dem-90m.s3.amazonaws.com/), area-averages all ~484 90m pixels
per 2.0 km Lambert Conformal grid cell, refines the land-sea mask along coastlines,
computes subgrid orographic roughness, applies 2dx anti-aliasing, and rebuilds
data/static/static_processed.npz (preserving a backup of the ICON-EU static file).
"""

import os
import sys
import time
import shutil
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.platform_paths import configure_cuda_env, default_static_cache_root
configure_cuda_env()

import numpy as np
import cupy as cp
import rasterio
from scipy.ndimage import gaussian_filter

from src.domain_config import (
    PROFILE, NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, REF_LAT, REF_LON, TRUELAT1, TRUELAT2, STAND_LON,
    R_EARTH, OMEGA, P_TOP, P_REF, STATIC_FILENAME, NVRTC_DEFINES
)
from src.vertical_coords import VerticalCoordinate

COP90_BASE_URL = "https://copernicus-dem-90m.s3.amazonaws.com"
COP30_BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
DEFAULT_CACHE_DIR = default_static_cache_root() / "copernicus_glo90"
DEFAULT_CACHE_DIR_30 = default_static_cache_root() / "copernicus_glo30"


def tile_name(lat_deg: int, lon_deg: int, dem_res: int = 90) -> str:
    ns = "N" if lat_deg >= 0 else "S"
    ew = "E" if lon_deg >= 0 else "W"
    arcsec = 10 if int(dem_res) == 30 else 30
    return f"Copernicus_DSM_COG_{arcsec}_{ns}{abs(lat_deg):02d}_00_{ew}{abs(lon_deg):03d}_00_DEM"


def download_tile(lat_deg: int, lon_deg: int, cache_dir: Path, timeout: int = 30, dem_res: int = 90):
    name = tile_name(lat_deg, lon_deg, dem_res=dem_res)
    tif_path = cache_dir / f"{name}.tif"
    ocean_marker = cache_dir / f"{name}.ocean"

    if tif_path.exists() and tif_path.stat().st_size > 10000:
        return ("cached", tif_path)
    if ocean_marker.exists():
        return ("ocean", None)

    base_url = COP30_BASE_URL if int(dem_res) == 30 else COP90_BASE_URL
    url = f"{base_url}/{name}/{name}.tif"
    tmp_path = cache_dir / f"{name}.tif.part"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CZ-NM-Regional/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                with open(tmp_path, "wb") as f:
                    shutil.copyfileobj(resp, f, length=1 << 18)
            tmp_path.replace(tif_path)
            return ("downloaded", tif_path)
        except urllib.error.HTTPError as e:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if e.code == 404:
                ocean_marker.write_text("ocean\n", encoding="utf-8")
                return ("ocean", None)
            if attempt == 2:
                raise
            time.sleep(1.0 + attempt)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(1.0 + attempt)
    return ("failed", None)


class LambertProjector:
    """Exact inverse of src/grid_lambert.cu: maps (lat_deg, lon_deg) -> (ti, tj)."""

    def __init__(self):
        self.ref_lat = np.radians(REF_LAT)
        self.t1 = np.radians(TRUELAT1)
        self.t2 = np.radians(TRUELAT2)
        self.stand_lon = np.radians(STAND_LON)
        if abs(self.t1 - self.t2) < 1e-7:
            self.n_cone = np.sin(self.t1)
        else:
            self.n_cone = np.log(np.cos(self.t1) / np.cos(self.t2)) / np.log(
                np.tan(0.25 * np.pi + 0.5 * self.t2) / np.tan(0.25 * np.pi + 0.5 * self.t1)
            )
        if abs(self.n_cone) < 1e-4:
            self.n_cone = 1e-4 if self.n_cone >= 0.0 else -1e-4
        self.F_proj = (np.cos(self.t1) * (np.tan(0.25 * np.pi + 0.5 * self.t1) ** self.n_cone)) / self.n_cone
        self.rho0 = (R_EARTH * self.F_proj) / (np.tan(0.25 * np.pi + 0.5 * self.ref_lat) ** self.n_cone)
        self.ic = (NX - 1) * 0.5
        self.jc = (NY - 1) * 0.5

    def latlon_to_grid_ij(self, lat_deg: np.ndarray, lon_deg: np.ndarray):
        phi = np.radians(lat_deg)
        dlam = np.radians(((lon_deg - np.degrees(self.stand_lon) + 180.0) % 360.0) - 180.0)
        rho = (R_EARTH * self.F_proj) / (np.tan(0.25 * np.pi + 0.5 * phi) ** self.n_cone)
        theta = self.n_cone * dlam
        x = rho * np.sin(theta)
        y = self.rho0 - rho * np.cos(theta)
        ti = np.rint(x / DX + self.ic + HALO).astype(np.int32)
        tj = np.rint(y / DY + self.jc + HALO).astype(np.int32)
        return ti, tj


def build_copernicus_static(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    workers: int = 24,
    sigma_pre: float = 0.65,
    smooth_passes: int = 2,
    dem_res: int = 90,
):
    t0 = time.perf_counter()
    regional_root = Path(__file__).resolve().parent.parent
    static_dir = regional_root / "data" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    static_path = static_dir / STATIC_FILENAME
    src_dir = Path(__file__).resolve().parent

    has_icon_ref = False
    zs_icon = np.zeros((NY_STRIDE, NX_STRIDE), dtype=np.float32)
    fr_icon = np.zeros((NY_STRIDE, NX_STRIDE), dtype=np.float32)

    if PROFILE == "ce2km" and os.environ.get("CZNM_CUSTOM_DOMAIN", "").strip() != "1":
        backup_path = static_dir / "static_processed_icon_backup.npz"
        if not static_path.exists():
            raise FileNotFoundError(f"Expected existing {static_path} for grid metrics & ICON-EU fallback.")
        if not backup_path.exists():
            shutil.copy2(static_path, backup_path)
            print(f"Backed up ICON-EU static file -> {backup_path}")
        else:
            print(f"Using existing ICON-EU backup reference: {backup_path}")
        with np.load(backup_path) as ref:
            lat = np.ascontiguousarray(ref["lat"], dtype=np.float32)
            lon = np.ascontiguousarray(ref["lon"], dtype=np.float32)
            msft = np.ascontiguousarray(ref["msft"], dtype=np.float32)
            zs_icon = np.ascontiguousarray(ref["zs"], dtype=np.float32).reshape((NY_STRIDE, NX_STRIDE))
            fr_icon = np.ascontiguousarray(ref["fr_land"], dtype=np.float32).reshape((NY_STRIDE, NX_STRIDE))
        has_icon_ref = True
    else:
        print(f"Computing Lambert Conformal metrics on GPU for profile '{PROFILE}' ({NX}x{NY}x{NZ}, dx={DX:.0f}m)...")
        nvrtc_lam = ("-std=c++17", f"-I{src_dir}", *NVRTC_DEFINES)
        with open(src_dir / "grid_lambert.cu", "r", encoding="utf-8") as f:
            mod_lam = cp.RawModule(code=f.read(), options=nvrtc_lam)
        k_lam = mod_lam.get_function("compute_lambert_metrics")
        d_lat = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_lon = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_msft = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_msfu = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_msfv = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_fc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_cosa = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_sina = cp.zeros(TOTAL_2D, dtype=cp.float32)
        th2 = (16, 16)
        bl2 = ((NX_STRIDE + 15) // 16, (NY_STRIDE + 15) // 16)
        k_lam(
            bl2, th2,
            (
                d_lat, d_lon, d_msft, d_msfu, d_msfv, d_fc, d_cosa, d_sina,
                np.float32(np.deg2rad(REF_LAT)), np.float32(np.deg2rad(REF_LON)),
                np.float32(np.deg2rad(TRUELAT1)), np.float32(np.deg2rad(TRUELAT2)),
                np.float32(np.deg2rad(STAND_LON)), np.float32(DX), np.float32(DY),
                np.float32(R_EARTH), np.float32(OMEGA),
            ),
        )
        cp.cuda.Stream.null.synchronize()
        lat = np.ascontiguousarray(cp.asnumpy(d_lat), dtype=np.float32)
        lon = np.ascontiguousarray(cp.asnumpy(d_lon), dtype=np.float32)
        msft = np.ascontiguousarray(cp.asnumpy(d_msft), dtype=np.float32)

    lat_min = int(np.floor(float(lat.min())))
    lat_max = int(np.floor(float(lat.max())))
    lon_min = int(np.floor(float(lon.min())))
    lon_max = int(np.floor(float(lon.max())))

    # Verify projector matches grid_lambert.cu to sub-pixel precision
    proj = LambertProjector()
    ti_chk, tj_chk = proj.latlon_to_grid_ij(lat, lon)
    ti_exp = np.tile(np.arange(NX_STRIDE, dtype=np.int32), NY_STRIDE)
    tj_exp = np.repeat(np.arange(NY_STRIDE, dtype=np.int32), NX_STRIDE)
    max_err = max(int(np.max(np.abs(ti_chk - ti_exp))), int(np.max(np.abs(tj_chk - tj_exp))))
    print(f"Lambert forward-projection self-check max index error = {max_err} cells")
    if max_err > 0:
        raise RuntimeError(f"Lambert projection mismatch (max_err={max_err})")

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep only 1x1 deg tiles that actually intersect the curved Lambert polygon
    tile_coords = []
    samp = np.linspace(0.0, 1.0, 5)
    s_lo, s_la = np.meshgrid(samp, samp)
    for la in range(lat_min, lat_max + 1):
        for lo in range(lon_min, lon_max + 1):
            ti_s, tj_s = proj.latlon_to_grid_ij(la + s_la, lo + s_lo)
            if np.any((ti_s >= -1) & (ti_s <= NX_STRIDE) & (tj_s >= -1) & (tj_s <= NY_STRIDE)):
                tile_coords.append((la, lo))
    print(
        f"Fetching Copernicus DEM GLO-{dem_res} tiles: N{lat_min:02d}..N{lat_max:02d} x "
        f"{lon_min}..{lon_max} ({len(tile_coords)} overlapping tiles) -> {cache_dir}"
    )

    tif_paths = []
    n_dl = n_cached = n_ocean = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_tile, la, lo, cache_dir, 30, dem_res): (la, lo) for (la, lo) in tile_coords}
        for done_i, fut in enumerate(as_completed(futs), 1):
            status, p = fut.result()
            if status == "downloaded":
                n_dl += 1
                tif_paths.append(p)
            elif status == "cached":
                n_cached += 1
                tif_paths.append(p)
            elif status == "ocean":
                n_ocean += 1
            if done_i % 60 == 0 or done_i == len(tile_coords):
                print(
                    f"  [{done_i:3d}/{len(tile_coords)}] downloaded={n_dl}, cached={n_cached}, "
                    f"ocean={n_ocean} ({time.perf_counter() - t0:.1f}s)"
                )

    tif_paths.sort()
    print(f"Area-averaging {len(tif_paths)} Copernicus {dem_res}m GeoTIFF tiles onto {DX:.0f}m Lambert grid...")
    t_agg = time.perf_counter()

    sum_h = np.zeros(TOTAL_2D, dtype=np.float64)
    sum_h2 = np.zeros(TOTAL_2D, dtype=np.float64)
    cnt_tot = np.zeros(TOTAL_2D, dtype=np.int64)
    cnt_nonzero = np.zeros(TOTAL_2D, dtype=np.int64)

    for idx_t, tif_path in enumerate(tif_paths, 1):
        dem_stride = 4 if DX >= 8000.0 else 1
        with rasterio.open(tif_path) as src:
            dem = src.read(1)[::dem_stride, ::dem_stride].astype(np.float64)
            nodata = src.nodata
            nrows, ncols = dem.shape
            tr = src.transform
            if DX <= 120.0:
                # Direct inverse bilinear sampling when model grid <= 120m (prevents 30m bin-empty 0m pits!)
                fx = (lon.astype(np.float64) - tr.c) / (tr.a * dem_stride) - 0.5
                fy = (lat.astype(np.float64) - tr.f) / (tr.e * dem_stride) - 0.5
                in_tile = (fx >= -0.5) & (fx <= ncols - 0.5) & (fy >= -0.5) & (fy <= nrows - 0.5)
                if np.any(in_tile):
                    idx_in = np.nonzero(in_tile)[0]
                    fxc = np.clip(fx[idx_in], 0.0, ncols - 1.0001)
                    fyc = np.clip(fy[idx_in], 0.0, nrows - 1.0001)
                    c0 = np.floor(fxc).astype(np.int32)
                    r0 = np.floor(fyc).astype(np.int32)
                    c1 = np.minimum(c0 + 1, ncols - 1)
                    r1 = np.minimum(r0 + 1, nrows - 1)
                    tx = fxc - c0
                    ty = fyc - r0
                    v00 = dem[r0, c0]
                    v10 = dem[r0, c1]
                    v01 = dem[r1, c0]
                    v11 = dem[r1, c1]
                    ok = np.isfinite(v00) & np.isfinite(v10) & np.isfinite(v01) & np.isfinite(v11)
                    if nodata is not None:
                        ok &= (v00 != nodata) & (v10 != nodata) & (v01 != nodata) & (v11 != nodata)
                    if np.any(ok):
                        idx_ok = idx_in[ok]
                        val = ((1.0 - tx[ok]) * (1.0 - ty[ok]) * v00[ok]
                               + tx[ok] * (1.0 - ty[ok]) * v10[ok]
                               + (1.0 - tx[ok]) * ty[ok] * v01[ok]
                               + tx[ok] * ty[ok] * v11[ok])
                        val = np.clip(val, -450.0, 8900.0)
                        sum_h[idx_ok] += val
                        sum_h2[idx_ok] += val * val
                        cnt_tot[idx_ok] += 1
                        cnt_nonzero[idx_ok] += (np.abs(val) > 0.01).astype(np.int64)
                if idx_t % 80 == 0 or idx_t == len(tif_paths):
                    print(f"  Interpolated {idx_t:3d}/{len(tif_paths)} tiles ({time.perf_counter() - t_agg:.1f}s)")
                continue
            # Pixel center coordinates in EPSG:4326
            lons_1d = tr.c + (np.arange(ncols, dtype=np.float64) * dem_stride + 0.5) * tr.a
            lats_1d = tr.f + (np.arange(nrows, dtype=np.float64) * dem_stride + 0.5) * tr.e

        lon2d, lat2d = np.meshgrid(lons_1d, lats_1d)
        ti, tj = proj.latlon_to_grid_ij(lat2d, lon2d)
        valid = (ti >= 0) & (ti < NX_STRIDE) & (tj >= 0) & (tj < NY_STRIDE) & np.isfinite(dem)
        if nodata is not None:
            valid &= (dem != nodata)
        if not np.any(valid):
            continue

        flat_idx = (tj[valid].astype(np.int64) * NX_STRIDE + ti[valid].astype(np.int64))
        vals = dem[valid]
        # Guard against extreme fill values (global elevation range: Dead Sea -430 m .. Everest 8849 m)
        vals = np.clip(vals, -450.0, 8900.0)
        nz_mask = (np.abs(vals) > 0.01).astype(np.int64)

        sum_h += np.bincount(flat_idx, weights=vals, minlength=TOTAL_2D)
        sum_h2 += np.bincount(flat_idx, weights=vals * vals, minlength=TOTAL_2D)
        cnt_tot += np.bincount(flat_idx, minlength=TOTAL_2D)
        cnt_nonzero += np.bincount(flat_idx, weights=nz_mask, minlength=TOTAL_2D).astype(np.int64)

        if idx_t % 80 == 0 or idx_t == len(tif_paths):
            print(f"  Aggregated {idx_t:3d}/{len(tif_paths)} tiles ({time.perf_counter() - t_agg:.1f}s)")

    # Compute raw 2.0 km area-averaged elevation and subgrid standard deviation
    has_data = cnt_tot > 0
    zs_raw = np.zeros(TOTAL_2D, dtype=np.float64)
    sigma_h = np.zeros(TOTAL_2D, dtype=np.float64)
    f_cop_land = np.zeros(TOTAL_2D, dtype=np.float64)

    zs_raw[has_data] = sum_h[has_data] / cnt_tot[has_data]
    var_h = np.zeros(TOTAL_2D, dtype=np.float64)
    var_h[has_data] = np.maximum(sum_h2[has_data] / cnt_tot[has_data] - zs_raw[has_data] ** 2, 0.0)
    sigma_h[has_data] = np.sqrt(var_h[has_data])
    f_cop_land[has_data] = cnt_nonzero[has_data] / cnt_tot[has_data]

    zs_raw_2d = zs_raw.reshape((NY_STRIDE, NX_STRIDE))
    sigma_h_2d = sigma_h.reshape((NY_STRIDE, NX_STRIDE))
    f_cop_2d = f_cop_land.reshape((NY_STRIDE, NX_STRIDE))
    has_data_2d = has_data.reshape((NY_STRIDE, NX_STRIDE))

    # High-resolution land-sea mask fusion:
    # - Open ocean (missing ocean tiles or ICON sea with zero Copernicus relief): 0.0
    # - Large inland lakes/estuaries (e.g. IJsselmeer, Bodensee, Balaton) where ICON marks water
    #   and Copernicus terrain is flat (sigma_h < 1.0 m): keep ICON water
    # - Coastal transition zone (0.01 < fr_icon < 0.99 or within coastal band): use crisp 90m Copernicus
    # - Interior land (fr_icon >= 0.90 and elevated): keep land (1.0) even if a tiny flat patch sits at 0.0 m
    fr_new = f_cop_2d.copy()
    if has_icon_ref:
        is_icon_water_flat = (fr_icon < 0.15) & (sigma_h_2d < 1.0) & (np.abs(zs_raw_2d) < 420.0)
        fr_new = np.where(is_icon_water_flat, np.minimum(fr_new, fr_icon), fr_new)
        is_interior_land = (fr_icon > 0.92) & (zs_icon > 2.0)
        fr_new = np.where(is_interior_land, np.maximum(fr_new, fr_icon), fr_new)
    fr_new = np.where(has_data_2d, np.clip(fr_new, 0.0, 1.0), 0.0).astype(np.float32)

    # Zero open-ocean elevation so sea level is exact 0.0 m
    zs_work = np.where(fr_new < 0.05, 0.0, zs_raw_2d).astype(np.float32)

    # Gentle pre-smoothing to suppress unresolvable 2*dx cliffs
    if sigma_pre > 0.0:
        zs_work = gaussian_filter(zs_work, sigma=sigma_pre, mode="nearest").astype(np.float32)
        zs_work = np.where(fr_new < 0.02, 0.0, zs_work).astype(np.float32)

    # Smoothly blend outermost 6 cells into ICON-EU terrain only on ce2km
    if has_icon_ref:
        jj, ii = np.meshgrid(np.arange(NY_STRIDE), np.arange(NX_STRIDE), indexing="ij")
        dist_edge = np.minimum(
            np.minimum(ii, NX_STRIDE - 1 - ii),
            np.minimum(jj, NY_STRIDE - 1 - jj),
        ).astype(np.float32)
        w_rim = np.clip((dist_edge - 2.0) / 6.0, 0.0, 1.0)
        zs_work = (w_rim * zs_work + (1.0 - w_rim) * zs_icon).astype(np.float32)
        fr_new = (w_rim * fr_new + (1.0 - w_rim) * fr_icon).astype(np.float32)

    # Run grid_static.cu on GPU for Shuman anti-aliasing, 4th-order slopes, z0, and 3D hybrid heights
    nvrtc_opts = ("-std=c++17", f"-I{src_dir}", *NVRTC_DEFINES)
    with open(src_dir / "grid_static.cu", "r", encoding="utf-8") as f:
        mod = cp.RawModule(code=f.read(), options=nvrtc_opts)
    k_filter = mod.get_function("kernel_filter_terrain_step")
    k_derivs = mod.get_function("kernel_compute_terrain_derivatives")
    k_sleve  = mod.get_function("kernel_compute_3d_sleve_heights")

    threads_2d = (16, 16)
    blocks_2d = (
        (NX_STRIDE + threads_2d[0] - 1) // threads_2d[0],
        (NY_STRIDE + threads_2d[1] - 1) // threads_2d[1],
    )

    d_zs = cp.asarray(zs_work.reshape(TOTAL_2D), dtype=cp.float32)
    d_zs_tmp = cp.zeros(TOTAL_2D, dtype=cp.float32)
    for _ in range(smooth_passes):
        k_filter(blocks_2d, threads_2d, (d_zs, d_zs_tmp, np.float32(0.50)))
        k_filter(blocks_2d, threads_2d, (d_zs_tmp, d_zs, np.float32(-0.52)))

    # Keep open ocean cleanly at 0.0 m after Shuman desmoothing
    d_frland = cp.asarray(fr_new.reshape(TOTAL_2D), dtype=cp.float32)
    d_zs = cp.where(d_frland < 0.02, cp.float32(0.0), d_zs)

    d_msft = cp.asarray(msft.reshape(TOTAL_2D), dtype=cp.float32)
    d_phis = cp.zeros(TOTAL_2D, dtype=cp.float32)
    d_dzs_dx = cp.zeros(TOTAL_2D, dtype=cp.float32)
    d_dzs_dy = cp.zeros(TOTAL_2D, dtype=cp.float32)
    d_z0 = cp.zeros(TOTAL_2D, dtype=cp.float32)

    k_derivs(
        blocks_2d, threads_2d,
        (d_zs, d_frland, d_msft, d_phis, d_dzs_dx, d_dzs_dy, d_z0, np.float32(DX), np.float32(DY))
    )

    # Blend Copernicus 90m subgrid orographic roughness into fallback z0 cleanly (capped <= 1.2 m)
    d_sigma_h = cp.asarray(sigma_h_2d.reshape(TOTAL_2D), dtype=cp.float32)
    d_z0_oro = cp.minimum(cp.float32(0.0020) * d_sigma_h, cp.float32(0.65))
    d_z0 = cp.where(d_frland >= 0.5, cp.minimum(d_z0 + d_z0_oro, cp.float32(1.20)), d_z0)

    # Two-scale SLEVE coordinate (Schar et al. 2002): s1=12 km synoptic, s2=2.5 km fine ridges
    zs_2d_filt = cp.asnumpy(d_zs).reshape((NY_STRIDE, NX_STRIDE))
    sigma_syn = float(np.clip(30000.0 / max(float(DX), 100.0), 2.5, 40.0))
    zs_smooth_2d = gaussian_filter(np.maximum(zs_2d_filt, 0.0), sigma=sigma_syn, mode="nearest").astype(np.float32)
    zs_smooth_2d = np.where(fr_new < 0.02, 0.0, zs_smooth_2d).astype(np.float32)
    d_zs_smooth = cp.asarray(zs_smooth_2d.reshape(TOTAL_2D), dtype=cp.float32)

    vcoord = VerticalCoordinate(p_top=P_TOP, p_sfc_ref=P_REF)
    d_znw = cp.asarray(vcoord.znw, dtype=cp.float32)
    d_zref_w = cp.asarray(vcoord.z_ref_interfaces, dtype=cp.float32)
    d_z3d_w = cp.zeros(TOTAL_3D, dtype=cp.float32)
    d_z3d_mid = cp.zeros((NZ - 1) * TOTAL_2D, dtype=cp.float32)
    d_dz3d = cp.zeros((NZ - 1) * TOTAL_2D, dtype=cp.float32)
    s2_eff = max(2500.0, 2.0 * float(DX))
    k_sleve(
        blocks_2d, threads_2d,
        (d_zs, d_zs_smooth, d_znw, d_zref_w, d_z3d_w, d_z3d_mid, d_dz3d, np.float32(12000.0), np.float32(s2_eff))
    )
    cp.cuda.Stream.null.synchronize()

    zs_out = cp.asnumpy(d_zs).astype(np.float32)
    dzs_dx_out = cp.asnumpy(d_dzs_dx).astype(np.float32)
    dzs_dy_out = cp.asnumpy(d_dzs_dy).astype(np.float32)
    z0_out = cp.asnumpy(d_z0).astype(np.float32)
    fr_out = cp.asnumpy(d_frland).astype(np.float32)
    z3d_w_out = cp.asnumpy(d_z3d_w).astype(np.float32)
    sigma_h_out = sigma_h_2d.reshape(TOTAL_2D).astype(np.float32)

    # Sanity checks
    for name, arr in (
        ("zs", zs_out), ("dzs_dx", dzs_dx_out), ("dzs_dy", dzs_dy_out),
        ("fr_land", fr_out), ("z0", z0_out), ("z_3d_w", z3d_w_out)
    ):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in {name}!")

    # Diagnostics vs ICON-EU
    diff_zs = zs_out.reshape((NY_STRIDE, NX_STRIDE)) - zs_icon
    print("\n=== Copernicus DEM GLO-90 vs ICON-EU 6.5km Terrain Summary ===")
    print(f"  zs [m]       : min={zs_out.min():.2f}, max={zs_out.max():.2f} (ICON: [{zs_icon.min():.2f}, {zs_icon.max():.2f}])")
    print(f"  dzs_dx       : [{dzs_dx_out.min():.4f}, {dzs_dx_out.max():.4f}] (p99.9={np.percentile(np.abs(dzs_dx_out), 99.9):.4f})")
    print(f"  dzs_dy       : [{dzs_dy_out.min():.4f}, {dzs_dy_out.max():.4f}] (p99.9={np.percentile(np.abs(dzs_dy_out), 99.9):.4f})")
    print(f"  |zs - ICON|  : mean={np.mean(np.abs(diff_zs)):.2f} m, p99={np.percentile(np.abs(diff_zs), 99):.1f} m, max={np.max(np.abs(diff_zs)):.1f} m")
    print(f"  sigma_h [m]  : mean={sigma_h_out.mean():.2f}, p99={np.percentile(sigma_h_out, 99):.1f}, max={sigma_h_out.max():.1f}")
    print(f"  fr_land frac : {float(np.mean(fr_out >= 0.5)):.4f} (ICON: {float(np.mean(fr_icon >= 0.5)):.4f})")
    print(f"  z0 [m]       : [{z0_out.min():.4f}, {z0_out.max():.4f}]")
    print(f"  z_3d_w [m]   : [{z3d_w_out.min():.2f}, {z3d_w_out.max():.2f}]")

    # Sample real 2D ocean bathymetry depth [m] from NOAA ETOPO1 if available (Phase 3A shelf-aware OML)
    bathy_out = None
    try:
        from src.phys.ocean_oml import sample_etopo1_bathymetry
        bathy_out = sample_etopo1_bathymetry(lat, lon, fr_out)
        if bathy_out is not None and np.any(fr_out < 0.5):
            w_b = bathy_out[fr_out < 0.5]
            print(f"  bathy_h [m]  : min={w_b.min():.1f}, median={np.median(w_b):.1f}, max={w_b.max():.1f} (ETOPO1)")
    except Exception as exc:
        print(f"  [Warning] ETOPO1 bathymetry sampling skipped: {exc}")

    # Save atomically
    tmp_out = static_dir / f"{Path(STATIC_FILENAME).stem}_cop90_tmp.npz"
    save_kw = dict(
        z_3d_w=z3d_w_out,
        dzs_dx=dzs_dx_out,
        dzs_dy=dzs_dy_out,
        zs=zs_out,
        fr_land=fr_out,
        z0=z0_out,
        lat=lat,
        lon=lon,
        msft=msft,
        sigma_h=sigma_h_out,
    )
    if bathy_out is not None:
        save_kw["bathy_h"] = bathy_out
    np.savez(tmp_out, **save_kw)
    tmp_out.replace(static_path)
    print(f"\nSaved Copernicus GLO-{dem_res} static terrain -> {static_path} ({static_path.stat().st_size / (1024**2):.1f} MB, total {time.perf_counter() - t0:.1f}s)")


def main():
    p = argparse.ArgumentParser(description="Build CZ-NM static terrain from Copernicus DEM GLO-30 (30m) or GLO-90 (90m).")
    p.add_argument("--dem-res", type=int, choices=[30, 90], default=None, help="DEM resolution in meters (default: auto -> 30m for DX<=1000m, 90m otherwise)")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--sigma-pre", type=float, default=0.65)
    p.add_argument("--smooth-passes", type=int, default=2)
    args = p.parse_args()
    dem_res = int(args.dem_res) if args.dem_res is not None else (30 if DX <= 1000.0 else 90)
    cache_dir = args.cache_dir if args.cache_dir is not None else (DEFAULT_CACHE_DIR_30 if dem_res == 30 else DEFAULT_CACHE_DIR)
    build_copernicus_static(
        cache_dir=cache_dir,
        workers=args.workers,
        sigma_pre=args.sigma_pre,
        smooth_passes=args.smooth_passes,
        dem_res=dem_res,
    )


if __name__ == "__main__":
    main()
