"""
tools/ingest_ocean_analysis.py - Live 3D Subsurface Ocean Analysis & Monthly WOA23 Ingestor for CZ-NM
Downloads and remaps real-time operational 3D ocean subsurface state onto the CZ-NM cubed-sphere L44 grid:
  1. Primary (--source auto / cdas): Live NOAA NCEP CDAS/GODAS (CFSv2 MOM4 40-level 3D ocean assimilation,
     5..4478 m, ~9.7 MB GRIB2 via NOMADS) providing live 3D Potential Temperature, 3D Salinity,
     Sea Ice Concentration, and real Sea Ice Floe Thickness (ICETK) — capturing live ENSO subsurface
     Kelvin waves, seasonal MLD, barrier layers, and marine heatwaves on Day 0!
  2. Fallback (--source woa23_monthly): Direct NOAA NCEI WOA23 12-month climatology (57 levels 0..1500 m,
     linearly interpolated to exact calendar DOY, smoothly blended into annual WOA23 below 1500 m).

Usage:
    python tools/ingest_ocean_analysis.py --ncube 320
    python tools/ingest_ocean_analysis.py --ncube 160 --date 20261209 --cycle 00
    python tools/ingest_ocean_analysis.py --ncube 160 --source woa23_monthly --date 20260715
"""

from __future__ import annotations

import os
import re
import sys
import argparse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import netCDF4

sys.path.insert(0, os.path.abspath("."))
from tools.build_ocean_grid import extrapolate_level, seawater_density, insitu_to_potential_temp

HALO = 3

# Direct NOAA NCEI HTTP mirror (faster than THREDDS) for WOA23 monthly climatology
WOA23_HTTP_BASE = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA"
NOMADS_CFS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/cfs/prod"


def _download_cdas_ocean_grib(target_date: str | None, target_cycle: str | None, cache_dir: str) -> tuple[str, str, str]:
    """
    Downloads the matching (or latest available within 72h) NOAA NCEP CDAS 40-level 3D ocean GRIB2
    file (cdas1.t{HH}z.ocngrbf01.grib2, ~9.7 MB). Returns (local_path, date_str, cycle_str).
    """
    os.makedirs(cache_dir, exist_ok=True)
    candidates: list[tuple[str, str]] = []

    if target_date:
        dt0 = datetime.strptime(target_date, "%Y%m%d").replace(tzinfo=timezone.utc)
        cyc0 = int(target_cycle) if target_cycle is not None else 0
        # Snap cycle to nearest CDAS synoptic hour (00, 06, 12, 18)
        cyc0 = (cyc0 // 6) * 6
        dt0 = dt0.replace(hour=cyc0)
        for back_h in range(0, 78, 6):
            dt = dt0 - timedelta(hours=back_h)
            candidates.append((dt.strftime("%Y%m%d"), f"{dt.hour:02d}"))
    else:
        # Auto-discover latest directory from NOMADS
        try:
            req = urllib.request.Request(f"{NOMADS_CFS_BASE}/", headers={"User-Agent": "CZ-NM/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                html = r.read().decode("utf-8", "ignore")
            dirs = sorted(set(re.findall(r"cdas\.(\d{8})/", html)))
            for d_str in reversed(dirs[-3:]):
                for cyc in ("18", "12", "06", "00"):
                    candidates.append((d_str, cyc))
        except Exception as e:
            print(f"  [CDAS] Directory listing failed ({e}); probing UTC clock fallback...")
            now = datetime.now(timezone.utc)
            base_h = (now.hour // 6) * 6
            dt0 = now.replace(hour=base_h, minute=0, second=0, microsecond=0)
            for back_h in range(0, 78, 6):
                dt = dt0 - timedelta(hours=back_h)
                candidates.append((dt.strftime("%Y%m%d"), f"{dt.hour:02d}"))

    for d_str, cyc in candidates:
        fname = f"cdas1.t{cyc}z.ocngrbf01.grib2"
        local_path = os.path.join(cache_dir, f"cdas_{d_str}_{cyc}z_ocn.grib2")
        if os.path.exists(local_path) and os.path.getsize(local_path) > 5_000_000:
            print(f"  [CDAS] Using cached 3D ocean analysis: {local_path} ({os.path.getsize(local_path)/1e6:.2f} MB)")
            return local_path, d_str, cyc

        url = f"{NOMADS_CFS_BASE}/cdas.{d_str}/{fname}"
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CZ-NM/1.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                if r.status != 200:
                    continue
            print(f"  [CDAS] Downloading live 40-level 3D ocean analysis: {url}")
            tmp_path = local_path + ".tmp"
            req_get = urllib.request.Request(url, headers={"User-Agent": "CZ-NM/1.0"})
            with urllib.request.urlopen(req_get, timeout=60) as r, open(tmp_path, "wb") as fout:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fout.write(chunk)
            if os.path.getsize(tmp_path) > 5_000_000:
                os.replace(tmp_path, local_path)
                print(f"  [CDAS] Saved {local_path} ({os.path.getsize(local_path)/1e6:.2f} MB)")
                return local_path, d_str, cyc
            os.remove(tmp_path)
        except Exception:
            continue

    raise RuntimeError("Could not find/download a valid NOAA NCEP CDAS 3D ocean GRIB2 file within 72h.")


def _decode_cdas_grib(grib_path: str):
    """
    Decodes 40-level potential temperature (degC), salinity (psu), sea-ice concentration (0..1),
    sea-ice floe thickness (m), and SSH (m) from NOAA CDAS ocngrbf01.grib2 via eccodes.
    Returns fields oriented South->North (lat ascending -90..+90) and lon 0..359.
    """
    import eccodes

    t_by_depth: dict[float, np.ndarray] = {}
    s_by_depth: dict[float, np.ndarray] = {}
    ice_conc = None
    ice_floe_h = None
    ice_snow_h = None
    ssh_2d = None
    lats = None
    lons = None

    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = eccodes.codes_get(gid, "shortName")
                tol = eccodes.codes_get(gid, "typeOfLevel")
                lev = float(eccodes.codes_get(gid, "level"))
                if sn in ("avg_pt", "pot", "s", "salty", "avg_ci", "icec", "avg_sithick", "icetk", "sde", "snod", "avg_sde", "sd", "sshg"):
                    ni = int(eccodes.codes_get(gid, "Ni"))
                    nj = int(eccodes.codes_get(gid, "Nj"))
                    miss = float(eccodes.codes_get(gid, "missingValue"))
                    vals = eccodes.codes_get_values(gid).reshape((nj, ni)).astype(np.float32)
                    vals = np.where((vals == miss) | (~np.isfinite(vals)) | (np.abs(vals) > 1e15), np.nan, vals)
                    if lats is None:
                        lats = eccodes.codes_get_array(gid, "distinctLatitudes").astype(np.float32)
                        lons = eccodes.codes_get_array(gid, "distinctLongitudes").astype(np.float32)
                    if lats[0] > lats[-1]:
                        vals = vals[::-1, :]

                    if sn in ("avg_pt", "pot") and tol == "depthBelowSea":
                        # Convert K -> degC if in Kelvin
                        v_med = float(np.nanmedian(vals))
                        t_c = (vals - 273.15) if v_med > 100.0 else vals
                        t_by_depth[lev] = t_c.astype(np.float32)
                    elif sn in ("s", "salty") and tol == "depthBelowSea":
                        # Convert kg/kg -> psu (*1000) if in kg/kg
                        v_med = float(np.nanmedian(vals))
                        s_psu = (vals * 1000.0) if v_med < 1.0 else vals
                        s_by_depth[lev] = s_psu.astype(np.float32)
                    elif sn in ("avg_ci", "icec"):
                        ice_conc = np.clip(np.nan_to_num(vals, nan=0.0), 0.0, 1.0).astype(np.float32)
                    elif sn in ("avg_sithick", "icetk"):
                        ice_floe_h = np.clip(np.nan_to_num(vals, nan=0.0), 0.0, 8.0).astype(np.float32)
                    elif sn in ("sde", "snod", "avg_sde", "sd"):
                        ice_snow_h = np.clip(np.nan_to_num(vals, nan=0.0), 0.0, 2.0).astype(np.float32)
                    elif sn == "sshg":
                        ssh_2d = vals.astype(np.float32)
            finally:
                eccodes.codes_release(gid)

    if lats is None or len(t_by_depth) < 10 or len(s_by_depth) < 10:
        raise RuntimeError(f"CDAS GRIB2 {grib_path} missing 3D ocean temperature/salinity levels!")

    if lats[0] > lats[-1]:
        lats = lats[::-1].copy()

    common_depths = sorted(set(t_by_depth.keys()) & set(s_by_depth.keys()))
    depth_src = np.array(common_depths, dtype=np.float32)
    t_3d = np.stack([t_by_depth[z] for z in common_depths], axis=0)
    s_3d = np.stack([s_by_depth[z] for z in common_depths], axis=0)

    return depth_src, lats, lons, t_3d, s_3d, ice_conc, ice_floe_h, ice_snow_h, ssh_2d


def _load_woa23_monthly_pair(doy: float, cache_dir: str):
    """
    Loads and DOY-interpolates NOAA WOA23 monthly 3D climatology (57 levels 0..1500m)
    from the fast NCEI HTTP mirror, returning (depth_src, lats, lons, t_3d, s_3d).
    """
    os.makedirs(cache_dir, exist_ok=True)
    # Month centers in DOY (1..365)
    m_centers = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5], dtype=np.float64)
    d = float(doy) % 365.0
    if d < m_centers[0]:
        m0, m1 = 12, 1
        c0, c1 = m_centers[11] - 365.0, m_centers[0]
    elif d >= m_centers[11]:
        m0, m1 = 12, 1
        c0, c1 = m_centers[11], m_centers[0] + 365.0
    else:
        idx = int(np.searchsorted(m_centers, d, side="right") - 1)
        m0, m1 = idx + 1, idx + 2
        c0, c1 = m_centers[idx], m_centers[idx + 1]
    w1 = float(np.clip((d - c0) / max(c1 - c0, 1.0), 0.0, 1.0))
    w0 = 1.0 - w1
    print(f"  [WOA23 Monthly] DOY {doy:.1f}: blending Month {m0:02d} (w={w0:.2f}) -> Month {m1:02d} (w={w1:.2f})")

    def _fetch_month(mm: int):
        tp = os.path.join(cache_dir, f"woa23_decav_t{mm:02d}_01.nc")
        sp = os.path.join(cache_dir, f"woa23_decav_s{mm:02d}_01.nc")
        for path, var_dir, prefix in (
            (tp, "temperature", f"woa23_decav_t{mm:02d}_01.nc"),
            (sp, "salinity", f"woa23_decav_s{mm:02d}_01.nc"),
        ):
            if not os.path.exists(path):
                url = f"{WOA23_HTTP_BASE}/{var_dir}/netcdf/decav/1.00/{prefix}"
                print(f"  [WOA23 Monthly] Downloading {url}...")
                tmp = path + ".tmp"
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, path)
        with netCDF4.Dataset(tp, "r") as nct, netCDF4.Dataset(sp, "r") as ncs:
            depth = nct.variables["depth"][:].astype(np.float32)
            lats = nct.variables["lat"][:].astype(np.float32)
            lons = nct.variables["lon"][:].astype(np.float32)
            tv = nct.variables["t_an"][0]
            sv = ncs.variables["s_an"][0]
            td = np.where(~tv.mask, tv.data, np.nan).astype(np.float32) if hasattr(tv, "mask") else tv.astype(np.float32)
            sd = np.where(~sv.mask, sv.data, np.nan).astype(np.float32) if hasattr(sv, "mask") else sv.astype(np.float32)
        return depth, lats, lons, td, sd

    dep0, lats, lons, t0, s0 = _fetch_month(m0)
    if m0 == m1 or w1 < 1e-4:
        return dep0, lats, lons, t0, s0
    _, _, _, t1, s1 = _fetch_month(m1)
    t_blend = np.where(np.isfinite(t0) & np.isfinite(t1), w0 * t0 + w1 * t1, np.where(np.isfinite(t0), t0, t1)).astype(np.float32)
    s_blend = np.where(np.isfinite(s0) & np.isfinite(s1), w0 * s0 + w1 * s1, np.where(np.isfinite(s0), s0, s1)).astype(np.float32)
    return dep0, lats, lons, t_blend, s_blend


def _remap_latlon_to_cube(field_2d: np.ndarray, lat_src: np.ndarray, lon_src: np.ndarray,
                          lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Periodic-longitude bilinear interpolation from regular lat/lon raster onto cubed-sphere."""
    lat_min = float(lat_src[0])
    dlat = float(lat_src[1] - lat_src[0])
    lon_min = float(lon_src[0])
    dlon = float(lon_src[1] - lon_src[0])
    nlat, nlon = len(lat_src), len(lon_src)

    fi = np.clip((lat_deg - lat_min) / dlat, 0.0, nlat - 1.0001)
    fj = np.mod((lon_deg - lon_min) / dlon, float(nlon))
    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.minimum(i0 + 1, nlat - 1)
    j1 = (j0 + 1) % nlon
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    return (
        (1.0 - wx) * (1.0 - wy) * field_2d[i0, j0]
        + wx * (1.0 - wy) * field_2d[i0, j1]
        + (1.0 - wx) * wy * field_2d[i1, j0]
        + wx * wy * field_2d[i1, j1]
    ).astype(np.float32)


def ingest_ocean_analysis(
    n_cube: int = 160,
    source: str = "auto",
    date_str: str | None = None,
    cycle_str: str | None = None,
    ocean_grid_path: str | None = None,
    grid_bin_path: str | None = None,
    out_path: str | None = None,
    cache_dir: str = "output/analysis_cache",
) -> str:
    n_stride = n_cube + 2 * HALO
    total_2d = 6 * n_stride * n_stride
    ocean_grid_path = ocean_grid_path or f"output/ocean_grid_c{n_cube}.npz"
    grid_bin_path = grid_bin_path or f"grid_c{n_cube}.bin"
    out_path = out_path or f"output/ocean_analysis_c{n_cube}.npz"

    if not os.path.exists(ocean_grid_path):
        raise FileNotFoundError(f"Missing ocean grid archive: {ocean_grid_path}")
    if not os.path.exists(grid_bin_path):
        raise FileNotFoundError(f"Missing cubed-sphere grid binary: {grid_bin_path}")

    print("=" * 72)
    print(f"=== CZ-NM 3D Subsurface Ocean Analysis Ingestion (C{n_cube}, source={source}) ===")
    print("=" * 72)

    # 1. Load target L44 vertical grid & WOA23 deep-abyss baseline
    og = np.load(ocean_grid_path)
    z_r = og["z_r"].astype(np.float32)
    nz_ocn = int(z_r.shape[0])
    t_woa_base = og["temp_init"].astype(np.float32)
    s_woa_base = og["salt_init"].astype(np.float32)
    ocean_mask = og["ocean_mask"].astype(np.float32)
    eos_ver = str(og["eos_version"]) if "eos_version" in og else "legacy_unesco_insitu"
    if eos_ver != "jm95_theta":
        # Legacy ocean_grid_*.npz stored WOA23 in-situ temperature; convert abyssal baseline to theta on the fly
        t_woa_base = insitu_to_potential_temp(s_woa_base, t_woa_base, z_r[:, None, None, None])
        print(f"  [EOS Upgrade] Converted legacy '{eos_ver}' WOA baseline to JM95 potential temperature theta.")

    grid_raw = np.fromfile(grid_bin_path, dtype=np.float32)
    lon_deg = np.degrees(grid_raw[0:total_2d].reshape(6, n_stride, n_stride))
    lat_deg = np.degrees(grid_raw[total_2d : 2 * total_2d].reshape(6, n_stride, n_stride))

    # 2. Fetch live CDAS 3D ocean analysis or WOA23 monthly climatology
    actual_source = source
    ice_conc_src = None
    ice_floe_src = None
    ice_snow_src = None
    used_date = date_str or datetime.now(timezone.utc).strftime("%Y%m%d")
    used_cycle = cycle_str or "00"

    if source in ("auto", "cdas"):
        try:
            grib_path, used_date, used_cycle = _download_cdas_ocean_grib(date_str, cycle_str, cache_dir)
            depth_src, lat_src, lon_src, t_src, s_src, ice_conc_src, ice_floe_src, ice_snow_src, _ = _decode_cdas_grib(grib_path)
            actual_source = "ncep_cdas"
        except Exception as e:
            if source == "cdas":
                raise
            print(f"  [Ocean Analysis] Live CDAS unavailable ({e}); falling back to WOA23 Monthly climatology...")
            actual_source = "woa23_monthly"

    if actual_source == "woa23_monthly":
        dt = datetime.strptime(used_date, "%Y%m%d")
        doy = float(dt.timetuple().tm_yday)
        depth_src, lat_src, lon_src, t_src, s_src = _load_woa23_monthly_pair(doy, os.path.join(cache_dir, "woa23_monthly"))
        # Convert WOA23 monthly in-situ t_an to exact potential temperature theta
        s_safe = np.where(np.isfinite(s_src), s_src, 34.7)
        t_theta = insitu_to_potential_temp(s_safe, t_src, depth_src[:, None, None])
        t_src = np.where(np.isfinite(t_src), t_theta, np.nan).astype(np.float32)
        print("  [WOA23 Monthly] Converted in-situ t_an -> potential temperature theta (Fofonoff/Bryden RK4).")

    max_src_depth = float(depth_src[-1])
    print(f"  Source: {actual_source} ({used_date} {used_cycle}Z) | {len(depth_src)} levels ({depth_src[0]:.0f}..{max_src_depth:.0f}m) | grid={len(lat_src)}x{len(lon_src)}")

    # 3. Vertically interpolate onto L44 z_r, extrapolate land/sub-bottom depth-consistently, and remap to C{n_cube}
    temp_3d = np.empty((nz_ocn, 6, n_stride, n_stride), dtype=np.float32)
    salt_3d = np.empty((nz_ocn, 6, n_stride, n_stride), dtype=np.float32)
    n_src = len(depth_src)

    for k, zr in enumerate(z_r):
        if zr > max_src_depth + 200.0:
            # Below source depth (e.g. >1500m for WOA23 monthly, or >4678m for CDAS): keep annual WOA23 abyss
            temp_3d[k] = t_woa_base[k]
            salt_3d[k] = s_woa_base[k]
            continue

        idx = int(np.searchsorted(depth_src, zr))
        idx0 = max(idx - 1, 0)
        idx1 = min(idx, n_src - 1)
        w1 = 0.0 if idx0 == idx1 else float((zr - depth_src[idx0]) / (depth_src[idx1] - depth_src[idx0]))
        w0 = 1.0 - w1

        t0, t1 = t_src[idx0], t_src[idx1]
        s0, s1 = s_src[idx0], s_src[idx1]
        t_k = np.where(np.isfinite(t0) & np.isfinite(t1), w0 * t0 + w1 * t1, np.where(np.isfinite(t0), t0, t1))
        s_k = np.where(np.isfinite(s0) & np.isfinite(s1), w0 * s0 + w1 * s1, np.where(np.isfinite(s0), s0, s1))

        t_ext = extrapolate_level(t_k, ~np.isfinite(t_k), n_smooth=5)
        s_ext = extrapolate_level(s_k, ~np.isfinite(s_k), n_smooth=5)

        t_cube = _remap_latlon_to_cube(t_ext, lat_src, lon_src, lat_deg, lon_deg)
        s_cube = _remap_latlon_to_cube(s_ext, lat_src, lon_src, lat_deg, lon_deg)

        # Smooth transition into WOA23 deep abyss across [max_src_depth - 200m, max_src_depth + 200m]
        if zr > max_src_depth - 200.0:
            wb = float(np.clip((zr - (max_src_depth - 200.0)) / 400.0, 0.0, 1.0))
            t_cube = ((1.0 - wb) * t_cube + wb * t_woa_base[k]).astype(np.float32)
            s_cube = ((1.0 - wb) * s_cube + wb * s_woa_base[k]).astype(np.float32)

        temp_3d[k] = np.clip(t_cube, -2.1, 34.5)
        salt_3d[k] = np.clip(s_cube, 2.0, 43.0)

    # 4. Enforce gravitational potential-density static stability across all L44 interfaces
    n_adj = 0
    for k in range(nz_ocn - 1):
        p_mid = 0.5 * (z_r[k] + z_r[k + 1]) * 0.1
        rho_u = seawater_density(temp_3d[k], salt_3d[k], p_bar=p_mid)
        rho_l = seawater_density(temp_3d[k + 1], salt_3d[k + 1], p_bar=p_mid)
        deficit = (rho_u + 2.0e-4) - rho_l
        bad = deficit > 0.0
        cnt = int(np.sum(bad))
        if cnt > 0:
            n_adj += cnt
            salt_3d[k + 1] = np.where(bad, salt_3d[k + 1] + (deficit / 0.75), salt_3d[k + 1]).astype(np.float32)

    # 5. Remap optional live sea-ice concentration, floe thickness & snow-on-sea-ice depth
    if ice_conc_src is not None and ice_floe_src is not None:
        ice_conc_cube = np.clip(_remap_latlon_to_cube(ice_conc_src, lat_src, lon_src, lat_deg, lon_deg), 0.0, 1.0)
        ice_floe_cube = np.clip(_remap_latlon_to_cube(ice_floe_src, lat_src, lon_src, lat_deg, lon_deg), 0.0, 6.0)
        has_ice_thick = True
    else:
        ice_conc_cube = np.zeros((6, n_stride, n_stride), dtype=np.float32)
        ice_floe_cube = np.zeros((6, n_stride, n_stride), dtype=np.float32)
        has_ice_thick = False

    if ice_snow_src is not None:
        ice_snow_cube = np.clip(_remap_latlon_to_cube(ice_snow_src, lat_src, lon_src, lat_deg, lon_deg), 0.0, 2.0)
        has_ice_snow = True
    else:
        ice_snow_cube = np.zeros((6, n_stride, n_stride), dtype=np.float32)
        has_ice_snow = False

    wet = ocean_mask > 0.5
    print(f"  Static stability check: adjusted {n_adj:,} interfaces.")
    print(f"  SST (z={z_r[0]:.1f}m): min={temp_3d[0][wet].min():.2f}C, max={temp_3d[0][wet].max():.2f}C, mean={temp_3d[0][wet].mean():.2f}C")
    print(f"  SSS (z={z_r[0]:.1f}m): min={salt_3d[0][wet].min():.2f}psu, max={salt_3d[0][wet].max():.2f}psu, mean={salt_3d[0][wet].mean():.2f}psu")
    if has_ice_thick:
        icy = wet & (ice_conc_cube > 0.15)
        if np.any(icy):
            print(f"  Sea Ice Floe Thickness (CDAS ICETK): mean={ice_floe_cube[icy].mean():.2f}m, max={ice_floe_cube[icy].max():.2f}m")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        temp_3d=temp_3d,
        salt_3d=salt_3d,
        ice_fraction=ice_conc_cube,
        ice_floe_thickness=ice_floe_cube,
        has_ice_thick=np.bool_(has_ice_thick),
        ice_snow_depth=ice_snow_cube,
        has_ice_snow=np.bool_(has_ice_snow),
        z_r=z_r,
        eos_version=np.array("jm95_theta"),
        NZ_OCN=np.int32(nz_ocn),
        date_str=used_date,
        cycle_str=used_cycle,
        source=actual_source,
    )
    print(f"  Saved 3D ocean analysis -> {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")
    print("=" * 72)
    return out_path


def main():
    p = argparse.ArgumentParser(description="Ingest live NOAA CDAS 3D Ocean Analysis (or Monthly WOA23) for CZ-NM")
    p.add_argument("--ncube", "--n_cube", type=int, default=160, help="Cubed-sphere resolution N_CUBE (160, 256, 320)")
    p.add_argument("--source", choices=["auto", "cdas", "woa23_monthly"], default="auto", help="3D ocean source (default: auto = live CDAS with WOA23 monthly fallback)")
    p.add_argument("--date", type=str, default=None, help="Target date YYYYMMDD (default: latest available)")
    p.add_argument("--cycle", type=str, default=None, help="Target cycle HH (00, 06, 12, 18)")
    p.add_argument("--out", type=str, default=None, help="Output .npz path (default: output/ocean_analysis_c{ncube}.npz)")
    p.add_argument("--cache_dir", type=str, default="output/analysis_cache")
    args = p.parse_args()

    ingest_ocean_analysis(
        n_cube=args.ncube,
        source=args.source,
        date_str=args.date,
        cycle_str=args.cycle,
        out_path=args.out,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
