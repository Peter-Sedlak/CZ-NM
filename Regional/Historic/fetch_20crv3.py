"""
Regional/Historic/fetch_20crv3.py - NOAA-CIRES-DOE 20th Century Reanalysis v3 (1836-2015) Fetcher

Zero-login, zero-API-key 19th/20th-century global reanalysis (1.0 deg, 3-hourly, 28 pressure levels
1000..10 hPa, 1836-2015 full + 1806-1835 experimental) — the exact historic reanalysis dataset used
by wetterzentrale.de!

Uses NOAA PSL THREDDS NetCDF Subset Service (NCSS) to fetch ONLY the exact needed 3-hourly time
window + domain bounding box (~150 KB/var in ~5s instead of 4 GB full-year files!), with seamless
prime-meridian (0E) and year-boundary stitching.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import netCDF4 as nc
import numpy as np
import requests

PSL_NCSS_ROOT = "https://psl.noaa.gov/thredds/ncss/grid/Datasets/20thC_ReanV3"
PSL_HTTP_ROOT = "https://downloads.psl.noaa.gov/Datasets/20thC_ReanV3"

# 20CRv3 Noah LSM 4-layer soil midpoint depths [m]: 0-10, 10-40, 40-100, 100-200 cm
TWENTYCR_SOIL_DEPTHS_M = np.array([0.05, 0.25, 0.70, 1.50], dtype=np.float32)


def _stream_suffix(year: int) -> str:
    return "SI" if year <= 1980 else "MO"


def _build_20cr_times(start_dt: datetime, hours: int, cadence_h: int = 3) -> List[datetime]:
    step_h = max(3, int(round(cadence_h / 3.0)) * 3)
    if start_dt.hour % 3 != 0:
        raise ValueError(f"NOAA 20CRv3 analyses are 3-hourly (00/03/.../21 UTC); got {start_dt:%Y-%m-%d %H:%M}Z")
    times = []
    h = 0
    while h <= hours:
        times.append(start_dt + timedelta(hours=h))
        h += step_h
    if times[-1] < start_dt + timedelta(hours=hours):
        times.append(start_dt + timedelta(hours=((hours + step_h - 1) // step_h) * step_h))
    return times


def _lon_segments_0_360(lon_lo: float, lon_hi: float) -> List[Tuple[float, float, float]]:
    """
    Split a continuous longitude interval [lon_lo, lon_hi] into 1 or 2 monotonic segments inside
    [0, 359] for PSL THREDDS NCSS, returning (west_360, east_360, lon_offset_to_restore).
    """
    a = lon_lo % 360.0
    b = lon_hi % 360.0
    if lon_hi - lon_lo >= 355.0:
        return [(0.0, 359.0, 0.0)]
    if a <= b:
        shift = round((lon_lo - a) / 360.0) * 360.0
        return [(a, b, shift)]
    # Crosses prime meridian (0E / 360E): split into [a..359] + [0..b]
    shift_w = round((lon_lo - a) / 360.0) * 360.0
    shift_e = shift_w + 360.0
    return [(a, 359.0, shift_w), (0.0, b, shift_e)]


def _ncss_fetch_var(
    rel_path: str,
    var_name: str,
    lat_lo: float,
    lat_hi: float,
    lon_lo: float,
    lon_hi: float,
    t_start: datetime,
    t_end: datetime,
    retries: int = 3,
    timeout: Tuple[float, float] = (15.0, 90.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Fetch a single variable slice from PSL THREDDS NCSS across [t_start..t_end] and [lat_lo..lat_hi, lon_lo..lon_hi].
    Returns (data, times_dt, lat_1d_asc, level_hpa_or_None, lon_1d_asc).
    """
    segs = _lon_segments_0_360(lon_lo, lon_hi)
    seg_arrays = []
    seg_lons = []
    lat_out = None
    lev_out = None
    times_out = None

    for (w360, e360, shift) in segs:
        url = (
            f"{PSL_NCSS_ROOT}/{rel_path}"
            f"?var={var_name}"
            f"&north={min(90.0, lat_hi):.2f}&south={max(-90.0, lat_lo):.2f}"
            f"&west={w360:.2f}&east={min(359.0, e360):.2f}"
            f"&time_start={t_start:%Y-%m-%dT%H:%M:%SZ}&time_end={t_end:%Y-%m-%dT%H:%M:%SZ}"
            f"&accept=netcdf4"
        )
        raw_bytes = None
        last_err = None
        for attempt in range(retries):
            try:
                r = requests.get(url, timeout=timeout, headers={"User-Agent": "CZ-NM-Historic/1.0"})
                if r.status_code in (400, 404):
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                r.raise_for_status()
                raw_bytes = r.content
                break
            except RuntimeError:
                raise
            except Exception as e:
                last_err = e
                if attempt + 1 < retries:
                    time.sleep(1.5 + 1.5 * attempt)
        if raw_bytes is None:
            raise RuntimeError(f"20CRv3 NCSS failed for {rel_path} ({var_name}): {last_err}")

        with nc.Dataset("inmemory.nc", memory=raw_bytes) as ds:
            ds.set_auto_mask(True)
            v = ds.variables[var_name]
            arr = np.ma.filled(v[:], np.nan).astype(np.float32)
            lat_v = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            lon_v = np.asarray(ds.variables["lon"][:], dtype=np.float32) + np.float32(shift)
            if "level" in ds.variables:
                lev_v = np.asarray(ds.variables["level"][:], dtype=np.float32)
            else:
                lev_v = None
            t_var = ds.variables["time"]
            t_raw = nc.num2date(t_var[:], units=t_var.units, calendar=getattr(t_var, "calendar", "standard"))
            t_dt = np.array([datetime(x.year, x.month, x.day, x.hour, x.minute) for x in t_raw])

            # Ensure ascending latitude
            if lat_v.size > 1 and lat_v[0] > lat_v[-1]:
                lat_v = lat_v[::-1].copy()
                arr = np.flip(arr, axis=-2)

            lat_out = lat_v
            lev_out = lev_v
            times_out = t_dt
            seg_arrays.append(arr)
            seg_lons.append(lon_v)

    if len(seg_arrays) == 1:
        data = seg_arrays[0]
        lon_out = seg_lons[0]
    else:
        data = np.concatenate(seg_arrays, axis=-1)
        lon_out = np.concatenate(seg_lons, axis=0)
        # Drop any duplicate seam longitude (e.g. if 359/0 overlapped)
        _, uniq_idx = np.unique(np.round(lon_out, 3), return_index=True)
        if len(uniq_idx) < len(lon_out):
            lon_out = lon_out[uniq_idx]
            data = np.take(data, uniq_idx, axis=-1)

    return np.ascontiguousarray(data, dtype=np.float32), times_out, lat_out, lev_out, lon_out


def _fetch_20cr_time_invariant(year: int, cache_dir: Path, lat_1d: np.ndarray, lon_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Download & cache tiny 0.2 MB 20CRv3 static orography (hgt.sfc.nc) and land mask (land.nc)."""
    suf = _stream_suffix(year)
    inv_dir = cache_dir.parent / "_20crv3_invariant"
    inv_dir.mkdir(parents=True, exist_ok=True)
    hgt_p = inv_dir / f"hgt.sfc.{suf}.nc"
    lsm_p = inv_dir / f"land.{suf}.nc"

    for fname, dst in (("hgt.sfc.nc", hgt_p), ("land.nc", lsm_p)):
        if not dst.exists() or dst.stat().st_size < 1000:
            r = requests.get(f"{PSL_HTTP_ROOT}/timeInvariant{suf}/{fname}", timeout=30)
            r.raise_for_status()
            tmp = dst.with_suffix(".nc.part")
            tmp.write_bytes(r.content)
            tmp.replace(dst)

    def _crop_inv(path: Path, var_candidates: Tuple[str, ...]) -> np.ndarray:
        with nc.Dataset(path) as ds:
            vname = next(k for k in var_candidates if k in ds.variables)
            arr = np.ma.filled(ds.variables[vname][:], 0.0).astype(np.float32)
            while arr.ndim > 2:
                arr = arr[0]
            lat_f = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            lon_f = np.asarray(ds.variables["lon"][:], dtype=np.float32)
            iy = np.array([int(np.argmin(np.abs(lat_f - la))) for la in lat_1d], dtype=np.int32)
            ix = np.array([int(np.argmin(np.abs(lon_f - (lo % 360.0)))) for lo in lon_1d], dtype=np.int32)
            return np.ascontiguousarray(arr[iy, :][:, ix], dtype=np.float32)

    zs = _crop_inv(hgt_p, ("hgt", "orog"))
    lsm = np.clip(_crop_inv(lsm_p, ("land", "lsm")), 0.0, 1.0)
    return zs, lsm


def fetch_20crv3_frames(
    start_dt: datetime,
    hours: int,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    cache_dir: Path,
    cadence_h: int = 3,
    workers: int = 6,
) -> List[Dict]:
    """
    Fetch NOAA-CIRES-DOE 20CRv3 (1.0 deg, 3-hourly, 1836-2015 [1806+ exp.]) frames via PSL THREDDS NCSS.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    times = _build_20cr_times(start_dt, hours, cadence_h=cadence_h)

    lat_lo = max(-90.0, float(lat_bounds[0]) - 4.0)
    lat_hi = min(90.0, float(lat_bounds[1]) + 4.0)
    lon_lo = float(lon_bounds[0]) - 4.0
    lon_hi = float(lon_bounds[1]) + 4.0

    # Check if all frames are already cached locally
    all_cached = True
    cached_frames: List[Dict] = []
    for dt in times:
        cf = cache_dir / f"20crv3_{dt:%Y%m%d_%H}Z.npz"
        if not cf.exists() or cf.stat().st_size < 5000:
            all_cached = False
            break
    if all_cached:
        for dt in times:
            cf = cache_dir / f"20crv3_{dt:%Y%m%d_%H}Z.npz"
            with np.load(cf) as z:
                cached_frames.append({
                    "source": "20crv3",
                    "grid_type": "latlon",
                    "valid_dt": dt,
                    "lat_1d": np.array(z["lat_1d"], dtype=np.float32),
                    "lon_1d": np.array(z["lon_1d"], dtype=np.float32),
                    "p_levels_pa": np.array(z["p_levels_pa"], dtype=np.float32),
                    "T": np.array(z["T"], dtype=np.float32),
                    "qv": np.array(z["qv"], dtype=np.float32),
                    "u": np.array(z["u"], dtype=np.float32),
                    "v": np.array(z["v"], dtype=np.float32),
                    "z": np.array(z["z"], dtype=np.float32),
                    "qc": None,
                    "qi": None,
                    "ps": np.array(z["ps"], dtype=np.float32),
                    "mslp": np.array(z["mslp"], dtype=np.float32) if "mslp" in z else None,
                    "zs_src": np.array(z["zs_src"], dtype=np.float32),
                    "lsm_src": np.array(z["lsm_src"], dtype=np.float32),
                    "t2m": np.array(z["t2m"], dtype=np.float32),
                    "skt": np.array(z["skt"], dtype=np.float32),
                    "sst": None,
                    "snow_we": np.array(z["snow_we"], dtype=np.float32) if "snow_we" in z else None,
                    "soil_depths_m": np.array(z["soil_depths_m"], dtype=np.float32) if "soil_depths_m" in z else None,
                    "soil_t": np.array(z["soil_t"], dtype=np.float32) if "soil_t" in z else None,
                    "soil_m": np.array(z["soil_m"], dtype=np.float32) if "soil_m" in z else None,
                })
        print(f"[20CRv3] Loaded {len(cached_frames)} cached frames from {cache_dir}", flush=True)
        return cached_frames

    # Group requested timestamps by calendar year (20CRv3 files are yearly)
    by_year: Dict[int, List[datetime]] = {}
    for dt in times:
        by_year.setdefault(dt.year, []).append(dt)

    print(
        f"[20CRv3] Slicing {len(times)} frames ({times[0]:%Y-%m-%d %H}Z..{times[-1]:%Y-%m-%d %H}Z) "
        f"via NOAA PSL THREDDS NCSS (bbox lat=[{lat_lo:.1f}..{lat_hi:.1f}], lon=[{lon_lo:.1f}..{lon_hi:.1f}])...",
        flush=True,
    )
    t_all = time.perf_counter()

    frames_by_dt: Dict[datetime, Dict] = {}
    for yr, yr_times in sorted(by_year.items()):
        suf = _stream_suffix(yr)
        t0_yr, t1_yr = min(yr_times), max(yr_times)

        # Core required 3D + 2D variables for this year
        jobs = {
            "air":  (f"prs{suf}/air.{yr}.nc",        "air",  t0_yr, t1_yr),
            "hgt":  (f"prs{suf}/hgt.{yr}.nc",        "hgt",  t0_yr, t1_yr),
            "shum": (f"prs{suf}/shum.{yr}.nc",       "shum", t0_yr, t1_yr),
            "uwnd": (f"prs{suf}/uwnd.{yr}.nc",       "uwnd", t0_yr, t1_yr),
            "vwnd": (f"prs{suf}/vwnd.{yr}.nc",       "vwnd", t0_yr, t1_yr),
            "ps":   (f"sfc{suf}/pres.sfc.{yr}.nc",   "pres", t0_yr, t1_yr),
            "skt":  (f"sfc{suf}/skt.{yr}.nc",        "skt",  t0_yr, t1_yr),
            "t2m":  (f"2m{suf}/air.2m.{yr}.nc",      "air",  t0_yr, t1_yr),
            "mslp": (f"misc{suf}/prmsl.{yr}.nc",     "prmsl", t0_yr, t1_yr),
        }
        # Optional t=0 snow & soil
        is_init_yr = (start_dt.year == yr)
        opt_jobs = {}
        if is_init_yr:
            opt_jobs["weasd"] = (f"accums{suf}/weasd.{yr}.nc", "weasd", start_dt, start_dt)
            opt_jobs["tsoil"] = (f"subsfc{suf}/tsoil.{yr}.nc", "tsoil", start_dt, start_dt)
            opt_jobs["soilw"] = (f"subsfc{suf}/soilw.{yr}.nc", "soilw", start_dt, start_dt)

        def _run_job(item):
            key, (rel, vnm, ta, tb) = item
            return key, _ncss_fetch_var(rel, vnm, lat_lo, lat_hi, lon_lo, lon_hi, ta, tb)

        fetched: Dict[str, Tuple] = {}
        with ThreadPoolExecutor(max_workers=min(3, max(1, workers), len(jobs))) as ex:
            futs = {ex.submit(_run_job, item): item[0] for item in jobs.items()}
            for fut in as_completed(futs):
                key, res = fut.result()
                fetched[key] = res
                print(f"  [20CRv3] {yr} {key:5s} shape={res[0].shape}", flush=True)

        opt_fetched: Dict[str, Tuple] = {}
        if opt_jobs:
            def _run_opt(item):
                key, (rel, vnm, ta, tb) = item
                try:
                    return key, _ncss_fetch_var(
                        rel, vnm, lat_lo, lat_hi, lon_lo, lon_hi, ta, tb,
                        retries=2, timeout=(10.0, 25.0),
                    )
                except Exception as e:
                    print(f"  [20CRv3] Optional {key} unavailable ({e})", flush=True)
                    return key, None

            with ThreadPoolExecutor(max_workers=3) as ex:
                for key, res in ex.map(_run_opt, opt_jobs.items()):
                    if res is not None:
                        opt_fetched[key] = res

        air_arr, t_axis, lat_1d, lev_hpa, lon_1d = fetched["air"]
        assert lev_hpa is not None
        # 20CRv3 levels are typically 1000..10 hPa (descending); sort ascending (top-down: 50..1000 hPa)
        # Keep levels >= 50 hPa (plus 30 hPa if present to bracket 50 hPa cleanly)
        order = np.argsort(lev_hpa)
        lev_sorted = lev_hpa[order]
        keep = lev_sorted >= 30.0
        lev_idx = order[keep]
        p_levels_pa = (lev_hpa[lev_idx] * 100.0).astype(np.float32)

        zs_src, lsm_src = _fetch_20cr_time_invariant(yr, cache_dir, lat_1d, lon_1d)

        # Handle shum having fewer upper levels than air (e.g., 20CRv3 shum up to 100 hPa)
        shum_arr, _, _, shum_levs, _ = fetched["shum"]
        shum_map = {int(round(float(lv))): idx for idx, lv in enumerate(shum_levs)} if shum_levs is not None else {}

        t_lookup = {dt_v: idx for idx, dt_v in enumerate(t_axis)}
        for dt in yr_times:
            if dt not in t_lookup:
                raise KeyError(f"20CRv3 timestamp {dt:%Y-%m-%d %H}Z not in returned NCSS time axis")
            ti = t_lookup[dt]
            T_3d = air_arr[ti][lev_idx]
            z_3d = fetched["hgt"][0][ti][lev_idx]
            u_3d = fetched["uwnd"][0][ti][lev_idx]
            v_3d = fetched["vwnd"][0][ti][lev_idx]

            qv_3d = np.full_like(T_3d, 3.0e-6, dtype=np.float32)
            for out_k, lv_pa in enumerate(p_levels_pa):
                lv_hpa = int(round(float(lv_pa) / 100.0))
                if lv_hpa in shum_map:
                    qv_3d[out_k] = np.clip(np.nan_to_num(shum_arr[ti, shum_map[lv_hpa]], nan=3e-6), 1e-7, 0.05)

            ps = fetched["ps"][0][ti]
            skt = fetched["skt"][0][ti]
            t2m = fetched["t2m"][0][ti]
            mslp = fetched["mslp"][0][ti]
            skt = np.where(np.isfinite(skt) & (skt > 180.0), skt, t2m).astype(np.float32)

            swe = soil_t = soil_m = soil_depths = None
            if dt == start_dt:
                if "weasd" in opt_fetched:
                    w0 = opt_fetched["weasd"][0][0]
                    swe = np.clip(np.nan_to_num(w0, nan=0.0), 0.0, 5000.0).astype(np.float32)
                if "tsoil" in opt_fetched and "soilw" in opt_fetched:
                    ts0 = opt_fetched["tsoil"][0][0]
                    sw0 = opt_fetched["soilw"][0][0]
                    if ts0.ndim == 3 and ts0.shape[0] == 4:
                        soil_depths = TWENTYCR_SOIL_DEPTHS_M.copy()
                        soil_t = np.where(np.isfinite(ts0) & (ts0 > 180.0), ts0, skt[None, :, :]).astype(np.float32)
                        soil_m = np.clip(np.nan_to_num(sw0, nan=0.28), 0.02, 0.65).astype(np.float32)

            fr = {
                "source": "20crv3",
                "grid_type": "latlon",
                "valid_dt": dt,
                "lat_1d": lat_1d,
                "lon_1d": lon_1d,
                "p_levels_pa": p_levels_pa,
                "T": T_3d,
                "qv": qv_3d,
                "u": u_3d,
                "v": v_3d,
                "z": z_3d,
                "qc": None,
                "qi": None,
                "ps": ps,
                "mslp": mslp,
                "zs_src": zs_src,
                "lsm_src": lsm_src,
                "t2m": t2m,
                "skt": skt,
                "sst": None,
                "snow_we": swe,
                "soil_depths_m": soil_depths,
                "soil_t": soil_t,
                "soil_m": soil_m,
            }
            frames_by_dt[dt] = fr

            # Cache compact .npz per frame
            cf = cache_dir / f"20crv3_{dt:%Y%m%d_%H}Z.npz"
            payload = {
                "lat_1d": lat_1d, "lon_1d": lon_1d, "p_levels_pa": p_levels_pa,
                "T": T_3d, "qv": qv_3d, "u": u_3d, "v": v_3d, "z": z_3d,
                "ps": ps, "mslp": mslp, "zs_src": zs_src, "lsm_src": lsm_src,
                "t2m": t2m, "skt": skt,
            }
            if swe is not None:
                payload["snow_we"] = swe
            if soil_depths is not None:
                payload["soil_depths_m"] = soil_depths
                payload["soil_t"] = soil_t
                payload["soil_m"] = soil_m
            tmp = cf.with_suffix(".tmp.npz")
            np.savez(tmp, **payload)
            tmp.replace(cf)

    out = [frames_by_dt[dt] for dt in times]
    print(f"[20CRv3] Ready: {len(out)} frames in {time.perf_counter()-t_all:.1f}s ({len(out[0]['lat_1d'])}x{len(out[0]['lon_1d'])}x{len(out[0]['p_levels_pa'])})", flush=True)
    return out
