"""
Regional/Historic/fetch_cerra.py - Copernicus CERRA (5.5 km Europe, 1984-present) Fetcher & Reader

Downloads 3-hourly CERRA pressure-level & single-level (plus optional soil) GRIB2 files via
the Copernicus Climate Data Store API (`cdsapi`, using ~/.cdsapirc) and decodes them cleanly
via `eccodes` into standardized CZ-NM Historic ReanalysisFrame dicts with Earth-relative winds.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import eccodes
import numpy as np
from pyproj import Proj

# 14 optimal CERRA pressure levels from 50 hPa (CZ-NM top) down to 1000 hPa
# Cuts CDS/MARS tape read & download volume by 33% vs 21 levels with full jet, tropopause & PBL fidelity.
CERRA_PRESSURE_LEVELS_HPA = [
    50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 950, 1000,
]


def _plan_cds_batches(times: List[datetime]) -> List[Tuple[int, int, List[int], List[int]]]:
    """
    Build the minimal number of CDS/MARS requests for `times` without Cartesian bloat.
    Returns list of (year, month, sorted_days, sorted_hours).

    - Within each (year, month): if a single merged request (days x hours) has <= 2 extra
      unused timestamps (true for all 00Z 24h/48h/72h runs and single-frame IC runs!),
      submit ONE single request so MARS mounts the tape only ONCE!
    - Otherwise group days sharing the exact same hour-set into minimal sequential requests.
    """
    by_ym: Dict[Tuple[int, int], List[datetime]] = {}
    for dt in times:
        by_ym.setdefault((dt.year, dt.month), []).append(dt)

    batches: List[Tuple[int, int, List[int], List[int]]] = []
    for (y, m), ym_times in sorted(by_ym.items()):
        days_all = sorted({t.day for t in ym_times})
        hrs_all = sorted({t.hour for t in ym_times})
        # Merge into ONE single MARS tape-mount request whenever overhead is <= 1 day of timestamps
        # (avoids waiting 15-30 min in a 2nd CDS queue just for a trailing 00Z frame!).
        if len(days_all) * len(hrs_all) <= len(ym_times) + max(4, len(hrs_all)):
            batches.append((y, m, days_all, hrs_all))
        else:
            # Group days with identical hour signatures (e.g. partial start/end day vs full middle days)
            by_day: Dict[int, Tuple[int, ...]] = {}
            for t in ym_times:
                by_day.setdefault(t.day, ())
            for d in days_all:
                by_day[d] = tuple(sorted({t.hour for t in ym_times if t.day == d}))
            by_sig: Dict[Tuple[int, ...], List[int]] = {}
            for d, sig in sorted(by_day.items()):
                by_sig.setdefault(sig, []).append(d)
            for sig, dlist in sorted(by_sig.items(), key=lambda kv: kv[1][0]):
                batches.append((y, m, sorted(dlist), list(sig)))
    return batches


def _rh_to_qv(rh_pct: np.ndarray, t_k: np.ndarray, p_pa: np.ndarray) -> np.ndarray:
    """Convert relative humidity [%] to specific humidity [kg/kg] (mixed-phase water/ice)."""
    rh = np.clip(rh_pct.astype(np.float32) * 0.01, 0.0, 1.05)
    tc = t_k.astype(np.float32) - 273.15
    es_w = 611.2 * np.exp(17.67 * tc / np.maximum(t_k - 29.65, 100.0))
    es_i = 611.2 * np.exp(21.8745584 * tc / np.maximum(t_k - 7.66, 100.0))
    # Smooth mixed-phase transition matching IFS/HARMONIE (-23 C .. 0 C)
    alpha = np.clip((t_k - 250.15) / 23.0, 0.0, 1.0) ** 2
    es = alpha * es_w + (1.0 - alpha) * es_i
    e = np.minimum(rh * es, 0.95 * p_pa)
    qv = (0.62198 * e) / np.maximum(p_pa - 0.37802 * e, 100.0)
    return np.clip(qv, 1.0e-7, 0.05).astype(np.float32)


def _build_times_list(start_dt: datetime, hours: int, cadence_h: int = 3) -> List[datetime]:
    """Build 3-hourly valid timestamps aligned to CERRA analysis times (00, 03, ..., 21Z)."""
    step_h = max(3, int(round(cadence_h / 3.0)) * 3)
    if start_dt.hour % 3 != 0:
        raise ValueError(f"CERRA analyses exist at 00/03/06/09/12/15/18/21 UTC; got {start_dt:%Y-%m-%d %H:%M}Z")
    times = []
    h = 0
    while h <= hours:
        times.append(start_dt + timedelta(hours=h))
        h += step_h
    if times[-1] < start_dt + timedelta(hours=hours):
        times.append(start_dt + timedelta(hours=((hours + step_h - 1) // step_h) * step_h))
    return times


def _cds_date_facets(times: List[datetime]) -> Dict[str, List[str]]:
    return {
        "year": sorted({f"{t.year:04d}" for t in times}),
        "month": sorted({f"{t.month:02d}" for t in times}),
        "day": sorted({f"{t.day:02d}" for t in times}),
        "time": sorted({f"{t.hour:02d}:00" for t in times}),
    }


def _bilinear_era5_global_to_cerra(arr_721x1440: np.ndarray, lat_2d: np.ndarray, lon_2d: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation from global 0.25 deg ERA5 [721, 1440] (90..-90, 0..359.75) to CERRA [ny, nx]."""
    fy = np.clip((90.0 - lat_2d.astype(np.float64)) * 4.0, 0.0, 720.0)
    fx = (lon_2d.astype(np.float64) % 360.0) * 4.0
    j0 = np.clip(np.floor(fy).astype(np.int32), 0, 719)
    j1 = j0 + 1
    wy = (fy - j0).astype(np.float32)
    i0 = np.floor(fx).astype(np.int32) % 1440
    i1 = (i0 + 1) % 1440
    wx = (fx - np.floor(fx)).astype(np.float32)

    v00 = arr_721x1440[j0, i0]
    v10 = arr_721x1440[j0, i1]
    v01 = arr_721x1440[j1, i0]
    v11 = arr_721x1440[j1, i1]
    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    # NaN-safe weighted average (essential for coastal sea_surface_temperature!)
    m00 = np.isfinite(v00)
    m10 = np.isfinite(v10)
    m01 = np.isfinite(v01)
    m11 = np.isfinite(v11)
    wsum = np.where(m00, w00, 0.0) + np.where(m10, w10, 0.0) + np.where(m01, w01, 0.0) + np.where(m11, w11, 0.0)
    val = (
        np.where(m00, w00 * np.nan_to_num(v00), 0.0)
        + np.where(m10, w10 * np.nan_to_num(v10), 0.0)
        + np.where(m01, w01 * np.nan_to_num(v01), 0.0)
        + np.where(m11, w11 * np.nan_to_num(v11), 0.0)
    )
    return np.where(wsum > 1e-6, val / np.maximum(wsum, 1e-6), np.nan).astype(np.float32)


def _fetch_arco_surface_for_cerra(
    times: List[datetime],
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    cache_dir: Path,
) -> Dict[datetime, Dict]:
    """
    Zero-queue ARCO-ERA5 2D surface + SST + snow + 4-layer soil fetcher projected onto CERRA 5.5 km grid.
    Avoids ECMWF CDS single-level queue bottlenecks AND provides genuine 4-layer soil T/moisture ICs!
    """
    from Historic.fetch_era5 import ARCO_EPOCH, ERA5_SOIL_DEPTHS_M, _ArcoERA5Client

    client = _ArcoERA5Client()
    client._load_meta()
    assert client._max_t_idx is not None

    base_2d = [
        "surface_pressure",
        "mean_sea_level_pressure",
        "2m_temperature",
        "skin_temperature",
        "sea_surface_temperature",
        "land_sea_mask",
        "geopotential_at_surface",
        "snow_depth",
    ]
    soil_2d = [
        "soil_temperature_level_1", "soil_temperature_level_2",
        "soil_temperature_level_3", "soil_temperature_level_4",
        "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
        "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4",
    ]

    t_all = time.perf_counter()
    print(f"[CERRA+ERA5-SFC] Fetching 2D surface, SST, snow & 4-layer soil for {len(times)} steps via ARCO-ERA5 HTTPS...", flush=True)
    sfc_by_dt: Dict[datetime, Dict] = {}

    for idx_t, dt in enumerate(times):
        cf = cache_dir / f"cerra_sfc_arco_{dt:%Y%m%d_%H}Z.npz"
        if cf.exists() and cf.stat().st_size > 10_000:
            with np.load(cf) as z:
                sfc_by_dt[dt] = {k: np.array(z[k], dtype=np.float32) for k in z.files}
            continue

        t_idx = int((dt - ARCO_EPOCH).total_seconds() // 3600)
        want_vars = list(base_2d) + (soil_2d if idx_t == 0 else [])

        def _get2d(vname: str):
            raw = client.read_chunk(vname, (t_idx, 0, 0))[0].astype(np.float32)
            return vname, _bilinear_era5_global_to_cerra(raw, lat_2d, lon_2d)

        res: Dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for vn, arr in ex.map(_get2d, want_vars):
                res[vn] = arr

        skt = np.where(np.isfinite(res["skin_temperature"]) & (res["skin_temperature"] > 180.0), res["skin_temperature"], res["2m_temperature"]).astype(np.float32)
        sst = res["sea_surface_temperature"]
        sst = np.where(np.isfinite(sst) & (sst > 260.0) & (sst < 320.0), sst, np.nan).astype(np.float32)
        entry = {
            "ps": res["surface_pressure"].astype(np.float32),
            "mslp": res["mean_sea_level_pressure"].astype(np.float32),
            "t2m": res["2m_temperature"].astype(np.float32),
            "skt": skt,
            "sst": sst,
            "zs_src": (res["geopotential_at_surface"] / 9.80665).astype(np.float32),
            "lsm_src": np.clip(np.nan_to_num(res["land_sea_mask"], nan=0.0), 0.0, 1.0).astype(np.float32),
            "snow_we": np.clip(np.nan_to_num(res["snow_depth"], nan=0.0) * 1000.0, 0.0, 5000.0).astype(np.float32),
        }
        if idx_t == 0:
            st = np.stack([res[f"soil_temperature_level_{i}"] for i in (1, 2, 3, 4)], axis=0)
            sm = np.stack([res[f"volumetric_soil_water_layer_{i}"] for i in (1, 2, 3, 4)], axis=0)
            entry["soil_depths_m"] = ERA5_SOIL_DEPTHS_M.copy()
            entry["soil_t"] = np.where(np.isfinite(st) & (st > 180.0), st, skt[None, :, :]).astype(np.float32)
            entry["soil_m"] = np.clip(np.nan_to_num(sm, nan=0.28), 0.02, 0.70).astype(np.float32)

        tmp = cf.with_suffix(".tmp.npz")
        np.savez(tmp, **entry)
        tmp.replace(cf)
        sfc_by_dt[dt] = entry

    print(f"  -> [CERRA+ERA5-SFC] Ready ({len(sfc_by_dt)} steps + 4-layer soil) in {time.perf_counter()-t_all:.1f}s", flush=True)
    return sfc_by_dt


def _decode_grib_messages(grib_path: Path) -> Tuple[Dict, Dict]:
    """
    Decode all GRIB2 messages from a CERRA file via eccodes.
    Returns (records_by_time, grid_meta).
    records_by_time[dt][(shortName, level)] = 2D float32 array [ny, nx].
    """
    records: Dict[datetime, Dict[Tuple[str, int], np.ndarray]] = {}
    grid_meta: Dict = {}

    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                sn = eccodes.codes_get(gid, "shortName")
                d_int = int(eccodes.codes_get(gid, "dataDate"))
                t_int = int(eccodes.codes_get(gid, "dataTime"))
                dt = datetime(d_int // 10000, (d_int // 100) % 100, d_int % 100, t_int // 100, t_int % 100)
                lev = int(eccodes.codes_get(gid, "level"))
                nx = int(eccodes.codes_get(gid, "Nx"))
                ny = int(eccodes.codes_get(gid, "Ny"))
                vals = eccodes.codes_get_values(gid).astype(np.float32).reshape((ny, nx))
                # Handle missing bitmap sentinel (9999 in GRIB)
                missing_v = float(eccodes.codes_get(gid, "missingValue"))
                if np.any(vals == missing_v):
                    vals = np.where(vals == missing_v, np.nan, vals)

                if not grid_meta:
                    lats = eccodes.codes_get_array(gid, "latitudes").astype(np.float32).reshape((ny, nx))
                    lons = eccodes.codes_get_array(gid, "longitudes").astype(np.float32).reshape((ny, nx))
                    lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)
                    uv_rel = int(eccodes.codes_get(gid, "uvRelativeToGrid")) if eccodes.codes_is_defined(gid, "uvRelativeToGrid") else 0
                    grid_type = eccodes.codes_get(gid, "gridType")
                    meta = {
                        "ny": ny, "nx": nx,
                        "lat_2d": lats, "lon_2d": lons,
                        "uv_relative_to_grid": uv_rel,
                        "gridType": grid_type,
                    }
                    if grid_type == "lambert":
                        lov = float(eccodes.codes_get(gid, "LoVInDegrees"))
                        if lov > 180.0:
                            lov -= 360.0
                        meta["lcc"] = {
                            "lat_1": float(eccodes.codes_get(gid, "Latin1InDegrees")),
                            "lat_2": float(eccodes.codes_get(gid, "Latin2InDegrees")),
                            "lat_0": float(eccodes.codes_get(gid, "LaDInDegrees")),
                            "lon_0": lov,
                            "dx": float(eccodes.codes_get(gid, "DxInMetres")),
                            "dy": float(eccodes.codes_get(gid, "DyInMetres")),
                            "r_earth": 6371229.0,
                        }
                    grid_meta = meta
                elif sn in ("u", "v", "10u", "10v") and eccodes.codes_is_defined(gid, "uvRelativeToGrid"):
                    grid_meta["uv_relative_to_grid"] = int(eccodes.codes_get(gid, "uvRelativeToGrid"))

                records.setdefault(dt, {})[(sn, lev)] = vals
            finally:
                eccodes.codes_release(gid)

    return records, grid_meta


def fetch_cerra_frames(
    start_dt: datetime,
    hours: int,
    cache_dir: Path,
    cadence_h: int = 3,
) -> List[Dict]:
    """
    Download (with caching) and decode CERRA 5.5 km European reanalysis frames via CDS API.
    Returns a time-ordered list of standardized ReanalysisFrame dicts.
    """
    import cdsapi

    times = _build_times_list(start_dt, hours, cadence_h=cadence_h)
    want_set = set(times)
    facets = _cds_date_facets(times)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Shared pan-European CERRA cache so any date downloaded once is reused across all European domains!
    shared_cache = cache_dir.parent.parent / "_cerra_shared"
    try:
        shared_cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        shared_cache = cache_dir

    pl_path = cache_dir / "cerra_pl.grib2"
    sl_path = cache_dir / "cerra_sl.grib2"
    soil_path = cache_dir / "cerra_soil.grib2"

    pl_paths: List[Path] = []
    if pl_path.exists() and pl_path.stat().st_size >= 10_000:
        print(f"[CERRA] Using cached {pl_path}", flush=True)
        pl_paths = [pl_path]
    else:
        batches = _plan_cds_batches(times)
        nlev_req = len(CERRA_PRESSURE_LEVELS_HPA)

        def _fetch_pl_batch(y: int, m: int, d_list: List[int], h_list: List[int]) -> Path:
            # Check legacy per-day cache in local cache_dir first (zero re-download if already fetched!)
            if len(d_list) == 1:
                leg = cache_dir / f"cerra_pl_{y:04d}{m:02d}{d_list[0]:02d}.grib2"
                if leg.exists() and leg.stat().st_size >= 10_000:
                    print(f"[CERRA] Using cached {leg.name}", flush=True)
                    return leg
            d_tag = f"{d_list[0]:02d}" if len(d_list) == 1 else f"{d_list[0]:02d}-{d_list[-1]:02d}"
            h_tag = "-".join(f"{h:02d}" for h in h_list)
            fname = f"cerra_pl_{y:04d}{m:02d}_{d_tag}_h{h_tag}_{nlev_req}L.grib2"
            dst = shared_cache / fname
            if dst.exists() and dst.stat().st_size >= 10_000:
                print(f"[CERRA] Using shared cached {dst.name}", flush=True)
                return dst
            print(
                f"[CERRA] Requesting 1 single-pass MARS batch ({nlev_req} levs x 4 vars, "
                f"{y:04d}-{m:02d} days={[f'{d:02d}' for d in d_list]} times={[f'{h:02d}Z' for h in h_list]}) from CDS...",
                flush=True,
            )
            t0 = time.perf_counter()
            tmp = dst.with_suffix(".grib2.part")
            # Only request the 4 prognostic upper-air variables actually consumed by the GPU bridge
            # (geopotential is computed hydrostatically on GPU -> saves another 20% tape read & transfer!)
            cdsapi.Client(quiet=False).retrieve(
                "reanalysis-cerra-pressure-levels",
                {
                    "data_type": ["reanalysis"],
                    "product_type": ["analysis"],
                    "variable": [
                        "relative_humidity",
                        "temperature",
                        "u_component_of_wind",
                        "v_component_of_wind",
                    ],
                    "pressure_level": [str(p) for p in CERRA_PRESSURE_LEVELS_HPA],
                    "year": [f"{y:04d}"],
                    "month": [f"{m:02d}"],
                    "day": [f"{d:02d}" for d in d_list],
                    "time": [f"{h:02d}:00" for h in h_list],
                    "data_format": "grib",
                },
                str(tmp),
            )
            tmp.replace(dst)
            print(f"  -> Saved {dst.name} ({dst.stat().st_size/(1024**2):.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
            return dst

        # Strictly sequential (1 CDS request at a time) so ECMWF anti-burst never throttles us
        pl_paths = [_fetch_pl_batch(y, m, dl, hl) for (y, m, dl, hl) in batches]

    # Surface + 4-layer soil: use cached cerra_sl.grib2 if present (or if CZNM_CERRA_CDS_SL=1);
    # otherwise use instant zero-queue ARCO-ERA5 2D surface + SST + 4-layer soil (faster & richer soil ICs!).
    use_cds_sl = (sl_path.exists() and sl_path.stat().st_size >= 10_000) or (os.environ.get("CZNM_CERRA_CDS_SL", "0").strip() == "1")
    sl_recs: Dict = {}
    soil_recs: Dict = {}
    if use_cds_sl:
        if not sl_path.exists() or sl_path.stat().st_size < 10_000:
            print(f"[CERRA] Requesting single levels ({len(times)} steps) from CDS...", flush=True)
            t0 = time.perf_counter()
            tmp = sl_path.with_suffix(".grib2.part")
            cdsapi.Client(quiet=False).retrieve(
                "reanalysis-cerra-single-levels",
                {
                    "level_type": "surface_or_atmosphere",
                    "data_type": ["reanalysis"],
                    "product_type": ["analysis"],
                    "variable": [
                        "surface_pressure",
                        "mean_sea_level_pressure",
                        "2m_temperature",
                        "skin_temperature",
                        "snow_depth_water_equivalent",
                        "orography",
                        "land_sea_mask",
                    ],
                    **facets,
                    "data_format": "grib",
                },
                str(tmp),
            )
            tmp.replace(sl_path)
            print(f"  -> Saved {sl_path.name} ({sl_path.stat().st_size/(1024**2):.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
        sl_recs, _ = _decode_grib_messages(sl_path)
        if soil_path.exists() and soil_path.stat().st_size > 1000:
            soil_recs, _ = _decode_grib_messages(soil_path)

    print("[CERRA] Decoding 5.5 km pressure-level GRIB2 fields via eccodes...", flush=True)
    pl_recs: Dict = {}
    grid_meta: Dict = {}
    for pp in pl_paths:
        recs_i, meta_i = _decode_grib_messages(pp)
        for dt_k, rdict in recs_i.items():
            pl_recs.setdefault(dt_k, {}).update(rdict)
        if not grid_meta:
            grid_meta = meta_i

    ny, nx = grid_meta["ny"], grid_meta["nx"]
    lat_2d = grid_meta["lat_2d"]
    lon_2d = grid_meta["lon_2d"]

    arco_sfc_by_dt: Dict[datetime, Dict] = {}
    if not use_cds_sl:
        arco_sfc_by_dt = _fetch_arco_surface_for_cerra(times, lat_2d, lon_2d, cache_dir)
    uv_grid_rel = bool(grid_meta.get("uv_relative_to_grid", 0))
    if uv_grid_rel and "lcc" in grid_meta:
        lcc = grid_meta["lcc"]
        t1_r, t2_r = np.radians(lcc["lat_1"]), np.radians(lcc["lat_2"])
        n_c = np.sin(t1_r) if abs(t1_r - t2_r) < 1e-7 else (
            np.log(np.cos(t1_r) / np.cos(t2_r)) / np.log(np.tan(0.25*np.pi + 0.5*t2_r) / np.tan(0.25*np.pi + 0.5*t1_r))
        )
        dlam = np.radians(((lon_2d.astype(np.float64) - lcc["lon_0"] + 180.0) % 360.0) - 180.0)
        alpha = n_c * dlam
        cos_rot = np.cos(alpha).astype(np.float32)
        sin_rot = np.sin(alpha).astype(np.float32)
        print(f"  -> CERRA winds are grid-relative (uvRelativeToGrid=1): rotating to Earth-relative (lon_0={lcc['lon_0']}E)", flush=True)
    else:
        cos_rot = sin_rot = None

    # Find static orography / lsm across any timestamp in sl_recs
    zs_static = None
    lsm_static = None
    for dt_k, rdict in sl_recs.items():
        for (sn, _), arr in rdict.items():
            if sn in ("orog", "z", "h") and zs_static is None:
                zs_static = (arr / 9.80665).astype(np.float32) if sn == "z" else arr.astype(np.float32)
            elif sn in ("lsm",) and lsm_static is None:
                lsm_static = np.clip(arr, 0.0, 1.0).astype(np.float32)
    if zs_static is None:
        zs_static = np.zeros((ny, nx), dtype=np.float32)
    if lsm_static is None:
        lsm_static = np.ones((ny, nx), dtype=np.float32)

    # Auto-detect the exact set of pressure levels present in decoded GRIB2 files
    # (works seamlessly with both new 14-level files and previously cached 21-level files!)
    first_pr = pl_recs.get(times[0], {})
    avail_t_levs = sorted({lev for (sn, lev) in first_pr.keys() if sn == "t" and lev > 0})
    p_levs_hpa = avail_t_levs if len(avail_t_levs) >= 8 else sorted(CERRA_PRESSURE_LEVELS_HPA)
    p_levs_pa = np.array([p * 100.0 for p in p_levs_hpa], dtype=np.float32)
    nlev = len(p_levs_hpa)

    def _pick(rdict, names, level=None):
        for nm in names:
            if level is not None and (nm, level) in rdict:
                return rdict[(nm, level)]
            if level is None:
                for (sn, _), arr in rdict.items():
                    if sn == nm:
                        return arr
        return None

    frames: List[Dict] = []
    for idx_t, dt in enumerate(times):
        if dt not in pl_recs:
            raise KeyError(f"CERRA timestamp {dt:%Y-%m-%d %H:%M}Z missing in decoded PL GRIB2 files!")
        if use_cds_sl and dt not in sl_recs:
            raise KeyError(f"CERRA timestamp {dt:%Y-%m-%d %H:%M}Z missing in decoded SL GRIB2 file!")
        pr = pl_recs[dt]
        sr = sl_recs.get(dt, {})
        asf = arco_sfc_by_dt.get(dt)

        T_3d = np.empty((nlev, ny, nx), dtype=np.float32)
        qv_3d = np.empty((nlev, ny, nx), dtype=np.float32)
        u_3d = np.empty((nlev, ny, nx), dtype=np.float32)
        v_3d = np.empty((nlev, ny, nx), dtype=np.float32)
        z_3d = np.empty((nlev, ny, nx), dtype=np.float32)

        for kl, phpa in enumerate(p_levs_hpa):
            tk = _pick(pr, ("t",), phpa)
            rk = _pick(pr, ("r",), phpa)
            uk = _pick(pr, ("u",), phpa)
            vk = _pick(pr, ("v",), phpa)
            zk = _pick(pr, ("z", "gh"), phpa)
            if tk is None or rk is None or uk is None or vk is None:
                raise KeyError(f"Missing CERRA PL field at {dt} {phpa} hPa (keys={sorted(pr.keys())[:10]})")
            T_3d[kl] = tk
            qv_3d[kl] = _rh_to_qv(rk, tk, p_levs_pa[kl])
            if cos_rot is not None:
                # Inverse of grid rotation: u_E = u_g*cos + v_g*sin, v_E = -u_g*sin + v_g*cos
                u_3d[kl] = uk * cos_rot + vk * sin_rot
                v_3d[kl] = -uk * sin_rot + vk * cos_rot
            else:
                u_3d[kl] = uk
                v_3d[kl] = vk
            if zk is not None:
                z_3d[kl] = (zk / 9.80665) if float(np.nanmax(zk)) > 50000.0 else zk
            else:
                z_3d[kl] = 0.0

        if asf is not None:
            ps = asf["ps"]
            mslp = asf["mslp"]
            t2m = asf["t2m"]
            skt = asf["skt"]
            sst = asf["sst"]
            swe = asf["snow_we"]
            zs_frame = asf["zs_src"]
            lsm_frame = asf["lsm_src"]
            soil_depths = asf.get("soil_depths_m")
            soil_t = asf.get("soil_t")
            soil_m = asf.get("soil_m")
        else:
            ps = _pick(sr, ("sp", "pres"))
            mslp = _pick(sr, ("msl", "prmsl"))
            t2m = _pick(sr, ("2t", "t2m"))
            skt = _pick(sr, ("skt", "t"))
            swe = _pick(sr, ("sd", "sde", "swe", "rsn"))
            sst = None
            zs_frame = zs_static
            lsm_frame = lsm_static
            if ps is None:
                raise KeyError(f"Missing surface_pressure in CERRA SL at {dt} (keys={sorted(sr.keys())})")
            if t2m is None:
                t2m = T_3d[-1].copy()
            if skt is None:
                skt = t2m.copy()
            skt = np.where(np.isfinite(skt) & (skt > 180.0), skt, t2m).astype(np.float32)

            soil_t = soil_m = soil_depths = None
            if idx_t == 0 and dt in soil_recs:
                s0 = soil_recs[dt]
                st_top = _pick(s0, ("sot", "stl1", "st", "t"))
                sm_top = _pick(s0, ("vsw", "swvl1", "sm"))
                if st_top is not None:
                    st_clean = np.where(np.isfinite(st_top) & (st_top > 180.0), st_top, skt).astype(np.float32)
                    soil_depths = np.array([0.05], dtype=np.float32)
                    soil_t = st_clean[None, :, :]
                if sm_top is not None:
                    sm_clean = np.where(np.isfinite(sm_top) & (sm_top >= 0.0), sm_top, 0.28).astype(np.float32)
                    soil_m = np.clip(sm_clean, 0.04, 0.55)[None, :, :]

        frames.append({
            "source": "cerra",
            "grid_type": "lcc",
            "valid_dt": dt,
            "lat_2d": lat_2d,
            "lon_2d": lon_2d,
            "lcc_meta": grid_meta.get("lcc"),
            "p_levels_pa": p_levs_pa,
            "T": T_3d,
            "qv": qv_3d,
            "u": u_3d,
            "v": v_3d,
            "z": z_3d,
            "qc": None,
            "qi": None,
            "ps": ps.astype(np.float32),
            "mslp": mslp.astype(np.float32) if mslp is not None else None,
            "zs_src": zs_frame,
            "lsm_src": lsm_frame,
            "t2m": t2m.astype(np.float32),
            "skt": skt.astype(np.float32),
            "sst": sst.astype(np.float32) if sst is not None else None,
            "snow_we": np.clip(np.nan_to_num(swe, nan=0.0), 0.0, 5000.0).astype(np.float32) if swe is not None else None,
            "soil_depths_m": soil_depths,
            "soil_t": soil_t,
            "soil_m": soil_m,
        })

    print(f"[CERRA] Decoded {len(frames)} frames ({nx}x{ny}x{nlev}, {times[0]:%Y-%m-%d %H}Z..{times[-1]:%Y-%m-%d %H}Z)", flush=True)
    return frames
