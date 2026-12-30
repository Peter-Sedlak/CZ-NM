"""
Regional/Historic/fetch_gfs.py - Global NCEP GFS & GDAS/FNL Historical & Live Fetcher (1999-Present)

Zero-login, worldwide NCEP fetcher powering:
  1. 'gfs'     (Forecast Mode): True operational 0.25 deg forecast chain from a single init cycle
               (f000, f003, f006, ..., f{hours}) — 2015-present historical & live worldwide runs!
  2. 'gfs_anl' (GFS Analysis Mode): 6-hourly GFS 0.25 deg f000 analyses (2015-present).
  3. 'fnl'     (NCEP GDAS/FNL Final Analyses, 1999-present):
               - 2015-07-08 -> present: UCAR GDEX `d083003` 0.25 deg GDAS/FNL (6h f00 / 3h f00+f03)
               - 1999-07-30 -> 2015-07-07: UCAR GDEX `d083002` 1.0 deg FNL (6h GRIB2 >=2007-12-06, GRIB1 earlier)

Crops each global GRIB immediately to the target regional bounding box (with full 0E / 180E wrap)
and caches compact `.npz` ReanalysisFrames (~3-6 MB/frame), deleting temporary full GDEX GRIBs
immediately so disk stays tiny.
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cfgrib
import numpy as np
import requests

GFS_SOIL_DEPTHS_M = np.array([0.05, 0.25, 0.70, 1.50], dtype=np.float32)
FNL_0P25_START = datetime(2015, 7, 8, 0, 0)
FNL_GRIB2_START = datetime(2007, 12, 6, 12, 0)
FNL_1P0_START = datetime(1999, 7, 30, 18, 0)

# Standard GFS pressure levels from 50 hPa down to 1000 hPa
GFS_PL_HPA = [
    50, 70, 100, 150, 200, 250, 300, 350, 400, 450, 500,
    550, 600, 650, 700, 750, 800, 850, 900, 925, 950, 975, 1000,
]
_GFS_PL_SET = {f"{p} mb" for p in GFS_PL_HPA}
_GFS_SOIL_LEVS = {
    "0-0.1 m below ground",
    "0.1-0.4 m below ground",
    "0.4-1 m below ground",
    "1-2 m below ground",
}


def _fetch_grib_via_idx(base_url: str, target_grib: Path, include_soil_clouds: bool = True) -> Path:
    """Fast partial GRIB2 download via .idx byte-range requests (~35-45 MB instead of 500 MB)."""
    idx_url = base_url + ".idx"
    r_idx = requests.get(idx_url, timeout=25)
    r_idx.raise_for_status()
    records = []
    for line in r_idx.text.splitlines():
        parts = line.split(":")
        if len(parts) >= 5:
            try:
                records.append((int(parts[1]), parts[3].strip(), parts[4].strip()))
            except ValueError:
                continue
    if not records:
        raise RuntimeError(f"Empty .idx at {idx_url}")

    iso_vars = {"TMP", "UGRD", "VGRD", "SPFH", "RH", "HGT"}
    if include_soil_clouds:
        iso_vars.add("CLWMR")
    sfc_vars = {"PRES", "HGT", "TMP", "LAND", "WEASD"}

    ranges: List[Tuple[int, Optional[int]]] = []
    for i, (start, var, lev) in enumerate(records):
        want = (
            (var in iso_vars and lev in _GFS_PL_SET)
            or (var in sfc_vars and lev == "surface")
            or (var == "PRMSL" and lev == "mean sea level")
            or (var == "TMP" and lev == "2 m above ground")
            or (include_soil_clouds and var in ("TSOIL", "SOILW") and lev in _GFS_SOIL_LEVS)
        )
        if not want:
            continue
        end = records[i + 1][0] - 1 if i + 1 < len(records) else None
        if ranges and ranges[-1][1] is not None and ranges[-1][1] + 1 == start:
            ranges[-1] = (ranges[-1][0], end)
        else:
            ranges.append((start, end))

    if not ranges:
        raise RuntimeError(f"No matching GFS records in {idx_url}")

    sess = requests.Session()
    def _get_rng(rng: Tuple[int, Optional[int]]) -> bytes:
        s, e = rng
        hdr = {"Range": f"bytes={s}-{e}" if e is not None else f"bytes={s}-"}
        resp = sess.get(base_url, headers=hdr, timeout=60)
        resp.raise_for_status()
        return resp.content

    with ThreadPoolExecutor(max_workers=8) as ex:
        chunks = list(ex.map(_get_rng, ranges))

    tmp = target_grib.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        for c in chunks:
            f.write(c)
    tmp.replace(target_grib)
    return target_grib


def _fetch_grib_gdex(cycle_dt: datetime, fhour: int, target_grib: Path) -> Path:
    """Download full GFS 0.25 deg GRIB2 from UCAR GDEX d084001 (2015-01-15 -> present, zero-login)."""
    dstr = cycle_dt.strftime("%Y%m%d")
    cstr = cycle_dt.strftime("%H")
    fstr = f"f{int(fhour):03d}"
    rel = f"d084001/{dstr[:4]}/{dstr}/gfs.0p25.{dstr}{cstr}.{fstr}.grib2"
    mirrors = [
        f"https://osdf-director.osg-htc.org/ncar/gdex/{rel}",
        f"https://data.gdex.ucar.edu/{rel}",
    ]
    last_err = None
    for url in mirrors:
        try:
            tmp = target_grib.with_suffix(".tmp")
            total = 0
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            if total < 5 * 1024 * 1024:
                raise RuntimeError(f"GDEX file too small ({total} B)")
            tmp.replace(target_grib)
            return target_grib
        except Exception as e:
            last_err = e
    raise RuntimeError(f"UCAR GDEX d084001 failed for {dstr} {cstr}Z {fstr}: {last_err}")


def _download_gfs_grib(cycle_dt: datetime, fhour: int, target_grib: Path, include_soil_clouds: bool) -> Tuple[Path, str]:
    """
    Download one GFS 0.25 deg GRIB2 with live-vs-historical priority:
      - Live / Recent (<= 10 days old): NCEP NOMADS .idx FIRST (updates immediately!) -> AWS S3 .idx -> UCAR GDEX d084001
      - Historical (> 10 days old)    : AWS S3 .idx (2021-02-26+, ~40 MB fast) -> UCAR GDEX d084001 (2015-01-15+, zero-login)
    """
    dstr = cycle_dt.strftime("%Y%m%d")
    cstr = cycle_dt.strftime("%H")
    fstr = f"f{int(fhour):03d}"

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    age_days = (now_utc - cycle_dt).total_seconds() / 86400.0
    nom_base = f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{dstr}/{cstr}/atmos/gfs.t{cstr}z.pgrb2.0p25.{fstr}"
    s3_base  = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{dstr}/{cstr}/atmos/gfs.t{cstr}z.pgrb2.0p25.{fstr}"

    errs = []
    if age_days <= 10.0:
        # Live / recent cycle: NOMADS first for immediate availability!
        try:
            return _fetch_grib_via_idx(nom_base, target_grib, include_soil_clouds=include_soil_clouds), "NOMADS-Live(.idx)"
        except Exception as e:
            errs.append(f"NOMADS: {e}")
        try:
            return _fetch_grib_via_idx(s3_base, target_grib, include_soil_clouds=include_soil_clouds), "AWS-S3(.idx)"
        except Exception as e:
            errs.append(f"AWS-S3: {e}")
        try:
            return _fetch_grib_gdex(cycle_dt, fhour, target_grib), "UCAR-GDEX(d084001)"
        except Exception as e:
            errs.append(f"GDEX: {e}")
    else:
        # Historical cycle (> 10 days old): skip NOMADS; AWS S3 fast byte-range (2021+) -> UCAR GDEX d084001 (2015+)
        if cycle_dt >= datetime(2021, 2, 26, 0, 0):
            try:
                return _fetch_grib_via_idx(s3_base, target_grib, include_soil_clouds=include_soil_clouds), "AWS-S3(.idx)"
            except Exception as e:
                errs.append(f"AWS-S3: {e}")
        try:
            return _fetch_grib_gdex(cycle_dt, fhour, target_grib), "UCAR-GDEX(d084001)"
        except Exception as e:
            errs.append(f"GDEX: {e}")

    raise RuntimeError(f"All GFS backends failed for {dstr} {cstr}Z {fstr} ({'; '.join(errs)})")


def _crop_latlon_indices(lat_full: np.ndarray, lon_full: np.ndarray, lat_bounds: Tuple[float, float], lon_bounds: Tuple[float, float], pad_deg: float = 3.0):
    """Build ascending lat_1d, continuous ascending lon_1d (handles 0E & 180E wrap), and gather indices."""
    lat_lo = max(-90.0, float(lat_bounds[0]) - pad_deg)
    lat_hi = min(90.0, float(lat_bounds[1]) + pad_deg)
    iy = np.where((lat_full >= lat_lo) & (lat_full <= lat_hi))[0]
    if lat_full[0] > lat_full[-1]:
        iy = iy[::-1].copy()
    lat_1d = lat_full[iy].astype(np.float32)

    lon_lo = float(lon_bounds[0]) - pad_deg
    lon_hi = float(lon_bounds[1]) + pad_deg
    dlon = float(abs(lon_full[1] - lon_full[0]))
    j_start = int(np.floor(lon_lo / dlon))
    j_end = int(np.ceil(lon_hi / dlon))
    j_seq = np.arange(j_start, j_end + 1, dtype=np.int64)
    nlon = len(lon_full)
    ix = (j_seq % nlon).astype(np.int64)
    lon_1d = (j_seq * dlon).astype(np.float32)
    return lat_1d, lon_1d, iy, ix


def _parse_gfs_grib_to_frame(
    grib_path: Path,
    valid_dt: datetime,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    source_label: str,
    include_soil_clouds: bool = True,
) -> Dict:
    """Decode GFS 0.25 deg GRIB2 (either .idx subset or full UCAR GDEX d084001) into standardized ReanalysisFrame."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})

    pl_t = None
    pl_u = None
    pl_v = None
    pl_q = None
    pl_r = None
    pl_z = None
    pl_clw = None
    sfc: Dict[str, np.ndarray] = {}
    t2m_full = None
    mslp_full = None
    soil_t_full = None
    soil_m_full = None
    lat_full = None
    lon_full = None

    for ds in datasets:
        if lat_full is None and "latitude" in ds.coords and "longitude" in ds.coords:
            lat_full = np.asarray(ds["latitude"].values, dtype=np.float32)
            lon_full = np.asarray(ds["longitude"].values, dtype=np.float32)

        if "isobaricInhPa" in ds.coords and ds["isobaricInhPa"].ndim >= 1:
            nlev = int(ds["isobaricInhPa"].size)
            # Track t, u, v independently: pre-GFSv16 (<=2021) splits them across separate cfgrib datasets
            if "t" in ds and (pl_t is None or nlev > int(pl_t["isobaricInhPa"].size)):
                pl_t = ds
            if "u" in ds and (pl_u is None or nlev > int(pl_u["isobaricInhPa"].size)):
                pl_u = ds
            if "v" in ds and (pl_v is None or nlev > int(pl_v["isobaricInhPa"].size)):
                pl_v = ds
            if "gh" in ds and (pl_z is None or nlev > int(pl_z["isobaricInhPa"].size)):
                pl_z = ds
            if "q" in ds and (pl_q is None or nlev > int(pl_q["isobaricInhPa"].size)):
                pl_q = ds
            if "r" in ds and (pl_r is None or nlev > int(pl_r["isobaricInhPa"].size)):
                pl_r = ds
            if include_soil_clouds and "clwmr" in ds and (pl_clw is None or nlev > int(pl_clw["isobaricInhPa"].size)):
                pl_clw = ds

        if "surface" in ds.coords:
            for k in ("sp", "orog", "t", "lsm", "sdwe"):
                if k in ds and k not in sfc:
                    sfc[k] = np.asarray(ds[k].values, dtype=np.float32)
        if "meanSea" in ds.coords and "prmsl" in ds and mslp_full is None:
            mslp_full = np.asarray(ds["prmsl"].values, dtype=np.float32)
        if "heightAboveGround" in ds.coords and "t2m" in ds and t2m_full is None:
            t2m_full = np.asarray(ds["t2m"].values, dtype=np.float32)
        if include_soil_clouds and "depthBelowLandLayer" in ds.coords:
            st_var = "st" if "st" in ds else ("t" if "t" in ds else None)
            sm_var = "soilw" if "soilw" in ds else ("vsw" if "vsw" in ds else None)
            if st_var or sm_var:
                d_vals = np.atleast_1d(np.asarray(ds["depthBelowLandLayer"].values, dtype=np.float32))
                order_s = np.argsort(d_vals)
                if len(order_s) >= 2:
                    if st_var and soil_t_full is None:
                        soil_t_full = np.asarray(ds[st_var].values, dtype=np.float32)[order_s[:4]]
                    if sm_var and soil_m_full is None:
                        soil_m_full = np.asarray(ds[sm_var].values, dtype=np.float32)[order_s[:4]]

    if pl_t is None or pl_u is None or pl_v is None or lat_full is None or lon_full is None:
        raise RuntimeError(f"Failed to locate GFS isobaric t/u/v in {grib_path}")

    lat_1d, lon_1d, iy, ix = _crop_latlon_indices(lat_full, lon_full, lat_bounds, lon_bounds, pad_deg=3.0)
    def crop2(arr2: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr2[np.ix_(iy, ix)], dtype=np.float32)

    t_map = {round(float(p), 2): i for i, p in enumerate(pl_t["isobaricInhPa"].values)}
    u_map = {round(float(p), 2): i for i, p in enumerate(pl_u["isobaricInhPa"].values)}
    v_map = {round(float(p), 2): i for i, p in enumerate(pl_v["isobaricInhPa"].values)}
    common_plevs = sorted(p for p in (set(t_map) & set(u_map) & set(v_map)) if 49.0 <= p <= 1001.0)
    if not common_plevs:
        raise RuntimeError(f"No common GFS isobaric pressure levels in [50..1000] hPa for t/u/v in {grib_path}")
    plev_hpa = np.array(common_plevs, dtype=np.float32)
    p_levels_pa = (plev_hpa * 100.0).astype(np.float32)
    nlev = len(common_plevs)
    ny_c, nx_c = len(lat_1d), len(lon_1d)

    z_map = {round(float(p), 2): i for i, p in enumerate(pl_z["isobaricInhPa"].values)} if pl_z is not None else {}
    q_map = {round(float(p), 2): i for i, p in enumerate(pl_q["isobaricInhPa"].values)} if pl_q is not None else {}
    r_map = {round(float(p), 2): i for i, p in enumerate(pl_r["isobaricInhPa"].values)} if pl_r is not None else {}
    c_map = {round(float(p), 2): i for i, p in enumerate(pl_clw["isobaricInhPa"].values)} if pl_clw is not None else {}

    T3 = np.empty((nlev, ny_c, nx_c), dtype=np.float32)
    U3 = np.empty((nlev, ny_c, nx_c), dtype=np.float32)
    V3 = np.empty((nlev, ny_c, nx_c), dtype=np.float32)
    Z3 = np.empty((nlev, ny_c, nx_c), dtype=np.float32)
    Q3 = np.empty((nlev, ny_c, nx_c), dtype=np.float32)
    QC3 = np.zeros((nlev, ny_c, nx_c), dtype=np.float32) if (include_soil_clouds and pl_clw is not None) else None

    for k, pk in enumerate(common_plevs):
        p_h = float(pk)
        tk = crop2(pl_t["t"].values[t_map[pk]])
        T3[k] = tk
        U3[k] = crop2(pl_u["u"].values[u_map[pk]])
        V3[k] = crop2(pl_v["v"].values[v_map[pk]])
        if pk in z_map:
            Z3[k] = crop2(pl_z["gh"].values[z_map[pk]])
        else:
            Z3[k] = 44330.0 * (1.0 - (p_h / 1013.25) ** 0.1903)
        if pk in q_map:
            Q3[k] = np.clip(np.nan_to_num(crop2(pl_q["q"].values[q_map[pk]]), nan=1e-7), 1e-7, 0.05)
        elif pk in r_map:
            rh = np.clip(np.nan_to_num(crop2(pl_r["r"].values[r_map[pk]]), nan=10.0), 0.0, 105.0) * 0.01
            es = 611.2 * np.exp(17.67 * (tk - 273.15) / np.maximum(tk - 29.65, 1.0))
            e_pa = np.minimum(rh * es, 0.5 * p_h * 100.0)
            Q3[k] = np.clip(0.622 * e_pa / np.maximum(p_h * 100.0 - 0.378 * e_pa, 1.0), 1e-7, 0.05)
        else:
            Q3[k] = 3.0e-6
        if QC3 is not None and pk in c_map:
            QC3[k] = np.clip(np.nan_to_num(crop2(pl_clw["clwmr"].values[c_map[pk]]), nan=0.0), 0.0, 0.02)

    ps = crop2(sfc["sp"]) if "sp" in sfc else np.full((ny_c, nx_c), 101325.0, dtype=np.float32)
    zs_src = crop2(sfc["orog"]) if "orog" in sfc else np.zeros((ny_c, nx_c), dtype=np.float32)
    lsm_src = np.clip(np.nan_to_num(crop2(sfc["lsm"]), nan=0.0), 0.0, 1.0) if "lsm" in sfc else np.ones((ny_c, nx_c), dtype=np.float32)
    skt = crop2(sfc["t"]) if "t" in sfc else (crop2(t2m_full) if t2m_full is not None else T3[-1].copy())
    t2m = crop2(t2m_full) if t2m_full is not None else skt.copy()
    mslp = crop2(mslp_full) if mslp_full is not None else ps.copy()
    swe = np.clip(np.nan_to_num(crop2(sfc["sdwe"]), nan=0.0), 0.0, 5000.0) if "sdwe" in sfc else np.zeros((ny_c, nx_c), dtype=np.float32)
    # Ocean SST from GFS surface temperature over water cells
    sst = np.where((lsm_src < 0.5) & np.isfinite(skt) & (skt > 265.0) & (skt < 318.0), skt, np.nan).astype(np.float32)

    soil_t = soil_m = soil_depths = None
    if include_soil_clouds and soil_t_full is not None and soil_m_full is not None:
        n_s = min(int(soil_t_full.shape[0]), int(soil_m_full.shape[0]))
        if n_s == 4:
            soil_depths = GFS_SOIL_DEPTHS_M.copy()
        elif n_s == 2:
            soil_depths = np.array([0.05, 1.05], dtype=np.float32)
        else:
            soil_depths = np.linspace(0.05, 1.50, n_s, dtype=np.float32)
        soil_t = np.stack([crop2(soil_t_full[k]) for k in range(n_s)], axis=0)
        soil_m = np.stack([crop2(soil_m_full[k]) for k in range(n_s)], axis=0)
        soil_t = np.where(np.isfinite(soil_t) & (soil_t > 180.0), soil_t, skt[None, :, :]).astype(np.float32)
        soil_m = np.clip(np.nan_to_num(soil_m, nan=0.28), 0.02, 0.70).astype(np.float32)

    return {
        "source": source_label,
        "grid_type": "latlon",
        "valid_dt": valid_dt,
        "lat_1d": lat_1d,
        "lon_1d": lon_1d,
        "p_levels_pa": p_levels_pa,
        "T": T3,
        "qv": Q3,
        "u": U3,
        "v": V3,
        "z": Z3,
        "qc": QC3,
        "qi": None,
        "ps": ps,
        "mslp": mslp,
        "zs_src": zs_src,
        "lsm_src": lsm_src,
        "t2m": t2m,
        "skt": skt,
        "sst": sst,
        "snow_we": swe,
        "soil_depths_m": soil_depths,
        "soil_t": soil_t,
        "soil_m": soil_m,
    }


def _save_gfs_cache(path: Path, frame: Dict):
    payload = {
        "source": np.array(frame["source"]),
        "valid_iso": np.array(frame["valid_dt"].strftime("%Y-%m-%dT%H:%M:%S")),
        "lat_1d": frame["lat_1d"],
        "lon_1d": frame["lon_1d"],
        "p_levels_pa": frame["p_levels_pa"],
        "T": frame["T"],
        "qv": frame["qv"],
        "u": frame["u"],
        "v": frame["v"],
        "z": frame["z"],
        "ps": frame["ps"],
        "mslp": frame["mslp"],
        "zs_src": frame["zs_src"],
        "lsm_src": frame["lsm_src"],
        "t2m": frame["t2m"],
        "skt": frame["skt"],
        "sst": frame["sst"],
        "snow_we": frame["snow_we"],
    }
    for opt in ("qc", "soil_depths_m", "soil_t", "soil_m"):
        if frame.get(opt) is not None:
            payload[opt] = frame[opt]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)


def _load_gfs_cache(path: Path) -> Dict:
    with np.load(path) as z:
        dt = datetime.strptime(str(z["valid_iso"].item()), "%Y-%m-%dT%H:%M:%S")
        return {
            "source": str(z["source"].item()) if "source" in z else "gfs",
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
            "qc": np.array(z["qc"], dtype=np.float32) if "qc" in z else None,
            "qi": None,
            "ps": np.array(z["ps"], dtype=np.float32),
            "mslp": np.array(z["mslp"], dtype=np.float32) if "mslp" in z else None,
            "zs_src": np.array(z["zs_src"], dtype=np.float32),
            "lsm_src": np.array(z["lsm_src"], dtype=np.float32),
            "t2m": np.array(z["t2m"], dtype=np.float32),
            "skt": np.array(z["skt"], dtype=np.float32),
            "sst": np.array(z["sst"], dtype=np.float32) if "sst" in z else None,
            "snow_we": np.array(z["snow_we"], dtype=np.float32) if "snow_we" in z else None,
            "soil_depths_m": np.array(z["soil_depths_m"], dtype=np.float32) if "soil_depths_m" in z else None,
            "soil_t": np.array(z["soil_t"], dtype=np.float32) if "soil_t" in z else None,
            "soil_m": np.array(z["soil_m"], dtype=np.float32) if "soil_m" in z else None,
        }


def fetch_gfs_frames(
    start_dt: datetime,
    hours: int,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    cache_dir: Path,
    cadence_h: int = 3,
    mode: str = "forecast",
    keep_grib: bool = False,
) -> List[Dict]:
    """
    Fetch standardized 0.25 deg GFS ReanalysisFrames for Regional/Historic/LES LBCs.

    Args:
      mode='forecast': True operational GFS forecast chain (f000, f003, f006, ...) from start_dt.
      mode='analysis': 6-hourly GFS f000 analyses across start_dt .. start_dt+hours.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mode = mode.strip().lower()

    if mode == "analysis":
        step_h = max(6, int(cadence_h))
        if step_h % 6 != 0:
            step_h = 6
        req_list = []
        h = 0
        while h <= hours:
            dt = start_dt + timedelta(hours=h)
            req_list.append((dt, 0, dt))
            h += step_h
        if req_list[-1][2] < start_dt + timedelta(hours=hours):
            dt_end = start_dt + timedelta(hours=hours)
            # Round up to next 6Z analysis
            rem = (6 - (dt_end.hour % 6)) % 6
            dt_end = dt_end + timedelta(hours=rem)
            req_list.append((dt_end, 0, dt_end))
        src_lbl = "gfs_anl"
    else:
        # Operational forecast chain: start_dt must be 00/06/12/18Z (snap to cycle + offset fhour if needed)
        rem_h = start_dt.hour % 6
        cycle_dt = start_dt - timedelta(hours=rem_h)
        f0 = rem_h
        step_h = max(3, int(cadence_h))
        req_list = []
        h = 0
        while h <= hours:
            req_list.append((cycle_dt, f0 + h, start_dt + timedelta(hours=h)))
            h += step_h
        if req_list[-1][2] < start_dt + timedelta(hours=hours):
            req_list.append((cycle_dt, f0 + hours, start_dt + timedelta(hours=hours)))
        src_lbl = "gfs"

    print(
        f"[GFS 0.25° ({mode})] Fetching {len(req_list)} frames "
        f"({start_dt:%Y-%m-%d %H}Z + {hours}h, cadence={step_h}h) via AWS S3 / UCAR GDEX d084001...",
        flush=True,
    )

    frames: List[Dict] = []
    for idx, (cyc_dt, fh, valid_dt) in enumerate(req_list):
        cfile = cache_dir / f"gfs_{src_lbl}_{cyc_dt:%Y%m%d_%H}Z_f{fh:03d}.npz"
        if cfile.exists() and cfile.stat().st_size > 100_000:
            fr = _load_gfs_cache(cfile)
            frames.append(fr)
            print(f"  [{idx+1:2d}/{len(req_list)}] cached  {valid_dt:%Y-%m-%d %H:%M}Z (f{fh:03d})", flush=True)
            continue

        t0 = time.perf_counter()
        grib_tmp = cache_dir / f"raw_{cyc_dt:%Y%m%d_%H}Z_f{fh:03d}.grib2"
        grib_path, backend = _download_gfs_grib(cyc_dt, fh, grib_tmp, include_soil_clouds=(idx == 0))
        sz_mb = grib_path.stat().st_size / (1024 ** 2)
        fr = _parse_gfs_grib_to_frame(
            grib_path, valid_dt=valid_dt, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
            source_label=src_lbl, include_soil_clouds=(idx == 0),
        )
        _save_gfs_cache(cfile, fr)
        if not keep_grib:
            try:
                grib_path.unlink()
            except OSError:
                pass
        frames.append(fr)
        print(
            f"  [{idx+1:2d}/{len(req_list)}] fetched {valid_dt:%Y-%m-%d %H:%M}Z (f{fh:03d}) "
            f"[{backend}, {sz_mb:.1f} MB -> {cfile.stat().st_size/(1024**2):.1f} MB crop, {time.perf_counter()-t0:.1f}s]",
            flush=True,
        )

    return frames


def _download_gdex_rel(rel_path: str, target_grib: Path, min_bytes: int = 2 * 1024 * 1024) -> Path:
    """Download a GRIB file from UCAR GDEX (data.gdex.ucar.edu primary -> OSDF CDN fallback)."""
    mirrors = [
        f"https://data.gdex.ucar.edu/{rel_path}",
        f"https://osdf-director.osg-htc.org/ncar/gdex/{rel_path}",
    ]
    last_err = None
    for url in mirrors:
        try:
            tmp = target_grib.with_suffix(".tmp")
            total = 0
            with requests.get(url, stream=True, timeout=(15, 180)) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            if total < min_bytes:
                raise RuntimeError(f"GDEX file too small ({total} B)")
            tmp.replace(target_grib)
            return target_grib
        except Exception as e:
            last_err = e
    raise RuntimeError(f"UCAR GDEX failed for {rel_path}: {last_err}")


def _download_fnl_grib(valid_dt: datetime, target_grib: Path) -> Tuple[Path, str]:
    """
    Download one NCEP GDAS/FNL global analysis GRIB from UCAR GDEX (zero-login):
      - >= 2015-07-08 00Z: d083003 (0.25 deg GDAS/FNL; 00/06/12/18Z -> f00, 03/09/15/21Z -> prev 6Z f03)
      - 1999-07-30 .. 2015-07-07 (or fallback): d083002 (1.0 deg FNL; GRIB2 >= 2007-12-06 12Z, GRIB1 earlier)
    """
    errs = []
    if valid_dt >= FNL_0P25_START:
        rem_h = valid_dt.hour % 6
        if rem_h in (0, 3):
            cyc_dt = valid_dt - timedelta(hours=rem_h)
            fstr = f"f{rem_h:02d}"
            y = cyc_dt.strftime("%Y")
            ym = cyc_dt.strftime("%Y%m")
            ymd_h = cyc_dt.strftime("%Y%m%d%H")
            rel = f"d083003/{y}/{ym}/gdas1.fnl0p25.{ymd_h}.{fstr}.grib2"
            try:
                return _download_gdex_rel(rel, target_grib, min_bytes=5 * 1024 * 1024), f"UCAR-GDEX(d083003 0.25° {fstr})"
            except Exception as e:
                errs.append(f"d083003: {e}")

    # d083002 1.0 deg FNL (6-hourly 00/06/12/18Z only)
    if valid_dt.hour % 6 == 0 and valid_dt >= FNL_1P0_START:
        y = valid_dt.strftime("%Y")
        m = valid_dt.strftime("%m")
        ymd = valid_dt.strftime("%Y%m%d")
        hh = valid_dt.strftime("%H")
        if valid_dt >= FNL_GRIB2_START:
            rel = f"d083002/grib2/{y}/{y}.{m}/fnl_{ymd}_{hh}_00.grib2"
            lbl = "UCAR-GDEX(d083002 1.0° GRIB2)"
        else:
            rel = f"d083002/grib1/{y}/{y}.{m}/fnl_{ymd}_{hh}_00.grib1"
            lbl = "UCAR-GDEX(d083002 1.0° GRIB1)"
        try:
            return _download_gdex_rel(rel, target_grib, min_bytes=1 * 1024 * 1024), lbl
        except Exception as e:
            errs.append(f"d083002: {e}")

    raise RuntimeError(f"All NCEP FNL backends failed for {valid_dt:%Y-%m-%d %H}Z ({'; '.join(errs)})")


def fetch_fnl_frames(
    start_dt: datetime,
    hours: int,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    cache_dir: Path,
    cadence_h: int = 6,
    keep_grib: bool = False,
) -> List[Dict]:
    """
    Fetch standardized NCEP GDAS/FNL Final Analysis ReanalysisFrames (1999-present, zero-login):
      - >= 2015-07-08: 0.25 deg GDAS/FNL (d083003), supports 3-hourly (f00+f03) or 6-hourly (f00)
      - 1999-07-30 .. 2015-07-07: 1.0 deg FNL (d083002), 6-hourly (00/06/12/18Z)
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    is_hi_res = start_dt >= FNL_0P25_START
    if is_hi_res:
        step_h = 3 if int(cadence_h) <= 3 else 6
        if start_dt.hour % 3 != 0:
            raise ValueError(f"FNL 0.25° timestamps are 3-hourly (00/03/06/09/12/15/18/21Z); got {start_dt:%Y-%m-%d %H}Z")
    else:
        step_h = max(6, int(cadence_h))
        if step_h % 6 != 0:
            step_h = 6
        if start_dt.hour % 6 != 0:
            raise ValueError(f"Pre-2015 FNL 1.0° (d083002) analyses are 6-hourly (00/06/12/18Z); got {start_dt:%Y-%m-%d %H}Z")

    times: List[datetime] = []
    h = 0
    while h <= hours:
        times.append(start_dt + timedelta(hours=h))
        h += step_h
    end_target = start_dt + timedelta(hours=hours)
    if times[-1] < end_target:
        rem = (step_h - (end_target.hour % step_h)) % step_h
        times.append(end_target + timedelta(hours=rem))

    res_lbl = "0.25° (d083003)" if is_hi_res else "1.0° (d083002)"
    print(
        f"[NCEP FNL {res_lbl}] Fetching {len(times)} frames "
        f"({start_dt:%Y-%m-%d %H}Z + {hours}h, cadence={step_h}h) via UCAR GDEX (zero-login)...",
        flush=True,
    )

    frames: List[Dict] = []
    for idx, valid_dt in enumerate(times):
        tag_res = "0p25" if valid_dt >= FNL_0P25_START else "1p0"
        cfile = cache_dir / f"fnl_{tag_res}_{valid_dt:%Y%m%d_%H}Z.npz"
        if cfile.exists() and cfile.stat().st_size > 50_000:
            fr = _load_gfs_cache(cfile)
            frames.append(fr)
            print(f"  [{idx+1:2d}/{len(times)}] cached  {valid_dt:%Y-%m-%d %H:%M}Z ({tag_res})", flush=True)
            continue

        t0 = time.perf_counter()
        ext = ".grib2" if (valid_dt >= FNL_GRIB2_START) else ".grib1"
        grib_tmp = cache_dir / f"raw_fnl_{valid_dt:%Y%m%d_%H}Z{ext}"
        grib_path, backend = _download_fnl_grib(valid_dt, grib_tmp)
        sz_mb = grib_path.stat().st_size / (1024 ** 2)
        fr = _parse_gfs_grib_to_frame(
            grib_path, valid_dt=valid_dt, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
            source_label="fnl", include_soil_clouds=(idx == 0),
        )
        _save_gfs_cache(cfile, fr)
        if not keep_grib:
            try:
                grib_path.unlink()
            except OSError:
                pass
        frames.append(fr)
        print(
            f"  [{idx+1:2d}/{len(times)}] fetched {valid_dt:%Y-%m-%d %H:%M}Z "
            f"[{backend}, {sz_mb:.1f} MB -> {cfile.stat().st_size/(1024**2):.1f} MB crop, {time.perf_counter()-t0:.1f}s]",
            flush=True,
        )

    return frames
