"""
Regional/Historic/fetch_era5.py - Global ERA5 (0.25 deg, 1940-present) Fetcher

Two backends:
  1. 'arco' (default): Zero-login, zero-queue direct HTTPS chunk reader against Google Cloud
     Public Datasets ARCO-ERA5 (`full_37-1h-0p25deg-chunk-1.zarr-v3`, 1940-01-01 to present).
     Uses pure `requests` + `numcodecs` in parallel threads, immediately crops each chunk to the
     requested domain bounding box (with full prime-meridian & dateline wrap), and caches compact
     per-timestamp `.npz` files locally (~3-8 MB/frame).
  2. 'cds' (fallback): Copernicus Climate Data Store API (`reanalysis-era5-pressure-levels` +
     `reanalysis-era5-single-levels`) using ~/.cdsapirc.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numcodecs
import numpy as np
import requests

ARCO_ERA5_BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_EPOCH = datetime(1900, 1, 1, 0, 0)
ERA5_SOIL_DEPTHS_M = np.array([0.035, 0.175, 0.640, 1.945], dtype=np.float32)

# ERA5 pressure levels from 50 hPa down to 1000 hPa (indices 8..36 in ARCO's 37-level stack)
ERA5_PL_HPA = [
    50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500,
    550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000,
]


def _build_era5_times(start_dt: datetime, hours: int, cadence_h: int = 3) -> List[datetime]:
    step_h = max(1, int(cadence_h))
    times = []
    h = 0
    while h <= hours:
        times.append(start_dt + timedelta(hours=h))
        h += step_h
    if times[-1] < start_dt + timedelta(hours=hours):
        times.append(start_dt + timedelta(hours=hours))
    return times


class _ArcoERA5Client:
    """Fast thread-safe pure-HTTP Zarr v2 chunk reader for Google Cloud ARCO-ERA5."""

    def __init__(self, base_url: str = ARCO_ERA5_BASE):
        self.base_url = base_url.rstrip("/")
        self._meta_cache: Optional[Dict] = None
        self._lat_full: Optional[np.ndarray] = None
        self._lon_full: Optional[np.ndarray] = None
        self._lev_full: Optional[np.ndarray] = None
        self._max_t_idx: Optional[int] = None

    def _load_meta(self):
        if self._meta_cache is not None:
            return
        r = requests.get(f"{self.base_url}/.zmetadata", timeout=30)
        r.raise_for_status()
        self._meta_cache = r.json()["metadata"]
        self._lat_full = self.read_chunk("latitude", (0,)).astype(np.float32)   # 90 .. -90 (721)
        self._lon_full = self.read_chunk("longitude", (0,)).astype(np.float32)  # 0 .. 359.75 (1440)
        self._lev_full = self.read_chunk("level", (0,)).astype(np.float32)      # 1 .. 1000 (37)
        self._max_t_idx = int(self._meta_cache["temperature/.zarray"]["shape"][0]) - 1

    def read_chunk(self, var: str, indices: Tuple[int, ...], retries: int = 3) -> np.ndarray:
        assert self._meta_cache is not None
        am = self._meta_cache[f"{var}/.zarray"]
        sep = am.get("dimension_separator", ".")
        key = sep.join(str(i) for i in indices)
        url = f"{self.base_url}/{var}/{key}"
        comp = am.get("compressor")
        dtype = np.dtype(am["dtype"])
        shape = tuple(am["chunks"])

        last_err = None
        for attempt in range(retries):
            try:
                r = requests.get(url, timeout=45)
                if r.status_code == 404:
                    raise FileNotFoundError(f"ARCO-ERA5 chunk not found (404): {var}/{key}")
                r.raise_for_status()
                raw = r.content
                if comp is not None:
                    raw = numcodecs.get_codec(comp).decode(raw)
                return np.frombuffer(raw, dtype=dtype).reshape(shape)
            except FileNotFoundError:
                raise
            except Exception as e:
                last_err = e
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"Failed to fetch ARCO-ERA5 {var}/{key}: {last_err}")

    def compute_crop_indices(
        self,
        lat_bounds: Tuple[float, float],
        lon_bounds: Tuple[float, float],
        pad_deg: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute ascending lat_1d, ascending lon_1d (continuous across 0E / 180E),
        and exact source row/col gather indices into ARCO's [721, 1440] grid.
        """
        self._load_meta()
        assert self._lat_full is not None and self._lon_full is not None

        lat_lo = max(-90.0, float(lat_bounds[0]) - pad_deg)
        lat_hi = min(90.0, float(lat_bounds[1]) + pad_deg)
        # ARCO latitude is descending 90..-90; flip to ascending lat_1d
        iy = np.where((self._lat_full >= lat_lo) & (self._lat_full <= lat_hi))[0]
        iy = iy[::-1].copy()
        lat_1d = self._lat_full[iy].astype(np.float32)

        lon_lo = float(lon_bounds[0]) - pad_deg
        lon_hi = float(lon_bounds[1]) + pad_deg
        if lon_hi - lon_lo >= 350.0:
            ix = np.arange(len(self._lon_full), dtype=np.int32)
            lon_1d = self._lon_full.copy()
        else:
            # Build exact 0.25-deg continuous longitude list from lon_lo..lon_hi and map mod 360 -> ix
            i0 = int(np.floor(lon_lo * 4.0))
            i1 = int(np.ceil(lon_hi * 4.0))
            grid_q = np.arange(i0, i1 + 1, dtype=np.int32)
            lon_1d = (grid_q * 0.25).astype(np.float32)
            ix = (grid_q % 1440).astype(np.int32)
        return lat_1d, lon_1d, iy.astype(np.int32), ix

    def fetch_single_timestamp(
        self,
        dt: datetime,
        iy: np.ndarray,
        ix: np.ndarray,
        lat_1d: np.ndarray,
        lon_1d: np.ndarray,
        include_soil_and_clouds: bool = False,
        workers: int = 8,
    ) -> Dict:
        self._load_meta()
        assert self._lev_full is not None and self._max_t_idx is not None
        t_idx = int((dt - ARCO_EPOCH).total_seconds() // 3600)
        if t_idx < 350616 or t_idx > self._max_t_idx:
            raise ValueError(
                f"Timestamp {dt:%Y-%m-%d %H}Z (t_idx={t_idx}) outside ARCO-ERA5 span [1940-01-01 .. idx {self._max_t_idx}]."
            )

        lev_mask = self._lev_full >= 50.0
        lev_idx = np.where(lev_mask)[0]
        p_levels_pa = (self._lev_full[lev_idx] * 100.0).astype(np.float32)  # 5000 .. 100000 Pa

        vars_3d = [
            "temperature",
            "geopotential",
            "specific_humidity",
            "u_component_of_wind",
            "v_component_of_wind",
        ]
        if include_soil_and_clouds:
            vars_3d += [
                "specific_cloud_liquid_water_content",
                "specific_cloud_ice_water_content",
            ]

        vars_2d = [
            "surface_pressure",
            "mean_sea_level_pressure",
            "2m_temperature",
            "skin_temperature",
            "sea_surface_temperature",
            "land_sea_mask",
            "geopotential_at_surface",
            "snow_depth",
        ]
        if include_soil_and_clouds:
            vars_2d += [
                "soil_temperature_level_1",
                "soil_temperature_level_2",
                "soil_temperature_level_3",
                "soil_temperature_level_4",
                "volumetric_soil_water_layer_1",
                "volumetric_soil_water_layer_2",
                "volumetric_soil_water_layer_3",
                "volumetric_soil_water_layer_4",
            ]

        tasks = [(v, (t_idx, 0, 0, 0), True) for v in vars_3d] + [(v, (t_idx, 0, 0), False) for v in vars_2d]

        def _fetch_one(item):
            var, idxs, is_3d = item
            arr = self.read_chunk(var, idxs)
            if is_3d:
                sub = arr[0][lev_idx][:, iy, :][:, :, ix]
            else:
                sub = arr[0][iy, :][:, ix]
            return var, np.ascontiguousarray(sub, dtype=np.float32)

        out_raw: Dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            for var, sub in ex.map(_fetch_one, tasks):
                out_raw[var] = sub

        # Assemble standardized ReanalysisFrame
        soil_t = soil_m = soil_depths = None
        if include_soil_and_clouds:
            soil_depths = ERA5_SOIL_DEPTHS_M.copy()
            soil_t = np.stack([out_raw[f"soil_temperature_level_{i}"] for i in (1, 2, 3, 4)], axis=0)
            soil_m = np.stack([out_raw[f"volumetric_soil_water_layer_{i}"] for i in (1, 2, 3, 4)], axis=0)
            soil_t = np.where(np.isfinite(soil_t) & (soil_t > 180.0), soil_t, out_raw["skin_temperature"][None, :, :]).astype(np.float32)
            soil_m = np.clip(np.nan_to_num(soil_m, nan=0.28), 0.02, 0.70).astype(np.float32)

        # ERA5 snow_depth is in m of water equivalent -> kg/m^2 = mm LWE (* 1000)
        swe = np.clip(np.nan_to_num(out_raw["snow_depth"], nan=0.0) * 1000.0, 0.0, 5000.0).astype(np.float32)
        sst = out_raw["sea_surface_temperature"].astype(np.float32)
        sst = np.where(np.isfinite(sst) & (sst > 260.0) & (sst < 320.0), sst, np.nan).astype(np.float32)

        return {
            "source": "era5",
            "grid_type": "latlon",
            "valid_dt": dt,
            "lat_1d": lat_1d,
            "lon_1d": lon_1d,
            "p_levels_pa": p_levels_pa,
            "T": out_raw["temperature"],
            "qv": np.clip(np.nan_to_num(out_raw["specific_humidity"], nan=1e-7), 1e-7, 0.05).astype(np.float32),
            "u": out_raw["u_component_of_wind"],
            "v": out_raw["v_component_of_wind"],
            "z": (out_raw["geopotential"] / 9.80665).astype(np.float32),
            "qc": np.clip(np.nan_to_num(out_raw["specific_cloud_liquid_water_content"], nan=0.0), 0.0, 0.02).astype(np.float32) if include_soil_and_clouds else None,
            "qi": np.clip(np.nan_to_num(out_raw["specific_cloud_ice_water_content"], nan=0.0), 0.0, 0.02).astype(np.float32) if include_soil_and_clouds else None,
            "ps": out_raw["surface_pressure"],
            "mslp": out_raw["mean_sea_level_pressure"],
            "zs_src": (out_raw["geopotential_at_surface"] / 9.80665).astype(np.float32),
            "lsm_src": np.clip(np.nan_to_num(out_raw["land_sea_mask"], nan=0.0), 0.0, 1.0).astype(np.float32),
            "t2m": out_raw["2m_temperature"],
            "skt": out_raw["skin_temperature"],
            "sst": sst,
            "snow_we": swe,
            "soil_depths_m": soil_depths,
            "soil_t": soil_t,
            "soil_m": soil_m,
        }


def _save_frame_cache(path: Path, frame: Dict):
    payload = {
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
    for opt in ("qc", "qi", "soil_depths_m", "soil_t", "soil_m"):
        if frame.get(opt) is not None:
            payload[opt] = frame[opt]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)


def _load_frame_cache(path: Path) -> Dict:
    with np.load(path) as z:
        dt = datetime.strptime(str(z["valid_iso"].item()), "%Y-%m-%dT%H:%M:%S")
        return {
            "source": "era5",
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
            "qi": np.array(z["qi"], dtype=np.float32) if "qi" in z else None,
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


def _fetch_era5_cds_frames(
    start_dt: datetime,
    hours: int,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    cache_dir: Path,
    cadence_h: int = 3,
) -> List[Dict]:
    """Fallback CDS API ERA5 fetcher (area-cropped NetCDF, requires ~/.cdsapirc)."""
    import cdsapi
    import xarray as xr

    times = _build_era5_times(start_dt, hours, cadence_h=cadence_h)
    facets = {
        "year": sorted({f"{t.year:04d}" for t in times}),
        "month": sorted({f"{t.month:02d}" for t in times}),
        "day": sorted({f"{t.day:02d}" for t in times}),
        "time": sorted({f"{t.hour:02d}:00" for t in times}),
    }
    area = [
        min(90.0, float(lat_bounds[1]) + 3.0),
        float(lon_bounds[0]) - 3.0,
        max(-90.0, float(lat_bounds[0]) - 3.0),
        float(lon_bounds[1]) + 3.0,
    ]
    pl_nc = cache_dir / "era5_cds_pl.nc"
    sl_nc = cache_dir / "era5_cds_sl.nc"
    c = cdsapi.Client(quiet=False)

    if not pl_nc.exists():
        print(f"[ERA5-CDS] Downloading pressure levels ({len(times)} steps, area={area})...", flush=True)
        tmp = pl_nc.with_suffix(".nc.part")
        c.retrieve(
            "reanalysis-era5-pressure-levels",
            {
                "product_type": ["reanalysis"],
                "variable": ["temperature", "geopotential", "specific_humidity", "u_component_of_wind", "v_component_of_wind"],
                "pressure_level": [str(p) for p in ERA5_PL_HPA],
                **facets,
                "area": area,
                "data_format": "netcdf",
            },
            str(tmp),
        )
        tmp.replace(pl_nc)

    if not sl_nc.exists():
        print(f"[ERA5-CDS] Downloading single levels + 4-layer soil ({len(times)} steps)...", flush=True)
        tmp = sl_nc.with_suffix(".nc.part")
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": ["reanalysis"],
                "variable": [
                    "surface_pressure", "mean_sea_level_pressure", "2m_temperature", "skin_temperature",
                    "sea_surface_temperature", "land_sea_mask", "geopotential", "snow_depth",
                    "soil_temperature_level_1", "soil_temperature_level_2", "soil_temperature_level_3", "soil_temperature_level_4",
                    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4",
                ],
                **facets,
                "area": area,
                "data_format": "netcdf",
            },
            str(tmp),
        )
        tmp.replace(sl_nc)

    ds_pl = xr.open_dataset(pl_nc)
    ds_sl = xr.open_dataset(sl_nc)
    t_dim = "valid_time" if "valid_time" in ds_pl.coords else "time"
    p_dim = "pressure_level" if "pressure_level" in ds_pl.coords else "level"
    lats = ds_pl["latitude"].values.astype(np.float32)
    lons = ds_pl["longitude"].values.astype(np.float32)
    flip_lat = bool(lats[0] > lats[-1])
    if flip_lat:
        lats = lats[::-1].copy()
    plevs = ds_pl[p_dim].values.astype(np.float32)
    flip_p = bool(plevs[0] > plevs[-1])
    if flip_p:
        plevs = plevs[::-1].copy()
    p_levels_pa = (plevs * 100.0).astype(np.float32)

    def _orient_3d(a):
        if flip_p:
            a = a[::-1]
        if flip_lat:
            a = a[:, ::-1, :]
        return np.ascontiguousarray(a, dtype=np.float32)

    def _orient_2d(a):
        if flip_lat:
            a = a[::-1, :]
        return np.ascontiguousarray(a, dtype=np.float32)

    frames = []
    for idx_t, dt in enumerate(times):
        t_np = np.datetime64(dt)
        p_sel = ds_pl.sel({t_dim: t_np})
        s_sel = ds_sl.sel({t_dim: t_np})
        skt = _orient_2d(s_sel["skt"].values)
        soil_t = soil_m = soil_depths = None
        if idx_t == 0 and "stl1" in s_sel:
            soil_depths = ERA5_SOIL_DEPTHS_M.copy()
            soil_t = np.stack([_orient_2d(s_sel[f"stl{i}"].values) for i in (1, 2, 3, 4)], axis=0)
            soil_m = np.stack([_orient_2d(s_sel[f"swvl{i}"].values) for i in (1, 2, 3, 4)], axis=0)
            soil_t = np.where(np.isfinite(soil_t) & (soil_t > 180.0), soil_t, skt[None, :, :]).astype(np.float32)
            soil_m = np.clip(np.nan_to_num(soil_m, nan=0.28), 0.02, 0.70).astype(np.float32)
        sst = _orient_2d(s_sel["sst"].values) if "sst" in s_sel else None
        if sst is not None:
            sst = np.where(np.isfinite(sst) & (sst > 260.0) & (sst < 320.0), sst, np.nan).astype(np.float32)
        frames.append({
            "source": "era5",
            "grid_type": "latlon",
            "valid_dt": dt,
            "lat_1d": lats,
            "lon_1d": lons,
            "p_levels_pa": p_levels_pa,
            "T": _orient_3d(p_sel["t"].values),
            "qv": np.clip(np.nan_to_num(_orient_3d(p_sel["q"].values), nan=1e-7), 1e-7, 0.05).astype(np.float32),
            "u": _orient_3d(p_sel["u"].values),
            "v": _orient_3d(p_sel["v"].values),
            "z": (_orient_3d(p_sel["z"].values) / 9.80665).astype(np.float32),
            "qc": None,
            "qi": None,
            "ps": _orient_2d(s_sel["sp"].values),
            "mslp": _orient_2d(s_sel["msl"].values) if "msl" in s_sel else None,
            "zs_src": (_orient_2d(s_sel["z"].values) / 9.80665).astype(np.float32),
            "lsm_src": np.clip(np.nan_to_num(_orient_2d(s_sel["lsm"].values), nan=0.0), 0.0, 1.0).astype(np.float32),
            "t2m": _orient_2d(s_sel["t2m"].values),
            "skt": skt,
            "sst": sst,
            "snow_we": np.clip(np.nan_to_num(_orient_2d(s_sel["sd"].values), nan=0.0) * 1000.0, 0.0, 5000.0).astype(np.float32),
            "soil_depths_m": soil_depths,
            "soil_t": soil_t,
            "soil_m": soil_m,
        })
    ds_pl.close()
    ds_sl.close()
    return frames


def fetch_era5_frames(
    start_dt: datetime,
    hours: int,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
    cache_dir: Path,
    cadence_h: int = 3,
    backend: str = "arco",
    workers: int = 8,
) -> List[Dict]:
    """
    Fetch global ERA5 0.25 deg frames (1940-present) cropped to domain bounds.
    Defaults to zero-login Google Cloud ARCO-ERA5 HTTPS Zarr with optional CDS fallback.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if backend == "cds":
        return _fetch_era5_cds_frames(start_dt, hours, lat_bounds, lon_bounds, cache_dir, cadence_h=cadence_h)

    times = _build_era5_times(start_dt, hours, cadence_h=cadence_h)
    client = _ArcoERA5Client()
    lat_1d, lon_1d, iy, ix = client.compute_crop_indices(lat_bounds, lon_bounds, pad_deg=3.0)
    print(
        f"[ARCO-ERA5] Fetching {len(times)} frames ({times[0]:%Y-%m-%d %H}Z..{times[-1]:%Y-%m-%d %H}Z, "
        f"crop={len(lat_1d)}x{len(lon_1d)} lat=[{lat_1d[0]:.2f}..{lat_1d[-1]:.2f}] lon=[{lon_1d[0]:.2f}..{lon_1d[-1]:.2f}])",
        flush=True,
    )

    frames: List[Dict] = []
    for idx_t, dt in enumerate(times):
        cf = cache_dir / f"era5_{dt:%Y%m%d_%H}Z.npz"
        need_soil = (idx_t == 0)
        if cf.exists() and cf.stat().st_size > 10_000:
            fr = _load_frame_cache(cf)
            if (not need_soil) or (fr.get("soil_t") is not None):
                # Check crop covers requested domain
                if fr["lat_1d"][0] <= lat_1d[0] + 0.01 and fr["lat_1d"][-1] >= lat_1d[-1] - 0.01:
                    print(f"  [ARCO-ERA5] Cached {cf.name}", flush=True)
                    frames.append(fr)
                    continue

        t0 = time.perf_counter()
        try:
            fr = client.fetch_single_timestamp(
                dt, iy, ix, lat_1d, lon_1d,
                include_soil_and_clouds=need_soil,
                workers=workers,
            )
        except FileNotFoundError:
            print(f"  [ARCO-ERA5] {dt:%Y-%m-%d %H}Z not yet in ARCO archive -> falling back to CDS API!", flush=True)
            return _fetch_era5_cds_frames(start_dt, hours, lat_bounds, lon_bounds, cache_dir, cadence_h=cadence_h)
        _save_frame_cache(cf, fr)
        print(
            f"  [ARCO-ERA5] {dt:%Y-%m-%d %H}Z ({idx_t+1}/{len(times)}) fetched & cached in {time.perf_counter()-t0:.1f}s "
            f"({cf.stat().st_size/(1024**2):.1f} MB)",
            flush=True,
        )
        frames.append(fr)
    return frames
