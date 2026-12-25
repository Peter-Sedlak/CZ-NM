"""
CZ-NM Regional - Pan-European Observation Ingestor (`src.da.obs_ingestor`)

Collects, quality-controls, rotates, and projects real-time observations
across the full Central European 800 x 700 (42.25 N - 55.36 N, 0.76 E - 25.79 E)
Lambert Conformal grid:
  1. Surface Weather Stations:
     - DWD OpenData International WMO SYNOP BUFR (0.1 C precision across Europe)
     - NOAA Aviation Weather Center (AWC) METAR API (dense pan-European airports)
  2. Radiosondes (Upper-Air Profiles):
     - DWD OpenData WMO TEMP BUFR (vertical P, T, Td, U, V profiles across Europe)
     - Automatic log-P thinning/binning (~35 levels) to prevent overweighting
  3. Radar Composites:
     - DWD OpenData ODIM_H5 `composite_dmax` (250 m calibrated DBZH)
     - RainViewer pan-European mosaic tiles (fills France, Italy, Balkans, E. Europe)
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import eccodes
except ImportError:
    eccodes = None

try:
    import h5py
except ImportError:
    h5py = None

try:
    import pyproj
except ImportError:
    pyproj = None

try:
    from PIL import Image
except ImportError:
    Image = None

from src.domain_config import (
    PROFILE, NX, NY, DX, DY, HALO, STATIC_FILENAME,
    REF_LAT, REF_LON, TRUELAT1, TRUELAT2, STAND_LON,
    R_EARTH, LBC_DIR_DEFAULT,
)


OBS_TYPE_U = 0
OBS_TYPE_V = 1
OBS_TYPE_T = 2
OBS_TYPE_RH = 3
OBS_TYPE_PS = 4

OBS_SRC_SYNOP = 0
OBS_SRC_METAR = 1
OBS_SRC_SONDE = 2
OBS_SRC_RADAR = 3
OBS_SRC_SHIP = 4


def _esat_water_pa(t_k: np.ndarray | float) -> np.ndarray | float:
    tc = np.clip(np.asarray(t_k, dtype=np.float64) - 273.15, -80.0, 55.0)
    return 611.2 * np.exp((17.67 * tc) / (tc + 243.5))


def _rh_from_t_td(t_k: float, td_k: float) -> float:
    es_t = float(_esat_water_pa(t_k))
    es_d = float(_esat_water_pa(min(td_k, t_k)))
    return float(np.clip(es_d / max(es_t, 1.0), 0.02, 1.0))


def _altim_to_psfc(altim_hpa: float, elev_m: float) -> float:
    """Exact ICAO/WMO QNH altimeter setting [hPa] -> station surface pressure [Pa] (DA5)."""
    p_in = max(float(altim_hpa), 500.0)
    h = np.clip(float(elev_m), -100.0, 4500.0)
    # Standard atmosphere inverse QNH: P_s = P0 * [(A/P0)^(1/n) - (Gamma/T0)*h]^n
    base = (p_in / 1013.25) ** 0.190263 - 2.25577e-5 * h
    return float(101325.0 * (max(base, 0.1) ** 5.25588))


def _mslp_to_psfc(mslp_hpa: float, elev_m: float, t_k: float) -> float:
    """Hypsometric MSLP [hPa] -> station surface pressure [Pa]."""
    h = np.clip(float(elev_m), -100.0, 4500.0)
    t_mean = max(float(t_k) + 0.5 * 0.0065 * h, 210.0)
    return float(mslp_hpa * 100.0 * math.exp(-(9.80616 * h) / (287.04 * t_mean)))


class LambertProjector:
    """
    Exact forward/inverse Lambert Conformal Conic projection matching
    `Regional/src/grid_lambert.cu` and `Regional/src/grid_lbc.cu`.
    """

    def __init__(self):
        self.nx = NX
        self.ny = NY
        self.dx = DX
        self.dy = DY
        self.ic = 0.5 * (NX - 1)
        self.jc = 0.5 * (NY - 1)
        self.r_earth = R_EARTH

        phi1 = math.radians(TRUELAT1)
        phi2 = math.radians(TRUELAT2)
        phi0 = math.radians(REF_LAT)
        self.lam0 = math.radians(STAND_LON)

        if abs(phi1 - phi2) < 1.0e-7:
            self.n_cone = math.sin(phi1)
        else:
            self.n_cone = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
                math.tan(0.25 * math.pi + 0.5 * phi2) / math.tan(0.25 * math.pi + 0.5 * phi1)
            )
        self.f_proj = (math.cos(phi1) * (math.tan(0.25 * math.pi + 0.5 * phi1) ** self.n_cone)) / self.n_cone
        self.rho0 = (self.r_earth * self.f_proj) / (math.tan(0.25 * math.pi + 0.5 * phi0) ** self.n_cone)

    def latlon_to_xy(self, lat_deg: np.ndarray | float, lon_deg: np.ndarray | float):
        """
        Maps Earth (lat_deg, lon_deg) -> physical grid coordinates (x_idx, y_idx)
        in [0..NX-1, 0..NY-1] and wind rotation (cosa, sina) matching grid_lbc.cu:
          u_grid =  u_earth * cosa - v_earth * sina
          v_grid =  u_earth * sina + v_earth * cosa
        """
        phi = np.radians(np.asarray(lat_deg, dtype=np.float64))
        lam = np.radians(np.asarray(lon_deg, dtype=np.float64))
        dlam = (lam - self.lam0 + math.pi) % (2.0 * math.pi) - math.pi
        theta = self.n_cone * dlam
        rho = (self.r_earth * self.f_proj) / (np.tan(0.25 * math.pi + 0.5 * phi) ** self.n_cone)
        x_m = rho * np.sin(theta)
        y_m = self.rho0 - rho * np.cos(theta)
        x_idx = x_m / self.dx + self.ic
        y_idx = y_m / self.dy + self.jc
        cosa = np.cos(theta)
        sina = np.sin(theta)
        return x_idx, y_idx, cosa, sina

    def in_physical_domain(self, x_idx: np.ndarray | float, y_idx: np.ndarray | float, margin: float = 10.0):
        return (
            (x_idx >= margin)
            & (x_idx <= (self.nx - 1.0 - margin))
            & (y_idx >= margin)
            & (y_idx <= (self.ny - 1.0 - margin))
        )


@dataclass
class ObsBundle:
    """Packed observation arrays ready for GPU 3DVar ingestion."""

    obs_type: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    obs_source: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    x: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    p_pa: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    elev_m: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    val: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    err: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    radar_dbz_2d: Optional[np.ndarray] = None  # [NY, NX] float32, NaN outside coverage
    summary: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.val.size)


# RainViewer "Original" (color=0) RGB anchors -> approximate reflectivity [dBZ]
_RV_PALETTE_RGB = np.array(
    [
        [136, 221, 238],  #  8 dBZ (very light cyan)
        [ 70, 195, 230],  # 14 dBZ
        [ 27, 174, 226],  # 18 dBZ
        [  0, 145, 202],  # 23 dBZ
        [  0, 120, 180],  # 28 dBZ
        [  0, 190,  60],  # 35 dBZ (green)
        [255, 220,   0],  # 42 dBZ (yellow)
        [255, 130,   0],  # 48 dBZ (orange)
        [220,   0,   0],  # 55 dBZ (red)
        [200,   0, 200],  # 62 dBZ (magenta)
    ],
    dtype=np.float32,
)
_RV_PALETTE_DBZ = np.array([8.0, 14.0, 18.0, 23.0, 28.0, 35.0, 42.0, 48.0, 55.0, 62.0], dtype=np.float32)


class PanEuropeanObsIngestor:
    """
    Fetches, caches, quality-controls, and packages pan-European observations
    (SYNOP, METAR, Radiosondes, Radar) onto the CZ-NM 2.0 km Lambert grid.
    """

    DWD_SYNOP_INTL_URL = "https://opendata.dwd.de/weather/weather_reports/synoptic/international/"
    DWD_SYNOP_GER_GEOJSON_URL = "https://opendata.dwd.de/weather/weather_reports/synoptic/germany/geojson/"
    DWD_SHIP_BUFR_URL = "https://opendata.dwd.de/weather/weather_reports/ship/bufr/"
    DWD_SONDE_BUFR_URL = "https://opendata.dwd.de/weather/weather_reports/radiosonde/bufr/"
    DWD_RADAR_DMAX_URL = "https://opendata.dwd.de/weather/radar/composite/dmax/"
    CHMI_RADAR_MAXZ_URL = "https://opendata.chmi.cz/meteorology/weather/radar/composite/maxz/hdf5/"
    AWC_METAR_URL = "https://aviationweather.gov/api/data/metar"
    RAINVIEWER_API_URL = "https://api.rainviewer.com/public/weather-maps.json"

    def __init__(self, cache_dir: Optional[Path | str] = None, rim_margin: Optional[float] = None):
        self.proj = LambertProjector()
        default_rim = min(
            16.0 if float(DX) >= 8000.0 else (12.0 if float(DX) >= 2500.0 else 10.0),
            max(6.0, 0.06 * min(NX, NY)),
        )
        self.rim_margin = float(rim_margin) if rim_margin is not None else default_rim
        self.cache_root = Path(cache_dir) if cache_dir else (Path(LBC_DIR_DEFAULT) / "obs_cache")
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.last_radar_sources: list[str] = []

        # Compute exact bounding box of active profile grid (ce2km, ce3km, or eu12km) for web queries
        static_path = Path(__file__).resolve().parent.parent.parent / "data" / "static" / STATIC_FILENAME
        if static_path.exists():
            with np.load(static_path) as st:
                lat = st["lat"]
                lon = st["lon"]
                self.lat_min = float(np.min(lat)) - 0.5
                self.lat_max = float(np.max(lat)) + 0.5
                self.lon_min = float(np.min(lon)) - 0.5
                self.lon_max = float(np.max(lon)) + 0.5
                ny_s, nx_s = NY + 2 * HALO, NX + 2 * HALO
                lat2d = lat if (lat.ndim == 2 and lat.shape == (ny_s, nx_s)) else lat.reshape(ny_s, nx_s)
                lon2d = lon if (lon.ndim == 2 and lon.shape == (ny_s, nx_s)) else lon.reshape(ny_s, nx_s)
                self.grid_lat_2d = np.ascontiguousarray(lat2d[HALO:-HALO, HALO:-HALO], dtype=np.float32)
                self.grid_lon_2d = np.ascontiguousarray(lon2d[HALO:-HALO, HALO:-HALO], dtype=np.float32)
        else:
            if PROFILE in ("eu12km", "eu9km"):
                self.lat_min, self.lat_max = 23.0, 71.0
                self.lon_min, self.lon_max = -53.0, 65.0
            elif PROFILE == "us9km":
                self.lat_min, self.lat_max = 18.0, 56.0
                self.lon_min, self.lon_max = -132.0, -64.0
            elif PROFILE == "ce3km":
                self.lat_min, self.lat_max = 41.4, 58.2
                self.lon_min, self.lon_max = -7.2, 29.3
            else:
                self.lat_min, self.lat_max = 41.7, 55.9
                self.lon_min, self.lon_max = 0.2, 26.3
            self.grid_lat_2d = None
            self.grid_lon_2d = None

    @staticmethod
    def _http_get(url: str, timeout: float = 12.0) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "CZ-NM-3DVar/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    # ------------------------------------------------------------------
    # 1. NOAA AWC METAR (Pan-European Airports)
    # ------------------------------------------------------------------
    def fetch_metar(self, target_dt: datetime, cache_dir: Path, window_min: int = 45) -> list[dict]:
        cache_file = cache_dir / "metar.json"
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        age_hours = (now_utc - target_dt).total_seconds() / 3600.0

        data = None
        if cache_file.exists() and cache_file.stat().st_size > 10:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        elif -1.0 <= age_hours <= 36.0:
            date_param = target_dt.strftime("%Y%m%d_%H%M")
            # NOAA AWC caps each bbox response at 400 rows; tile wide domains (eu12km & ce3km)
            lon_span = self.lon_max - self.lon_min
            lat_span = self.lat_max - self.lat_min
            if lon_span > 20.0 or lat_span > 14.0:
                n_lat = 3 if lat_span > 14.0 else 2
                n_lon = 5 if lon_span > 36.0 else 4
                lat_edges = np.linspace(self.lat_min, self.lat_max, n_lat)
                lon_edges = np.linspace(self.lon_min, self.lon_max, n_lon)
                tiles = [
                    (float(lat_edges[j]), float(lon_edges[i]), float(lat_edges[j + 1]), float(lon_edges[i + 1]))
                    for j in range(len(lat_edges) - 1)
                    for i in range(len(lon_edges) - 1)
                ]
            else:
                tiles = [(self.lat_min, self.lon_min, self.lat_max, self.lon_max)]

            def _fetch_tile(bbox):
                u = (
                    f"{self.AWC_METAR_URL}"
                    f"?bbox={bbox[0]:.2f},{bbox[1]:.2f},{bbox[2]:.2f},{bbox[3]:.2f}"
                    f"&format=json&hours=2&date={date_param}"
                )
                raw = self._http_get(u, timeout=12.0)
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, list) else []

            merged_rows: list[dict] = []
            try:
                if len(tiles) == 1:
                    merged_rows = _fetch_tile(tiles[0])
                else:
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        for rows in pool.map(_fetch_tile, tiles):
                            merged_rows.extend(rows)
                data = merged_rows
                if data:
                    cache_file.write_text(json.dumps(data), encoding="utf-8")
            except Exception as e:
                print(f"  [ObsIngest] AWC METAR fetch warning: {e}")
                return []
        else:
            return []

        if not isinstance(data, list):
            return []

        target_ts = target_dt.replace(tzinfo=timezone.utc).timestamp()
        best_by_id: dict[str, tuple[float, dict]] = {}
        for row in data:
            icao = row.get("icaoId")
            lat = row.get("lat")
            lon = row.get("lon")
            obs_t = row.get("obsTime")
            if not icao or lat is None or lon is None or obs_t is None:
                continue
            dt_diff = abs(float(obs_t) - target_ts)
            if dt_diff > window_min * 60.0:
                continue
            prev = best_by_id.get(icao)
            if prev is None or dt_diff < prev[0]:
                best_by_id[icao] = (dt_diff, row)

        stations = []
        for _, row in best_by_id.values():
            lat = float(row["lat"])
            lon = float(row["lon"])
            elev_raw = row.get("elev")
            has_elev = (elev_raw is not None)
            try:
                elev = float(elev_raw) if has_elev else -9999.0
                if not math.isfinite(elev) or elev < -200.0 or elev > 5500.0:
                    has_elev = False
                    elev = -9999.0
            except (TypeError, ValueError):
                has_elev = False
                elev = -9999.0
            temp_c = row.get("temp")
            dewp_c = row.get("dewp")
            wdir = row.get("wdir")
            wspd_kt = row.get("wspd")
            altim = row.get("altim")
            slp = row.get("slp")

            t_k = (float(temp_c) + 273.15) if temp_c is not None else None
            td_k = (float(dewp_c) + 273.15) if dewp_c is not None else None
            u_e = v_e = None
            if wdir is not None and wspd_kt is not None and str(wdir) != "VRB":
                try:
                    wd = float(wdir)
                    ws = float(wspd_kt) * 0.514444
                    if 0.0 <= ws <= 60.0:
                        rad = math.radians(wd)
                        u_e = -ws * math.sin(rad)
                        v_e = -ws * math.cos(rad)
                except ValueError:
                    pass

            ps_pa = None
            # DA8: never reduce MSLP/QNH using fabricated elev=0 when station elevation is missing
            if has_elev and slp is not None and t_k is not None:
                try:
                    slp_v = float(slp)
                    if 920.0 <= slp_v <= 1060.0:
                        ps_pa = _mslp_to_psfc(slp_v, elev, t_k)
                except ValueError:
                    pass
            if has_elev and ps_pa is None and altim is not None:
                try:
                    alt_v = float(altim)
                    if 920.0 <= alt_v <= 1060.0:
                        ps_pa = _altim_to_psfc(alt_v, elev)
                except ValueError:
                    pass

            stations.append({
                "id": row["icaoId"],
                "source": OBS_SRC_METAR,
                "lat": lat,
                "lon": lon,
                "elev": elev,
                "t_k": t_k,
                "td_k": td_k,
                "u_e": u_e,
                "v_e": v_e,
                "ps_pa": ps_pa,
            })
        return stations

    # ------------------------------------------------------------------
    # 2. DWD OpenData International WMO SYNOP BUFR
    # ------------------------------------------------------------------
    def _decode_bufr_bytes(self, raw_bytes: bytes, callback):
        """Splits WMO GTS-wrapped BUFR streams in memory and decodes each valid message."""
        if eccodes is None or not raw_bytes:
            return
        pos = 0
        n_bytes = len(raw_bytes)
        while True:
            idx = raw_bytes.find(b"BUFR", pos)
            if idx < 0 or idx + 8 > n_bytes:
                break
            mlen = int.from_bytes(raw_bytes[idx + 4 : idx + 7], "big")
            if mlen >= 8 and idx + mlen <= n_bytes and raw_bytes[idx + mlen - 4 : idx + mlen] == b"7777":
                try:
                    bid = eccodes.codes_new_from_message(raw_bytes[idx : idx + mlen])
                    try:
                        eccodes.codes_set(bid, "unpack", 1)
                        callback(bid)
                    finally:
                        eccodes.codes_release(bid)
                except Exception:
                    pass
                pos = idx + mlen
            else:
                pos = idx + 4

    @staticmethod
    def _bufr_get_valid(bid, key: str, lo: float, hi: float) -> Optional[float]:
        try:
            val = float(eccodes.codes_get(bid, key))
            if math.isfinite(val) and lo <= val <= hi:
                return val
        except Exception:
            pass
        return None

    @staticmethod
    def _bufr_get_subset_array(bid, key: str, ns: int) -> np.ndarray:
        """
        Extracts a length-ns float64 array across all subsets of a compressed or
        variable-replication multi-subset BUFR message (DA3).
        """
        # 1. Primary occurrence (#1#key) cleanly handles replicated keys (e.g., 2m T vs ground T)
        for qkey in (f"#1#{key}", key):
            try:
                a = np.atleast_1d(eccodes.codes_get_array(bid, qkey)).astype(np.float64)
                if a.size == ns:
                    return a
                if a.size == 1:
                    return np.full(ns, a[0], dtype=np.float64)
                if a.size > ns and (a.size % ns == 0):
                    return a[:: (a.size // ns)]
            except Exception:
                pass
        # 2. Fallback for uncompressed variable-replication multi-subset messages
        if ns > 1:
            out = np.full(ns, np.nan, dtype=np.float64)
            for s in range(ns):
                for qkey in (f"/subsetNumber={s + 1}/#1#{key}", f"/subsetNumber={s + 1}/{key}"):
                    try:
                        v = float(eccodes.codes_get(bid, qkey))
                        if math.isfinite(v):
                            out[s] = v
                            break
                    except Exception:
                        pass
            return out
        return np.full(ns, np.nan, dtype=np.float64)

    def fetch_dwd_synop(self, target_dt: datetime, cache_dir: Path, window_min: int = 35) -> list[dict]:
        if eccodes is None:
            return []

        cache_file = cache_dir / "synop_dwd.json"
        if cache_file.exists() and cache_file.stat().st_size > 10:
            return json.loads(cache_file.read_text(encoding="utf-8"))

        try:
            html = self._http_get(self.DWD_SYNOP_INTL_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [ObsIngest] DWD SYNOP index warning: {e}")
            return []

        # Filenames: Z__C_EDZW_YYYYMMDDHHMMSS_bda01%2Csynop_bufr_999999_999999__MW_XXX.bin
        matches = re.findall(r'href="(Z__C_EDZW_(\d{14})_[^"]+\.bin)"', html)
        chosen_scored: list[tuple[float, str]] = []
        for fname, ts_str in matches:
            try:
                fdt = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
            except ValueError:
                continue
            dt_abs = abs((fdt - target_dt).total_seconds())
            if dt_abs <= window_min * 60.0:
                chosen_scored.append((dt_abs, fname))

        # Fallback to latest if target_dt is right now and timestamps shifted slightly
        if not chosen_scored:
            now_diff = abs((datetime.now(timezone.utc).replace(tzinfo=None) - target_dt).total_seconds())
            if now_diff <= 3600.0:
                chosen_scored = [(0.0, m) for m in re.findall(r'href="(Z__C_EDZW_latest_[^"]+\.bin)"', html)]

        if not chosen_scored:
            return []

        # DA3: Keep the full synoptic arrival wave closest to target_dt (never drop T+00..+20 min!),
        # and decode in deterministic filename order so later/closer bulletins win reproducibly.
        chosen_scored.sort(key=lambda pair: (pair[0], pair[1]))
        chosen = sorted(fn for _, fn in chosen_scored[:256])
        raw_by_fn: dict[str, bytes] = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(self._http_get, self.DWD_SYNOP_INTL_URL + fn, 12.0): fn for fn in chosen}
            for f in as_completed(futs):
                fn = futs[f]
                try:
                    raw_by_fn[fn] = f.result()
                except Exception:
                    pass
        raw_blobs = [raw_by_fn[fn] for fn in chosen if fn in raw_by_fn]

        by_stn: dict[str, dict] = {}

        def _parse_msg(bid):
            try:
                ns = int(eccodes.codes_get(bid, "numberOfSubsets"))
            except Exception:
                ns = 1
            ns = max(1, ns)

            lats = self._bufr_get_subset_array(bid, "latitude", ns)
            lons = self._bufr_get_subset_array(bid, "longitude", ns)
            blks = self._bufr_get_subset_array(bid, "blockNumber", ns)
            nums = self._bufr_get_subset_array(bid, "stationNumber", ns)
            elevs = self._bufr_get_subset_array(bid, "heightOfStationGroundAboveMeanSeaLevel", ns)
            ts = self._bufr_get_subset_array(bid, "airTemperature", ns)
            tds = self._bufr_get_subset_array(bid, "dewpointTemperature", ns)
            wdirs = self._bufr_get_subset_array(bid, "windDirection", ns)
            wspds = self._bufr_get_subset_array(bid, "windSpeed", ns)
            # DA3: WMO SYNOP barometer pressure is 010004 (nonCoordinatePressure), NOT 007004 (pressure)!
            ncpss = self._bufr_get_subset_array(bid, "nonCoordinatePressure", ns)
            pss = self._bufr_get_subset_array(bid, "pressure", ns)
            mslps = self._bufr_get_subset_array(bid, "pressureReducedToMeanSeaLevel", ns)

            for i in range(ns):
                lat, lon = float(lats[i]), float(lons[i])
                if not (math.isfinite(lat) and math.isfinite(lon) and self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max):
                    continue
                blk, num = blks[i], nums[i]
                stn_id = (
                    f"{int(blk):02d}{int(num):03d}"
                    if (math.isfinite(blk) and math.isfinite(num) and 0 <= blk <= 99 and 0 <= num <= 999)
                    else f"{lat:.3f}_{lon:.3f}"
                )
                has_elev = (math.isfinite(elevs[i]) and -100.0 <= elevs[i] <= 4500.0)
                elev = float(elevs[i]) if has_elev else -9999.0
                t_k = float(ts[i]) if (math.isfinite(ts[i]) and 220.0 <= ts[i] <= 330.0) else None
                td_k = float(tds[i]) if (math.isfinite(tds[i]) and 200.0 <= tds[i] <= 320.0) else None
                wdir = float(wdirs[i]) if (math.isfinite(wdirs[i]) and 0.0 <= wdirs[i] <= 360.0) else None
                wspd = float(wspds[i]) if (math.isfinite(wspds[i]) and 0.0 <= wspds[i] <= 60.0) else None
                ps_pa = float(ncpss[i]) if (math.isfinite(ncpss[i]) and 50000.0 <= ncpss[i] <= 108000.0) else None
                if ps_pa is None and math.isfinite(pss[i]) and 50000.0 <= pss[i] <= 108000.0:
                    cand_p = float(pss[i])
                    if not any(abs(cand_p - std_p) < 1.0 for std_p in (92500.0, 85000.0, 70000.0)):
                        ps_pa = cand_p
                mslp_pa = float(mslps[i]) if (math.isfinite(mslps[i]) and 92000.0 <= mslps[i] <= 106000.0) else None

                u_e = v_e = None
                if wdir is not None and wspd is not None:
                    rad = math.radians(wdir)
                    u_e = -wspd * math.sin(rad)
                    v_e = -wspd * math.cos(rad)
                if ps_pa is None and has_elev and mslp_pa is not None and t_k is not None:
                    ps_pa = _mslp_to_psfc(mslp_pa / 100.0, elev, t_k)

                if t_k is None and u_e is None and ps_pa is None:
                    continue

                by_stn[stn_id] = {
                    "id": stn_id,
                    "source": OBS_SRC_SYNOP,
                    "lat": lat,
                    "lon": lon,
                    "elev": elev,
                    "t_k": t_k,
                    "td_k": td_k,
                    "u_e": u_e,
                    "v_e": v_e,
                    "ps_pa": ps_pa,
                }

        for blob in raw_blobs:
            self._decode_bufr_bytes(blob, _parse_msg)

        stations = list(by_stn.values())
        if stations:
            cache_file.write_text(json.dumps(stations), encoding="utf-8")
        return stations

    def fetch_dwd_germany_geojson(self, target_dt: datetime, cache_dir: Path, window_min: int = 35) -> list[dict]:
        """Fetches dense German automatic/SYNOP stations (~790 T / ~600 wind) from DWD GeoJSON."""
        cache_file = cache_dir / "synop_ger.json"
        if cache_file.exists() and cache_file.stat().st_size > 10:
            return json.loads(cache_file.read_text(encoding="utf-8"))

        try:
            html = self._http_get(self.DWD_SYNOP_GER_GEOJSON_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [ObsIngest] DWD GER geojson index warning: {e}")
            return []

        matches = re.findall(r'href="(Z__C_EDZW_(\d{14})_[^"]+\.geojson\.gz)"', html)
        best_fn = None
        best_diff = 1e9
        for fn, ts_s in matches:
            try:
                fdt = datetime.strptime(ts_s, "%Y%m%d%H%M%S")
            except ValueError:
                continue
            diff = abs((fdt - target_dt).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_fn = fn

        if best_fn is None or best_diff > window_min * 60.0:
            return []

        try:
            raw = self._http_get(self.DWD_SYNOP_GER_GEOJSON_URL + best_fn, timeout=15.0)
            gj = json.loads(gzip.decompress(raw).decode("utf-8"))
        except Exception as e:
            print(f"  [ObsIngest] DWD GER geojson download warning: {e}")
            return []

        stations = []
        for idx_f, feat in enumerate(gj.get("features", [])):
            coords = feat.get("geometry", {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            lon, lat = float(coords[0]), float(coords[1])
            has_elev = (len(coords) >= 3 and coords[2] is not None)
            elev = float(coords[2]) if has_elev else -9999.0
            if not (self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max):
                continue

            props = feat.get("properties", {})
            vals = {v.get("shortname"): v.get("value") for v in props.values() if isinstance(v, dict) and v.get("shortname")}
            t_k = vals.get("airTemperature")
            td_k = vals.get("dewpointTemperature")
            rh_pct = vals.get("relativeHumidity")
            wspd = vals.get("windSpeed")
            wdir = vals.get("windDirection")
            ps_pa = vals.get("nonCoordinatePressure")
            mslp_pa = vals.get("pressureReducedToMeanSeaLevel")

            t_k = float(t_k) if (t_k is not None and 220.0 <= float(t_k) <= 330.0) else None
            td_k = float(td_k) if (td_k is not None and 200.0 <= float(td_k) <= 320.0) else None
            if td_k is None and t_k is not None and rh_pct is not None:
                rh_f = np.clip(float(rh_pct) / 100.0, 0.02, 1.0)
                es = float(_esat_water_pa(t_k))
                e = max(rh_f * es, 1.0)
                ln_e = math.log(e / 611.2)
                td_k = 273.15 + (243.5 * ln_e) / (17.67 - ln_e)

            u_e = v_e = None
            if wspd is not None and wdir is not None:
                ws, wd = float(wspd), float(wdir)
                if 0.0 <= ws <= 60.0 and 0.0 <= wd <= 360.0:
                    rad = math.radians(wd)
                    u_e = -ws * math.sin(rad)
                    v_e = -ws * math.cos(rad)

            ps_out = float(ps_pa) if (ps_pa is not None and 50000.0 <= float(ps_pa) <= 108000.0) else None
            if ps_out is None and has_elev and mslp_pa is not None and t_k is not None:
                ms_v = float(mslp_pa)
                if 92000.0 <= ms_v <= 106000.0:
                    ps_out = _mslp_to_psfc(ms_v / 100.0, elev, t_k)

            if t_k is None and u_e is None and ps_out is None:
                continue

            stn_id = str(vals.get("wigosLocalIdentifierCharacter") or vals.get("shortStationName") or idx_f).strip()
            stations.append({
                "id": f"DE_{stn_id}",
                "source": OBS_SRC_SYNOP,
                "lat": lat,
                "lon": lon,
                "elev": elev,
                "t_k": t_k,
                "td_k": td_k,
                "u_e": u_e,
                "v_e": v_e,
                "ps_pa": ps_out,
            })

        if stations:
            cache_file.write_text(json.dumps(stations), encoding="utf-8")
        return stations

    # ------------------------------------------------------------------
    # 2b. DWD OpenData Marine SHIP & BUOY BUFR (North Atlantic / North Sea / Med)
    # ------------------------------------------------------------------
    def fetch_dwd_ships(self, target_dt: datetime, cache_dir: Path, window_min: int = 45) -> list[dict]:
        """Fetches marine SHIP and BUOY observations from DWD OpenData BUFR feed."""
        if eccodes is None:
            return []

        cache_file = cache_dir / "ships_dwd.json"
        if cache_file.exists() and cache_file.stat().st_size > 10:
            return json.loads(cache_file.read_text(encoding="utf-8"))

        try:
            html = self._http_get(self.DWD_SHIP_BUFR_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [ObsIngest] DWD SHIP index warning: {e}")
            return []

        matches = re.findall(r'href="(Z__C_EDZW_(\d{14})_[^"]+\.bin)"', html)
        chosen_scored: list[tuple[float, str]] = []
        for fname, ts_str in matches:
            try:
                fdt = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
            except ValueError:
                continue
            dt_abs = abs((fdt - target_dt).total_seconds())
            if dt_abs <= window_min * 60.0:
                chosen_scored.append((dt_abs, fname))

        if not chosen_scored:
            return []

        chosen_scored.sort(key=lambda pair: (pair[0], pair[1]))
        chosen = sorted(fn for _, fn in chosen_scored[:128])
        raw_by_fn: dict[str, bytes] = {}
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {pool.submit(self._http_get, self.DWD_SHIP_BUFR_URL + fn, 12.0): fn for fn in chosen}
            for f in as_completed(futs):
                fn = futs[f]
                try:
                    raw_by_fn[fn] = f.result()
                except Exception:
                    pass
        raw_blobs = [raw_by_fn[fn] for fn in chosen if fn in raw_by_fn]

        by_ship: dict[str, dict] = {}

        def _parse_ship(bid):
            try:
                ns = int(eccodes.codes_get(bid, "numberOfSubsets"))
            except Exception:
                ns = 1
            ns = max(1, ns)

            lats = self._bufr_get_subset_array(bid, "latitude", ns)
            lons = self._bufr_get_subset_array(bid, "longitude", ns)
            ts = self._bufr_get_subset_array(bid, "airTemperature", ns)
            tds = self._bufr_get_subset_array(bid, "dewpointTemperature", ns)
            wdirs = self._bufr_get_subset_array(bid, "windDirection", ns)
            wspds = self._bufr_get_subset_array(bid, "windSpeed", ns)
            mslps = self._bufr_get_subset_array(bid, "pressureReducedToMeanSeaLevel", ns)
            ncpss = self._bufr_get_subset_array(bid, "nonCoordinatePressure", ns)
            pss = self._bufr_get_subset_array(bid, "pressure", ns)

            for i in range(ns):
                lat, lon = float(lats[i]), float(lons[i])
                if not (math.isfinite(lat) and math.isfinite(lon) and self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max):
                    continue
                t_k = float(ts[i]) if (math.isfinite(ts[i]) and 230.0 <= ts[i] <= 320.0) else None
                td_k = float(tds[i]) if (math.isfinite(tds[i]) and 210.0 <= tds[i] <= 315.0) else None
                wdir = float(wdirs[i]) if (math.isfinite(wdirs[i]) and 0.0 <= wdirs[i] <= 360.0) else None
                wspd = float(wspds[i]) if (math.isfinite(wspds[i]) and 0.0 <= wspds[i] <= 60.0) else None
                mslp_pa = float(mslps[i]) if (math.isfinite(mslps[i]) and 92000.0 <= mslps[i] <= 106000.0) else None
                ps_pa = mslp_pa
                if ps_pa is None and math.isfinite(ncpss[i]) and 92000.0 <= ncpss[i] <= 106000.0:
                    ps_pa = float(ncpss[i])
                if ps_pa is None and math.isfinite(pss[i]) and 92000.0 <= pss[i] <= 106000.0:
                    ps_pa = float(pss[i])

                u_e = v_e = None
                if wdir is not None and wspd is not None:
                    rad = math.radians(wdir)
                    u_e = -wspd * math.sin(rad)
                    v_e = -wspd * math.cos(rad)

                if t_k is None and u_e is None and ps_pa is None:
                    continue

                sid = f"{lat:.2f}_{lon:.2f}"
                by_ship[sid] = {
                    "id": f"SH_{sid}",
                    "source": OBS_SRC_SHIP,
                    "lat": lat,
                    "lon": lon,
                    "elev": 0.0,
                    "t_k": t_k,
                    "td_k": td_k,
                    "u_e": u_e,
                    "v_e": v_e,
                    "ps_pa": ps_pa,
                }

        for blob in raw_blobs:
            self._decode_bufr_bytes(blob, _parse_ship)

        ships = list(by_ship.values())
        if ships:
            cache_file.write_text(json.dumps(ships), encoding="utf-8")
        return ships

    # ------------------------------------------------------------------
    # 3. DWD OpenData Pan-European Radiosondes (TEMP BUFR)
    # ------------------------------------------------------------------
    def fetch_radiosondes(self, target_dt: datetime, cache_dir: Path, window_min: int = 150) -> list[dict]:
        if eccodes is None:
            return []

        cache_file = cache_dir / "sondes_dwd.json"
        if cache_file.exists() and cache_file.stat().st_size > 10:
            return json.loads(cache_file.read_text(encoding="utf-8"))

        try:
            html = self._http_get(self.DWD_SONDE_BUFR_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [ObsIngest] DWD radiosonde index warning: {e}")
            return []

        matches = re.findall(r'href="(Z__C_EDZW_(\d{14})_[^"]+\.bin)"', html)
        chosen = []
        for fname, ts_str in matches:
            try:
                fdt = datetime.strptime(ts_str, "%Y%m%d%H%M%S")
            except ValueError:
                continue
            if abs((fdt - target_dt).total_seconds()) <= window_min * 60.0:
                chosen.append(fname)

        if not chosen:
            return []

        raw_blobs: list[bytes] = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(self._http_get, self.DWD_SONDE_BUFR_URL + fn, 15.0) for fn in chosen]
            for f in as_completed(futs):
                try:
                    raw_blobs.append(f.result())
                except Exception:
                    pass

        # Bin pressures onto ~36 clean log-p levels (1040..55 hPa so high-pressure surface sondes are kept)
        p_bins = np.geomspace(104000.0, 5500.0, 36)
        logp_edges = np.log(p_bins)
        sondes_by_stn: dict[str, dict] = {}

        def _parse_sonde(bid):
            lat = self._bufr_get_valid(bid, "latitude", self.lat_min, self.lat_max)
            lon = self._bufr_get_valid(bid, "longitude", self.lon_min, self.lon_max)
            if lat is None or lon is None:
                return
            blk = self._bufr_get_valid(bid, "blockNumber", 0, 99)
            num = self._bufr_get_valid(bid, "stationNumber", 0, 999)
            stn_id = f"{int(blk):02d}{int(num):03d}" if (blk is not None and num is not None) else f"{lat:.2f}_{lon:.2f}"

            try:
                p_arr = np.asarray(eccodes.codes_get_array(bid, "pressure"), dtype=np.float64)
                t_arr = np.asarray(eccodes.codes_get_array(bid, "airTemperature"), dtype=np.float64)
            except Exception:
                return
            n = len(p_arr)
            if n < 5 or len(t_arr) != n:
                return

            def _opt_arr(key: str) -> np.ndarray:
                try:
                    a = np.asarray(eccodes.codes_get_array(bid, key), dtype=np.float64)
                    return a if len(a) == n else np.full(n, np.nan)
                except Exception:
                    return np.full(n, np.nan)

            td_arr = _opt_arr("dewpointTemperature")
            wd_arr = _opt_arr("windDirection")
            ws_arr = _opt_arr("windSpeed")

            # Clean physical masks
            p_ok = np.isfinite(p_arr) & (p_arr >= 5000.0) & (p_arr <= 105000.0)
            if np.sum(p_ok) < 5:
                return

            # Bin onto ~35 vertical levels so 3000-point GPS sondes match model vertical density
            levels = []
            logp = np.log(np.where(p_ok, p_arr, 100000.0))
            for b in range(len(p_bins) - 1):
                lo_lp = logp_edges[b + 1]
                hi_lp = logp_edges[b]
                m = p_ok & (logp >= lo_lp) & (logp < hi_lp)
                if not np.any(m):
                    continue
                p_m = float(np.median(p_arr[m]))

                t_sub = t_arr[m]
                t_sub = t_sub[(t_sub >= 180.0) & (t_sub <= 330.0)]
                t_val = float(np.median(t_sub)) if len(t_sub) else None

                td_sub = td_arr[m]
                td_sub = td_sub[(td_sub >= 150.0) & (td_sub <= 320.0)]
                rh_val = _rh_from_t_td(t_val, float(np.median(td_sub))) if (t_val is not None and len(td_sub)) else None

                w_m = m & np.isfinite(wd_arr) & np.isfinite(ws_arr) & (wd_arr >= 0.0) & (wd_arr <= 360.0) & (ws_arr >= 0.0) & (ws_arr <= 120.0)
                u_val = v_val = None
                if np.any(w_m):
                    rad = np.radians(wd_arr[w_m])
                    u_val = float(np.median(-ws_arr[w_m] * np.sin(rad)))
                    v_val = float(np.median(-ws_arr[w_m] * np.cos(rad)))

                if t_val is not None or rh_val is not None or u_val is not None:
                    levels.append({"p": p_m, "t_k": t_val, "rh": rh_val, "u_e": u_val, "v_e": v_val})

            if len(levels) >= 4:
                prev = sondes_by_stn.get(stn_id)
                if prev is None or len(levels) > len(prev["levels"]):
                    sondes_by_stn[stn_id] = {"id": stn_id, "lat": lat, "lon": lon, "levels": levels}

        for blob in raw_blobs:
            self._decode_bufr_bytes(blob, _parse_sonde)

        sondes = list(sondes_by_stn.values())
        if sondes:
            cache_file.write_text(json.dumps(sondes), encoding="utf-8")
        return sondes

    # ------------------------------------------------------------------
    # 4. Pan-European All-Radar Composite (CHMI MAXZ + DWD dmax + RainViewer)
    # ------------------------------------------------------------------
    def fetch_radar_composite(
        self,
        target_dt: datetime,
        cache_dir: Path,
        use_cache: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Builds a [NY, NX] float32 dBZ composite on the active CZ-NM Lambert grid
        (`NaN` outside radar coverage, `-30.0` for calibrated clear air inside coverage).
        Merges all live European radar feeds in priority order:
          1. RainViewer pan-European mosaic (full Europe coverage)
          2. DWD OpenData `composite_dmax` ODIM_H5 (250 m calibrated DBZH, Germany + borders)
          3. CHMI OpenData `MAXZ` ODIM_H5 (1 km calibrated DBZH, Czechia + Moravia + borders)
        """
        if self.grid_lat_2d is None or self.grid_lon_2d is None:
            return None

        cache_npz = cache_dir / f"radar_dbz_2d_{NY}x{NX}.npz"
        if use_cache and cache_npz.exists():
            with np.load(cache_npz) as z:
                if "sources" in z.files:
                    self.last_radar_sources = [str(s) for s in z["sources"].tolist()]
                return z["dbz"].astype(np.float32)

        dbz_grid = np.full((NY, NX), np.nan, dtype=np.float32)
        sources: list[str] = []

        # A. RainViewer pan-European mosaic (covers full Europe footprint)
        rv_grid = self._fetch_rainviewer_grid(target_dt)
        if rv_grid is not None:
            dbz_grid = rv_grid
            sources.append("RainViewer")

        # B. DWD ODIM_H5 composite_dmax (250 m calibrated DBZH)
        # Never lets DWD border/Alpine beam blockage erase a valid neighboring-country RainViewer echo!
        dwd_grid = self._fetch_dwd_dmax_grid(target_dt, cache_dir)
        if dwd_grid is not None:
            valid_dwd = np.isfinite(dwd_grid) & ((dwd_grid >= 5.0) | (~np.isfinite(dbz_grid)))
            dbz_grid[valid_dwd] = dwd_grid[valid_dwd]
            sources.append("DWD-dmax")

        # C. CHMI OpenData MAXZ ODIM_H5 (1 km calibrated Czech CZRAD DBZH)
        chmi_grid = self._fetch_chmi_maxz_grid(target_dt, cache_dir)
        if chmi_grid is not None:
            # Inside Czech/border coverage: use CHMI calibrated echo (taking max where DWD also sees echo,
            # and preserving CHMI calibrated clear-air -30 dBZ where RainViewer had no echo!)
            chmi_fin = np.isfinite(chmi_grid)
            prev_echo = np.isfinite(dbz_grid) & (dbz_grid >= 5.0)
            chmi_echo = chmi_fin & (chmi_grid >= 5.0)
            both_echo = chmi_echo & prev_echo
            dbz_grid[both_echo] = np.maximum(dbz_grid[both_echo], chmi_grid[both_echo])
            only_chmi = chmi_echo & (~prev_echo)
            dbz_grid[only_chmi] = chmi_grid[only_chmi]
            chmi_clear_fill = chmi_fin & (~chmi_echo) & (~np.isfinite(dbz_grid))
            dbz_grid[chmi_clear_fill] = chmi_grid[chmi_clear_fill]
            sources.append("CHMI-MAXZ")

        self.last_radar_sources = sources
        if np.any(np.isfinite(dbz_grid)):
            if use_cache:
                np.savez_compressed(cache_npz, dbz=dbz_grid, sources=np.asarray(sources))
            return dbz_grid
        return None

    def _fetch_rainviewer_grid(self, target_dt: datetime) -> Optional[np.ndarray]:
        if Image is None:
            return None
        try:
            rv = json.loads(self._http_get(self.RAINVIEWER_API_URL, timeout=10.0).decode("utf-8"))
        except Exception as e:
            print(f"  [ObsIngest] RainViewer API warning: {e}")
            return None

        frames = rv.get("radar", {}).get("past", [])
        if not frames:
            return None
        target_ts = target_dt.replace(tzinfo=timezone.utc).timestamp()
        best_frame = min(frames, key=lambda fr: abs(float(fr.get("time", 0)) - target_ts))
        if abs(float(best_frame.get("time", 0)) - target_ts) > 5400.0:
            return None

        host = rv.get("host", "https://tilecache.rainviewer.com")
        path = best_frame["path"]

        # Use Zoom 6 for compact storm boxes (< 7 deg span) for 2x sharper detail, else Zoom 5
        span_deg = max(self.lat_max - self.lat_min, self.lon_max - self.lon_min)
        z = 6 if span_deg < 7.0 else 5
        n = float(1 << z)
        lat_rad = np.radians(self.grid_lat_2d)
        tx_f = ((self.grid_lon_2d + 180.0) / 360.0) * n
        ty_f = ((1.0 - np.log(np.tan(lat_rad) + 1.0 / np.cos(lat_rad)) / math.pi) * 0.5) * n

        tx_min, tx_max = int(np.floor(tx_f.min())), int(np.floor(tx_f.max()))
        ty_min, ty_max = int(np.floor(ty_f.min())), int(np.floor(ty_f.max()))

        tile_imgs: dict[tuple[int, int], np.ndarray] = {}
        coords = [(tx, ty) for tx in range(tx_min, tx_max + 1) for ty in range(ty_min, ty_max + 1)]

        def _get_tile(tx, ty):
            u = f"{host}{path}/256/{z}/{tx}/{ty}/0/0_0.png"
            raw = self._http_get(u, timeout=8.0)
            return (tx, ty), np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_get_tile, tx, ty) for tx, ty in coords]
            for f in as_completed(futs):
                try:
                    key, arr = f.result()
                    tile_imgs[key] = arr
                except Exception:
                    pass

        if not tile_imgs:
            return None

        # Assemble mosaic slab
        w_tiles = tx_max - tx_min + 1
        h_tiles = ty_max - ty_min + 1
        mosaic = np.zeros((h_tiles * 256, w_tiles * 256, 4), dtype=np.uint8)
        for (tx, ty), arr in tile_imgs.items():
            ox = (tx - tx_min) * 256
            oy = (ty - ty_min) * 256
            mosaic[oy : oy + 256, ox : ox + 256] = arr

        px = np.clip(np.rint((tx_f - tx_min) * 256.0).astype(np.int32), 0, mosaic.shape[1] - 1)
        py = np.clip(np.rint((ty_f - ty_min) * 256.0).astype(np.int32), 0, mosaic.shape[0] - 1)
        sampled = mosaic[py, px]  # [NY, NX, 4]

        # Blindspot-safe initialization: transparent RainViewer pixels can be EITHER clear air OR
        # radar blindspots (North Sea, Belarus, offshore Atlantic, Alpine beam blockage). Keep them
        # strictly NaN so 3DVar / LHN never artificially dries out precipitation inside blindspots!
        out_dbz = np.full((NY, NX), np.nan, dtype=np.float32)
        active = sampled[..., 3] > 25
        if np.any(active):
            rgb = sampled[active, :3].astype(np.float32)  # [N, 3]
            d2 = np.sum((rgb[:, None, :] - _RV_PALETTE_RGB[None, :, :]) ** 2, axis=2)
            idx = np.argmin(d2, axis=1)
            out_dbz[active] = _RV_PALETTE_DBZ[idx]
        return out_dbz

    def _fetch_dwd_dmax_grid(self, target_dt: datetime, cache_dir: Path) -> Optional[np.ndarray]:
        if h5py is None or pyproj is None:
            return None
        try:
            html = self._http_get(self.DWD_RADAR_DMAX_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception:
            return None

        matches = re.findall(r'href="(composite_dmax_(\d{8}_\d{4})-hd5)"', html)
        best_fn = None
        best_diff = 1e9
        for fn, ts_s in matches:
            try:
                fdt = datetime.strptime(ts_s, "%Y%m%d_%H%M")
            except ValueError:
                continue
            diff = abs((fdt - target_dt).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_fn = fn

        if best_fn is None or best_diff > 1800.0:
            return None

        tmp_h5 = cache_dir / "_tmp_dmax.h5"
        try:
            tmp_h5.write_bytes(self._http_get(self.DWD_RADAR_DMAX_URL + best_fn, timeout=15.0))
            with h5py.File(tmp_h5, "r") as hf:
                proj = pyproj.Proj(hf["where"].attrs["projdef"].decode())
                xs = float(hf["where"].attrs["xscale"])
                ys = float(hf["where"].attrs["yscale"])
                what = hf["dataset1/data1/what"].attrs
                gain = float(what["gain"])
                off = float(what["offset"])
                nodata = float(what.get("nodata", 65535.0))
                raw = hf["dataset1/data1/data"][:]
        except Exception as e:
            print(f"  [ObsIngest] DWD dmax read warning: {e}")
            return None
        finally:
            tmp_h5.unlink(missing_ok=True)

        x_m, y_m = proj(self.grid_lon_2d, self.grid_lat_2d)
        col = np.rint(x_m / xs).astype(np.int32)
        row = np.rint(-y_m / ys).astype(np.int32)
        inb = (row >= 1) & (row < raw.shape[0] - 1) & (col >= 1) & (col < raw.shape[1] - 1)

        out = np.full((NY, NX), np.nan, dtype=np.float32)
        r_in = row[inb]
        c_in = col[inb]
        # 3x3 max pooling around 250 m pixels to match 2 km grid cell peak reflectivity
        sub_max = np.zeros(r_in.size, dtype=np.uint16)
        has_data = np.zeros(r_in.size, dtype=bool)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                v = raw[r_in + dr, c_in + dc]
                valid_px = v != int(nodata)
                has_data |= valid_px
                sub_max = np.where(valid_px & (v > sub_max), v, sub_max)

        dbz_vals = np.where(sub_max > 0, sub_max.astype(np.float32) * gain + off, -30.0)
        vals_out = np.full(r_in.size, np.nan, dtype=np.float32)
        vals_out[has_data] = np.clip(dbz_vals[has_data], -30.0, 75.0)
        out[inb] = vals_out
        return out

    def _fetch_chmi_maxz_grid(self, target_dt: datetime, cache_dir: Path) -> Optional[np.ndarray]:
        """Fetch calibrated 1 km Czech CHMI OpenData MAXZ ODIM_H5 composite."""
        if h5py is None or pyproj is None:
            return None
        # Skip network call cleanly if domain does not overlap CHMI radar footprint (47.5..52.0 N, 10.8..20.2 E)
        if self.lat_max < 47.5 or self.lat_min > 52.0 or self.lon_max < 10.8 or self.lon_min > 20.2:
            return None
        try:
            html = self._http_get(self.CHMI_RADAR_MAXZ_URL, timeout=10.0).decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [ObsIngest] CHMI MAXZ index warning: {e}")
            return None

        matches = re.findall(r'href="(T_PABV[A-Z0-9_]*?_(\d{14})\.hdf)"', html)
        best_fn = None
        best_diff = 1e9
        for fn, ts_s in matches:
            try:
                fdt = datetime.strptime(ts_s, "%Y%m%d%H%M%S")
            except ValueError:
                continue
            diff = abs((fdt - target_dt).total_seconds())
            if diff < best_diff:
                best_diff = diff
                best_fn = fn

        if best_fn is None or best_diff > 1800.0:
            return None

        tmp_h5 = cache_dir / "_tmp_chmi_maxz.hdf"
        try:
            tmp_h5.write_bytes(self._http_get(self.CHMI_RADAR_MAXZ_URL + best_fn, timeout=15.0))
            with h5py.File(tmp_h5, "r") as hf:
                pdef = hf["where"].attrs["projdef"]
                if isinstance(pdef, bytes):
                    pdef = pdef.decode("utf-8", "ignore")
                pdef = pdef.replace("+nadgrids=@null", "").replace("+wktext", "")
                proj = pyproj.Proj(pdef)
                xs = float(hf["where"].attrs["xscale"])
                ys = float(hf["where"].attrs["yscale"])
                what = hf["dataset1/data1/what"].attrs
                gain = float(what.get("gain", 0.5))
                off = float(what.get("offset", -32.0))
                nodata = int(round(float(what.get("nodata", 255.0))))
                undetect = int(round(float(what.get("undetect", 0.0))))
                raw = hf["dataset1/data1/data"][:]
        except Exception as e:
            print(f"  [ObsIngest] CHMI MAXZ read warning: {e}")
            return None
        finally:
            tmp_h5.unlink(missing_ok=True)

        x_m, y_m = proj(self.grid_lon_2d, self.grid_lat_2d)
        col = np.floor(x_m / xs).astype(np.int32)
        row = np.floor(-y_m / ys).astype(np.int32)
        inb = (row >= 0) & (row < raw.shape[0]) & (col >= 0) & (col < raw.shape[1])
        if not np.any(inb):
            return None

        out = np.full((NY, NX), np.nan, dtype=np.float32)
        v = raw[row[inb], col[inb]]
        valid = v != nodata
        dbz_v = np.full(v.size, np.nan, dtype=np.float32)
        is_echo = valid & (v != undetect)
        is_clr = valid & (v == undetect)
        dbz_v[is_echo] = np.clip(v[is_echo].astype(np.float32) * gain + off, -30.0, 75.0)
        dbz_v[is_clr] = -30.0
        out[inb] = dbz_v
        return out

    # ------------------------------------------------------------------
    # Unified Fetch & Bundle Assembly
    # ------------------------------------------------------------------
    def collect(
        self,
        target_dt: datetime,
        use_stations: bool = True,
        use_sondes: bool = True,
        use_radar: bool = True,
        use_ships: bool = True,
    ) -> ObsBundle:
        """
        Fetches all configured observation types around `target_dt` (UTC naive),
        projects onto the active CZ-NM Lambert grid, rotates winds, and returns `ObsBundle`.
        """
        cache_dir = self.cache_root / target_dt.strftime("%Y%m%d_%H%MZ")
        cache_dir.mkdir(parents=True, exist_ok=True)

        types, srcs, xs, ys, ps, elevs, vals, errs = [], [], [], [], [], [], [], []

        def _add(otype, src, x, y, p_pa, elev, val, err):
            types.append(otype)
            srcs.append(src)
            xs.append(x)
            ys.append(y)
            ps.append(p_pa)
            elevs.append(elev)
            vals.append(val)
            errs.append(err)

        # Deduplication radii in grid cells & DX-tiered observation error stds (Phase 5: covers eu9km/us9km)
        is_eu = (float(DX) >= 8000.0)
        is_3k = (2500.0 <= float(DX) < 8000.0)
        synop_d2_min = 2.25
        metar_d2_min = 2.25 if is_eu else (4.0 if is_3k else 6.25)

        err_syn_t = 1.6 if is_eu else (1.3 if is_3k else 1.2)
        err_syn_uv = 2.2 if is_eu else (1.9 if is_3k else 1.8)
        err_syn_ps = 110.0 if is_eu else 100.0
        err_met_t = 2.0 if is_eu else (1.5 if is_3k else 1.4)
        err_met_rh = 0.16 if is_eu else (0.13 if is_3k else 0.12)
        err_met_uv = 2.5 if is_eu else (2.1 if is_3k else 2.0)
        err_met_ps = 150.0 if is_eu else (125.0 if is_3k else 120.0)

        synop_list, metar_list, ship_list, sonde_list = [], [], [], []
        synop_xy = []
        metar_kept = 0
        ships_kept = 0
        if use_stations:
            synop_intl = self.fetch_dwd_synop(target_dt, cache_dir)
            synop_ger = self.fetch_dwd_germany_geojson(target_dt, cache_dir)
            synop_list = synop_intl + synop_ger
            metar_list = self.fetch_metar(target_dt, cache_dir)

            # Merge SYNOP (intl + GER, deduplicated) + METAR (skipping near SYNOP)
            for st in synop_list:
                x, y, cosa, sina = self.proj.latlon_to_xy(st["lat"], st["lon"])
                if not self.proj.in_physical_domain(x, y, margin=self.rim_margin):
                    continue
                if synop_xy:
                    s_arr = np.array(synop_xy, dtype=np.float32)
                    if float(np.min((s_arr[:, 0] - float(x)) ** 2 + (s_arr[:, 1] - float(y)) ** 2)) < synop_d2_min:
                        continue
                synop_xy.append((float(x), float(y)))
                elev = float(st["elev"])
                if st["t_k"] is not None:
                    _add(OBS_TYPE_T, OBS_SRC_SYNOP, float(x), float(y), -1.0, elev, float(st["t_k"]), err_syn_t)
                    if st["td_k"] is not None:
                        _add(OBS_TYPE_RH, OBS_SRC_SYNOP, float(x), float(y), -1.0, elev, _rh_from_t_td(st["t_k"], st["td_k"]), 0.12 if is_eu else 0.10)
                if st["u_e"] is not None and st["v_e"] is not None:
                    ug = float(st["u_e"] * cosa - st["v_e"] * sina)
                    vg = float(st["u_e"] * sina + st["v_e"] * cosa)
                    _add(OBS_TYPE_U, OBS_SRC_SYNOP, float(x), float(y), -1.0, elev, ug, err_syn_uv)
                    _add(OBS_TYPE_V, OBS_SRC_SYNOP, float(x), float(y), -1.0, elev, vg, err_syn_uv)
                if st["ps_pa"] is not None:
                    _add(OBS_TYPE_PS, OBS_SRC_SYNOP, float(x), float(y), -1.0, elev, float(st["ps_pa"]), err_syn_ps)

            syn_arr = np.array(synop_xy, dtype=np.float32) if synop_xy else np.zeros((0, 2), dtype=np.float32)
            metar_xy: list[tuple[float, float]] = []
            for st in metar_list:
                x, y, cosa, sina = self.proj.latlon_to_xy(st["lat"], st["lon"])
                if not self.proj.in_physical_domain(x, y, margin=self.rim_margin):
                    continue
                if len(syn_arr) > 0:
                    d2 = (syn_arr[:, 0] - float(x)) ** 2 + (syn_arr[:, 1] - float(y)) ** 2
                    if float(np.min(d2)) < metar_d2_min:
                        continue
                # DA12: Deduplicate clustered metropolitan airports (METAR-vs-METAR thinning)
                if metar_xy:
                    m_arr = np.array(metar_xy, dtype=np.float32)
                    if float(np.min((m_arr[:, 0] - float(x)) ** 2 + (m_arr[:, 1] - float(y)) ** 2)) < metar_d2_min:
                        continue
                metar_xy.append((float(x), float(y)))
                metar_kept += 1
                elev = float(st["elev"])
                if st["t_k"] is not None:
                    _add(OBS_TYPE_T, OBS_SRC_METAR, float(x), float(y), -1.0, elev, float(st["t_k"]), err_met_t)
                    if st["td_k"] is not None:
                        _add(OBS_TYPE_RH, OBS_SRC_METAR, float(x), float(y), -1.0, elev, _rh_from_t_td(st["t_k"], st["td_k"]), err_met_rh)
                if st["u_e"] is not None and st["v_e"] is not None:
                    ug = float(st["u_e"] * cosa - st["v_e"] * sina)
                    vg = float(st["u_e"] * sina + st["v_e"] * cosa)
                    _add(OBS_TYPE_U, OBS_SRC_METAR, float(x), float(y), -1.0, elev, ug, err_met_uv)
                    _add(OBS_TYPE_V, OBS_SRC_METAR, float(x), float(y), -1.0, elev, vg, err_met_uv)
                if st["ps_pa"] is not None:
                    _add(OBS_TYPE_PS, OBS_SRC_METAR, float(x), float(y), -1.0, elev, float(st["ps_pa"]), err_met_ps)

        if use_ships:
            ship_list = self.fetch_dwd_ships(target_dt, cache_dir)
            ship_xy = []
            for sh in ship_list:
                x, y, cosa, sina = self.proj.latlon_to_xy(sh["lat"], sh["lon"])
                if not self.proj.in_physical_domain(x, y, margin=self.rim_margin):
                    continue
                if ship_xy:
                    sh_arr = np.array(ship_xy, dtype=np.float32)
                    if float(np.min((sh_arr[:, 0] - float(x)) ** 2 + (sh_arr[:, 1] - float(y)) ** 2)) < 2.25:
                        continue
                ship_xy.append((float(x), float(y)))
                ships_kept += 1
                if sh["t_k"] is not None:
                    _add(OBS_TYPE_T, OBS_SRC_SHIP, float(x), float(y), -1.0, 0.0, float(sh["t_k"]), 1.4)
                    if sh["td_k"] is not None:
                        _add(OBS_TYPE_RH, OBS_SRC_SHIP, float(x), float(y), -1.0, 0.0, _rh_from_t_td(sh["t_k"], sh["td_k"]), 0.12)
                if sh["u_e"] is not None and sh["v_e"] is not None:
                    ug = float(sh["u_e"] * cosa - sh["v_e"] * sina)
                    vg = float(sh["u_e"] * sina + sh["v_e"] * cosa)
                    _add(OBS_TYPE_U, OBS_SRC_SHIP, float(x), float(y), -1.0, 0.0, ug, 2.2)
                    _add(OBS_TYPE_V, OBS_SRC_SHIP, float(x), float(y), -1.0, 0.0, vg, 2.2)
                if sh["ps_pa"] is not None:
                    _add(OBS_TYPE_PS, OBS_SRC_SHIP, float(x), float(y), -1.0, 0.0, float(sh["ps_pa"]), 120.0)

        sondes_kept = 0
        if use_sondes:
            sonde_list = self.fetch_radiosondes(target_dt, cache_dir)
            for snd in sonde_list:
                x, y, cosa, sina = self.proj.latlon_to_xy(snd["lat"], snd["lon"])
                if not self.proj.in_physical_domain(x, y, margin=self.rim_margin):
                    continue
                sondes_kept += 1
                for lv in snd["levels"]:
                    p_pa = float(lv["p"])
                    if lv["t_k"] is not None:
                        _add(OBS_TYPE_T, OBS_SRC_SONDE, float(x), float(y), p_pa, 0.0, float(lv["t_k"]), 0.9)
                    if lv["rh"] is not None:
                        _add(OBS_TYPE_RH, OBS_SRC_SONDE, float(x), float(y), p_pa, 0.0, float(lv["rh"]), 0.10)
                    if lv["u_e"] is not None and lv["v_e"] is not None:
                        ug = float(lv["u_e"] * cosa - lv["v_e"] * sina)
                        vg = float(lv["u_e"] * sina + lv["v_e"] * cosa)
                        _add(OBS_TYPE_U, OBS_SRC_SONDE, float(x), float(y), p_pa, 0.0, ug, 1.5)
                        _add(OBS_TYPE_V, OBS_SRC_SONDE, float(x), float(y), p_pa, 0.0, vg, 1.5)

        radar_dbz_2d = self.fetch_radar_composite(target_dt, cache_dir) if use_radar else None

        bundle = ObsBundle(
            obs_type=np.asarray(types, dtype=np.int32),
            obs_source=np.asarray(srcs, dtype=np.int32),
            x=np.asarray(xs, dtype=np.float32),
            y=np.asarray(ys, dtype=np.float32),
            p_pa=np.asarray(ps, dtype=np.float32),
            elev_m=np.asarray(elevs, dtype=np.float32),
            val=np.asarray(vals, dtype=np.float32),
            err=np.asarray(errs, dtype=np.float32),
            radar_dbz_2d=radar_dbz_2d,
            summary={
                "synop_stations": len(synop_xy) if use_stations else 0,
                "metar_stations": metar_kept,
                "ship_buoys": ships_kept,
                "radiosondes": sondes_kept,
                "radar_echo_cells": int(np.sum(radar_dbz_2d >= 15.0)) if radar_dbz_2d is not None else 0,
                "radar_sources": list(self.last_radar_sources),
                "total_scalar_obs": len(vals),
            },
        )
        return bundle
