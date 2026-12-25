#!/usr/bin/env python3
"""
CZ-NM Regional - ICON-EU Downloader
High-throughput parallel retrieval of ICON-EU boundary fields from DWD OpenData.
Streamlined for CZ-NM without WPS concatenation or grib_set repacking.
"""

import os
import sys
import time
import random
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import bz2
import shutil
import urllib.request
from urllib.error import HTTPError, URLError
import re

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.domain_config import ICON_RAW_DIR_DEFAULT

ICON_ROOT_DEFAULT = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
SOURCECOOP_ROOT_DEFAULT = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/dynamical/dwd-icon-grib/icon-eu/regular-lat-lon"
USER_AGENT = "CZ-NM/1.0"
_RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


class _SessionPool:
    """Thread-local HTTP keep-alive session manager (avoids 18,000+ TLS handshakes)."""

    def __init__(self):
        self._local = threading.local()
        self._lock = threading.Lock()
        self._sessions = []
        self._urllib_opener = urllib.request.build_opener()

    def get(self):
        if requests is None:
            return self._urllib_opener
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({
                "User-Agent": USER_AGENT,
                "Connection": "keep-alive",
            })
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._local.session = sess
            with self._lock:
                self._sessions.append(sess)
        return sess

    def reset_current(self):
        """Closes and drops the current thread's session after a broken keep-alive socket."""
        if requests is None:
            return
        sess = getattr(self._local, "session", None)
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
            self._local.session = None

    def close_all(self):
        with self._lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass


def _is_valid_grib2(path: Path) -> bool:
    """Returns True if path exists, is non-empty, and starts with GRIB magic bytes."""
    try:
        if (not path.exists()) or path.stat().st_size < 16:
            return False
        with open(path, "rb") as f:
            return f.read(4) == b"GRIB"
    except OSError:
        return False


def _build_icon_url(
    source: str,
    root_url: str,
    date: str,
    init: str,
    subdir: str,
    filename: str,
    *,
    var: str = None,
    level_type: str = "single",
    level=None,
    fh: int = 0,
) -> str:
    """Constructs the GRIB2 URL for either DWD live OpenData (v1/m) or Source Cooperative historical archive."""
    if source == "sourcecoop":
        iso_cycle = f"{date[:4]}-{date[4:6]}-{date[6:8]}T{init}"
        return f"{SOURCECOOP_ROOT_DEFAULT}/{iso_cycle}/{subdir}/{filename}"
    if "/v1/m/" in root_url:
        param = (var or subdir).upper()
        iso_run = f"{date[:4]}-{date[4:6]}-{date[6:8]}T{init}%3A00"
        step = f"PT{int(fh):03d}H00M.grib2"
        if level_type == "model":
            return f"{root_url}/{param}/lvt1/150/lv1/{int(level)}/r/{iso_run}/s/{step}"
        if level_type == "soil":
            dm = "0.0" if int(level) == 0 else f"{int(level) / 100.0:g}"
            return f"{root_url}/{param}/lvt1/106/lv1/{dm}/r/{iso_run}/s/{step}"
        return f"{root_url}/{param}/r/{iso_run}/s/{step}"
    return f"{root_url}/{init}/{subdir}/{filename}"


def _probe_url_exists(url: str, timeout: float = 6.0) -> bool:
    """Lightweight HEAD check used to auto-select DWD OpenData vs Source Cooperative archive."""
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CZ-NM/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def resolve_icon_source(date: str, init: str, source: str = "auto", root_url: str = ICON_ROOT_DEFAULT) -> str:
    """Resolves 'auto' to 'dwd' (live 24h OpenData) or 'sourcecoop' (historical 2026-02..present archive)."""
    if source in ("dwd", "sourcecoop"):
        return source
    probe_name = f"icon-eu_europe_regular-lat-lon_single-level_{date}{init}_000_PS.grib2.bz2"
    if _probe_url_exists(_build_icon_url("dwd", root_url, date, init, "ps", probe_name, var="PS", level_type="single", fh=0)):
        return "dwd"
    if init in ("00", "06", "12", "18") and _probe_url_exists(
        _build_icon_url("sourcecoop", root_url, date, init, "ps", probe_name, var="PS", level_type="single", fh=0)
    ):
        print(f" -> Cycle {date} {init}Z not on live DWD OpenData; using Source Cooperative ICON-EU archive.")
        return "sourcecoop"
    return "dwd"

# Model levels (1..74) and geometric height interfaces (1..75)
MODEL_LEVELS = list(range(1, 75))
HHL_LEVELS = list(range(1, 76))

# Strictly needed 3D and single-level variables
MODEL_3D_VARS = [
    ("u", "U"),
    ("v", "V"),
    ("t", "T"),
    ("qv", "QV"),
    ("p", "P"),
]

# Initial-condition-only (h000) 3D cloud hydrometeors (live DWD OpenData v1/m; optional fallback)
INIT_MODEL_3D_VARS = [
    ("qc", "QC"),
    ("qi", "QI"),
]

SINGLE_LEVEL_VARS = [
    ("ps", "PS"),
    ("t_2m", "T_2M"),
    ("qv_2m", "QV_2M"),
    ("u_10m", "U_10M"),
    ("v_10m", "V_10M"),
    ("t_g", "T_G"),
]

# Initial-condition-only (h000) snow, albedo, roughness & multi-layer soil variables
INIT_SINGLE_LEVEL_VARS = [
    ("w_snow", "W_SNOW"),
    ("h_snow", "H_SNOW"),
    ("rho_snow", "RHO_SNOW"),
    ("alb_rad", "ALB_RAD"),
    ("z0", "Z0"),
]

# Time-invariant land-surface & grid descriptor variables
INVARIANT_LAND_VARS = [
    ("soiltyp", "SOILTYP"),
    ("plcov", "PLCOV"),
    ("lai", "LAI"),
    ("hsurf", "HSURF"),
    ("fr_land", "FR_LAND"),
    ("clat", "CLAT"),
    ("clon", "CLON"),
]

# ICON-EU soil-level depths [cm] covering 0..2.43 m (W_SO) and 0..1.62 m (T_SO)
W_SO_DEPTHS_CM = [0, 1, 3, 9, 27, 81]
T_SO_DEPTHS_CM = [0, 2, 6, 18, 54, 162]

def auto_detect_latest_run(root_url):
    """Detects the genuinely newest complete (date, init) cycle on DWD OpenData."""
    try:
        if "/v1/m/" in root_url:
            with urllib.request.urlopen(f"{root_url}/PS/r/", timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
            runs = sorted(set(re.findall(r'(\d{4}-\d{2}-\d{2})T(\d{2})(?::|%3A)00/', html)))
            for d_iso, init in reversed(runs):
                d_str = d_iso.replace("-", "")
                u0 = f"{root_url}/PS/r/{d_iso}T{init}%3A00/s/PT000H00M.grib2"
                u3 = f"{root_url}/PS/r/{d_iso}T{init}%3A00/s/PT003H00M.grib2"
                if _probe_url_exists(u0) and _probe_url_exists(u3):
                    return d_str, init
            return "20261206", "00"

        with urllib.request.urlopen(f"{root_url}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
            inits = sorted(re.findall(r'href=["\']([012][0-9])/["\']', html))

        candidates = []
        for init in inits:
            test_url = f"{root_url}/{init}/ps/"
            try:
                with urllib.request.urlopen(test_url, timeout=10) as r:
                    h = r.read().decode("utf-8")
                    # Require at least f000 and f003 PS present before accepting cycle
                    matches = re.findall(r'_(\d{8})(\d{2})_(\d{3})_PS\.grib2', h)
                    if not matches:
                        continue
                    dates_for_init = sorted({m[0] for m in matches})
                    newest_date = dates_for_init[-1]
                    hours_avail = {m[2] for m in matches if m[0] == newest_date}
                    if "000" in hours_avail and ("001" in hours_avail or "003" in hours_avail):
                        candidates.append((newest_date, init))
            except Exception:
                continue

        if candidates:
            candidates.sort()
            return candidates[-1]
    except Exception as e:
        print(f"Warning: Could not auto-detect latest run: {e}")
    return "20261110", "00"

def _parse_retry_after(header_val, default_delay: float) -> float:
    if not header_val:
        return default_delay
    try:
        return max(default_delay, min(float(header_val), 30.0))
    except (TypeError, ValueError):
        return default_delay


def download_and_decompress(
    opener,
    url,
    dest_file,
    skip_existing=True,
    max_attempts=5,
    optional=False,
):
    """Downloads a .grib2 or .grib2.bz2 file and atomically writes verified GRIB2 to dest_file."""
    dest_file = Path(dest_file)
    if skip_existing and _is_valid_grib2(dest_file):
        return dest_file

    dest_file.parent.mkdir(parents=True, exist_ok=True)
    is_bz2 = url.lower().endswith(".bz2")
    tid = threading.get_ident()
    tmp_dl = dest_file.with_name(f"{dest_file.name}.{tid}.{'bz2' if is_bz2 else 'grib2'}.tmp")
    tmp_out = dest_file.with_name(f"{dest_file.name}.{tid}.out.tmp") if is_bz2 else tmp_dl
    is_pool = isinstance(opener, _SessionPool)

    for attempt in range(max_attempts):
        retry_delay = min(1.0 * (2 ** attempt), 12.0) + random.uniform(0.0, 0.5)
        try:
            if is_pool and requests is not None:
                sess = opener.get()
                with sess.get(url, timeout=(15, 45), stream=True) as resp:
                    status = resp.status_code
                    if status == 404 and optional:
                        return None
                    if status != 200:
                        if status in _RETRYABLE_HTTP_CODES:
                            retry_delay = _parse_retry_after(resp.headers.get("Retry-After"), retry_delay)
                        raise HTTPError(url, status, f"HTTP {status}", resp.headers, None)
                    with open(tmp_dl, "wb") as f_out:
                        for chunk in resp.iter_content(chunk_size=131072):
                            if chunk:
                                f_out.write(chunk)
            else:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                raw_opener = opener.get() if is_pool else opener
                with raw_opener.open(req, timeout=45) as resp, open(tmp_dl, "wb") as f_out:
                    shutil.copyfileobj(resp, f_out, length=131072)

            if is_bz2:
                with bz2.open(tmp_dl, "rb") as src, open(tmp_out, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=131072)
                tmp_dl.unlink(missing_ok=True)

            if not _is_valid_grib2(tmp_out):
                raise ValueError(f"Invalid or truncated GRIB2 payload for {dest_file.name}")

            os.replace(tmp_out, dest_file)
            return dest_file
        except HTTPError as e:
            tmp_dl.unlink(missing_ok=True)
            if is_bz2:
                tmp_out.unlink(missing_ok=True)
            if e.code == 404 and optional:
                return None
            if e.code in _RETRYABLE_HTTP_CODES and e.headers is not None:
                retry_delay = _parse_retry_after(e.headers.get("Retry-After"), retry_delay)
            if attempt < max_attempts - 1:
                time.sleep(retry_delay)
        except Exception:
            tmp_dl.unlink(missing_ok=True)
            if is_bz2:
                tmp_out.unlink(missing_ok=True)
            if is_pool:
                opener.reset_current()
            if attempt < max_attempts - 1:
                time.sleep(retry_delay)
    return None


def _run_recovery_sweeps(
    failed_items,
    workers: int,
    allow_sourcecoop_fallback: bool = False,
):
    """
    Runs up to 3 dedicated recovery passes on transient failures at reduced concurrency
    before giving up, optionally trying Source Cooperative fallback on the final pass.
    failed_items: list of (url, dest, fallback_url, skip_existing)
    Returns: (recovered_count, remaining_items)
    """
    if not failed_items:
        return 0, []

    remaining = list(failed_items)
    recovered = 0
    sweep_waits = (5.0, 15.0, 30.0)
    sweep_workers = max(1, min(4, int(workers)))

    for sweep_idx, wait_s in enumerate(sweep_waits, start=1):
        if not remaining:
            break
        print(
            f"\n[Recovery {sweep_idx}/{len(sweep_waits)}] Retrying {len(remaining)} failed file(s) "
            f"after {wait_s:.0f}s cooldown ({sweep_workers} workers, fresh keep-alive sessions)..."
        )
        time.sleep(wait_s)
        pool_mgr = _SessionPool()
        next_remaining = []
        try:
            with ThreadPoolExecutor(max_workers=sweep_workers) as pool:
                futures = {
                    pool.submit(
                        download_and_decompress,
                        pool_mgr,
                        u,
                        d,
                        skip_ex,
                        5,
                        False,
                    ): (u, d, fb_u, skip_ex)
                    for u, d, fb_u, skip_ex in remaining
                }
                for f in as_completed(futures):
                    item = futures[f]
                    if f.result() is not None:
                        recovered += 1
                        print(f"  RECOVERED: {item[1].parent.name}/{item[1].name}")
                    else:
                        next_remaining.append(item)
        finally:
            pool_mgr.close_all()
        remaining = next_remaining

    # Optional Source Cooperative last-resort fallback if live DWD permanently 404s a single file
    if remaining and allow_sourcecoop_fallback:
        fb_candidates = [it for it in remaining if it[2]]
        if fb_candidates:
            print(
                f"\n[Fallback] Trying Source Cooperative archive for {len(fb_candidates)} "
                f"still-missing file(s)..."
            )
            pool_mgr = _SessionPool()
            still_missing = [it for it in remaining if not it[2]]
            try:
                with ThreadPoolExecutor(max_workers=sweep_workers) as pool:
                    futures = {
                        pool.submit(
                            download_and_decompress,
                            pool_mgr,
                            fb_u,
                            d,
                            skip_ex,
                            4,
                            False,
                        ): (u, d, fb_u, skip_ex)
                        for u, d, fb_u, skip_ex in fb_candidates
                    }
                    for f in as_completed(futures):
                        item = futures[f]
                        if f.result() is not None:
                            recovered += 1
                            print(f"  RECOVERED (sourcecoop): {item[1].parent.name}/{item[1].name}")
                        else:
                            still_missing.append(item)
            finally:
                pool_mgr.close_all()
            remaining = still_missing

    return recovered, remaining


def fetch_icon_eu(date, init, hours, target_dir, root_url=ICON_ROOT_DEFAULT, workers=16, levels=None, skip_hhl=False, skip_soil=False, source="auto"):
    """
    Downloads all required invariant, 3D, surface, and initial (h000) soil/snow/veg fields.
    levels: optional list of model levels to download (defaults to 1..74)
    source: 'auto' (live DWD OpenData with fallback to Source Cooperative archive), 'dwd', or 'sourcecoop'
    """
    t0 = time.monotonic()
    active_source = resolve_icon_source(str(date), str(init), source=source, root_url=root_url)
    can_fallback_sc = (source == "auto" and active_source == "dwd" and str(init) in ("00", "06", "12", "18"))
    target_path = Path(target_dir)
    invariant_dir = target_path / "invariant"
    invariant_dir.mkdir(parents=True, exist_ok=True)

    target_levels = levels if levels is not None else MODEL_LEVELS
    session_pool = _SessionPool()
    http_mode = "requests/keep-alive" if requests is not None else "urllib"

    print("=" * 80)
    print(f" ICON-EU Parallel Downloader (CZ-NM Optimized | source={active_source} | {http_mode})")
    print(f" Run: {date} {init}Z | Forecast Hours: {hours}")
    print(f" Target Directory: {target_path}")
    print(f" Parallel Workers: {workers} threads")
    print("=" * 80)

    total_downloaded = 0
    failed_required = []  # list of (url, dest, fallback_url, skip_existing)
    land_refresh_dests = set()
    cycle_marker = invariant_dir / ".land_cycle"

    try:
        # 1. Download Invariant Heights (HHL) - Only once if requested
        if not skip_hhl:
            print(f"\n[1/2] Checking invariant geometric heights (HHL)...")
            tasks_inv = []
            for lev in range(1, len(target_levels) + 2 if levels is not None else 76):
                dest = invariant_dir / f"HHL_{lev}.grib2"
                if not _is_valid_grib2(dest):
                    fname = f"icon-eu_europe_regular-lat-lon_time-invariant_{date}{init}_{lev}_HHL.grib2.bz2"
                    url = _build_icon_url(active_source, root_url, date, init, "hhl", fname, var="HHL", level_type="model", level=lev, fh=0)
                    fb_url = _build_icon_url("sourcecoop", root_url, date, init, "hhl", fname, var="HHL", level_type="model", level=lev, fh=0) if can_fallback_sc else None
                    tasks_inv.append((url, dest, fb_url))

            if tasks_inv:
                print(f" -> Downloading {len(tasks_inv)} missing HHL interface files...")
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(download_and_decompress, session_pool, url, dst): (url, dst, fb) for url, dst, fb in tasks_inv}
                    for f in as_completed(futures):
                        if f.result() is not None:
                            total_downloaded += 1
                        else:
                            u, d, fb = futures[f]
                            failed_required.append((u, d, fb, True))
                            print(f"  FAILED (queued for retry): {d.name} from {u}")
            print(" -> Invariant heights verified.")

        if not skip_soil:
            print("\n[1b/2] Checking invariant/seasonal land fields (SOILTYP, PLCOV, LAI)...")
            cached_date = cycle_marker.read_text(encoding="utf-8").strip() if cycle_marker.exists() else ""
            force_refresh_veg = (cached_date != str(date))
            tasks_land_inv = []
            for subdir, var in INVARIANT_LAND_VARS:
                if var in ("CLAT", "CLON") and (active_source != "dwd" or "/v1/m/" not in root_url):
                    continue
                dest = invariant_dir / f"{var}.grib2"
                if force_refresh_veg or (not _is_valid_grib2(dest)):
                    fname = f"icon-eu_europe_regular-lat-lon_time-invariant_{date}{init}_{var}.grib2.bz2"
                    url = _build_icon_url(active_source, root_url, date, init, subdir, fname, var=var, level_type="invariant", fh=0)
                    fb_url = None
                    if can_fallback_sc and var not in ("CLAT", "CLON"):
                        fb_url = _build_icon_url("sourcecoop", root_url, date, init, subdir, fname, var=var, level_type="invariant", fh=0)
                    tasks_land_inv.append((url, dest, fb_url))
            if tasks_land_inv:
                reason = f"date changed ({cached_date or 'none'} -> {date})" if force_refresh_veg else "missing files"
                print(f" -> Fetching {len(tasks_land_inv)} seasonal land files ({reason})...")
                ok = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(download_and_decompress, session_pool, url, dst, False): (url, dst, fb) for url, dst, fb in tasks_land_inv}
                    for f in as_completed(futures):
                        if f.result() is not None:
                            ok += 1
                            total_downloaded += 1
                        else:
                            u, d, fb = futures[f]
                            land_refresh_dests.add(d)
                            failed_required.append((u, d, fb, False))
                            print(f"  FAILED (queued for retry): {d.name} from {u}")
                if ok == len(tasks_land_inv):
                    cycle_marker.write_text(str(date), encoding="utf-8")
            print(" -> Seasonal land fields verified.")

        # 2. Download Forecast Hours
        for fh in hours:
            fff = f"{fh:03d}"
            hour_dir = target_path / f"h{fff}"
            hour_dir.mkdir(parents=True, exist_ok=True)

            tasks = []  # (url, dest, optional, fallback_url)
            # Single-level fields
            for subdir, var in SINGLE_LEVEL_VARS:
                dest = hour_dir / f"{var}.grib2"
                if not _is_valid_grib2(dest):
                    fname = f"icon-eu_europe_regular-lat-lon_single-level_{date}{init}_{fff}_{var}.grib2.bz2"
                    url = _build_icon_url(active_source, root_url, date, init, subdir, fname, var=var, level_type="single", fh=fh)
                    fb_url = _build_icon_url("sourcecoop", root_url, date, init, subdir, fname, var=var, level_type="single", fh=fh) if can_fallback_sc else None
                    tasks.append((url, dest, False, fb_url))

            # Initial-condition-only (h000) snowpack & multi-layer soil moisture/temperature
            if (not skip_soil) and int(fh) == 0:
                for subdir, var in INIT_SINGLE_LEVEL_VARS:
                    dest = hour_dir / f"{var}.grib2"
                    if not _is_valid_grib2(dest):
                        fname = f"icon-eu_europe_regular-lat-lon_single-level_{date}{init}_{fff}_{var}.grib2.bz2"
                        url = _build_icon_url(active_source, root_url, date, init, subdir, fname, var=var, level_type="single", fh=fh)
                        fb_url = _build_icon_url("sourcecoop", root_url, date, init, subdir, fname, var=var, level_type="single", fh=fh) if can_fallback_sc else None
                        tasks.append((url, dest, False, fb_url))
                for depth in W_SO_DEPTHS_CM:
                    dest = hour_dir / f"W_SO_{depth}.grib2"
                    if not _is_valid_grib2(dest):
                        fname = f"icon-eu_europe_regular-lat-lon_soil-level_{date}{init}_{fff}_{depth}_W_SO.grib2.bz2"
                        url = _build_icon_url(active_source, root_url, date, init, "w_so", fname, var="W_SO", level_type="soil", level=depth, fh=fh)
                        fb_url = _build_icon_url("sourcecoop", root_url, date, init, "w_so", fname, var="W_SO", level_type="soil", level=depth, fh=fh) if can_fallback_sc else None
                        tasks.append((url, dest, False, fb_url))
                for depth in T_SO_DEPTHS_CM:
                    dest = hour_dir / f"T_SO_{depth}.grib2"
                    if not _is_valid_grib2(dest):
                        fname = f"icon-eu_europe_regular-lat-lon_soil-level_{date}{init}_{fff}_{depth}_T_SO.grib2.bz2"
                        url = _build_icon_url(active_source, root_url, date, init, "t_so", fname, var="T_SO", level_type="soil", level=depth, fh=fh)
                        fb_url = _build_icon_url("sourcecoop", root_url, date, init, "t_so", fname, var="T_SO", level_type="soil", level=depth, fh=fh) if can_fallback_sc else None
                        tasks.append((url, dest, False, fb_url))

            # 3D Model levels
            for lev in target_levels:
                for subdir, var in MODEL_3D_VARS:
                    dest = hour_dir / f"{var}_{lev}.grib2"
                    if not _is_valid_grib2(dest):
                        fname = f"icon-eu_europe_regular-lat-lon_model-level_{date}{init}_{fff}_{lev}_{var}.grib2.bz2"
                        url = _build_icon_url(active_source, root_url, date, init, subdir, fname, var=var, level_type="model", level=lev, fh=fh)
                        fb_url = _build_icon_url("sourcecoop", root_url, date, init, subdir, fname, var=var, level_type="model", level=lev, fh=fh) if can_fallback_sc else None
                        tasks.append((url, dest, False, fb_url))
                # Optional h000 3D cloud liquid/ice (QC, QI) on live DWD OpenData & Source Coop archive -> prevents cold-start stratus burn-off
                if int(fh) == 0 and active_source in ("dwd", "sourcecoop"):
                    for subdir, var in INIT_MODEL_3D_VARS:
                        dest = hour_dir / f"{var}_{lev}.grib2"
                        if not _is_valid_grib2(dest):
                            fname = f"icon-eu_europe_regular-lat-lon_model-level_{date}{init}_{fff}_{lev}_{var}.grib2.bz2"
                            url = _build_icon_url(active_source, root_url, date, init, subdir, fname, var=var, level_type="model", level=lev, fh=fh)
                            tasks.append((url, dest, True, None))

            if tasks:
                print(f"\n[2/2] Fetching forecast hour {fff} ({len(tasks)} files to download)...")
                done = 0
                failed = 0
                opt_failed = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(download_and_decompress, session_pool, u, d, True, 5, opt): (u, d, opt, fb)
                        for u, d, opt, fb in tasks
                    }
                    for f in as_completed(futures):
                        res = f.result()
                        if res:
                            done += 1
                            total_downloaded += 1
                        else:
                            u, d, opt, fb = futures[f]
                            if opt:
                                opt_failed += 1
                            else:
                                failed += 1
                                failed_required.append((u, d, fb, True))
                                print(f"  FAILED (queued for retry): {d.name} from {u}")
                opt_msg = f", {opt_failed} optional skipped" if opt_failed else ""
                retry_msg = f" ({failed} queued for retry{opt_msg})" if failed else f" (0 failed{opt_msg})"
                print(f" -> Hour {fff}: {done}/{len(tasks)} files downloaded{retry_msg}.")
            else:
                print(f"\n[2/2] Forecast hour {fff}: All required files already exist locally.")
    finally:
        session_pool.close_all()

    # 3. End-of-run recovery sweep for any transient failures so 1/18589 hiccup never aborts a run
    if failed_required:
        recovered, remaining = _run_recovery_sweeps(
            failed_required,
            workers=workers,
            allow_sourcecoop_fallback=can_fallback_sc,
        )
        total_downloaded += recovered
        remaining_dests = {it[1] for it in remaining}
        if land_refresh_dests and not (land_refresh_dests & remaining_dests):
            cycle_marker.write_text(str(date), encoding="utf-8")
        if remaining:
            print(f"\n[ERROR] {len(remaining)} required file(s) still failed after all recovery passes:")
            for u, d, _, _ in remaining[:20]:
                print(f"  STILL FAILED: {d.parent.name}/{d.name} from {u}")
            if len(remaining) > 20:
                print(f"  ... and {len(remaining) - 20} more.")
        failed_required = remaining

    elapsed = time.monotonic() - t0
    total_failed = len(failed_required)
    print(f"\nICON-EU download complete in {elapsed / 60.0:.2f} min! New files: {total_downloaded}, failed: {total_failed}")
    return {"downloaded": total_downloaded, "failed": total_failed}

def main():
    parser = argparse.ArgumentParser(description="CZ-NM ICON-EU Parallel Downloader")
    parser.add_argument("--date", type=str, default=None, help="Run date YYYYMMDD (default: auto-detect latest)")
    parser.add_argument("--init", type=str, default=None, choices=["00", "03", "06", "09", "12", "15", "18", "21"], help="Init hour HH (default: auto-detect)")
    parser.add_argument("--hours", type=int, nargs="+", default=None, help="Specific forecast hours (e.g. 0 1 2 3)")
    parser.add_argument("--max_hour", type=int, default=24, help="Max forecast hour (default: 24)")
    parser.add_argument("--cadence", type=int, default=1, choices=[1, 3], help="Timestep cadence in hours (default: 1)")
    parser.add_argument("--target_dir", type=str, default=None, help="Target storage directory")
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads (default: 16)")
    parser.add_argument("--skip_hhl", action="store_true", help="Skip invariant HHL downloads (LBC pipeline uses P levels directly)")
    parser.add_argument("--skip_soil", action="store_true", help="Skip downloading initial soil/snow/vegetation fields (W_SO, T_SO, W_SNOW, SOILTYP, PLCOV, LAI)")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "dwd", "sourcecoop"], help="ICON-EU source: auto (live DWD with Source Coop fallback), dwd, or sourcecoop")

    args = parser.parse_args()

    # Determine date and init
    if not args.date or not args.init:
        latest_date, latest_init = auto_detect_latest_run(ICON_ROOT_DEFAULT)
        date = args.date or latest_date
        init = args.init or latest_init
    else:
        date = args.date
        init = args.init

    # Determine forecast hours
    if args.hours is not None:
        hours = sorted(set(args.hours))
    else:
        hours = list(range(0, args.max_hour + 1, args.cadence))

    # Determine target directory
    if not args.target_dir:
        base_dir = ICON_RAW_DIR_DEFAULT
    else:
        base_dir = Path(args.target_dir)

    res = fetch_icon_eu(date, init, hours, base_dir, workers=args.workers, skip_hhl=args.skip_hhl, skip_soil=args.skip_soil, source=args.source)
    if res["failed"] > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()
