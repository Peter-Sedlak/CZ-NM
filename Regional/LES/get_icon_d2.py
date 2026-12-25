"""
Regional/LES/get_icon_d2.py - Live DWD ICON-D2 (2.2 km, 65 levels) Parallel Downloader

Fetches uncompressed GRIB2 boundary fields directly from DWD OpenData v1/m API:
  https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/
Supports all 8 daily ICON-D2 cycles (00, 03, 06, 09, 12, 15, 18, 21 UTC), hourly 0..48h.
Outputs the exact directory structure consumed by Regional/src/lbc_pipeline.py (icon_model="icon-d2").
"""

from __future__ import annotations

import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.error import HTTPError, URLError

ICON_D2_ROOT = "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p"

MODEL_LEVELS_D2 = list(range(1, 66))   # 65 ICON-D2 model levels (top -> bottom)
HHL_LEVELS_D2 = list(range(1, 67))     # 66 half-levels (HHL_66 = surface elevation HSURF)

MODEL_3D_VARS_D2 = [
    ("u", "U"),
    ("v", "V"),
    ("t", "T"),
    ("qv", "QV"),
    ("p", "P"),
]

# Optional 3D cloud hydrometeors (QC, QI) on live DWD ICON-D2 for warm-start & lateral LES cloud LBCs
HYDRO_3D_VARS_D2 = [
    ("qc", "QC"),
    ("qi", "QI"),
]

SINGLE_LEVEL_VARS_D2 = [
    ("ps", "PS"),
    ("t_2m", "T_2M"),
    ("td_2m", "TD_2M"),
    ("u_10m", "U_10M"),
    ("v_10m", "V_10M"),
    ("t_g", "T_G"),
    ("w_snow", "W_SNOW"),
    ("h_snow", "H_SNOW"),
    ("rho_snow", "RHO_SNOW"),
]

SOIL_T_DEPTHS_CM = [0, 1, 3, 9, 27, 81, 243, 729]
SOIL_W_DEPTHS_CM = [1, 3, 9, 27, 81, 243]


def _d2_url(param: str, date: str, init: str, fh: int, level_type: str = "single", level=None) -> str:
    iso_run = f"{date[:4]}-{date[4:6]}-{date[6:8]}T{init}%3A00"
    step = f"PT{int(fh):03d}H00M.grib2"
    p_up = param.upper()
    if level_type == "model":
        return f"{ICON_D2_ROOT}/{p_up}/lvt1/150/lv1/{int(level)}/r/{iso_run}/s/{step}"
    if level_type == "soil":
        dm = "0.0" if int(level) == 0 else f"{int(level) / 100.0:g}"
        return f"{ICON_D2_ROOT}/{p_up}/lvt1/106/lv1/{dm}/r/{iso_run}/s/{step}"
    return f"{ICON_D2_ROOT}/{p_up}/r/{iso_run}/s/{step}"


def _head_ok(url: str, timeout: float = 6.0) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "CZ-NM-LES/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def auto_detect_latest_icon_d2(max_fh: int = 12) -> Tuple[str, str]:
    """Find the most recent complete ICON-D2 cycle (00/03/06/09/12/15/18/21 UTC) on DWD OpenData."""
    now = datetime.now(timezone.utc)
    # Round down to 3h cycle and scan back up to 24h
    base_h = (now.hour // 3) * 3
    cur = now.replace(hour=base_h, minute=0, second=0, microsecond=0)
    probe_h = min(max(int(max_fh), 1), 48)
    for k in range(9):
        cand = cur - timedelta(hours=3 * k)
        d_s = cand.strftime("%Y%m%d")
        i_s = cand.strftime("%H")
        if _head_ok(_d2_url("PS", d_s, i_s, 0)) and _head_ok(_d2_url("T", d_s, i_s, probe_h, "model", 65)):
            return d_s, i_s
    raise RuntimeError("Could not detect any available ICON-D2 cycle on live DWD OpenData v1/m.")


def _download_one(url: str, dst: Path, timeout: int = 35, retries: int = 3) -> Tuple[bool, str]:
    if dst.exists() and dst.stat().st_size > 2048:
        return True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CZ-NM-LES/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            if tmp.stat().st_size < 1024:
                tmp.unlink(missing_ok=True)
                raise IOError("Truncated GRIB2 payload")
            tmp.replace(dst)
            return True, "ok"
        except (HTTPError, URLError, TimeoutError, IOError) as e:
            tmp.unlink(missing_ok=True)
            if isinstance(e, HTTPError) and e.code == 404:
                return False, f"404 {url}"
            if attempt == retries - 1:
                return False, f"{e} ({url})"
            time.sleep(0.8 * (attempt + 1))
    return False, url


def fetch_icon_d2(
    date: str,
    init: str,
    hours: List[int],
    target_dir: Path,
    workers: int = 16,
    skip_soil: bool = False,
) -> dict:
    """Download ICON-D2 (2.2 km, 65 levels) GRIB2s for the requested forecast hours."""
    t0 = time.perf_counter()
    target_dir = Path(target_dir)
    inv_dir = target_dir / "invariant"
    inv_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, Path, bool]] = []  # (url, dst, optional)

    # Invariant coordinates & surface elevation (HHL_66 + HSURF + SOILTYP)
    jobs.append((_d2_url("CLAT", date, init, 0), inv_dir / "CLAT.grib2", False))
    jobs.append((_d2_url("CLON", date, init, 0), inv_dir / "CLON.grib2", False))
    jobs.append((_d2_url("HHL", date, init, 0, "model", 66), inv_dir / "HHL_66.grib2", False))
    jobs.append((_d2_url("HSURF", date, init, 0), inv_dir / "HSURF.grib2", True))
    jobs.append((_d2_url("FR_LAND", date, init, 0), inv_dir / "FR_LAND.grib2", True))
    jobs.append((_d2_url("SOILTYP", date, init, 0), inv_dir / "SOILTYP.grib2", True))

    for fh in hours:
        fh_dir = target_dir / f"h{int(fh):03d}"
        fh_dir.mkdir(parents=True, exist_ok=True)
        for _, v_up in SINGLE_LEVEL_VARS_D2:
            jobs.append((_d2_url(v_up, date, init, fh, "single"), fh_dir / f"{v_up}.grib2", v_up in ("W_SNOW", "H_SNOW", "RHO_SNOW")))
        for _, v_up in MODEL_3D_VARS_D2:
            for lvl in MODEL_LEVELS_D2:
                jobs.append((_d2_url(v_up, date, init, fh, "model", lvl), fh_dir / f"{v_up}_{lvl}.grib2", False))
        for _, v_up in HYDRO_3D_VARS_D2:
            for lvl in MODEL_LEVELS_D2:
                jobs.append((_d2_url(v_up, date, init, fh, "model", lvl), fh_dir / f"{v_up}_{lvl}.grib2", True))
        if fh == 0 and not skip_soil:
            for d_cm in SOIL_T_DEPTHS_CM:
                jobs.append((_d2_url("T_SO", date, init, 0, "soil", d_cm), fh_dir / f"T_SO_{d_cm}.grib2", True))
            for d_cm in SOIL_W_DEPTHS_CM:
                jobs.append((_d2_url("W_SO", date, init, 0, "soil", d_cm), fh_dir / f"W_SO_{d_cm}.grib2", True))

    ok = cached = failed_req = failed_opt = 0
    print(f"[ICON-D2] Fetching {len(jobs)} GRIB2 files for {date} {init}Z ({len(hours)} hours, workers={workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one, u, p): (p, opt) for u, p, opt in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            p, opt = futs[fut]
            good, msg = fut.result()
            if good:
                if msg == "cached":
                    cached += 1
                else:
                    ok += 1
            else:
                if opt:
                    failed_opt += 1
                else:
                    failed_req += 1
                    if failed_req <= 8:
                        print(f"  [ICON-D2 FAIL] {p.name}: {msg}", flush=True)
            if i % 400 == 0 or i == len(jobs):
                print(
                    f"  [ICON-D2] {i:4d}/{len(jobs)} | dl={ok} cached={cached} fail={failed_req} opt_miss={failed_opt} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    if failed_req > 0:
        raise RuntimeError(f"ICON-D2 download incomplete: {failed_req} required GRIB2 files failed.")
    return {"downloaded": ok, "cached": cached, "failed_opt": failed_opt, "elapsed_s": time.perf_counter() - t0}
