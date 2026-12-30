"""
Regional/Historic/historic_config.py - Relocatable Global Domain Spec, Presets & Static Geodata

Creates a fresh high-resolution Copernicus GLO-90 (90m) + CORINE 100m / ESA WorldCover 10m +
ISRIC SoilGrids 250m static file for ANY custom historic domain on Earth, and resolves optimal
reanalysis source (CERRA / ERA5 / NOAA 20CRv3) from date and geographic footprint.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

REGIONAL_ROOT = Path(__file__).resolve().parent.parent

# CERRA operational temporal span (Copernicus CDS reanalysis-cerra-*: 1984-09-01 -> present)
CERRA_START = datetime(1984, 9, 1, 0, 0)
CERRA_END: Optional[datetime] = None  # Open-ended (ongoing CDS updates to present)

# ERA5 operational temporal span
ERA5_START = datetime(1940, 1, 1, 0, 0)

# NOAA-CIRES-DOE 20CRv3 temporal span (1806..1835 experimental, 1836..2015 full)
TWENTYCR_EXP_START = datetime(1806, 1, 1, 0, 0)
TWENTYCR_START = datetime(1836, 1, 1, 0, 0)
TWENTYCR_END = datetime(2015, 12, 31, 21, 0)

# NCEP GFS 0.25 deg archive (UCAR GDEX d084001: 2015-01-15 -> present + AWS S3 2021-02-26 -> today)
GFS_GDEX_START = datetime(2015, 1, 15, 0, 0)

# NCEP GDAS/FNL Global Final Analyses (UCAR GDEX: d083002 1.0° 1999-07-30+, d083003 0.25° 2015-07-08+)
FNL_START = datetime(1999, 7, 30, 18, 0)
FNL_0P25_START = datetime(2015, 7, 8, 0, 0)

# DWD ICON-EU 6.5 km Source Cooperative regular-lat-lon archive (zero login, 00/06/12/18Z cycles)
ICON_EU_START = datetime(2026, 2, 10, 0, 0)
ICON_EU_REG_END = datetime(2026, 12, 3, 0, 0)


@dataclass(frozen=True)
class HistoricDomainSpec:
    tag: str
    center_lat: float
    center_lon: float
    nx: int = 500
    ny: int = 450
    nz: int = 70
    dx: float = 3000.0

    @property
    def static_filename(self) -> str:
        return f"static_{self.tag}.npz"

    @property
    def static_path(self) -> Path:
        return REGIONAL_ROOT / "data" / "static" / self.static_filename


@dataclass(frozen=True)
class HistoricPreset:
    name: str
    description: str
    date: str          # YYYYMMDD
    init: str          # HH
    hours: int
    source: str        # auto | cerra | era5 | 20crv3
    center_lat: float
    center_lon: float
    nx: int
    ny: int
    dx: float
    nz: int = 70


# Curated famous historic weather events (all parameters remain freely overridable on CLI)
PRESETS: Dict[str, HistoricPreset] = {
    "moravia_ef4": HistoricPreset(
        name="moravia_ef4",
        description="2021 South Moravia EF4 Tornado (Hodonín / Hrusky)",
        date="20210624", init="06", hours=24, source="cerra",
        center_lat=48.85, center_lon=17.05, nx=500, ny=450, dx=2000.0,
    ),
    "medicane_ianos": HistoricPreset(
        name="medicane_ianos",
        description="2020 Medicane Ianos (Ionian Sea / Greece)",
        date="20200917", init="00", hours=48, source="cerra",
        center_lat=37.80, center_lon=19.20, nx=550, ny=500, dx=3000.0,
    ),
    "elbe_2002": HistoricPreset(
        name="elbe_2002",
        description="August 2002 Central European Vb Catastrophic Flood (Elbe/Vltava)",
        date="20020811", init="00", hours=72, source="cerra",
        center_lat=49.50, center_lon=14.20, nx=550, ny=500, dx=3000.0,
    ),
    "kyrill_2007": HistoricPreset(
        name="kyrill_2007",
        description="January 2007 European Windstorm Kyrill",
        date="20070118", init="00", hours=36, source="cerra",
        center_lat=51.00, center_lon=11.00, nx=600, ny=500, dx=3000.0,
    ),
    "storm_daniel": HistoricPreset(
        name="storm_daniel",
        description="September 2023 Medicane Daniel (Greece / Libya)",
        date="20230908", init="00", hours=72, source="era5",
        center_lat=35.50, center_lon=19.50, nx=500, ny=450, dx=4000.0,
    ),
    "northsea_1953": HistoricPreset(
        name="northsea_1953",
        description="1953 North Sea Flood & Extratropical Cyclone",
        date="19530131", init="00", hours=48, source="era5",
        center_lat=54.50, center_lon=4.50, nx=500, ny=450, dx=4000.0,
    ),
    "moore_1999": HistoricPreset(
        name="moore_1999",
        description="1999 Bridge Creek-Moore F5 Tornado Outbreak (Oklahoma)",
        date="19990503", init="12", hours=24, source="era5",
        center_lat=35.30, center_lon=-97.50, nx=500, ny=450, dx=3000.0,
    ),
    "winter_1929": HistoricPreset(
        name="winter_1929",
        description="February 1929 Great European Deep Freeze (-42 C in Bohemia)",
        date="19290210", init="00", hours=48, source="20crv3",
        center_lat=50.00, center_lon=14.50, nx=400, ny=350, dx=9000.0,
    ),
    "blizzard_1888": HistoricPreset(
        name="blizzard_1888",
        description="March 1888 Great Blizzard (US East Coast)",
        date="18880311", init="00", hours=60, source="20crv3",
        center_lat=40.50, center_lon=-73.50, nx=400, ny=350, dx=9000.0,
    ),
    "baltic_1872": HistoricPreset(
        name="baltic_1872",
        description="November 1872 Baltic Sea Catastrophic Storm Surge",
        date="18721112", init="00", hours=48, source="20crv3",
        center_lat=54.50, center_lon=13.00, nx=400, ny=350, dx=9000.0,
    ),
}


def make_domain_tag(center_lat: float, center_lon: float, nx: int, ny: int, dx: float, tag: Optional[str] = None) -> str:
    if tag and tag.strip():
        return tag.strip()
    ns = f"{abs(center_lat):.2f}{'N' if center_lat >= 0 else 'S'}"
    ew = f"{abs(center_lon):.2f}{'E' if center_lon >= 0 else 'W'}"
    dx_lbl = f"{int(round(dx))}m" if dx < 1000.0 else f"{dx/1000.0:.1f}km".replace(".0km", "km")
    return f"hist_{ns}_{ew}_{int(nx)}x{int(ny)}_{dx_lbl}"


def build_historic_env(
    spec: HistoricDomainSpec,
    lbc_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Build environment variables consumed by Regional/src/domain_config.py."""
    env = os.environ.copy()
    env["CZNM_PROFILE"] = "historic"
    env["CZNM_CUSTOM_DOMAIN"] = "1"
    env["CZNM_CENTER_LAT"] = f"{spec.center_lat:.5f}"
    env["CZNM_CENTER_LON"] = f"{spec.center_lon:.5f}"
    env["CZNM_NX"] = str(int(spec.nx))
    env["CZNM_NY"] = str(int(spec.ny))
    env["CZNM_NZ"] = str(int(spec.nz))
    env["CZNM_DX"] = f"{spec.dx:.2f}"
    env["CZNM_DOMAIN_TAG"] = spec.tag
    if lbc_dir is not None:
        env["CZNM_CUSTOM_LBC_DIR"] = str(lbc_dir)
    if out_dir is not None:
        env["CZNM_CUSTOM_OUT_DIR"] = str(out_dir)
    return env


def is_inside_cerra_footprint(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> bool:
    """
    Conservative check for whether a bounding box fits comfortably inside the CERRA 5.5 km
    Lambert domain (approx. 24N..72N in Europe/Med, -25W..45E at mid-latitudes).
    """
    return (lat_min >= 24.0) and (lat_max <= 72.0) and (lon_min >= -28.0) and (lon_max <= 48.0)


def is_inside_icon_eu_footprint(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> bool:
    """Check whether a bounding box fits inside the DWD ICON-EU 6.5 km regular-lat-lon domain."""
    return (lat_min >= 29.5) and (lat_max <= 70.5) and (lon_min >= -23.5) and (lon_max <= 62.5)


def resolve_reanalysis_source(
    requested: str,
    start_dt: datetime,
    end_dt: datetime,
    lat_bounds: Tuple[float, float],
    lon_bounds: Tuple[float, float],
) -> str:
    """Resolve 'auto' -> 'cerra' | 'era5' | '20crv3' based on date span and domain footprint."""
    req = requested.strip().lower()
    if req != "auto":
        if req in ("cerra", "cerra_ic"):
            chk_end = start_dt if req == "cerra_ic" else end_dt
            if start_dt < CERRA_START or (CERRA_END is not None and chk_end > CERRA_END):
                span = f"{CERRA_START:%Y-%m-%d}..{CERRA_END:%Y-%m-%d}" if CERRA_END else f"{CERRA_START:%Y-%m-%d}..present"
                raise ValueError(
                    f"CERRA covers {span}, "
                    f"requested {start_dt:%Y-%m-%d %H}Z..{end_dt:%Y-%m-%d %H}Z. Use --source era5 or --source 20crv3."
                )
            if not is_inside_cerra_footprint(lat_bounds[0], lat_bounds[1], lon_bounds[0], lon_bounds[1]):
                raise ValueError(
                    f"Domain lat={lat_bounds}, lon={lon_bounds} lies outside CERRA's European footprint. "
                    "Use --source era5 (1940+) or --source 20crv3 (1836-2015)."
                )
        elif req == "era5":
            if start_dt < ERA5_START:
                raise ValueError(
                    f"ERA5 begins {ERA5_START:%Y-%m-%d}. For pre-1940 events (back to 1836 / 1806), use --source 20crv3."
                )
        elif req == "20crv3":
            if start_dt < TWENTYCR_EXP_START or end_dt > TWENTYCR_END:
                raise ValueError(
                    f"NOAA 20CRv3 covers 1836..2015 (1806..1835 experimental); requested {start_dt:%Y-%m-%d}..{end_dt:%Y-%m-%d}."
                )
        elif req in ("gfs", "gfs_anl"):
            if start_dt < GFS_GDEX_START:
                raise ValueError(
                    f"NCEP GFS 0.25 deg archive (UCAR GDEX d084001) begins {GFS_GDEX_START:%Y-%m-%d}. "
                    "For earlier events, use --source fnl (1999+), era5, cerra, or 20crv3."
                )
        elif req == "fnl":
            if start_dt < FNL_START:
                raise ValueError(
                    f"NCEP GDAS/FNL archive begins {FNL_START:%Y-%m-%d} (1.0° 1999-2015, 0.25° 2015-present). "
                    "For earlier events, use --source era5 (1940+), cerra (1984+ Europe), or 20crv3 (1806-2015)."
                )
        elif req == "icon_eu":
            if not is_inside_icon_eu_footprint(lat_bounds[0], lat_bounds[1], lon_bounds[0], lon_bounds[1]):
                raise ValueError(
                    f"Domain lat={lat_bounds}, lon={lon_bounds} lies outside ICON-EU's European footprint "
                    "(29.5..70.5N, -23.5..62.5E). Use --source gfs or --source era5."
                )
            if start_dt < ICON_EU_START:
                raise ValueError(
                    f"Source Cooperative ICON-EU archive begins {ICON_EU_START:%Y-%m-%d}. "
                    "For pre-2026 events, use --source gfs, cerra, or era5."
                )
            if start_dt.hour not in (0, 6, 12, 18) and start_dt <= ICON_EU_REG_END:
                raise ValueError(
                    f"Source Cooperative ICON-EU regular-lat-lon archives 00/06/12/18Z cycles (requested {start_dt:%Y-%m-%d %H}Z)."
                )
        else:
            raise ValueError(f"Unknown historic source '{requested}'. Choose auto, icon_eu, cerra, cerra_ic, era5, fnl, gfs, gfs_anl, or 20crv3.")
        return req

    # Auto-selection priority:
    # 1. Pre-1940 -> NOAA 20CRv3 (1806/1836 .. 1939)
    if start_dt < ERA5_START:
        if start_dt < TWENTYCR_EXP_START:
            raise ValueError(f"Date {start_dt:%Y-%m-%d} predates NOAA 20CRv3 (1806/1836).")
        return "20crv3"
    # 2. 1984-09-01 .. present inside Europe -> CERRA 5.5 km
    if (
        start_dt >= CERRA_START
        and (CERRA_END is None or end_dt <= CERRA_END)
        and is_inside_cerra_footprint(lat_bounds[0], lat_bounds[1], lon_bounds[0], lon_bounds[1])
    ):
        return "cerra"
    # 3. Everywhere else from 1940 onward -> Global ERA5 0.25 deg
    return "era5"


def ensure_historic_static(spec: HistoricDomainSpec, workers: int = 24, rebuild: bool = False) -> Path:
    """
    Ensures Copernicus GLO-90 (90m) + CORINE 100m (Europe) / ESA WorldCover 10m (Global) +
    ISRIC SoilGrids 250m static geodata exists for this custom historic domain.
    """
    static_path = spec.static_path
    if static_path.exists() and not rebuild:
        need_z_upgrade = False
        payload = None
        with np.load(static_path) as z:
            exp_n2d = (spec.ny + 6) * (spec.nx + 6)
            exp_n3d = spec.nz * exp_n2d
            if "lu_index" in z.files and "soil_thsat" in z.files and "z_3d_w" in z.files:
                if z["z_3d_w"].size == exp_n3d and z["zs"].size == exp_n2d:
                    return static_path
                elif z["zs"].size == exp_n2d and z["z_3d_w"].size != exp_n3d:
                    payload = {k: np.array(z[k]) for k in z.files}
                    need_z_upgrade = True
        if need_z_upgrade and payload is not None:
            print(f"\n[Historic Static] Updating z_3d_w in {static_path.name} -> NZ={spec.nz}...", flush=True)
            from src.vertical_coords import VerticalCoordinate
            vcoord = VerticalCoordinate(p_top=5000.0, p_sfc_ref=100000.0, nz=spec.nz)
            z_ref = vcoord.z_ref_interfaces.astype(np.float32)
            z_flat = min(15500.0, 0.80 * float(z_ref[-1]))
            cs = np.where(z_ref < z_flat, np.power(np.maximum((z_flat - z_ref) / z_flat, 0.0), 1.5), 0.0).astype(np.float32)
            zs_1d = payload["zs"].reshape(-1).astype(np.float32)
            payload["z_3d_w"] = (z_ref[:, None] + cs[:, None] * zs_1d[None, :]).reshape(-1).astype(np.float32)
            tmp_p = static_path.with_suffix(".tmp.npz")
            np.savez(tmp_p, **payload)
            tmp_p.replace(static_path)
            return static_path

    env = build_historic_env(spec)
    print(
        f"\n[Historic Static] Building global Copernicus GLO-90 + CORINE/WorldCover + SoilGrids -> {static_path.name}\n"
        f"  Grid: {spec.nx}x{spec.ny}x{spec.nz} @ {spec.dx:.0f}m, center=({spec.center_lat:.3f}, {spec.center_lon:.3f})",
        flush=True,
    )
    sigma_pre = 0.45 if spec.dx < 1000.0 else (0.65 if spec.dx <= 4000.0 else 0.75)
    smooth_passes = 1 if spec.dx < 1000.0 else 2

    cmd_dem = [
        sys.executable, "-u",
        str(REGIONAL_ROOT / "src" / "build_static_copernicus.py"),
        "--workers", str(int(workers)),
        "--sigma-pre", f"{sigma_pre:.2f}",
        "--smooth-passes", str(int(smooth_passes)),
    ]
    r1 = subprocess.run(cmd_dem, cwd=str(REGIONAL_ROOT), env=env)
    if r1.returncode != 0:
        raise RuntimeError(f"build_static_copernicus.py failed with exit code {r1.returncode}")

    cmd_lu = [
        sys.executable, "-u",
        str(REGIONAL_ROOT / "src" / "build_static_land_soil.py"),
        "--workers", str(int(workers)),
    ]
    r2 = subprocess.run(cmd_lu, cwd=str(REGIONAL_ROOT), env=env)
    if r2.returncode != 0:
        raise RuntimeError(f"build_static_land_soil.py failed with exit code {r2.returncode}")

    if not static_path.exists():
        raise FileNotFoundError(f"Expected static file not created: {static_path}")
    return static_path
