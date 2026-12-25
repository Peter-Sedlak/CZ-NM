"""
CZ-NM Regional - Domain and Grid Configuration
Supports runtime domain profiles via CZNM_PROFILE env var:
  - ce2km  (default): Central Europe 2.0 km (800 x 700 x 60, untouched operational default)
  - eu12km          : Pan-European 12.0 km offline Global nest (500 x 400 x 90, 50 hPa top)
"""

import os as _os
from pathlib import Path as _Path
from src.platform_paths import (
    configure_cuda_env as _configure_cuda_env,
    default_ce2km_out_dir as _default_ce2km_out_dir,
    default_eu12km_out_dir as _default_eu12km_out_dir,
    default_ce3km_out_dir as _default_ce3km_out_dir,
    default_lbc_root as _default_lbc_root,
)

_CUDA_PATH, CUDA_INCLUDE_DIR = _configure_cuda_env()
_LBC_ROOT = _default_lbc_root()

PROFILES = {
    "regional_3km": {
        "name": "CZ-NM Regional 3 km Template (500x450x70)",
        "nx": 500,
        "ny": 450,
        "nz": 70,
        "dx": 3000.0,
        "dy": 3000.0,
        "halo": 3,
        "ref_lat": 48.000,
        "ref_lon": 10.000,
        "truelat1": 48.000,
        "truelat2": 48.000,
        "stand_lon": 10.000,
        "p_top": 5000.0,
        "top_sponge_levels": 14,
        "static_filename": "static_regional_3km.npz",
        "output_dir": _default_ce2km_out_dir(),
        "lbc_dir": str(_LBC_ROOT / "regional_3km"),
        "use_deep_cumulus": False,
        "dt_default": 15.0,
        "dt_min": 6.0,
        "dt_max": 30.0,
        "dtau_default": 3.0,
        "max_hours": 72,
        "out_interval_min": 30,
    },
    "regional_9km": {
        "name": "CZ-NM Mesoscale 9 km Template (480x400x70)",
        "nx": 480,
        "ny": 400,
        "nz": 70,
        "dx": 9000.0,
        "dy": 9000.0,
        "halo": 3,
        "ref_lat": 48.000,
        "ref_lon": 10.000,
        "truelat1": 40.000,
        "truelat2": 56.000,
        "stand_lon": 10.000,
        "p_top": 5000.0,
        "top_sponge_levels": 14,
        "static_filename": "static_regional_9km.npz",
        "output_dir": _default_eu12km_out_dir(),
        "lbc_dir": str(_LBC_ROOT / "regional_9km"),
        "use_deep_cumulus": True,
        "dt_default": 45.0,
        "dt_min": 15.0,
        "dt_max": 75.0,
        "dtau_default": 8.0,
        "max_hours": 168,
        "out_interval_min": 60,
    },
    "les400m": {
        "name": "CZ-NM Sub-km LES 400 m Template (500x450x70)",
        "nx": 500,
        "ny": 450,
        "nz": 70,
        "dx": 400.0,
        "dy": 400.0,
        "halo": 3,
        "ref_lat": 48.000,
        "ref_lon": 10.000,
        "truelat1": 48.000,
        "truelat2": 48.000,
        "stand_lon": 10.000,
        "p_top": 5000.0,
        "top_sponge_levels": 14,
        "static_filename": "static_les400m.npz",
        "output_dir": str(_Path(_default_ce2km_out_dir()).parent / "LES"),
        "lbc_dir": str(_LBC_ROOT / "les" / "les400m"),
        "use_deep_cumulus": False,
        "dt_default": 3.5,
        "dt_min": 1.0,
        "dt_max": 6.0,
        "dtau_default": 0.45,
        "max_hours": 24,
        "out_interval_min": 5,
    },
    "historic": {
        "name": "CZ-NM Relocatable Regional / Historic Template (500x450x70)",
        "nx": 500,
        "ny": 450,
        "nz": 70,
        "dx": 3000.0,
        "dy": 3000.0,
        "halo": 3,
        "ref_lat": 48.000,
        "ref_lon": 10.000,
        "truelat1": 48.000,
        "truelat2": 48.000,
        "stand_lon": 10.000,
        "p_top": 5000.0,
        "top_sponge_levels": 14,
        "static_filename": "static_historic.npz",
        "output_dir": str(_Path(_default_ce2km_out_dir()).parent / "Historic"),
        "lbc_dir": str(_LBC_ROOT / "historic"),
        "use_deep_cumulus": False,
        "dt_default": 15.0,
        "dt_min": 6.0,
        "dt_max": 30.0,
        "dtau_default": 3.0,
        "max_hours": 168,
        "out_interval_min": 30,
    },
}

PROFILE = _os.environ.get("CZNM_PROFILE", "regional_3km").strip().lower()
if PROFILE not in PROFILES:
    raise ValueError(f"Unknown CZNM_PROFILE '{PROFILE}'. Expected one of {list(PROFILES.keys())}")
_CFG = dict(PROFILES[PROFILE])

# Optional dynamic custom-domain overrides (for relocatable LES or historic CERRA/ERA5 sims)
# Leaves standard eu12km / ce3km / ce2km profiles 100% untouched unless CZNM_CUSTOM_DOMAIN=1!
if _os.environ.get("CZNM_CUSTOM_DOMAIN", "").strip() == "1":
    if _os.environ.get("CZNM_NX"):
        _CFG["nx"] = int(_os.environ["CZNM_NX"])
    if _os.environ.get("CZNM_NY"):
        _CFG["ny"] = int(_os.environ["CZNM_NY"])
    if _os.environ.get("CZNM_NZ"):
        _CFG["nz"] = int(_os.environ["CZNM_NZ"])
    if _os.environ.get("CZNM_DX"):
        _dx_c = float(_os.environ["CZNM_DX"])
        _CFG["dx"] = _dx_c
        _CFG["dy"] = _dx_c
        _CFG["use_deep_cumulus"] = (_dx_c >= 6000.0)
        # Scale CFL timestep defaults cleanly to custom grid spacing (acoustic guard for dx < 150 m!)
        _CFG["dt_default"] = round(max(0.08, 3.5 * (_dx_c / 400.0) if _dx_c < 1000.0 else _dx_c / 160.0), 3)
        _CFG["dt_min"] = round(max(0.03, _dx_c / 500.0), 3)
        _CFG["dt_max"] = round(max(0.25, 6.0 * (_dx_c / 400.0) if _dx_c < 1000.0 else _dx_c / 100.0), 3)
        _CFG["dtau_default"] = round(max(0.015, min(_dx_c / 1000.0, 0.45 * _dx_c / 350.0)), 3)
        if _dx_c < 1000.0:
            _CFG["out_interval_min"] = 5
    if _os.environ.get("CZNM_CENTER_LAT"):
        _clat = float(_os.environ["CZNM_CENTER_LAT"])
        _CFG["ref_lat"] = _clat
        _CFG["truelat1"] = _clat
        _CFG["truelat2"] = _clat
    if _os.environ.get("CZNM_CENTER_LON"):
        _clon = float(_os.environ["CZNM_CENTER_LON"])
        _CFG["ref_lon"] = _clon
        _CFG["stand_lon"] = _clon
    _tag = _os.environ.get("CZNM_DOMAIN_TAG", "").strip()
    if not _tag:
        _ns = f"{abs(_CFG['ref_lat']):.2f}{'N' if _CFG['ref_lat'] >= 0 else 'S'}"
        _ew = f"{abs(_CFG['ref_lon']):.2f}{'E' if _CFG['ref_lon'] >= 0 else 'W'}"
        _tag = f"custom_{_ns}_{_ew}_{int(_CFG['nx'])}x{int(_CFG['ny'])}_{int(round(_CFG['dx']))}m"
    _CFG["static_filename"] = f"static_{_tag}.npz"
    _CFG["name"] = f"CZ-NM Custom ({_tag}, {_CFG['dx']/1000.0:.2f} km {_CFG['nx']}x{_CFG['ny']}x{_CFG['nz']})"
    if _os.environ.get("CZNM_CUSTOM_LBC_DIR"):
        _CFG["lbc_dir"] = _os.environ["CZNM_CUSTOM_LBC_DIR"]
    if _os.environ.get("CZNM_CUSTOM_OUT_DIR"):
        _CFG["output_dir"] = _os.environ["CZNM_CUSTOM_OUT_DIR"]

PROFILE_NAME = _CFG["name"]

# Horizontal grid dimensions (mass grid)
NX = int(_CFG["nx"])
NY = int(_CFG["ny"])
DX = float(_CFG["dx"])
DY = float(_CFG["dy"])

# Boundary halo cells for high-order finite differences (e.g. 5th-order advection, 4th-order diffusion)
HALO = int(_CFG["halo"])
NX_STRIDE = NX + 2 * HALO
NY_STRIDE = NY + 2 * HALO
TOTAL_2D = NX_STRIDE * NY_STRIDE

# Vertical grid levels (interfaces)
NZ = int(_CFG["nz"])
TOTAL_3D = NZ * TOTAL_2D
TOP_SPONGE_LEVELS = int(_CFG["top_sponge_levels"])

# Multi-layer Land Surface Model (LSM) Soil Vertical Coordinates (6 layers)
NSOIL = 6
SOIL_DZ = [0.02, 0.06, 0.14, 0.30, 0.58, 1.00]
SOIL_Z_INTERFACES = [0.0, 0.02, 0.08, 0.22, 0.52, 1.10, 2.10]
SOIL_Z_MID = [0.01, 0.05, 0.15, 0.37, 0.81, 1.60]
TOTAL_SOIL_3D = NSOIL * TOTAL_2D

# Map projection: Lambert Conformal Conic (matching WRF configuration)
MAP_PROJ = "lambert"
REF_LAT = float(_CFG["ref_lat"])
REF_LON = float(_CFG["ref_lon"])
TRUELAT1 = float(_CFG["truelat1"])
TRUELAT2 = float(_CFG["truelat2"])
STAND_LON = float(_CFG["stand_lon"])

# Physical and planetary constants
R_EARTH = 6370000.0
OMEGA = 7.292115e-5
GRAV = 9.80616
RD = 287.04
RV = 461.50
CP = 1004.64
CV = CP - RD
KAPPA = RD / CP
P_TOP = float(_CFG["p_top"])
P_REF = 100000.0

# Physics & timestepping profile defaults (single source of truth across kernels, runners & Studio):
#   >= 6000 m         : Deep CU ON, Shallow CU ON, 1D PBL
#   3000 < dx < 6000  : Deep CU OFF, Shallow CU tapered ((dx-3000)/5000), 1D PBL
#   1000 <= dx <= 3000: Convection-permitting mesoscale (Shallow CU OFF, 3D Topo-Rad ON)
#   200 < dx < 1000   : LES grey zone (3D Deardorff + Honnert P_NL, smooth hail/nu4/tau ramp, fast hdiff)
#   <= 200 m          : True resolved LES (full 3D Deardorff + d_w/hydro hdiff + CPM)
IS_LES = (DX < 1000.0)
IS_TRUE_LES = (DX <= 200.0)
LES_BLEND = min(max((1000.0 - DX) / 800.0, 0.0), 1.0)
USE_DEEP_CUMULUS = bool(_CFG["use_deep_cumulus"])
USE_SHALLOW_CUMULUS = (DX > 3000.0)
USE_TOPO_RAD = (DX <= 3000.0)
USE_CPM = IS_TRUE_LES
DT_DEFAULT = float(_CFG["dt_default"])
DT_MIN_DEFAULT = float(_CFG["dt_min"])
DT_MAX_DEFAULT = float(_CFG["dt_max"])
DTAU_DEFAULT = float(_CFG["dtau_default"])
MAX_HOURS_DEFAULT = int(_CFG["max_hours"])
OUT_INTERVAL_MIN_DEFAULT = int(_CFG["out_interval_min"])
STATIC_FILENAME = str(_CFG["static_filename"])

# Mixed-precision storage level (0=pure FP32 [default], 1=aux/tendencies BF16 only; 12M hydrometeors locked FP32)
BF16_LEVEL = min(max(int(_os.environ.get("CZNM_BF16_LEVEL", "0").strip() or "0"), 0), 1)

# NVRTC compile-time defines so every CUDA module matches active profile
NVRTC_DEFINES = (
    f"-DNX={NX}",
    f"-DNY={NY}",
    f"-DNZ={NZ}",
    f"-DHALO={HALO}",
    f"-DTOP_SPONGE_LEVELS={TOP_SPONGE_LEVELS}",
    f"-DCZNM_BF16_LEVEL={BF16_LEVEL}",
    f"-DCZNM_DX_M={DX:.1f}f",
    f"-DCZNM_IS_LES={1 if IS_LES else 0}",
    f"-DCZNM_IS_TRUE_LES={1 if IS_TRUE_LES else 0}",
    *([f"-I{CUDA_INCLUDE_DIR}"] if CUDA_INCLUDE_DIR else []),
)

# VRAM memory budget profiling
BYTES_PER_FLOAT32 = 4
SIZE_2D_MB = (TOTAL_2D * BYTES_PER_FLOAT32) / (1024.0 * 1024.0)
SIZE_3D_MB = (TOTAL_3D * BYTES_PER_FLOAT32) / (1024.0 * 1024.0)

# Fast SSD storage locations (overridable via environment variables)
OUTPUT_DIR_DEFAULT = _Path(_os.environ.get("CZNM_OUTPUT_DIR", _CFG["output_dir"]))
LBC_DIR_DEFAULT = _Path(_os.environ.get("CZNM_LBC_DIR", _CFG["lbc_dir"]))
ICON_RAW_DIR_DEFAULT = _Path(_os.environ.get("CZNM_ICON_LBC_DIR", str(_LBC_ROOT / "icon_raw")))
