#!/usr/bin/env python3
"""
setup_cznm.py - Friendly Interactive Setup, Path Configurator & Static Asset Downloader for CZ-NM.

1. Checks Python, CUDA, CuPy, GPU VRAM, and required dependencies.
2. Lets you choose where to store:
     - Outputs (.nc forecasts)
     - LBC & raw forcing downloads (GFS / ERA5 / ICON / nest keyframes)
     - Static geodata cache (Copernicus DEM, CORINE/WorldCover, SoilGrids, NCAR WPS MODIS)
   Saves choices to `cznm_paths.json` (used automatically by Global, Regional, LES, Historic & Studio).
3. Optionally pre-downloads & builds Global static/ocean/aerosol/MODIS assets and Regional MODIS
   climatology archives so first simulations run without delays or fallbacks.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PATHS_JSON = REPO_ROOT / "cznm_paths.json"
WPS_BASE = "https://www2.mmm.ucar.edu/wrf/src/wps_files"
WPS_ARCHIVES = [
    ("albedo_modis.tar.bz2", "12-month MODIS snow-free albedo (0.05 deg)"),
    ("greenfrac_fpar_modis_5m.tar.bz2", "12-month MODIS green vegetation fraction (5 min)"),
    ("lai_modis_10m.tar.bz2", "12-month MODIS Leaf Area Index (10 min)"),
    ("maxsnowalb_modis.tar.bz2", "MODIS maximum snow albedo SNOALB (0.05 deg)"),
    ("soiltemp_1deg.tar.bz2", "Annual mean deep-soil temperature SOILTEMP (1 deg)"),
]

REQUIRED_PKGS = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("netCDF4", "netCDF4"),
    ("cupy", "cupy-cuda12x"),
    ("rasterio", "rasterio"),
    ("pyproj", "pyproj"),
    ("requests", "requests"),
    ("xarray", "xarray"),
    ("cfgrib", "cfgrib"),
]


def _free_gb(path: Path) -> str:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        u = shutil.disk_usage(p)
        return f"{u.free / (1024**3):.1f} GB free"
    except Exception:
        return "unknown free space"


def _detect_cuda_major(cuda_path: str) -> int | None:
    """Best-effort detection of installed CUDA toolkit major version (e.g. 12 or 13)."""
    if cuda_path:
        m = re.search(r"v(\d+)\.\d+", cuda_path, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.DEVNULL, timeout=3)
            m = re.search(r"release\s+(\d+)\.\d+", out, flags=re.IGNORECASE)
            if m:
                return int(m.group(1))
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL, timeout=3)
            m = re.search(r"CUDA Version:\s*(\d+)\.\d+", out, flags=re.IGNORECASE)
            if m:
                return int(m.group(1))
        except Exception:
            pass
    return None


def check_environment() -> bool:
    print("=" * 76)
    print("  CZ-NM ENVIRONMENT & GPU CHECK (NVIDIA CUDA / AMD ROCm)")
    print("=" * 76)
    print(f"  Python : {sys.version.split()[0]} ({sys.executable})")

    sys.path.insert(0, str(REPO_ROOT / "Regional"))
    from src.platform_paths import configure_cuda_env
    from src.gpu_backend import configure_rocm_env, detect_gpu_info

    cuda_major: int | None = None
    gpu = detect_gpu_info()
    if gpu["vendor"] == "amd":
        rocm_path, rocm_inc = configure_rocm_env()
        print(f"  ROCm   : {rocm_path or 'NOT DETECTED (install ROCm on Linux)'} | include: {rocm_inc or 'missing'}")
    else:
        cuda_path, cuda_inc = configure_cuda_env()
        cuda_major = _detect_cuda_major(cuda_path or "")
        ver_s = f" (CUDA {cuda_major}.x)" if cuda_major else ""
        print(f"  CUDA   : {cuda_path or 'NOT DETECTED (set CUDA_PATH)'}{ver_s} | include: {cuda_inc or 'missing'}")

    if gpu["detected"]:
        arch_s = f" ({gpu['arch']})" if gpu.get("arch") else ""
        print(f"  GPU    : {gpu['name']}{arch_s} [{gpu['backend']}] | {gpu['free_gib']}/{gpu['total_gib']} GiB free")
        if gpu.get("needs_hsa_override"):
            ov = gpu.get("hsa_override_recommended", "10.3.0")
            cur_ov = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "")
            status = "SET" if cur_ov else "NOT SET"
            print(f"  ROCm   : RDNA2 consumer GPU detected -> export HSA_OVERRIDE_GFX_VERSION={ov} ({status})")
    else:
        print("  GPU    : No NVIDIA (nvidia-smi) or AMD (rocm-smi/rocminfo) GPU detected")

    cupy_pkg = "cupy-cuda13x" if cuda_major == 13 else "cupy-cuda12x"
    missing = []
    for mod, pip_name in REQUIRED_PKGS:
        pkg_hint = cupy_pkg if mod == "cupy" else pip_name
        try:
            importlib.import_module(mod)
            print(f"  [OK]      {mod}")
        except Exception:
            if mod == "cupy" and gpu["vendor"] == "amd":
                hint = "cupy-rocm-6-x (or run ./setup_linux.sh --backend rocm)"
                print(f"  [MISSING] {mod}  (install: {hint})")
                missing.append("cupy-rocm-6-x")
            else:
                print(f"  [MISSING] {mod}  (install: {sys.executable} -m pip install {pkg_hint})")
                missing.append(pkg_hint)

    if missing:
        print(f"\n  Missing packages detected for this Python interpreter. Install with:\n    \"{sys.executable}\" -m pip install {' '.join(missing)}")
        if cuda_major == 13:
            print("  Note: CUDA 13.x detected — use cupy-cuda13x (or install CUDA 12.x alongside cupy-cuda12x).")
    return len(missing) == 0


def load_existing_paths() -> dict:
    if PATHS_JSON.is_file():
        try:
            return json.loads(PATHS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    base = Path.home() / "cznm-data"
    return {
        "data_root": str(base),
        "output_root": str(base / "outputs"),
        "lbc_root": str(base / "lbc"),
        "static_cache_root": str(base / "static_cache"),
    }


def save_paths(cfg: dict) -> None:
    for key in ("output_root", "lbc_root", "static_cache_root"):
        p = Path(cfg[key]).expanduser()
        p.mkdir(parents=True, exist_ok=True)
    PATHS_JSON.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"\n  Saved storage configuration -> {PATHS_JSON}")
    for key in ("output_root", "lbc_root", "static_cache_root"):
        p = Path(cfg[key]).expanduser()
        print(f"    {key:18s}: {p}  ({_free_gb(p)})")


def download_regional_modis(static_cache_root: Path) -> None:
    dst_dir = static_cache_root / "wps_modis"
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[1] Downloading NCAR WPS MODIS climatology archives -> {dst_dir}")
    for fname, desc in WPS_ARCHIVES:
        dst = dst_dir / fname
        if dst.exists() and dst.stat().st_size > 10_000:
            print(f"  [cached]   {fname:34s} ({dst.stat().st_size / 1e6:5.1f} MB) - {desc}")
            continue
        url = f"{WPS_BASE}/{fname}"
        print(f"  [download] {fname:34s} - {desc} ...", flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"             -> saved ({dst.stat().st_size / 1e6:5.1f} MB)")


def build_global_stack(ncube: int, static_cache_root: Path) -> None:
    global_dir = REPO_ROOT / "Global"
    out_dir = global_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse any WPS MODIS archives already downloaded into static_cache_root/wps_modis
    wps_dir = static_cache_root / "wps_modis"
    for fname, _ in WPS_ARCHIVES:
        src = wps_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    print(f"\n[Global C{ncube}] Building full static stack (zero fallbacks)...")
    steps = [
        ("Cubed-sphere grid", [sys.executable, "tools/build_grid.py", "--ncube", str(ncube)]),
        ("ETOPO1 terrain & landmask", [sys.executable, "tools/build_surface.py", "--ncube", str(ncube), "--no_plot"]),
        ("3D Ocean bathymetry + NOAA WOA23", [sys.executable, "tools/build_ocean_grid.py", "--ncube", str(ncube), "--no_plot"]),
        ("12-month MODIS vegetation (F_veg & LAI)", [sys.executable, "tools/build_vegetation_clim.py", "--ncube", str(ncube), "--no_plot"]),
        ("12-month MODIS Albedo + SNOALB + SOILTEMP", [sys.executable, "tools/build_surface_clim.py", "--ncubes", str(ncube)]),
        ("3D + 12-month aerosol climatology", [sys.executable, "tools/build_aerosol_clim.py", "--ncube", str(ncube), "--generate_monthly", "--no_plot"]),
    ]
    for label, cmd in steps:
        print(f"\n  -> {label}: {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, cwd=str(global_dir))
        if r.returncode != 0:
            raise RuntimeError(f"Failed step '{label}' (exit {r.returncode})")
    print(f"\n  [OK] Global C{ncube} full static stack ready!")


def main() -> int:
    p = argparse.ArgumentParser(description="CZ-NM Interactive Setup, Storage Configurator & Asset Downloader")
    p.add_argument("--non-interactive", action="store_true", help="Run without interactive prompts")
    p.add_argument("--output-root", type=str, default=None, help="Directory for output NetCDF forecasts")
    p.add_argument("--lbc-root", type=str, default=None, help="Directory for LBC keyframes & raw forcing cache")
    p.add_argument("--static-cache", type=str, default=None, help="Directory for DEM/LandUse/SoilGrids/MODIS cache")
    p.add_argument("--download-regional-modis", action="store_true", help="Pre-download NCAR WPS MODIS climatologies (~135 MB)")
    p.add_argument("--build-global", type=int, nargs="*", default=None, help="Pre-build Global static stacks (e.g. --build-global 160 256)")
    args = p.parse_args()

    check_environment()
    cfg = load_existing_paths()

    if args.non_interactive:
        if args.output_root:
            cfg["output_root"] = str(Path(args.output_root).expanduser())
        if args.lbc_root:
            cfg["lbc_root"] = str(Path(args.lbc_root).expanduser())
        if args.static_cache:
            cfg["static_cache_root"] = str(Path(args.static_cache).expanduser())
        save_paths(cfg)
        if args.download_regional_modis:
            download_regional_modis(Path(cfg["static_cache_root"]).expanduser())
        for nc in (args.build_global or []):
            build_global_stack(int(nc), Path(cfg["static_cache_root"]).expanduser())
        return 0

    print("\n" + "=" * 76)
    print("  STEP 1: CONFIGURE STORAGE DIRECTORIES (press Enter to keep default)")
    print("=" * 76)
    for key, desc in (
        ("output_root", "NetCDF Forecast Outputs (needs 50-500 GB for Regional/LES)"),
        ("lbc_root", "LBC Keyframes & Raw Forcing Cache (GFS/ERA5/ICON, ~20-100 GB)"),
        ("static_cache_root", "Static Geodata Cache (Copernicus DEM, WorldCover, SoilGrids, MODIS)"),
    ):
        cur = cfg.get(key, "")
        val = input(f"  {desc}\n    [{cur}]: ").strip()
        if val:
            cfg[key] = str(Path(val).expanduser())
    save_paths(cfg)

    print("\n" + "=" * 76)
    print("  STEP 2: OPTIONAL STATIC ASSET PRE-DOWNLOAD")
    print("=" * 76)
    print("  Note: All assets also auto-download automatically on first simulation run.")
    print("  [1] Download shared NCAR WPS MODIS archives (~135 MB: 12m Albedo/Veg/LAI, SNOALB, SOILTEMP)")
    print("  [2] Build Global C160 (~62 km) complete static stack (Grid + ETOPO1 + 3D Ocean/WOA23 + MODIS + Aerosols)")
    print("  [3] Build Global C256 (~39 km) complete static stack")
    print("  [4] Build Global C320 (~31 km) complete static stack")
    print("  [0] Skip downloads for now")
    choice = input("\n  Enter comma-separated choices (e.g. 1,2 or 0) [1]: ").strip() or "1"
    picks = {x.strip() for x in choice.split(",") if x.strip()}
    sc_root = Path(cfg["static_cache_root"]).expanduser()
    if "1" in picks:
        download_regional_modis(sc_root)
    for opt, nc in (("2", 160), ("3", 256), ("4", 320)):
        if opt in picks:
            build_global_stack(nc, sc_root)

    print("\n" + "=" * 76)
    print("  SETUP COMPLETE! Launch CZ-NM Studio with:")
    print("    python cznm_studio.py")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
