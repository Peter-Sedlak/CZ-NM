#!/usr/bin/env python3
"""
Regional/Historic/run_historic.py - CZ-NM Relocatable Global Historic Reanalysis Runner

Runs any historic weather event on ANY custom Lambert domain anywhere on Earth, driven by:
  - CERRA   : Europe 5.5 km, 3-hourly, 1984-09-01 .. present (Copernicus CDS API)
  - ERA5    : Global 0.25 deg, 1h/3h,  1940-01-01 .. present (Google Cloud ARCO-ERA5 HTTPS or CDS)
  - FNL     : Global NCEP GDAS/FNL, 0.25 deg (2015-present, d083003) & 1.0 deg (1999-2015, d083002), zero-login UCAR GDEX
  - 20CRv3  : Global 1.0 deg, 3-hourly, 1836-01-01 .. 2015-12-31 [1806+ exp.] (NOAA PSL THREDDS NCSS)

Supports:
  - Fresh custom domain every run (--center_lat, --center_lon, --nx, --ny, --dx, --tag)
    with automatic Copernicus GLO-90 + CORINE/WorldCover + SoilGrids static geodata generation
  - Built-in famous event presets (--preset moravia_ef4 | medicane_ianos | elbe_2002 | kyrill_2007 |
    storm_daniel | northsea_1953 | moore_1999 | winter_1929 | blizzard_1888 | baltic_1872)
  - Automatic scale-aware physics (Deep CU ON for dx>=6 km, explicit convection for dx<=4 km,
    3D Deardorff/Honnert LES mode for dx<1 km)
  - Optional automatic 400 m historic LES cascade (--nest_les) via Regional/LES/run_les.py
  - Optional zero-read-back GPU WRFWEB inline export (--wrfweb_inline)

Examples:
  # 1. List built-in historic event presets:
  python Regional/Historic/run_historic.py --list_presets

  # 2. 2020 Medicane Ianos from CERRA 5.5 km -> 3 km simulation:
  python Regional/Historic/run_historic.py --preset medicane_ianos --wrfweb_inline

  # 3. 2021 South Moravia EF4 Tornado (CERRA -> 2 km -> auto 400 m LES zoom!):
  python Regional/Historic/run_historic.py --preset moravia_ef4 --nest_les --les_start_hour 9 --les_hours 6

  # 4. 1953 North Sea Flood from global ARCO-ERA5 (zero login!):
  python Regional/Historic/run_historic.py --preset northsea_1953

  # 5. 1888 Great Blizzard (19th century!) from NOAA 20CRv3 (zero login!):
  python Regional/Historic/run_historic.py --preset blizzard_1888

  # 6. Completely custom historic storm anywhere on Earth:
  python Regional/Historic/run_historic.py --source auto --date 19991226 --init 00 --hours 36 `
    --center_lat 48.5 --center_lon 4.0 --nx 550 --ny 450 --dx 3000 --tag lothar_1999
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REGIONAL_ROOT = Path(__file__).resolve().parent.parent
if str(REGIONAL_ROOT) not in sys.path:
    sys.path.insert(0, str(REGIONAL_ROOT))

from Historic.historic_config import (
    PRESETS,
    HistoricDomainSpec,
    build_historic_env,
    ensure_historic_static,
    make_domain_tag,
    resolve_reanalysis_source,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CZ-NM Global Relocatable Historic Reanalysis Runner (CERRA / ERA5 / 20CRv3)")
    p.add_argument("--list_presets", action="store_true", help="Print built-in famous historic event presets and exit")
    p.add_argument("--preset", type=str, default=None, choices=sorted(PRESETS.keys()), help="Optional famous event preset (all fields remain overridable)")

    # Event timing & reanalysis source
    p.add_argument("--source", choices=["auto", "icon_eu", "cerra", "cerra_ic", "era5", "fnl", "gfs", "gfs_anl", "20crv3"], default=None, help="Boundary source: auto, icon_eu (6.5km Source Coop 2026-02..2026-12 + live DWD), cerra (5.5km), cerra_ic (CERRA IC + ARCO-ERA5 LBCs), era5, fnl (NCEP GDAS/FNL Final Analyses: 0.25 deg 2015-present / 1.0 deg 1999-2015 via UCAR GDEX), gfs (0.25 deg operational forecast f000..fN, 2015-today via AWS/UCAR GDEX d084001), gfs_anl (6h GFS f000 analyses), or 20crv3")
    p.add_argument("--era5_backend", choices=["arco", "cds"], default="arco", help="ERA5 backend: arco (zero-login GCS HTTPS, default) or cds")
    p.add_argument("--date", type=str, default=None, help="Start UTC date YYYYMMDD (required unless --preset)")
    p.add_argument("--init", type=str, default=None, help="Start UTC hour HH (e.g. 00, 03, 06, 12, 18)")
    p.add_argument("--hours", type=float, default=None, help="Simulation duration in hours (default: 36 or preset)")
    p.add_argument("--lbc_cadence_h", type=int, default=3, help="Reanalysis LBC interval in hours (default: 3; ERA5 also supports 1)")

    # Relocatable custom domain geometry
    p.add_argument("--center_lat", type=float, default=None, help="Domain center latitude [-80..80]")
    p.add_argument("--center_lon", type=float, default=None, help="Domain center longitude [-180..180]")
    p.add_argument("--nx", type=int, default=None, help="Grid points in X (default: 500 or preset)")
    p.add_argument("--ny", type=int, default=None, help="Grid points in Y (default: 450 or preset)")
    p.add_argument("--nz", type=int, default=None, help="Vertical levels (default: 70)")
    p.add_argument("--dx", type=float, default=None, help="Horizontal grid spacing in meters (default: 3000 or preset)")
    p.add_argument("--tag", type=str, default=None, help="Short event/domain tag for static cache, LBCs & output names")
    p.add_argument("--rebuild_static", action="store_true", help="Force rebuild of Copernicus GLO-90 + LandUse + SoilGrids static file")

    # Storage & performance
    p.add_argument("--nbdy", type=int, default=12, help="Davies lateral boundary sponge width in grid cells (default: 12)")
    p.add_argument("--raw_dir", type=str, default=None, help="Override raw reanalysis download cache directory")
    p.add_argument("--lbc_dir", type=str, default=None, help="Override processed lbc_t*.npz directory")
    p.add_argument("--out_dir", type=str, default=None, help="Override output NetCDF directory (default: <output_root>/Historic)")
    p.add_argument("--out_name", type=str, default=None, help="Override output NetCDF filename")
    p.add_argument("--skip_lbc_prep", action="store_true", help="Reuse existing lbc_t*.npz files in --lbc_dir")
    p.add_argument("--workers", type=int, default=12, help="Parallel download/static threads (default: 12)")

    # Numerics & output
    p.add_argument("--dt", type=float, default=None, help="Initial dynamical timestep [s] (default: auto from dx)")
    p.add_argument("--dt_min", type=float, default=None, help="Minimum adaptive timestep [s]")
    p.add_argument("--dt_max", type=float, default=None, help="Maximum adaptive timestep [s]")
    p.add_argument("--dtau", type=float, default=None, help="Acoustic substep [s]")
    p.add_argument("--target_cfl", type=float, default=0.78, help="Target 3D advective CFL (default: 0.78)")
    p.add_argument("--radt", type=float, default=None, help="RRTMG radiation interval [s] (default: auto from dx)")
    p.add_argument("--topo_rad", dest="topo_rad", action="store_true", default=None, help="Enable 3D topographic radiation (default: ON for dx <= 3000 m)")
    p.add_argument("--no_topo_rad", "--no-topo-rad", dest="topo_rad", action="store_false", help="Disable 3D topographic radiation")
    p.add_argument("--isftcflx", type=int, default=1, choices=[0, 1, 2], help="Ocean TC surface flux option: 0=Charnock, 1=Donelan+Garratt+DissipativeHeat (default), 2=Donelan+Garratt")
    p.add_argument("--ocean_physics", dest="ocean_physics", action="store_true", default=True, help="Enable 1D OML ocean model over water (default: ON)")
    p.add_argument("--no_ocean_physics", dest="ocean_physics", action="store_false", help="Disable 1D OML ocean model")
    p.add_argument("--oml_hml0", type=float, default=0.0, help="Fixed initial ocean MLD [m] (0 = auto seasonal/latitude)")
    p.add_argument("--oml_gamma", type=float, default=0.14, help="Ocean thermocline lapse rate [K/m] (default: 0.14)")
    p.add_argument("--out_interval_min", type=int, default=None, help="Output cadence in minutes (default: 60 if dx>=6km else 30)")
    p.add_argument("--no_compress", action="store_true", help="Disable NetCDF zlib compression")
    p.add_argument("--compact", action="store_true", help="Write compact NetCDF variable subset")
    p.add_argument("--no_nc", action="store_true", help="Skip NetCDF write (WRFWEB-only mode)")
    p.add_argument("--wrfweb_inline", dest="wrfweb_inline", action="store_true", default=False, help="Stream live WebGL WRFWEB maps + Skew-T soundings directly from VRAM on every save (default: ON)")
    p.add_argument("--no_wrfweb", "--no-wrfweb", dest="wrfweb_inline", action="store_false", help="Disable automatic live inline WRFWEB upload")
    p.add_argument("--wrfweb_dir", type=str, default=None, help="WRFWEB root directory")
    p.add_argument("--wrfweb_snd_stride", type=int, default=0, help="Sounding stride for --wrfweb_inline (0 = auto)")

    # Optional automatic 400 m historic LES cascade (via Regional/LES/run_les.py)
    p.add_argument("--nest_les", action="store_true", help="Automatically cascade into a 400 m LES zoom inside this historic run")
    p.add_argument("--les_lat", type=float, default=None, help="Child LES center lat (default: parent center_lat)")
    p.add_argument("--les_lon", type=float, default=None, help="Child LES center lon (default: parent center_lon)")
    p.add_argument("--les_nx", type=int, default=500, help="Child LES NX (default: 500)")
    p.add_argument("--les_ny", type=int, default=500, help="Child LES NY (default: 500)")
    p.add_argument("--les_dx", type=float, default=400.0, help="Child LES dx [m] (default: 400)")
    p.add_argument("--les_start_hour", type=int, default=0, help="Start offset hour inside parent historic NetCDF (default: 0)")
    p.add_argument("--les_hours", type=float, default=6.0, help="Child LES duration in hours (default: 6)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if args.list_presets:
        print(f"{'Preset':18s} | {'Source':6s} | {'Date / Init':13s} | {'Hrs':>3s} | {'Center (Lat, Lon)':17s} | {'Grid @ dx':18s} | Description")
        print("-" * 125)
        for k, pr in PRESETS.items():
            print(
                f"{k:18s} | {pr.source:6s} | {pr.date} {pr.init}Z | {pr.hours:3d} | "
                f"({pr.center_lat:+6.2f}, {pr.center_lon:+7.2f}) | "
                f"{pr.nx}x{pr.ny} @ {pr.dx/1000:.1f}km   | {pr.description}"
            )
        return 0

    pr = PRESETS[args.preset] if args.preset else None
    date_str = args.date or (pr.date if pr else None)
    init_str = args.init or (pr.init if pr else "00")
    if not date_str:
        raise SystemExit("Provide --date YYYYMMDD (or choose --preset <name>; see --list_presets).")
    hours_f = float(args.hours if args.hours is not None else (pr.hours if pr else 36.0))
    hours_int = max(1, int(math.ceil(hours_f)))

    clat = float(args.center_lat if args.center_lat is not None else (pr.center_lat if pr else 49.0))
    clon = float(args.center_lon if args.center_lon is not None else (pr.center_lon if pr else 14.0))
    nx = int(args.nx if args.nx is not None else (pr.nx if pr else 500))
    ny = int(args.ny if args.ny is not None else (pr.ny if pr else 450))
    nz = int(args.nz if args.nz is not None else (pr.nz if pr else 70))
    dx = float(args.dx if args.dx is not None else (pr.dx if pr else 3000.0))
    tag = make_domain_tag(clat, clon, nx, ny, dx, tag=(args.tag or (pr.name if pr else None)))
    req_source = args.source or (pr.source if pr else "auto")

    spec = HistoricDomainSpec(tag=tag, center_lat=clat, center_lon=clon, nx=nx, ny=ny, nz=nz, dx=dx)

    # 1. Inject custom domain env vars BEFORE importing Regional GPU modules
    env_map = build_historic_env(spec)
    for k, v in env_map.items():
        if k.startswith("CZNM_"):
            os.environ[k] = v

    # 2. Build / validate high-res global static geodata (Copernicus GLO-90 + CORINE/WorldCover + SoilGrids)
    static_path = ensure_historic_static(spec, workers=args.workers, rebuild=args.rebuild_static)

    # 3. Now import Regional GPU stack compiled for this exact custom domain
    from src.platform_paths import configure_cuda_env, default_lbc_root, default_wrfweb_script
    configure_cuda_env()
    import numpy as np
    import cupy as cp
    from src.domain_config import (
        PROFILE_NAME,
        NX, NY, NZ, HALO, TOTAL_2D,
        DX, TRUELAT1, TRUELAT2, STAND_LON,
        IS_LES, USE_DEEP_CUMULUS, USE_SHALLOW_CUMULUS, USE_TOPO_RAD,
        DT_DEFAULT, DT_MIN_DEFAULT, DT_MAX_DEFAULT, DTAU_DEFAULT,
        OUTPUT_DIR_DEFAULT,
    )
    from src.dycore import DycoreEngine
    from src.netcdf_writer import WRFNetCDFWriter
    from src.phys import (
        DeepCumulusEngine,
        HorizontalDiffusionEngine,
        LSMEngine,
        Microphysics2MEngine,
        OceanOMLEngine,
        PBLEngine,
        RRTMGEngine,
        ShallowCumulusEngine,
    )
    from Historic.lbc_bridge_historic import build_historic_lbcs

    with np.load(static_path) as st_f:
        lat_all = np.asarray(st_f["lat"], dtype=np.float32)
        lon_all = np.asarray(st_f["lon"], dtype=np.float32)
        lat_bounds = (float(lat_all.min()), float(lat_all.max()))
        lon_bounds = (float(lon_all.min()), float(lon_all.max()))

    start_dt = datetime.strptime(f"{date_str}{int(init_str):02d}", "%Y%m%d%H")
    end_dt = start_dt + timedelta(hours=hours_int)
    source = resolve_reanalysis_source(req_source, start_dt, end_dt, lat_bounds, lon_bounds)

    lbc_root = default_lbc_root()
    raw_dir = Path(args.raw_dir) if args.raw_dir else (lbc_root / "historic_raw" / source / f"{spec.tag}_{date_str}_{int(init_str):02d}Z")
    lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (lbc_root / "historic" / f"{spec.tag}_{source}_{date_str}_{int(init_str):02d}Z")
    out_dir = Path(args.out_dir) if args.out_dir else Path(OUTPUT_DIR_DEFAULT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (args.out_name or f"cznm_hist_{spec.tag}_{source}_{date_str}_{int(init_str):02d}Z.nc")

    # 4. Fetch historic reanalysis & generate GPU-interpolated Lambert LBC/IC keyframes
    if not args.skip_lbc_prep:
        if source == "icon_eu":
            # Reuse existing DWD/Source Coop regular-lat-lon ICON-EU downloader + GPU model-level LBC pipeline
            from src.get_icon_eu import fetch_icon_eu, resolve_icon_source
            from src.lbc_pipeline import LBCPipeline
            cad = max(1, int(args.lbc_cadence_h))
            if hours_int > 120:
                raise ValueError(f"ICON-EU forecasts cover up to 120h (requested {hours_int}h). Use --source gfs or --source era5 for longer runs.")
            fhours_icon = []
            h_cur = 0
            while h_cur <= hours_int:
                # ICON-EU is hourly for f000..f078 and 3-hourly for f081..f120
                if h_cur <= 78 or (h_cur % 3 == 0):
                    fhours_icon.append(h_cur)
                h_cur += cad if h_cur < 78 else max(3, ((cad + 2) // 3) * 3)
            if not fhours_icon or fhours_icon[-1] < hours_int:
                tail_h = min(120, hours_int if hours_int <= 78 else ((hours_int + 2) // 3) * 3)
                if tail_h not in fhours_icon:
                    fhours_icon.append(tail_h)
            init_hh = f"{int(init_str):02d}"
            icon_src = resolve_icon_source(date_str, init_hh, source="auto")
            if icon_src == "dwd" and start_dt.strftime("%Y%m%d") < datetime.utcnow().strftime("%Y%m%d"):
                raise RuntimeError(
                    f"ICON-EU regular-lat-lon cycle {date_str} {init_hh}Z was not found on Source Cooperative "
                    "(regular-lat-lon covers 2026-02-10..2026-12-03) or live DWD OpenData. Use --source gfs or --source era5."
                )
            print(f"[ICON-EU Historic] source={icon_src} | {date_str} {init_hh}Z | fhours={fhours_icon}", flush=True)
            fetch_icon_eu(
                date=date_str, init=init_hh, hours=fhours_icon, target_dir=raw_dir,
                workers=args.workers, source=icon_src,
            )
            pipe = LBCPipeline(data_root=raw_dir, output_dir=lbc_dir, nbdy=args.nbdy, icon_model="icon-eu")
            pipe.process_hours(fhours_icon, skip_existing=True, minimal_tail=True)
            del pipe
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            frames = None
        elif source == "cerra":
            from Historic.fetch_cerra import fetch_cerra_frames
            frames = fetch_cerra_frames(start_dt, hours_int, cache_dir=raw_dir, cadence_h=args.lbc_cadence_h)
        elif source == "cerra_ic":
            # Hybrid fast mode: 1 single 5.5 km CERRA timestamp at t=0 (~95 MB CDS request)
            # + instant zero-queue ARCO-ERA5 for t>0 lateral boundary keyframes!
            from Historic.fetch_cerra import fetch_cerra_frames
            from Historic.fetch_era5 import fetch_era5_frames
            print("[CERRA-IC Hybrid] Fetching 5.5 km CERRA for t=0 IC (1 single step) + ARCO-ERA5 for t>0 LBCs...", flush=True)
            cerra_ic = fetch_cerra_frames(start_dt, hours=0, cache_dir=raw_dir, cadence_h=3)
            era5_dir = lbc_root / "historic_raw" / "era5" / f"{spec.tag}_{date_str}_{int(init_str):02d}Z"
            era5_all = fetch_era5_frames(
                start_dt, hours_int, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
                cache_dir=era5_dir, cadence_h=args.lbc_cadence_h,
                backend=args.era5_backend, workers=min(args.workers, 8),
            )
            frames = [cerra_ic[0]] + [f for f in era5_all if f["valid_dt"] > start_dt]
        elif source == "era5":
            from Historic.fetch_era5 import fetch_era5_frames
            frames = fetch_era5_frames(
                start_dt, hours_int, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
                cache_dir=raw_dir, cadence_h=args.lbc_cadence_h,
                backend=args.era5_backend, workers=min(args.workers, 8),
            )
        elif source == "20crv3":
            from Historic.fetch_20crv3 import fetch_20crv3_frames
            frames = fetch_20crv3_frames(
                start_dt, hours_int, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
                cache_dir=raw_dir, cadence_h=args.lbc_cadence_h, workers=min(args.workers, 6),
            )
        elif source in ("gfs", "gfs_anl"):
            from Historic.fetch_gfs import fetch_gfs_frames
            frames = fetch_gfs_frames(
                start_dt, hours_int, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
                cache_dir=raw_dir, cadence_h=args.lbc_cadence_h,
                mode=("analysis" if source == "gfs_anl" else "forecast"),
            )
        elif source == "fnl":
            from Historic.fetch_gfs import fetch_fnl_frames
            frames = fetch_fnl_frames(
                start_dt, hours_int, lat_bounds=lat_bounds, lon_bounds=lon_bounds,
                cache_dir=raw_dir, cadence_h=args.lbc_cadence_h,
            )
        else:
            raise ValueError(f"Unsupported historic source: {source}")

        if frames is not None:
            build_historic_lbcs(frames, lbc_out_dir=lbc_dir, nbdy=args.nbdy)
            del frames
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    # 5. Configure scale-aware timestep, radiation & output cadence
    dt_init = float(args.dt if args.dt is not None else DT_DEFAULT)
    dt_min = float(args.dt_min if args.dt_min is not None else DT_MIN_DEFAULT)
    dt_max = float(args.dt_max if args.dt_max is not None else DT_MAX_DEFAULT)
    dtau = float(args.dtau if args.dtau is not None else DTAU_DEFAULT)
    radt = float(args.radt if args.radt is not None else (600.0 if DX >= 8000.0 else (150.0 if IS_LES else 300.0)))
    out_interval_min = int(args.out_interval_min if args.out_interval_min is not None else (60 if DX >= 6000.0 else (5 if IS_LES else 30)))

    print("=" * 88)
    print(f" CZ-NM HISTORIC REANALYSIS SIMULATION: {PROFILE_NAME}")
    print(f" Source : {source.upper()} ({start_dt:%Y-%m-%d %H:%M}Z + {hours_f:.1f}h, LBC every {args.lbc_cadence_h}h, nbdy={args.nbdy})")
    print(f" Domain : {NX}x{NY}x{NZ} @ {DX:.0f}m ({NX*DX/1000:.0f} x {NY*DX/1000:.0f} km), center=({clat:+.3f}, {clon:+.3f})")
    print(f" Bounds : lat=[{lat_bounds[0]:+.2f}..{lat_bounds[1]:+.2f}], lon=[{lon_bounds[0]:+.2f}..{lon_bounds[1]:+.2f}]")
    print(f" Physics: DeepCU={'ON' if USE_DEEP_CUMULUS else 'OFF'} | ShallowCU={'ON' if USE_SHALLOW_CUMULUS else 'OFF'} | LES={'ON' if IS_LES else 'OFF'}")
    print(f" Run    : dt={dt_init:.2f}s [{dt_min:.2f}..{dt_max:.2f}s], dtau={dtau:.2f}s, out={out_interval_min}m -> {out_path}")
    print("=" * 88, flush=True)

    with np.load(static_path) as st_f:
        st = {
            "d_lat": cp.asarray(st_f["lat"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_lon": cp.asarray(st_f["lon"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_zs": cp.asarray(st_f["zs"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_fr_land": cp.asarray(st_f["fr_land"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_z0": cp.asarray(st_f["z0"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_bathy_h": cp.asarray(st_f["bathy_h"].reshape(TOTAL_2D), dtype=cp.float32) if "bathy_h" in st_f else None,
            "lu_index": np.array(st_f["lu_index"]).reshape(TOTAL_2D).astype(np.float32) if "lu_index" in st_f else None,
            "soil_type": np.array(st_f["soil_type"]).reshape(TOTAL_2D).astype(np.int32) if "soil_type" in st_f else None,
        }

    dycore = DycoreEngine(dt=dt_init, dtau=dtau)
    ingestor = dycore.load_time_varying_boundaries(lbc_dir, prefetch=True)
    lbc0_path = ingestor.keyframes[0]["path"]
    ws = dycore.get_physics_workspace()

    lsm = LSMEngine(isftcflx=int(args.isftcflx))
    oml = OceanOMLEngine(hml0=float(args.oml_hml0), gamma=float(args.oml_gamma)) if args.ocean_physics else None
    pbl = PBLEngine(workspace=ws)
    mp = Microphysics2MEngine(workspace=ws)
    rrtmg = RRTMGEngine(radt=radt, enable_diurnal=True, aerosol_tau550=0.07)
    use_topo_rad = bool(USE_TOPO_RAD if args.topo_rad is None else args.topo_rad)
    if use_topo_rad:
        rrtmg.set_terrain(st["d_zs"], d_msft=dycore.d_msft)
    hdiff = HorizontalDiffusionEngine(cs_smag=0.20, workspace=ws)
    scu = ShallowCumulusEngine() if USE_SHALLOW_CUMULUS else None
    dcu = DeepCumulusEngine() if USE_DEEP_CUMULUS else None

    doy0 = float(start_dt.timetuple().tm_yday)
    utc0 = start_dt.hour * 3600.0 + start_dt.minute * 60.0
    lsm.initialize_from_lbc(lbc0_path, fr_land=st["d_fr_land"], zs=st["d_zs"], day_of_year=doy0)
    if oml is not None:
        oml.initialize(
            d_tsk_init=lsm.d_tsk,
            d_fr_land=st["d_fr_land"],
            d_lat_deg=st["d_lat"],
            day_of_year=doy0,
            d_lon_deg=st["d_lon"],
            d_bathy_h=st.get("d_bathy_h"),
        )
    mp.initialize_microphysics_state(
        qv=dycore.d_qv, theta=dycore.d_theta, p_base=dycore.d_pbase, p_prime=dycore.d_pprime,
        d_bdy_weights=dycore.d_davies_weights, d_fr_land=st["d_fr_land"], lbc0_path=lbc0_path,
    )
    with np.load(lbc0_path) as f0:
        d_psfc = cp.asarray(f0["ps"].reshape(TOTAL_2D), dtype=cp.float32)

    z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]
    rrtmg.update(
        day_of_year=doy0, utc_sec=utc0,
        d_lat=st["d_lat"], d_lon=st["d_lon"], d_fr_land=st["d_fr_land"],
        d_psfc=d_psfc, d_albedo=lsm.d_albedo, d_tsk=lsm.d_tsk,
        d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
        d_theta=dycore.d_theta, d_qv=dycore.d_qv,
        d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
        d_nc=mp.d_nc, d_ni=mp.d_ni, d_cldfra_cu=(scu.d_cldfra_cu if scu is not None else None),
        d_bdy_weights=dycore.d_davies_weights,
        d_swdown_out=lsm.d_swdown, d_lwdown_out=lsm.d_lwdown,
    )
    lsm.step(
        dt=dt_init,
        d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_th_base=dycore.d_thbase,
        d_qv=dycore.d_qv, d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_psfc=d_psfc,
        d_z3d_w=dycore.d_z3d_w, d_z0=z0_eff, d_fr_land=st["d_fr_land"],
        apply_tendencies=False, d_gsw=rrtmg.d_gsw,
    )
    pbl.initialize_tke_state(ustar=lsm.d_ustar, hfx=lsm.d_hfx, z3d_w=dycore.d_z3d_w, theta=dycore.d_theta)
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    # Open optional NetCDF stream & optional inline GPU WRFWEB exporter
    stream = None
    inline_wrfweb = None
    lat_int = cp.asnumpy(st["d_lat"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    lon_int = cp.asnumpy(st["d_lon"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    zs_int = cp.asnumpy(st["d_zs"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    t1_r, t2_r = np.radians(TRUELAT1), np.radians(TRUELAT2)
    n_cone = np.sin(t1_r) if abs(t1_r - t2_r) < 1e-7 else (
        np.log(np.cos(t1_r) / np.cos(t2_r)) / np.log(np.tan(0.25 * np.pi + 0.5 * t2_r) / np.tan(0.25 * np.pi + 0.5 * t1_r))
    )
    alpha = n_cone * np.radians(((lon_int.astype(np.float64) - float(STAND_LON) + 180.0) % 360.0) - 180.0)
    cosa_int = np.ascontiguousarray(np.cos(alpha), dtype=np.float32)
    sina_int = np.ascontiguousarray(-np.sin(alpha), dtype=np.float32)

    try:
        if not args.no_nc:
            static_nc = {
                "lat": st["d_lat"], "lon": st["d_lon"], "zs": st["d_zs"],
                "landmask": (st["d_fr_land"] >= 0.5).astype(cp.float32),
                "lu_index": st.get("lu_index"), "soil_type": st.get("soil_type"),
                "mapfac": dycore.d_msft, "z_3d_w": dycore.d_z3d_w, "p_base": dycore.d_pbase,
            }
            writer = WRFNetCDFWriter()
            stream = writer.open_stream(
                str(out_path),
                start_date=start_dt.strftime("%Y-%m-%d_%H:%M:%S"),
                static_data=static_nc,
                compress=(not args.no_compress),
                compact=args.compact,
            )
            stream.append_engines(start_dt.strftime("%Y-%m-%d_%H:%M:%S"), dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=scu)

        if args.wrfweb_inline:
            wrfweb_dir = Path(args.wrfweb_dir) if args.wrfweb_dir else Path(default_wrfweb_script()).resolve().parent
            if (wrfweb_dir / "wrfweb_inline.py").exists():
                if str(wrfweb_dir) not in sys.path:
                    sys.path.insert(0, str(wrfweb_dir))
                from wrfweb_inline import InlineWRFWEBExporter
                inline_wrfweb = InlineWRFWEBExporter(
                    profile="historic",
                    init_dt=start_dt,
                    xlat=lat_int, xlon=lon_int, hgt=zs_int,
                    cosa=cosa_int, sina=sina_int,
                    dx_m=float(DX), truelat1=float(TRUELAT1), truelat2=float(TRUELAT2), stand_lon=float(STAND_LON),
                    nz_mass=NZ - 1, halo=HALO,
                    snd_stride=int(args.wrfweb_snd_stride),
                    domain_key=f"hist_{spec.tag}",
                    model_label=f"CZ-NM Historic ({spec.tag}, {source.upper()})",
                    extra_meta={
                        "event_title": (pr.description if pr is not None else spec.tag),
                        "event_tag": spec.tag,
                        "event_group": f"{spec.tag}_{start_dt:%Y%m%d_%H}Z",
                        "reanalysis_source": source.upper(),
                        "dx_km": round(float(DX) / 1000.0, 2),
                        "grid_label": f"{NX}x{NY}x{NZ}",
                        "center_lat": round(float(clat), 3),
                        "center_lon": round(float(clon), 3),
                    },
                )
                inline_wrfweb.record_init_step(start_dt, mp, shallow_cu=scu)
            else:
                print(f"  [WRFWEB Inline] Skipped: wrfweb_inline.py not found in {wrfweb_dir}", flush=True)

        total_sec = hours_f * 3600.0
        out_interval_sec = float(out_interval_min) * 60.0
        next_out_sec = min(out_interval_sec, total_sec)

        t_run0 = time.perf_counter()
        io_sec = 0.0
        step = 0
        sim_sec = 0.0
        dt_curr = float(np.clip(dt_init, dt_min, dt_max))
        dt_sum = 0.0

        while sim_sec < total_sec - 1.0e-4:
            if step == 0 or step % 2 == 0:
                cfl_info = dycore.compute_max_cfl(dt=1.0)
                dt_target = float(np.clip(args.target_cfl / max(cfl_info["cfl_max"], 1.0e-6), dt_min, dt_max))
                dt_curr = dt_target if dt_target < dt_curr else min(dt_target, dt_curr * 1.10)

            rem = next_out_sec - sim_sec
            if rem <= dt_curr + 1.0e-4:
                dt_step = max(rem, 0.25)
                hit_output = True
                sim_sec = next_out_sec
            else:
                dt_step = 0.5 * rem if (rem - dt_curr < 0.5 * dt_min) else dt_curr
                hit_output = False
                sim_sec = min(sim_sec + dt_step, total_sec)
            step += 1
            dt_sum += dt_step

            dycore.update_boundaries(sim_sec, d_tsk=lsm.d_tsk, d_fr_land=st["d_fr_land"], update_ocean_sst=(oml is None))
            valid_dt = start_dt + timedelta(seconds=sim_sec)
            doy_now = float(valid_dt.timetuple().tm_yday)
            utc_now = valid_dt.hour * 3600.0 + valid_dt.minute * 60.0 + valid_dt.second

            dycore.step(
                dt=dt_step,
                hydrometeors=(mp.d_qc, mp.d_qr, mp.d_qi, mp.d_qs, mp.d_qg, mp.d_qh),
                d_rth_phys=rrtmg.d_rthraten,
            )
            d_psfc[:] = cp.maximum(dycore.d_pbase[:TOTAL_2D] + dycore.d_pprime[:TOTAL_2D], 20000.0)

            hdiff.step(
                dt=dt_step,
                d_u=dycore.d_u, d_v=dycore.d_v, d_w=dycore.d_w,
                d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_z3d_w=dycore.d_z3d_w, d_msft=dycore.d_msft,
                d_bdy_weights=dycore.d_davies_weights, d_tke=pbl.d_tke,
                d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
                d_nc=mp.d_nc, d_nr=mp.d_nr, d_ni=mp.d_ni, d_ns=mp.d_ns, d_ng=mp.d_ng, d_nh=mp.d_nh,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
            )
            if dcu is not None and scu is not None:
                dcu.step(
                    dt=dt_step, d_theta=dycore.d_theta, d_qv=dycore.d_qv, d_u=dycore.d_u, d_v=dycore.d_v,
                    d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime, d_z3d_w=dycore.d_z3d_w,
                    d_qc=mp.d_qc, d_qi=mp.d_qi, d_nc=mp.d_nc, d_ni=mp.d_ni, d_hfx=lsm.d_hfx,
                    d_bdy_weights=dycore.d_davies_weights,
                    d_cldfra_cu=scu.d_cldfra_cu, d_rainc=scu.d_rainc, d_rainc_rate=scu.d_rainc_rate,
                )
            if scu is not None:
                scu.step(
                    dt=dt_step, d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                    d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime, d_z3d_w=dycore.d_z3d_w,
                    d_qc=mp.d_qc, d_qi=mp.d_qi, d_nc=mp.d_nc, d_ni=mp.d_ni, d_qr=mp.d_qr, d_nr=mp.d_nr,
                    d_tke=pbl.d_tke, d_pblh=pbl.d_pblh, d_hfx=lsm.d_hfx, d_qfx=lsm.d_qfx,
                    d_fr_land=st["d_fr_land"], d_bdy_weights=dycore.d_davies_weights,
                    d_deep_active=(dcu.d_cu_active if dcu is not None else None),
                )
            rrtmg.step(
                dt=dt_step, day_of_year=doy_now, utc_sec=utc_now,
                d_lat=st["d_lat"], d_lon=st["d_lon"], d_fr_land=st["d_fr_land"],
                d_psfc=d_psfc, d_albedo=lsm.d_albedo, d_tsk=lsm.d_tsk,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
                d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
                d_nc=mp.d_nc, d_ni=mp.d_ni, d_cldfra_cu=(scu.d_cldfra_cu if scu is not None else None),
                d_bdy_weights=dycore.d_davies_weights,
                d_swdown_out=lsm.d_swdown, d_lwdown_out=lsm.d_lwdown,
                d_z3d_w=dycore.d_z3d_w, d_msft=dycore.d_msft, apply_tendency=False,
            )
            z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]
            lsm.step(
                dt=dt_step, d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_th_base=dycore.d_thbase,
                d_qv=dycore.d_qv, d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_psfc=d_psfc,
                d_z3d_w=dycore.d_z3d_w, d_z0=z0_eff, d_fr_land=st["d_fr_land"], apply_tendencies=False,
                d_rain_acc=mp.d_rainnc, d_rainc_acc=(scu.d_rainc if scu is not None else None),
                d_snow_acc=mp.d_snownc, d_graup_acc=mp.d_graupelnc, d_hail_acc=mp.d_hailnc, d_gsw=rrtmg.d_gsw,
                d_uml=(oml.d_uml if oml is not None else None),
                d_vml=(oml.d_vml if oml is not None else None),
            )
            if oml is not None:
                oml.step(
                    dt=dt_step, d_tsk=lsm.d_tsk, d_fr_land=st["d_fr_land"], d_lat_deg=st["d_lat"],
                    d_tau_x=lsm.d_tau_x, d_tau_y=lsm.d_tau_y, d_hfx=lsm.d_hfx_sfc, d_qfx=lsm.d_qfx,
                    d_swdown=lsm.d_swdown, d_lwdown=lsm.d_lwdown, d_albedo=lsm.d_albedo,
                    d_gsw=rrtmg.d_gsw, d_bdy_weights=dycore.d_davies_weights,
                )
            pbl.step(
                dt=dt_step, d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_qv=dycore.d_qv,
                d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_z3d_w=dycore.d_z3d_w,
                d_tau_x=lsm.d_tau_x, d_tau_y=lsm.d_tau_y, d_hfx=lsm.d_hfx, d_qfx=lsm.d_qfx,
                d_ustar=lsm.d_ustar, d_z0=z0_eff, d_ch=lsm.d_ch, d_cd=lsm.d_cd,
                d_snow_h=lsm.d_snow_h, d_qc=mp.d_qc, d_qi=mp.d_qi,
                d_nc=mp.d_nc, d_ni=mp.d_ni, d_lat=st["d_lat"],
                d_w=dycore.d_w, d_msft=dycore.d_msft, d_f_woody=lsm.d_f_woody,
            )
            dycore.enforce_boundary_guard(dt=dt_step)
            dycore.save_diabatic_state()
            mp.step(
                dt=dt_step, d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime, d_z3d_w=dycore.d_z3d_w,
                d_u=dycore.d_u, d_v=dycore.d_v, d_w=dycore.d_w,
                d_bdy_weights=dycore.d_davies_weights, d_fr_land=st["d_fr_land"],
                d_msft=dycore.d_msft, d_t2m=lsm.d_t2m,
                d_rim_lut=dycore.d_rim_lut, hydro_rim_lbc=dycore.get_hydro_rim_lbc(),
            )
            dycore.apply_diabatic_pressure_response()

            if hit_output or sim_sec >= total_sec - 1.0e-4:
                for nm, arr in (("theta", dycore.d_theta), ("qv", dycore.d_qv), ("w", dycore.d_w), ("tsk", lsm.d_tsk)):
                    bad = int(cp.sum(~cp.isfinite(arr)))
                    if bad > 0:
                        raise FloatingPointError(f"Non-finite values in {nm} at step {step}: {bad}")

                t_io0 = time.perf_counter()
                if stream is not None:
                    stream.append_engines(valid_dt.strftime("%Y-%m-%d_%H:%M:%S"), dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=scu)
                if inline_wrfweb is not None:
                    inline_wrfweb.export_step(valid_dt, dycore, lsm, mp, rrtmg, d_psfc, shallow_cu=scu)
                mp.reset_interval_max()
                dycore.reset_interval_max()
                io_sec += time.perf_counter() - t_io0

                cfl_now = dycore.compute_max_cfl(dt=dt_curr)
                rain_tot = mp.d_rainnc + (scu.d_rainc if scu is not None else 0.0)
                pmin = float(cp.min(d_psfc)) / 100.0
                vmax10 = float(cp.max(cp.hypot(lsm.d_u10m, lsm.d_v10m)))
                elapsed = max(time.perf_counter() - t_run0 - io_sec, 1e-6)
                print(
                    f"  +{sim_sec/3600:5.2f}h ({valid_dt:%Y-%m-%d %H:%M}) | dt={dt_curr:4.1f}s CFL={cfl_now['cfl_max']:4.2f} | "
                    f"Wmax={cfl_now['w_max']:5.2f} V10max={vmax10:4.1f} | dBZ={float(cp.max(mp.d_dbz_comp)):4.1f} | "
                    f"Rain={float(cp.max(rain_tot)):5.1f}mm | RT={sim_sec/elapsed:5.1f}x",
                    flush=True,
                )
                next_out_sec = min(next_out_sec + out_interval_sec, total_sec)

        wall = time.perf_counter() - t_run0
        print("=" * 88)
        print(f" HISTORIC SIMULATION COMPLETE: {out_path if not args.no_nc else '(no_nc)'}")
        print(f" Wall={wall:.1f}s | Steps={step} | MeanDT={dt_sum/max(step,1):.2f}s | I/O={io_sec:.1f}s")
        print("=" * 88, flush=True)
    finally:
        if inline_wrfweb is not None:
            inline_wrfweb.finalize()
        if stream is not None:
            stream.close()
        ingestor.close()

    # Release ALL GPU state, physics, I/O, and inline-WRFWEB buffers cleanly before optional 400 m LES cascade
    dycore = lsm = oml = pbl = mp = rrtmg = hdiff = scu = dcu = None
    st = static_nc = stream = writer = ingestor = inline_wrfweb = None
    d_psfc = z0_eff = ws = None
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass

    if args.nest_les and not args.no_nc and out_path.exists():
        les_lat = args.les_lat if args.les_lat is not None else clat
        les_lon = args.les_lon if args.les_lon is not None else clon
        les_tag = f"{spec.tag}_les{int(round(args.les_dx))}m"
        cmd_les = [
            sys.executable, "-u", str(REGIONAL_ROOT / "LES" / "run_les.py"),
            "--lbc_source", "cznm_nest",
            "--parent_nc", str(out_path),
            "--center_lat", f"{les_lat:.4f}",
            "--center_lon", f"{les_lon:.4f}",
            "--nx", str(int(args.les_nx)),
            "--ny", str(int(args.les_ny)),
            "--dx", f"{args.les_dx:.1f}",
            "--tag", les_tag,
            "--start_hour", str(int(args.les_start_hour)),
            "--hours", f"{args.les_hours:.2f}",
            "--out_interval_min", "5",
            "--workers", str(int(args.workers)),
        ]
        if args.wrfweb_inline:
            cmd_les.extend([
                "--wrfweb_inline",
                "--wrfweb_profile", "historic",
                "--wrfweb_event_title", (f"{pr.description} (400 m LES)" if pr is not None else f"{spec.tag} (400 m LES)"),
                "--wrfweb_event_group", f"{spec.tag}_{start_dt:%Y%m%d_%H}Z",
            ])
        else:
            cmd_les.append("--no_wrfweb")
        print(f"\n[Historic -> LES Cascade] Launching 400 m LES zoom ({les_tag}): {' '.join(cmd_les)}", flush=True)
        r_les = subprocess.run(cmd_les, cwd=str(REGIONAL_ROOT))
        return r_les.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
