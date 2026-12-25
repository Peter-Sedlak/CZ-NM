#!/usr/bin/env python3
"""
Regional/LES/run_les.py - CZ-NM 400 m Sub-km / Gray-Zone LES Driver

Separate standalone LES launcher under Regional/LES/ (leaves eu12km / ce3km / ce2km untouched!).
Supports:
  1. Fixed CZ-NM Production 400m Domain (default):
       600x500x70, dx=400 m (240x200 km), centered at 50.503 N, 13.442 E (Krusne hory / NW Bohemia)
  2. Relocatable Custom Domain (historic medicanes, tornadoes, Vb floods, storm-following):
       --center_lat 38.2 --center_lon 20.5 --nx 600 --ny 500 --dx 400 --tag medicane_ianos
  3. Flexible LBC Sources:
       --lbc_source cznm_nest --parent_nc <CE-3km or CE-2km or historic NetCDF>
       --lbc_source icon_d2   (live 2.2 km DWD ICON-D2 OpenData v1/m)
       --lbc_source icon_eu   (6.5 km DWD ICON-EU fallback for domains outside ICON-D2)
  4. True Sub-km Physics:
       Explicit convection (deep & shallow cumulus OFF), Deardorff 3D LES mixing-length cap,
       Honnert/Shin-Hong gray-zone non-local CBL taper, scaled 2D Smagorinsky (Cs=0.20, K_bg=1.5).
  5. Zero-Read-Back Inline GPU WRFWEB Export (--wrfweb_inline):
       Streams 400 m WebGL int16 maps + 2 km Skew-T soundings directly from VRAM!

Examples:
  # Fixed CZ-400m nested inside today's CZ-NM CE-2km or CE-3km forecast (12h, inline WRFWEB):
  python Regional/LES/run_les.py --lbc_source cznm_nest --parent_nc "<output_root>/Regional/parent_forecast.nc" --hours 12 --wrfweb_inline

  # Fixed CZ-400m driven directly by live 2.2 km DWD ICON-D2:
  python Regional/LES/run_les.py --lbc_source icon_d2 --hours 12 --wrfweb_inline

  # Relocatable historic 400m LES storm box (e.g. South Moravia EF4 tornado):
  python Regional/LES/run_les.py --lbc_source cznm_nest --parent_nc <parent.nc> --center_lat 48.85 --center_lon 17.05 --nx 500 --ny 500 --dx 400 --tag moravia_ef4 --hours 6 --wrfweb_inline
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REGIONAL_ROOT = Path(__file__).resolve().parent.parent
if str(REGIONAL_ROOT) not in sys.path:
    sys.path.insert(0, str(REGIONAL_ROOT))

from LES.les_config import DEFAULT_CZ400M, LES_PRESETS, LESDomainSpec, build_domain_env, ensure_static_geodata


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CZ-NM 400 m Sub-km / Gray-Zone LES Runner")
    # Domain specification (default = fixed production CZ-400m NW Bohemia / Krusne hory)
    p.add_argument("--les_profile", "--les-profile", choices=["les400m"], default="les400m", help="Built-in LES domain preset (cz600m=870x550, uk200m=670x580, les400m=600x500)")
    p.add_argument("--center_lat", type=float, default=None, help="Custom domain center latitude (default: from --les_profile)")
    p.add_argument("--center_lon", type=float, default=None, help="Custom domain center longitude (default: from --les_profile)")
    p.add_argument("--nx", type=int, default=None, help="Grid points in X (default: from --les_profile)")
    p.add_argument("--ny", type=int, default=None, help="Grid points in Y (default: from --les_profile)")
    p.add_argument("--nz", type=int, default=None, help="Vertical levels (default: 70)")
    p.add_argument("--dx", type=float, default=None, help="Grid spacing in meters (default: from --les_profile)")
    p.add_argument("--tag", type=str, default=None, help="Short domain tag for static cache & output names (default: les400m_cz)")
    p.add_argument("--rebuild_static", action="store_true", help="Force rebuild of Copernicus GLO-90 + WorldCover + SoilGrids static file")

    # LBC source & timing
    p.add_argument("--lbc_source", choices=["cznm_nest", "icon_d2", "icon_eu"], default="cznm_nest", help="Boundary forcing source (default: cznm_nest)")
    p.add_argument("--parent_nc", type=str, default=None, help="Parent CZ-NM CE-3km/CE-2km/historic NetCDF path (required for --lbc_source cznm_nest)")
    p.add_argument("--start_hour", type=int, default=0, help="Start offset hour inside parent_nc (default: 0)")
    p.add_argument("--start_min", type=int, default=0, help="Additional start offset minutes inside parent_nc (default: 0)")
    p.add_argument("--date", type=str, default=None, help="Cycle date YYYYMMDD (auto-detected for icon_d2 / parent_nc)")
    p.add_argument("--init", type=str, default=None, help="Cycle init hour HH (auto-detected for icon_d2 / parent_nc)")
    p.add_argument("--hours", type=float, default=12.0, help="LES forecast duration in hours (default: 12.0; fractional allowed for smoke tests)")
    p.add_argument("--out_interval_min", type=int, default=None, help="Output cadence in minutes (default: 5 min from domain_config)")
    p.add_argument("--out_interval_sec", type=float, default=None, help="Optional sub-minute output cadence in seconds (overrides --out_interval_min)")
    p.add_argument("--lbc_cadence_min", type=int, default=30, help="LBC keyframe interval in minutes for cznm_nest (default: 30 min)")
    p.add_argument("--nbdy", type=int, default=24, help="Davies boundary relaxation width in grid cells (default: 24 = 9.6 km at 400m)")
    p.add_argument("--lbc_dir", type=str, default=None, help="Override LBC .npz directory")
    p.add_argument("--raw_dir", type=str, default=None, help="Override raw ICON-D2/ICON-EU GRIB2 cache directory")
    p.add_argument("--out_dir", type=str, default=None, help="Override output NetCDF directory")
    p.add_argument("--out_name", type=str, default=None, help="Override output NetCDF filename")
    p.add_argument("--skip_lbc_prep", action="store_true", help="Reuse existing lbc_t*.npz files in --lbc_dir")
    p.add_argument("--workers", type=int, default=16, help="Parallel download/static threads (default: 16)")

    # Numerics & physics
    p.add_argument("--dt", type=float, default=None, help="Initial dynamical timestep [s] (default: auto from dx)")
    p.add_argument("--dt_min", type=float, default=None, help="Minimum adaptive timestep [s]")
    p.add_argument("--dt_max", type=float, default=None, help="Maximum adaptive timestep [s]")
    p.add_argument("--dtau", type=float, default=None, help="Acoustic substep [s]")
    p.add_argument("--target_cfl", type=float, default=0.72, help="Target 3D advective CFL max(CFLh, CFLv) (default: 0.72)")
    p.add_argument("--radt", type=float, default=150.0, help="RRTMG radiation cadence [s] (default: 150s, divides 5-min output cleanly)")
    p.add_argument("--shadow_radt", type=float, default=30.0, help="Fast between-call surface solar & 3D cloud-shadow refresh cadence [s] (default: 30s; 0=off)")
    p.add_argument("--topo_rad", dest="topo_rad", action="store_true", default=True, help="Enable 3D topographic radiation: slope incidence, cast shadows & SVF (default: ON)")
    p.add_argument("--no_topo_rad", "--no-topo-rad", dest="topo_rad", action="store_false", help="Disable 3D topographic radiation modulation")
    p.add_argument("--isftcflx", type=int, default=1, choices=[0, 1, 2], help="Ocean TC surface flux option: 0=Charnock, 1=Donelan+Garratt+DissipativeHeat (default), 2=Donelan+Garratt")
    p.add_argument("--ocean_physics", dest="ocean_physics", action="store_true", default=True, help="Enable 1D OML ocean model over water (default: ON)")
    p.add_argument("--no_ocean_physics", dest="ocean_physics", action="store_false", help="Disable 1D OML ocean model")
    p.add_argument("--oml_hml0", type=float, default=0.0, help="Fixed initial ocean MLD [m] (0 = auto seasonal/latitude)")
    p.add_argument("--oml_gamma", type=float, default=0.14, help="Ocean thermocline lapse rate [K/m] (default: 0.14)")
    p.add_argument("--cpm", dest="cpm", action="store_true", default=None, help="Enable CPM inflow thermal perturbations (Munoz-Esparza 2014; default: ON only for true LES dx <= 200 m)")
    p.add_argument("--no_cpm", "--no-cpm", dest="cpm", action="store_false", help="Disable CPM inflow thermal perturbations")
    p.add_argument("--cpm_amp", type=float, default=0.0, help="Fixed CPM theta perturbation amplitude [K] (0 = Eckert auto-scaling [0.12..0.50] K)")
    p.add_argument("--cpm_period", type=float, default=0.0, help="CPM refresh interval [s] (0 = auto 8*dx / 8 m/s)")
    p.add_argument("--no_compress", action="store_true", help="Disable NetCDF zlib compression")
    p.add_argument("--compact", action="store_true", help="Write compact NetCDF variable subset")
    p.add_argument("--no_nc", action="store_true", help="Skip writing NetCDF archive (fast live WRFWEB-only LES mode!)")

    # Automatic live inline GPU WRFWEB (default ON; opt out via --no_wrfweb)
    p.add_argument("--wrfweb_inline", dest="wrfweb_inline", action="store_true", default=False, help="Stream live WebGL WRFWEB maps + 2 km Skew-T soundings on every save (default: ON)")
    p.add_argument("--no_wrfweb", "--no-wrfweb", dest="wrfweb_inline", action="store_false", help="Disable automatic live inline WRFWEB upload")
    p.add_argument("--wrfweb_dir", type=str, default=None, help="WRFWEB root directory (default: platform default)")
    p.add_argument("--wrfweb_snd_stride", type=int, default=0, help="Sounding stride (0 = auto: 2 km on 400m LES)")
    p.add_argument("--wrfweb_profile", type=str, default="les400m", help="WRFWEB export profile (les400m or historic)")
    p.add_argument("--wrfweb_event_title", type=str, default=None, help="Optional event title when exporting into CZ-NM Historic tab")
    p.add_argument("--wrfweb_event_group", type=str, default=None, help="Optional event_group key to pair historic LES with parent run")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    base_spec = LES_PRESETS[args.les_profile]
    nx_val = base_spec.nx if args.nx is None else int(args.nx)
    ny_val = base_spec.ny if args.ny is None else int(args.ny)
    nz_val = base_spec.nz if args.nz is None else int(args.nz)
    dx_val = base_spec.dx if args.dx is None else float(args.dx)
    is_custom = (
        args.center_lat is not None
        or args.center_lon is not None
        or nx_val != base_spec.nx
        or ny_val != base_spec.ny
        or nz_val != base_spec.nz
        or abs(dx_val - base_spec.dx) > 1e-3
        or (args.tag is not None and args.tag != base_spec.tag)
    )
    clat = base_spec.center_lat if args.center_lat is None else float(args.center_lat)
    clon = base_spec.center_lon if args.center_lon is None else float(args.center_lon)
    if args.tag:
        tag = args.tag.strip()
    elif not is_custom:
        tag = base_spec.tag
    else:
        ns = f"{abs(clat):.2f}{'N' if clat >= 0 else 'S'}"
        ew = f"{abs(clon):.2f}{'E' if clon >= 0 else 'W'}"
        tag = f"les_{ns}_{ew}_{nx_val}x{ny_val}_{int(round(dx_val))}m"

    spec = LESDomainSpec(
        tag=tag,
        center_lat=clat,
        center_lon=clon,
        nx=nx_val,
        ny=ny_val,
        nz=nz_val,
        dx=dx_val,
        is_custom=is_custom,
        profile=base_spec.profile,
    )

    # 1. Inject domain env vars BEFORE importing src.domain_config / CUDA modules
    if not is_custom:
        os.environ.pop("CZNM_CUSTOM_DOMAIN", None)
    env_map = build_domain_env(spec)
    for k, v in env_map.items():
        if k.startswith("CZNM_"):
            os.environ[k] = v

    # 2. Ensure Copernicus GLO-90 + CORINE/WorldCover + SoilGrids static geodata exists
    static_path = ensure_static_geodata(spec, workers=args.workers, rebuild=args.rebuild_static)

    # 3. Now import Regional GPU modules with exact NVRTC defines for this LES domain
    from src.platform_paths import configure_cuda_env, default_lbc_root, default_wrfweb_script
    configure_cuda_env()
    import numpy as np
    import cupy as cp
    from src.domain_config import (
        PROFILE_NAME,
        NX, NY, NZ, HALO, TOTAL_2D,
        DX, TRUELAT1, TRUELAT2, STAND_LON, IS_LES, USE_CPM,
        DT_DEFAULT, DT_MIN_DEFAULT, DT_MAX_DEFAULT, DTAU_DEFAULT,
        OUT_INTERVAL_MIN_DEFAULT,
        OUTPUT_DIR_DEFAULT, LBC_DIR_DEFAULT,
    )
    from src.dycore import DycoreEngine
    from src.lbc_ingestor import LBCIngestor
    from src.netcdf_writer import WRFNetCDFWriter
    from src.phys import (
        HorizontalDiffusionEngine,
        LSMEngine,
        Microphysics2MEngine,
        OceanOMLEngine,
        PBLEngine,
        RRTMGEngine,
    )
    from LES.lbc_bridge_les import build_les_lbcs_from_cznm_nc

    out_interval_min = int(args.out_interval_min if args.out_interval_min is not None else OUT_INTERVAL_MIN_DEFAULT)
    out_interval_sec_cfg = float(args.out_interval_sec) if args.out_interval_sec is not None else float(out_interval_min) * 60.0
    out_cadence_lbl = f"{out_interval_sec_cfg:.0f} s" if out_interval_sec_cfg < 60.0 else f"{out_interval_sec_cfg/60.0:g} min"
    hours_f = max(0.05, float(args.hours))
    lbc_hours_int = max(1, int(np.ceil(hours_f)))

    # 4. Prepare LBCs from chosen source (cznm_nest | icon_d2 | icon_eu)
    lbc_base = Path(args.lbc_dir) if args.lbc_dir else (default_lbc_root() / "les" / spec.tag)
    if args.lbc_source == "cznm_nest":
        if not args.parent_nc and not args.skip_lbc_prep:
            raise ValueError("--parent_nc is required when --lbc_source cznm_nest (unless --skip_lbc_prep)")
        if args.skip_lbc_prep:
            if args.lbc_dir:
                lbc_dir = Path(args.lbc_dir)
            elif args.parent_nc:
                _m_sfx = f"m{args.start_min:02d}" if int(args.start_min) > 0 else ""
                lbc_dir = lbc_base / (Path(args.parent_nc).stem + f"_h{args.start_hour:02d}{_m_sfx}")
            else:
                lbc_dir = lbc_base
            if args.date and args.init:
                date_str, init_str = args.date, args.init
            else:
                inferred = None
                if args.parent_nc:
                    m_dt = re.search(r"(\d{8})_(\d{2})Z", Path(args.parent_nc).name, re.IGNORECASE)
                    if m_dt:
                        inferred = datetime.strptime(m_dt.group(1) + m_dt.group(2), "%Y%m%d%H") + timedelta(hours=int(args.start_hour), minutes=int(args.start_min))
                if inferred is not None:
                    date_str = args.date or inferred.strftime("%Y%m%d")
                    init_str = args.init or (inferred.strftime("%H%M") if inferred.minute != 0 else inferred.strftime("%H"))
                else:
                    date_str = args.date or datetime.utcnow().strftime("%Y%m%d")
                    init_str = args.init or "00"
        else:
            p_nc = Path(args.parent_nc)
            _m_sfx = f"m{args.start_min:02d}" if int(args.start_min) > 0 else ""
            sub_tag = p_nc.stem + f"_h{args.start_hour:02d}{_m_sfx}"
            lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (lbc_base / sub_tag)
            date_str, init_str, _ = build_les_lbcs_from_cznm_nc(
                parent_nc=p_nc,
                lbc_out_dir=lbc_dir,
                start_hour=args.start_hour,
                max_hours=hours_f,
                lbc_cadence_min=int(args.lbc_cadence_min),
                nbdy=int(args.nbdy),
                start_min=int(args.start_min),
            )
    elif args.lbc_source == "icon_d2":
        from LES.get_icon_d2 import auto_detect_latest_icon_d2, fetch_icon_d2
        from src.lbc_pipeline import LBCPipeline

        if args.date and args.init:
            date_str, init_str = args.date, args.init
        else:
            date_str, init_str = auto_detect_latest_icon_d2(max_fh=lbc_hours_int)
        raw_dir = Path(args.raw_dir) if args.raw_dir else (default_lbc_root() / "icon_d2_raw" / f"{date_str}_{init_str}Z")
        lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (lbc_base / f"icond2_{date_str}_{init_str}Z")
        if not args.skip_lbc_prep:
            fhours = list(range(0, min(lbc_hours_int, 48) + 1))
            fetch_icon_d2(date=date_str, init=init_str, hours=fhours, target_dir=raw_dir, workers=args.workers)
            pipe = LBCPipeline(data_root=raw_dir, output_dir=lbc_dir, nbdy=int(args.nbdy), icon_model="icon-d2")
            pipe.process_hours(fhours, skip_existing=True, compress=False, minimal_tail=True)
            del pipe
    else:
        from src.get_icon_eu import auto_detect_latest_run, fetch_icon_eu, ICON_ROOT_DEFAULT
        from src.lbc_pipeline import LBCPipeline

        if args.date and args.init:
            date_str, init_str = args.date, args.init
        else:
            date_str, init_str = auto_detect_latest_run()
        raw_dir = Path(args.raw_dir) if args.raw_dir else (default_lbc_root() / "icon_eu_raw" / f"{date_str}_{init_str}Z")
        lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (lbc_base / f"iconeu_{date_str}_{init_str}Z")
        if not args.skip_lbc_prep:
            fhours = list(range(0, min(lbc_hours_int, 48) + 1))
            fetch_icon_eu(date=date_str, init=init_str, hours=fhours, target_dir=raw_dir, root_url=ICON_ROOT_DEFAULT, workers=args.workers, skip_hhl=True)
            pipe = LBCPipeline(data_root=raw_dir, output_dir=lbc_dir, nbdy=int(args.nbdy), icon_model="icon-eu")
            pipe.process_hours(fhours, skip_existing=True, compress=False, minimal_tail=True)
            del pipe

    # Release LBC prep VRAM & pinned buffers before allocating DycoreEngine
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    start_dt = datetime.strptime(f"{date_str}{init_str}", "%Y%m%d%H%M" if len(str(init_str)) == 4 else "%Y%m%d%H")
    out_dir = Path(args.out_dir) if args.out_dir else Path(OUTPUT_DIR_DEFAULT)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (args.out_name or f"cznm_{spec.tag}_{date_str}_{init_str}Z.nc")

    dt_init = float(args.dt if args.dt is not None else DT_DEFAULT)
    dt_min = float(args.dt_min if args.dt_min is not None else DT_MIN_DEFAULT)
    dt_max = float(args.dt_max if args.dt_max is not None else DT_MAX_DEFAULT)
    dtau = float(args.dtau if args.dtau is not None else DTAU_DEFAULT)

    print("=" * 84)
    print(f" CZ-NM LES SUB-KM SOLVER: {PROFILE_NAME}")
    print(f" Domain : {NX}x{NY}x{NZ} @ {DX:.0f}m ({NX*DX/1000:.1f} x {NY*DX/1000:.1f} km), center=({spec.center_lat:.3f}N, {spec.center_lon:.3f}E)")
    print(f" Physics: Explicit Convection (Deep+Shallow CU OFF) | 3D Deardorff/Honnert LES TKE (IS_LES={IS_LES})")
    print(f" LBCs   : {args.lbc_source} ({args.lbc_cadence_min}m cadence, nbdy={args.nbdy}) -> {lbc_dir}")
    print(f" Run    : {start_dt:%Y-%m-%d %H:%M} UTC + {hours_f:.2f}h (out every {out_cadence_lbl}, dt={dt_init:.2f}s [{dt_min:.2f}..{dt_max:.2f}s], dtau={dtau:.3f}s)")
    print("=" * 84, flush=True)

    # 5. Load static geodata & initialize coupled GPU engines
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
    lbc_max_sec = float(ingestor.keyframes[-1]["time_sec"])
    if lbc_max_sec > 0.0 and hours_f * 3600.0 > lbc_max_sec + 1.0:
        print(f"  [LES] Clamping forecast duration {hours_f:.2f}h -> {lbc_max_sec/3600.0:.2f}h to match available LBC span.")
        hours_f = lbc_max_sec / 3600.0
    ws = dycore.get_physics_workspace()

    lsm = LSMEngine(isftcflx=int(args.isftcflx))
    oml = OceanOMLEngine(hml0=float(args.oml_hml0), gamma=float(args.oml_gamma)) if args.ocean_physics else None
    pbl = PBLEngine(workspace=ws)
    mp = Microphysics2MEngine(workspace=ws)
    rrtmg = RRTMGEngine(radt=args.radt, enable_diurnal=True, aerosol_tau550=0.07, shadow_radt=float(args.shadow_radt))
    if args.topo_rad:
        rrtmg.set_terrain(st["d_zs"], d_msft=dycore.d_msft)
        print(f"  [TopoRad] 3D topographic radiation ON (slope/aspect + 16-az cast shadows + SVF; fast shadow cadence={rrtmg.shadow_radt:.0f}s)")
    hdiff = HorizontalDiffusionEngine(workspace=ws)  # Auto Cs=0.20, K_bg=15*(dx/2000)^2 for LES
    cpm = None
    use_cpm = bool(USE_CPM if args.cpm is None else args.cpm)
    if use_cpm and IS_LES:
        from LES.cpm_inflow import CPMInflowPerturber
        cpm = CPMInflowPerturber(
            nx=NX, ny=NY, nz=NZ, halo=HALO, dx_m=float(DX),
            nbdy=int(args.nbdy), amp_k=float(args.cpm_amp), period_sec=float(args.cpm_period),
            d_bdy_weights=dycore.d_davies_weights,
        )
        print(f"  [CPM] Inflow 3D-coherent perturbations ON: 3x(8x8) smooth strip inside sponge={cpm.nbdy_inner}, period={'dynamic' if cpm.period_fixed <= 0 else f'{cpm.period_sec:.0f}s'}, amp={'Eckert auto [0.12..0.50] K' if cpm.amp_fixed <= 0 else f'{cpm.amp_fixed:.2f} K'}")
    else:
        print(f"  [CPM] Inflow perturbations OFF (DX={DX:.0f}m; auto-ON only for true LES <= 200 m)")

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
        qv=dycore.d_qv,
        theta=dycore.d_theta,
        p_base=dycore.d_pbase,
        p_prime=dycore.d_pprime,
        d_bdy_weights=dycore.d_davies_weights,
        d_fr_land=st["d_fr_land"],
        lbc0_path=lbc0_path,
    )

    with np.load(lbc0_path) as f0:
        d_psfc = cp.asarray(f0["ps"].reshape(TOTAL_2D), dtype=cp.float32)

    # Diagnostic t=0 radiation, LSM & TKE warm-up
    z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]
    rrtmg.step(
        dt=dt_init, day_of_year=doy0, utc_sec=utc0,
        d_lat=st["d_lat"], d_lon=st["d_lon"], d_fr_land=st["d_fr_land"],
        d_psfc=d_psfc, d_albedo=lsm.d_albedo, d_tsk=lsm.d_tsk,
        d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
        d_theta=dycore.d_theta, d_qv=dycore.d_qv,
        d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
        d_nc=mp.d_nc, d_ni=mp.d_ni, d_cldfra_cu=None,
        d_bdy_weights=dycore.d_davies_weights,
        d_swdown_out=lsm.d_swdown, d_lwdown_out=lsm.d_lwdown,
        d_z3d_w=dycore.d_z3d_w, d_msft=dycore.d_msft,
        apply_tendency=False,
    )
    lsm.step(
        dt=dt_init,
        d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_th_base=dycore.d_thbase,
        d_qv=dycore.d_qv, d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_psfc=d_psfc,
        d_z3d_w=dycore.d_z3d_w, d_z0=z0_eff, d_fr_land=st["d_fr_land"], apply_tendencies=False,
        d_gsw=rrtmg.d_gsw,
    )
    pbl.initialize_tke_state(ustar=lsm.d_ustar, hfx=lsm.d_hfx, z3d_w=dycore.d_z3d_w, theta=dycore.d_theta)
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    # Optional NetCDF stream + optional Inline GPU WRFWEB exporter
    stream = None
    inline_wrfweb = None
    lat_int = cp.asnumpy(st["d_lat"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    lon_int = cp.asnumpy(st["d_lon"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    zs_int = cp.asnumpy(st["d_zs"].reshape(NY + 2 * HALO, NX + 2 * HALO)[HALO : HALO + NY, HALO : HALO + NX])
    t1_r, t2_r = np.radians(TRUELAT1), np.radians(TRUELAT2)
    n_cone = np.sin(t1_r) if abs(t1_r - t2_r) < 1e-7 else (
        np.log(np.cos(t1_r) / np.cos(t2_r)) / np.log(np.tan(0.25 * np.pi + 0.5 * t2_r) / np.tan(0.25 * np.pi + 0.5 * t1_r))
    )
    alpha = n_cone * np.radians(lon_int.astype(np.float64) - float(STAND_LON))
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
            stream.append_engines(start_dt.strftime("%Y-%m-%d_%H:%M:%S"), dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=None)

        if args.wrfweb_inline:
            wrfweb_dir = Path(args.wrfweb_dir) if args.wrfweb_dir else Path(default_wrfweb_script()).resolve().parent
            if (wrfweb_dir / "wrfweb_inline.py").exists():
                if str(wrfweb_dir) not in sys.path:
                    sys.path.insert(0, str(wrfweb_dir))
                from wrfweb_inline import InlineWRFWEBExporter
                wf_prof = str(args.wrfweb_profile or "les400m").strip().lower()
                extra_meta = None
                if wf_prof == "historic":
                    extra_meta = {
                        "event_title": args.wrfweb_event_title or f"{spec.tag} ({int(round(DX))} m LES)",
                        "event_tag": spec.tag,
                        "event_group": args.wrfweb_event_group or f"{spec.tag}_{start_dt:%Y%m%d_%H}Z",
                        "reanalysis_source": "LES-NEST",
                        "dx_km": round(float(DX) / 1000.0, 2),
                        "grid_label": f"{NX}x{NY}x{NZ}",
                        "center_lat": round(float(spec.center_lat), 3),
                        "center_lon": round(float(spec.center_lon), 3),
                    }
                _preset_dkey = "uk400m" if spec.profile == "les400m" else spec.profile
                _preset_lbl = {"les400m": "CZ-NM UK-400m", "cz600m": "CZ-NM CZ-600m", "uk200m": "CZ-NM UK-200m"}.get(spec.profile, f"CZ-NM {spec.profile.upper()}")
                inline_wrfweb = InlineWRFWEBExporter(
                    profile=wf_prof,
                    init_dt=start_dt,
                    xlat=lat_int, xlon=lon_int, hgt=zs_int,
                    cosa=cosa_int, sina=sina_int,
                    dx_m=float(DX), truelat1=float(TRUELAT1), truelat2=float(TRUELAT2), stand_lon=float(STAND_LON),
                    nz_mass=NZ - 1, halo=HALO,
                    snd_stride=int(args.wrfweb_snd_stride),
                    domain_key=(_preset_dkey if (not is_custom and wf_prof != "historic") else spec.tag),
                    model_label=(_preset_lbl if (not is_custom and wf_prof != "historic") else f"CZ-NM LES {int(round(DX))}m ({spec.tag})"),
                    extra_meta=extra_meta,
                )
                inline_wrfweb.record_init_step(start_dt, mp, shallow_cu=None)
            else:
                print(f"  [WRFWEB Inline] Skipped: wrfweb_inline.py not found in {wrfweb_dir}", flush=True)

        # 6. Coupled Explicit-Convection 400m LES Time Integration Loop
        total_sec = hours_f * 3600.0
        out_interval_sec = out_interval_sec_cfg
        next_out_sec = min(out_interval_sec, total_sec)
        dt_hit_floor = min(0.20, max(0.02, 0.25 * dt_min))

        t_run0 = time.perf_counter()
        io_sec = 0.0
        step = 0
        sim_sec = 0.0
        dt_curr = float(np.clip(dt_init, dt_min, dt_max))
        dt_sum = 0.0

        while sim_sec < total_sec - 1.0e-4:
            if step == 0 or step % 4 == 0:
                cfl_info = dycore.compute_max_cfl(dt=1.0)
                dt_target = float(np.clip(args.target_cfl / max(cfl_info["cfl_max"], 1.0e-6), dt_min, dt_max))
                dt_curr = dt_target if dt_target < dt_curr else min(dt_target, dt_curr * 1.10)

            rem = next_out_sec - sim_sec
            if rem <= dt_curr + 1.0e-4:
                dt_step = max(rem, dt_hit_floor)
                hit_output = True
            else:
                dt_step = 0.5 * rem if (rem - dt_curr < 0.5 * dt_min) else dt_curr
                hit_output = False

            step += 1
            if hit_output:
                sim_sec_next = next_out_sec
                dt_step = max(sim_sec_next - sim_sec, dt_hit_floor)
                sim_sec = sim_sec_next
            else:
                sim_sec_next = min(sim_sec + dt_step, total_sec)
                dt_step = sim_sec_next - sim_sec
                sim_sec = sim_sec_next
            dt_sum += dt_step

            dycore.update_boundaries(sim_sec, d_tsk=lsm.d_tsk, d_fr_land=st["d_fr_land"], update_ocean_sst=(oml is None))
            valid_dt = start_dt + timedelta(seconds=sim_sec)
            doy_now = float(valid_dt.timetuple().tm_yday)
            utc_now = valid_dt.hour * 3600.0 + valid_dt.minute * 60.0 + valid_dt.second

            # Explicit-convection LES coupled step (RK3-coupled slow radiative heating, NO deep/shallow cumulus!)
            dycore.step(
                dt=dt_step,
                hydrometeors=(mp.d_qc, mp.d_qr, mp.d_qi, mp.d_qs, mp.d_qg, mp.d_qh),
                d_rth_phys=rrtmg.d_rthraten,
            )
            if cpm is not None:
                cpm.maybe_apply(
                    sim_sec, dycore.d_theta, dycore.d_u, dycore.d_v, dycore.d_z3d_w,
                    d_pblh=pbl.d_pblh, d_hfx=lsm.d_hfx, d_ustar=lsm.d_ustar,
                )
            hdiff.step(
                dt=dt_step,
                d_u=dycore.d_u, d_v=dycore.d_v, d_w=dycore.d_w,
                d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_z3d_w=dycore.d_z3d_w, d_msft=dycore.d_msft,
                d_bdy_weights=dycore.d_davies_weights,
                d_tke=pbl.d_tke,
                d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
                d_nc=mp.d_nc, d_nr=mp.d_nr, d_ni=mp.d_ni, d_ns=mp.d_ns, d_ng=mp.d_ng, d_nh=mp.d_nh,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
            )
            d_psfc[:] = cp.clip(dycore.d_pbase[:TOTAL_2D] + dycore.d_pprime[:TOTAL_2D], 40000.0, 108000.0)
            rrtmg.step(
                dt=dt_step, day_of_year=doy_now, utc_sec=utc_now,
                d_lat=st["d_lat"], d_lon=st["d_lon"], d_fr_land=st["d_fr_land"],
                d_psfc=d_psfc, d_albedo=lsm.d_albedo, d_tsk=lsm.d_tsk,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
                d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_qc=mp.d_qc, d_qr=mp.d_qr, d_qi=mp.d_qi, d_qs=mp.d_qs, d_qg=mp.d_qg, d_qh=mp.d_qh,
                d_nc=mp.d_nc, d_ni=mp.d_ni, d_cldfra_cu=None,
                d_bdy_weights=dycore.d_davies_weights,
                d_swdown_out=lsm.d_swdown, d_lwdown_out=lsm.d_lwdown,
                d_z3d_w=dycore.d_z3d_w, d_msft=dycore.d_msft,
                apply_tendency=False,
            )
            z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]
            lsm.step(
                dt=dt_step,
                d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_th_base=dycore.d_thbase,
                d_qv=dycore.d_qv, d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_psfc=d_psfc,
                d_z3d_w=dycore.d_z3d_w, d_z0=z0_eff, d_fr_land=st["d_fr_land"],
                apply_tendencies=False,
                d_rain_acc=mp.d_rainnc, d_rainc_acc=None,
                d_snow_acc=mp.d_snownc, d_graup_acc=mp.d_graupelnc, d_hail_acc=mp.d_hailnc,
                d_gsw=rrtmg.d_gsw,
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
                dt=dt_step,
                d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_qv=dycore.d_qv,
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
                dt=dt_step,
                d_theta=dycore.d_theta, d_qv=dycore.d_qv,
                d_p_base=dycore.d_pbase, d_p_prime=dycore.d_pprime,
                d_z3d_w=dycore.d_z3d_w, d_u=dycore.d_u, d_v=dycore.d_v, d_w=dycore.d_w,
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
                    stream.append_engines(valid_dt.strftime("%Y-%m-%d_%H:%M:%S"), dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=None)
                if inline_wrfweb is not None:
                    inline_wrfweb.export_step(valid_dt, dycore, lsm, mp, rrtmg, d_psfc, shallow_cu=None)
                mp.reset_interval_max()
                dycore.reset_interval_max()
                io_sec += time.perf_counter() - t_io0

                cfl_now = dycore.compute_max_cfl(dt=dt_curr)
                comp_now = max(time.perf_counter() - t_run0 - io_sec, 1e-6)
                _ts_fmt = "%Y-%m-%d %H:%M:%S" if out_interval_sec < 60.0 else "%Y-%m-%d %H:%M"
                print(
                    f"  +{sim_sec/3600:5.2f}h ({valid_dt.strftime(_ts_fmt)}) | dt={dt_curr:4.2f}s "
                    f"CFLh={cfl_now['cfl_h']:4.2f} CFLv={cfl_now['cfl_v']:4.2f} | "
                    f"Wmax={cfl_now['w_max']:5.2f} m/s | dBZmax={float(cp.max(mp.d_dbz_comp)):5.1f} | "
                    f"RT={sim_sec/comp_now:4.1f}x ({step/comp_now:4.2f} stp/s)",
                    flush=True,
                )
                next_out_sec = min(next_out_sec + out_interval_sec, total_sec)

        wall = time.perf_counter() - t_run0
        comp = max(wall - io_sec, 1e-6)
        print("=" * 84)
        print(f" LES COMPLETE: steps={step}, MeanDT={dt_sum/max(step,1):.2f}s, Compute={comp:.1f}s ({total_sec/comp:.2f}x RT), I/O+WRFWEB={io_sec:.1f}s")
        print("=" * 84)
    finally:
        if inline_wrfweb is not None:
            inline_wrfweb.finalize()
        if stream is not None:
            stream.close()
        ingestor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
