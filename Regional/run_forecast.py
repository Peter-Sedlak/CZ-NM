#!/usr/bin/env python3
"""
CZ-NM Regional (2.0 km) - Operational End-to-End Forecast Driver (1h - 72h)

Orchestrates the full GPU NWP workflow:
1. Auto-detects (or uses specified) ICON-EU cycle on DWD OpenData & downloads
   3D/surface LBCs + h000 multi-layer soil/snow/vegetation/albedo/roughness ICs.
2. Preprocesses ICON-EU GRIB2 -> optimized CZ-NM Lambert .npz packages on GPU
   (frees pipeline GPU memory cleanly before launching simulation).
3. Executes full 8-module coupled GPU forecast:
   DycoreEngine (RK3-HEVI) + LBCIngestor + HorizontalDiffusionEngine +
   ShallowCumulusEngine + RRTMGEngine (2M indirect) + LSMEngine (precip/seasonal) +
   PBLEngine (1.5-order TKE) + Microphysics2MEngine (double-moment).
4. Streams WRF-compliant NetCDF directly to <output_root>/Regional with O(1) Host RAM.
"""

import argparse
import gc
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from src.platform_paths import (
    configure_cuda_env,
    default_ce3km_out_dir,
    default_lbc_root,
    default_wrfweb_script,
)
configure_cuda_env()

# Pre-parse --profile and --bf16_level before importing src.domain_config so NVRTC/grid constants match
for _idx, _arg in enumerate(sys.argv[1:], start=1):
    if _arg == "--profile" and _idx + 1 < len(sys.argv):
        os.environ["CZNM_PROFILE"] = sys.argv[_idx + 1].strip().lower()
    elif _arg.startswith("--profile="):
        os.environ["CZNM_PROFILE"] = _arg.split("=", 1)[1].strip().lower()
    elif _arg == "--bf16_level" and _idx + 1 < len(sys.argv):
        os.environ["CZNM_BF16_LEVEL"] = sys.argv[_idx + 1].strip()
    elif _arg.startswith("--bf16_level="):
        os.environ["CZNM_BF16_LEVEL"] = _arg.split("=", 1)[1].strip()

import numpy as np
import cupy as cp

from src.domain_config import (
    PROFILE, PROFILE_NAME,
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, TRUELAT1, TRUELAT2, STAND_LON,
    OUTPUT_DIR_DEFAULT, LBC_DIR_DEFAULT, ICON_RAW_DIR_DEFAULT,
    STATIC_FILENAME, USE_DEEP_CUMULUS, USE_TOPO_RAD,
    DT_DEFAULT, DT_MIN_DEFAULT, DT_MAX_DEFAULT, DTAU_DEFAULT,
    MAX_HOURS_DEFAULT, OUT_INTERVAL_MIN_DEFAULT,
)
from src.get_icon_eu import auto_detect_latest_run, fetch_icon_eu, ICON_ROOT_DEFAULT
from src.lbc_pipeline import LBCPipeline
from src.dycore import DycoreEngine
from src.phys import (
    LSMEngine,
    PBLEngine,
    Microphysics2MEngine,
    RRTMGEngine,
    HorizontalDiffusionEngine,
    ShallowCumulusEngine,
    DeepCumulusEngine,
    OceanOMLEngine,
)
from src.netcdf_writer import WRFNetCDFWriter
from src.da import PanEuropeanObsIngestor, GPU3DVarEngine, RadarLHNEngine


def build_icon_eu_hours(max_hours: int) -> list[int]:
    """DWD ICON-EU cadence: 1-hourly for 0..48h, 3-hourly for 51..78h."""
    h_cap = max(1, min(int(max_hours), 78))
    hours = list(range(0, min(h_cap, 48) + 1, 1))
    if h_cap > 48:
        hours.extend(range(51, h_cap + 1, 3))
        if hours[-1] < h_cap and h_cap <= 78:
            # Round tail up to next available 3h synoptic LBC bracket when needed
            next_3h = ((h_cap + 2) // 3) * 3
            if next_3h <= 78 and next_3h not in hours:
                hours.append(next_3h)
    return hours


def load_static_fields(static_path: Path) -> dict:
    with np.load(static_path) as st:
        fields = {
            "d_lat": cp.asarray(st["lat"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_lon": cp.asarray(st["lon"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_zs": cp.asarray(st["zs"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_fr_land": cp.asarray(st["fr_land"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_z0": cp.asarray(st["z0"].reshape(TOTAL_2D), dtype=cp.float32),
            "d_bathy_h": cp.asarray(st["bathy_h"].reshape(TOTAL_2D), dtype=cp.float32) if "bathy_h" in st else None,
            "lu_index": np.array(st["lu_index"]).reshape(TOTAL_2D).astype(np.float32) if "lu_index" in st else None,
            "soil_type": np.array(st["soil_type"]).reshape(TOTAL_2D).astype(np.int32) if "soil_type" in st else None,
        }
    cp.get_default_pinned_memory_pool().free_all_blocks()
    return fields


def prepare_boundaries(date, init, fhours, raw_dir, lbc_dir, workers, skip_download, skip_lbc_prep, icon_source="auto"):
    if not skip_download:
        res = fetch_icon_eu(
            date=date,
            init=init,
            hours=fhours,
            target_dir=raw_dir,
            root_url=ICON_ROOT_DEFAULT,
            workers=workers,
            skip_hhl=True,
            skip_soil=False,
            source=icon_source,
        )
        if res["failed"] > 0:
            raise RuntimeError(f"ICON-EU download failed for {res['failed']} files.")

    if not skip_lbc_prep:
        pipe = LBCPipeline(data_root=raw_dir, output_dir=lbc_dir)
        try:
            pipe.process_hours(fhours, skip_existing=True, compress=False, minimal_tail=True)
        finally:
            del pipe
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()


def step_coupled_physics(dt, day_of_year, utc_sec, dycore, hdiff, scu, rrtmg, lsm, pbl, mp, st, d_psfc, dcu=None, oml=None, radar_lhn=None, sim_sec=0.0):
    # Integrate slow RRTMG radiative heating inside all 3 RK3 stages & HEVI vertical coupling!
    dycore.step(
        dt=dt,
        hydrometeors=(mp.d_qc, mp.d_qr, mp.d_qi, mp.d_qs, mp.d_qg, mp.d_qh),
        d_rth_phys=rrtmg.d_rthraten,
    )
    d_psfc[:] = cp.maximum(dycore.d_pbase[:TOTAL_2D] + dycore.d_pprime[:TOTAL_2D], 20000.0)

    hdiff.step(
        dt=dt,
        d_u=dycore.d_u,
        d_v=dycore.d_v,
        d_w=dycore.d_w,
        d_theta=dycore.d_theta,
        d_qv=dycore.d_qv,
        d_z3d_w=dycore.d_z3d_w,
        d_msft=dycore.d_msft,
        d_bdy_weights=dycore.d_davies_weights,
        d_tke=pbl.d_tke,
        d_qc=mp.d_qc,
        d_qr=mp.d_qr,
        d_qi=mp.d_qi,
        d_qs=mp.d_qs,
        d_qg=mp.d_qg,
        d_qh=mp.d_qh,
        d_nc=mp.d_nc,
        d_nr=mp.d_nr,
        d_ni=mp.d_ni,
        d_ns=mp.d_ns,
        d_ng=mp.d_ng,
        d_nh=mp.d_nh,
        d_p_base=dycore.d_pbase,
        d_p_prime=dycore.d_pprime,
    )

    # Deep cumulus runs BEFORE shallow cumulus so mutual exclusion (d_deep_active) guarantees
    # zero SCU/DCU double-triggering on the same column while preserving DCU cldfra_cu & rainc_rate.
    if dcu is not None:
        dcu.step(
            dt=dt,
            d_theta=dycore.d_theta,
            d_qv=dycore.d_qv,
            d_u=dycore.d_u,
            d_v=dycore.d_v,
            d_p_base=dycore.d_pbase,
            d_p_prime=dycore.d_pprime,
            d_z3d_w=dycore.d_z3d_w,
            d_qc=mp.d_qc,
            d_qi=mp.d_qi,
            d_nc=mp.d_nc,
            d_ni=mp.d_ni,
            d_hfx=lsm.d_hfx,
            d_bdy_weights=dycore.d_davies_weights,
            d_cldfra_cu=scu.d_cldfra_cu,
            d_rainc=scu.d_rainc,
            d_rainc_rate=scu.d_rainc_rate,
        )

    scu.step(
        dt=dt,
        d_theta=dycore.d_theta,
        d_qv=dycore.d_qv,
        d_p_base=dycore.d_pbase,
        d_p_prime=dycore.d_pprime,
        d_z3d_w=dycore.d_z3d_w,
        d_qc=mp.d_qc,
        d_qi=mp.d_qi,
        d_nc=mp.d_nc,
        d_ni=mp.d_ni,
        d_qr=mp.d_qr,
        d_nr=mp.d_nr,
        d_tke=pbl.d_tke,
        d_pblh=pbl.d_pblh,
        d_hfx=lsm.d_hfx,
        d_qfx=lsm.d_qfx,
        d_fr_land=st["d_fr_land"],
        d_bdy_weights=dycore.d_davies_weights,
        d_deep_active=(dcu.d_cu_active if dcu is not None else None),
    )

    rrtmg.step(
        dt=dt,
        day_of_year=day_of_year,
        utc_sec=utc_sec,
        d_lat=st["d_lat"],
        d_lon=st["d_lon"],
        d_fr_land=st["d_fr_land"],
        d_psfc=d_psfc,
        d_albedo=lsm.d_albedo,
        d_tsk=lsm.d_tsk,
        d_p_base=dycore.d_pbase,
        d_p_prime=dycore.d_pprime,
        d_theta=dycore.d_theta,
        d_qv=dycore.d_qv,
        d_qc=mp.d_qc,
        d_qr=mp.d_qr,
        d_qi=mp.d_qi,
        d_qs=mp.d_qs,
        d_qg=mp.d_qg,
        d_qh=mp.d_qh,
        d_nc=mp.d_nc,
        d_ni=mp.d_ni,
        d_cldfra_cu=scu.d_cldfra_cu,
        d_bdy_weights=dycore.d_davies_weights,
        d_swdown_out=lsm.d_swdown,
        d_lwdown_out=lsm.d_lwdown,
        d_z3d_w=dycore.d_z3d_w,
        d_msft=dycore.d_msft,
        apply_tendency=False,
    )

    z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]
    # apply_tendencies=False here because pbl.step() immediately applies (tau_x, tau_y, hfx, qfx)
    # implicitly across all 59 atmospheric layers (prevents 2x double-counting of surface drag & LH!).
    lsm.step(
        dt=dt,
        d_u=dycore.d_u,
        d_v=dycore.d_v,
        d_th=dycore.d_theta,
        d_th_base=dycore.d_thbase,
        d_qv=dycore.d_qv,
        d_p_prime=dycore.d_pprime,
        d_p_base=dycore.d_pbase,
        d_psfc=d_psfc,
        d_z3d_w=dycore.d_z3d_w,
        d_z0=z0_eff,
        d_fr_land=st["d_fr_land"],
        apply_tendencies=False,
        d_rain_acc=mp.d_rainnc,
        d_rainc_acc=scu.d_rainc,
        d_snow_acc=mp.d_snownc,
        d_graup_acc=mp.d_graupelnc,
        d_hail_acc=mp.d_hailnc,
        d_gsw=rrtmg.d_gsw,
        d_uml=(oml.d_uml if oml is not None else None),
        d_vml=(oml.d_vml if oml is not None else None),
    )
    if oml is not None:
        oml.step(
            dt=dt,
            d_tsk=lsm.d_tsk,
            d_fr_land=st["d_fr_land"],
            d_lat_deg=st["d_lat"],
            d_tau_x=lsm.d_tau_x,
            d_tau_y=lsm.d_tau_y,
            d_hfx=lsm.d_hfx_sfc,
            d_qfx=lsm.d_qfx,
            d_swdown=lsm.d_swdown,
            d_lwdown=lsm.d_lwdown,
            d_albedo=lsm.d_albedo,
            d_gsw=rrtmg.d_gsw,
            d_bdy_weights=dycore.d_davies_weights,
        )

    pbl.step(
        dt=dt,
        d_u=dycore.d_u,
        d_v=dycore.d_v,
        d_th=dycore.d_theta,
        d_qv=dycore.d_qv,
        d_p_prime=dycore.d_pprime,
        d_p_base=dycore.d_pbase,
        d_z3d_w=dycore.d_z3d_w,
        d_tau_x=lsm.d_tau_x,
        d_tau_y=lsm.d_tau_y,
        d_hfx=lsm.d_hfx,
        d_qfx=lsm.d_qfx,
        d_ustar=lsm.d_ustar,
        d_z0=z0_eff,
        d_ch=lsm.d_ch,
        d_cd=lsm.d_cd,
        d_snow_h=lsm.d_snow_h,
        d_qc=mp.d_qc,
        d_qi=mp.d_qi,
        d_nc=mp.d_nc,
        d_ni=mp.d_ni,
        d_lat=st["d_lat"],
        d_w=dycore.d_w,
        d_msft=dycore.d_msft,
        d_f_woody=lsm.d_f_woody,
    )
    # Re-pin outer d=0 boundary & halo cells after PBL mixing (zero interior over-damping)
    dycore.enforce_boundary_guard(dt=dt)

    # Balanced compressible pressure response across Radar LHN + microphysics latent heating (drho == 0)
    dycore.save_diabatic_state()
    if radar_lhn is not None:
        radar_lhn.step(sim_sec=sim_sec, dt=dt, dycore=dycore, mp=mp)
    mp.step(
        dt=dt,
        d_theta=dycore.d_theta,
        d_qv=dycore.d_qv,
        d_p_base=dycore.d_pbase,
        d_p_prime=dycore.d_pprime,
        d_z3d_w=dycore.d_z3d_w,
        d_u=dycore.d_u,
        d_v=dycore.d_v,
        d_w=dycore.d_w,
        d_bdy_weights=dycore.d_davies_weights,
        d_fr_land=st["d_fr_land"],
        d_msft=dycore.d_msft,
        d_t2m=lsm.d_t2m,
        d_rim_lut=dycore.d_rim_lut,
        hydro_rim_lbc=dycore.get_hydro_rim_lbc(),
    )
    dycore.apply_diabatic_pressure_response()


def main():
    parser = argparse.ArgumentParser(description=f"{PROFILE_NAME} Operational Forecast Runner")
    parser.add_argument("--profile", type=str, default=PROFILE, choices=["regional_3km", "regional_9km", "historic", "les400m"], help="Domain profile (default: ce2km)")
    parser.add_argument("--bf16_level", type=int, default=int(os.environ.get("CZNM_BF16_LEVEL", "0")), choices=[0, 1, 2], help="Mixed-precision BF16 storage level: 0=FP32, 1=aux/tendencies, 2=+12M hydrometeors")
    _is_eu_prof = PROFILE in ("eu12km", "eu9km")
    _is_global_nest_prof = PROFILE in ("eu12km", "eu9km", "us9km")
    default_lbc_src = "global_nest" if _is_global_nest_prof else ("eu12km_nest" if PROFILE == "ce3km" else "icon_eu")
    parser.add_argument("--lbc_source", type=str, default=default_lbc_src, choices=["icon_eu", "global_nest", "eu12km_nest"], help="Boundary source: icon_eu (ce2km), global_nest (eu9km/eu12km/us9km), or eu12km_nest (ce3km)")
    default_hours = 168 if _is_global_nest_prof else (72 if PROFILE == "ce3km" else 24)
    parser.add_argument("--hours", type=int, default=default_hours, help=f"Forecast length in hours (1..{MAX_HOURS_DEFAULT})")
    parser.add_argument("--date", type=str, default=None, help="Cycle date YYYYMMDD (default: auto-detect latest)")
    parser.add_argument("--init", type=str, default=None, choices=["00", "03", "06", "09", "12", "15", "18", "21"], help="Init UTC hour")
    parser.add_argument("--dt", type=float, default=DT_DEFAULT, help=f"Initial/fixed dynamics+physics time step in seconds (default: {DT_DEFAULT})")
    parser.add_argument("--fixed_dt", action="store_true", help="Disable CFL-driven adaptive time stepping (use constant --dt)")
    parser.add_argument("--dt_min", type=float, default=DT_MIN_DEFAULT, help=f"Minimum adaptive time step [s] (default: {DT_MIN_DEFAULT})")
    parser.add_argument("--dt_max", type=float, default=DT_MAX_DEFAULT, help=f"Maximum adaptive time step [s] (default: {DT_MAX_DEFAULT})")
    parser.add_argument("--target_cfl", type=float, default=0.80, help="Target advective CFL for adaptive time step (default: 0.80)")
    parser.add_argument("--radt", type=float, default=(600.0 if _is_global_nest_prof else 300.0), help="RRTMG radiation update interval [s]")
    parser.add_argument("--topo_rad", dest="topo_rad", action="store_true", default=None, help="Enable 3D topographic radiation (default: ON for dx <= 3000 m)")
    parser.add_argument("--no_topo_rad", "--no-topo-rad", dest="topo_rad", action="store_false", help="Disable 3D topographic radiation")
    parser.add_argument("--out_interval_min", type=int, default=OUT_INTERVAL_MIN_DEFAULT, help=f"NetCDF output cadence in minutes (default: {OUT_INTERVAL_MIN_DEFAULT})")
    parser.add_argument("--lbc_dir", type=str, default=None, help="Processed .npz LBC/IC directory")
    parser.add_argument("--raw_dir", type=str, default=None, help="Raw ICON-EU GRIB2 cache directory")
    parser.add_argument("--out_dir", type=str, default=None, help=f"Output NetCDF directory (default: {OUTPUT_DIR_DEFAULT})")
    parser.add_argument("--out_name", type=str, default=None, help="Custom output NetCDF filename")
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads (default: 16)")
    parser.add_argument("--source", type=str, default="auto", choices=["auto", "dwd", "sourcecoop"], help="ICON-EU source: auto (live DWD with Source Coop historical fallback), dwd, or sourcecoop")
    parser.add_argument("--skip_download", action="store_true", help="Use existing raw GRIB2 files")
    parser.add_argument("--skip_lbc_prep", action="store_true", help="Use existing lbc_t*.npz files directly")
    parser.add_argument("--no_compress", action="store_true", help="Disable lossless NetCDF zlib+shuffle compression (~2.9x larger files, faster I/O)")
    parser.add_argument("--compact", action="store_true", help="Write compact ~39-variable WRFWEB/wrf-python subset (~35%% smaller files; default writes full 62 diagnostics)")
    parser.add_argument("--da", action="store_true", help="Run Pan-European GPU 3DVar assimilation (SYNOP/METAR + Ships/Buoys + Radiosondes [+ Radar on ce2km]) on t=0 IC")
    parser.add_argument("--da_radar", action="store_true", help="Include radar pseudo-RH observations in GPU 3DVar (default ON for ce2km, OFF for eu12km)")
    parser.add_argument("--da_no_radar", action="store_true", help="Exclude radar pseudo-RH observations from GPU 3DVar")
    parser.add_argument("--da_no_sondes", action="store_true", help="Exclude radiosonde profiles from GPU 3DVar")
    parser.add_argument("--da_no_stations", action="store_true", help="Exclude SYNOP/METAR surface stations from GPU 3DVar")
    parser.add_argument("--da_no_ships", action="store_true", help="Exclude DWD marine SHIP/BUOY observations from GPU 3DVar")
    parser.add_argument("--da_max_iter", type=int, default=30, help="Maximum Conjugate Gradient iterations for GPU 3DVar (default: 30)")
    parser.add_argument("--isftcflx", type=int, default=1, choices=[0, 1, 2], help="Ocean TC surface flux option: 0=Charnock, 1=Donelan+Garratt+DissipativeHeat (WRF isftcflx=1, default), 2=Donelan+Garratt")
    parser.add_argument("--ocean_physics", dest="ocean_physics", action="store_true", default=True, help="Enable 1D Pollard-Rhines-Thompson Ocean Mixed Layer (OML) model over water (default: ON)")
    parser.add_argument("--no_ocean_physics", dest="ocean_physics", action="store_false", help="Disable 1D OML ocean model (use static/LBC SST)")
    parser.add_argument("--oml_hml0", type=float, default=0.0, help="Fixed initial ocean MLD [m] (0 = auto seasonal/latitude 25-70 m)")
    parser.add_argument("--oml_gamma", type=float, default=0.14, help="Ocean deep-water thermocline lapse rate [K/m] (default: 0.14)")
    parser.add_argument("--wrfweb", action="store_true", help="Export finished NetCDF to WRFWEB via GPU build_run_gpu.py (skipped if inline live WRFWEB already ran)")
    parser.add_argument("--wrfweb_inline", dest="wrfweb_inline", action="store_true", default=True, help="Stream live WebGL WRFWEB outputs + Skew-T soundings directly from GPU VRAM on every save (default: ON)")
    parser.add_argument("--no_wrfweb", "--no-wrfweb", dest="wrfweb_inline", action="store_false", help="Disable automatic live inline WRFWEB upload during forecast")
    parser.add_argument("--wrfweb_snd_stride", type=int, default=0, help="Sounding grid stride for --wrfweb_inline (0 = auto: <=4 km for 2 km, <=2 km for LES, 1x for >=3 km)")
    parser.add_argument("--wrfweb_script", type=str, default=default_wrfweb_script(), help="Path to WRFWEB builder script (default: build_run_gpu.py)")
    parser.add_argument("--delete_nc_after_export", action="store_true", help="Delete the large output NetCDF automatically once --verify and --wrfweb both succeed")
    parser.add_argument("--verify", action="store_true", help="Run post-forecast verification (EU-12km vs ECMWF/ICON-Global, or CE-3km vs ICON-EU/METAR/ECMWF/ICON-Global)")
    parser.add_argument("--nest_ce3km", action="store_true", help="Dump 1-hourly LBCs from EU-12km and auto-launch offline CE-3km (700x600x70) nest")
    parser.add_argument("--nest_ce3km_hours", type=int, default=72, help="Offline CE-3km nest duration in hours (default: 72)")
    parser.add_argument("--nest_ce3km_lbc_hours", type=int, default=1, help="LBC keyframe cadence dumped by EU-12km for CE-3km in hours (default: 1)")
    parser.add_argument("--nest_ce3km_out_interval_min", type=int, default=30, help="CE-3km NetCDF output cadence in minutes (default: 30)")
    parser.add_argument("--nest_ce3km_lbc_dir", type=str, default=None, help=r"LBC directory for CE-3km (default: <lbc_root>/nest/<date>_<init>Z)")
    parser.add_argument("--nest_ce3km_out_dir", type=str, default=default_ce3km_out_dir(), help=f"Output directory for CE-3km NetCDF (default: {default_ce3km_out_dir()})")
    parser.add_argument("--nest_ce3km_da", action="store_true", help="Enable storm-scale GPU 3DVar (with radar) on child CE-3km IC")
    parser.add_argument("--nest_ce3km_wrfweb", action="store_true", help="Automatically export finished CE-3km NetCDF to WRFWEB")
    parser.add_argument("--nest_ce3km_verify", action="store_true", help="Run mesoscale verification (verify_ce3km.py) on finished CE-3km NetCDF")
    parser.add_argument("--nest_ce3km_lbc_only", action="store_true", help="Dump CE-3km LBC keyframes during EU-12km without auto-launching CE-3km")
    args = parser.parse_args()

    if args.lbc_source in ("global_nest", "eu12km_nest"):
        date_str = args.date or datetime.utcnow().strftime("%Y%m%d")
        init_str = args.init or "00"
        start_dt = datetime.strptime(f"{date_str}{init_str}", "%Y%m%d%H")
        hours = max(1, min(int(args.hours), MAX_HOURS_DEFAULT))
        raw_dir = Path(args.raw_dir) if args.raw_dir else Path(LBC_DIR_DEFAULT)
        lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (Path(LBC_DIR_DEFAULT) / f"{date_str}_{init_str}Z")
        lbc_files = sorted(
            lbc_dir.glob("lbc_t*.npz"),
            key=lambda p: int(re.search(r"lbc_t(\d+)", p.stem).group(1)),
        )
        if not lbc_files:
            raise FileNotFoundError(f"No Global nest LBC files (lbc_t*.npz) found in {lbc_dir}")
        fhours = [int(re.search(r"lbc_t(\d+)", p.stem).group(1)) for p in lbc_files]
        if fhours[-1] < hours:
            print(f"  [Warning] Latest LBC frame is +{fhours[-1]}h; clamping forecast duration from {hours}h -> {fhours[-1]}h.")
            hours = max(1, fhours[-1])
    else:
        if args.date and args.init:
            date_str, init_str = args.date, args.init
        else:
            lat_date, lat_init = auto_detect_latest_run(ICON_ROOT_DEFAULT)
            date_str = args.date or lat_date
            init_str = args.init or lat_init

        start_dt = datetime.strptime(f"{date_str}{init_str}", "%Y%m%d%H")
        hours = max(1, min(int(args.hours), MAX_HOURS_DEFAULT))
        fhours = build_icon_eu_hours(hours)

        raw_dir = Path(args.raw_dir) if args.raw_dir else (Path(ICON_RAW_DIR_DEFAULT) / f"{date_str}_{init_str}Z")
        lbc_dir = Path(args.lbc_dir) if args.lbc_dir else (Path(LBC_DIR_DEFAULT) / f"{date_str}_{init_str}Z")

    out_dir = Path(args.out_dir) if args.out_dir else Path(OUTPUT_DIR_DEFAULT)
    out_dir.mkdir(parents=True, exist_ok=True)
    default_prefix = f"cznmout_{PROFILE}" if PROFILE in ("eu12km", "eu9km", "us9km", "ce3km") else "wrfout_d01"
    out_name = args.out_name or f"{default_prefix}_{start_dt.strftime('%Y-%m-%d_%H_%M_%S')}"
    out_path = out_dir / out_name

    use_adaptive = not args.fixed_dt
    dt_mode_str = (
        f"adaptive [{args.dt_min:.1f}..{args.dt_max:.1f}s, CFL<={args.target_cfl:.2f}]"
        if use_adaptive else f"fixed {args.dt:.1f}s"
    )
    print("=" * 84)
    print(f" {PROFILE_NAME} - {hours}h Coupled GPU Forecast ({NX}x{NY}x{NZ})")
    print(f" Cycle: {start_dt.strftime('%Y-%m-%d %H:00 UTC')} | Source: {args.lbc_source} | LBCs: {len(fhours)} frames ({fhours[0]}..{fhours[-1]}h)")
    print(f" LBC: {lbc_dir} | DeepCumulus: {'ON' if USE_DEEP_CUMULUS else 'OFF'}")
    print(f" Out: {out_path} (every {args.out_interval_min} min, dt={dt_mode_str})")
    print("=" * 84)

    if args.lbc_source not in ("global_nest", "eu12km_nest"):
        prepare_boundaries(
            date_str, init_str, fhours, raw_dir, lbc_dir,
            workers=args.workers,
            skip_download=args.skip_download,
            skip_lbc_prep=args.skip_lbc_prep,
            icon_source=args.source,
        )
        lbc_files = [lbc_dir / f"lbc_t{fh:03d}.npz" for fh in fhours]

    static_path = ROOT / "data" / "static" / STATIC_FILENAME
    dycore = DycoreEngine(dt=args.dt, dtau=DTAU_DEFAULT)
    ingestor = dycore.load_time_varying_boundaries(lbc_files, prefetch=True)

    stream = None
    try:
        st = load_static_fields(static_path)
        with np.load(lbc_files[0]) as lbc0:
            d_psfc = cp.asarray(lbc0["ps"].reshape(TOTAL_2D), dtype=cp.float32)
            d_tg0 = cp.asarray(lbc0["tg"].reshape(TOTAL_2D), dtype=cp.float32)
            d_t2m0 = cp.asarray(lbc0["t2m"].reshape(TOTAL_2D), dtype=cp.float32)

        da_res = None
        radar_dbz_2d = None
        radar_lhn = None
        if args.da:
            print(f"\n[DA] Running Pan-European Observation Ingestion + GPU 3DVar ({PROFILE})...")
            use_radar_eff = (args.da_radar and not args.da_no_radar) if _is_global_nest_prof else (not args.da_no_radar)
            obs_ingestor = PanEuropeanObsIngestor()
            obs_bundle = obs_ingestor.collect(
                start_dt,
                use_stations=(not args.da_no_stations),
                use_sondes=(not args.da_no_sondes),
                use_radar=use_radar_eff,
                use_ships=(not args.da_no_ships),
            )
            radar_dbz_2d = obs_bundle.radar_dbz_2d
            var3d = GPU3DVarEngine(
                dycore.vcoord.p_ref_layers,
                st["d_zs"],
                d_lat=st["d_lat"],
                d_msft=dycore.d_msft,
            )
            da_radar_stride = 3 if (2500.0 <= float(DX) < 8000.0) else 4
            da_res = var3d.assimilate(
                dycore,
                obs_bundle,
                max_iter=args.da_max_iter,
                radar_stride=da_radar_stride,
                d_t2m_bg=d_t2m0,
            )
            del var3d, obs_bundle, obs_ingestor
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()

        ws = dycore.get_physics_workspace()
        lsm = LSMEngine(isftcflx=int(args.isftcflx))
        oml = OceanOMLEngine(hml0=float(args.oml_hml0), gamma=float(args.oml_gamma)) if args.ocean_physics else None
        pbl = PBLEngine(workspace=ws)
        mp = Microphysics2MEngine(workspace=ws)
        rrtmg = RRTMGEngine(radt=args.radt, enable_diurnal=True, aerosol_tau550=0.07)
        use_topo_rad = bool(USE_TOPO_RAD if args.topo_rad is None else args.topo_rad)
        if use_topo_rad:
            rrtmg.set_terrain(st["d_zs"], d_msft=dycore.d_msft)
        hdiff = HorizontalDiffusionEngine(cs_smag=0.20, workspace=ws)
        scu = ShallowCumulusEngine()
        dcu = DeepCumulusEngine() if USE_DEEP_CUMULUS else None

        if args.da:
            # Phase 5: Extrapolate mass-layer-0 pressure back down to z_sfc so d_psfc stays at exact terrain level
            p_m0 = cp.maximum(dycore.d_pbase[:TOTAL_2D] + dycore.d_pprime[:TOTAL_2D], cp.float32(20000.0))
            t_m0 = dycore.d_theta[:TOTAL_2D] * cp.power(p_m0 / cp.float32(100000.0), cp.float32(0.28571429))
            tv_m0 = cp.maximum(t_m0 * (cp.float32(1.0) + cp.float32(0.608) * cp.maximum(dycore.d_qv[:TOTAL_2D], cp.float32(0.0))), cp.float32(180.0))
            dz_half = cp.float32(0.5) * cp.maximum(dycore.d_z3d_w[TOTAL_2D : 2 * TOTAL_2D] - dycore.d_z3d_w[:TOTAL_2D], cp.float32(0.0))
            d_psfc[:] = cp.maximum(p_m0 * cp.exp(cp.float32(9.80616 / 287.04) * dz_half / tv_m0), cp.float32(20000.0))
        cp.get_default_pinned_memory_pool().free_all_blocks()

        doy_0 = float(start_dt.timetuple().tm_yday)
        utc_0 = float(start_dt.hour) * 3600.0
        lsm.initialize_from_lbc(lbc_files[0], fr_land=st["d_fr_land"], zs=st["d_zs"], day_of_year=doy_0)
        if oml is not None:
            oml.initialize(
                d_tsk_init=lsm.d_tsk,
                d_fr_land=st["d_fr_land"],
                d_lat_deg=st["d_lat"],
                day_of_year=doy_0,
                d_lon_deg=st["d_lon"],
                d_bathy_h=st.get("d_bathy_h"),
            )
        if da_res is not None and da_res.get("dt_sfc_2d") is not None:
            dt_sfc = da_res["dt_sfc_2d"]
            is_land = st["d_fr_land"] >= 0.5
            # DA10: Cap T_skin <= 273.15 K on snowpack & re-partition soil liquid/ice after T_soil DA update
            has_snow = is_land & (lsm.d_snow_we > cp.float32(0.05))
            tsk_new = cp.clip(lsm.d_tsk + dt_sfc, 220.0, 330.0)
            tsk_new = cp.where(has_snow, cp.minimum(tsk_new, cp.float32(273.15)), tsk_new)
            lsm.d_tsk[:] = cp.where(is_land, tsk_new, lsm.d_tsk)

            for k_so, w_so in ((0, 0.70), (1, 0.30)):
                k_off = k_so * TOTAL_2D
                sl_k = slice(k_off, k_off + TOTAL_2D)
                t_k = cp.where(is_land, cp.clip(lsm.d_soil_t[sl_k] + cp.float32(w_so) * dt_sfc, 220.0, 330.0), lsm.d_soil_t[sl_k])
                lsm.d_soil_t[sl_k] = t_k
                sm_tot = lsm.d_soil_m[sl_k] + lsm.d_soil_ice[sl_k]
                is_frz = is_land & (t_k < cp.float32(273.15))
                subz = cp.maximum(cp.float32(273.15) - t_k, cp.float32(0.0))
                psi_t = (cp.float32(3.34e5) * subz) / (cp.float32(9.80616) * cp.maximum(t_k, cp.float32(180.0)))
                th_lmax = lsm.d_th_sat * cp.power(cp.maximum(psi_t / lsm.d_psi_sat, cp.float32(1.0)), cp.float32(-1.0) / lsm.d_b_exp)
                th_lmax = cp.clip(th_lmax, cp.minimum(lsm.d_th_wilt, sm_tot), sm_tot)
                lsm.d_soil_m[sl_k] = cp.where(is_frz, th_lmax, sm_tot)
                lsm.d_soil_ice[sl_k] = cp.where(is_frz, cp.maximum(sm_tot - th_lmax, cp.float32(0.0)), cp.float32(0.0))
            da_res["dt_sfc_2d"] = None
        mp.initialize_microphysics_state(
            qv=dycore.d_qv,
            theta=dycore.d_theta,
            p_base=dycore.d_pbase,
            p_prime=dycore.d_pprime,
            d_bdy_weights=dycore.d_davies_weights,
            d_fr_land=st["d_fr_land"],
            lbc0_path=lbc_files[0],
        )
        if radar_dbz_2d is not None and float(DX) <= 3500.0:
            mp.warmstart_from_radar(
                radar_dbz_2d=radar_dbz_2d,
                d_theta=dycore.d_theta,
                d_qv=dycore.d_qv,
                d_p_base=dycore.d_pbase,
                d_p_prime=dycore.d_pprime,
                d_z3d_w=dycore.d_z3d_w,
                d_bdy_weights=dycore.d_davies_weights,
                d_fr_land=st["d_fr_land"],
            )
            # Phase 5: Unified fused CUDA Radar LHN (blindspot-safe additive mode, steering-wind
            # advected, coupled inside dycore.save_diabatic_state / apply_diabatic_pressure_response)
            radar_lhn = RadarLHNEngine(
                window_sec=1800.0,
                enable_clear_air_suppression=False,
                advect_interval_sec=60.0,
            )
            if not radar_lhn.set_observed_radar(radar_dbz_2d):
                radar_lhn = None
            else:
                print(
                    f"  [Radar LHN] Armed unified CUDA LHN (30 min steering-advected window, additive): "
                    f"{radar_lhn.n_echo_cells} echo cells (>=20 dBZ)",
                    flush=True,
                )
            radar_dbz_2d = None
        z0_eff = lsm.d_z0 if lsm.d_z0 is not None else st["d_z0"]

        rrtmg.update(
            day_of_year=doy_0,
            utc_sec=utc_0,
            d_lat=st["d_lat"],
            d_lon=st["d_lon"],
            d_fr_land=st["d_fr_land"],
            d_psfc=d_psfc,
            d_albedo=lsm.d_albedo,
            d_tsk=lsm.d_tsk,
            d_p_base=dycore.d_pbase,
            d_p_prime=dycore.d_pprime,
            d_theta=dycore.d_theta,
            d_qv=dycore.d_qv,
            d_qc=mp.d_qc,
            d_qr=mp.d_qr,
            d_qi=mp.d_qi,
            d_qs=mp.d_qs,
            d_qg=mp.d_qg,
            d_qh=mp.d_qh,
            d_nc=mp.d_nc,
            d_ni=mp.d_ni,
            d_cldfra_cu=scu.d_cldfra_cu,
            d_bdy_weights=dycore.d_davies_weights,
            d_swdown_out=lsm.d_swdown,
            d_lwdown_out=lsm.d_lwdown,
        )
        lsm.step(
            dt=args.dt,
            d_u=dycore.d_u, d_v=dycore.d_v, d_th=dycore.d_theta, d_th_base=dycore.d_thbase,
            d_qv=dycore.d_qv, d_p_prime=dycore.d_pprime, d_p_base=dycore.d_pbase, d_psfc=d_psfc,
            d_z3d_w=dycore.d_z3d_w, d_z0=z0_eff, d_fr_land=st["d_fr_land"],
            apply_tendencies=False,
            d_gsw=rrtmg.d_gsw,
        )
        pbl.initialize_tke_state(ustar=lsm.d_ustar, hfx=lsm.d_hfx, z3d_w=dycore.d_z3d_w, theta=dycore.d_theta)
        # Release temporary 3D CuPy arrays from microphysics/init expressions (~1.9 GB on ce3km, ~2.1 GB on ce2km)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

        static_nc = {
            "lat": st["d_lat"],
            "lon": st["d_lon"],
            "zs": st["d_zs"],
            "landmask": (st["d_fr_land"] >= 0.5).astype(cp.float32),
            "lu_index": st.get("lu_index"),
            "soil_type": st.get("soil_type"),
            "mapfac": dycore.d_msft,
            "z_3d_w": dycore.d_z3d_w,
            "p_base": dycore.d_pbase,
        }
        writer = WRFNetCDFWriter()
        stream = writer.open_stream(
            str(out_path),
            start_date=start_dt.strftime("%Y-%m-%d_%H:%M:%S"),
            static_data=static_nc,
            compress=(not args.no_compress),
            compact=args.compact,
        )
        stream.append_engines(
            start_dt.strftime("%Y-%m-%d_%H:%M:%S"),
            dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=scu,
        )

        inline_wrfweb = None
        inline_wrfweb_ran = False
        if args.wrfweb_inline:
            wrfweb_dir = Path(args.wrfweb_script).resolve().parent
            if (wrfweb_dir / "wrfweb_inline.py").exists():
                if str(wrfweb_dir) not in sys.path:
                    sys.path.insert(0, str(wrfweb_dir))
                from wrfweb_inline import InlineWRFWEBExporter
                inline_wrfweb = InlineWRFWEBExporter(
                    profile=PROFILE,
                    init_dt=start_dt,
                    xlat=stream.lat,
                    xlon=stream.lon,
                    hgt=stream.zs,
                    cosa=stream.cosalpha,
                    sina=stream.sinalpha,
                    dx_m=float(DX),
                    truelat1=float(TRUELAT1),
                    truelat2=float(TRUELAT2),
                    stand_lon=float(STAND_LON),
                    nz_mass=NZ - 1,
                    halo=HALO,
                    snd_stride=int(args.wrfweb_snd_stride),
                    domain_key=("us9km" if PROFILE == "us9km" else None),
                    model_label=("CZ-NM EU9km" if PROFILE == "eu9km" else ("CZ-NM US9km" if PROFILE == "us9km" else None)),
                )
                inline_wrfweb.record_init_step(start_dt, mp, shallow_cu=scu)
                inline_wrfweb_ran = True
            else:
                print(f"  [WRFWEB Inline] Skipped: wrfweb_inline.py not found in {wrfweb_dir}", flush=True)

        # Optional offline 1-way EU-12km -> CE-3km nest LBC bridge
        ce3_bridge = None
        ce3_lbc_dir_eff = None
        ce3_max_hours = min(int(args.nest_ce3km_hours), hours)
        ce3_lbc_cadence_h = max(1, int(args.nest_ce3km_lbc_hours))
        ce3_next_lbc_h = ce3_lbc_cadence_h
        if args.nest_ce3km and _is_eu_prof:
            from src.eu_nest_bridge import EUNestLBCBridge
            ce3_lbc_dir_eff = Path(args.nest_ce3km_lbc_dir) if args.nest_ce3km_lbc_dir else (default_lbc_root() / "ce3km" / f"{date_str}_{init_str}Z")
            ce3_bridge = EUNestLBCBridge(lbc_out_dir=ce3_lbc_dir_eff, child_profile="ce3km")
            dt_lbc0 = ce3_bridge.dump_frame(0, dycore, lsm, st["d_zs"], mp=mp, d_frland_parent=st["d_fr_land"])
            print(f"  [Offline Nest CE-3km] Saved lbc_t000.npz ({dt_lbc0:.2f}s)")

        total_sec = float(hours) * 3600.0
        out_interval_sec = float(args.out_interval_min) * 60.0
        next_out_sec = min(out_interval_sec, total_sec)

        t_run_0 = time.perf_counter()
        io_sec = 0.0
        rollover_cnt = 0
        step = 0
        sim_sec = 0.0
        dt_curr = float(np.clip(args.dt, args.dt_min, args.dt_max)) if use_adaptive else float(args.dt)
        last_cfl = 0.0
        dt_sum = 0.0
        last_log_step = 0
        last_log_compute = 0.0

        while sim_sec < total_sec - 1.0e-4:
            # Periodically re-evaluate 3D advective CFL (cfl_h + cfl_v) every 2 steps
            if use_adaptive and (step == 0 or step % 2 == 0):
                cfl_info = dycore.compute_max_cfl(dt=1.0)
                cfl_per_sec = max(cfl_info["cfl_max"], 1.0e-6)
                dt_target = args.target_cfl / cfl_per_sec
                dt_target = float(np.clip(dt_target, args.dt_min, args.dt_max))
                if dt_target < dt_curr:
                    # Drop immediately to guarantee CFL safety
                    dt_curr = dt_target
                else:
                    # Ramp up gently (max +10% per check) to prevent acoustic/physics shock
                    dt_curr = min(dt_target, dt_curr * 1.10)
                last_cfl = cfl_per_sec * dt_curr

            # Snap cleanly onto the exact scheduled output frame timestamp
            rem_to_out = next_out_sec - sim_sec
            if rem_to_out <= dt_curr + 1.0e-4:
                dt_step = max(rem_to_out, 0.25)
                hit_output = True
            else:
                # Avoid tiny trailing sliver step (< 0.5*dt_min) right before output
                if rem_to_out - dt_curr < 0.5 * args.dt_min:
                    dt_step = 0.5 * rem_to_out
                else:
                    dt_step = dt_curr
                hit_output = False

            step += 1
            if hit_output:
                sim_sec_next = next_out_sec
                dt_step = max(sim_sec_next - sim_sec, 0.25)
                sim_sec = sim_sec_next
            else:
                sim_sec_next = min(sim_sec + dt_step, total_sec)
                dt_step = sim_sec_next - sim_sec
                sim_sec = sim_sec_next
            dt_sum += dt_step

            lbc_info = dycore.update_boundaries(
                sim_sec,
                d_tsk=lsm.d_tsk,
                d_fr_land=st["d_fr_land"],
                update_ocean_sst=(oml is None),
            )
            if lbc_info["rolled_over"]:
                rollover_cnt += 1
                print(f"  [LBC Rollover #{rollover_cnt}] step={step} t={sim_sec/3600:.2f}h bracket=[{lbc_info['t_prev']/3600:.1f}->{lbc_info['t_next']/3600:.1f}h]")

            valid_dt = start_dt + timedelta(seconds=sim_sec)
            doy_now = float(valid_dt.timetuple().tm_yday)
            utc_now = valid_dt.hour * 3600.0 + valid_dt.minute * 60.0 + valid_dt.second
            step_coupled_physics(
                dt_step, doy_now, utc_now, dycore, hdiff, scu, rrtmg, lsm, pbl, mp, st, d_psfc,
                dcu=dcu, oml=oml, radar_lhn=radar_lhn, sim_sec=sim_sec,
            )

            if hit_output or sim_sec >= total_sec - 1.0e-4:
                for arr_nm, arr in (("theta", dycore.d_theta), ("qv", dycore.d_qv), ("w", dycore.d_w), ("tsk", lsm.d_tsk)):
                    bad = int(cp.sum(~cp.isfinite(arr)))
                    if bad > 0:
                        raise FloatingPointError(f"Non-finite values in {arr_nm} at step {step}: {bad}")

                t_io0 = time.perf_counter()
                stream.append_engines(
                    valid_dt.strftime("%Y-%m-%d_%H:%M:%S"),
                    dycore, lsm, pbl, mp, rrtmg, d_psfc, shallow_cu=scu,
                )
                if inline_wrfweb is not None:
                    inline_wrfweb.export_step(valid_dt, dycore, lsm, mp, rrtmg, d_psfc, shallow_cu=scu)
                mp.reset_interval_max()
                dycore.reset_interval_max()
                io_sec += time.perf_counter() - t_io0

                cfl_now = dycore.compute_max_cfl(dt=dt_curr)
                last_cfl = cfl_now["cfl_max"]
                wmax = cfl_now["w_max"]
                dbzmax = float(cp.max(mp.d_dbz_comp))
                rainmax = float(cp.max(mp.d_rainnc + scu.d_rainc))
                snowmax = float(cp.max(mp.d_snownc))
                elapsed = time.perf_counter() - t_run_0
                compute_now = max(elapsed - io_sec, 1e-6)
                rt_x = sim_sec / compute_now
                d_steps = max(step - last_log_step, 1)
                d_comp = max(compute_now - last_log_compute, 1e-6)
                sps = d_steps / d_comp
                ms_per_step = (d_comp / d_steps) * 1000.0
                last_log_step = step
                last_log_compute = compute_now
                print(
                    f"  +{sim_sec/3600:5.2f}h ({valid_dt.strftime('%Y-%m-%d %H:%M')}) | "
                    f"dt={dt_curr:4.1f}s CFL={last_cfl:4.2f} | "
                    f"{sps:4.2f} steps/s ({ms_per_step:5.1f} ms/step) | "
                    f"Wmax={wmax:5.2f} | dBZmax={dbzmax:5.1f} | Rain={rainmax:5.2f}mm | Snow={snowmax:4.2f}mm | "
                    f"RT={rt_x:5.1f}x"
                )
                if ce3_bridge is not None and ce3_next_lbc_h <= ce3_max_hours:
                    if sim_sec + 1.0 >= ce3_next_lbc_h * 3600.0:
                        fh_dump = int(round(sim_sec / 3600.0))
                        dt_lbc = ce3_bridge.dump_frame(fh_dump, dycore, lsm, st["d_zs"], mp=mp, d_frland_parent=st["d_fr_land"])
                        print(f"  [Offline Nest CE-3km] Saved lbc_t{fh_dump:03d}.npz ({dt_lbc:.2f}s)")
                        ce3_next_lbc_h = fh_dump + ce3_lbc_cadence_h
                next_out_sec = min(next_out_sec + out_interval_sec, total_sec)

        total_wall = time.perf_counter() - t_run_0
        total_compute = max(total_wall - io_sec, 1e-6)
        dt_mean = dt_sum / max(step, 1)
        mean_sps = step / total_compute
        mean_ms = (total_compute / max(step, 1)) * 1000.0
        print("=" * 84)
        print(f" FORECAST COMPLETE: {out_path}")
        print(
            f" Wall: {total_wall:.1f}s (Compute={total_compute:.1f}s -> {total_sec/total_compute:.2f}x RT, "
            f"Steps={step}, {mean_sps:.2f} steps/s, {mean_ms:.1f} ms/step, MeanDT={dt_mean:.2f}s, "
            f"SSD I/O={io_sec:.1f}s, Rollovers={rollover_cnt})"
        )
        print("=" * 84)
    finally:
        if "inline_wrfweb" in locals() and inline_wrfweb is not None:
            inline_wrfweb.finalize()
        if stream is not None:
            stream.close()
        ingestor.close()
        if "ce3_bridge" in locals() and ce3_bridge is not None:
            ce3_exported_cnt = len(ce3_bridge.exported_hours)
            ce3_bridge.close()
        else:
            ce3_exported_cnt = 0

    # Release ALL GPU state, physics, I/O, bridge, and inline-WRFWEB buffers BEFORE post-processing
    # (verify / wrfweb / child CE-3km nest) so child GPU processes get the full 12 GB VRAM cleanly.
    dycore = lsm = oml = pbl = mp = rrtmg = hdiff = scu = dcu = None
    st = static_nc = stream = writer = ingestor = inline_wrfweb = ce3_bridge = None
    d_psfc = d_tg0 = d_t2m0 = z0_eff = ws = da_res = radar_dbz_2d = None
    dt_sfc = is_land = has_snow = tsk_new = t_k = sm_tot = is_frz = subz = psi_t = th_lmax = None
    cp.cuda.Stream.null.synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass

    verify_ok = True
    if args.verify and PROFILE in ("eu12km", "eu9km", "ce3km"):
        verify_script = Path(__file__).resolve().parent / "tools" / ("verify_eu12km.py" if _is_eu_prof else "verify_ce3km.py")
        if verify_script.exists():
            print(f"\n[Verify] Running {PROFILE.upper()} validation ({verify_script.name})...")
            vcmd = [sys.executable, "-u", str(verify_script), "--forecast_nc", str(out_path)]
            if _is_eu_prof:
                vcmd += ["--ref", "both"]
            vproc = subprocess.run(vcmd, check=False)
            verify_ok = (vproc.returncode == 0)
        else:
            print(f"\n[Verify] Skipped: script not found at {verify_script}")

    wrfweb_ok = True
    if args.wrfweb and not inline_wrfweb_ran:
        wrfweb_script = Path(args.wrfweb_script)
        if wrfweb_script.exists():
            wrfweb_mode = "cznm-us9km" if PROFILE == "us9km" else ("cznm-eu12km" if _is_eu_prof else "cznm-regional")
            print(f"\n[WRFWEB] Exporting {out_path} via {wrfweb_script} (--mode {wrfweb_mode})...")
            cmd = [sys.executable, "-u", str(wrfweb_script), "--file", str(out_path), "--mode", wrfweb_mode, "--yes"]
            if PROFILE in ("eu12km", "eu9km", "ce3km") and wrfweb_script.name == "build_run_gpu.py":
                cmd += ["--regions", "all"]
            wproc = subprocess.run(cmd, check=False)
            wrfweb_ok = (wproc.returncode == 0)
        else:
            print(f"\n[WRFWEB] Skipped: script not found at {wrfweb_script}")

    if args.delete_nc_after_export and verify_ok and wrfweb_ok and out_path.exists():
        try:
            sz_gb = out_path.stat().st_size / (1024.0 ** 3)
            out_path.unlink()
            print(f"\n[Cleanup] Deleted {out_path} ({sz_gb:.2f} GB) after successful post-processing.")
        except Exception as e:
            print(f"\n[Cleanup] Warning: failed to delete {out_path}: {e}")

    if args.nest_ce3km and _is_eu_prof and (not args.nest_ce3km_lbc_only) and ce3_exported_cnt >= 2:
        from src.eu_nest_bridge import launch_ce3km_nest
        rc_ce3 = launch_ce3km_nest(
            lbc_dir=ce3_lbc_dir_eff,
            date_str=date_str,
            init_str=init_str,
            hours=ce3_max_hours,
            out_interval_min=args.nest_ce3km_out_interval_min,
            out_dir=args.nest_ce3km_out_dir,
            wrfweb=args.nest_ce3km_wrfweb,
            compact=args.compact,
            da=args.nest_ce3km_da,
            verify=args.nest_ce3km_verify,
            delete_nc=args.delete_nc_after_export,
        )
        if rc_ce3 != 0:
            print(f"  [Warning] Offline CE-3km nest exited with code {rc_ce3}.")


if __name__ == "__main__":
    main()
