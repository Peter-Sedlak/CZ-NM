"""
CZ-NM 3D Master Seasonal Simulation Driver (run_3d_seasonal.py)
A GPU-Native Global Atmospheric Model for Sub-Seasonal to Seasonal Predictions (S2S: 30 to 360 Days).

Coupled Architecture (C160 L90 Hybrid Coordinates):
1. Cubed-Sphere C160 Dynamical Core (dycore_hydro.cu):
   - 3-stage Runge-Kutta (RK3) time integration.
   - 3rd-order Upwind (UP3) horizontal and vertical advection for momentum (u, v) and tracers (qv, qc, theta).
   - Simmons & Burridge (1981) log-layer geopotential & metric hybrid Pressure Gradient Force (PGF).
   - 4th-order biharmonic hyperdiffusion (-nu4 * nabla^4) and stratospheric sponge layer.
   - Global dry mass fixer: enforces machine-precision dry air conservation (|dM| <= 1e-6%).
2. Planetary Boundary Layer & Surface Drag (phys_pbl.cu):
   - Monin-Obukhov similarity surface layer (Cd, Ch, u*).
   - Non-local K-profile boundary layer diffusion with buoyant thermal plume excess (h_pbl).
   - Subgrid orographic mountain drag.
   - Unconditionally stable implicit tridiagonal column solver (Thomas algorithm).
3. Multiband 2-Stream Radiation (phys_radiation.cu):
   - Solar astronomy (hour angle, solar declination, seasonal/diurnal insolation).
   - 3 Shortwave bands (ozone UV absorption, Rayleigh scattering, NIR H2O/CO2).
   - 4 Longwave bands (CO2 15 um, H2O greenhouse, atmospheric window, O3 9.6 um).
   - Top-of-Atmosphere Outgoing Longwave Radiation (OLR) and surface fluxes.
4. Land Surface Model & Dynamic Slab Ocean (phys_lsm.cu):
   - 4-layer soil thermal diffusion (0.1m, 0.3m, 0.6m, 1.0m = 2m depth, seasonal memory).
   - Semi-implicit surface energy balance (SEB) closure for skin temperature (T_skin).
   - 50m dynamic slab ocean with Gulf Stream / Kuroshio transport and sea ice formation (T_freeze = 271.35 K).
5. Cumulus Convection & Cloud Microphysics (phys_cumulus.cu & phys_micro.cu):
   - Betts-Miller-Janjic (BMJ) convective adjustment with desert suppression & rainforest release.
   - Kessler mixed-phase condensation, ice Bergeron autoconversion, sub-cloud evaporation, and ice sedimentation.
   - Dynamic 3D cloud water (qc) advection and precipitation accumulation (rain_nc + rain_cv).
"""
import os
import sys
import time
import argparse
from datetime import datetime
import numpy as np

from src.platform_paths import (
    configure_cuda_env,
    default_global_out_dir,
    default_eu12km_out_dir,
    default_lbc_root,
)
_CUDA_PATH, _CUDA_INC = configure_cuda_env()
import cupy as cp
from src.gpu_backend import backend_name, compile_raw_module_file, graphs_enabled
import matplotlib.pyplot as plt

from src.vertical_coords import generate_hybrid_coefficients
from src.netcdf_writer import CZNMNetCDFExporter
from src.bf16_utils import alloc_storage_zeros, copy_from_f32, to_f32

# ==============================================================================
# CONFIGURATION & PARAMETERS
# ==============================================================================
parser = argparse.ArgumentParser(description="CZ-NM 3D Master Seasonal Simulation Driver")
parser.add_argument("--ncube", "--n_cube", type=int, default=160, help="Cubed-sphere panel resolution N_CUBE (default: 160 = 62.5km S2S; 256 = 39.1km NWP)")
parser.add_argument("--days", type=float, default=10.0, help="Simulation duration in days (default: 10.0)")
parser.add_argument("--dt", type=float, default=None, help="Dynamical timestep in seconds (default: 120.0 for C160, 75.0 for C256)")
parser.add_argument("--phys_dt", "--phys-dt", type=float, default=600.0, help="Column physics interval in seconds (default: 600.0 = 10 min)")
parser.add_argument("--rad_dt", type=float, default=1800.0, help="Radiation frequency in seconds (default: 1800.0 = 30 min)")
parser.add_argument("--out_hours", "--out-hours", type=float, default=6.0, help="Fixed NetCDF output frequency in hours when --out_schedule fixed (default: 6.0)")
parser.add_argument("--out_schedule", "--out-schedule", type=str, default="adaptive", choices=["adaptive", "fixed"], help="Output cadence: adaptive (3h<=7d, 6h 7-14d, 12h>14d) or fixed (default: adaptive)")
parser.add_argument("--out_deg", "--out-deg", type=float, default=None, help="NetCDF regular lat-lon output resolution in degrees (default: 0.5 for C160, 0.25 for C256)")
parser.add_argument("--nc_dir", type=str, default=default_global_out_dir(), help=f"NetCDF output directory (default: {default_global_out_dir()})")
parser.add_argument("--nc_file", type=str, default="cznm_seasonal_run.nc", help="NetCDF output filename")
parser.add_argument("--init_analysis", "--init-analysis", type=str, default=None, help="Path to real operational initial analysis NPZ (auto-detected per --ncube)")
parser.add_argument("--no_netcdf", "--no-netcdf", action="store_true", help="Disable NetCDF export")
parser.add_argument("--no_physics", "--no-physics", action="store_true", help="Disable physics parameterizations (pure dynamical core test)")
parser.add_argument("--dfi_hours", "--dfi-hours", type=float, default=0.0, help="Adiabatic DFI filter window in hours to remove 12h Lamb sloshing wave (default: 0.0, 0 to disable)")
parser.add_argument("--couple_ocean", "--couple-ocean", action="store_true", default=True, help="Enable 2-way coupled 3D ocean dynamical core & thermodynamic sea ice (default: True)")
parser.add_argument("--no_ocean", "--no-ocean", dest="couple_ocean", action="store_false", help="Disable 3D ocean model (fallback to standalone slab ocean)")
parser.add_argument("--init_ocean_from_analysis", "--init-ocean-from-analysis", action="store_true", default=True, help="Initialize ocean mixed layer (SST and sea ice) from today's operational GFS/ECMWF analysis (default: True)")
parser.add_argument("--no_init_ocean_from_analysis", dest="init_ocean_from_analysis", action="store_false", help="Disable initializing ocean from analysis")
parser.add_argument("--dt_ocean", type=float, default=1800.0, help="Baroclinic ocean timestep in seconds (default: 1800.0 = 30 min)")
parser.add_argument("--ocean_offload", "--ocean-offload", dest="ocean_offload", action="store_true", default=None, help="Offload 3D ocean buffers to pinned Host RAM via cudaMemcpyAsync (auto-enabled for N_CUBE>=300)")
parser.add_argument("--no_ocean_offload", "--no-ocean-offload", dest="ocean_offload", action="store_false", help="Keep 3D ocean buffers resident in GPU VRAM even for N_CUBE>=300")
parser.add_argument("--aerosol_file", "--aerosol-file", type=str, default=None, help="Path to 3D aerosol climatology NPZ (default: output/aerosol_c{ncube}.npz)")
parser.add_argument("--aerosol_monthly_file", "--aerosol-monthly-file", type=str, default=None, help="Path to 12-month 2D baseline aerosol emission NPZ (default: output/aerosol_monthly_c{ncube}.npz)")
parser.add_argument("--veg_monthly_file", "--veg-monthly-file", type=str, default=None, help="Path to 12-month 2D MODIS vegetation phenology NPZ (default: output/vegetation_monthly_c{ncube}.npz)")
parser.add_argument("--surface_clim_file", "--surface-clim-file", type=str, default=None, help="Path to 12-month MODIS albedo, SNOALB, and SOILTEMP NPZ (default: output/surface_clim_c{ncube}.npz)")
parser.add_argument("--no_aerosol", "--no-aerosol", action="store_true", default=False, help="Disable 3D aerosol climatology (fallback to background profile)")
parser.add_argument("--seed", type=int, default=42, help="Random seed for ensemble perturbations (default: 42)")
parser.add_argument("--ic_perturb", "--ic-perturb", type=float, default=0.0, help="Initial condition perturbation scale (0.0 = disabled, 1.0 = standard EPS)")
parser.add_argument("--ic_t_std", "--ic-t-std", type=float, default=0.6, help="IC temperature perturbation RMS in K (default: 0.6)")
parser.add_argument("--ic_u_std", "--ic-u-std", type=float, default=1.2, help="IC non-divergent wind perturbation RMS in m/s (default: 1.2)")
parser.add_argument("--ic_q_rel", "--ic-q-rel", type=float, default=0.06, help="IC specific humidity relative perturbation std (default: 0.06)")
parser.add_argument("--ic_sst_std", "--ic-sst-std", type=float, default=0.25, help="IC open-ocean SST perturbation RMS in K (default: 0.25)")
parser.add_argument("--ic_sm_rel", "--ic-sm-rel", type=float, default=0.06, help="IC soil moisture relative perturbation std (default: 0.06)")
parser.add_argument("--sppt_std", "--sppt-std", type=float, default=0.0, help="SPPT stochastic physics tendency std dev (0.0 = disabled, e.g. 0.25)")
parser.add_argument("--sppt_tau_hours", "--sppt-tau-hours", type=float, default=12.0, help="SPPT AR(1) temporal decorrelation scale in hours (default: 12.0)")
parser.add_argument("--sppt_lcorr_km", "--sppt-lcorr-km", type=float, default=700.0, help="SPPT spatial correlation length scale in km (default: 700.0)")
parser.add_argument("--no_plots", "--no-plots", action="store_true", default=False, help="Skip end-of-run PNG verification figure generation")
parser.add_argument("--skip_teleconnections", "--skip-teleconnections", action="store_true", default=False, help="Skip end-of-run Teleconnections post-processing (used by ensemble member subprocesses)")
parser.add_argument("--wrfweb_inline", "--wrfweb-inline", dest="wrfweb_inline", action="store_true", default=False, help="Optional external live exporter callback (disabled by default)")
parser.add_argument("--no_wrfweb", "--no-wrfweb", dest="wrfweb_inline", action="store_false", help="Disable automatic live WRFWEB streaming during Global forecast")
parser.add_argument("--wrfweb_run_id", "--wrfweb-run-id", type=str, default=None, help="Optional WRFWEB run_id base (e.g. cznm_c320_20261208_00z)")
parser.add_argument("--wrfweb_dir", "--wrfweb-dir", type=str, default="", help="WRFWEB root directory containing wrfweb_global_inline.py")
parser.add_argument("--wrfweb_experimental", action="store_true", default=False, help="Mark live WRFWEB entry as experimental")
parser.add_argument("--wrfweb_exp_desc", type=str, default="", help="Optional experimental note for live WRFWEB entry")
parser.add_argument("--nest_eu", "--nest-eu", action="store_true", default=False, help="Enable optional offline 1-way Pan-EU nest (default: eu9km 672x536x70, 1h output up to --nest_hours)")
parser.add_argument("--nest_profile", "--nest-profile", type=str, default="eu9km", choices=["eu9km", "eu12km", "us9km"], help="Regional primary nest profile (default: eu9km; eu12km or us9km)")
parser.add_argument("--nest_us", "--nest-us", action="store_true", default=False, help="Enable optional offline 1-way US-9km nest (620x430x70) after Global run")
parser.add_argument("--nest_us_hours", "--nest-us-hours", type=int, default=168, help="Offline US-9km nest duration in hours (default: 168)")
parser.add_argument("--nest_us_lbc_dir", "--nest-us-lbc-dir", type=str, default=None, help="Directory for offline US-9km LBC keyframes (default: <lbc_root>/us9km/<date>_<init>Z)")
parser.add_argument("--nest_us_out_dir", "--nest-us-out-dir", type=str, default=None, help=r"Output directory for US-9km NetCDF (default: <eu_out_parent>\US)")
parser.add_argument("--nest_hours", "--nest-hours", type=int, default=168, help="Offline EU-12km nest duration in hours (default: 168)")
parser.add_argument("--nest_lbc_hours", "--nest-lbc-hours", type=int, default=3, help="LBC keyframe cadence dumped by Global in hours (default: 3)")
parser.add_argument("--nest_out_interval_min", "--nest-out-interval-min", type=int, default=60, help="Offline EU-12km NetCDF output cadence in minutes (default: 60 = 1-hourly)")
parser.add_argument("--nest_lbc_dir", "--nest-lbc-dir", type=str, default=None, help="Directory for offline EU-12km LBC keyframes (default: <lbc_root>/eu12km/<date>_00Z)")
parser.add_argument("--nest_out_dir", "--nest-out-dir", type=str, default=default_eu12km_out_dir(), help=f"Output directory for EU-12km 1-hourly WRF-compliant NetCDF (default: {default_eu12km_out_dir()})")
parser.add_argument("--nest_wrfweb", "--nest-wrfweb", action="store_true", default=False, help="Automatically export finished EU-12km NetCDF to WRFWEB via build_run.py")
parser.add_argument("--nest_compact", "--nest-compact", action="store_true", default=False, help="Use compact ~39-variable WRFWEB subset (~35%% smaller 168h EU-12km NetCDF)")
parser.add_argument("--nest_verify", "--nest-verify", action="store_true", default=False, help="Automatically verify finished EU-12km forecast against ECMWF IFS & DWD ICON-Global")
parser.add_argument("--nest_da", "--nest-da", action="store_true", default=False, help="Run Pan-European GPU 3DVar Data Assimilation (SYNOP/METAR + Ships/Buoys + Radiosondes) on EU-12km IC")
parser.add_argument("--nest_ce3km", "--nest-ce3km", action="store_true", default=False, help="Cascade EU-12km into offline 3 km Central Europe nest (700x600x70)")
parser.add_argument("--nest_ce3km_hours", "--nest-ce3km-hours", type=int, default=72, help="Offline CE-3km nest duration in hours (default: 72)")
parser.add_argument("--nest_ce3km_da", "--nest-ce3km-da", action="store_true", default=False, help="Enable storm-scale GPU 3DVar (with radar) on child CE-3km IC")
parser.add_argument("--nest_ce3km_wrfweb", "--nest-ce3km-wrfweb", action="store_true", default=False, help="Export finished CE-3km NetCDF to WRFWEB")
parser.add_argument("--nest_ce3km_verify", "--nest-ce3km-verify", action="store_true", default=False, help="Run mesoscale verification (verify_ce3km.py) on finished CE-3km NetCDF")
parser.add_argument("--nest_delete_nc", "--nest-delete-nc", action="store_true", default=False, help="Auto-delete EU-12km & CE-3km raw NetCDF files after successful verification/WRFWEB export")
parser.add_argument("--nest_lbc_only", "--nest-lbc-only", action="store_true", default=False, help="Dump EU-12km LBC keyframes during Global run without auto-launching the 12km solver")
parser.add_argument("--profile_steps", type=int, default=0, help="If >0, run Phase 0 CUDA-event + VRAM profiler for N timed steps and exit")
parser.add_argument("--profile_warmup", type=int, default=6, help="Warmup steps before timing when --profile_steps > 0")
parser.add_argument("--profile_tag", type=str, default="fp32_baseline", help="Tag for profiler JSON output")
parser.add_argument("--bf16_level", type=int, default=None, choices=[0, 1, 2], help="Mixed-precision BF16 storage: 0=FP32, 1=rthraten+RHS (hydrometeors FP32), 2=+hydrometeors+bases (default: auto -> 1 for N_CUBE>=300, 0 for C160/C256)")
parser.add_argument("--vert_profile", "--vert-profile", type=str, default=None, choices=["default", "s2s"], help="Hybrid vertical level profile (default: auto -> 's2s' for C160, 'default' for C256/C320+)")
args, unknown = parser.parse_known_args()

N_CUBE, HALO, NZ = int(args.ncube), 3, 90
if args.bf16_level is not None:
    BF16_LEVEL = int(args.bf16_level)
elif os.environ.get("CZNM_BF16_LEVEL", "").strip() != "":
    BF16_LEVEL = int(os.environ["CZNM_BF16_LEVEL"])
else:
    # Exp 5: Keep hydrometeor prognostic states (qc, qi, qr, qs) in FP32 at C320+ (BF16_LEVEL=1)
    # to eliminate BF16 round-to-nearest advection stagnation on smooth cloud shields (Cr < 0.0039),
    # while keeping d_rthraten and d_rhs_* in BF16. C160/C256 stay BF16_LEVEL=0 untouched.
    BF16_LEVEL = 1 if N_CUBE >= 300 else 0

if args.dfi_hours > 0.0 and BF16_LEVEL >= 1:
    raise ValueError(
        "Full Diabatic DFI (--dfi_hours > 0) requires pure FP32 RHS & hydrometeors. "
        "Pass --bf16_level 0 when using --dfi_hours > 0."
    )

N_STRIDE = N_CUBE + 2 * HALO
PANEL_SIZE = N_STRIDE * N_STRIDE
TOTAL_2D = 6 * PANEL_SIZE
TOTAL_3D = NZ * TOTAL_2D

# Resolve per-resolution defaults
if args.dt is None:
    if N_CUBE == 160:
        args.dt = 120.0
    elif N_CUBE == 256:
        args.dt = 75.0
    elif N_CUBE == 320:
        args.dt = 60.0
    else:
        args.dt = round(120.0 * 160.0 / float(N_CUBE))

if args.aerosol_file is None:
    args.aerosol_file = f"output/aerosol_c{N_CUBE}.npz"
if args.aerosol_monthly_file is None:
    args.aerosol_monthly_file = f"output/aerosol_monthly_c{N_CUBE}.npz"
if args.veg_monthly_file is None:
    args.veg_monthly_file = f"output/vegetation_monthly_c{N_CUBE}.npz"
if args.surface_clim_file is None:
    args.surface_clim_file = f"output/surface_clim_c{N_CUBE}.npz"
if args.init_analysis is None:
    _default_ic = "output/initial_analysis.npz" if N_CUBE == 160 else f"output/initial_analysis_c{N_CUBE}.npz"
    args.init_analysis = _default_ic if os.path.exists(_default_ic) else None

GRID_SCALE_160  = 160.0 / float(N_CUBE)
GRID_SCALE_160_2 = GRID_SCALE_160 * GRID_SCALE_160
BAL_GAMMA_F32   = np.float32(-1200.0 * GRID_SCALE_160_2)

GRAV = 9.80616
P_REF = 101325.0
R_EARTH = 6.371229e6
OMEGA = 7.292115e-5

DT_DYN = float(args.dt)
SIM_DAYS = float(args.days)
TOTAL_STEPS = int(round(SIM_DAYS * 86400.0 / DT_DYN))
PHYS_STEP = max(1, int(round(args.phys_dt / DT_DYN)))
DT_PHYS = float(PHYS_STEP * DT_DYN)
RAD_STEP = max(1, int(round(args.rad_dt / DT_DYN)))
DT_RAD = float(RAD_STEP * DT_DYN)
OUT_STEP = max(1, int(round(args.out_hours * 3600.0 / DT_DYN)))
STEP_3H  = max(1, int(round(3.0  * 3600.0 / DT_DYN)))
STEP_6H  = max(1, int(round(6.0  * 3600.0 / DT_DYN)))
STEP_12H = max(1, int(round(12.0 * 3600.0 / DT_DYN)))
STEP_24H = max(1, int(round(24.0 * 3600.0 / DT_DYN)))

START_DAY_OF_YEAR = 80.0  # Vernal Equinox (March 21 - symmetric insolation)
START_CYCLE_HR = 0
START_UTC_SEC = 0.0
if args.init_analysis and os.path.exists(args.init_analysis):
    try:
        _meta = np.load(args.init_analysis)
        if "cycle_str" in _meta:
            START_CYCLE_HR = int(str(_meta["cycle_str"]).strip()[:2]) % 24
            START_UTC_SEC = float(START_CYCLE_HR * 3600)
        if "date_str" in _meta:
            _dt = datetime.strptime(str(_meta["date_str"]), "%Y%m%d")
            START_DAY_OF_YEAR = float(_dt.timetuple().tm_yday) + START_CYCLE_HR / 24.0
    except Exception:
        pass

_use_ocean_offload_banner = (N_CUBE >= 300) if args.ocean_offload is None else bool(args.ocean_offload)
_prec_desc = (
    "Pure FP32 (IEEE-754)" if BF16_LEVEL == 0
    else ("BF16 Phase 1 (tendencies/rthraten, FP32 aerosols)" if BF16_LEVEL == 1
          else "BF16 Phase 2 (hydrometeors/tendencies/bases, FP32 aerosols, IEEE-754 FP32 compute)")
)

print(f"================================================================================")
print(f"       CZ-NM 3D MASTER SEASONAL SIMULATION DRIVER (C{N_CUBE}, L{NZ})")
print(f"================================================================================")
print(f"Duration: {SIM_DAYS:.1f} days ({TOTAL_STEPS} RK3 steps, dt={DT_DYN}s)")
print(f"Precision: {_prec_desc} | 3D Ocean Offload: {'ON (Pinned RAM)' if (_use_ocean_offload_banner and args.couple_ocean) else 'OFF (GPU-resident)'}")
print(f"Column Physics interval: every {PHYS_STEP} steps ({DT_PHYS / 60.0:.0f} min, dt_phys={DT_PHYS:.0f}s)")
print(f"Radiation & 3D Ocean interval: every {RAD_STEP} steps ({RAD_STEP * DT_DYN / 60.0:.0f} min, {args.rad_dt}s)")
if args.out_schedule == "adaptive":
    print(f"Diagnostic & NetCDF interval: Adaptive (3h <=7d, 6h 7-14d, 12h >14d)")
else:
    print(f"Diagnostic & NetCDF interval: Fixed every {OUT_STEP} steps ({OUT_STEP * DT_DYN / 3600.0:.1f} hours)")
print(f"NetCDF Output: {'Disabled' if args.no_netcdf else os.path.join(args.nc_dir, args.nc_file)}")

# Runtime Compilation Options (Strict IEEE-754: NO --use_fast_math)
_global_src_dir = os.path.abspath("src")
_global_defines = (
    f"-DN_CUBE_CONFIG={N_CUBE}",
    f"-DNZ_CONFIG={NZ}",
    f"-DCZNM_BF16_LEVEL={BF16_LEVEL}",
    f"-DDT_DYN_CONFIG={float(DT_DYN):.6f}f",
)

def load_cuda_module(filepath):
    return compile_raw_module_file(
        filepath,
        include_dirs=(_global_src_dir,),
        defines=_global_defines,
        cuda_include_dir=_CUDA_INC,
    )

print(f"\nCompiling GPU {backend_name()} modules (Strict IEEE-754)...")
t_comp = time.perf_counter()
mod_grid   = load_cuda_module("src/grid_halo.cu")
mod_surf   = load_cuda_module("src/surface_module.cu")
mod_init   = load_cuda_module("src/init_cases.cu")
mod_dycore = load_cuda_module("src/dycore_hydro.cu")
mod_rad    = load_cuda_module("src/phys/phys_radiation.cu")
mod_lsm    = load_cuda_module("src/phys/phys_lsm.cu")
mod_pbl    = load_cuda_module("src/phys/phys_pbl.cu")
mod_cu     = load_cuda_module("src/phys/phys_cumulus.cu")
mod_micro  = load_cuda_module("src/phys/phys_micro.cu")
mod_aero   = load_cuda_module("src/phys/phys_aerosol.cu")
mod_post   = load_cuda_module("src/post_interp.cu")
print(f"CUDA modules compiled in {time.perf_counter() - t_comp:.2f} s")

# Grid & Halo Kernels
init_grid_k            = mod_grid.get_function("init_grid_kernel")
init_halo_tables_k          = mod_grid.get_function("init_halo_tables_kernel")
init_halo_cubic_tbl_k       = mod_grid.get_function("init_halo_cubic_table_kernel")
halo_scalar_3d_k            = mod_grid.get_function("halo_scalar_3d_kernel")
halo_5scalars_3d_k          = mod_grid.get_function("halo_5scalars_3d_kernel")
halo_vector_3d_k            = mod_grid.get_function("halo_vector_3d_kernel")
halo_scalar_bnd_k           = mod_grid.get_function("halo_scalar_bnd_kernel")
halo_5scalars_bnd_k         = mod_grid.get_function("halo_5scalars_bnd_kernel")
halo_6scalars_ps_bnd_k      = mod_grid.get_function("halo_6scalars_ps_bnd_kernel")
halo_vector_bnd_k           = mod_grid.get_function("halo_vector_bnd_kernel")
halo_scalar_tbl_k           = mod_grid.get_function("halo_scalar_tbl_kernel")
halo_scalar_cubic_tbl_k     = mod_grid.get_function("halo_scalar_cubic_tbl_kernel")
halo_hydro_tbl_k            = mod_grid.get_function("halo_hydro_tbl_kernel")
halo_5scalars_tbl_k         = mod_grid.get_function("halo_5scalars_tbl_kernel")
halo_6scalars_ps_tbl_k      = mod_grid.get_function("halo_6scalars_ps_tbl_kernel")
halo_6scalars_ps_cubic_tbl_k = mod_grid.get_function("halo_6scalars_ps_cubic_tbl_kernel")
halo_vector_tbl_k           = mod_grid.get_function("halo_vector_tbl_kernel")
halo_vector_cubic_tbl_k     = mod_grid.get_function("halo_vector_cubic_tbl_kernel")

# Surface Kernels
smooth_oro_k     = mod_surf.get_function("smooth_orography_kernel")

# Initialization Kernels
init_earth_k     = mod_init.get_function("init_earth_climatology_kernel")

# Dycore Kernels
hydrostatic_k           = mod_dycore.get_function("hydrostatic_phi_split_kernel")
diag_3d_k               = mod_dycore.get_function("hydro3d_diagnostics_split_kernel")
cont_sdot_k             = mod_dycore.get_function("hydro3d_continuity_sdot_kernel")
cont_sdot_fused_k       = mod_dycore.get_function("hydro3d_continuity_sdot_fused_kernel")
cont_sdot_div_fused_k   = mod_dycore.get_function("hydro3d_continuity_sdot_div_fused_kernel")
precompute_pgf2d_k      = mod_dycore.get_function("precompute_pgf2d_kernel")
div_3d_k                = mod_dycore.get_function("hydro3d_layer_divergence_kernel")
div_3d_contra_k         = mod_dycore.get_function("hydro3d_layer_divergence_contra_kernel")
rhs_3d_k                = mod_dycore.get_function("hydro3d_rhs_damped_kernel")
rhs_3d_fused_k          = mod_dycore.get_function("hydro3d_rhs_fused_kernel")
rhs_scalars_fused_k     = mod_dycore.get_function("hydro3d_rhs_scalars_fused_kernel")
rhs_momentum_fused_k    = mod_dycore.get_function("hydro3d_rhs_momentum_fused_kernel")
advect_tracer_k         = mod_dycore.get_function("advect_tracer_3d_kernel")
advect_4tracers_3d_k    = mod_dycore.get_function("advect_4tracers_3d_kernel")
advect_2tracers_fused_k = mod_dycore.get_function("advect_2tracers_3d_fused_kernel")
advect_4tracers_fused_k = mod_dycore.get_function("advect_4tracers_3d_fused_kernel")
advect_5tracers_horiz_k = mod_dycore.get_function("advect_5tracers_horiz_3d_kernel")
advect_5tracers_horiz_contra_k = mod_dycore.get_function("advect_5tracers_horiz_contra_3d_kernel")
advect_5tracers_vert_k  = mod_dycore.get_function("advect_5tracers_vert_2d_kernel")
advect_5tracers_vert_v2_k = mod_dycore.get_function("advect_5tracers_vert_2d_v2_kernel")
rk3_3d_k                = mod_dycore.get_function("rk3_step_3d_kernel")
rk3_step_8fields_ps_k   = mod_dycore.get_function("rk3_step_8fields_with_ps_kernel")
mass_fixer_k            = mod_dycore.get_function("apply_mass_fixer_kernel")
apply_bal_k             = mod_dycore.get_function("apply_div_balance_step_kernel")

# Physics Kernels
radiation_k       = mod_rad.get_function("radiation_rrtmg_kernel")
radiation_warp_k  = mod_rad.get_function("radiation_rrtmg_warp_kernel")
apply_rad_k       = mod_rad.get_function("apply_radiation_tendency_kernel")
lsm_init_k        = mod_lsm.get_function("lsm_init_soil_kernel")
lsm_balance_k     = mod_lsm.get_function("lsm_surface_balance_kernel")
pbl_diff_k        = mod_pbl.get_function("pbl_nonlocal_diff_kernel")
pbl_lsm_coupled_k = mod_pbl.get_function("pbl_lsm_coupled_kernel")
cumulus_tiedtke_k = mod_cu.get_function("cumulus_tiedtke_kernel")
micro_5class_k   = mod_micro.get_function("microphysics_5class_kernel")
aerosol_physics_k = mod_aero.get_function("aerosol_physics_kernel")
col_cfl_diag_k   = mod_post.get_function("column_cfl_diagnostics_kernel")

ocean_flux_accum_k = cp.ElementwiseKernel(
    'float32 tau_sfc_a, float32 tau_sfc_b, float32 lat, float32 ice_frac, '
    'float32 swdown, float32 ghfx_ocn, float32 q_net_ice, '
    'float32 qfx_tot, float32 evap_ocn, float32 precip_rate, float32 snow_rate',
    'raw float32 acc_tau_a, raw float32 acc_tau_b, raw float32 acc_q_sw, '
    'raw float32 acc_q_nonsw, raw float32 acc_q_net_ice, '
    'raw float32 acc_emp, raw float32 acc_snow_rate, raw float32 acc_evap_ice',
    '''
    // Exact 2-tile mosaic air-sea-ice flux accumulation (Phase 2B):
    // - True implicit PBL wind stress (tau_sfc_a, tau_sfc_b)
    // - Open-water absorbed SW (alb_open_ocn) + open-water non-SW (ghfx_ocn)
    // - Sea-ice skin net flux (q_net_ice)
    // - Exact water routing: rain & open-water snow -> ocean E-P; ice snow -> d_ice_snow; ice sublim -> E_i
    float A = fminf(fmaxf(ice_frac, 0.0f), 1.0f);
    float s = sinf(lat);
    float alb_open_ocn = 0.055f + 0.075f * s * s;
    float p_tot = fmaxf(precip_rate, 0.0f);
    float p_sn  = fminf(fmaxf(snow_rate, 0.0f), p_tot);
    float p_rn  = fmaxf(p_tot - p_sn, 0.0f);
    float e_ice = (A > 1.0e-3f) ? ((qfx_tot - (1.0f - A) * evap_ocn) / A) : 0.0f;

    acc_tau_a[i]     += tau_sfc_a;
    acc_tau_b[i]     += tau_sfc_b;
    acc_q_sw[i]      += fmaxf((1.0f - alb_open_ocn) * swdown, 0.0f);
    acc_q_nonsw[i]   += ghfx_ocn;
    acc_q_net_ice[i] += q_net_ice;
    acc_emp[i]       += (1.0f - A) * evap_ocn - p_rn - (1.0f - A) * p_sn;
    acc_snow_rate[i] += p_sn;
    acc_evap_ice[i]  += e_ice;
    ''',
    'ocean_flux_accum_kernel'
)

# 1. Setup Hybrid Vertical Coordinate Table (NZ + 1 interfaces)
VERT_PROFILE = ("s2s" if N_CUBE <= 160 else "default") if args.vert_profile is None else str(args.vert_profile).strip().lower()
A_half_np, B_half_np = generate_hybrid_coefficients(NZ, p_top=100.0, p0=101325.0, p_trans=8000.0, profile=VERT_PROFILE)
print(f"Vertical Coordinate Profile: {VERT_PROFILE} (L{NZ}, p_top=1.0 hPa)")
d_A_half = cp.asarray(A_half_np, dtype=cp.float32)
d_B_half = cp.asarray(B_half_np, dtype=cp.float32)

# 2. Allocation of GPU Buffers
print("Allocating 3D & 2D prognostic arrays in GPU VRAM (FP32)...")
d_lon     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_lat     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_sqrtG   = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_g11_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_g22_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_g12_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)

d_ps      = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_ps_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_phis    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_coriolis = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_dlnps_da = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_dlnps_db = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_dpsi_da  = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_dpsi_db  = cp.zeros(TOTAL_2D, dtype=cp.float32)

# Real Earth Surface Data (ETOPO1 Topography & Landmask) — auto-build grid & surface if missing!
_grid_bin_file = f"grid_c{N_CUBE}.bin"
if not os.path.exists(_grid_bin_file):
    print(f"Cubed-sphere grid {_grid_bin_file} not found! Automatically generating...")
    import subprocess as _sp
    _sp.run([sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_grid.py"), "--ncube", str(N_CUBE)], check=True)

surf_file  = f"output/surface_c{N_CUBE}.npz"
if not os.path.exists(surf_file):
    print(f"Surface terrain/landmask {surf_file} not found! Automatically generating...")
    import subprocess as _sp
    _sp.run([sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_surface.py"), "--ncube", str(N_CUBE), "--no_plot"], check=True)

surf_data  = np.load(surf_file)
d_h_topo   = cp.asarray(surf_data["h_topo"].reshape(-1), dtype=cp.float32)
d_landmask = cp.asarray(surf_data["landmask"].reshape(-1), dtype=cp.float32)
d_z0       = cp.asarray(surf_data["z0"].reshape(-1), dtype=cp.float32)
d_h_std    = cp.asarray(surf_data["h_std"].reshape(-1), dtype=cp.float32) if "h_std" in surf_data else cp.zeros(TOTAL_2D, dtype=cp.float32)
d_albedo   = cp.asarray(surf_data["albedo"].reshape(-1), dtype=cp.float32)
d_tsurf    = cp.asarray(surf_data["tsurf"].reshape(-1), dtype=cp.float32)
d_soil_type = cp.asarray(surf_data["soil_type"].reshape(-1) if "soil_type" in surf_data else np.full(TOTAL_2D, 6, dtype=np.int32), dtype=cp.int32)
d_fveg     = cp.asarray(surf_data["fveg"].reshape(-1), dtype=cp.float32) if "fveg" in surf_data else cp.full(TOTAL_2D, 0.3, dtype=cp.float32)
d_lai      = cp.asarray(surf_data["lai"].reshape(-1),  dtype=cp.float32) if "lai" in surf_data else cp.full(TOTAL_2D, 1.5, dtype=cp.float32)

# Multi-layer Soil & Surface Diagnostics
d_tsoil        = cp.zeros(4 * TOTAL_2D, dtype=cp.float32)
d_smoist       = cp.asarray(surf_data["smoist"].reshape(-1), dtype=cp.float32) if "smoist" in surf_data else cp.zeros(4 * TOTAL_2D, dtype=cp.float32)
d_snow_water   = cp.asarray(surf_data["snow_water"].reshape(-1), dtype=cp.float32) if "snow_water" in surf_data else cp.zeros(TOTAL_2D, dtype=cp.float32)
d_f_woody      = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_snow_rho     = cp.full(TOTAL_2D, 150.0, dtype=cp.float32)
d_snow_albedo  = cp.full(TOTAL_2D, 0.80, dtype=cp.float32)
d_alb_bare     = None
d_snoalb       = None
d_t_deep       = None
d_snow_t       = cp.full(TOTAL_2D, 273.15, dtype=cp.float32)
d_snow_liq     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_w_can        = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_runoff       = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_qsurf        = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_hfx          = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_qfx          = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_ghfx         = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_ice_fraction = cp.asarray(surf_data["ice_fraction"].reshape(-1), dtype=cp.float32) if "ice_fraction" in surf_data else cp.zeros(TOTAL_2D, dtype=cp.float32)
d_hpbl         = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_ustar        = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_gwd_tau      = cp.zeros(TOTAL_2D, dtype=cp.float32)
# Phase 2B exact implicit PBL wind stress & 2-tile mosaic ocean/ice coupler outputs (2D only)
d_tau_sfc_a    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_tau_sfc_b    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_q_net_ice    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_evap_ocn     = cp.zeros(TOTAL_2D, dtype=cp.float32)

# Precipitation accumulators & Step Fluxes (mm)
d_rain_nc         = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_snow_nc         = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_rain_cv         = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_precip_tot_curr = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_precip_tot_prev = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_snow_nc_prev    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_precip_step     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_snow_step       = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_precip_rate     = cp.zeros(TOTAL_2D, dtype=cp.float32)

# Radiation buffers
d_rthraten     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_swdown       = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_lwdown       = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_olr          = cp.zeros(TOTAL_2D, dtype=cp.float32)

# 3D Prognostic Fields
d_theta      = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_theta_base = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_qv         = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_qv_base    = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_qc         = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qc_base    = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qi         = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qi_base    = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qr         = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qr_base    = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qs         = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)
d_qs_base    = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 2)

# 3D Prognostic Aerosol Tracers (Phase 2: Dust, Sea Salt, Sulfate, BC, OC)
# Kept in strict FP32 to prevent BF16 round-to-nearest stagnation on slow gravitational settling (Cr < 0.0039)
d_aero_dust      = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_aero_ss        = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_aero_so4       = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_aero_bc        = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_aero_oc        = cp.zeros(TOTAL_3D, dtype=cp.float32)

# 2D Aerosol Baseline Surface Source Fields for Dynamic Emissions (Phase 3)
d_source_dust    = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_source_so4     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_source_bc      = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_source_oc      = cp.zeros(TOTAL_2D, dtype=cp.float32)

d_ua         = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_ua_base    = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_ub         = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_ub_base    = cp.zeros(TOTAL_3D, dtype=cp.float32)

# 3D Diagnostic & RHS Arrays (d_phi_prime / d_energy_prime unused -> analytic phi_ref in diag_3d_k saves 2 x TOTAL_3D VRAM!)
d_phi          = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_phi_prime    = np.uintp(0)
d_temp         = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_energy       = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_energy_prime = np.uintp(0)
d_ua_contra    = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_ub_contra    = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_u_scaled_a   = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_u_scaled_b   = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_div_3d       = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_flux_a       = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_flux_b       = cp.zeros(TOTAL_3D, dtype=cp.float32)
d_sdot         = cp.zeros(TOTAL_3D, dtype=cp.float32)

d_rhs_ps     = cp.zeros(TOTAL_2D, dtype=cp.float32)
d_rhs_th     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_qv     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_qc     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_qi     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_qr     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_qs     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
# Zero-loss VRAM aliasing: aerosol advection runs strictly after RK3 Stage 2 finishes,
# when FP32 scratch buffers d_flux_a/b, d_div_3d, d_energy, d_ua_contra are completely dead
# (keeps aerosol horizontal->vertical advection 100% FP32 with zero extra VRAM).
d_rhs_aero_dust = d_flux_a
d_rhs_aero_ss   = d_flux_b
d_rhs_aero_so4  = d_div_3d
d_rhs_aero_bc   = d_energy
d_rhs_aero_oc   = d_u_scaled_a
d_rhs_ua     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)
d_rhs_ub     = alloc_storage_zeros(TOTAL_3D, BF16_LEVEL >= 1)

# Tiny 2D diagnostic reduction buffers for fused CFL logging (0 MB 3D scratch)
INNER_2D = 6 * N_CUBE * N_CUBE
d_diag_umax    = cp.zeros(INNER_2D, dtype=cp.float32)
d_diag_usfc    = cp.zeros(INNER_2D, dtype=cp.float32)
d_diag_sdotmax = cp.zeros(INNER_2D, dtype=cp.float32)
d_diag_tmax    = cp.zeros(INNER_2D, dtype=cp.float32)
d_diag_tmean   = cp.zeros(INNER_2D, dtype=cp.float32)

threads         = (16, 16, 1)
threads_32      = (32, 8, 1)
threads_2d_col  = (32, 4, 1)
blocks_2d       = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6)
blocks_2d_in    = ((N_CUBE + 15) // 16, (N_CUBE + 15) // 16, 6)
blocks_2d_col   = ((N_STRIDE + 31) // 32, (N_STRIDE + 3) // 4, 6)
blocks_2d_in_col = ((N_CUBE + 31) // 32, (N_CUBE + 3) // 4, 6)
blocks_3d       = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6 * NZ)
blocks_3d_in    = ((N_CUBE + 15) // 16, (N_CUBE + 15) // 16, 6 * NZ)
blocks_3d_32    = ((N_STRIDE + 31) // 32, (N_STRIDE + 7) // 8, 6 * NZ)
blocks_3d_in32  = ((N_CUBE + 31) // 32, (N_CUBE + 7) // 8, 6 * NZ)

threads_rad_warp = (32, 4, 1)
blocks_rad_warp  = ((N_CUBE * N_CUBE + 3) // 4, 1, 6)

N_HALO_PER_PANEL   = 2 * HALO * N_STRIDE + 2 * HALO * N_CUBE
TOTAL_HALO_CELLS   = 6 * N_HALO_PER_PANEL
threads_halo       = (256, 1, 1)
blocks_halo_2d     = ((N_HALO_PER_PANEL + 255) // 256, 1, 6)
blocks_halo_3d     = ((N_HALO_PER_PANEL + 255) // 256, 1, 6 * NZ)
threads_halo_tbl   = (128, 1, 1)
blocks_halo_tbl_2d = ((TOTAL_HALO_CELLS + 127) // 128, 1, 1)
blocks_halo_tbl_3d = ((TOTAL_HALO_CELLS + 127) // 128, (NZ + 5) // 6, 1)

d_h_dst2 = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_s00  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_s10  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_s01  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_s11  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_w00  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_w10  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_w01  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_w11  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_m00  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_m01  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_m10  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_m11  = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_psrc = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_i0   = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_j0   = cp.empty(TOTAL_HALO_CELLS, dtype=cp.int32)
d_h_wx   = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)
d_h_wy   = cp.empty(TOTAL_HALO_CELLS, dtype=cp.float32)

# 3. Geometry & Real Topography Conditioning
init_grid_k(blocks_2d, threads, (d_lon, d_lat, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv))
d_coriolis[:] = (np.float32(2.0 * 7.2921159e-5) * cp.sin(d_lat)).astype(cp.float32)
init_halo_tables_k(blocks_halo_tbl_2d, threads_halo_tbl, (
    d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
    d_h_w00, d_h_w10, d_h_w01, d_h_w11,
    d_h_m00, d_h_m01, d_h_m10, d_h_m11
))
init_halo_cubic_tbl_k(blocks_halo_tbl_2d, threads_halo_tbl, (
    d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy
))
cp.cuda.Stream.null.synchronize()

# 12-Month S2S Calendar Midpoints (day of year for Jan..Dec)
days_per_month_np = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
month_starts_np   = np.cumsum(np.concatenate(([0], days_per_month_np[:-1])))
month_centers_np  = month_starts_np + 0.5 * days_per_month_np

has_monthly_veg = False
d_monthly_fveg  = None
d_monthly_lai   = None
has_monthly_alb = False
d_monthly_alb   = None

def update_vegetation_calendar(doy):
    """
    Evaluates fractional calendar position w between bounding months
    and linearly interpolates the active 2D F_veg, LAI, and MODIS snow-free albedo buffers.
    """
    if not has_monthly_veg and not has_monthly_alb:
        return 0, 0, 0.0
    doy = float(doy) % 365.0
    if doy < month_centers_np[0]:
        m0, m1 = 11, 0
        c0 = month_centers_np[11] - 365.0
        c1 = month_centers_np[0]
    elif doy >= month_centers_np[11]:
        m0, m1 = 11, 0
        c0 = month_centers_np[11]
        c1 = month_centers_np[0] + 365.0
    else:
        m0 = int(np.searchsorted(month_centers_np, doy, side="right") - 1)
        m1 = (m0 + 1) % 12
        c0 = month_centers_np[m0]
        c1 = month_centers_np[m1]

    w = float((doy - c0) / (c1 - c0))
    w0 = np.float32(1.0 - w)
    w1 = np.float32(w)
    if has_monthly_veg:
        cp.copyto(d_fveg, w0 * d_monthly_fveg[m0] + w1 * d_monthly_fveg[m1])
        cp.copyto(d_lai,  w0 * d_monthly_lai[m0]  + w1 * d_monthly_lai[m1])
    if has_monthly_alb:
        cp.copyto(d_alb_bare, w0 * d_monthly_alb[m0] + w1 * d_monthly_alb[m1])
    return m0, m1, w

# Load 12-Month S2S MODIS Vegetation Phenology Climatology
monthly_veg_file = args.veg_monthly_file
if not os.path.exists(monthly_veg_file):
    print(f"Vegetation climatology {monthly_veg_file} not found! Automatically generating...")
    from tools.build_vegetation_clim import build_vegetation_climatology
    build_vegetation_climatology(n_cube=N_CUBE, no_plot=True)

if os.path.exists(monthly_veg_file):
    veg_data = np.load(monthly_veg_file)
    d_monthly_fveg = cp.asarray(veg_data["fveg_monthly"].reshape(12, TOTAL_2D), dtype=cp.float32)
    d_monthly_lai  = cp.asarray(veg_data["lai_monthly"].reshape(12, TOTAL_2D),  dtype=cp.float32)
    veg_data.close()
    del veg_data
    has_monthly_veg = True
    print(f"\n================================================================================")
    print(f"       LOADING 12-MONTH MODIS VEGETATION PHENOLOGY CLIMATOLOGY")
    print(f"================================================================================")
    print(f"  Loaded 12-Month S2S Vegetation Climatology into GPU VRAM (2 x 12 x {TOTAL_2D * 4 / (1024**2):.1f} MB)")
    m0_v, m1_v, w_v = update_vegetation_calendar(START_DAY_OF_YEAR)
    print(f"  Initialized S2S Vegetation for DOY {START_DAY_OF_YEAR:.1f}: Blended Months {m0_v+1:2d} -> {m1_v+1:2d} (w={w_v:.3f})")
    print(f"  Global Mean F_veg: {float(cp.mean(d_fveg)):.3f} (Max: {float(cp.max(d_fveg)):.3f}), Mean LAI: {float(cp.mean(d_lai)):.3f} (Max: {float(cp.max(d_lai)):.3f})")
    # Persistent woody/forest fraction from annual-max MODIS LAI (0: grass/tundra/rock, 1: dense forest)
    _lai_max = cp.max(d_monthly_lai, axis=0)
    _fveg_max = cp.clip(cp.max(d_monthly_fveg, axis=0), 0.0, 1.0)
    _is_non_ice_land = (d_landmask > 0.5) & (d_landmask < 1.5) & (d_soil_type != 16)
    d_f_woody[:] = cp.where(_is_non_ice_land, cp.clip((_lai_max - 1.5) / 2.5, 0.0, 1.0), 0.0)
    # Add vegetation/forest aerodynamic roughness over non-glacier land (fixes flat boreal forest z0 ~0.13 -> ~0.85 m)
    _z0_veg = 0.08 + 0.12 * _fveg_max + 0.65 * d_f_woody
    d_z0[:] = cp.where(_is_non_ice_land, cp.clip(cp.maximum(d_z0, _z0_veg), 0.08, 1.10), d_z0)
    if int(cp.sum(_is_non_ice_land)) > 0:
        print(f"  Woody f_woody (land): mean={float(cp.mean(d_f_woody[_is_non_ice_land])):.3f}, "
              f"z0 (land): mean={float(cp.mean(d_z0[_is_non_ice_land])):.3f} m (max={float(cp.max(d_z0[_is_non_ice_land])):.2f} m)")
    del _lai_max, _fveg_max, _z0_veg, _is_non_ice_land

# Load 12-Month MODIS Snow-Free Albedo, SNOALB, and Annual Deep-Soil Temperature (SOILTEMP)
surface_clim_file = args.surface_clim_file
if not os.path.exists(surface_clim_file):
    print(f"MODIS surface climatology {surface_clim_file} not found! Automatically generating...")
    import subprocess as _sp
    _sp.run(
        [sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_surface_clim.py"), "--ncubes", str(N_CUBE)],
        check=False,
    )
if os.path.exists(surface_clim_file):
    _sc = np.load(surface_clim_file)
    d_monthly_alb = cp.asarray(_sc["albedo_monthly"].reshape(12, TOTAL_2D), dtype=cp.float32)
    d_snoalb      = cp.asarray(_sc["snoalb"].reshape(TOTAL_2D), dtype=cp.float32)
    d_t_deep      = cp.asarray(_sc["t_deep"].reshape(TOTAL_2D), dtype=cp.float32)
    _sc.close()
    del _sc
    d_alb_bare = cp.zeros(TOTAL_2D, dtype=cp.float32)
    has_monthly_alb = True
    m0_a, m1_a, w_a = update_vegetation_calendar(START_DAY_OF_YEAR)
    _l_msk = (d_landmask > 0.5) & (d_landmask < 1.5) & (d_soil_type != 16)
    print(f"  Loaded MODIS Surface Climatology ({surface_clim_file}): Months {m0_a+1:2d} -> {m1_a+1:2d} (w={w_a:.3f})")
    if int(cp.sum(_l_msk)) > 0:
        print(f"    Snow-free albedo (land): mean={float(cp.mean(d_alb_bare[_l_msk])):.3f} [{float(cp.min(d_alb_bare[_l_msk])):.3f}, {float(cp.max(d_alb_bare[_l_msk])):.3f}]")
        print(f"    SNOALB (land):           mean={float(cp.mean(d_snoalb[_l_msk])):.3f} [{float(cp.min(d_snoalb[_l_msk])):.3f}, {float(cp.max(d_snoalb[_l_msk])):.3f}]")
        print(f"    T_deep (land):           mean={float(cp.mean(d_t_deep[_l_msk])):.1f} K [{float(cp.min(d_t_deep[_l_msk])):.1f}, {float(cp.max(d_t_deep[_l_msk])):.1f}]")
    del _l_msk

# 4. Initialize Atmosphere & Surface
has_init_tsurf = False
if args.init_analysis and os.path.exists(args.init_analysis):
    print(f"Loading real atmospheric initial analysis from: {args.init_analysis}...")
    init_data = np.load(args.init_analysis)
    _npz_vp = str(init_data["vert_profile"]).strip().lower() if "vert_profile" in init_data else "default"
    if _npz_vp != VERT_PROFILE:
        raise ValueError(f"Vertical profile mismatch: {args.init_analysis} was built with profile='{_npz_vp}', but running with '{VERT_PROFILE}'. Pass --vert_profile {_npz_vp} to run it, or re-ingest with ingest_analysis.py.")
    if "A_half" in init_data and "B_half" in init_data:
        _a_diff = float(np.max(np.abs(np.asarray(init_data["A_half"], dtype=np.float32) - A_half_np)))
        if _a_diff > 50.0:
            print(f"  [Vertical Coord Note] {args.init_analysis} A_half differs by {_a_diff:.0f} Pa from current vertical_coords.py; re-run ingest_analysis.py for exact high-mountain alignment.")
    else:
        print(f"  [Vertical Coord Note] {args.init_analysis} predates Phase 1A monotonic L90 hybrid coords; re-run ingest_analysis.py before operational runs.")
    has_init_tsurf = ("tsurf" in init_data)
    cp.copyto(d_phis,         cp.asarray(init_data["phis"].reshape(-1), dtype=cp.float32))
    cp.divide(d_phis, GRAV, out=d_h_topo)
    cp.copyto(d_ps,           cp.asarray(init_data["ps"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_tsurf,        cp.asarray(init_data["tsurf"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_tsoil,        cp.asarray(init_data["tsoil"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_smoist,       cp.asarray(init_data["smoist"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_snow_water,   cp.asarray(init_data["snow_water"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_ice_fraction, cp.asarray(init_data["ice_fraction"].reshape(-1), dtype=cp.float32))
    if "soil_type" in init_data:
        cp.copyto(d_soil_type, cp.asarray(init_data["soil_type"].reshape(-1), dtype=cp.int32))
    cp.copyto(d_theta, cp.asarray(init_data["theta"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_qv,    cp.asarray(init_data["qv"].reshape(-1), dtype=cp.float32))
    if "qc" in init_data: copy_from_f32(d_qc, init_data["qc"].reshape(-1))
    if "qi" in init_data: copy_from_f32(d_qi, init_data["qi"].reshape(-1))
    if "qr" in init_data: copy_from_f32(d_qr, init_data["qr"].reshape(-1))
    if "qs" in init_data: copy_from_f32(d_qs, init_data["qs"].reshape(-1))
    if "snow_nc" in init_data: cp.copyto(d_snow_nc, cp.asarray(init_data["snow_nc"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_ua,    cp.asarray(init_data["ua"].reshape(-1), dtype=cp.float32))
    cp.copyto(d_ub,    cp.asarray(init_data["ub"].reshape(-1), dtype=cp.float32))

    src_str = str(init_data["source"]) if "source" in init_data else "operational"
    dt_str  = str(init_data["date_str"]) if "date_str" in init_data else "unknown"
    init_data.close()
    del init_data

    halo_scalar_3d_k(blocks_2d, threads, (d_h_topo, np.int32(1)))
    halo_scalar_3d_k(blocks_2d, threads, (d_phis, np.int32(1)))
    halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
    halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
    halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
    for _d_h in (d_qc, d_qi, d_qr, d_qs):
        halo_hydro_tbl_k(
            blocks_halo_tbl_3d, threads_halo_tbl,
            (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
             d_h_w00, d_h_w10, d_h_w01, d_h_w11, _d_h, np.int32(NZ))
        )
    halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
    hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
    cp.cuda.Stream.null.synchronize()

    # Mask Land Ice / Glaciers to zero in soil moisture
    is_ice_mask = (d_landmask > 1.5) | (d_soil_type == 16)
    for k_sm in range(4):
        d_smoist[k_sm * TOTAL_2D : (k_sm + 1) * TOTAL_2D] = cp.where(is_ice_mask, 0.0, d_smoist[k_sm * TOTAL_2D : (k_sm + 1) * TOTAL_2D])

    # Dynamic Column Mass Divergence Balancing to extinguish acoustic/Lamb shock at t=0
    print("Pre-conditioning analysis: balancing column mass divergence on GPU...")
    diag_3d_k(
        blocks_3d, threads,
        (d_ps, d_ua, d_ub, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
         d_flux_a, d_flux_b, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
         d_u_scaled_a, d_u_scaled_b, d_A_half, d_B_half, d_phis)
    )
    cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_A_half, d_B_half))
    rms_raw = float(cp.sqrt(cp.mean(d_rhs_ps**2))) * 36.0
    for _ in range(60):
        halo_scalar_3d_k(blocks_2d, threads, (d_rhs_ps, np.int32(1)))
        apply_bal_k(blocks_3d_in, threads, (d_rhs_ps, d_ua, d_ub, BAL_GAMMA_F32, np.int32(NZ)))
        halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
        diag_3d_k(
            blocks_3d, threads,
            (d_ps, d_ua, d_ub, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
             d_flux_a, d_flux_b, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
             d_u_scaled_a, d_u_scaled_b, d_A_half, d_B_half, d_phis)
        )
        cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_A_half, d_B_half))
    rms_bal = float(cp.sqrt(cp.mean(d_rhs_ps**2))) * 36.0
    print(f"Analysis balanced: |dps/dt| RMS reduced from {rms_raw:.2f} hPa/h to {rms_bal:.2f} hPa/h.")

    print(f"Real analysis state loaded successfully! Source: {src_str}, Date: {dt_str}")
else:
    d_h_tmp = cp.zeros(TOTAL_2D, dtype=cp.float32)
    halo_scalar_3d_k(blocks_2d, threads, (d_h_topo, np.int32(1)))
    # Harmonized 1-pass 2dx Nyquist filter + strict ocean clamping (0 m sea) for all resolutions
    smooth_oro_k(blocks_2d_in, threads, (d_h_topo, d_h_tmp))
    d_h_topo[:] = cp.where(d_landmask > 0.5, d_h_tmp, cp.float32(0.0))
    halo_scalar_3d_k(blocks_2d, threads, (d_h_topo, np.int32(1)))

    print("Initializing Real Earth Climatological Atmosphere & Surface...")
    d_phis = cp.asarray(GRAV * d_h_topo, dtype=cp.float32)
    init_earth_k(
        blocks_2d, threads,
        (d_ps, d_phis, d_h_topo, d_landmask, d_theta, d_qv, d_ua, d_ub,
         d_A_half, d_B_half)
    )
    halo_scalar_3d_k(blocks_2d, threads, (d_phis, np.int32(1)))
    halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
    halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
    halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
    halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
    hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
    cp.cuda.Stream.null.synchronize()

    # Initialize 4-Layer Soil Column & Hydrology
    lsm_init_k(blocks_2d_in, threads, (d_lat, d_h_topo, d_landmask, d_soil_type, d_tsurf, d_tsoil, d_smoist, d_snow_water, d_ice_fraction, np.float32(START_DAY_OF_YEAR), d_fveg))
    cp.cuda.Stream.null.synchronize()

# ==============================================================================
# 4a-ens. ENSEMBLE INITIAL CONDITION PERTURBATIONS & RE-BALANCING
# ==============================================================================
if args.ic_perturb > 0.0:
    from src.ensemble import apply_ic_perturbations
    print(f"\nApplying smooth ensemble IC perturbations (seed={args.seed}, scale={args.ic_perturb:.2f})...")
    ens_ic_info = apply_ic_perturbations(
        d_ps, d_theta, d_qv, d_ua, d_ub, d_tsurf, d_smoist,
        d_landmask, d_soil_type, d_ice_fraction,
        A_half_np, B_half_np,
        seed=args.seed,
        ic_scale=args.ic_perturb,
        t_std=args.ic_t_std,
        u_std=args.ic_u_std,
        q_rel=args.ic_q_rel,
        sst_std=args.ic_sst_std,
        sm_rel=args.ic_sm_rel,
        perturb_ocean_sst=True,
        n_cube=N_CUBE,
    )
    if ens_ic_info is not None:
        if (not args.couple_ocean) and (ens_ic_info["d_sst_delta"] is not None):
            open_ocn = (d_landmask < 0.5) & (d_ice_fraction < 0.15)
            for k_sl in range(1, 4):
                sl_t = d_tsoil[k_sl * TOTAL_2D : (k_sl + 1) * TOTAL_2D]
                sl_t[:] = cp.where(open_ocn, cp.clip(sl_t + ens_ic_info["d_sst_delta"], 271.35, 308.5), sl_t)

        halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
        halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
        halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
        hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
        diag_3d_k(
            blocks_3d, threads,
            (d_ps, d_ua, d_ub, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
             d_flux_a, d_flux_b, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
             d_u_scaled_a, d_u_scaled_b, d_A_half, d_B_half, d_phis)
        )
        cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_A_half, d_B_half))
        for _ in range(60):
            halo_scalar_3d_k(blocks_2d, threads, (d_rhs_ps, np.int32(1)))
            apply_bal_k(blocks_3d_in, threads, (d_rhs_ps, d_ua, d_ub, BAL_GAMMA_F32, np.int32(NZ)))
            halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
            diag_3d_k(
                blocks_3d, threads,
                (d_ps, d_ua, d_ub, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
                 d_flux_a, d_flux_b, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
                 d_u_scaled_a, d_u_scaled_b, d_A_half, d_B_half, d_phis)
            )
            cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_A_half, d_B_half))
        rms_ens_bal = float(cp.sqrt(cp.mean(d_rhs_ps**2))) * 36.0
        print(f"  Perturbed IC stats: dT_rms={ens_ic_info['dT_rms']:.2f} K (max {ens_ic_info['dT_max']:.2f} K), "
              f"dU_rms={ens_ic_info['u_std_target']:.2f} m/s, SST_rms={ens_ic_info['sst_rms']:.2f} K | "
              f"Balanced |dps/dt|={rms_ens_bal:.2f} hPa/h")

# ==============================================================================
# 4b. PROGNOSTIC SNOWPACK STATE INITIALIZATION (rho, base albedo, T_snow, W_liq)
# ==============================================================================
_is_ice_init = (d_landmask > 1.5) | (d_soil_type == 16)
_has_snow_init = (d_landmask > 0.5) & (d_snow_water > 0.05)
d_snow_rho[:] = cp.where(
    _is_ice_init, 450.0,
    cp.where(_has_snow_init, cp.clip(110.0 + 190.0 * cp.tanh(d_snow_water / 150.0), 100.0, 400.0), 100.0),
)
if d_snoalb is not None:
    d_snow_albedo[:] = cp.where(
        _is_ice_init, 0.85,
        cp.where(_has_snow_init, cp.minimum(cp.float32(0.78), d_snoalb), d_snoalb),
    )
else:
    d_snow_albedo[:] = cp.where(
        _is_ice_init, 0.85,
        cp.where(_has_snow_init, 0.78, 0.84),
    )
if d_alb_bare is not None:
    _h_sn_i = d_snow_water / cp.maximum(d_snow_rho, 70.0)
    _tm_i = cp.where(_is_ice_init, 0.0, cp.clip((0.80 - d_snoalb) / 0.55, 0.0, 1.0)) if d_snoalb is not None else cp.zeros_like(d_f_woody)
    _cm_i = cp.where(_is_ice_init, 0.0, cp.maximum(d_f_woody, 0.75 * _tm_i))
    _h_crit_i = 0.10 * (1.0 + 2.5 * _cm_i)
    _fs_max_i = cp.where(_is_ice_init, 1.0, cp.clip(1.0 - 0.62 * _cm_i, 0.20, 1.0))
    _f_sn_i = cp.where(_is_ice_init, 1.0, cp.clip(cp.tanh(_h_sn_i / _h_crit_i), 0.0, _fs_max_i))
    _sn_cap_i = cp.where(_is_ice_init, 0.85, cp.clip(((d_snoalb if d_snoalb is not None else 0.84) - (1.0 - _fs_max_i) * d_alb_bare) / cp.maximum(_fs_max_i, 0.20), 0.45, 0.85))
    _alb_l_i = (1.0 - _f_sn_i) * d_alb_bare + _f_sn_i * cp.minimum(d_snow_albedo, _sn_cap_i)
    d_albedo[:] = cp.where(_is_ice_init, 0.80, cp.where(d_landmask > 0.5, _alb_l_i, d_albedo))
    del _h_sn_i, _tm_i, _cm_i, _h_crit_i, _fs_max_i, _f_sn_i, _sn_cap_i, _alb_l_i
d_snow_t[:] = cp.minimum(d_tsurf, 273.15)
d_snow_liq.fill(0.0)
del _is_ice_init, _has_snow_init

# ==============================================================================
# 4c. 2-WAY COUPLED 3D BAROCLINIC OCEAN & DYNAMIC SEA ICE INITIALIZATION
# ==============================================================================
ocean_model = None
N_OCEAN_COUPLE = 1
d_acc_tau_a     = None
d_acc_tau_b     = None
d_acc_q_sw      = None
d_acc_q_nonsw   = None
d_acc_q_net_ice = None
d_acc_emp       = None
d_acc_snow_rate = None
d_acc_evap_ice  = None
ocean_accum_count = 0
d_tsurf_ocn_curr = None
d_alb_ocn_curr   = None
d_ice_ocn_curr   = None
ocn_mask_gpu     = (d_landmask < 0.5)

if args.couple_ocean and not args.no_physics:
    ocean_grid_file = f"output/ocean_grid_c{N_CUBE}.npz"
    ocean_grid_bin  = f"grid_c{N_CUBE}.bin"
    if not os.path.exists(ocean_grid_file):
        print(f"Ocean grid archive {ocean_grid_file} not found! Automatically generating (ETOPO1 + NOAA WOA23)...")
        import subprocess as _sp
        _sp.run(
            [sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_ocean_grid.py"), "--ncube", str(N_CUBE), "--no_plot"],
            check=False,
        )
    if os.path.exists(ocean_grid_file):
        from src.ocean_3d import CZNM3DOcean
        dt_ocn = float(args.dt_ocean)
        N_OCEAN_COUPLE = max(1, int(round(dt_ocn / DT_DYN)))
        dt_ocn_actual = N_OCEAN_COUPLE * DT_DYN
        dt_ocn_2d = 15.0 if N_CUBE >= 300 else (20.0 if N_CUBE > 180 else 30.0)
        print(f"\n================================================================================")
        print(f"  INITIALIZING CZ-NM 2-WAY COUPLED 3D BAROCLINIC OCEAN & SEA ICE MODEL")
        print(f"================================================================================")
        print(f"  Baroclinic Step: dt_ocean = {dt_ocn_actual:.1f}s (every {N_OCEAN_COUPLE} atmospheric steps)")
        use_ocean_offload = (N_CUBE >= 300) if args.ocean_offload is None else bool(args.ocean_offload)
        _ocn_scratch = [d_flux_a, d_flux_b, d_div_3d, d_energy, d_ua_contra, d_ub_contra]
        _will_init_from_ana = bool(args.init_ocean_from_analysis and has_init_tsurf)
        ocean_model = CZNM3DOcean(
            dt_3d=dt_ocn_actual,
            dt_2d=dt_ocn_2d,
            grid_archive=ocean_grid_file,
            grid_bin=ocean_grid_bin,
            n_cube=N_CUBE,
            verbose=True,
            init_scratch_buffers=_ocn_scratch if use_ocean_offload else None,
            skip_init_balance=_will_init_from_ana,
        )
        ocn_mask_gpu = (d_landmask < 0.5) & (ocean_model.d_ocean_mask > 0.5) & (d_h_topo <= 15.0) & (d_h_topo >= -15.0)

        if _will_init_from_ana:
            sst_analysis_c = d_tsurf - 273.15
            ocean_ana_file = f"output/ocean_analysis_c{N_CUBE}.npz"
            if os.path.exists(ocean_ana_file):
                ocean_model.init_3d_from_ocean_analysis(
                    ocean_ana_file, sst_c=sst_analysis_c, ice_fraction=d_ice_fraction
                )
                print(f"  Ocean 3D subsurface T/S & sea-ice thickness initialized from live 3D analysis ({ocean_ana_file}).")
            else:
                ocean_model.init_surface_from_analysis(sst_analysis_c, d_ice_fraction, doy=START_DAY_OF_YEAR)
                print(f"  Ocean mixed layer successfully initialized from operational analysis SST & sea ice (DOY {START_DAY_OF_YEAR:.0f}).")

        d_acc_tau_a     = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_tau_b     = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_q_sw      = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_q_nonsw   = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_q_net_ice = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_emp       = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_snow_rate = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_acc_evap_ice  = cp.zeros(TOTAL_2D, dtype=cp.float32)

        # Synchronize Initial Ocean Surface Skin Temperature, Albedo, Sea Ice, and Per-Tile State
        # tsoil[0] = T_ice_K, tsoil[2] = alb_ice, tsoil[3] = T_sst_K (exact 2-tile mosaic coupling)
        d_tsurf_ocn_curr, d_alb_ocn_curr, d_ice_ocn_curr = ocean_model.get_coupled_surface_properties_gpu()
        d_t_sst_k_curr = ocean_model.get_sst_kelvin_gpu()
        d_t_ice_k_curr = ocean_model.get_ice_temp_kelvin_gpu()
        d_alb_ice_curr = ocean_model.get_ice_albedo_gpu()

        d_tsurf[:] = cp.where(ocn_mask_gpu, d_tsurf_ocn_curr, d_tsurf)
        d_albedo[:] = cp.where(ocn_mask_gpu, d_alb_ocn_curr, d_albedo)
        d_ice_fraction[:] = cp.where(ocn_mask_gpu, d_ice_ocn_curr, d_ice_fraction)
        d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_t_ice_k_curr,   d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D])
        d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_tsurf_ocn_curr, d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D])
        d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_alb_ice_curr,   d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D])
        d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_t_sst_k_curr,   d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D])
        print(f"  Atmospheric surface state synchronized with 3D ocean initial condition (2-tile mosaic).")

        if use_ocean_offload:
            ocean_model.enable_pinned_offload(_ocn_scratch)
            cp.get_default_memory_pool().free_all_blocks()
    else:
        print(f"Warning: Ocean grid archive {ocean_grid_file} not found. Running with standalone slab ocean.")

# ==============================================================================
# 4c. 3D CLIMATOLOGICAL AEROSOL INITIALIZATION (Dust, Sea Salt, Sulfate, BC, OC)
# ==============================================================================
# 4a. 3D AEROSOL CLIMATOLOGY INGESTION & 12-MONTH S2S EMISSIONS
# ==============================================================================
enable_aerosol_gpu = np.int32(0)
has_monthly_aero   = False
d_monthly_dust     = None
d_monthly_so4      = None
d_monthly_bc       = None
d_monthly_oc       = None

def update_aerosol_calendar_sources(doy):
    """
    Evaluates fractional calendar position w between bounding months
    and linearly interpolates the active 2D emission buffers.
    """
    if not (enable_aerosol_gpu and has_monthly_aero):
        return 0, 0, 0.0
    doy = float(doy) % 365.0
    if doy < month_centers_np[0]:
        m0, m1 = 11, 0
        c0 = month_centers_np[11] - 365.0
        c1 = month_centers_np[0]
    elif doy >= month_centers_np[11]:
        m0, m1 = 11, 0
        c0 = month_centers_np[11]
        c1 = month_centers_np[0] + 365.0
    else:
        m0 = int(np.searchsorted(month_centers_np, doy, side="right") - 1)
        m1 = (m0 + 1) % 12
        c0 = month_centers_np[m0]
        c1 = month_centers_np[m1]
    
    w = float((doy - c0) / (c1 - c0))
    w0 = np.float32(1.0 - w)
    w1 = np.float32(w)
    cp.copyto(d_source_dust, w0 * d_monthly_dust[m0] + w1 * d_monthly_dust[m1])
    cp.copyto(d_source_so4,  w0 * d_monthly_so4[m0]  + w1 * d_monthly_so4[m1])
    cp.copyto(d_source_bc,   w0 * d_monthly_bc[m0]   + w1 * d_monthly_bc[m1])
    cp.copyto(d_source_oc,   w0 * d_monthly_oc[m0]   + w1 * d_monthly_oc[m1])
    return m0, m1, w

if not args.no_aerosol:
    aero_file = args.aerosol_file
    if not os.path.exists(aero_file):
        print(f"Aerosol climatology archive {aero_file} not found! Automatically generating...")
        import subprocess as _sp
        _aero_cmd = [
            sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_aerosol_clim.py"),
            "--ncube", str(N_CUBE),
            "--output", str(aero_file),
            "--monthly_output", str(args.aerosol_monthly_file),
            "--generate_monthly",
            "--no_plot",
        ]
        _sp.run(_aero_cmd, check=False)

    if os.path.exists(aero_file):
        print(f"\n================================================================================")
        print(f"       LOADING 3D AEROSOL CLIMATOLOGY FROM: {aero_file}")
        print(f"================================================================================")
        aero_data = np.load(aero_file)
        copy_from_f32(d_aero_dust, aero_data["tau_dust"].reshape(-1))
        copy_from_f32(d_aero_ss,   aero_data["tau_ss"].reshape(-1))
        copy_from_f32(d_aero_so4,  aero_data["tau_so4"].reshape(-1))
        copy_from_f32(d_aero_bc,   aero_data["tau_bc"].reshape(-1))
        copy_from_f32(d_aero_oc,   aero_data["tau_oc"].reshape(-1))

        # Baseline surface emission distributions for Phase 3 dynamic emissions
        cp.copyto(d_source_dust, cp.asarray(aero_data["aod_dust"].reshape(-1), dtype=cp.float32))
        cp.copyto(d_source_so4,  cp.asarray(aero_data["aod_so4"].reshape(-1),  dtype=cp.float32))
        cp.copyto(d_source_bc,   cp.asarray(aero_data["aod_bc"].reshape(-1),   dtype=cp.float32))
        cp.copyto(d_source_oc,   cp.asarray(aero_data["aod_oc"].reshape(-1),   dtype=cp.float32))
        enable_aerosol_gpu = np.int32(1)

        # Synchronize aerosol halos across cubed-sphere panel seams at t=0
        halo_5scalars_3d_k(blocks_3d, threads, (d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc, np.int32(NZ)))
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

        mean_aod_du  = float(np.mean(aero_data["aod_dust"]))
        mean_aod_ss  = float(np.mean(aero_data["aod_ss"]))
        mean_aod_so4 = float(np.mean(aero_data["aod_so4"]))
        mean_aod_bc  = float(np.mean(aero_data["aod_bc"]))
        mean_aod_oc  = float(np.mean(aero_data["aod_oc"]))
        mean_aod_tot = float(np.mean(aero_data["aod_total"]))
        print(f"  3D Aerosol Species Loaded into GPU VRAM (5 x {TOTAL_3D * 4 / (1024**2):.1f} MB):")
        print(f"    - Mineral Dust:      Mean AOD = {mean_aod_du:.4f} (Max: {float(np.max(aero_data['aod_dust'])):.3f})")
        print(f"    - Sea Salt:          Mean AOD = {mean_aod_ss:.4f} (Max: {float(np.max(aero_data['aod_ss'])):.3f})")
        print(f"    - Sulfate (SO4):     Mean AOD = {mean_aod_so4:.4f} (Max: {float(np.max(aero_data['aod_so4'])):.3f})")
        print(f"    - Black Carbon (BC): Mean AOD = {mean_aod_bc:.4f} (Max: {float(np.max(aero_data['aod_bc'])):.3f})")
        print(f"    - Organic Carbon:    Mean AOD = {mean_aod_oc:.4f} (Max: {float(np.max(aero_data['aod_oc'])):.3f})")
        print(f"    - Total Column AOD:  Mean AOD = {mean_aod_tot:.4f}")
        aero_data.close()
        del aero_data

        # Load 12-Month S2S Baseline Emission Climatology
        monthly_aero_file = args.aerosol_monthly_file
        if not os.path.exists(monthly_aero_file):
            print(f"  Monthly aerosol climatology {monthly_aero_file} not found! Automatically generating...")
            import subprocess as _sp
            _aero_cmd = [
                sys.executable, os.path.join(os.path.dirname(__file__), "tools", "build_aerosol_clim.py"),
                "--ncube", str(N_CUBE),
                "--output", str(aero_file),
                "--monthly_output", str(monthly_aero_file),
                "--generate_monthly",
                "--no_plot",
            ]
            _sp.run(_aero_cmd, check=False)

        if os.path.exists(monthly_aero_file):
            monthly_data = np.load(monthly_aero_file)
            d_monthly_dust = cp.asarray(monthly_data["source_dust"], dtype=cp.float32)
            d_monthly_so4  = cp.asarray(monthly_data["source_so4"],  dtype=cp.float32)
            d_monthly_bc   = cp.asarray(monthly_data["source_bc"],   dtype=cp.float32)
            d_monthly_oc   = cp.asarray(monthly_data["source_oc"],   dtype=cp.float32)
            monthly_data.close()
            del monthly_data
            has_monthly_aero = True
            print(f"  Loaded 12-Month S2S Emission Climatology into GPU VRAM (4 x 12 x {TOTAL_2D * 4 / (1024**2):.1f} MB)")
            m0_init, m1_init, w_init = update_aerosol_calendar_sources(START_DAY_OF_YEAR)
            print(f"  Initialized S2S Calendar Sources for DOY {START_DAY_OF_YEAR:.1f}: Blended Months {m0_init+1} -> {m1_init+1} (w={w_init:.3f})")
    else:
        print(f"Warning: Could not load {aero_file}; running with background aerosol profile.")

# ==============================================================================
# 4b. FULL DIABATIC DIGITAL FILTER INITIALIZATION (DFI)
# ==============================================================================
if args.dfi_hours > 0.0:
    n_12h = max(1, int(round(12.0 * 3600.0 / DT_DYN)))
    n_6h  = max(1, int(round((args.dfi_hours - 12.0) * 3600.0 / DT_DYN))) if args.dfi_hours > 12.0 else 0
    w_12h = np.ones(n_12h + 1, dtype=np.float64)
    w_6h  = np.ones(n_6h + 1, dtype=np.float64)
    dfi_weights = np.convolve(w_12h, w_6h)
    dfi_weights /= np.sum(dfi_weights)
    DFI_STEPS = len(dfi_weights) - 1

    print(f"Running {DFI_STEPS * DT_DYN / 3600.0:.1f}-hour Full Diabatic DFI ({DFI_STEPS} steps)...")
    t_dfi = time.perf_counter()

    # Save initial snowpack SWE and aerosol climatology so DFI spin-up does not alter them
    d_snow_water_init  = d_snow_water.copy()
    d_snow_rho_init    = d_snow_rho.copy()
    d_snow_albedo_init = d_snow_albedo.copy()
    d_snow_t_init      = d_snow_t.copy()
    d_snow_liq_init    = d_snow_liq.copy()
    d_tsurf_init      = d_tsurf.copy()
    d_tsoil_init      = d_tsoil.copy()
    d_smoist_init     = d_smoist.copy()
    d_albedo_init     = d_albedo.copy()
    d_ice_frac_init   = d_ice_fraction.copy()
    d_aero_dust_init = d_aero_dust.copy() if enable_aerosol_gpu else None
    d_aero_ss_init   = d_aero_ss.copy()   if enable_aerosol_gpu else None
    d_aero_so4_init  = d_aero_so4.copy()  if enable_aerosol_gpu else None
    d_aero_bc_init   = d_aero_bc.copy()   if enable_aerosol_gpu else None
    d_aero_oc_init   = d_aero_oc.copy()   if enable_aerosol_gpu else None

    d_ps_dfi    = cp.zeros_like(d_ps)
    d_theta_dfi = cp.zeros_like(d_theta)
    d_qv_dfi    = cp.zeros_like(d_qv)
    d_qc_dfi    = cp.zeros_like(d_qc)
    d_qi_dfi    = cp.zeros_like(d_qi)
    d_ua_dfi    = cp.zeros_like(d_ua)
    d_ub_dfi    = cp.zeros_like(d_ub)

    for s_dfi in range(DFI_STEPS + 1):
        w_dfi = np.float32(dfi_weights[s_dfi])
        d_ps_dfi    += w_dfi * d_ps
        d_theta_dfi += w_dfi * d_theta
        d_qv_dfi    += w_dfi * d_qv
        d_qc_dfi    += w_dfi * d_qc
        d_qi_dfi    += w_dfi * d_qi
        d_ua_dfi    += w_dfi * d_ua
        d_ub_dfi    += w_dfi * d_ub

        if s_dfi == DFI_STEPS:
            break

        # Run physics inside DFI so PBL, clouds, OLR, and surface fluxes spin up before Step 0
        if not args.no_physics:
            if s_dfi % RAD_STEP == 0:
                dfi_time_sec = s_dfi * DT_DYN + 0.5 * DT_RAD
                dfi_doy = START_DAY_OF_YEAR + dfi_time_sec / 86400.0
                dfi_utc = (START_UTC_SEC + dfi_time_sec) % 86400.0
                radiation_warp_k(
                    blocks_rad_warp, threads_rad_warp,
                    (d_lon, d_lat, d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_albedo, d_tsurf,
                     d_A_half, d_B_half, d_rthraten, d_swdown, d_lwdown, d_olr,
                     np.float32(dfi_doy), np.float32(dfi_utc), np.int32(1),
                     enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
                     d_landmask, d_ice_fraction)
                )
            if s_dfi % PHYS_STEP == 0:
                apply_rad_k(blocks_3d_in32, threads_32, (d_theta, d_rthraten, np.float32(DT_PHYS)))
                hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
                d_precip_step.fill(0.0)
                d_snow_step.fill(0.0)
                pbl_lsm_coupled_k(
                    blocks_2d_in, threads,
                    (d_lat, d_h_topo, d_ps, d_phis, d_landmask, d_soil_type, d_albedo, d_z0, d_h_std,
                     d_swdown, d_lwdown, d_precip_step, d_phi, d_temp, d_qc,
                     d_g11_inv, d_g22_inv, d_g12_inv, d_A_half, d_B_half,
                     d_theta, d_qv, d_ua, d_ub,
                     d_tsurf, d_tsoil, d_smoist, d_snow_water, d_qsurf,
                     d_hpbl, d_hfx, d_qfx, d_ghfx, d_ustar, d_gwd_tau, d_ice_fraction,
                     np.float32(DT_PHYS), np.float32(START_DAY_OF_YEAR), np.int32(1),
                     np.int32(1 if ocean_model is not None else 0),
                     enable_aerosol_gpu, d_aero_dust, d_aero_bc,
                     d_fveg, d_lai,
                     ocean_model.d_ocean_mask if ocean_model is not None else d_h_topo,
                     d_f_woody, d_snow_step, d_snow_rho, d_snow_albedo, d_snow_t, d_snow_liq,
                     d_w_can, d_runoff, d_tau_sfc_a, d_tau_sfc_b, d_q_net_ice, d_evap_ocn,
                     d_alb_bare if d_alb_bare is not None else np.uintp(0),
                     d_snoalb   if d_snoalb   is not None else np.uintp(0),
                     d_t_deep   if d_t_deep   is not None else np.uintp(0))
                )
                hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
                cumulus_tiedtke_k(
                    blocks_2d_in, threads,
                    (d_ps, d_phi, d_phis, d_A_half, d_B_half,
                     d_landmask, d_hfx, d_qfx,
                     d_theta, d_qv, d_qc, d_qi, d_rain_cv, np.float32(DT_PHYS), d_ua, d_ub)
                )
                micro_5class_k(
                    blocks_2d_in, threads,
                    (d_ps, d_A_half, d_B_half,
                     d_theta, d_qv, d_qc, d_qi, d_qr, d_qs,
                     d_rain_nc, d_snow_nc, np.float32(DT_PHYS),
                     enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc)
                )
                halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
                halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
                halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
                halo_scalar_3d_k(blocks_3d, threads, (d_qc, np.int32(NZ)))
                halo_scalar_3d_k(blocks_3d, threads, (d_qi, np.int32(NZ)))
                halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
                hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

        cp.copyto(d_ps_base, d_ps)
        cp.copyto(d_theta_base, d_theta)
        cp.copyto(d_qv_base, d_qv)
        cp.copyto(d_qc_base, d_qc)
        cp.copyto(d_qi_base, d_qi)
        cp.copyto(d_ua_base, d_ua)
        cp.copyto(d_ub_base, d_ub)

        nu_div_dfi = np.float32(3100000.0 * min(1.0, 90.0 / DT_DYN) * GRID_SCALE_160_2)
        for w_stage in [1.0 / 3.0, 1.0 / 2.0, 1.0]:
            dt_sub = np.float32(w_stage * DT_DYN)
            diag_3d_k(
                blocks_3d, threads,
                (d_ps, d_ua, d_ub, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
                 d_flux_a, d_flux_b, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
                 d_u_scaled_a, d_u_scaled_b, d_A_half, d_B_half, d_phis)
            )
            cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_A_half, d_B_half))
            div_3d_k(blocks_3d_in, threads, (d_sqrtG, d_u_scaled_a, d_u_scaled_b, d_div_3d))
            halo_scalar_3d_k(blocks_3d, threads, (d_div_3d, np.int32(NZ)))

            rhs_3d_k(
                blocks_3d_in, threads,
                (d_lat, d_sqrtG, d_ps, d_theta, d_qv, d_temp, d_ua, d_ub,
                 d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d,
                 d_rhs_th, d_rhs_qv, d_rhs_ua, d_rhs_ub, d_A_half, d_B_half, nu_div_dfi, d_phis)
            )
            advect_tracer_k(blocks_3d_in, threads, (d_ua_contra, d_ub_contra, d_sdot, d_ps, d_A_half, d_B_half, d_qc, d_rhs_qc))
            advect_tracer_k(blocks_3d_in, threads, (d_ua_contra, d_ub_contra, d_sdot, d_ps, d_A_half, d_B_half, d_qi, d_rhs_qi))

            rk3_3d_k(blocks_2d_in, threads, (d_ps_base, d_rhs_ps, d_ps, dt_sub, np.int32(1)))
            rk3_3d_k(blocks_3d_in, threads, (d_theta_base, d_rhs_th, d_theta, dt_sub, np.int32(NZ)))
            rk3_3d_k(blocks_3d_in, threads, (d_qv_base, d_rhs_qv, d_qv, dt_sub, np.int32(NZ)))
            rk3_3d_k(blocks_3d_in, threads, (d_qc_base, d_rhs_qc, d_qc, dt_sub, np.int32(NZ)))
            rk3_3d_k(blocks_3d_in, threads, (d_qi_base, d_rhs_qi, d_qi, dt_sub, np.int32(NZ)))
            rk3_3d_k(blocks_3d_in, threads, (d_ua_base, d_rhs_ua, d_ua, dt_sub, np.int32(NZ)))
            rk3_3d_k(blocks_3d_in, threads, (d_ub_base, d_rhs_ub, d_ub, dt_sub, np.int32(NZ)))

            halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
            halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
            halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
            halo_scalar_3d_k(blocks_3d, threads, (d_qc, np.int32(NZ)))
            halo_scalar_3d_k(blocks_3d, threads, (d_qi, np.int32(NZ)))
            halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
            hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

    # Restore time-filtered balanced state and reset precipitation accumulators for t=0
    cp.copyto(d_ps, d_ps_dfi)
    cp.copyto(d_theta, d_theta_dfi)
    cp.copyto(d_qv, d_qv_dfi)
    cp.copyto(d_qc, d_qc_dfi)
    cp.copyto(d_qi, d_qi_dfi)
    cp.copyto(d_ua, d_ua_dfi)
    cp.copyto(d_ub, d_ub_dfi)
    cp.copyto(d_snow_water, d_snow_water_init)
    cp.copyto(d_snow_rho, d_snow_rho_init)
    cp.copyto(d_snow_albedo, d_snow_albedo_init)
    cp.copyto(d_snow_t, d_snow_t_init)
    cp.copyto(d_snow_liq, d_snow_liq_init)
    del d_snow_rho_init, d_snow_albedo_init, d_snow_t_init, d_snow_liq_init
    cp.copyto(d_tsurf, d_tsurf_init)
    cp.copyto(d_tsoil, d_tsoil_init)
    cp.copyto(d_smoist, d_smoist_init)
    cp.copyto(d_albedo, d_albedo_init)
    cp.copyto(d_ice_fraction, d_ice_frac_init)
    d_w_can.fill(0.0)
    d_runoff.fill(0.0)
    del d_tsurf_init, d_tsoil_init, d_smoist_init, d_albedo_init, d_ice_frac_init
    d_qr.fill(0.0)
    d_qs.fill(0.0)
    d_rain_nc.fill(0.0)
    d_snow_nc.fill(0.0)
    d_rain_cv.fill(0.0)
    d_precip_tot_prev.fill(0.0)
    d_snow_nc_prev.fill(0.0)
    if enable_aerosol_gpu:
        cp.copyto(d_aero_dust, d_aero_dust_init)
        cp.copyto(d_aero_ss,   d_aero_ss_init)
        cp.copyto(d_aero_so4,  d_aero_so4_init)
        cp.copyto(d_aero_bc,   d_aero_bc_init)
        cp.copyto(d_aero_oc,   d_aero_oc_init)
        del d_aero_dust_init, d_aero_ss_init, d_aero_so4_init, d_aero_bc_init, d_aero_oc_init
    del d_ps_dfi, d_theta_dfi, d_qv_dfi, d_qc_dfi, d_qi_dfi, d_ua_dfi, d_ub_dfi, d_snow_water_init

    halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
    halo_scalar_3d_k(blocks_3d, threads, (d_theta, np.int32(NZ)))
    halo_scalar_3d_k(blocks_3d, threads, (d_qv, np.int32(NZ)))
    halo_scalar_3d_k(blocks_3d, threads, (d_qc, np.int32(NZ)))
    halo_scalar_3d_k(blocks_3d, threads, (d_qi, np.int32(NZ)))
    halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
    hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
    cp.cuda.Stream.null.synchronize()
    print(f"Full Diabatic DFI completed in {time.perf_counter() - t_dfi:.2f} s — model spun up and balanced.")

# Calculate baseline total dry air mass for seasonal mass fixer
d_inner_sqrtG = d_sqrtG.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]
d_inner_sqrtG_f64 = d_inner_sqrtG.astype(cp.float64)
d_ps_inner = d_ps.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]
base_dry_mass = float(cp.sum((d_ps_inner.astype(cp.float64) - 100.0) * d_inner_sqrtG_f64))
print(f"Baseline Global Dry Air Mass: {base_dry_mass:.6e} Pa*m2")

mempool = cp.get_default_memory_pool()
mempool.free_all_blocks()
vram_alloc_mb = mempool.used_bytes() / (1024 ** 2)
free_b, total_b = cp.cuda.Device().mem_info
vram_device_used_gb = (total_b - free_b) / (1024 ** 3)
vram_device_total_gb = total_b / (1024 ** 3)
print(f"GPU VRAM Allocated: {vram_alloc_mb:.1f} MB (Device total used: {vram_device_used_gb:.2f} / {vram_device_total_gb:.2f} GB)")

# Station Indices
lon_np = np.degrees(cp.asnumpy(d_lon))
lat_np = np.degrees(cp.asnumpy(d_lat))

dist_itcz = (lon_np - 150.0)**2 + (lat_np - 0.0)**2
itcz_idx = int(np.argmin(dist_itcz))

dist_amz = (lon_np - (-60.0))**2 + (lat_np - (-3.0))**2
amz_idx = int(np.argmin(dist_amz))

dist_aus = (lon_np - 133.0)**2 + (lat_np - (-24.0))**2
aus_idx = int(np.argmin(dist_aus))

dist_prg = (lon_np - 14.4)**2 + (lat_np - 50.1)**2
prg_idx = int(np.argmin(dist_prg))

print(f"Station ITCZ (Pacific Warm Pool): Lon={lon_np[itcz_idx]:.1f}°E, Lat={lat_np[itcz_idx]:.1f}°N")
print(f"Station Amazon Rainforest:       Lon={lon_np[amz_idx]:.1f}°E, Lat={lat_np[amz_idx]:.1f}°N")
print(f"Station Australian Desert:       Lon={lon_np[aus_idx]:.1f}°E, Lat={lat_np[aus_idx]:.1f}°N")
print(f"Station Central Europe (Prague): Lon={lon_np[prg_idx]:.1f}°E, Lat={lat_np[prg_idx]:.1f}°N")

# Tracking History Arrays
history_time_days  = []
history_min_ps     = []
history_max_ps     = []
history_max_wind   = []
history_max_sdot   = []
history_mass_err   = []
history_mean_rain  = []
history_itcz_rain  = []
history_amz_rain   = []
history_aus_rain   = []
history_cfl_adv_h  = []
history_cfl_adv_v  = []
history_cfl_wave_h = []
history_cfl_eff_2d = []
history_aero_tot   = []
history_dust_tot   = []

# Minimum physical grid spacing on Cubed Sphere (m) & vertical coordinate layer spacing
DX_MIN = 44440.0 * GRID_SCALE_160 # meters (at panel corners: 44.44 km at C160, 27.78 km at C256)
eta_interfaces = (np.arange(NZ + 1, dtype=np.float32) / NZ)**1.9
d_eta_np = np.diff(eta_interfaces)
d_eta_gpu = cp.asarray(d_eta_np[:, None], dtype=cp.float32)

OUT_DEG = float(args.out_deg) if args.out_deg is not None else (0.25 if N_CUBE >= 220 else 0.5)

# Initialize NetCDF4 Exporter (reuse dead RK3 flux buffers as d_ulon/d_vlat scratch -> saves 2 x TOTAL_3D VRAM)
# + automatic live step-by-step WRFWEB Global WebGL streaming for unperturbed deterministic runs
exporter = None
global_wrfweb = None
if not args.no_netcdf:
    _init_date8 = (
        dt_str[:8]
        if ("dt_str" in locals() and isinstance(dt_str, str) and len(dt_str) >= 8 and dt_str[:8].isdigit())
        else None
    )
    _init_date_arg = f"{_init_date8}{START_CYCLE_HR:02d}" if _init_date8 else None
    _plev_out = [850.0, 700.0, 500.0, 300.0, 200.0, 50.0, 10.0]

    _auto_wrfweb = (
        (args.ic_perturb == 0.0)
        and (args.sppt_std == 0.0)
        and (int(args.profile_steps) == 0)
    )
    _want_wrfweb = _auto_wrfweb if args.wrfweb_inline is None else bool(args.wrfweb_inline)
    if _want_wrfweb and args.wrfweb_dir and os.path.isfile(os.path.join(args.wrfweb_dir, "wrfweb_global_inline.py")):
        try:
            if args.wrfweb_dir not in sys.path:
                sys.path.insert(0, args.wrfweb_dir)
            from wrfweb_global_inline import InlineGlobalWRFWEBExporter
            _init_dt_live = CZNMNetCDFExporter._parse_init_date(_init_date_arg)
            _date_tag_live = _init_dt_live.strftime("%Y%m%d")
            _cyc_tag_live = _init_dt_live.strftime("%H")
            _rid_base = args.wrfweb_run_id or (
                f"cznm_c{N_CUBE}_{_date_tag_live}_{_cyc_tag_live}z"
                if N_CUBE >= 220
                else f"cznm_{_date_tag_live}_{_cyc_tag_live}z"
            )
            _lats_live = np.arange(-90.0, 90.0 + 1e-5, OUT_DEG, dtype=np.float32)
            _lons_live = np.arange(-180.0, 180.0, OUT_DEG, dtype=np.float32)
            global_wrfweb = InlineGlobalWRFWEBExporter(
                run_id_base=_rid_base,
                init_dt=_init_dt_live,
                lats=_lats_live,
                lons=_lons_live,
                plev_hpa=np.array(_plev_out, dtype=np.float32),
                n_cube=N_CUBE,
                n_lev=NZ,
                target_days=SIM_DAYS,
                out_schedule=args.out_schedule,
                is_experimental=bool(args.wrfweb_experimental),
                exp_desc=str(args.wrfweb_exp_desc or ""),
            )
        except Exception as _werr:
            print(f"  [WRFWEB Global Live] Disabled ({_werr})", flush=True)
            global_wrfweb = None

    exporter = CZNMNetCDFExporter(
        output_dir=args.nc_dir,
        filename=args.nc_file,
        dlat_deg=OUT_DEG,
        dlon_deg=OUT_DEG,
        plev_hpa=_plev_out,
        zlib=True,
        complevel=2,
        init_date=_init_date_arg,
        n_cube=N_CUBE,
        d_ulon_scratch=d_flux_a,
        d_vlat_scratch=d_flux_b,
        bf16_level=BF16_LEVEL,
        on_step_callback=(global_wrfweb.export_step if global_wrfweb is not None else None),
    )

# Initial Radiation Step
print("\nExecuting initial radiation step (RRTMG 2-stream)...")
radiation_warp_k(
    blocks_rad_warp, threads_rad_warp,
    (d_lon, d_lat, d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_albedo, d_tsurf,
     d_A_half, d_B_half, d_rthraten, d_swdown, d_lwdown, d_olr,
     np.float32(START_DAY_OF_YEAR), np.float32(START_UTC_SEC), np.int32(1),
     enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
     d_landmask, d_ice_fraction)
)
cp.cuda.Stream.null.synchronize()

sppt_perturber = None
if args.sppt_std > 0.0 and not args.no_physics:
    from src.ensemble import SPPTPerturber
    sppt_perturber = SPPTPerturber(
        A_half_np, B_half_np,
        sppt_std=args.sppt_std,
        tau_hours=args.sppt_tau_hours,
        lcorr_km=args.sppt_lcorr_km,
        seed=args.seed,
        n_cube=N_CUBE,
    )
    print(f"SPPT Stochastic Physics Enabled: std={args.sppt_std:.2f}, tau={args.sppt_tau_hours:.1f}h, Lcorr={args.sppt_lcorr_km:.0f}km, seed={args.seed}")

print("\n================================================================================")
print("             STARTING MASTER 3D FULLY COUPLED SEASONAL INTEGRATION")
print("================================================================================")

nest_bridge = None
nest_date_str = (dt_str[:8] if ("dt_str" in locals() and isinstance(dt_str, str) and len(dt_str) >= 8 and dt_str[:8].isdigit()) else "20261122")
nest_init_str = f"{START_CYCLE_HR:02d}"
nest_lbc_dir_eff = None
NEST_LBC_STEPS = max(1, int(round(args.nest_lbc_hours * 3600.0 / DT_DYN)))
NEST_MAX_HOURS = min(int(args.nest_hours), int(round(args.days * 24.0)))
if args.nest_eu:
    from tools.nest_lbc_bridge import GlobalNestLBCBridge
    _nest_prof = str(args.nest_profile).strip().lower()
    nest_lbc_dir_eff = os.path.abspath(args.nest_lbc_dir or os.path.join(str(default_lbc_root()), _nest_prof, f"{nest_date_str}_{nest_init_str}Z"))
    nest_bridge = GlobalNestLBCBridge(
        lbc_out_dir=nest_lbc_dir_eff,
        n_cube=N_CUBE,
        g_halo=HALO,
        profile=_nest_prof,
    )
    t_lbc0 = nest_bridge.export_frame(
        fhour=0,
        d_ps=d_ps, d_h_topo=d_h_topo, d_tsurf=d_tsurf,
        d_sst=(cp.where(ocn_mask_gpu, ocean_model.get_coupled_skin_temp_gpu(), d_tsurf) if ocean_model is not None else None),
        d_smoist=d_smoist, d_snow_water=d_snow_water,
        d_phi=d_phi, d_temp=d_temp, d_qv=d_qv, d_ua=d_ua, d_ub=d_ub,
        d_g11_inv=d_g11_inv, d_g22_inv=d_g22_inv, d_g12_inv=d_g12_inv,
        d_lon=d_lon, d_lat=d_lat, d_A_half=d_A_half, d_B_half=d_B_half,
        halo_scalar_3d_k=halo_scalar_3d_k,
        d_ulon_scratch=d_flux_a, d_vlat_scratch=d_flux_b,
        d_tsoil=d_tsoil,
        d_landmask=d_landmask,
    )
    print(f"  [Offline Nest {_nest_prof.upper()}] Initialized LBC bridge ({nest_bridge.NX}x{nest_bridge.NY}x{nest_bridge.NZ_LAM}) -> {nest_lbc_dir_eff} (0..{NEST_MAX_HOURS}h every {args.nest_lbc_hours}h | t000 saved in {t_lbc0:.2f}s)")

us_nest_bridge = None
us_nest_lbc_dir_eff = None
US_NEST_MAX_HOURS = min(int(args.nest_us_hours), int(round(args.days * 24.0)))
if args.nest_us:
    from tools.nest_lbc_bridge import GlobalNestLBCBridge
    us_nest_lbc_dir_eff = os.path.abspath(args.nest_us_lbc_dir or os.path.join(str(default_lbc_root()), "us9km", f"{nest_date_str}_{nest_init_str}Z"))
    us_nest_bridge = GlobalNestLBCBridge(
        lbc_out_dir=us_nest_lbc_dir_eff,
        n_cube=N_CUBE,
        g_halo=HALO,
        profile="us9km",
    )
    t_us0 = us_nest_bridge.export_frame(
        fhour=0,
        d_ps=d_ps, d_h_topo=d_h_topo, d_tsurf=d_tsurf,
        d_sst=(cp.where(ocn_mask_gpu, ocean_model.get_coupled_skin_temp_gpu(), d_tsurf) if ocean_model is not None else None),
        d_smoist=d_smoist, d_snow_water=d_snow_water,
        d_phi=d_phi, d_temp=d_temp, d_qv=d_qv, d_ua=d_ua, d_ub=d_ub,
        d_g11_inv=d_g11_inv, d_g22_inv=d_g22_inv, d_g12_inv=d_g12_inv,
        d_lon=d_lon, d_lat=d_lat, d_A_half=d_A_half, d_B_half=d_B_half,
        halo_scalar_3d_k=halo_scalar_3d_k,
        d_ulon_scratch=d_flux_a, d_vlat_scratch=d_flux_b,
        d_tsoil=d_tsoil,
        d_landmask=d_landmask,
    )
    print(f"  [Offline Nest US9KM] Initialized LBC bridge ({us_nest_bridge.NX}x{us_nest_bridge.NY}x{us_nest_bridge.NZ_LAM}) -> {us_nest_lbc_dir_eff} (0..{US_NEST_MAX_HOURS}h every {args.nest_lbc_hours}h | t000 saved in {t_us0:.2f}s)")

_rk3_weights = (1.0 / 3.0, 1.0 / 2.0, 1.0)
_rk3_dt_subs = tuple(np.float32(w * DT_DYN) for w in _rk3_weights)
_nu_div_cur  = np.float32(3100000.0 * min(1.0, 90.0 / DT_DYN) * GRID_SCALE_160_2)
_nz_i32      = np.int32(NZ)
_dt_dyn_f32  = np.float32(DT_DYN)
_zero_f32    = np.float32(0.0)
_save_zero   = np.int32(0)
_null_ptr    = np.uint64(0)
_save_flags  = (np.int32(1), np.int32(0), np.int32(0))
_bot_lev     = NZ - 1
_A_bot_val   = float(d_A_half[_bot_lev] + d_A_half[_bot_lev + 1])
_B_bot_val   = float(d_B_half[_bot_lev] + d_B_half[_bot_lev + 1])

# G1: At BF16_LEVEL==0 (C160/C256), d_rhs_* are full FP32 buffers -> alias them as 3rd state buffer C
# so ALL 3 RK3 stages fuse directly without writing RHS to DRAM or launching rk3_step_8fields_ps_k (0 MB extra VRAM).
_use_3buf_stage1 = (BF16_LEVEL == 0) and (os.environ.get("CZNM_NO_3BUF_STAGE1", "0") != "1")
# G2: At N_CUBE<=160, 2D horizontal slices are 4x smaller than C320 and fit in the 48 MB L2 cache,
# so single-pass rhs_3d_fused_k and advect_4tracers_fused_k eliminate duplicate reads of ua_contra/ub_contra/sdot/ps.
_use_g2_fused    = (N_CUBE <= 160) and (os.environ.get("CZNM_NO_G2_FUSED", "0") != "1")
# G3b: Resolution-independent bit-exact dycore wins (C160/C256/C320, 0 MB extra VRAM):
#   1) cont_sdot_div_fused_k computes div_3d inside continuity (eliminates div_3d_contra_k reads of ua/ub/sqrtG)
#   2) advect_5tracers_vert_v2_k streams outer-k in registers (0 B local mem vs 1,424 B, 1.6x faster)
_use_g3_dycore   = (os.environ.get("CZNM_NO_G3_DYCORE", "0") != "1")

def _run_rk3_and_aerosol_kernels():
    # Zero-copy RK3:
    #   Stage 0: read A (t^n), fuse B = A + (dt/3)*RHS(A) directly (no rhs DRAM round-trip, no base copy!)
    #   Stage 1 (3-buf FP32, C160/C256): read B, fuse C = A + (dt/2)*RHS(B) directly into d_rhs_* (eliminates rk3_update!)
    #   Stage 1 (2-buf BF16, C320):      read B, write rhs, update B = A + (dt/2)*rhs
    #   Stage 2: read C (3-buf) or B (2-buf), fuse A = A + dt*RHS(in) directly (no rhs DRAM round-trip!)
    for stage in range(3):
        dt_sub = _rk3_dt_subs[stage]
        if stage == 0:
            ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (
                d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_ua, d_ub
            )
            ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (
                d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base
            )
            fused = True
        elif stage == 1:
            ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (
                d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base
            )
            if _use_3buf_stage1:
                ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (
                    d_rhs_ps, d_rhs_th, d_rhs_qv, d_rhs_qc, d_rhs_qi, d_rhs_qr, d_rhs_qs, d_rhs_ua, d_rhs_ub
                )
                fused = True
            else:
                ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (
                    d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base
                )
                fused = False
        else:
            if _use_3buf_stage1:
                ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (
                    d_rhs_ps, d_rhs_th, d_rhs_qv, d_rhs_qc, d_rhs_qi, d_rhs_qr, d_rhs_qs, d_rhs_ua, d_rhs_ub
                )
            else:
                ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (
                    d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base
                )
            ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (
                d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_ua, d_ub
            )
            fused = True

        diag_3d_k(
            blocks_3d_32, threads_32,
            (ps_in, ua_in, ub_in, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv,
             _null_ptr, _null_ptr, d_energy, d_energy_prime, d_ua_contra, d_ub_contra,
             _null_ptr, _null_ptr, d_A_half, d_B_half, d_phis)
        )
        if _use_g3_dycore:
            if fused:
                cont_sdot_div_fused_k(
                    blocks_2d_in_col, threads_2d_col,
                    (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, _null_ptr, d_ps, ps_out, dt_sub, d_sdot, d_div_3d, d_A_half, d_B_half)
                )
            else:
                cont_sdot_div_fused_k(
                    blocks_2d_in_col, threads_2d_col,
                    (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, d_rhs_ps, _null_ptr, _null_ptr, _zero_f32, d_sdot, d_div_3d, d_A_half, d_B_half)
                )
        else:
            if fused:
                cont_sdot_fused_k(
                    blocks_2d_in_col, threads_2d_col,
                    (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, _null_ptr, d_ps, ps_out, dt_sub, d_sdot, d_A_half, d_B_half)
                )
            else:
                cont_sdot_fused_k(
                    blocks_2d_in_col, threads_2d_col,
                    (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, d_rhs_ps, _null_ptr, _null_ptr, _zero_f32, d_sdot, d_A_half, d_B_half)
                )
            div_3d_contra_k(
                blocks_3d_in32, threads_32,
                (d_sqrtG, d_ua_contra, d_ub_contra, d_div_3d)
            )
        halo_scalar_cubic_tbl_k(
            blocks_halo_tbl_3d, threads_halo_tbl,
            (d_h_dst2, d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy, d_div_3d, _nz_i32)
        )
        precompute_pgf2d_k(
            blocks_2d_in_col, threads_2d_col,
            (ps_in, d_phis, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db)
        )
        if fused:
            th_b_arg = _null_ptr if stage == 0 else d_theta
            qv_b_arg = _null_ptr if stage == 0 else d_qv
            ua_b_arg = _null_ptr if stage == 0 else d_ua
            ub_b_arg = _null_ptr if stage == 0 else d_ub
            if _use_g2_fused:
                rhs_3d_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db,
                     th_in, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d,
                     _null_ptr, _null_ptr, _null_ptr, _null_ptr,
                     th_b_arg, th_out, qv_b_arg, qv_out, ua_b_arg, ua_out, ub_b_arg, ub_out,
                     d_A_half, d_B_half, _nu_div_cur, dt_sub, qc_in, qi_in, qr_in, qs_in)
                )
                advect_4tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qc_in, _null_ptr, d_qc, qc_out,
                     qi_in, _null_ptr, d_qi, qi_out,
                     qr_in, _null_ptr, d_qr, qr_out,
                     qs_in, _null_ptr, d_qs, qs_out,
                     ps_in, d_A_half, d_B_half, dt_sub)
                )
            else:
                rhs_scalars_fused_k(
                    blocks_3d_in32, threads_32,
                    (ps_in, th_in, qv_in, d_ua_contra, d_ub_contra, d_sdot,
                     _null_ptr, _null_ptr, th_b_arg, th_out, qv_b_arg, qv_out,
                     d_A_half, d_B_half, dt_sub)
                )
                rhs_momentum_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db,
                     qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d,
                     _null_ptr, _null_ptr, ua_b_arg, ua_out, ub_b_arg, ub_out,
                     d_A_half, d_B_half, _nu_div_cur, dt_sub, qc_in, qi_in, qr_in, qs_in)
                )
                advect_2tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qc_in, _null_ptr, d_qc, qc_out,
                     qi_in, _null_ptr, d_qi, qi_out,
                     ps_in, d_A_half, d_B_half, dt_sub)
                )
                advect_2tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qr_in, _null_ptr, d_qr, qr_out,
                     qs_in, _null_ptr, d_qs, qs_out,
                     ps_in, d_A_half, d_B_half, dt_sub)
                )
        else:
            if _use_g2_fused:
                rhs_3d_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db,
                     th_in, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d,
                     d_rhs_th, d_rhs_qv, d_rhs_ua, d_rhs_ub,
                     _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr,
                     d_A_half, d_B_half, _nu_div_cur, _zero_f32, qc_in, qi_in, qr_in, qs_in)
                )
                advect_4tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qc_in, d_rhs_qc, _null_ptr, _null_ptr,
                     qi_in, d_rhs_qi, _null_ptr, _null_ptr,
                     qr_in, d_rhs_qr, _null_ptr, _null_ptr,
                     qs_in, d_rhs_qs, _null_ptr, _null_ptr,
                     ps_in, d_A_half, d_B_half, _zero_f32)
                )
            else:
                rhs_scalars_fused_k(
                    blocks_3d_in32, threads_32,
                    (ps_in, th_in, qv_in, d_ua_contra, d_ub_contra, d_sdot,
                     d_rhs_th, d_rhs_qv, _null_ptr, _null_ptr, _null_ptr, _null_ptr,
                     d_A_half, d_B_half, _zero_f32)
                )
                rhs_momentum_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db,
                     qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d,
                     d_rhs_ua, d_rhs_ub, _null_ptr, _null_ptr, _null_ptr, _null_ptr,
                     d_A_half, d_B_half, _nu_div_cur, _zero_f32, qc_in, qi_in, qr_in, qs_in)
                )
                advect_2tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qc_in, d_rhs_qc, _null_ptr, _null_ptr,
                     qi_in, d_rhs_qi, _null_ptr, _null_ptr,
                     ps_in, d_A_half, d_B_half, _zero_f32)
                )
                advect_2tracers_fused_k(
                    blocks_3d_in32, threads_32,
                    (d_ua_contra, d_ub_contra, d_sdot,
                     qr_in, d_rhs_qr, _null_ptr, _null_ptr,
                     qs_in, d_rhs_qs, _null_ptr, _null_ptr,
                     ps_in, d_A_half, d_B_half, _zero_f32)
                )
            rk3_step_8fields_ps_k(
                blocks_3d_in32, threads_32,
                (d_ps, d_rhs_ps, ps_out,
                 d_theta, d_rhs_th, th_out,
                 d_qv, d_rhs_qv, qv_out,
                 d_qc, d_rhs_qc, qc_out,
                 d_qi, d_rhs_qi, qi_out,
                 d_qr, d_rhs_qr, qr_out,
                 d_qs, d_rhs_qs, qs_out,
                 d_ua, d_rhs_ua, ua_out,
                 d_ub, d_rhs_ub, ub_out,
                 dt_sub, _save_zero)
            )

        halo_6scalars_ps_cubic_tbl_k(
            blocks_halo_tbl_3d, threads_halo_tbl,
            (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
             d_h_w00, d_h_w10, d_h_w01, d_h_w11,
             d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy,
             ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out)
        )
        halo_vector_cubic_tbl_k(
            blocks_halo_tbl_3d, threads_halo_tbl,
            (d_h_dst2, d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy,
             d_h_m00, d_h_m01, d_h_m10, d_h_m11, ua_out, ub_out, _nz_i32)
        )
        hydrostatic_k(blocks_2d_col, threads_2d_col, (ps_out, d_phis, th_out, qv_out, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, qc_out, qi_out, qr_out, qs_out))

    if enable_aerosol_gpu:
        advect_5tracers_horiz_contra_k(
            blocks_3d_in32, threads_32,
            (d_sqrtG, d_ua_contra, d_ub_contra,
             d_aero_dust, d_rhs_aero_dust,
             d_aero_ss,   d_rhs_aero_ss,
             d_aero_so4,  d_rhs_aero_so4,
             d_aero_bc,   d_rhs_aero_bc,
             d_aero_oc,   d_rhs_aero_oc,
             _dt_dyn_f32)
        )
        (advect_5tracers_vert_v2_k if _use_g3_dycore else advect_5tracers_vert_k)(
            blocks_2d_in_col, threads_2d_col,
            (d_ps, d_A_half, d_B_half, d_sdot,
             d_rhs_aero_dust, d_aero_dust,
             d_rhs_aero_ss,   d_aero_ss,
             d_rhs_aero_so4,  d_aero_so4,
             d_rhs_aero_bc,   d_aero_bc,
             d_rhs_aero_oc,   d_aero_oc,
             _dt_dyn_f32)
        )
        halo_5scalars_tbl_k(
            blocks_halo_tbl_3d, threads_halo_tbl,
            (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
             d_h_w00, d_h_w10, d_h_w01, d_h_w11,
             d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc, _nz_i32)
        )

_use_rk3_graph = graphs_enabled("CZNM_NO_CUDA_GRAPH")
_rk3_graph = None

if int(args.profile_steps) > 0:
    import json as _json
    from pathlib import Path as _Path

    def _g_vram(label):
        cp.cuda.Stream.null.synchronize()
        pool = cp.get_default_memory_pool()
        free_b, total_b = cp.cuda.Device().mem_info
        return {
            "stage": label,
            "cupy_used_mb": round(pool.used_bytes() / (1024.0 ** 2), 2),
            "cupy_reserved_mb": round(pool.total_bytes() / (1024.0 ** 2), 2),
            "driver_used_mb": round((total_b - free_b) / (1024.0 ** 2), 2),
            "driver_total_mb": round(total_b / (1024.0 ** 2), 2),
        }

    def _g_stats(arr):
        a = to_f32(arr).astype(cp.float32)
        nf = int(cp.sum(~cp.isfinite(a)).item())
        return {
            "mean": float(cp.mean(a).item()),
            "std": float(cp.std(a).item()),
            "min": float(cp.min(a).item()),
            "max": float(cp.max(a).item()),
            "nonfinite": nf,
        }

    _vram_before = _g_vram("ready_before_loop")
    _p_warm = int(args.profile_warmup)
    _p_steps = int(args.profile_steps)
    _p_mods = [
        "radiation", "apply_rad", "lsm", "pbl", "cumulus", "microphysics",
        "aerosol_phys", "phys_halos_hydro", "ocean_accum", "ocean_step",
        "rk3_and_aerosol", "mass_fixer"
    ]
    _p_times = {m: [] for m in _p_mods}
    _p_wall = []

    def _p_time(name, fn, rec):
        if not rec:
            fn()
            return
        e0 = cp.cuda.Event(); e1 = cp.cuda.Event()
        e0.record(); fn(); e1.record(); e1.synchronize()
        _p_times[name].append(float(cp.cuda.get_elapsed_time(e0, e1)))

    print("=" * 84)
    print(f" PHASE 0 GLOBAL PROFILER | C{N_CUBE} L{NZ} | DT_DYN={DT_DYN}s | RAD_STEP={RAD_STEP} | PHYS_STEP={PHYS_STEP} | N_OCEAN={N_OCEAN_COUPLE}")
    print(f" Warmup: {_p_warm} | Timed: {_p_steps} steps ({_p_steps * DT_DYN / 3600.0:.2f} sim hours) | Tag: {args.profile_tag}")
    print("=" * 84)

    for step in range(_p_warm + _p_steps):
        rec = (step >= _p_warm)
        sim_time_sec = step * DT_DYN
        sim_day = sim_time_sec / 86400.0
        day_of_year = START_DAY_OF_YEAR + sim_day
        utc_sec = (START_UTC_SEC + sim_time_sec) % 86400.0
        t0 = time.perf_counter()

        if not args.no_physics:
            if step % RAD_STEP == 0:
                rad_doy_p = day_of_year + 0.5 * DT_RAD / 86400.0
                rad_utc_p = (utc_sec + 0.5 * DT_RAD) % 86400.0
                _p_time("radiation", lambda: radiation_warp_k(
                    blocks_rad_warp, threads_rad_warp,
                    (d_lon, d_lat, d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_albedo, d_tsurf,
                     d_A_half, d_B_half, d_rthraten, d_swdown, d_lwdown, d_olr,
                     np.float32(rad_doy_p), np.float32(rad_utc_p), np.int32(1),
                     enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
                     d_landmask, d_ice_fraction)
                ), rec)
            elif rec:
                _p_times["radiation"].append(0.0)

            if step % PHYS_STEP == 0:
                _p_time("apply_rad", lambda: apply_rad_k(blocks_3d_in32, threads_32, (d_theta, d_rthraten, np.float32(DT_PHYS))), rec)

                def _do_lsm_pbl():
                    hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
                    cp.add(d_rain_nc, d_rain_cv, out=d_precip_tot_curr)
                    cp.add(d_precip_tot_curr, d_snow_nc, out=d_precip_tot_curr)
                    cp.subtract(d_precip_tot_curr, d_precip_tot_prev, out=d_precip_step)
                    cp.maximum(d_precip_step, 0.0, out=d_precip_step)
                    cp.subtract(d_snow_nc, d_snow_nc_prev, out=d_snow_step)
                    cp.maximum(d_snow_step, 0.0, out=d_snow_step)
                    cp.divide(d_precip_step, DT_PHYS, out=d_precip_rate)
                    cp.copyto(d_precip_tot_prev, d_precip_tot_curr)
                    cp.copyto(d_snow_nc_prev, d_snow_nc)
                    d_snow_water[:] += (d_landmask > 0.5) * d_snow_step
                    cp.subtract(d_precip_step, d_snow_step, out=d_precip_step)
                    cp.maximum(d_precip_step, 0.0, out=d_precip_step)
                    pbl_lsm_coupled_k(
                        blocks_2d_in, threads,
                        (d_lat, d_h_topo, d_ps, d_phis, d_landmask, d_soil_type, d_albedo, d_z0, d_h_std,
                         d_swdown, d_lwdown, d_precip_step, d_phi, d_temp, d_qc,
                         d_g11_inv, d_g22_inv, d_g12_inv, d_A_half, d_B_half,
                         d_theta, d_qv, d_ua, d_ub,
                         d_tsurf, d_tsoil, d_smoist, d_snow_water, d_qsurf,
                         d_hpbl, d_hfx, d_qfx, d_ghfx, d_ustar, d_gwd_tau, d_ice_fraction,
                         np.float32(DT_PHYS), np.float32(day_of_year), np.int32(1),
                         np.int32(1 if ocean_model is not None else 0),
                         enable_aerosol_gpu, d_aero_dust, d_aero_bc,
                         d_fveg, d_lai,
                         ocean_model.d_ocean_mask if ocean_model is not None else d_h_topo,
                         d_f_woody, d_snow_step, d_snow_rho, d_snow_albedo, d_snow_t, d_snow_liq,
                         d_w_can, d_runoff, d_tau_sfc_a, d_tau_sfc_b, d_q_net_ice, d_evap_ocn,
                         d_alb_bare if d_alb_bare is not None else np.uintp(0),
                         d_snoalb   if d_snoalb   is not None else np.uintp(0),
                         d_t_deep   if d_t_deep   is not None else np.uintp(0))
                    )
                    cp.divide(d_snow_step, DT_PHYS, out=d_snow_step)
                _p_time("lsm", lambda: None, rec)
                _p_time("pbl", _do_lsm_pbl, rec)
                _p_time("cumulus", lambda: cumulus_tiedtke_k(
                    blocks_2d_in, threads,
                    (d_ps, d_phi, d_phis, d_A_half, d_B_half,
                     d_landmask, d_hfx, d_qfx,
                     d_theta, d_qv, d_qc, d_qi, d_rain_cv, np.float32(DT_PHYS), d_ua, d_ub)
                ), rec)
                _p_time("microphysics", lambda: micro_5class_k(
                    blocks_2d_in, threads,
                    (d_ps, d_A_half, d_B_half,
                     d_theta, d_qv, d_qc, d_qi, d_qr, d_qs,
                     d_rain_nc, d_snow_nc, np.float32(DT_PHYS),
                     enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc)
                ), rec)
                if enable_aerosol_gpu:
                    def _do_aero_phys():
                        aerosol_physics_k(
                            blocks_2d_in, threads,
                            (d_ps, d_A_half, d_B_half, d_temp,
                             d_qr, d_qs, d_precip_rate,
                             d_landmask, d_soil_type, d_snow_water, d_smoist,
                             d_ustar, d_ice_fraction, d_ua, d_ub,
                             d_g11_inv, d_g22_inv, d_g12_inv,
                             d_source_dust, d_source_so4, d_source_bc, d_source_oc,
                             d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
                             np.float32(DT_PHYS))
                        )
                        halo_5scalars_tbl_k(
                            blocks_halo_tbl_3d, threads_halo_tbl,
                            (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                             d_h_w00, d_h_w10, d_h_w01, d_h_w11,
                             d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc, _nz_i32)
                        )
                    _p_time("aerosol_phys", _do_aero_phys, rec)
                elif rec:
                    _p_times["aerosol_phys"].append(0.0)

                def _do_phys_halo():
                    halo_6scalars_ps_tbl_k(
                        blocks_halo_tbl_3d, threads_halo_tbl,
                        (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                         d_h_w00, d_h_w10, d_h_w01, d_h_w11,
                         d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs)
                    )
                    halo_vector_tbl_k(
                        blocks_halo_tbl_3d, threads_halo_tbl,
                        (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                         d_h_w00, d_h_w10, d_h_w01, d_h_w11,
                         d_h_m00, d_h_m01, d_h_m10, d_h_m11, d_ua, d_ub, _nz_i32)
                    )
                    hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
                _p_time("phys_halos_hydro", _do_phys_halo, rec)
            elif rec:
                for _k in ("apply_rad", "lsm", "pbl", "cumulus", "microphysics", "aerosol_phys", "phys_halos_hydro"):
                    _p_times[_k].append(0.0)

            if ocean_model is not None:
                def _do_ocn_acc():
                    ocean_flux_accum_k(
                        d_tau_sfc_a, d_tau_sfc_b, d_lat, d_ice_fraction,
                        d_swdown, d_ghfx, d_q_net_ice, d_qfx, d_evap_ocn,
                        d_precip_rate, d_snow_step,
                        d_acc_tau_a, d_acc_tau_b, d_acc_q_sw, d_acc_q_nonsw,
                        d_acc_q_net_ice, d_acc_emp, d_acc_snow_rate, d_acc_evap_ice,
                    )
                _p_time("ocean_accum", _do_ocn_acc, rec)
                ocean_accum_count += 1
                if (step + 1) % N_OCEAN_COUPLE == 0:
                    def _do_ocn_step():
                        global d_tsurf, d_albedo, d_ice_fraction
                        inv_cnt = 1.0 / float(ocean_accum_count)
                        ocean_model.set_surface_forcing(
                            d_acc_tau_a * inv_cnt, d_acc_tau_b * inv_cnt,
                            emp=d_acc_emp * inv_cnt,
                            q_sw=d_acc_q_sw * inv_cnt,
                            q_nonsw=d_acc_q_nonsw * inv_cnt,
                            q_net_ice=d_acc_q_net_ice * inv_cnt,
                            snow_rate=d_acc_snow_rate * inv_cnt,
                            evap_ice=d_acc_evap_ice * inv_cnt,
                        )
                        ocean_model.step()
                        d_acc_tau_a.fill(0.0); d_acc_tau_b.fill(0.0)
                        d_acc_q_sw.fill(0.0); d_acc_q_nonsw.fill(0.0); d_acc_q_net_ice.fill(0.0)
                        d_acc_emp.fill(0.0); d_acc_snow_rate.fill(0.0); d_acc_evap_ice.fill(0.0)
                        d_t_c, d_a_c, d_i_c = ocean_model.get_coupled_surface_properties_gpu()
                        d_tsurf[:] = cp.where(ocn_mask_gpu, d_t_c, d_tsurf)
                        d_albedo[:] = cp.where(ocn_mask_gpu, d_a_c, d_albedo)
                        d_ice_fraction[:] = cp.where(ocn_mask_gpu, d_i_c, d_ice_fraction)
                        d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_ice_temp_kelvin_gpu(), d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D])
                        d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_t_c, d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D])
                        d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_ice_albedo_gpu(), d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D])
                        d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_sst_kelvin_gpu(), d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D])
                    _p_time("ocean_step", _do_ocn_step, rec)
                    ocean_accum_count = 0
                elif rec:
                    _p_times["ocean_step"].append(0.0)
            elif rec:
                _p_times["ocean_accum"].append(0.0)
                _p_times["ocean_step"].append(0.0)

        def _do_rk3():
            global _rk3_graph, _use_rk3_graph
            if _use_rk3_graph:
                if _rk3_graph is None:
                    _cap = cp.cuda.Stream(non_blocking=False)
                    cp.cuda.Stream.null.synchronize()
                    with _cap:
                        _cap.begin_capture()
                        _run_rk3_and_aerosol_kernels()
                        _rk3_graph = _cap.end_capture()
                _rk3_graph.launch()
            else:
                _run_rk3_and_aerosol_kernels()
        _p_time("rk3_and_aerosol", _do_rk3, rec)

        if step % PHYS_STEP == 0 or step == (_p_warm + _p_steps - 1):
            def _do_mass():
                global current_dry_mass
                current_dry_mass = float(cp.sum((d_ps_inner.astype(cp.float64) - 100.0) * d_inner_sqrtG_f64))
                mass_fixer_k(blocks_2d_in, threads, (d_ps, np.float32(base_dry_mass / current_dry_mass)))
                halo_scalar_tbl_k(
                    blocks_halo_tbl_2d, threads_halo_tbl,
                    (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                     d_h_w00, d_h_w10, d_h_w01, d_h_w11, d_ps, np.int32(1))
                )
            _p_time("mass_fixer", _do_mass, rec)
        elif rec:
            _p_times["mass_fixer"].append(0.0)

        cp.cuda.Stream.null.synchronize()
        if rec:
            _p_wall.append((time.perf_counter() - t0) * 1000.0)

    _vram_after = _g_vram("after_steps")

    # Per-kernel breakdown of 1 full RK3 + Aerosol step (average of 3 passes)
    _rk3_sub = {k: [] for k in ("diag_3d", "cont_sdot", "div_3d_halo", "rhs_3d", "advect_4tracers", "rk3_update", "halos_6s_vec", "hydrostatic", "aero_advect_halo")}
    for _pass in range(3):
        _acc = {k: 0.0 for k in _rk3_sub}
        def _t_sub(kname, fn):
            e0 = cp.cuda.Event(); e1 = cp.cuda.Event()
            e0.record(); fn(); e1.record(); e1.synchronize()
            _acc[kname] += float(cp.cuda.get_elapsed_time(e0, e1))
        for stage in range(3):
            dt_sub = _rk3_dt_subs[stage]
            if stage == 0:
                ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_ua, d_ub)
                ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base)
                fused = True
            elif stage == 1:
                ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base)
                if _use_3buf_stage1:
                    ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (d_rhs_ps, d_rhs_th, d_rhs_qv, d_rhs_qc, d_rhs_qi, d_rhs_qr, d_rhs_qs, d_rhs_ua, d_rhs_ub)
                    fused = True
                else:
                    ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base)
                    fused = False
            else:
                if _use_3buf_stage1:
                    ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (d_rhs_ps, d_rhs_th, d_rhs_qv, d_rhs_qc, d_rhs_qi, d_rhs_qr, d_rhs_qs, d_rhs_ua, d_rhs_ub)
                else:
                    ps_in, th_in, qv_in, qc_in, qi_in, qr_in, qs_in, ua_in, ub_in = (d_ps_base, d_theta_base, d_qv_base, d_qc_base, d_qi_base, d_qr_base, d_qs_base, d_ua_base, d_ub_base)
                ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out, ua_out, ub_out = (d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_ua, d_ub)
                fused = True

            _t_sub("diag_3d", lambda: diag_3d_k(blocks_3d_32, threads_32, (ps_in, ua_in, ub_in, d_phi, d_phi_prime, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv, _null_ptr, _null_ptr, d_energy, d_energy_prime, d_ua_contra, d_ub_contra, _null_ptr, _null_ptr, d_A_half, d_B_half, d_phis)))
            if _use_g3_dycore:
                if fused:
                    _t_sub("cont_sdot", lambda: cont_sdot_div_fused_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, _null_ptr, d_ps, ps_out, dt_sub, d_sdot, d_div_3d, d_A_half, d_B_half)))
                else:
                    _t_sub("cont_sdot", lambda: cont_sdot_div_fused_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, d_rhs_ps, _null_ptr, _null_ptr, _zero_f32, d_sdot, d_div_3d, d_A_half, d_B_half)))
                _t_sub("div_3d_halo", lambda: halo_scalar_tbl_k(blocks_halo_tbl_3d, threads_halo_tbl, (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11, d_h_w00, d_h_w10, d_h_w01, d_h_w11, d_div_3d, _nz_i32)))
            else:
                if fused:
                    _t_sub("cont_sdot", lambda: cont_sdot_fused_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, _null_ptr, d_ps, ps_out, dt_sub, d_sdot, d_A_half, d_B_half)))
                else:
                    _t_sub("cont_sdot", lambda: cont_sdot_fused_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_sqrtG, d_ua_contra, d_ub_contra, d_rhs_ps, _null_ptr, _null_ptr, _zero_f32, d_sdot, d_A_half, d_B_half)))
                _t_sub("div_3d_halo", lambda: (div_3d_contra_k(blocks_3d_in32, threads_32, (d_sqrtG, d_ua_contra, d_ub_contra, d_div_3d)), halo_scalar_tbl_k(blocks_halo_tbl_3d, threads_halo_tbl, (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11, d_h_w00, d_h_w10, d_h_w01, d_h_w11, d_div_3d, _nz_i32))))
            if fused:
                th_b_arg = _null_ptr if stage == 0 else d_theta
                qv_b_arg = _null_ptr if stage == 0 else d_qv
                ua_b_arg = _null_ptr if stage == 0 else d_ua
                ub_b_arg = _null_ptr if stage == 0 else d_ub
                if _use_g2_fused:
                    _t_sub("rhs_3d", lambda: (
                        precompute_pgf2d_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_phis, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db)),
                        rhs_3d_fused_k(blocks_3d_in32, threads_32, (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db, th_in, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d, _null_ptr, _null_ptr, _null_ptr, _null_ptr, th_b_arg, th_out, qv_b_arg, qv_out, ua_b_arg, ua_out, ub_b_arg, ub_out, d_A_half, d_B_half, _nu_div_cur, dt_sub, qc_in, qi_in, qr_in, qs_in)),
                    ))
                    _t_sub("advect_4tracers", lambda: advect_4tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qc_in, _null_ptr, d_qc, qc_out, qi_in, _null_ptr, d_qi, qi_out, qr_in, _null_ptr, d_qr, qr_out, qs_in, _null_ptr, d_qs, qs_out, ps_in, d_A_half, d_B_half, dt_sub)))
                else:
                    _t_sub("rhs_3d", lambda: (
                        precompute_pgf2d_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_phis, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db)),
                        rhs_scalars_fused_k(blocks_3d_in32, threads_32, (ps_in, th_in, qv_in, d_ua_contra, d_ub_contra, d_sdot, _null_ptr, _null_ptr, th_b_arg, th_out, qv_b_arg, qv_out, d_A_half, d_B_half, dt_sub)),
                        rhs_momentum_fused_k(blocks_3d_in32, threads_32, (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d, _null_ptr, _null_ptr, ua_b_arg, ua_out, ub_b_arg, ub_out, d_A_half, d_B_half, _nu_div_cur, dt_sub, qc_in, qi_in, qr_in, qs_in)),
                    ))
                    _t_sub("advect_4tracers", lambda: (advect_2tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qc_in, _null_ptr, d_qc, qc_out, qi_in, _null_ptr, d_qi, qi_out, ps_in, d_A_half, d_B_half, dt_sub)), advect_2tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qr_in, _null_ptr, d_qr, qr_out, qs_in, _null_ptr, d_qs, qs_out, ps_in, d_A_half, d_B_half, dt_sub))))
            else:
                if _use_g2_fused:
                    _t_sub("rhs_3d", lambda: (
                        precompute_pgf2d_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_phis, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db)),
                        rhs_3d_fused_k(blocks_3d_in32, threads_32, (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db, th_in, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d, d_rhs_th, d_rhs_qv, d_rhs_ua, d_rhs_ub, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, _null_ptr, d_A_half, d_B_half, _nu_div_cur, _zero_f32, qc_in, qi_in, qr_in, qs_in)),
                    ))
                    _t_sub("advect_4tracers", lambda: advect_4tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qc_in, d_rhs_qc, _null_ptr, _null_ptr, qi_in, d_rhs_qi, _null_ptr, _null_ptr, qr_in, d_rhs_qr, _null_ptr, _null_ptr, qs_in, d_rhs_qs, _null_ptr, _null_ptr, ps_in, d_A_half, d_B_half, _zero_f32)))
                else:
                    _t_sub("rhs_3d", lambda: (
                        precompute_pgf2d_k(blocks_2d_in_col, threads_2d_col, (ps_in, d_phis, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db)),
                        rhs_scalars_fused_k(blocks_3d_in32, threads_32, (ps_in, th_in, qv_in, d_ua_contra, d_ub_contra, d_sdot, d_rhs_th, d_rhs_qv, _null_ptr, _null_ptr, _null_ptr, _null_ptr, d_A_half, d_B_half, _zero_f32)),
                        rhs_momentum_fused_k(blocks_3d_in32, threads_32, (d_coriolis, d_sqrtG, ps_in, d_dlnps_da, d_dlnps_db, d_dpsi_da, d_dpsi_db, qv_in, d_temp, ua_in, ub_in, d_energy, d_ua_contra, d_ub_contra, d_sdot, d_div_3d, d_rhs_ua, d_rhs_ub, _null_ptr, _null_ptr, _null_ptr, _null_ptr, d_A_half, d_B_half, _nu_div_cur, _zero_f32, qc_in, qi_in, qr_in, qs_in)),
                    ))
                    _t_sub("advect_4tracers", lambda: (advect_2tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qc_in, d_rhs_qc, _null_ptr, _null_ptr, qi_in, d_rhs_qi, _null_ptr, _null_ptr, ps_in, d_A_half, d_B_half, _zero_f32)), advect_2tracers_fused_k(blocks_3d_in32, threads_32, (d_ua_contra, d_ub_contra, d_sdot, qr_in, d_rhs_qr, _null_ptr, _null_ptr, qs_in, d_rhs_qs, _null_ptr, _null_ptr, ps_in, d_A_half, d_B_half, _zero_f32))))
                _t_sub("rk3_update", lambda: rk3_step_8fields_ps_k(blocks_3d_in32, threads_32, (d_ps, d_rhs_ps, ps_out, d_theta, d_rhs_th, th_out, d_qv, d_rhs_qv, qv_out, d_qc, d_rhs_qc, qc_out, d_qi, d_rhs_qi, qi_out, d_qr, d_rhs_qr, qr_out, d_qs, d_rhs_qs, qs_out, d_ua, d_rhs_ua, ua_out, d_ub, d_rhs_ub, ub_out, dt_sub, _save_zero)))
            _t_sub("halos_6s_vec", lambda: (halo_6scalars_ps_tbl_k(blocks_halo_tbl_3d, threads_halo_tbl, (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11, d_h_w00, d_h_w10, d_h_w01, d_h_w11, ps_out, th_out, qv_out, qc_out, qi_out, qr_out, qs_out)), halo_vector_tbl_k(blocks_halo_tbl_3d, threads_halo_tbl, (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11, d_h_w00, d_h_w10, d_h_w01, d_h_w11, d_h_m00, d_h_m01, d_h_m10, d_h_m11, ua_out, ub_out, _nz_i32))))
            _t_sub("hydrostatic", lambda: hydrostatic_k(blocks_2d_col, threads_2d_col, (ps_out, d_phis, th_out, qv_out, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, qc_out, qi_out, qr_out, qs_out)))
        if enable_aerosol_gpu:
            _t_sub("aero_advect_halo", lambda: (
                advect_5tracers_horiz_contra_k(blocks_3d_in32, threads_32, (d_sqrtG, d_ua_contra, d_ub_contra, d_aero_dust, d_rhs_aero_dust, d_aero_ss, d_rhs_aero_ss, d_aero_so4, d_rhs_aero_so4, d_aero_bc, d_rhs_aero_bc, d_aero_oc, d_rhs_aero_oc, _dt_dyn_f32)),
                (advect_5tracers_vert_v2_k if _use_g3_dycore else advect_5tracers_vert_k)(blocks_2d_in_col, threads_2d_col, (d_ps, d_A_half, d_B_half, d_sdot, d_rhs_aero_dust, d_aero_dust, d_rhs_aero_ss, d_aero_ss, d_rhs_aero_so4, d_aero_so4, d_rhs_aero_bc, d_aero_bc, d_rhs_aero_oc, d_aero_oc, _dt_dyn_f32)),
                halo_5scalars_tbl_k(blocks_halo_tbl_3d, threads_halo_tbl, (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11, d_h_w00, d_h_w10, d_h_w01, d_h_w11, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc, _nz_i32)),
            ))
        for k in _rk3_sub:
            _rk3_sub[k].append(_acc[k])

    _mean_m = {m: float(np.mean(_p_times[m])) for m in _p_mods}
    _sum_gpu = sum(_mean_m.values())
    _rk3_sub_mean = {k: float(np.mean(_rk3_sub[k])) for k in _rk3_sub}
    _rk3_sub_sum = sum(_rk3_sub_mean.values())
    _est_min_14d = (14.0 * 86400.0 / DT_DYN) * _sum_gpu / 60000.0

    print("\n--- Global VRAM Snapshot ---")
    for _vr in (_vram_before, _vram_after):
        print(f"  {_vr['stage']:<20s} | CuPy Used: {_vr['cupy_used_mb']:8.1f} MB | Pool Res: {_vr['cupy_reserved_mb']:8.1f} MB | Driver: {_vr['driver_used_mb']:8.1f} / {_vr['driver_total_mb']:.0f} MB")

    print(f"\n--- Global Per-Module Amortized Timing (mean over {_p_steps} steps, dt={DT_DYN}s) ---")
    for m in sorted(_p_mods, key=lambda k: _mean_m[k], reverse=True):
        pct = 100.0 * _mean_m[m] / max(_sum_gpu, 1e-6)
        nz_vals = [x for x in _p_times[m] if x > 0.0]
        call_ms = float(np.mean(nz_vals)) if nz_vals else 0.0
        print(f"  {m:<18s}: {_mean_m[m]:7.2f} ms/step ({pct:5.1f}%) | per-call={call_ms:7.2f} ms (n={len(nz_vals)})")
    print(f"  {'SUM GPU':<18s}: {_sum_gpu:7.2f} ms/step | Wall(w/sync): {float(np.mean(_p_wall)):7.2f} ms/step")
    print(f"  Est. compute-only pace: {_est_min_14d:.1f} min per 14 forecast days")

    print("\n--- RK3 + Aerosol Sub-Kernel Breakdown (3 stages + 1 aerosol step) ---")
    for k in sorted(_rk3_sub_mean, key=lambda x: _rk3_sub_mean[x], reverse=True):
        pct = 100.0 * _rk3_sub_mean[k] / max(_rk3_sub_sum, 1e-6)
        print(f"  {k:<18s}: {_rk3_sub_mean[k]:7.2f} ms/step ({pct:5.1f}%)")
    print(f"  {'SUM RK3+AERO':<18s}: {_rk3_sub_sum:7.2f} ms/step (graph: {_mean_m['rk3_and_aerosol']:.2f} ms/step)")

    _dm_rel = (current_dry_mass - base_dry_mass) / base_dry_mass * 100.0
    _fps = {
        "ps": _g_stats(d_ps), "theta": _g_stats(d_theta), "qv": _g_stats(d_qv),
        "qc": _g_stats(d_qc), "qi": _g_stats(d_qi), "qr": _g_stats(d_qr), "qs": _g_stats(d_qs),
        "ua": _g_stats(d_ua), "ub": _g_stats(d_ub), "tsurf": _g_stats(d_tsurf),
        "rain_nc": _g_stats(d_rain_nc), "rain_cv": _g_stats(d_rain_cv), "snow_nc": _g_stats(d_snow_nc),
        "dry_mass_err_pct": float(_dm_rel),
    }
    _out_dir = _Path(__file__).resolve().parent.parent / "benchmarks" / "results"
    _out_dir.mkdir(parents=True, exist_ok=True)
    _out_json = _out_dir / f"global_c{N_CUBE}_{args.profile_tag}.json"
    _out_json.write_text(_json.dumps({
        "ncube": N_CUBE, "nz": NZ, "dt": DT_DYN, "tag": args.profile_tag,
        "warmup": _p_warm, "steps": _p_steps, "vram": [_vram_before, _vram_after],
        "timings_mean_ms": _mean_m, "timings_sum_gpu_ms": _sum_gpu,
        "rk3_subkernels_ms": _rk3_sub_mean, "est_min_14d": _est_min_14d,
        "fingerprints": _fps,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved Global baseline report -> {_out_json}")
    sys.exit(0)

t_sim_start = time.perf_counter()
t_step_last = t_sim_start
last_out_step = 0

# Export true t = 0.0 initial analysis frame BEFORE stepping physics/RK3
if exporter is not None:
    d_precip_nc0 = d_rain_nc + d_snow_nc
    t_nc0 = exporter.write_step(
        sim_day=0.0,
        d_ps=d_ps,
        d_rain_nc=d_precip_nc0,
        d_rain_cv=d_rain_cv,
        d_tsurf=d_tsurf,
        d_landmask=d_landmask,
        d_qc=d_qc,
        d_phi=d_phi,
        d_temp=d_temp,
        d_ua=d_ua,
        d_ub=d_ub,
        d_g11_inv=d_g11_inv,
        d_g22_inv=d_g22_inv,
        d_g12_inv=d_g12_inv,
        d_lon=d_lon,
        d_lat=d_lat,
        d_A_half=d_A_half,
        d_B_half=d_B_half,
        halo_scalar_3d_k=halo_scalar_3d_k,
        d_ice_fraction=d_ice_fraction,
        d_h_topo=d_h_topo,
        d_snow_water=d_snow_water,
        d_smoist=d_smoist,
        d_olr=d_olr,
        d_swdown=d_swdown,
        d_lwdown=d_lwdown,
        d_qi=d_qi,
        d_qr=d_qr,
        d_qs=d_qs,
        d_qv=d_qv,
        d_eta=ocean_model.d_eta if ocean_model is not None else None,
        d_u_ocn=ocean_model.get_surface_speed_gpu() if ocean_model is not None else None,
        d_ice_thick=ocean_model.d_ice_thickness if ocean_model is not None else None,
        d_phis=d_phis,
        d_z0=d_z0,
        d_snow_nc_cum=d_snow_nc,
        d_ustar=d_ustar,
        d_hpbl=d_hpbl,
        d_qsurf=d_qsurf,
    )
    print(f"  [NetCDF] Wrote initial t=0.00d analysis frame ({t_nc0:.2f}s)")

for step in range(TOTAL_STEPS):
    sim_time_sec = step * DT_DYN
    sim_day = sim_time_sec / 86400.0
    day_of_year = START_DAY_OF_YEAR + sim_day
    utc_sec = (START_UTC_SEC + sim_time_sec) % 86400.0

    # S2S Calendar Interpolation: update monthly baseline aerosol emission fields daily
    if enable_aerosol_gpu and has_monthly_aero and (step % STEP_24H == 0):
        m0_cur, m1_cur, w_cur = update_aerosol_calendar_sources(day_of_year)
        if step > 0:
            print(f"  [Aerosol S2S Calendar] Day {sim_day:4.1f} (DOY {day_of_year:5.1f}): Blended Months {m0_cur+1:2d} -> {m1_cur+1:2d} (w={w_cur:.3f})")

    # S2S Calendar Interpolation: update monthly MODIS vegetation phenology & albedo fields daily
    if (has_monthly_veg or has_monthly_alb) and (step % STEP_24H == 0):
        m0_v, m1_v, w_v = update_vegetation_calendar(day_of_year)
        if step > 0:
            _alb_msg = f", Alb_bare={float(cp.mean(d_alb_bare[d_landmask == 1.0])):.3f}" if has_monthly_alb else ""
            print(f"  [Surface S2S Calendar] Day {sim_day:4.1f} (DOY {day_of_year:5.1f}): Blended Months {m0_v+1:2d} -> {m1_v+1:2d} (w={w_v:.3f}) | Mean F_veg={float(cp.mean(d_fveg)):.3f}, LAI={float(cp.mean(d_lai)):.3f}{_alb_msg}")

    # =========================================================================
    # A. ASYNCHRONOUS PHYSICS MODE-SPLITTING (RADIATION: 30m, COLUMN PHYS: 10m)
    # =========================================================================
    if not args.no_physics:
        # 1. RRTMG 2-Stream Radiation (Every RAD_STEP = 30 min, evaluated at midpoint of window)
        if step % RAD_STEP == 0:
            rad_doy_mid = day_of_year + 0.5 * DT_RAD / 86400.0
            rad_utc_mid = (utc_sec + 0.5 * DT_RAD) % 86400.0
            radiation_warp_k(
                blocks_rad_warp, threads_rad_warp,
                (d_lon, d_lat, d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs, d_albedo, d_tsurf,
                 d_A_half, d_B_half, d_rthraten, d_swdown, d_lwdown, d_olr,
                 np.float32(rad_doy_mid), np.float32(rad_utc_mid), np.int32(1),
                 enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
                 d_landmask, d_ice_fraction)
            )

        # 2. Column Physics Suite (Every PHYS_STEP = 5 dynamic steps = 10 min, using DT_PHYS = 600 s)
        if step % PHYS_STEP == 0:
            if sppt_perturber is not None:
                sppt_perturber.snapshot_pre_physics(d_theta, d_qv, d_ua, d_ub)

            # 2a. Apply Atmospheric Radiative Heating/Cooling over DT_PHYS
            apply_rad_k(
                blocks_3d_in32, threads_32,
                (d_theta, d_rthraten, np.float32(DT_PHYS))
            )
            # Refresh column T & Phi after radiation so PBL does not read stale pre-radiation d_temp/d_phi
            hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

            # 2b. Land Surface Model (Dynamic Snow, 4-Layer Soil Moisture & Thermal Diffusion, Slab Ocean)
            cp.add(d_rain_nc, d_rain_cv, out=d_precip_tot_curr)
            cp.add(d_precip_tot_curr, d_snow_nc, out=d_precip_tot_curr)
            cp.subtract(d_precip_tot_curr, d_precip_tot_prev, out=d_precip_step)
            cp.maximum(d_precip_step, 0.0, out=d_precip_step)
            cp.subtract(d_snow_nc, d_snow_nc_prev, out=d_snow_step)
            cp.maximum(d_snow_step, 0.0, out=d_snow_step)
            cp.divide(d_precip_step, DT_PHYS, out=d_precip_rate) # kg/(m^2 s) mean rate over 10-min physics window
            cp.copyto(d_precip_tot_prev, d_precip_tot_curr)
            cp.copyto(d_snow_nc_prev, d_snow_nc)

            # Microphysical solid snowfall directly accumulates onto land/ice snowpack SWE;
            # pass liquid-only step rain to LSM soil infiltration so solid snow is never double-counted
            d_snow_water += (d_landmask > 0.5) * d_snow_step
            cp.subtract(d_precip_step, d_snow_step, out=d_precip_step)
            cp.maximum(d_precip_step, 0.0, out=d_precip_step)

            # 2b-2c. Unified Coupled Implicit Surface-LSM-PBL-GWD-NOGWD Solver (Phase 1B)
            # Solves MO similarity once and couples skin/snow/4-layer soil directly with PBL Thomas sweep
            # for exact machine-precision energy & water closure across atmosphere, land, snow, and ocean.
            pbl_lsm_coupled_k(
                blocks_2d_in, threads,
                (d_lat, d_h_topo, d_ps, d_phis, d_landmask, d_soil_type, d_albedo, d_z0, d_h_std,
                 d_swdown, d_lwdown, d_precip_step, d_phi, d_temp, d_qc,
                 d_g11_inv, d_g22_inv, d_g12_inv, d_A_half, d_B_half,
                 d_theta, d_qv, d_ua, d_ub,
                 d_tsurf, d_tsoil, d_smoist, d_snow_water, d_qsurf,
                 d_hpbl, d_hfx, d_qfx, d_ghfx, d_ustar, d_gwd_tau, d_ice_fraction,
                 np.float32(DT_PHYS), np.float32(day_of_year), np.int32(1),
                 np.int32(1 if ocean_model is not None else 0),
                 enable_aerosol_gpu, d_aero_dust, d_aero_bc,
                 d_fveg, d_lai,
                 ocean_model.d_ocean_mask if ocean_model is not None else d_h_topo,
                 d_f_woody, d_snow_step, d_snow_rho, d_snow_albedo, d_snow_t, d_snow_liq,
                 d_w_can, d_runoff, d_tau_sfc_a, d_tau_sfc_b, d_q_net_ice, d_evap_ocn,
                 d_alb_bare if d_alb_bare is not None else np.uintp(0),
                 d_snoalb   if d_snoalb   is not None else np.uintp(0),
                 d_t_deep   if d_t_deep   is not None else np.uintp(0))
            )
            # Refresh column Phi & T after PBL so Tiedtke cumulus MSE uses post-PBL geopotential
            hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

            # 2d. Operational Tiedtke-Style Bulk Mass-Flux Convection (Deep & Shallow)
            cumulus_tiedtke_k(
                blocks_2d_in, threads,
                (d_ps, d_phi, d_phis, d_A_half, d_B_half,
                 d_landmask, d_hfx, d_qfx,
                 d_theta, d_qv, d_qc, d_qi, d_rain_cv, np.float32(DT_PHYS), d_ua, d_ub)
            )

            # 2e. Upgraded 1-Moment 5-Class Microphysics (qv, qc, qi, qr, qs, rain_nc, snow_nc)
            micro_5class_k(
                blocks_2d_in, threads,
                (d_ps, d_A_half, d_B_half,
                 d_theta, d_qv, d_qc, d_qi, d_qr, d_qs,
                 d_rain_nc, d_snow_nc, np.float32(DT_PHYS),
                 enable_aerosol_gpu, d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc)
            )

            # Refresh current-step precipitation rate immediately after cumulus + microphysics
            # so aerosol wet scavenging and ocean E-P receive zero-lag precipitation (without altering d_precip_tot_prev for LSM)
            cp.add(d_rain_nc, d_rain_cv, out=d_precip_tot_curr)
            cp.add(d_precip_tot_curr, d_snow_nc, out=d_precip_tot_curr)
            cp.subtract(d_precip_tot_curr, d_precip_tot_prev, out=d_precip_rate)
            cp.maximum(d_precip_rate, 0.0, out=d_precip_rate)
            cp.divide(d_precip_rate, DT_PHYS, out=d_precip_rate)
            # Reuse d_snow_step (dead after PBL/LSM) to store zero-lag snowfall rate [kg/(m^2 s)] for sea-ice snowpack
            cp.subtract(d_snow_nc, d_snow_nc_prev, out=d_snow_step)
            cp.maximum(d_snow_step, 0.0, out=d_snow_step)
            cp.divide(d_snow_step, DT_PHYS, out=d_snow_step)

            # 2f. Aerosol Physics: Gravitational Settling, Wet Scavenging & Dynamic Surface Emissions (Phase 3)
            if enable_aerosol_gpu:
                # Refresh column T after cumulus + microphysics so aerosol settling uses post-diabatic air density
                hydrostatic_k(blocks_2d_col, threads_2d_col, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))
                aerosol_physics_k(
                    blocks_2d_in, threads,
                    (d_ps, d_A_half, d_B_half, d_temp,
                     d_qr, d_qs, d_precip_rate,
                     d_landmask, d_soil_type, d_snow_water, d_smoist,
                     d_ustar, d_ice_fraction,
                     d_ua, d_ub,
                     d_g11_inv, d_g22_inv, d_g12_inv,
                     d_source_dust, d_source_so4, d_source_bc, d_source_oc,
                     d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc,
                     np.float32(DT_PHYS))
                )
                halo_5scalars_tbl_k(
                    blocks_halo_tbl_3d, threads_halo_tbl,
                    (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                     d_h_w00, d_h_w10, d_h_w01, d_h_w11,
                     d_aero_dust, d_aero_ss, d_aero_so4, d_aero_bc, d_aero_oc, _nz_i32)
                )

            # 2f-ens. Stochastic Physics Tendency Perturbation (SPPT)
            if sppt_perturber is not None:
                sppt_perturber.step_and_apply(DT_PHYS, d_theta, d_qv, d_ua, d_ub)

            # 2g. Immediately synchronize scalar/vector halos and reconstruct hydrostatic geopotential
            # so the following dynamic step receives an energetically balanced state without acoustic shock
            halo_6scalars_ps_cubic_tbl_k(
                blocks_halo_tbl_3d, threads_halo_tbl,
                (d_h_dst2, d_h_s00, d_h_s10, d_h_s01, d_h_s11,
                 d_h_w00, d_h_w10, d_h_w01, d_h_w11,
                 d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy,
                 d_ps, d_theta, d_qv, d_qc, d_qi, d_qr, d_qs)
            )
            halo_vector_cubic_tbl_k(
                blocks_halo_tbl_3d, threads_halo_tbl,
                (d_h_dst2, d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy,
                 d_h_m00, d_h_m01, d_h_m10, d_h_m11, d_ua, d_ub, _nz_i32)
            )
            hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

        # 3. Ocean Surface Flux Sampling (Every Dynamic Step) & 30-Minute 3D Ocean Coupling (2-Tile Mosaic)
        if ocean_model is not None:
            ocean_flux_accum_k(
                d_tau_sfc_a, d_tau_sfc_b, d_lat, d_ice_fraction,
                d_swdown, d_ghfx, d_q_net_ice, d_qfx, d_evap_ocn,
                d_precip_rate, d_snow_step,
                d_acc_tau_a, d_acc_tau_b, d_acc_q_sw, d_acc_q_nonsw,
                d_acc_q_net_ice, d_acc_emp, d_acc_snow_rate, d_acc_evap_ice,
            )
            ocean_accum_count += 1

            if (step + 1) % N_OCEAN_COUPLE == 0:
                inv_cnt = 1.0 / float(ocean_accum_count)
                mean_tau_a     = d_acc_tau_a * inv_cnt
                mean_tau_b     = d_acc_tau_b * inv_cnt
                mean_q_sw      = d_acc_q_sw * inv_cnt
                mean_q_nonsw   = d_acc_q_nonsw * inv_cnt
                mean_q_net_ice = d_acc_q_net_ice * inv_cnt
                mean_emp       = d_acc_emp * inv_cnt
                mean_snow_rate = d_acc_snow_rate * inv_cnt
                mean_evap_ice  = d_acc_evap_ice * inv_cnt

                ocean_model.set_surface_forcing(
                    mean_tau_a, mean_tau_b,
                    emp=mean_emp, q_sw=mean_q_sw, q_nonsw=mean_q_nonsw,
                    q_net_ice=mean_q_net_ice, snow_rate=mean_snow_rate, evap_ice=mean_evap_ice,
                )
                ocean_model.step()
                cp.cuda.Stream.null.synchronize()

                d_acc_tau_a.fill(0.0)
                d_acc_tau_b.fill(0.0)
                d_acc_q_sw.fill(0.0)
                d_acc_q_nonsw.fill(0.0)
                d_acc_q_net_ice.fill(0.0)
                d_acc_emp.fill(0.0)
                d_acc_snow_rate.fill(0.0)
                d_acc_evap_ice.fill(0.0)
                ocean_accum_count = 0

                d_tsurf_ocn_curr, d_alb_ocn_curr, d_ice_ocn_curr = ocean_model.get_coupled_surface_properties_gpu()
                d_tsurf[:] = cp.where(ocn_mask_gpu, d_tsurf_ocn_curr, d_tsurf)
                d_albedo[:] = cp.where(ocn_mask_gpu, d_alb_ocn_curr, d_albedo)
                d_ice_fraction[:] = cp.where(ocn_mask_gpu, d_ice_ocn_curr, d_ice_fraction)
                d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_ice_temp_kelvin_gpu(), d_tsoil[0 * TOTAL_2D : 1 * TOTAL_2D])
                d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D] = cp.where(ocn_mask_gpu, d_tsurf_ocn_curr, d_tsoil[1 * TOTAL_2D : 2 * TOTAL_2D])
                d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_ice_albedo_gpu(), d_tsoil[2 * TOTAL_2D : 3 * TOTAL_2D])
                d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D] = cp.where(ocn_mask_gpu, ocean_model.get_sst_kelvin_gpu(), d_tsoil[3 * TOTAL_2D : 4 * TOTAL_2D])

    # =========================================================================
    # D. 3D DYNAMICAL CORE (RK3) & DECOUPLED AEROSOL ADVECTION
    # =========================================================================
    if _use_rk3_graph:
        if _rk3_graph is None:
            try:
                _cap_stream = cp.cuda.Stream(non_blocking=False)
                cp.cuda.Stream.null.synchronize()
                with _cap_stream:
                    _cap_stream.begin_capture()
                    _run_rk3_and_aerosol_kernels()
                    _rk3_graph = _cap_stream.end_capture()
                _rk3_graph.launch()
            except Exception as _e:
                print(f"  [CUDA Graph disabled, fallback to direct launches: {_e}]")
                _use_rk3_graph = False
                _run_rk3_and_aerosol_kernels()
        else:
            _rk3_graph.launch()
    else:
        _run_rk3_and_aerosol_kernels()

    # =========================================================================
    # E. GLOBAL DRY MASS CONSERVATION FIXER
    # =========================================================================
    if step % PHYS_STEP == 0 or step == TOTAL_STEPS - 1:
        current_dry_mass = float(cp.sum((d_ps_inner.astype(cp.float64) - 100.0) * d_inner_sqrtG_f64))
        mass_scale = float(base_dry_mass / current_dry_mass)
        mass_fixer_k(blocks_2d_in, threads, (d_ps, np.float32(mass_scale)))
        halo_scalar_cubic_tbl_k(
            blocks_halo_tbl_2d, threads_halo_tbl,
            (d_h_dst2, d_h_psrc, d_h_i0, d_h_j0, d_h_wx, d_h_wy, d_ps, np.int32(1))
        )
        # Keep hydrostatic geopotential and temperature consistent with mass-fixed surface pressure
        hydrostatic_k(blocks_2d, threads, (d_ps, d_phis, d_theta, d_qv, d_phi, d_phi_prime, d_temp, d_A_half, d_B_half, d_qc, d_qi, d_qr, d_qs))

    # =========================================================================
    # F. PERIODIC DIAGNOSTIC LOGGING (+ OPTIONAL EU-12km LBC KEYFRAME EXPORT)
    # =========================================================================
    if nest_bridge is not None:
        step_done_count = step + 1
        sim_h_done = (step_done_count * DT_DYN) / 3600.0
        if (step_done_count % NEST_LBC_STEPS == 0) and (sim_h_done <= NEST_MAX_HOURS + 1.0e-4):
            fh_int = int(round(sim_h_done))
            if fh_int > 0 and fh_int not in nest_bridge.exported_hours:
                t_lbc = nest_bridge.export_frame(
                    fhour=fh_int,
                    d_ps=d_ps, d_h_topo=d_h_topo, d_tsurf=d_tsurf,
                    d_sst=(cp.where(ocn_mask_gpu, ocean_model.get_coupled_skin_temp_gpu(), d_tsurf) if ocean_model is not None else None),
                    d_smoist=d_smoist, d_snow_water=d_snow_water,
                    d_phi=d_phi, d_temp=d_temp, d_qv=d_qv, d_ua=d_ua, d_ub=d_ub,
                    d_g11_inv=d_g11_inv, d_g22_inv=d_g22_inv, d_g12_inv=d_g12_inv,
                    d_lon=d_lon, d_lat=d_lat, d_A_half=d_A_half, d_B_half=d_B_half,
                    halo_scalar_3d_k=halo_scalar_3d_k,
                    d_ulon_scratch=d_flux_a, d_vlat_scratch=d_flux_b,
                    d_landmask=d_landmask,
                )
                print(f"  [Offline Nest {nest_bridge.profile.upper()}] Saved lbc_t{fh_int:03d}.npz ({t_lbc:.2f}s)")

    if us_nest_bridge is not None:
        step_done_count = step + 1
        sim_h_done = (step_done_count * DT_DYN) / 3600.0
        if (step_done_count % NEST_LBC_STEPS == 0) and (sim_h_done <= US_NEST_MAX_HOURS + 1.0e-4):
            fh_int = int(round(sim_h_done))
            if fh_int > 0 and fh_int not in us_nest_bridge.exported_hours:
                t_lbc = us_nest_bridge.export_frame(
                    fhour=fh_int,
                    d_ps=d_ps, d_h_topo=d_h_topo, d_tsurf=d_tsurf,
                    d_sst=(cp.where(ocn_mask_gpu, ocean_model.get_coupled_skin_temp_gpu(), d_tsurf) if ocean_model is not None else None),
                    d_smoist=d_smoist, d_snow_water=d_snow_water,
                    d_phi=d_phi, d_temp=d_temp, d_qv=d_qv, d_ua=d_ua, d_ub=d_ub,
                    d_g11_inv=d_g11_inv, d_g22_inv=d_g22_inv, d_g12_inv=d_g12_inv,
                    d_lon=d_lon, d_lat=d_lat, d_A_half=d_A_half, d_B_half=d_B_half,
                    halo_scalar_3d_k=halo_scalar_3d_k,
                    d_ulon_scratch=d_flux_a, d_vlat_scratch=d_flux_b,
                    d_landmask=d_landmask,
                )
                print(f"  [Offline Nest US9KM] Saved lbc_t{fh_int:03d}.npz ({t_lbc:.2f}s)")

    step_done_out = step + 1
    sim_day_out = (step_done_out * DT_DYN) / 86400.0
    if args.out_schedule == "adaptive":
        if sim_day_out <= 7.0 + 1e-6:
            do_out = (step_done_out % STEP_3H == 0)
        elif sim_day_out <= 14.0 + 1e-6:
            do_out = (step_done_out % STEP_6H == 0)
        else:
            do_out = (step_done_out % STEP_12H == 0)
        do_out = do_out or (step_done_out == TOTAL_STEPS)
    else:
        do_out = (step_done_out % OUT_STEP == 0) or (step_done_out == TOTAL_STEPS)

    if do_out:
        cp.cuda.Stream.null.synchronize()
        t_now = time.perf_counter()
        steps_done = max(1, step_done_out - last_out_step)
        rate = steps_done / max(1e-5, t_now - t_step_last)
        last_out_step = step_done_out

        min_ps = float(cp.min(d_ps_inner)) / 100.0
        max_ps = float(cp.max(d_ps_inner)) / 100.0

        # Fused GPU column diagnostics (u_max, u_sfc_max, sdot_max, t_max, t_mean) — 0 MB 3D scratch
        col_cfl_diag_k(
            blocks_2d_in, threads,
            (d_ua, d_ub, d_g11_inv, d_g22_inv, d_g12_inv, d_sdot, d_temp,
             d_diag_umax, d_diag_usfc, d_diag_sdotmax, d_diag_tmax, d_diag_tmean)
        )
        u_max     = float(cp.max(d_diag_umax))
        u_sfc_max = float(cp.max(d_diag_usfc))
        sdot_max  = float(cp.max(d_diag_sdotmax))
        t_max_k   = float(cp.max(d_diag_tmax))
        t_mean_k  = float(cp.mean(d_diag_tmean))

        cfl_adv_h  = (u_max * DT_DYN) / DX_MIN
        cfl_adv_v  = sdot_max * DT_DYN
        c_wave     = float(np.sqrt(1.4 * 287.04 * t_max_k))
        cfl_wave_h = (c_wave * DT_DYN) / DX_MIN
        c_2d       = float(np.sqrt(287.04 * t_mean_k))
        cfl_wave_2d = (c_2d * DT_DYN) / DX_MIN
        cfl_eff_2d  = ((c_2d + u_sfc_max) * DT_DYN) / DX_MIN

        dm_rel = (current_dry_mass - base_dry_mass) / base_dry_mass * 100.0

        r_itcz = float(d_rain_nc[itcz_idx] + d_snow_nc[itcz_idx] + d_rain_cv[itcz_idx])
        r_amz  = float(d_rain_nc[amz_idx]  + d_snow_nc[amz_idx]  + d_rain_cv[amz_idx])
        r_aus  = float(d_rain_nc[aus_idx]  + d_snow_nc[aus_idx]  + d_rain_cv[aus_idx])

        inner_rain = (d_rain_nc + d_snow_nc + d_rain_cv).reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]
        g_rain = float(cp.sum(inner_rain * d_inner_sqrtG) / cp.sum(d_inner_sqrtG))
        max_qc_g = float(cp.max(to_f32(d_qc))) * 1000.0 # g/kg

        history_time_days.append(sim_day_out)
        history_min_ps.append(min_ps)
        history_max_ps.append(max_ps)
        history_max_wind.append(u_max)
        history_max_sdot.append(sdot_max)
        history_mass_err.append(dm_rel)
        history_mean_rain.append(g_rain)
        history_itcz_rain.append(r_itcz)
        history_amz_rain.append(r_amz)
        history_aus_rain.append(r_aus)
        history_cfl_adv_h.append(cfl_adv_h)
        history_cfl_adv_v.append(cfl_adv_v)
        history_cfl_wave_h.append(cfl_wave_h)
        history_cfl_eff_2d.append(cfl_eff_2d)

        t_nc_info = ""
        if exporter is not None:
            d_precip_nc = d_rain_nc + d_snow_nc
            t_nc_save = exporter.write_step(
                sim_day=sim_day_out,
                d_ps=d_ps,
                d_rain_nc=d_precip_nc,
                d_rain_cv=d_rain_cv,
                d_tsurf=d_tsurf,
                d_landmask=d_landmask,
                d_qc=d_qc,
                d_phi=d_phi,
                d_temp=d_temp,
                d_ua=d_ua,
                d_ub=d_ub,
                d_g11_inv=d_g11_inv,
                d_g22_inv=d_g22_inv,
                d_g12_inv=d_g12_inv,
                d_lon=d_lon,
                d_lat=d_lat,
                d_A_half=d_A_half,
                d_B_half=d_B_half,
                halo_scalar_3d_k=halo_scalar_3d_k,
                d_ice_fraction=d_ice_fraction,
                d_h_topo=d_h_topo,
                d_snow_water=d_snow_water,
                d_smoist=d_smoist,
                d_olr=d_olr,
                d_swdown=d_swdown,
                d_lwdown=d_lwdown,
                d_qi=d_qi,
                d_qr=d_qr,
                d_qs=d_qs,
                d_qv=d_qv,
                d_eta=ocean_model.d_eta if ocean_model is not None else None,
                d_u_ocn=ocean_model.get_surface_speed_gpu() if ocean_model is not None else None,
                d_ice_thick=ocean_model.d_ice_thickness if ocean_model is not None else None,
                d_phis=d_phis,
                d_z0=d_z0,
                d_snow_nc_cum=d_snow_nc,
                d_ustar=d_ustar,
                d_hpbl=d_hpbl,
                d_qsurf=d_qsurf,
            )
            t_nc_info = f" | NC: {t_nc_save:.2f}s"

        mean_hpbl = float(cp.mean(d_hpbl))
        max_gwd = float(cp.max(d_gwd_tau))
        max_snow = float(cp.max(d_snow_nc))
        max_qi = float(cp.max(to_f32(d_qi))) * 1000.0
        max_qs = float(cp.max(to_f32(d_qs))) * 1000.0

        d_inner_2d = lambda f: f.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]
        area_sum_2d = float(cp.sum(d_inner_sqrtG))
        mean_olr_cur  = float(cp.sum(d_inner_2d(d_olr) * d_inner_sqrtG) / area_sum_2d)
        mean_swdn_cur = float(cp.sum(d_inner_2d(d_swdown) * d_inner_sqrtG) / area_sum_2d)
        mean_lwdn_cur = float(cp.sum(d_inner_2d(d_lwdown) * d_inner_sqrtG) / area_sum_2d)
        mean_tsfc_cur = float(cp.sum(d_inner_2d(d_tsurf) * d_inner_sqrtG) / area_sum_2d) - 273.15
        aero_str = ""
        if enable_aerosol_gpu:
            d_aod_dust_col = cp.sum(to_f32(d_aero_dust).reshape(NZ, TOTAL_2D), axis=0)
            d_aod_ss_col   = cp.sum(to_f32(d_aero_ss).reshape(NZ, TOTAL_2D), axis=0)
            d_aod_col      = (
                d_aod_dust_col
                + d_aod_ss_col
                + cp.sum(to_f32(d_aero_so4).reshape(NZ, TOTAL_2D), axis=0)
                + cp.sum(to_f32(d_aero_bc).reshape(NZ, TOTAL_2D), axis=0)
                + cp.sum(to_f32(d_aero_oc).reshape(NZ, TOTAL_2D), axis=0)
            )
            mean_aod_cur   = float(cp.sum(d_inner_2d(d_aod_col) * d_inner_sqrtG) / area_sum_2d)
            mean_dust_cur  = float(cp.sum(d_inner_2d(d_aod_dust_col) * d_inner_sqrtG) / area_sum_2d)
            mean_ss_cur    = float(cp.sum(d_inner_2d(d_aod_ss_col) * d_inner_sqrtG) / area_sum_2d)
            history_aero_tot.append(mean_aod_cur)
            history_dust_tot.append(mean_dust_cur)
            aero_str = f" AOD:{mean_aod_cur:.4f} Du:{mean_dust_cur:.4f} SS:{mean_ss_cur:.4f}"
        rad_info = f" | Rad[OLR:{mean_olr_cur:.1f} SWdn:{mean_swdn_cur:.1f} LWdn:{mean_lwdn_cur:.1f} W/m2 Tsfc:{mean_tsfc_cur:.1f}C{aero_str}]"

        ocn_info = ""
        if ocean_model is not None:
            sst_k = ocean_model.get_sst_kelvin_gpu()
            ocn_sst_min = float(cp.min(sst_k[ocn_mask_gpu])) - 273.15
            ocn_sst_max = float(cp.max(sst_k[ocn_mask_gpu])) - 273.15
            ocn_ice_max = float(cp.max(d_ice_fraction[ocn_mask_gpu]))
            ocn_info = f" | OcnSST: {ocn_sst_min:.1f}..{ocn_sst_max:.1f}C IceMax: {ocn_ice_max:.2f}"

        print(f"Step {step_done_out:6d} (Day {sim_day_out:4.2f}) | ps: {min_ps:5.1f}..{max_ps:6.1f} hPa | "
              f"U_max: {u_max:4.1f} m/s | "
              f"CFL[AdvH:{cfl_adv_h:.2f} AdvV:{cfl_adv_v:.3f} WaveH:{cfl_wave_h:.2f} Eff2D:{cfl_eff_2d:.2f}]"
              f"{rad_info}{ocn_info} | Speed: {rate:4.1f} stp/s{t_nc_info}")
        t_step_last = time.perf_counter()

cp.cuda.Stream.null.synchronize()
if exporter is not None:
    exporter.close()
if global_wrfweb is not None:
    global_wrfweb.finalize()
    global_wrfweb = None

total_elapsed = time.perf_counter() - t_sim_start
avg_speed = TOTAL_STEPS / total_elapsed
ms_step = (total_elapsed / TOTAL_STEPS) * 1000.0
sim_days_per_min = (avg_speed * DT_DYN / 86400.0) * 60.0

mempool = cp.get_default_memory_pool()
vram_alloc_mb = mempool.used_bytes() / (1024 ** 2)
free_b, total_b = cp.cuda.Device().mem_info
vram_device_used_gb = (total_b - free_b) / (1024 ** 3)
vram_device_total_gb = total_b / (1024 ** 3)

print(f"\n================================================================================")
print(f"Master Seasonal Simulation Completed in {total_elapsed / 60.0:.2f} min ({total_elapsed:.1f} s)")
print(f"Average Performance: {avg_speed:.1f} RK3 steps/sec ({ms_step:.2f} ms/step, {sim_days_per_min:.1f} sim-days/min)")
print(f"GPU VRAM Memory: {vram_alloc_mb:.1f} MB allocated ({vram_device_used_gb:.2f} / {vram_device_total_gb:.2f} GB device used)")
print(f"================================================================================")

# ==============================================================================
# G. PUBLICATION-QUALITY VERIFICATION FIGURE GENERATION
# ==============================================================================
if not args.no_netcdf and not args.skip_teleconnections:
    nc_full_path = os.path.join(args.nc_dir, args.nc_file)
    if os.path.exists(nc_full_path):
        try:
            try:
                import tools.teleconnections as tc
            except ImportError:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
                import teleconnections as tc
            tele_res = tc.generate_teleconnections(
                nc_files=[nc_full_path],
                out_dir=args.nc_dir,
                fmt="png",
                write_json=True,
            )
            hl = tele_res["summary"]["headlines"]
            print(
                f"\n[Teleconnections] Saved to {args.nc_dir}: "
                f"{hl['enso_phase']} (Nino3.4={hl['nino34_mean_c']:+.2f}C), "
                f"NAO={hl['nao_mean_sig']:+.2f}, AO={hl['ao_mean_sig']:+.2f}, "
                f"PNA={hl['pna_mean_sig']:+.2f}, SAM={hl['sam_mean_sig']:+.2f}, QBO50={hl['qbo_50hpa_end_ms']:+.1f} m/s"
            )
        except Exception as tele_err:
            print(f"\nNote: Teleconnections post-processing skipped ({tele_err})")

def _finish_offline_nest():
    global nest_bridge, us_nest_bridge, ocean_model
    if nest_bridge is None and us_nest_bridge is None:
        return
    n_lbc_saved = len(nest_bridge.exported_hours) if nest_bridge is not None else 0
    if nest_bridge is not None:
        nest_bridge.close()
        nest_bridge = None
    n_us_saved = len(us_nest_bridge.exported_hours) if us_nest_bridge is not None else 0
    if us_nest_bridge is not None:
        us_nest_bridge.close()
        us_nest_bridge = None
    if not args.nest_lbc_only and (n_lbc_saved >= 2 or n_us_saved >= 2):
        import gc as _gc
        from tools.nest_lbc_bridge import launch_eu12km_nest
        # Free Global GPU allocations cleanly before launching Regional GPU process(es)
        for _k in list(globals().keys()):
            if isinstance(globals().get(_k), cp.ndarray):
                globals()[_k] = None
        ocean_model = None
        _gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        if n_lbc_saved >= 2:
            rc_nest = launch_eu12km_nest(
                lbc_dir=nest_lbc_dir_eff,
                date_str=nest_date_str,
                init_str=nest_init_str,
                hours=NEST_MAX_HOURS,
                out_interval_min=args.nest_out_interval_min,
                out_dir=os.path.abspath(args.nest_out_dir),
                wrfweb=args.nest_wrfweb,
                compact=args.nest_compact,
                verify=args.nest_verify,
                da=args.nest_da,
                nest_ce3km=args.nest_ce3km,
                nest_ce3km_hours=args.nest_ce3km_hours,
                nest_ce3km_da=args.nest_ce3km_da,
                nest_ce3km_wrfweb=args.nest_ce3km_wrfweb,
                nest_ce3km_verify=args.nest_ce3km_verify,
                delete_nc=args.nest_delete_nc,
                profile=str(args.nest_profile).strip().lower(),
            )
            if rc_nest != 0:
                print(f"  [Offline Nest {str(args.nest_profile).upper()}] Warning: Regional nest exited with code {rc_nest}")
        if n_us_saved >= 2:
            us_out_eff = os.path.abspath(args.nest_us_out_dir) if args.nest_us_out_dir else os.path.join(os.path.dirname(os.path.abspath(default_eu12km_out_dir())), "US")
            rc_us = launch_eu12km_nest(
                lbc_dir=us_nest_lbc_dir_eff,
                date_str=nest_date_str,
                init_str=nest_init_str,
                hours=US_NEST_MAX_HOURS,
                out_interval_min=args.nest_out_interval_min,
                out_dir=us_out_eff,
                wrfweb=args.nest_wrfweb,
                compact=args.nest_compact,
                verify=False,
                da=False,
                nest_ce3km=False,
                delete_nc=False,
                profile="us9km",
            )
            if rc_us != 0:
                print(f"  [Offline Nest US9KM] Warning: Regional nest exited with code {rc_us}")

if args.no_plots:
    print("\nSkipping legacy inline static plots (--no_plots).")
    _finish_offline_nest()
    print("=== Step 5: Full 3D Seasonal Simulation COMPLETE ===")
    sys.exit(0)

print("\nExtracting final 3D state and generating verification figure...")
os.makedirs("output", exist_ok=True)

ps_plot    = cp.asnumpy(d_ps_inner).flatten() / 100.0 # hPa
rain_nc_p  = cp.asnumpy(d_rain_nc.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
rain_cv_p  = cp.asnumpy(d_rain_cv.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
rain_tot_p = rain_nc_p + rain_cv_p

# Compute 500 hPa Geopotential Height Z_500 (m)
phi_np = cp.asnumpy(d_phi.reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
ps_flt = cp.asnumpy(d_ps_inner).flatten()
p_half_col = A_half_np[:, None] + B_half_np[:, None] * ps_flt[None, :]
p_mid_col  = 0.5 * (p_half_col[:-1, :] + p_half_col[1:, :]) / 100.0 # hPa
log_p_mid  = np.log(p_mid_col)

log_500 = np.log(500.0)
N_pts = ps_flt.shape[0]
idx_arr = np.arange(N_pts)
k_500 = np.clip(np.sum(log_p_mid < log_500, axis=0) - 1, 0, NZ - 2)
lp0 = log_p_mid[k_500, idx_arr]
lp1 = log_p_mid[k_500 + 1, idx_arr]
w = np.clip((log_500 - lp0) / (lp1 - lp0 + 1e-12), 0.0, 1.0)
z_500 = (phi_np[k_500, idx_arr] * (1.0 - w) + phi_np[k_500 + 1, idx_arr] * w) / 9.80616 # meters

# Compute Liquid & Ice Cloud Water Paths (LWP, IWP, CWP in g/m^2) and Surface Snow (mm SWE)
qc_np   = cp.asnumpy(to_f32(d_qc).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
qi_np   = cp.asnumpy(to_f32(d_qi).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
qr_np   = cp.asnumpy(to_f32(d_qr).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
qs_np   = cp.asnumpy(to_f32(d_qs).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
snow_p  = cp.asnumpy(d_snow_nc.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()

dp_col  = p_half_col[1:, :] - p_half_col[:-1, :]
lwp_p   = np.sum((qc_np + qr_np) * (dp_col / 9.80616), axis=0) * 1000.0 # g/m^2
iwp_p   = np.sum((qi_np + qs_np) * (dp_col / 9.80616), axis=0) * 1000.0 # g/m^2
cwp_p   = lwp_p + iwp_p

lon_plot = cp.asnumpy(d_lon.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
lat_plot = cp.asnumpy(d_lat.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
mask_p   = cp.asnumpy(d_landmask.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()

lon_deg_p = np.degrees(lon_plot)
lat_deg_p = np.degrees(lat_plot)

if np.isnan(ps_plot).any() or np.isnan(z_500).any():
    print("WARNING: Model state contains non-finite values (NaNs). Skipping plot generation.")
    sys.exit(1)

fig = plt.figure(figsize=(16, 26))
gs = fig.add_gridspec(5, 1, height_ratios=[1.1, 1.1, 1.1, 0.9, 0.9], hspace=0.32)

# Panel 1: Surface Pressure (ps) & 500 hPa Geopotential Height Z_500
ax1 = fig.add_subplot(gs[0])
c1 = ax1.tricontourf(lon_deg_p, lat_deg_p, ps_plot, levels=np.linspace(500, 1040, 37), cmap="terrain", extend="both")
ax1.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="black", linewidths=0.6, alpha=0.8)
# Overlay 500 hPa Geopotential Height contours (black solid lines)
c1_z = ax1.tricontour(lon_deg_p, lat_deg_p, z_500, levels=np.arange(5000, 6000, 80), colors="navy", linewidths=1.0, alpha=0.9)
ax1.clabel(c1_z, inline=True, fontsize=8, fmt="%d m")
cb1 = plt.colorbar(c1, ax=ax1, pad=0.02)
cb1.set_label("Surface Pressure p_s (hPa)")
ax1.set_title(f"1. Surface Pressure p_s (Filled) & 500 hPa Height Z_500 (Contours) - Day {SIM_DAYS:.1f} Synoptic Wave Train", fontsize=12, fontweight="bold")
ax1.set_ylabel("Latitude (°)")
ax1.grid(True, linestyle=":", alpha=0.4)

# Panel 2: Total Accumulated Precipitation (rain_tot = rain_nc + rain_cv)
ax2 = fig.add_subplot(gs[1])
rain_top = float(max(30.0, np.percentile(rain_tot_p, 99.8)))
c2 = ax2.tricontourf(lon_deg_p, lat_deg_p, rain_tot_p, levels=np.linspace(0, rain_top, 36), cmap="YlGnBu", extend="max")
ax2.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="black", linewidths=0.6, alpha=0.8)
cb2 = plt.colorbar(c2, ax=ax2, pad=0.02)
cb2.set_label("Total Accumulated Rain (mm)")
ax2.set_title(f"2. Total Accumulated Precipitation (rain_tot, Max {np.max(rain_tot_p):.1f} mm) - Tropical ITCZ & Monsoons", fontsize=12, fontweight="bold")
ax2.set_ylabel("Latitude (°)")
ax2.grid(True, linestyle=":", alpha=0.4)

# Panel 3: Vertically Integrated Cloud Water Path (CWP = LWP + IWP)
ax3 = fig.add_subplot(gs[2])
cwp_top = float(max(250.0, np.percentile(cwp_p, 99.8)))
c3 = ax3.tricontourf(lon_deg_p, lat_deg_p, cwp_p, levels=np.linspace(0, cwp_top, 31), cmap="magma", extend="max")
ax3.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.8)
cb3 = plt.colorbar(c3, ax=ax3, pad=0.02)
cb3.set_label("Cloud Water Path (g/m²)")
ax3.set_title(f"3. 5-Class Cloud Water Path (CWP = LWP + IWP, Mean {np.mean(cwp_p):.1f} g/m², Max {np.max(cwp_p):.1f} g/m²) - Frontal Systems & Cirrus Shields", fontsize=12, fontweight="bold")
ax3.set_ylabel("Latitude (°)")
ax3.grid(True, linestyle=":", alpha=0.4)

# Panel 4: Regional Precipitation & Dynamical Mass Evolution
ax4 = fig.add_subplot(gs[3])
ax4.plot(history_time_days, history_itcz_rain, color="navy",        lw=2.2, label="ITCZ Marine Convection (Pacific Warm Pool)")
ax4.plot(history_time_days, history_amz_rain,  color="forestgreen", lw=2.2, label="Amazon Rainforest Monsoon Convection")
ax4.plot(history_time_days, history_mean_rain, color="black",       lw=1.8, label="Global Mean Accumulated Rain")
ax4.plot(history_time_days, history_aus_rain,  color="goldenrod",   lw=1.8, linestyle="--", label="Australian Outback (Desert Suppressed)")
ax4.set_title("4. Regional Cumulative Precipitation Accumulation (mm) - ITCZ & Rainforest vs Desert", fontsize=12, fontweight="bold")
ax4.set_xlabel("Simulation Time (Days)")
ax4.set_ylabel("Accumulated Rain (mm)")
ax4.grid(True, linestyle=":", alpha=0.5)
ax4.legend(loc="upper left", framealpha=0.9)
ax4.set_xlim(0, SIM_DAYS)

# Panel 5: Numerical CFL Stability Telemetry
ax5 = fig.add_subplot(gs[4])
ax5.plot(history_time_days, history_cfl_wave_h, color="purple",    lw=2.0, label="3D Gravity/Acoustic Wave CFL (c_wave ≈ 350 m/s)")
ax5.plot(history_time_days, history_cfl_eff_2d, color="crimson",   lw=2.2, label="Effective 2D External Wave CFL (c_2D ≈ 273 m/s + U_sfc)")
ax5.plot(history_time_days, history_cfl_adv_h,  color="royalblue", lw=2.0, label="Horizontal Advective CFL (U_max ≈ 45-60 m/s)")
ax5.plot(history_time_days, history_cfl_adv_v,  color="darkgreen", lw=1.8, label="Vertical Advective CFL (sdot_max)")
ax5.axhline(1.732, color="black", linestyle="--", lw=1.8, label="RK3 Linear Stability Limit (CFL = √3 ≈ 1.732)")
ax5.axhline(1.42,  color="gray",  linestyle=":",  lw=1.5, label="UP3 Advective Limit (CFL ≈ 1.42)")
ax5.fill_between([0, SIM_DAYS], 0, 1.732, color="green", alpha=0.06, label="Numerically Stable Operating Domain")
ax5.set_ylim(0, 2.0)
ax5.set_xlim(0, SIM_DAYS)
ax5.set_xlabel("Simulation Time (Days)")
ax5.set_ylabel("CFL Number")
ax5.set_title("5. Numerical Courant-Friedrichs-Lewy (CFL) Stability Telemetry - Operational Safety Margin", fontsize=12, fontweight="bold")
ax5.grid(True, linestyle=":", alpha=0.5)
ax5.legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=9)

out_plot_path = "output/seasonal_3d_verification.png"
plt.savefig(out_plot_path, dpi=200, bbox_inches="tight")
plt.close()

# Save second plot: Planetary Radiation Verification at Final Step
fig_rad = plt.figure(figsize=(16, 18))
gs_rad = fig_rad.add_gridspec(3, 1, height_ratios=[1.1, 1.1, 1.1], hspace=0.30)

out_olr_p   = cp.asnumpy(d_olr.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
out_swdn_p  = cp.asnumpy(d_swdown.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
out_lwdn_p  = cp.asnumpy(d_lwdown.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()

# Panel 1: OLR
ax_r1 = fig_rad.add_subplot(gs_rad[0])
c_r1 = ax_r1.tricontourf(lon_deg_p, lat_deg_p, out_olr_p, levels=np.linspace(120, 320, 41), cmap="magma", extend="both")
ax_r1.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="white", linewidths=0.6, alpha=0.6)
cb_r1 = plt.colorbar(c_r1, ax=ax_r1, pad=0.02)
cb_r1.set_label("OLR (W/m²)")
ax_r1.set_title(f"1. Top-of-Atmosphere Outgoing Longwave Radiation (OLR) - Day {SIM_DAYS:.1f} (Mean {np.mean(out_olr_p):.1f} W/m²)", fontsize=12, fontweight="bold")
ax_r1.set_ylabel("Latitude (°)")
ax_r1.grid(True, linestyle=":", alpha=0.4)

# Panel 2: Downward Shortwave
ax_r2 = fig_rad.add_subplot(gs_rad[1])
c_r2 = ax_r2.tricontourf(lon_deg_p, lat_deg_p, out_swdn_p, levels=np.linspace(0, 1050, 36), cmap="inferno")
ax_r2.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="cyan", linewidths=0.6, alpha=0.7)
cb_r2 = plt.colorbar(c_r2, ax=ax_r2, pad=0.02)
cb_r2.set_label("Surface SW Downward (W/m²)")
ax_r2.set_title(f"2. Surface Downward Solar Radiation (SWdown) - Diurnal Terminator & Cloud Attenuation (Max {np.max(out_swdn_p):.0f} W/m²)", fontsize=12, fontweight="bold")
ax_r2.set_ylabel("Latitude (°)")
ax_r2.grid(True, linestyle=":", alpha=0.4)

# Panel 3: Downward Longwave
ax_r3 = fig_rad.add_subplot(gs_rad[2])
c_r3 = ax_r3.tricontourf(lon_deg_p, lat_deg_p, out_lwdn_p, levels=np.linspace(150, 450, 31), cmap="viridis", extend="both")
ax_r3.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="white", linewidths=0.6, alpha=0.6)
cb_r3 = plt.colorbar(c_r3, ax=ax_r3, pad=0.02)
cb_r3.set_label("Surface LW Downward (W/m²)")
ax_r3.set_title(f"3. Atmospheric Greenhouse Back-Radiation (LWdown) - Day {SIM_DAYS:.1f} (Mean {np.mean(out_lwdn_p):.1f} W/m²)", fontsize=12, fontweight="bold")
ax_r3.set_ylabel("Latitude (°)")
ax_r3.grid(True, linestyle=":", alpha=0.4)

out_rad_path = "output/radiation_day7_verification.png"
plt.savefig(out_rad_path, dpi=200, bbox_inches="tight")
plt.close()

if ocean_model is not None:
    print(f"\nGenerating 2-Way Coupled 3D Ocean Verification Plot...")
    ocn_sst = ocean_model.get_sst()[:, HALO:-HALO, HALO:-HALO].flatten()
    ocn_eta = ocean_model.get_eta()[:, HALO:-HALO, HALO:-HALO].flatten()
    ocn_ice_frac = ocean_model.get_ice_fraction()[:, HALO:-HALO, HALO:-HALO].flatten()
    ocn_ice_thick = ocean_model.get_ice_thickness()[:, HALO:-HALO, HALO:-HALO].flatten()
    state_ocn = ocean_model.get_3d_state()

    ua0 = state_ocn["u_alpha"][0, :, HALO:-HALO, HALO:-HALO].flatten()
    ub0 = state_ocn["u_beta"][0, :, HALO:-HALO, HALO:-HALO].flatten()
    g11i_p = cp.asnumpy(d_g11_inv.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
    g22i_p = cp.asnumpy(d_g22_inv.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
    g12i_p = cp.asnumpy(d_g12_inv.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
    spd0 = np.sqrt(np.maximum(g11i_p * ua0**2 + 2.0 * g12i_p * ua0 * ub0 + g22i_p * ub0**2, 0.0))

    fig_ocn = plt.figure(figsize=(18, 12))
    gs_ocn = fig_ocn.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    ocn_cells = (mask_p < 0.5)

    # Panel 1: Sea Surface Temperature
    ax_o1 = fig_ocn.add_subplot(gs_ocn[0, 0])
    sc_o1 = ax_o1.scatter(lon_deg_p[ocn_cells], lat_deg_p[ocn_cells], c=ocn_sst[ocn_cells], s=0.8, cmap="plasma", vmin=-2.0, vmax=30.0)
    cb_o1 = fig_ocn.colorbar(sc_o1, ax=ax_o1, orientation="vertical", shrink=0.85, pad=0.02)
    cb_o1.set_label("SST (°C)", fontsize=9, fontweight="bold")
    ax_o1.set_title(f"1. Coupled Sea Surface Temperature (SST) | Day {SIM_DAYS:.1f} (Mean {np.mean(ocn_sst[ocn_cells]):.1f}°C)", fontsize=10, fontweight="bold")
    ax_o1.set_xlim(-180, 180)
    ax_o1.set_ylim(-90, 90)
    ax_o1.set_xlabel("Longitude (°)")
    ax_o1.set_ylabel("Latitude (°)")
    ax_o1.grid(True, linestyle=":", alpha=0.4)

    # Panel 2: Dynamic Sea Surface Height Anomaly eta (m)
    ax_o2 = fig_ocn.add_subplot(gs_ocn[0, 1])
    sc_o2 = ax_o2.scatter(lon_deg_p[ocn_cells], lat_deg_p[ocn_cells], c=ocn_eta[ocn_cells], s=0.8, cmap="coolwarm", vmin=-0.50, vmax=0.50)
    cb_o2 = fig_ocn.colorbar(sc_o2, ax=ax_o2, orientation="vertical", shrink=0.85, pad=0.02)
    cb_o2.set_label("SSH Anomaly η (m)", fontsize=9, fontweight="bold")
    ax_o2.set_title(f"2. Dynamic Topography / SSH Anomaly η | Day {SIM_DAYS:.1f} (Range {np.min(ocn_eta[ocn_cells]):.2f}..{np.max(ocn_eta[ocn_cells]):.2f} m)", fontsize=10, fontweight="bold")
    ax_o2.set_xlim(-180, 180)
    ax_o2.set_ylim(-90, 90)
    ax_o2.set_xlabel("Longitude (°)")
    ax_o2.set_ylabel("Latitude (°)")
    ax_o2.grid(True, linestyle=":", alpha=0.4)

    # Panel 3: Surface Ocean Current Speed |u| (m/s)
    ax_o3 = fig_ocn.add_subplot(gs_ocn[1, 0])
    sc_o3 = ax_o3.scatter(lon_deg_p[ocn_cells], lat_deg_p[ocn_cells], c=spd0[ocn_cells], s=0.8, cmap="viridis", vmin=0.0, vmax=0.50)
    cb_o3 = fig_ocn.colorbar(sc_o3, ax=ax_o3, orientation="vertical", shrink=0.85, pad=0.02)
    cb_o3.set_label("Current Speed |u| (m/s)", fontsize=9, fontweight="bold")
    ax_o3.set_title(f"3. Surface Current Speed |u| | Day {SIM_DAYS:.1f} (Max {np.max(spd0[ocn_cells]):.2f} m/s)", fontsize=10, fontweight="bold")
    ax_o3.set_xlim(-180, 180)
    ax_o3.set_ylim(-90, 90)
    ax_o3.set_xlabel("Longitude (°)")
    ax_o3.set_ylabel("Latitude (°)")
    ax_o3.grid(True, linestyle=":", alpha=0.4)

    # Panel 4: Sea Ice Concentration and Thickness
    ax_o4 = fig_ocn.add_subplot(gs_ocn[1, 1])
    sc_o4 = ax_o4.scatter(lon_deg_p[ocn_cells], lat_deg_p[ocn_cells], c=ocn_ice_frac[ocn_cells] * 100.0, s=0.8, cmap="Blues_r", vmin=0.0, vmax=100.0)
    cb_o4 = fig_ocn.colorbar(sc_o4, ax=ax_o4, orientation="vertical", shrink=0.85, pad=0.02)
    cb_o4.set_label("Sea Ice Concentration (%)", fontsize=9, fontweight="bold")
    ax_o4.set_title(f"4. Thermodynamic Sea Ice Concentration | Day {SIM_DAYS:.1f} (Max {np.max(ocn_ice_frac[ocn_cells])*100.0:.0f}%, Max Thick {np.max(ocn_ice_thick[ocn_cells]):.2f} m)", fontsize=10, fontweight="bold")
    ax_o4.set_xlim(-180, 180)
    ax_o4.set_ylim(-90, 90)
    ax_o4.set_xlabel("Longitude (°)")
    ax_o4.set_ylabel("Latitude (°)")
    ax_o4.grid(True, linestyle=":", alpha=0.4)

    np.savez_compressed(
        "output/ocean_snapshot_latest.npz",
        sst=ocn_sst,
        eta=ocn_eta,
        spd0=spd0,
        ice_fraction=ocn_ice_frac,
        ice_thickness=ocn_ice_thick,
        lon=lon_deg_p,
        lat=lat_deg_p,
        mask=mask_p,
    )
    print(f"Coupled Ocean latest snapshot saved to: output/ocean_snapshot_latest.npz")

    out_ocn_path = "output/coupled_ocean_verification.png"
    try:
        plt.savefig(out_ocn_path, dpi=200, bbox_inches="tight")
        print(f"Coupled Ocean verification plot saved to: {out_ocn_path}")
    except Exception as e:
        alt_path = f"output/coupled_ocean_verification_day{SIM_DAYS:.0f}.png"
        plt.savefig(alt_path, dpi=200, bbox_inches="tight")
        print(f"Notice: Could not overwrite {out_ocn_path} ({e}), saved to {alt_path}")
    plt.close()

if enable_aerosol_gpu:
    print(f"\nGenerating Phase 2 Aerosol Transport & Scavenging Verification Plot...")
    aod_dust_p = cp.asnumpy(cp.sum(to_f32(d_aero_dust).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO], axis=0)).flatten()
    aod_ss_p   = cp.asnumpy(cp.sum(to_f32(d_aero_ss).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO],   axis=0)).flatten()
    aod_so4_p  = cp.asnumpy(cp.sum(to_f32(d_aero_so4).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO],  axis=0)).flatten()
    aod_bc_p   = cp.asnumpy(cp.sum(to_f32(d_aero_bc).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO],   axis=0)).flatten()
    aod_oc_p   = cp.asnumpy(cp.sum(to_f32(d_aero_oc).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO],   axis=0)).flatten()
    aod_tot_p  = aod_dust_p + aod_ss_p + aod_so4_p + aod_bc_p + aod_oc_p

    fig_aer, axes_aer = plt.subplots(3, 2, figsize=(18, 15), dpi=150)
    aer_plots = [
        (axes_aer[0, 0], aod_tot_p,  f"1. Total Aerosol Optical Depth (AOD 550nm) | Day {SIM_DAYS:.1f} (Mean {np.mean(aod_tot_p):.3f})", "YlOrRd", 0.0, 0.8),
        (axes_aer[0, 1], aod_dust_p, f"2. Mineral Dust AOD (Advected Saharan & Asian Plumes) | Day {SIM_DAYS:.1f}", "Oranges", 0.0, 0.7),
        (axes_aer[1, 0], aod_ss_p,   f"3. Sea Salt AOD (Marine Storm Tracks & Scavenged) | Day {SIM_DAYS:.1f}", "Blues", 0.0, 0.25),
        (axes_aer[1, 1], aod_so4_p,  f"4. Sulfate AOD (Industrial & Regional Transport) | Day {SIM_DAYS:.1f}", "Purples", 0.0, 0.4),
        (axes_aer[2, 0], aod_bc_p + aod_oc_p, f"5. Carbonaceous AOD (BC + OC Biomass/Fossil) | Day {SIM_DAYS:.1f}", "YlGn", 0.0, 0.35),
    ]

    for ax, data, title, cmap, vmin, vmax in aer_plots:
        sc = ax.scatter(lon_deg_p, lat_deg_p, c=data, cmap=cmap, s=0.8, vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(True, linestyle=":", alpha=0.5)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("AOD at 550 nm")

    # Panel 6: Vertical cross-section along Atlantic SAL transect (Lat = 18°N, Lon = -65° to 35°)
    ax_sal = axes_aer[2, 1]
    sal_lat_mask = (np.abs(lat_deg_p - 18.0) < 2.0) & (lon_deg_p >= -65.0) & (lon_deg_p <= 35.0)
    sort_idx = np.argsort(lon_deg_p[sal_lat_mask])
    transect_lon = lon_deg_p[sal_lat_mask][sort_idx]
    p_half_std = 0.5 * ((A_half_np[:-1] + A_half_np[1:]) + (B_half_np[:-1] + B_half_np[1:]) * 101325.0) / 100.0

    tau_du_inner = cp.asnumpy(to_f32(d_aero_dust).reshape(NZ, 6, N_STRIDE, N_STRIDE)[:, :, HALO:-HALO, HALO:-HALO]).reshape(NZ, -1)
    dust_sal_transect = tau_du_inner[:, sal_lat_mask][:, sort_idx]

    cf_sal = ax_sal.contourf(transect_lon, p_half_std, dust_sal_transect, levels=20, cmap="YlOrBr")
    ax_sal.set_title(f"6. Vertical Cross-Section: Saharan Air Layer Dust (18°N Transect) | Day {SIM_DAYS:.1f}", fontsize=11, fontweight="bold")
    ax_sal.set_xlabel("Longitude (°)")
    ax_sal.set_ylabel("Pressure (hPa)")
    ax_sal.set_ylim(1013.0, 200.0)
    ax_sal.grid(True, linestyle=":", alpha=0.5)
    cbar_sal = plt.colorbar(cf_sal, ax=ax_sal, fraction=0.035, pad=0.02)
    cbar_sal.set_label("Layer Optical Depth")

    plt.tight_layout()
    out_aero_path = f"output/aerosol_phase3_verification_day{SIM_DAYS:.0f}.png"
    plt.savefig(out_aero_path, dpi=150)
    plt.savefig("output/aerosol_phase3_verification.png", dpi=150)
    plt.savefig(f"output/aerosol_phase2_verification_day{SIM_DAYS:.0f}.png", dpi=150)
    plt.savefig("output/aerosol_phase2_verification.png", dpi=150)
    plt.close()
    print(f"Phase 3 Aerosol verification plot saved to: {out_aero_path}")

# ==============================================================================
# VEGETATION PHENOLOGY & LSM SURFACE BALANCE VERIFICATION PLOT
# ==============================================================================
print(f"\nGenerating LSM Phenology & Surface Energy Balance Verification Plot...")
fveg_p = cp.asnumpy(d_fveg.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
lai_p  = cp.asnumpy(d_lai.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
le_p   = cp.asnumpy((d_qfx * 2.501e6).reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()
alb_p  = cp.asnumpy(d_albedo.reshape(6, N_STRIDE, N_STRIDE)[:, HALO:-HALO, HALO:-HALO]).flatten()

fig_lsm, axes_lsm = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
lsm_plots = [
    (axes_lsm[0, 0], fveg_p, f"1. Live Green Vegetation Fraction ($F_{{veg}}$) | Day {SIM_DAYS:.1f} (Mean {np.mean(fveg_p[mask_p > 0.5]):.3f})", "YlGn", 0.0, 1.0, "$F_{veg}$ (fraction)"),
    (axes_lsm[0, 1], lai_p,  f"2. Live Leaf Area Index (LAI) | Day {SIM_DAYS:.1f} (Mean {np.mean(lai_p[mask_p > 0.5]):.2f} m²/m²)", "Greens", 0.0, 7.0, "LAI (m²/m²)"),
    (axes_lsm[1, 0], le_p,   f"3. Surface Latent Heat Flux (LE / Transpiration) | Day {SIM_DAYS:.1f} (Mean {np.mean(le_p[mask_p > 0.5]):.1f} W/m²)", "viridis", 0.0, 250.0, "LE (W/m²)"),
    (axes_lsm[1, 1], alb_p,  f"4. Composite Surface Albedo (Soil Moisture & Forest Snow Masking) | Day {SIM_DAYS:.1f}", "magma", 0.05, 0.85, "Albedo"),
]

for ax, data, title, cmap, vmin, vmax, cbar_lbl in lsm_plots:
    sc = ax.scatter(lon_deg_p, lat_deg_p, c=data, cmap=cmap, s=0.8, vmin=vmin, vmax=vmax, rasterized=True)
    ax.tricontour(lon_deg_p, lat_deg_p, mask_p, levels=[0.5], colors="black" if cmap != "magma" else "cyan", linewidths=0.5, alpha=0.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.grid(True, linestyle=":", alpha=0.4)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(cbar_lbl)

plt.tight_layout()
out_lsm_path = "output/lsm_vegetation_verification.png"
plt.savefig(out_lsm_path, dpi=150)
plt.savefig(f"output/lsm_vegetation_verification_day{SIM_DAYS:.0f}.png", dpi=150)
plt.close()
print(f"LSM Vegetation verification plot saved to: {out_lsm_path}")

print(f"\nSeasonal 3D verification plot saved to: {out_plot_path}")
print(f"Radiation verification plot saved to: {out_rad_path}")
_finish_offline_nest()
print("=== Step 5: Full 3D Seasonal Simulation COMPLETE ===")
