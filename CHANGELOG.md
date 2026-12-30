# Changelog

All notable changes to the public CZ-NM release are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-30

Zero-login NCEP GDAS/FNL historic forcing (`1999–present`), open-ended CERRA date range (`1984–present`), cross-pipeline inland lake/river temperature fix, source-aware historic soil moisture transfer, calibrated 2-moment hail/graupel microphysics, and a physical `dt`-independent warm-ground hail melt reservoir.

### Added
- **Zero-login NCEP GDAS/FNL historic forcing (`--source fnl`, `1999–present`):** Added `fetch_fnl_frames()` in `Regional/Historic/fetch_gfs.py` and wired `fnl` into `historic_config.py`, `run_historic.py`, `lbc_bridge_historic.py`, `__init__.py`, `lsm_engine.py`, `cznm_studio.html`, and `README.md`. Uses UCAR GDEX (`data.gdex.ucar.edu` primary, OSDF CDN fallback): `d083003` (`0.25°`, 3-hourly / 6-hourly) for `2015-07-08+` and `d083002` (`1.0°`, 6-hourly GRIB2/GRIB1) for `1999-07-30..2015-07-07`. Handles legacy pre-2019 soil temperature decoding (`t` alongside `st` on `depthBelowLandLayer`) and 2-layer GRIB1 soil depths.
- **Prognostic warm-ground surface hail melt reservoir (`Regional/src/phys/lsm_surface.cu`, `Regional/src/phys/lsm_engine.py`):** Separated convective hail/graupel (`d_precip_hail_rate`) from synoptic snow (`d_precip_solid_rate`) and introduced a prognostic warm-ground surface hail reservoir (`d_hail_we`, keeping `SNOWH` clean on warm summer ground while merging into snowpack on cold ground). Melting uses Poisson monolayer coverage (`W0 = 6.0 kg/m²`), spherical `m^(2/3)` finite-time stone surface-area scaling, and four `dt`-independent heat pathways (soil conduction, bulk-flux turbulent air sensible/condensation heat, net ice radiation with `0.55` fresh hail albedo, and warm rain enthalpy). Also replaced the `dt`-dependent warm-ground wet-snow melt cap with steady-state `g_tot`.

### Changed
- **CERRA temporal range extended to `1984–present`:** Removed the hardcoded `2021-06-30` upper cutoff in `Regional/Historic/historic_config.py` (`CERRA_END = None`) and updated labels, docstrings, `cznm_studio.html`, and `README.md`.
- **Regional 2M microphysics reflectivity & hail calibration (`Regional/src/phys/microphysics_2m.cu`):** Replaced the fixed graupel reflectivity floor (`N0g_min = 1.33e6 m^-4`) with a Thompson (2008)-style mass-adaptive floor relaxing to `3e4 m^-4` in heavy convective cores. Added a physical `N0h_min = 1e4 m^-4` hail reflectivity floor, `9.5 mm` S/C-band `dm^3.5` Mie rolloff, and capped wet-hail dielectric (`0.28` instead of `0.40`), eliminating `>= 70 dBZ` melting-layer hail spikes while preserving `55–68 dBZ` convective cores. Kept `<= 2 km` `qg -> qh` and Bigg hail thresholds unchanged (`f_meso` ramps over `DX in [2 km, 3 km]`), set `DM_H_MAX = 30 mm`, `M_H_EMBRYO = 3.0 mm`, wet-hail melting capacitance `1.40`, and included heavy graupel (`> 1.5 g/kg`) in `hail_max2d`.

### Fixed
- **Ocean-SST extrapolation onto inland lakes & rivers across all pipelines (`Regional/Historic/lbc_bridge_historic.py`, `Regional/src/lbc_pipeline.py`, `Regional/LES/lbc_bridge_les.py`, `Global/tools/nest_lbc_bridge.py`, `Regional/src/phys/lsm_engine.py`):** Restricted sea/ocean SST EDT strictly to low-elevation coastal sea (`<= 35 km` physical distance from `(fr_land < 0.05) & (zs <= 15 m)` and child `zs <= 15 m` ASL). Inland lakes and rivers now initialize from local multi-day thermal equilibrium (`0.75 * T_soil_mid_adj + 0.25 * T2m_adj`, clipped `[273.5, 305.0 K]`; Global-nest blends lapse-adjusted land surface + air temp). Also fixed the grid-cell vs km bug in `lbc_pipeline.py`, loaded `HSURF` before sea masking, lapse-adjusted `T_SO_18`, added `T_2M` fallback when `T_SO_18` is absent, and added a runtime `initialize_state` guard in `lsm_engine.py` to fix cached legacy LBCs automatically.
- **External-source historic soil moisture hydraulic mismatch (`Regional/Historic/lbc_bridge_historic.py`, `Regional/src/phys/lsm_engine.py`):** Added source-aware `soil_smi` + `soil_source` export using parent LSM native hydraulics (`gfs`/`gfs_anl`/`fnl`: `0.095/0.305/0.450`, `20crv3`: `0.100/0.310/0.450`, `cerra`: `0.170/0.335/0.460`, `era5`: `0.171/0.323/0.439`) and automatic source-aware SMI remapping in `lsm_engine.py` so GFS/ERA5/CERRA/20CRv3 soil moisture maps cleanly onto SoilGrids 250 m hydraulics without wilting summer vegetation or inflating spring CERRA soil. Explicitly guarded `/les/` and `/cznm_` paths so SoilGrids-to-SoilGrids child nests are never double-remapped.

## [1.1.1] - 2026-12-28

Hotfix for Windows CUDA compilation failures caused by non-ASCII/Czech comments in `.cu`/`.cuh` files, plus CUDA 12.x/13.x and Python interpreter setup improvements.

### Fixed
- **Pure 7-bit ASCII CUDA/HIP sources (fixes `verify_gpu_backend.py` compile failures on non-UTF-8 Windows locales):** Translated/sanitized all Czech comments and Unicode symbols (`°`, `—`, diacritics) to pure ASCII across `Global/src/common.cuh`, `Global/src/dycore_hydro.cu`, `Global/src/surface_module.cu`, `Global/src/post_interp.cu`, `Global/src/phys/phys_held_suarez.cu`, `Global/src/phys/phys_micro.cu`, `Regional/src/da/radar_lhn.cu`, `Regional/src/phys/microphysics_phase2.cu`, `Regional/src/phys/ocean_oml.cu`, and `Regional/src/phys/shallow_cumulus.cu`.
- **CUDA 12.x vs 13.x detection (`setup_cznm.py`, `requirements.txt`):** Detects the installed CUDA major version (`CUDA_PATH`, `nvcc --version`, `nvidia-smi`) and recommends `cupy-cuda13x` on CUDA 13.x instead of always suggesting `cupy-cuda12x`.
- **Clearer missing-dependency errors & interpreter consistency (`setup_cznm.py`, `tools/verify_gpu_backend.py`):** Prints actionable `<sys.executable> -m pip install ...` hints when `numpy` or `cupy` is missing from the active Python interpreter instead of crashing with an import traceback, and updates the kernel-sweep timing message (`~30-120 s` on first compile).
- **Documentation (`README.md`, `TUTORIAL.md`):** Fixed the `git clone` URL typo (`helipocitac` → `Peter-Sedlak`), updated `pip install` commands to `python -m pip` (plus Windows `py -3` tip), documented CUDA 13.x installation (`requirements-core.txt` + `cupy-cuda13x`), and corrected the first-run compile time estimate.

## [1.1.0] - 2026-12-27

Full Linux support (NVIDIA CUDA + AMD Radeon ROCm/HIP), CZ-NM Studio security hardening, and Global/Regional physics fixes.

### Security
- **CZ-NM Studio CSRF, Origin & DNS-rebinding protection (`cznm_studio.py`, `cznm_studio.html`):** Hardened both `/api/launch` and `/api/paths` against drive-by browser requests from external websites. Added a per-session cryptographic CSRF token (`X-CZNM-Token` injected via `<meta name="cznm-token">`, verified with `hmac.compare_digest`), strict `Host` header allowlist, `Origin` + `Sec-Fetch-Site` enforcement (blocking `Origin: null` and `OPTIONS` preflights), `Content-Type: application/json` enforcement (blocking simple `text/plain` CORS POSTs), `256 KiB` request cap, Windows reserved-name and `JOBS_DIR.resolve()` containment checks, response hardening headers (`X-Frame-Options: DENY`, `CSP: frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`), and a startup warning for non-loopback `--host` bindings.

### Added
- **Unified CUDA & ROCm/HIP GPU backend (`Global/src/gpu_backend.py`, `Regional/src/gpu_backend.py`):** Auto-detects NVIDIA CUDA vs AMD ROCm/HIP (`nvidia-smi`, `rocm-smi`/`rocminfo`, `cupy.cuda.Device()`), compiles all 36 `RawModule` kernels under strict IEEE-754 with automatic `hipRTC` → `hipcc` fallback, gates HIP Graph capture safely (`CZNM_ALLOW_HIP_GRAPH=1` opt-in), and replaces all CuPy BLAS calls with BLAS-free `gpu_l2_norm` / elementwise sums (zero `rocBLAS` / `hipFFT` required).
- **GPU backend verification tool (`tools/verify_gpu_backend.py`):** Verifies BF16 storage round-trip, 32-lane sub-warp shuffle parity on `(32, 4, 1)` blocks (Wave32 & Wave64 safe), BLAS-free norms, and compiles every Global & Regional `.cu` kernel.
- **Automated Linux CUDA & ROCm installer (`setup_linux.sh`):** Supports `--backend auto|cuda|rocm`, checks `/dev/kfd` permissions and `libeccodes`, auto-detects consumer RDNA2 GPUs (`RX 6600 / gfx1032`, `RX 6700 XT / gfx1031`) to configure `HSA_OVERRIDE_GFX_VERSION=10.3.0`, installs matching `cupy-cuda12x` or `cupy-rocm-*` wheels, generates `activate_cznm.sh`, and runs a GPU smoke test.
- **Split requirements (`requirements-core.txt` + `requirements.txt`):** Separated GPU-agnostic scientific dependencies (`h5py`, `ecmwf-opendata`, `rasterio`, `zarr`, `gcsfs`, etc.) from `cupy-cuda12x` for cleaner Linux ROCm installs.

### Changed
- **Portable GPU kernels (`.cu` / `.cuh`):**
  - `Global/src/phys/phys_radiation.cu`: Wrapped all 29 warp-shuffle calls in `cznm_shfl_up/down/xor` (`__shfl_*` with explicit `width=32` on HIP so both Wave32 RDNA2/3/4 and Wave64 CDNA/GCN match bit-for-bit).
  - `Global/src/common.cuh`, `Regional/src/common.cuh`, `Regional/src/phys/horiz_diffusion.cu`: Added header-free, bit-exact IEEE-754 BF16 bit-conversion helpers on `__HIP_PLATFORM_AMD__` (no `<cuda_bf16.h>` or hardware BF16 ALU required).
  - `Global/src/dycore_hydro.cu`, `Regional/src/dycore_rk3_hevi.cu`, `Regional/src/phys/microphysics_2m.cu`: Guarded 2-argument `__launch_bounds__` via `CZNM_LAUNCH_BOUNDS` to avoid forced VGPR spilling on RDNA2 CUs.
- **CZ-NM Studio & `setup_cznm.py`:** Cross-vendor NVIDIA/AMD GPU detection, automatic `0.6 GiB` OS VRAM reserve on Linux (vs `1.2 GiB` Windows WDDM), headless Linux browser-launch guard, and automatic `export HSA_OVERRIDE_GFX_VERSION=10.3.0` emission in generated Linux scripts for consumer RDNA2 cards.

### Fixed
- **Global cumulus dewpoint & MUCAPE blowup (`Global/src/phys/phys_cumulus.cu`):** Switched convective interface fluxes from downwind `env[k]` to strictly upwind `env[k-1]` (`theta`, `qv`, `ua`, `ub`), added a CFL-safe monotone sub-cloud mass-flux taper with an entraining sub-cloud plume, replaced the `-6 K`-clamped saturated downdraft with an MSE-consistent 90%-RH subsaturated downdraft, and added a 95%-RH wet-bulb cap on `dqv_dd` with exact rain closure.
- **Regional & Global LSM snow-depth `T_skin` clamp (`Regional/src/phys/lsm_surface.cu`, `Regional/src/phys/lsm_engine.py`, `Global/src/phys/lsm_coupled.cuh`, `Global/run_3d_seasonal.py`):** Replaced the hard composite skin clamp over snow with a two-tile canopy/terrain snow-cover formulation (`f_snow`, `f_snow_max`) and MODIS-consistent open-snow albedo cap, evaluated melt excess `F_excess` strictly on the snow tile so bare/forest fractions warm freely above `0 °C`, ported the flux-consistent `qsurf` diagnostic to Global, and synced `t=0` initial albedo and skin temperature.
- **Regional cloud-top level-stepping artifacts (`Regional/src/phys/shallow_cumulus.cu`, `Regional/src/phys/pbl_tke.cu`):** Replaced integer `k_top` cutoff in `shallow_cumulus.cu` with a continuous zero-crossing `z_top_cont`, interface-evaluated mass flux with a C¹ cubic top taper `(1 - s)²(1 + 1.5s)`, and upwind environmental return-flow subsidence (`h_col[k+1]`, `q_col[k+1]`). Updated `pbl_calc_n2` in `pbl_tke.cu` to require cloud water in both adjacent layers (`min(qc_u, qc_d)`) and smoothly blend dry N² to moist Nₘ² over `[0, 5e-5 kg/kg]`.
- Removed unused `ml_dtypes` dependency from `Regional/src/bf16_utils.py` (replaced with pure NumPy IEEE-754 BF16 rounding).
- Added `backend_kwargs={"indexpath": ""}` to remaining `cfgrib` readers in `Global/tools/build_surface.py`, `Global/tools/ingest_analysis.py`, and `Regional/src/static_geodata.py`.

## [1.0.0] - 2026-12-25

Initial public release of CZ-NM (GPU-native Global, Regional, Historic & Sub-km LES atmospheric model).

### Added
- **Standalone model-only repository:** Core `Global/`, `Regional/` (`Historic/` & `LES/`), and `CZ-NM Studio` without external web viewers or personal operational domain presets.
- **Interactive setup & downloader (`setup_cznm.py`):** Verifies GPU/CUDA/Python environment, lets users configure `output_root`, `lbc_root`, and `static_cache_root` (`cznm_paths.json`), and optionally pre-downloads NCAR WPS MODIS archives and Global static stacks (`C160` / `C256` / `C320`).
- **Regional 12-month MODIS surface climatologies:** Added `albedo_monthly`, `veg_monthly`, `lai_monthly`, `snoalb`, and lapse-corrected `soiltemp` (2.1 m deep-soil lower boundary condition) to `build_static_land_soil.py` and `lsm_surface.cu`.
- **Zero-fallback Global auto-builders:** `run_3d_seasonal.py` automatically generates missing `grid_c*.bin`, `surface_c*.npz`, `ocean_grid_c*.npz` (ETOPO1 + WOA23), `vegetation_monthly_c*.npz`, `surface_clim_c*.npz`, and 3D/12-month aerosol climatologies via clean subprocesses.
- **Unified 5-tier scale-aware regime ladder:** Consistent switches across Python, CUDA, and Studio for `>= 6 km`, `3–6 km`, `1–3 km`, `200 m–1 km` (LES grey zone), and `<= 200 m` (true resolved LES).
- **CZ-NM Studio upgrades:** Portable storage path configuration tab, live RTX 4070 SUPER runtime estimator, and maximum safe grid calculator (`NX × NY × NZ` / `C<N>`).
- **Documentation & licensing:** `README.md`, `TUTORIAL.md`, `requirements.txt`, `.gitignore`, Apache 2.0 `LICENSE`, AI disclosure, bug reporting guide, and Linux/ROCm roadmap.

### Changed
- **2-moment microphysics advection & sedimentation:** Upgraded to coupled 4th-order `(q, N)` CW84 PPM horizontally, vertically, and during sedimentation, with smooth `LES_BLEND` hail/`qg → qh`/boundary transitions across `200 m–1 km`.
- **Horizontal diffusion:** Lowered `cs_smag` to `0.20` and gated explicit `d_w` and 12-hydrometeor horizontal diffusion to true resolved LES (`<= 200 m`).
- **CPM inflow perturbations:** Upgraded to smooth C¹ cosine-blended trilinear cells with a `sin²` strip envelope, lowered Eckert cap (`1.50 K → 0.50 K`), and enabled auto-CPM only for `dx <= 200 m`.
- **Portable paths:** Replaced hardcoded drive paths with `cznm_paths.json` / environment variables / `~/cznm-data`.

### Fixed
- **Windows Defender / Chrome ZIP false positive:** Removed `cznm_studio.bat` and replaced `cmd.exe /k` launching in `cznm_studio.py` with direct `sys.executable` execution (`6dc9cf2`).
- **Pre-2021 GFS historic ingestion:** Handled split `cfgrib` pressure-level datasets cleanly across `t`, `u`, and `v`.
- **Global aerosol builder invocation:** Switched from in-process `main()` call (which hit `argparse` conflicts) to `subprocess.run`.
