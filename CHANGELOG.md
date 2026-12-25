# Changelog

All notable changes to the public CZ-NM release are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
