# CZ-NM Tutorial

This guide walks through initial setup, storage configuration, and running Global, Regional, Historical, and nested Sub-km LES simulations.

## 1. Prerequisites

- **GPU:** 8 GB+ VRAM (12 GB+ recommended):
  - **NVIDIA (Windows or Linux):** CUDA 12.x (`cupy-cuda12x`) or CUDA 13.x (`cupy-cuda13x`)
  - **AMD Radeon (Linux ROCm 6.x / 7.x):** RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 (RDNA4), Radeon PRO, or Instinct (`cupy-rocm-*`)
- **Python:** 3.10+

### Windows (NVIDIA CUDA)

```bash
# Use `python -m pip` (or `py -3 -m pip`) so pip matches your active interpreter:
python -m pip install -r requirements.txt
# If you have CUDA 13.x installed instead of 12.x:
#   python -m pip install -r requirements-core.txt
#   python -m pip install cupy-cuda13x

python tools/verify_gpu_backend.py   # first compile sweeps all kernels (~30-120 s)
```

### Linux (NVIDIA CUDA or AMD Radeon ROCm)

Install `libeccodes` (`sudo apt install libeccodes0 libeccodes-dev` on Ubuntu/Debian), then run the automated setup script:

```bash
chmod +x setup_linux.sh
./setup_linux.sh                   # Auto-detects NVIDIA CUDA or AMD ROCm
# Or explicitly:
./setup_linux.sh --backend cuda
./setup_linux.sh --backend rocm
```

Activate the generated environment before running CZ-NM:

```bash
source ./activate_cznm.sh
python tools/verify_gpu_backend.py
```

### AMD Radeon RX 6600 / 6700 (`gfx1032` / `gfx1031`, 8 GB VRAM) Notes

- **OS requirement:** Use **native Linux** (e.g., Ubuntu 24.04 dual-boot or external USB SSD). AMD's WSL2 ROCm driver does not support RDNA2 cards (WSL2 ROCm works on RX 7000/9000 only).
- **Driver permissions:** Ensure your Linux user is in the `render` and `video` groups (`sudo usermod -aG render,video $USER`, then log out and back in).
- **Architecture override:** `setup_linux.sh` and `activate_cznm.sh` automatically export `HSA_OVERRIDE_GFX_VERSION=10.3.0` for `gfx1031`/`gfx1032` GPUs.
- **No `rocBLAS` / `hipFFT` required:** CZ-NM's dynamical cores, physics, 3D ocean JEBAR solver, and 3DVar run pure JIT-compiled HIP kernels + CuPy elementwise ops, avoiding `rocBLAS` Tensile binary mismatches on consumer RDNA2 cards.
- **Recommended 8 GB starting grids:**
  - Regional 3 km: `500 × 450 × 70` FP32 (~3.8 GiB VRAM)
  - Global `C160` (~62 km): `6 × 160 × 160 × 90` FP32 (~3.6 GiB VRAM)
  - Global `C240` (~42 km): `--bf16_level 1 --couple_ocean --ocean_offload` (~6.0 GiB VRAM)

## 2. First-Time Setup & Storage Directories

Run the interactive setup wizard:

```bash
python setup_cznm.py
```

It will:
1. Verify CUDA, CuPy, GPU memory, and installed Python packages.
2. Ask where you want to store:
   - **Outputs** (`output_root`) — NetCDF `.nc` forecast archives (plan for 50–500 GB if running long LES cases)
   - **LBC / Raw Cache** (`lbc_root`) — downloaded GFS/ERA5/ICON forcing and nest keyframes
   - **Static Cache** (`static_cache_root`) — Copernicus DEM, CORINE/WorldCover, SoilGrids, and NCAR WPS MODIS archives
3. Save your directories into `cznm_paths.json` (you can also edit them anytime inside CZ-NM Studio → Tab 3, or override via `CZNM_OUTPUT_ROOT`, `CZNM_LBC_ROOT`, `CZNM_STATIC_CACHE`).
4. Optionally pre-download the shared NCAR WPS MODIS archives (~135 MB) and build Global static stacks (`C160` / `C256` / `C320`).

Headless / scripted setup example:

```bash
python setup_cznm.py --non-interactive \
  --output-root /data/cznm/outputs \
  --lbc-root /data/cznm/lbc \
  --static-cache /data/cznm/static \
  --download-regional-modis \
  --build-global 160
```

## 3. Using CZ-NM Studio (Easiest Workflow)

Launch the local web interface:

```bash
python cznm_studio.py
```

1. **Tab 1 (Regional / LES / Historic):** Click or drag the map pin anywhere on Earth, pick `NX`, `NY`, `NZ`, `DX`, forcing source, and forecast hours. Studio automatically tunes timesteps, sponge width, and scale-aware physics, estimates VRAM, runtime, and maximum safe grid size, and generates a ready-to-run script.
2. **Tab 2 (Global Cubed-Sphere):** Choose `C96..C384`, precision (`FP32` or `BF16-L1`), and 3D ocean mode (GPU-resident or pinned RAM offload).
3. **Tab 3 (Storage & Benchmarks):** View free disk space and update `cznm_paths.json` without touching code.

## 4. CLI Examples

### A. Global Forecast (`C160` ~62 km, 5 days, ECMWF IFS IC)

```bash
cd Global
python -u tools/ingest_analysis.py --ncube 160 --source ecmwf --cycle 00 --out output/initial_analysis.npz
python -u run_3d_seasonal.py --ncube 160 --days 5 --dt 120 --init_analysis output/initial_analysis.npz --no_plots
```

*Missing static files (`grid_c160.bin`, `surface_c160.npz`, `ocean_grid_c160.npz`, `vegetation_monthly_c160.npz`, `surface_clim_c160.npz`, `aerosol_c160.npz`) are generated automatically on first run.*

For higher resolution (`C256` or `C320`) on a 12 GB GPU, enable BF16-L1 storage and pinned RAM ocean offload:

```bash
python -u run_3d_seasonal.py --ncube 256 --days 10 --dt 75 --bf16_level 1 --couple_ocean --ocean_offload --init_analysis output/initial_analysis_c256.npz --no_plots
```

### B. Relocatable Regional / Historical Run (Anywhere on Earth, GFS 0.25°)

```bash
python -u Regional/Historic/run_historic.py \
  --source gfs --date 20240521 --init 00 --hours 24 \
  --center_lat 41.5 --center_lon -94.0 \
  --nx 500 --ny 450 --nz 70 --dx 3000 --tag my_storm_3km \
  --out_interval_min 15
```

- Automatically downloads Copernicus DEM, WorldCover/CORINE, SoilGrids 250 m, and 12-month MODIS climatologies (`albedo_monthly`, `veg_monthly`, `lai_monthly`, `snoalb`, `soiltemp`) into your static cache and builds `Regional/data/static/static_my_storm_3km.npz`.
- Output is streamed directly to `<output_root>/Historic/cznm_hist_my_storm_3km_gfs_20240521_00Z.nc`.

You can also use `--source era5 --era5_backend arco` (1940–present via Google Cloud ARCO-ERA5, zero login) or `--source icon_eu` (Europe).

### C. Sub-km LES Downscaling (1-Way Nest from Parent `.nc`)

Nest a `600 m` (or `300 m` / `150 m`) domain directly inside any parent CZ-NM `.nc` output:

```bash
python -u Regional/LES/run_les.py \
  --lbc_source cznm_nest \
  --parent_nc "/path/to/outputs/Historic/cznm_hist_my_storm_3km_gfs_20240521_00Z.nc" \
  --center_lat 41.5 --center_lon -94.0 \
  --nx 700 --ny 500 --nz 70 --dx 600 --tag my_storm_600m \
  --start_hour 12 --start_min 0 --hours 6 \
  --lbc_cadence_min 15 --out_interval_min 5 --radt 120
```

To downscale further (e.g. `600 m → 150 m` true LES), pass the `600 m` `.nc` file as `--parent_nc` with `--dx 150`, `--lbc_cadence_min 5`, and `--out_interval_min 1`.

## 5. Inspecting NetCDF Outputs

Outputs follow standard CF / WRF-ARW naming (`XLAT`, `XLONG`, `HGT`, `T2`, `U10`, `V10`, `PSFC`, `REFL_10CM`, `RAINNC`, `U`, `V`, `W`, `T`, `QVAPOR`, `QCLOUD`, `QRAIN`, `QICE`, `QSNOW`, `QGRAUP`, `QHAIL`, etc.):

```python
import xarray as xr

ds = xr.open_dataset("/path/to/outputs/Historic/cznm_hist_my_storm_3km_gfs_20240521_00Z.nc")
print(ds)
print("Max 2m Temp [C]:", float(ds["T2"].max() - 273.15))
print("Max Composite dBZ:", float(ds["REFL_10CM"].max()))
```
