# CZ-NM — GPU-Native Global, Regional & LES Atmospheric Model

CZ-NM is a GPU-native CUDA/HIP + Python numerical weather prediction (NWP) and large-eddy simulation (LES) model designed to run end-to-end on a single consumer **NVIDIA (CUDA)** or **AMD Radeon (Linux ROCm/HIP)** GPU. It spans global cubed-sphere forecasts, relocatable mesoscale/convection-permitting domains, and multi-tier sub-kilometer LES nests, outputting standard CF/WRF-compatible NetCDF4 (`.nc`) files for your own visualization tools (ParaView, PyVista, Panoply, MetPy, etc.).

## Components

- **Global (`Global/`):** Hydrostatic cubed-sphere dynamical core (`C96..C384`, 90 hybrid vertical levels) coupled to a 2-way 3D baroclinic ocean & EVP sea-ice model, RRTMG radiation, 5-class microphysics, Tiedtke convection, 3D/12-month interactive aerosols, and 12-month MODIS surface climatologies.
- **Regional / Historic (`Regional/`):** Non-hydrostatic HEVI RK3 Lambert Conformal solver (`dx` from `~12 km` down to `~75 m`) with 2-moment 6-species microphysics (coupled 4th-order CW84 PPM advection & sedimentation), 6-layer enthalpy-conserving LSM, 1D OML ocean model, 3D topographic radiation, and 5-tier scale-aware turbulence/convection switching.
- **Sub-km LES (`Regional/LES/`):** Offline 1-way nesting from any parent CZ-NM `.nc` file (or live ICON-D2 / ICON-EU) with 3D vertical velocity and 6-species hydrometeor warm-start.
- **CZ-NM Studio (`cznm_studio.py`):** Local browser UI for designing domains anywhere on Earth, configuring storage paths (`cznm_paths.json`), checking live GPU VRAM headroom / max safe grid size, and estimating wall-clock runtime.

## Scale-Aware Regional / LES Regimes

| Grid Spacing (`dx`) | Regime | Deep CU | Shallow CU | 3D Topo-Rad | Turbulence / PBL | CPM Inflow |
|---|---|---|---|---|---|---|
| `>= 6000 m` | Mesoscale | ON | ON | OFF | 1D TKE / PBL | OFF |
| `3000 < dx < 6000 m` | Convection grey zone | OFF | Tapered | OFF | 1D TKE / PBL | OFF |
| `1000 <= dx <= 3000 m` | Convection-permitting | OFF | OFF | ON | 1D TKE / PBL | OFF |
| `200 < dx < 1000 m` | LES grey zone | OFF | OFF | ON | 3D Deardorff + Honnert | OFF |
| `<= 200 m` | True resolved LES | OFF | OFF | ON | 3D Deardorff (Full) + `w`/hydro `hdiff` | ON (C¹ smooth, `<=0.5 K`) |

## Static Geodata & Zero-Fallback Auto-Fetch

All static datasets download and cache automatically into your configured `static_cache_root` (zero manual logins required for default sources):

- **Regional / LES:** Copernicus DEM (`GLO-30` for `<= 1 km`, `GLO-90` above), CORINE 2018 (100 m) + ESA WorldCover 2021 (10 m), ISRIC SoilGrids v2.0 (250 m continuous hydraulic parameters), and NCAR WPS MODIS 12-month snow-free albedo, 12-month green fraction, 12-month LAI, maximum snow albedo (`SNOALB`), and annual deep-soil temperature (`SOILTEMP`).
- **Global:** Cubed-sphere grid metrics, ETOPO1 topography/landmask, 3D ocean bathymetry + NOAA WOA23 T/S climatology, 12-month MODIS vegetation, 12-month MODIS albedo/`SNOALB`/`SOILTEMP`, and 3D + 12-month aerosol climatologies.
- **Initial / Boundary Forcing:** NCEP GFS 0.25° (NOMADS live & AWS/UCAR historical 2015+), NCEP GDAS/FNL (UCAR GDEX 0.25° 2015+ / 1.0° 1999+), ARCO-ERA5 (1940+), DWD ICON-EU / ICON-D2, ECMWF IFS 0.25° (Global IC), CERRA (Europe 1984–present), NOAA 20CRv3 (1806–2015), or 1-way parent CZ-NM `.nc` nesting.

## Quick Start

### Windows (NVIDIA CUDA 12.x / 13.x)

```bash
# 0. Clone the repository (recommended over browser ZIP download)
git clone https://github.com/Peter-Sedlak/CZ-NM.git
cd CZ-NM

# 1. Install dependencies using the SAME Python interpreter you run scripts with
#    (CUDA 12.x default; if you have CUDA 13.x, install requirements-core.txt + cupy-cuda13x)
python -m pip install -r requirements.txt
# CUDA 13.x alternative:
#   python -m pip install -r requirements-core.txt
#   python -m pip install cupy-cuda13x

# 2. Verify GPU backend & all kernels (first compile takes ~30-120 s)
python tools/verify_gpu_backend.py

# 3. Interactive setup: verify GPU, choose storage directories (outputs/LBCs/static cache),
#    and optionally pre-download MODIS / Global static assets
python setup_cznm.py

# 4. Launch CZ-NM Studio (interactive map, VRAM & runtime calculator, script launcher)
python cznm_studio.py
```

*Tip on Windows: if `python` is not found or says `numpy` is missing even though it's installed, use `py -3` consistently (e.g. `py -3 -m pip install -r requirements.txt` and `py -3 tools/verify_gpu_backend.py`) so `pip` and `python` target the same interpreter.*

### Linux (NVIDIA CUDA & AMD Radeon ROCm / HIP)

```bash
git clone https://github.com/Peter-Sedlak/CZ-NM.git
cd CZ-NM

# Auto-detects NVIDIA CUDA or AMD ROCm, installs matching CuPy wheel,
# auto-configures HSA_OVERRIDE_GFX_VERSION=10.3.0 for RX 6600/6700 (gfx1032/gfx1031),
# creates activate_cznm.sh, and runs a GPU kernel self-test:
chmod +x setup_linux.sh
./setup_linux.sh              # or: ./setup_linux.sh --backend rocm  /  --backend cuda

source ./activate_cznm.sh
python tools/verify_gpu_backend.py
python cznm_studio.py
```

See [TUTORIAL.md](TUTORIAL.md) for step-by-step CLI examples (Global, Regional, Historic, nested LES, and AMD Radeon / RX 6600 notes), and [CHANGELOG.md](CHANGELOG.md) for release notes.

## Benchmarks (NVIDIA RTX 4070 SUPER 12 GB, Pure FP32 unless noted)

| Configuration | Grid Dimensions | VRAM Used | Measured Speed | Example Runtime |
|---|---|---:|---:|---:|
| Global `C160` (~62 km) | `6 × 160 × 160 × 90` | `3.6 GiB` | `~145× RT` | `~10 min` / 10 days |
| Global `C256` (~39 km, BF16-L1 + ocean offload) | `6 × 256 × 256 × 90` | `6.5 GiB` | `~35× RT` | `~41 min` / 10 days |
| Global `C320` (~31 km, BF16-L1 + ocean offload) | `6 × 320 × 320 × 90` | `9.8 GiB` | `~18× RT` | `~80 min` / 10 days |
| Regional `2.5 km` | `650 × 550 × 70` | `~5.6 GiB` | `41–57× RT` | `~22 min` / 18 h |
| LES Grey-Zone `600 m` | `900 × 500 × 70` | `~7.2 GiB` | `9.8× RT` | `~51 min` / 8 h |
| LES Grey-Zone `300 m` | `900 × 600 × 70` | `~8.2 GiB` | `4.4× RT` | `~72 min` / 5.25 h |
| True LES `150 m` | `700 × 600 × 70` | `~6.8 GiB` | `2.2× RT` | `~28 min` / 1 h |
| True LES `75 m` | `800 × 550 × 70` | `~7.1 GiB` | `1.0× RT` | `~40 min` / 40 min |

*CZ-NM Studio dynamically calculates estimated runtime and maximum safe grid size (`NX × NY × NZ` or `C<N>`) for 8 / 12 / 16 / 24 GB GPUs.*

### Approximate Maximum Safe Grids (Pure FP32, ~1.2 GiB OS reserve)

| GPU VRAM | Max Regional (`NZ=70`, FP32) | Max Global (3D Ocean Offload, BF16-L1) |
|---|---|---|
| `8 GB` | `~650 × 650 × 70` (~30 M cells) | `C240` (~42 km) |
| `12 GB` | `~850 × 850 × 70` (~51 M cells) | `C320` (~31 km) |
| `16 GB` | `~1020 × 1020 × 70` (~73 M cells) | `C384` (~26 km) |
| `24 GB` | `~1280 × 1280 × 70` (~115 M cells) | `C480` (~21 km) |

## Known Limitations

- **Single fixed physics suite:** CZ-NM ships with one custom integrated physics configuration (no swappable namelist options for multiple PBL, microphysics, cumulus, or LSM schemes).
- **Unstaggered Arakawa A-grid (Regional):** Pressure-gradient and divergence stencils use `2Δx` centered differences with a dedicated `2Δx` null-mode filter, making effective resolved convective core widths slightly broader than staggered C-grid models at identical `dx`.
- **1-way nesting only:** Child LES nests receive time-varying lateral boundaries (including 3D `w` and 6 hydrometeor species) from parent `.nc` archives, without 2-way feedback into the parent.
- **No bundled visualization suite:** Outputs are standard CF/WRF-style NetCDF4 files intended for external tools (Panoply, ParaView, PyVista, Vapor, Python/xarray/Cartopy).
- **Single-GPU only:** Multi-GPU MPI domain decomposition is not implemented.

## Platform & GPU Support

| Platform / GPU | Status | Notes |
|---|---|---|
| **Windows + NVIDIA (CUDA 12.x)** | Tested | RTX 20/30/40/50 series (`cupy-cuda12x`). Verified on RTX 4070 SUPER 12 GB. |
| **Linux + NVIDIA (CUDA 12.x)** | Supported | Native Ubuntu/Fedora/Arch (`./setup_linux.sh --backend cuda`). ~0.6 GiB extra free VRAM vs Windows WDDM. |
| **Linux + AMD Radeon (ROCm / HIP)** | Supported | RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 (RDNA4), Radeon PRO & Instinct (Wave32 & Wave64). Uses zero `rocBLAS`/`hipFFT` in model loops. Consumer RDNA2 (`RX 6600 / gfx1032`, `RX 6700 XT / gfx1031`) auto-configured via `HSA_OVERRIDE_GFX_VERSION=10.3.0`. |
| **Windows WSL2 + AMD Radeon** | RDNA3 / RDNA4 only | AMD's WSL2 driver supports RX 7000 / RX 9000 inside Ubuntu WSL2; RDNA2 (`RX 6600`) requires native Linux (dual-boot or external SSD). |
| **Native Windows + AMD Radeon** | Not supported | Prebuilt `cupy-rocm` wheels are Linux-only. |

## Reporting Bugs & Feedback

If you hit a crash, numerical blowup, download error, or unexpected result, please open a **GitHub Issue** and include:
- Your command or `cznm_studio.py` settings (`DX`, `NX × NY × NZ` or `C<N>`, forcing source, date)
- GPU model, VRAM, OS, Python, CUDA, and CuPy versions
- The full console traceback / error log

## AI Disclosure & Contributors

> **Disclaimer:** The entire codebase, documentation, and tooling in this repository were developed with AI assistance. Review, verify, and validate results independently before relying on any output.

- Project author & direction
- **Antigravity (Specifically Gemini)** — AI coding & physics engineering contributor

## Disclaimer & Intended Use

> **Important:** CZ-NM is an experimental, community-driven numerical weather model whose codebase, physics integrations, and tooling were largely built with AI assistance. It has **not** been formally peer-reviewed or systematically verified against operational NWP benchmarks.
>
> **Not recommended for:**
> - **Formal scientific studies or peer-reviewed publications** without thorough independent validation of the relevant physics and numerics.
> - **Operational weather forecasting, public warnings, or safety-critical decisions** (aviation, emergency management, infrastructure).
>
> Use it for experimentation, learning, visualization, and hobbyist/exploratory simulations — and always verify outputs against established operational models (e.g., GFS, ECMWF, ICON, WRF) and observations.

## License

Licensed under the [Apache License 2.0](LICENSE).
