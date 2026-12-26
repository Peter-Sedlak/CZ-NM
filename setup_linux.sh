#!/usr/bin/env bash
# CZ-NM - Linux Environment Setup (NVIDIA CUDA & AMD Radeon ROCm/HIP)
#
# Usage:
#   chmod +x setup_linux.sh
#   ./setup_linux.sh                        # Auto-detect NVIDIA CUDA or AMD ROCm
#   ./setup_linux.sh --backend cuda         # Force NVIDIA CUDA 12.x
#   ./setup_linux.sh --backend rocm         # Force AMD ROCm/HIP (RX 6000 / 7000 / 9000 / Instinct)
#
# Optional environment overrides:
#   CZNM_DATA_ROOT=/mnt/nvme_ext4/cznm-data ./setup_linux.sh
#   CZNM_VENV_DIR=~/.venvs/cznm             ./setup_linux.sh
#   CZNM_CUPY_PKG=cupy-rocm-6-3             ./setup_linux.sh --backend rocm

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${CZNM_VENV_DIR:-${HOME}/.venvs/cznm}"
DATA_ROOT="${CZNM_DATA_ROOT:-${HOME}/cznm-data}"
BACKEND="auto"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            BACKEND="${2:-auto}"
            shift 2
            ;;
        --backend=*)
            BACKEND="${1#*=}"
            shift
            ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Auto-detect GPU vendor
if [[ "${BACKEND}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        BACKEND="cuda"
    elif command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || [[ -d /opt/rocm ]]; then
        BACKEND="rocm"
    else
        echo "[ERROR] Neither NVIDIA (nvidia-smi) nor AMD ROCm (/opt/rocm, rocminfo, rocm-smi) was detected."
        echo "        - NVIDIA: install the proprietary NVIDIA Linux driver + CUDA 12.x toolkit."
        echo "        - AMD:    install ROCm 6.x/7.x (native Linux; WSL2 is supported for RDNA3/4 only)."
        exit 1
    fi
fi

echo "========================================================================"
echo " CZ-NM Linux Setup (${BACKEND^^})"
echo "   Repo:      ${SCRIPT_DIR}"
echo "   Venv:      ${VENV_DIR}"
echo "   Data Root: ${DATA_ROOT} (use native ext4/XFS for fast NetCDF/LBC I/O)"
echo "========================================================================"

HSA_OVERRIDE=""
CUPY_PKG="${CZNM_CUPY_PKG:-}"
ROCM_DIR="${ROCM_PATH:-/opt/rocm}"

if [[ "${BACKEND}" == "cuda" ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[ERROR] nvidia-smi not found. Install native NVIDIA Linux driver first."
        exit 1
    fi
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

    CUDA_INC=""
    for d in "${CUDA_PATH:-}/include" /usr/local/cuda/include /usr/local/cuda/targets/x86_64-linux/include /opt/cuda/include /usr/include; do
        if [[ -n "$d" && -f "$d/cuda_bf16.h" ]]; then
            CUDA_INC="$d"
            break
        fi
    done
    if [[ -z "$CUDA_INC" ]]; then
        echo "[WARN] cuda_bf16.h not found (needed for BF16-L1 mode). Install CUDA 12.x toolkit."
    else
        echo "[OK] Found cuda_bf16.h in ${CUDA_INC}"
    fi
    CUPY_PKG="${CUPY_PKG:-cupy-cuda12x}"

elif [[ "${BACKEND}" == "rocm" ]]; then
    # Verify /dev/kfd access (required on native Linux ROCm)
    if [[ -e /dev/kfd ]]; then
        if [[ ! -r /dev/kfd || ! -w /dev/kfd ]]; then
            echo "[WARN] Current user cannot access /dev/kfd!"
            echo "       Run: sudo usermod -aG render,video \"${USER}\" && newgrp render"
        else
            echo "[OK] /dev/kfd is accessible"
        fi
    else
        echo "[WARN] /dev/kfd not found. Ensure amdgpu-dkms / ROCm kernel driver is installed (or WSL2 RDNA3/4 driver)."
    fi

    # Detect ROCm version & map to matching CuPy ROCm package
    ROCM_VER=""
    for vf in "${ROCM_DIR}/.info/version" "${ROCM_DIR}/.info/version-rocm"; do
        if [[ -f "$vf" ]]; then
            ROCM_VER="$(head -n 1 "$vf" | cut -d'-' -f1)"
            break
        fi
    done
    echo "[OK] ROCm path: ${ROCM_DIR} | detected version: ${ROCM_VER:-unknown}"

    # Detect AMD GPU ISA (gfxXXXX) and auto-enable HSA_OVERRIDE_GFX_VERSION=10.3.0 for consumer RDNA2 (RX 6600/6700)
    GPU_ARCH=""
    if command -v rocminfo >/dev/null 2>&1; then
        GPU_ARCH="$(rocminfo 2>/dev/null | awk '/Device Type:.*GPU/{f=1} /Device Type:.*CPU/{f=0} f && /Name:.*gfx/{print $2; exit}' || true)"
    fi
    GPU_ARCH="${GPU_ARCH%%:*}"
    if [[ -n "${GPU_ARCH}" ]]; then
        echo "[OK] Detected AMD GPU ISA: ${GPU_ARCH}"
    fi
    case "${GPU_ARCH}" in
        gfx1031|gfx1032|gfx1034|gfx1035|gfx1036)
            HSA_OVERRIDE="10.3.0"
            export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE}"
            echo "[OK] Consumer RDNA2 (${GPU_ARCH}) detected -> auto-enabling HSA_OVERRIDE_GFX_VERSION=10.3.0"
            ;;
    esac

    if [[ -z "${CUPY_PKG}" ]]; then
        MAJOR="$(echo "${ROCM_VER}" | cut -d'.' -f1)"
        MINOR="$(echo "${ROCM_VER}" | cut -d'.' -f2)"
        if [[ "${MAJOR}" == "7" ]]; then
            CUPY_PKG="cupy-rocm-7-0"
        elif [[ "${MAJOR}" == "6" ]]; then
            # PyPI publishes cupy-rocm-6-x wheels matching ROCm 6.x (fallback to 6-3 if newer minor not yet tagged)
            if [[ -n "${MINOR}" && "${MINOR}" =~ ^[0-9]+$ ]]; then
                CUPY_PKG="cupy-rocm-6-${MINOR}"
            else
                CUPY_PKG="cupy-rocm-6-3"
            fi
        elif [[ "${MAJOR}" == "5" ]]; then
            CUPY_PKG="cupy-rocm-5-0"
        else
            CUPY_PKG="cupy-rocm-6-3"
        fi
    fi
    echo "[INFO] Selected CuPy package: ${CUPY_PKG}"
else
    echo "[ERROR] Invalid --backend '${BACKEND}'. Use auto, cuda, or rocm."
    exit 1
fi

# 2. Check native system libraries (eccodes for GRIB2, GDAL/PROJ for rasterio)
if ! ldconfig -p 2>/dev/null | grep -q libeccodes; then
    echo "[WARN] libeccodes not found in ldconfig."
    echo "       Ubuntu/Debian: sudo apt install libeccodes0 libeccodes-dev"
    echo "       Fedora:        sudo dnf install eccodes eccodes-devel"
    echo "       Arch:          sudo pacman -S eccodes"
fi

# 3. Create Python venv & install dependencies
mkdir -p "$(dirname "${VENV_DIR}")"
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip

if [[ -f "${SCRIPT_DIR}/requirements-core.txt" ]]; then
    python -m pip install -r "${SCRIPT_DIR}/requirements-core.txt"
else
    python -m pip install \
        numpy scipy matplotlib netCDF4 h5py Pillow \
        rasterio pyproj requests xarray cfgrib eccodes \
        ecmwf-opendata zarr gcsfs fsspec
fi

echo "[INFO] Installing GPU array backend: ${CUPY_PKG} ..."
if ! python -m pip install "${CUPY_PKG}"; then
    if [[ "${BACKEND}" == "rocm" ]]; then
        echo "[WARN] Direct install of '${CUPY_PKG}' failed (your ROCm minor version may use a nearby wheel)."
        echo "       Trying fallback wheel 'cupy-rocm-6-3' (or install AMD's wheel / build with CUPY_INSTALL_USE_HIP=1)..."
        python -m pip install cupy-rocm-6-3 || {
            echo "[ERROR] Could not install a prebuilt cupy-rocm wheel automatically."
            echo "        For ROCm ${ROCM_VER:-6.x}, try:"
            echo "          1) List available wheels: pip index versions cupy-rocm-6-3 cupy-rocm-7-0"
            echo "          2) Or build from source:  ROCM_HOME=${ROCM_DIR} CUPY_INSTALL_USE_HIP=1 HCC_AMDGPU_TARGET=${GPU_ARCH:-gfx1030} pip install cupy"
            exit 1
        }
    else
        exit 1
    fi
fi

# 4. Create native Linux data directories
mkdir -p "${DATA_ROOT}/outputs/Global" \
         "${DATA_ROOT}/outputs/Regional" \
         "${DATA_ROOT}/outputs/LES" \
         "${DATA_ROOT}/outputs/Historic" \
         "${DATA_ROOT}/lbc/regional_3km" \
         "${DATA_ROOT}/lbc/regional_9km" \
         "${DATA_ROOT}/lbc/les/les400m" \
         "${DATA_ROOT}/lbc/historic" \
         "${DATA_ROOT}/static_cache"

# 5. Generate convenience activation helper script
ACTIVATE_FILE="${SCRIPT_DIR}/activate_cznm.sh"
{
    echo "#!/usr/bin/env bash"
    echo "# Source this file before running CZ-NM:  source ./activate_cznm.sh"
    echo "source \"${VENV_DIR}/bin/activate\""
    echo "export CZNM_DATA_ROOT=\"${DATA_ROOT}\""
    if [[ "${BACKEND}" == "rocm" ]]; then
        echo "export ROCM_PATH=\"${ROCM_DIR}\""
        echo "export ROCM_HOME=\"${ROCM_DIR}\""
        echo "export LD_LIBRARY_PATH=\"${ROCM_DIR}/lib:\${LD_LIBRARY_PATH:-}\""
        if [[ -n "${HSA_OVERRIDE}" ]]; then
            echo "export HSA_OVERRIDE_GFX_VERSION=\"${HSA_OVERRIDE}\""
        fi
    fi
} > "${ACTIVATE_FILE}"
chmod +x "${ACTIVATE_FILE}"

# 6. Run quick GPU kernel compile & execution self-test
if [[ -f "${SCRIPT_DIR}/tools/verify_gpu_backend.py" ]]; then
    echo ""
    echo "[INFO] Running GPU backend self-test (kernel compile + warp shuffle + BF16 check)..."
    if [[ "${BACKEND}" == "rocm" ]]; then
        export ROCM_PATH="${ROCM_DIR}"
        export ROCM_HOME="${ROCM_DIR}"
        export LD_LIBRARY_PATH="${ROCM_DIR}/lib:${LD_LIBRARY_PATH:-}"
    fi
    python "${SCRIPT_DIR}/tools/verify_gpu_backend.py" --quick || echo "[WARN] GPU self-test reported an issue — inspect output above."
fi

echo ""
echo "========================================================================"
echo " Setup complete! Activate your environment anytime with:"
echo "   source \"${ACTIVATE_FILE}\""
echo ""
echo " 1) Verify ALL Global & Regional GPU kernels:"
echo "    python tools/verify_gpu_backend.py"
echo ""
echo " 2) Launch CZ-NM Studio (interactive map, VRAM & runtime calculator):"
echo "    python cznm_studio.py"
echo ""
echo " 3) Quick Global C160 (~62 km, ~3.6 GiB VRAM — safe for 8 GB GPUs like RX 6600):"
echo "    cd \"${SCRIPT_DIR}/Global\""
echo "    python run_3d_seasonal.py --ncube 160 --days 2 --no_plots --skip_teleconnections --out_schedule fixed --out_hours 24"
echo ""
echo " 4) Quick Regional 3 km (500x450x70, ~3.8 GiB VRAM — safe for 8 GB GPUs):"
echo "    cd \"${SCRIPT_DIR}/Regional\""
echo "    python run_forecast.py --profile regional_3km --hours 6"
echo "========================================================================"
