#!/usr/bin/env bash
# CZ-NM - Linux Environment Setup (Dual-Boot / Native Bare-Metal)
# Usage:
#   chmod +x setup_linux.sh
#   ./setup_linux.sh
# Optional:
#   CZNM_DATA_ROOT=/mnt/nvme_ext4/cznm-data ./setup_linux.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${CZNM_VENV_DIR:-${HOME}/.venvs/cznm}"
DATA_ROOT="${CZNM_DATA_ROOT:-${HOME}/cznm-data}"

echo "========================================================================"
echo " CZ-NM Linux Setup"
echo "   Repo:      ${SCRIPT_DIR}"
echo "   Venv:      ${VENV_DIR}"
echo "   Data Root: ${DATA_ROOT} (use native ext4/XFS for fast NetCDF/LBC I/O)"
echo "========================================================================"

# 1. Verify NVIDIA driver & CUDA headers (cuda_bf16.h needed for BF16 NVRTC)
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
    echo "[WARN] cuda_bf16.h not found! Install cuda-toolkit (e.g. 'sudo apt install nvidia-cuda-toolkit' or NVIDIA CUDA 12.x repo)."
else
    echo "[OK] Found cuda_bf16.h in ${CUDA_INC}"
fi

# 2. Check native libeccodes (needed by cfgrib for GRIB2)
if ! ldconfig -p 2>/dev/null | grep -q libeccodes; then
    echo "[WARN] libeccodes not found in ldconfig. Install via: sudo apt install libeccodes0 libeccodes-dev"
fi

# 3. Create Python venv & install dependencies
mkdir -p "$(dirname "${VENV_DIR}")"
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install \
    cupy-cuda12x \
    numpy scipy matplotlib \
    netCDF4 h5py xarray cfgrib eccodes \
    ecmwf-opendata ml-dtypes Pillow requests pyproj

# 4. Create native Linux data directories
mkdir -p "${DATA_ROOT}/outputs/Global" \
         "${DATA_ROOT}/outputs/EU" \
         "${DATA_ROOT}/outputs/CE3km" \
         "${DATA_ROOT}/outputs/Regional" \
         "${DATA_ROOT}/lbc/eu12km" \
         "${DATA_ROOT}/lbc/ce3km" \
         "${DATA_ROOT}/lbc/icon_raw" \
         "${DATA_ROOT}/verify_cache"

echo ""
echo "========================================================================"
echo " Setup complete! Activate with:"
echo "   source \"${VENV_DIR}/bin/activate\""
echo "   export CZNM_DATA_ROOT=\"${DATA_ROOT}\""
echo ""
echo " Quick Global C320 (31.3 km, BF16 tendencies + FP32 hydrometeors) smoke test:"
echo "   cd \"${SCRIPT_DIR}/Global\""
echo "   python run_3d_seasonal.py --ncube 320 --days 2 --bf16_level 1 --ocean_offload --no_plots --skip_teleconnections --out_schedule fixed --out_hours 24"
echo ""
echo " Quick Regional CE-3km (pure FP32) test:"
echo "   cd \"${SCRIPT_DIR}/Regional\""
echo "   python run_forecast.py --profile ce3km --hours 24"
echo "========================================================================"
