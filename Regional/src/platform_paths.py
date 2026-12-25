"""
Cross-platform CUDA & storage directory configuration for CZ-NM (Windows & Linux).

Resolution priority (highest first):
  1. Environment variables: CUDA_PATH, CZNM_DATA_ROOT, CZNM_OUTPUT_ROOT,
                            CZNM_LBC_ROOT, CZNM_STATIC_CACHE
  2. Repository config file: cznm_paths.json (created by setup_cznm.py or CZ-NM Studio)
  3. Portable default: ~/cznm-data/{outputs, lbc, static_cache}
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_paths_config() -> dict:
    cfg_path = Path(os.environ.get("CZNM_PATHS_JSON", str(_REPO_ROOT / "cznm_paths.json"))).expanduser()
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _cfg_path(env_key: str, json_key: str) -> Path | None:
    v = os.environ.get(env_key, "").strip()
    if v:
        return Path(v).expanduser()
    cfg = _load_paths_config()
    jv = str(cfg.get(json_key, "") or "").strip()
    if jv:
        return Path(jv).expanduser()
    return None


def configure_cuda_env() -> tuple[str, str]:
    """Auto-detects CUDA_PATH and the directory containing cuda_bf16.h on Windows & Linux."""
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path and not os.path.isdir(cuda_path):
        cuda_path = ""

    if not cuda_path:
        candidates: list[str] = []
        if IS_WINDOWS:
            base = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
            if os.path.isdir(base):
                candidates.extend(sorted(glob.glob(os.path.join(base, "v*")), reverse=True))
        else:
            candidates.extend([
                "/usr/local/cuda",
                *sorted(glob.glob("/usr/local/cuda-*"), reverse=True),
                "/opt/cuda",
            ])
            nvcc = shutil.which("nvcc")
            if nvcc:
                candidates.append(str(Path(nvcc).resolve().parent.parent))
            candidates.append("/usr")

        for cand in candidates:
            if cand and os.path.isdir(cand):
                cuda_path = cand
                break

    if cuda_path:
        os.environ["CUDA_PATH"] = cuda_path

    inc_candidates: list[str] = []
    if cuda_path:
        inc_candidates.append(os.path.join(cuda_path, "include"))
        inc_candidates.append(os.path.join(cuda_path, "targets", "x86_64-linux", "include"))
    if not IS_WINDOWS:
        inc_candidates.extend([
            "/usr/local/cuda/include",
            "/usr/local/cuda/targets/x86_64-linux/include",
            "/opt/cuda/include",
            "/usr/include",
        ])

    cuda_inc = ""
    for inc in inc_candidates:
        if os.path.isfile(os.path.join(inc, "cuda_bf16.h")):
            cuda_inc = inc
            break
    if not cuda_inc:
        for inc in inc_candidates:
            if os.path.isdir(inc):
                cuda_inc = inc
                break

    return cuda_path, cuda_inc


def _data_root() -> Path:
    p = _cfg_path("CZNM_DATA_ROOT", "data_root")
    if p is not None:
        return p
    return Path.home() / "cznm-data"


def default_output_root() -> Path:
    p = _cfg_path("CZNM_OUTPUT_ROOT", "output_root")
    return p if p is not None else (_data_root() / "outputs")


def default_lbc_root() -> Path:
    p = _cfg_path("CZNM_LBC_ROOT", "lbc_root")
    return p if p is not None else (_data_root() / "lbc")


def default_verify_cache_dir() -> Path:
    p = _cfg_path("CZNM_VERIFY_CACHE", "verify_cache")
    return p if p is not None else (default_lbc_root() / "verify_cache")


def default_static_cache_root() -> Path:
    p = _cfg_path("CZNM_STATIC_CACHE", "static_cache_root")
    return p if p is not None else (_data_root() / "static_cache")


def default_global_out_dir() -> str:
    return str(default_output_root() / "Global")


def default_eu12km_out_dir() -> str:
    return str(default_output_root() / "Regional")


def default_ce3km_out_dir() -> str:
    return str(default_output_root() / "Regional")


def default_ce2km_out_dir() -> str:
    return str(default_output_root() / "Regional")


def default_wrfweb_script() -> str:
    return ""
