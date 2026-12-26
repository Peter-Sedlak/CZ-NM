"""
Unified GPU backend abstraction for CZ-NM (NVIDIA CUDA + AMD ROCm/HIP, Windows & Linux).

Provides:
  - Runtime detection of CUDA vs ROCm/HIP (`is_hip()`, `backend_name()`)
  - Cross-vendor GPU hardware/VRAM/ISA inspection (`detect_gpu_info()`)
  - Centralized `cp.RawModule` compilation (`compile_raw_module()`) with strict IEEE-754 flags
    and automatic hipRTC -> hipcc fallback on ROCm
  - Safe HIP Graph gating (`graphs_enabled()`), safe FFT plan-cache cleanup, and BLAS-free L2 norm
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence

IS_WINDOWS = sys.platform == "win32"

# Consumer RDNA2 ISAs that require HSA_OVERRIDE_GFX_VERSION=10.3.0 on Linux ROCm
_RDNA2_OVERRIDE_ARCHS = {"gfx1031", "gfx1032", "gfx1034", "gfx1035", "gfx1036"}


def is_hip() -> bool:
    """Returns True when running on CuPy built against AMD ROCm/HIP."""
    try:
        import cupy as cp
        return bool(getattr(cp.cuda.runtime, "is_hip", False))
    except Exception:
        return False


def backend_name() -> str:
    return "ROCm/HIP" if is_hip() else "CUDA"


def configure_rocm_env() -> tuple[str, str]:
    """Auto-detects ROCM_PATH / HIP_PATH and its include directory on Linux."""
    rocm_path = (
        os.environ.get("ROCM_PATH", "").strip()
        or os.environ.get("ROCM_HOME", "").strip()
        or os.environ.get("HIP_PATH", "").strip()
    )
    if rocm_path and not os.path.isdir(rocm_path):
        rocm_path = ""

    if not rocm_path and not IS_WINDOWS:
        candidates = [
            "/opt/rocm",
            *sorted(glob.glob("/opt/rocm-*"), reverse=True),
        ]
        hipcc = shutil.which("hipcc")
        if hipcc:
            candidates.append(str(Path(hipcc).resolve().parent.parent))
        candidates.append("/usr")
        for cand in candidates:
            if cand and os.path.isdir(cand) and (
                os.path.isdir(os.path.join(cand, "include", "hip"))
                or os.path.isfile(os.path.join(cand, "bin", "hipcc"))
            ):
                rocm_path = cand
                break

    if rocm_path:
        os.environ.setdefault("ROCM_PATH", rocm_path)
        os.environ.setdefault("ROCM_HOME", rocm_path)

    rocm_inc = ""
    if rocm_path:
        inc = os.path.join(rocm_path, "include")
        if os.path.isdir(inc):
            rocm_inc = inc
    return rocm_path, rocm_inc


def _parse_rocminfo_arch() -> tuple[str, str]:
    """Returns (arch, marketing_name) from rocminfo on Linux ROCm, or ('', '')."""
    if not shutil.which("rocminfo"):
        return "", ""
    try:
        out = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL, timeout=4)
    except Exception:
        return "", ""
    arch = ""
    mkt = ""
    in_gpu = False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Device Type:") and "GPU" in s:
            in_gpu = True
        elif s.startswith("Device Type:") and "CPU" in s:
            in_gpu = False
        if in_gpu:
            if s.startswith("Name:") and "gfx" in s and not arch:
                m = re.search(r"(gfx\w+)", s)
                if m:
                    arch = m.group(1)
            elif s.startswith("Marketing Name:") and not mkt:
                mkt = s.split(":", 1)[1].strip()
    return arch, mkt


def _detect_nvidia_smi() -> dict | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip().splitlines()[0]
        name, tot, free, used, temp = [x.strip() for x in out.split(",")]
        arch = ""
        try:
            cc = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip().splitlines()[0].strip()
            if cc:
                arch = "sm_" + cc.replace(".", "")
        except Exception:
            pass
        return {
            "detected": True,
            "vendor": "nvidia",
            "backend": "CUDA",
            "name": name,
            "arch": arch,
            "total_gib": round(float(tot) / 1024.0, 2),
            "free_gib": round(float(free) / 1024.0, 2),
            "used_gib": round(float(used) / 1024.0, 2),
            "temp_c": int(float(temp)) if temp.replace(".", "", 1).isdigit() else 0,
            "needs_hsa_override": False,
            "hsa_override_recommended": "",
        }
    except Exception:
        return None


def _detect_rocm_smi() -> dict | None:
    arch, mkt_name = _parse_rocminfo_arch()
    # Try rocm-smi JSON first (widely available on ROCm 5.x/6.x/7.x)
    if shutil.which("rocm-smi"):
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--showtemp", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            data = json.loads(out)
            if isinstance(data, dict) and data:
                card = next(iter(data.values()))
                if isinstance(card, dict):
                    name = (
                        card.get("Card series")
                        or card.get("Card Series")
                        or card.get("Card model")
                        or card.get("Card Model")
                        or mkt_name
                        or "AMD Radeon GPU"
                    )
                    tot_b = float(card.get("VRAM Total Memory (B)", 0) or 0)
                    used_b = float(card.get("VRAM Total Used Memory (B)", 0) or 0)
                    tot_gib = round(tot_b / (1024.0**3), 2) if tot_b > 0 else 8.0
                    used_gib = round(used_b / (1024.0**3), 2) if used_b >= 0 else 0.0
                    free_gib = round(max(tot_gib - used_gib, 0.0), 2)
                    temp_c = 0
                    for k, v in card.items():
                        if "temperature" in k.lower() and "edge" in k.lower():
                            try:
                                temp_c = int(float(v))
                                break
                            except Exception:
                                pass
                    base_arch = arch.split(":")[0]
                    needs_ov = base_arch in _RDNA2_OVERRIDE_ARCHS
                    return {
                        "detected": True,
                        "vendor": "amd",
                        "backend": "ROCm/HIP",
                        "name": str(name).strip(),
                        "arch": base_arch,
                        "total_gib": tot_gib,
                        "free_gib": free_gib,
                        "used_gib": used_gib,
                        "temp_c": temp_c,
                        "needs_hsa_override": needs_ov,
                        "hsa_override_recommended": "10.3.0" if needs_ov else "",
                    }
        except Exception:
            pass
    if arch or mkt_name:
        base_arch = arch.split(":")[0]
        needs_ov = base_arch in _RDNA2_OVERRIDE_ARCHS
        return {
            "detected": True,
            "vendor": "amd",
            "backend": "ROCm/HIP",
            "name": mkt_name or f"AMD Radeon ({base_arch})",
            "arch": base_arch,
            "total_gib": 8.0,
            "free_gib": 7.2,
            "used_gib": 0.8,
            "temp_c": 0,
            "needs_hsa_override": needs_ov,
            "hsa_override_recommended": "10.3.0" if needs_ov else "",
        }
    return None


def _detect_cupy_device() -> dict | None:
    try:
        import cupy as cp
        dev = cp.cuda.Device(0)
        free_b, total_b = dev.mem_info
        props = cp.cuda.runtime.getDeviceProperties(0)
        raw_name = props.get("name", b"GPU")
        name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, (bytes, bytearray)) else str(raw_name)
        hip = bool(getattr(cp.cuda.runtime, "is_hip", False))
        if hip:
            raw_arch = props.get("gcnArchName", b"")
            arch = (
                raw_arch.decode("utf-8", errors="ignore") if isinstance(raw_arch, (bytes, bytearray)) else str(raw_arch)
            ).split(":")[0]
        else:
            arch = f"sm_{props.get('major', 0)}{props.get('minor', 0)}"
        tot_gib = round(total_b / (1024.0**3), 2)
        free_gib = round(free_b / (1024.0**3), 2)
        used_gib = round(max(tot_gib - free_gib, 0.0), 2)
        needs_ov = hip and (arch in _RDNA2_OVERRIDE_ARCHS)
        return {
            "detected": True,
            "vendor": "amd" if hip else "nvidia",
            "backend": "ROCm/HIP" if hip else "CUDA",
            "name": name.strip() or ("AMD Radeon GPU" if hip else "NVIDIA GPU"),
            "arch": arch,
            "total_gib": tot_gib,
            "free_gib": free_gib,
            "used_gib": used_gib,
            "temp_c": 0,
            "needs_hsa_override": needs_ov,
            "hsa_override_recommended": "10.3.0" if needs_ov else "",
        }
    except Exception:
        return None


def detect_gpu_info() -> dict:
    """Detects NVIDIA or AMD GPU name, VRAM, temperature, backend, and architecture."""
    info = _detect_nvidia_smi()
    if info is not None:
        return info
    info = _detect_rocm_smi()
    if info is not None:
        # Enrich VRAM stats from CuPy if rocm-smi didn't return exact memory
        cp_info = _detect_cupy_device()
        if cp_info is not None and cp_info.get("vendor") == "amd":
            info["total_gib"] = cp_info["total_gib"]
            info["free_gib"] = cp_info["free_gib"]
            info["used_gib"] = cp_info["used_gib"]
            if not info.get("arch") and cp_info.get("arch"):
                info["arch"] = cp_info["arch"]
        return info
    info = _detect_cupy_device()
    if info is not None:
        return info
    return {
        "detected": False,
        "vendor": "unknown",
        "backend": "Unknown",
        "name": "GPU undetected",
        "arch": "",
        "total_gib": 12.0,
        "free_gib": 10.0,
        "used_gib": 2.0,
        "temp_c": 0,
        "needs_hsa_override": False,
        "hsa_override_recommended": "",
    }


def build_rtc_options(
    include_dirs: Iterable[str | Path] = (),
    defines: Iterable[str] = (),
    cuda_include_dir: str = "",
) -> tuple[str, ...]:
    """
    Constructs strict IEEE-754 (NO fast-math) runtime compiler flags for both NVRTC and hipRTC/hipcc.
    Automatically drops CUDA-only include directories when running on ROCm/HIP.
    """
    hip = is_hip()
    opts: list[str] = ["-std=c++17"]
    seen_inc: set[str] = set()

    for inc in include_dirs:
        if not inc:
            continue
        inc_str = os.path.abspath(str(inc))
        if inc_str not in seen_inc and os.path.isdir(inc_str):
            opts.append(f"-I{inc_str}")
            seen_inc.add(inc_str)

    if not hip and cuda_include_dir:
        cinc = os.path.abspath(str(cuda_include_dir))
        if cinc not in seen_inc and os.path.isdir(cinc):
            opts.append(f"-I{cinc}")
            seen_inc.add(cinc)

    for d in defines:
        if not d:
            continue
        # Filter out CUDA-only -I<cuda_inc> flags passed inside legacy NVRTC_DEFINES tuples on HIP
        if hip and d.startswith("-I") and ("cuda" in d.lower()):
            continue
        opts.append(str(d))

    return tuple(opts)


def compile_raw_module(
    code: str,
    include_dirs: Iterable[str | Path] = (),
    defines: Iterable[str] = (),
    cuda_include_dir: str = "",
    name_expressions: Sequence[str] | None = None,
):
    """
    Compiles a CUDA/HIP kernel source string into a `cupy.RawModule` under strict IEEE-754.
    On ROCm/HIP: honors `CZNM_HIP_BACKEND` (`hiprtc` or `hipcc`), defaulting to `hiprtc`
    with automatic fallback to `hipcc` if `hiprtc` fails on include/toolchain quirks.
    """
    import cupy as cp

    opts = build_rtc_options(
        include_dirs=include_dirs,
        defines=defines,
        cuda_include_dir=cuda_include_dir,
    )
    kwargs = {"code": code, "options": opts}
    if name_expressions is not None:
        kwargs["name_expressions"] = tuple(name_expressions)

    if not is_hip():
        return cp.RawModule(**kwargs)

    # ROCm/HIP path
    configure_rocm_env()
    pref = os.environ.get("CZNM_HIP_BACKEND", "auto").strip().lower()
    if pref == "hipcc":
        return cp.RawModule(**kwargs, backend="hipcc")
    if pref in ("hiprtc", "nvrtc"):
        return cp.RawModule(**kwargs, backend="nvrtc")

    # Auto mode: try hiprtc (CuPy's default 'nvrtc' backend on ROCm), fall back to hipcc
    try:
        mod = cp.RawModule(**kwargs, backend="nvrtc")
        # Force compilation eagerly only if needed? CuPy compiles lazily on get_function/compile(),
        # so calling mod.compile() catches hipRTC include issues right here cleanly.
        mod.compile()
        return mod
    except Exception as exc:
        if shutil.which("hipcc"):
            print(f"  [ROCm] hipRTC compile failed ({exc.__class__.__name__}), retrying with hipcc...", flush=True)
            mod = cp.RawModule(**kwargs, backend="hipcc")
            mod.compile()
            return mod
        raise


def compile_raw_module_file(
    filepath: str | Path,
    include_dirs: Iterable[str | Path] = (),
    defines: Iterable[str] = (),
    cuda_include_dir: str = "",
    name_expressions: Sequence[str] | None = None,
):
    """Reads a `.cu` source file and compiles it via `compile_raw_module`."""
    p = Path(filepath)
    code = p.read_text(encoding="utf-8")
    return compile_raw_module(
        code=code,
        include_dirs=include_dirs,
        defines=defines,
        cuda_include_dir=cuda_include_dir,
        name_expressions=name_expressions,
    )


def graphs_enabled(*disable_env_vars: str) -> bool:
    """
    Returns whether GPU graph capture should be used.
    - CUDA: enabled by default unless any `disable_env_vars` (default `CZNM_NO_CUDA_GRAPH`) is '1'.
    - ROCm/HIP: disabled by default for consumer RDNA2 stability; opt-in via `CZNM_ALLOW_HIP_GRAPH=1`.
    """
    keys = disable_env_vars or ("CZNM_NO_CUDA_GRAPH",)
    for k in keys:
        if os.environ.get(k, "0").strip() == "1":
            return False
    if is_hip():
        return os.environ.get("CZNM_ALLOW_HIP_GRAPH", "0").strip() == "1"
    return True


def clear_fft_cache_safe() -> None:
    """Clears CuPy FFT plan cache without failing on ROCm builds lacking hipFFT."""
    try:
        import cupy as cp
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass


def gpu_l2_norm(arr) -> float:
    """BLAS-free FP64-accumulated Euclidean norm (avoids cuBLAS/rocBLAS dependency on gfx1032)."""
    import cupy as cp
    a64 = arr.astype(cp.float64)
    return float(cp.sqrt(cp.sum(a64 * a64)))
