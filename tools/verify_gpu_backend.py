#!/usr/bin/env python3
"""
tools/verify_gpu_backend.py - Cross-Platform GPU Backend Self-Test (NVIDIA CUDA & AMD ROCm/HIP)

Verifies:
  1. Hardware detection (NVIDIA / AMD ROCm, ISA, VRAM, HSA_OVERRIDE_GFX_VERSION status).
  2. Numerical parity of portable GPU primitives:
       - BF16 storage round-trip (`cznm_f32_to_bf16` / `cznm_bf16_to_f32` via `common.cuh`)
       - 32-lane sub-warp shuffles (`cznm_shfl_up`, `cznm_shfl_down`, `cznm_shfl_xor`) on (32, 4, 1) blocks
       - BLAS-free `gpu_l2_norm()`
  3. Clean strict IEEE-754 compilation of CZ-NM Global, Regional (and optional Aurora) `.cu` kernels
     under both pure FP32 (`BF16_LEVEL=0`) and mixed storage (`BF16_LEVEL=1`).

Usage:
  python tools/verify_gpu_backend.py           # Full compile sweep of all .cu modules + numeric tests
  python tools/verify_gpu_backend.py --quick   # Fast 5-second smoke test (used by setup_linux.sh)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print(f"ERROR: 'numpy' is not installed in this Python interpreter ({sys.executable}).")
    print(f"Install dependencies with:\n  \"{sys.executable}\" -m pip install -r requirements.txt")
    raise SystemExit(1)

REPO_ROOT = Path(__file__).resolve().parents[1]
GLOBAL_SRC = REPO_ROOT / "Global" / "src"
REGIONAL_SRC = REPO_ROOT / "Regional" / "src"
AURORA_SRC = REPO_ROOT / "CZ-NM-Aurora" / "src"

sys.path.insert(0, str(REPO_ROOT / "Regional"))
from src.gpu_backend import (  # noqa: E402
    backend_name,
    compile_raw_module,
    compile_raw_module_file,
    configure_rocm_env,
    detect_gpu_info,
    gpu_l2_norm,
    is_hip,
)
from src.platform_paths import configure_cuda_env  # noqa: E402


_TEST_BF16_SRC = r"""
#include "common.cuh"
extern "C" __global__ void test_bf16_roundtrip(
    const float* __restrict__ in_f32,
    aux_t* __restrict__ mid_bf16,
    float* __restrict__ out_f32,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    st_aux(mid_bf16, i, in_f32[i]);
    out_f32[i] = ld_aux(mid_bf16, i);
}
"""

_TEST_SHFL_SRC = r"""
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float cznm_shfl_up(float v, int delta) { return __shfl_up(v, delta, 32); }
__device__ __forceinline__ float cznm_shfl_down(float v, int delta) { return __shfl_down(v, delta, 32); }
__device__ __forceinline__ float cznm_shfl_xor(float v, int mask) { return __shfl_xor(v, mask, 32); }
#else
__device__ __forceinline__ float cznm_shfl_up(float v, int delta) { return __shfl_up_sync(0xffffffffu, v, delta); }
__device__ __forceinline__ float cznm_shfl_down(float v, int delta) { return __shfl_down_sync(0xffffffffu, v, delta); }
__device__ __forceinline__ float cznm_shfl_xor(float v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }
#endif

extern "C" __global__ void test_subwarp32_ops(
    const float* __restrict__ inp,
    float* __restrict__ out_prefix,
    float* __restrict__ out_suffix,
    float* __restrict__ out_xor_sum
) {
    int lane = threadIdx.x;
    int row  = blockIdx.x * blockDim.y + threadIdx.y;
    int idx  = row * 32 + lane;
    float v  = inp[idx];

    // Inclusive prefix sum across 32 lanes (isolated per row even on Wave64 GPUs)
    float pre = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = cznm_shfl_up(pre, off);
        if (lane >= off) pre += up;
    }
    out_prefix[idx] = pre;

    // Inclusive suffix sum across 32 lanes
    float suf = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float dn = cznm_shfl_down(suf, off);
        if (lane + off < 32) suf += dn;
    }
    out_suffix[idx] = suf;

    // Full 32-lane XOR reduction sum
    float tot = v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot += cznm_shfl_xor(tot, off);
    }
    out_xor_sum[idx] = tot;
}
"""


def run_numeric_tests(cuda_inc: str) -> None:
    try:
        import cupy as cp
    except ImportError:
        print(f"\nERROR: 'cupy' is not installed in this Python interpreter ({sys.executable}).")
        print(f"Install CUDA 12.x: \"{sys.executable}\" -m pip install cupy-cuda12x")
        print(f"Install CUDA 13.x: \"{sys.executable}\" -m pip install cupy-cuda13x")
        raise SystemExit(1)

    print("\n[1/2] Running GPU numerical primitive self-tests...")

    # 1a. BF16 storage round-trip (via Global/src/common.cuh with CZNM_BF16_LEVEL=1)
    mod_bf16 = compile_raw_module(
        _TEST_BF16_SRC,
        include_dirs=(GLOBAL_SRC,),
        defines=("-DN_CUBE_CONFIG=160", "-DNZ_CONFIG=90", "-DCZNM_BF16_LEVEL=1"),
        cuda_include_dir=cuda_inc,
    )
    k_bf16 = mod_bf16.get_function("test_bf16_roundtrip")
    vals = np.array([0.0, -0.0, 1.0, -3.1415927, 273.15, 101325.0, 1.25e-5, -1.25e-5, np.nan], dtype=np.float32)
    d_in = cp.asarray(vals)
    d_mid = cp.zeros(len(vals), dtype=cp.uint16)
    d_out = cp.zeros(len(vals), dtype=cp.float32)
    k_bf16((1,), (32,), (d_in, d_mid, d_out, np.int32(len(vals))))
    cp.cuda.Stream.null.synchronize()
    h_out = cp.asnumpy(d_out)
    assert np.isnan(h_out[-1]), f"BF16 NaN preservation failed: {h_out[-1]}"
    rel_err = np.max(np.abs(h_out[:-1] - vals[:-1]) / np.maximum(np.abs(vals[:-1]), 1.0e-12))
    assert rel_err < 4.0e-3, f"BF16 round-trip relative error too high: {rel_err}"
    print(f"  [PASS] BF16 storage round-trip (max rel err = {rel_err:.2e}, NaN preserved)")

    # 1b. 32-lane sub-warp shuffle parity on (32, 4, 1) block (matches phys_radiation.cu)
    mod_shfl = compile_raw_module(_TEST_SHFL_SRC)
    k_shfl = mod_shfl.get_function("test_subwarp32_ops")
    n_rows = 16
    rng = np.random.default_rng(42)
    h_in = rng.uniform(0.5, 2.0, size=(n_rows, 32)).astype(np.float32)
    d_in = cp.asarray(h_in.ravel())
    d_pre = cp.zeros_like(d_in)
    d_suf = cp.zeros_like(d_in)
    d_xor = cp.zeros_like(d_in)
    k_shfl((n_rows // 4, 1, 1), (32, 4, 1), (d_in, d_pre, d_suf, d_xor))
    cp.cuda.Stream.null.synchronize()

    ref_pre = np.cumsum(h_in, axis=1)
    ref_suf = np.cumsum(h_in[:, ::-1], axis=1)[:, ::-1]
    ref_xor = np.broadcast_to(np.sum(h_in, axis=1, keepdims=True), h_in.shape)
    err_pre = float(np.max(np.abs(cp.asnumpy(d_pre).reshape(n_rows, 32) - ref_pre)))
    err_suf = float(np.max(np.abs(cp.asnumpy(d_suf).reshape(n_rows, 32) - ref_suf)))
    err_xor = float(np.max(np.abs(cp.asnumpy(d_xor).reshape(n_rows, 32) - ref_xor)))
    assert max(err_pre, err_suf, err_xor) < 1.0e-4, f"Sub-warp shuffle mismatch: {err_pre}, {err_suf}, {err_xor}"
    print(f"  [PASS] 32-lane sub-warp shuffles on (32,4,1) block (max err = {max(err_pre, err_suf, err_xor):.2e})")

    # 1c. BLAS-free L2 norm
    vec = rng.standard_normal(65536).astype(np.float32)
    ref_norm = float(np.linalg.norm(vec.astype(np.float64)))
    got_norm = gpu_l2_norm(cp.asarray(vec))
    assert abs(got_norm - ref_norm) / ref_norm < 1.0e-12, f"gpu_l2_norm mismatch: {got_norm} vs {ref_norm}"
    print(f"  [PASS] BLAS-free gpu_l2_norm (rel err = {abs(got_norm - ref_norm) / ref_norm:.2e})")


def run_compile_sweep(cuda_inc: str, quick: bool) -> int:
    msg = "quick smoke sweep" if quick else "full suite - first run may take 30-120 s"
    print(f"\n[2/2] Compiling CZ-NM GPU kernels ({msg})...")

    global_defs_fp32 = ("-DN_CUBE_CONFIG=160", "-DNZ_CONFIG=90", "-DCZNM_BF16_LEVEL=0", "-DDT_DYN_CONFIG=120.0f")
    global_defs_bf16 = ("-DN_CUBE_CONFIG=160", "-DNZ_CONFIG=90", "-DCZNM_BF16_LEVEL=1", "-DDT_DYN_CONFIG=120.0f")
    global_ocn_defs  = ("-DN_CUBE_CONFIG=160", "-DNZ_OCN_CONFIG=20")
    reg_defs_fp32 = (
        "-DNX=500", "-DNY=450", "-DNZ=70", "-DHALO=3", "-DTOP_SPONGE_LEVELS=14",
        "-DCZNM_BF16_LEVEL=0", "-DCZNM_DX_M=3000.0f", "-DCZNM_IS_LES=0", "-DCZNM_IS_TRUE_LES=0",
        "-DCZNM_ISFTCFLX=1",
    )
    reg_defs_bf16 = (
        "-DNX=500", "-DNY=450", "-DNZ=70", "-DHALO=3", "-DTOP_SPONGE_LEVELS=14",
        "-DCZNM_BF16_LEVEL=1", "-DCZNM_DX_M=3000.0f", "-DCZNM_IS_LES=0", "-DCZNM_IS_TRUE_LES=0",
        "-DCZNM_ISFTCFLX=1",
    )

    jobs: list[tuple[str, Path, tuple[Path, ...], tuple[str, ...]]] = []

    if quick:
        jobs = [
            ("Global/dycore_hydro.cu (FP32)", GLOBAL_SRC / "dycore_hydro.cu", (GLOBAL_SRC,), global_defs_fp32),
            ("Global/phys_radiation.cu (BF16-L1)", GLOBAL_SRC / "phys" / "phys_radiation.cu", (GLOBAL_SRC,), global_defs_bf16),
            ("Regional/dycore_rk3_hevi.cu (FP32)", REGIONAL_SRC / "dycore_rk3_hevi.cu", (REGIONAL_SRC,), reg_defs_fp32),
            ("Regional/horiz_diffusion.cu (BF16-L1)", REGIONAL_SRC / "phys" / "horiz_diffusion.cu", (REGIONAL_SRC, REGIONAL_SRC / "phys"), reg_defs_bf16),
        ]
    else:
        for rel in (
            "grid_halo.cu", "surface_module.cu", "init_cases.cu", "dycore_hydro.cu", "post_interp.cu",
            "phys/phys_radiation.cu", "phys/phys_lsm.cu", "phys/phys_pbl.cu",
            "phys/phys_cumulus.cu", "phys/phys_micro.cu", "phys/phys_aerosol.cu",
        ):
            p = GLOBAL_SRC / rel
            if p.is_file():
                jobs.append((f"Global/{rel} (FP32)", p, (GLOBAL_SRC,), global_defs_fp32))
        jobs.append(("Global/phys/phys_radiation.cu (BF16-L1)", GLOBAL_SRC / "phys" / "phys_radiation.cu", (GLOBAL_SRC,), global_defs_bf16))
        for rel in ("ocean_3d.cu", "seaice_evp.cu"):
            p = GLOBAL_SRC / rel
            if p.is_file():
                jobs.append((f"Global/{rel}", p, (GLOBAL_SRC,), global_ocn_defs))

        for rel in (
            "grid_lambert.cu", "grid_static.cu", "grid_lbc.cu", "dycore_rk3_hevi.cu",
            "phys/lsm_surface.cu", "phys/ocean_oml.cu", "phys/pbl_tke.cu",
            "phys/microphysics_2m.cu", "phys/rrtmg_radiation.cu",
            "phys/horiz_diffusion.cu", "phys/shallow_cumulus.cu", "phys/deep_cumulus.cu",
            "da/var3d_kernels.cu", "da/radar_lhn.cu",
        ):
            p = REGIONAL_SRC / rel
            if p.is_file():
                inc = (REGIONAL_SRC, p.parent) if p.parent != REGIONAL_SRC else (REGIONAL_SRC,)
                jobs.append((f"Regional/{rel} (FP32)", p, inc, reg_defs_fp32))
        jobs.append(("Regional/phys/horiz_diffusion.cu (BF16-L1)", REGIONAL_SRC / "phys" / "horiz_diffusion.cu", (REGIONAL_SRC, REGIONAL_SRC / "phys"), reg_defs_bf16))

        if AURORA_SRC.is_dir():
            aurora_defs = ("-DNR=128", "-DNT=64", "-DNP=128", "-DNG=2")
            for rel, defs in (("mhd_hlld.cu", aurora_defs), ("cme_inject.cu", aurora_defs), ("pfss_trace.cu", ())):
                p = AURORA_SRC / rel
                if p.is_file():
                    jobs.append((f"Aurora/{rel}", p, (AURORA_SRC,), defs))

    failures = 0
    t_all = time.perf_counter()
    for label, path, incs, defs in jobs:
        if not path.is_file():
            continue
        t0 = time.perf_counter()
        try:
            mod = compile_raw_module_file(path, include_dirs=incs, defines=defs, cuda_include_dir=cuda_inc)
            mod.compile()
            print(f"  [OK]   {label:44s} ({time.perf_counter() - t0:5.2f} s)")
        except Exception as exc:
            failures += 1
            print(f"  [FAIL] {label:44s} -> {exc}")

    print(f"\nCompiled {len(jobs) - failures}/{len(jobs)} modules in {time.perf_counter() - t_all:.2f} s.")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="CZ-NM GPU Backend Self-Test (CUDA & ROCm/HIP)")
    ap.add_argument("--quick", action="store_true", help="Run fast representative smoke sweep instead of all modules")
    args = ap.parse_args()

    print("=" * 76)
    print("  CZ-NM GPU BACKEND VERIFICATION")
    print("=" * 76)

    # Configure CUDA/ROCm paths BEFORE importing CuPy (avoids CUDA_PATH warning on Windows)
    cuda_p, cuda_inc = configure_cuda_env()
    rocm_p, _ = configure_rocm_env()
    gpu = detect_gpu_info()
    if is_hip():
        cuda_inc = ""
        print(f"  Backend : {backend_name()} (ROCM_PATH={rocm_p or 'auto'})")
    else:
        print(f"  Backend : {backend_name()} (CUDA_PATH={cuda_p or 'auto'})")

    arch_s = f" [{gpu['arch']}]" if gpu.get("arch") else ""
    print(f"  GPU     : {gpu['name']}{arch_s} | {gpu['free_gib']}/{gpu['total_gib']} GiB free")
    if gpu.get("needs_hsa_override"):
        cur = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "")
        print(f"  RDNA2   : HSA_OVERRIDE_GFX_VERSION={cur or 'NOT SET (recommended: 10.3.0)'}")

    run_numeric_tests(cuda_inc)
    failures = run_compile_sweep(cuda_inc, quick=args.quick)

    print("\n" + "=" * 76)
    if failures == 0:
        vram = gpu["total_gib"]
        if vram <= 9.0:
            rec = "8 GB class (e.g. RX 6600): Regional 500x450x70 FP32 (~3.8 GiB) | Global C160 (~3.6 GiB) or C240 BF16-L1 + ocean offload (~6.0 GiB)"
        elif vram <= 13.0:
            rec = "12 GB class: Regional 650x550x70 FP32 (~5.6 GiB) | Global C320 BF16-L1 + ocean offload (~9.8 GiB)"
        else:
            rec = f"{vram:.0f} GB class: Regional >=1000x1000x70 FP32 | Global C384+"
        print("  ALL GPU BACKEND CHECKS PASSED!")
        print(f"  Recommended grids -> {rec}")
    else:
        print(f"  VERIFICATION FAILED ({failures} module(s) failed to compile)")
    print("=" * 76)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
