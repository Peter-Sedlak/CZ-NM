"""
CZ-NM Regional - BF16 Storage Utilities (FP32 Compute, BF16 Global Memory)

CuPy stores BF16 device buffers as `cp.uint16` (raw IEEE-754 BF16 bit pattern,
identical to `__nv_bfloat16` in CUDA NVRTC kernels). All arithmetic inside CUDA
kernels remains strict IEEE-754 FP32; only global memory loads/stores narrow.
"""
from __future__ import annotations

import numpy as np
import cupy as cp

from src.domain_config import BF16_LEVEL


def is_bf16_array(arr) -> bool:
    return isinstance(arr, cp.ndarray) and arr.dtype == cp.uint16


def _f32_scalar_to_bf16_u16(val: float) -> np.uint16:
    u32 = int(np.float32(val).view(np.uint32))
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return np.uint16((u32 >> 16) | 0x0040)
    lsb = (u32 >> 16) & 1
    return np.uint16((u32 + 0x7FFF + lsb) >> 16)


def alloc_aux_zeros(n: int) -> cp.ndarray:
    if BF16_LEVEL >= 1:
        return cp.zeros(n, dtype=cp.uint16)
    return cp.zeros(n, dtype=cp.float32)


def alloc_aux_full(n: int, val: float) -> cp.ndarray:
    if BF16_LEVEL >= 1:
        return cp.full(n, _f32_scalar_to_bf16_u16(val), dtype=cp.uint16)
    return cp.full(n, val, dtype=cp.float32)


def alloc_hydro_zeros(n: int) -> cp.ndarray:
    """Prognostic hydrometeors are strictly FP32 (never BF16)."""
    return cp.zeros(n, dtype=cp.float32)


def fill_storage(arr: cp.ndarray, val: float) -> None:
    if is_bf16_array(arr):
        arr.fill(_f32_scalar_to_bf16_u16(val))
    else:
        arr.fill(val)


def to_f32(arr: cp.ndarray) -> cp.ndarray:
    """Bit-exact IEEE-754 BF16 -> FP32 conversion on GPU (no-op if already FP32)."""
    if is_bf16_array(arr):
        return (arr.astype(cp.uint32) << cp.uint32(16)).view(cp.float32)
    return arr


def f32_to_bf16_u16(src: cp.ndarray) -> cp.ndarray:
    """Round-to-nearest-even IEEE-754 FP32 -> BF16 (as uint16) on GPU."""
    f32 = cp.asarray(src, dtype=cp.float32)
    u32 = f32.view(cp.uint32)
    # Round-to-nearest-even: add 0x7FFF + ((u32 >> 16) & 1), preserving NaN
    lsb = (u32 >> cp.uint32(16)) & cp.uint32(1)
    rounded = u32 + cp.uint32(0x7FFF) + lsb
    # Keep NaN quiet if exponent all 1s and mantissa nonzero
    is_nan = (u32 & cp.uint32(0x7FFFFFFF)) > cp.uint32(0x7F800000)
    out = cp.where(is_nan, (u32 >> cp.uint32(16)) | cp.uint32(0x0040), rounded >> cp.uint32(16))
    return out.astype(cp.uint16)


def copy_from_f32(dst: cp.ndarray, src_f32: cp.ndarray) -> None:
    """Writes FP32 GPU array into dst (either FP32 or BF16 uint16)."""
    if is_bf16_array(dst):
        dst[...] = f32_to_bf16_u16(src_f32)
    else:
        cp.copyto(dst, cp.asarray(src_f32, dtype=cp.float32))
