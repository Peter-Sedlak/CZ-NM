"""
CZ-NM Global - BF16 Storage Utilities (FP32 Compute, BF16 Global Memory)

CuPy stores BF16 device buffers as `cp.uint16` (raw IEEE-754 BF16 bit pattern,
identical to `__nv_bfloat16` in CUDA NVRTC kernels). All arithmetic inside CUDA
kernels remains strict IEEE-754 FP32; only global memory loads/stores narrow.
"""
from __future__ import annotations

import numpy as np
import cupy as cp


def is_bf16_array(arr) -> bool:
    return isinstance(arr, cp.ndarray) and arr.dtype == cp.uint16


def alloc_storage_zeros(n: int, use_bf16: bool) -> cp.ndarray:
    return cp.zeros(n, dtype=(cp.uint16 if use_bf16 else cp.float32))


def to_f32(arr: cp.ndarray) -> cp.ndarray:
    """Bit-exact IEEE-754 BF16 -> FP32 conversion on GPU (no-op if already FP32)."""
    if is_bf16_array(arr):
        return (arr.astype(cp.uint32) << cp.uint32(16)).view(cp.float32)
    return arr


def f32_to_bf16_u16(src: cp.ndarray) -> cp.ndarray:
    """Round-to-nearest-even IEEE-754 FP32 -> BF16 (as uint16) on GPU."""
    f32 = cp.asarray(src, dtype=cp.float32)
    u32 = f32.view(cp.uint32)
    lsb = (u32 >> cp.uint32(16)) & cp.uint32(1)
    rounded = u32 + cp.uint32(0x7FFF) + lsb
    is_nan = (u32 & cp.uint32(0x7FFFFFFF)) > cp.uint32(0x7F800000)
    out = cp.where(is_nan, (u32 >> cp.uint32(16)) | cp.uint32(0x0040), rounded >> cp.uint32(16))
    return out.astype(cp.uint16)


def copy_from_f32(dst: cp.ndarray, src_f32) -> None:
    """Writes FP32 host/GPU array into dst (either FP32 or BF16 uint16)."""
    arr_f32 = cp.asarray(src_f32, dtype=cp.float32)
    if is_bf16_array(dst):
        dst[...] = f32_to_bf16_u16(arr_f32)
    else:
        cp.copyto(dst, arr_f32)
