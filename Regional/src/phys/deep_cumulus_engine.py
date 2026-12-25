"""
CZ-NM Regional - Scale-Aware Deep Cumulus Parameterization Engine
Tiedtke/Kain-Fritsch bulk mass-flux deep convection with Grell-Freitas horizontal
scale awareness (active for dx >= 6 km such as eu12km; disabled at 2 km ce2km).
"""

import os
from pathlib import Path
import numpy as np

from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, NVRTC_DEFINES
)


class DeepCumulusEngine:
    """Scale-aware GPU deep cumulus engine (coupled with ShallowCumulus, 2M MP & RRTMG)."""

    def __init__(self, dx=DX, dy=DY):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.dx = float(dx)
        self.dy = float(dy)
        # Convection-permitting gate: disabled at dx <= 4 km; for dx > 4 km, deep_cumulus.cu computes
        # exact per-column dynamic Grell-Freitas (2014) (1 - sigma)^2 scaling from updraft plume radius!
        d_eff = 0.5 * (self.dx + self.dy)
        self.scale_factor = 1.0 if d_eff > 4000.0 else 0.0

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1],
        )

        self._compile_cuda()
        self.d_cu_active = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)

    def _compile_cuda(self):
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "deep_cumulus.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()
        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_deep = self.mod.get_function("kernel_deep_cumulus")

    @staticmethod
    def _opt_ptr(arr):
        return arr if arr is not None else np.uintp(0)

    def step(
        self,
        dt,
        d_theta,
        d_qv,
        d_p_base,
        d_p_prime,
        d_z3d_w,
        d_u=None,
        d_v=None,
        d_qc=None,
        d_qi=None,
        d_nc=None,
        d_ni=None,
        d_hfx=None,
        d_bdy_weights=None,
        d_cldfra_cu=None,
        d_rainc=None,
        d_rainc_rate=None,
    ):
        if self.scale_factor <= 1.0e-4:
            return
        self.d_cu_active.fill(0.0)
        if d_rainc_rate is not None:
            d_rainc_rate.fill(0.0)
        has_bdy = 1 if d_bdy_weights is not None else 0
        bdy_ptr = d_bdy_weights if has_bdy else self._dummy_bdy
        self.k_deep(
            self.blocks_2d,
            self.threads_2d,
            (
                d_theta,
                d_qv,
                self._opt_ptr(d_u),
                self._opt_ptr(d_v),
                d_p_base,
                d_p_prime,
                d_z3d_w,
                self._opt_ptr(d_qc),
                self._opt_ptr(d_qi),
                self._opt_ptr(d_nc),
                self._opt_ptr(d_ni),
                self._opt_ptr(d_hfx),
                bdy_ptr,
                np.int32(has_bdy),
                self._opt_ptr(d_cldfra_cu),
                self._opt_ptr(d_rainc),
                self._opt_ptr(d_rainc_rate),
                self.d_cu_active,
                np.float32(dt),
                np.float32(self.scale_factor),
            ),
        )
