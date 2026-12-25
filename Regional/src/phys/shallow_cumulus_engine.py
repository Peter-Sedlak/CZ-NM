"""
CZ-NM Regional - Module: Mass-Flux Shallow Cumulus Parameterization Engine
Bretherton-Park / Tiedtke-style GPU shallow convection coupled to PBL & RRTMG:
- Triggers on buoyant mixed-layer / PBL thermals (w*, surface fluxes, TKE)
- Entraining Moist-Static-Energy parcel integration from LCL to capped shallow top (< 3.6 km depth)
- Exact conservative finite-volume telescoping flux divergence for (theta, qv)
- Detrains shallow cloud condensate (qc, qi), light cumulus drizzle (RAINC), and
  provides sub-grid shallow cumulus fraction (d_cldfra_cu) for RRTMG solar/LW shading
"""

import os
from pathlib import Path
import numpy as np

from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D, DX, DY, NVRTC_DEFINES
)
from src.bf16_utils import alloc_aux_zeros


class ShallowCumulusEngine:
    """Mass-flux shallow cumulus GPU parameterization for 2.0 km grey-zone LAM."""

    def __init__(self, dx=DX, dy=DY):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.dx = float(dx)
        self.dy = float(dy)
        d_eff = 0.5 * (self.dx + self.dy)
        self.scale_factor = float(np.clip((d_eff - 3000.0) / 5000.0, 0.0, 1.0))

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1],
        )

        self._compile_cuda()
        self._allocate_gpu_buffers()

    def _compile_cuda(self):
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "shallow_cumulus.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_cumulus = self.mod.get_function("kernel_shallow_cumulus")

    def _allocate_gpu_buffers(self):
        self.d_cldfra_cu = alloc_aux_zeros(TOTAL_3D)
        self.d_rainc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_rainc_rate = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cu_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cu_top = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cu_massflux = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cu_active = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)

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
        d_qc=None,
        d_qi=None,
        d_nc=None,
        d_ni=None,
        d_qr=None,
        d_nr=None,
        d_tke=None,
        d_pblh=None,
        d_hfx=None,
        d_qfx=None,
        d_fr_land=None,
        d_bdy_weights=None,
        d_deep_active=None,
    ):
        """
        Executes shallow cumulus trigger, parcel ascent, conservative mass-flux transport,
        condensate detrainment, and radiative cloud-fraction diagnosis across all columns.
        """
        if self.scale_factor <= 1.0e-4:
            # Convection-permitting (dx <= 3 km): skip shallow cumulus cleanly (preserve deep_active outputs if any)
            self.d_cu_active.fill(0.0)
            self.d_cu_massflux.fill(0.0)
            self.d_cu_base.fill(0.0)
            self.d_cu_top.fill(0.0)
            if d_deep_active is None:
                self.d_cldfra_cu.fill(0)
                self.d_rainc_rate.fill(0.0)
            return

        has_bdy = np.int32(1 if d_bdy_weights is not None else 0)
        bdy_ptr = d_bdy_weights if d_bdy_weights is not None else self._dummy_bdy

        self.k_cumulus(
            self.blocks_2d,
            self.threads_2d,
            (
                d_theta,
                d_qv,
                self._opt_ptr(d_qc),
                self._opt_ptr(d_qi),
                self._opt_ptr(d_nc),
                self._opt_ptr(d_ni),
                self._opt_ptr(d_qr),
                self._opt_ptr(d_nr),
                d_p_base,
                d_p_prime,
                d_z3d_w,
                self._opt_ptr(d_tke),
                self._opt_ptr(d_pblh),
                self._opt_ptr(d_hfx),
                self._opt_ptr(d_qfx),
                self._opt_ptr(d_fr_land),
                bdy_ptr,
                has_bdy,
                self._opt_ptr(d_deep_active),
                self.d_cldfra_cu,
                self.d_rainc,
                self.d_rainc_rate,
                self.d_cu_base,
                self.d_cu_top,
                self.d_cu_massflux,
                self.d_cu_active,
                np.float32(dt),
            ),
        )

    def get_diagnostics(self):
        s = slice(HALO, HALO + self.ny)
        w = slice(HALO, HALO + self.nx)
        act = self.d_cu_active.reshape(self.ny_stride, self.nx_stride)[s, w]
        mb = self.d_cu_massflux.reshape(self.ny_stride, self.nx_stride)[s, w]
        base = self.d_cu_base.reshape(self.ny_stride, self.nx_stride)[s, w]
        top = self.d_cu_top.reshape(self.ny_stride, self.nx_stride)[s, w]
        rain = self.d_rainc.reshape(self.ny_stride, self.nx_stride)[s, w]
        rate = self.d_rainc_rate.reshape(self.ny_stride, self.nx_stride)[s, w]

        active_frac = float(cp.mean(act))
        mask = act > 0.5
        any_active = bool(cp.any(mask))
        return {
            "active_frac": active_frac,
            "massflux_mean_active": float(cp.mean(mb[mask])) if any_active else 0.0,
            "cu_base_mean_m": float(cp.mean(base[mask])) if any_active else 0.0,
            "cu_top_mean_m": float(cp.mean(top[mask])) if any_active else 0.0,
            "rainc_max_mm": float(cp.max(rain)),
            "rainc_rate_max_mmh": float(cp.max(rate)),
        }
