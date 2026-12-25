"""
CZ-NM Regional - Module: 2D Smagorinsky Horizontal Turbulent Diffusion Engine
Computes dynamic horizontal deformation eddy viscosity K_mh and diffusivity K_hh
(with Brunt-Vaisala static stability modulation & Davies sponge tapering), and mixes:
- Momentum (u, v, w) along model surfaces
- Potential temperature (theta) along truly horizontal constant-z planes
- Moisture (qv), TKE, and 6-class Phase-2 hydrometeors (qc, qr, qi, qs, qg, qh)
"""

import os
from pathlib import Path
import numpy as np

from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D, DX, DY, NVRTC_DEFINES, BF16_LEVEL, IS_LES, IS_TRUE_LES
)
from src.bf16_utils import alloc_aux_zeros, is_bf16_array, to_f32


class HorizontalDiffusionEngine:
    """2D Smagorinsky GPU horizontal diffusion scheme (diff_opt=2, km_opt=4)."""

    def __init__(self, cs_smag=None, k_bg=None, workspace=None):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.dx = float(DX)
        self.dy = float(DY)
        if cs_smag is None:
            cs_smag = 0.20
        if k_bg is None:
            # Resolution-invariant gentle background filter (keeps Smagorinsky as primary mixer
            # so convective cells aren't artificially broadened on any grid from 100m LES to 12km):
            # - LES (<1 km): 6.0*(dx/2000)^2 -> 0.015@100m, 0.06@200m, 0.24@400m, 0.54@600m
            # - Mesoscale:   1.5*(dx/1000)   -> 3.0@2km, 4.5@3km, 13.5@9km, 18.0@12km
            if IS_LES:
                k_bg = 6.0 * (self.dx / 2000.0) ** 2
            else:
                k_bg = max(1.0, min(20.0, 1.5 * (self.dx / 1000.0)))
        self.cs_smag = float(cs_smag)
        self.k_bg = float(k_bg)
        self._workspace = workspace if isinstance(workspace, dict) else {}
        self._last_dt = 10.0
        self._last_msft = None

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1],
        )
        # Full-warp coalesced 3D grid for batched diffusion & Smagorinsky kernels
        self.threads_3d = (32, 4, 1)
        self.blocks_3d = (
            (self.nx_stride + 31) // 32,
            (self.ny_stride + 3) // 4,
            self.nz,
        )

        self._compile_cuda()
        self._allocate_gpu_buffers()

    def _compile_cuda(self):
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "horiz_diffusion.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_smag_coeff = self.mod.get_function("kernel_smagorinsky_2d_eddy_coeff")
        self.k_smag_coeff_3d = self.mod.get_function("kernel_smagorinsky_3d_eddy_coeff")
        self.k_diff_scalar = self.mod.get_function("kernel_horiz_diff_2d_scalar")
        self.k_diff_scalar_3d = self.mod.get_function("kernel_horiz_diff_2d_scalar_3d")
        self.k_diff_2d_batch2 = self.mod.get_function("kernel_horiz_diff_2d_batch2")
        self.k_diff_2d_batch3 = self.mod.get_function("kernel_horiz_diff_2d_batch3")
        self.k_diff_theta_z = self.mod.get_function("kernel_horiz_diff_theta_z")
        self.k_diff_theta_z_batch4 = self.mod.get_function("kernel_horiz_diff_theta_z_batch4")
        self.k_diff_theta_z_batch2 = self.mod.get_function("kernel_horiz_diff_theta_z_batch2")
        self.k_diff_scalar_bf16 = (
            self.mod.get_function("kernel_horiz_diff_2d_scalar_bf16") if BF16_LEVEL >= 1 else None
        )

    def _allocate_gpu_buffers(self):
        self.d_kmh = self._workspace.get("hd_kmh")
        if self.d_kmh is None:
            self.d_kmh = alloc_aux_zeros(TOTAL_3D)
        self.d_tmp = self._workspace.get("hd_tmp")
        if self.d_tmp is None:
            self.d_tmp = cp.zeros(TOTAL_3D, dtype=cp.float32)
        mp_scr = self._workspace.get("mp_scratch")
        self._scratch4 = tuple(mp_scr[:4]) if (mp_scr is not None and len(mp_scr) >= 4) else None
        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)

    @property
    def d_khh(self):
        """Lazy diagnostic view of scalar diffusivity (computed on demand, 0 resident VRAM)."""
        khh = to_f32(self.d_kmh) / cp.float32(0.70)
        if self._last_msft is not None:
            m2 = cp.maximum(self._last_msft.reshape(1, self.ny_stride, self.nx_stride) ** 2, cp.float32(0.25))
            cap = cp.float32(0.16) * (cp.float32(self.dx * self.dy) / m2) / cp.float32(max(self._last_dt, 0.1))
            khh = cp.minimum(khh.reshape(self.nz, self.ny_stride, self.nx_stride), cap).ravel()
        return khh

    def _apply_scalar(self, d_field, d_msft, dt, clip_nonneg, is_scalar):
        if is_bf16_array(d_field) and self.k_diff_scalar_bf16 is not None:
            tmp_bf16 = self.d_tmp.view(cp.uint16)[:TOTAL_3D]
            self.k_diff_scalar_bf16(
                self.blocks_2d,
                self.threads_2d,
                (
                    d_field,
                    self.d_kmh,
                    d_msft,
                    tmp_bf16,
                    np.float32(dt),
                    np.float32(self.dx),
                    np.float32(self.dy),
                    np.int32(1 if clip_nonneg else 0),
                    np.int32(1 if is_scalar else 0),
                ),
            )
            cp.copyto(d_field, tmp_bf16)
            return
        self.k_diff_scalar_3d(
            self.blocks_3d,
            self.threads_3d,
            (
                d_field,
                self.d_kmh,
                d_msft,
                self.d_tmp,
                np.float32(dt),
                np.float32(self.dx),
                np.float32(self.dy),
                np.int32(1 if clip_nonneg else 0),
                np.int32(1 if is_scalar else 0),
            ),
        )
        cp.copyto(d_field, self.d_tmp)

    def step(
        self,
        dt,
        d_u,
        d_v,
        d_w,
        d_theta,
        d_qv,
        d_z3d_w,
        d_msft,
        d_bdy_weights=None,
        d_tke=None,
        d_qc=None,
        d_qr=None,
        d_qi=None,
        d_qs=None,
        d_qg=None,
        d_qh=None,
        d_nc=None,
        d_nr=None,
        d_ni=None,
        d_ns=None,
        d_ng=None,
        d_nh=None,
        d_p_base=None,
        d_p_prime=None,
    ):
        """
        Computes 2D (mesoscale) or full 3D-strain + moist N_m^2 (LES) Smagorinsky diffusivities
        and applies Zangl-attenuated conservative horizontal mixing across momentum, scalars, and hydrometeors.
        """
        has_bdy = np.int32(1 if d_bdy_weights is not None else 0)
        bdy_ptr = d_bdy_weights if d_bdy_weights is not None else self._dummy_bdy
        self._last_dt = float(dt)
        self._last_msft = d_msft

        # 1. Dynamic Smagorinsky eddy viscosity K_mh (3D full-warp coalesced launch)
        dt_f = np.float32(dt)
        dx_f = np.float32(self.dx)
        dy_f = np.float32(self.dy)
        self.k_smag_coeff_3d(
            self.blocks_3d,
            self.threads_3d,
            (
                d_u,
                d_v,
                d_w if d_w is not None else np.uintp(0),
                d_theta,
                d_qv if d_qv is not None else np.uintp(0),
                d_qc if d_qc is not None else np.uintp(0),
                d_p_base if d_p_base is not None else np.uintp(0),
                d_p_prime if d_p_prime is not None else np.uintp(0),
                d_z3d_w,
                d_msft,
                bdy_ptr,
                has_bdy,
                d_tke if (IS_LES and d_tke is not None) else np.uintp(0),
                self.d_kmh,
                dt_f,
                dx_f,
                dy_f,
                np.float32(self.cs_smag),
                np.float32(self.k_bg),
            ),
        )

        # 2. Mix Momentum along model surfaces:
        #    - Mesoscale & LES grey zone (> 200 m): mix horizontal (u, v) only — w already has RK3 hypervis4,
        #      preserving crisp convective updraft cores and skipping an extra 3D pass.
        #    - True resolved LES (IS_TRUE_LES, <= 200 m): mix full 3D momentum (u, v, w) via 3D Deardorff TKE.
        if self._scratch4 is not None:
            s0, s1, s2, s3 = self._scratch4
            if IS_TRUE_LES:
                self.k_diff_2d_batch3(
                    self.blocks_3d,
                    self.threads_3d,
                    (
                        d_u, s0, d_v, s1, d_w, s2,
                        self.d_kmh, d_msft,
                        dt_f, dx_f, dy_f,
                        np.int32(0), np.int32(0),
                    ),
                )
                cp.copyto(d_u, s0)
                cp.copyto(d_v, s1)
                cp.copyto(d_w, s2)
            else:
                self.k_diff_2d_batch2(
                    self.blocks_3d,
                    self.threads_3d,
                    (
                        d_u, s0, d_v, s1,
                        self.d_kmh, d_msft,
                        dt_f, dx_f, dy_f,
                        np.int32(0), np.int32(0),
                    ),
                )
                cp.copyto(d_u, s0)
                cp.copyto(d_v, s1)
        else:
            self._apply_scalar(d_u, d_msft, dt, clip_nonneg=False, is_scalar=False)
            self._apply_scalar(d_v, d_msft, dt, clip_nonneg=False, is_scalar=False)
            if IS_TRUE_LES:
                self._apply_scalar(d_w, d_msft, dt, clip_nonneg=False, is_scalar=False)

        # 3. Mix TKE (model surfaces) and constant-z scalars (theta, qv + FP32 hydrometeors)
        if d_tke is not None:
            self._apply_scalar(d_tke, d_msft, dt, clip_nonneg=True, is_scalar=True)

        # Explicit horizontal scalar mixing on hydrometeors (qc..qh, nc..nh) runs ONLY on true resolved
        # LES (IS_TRUE_LES, dx <= 200 m). Mesoscale & LES grey-zone (200 m < dx) rely on 4th-order PPM.
        const_z_list = [(d_theta, np.int32(0)), (d_qv, np.int32(1))]
        bf16_list = []
        if IS_TRUE_LES:
            for opt_field in (
                d_qc, d_qr, d_qi, d_qs, d_qg, d_qh,
                d_nc, d_nr, d_ni, d_ns, d_ng, d_nh,
            ):
                if opt_field is not None:
                    if not is_bf16_array(opt_field):
                        const_z_list.append((opt_field, np.int32(1)))
                    else:
                        bf16_list.append(opt_field)

        if self._scratch4 is not None:
            s0, s1, s2, s3 = self._scratch4
            idx_c = 0
            n_cz = len(const_z_list)
            while idx_c + 4 <= n_cz:
                (f0, c0), (f1, c1), (f2, c2), (f3, c3) = const_z_list[idx_c : idx_c + 4]
                self.k_diff_theta_z_batch4(
                    self.blocks_3d,
                    self.threads_3d,
                    (
                        f0, s0, c0, f1, s1, c1, f2, s2, c2, f3, s3, c3,
                        self.d_kmh, d_z3d_w, d_msft, dt_f, dx_f, dy_f,
                    ),
                )
                cp.copyto(f0, s0)
                cp.copyto(f1, s1)
                cp.copyto(f2, s2)
                cp.copyto(f3, s3)
                idx_c += 4
            while idx_c + 2 <= n_cz:
                (f0, c0), (f1, c1) = const_z_list[idx_c : idx_c + 2]
                self.k_diff_theta_z_batch2(
                    self.blocks_3d,
                    self.threads_3d,
                    (
                        f0, s0, c0, f1, s1, c1,
                        self.d_kmh, d_z3d_w, d_msft, dt_f, dx_f, dy_f,
                    ),
                )
                cp.copyto(f0, s0)
                cp.copyto(f1, s1)
                idx_c += 2
            while idx_c < n_cz:
                f0, c0 = const_z_list[idx_c]
                self.k_diff_theta_z(
                    self.blocks_2d,
                    self.threads_2d,
                    (f0, self.d_kmh, d_z3d_w, d_msft, self.d_tmp, dt_f, dx_f, dy_f, c0),
                )
                cp.copyto(f0, self.d_tmp)
                idx_c += 1
        else:
            for f0, c0 in const_z_list:
                self.k_diff_theta_z(
                    self.blocks_2d,
                    self.threads_2d,
                    (f0, self.d_kmh, d_z3d_w, d_msft, self.d_tmp, dt_f, dx_f, dy_f, c0),
                )
                cp.copyto(f0, self.d_tmp)

        for bf_field in bf16_list:
            self._apply_scalar(bf_field, d_msft, dt, clip_nonneg=True, is_scalar=True)

    def get_diagnostics(self):
        sl_y = slice(HALO, HALO + self.ny)
        sl_x = slice(HALO, HALO + self.nx)
        kmh_3d = to_f32(self.d_kmh).reshape((self.nz, self.ny_stride, self.nx_stride))
        cap_2d = None
        if self._last_msft is not None:
            m_int = self._last_msft.reshape((self.ny_stride, self.nx_stride))[sl_y, sl_x]
            m2 = cp.maximum(m_int * m_int, cp.float32(0.25))
            cap_2d = cp.float32(0.16) * (cp.float32(self.dx * self.dy) / m2) / cp.float32(max(self._last_dt, 0.1))

        kmh_sum = 0.0
        kmh_max = 0.0
        khh_sum = 0.0
        khh_max = 0.0
        inv_prt = cp.float32(1.0 / 0.70)
        for k in range(self.nz):
            kmh_k = kmh_3d[k, sl_y, sl_x]
            khh_k = kmh_k * inv_prt
            if cap_2d is not None:
                khh_k = cp.minimum(khh_k, cap_2d)
            kmh_sum += float(cp.sum(kmh_k))
            kmh_max = max(kmh_max, float(cp.max(kmh_k)))
            khh_sum += float(cp.sum(khh_k))
            khh_max = max(khh_max, float(cp.max(khh_k)))

        n_int = float(self.nz * self.ny * self.nx)
        return {
            "kmh_mean": kmh_sum / n_int,
            "kmh_max": kmh_max,
            "khh_mean": khh_sum / n_int,
            "khh_max": khh_max,
        }
