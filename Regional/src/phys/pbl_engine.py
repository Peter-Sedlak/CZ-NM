"""
CZ-NM Regional - 1.5-Order Local Turbulent Kinetic Energy (TKE) PBL Engine
Manages 3D prognostic TKE (e), mixing length l(z), eddy diffusivities Km/Kh,
and unconditionally stable implicit vertical diffusion across the 59 atmospheric layers.
"""

import os
from pathlib import Path
import numpy as np
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D, DX, DY, IS_LES, NVRTC_DEFINES
)
from src.bf16_utils import alloc_aux_full, fill_storage, copy_from_f32, to_f32

class PBLEngine:
    def __init__(self, workspace=None):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self._workspace = workspace if isinstance(workspace, dict) else {}

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1]
        )

        self._compile_cuda()
        self._allocate_gpu_buffers()

    def _compile_cuda(self):
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "pbl_tke.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_advect_tke = self.mod.get_function("kernel_pbl_advect_tke")
        self.k_diagnose = self.mod.get_function("kernel_pbl_diagnose_length_and_pblh")
        self.k_advance_tke = self.mod.get_function("kernel_pbl_advance_tke")
        self.k_diffusion = self.mod.get_function("kernel_pbl_vertical_diffusion")

    def _allocate_gpu_buffers(self):
        # 3D Prognostic TKE (persistent) & Diagnostic Turbulence Scratch (workspace-sharable)
        self.d_tke  = alloc_aux_full(TOTAL_3D, 0.05) # Background TKE ~ 0.05 m2/s2

        self.d_km = self._workspace.get("pbl_km")
        if self.d_km is None:
            self.d_km = alloc_aux_full(TOTAL_3D, 0.50) # Eddy viscosity Km [m2/s]
        else:
            fill_storage(self.d_km, 0.50)

        self.d_kh = self._workspace.get("pbl_kh")
        if self.d_kh is None:
            self.d_kh = alloc_aux_full(TOTAL_3D, 0.60) # Eddy diffusivity Kh [m2/s]
        else:
            fill_storage(self.d_kh, 0.60)

        self.d_el = self._workspace.get("pbl_el")
        if self.d_el is None:
            self.d_el = alloc_aux_full(TOTAL_3D, 20.0) # Mixing length [m]
        else:
            fill_storage(self.d_el, 20.0)

        # 2D Diagnostic Planetary Boundary Layer Height [m]
        self.d_pblh = cp.full(TOTAL_2D, 250.0, dtype=cp.float32)

    def initialize_tke_state(self, ustar=None, hfx=None, z3d_w=None, theta=None):
        """
        Initializes the 3D TKE field with physical boundary-layer equilibrium.
        Preserves shallow nocturnal inversions (hfx <= 0) instead of injecting a 1 km TKE burst,
        and diagnoses real afternoon convective mixed-layer depth from theta(z) when provided
        (prevents shallow 600 m TKE shock & spurious startup pop-up cells in 400 m afternoon LES).
        """
        fill_storage(self.d_tke, 0.005) # Background free atmosphere TKE (matches TKE_MIN)
        if ustar is not None:
            if isinstance(ustar, np.ndarray):
                d_ust = cp.asarray(ustar, dtype=cp.float32).ravel()
            else:
                d_ust = ustar.ravel()

            # Convective vs stable boundary-layer scaling
            if hfx is not None:
                d_h = cp.asarray(hfx, dtype=cp.float32).ravel() if isinstance(hfx, np.ndarray) else hfx.ravel()
                is_conv = d_h > 5.0
                if theta is not None and z3d_w is not None:
                    # Diagnose actual mixed-layer top where theta(z) exceeds theta(sfc) + 1.0 K
                    z_sfc = z3d_w[:TOTAL_2D]
                    th_ref = theta[:TOTAL_2D] + cp.float32(1.0)
                    pblh_diag = cp.full(TOTAL_2D, 600.0, dtype=cp.float32)
                    found = cp.zeros(TOTAL_2D, dtype=cp.bool_)
                    for k in range(1, min(self.nz, 30)):
                        z_agl = z3d_w[k * TOTAL_2D : (k + 1) * TOTAL_2D] - z_sfc
                        th_k = theta[k * TOTAL_2D : (k + 1) * TOTAL_2D]
                        hit = (~found) & ((th_k > th_ref) | (z_agl >= 2600.0))
                        pblh_diag = cp.where(hit, cp.clip(z_agl, 600.0, 2600.0), pblh_diag)
                        found = found | hit
                    pblh_init = cp.where(is_conv, pblh_diag, 120.0).astype(cp.float32)
                    z_init = cp.where(is_conv, cp.clip(pblh_diag * 1.15, 800.0, 2800.0), 180.0).astype(cp.float32)
                else:
                    pblh_init = cp.where(is_conv, 600.0, 120.0).astype(cp.float32)
                    z_init = cp.where(is_conv, 800.0, 180.0).astype(cp.float32)
                self.d_pblh[:] = pblh_init
                bflux = (9.80616 / 288.0) * (cp.maximum(d_h, 0.0) / (1.2 * 1004.64))
                w_star = cp.cbrt(bflux * pblh_init)
                e_sfc = cp.clip(3.75 * d_ust * d_ust + 0.5 * w_star * w_star, 0.005, 10.0)
            else:
                self.d_pblh[:] = 200.0
                e_sfc = cp.clip(3.75 * d_ust * d_ust, 0.005, 10.0)
                z_init = cp.float32(250.0)

            if z3d_w is not None:
                z_sfc = z3d_w[:TOTAL_2D]
                for k in range(self.nz):
                    z_agl = z3d_w[k * TOTAL_2D : (k + 1) * TOTAL_2D] - z_sfc
                    # Quadratic decay across initial convective or nocturnal PBL depth
                    frac = cp.maximum(1.0 - z_agl / z_init, 0.0)
                    e_k = cp.maximum(e_sfc * frac * frac, 0.005)
                    copy_from_f32(self.d_tke[k * TOTAL_2D : (k + 1) * TOTAL_2D], e_k)
            else:
                copy_from_f32(self.d_tke[:TOTAL_2D], e_sfc)

    @staticmethod
    def _opt_ptr(arr):
        return arr if arr is not None else np.uintp(0)

    def step(
        self,
        dt,
        d_u,
        d_v,
        d_th,
        d_qv,
        d_p_prime,
        d_p_base,
        d_z3d_w,
        d_tau_x,
        d_tau_y,
        d_hfx,
        d_qfx,
        d_ustar,
        d_z0,
        d_ch=None,
        d_cd=None,
        d_snow_h=None,
        d_qc=None,
        d_qi=None,
        d_nc=None,
        d_ni=None,
        d_lat=None,
        d_w=None,
        d_msft=None,
        d_f_woody=None,
    ):
        """
        Executes one complete 1.5-Order TKE / 3D Deardorff LES SGS step:
        0. (LES) Positive-definite 3D van Leer + implicit vertical TKE advection & halo exchange (0 MB extra VRAM).
        1. Diagnoses master mixing length l(z) (with moist N_m^2 in clouds) and PBLH.
        2. Advances prognostic TKE (3D strain in LES, wall-consistent c_k/c_eps, Shin-Hong CBL handoff) -> Km, Kh.
        3. Solves implicit vertical diffusion for u, v, w, theta_l, qv, qc, nc, qi, ni.
        """
        # Step 0 (Phase 4B LES): 3D TKE advection + halo fill reusing idle self.d_km as scratch (0 MB extra VRAM!)
        if IS_LES:
            self.k_advect_tke(
                self.blocks_2d, self.threads_2d,
                (
                    self.d_tke, self.d_km,
                    d_u, d_v, self._opt_ptr(d_w), d_z3d_w, self._opt_ptr(d_msft),
                    np.float32(dt), np.float32(1.0 / float(DX)), np.float32(1.0 / float(DY)),
                )
            )
            cp.copyto(self.d_tke, self.d_km)

        # Step 1: Diagnose master mixing length l(z) and smoothly interpolated PBL Height
        self.k_diagnose(
            self.blocks_2d, self.threads_2d,
            (
                d_u, d_v, d_th, d_qv,
                self._opt_ptr(d_qc), d_p_base, d_p_prime,
                d_z3d_w, self.d_tke, d_z0, d_hfx,
                self.d_el, self.d_pblh
            )
        )

        # Step 2: Advance prognostic TKE (3D strain in LES, moist N_m^2, wall-consistent c_k/c_eps) -> Km, Kh
        self.k_advance_tke(
            self.blocks_2d, self.threads_2d,
            (
                self.d_tke, d_u, d_v, self._opt_ptr(d_w), d_th, d_qv,
                self._opt_ptr(d_qc),
                d_p_base, d_p_prime,
                d_z3d_w, self._opt_ptr(d_msft), self.d_el, d_ustar,
                d_hfx, self._opt_ptr(d_qfx), self.d_pblh,
                self._opt_ptr(d_lat),
                self.d_km, self.d_kh,
                np.float32(dt), np.float32(DX), np.float32(DY),
            )
        )

        # Step 3: Implicit vertical turbulent diffusion for momentum (u, v, w), heat, moisture & 2M clouds
        self.k_diffusion(
            self.blocks_2d, self.threads_2d,
            (
                d_u, d_v, self._opt_ptr(d_w), d_th, d_qv,
                self._opt_ptr(d_qc), self._opt_ptr(d_qi),
                self._opt_ptr(d_nc), self._opt_ptr(d_ni),
                self.d_km, self.d_kh, d_z3d_w,
                d_p_base, d_p_prime,
                d_tau_x, d_tau_y,
                d_hfx, d_qfx,
                self._opt_ptr(d_ch), self._opt_ptr(d_cd), self._opt_ptr(d_ustar),
                self.d_pblh, self._opt_ptr(d_snow_h),
                np.float32(dt), self._opt_ptr(d_f_woody)
            )
        )

    def get_diagnostics(self):
        """Returns statistical diagnostics of the turbulence fields."""
        tke_f = to_f32(self.d_tke)
        tke_max = float(cp.max(tke_f))
        tke_mean = float(cp.mean(tke_f))
        km_max = float(cp.max(to_f32(self.d_km)))
        kh_max = float(cp.max(to_f32(self.d_kh)))
        pblh_min = float(cp.min(self.d_pblh))
        pblh_mean = float(cp.mean(self.d_pblh))
        pblh_max = float(cp.max(self.d_pblh))

        return {
            "tke_max": tke_max,
            "tke_mean": tke_mean,
            "km_max": km_max,
            "kh_max": kh_max,
            "pblh_min": pblh_min,
            "pblh_mean": pblh_mean,
            "pblh_max": pblh_max
        }
