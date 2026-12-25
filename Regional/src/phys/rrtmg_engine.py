"""
CZ-NM Regional - RRTMG Correlated-k Radiative Transfer Engine
14-Band Shortwave (RRTMG_SW) + 16-Band Longwave (RRTMG_LW) on GPU (Strict IEEE 754)

Couples:
- 6-class Phase-2 Microphysics hydrometeors (qc, qr, qi, qs, qg, qh)
- 6-layer Noah-style LSM (consumes lsm.d_albedo & lsm.d_tsk; supplies d_swdown & d_lwdown)
- Non-hydrostatic Dycore (supplies rthraten heating/cooling tendency to theta)
"""

import os
from pathlib import Path
import numpy as np

from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, TRUELAT1, TRUELAT2, STAND_LON, IS_LES, NVRTC_DEFINES
)
from src.bf16_utils import alloc_aux_zeros, to_f32


def _compute_lambert_cone(truelat1_deg: float, truelat2_deg: float) -> float:
    t1 = np.radians(float(truelat1_deg))
    t2 = np.radians(float(truelat2_deg))
    if abs(t1 - t2) < 1.0e-7:
        return float(np.sin(t1))
    return float(
        np.log(np.cos(t1) / np.cos(t2))
        / np.log(np.tan(0.25 * np.pi + 0.5 * t2) / np.tan(0.25 * np.pi + 0.5 * t1))
    )


class RRTMGEngine:
    def __init__(self, radt=60.0, enable_diurnal=True, aerosol_tau550=0.07, shadow_radt=None):
        """
        Args:
            radt: Full spectral RRTMG update period in seconds (e.g., 150.0 s in LES or 300.0 s in mesoscale).
                  Between updates, cached rthraten is applied every physics step.
            enable_diurnal: True = instantaneous solar zenith angle; False = daily average.
            aerosol_tau550: Background column aerosol optical depth at 550 nm.
            shadow_radt: Fast between-call surface solar/3D cloud-shadow & terrain refresh period [s].
                         Defaults to 30.0 s when IS_LES (<= 1 km) and 0.0 (off) on mesoscale grids.
        """
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE

        self.radt = float(radt)
        self.enable_diurnal = bool(enable_diurnal)
        self.aerosol_tau550 = float(aerosol_tau550)
        if shadow_radt is None:
            self.shadow_radt = 30.0 if (IS_LES and self.radt > 35.0) else 0.0
        else:
            self.shadow_radt = max(0.0, float(shadow_radt))

        self.n_cone = _compute_lambert_cone(TRUELAT1, TRUELAT2)
        self.stand_lon_rad = float(np.radians(float(STAND_LON)))

        self._initialized = False
        self._time_since_rad = 0.0
        self._time_since_shadow = 0.0

        # Phase 4C: Optional 3D topographic radiation arrays (allocated on-demand by set_terrain)
        self.has_topo = False
        self.d_topo_nx = None
        self.d_topo_ny = None
        self.d_topo_nz = None
        self.d_topo_svf = None
        self.d_horizon_u8 = None

        # Use 128 threads/block for full 63-layer correlated-k solver (optimal register budget)
        self.threads_rad = (16, 8)
        self.blocks_rad = (
            (self.nx_stride + self.threads_rad[0] - 1) // self.threads_rad[0],
            (self.ny_stride + self.threads_rad[1] - 1) // self.threads_rad[1],
        )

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
        cuda_file = phys_dir / "rrtmg_radiation.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_rrtmg = self.mod.get_function("kernel_rrtmg_radiation")
        self.k_apply_tendency = self.mod.get_function("kernel_rrtmg_apply_tendency")
        self.k_precompute_topo = self.mod.get_function("kernel_precompute_topo_radiation")
        self.k_fast_shadow = self.mod.get_function("kernel_rrtmg_fast_shadow_update")

    def _allocate_gpu_buffers(self):
        # 3D radiative tendency and diagnosed cloud fraction
        self.d_rthraten = alloc_aux_zeros(TOTAL_3D)
        self.d_cldfra = alloc_aux_zeros(TOTAL_3D)

        # 2D surface & TOA radiation fluxes [W/m^2]
        self.d_swdown = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_lwdown = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_gsw = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_olr = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_swupt = cp.zeros(TOTAL_2D, dtype=cp.float32)

        # Phase 4C: Lightweight 2D base cache for fast between-call cloud-shadow & solar updates
        if self.shadow_radt > 0.0:
            self.d_sw_dir_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_sw_diff_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_tau_cld_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_mu0_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_lw_dn_base = cp.zeros(TOTAL_2D, dtype=cp.float32)
        else:
            self.d_sw_dir_base = None
            self.d_sw_diff_base = None
            self.d_tau_cld_base = None
            self.d_mu0_base = None
            self.d_lw_dn_base = None

        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)

    def set_terrain(self, d_zs, d_msft=None, max_dist_m=25000.0, n_cone=None, stand_lon_deg=None):
        """
        Precomputes static 2D 3D-topographic radiation maps on GPU (~3-5 ms, ~9.9 MB VRAM on les400m):
          - Unit terrain surface normal (topo_nx, topo_ny, topo_nz) in Lambert grid coords
          - Dozier & Frew (1990) Sky-View Factor (topo_svf) for diffuse SW & LW canyon trapping
          - 16-azimuth quantized uint8 horizon elevation table (horizon_u8) for cast shadows
        """
        if n_cone is not None:
            self.n_cone = float(n_cone)
        if stand_lon_deg is not None:
            self.stand_lon_rad = float(np.radians(float(stand_lon_deg)))

        if self.d_topo_nx is None:
            self.d_topo_nx = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_topo_ny = cp.zeros(TOTAL_2D, dtype=cp.float32)
            self.d_topo_nz = cp.ones(TOTAL_2D, dtype=cp.float32)
            self.d_topo_svf = cp.ones(TOTAL_2D, dtype=cp.float32)
            self.d_horizon_u8 = cp.zeros(16 * TOTAL_2D, dtype=cp.uint8)

        d_zs_f = cp.asarray(d_zs, dtype=cp.float32).ravel()
        d_m_ptr = cp.asarray(d_msft, dtype=cp.float32).ravel() if d_msft is not None else np.uintp(0)

        self.k_precompute_topo(
            self.blocks_2d,
            self.threads_2d,
            (
                d_zs_f,
                d_m_ptr,
                self.d_topo_nx,
                self.d_topo_ny,
                self.d_topo_nz,
                self.d_topo_svf,
                self.d_horizon_u8,
                np.float32(DX),
                np.float32(DY),
                np.float32(max_dist_m),
            ),
        )
        self.has_topo = True

    @staticmethod
    def _opt_ptr(arr):
        return arr if arr is not None else np.uintp(0)

    def update(
        self,
        day_of_year,
        utc_sec,
        d_lat,
        d_lon,
        d_fr_land,
        d_psfc,
        d_albedo,
        d_tsk,
        d_p_base,
        d_p_prime,
        d_theta,
        d_qv,
        d_qc=None,
        d_qr=None,
        d_qi=None,
        d_qs=None,
        d_qg=None,
        d_qh=None,
        d_nc=None,
        d_ni=None,
        d_cldfra_cu=None,
        d_bdy_weights=None,
        d_swdown_out=None,
        d_lwdown_out=None,
    ):
        """Executes full 14-SW + 16-LW correlated-k radiative transfer across all columns."""
        has_bdy = np.int32(1 if d_bdy_weights is not None else 0)
        bdy_ptr = d_bdy_weights if d_bdy_weights is not None else self._dummy_bdy

        self.k_rrtmg(
            self.blocks_rad,
            self.threads_rad,
            (
                d_lat,
                d_lon,
                d_fr_land,
                d_psfc,
                d_albedo,
                d_tsk,
                d_p_base,
                d_p_prime,
                d_theta,
                d_qv,
                self._opt_ptr(d_qc),
                self._opt_ptr(d_qr),
                self._opt_ptr(d_qi),
                self._opt_ptr(d_qs),
                self._opt_ptr(d_qg),
                self._opt_ptr(d_qh),
                self._opt_ptr(d_nc),
                self._opt_ptr(d_ni),
                self._opt_ptr(d_cldfra_cu),
                bdy_ptr,
                has_bdy,
                self.d_rthraten,
                self.d_cldfra,
                self.d_swdown,
                self.d_lwdown,
                self.d_gsw,
                self.d_olr,
                self.d_swupt,
                np.float32(day_of_year),
                np.float32(utc_sec),
                np.int32(1 if self.enable_diurnal else 0),
                np.float32(self.aerosol_tau550),
                self._opt_ptr(self.d_topo_nx if self.has_topo else None),
                self._opt_ptr(self.d_topo_ny if self.has_topo else None),
                self._opt_ptr(self.d_topo_nz if self.has_topo else None),
                self._opt_ptr(self.d_topo_svf if self.has_topo else None),
                self._opt_ptr(self.d_horizon_u8 if self.has_topo else None),
                self._opt_ptr(self.d_sw_dir_base),
                self._opt_ptr(self.d_sw_diff_base),
                self._opt_ptr(self.d_tau_cld_base),
                self._opt_ptr(self.d_mu0_base),
                self._opt_ptr(self.d_lw_dn_base),
                np.float32(self.n_cone),
                np.float32(self.stand_lon_rad),
            ),
        )

        if d_swdown_out is not None:
            d_swdown_out[:] = self.d_swdown[:]
        if d_lwdown_out is not None:
            d_lwdown_out[:] = self.d_lwdown[:]

        self._initialized = True
        self._time_since_rad = 0.0
        self._time_since_shadow = 0.0

    def fast_shadow_update(
        self,
        day_of_year,
        utc_sec,
        d_lat,
        d_lon,
        d_fr_land,
        d_psfc,
        d_albedo,
        d_tsk,
        d_p_base,
        d_p_prime,
        d_z3d_w=None,
        d_msft=None,
        d_qc=None,
        d_qr=None,
        d_qi=None,
        d_qs=None,
        d_qg=None,
        d_qh=None,
        d_swdown_out=None,
        d_lwdown_out=None,
    ):
        """
        Fast (~0.2 ms) between-call surface solar, 3D slanted cloud-shadow, and terrain
        flux update between full 14-SW/16-LW spectral RRTMG calls.
        """
        if (not self._initialized) or (self.d_sw_dir_base is None):
            return
        self.k_fast_shadow(
            self.blocks_2d,
            self.threads_2d,
            (
                d_lat,
                d_lon,
                d_fr_land,
                d_psfc,
                d_albedo,
                d_tsk,
                d_p_base,
                d_p_prime,
                self._opt_ptr(d_z3d_w),
                self._opt_ptr(d_msft),
                self._opt_ptr(d_qc),
                self._opt_ptr(d_qr),
                self._opt_ptr(d_qi),
                self._opt_ptr(d_qs),
                self._opt_ptr(d_qg),
                self._opt_ptr(d_qh),
                self.d_sw_dir_base,
                self.d_sw_diff_base,
                self.d_tau_cld_base,
                self.d_mu0_base,
                self.d_lw_dn_base,
                self._opt_ptr(self.d_topo_nx if self.has_topo else None),
                self._opt_ptr(self.d_topo_ny if self.has_topo else None),
                self._opt_ptr(self.d_topo_nz if self.has_topo else None),
                self._opt_ptr(self.d_topo_svf if self.has_topo else None),
                self._opt_ptr(self.d_horizon_u8 if self.has_topo else None),
                self.d_swdown,
                self.d_lwdown,
                self.d_gsw,
                np.float32(day_of_year),
                np.float32(utc_sec),
                np.int32(1 if self.enable_diurnal else 0),
                np.float32(self.n_cone),
                np.float32(self.stand_lon_rad),
                np.float32(DX),
                np.float32(DY),
            ),
        )
        if d_swdown_out is not None:
            d_swdown_out[:] = self.d_swdown[:]
        if d_lwdown_out is not None:
            d_lwdown_out[:] = self.d_lwdown[:]
        self._time_since_shadow = 0.0

    def apply_tendency(self, dt, d_theta):
        """Applies cached radiative heating rate rthraten (K/s) over dt seconds to theta."""
        self.k_apply_tendency(
            self.blocks_2d,
            self.threads_2d,
            (d_theta, self.d_rthraten, np.float32(dt)),
        )

    def step(
        self,
        dt,
        day_of_year,
        utc_sec,
        d_lat,
        d_lon,
        d_fr_land,
        d_psfc,
        d_albedo,
        d_tsk,
        d_p_base,
        d_p_prime,
        d_theta,
        d_qv,
        d_qc=None,
        d_qr=None,
        d_qi=None,
        d_qs=None,
        d_qg=None,
        d_qh=None,
        d_nc=None,
        d_ni=None,
        d_cldfra_cu=None,
        d_bdy_weights=None,
        d_swdown_out=None,
        d_lwdown_out=None,
        d_z3d_w=None,
        d_msft=None,
        apply_tendency=True,
        force_update=False,
    ):
        """
        Cadenced RRTMG driver: recomputes full spectral radiation every `radt` seconds,
        refreshes surface solar + 3D cloud/terrain shadows every `shadow_radt` seconds in LES,
        and applies radiative tendency `theta += dt * rthraten` every step.
        """
        did_update = False
        if force_update or (not self._initialized) or (self._time_since_rad >= self.radt - 1.0e-4):
            self.update(
                day_of_year=day_of_year,
                utc_sec=utc_sec,
                d_lat=d_lat,
                d_lon=d_lon,
                d_fr_land=d_fr_land,
                d_psfc=d_psfc,
                d_albedo=d_albedo,
                d_tsk=d_tsk,
                d_p_base=d_p_base,
                d_p_prime=d_p_prime,
                d_theta=d_theta,
                d_qv=d_qv,
                d_qc=d_qc,
                d_qr=d_qr,
                d_qi=d_qi,
                d_qs=d_qs,
                d_qg=d_qg,
                d_qh=d_qh,
                d_nc=d_nc,
                d_ni=d_ni,
                d_cldfra_cu=d_cldfra_cu,
                d_bdy_weights=d_bdy_weights,
                d_swdown_out=d_swdown_out,
                d_lwdown_out=d_lwdown_out,
            )
            did_update = True
        elif self.shadow_radt > 0.0 and self._time_since_shadow >= self.shadow_radt - 1.0e-4:
            self.fast_shadow_update(
                day_of_year=day_of_year,
                utc_sec=utc_sec,
                d_lat=d_lat,
                d_lon=d_lon,
                d_fr_land=d_fr_land,
                d_psfc=d_psfc,
                d_albedo=d_albedo,
                d_tsk=d_tsk,
                d_p_base=d_p_base,
                d_p_prime=d_p_prime,
                d_z3d_w=d_z3d_w,
                d_msft=d_msft,
                d_qc=d_qc,
                d_qr=d_qr,
                d_qi=d_qi,
                d_qs=d_qs,
                d_qg=d_qg,
                d_qh=d_qh,
                d_swdown_out=d_swdown_out,
                d_lwdown_out=d_lwdown_out,
            )

        if apply_tendency:
            self.apply_tendency(dt, d_theta)

        self._time_since_rad += float(dt)
        self._time_since_shadow += float(dt)
        return did_update

    def get_diagnostics(self):
        """Returns physical interior domain radiation statistics."""
        s = slice(HALO, HALO + self.ny)
        w = slice(HALO, HALO + self.nx)
        swd = self.d_swdown.reshape(self.ny_stride, self.nx_stride)[s, w]
        lwd = self.d_lwdown.reshape(self.ny_stride, self.nx_stride)[s, w]
        olr = self.d_olr.reshape(self.ny_stride, self.nx_stride)[s, w]
        swu = self.d_swupt.reshape(self.ny_stride, self.nx_stride)[s, w]
        clf = to_f32(self.d_cldfra).reshape(self.nz, self.ny_stride, self.nx_stride)[:, s, w]
        rth = to_f32(self.d_rthraten).reshape(self.nz, self.ny_stride, self.nx_stride)[:, s, w]

        # Column max cloud cover for summary
        clf_col_max = cp.max(clf, axis=0)
        return {
            "swdown_mean": float(cp.mean(swd)),
            "swdown_max": float(cp.max(swd)),
            "lwdown_mean": float(cp.mean(lwd)),
            "olr_mean": float(cp.mean(olr)),
            "olr_min": float(cp.min(olr)),
            "olr_max": float(cp.max(olr)),
            "swupt_mean": float(cp.mean(swu)),
            "cldfra_col_mean": float(cp.mean(clf_col_max)),
            "rth_kday_min": float(cp.min(rth)) * 86400.0,
            "rth_kday_max": float(cp.max(rth)) * 86400.0,
        }
