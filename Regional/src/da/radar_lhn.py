"""
Regional/src/da/radar_lhn.py — GPU Radar Latent Heat Nudging (LHN) Engine for Nowcast-on-Call
==============================================================================================
Wraps `radar_lhn.cu` under strict IEEE-754 NVRTC compilation. Supports either a single live
all-radar composite (CHMI MAXZ + DWD dmax + RainViewer) or a multi-frame radar sequence across
the initial 15–30 min convective assimilation window, with smooth cosine ramp-out into the free
storm-scale forecast.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from src.platform_paths import configure_cuda_env
configure_cuda_env()

import cupy as cp
import numpy as np

from src.domain_config import NX, NY, NZ, DX, DY, NVRTC_DEFINES


class RadarLHNEngine:
    def __init__(
        self,
        window_sec: float = 900.0,
        enable_clear_air_suppression: bool = True,
        advect_interval_sec: float = 60.0,
    ) -> None:
        self.window_sec = max(float(window_sec), 0.0)
        self.enable_clear_air_suppression = bool(enable_clear_air_suppression)
        self.advect_interval_sec = float(advect_interval_sec)
        self.d_dbz_obs: Optional[cp.ndarray] = None
        self.d_dbz_tmp: Optional[cp.ndarray] = None
        self.n_echo_cells: int = 0
        self.n_clear_cells: int = 0
        self._last_advect_sec: float = 0.0
        self._steer_k_bounds: Optional[tuple[int, int]] = None

        da_dir = Path(__file__).resolve().parent
        reg_src_dir = da_dir.parent
        nvrtc_opts = ("-std=c++17", f"-I{reg_src_dir}", *NVRTC_DEFINES)
        code = (da_dir / "radar_lhn.cu").read_text(encoding="utf-8")
        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_lhn = self.mod.get_function("kernel_radar_lhn_step")
        self.k_advect = self.mod.get_function("kernel_advect_radar_2d")

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (NX + self.threads_2d[0] - 1) // self.threads_2d[0],
            (NY + self.threads_2d[1] - 1) // self.threads_2d[1],
        )

    def set_observed_radar(self, dbz_obs_2d: Optional[np.ndarray]) -> bool:
        if dbz_obs_2d is None:
            self.d_dbz_obs = None
            self.d_dbz_tmp = None
            self.n_echo_cells = 0
            self.n_clear_cells = 0
            self._last_advect_sec = 0.0
            return False
        arr = np.ascontiguousarray(dbz_obs_2d, dtype=np.float32)
        if arr.shape != (NY, NX):
            raise ValueError(f"RadarLHNEngine expected ({NY}, {NX}), got {arr.shape}")
        self.n_echo_cells = int(np.sum(np.isfinite(arr) & (arr >= 20.0)))
        self.n_clear_cells = int(np.sum(np.isfinite(arr) & (arr < -5.0)))
        self.d_dbz_obs = cp.asarray(arr.ravel(), dtype=cp.float32)
        if self.advect_interval_sec > 0.0:
            self.d_dbz_tmp = cp.empty_like(self.d_dbz_obs)
        self._last_advect_sec = 0.0
        return (self.n_echo_cells > 0) or (self.enable_clear_air_suppression and self.n_clear_cells > 0)

    def _get_steer_k_bounds(self, dycore) -> tuple[int, int]:
        if self._steer_k_bounds is None:
            p_ref = np.asarray(dycore.vcoord.p_ref_layers[: NZ - 1], dtype=np.float64)
            # Mid-tropospheric storm-motion steering layer: ~750 hPa to ~550 hPa
            k_lo = int(np.argmin(np.abs(p_ref - 75000.0)))
            k_hi = int(np.argmin(np.abs(p_ref - 55000.0)))
            if k_hi < k_lo:
                k_lo, k_hi = k_hi, k_lo
            k_lo = max(1, min(k_lo, NZ - 3))
            k_hi = max(k_lo, min(k_hi, NZ - 3))
            self._steer_k_bounds = (k_lo, k_hi)
        return self._steer_k_bounds

    def ramp_weight(self, sim_sec: float) -> float:
        """Full strength for first 60% of window, smooth cosine taper to 0 over last 40%."""
        if self.window_sec <= 0.0 or sim_sec >= self.window_sec:
            return 0.0
        frac = sim_sec / self.window_sec
        if frac <= 0.60:
            return 1.0
        t = (frac - 0.60) / 0.40
        return 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

    def step(self, sim_sec: float, dt: float, dycore, mp) -> bool:
        if self.d_dbz_obs is None:
            return False
        w = self.ramp_weight(sim_sec)
        if w <= 1.0e-4:
            return False

        # Phase 5: Semi-Lagrangian mid-level steering-wind advection of t=0 radar composite
        # prevents "ghost stationary storms" from being pinned behind moving convective cells.
        if self.advect_interval_sec > 0.0 and self.d_dbz_tmp is not None:
            dt_adv = float(sim_sec) - self._last_advect_sec
            if dt_adv >= self.advect_interval_sec:
                k_lo, k_hi = self._get_steer_k_bounds(dycore)
                msft_ptr = dycore.d_msft if dycore.d_msft is not None else np.uintp(0)
                self.k_advect(
                    self.blocks_2d,
                    self.threads_2d,
                    (
                        self.d_dbz_obs,
                        self.d_dbz_tmp,
                        dycore.d_u,
                        dycore.d_v,
                        msft_ptr,
                        np.int32(k_lo),
                        np.int32(k_hi),
                        np.float32(dt_adv),
                        np.float32(DX),
                        np.float32(DY),
                    ),
                )
                self.d_dbz_obs, self.d_dbz_tmp = self.d_dbz_tmp, self.d_dbz_obs
                self._last_advect_sec = float(sim_sec)

        davies_ptr = dycore.d_davies_weights if dycore.d_davies_weights is not None else np.uintp(0)
        nc_ptr = mp.d_nc if getattr(mp, "d_nc", None) is not None else np.uintp(0)
        self.k_lhn(
            self.blocks_2d,
            self.threads_2d,
            (
                self.d_dbz_obs,
                mp.d_dbz_comp,
                dycore.d_theta,
                dycore.d_qv,
                mp.d_qc,
                nc_ptr,
                mp.d_qr,
                mp.d_qs,
                mp.d_qg,
                mp.d_nr,
                mp.d_ns,
                mp.d_ng,
                dycore.d_pbase,
                dycore.d_pprime,
                dycore.d_z3d_w,
                davies_ptr,
                np.float32(dt),
                np.float32(w),
                np.int32(1 if self.enable_clear_air_suppression else 0),
            ),
        )
        return True
