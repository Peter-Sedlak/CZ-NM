"""
CZ-NM Regional - GPU Matrix-Free 3DVar Data Assimilation Engine (`src.da.var3d`)

Solves the incremental 3DVar variational problem on GPU using the control-variable
U-transform (dx = B^{1/2} v, B = D^{1/2} C_v^{1/2} C_h D^{1/2}):
  J(v) = 0.5 * ||v||^2 + 0.5 * (d - H B^{1/2} v)^T R^{-1} (d - H B^{1/2} v)

Solved via Preconditioned Conjugate Gradient on:
  (I + B^{1/2,T} H^T R^{-1} H B^{1/2}) v = B^{1/2,T} H^T R^{-1} d

Features:
- Self-adjoint multi-stride terrain-aware 2D diffusion filter (L_h ~ 34 km, Alpine barrier)
- Symmetric 59-level vertical correlation matrix C_v^{1/2}
- Multivariate compressible moist hydrostatic p' rebalancing
- Smooth Davies lateral-rim tapering preserving ICON-EU boundary compatibility
- Assimilates pan-European SYNOP/METAR stations, radiosondes, and radar dBZ pseudo-RH
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from src.platform_paths import configure_cuda_env
configure_cuda_env()

import numpy as np
import cupy as cp

from src.domain_config import (
    PROFILE, NX, NY, NZ, DX, DY, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D, NVRTC_DEFINES,
)
from src.da.obs_ingestor import (
    ObsBundle,
    OBS_TYPE_U,
    OBS_TYPE_V,
    OBS_TYPE_T,
    OBS_TYPE_RH,
    OBS_TYPE_PS,
    OBS_SRC_RADAR,
)


class GPU3DVarEngine:
    """Matrix-free GPU 3DVar solver operating directly on DycoreEngine buffers."""

    NLAY = NZ - 1  # 59 mass layers

    def __init__(
        self,
        p_ref_layers: np.ndarray,
        d_zs: cp.ndarray,
        d_lat: Optional[cp.ndarray] = None,
        d_msft: Optional[cp.ndarray] = None,
        hz_barrier_m: Optional[float] = None,
        l_lnp: Optional[float] = None,
        kappa_diff: float = 0.16,
        strides_3d: Optional[tuple[int, ...]] = None,
        strides_2d: Optional[tuple[int, ...]] = None,
        passes_per_stride: int = 2,
        geo_weight: Optional[float] = None,
    ):
        self.src_dir = Path(__file__).resolve().parent
        self.reg_src_dir = self.src_dir.parent
        self.p_ref_layers = np.asarray(p_ref_layers[: self.NLAY], dtype=np.float64)
        self.d_zs = cp.asarray(d_zs, dtype=cp.float32).ravel()
        self.d_lat = cp.asarray(d_lat, dtype=cp.float32).ravel() if d_lat is not None else None
        self.d_msft = cp.asarray(d_msft, dtype=cp.float32).ravel() if d_msft is not None else None

        # Phase 5: Classify by physical grid spacing DX so eu9km, us9km, and custom domains
        # inherit proper synoptic/storm-scale/mesoscale B-matrix & geostrophic balance settings.
        self._is_syn = (float(DX) >= 8000.0)
        self._is_3k = (2500.0 <= float(DX) < 8000.0)
        hz_val = float(hz_barrier_m) if hz_barrier_m is not None else (750.0 if self._is_syn else (500.0 if self._is_3k else 450.0))
        lnp_val = float(l_lnp) if l_lnp is not None else (0.32 if self._is_syn else 0.28)
        self.inv_hz_sq = np.float32(1.0 / (max(hz_val, 50.0) ** 2))
        self.kappa = np.float32(kappa_diff)
        # Physical horizontal decorrelation scales:
        #   >=11 km (eu12km):      L_h ~ 160 km (3D) & ~225 km (2D Psfc)
        #   8-11 km (eu9km/us9km): L_h ~ 152 km (3D) & ~215 km (2D Psfc)
        #   2.5-8 km (ce3km):      L_h ~  48 km (3D) & ~ 58 km (2D Psfc)
        #   1-2.5 km (ce2km):      L_h ~  34 km (3D) & ~ 46 km (2D Psfc)
        #   <1 km (sub-km LES):    L_h ~  11 km (3D) & ~ 15 km (2D Psfc)
        if float(DX) >= 11000.0:
            default_s3d, default_s2d = (10, 6, 3, 2, 1), (14, 10, 6, 3, 1)
        elif self._is_syn:
            default_s3d, default_s2d = (12, 8, 4, 2, 1), (16, 12, 8, 4, 2, 1)
        elif self._is_3k:
            default_s3d, default_s2d = (12, 8, 4, 2, 1), (14, 10, 6, 3, 1)
        elif float(DX) >= 1000.0:
            default_s3d, default_s2d = (12, 8, 4, 2, 1), (16, 12, 8, 4, 2, 1)
        else:
            default_s3d, default_s2d = (16, 12, 8, 4, 2, 1), (20, 14, 10, 6, 3, 1)
        self.strides_3d = tuple(int(s) for s in (strides_3d if strides_3d is not None else default_s3d))
        self.strides_2d = tuple(int(s) for s in (strides_2d if strides_2d is not None else default_s2d))
        self.passes_per_stride = int(passes_per_stride)
        self.geo_weight = float(geo_weight) if geo_weight is not None else (0.35 if self._is_syn else (0.20 if self._is_3k else 0.0))

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (NX_STRIDE + self.threads_2d[0] - 1) // self.threads_2d[0],
            (NY_STRIDE + self.threads_2d[1] - 1) // self.threads_2d[1],
        )

        self._compile_cuda()
        self._build_vertical_corr(self.p_ref_layers, l_lnp=lnp_val)
        self._build_background_std()
        self._calibrate_horizontal_norms()

    def _compile_cuda(self):
        from src.gpu_backend import compile_raw_module_file
        self.mod = compile_raw_module_file(
            self.src_dir / "var3d_kernels.cu",
            include_dirs=(self.reg_src_dir,),
            defines=NVRTC_DEFINES,
        )
        self.k_diff_step = self.mod.get_function("kernel_var3d_diffusion_step_3d")
        self.k_vcorr = self.mod.get_function("kernel_var3d_vertical_corr")
        self.k_prep_obs = self.mod.get_function("kernel_var3d_prep_obs")
        self.k_obs_fwd = self.mod.get_function("kernel_var3d_obs_forward")
        self.k_obs_adj = self.mod.get_function("kernel_var3d_obs_adjoint")
        self.k_apply_bal = self.mod.get_function("kernel_var3d_apply_and_balance")
        self.k_geo_bal = self.mod.get_function("kernel_var3d_geostrophic_balance")

    def _build_vertical_corr(self, p_ref_layers: np.ndarray, l_lnp: float):
        p_layers = np.asarray(p_ref_layers[: self.NLAY], dtype=np.float64)
        lnp = np.log(np.maximum(p_layers, 100.0))
        # Coordinate-warped strictly-SPD vertical correlation kernel:
        # Tight length scale near the surface/PBL (p > 920 hPa) prevents nocturnal 2m/10m
        # surface-inversion obs from contaminating 850 hPa, while preserving broad free-tropospheric
        # correlation (~l_lnp) for radiosonde profiles aloft.
        l_sfc = 0.024 if self._is_syn else (0.045 if self._is_3k else 0.08)
        l_free = float(l_lnp)
        # Smooth ramp in pressure from 960 hPa (l_sfc) -> 840 hPa (l_free) so nocturnal surface obs stay in PBL
        w_free = np.clip((96000.0 - p_layers) / (96000.0 - 84000.0), 0.0, 1.0)
        w_free = w_free * w_free * (3.0 - 2.0 * w_free)
        l_prof = l_sfc + (l_free - l_sfc) * w_free
        # Integrate d(xi) = |d(ln p)| / L_mid along the column
        xi = np.zeros(self.NLAY, dtype=np.float64)
        for k in range(1, self.NLAY):
            l_mid = 0.5 * (l_prof[k - 1] + l_prof[k])
            xi[k] = xi[k - 1] + abs(lnp[k] - lnp[k - 1]) / max(l_mid, 1.0e-3)
        dxi = xi[:, None] - xi[None, :]
        cv = np.exp(-0.5 * (dxi ** 2))
        # Ensure strict SPD before symmetric square root
        evals, evecs = np.linalg.eigh(cv)
        evals = np.maximum(evals, 1.0e-6)
        cv_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
        cv_half = 0.5 * (cv_half + cv_half.T)
        self.d_cv_half = cp.asarray(cv_half, dtype=cp.float32)

    def _build_background_std(self):
        """Desroziers-calibrated pressure-based background error stds D^{1/2}."""
        p = np.maximum(self.p_ref_layers, 1000.0)
        is_eu = self._is_syn
        is_3k = self._is_3k
        # Desroziers calibration across profiles:
        uv_base = 1.45 if is_eu else (1.70 if is_3k else 1.85)
        uv_jet = 0.75 if is_eu else (0.70 if is_3k else 0.65)
        sigma_uv = (uv_base + uv_jet * np.exp(-((np.log(p / 25000.0)) / 0.45) ** 2)).astype(np.float32)
        t_base = 0.78 if is_eu else (1.05 if is_3k else 1.30)
        t_pbl = 0.35
        sigma_t = (t_base + t_pbl * np.exp(-((np.minimum(p, 100000.0) - 100000.0) / 10000.0) ** 2)).astype(np.float32)
        rh_w = np.clip((p - 20000.0) / 12000.0, 0.0, 1.0)
        # DA4: Taper RH background std smoothly to 0 in stratosphere (p <= 150 hPa)
        rh_strat = np.clip((p - 15000.0) / 10000.0, 0.0, 1.0)
        sigma_rh = (((0.04 + 0.07 * rh_w) if is_eu else ((0.05 + 0.09 * rh_w) if is_3k else (0.05 + 0.10 * rh_w))) * rh_strat).astype(np.float32)
        self.d_sigma_u = cp.asarray(sigma_uv[:, None], dtype=cp.float32)
        self.d_sigma_v = cp.asarray(sigma_uv[:, None], dtype=cp.float32)
        self.d_sigma_t = cp.asarray(sigma_t[:, None], dtype=cp.float32)
        self.d_sigma_rh = cp.asarray(sigma_rh[:, None], dtype=cp.float32)
        self.sigma_ps = np.float32(80.0 if is_eu else (115.0 if is_3k else 160.0))  # Pa

    def _apply_horiz_half(self, d_in: cp.ndarray, d_tmp: cp.ndarray, nz_eff: int, strides: tuple[int, ...], adjoint: bool, norm_scale: float):
        """
        Applies self-adjoint C_h^{1/2} (forward: strides as given; adjoint: reversed order)
        in-place into `d_in` using `d_tmp` ping-pong buffer.
        """
        seq = tuple(reversed(strides)) if adjoint else strides
        flat_zeros = cp.zeros_like(d_tmp) if False else None  # noqa: F841
        for s in seq:
            for _ in range(self.passes_per_stride):
                self.k_diff_step(
                    self.blocks_2d,
                    self.threads_2d,
                    (d_in, d_tmp, self.d_zs, np.int32(nz_eff), np.int32(s), self.kappa, self.inv_hz_sq),
                )
                cp.copyto(d_in, d_tmp)
        if norm_scale != 1.0:
            d_in *= np.float32(norm_scale)

    def _calibrate_horizontal_norms(self):
        """
        DA2: Computes exact local 2D variance normalization map N_loc(j, i) = 1 / sqrt((S S^T)_{p,p})
        using deterministic periodic-comb probing on GPU so diag(N_loc S S^T N_loc) == 1.000
        uniformly over ocean, plains, steep mountain peaks, AND domain boundaries!
        """
        def _probe_diag_map(strides: tuple[int, ...]) -> cp.ndarray:
            # Auto-select zero-overlap comb period >= 5.2 * sigma_S (squared tail < 1e-4)
            sigma_s = float(np.sqrt(2.0 * self.passes_per_stride * float(self.kappa) * sum(s * s for s in strides)))
            period = max(24, min(int(np.ceil(5.2 * sigma_s)), min(NX, NY)))
            batch_sz = 128
            buf_in = cp.empty((batch_sz, NY_STRIDE, NX_STRIDE), dtype=cp.float32)
            buf_tmp = cp.empty_like(buf_in)
            var_acc = cp.zeros((NY_STRIDE, NX_STRIDE), dtype=cp.float32)

            shifts = [(dy, dx) for dy in range(period) for dx in range(period)]
            for s0 in range(0, len(shifts), batch_sz):
                chunk = shifts[s0 : s0 + batch_sz]
                nb = len(chunk)
                sub_in = buf_in[:nb]
                sub_tmp = buf_tmp[:nb]
                sub_in.fill(0.0)
                for b_idx, (dy, dx) in enumerate(chunk):
                    sub_in[b_idx, HALO + dy : HALO + NY : period, HALO + dx : HALO + NX : period] = 1.0
                self._apply_horiz_half(sub_in.ravel(), sub_tmp.ravel(), nb, strides, adjoint=False, norm_scale=1.0)
                var_acc += cp.sum(sub_in * sub_in, axis=0)

            norm_2d = cp.zeros((NY_STRIDE, NX_STRIDE), dtype=cp.float32)
            inner_var = var_acc[HALO : HALO + NY, HALO : HALO + NX]
            norm_2d[HALO : HALO + NY, HALO : HALO + NX] = cp.float32(1.0) / cp.sqrt(cp.maximum(inner_var, cp.float32(1.0e-6)))
            return norm_2d.ravel()

        self.d_norm_3d = _probe_diag_map(self.strides_3d)
        self.d_norm_2d = _probe_diag_map(self.strides_2d)
        jc, ic = HALO + NY // 2, HALO + NX // 2
        self.norm_3d = float(self.d_norm_3d[jc * NX_STRIDE + ic])
        self.norm_2d = float(self.d_norm_2d[jc * NX_STRIDE + ic])

    def _apply_u_forward(self, v_tuple, x_tuple, scratch_3d, scratch_2d):
        """x = U v = D^{1/2} C_v^{1/2} N_loc S v"""
        vu, vv, vt, vrh, vps = v_tuple
        du, dv, dt, drh, dps = x_tuple
        s3d = (self.NLAY, TOTAL_2D)

        for v_arr, x_arr, sig in (
            (vu, du, self.d_sigma_u),
            (vv, dv, self.d_sigma_v),
            (vt, dt, self.d_sigma_t),
            (vrh, drh, self.d_sigma_rh),
        ):
            cp.copyto(scratch_3d, v_arr)
            self._apply_horiz_half(scratch_3d, x_arr, self.NLAY, self.strides_3d, adjoint=False, norm_scale=1.0)
            scratch_3d.reshape(s3d)[:] *= self.d_norm_3d[None, :]
            self.k_vcorr(self.blocks_2d, self.threads_2d, (scratch_3d, x_arr, self.d_cv_half, np.int32(self.NLAY)))
            x_arr.reshape(s3d)[:] *= sig

        cp.copyto(dps, vps)
        self._apply_horiz_half(dps, scratch_2d, 1, self.strides_2d, adjoint=False, norm_scale=1.0)
        dps *= self.d_norm_2d * self.sigma_ps

    def _apply_u_adjoint(self, x_adj_tuple, v_out_tuple, scratch_3d, scratch_2d):
        """v_out += U^T x_adj = S^T N_loc C_v^{1/2,T} D^{1/2} x_adj"""
        du_a, dv_a, dt_a, drh_a, dps_a = x_adj_tuple
        vu_o, vv_o, vt_o, vrh_o, vps_o = v_out_tuple
        s3d = (self.NLAY, TOTAL_2D)

        for x_arr, v_out, sig in (
            (du_a, vu_o, self.d_sigma_u),
            (dv_a, vv_o, self.d_sigma_v),
            (dt_a, vt_o, self.d_sigma_t),
            (drh_a, vrh_o, self.d_sigma_rh),
        ):
            cp.copyto(scratch_3d, x_arr)
            scratch_3d.reshape(s3d)[:] *= sig
            self.k_vcorr(self.blocks_2d, self.threads_2d, (scratch_3d, x_arr, self.d_cv_half, np.int32(self.NLAY)))
            x_arr.reshape(s3d)[:] *= self.d_norm_3d[None, :]
            self._apply_horiz_half(x_arr, scratch_3d, self.NLAY, self.strides_3d, adjoint=True, norm_scale=1.0)
            v_out += x_arr

        cp.copyto(scratch_2d, dps_a)
        scratch_2d *= self.sigma_ps * self.d_norm_2d
        self._apply_horiz_half(scratch_2d, dps_a, 1, self.strides_2d, adjoint=True, norm_scale=1.0)
        vps_o += scratch_2d

    def _append_radar_pseudo_obs(self, bundle: ObsBundle, dycore, stride_cells: int = 4) -> ObsBundle:
        """
        Extracts thinned column pseudo-RH observations from 2D pan-European radar dBZ
        (moistening where radar >= 18 dBZ, gentle clear-air drying where model has false
        near-saturation cloud over dry radar cells).
        """
        dbz = bundle.radar_dbz_2d
        if dbz is None:
            return bundle

        # Sample interior outside Davies rim
        margin = 12
        js = np.arange(margin, NY - margin, stride_cells)
        is_ = np.arange(margin, NX - margin, stride_cells)
        jj, ii = np.meshgrid(js, is_, indexing="ij")
        dbz_sub = dbz[jj, ii]

        # Extract background pressure & RH at representative 700/800/600 hPa levels
        echo_mask = np.isfinite(dbz_sub) & (dbz_sub >= 18.0)
        clear_mask = np.isfinite(dbz_sub) & (dbz_sub < -5.0)

        new_t, new_s, new_x, new_y, new_p, new_el, new_v, new_e = [], [], [], [], [], [], [], []
        if np.any(echo_mask):
            ej = jj[echo_mask]
            ei = ii[echo_mask]
            edbz = dbz_sub[echo_mask]
            # Read 3D column pressure, theta, qv at sampled echo columns to stay above ground
            # and respect dry capping inversions above shallow showers (e.g. North Sea)
            p_col = (
                dycore.d_pbase.reshape(NZ, NY_STRIDE, NX_STRIDE)[:, HALO + ej, HALO + ei]
                + dycore.d_pprime.reshape(NZ, NY_STRIDE, NX_STRIDE)[:, HALO + ej, HALO + ei]
            ).get()  # [NZ, N]
            th_col = dycore.d_theta.reshape(NZ, NY_STRIDE, NX_STRIDE)[:, HALO + ej, HALO + ei].get()
            qv_col = dycore.d_qv.reshape(NZ, NY_STRIDE, NX_STRIDE)[:, HALO + ej, HALO + ei].get()
            t_col = th_col * ((np.maximum(p_col, 1000.0) / 100000.0) ** 0.285714)
            tc_col = np.clip(t_col - 273.15, -80.0, 55.0)
            es_col = 611.2 * np.exp((17.67 * tc_col) / (tc_col + 243.5))
            qs_col = (0.622 * es_col) / np.maximum(p_col - 0.378 * es_col, 1000.0)
            rh_col = qv_col / np.maximum(qs_col, 1.0e-7)
            ps_sub = p_col[0]

            rh_tgt = np.clip(0.88 + 0.002 * (edbz - 18.0), 0.88, 0.95)
            for p_lvl in (87500.0, 77500.0, 62500.0):
                # Interpolate background RH near p_lvl along each column
                k_near = np.argmin(np.abs(p_col[:-1] - p_lvl), axis=0)
                rh_near = rh_col[k_near, np.arange(len(edbz))]
                # Shallow echoes (18..28 dBZ) stay below dry capping inversions (rh < 0.45);
                # deeper echoes (>= 28 dBZ) or moist columns allow mid-level moistening.
                ok = (ps_sub > (p_lvl + 2500.0)) & ((p_lvl >= 82500.0) | (edbz >= 28.0) | (rh_near >= 0.45))
                if not np.any(ok):
                    continue
                n_ok = int(np.sum(ok))
                new_t.append(np.full(n_ok, OBS_TYPE_RH, dtype=np.int32))
                new_s.append(np.full(n_ok, OBS_SRC_RADAR, dtype=np.int32))
                new_x.append(ei[ok].astype(np.float32))
                new_y.append(ej[ok].astype(np.float32))
                new_p.append(np.full(n_ok, p_lvl, dtype=np.float32))
                new_el.append(np.zeros(n_ok, dtype=np.float32))
                new_v.append(rh_tgt[ok].astype(np.float32))
                new_e.append(np.full(n_ok, 0.18, dtype=np.float32))

        if np.any(clear_mask):
            cj = jj[clear_mask]
            ci = ii[clear_mask]
            zs_clr = self.d_zs.reshape(NY_STRIDE, NX_STRIDE)[HALO + cj, HALO + ci].get()
            # Check model ~750 hPa RH to gently damp saturated false echoes over land
            k_mid = int(np.argmin(np.abs(self.p_ref_layers - 75000.0)))
            p_mid = (
                dycore.d_pbase.reshape(NZ, NY_STRIDE, NX_STRIDE)[k_mid, HALO + cj, HALO + ci]
                + dycore.d_pprime.reshape(NZ, NY_STRIDE, NX_STRIDE)[k_mid, HALO + cj, HALO + ci]
            ).get()
            th_mid = dycore.d_theta.reshape(NZ, NY_STRIDE, NX_STRIDE)[k_mid, HALO + cj, HALO + ci].get()
            qv_mid = dycore.d_qv.reshape(NZ, NY_STRIDE, NX_STRIDE)[k_mid, HALO + cj, HALO + ci].get()
            t_mid = th_mid * ((np.maximum(p_mid, 1000.0) / 100000.0) ** 0.285714)
            tc = np.clip(t_mid - 273.15, -80.0, 55.0)
            es = 611.2 * np.exp((17.67 * tc) / (tc + 243.5))
            qs = (0.622 * es) / np.maximum(p_mid - 0.378 * es, 1000.0)
            rh_bg = qv_mid / np.maximum(qs, 1.0e-7)
            wet_false = (zs_clr > 2.0) & (rh_bg > 0.93)
            if np.any(wet_false):
                n_w = int(np.sum(wet_false))
                new_t.append(np.full(n_w, OBS_TYPE_RH, dtype=np.int32))
                new_s.append(np.full(n_w, OBS_SRC_RADAR, dtype=np.int32))
                new_x.append(ci[wet_false].astype(np.float32))
                new_y.append(cj[wet_false].astype(np.float32))
                new_p.append(p_mid[wet_false].astype(np.float32))
                new_el.append(np.zeros(n_w, dtype=np.float32))
                new_v.append(np.full(n_w, 0.82, dtype=np.float32))
                new_e.append(np.full(n_w, 0.22, dtype=np.float32))

        if not new_t:
            return bundle

        n_rad = int(sum(len(a) for a in new_v))
        merged = ObsBundle(
            obs_type=np.concatenate([bundle.obs_type, *new_t]),
            obs_source=np.concatenate([bundle.obs_source, *new_s]),
            x=np.concatenate([bundle.x, *new_x]),
            y=np.concatenate([bundle.y, *new_y]),
            p_pa=np.concatenate([bundle.p_pa, *new_p]),
            elev_m=np.concatenate([bundle.elev_m, *new_el]),
            val=np.concatenate([bundle.val, *new_v]),
            err=np.concatenate([bundle.err, *new_e]),
            radar_dbz_2d=dbz,
            summary={**bundle.summary, "radar_pseudo_rh_obs": n_rad},
        )
        return merged

    def assimilate(
        self,
        dycore,
        obs_bundle: ObsBundle,
        max_iter: int = 30,
        tol: float = 1.0e-3,
        radar_stride: int = 4,
        d_t2m_bg: Optional[cp.ndarray] = None,
    ) -> dict:
        """
        Runs GPU 3DVar minimization and updates `dycore` state in-place:
          (d_u, d_v, d_theta, d_qv, d_pprime).
        Returns analysis diagnostics (obs counts, initial/final cost, pre/post RMS innovations).
        """
        t0 = time.perf_counter()
        bundle = self._append_radar_pseudo_obs(obs_bundle, dycore, stride_cells=radar_stride)
        n_raw = len(bundle)
        if n_raw == 0:
            print("  [GPU 3DVar] No observations available; keeping background IC.")
            return {"status": "skipped", "n_obs": 0}

        # 1. Upload observations & precompute background innovations d = y - H(xb)
        d_type = cp.asarray(bundle.obs_type, dtype=cp.int32)
        d_x = cp.asarray(bundle.x, dtype=cp.float32)
        d_y = cp.asarray(bundle.y, dtype=cp.float32)
        d_p = cp.asarray(bundle.p_pa, dtype=cp.float32)
        d_el = cp.asarray(bundle.elev_m, dtype=cp.float32)
        d_val = cp.asarray(bundle.val, dtype=cp.float32)
        d_err = cp.asarray(bundle.err, dtype=cp.float32)

        d_i0 = cp.empty(n_raw, dtype=cp.int32)
        d_j0 = cp.empty(n_raw, dtype=cp.int32)
        d_k0 = cp.empty(n_raw, dtype=cp.int32)
        d_fx = cp.empty(n_raw, dtype=cp.float32)
        d_fy = cp.empty(n_raw, dtype=cp.float32)
        d_fz = cp.empty(n_raw, dtype=cp.float32)
        d_innov = cp.empty(n_raw, dtype=cp.float32)

        # Phase 5: Compute background surface-layer inversion offset delta_T2m = T2m_bg - T(k=0)
        # clamped to [-6, +6] K so nocturnal inversions are not spuriously projected into T(k=0).
        d_t2m_offset = None
        t2m_off_ptr = np.uintp(0)
        if d_t2m_bg is not None:
            p0_bg = cp.maximum(dycore.d_pbase[:TOTAL_2D] + dycore.d_pprime[:TOTAL_2D], cp.float32(1000.0))
            t0_bg = dycore.d_theta[:TOTAL_2D] * cp.power(p0_bg / cp.float32(100000.0), cp.float32(0.28571429))
            d_t2m_offset = cp.clip(cp.asarray(d_t2m_bg, dtype=cp.float32).ravel() - t0_bg, cp.float32(-6.0), cp.float32(6.0))
            t2m_off_ptr = d_t2m_offset

        b_obs = ((n_raw + 255) // 256,)
        self.k_prep_obs(
            b_obs,
            (256,),
            (
                np.int32(n_raw),
                d_type, d_x, d_y, d_p, d_el, d_val,
                dycore.d_u, dycore.d_v, dycore.d_theta, dycore.d_qv,
                dycore.d_pbase, dycore.d_pprime, self.d_zs,
                dycore.d_z3d_w, t2m_off_ptr,
                d_i0, d_j0, d_k0, d_fx, d_fy, d_fz, d_innov,
            ),
        )

        # Gross background-check QC rejecting extreme station/elevation mismatches
        gross_lim = cp.where(
            d_type == OBS_TYPE_T, 10.0,
            cp.where(
                (d_type == OBS_TYPE_U) | (d_type == OBS_TYPE_V), 18.0,
                cp.where(d_type == OBS_TYPE_RH, 0.65, 600.0),
            ),
        )
        qc_ok = cp.isfinite(d_innov) & (cp.abs(d_innov) <= gross_lim) & (d_err > 0.0)

        # DA9: Symmetric paired vector-wind (U, V) gross QC so corrupted anemometers
        # never drop U while keeping the paired V (or vice versa)
        if n_raw >= 2:
            is_uv_pair = (
                (d_type[:-1] == OBS_TYPE_U)
                & (d_type[1:] == OBS_TYPE_V)
                & (d_x[:-1] == d_x[1:])
                & (d_y[:-1] == d_y[1:])
                & (d_p[:-1] == d_p[1:])
            )
            vec_bad = is_uv_pair & (
                (~qc_ok[:-1])
                | (~qc_ok[1:])
                | ((d_innov[:-1] ** 2 + d_innov[1:] ** 2) > (20.0 ** 2))
            )
            qc_ok[:-1] &= (~vec_bad)
            qc_ok[1:] &= (~vec_bad)

        n_obs = int(cp.sum(qc_ok))
        if n_obs == 0:
            print("  [GPU 3DVar] All observations rejected by gross QC.")
            return {"status": "qc_empty", "n_obs": 0}

        d_type = d_type[qc_ok]
        d_x_qc, d_y_qc, d_p_qc, d_el_qc, d_val_qc = d_x[qc_ok], d_y[qc_ok], d_p[qc_ok], d_el[qc_ok], d_val[qc_ok]
        d_i0, d_j0, d_k0 = d_i0[qc_ok], d_j0[qc_ok], d_k0[qc_ok]
        d_fx, d_fy, d_fz = d_fx[qc_ok], d_fy[qc_ok], d_fz[qc_ok]
        d_innov = d_innov[qc_ok]
        d_inv_r = cp.float32(1.0) / (d_err[qc_ok] ** 2)
        b_obs = ((n_obs + 255) // 256,)

        # 2. Allocate temporary CG workspace (freed on exit!)
        n3 = self.NLAY * TOTAL_2D

        def _alloc_vec():
            return (
                cp.zeros(n3, dtype=cp.float32),
                cp.zeros(n3, dtype=cp.float32),
                cp.zeros(n3, dtype=cp.float32),
                cp.zeros(n3, dtype=cp.float32),
                cp.zeros(TOTAL_2D, dtype=cp.float32),
            )

        v_sol = _alloc_vec()
        r_cg = _alloc_vec()
        p_cg = _alloc_vec()
        ap_cg = _alloc_vec()
        dx_tmp = _alloc_vec()
        dx_adj = _alloc_vec()
        scratch_3d = cp.zeros(n3, dtype=cp.float32)
        scratch_2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        obs_buf = cp.zeros(n_obs, dtype=cp.float32)

        def _dot(a_tup, b_tup) -> float:
            s = 0.0
            for a, b in zip(a_tup, b_tup):
                s += float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)))
            return s

        def _apply_A(v_in, v_out):
            # v_out = v_in + U^T H^T R^{-1} H U v_in
            self._apply_u_forward(v_in, dx_tmp, scratch_3d, scratch_2d)
            self.k_obs_fwd(
                b_obs, (256,),
                (np.int32(n_obs), d_type, d_i0, d_j0, d_k0, d_fx, d_fy, d_fz,
                 dx_tmp[0], dx_tmp[1], dx_tmp[2], dx_tmp[3], dx_tmp[4], obs_buf),
            )
            obs_buf[:] *= d_inv_r
            for arr in dx_adj:
                arr.fill(0.0)
            self.k_obs_adj(
                b_obs, (256,),
                (np.int32(n_obs), d_type, d_i0, d_j0, d_k0, d_fx, d_fy, d_fz,
                 obs_buf, dx_adj[0], dx_adj[1], dx_adj[2], dx_adj[3], dx_adj[4]),
            )
            for vo, vi in zip(v_out, v_in):
                cp.copyto(vo, vi)
            self._apply_u_adjoint(dx_adj, v_out, scratch_3d, scratch_2d)

        # RHS b = U^T H^T R^{-1} d
        obs_buf[:] = d_innov * d_inv_r
        for arr in dx_adj:
            arr.fill(0.0)
        self.k_obs_adj(
            b_obs, (256,),
            (np.int32(n_obs), d_type, d_i0, d_j0, d_k0, d_fx, d_fy, d_fz,
             obs_buf, dx_adj[0], dx_adj[1], dx_adj[2], dx_adj[3], dx_adj[4]),
        )
        self._apply_u_adjoint(dx_adj, r_cg, scratch_3d, scratch_2d)
        for p_a, r_a in zip(p_cg, r_cg):
            cp.copyto(p_a, r_a)

        jo_init = 0.5 * float(cp.sum(d_innov * d_innov * d_inv_r))
        rr0 = _dot(r_cg, r_cg)
        rr = rr0

        # 3. Conjugate Gradient Solve
        iters_done = 0
        if rr0 > 1.0e-12:
            for it in range(1, max_iter + 1):
                _apply_A(p_cg, ap_cg)
                p_ap = _dot(p_cg, ap_cg)
                if p_ap <= 1.0e-20:
                    break
                alpha = np.float32(rr / p_ap)
                for vs, pc, rc, apc in zip(v_sol, p_cg, r_cg, ap_cg):
                    vs += alpha * pc
                    rc -= alpha * apc
                rr_new = _dot(r_cg, r_cg)
                iters_done = it
                if np.sqrt(rr_new / rr0) < tol:
                    rr = rr_new
                    break
                beta = np.float32(rr_new / rr)
                for pc, rc in zip(p_cg, r_cg):
                    pc *= beta
                    pc += rc
                rr = rr_new

        # 4. Transform optimal v* -> physical dx = U v* and evaluate cost function
        self._apply_u_forward(v_sol, dx_tmp, scratch_3d, scratch_2d)
        self.k_obs_fwd(
            b_obs, (256,),
            (np.int32(n_obs), d_type, d_i0, d_j0, d_k0, d_fx, d_fy, d_fz,
             dx_tmp[0], dx_tmp[1], dx_tmp[2], dx_tmp[3], dx_tmp[4], obs_buf),
        )
        post_innov_lin = d_innov - obs_buf
        jb_final = 0.5 * _dot(v_sol, v_sol)
        jo_final = 0.5 * float(cp.sum(post_innov_lin * post_innov_lin * d_inv_r))
        j_final = jb_final + jo_final

        # 5. Apply tapered 3D increments + incremental moist hydrostatic dp' + constant-z residual geostrophic balance
        use_geo = (self.geo_weight > 0.0 and self.d_lat is not None)
        dp_buf = scratch_3d if use_geo else np.uintp(0)
        self.k_apply_bal(
            self.blocks_2d,
            self.threads_2d,
            (
                dycore.d_u,
                dycore.d_v,
                dycore.d_theta,
                dycore.d_qv,
                dycore.d_pprime,
                dycore.d_pbase,
                dycore.d_thbase,
                dycore.d_z3d_w,
                dx_tmp[0],
                dx_tmp[1],
                dx_tmp[2],
                dx_tmp[3],
                dx_tmp[4],
                dycore.d_davies_weights,
                dp_buf,
            ),
        )
        if use_geo:
            msft_ptr = self.d_msft if self.d_msft is not None else np.uintp(0)
            self.k_geo_bal(
                self.blocks_2d,
                self.threads_2d,
                (
                    dycore.d_u,
                    dycore.d_v,
                    scratch_3d,
                    dx_tmp[0],
                    dx_tmp[1],
                    dycore.d_z3d_w,
                    dycore.d_theta,
                    dycore.d_qv,
                    dycore.d_pbase,
                    dycore.d_pprime,
                    self.d_lat,
                    msft_ptr,
                    dycore.d_davies_weights,
                    np.float32(DX),
                    np.float32(DY),
                    np.float32(self.geo_weight),
                ),
            )
        cp.cuda.Stream.null.synchronize()

        # DA7: Evaluate TRUE post-apply, post-balance observation innovations on updated dycore state
        d_post_innov = cp.empty(n_obs, dtype=cp.float32)
        self.k_prep_obs(
            b_obs,
            (256,),
            (
                np.int32(n_obs),
                d_type, d_x_qc, d_y_qc, d_p_qc, d_el_qc, d_val_qc,
                dycore.d_u, dycore.d_v, dycore.d_theta, dycore.d_qv,
                dycore.d_pbase, dycore.d_pprime, self.d_zs,
                dycore.d_z3d_w, t2m_off_ptr,
                d_i0, d_j0, d_k0, d_fx, d_fy, d_fz, d_post_innov,
            ),
        )
        stats = {}
        for tp, name in ((OBS_TYPE_T, "T_K"), (OBS_TYPE_RH, "RH"), (OBS_TYPE_U, "U_ms"), (OBS_TYPE_V, "V_ms"), (OBS_TYPE_PS, "PS_Pa")):
            m = (d_type == tp) & cp.isfinite(d_post_innov)
            cnt = int(cp.sum(m))
            if cnt > 0:
                rms_pre = float(cp.sqrt(cp.mean(d_innov[m] ** 2)))
                rms_post = float(cp.sqrt(cp.mean(d_post_innov[m] ** 2)))
                stats[name] = (cnt, rms_pre, rms_post)

        # Save tapered surface dT increment [TOTAL_2D] for optional LSM TSK/soil_t[0] coupling
        dt_sfc_2d = cp.zeros((NY_STRIDE, NX_STRIDE), dtype=cp.float32)
        if dycore.d_davies_weights is not None:
            taper_in = cp.maximum(1.0 - dycore.d_davies_weights.reshape(NY, NX), 0.0)
        else:
            taper_in = cp.ones((NY, NX), dtype=cp.float32)
        dt_sfc_2d[HALO : HALO + NY, HALO : HALO + NX] = (
            cp.clip(dx_tmp[2][:TOTAL_2D].reshape(NY_STRIDE, NX_STRIDE)[HALO : HALO + NY, HALO : HALO + NX], -8.0, 8.0)
            * taper_in
        )
        dt_sfc_2d = dt_sfc_2d.ravel()

        # Free temporary 3DVar VRAM cleanly
        del v_sol, r_cg, p_cg, ap_cg, dx_tmp, dx_adj, scratch_3d, scratch_2d, obs_buf
        cp.get_default_memory_pool().free_all_blocks()

        wall_s = time.perf_counter() - t0
        print(
            f"  [GPU 3DVar] {n_obs} obs ({bundle.summary}) | CG iters={iters_done} | "
            f"J: {jo_init:.1f} -> {j_final:.1f} (Jb={jb_final:.1f}, Jo={jo_final:.1f}) | {wall_s:.2f}s"
        )
        for name, (cnt, r0, r1) in stats.items():
            print(f"    -> {name:<5s} (n={cnt:4d}): RMS {r0:.3f} -> {r1:.3f}")

        return {
            "status": "ok",
            "n_obs": n_obs,
            "iters": iters_done,
            "j_init": jo_init,
            "j_final": j_final,
            "jb_final": jb_final,
            "jo_final": jo_final,
            "stats": stats,
            "wall_s": wall_s,
            "summary": bundle.summary,
            "dt_sfc_2d": dt_sfc_2d,
        }

    def verify_adjoint(self, seed: int = 42) -> float:
        """
        Exact dot-product adjoint check:
          <U v, w> vs <v, U^T w>
        Returns relative error (should be < 1e-5 in float32).
        """
        rng = cp.random.RandomState(seed)
        n3 = self.NLAY * TOTAL_2D
        v = tuple(rng.standard_normal(n3, dtype=cp.float32) for _ in range(4)) + (rng.standard_normal(TOTAL_2D, dtype=cp.float32),)
        w = tuple(rng.standard_normal(n3, dtype=cp.float32) for _ in range(4)) + (rng.standard_normal(TOTAL_2D, dtype=cp.float32),)
        uv = tuple(cp.zeros_like(a) for a in v)
        utw = tuple(cp.zeros_like(a) for a in v)
        w_copy = tuple(cp.copy(a) for a in w)
        s3 = cp.zeros(n3, dtype=cp.float32)
        s2 = cp.zeros(TOTAL_2D, dtype=cp.float32)

        self._apply_u_forward(v, uv, s3, s2)
        self._apply_u_adjoint(w_copy, utw, s3, s2)

        lhs = sum(float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64))) for a, b in zip(uv, w))
        rhs = sum(float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64))) for a, b in zip(v, utw))
        rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0e-12)
        del v, w, uv, utw, w_copy, s3, s2
        cp.get_default_memory_pool().free_all_blocks()
        return rel_err
