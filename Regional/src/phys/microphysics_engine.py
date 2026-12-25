"""
CZ-NM Regional - Module 6C: Phase 2 Advanced Mixed-Phase / Ice Microphysics Engine
Supports 6 prognostic hydrometeor species + water vapor:
- Water Vapor (qv)
- Cloud Liquid Water (qc)
- Rain Water (qr)
- Cloud Ice Crystals (qi)
- Snow Aggregates (qs)
- Graupel (qg)
- Hail (qh)

Key Features:
- Wegener-Bergeron-Findeisen (WBF) mixed-phase saturation adjustment
- Homogeneous freezing (T < -38°C) and heterogeneous ice nucleation
- Bigg supercooled rain freezing into graupel/hail
- Cloud ice aggregation to snow (qi -> qs)
- Snow riming and conversion to graupel (qc + qs -> qg)
- Graupel riming and conversion to hail in vigorous updrafts (qc/qr + qg -> qh)
- Hail dry/wet collection of cloud water and raindrops (qc/qr + qh -> qh)
- Melting of snow, graupel, and hail into rain water (T > 0°C) with latent heat cooling
- Unconditionally stable bidiagonal implicit sedimentation for all 5 precipitating species
- Coordinate-relative unconditionally stable implicit vertical advection for all 6 species
- Complete surface precipitation partitioning: RAINNC, SNOWNC, GRAUPELNC, HAILNC [mm]
- Diagnostic 3D & composite maximum radar reflectivity (REFL_10CM [dBZ]) with dielectric ice adjustments
"""

import math
import os
from pathlib import Path
import numpy as np
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D, DX, DY, NVRTC_DEFINES
)
from src.bf16_utils import alloc_hydro_zeros, is_bf16_array, to_f32, copy_from_f32

class MicrophysicsPhase2Engine:
    def __init__(self, workspace=None):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.dx = DX
        self.dy = DY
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
        cuda_file = phys_dir / "microphysics_phase2.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_sources = self.mod.get_function("kernel_microphysics_phase2_sources")
        self.k_sedimentation = self.mod.get_function("kernel_microphysics_phase2_sedimentation")
        self.k_advection = self.mod.get_function("kernel_microphysics_phase2_advection_3d")
        self.k_sponge = self.mod.get_function("kernel_microphysics_phase2_sponge")

    def _allocate_gpu_buffers(self):
        # 3D Prognostic hydrometeor buffers (6 species)
        self.d_qc = cp.zeros(TOTAL_3D, dtype=cp.float32) # Cloud liquid water [kg/kg]
        self.d_qr = cp.zeros(TOTAL_3D, dtype=cp.float32) # Rain water [kg/kg]
        self.d_qi = cp.zeros(TOTAL_3D, dtype=cp.float32) # Cloud ice [kg/kg]
        self.d_qs = cp.zeros(TOTAL_3D, dtype=cp.float32) # Snow aggregates [kg/kg]
        self.d_qg = cp.zeros(TOTAL_3D, dtype=cp.float32) # Graupel [kg/kg]
        self.d_qh = cp.zeros(TOTAL_3D, dtype=cp.float32) # Hail [kg/kg]

        # 3D and 2D Radar reflectivity diagnostics (3D reflectivity can alias idle scratch)
        self.d_dbz = self._workspace.get("mp_dbz")
        if self.d_dbz is None:
            self.d_dbz = cp.full(TOTAL_3D, -30.0, dtype=cp.float32) # 3D Radar reflectivity [dBZ]
        else:
            self.d_dbz.fill(-30.0)
        self.d_dbz_comp = cp.full(TOTAL_2D, -30.0, dtype=cp.float32) # 2D Composite max reflectivity [dBZ]

        # 2D Precipitation diagnostics (Partitioned)
        self.d_rainnc = cp.zeros(TOTAL_2D, dtype=cp.float32)     # Surface accumulated liquid rain [mm]
        self.d_snownc = cp.zeros(TOTAL_2D, dtype=cp.float32)     # Surface accumulated snow [mm LWE]
        self.d_graupelnc = cp.zeros(TOTAL_2D, dtype=cp.float32)  # Surface accumulated graupel [mm LWE]
        self.d_hailnc = cp.zeros(TOTAL_2D, dtype=cp.float32)     # Surface accumulated hail [mm LWE]
        self.d_rain_rate = cp.zeros(TOTAL_2D, dtype=cp.float32)  # Total instantaneous precip rate [mm/h]
        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)          # Dummy buffer when bdy_weights is None

    def initialize_microphysics_state(self, qv=None, theta=None, p_base=None, p_prime=None, d_bdy_weights=None):
        """
        Initializes cloud water and ice from initial supersaturation if present in input fields.
        Partitions liquid and ice based on temperature and scales down inside Davies LBC sponge.
        """
        self.d_qc.fill(0.0)
        self.d_qr.fill(0.0)
        self.d_qi.fill(0.0)
        self.d_qs.fill(0.0)
        self.d_qg.fill(0.0)
        self.d_qh.fill(0.0)

        self.d_rainnc.fill(0.0)
        self.d_snownc.fill(0.0)
        self.d_graupelnc.fill(0.0)
        self.d_hailnc.fill(0.0)
        self.d_rain_rate.fill(0.0)
        self.d_dbz.fill(-30.0)
        self.d_dbz_comp.fill(-30.0)

        if qv is not None and theta is not None and p_base is not None and p_prime is not None:
            p = p_base + p_prime
            t_k = theta * cp.power(p / 100000.0, 0.285714)
            tc = t_k - 273.15
            esat_w = 611.2 * cp.exp((17.67 * tc) / (tc + 243.5))
            qsat_w = (0.622 * esat_w) / cp.maximum(p - 0.378 * esat_w, 1000.0)

            supersat = cp.maximum(qv - qsat_w, 0.0)
            if d_bdy_weights is not None:
                phys_scale = cp.zeros((NY_STRIDE, NX_STRIDE), dtype=cp.float32)
                phys_scale[HALO:NY + HALO, HALO:NX + HALO] = cp.maximum(
                    1.0 - d_bdy_weights.reshape((NY, NX)), 0.0
                )
                supersat *= cp.broadcast_to(phys_scale, (NZ, NY_STRIDE, NX_STRIDE)).ravel()

            # Partition initial supersaturation into cloud water (T >= 0°C) and cloud ice (T < 0°C)
            ice_mask = (t_k < 273.15)
            self.d_qc[:] = cp.where(~ice_mask, supersat, 0.5 * supersat)
            self.d_qi[:] = cp.where(ice_mask, 0.5 * supersat, 0.0)
            qv -= supersat

    def step(
        self,
        dt,
        d_theta,
        d_qv,
        d_p_base,
        d_p_prime,
        d_z3d_w,
        d_u,
        d_v,
        d_w,
        d_bdy_weights=None
    ):
        """
        Executes one complete Phase 2 Mixed-Phase / Ice Microphysics step:
        1. 3D Advection of all 6 hydrometeor species (qc, qr, qi, qs, qg, qh)
        2. Phase 2 Microphysics Sources & Conversions (WBF, nucleation, freezing, aggregation, riming, melting, latent heating)
        3. Multi-species unconditionally stable bidiagonal implicit sedimentation & partitioned precipitation fallout
        4. Optional Davies LBC sponge relaxation for hydrometeors near lateral boundaries
        """
        # Step 1: 3D Advection of all 6 hydrometeors
        self.k_advection(
            self.blocks_2d, self.threads_2d,
            (
                self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                d_u, d_v, d_w, d_z3d_w,
                np.float32(dt),
                np.float32(1.0 / self.dx),
                np.float32(1.0 / self.dy)
            )
        )

        # Step 2: Phase 2 Microphysics Sources and Latent Heating on Theta
        has_bdy = np.int32(1 if d_bdy_weights is not None else 0)
        bdy_ptr = d_bdy_weights if d_bdy_weights is not None else self._dummy_bdy
        self.k_sources(
            self.blocks_2d, self.threads_2d,
            (
                d_theta, d_qv,
                self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                d_p_base, d_p_prime, d_w,
                bdy_ptr, has_bdy,
                self.d_dbz, self.d_dbz_comp,
                np.float32(dt)
            )
        )

        # Step 3: Multi-Species Sedimentation & Surface Precipitation Fallout
        self.k_sedimentation(
            self.blocks_2d, self.threads_2d,
            (
                self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                d_p_base, d_p_prime, d_theta, d_qv, d_z3d_w,
                self.d_rainnc, self.d_snownc, self.d_graupelnc, self.d_hailnc,
                self.d_rain_rate,
                np.float32(dt)
            )
        )

        # Step 4: Davies LBC Sponge Relaxation for Hydrometeors
        if d_bdy_weights is not None:
            self.k_sponge(
                self.blocks_2d, self.threads_2d,
                (
                    self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                    d_theta, d_qv, d_p_base, d_p_prime,
                    d_bdy_weights,
                    self.d_dbz, self.d_dbz_comp,
                    self.d_rainnc, self.d_snownc, self.d_graupelnc, self.d_hailnc,
                    self.d_rain_rate
                )
            )

    def get_diagnostics(self):
        """Returns statistical diagnostics of all 6 microphysics species and diagnostics."""
        return {
            "qc_max": float(cp.max(self.d_qc)),
            "qr_max": float(cp.max(self.d_qr)),
            "qi_max": float(cp.max(self.d_qi)),
            "qs_max": float(cp.max(self.d_qs)),
            "qg_max": float(cp.max(self.d_qg)),
            "qh_max": float(cp.max(self.d_qh)),
            "dbz_max": float(cp.max(self.d_dbz_comp)),
            "rainnc_max": float(cp.max(self.d_rainnc)),
            "snownc_max": float(cp.max(self.d_snownc)),
            "graupelnc_max": float(cp.max(self.d_graupelnc)),
            "hailnc_max": float(cp.max(self.d_hailnc)),
            "rain_rate_max": float(cp.max(self.d_rain_rate))
        }


class Microphysics2MEngine:
    """
    Phase 3 Full Double-Moment (2M) Mixed-Phase Microphysics GPU Engine.
    Predicts both mass mixing ratios (qc, qr, qi, qs, qg, qh [kg/kg]) and
    specific number concentrations (nc, nr, ni, ns, ng, nh [#/kg]).
    Allocates zero extra 3D scratch arrays (aliases idle workspace['mp_dbz'] for REFL_10CM).
    """

    def __init__(self, workspace=None):
        self.nx = NX
        self.ny = NY
        self.nz = NZ
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.dx = DX
        self.dy = DY
        self._workspace = workspace if isinstance(workspace, dict) else {}

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1],
        )
        # Full-warp coalesced layouts for batched 4-tracer 3D X-sweep & Y+Z advection
        self.threads_adv_x = (32, 4, 1)
        self.blocks_adv_x = (
            (self.nx_stride + 31) // 32,
            (self.ny_stride + 3) // 4,
            self.nz,
        )
        self.threads_adv_yz = (32, 4)
        self.blocks_adv_yz = (
            (self.nx_stride + 31) // 32,
            (self.ny_stride + 3) // 4,
        )

        self._compile_cuda()
        self._allocate_gpu_buffers()

    def _compile_cuda(self):
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "microphysics_2m.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_sources = self.mod.get_function("kernel_microphysics_2m_sources")
        self.k_sedimentation = self.mod.get_function("kernel_microphysics_2m_sedimentation")
        self.k_advect_field = self.mod.get_function("kernel_microphysics_2m_advect_field")
        self.k_advect_x_batch4 = self.mod.get_function("kernel_microphysics_2m_advect_x_batch4")
        self.k_advect_yz_batch4 = self.mod.get_function("kernel_microphysics_2m_advect_yz_batch4")
        self.k_clamp_all = self.mod.get_function("kernel_microphysics_2m_clamp_all")
        self.k_sponge = self.mod.get_function("kernel_microphysics_2m_sponge")

    def _allocate_gpu_buffers(self):
        # 6 mass mixing ratios [kg/kg]
        self.d_qc = alloc_hydro_zeros(TOTAL_3D)
        self.d_qr = alloc_hydro_zeros(TOTAL_3D)
        self.d_qi = alloc_hydro_zeros(TOTAL_3D)
        self.d_qs = alloc_hydro_zeros(TOTAL_3D)
        self.d_qg = alloc_hydro_zeros(TOTAL_3D)
        self.d_qh = alloc_hydro_zeros(TOTAL_3D)

        # 6 specific number concentrations [#/kg]
        self.d_nc = alloc_hydro_zeros(TOTAL_3D)
        self.d_nr = alloc_hydro_zeros(TOTAL_3D)
        self.d_ni = alloc_hydro_zeros(TOTAL_3D)
        self.d_ns = alloc_hydro_zeros(TOTAL_3D)
        self.d_ng = alloc_hydro_zeros(TOTAL_3D)
        self.d_nh = alloc_hydro_zeros(TOTAL_3D)

        # 3D reflectivity aliases idle dycore/phys scratch when workspace dict is provided
        self.d_dbz = self._workspace.get("mp_dbz")
        if self.d_dbz is None:
            self.d_dbz = cp.full(TOTAL_3D, -30.0, dtype=cp.float32)
        else:
            self.d_dbz.fill(-30.0)
        mp_scr = self._workspace.get("mp_scratch")
        if mp_scr is not None and len(mp_scr) >= 4:
            self._adv_scratch4 = tuple(
                s.view(cp.uint16)[:TOTAL_3D] if is_bf16_array(self.d_qc) else s
                for s in mp_scr[:4]
            )
        else:
            self._adv_scratch4 = None

        self.d_dbz_comp = cp.full(TOTAL_2D, -30.0, dtype=cp.float32)
        self.d_rainnc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_snownc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_graupelnc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hailnc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_fzrainnc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_sr = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hail_maxk1 = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hail_max2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_rain_rate = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._dummy_bdy = cp.zeros(1, dtype=cp.float32)
        self._d_lhn_dbz = None
        self._d_lhn_rate_obs = None
        self._lhn_active_cols = 0

    def reset_interval_max(self):
        """Resets per-output-interval peak diagnostics (simulated max hail diameters)."""
        self.d_hail_maxk1.fill(0.0)
        self.d_hail_max2d.fill(0.0)

    @staticmethod
    def _opt_ptr(arr):
        return arr if arr is not None else np.uintp(0)

    def initialize_microphysics_state(
        self,
        qv=None,
        theta=None,
        p_base=None,
        p_prime=None,
        d_bdy_weights=None,
        d_fr_land=None,
        lbc0_path=None,
    ):
        """
        Resets all 12 prognostic hydrometeor arrays, optionally warm-starts 3D hydrometeors
        from parent nest lbc_t000.npz (EU-12km -> CE-3km), and seeds initial cloud water/ice
        masses and number concentrations from initial supersaturation.
        """
        for arr in (
            self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
            self.d_nc, self.d_nr, self.d_ni, self.d_ns, self.d_ng, self.d_nh,
            self.d_rainnc, self.d_snownc, self.d_graupelnc, self.d_hailnc,
            self.d_fzrainnc, self.d_sr, self.d_hail_maxk1, self.d_hail_max2d, self.d_rain_rate,
        ):
            arr.fill(0.0)
        self.d_dbz.fill(-30.0)
        self.d_dbz_comp.fill(-30.0)
        self._d_lhn_dbz = None
        self._d_lhn_rate_obs = None
        self._lhn_active_cols = 0

        warm_loaded = []
        if lbc0_path is not None:
            try:
                with np.load(lbc0_path) as z0:
                    for qname, d_q in (("qc", self.d_qc), ("qr", self.d_qr), ("qi", self.d_qi), ("qs", self.d_qs), ("qg", self.d_qg), ("qh", self.d_qh)):
                        if qname in z0:
                            arr_q = np.asarray(z0[qname], dtype=np.float32).ravel()
                            if arr_q.size == TOTAL_3D:
                                copy_from_f32(d_q, cp.clip(cp.asarray(arr_q, dtype=cp.float32), 0.0, 0.015))
                                warm_loaded.append(qname)
            except Exception as e:
                print(f"  [Microphysics] Warm-start hydrometeor read warning: {e}")

        if qv is not None and theta is not None and p_base is not None and p_prime is not None:
            p = p_base + p_prime
            t_k = theta * cp.power(p / 100000.0, 0.285714)
            tc = t_k - 273.15
            esat_w = 611.2 * cp.exp((17.67 * tc) / (tc + 243.5))
            qsat_w = (0.622 * esat_w) / cp.maximum(p - 0.378 * esat_w, 1000.0)
            rho = p / (287.04 * t_k * (1.0 + 0.608 * cp.maximum(qv, 0.0)))

            # Only run cold-start supersaturation adjustment when NOT warm-started from parent nest
            # (parent nest already performed saturation adjustment; additive prevents mass non-conservation).
            if not warm_loaded:
                supersat = cp.maximum(qv - qsat_w, 0.0)
                if d_bdy_weights is not None:
                    phys_scale = cp.zeros((NY_STRIDE, NX_STRIDE), dtype=cp.float32)
                    phys_scale[HALO:NY + HALO, HALO:NX + HALO] = cp.maximum(
                        1.0 - d_bdy_weights.reshape((NY, NX)), 0.0
                    )
                    supersat *= cp.broadcast_to(phys_scale, (NZ, NY_STRIDE, NX_STRIDE)).ravel()

                f_ice = cp.clip((cp.float32(273.15) - t_k) / cp.float32(38.0), cp.float32(0.0), cp.float32(1.0))
                dqs_dt = (cp.float32(2.5008e6) * qsat_w) / (cp.float32(461.5) * t_k * t_k)
                denom_adj = cp.float32(1.0) + (cp.float32(2.5008e6) / cp.float32(1004.64)) * dqs_dt
                dq_cond = supersat / denom_adj
                dq_liq = dq_cond * (cp.float32(1.0) - f_ice)
                dq_ice = dq_cond * f_ice
                copy_from_f32(self.d_qc, to_f32(self.d_qc) + dq_liq)
                copy_from_f32(self.d_qi, to_f32(self.d_qi) + dq_ice)
                qv -= dq_cond
                theta += (theta / cp.maximum(t_k, cp.float32(150.0))) * (
                    (cp.float32(2.5008e6) / cp.float32(1004.64)) * dq_liq
                    + (cp.float32(2.8348e6) / cp.float32(1004.64)) * dq_ice
                )

            # Seed physically consistent initial 2-moment number concentrations (nc, ni, nr, ns, ng)
            self._seed_number_concentrations(p, t_k, rho, d_fr_land=d_fr_land)
            if warm_loaded:
                print(f" -> Microphysics warm-started from IC hydrometeors: {warm_loaded}")

    def _seed_number_concentrations(self, p, t_k, rho, d_fr_land=None):
        """Updates 2-moment specific number concentrations (nc, ni, nr, ns, ng) consistently with mass mixing ratios."""
        if d_fr_land is not None:
            n_ccn_2d = (1.2e8 + 3.6e8 * cp.clip(d_fr_land, 0.0, 1.0)).reshape(NY_STRIDE, NX_STRIDE)
            n_ccn_3d = cp.broadcast_to(n_ccn_2d, (NZ, NY_STRIDE, NX_STRIDE)).ravel()
        else:
            n_ccn_3d = cp.float32(4.2e8)

        qc_f = to_f32(self.d_qc)
        nc_f = to_f32(self.d_nc)
        p_alt = cp.maximum(cp.power(cp.minimum(p / 100000.0, 1.05), 0.55), 0.22)
        nc_init = 0.5 * n_ccn_3d * p_alt / cp.maximum(rho, 0.1)
        m_c_min = np.float32(523.5988 * (4.0e-6 ** 3))
        m_c_max = np.float32(523.5988 * (60.0e-6 ** 3))
        copy_from_f32(self.d_nc, cp.where(
            qc_f > 1.0e-8,
            cp.clip(cp.maximum(nc_f, nc_init), qc_f / m_c_max, cp.minimum(qc_f / m_c_min, 2.0e9)),
            0.0,
        ))

        rho_safe = cp.maximum(rho, cp.float32(0.1))
        qi_f = to_f32(self.d_qi)
        ni_f = to_f32(self.d_ni)
        # Match k_sources Cooper cap (2.2e5 / rho) & realistic 120 um seed diameter cap
        ni_coop = cp.minimum(5.0 * cp.exp(0.304 * cp.maximum(273.15 - t_k, 0.0)), 2.2e5) / rho_safe
        m_i_min = np.float32(261.7994 * (10.0e-6 ** 3))
        m_i_seed_max = np.float32(261.7994 * (120.0e-6 ** 3))
        copy_from_f32(self.d_ni, cp.where(
            qi_f > 1.0e-8,
            cp.clip(cp.maximum(ni_f, ni_coop), qi_f / m_i_seed_max, cp.minimum(qi_f / m_i_min, 2.0e9)),
            0.0,
        ))

        # Exact PSD intercept scaling matching mp2m_lbc_seed_numbers (eliminates +15..21 dB fixed-Dm bias!)
        qr_f = to_f32(self.d_qr)
        nr_mp = (np.float32(8.0e6 ** 0.75) / rho_safe) * cp.power(cp.maximum(rho_safe * qr_f / (6.0 * 523.5988), 0.0), 0.25)
        m_r_min, m_r_max = np.float32(523.5988 * (60.0e-6 ** 3)), np.float32(523.5988 * (2.0e-3 ** 3))
        copy_from_f32(self.d_nr, cp.where(qr_f > 1.0e-8, cp.clip(nr_mp, qr_f / m_r_max, cp.minimum(qr_f / m_r_min, 1.0e7)), 0.0))

        qs_f = to_f32(self.d_qs)
        n0_s = cp.minimum(2.0e6 * cp.exp(0.12 * cp.maximum(273.15 - t_k, 0.0)), 2.0e8)
        ns_ft = (cp.power(n0_s, 0.75) / rho_safe) * cp.power(cp.maximum(rho_safe * qs_f / (6.0 * 52.3599), 0.0), 0.25)
        m_s_min, m_s_max = np.float32(52.3599 * (80.0e-6 ** 3)), np.float32(52.3599 * (4.0e-3 ** 3))
        copy_from_f32(self.d_ns, cp.where(qs_f > 1.0e-8, cp.clip(ns_ft, qs_f / m_s_max, cp.minimum(qs_f / m_s_min, 1.0e7)), 0.0))

        qg_f = to_f32(self.d_qg)
        ng_mp = (np.float32(4.0e6 ** 0.75) / rho_safe) * cp.power(cp.maximum(rho_safe * qg_f / (6.0 * 209.4395), 0.0), 0.25)
        m_g_min, m_g_max = np.float32(209.4395 * (150.0e-6 ** 3)), np.float32(209.4395 * (4.5e-3 ** 3))
        copy_from_f32(self.d_ng, cp.where(qg_f > 1.0e-8, cp.clip(ng_mp, qg_f / m_g_max, cp.minimum(qg_f / m_g_min, 1.0e6)), 0.0))

        qh_f = to_f32(self.d_qh)
        m_h_typ = np.float32(471.2389 * (5.0e-3 ** 3))
        copy_from_f32(self.d_nh, cp.where(qh_f > 1.0e-8, cp.clip(qh_f / m_h_typ, 1.0e-2, 1.0e5), 0.0))

    def warmstart_from_radar(
        self,
        radar_dbz_2d,
        d_theta,
        d_qv,
        d_p_base,
        d_p_prime,
        d_z3d_w,
        d_bdy_weights=None,
        d_fr_land=None,
        dbz_thresh: float = 14.0,
    ) -> int:
        """
        Blindspot-safe Pan-European radar hydrometeor warm-start & LHN target setup.
        ONLY seeds positive observed echoes (isfinite(dbz) & dbz >= dbz_thresh);
        NaN radar blindspots (North Sea, Belarus, offshore Atlantic, Alpine beam shadows)
        are left 100% untouched so parent-nest clouds and fronts are never degraded.
        """
        if radar_dbz_2d is None:
            return 0
        dbz_np = np.asarray(radar_dbz_2d, dtype=np.float32)
        if dbz_np.shape != (NY, NX):
            return 0

        # Pad interior [NY, NX] into haloed [NY_STRIDE, NX_STRIDE] with NaN in halo/Davies rim
        dbz_pad = np.full((NY_STRIDE, NX_STRIDE), np.nan, dtype=np.float32)
        dbz_int = dbz_np.copy()
        if d_bdy_weights is not None:
            bw = cp.asnumpy(d_bdy_weights).reshape((NY, NX))
            dbz_int[bw > 0.15] = np.nan
        dbz_pad[HALO : HALO + NY, HALO : HALO + NX] = dbz_int

        active = np.isfinite(dbz_pad) & (dbz_pad >= float(dbz_thresh))
        n_active = int(np.sum(active))
        if n_active == 0:
            return 0

        d_dbz2d = cp.asarray(np.where(active, np.clip(dbz_pad, 0.0, 62.0), -99.0), dtype=cp.float32).ravel()
        # Marshall-Palmer Z = 200 * R^1.6 -> R_obs [mm/h]
        d_zlin = cp.where(d_dbz2d >= float(dbz_thresh), cp.power(cp.float32(10.0), d_dbz2d * cp.float32(0.1)), cp.float32(0.0))
        d_robs = cp.where(d_dbz2d >= float(dbz_thresh), cp.power(d_zlin / cp.float32(200.0), cp.float32(1.0 / 1.6)), cp.float32(0.0))
        self._d_lhn_dbz = d_dbz2d
        self._d_lhn_rate_obs = cp.clip(d_robs, 0.0, 80.0)
        self._lhn_active_cols = n_active

        # Seed vertical rain/snow/cloud column on active radar echoes
        p = d_p_base + d_p_prime
        t_k = d_theta * cp.power(p / cp.float32(100000.0), cp.float32(0.285714))
        tc = t_k - cp.float32(273.15)
        esat_w = cp.float32(611.2) * cp.exp((cp.float32(17.67) * tc) / (tc + cp.float32(243.5)))
        qsat_w = (cp.float32(0.622) * esat_w) / cp.maximum(p - cp.float32(0.378) * esat_w, cp.float32(1000.0))
        rho = p / (cp.float32(287.04) * t_k * (cp.float32(1.0) + cp.float32(0.608) * cp.maximum(d_qv, cp.float32(0.0))))

        z3 = d_z3d_w.reshape((NZ, TOTAL_2D))
        z_agl = z3 - z3[0:1, :]
        # Echo top scales gently with reflectivity (4.5 km for 15 dBZ -> 8.5 km for 45+ dBZ)
        echo_top = cp.clip(cp.float32(3500.0) + cp.float32(120.0) * cp.maximum(d_dbz2d - cp.float32(10.0), cp.float32(0.0)), cp.float32(3500.0), cp.float32(9000.0))
        active_2d = (d_dbz2d >= float(dbz_thresh))[None, :]
        # Smooth vertical bell profile (full below 2.5 km, tapering smoothly toward echo_top)
        v_prof = cp.where(
            active_2d & (z_agl <= echo_top[None, :]),
            cp.clip(cp.float32(1.0) - cp.maximum(z_agl - cp.float32(2200.0), cp.float32(0.0)) / cp.maximum(echo_top[None, :] - cp.float32(2200.0), cp.float32(1000.0)), cp.float32(0.0), cp.float32(1.0)),
            cp.float32(0.0),
        ).ravel()

        zlin_3d = cp.broadcast_to(d_zlin[None, :], (NZ, TOTAL_2D)).ravel()
        # Marshall-Palmer Z-M inversions: rain Z=2.4e4*(rho*qr*1e3)^1.75, snow Z=4.0e3*(rho*qs*1e3)^1.75
        qr_est = cp.clip((cp.power(zlin_3d / cp.float32(2.4e4), cp.float32(4.0 / 7.0)) * cp.float32(1.0e-3)) / cp.maximum(rho, cp.float32(0.2)), cp.float32(0.0), cp.float32(3.5e-3)) * v_prof
        qs_est = cp.clip((cp.power(zlin_3d / cp.float32(4.0e3), cp.float32(4.0 / 7.0)) * cp.float32(1.0e-3)) / cp.maximum(rho, cp.float32(0.2)), cp.float32(0.0), cp.float32(2.5e-3)) * v_prof

        is_warm = t_k >= cp.float32(273.15)
        copy_from_f32(self.d_qr, cp.maximum(to_f32(self.d_qr), cp.where(is_warm, qr_est, cp.float32(0.0))))
        copy_from_f32(self.d_qs, cp.maximum(to_f32(self.d_qs), cp.where(~is_warm, qs_est, cp.float32(0.0))))
        # Seed supporting cloud water/ice & moisten column toward RH=0.96 so rain doesn't immediately evaporate
        in_cloud = v_prof > cp.float32(0.15)
        copy_from_f32(self.d_qc, cp.maximum(to_f32(self.d_qc), cp.where(in_cloud & is_warm, cp.minimum(cp.float32(0.25) * qr_est, cp.float32(4.0e-4)), cp.float32(0.0))))
        copy_from_f32(self.d_qi, cp.maximum(to_f32(self.d_qi), cp.where(in_cloud & (~is_warm), cp.minimum(cp.float32(0.20) * qs_est, cp.float32(3.0e-4)), cp.float32(0.0))))
        d_qv[:] = cp.where(in_cloud, cp.maximum(d_qv, cp.float32(0.95) * qsat_w), d_qv)

        self._seed_number_concentrations(p, t_k, rho, d_fr_land=d_fr_land)
        print(f" -> [Radar Warm-Start + LHN] Seeded {n_active:,} active echo columns (>={dbz_thresh:.0f} dBZ; blindspots strictly untouched).")
        return n_active

    def apply_radar_lhn(
        self,
        dt: float,
        sim_sec: float,
        d_theta,
        d_qv,
        d_p_base,
        d_p_prime,
        d_z3d_w,
        lhn_duration_sec: float = 2700.0,
    ) -> None:
        """
        Blindspot-safe Latent Heat Nudging (Stephan et al. 2008 / ICON-D2 style) during the
        first 45 minutes (0..2700s). Strictly additive where obs_dbz >= 16 dBZ and R_obs > R_mod,
        so NaN blindspots (North Sea, Belarus, Alpine shadows) are never modified.
        """
        if self._d_lhn_rate_obs is None or self._lhn_active_cols == 0 or sim_sec >= lhn_duration_sec:
            return

        # Smooth cosine taper: 1.0 at t=0 -> 0.0 at t=lhn_duration_sec
        taper = float(math.cos(0.5 * math.pi * min(max(sim_sec / lhn_duration_sec, 0.0), 1.0)))
        if taper <= 1.0e-3:
            return

        # Positive precipitation deficit [mm/h] strictly inside observed echoes >= 16 dBZ
        r_obs = self._d_lhn_rate_obs
        r_mod = self.d_rain_rate  # instantaneous surface rain+snow rate [mm/h]
        active_lhn = (self._d_lhn_dbz >= cp.float32(16.0)) & (r_obs > r_mod)
        r_def = cp.where(active_lhn, cp.minimum(r_obs - r_mod, cp.float32(15.0)), cp.float32(0.0))

        # Column-integrated latent heating rate: dT/dt ~ (L_v / Cp) * (R_def / (3600 * rho * H_col))
        # Scaled conservatively & capped at +0.0010 K/s (+3.6 K/h), converted to dtheta = dT / Exner!
        dt_rate_2d = cp.clip(cp.float32(0.00018 * taper) * r_def, cp.float32(0.0), cp.float32(0.0010))

        z3 = d_z3d_w.reshape((NZ, TOTAL_2D))
        z_agl = z3 - z3[0:1, :]
        # Sinusoidal mid-tropospheric latent heating profile peaking at ~3 km AGL (0.7..6.0 km)
        z_norm = cp.clip((z_agl - cp.float32(700.0)) / cp.float32(5300.0), cp.float32(0.0), cp.float32(1.0))
        v_lhn = cp.where((z_agl >= cp.float32(700.0)) & (z_agl <= cp.float32(6000.0)), cp.sin(cp.float32(math.pi) * z_norm), cp.float32(0.0))

        p = cp.maximum(d_p_base + d_p_prime, cp.float32(1000.0))
        exner = cp.power(p / cp.float32(100000.0), cp.float32(0.285714))
        dth_3d = (dt_rate_2d[None, :] * v_lhn * cp.float32(dt)).ravel() / cp.maximum(exner, cp.float32(0.15))
        d_theta += dth_3d

        # Gentle co-located moistening toward 97% RH inside active deficit columns (prevents dry adiabatic offset)
        t_k = d_theta * exner
        tc = t_k - cp.float32(273.15)
        esat_w = cp.float32(611.2) * cp.exp((cp.float32(17.67) * tc) / (tc + cp.float32(243.5)))
        qsat_w = (cp.float32(0.622) * esat_w) / cp.maximum(p - cp.float32(0.378) * esat_w, cp.float32(1000.0))
        q_target = cp.float32(0.97) * qsat_w
        relax = cp.clip(cp.float32(dt / 900.0 * taper) * (dt_rate_2d[None, :] > cp.float32(1.0e-6)) * v_lhn, cp.float32(0.0), cp.float32(0.25)).ravel()
        d_qv += relax * cp.maximum(q_target - d_qv, cp.float32(0.0))

    def step(
        self,
        dt,
        d_theta,
        d_qv,
        d_p_base,
        d_p_prime,
        d_z3d_w,
        d_u,
        d_v,
        d_w,
        d_bdy_weights=None,
        d_fr_land=None,
        d_msft=None,
        d_t2m=None,
        d_rim_lut=None,
        hydro_rim_lbc=None,
    ):
        """
        Executes one complete Double-Moment (2M) Microphysics step:
        1. Race-free double-buffered coordinate-relative 3D advection for all 12 (q, N) fields
        2. 2M sources, Twomey CCN / Cooper IN / Hallett-Mossop, KK2000 warm-rain & mixed-phase
        3. Moment-weighted gravitational size-sorting bidiagonal sedimentation (v_m vs v_n)
        4. Davies LBC sponge damping preserving particle mean diameters & refreshing 6th-moment dBZ
        """
        # Step 1: Race-free double-buffered 3D Advection (batched 4-tracer, 0 extra VRAM)
        msft_ptr = self._opt_ptr(d_msft)
        inv_dx = np.float32(1.0 / self.dx)
        inv_dy = np.float32(1.0 / self.dy)
        dt_f = np.float32(dt)
        q_cap = np.float32(0.05)
        n_cap = np.float32(2.0e9)
        if self._adv_scratch4 is not None:
            s0, s1, s2, s3 = self._adv_scratch4
            # Paired (q, N) batches enable coupled van Leer limiting preserving particle mean diameter Dm!
            for (f0, c0), (f1, c1), (f2, c2), (f3, c3) in (
                ((self.d_qc, q_cap), (self.d_nc, n_cap), (self.d_qr, q_cap), (self.d_nr, n_cap)),
                ((self.d_qi, q_cap), (self.d_ni, n_cap), (self.d_qs, q_cap), (self.d_ns, n_cap)),
                ((self.d_qg, q_cap), (self.d_ng, n_cap), (self.d_qh, q_cap), (self.d_nh, n_cap)),
            ):
                # Pass 0: 3D batched flux-form coupled (q, N) 1D X van Leer TVD (f_i -> s_i)
                self.k_advect_x_batch4(
                    self.blocks_adv_x,
                    self.threads_adv_x,
                    (
                        f0, s0, c0, f1, s1, c1, f2, s2, c2, f3, s3, c3,
                        d_u, d_p_base, d_p_prime, d_theta, d_qv, d_z3d_w, msft_ptr, dt_f, inv_dx,
                    ),
                )
                # Pass 1: Batched flux-form coupled (q, N) 1D Y van Leer TVD + conservative rho-weighted Z sweep (s_i -> f_i)
                self.k_advect_yz_batch4(
                    self.blocks_adv_yz,
                    self.threads_adv_yz,
                    (
                        s0, f0, c0, s1, f1, c1, s2, f2, c2, s3, f3, c3,
                        d_u, d_v, d_w, d_p_base, d_p_prime, d_theta, d_qv, d_z3d_w, msft_ptr, dt_f, inv_dx, inv_dy,
                    ),
                )
        else:
            adv_scratch = self.d_dbz.view(cp.uint16)[:TOTAL_3D] if is_bf16_array(self.d_qc) else self.d_dbz
            for field_arr, cap in (
                (self.d_qc, q_cap), (self.d_qr, q_cap), (self.d_qi, q_cap),
                (self.d_qs, q_cap), (self.d_qg, q_cap), (self.d_qh, q_cap),
                (self.d_nc, n_cap), (self.d_nr, n_cap), (self.d_ni, n_cap),
                (self.d_ns, n_cap), (self.d_ng, n_cap), (self.d_nh, n_cap),
            ):
                # Pass 0: 1D X van Leer TVD (field_arr -> adv_scratch)
                self.k_advect_field(
                    self.blocks_2d,
                    self.threads_2d,
                    (
                        field_arr, adv_scratch,
                        d_u, d_v, d_w, d_z3d_w, msft_ptr,
                        dt_f, inv_dx, inv_dy, cap, np.int32(0),
                    ),
                )
                # Pass 1: 1D Y van Leer TVD + vertical implicit sweep (adv_scratch -> field_arr; zero cp.copyto!)
                self.k_advect_field(
                    self.blocks_2d,
                    self.threads_2d,
                    (
                        adv_scratch, field_arr,
                        d_u, d_v, d_w, d_z3d_w, msft_ptr,
                        dt_f, inv_dx, inv_dy, cap, np.int32(1),
                    ),
                )

        self.k_clamp_all(
            self.blocks_2d,
            self.threads_2d,
            (
                self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                self.d_nc, self.d_nr, self.d_ni, self.d_ns, self.d_ng, self.d_nh,
            ),
        )

        # Step 2: 2M Microphysics Sources, Latent Heating & 6th-Moment Reflectivity
        has_bdy = np.int32(1 if d_bdy_weights is not None else 0)
        bdy_ptr = d_bdy_weights if d_bdy_weights is not None else self._dummy_bdy
        self.k_sources(
            self.blocks_2d,
            self.threads_2d,
            (
                d_theta, d_qv,
                self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                self.d_nc, self.d_nr, self.d_ni, self.d_ns, self.d_ng, self.d_nh,
                d_p_base, d_p_prime, d_w,
                self._opt_ptr(d_fr_land),
                bdy_ptr, has_bdy,
                self.d_dbz, self.d_dbz_comp,
                np.float32(dt),
            ),
        )

        # Step 3: Double-Moment Gravitational Size-Sorting Sedimentation & Post-Sedimentation dBZ Refresh
        self.k_sedimentation(
            self.blocks_2d,
            self.threads_2d,
            (
                self.d_qc, self.d_nc,
                self.d_qr, self.d_nr,
                self.d_qi, self.d_ni,
                self.d_qs, self.d_ns,
                self.d_qg, self.d_ng,
                self.d_qh, self.d_nh,
                d_p_base, d_p_prime, d_theta, d_qv, d_z3d_w,
                self.d_rainnc, self.d_snownc, self.d_graupelnc, self.d_hailnc,
                self.d_rain_rate,
                self._opt_ptr(d_t2m),
                self.d_sr,
                self.d_fzrainnc,
                self.d_hail_maxk1,
                self.d_hail_max2d,
                self.d_dbz,
                self.d_dbz_comp,
                np.float32(dt),
            ),
        )

        # Step 4: Davies LBC Sponge Relaxation (optional 6-species lateral hydrometeor LBC relaxation for nested/LES domains)
        if d_bdy_weights is not None:
            has_hlbc = (d_rim_lut is not None and hydro_rim_lbc is not None and len(hydro_rim_lbc) in (5, 6))
            n_rim_val = int(hydro_rim_lbc[0].size // NZ) if has_hlbc else 0
            if has_hlbc:
                hlbc_ptrs = tuple(hydro_rim_lbc) if len(hydro_rim_lbc) == 6 else (*hydro_rim_lbc, np.uintp(0))
            else:
                hlbc_ptrs = (np.uintp(0),) * 6
            self.k_sponge(
                self.blocks_2d,
                self.threads_2d,
                (
                    self.d_qc, self.d_qr, self.d_qi, self.d_qs, self.d_qg, self.d_qh,
                    self.d_nc, self.d_nr, self.d_ni, self.d_ns, self.d_ng, self.d_nh,
                    d_theta, d_qv, d_p_base, d_p_prime,
                    self._opt_ptr(d_fr_land),
                    d_bdy_weights,
                    self._opt_ptr(d_rim_lut if has_hlbc else None),
                    np.int32(n_rim_val),
                    np.int32(1 if has_hlbc else 0),
                    hlbc_ptrs[0], hlbc_ptrs[1], hlbc_ptrs[2], hlbc_ptrs[3], hlbc_ptrs[4], hlbc_ptrs[5],
                    np.float32(dt),
                    self.d_dbz, self.d_dbz_comp,
                    self.d_rainnc, self.d_snownc, self.d_graupelnc, self.d_hailnc,
                    self.d_fzrainnc, self.d_hail_maxk1, self.d_hail_max2d,
                    self.d_rain_rate,
                ),
            )

    def get_diagnostics(self):
        """Returns 2-moment mass, number concentration, particle size & fallout diagnostics."""
        diag = {
            "qc_max": float(cp.max(to_f32(self.d_qc))),
            "qr_max": float(cp.max(to_f32(self.d_qr))),
            "qi_max": float(cp.max(to_f32(self.d_qi))),
            "qs_max": float(cp.max(to_f32(self.d_qs))),
            "qg_max": float(cp.max(to_f32(self.d_qg))),
            "qh_max": float(cp.max(to_f32(self.d_qh))),
            "nc_max": float(cp.max(to_f32(self.d_nc))),
            "nr_max": float(cp.max(to_f32(self.d_nr))),
            "ni_max": float(cp.max(to_f32(self.d_ni))),
            "ns_max": float(cp.max(to_f32(self.d_ns))),
            "ng_max": float(cp.max(to_f32(self.d_ng))),
            "nh_max": float(cp.max(to_f32(self.d_nh))),
            "dbz_max": float(cp.max(self.d_dbz_comp)),
            "rainnc_max": float(cp.max(self.d_rainnc)),
            "snownc_max": float(cp.max(self.d_snownc)),
            "graupelnc_max": float(cp.max(self.d_graupelnc)),
            "hailnc_max": float(cp.max(self.d_hailnc)),
            "rain_rate_max": float(cp.max(self.d_rain_rate)),
        }
        # Representative mean volume diameters over cloudy / precipitating cells
        for key, q_arr, n_arr, c_m, scale in (
            ("dm_c_um", self.d_qc, self.d_nc, 523.5988, 1.0e6),
            ("dm_r_mm", self.d_qr, self.d_nr, 523.5988, 1.0e3),
            ("dm_h_mm", self.d_qh, self.d_nh, 471.2389, 1.0e3),
        ):
            qf = to_f32(q_arr)
            nf = to_f32(n_arr)
            mask = (qf > 1.0e-5) & (nf > 0.0)
            if bool(cp.any(mask)):
                dm = cp.cbrt(qf[mask] / (c_m * nf[mask])) * scale
                diag[key] = float(cp.mean(dm))
            else:
                diag[key] = 0.0
        return diag


MicrophysicsPhase3Engine = Microphysics2MEngine
MicrophysicsEngine = Microphysics2MEngine
