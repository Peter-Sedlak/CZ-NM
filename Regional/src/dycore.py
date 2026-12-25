"""
CZ-NM Regional - Non-Hydrostatic Dynamical Core (RK3 + HEVI)
Strict IEEE 754 precision (No fast-math).
Solves 3D Compressible Non-Hydrostatic Euler Equations:
- Time step: dt = 10.0 s
- Acoustic sub-stepping: dtau = 2.0 s (5 acoustic steps per stage)
- HEVI: Forward-backward explicit horizontally, Tridiagonal Thomas implicit vertically
"""

import os
import sys
from pathlib import Path
import time
import numpy as np
import cupy as cp

# Add Regional root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Ensure CUDA Toolkit is available for NVRTC
from src.platform_paths import configure_cuda_env
configure_cuda_env()

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, REF_LAT, REF_LON, TRUELAT1, TRUELAT2, STAND_LON,
    R_EARTH, OMEGA, GRAV, RD, KAPPA, P_TOP, P_REF, TOP_SPONGE_LEVELS, STATIC_FILENAME, NVRTC_DEFINES,
    DT_DEFAULT, DTAU_DEFAULT
)
from src.vertical_coords import VerticalCoordinate
from src.static_geodata import StaticGeodata
from src.bf16_utils import alloc_aux_zeros

class DycoreEngine:
    def __init__(self, dt=DT_DEFAULT, dtau=DTAU_DEFAULT, beta_hevi=0.6):
        self.dt = float(dt)
        self.dtau = float(dtau)
        self.beta_hevi = float(beta_hevi)
        self.src_dir = Path(__file__).parent

        self.vcoord = VerticalCoordinate(p_top=P_TOP, p_sfc_ref=P_REF)
        self.lbc_ingestor = None
        self._init_cuda()
        self._allocate_buffers()

    def _init_cuda(self):
        # Strict IEEE 754 precision: NO --use_fast_math, standard NVRTC options
        nvrtc_opts = (
            "-std=c++17",
            f"-I{self.src_dir}",
            *NVRTC_DEFINES,
        )
        print("Compiling dycore_rk3_hevi.cu via NVRTC (Strict IEEE 754, NO --fast-math)...")
        with open(self.src_dir / "dycore_rk3_hevi.cu", "r", encoding="utf-8") as f:
            code = f.read()

        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_slow = self.mod.get_function("kernel_slow_tendencies")
        self.k_slow_3d = self.mod.get_function("kernel_slow_tendencies_3d")
        self.k_save_base_3d = self.mod.get_function("kernel_save_rk3_base_3d")
        self.k_hevi_uv = self.mod.get_function("kernel_hevi_acoustic_uv")
        self.k_hevi_uv_3d = self.mod.get_function("kernel_hevi_acoustic_uv_3d")
        self.k_hevi_wp = self.mod.get_function("kernel_hevi_acoustic_wp_v2")
        self.k_hevi_wp_legacy = self.mod.get_function("kernel_hevi_acoustic_wp")
        self.k_filter_p = self.mod.get_function("kernel_filter_pprime_2dx")
        self.k_filter_p_3d = self.mod.get_function("kernel_filter_pprime_2dx_3d")
        self.k_sponge = self.mod.get_function("kernel_apply_davies_sponge_and_halo")
        self.k_cfl = self.mod.get_function("kernel_compute_cfl_2d")
        self.k_rk3_qv = self.mod.get_function("kernel_rk3_update_qv")
        self.k_rk3_qv_1d = self.mod.get_function("kernel_rk3_update_qv_1d")
        self.k_moist_fac = self.mod.get_function("kernel_moist_factor")
        self.k_init_w = self.mod.get_function("kernel_init_kinematic_w")
        self.k_uh_vort = self.mod.get_function("kernel_update_uh_vort_max")
        self.k_diab_p = self.mod.get_function("kernel_diabatic_pressure_response_1d")
        print(" -> Dycore compilation successful (HEVI Semi-Implicit Buoyancy + 2dx p' Filter + Diabatic P')!")

    def _allocate_buffers(self):
        """Pre-allocates all 3D and 2D GPU memory buffers (high VRAM efficiency)."""
        print(f"Allocating prognostic state buffers on GPU ({TOTAL_3D * 4 / (1024**2):.1f} MB per 3D field)...")
        # Prognostic variables
        self.d_u = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_v = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_w = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_theta = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_pprime = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_qv = cp.zeros(TOTAL_3D, dtype=cp.float32)

        # RK3 Base storage for stage initial values
        self.d_u0 = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_v0 = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_w0 = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_th0 = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_p0 = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_qv0 = cp.zeros(TOTAL_3D, dtype=cp.float32)

        # Slow tendencies (Ru, Rv, Rw, Rtheta, Rqv)
        # Note: d_rv remains FP32 because physics workspace aliases it as hd_tmp (FP32) & mp_dbz.
        self.d_ru = alloc_aux_zeros(TOTAL_3D)
        self.d_rv = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_rw = alloc_aux_zeros(TOTAL_3D)
        self.d_rtheta = alloc_aux_zeros(TOTAL_3D)
        self.d_rqv = alloc_aux_zeros(TOTAL_3D)
        self.d_rp = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_p_eff = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_moist_fac = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.gamma_div = 0.10  # WRF 3D acoustic divergence damping (smdiv)

        # Reference base state profiles
        self.d_pbase = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_thbase = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self.d_rhobase = cp.zeros(TOTAL_3D, dtype=cp.float32)
        self._rhobase_ready = False
        self.d_zref_w = cp.asarray(self.vcoord.z_ref_interfaces, dtype=cp.float32)
        dz_ref = np.empty(NZ, dtype=np.float32)
        dz_ref[:-1] = np.maximum(np.diff(self.vcoord.z_ref_interfaces), 10.0)
        dz_ref[-1] = dz_ref[-2]
        self.d_dz_min_k = cp.asarray(dz_ref, dtype=cp.float32)
        self.d_cfl_h_2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cfl_v_2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cfl_3d_2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        # Running interval maxima for 2-5 km & 0-2 km Updraft Helicity [m^2/s^2] & updraft-gated 0-2 km Vorticity [1e-3 s^-1]
        self.d_uh_max = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_uh02_max = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_vort_max = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._uh_accum_sec = 0.0

        # Full-warp coalesced (32x4) 2D & 3D block layouts along contiguous ti stride
        self.threads_2d = (32, 4)
        self.blocks_2d = (
            (NX_STRIDE + self.threads_2d[0] - 1) // self.threads_2d[0],
            (NY_STRIDE + self.threads_2d[1] - 1) // self.threads_2d[1]
        )
        self.threads_3d = (32, 4, 1)
        self.blocks_3d = (
            (NX_STRIDE + 31) // 32,
            (NY_STRIDE + 3) // 4,
            NZ,
        )
        self.threads_1d = 256
        self.blocks_1d = (TOTAL_3D + self.threads_1d - 1) // self.threads_1d

    def refresh_base_density(self):
        """Precomputes time-invariant base-state density rho_base = p_base/(RD*T_base)."""
        p0 = cp.maximum(self.d_pbase, cp.float32(1000.0))
        th0 = cp.maximum(self.d_thbase, cp.float32(150.0))
        t_bar = th0 * cp.power(p0 * cp.float32(1.0 / P_REF), cp.float32(KAPPA))
        self.d_rhobase[:] = (p0 / (cp.float32(RD) * t_bar)).astype(cp.float32)
        self._rhobase_ready = True

    def get_physics_workspace(self):
        """
        Exposes dycore slow-tendency buffers as reusable GPU scratch between dycore steps.
        Safe when HorizontalDiffusionEngine, PBLEngine, and MicrophysicsPhase2Engine run
        sequentially after dycore.step() (with mp.step() writing d_dbz last before export).
        """
        return {
            "hd_kmh": self.d_ru,
            "hd_tmp": self.d_rv,
            "pbl_el": self.d_rw,
            "pbl_km": self.d_rtheta,
            "pbl_kh": self.d_rqv,
            "mp_dbz": self.d_rv,
            # 4 idle FP32 TOTAL_3D dycore scratch buffers for batched 4-tracer microphysics advection (0 extra VRAM)
            "mp_scratch": (self.d_rv, self.d_rp, self.d_p_eff, self.d_moist_fac),
        }

    def _pack_rim(self, d_field_3d):
        return cp.ascontiguousarray(d_field_3d.reshape(NZ, TOTAL_2D)[:, self.d_rim_cols]).ravel()

    def unpack_lbc_2d_level(self, field_name, k):
        """Unpacks interior [NY, NX] LBC values at level k on CPU (active rim/top populated; unforced interior NaN)."""
        rim_map = {
            "u": self.d_u_rim_lbc,
            "v": self.d_v_rim_lbc,
            "theta": self.d_th_rim_lbc,
            "p_prime": self.d_pp_rim_lbc,
            "qv": self.d_qv_rim_lbc,
        }
        out = np.full(TOTAL_2D, np.nan, dtype=np.float32)
        k_top0 = NZ - TOP_SPONGE_LEVELS
        if field_name in ("u", "v") and k >= k_top0:
            top_buf = self.d_u_top_lbc if field_name == "u" else self.d_v_top_lbc
            out[:] = top_buf[(k - k_top0) * TOTAL_2D : (k - k_top0 + 1) * TOTAL_2D].get()
        else:
            rim_buf = rim_map[field_name]
            out[self._rim_cols_np] = rim_buf[k * self.n_rim : (k + 1) * self.n_rim].get()
        return out.reshape(NY_STRIDE, NX_STRIDE)[HALO : HALO + NY, HALO : HALO + NX]

    def load_initial_and_boundary_conditions(self, lbc_path):
        """Loads static geodata and packed rim/top-sponge LBC state (saves ~1.6 GiB GPU VRAM)."""
        from src.lbc_ingestor import build_rim_mapping

        print(f"\nLoading initial conditions from: {lbc_path}...")
        with np.load(lbc_path) as data:
            # Initialize prognostic fields (1-pass upload per array to avoid duplicate host buffers)
            self.d_u.set(np.ascontiguousarray(data["u"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_v.set(np.ascontiguousarray(data["v"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_w.fill(0.0) # initial w
            w_ic_np = np.ascontiguousarray(data["w"].reshape(TOTAL_3D), dtype=np.float32) if "w" in data else None
            self.d_theta.set(np.ascontiguousarray(data["theta"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_pprime.set(np.ascontiguousarray(data["p_prime"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_qv.set(np.ascontiguousarray(data["qv"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_pbase.set(np.ascontiguousarray(data["p_base"].reshape(TOTAL_3D), dtype=np.float32))
            self.d_thbase.set(np.ascontiguousarray(data["theta_base"].reshape(TOTAL_3D), dtype=np.float32))
            davies_np = np.ascontiguousarray(data["davies_weights"].reshape((NY, NX)), dtype=np.float32)
            self.d_davies_weights = cp.asarray(davies_np, dtype=cp.float32)

        rim_cols_np, rim_lut_np = build_rim_mapping(davies_np)
        self._rim_cols_np = rim_cols_np
        self.n_rim = int(rim_cols_np.size)
        self.d_rim_cols = cp.asarray(rim_cols_np, dtype=cp.int32)
        self.d_rim_lut = cp.asarray(rim_lut_np, dtype=cp.int32)

        # Store packed Davies rim [NZ, n_rim] + upper Rayleigh [TOP_SPONGE_LEVELS, TOTAL_2D] directly from GPU state
        top_off = (NZ - TOP_SPONGE_LEVELS) * TOTAL_2D
        self.d_u_rim_lbc = self._pack_rim(self.d_u)
        self.d_v_rim_lbc = self._pack_rim(self.d_v)
        self.d_th_rim_lbc = self._pack_rim(self.d_theta)
        self.d_pp_rim_lbc = self._pack_rim(self.d_pprime)
        self.d_qv_rim_lbc = self._pack_rim(self.d_qv)
        self.d_u_top_lbc = self.d_u[top_off:].copy()
        self.d_v_top_lbc = self.d_v[top_off:].copy()

        # Load cached static terrain directly without instantiating heavy LBCPipeline/xarray
        cache_file = Path(__file__).parent.parent / "data" / "static" / STATIC_FILENAME
        need_pipe = True
        if cache_file.exists():
            print(f"Loading cached static terrain from {cache_file}...")
            with np.load(cache_file) as cdata:
                self.d_z3d_w = cp.asarray(cdata["z_3d_w"], dtype=cp.float32)
                self.d_dzs_dx = cp.asarray(cdata["dzs_dx"], dtype=cp.float32)
                self.d_dzs_dy = cp.asarray(cdata["dzs_dy"], dtype=cp.float32)
                if "msft" in cdata and "lat" in cdata:
                    self.d_msft = cp.asarray(cdata["msft"], dtype=cp.float32).ravel()
                    lat_rad = np.deg2rad(cdata["lat"].reshape(-1).astype(np.float32))
                    self.d_f = cp.asarray((2.0 * np.float32(OMEGA)) * np.sin(lat_rad), dtype=cp.float32)
                    need_pipe = False

        if need_pipe:
            from src.lbc_pipeline import LBCPipeline
            pipe = LBCPipeline()
            if not cache_file.exists():
                print("Processing and caching static geodata...")
                static = StaticGeodata()
                static_fields = static.load_and_process(pipe.d_lat, pipe.d_lon, pipe.d_msft, smooth_passes=2)
                self.d_z3d_w = static_fields["z_3d_w"]
                self.d_dzs_dx = static_fields["dzs_dx"]
                self.d_dzs_dy = static_fields["dzs_dy"]
                np.savez_compressed(
                    cache_file,
                    z_3d_w=self.d_z3d_w.get(),
                    dzs_dx=self.d_dzs_dx.get(),
                    dzs_dy=self.d_dzs_dy.get(),
                    lat=pipe.d_lat.get(),
                    lon=pipe.d_lon.get(),
                    msft=pipe.d_msft.get(),
                )
            self.d_msft = pipe.d_msft
            self.d_f = pipe.d_f
            del pipe

        # Auto-sanitize any legacy LBC p_base tropopause discontinuity (old P_TROP=22632.06 vs exact P_REF=100000 Pa)
        # shifting the difference into p_prime & rim LBCs so total pressure is preserved and p_base(z) is C0-continuous.
        _t0, _gam, _zt, _tt = 288.15, 0.0065, 11000.0, 216.65
        _exp = GRAV / (RD * _gam)
        _ptrop = float(P_REF) * (_tt / _t0) ** _exp
        _z_flat = self.d_z3d_w.ravel()
        _pb_exact = cp.where(
            _z_flat <= _zt,
            cp.float32(P_REF) * cp.power(cp.maximum(1.0 - cp.float32(_gam / _t0) * _z_flat, 0.05), cp.float32(_exp)),
            cp.float32(_ptrop) * cp.exp(cp.float32(-GRAV / (RD * _tt)) * (_z_flat - cp.float32(_zt))),
        ).astype(cp.float32)
        _pb_max_diff = float(cp.max(cp.abs(self.d_pbase - _pb_exact)))
        if _pb_max_diff > 5.0:
            _dp_shift = (self.d_pbase - _pb_exact).astype(cp.float32)
            self.d_pbase[:] = _pb_exact
            self.d_pprime += _dp_shift
            self._pp_rim_offset = self._pack_rim(_dp_shift)
            self.d_pp_rim_lbc += self._pp_rim_offset
            del _dp_shift
            print(f" -> Auto-corrected legacy p_base tropopause offset (max {_pb_max_diff:.1f} Pa) into exact continuous base state.")
        else:
            self._pp_rim_offset = None
        del _pb_exact

        # Initialize w in exact terrain-following kinematic equilibrium (w = u*dz/dx + v*dz/dy, w_rel = 0)
        # Eliminates step-1 terrain gravity-wave impulses on steep 400 m LES hills.
        self.k_init_w(
            self.blocks_2d, self.threads_2d,
            (self.d_u, self.d_v, self.d_z3d_w, self.d_msft, self.d_w, np.float32(DX), np.float32(DY)),
        )
        if w_ic_np is not None:
            # Preserve exact kinematic terrain w at k=0 and lid w=0 at k=NZ-1; warm-start interior storm updrafts!
            self.d_w[TOTAL_2D : (NZ - 1) * TOTAL_2D].set(w_ic_np[TOTAL_2D : (NZ - 1) * TOTAL_2D])
            print(f" -> Warm-started 3D vertical velocity w from non-hydrostatic parent (|w|_max={float(np.max(np.abs(w_ic_np))):.2f} m/s).")
            del w_ic_np
        self.reset_interval_max()
        self.refresh_base_density()

        # Precompute exact per-level minimum layer thickness over terrain for adaptive vertical CFL
        z3d = self.d_z3d_w.reshape(NZ, TOTAL_2D)
        dz_min = cp.empty(NZ, dtype=cp.float32)
        dz_min[:-1] = cp.maximum(cp.min(z3d[1:] - z3d[:-1], axis=1), 10.0)
        dz_min[-1] = dz_min[-2]
        self.d_dz_min_k = dz_min

        cp.get_default_pinned_memory_pool().free_all_blocks()
        cp.get_default_memory_pool().free_all_blocks()

        print(f" -> Initial state, static terrain, and packed Davies sponge (n_rim={self.n_rim}) loaded.")

    def attach_lbc_ingestor(self, ingestor):
        """Attach an existing LBCIngestor instance for time-varying boundary updates."""
        self.lbc_ingestor = ingestor

    def load_time_varying_boundaries(self, lbc_source, prefetch=True):
        """
        Loads t=0 initial conditions from the first keyframe of lbc_source and
        attaches a packed-boundary LBCIngestor (reusing GPU t=0 rim/top LBCs with zero duplicate 3D read).
        """
        from src.lbc_ingestor import LBCIngestor

        keyframes = LBCIngestor.discover_keyframes(lbc_source)
        if not keyframes:
            raise FileNotFoundError(f"No valid LBC keyframes found in {lbc_source}")

        first_kf = keyframes[0]
        self.load_initial_and_boundary_conditions(first_kf["path"])

        initial_prev_gpu = {
            "u_rim": self.d_u_rim_lbc,
            "v_rim": self.d_v_rim_lbc,
            "th_rim": self.d_th_rim_lbc,
            "pp_rim": self.d_pp_rim_lbc,
            "qv_rim": self.d_qv_rim_lbc,
            "u_top": self.d_u_top_lbc,
            "v_top": self.d_v_top_lbc,
        }
        ingestor = LBCIngestor(
            lbc_source,
            prefetch=prefetch,
            rim_cols=self._rim_cols_np,
            initial_prev_gpu=initial_prev_gpu,
            pp_rim_offset=self._pp_rim_offset,
        )
        self.lbc_ingestor = ingestor
        cp.get_default_memory_pool().free_all_blocks()
        return ingestor

    def get_hydro_rim_lbc(self):
        """Returns packed lateral hydrometeor LBC tuple (qc, qr, qi, qs, qg) if loaded by LBCIngestor."""
        if self.lbc_ingestor is None:
            return None
        return self.lbc_ingestor.get_hydro_rim_lbc()

    def update_boundaries(self, sim_time_sec, d_tsk=None, d_fr_land=None, update_ocean_sst=True):
        """Interpolate time-varying LBCs (and optionally ocean SST) to sim_time_sec."""
        if self.lbc_ingestor is None:
            return None
        return self.lbc_ingestor.update(
            sim_time_sec,
            self,
            d_tsk=d_tsk,
            d_fr_land=d_fr_land,
            update_ocean_sst=update_ocean_sst,
        )

    def compute_max_cfl(self, dt=None):
        """
        Computes exact 3D advective Courant numbers (horizontal map-scaled +
        coordinate-relative vertical w_rel/dz_upwind AND combined 3D cfl_h + cfl_v) on GPU.
        """
        dt_eval = float(self.dt if dt is None else dt)
        self.k_cfl(
            self.blocks_2d, self.threads_2d,
            (
                self.d_u, self.d_v, self.d_w, self.d_z3d_w, self.d_msft,
                self.d_cfl_h_2d, self.d_cfl_v_2d, self.d_cfl_3d_2d,
                np.float32(DX), np.float32(DY),
            )
        )
        cfl_h = float(cp.max(self.d_cfl_h_2d)) * dt_eval
        cfl_v = float(cp.max(self.d_cfl_v_2d)) * dt_eval
        cfl_3d = float(cp.max(self.d_cfl_3d_2d)) * dt_eval
        w_int = self.d_w.reshape((NZ, NY_STRIDE, NX_STRIDE))[:, HALO : HALO + NY, HALO : HALO + NX]
        w_max = float(cp.max(cp.abs(w_int)))
        return {
            "cfl_max": cfl_3d,
            "cfl_h": cfl_h,
            "cfl_v": cfl_v,
            "w_max": w_max,
        }

    def enforce_boundary_guard(self, dt=None):
        """
        Post-PBL Davies boundary guard (mode=2): re-pins halo & d=0 outer perimeter cells
        to LBCs after pbl.step() without double-damping the interior Davies relaxation zone.
        """
        dt_val = float(self.dt if dt is None else dt)
        self.k_sponge(
            self.blocks_2d, self.threads_2d,
            (
                self.d_u, self.d_v, self.d_w, self.d_theta, self.d_pprime, self.d_qv,
                self.d_u_rim_lbc, self.d_v_rim_lbc, self.d_th_rim_lbc,
                self.d_pp_rim_lbc, self.d_qv_rim_lbc,
                self.d_rim_lut, self.d_davies_weights,
                self.d_z3d_w, self.d_msft, np.float32(DX), np.float32(DY), np.int32(self.n_rim),
                np.float32(dt_val), np.int32(2),
            )
        )

    def save_diabatic_state(self):
        """Snapshots (theta, qv) into idle RK3 base buffers (d_th0, d_qv0; 0 MB VRAM) before mp.step()."""
        cp.copyto(self.d_th0, self.d_theta)
        cp.copyto(self.d_qv0, self.d_qv)

    def apply_diabatic_pressure_response(self):
        """
        Applies exact compressible Euler isochoric pressure response after microphysics latent heating:
          dp' = gamma * p_tot * (dtheta / theta_old + 0.608 * dqv / (1 + 0.608 * qv_old))
        Preserves exact air density rho_act across mp.step() and eliminates post-MP acoustic shocks.
        """
        self.k_diab_p(
            (self.blocks_1d,), (self.threads_1d,),
            (
                self.d_pprime, self.d_pbase,
                self.d_theta, self.d_th0,
                self.d_qv, self.d_qv0,
                self.d_davies_weights,
                np.int32(TOTAL_3D),
            ),
        )

    def step(self, sim_time_sec=None, dt=None, hydrometeors=None, d_rth_phys=None):
        """
        Executes one full 3rd-order Runge-Kutta time step (fixed self.dt or adaptive dt)
        with HEVI acoustic sub-stepping automatically scaled so dtau_step <= self.dtau.
        Optionally updates time-varying LBCs at sim_time_sec before Stage 1, and applies
        full hydrometeor water loading when `hydrometeors=(d_qc, d_qr, d_qi, d_qs, d_qg, d_qh)` is given.
        """
        if sim_time_sec is not None and self.lbc_ingestor is not None:
            self.update_boundaries(sim_time_sec)

        dt = float(self.dt if dt is None else dt)
        dtau = self.dtau
        if hydrometeors is not None:
            h_ptrs = tuple(arr if arr is not None else np.uintp(0) for arr in hydrometeors)
        else:
            h_ptrs = (np.uintp(0),) * 6

        if not self._rhobase_ready:
            self.refresh_base_density()

        # Refresh halo cells with current time-interpolated LBCs BEFORE RK3 Stage 1
        self.k_sponge(
            self.blocks_2d, self.threads_2d,
            (
                self.d_u, self.d_v, self.d_w, self.d_theta, self.d_pprime, self.d_qv,
                self.d_u_rim_lbc, self.d_v_rim_lbc, self.d_th_rim_lbc,
                self.d_pp_rim_lbc, self.d_qv_rim_lbc,
                self.d_rim_lut, self.d_davies_weights,
                self.d_z3d_w, self.d_msft, np.float32(DX), np.float32(DY), np.int32(self.n_rim),
                np.float32(dt), np.int32(1),
            )
        )

        # Store initial state psi0 = psi (and halo-only p_eff) in 1 fused 3D kernel (replaces 7x cp.copyto)
        self.k_save_base_3d(
            self.blocks_3d, self.threads_3d,
            (
                self.d_u, self.d_v, self.d_w, self.d_theta, self.d_pprime, self.d_qv,
                self.d_u0, self.d_v0, self.d_w0, self.d_th0, self.d_p0, self.d_p_eff, self.d_qv0,
            ),
        )

        # RK3 Stage weights: alpha = [1/3, 1/2, 1.0]
        # Scale acoustic sub-steps per stage so dtau_step = dt_stage / n_sub <= dtau strictly!
        stages = [
            (dt / 3.0, max(1, int(np.ceil((dt / 3.0) / dtau)))),
            (dt / 2.0, max(1, int(np.ceil((dt / 2.0) / dtau)))),
            (dt,       max(1, int(np.ceil(dt / dtau)))),
        ]

        # Smooth scale-aware biharmonic hyperviscosity across LES grey zone [200 m .. 1000 m]:
        # 0.0055 mesoscale (>= 1 km) -> 0.0050 (600 m) -> 0.00475 (400 m) -> 0.0045 true LES (<= 200 m).
        _f_les = min(max((1000.0 - float(DX)) / 800.0, 0.0), 1.0)
        _dt_nu4 = 0.0055 - 0.0010 * _f_les
        hv_coeff = float(_dt_nu4 / max(float(dt), 0.02))
        dx_f = np.float32(DX)
        dy_f = np.float32(DY)
        beta_f = np.float32(self.beta_hevi)
        gamma_f = np.float32(self.gamma_div)
        tot3d_i32 = np.int32(TOTAL_3D)

        rth_phys_ptr = d_rth_phys if d_rth_phys is not None else np.uintp(0)

        for stage_idx, (dt_stage, n_sub) in enumerate(stages):
            # 1. Compute slow tendencies F(psi) + RK3-coupled slow physics dtheta/dt in 3D coalesced grid
            self.k_slow_3d(
                self.blocks_3d, self.threads_3d,
                (
                    self.d_u, self.d_v, self.d_w, self.d_theta, self.d_qv,
                    self.d_pprime, self.d_pbase, self.d_thbase, self.d_z3d_w,
                    self.d_f, self.d_msft, self.d_zref_w,
                    self.d_u_top_lbc, self.d_v_top_lbc,
                    self.d_ru, self.d_rv, self.d_rw, self.d_rtheta, self.d_rqv, self.d_rp,
                    rth_phys_ptr,
                    dx_f, dy_f, np.float32(hv_coeff)
                )
            )

            # Precompute moist density factor (1+q_hyd)/(RD*(1+0.608*qv)) ONCE for this RK3 stage
            self.k_moist_fac(
                (self.blocks_1d,), (self.threads_1d,),
                (
                    h_ptrs[0], h_ptrs[1], h_ptrs[2], h_ptrs[3], h_ptrs[4], h_ptrs[5],
                    self.d_qv, self.d_moist_fac, tot3d_i32,
                )
            )

            # Sub-stepping time step for this stage
            dtau_step_f = np.float32(dt_stage / float(n_sub))

            # 2. HEVI Acoustic + Semi-Implicit Gravity-Wave Sub-stepping (Zero-Copy Stage 1/2 Reset on sub==0!)
            for sub in range(n_sub):
                use_base = (stage_idx > 0 and sub == 0)
                u_in = self.d_u0 if use_base else self.d_u
                v_in = self.d_v0 if use_base else self.d_v
                w_in = self.d_w0 if use_base else self.d_w
                p_in = self.d_p0 if use_base else self.d_pprime
                th_in = self.d_th0 if use_base else self.d_theta

                # Sub-step part 1: 3D Forward explicit horizontal momentum update (sub==0 uses p_in directly)
                p_eff_in = np.uint64(0) if sub == 0 else np.uint64(self.d_p_eff.data.ptr)
                self.k_hevi_uv_3d(
                    self.blocks_3d, self.threads_3d,
                    (
                        u_in, v_in, self.d_u, self.d_v, p_in, p_eff_in,
                        self.d_pbase, th_in, self.d_qv, self.d_thbase, self.d_z3d_w, self.d_msft,
                        self.d_ru, self.d_rv,
                        dtau_step_f, dx_f, dy_f
                    )
                )

                # Sub-step part 2: Backward implicit vertical solver (skip p_eff write on final substep)
                p_eff_out = np.uint64(0) if (sub == n_sub - 1) else np.uint64(self.d_p_eff.data.ptr)
                self.k_hevi_wp(
                    self.blocks_2d, self.threads_2d,
                    (
                        self.d_u, self.d_v, w_in, p_in, th_in,
                        self.d_w, self.d_pprime, p_eff_out,
                        self.d_theta, self.d_moist_fac, self.d_rhobase, self.d_pbase, self.d_z3d_w,
                        self.d_msft, self.d_rw, self.d_rtheta, self.d_rp,
                        dtau_step_f, dx_f, dy_f,
                        beta_f, gamma_f
                    )
                )

            # Update moisture for this stage in coalesced 1D sweep
            self.k_rk3_qv_1d(
                (self.blocks_1d,), (self.threads_1d,),
                (self.d_qv, self.d_qv0, self.d_rqv, np.float32(dt_stage), tot3d_i32)
            )

        # 2b. Constant-z 4th-order biharmonic filter on p' (3D coalesced; floor 0.0015 keeps A-grid 2dx p' damped at sub-second LES dt)
        eps_p4 = float(min(max(0.004 * (float(dt) / 10.0), 0.0015), 0.006))
        self.k_filter_p_3d(
            self.blocks_3d, self.threads_3d,
            (
                self.d_pprime, self.d_pbase, self.d_theta, self.d_qv, self.d_thbase,
                self.d_z3d_w, self.d_p0, np.float32(eps_p4),
            )
        )
        cp.copyto(self.d_pprime, self.d_p0)

        # 3. Apply Davies boundary relaxation sponge and refresh halo
        self.k_sponge(
            self.blocks_2d, self.threads_2d,
            (
                self.d_u, self.d_v, self.d_w, self.d_theta, self.d_pprime, self.d_qv,
                self.d_u_rim_lbc, self.d_v_rim_lbc, self.d_th_rim_lbc,
                self.d_pp_rim_lbc, self.d_qv_rim_lbc,
                self.d_rim_lut, self.d_davies_weights,
                self.d_z3d_w, self.d_msft, dx_f, dy_f, np.int32(self.n_rim),
                np.float32(dt), np.int32(0),
            )
        )
        # 4. Track continuous supercell rotation swaths (2-5 km UH & 0-2 km vorticity) every ~30 s of sim time
        self._uh_accum_sec += float(dt)
        if self._uh_accum_sec >= 30.0:
            self.update_storm_rotation_max()
            self._uh_accum_sec = 0.0

    def update_storm_rotation_max(self):
        """Updates running interval maxima of 2-5 km & 0-2 km Updraft Helicity [m^2/s^2] and updraft-gated 0-2 km Vorticity [1e-3 s^-1]."""
        self.k_uh_vort(
            self.blocks_2d, self.threads_2d,
            (
                self.d_u, self.d_v, self.d_w, self.d_z3d_w, self.d_msft,
                self.d_uh_max, self.d_uh02_max, self.d_vort_max, np.float32(DX), np.float32(DY),
            ),
        )

    def reset_interval_max(self):
        """Resets interval-max Updraft Helicity and low-level Vorticity right after an output step."""
        self.d_uh_max.fill(0.0)
        self.d_uh02_max.fill(0.0)
        self.d_vort_max.fill(0.0)
        self._uh_accum_sec = 0.0

    def get_diagnostics(self):
        """Returns statistical diagnostics of the current state."""
        w_int = self.d_w.reshape((NZ, NY_STRIDE, NX_STRIDE))[:, HALO : HALO + NY, HALO : HALO + NX]
        w_max = float(cp.max(cp.abs(w_int)))
        u_max = float(cp.max(cp.abs(self.d_u)))
        v_max = float(cp.max(cp.abs(self.d_v)))
        pp_max = float(cp.max(cp.abs(self.d_pprime)))
        th_mean = float(cp.mean(self.d_theta))

        # Horizontal Courant number: CFL = u * dt / dx
        cfl_h = max(u_max, v_max) * self.dt / DX

        return {
            "u_max": u_max,
            "v_max": v_max,
            "w_max": w_max,
            "pp_max": pp_max,
            "th_mean": th_mean,
            "cfl_h": cfl_h
        }
