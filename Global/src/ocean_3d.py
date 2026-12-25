"""
src/ocean_3d.py - Python Harness for the CZ-NM 3D Baroclinic Ocean Dynamical Core
Manages GPU allocations, split-explicit mode subcycling (dt_2d ~ 30s),
slow 3D baroclinic momentum and tracer transport (dt_3d = 900s - 1800s),
and atmospheric surface flux interfaces.
"""

import os
import time
import numpy as np
from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp

from src.common_const import N_CUBE, HALO, N_STRIDE, TOTAL_2D, NZ_OCN

TOTAL_3D_OCN = NZ_OCN * TOTAL_2D


class CZNM3DOcean:
    """
    3D Baroclinic Hydrostatic Boussinesq Ocean Model on Cubed-Sphere C{n_cube}.
    """
    def __init__(
        self,
        grid_archive=None,
        grid_bin=None,
        dt_3d=1200.0,
        dt_2d=30.0,
        verbose=True,
        n_cube=N_CUBE,
        enable_jebar=True,
        enable_gm_redi=True,
        enable_evp_ice=True,
        init_scratch_buffers=None,
        skip_init_balance=False,
    ):
        self.n_cube         = int(n_cube)
        self.halo           = int(HALO)
        self.n_stride       = self.n_cube + 2 * self.halo
        self.panel_size     = self.n_stride * self.n_stride
        self.total_2d       = 6 * self.panel_size
        self.enable_jebar   = bool(enable_jebar)
        self.jebar_scale    = 1.0 if self.enable_jebar else 0.0
        self.enable_gm_redi = bool(enable_gm_redi)
        self.enable_evp_ice = bool(enable_evp_ice)
        # Bouillon et al. (2013) mEVP parameters: 120 lightweight 2D subcycles inside CUDA Graph
        # with alpha = beta = 350 -> restores true Hibler plastic yield curve (Delta_min = 2e-9 s^-1)
        self.n_evp_subcycles = 120
        self.mevp_alpha      = 350.0
        self.mevp_beta       = 350.0
        self._init_scratch_buffers = list(init_scratch_buffers[:5]) if init_scratch_buffers is not None else None
        self._skip_init_balance = bool(skip_init_balance)

        if grid_archive is None:
            grid_archive = f"output/ocean_grid_c{self.n_cube}.npz"
        if grid_bin is None:
            grid_bin = f"grid_c{self.n_cube}.bin"

        # Detect vertical level count directly from the archive before compiling CUDA kernels
        with np.load(grid_archive) as _hdr:
            self.nz_ocn = int(_hdr["NZ_OCN"]) if "NZ_OCN" in _hdr.files else int(_hdr["z_r"].shape[0])
        self.total_3d_ocn = self.nz_ocn * self.total_2d

        self.dt_3d = float(dt_3d)
        self.dt_2d = float(dt_2d)
        self.n_subcycles = int(round(self.dt_3d / self.dt_2d))
        self.dt_2d_actual = self.dt_3d / self.n_subcycles
        self.verbose = verbose

        # Cubed-Sphere Angular Metrics
        self.d_angle = (0.5 * np.pi) / self.n_cube
        self.inv_da   = 1.0 / self.d_angle
        self.inv_12da = 1.0 / (12.0 * self.d_angle)
        self.inv_6da  = 1.0 / (6.0 * self.d_angle)

        # Thread / Block Config
        self.block_dim    = (16, 16, 1)
        self.grid_dim_2d  = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, 6)
        self.grid_dim_all = ((self.n_stride + 15) // 16, (self.n_stride + 15) // 16, 6)
        self.grid_dim_3d  = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, 6 * self.nz_ocn)

        if self.verbose:
            print("=" * 70)
            print("=== Initializing CZ-NM 3D Baroclinic Ocean Dynamical Core ===")
            print(f"  Grid: C{self.n_cube} ({self.n_cube}x{self.n_cube}x6), Vertical Levels: L{self.nz_ocn}, JEBAR: {'ON' if self.enable_jebar else 'OFF'}, GM+Redi: {'ON' if self.enable_gm_redi else 'OFF'}, EVP Ice: {'ON' if self.enable_evp_ice else 'OFF'}")
            print(f"  Baroclinic Step: dt_3d = {self.dt_3d:.1f}s | Barotropic Subcycling: {self.n_subcycles} x {self.dt_2d_actual:.1f}s")
            print("=" * 70)

        # 1. Compile CUDA Modules
        self._compile_cuda()

        # 2. Load Coordinates & Metrics
        self._load_grid(grid_bin)

        # 3. Load Bathymetry & Initial State
        self._load_state(grid_archive)

    def _compile_cuda(self):
        nvrtc_opts = (
            "-std=c++17",
            f"-I{os.path.abspath('src')}",
            f"-DN_CUBE_CONFIG={self.n_cube}",
            f"-DNZ_OCN_CONFIG={self.nz_ocn}",
        )
        if self.verbose:
            print(f"  [1/4] Compiling CUDA kernels (ocean_3d.cu [L{self.nz_ocn}] & grid_halo.cu)...")

        with open("src/ocean_3d.cu", "r", encoding="utf-8") as f:
            self.mod_ocean = cp.RawModule(code=f.read(), options=nvrtc_opts)

        with open("src/grid_halo.cu", "r", encoding="utf-8") as f:
            self.mod_halo = cp.RawModule(code=f.read(), options=nvrtc_opts)

        with open("src/seaice_evp.cu", "r", encoding="utf-8") as f:
            self.mod_evp = cp.RawModule(code=f.read(), options=nvrtc_opts)

        # Kernel function pointers
        self.k_eos_density     = self.mod_ocean.get_function("ocean_eos_density_kernel")
        self.k_hydro_press     = self.mod_ocean.get_function("ocean_hydrostatic_pressure_kernel")
        self.k_baroclinic_pgf  = self.mod_ocean.get_function("ocean_baroclinic_pgf_kernel")
        self.k_baro_prepare    = self.mod_ocean.get_function("ocean_barotropic_prepare_kernel")
        self.k_elliptic_rhs    = self.mod_ocean.get_function("ocean_elliptic_rhs_diag_kernel")
        self.k_elliptic_matvec = self.mod_ocean.get_function("ocean_elliptic_matvec_kernel")
        self.k_baro_eta        = self.mod_ocean.get_function("ocean_baro_subcycle_eta_kernel")
        self.k_baro_u          = self.mod_ocean.get_function("ocean_baro_subcycle_u_kernel")
        self.k_vert_velocity   = self.mod_ocean.get_function("ocean_vertical_velocity_kernel")
        self.k_baroclinic_mom  = self.mod_ocean.get_function("ocean_baroclinic_momentum_advance_kernel")
        self.k_tracer_adv      = self.mod_ocean.get_function("ocean_tracer_advection_diffusion_kernel")
        self.k_convective_adj  = self.mod_ocean.get_function("ocean_convective_adjustment_kernel")
        self.k_vert_mix_conv   = self.mod_ocean.get_function("ocean_vertical_mixing_convection_kernel")
        self.k_init_geostrophic = self.mod_ocean.get_function("ocean_init_geostrophic_currents_kernel")
        self.k_diagnostics     = self.mod_ocean.get_function("ocean_diagnostics_kernel")
        self.k_climatological_wind = self.mod_ocean.get_function("ocean_climatological_wind_stress_kernel")
        self.k_reconstruct_halo_grid = self.mod_ocean.get_function("ocean_reconstruct_halo_grid_kernel")

        self.k_halo_scalar_3d     = self.mod_halo.get_function("halo_scalar_3d_kernel")
        self.k_halo_vector_3d     = self.mod_halo.get_function("halo_vector_3d_kernel")
        self.k_halo_nearest_grid  = self.mod_halo.get_function("halo_nearest_ocean_grid_2d_kernel")
        self.k_halo_scalar_wet_3d = self.mod_halo.get_function("halo_scalar_wet_3d_kernel")
        self.k_halo_sym_tensor_2d = self.mod_halo.get_function("halo_sym_tensor_2d_kernel")

        self.k_evp_stress     = self.mod_evp.get_function("seaice_evp_stress_kernel")
        self.k_evp_momentum   = self.mod_evp.get_function("seaice_evp_momentum_kernel")
        self.k_evp_advect     = self.mod_evp.get_function("seaice_fv_advection_kernel")

    def _load_grid(self, grid_bin):
        if self.verbose:
            print(f"  [2/4] Initializing metric coordinates (C{self.n_cube}, grid_bin={grid_bin})...")
        if grid_bin and os.path.exists(grid_bin):
            grid_raw = np.fromfile(grid_bin, dtype=np.float32)
            lon_raw = grid_raw[0:self.total_2d]
            lat_raw = grid_raw[self.total_2d : 2 * self.total_2d]
            sqrtG_raw = grid_raw[2 * self.total_2d : 3 * self.total_2d]
            self.d_lon   = cp.asarray(lon_raw, dtype=cp.float32)
            self.d_lat   = cp.asarray(lat_raw, dtype=cp.float32)
            self.d_sqrtG = cp.asarray(sqrtG_raw, dtype=cp.float32)
        else:
            self.d_lon   = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_lat   = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sqrtG = cp.zeros(self.total_2d, dtype=cp.float32)

        # Compute exact coordinates and metric tensor inverses on GPU
        self.d_g11_inv = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_g22_inv = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_g12_inv = cp.zeros(self.total_2d, dtype=cp.float32)

        k_init_grid = self.mod_halo.get_function("init_grid_kernel")
        k_init_grid(
            self.grid_dim_all, self.block_dim,
            (self.d_lon, self.d_lat, self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv)
        )
        self.d_sin2_lat = cp.sin(self.d_lat) ** 2

    def _load_state(self, grid_archive):
        if self.verbose:
            print(f"  [3/4] Loading ocean bathymetry and initial climatology from {grid_archive}...")
        data = np.load(grid_archive)

        self.z_w    = data["z_w"].astype(np.float32)
        self.z_r    = data["z_r"].astype(np.float32)
        self.dz_nom = data["dz_nom"].astype(np.float32)

        self.d_z_w        = cp.asarray(self.z_w, dtype=cp.float32)
        self.d_z_r        = cp.asarray(self.z_r, dtype=cp.float32)
        self.d_dz_nom     = cp.asarray(self.dz_nom, dtype=cp.float32)
        self.d_ocean_mask = cp.asarray(data["ocean_mask"].flatten(), dtype=cp.float32)
        self.d_k_bot      = cp.asarray(data["k_bot"].flatten(), dtype=cp.int32)

        # Allocate or directly alias all 10 3D ocean buffers inside pre-allocated scratch buffers
        # (eliminates peak 1.1+ GB VRAM spike during C320 init before enable_pinned_offload)
        n3 = self.total_3d_ocn
        n3w = (self.nz_ocn + 1) * self.total_2d
        if self._init_scratch_buffers is not None:
            min_req = max(2 * n3, n3 + n3w)
            if len(self._init_scratch_buffers) < 5:
                raise ValueError(f"init_scratch_buffers requires >= 5 FP32 3D scratch buffers")
            for idx, buf in enumerate(self._init_scratch_buffers):
                if buf.dtype != cp.float32 or buf.size < min_req:
                    raise ValueError(f"init_scratch_buffers[{idx}] must be float32 with size >= {min_req}")
            b0, b1, b2, b3, b4 = self._init_scratch_buffers
            self.d_dz_3d   = b0[0:n3]
            self._s2       = b0[n3:2*n3]
            self.d_temp    = b1[0:n3]
            self.d_salt    = b1[n3:2*n3]
            self.d_u_alpha = b2[0:n3]
            self.d_u_beta  = b2[n3:2*n3]
            self._s0       = b3[0:n3]
            self._s1       = b3[n3:2*n3]
            self._s3       = b4[0:n3]
            self.d_w_vert  = b4[n3:n3 + n3w]
            self._copy_3d_from_host(self.d_dz_3d, data["dz_3d"])
        else:
            self.d_dz_3d = cp.asarray(data["dz_3d"].flatten(), dtype=cp.float32)

        # Enforce exact 2D/3D shaved column-depth consistency (bathy_h == sum(dz_3d))
        dz_3d_view = self.d_dz_3d.reshape(self.nz_ocn, self.total_2d)
        h_shaved = cp.sum(dz_3d_view, axis=0).astype(cp.float32)
        self.d_bathy_h = cp.where(self.d_ocean_mask > 0.5, h_shaved, 0.0).astype(cp.float32)

        # Synchronize static grid and bathymetry halos via nearest-neighbor + exact partial-cell reconstruction
        # Guarantees exact bathy_h == sum(dz_3d) and discrete k_bot across every cubed-sphere seam!
        self.k_halo_nearest_grid(self.grid_dim_all, self.block_dim, (self.d_ocean_mask, self.d_bathy_h))
        self.k_reconstruct_halo_grid(
            self.grid_dim_all, self.block_dim,
            (self.d_ocean_mask, self.d_bathy_h, self.d_z_w, self.d_dz_nom, self.d_k_bot, self.d_dz_3d)
        )

        # Tightened polygon/bathymetry damping mask for enclosed & marginal basins (Phase 2C):
        # Strictly excludes Norwegian Coastal Current, Skagerrak, Aegean Sea, Gulf of Oman & Labrador Sea!
        lon_deg = cp.degrees(self.d_lon)
        lat_deg = cp.degrees(self.d_lat)

        b_black   = (lat_deg >= 40.9) & (lat_deg <= 47.5) & (lon_deg >= 27.4) & (lon_deg <= 42.0)
        b_caspian = (lat_deg >= 36.0) & (lat_deg <= 47.5) & (lon_deg >= 46.5) & (lon_deg <= 55.0)
        b_baltic  = (((lat_deg >= 53.5) & (lat_deg <= 66.0) & (lon_deg >= 14.0) & (lon_deg <= 30.5)) |
                     ((lat_deg >= 53.5) & (lat_deg <= 56.5) & (lon_deg >= 10.0) & (lon_deg <= 14.0)))
        b_persian = (lat_deg >= 23.8) & (lat_deg <= 30.5) & (lon_deg >= 47.5) & (lon_deg <= 56.3) & (self.d_bathy_h <= 150.0)
        b_redsea  = (lat_deg >= 12.6) & (lat_deg <= 30.0) & (cp.abs((lon_deg - 38.5) + 0.38 * (lat_deg - 20.0)) <= 3.0)
        b_hudson  = (lat_deg >= 51.0) & (lat_deg <= 64.5) & (lon_deg >= -95.0) & (lon_deg <= -77.5) & (self.d_bathy_h <= 350.0)

        is_marginal = (self.d_ocean_mask > 0.5) & (b_black | b_caspian | b_baltic | b_persian | b_redsea | b_hudson)
        self.d_marginal_mask = cp.where(is_marginal, 1.0, 0.0).astype(cp.float32)
        self._exchange_scalar_2d(self.d_marginal_mask, (0.0, 1.0))

        # 3D Prognostic Variables (5 persistent 3D arrays total: dz_3d, temp, salt, u_alpha, u_beta)
        if self._init_scratch_buffers is not None:
            self._copy_3d_from_host(self.d_u_alpha, data["u_init"])
            self._copy_3d_from_host(self.d_u_beta,  data["v_init"])
            self._copy_3d_from_host(self.d_temp,    data["temp_init"])
            self._copy_3d_from_host(self.d_salt,    data["salt_init"])
            self._s0.fill(0.0); self._s1.fill(0.0); self._s2.fill(0.0); self._s3.fill(0.0)
            self.d_w_vert.fill(0.0)
        else:
            self.d_u_alpha     = cp.asarray(data["u_init"].flatten(), dtype=cp.float32)
            self.d_u_beta      = cp.asarray(data["v_init"].flatten(), dtype=cp.float32)
            self.d_temp        = cp.asarray(data["temp_init"].flatten(), dtype=cp.float32)
            self.d_salt        = cp.asarray(data["salt_init"].flatten(), dtype=cp.float32)
            self._s0           = cp.zeros(self.total_3d_ocn, dtype=cp.float32)
            self._s1           = cp.zeros(self.total_3d_ocn, dtype=cp.float32)
            self._s2           = cp.zeros(self.total_3d_ocn, dtype=cp.float32)
            self._s3           = cp.zeros(self.total_3d_ocn, dtype=cp.float32)
            self.d_w_vert      = cp.zeros((self.nz_ocn + 1) * self.total_2d, dtype=cp.float32)

        # Clean artificial WOA land-crossing salinity bleed inside Black Sea (depth-based, resolution-independent)
        # and ensure initial ocean temperatures are at or above seawater freezing point (level-by-level, 0 VRAM spike).
        lon_deg_s = cp.degrees(self.d_lon).reshape(6, self.n_stride, self.n_stride)
        lat_deg_s = cp.degrees(self.d_lat).reshape(6, self.n_stride, self.n_stride)
        bs_mask = ((lat_deg_s >= 40.5) & (lat_deg_s <= 47.5) &
                   (lon_deg_s >= 27.0) & (lon_deg_s <= 42.0) &
                   (self.d_ocean_mask.reshape(6, self.n_stride, self.n_stride) > 0.5))
        s3_view = self.d_salt.reshape(self.nz_ocn, 6, self.n_stride, self.n_stride)
        for k_bs in range(self.nz_ocn):
            s_cap = cp.float32(18.2 + 4.2 * min(float(self.z_r[k_bs]) / 350.0, 1.0))
            s3_view[k_bs] = cp.where(bs_mask, cp.minimum(s3_view[k_bs], s_cap), s3_view[k_bs])
        self._clamp_temp_to_freezing_inplace()
        self._bind_scratch_aliases()

        # 2D Prognostic Free Surface Elevation & Barotropic Transport
        self.d_eta         = cp.asarray(data["eta_init"].flatten(), dtype=cp.float32)
        self.d_eta_ref     = cp.zeros_like(self.d_eta)
        self.d_eta_new     = cp.zeros_like(self.d_eta)
        self.d_eta_acc     = cp.zeros_like(self.d_eta)
        self.d_div_baro    = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_bt_a      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_bt_b      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_bt_a_new  = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_bt_b_new  = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_a_acc     = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_U_b_acc     = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_G_bc_a      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_G_bc_b      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_h_mld       = cp.full(self.total_2d, 45.0, dtype=cp.float32)

        # Atmospheric Forcing Buffers (N/m^2, W/m^2, kg/(m^2*s))
        self.d_tau_a       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_b       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_a_eff   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_b_eff   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_a_mom   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_b_mom   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_q_net       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_q_sw        = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_q_nonsw     = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_q_net_ice   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_snow_rate   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_evap_ice    = cp.zeros(self.total_2d, dtype=cp.float32)
        self._has_mosaic_q_ice = False
        self.d_emp         = cp.zeros(self.total_2d, dtype=cp.float32)
        self.sim_time      = 0.0

        # Precomputed interior ocean area weights (avoids per-step mask/weight allocations & host syncs)
        _h = self.halo
        self._ocn_mask_bool = (self.d_ocean_mask > 0.5)
        self._wet_in = self._ocn_mask_bool.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h]
        self._w_ocn = (self.d_sqrtG.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h] * self._wet_in).astype(cp.float32)
        self._w_ocn_sum_gpu = cp.maximum(cp.sum(self._w_ocn), cp.float32(1.0)).astype(cp.float32)

        # Static 2D Coastal River-Estuary Runoff Weight Map (Phase 2C, ~2.4 MB @ C320):
        # Routes global continental river discharge through major world estuaries (Amazon, Congo,
        # Orinoco, Ganges-Brahmaputra, Yangtze, Arctic rivers, Mississippi, etc.) + coastal shelf
        # rather than artificially freshening the open subtropical gyres! Normalized: mean(w_riv) == 1.0.
        self.d_river_weights = self._build_river_runoff_weights()

        # CUDA Graph caches for 60/120x barotropic and 40/80x EVP subcycle loops (0 MB extra 3D VRAM)
        self._use_ocean_graph = (
            os.environ.get("CZNM_NO_CUDA_GRAPH", "0") != "1"
            and os.environ.get("CZNM_NO_OCEAN_GRAPH", "0") != "1"
        )
        self._baro_graph = None
        self._baro_graph_key = None
        self._evp_graphs = {}

        # Output Diagnostics
        self.d_sst         = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_sss         = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_u_sfc_speed = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_diag_stats  = cp.zeros(4, dtype=cp.float32)

        # Optional pinned-RAM 3D offload state (activated via enable_pinned_offload)
        self._offloaded = False
        self._scratch_buffers = None
        self._dma_stream = None
        self._h_static_mem = None
        self._h_static_slab = None
        self._h_prog_mem = None
        self._h_prog_slab = None

        # ---------------------------------------------------------------------
        # Sea Ice Prognostic State (Semtner 0-layer / Thermodynamic Sea Ice)
        # ---------------------------------------------------------------------
        init_ice_frac = np.zeros(self.total_2d, dtype=np.float32)
        surf_path = f"output/surface_c{self.n_cube}.npz"
        if os.path.exists(surf_path):
            try:
                with np.load(surf_path) as surf_npz:
                    if "ice_fraction" in surf_npz:
                        init_ice_frac = surf_npz["ice_fraction"].reshape(-1).astype(np.float32)
            except Exception:
                pass

        # Hemispheric initial sea-ice thickness (ICESat-2 / PIOMAS / GIOMAS):
        # Arctic multi-year + first-year pack (~0.90 + 1.30*A -> up to 2.2m) vs
        # Antarctic seasonal outer pack (~0.65m) + thicker ridged coastal Weddell/Ross pack (~1.7m at A~1)
        lat_np = cp.asnumpy(self.d_lat)
        h_floe_sh = 0.40 + 0.45 * init_ice_frac + 0.90 * (init_ice_frac ** 4)
        h_floe_init = np.where(lat_np < 0.0, h_floe_sh, 0.90 + 1.30 * init_ice_frac)
        init_h_ice = np.where(init_ice_frac > 0.005, init_ice_frac * h_floe_init, 0.0).astype(np.float32)
        # Initial ice skin temperature: clamped below 0 C
        init_t_ice = np.where(init_ice_frac > 0.005, np.clip(data["temp_init"][0].flatten(), -35.0, 0.0), -1.8).astype(np.float32)
        data.close()
        del data

        self.d_ice_fraction  = cp.asarray(init_ice_frac, dtype=cp.float32)
        self.d_ice_thickness = cp.asarray(init_h_ice, dtype=cp.float32)
        self.d_ice_temp      = cp.asarray(init_t_ice, dtype=cp.float32)
        # Prognostic snow-on-sea-ice volume h_s = A * h_{s,floe} [m of snow, rho_s = 330 kg/m^3] (Phase 2B)
        init_hs_floe = np.where((init_ice_frac > 0.005) & (init_t_ice < -0.5),
                                np.minimum(0.08 + 0.16 * init_ice_frac, 0.5 * h_floe_init), 0.0).astype(np.float32)
        self.d_ice_snow      = cp.asarray((init_ice_frac * init_hs_floe).astype(np.float32), dtype=cp.float32)
        self.d_emp_ice       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_emp_tracer    = cp.zeros(self.total_2d, dtype=cp.float32)

        # Dynamic EVP Sea-Ice State (2D only: velocity, stress invariants, 2-way ice-ocean stress)
        self.d_u_ice_a       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_u_ice_b       = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_u_ice_a_new   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_u_ice_b_new   = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_sig1      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_sig2      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_sig12     = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_io_a      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_tau_io_b      = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_frac_tmp  = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_thick_tmp = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_ice_temp_tmp  = cp.zeros(self.total_2d, dtype=cp.float32)

        # Fill initial halos
        self._exchange_scalar_3d(self.d_temp)
        self._exchange_scalar_3d(self.d_salt)
        self._exchange_scalar_2d(self.d_eta, (-2.5, 2.5))
        self._exchange_scalar_2d(self.d_ice_fraction, (0.0, 1.0))
        self._exchange_scalar_2d(self.d_ice_thickness, (0.0, 20.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))

        # Solve balanced steric dynamic topography eta_0 (when JEBAR is enabled)
        # and initialize full 3D geostrophic currents (barotropic + baroclinic)
        if not self._skip_init_balance:
            if self.enable_jebar:
                self.solve_balanced_steric_eta()
            self.init_geostrophic_currents(use_total_pgf=self.enable_jebar)

        # Populate initial surface diagnostics (d_sst, d_sss, d_u_sfc_speed) at t = 0
        self.k_diagnostics(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_u_alpha, self.d_u_beta, self.d_eta,
             self.d_ocean_mask, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_sst, self.d_sss, self.d_diag_stats)
        )
        self._update_surface_speed()

        if self.verbose:
            if self._init_scratch_buffers is not None:
                vram_2d_mb = (self.d_eta.nbytes * 30) / (1024 * 1024)
                print(f"  [4/4] Aliased 10 3D ocean buffers @ L{self.nz_ocn} directly in atmo scratch (0 MB extra 3D VRAM, {vram_2d_mb:.1f} MB 2D).")
            else:
                vram_mb = (self.d_temp.nbytes * 9 + self.d_w_vert.nbytes + self.d_eta.nbytes * 18) / (1024 * 1024)
                print(f"  [4/4] Allocated {vram_mb:.1f} MB VRAM on GPU (10 aliased 3D buffers @ L{self.nz_ocn}). Initial halos & JEBAR steric balance ready.")

    def _build_river_runoff_weights(self):
        """
        Builds a normalized 2D coastal river-estuary runoff weight map (area-weighted mean = 1.0
        over interior wet ocean cells) combining the 18 largest world river mouths (~55% weight)
        with global coastal wet shelf cells adjacent to land (~45% weight).
        """
        # (lat_deg, lon_deg, relative_discharge_weight)
        major_rivers = [
            (  0.0,  -49.5, 20.9),  # Amazon
            ( -6.0,   12.2,  4.1),  # Congo
            ( 22.0,   90.5,  3.8),  # Ganges-Brahmaputra
            (  8.8,  -60.5,  3.5),  # Orinoco
            ( 31.3,  122.0,  3.2),  # Yangtze
            (-35.5,  -56.5,  2.2),  # Rio de la Plata
            ( 72.0,   82.0,  2.0),  # Yenisei (Arctic)
            ( 29.0,  -89.2,  1.8),  # Mississippi
            ( 73.0,  126.0,  1.7),  # Lena (Arctic)
            (  9.8,  106.5,  1.6),  # Mekong
            ( 71.0,   73.0,  1.3),  # Ob (Arctic)
            ( 49.0,  -66.5,  1.1),  # St. Lawrence
            ( 69.5, -135.0,  1.0),  # Mackenzie (Arctic)
            (  4.5,    6.0,  0.9),  # Niger
            ( 45.2,   29.8,  0.7),  # Danube (Black Sea)
            ( 31.6,   31.0,  0.3),  # Nile
            ( 52.0,    4.0,  0.3),  # Rhine (North Sea)
            ( 60.0,   29.5,  0.3),  # Neva (Baltic)
        ]
        wet_2d = (self.d_ocean_mask > 0.5)
        sin_lat = cp.sin(self.d_lat)
        cos_lat = cp.cos(self.d_lat)
        sigma_rad = np.radians(2.2)  # ~240 km estuarine plume spreading radius
        inv_2sig2 = cp.float32(0.5 / (sigma_rad * sigma_rad))

        w_major = cp.zeros(self.total_2d, dtype=cp.float32)
        for lat_r, lon_r, q_w in major_rivers:
            lar = float(np.radians(lat_r))
            lor = float(np.radians(lon_r))
            cos_d = cp.clip(sin_lat * np.float32(np.sin(lar)) + cos_lat * np.float32(np.cos(lar)) * cp.cos(self.d_lon - np.float32(lor)), -1.0, 1.0)
            dist2 = cp.maximum(2.0 * (1.0 - cos_d), 0.0)  # chord^2 ~ geodesic_rad^2
            plume = cp.where(wet_2d & (dist2 < np.float32(25.0 * sigma_rad * sigma_rad)), cp.exp(-dist2 * inv_2sig2), 0.0)
            # Normalize each river's individual integral over wet interior ocean cells so discharge q_w is exact!
            _h = self.halo
            p_in = plume.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h]
            p_sum = float(cp.sum(p_in * self._w_ocn))
            if p_sum > 1.0:
                w_major += plume * cp.float32(q_w * float(self._w_ocn_sum_gpu) / p_sum)

        # Normalize major-river field to area-weighted mean = 1.0
        _h = self.halo
        wm_in = w_major.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h]
        wm_mean = float(cp.sum(wm_in * self._w_ocn) / self._w_ocn_sum_gpu)
        if wm_mean > 1.0e-8:
            w_major /= cp.float32(wm_mean)

        # Coastal shelf ring: wet cells with at least one dry neighbor within 1 cell
        m3 = self.d_ocean_mask.reshape(6, self.n_stride, self.n_stride)
        coast_3 = cp.zeros_like(m3, dtype=cp.float32)
        nb_min = cp.minimum(
            cp.minimum(m3[:, 1:-1, :-2], m3[:, 1:-1, 2:]),
            cp.minimum(m3[:, :-2, 1:-1], m3[:, 2:, 1:-1])
        )
        coast_3[:, 1:-1, 1:-1] = cp.where((m3[:, 1:-1, 1:-1] > 0.5) & (nb_min < 0.5), 1.0, 0.0)
        w_coast = coast_3.ravel()
        wc_in = w_coast.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h]
        wc_mean = float(cp.sum(wc_in * self._w_ocn) / self._w_ocn_sum_gpu)
        if wc_mean > 1.0e-8:
            w_coast /= cp.float32(wc_mean)
        else:
            w_coast = cp.where(wet_2d, 1.0, 0.0).astype(cp.float32)

        w_riv = cp.where(wet_2d, 0.55 * w_major + 0.45 * w_coast, 0.0).astype(cp.float32)
        wr_in = w_riv.reshape(6, self.n_stride, self.n_stride)[:, _h:-_h, _h:-_h]
        wr_mean = float(cp.sum(wr_in * self._w_ocn) / self._w_ocn_sum_gpu)
        if wr_mean > 1.0e-8:
            w_riv /= cp.float32(wr_mean)
        return w_riv

    def _copy_3d_from_host(self, d_dst, arr_3d):
        """Copies a 3D host array into a pre-allocated GPU 3D buffer level-by-level (zero 3D temp VRAM spike)."""
        n2 = self.total_2d
        src = np.asarray(arr_3d, dtype=np.float32).reshape(self.nz_ocn, n2)
        for k in range(self.nz_ocn):
            cp.copyto(d_dst[k * n2 : (k + 1) * n2], cp.asarray(src[k]))

    def _clamp_temp_to_freezing_inplace(self):
        """Enforces Millero (1978) seawater freezing point level-by-level (zero 3D temp VRAM spike)."""
        n2 = self.total_2d
        for k in range(self.nz_ocn):
            sl = slice(k * n2, (k + 1) * n2)
            s_k = cp.maximum(self.d_salt[sl], 0.0)
            t_frz = -0.0575 * s_k + 0.0017105 * (s_k ** 1.5) - 0.0002155 * (s_k ** 2)
            cp.maximum(self.d_temp[sl], t_frz, out=self.d_temp[sl])

    def _bind_scratch_aliases(self):
        """Binds logical ephemeral 3D buffer names to the 4 non-overlapping scratch slots _s0.._s3."""
        self.d_rho_prime   = self._s0
        self.d_p_hydro     = self._s1
        self.d_pgf_a       = self._s2
        self.d_pgf_b       = self._s3
        self.d_u_alpha_new = self._s0
        self.d_u_beta_new  = self._s1
        self.d_temp_new    = self._s2
        self.d_salt_new    = self._s3

    def _update_surface_speed(self):
        ua0 = self.d_u_alpha[:self.total_2d]
        ub0 = self.d_u_beta[:self.total_2d]
        spd2 = self.d_g11_inv * ua0 * ua0 + 2.0 * self.d_g12_inv * ua0 * ub0 + self.d_g22_inv * ub0 * ub0
        cp.sqrt(cp.maximum(spd2, 0.0), out=self.d_u_sfc_speed)

    def enable_pinned_offload(self, scratch_buffers):
        """
        Offloads all 10 3D ocean GPU arrays out of VRAM:
          - 5 persistent 3D arrays (1 static dz_3d + 4 prognostic T, S, u_a, u_b) -> pinned Host RAM,
            streamed on-demand via cudaMemcpyAsync into dead atmospheric RK3 scratch buffers.
          - 5 ephemeral 3D scratch arrays -> zero host RAM / zero DMA, sliced directly in dead
            atmospheric scratch buffers during step().
        Fits cleanly up to L44 inside 5 of the 6 atmospheric L90 scratch buffers (2 ocean arrays per
        buffer: 2*44 = 88 <= 90 and 44 + 45 = 89 <= 90), with ZERO extra GPU VRAM!
        """
        if self._offloaded:
            return
        n3 = self.total_3d_ocn
        n3w = (self.nz_ocn + 1) * self.total_2d
        min_req = max(2 * n3, n3 + n3w)
        if len(scratch_buffers) < 5:
            raise ValueError(f"enable_pinned_offload requires >= 5 dead FP32 3D scratch buffers (got {len(scratch_buffers)})")
        for idx, buf in enumerate(scratch_buffers[:5]):
            if buf.dtype != cp.float32 or buf.size < min_req:
                raise ValueError(f"Scratch buffer {idx} must be float32 with size >= {min_req} (got {buf.dtype}, {buf.size})")

        self._update_surface_speed()
        cp.cuda.Stream.null.synchronize()

        n3_bytes = n3 * 4
        self._h_static_mem = cp.cuda.alloc_pinned_memory(n3_bytes)
        self._h_static_slab = np.frombuffer(self._h_static_mem, dtype=np.float32, count=n3)
        self._h_prog_mem = cp.cuda.alloc_pinned_memory(4 * n3_bytes)
        self._h_prog_slab = np.frombuffer(self._h_prog_mem, dtype=np.float32, count=4 * n3)

        # One-time synchronous copy of initialized 3D state to pinned Host RAM
        cp.cuda.runtime.memcpy(self._h_static_slab[0:n3].ctypes.data,      self.d_dz_3d.data.ptr,   n3_bytes, cp.cuda.runtime.memcpyDeviceToHost)
        cp.cuda.runtime.memcpy(self._h_prog_slab[0:n3].ctypes.data,        self.d_temp.data.ptr,    n3_bytes, cp.cuda.runtime.memcpyDeviceToHost)
        cp.cuda.runtime.memcpy(self._h_prog_slab[n3:2*n3].ctypes.data,     self.d_salt.data.ptr,    n3_bytes, cp.cuda.runtime.memcpyDeviceToHost)
        cp.cuda.runtime.memcpy(self._h_prog_slab[2*n3:3*n3].ctypes.data,   self.d_u_alpha.data.ptr, n3_bytes, cp.cuda.runtime.memcpyDeviceToHost)
        cp.cuda.runtime.memcpy(self._h_prog_slab[3*n3:4*n3].ctypes.data,   self.d_u_beta.data.ptr,  n3_bytes, cp.cuda.runtime.memcpyDeviceToHost)

        # Free all 10 3D GPU buffers immediately
        freed_bytes = 9 * n3_bytes + n3w * 4
        for attr in (
            "d_dz_3d", "d_temp", "d_salt", "d_u_alpha", "d_u_beta",
            "_s0", "_s1", "_s2", "_s3",
            "d_temp_new", "d_salt_new", "d_u_alpha_new", "d_u_beta_new",
            "d_rho_prime", "d_p_hydro", "d_pgf_a", "d_pgf_b", "d_w_vert",
        ):
            setattr(self, attr, None)
        cp.get_default_memory_pool().free_all_blocks()

        self._scratch_buffers = list(scratch_buffers[:5])
        self._dma_stream = cp.cuda.Stream(non_blocking=True)
        self._offloaded = True
        if self.verbose:
            print(
                f"  [Ocean3D Pinned Offload] Freed {freed_bytes / (1024**2):.1f} MB GPU VRAM "
                f"(Pinned Host RAM: {5 * n3_bytes / (1024**2):.1f} MB | H2D={5 * n3_bytes / (1024**2):.1f} MB, D2H={4 * n3_bytes / (1024**2):.1f} MB via cudaMemcpyAsync)."
            )

    def _stage_in_3d(self):
        n3 = self.total_3d_ocn
        n3w = (self.nz_ocn + 1) * self.total_2d
        n3_bytes = n3 * 4
        b0, b1, b2, b3, b4 = self._scratch_buffers

        self.d_dz_3d   = b0[0:n3]
        self._s2       = b0[n3:2*n3]

        self.d_temp    = b1[0:n3]
        self.d_salt    = b1[n3:2*n3]

        self.d_u_alpha = b2[0:n3]
        self.d_u_beta  = b2[n3:2*n3]

        self._s0       = b3[0:n3]
        self._s1       = b3[n3:2*n3]

        self._s3       = b4[0:n3]
        self.d_w_vert  = b4[n3:n3 + n3w]
        self._bind_scratch_aliases()

        ev_atmo = cp.cuda.Event()
        ev_atmo.record(cp.cuda.Stream.null)
        self._dma_stream.wait_event(ev_atmo)

        sptr = self._dma_stream.ptr
        h2d = cp.cuda.runtime.memcpyHostToDevice
        cp.cuda.runtime.memcpyAsync(b0.data.ptr, self._h_static_slab.ctypes.data,          n3_bytes,     h2d, sptr)
        cp.cuda.runtime.memcpyAsync(b1.data.ptr, self._h_prog_slab[0:2*n3].ctypes.data,    2 * n3_bytes, h2d, sptr)
        cp.cuda.runtime.memcpyAsync(b2.data.ptr, self._h_prog_slab[2*n3:4*n3].ctypes.data, 2 * n3_bytes, h2d, sptr)

        ev_in = self._dma_stream.record()
        cp.cuda.Stream.null.wait_event(ev_in)

    def _stage_out_3d(self):
        n3 = self.total_3d_ocn
        n3_bytes = n3 * 4

        ev_ocn = cp.cuda.Event()
        ev_ocn.record(cp.cuda.Stream.null)
        self._dma_stream.wait_event(ev_ocn)

        sptr = self._dma_stream.ptr
        d2h = cp.cuda.runtime.memcpyDeviceToHost
        cp.cuda.runtime.memcpyAsync(self._h_prog_slab[0:n3].ctypes.data,        self.d_temp.data.ptr,    n3_bytes, d2h, sptr)
        cp.cuda.runtime.memcpyAsync(self._h_prog_slab[n3:2*n3].ctypes.data,     self.d_salt.data.ptr,    n3_bytes, d2h, sptr)
        cp.cuda.runtime.memcpyAsync(self._h_prog_slab[2*n3:3*n3].ctypes.data,   self.d_u_alpha.data.ptr, n3_bytes, d2h, sptr)
        cp.cuda.runtime.memcpyAsync(self._h_prog_slab[3*n3:4*n3].ctypes.data,   self.d_u_beta.data.ptr,  n3_bytes, d2h, sptr)

        ev_out = self._dma_stream.record()
        cp.cuda.Stream.null.wait_event(ev_out)

        for attr in (
            "d_dz_3d", "d_temp", "d_salt", "d_u_alpha", "d_u_beta",
            "_s0", "_s1", "_s2", "_s3",
            "d_temp_new", "d_salt_new", "d_u_alpha_new", "d_u_beta_new",
            "d_rho_prime", "d_p_hydro", "d_pgf_a", "d_pgf_b", "d_w_vert",
        ):
            setattr(self, attr, None)

    def solve_balanced_steric_eta(self, max_restarts=15, restart_m=30, tol=5.0e-3, warm_start=False):
        """
        Solves the 2D finite-volume elliptic JEBAR balance equation on GPU:
            div_U(H_face * (-g * grad(eta_0) + G_bc_0)) + eps_reg * eta_0 = 0
        via vectorized Right-Preconditioned GMRES(m) with Jacobi preconditioner and tiny
        L_reg = 15,000 km Helmholtz regularization. Strictly monotonic (zero BiCGSTAB
        float32 breakdown), handles slight cubed-sphere panel-seam non-symmetry cleanly,
        and converges to realistic steric dynamic topography eta_0 (~[-1.3, +1.2] m).
        """
        t0 = time.perf_counter()
        inv_da_f = cp.float32(self.inv_da)
        self._bind_scratch_aliases()

        # 1. Compute live 3D density, partial-cell hydrostatic pressure, PGF, and depth-mean G_bc
        self.k_eos_density(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_z_r, self.d_ocean_mask, self.d_k_bot, self.d_rho_prime)
        )
        self._exchange_scalar_3d(self.d_rho_prime)
        self.k_hydro_press(
            self.grid_dim_all, self.block_dim,
            (self.d_rho_prime, self.d_dz_nom, self.d_ocean_mask, self.d_k_bot, self.d_p_hydro)
        )
        self._exchange_scalar_3d(self.d_p_hydro)
        self.k_baroclinic_pgf(
            self.grid_dim_2d, self.block_dim,
            (self.d_p_hydro, self.d_rho_prime, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_pgf_a, self.d_pgf_b, inv_da_f)
        )
        self.k_baro_prepare(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha, self.d_u_beta, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_pgf_a, self.d_pgf_b,
             self.d_U_bt_a, self.d_U_bt_b, self.d_G_bc_a, self.d_G_bc_b,
             cp.float32(self.jebar_scale))
        )
        self._exchange_vector_2d(self.d_G_bc_a, self.d_G_bc_b)

        # 2. Build finite-volume Poisson RHS (-sqrtG * div_U(G_bc)) and Jacobi diagonal preconditioner
        d_rhs  = cp.zeros(self.total_2d, dtype=cp.float32)
        d_diag = cp.ones(self.total_2d, dtype=cp.float32)
        self.k_elliptic_rhs(
            self.grid_dim_2d, self.block_dim,
            (self.d_G_bc_a, self.d_G_bc_b, self.d_bathy_h, self.d_ocean_mask,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             d_rhs, d_diag, inv_da_f)
        )

        # Interior wet mask (excludes cubed-sphere halos from Krylov inner products)
        h = self.halo
        s_in = (slice(None), slice(h, -h), slice(h, -h))
        def _in(arr):
            return arr.reshape(6, self.n_stride, self.n_stride)[s_in]

        wet = (self.d_ocean_mask > 0.5)
        wet_in = (_in(self.d_ocean_mask) > 0.5)
        mask_in_full = cp.zeros((6, self.n_stride, self.n_stride), dtype=cp.bool_)
        mask_in_full[s_in] = wet_in
        wet_in_idx = cp.flatnonzero(mask_in_full.ravel())
        n_wet_in = int(wet_in_idx.size)
        if n_wet_in == 0:
            self.d_eta.fill(0.0)
            self.d_eta_ref.fill(0.0)
            return

        # 3. Vectorized Right-Preconditioned GMRES(m) with L_reg = 15,000 km Helmholtz regularization
        L_reg = 1.5e7
        d_reg = cp.where(wet, self.d_bathy_h * np.float32(9.80616 / (L_reg * L_reg)) * self.d_sqrtG, 0.0).astype(cp.float32)
        d_inv_diag_full = cp.where(wet, 1.0 / (d_diag + d_reg), 0.0).astype(cp.float32)
        d_inv_diag_in   = d_inv_diag_full[wet_in_idx]

        d_b_in = d_rhs[wet_in_idx].astype(cp.float64)
        b_norm = float(cp.linalg.norm(d_b_in))
        if b_norm < 1.0e-15:
            self.d_eta.fill(0.0)
            self.d_eta_ref.fill(0.0)
            return

        d_tmp_in  = cp.zeros(self.total_2d, dtype=cp.float32)
        d_tmp_out = cp.zeros(self.total_2d, dtype=cp.float32)

        def _matvec_in(v_in_f64):
            d_tmp_in.fill(0.0)
            d_tmp_in[wet_in_idx] = v_in_f64.astype(cp.float32)
            self._exchange_scalar_2d(d_tmp_in, None)
            self.k_elliptic_matvec(
                self.grid_dim_2d, self.block_dim,
                (d_tmp_in, self.d_bathy_h, self.d_ocean_mask,
                 self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
                 d_tmp_out, inv_da_f)
            )
            cp.add(d_tmp_out, d_reg * d_tmp_in, out=d_tmp_out)
            return d_tmp_out[wet_in_idx].astype(cp.float64)

        x_in = self.d_eta[wet_in_idx].astype(cp.float64) if warm_start else cp.zeros(n_wet_in, dtype=cp.float64)
        V_mat = cp.empty((restart_m + 1, n_wet_in), dtype=cp.float64)
        rel_res = 1.0
        total_mv = 0

        for _restart in range(max_restarts):
            r = d_b_in - _matvec_in(x_in) if (warm_start or _restart > 0) else d_b_in.copy()
            beta = float(cp.linalg.norm(r))
            rel_res = beta / b_norm
            if rel_res < tol:
                break
            V_mat[0] = r / beta
            H_mat = np.zeros((restart_m + 1, restart_m), dtype=np.float64)
            m_eff = 0
            for j in range(restart_m):
                w = _matvec_in(V_mat[j] * d_inv_diag_in)
                total_mv += 1
                # Vectorized Classical Gram-Schmidt with 1-step re-orthogonalization (fast single GPU GEMV)
                V_sub = V_mat[: j + 1]
                h_col = V_sub @ w
                w -= h_col @ V_sub
                dh_col = V_sub @ w
                w -= dh_col @ V_sub
                H_mat[: j + 1, j] = cp.asnumpy(h_col + dh_col)
                wn = float(cp.linalg.norm(w))
                H_mat[j + 1, j] = wn
                m_eff = j + 1
                if wn < 1.0e-14:
                    break
                V_mat[j + 1] = w / wn

            e1 = np.zeros(m_eff + 1, dtype=np.float64)
            e1[0] = beta
            y_np, *_ = np.linalg.lstsq(H_mat[: m_eff + 1, :m_eff], e1, rcond=None)
            y_gpu = cp.asarray(y_np, dtype=cp.float64)
            x_in += (y_gpu @ V_mat[:m_eff]) * d_inv_diag_in

        # Final residual & area-weighted zero-mean normalization
        r_final = d_b_in - _matvec_in(x_in)
        rel_res = float(cp.linalg.norm(r_final)) / b_norm

        d_x_full = cp.zeros(self.total_2d, dtype=cp.float32)
        d_x_full[wet_in_idx] = x_in.astype(cp.float32)
        w_in = _in(self.d_sqrtG) * wet_in
        x_mean = float(cp.sum(_in(d_x_full) * w_in) / cp.maximum(cp.sum(w_in), 1.0))
        self.d_eta = cp.where(wet, cp.clip(d_x_full - x_mean, -2.5, 2.5), 0.0).astype(cp.float32)
        self._exchange_scalar_2d(self.d_eta, (-2.5, 2.5))
        cp.copyto(self.d_eta_ref, self.d_eta)

        if self.verbose:
            e_wet = _in(self.d_eta)[wet_in]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"  [Ocean3D JEBAR Balance] Solved steric eta_0 in {total_mv} GMRES({restart_m}) iters ({dt_ms:.0f} ms, rel_res={rel_res:.2e}) "
                f"| eta range = [{float(cp.min(e_wet)):+.3f}, {float(cp.max(e_wet)):+.3f}] m"
            )
        del V_mat, d_b_in, x_in, d_tmp_in, d_tmp_out, d_x_full, d_rhs, d_diag, d_reg, d_inv_diag_full, d_inv_diag_in
        cp.get_default_memory_pool().free_all_blocks()

    def init_geostrophic_currents(self, use_total_pgf=None):
        """
        Initializes 3D ocean currents (u_alpha, u_beta) in geostrophic balance with the live
        3D T/S density field (and balanced steric eta_0 when JEBAR is enabled, preserving
        true barotropic + baroclinic transport in the Gulf Stream, Kuroshio, and ACC).
        """
        if use_total_pgf is None:
            use_total_pgf = self.enable_jebar
        inv_da_f = cp.float32(self.inv_da)
        self._bind_scratch_aliases()

        self.k_eos_density(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_z_r, self.d_ocean_mask, self.d_k_bot, self.d_rho_prime)
        )
        self._exchange_scalar_3d(self.d_rho_prime)
        self.k_hydro_press(
            self.grid_dim_all, self.block_dim,
            (self.d_rho_prime, self.d_dz_nom, self.d_ocean_mask, self.d_k_bot, self.d_p_hydro)
        )
        self._exchange_scalar_3d(self.d_p_hydro)
        self.k_baroclinic_pgf(
            self.grid_dim_2d, self.block_dim,
            (self.d_p_hydro, self.d_rho_prime, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_pgf_a, self.d_pgf_b, inv_da_f)
        )
        self.k_init_geostrophic(
            self.grid_dim_2d, self.block_dim,
            (self.d_pgf_a, self.d_pgf_b, self.d_eta, self.d_bathy_h,
             self.d_dz_3d, self.d_z_r, self.d_ocean_mask, self.d_k_bot,
             self.d_marginal_mask, self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_lat, self.d_u_alpha, self.d_u_beta,
             inv_da_f, cp.int32(1 if use_total_pgf else 0))
        )
        self._exchange_vector_3d(self.d_u_alpha, self.d_u_beta)

    def _exchange_scalar_2d(self, d_field, clip_range=(-2.5, 2.5), wet_masked=True):
        if wet_masked and hasattr(self, "d_ocean_mask"):
            self.k_halo_scalar_wet_3d(
                self.grid_dim_all, self.block_dim,
                (d_field, self.d_ocean_mask, np.uint64(0), cp.int32(1))
            )
        else:
            self.k_halo_scalar_3d(self.grid_dim_all, self.block_dim, (d_field, cp.int32(1)))
        if clip_range is not None:
            cp.clip(d_field, clip_range[0], clip_range[1], out=d_field)

    def _exchange_vector_2d(self, d_ua, d_ub):
        self.k_halo_vector_3d(self.grid_dim_all, self.block_dim, (d_ua, d_ub, cp.int32(1)))

    def _exchange_sym_tensor_2d(self, d_s1, d_s2, d_s12):
        """Rank-2 symmetric tensor halo exchange with exact 2*theta seam rotation (Phase 2B)."""
        self.k_halo_sym_tensor_2d(
            self.grid_dim_all, self.block_dim,
            (d_s1, d_s2, d_s12, self.d_ocean_mask)
        )

    def _exchange_scalar_3d(self, d_field, clip_range=None, wet_masked=True):
        grid = ((self.n_stride + 15) // 16, (self.n_stride + 15) // 16, 6 * self.nz_ocn)
        if wet_masked and hasattr(self, "d_ocean_mask") and hasattr(self, "d_k_bot"):
            self.k_halo_scalar_wet_3d(
                grid, self.block_dim,
                (d_field, self.d_ocean_mask, self.d_k_bot, cp.int32(self.nz_ocn))
            )
        else:
            self.k_halo_scalar_3d(grid, self.block_dim, (d_field, cp.int32(self.nz_ocn)))
        if clip_range is not None:
            cp.clip(d_field, clip_range[0], clip_range[1], out=d_field)

    def _exchange_vector_3d(self, d_ua, d_ub):
        grid = ((self.n_stride + 15) // 16, (self.n_stride + 15) // 16, 6 * self.nz_ocn)
        self.k_halo_vector_3d(grid, self.block_dim, (d_ua, d_ub, cp.int32(self.nz_ocn)))

    def set_surface_forcing(self, tau_a, tau_b, q_net=None, emp=None, q_sw=None, q_nonsw=None,
                            q_net_ice=None, snow_rate=None, evap_ice=None):
        """
        Set surface atmospheric forcing on ocean grid.
        tau_a, tau_b: Covariant wind stress in N/m^2 (CuPy array or float)
        q_net: Legacy combined downward surface heat flux in W/m^2 (used if q_sw/q_nonsw omitted)
        q_sw: Absorbed downward solar shortwave flux over open water in W/m^2 (>= 0, penetrates via Jerlov IB)
        q_nonsw: Non-shortwave surface heat flux over open water (LW_net - SH - LH) in W/m^2
        emp: Net open-water freshwater flux [(1-A)*E_w - P_rain - (1-A)*P_snow] in kg/(m^2*s)
        q_net_ice: Exact 2-tile mosaic downward net surface heat flux over sea ice in W/m^2 (Phase 2B)
        snow_rate: Solid snowfall rate P_snow in kg/(m^2*s) routed onto snow-on-sea-ice layer (Phase 2B)
        evap_ice: Sea-ice tile sublimation/deposition rate E_i in kg/(m^2*s) (Phase 2B)
        """
        if isinstance(tau_a, cp.ndarray):
            cp.copyto(self.d_tau_a, tau_a.ravel())
        else:
            self.d_tau_a.fill(tau_a)

        if isinstance(tau_b, cp.ndarray):
            cp.copyto(self.d_tau_b, tau_b.ravel())
        else:
            self.d_tau_b.fill(tau_b)

        self._exchange_vector_2d(self.d_tau_a, self.d_tau_b)

        if q_sw is not None and q_nonsw is not None:
            if isinstance(q_sw, cp.ndarray):
                cp.maximum(q_sw.ravel(), 0.0, out=self.d_q_sw)
            else:
                self.d_q_sw.fill(max(float(q_sw), 0.0))
            if isinstance(q_nonsw, cp.ndarray):
                cp.copyto(self.d_q_nonsw, q_nonsw.ravel())
            else:
                self.d_q_nonsw.fill(float(q_nonsw))
            cp.add(self.d_q_sw, self.d_q_nonsw, out=self.d_q_net)
            self._exchange_scalar_2d(self.d_q_sw, None)
            self._exchange_scalar_2d(self.d_q_nonsw, None)
            self._exchange_scalar_2d(self.d_q_net, None)
        elif q_net is not None:
            if isinstance(q_net, cp.ndarray):
                cp.copyto(self.d_q_net, q_net.ravel())
            else:
                self.d_q_net.fill(q_net)
            cp.maximum(self.d_q_net, 0.0, out=self.d_q_sw)
            cp.minimum(self.d_q_net, 0.0, out=self.d_q_nonsw)
            self._exchange_scalar_2d(self.d_q_sw, None)
            self._exchange_scalar_2d(self.d_q_nonsw, None)
            self._exchange_scalar_2d(self.d_q_net, None)

        if emp is not None:
            if isinstance(emp, cp.ndarray):
                cp.copyto(self.d_emp, emp.ravel())
            else:
                self.d_emp.fill(emp)
            self._exchange_scalar_2d(self.d_emp, None)

        if q_net_ice is not None:
            if isinstance(q_net_ice, cp.ndarray):
                cp.copyto(self.d_q_net_ice, q_net_ice.ravel())
            else:
                self.d_q_net_ice.fill(float(q_net_ice))
            self._exchange_scalar_2d(self.d_q_net_ice, None)
            self._has_mosaic_q_ice = True
        else:
            self._has_mosaic_q_ice = False

        if snow_rate is not None:
            if isinstance(snow_rate, cp.ndarray):
                cp.maximum(snow_rate.ravel(), 0.0, out=self.d_snow_rate)
            else:
                self.d_snow_rate.fill(max(float(snow_rate), 0.0))
        else:
            self.d_snow_rate.fill(0.0)

        if evap_ice is not None:
            if isinstance(evap_ice, cp.ndarray):
                cp.copyto(self.d_evap_ice, evap_ice.ravel())
            else:
                self.d_evap_ice.fill(float(evap_ice))
        else:
            self.d_evap_ice.fill(0.0)

    def apply_climatological_wind_stress(self):
        """Initializes planetary wind stress (tropical easterlies and mid-latitude westerlies)."""
        self.k_climatological_wind(
            self.grid_dim_all, self.block_dim,
            (self.d_lat, self.d_tau_a, self.d_tau_b)
        )
        self._exchange_vector_2d(self.d_tau_a, self.d_tau_b)

    def step(self):
        """
        Performs one full baroclinic ocean timestep (dt_3d).
        Includes 2D barotropic subcycling, 3D momentum advance, tracer transport,
        and convective adjustment.
        """
        if self._offloaded:
            self._stage_in_3d()
        inv_da_f = cp.float32(self.inv_da)

        # Short Hanning wind-stress ramp after exact g12-balanced initialization (Phase 2C):
        # 6 h for NWP (C256/C320 -> preserves Days 0-2 hurricane cold wakes & ice drift), 12 h for S2S (C160)
        t_mid = self.sim_time + 0.5 * self.dt_3d
        t_ramp = (6.0 * 3600.0) if self.n_cube >= 220 else (12.0 * 3600.0)
        if t_mid < t_ramp:
            w_ramp = float(0.5 * (1.0 - np.cos(np.pi * (t_mid / t_ramp))))
            cp.multiply(self.d_tau_a, w_ramp, out=self.d_tau_a_eff)
            cp.multiply(self.d_tau_b, w_ramp, out=self.d_tau_b_eff)
            tau_a_use = self.d_tau_a_eff
            tau_b_use = self.d_tau_b_eff
        else:
            tau_a_use = self.d_tau_a
            tau_b_use = self.d_tau_b

        # ---------------------------------------------------------------------
        # 1. In-Situ Density & Partial-Cell Baroclinic PGF (Pacanowski & Gnanadesikan 1998)
        # ---------------------------------------------------------------------
        self._bind_scratch_aliases()
        self.k_eos_density(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_z_r, self.d_ocean_mask, self.d_k_bot, self.d_rho_prime)
        )
        self._exchange_scalar_3d(self.d_rho_prime)

        self.k_hydro_press(
            self.grid_dim_all, self.block_dim,
            (self.d_rho_prime, self.d_dz_nom, self.d_ocean_mask, self.d_k_bot, self.d_p_hydro)
        )
        self._exchange_scalar_3d(self.d_p_hydro)

        self.k_baroclinic_pgf(
            self.grid_dim_2d, self.block_dim,
            (self.d_p_hydro, self.d_rho_prime, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_pgf_a, self.d_pgf_b, inv_da_f)
        )

        # ---------------------------------------------------------------------
        # 2. Barotropic Mode Preparation: Vertical Transport & Live JEBAR G_bc
        # ---------------------------------------------------------------------
        self.k_baro_prepare(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha, self.d_u_beta, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_pgf_a, self.d_pgf_b,
             self.d_U_bt_a, self.d_U_bt_b, self.d_G_bc_a, self.d_G_bc_b,
             cp.float32(self.jebar_scale))
        )
        self._exchange_vector_2d(self.d_U_bt_a, self.d_U_bt_b)

        # ---------------------------------------------------------------------
        # 3. Diagnose Vertical Velocity (w_vert at nz_ocn + 1 layer interfaces)
        # ---------------------------------------------------------------------
        self.k_vert_velocity(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha, self.d_u_beta, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_w_vert, inv_da_f)
        )

        # ---------------------------------------------------------------------
        # 4. Fast 2D Barotropic Subcycling (Forward-Backward + Crank-Nicolson Coriolis)
        # ---------------------------------------------------------------------
        dt_2d_f = cp.float32(self.dt_2d_actual)

        # Surface momentum stress entering ocean (written in-place to stable buffers for CUDA Graph capture):
        # With EVP sea ice ON: exact 2-way area-weighted open-water wind stress + ice-ocean drag tau_io
        # With EVP sea ice OFF: fallback static shielding (1 - 0.75 * f_ice)
        if self.enable_evp_ice:
            open_w = (cp.float32(1.0) - self.d_ice_fraction)
            cp.multiply(tau_a_use, open_w, out=self.d_tau_a_mom)
            cp.add(self.d_tau_a_mom, self.d_tau_io_a, out=self.d_tau_a_mom)
            cp.multiply(tau_b_use, open_w, out=self.d_tau_b_mom)
            cp.add(self.d_tau_b_mom, self.d_tau_io_b, out=self.d_tau_b_mom)
        else:
            ice_mom_shield = (cp.float32(1.0) - cp.float32(0.75) * self.d_ice_fraction)
            cp.multiply(tau_a_use, ice_mom_shield, out=self.d_tau_a_mom)
            cp.multiply(tau_b_use, ice_mom_shield, out=self.d_tau_b_mom)
        tau_a_mom = self.d_tau_a_mom
        tau_b_mom = self.d_tau_b_mom

        def _run_baro_subcycles():
            self.d_U_a_acc.fill(0.0)
            self.d_U_b_acc.fill(0.0)
            self.d_eta_acc.fill(0.0)
            for _m in range(self.n_subcycles):
                # Step 1: Forward eta update from U + Rhie-Chow stabilization + Marginal Basin Damping
                self.k_baro_eta(
                    self.grid_dim_2d, self.block_dim,
                    (self.d_eta, self.d_U_bt_a, self.d_U_bt_b, self.d_bathy_h, self.d_ocean_mask,
                     self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
                     self.d_emp, self.d_marginal_mask, self.d_eta_ref,
                     self.d_eta_new, self.d_div_baro, dt_2d_f, inv_da_f)
                )
                self._exchange_scalar_2d(self.d_eta_new, (-2.5, 2.5))
                self._exchange_scalar_2d(self.d_div_baro, None)
                self.d_eta_acc += self.d_eta_new
                self.d_eta, self.d_eta_new = self.d_eta_new, self.d_eta

                # Step 2: Backward U update from new eta + Live JEBAR G_bc + Divergence Damping + CN Coriolis
                self.k_baro_u(
                    self.grid_dim_2d, self.block_dim,
                    (self.d_eta, self.d_div_baro, self.d_U_bt_a, self.d_U_bt_b,
                     self.d_bathy_h, self.d_ocean_mask,
                     self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv, self.d_lat,
                     tau_a_mom, tau_b_mom, self.d_G_bc_a, self.d_G_bc_b, self.d_marginal_mask,
                     self.d_U_bt_a_new, self.d_U_bt_b_new,
                     self.d_U_a_acc, self.d_U_b_acc, dt_2d_f, inv_da_f)
                )
                self._exchange_vector_2d(self.d_U_bt_a_new, self.d_U_bt_b_new)
                self.d_U_bt_a, self.d_U_bt_a_new = self.d_U_bt_a_new, self.d_U_bt_a
                self.d_U_bt_b, self.d_U_bt_b_new = self.d_U_bt_b_new, self.d_U_bt_b

        if self._use_ocean_graph and (self.n_subcycles % 2 == 0):
            _bkey = (
                self.d_eta.data.ptr, self.d_eta_new.data.ptr,
                self.d_U_bt_a.data.ptr, self.d_U_bt_a_new.data.ptr,
                self.d_U_bt_b.data.ptr, self.d_U_bt_b_new.data.ptr,
                tau_a_mom.data.ptr, tau_b_mom.data.ptr,
            )
            if self._baro_graph is None or self._baro_graph_key != _bkey:
                _cap = cp.cuda.Stream(non_blocking=False)
                cp.cuda.Stream.null.synchronize()
                with _cap:
                    _cap.begin_capture()
                    _run_baro_subcycles()
                    self._baro_graph = _cap.end_capture()
                self._baro_graph_key = _bkey
            self._baro_graph.launch()
        else:
            _run_baro_subcycles()

        # Time-averaged barotropic transport and surface elevation over the subcycles (Shchepetkin-McWilliams filter)
        inv_sub_f = cp.float32(1.0 / self.n_subcycles)
        self.d_U_a_acc *= inv_sub_f
        self.d_U_b_acc *= inv_sub_f
        cp.multiply(self.d_eta_acc, inv_sub_f, out=self.d_eta)

        # Enforce global ocean volume conservation (area-weighted mean eta = 0 over interior wet cells, zero host sync)
        h = self.halo
        w_ocn = self._w_ocn
        eta_in = self.d_eta.reshape(6, self.n_stride, self.n_stride)[:, h:-h, h:-h]
        mean_eta_gpu = (cp.sum(eta_in * w_ocn) / self._w_ocn_sum_gpu).astype(cp.float32)
        cp.subtract(self.d_eta, mean_eta_gpu, out=self.d_eta)
        cp.clip(self.d_eta, -2.5, 2.5, out=self.d_eta)
        cp.multiply(self.d_eta, self.d_ocean_mask, out=self.d_eta)
        self._exchange_scalar_2d(self.d_eta, (-2.5, 2.5))

        # Slowly evolve marginal-sea steric reference eta_ref (5-day relaxation) so seasonal
        # steric expansion / warming trends are never pinned forever to frozen t=0 eta_0!
        w_eta_ref = cp.float32(min(self.dt_3d / (5.0 * 86400.0), 0.1))
        self.d_eta_ref += w_eta_ref * (self.d_eta - self.d_eta_ref)

        # ---------------------------------------------------------------------
        # 5. Slow 3D Baroclinic Momentum Advance (Phase 2C: 2-Stage Midpoint RK2, 0 MB VRAM!)
        #    Stage 1 (dt/2): u^n -> u_mid in (_s0, _s1), exchange halos & midpoint w_vert
        #    Stage 2 (dt):   RHS(u_mid) applied to u_base = u^n -> u^{n+1} directly in (u_a, u_b)
        # ---------------------------------------------------------------------
        dt_3d_f   = cp.float32(self.dt_3d)
        dt_half_f = cp.float32(0.5 * self.dt_3d)

        # Stage 1: Half-step predictor u_mid written into _s0/_s1 (d_u_alpha_new / d_u_beta_new)
        self.k_baroclinic_mom(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha, self.d_u_beta,
             self.d_u_alpha, self.d_u_beta,
             self.d_temp, self.d_salt,
             self.d_U_a_acc, self.d_U_b_acc, self.d_w_vert,
             self.d_pgf_a, self.d_pgf_b,
             self.d_dz_3d, self.d_z_w, self.d_h_mld, self.d_bathy_h, self.d_eta, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv, self.d_lat,
             tau_a_mom, tau_b_mom, self.d_u_alpha_new, self.d_u_beta_new,
             dt_half_f, inv_da_f)
        )
        self._exchange_vector_3d(self.d_u_alpha_new, self.d_u_beta_new)
        self.k_vert_velocity(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha_new, self.d_u_beta_new, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_w_vert, inv_da_f)
        )

        # Stage 2: Full-step midpoint corrector (reads all stencil neighbors from u_mid=_s0/_s1,
        # reads u_base=u^n strictly at own cell (k,p,i,j), writes u^{n+1} back to u_a/u_b -> race-free!)
        self.k_baroclinic_mom(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha_new, self.d_u_beta_new,
             self.d_u_alpha, self.d_u_beta,
             self.d_temp, self.d_salt,
             self.d_U_a_acc, self.d_U_b_acc, self.d_w_vert,
             self.d_pgf_a, self.d_pgf_b,
             self.d_dz_3d, self.d_z_w, self.d_h_mld, self.d_bathy_h, self.d_eta, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv, self.d_lat,
             tau_a_mom, tau_b_mom, self.d_u_alpha, self.d_u_beta,
             dt_3d_f, inv_da_f)
        )
        self._exchange_vector_3d(self.d_u_alpha, self.d_u_beta)

        # Re-diagnose w_vert at t^{n+1} for consistent tracer advection & diagnostics
        self.k_vert_velocity(
            self.grid_dim_2d, self.block_dim,
            (self.d_u_alpha, self.d_u_beta, self.d_dz_3d, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_w_vert, inv_da_f)
        )

        self.sim_time += self.dt_3d

        # ---------------------------------------------------------------------
        # 6. 3D Tracer Advection, Metric Tapered GM+Redi & 2nd-Order TVD Vertical Advection
        #    Routes continental river runoff through 2D coastal estuary map (d_river_weights)!
        # ---------------------------------------------------------------------
        open_frac = (1.0 - self.d_ice_fraction).astype(cp.float32)
        d_q_sw_ocean    = self.d_q_sw    * open_frac
        d_q_nonsw_ocean = self.d_q_nonsw * open_frac
        emp_in = self.d_emp.reshape(6, self.n_stride, self.n_stride)[:, h:-h, h:-h]
        emp_mean = (cp.sum(emp_in * w_ocn) / self._w_ocn_sum_gpu).astype(cp.float32)
        cp.add(self.d_emp - emp_mean * self.d_river_weights, self.d_emp_ice, out=self.d_emp_tracer)
        d_kv_redi = self._s0
        self.k_tracer_adv(
            self.grid_dim_3d, self.block_dim,
            (self.d_temp, self.d_salt, self.d_u_alpha, self.d_u_beta, self.d_w_vert,
             self.d_dz_3d, self.d_z_w, self.d_ocean_mask, self.d_k_bot,
             self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             d_q_sw_ocean, d_q_nonsw_ocean, self.d_emp_tracer, self.d_h_mld,
             self.d_temp_new, self.d_salt_new, d_kv_redi,
             dt_3d_f, inv_da_f, cp.int32(1 if self.enable_gm_redi else 0))
        )

        # ---------------------------------------------------------------------
        # 7. Full KPP (600m cap, w*, nonlocal gamma_T/S, B_S, absorbed SW) + Redi K_zz
        # ---------------------------------------------------------------------
        self.k_vert_mix_conv(
            self.grid_dim_2d, self.block_dim,
            (self.d_temp_new, self.d_salt_new, self.d_u_alpha, self.d_u_beta,
             self.d_dz_3d, self.d_z_r, self.d_ocean_mask, self.d_k_bot,
             self.d_g11_inv, self.d_g22_inv, self.d_g12_inv, self.d_lat,
             tau_a_use, tau_b_use, d_q_sw_ocean, d_q_nonsw_ocean, self.d_emp_tracer,
             self.d_ice_fraction, d_kv_redi, self.d_h_mld, dt_3d_f)
        )

        self._exchange_scalar_3d(self.d_temp_new, (-2.5, 35.0))
        self._exchange_scalar_3d(self.d_salt_new, (0.0, 45.0))
        self.d_temp, self._s2 = self._s2, self.d_temp
        self.d_salt, self._s3 = self._s3, self.d_salt
        self._bind_scratch_aliases()

        # ---------------------------------------------------------------------
        # 7b. Thermodynamic Sea Ice & Prognostic Snow-on-Ice Step (Phase 2B)
        # ---------------------------------------------------------------------
        self.step_sea_ice(
            dt=self.dt_3d,
            q_net_ice=(self.d_q_net_ice if self._has_mosaic_q_ice else None),
            snow_rate=self.d_snow_rate,
            evap_ice=self.d_evap_ice,
        )

        # ---------------------------------------------------------------------
        # 7c. Dynamic Sea Ice Drift, EVP Rheology & Mechanical Ridging
        # ---------------------------------------------------------------------
        if self.enable_evp_ice:
            self.step_sea_ice_dynamics(tau_a_use, tau_b_use, dt=self.dt_3d)

        # ---------------------------------------------------------------------
        # 8. Extract Surface Diagnostics
        # ---------------------------------------------------------------------
        self.k_diagnostics(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_u_alpha, self.d_u_beta, self.d_eta,
             self.d_ocean_mask, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_sst, self.d_sss, self.d_diag_stats)
        )
        self._update_surface_speed()
        if self._offloaded:
            self._stage_out_3d()

    def step_sea_ice(self, dt=None, q_net_ice=None, ustar=None, snow_rate=None, evap_ice=None):
        """
        Thermodynamic Sea Ice + Prognostic Snow-on-Sea-Ice Model (Semtner 0-layer / Maykut-Untersteiner).
        Phase 2B Upgrades:
          - Exact 2-tile mosaic q_net_ice forcing (zero MIZ flux contamination or fudge factors).
          - Prognostic snow-on-sea-ice layer (d_ice_snow, k_snow=0.31 W/mK, rho_snow=330 kg/m^3):
            receives A*P_snow snowfall, insulates congelation via series resistance R = h/k_i + h_s/k_s,
            melts snow BEFORE ice, converts flooded snow -> white ice via Archimedes freeboard.
          - Joint melt cap (dh_melt_top + dh_melt_bot <= h_avail) with residual heat conservation.
          - Conservative lateral melt (dA_lat removes volume dh_lat = dA_lat * h_floe & cools ocean).
          - Live EVP relative ice-ocean friction velocity u_star_io = sqrt(C_dw) * |u_i - u_w|.
        """
        if dt is None:
            dt = self.dt_3d
        dt_f = float(dt)

        T_MELT   = 0.0     # Pure ice/snow melting point (degC)
        RHO_ICE  = 917.0   # Sea ice density (kg/m^3)
        RHO_SNOW = 330.0   # Compacted marine snowpack density (kg/m^3)
        RHO_0    = 1025.0  # Seawater density (kg/m^3)
        CP_0     = 3986.0  # Seawater specific heat capacity (J/(kg K))
        L_F      = 3.34e5  # Latent heat of fusion (J/kg)
        Q_ICE    = RHO_ICE * L_F   # Volumetric heat of fusion of ice (J/m^3)
        Q_SNOW   = RHO_SNOW * L_F  # Volumetric heat of fusion of snow (J/m^3)
        K_ICE    = 2.03    # Sea ice thermal conductivity (W/(m K))
        K_SNOW   = 0.31    # Snow-on-sea-ice thermal conductivity (W/(m K))
        H_0      = 0.20    # Minimum lead frazil ice thickness (m)
        C_SKIN   = 2.5e5   # Ice/snow surface skin thermal capacity (J/(m^2 K))

        _orig_a = self.d_ice_fraction
        _orig_h = self.d_ice_thickness
        _orig_t = self.d_ice_temp
        _orig_s = self.d_ice_snow
        ocn_mask = self._ocn_mask_bool

        t_ocn = self.d_temp[:self.total_2d]
        s_ocn = cp.maximum(self.d_salt[:self.total_2d], 0.0)
        T_FREEZE = -0.0575 * s_ocn + 0.0017105 * (s_ocn ** 1.5) - 0.0002155 * (s_ocn ** 2)
        dz0   = self.d_dz_3d[:self.total_2d]

        h_old_ice  = self.d_ice_thickness.copy()
        A_cur      = self.d_ice_fraction.copy()
        h_cur      = self.d_ice_thickness.copy()
        hs_cur     = self.d_ice_snow.copy()
        t_ice_cur  = self.d_ice_temp.copy()

        has_ice = ocn_mask & (A_cur > 0.005) & (h_cur > 0.005)

        # 0. Snowfall Accumulation & Sublimation on Sea Ice (Zero Snow Teleportation!)
        dh_i_sublim_tot = cp.zeros(self.total_2d, dtype=cp.float32)
        if snow_rate is not None:
            dh_s_fall = cp.where(has_ice, A_cur * cp.maximum(snow_rate, 0.0) * (dt_f / RHO_SNOW), 0.0)
            hs_cur = hs_cur + dh_s_fall
        if evap_ice is not None:
            dm_sub = cp.where(has_ice, A_cur * evap_ice * dt_f, 0.0)
            dh_s_req = cp.maximum(dm_sub, 0.0) / RHO_SNOW
            dh_s_sub = cp.minimum(dh_s_req, hs_cur)
            dm_rem   = cp.maximum(dm_sub - dh_s_sub * RHO_SNOW, 0.0)
            dh_i_sub = cp.minimum(dm_rem / RHO_ICE, h_cur)
            dh_s_dep = cp.maximum(-dm_sub, 0.0) / RHO_SNOW
            hs_cur = cp.maximum(hs_cur - dh_s_sub + dh_s_dep, 0.0)
            h_cur  = cp.maximum(h_cur  - dh_i_sub, 0.0)
            dh_i_sublim_tot = dh_i_sub

        hs_cur = cp.where(has_ice, cp.minimum(hs_cur, 2.5 * A_cur), 0.0)

        # 1. Congelation Growth via Series Thermal Resistance (Ice + Snow)
        h_floe   = cp.clip(h_cur  / cp.maximum(A_cur, 0.01), 0.10, 8.0)
        hs_floe  = cp.clip(hs_cur / cp.maximum(A_cur, 0.01), 0.0,  2.0)
        R_cond   = (h_floe / K_ICE) + (hs_floe / K_SNOW)
        K_cond   = 1.0 / cp.maximum(R_cond, 0.05)
        F_cond   = K_cond * (T_FREEZE - t_ice_cur)

        dh_congel = cp.where(has_ice & (F_cond > 0.0), A_cur * (F_cond * dt_f) / Q_ICE, 0.0)
        Q_cond_dn = cp.where(has_ice & (F_cond < 0.0), A_cur * (-F_cond) * dt_f, 0.0)
        t_ocn = cp.where(has_ice & (F_cond < 0.0), t_ocn + Q_cond_dn / (RHO_0 * CP_0 * dz0), t_ocn)

        # 2. Ice Surface Energy Balance & Top Melting (Snow First, Then Ice)
        if q_net_ice is not None:
            q_top = q_net_ice
        else:
            miz_scale = cp.clip(A_cur / 0.85, 0.15, 1.0)
            q_top = cp.where(self.d_q_net < 0.0, self.d_q_net * miz_scale, cp.minimum(self.d_q_net, 120.0))

        d_T_ice = (q_top + F_cond) * dt_f / (C_SKIN + K_cond * dt_f)
        t_ice_trial = cp.where(has_ice, cp.maximum(t_ice_cur + d_T_ice, -45.0), T_FREEZE)

        top_melting = has_ice & (t_ice_trial > T_MELT)
        Q_melt_top_tot = cp.where(top_melting, A_cur * (C_SKIN + K_cond * dt_f) * (t_ice_trial - T_MELT), 0.0)
        dh_s_melt_top = cp.minimum(Q_melt_top_tot / Q_SNOW, hs_cur)
        Q_melt_ice_top_req = cp.maximum(Q_melt_top_tot - dh_s_melt_top * Q_SNOW, 0.0)
        dh_melt_top_req = Q_melt_ice_top_req / Q_ICE
        hs_cur = cp.maximum(hs_cur - dh_s_melt_top, 0.0)
        t_ice_cur = cp.where(top_melting, T_MELT, t_ice_trial)

        # 3. Ocean Mixed Layer Supercooling & Frazil Ice Formation (k = 0..19)
        dQ_frazil = cp.zeros(self.total_2d, dtype=cp.float32)
        n_frazil_levs = min(self.nz_ocn, 20)
        for k_f in range(n_frazil_levs):
            off_f = k_f * self.total_2d
            end_f = off_f + self.total_2d
            t_k = t_ocn if k_f == 0 else self.d_temp[off_f:end_f]
            s_k = s_ocn if k_f == 0 else cp.maximum(self.d_salt[off_f:end_f], 0.0)
            dz_k = dz0 if k_f == 0 else self.d_dz_3d[off_f:end_f]
            tf_k = T_FREEZE if k_f == 0 else (-0.0575 * s_k + 0.0017105 * (s_k ** 1.5) - 0.0002155 * (s_k ** 2)).astype(cp.float32)
            sc_k = ocn_mask & (dz_k > 0.01) & (t_k < tf_k)
            dQ_frazil += cp.where(sc_k, RHO_0 * CP_0 * dz_k * (tf_k - t_k), 0.0)
            if k_f == 0:
                t_ocn = cp.where(sc_k, tf_k, t_ocn)
            else:
                self.d_temp[off_f:end_f] = cp.where(sc_k, tf_k, t_k)
        dh_frazil = dQ_frazil / Q_ICE

        lead_open = cp.maximum(0.99 - A_cur, 0.0)
        dA_frazil = cp.minimum(dh_frazil / H_0, lead_open)
        A_cur = cp.where(ocn_mask, cp.clip(A_cur + dA_frazil, 0.0, 1.0), 0.0)

        # 4. Joint Melt Cap (dh_melt_top + dh_melt_bot <= h_avail) & EVP Relative u_star
        h_avail = cp.where(ocn_mask, cp.maximum(h_cur + dh_congel + dh_frazil, 0.0), 0.0)
        dh_melt_top = cp.minimum(dh_melt_top_req, h_avail)
        Q_top_excess = cp.maximum(dh_melt_top_req - dh_melt_top, 0.0) * Q_ICE
        t_ocn = cp.where(ocn_mask & (Q_top_excess > 0.0), t_ocn + Q_top_excess / (RHO_0 * CP_0 * dz0), t_ocn)

        h_rem_for_bot = cp.maximum(h_avail - dh_melt_top, 0.0)

        if ustar is None:
            du_a = self.d_u_ice_a - self.d_u_alpha[:self.total_2d]
            du_b = self.d_u_ice_b - self.d_u_beta[:self.total_2d]
            rel_spd2 = self.d_g11_inv * du_a * du_a + 2.0 * self.d_g12_inv * du_a * du_b + self.d_g22_inv * du_b * du_b
            u_star_val = cp.maximum(cp.sqrt(cp.float32(5.5e-3) * cp.maximum(rel_spd2, 0.0)), cp.float32(0.005))
        else:
            u_star_val = cp.maximum(ustar, 0.005)

        warm_ocn = has_ice & (t_ocn > T_FREEZE) & (h_rem_for_bot > 0.0)
        F_bot = RHO_0 * CP_0 * 0.005 * u_star_val * (t_ocn - T_FREEZE)
        Q_avail = cp.maximum(RHO_0 * CP_0 * dz0 * (t_ocn - T_FREEZE), 0.0)
        Q_melt_bot = cp.where(warm_ocn, cp.minimum(A_cur * F_bot * dt_f, cp.minimum(Q_avail, Q_ICE * h_rem_for_bot)), 0.0)
        dh_melt_bot = Q_melt_bot / Q_ICE

        t_ocn = cp.where(warm_ocn, t_ocn - Q_melt_bot / (RHO_0 * CP_0 * dz0), t_ocn)

        # 5. Conservative Lateral Melt, Snow-Ice Flooding & Concentration Constraints
        h_prev = cp.maximum(h_old_ice, 0.08)
        h_cur = cp.where(ocn_mask, cp.maximum(h_avail - dh_melt_top - dh_melt_bot, 0.0), 0.0)
        dh_net_vert = (dh_congel + dh_frazil) - (dh_melt_top + dh_melt_bot)

        has_ice_rem = ocn_mask & (A_cur > 1.0e-5) & (h_cur > 1.0e-6)
        dA_thermo_melt = cp.where(has_ice_rem & (dh_net_vert < 0.0), 0.30 * (A_cur / h_prev) * (-dh_net_vert), 0.0)
        A_cur = cp.where(has_ice_rem, cp.maximum(A_cur - dA_thermo_melt, 0.0), A_cur)

        has_ice_lat = ocn_mask & (A_cur > 1.0e-5) & (h_cur > 1.0e-6) & (t_ocn > T_FREEZE)
        h_floe_rem = cp.where(has_ice_lat, cp.maximum(h_cur / cp.maximum(A_cur, 1.0e-5), 0.05), 0.20)
        hs_floe_rem = cp.where(has_ice_lat, hs_cur / cp.maximum(A_cur, 1.0e-5), 0.0)
        Q_avail_rem = cp.maximum(RHO_0 * CP_0 * dz0 * (t_ocn - T_FREEZE), 0.0)
        dA_lat_raw = cp.where(has_ice_lat, ((t_ocn - T_FREEZE) / 6.0) * (dt_f / (12.0 * 86400.0)) * A_cur, 0.0)
        dA_lat_raw = cp.minimum(dA_lat_raw, A_cur)
        Q_per_dA = cp.maximum(h_floe_rem * Q_ICE + hs_floe_rem * Q_SNOW, 1.0)
        dA_lat_act = cp.where(has_ice_lat, cp.minimum(dA_lat_raw, Q_avail_rem / Q_per_dA), 0.0)
        dh_lat     = cp.minimum(dA_lat_act * h_floe_rem, h_cur)
        dh_s_lat   = cp.minimum(dA_lat_act * hs_floe_rem, hs_cur)
        Q_lat_tot  = dh_lat * Q_ICE + dh_s_lat * Q_SNOW

        h_cur  = cp.maximum(h_cur  - dh_lat,   0.0)
        hs_cur = cp.maximum(hs_cur - dh_s_lat, 0.0)
        A_cur  = cp.maximum(A_cur  - dA_lat_act, 0.0)
        t_ocn  = cp.where(has_ice_lat & (Q_lat_tot > 0.0), t_ocn - Q_lat_tot / (RHO_0 * CP_0 * dz0), t_ocn)
        self.d_temp[:self.total_2d] = t_ocn

        # Snow-to-ice Archimedes flooding
        flood_excess = RHO_SNOW * hs_cur - (RHO_0 - RHO_ICE) * h_cur
        do_flood = ocn_mask & (h_cur > 1.0e-4) & (flood_excess > 0.0)
        dh_flood = cp.where(do_flood, cp.minimum(flood_excess / RHO_0, hs_cur), 0.0)
        hs_cur = cp.maximum(hs_cur - dh_flood, 0.0)
        h_cur  = h_cur + dh_flood

        has_ice_fin = ocn_mask & (A_cur > 1.0e-6) & (h_cur > 1.0e-6)
        A_max = h_cur / H_0
        A_cur = cp.where(has_ice_fin, cp.minimum(A_cur, A_max), 0.0)

        orphaned = ocn_mask & ((h_cur <= 1.0e-6) | (A_cur <= 1.0e-6))
        dh_s_orphan = cp.where(orphaned, hs_cur, 0.0)
        new_h_ice = cp.where(orphaned, 0.0, h_cur).astype(cp.float32)
        new_a_ice = cp.where(orphaned, 0.0, cp.clip(A_cur, 0.0, 1.0)).astype(cp.float32)
        new_t_ice = cp.where(orphaned, t_ocn, t_ice_cur).astype(cp.float32)
        new_s_ice = cp.where(orphaned, 0.0, hs_cur).astype(cp.float32)

        cp.copyto(_orig_h, new_h_ice)
        cp.copyto(_orig_a, new_a_ice)
        cp.copyto(_orig_t, new_t_ice)
        cp.copyto(_orig_s, new_s_ice)
        self.d_ice_thickness = _orig_h
        self.d_ice_fraction  = _orig_a
        self.d_ice_temp      = _orig_t
        self.d_ice_snow      = _orig_s

        # 6. Freshwater & Salt Conservation with Physical Sea-Ice Salinity S_ice = 4.0 psu (Phase 2C):
        #    Since k_tracer_adv multiplies emp by local S_ocn, scaling ice freeze/melt by
        #    (S_ocn - 4.0) / S_ocn gives exact brine flux rho_i * dh * (S_ocn - S_ice),
        #    while snow meltwater (S_snow = 0 psu) uses full local S_ocn dilution!
        S_ICE = 4.0
        s_ice_scale = cp.maximum(s_ocn - S_ICE, 0.0) / cp.maximum(s_ocn, 1.0)
        dh_ice_ocn_exch = (self.d_ice_thickness - h_old_ice) + dh_i_sublim_tot - dh_flood
        dh_s_melt_to_ocn = dh_s_melt_top + dh_s_lat + dh_s_orphan
        dm_ocn_salt_equiv = (
            (RHO_ICE * dh_ice_ocn_exch + (RHO_ICE - RHO_SNOW) * dh_flood) * s_ice_scale
            - RHO_SNOW * dh_s_melt_to_ocn
        )
        cp.copyto(self.d_emp_ice, cp.where(ocn_mask, dm_ocn_salt_equiv / dt_f, 0.0).astype(cp.float32))

        self._exchange_scalar_2d(self.d_ice_fraction, (0.0, 1.0))
        self._exchange_scalar_2d(self.d_ice_thickness, (0.0, 20.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))
        self._exchange_scalar_3d(self.d_temp, (-2.5, 35.0))

    def step_sea_ice_dynamics(self, tau_a, tau_b, dt=None):
        """
        Advances dynamic sea-ice drift (u_ice_a, u_ice_b), internal mEVP stress invariants
        (sig1, sig2, sig12) with exact 2*theta rank-2 tensor seam rotation, conservative
        Van Leer TVD advection of (A, h, h_snow, T_ice), mechanical ridging, and 2-way
        ice-ocean drag stress (tau_io).
        """
        dt_f = float(self.dt_3d if dt is None else dt)
        n_sub = self.n_evp_subcycles
        dt_3d_f  = cp.float32(dt_f)
        alpha_f  = cp.float32(self.mevp_alpha)
        beta_f   = cp.float32(self.mevp_beta)
        inv_da   = cp.float32(self.inv_da)

        u_ocn_sfc_a = self.d_u_alpha[:self.total_2d]
        u_ocn_sfc_b = self.d_u_beta[:self.total_2d]

        # Snapshot start-of-step ice velocity u^n into dead barotropic scratch (0 MB extra VRAM)
        u_ice_a_n = self.d_U_bt_a_new
        u_ice_b_n = self.d_U_bt_b_new
        cp.copyto(u_ice_a_n, self.d_u_ice_a)
        cp.copyto(u_ice_b_n, self.d_u_ice_b)

        # 1. Metric-Exact Bouillon (2013) mEVP Subcycling inside CUDA Graph
        def _run_evp_subcycles():
            for m in range(n_sub):
                self.k_evp_stress(
                    self.grid_dim_2d, self.block_dim,
                    (self.d_u_ice_a, self.d_u_ice_b, self.d_ice_fraction, self.d_ice_thickness,
                     self.d_ocean_mask, self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
                     self.d_ice_sig1, self.d_ice_sig2, self.d_ice_sig12,
                     dt_3d_f, alpha_f, beta_f, inv_da)
                )
                self._exchange_sym_tensor_2d(self.d_ice_sig1, self.d_ice_sig2, self.d_ice_sig12)

                is_last = cp.int32(1 if m == (n_sub - 1) else 0)
                self.k_evp_momentum(
                    self.grid_dim_2d, self.block_dim,
                    (self.d_u_ice_a, self.d_u_ice_b,
                     u_ice_a_n, u_ice_b_n,
                     self.d_ice_sig1, self.d_ice_sig2, self.d_ice_sig12,
                     u_ocn_sfc_a, u_ocn_sfc_b, tau_a, tau_b, self.d_eta,
                     self.d_ice_fraction, self.d_ice_thickness, self.d_ocean_mask,
                     self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv, self.d_lat,
                     self.d_u_ice_a_new, self.d_u_ice_b_new,
                     self.d_tau_io_a, self.d_tau_io_b,
                     dt_3d_f, beta_f, inv_da, is_last)
                )
                self._exchange_vector_2d(self.d_u_ice_a_new, self.d_u_ice_b_new)
                self.d_u_ice_a, self.d_u_ice_a_new = self.d_u_ice_a_new, self.d_u_ice_a
                self.d_u_ice_b, self.d_u_ice_b_new = self.d_u_ice_b_new, self.d_u_ice_b

        if self._use_ocean_graph and (n_sub % 2 == 0):
            _ekey = (
                u_ocn_sfc_a.data.ptr, u_ocn_sfc_b.data.ptr,
                tau_a.data.ptr, tau_b.data.ptr,
                self.d_ice_fraction.data.ptr, self.d_ice_thickness.data.ptr,
                self.d_eta.data.ptr, self.d_u_ice_a.data.ptr, self.d_u_ice_b.data.ptr,
                u_ice_a_n.data.ptr, u_ice_b_n.data.ptr,
                dt_f,
            )
            _g_evp = self._evp_graphs.get(_ekey)
            if _g_evp is None:
                if len(self._evp_graphs) >= 8:
                    self._evp_graphs.clear()
                _cap = cp.cuda.Stream(non_blocking=False)
                cp.cuda.Stream.null.synchronize()
                with _cap:
                    _cap.begin_capture()
                    _run_evp_subcycles()
                    _g_evp = _cap.end_capture()
                self._evp_graphs[_ekey] = _g_evp
            _g_evp.launch()
        else:
            _run_evp_subcycles()

        self._exchange_vector_2d(self.d_tau_io_a, self.d_tau_io_b)

        # 2. Conservative Van Leer TVD Finite-Volume Advection (A, h, h_snow, T_ice) & Ridging
        self._exchange_scalar_2d(self.d_ice_temp, (-45.0, 5.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))
        d_snow_tmp = self.d_div_baro  # Dead barotropic scratch -> 0 MB extra VRAM
        self.k_evp_advect(
            self.grid_dim_2d, self.block_dim,
            (self.d_ice_fraction, self.d_ice_thickness, self.d_ice_temp, self.d_ice_snow,
             self.d_u_ice_a, self.d_u_ice_b, self.d_temp[:self.total_2d],
             self.d_ocean_mask, self.d_sqrtG, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_ice_frac_tmp, self.d_ice_thick_tmp, self.d_ice_temp_tmp, d_snow_tmp,
             dt_3d_f, inv_da)
        )
        self.d_ice_fraction,  self.d_ice_frac_tmp  = self.d_ice_frac_tmp,  self.d_ice_fraction
        self.d_ice_thickness, self.d_ice_thick_tmp = self.d_ice_thick_tmp, self.d_ice_thickness
        self.d_ice_temp,      self.d_ice_temp_tmp  = self.d_ice_temp_tmp,  self.d_ice_temp
        cp.copyto(self.d_ice_snow, d_snow_tmp)

        self._exchange_scalar_2d(self.d_ice_fraction, (0.0, 1.0))
        self._exchange_scalar_2d(self.d_ice_thickness, (0.0, 20.0))
        self._exchange_scalar_2d(self.d_ice_temp, (-45.0, 5.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))

    def get_sst(self):
        """Returns 2D NumPy array (6, N_STRIDE, N_STRIDE) of Sea Surface Temperature (degC)."""
        return self.d_sst.get().reshape(6, self.n_stride, self.n_stride)

    def get_sss(self):
        """Returns 2D NumPy array (6, N_STRIDE, N_STRIDE) of Sea Surface Salinity (psu)."""
        return self.d_sss.get().reshape(6, self.n_stride, self.n_stride)

    def get_eta(self):
        """Returns 2D NumPy array (6, N_STRIDE, N_STRIDE) of Sea Surface Height anomaly (m)."""
        return self.d_eta.get().reshape(6, self.n_stride, self.n_stride)

    def get_sst_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of Sea Surface Temperature (degC)."""
        return self.d_sst

    def get_sst_kelvin_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of Sea Surface Temperature (Kelvin)."""
        return self.d_sst + 273.15

    def get_ice_fraction_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of Sea Ice Concentration A_i in [0, 1]."""
        return self.d_ice_fraction

    def get_ice_thickness_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of effective Sea Ice Thickness (m)."""
        return self.d_ice_thickness

    def get_ice_temp_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of Sea Ice Skin Temperature (degC)."""
        return self.d_ice_temp

    def get_ice_temp_kelvin_gpu(self):
        """Returns 1D CuPy array (TOTAL_2D,) of Sea Ice Skin Temperature (Kelvin)."""
        return self.d_ice_temp + 273.15

    def get_ice_albedo_gpu(self):
        """
        Snow-depth & melt-state dependent sea-ice albedo (Phase 2B):
          - Dry snow on sea ice (h_s >= 5 cm, T <= -2 C): 0.84 -> wet melting snow: 0.72
          - Cold bare sea ice (h_s = 0, T <= -2 C): 0.68 -> ponded melting ice: 0.52
        """
        hs_floe = cp.clip(self.d_ice_snow / cp.maximum(self.d_ice_fraction, 0.01), 0.0, 2.0)
        f_sn = 1.0 - cp.exp(-hs_floe / 0.03)
        melt_frac = cp.clip((self.d_ice_temp + 2.0) / 2.0, 0.0, 1.0)
        alb_snow = 0.84 - 0.12 * melt_frac
        alb_bare = 0.68 - 0.16 * melt_frac
        return ((1.0 - f_sn) * alb_bare + f_sn * alb_snow).astype(cp.float32)

    def get_coupled_skin_temp_gpu(self):
        """
        Returns 1D CuPy array (TOTAL_2D,) of exact Stefan-Boltzmann radiative effective skin temp [K]:
        T_skin_rad = ((1 - A_i) * T_sst^4 + A_i * T_ice^4)^(1/4)
        Eliminates Jensen's inequality LW error between radiation, LSM, and ocean/sea-ice tiles!
        """
        t_sst_k = cp.maximum(self.d_sst + 273.15, 265.0)
        t_ice_k = cp.maximum(self.d_ice_temp + 273.15, 190.0)
        f_ice = self.d_ice_fraction
        t4_eff = (1.0 - f_ice) * (t_sst_k ** 4) + f_ice * (t_ice_k ** 4)
        return (cp.maximum(t4_eff, 190.0 ** 4) ** 0.25).astype(cp.float32)

    def get_coupled_albedo_gpu(self):
        """
        Returns 1D CuPy array (TOTAL_2D,) of effective surface albedo:
        alpha_eff = (1 - A_i) * alpha_ocean(lat) + A_i * alpha_ice(h_snow, T_ice)
        """
        f_ice = self.d_ice_fraction
        alb_ocn = 0.055 + 0.075 * self.d_sin2_lat
        alb_ice = self.get_ice_albedo_gpu()
        return ((1.0 - f_ice) * alb_ocn + f_ice * alb_ice).astype(cp.float32)

    def get_coupled_surface_properties_gpu(self):
        """
        Convenience getter returning (d_tsurf_ocn, d_albedo_ocn, d_ice_fraction)
        all as 1D CuPy float32 arrays of size TOTAL_2D.
        """
        return self.get_coupled_skin_temp_gpu(), self.get_coupled_albedo_gpu(), self.d_ice_fraction

    def get_ice_fraction(self):
        """Returns 3D NumPy array (6, N_STRIDE, N_STRIDE) of Sea Ice Concentration."""
        return self.d_ice_fraction.get().reshape(6, self.n_stride, self.n_stride)

    def get_ice_thickness(self):
        """Returns 3D NumPy array (6, N_STRIDE, N_STRIDE) of Sea Ice Thickness (m)."""
        return self.d_ice_thickness.get().reshape(6, self.n_stride, self.n_stride)

    def get_3d_state(self):
        """Returns dict of 3D prognostic arrays (temp, salt, u_alpha, u_beta)."""
        shape3 = (self.nz_ocn, 6, self.n_stride, self.n_stride)
        if self._offloaded:
            self._dma_stream.synchronize()
            n3 = self.total_3d_ocn
            return {
                "temp":    self._h_prog_slab[0:n3].copy().reshape(shape3),
                "salt":    self._h_prog_slab[n3:2*n3].copy().reshape(shape3),
                "u_alpha": self._h_prog_slab[2*n3:3*n3].copy().reshape(shape3),
                "u_beta":  self._h_prog_slab[3*n3:4*n3].copy().reshape(shape3),
            }
        return {
            "temp": self.d_temp.get().reshape(shape3),
            "salt": self.d_salt.get().reshape(shape3),
            "u_alpha": self.d_u_alpha.get().reshape(shape3),
            "u_beta": self.d_u_beta.get().reshape(shape3),
        }

    def get_surface_speed_gpu(self):
        """Returns 1D CuPy array (total_2d,) of surface ocean current speed |u| (m/s)."""
        return self.d_u_sfc_speed

    def init_surface_from_analysis(self, sst_c, ice_fraction, doy=None):
        """
        Initializes ocean seasonal mixed layer potential temperature and sea ice state
        directly from operational GFS/ECMWF analysis, while preserving deep WOA climatology.
        Blends upper ocean to an isothermal seasonal mixed layer (Argo climatological MLD
        h_mld(lat, doy)) to eliminate the annual-mean WOA shallow-thermocline cold-entrainment
        shock in winter mid-latitudes (30-50N/S) during Days 0-15.
        sst_c: CuPy or NumPy array of SST in deg C (TOTAL_2D)
        ice_fraction: CuPy or NumPy array of Sea Ice Area Fraction [0, 1] (TOTAL_2D)
        doy: Optional day-of-year (1..365) for seasonal MLD phase (defaults to winter-neutral)
        """
        if isinstance(sst_c, np.ndarray):
            d_sst_in = cp.asarray(sst_c.ravel(), dtype=cp.float32)
        else:
            d_sst_in = sst_c.ravel().astype(cp.float32)

        if isinstance(ice_fraction, np.ndarray):
            d_ice_in = cp.asarray(ice_fraction.ravel(), dtype=cp.float32)
        else:
            d_ice_in = ice_fraction.ravel().astype(cp.float32)

        wet = (self.d_ocean_mask > 0.5)
        # Sea ice fraction in [0, 1]
        self.d_ice_fraction = cp.where(wet, cp.clip(d_ice_in, 0.0, 1.0), 0.0)
        # Hemispheric initial thickness: Arctic multi-year pack (0.90 + 1.30*A -> 2.2m) vs
        # Antarctic seasonal outer pack (~0.55m) + thicker ridged coastal Weddell/Ross pack (~1.4m)
        h_floe_sh = 0.40 + 0.45 * self.d_ice_fraction + 0.90 * (self.d_ice_fraction ** 4)
        h_floe_init = cp.where(self.d_lat < 0.0, h_floe_sh, 0.90 + 1.30 * self.d_ice_fraction)
        self.d_ice_thickness = cp.where(wet & (self.d_ice_fraction > 0.005), self.d_ice_fraction * h_floe_init, 0.0).astype(cp.float32)
        # Ocean top layer temperature (k=0) and physical seasonal mixed layer initialization
        # Under pack ice (ice > 0.15), water stays near freezing -1.8 C
        sst_eff = cp.where(self.d_ice_fraction > 0.15, -1.8, cp.clip(d_sst_in, -2.0, 35.0))

        # Observational Argo seasonal Mixed Layer Depth h_mld_init(lat, doy) (de Boyer Montegut 2004 / Holte 2017):
        # - Tropics (|lat|<15): ~28m (preserves sharp equatorial thermocline for ENSO)
        # - Winter mid-latitudes (25-60 deg): 65-100m isothermal mixed layer
        # - Summer mid-latitudes (25-50 deg): 30-40m shallow seasonal mixed layer
        # - Southern Ocean (lat < -50): ~75m wind-mixed layer
        lat_rad = self.d_lat
        abs_lat_deg = cp.abs(cp.degrees(lat_rad))
        midlat_env = cp.clip((abs_lat_deg - 10.0) / 25.0, 0.0, 1.0)
        if doy is not None:
            # +1 in NH Jan 15 / SH Jul 15 (winter), -1 in local summer
            season_cos = float(np.cos(2.0 * np.pi * (float(doy) - 15.0) / 365.25))
            s_win = cp.sin(lat_rad) * cp.float32(season_cos)
        else:
            s_win = cp.zeros_like(lat_rad)
        h_mld_init = 28.0 + midlat_env * (32.0 + 48.0 * s_win)
        h_mld_init = cp.where(cp.degrees(lat_rad) < -50.0, cp.maximum(h_mld_init, 72.0), h_mld_init)
        h_mld_init = cp.clip(h_mld_init, 25.0, 105.0).astype(cp.float32)

        # Blend upper ocean smoothly toward isothermal sst_eff within h_mld_init (depth-based across all levels),
        # eliminating annual-mean WOA's artificial -2..-3.5 C shallow winter thermocline at 25-70m.
        for k in range(self.nz_ocn):
            zk = float(self.z_r[k])
            if zk > 140.0 and k > 0:
                break
            if k == 0:
                self.d_temp[:self.total_2d] = cp.where(wet, sst_eff, self.d_temp[:self.total_2d])
            else:
                # Full isothermal match down to 0.65*h_mld, smooth cosine taper to 0 at 1.25*h_mld
                frac_z = cp.clip((cp.float32(zk) - 0.65 * h_mld_init) / cp.maximum(0.60 * h_mld_init, 10.0), 0.0, 1.0)
                w_iso = 0.5 * (1.0 + cp.cos(cp.pi * frac_z))
                t_woa_k = self.d_temp[k * self.total_2d : (k + 1) * self.total_2d]
                # Never cool subsurface below WOA in spring/summer (only warm up to sst_eff or match within 0-25m)
                t_target_k = cp.where((zk > 25.0) & (sst_eff < t_woa_k), t_woa_k, sst_eff)
                self.d_temp[k * self.total_2d : (k + 1) * self.total_2d] = cp.where(
                    wet, (1.0 - w_iso) * t_woa_k + w_iso * t_target_k, t_woa_k
                ).astype(cp.float32)

        # Restore static gravitational stability across the mixed layer
        self.k_convective_adj(
            self.grid_dim_2d, self.block_dim,
            (self.d_temp, self.d_salt, self.d_dz_3d, self.d_z_r, self.d_ocean_mask, self.d_k_bot)
        )

        # Ice skin temperature & snow-on-sea-ice depth initialization
        self.d_ice_temp = cp.where(self.d_ice_fraction > 0.005, cp.clip(d_sst_in, -35.0, 0.0), -1.8)
        hs_floe_init = cp.where(
            wet & (self.d_ice_fraction > 0.005) & (self.d_ice_temp < -0.5),
            cp.minimum(0.08 + 0.16 * self.d_ice_fraction, 0.5 * h_floe_init),
            0.0,
        )
        cp.copyto(self.d_ice_snow, (self.d_ice_fraction * hs_floe_init).astype(cp.float32))

        # Exchange halos
        self._exchange_scalar_3d(self.d_temp)
        self._exchange_scalar_2d(self.d_ice_fraction, (0.0, 1.0))
        self._exchange_scalar_2d(self.d_ice_thickness, (0.0, 20.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))

        # Re-solve balanced steric eta_0 (warm-started from existing eta_0) and full geostrophic currents
        if self.enable_jebar:
            self.solve_balanced_steric_eta(warm_start=True)
        self.init_geostrophic_currents(use_total_pgf=self.enable_jebar)

        # Re-compute initial diagnostic SST & SSS at t = 0
        self.k_diagnostics(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_u_alpha, self.d_u_beta, self.d_eta,
             self.d_ocean_mask, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_sst, self.d_sss, self.d_diag_stats)
        )
        self._update_surface_speed()
        self._exchange_scalar_2d(self.d_sst, (-2.5, 35.0))
        if self.verbose:
            print("  [Ocean3D] Surface layer initialized from operational analysis (SST and Sea Ice).")

    def init_3d_from_ocean_analysis(self, ocean_ana_path, sst_c=None, ice_fraction=None):
        """
        Initializes the FULL 3D ocean T(z), S(z) column and real Sea Ice thickness directly from
        an ingested operational 3D ocean analysis archive (output/ocean_analysis_c{n_cube}.npz,
        e.g. live NOAA NCEP CDAS/GODAS 40-level or DOY-interpolated WOA23 Monthly climatology).
        Captures live subsurface ENSO Kelvin waves, real winter/summer thermoclines, barrier
        layers, and real sea-ice floe thickness (ICETK) on Day 0!
        Optionally anchors the top 0..15m skin smoothly to the 0.25-deg atmospheric analysis
        SST/ice_fraction so atmosphere and ocean skin match seamlessly.
        """
        ana = np.load(ocean_ana_path)
        t3_in = ana["temp_3d"].astype(np.float32)
        s3_in = ana["salt_3d"].astype(np.float32)
        if t3_in.shape[0] != self.nz_ocn or t3_in.size != self.total_3d_ocn:
            raise ValueError(
                f"Ocean analysis {ocean_ana_path} shape {t3_in.shape} does not match "
                f"L{self.nz_ocn} C{self.n_cube} ({self.total_3d_ocn} elems). Re-run tools/ingest_ocean_analysis.py."
            )
        src_name = str(ana["source"]) if "source" in ana.files else "ocean_analysis"
        d_str = str(ana["date_str"]) if "date_str" in ana.files else ""
        c_str = str(ana["cycle_str"]) if "cycle_str" in ana.files else ""

        wet = (self.d_ocean_mask > 0.5)
        self._copy_3d_from_host(self.d_temp, t3_in)
        self._copy_3d_from_host(self.d_salt, s3_in)
        del t3_in, s3_in

        # Clean artificial land-crossing salinity bleed inside Black Sea (depth-based)
        lon_deg_s = cp.degrees(self.d_lon).reshape(6, self.n_stride, self.n_stride)
        lat_deg_s = cp.degrees(self.d_lat).reshape(6, self.n_stride, self.n_stride)
        bs_mask = ((lat_deg_s >= 40.5) & (lat_deg_s <= 47.5) &
                   (lon_deg_s >= 27.0) & (lon_deg_s <= 42.0) &
                   (self.d_ocean_mask.reshape(6, self.n_stride, self.n_stride) > 0.5))
        s3_view = self.d_salt.reshape(self.nz_ocn, 6, self.n_stride, self.n_stride)
        for k_bs in range(self.nz_ocn):
            s_cap = cp.float32(18.2 + 4.2 * min(float(self.z_r[k_bs]) / 350.0, 1.0))
            s3_view[k_bs] = cp.where(bs_mask, cp.minimum(s3_view[k_bs], s_cap), s3_view[k_bs])

        # Sea-ice concentration & real floe thickness (CDAS ICETK when available)
        if ice_fraction is not None:
            d_ice_in = cp.asarray(ice_fraction.ravel(), dtype=cp.float32) if isinstance(ice_fraction, np.ndarray) else ice_fraction.ravel().astype(cp.float32)
            self.d_ice_fraction = cp.where(wet, cp.clip(d_ice_in, 0.0, 1.0), 0.0).astype(cp.float32)
        elif "ice_fraction" in ana.files:
            self.d_ice_fraction = cp.where(wet, cp.clip(cp.asarray(ana["ice_fraction"].ravel(), dtype=cp.float32), 0.0, 1.0), 0.0).astype(cp.float32)

        h_floe_sh = 0.40 + 0.45 * self.d_ice_fraction + 0.90 * (self.d_ice_fraction ** 4)
        h_floe_fallback = cp.where(self.d_lat < 0.0, h_floe_sh, 0.90 + 1.30 * self.d_ice_fraction)
        has_cdas_thick = bool(ana["has_ice_thick"]) if "has_ice_thick" in ana.files else False
        if has_cdas_thick and "ice_floe_thickness" in ana.files:
            h_floe_cdas = cp.asarray(ana["ice_floe_thickness"].ravel(), dtype=cp.float32)
            h_floe = cp.where(h_floe_cdas > 0.15, cp.clip(h_floe_cdas, 0.20, 4.5), h_floe_fallback)
        else:
            h_floe = h_floe_fallback
        has_cdas_snow = bool(ana["has_ice_snow"]) if "has_ice_snow" in ana.files else False
        hs_cdas = cp.asarray(ana["ice_snow_depth"].ravel(), dtype=cp.float32) if (has_cdas_snow and "ice_snow_depth" in ana.files) else None
        ana.close()
        del ana
        self.d_ice_thickness = cp.where(wet & (self.d_ice_fraction > 0.005), self.d_ice_fraction * h_floe, 0.0).astype(cp.float32)

        # Optional 0.25-deg skin SST anchor (0..18m smooth cosine blend so surface matches atmo analysis
        # while retaining 100% of the live 3D subsurface thermocline & ENSO structure below ~18m)
        if sst_c is not None:
            d_sst_in = cp.asarray(sst_c.ravel(), dtype=cp.float32) if isinstance(sst_c, np.ndarray) else sst_c.ravel().astype(cp.float32)
            sst_eff = cp.where(self.d_ice_fraction > 0.15, -1.8, cp.clip(d_sst_in, -2.0, 35.0))
            for k in range(self.nz_ocn):
                zk = float(self.z_r[k])
                if zk > 18.0 and k > 0:
                    break
                w_skin = 1.0 if k == 0 else float(0.5 * (1.0 + np.cos(np.pi * zk / 18.0)))
                t_k = self.d_temp[k * self.total_2d : (k + 1) * self.total_2d]
                self.d_temp[k * self.total_2d : (k + 1) * self.total_2d] = cp.where(
                    wet, (1.0 - w_skin) * t_k + w_skin * sst_eff, t_k
                ).astype(cp.float32)
            self.d_ice_temp = cp.where(self.d_ice_fraction > 0.005, cp.clip(d_sst_in, -35.0, 0.0), -1.8).astype(cp.float32)
        else:
            t0 = self.d_temp[:self.total_2d]
            self.d_ice_temp = cp.where(self.d_ice_fraction > 0.005, cp.clip(t0, -35.0, 0.0), -1.8).astype(cp.float32)

        # Enforce seawater freezing point (level-by-level, 0 VRAM spike) & exact gravitational stability
        self._clamp_temp_to_freezing_inplace()
        self.k_convective_adj(
            self.grid_dim_2d, self.block_dim,
            (self.d_temp, self.d_salt, self.d_dz_3d, self.d_z_r, self.d_ocean_mask, self.d_k_bot)
        )

        # Initialize snow-on-sea-ice from CDAS sde when present, else polar climatology
        hs_floe_clim = cp.where(
            wet & (self.d_ice_fraction > 0.005) & (self.d_ice_temp < -0.5),
            cp.minimum(0.08 + 0.16 * self.d_ice_fraction, 0.5 * h_floe),
            0.0,
        )
        if hs_cdas is not None:
            hs_floe_use = cp.where(hs_cdas > 0.01, cp.minimum(hs_cdas, 0.6 * h_floe), hs_floe_clim)
        else:
            hs_floe_use = hs_floe_clim
        cp.copyto(self.d_ice_snow, cp.where(wet & (self.d_ice_fraction > 0.005), self.d_ice_fraction * hs_floe_use, 0.0).astype(cp.float32))

        # Exchange halos & re-solve balanced GMRES(30) steric eta_0 + full 3D geostrophic currents
        self._exchange_scalar_3d(self.d_temp)
        self._exchange_scalar_3d(self.d_salt)
        self._exchange_scalar_2d(self.d_ice_fraction, (0.0, 1.0))
        self._exchange_scalar_2d(self.d_ice_thickness, (0.0, 20.0))
        self._exchange_scalar_2d(self.d_ice_snow, (0.0, 3.0))

        if self.enable_jebar:
            self.solve_balanced_steric_eta(warm_start=True)
        self.init_geostrophic_currents(use_total_pgf=self.enable_jebar)

        self.k_diagnostics(
            self.grid_dim_all, self.block_dim,
            (self.d_temp, self.d_salt, self.d_u_alpha, self.d_u_beta, self.d_eta,
             self.d_ocean_mask, self.d_g11_inv, self.d_g22_inv, self.d_g12_inv,
             self.d_sst, self.d_sss, self.d_diag_stats)
        )
        self._update_surface_speed()
        self._exchange_scalar_2d(self.d_sst, (-2.5, 35.0))
        if self.verbose:
            thick_tag = " + real CDAS ICETK ice thickness" if has_cdas_thick else ""
            print(f"  [Ocean3D] Full 3D L{self.nz_ocn} T/S initialized from {src_name} ({d_str} {c_str}Z){thick_tag}.")
