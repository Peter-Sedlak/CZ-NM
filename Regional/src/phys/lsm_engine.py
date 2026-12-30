"""
CZ-NM Regional - Multi-Layer Land Surface Model (LSM) & Surface Layer Engine
Full Operational Formulation:
- 6-Layer Soil Thermodynamics with Freeze/Thaw Phase Change (Layer 1 = 2 cm, Total = 2.10 m)
- Complete Snowpack Energy & Mass Balance (SWE, Snow Depth, Compaction Density, Albedo Aging, Melt)
- Jarvis-Stewart Canopy Stomatal Resistance & 3-Way Partitioned Evapotranspiration (E_dir, E_can, E_trans)
- Non-Linear Clapp-Hornberger Richards Equation with 12 USDA Soil Textures & Ice Flow Impedance
- Surface Runoff (Horton Infiltration Excess) & Gravitational Bottom Drainage Runoff
"""

import os
from pathlib import Path
import numpy as np
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    NSOIL, SOIL_DZ, SOIL_Z_INTERFACES, SOIL_Z_MID, TOTAL_SOIL_3D,
    P_REF, CP, RD, GRAV, STATIC_FILENAME, NVRTC_DEFINES
)

class LSMEngine:
    def __init__(self, data_dir=None, isftcflx: int = 1):
        self.nx = NX
        self.ny = NY
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.nsoil = NSOIL
        self.isftcflx = int(isftcflx)
        self.soil_dz = np.array(SOIL_DZ, dtype=np.float32)
        self.soil_z_mid = np.array(SOIL_Z_MID, dtype=np.float32)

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
        cuda_file = phys_dir / "lsm_surface.cu"
        from src.gpu_backend import compile_raw_module_file
        self.mod = compile_raw_module_file(
            cuda_file,
            include_dirs=(src_dir, phys_dir),
            defines=(f"-DCZNM_ISFTCFLX={self.isftcflx}", *NVRTC_DEFINES),
        )
        self.k_sfc_layer = self.mod.get_function("kernel_surface_layer_monin_obukhov")
        self.k_soil_diff = self.mod.get_function("kernel_lsm_soil_and_snow")
        self.k_apply_tend = self.mod.get_function("kernel_apply_surface_tendencies")

    def _allocate_gpu_buffers(self):
        # 6-Layer Soil prognostic state buffers
        self.d_soil_t   = cp.zeros(TOTAL_SOIL_3D, dtype=cp.float32) # Soil temperature [K]
        self.d_soil_m   = cp.zeros(TOTAL_SOIL_3D, dtype=cp.float32) # Liquid soil moisture [m3/m3]
        self.d_soil_ice = cp.zeros(TOTAL_SOIL_3D, dtype=cp.float32) # Soil ice content [m3/m3]

        # Snowpack prognostic state buffers
        self.d_snow_we     = cp.zeros(TOTAL_2D, dtype=cp.float32) # Snow Water Equivalent [kg/m2]
        self.d_snow_h      = cp.zeros(TOTAL_2D, dtype=cp.float32) # Snow depth [m]
        self.d_snow_rho    = cp.full(TOTAL_2D, 150.0, dtype=cp.float32) # Snow density [kg/m3]
        self.d_snow_albedo = cp.full(TOTAL_2D, 0.82, dtype=cp.float32)  # Snow albedo
        self.d_snow_t      = cp.full(TOTAL_2D, 273.15, dtype=cp.float32) # Bulk 1-layer snow temperature [K]
        self.d_snow_liq    = cp.zeros(TOTAL_2D, dtype=cp.float32)       # Snowpack liquid water [kg/m2]

        # Canopy and vegetation state buffers
        self.d_canwat    = cp.zeros(TOTAL_2D, dtype=cp.float32) # Canopy intercepted water [kg/m2]
        self.d_soil_type = cp.full(TOTAL_2D, 4, dtype=cp.int32) # USDA soil class (4 = Silt Loam)
        # Smooth continuous 2D soil hydraulic fields (eliminates 6.5 km integer SOILTYP staircase steps on T2!)
        self.d_th_sat    = cp.full(TOTAL_2D, 0.485, dtype=cp.float32)
        self.d_th_fc     = cp.full(TOTAL_2D, 0.255, dtype=cp.float32)
        self.d_th_wilt   = cp.full(TOTAL_2D, 0.130, dtype=cp.float32)
        self.d_psi_sat   = cp.full(TOTAL_2D, 0.759, dtype=cp.float32)
        self.d_k_sat     = cp.full(TOTAL_2D, 7.20e-6, dtype=cp.float32)
        self.d_b_exp     = cp.full(TOTAL_2D, 5.30, dtype=cp.float32)
        self.d_veg_frac  = cp.full(TOTAL_2D, 0.70, dtype=cp.float32) # Green vegetation fraction
        self.d_lai         = cp.full(TOTAL_2D, 2.0, dtype=cp.float32)  # Leaf Area Index
        self.d_albedo_bare = cp.full(TOTAL_2D, 0.18, dtype=cp.float32) # Seasonal snow-free background albedo
        self.d_albedo      = cp.full(TOTAL_2D, 0.18, dtype=cp.float32) # Composite surface albedo
        self.d_rs_min      = cp.full(TOTAL_2D, 85.0, dtype=cp.float32) # Land-use minimum stomatal resistance [s/m]
        self.d_urb_frac    = cp.zeros(TOTAL_2D, dtype=cp.float32)      # Impervious urban fraction [0..1]
        self.d_f_woody     = cp.zeros(TOTAL_2D, dtype=cp.float32)      # Persistent woody/forest fraction [0..1]
        self.d_snoalb      = cp.full(TOTAL_2D, 0.78, dtype=cp.float32) # Spatial maximum snow albedo SNOALB [0.25..0.85]
        self.d_t_deep      = None  # Optional annual mean deep-soil temperature SOILTEMP [K]
        self._monthly_alb  = None
        self._monthly_veg  = None
        self._monthly_lai  = None
        self._static_fr_land_cpu = None
        self.d_z0          = None  # Optional high-res landuse + subgrid orographic roughness [m]

        # Coupled atmospheric precipitation forcing rates & step trackers [kg/(m^2*s)]
        self.d_precip_liq_rate   = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_precip_solid_rate = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_precip_hail_rate  = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hail_we           = cp.zeros(TOTAL_2D, dtype=cp.float32) # Prognostic warm-ground unmelted hail SWE [kg/m^2]
        self._prev_rain_mm       = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._prev_solid_mm      = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self._prev_conv_sol_mm   = cp.zeros(TOTAL_2D, dtype=cp.float32)

        # Runoff diagnostic buffers
        self.d_runoff_sfc = cp.zeros(TOTAL_2D, dtype=cp.float32) # Surface Horton runoff [kg/(m2*s)]
        self.d_runoff_sub = cp.zeros(TOTAL_2D, dtype=cp.float32) # Bottom gravitational drainage [kg/(m2*s)]

        # Evaporation partition diagnostics
        self.d_edir  = cp.zeros(TOTAL_2D, dtype=cp.float32) # Bare soil evaporation [W/m2]
        self.d_ecan  = cp.zeros(TOTAL_2D, dtype=cp.float32) # Canopy evaporation [W/m2]
        self.d_etran = cp.zeros(TOTAL_2D, dtype=cp.float32) # Plant transpiration [W/m2]

        # 2D Surface aerodynamic state buffers
        self.d_tsk   = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_ustar = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cd    = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_ch    = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_tau_x = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_tau_y = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hfx     = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hfx_sfc = cp.zeros(TOTAL_2D, dtype=cp.float32) # Surface-extracted H (excludes atm q_diss for OML)
        self.d_qfx     = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_t2m   = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_q2m   = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_u10m  = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_v10m  = cp.zeros(TOTAL_2D, dtype=cp.float32)

        # Radiation forcing buffers
        self.d_swdown = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_lwdown = cp.zeros(TOTAL_2D, dtype=cp.float32)

    def initialize_soil_state(
        self,
        tg_init,
        fr_land,
        zs=None,
        t2m_init=None,
        soil_t_init=None,
        soil_m_init=None,
        soil_type_init=None,
        soil_hyd_init=None,
        veg_frac_init=None,
        lai_init=None,
        snow_we_init=None,
        snow_h_init=None,
        snow_rho_init=None,
        albedo_bare_init=None,
        z0_init=None,
        rs_min_init=None,
        urb_frac_init=None,
        f_woody_init=None,
        snoalb_init=None,
        t_deep_init=None,
        day_of_year=314.0,
        highres_desc=None,
    ):
        """
        Initializes the 6-layer soil profile, snowpack, vegetation properties,
        and skin temperature. Uses real ICON-EU soil/snow/vegetation fields when
        provided, otherwise falls back cleanly to elevation-aware Central European climatology.
        """
        if isinstance(tg_init, np.ndarray):
            self.d_tsk[:] = cp.asarray(tg_init, dtype=cp.float32).ravel()
        else:
            self.d_tsk[:] = tg_init.ravel()

        if isinstance(fr_land, np.ndarray):
            d_fr_land = cp.asarray(fr_land, dtype=cp.float32).ravel()
        else:
            d_fr_land = fr_land.ravel()

        if zs is not None:
            d_zs = cp.asarray(zs, dtype=cp.float32).ravel() if isinstance(zs, np.ndarray) else zs.ravel()
        else:
            d_zs = cp.zeros(TOTAL_2D, dtype=cp.float32)

        zs_cpu = None

        # 1. Soil Type (1..12 USDA)
        if soil_type_init is not None:
            self.d_soil_type[:] = cp.asarray(soil_type_init, dtype=cp.int32).ravel()
        else:
            soil_type_cpu = np.full(TOTAL_2D, 4, dtype=np.int32)
            zs_cpu = d_zs.get()
            soil_type_cpu[zs_cpu > 600.0] = 3
            soil_type_cpu[zs_cpu > 1800.0] = 2
            self.d_soil_type[:] = cp.asarray(soil_type_cpu)

        # 2. Vegetation Fraction & LAI (ICON-EU seasonal real fields or DOY seasonal climatology fallback)
        seas = float(0.5 * (1.0 + np.cos(2.0 * np.pi * (float(day_of_year) - 200.0) / 365.0)))
        if veg_frac_init is not None and lai_init is not None:
            self.d_veg_frac[:] = cp.clip(cp.asarray(veg_frac_init, dtype=cp.float32).ravel(), 0.0, 1.0)
            self.d_lai[:] = cp.clip(cp.asarray(lai_init, dtype=cp.float32).ravel(), 0.05, 6.0)
        else:
            if zs_cpu is None:
                zs_cpu = d_zs.get()
            vfrac_cpu = np.full(TOTAL_2D, 0.42 + 0.40 * seas, dtype=np.float32)
            lai_cpu = np.full(TOTAL_2D, 0.75 + 2.35 * seas, dtype=np.float32)
            mask_mid = (zs_cpu > 400.0) & (zs_cpu <= 1600.0)
            mask_high = zs_cpu > 1600.0
            vfrac_cpu[mask_mid] = 0.62 + 0.28 * seas
            lai_cpu[mask_mid] = 1.60 + 2.10 * seas
            vfrac_cpu[mask_high] = 0.12 + 0.25 * seas
            lai_cpu[mask_high] = 0.25 + 0.65 * seas
            self.d_veg_frac[:] = cp.asarray(vfrac_cpu)
            self.d_lai[:] = cp.asarray(lai_cpu)

        # 2b. Snow-Free Background Albedo & Surface Roughness Z0
        if albedo_bare_init is not None:
            self.d_albedo_bare[:] = cp.clip(cp.asarray(albedo_bare_init, dtype=cp.float32).ravel(), 0.07, 0.42)
        else:
            self.d_albedo_bare[:] = cp.clip(0.22 - 0.08 * self.d_veg_frac, 0.11, 0.25)

        if z0_init is not None:
            self.d_z0 = cp.clip(cp.asarray(z0_init, dtype=cp.float32).ravel(), 0.0005, 2.5)
        else:
            self.d_z0 = None

        if f_woody_init is not None:
            self.d_f_woody[:] = cp.clip(cp.asarray(f_woody_init, dtype=cp.float32).ravel(), 0.0, 1.0)
        else:
            self.d_f_woody.fill(0.0)

        if rs_min_init is not None:
            self.d_rs_min[:] = cp.clip(cp.asarray(rs_min_init, dtype=cp.float32).ravel(), 45.0, 600.0)
        else:
            self.d_rs_min.fill(85.0)

        if urb_frac_init is not None:
            self.d_urb_frac[:] = cp.clip(cp.asarray(urb_frac_init, dtype=cp.float32).ravel(), 0.0, 0.95)
        else:
            self.d_urb_frac.fill(0.0)

        # Spatial maximum snow albedo (SNOALB): use MODIS/static if provided, else derive from f_woody & urb_frac
        if snoalb_init is not None:
            self.d_snoalb[:] = cp.clip(cp.asarray(snoalb_init, dtype=cp.float32).ravel(), 0.25, 0.85)
        else:
            self.d_snoalb[:] = cp.clip(
                (cp.float32(1.0) - self.d_urb_frac) * (cp.float32(0.78) - cp.float32(0.36) * self.d_f_woody)
                + self.d_urb_frac * cp.float32(0.48),
                0.32,
                0.82,
            )

        # Annual mean deep-soil temperature lower BC (SOILTEMP [K])
        if t_deep_init is not None:
            self.d_t_deep = cp.clip(cp.asarray(t_deep_init, dtype=cp.float32).ravel(), 220.0, 315.0)
        else:
            self.d_t_deep = None

        # Reset cumulative precipitation trackers cleanly on init
        self.d_precip_liq_rate.fill(0.0)
        self.d_precip_solid_rate.fill(0.0)
        self.d_precip_hail_rate.fill(0.0)
        self.d_hail_we.fill(0.0)
        self._prev_rain_mm.fill(0.0)
        self._prev_solid_mm.fill(0.0)
        self._prev_conv_sol_mm.fill(0.0)

        # 3. Snowpack (SWE, snow depth, density)
        if snow_we_init is not None:
            d_swe = cp.maximum(cp.asarray(snow_we_init, dtype=cp.float32).ravel(), 0.0)
            d_swe = cp.where(d_fr_land > 0.5, d_swe, 0.0)
            if snow_rho_init is not None:
                d_srho = cp.clip(cp.asarray(snow_rho_init, dtype=cp.float32).ravel(), 70.0, 450.0)
            else:
                # Realistic depth-aware winter snowpack density when only SWE is provided (Global-nest / Historic)
                d_srho = cp.clip(cp.float32(180.0) + cp.float32(1.0) * d_swe, 180.0, 320.0)
            if snow_h_init is not None:
                d_sh_in = cp.maximum(cp.asarray(snow_h_init, dtype=cp.float32).ravel(), 0.0)
                # Keep exact SWE == snow_h * snow_rho consistency at t=0 (eliminates step-1 snow_h jump)
                has_both = (d_swe > 0.05) & (d_sh_in > 1.0e-4)
                d_srho = cp.where(has_both, cp.clip(d_swe / cp.maximum(d_sh_in, 1.0e-4), 70.0, 450.0), d_srho)
            d_sh = cp.where(d_swe > 0.05, d_swe / d_srho, 0.0)
            self.d_snow_we[:] = d_swe
            self.d_snow_rho[:] = cp.where(d_swe > 0.05, d_srho, 150.0)
            self.d_snow_h[:] = d_sh
            self.d_snow_albedo[:] = cp.where(
                self.d_snow_rho > 260.0,
                cp.minimum(cp.float32(0.72), self.d_snoalb),
                self.d_snoalb,
            )
        else:
            if zs_cpu is None:
                zs_cpu = d_zs.get()
            snowline_m = 1350.0 + 1650.0 * seas
            snow_mask = (zs_cpu > snowline_m) & (d_fr_land.get() > 0.5)
            swe_cpu = np.zeros(TOTAL_2D, dtype=np.float32)
            swe_cpu[snow_mask] = np.clip((zs_cpu[snow_mask] - snowline_m) * 0.05, 5.0, 80.0)
            self.d_snow_we[:] = cp.asarray(swe_cpu)
            self.d_snow_rho.fill(150.0)
            self.d_snow_h[:] = self.d_snow_we / self.d_snow_rho
            self.d_snow_albedo[:] = self.d_snoalb
        self.d_snow_t[:] = cp.minimum(self.d_tsk, cp.float32(273.15))
        self.d_snow_liq.fill(0.0)
        self.d_canwat.fill(0.02)  # 0.02 mm trace initial canopy dew

        # Two-tile composite skin temperature consistency on partial melting snow at t=0:
        # ICON-EU's T_G is pinned at 273.15 K whenever any trace snow exists (even 1 cm in +15 C air),
        # whereas our composite LSM skin temperature represents (1 - f_snow)*T_bare + f_snow*T_snow.
        if t2m_init is not None:
            d_t2_init = cp.asarray(t2m_init, dtype=cp.float32).ravel()
            fwc_i = cp.clip(self.d_f_woody, 0.0, 1.0)
            urb_i = cp.clip(self.d_urb_frac, 0.0, 0.95)
            tm_i = cp.clip((cp.float32(0.80) - self.d_snoalb) / cp.float32(0.55), 0.0, 1.0)
            cm_i = cp.maximum(fwc_i, cp.float32(0.75) * tm_i)
            h_crit = cp.float32(0.10) * (cp.float32(1.0) + cp.float32(2.5) * cm_i + cp.float32(1.0) * urb_i)
            f_snow_max = cp.clip((cp.float32(1.0) - cp.float32(0.62) * cm_i) * (cp.float32(1.0) - cp.float32(0.50) * urb_i), 0.15, 1.0)
            f_snow_init = cp.clip(cp.tanh(cp.maximum(self.d_snow_h, 0.0) / h_crit), 0.0, f_snow_max)
            partial_warm_snow = (
                (d_fr_land >= 0.5)
                & (self.d_snow_h > 1.0e-4)
                & (f_snow_init < 0.98)
                & (self.d_tsk <= 273.35)
                & (d_t2_init > 274.15)
            )
            t_comp = (cp.float32(1.0) - f_snow_init) * d_t2_init + f_snow_init * self.d_tsk
            self.d_tsk[:] = cp.where(partial_warm_snow, t_comp, self.d_tsk)

        # 4. 6-Layer Soil Temperature [K]
        # Guard against flat/broadcast soil_t (e.g., legacy Global-nest lbc_t000 where all 6 layers
        # were set to midnight skin temp tg, creating artificial deep permafrost and nocturnal overcooling).
        use_soil_t_direct = False
        if soil_t_init is not None:
            st_in = np.asarray(soil_t_init, dtype=np.float32).reshape(self.nsoil, -1)
            land_np = d_fr_land.get() >= 0.5
            if np.any(land_np):
                col_range = np.ptp(st_in[:, land_np], axis=0)
                deep_spread = float(np.mean(col_range))
                p90_spread = float(np.percentile(col_range, 90))
            else:
                deep_spread = 1.0
                p90_spread = 1.0
            # Season-aware flat-IC detector: tighter near spring/autumn crossover (DOY ~108, ~291)
            # so valid equinoctial ICON-EU/ERA5 profiles are never overwritten.
            seas_amp = abs(float(np.cos(2.0 * np.pi * (float(day_of_year) - 200.0) / 365.25)))
            flat_thresh = 0.05 + 0.15 * seas_amp
            if deep_spread >= flat_thresh or p90_spread >= 0.35:
                use_soil_t_direct = True
                self.d_soil_t[:] = cp.clip(cp.asarray(st_in.ravel(), dtype=cp.float32), 220.0, 330.0)
            else:
                print(
                    f" -> [LSM Guard] Detected flat soil_t IC (mean col range = {deep_spread:.3f} K, p90 = {p90_spread:.3f} K); "
                    f"reconstructing analytical seasonal 6-layer soil profile (DOY={day_of_year:.0f})."
                )

        if not use_soil_t_direct:
            # Analytical 1D heat-equation seasonal soil temperature profile calibrated to European soils:
            # T_soil(z, doy) = T_ann(lat, zs) + A_yr * exp(-z/D_yr) * cos(2*pi*(doy - 200)/365.25 - z/D_yr)
            # blended smoothly with the initial skin temperature near the surface (e-folding ~0.35 m).
            if zs_cpu is None:
                zs_cpu = d_zs.get()
            lat_cpu = getattr(self, "_static_lat_cpu", None)
            if lat_cpu is None or lat_cpu.size != TOTAL_2D:
                lat_cpu = np.full(TOTAL_2D, 50.0, dtype=np.float32)
            t_ann = (281.65 - 0.55 * (lat_cpu - 50.0) - 0.0058 * np.maximum(zs_cpu, 0.0)).astype(np.float32)
            phase0 = float(2.0 * np.pi * (float(day_of_year) - 200.0) / 365.25)
            a_yr = 10.0
            d_yr = 2.60
            d_t_ann = cp.asarray(t_ann, dtype=cp.float32)
            d_is_land = d_fr_land >= 0.5
            for k in range(self.nsoil):
                z_mid = float(self.soil_z_mid[k])
                seas_offset = float(a_yr * np.exp(-z_mid / d_yr) * np.cos(phase0 - z_mid / d_yr))
                t_clim_k = cp.clip(d_t_ann + cp.float32(seas_offset), 240.0, 315.0)
                w_sfc = float(np.exp(-z_mid / 0.55))
                t_land_k = cp.float32(w_sfc) * self.d_tsk + cp.float32(1.0 - w_sfc) * t_clim_k
                k_offset = k * TOTAL_2D
                self.d_soil_t[k_offset : k_offset + TOTAL_2D] = cp.where(d_is_land, t_land_k, self.d_tsk)

        # 4b. Runtime Inland Lake / River Water-Temperature Guard (protects ALL runs & cached LBCs):
        # Any elevated inland water cell (fr_land < 0.5, zs > 15 m ASL) whose initial T_skin deviates by > 3.5 K
        # from local multi-day soil+air equilibrium (e.g., Baltic/Adriatic SST extrapolated inland in legacy LBCs)
        # is reset to realistic local inland water equilibrium (0.75 * soil_t[2] + 0.25 * T2m, clipped [273.5, 305 K]).
        if zs is not None:
            if zs_cpu is None:
                zs_cpu = d_zs.get()
            fl_cpu = d_fr_land.get()
            inland_w_mask = (fl_cpu < 0.5) & (zs_cpu > 15.0)
            land_m_2d = (fl_cpu >= 0.5).reshape(self.ny_stride, self.nx_stride)
            if np.any(inland_w_mask) and np.any(land_m_2d):
                from scipy.ndimage import distance_transform_edt as _edt_lsm
                nn_l = _edt_lsm(~land_m_2d, return_distances=False, return_indices=True)
                st2_2d = self.d_soil_t[2 * TOTAL_2D : 3 * TOTAL_2D].get().reshape(self.ny_stride, self.nx_stride)
                st2_near = st2_2d[nn_l[0], nn_l[1]].ravel()
                if t2m_init is not None:
                    t2_2d = np.asarray(t2m_init, dtype=np.float32).reshape(self.ny_stride, self.nx_stride)
                    t2_near = t2_2d[nn_l[0], nn_l[1]].ravel()
                    t_lake_eq = np.clip(0.75 * st2_near + 0.25 * t2_near, 273.5, 305.0).astype(np.float32)
                else:
                    t_lake_eq = np.clip(st2_near, 273.5, 305.0).astype(np.float32)
                tsk_cpu = self.d_tsk.get()
                bad_inland = inland_w_mask & (np.abs(tsk_cpu - t_lake_eq) > 3.5)
                n_bad_w = int(np.sum(bad_inland))
                if n_bad_w > 0:
                    old_med = float(np.median(tsk_cpu[bad_inland])) - 273.15
                    new_med = float(np.median(t_lake_eq[bad_inland])) - 273.15
                    tsk_cpu[bad_inland] = t_lake_eq[bad_inland]
                    self.d_tsk[:] = cp.asarray(tsk_cpu, dtype=cp.float32)
                    print(
                        f" -> [LSM Inland Water] Corrected {n_bad_w:,} inland lake/river cells (zs>15m) "
                        f"from sea-extrapolated TSK {old_med:.2f} C -> local equilibrium {new_med:.2f} C."
                    )

        # 5. Smooth Continuous 2D Soil Hydraulics + 6-Layer Soil Moisture & Clapeyron-Richards Partitioning
        usda_thsat  = np.array([0.43, 0.395, 0.410, 0.435, 0.485, 0.451, 0.420, 0.477, 0.476, 0.426, 0.492, 0.482, 0.860], dtype=np.float32)
        usda_thfc   = np.array([0.28, 0.135, 0.150, 0.195, 0.255, 0.240, 0.255, 0.322, 0.325, 0.310, 0.370, 0.367, 0.520], dtype=np.float32)
        usda_thwilt = np.array([0.12, 0.068, 0.075, 0.114, 0.130, 0.125, 0.148, 0.197, 0.201, 0.205, 0.250, 0.265, 0.395], dtype=np.float32)
        usda_psisat = np.array([0.35, 0.035, 0.055, 0.147, 0.759, 0.355, 0.135, 0.617, 0.263, 0.098, 0.324, 0.468, 0.100], dtype=np.float32)
        usda_ksat   = np.array([3.5e-6, 1.76e-4, 1.56e-4, 3.47e-5, 7.20e-6, 6.95e-6, 6.30e-6, 1.70e-6, 2.45e-6, 2.17e-6, 1.03e-6, 1.28e-6, 8.00e-6], dtype=np.float32)
        usda_b      = np.array([5.0,  4.05,  4.38,  4.90,  5.30,  5.39,  7.12,  7.75,  8.52,  10.4,  10.4,  11.4,  7.75], dtype=np.float32)

        from scipy.ndimage import gaussian_filter
        has_smooth_hyd = isinstance(soil_hyd_init, dict) and all(
            k in soil_hyd_init for k in ("th_sat", "th_fc", "th_wilt", "psi_sat", "k_sat", "b_exp")
        )
        if has_smooth_hyd:
            self.d_th_sat[:]  = cp.clip(cp.asarray(soil_hyd_init["th_sat"],  dtype=cp.float32).ravel(), 0.35, 0.88)
            self.d_th_fc[:]   = cp.clip(cp.asarray(soil_hyd_init["th_fc"],   dtype=cp.float32).ravel(), 0.10, 0.55)
            self.d_th_wilt[:] = cp.clip(cp.asarray(soil_hyd_init["th_wilt"], dtype=cp.float32).ravel(), 0.04, 0.42)
            self.d_psi_sat[:] = cp.clip(cp.asarray(soil_hyd_init["psi_sat"], dtype=cp.float32).ravel(), 0.02, 1.00)
            self.d_k_sat[:]   = cp.clip(cp.asarray(soil_hyd_init["k_sat"],   dtype=cp.float32).ravel(), 5e-7, 3e-4)
            self.d_b_exp[:]   = cp.clip(cp.asarray(soil_hyd_init["b_exp"],   dtype=cp.float32).ravel(), 3.5, 12.0)
        else:
            st_2d = np.clip(self.d_soil_type.get().reshape(self.ny_stride, self.nx_stride), 1, 12)
            # Smooth discrete 6.5 km nearest-neighbor USDA soil lookup tables (sigma=1.6 cells ~3.2 km)
            # to eliminate coarse staircase cliffs on LH, TSK, and T2 over lowlands.
            sig_s = 1.6
            self.d_th_sat[:]  = cp.asarray(gaussian_filter(usda_thsat[st_2d],  sigma=sig_s, mode="nearest").ravel(), dtype=cp.float32)
            self.d_th_fc[:]   = cp.asarray(gaussian_filter(usda_thfc[st_2d],   sigma=sig_s, mode="nearest").ravel(), dtype=cp.float32)
            self.d_th_wilt[:] = cp.asarray(gaussian_filter(usda_thwilt[st_2d], sigma=sig_s, mode="nearest").ravel(), dtype=cp.float32)
            self.d_psi_sat[:] = cp.asarray(gaussian_filter(usda_psisat[st_2d], sigma=sig_s, mode="nearest").ravel(), dtype=cp.float32)
            log_ksat = gaussian_filter(np.log(usda_ksat[st_2d]), sigma=sig_s, mode="nearest")
            self.d_k_sat[:]   = cp.asarray(np.exp(log_ksat).ravel(), dtype=cp.float32)
            self.d_b_exp[:]   = cp.asarray(gaussian_filter(usda_b[st_2d],      sigma=sig_s, mode="nearest").ravel(), dtype=cp.float32)

        th_sat_2d  = self.d_th_sat
        th_wilt_2d = self.d_th_wilt
        psi_sat_2d = self.d_psi_sat
        b_2d       = self.d_b_exp

        if soil_m_init is not None:
            sm_cpu = np.asarray(soil_m_init, dtype=np.float32).reshape(self.nsoil, self.ny_stride, self.nx_stride)
            if not has_smooth_hyd:
                # Smooth any residual 6.5 km clamping cliffs in legacy lbc_t000.npz soil_m
                sm_cpu = np.stack([gaussian_filter(sm_cpu[k], sigma=1.2, mode="nearest") for k in range(self.nsoil)], axis=0)
            d_sm_in = cp.asarray(sm_cpu.ravel(), dtype=cp.float32)
        else:
            d_sm_in = None
        default_sm = [0.26, 0.27, 0.28, 0.29, 0.30, 0.30]
        for k in range(self.nsoil):
            k_offset = k * TOTAL_2D
            sm_tot = cp.clip(d_sm_in[k_offset : k_offset + TOTAL_2D], 0.03, th_sat_2d) if d_sm_in is not None else cp.full(TOTAL_2D, float(default_sm[k]), dtype=cp.float32)
            t_k = self.d_soil_t[k_offset : k_offset + TOTAL_2D]
            is_frozen = t_k < 273.15
            subzero = cp.maximum(273.15 - t_k, 0.0)
            psi_t = (3.34e5 * subzero) / (GRAV * cp.maximum(t_k, 180.0))
            th_liq_max = th_sat_2d * cp.power(cp.maximum(psi_t / psi_sat_2d, 1.0), -1.0 / b_2d)
            th_liq_max = cp.clip(th_liq_max, cp.minimum(th_wilt_2d, sm_tot), sm_tot)
            liq = cp.where(is_frozen, th_liq_max, sm_tot)
            ice = cp.where(is_frozen, cp.maximum(sm_tot - liq, 0.0), 0.0)
            self.d_soil_m[k_offset : k_offset + TOTAL_2D] = liq
            self.d_soil_ice[k_offset : k_offset + TOTAL_2D] = ice

        # Compute physical initial composite albedo before t=0 RRTMG call (ocean=0.08, bare+moisture, SNOALB-consistent snow)
        # Matches lsm_surface.cu calc_f_snow_regional so t=0 radiation never sees placeholder uniform albedo=0.18!
        d_fwc = cp.clip(self.d_f_woody, 0.0, 1.0)
        d_urb = cp.clip(self.d_urb_frac, 0.0, 0.95)
        d_tm  = cp.clip((cp.float32(0.80) - self.d_snoalb) / cp.float32(0.55), 0.0, 1.0)
        d_cm  = cp.maximum(d_fwc, cp.float32(0.75) * d_tm)
        d_h_crit = cp.float32(0.10) * (cp.float32(1.0) + cp.float32(2.5) * d_cm + cp.float32(1.0) * d_urb)
        d_fs_max = cp.clip((cp.float32(1.0) - cp.float32(0.62) * d_cm) * (cp.float32(1.0) - cp.float32(0.50) * d_urb), 0.15, 1.0)
        d_f_snow = cp.clip(cp.tanh(self.d_snow_h / d_h_crit), 0.0, d_fs_max)
        d_sm0_rel = cp.clip(self.d_soil_m[:TOTAL_2D] / cp.maximum(self.d_th_sat, cp.float32(0.05)), 0.0, 1.0)
        d_alb_bare = cp.clip(
            cp.clip(self.d_albedo_bare, 0.07, 0.42)
            - cp.float32(0.015) * (cp.float32(1.0) - self.d_veg_frac) * d_sm0_rel,
            0.07,
            0.42,
        )
        d_sn_tile_cap = cp.clip(
            (self.d_snoalb - (cp.float32(1.0) - d_fs_max) * d_alb_bare) / cp.maximum(d_fs_max, cp.float32(0.15)),
            0.45,
            0.85,
        )
        d_sn_alb_eff = cp.minimum(self.d_snow_albedo, d_sn_tile_cap)
        d_alb_land = (cp.float32(1.0) - d_f_snow) * d_alb_bare + d_f_snow * d_sn_alb_eff
        d_f_sice = cp.clip((cp.float32(271.85) - self.d_tsk) / cp.float32(0.80), 0.0, 1.0)
        d_alb_sea = (cp.float32(1.0) - d_f_sice) * cp.float32(0.08) + d_f_sice * cp.float32(0.65)
        self.d_albedo[:] = cp.where(d_fr_land >= 0.5, d_alb_land, d_alb_sea)

        used_real = any(x is not None for x in (soil_t_init, soil_m_init, soil_type_init, snow_we_init))
        extra = f" + {highres_desc}" if highres_desc else ""
        print(f" -> LSM initialized ({'real ICON-EU soil/snow ICs' if used_real else 'elevation climatology fallback'}{extra}).")

    def initialize_from_lbc(self, lbc_source, fr_land, zs=None, day_of_year=314.0, static_path=None):
        """
        Convenience initializer reading dynamic soil/snow ICs from lbc_t000.npz and
        high-resolution static land-use (CORINE 100m + WorldCover 10m) & soil hydraulics
        (SoilGrids 250m) from static_processed.npz when available.
        """
        if static_path is None:
            static_path = Path(__file__).resolve().parent.parent.parent / "data" / "static" / STATIC_FILENAME
        static_path = Path(static_path)

        st_lu = {}
        st_sg = {}
        if static_path.exists():
            with np.load(static_path) as sdata:
                if "lat" in sdata:
                    self._static_lat_cpu = sdata["lat"].reshape(TOTAL_2D).astype(np.float32)
                if "soil_thsat" in sdata and "soil_bexp" in sdata:
                    st_sg = {
                        "soil_type": sdata["soil_type"] if "soil_type" in sdata else None,
                        "soil_hyd": {
                            "th_sat": sdata["soil_thsat"],
                            "th_fc": sdata["soil_thfc"],
                            "th_wilt": sdata["soil_thwilt"],
                            "psi_sat": sdata["soil_psisat"],
                            "k_sat": sdata["soil_ksat"],
                            "b_exp": sdata["soil_bexp"],
                        },
                    }
                if "veg_max" in sdata and "rs_min" in sdata and "urb_frac" in sdata:
                    # Smooth Northern Hemisphere seasonal phenology curve (peak ~July 15, min ~Jan 25)
                    # Supports optional 12-month climatologies (veg_monthly/lai_monthly/albedo_monthly) when present.
                    s_doy = float(0.5 * (1.0 - np.cos(2.0 * np.pi * (float(day_of_year) - 25.0) / 365.0)))
                    zs_arr = sdata["zs"].reshape(TOTAL_2D).astype(np.float32) if "zs" in sdata else np.zeros(TOTAL_2D, dtype=np.float32)
                    elev_lag = np.clip((zs_arr - 800.0) / 2200.0, 0.0, 1.0)
                    s_eff = np.clip(s_doy * (1.0 - 0.18 * elev_lag), 0.0, 1.0).astype(np.float32)
                    veg_max = sdata["veg_max"].reshape(TOTAL_2D).astype(np.float32)
                    veg_min = sdata["veg_min"].reshape(TOTAL_2D).astype(np.float32)
                    lai_max = sdata["lai_max"].reshape(TOTAL_2D).astype(np.float32)
                    lai_min = sdata["lai_min"].reshape(TOTAL_2D).astype(np.float32)
                    alb_s   = sdata["albedo_summer"].reshape(TOTAL_2D).astype(np.float32)
                    alb_w   = sdata["albedo_winter"].reshape(TOTAL_2D).astype(np.float32)
                    z0_lu_arr = sdata["z0_lu"].reshape(TOTAL_2D).astype(np.float32) if "z0_lu" in sdata else None
                    urb_arr   = sdata["urb_frac"].reshape(TOTAL_2D).astype(np.float32)
                    f_woody_arr = (
                        np.clip((z0_lu_arr - 0.20) / 0.60, 0.0, 1.0).astype(np.float32)
                        if z0_lu_arr is not None
                        else np.clip((lai_max - 2.0) / 2.5, 0.0, 1.0).astype(np.float32)
                    )
                    snoalb_arr = (
                        sdata["snoalb"].reshape(TOTAL_2D).astype(np.float32)
                        if "snoalb" in sdata
                        else None
                    )
                    if snoalb_arr is None and "lat" in sdata and "lon" in sdata:
                        snoalb_arr = self._sample_modis_snoalb(
                            sdata["lat"].reshape(TOTAL_2D).astype(np.float32),
                            sdata["lon"].reshape(TOTAL_2D).astype(np.float32),
                            f_woody_arr,
                            urb_arr,
                        )
                    # Cache 12-month MODIS+CORINE/WorldCover climatologies when present, else use seasonal curve
                    def _interp_12_init(arr12, doy_val):
                        doy_c = float(doy_val) % 365.0
                        centers = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5], dtype=np.float32)
                        if doy_c < centers[0]:
                            m0, m1, w = 11, 0, (doy_c - (centers[11] - 365.0)) / (centers[0] - (centers[11] - 365.0))
                        elif doy_c >= centers[11]:
                            m0, m1, w = 11, 0, (doy_c - centers[11]) / ((centers[0] + 365.0) - centers[11])
                        else:
                            m0 = int(np.searchsorted(centers, doy_c, side="right") - 1)
                            m1 = (m0 + 1) % 12
                            w = (doy_c - centers[m0]) / (centers[m1] - centers[m0])
                        return ((1.0 - w) * arr12[m0] + w * arr12[m1]).astype(np.float32)

                    if "albedo_monthly" in sdata:
                        self._monthly_alb = sdata["albedo_monthly"].reshape(12, TOTAL_2D).astype(np.float32)
                    if "veg_monthly" in sdata:
                        self._monthly_veg = sdata["veg_monthly"].reshape(12, TOTAL_2D).astype(np.float32)
                    if "lai_monthly" in sdata:
                        self._monthly_lai = sdata["lai_monthly"].reshape(12, TOTAL_2D).astype(np.float32)
                    soiltemp_arr = (
                        sdata["soiltemp"].reshape(TOTAL_2D).astype(np.float32)
                        if "soiltemp" in sdata
                        else None
                    )
                    st_lu = {
                        "veg_frac": _interp_12_init(self._monthly_veg, day_of_year) if self._monthly_veg is not None else (veg_min + s_eff * (veg_max - veg_min)),
                        "lai": _interp_12_init(self._monthly_lai, day_of_year) if self._monthly_lai is not None else (lai_min + s_eff * (lai_max - lai_min)),
                        "albedo_bare": _interp_12_init(self._monthly_alb, day_of_year) if self._monthly_alb is not None else (alb_w + s_eff * (alb_s - alb_w)),
                        "z0": sdata["z0"].reshape(TOTAL_2D).astype(np.float32) if "z0" in sdata else None,
                        "rs_min": sdata["rs_min"].reshape(TOTAL_2D).astype(np.float32),
                        "urb_frac": urb_arr,
                        "f_woody": f_woody_arr,
                        "snoalb": snoalb_arr,
                        "soiltemp": soiltemp_arr,
                    }
                    self._seasonal_bounds = (veg_min, veg_max, lai_min, lai_max, alb_w, alb_s, elev_lag)

        hr_tags = []
        if st_lu:
            hr_tags.append("CORINE 100m + WorldCover 10m")
        if st_sg:
            hr_tags.append("SoilGrids 250m")
        highres_desc = " & ".join(hr_tags) if hr_tags else None

        def _smi_to_vol(smi_6, wp, fc, sat):
            wp2  = np.asarray(wp,  dtype=np.float32).reshape(1, -1)
            fc2  = np.asarray(fc,  dtype=np.float32).reshape(1, -1)
            sat2 = np.asarray(sat, dtype=np.float32).reshape(1, -1)
            ad2  = np.maximum(0.35 * wp2, 0.015)
            s = np.asarray(smi_6, dtype=np.float32).reshape(self.nsoil, -1)
            th_lo  = wp2 + s * np.maximum(wp2 - ad2, 1.0e-3)
            th_mid = wp2 + s * np.maximum(fc2 - wp2, 1.0e-3)
            th_hi  = fc2 + (s - 1.0) * np.maximum(sat2 - fc2, 1.0e-3)
            return np.clip(np.where(s < 0.0, th_lo, np.where(s <= 1.0, th_mid, th_hi)), 0.03, sat2).astype(np.float32)

        def _load(d):
            soil_hyd = st_sg["soil_hyd"] if st_sg else (
                {
                    "th_sat": d["soil_thsat"],
                    "th_fc": d["soil_thfc"],
                    "th_wilt": d["soil_thwilt"],
                    "psi_sat": d["soil_psisat"],
                    "k_sat": d["soil_ksat"],
                    "b_exp": d["soil_bexp"],
                } if "soil_thsat" in d else None
            )
            soil_type = st_sg["soil_type"] if (st_sg and st_sg.get("soil_type") is not None) else (
                d["soil_type"] if "soil_type" in d else None
            )

            # Texture-consistent soil moisture initialization (SMI transfer onto target SoilGrids hydraulics):
            # 1) External historic reanalyses/NWP ('soil_source' or historic path tag): map raw soil_m via
            #    source LSM native hydraulics -> SMI -> SoilGrids (takes precedence over cached historic soil_smi
            #    so updated calibration applies automatically; leaves SoilGrids-to-SoilGrids EU/LES nests untouched!)
            # 2) Native ICON-EU TERRA SMI ('soil_smi') saved by lbc_pipeline.py
            # 3) Legacy ICON-EU lbc_t000.npz without 'soil_smi': convert via ICON's own hydraulics -> SMI -> SoilGrids
            soil_m_use = d["soil_m"] if "soil_m" in d else None
            if soil_hyd is not None:
                _ext_hyd = {
                    "gfs":     (0.095, 0.305, 0.450),  # GFS Noah-MP STATSGO Europe loam
                    "gfs_anl": (0.095, 0.305, 0.450),  # GFS f000 analysis (Noah-MP)
                    "fnl":     (0.095, 0.305, 0.450),  # NCEP GDAS/FNL Final Analysis (Noah/Noah-MP)
                    "20crv3":  (0.100, 0.310, 0.450),  # NOAA 20CRv3 Noah
                    "cerra":   (0.170, 0.335, 0.460),  # CERRA SURFEX/ISBA Europe loam
                    "era5":    (0.171, 0.323, 0.439),  # ECMWF HTESSEL medium loam (IFS Table 8.8)
                }
                src_hint = str(d["soil_source"]).strip().lower() if "soil_source" in d else ""
                if not src_hint and ("soil_smi" not in d) and isinstance(lbc_source, (str, os.PathLike)):
                    p_low = str(lbc_source).replace("\\", "/").lower()
                    # Never remap SoilGrids-to-SoilGrids CZ-NM child nests (LES/inner nests whose parent NC filename contains _cerra_/_gfs_)
                    if ("/les/" not in p_low) and ("/cznm_" not in p_low):
                        for tag in ("gfs_anl", "gfs", "fnl", "20crv3", "cerra", "era5"):
                            if f"_{tag}_" in p_low or f"/{tag}/" in p_low:
                                src_hint = tag
                                break

                if st_sg and soil_m_use is not None and src_hint in _ext_hyd:
                    wp_s, fc_s, sat_s = _ext_hyd[src_hint]
                    ad_s = max(0.35 * wp_s, 0.015)
                    sm_i = np.asarray(soil_m_use, dtype=np.float32).reshape(self.nsoil, -1)
                    s_lo = -(wp_s - sm_i) / max(wp_s - ad_s, 1.0e-3)
                    s_mid = (sm_i - wp_s) / max(fc_s - wp_s, 1.0e-3)
                    s_hi = 1.0 + (sm_i - fc_s) / max(sat_s - fc_s, 1.0e-3)
                    smi_est = np.clip(np.where(sm_i < wp_s, s_lo, np.where(sm_i <= fc_s, s_mid, s_hi)), -1.0, 2.0)
                    soil_m_use = _smi_to_vol(smi_est, soil_hyd["th_wilt"], soil_hyd["th_fc"], soil_hyd["th_sat"])
                    print(f" -> [LSM SMI] Remapped {src_hint.upper()} volumetric soil_m -> SoilGrids hydraulics (wp={wp_s:.3f}, fc={fc_s:.3f}).")
                elif "soil_smi" in d:
                    soil_m_use = _smi_to_vol(d["soil_smi"], soil_hyd["th_wilt"], soil_hyd["th_fc"], soil_hyd["th_sat"])
                elif st_sg and soil_m_use is not None and "soil_thwilt" in d and "soil_thfc" in d and "soil_thsat" in d:
                    wp_i  = np.asarray(d["soil_thwilt"], dtype=np.float32).reshape(1, -1)
                    fc_i  = np.asarray(d["soil_thfc"],   dtype=np.float32).reshape(1, -1)
                    sat_i = np.asarray(d["soil_thsat"],  dtype=np.float32).reshape(1, -1)
                    ad_i  = np.maximum(0.35 * wp_i, 0.015)
                    sm_i  = np.asarray(soil_m_use, dtype=np.float32).reshape(self.nsoil, -1)
                    s_lo  = -(wp_i - sm_i) / np.maximum(wp_i - ad_i, 1.0e-3)
                    s_mid = (sm_i - wp_i) / np.maximum(fc_i - wp_i, 1.0e-3)
                    s_hi  = 1.0 + (sm_i - fc_i) / np.maximum(sat_i - fc_i, 1.0e-3)
                    smi_est = np.clip(np.where(sm_i < wp_i, s_lo, np.where(sm_i <= fc_i, s_mid, s_hi)), -1.0, 2.0)
                    soil_m_use = _smi_to_vol(smi_est, soil_hyd["th_wilt"], soil_hyd["th_fc"], soil_hyd["th_sat"])

            self.initialize_soil_state(
                tg_init=d["tg"],
                fr_land=fr_land,
                zs=zs,
                t2m_init=d["t2m"] if "t2m" in d else None,
                soil_t_init=d["soil_t"] if "soil_t" in d else None,
                soil_m_init=soil_m_use,
                soil_type_init=soil_type,
                soil_hyd_init=soil_hyd,
                veg_frac_init=st_lu["veg_frac"] if st_lu else (d["veg_frac"] if "veg_frac" in d else None),
                lai_init=st_lu["lai"] if st_lu else (d["lai"] if "lai" in d else None),
                snow_we_init=d["snow_we"] if "snow_we" in d else None,
                snow_h_init=d["snow_h"] if "snow_h" in d else None,
                snow_rho_init=d["snow_rho"] if "snow_rho" in d else None,
                albedo_bare_init=st_lu["albedo_bare"] if st_lu else (d["albedo_bare"] if "albedo_bare" in d else None),
                z0_init=st_lu["z0"] if (st_lu and st_lu.get("z0") is not None) else (d["z0"] if "z0" in d else None),
                rs_min_init=st_lu["rs_min"] if st_lu else None,
                urb_frac_init=st_lu["urb_frac"] if st_lu else None,
                f_woody_init=st_lu["f_woody"] if st_lu else None,
                snoalb_init=st_lu["snoalb"] if st_lu else None,
                t_deep_init=st_lu.get("soiltemp") if st_lu else None,
                day_of_year=day_of_year,
                highres_desc=highres_desc,
            )

        if isinstance(lbc_source, (str, os.PathLike)):
            with np.load(lbc_source) as d:
                _load(d)
        else:
            _load(lbc_source)

    @staticmethod
    def _opt_ptr(arr):
        return arr if arr is not None else np.uintp(0)

    @staticmethod
    def _sample_modis_snoalb(lat_cpu, lon_cpu, f_woody_cpu, urb_cpu):
        """
        Fuses MODIS maximum snow albedo (maxsnowalb_modis.tar.bz2, 0.05 deg) when available
        with high-resolution CORINE/WorldCover f_woody & urb_frac canopy masking.
        Falls back cleanly to pure high-res f_woody/urb_frac parameterization if archive is absent.
        """
        # High-res structural fallback / urban refinement (prevents flat 0.84 over dark forests & cities)
        sn_hi = np.clip(
            (1.0 - urb_cpu) * (0.78 - 0.36 * f_woody_cpu) + urb_cpu * 0.48,
            0.32,
            0.82,
        ).astype(np.float32)

        from src.platform_paths import default_static_cache_root
        tar_path = default_static_cache_root() / "wps_modis" / "maxsnowalb_modis.tar.bz2"
        if not tar_path.exists():
            tar_path = Path(__file__).resolve().parents[3] / "Global" / "output" / "maxsnowalb_modis.tar.bz2"
        if not tar_path.exists():
            return sn_hi

        try:
            import tarfile
            lat_min, lat_max = float(np.nanmin(lat_cpu)), float(np.nanmax(lat_cpu))
            lon_min, lon_max = float(np.nanmin(lon_cpu)), float(np.nanmax(lon_cpu))
            nlat, nlon = 3600, 7200
            # Tile bounds in top->bottom row order (row 0 = 89.975 N, col 0 = -179.975 W)
            r0 = int(np.clip(np.floor((89.975 - (lat_max + 0.25)) / 0.05), 0, nlat - 1))
            r1 = int(np.clip(np.ceil((89.975 - (lat_min - 0.25)) / 0.05), 0, nlat))
            c0 = int(np.clip(np.floor((lon_min - 0.25 + 179.975) / 0.05), 0, nlon - 1))
            c1 = int(np.clip(np.ceil((lon_max + 0.25 + 179.975) / 0.05), 0, nlon))
            if r1 <= r0 or c1 <= c0 or (lon_max - lon_min) > 180.0:
                return sn_hi

            sub = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
            with tarfile.open(tar_path, "r:bz2") as tar:
                for m in tar.getmembers():
                    if not m.isfile() or m.name.endswith("index"):
                        continue
                    base = m.name.split("/")[-1]
                    if "." not in base:
                        continue
                    px, py = base.split(".")
                    tx0, tx1 = int(px.split("-")[0]) - 1, int(px.split("-")[1])
                    ty0, ty1 = int(py.split("-")[0]) - 1, int(py.split("-")[1])
                    if tx1 <= c0 or tx0 >= c1 or ty1 <= r0 or ty0 >= r1:
                        continue
                    raw = np.frombuffer(tar.extractfile(m).read(), dtype=">i2").reshape(1206, 1206)[3:-3, 3:-3]
                    oy0, oy1 = max(ty0, r0), min(ty1, r1)
                    ox0, ox1 = max(tx0, c0), min(tx1, c1)
                    tile_sl = raw[oy0 - ty0 : oy1 - ty0, ox0 - tx0 : ox1 - tx0]
                    sub[oy0 - r0 : oy1 - r0, ox0 - c0 : ox1 - c0] = np.where(
                        (tile_sl > 0) & (tile_sl <= 10000),
                        tile_sl.astype(np.float32) * 0.0001,
                        np.nan,
                    )

            # Bilinear sample from top->bottom patch
            fi = np.clip((89.975 - lat_cpu) / 0.05 - r0, 0.0, float(sub.shape[0] - 1) - 1e-4)
            fj = np.clip((lon_cpu + 179.975) / 0.05 - c0, 0.0, float(sub.shape[1] - 1) - 1e-4)
            i0 = np.floor(fi).astype(np.int32); j0 = np.floor(fj).astype(np.int32)
            i1 = np.minimum(i0 + 1, sub.shape[0] - 1); j1 = np.minimum(j0 + 1, sub.shape[1] - 1)
            wy = (fi - i0).astype(np.float32); wx = (fj - j0).astype(np.float32)
            val = np.isfinite(sub)
            sc = np.where(val, sub, 0.0)
            mc = val.astype(np.float32)
            w00 = (1 - wx) * (1 - wy); w10 = wx * (1 - wy); w01 = (1 - wx) * wy; w11 = wx * wy
            num = w00 * sc[i0, j0] + w10 * sc[i0, j1] + w01 * sc[i1, j0] + w11 * sc[i1, j1]
            den = w00 * mc[i0, j0] + w10 * mc[i0, j1] + w01 * mc[i1, j0] + w11 * mc[i1, j1]
            sn_modis = np.where(den > 0.1, num / np.maximum(den, 1e-4), sn_hi)
            # Blend 60% MODIS regional truth + 40% high-res CORINE/WorldCover urban/forest sharpness
            sn_fused = np.clip(0.60 * sn_modis + 0.40 * sn_hi, 0.28, 0.84).astype(np.float32)
            return sn_fused
        except Exception as exc:
            print(f" -> [LSM] MODIS SNOALB sampling skipped ({exc}); using high-res f_woody/urb_frac SNOALB.")
            return sn_hi

    def update_season(self, day_of_year: float):
        """Updates seasonal vegetation fraction, LAI, and snow-free bare albedo (12-mo if cached, else DOY curve)."""
        doy = float(day_of_year) % 365.0
        centers = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0, 288.5, 319.0, 349.5], dtype=np.float32)

        def _interp_12(arr12):
            if doy < centers[0]:
                m0, m1, w = 11, 0, (doy - (centers[11] - 365.0)) / (centers[0] - (centers[11] - 365.0))
            elif doy >= centers[11]:
                m0, m1, w = 11, 0, (doy - centers[11]) / ((centers[0] + 365.0) - centers[11])
            else:
                m0 = int(np.searchsorted(centers, doy, side="right") - 1)
                m1 = (m0 + 1) % 12
                w = (doy - centers[m0]) / (centers[m1] - centers[m0])
            return ((1.0 - w) * arr12[m0] + w * arr12[m1]).astype(np.float32)

        if self._monthly_alb is not None:
            self.d_albedo_bare[:] = cp.clip(cp.asarray(_interp_12(self._monthly_alb)), 0.07, 0.42)
        if self._monthly_veg is not None:
            self.d_veg_frac[:] = cp.clip(cp.asarray(_interp_12(self._monthly_veg)), 0.0, 1.0)
        if self._monthly_lai is not None:
            self.d_lai[:] = cp.clip(cp.asarray(_interp_12(self._monthly_lai)), 0.05, 6.0)
        if hasattr(self, "_seasonal_bounds") and self._monthly_alb is None:
            veg_min, veg_max, lai_min, lai_max, alb_w, alb_s, elev_lag = self._seasonal_bounds
            s_doy = float(0.5 * (1.0 - np.cos(2.0 * np.pi * (doy - 25.0) / 365.0)))
            s_eff = np.clip(s_doy * (1.0 - 0.18 * elev_lag), 0.0, 1.0).astype(np.float32)
            self.d_veg_frac[:] = cp.clip(cp.asarray(veg_min + s_eff * (veg_max - veg_min)), 0.0, 1.0)
            self.d_lai[:] = cp.clip(cp.asarray(lai_min + s_eff * (lai_max - lai_min)), 0.05, 6.0)
            self.d_albedo_bare[:] = cp.clip(cp.asarray(alb_w + s_eff * (alb_s - alb_w)), 0.07, 0.42)

    def compute_solar_radiation(self, d_lat, d_lon, hour_utc=12.0, day_of_year=314):
        """
        Computes solar zenith angle and clear-sky shortwave/longwave downward fluxes.
        Day 314 = November 10.
        """
        gamma = 2.0 * np.pi * (day_of_year - 1) / 365.0
        delta = (
            0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2.0 * gamma)
            + 0.000907 * np.sin(2.0 * gamma)
        )

        d_lat_rad = cp.deg2rad(d_lat.ravel())
        d_lon_rad = cp.deg2rad(d_lon.ravel())
        hour_angle = cp.deg2rad((hour_utc - 12.0) * 15.0) + d_lon_rad

        cos_z = cp.sin(d_lat_rad) * np.sin(delta) + cp.cos(d_lat_rad) * np.cos(delta) * cp.cos(hour_angle)
        cos_z = cp.maximum(cos_z, 0.0)

        s0 = 1361.0
        tau_atm = 0.70
        self.d_swdown[:] = s0 * tau_atm * cos_z

        sigma = 5.670374e-8
        eps_atm = 0.78
        t_ref = cp.maximum(self.d_tsk, 250.0)
        self.d_lwdown[:] = eps_atm * sigma * (t_ref ** 4)

    def step(
        self,
        dt,
        d_u,
        d_v,
        d_th,
        d_th_base,
        d_qv,
        d_p_prime,
        d_p_base,
        d_psfc,
        d_z3d_w,
        d_z0,
        d_fr_land,
        apply_tendencies=True,
        d_rain_acc=None,
        d_rainc_acc=None,
        d_snow_acc=None,
        d_graup_acc=None,
        d_hail_acc=None,
        d_gsw=None,
        d_uml=None,
        d_vml=None,
    ):
        """
        Executes one complete Land Surface Model & Surface Layer time step.
        """
        inv_dt = np.float32(1.0 / max(float(dt), 1.0e-3))
        if d_rain_acc is not None or d_rainc_acc is not None:
            tot_liq = cp.zeros(TOTAL_2D, dtype=cp.float32)
            if d_rain_acc is not None:
                tot_liq += d_rain_acc
            if d_rainc_acc is not None:
                tot_liq += d_rainc_acc
            self.d_precip_liq_rate[:] = cp.maximum(tot_liq - self._prev_rain_mm, 0.0) * inv_dt
            self._prev_rain_mm[:] = tot_liq
        else:
            self.d_precip_liq_rate.fill(0.0)

        # Separate synoptic snow (d_precip_solid_rate) from convective hail+graupel (d_precip_hail_rate):
        # lsm_surface.cu merges hail/graupel into snowpack on cold ground and melts it via a physical
        # prognostic surface hail reservoir (d_hail_we) with finite heat-transfer rate on warm ground!
        if d_snow_acc is not None:
            snow_rate = cp.maximum(d_snow_acc - self._prev_solid_mm, 0.0) * inv_dt
            self._prev_solid_mm[:] = d_snow_acc
            self.d_precip_solid_rate[:] = snow_rate
        else:
            self.d_precip_solid_rate.fill(0.0)

        if d_graup_acc is not None or d_hail_acc is not None:
            tot_conv_sol = cp.zeros(TOTAL_2D, dtype=cp.float32)
            if d_graup_acc is not None:
                tot_conv_sol += d_graup_acc
            if d_hail_acc is not None:
                tot_conv_sol += d_hail_acc
            conv_sol_rate = cp.maximum(tot_conv_sol - self._prev_conv_sol_mm, 0.0) * inv_dt
            self._prev_conv_sol_mm[:] = tot_conv_sol
            self.d_precip_hail_rate[:] = conv_sol_rate
        else:
            self.d_precip_hail_rate.fill(0.0)

        z0_eff = d_z0 if d_z0 is not None else self.d_z0

        # Step 1: Surface layer Monin-Obukhov similarity with Jarvis-Stewart stomatal resistance
        self.k_sfc_layer(
            self.blocks_2d, self.threads_2d,
            (
                d_u, d_v, d_th, d_th_base, d_qv,
                d_p_prime, d_p_base, d_psfc, d_z3d_w,
                self.d_tsk, z0_eff, d_fr_land,
                self.d_veg_frac, self.d_lai,
                self.d_soil_m, self.d_soil_ice,
                self.d_canwat, self.d_snow_we, self.d_snow_h, self.d_snow_albedo,
                self.d_albedo_bare,
                self.d_swdown, self.d_soil_type,
                self.d_th_sat, self.d_th_fc, self.d_th_wilt,
                self.d_rs_min, self.d_urb_frac,
                self.d_ustar, self.d_cd, self.d_ch,
                self.d_tau_x, self.d_tau_y,
                self.d_hfx, self.d_qfx,
                self.d_edir, self.d_ecan, self.d_etran,
                self.d_albedo,
                self.d_t2m, self.d_q2m,
                self.d_u10m, self.d_v10m,
                self.d_f_woody,
                self.d_hfx_sfc,
                d_uml if d_uml is not None else np.uintp(0),
                d_vml if d_vml is not None else np.uintp(0),
                self.d_snoalb,
            )
        )

        # Step 2: 6-layer Soil heat & moisture diffusion with freeze/thaw, snowpack mass/energy balance
        self.k_soil_diff(
            self.blocks_2d, self.threads_2d,
            (
                self.d_tsk, self.d_soil_t, self.d_soil_m, self.d_soil_ice,
                self.d_snow_we, self.d_snow_h, self.d_snow_rho, self.d_snow_albedo,
                self.d_canwat, self.d_runoff_sfc, self.d_runoff_sub,
                self.d_hfx, self.d_qfx,
                self.d_edir, self.d_ecan, self.d_etran,
                self.d_albedo, d_psfc,
                d_fr_land, self.d_soil_type,
                self.d_th_sat, self.d_th_fc, self.d_th_wilt,
                self.d_psi_sat, self.d_k_sat, self.d_b_exp,
                self.d_swdown, self.d_lwdown,
                self.d_veg_frac, self.d_lai,
                self.d_precip_liq_rate, self.d_precip_solid_rate,
                self.d_urb_frac,
                self.d_ch, self.d_cd, self.d_ustar,
                d_gsw if d_gsw is not None else np.uintp(0),
                np.float32(dt),
                self.d_f_woody, self.d_snow_t, self.d_snow_liq,
                self.d_snoalb,
                self.d_t_deep if self.d_t_deep is not None else np.uintp(0),
                self.d_precip_hail_rate,
                self.d_hail_we,
            )
        )

        # Step 3: Couple surface momentum drag & fluxes to atmospheric layer 0
        if apply_tendencies:
            self.k_apply_tend(
                self.blocks_2d, self.threads_2d,
                (
                    d_u, d_v, d_th, d_qv,
                    self.d_tau_x, self.d_tau_y,
                    self.d_hfx, self.d_qfx,
                    d_z3d_w, d_p_base, d_p_prime, d_th_base,
                    np.float32(dt)
                )
            )

    def get_diagnostics(self):
        """Returns statistical diagnostics of the full LSM state."""
        return {
            "tsk_min": float(cp.min(self.d_tsk)),
            "tsk_mean": float(cp.mean(self.d_tsk)),
            "tsk_max": float(cp.max(self.d_tsk)),
            "hfx_mean": float(cp.mean(self.d_hfx)),
            "hfx_max": float(cp.max(self.d_hfx)),
            "qfx_mean": float(cp.mean(self.d_qfx)),
            "qfx_max": float(cp.max(self.d_qfx)),
            "edir_mean": float(cp.mean(self.d_edir)),
            "etran_mean": float(cp.mean(self.d_etran)),
            "snow_we_max": float(cp.max(self.d_snow_we)),
            "snow_h_max": float(cp.max(self.d_snow_h)),
            "soil_ice_max": float(cp.max(self.d_soil_ice)),
            "runoff_sfc_max": float(cp.max(self.d_runoff_sfc)),
            "runoff_sub_max": float(cp.max(self.d_runoff_sub)),
        }
