// src/lsm_surface.cu - CZ-NM Regional: Full Multi-Layer Land Surface Model (LSM) & Surface Layer Engine
// Complete Operational NWP Formulation:
// 1. Monin-Obukhov Similarity Surface Layer (u*, Cd, Ch, tau_x, tau_y, H, LE, T2m, Q2m, U10m, V10m)
// 2. Jarvis-Stewart Canopy Stomatal Resistance & 3-Way Partitioned Evapotranspiration:
//    - Direct bare soil evaporation (E_dir) from top 2 cm layer (Layer 0)
//    - Canopy intercepted water evaporation (E_can)
//    - Canopy plant transpiration (E_trans) regulated by solar PAR, VPD, air temp, and root moisture stress
// 3. Complete Snowpack Energy & Mass Balance:
//    - Prognostic Snow Water Equivalent (SWE), Snow Depth (h_snow), Snow Density (compaction/aging), Snow Albedo
//    - Snow cover fraction f_snow, surface albedo blending, snow melt thermodynamics (T_skin <= 273.15K)
// 4. 6-Layer Soil Thermodynamics with Freeze/Thaw Phase Change (Layer 1 = 2 cm, Total = 2.10 m):
//    - Supercooled liquid water retention (Clapeyron-Richards relation)
//    - Apparent heat capacity with latent heat of fusion (Lf = 3.34e5 J/kg)
//    - Blended soil thermal conductivity (Johansen / Farouki with ice enhancement)
//    - Register-level Thomas tridiagonal solver
// 5. 6-Layer Non-Linear Richards Equation Soil Moisture Transport:
//    - 12 USDA Soil Texture Classes with Clapp-Hornberger non-linear parameters (b, Ksat, psisat, thetasat, etc.)
//    - Ice impedance factor on hydraulic conductivity and diffusivity
//    - Infiltration capacity and surface runoff (Horton runoff)
//    - Root-zone transpiration extraction
//    - Bottom gravitational drainage runoff (z = 2.10 m)

#include "common.cuh"

extern "C" {

// ==============================================================================
// SOIL CONSTANTS & LAYER SPECIFICATIONS (6 Layers, Layer 1 = 2 cm)
// ==============================================================================
__constant__ float C_SOIL_DZ[6]     = {0.02f, 0.06f, 0.14f, 0.30f, 0.58f, 1.00f}; // Layer thickness [m]
__constant__ float C_SOIL_ZMID[6]   = {0.01f, 0.05f, 0.15f, 0.37f, 0.81f, 1.60f}; // Midpoint depth [m]
__constant__ float C_SOIL_DZMID[5]  = {0.04f, 0.10f, 0.22f, 0.44f, 0.79f};       // Distance between midpoints [m]
__constant__ float C_ROOT_FRAC[6]   = {0.30f, 0.35f, 0.25f, 0.10f, 0.00f, 0.00f}; // Root distribution

/**
 * Device Helper: Tetens Saturation Vapor Pressure and Specific Humidity
 */
__device__ inline float calc_esat(float t_k) {
    float tc = fminf(fmaxf(t_k - 273.15f, -90.0f), 60.0f);
    return 611.2f * expf((17.67f * tc) / (tc + 243.5f)); // Pa (liquid water)
}

__device__ inline float calc_esat_ice(float t_k) {
    float t_cl = fminf(fmaxf(t_k, 160.0f), 273.15f);
    float tc = t_cl - 273.15f;
    return 611.2f * expf((21.875f * tc) / (t_cl - 7.66f)); // Pa (ice/snow)
}

__device__ inline float calc_qsat(float esat, float p_pa) {
    return (0.622f * esat) / fmaxf(p_pa - 0.378f * esat, 1000.0f);
}

__device__ inline float calc_desat_dt(float t_k, float esat) {
    float tc = fminf(fmaxf(t_k - 273.15f, -90.0f), 60.0f);
    float denom = tc + 243.5f;
    return esat * (17.67f * 243.5f) / (denom * denom);
}

__device__ inline float calc_f_snow_regional(
    float sn_h,
    float fw,
    float snoalb_val = 0.78f,
    float urb_f = 0.0f
) {
    float h = fmaxf(sn_h, 0.0f);
    if (h <= 1.0e-5f) return 0.0f;
    float fwc  = fminf(fmaxf(fw, 0.0f), 1.0f);
    float urbc = fminf(fmaxf(urb_f, 0.0f), 0.95f);
    // Physical subgrid canopy & complex-terrain snow-cover fraction (ECMWF HTESSEL / CLM5 / Noah-MP):
    // - Flat bare plains (fw=0, snoalb~0.80): h_crit = 10 cm (HTESSEL standard), f_snow_max = 1.00.
    // - Forested & Alpine terrain (protruding canopies, rocky ridges, sunny slopes inferred from f_woody
    //   and MODIS SNOALB): larger h_crit (20-35 cm) and lower f_snow_max so unclamped canopy/bare tiles
    //   warm freely above 0 C in winter sunshine instead of clamping composite T_skin to 0 C.
    float terrain_mask = fminf(fmaxf((0.80f - snoalb_val) / 0.55f, 0.0f), 1.0f);
    float canopy_mask  = fmaxf(fwc, 0.75f * terrain_mask);
    float h_crit       = 0.10f * (1.0f + 2.5f * canopy_mask + 1.0f * urbc);
    float f_snow_max   = (1.0f - 0.62f * canopy_mask) * (1.0f - 0.50f * urbc);
    f_snow_max         = fminf(fmaxf(f_snow_max, 0.15f), 1.0f);
    return fminf(fmaxf(tanhf(h / h_crit), 0.0f), f_snow_max);
}

__device__ inline float calc_f_snow_max_regional(float fw, float snoalb_val = 0.78f, float urb_f = 0.0f) {
    float fwc  = fminf(fmaxf(fw, 0.0f), 1.0f);
    float urbc = fminf(fmaxf(urb_f, 0.0f), 0.95f);
    float terrain_mask = fminf(fmaxf((0.80f - snoalb_val) / 0.55f, 0.0f), 1.0f);
    float canopy_mask  = fmaxf(fwc, 0.75f * terrain_mask);
    return fminf(fmaxf((1.0f - 0.62f * canopy_mask) * (1.0f - 0.50f * urbc), 0.15f), 1.0f);
}

/**
 * Kernel 1: kernel_surface_layer_monin_obukhov
 * Computes Monin-Obukhov similarity between lowest atmospheric level (k=0) and surface.
 * Incorporates:
 * - Snow cover fraction f_snow and dynamic surface albedo
 * - Jarvis-Stewart bulk canopy stomatal resistance Rs
 * - 3-Way partitioned evapotranspiration: E_dir, E_can, E_trans, E_subl
 * - Surface momentum stresses and 2m/10m diagnostic variables
 */
__global__ void kernel_surface_layer_monin_obukhov(
    const float* __restrict__ u_atm,        // [TOTAL_3D]
    const float* __restrict__ v_atm,        // [TOTAL_3D]
    const float* __restrict__ th_atm,       // [TOTAL_3D] Potential temperature perturbation / total
    const float* __restrict__ th_base,      // [TOTAL_3D] Base potential temperature
    const float* __restrict__ qv_atm,       // [TOTAL_3D] Specific humidity
    const float* __restrict__ p_atm,        // [TOTAL_3D] Perturbation pressure
    const float* __restrict__ p_base,       // [TOTAL_3D] Base pressure
    const float* __restrict__ psfc,         // [TOTAL_2D] Surface pressure
    const float* __restrict__ z3d_w,        // [TOTAL_3D] Staggered vertical heights
    const float* __restrict__ tsk,          // [TOTAL_2D] Surface skin temperature [K]
    const float* __restrict__ z0_in,        // [TOTAL_2D] Surface roughness length [m]
    const float* __restrict__ fr_land,      // [TOTAL_2D] Land fraction [0..1]
    const float* __restrict__ veg_frac,     // [TOTAL_2D] Green vegetation fraction [0..1]
    const float* __restrict__ lai_in,       // [TOTAL_2D] Leaf Area Index [m^2/m^2]
    const float* __restrict__ soil_theta_liq,// [NSOIL * TOTAL_2D] Liquid soil moisture
    const float* __restrict__ soil_theta_ice,// [NSOIL * TOTAL_2D] Soil ice content
    const float* __restrict__ canwat,       // [TOTAL_2D] Canopy intercepted water [kg/m^2]
    const float* __restrict__ snow_we,      // [TOTAL_2D] Snow water equivalent [kg/m^2]
    const float* __restrict__ snow_h,       // [TOTAL_2D] Physical snow depth [m]
    const float* __restrict__ snow_albedo,  // [TOTAL_2D] Snow albedo [0.55 .. 0.85]
    const float* __restrict__ albedo_bare_in,// [TOTAL_2D] Snow-free seasonal background albedo (nullable)
    const float* __restrict__ swdown,       // [TOTAL_2D] Downwelling solar flux [W/m^2]
    const int*   __restrict__ soil_type,    // [TOTAL_2D] USDA soil texture class (1..12)
    const float* __restrict__ th_sat_in,    // [TOTAL_2D] Smooth continuous theta_sat (nullable)
    const float* __restrict__ th_fc_in,     // [TOTAL_2D] Smooth continuous theta_fc (nullable)
    const float* __restrict__ th_wilt_in,   // [TOTAL_2D] Smooth continuous theta_wilt (nullable)
    const float* __restrict__ rs_min_in,    // [TOTAL_2D] Land-use stomatal rs_min [s/m] (nullable)
    const float* __restrict__ urb_frac_in,  // [TOTAL_2D] Urban impervious fraction [0..1] (nullable)
    float* __restrict__ ustar,              // [TOTAL_2D] Friction velocity u* [m/s]
    float* __restrict__ cd_out,             // [TOTAL_2D] Drag coefficient Cd
    float* __restrict__ ch_out,             // [TOTAL_2D] Heat exchange coefficient Ch
    float* __restrict__ tau_x,              // [TOTAL_2D] Surface stress x [N/m^2]
    float* __restrict__ tau_y,              // [TOTAL_2D] Surface stress y [N/m^2]
    float* __restrict__ hfx,                // [TOTAL_2D] Upward sensible heat flux [W/m^2]
    float* __restrict__ qfx,                // [TOTAL_2D] Upward latent heat flux [W/m^2]
    float* __restrict__ edir_out,           // [TOTAL_2D] Direct bare soil evaporation [W/m^2]
    float* __restrict__ ecan_out,           // [TOTAL_2D] Canopy intercepted evaporation [W/m^2]
    float* __restrict__ etran_out,          // [TOTAL_2D] Canopy transpiration [W/m^2]
    float* __restrict__ albedo_out,         // [TOTAL_2D] Effective surface albedo
    float* __restrict__ t2m,                // [TOTAL_2D] 2-meter temperature [K]
    float* __restrict__ q2m,                // [TOTAL_2D] 2-meter specific humidity [kg/kg]
    float* __restrict__ u10m,               // [TOTAL_2D] 10-meter U-wind [m/s]
    float* __restrict__ v10m,               // [TOTAL_2D] 10-meter V-wind [m/s]
    const float* __restrict__ f_woody_in,   // [TOTAL_2D] Persistent woody fraction [0..1] (nullable)
    float* __restrict__ hfx_sfc_out,        // [TOTAL_2D] Air-sea sensible flux excluding atmospheric q_diss (nullable)
    const float* __restrict__ uml_in,       // [TOTAL_2D] Ocean surface current u [m/s] for relative drag (nullable)
    const float* __restrict__ vml_in,       // [TOTAL_2D] Ocean surface current v [m/s] for relative drag (nullable)
    const float* __restrict__ snoalb_in     // [TOTAL_2D] Spatial max snow albedo SNOALB [0.25..0.85] (nullable)
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int idx = tj * NX_STRIDE + ti;

    // Atmospheric layer 0 values (collocated A-grid cell center)
    int idx_k0 = idx; // k=0
    float u0 = u_atm[idx_k0];
    float v0 = v_atm[idx_k0];

    float p0 = p_base[idx_k0] + p_atm[idx_k0];
    float th0 = th_atm[idx_k0]; // Total potential temperature Theta
    float t0 = th0 * powf(p0 / P_REF, KAPPA);
    float q0 = fmaxf(qv_atm[idx_k0], 0.0f);
    float rho0 = p0 / (RD * t0 * (1.0f + 0.608f * q0));

    // Lowest layer height above terrain (dz0 = z_w[1] - z_w[0])
    int idx_w0 = idx;
    int idx_w1 = TOTAL_2D + idx;
    float dz0 = fmaxf(z3d_w[idx_w1] - z3d_w[idx_w0], 5.0f);
    float z1 = 0.5f * dz0; // Midpoint height of lowest layer

    // Effective surface transfer wind speed with Beljaars (1995) subgrid + free-convection gustiness
    // Prevents u* collapse and single-pixel Td2m spikes under calm midday convergence
    float fland = fr_land[idx];
    // Relative air-sea wind (u0 - u_ml, v0 - v_ml) over open water when OML slab currents are active
    float u_ocn = (fland < 0.5f && uml_in != nullptr) ? uml_in[idx] : 0.0f;
    float v_ocn = (fland < 0.5f && vml_in != nullptr) ? vml_in[idx] : 0.0f;
    float u_rel = u0 - u_ocn;
    float v_rel = v0 - v_ocn;
    float t_skin = tsk[idx];
    float p_sfc = psfc[idx];
    float pi0 = powf(fmaxf(p0, 10000.0f) / P_REF, KAPPA);
    float th_skin = t_skin * powf(P_REF / fmaxf(p_sfc, 10000.0f), KAPPA);

    // Snow cover fraction (land) & Arctic/Northern sea-ice fraction (L12, ocean T <= -1.3..-2.1 C)
    float sn_h = snow_h[idx];
    float fw = (f_woody_in != nullptr) ? f_woody_in[idx] : 0.0f;
    float urb_f = (urb_frac_in != nullptr && fland >= 0.5f) ? fminf(fmaxf(urb_frac_in[idx], 0.0f), 0.95f) : 0.0f;
    float snoalb_max = (snoalb_in != nullptr)
                     ? fminf(fmaxf(snoalb_in[idx], 0.25f), 0.85f)
                     : fminf(fmaxf((1.0f - urb_f) * (0.78f - 0.36f * fw) + urb_f * 0.48f, 0.32f), 0.82f);
    float f_snow = (fland >= 0.5f) ? calc_f_snow_regional(sn_h, fw, snoalb_max, urb_f) : 0.0f;
    float f_sice = (fland < 0.5f) ? fminf(fmaxf((271.85f - t_skin) / 0.80f, 0.0f), 1.0f) : 0.0f;
    float f_frozen_sfc = fmaxf(f_snow, f_sice);

    // L7: Use ice saturation vapor pressure over snowpack & sea ice when T_skin < 0 C
    float esat_w_skin = calc_esat(t_skin);
    float esat_i_skin = (t_skin < 273.15f) ? calc_esat_ice(t_skin) : esat_w_skin;
    float esat_skin = (1.0f - f_frozen_sfc) * esat_w_skin + f_frozen_sfc * esat_i_skin;
    float qsat_skin = calc_qsat(esat_skin, p_sfc);

    float dth_conv = fmaxf(th_skin - th0, 0.0f);
    float w_conv = 1.2f * cbrtf((GRAV / fmaxf(th0, 200.0f)) * dth_conv * 1.2f);
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
    const float v_bg = 0.30f; // Finer sub-km LES allows realistic calm cold-pool decoupling
#else
    const float v_bg = 0.38f; // Reduced mesoscale gustiness floor so nocturnal inversions don't over-mix
#endif
    float wspd = sqrtf(u_rel * u_rel + v_rel * v_rel + v_bg * v_bg + w_conv * w_conv);

    // Surface roughness length z0:
    // Over ocean (fland < 0.5):
    //   CZNM_ISFTCFLX == 1 (WRF isftcflx=1, Donelan 2004 + Garratt 1992 + Bister-Emanuel dissipative heating):
    //     Capped momentum roughness z0_m <= 2.85e-3 m (Cd_10 saturates ~2.2-2.4e-3 at hurricane winds)
    //     with Garratt thermal/moisture roughness z0_t = z0_q ~ 1.0e-4..1.4e-4 m so Ck/Cd stays 0.72-0.85!
    //   CZNM_ISFTCFLX == 0 (Classic Charnock):
    //     Unmodified Charnock alpha=0.0185 with Cd cap 2.8e-3.
    float z0 = fminf(fmaxf(z0_in[idx], 0.0001f), 2.0f);
    float z0t_ocean = 0.0001f;
    if (fland < 0.5f) {
        float z1_o = fmaxf(z1, 2.5f);
        float z0_o = 0.0002f;
#if defined(CZNM_ISFTCFLX) && (CZNM_ISFTCFLX > 0)
        float ust_o = 0.2f;
        for (int it = 0; it < 3; ++it) {
            ust_o = VON_KARMAN * wspd / fmaxf(logf((z1_o + z0_o) / z0_o), 4.0f);
            float z0_ch = 0.011f * (ust_o * ust_o) / GRAV + 0.11f * 1.5e-5f / fmaxf(ust_o, 0.05f);
            z0_o = fminf(fmaxf(z0_ch, 1.27e-7f), 2.85e-3f);
        }
        // Garratt (1992) / WRF isftcflx=1 enthalpy roughness: ~1.0e-4 m (gently up to 1.4e-4 m in gale/TC sea spray)
        float spray_ramp = fminf(fmaxf((ust_o - 0.75f) / 1.25f, 0.0f), 1.0f);
        z0t_ocean = 1.0e-4f + 4.0e-5f * spray_ramp;
#else
        for (int it = 0; it < 2; ++it) {
            float ust_o = VON_KARMAN * wspd / fmaxf(logf((z1_o + z0_o) / z0_o), 4.0f);
            z0_o = fminf(fmaxf(0.0185f * (ust_o * ust_o) / GRAV + 1.5e-5f, 0.0001f), 0.012f);
        }
        z0t_ocean = fminf(0.0001f, z0_o);
#endif
        z0 = (1.0f - f_sice) * z0_o + f_sice * 0.002f;
        z0t_ocean = (1.0f - f_sice) * z0t_ocean + f_sice * 0.0001f;
    }
    float z1_eff = fmaxf(z1, 2.5f) + z0;
    // Zilitinkevich thermal roughness length over land:
    // Blend toward 2e-4 m over open snow, while preserving rougher forest-canopy z0t when trees protrude above snow.
    float z0t_bare = fminf(fmaxf(0.02f * z0, 1.0e-4f), 0.008f);
    float z0t_sn   = expf((1.0f - fw) * logf(2.0e-4f) + fw * logf(fminf(z0t_bare, 3.0e-3f)));
    float z0t_land = (f_snow > 1.0e-4f)
                   ? expf((1.0f - f_snow) * logf(z0t_bare) + f_snow * logf(z0t_sn))
                   : z0t_bare;
    float z0t = (fland < 0.5f) ? z0t_ocean : z0t_land;

    // Virtual potential temperatures (avoid fake saturated-skin buoyancy over dry land)
    float q_sfc_buoy = (fland < 0.5f) ? qsat_skin : (q0 + 0.25f * fmaxf(qsat_skin - q0, 0.0f));
    float thv0 = th0 * (1.0f + 0.608f * q0);
    float thv_sfc = th_skin * (1.0f + 0.608f * q_sfc_buoy);

    // Bulk Richardson Number using z1_eff
    float rib = (GRAV / th0) * (thv0 - thv_sfc) * z1_eff / (wspd * wspd);
    float lz = logf(z1_eff / z0);
    float lzt = logf(z1_eff / z0t);

    float zeta;
    float psi_m, psi_h;
    float psi_m10, psi_h2, psi_h_diag;

    if (rib >= 0.0f) {
        // L6: Operational mesoscale long-tail Beljaars-Holtslag (1991/1998) stable surface layer:
        // Prevents subgrid nocturnal runaway radiative decoupling & Ekman drag collapse over heterogeneous
        // European topography while preserving exact Beljaars-Holtslag Eq. 32 psi_m / psi_h profiles.
        auto calc_psi_m_stable = [](float z) -> float {
            float ez = expf(-0.35f * z);
            return -(0.70f * z + 0.75f * (z - 14.2857f) * ez + 10.7143f);
        };
        auto calc_psi_h_stable = [](float z) -> float {
            float ez = expf(-0.35f * z);
            float t1 = 1.0f + 0.6667f * z;
            return -(t1 * sqrtf(t1) - 1.0f + 0.75f * (z - 14.2857f) * ez + 10.7143f);
        };

        float rib_s = fminf(rib, 2.0f);
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        // Exact neutral-limit slope lz^2/lzt over rough 400 m forests & taller stable cap for winter inversions
        float zeta_lin = rib_s * (lz * lz / fmaxf(lzt, 1.0f));
        zeta = fminf(zeta_lin / (1.0f + 0.30f * zeta_lin), 6.0f);
#else
        // Exact neutral-limit slope lz^2/lzt & active stable cap (prevents premature zeta<2 saturation in winter SBL)
        float zeta_lin = rib_s * (lz * lz / fmaxf(lzt, 1.0f));
        zeta = fminf(zeta_lin / (1.0f + 0.25f * zeta_lin), 4.5f);
#endif

        psi_m   = calc_psi_m_stable(zeta);
        psi_h   = calc_psi_h_stable(zeta);
        psi_m10 = calc_psi_m_stable(zeta * (10.0f / z1_eff));
        // Screen-level 2m diagnostic caps stability parameter at zeta<=0.75 (ECMWF Cy47r3 / ICON practice):
        // prevents Beljaars-Holtslag -(1+2/3*z)^1.5 from stamping -4..-7 K cold footprints over melting snow!
        float z1_t_eff = fmaxf(z1, 2.5f) + z0t;
        float zeta_2m_cap = fminf(zeta, 0.75f);
        psi_h_diag = calc_psi_h_stable(zeta_2m_cap);
        psi_h2     = calc_psi_h_stable(zeta_2m_cap * fminf(2.0f / z1_t_eff, 1.0f));
    } else {
        // Unstable Businger-Dyer surface layer
        auto calc_psi_m_unst = [](float z) -> float {
            float x = sqrtf(sqrtf(fmaxf(1.0f - 16.0f * z, 0.001f)));
            return 2.0f * logf(0.5f * (1.0f + x)) + logf(0.5f * (1.0f + x * x)) - 2.0f * atanf(x) + 0.5f * PI;
        };
        auto calc_psi_h_unst = [](float z) -> float {
            float x = sqrtf(sqrtf(fmaxf(1.0f - 16.0f * z, 0.001f)));
            return 2.0f * logf(0.5f * (1.0f + x * x));
        };

        // Exact neutral-limit slope lz^2/lzt matching stable branch (prevents ~35-50% unstable |zeta| overestimate)
        zeta = fmaxf(rib * (lz * lz / fmaxf(lzt, 1.0f)), -5.0f);
        psi_m   = calc_psi_m_unst(zeta);
        psi_h   = calc_psi_h_unst(zeta);
        psi_m10 = calc_psi_m_unst(zeta * (10.0f / z1_eff));
        psi_h_diag = psi_h;
        psi_h2     = calc_psi_h_unst(zeta * (2.0f / z1_eff));
    }

    float denom_m = fmaxf(lz - psi_m, fmaxf(0.45f * lz, 1.5f));
    float denom_h = fmaxf(lzt - psi_h, fmaxf(0.45f * lzt, 2.0f));

    float ust = fminf(fmaxf(VON_KARMAN * wspd / denom_m, 0.01f), 4.5f);
#if defined(CZNM_ISFTCFLX) && (CZNM_ISFTCFLX > 0)
    // Land Cd cap 0.055 honors true MO drag on thin L70 (z1=7.2 m) rough forests/hills (z0=0.5..1.5 m);
    // Ocean keeps exact Donelan (2004) / Powell (2003) 0.0024 TC drag cap!
    float cd_cap = (fland < 0.5f) ? 0.0024f : 0.055f;
#else
    float cd_cap = (fland < 0.5f) ? 0.0028f : 0.055f;
#endif
    float cd = fminf((ust / wspd) * (ust / wspd), cd_cap);
    // Keep ustar strictly consistent with capped cd (prevents 2x ustar / 4x TKE over forests at z1=7.5m!)
    ust = fminf(fmaxf(sqrtf(cd) * wspd, 0.01f), 4.5f);
    float ch = fminf((VON_KARMAN * ust) / (wspd * denom_h), 0.012f);
    float ra = 1.0f / fmaxf(ch * wspd, 0.001f); // Aerodynamic resistance [s/m]

    // -------------------------------------------------------------------------
    // Soil Class, Vegetation & Composite Surface Albedo (Seasonal + Soil Moisture + Sea Ice)
    // -------------------------------------------------------------------------
    int stype = soil_type[idx];
    if (stype < 1 || stype > 12) stype = 4; // Default silt loam

    float th_sat  = (th_sat_in  != nullptr) ? th_sat_in[idx]  : SOIL_TBL_THSAT[stype];
    float th_fc   = (th_fc_in   != nullptr) ? th_fc_in[idx]   : SOIL_TBL_THFC[stype];
    float th_wilt = (th_wilt_in != nullptr) ? th_wilt_in[idx] : SOIL_TBL_THWILT[stype];

    float vfrac = (fland > 0.5f) ? fminf(fmaxf(veg_frac[idx], 0.0f), 1.0f) : 0.0f;
    float lai   = (fland > 0.5f) ? fmaxf(lai_in[idx], 0.1f) : 0.0f;

    float rs_min = (rs_min_in != nullptr) ? fminf(fmaxf(rs_min_in[idx], 45.0f), 600.0f) : 85.0f;

    float alb_bare_base = (albedo_bare_in != nullptr) ? fminf(fmaxf(albedo_bare_in[idx], 0.08f), 0.42f) : 0.18f;
    float sm0_rel = fminf(fmaxf(soil_theta_liq[idx] / th_sat, 0.0f), 1.0f);
    float albedo_bare = fminf(fmaxf(alb_bare_base - 0.015f * (1.0f - vfrac) * sm0_rel, 0.10f), 0.42f);
    // Recover open-snow-tile max albedo consistent with MODIS SNOALB at f_snow = f_snow_max (zero double-masking)
    float f_snow_max_a = calc_f_snow_max_regional(fw, snoalb_max, urb_f);
    float alb_sn_tile_cap = fminf(fmaxf((snoalb_max - (1.0f - f_snow_max_a) * albedo_bare) / fmaxf(f_snow_max_a, 0.15f), 0.45f), 0.85f);
    float albedo_sn = fminf(snow_albedo[idx], alb_sn_tile_cap);
    float albedo_eff = (1.0f - f_snow) * albedo_bare + f_snow * albedo_sn;
    if (fland < 0.5f) {
        // L12: Open ocean (0.08) smoothly blended with sea ice (0.65)
        albedo_eff = (1.0f - f_sice) * 0.08f + f_sice * 0.65f;
    }
    albedo_out[idx] = albedo_eff;

    // -------------------------------------------------------------------------
    // Jarvis-Stewart Canopy Stomatal Resistance (Rs)
    // -------------------------------------------------------------------------

    // 1. Solar Radiation factor F1
    float sw_in = fmaxf(swdown[idx], 0.0f);
    float f1 = (sw_in / 100.0f + 0.001f) / (1.0f + sw_in / 100.0f);
    f1 = fminf(fmaxf(f1, 0.001f), 1.0f);

    // 2. Vapor Pressure Deficit factor F2
    float ea = (q0 * p0) / (0.622f + 0.378f * q0);
    float esat_air = calc_esat(t0);
    float vpd = fmaxf(esat_air - ea, 0.0f); // Pa
    float f2 = 1.0f / (1.0f + 0.0004f * vpd);
    f2 = fminf(fmaxf(f2, 0.05f), 1.0f);

    // 3. Air Temperature factor F3
    float f3 = 1.0f - 0.0016f * (298.15f - t0) * (298.15f - t0);
    f3 = fminf(fmaxf(f3, 0.05f), 1.0f);

    // 4. Root-Zone Soil Moisture Stress factor F4 (Layers 0..3)
    float root_avail = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float sm_liq_k = soil_theta_liq[k * TOTAL_2D + idx];
        float sm_stress = (sm_liq_k - th_wilt) / fmaxf(0.55f * (th_fc - th_wilt), 0.01f);
        root_avail += C_ROOT_FRAC[k] * fminf(fmaxf(sm_stress, 0.0f), 1.0f);
    }
    float f4 = fminf(fmaxf(root_avail, 0.001f), 1.0f);

    // Bulk Stomatal Resistance Rs [s/m]
    float rs = (rs_min / lai) / (f1 * f2 * f3 * f4);
    rs = fminf(fmaxf(rs, 20.0f), 5000.0f);

    // -------------------------------------------------------------------------
    // 3-Way Partitioned Evapotranspiration + Dew/Frost Deposition
    // -------------------------------------------------------------------------
    float dq_raw = qsat_skin - q0;
    float dq = fmaxf(dq_raw, 0.0f);
    float w_can = canwat[idx];
    float w_can_max = fmaxf(0.15e-3f * lai * WATER_RHO * vfrac, 0.01f); // Max canopy storage (~0.15mm * LAI * vfrac)
    float f_wet = (vfrac > 0.0f) ? powf(fminf(fmaxf(w_can / w_can_max, 0.0f), 1.0f), 0.667f) : 0.0f;

    float e_dir = 0.0f;
    float e_can = 0.0f;
    float e_trans = 0.0f;
    float e_subl = 0.0f;
    float e_dew = 0.0f;

    float l_eff_sfc = (1.0f - f_frozen_sfc) * LV + f_frozen_sfc * LS;

    if (fland < 0.5f) {
        // Open water / sea-ice evaporation / sublimation
        e_dir = (rho0 / ra) * dq_raw * l_eff_sfc;
    } else if (dq_raw >= 0.0f) {
        // A. Direct bare/under-canopy soil evaporation (Layer 0, 2cm) with soil surface resistance r_soil
        // Uses total top-layer moisture (liq+ice) and Beer-Lambert canopy gap so damp winter stubble/frozen turf
        // maintains realistic Bowen ratio (H/LE ~ 1) instead of sealing soil under dormant vfrac like plastic tarp!
        float sm0 = soil_theta_liq[idx];
        float sice0_sfc = soil_theta_ice[idx];
        float sm0_tot = sm0 + sice0_sfc;
        float sm0_tot_rel = fminf(fmaxf(sm0_tot / th_sat, 0.0f), 1.0f);
        float r_soil = fminf(expf(5.80f - 4.40f * sm0_tot_rel), 3000.0f);
        // Smooth taper to 0.0 at air-dry 0.5*th_wilt (eliminates infinite drought evaporation floor!)
        float dry_lim = fminf(fmaxf((sm0_tot - 0.5f * th_wilt) / fmaxf(0.5f * th_wilt, 0.02f), 0.0f), 1.0f);
        float perm_frac = fmaxf(1.0f - 0.85f * urb_f, 0.10f);
        float f_soil_exp = fmaxf(expf(-0.55f * lai), 1.0f - vfrac);
        float l_soil_eff = (sice0_sfc > sm0 && t_skin < 273.15f) ? LS : LV;
        e_dir = f_soil_exp * (1.0f - f_snow) * perm_frac * (rho0 / (ra + r_soil)) * dry_lim * dq * l_soil_eff;

        // B. Canopy intercepted water evaporation (wet canopy, no stomatal resistance)
        e_can = vfrac * (1.0f - f_snow) * f_wet * (rho0 / ra) * dq * LV;

        // C. Plant transpiration (dry canopy, stomata active)
        e_trans = vfrac * (1.0f - f_snow) * (1.0f - f_wet) * (rho0 / (ra + rs)) * dq * LV;

        // D. Snow sublimation (exact ice esat & LS)
        e_subl = f_snow * (rho0 / ra) * dq * LS;
    } else {
        // Aerodynamic dew/frost deposition onto cold ground/canopy/snow when q0 > qsat(T_skin)
        e_dew = (rho0 / ra) * dq_raw * l_eff_sfc;
    }

    // Total Latent Heat Flux [W/m^2]
    // Over warm ocean in TC/medicane eyewalls, LH can reach 1000-2000 W/m^2 (keep land cap 850 W/m^2!)
    float q_flux = e_dir + e_can + e_trans + e_subl + e_dew;
    float q_max_cap = (fland < 0.5f) ? 2500.0f : 850.0f;
    float q_min_cap = (fland < 0.5f) ? -150.0f : -100.0f;
    q_flux = fminf(fmaxf(q_flux, q_min_cap), q_max_cap);

    // L4: Exact Sensible Heat Flux [W/m^2] including Exner pi0 (conserves enthalpy with PBL pi_inv!)
    float h_flux_sfc = rho0 * CP * ch * wspd * pi0 * (th_skin - th0);
    float h_flux = h_flux_sfc;
#if defined(CZNM_ISFTCFLX) && (CZNM_ISFTCFLX == 1)
    // Bister & Emanuel (1998) surface-layer frictional dissipative heating over open water (WRF isftcflx=1)
    // Atmospheric KE dissipation warms the atmosphere (h_flux -> PBL) but does NOT cool the ocean (h_flux_sfc -> OML).
    if (fland < 0.5f && f_sice < 0.5f) {
        float q_diss = fminf((1.0f - f_sice) * rho0 * cd * wspd * wspd * wspd, 500.0f);
        h_flux += q_diss;
    }
#endif
    float h_max_cap = (fland < 0.5f) ? 1200.0f : 800.0f;
    h_flux_sfc = fminf(fmaxf(h_flux_sfc, -500.0f), h_max_cap);
    h_flux     = fminf(fmaxf(h_flux, -500.0f), h_max_cap);

    // Surface momentum drag stresses [N/m^2] using relative air-sea wind over ocean
    float tx = -rho0 * cd * wspd * u_rel;
    float ty = -rho0 * cd * wspd * v_rel;

    // L5: Consistent 10-meter wind diagnostic (handles both z1 >= 10m and finer z1 = 7.2m L70 grids!)
    float lz10 = logf((10.0f + z0) / z0);
    float num_10 = fmaxf(lz10 - psi_m10, fmaxf(0.45f * lz10, 1.5f));
    float ratio_10 = fminf(fmaxf(num_10 / denom_m, 0.20f), 1.12f);
    float u10 = u_ocn + u_rel * ratio_10;
    float v10 = v_ocn + v_rel * ratio_10;

    // Diagnostic 2-meter temperature and flux-consistent humidity (uses z1+z0t & capped stable psi_h_diag)
    float lzt_2m = logf((fmaxf(z1, 2.5f) + z0t) / z0t);
    float denom_h_diag = fmaxf(lzt_2m - psi_h_diag, fmaxf(0.45f * lzt_2m, 2.0f));
    float lz2 = logf((2.0f + z0t) / z0t);
    float num_2 = fmaxf(lz2 - psi_h2, fmaxf(0.45f * lz2, 1.5f));
    float ratio_2 = fminf(fmaxf(num_2 / denom_h_diag, 0.0f), 1.0f);
    float t2 = t_skin + (t0 - t_skin) * ratio_2;
    float ra_diag = 1.0f / fmaxf(ch * wspd, 0.004f);
    float q_sfc_raw = q0 + (q_flux / l_eff_sfc) * (ra_diag / fmaxf(rho0, 0.1f));
    float q_lo = fmaxf(fminf(qsat_skin, q0), 0.0f);
    float q_hi = fmaxf(qsat_skin, q0);
    float q_sfc = fminf(fmaxf(q_sfc_raw, q_lo), q_hi);
    float q2 = q_sfc + (q0 - q_sfc) * ratio_2;
    float esat_2m = (t2 < 273.15f && f_frozen_sfc > 0.5f) ? calc_esat_ice(t2) : calc_esat(t2);
    float qsat_2m = calc_qsat(esat_2m, p_sfc);
    q2 = fminf(fmaxf(q2, 0.0f), qsat_2m);

    // Write back outputs
    ustar[idx]     = ust;
    cd_out[idx]    = cd;
    ch_out[idx]    = ch;
    tau_x[idx]     = tx;
    tau_y[idx]     = ty;
    hfx[idx]       = h_flux;
    if (hfx_sfc_out != nullptr) {
        hfx_sfc_out[idx] = h_flux_sfc;
    }
    qfx[idx]       = q_flux;
    edir_out[idx]  = e_dir;
    ecan_out[idx]  = e_can;
    etran_out[idx] = e_trans;
    t2m[idx]       = t2;
    q2m[idx]       = q2;
    u10m[idx]      = u10;
    v10m[idx]      = v10;
}

/**
 * Kernel 2: kernel_lsm_soil_and_snow
 * Solves:
 * 1. Surface energy balance for Skin Temperature (T_skin) with snow melt pinning (<= 273.15K)
 * 2. Snowpack mass balance (SWE, snow depth, compaction/aging density, albedo decay, melt rate)
 * 3. 6-layer implicit soil heat conduction with Freeze/Thaw phase change (apparent heat capacity)
 * 4. 6-layer implicit soil moisture diffusion with Clapp-Hornberger non-linear hydraulics and ice impedance
 * 5. Surface runoff and gravitational bottom drainage
 */
__global__ void kernel_lsm_soil_and_snow(
    float* __restrict__ tsk,                // [TOTAL_2D] Surface skin temperature [K]
    float* __restrict__ soil_t,             // [NSOIL * TOTAL_2D] 6 soil layer temperatures [K]
    float* __restrict__ soil_m,             // [NSOIL * TOTAL_2D] 6 soil layer liquid moistures [m^3/m^3]
    float* __restrict__ soil_ice,           // [NSOIL * TOTAL_2D] 6 soil layer ice contents [m^3/m^3]
    float* __restrict__ snow_we,            // [TOTAL_2D] Snow water equivalent [kg/m^2]
    float* __restrict__ snow_h,             // [TOTAL_2D] Snow depth [m]
    float* __restrict__ snow_rho,           // [TOTAL_2D] Snow density [kg/m^3]
    float* __restrict__ snow_albedo,        // [TOTAL_2D] Snow albedo
    float* __restrict__ canwat,             // [TOTAL_2D] Canopy intercepted water [kg/m^2]
    float* __restrict__ runoff_sfc,         // [TOTAL_2D] Surface runoff [kg/(m^2*s)]
    float* __restrict__ runoff_sub,         // [TOTAL_2D] Subsurface bottom drainage [kg/(m^2*s)]
    float* __restrict__ hfx,                // [TOTAL_2D] Upward sensible heat flux [W/m^2] (updated implicitly with delta_tsk)
    float* __restrict__ qfx,                // [TOTAL_2D] Upward latent heat flux [W/m^2] (updated implicitly with delta_tsk)
    const float* __restrict__ edir,         // [TOTAL_2D] Bare soil evaporation [W/m^2]
    const float* __restrict__ ecan,         // [TOTAL_2D] Canopy evaporation [W/m^2]
    const float* __restrict__ etran,        // [TOTAL_2D] Transpiration [W/m^2]
    const float* __restrict__ albedo,       // [TOTAL_2D] Surface albedo
    const float* __restrict__ psfc,         // [TOTAL_2D] Surface pressure [Pa]
    const float* __restrict__ fr_land,      // [TOTAL_2D] Land fraction
    const int*   __restrict__ soil_type,    // [TOTAL_2D] USDA soil texture class (1..12)
    const float* __restrict__ th_sat_in,    // [TOTAL_2D] Smooth continuous theta_sat (nullable)
    const float* __restrict__ th_fc_in,     // [TOTAL_2D] Smooth continuous theta_fc (nullable)
    const float* __restrict__ th_wilt_in,   // [TOTAL_2D] Smooth continuous theta_wilt (nullable)
    const float* __restrict__ psi_sat_in,   // [TOTAL_2D] Smooth continuous psi_sat (nullable)
    const float* __restrict__ k_sat_in,     // [TOTAL_2D] Smooth continuous k_sat (nullable)
    const float* __restrict__ b_exp_in,     // [TOTAL_2D] Smooth continuous Clapp-Hornberger b (nullable)
    const float* __restrict__ swdown,       // [TOTAL_2D] Downward shortwave solar flux [W/m^2]
    const float* __restrict__ lwdown,       // [TOTAL_2D] Downward longwave atmospheric flux [W/m^2]
    const float* __restrict__ veg_frac_in,  // [TOTAL_2D] Green vegetation fraction (nullable)
    const float* __restrict__ lai_in,       // [TOTAL_2D] Leaf Area Index (nullable)
    const float* __restrict__ precip_liq_rate,   // [TOTAL_2D] Liquid rain rate [kg/(m^2*s)] (nullable)
    const float* __restrict__ precip_solid_rate, // [TOTAL_2D] Solid snow/graupel/hail rate [kg/(m^2*s)] (nullable)
    const float* __restrict__ urb_frac_in,       // [TOTAL_2D] Urban impervious fraction [0..1] (nullable)
    const float* __restrict__ ch_in,             // [TOTAL_2D] Heat exchange coeff Ch (nullable)
    const float* __restrict__ cd_in,             // [TOTAL_2D] Drag coeff Cd (nullable)
    const float* __restrict__ ustar_in,          // [TOTAL_2D] Friction velocity u* (nullable)
    const float* __restrict__ gsw_in,            // [TOTAL_2D] Exact absorbed SW from RRTMG incl. SZA brightening (nullable)
    float dt,                                    // Physics time step [s]
    const float* __restrict__ f_woody_in,        // [TOTAL_2D] Persistent woody fraction [0..1] (nullable)
    float* __restrict__ snow_t,                  // [TOTAL_2D] Prognostic 1-layer snow temperature [K, <= 273.15] (nullable)
    float* __restrict__ snow_liq,                // [TOTAL_2D] Prognostic snowpack liquid water [kg/m^2] (nullable)
    const float* __restrict__ snoalb_in,         // [TOTAL_2D] Spatial max snow albedo SNOALB [0.25..0.85] (nullable)
    const float* __restrict__ t_deep_in,         // [TOTAL_2D] Annual mean deep-soil T [K] (SOILTEMP lower BC, nullable)
    const float* __restrict__ precip_hail_rate,  // [TOTAL_2D] Convective hail+graupel rate [kg/(m^2*s)] (nullable)
    float* __restrict__ hail_we                  // [TOTAL_2D] Prognostic warm-ground unmelted hail SWE [kg/m^2] (nullable)
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int idx = tj * NX_STRIDE + ti;

    float fland = fr_land[idx];
    if (fland < 0.5f) {
        // Ocean / water: skin temperature remains fixed to SST, no soil/snow diffusion
        if (snow_t != nullptr) snow_t[idx] = fminf(tsk[idx], 273.15f);
        if (snow_liq != nullptr) snow_liq[idx] = 0.0f;
        if (hail_we != nullptr) hail_we[idx] = 0.0f;
        return;
    }

    int stype = soil_type[idx];
    if (stype < 1 || stype > 12) stype = 4; // Default silt loam

    float th_sat   = (th_sat_in  != nullptr) ? th_sat_in[idx]  : SOIL_TBL_THSAT[stype];
    float th_fc    = (th_fc_in   != nullptr) ? th_fc_in[idx]   : SOIL_TBL_THFC[stype];
    float th_wilt  = (th_wilt_in != nullptr) ? th_wilt_in[idx] : SOIL_TBL_THWILT[stype];
    float psi_sat  = (psi_sat_in != nullptr) ? psi_sat_in[idx] : SOIL_TBL_PSISAT[stype];
    float k_sat    = (k_sat_in   != nullptr) ? k_sat_in[idx]   : SOIL_TBL_KSAT[stype];
    float b_exp    = (b_exp_in   != nullptr) ? b_exp_in[idx]   : SOIL_TBL_B[stype];

    // -------------------------------------------------------------------------
    // 1. Surface Energy Balance & Snow Melt Thermodynamics
    // -------------------------------------------------------------------------
    float t_skin = tsk[idx];
    float t_so0  = soil_t[idx]; // k=0, layer 1 (2 cm)
    float sm0    = soil_m[idx];
    float sice0  = soil_ice[idx];
    float swe    = snow_we[idx];
    float sn_h   = snow_h[idx];
    float sn_rho = fmaxf(snow_rho[idx], 70.0f);
    float sn_alb = snow_albedo[idx];

    // Downward radiative forcing: exact absorbed SW from RRTMG (with SZA brightening) + Downward LW
    float alb_eff = albedo[idx];
    float sw_net = (gsw_in != nullptr) ? fmaxf(gsw_in[idx], 0.0f) : (swdown[idx] * (1.0f - alb_eff));
    float lw_in  = lwdown[idx];

    // Outgoing longwave: emissivity ~ 0.98
    float emis = 0.98f;
    float lw_out = emis * STEFAN_BOLTZ * (t_skin * t_skin * t_skin * t_skin);
    float dlw_out_dt = 4.0f * emis * STEFAN_BOLTZ * (t_skin * t_skin * t_skin);

    // Thermal conductivity of Layer 0 (incorporating ice & urban pavement/masonry enhancement)
    float urb_f = (urb_frac_in != nullptr) ? fminf(fmaxf(urb_frac_in[idx], 0.0f), 0.95f) : 0.0f;
    float kt0 = SOIL_KT_REF * (0.3f + 0.7f * ((sm0 + sice0) / th_sat)) * (1.0f + 0.45f * urb_f);
    if (sice0 > 0.001f) {
        kt0 += sice0 * ICE_KT;
    }
    // L3: Physical vegetation/litter skin thermal resistance (ECMWF HTESSEL Lambda_sk ~ 10-25 W/(m^2*K))
    // + Sturm (1997) / Yen (1981) snowpack series insulation. Eliminates 6-10x excess soil-to-skin weld
    // that blasted -125 W/m^2 upward out of warm/freezing soil and killed nocturnal inversions & winter cold pools!
    float fw = (f_woody_in != nullptr) ? f_woody_in[idx] : 0.0f;
    float snoalb_max = (snoalb_in != nullptr)
                     ? fminf(fmaxf(snoalb_in[idx], 0.25f), 0.85f)
                     : fminf(fmaxf((1.0f - urb_f) * (0.78f - 0.36f * fw) + urb_f * 0.48f, 0.32f), 0.82f);
    float f_snow_max_l = calc_f_snow_max_regional(fw, snoalb_max, urb_f);
    float alb_sn_tile_max = fminf(fmaxf((snoalb_max - (1.0f - f_snow_max_l) * 0.15f) / fmaxf(f_snow_max_l, 0.15f), 0.45f), 0.85f);
    sn_alb = fminf(sn_alb, alb_sn_tile_max);
    float f_snow = calc_f_snow_regional(sn_h, fw, snoalb_max, urb_f);
    bool has_snow_state = (snow_t != nullptr && snow_liq != nullptr);
    float t_sn = has_snow_state ? fminf(fmaxf(snow_t[idx], 180.0f), 273.15f) : fminf(t_skin, 273.15f);
    float w_sn_liq = has_snow_state ? fmaxf(snow_liq[idx], 0.0f) : 0.0f;

    float vfrac_seb = (veg_frac_in != nullptr) ? fminf(fmaxf(veg_frac_in[idx], 0.0f), 1.0f) : 0.40f;
    float lai_seb   = (lai_in != nullptr)      ? fmaxf(lai_in[idx], 0.1f)                  : 1.0f;
    float r_soil0   = 0.5f * C_SOIL_DZ[0] / fmaxf(kt0, 0.1f);
    float r_veg     = (1.0f - urb_f) * (0.010f + 0.035f * vfrac_seb + 0.008f * fminf(lai_seb, 4.0f));
    float g0_bare   = 1.0f / (r_soil0 + r_veg);
    float g0_coeff  = g0_bare;
    float r_snow_half = 0.0f;
    if (sn_h > 1.0e-4f) {
        float rho_rel_sn = sn_rho * 0.001f;
        float k_snow = fmaxf(0.021f + 2.5f * rho_rel_sn * rho_rel_sn, 0.05f); // W/(m*K)
        // Active diurnal snowpack half-depth (diurnal damping depth ~10-15 cm)
        float r_snow  = 0.5f * fminf(sn_h, 0.30f) / k_snow;
        r_snow_half   = r_snow;
        float g0_snow = 1.0f / (r_soil0 + r_veg + r_snow);
        g0_coeff = (1.0f - f_snow) * g0_bare + f_snow * g0_snow;
    }
    float g0 = g0_coeff * (t_skin - t_so0);

    float h_sens = hfx[idx];
    float le_lat = qfx[idx];

    // L8: Analytical d(H + LE)/d(T_skin) Jacobian + snow-crust / urban skin thermal inertia
    float rho_sfc_est = fmaxf(psfc[idx], 20000.0f) / (RD * fmaxf(t_skin, 180.0f));
    float dh_dt  = 10.0f;
    float dle_dt = 5.0f;
    float dhl_dt = 15.0f;
    if (ch_in != nullptr && cd_in != nullptr && ustar_in != nullptr) {
        float ch_v = fmaxf(ch_in[idx], 1.0e-5f);
        float cd_v = fmaxf(cd_in[idx], 1.0e-5f);
        float wspd_est = ustar_in[idx] / sqrtf(cd_v);
        float ch_wspd = fminf(ch_v * wspd_est, 0.5f);
        dh_dt = fminf(fmaxf(rho_sfc_est * CP * ch_wspd, 1.0f), 150.0f);
        bool sn_dom = (t_skin < 273.15f && f_snow > 0.5f);
        float es_s = sn_dom ? calc_esat_ice(t_skin) : calc_esat(t_skin);
        float des_dt;
        if (sn_dom) {
            float d_ice = fmaxf(t_skin - 7.66f, 50.0f);
            des_dt = es_s * (21.875f * 265.49f) / (d_ice * d_ice);
        } else {
            des_dt = calc_desat_dt(t_skin, es_s);
        }
        float dqsat_dt = (0.622f * des_dt) / fmaxf(psfc[idx] - 0.378f * es_s, 1000.0f);
        float l_jac = sn_dom ? LS : LV;
        float beta_ev = f_snow + (1.0f - f_snow) * fminf(fmaxf((sm0 + sice0 - 0.5f * th_wilt) / fmaxf(th_sat - 0.5f * th_wilt, 0.05f), 0.0f), 1.0f);
        dle_dt = fminf(fmaxf(beta_ev * rho_sfc_est * l_jac * ch_wspd * dqsat_dt, 0.0f), 150.0f);
        dhl_dt = fminf(fmaxf(dh_dt + dle_dt, 2.0f), 250.0f);
    }
    // Top ~3 cm snow crust heat capacity (~12,600 J/(m^2*K)) prevents calm-valley skin cold spikes
    float w_hail = (hail_we != nullptr) ? fmaxf(hail_we[idx], 0.0f) : 0.0f;
    float hail_rate = (precip_hail_rate != nullptr) ? fmaxf(precip_hail_rate[idx], 0.0f) : 0.0f;
    float snow_rate = (precip_solid_rate != nullptr) ? fmaxf(precip_solid_rate[idx], 0.0f) : 0.0f;
    float rain_rate_in = (precip_liq_rate != nullptr) ? fmaxf(precip_liq_rate[idx], 0.0f) : 0.0f;

    float g_tot = dlw_out_dt + dhl_dt + g0_coeff;
    float melt_rate = 0.0f; // kg/(m^2*s)
    float q_melt_fall = 0.0f;
    float dq_melt_dt = 0.0f;
    float dswe_fall = snow_rate * dt;

    // 1a. Synoptic snowfall onto warm bare ground: dt-independent steady-state energy cap (g_tot).
    //     Light wet snow melts cleanly; heavy wet snow exceeding g_tot*(T_skin-273.15) naturally begins accumulating!
    if (dswe_fall > 0.0f && (t_skin > 274.5f || t_so0 > 276.15f) && swe <= 0.05f) {
        float q_snow_max = g_tot * fmaxf(t_skin - 273.15f, 0.0f) * 0.85f;
        float q_snow_use = fminf(snow_rate * LF, q_snow_max);
        float snow_melt_r = q_snow_use / LF;
        melt_rate += snow_melt_r;
        q_melt_fall += q_snow_use;
        dswe_fall = fmaxf(snow_rate - snow_melt_r, 0.0f) * dt;
    }

    // 1b. Convective hail/graupel: cold ground merges into snowpack; warm ground enters prognostic
    //     surface hail reservoir w_hail [kg/m^2] with Poisson fractional cover & finite physical heat-transfer melt.
    float f_hail = 0.0f;
    if (hail_rate > 0.0f || w_hail > 1.0e-5f) {
        bool cold_pack_regime = (swe > 0.20f) || (t_skin <= 274.5f && t_so0 <= 275.5f);
        if (cold_pack_regime) {
            dswe_fall += hail_rate * dt + w_hail;
            w_hail = 0.0f;
        } else {
            w_hail += hail_rate * dt;
            // Poisson monolayer coverage (W0 = 6.0 kg/m^2 ~ 1.1 cm packed hail @ 550 kg/m^3)
            // plus spherical stone surface-area law A ~ m^(2/3) so isolated hailstones melt in finite time!
            float w_norm = w_hail / 6.0f;
            f_hail = 1.0f - expf(-w_norm);
            float f_area = 1.0f - expf(-powf(w_norm, 0.6667f));
            float a_3d = 1.0f + 1.5f * (1.0f - f_hail);
            float dt_skin_w = fmaxf(t_skin - 273.15f, 0.0f);
            float dt_so0_w  = fmaxf(t_so0  - 273.15f, 0.0f);
            // Recover atmospheric air temp above freezing directly from bulk flux identity:
            // h_sens = dh_dt * (t_skin - t_air) => dh_dt * (t_air - 273.15) = dh_dt * (t_skin - 273.15) - h_sens
            float dt_air_w = fmaxf(dt_skin_w - h_sens / fmaxf(dh_dt, 1.0f), 0.0f);

            // Physical dt-independent heat fluxes into 0 C melting hailstones [W/m^2]:
            //   soil conduction + turbulent air sensible/condensation + net ice radiation + warm rain enthalpy
            float q_h_soil = f_area * g0_bare * dt_so0_w;
            float q_h_air  = f_area * a_3d * (dh_dt + 0.5f * dle_dt) * dt_air_w;
            float q_h_rad  = f_area * fmaxf(0.45f * fmaxf(swdown[idx], 0.0f) + emis * (lw_in - 315.65f), 0.0f);
            float q_h_rain = f_area * a_3d * 4186.0f * rain_rate_in * dt_air_w;

            // Surface-coupled melt sink cannot cool bare/composite skin below 273.15 K
            float q_h_sfc_pot = q_h_soil + q_h_air + q_h_rad;
            float q_h_tot_pot = q_h_sfc_pot + q_h_rain;
            if (q_h_tot_pot > 1.0e-4f) {
                float dw_pot  = (q_h_tot_pot * dt) / LF;
                float dw_melt = fminf(w_hail, dw_pot);
                w_hail -= dw_melt;
                if (w_hail < 1.0e-5f) {
                    dw_melt += w_hail;
                    w_hail = 0.0f;
                }
                melt_rate += dw_melt / dt;
                float frac_used = fminf(dw_melt / fmaxf(dw_pot, 1.0e-9f), 1.0f);
                // Smoothly taper surface-extracted cooling as T_skin approaches 273.15 K (0 C ice floor)
                float f_above0 = fminf(dt_skin_w / 1.5f, 1.0f);
                q_melt_fall += q_h_sfc_pot * frac_used * f_above0;
                dq_melt_dt  += (q_h_sfc_pot * frac_used / 1.5f) * ((dt_skin_w < 1.5f) ? 1.0f : 0.0f);
            }
            // High-albedo reflection of fresh white hail blanket (alpha_hail ~ 0.55)
            float sw_refl_hail = f_hail * fmaxf(0.55f - alb_eff, 0.0f) * fmaxf(swdown[idx], 0.0f);
            sw_net = fmaxf(sw_net - sw_refl_hail, 0.0f);
        }
    }
    if (hail_we != nullptr) {
        hail_we[idx] = w_hail;
    }

    float c_hail = fminf(w_hail, 30.0f) * 2090.0f;
    float c_skin = 1200.0f * (1.0f + 1.50f * urb_f) + 12600.0f * f_snow + c_hail;
    float eff_cap = g_tot + dq_melt_dt + c_skin / dt;

    // Surface residual energy flux: exact Kirchhoff law F = SW_net + emis*LW_down - emis*sigma*T^4 - H - LE - G0 - Q_melt
    float t_skin_prev = t_skin;
    float f_res = sw_net + emis * lw_in - lw_out - h_sens - le_lat - g0 - q_melt_fall;
    float delta_tsk = f_res / eff_cap;

    t_skin += fminf(fmaxf(delta_tsk, -5.0f), 5.0f);

    // Snowpack melt check: true two-tile fractional snowmelt (ECMWF HTESSEL / ICON TERRA / Noah-MP).
    // 1. Evaluate melt energy strictly on the snow tile (using snow-tile albedo sn_alb, NOT bare/canopy
    //    SW absorption!) so solar energy absorbed by dark forest canopies & exposed slopes warms T_skin
    //    freely above 0 C instead of being stolen to melt snow and clamp composite T_skin to 0 C.
    // 2. Only the open snow-covered fraction f_snow is capped at 273.15 K (independent of timestep dt).
    float e_warm_sn = 0.0f;
    float melt_pack_mm = 0.0f;
    if (swe > 0.0f && t_skin > 273.15f) {
        float t_tent = t_skin;
        float f_melt_eff = fminf(fmaxf(f_snow, 0.005f), 1.0f);
        float sw_bare_excess = fmaxf((sn_alb - alb_eff) * fmaxf(swdown[idx], 0.0f), 0.0f);
        float f_at_melt_sn = fmaxf(f_res - sw_bare_excess + g_tot * (t_skin_prev - 273.15f), 0.0f);
        float q_melt_avail = fminf(f_melt_eff * f_at_melt_sn, (t_tent - 273.15f) * eff_cap); // W/m^2 on snow tile
        float e_avail = q_melt_avail * dt;
        if (has_snow_state && t_sn < 273.15f) {
            // Warm bulk snowpack to 273.15 K (cold content) before melting begins
            float c_snow = fminf(swe, 300.0f) * 2090.0f; // J/(m^2*K)
            float e_cold = c_snow * (273.15f - t_sn);
            e_warm_sn = fminf(e_avail, e_cold);
            if (c_snow > 0.0f) {
                t_sn = fminf(t_sn + e_warm_sn / c_snow, 273.15f);
            }
            e_avail -= e_warm_sn;
        }
        float melt_pack = fminf(e_avail / (LF * dt), swe / dt);
        melt_pack_mm = melt_pack * dt;
        float swe_rem = fmaxf(swe - melt_pack_mm, 0.0f);
        if (swe_rem <= 1.0e-4f) {
            melt_pack_mm += swe_rem;
            swe_rem = 0.0f;
        }
        swe = swe_rem;
        float q_used = (e_warm_sn + melt_pack * dt * LF) / dt;
        t_skin = fmaxf(t_tent - q_used / eff_cap, 273.15f);
    }

    tsk[idx] = t_skin;
    // Implicitly update atmospheric H and LE using linearized dH/dT_skin and dLE/dT_skin so
    // the surface energy balance and atmospheric surface fluxes close exactly!
    float dtsk_final = t_skin - t_skin_prev;
    float h_sens_new = fminf(fmaxf(h_sens + dh_dt  * dtsk_final, -500.0f), 800.0f);
    float le_lat_new = fminf(fmaxf(le_lat + dle_dt * dtsk_final, -100.0f), 850.0f);
    hfx[idx] = h_sens_new;
    qfx[idx] = le_lat_new;
    g0 = g0_coeff * (t_skin - t_so0);

    // -------------------------------------------------------------------------
    // 2. Fresh Snowfall Accumulation, Sublimation/Frost Mass Balance (L7) & Canopy Interception
    // -------------------------------------------------------------------------
    // Deduct snow sublimation (>0) or add frost deposition (<0) to SWE for exact water conservation
    float e_snow_extra = le_lat - (edir[idx] + ecan[idx] + etran[idx]);
    if (swe > 0.0f && e_snow_extra > 0.0f) {
        float dswe_subl = (e_snow_extra / LS) * dt;
        swe = fmaxf(swe - dswe_subl, 0.0f);
    } else if (e_snow_extra < 0.0f && (swe > 0.0f || t_skin < 273.15f)) {
        // Frost deposition onto snowpack/subfreezing ground
        swe += (-e_snow_extra / LS) * f_snow * dt;
    }

    if (dswe_fall > 1.0e-7f) {
        float new_swe = swe + dswe_fall;
        // Temperature-dependent fresh snow density (Hedstrom & Pomeroy 1998: 70 kg/m^3 cold powder .. 150 kg/m^3 wet)
        float rho_fresh = fminf(fmaxf(67.9f + 51.3f * expf(fminf(t_skin - 273.15f, 0.0f) / 2.6f), 70.0f), 150.0f);
        float vol_tot = (swe / fmaxf(sn_rho, 70.0f)) + (dswe_fall / rho_fresh);
        sn_rho = fminf(fmaxf(new_swe / fmaxf(vol_tot, 1.0e-7f), 70.0f), 450.0f);
        float refresh_w = fminf(dswe_fall / fmaxf(new_swe, 0.25f), 1.0f);
        sn_alb = (1.0f - refresh_w) * sn_alb + refresh_w * snoalb_max;
        if (has_snow_state && new_swe > 1.0e-7f) {
            float t_fall = fminf(fmaxf(t_skin, 180.0f), 273.15f);
            t_sn = (swe * t_sn + dswe_fall * t_fall) / new_swe;
        }
        swe = new_swe;
    }

    // Canopy interception of rainfall + canopy evaporation update -> throughfall drip
    float vfrac = (veg_frac_in != nullptr) ? fminf(fmaxf(veg_frac_in[idx], 0.0f), 1.0f) : 0.70f;
    float lai_val = (lai_in != nullptr) ? fmaxf(lai_in[idx], 0.1f) : 2.0f;
    float w_can_max = fmaxf(0.15e-3f * lai_val * WATER_RHO * vfrac, 0.01f);
    float w_can = fmaxf(canwat[idx] - (ecan[idx] / LV) * dt, 0.0f);
    float rain_rate_s = (precip_liq_rate != nullptr) ? fmaxf(precip_liq_rate[idx], 0.0f) : 0.0f;
    float rain_veg = rain_rate_s * vfrac * dt;
    float rain_bare = rain_rate_s * (1.0f - vfrac) * dt;
    float w_can_add = fminf(rain_veg, fmaxf(w_can_max - w_can, 0.0f));
    float drip_rate = (rain_bare + (rain_veg - w_can_add)) / dt; // kg/(m^2*s)
    w_can += w_can_add;
    canwat[idx] = w_can;

    // -------------------------------------------------------------------------
    // 3. Coupled Snow-Soil Heat Conduction with Exact Enthalpy-Conserving Freeze/Thaw
    // -------------------------------------------------------------------------
    float t_old[6];
    float sm_liq[6];
    float sm_ice[6];
    float cv_base[6];
    float h_old[6];
    float kt[6];

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int idx_k = k * TOTAL_2D + idx;
        t_old[k]  = soil_t[idx_k];
        sm_liq[k] = soil_m[idx_k];
        sm_ice[k] = soil_ice[idx_k];

        float sm_tot = sm_liq[k] + sm_ice[k];
        // Sensible volumetric heat capacity [J/(m^3*K)] and exact initial volumetric enthalpy H [J/m^3]
        // relative to thawed liquid at 273.15 K: H(T) = Cv_base * (T - 273.15) - rho_w * L_f * theta_ice
        cv_base[k] = SOIL_C_DRY + sm_liq[k] * WATER_C_VOL + sm_ice[k] * ICE_C_VOL;
        h_old[k]   = cv_base[k] * (t_old[k] - 273.15f) - WATER_RHO * LF * sm_ice[k];

        // Blended thermal conductivity
        kt[k] = SOIL_KT_REF * (0.3f + 0.7f * (sm_tot / th_sat)) + sm_ice[k] * ICE_KT;
    }

    // Exact Schur-complement coupling of 1-layer prognostic snow node t_sn into soil Layer 0!
    // Snow tile conducts heat from t_sn <-> soil[0] (identical to a 7-layer snow+soil Thomas solve).
    bool couple_snow = (has_snow_state && swe > 0.1f && f_snow > 1.0e-4f);
    float alpha_sn = 0.0f, beta_sn = 0.0f, c_snow_cpl = 0.0f;
    float g_top_diag = g0_coeff;
    float g_top_rhs  = g0_coeff * t_skin;
    if (couple_snow) {
        c_snow_cpl = fminf(swe, 300.0f) * 2090.0f; // J/(m^2*K)
        float k_sn_top = (e_warm_sn > 0.0f) ? 0.0f : (1.0f / (r_snow_half + 1.0e-3f));
        float k_sn_bot = 1.0f / (r_snow_half + r_soil0 + r_veg);
        float den_sn   = (c_snow_cpl / dt) + k_sn_top + k_sn_bot;
        alpha_sn = ((c_snow_cpl / dt) * t_sn + k_sn_top * fminf(t_skin, 273.15f)) / den_sn;
        beta_sn  = k_sn_bot / den_sn;
        // Bare tile (1 - f_snow) connects to t_skin; snow tile (f_snow) connects to t_sn = alpha_sn + beta_sn*T0
        g_top_diag = (1.0f - f_snow) * g0_bare + f_snow * k_sn_bot * (1.0f - beta_sn);
        g_top_rhs  = (1.0f - f_snow) * g0_bare * t_skin + f_snow * k_sn_bot * alpha_sn;
    }

    // Tridiagonal system: a[k]*T*[k-1] + b[k]*T*[k] + c[k]*T*[k+1] = d[k]
    float a[6], b[6], c[6], d[6];

    // Layer 0 (Top 2 cm)
    float flux_coeff_01 = 0.5f * (kt[0] + kt[1]) / C_SOIL_DZMID[0];
    a[0] = 0.0f;
    b[0] = (cv_base[0] * C_SOIL_DZ[0] / dt) + g_top_diag + flux_coeff_01;
    c[0] = -flux_coeff_01;
    d[0] = (cv_base[0] * C_SOIL_DZ[0] / dt) * t_old[0] + g_top_rhs;

    // Layers 1 to 4 (Interior)
    #pragma unroll
    for (int k = 1; k < 5; ++k) {
        float f_km1 = 0.5f * (kt[k - 1] + kt[k]) / C_SOIL_DZMID[k - 1];
        float f_kp1 = 0.5f * (kt[k] + kt[k + 1]) / C_SOIL_DZMID[k];

        a[k] = -f_km1;
        b[k] = (cv_base[k] * C_SOIL_DZ[k] / dt) + f_km1 + f_kp1;
        c[k] = -f_kp1;
        d[k] = (cv_base[k] * C_SOIL_DZ[k] / dt) * t_old[k];
    }

    // Layer 5 (Bottom 1.0 m down to 2.1 m; couples to annual deep-soil SOILTEMP lower BC when provided)
    float f_45 = 0.5f * (kt[4] + kt[5]) / C_SOIL_DZMID[4];
    float f_deep = 0.0f;
    float t_deep = t_old[5];
    if (t_deep_in != nullptr) {
        float td_raw = t_deep_in[idx];
        if (td_raw > 180.0f && td_raw < 330.0f) {
            t_deep = fminf(fmaxf(td_raw, 220.0f), 315.0f);
            // Physical Noah/HTESSEL bottom conduction across 0.5*dz5 + 1.0 m deep subsoil buffer
            f_deep = kt[5] / (0.5f * C_SOIL_DZ[5] + 1.0f);
        }
    }
    a[5] = -f_45;
    b[5] = (cv_base[5] * C_SOIL_DZ[5] / dt) + f_45 + f_deep;
    c[5] = 0.0f;
    d[5] = (cv_base[5] * C_SOIL_DZ[5] / dt) * t_old[5] + f_deep * t_deep;

    // Thomas Forward Sweep
    float c_p[6], d_p[6];
    c_p[0] = c[0] / b[0];
    d_p[0] = d[0] / b[0];

    #pragma unroll
    for (int k = 1; k < 6; ++k) {
        float denom = b[k] - a[k] * c_p[k - 1];
        c_p[k] = (k < 5) ? (c[k] / denom) : 0.0f;
        d_p[k] = (d[k] - a[k] * d_p[k - 1]) / denom;
    }

    // Back substitution -> provisional conductive temperatures t_star[k]
    float t_star[6];
    t_star[5] = d_p[5];
    #pragma unroll
    for (int k = 4; k >= 0; --k) {
        t_star[k] = d_p[k] - c_p[k] * t_star[k + 1];
    }

    // Back-substitute coupled snow temperature t_sn (basal warming above 273.15 K melts snow!)
    float basal_melt_mm = 0.0f;
    if (couple_snow) {
        float t_sn_raw = alpha_sn + beta_sn * t_star[0];
        if (t_sn_raw > 273.15f) {
            float e_basal = c_snow_cpl * (t_sn_raw - 273.15f);
            basal_melt_mm = fminf(e_basal / LF, swe);
            swe = fmaxf(swe - basal_melt_mm, 0.0f);
            t_sn = 273.15f;
        } else {
            t_sn = fmaxf(t_sn_raw, 180.0f);
        }
    } else if (has_snow_state) {
        t_sn = fminf(t_skin, 273.15f);
    }

    // Exact Enthalpy-Conserving Phase-Change Inversion (zero freeze/thaw energy ratchet across 0 C!)
    // Conductive energy increment dE_k = Cv_base_k * (T*_k - T_old_k) updates H_new = H_old + dE_k exactly.
    // Invert strictly monotone H(T) = Cv_base_k * (T - 273.15) - rho_w * L_f * theta_ice_eq(T) = H_new.
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float sm_tot = sm_liq[k] + sm_ice[k];
        float h_new  = h_old[k] + cv_base[k] * (t_star[k] - t_old[k]);
        float tk;

        if (h_new >= 0.0f || sm_tot <= th_wilt) {
            // Completely thawed (or dry below wilting point where no freezable water exists)
            tk = 273.15f + h_new / cv_base[k];
            sm_liq[k] = sm_tot;
            sm_ice[k] = 0.0f;
        } else {
            // Sub-freezing enthalpy: H(t_lo) <= h_new < H(273.15) = 0
            float t_lo = fmaxf(273.15f + h_new / cv_base[k], 180.0f);
            float t_hi = 273.15f;
            float ice_mid = 0.0f;
            #pragma unroll
            for (int it = 0; it < 20; ++it) {
                float t_mid = 0.5f * (t_lo + t_hi);
                float subz  = 273.15f - t_mid;
                float psi_t = (LF * subz) / (GRAV * t_mid);
                float th_lmax = th_sat * powf(fmaxf(psi_t / psi_sat, 1.0f), -1.0f / b_exp);
                th_lmax = fminf(fmaxf(th_lmax, th_wilt), th_sat);
                ice_mid = fmaxf(sm_tot - th_lmax, 0.0f);
                float h_mid = cv_base[k] * (t_mid - 273.15f) - WATER_RHO * LF * ice_mid;
                if (h_mid < h_new) {
                    t_lo = t_mid;
                } else {
                    t_hi = t_mid;
                }
            }
            tk = 0.5f * (t_lo + t_hi);
            float subz  = fmaxf(273.15f - tk, 0.0f);
            float psi_t = (LF * subz) / (GRAV * tk);
            float th_lmax = th_sat * powf(fmaxf(psi_t / psi_sat, 1.0f), -1.0f / b_exp);
            th_lmax = fminf(fmaxf(th_lmax, th_wilt), th_sat);
            sm_ice[k] = fmaxf(sm_tot - th_lmax, 0.0f);
            sm_liq[k] = sm_tot - sm_ice[k];
        }

        int idx_k = k * TOTAL_2D + idx;
        soil_t[idx_k]   = tk;
        soil_m[idx_k]   = sm_liq[k];
        soil_ice[idx_k] = sm_ice[k];
    }

    // Complete snowpack liquid retention, refreezing, compaction & albedo aging using coupled t_sn
    float drip_to_soil_rate = drip_rate;
    if (has_snow_state) {
        float rain_sn_mm = (swe > 0.0f) ? (f_snow * drip_rate * dt) : 0.0f;
        drip_to_soil_rate = drip_rate - rain_sn_mm / dt;
        w_sn_liq += melt_pack_mm + basal_melt_mm + rain_sn_mm;

        if (swe > 0.1f && t_sn < 273.15f && w_sn_liq > 0.0f) {
            float c_snow = fminf(swe, 300.0f) * 2090.0f;
            float w_refr = fminf(w_sn_liq, c_snow * (273.15f - t_sn) / LF);
            w_sn_liq -= w_refr;
            swe += w_refr;
            t_sn = fminf(t_sn + (w_refr * LF) / c_snow, 273.15f);
        }

        float w_liq_max = 0.08f * swe;
        float w_drain_mm = fmaxf(w_sn_liq - w_liq_max, 0.0f);
        w_sn_liq -= w_drain_mm;
        melt_rate += w_drain_mm / dt;
    } else {
        melt_rate += (melt_pack_mm + basal_melt_mm) / dt;
    }

    if (swe > 0.0f) {
        // Anderson (1976) / Jordan (1991) / ECMWF HTESSEL two-term snowpack compaction:
        // 1) Destructive metamorphism (settles fresh dendritic snow; shuts off exponentially above 150 kg/m^3)
        // 2) Overburden viscous creep under snowpack weight (0.5 * g * SWE / eta)
        float t_snow = has_snow_state ? t_sn : fminf(0.5f * (t_skin + fminf(t_so0, 273.15f)), 273.15f);
        float dt_sub = fmaxf(273.15f - t_snow, 0.0f);
        float c_wet = (t_skin >= 273.10f) ? 2.0f : 1.0f;
        float r_meta = c_wet * 2.778e-6f * expf(-0.04f * dt_sub - 0.046f * fmaxf(sn_rho - 150.0f, 0.0f));
        float eta_snow = 3.7e6f * expf(0.08f * dt_sub + 0.021f * sn_rho);
        float r_over = (0.5f * GRAV * swe) / fmaxf(eta_snow, 1.0e5f);
        float cr = fminf(r_meta + r_over, 5.0e-5f);
        sn_rho = fminf(sn_rho * (1.0f + cr * dt), 450.0f);
        sn_h = swe / sn_rho;

        // Albedo aging capped by spatial SNOALB
        float alb_decay = (t_skin >= 273.15f) ? (dt / 1.5e5f) : (dt / 1.0e6f);
        float alb_min = (t_skin >= 273.15f) ? fminf(0.55f, snoalb_max * 0.80f) : fminf(0.70f, snoalb_max * 0.90f);
        if (sn_alb > alb_min) {
            sn_alb = fmaxf(sn_alb - alb_decay * (sn_alb - alb_min), alb_min);
        }
    } else {
        sn_h = 0.0f;
        sn_rho = 100.0f;
        sn_alb = snoalb_max;
    }

    snow_we[idx]     = swe;
    snow_h[idx]      = sn_h;
    snow_rho[idx]    = sn_rho;
    snow_albedo[idx] = sn_alb;
    if (snow_t != nullptr) snow_t[idx] = t_sn;
    if (snow_liq != nullptr) snow_liq[idx] = w_sn_liq;

    // -------------------------------------------------------------------------
    // 4. Multi-Layer Non-Linear Richards Equation Soil Moisture Transport
    // -------------------------------------------------------------------------
    float d_diff[6];
    float k_hyd[6];

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float s_rel = fminf(fmaxf(sm_liq[k] / th_sat, 0.05f), 1.0f);
        // Ice impedance factor: impedance exponentially reduces hydraulic flow in frozen soil
        float f_ice = powf(10.0f, -6.0f * (sm_ice[k] / th_sat));

        // Clapp-Hornberger hydraulic conductivity and diffusivity
        k_hyd[k]  = k_sat * powf(s_rel, 2.0f * b_exp + 3.0f) * f_ice;
        d_diff[k] = -(b_exp * k_sat * (-psi_sat) / th_sat) * powf(s_rel, b_exp + 2.0f) * f_ice;
        d_diff[k] = fmaxf(d_diff[k], 1.0e-8f);
    }

    // Water fluxes:
    // Infiltration into top 2 cm layer (Layer 0): snowmelt + rainfall throughfall + bare-ground dew
    float dew_soil_rate = (e_snow_extra < 0.0f) ? ((-e_snow_extra * (1.0f - f_snow)) / LV) : 0.0f;
    float q_infil = (melt_rate + drip_to_soil_rate + dew_soil_rate) / WATER_RHO; // m/s
    float e_dir_ms = edir[idx] / (LV * WATER_RHO); // m/s bare soil evaporation loss
    // L1: Fixed Horton/Green-Ampt infiltration capacity sign (unsaturated pore space pulls water IN!)
    // Includes frozen-soil ice impedance and urban imperviousness.
    float avail_pore0 = fmaxf(th_sat - sm_liq[0] - sm_ice[0], 0.0f);
    float f_ice0 = powf(10.0f, -6.0f * (sm_ice[0] / th_sat));
    float perm_infil = fmaxf(1.0f - 0.85f * urb_f, 0.10f);
    float max_infil = perm_infil * k_sat * f_ice0 * (1.0f + psi_sat * (avail_pore0 / th_sat) / (0.5f * C_SOIL_DZ[0]));
    max_infil = fmaxf(max_infil, 1.0e-7f);

    float sfc_runoff = fmaxf(q_infil - max_infil, 0.0f);
    float actual_infil = q_infil - sfc_runoff;

    float runoff_sfc_tot = sfc_runoff * WATER_RHO; // kg/(m^2*s)

    // Root-zone transpiration sink distribution
    float e_trans_ms = etran[idx] / (LV * WATER_RHO);

    // Moisture tridiagonal system
    float a_m[6], b_m[6], c_m[6], d_m[6];

    // L2: Layer 0 receives actual_infil at top and drains downward by K_{0+1/2} = 0.5*(k_hyd[0]+k_hyd[1])
    // (exact telescoping match with Layer 1's gravitational inflow -> zero phantom water!)
    float diff_01 = 0.5f * (d_diff[0] + d_diff[1]) / C_SOIL_DZMID[0];
    a_m[0] = 0.0f;
    b_m[0] = (C_SOIL_DZ[0] / dt) + diff_01;
    c_m[0] = -diff_01;
    d_m[0] = (C_SOIL_DZ[0] / dt) * sm_liq[0] + actual_infil - e_dir_ms - C_ROOT_FRAC[0] * e_trans_ms
             - 0.5f * (k_hyd[0] + k_hyd[1]);

    #pragma unroll
    for (int k = 1; k < 5; ++k) {
        float d_km1 = 0.5f * (d_diff[k - 1] + d_diff[k]) / C_SOIL_DZMID[k - 1];
        float d_kp1 = 0.5f * (d_diff[k] + d_diff[k + 1]) / C_SOIL_DZMID[k];
        float grav_flux = 0.5f * (k_hyd[k - 1] + k_hyd[k]) - 0.5f * (k_hyd[k] + k_hyd[k + 1]);

        a_m[k] = -d_km1;
        b_m[k] = (C_SOIL_DZ[k] / dt) + d_km1 + d_kp1;
        c_m[k] = -d_kp1;
        d_m[k] = (C_SOIL_DZ[k] / dt) * sm_liq[k] - C_ROOT_FRAC[k] * e_trans_ms + grav_flux;
    }

    // Layer 5 (Bottom boundary at 2.10 m, gravitational bottom drainage)
    float d_45 = 0.5f * (d_diff[4] + d_diff[5]) / C_SOIL_DZMID[4];
    float q_drain = k_hyd[5]; // Free gravitational drainage
    float runoff_sub_tot = q_drain * WATER_RHO; // kg/(m^2*s)

    a_m[5] = -d_45;
    b_m[5] = (C_SOIL_DZ[5] / dt) + d_45;
    c_m[5] = 0.0f;
    d_m[5] = (C_SOIL_DZ[5] / dt) * sm_liq[5] - C_ROOT_FRAC[5] * e_trans_ms + (0.5f * (k_hyd[4] + k_hyd[5]) - q_drain);

    // Thomas sweep for moisture
    c_p[0] = c_m[0] / b_m[0];
    d_p[0] = d_m[0] / b_m[0];

    #pragma unroll
    for (int k = 1; k < 6; ++k) {
        float denom = b_m[k] - a_m[k] * c_p[k - 1];
        c_p[k] = (k < 5) ? (c_m[k] / denom) : 0.0f;
        d_p[k] = (d_m[k] - a_m[k] * d_p[k - 1]) / denom;
    }

    float sm_new[6];
    sm_new[5] = d_p[5];
    #pragma unroll
    for (int k = 4; k >= 0; --k) {
        sm_new[k] = d_p[k] - c_p[k] * sm_new[k + 1];
    }

    // L9: Enforce strict pore-space capacity (sm_liq + sm_ice <= th_sat) & route excess to runoff.
    // Layer 0 (top 2 cm crust) can dry down to air-dry 0.5*th_wilt matching dry_lim -> 0 (no phantom water!).
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float sm_liq_max = fmaxf(th_sat - sm_ice[k], 0.02f);
        float sm_liq_min = (k == 0) ? fminf(0.5f * th_wilt, sm_liq_max) : fminf(th_wilt, sm_liq_max);
        float excess = fmaxf(sm_new[k] - sm_liq_max, 0.0f);
        if (excess > 0.0f) {
            float ex_flux = (excess * C_SOIL_DZ[k] / dt) * WATER_RHO;
            if (k == 0) runoff_sfc_tot += ex_flux;
            else        runoff_sub_tot += ex_flux;
        }
        float sm_updated = fminf(fmaxf(sm_new[k], sm_liq_min), sm_liq_max);
        soil_m[k * TOTAL_2D + idx] = sm_updated;
    }
    runoff_sfc[idx] = runoff_sfc_tot;
    runoff_sub[idx] = runoff_sub_tot;
}

/**
 * Kernel 3: kernel_apply_surface_tendencies
 * Couples surface fluxes (tau_x, tau_y, H, LE) into atmospheric level 0 (k=0).
 */
__global__ void kernel_apply_surface_tendencies(
    float* __restrict__ u_atm,        // [TOTAL_3D]
    float* __restrict__ v_atm,        // [TOTAL_3D]
    float* __restrict__ th_atm,       // [TOTAL_3D]
    float* __restrict__ qv_atm,       // [TOTAL_3D]
    const float* __restrict__ tau_x,  // [TOTAL_2D]
    const float* __restrict__ tau_y,  // [TOTAL_2D]
    const float* __restrict__ hfx,    // [TOTAL_2D]
    const float* __restrict__ qfx,    // [TOTAL_2D]
    const float* __restrict__ z3d_w,  // [TOTAL_3D]
    const float* __restrict__ p_base, // [TOTAL_3D]
    const float* __restrict__ p_atm,  // [TOTAL_3D]
    const float* __restrict__ th_base,// [TOTAL_3D]
    float dt                          // Integration time step [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int idx = tj * NX_STRIDE + ti;
    int idx_k0 = idx;

    float dz0 = fmaxf(z3d_w[TOTAL_2D + idx] - z3d_w[idx], 5.0f);

    float p0 = p_base[idx_k0] + p_atm[idx_k0];
    float th0 = th_atm[idx_k0];
    float t0 = th0 * powf(p0 / P_REF, KAPPA);
    float q0 = fmaxf(qv_atm[idx_k0], 0.0f);
    float rho0 = p0 / (RD * t0 * (1.0f + 0.608f * q0));

    float inv_rho_dz = 1.0f / (rho0 * dz0);

    float max_du = 0.5f * fabsf(u_atm[idx_k0]);
    float max_dv = 0.5f * fabsf(v_atm[idx_k0]);
    float du = fminf(fmaxf(tau_x[idx] * inv_rho_dz * dt, -max_du), max_du);
    float dv = fminf(fmaxf(tau_y[idx] * inv_rho_dz * dt, -max_dv), max_dv);

    u_atm[idx_k0] += du;
    v_atm[idx_k0] += dv;

    float pi_inv = powf(P_REF / p0, KAPPA);
    float dth = (hfx[idx] / CP) * inv_rho_dz * pi_inv * dt;
    dth = fminf(fmaxf(dth, -2.0f), 2.0f);
    th_atm[idx_k0] += dth;

    float dqv = (qfx[idx] / LV) * inv_rho_dz * dt;
    dqv = fminf(fmaxf(dqv, -0.001f), 0.001f);
    qv_atm[idx_k0] = fmaxf(qv_atm[idx_k0] + dqv, 0.0f);
}

} // extern "C"
