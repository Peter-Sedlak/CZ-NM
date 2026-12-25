// src/phys/phys_aerosol.cu - GPU-Native Aerosol Microphysics: Gravitational Settling, Wet Scavenging & Dynamic Surface Emissions
// Production module for CZ-NM C160 L90 Hybrid Coordinates.
//
// Key Features:
// 1. Unconditionally Stable, Mass-Conserving Implicit Upwind Vertical Settling Sweep:
//    - Species-dependent terminal settling velocities at surface air density (RHO_0 = 1.225 kg/m^3):
//        * Mineral Dust (coarse mode, ~3.0 um): V_dust ~ 0.012 m/s (1.2 cm/s)
//        * Sea Salt (coarse marine mode, ~2.5 um): V_ss ~ 0.008 m/s (0.8 cm/s)
//        * Sulfate (SO4, submicron accumulation mode, ~0.4 um): V_so4 ~ 0.0002 m/s (0.02 cm/s)
//        * Black Carbon (soot, submicron, ~0.15 um): V_bc ~ 0.0001 m/s (0.01 cm/s)
//        * Organic Carbon (submicron, ~0.25 um): V_oc ~ 0.00015 m/s (0.015 cm/s)
//    - Stokes-Cunningham slip scaling with altitude: V_k = V_0 * sqrt(RHO_0 / rho_k).
//    - Mass-conserving top-to-bottom implicit sweep for layer aerosol optical depth / mass M_k:
//        M_k^(n+1) = (M_k^n + Flux_in) / (1 + Cr_k),  Flux_out = Cr_k * M_k^(n+1)
//      Guarantees sum_k M_k^(n+1) + Flux_surface == sum_k M_k^n to machine precision!
//
// 2. Multi-Phase Wet Scavenging (In-Cloud Rainout & Below-Cloud Washout):
//    - Driven by precipitation flux P_flux(k) from microphysical rain/snow (qr, qs) and convective rain.
//    - Filtered to physical rain rates (> 0.05 mm/hr = 1.4e-5 kg/(m^2 s)) to preserve dry desert plumes.
//    - Species-dependent scavenging efficiencies E_scav (m^2/kg):
//        * Soluble / hydrophilic species (Sulfate, Sea Salt): E = 0.08 m^2/kg
//        * Mineral Dust (efficient impaction collection): E = 0.04 m^2/kg
//        * Organic Carbon: E = 0.04 m^2/kg
//        * Black Carbon (partially hydrophobic when fresh): E = 0.02 m^2/kg
//    - Exponential scavenging decay: M_k(t + dt) = M_k(t) * exp(-min(E * P_flux * dt, 4.0)).
//
// 3. Phase 3 Dynamic Surface Aerosol Emissions:
//    - Mineral Dust (AFWA/GOCART style): Wind erosion threshold based on surface friction and soil moisture;
//      flux proportional to u_*^3 into the lowest model layer across desert source basins.
//    - Sea Salt (Monahan/Gong style): Bubble bursting marine spray over open ocean proportional to U_sfc^3.4.
//    - Anthropogenic & Biomass Burning (SO4, BC, OC): Continuous background surface injection using
//      climatological baseline source distributions to establish a self-sustaining lifecycle.

#include "common.cuh"

constexpr float RHO_0 = 1.225f; // Reference surface air density (kg/m^3)

// Baseline settling velocities at surface air density (m/s)
// Scaled to optical-mass-weighted effective terminal velocities (AeroCom / GOCART)
constexpr float V_SETTLE_DUST = 0.0075f; // Long-range transported mineral dust (0.75 cm/s)
constexpr float V_SETTLE_SS   = 0.0035f; // Optical marine sea salt accumulation mode (0.35 cm/s)
constexpr float V_SETTLE_SO4  = 0.0002f; // Submicron sulfate (0.02 cm/s)
constexpr float V_SETTLE_BC   = 0.0001f; // Submicron soot (0.01 cm/s)
constexpr float V_SETTLE_OC   = 0.00015f;// Submicron organic carbon (0.015 cm/s)

// Wet scavenging efficiency factors (m^2 / kg)
constexpr float E_SCAV_SO4    = 0.08f;
constexpr float E_SCAV_SS     = 0.08f;
constexpr float E_SCAV_DUST   = 0.04f;
constexpr float E_SCAV_OC     = 0.04f;
constexpr float E_SCAV_BC     = 0.02f;

// Terminal hydrometeor fall speeds for flux diagnosis (m/s)
constexpr float V_FALL_RAIN   = 5.0f;
constexpr float V_FALL_SNOW   = 1.2f;

// Phase 3 Dynamic Surface Emission Coefficients (calibrated for L90 boundary layer resolution)
// 1. Mineral Dust: AFWA/GOCART saltation flux factor
constexpr float C_EMIT_DUST   = 2.6e-4f;   // (s^2 / m^3)
// 2. Sea Salt: Monahan/Gong power-law marine sea spray factor
constexpr float C_EMIT_SS     = 6.2e-10f;  // (m/s)^(-3.4) s^(-1) calibrated for S2S marine AOD equilibrium (~0.06)
// 3. Anthropogenic & Biomass Burning continuous surface background injection turnover rates (~5.5-day lifetime)
constexpr float RATE_EMIT_SO4 = 2.1e-6f;   // s^(-1)
constexpr float RATE_EMIT_BC  = 2.1e-6f;   // s^(-1)
constexpr float RATE_EMIT_OC  = 2.1e-6f;   // s^(-1)

__device__ inline void process_species_column(
    float* __restrict__ q_col,
    const float* __restrict__ rho_lay,
    const float* __restrict__ dm_lay,
    const float* __restrict__ p_flux_lay,
    float v_settle_base,
    float e_scav,
    float dt_phys,
    float v_dry_dep = 0.0f
) {
    // 1. Gravitational Settling + Aerodynamic Surface Dry Deposition (Exp 7 C320+)
    // Machine-precision mass-conserving implicit top-to-bottom sweep:
    // M_k^(n+1) * (1 + Cr_k) = M_k^n + Flux_in
    // Flux_out = Cr_k * M_k^(n+1)
    float Flux_in = 0.0f;
    for (int k = 0; k < NZ; ++k) {
        float rho = rho_lay[k];
        float dm  = dm_lay[k];
        float rho_fac = fminf(fmaxf(sqrtf(RHO_0 / rho), 1.0f), 3.5f);
        float V_s = v_settle_base * rho_fac;
        if constexpr (true) {
            if (k == NZ - 1) {
                V_s += v_dry_dep;
            }
        }

        // Dimensionless Courant number: Cr = rho * V_s * dt / dm
        float Cr = (rho * V_s * dt_phys) / dm;
        float M_new = (q_col[k] + Flux_in) / (1.0f + Cr);
        Flux_in = Cr * M_new;
        q_col[k] = fmaxf(M_new, 0.0f);
    }

    // 2. Wet Scavenging: In-cloud rainout and below-cloud impaction scavenging
    for (int k = 0; k < NZ; ++k) {
        float p_flux = p_flux_lay[k];
        if (p_flux > 1.4e-5f) { // Meaningful precipitation threshold (> 0.05 mm/hr)
            float lambda_scav = e_scav * p_flux;
            float decay = expf(-fminf(lambda_scav * dt_phys, 4.0f));
            q_col[k] = fmaxf(q_col[k] * decay, 0.0f);
        }
    }
}

extern "C" __global__ void aerosol_physics_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ temp,
    const hydro_t* __restrict__ qr,        // 3D prognostic rain water (kg/kg)
    const hydro_t* __restrict__ qs,        // 3D prognostic snow (kg/kg)
    const float* __restrict__ precip_rate, // 2D mean total precipitation rate (kg/(m^2 s)) over dt_phys
    const float* __restrict__ landmask,    // 2D land-sea mask (1 = land, 0 = ocean)
    const int*   __restrict__ soil_type,   // 2D soil category (1-16, 16 = ice/glacier)
    const float* __restrict__ snow_water,  // 2D snow water equivalent (m or kg/m^2)
    const float* __restrict__ smoist,      // 4-layer volumetric soil moisture (m^3/m^3)
    const float* __restrict__ ustar,       // 2D surface friction velocity (m/s)
    const float* __restrict__ ice_fraction,// 2D sea ice concentration (0 to 1)
    const float* __restrict__ ua,          // 3D covariant wind u1
    const float* __restrict__ ub,          // 3D covariant wind u2
    const float* __restrict__ g11_inv,     // 2D metric inverse g11
    const float* __restrict__ g22_inv,     // 2D metric inverse g22
    const float* __restrict__ g12_inv,     // 2D metric inverse g12
    const float* __restrict__ source_dust, // 2D desert dust baseline erodibility source
    const float* __restrict__ source_so4,  // 2D sulfate baseline emission source
    const float* __restrict__ source_bc,   // 2D black carbon baseline emission source
    const float* __restrict__ source_oc,   // 2D organic carbon baseline emission source
    float* __restrict__ aero_dust,
    float* __restrict__ aero_ss,
    float* __restrict__ aero_so4,
    float* __restrict__ aero_bc,
    float* __restrict__ aero_oc,
    float dt_phys
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];
    float sfc_precip_rate = (precip_rate != nullptr) ? fmaxf(precip_rate[idx2], 0.0f) : 0.0f;

    // Local column arrays for thermodynamic state and precipitation flux (NZ = 90)
    float p_mid[NZ], dm_lay[NZ], rho_lay[NZ], p_flux_lay[NZ];
    float q_spec[NZ];

    // 1. Column thermodynamics and precipitation flux reconstruction
    float p_half[NZ + 1];
    for (int k = 0; k <= NZ; ++k) {
        p_half[k] = A_half[k] + B_half[k] * ps_val;
    }

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_top = p_half[k];
        float p_bot = p_half[k + 1];
        p_mid[k]    = 0.5f * (p_top + p_bot);
        float dp    = p_bot - p_top;
        dm_lay[k]   = dp / GRAV; // kg/m^2

        float T_k   = fminf(fmaxf(temp[idx3], 160.0f), 340.0f);
        rho_lay[k]  = p_mid[k] / (RD * T_k);

        // Stratiform hydrometeor fall flux: P = rho * (V_r * qr + V_s * qs)
        float qr_val  = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
        float qs_val  = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;
        float p_strat = 0.0f;
        if (qr_val > 1.0e-7f || qs_val > 1.0e-7f) {
            float rho_fac = fminf(fmaxf(sqrtf(RHO_0 / rho_lay[k]), 1.0f), 3.5f);
            p_strat = rho_lay[k] * (V_FALL_RAIN * qr_val + V_FALL_SNOW * qs_val) * rho_fac;
        }

        // Convective precipitation flux: active in lower/mid troposphere (p > 300 hPa) when significant rain occurs (> 0.05 mm/hr)
        float p_conv = (p_mid[k] > 30000.0f && sfc_precip_rate > 1.4e-5f) ? sfc_precip_rate : 0.0f;

        p_flux_lay[k] = fmaxf(p_strat, p_conv);
    }

    // =========================================================================
    // Phase 3: Dynamic Surface Aerosol Emissions Computation
    // =========================================================================
    float lmask = (landmask != nullptr) ? landmask[idx2] : 0.0f;

    // 1. Mineral Dust Emission (AFWA / GOCART style)
    float emit_dust = 0.0f;
    int stype  = (soil_type != nullptr) ? soil_type[idx2] : 6;
    float swe  = (snow_water != nullptr) ? snow_water[idx2] : 0.0f;
    float u_st = (ustar != nullptr) ? fmaxf(ustar[idx2], 0.0f) : 0.0f;
    float s_du = (source_dust != nullptr) ? fmaxf(source_dust[idx2], 0.0f) : 0.0f;

    // Active over snow-free, non-glaciated land in desert source basins
    if (lmask > 0.5f && lmask < 1.5f && swe < 1.0e-3f && stype != 16 && s_du > 0.02f) {
        // Soil moisture thresholding (Fecan et al. 1999)
        float w_sfc = (smoist != nullptr) ? fmaxf(smoist[idx2], 0.0f) : 0.0f;
        float ustar_thresh = 0.22f; // Baseline dry threshold friction velocity (m/s)
        if (w_sfc > 0.12f) {
            ustar_thresh *= sqrtf(1.0f + 1.21f * powf(100.0f * (w_sfc - 0.12f), 0.68f));
        }

        if (u_st > ustar_thresh) {
            float s_basin = fminf((s_du - 0.02f) / 0.30f, 1.0f);
            float u_st_eff = (true) ? fminf(u_st, 1.2f) : u_st;
            float u_excess = fmaxf(u_st_eff - ustar_thresh, 0.0f);
            emit_dust = C_EMIT_DUST * s_basin * (u_st_eff * u_st_eff) * u_excess * dt_phys;
        }
    }

    // 2. Sea Salt Emission (Monahan / Gong style)
    float emit_ss = 0.0f;
    if (lmask < 0.5f && ua != nullptr && ub != nullptr && g11_inv != nullptr) {
        float f_ice = (ice_fraction != nullptr) ? fminf(fmaxf(ice_fraction[idx2], 0.0f), 1.0f) : 0.0f;
        float open_water = 1.0f - f_ice;
        if (open_water > 0.01f) {
            int idx_bot = idx3D(NZ - 1, p, i, j);
            float u1 = ua[idx_bot];
            float u2 = ub[idx_bot];
            float g11i = g11_inv[idx2];
            float g22i = (g22_inv != nullptr) ? g22_inv[idx2] : g11i;
            float g12i = (g12_inv != nullptr) ? g12_inv[idx2] : 0.0f;
            float u_cnt = g11i * u1 + g12i * u2;
            float v_cnt = g12i * u1 + g22i * u2;
            float wspd_sfc = sqrtf(fmaxf(u1 * u_cnt + u2 * v_cnt, 0.0f));
            float excess_wspd = fmaxf(wspd_sfc - 2.0f, 0.0f);
            if constexpr (true) {
                excess_wspd = fminf(excess_wspd, 28.0f); // Physical hurricane spray cap (30 m/s)
            }
            if (excess_wspd > 0.0f) {
                emit_ss = C_EMIT_SS * open_water * powf(excess_wspd, 3.4f) * dt_phys;
            }
        }
    }

    // 3. Anthropogenic & Biomass Burning Continuous Surface Background Injection
    float emit_so4 = (source_so4 != nullptr) ? (RATE_EMIT_SO4 * fmaxf(source_so4[idx2], 0.0f) * dt_phys) : 0.0f;
    float emit_bc  = (source_bc  != nullptr) ? (RATE_EMIT_BC  * fmaxf(source_bc[idx2],  0.0f) * dt_phys) : 0.0f;
    float emit_oc  = (source_oc  != nullptr) ? (RATE_EMIT_OC  * fmaxf(source_oc[idx2],  0.0f) * dt_phys) : 0.0f;

    // =========================================================================
    // Multi-Species Aerosol Physics Column Update
    // Distribute surface emissions across the planetary / marine boundary layer
    // proportional to layer mass (dm_lay) to represent turbulent plume lofting
    // =========================================================================

    // 1. Boundary layer mass sums for normalized vertical emission injection
    float p_top_dust = (true) ? (ps_val - 25000.0f) : 75000.0f;
    float p_top_ss   = (true) ? (ps_val - 10000.0f) : 90000.0f;
    float p_top_ant  = (true) ? (ps_val - 15000.0f) : 85000.0f;

    float dm_sum_dust = 0.0f;
    float dm_sum_ss   = 0.0f;
    float dm_sum_ant  = 0.0f;
    for (int k = 0; k < NZ; ++k) {
        if (p_mid[k] > p_top_dust) dm_sum_dust += dm_lay[k]; // Convective desert mixed layer (~2.5 km)
        if (p_mid[k] > p_top_ss)   dm_sum_ss   += dm_lay[k]; // Marine boundary layer (~1.0 km)
        if (p_mid[k] > p_top_ant)  dm_sum_ant  += dm_lay[k]; // Planetary boundary layer (~1.5 km)
    }
    float inv_dm_dust = (dm_sum_dust > 0.0f) ? (1.0f / dm_sum_dust) : 0.0f;
    float inv_dm_ss   = (dm_sum_ss   > 0.0f) ? (1.0f / dm_sum_ss)   : 0.0f;
    float inv_dm_ant  = (dm_sum_ant  > 0.0f) ? (1.0f / dm_sum_ant)  : 0.0f;

    // 2. Process Mineral Dust
    for (int k = 0; k < NZ; ++k) {
        float q = fmaxf(aero_dust[idx3D(k, p, i, j)], 0.0f);
        if (emit_dust > 0.0f && p_mid[k] > p_top_dust) {
            q += emit_dust * (dm_lay[k] * inv_dm_dust);
        }
        q_spec[k] = q;
    }
    process_species_column(q_spec, rho_lay, dm_lay, p_flux_lay, V_SETTLE_DUST, E_SCAV_DUST, dt_phys, 0.0020f);
    for (int k = 0; k < NZ; ++k) {
        aero_dust[idx3D(k, p, i, j)] = q_spec[k];
    }

    // 3. Process Sea Salt
    for (int k = 0; k < NZ; ++k) {
        float q = fmaxf(aero_ss[idx3D(k, p, i, j)], 0.0f);
        if (emit_ss > 0.0f && p_mid[k] > p_top_ss) {
            q += emit_ss * (dm_lay[k] * inv_dm_ss);
        }
        q_spec[k] = q;
    }
    process_species_column(q_spec, rho_lay, dm_lay, p_flux_lay, V_SETTLE_SS, E_SCAV_SS, dt_phys, 0.0020f);
    for (int k = 0; k < NZ; ++k) {
        aero_ss[idx3D(k, p, i, j)] = q_spec[k];
    }

    // 4. Process Sulfate (SO4)
    for (int k = 0; k < NZ; ++k) {
        float q = fmaxf(aero_so4[idx3D(k, p, i, j)], 0.0f);
        if (emit_so4 > 0.0f && p_mid[k] > p_top_ant) {
            q += emit_so4 * (dm_lay[k] * inv_dm_ant);
        }
        q_spec[k] = q;
    }
    process_species_column(q_spec, rho_lay, dm_lay, p_flux_lay, V_SETTLE_SO4, E_SCAV_SO4, dt_phys, 0.0018f);
    for (int k = 0; k < NZ; ++k) {
        aero_so4[idx3D(k, p, i, j)] = q_spec[k];
    }

    // 5. Process Black Carbon (BC)
    for (int k = 0; k < NZ; ++k) {
        float q = fmaxf(aero_bc[idx3D(k, p, i, j)], 0.0f);
        if (emit_bc > 0.0f && p_mid[k] > p_top_ant) {
            q += emit_bc * (dm_lay[k] * inv_dm_ant);
        }
        q_spec[k] = q;
    }
    process_species_column(q_spec, rho_lay, dm_lay, p_flux_lay, V_SETTLE_BC, E_SCAV_BC, dt_phys, 0.0018f);
    for (int k = 0; k < NZ; ++k) {
        aero_bc[idx3D(k, p, i, j)] = q_spec[k];
    }

    // 6. Process Organic Carbon (OC)
    for (int k = 0; k < NZ; ++k) {
        float q = fmaxf(aero_oc[idx3D(k, p, i, j)], 0.0f);
        if (emit_oc > 0.0f && p_mid[k] > p_top_ant) {
            q += emit_oc * (dm_lay[k] * inv_dm_ant);
        }
        q_spec[k] = q;
    }
    process_species_column(q_spec, rho_lay, dm_lay, p_flux_lay, V_SETTLE_OC, E_SCAV_OC, dt_phys, 0.0018f);
    for (int k = 0; k < NZ; ++k) {
        aero_oc[idx3D(k, p, i, j)] = q_spec[k];
    }
}
