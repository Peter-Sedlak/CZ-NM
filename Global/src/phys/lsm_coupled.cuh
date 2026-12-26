// src/phys/lsm_coupled.cuh - Coupled Implicit Land Surface Model (LSM), Hydrology & Ocean Interface
// Phase 1B: Polcher/Best/ECMWF exact implicit surface-PBL coupling, 5x5 coupled skin-snow-soil
// thermal solver, prognostic canopy water bucket W_can, conductance-weighted ET with zero phantom
// water, Koren (1999) ice-impedance frozen soil, implicit 4x4 Clapp-Hornberger Richards diffusion,
// Hortonian K_sat infiltration cap, and diagnosed surface+subsurface runoff.
#pragma once
#include "common.cuh"
#include "phys/sfc_similarity.cuh"

constexpr float LSM_SIGMA_SB   = 5.6703744e-8f; // Stefan-Boltzmann constant (W/(m^2 K^4))
constexpr float EMISSIVITY_SFC = 0.985f;        // Unified surface LW emissivity (matches phys_radiation.cu)
constexpr float T_FREEZE_SEA   = 271.35f;       // Freezing point of seawater (-1.8 C)
constexpr float T_MELT_ICE     = 273.15f;       // Melting point of freshwater ice (0.0 C)
constexpr float C_SKIN_LAND    = 2.0e4f;        // Skin layer heat capacity (J/(m^2 K))
constexpr float C_OCEAN_MLD    = 2.045e8f;      // 50m ocean mixed layer heat capacity (J/(m^2 K))
constexpr float TAU_SST_RELAX  = 45.0f * 86400.0f; // 45-day SST climatological relaxation (s)
constexpr float L_FUSION_ICE   = 3.34e5f;       // Latent heat of fusion (J/kg)
constexpr float L_SUBLIM_ICE   = 2.834e6f;      // Latent heat of sublimation (J/kg)

// -----------------------------------------------------------------------------
// USDA / Noah 16-Category Soil Texture Parameter Tables (SOILPARM.TBL)
// -----------------------------------------------------------------------------
__device__ __constant__ float SOIL_MAXSMC[17] = {
    0.451f, 0.395f, 0.410f, 0.435f, 0.485f, 0.484f, 0.451f,
    0.420f, 0.477f, 0.465f, 0.426f, 0.492f, 0.482f, 0.451f,
    1.000f, 0.200f, 0.421f
};
__device__ __constant__ float SOIL_REFSMC[17] = {
    0.314f, 0.174f, 0.179f, 0.249f, 0.369f, 0.347f, 0.314f,
    0.299f, 0.357f, 0.382f, 0.316f, 0.409f, 0.400f, 0.314f,
    0.000f, 0.170f, 0.280f
};
__device__ __constant__ float SOIL_WLTSMC[17] = {
    0.137f, 0.033f, 0.055f, 0.095f, 0.143f, 0.143f, 0.137f,
    0.148f, 0.170f, 0.137f, 0.158f, 0.190f, 0.198f, 0.137f,
    0.000f, 0.060f, 0.100f
};
__device__ __constant__ float SOIL_DRYSMC[17] = {
    0.060f, 0.010f, 0.028f, 0.047f, 0.084f, 0.066f, 0.060f,
    0.080f, 0.090f, 0.103f, 0.100f, 0.120f, 0.138f, 0.060f,
    0.000f, 0.030f, 0.050f
};
__device__ __constant__ float SOIL_SATDK[17] = {
    3.38e-6f, 1.76e-4f, 1.56e-4f, 3.47e-5f, 7.20e-6f, 6.95e-6f, 3.38e-6f,
    5.23e-6f, 2.80e-6f, 2.45e-6f, 2.17e-6f, 1.03e-6f, 1.28e-6f, 3.38e-6f,
    1.00e-6f, 1.00e-7f, 1.00e-8f
};
__device__ __constant__ float SOIL_BB[17] = {
    5.39f, 4.05f, 4.38f, 4.90f, 5.30f, 5.39f, 5.39f,
    7.12f, 7.75f, 8.52f, 10.40f, 10.40f, 11.40f, 5.39f,
    4.00f, 4.00f, 4.00f
};
__device__ __constant__ float SOIL_QTZ[17] = {
    0.40f, 0.92f, 0.82f, 0.60f, 0.25f, 0.10f, 0.40f,
    0.60f, 0.10f, 0.35f, 0.52f, 0.10f, 0.25f, 0.05f,
    0.00f, 0.50f, 0.00f
};
__device__ __constant__ float SOIL_SATPSI[17] = {
    0.355f, 0.035f, 0.036f, 0.141f, 0.759f, 0.759f, 0.355f,
    0.135f, 0.610f, 0.610f, 0.263f, 0.610f, 0.468f, 0.355f,
    0.001f, 0.100f, 0.001f
};

// Koren et al. (1999) / Noah LSM exact unfrozen liquid water content & d(theta_liq)/dT
// Solves: (theta_l / theta_sat)^(-b) * (1 + 8 * (theta_tot - theta_l))^2 = 1 + (T0 - T) / psi_0
// Strictly monotonic in theta_l -> 4 safeguarded Newton-Raphson iterations converge to < 1e-6.
__device__ inline void calc_koren_unfrozen(
    float T, float theta_tot, float theta_sat, float psi_sat, float b_exp, float theta_wilt,
    float& sm_liq_out, float& sm_ice_out, float& dtheta_dT_out
) {
    if (T >= T_MELT_ICE || theta_tot <= 1.0e-5f) {
        sm_liq_out    = theta_tot;
        sm_ice_out    = 0.0f;
        dtheta_dT_out = 0.0f;
        return;
    }
    float dT    = T_MELT_ICE - T;
    float psi_0 = fmaxf((GRAV * psi_sat * T_MELT_ICE) / L_FUSION_ICE, 1.0e-4f);
    float rhs   = 1.0f + dT / psi_0;

    // Check freezing-point depression: if even fully liquid theta_tot has suction >= rhs, no ice forms yet
    float f_at_tot = powf(fmaxf(theta_tot / theta_sat, 1.0e-4f), -b_exp);
    if (f_at_tot >= rhs) {
        sm_liq_out    = theta_tot;
        sm_ice_out    = 0.0f;
        dtheta_dT_out = 0.0f;
        return;
    }

    float th_min = fminf(fmaxf(0.10f * theta_wilt, 0.005f), theta_tot);
    // Initial guess from power law without ice-impedance term
    float th = fminf(fmaxf(theta_sat * powf(rhs, -1.0f / b_exp), th_min), theta_tot);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        float th_ice = fmaxf(theta_tot - th, 0.0f);
        float c_imp  = 1.0f + 8.0f * th_ice;
        float p_term = powf(fmaxf(th / theta_sat, 1.0e-4f), -b_exp);
        float F_val  = p_term * (c_imp * c_imp) - rhs;
        float dF_dth = -p_term * (c_imp * c_imp) * (b_exp / fmaxf(th, 1.0e-4f) + 16.0f / c_imp);
        float step   = F_val / fminf(dF_dth, -1.0e-6f);
        th = fminf(fmaxf(th - step, th_min), theta_tot);
    }

    sm_liq_out = th;
    sm_ice_out = fmaxf(theta_tot - th, 0.0f);
    if (sm_ice_out > 1.0e-5f && th > th_min + 1.0e-5f) {
        float c_imp = 1.0f + 8.0f * sm_ice_out;
        // Exact implicit derivative d(theta_liq)/dT = (1 / psi_0) / (-dF/dth)
        dtheta_dT_out = (1.0f / psi_0) / (rhs * (b_exp / fmaxf(th, 1.0e-4f) + 16.0f / c_imp));
    } else {
        dtheta_dT_out = 0.0f;
    }
}

__device__ inline float calc_qsat_lsm(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

__device__ inline float calc_dqsat_dT_lsm(float T, float qsat) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    return qsat * (17.67f * 243.5f) / ((Tc + 243.5f) * (Tc + 243.5f));
}

__device__ inline float calc_qsat_ice_lsm(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -90.0f), 0.0f);
    float es = 611.2f * expf((21.875f * Tc) / (Tc + 265.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

__device__ inline float calc_dqsat_ice_dT_lsm(float T, float qsat) {
    float Tc = fminf(fmaxf(T - 273.15f, -90.0f), 0.0f);
    return qsat * (21.875f * 265.5f) / ((Tc + 265.5f) * (Tc + 265.5f));
}

__device__ inline float calc_t_deep(float phi_lat, float sin_lat, float cos_lat, float h_m, float mask, float day_of_year) {
    float t_ann = 250.0f + 48.0f * cos_lat - 0.0062f * h_m;
    float phase_nh = cosf((2.0f * PI / 365.25f) * (day_of_year - 225.0f));
    float t_deep = t_ann + 3.5f * sin_lat * phase_nh;
    if (mask > 1.5f) {
        t_deep = fminf(t_deep - 10.0f, 266.0f);
    }
    return t_deep;
}

// Lightweight 5x5 symmetric tridiagonal Thomas solver in registers for [T_skin, T_s0, T_s1, T_s2, T_s3]
__device__ inline void solve_tridiag5(
    const float sub[5], const float diag[5], const float sup[5], const float rhs[5],
    float sol[5]
) {
    float cp[5], dp[5];
    cp[0] = sup[0] / diag[0];
    dp[0] = rhs[0] / diag[0];
    #pragma unroll
    for (int k = 1; k < 5; ++k) {
        float m = diag[k] - sub[k] * cp[k - 1];
        cp[k] = (k < 4) ? (sup[k] / m) : 0.0f;
        dp[k] = (rhs[k] - sub[k] * dp[k - 1]) / m;
    }
    sol[4] = dp[4];
    #pragma unroll
    for (int k = 3; k >= 0; --k) {
        sol[k] = dp[k] - cp[k] * sol[k + 1];
    }
}

// -----------------------------------------------------------------------------
// Core Coupled Implicit Surface-LSM-Hydrology Step (called inside PBL Thomas solve
// OR standalone with b_th = b_q = 0 for legacy/unit compatibility)
// Returns exact H_out (W/m^2) and E_out (kg/(m^2 s)) for PBL back-substitution.
// -----------------------------------------------------------------------------
__device__ inline void solve_lsm_surface_coupled(
    int idx2,
    int idx_bot,
    float ps_val,
    float p_bot,
    float exn_bot,
    float exn_sfc,
    float rho_air,
    float T_air,
    float q_air,
    const SfcSimResult& sim,
    // Polcher-Best implicit PBL coupling coefficients:
    //   theta_bot^{n+1} = a_th + b_th * (H_out / (CP * exn_sfc))
    //   qv_bot^{n+1}    = a_q  + b_q  * E_out
    // (For uncoupled explicit mode, pass a_th = th_bot, b_th = 0, a_q = q_air, b_q = 0)
    float a_th,
    float b_th,
    float a_q,
    float b_q,
    // Static & forcing arrays
    const float* __restrict__ lat,
    const float* __restrict__ h_topo,
    const float* __restrict__ landmask,
    const int*   __restrict__ soil_type,
    float* __restrict__ albedo,
    const float* __restrict__ swdown,
    const float* __restrict__ lwdown,
    const float* __restrict__ precip_step,
    // Prognostic & diagnostic surface arrays
    float* __restrict__ tsurf,
    float* __restrict__ tsoil,
    float* __restrict__ smoist,
    float* __restrict__ snow_water,
    float* __restrict__ qsurf,
    float* __restrict__ hfx,
    float* __restrict__ qfx,
    float* __restrict__ ghfx,
    float* __restrict__ ice_fraction,
    float dt_lsm,
    float day_of_year,
    int enable_moisture,
    int couple_ocean,
    int enable_aerosol,
    const float* __restrict__ aero_dust,
    const float* __restrict__ aero_bc,
    const float* __restrict__ fveg,
    const float* __restrict__ lai,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ f_woody,
    const float* __restrict__ snow_step,
    float* __restrict__ snow_rho,
    float* __restrict__ snow_albedo,
    float* __restrict__ snow_t,
    float* __restrict__ snow_liq,
    float* __restrict__ w_can,         // Prognostic canopy interception bucket [mm = kg/m^2] (nullable)
    float* __restrict__ runoff_cum,    // Cumulative surface + subsurface runoff [mm = kg/m^2] (nullable)
    float* __restrict__ q_net_ice_out, // Exact sea-ice tile net downward surface flux [W/m^2] (nullable)
    float* __restrict__ evap_ocn_out,  // Exact open-water tile evaporation [kg/(m^2 s)] (nullable)
    float& H_out,
    float& E_out,
    // Optional spatial MODIS surface climatologies (nullable -> analytical fallback)
    const float* __restrict__ alb_bare_in = nullptr,
    const float* __restrict__ snoalb_in   = nullptr,
    const float* __restrict__ t_deep_in   = nullptr
) {
    // Convert extensive bottom-layer AOD (tau_bot = beta_ext * dz_bot) to intensive surface extinction
    // normalized to reference surface layer thickness dz_ref_sfc = 50 m (eliminates vertical-grid artifact).
    float dz_bot_lsm   = fmaxf(2.0f * (ps_val - p_bot) / (rho_air * GRAV), 15.0f);
    float sfc_dz_scale = 50.0f / dz_bot_lsm;
    float sfc_dust = (enable_aerosol != 0 && aero_dust != nullptr) ? (fmaxf(aero_dust[idx_bot], 0.0f) * sfc_dz_scale) : 0.0f;
    float sfc_bc   = (enable_aerosol != 0 && aero_bc   != nullptr) ? (fmaxf(aero_bc[idx_bot],   0.0f) * sfc_dz_scale) : 0.0f;

    float mask    = landmask[idx2];
    float phi_lat = lat[idx2];
    float h_m     = h_topo[idx2];
    float sin_lat = sinf(phi_lat);
    float cos_lat = cosf(phi_lat);

    int st = (soil_type != nullptr) ? soil_type[idx2] : 6;
    if (st < 1 || st > 16) st = 6;
    float theta_sat  = SOIL_MAXSMC[st];
    float theta_fc   = SOIL_REFSMC[st];
    float theta_wilt = SOIL_WLTSMC[st];
    float theta_dry  = SOIL_DRYSMC[st];
    float k_sat      = SOIL_SATDK[st];
    float b_exp      = SOIL_BB[st];
    float qtz        = SOIL_QTZ[st];
    float psi_sat    = SOIL_SATPSI[st];

    // Unified aerodynamic transfer conductance G_a = rho * Ch * wspd1 [kg/(m^2 s)]
    float C_h   = sim.Ch;
    float wspd  = sim.wspd1;
    float G_a   = rho_air * C_h * wspd;
    float T_eq  = a_th * exn_sfc;
    float G_H   = (CP * G_a) / (1.0f + G_a * b_th);
    float G_E1  = G_a / (1.0f + G_a * b_q); // Effective moisture conductance at beta = 1

    // Lower bound on E_out so qv_bot^{n+1} = a_q + b_q * E_out >= 0 strictly (exact water conservation)
    float E_min_atm = (b_q > 1.0e-12f) ? (-a_q / b_q) : -1.0e3f;

    float sw_in = swdown[idx2];
    float lw_in = lwdown[idx2];
    float t_sfc = tsurf[idx2];

    // =========================================================================
    // CASE A: OCEAN & SEA ICE (mask < 0.5)
    // =========================================================================
    if (mask < 0.5f) {
        float alb_open_ocn = 0.055f + 0.075f * sin_lat * sin_lat;
        bool is_ocn_3d = (couple_ocean != 0) && (ocean_mask == nullptr || ocean_mask[idx2] > 0.5f);
        if (is_ocn_3d) {
            // MODE A1: EXACT 2-TILE MOSAIC 2-WAY COUPLED 3D OCEAN & SEA ICE (Phase 2B)
            // Evaluates open-water (1 - A) and sea-ice (A) tiles separately with their own
            // skin temperatures (T_w, T_i), albedos (alb_w, alb_i), transfer coefficients
            // (Ch_ocn, Ch_ice), and latent heats (L_v, L_s), solving the coupled Polcher-Best
            // atmospheric boundary condition simultaneously so (1 - A)*F_w + A*F_i == F_atm
            // to machine precision with ZERO Jensen's inequality error!
            float f_ice = (ice_fraction != nullptr) ? fminf(fmaxf(ice_fraction[idx2], 0.0f), 1.0f) : 0.0f;
            float t_ocn_rad = tsurf[idx2];

            // Retrieve tile temperatures stored in tsoil[3] (open-water SST) & tsoil[0] (sea-ice skin)
            float T_w = (tsoil != nullptr) ? tsoil[3 * TOTAL_2D + idx2] : t_ocn_rad;
            if (T_w < 268.0f || T_w > 315.0f) T_w = fmaxf(t_ocn_rad, T_FREEZE_SEA);
            float T_i = (tsoil != nullptr) ? tsoil[0 * TOTAL_2D + idx2] : fminf(t_ocn_rad, T_MELT_ICE);
            if (T_i < 185.0f || T_i > 276.0f) T_i = fminf(t_ocn_rad, T_MELT_ICE);

            // Tile albedos: open-water & sea-ice (tsoil[2] carries live snow-aware alb_ice)
            float alb_w = alb_open_ocn;
            float alb_i = (tsoil != nullptr) ? tsoil[2 * TOTAL_2D + idx2] : 0.75f;
            if (alb_i < 0.30f || alb_i > 0.94f) {
                float mf_fb = fminf(fmaxf((T_i - 268.15f) / 5.0f, 0.0f), 1.0f);
                alb_i = 0.78f - 0.14f * mf_fb;
            }
            if (f_ice <= 0.005f) {
                alb_w = albedo[idx2];
                T_w   = t_ocn_rad;
            } else if (f_ice >= 0.995f) {
                alb_i = albedo[idx2];
                T_i   = t_ocn_rad;
            }

            float Ga_w = rho_air * sim.Ch_ocn * wspd;
            float Ga_i = rho_air * sim.Ch_ice * wspd;
            float Ga_bar = (1.0f - f_ice) * Ga_w + f_ice * Ga_i;
            float GT_bar = (1.0f - f_ice) * Ga_w * T_w + f_ice * Ga_i * T_i;

            // Exact coupled implicit bottom-layer air temperature T_bot^{n+1}
            float T_bot_new = (T_eq + b_th * GT_bar) / (1.0f + b_th * Ga_bar);
            float H_w   = CP * Ga_w * (T_w - T_bot_new);
            float H_i   = CP * Ga_i * (T_i - T_bot_new);
            float H_tot = (1.0f - f_ice) * H_w + f_ice * H_i;

            // Exact coupled implicit moisture balance (Raoult 0.98 seawater vs ice saturation)
            float q_w = 0.98f * calc_qsat_lsm(T_w, ps_val);
            float q_i = (T_i < 273.15f) ? calc_qsat_ice_lsm(T_i, ps_val) : calc_qsat_lsm(T_i, ps_val);
            float qsat_eff = (1.0f - f_ice) * q_w + f_ice * q_i;

            float E_w = 0.0f, E_i = 0.0f, E_tot = 0.0f;
            if (enable_moisture != 0) {
                float Gq_bar = (1.0f - f_ice) * Ga_w * q_w + f_ice * Ga_i * q_i;
                float q_bot_new = (a_q + b_q * Gq_bar) / (1.0f + b_q * Ga_bar);
                if (q_bot_new < 0.0f) {
                    q_bot_new = 0.0f;
                    E_w   = Ga_w * (q_w - q_bot_new);
                    E_i   = Ga_i * (q_i - q_bot_new);
                    E_tot = (1.0f - f_ice) * E_w + f_ice * E_i;
                    if (E_tot < E_min_atm && fabsf(E_tot) > 1.0e-15f) {
                        float sc_e = E_min_atm / E_tot;
                        E_w *= sc_e;
                        E_i *= sc_e;
                        E_tot = E_min_atm;
                    }
                } else {
                    E_w   = Ga_w * (q_w - q_bot_new);
                    E_i   = Ga_i * (q_i - q_bot_new);
                    E_tot = (1.0f - f_ice) * E_w + f_ice * E_i;
                }
            }

            float lw_in_eff = EMISSIVITY_SFC * lw_in;
            float lw_up_w   = EMISSIVITY_SFC * LSM_SIGMA_SB * (T_w * T_w) * (T_w * T_w);
            float lw_up_i   = EMISSIVITY_SFC * LSM_SIGMA_SB * (T_i * T_i) * (T_i * T_i);

            // Separate tile budgets: open-water non-SW -> ocean; full ice net flux -> sea ice
            float Q_nonsw_w = lw_in_eff - lw_up_w - H_w - LV * E_w;
            float Q_sw_i    = fmaxf((1.0f - alb_i) * sw_in, 0.0f);
            float Q_net_i   = Q_sw_i + lw_in_eff - lw_up_i - H_i - L_SUBLIM_ICE * E_i;

            hfx[idx2]   = H_tot;
            qfx[idx2]   = E_tot;
            ghfx[idx2]  = Q_nonsw_w;
            qsurf[idx2] = qsat_eff;
            if (q_net_ice_out != nullptr) q_net_ice_out[idx2] = Q_net_i;
            if (evap_ocn_out  != nullptr) evap_ocn_out[idx2]  = E_w;
            if (snow_water != nullptr) snow_water[idx2] = 0.0f;
            if (w_can != nullptr)      w_can[idx2]      = 0.0f;
            H_out = H_tot;
            E_out = E_tot;
            return;
        }

        // MODE A2: FALLBACK 50m SLAB OCEAN OR FRESHWATER INLAND LAKE (Great Lakes, Baikal, Victoria, etc.)
        // When couple_ocean != 0 and ocean_mask == 0, this water cell is an inland freshwater lake:
        // uses freshwater freezing point 0 C (273.15 K), no salt Raoult depression, and 15 m lake mixed layer.
        bool is_fresh_lake = (couple_ocean != 0) && (ocean_mask != nullptr) && (ocean_mask[idx2] <= 0.5f);
        float T_freeze_loc = is_fresh_lake ? T_MELT_ICE : T_FREEZE_SEA;
        float C_mld_loc    = is_fresh_lake ? (0.30f * C_OCEAN_MLD) : C_OCEAN_MLD;
        float raoult_loc   = is_fresh_lake ? 1.00f : 0.98f;

        float T_ocean = tsoil[3 * TOTAL_2D + idx2];
        if (T_ocean < 265.0f || T_ocean > 315.0f) T_ocean = fmaxf(t_sfc, T_freeze_loc);
        float T_sst_obs = tsoil[2 * TOTAL_2D + idx2];
        if (T_sst_obs < 265.0f || T_sst_obs > 315.0f) T_sst_obs = T_ocean;
        float T_ice_skin = tsoil[0 * TOTAL_2D + idx2];
        if (T_ice_skin < 180.0f || T_ice_skin > 315.0f) T_ice_skin = fminf(t_sfc, T_MELT_ICE);

        float sst_clim = fmaxf(T_sst_obs, T_freeze_loc);
        float f_ice = (ice_fraction != nullptr) ? fminf(fmaxf(ice_fraction[idx2], 0.0f), 1.0f) : 0.0f;
        if (f_ice > 0.15f) sst_clim = T_freeze_loc;

        if (T_ocean <= T_freeze_loc) {
            float supercool = T_freeze_loc - T_ocean;
            f_ice = fminf(f_ice + (supercool / 0.5f) * (dt_lsm / 86400.0f), 1.0f);
            T_ocean = T_freeze_loc;
        } else if (T_ocean > T_freeze_loc && f_ice > 0.0f) {
            f_ice = fmaxf(f_ice - (T_ocean - T_freeze_loc) * (dt_lsm / (20.0f * 86400.0f)), 0.0f);
        }
        if (ice_fraction != nullptr) ice_fraction[idx2] = f_ice;

        float alb_eff, t_sfc_new, q_sfc_eff, hfx_eff, qfx_eff, ghfx_eff;
        float lw_in_eff = EMISSIVITY_SFC * lw_in;

        if (f_ice > 0.005f) {
            float h_ice = 1.0f + 1.2f * f_ice;
            constexpr float k_ice = 2.03f;
            float K_cond = k_ice / h_ice;

            float alb_ice = 0.80f;
            if (T_ice_skin > 268.15f) {
                alb_ice = 0.80f - 0.10f * fminf((T_ice_skin - 268.15f) / 5.0f, 1.0f);
            }
            if (enable_aerosol != 0) {
                alb_ice = fmaxf(alb_ice - fminf(2.0f * sfc_bc + 0.12f * sfc_dust, 0.06f), 0.55f);
            }

            float F_cond     = K_cond * (T_freeze_loc - T_ice_skin);
            float sw_net_ice = (1.0f - alb_ice) * sw_in;
            float lw_out_ice = EMISSIVITY_SFC * LSM_SIGMA_SB * (T_ice_skin * T_ice_skin) * (T_ice_skin * T_ice_skin);
            float dlw_dT_ice = 4.0f * EMISSIVITY_SFC * LSM_SIGMA_SB * (T_ice_skin * T_ice_skin * T_ice_skin);
            float H_ice_0    = G_H * (T_ice_skin - T_eq);

            float qsat_ice, dqsat_ice;
            if (T_ice_skin < 273.15f) {
                qsat_ice  = calc_qsat_ice_lsm(T_ice_skin, ps_val);
                dqsat_ice = calc_dqsat_ice_dT_lsm(T_ice_skin, qsat_ice);
            } else {
                qsat_ice  = calc_qsat_lsm(T_ice_skin, ps_val);
                dqsat_ice = calc_dqsat_dT_lsm(T_ice_skin, qsat_ice);
            }
            float evap_ice_0 = (enable_moisture != 0) ? G_E1 * (qsat_ice - a_q) : 0.0f;
            float dLE_dT_ice = (enable_moisture != 0) ? (L_SUBLIM_ICE * G_E1 * dqsat_ice) : 0.0f;

            float F_net_ice = sw_net_ice + lw_in_eff - lw_out_ice - H_ice_0 - L_SUBLIM_ICE * evap_ice_0 + F_cond;
            float denom_ice = (C_SKIN_LAND / dt_lsm) + dlw_dT_ice + G_H + dLE_dT_ice + K_cond;
            float T_ice_old = T_ice_skin;
            T_ice_skin = fminf(fmaxf(T_ice_old + F_net_ice / denom_ice, 200.0f), T_MELT_ICE);

            // Consistent post-update ice fluxes
            float H_ice    = G_H * (T_ice_skin - T_eq);
            float evap_ice = (enable_moisture != 0)
                           ? fmaxf(G_E1 * ((qsat_ice - a_q) + dqsat_ice * (T_ice_skin - T_ice_old)), E_min_atm)
                           : 0.0f;
            float F_cond_new = K_cond * (T_freeze_loc - T_ice_skin);

            // Open Water Tile (50m ocean or 15m freshwater lake)
            float sw_net_ocn = (1.0f - alb_open_ocn) * sw_in;
            float lw_out_ocn = EMISSIVITY_SFC * LSM_SIGMA_SB * (T_ocean * T_ocean) * (T_ocean * T_ocean);
            float H_ocn      = G_H * (T_ocean - T_eq);
            float qsat_ocn   = raoult_loc * calc_qsat_lsm(T_ocean, ps_val);
            float evap_ocn   = (enable_moisture != 0) ? fmaxf(G_E1 * (qsat_ocn - a_q), E_min_atm) : 0.0f;
            float R_net_ocn  = sw_net_ocn + lw_in_eff - lw_out_ocn - H_ocn - LV * evap_ocn;
            float q_relax    = is_fresh_lake ? 0.0f : ((C_mld_loc / TAU_SST_RELAX) * (sst_clim - T_ocean));
            T_ocean += (dt_lsm / C_mld_loc) * (R_net_ocn + q_relax);
            if (T_ocean < T_freeze_loc) {
                f_ice = fminf(f_ice + ((T_freeze_loc - T_ocean) / 0.5f) * (dt_lsm / 86400.0f), 1.0f);
                if (ice_fraction != nullptr) ice_fraction[idx2] = f_ice;
            }
            T_ocean = fminf(fmaxf(T_ocean, T_freeze_loc), 308.0f);

            alb_eff   = (1.0f - f_ice) * alb_open_ocn + f_ice * alb_ice;
            t_sfc_new = (1.0f - f_ice) * T_ocean + f_ice * T_ice_skin;
            q_sfc_eff = (1.0f - f_ice) * qsat_ocn + f_ice * (qsat_ice + dqsat_ice * (T_ice_skin - T_ice_old));
            hfx_eff   = (1.0f - f_ice) * H_ocn + f_ice * H_ice;
            qfx_eff   = fmaxf((1.0f - f_ice) * evap_ocn + f_ice * evap_ice, E_min_atm);
            ghfx_eff  = (1.0f - f_ice) * R_net_ocn + f_ice * F_cond_new;
        } else {
            alb_eff = alb_open_ocn;
            float sw_net_ocn = (1.0f - alb_eff) * sw_in;
            float lw_out_ocn = EMISSIVITY_SFC * LSM_SIGMA_SB * (T_ocean * T_ocean) * (T_ocean * T_ocean);
            float H_ocn      = G_H * (T_ocean - T_eq);
            float qsat_ocn   = raoult_loc * calc_qsat_lsm(T_ocean, ps_val);
            float evap_ocn   = (enable_moisture != 0) ? fmaxf(G_E1 * (qsat_ocn - a_q), E_min_atm) : 0.0f;
            float R_net_ocn  = sw_net_ocn + lw_in_eff - lw_out_ocn - H_ocn - LV * evap_ocn;
            float q_relax    = is_fresh_lake ? 0.0f : ((C_mld_loc / TAU_SST_RELAX) * (sst_clim - T_ocean));
            T_ocean += (dt_lsm / C_mld_loc) * (R_net_ocn + q_relax);
            if (T_ocean < T_freeze_loc) {
                f_ice = fminf(f_ice + ((T_freeze_loc - T_ocean) / 0.5f) * (dt_lsm / 86400.0f), 1.0f);
                if (ice_fraction != nullptr) ice_fraction[idx2] = f_ice;
            }
            T_ocean = fminf(fmaxf(T_ocean, T_freeze_loc), 308.0f);

            T_ice_skin = T_ocean;
            t_sfc_new  = T_ocean;
            q_sfc_eff  = qsat_ocn;
            hfx_eff    = H_ocn;
            qfx_eff    = evap_ocn;
            ghfx_eff   = R_net_ocn;
        }

        albedo[idx2] = alb_eff;
        tsurf[idx2]  = t_sfc_new;
        tsoil[0 * TOTAL_2D + idx2] = T_ice_skin;
        tsoil[1 * TOTAL_2D + idx2] = T_ocean;
        tsoil[3 * TOTAL_2D + idx2] = T_ocean;

        if (snow_water  != nullptr) snow_water[idx2]  = 0.0f;
        if (snow_rho    != nullptr) snow_rho[idx2]    = 100.0f;
        if (snow_albedo != nullptr) snow_albedo[idx2] = 0.84f;
        if (snow_t      != nullptr) snow_t[idx2]      = fminf(t_sfc_new, T_MELT_ICE);
        if (snow_liq    != nullptr) snow_liq[idx2]    = 0.0f;
        if (w_can       != nullptr) w_can[idx2]       = 0.0f;
        if (smoist != nullptr) {
            for (int k = 0; k < 4; ++k) smoist[k * TOTAL_2D + idx2] = 0.45f;
        }

        hfx[idx2]   = hfx_eff;
        qfx[idx2]   = qfx_eff;
        ghfx[idx2]  = ghfx_eff;
        qsurf[idx2] = q_sfc_eff;
        H_out = hfx_eff;
        E_out = qfx_eff;
        return;
    }

    // =========================================================================
    // CASE B: LAND, SNOW & GLACIERS / ICE SHEETS (mask >= 0.5)
    // =========================================================================
    bool is_land_ice = sim.is_land_ice;
    if (ice_fraction) ice_fraction[idx2] = 0.0f;

    float p_step = (precip_step != nullptr) ? fmaxf(precip_step[idx2], 0.0f) : 0.0f;
    float p_rain = (T_air > 273.15f) ? p_step : 0.0f;

    // 1. Multi-layer Soil States + Koren (1999) Ice-Impedance Unfrozen Water
    float T_soil[4] = {
        tsoil[0 * TOTAL_2D + idx2],
        tsoil[1 * TOTAL_2D + idx2],
        tsoil[2 * TOTAL_2D + idx2],
        tsoil[3 * TOTAL_2D + idx2]
    };
    const float dz[4] = { 0.10f, 0.30f, 0.60f, 1.00f };
    float sm[4], sm_liq[4], sm_ice[4], f_frz[4], dth_dT[4];
    for (int k = 0; k < 4; ++k) {
        sm[k] = (smoist != nullptr) ? smoist[k * TOTAL_2D + idx2] : 0.25f;
        sm[k] = is_land_ice ? 0.0f : fminf(fmaxf(sm[k], 0.01f), theta_sat);
        calc_koren_unfrozen(T_soil[k], sm[k], theta_sat, psi_sat, b_exp, theta_wilt,
                            sm_liq[k], sm_ice[k], dth_dT[k]);
        f_frz[k] = expf(-8.0f * (sm_ice[k] / fmaxf(theta_sat, 0.05f)));
    }

    // 2. Phenology & Vegetation Parameters
    float F_veg, LAI, r_smin;
    if (is_land_ice) {
        F_veg  = 0.0f;
        LAI    = 0.0f;
        r_smin = 200.0f;
    } else if (fveg != nullptr && lai != nullptr) {
        F_veg  = fminf(fmaxf(fveg[idx2], 0.005f), 0.98f);
        LAI    = fminf(fmaxf(lai[idx2],  0.01f),  7.5f);
        r_smin = 100.0f + 80.0f / (1.0f + 0.8f * LAI);
    } else {
        float phi_deg = fabsf(phi_lat * (180.0f / PI));
        float f_trop = expf(-0.5f * (phi_deg / 11.0f) * (phi_deg / 11.0f));
        float f_temp = expf(-0.5f * ((phi_deg - 48.0f) / 12.0f) * ((phi_deg - 48.0f) / 12.0f));
        float f_arid = expf(-0.5f * ((phi_deg - 25.0f) / 8.0f) * ((phi_deg - 25.0f) / 8.0f));
        float sm_prelim = 0.25f * sm_liq[0] + 0.45f * sm_liq[1] + 0.30f * sm_liq[2];
        float veg_pot = (theta_fc > theta_wilt)
                      ? fminf(fmaxf((sm_prelim - theta_wilt) / (theta_fc - theta_wilt), 0.05f), 1.0f)
                      : 1.0f;
        F_veg  = fminf(fmaxf((0.92f * f_trop + 0.80f * f_temp + 0.50f * (1.0f - f_arid)) * veg_pot, 0.02f), 0.95f);
        LAI    = fminf(fmaxf((5.5f * f_trop + 3.8f * f_temp + 2.0f * (1.0f - f_arid)) * veg_pot, 0.1f), 6.5f);
        r_smin = (f_trop > 0.5f) ? 110.0f : 150.0f;
    }

    float f_root_deep = fminf(fmaxf((LAI - 1.0f) / 2.0f, 0.0f), 1.0f);
    float rw[4];
    rw[0] = (1.0f - f_root_deep) * 0.25f + f_root_deep * 0.10f;
    rw[1] = (1.0f - f_root_deep) * 0.45f + f_root_deep * 0.35f;
    rw[3] = f_root_deep * 0.20f;
    rw[2] = 1.0f - rw[0] - rw[1] - rw[3];

    float sm_root_liq = rw[0] * sm_liq[0] + rw[1] * sm_liq[1] + rw[2] * sm_liq[2] + rw[3] * sm_liq[3];
    float beta_trans = (theta_fc > theta_wilt)
                     ? fminf(fmaxf((sm_root_liq - theta_wilt) / (0.55f * (theta_fc - theta_wilt)), 0.0f), 1.0f)
                     : 1.0f;
    float beta_bare_lin = (theta_fc > theta_dry)
                        ? fminf(fmaxf((sm_liq[0] - theta_dry) / (theta_fc - theta_dry), 0.0f), 1.0f)
                        : 1.0f;
    float beta_bare = beta_bare_lin * beta_bare_lin;

    // 3. Dynamic Snow Pack State
    float fw = (f_woody != nullptr && !is_land_ice) ? fminf(fmaxf(f_woody[idx2], 0.0f), 1.0f) : 0.0f;
    float f_can_max = fmaxf(F_veg, fw);

    float W_snow = (snow_water != nullptr) ? fmaxf(snow_water[idx2], 0.0f) : 0.0f;
    float dswe_nc = (snow_step != nullptr) ? fminf(fmaxf(snow_step[idx2], 0.0f), W_snow) : 0.0f;
    float W_snow_old = W_snow - dswe_nc;
    float dswe_conv = 0.0f;
    if (T_air <= 273.15f && p_step > 0.0f) {
        dswe_conv = p_step;
        W_snow += dswe_conv;
    }
    float dswe_fall = dswe_nc + dswe_conv;

    bool has_snow_state = (snow_t != nullptr && snow_liq != nullptr);
    float T_sn = has_snow_state ? fminf(fmaxf(snow_t[idx2], 180.0f), T_MELT_ICE) : fminf(t_sfc, T_MELT_ICE);
    float W_sn_liq = has_snow_state ? fmaxf(snow_liq[idx2], 0.0f) : 0.0f;

    float rho_snow_diag = is_land_ice ? 450.0f
        : fminf(fmaxf(110.0f + 190.0f * tanhf(W_snow / 150.0f) + 80.0f * fmaxf(0.0f, (t_sfc - 263.15f) / 10.0f), 85.0f), 420.0f);
    float rho_snow = (snow_rho != nullptr) ? fminf(fmaxf(snow_rho[idx2], 70.0f), 450.0f) : rho_snow_diag;
    if (is_land_ice) rho_snow = 450.0f;

    float snoalb_loc = is_land_ice ? 0.85f
                     : ((snoalb_in != nullptr) ? fminf(fmaxf(snoalb_in[idx2], 0.25f), 0.85f) : 0.84f);
    float alb_snow_lo = is_land_ice ? 0.70f : fminf(0.55f, snoalb_loc * 0.80f);
    float alb_snow_base;
    if (snow_albedo != nullptr) {
        alb_snow_base = is_land_ice ? 0.85f : fminf(fmaxf(snow_albedo[idx2], alb_snow_lo), snoalb_loc);
    } else {
        float alb_snow_cold = is_land_ice ? 0.85f : fminf(0.82f, snoalb_loc);
        alb_snow_base = alb_snow_cold;
        if (t_sfc > 268.15f) {
            alb_snow_base = fmaxf(alb_snow_cold - 0.17f * fminf((t_sfc - 268.15f) / 5.0f, 1.0f), alb_snow_lo);
        }
    }

    if (dswe_fall > 1.0e-7f) {
        if (!is_land_ice) {
            float rho_fresh = fminf(fmaxf(67.9f + 51.3f * expf(fminf(t_sfc - 273.15f, 0.0f) / 2.6f), 70.0f), 150.0f);
            if (snow_rho != nullptr) {
                float vol_tot = (W_snow_old / fmaxf(rho_snow, 70.0f)) + (dswe_fall / rho_fresh);
                rho_snow = fminf(fmaxf(W_snow / fmaxf(vol_tot, 1.0e-7f), 70.0f), 450.0f);
            }
            if (snow_albedo != nullptr) {
                float refresh_w = fminf(dswe_fall / fmaxf(W_snow, 0.25f), 1.0f);
                alb_snow_base = (1.0f - refresh_w) * alb_snow_base + refresh_w * snoalb_loc;
            }
        }
        if (has_snow_state && W_snow > 1.0e-7f) {
            float T_fall = fminf(fmaxf(T_air, 180.0f), T_MELT_ICE);
            T_sn = (W_snow_old * T_sn + dswe_fall * T_fall) / W_snow;
        }
    }

    float h_snow = W_snow / rho_snow;
    // Physical subgrid canopy & complex-terrain snow-cover fraction (matches Regional lsm_surface.cu):
    // Flat bare plains: h_crit = 10 cm (HTESSEL), f_snow_max = 1.00.
    // Forested & Alpine terrain (f_woody + MODIS SNOALB): protruding canopies & slopes remain unclamped.
    float terrain_mask = (!is_land_ice && snoalb_in != nullptr)
                       ? fminf(fmaxf((0.80f - snoalb_loc) / 0.55f, 0.0f), 1.0f)
                       : 0.0f;
    float canopy_mask  = is_land_ice ? 0.0f : fmaxf(fw, 0.75f * terrain_mask);
    float h_crit_sn    = 0.10f * (1.0f + 2.5f * canopy_mask);
    float f_snow_max   = is_land_ice ? 1.0f : fminf(fmaxf(1.0f - 0.62f * canopy_mask, 0.20f), 1.0f);
    float f_snow       = is_land_ice ? 1.0f : fminf(fmaxf(tanhf(h_snow / h_crit_sn), 0.0f), f_snow_max);
    float k_snow = fminf(fmaxf(2.22362f * powf(rho_snow / 1000.0f, 1.885f), 0.06f), 0.45f);

    // 4. Albedo (MODIS 12-mo snow-free climatology + soil moisture anomaly + SNOALB-consistent snow + SDE)
    float s_wet    = fminf(fmaxf((sm_liq[0] - theta_dry) / fmaxf(theta_sat - theta_dry, 0.01f), 0.0f), 1.0f);
    float alb_bare;
    if (is_land_ice) {
        alb_bare = 0.82f;
    } else if (alb_bare_in != nullptr) {
        float alb_modis = fminf(fmaxf(alb_bare_in[idx2], 0.06f), 0.55f);
        float sm_anom   = (s_wet - 0.45f) * (1.0f - F_veg);
        alb_bare = fminf(fmaxf(alb_modis - 0.04f * sm_anom, 0.06f), 0.55f);
    } else {
        float alb_dry  = (st <= 3) ? 0.30f : 0.20f;
        float alb_wet  = (st <= 3) ? 0.18f : 0.13f;
        float alb_soil = alb_dry - (alb_dry - alb_wet) * s_wet;
        alb_bare = (1.0f - F_veg) * alb_soil + F_veg * 0.14f;
    }

    float alb_snow_tile_cap = is_land_ice
                            ? 0.85f
                            : fminf(fmaxf((snoalb_loc - (1.0f - f_snow_max) * alb_bare) / fmaxf(f_snow_max, 0.20f), 0.45f), 0.85f);
    float alb_snow = fminf(alb_snow_base, alb_snow_tile_cap);
    if (enable_aerosol != 0) {
        alb_snow = fmaxf(alb_snow - fminf(3.5f * sfc_bc + 0.20f * sfc_dust, 0.08f), fminf(0.55f, alb_snow_lo));
    }
    float alb_snow_eff = alb_snow;
    float alb_eff = (1.0f - f_snow) * alb_bare + f_snow * alb_snow_eff;
    albedo[idx2] = alb_eff;

    // 5. Prognostic Canopy Interception Bucket W_can [mm = kg/m^2] (Noah-MP / HTESSEL)
    float W_can_max = (is_land_ice || F_veg <= 0.005f) ? 0.0f : fmaxf(0.20f * LAI, 0.05f);
    float W_can_val = (w_can != nullptr && !is_land_ice) ? fminf(fmaxf(w_can[idx2], 0.0f), W_can_max) : 0.0f;
    float P_int_pot = F_veg * (1.0f - f_snow) * p_rain;
    float P_int     = fminf(P_int_pot, fmaxf(W_can_max - W_can_val, 0.0f));
    W_can_val      += P_int;
    float P_throughfall = p_rain - P_int;
    float f_wet = (W_can_max > 1.0e-5f && W_can_val > 1.0e-7f)
                ? fminf(powf(W_can_val / W_can_max, 0.6666667f), 1.0f)
                : 0.0f;

    // 6. Jarvis Stomatal & Bare-Soil Crust Conductances -> Exact Conductance-Weighted ET Tiles
    float esat_air = calc_qsat_lsm(T_air, ps_val);
    float vpd_pa   = fmaxf(0.0f, (esat_air - q_air) * ps_val / 0.622f);
    float F_rad    = (0.05f + sw_in / 200.0f) / (1.0f + sw_in / 200.0f);
    float F_vpd    = expf(-0.00035f * fminf(vpd_pa, 4000.0f));
    float F_temp   = fmaxf(0.05f, 1.0f - 0.0016f * (298.15f - T_air) * (298.15f - T_air));
    float g_can    = (LAI / r_smin) * F_rad * F_vpd * F_temp * beta_trans;
    float r_s      = 1.0f / fmaxf(g_can, 1.0e-5f);
    float r_a      = 1.0f / fmaxf(C_h * wspd, 1.0e-4f);

    float sm0_fc_rel   = fminf(fmaxf(sm_liq[0] / fmaxf(theta_fc, 0.10f), 0.0f), 1.0f);
    float r_soil_crust = 35.0f * expf(5.2f * (1.0f - sm0_fc_rel));
    float beta_bare_eff = beta_bare * (r_a / (r_a + r_soil_crust));

    float c_snow  = (is_land_ice || W_snow > 1.0e-6f) ? f_snow : 0.0f;
    float c_can   = (!is_land_ice && W_can_val > 1.0e-7f) ? ((1.0f - f_snow) * F_veg * f_wet) : 0.0f;
    float c_trans = (!is_land_ice) ? ((1.0f - f_snow) * F_veg * (1.0f - f_wet) * (r_a / (r_a + r_s))) : 0.0f;
    float c_bare  = (!is_land_ice) ? ((1.0f - f_snow) * (1.0f - F_veg) * beta_bare_eff) : 0.0f;
    float beta_wet = fminf(c_snow + c_can + c_trans + c_bare, 1.0f);

    float w_snow_ev  = (beta_wet > 1.0e-7f) ? (c_snow  / beta_wet) : 0.0f;
    float w_can_ev   = (beta_wet > 1.0e-7f) ? (c_can   / beta_wet) : 0.0f;
    float w_trans_ev = (beta_wet > 1.0e-7f) ? (c_trans / beta_wet) : 0.0f;
    float w_bare_ev  = (beta_wet > 1.0e-7f) ? (c_bare  / beta_wet) : 0.0f;
    float L_eff      = w_snow_ev * L_SUBLIM_ICE + (1.0f - w_snow_ev) * LV;

    // 7. Soil Thermal Properties with Exact Koren Apparent Heat Capacity
    float C_soil[4], lam_soil[4];
    for (int k = 0; k < 4; ++k) {
        if (is_land_ice) {
            C_soil[k]   = 1.9e6f * dz[k];
            lam_soil[k] = 2.2f;
        } else {
            float C_vol_k  = (1.0f - theta_sat) * 2.0e6f + sm_liq[k] * 4.18e6f + sm_ice[k] * 2.09e6f;
            float C_latent = 0.0f;
            if (T_soil[k] < T_MELT_ICE && sm_ice[k] > 1.0e-5f && T_soil[k] > 245.0f && dth_dT[k] > 0.0f) {
                C_latent = fminf(L_FUSION_ICE * 1000.0f * dth_dT[k], 4.0e7f);
            }
            C_soil[k] = (C_vol_k + C_latent) * dz[k];

            float lam_solid = powf(7.7f, qtz) * powf(2.0f, 1.0f - qtz);
            float lam_dry   = fminf(fmaxf(0.039f * powf(theta_sat, -2.2f), 0.14f), 0.30f);
            float f_i       = (sm[k] > 1.0e-6f) ? fminf(fmaxf(sm_ice[k] / sm[k], 0.0f), 1.0f) : 0.0f;
            float lam_sat   = powf(lam_solid, 1.0f - theta_sat)
                            * powf(0.57f, theta_sat * (1.0f - f_i))
                            * powf(2.22f, theta_sat * f_i);
            float Sr = fminf(fmaxf(sm[k] / theta_sat, 0.01f), 1.0f);
            float Ke = fminf(fmaxf(((qtz > 0.5f) ? 0.7f : 1.0f) * log10f(Sr) + 1.0f, 0.0f), 1.0f);
            lam_soil[k] = fminf(fmaxf(lam_dry + Ke * (lam_sat - lam_dry), 0.15f), 3.0f);
        }
    }

    // 8. Coupled Skin + Snow + 4-Layer Soil Conductances (Exact Schur Elimination of T_sn)
    float R_soil = 0.05f / lam_soil[0];
    float R_snow = fminf(h_snow, 0.60f) / k_snow;
    float K12    = 0.5f * (lam_soil[0] + lam_soil[1]) / 0.20f;
    float K23    = 0.5f * (lam_soil[1] + lam_soil[2]) / 0.45f;
    float K34    = 0.5f * (lam_soil[2] + lam_soil[3]) / 0.80f;
    float Kbot   = lam_soil[3] / 1.50f;
    float t_deep;
    if (t_deep_in != nullptr) {
        float phase_nh = cosf((2.0f * PI / 365.25f) * (day_of_year - 225.0f));
        float t_ann    = fminf(fmaxf(t_deep_in[idx2], 210.0f), 315.0f);
        t_deep = t_ann + 3.0f * sin_lat * phase_nh;
        if (mask > 1.5f) t_deep = fminf(t_deep, 266.0f);
    } else {
        t_deep = calc_t_deep(phi_lat, sin_lat, cos_lat, h_m, mask, day_of_year);
    }

    bool active_snow_node = has_snow_state && (W_snow > 0.1f);
    float K_ss, K_s0, K_00, sn_rhs_s, sn_rhs_0;
    float alpha_s = 0.0f, alpha_0 = 0.0f, alpha_n = 0.0f, C_sn_cap = 0.0f;
    if (active_snow_node) {
        C_sn_cap = fminf(W_snow, 300.0f) * 2090.0f;
        float K_bare   = 1.0f / R_soil;
        float K_top_sn = 1.0f / (0.5f * R_snow + 1.0e-3f);
        float K_bot_sn = 1.0f / (0.5f * R_snow + R_soil);
        float D_sn     = (C_sn_cap / dt_lsm) + f_snow * (K_top_sn + K_bot_sn);
        alpha_s  = (f_snow * K_top_sn) / D_sn;
        alpha_0  = (f_snow * K_bot_sn) / D_sn;
        alpha_n  = (C_sn_cap / dt_lsm) / D_sn;
        K_ss     = (1.0f - f_snow) * K_bare + f_snow * K_top_sn * (1.0f - alpha_s);
        K_s0     = (1.0f - f_snow) * K_bare + f_snow * K_top_sn * alpha_0;
        K_00     = (1.0f - f_snow) * K_bare + f_snow * K_bot_sn * (1.0f - alpha_0);
        sn_rhs_s = f_snow * K_top_sn * alpha_n * T_sn;
        sn_rhs_0 = f_snow * K_bot_sn * alpha_n * T_sn;
    } else {
        float K_eff = 1.0f / (R_soil + R_snow);
        K_ss = K_s0 = K_00 = K_eff;
        sn_rhs_s = sn_rhs_0 = 0.0f;
    }

    // 9. Exact Implicit Skin + Snow + 4-Layer Soil Thermal & Moisture Solve
    float sw_net    = (1.0f - alb_eff) * sw_in;
    float lw_in_eff = EMISSIVITY_SFC * lw_in;
    float t_sfc_old = t_sfc;
    float lw_out_0  = EMISSIVITY_SFC * LSM_SIGMA_SB * (t_sfc_old * t_sfc_old) * (t_sfc_old * t_sfc_old);
    float dlw_dT    = 4.0f * EMISSIVITY_SFC * LSM_SIGMA_SB * (t_sfc_old * t_sfc_old * t_sfc_old);

    float qsat_0, dqsat_dT;
    if ((f_snow > 0.5f || is_land_ice) && t_sfc_old < 273.15f) {
        qsat_0   = calc_qsat_ice_lsm(t_sfc_old, ps_val);
        dqsat_dT = calc_dqsat_ice_dT_lsm(t_sfc_old, qsat_0);
    } else {
        qsat_0   = calc_qsat_lsm(t_sfc_old, ps_val);
        dqsat_dT = calc_dqsat_dT_lsm(t_sfc_old, qsat_0);
    }

    // Determine evaporation vs dew/hoarfrost using Polcher equilibrium moisture a_q
    bool is_evap = (enable_moisture != 0) && (qsat_0 > a_q);
    float L_moist_0 = is_evap ? L_eff : ((t_sfc_old < 273.15f || is_land_ice) ? L_SUBLIM_ICE : LV);
    float G_E_eff = 0.0f;
    if (enable_moisture != 0) {
        G_E_eff = is_evap ? ((G_a * beta_wet) / (1.0f + G_a * beta_wet * b_q)) : G_E1;
    }
    float E_0    = G_E_eff * (qsat_0 - a_q);
    float dLE_dT = L_moist_0 * G_E_eff * dqsat_dT;
    float LE_0   = L_moist_0 * E_0;

    // Build 5x5 symmetric tridiagonal system for [T_s, T_0, T_1, T_2, T_3]
    float sub[5]  = { 0.0f, -K_s0, -K12, -K23, -K34 };
    float sup[5]  = { -K_s0, -K12, -K23, -K34, 0.0f };
    float diag[5] = {
        (C_SKIN_LAND / dt_lsm) + dlw_dT + G_H + dLE_dT + K_ss,
        (C_soil[0] / dt_lsm) + K_00 + K12,
        (C_soil[1] / dt_lsm) + K12 + K23,
        (C_soil[2] / dt_lsm) + K23 + K34,
        (C_soil[3] / dt_lsm) + K34 + Kbot
    };
    float rhs_rad_base = (C_SKIN_LAND / dt_lsm) * t_sfc_old
                       + sw_net + lw_in_eff - lw_out_0 + dlw_dT * t_sfc_old
                       + G_H * T_eq + sn_rhs_s;
    float rhs[5] = {
        rhs_rad_base - LE_0 + dLE_dT * t_sfc_old,
        (C_soil[0] / dt_lsm) * T_soil[0] + sn_rhs_0,
        (C_soil[1] / dt_lsm) * T_soil[1],
        (C_soil[2] / dt_lsm) * T_soil[2],
        (C_soil[3] / dt_lsm) * T_soil[3] + Kbot * t_deep
    };

    float T_sol[5];
    solve_tridiag5(sub, diag, sup, rhs, T_sol);
    float t_sfc_tent = T_sol[0];
    float T_sn_tent  = active_snow_node ? (alpha_s * T_sol[0] + alpha_0 * T_sol[1] + alpha_n * T_sn) : fminf(t_sfc_tent, T_MELT_ICE);

    // 10. Exact Water-Availability Capping of Evaporation / Sublimation / Dew (Zero Phantom Water!)
    float E_tent = (enable_moisture != 0)
                 ? (G_E_eff * ((qsat_0 - a_q) + dqsat_dT * (t_sfc_tent - t_sfc_old)))
                 : 0.0f;

    float E_snow_act = 0.0f, E_can_act = 0.0f, E_soil_act[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float E_act = 0.0f;
    float LE_act = 0.0f;
    bool need_resolve = false;

    if (enable_moisture != 0) {
        if (E_tent > 0.0f) {
            float E_capped = fminf(E_tent, 0.00030f);
            float E_snow_req  = w_snow_ev  * E_capped;
            float E_can_req   = w_can_ev   * E_capped;
            float E_trans_req = w_trans_ev * E_capped;
            float E_bare_req  = w_bare_ev  * E_capped;

            // Snow sublimation bounded by available SWE (unlimited over permanent ice sheets)
            E_snow_act = is_land_ice ? E_snow_req : fminf(E_snow_req, W_snow / dt_lsm);

            // Canopy evaporation bounded strictly by W_can bucket (NEVER drained from soil!)
            E_can_act = fminf(E_can_req, W_can_val / dt_lsm);

            // Soil ET bounded by actual liquid moisture above dry/wilt floor (ZERO phantom water!)
            if (!is_land_ice && smoist != nullptr) {
                float avail0 = fmaxf(sm[0] - (sm_ice[0] + theta_dry * 0.5f), 0.0f) * (dz[0] * 1000.0f) / dt_lsm;
                float req0   = E_bare_req + rw[0] * E_trans_req;
                E_soil_act[0] = fminf(req0, avail0);
                for (int k = 1; k < 4; ++k) {
                    float availk = fmaxf(sm[k] - (sm_ice[k] + theta_wilt * 0.5f), 0.0f) * (dz[k] * 1000.0f) / dt_lsm;
                    E_soil_act[k] = fminf(rw[k] * E_trans_req, availk);
                }
            }
            float E_soil_tot = E_soil_act[0] + E_soil_act[1] + E_soil_act[2] + E_soil_act[3];
            E_act  = E_snow_act + E_can_act + E_soil_tot;
            LE_act = L_SUBLIM_ICE * E_snow_act + LV * (E_can_act + E_soil_tot);
            if (fabsf(E_act - E_tent) > 1.0e-8f || fabsf(LE_act - L_moist_0 * E_tent) > 1.0e-3f) {
                need_resolve = true;
            }
        } else {
            // Dew or hoarfrost condensation (bounded by atmospheric moisture availability E_min_atm)
            E_act = fmaxf(E_tent, E_min_atm);
            float L_dep = (t_sfc_tent < 273.15f || is_land_ice) ? L_SUBLIM_ICE : LV;
            LE_act = L_dep * E_act;
            if (fabsf(E_act - E_tent) > 1.0e-8f || fabsf(LE_act - L_moist_0 * E_tent) > 1.0e-3f) {
                need_resolve = true;
            }
        }
    }

    // If evaporation was water-limited, re-solve 5x5 with exact fixed LE_act before checking snowmelt
    if (need_resolve) {
        diag[0] = (C_SKIN_LAND / dt_lsm) + dlw_dT + G_H + K_ss;
        rhs[0]  = rhs_rad_base - LE_act;
        solve_tridiag5(sub, diag, sup, rhs, T_sol);
        t_sfc_tent = T_sol[0];
        T_sn_tent  = active_snow_node ? (alpha_s * T_sol[0] + alpha_0 * T_sol[1] + alpha_n * T_sn) : fminf(t_sfc_tent, T_MELT_ICE);
    }

    // 11. Exact Coupled Snowmelt & Glacier Melt Energy Closure
    float W_melt = 0.0f;
    float F_melt_used = 0.0f;

    if ((W_snow > 0.0f || is_land_ice) && t_sfc_tent > T_MELT_ICE) {
        // Exact Schur-complement skin conductance of the 5x5 re-solve system (without dLE_dT,
        // since LE_act is held fixed during the melt re-solve) so F_excess hits 273.15 K exactly.
        float diag0_fixed = (C_SKIN_LAND / dt_lsm) + dlw_dT + G_H + K_ss;
        float m4 = diag[4];
        float m3 = diag[3] - (K34 * K34) / m4;
        float m2 = diag[2] - (K23 * K23) / m3;
        float m1 = diag[1] - (K12 * K12) / m2;
        float g_schur = diag0_fixed - (K_s0 * K_s0) / m1;

        float f_melt_eff = is_land_ice ? 1.0f : fminf(fmaxf(f_snow, 0.005f), 1.0f);
        // True two-tile steady-state snowmelt flux (strictly independent of C_SKIN_LAND / dt_lsm!):
        // Uses physical conductance g_phys (excluding C_SKIN_LAND/dt) and snow-tile SW albedo alb_snow_eff
        // so bare/canopy SW absorption warms T_skin freely above 0 C instead of pinning composite T_skin to 0 C.
        float g_phys = fmaxf(g_schur - (C_SKIN_LAND / dt_lsm), 1.0f);
        float sw_bare_excess = is_land_ice ? 0.0f : fmaxf((alb_snow_eff - alb_eff) * sw_in, 0.0f);
        float F_res_total    = g_schur * (t_sfc_tent - t_sfc_old);
        float F_at_melt_sn   = fmaxf(F_res_total - sw_bare_excess + g_phys * (t_sfc_old - T_MELT_ICE), 0.0f);
        float F_excess       = is_land_ice
                             ? fmaxf(g_schur * (t_sfc_tent - T_MELT_ICE), 0.0f)
                             : fminf(f_melt_eff * F_at_melt_sn, fmaxf(g_schur * (t_sfc_tent - T_MELT_ICE), 0.0f));
        float E_avail        = fmaxf(F_excess * dt_lsm, 0.0f);

        if (is_land_ice) {
            // Permanent ice sheet clamps skin at 273.15 K; meltwater runs off
            W_melt      = E_avail / L_FUSION_ICE;
            F_melt_used = F_excess;
        } else {
            // Warm any remaining snow cold content before melting SWE
            float E_warm = 0.0f;
            if (active_snow_node && T_sn_tent < T_MELT_ICE) {
                float E_cold = C_sn_cap * (T_MELT_ICE - T_sn_tent);
                E_warm = fminf(E_avail, E_cold);
                T_sn_tent = fminf(T_sn_tent + E_warm / fmaxf(C_sn_cap, 1.0f), T_MELT_ICE);
                E_avail -= E_warm;
            }
            W_melt = fminf(W_snow, E_avail / L_FUSION_ICE);
            W_snow -= W_melt;
            if (W_snow <= 1.0e-4f) {
                W_melt += W_snow;
                W_snow  = 0.0f;
            }
            F_melt_used = (E_warm + W_melt * L_FUSION_ICE) / dt_lsm;
        }

        // Re-solve 5x5 with exact F_melt_used and fixed LE_act (note: if !need_resolve, keep consistent
        // linearized LE_act = L_moist_0 * E_act so skin SEB and water stores stay exactly closed!)
        diag[0] = (C_SKIN_LAND / dt_lsm) + dlw_dT + G_H + K_ss;
        rhs[0]  = rhs_rad_base - LE_act - F_melt_used;
        solve_tridiag5(sub, diag, sup, rhs, T_sol);
        if (is_land_ice && T_sol[0] > T_MELT_ICE) {
            T_sol[0] = T_MELT_ICE;
        }
    }

    float t_sfc_new = fminf(fmaxf(T_sol[0], 180.0f), 335.0f);
    if (is_land_ice) t_sfc_new = fminf(t_sfc_new, T_MELT_ICE);

    // Recover exact coupled snowpack temperature T_sn^{n+1}
    if (active_snow_node && W_snow > 0.1f) {
        float T_sn_new = alpha_s * t_sfc_new + alpha_0 * T_sol[1] + alpha_n * T_sn;
        if (T_sn_new > T_MELT_ICE) {
            // Convert any subsurface basal warming above 0 C conservatively into snowmelt
            float W_melt_bot = fminf(W_snow, C_sn_cap * (T_sn_new - T_MELT_ICE) / L_FUSION_ICE);
            W_snow -= W_melt_bot;
            W_melt += W_melt_bot;
            T_sn_new = T_MELT_ICE;
        }
        T_sn = fminf(fmaxf(T_sn_new, 180.0f), T_MELT_ICE);
    } else {
        T_sn = fminf(t_sfc_new, T_MELT_ICE);
    }

    // Final exact atmospheric fluxes (guaranteed identical to PBL back-substitution!)
    float H_final = G_H * (t_sfc_new - T_eq);
    float E_final = E_act;
    float G_final = K_ss * t_sfc_new - K_s0 * T_sol[1] - sn_rhs_s;

    // 12. Apply Exact Moisture Store Updates (Snow, Canopy, Liquid Retention, Refreezing)
    float runoff_step = 0.0f;
    if (E_final > 0.0f) {
        if (!is_land_ice) {
            W_snow    = fmaxf(W_snow - E_snow_act * dt_lsm, 0.0f);
            W_can_val = fmaxf(W_can_val - E_can_act * dt_lsm, 0.0f);
        }
    } else if (E_final < 0.0f) {
        float W_dep = (-E_final) * dt_lsm;
        if (t_sfc_new < 273.15f || is_land_ice) {
            W_snow += W_dep; // Hoarfrost onto snowpack
        } else {
            float W_dep_can = fminf(F_veg * W_dep, fmaxf(W_can_max - W_can_val, 0.0f));
            W_can_val     += W_dep_can;
            P_throughfall += (W_dep - W_dep_can); // Excess dew drips to soil surface
        }
    }

    if (is_land_ice) {
        if (W_snow > 350.0f) {
            runoff_step += (W_snow - 350.0f); // Glacier calving / ablation runoff
            W_snow = 350.0f;
        }
        runoff_step += W_melt;
    }

    // Snowpack liquid water retention & refreezing
    float W_rain_bare = P_throughfall;
    float W_drain_sn  = is_land_ice ? 0.0f : W_melt;
    if (has_snow_state && !is_land_ice) {
        float P_rain_sn = (W_snow > 0.0f) ? (f_snow * P_throughfall) : 0.0f;
        W_rain_bare = P_throughfall - P_rain_sn;
        W_sn_liq   += W_melt + P_rain_sn;

        if (W_snow > 0.1f && T_sn < T_MELT_ICE && W_sn_liq > 0.0f) {
            float C_sn_ref = fminf(W_snow, 300.0f) * 2090.0f;
            float W_refr   = fminf(W_sn_liq, C_sn_ref * (T_MELT_ICE - T_sn) / L_FUSION_ICE);
            W_sn_liq -= W_refr;
            W_snow   += W_refr;
            T_sn      = fminf(T_sn + (W_refr * L_FUSION_ICE) / C_sn_ref, T_MELT_ICE);
        }
        float W_liq_max = 0.08f * W_snow;
        W_drain_sn = fmaxf(W_sn_liq - W_liq_max, 0.0f);
        W_sn_liq  -= W_drain_sn;
    }

    // Prognostic snow compaction & base albedo aging
    if (W_snow > 0.0f) {
        if (snow_rho != nullptr && !is_land_ice) {
            float dt_sub   = fmaxf(273.15f - T_sn, 0.0f);
            float c_wet    = (t_sfc_new >= 273.10f) ? 2.0f : 1.0f;
            float r_meta   = c_wet * 2.778e-6f * expf(-0.04f * dt_sub - 0.046f * fmaxf(rho_snow - 150.0f, 0.0f));
            float eta_snow = 3.7e6f * expf(0.08f * dt_sub + 0.021f * rho_snow);
            float r_over   = (0.5f * GRAV * W_snow) / fmaxf(eta_snow, 1.0e5f);
            float cr       = fminf(r_meta + r_over, 5.0e-5f);
            rho_snow       = fminf(rho_snow * (1.0f + cr * dt_lsm), 450.0f);
        }
        if (snow_albedo != nullptr && !is_land_ice) {
            float alb_decay = (t_sfc_new >= 273.15f) ? (dt_lsm / 1.5e5f) : (dt_lsm / 1.0e6f);
            float alb_min   = (t_sfc_new >= 273.15f) ? fminf(0.55f, snoalb_loc * 0.80f) : fminf(0.70f, snoalb_loc * 0.90f);
            if (alb_snow_base > alb_min) {
                alb_snow_base = fmaxf(alb_snow_base - alb_decay * (alb_snow_base - alb_min), alb_min);
            }
        }
    } else {
        rho_snow      = is_land_ice ? 450.0f : 100.0f;
        alb_snow_base = is_land_ice ? 0.85f  : snoalb_loc;
    }

    // 13. 4-Layer Soil Moisture Hydrology: Hortonian K_sat Infiltration, Exact ET, Drainage & Implicit Richards Diffusion
    if (smoist != nullptr) {
        if (is_land_ice) {
            for (int k = 0; k < 4; ++k) smoist[k * TOTAL_2D + idx2] = 0.0f;
        } else {
            // Exact ET extraction already bounded by available liquid water (zero phantom water)
            if (E_final > 0.0f) {
                for (int k = 0; k < 4; ++k) {
                    sm[k] -= (E_soil_act[k] * dt_lsm) / (dz[k] * 1000.0f);
                }
            }

            // Hortonian K_sat + capillary sorptivity infiltration cap & pore-space limit
            float W_soil_in  = W_rain_bare + W_drain_sn;
            float I_pore_cap = fmaxf((theta_sat - sm[0]) * dz[0] * 1000.0f, 0.0f);
            float I_hort_cap = fmaxf(k_sat * (1.0f + 2.0f * psi_sat / dz[0]) * f_frz[0] * dt_lsm * 1000.0f, 0.0f);
            float I_flux     = fminf(W_soil_in, fminf(I_pore_cap, I_hort_cap));
            sm[0]           += I_flux / (dz[0] * 1000.0f);
            runoff_step     += fmaxf(W_soil_in - I_flux, 0.0f); // Surface Hortonian + saturation-excess runoff (mm)

            for (int k = 0; k < 4; ++k) {
                sm_liq[k] = fmaxf(sm[k] - sm_ice[k], 0.0f);
            }

            // Clapp-Hornberger Gravitational Drainage K(theta) = K_sat * (theta_liq/theta_sat)^(2b+3) * f_frz
            float p_exp = 2.0f * b_exp + 3.0f;
            for (int k = 0; k < 3; ++k) {
                if (sm_liq[k] > theta_fc) {
                    float s_ratio = fminf(fmaxf(sm_liq[k] / theta_sat, 0.0f), 1.0f);
                    float K_theta = k_sat * powf(s_ratio, p_exp) * f_frz[k];
                    float max_dr  = (sm_liq[k] - theta_fc) * dz[k];
                    float drain_m = fminf(K_theta * dt_lsm, max_dr);
                    sm[k] -= drain_m / dz[k];
                    float room_next = fmaxf(theta_sat - sm[k + 1], 0.0f) * dz[k + 1];
                    float into_next = fminf(drain_m, room_next);
                    sm[k + 1]   += into_next / dz[k + 1];
                    runoff_step += (drain_m - into_next) * 1000.0f; // Perched interflow runoff (mm)
                }
            }
            if (sm_liq[3] > theta_fc) {
                float s_ratio = fminf(fmaxf(sm_liq[3] / theta_sat, 0.0f), 1.0f);
                float K_theta = k_sat * powf(s_ratio, p_exp) * f_frz[3];
                float drain_m = fminf(K_theta * dt_lsm, (sm_liq[3] - theta_fc) * dz[3]);
                sm[3]       -= drain_m / dz[3];
                runoff_step += drain_m * 1000.0f; // Subsurface baseflow runoff (mm)
            }

            for (int k = 0; k < 4; ++k) {
                sm_liq[k] = fmaxf(sm[k] - sm_ice[k], 0.0f);
            }

            // Implicit 4x4 Clapp-Hornberger Richards Capillary Diffusion (strictly mass-conserving & stable)
            // D(theta) = (b * K_sat * |psi_sat| / theta_sat) * (theta_liq / theta_sat)^(b + 2) * f_frz
            float D_sat = (b_exp * k_sat * psi_sat) / fmaxf(theta_sat, 0.10f);
            float D_int[3];
            for (int k = 0; k < 3; ++k) {
                float d_mid  = 0.5f * (dz[k] + dz[k + 1]);
                float sm_avg = 0.5f * (sm_liq[k] + sm_liq[k + 1]);
                float s_r    = fminf(fmaxf(sm_avg / theta_sat, 1.0e-3f), 1.0f);
                float D_rich = D_sat * powf(s_r, b_exp + 2.0f) * fminf(f_frz[k], f_frz[k + 1]);
                D_int[k]     = (D_rich * dt_lsm) / d_mid; // [m]
            }

            float r_sub[4]  = { 0.0f, -D_int[0] / dz[1], -D_int[1] / dz[2], -D_int[2] / dz[3] };
            float r_sup[4]  = { -D_int[0] / dz[0], -D_int[1] / dz[1], -D_int[2] / dz[2], 0.0f };
            float r_diag[4] = {
                1.0f + D_int[0] / dz[0],
                1.0f + (D_int[0] + D_int[1]) / dz[1],
                1.0f + (D_int[1] + D_int[2]) / dz[2],
                1.0f + D_int[2] / dz[3]
            };
            float r_cp[4], r_dp[4], liq_new[4];
            r_cp[0] = r_sup[0] / r_diag[0];
            r_dp[0] = sm_liq[0] / r_diag[0];
            for (int k = 1; k < 4; ++k) {
                float m = r_diag[k] - r_sub[k] * r_cp[k - 1];
                r_cp[k] = (k < 3) ? (r_sup[k] / m) : 0.0f;
                r_dp[k] = (sm_liq[k] - r_sub[k] * r_dp[k - 1]) / m;
            }
            liq_new[3] = r_dp[3];
            for (int k = 2; k >= 0; --k) {
                liq_new[k] = r_dp[k] - r_cp[k] * liq_new[k + 1];
            }

            for (int k = 0; k < 4; ++k) {
                float sm_tot_new = sm_ice[k] + fmaxf(liq_new[k], 0.0f);
                if (sm_tot_new > theta_sat) {
                    runoff_step += (sm_tot_new - theta_sat) * dz[k] * 1000.0f;
                    sm_tot_new   = theta_sat;
                }
                smoist[k * TOTAL_2D + idx2] = sm_tot_new;
            }
        }
    }

    // Write all updated states & exact diagnostics
    tsurf[idx2] = t_sfc_new;
    for (int k = 0; k < 4; ++k) {
        tsoil[k * TOTAL_2D + idx2] = fminf(fmaxf(T_sol[k + 1], 180.0f), 335.0f);
    }
    if (snow_water  != nullptr) snow_water[idx2]  = W_snow;
    if (snow_rho    != nullptr) snow_rho[idx2]    = rho_snow;
    if (snow_albedo != nullptr) snow_albedo[idx2] = alb_snow_base;
    if (snow_t      != nullptr) snow_t[idx2]      = T_sn;
    if (snow_liq    != nullptr) snow_liq[idx2]    = W_sn_liq;
    if (w_can       != nullptr) w_can[idx2]       = W_can_val;
    if (runoff_cum  != nullptr) runoff_cum[idx2] += runoff_step;

    hfx[idx2]  = H_final;
    qfx[idx2]  = E_final;
    ghfx[idx2] = G_final;
    float qsat_diag = ((f_snow > 0.5f || is_land_ice) && t_sfc_new < 273.15f)
                    ? calc_qsat_ice_lsm(t_sfc_new, ps_val)
                    : calc_qsat_lsm(t_sfc_new, ps_val);
    float q_bot_new = fmaxf(a_q + b_q * E_final, 0.0f);
    // Flux-consistent effective surface humidity q(z0q) matching Regional lsm_surface.cu:
    // prevents uncapped beta_wet * qsat(T_skin) spikes when ET is water-limited or midday winds are calm.
    float Ga_diag   = fmaxf(rho_air * fmaxf(C_h * wspd, 0.004f), 1.0e-4f);
    float q_sfc_raw = q_bot_new + E_final / Ga_diag;
    float q_lo      = fmaxf(fminf(qsat_diag, q_bot_new), 0.0f);
    float q_hi      = fmaxf(qsat_diag, q_bot_new);
    qsurf[idx2]     = fminf(fmaxf(q_sfc_raw, q_lo), q_hi);

    H_out = H_final;
    E_out = E_final;
}
