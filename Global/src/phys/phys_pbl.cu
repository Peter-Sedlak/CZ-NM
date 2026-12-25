// src/phys/phys_pbl.cu - Unified Implicit Surface-LSM-PBL, Orographic GWD & Spectral QBO NOGWD
// Phase 1B Upgrades:
// 1. Unified Monin-Obukhov Surface Layer (sfc_similarity.cuh) shared identically with LSM.
// 2. Exact Polcher/Best/ECMWF Implicit Surface-PBL Coupling (pbl_lsm_coupled_kernel):
//    eliminates explicit-vs-implicit mismatch, 50x dew mismatch, and duplicate Cd/Ch computation.
// 3. YSU PBL Entrainment Fix: k == k_pbl_top + 1 no longer shadowed by zh < h_pbl (~50% skipped columns).
// 4. Metric-Invariant Vector Wind Shear Ri_grad in free troposphere.
// 5. Combined Implicit TOFD + SOBD on Thomas momentum diagonal (zero wind reversal).
// 6. Unit-Length Metric-Normalized OGWD direction vector (exact wave-stress conservation).
// 7. Spectral Warner-McIntyre / Alexander-Dunkerton QBO-Capable NOGWD (12 phase-speed bins x 2 orthonormal axes).
// 8. Positive-Definite Frictional Heating (closes the -2 to -3 W/m^2 Lorenz KE->thermal energy sink).

#include "common.cuh"
#include "phys/sfc_similarity.cuh"
#include "phys/lsm_coupled.cuh"

constexpr float VON_KARMAN   = 0.40f;
constexpr float PR_TURB      = 0.85f;    // Turbulent Prandtl number
constexpr float K_MIN_FREE   = 0.15f;    // Background diffusion floor (m^2/s)
constexpr float HPBL_MIN     = 25.0f;    // Minimum PBL height (m)
constexpr float HPBL_MAX     = 4000.0f;  // Maximum PBL height (m)
constexpr float L_GRID_GWD   = 60000.0f * (160.0f / static_cast<float>(N_CUBE));

// 12-bin symmetric phase-speed launch spectrum [m/s] (Warner-McIntyre / Alexander-Dunkerton)
// Covers tropical QBO critical-level band (2.5..24 m/s) and fast mesospheric/stratopause waves (36 m/s)
__device__ __constant__ float NOGW_C_REL[12] = {
    -36.0f, -24.0f, -15.0f, -9.0f, -5.0f, -2.5f,
      2.5f,   5.0f,   9.0f, 15.0f, 24.0f, 36.0f
};
// Normalized Gaussian launch weights exp(-(c/18)^2) per half-spectrum (each half sums to 1.0)
__device__ __constant__ float NOGW_W_BIN[12] = {
    0.0054f, 0.0501f, 0.1481f, 0.2310f, 0.2745f, 0.2909f,
    0.2909f, 0.2745f, 0.2310f, 0.1481f, 0.0501f, 0.0054f
};

__device__ inline void compute_pbl_lsm_gwd_column(
    int i, int j, int p,
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_in,
    const float* __restrict__ h_std_in,
    float* __restrict__ tsurf,
    float* __restrict__ qsurf,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const hydro_t* __restrict__ qc,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float* __restrict__ hpbl_out,
    float* __restrict__ hfx_out,
    float* __restrict__ qfx_out,
    float* __restrict__ ustar_out,
    float* __restrict__ gwd_tau_out,
    float* __restrict__ ice_fraction,
    float dt,
    int enable_moisture,
    // Optional coupled LSM arguments (when coupled_lsm == true)
    bool coupled_lsm,
    const float* __restrict__ h_topo,
    const int*   __restrict__ soil_type,
    float* __restrict__ albedo,
    const float* __restrict__ swdown,
    const float* __restrict__ lwdown,
    const float* __restrict__ precip_step,
    float* __restrict__ tsoil,
    float* __restrict__ smoist,
    float* __restrict__ snow_water,
    float* __restrict__ ghfx_out,
    float day_of_year,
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
    float* __restrict__ w_can,
    float* __restrict__ runoff_cum,
    // Optional Phase 2B coupled ocean/sea-ice tile & implicit stress outputs (nullable)
    float* __restrict__ tau_sfc_a_out,
    float* __restrict__ tau_sfc_b_out,
    float* __restrict__ q_net_ice_out,
    float* __restrict__ evap_ocn_out,
    // Optional spatial MODIS surface climatologies (nullable -> analytical fallback)
    const float* __restrict__ alb_bare_in = nullptr,
    const float* __restrict__ snoalb_in   = nullptr,
    const float* __restrict__ t_deep_in   = nullptr
) {
    int idx2 = idx2D(p, i, j);
    float ps_val   = ps[idx2];
    float phis_val = phis[idx2];
    float mask_val = landmask[idx2];
    float z0_raw   = z0_in[idx2];
    float std_val  = (h_std_in != nullptr) ? h_std_in[idx2] : 0.0f;
    float t_sfc    = tsurf[idx2];

    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    // Local column arrays in thread-local L1 memory (NZ = 90)
    float p_mid[NZ], dp_lay[NZ], rho_lay[NZ], z_agl[NZ], theta_v[NZ], wspd[NZ], exner_lay[NZ];
    float ua_old[NZ], ub_old[NZ];
    float p_half[NZ + 1], z_half[NZ + 1];

    for (int k = 0; k <= NZ; ++k) {
        p_half[k] = A_half[k] + B_half[k] * ps_val;
    }

    // 1. Column thermodynamics, heights, and metric-exact wind speeds
    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        p_mid[k]  = 0.5f * (p_half[k] + p_half[k + 1]);
        dp_lay[k] = fmaxf(p_half[k + 1] - p_half[k], 1.0f);

        float T_k  = temp[idx3];
        float q_k  = (enable_moisture != 0) ? fmaxf(qv[idx3], 0.0f) : 0.0f;
        float Tv_k = T_k * (1.0f + 0.608f * q_k);

        rho_lay[k]   = p_mid[k] / (RD * Tv_k);
        z_agl[k]     = fmaxf((phi[idx3] - phis_val) / GRAV, 2.0f);
        exner_lay[k] = powf(p_mid[k] / P_REF, KAPPA);
        theta_v[k]   = Tv_k / exner_lay[k];

        float u1 = ua[idx3], u2 = ub[idx3];
        ua_old[k] = u1;
        ub_old[k] = u2;
        float u_cnt = g11i * u1 + g12i * u2;
        float v_cnt = g12i * u1 + g22i * u2;
        wspd[k] = sqrtf(fmaxf(u1 * u_cnt + u2 * v_cnt, 0.0f));
    }

    z_half[NZ] = 0.0f;
    for (int k = NZ - 1; k >= 0; --k) {
        float dz = dp_lay[k] / (rho_lay[k] * GRAV);
        z_half[k] = z_half[k + 1] + dz;
    }

    // Lowest layer (k = bot = NZ - 1)
    int bot     = NZ - 1;
    int idx_bot = idx3D(bot, p, i, j);
    float th_v1  = theta_v[bot];
    float th_bot = theta[idx_bot];
    float q_bot  = (enable_moisture != 0) ? fmaxf(qv[idx_bot], 0.0f) : 0.0f;
    float q_sfc  = (enable_moisture != 0 && qsurf != nullptr) ? qsurf[idx2] : 0.0f;
    float exn_sfc = powf(ps_val / P_REF, KAPPA);
    float th_sfc  = t_sfc / exn_sfc;
    float th_vsfc = th_sfc * (1.0f + 0.608f * fmaxf(q_sfc, 0.0f));

    int st = (soil_type != nullptr) ? soil_type[idx2] : 6;
    if (st < 1 || st > 16) st = 6;
    float f_ice_in = (ice_fraction != nullptr) ? ice_fraction[idx2] : 0.0f;
    float swe_in   = (snow_water != nullptr) ? snow_water[idx2] : 0.0f;

    // 2. Unified Monin-Obukhov Surface-Layer Similarity (computed ONCE for both PBL and LSM!)
    SfcSimResult sim = compute_sfc_similarity(
        mask_val, st, z0_raw, t_sfc, q_sfc,
        th_v1, ps_val, p_mid[bot], rho_lay[bot], wspd[bot], f_ice_in, swe_in
    );
    float Cd            = sim.Cd;
    float Ch            = sim.Ch;
    float ustar         = sim.ustar;
    float z0_val        = sim.z0;
    float wspd1         = sim.wspd1;
    bool  is_frozen_sfc = sim.is_frozen_sfc;

    // Phase 2B: Exact 2-Tile Mosaic Similarity in Marginal Ice Zone (0.005 < f_ice < 0.995)
    // Open-water leads (T_w ~ -1.8 C) and cold sea-ice floes (T_i ~ -25 C) get distinct
    // stability regimes (unstable leads vs stable ice) for both momentum drag and heat/moisture!
    float rho_sfc  = rho_lay[bot];
    float wth_sfc  = Ch * wspd1 * (th_sfc - th_bot);
    float wthv_sfc = Ch * wspd1 * (th_vsfc - th_v1);
    float wq_sfc   = (enable_moisture != 0) ? (Ch * wspd1 * (q_sfc - q_bot)) : 0.0f;

    bool is_ocn_3d_miz = coupled_lsm && (couple_ocean != 0) && (mask_val < 0.5f)
                      && (ocean_mask == nullptr || ocean_mask[idx2] > 0.5f)
                      && (f_ice_in > 0.005f) && (f_ice_in < 0.995f) && (tsoil != nullptr);
    if (is_ocn_3d_miz) {
        float T_w = tsoil[3 * TOTAL_2D + idx2];
        if (T_w < 268.0f || T_w > 315.0f) T_w = fmaxf(t_sfc, T_FREEZE_SEA);
        float T_i = tsoil[0 * TOTAL_2D + idx2];
        if (T_i < 185.0f || T_i > 276.0f) T_i = fminf(t_sfc, T_MELT_ICE);

        float q_w = 0.98f * calc_qsat_lsm(T_w, ps_val);
        float q_i = (T_i < 273.15f) ? calc_qsat_ice_lsm(T_i, ps_val) : calc_qsat_lsm(T_i, ps_val);

        float Cd_w, Ch_w, Cd_i, Ch_i;
        compute_marine_tile_transfer(sim.z1, T_w, q_w, th_v1, exn_sfc, wspd1, false, Cd_w, Ch_w);
        compute_marine_tile_transfer(sim.z1, T_i, q_i, th_v1, exn_sfc, wspd1, true,  Cd_i, Ch_i);

        sim.Ch_ocn = Ch_w;
        sim.Ch_ice = Ch_i;
        Cd    = (1.0f - f_ice_in) * Cd_w + f_ice_in * Cd_i;
        Ch    = (1.0f - f_ice_in) * Ch_w + f_ice_in * Ch_i;
        ustar = fmaxf(sqrtf(Cd) * wspd1, 0.015f);
        sim.Cd    = Cd;
        sim.Ch    = Ch;
        sim.ustar = ustar;

        float th_w  = T_w / exn_sfc;
        float th_i  = T_i / exn_sfc;
        float thv_w = th_w * (1.0f + 0.608f * q_w);
        float thv_i = th_i * (1.0f + 0.608f * q_i);
        wth_sfc  = wspd1 * ((1.0f - f_ice_in) * Ch_w * (th_w  - th_bot) + f_ice_in * Ch_i * (th_i  - th_bot));
        wthv_sfc = wspd1 * ((1.0f - f_ice_in) * Ch_w * (thv_w - th_v1)  + f_ice_in * Ch_i * (thv_i - th_v1));
        wq_sfc   = (enable_moisture != 0)
                 ? wspd1 * ((1.0f - f_ice_in) * Ch_w * (q_w - q_bot) + f_ice_in * Ch_i * (q_i - q_bot))
                 : 0.0f;
    }

    // 3. YSU Planetary Boundary Layer Height (h_pbl) & Plume Buoyancy (Hong et al. 2006)
    float h_pbl    = HPBL_MIN;
    float w_star   = 0.0f;
    float th_plume = th_v1;

    if (wthv_sfc > 0.0f) {
        float h_guess  = 1000.0f;
        w_star         = cbrtf(fmaxf((GRAV / th_v1) * wthv_sfc * h_guess, 0.0f));
        float ws_scale = cbrtf(ustar * ustar * ustar + 0.70f * VON_KARMAN * w_star * w_star * w_star);
        th_plume       = th_v1 + 7.8f * (wthv_sfc / fmaxf(ws_scale, 0.1f));
    }

    const float Ri_crit = (mask_val > 0.5f) ? 0.25f : 0.20f;
    int k_pbl_top = bot;

    for (int k = bot - 1; k >= 0; --k) {
        float u_diff2 = wspd[k] * wspd[k] + (wthv_sfc > 0.0f ? 100.0f * ustar * ustar : 0.0f);
        float Rib_k   = (GRAV / th_v1) * (theta_v[k] - th_plume) * z_agl[k] / fmaxf(u_diff2, 0.5f);

        if (Rib_k >= Ri_crit) {
            float z_lo = z_agl[k + 1];
            float z_hi = z_agl[k];
            float r_lo = (GRAV / th_v1) * (theta_v[k + 1] - th_plume) * z_lo / fmaxf(u_diff2, 0.5f);
            float frac = fminf(fmaxf((Ri_crit - r_lo) / fmaxf(Rib_k - r_lo, 1.0e-5f), 0.0f), 1.0f);
            h_pbl = fminf(fmaxf(z_lo + frac * (z_hi - z_lo), HPBL_MIN), HPBL_MAX);
            k_pbl_top = k;
            break;
        }
        if (k == 0) { h_pbl = HPBL_MAX; k_pbl_top = 0; }
    }

    // Decoupled Mechanical Ekman Momentum Depth (h_pbl_m) vs Thermal Mixed Layer Depth (h_pbl)
    float f_cor      = 2.0f * OMEGA * fabsf(sinf(lat[idx2]));
    float f_eff_m    = fmaxf(f_cor, 3.5e-5f);
    float abs_lat_p  = fabsf(lat[idx2]);
    float h_mech_cap = (is_frozen_sfc && abs_lat_p > 1.047f)
                     ? (2200.0f - 1600.0f * fminf((abs_lat_p - 1.047f) / 0.174f, 1.0f))
                     : 2200.0f;
    float h_pbl_m = fmaxf(h_pbl, fminf(0.18f * ustar / f_eff_m, h_mech_cap));

    // 4. Vertical Eddy Diffusivities Km, Kh & Non-Local Transport (gamma) with Fixed Entrainment
    float Km[NZ + 1], Kh[NZ + 1];
    Km[0] = 0.0f; Kh[0] = 0.0f;
    Km[NZ] = 0.0f; Kh[NZ] = 0.0f;

    float gamma_th = 0.0f;
    float gamma_qv = 0.0f;
    float ws       = ustar;
    float inv_L_mo = 0.0f;
    if (wthv_sfc > 0.0f) {
        w_star   = cbrtf(fmaxf((GRAV / th_v1) * wthv_sfc * h_pbl, 0.0f));
        ws       = cbrtf(ustar * ustar * ustar + 0.70f * VON_KARMAN * w_star * w_star * w_star);
        gamma_th = 6.87f * (wth_sfc / fmaxf(ws * h_pbl, 1.0f));
        if (enable_moisture != 0) {
            gamma_qv = (mask_val > 0.5f) ? (0.75f * (wq_sfc / fmaxf(ws * h_pbl, 1.0f))) : 0.0f;
        }
    } else {
        float ustar3 = fmaxf(ustar * ustar * ustar, 1.0e-5f);
        inv_L_mo = fminf((VON_KARMAN * GRAV * (-wthv_sfc)) / (ustar3 * th_v1), 0.20f);
    }

    for (int k = 1; k < NZ; ++k) {
        float zh = z_half[k];
        bool is_ent_iface = (k == k_pbl_top + 1) && (k_pbl_top < bot) && (wthv_sfc > 0.0f);

        if (is_ent_iface) {
            // Phase 1B Fix: Explicit PBL-Top Entrainment evaluated FIRST so zh < h_pbl never shadows it
            float dth_dz = fmaxf((theta_v[k - 1] - theta_v[k]) / fmaxf(z_agl[k - 1] - z_agl[k], 5.0f), 0.001f);
            float k_ent  = 0.15f * wthv_sfc / dth_dz;
            float k_ent_cap = (mask_val > 0.5f) ? 25.0f : 12.0f;
            float kh_e = fminf(fmaxf(k_ent, K_MIN_FREE), k_ent_cap);

            // Smooth floor if interface still sits slightly inside parabolic mixed layer
            if (zh < h_pbl) {
                float z_norm   = fminf(zh / h_pbl, 1.0f);
                float k_th_pbl = (VON_KARMAN * ws * zh * (1.0f - z_norm) * (1.0f - z_norm)) / PR_TURB;
                kh_e = fmaxf(kh_e, k_th_pbl);
            }
            // Marine stratocumulus cloud deck: cloud-top radiative cooling enhances entrainment mixing
            if (qc != nullptr && ld_hydro(qc, idx3D(k, p, i, j)) > 1.0e-5f) {
                kh_e = fmaxf(kh_e, 3.0f);
            }
            Kh[k] = kh_e;
            Km[k] = kh_e * PR_TURB;
        } else if (zh < h_pbl) {
            // Inside Thermal Mixed Layer: YSU Parabolic K-profile
            float z_norm   = fminf(zh / h_pbl, 1.0f);
            float phi_h    = (inv_L_mo > 0.0f) ? fminf(1.0f + 4.7f * zh * inv_L_mo, 12.0f) : 1.0f;
            float pr_eff   = (inv_L_mo > 0.0f) ? (PR_TURB * fminf(1.0f + 1.5f * zh * inv_L_mo, 4.0f)) : PR_TURB;
            float k_th_pbl = (VON_KARMAN * ws * zh * (1.0f - z_norm) * (1.0f - z_norm)) / (phi_h * pr_eff);
            Kh[k] = fmaxf(k_th_pbl, K_MIN_FREE);
            Km[k] = fmaxf(k_th_pbl * PR_TURB, K_MIN_FREE);
        } else {
            // Free troposphere: Metric-Invariant Vector Wind Shear Ri_grad (captures directional shear!)
            float dz  = fmaxf(z_agl[k - 1] - z_agl[k], 5.0f);
            float dth = theta_v[k - 1] - theta_v[k];
            float du1 = ua_old[k - 1] - ua_old[k];
            float du2 = ub_old[k - 1] - ub_old[k];
            float dV2 = fmaxf(du1 * (g11i * du1 + g12i * du2) + du2 * (g12i * du1 + g22i * du2), 0.0f);
            float sh2 = fmaxf(dV2 / (dz * dz), 1.0e-6f);
            float Ri_grad = (GRAV / theta_v[k]) * (dth / dz) / sh2;

            float k_free = K_MIN_FREE;
            if (Ri_grad < 0.25f) {
                float sh = sqrtf(sh2);
                k_free = fmaxf(30.0f * 30.0f * sh * sqrtf(fmaxf(1.0f - 5.0f * Ri_grad, 0.0f)), K_MIN_FREE);
            }
            float k_bg_th = 0.0f;
            if (mask_val > 0.5f && zh < 2000.0f) {
                float z_fac = 1.0f - zh / 2000.0f;
                float stab_suppress = fmaxf(0.0f, 1.0f - 200.0f * fmaxf(dth / dz, 0.0f));
                k_bg_th = 0.40f * (z_fac * z_fac) * stab_suppress;
            }
            Km[k] = fminf(k_free, 50.0f);
            Kh[k] = fminf(fmaxf(k_free / PR_TURB, k_bg_th), 50.0f);
        }

        // Mechanical Ekman Momentum Mixing (Km ONLY, decoupled from thermal Kh)
        if (zh < h_pbl_m) {
            float zm_norm = fminf(zh / h_pbl_m, 1.0f);
            float phi_m   = (inv_L_mo > 0.0f) ? fminf(1.0f + 1.2f * zh * inv_L_mo, 2.2f) : 1.0f;
            float km_mech = (VON_KARMAN * ws * zh * (1.0f - zm_norm) * (1.0f - zm_norm)) / phi_m;
            Km[k] = fmaxf(Km[k], km_mech);
        }

        // Shallow Ekman momentum coupling across thin surface/PBL layers (z < 850 m)
        if (zh < 850.0f) {
            float storm_tke = (ustar > 0.40f) ? (2.0f * (ustar - 0.40f) * ustar) : 0.0f;
            float km_ekman  = fmaxf((2.2f * ustar + storm_tke) * (1.0f - zh / 850.0f), 0.45f * (1.0f - zh / 500.0f));
            Km[k] = fmaxf(Km[k], km_ekman);
        }

        // Polar frozen-surface gentle Ekman mixing
        if (is_frozen_sfc && abs_lat_p > 1.047f) {
            float lat_weight = fminf((abs_lat_p - 1.047f) / 0.174f, 1.0f);
            if (zh < 250.0f) {
                float zr_h = 1.0f - zh / 250.0f;
                Kh[k] = fmaxf(Kh[k], 0.15f * zr_h * zr_h * lat_weight);
            }
            if (zh < 300.0f) {
                float zr_m = 1.0f - zh / 300.0f;
                Km[k] = fmaxf(Km[k], 0.25f * zr_m * zr_m * lat_weight);
            }
        }
    }

    // =========================================================================
    // 5. SUBGRID OROGRAPHIC DRAG (IMPLICIT TOFD+SOBD, UNIT-NORM OGWD) & SPECTRAL QBO NOGWD
    // =========================================================================
    float gwd_tau_sfc = 0.0f;
    float r_oro[NZ];       // Combined implicit linear drag rate (TOFD + SOBD) [s^-1]
    float dudt_gw_a[NZ], dudt_gw_b[NZ]; // Wave-breaking momentum tendencies (OGWD + Spectral NOGWD)
    for (int k = 0; k < NZ; ++k) {
        r_oro[k]     = 0.0f;
        dudt_gw_a[k] = 0.0f;
        dudt_gw_b[k] = 0.0f;
    }

    if (mask_val > 0.5f && std_val > 10.0f) {
        float h_sub = 2.0f * std_val;

        float wspd_sum = 0.0f, u1_sum = 0.0f, u2_sum = 0.0f;
        float dp_sum = 0.0f, dth_dz_sum = 0.0f;
        int k_blk = bot;

        for (int k = bot; k >= 0; --k) {
            float dp = dp_lay[k];
            wspd_sum += wspd[k]   * dp;
            u1_sum   += ua_old[k] * dp;
            u2_sum   += ub_old[k] * dp;
            dp_sum   += dp;
            if (k < bot) {
                float dz  = fmaxf(z_agl[k] - z_agl[k + 1], 5.0f);
                float dth = fmaxf(theta_v[k] - theta_v[k + 1], 0.0f);
                dth_dz_sum += (dth / dz) * dp;
            }
            if (z_agl[k] >= h_sub) {
                k_blk = k;
                break;
            }
        }

        float inv_dp     = 1.0f / fmaxf(dp_sum, 1.0f);
        float wspd_low   = wspd_sum * inv_dp;
        float u1_low     = u1_sum * inv_dp;
        float u2_low     = u2_sum * inv_dp;
        float dth_dz_avg = fmaxf(dth_dz_sum * inv_dp, 0.001f);
        float N_low      = sqrtf((GRAV / th_v1) * dth_dz_avg);

        // A. Turbulent Orographic Form Drag (TOFD - Beljaars et al. 2004): accumulated onto implicit diagonal r_oro[k]
        float h_tofd = fminf(2.5f * std_val, 1800.0f);
        const float C_tofd = 0.035f;
        const float L_tofd = 20000.0f;
        for (int k = bot; k >= 0; --k) {
            if (z_agl[k] < h_tofd) {
                float depth_fac = 1.0f - z_agl[k] / h_tofd;
                r_oro[k] += C_tofd * (std_val / L_tofd) * (depth_fac * depth_fac) * (wspd[k] / h_tofd);
            } else {
                break;
            }
        }

        // B. Low-Level Mountain Flow Blocking (SOBD - Lott & Miller 1997): combined implicitly with TOFD!
        const float Fr_crit = 0.45f;
        float Fr    = wspd_low / fmaxf(N_low * h_sub, 0.01f);
        float z_blk = h_sub * fmaxf(0.0f, 1.0f - Fr / Fr_crit);

        if (z_blk > 5.0f) {
            const float C_blk = 0.028f;
            for (int k = bot; k >= k_blk; --k) {
                if (z_agl[k] < z_blk) {
                    float depth_factor = sqrtf((z_blk - z_agl[k]) / (z_agl[k] + z0_val));
                    r_oro[k] += C_blk * (std_val / L_GRID_GWD) * depth_factor * (wspd[k] / fmaxf(z_blk, 10.0f));
                }
            }
        }

        // C. Vertically Propagating Mountain Gravity Wave Drag (OGWD - Kim & Arakawa 1995 / ECMWF)
        // Phase 1B Fix: Normalize unit vector by exact covariant vector norm |<v>| (not <|v|>)!
        float vlow_norm2 = u1_low * (g11i * u1_low + g12i * u2_low) + u2_low * (g12i * u1_low + g22i * u2_low);
        float vlow_norm  = sqrtf(fmaxf(vlow_norm2, 0.0f));
        float h_eff      = fmaxf(h_sub - z_blk, 0.0f);

        if (h_eff > 5.0f && N_low > 1.0e-4f && vlow_norm > 0.5f) {
            float rho_bot = rho_lay[bot];
            const float kappa_gw = 0.048f;
            float tau_base = rho_bot * kappa_gw * (h_eff * h_eff / L_GRID_GWD) * N_low * vlow_norm;
            gwd_tau_sfc = tau_base;

            float inv_vlow = 1.0f / vlow_norm;
            float u1_dir   = u1_low * inv_vlow;
            float u2_dir   = u2_low * inv_vlow;
            float u1_dir_c = g11i * u1_dir + g12i * u2_dir;
            float u2_dir_c = g12i * u1_dir + g22i * u2_dir;

            float tau_prof[NZ + 1];
            for (int k = 0; k <= NZ; ++k) tau_prof[k] = 0.0f;
            for (int k = k_blk; k <= NZ; ++k) tau_prof[k] = tau_base;

            const float Fr_sat    = 0.80f;
            const float lambda_gw = 25000.0f;
            const float k_gw      = 2.0f * PI / lambda_gw;

            float u_proj_prev  = vlow_norm;
            float gwd_acc_prev = 0.0f;
            for (int k = k_blk - 1; k >= 0; --k) {
                float u_proj = ua_old[k] * u1_dir_c + ub_old[k] * u2_dir_c;

                if (u_proj <= 0.1f) {
                    tau_prof[k] = 0.0f;
                } else {
                    float dz  = fmaxf(z_agl[k] - z_agl[k + 1], 10.0f);
                    float dth = fmaxf(theta_v[k] - theta_v[k + 1], 0.0001f);
                    float N_k = sqrtf((GRAV / theta_v[k]) * (dth / dz));
                    float tau_sat = 0.5f * rho_lay[k] * (u_proj * u_proj * u_proj / fmaxf(N_k, 1.0e-4f)) * k_gw * (Fr_sat * Fr_sat);

                    float tau_lim = tau_sat;
                    if (p_mid[k] < 3000.0f && k + 1 < NZ) {
                        float p_ratio  = p_mid[k] / p_mid[k + 1];
                        float diss_exp = (p_mid[k] < 600.0f) ? 0.35f : 0.10f;
                        tau_lim = fminf(tau_sat, tau_prof[k + 1] * powf(p_ratio, diss_exp));
                    }
                    tau_prof[k] = fminf(tau_prof[k + 1], tau_lim);
                }

                float dtau = tau_prof[k + 1] - tau_prof[k];
                if (k == 0 && tau_prof[0] > 1.0e-7f) {
                    dtau += 0.5f * tau_prof[0];
                }
                float gwd_acc_cur = 0.0f;
                if (dtau > 1.0e-7f) {
                    if (u_proj <= 0.1f) {
                        if (k + 1 < NZ && u_proj_prev > 0.1f) {
                            float acc_raw = (GRAV * dtau) / dp_lay[k + 1];
                            float acc_rem = fmaxf(0.00018f - gwd_acc_prev, 0.0f);
                            float gwd_acc = fminf(fminf(acc_raw, acc_rem), fmaxf(u_proj_prev / dt - gwd_acc_prev, 0.0f));
                            if (gwd_acc > 0.0f) {
                                dudt_gw_a[k + 1] -= gwd_acc * u1_dir;
                                dudt_gw_b[k + 1] -= gwd_acc * u2_dir;
                            }
                        }
                        tau_prof[k] = 0.0f;
                    } else {
                        float acc_raw = (GRAV * dtau) / dp_lay[k];
                        float gwd_acc = fminf(fminf(acc_raw, 0.00018f), u_proj / dt);
                        dudt_gw_a[k] -= gwd_acc * u1_dir;
                        dudt_gw_b[k] -= gwd_acc * u2_dir;
                        gwd_acc_cur   = gwd_acc;
                        float dtau_applied = (gwd_acc * dp_lay[k]) / GRAV;
                        tau_prof[k] = fmaxf(tau_prof[k + 1] - dtau_applied, 0.0f);
                    }
                }
                gwd_acc_prev = gwd_acc_cur;
                u_proj_prev  = u_proj;
            }
        }
    }

    // D. Spectral Warner-McIntyre / Alexander-Dunkerton QBO-Capable NOGWD
    // 12 phase-speed bins x 2 exact local metric-orthonormal axes (e1, e2):
    //   - Critical-level Doppler filtering (c_i - U_k crosses zero) drives spontaneous tropical QBO!
    //   - Lindzen/Warner-McIntyre saturation deposits momentum smoothly across 70-1 hPa.
    //   - Strictly momentum-conserving: subtracts only applied stress after acceleration cap.
    {
        // Local orthonormal covariant tangent basis from inverse metric (g11i, g22i, g12i)
        float s1      = sqrtf(fmaxf(g11i, 1.0e-18f));
        float e1a     = 1.0f / s1;
        float det_inv = fmaxf(g22i - (g12i * g12i) / fmaxf(g11i, 1.0e-18f), 1.0e-18f);
        float s2      = sqrtf(det_inv);
        float e2b     = 1.0f / s2;
        float e2a     = -(g12i / fmaxf(g11i, 1.0e-18f)) * e2b;

        // Launch level at mid-tropospheric convective/frontal source (~450 hPa)
        int k_launch = bot;
        for (int k = bot; k >= 2; --k) {
            if (p_mid[k] <= 45000.0f) {
                k_launch = k;
                break;
            }
        }

        float U1_launch = (g11i * ua_old[k_launch] + g12i * ub_old[k_launch]) / s1;
        float U2_launch = ub_old[k_launch] * s2;

        // Latitudinal launch momentum flux profile (Orr et al. 2010 / ECMWF USSP):
        // Tropics (~3.4 mPa for QBO), subtropics (~2.0 mPa), storm-track extratropics (~3.8 mPa)
        float trop_w      = expf(-0.5f * (abs_lat_p / 0.26f) * (abs_lat_p / 0.26f)); // Gaussian |lat| <= 15 deg
        float extratrop_w = fminf(fmaxf((abs_lat_p - 0.4363f) / 0.5236f, 0.0f), 1.0f);
        float F_tot_axis  = 0.0020f + 0.0014f * trop_w + 0.0018f * extratrop_w; // [Pa] per axis (sum of + and -)

        // Each half-spectrum sums to 1.0 -> scale to 0.5 * F_tot_axis per direction (+ and -)
        float F_scale = 0.5f * F_tot_axis;

        float F1[12], F2[12];
        #pragma unroll
        for (int n = 0; n < 12; ++n) {
            float f0 = F_scale * NOGW_W_BIN[n];
            F1[n] = f0;
            F2[n] = f0;
        }

        // Characteristic non-orographic horizontal wavenumber per spectral bin (lambda_h ~ 300 km, bin factor 0.25)
        constexpr float C_SAT_BIN = 0.5f * 0.25f * (2.0f * PI / 300000.0f);

        for (int k = k_launch - 1; k >= 0; --k) {
            float pm = p_mid[k];
            float dz = fmaxf(z_agl[k] - z_agl[k + 1], 10.0f);
            float dth = fmaxf(theta_v[k] - theta_v[k + 1], 0.0002f);
            float N_k = fmaxf(sqrtf((GRAV / theta_v[k]) * (dth / dz)), 1.0e-3f);
            float rho_sat_pref = C_SAT_BIN * rho_lay[k] / N_k;

            float U1_k = (g11i * ua_old[k] + g12i * ub_old[k]) / s1;
            float U2_k = ub_old[k] * s2;

            // Gentle radiative / stratopause lid closure above 15 hPa (prevents 1 hPa reflection)
            float rad_keep = 1.0f;
            if (pm < 1500.0f && k + 1 < NZ) {
                float p_rat    = fminf(fmaxf(pm / p_mid[k + 1], 0.1f), 1.0f);
                float diss_exp = (pm < 600.0f) ? (0.28f + 0.15f * extratrop_w) : (0.06f + 0.06f * extratrop_w);
                rad_keep = powf(p_rat, diss_exp);
            }
            float lid_keep = (k == 0) ? 0.5f : 1.0f;

            float dF1[12], dF2[12];
            float net_dF1 = 0.0f, net_dF2 = 0.0f;

            #pragma unroll
            for (int n = 0; n < 12; ++n) {
                float c_rel = NOGW_C_REL[n];
                float sgn   = (c_rel > 0.0f) ? 1.0f : -1.0f;

                // Axis 1
                float df1 = 0.0f;
                if (F1[n] > 1.0e-9f) {
                    float c_hat = (U1_launch + c_rel) - U1_k;
                    if (sgn * c_hat <= 0.25f) {
                        df1 = F1[n]; // Critical-level absorption
                    } else {
                        float ac = fabsf(c_hat);
                        float f_sat = rho_sat_pref * (ac * ac * ac);
                        float f_new = fminf(F1[n] * rad_keep, f_sat) * lid_keep;
                        df1 = fmaxf(F1[n] - f_new, 0.0f);
                    }
                }
                dF1[n]   = df1;
                net_dF1 += sgn * df1;

                // Axis 2
                float df2 = 0.0f;
                if (F2[n] > 1.0e-9f) {
                    float c_hat = (U2_launch + c_rel) - U2_k;
                    if (sgn * c_hat <= 0.25f) {
                        df2 = F2[n]; // Critical-level absorption
                    } else {
                        float ac = fabsf(c_hat);
                        float f_sat = rho_sat_pref * (ac * ac * ac);
                        float f_new = fminf(F2[n] * rad_keep, f_sat) * lid_keep;
                        df2 = fmaxf(F2[n] - f_new, 0.0f);
                    }
                }
                dF2[n]   = df2;
                net_dF2 += sgn * df2;
            }

            // Convert net stress convergence to acceleration with conservative cap
            float inv_m   = GRAV / dp_lay[k];
            float acc1    = net_dF1 * inv_m;
            float acc2    = net_dF2 * inv_m;
            float acc_mag = sqrtf(acc1 * acc1 + acc2 * acc2);
            float acc_cap = (pm < 600.0f) ? 8.0e-5f : 4.0e-5f;
            float scale   = (acc_mag > acc_cap) ? (acc_cap / acc_mag) : 1.0f;

            acc1 *= scale;
            acc2 *= scale;

            #pragma unroll
            for (int n = 0; n < 12; ++n) {
                F1[n] = fmaxf(F1[n] - scale * dF1[n], 0.0f);
                F2[n] = fmaxf(F2[n] - scale * dF2[n], 0.0f);
            }

            // Project orthonormal accelerations back onto covariant wind components (ua, ub)
            dudt_gw_a[k] += acc1 * e1a + acc2 * e2a;
            dudt_gw_b[k] += acc2 * e2b; // e1b == 0
        }
    }

    // =========================================================================
    // 6. IMPLICIT TRIDIAGONAL MOMENTUM SOLVE + POSITIVE-DEFINITE FRICTIONAL HEATING
    // =========================================================================
    float A_diff[NZ], C_diff[NZ];
    for (int k = 0; k < NZ; ++k) {
        A_diff[k] = 0.0f;
        C_diff[k] = 0.0f;
    }
    for (int k = 1; k < NZ; ++k) {
        float rho_int = 0.5f * (rho_lay[k - 1] + rho_lay[k]);
        float dp_mid  = fmaxf(p_mid[k] - p_mid[k - 1], 1.0f);
        float coef_m  = ((GRAV * GRAV * dt) / dp_mid) * (rho_int * rho_int * Km[k]);
        A_diff[k]     = coef_m / dp_lay[k];
        C_diff[k - 1] = coef_m / dp_lay[k - 1];
    }

    // A. MOMENTUM SOLVE (Combined implicit surface drag + Km + TOFD + SOBD + OGWD/NOGWD)
    float B_u[NZ], c_prime[NZ], d_ua_p[NZ], d_ub_p[NZ];
    float Csfc_m = (GRAV * dt / dp_lay[bot]) * rho_sfc * Cd * wspd1;

    for (int k = 0; k < NZ; ++k) {
        B_u[k] = 1.0f + A_diff[k] + C_diff[k] + dt * r_oro[k];
    }
    B_u[bot] += Csfc_m;

    c_prime[0] = C_diff[0] / B_u[0];
    d_ua_p[0]  = (ua_old[0] + dt * dudt_gw_a[0]) / B_u[0];
    d_ub_p[0]  = (ub_old[0] + dt * dudt_gw_b[0]) / B_u[0];

    for (int k = 1; k < NZ; ++k) {
        float denom = B_u[k] - A_diff[k] * c_prime[k - 1];
        c_prime[k]  = C_diff[k] / denom;
        float r_a   = ua_old[k] + dt * dudt_gw_a[k];
        float r_b   = ub_old[k] + dt * dudt_gw_b[k];
        d_ua_p[k]   = (r_a + A_diff[k] * d_ua_p[k - 1]) / denom;
        d_ub_p[k]   = (r_b + A_diff[k] * d_ub_p[k - 1]) / denom;
    }

    float ua_new[NZ], ub_new[NZ];
    ua_new[bot] = d_ua_p[bot];
    ub_new[bot] = d_ub_p[bot];
    for (int k = bot - 1; k >= 0; --k) {
        ua_new[k] = d_ua_p[k] + c_prime[k] * ua_new[k + 1];
        ub_new[k] = d_ub_p[k] + c_prime[k] * ub_new[k + 1];
    }
    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        ua[idx3] = ua_new[k];
        ub[idx3] = ub_new[k];
    }

    // Exact implicit covariant surface wind stress extracted by the PBL momentum solve:
    // tau_sfc^{imp} = rho_sfc * Cd * wspd1 * u_bot^{n+1} (conserves atmosphere <-> ocean/ice momentum)
    if (tau_sfc_a_out != nullptr && tau_sfc_b_out != nullptr) {
        float c_tau_imp = rho_sfc * Cd * wspd1;
        tau_sfc_a_out[idx2] = c_tau_imp * ua_new[bot];
        tau_sfc_b_out[idx2] = c_tau_imp * ub_new[bot];
    }

    // Positive-Definite Frictional Heating (exact discrete KE dissipation -> thermal energy)
    float q_fric[NZ];
    for (int k = 0; k < NZ; ++k) {
        float u1n = ua_new[k], u2n = ub_new[k];
        float v2_new = fmaxf(u1n * (g11i * u1n + g12i * u2n) + u2n * (g12i * u1n + g22i * u2n), 0.0f);

        float du1 = u1n - ua_old[k];
        float du2 = u2n - ub_old[k];
        float dv2_step = fmaxf(du1 * (g11i * du1 + g12i * du2) + du2 * (g12i * du1 + g22i * du2), 0.0f);

        // Orographic TOFD+SOBD dissipation + wave-breaking dissipation (never cools during QBO acceleration)
        float v_dot_agw = u1n * (g11i * dudt_gw_a[k] + g12i * dudt_gw_b[k])
                        + u2n * (g12i * dudt_gw_a[k] + g22i * dudt_gw_b[k]);
        q_fric[k] = dt * r_oro[k] * v2_new + fmaxf(-dt * v_dot_agw, 0.0f) + 0.5f * dv2_step;
    }
    // Surface drag dissipation at k = bot
    {
        float u1b = ua_new[bot], u2b = ub_new[bot];
        float v2_bot = fmaxf(u1b * (g11i * u1b + g12i * u2b) + u2b * (g12i * u1b + g22i * u2b), 0.0f);
        float D_sfc  = rho_sfc * Cd * wspd1 * v2_bot; // [W/m^2]
        q_fric[bot] += (GRAV * dt / dp_lay[bot]) * D_sfc;
    }
    // Interior vertical eddy-viscosity dissipation split 50/50 across adjacent layers
    for (int k = 1; k < NZ; ++k) {
        float rho_int = 0.5f * (rho_lay[k - 1] + rho_lay[k]);
        float dp_mid  = fmaxf(p_mid[k] - p_mid[k - 1], 1.0f);
        float du1     = ua_new[k - 1] - ua_new[k];
        float du2     = ub_new[k - 1] - ub_new[k];
        float dV2     = fmaxf(du1 * (g11i * du1 + g12i * du2) + du2 * (g12i * du1 + g22i * du2), 0.0f);
        float D_visc  = ((rho_int * rho_int * GRAV * Km[k]) / dp_mid) * dV2; // [W/m^2]
        q_fric[k - 1] += 0.5f * (GRAV * dt / dp_lay[k - 1]) * D_visc;
        q_fric[k]     += 0.5f * (GRAV * dt / dp_lay[k])     * D_visc;
    }

    // =========================================================================
    // 7. COUPLED IMPLICIT POTENTIAL TEMPERATURE & MOISTURE SOLVE (POLCHER-BEST)
    // =========================================================================
    float A_th[NZ], C_th[NZ], B_th[NZ];
    float rhs_th[NZ], rhs_q[NZ];
    for (int k = 0; k < NZ; ++k) {
        A_th[k] = 0.0f;
        C_th[k] = 0.0f;
    }
    for (int k = 1; k < NZ; ++k) {
        float rho_int = 0.5f * (rho_lay[k - 1] + rho_lay[k]);
        float dp_mid  = fmaxf(p_mid[k] - p_mid[k - 1], 1.0f);
        float coef_h  = ((GRAV * GRAV * dt) / dp_mid) * (rho_int * rho_int * Kh[k]);
        A_th[k]       = coef_h / dp_lay[k];
        C_th[k - 1]   = coef_h / dp_lay[k - 1];
    }

    for (int k = 0; k < NZ; ++k) {
        B_th[k] = 1.0f + A_th[k] + C_th[k];
        int idx3 = idx3D(k, p, i, j);

        // Thermal counter-gradient divergence + positive-definite frictional heating
        float cg_th_top = 0.0f, cg_th_bot = 0.0f;
        if (gamma_th > 0.0f) {
            if (k > 0   && z_half[k]     < h_pbl) cg_th_top = 0.5f * (rho_lay[k - 1] + rho_lay[k]) * Kh[k]     * gamma_th;
            if (k < bot && z_half[k + 1] < h_pbl) cg_th_bot = 0.5f * (rho_lay[k] + rho_lay[k + 1]) * Kh[k + 1] * gamma_th;
        }
        float dth_fric = fminf(q_fric[k] / (CP * exner_lay[k]), 5.0f);
        rhs_th[k] = theta[idx3] + (GRAV * dt / dp_lay[k]) * (cg_th_bot - cg_th_top) + dth_fric;

        // Moisture counter-gradient divergence
        if (enable_moisture != 0) {
            float cg_q_top = 0.0f, cg_q_bot = 0.0f;
            if (gamma_qv > 0.0f) {
                if (k > 0   && z_half[k]     < h_pbl) cg_q_top = 0.5f * (rho_lay[k - 1] + rho_lay[k]) * Kh[k]     * gamma_qv;
                if (k < bot && z_half[k + 1] < h_pbl) cg_q_bot = 0.5f * (rho_lay[k] + rho_lay[k + 1]) * Kh[k + 1] * gamma_qv;
            }
            rhs_q[k] = fmaxf(qv[idx3], 0.0f) + (GRAV * dt / dp_lay[k]) * (cg_q_bot - cg_q_top);
        } else {
            rhs_q[k] = 0.0f;
        }
    }

    // Downward Thomas elimination k = 0 .. bot - 1 (shared c_prime for both theta and qv!)
    float d_th_p[NZ], d_q_p[NZ];
    c_prime[0] = C_th[0] / B_th[0];
    d_th_p[0]  = rhs_th[0] / B_th[0];
    d_q_p[0]   = rhs_q[0]  / B_th[0];

    for (int k = 1; k < bot; ++k) {
        float denom = B_th[k] - A_th[k] * c_prime[k - 1];
        c_prime[k]  = C_th[k] / denom;
        d_th_p[k]   = (rhs_th[k] + A_th[k] * d_th_p[k - 1]) / denom;
        d_q_p[k]    = (rhs_q[k]  + A_th[k] * d_q_p[k - 1])  / denom;
    }

    // Exact Polcher-Best Richtmyer-Morton atmospheric coupling relation at k = bot:
    //   theta_bot^{n+1} = a_th + b_th * (H_sfc / (CP * exn_sfc))
    //   qv_bot^{n+1}    = a_q  + b_q  * E_sfc
    float denom_bot = 1.0f + A_th[bot] * (1.0f - c_prime[bot - 1]);
    float a_th      = (rhs_th[bot] + A_th[bot] * d_th_p[bot - 1]) / denom_bot;
    float b_th      = (GRAV * dt / dp_lay[bot]) / denom_bot;
    float a_q       = (rhs_q[bot]  + A_th[bot] * d_q_p[bot - 1])  / denom_bot;
    float b_q       = b_th;

    float H_sfc = 0.0f, E_sfc = 0.0f;
    if (coupled_lsm) {
        // Solve exact coupled implicit Skin + Snow + 4-Layer Soil + Hydrology + Ocean/Ice balance
        float T_air_bot = th_bot * exner_lay[bot];
        solve_lsm_surface_coupled(
            idx2, idx_bot, ps_val, p_mid[bot], exner_lay[bot], exn_sfc, rho_sfc, T_air_bot, q_bot, sim,
            a_th, b_th, a_q, b_q,
            lat, h_topo, landmask, soil_type, albedo, swdown, lwdown, precip_step,
            tsurf, tsoil, smoist, snow_water, qsurf, hfx_out, qfx_out, ghfx_out, ice_fraction,
            dt, day_of_year, enable_moisture, couple_ocean, enable_aerosol,
            aero_dust, aero_bc, fveg, lai, ocean_mask, f_woody, snow_step,
            snow_rho, snow_albedo, snow_t, snow_liq, w_can, runoff_cum,
            q_net_ice_out, evap_ocn_out,
            H_sfc, E_sfc,
            alb_bare_in, snoalb_in, t_deep_in
        );
    } else {
        // Standalone uncoupled PBL mode (prescribed tsurf, qsurf): exact implicit Dirichlet flux
        float G_a = rho_sfc * Ch * wspd1;
        H_sfc = ((CP * G_a) / (1.0f + G_a * b_th)) * (t_sfc - a_th * exn_sfc);
        if (enable_moisture != 0) {
            float E_min = (b_q > 1.0e-12f) ? (-a_q / b_q) : -1.0e3f;
            E_sfc = fmaxf((G_a / (1.0f + G_a * b_q)) * (q_sfc - a_q), E_min);
        }
        if (hfx_out) hfx_out[idx2] = H_sfc;
        if (qfx_out) qfx_out[idx2] = E_sfc;
    }

    // Back-substitution k = bot .. 0 (EXACTLY conservative with H_sfc and E_sfc!)
    float th_bot_new = a_th + b_th * (H_sfc / (CP * exn_sfc));
    theta[idx_bot]   = th_bot_new;
    for (int k = bot - 1; k >= 0; --k) {
        theta[idx3D(k, p, i, j)] = d_th_p[k] + c_prime[k] * theta[idx3D(k + 1, p, i, j)];
    }

    if (enable_moisture != 0) {
        float q_bot_new = fmaxf(a_q + b_q * E_sfc, 0.0f);
        qv[idx_bot]     = q_bot_new;
        for (int k = bot - 1; k >= 0; --k) {
            qv[idx3D(k, p, i, j)] = fmaxf(d_q_p[k] + c_prime[k] * qv[idx3D(k + 1, p, i, j)], 0.0f);
        }
    }

    if (hpbl_out)    hpbl_out[idx2]    = h_pbl;
    if (ustar_out)   ustar_out[idx2]   = ustar;
    if (gwd_tau_out) gwd_tau_out[idx2] = gwd_tau_sfc;
}

// =============================================================================
// 1. Unified Coupled Implicit Surface-LSM-PBL-GWD Production Kernel (Phase 1B)
// =============================================================================
extern "C" __global__ void pbl_lsm_coupled_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ h_topo,
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ landmask,
    const int*   __restrict__ soil_type,
    float* __restrict__ albedo,
    const float* __restrict__ z0_in,
    const float* __restrict__ h_std_in,
    const float* __restrict__ swdown,
    const float* __restrict__ lwdown,
    const float* __restrict__ precip_step,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const hydro_t* __restrict__ qc,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float* __restrict__ tsurf,
    float* __restrict__ tsoil,
    float* __restrict__ smoist,
    float* __restrict__ snow_water,
    float* __restrict__ qsurf,
    float* __restrict__ hpbl_out,
    float* __restrict__ hfx_out,
    float* __restrict__ qfx_out,
    float* __restrict__ ghfx_out,
    float* __restrict__ ustar_out,
    float* __restrict__ gwd_tau_out,
    float* __restrict__ ice_fraction,
    float dt,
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
    float* __restrict__ w_can,
    float* __restrict__ runoff_cum,
    float* __restrict__ tau_sfc_a_out,
    float* __restrict__ tau_sfc_b_out,
    float* __restrict__ q_net_ice_out,
    float* __restrict__ evap_ocn_out,
    const float* __restrict__ alb_bare_in,
    const float* __restrict__ snoalb_in,
    const float* __restrict__ t_deep_in
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    compute_pbl_lsm_gwd_column(
        i, j, p,
        lat, ps, phis, landmask, z0_in, h_std_in, tsurf, qsurf,
        phi, temp, qc, g11_inv, g22_inv, g12_inv, A_half, B_half,
        theta, qv, ua, ub, hpbl_out, hfx_out, qfx_out, ustar_out, gwd_tau_out,
        ice_fraction, dt, enable_moisture,
        true,
        h_topo, soil_type, albedo, swdown, lwdown, precip_step,
        tsoil, smoist, snow_water, ghfx_out, day_of_year, couple_ocean, enable_aerosol,
        aero_dust, aero_bc, fveg, lai, ocean_mask, f_woody, snow_step,
        snow_rho, snow_albedo, snow_t, snow_liq, w_can, runoff_cum,
        tau_sfc_a_out, tau_sfc_b_out, q_net_ice_out, evap_ocn_out,
        alb_bare_in, snoalb_in, t_deep_in
    );
}

// =============================================================================
// 2. Backwards-Compatible Standalone PBL Kernel (28 arguments)
// =============================================================================
extern "C" __global__ void pbl_nonlocal_diff_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_in,
    const float* __restrict__ h_std_in,
    float* __restrict__ tsurf,
    float* __restrict__ qsurf,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const hydro_t* __restrict__ qc,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float* __restrict__ hpbl_out,
    float* __restrict__ hfx_out,
    float* __restrict__ qfx_out,
    float* __restrict__ ustar_out,
    float* __restrict__ gwd_tau_out,
    float* __restrict__ ice_fraction,
    float dt,
    int enable_moisture
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    compute_pbl_lsm_gwd_column(
        i, j, p,
        lat, ps, phis, landmask, z0_in, h_std_in, tsurf, qsurf,
        phi, temp, qc, g11_inv, g22_inv, g12_inv, A_half, B_half,
        theta, qv, ua, ub, hpbl_out, hfx_out, qfx_out, ustar_out, gwd_tau_out,
        ice_fraction, dt, enable_moisture,
        false,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0.0f, 0, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr
    );
}

// =============================================================================
// 3. Backwards-Compatible Legacy Kernel (24 arguments)
// =============================================================================
extern "C" __global__ void pbl_legacy_diff_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ landmask,
    const float* __restrict__ z0_in,
    float* __restrict__ tsurf,
    float* __restrict__ qsurf,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float* __restrict__ hpbl_out,
    float* __restrict__ hfx_out,
    float* __restrict__ qfx_out,
    float* __restrict__ ustar_out,
    float dt,
    int enable_moisture
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    compute_pbl_lsm_gwd_column(
        i, j, p,
        lat, ps, phis, landmask, z0_in, nullptr, tsurf, qsurf,
        phi, temp, nullptr, g11_inv, g22_inv, g12_inv, A_half, B_half,
        theta, qv, ua, ub, hpbl_out, hfx_out, qfx_out, ustar_out, nullptr,
        nullptr, dt, enable_moisture,
        false,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, 0.0f, 0, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr
    );
}
