// src/phys/phys_cumulus.cu - Operational Tiedtke-Style Bulk Mass-Flux Cumulus Convection
// Phase 1C Upgrades:
// 1. Sub-cloud BL mass-flux continuity: M_u & M_d taper linearly to 0 at surface (fixes single-layer k_lcl extraction).
// 2. True saturated entraining MSE downdraft plume from LFS with proper sign F_d_qv = M_d*(q_d - q_env) > 0.
// 3. Physical cap P_tot <= sum(M_u * dq_cond), local anvil detrainment subtraction (no BL moisture drain),
//    and explicit flux CFL limiter (cfl <= 0.45) on flux_th and flux_qv.
// 4. Persistent freezing latent heat update to updraft h_u, mixed-phase qsat below 0 C, and CIN check.
// 5. Grant (2001) shallow convection includes qfx virtual moisture buoyancy.
// 6. Scale-aware gray-zone tau_adj tapering (weaker/slower parameterization at finer C256/C320 grids).

#include "common.cuh"

constexpr float LS_ICE = 2.834e6f; // Latent heat of sublimation/deposition (J/kg)
constexpr float LF_CU  = 3.34e5f;  // Latent heat of fusion (J/kg)

// Pure liquid saturation specific humidity (used for warm BL/LCL diagnostics)
__device__ inline float calc_qsat_cu(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

// Mixed-phase saturation specific humidity (smooth liquid->ice across 0..-38 C) + L_eff & dqsat/dT
__device__ inline float calc_qsat_mixed_cu(float T, float p, float& L_eff_out, float& dqsat_dT_out) {
    float Tc   = fminf(fmaxf(T - 273.15f, -85.0f), 50.0f);
    float es_w = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    float es_i = 611.2f * expf((22.514f * fminf(Tc, 0.0f)) / (fminf(Tc, 0.0f) + 273.48f));
    float f_i  = fminf(fmaxf((273.15f - T) / 38.0f, 0.0f), 1.0f);
    float es   = fminf((1.0f - f_i) * es_w + f_i * es_i, 0.5f * p);
    float qsat = (0.622f * es) / (p - 0.378f * es);
    L_eff_out  = (1.0f - f_i) * LV + f_i * LS_ICE;
    // Clausius-Clapeyron analytical slope (strictly positive & smooth across 0..-38 C)
    float T_s  = fmaxf(T, 170.0f);
    dqsat_dT_out = qsat * L_eff_out / (RV * T_s * T_s);
    return qsat;
}

__device__ inline float calc_dqsat_dT_cu(float T, float p) {
    float L_tmp, dq_tmp;
    calc_qsat_mixed_cu(T, p, L_tmp, dq_tmp);
    return dq_tmp;
}

// =============================================================================
// OPERATIONAL TIEDTKE-STYLE BULK MASS-FLUX CUMULUS KERNEL
// =============================================================================
extern "C" __global__ void cumulus_tiedtke_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phi,
    const float* __restrict__ phis,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ landmask,
    const float* __restrict__ hfx,
    const float* __restrict__ qfx,
    float* __restrict__ theta,
    float* __restrict__ qv,
    hydro_t* __restrict__ qc,
    hydro_t* __restrict__ qi,
    float* __restrict__ rain_cv,
    float dt_cu,
    float* __restrict__ ua,
    float* __restrict__ ub
) {
    (void)phis; (void)landmask;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    // Local column storage (NZ = 90 levels)
    float p_mid[NZ], dp_lay[NZ], dm_lay[NZ], exner[NZ], T_env[NZ], rho_env[NZ];
    float qv_env[NZ], th_env[NZ], h_env[NZ], h_sat_env[NZ], qsat_env[NZ], dqsat_env[NZ], L_env[NZ];
    float tpw_col = 0.0f;

    // 1. Column Thermodynamic Setup (mixed-phase saturation below 0 C)
    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        p_mid[k]    = 0.5f * (p_top + p_bot);
        dp_lay[k]   = fmaxf(p_bot - p_top, 1.0f);
        dm_lay[k]   = dp_lay[k] / GRAV; // kg/m2

        exner[k]  = powf(p_mid[k] / P_REF, KAPPA);
        th_env[k] = theta[idx3];
        T_env[k]  = th_env[k] * exner[k];
        qv_env[k] = fmaxf(qv[idx3], 0.0f);

        tpw_col += qv_env[k] * dm_lay[k];

        float Tv_k = T_env[k] * (1.0f + 0.608f * qv_env[k]);
        rho_env[k] = p_mid[k] / (RD * Tv_k);

        float phi_k = phi[idx3];
        float s_k   = CP * T_env[k] + phi_k;
        float L_k, dq_k;
        float qs_k  = calc_qsat_mixed_cu(T_env[k], p_mid[k], L_k, dq_k);
        qsat_env[k]  = qs_k;
        dqsat_env[k] = dq_k;
        L_env[k]     = L_k;
        h_env[k]     = s_k + LV * qv_env[k];
        h_sat_env[k] = s_k + LV * qs_k;
    }

    // 2. Sub-Cloud Mixed Layer MUCAPE Source Parcel (lowest 150 hPa)
    int k_src = NZ - 1;
    float h_max = h_env[NZ - 1];
    for (int k = NZ - 2; k >= 50; --k) {
        if (p_mid[NZ - 1] - p_mid[k] > 15000.0f) break;
        if (h_env[k] > h_max) {
            h_max = h_env[k];
            k_src = k;
        }
    }
    float th_p   = th_env[k_src] + ((k_src == NZ - 1) ? 0.5f : 0.25f);
    float q_p    = qv_env[k_src];
    float qs_sfc = qsat_env[k_src];
    if (T_env[k_src] < 263.15f || q_p < 0.0012f) return;
    if (q_p < 0.45f * qs_sfc) return;

    // 3. Step 1: Search for Lifting Condensation Level (LCL)
    int k_lcl = -1;
    for (int k = k_src - 1; k >= 25; --k) {
        if (p_mid[k_src] - p_mid[k] > 22000.0f) break;
        float T_dry = th_p * exner[k];
        float L_tmp, dq_tmp;
        float qs_dry = calc_qsat_mixed_cu(T_dry, p_mid[k], L_tmp, dq_tmp);
        if (q_p >= qs_dry) {
            k_lcl = k;
            break;
        }
    }
    if (k_lcl < 0) return;

    // 4. Step 2: Moist Entraining Updraft Ascent above LCL (with persistent freezing h_u & CIN check)
    float h_u     = CP * (th_p * exner[k_lcl]) + phi[idx3D(k_lcl, p, i, j)] + LV * q_p;
    float q_u_tot = q_p;
    float cape    = 0.0f;
    float cin     = 0.0f;
    int   k_top   = k_lcl;
    float f_ice_prev = 0.0f;

    float buoy_col[NZ], th_u_col[NZ], ql_u_col[NZ], qv_u_col[NZ], dq_cond_col[NZ], eps_col[NZ];
    for (int k = 0; k < NZ; ++k) {
        buoy_col[k]    = 0.0f;
        th_u_col[k]    = th_env[k];
        ql_u_col[k]    = 0.0f;
        qv_u_col[k]    = qv_env[k];
        dq_cond_col[k] = 0.0f;
        eps_col[k]     = 4.5e-5f;
    }
    qv_u_col[k_lcl] = q_p;
    th_u_col[k_lcl] = th_p;

    for (int k = k_lcl - 1; k >= 10; --k) {
        float dz       = dp_lay[k] / (rho_env[k] * GRAV);
        float rh_env_k = fminf(fmaxf(qv_env[k] / fmaxf(qsat_env[k], 1.0e-6f), 0.0f), 1.0f);
        float dry_k    = 1.0f - rh_env_k;
        float eps_k    = 4.5e-5f + 9.0e-5f * (dry_k * dry_k);
        eps_col[k]     = eps_k;

        float ent      = eps_k * dz;
        float qv_u_ent = (qv_u_col[k + 1] + ent * qv_env[k]) / (1.0f + ent);
        h_u            = (h_u     + ent * h_env[k])  / (1.0f + ent);
        q_u_tot        = (q_u_tot + ent * qv_env[k]) / (1.0f + ent);

        float dh = h_u - h_sat_env[k];
        float dT_u = dh / (CP + LV * dqsat_env[k]);
        float T_u_k = T_env[k] + dT_u;
        float L_u_k, dq_u_k;
        float qu_k = calc_qsat_mixed_cu(T_u_k, p_mid[k], L_u_k, dq_u_k);
        float ql_k = fmaxf(q_u_tot - qu_k, 0.0f);

        // Phase 1C Fix: Update persistent updraft moist static energy h_u with incremental freezing latent heat
        if (T_u_k < 273.15f && ql_k > 0.0f) {
            float f_ice_u = fminf((273.15f - T_u_k) / 38.0f, 1.0f);
            float df_ice  = fmaxf(f_ice_u - f_ice_prev, 0.0f);
            if (df_ice > 0.0f) {
                float dh_frz = fminf(df_ice * LF_CU * ql_k, 1.8f * CP);
                h_u         += dh_frz;
                f_ice_prev   = f_ice_u;
                dh           = h_u - h_sat_env[k];
                dT_u         = dh / (CP + LV * dqsat_env[k]);
                T_u_k        = T_env[k] + dT_u;
                qu_k         = calc_qsat_mixed_cu(T_u_k, p_mid[k], L_u_k, dq_u_k);
                ql_k         = fmaxf(q_u_tot - qu_k, 0.0f);
            }
        }

        // Partial in-cloud precipitation fallout during ascent
        float frac_fall = fminf(0.00022f * dz, 0.20f);
        q_u_tot       -= frac_fall * ql_k;
        ql_u_col[k]    = (1.0f - frac_fall) * ql_k;
        qv_u_col[k]    = fminf(q_u_tot, qu_k);
        dq_cond_col[k] = fmaxf(qv_u_ent - qv_u_col[k], 0.0f);
        th_u_col[k]    = T_u_k / exner[k];

        float Tv_u   = T_u_k * (1.0f + 0.608f * qv_u_col[k] - fminf(ql_u_col[k], 0.003f));
        float Tv_env = T_env[k] * (1.0f + 0.608f * qv_env[k]);
        float buoy   = GRAV * ((Tv_u - Tv_env) / Tv_env);

        if (buoy > 0.0f) {
            buoy_col[k] = buoy;
            cape       += buoy * dz;
            k_top       = k;
        } else if (cape > 0.0f) {
            break; // Reached Level of Neutral Buoyancy (LNB)
        } else {
            // Track Convective Inhibition (CIN) between LCL and LFC
            cin += (-buoy) * dz;
            if (cin > 150.0f) return; // Strong capping inversion suppresses triggering
        }
    }

    // 5. Regime Classification: Deep vs Shallow Convection
    float cloud_depth_pa = p_mid[k_lcl] - p_mid[k_top];
    bool is_deep    = (cape > 45.0f && cloud_depth_pa > 15000.0f && tpw_col > 6.5f);
    bool is_shallow = (!is_deep && cape > 15.0f && cloud_depth_pa > 3000.0f);
    if (!is_deep && !is_shallow) return;

    // 6. Cloud-Base Mass Flux Closure (M_u,base)
    float M_u_base = 0.0f;
    if (is_deep) {
        // Phase 1C Fix: Scale-aware gray-zone relaxation (C160: 2000 s, C256: 2300 s, C320: 2500 s)
        // As grid spacing refines toward the gray zone, resolved ascent carries more vertical mass flux.
        const float tau_adj = 2000.0f * (1.0f + 0.25f * fmaxf((static_cast<float>(N_CUBE) - 160.0f) / 160.0f, 0.0f));
        M_u_base = fminf(fmaxf((rho_env[k_lcl] * cape) / (tau_adj * GRAV * 3.80f), 0.002f), 0.11f);
    } else {
        // Phase 1C Fix: Grant (2001) shallow closure includes BOTH sensible (hfx) & moisture (qfx) buoyancy!
        float hfx_val  = (hfx != nullptr) ? hfx[idx2] : 0.0f;
        float qfx_val  = (qfx != nullptr) ? qfx[idx2] : 0.0f;
        float rho_bot  = rho_env[NZ - 1];
        float T_bot    = T_env[NZ - 1];
        float wthv_sfc = (hfx_val / (rho_bot * CP)) + 0.608f * T_bot * (qfx_val / rho_bot);
        if (wthv_sfc < 0.002f) return; // Requires positive virtual buoyancy flux (~2.4 W/m^2 equiv)
        float w_star   = cbrtf(fmaxf((GRAV / T_bot) * wthv_sfc * 1000.0f, 0.0f));
        M_u_base = fminf(fmaxf(0.014f * rho_env[k_lcl] * fmaxf(w_star, 0.15f), 0.0005f), 0.018f);
    }

    // 7. Updraft Mass Flux Profile M_u(k) & Physically Capped Precipitation Conversion
    float M_u[NZ];
    for (int k = 0; k < NZ; ++k) M_u[k] = 0.0f;

    M_u[k_lcl] = M_u_base;
    for (int k = k_lcl - 1; k >= k_top; --k) {
        float dz = dp_lay[k] / (rho_env[k] * GRAV);
        float det_rate;
        if (is_deep) {
            det_rate = (k == k_top) ? 0.0012f : ((k < k_top + 3) ? 0.00045f : 0.000085f);
        } else {
            det_rate = (k == k_top) ? 0.0018f : 0.00065f;
        }
        M_u[k] = M_u[k + 1] * expf((eps_col[k] - det_rate) * dz);
    }

    // Compute exact total updraft condensation rate c_wt_sum = sum(M_u * dq_cond)
    float c_wt[NZ];
    float c_wt_sum = 0.0f;
    for (int k = 0; k < NZ; ++k) c_wt[k] = 0.0f;
    for (int k = k_lcl - 1; k >= k_top; --k) {
        float w_c = M_u[k] * dq_cond_col[k];
        c_wt[k]   = w_c;
        c_wt_sum += w_c;
    }

    float c0 = is_deep ? 6.5e-4f : 0.0f;
    float P_tot = 0.0f;
    for (int k = k_lcl; k >= k_top; --k) {
        if (ql_u_col[k] > 0.0001f) {
            float dz = dp_lay[k] / (rho_env[k] * GRAV);
            P_tot += c0 * M_u[k] * ql_u_col[k] * dz;
        }
    }
    // Phase 1C Fix: Strictly cap precipitation rate by actual updraft condensation supply!
    P_tot = fminf(P_tot, c_wt_sum);

    float C_lay[NZ];
    for (int k = 0; k < NZ; ++k) C_lay[k] = 0.0f;
    if (P_tot > 0.0f && c_wt_sum > 1.0e-12f) {
        float scale_c = P_tot / c_wt_sum;
        for (int k = k_top; k < k_lcl; ++k) C_lay[k] = c_wt[k] * scale_c;
    }

    // 8. True Saturated Entraining Convective Downdraft Plume from LFS (Deep Convection Only)
    float rh_subcloud = fminf(fmaxf(q_p / fmaxf(qs_sfc, 1.0e-6f), 0.05f), 1.0f);
    float rh_mid_sum = 0.0f, dm_mid_sum = 0.0f;
    for (int k = k_top; k <= k_lcl; ++k) {
        if (p_mid[k] >= 0.55f * ps_val && p_mid[k] <= 0.85f * ps_val) {
            float rh_k = fminf(fmaxf(qv_env[k] / fmaxf(qsat_env[k], 1.0e-6f), 0.05f), 1.0f);
            rh_mid_sum += rh_k * dm_lay[k];
            dm_mid_sum += dm_lay[k];
        }
    }
    float rh_evap   = (dm_mid_sum > 1.0f) ? fminf(rh_subcloud, rh_mid_sum / dm_mid_sum) : rh_subcloud;
    float evap_frac = fminf((rh_evap < 0.65f) ? (0.10f + 0.35f * (0.65f - rh_evap) / 0.35f) : 0.10f, 0.45f);
    float evap_dd   = is_deep ? (evap_frac * P_tot) : 0.0f;
    float sfc_rain_mm = fmaxf(P_tot - evap_dd, 0.0f) * dt_cu;

    int k_dd_orig = (k_lcl > 3) ? (k_lcl - 3) : k_lcl;
    if (is_deep && k_lcl - k_top >= 6) {
        int k_mid_hi = k_top + 2;
        int k_mid_lo = k_lcl - 2;
        int k_best   = (k_mid_hi + k_mid_lo) / 2;
        float h_min  = 1.0e30f;
        for (int k = k_mid_hi; k <= k_mid_lo; ++k) {
            if (p_mid[k] >= 0.55f * ps_val && p_mid[k] <= 0.85f * ps_val) {
                if (h_env[k] < h_min) {
                    h_min  = h_env[k];
                    k_best = k;
                }
            }
        }
        k_dd_orig = k_best;
    }

    float dm_dd_sum = 0.0f;
    for (int k = k_dd_orig; k < NZ; ++k) dm_dd_sum += dm_lay[k];

    // Integrate subsaturated (90% RH) entraining downdraft MSE plume downward from LFS (k_dd_orig -> NZ-1)
    // Solves exact enthalpy-consistent (T_d, q_d) without hard -6 K pre-clamping that broke MSE conservation.
    float th_d[NZ], q_d[NZ];
    for (int k = 0; k < NZ; ++k) {
        th_d[k] = th_env[k];
        q_d[k]  = qv_env[k];
    }
    if (is_deep) {
        float h_d = h_env[k_dd_orig];
        for (int k = k_dd_orig; k < NZ; ++k) {
            if (k > k_dd_orig) {
                float dz    = dp_lay[k] / (rho_env[k] * GRAV);
                float ent_d = 1.5e-4f * dz;
                h_d = (h_d + ent_d * h_env[k]) / (1.0f + ent_d);
            }
            float phi_k    = phi[idx3D(k, p, i, j)];
            float h_env_90 = CP * T_env[k] + phi_k + 0.90f * LV * qsat_env[k];
            float T_d_k    = fminf(fmaxf(T_env[k] + (h_d - h_env_90) / (CP + 0.90f * LV * dqsat_env[k]), 180.0f), 330.0f);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                float L_tmp, dqs_d;
                float qs_d  = calc_qsat_mixed_cu(T_d_k, p_mid[k], L_tmp, dqs_d);
                float res_d = CP * T_d_k + phi_k + 0.90f * LV * qs_d - h_d;
                T_d_k = fminf(fmaxf(T_d_k - res_d / (CP + 0.90f * LV * dqs_d), 180.0f), 330.0f);
            }
            float L_tmp, dq_tmp;
            float qs_d_fin = calc_qsat_mixed_cu(T_d_k, p_mid[k], L_tmp, dq_tmp);
            float q_d_k    = fminf(0.90f * qs_d_fin, qsat_env[k]);
            if (T_d_k > T_env[k]) {
                T_d_k = T_env[k];
                q_d_k = fminf(qv_env[k], 0.90f * qsat_env[k]);
            }
            th_d[k] = T_d_k / exner[k];
            q_d[k]  = q_d_k;
        }
    }

    // 9. Strictly Upwind Vertical Convective Interface Fluxes Through Sub-Cloud BL + CFL Limiter
    // Top-to-bottom indexing: interface k sits between layer k-1 (above) and layer k (below).
    // - Updraft (+M_u, upward) + compensating subsidence (-M_u, downward from k-1 -> k):
    //     F_u[k] = M_u_int[k] * (psi_u[k] - psi_env[k - 1])
    // - Downdraft (M_d < 0, downward from k-1 -> k) + compensating ascent (-M_d > 0, upward from k -> k-1):
    //     F_d[k] = M_d_int[k] * (psi_d[k - 1] - psi_env[k])
    float flux_th[NZ + 1];
    float flux_qv[NZ + 1];
    float M_u_int[NZ + 1];
    float M_d_int[NZ + 1];
    for (int k = 0; k <= NZ; ++k) {
        flux_th[k] = 0.0f;
        flux_qv[k] = 0.0f;
        M_u_int[k] = 0.0f;
        M_d_int[k] = 0.0f;
    }

    float M_d_base   = is_deep ? (-0.25f * M_u_base) : 0.0f;
    float p_lcl_half = A_half[k_lcl] + B_half[k_lcl] * ps_val;

    // Precompute CFL-safe interface mass fluxes [k_top + 1 .. NZ - 1]
    for (int k = k_top + 1; k < NZ; ++k) {
        float mu_raw, md_raw;
        if (k <= k_lcl) {
            mu_raw = M_u[k];
            md_raw = (is_deep && k > k_dd_orig) ? M_d_base : 0.0f;
        } else {
            float p_int = A_half[k] + B_half[k] * ps_val;
            float taper = fminf(fmaxf((ps_val - p_int) / fmaxf(ps_val - p_lcl_half, 500.0f), 0.0f), 1.0f);
            mu_raw = M_u_base * taper;
            md_raw = (is_deep && k > k_dd_orig) ? (M_d_base * taper) : 0.0f;
        }
        float dm_min = fminf(dm_lay[k - 1], dm_lay[k]);
        float cfl_k  = (mu_raw + fabsf(md_raw)) * dt_cu / fmaxf(dm_min, 1.0f);
        float lim_k  = (cfl_k > 0.40f) ? (0.40f / cfl_k) : 1.0f;
        M_u_int[k]   = lim_k * mu_raw;
        M_d_int[k]   = lim_k * md_raw;
    }

    // Guarantee monotone sub-cloud updraft mass-flux taper (M_u_int[k] >= M_u_int[k+1]) after CFL limiting
    for (int k = k_lcl + 1; k < NZ; ++k) {
        M_u_int[k] = fminf(M_u_int[k], M_u_int[k - 1]);
    }

    // Exact upward-integrated entraining sub-cloud updraft plume (k = NZ - 1 .. k_lcl + 1)
    // Guarantees monotone, non-oscillatory BL compensating subsidence all the way to the lowest layer.
    for (int k = NZ - 1; k > k_lcl; --k) {
        float m_below = M_u_int[k + 1];
        float m_top   = M_u_int[k];
        float dm_ent  = fmaxf(m_top - m_below, 0.0f);
        if (m_top > 1.0e-12f && k < NZ - 1) {
            th_u_col[k] = (m_below * th_u_col[k + 1] + dm_ent * th_env[k]) / m_top;
            qv_u_col[k] = (m_below * qv_u_col[k + 1] + dm_ent * qv_env[k]) / m_top;
        } else {
            th_u_col[k] = th_env[k];
            qv_u_col[k] = qv_env[k];
        }
    }

    // Internal interfaces [k_top + 1 .. NZ - 1]: strictly zero flux at k_top and surface (NZ)
    for (int k = k_top + 1; k < NZ; ++k) {
        float M_u_k  = M_u_int[k];
        float M_d_k  = M_d_int[k];
        float F_u_th = M_u_k * (th_u_col[k] - th_env[k - 1]);
        float F_u_qv = M_u_k * (qv_u_col[k] - qv_env[k - 1]);
        float F_d_th = (M_d_k < 0.0f) ? (M_d_k * (th_d[k - 1] - th_env[k])) : 0.0f;
        float F_d_qv = (M_d_k < 0.0f) ? (M_d_k * (q_d[k - 1]  - qv_env[k])) : 0.0f;

        float exn_int = 0.5f * (exner[k - 1] + exner[k]);
        flux_th[k] = (F_u_th + F_d_th) * exn_int;
        flux_qv[k] = (F_u_qv + F_d_qv);
    }

    // 10. Precompute Capped Anvil Detrainment across Top 3 Cloud Layers (k_top .. k_top+2)
    float det_kg[3] = { 0.0f, 0.0f, 0.0f };
    bool  det_is_ice[3] = { false, false, false };
    float detrain_mass_col = 0.0f;
    float detrain_ice_mass_col = 0.0f;
    if (k_top >= 2 && k_top < k_lcl) {
        for (int m = 0; m < 3; ++m) {
            int kd = k_top + m;
            if (kd >= k_lcl || kd >= NZ - 1) break;
            bool is_ice_d = (T_env[kd] < 268.15f && qi != nullptr);
            if (!is_ice_d && qc == nullptr) continue;
            float M_det    = (m == 0) ? M_u[kd + 1] : fmaxf(M_u[kd + 1] - M_u[kd], 0.0f);
            float ql_avail = fmaxf(ql_u_col[kd], (kd + 1 < NZ) ? 0.5f * ql_u_col[kd + 1] : 0.0f);
            float dm_d     = dm_lay[kd];
            float dq_d     = fminf((0.30f * M_det * ql_avail * dt_cu) / dm_d, 0.00030f);
            det_kg[m]      = dq_d;
            det_is_ice[m]  = is_ice_d;
            detrain_mass_col += dq_d * dm_d;
            if (is_ice_d) detrain_ice_mass_col += dq_d * dm_d;
        }
    }

    // Cap total moisture sink (precip + anvil detrainment) against total condensation budget if needed
    float max_cond_mm = c_wt_sum * dt_cu;
    if (is_deep && (P_tot * dt_cu + detrain_mass_col) > max_cond_mm && max_cond_mm > 1.0e-9f) {
        float avail_det = fmaxf(max_cond_mm - P_tot * dt_cu, 0.0f);
        if (detrain_mass_col > avail_det) {
            float det_sc = avail_det / fmaxf(detrain_mass_col, 1.0e-12f);
            detrain_mass_col     *= det_sc;
            detrain_ice_mass_col *= det_sc;
            for (int m = 0; m < 3; ++m) det_kg[m] *= det_sc;
        }
    }

    // Phase 1C Fix: Subtract anvil detrainment LOCALLY at the anvil/condensation layers
    // rather than multiplicatively draining the warm boundary layer!
    float det_sink_lay[NZ];
    for (int k = 0; k < NZ; ++k) det_sink_lay[k] = 0.0f;
    if (detrain_mass_col > 1.0e-12f) {
        float rem_det_mm = 0.0f;
        for (int m = 0; m < 3; ++m) {
            if (det_kg[m] <= 0.0f) continue;
            int kd = k_top + m;
            float q_avail_loc = fmaxf(qv_env[kd] + (flux_qv[kd + 1] - flux_qv[kd]) * (dt_cu / dm_lay[kd]), 0.0f);
            float take_loc    = fminf(det_kg[m], 0.50f * q_avail_loc);
            det_sink_lay[kd] += take_loc;
            rem_det_mm       += fmaxf(det_kg[m] - take_loc, 0.0f) * dm_lay[kd];
        }
        // Any anvil detrainment exceeding local upper-tropospheric vapor is drawn from in-cloud condensation levels
        if (rem_det_mm > 1.0e-12f && c_wt_sum > 1.0e-12f) {
            float sc_rem = rem_det_mm / (c_wt_sum * dt_cu);
            for (int k = k_top; k < k_lcl; ++k) {
                det_sink_lay[k] += (c_wt[k] * dt_cu * sc_rem) / dm_lay[k];
            }
        }
    }

    // Compute conservative moisture update with wet-bulb subsaturation cap on rain evaporation
    float qv_tent[NZ];
    float dqv_dd_lay[NZ];
    float qv_col_before = 0.0f;
    float qv_col_tent   = 0.0f;
    float actual_evap_mm = 0.0f;

    for (int k = 0; k < NZ; ++k) dqv_dd_lay[k] = 0.0f;

    for (int k = k_top; k < NZ; ++k) {
        float dm         = dm_lay[k];
        float dqv_eddy   = (flux_qv[k + 1] - flux_qv[k]) * (dt_cu / dm);
        float dqv_precip = -(C_lay[k] * dt_cu / dm);
        float q_pre_evap = fmaxf(qv_env[k] + dqv_eddy + dqv_precip - det_sink_lay[k], 0.0f);
        float dqv_dd     = 0.0f;
        if (is_deep && k >= k_dd_orig && dm_dd_sum > 1.0f && evap_dd > 0.0f) {
            float dqv_dd_want = (evap_dd * dt_cu) / dm_dd_sum;
            float subsat_cap  = fmaxf((0.95f * qsat_env[k] - q_pre_evap) / (1.0f + (LV / CP) * dqsat_env[k]), 0.0f);
            dqv_dd            = fminf(dqv_dd_want, subsat_cap);
            dqv_dd_lay[k]     = dqv_dd;
            actual_evap_mm   += dqv_dd * dm;
        }
        float q_t        = fmaxf(q_pre_evap + dqv_dd, 0.0f);
        qv_tent[k]       = q_t;
        qv_col_before   += qv_env[k] * dm;
        qv_col_tent     += q_t * dm;
    }

    // Reconcile surface rain with actual subsaturation-capped downdraft evaporation (exact water closure)
    sfc_rain_mm = fmaxf(P_tot * dt_cu - actual_evap_mm, 0.0f);

    float target_col_qv = fmaxf(qv_col_before - sfc_rain_mm - detrain_mass_col, 0.0f);
    float actual_sink   = qv_col_before - target_col_qv;
    float sink_ratio    = 1.0f;
    if (actual_sink < sfc_rain_mm + detrain_mass_col) {
        sink_ratio            = actual_sink / fmaxf(sfc_rain_mm + detrain_mass_col, 1.0e-12f);
        sfc_rain_mm          *= sink_ratio;
        detrain_mass_col     *= sink_ratio;
        detrain_ice_mass_col *= sink_ratio;
        for (int m = 0; m < 3; ++m) det_kg[m] *= sink_ratio;
    }
    // Now qv_scale is ~1.000 (only correcting tiny positivity-floor clipping residuals)
    float qv_scale = (qv_col_tent > 1.0e-9f) ? (target_col_qv / qv_col_tent) : 1.0f;

    float th_new[NZ];
    float dm_col_sum = 0.0f;
    float E_before   = 0.0f;
    float E_after    = 0.0f;

    for (int k = k_top; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float dm = dm_lay[k];

        float dth_eddy   = ((flux_th[k + 1] - flux_th[k]) * (dt_cu / dm)) / exner[k];
        float dth_latent = sink_ratio * (LV / (CP * exner[k])) * (C_lay[k] * dt_cu / dm);
        float dth_dd     = -(LV / (CP * exner[k])) * (sink_ratio * dqv_dd_lay[k]);
        float dth_detrain = 0.0f;
        int m_det = k - k_top;
        if (m_det >= 0 && m_det < 3 && det_kg[m_det] > 0.0f) {
            float L_det = det_is_ice[m_det] ? (LV + LF_CU) : LV;
            dth_detrain = (L_det / (CP * exner[k])) * det_kg[m_det];
        }

        float new_th = th_env[k] + dth_latent + dth_dd + dth_eddy + dth_detrain;
        th_new[k]    = fminf(fmaxf(new_th, th_env[k] - 2.5f), th_env[k] + 2.5f);

        float q_final = qv_tent[k] * qv_scale;
        qv[idx3]      = q_final;

        E_before   += dm * (CP * th_env[k] * exner[k] + LV * qv_env[k]);
        E_after    += dm * (CP * th_new[k] * exner[k] + LV * q_final);
        dm_col_sum += dm;
    }

    // Exact liquid-water-referenced MSE conservation correction: E_after - E_before == +LF * detrain_ice_mass
    float target_dE = (detrain_ice_mass_col > 0.0f) ? (LF_CU * detrain_ice_mass_col) : 0.0f;
    float dE_err    = (E_after - E_before) - target_dE;
    float dT_fix    = -dE_err / (CP * fmaxf(dm_col_sum, 1.0f));
    for (int k = k_top; k < NZ; ++k) {
        theta[idx3D(k, p, i, j)] = th_new[k] + dT_fix / exner[k];
    }

    // 11. Upper-Level Anvil Condensate Detrainment
    for (int m = 0; m < 3; ++m) {
        if (det_kg[m] > 0.0f) {
            int idx3_d = idx3D(k_top + m, p, i, j);
            if (det_is_ice[m]) {
                st_hydro(qi, idx3_d, ld_hydro(qi, idx3_d) + det_kg[m]);
            } else {
                st_hydro(qc, idx3_d, ld_hydro(qc, idx3_d) + det_kg[m]);
            }
        }
    }

    // 12. Accumulate Surface Convective Precipitation (mm = kg/m2)
    if (rain_cv != nullptr) {
        rain_cv[idx2] += sfc_rain_mm;
    }

    // 13. Strictly Momentum-Conserving Upwind Convective Momentum Transport (Gregory-Kershaw 1997)
    if (ua != nullptr && ub != nullptr && k_top < k_lcl) {
        float ua_env[NZ], ub_env[NZ];
        for (int k = k_top; k < NZ; ++k) {
            int idx3 = idx3D(k, p, i, j);
            ua_env[k] = ua[idx3];
            ub_env[k] = ub[idx3];
        }

        float ua_base = 0.0f, ub_base = 0.0f, dm_sub_m = 0.0f;
        for (int k = k_lcl; k < NZ; ++k) {
            ua_base  += ua_env[k] * dm_lay[k];
            ub_base  += ub_env[k] * dm_lay[k];
            dm_sub_m += dm_lay[k];
        }
        float inv_sub_m = 1.0f / fmaxf(dm_sub_m, 1.0f);
        ua_base *= inv_sub_m;
        ub_base *= inv_sub_m;

        float ua_u[NZ], ub_u[NZ];
        // Upward-integrated entraining sub-cloud momentum plume (k = NZ-1 .. k_lcl+1)
        for (int k = NZ - 1; k > k_lcl; --k) {
            float m_below = M_u_int[k + 1];
            float m_top   = M_u_int[k];
            float dm_ent  = fmaxf(m_top - m_below, 0.0f);
            if (m_top > 1.0e-12f && k < NZ - 1) {
                ua_u[k] = (m_below * ua_u[k + 1] + dm_ent * ua_env[k]) / m_top;
                ub_u[k] = (m_below * ub_u[k + 1] + dm_ent * ub_env[k]) / m_top;
            } else {
                ua_u[k] = ua_env[k];
                ub_u[k] = ub_env[k];
            }
        }
        ua_u[k_lcl] = ua_base;
        ub_u[k_lcl] = ub_base;
        const float c_pg = is_deep ? 0.70f : 0.50f;
        for (int k = k_lcl - 1; k >= k_top; --k) {
            float dz  = dp_lay[k] / (rho_env[k] * GRAV);
            float ent = eps_col[k] * dz;
            ua_u[k] = (ua_u[k + 1] + ent * ua_env[k] + c_pg * (ua_env[k] - ua_env[k + 1])) / (1.0f + ent);
            ub_u[k] = (ub_u[k + 1] + ent * ub_env[k] + c_pg * (ub_env[k] - ub_env[k + 1])) / (1.0f + ent);
        }

        float ua_d[NZ], ub_d[NZ];
        for (int k = k_top; k < NZ; ++k) {
            ua_d[k] = ua_env[k];
            ub_d[k] = ub_env[k];
        }
        if (is_deep) {
            ua_d[k_dd_orig] = ua_env[k_dd_orig];
            ub_d[k_dd_orig] = ub_env[k_dd_orig];
            for (int k = k_dd_orig + 1; k < NZ; ++k) {
                float dz  = dp_lay[k] / (rho_env[k] * GRAV);
                float ent = 1.0e-4f * dz;
                ua_d[k] = (ua_d[k - 1] + ent * ua_env[k]) / (1.0f + ent);
                ub_d[k] = (ub_d[k - 1] + ent * ub_env[k]) / (1.0f + ent);
            }
        }

        float flux_ua[NZ + 1], flux_ub[NZ + 1];
        for (int k = k_top; k <= NZ; ++k) {
            flux_ua[k] = 0.0f;
            flux_ub[k] = 0.0f;
        }
        for (int k = k_top + 1; k < NZ; ++k) {
            float M_u_k = M_u_int[k];
            float M_d_k = M_d_int[k];
            float F_u_a = M_u_k * (ua_u[k] - ua_env[k - 1]);
            float F_u_b = M_u_k * (ub_u[k] - ub_env[k - 1]);
            float F_d_a = (M_d_k < 0.0f) ? (M_d_k * (ua_d[k - 1] - ua_env[k])) : 0.0f;
            float F_d_b = (M_d_k < 0.0f) ? (M_d_k * (ub_d[k - 1] - ub_env[k])) : 0.0f;
            flux_ua[k] = F_u_a + F_d_a;
            flux_ub[k] = F_u_b + F_d_b;
        }

        for (int k = k_top; k < NZ; ++k) {
            int idx3 = idx3D(k, p, i, j);
            float inv_dm = dt_cu / dm_lay[k];
            ua[idx3] = ua_env[k] + (flux_ua[k + 1] - flux_ua[k]) * inv_dm;
            ub[idx3] = ub_env[k] + (flux_ub[k + 1] - flux_ub[k]) * inv_dm;
        }
    }
}

// =============================================================================
// BACKWARDS-COMPATIBLE BMJ KERNEL
// =============================================================================
extern "C" __global__ void cumulus_bmj_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phi,
    const float* __restrict__ phis,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ qc,
    float* __restrict__ rain_cv,
    float dt_cu
) {
    (void)phis;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    float p_half[NZ + 1], p_mid[NZ], dp_lay[NZ], dm_lay[NZ];
    for (int k = 0; k <= NZ; ++k) p_half[k] = A_half[k] + B_half[k] * ps_val;
    for (int k = 0; k < NZ; ++k) {
        p_mid[k]  = 0.5f * (p_half[k] + p_half[k + 1]);
        dp_lay[k] = p_half[k + 1] - p_half[k];
        dm_lay[k] = dp_lay[k] / GRAV;
    }

    int idx_b1 = idx3D(NZ - 1, p, i, j);
    int idx_b2 = idx3D(NZ - 2, p, i, j);
    float T_b1 = theta[idx_b1] * powf(p_mid[NZ - 1] / P_REF, KAPPA);
    float T_b2 = theta[idx_b2] * powf(p_mid[NZ - 2] / P_REF, KAPPA);
    float q_b1 = fmaxf(qv[idx_b1], 0.0f);
    float q_b2 = fmaxf(qv[idx_b2], 0.0f);
    if (q_b1 < 0.003f || T_b1 < 271.15f) return;

    float h_parcel = 0.5f * (CP * T_b1 + phi[idx_b1] + LV * q_b1 + CP * T_b2 + phi[idx_b2] + LV * q_b2);
    float cape_proxy = 0.0f;
    int k_top = NZ - 3;
    float buoy_excess[NZ];
    for (int k = 0; k < NZ; ++k) buoy_excess[k] = 0.0f;

    for (int k = NZ - 3; k >= 5; --k) {
        int idx3 = idx3D(k, p, i, j);
        float T_k = theta[idx3] * powf(p_mid[k] / P_REF, KAPPA);
        float h_sat_env = CP * T_k + phi[idx3] + LV * calc_qsat_cu(T_k, p_mid[k]);
        float dh = h_parcel - h_sat_env;
        if (dh > 400.0f) {
            buoy_excess[k] = dh / CP;
            cape_proxy += buoy_excess[k] * (dp_lay[k] / ps_val);
            k_top = k;
        }
    }
    if (cape_proxy <= 0.05f) return;

    float alpha_cu = fminf(dt_cu / 4500.0f, 0.15f);
    float dq_moisture_supply_kg = 0.0f;
    for (int k = NZ - 3; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float T_k   = theta[idx3] * powf(p_mid[k] / P_REF, KAPPA);
        float q_ref = 0.55f * calc_qsat_cu(T_k, p_mid[k]);
        if (qv[idx3] > q_ref) {
            float dq_remove = alpha_cu * (qv[idx3] - q_ref);
            qv[idx3] -= dq_remove;
            dq_moisture_supply_kg += dq_remove * dm_lay[k];
        }
    }
    if (dq_moisture_supply_kg <= 1.0e-7f) return;

    float dq_precip_total = 0.75f * dq_moisture_supply_kg;
    float dq_detrain_tot  = 0.25f * dq_moisture_supply_kg;
    float sum_buoy_dp = 0.0f;
    for (int k = NZ - 3; k >= k_top; --k) {
        if (buoy_excess[k] > 0.0f) sum_buoy_dp += buoy_excess[k] * dm_lay[k];
    }
    if (sum_buoy_dp > 1.0e-5f) {
        for (int k = NZ - 3; k >= k_top; --k) {
            if (buoy_excess[k] > 0.0f) {
                int idx3 = idx3D(k, p, i, j);
                float exner = powf(p_mid[k] / P_REF, KAPPA);
                float weight = (buoy_excess[k] * dm_lay[k]) / sum_buoy_dp;
                theta[idx3] += ((LV / CP) * (dq_precip_total * weight / dm_lay[k])) / exner;
                qc[idx3]    += (dq_detrain_tot * weight) / dm_lay[k];
            }
        }
    }
    rain_cv[idx2] += dq_precip_total;
}
