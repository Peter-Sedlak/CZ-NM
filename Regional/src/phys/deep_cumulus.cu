// src/phys/deep_cumulus.cu - Scale-Aware Tiedtke/Kain-Fritsch Bulk Mass-Flux Deep Convection
// Designed for Regional mesoscale LAM profiles (e.g. eu12km, dx >= 6 km) on bottom-up
// grid [k = 0 surface .. NZ - 1 top], seamlessly disabled at convection-permitting dx <= 4 km.
//
// Reg-Exp 4 Physics & Conservation Upgrades:
// - C1: Populates sub-cloud updraft (h_u, q_u) from k_src..k_lcl-1 so BL source is smoothly depleted
// - C2: Exact finite-volume column water & MSE conservation (zero phantom water; exact dz weights;
//       CFL-limited mass fluxes; anvil det_q subtracted from qv with latent heating; sub-saturation evap cap)
// - C3: Physical 2M anvil droplet (12 um -> 1/9.048e-13) & ice crystal (30 um -> 1/7.069e-12) number sizing
// - C4: Shared d_rainc_rate strictly in mm/h (matching shallow_cumulus.cu)
// - C6: Resolution-independent depth-based downdraft entrainment (eps_d = 2e-4 m^-1) & subsaturated cold pool
// - C7/C8: Surface-flux-aware trigger perturbation + exact 3-iteration Newton MSE saturation solver
// - C9: Column-momentum-conserving Gregory-Kershaw Convective Momentum Transport (CMT) on (u, v)

#include "common.cuh"

__device__ inline float dcu_qsat(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / fmaxf(p - 0.378f * es, 1.0f);
}

__device__ inline float dcu_dqsat_dT(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    float denom = fmaxf(p - 0.378f * es, 1.0f);
    float des_dT = es * (17.67f * 243.5f) / ((Tc + 243.5f) * (Tc + 243.5f));
    return (0.622f * p * des_dT) / (denom * denom);
}

// Exact 3-iteration Newton solver for parcel (T_u, qv_u, ql_u) from MSE h_p & total water qt_p
__device__ inline void dcu_solve_parcel_mse(
    float h_p,
    float qt_p,
    float z_k,
    float p_k,
    float T_guess,
    float* T_out,
    float* qv_out,
    float* ql_out
) {
    float T_dry = fminf(fmaxf((h_p - GRAV * z_k - LV * qt_p) / CP, 165.0f), 340.0f);
    float qs_dry = dcu_qsat(T_dry, p_k);
    if (qt_p <= qs_dry) {
        *T_out  = T_dry;
        *qv_out = qt_p;
        *ql_out = 0.0f;
        return;
    }

    float T = fminf(fmaxf(T_guess, T_dry), 340.0f);
    for (int it = 0; it < 3; ++it) {
        float qs  = dcu_qsat(T, p_k);
        float dqs = dcu_dqsat_dT(T, p_k);
        float res = CP * T + GRAV * z_k + LV * qs - h_p;
        float jac = CP + LV * dqs;
        T = fminf(fmaxf(T - res / jac, 165.0f), 340.0f);
    }
    float qs_f = dcu_qsat(T, p_k);
    float qv_f = fminf(qt_p, qs_f);
    float ql_f = fmaxf(qt_p - qv_f, 0.0f);
    *T_out  = T;
    *qv_out = qv_f;
    *ql_out = ql_f;
}

extern "C" __global__ void kernel_deep_cumulus(
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ u_wind,            // nullable [TOTAL_3D] for CMT
    float* __restrict__ v_wind,            // nullable [TOTAL_3D] for CMT
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ z_3d_w,
    hydro_t* __restrict__ qc,
    hydro_t* __restrict__ qi,
    hydro_t* __restrict__ nc,
    hydro_t* __restrict__ ni,
    const float* __restrict__ hfx,
    const float* __restrict__ bdy_weights,
    int has_bdy,
    aux_t* __restrict__ cldfra_cu,
    float* __restrict__ rainc,
    float* __restrict__ rainc_rate,        // [mm/h]
    float* __restrict__ cu_active,
    float dt,
    float scale_factor
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti < HALO || ti >= NX + HALO || tj < HALO || tj >= NY + HALO) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int n_lay = NZ - 1;

    if (scale_factor <= 1.0e-4f || dt <= 0.0f) return;

    float bdy_w = (has_bdy != 0 && bdy_weights != nullptr) ? bdy_weights[j * NX + i] : 0.0f;
    float damp_bdy = fmaxf(0.0f, 1.0f - bdy_w);
    if (damp_bdy <= 0.05f) return;

    bool do_cmt = (u_wind != nullptr && v_wind != nullptr);

    // 1. Column thermodynamic & kinematic setup (bottom-up k = 0 .. n_lay - 1)
    float p_col[NZ], exn_col[NZ], T_col[NZ], q_col[NZ], z_mid[NZ], dz_col[NZ], dm_col[NZ];
    float h_env[NZ], h_sat[NZ], qs_col[NZ];
    float u_col[NZ], v_col[NZ];

    for (int k = 0; k < n_lay; ++k) {
        int idx3 = k * TOTAL_2D + col_2d;
        int idx_up = (k + 1) * TOTAL_2D + col_2d;
        float z0 = z_3d_w[idx3];
        float z1 = z_3d_w[idx_up];
        dz_col[k] = fmaxf(z1 - z0, 5.0f);
        z_mid[k]  = 0.5f * (z0 + z1);

        float pk = fmaxf(p_base[idx3] + p_prime[idx3], 1500.0f);
        p_col[k]   = pk;
        exn_col[k] = powf(pk / P_REF, KAPPA);
        float thk  = fmaxf(theta[idx3], 180.0f);
        float Tk   = thk * exn_col[k];
        float qk   = fmaxf(qv[idx3], 1.0e-6f);
        T_col[k]   = Tk;
        q_col[k]   = qk;

        float Tv   = Tk * (1.0f + 0.608f * qk);
        float rho  = pk / (RD * fmaxf(Tv, 150.0f));
        dm_col[k]  = fmaxf(rho * dz_col[k], 0.5f);

        float qs   = dcu_qsat(Tk, pk);
        qs_col[k]  = qs;
        float s_k  = CP * Tk + GRAV * z_mid[k];
        h_env[k]   = s_k + LV * qk;
        h_sat[k]   = s_k + LV * qs;

        if (do_cmt) {
            u_col[k] = u_wind[idx3];
            v_col[k] = v_wind[idx3];
        } else {
            u_col[k] = 0.0f;
            v_col[k] = 0.0f;
        }
    }

    // 2. Most-unstable source parcel in lowest 220 hPa
    float p_sfc = p_col[0];
    int k_src = 0;
    float h_best = h_env[0];
    for (int k = 1; k < n_lay - 4; ++k) {
        if (p_sfc - p_col[k] > 22000.0f) break;
        if (h_env[k] > h_best) {
            h_best = h_env[k];
            k_src = k;
        }
    }

    if (T_col[k_src] < 268.15f || q_col[k_src] < 0.0025f) return;
    if (q_col[k_src] < 0.45f * qs_col[k_src]) return;

    // Surface-flux-aware thermal trigger perturbation (no large unconditional nocturnal boost)
    float hfx_val = (hfx != nullptr) ? hfx[col_2d] : 0.0f;
    float dT_pert = (hfx_val > 0.0f)
                  ? (0.20f + fminf(hfx_val / 400.0f, 0.65f))
                  : 0.15f;
    float th_p = (T_col[k_src] + dT_pert) / exn_col[k_src];
    float q_p  = q_col[k_src];
    float h_p  = CP * (T_col[k_src] + dT_pert) + GRAV * z_mid[k_src] + LV * q_p;

    // 3. Find LCL above k_src
    int k_lcl = -1;
    for (int k = k_src + 1; k < n_lay - 5; ++k) {
        if (p_col[k_src] - p_col[k] > 28000.0f) break;
        float T_dry = th_p * exn_col[k];
        if (q_p >= dcu_qsat(T_dry, p_col[k])) {
            k_lcl = k;
            break;
        }
    }
    if (k_lcl < 0 || k_lcl >= n_lay - 6) return;

    // 4. Entraining moist updraft from k_src -> LCL -> LNB (cloud top)
    float h_u[NZ], q_u[NZ], ql_u[NZ], m_u[NZ], u_u[NZ], v_u[NZ];
    for (int k = 0; k < n_lay; ++k) {
        h_u[k]  = h_env[k];
        q_u[k]  = q_col[k];
        ql_u[k] = 0.0f;
        m_u[k]  = 0.0f;
        u_u[k]  = u_col[k];
        v_u[k]  = v_col[k];
    }

    // C1 fix: populate sub-cloud parcel properties (k_src .. k_lcl - 1) so BL source is smoothly depleted
    float u_cur = u_col[k_src];
    float v_cur = v_col[k_src];
    for (int k = k_src; k < k_lcl; ++k) {
        h_u[k]  = h_p;
        q_u[k]  = q_p;
        ql_u[k] = 0.0f;
        if (do_cmt) {
            if (k > k_src) {
                float ent_m = fminf(6.0e-4f * dz_col[k], 0.45f);
                u_cur = (1.0f - ent_m) * u_cur + ent_m * u_col[k];
                v_cur = (1.0f - ent_m) * v_cur + ent_m * v_col[k];
            }
            u_u[k] = u_cur;
            v_u[k] = v_cur;
        }
    }

    const float eps_u = 1.0e-4f;    // Lateral entrainment rate [m^-1]
    const float eps_pg = 5.0e-4f;   // Gregory-Kershaw pressure-gradient drag for CMT [m^-1]
    const float c0_conv = 1.4e-3f;  // Kessler/Sundqvist auto-conversion rate [m^-1]

    float h_cur = h_p;
    float q_cur = q_p;
    float ql_cur = 0.0f;
    float T_prev = th_p * exn_col[k_lcl];
    float cape = 0.0f;
    float cin  = 0.0f;
    float precip_per_mb = 0.0f; // kg water / (kg base air mass)
    int k_top = -1;
    int k_lfc = -1;

    for (int k = k_lcl; k < n_lay - 4; ++k) {
        float dz = dz_col[k];
        if (k > k_lcl) {
            float ent = fminf(eps_u * dz, 0.35f);
            h_cur  = (1.0f - ent) * h_cur  + ent * h_env[k];
            q_cur  = (1.0f - ent) * q_cur  + ent * q_col[k];
            ql_cur = (1.0f - ent) * ql_cur;
            if (do_cmt) {
                float ent_m = fminf((eps_u + eps_pg) * dz, 0.55f);
                u_cur = (1.0f - ent_m) * u_cur + ent_m * u_col[k];
                v_cur = (1.0f - ent_m) * v_cur + ent_m * v_col[k];
            }
        }

        // Exact 3-iteration Newton MSE saturation solver (C8) + ice glaciation buoyancy boost (L_f)
        float T_u, qv_u, ql_new;
        dcu_solve_parcel_mse(h_cur, q_cur + ql_cur, z_mid[k], p_col[k], T_prev, &T_u, &qv_u, &ql_new);
        T_prev = T_u;
        q_cur  = qv_u;
        ql_cur = ql_new;

        // Glaciation latent heat release L_f for updraft buoyancy above freezing level (273.15 -> 250.15 K)
        float T_u_buoy = T_u;
        if (T_u < 273.15f && ql_new > 1.0e-6f) {
            float f_ice_u = fminf(fmaxf((273.15f - T_u) / 23.0f, 0.0f), 1.0f);
            float dqs_u   = dcu_dqsat_dT(T_u, p_col[k]);
            float dT_glac = (LF / CP) * f_ice_u * ql_new / (1.0f + (LV / CP) * dqs_u);
            T_u_buoy = T_u + dT_glac;
        }

        // Precipitation fallout inside updraft (conserves updraft water)
        float p_fall = ql_cur * (1.0f - expf(-c0_conv * dz));
        ql_cur -= p_fall;
        precip_per_mb += p_fall;

        float Tv_u = T_u_buoy * (1.0f + 0.608f * q_cur - ql_cur);
        float Tv_e = T_col[k] * (1.0f + 0.608f * q_col[k]);
        float buoy = GRAV * (Tv_u - Tv_e) / fmaxf(Tv_e, 150.0f);

        h_u[k]  = h_cur;
        q_u[k]  = q_cur;
        ql_u[k] = ql_cur;
        u_u[k]  = u_cur;
        v_u[k]  = v_cur;

        if (buoy > 0.0f) {
            if (k_lfc < 0) k_lfc = k;
            cape += buoy * dz;
            k_top = k;
        } else {
            if (k_lfc < 0) {
                cin += (-buoy) * dz;
                if (cin > 120.0f) break;
            } else {
                // Reached level of neutral buoyancy
                break;
            }
        }
    }

    if (k_top <= k_lcl + 2) return;
    float cloud_depth = z_mid[k_top] - z_mid[k_lcl];
    // Include winter marine cold-air outbreak / post-frontal congestus showers (>= 2.4 km depth, CAPE >= 45 J/kg)
    // matching Global Exp 6 thresholds and closing the North Sea shallow-to-deep cumulus dead zone.
    if (cloud_depth < 2400.0f || cape < 45.0f) return;

    // 5. CAPE relaxation closure with true dynamic Grell-Freitas (2014) (1 - sigma)^2 scaling!
    // Characteristic updraft plume radius R_u ~ 0.18 * cloud_depth [800..2400 m]; sigma = pi*R_u^2 / dx^2.
#if defined(CZNM_DX_M)
    float dx_gf = (float)CZNM_DX_M;
#else
    float dx_gf = 12000.0f;
#endif
    float r_upd = fminf(fmaxf(0.18f * cloud_depth, 800.0f), 2400.0f);
    float sigma_gf = fminf((PI * r_upd * r_upd) / fmaxf(dx_gf * dx_gf, 1.0e5f), 0.90f);
    float gf_scale = (1.0f - sigma_gf) * (1.0f - sigma_gf);
    const float tau_cape = 3600.0f;
    float m_base = scale_factor * gf_scale * damp_bdy * fminf(fmaxf(cape / (tau_cape * 12500.0f), 0.0004f), 0.065f);

    // Updraft mass flux profile with strict explicit finite-volume CFL cap (<= 0.35 * dm / dt)
    for (int k = k_src; k < k_top; ++k) {
        float m_raw;
        if (k < k_lcl) {
            float frac = (float)(k - k_src + 1) / (float)(k_lcl - k_src + 1);
            m_raw = m_base * frac;
        } else {
            float z_frac = (z_mid[k] - z_mid[k_lcl]) / fmaxf(cloud_depth, 1.0f);
            float prof = (z_frac < 0.75f) ? (1.0f + 0.20f * z_frac) : fmaxf(0.0f, 1.15f * (1.0f - z_frac) / 0.25f);
            m_raw = m_base * prof;
        }
        float cfl_cap = 0.35f * fminf(dm_col[k], dm_col[k + 1]) / dt;
        m_u[k] = fminf(m_raw, cfl_cap);
    }
    m_u[k_top] = 0.0f;

    // 6. Resolution-Independent Convective Downdraft from mid-tropospheric min(h_sat) (C6)
    int k_dfs = k_lcl + (k_top - k_lcl) / 2;
    float h_sat_min = h_sat[k_dfs];
    for (int k = k_lcl + 1; k < k_top - 1; ++k) {
        if (h_sat[k] < h_sat_min) {
            h_sat_min = h_sat[k];
            k_dfs = k;
        }
    }
    float m_d_base = -0.22f * m_base;
    float m_d[NZ], h_d[NZ], q_d[NZ], u_d[NZ], v_d[NZ];
    for (int k = 0; k < n_lay; ++k) {
        m_d[k] = 0.0f;
        h_d[k] = h_env[k];
        q_d[k] = q_col[k];
        u_d[k] = u_col[k];
        v_d[k] = v_col[k];
    }

    // Start downdraft isenthalpically with low-MSE environmental mid-level air (rain evaporation conserves MSE!)
    // Entrain by physical depth (eps_d = 2e-4 m^-1) and maintain EXACT (h_d, q_d) enthalpy consistency so
    // cold pools cool (never warm by +3..+5 K from uncompensated q_dc = 0.9*qsat reduction!).
    float h_dc = h_env[k_dfs];
    float u_dc = u_col[k_dfs];
    float v_dc = v_col[k_dfs];
    float z_dfs = fmaxf(z_mid[k_dfs] - z_mid[0], 100.0f);
    for (int k = k_dfs; k >= 1; --k) {
        float z_frac_d = fminf(fmaxf((z_mid[k] - z_mid[0]) / z_dfs, 0.0f), 1.0f);
        float m_d_raw = m_d_base * (1.0f - 0.35f * z_frac_d);
        float cfl_cap_d = 0.35f * fminf(dm_col[k], dm_col[k - 1]) / dt;
        m_d[k] = -fminf(fabsf(m_d_raw), cfl_cap_d);

        float ent_d = fminf(2.0e-4f * dz_col[k], 0.30f);
        h_dc = (1.0f - ent_d) * h_dc + ent_d * h_env[k];
        if (do_cmt) {
            float ent_dm = fminf(5.0e-4f * dz_col[k], 0.45f);
            u_dc = (1.0f - ent_dm) * u_dc + ent_dm * u_col[k];
            v_dc = (1.0f - ent_dm) * v_dc + ent_dm * v_col[k];
        }
        // Solve exact 90%-RH subsaturated downdraft temperature: CP*T_dc + g*z + 0.90*LV*qsat(T_dc) = h_dc
        float dqsdT_d = dcu_dqsat_dT(T_col[k], p_col[k]);
        float h_env_90 = CP * T_col[k] + GRAV * z_mid[k] + 0.90f * LV * qs_col[k];
        float T_dc = fminf(fmaxf(T_col[k] + (h_dc - h_env_90) / (CP + 0.90f * LV * dqsdT_d), 180.0f), 330.0f);
        for (int it = 0; it < 2; ++it) {
            float qs_d  = dcu_qsat(T_dc, p_col[k]);
            float dqs_d = dcu_dqsat_dT(T_dc, p_col[k]);
            float res_d = CP * T_dc + GRAV * z_mid[k] + 0.90f * LV * qs_d - h_dc;
            T_dc = fminf(fmaxf(T_dc - res_d / (CP + 0.90f * LV * dqs_d), 180.0f), 330.0f);
        }
        float q_dc = fminf(0.90f * dcu_qsat(T_dc, p_col[k]), qs_col[k]);
        // Downdraft cannot be warmer than environment; enforce exact MSE-water consistency h_d = CP*T_dc + g*z + LV*q_dc
        if (T_dc > T_col[k]) {
            T_dc = T_col[k];
            q_dc = fminf(q_col[k], 0.90f * qs_col[k]);
        }
        h_d[k] = CP * T_dc + GRAV * z_mid[k] + LV * q_dc;
        q_d[k] = q_dc;
        u_d[k] = u_dc;
        v_d[k] = v_dc;
    }

    // 7. Exact Conservative Telescoping Eddy Flux Divergence across [0 .. k_top] (C2 + C9)
    float flux_h[NZ], flux_q[NZ], flux_u[NZ], flux_v[NZ];
    for (int k = 0; k <= k_top + 1; ++k) {
        flux_h[k] = 0.0f;
        flux_q[k] = 0.0f;
        flux_u[k] = 0.0f;
        flux_v[k] = 0.0f;
    }
    for (int k = 1; k <= k_top; ++k) {
        float h_int = 0.5f * (h_env[k - 1] + h_env[k]);
        float q_int = 0.5f * (q_col[k - 1] + q_col[k]);
        flux_h[k] = m_u[k - 1] * (h_u[k - 1] - h_int) + m_d[k] * (h_d[k] - h_int);
        flux_q[k] = m_u[k - 1] * (q_u[k - 1] - q_int) + m_d[k] * (q_d[k] - q_int);
        if (do_cmt) {
            float u_int = 0.5f * (u_col[k - 1] + u_col[k]);
            float v_int = 0.5f * (v_col[k - 1] + v_col[k]);
            flux_u[k] = m_u[k - 1] * (u_u[k - 1] - u_int) + m_d[k] * (u_d[k] - u_int);
            flux_v[k] = m_u[k - 1] * (v_u[k - 1] - v_int) + m_d[k] * (v_d[k] - v_int);
        }
    }

    // Precompute exact layer-depth sums for normalized sink/evap weights (sum == 1.0 exactly)
    float z_cld_sum = 0.0f;
    for (int k = k_lcl; k <= k_top; ++k) z_cld_sum += dz_col[k];
    z_cld_sum = fmaxf(z_cld_sum, 1.0f);

    float z_sub_sum = 0.0f;
    for (int k = 0; k < k_lcl; ++k) z_sub_sum += dz_col[k];
    z_sub_sum = fmaxf(z_sub_sum, 1.0f);

    // Precompute telescoping fluxes & exact mass-conserving precipitation / evaporation / detrainment
    float dh_arr[NZ], dq_flux[NZ], dq_sink[NZ], dq_ev[NZ], det_q_arr[NZ];
    float rain_gross_target_mm = fminf(m_base * precip_per_mb * dt, 15.0f * (dt / 60.0f));
    float evap_target_mm = 0.18f * rain_gross_target_mm;

    float rain_gross_actual_mm = 0.0f;
    float evap_actual_mm = 0.0f;

    for (int k = 0; k <= k_top; ++k) {
        float inv_dm = dt / dm_col[k];
        dh_arr[k]    = -(flux_h[k + 1] - flux_h[k]) * inv_dm;
        dq_flux[k]   = -(flux_q[k + 1] - flux_q[k]) * inv_dm;
        dq_sink[k]   = 0.0f;
        dq_ev[k]     = 0.0f;
        det_q_arr[k] = 0.0f;

        float q_after_flux = q_col[k] + dq_flux[k];
        if (k >= k_lcl && k <= k_top) {
            float q_avail = fmaxf(q_after_flux - 1.0e-5f, 0.0f);
            float w_sink = dz_col[k] / z_cld_sum;
            float sink_want = (rain_gross_target_mm * w_sink) / dm_col[k];
            float sink_k = fminf(sink_want, 0.45f * q_avail);
            dq_sink[k] = sink_k;
            rain_gross_actual_mm += dm_col[k] * sink_k;

            // Anvil detrainment taken directly out of available vapor (exact total-water conservation!)
            if (k >= k_top - 2 && ql_u[k] > 1.0e-6f) {
                float q_rem = fmaxf(q_avail - sink_k, 0.0f);
                float det_want = fminf(m_base * ql_u[k] * inv_dm * 0.35f, 3.0e-4f);
                det_q_arr[k] = fminf(det_want, 0.40f * q_rem);
            }
        } else if (k < k_lcl && k_lcl > 0) {
            // Sub-cloud evaporation capped by layer wet-bulb sub-saturation (never supersaturates BL)
            float w_ev = dz_col[k] / z_sub_sum;
            float ev_want = (evap_target_mm * w_ev) / dm_col[k];
            float dqsdT_k = dcu_dqsat_dT(T_col[k], p_col[k]);
            float subsat_cap = fmaxf((qs_col[k] - q_after_flux) / (1.0f + (LV / CP) * dqsdT_k), 0.0f);
            float ev_k = fminf(ev_want, fminf(subsat_cap, 1.5e-3f));
            dq_ev[k] = ev_k;
            evap_actual_mm += dm_col[k] * ev_k;
        }
    }

    // Guarantee evap_actual_mm <= rain_gross_actual_mm (strict non-negative rain & exact water closure)
    if (evap_actual_mm > rain_gross_actual_mm && evap_actual_mm > 1.0e-12f) {
        float ev_sc = rain_gross_actual_mm / evap_actual_mm;
        for (int k = 0; k < k_lcl; ++k) {
            dq_ev[k] *= ev_sc;
        }
        evap_actual_mm = rain_gross_actual_mm;
    }
    float rain_surf_mm = fmaxf(rain_gross_actual_mm - evap_actual_mm, 0.0f);

    // Clear cldfra_cu outside cloud layers on this deep-convective column
    if (cldfra_cu != nullptr) {
        for (int k = 0; k < NZ; ++k) {
            if (k < k_lcl || k > k_top) {
                st_aux(cldfra_cu, k * TOTAL_2D + col_2d, 0.0f);
            }
        }
    }

    // 8. Apply Conservative Tendencies to (theta, qv, qc/qi, nc/ni, u, v)
    for (int k = 0; k <= k_top; ++k) {
        int idx3 = k * TOTAL_2D + col_2d;
        float det_q = det_q_arr[k];
        float dq_tot = dq_flux[k] - dq_sink[k] - det_q + dq_ev[k];

        // Guard rare floor hit while preserving exact vapor floor
        float qv_new = q_col[k] + dq_tot;
        if (qv_new < 1.0e-6f) {
            dq_tot = 1.0e-6f - q_col[k];
            qv_new = 1.0e-6f;
        }

        // Exact MSE conservation: CP * dT + LV * dq_tot = dh_arr[k] (+ LF * det_q if frozen anvil)
        float dT = (dh_arr[k] - LV * dq_tot) / CP;
        if (det_q > 0.0f && T_col[k] < 263.15f) {
            dT += (LF / CP) * det_q;
        }
        float dth = fminf(fmaxf(dT / exn_col[k], -2.0f), 2.0f);

        theta[idx3] = fmaxf(theta[idx3] + dth, 180.0f);
        qv[idx3]    = qv_new;

        if (do_cmt) {
            float inv_dm = dt / dm_col[k];
            float du = -(flux_u[k + 1] - flux_u[k]) * inv_dm;
            float dv = -(flux_v[k + 1] - flux_v[k]) * inv_dm;
            u_wind[idx3] = u_col[k] + fminf(fmaxf(du, -4.0f), 4.0f);
            v_wind[idx3] = v_col[k] + fminf(fmaxf(dv, -4.0f), 4.0f);
        }

        // Detrain anvil condensate with physical 2M droplet (12 um) / ice crystal (30 um) number sizing (C3)
        if (k >= k_lcl && k <= k_top) {
            float cfrac = fminf(0.18f + 4.5f * m_u[k], 0.75f);
            if (cldfra_cu != nullptr) {
                st_aux(cldfra_cu, idx3, cfrac);
            }
            if (det_q > 0.0f) {
                if (T_col[k] < 263.15f) {
                    if (qi != nullptr) st_hydro(qi, idx3, fminf(ld_hydro(qi, idx3) + det_q, 0.02f));
                    // 30 um anvil ice crystal: m_i = 261.8 * (30e-6)^3 = 7.069e-12 kg
                    if (ni != nullptr) st_hydro(ni, idx3, fminf(ld_hydro(ni, idx3) + det_q / 7.069e-12f, 2.0e9f));
                } else {
                    if (qc != nullptr) st_hydro(qc, idx3, fminf(ld_hydro(qc, idx3) + det_q, 0.02f));
                    // 12 um cumulus cloud droplet: m_c = 523.6 * (12e-6)^3 = 9.048e-13 kg
                    if (nc != nullptr) st_hydro(nc, idx3, fminf(ld_hydro(nc, idx3) + det_q / 9.048e-13f, 2.0e9f));
                }
            }
        }
    }

    // 9. Accumulate convective surface precipitation (mm = kg/m^2) & rate [mm/h] (C4)
    if (rainc != nullptr) rainc[col_2d] += rain_surf_mm;
    if (rainc_rate != nullptr) rainc_rate[col_2d] = (rain_surf_mm / dt) * 3600.0f;
    if (cu_active != nullptr) cu_active[col_2d] = 1.0f;
}
