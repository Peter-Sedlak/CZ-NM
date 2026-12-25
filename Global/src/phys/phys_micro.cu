// src/phys/phys_micro.cu - GPU-Native 1-Moment 5-Class Cloud Microphysics & Sedimentation
// Upgraded for 90-layer Simmons & Burridge Hybrid sigma-p coordinates.
//
// Hydrometeor Classes:
// 1. qv: Water vapor
// 2. qc: Cloud liquid droplets (suspended, non-precipitating)
// 3. qi: Cloud ice crystals (pristine crystals, gentle settling ~0.15 m/s)
// 4. qr: Rain water (liquid drops, terminal fall velocity ~1 to 9 m/s)
// 5. qs: Snow water (ice aggregates / flakes, terminal fall velocity ~0.5 to 2.2 m/s)
//
// Key Physical Features:
// 1. Separate Saturation Vapor Pressures (Tetens for liquid, Murray/Murphy-Koop for ice).
// 2. Homogeneous Freezing of all supercooled liquid water at T < -38 °C (235.15 K).
// 3. Heterogeneous Ice Crystal Nucleation (Cooper 1986) for T < 0 °C in ice-supersaturated air.
// 4. Ice Crystal Vapor Deposition / Sublimation with psychrometric adjustment.
// 5. Cloud Droplet Condensation / Evaporation with psychrometric latent heat feedback.
// 6. Bergeron-Findeisen (WBF) Mixed-Phase Process (-38 °C < T < 0 °C): supercooled water evaporates
//    to deposit onto ice crystals.
// 7. Autoconversion: Cloud water -> Rain (Kessler 1969; qc_crit = 0.5 g/kg).
// 8. Autoconversion: Cloud ice -> Snow Aggregation (Lin et al. 1983; qi_crit = 0.1 g/kg, T-dependent).
// 9. Continuous Accretion: Rain collecting qc, Snow riming qc, Snow collecting qi.
// 10. Snow Melting (qs -> qr) in warm layers (T > 0 °C) absorbing latent heat of fusion.
// 11. Rain Freezing (qr -> qs) in sub-freezing layers (T < 0 °C).
// 12. Sub-Cloud Rain Evaporation & Snow Sublimation in unsaturated air below cloud base.
// 13. Unconditionally Stable, Positive-Definite, Strictly Conservative Implicit Upwind Vertical
//     Sedimentation Sweep for qr, qs, qi.
// 14. Surface precipitation accumulation: rain_nc (liquid mm) and snow_nc (solid mm SWE).

#include "common.cuh"

constexpr float LS_ICE   = 2.834e6f; // Latent heat of sublimation (J/kg)
constexpr float LF_MELT  = 0.333e6f; // Latent heat of fusion (J/kg)
constexpr float RHO_0    = 1.225f;   // Reference surface air density (kg/m3)

// Saturation vapor pressure over liquid water (Pa)
__device__ inline float esat_water(float T) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 60.0f);
    return 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
}

// Saturation vapor pressure over ice (Pa)
__device__ inline float esat_ice(float T) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 0.0f);
    return 611.2f * expf((22.514f * Tc) / (Tc + 273.48f));
}

// Specific humidity at saturation (kg/kg)
__device__ inline float qsat_from_es(float es, float p) {
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

// =============================================================================
// 1-MOMENT 5-CLASS OPERATIONAL MICROPHYSICS KERNEL
// =============================================================================
extern "C" __global__ void microphysics_5class_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    hydro_t* __restrict__ qc,
    hydro_t* __restrict__ qi,
    hydro_t* __restrict__ qr,
    hydro_t* __restrict__ qs,
    float* __restrict__ rain_nc,
    float* __restrict__ snow_nc,
    float dt,
    int enable_aerosol,
    const float* __restrict__ aero_dust,
    const float* __restrict__ aero_ss,
    const float* __restrict__ aero_so4,
    const float* __restrict__ aero_bc,
    const float* __restrict__ aero_oc
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    // Local column storage (NZ = 90 levels)
    float p_mid[NZ], dp_lay[NZ], dm_lay[NZ], exner[NZ], T_k[NZ], rho_lay[NZ];
    float qv_col[NZ], qc_col[NZ], qi_col[NZ], qr_col[NZ], qs_col[NZ], th_col[NZ];

    // 1. Column Thermodynamics & Profiles Setup
    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        p_mid[k]    = 0.5f * (p_top + p_bot);
        dp_lay[k]   = p_bot - p_top;
        dm_lay[k]   = dp_lay[k] / GRAV; // Layer mass per unit area (kg/m2)

        exner[k]  = powf(p_mid[k] / P_REF, KAPPA);
        th_col[k] = theta[idx3];
        T_k[k]    = th_col[k] * exner[k];

        qv_col[k] = fmaxf(qv[idx3], 0.0f);
        qc_col[k] = fmaxf(ld_hydro(qc, idx3), 0.0f);
        qi_col[k] = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f;
        qr_col[k] = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
        qs_col[k] = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;

        float Tv_k = T_k[k] * (1.0f + 0.608f * qv_col[k]);
        rho_lay[k] = p_mid[k] / (RD * Tv_k);
    }

    // =========================================================================
    // 2. IN-SITU MICROPHYSICAL PHASE TRANSITIONS & CONVERSIONS
    // =========================================================================
    for (int k = 0; k < NZ; ++k) {
        float T    = T_k[k];
        float p_pa = p_mid[k];
        float exn  = exner[k];

        float qv_k = qv_col[k];
        float qc_k = qc_col[k];
        float qi_k = qi_col[k];
        float qr_k = qr_col[k];
        float qs_k = qs_col[k];
        float th_k = th_col[k];

        float es_w = esat_water(T);
        float es_i = esat_ice(T);
        float qsw  = qsat_from_es(es_w, p_pa);
        float qsi  = qsat_from_es(es_i, p_pa);
        // Intensive aerosol extinction normalization (converts extensive layer AOD tau_k to dz_ref=250 m)
        float dz_lay_k     = fmaxf(dp_lay[k] / (rho_lay[k] * GRAV), 20.0f);
        float aero_dz_norm = 250.0f / dz_lay_k;

        // A. Homogeneous Freezing of all liquid water at T < -38 °C (235.15 K)
        if (T < 235.15f && qc_k > 1.0e-9f) {
            qi_k += qc_k;
            th_k += (LF_MELT / (CP * exn)) * qc_k;
            T     = th_k * exn;
            qc_k  = 0.0f;
            qsw   = qsat_from_es(esat_water(T), p_pa);
            qsi   = qsat_from_es(esat_ice(T),   p_pa);
        }

        // B. Ice Nucleation (Cooper 1986 capped at -35 C + Intensive Dust/BC INPs)
        bool allow_nuc = (T < 268.15f) && (qv_k > qsw || qc_k > 1.0e-6f || T < 258.15f);
        if (allow_nuc && T < 273.15f && qv_k > qsi) {
            float inp_factor = 1.0f;
            if (enable_aerosol != 0 && aero_dust != nullptr) {
                int idx3 = idx3D(k, p, i, j);
                float tau_du_int = fmaxf(aero_dust[idx3], 0.0f) * aero_dz_norm;
                float tau_bc_int = (aero_bc != nullptr) ? (fmaxf(aero_bc[idx3], 0.0f) * aero_dz_norm) : 0.0f;
                inp_factor += 25.0f * tau_du_int + 5.0f * tau_bc_int;
                inp_factor  = fminf(inp_factor, 15.0f);
            }
            // Cap Cooper (1986) exponent at T = -35 C (dT <= 35 K) to prevent 10^8 m^-3 blowup at -55 C
            float dT_coop     = fminf(273.15f - T, 35.0f);
            float n_i         = 5.0f * expf(0.304f * dT_coop) * inp_factor; // m^-3
            float qi_nucl_max = fminf((n_i * 1.0e-12f) / rho_lay[k], qv_k - qsi);
            if (qi_nucl_max > 0.0f && qi_k < qi_nucl_max) {
                float dqi_nuc = fminf(qi_nucl_max - qi_k, (qv_k - qsi) * 0.20f);
                qi_k += dqi_nuc;
                qv_k -= dqi_nuc;
                th_k += (LS_ICE / (CP * exn)) * dqi_nuc;
                T     = th_k * exn;
                qsw   = qsat_from_es(esat_water(T), p_pa);
                qsi   = qsat_from_es(esat_ice(T),   p_pa);
            }
        }

        // C. Ice Crystal Vapor Deposition / Sublimation
        if (T < 273.15f) {
            float psychro_i = 1.0f + (LS_ICE * LS_ICE * qsi) / (CP * RV * T * T);
            if (qv_k > qsi) {
                float w_liq_c  = fminf(fmaxf((T - 250.15f) / 23.0f, 0.0f), 1.0f);
                float f_ice_T  = 1.0f - w_liq_c * w_liq_c;
                float q_ice_av = qi_k + 0.5f * qs_k;
                float f_area   = q_ice_av / (q_ice_av + 3.0e-5f);
                float f_cirrus = fminf(fmaxf((250.15f - T) / 15.0f, 0.0f), 1.0f);
                float dep_eff  = fmaxf(f_ice_T * f_area, f_cirrus);

                float dq_dep = dep_eff * (1.0f - expf(-dt / 600.0f)) * ((qv_k - qsi) / psychro_i);
                qi_k += dq_dep;
                qv_k -= dq_dep;
                th_k += (LS_ICE / (CP * exn)) * dq_dep;
                T     = th_k * exn;
                qsw   = qsat_from_es(esat_water(T), p_pa);
                qsi   = qsat_from_es(esat_ice(T),   p_pa);
            } else if (qi_k > 1.0e-9f && qv_k < qsi) {
                float dq_sub = fminf(qi_k, (1.0f - expf(-dt / 900.0f)) * ((qsi - qv_k) / psychro_i));
                qi_k -= dq_sub;
                qv_k += dq_sub;
                th_k -= (LS_ICE / (CP * exn)) * dq_sub;
                T     = th_k * exn;
                qsw   = qsat_from_es(esat_water(T), p_pa);
                qsi   = qsat_from_es(esat_ice(T),   p_pa);
            }
        }

        // D. Cloud Droplet Condensation / Evaporation (Fast Psychrometric Saturation Adjustment, guarded T >= -38 C)
        float psychro_w = 1.0f + (LV * LV * qsw) / (CP * RV * T * T);
        if (T >= 235.15f && qv_k > qsw) {
            // Fast 90 s relaxation removes grid-scale liquid supersaturation over dt = 600 s
            float dq_cond = (1.0f - expf(-dt / 90.0f)) * ((qv_k - qsw) / psychro_w);
            qc_k += dq_cond;
            qv_k -= dq_cond;
            th_k += (LV / (CP * exn)) * dq_cond;
            T     = th_k * exn;
            qsw   = qsat_from_es(esat_water(T), p_pa);
            qsi   = qsat_from_es(esat_ice(T),   p_pa);
        } else if (qc_k > 1.0e-9f && qv_k < qsw) {
            float dq_evap = fminf(qc_k, (1.0f - expf(-dt / 180.0f)) * ((qsw - qv_k) / psychro_w));
            qc_k -= dq_evap;
            qv_k += dq_evap;
            th_k -= (LV / (CP * exn)) * dq_evap;
            T     = th_k * exn;
            qsw   = qsat_from_es(esat_water(T), p_pa);
            qsi   = qsat_from_es(esat_ice(T),   p_pa);
        }

        // E. Bergeron-Findeisen Mixed-Phase Process (-38 °C < T < 0 °C), strictly gated on qv > qsi
        {
            float q_ice_berg = qi_k + 0.5f * qs_k;
            if (T >= 235.15f && T < 273.15f && qc_k > 1.0e-7f && q_ice_berg > 1.0e-7f && qv_k > qsi) {
                float w_liq_b   = fminf(fmaxf((T - 250.15f) / 23.0f, 0.0f), 1.0f);
                float f_ice_b   = 1.0f - w_liq_b * w_liq_b;
                float f_area_b  = q_ice_berg / (q_ice_berg + 1.5e-5f);
                float f_wbf_sat = fminf(fmaxf((qv_k - qsi) / fmaxf(qsw - qsi, 1.0e-7f), 0.0f), 1.0f);
                float dq_berg   = qc_k * (1.0f - expf(-(dt / 1800.0f) * f_ice_b * f_area_b * f_wbf_sat));
                qc_k -= dq_berg;
                qi_k += dq_berg;
                th_k += (LF_MELT / (CP * exn)) * dq_berg;
                T     = th_k * exn;
            }
        }

        // F. Autoconversion: Cloud Water -> Rain (Kessler 1969 with Intensive Albrecht 1989 2nd Indirect Effect)
        float qc_crit = 0.00010f;
        float k_auto  = 0.0018f;
        if (enable_aerosol != 0 && aero_so4 != nullptr) {
            int idx3 = idx3D(k, p, i, j);
            float tau_su_int = fmaxf(aero_so4[idx3], 0.0f) * aero_dz_norm;
            float tau_ss_int = (aero_ss != nullptr) ? (fmaxf(aero_ss[idx3], 0.0f) * aero_dz_norm) : 0.0f;
            float tau_oc_int = (aero_oc != nullptr) ? (fmaxf(aero_oc[idx3], 0.0f) * aero_dz_norm) : 0.0f;
            float tau_ccn    = tau_su_int + 0.6f * tau_ss_int + 0.8f * tau_oc_int;
            float N_c        = 70.0f + 730.0f * (1.0f - expf(-35.0f * tau_ccn)); // cm^-3
            float ratio_N    = N_c / 100.0f;
            qc_crit = fminf(fmaxf(0.00010f * cbrtf(ratio_N), 0.00006f), 0.00024f);
            k_auto  = fminf(fmaxf(0.0018f / sqrtf(ratio_N), 0.0006f), 0.0032f);
        }
        if (qc_k > qc_crit) {
            float dq_auto_r = (qc_k - qc_crit) * (1.0f - expf(-k_auto * dt));
            qc_k -= dq_auto_r;
            qr_k += dq_auto_r;
        }

        // G. Autoconversion: Cloud Ice -> Snow Aggregation (Lin et al. 1983)
        const float qi_crit = 0.00003f; // 0.03 g/kg GCM grid-mean threshold
        if (qi_k > qi_crit && T < 273.15f) {
            float k_s = 0.001f * expf(0.025f * (T - 273.15f));
            float dq_auto_s = (qi_k - qi_crit) * (1.0f - expf(-k_s * dt));
            qi_k -= dq_auto_s;
            qs_k += dq_auto_s;
        }

        // H. Accretion / Collection
        // 1. Rain collecting cloud water (qc + qr -> qr)
        if (qr_k > 1.0e-6f && qc_k > 1.0e-7f) {
            float dq_acc_r = qc_k * (1.0f - expf(-2.2f * powf(qr_k, 0.875f) * dt));
            qc_k -= dq_acc_r;
            qr_k += dq_acc_r;
        }
        // 2. Snow collecting cloud water (riming: qc + qs -> qs, strictly supercooled T < 0 °C)
        if (qs_k > 1.0e-6f && qc_k > 1.0e-7f && T < 273.15f) {
            float dq_acc_s = qc_k * (1.0f - expf(-1.8f * powf(qs_k, 0.875f) * dt));
            qc_k -= dq_acc_s;
            qs_k += dq_acc_s;
            th_k += (LF_MELT / (CP * exn)) * dq_acc_s;
            T     = th_k * exn;
        }
        // 3. Snow collecting cloud ice (qi + qs -> qs)
        if (qs_k > 1.0e-6f && qi_k > 1.0e-7f && T < 273.15f) {
            float dq_acc_i = qi_k * (1.0f - expf(-1.5f * powf(qs_k, 0.875f) * dt));
            qi_k -= dq_acc_i;
            qs_k += dq_acc_i;
        }

        // I. Melting of Cloud Ice (qi -> qc) & Falling Snow (qs -> qr) in warm layers (T > 0 °C)
        if (T > 273.15f) {
            float max_melt_tot = (CP * (T - 273.15f)) / LF_MELT;
            if (qi_k > 1.0e-9f && max_melt_tot > 0.0f) {
                float dq_imelt = fminf(qi_k, max_melt_tot);
                qi_k -= dq_imelt;
                qc_k += dq_imelt;
                th_k -= (LF_MELT / (CP * exn)) * dq_imelt;
                T     = th_k * exn;
                max_melt_tot = fmaxf((CP * (T - 273.15f)) / LF_MELT, 0.0f);
            }
            if (qs_k > 1.0e-8f && max_melt_tot > 0.0f) {
                float T_diff = T - 273.15f;
                float frac_smelt = 1.0f - expf(-0.006f * T_diff * dt);
                float dq_melt = fminf(qs_k * frac_smelt, max_melt_tot);
                qs_k -= dq_melt;
                qr_k += dq_melt;
                th_k -= (LF_MELT / (CP * exn)) * dq_melt;
                T     = th_k * exn;
            }
        }

        // J. Freezing of Rain into Snow/Ice in cold air (T < 0 °C)
        if constexpr (true) {
            // Exp 6: Smooth Bigg-style rain freezing below -2 C with exact thermal equilibrium cap (never overshoots 0 C)
            if (T < 271.15f && qr_k > 1.0e-7f) {
                float T_sub = 271.15f - T;
                float max_frz = fmaxf((CP * (273.15f - T)) / LF_MELT, 0.0f);
                float frac_frz = 1.0f - expf(-0.0015f * T_sub * dt);
                float dq_frz = fminf(qr_k * frac_frz, max_frz);
                qr_k -= dq_frz;
                qs_k += dq_frz;
                th_k += (LF_MELT / (CP * exn)) * dq_frz;
                T     = th_k * exn;
            }
        } else {
            if (T < 273.15f && qr_k > 1.0e-7f) {
                float T_sub = 273.15f - T;
                float dq_frz = fminf(qr_k, (0.010f * T_sub * sqrtf(fmaxf(qr_k, 1e-8f))) * dt);
                qr_k -= dq_frz;
                qs_k += dq_frz;
                th_k += (LF_MELT / (CP * exn)) * dq_frz;
                T     = th_k * exn;
            }
        }

        // K. Sub-Cloud Rain Evaporation in unsaturated air
        if constexpr (true) {
            // Exp 6: Physical Marshall-Palmer sub-cloud rain evaporation (Lin et al. 1983 scaled for
            // C320 subgrid precip fraction) with exact wet-bulb psychrometric cap (never overshoots saturation)
            float qsw_cur = qsat_from_es(esat_water(T), p_mid[k]);
            if (qr_k > 1.0e-7f && qv_k < 0.95f * qsw_cur) {
                float dqsat_dT_ev = (LV * qsw_cur) / (461.5f * T * T);
                float psychro = 1.0f + (LV / CP) * dqsat_dT_ev;
                float max_evap = fmaxf((0.95f * qsw_cur - qv_k) / psychro, 0.0f);
                float evap_rate = 0.0038f * (0.95f * qsw_cur - qv_k) * powf(rho_lay[k] * qr_k, 0.525f);
                float dq_revp = fminf(fminf(qr_k, evap_rate * dt), max_evap);
                qr_k -= dq_revp;
                qv_k += dq_revp;
                th_k -= (LV / (CP * exn)) * dq_revp;
                T     = th_k * exn;
            }
        } else {
            if (qr_k > 1.0e-6f && qv_k < 0.90f * qsw) {
                float dq_revp = fminf(qr_k, 0.08f * (0.90f * qsw - qv_k) * sqrtf(qr_k) * (dt / 300.0f));
                qr_k -= dq_revp;
                qv_k += dq_revp;
                th_k -= (LV / (CP * exn)) * dq_revp;
                T     = th_k * exn;
            }
        }

        // L. Sub-Cloud Snow Sublimation in dry air
        if constexpr (true) {
            float qsi_cur = qsat_from_es(esat_ice(T), p_mid[k]);
            if (qs_k > 1.0e-7f && qv_k < 0.95f * qsi_cur && T < 273.15f) {
                float dqsat_dT_sb = (LS_ICE * qsi_cur) / (461.5f * T * T);
                float psychro_sb = 1.0f + (LS_ICE / CP) * dqsat_dT_sb;
                float max_sub = fmaxf((0.95f * qsi_cur - qv_k) / psychro_sb, 0.0f);
                float sub_rate = 0.0024f * (0.95f * qsi_cur - qv_k) * powf(rho_lay[k] * qs_k, 0.525f);
                float dq_ssub = fminf(fminf(qs_k, sub_rate * dt), max_sub);
                qs_k -= dq_ssub;
                qv_k += dq_ssub;
                th_k -= (LS_ICE / (CP * exn)) * dq_ssub;
                T     = th_k * exn;
            }
        } else {
            if (qs_k > 1.0e-6f && qv_k < 0.90f * qsi && T < 273.15f) {
                float dq_ssub = fminf(qs_k, 0.08f * (0.90f * qsi - qv_k) * sqrtf(qs_k) * (dt / 300.0f));
                qs_k -= dq_ssub;
                qv_k += dq_ssub;
                th_k -= (LS_ICE / (CP * exn)) * dq_ssub;
                T     = th_k * exn;
            }
        }

        qv_col[k] = qv_k;
        qc_col[k] = qc_k;
        qi_col[k] = qi_k;
        qr_col[k] = qr_k;
        qs_col[k] = qs_k;
        th_col[k] = th_k;
        T_k[k]    = T;
    }

    // =========================================================================
    // 3. UNCONDITIONALLY STABLE IMPLICIT UPWIND VERTICAL SEDIMENTATION
    //    with in-flight warm-layer melting (prevents warm-weather snowfall)
    // =========================================================================
    // Sub-cycled mass-conserving sedimentation sweep from TOA (k=0) to Surface (k=NZ-1)
    // across 90 thin vertical layers to prevent numerical trapping and over-evaporation
    const int n_sed_sub = 3;
    float dt_sed = dt / static_cast<float>(n_sed_sub);
    float sfc_rain_mm = 0.0f;
    float sfc_snow_mm = 0.0f;

    for (int isub = 0; isub < n_sed_sub; ++isub) {
        float Fin_qr = 0.0f;
        float Fin_qs = 0.0f;
        float Fin_qi = 0.0f;

        for (int k = 0; k < NZ; ++k) {
            float rho     = rho_lay[k];
            float dm      = dm_lay[k];
            float rho_fac = sqrtf(RHO_0 / rho);

            // Terminal fall velocities
            // Exp 6 (C320+): Fix 40.5x Marshall-Palmer prefactor error (841.99 -> 20.81) that clamped 100% of rain to 9.0 m/s!
            float V_r, V_s;
            if constexpr (true) {
                float qr_est = fmaxf(qr_col[k] + Fin_qr * (dt_sed / dm), 1e-8f);
                float qs_est = fmaxf(qs_col[k] + Fin_qs * (dt_sed / dm), 1e-8f);
                V_r = fminf(fmaxf(20.81f * powf(rho * qr_est, 0.2f) * rho_fac, 0.5f), 9.0f);
                V_s = fminf(fmaxf(15.00f * powf(qs_est, 0.25f) * rho_fac, 0.90f), 2.8f);
            } else {
                V_r = fminf(fmaxf(841.99f * powf(fmaxf(qr_col[k], 1e-8f), 0.2f) * rho_fac, 1.0f), 9.0f);
                V_s = fminf(fmaxf(15.00f * powf(fmaxf(qs_col[k], 1e-8f), 0.25f) * rho_fac, 0.90f), 2.8f);
            }
            float V_i = fminf(fmaxf(0.15f * rho_fac, 0.05f), 0.5f);

            // In-flight melting of incoming snow/ice when entering warm layers (T > 0 °C)
            // before computing outgoing solid flux, conserving latent heat of fusion.
            float qs_in = qs_col[k] + Fin_qs * (dt_sed / dm);
            float qi_in = qi_col[k] + Fin_qi * (dt_sed / dm);
            float qr_in = qr_col[k] + Fin_qr * (dt_sed / dm);

            if (T_k[k] > 273.15f && (qs_in > 1.0e-9f || qi_in > 1.0e-9f)) {
                float T_diff = T_k[k] - 273.15f;
                float max_melt = (CP * T_diff) / LF_MELT;
                // Cloud ice melts rapidly above 0 °C
                if (qi_in > 1.0e-9f && max_melt > 0.0f) {
                    float dm_i = fminf(qi_in, max_melt);
                    qi_in -= dm_i;
                    qr_in += dm_i;
                    th_col[k] -= (LF_MELT / (CP * exner[k])) * dm_i;
                    T_k[k]     = th_col[k] * exner[k];
                    max_melt   = fmaxf((CP * (T_k[k] - 273.15f)) / LF_MELT, 0.0f);
                }
                // Falling snow melts exponentially in warm melting layer (bright band)
                if (qs_in > 1.0e-9f && max_melt > 0.0f) {
                    float frac_m = 1.0f - expf(-0.008f * (T_k[k] - 273.15f) * dt_sed);
                    float dm_s = fminf(qs_in * frac_m, max_melt);
                    qs_in -= dm_s;
                    qr_in += dm_s;
                    th_col[k] -= (LF_MELT / (CP * exner[k])) * dm_s;
                    T_k[k]     = th_col[k] * exner[k];
                }
                // Re-evaluate V_r if newly melted rain entered a dry layer
                if (qr_in > 1.0e-7f) {
                    if constexpr (true) {
                        V_r = fminf(fmaxf(20.81f * powf(rho * qr_in, 0.2f) * rho_fac, 0.5f), 9.0f);
                    } else {
                        V_r = fminf(fmaxf(841.99f * powf(qr_in, 0.2f) * rho_fac, 1.0f), 9.0f);
                    }
                }
            }

            // Courant numbers for implicit sweep
            float Cr = (rho * V_r * dt_sed) / dm;
            float Cs = (rho * V_s * dt_sed) / dm;
            float Ci = (rho * V_i * dt_sed) / dm;

            // Implicit update: unconditionally positive definite and strictly conservative
            qr_col[k] = qr_in / (1.0f + Cr);
            qs_col[k] = qs_in / (1.0f + Cs);
            qi_col[k] = qi_in / (1.0f + Ci);

            // Flux to next lower layer
            Fin_qr = rho * V_r * qr_col[k];
            Fin_qs = rho * V_s * qs_col[k];
            Fin_qi = rho * V_i * qi_col[k];
        }

        // Surface Precipitation Accumulation (kg/m2 = mm liquid or mm SWE solid)
        // Smooth warm-surface melt guard across +0.5 .. +2.0 °C prevents any residual solid fallout in warm air
        float solid_sfc = (Fin_qs + Fin_qi) * dt_sed;
        float rain_sfc  = Fin_qr * dt_sed;
        float T_bot_sfc = T_k[NZ - 1];
        if (solid_sfc > 0.0f && T_bot_sfc > 273.65f) {
            float f_melt_sfc   = fminf((T_bot_sfc - 273.65f) / 1.5f, 1.0f);
            // Thermal cap prevents warm-surface melt guard from cooling lowest layer below 0 C
            float max_melt_sfc = fmaxf((CP * (T_bot_sfc - 273.15f) * fmaxf(dm_lay[NZ - 1], 1.0f)) / LF_MELT, 0.0f);
            float melted       = fminf(solid_sfc * f_melt_sfc, max_melt_sfc);
            solid_sfc -= melted;
            rain_sfc  += melted;
            float dth_mlt = (LF_MELT / (CP * exner[NZ - 1])) * (melted / fmaxf(dm_lay[NZ - 1], 1.0f));
            th_col[NZ - 1] -= dth_mlt;
            T_k[NZ - 1]     = th_col[NZ - 1] * exner[NZ - 1];
        }
        sfc_rain_mm += rain_sfc;
        sfc_snow_mm += solid_sfc;
    }

    // 4. Write back updated columns
    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        theta[idx3] = th_col[k];
        qv[idx3]    = qv_col[k];
        st_hydro(qc, idx3, qc_col[k]);
        if (qi != nullptr) st_hydro(qi, idx3, qi_col[k]);
        if (qr != nullptr) st_hydro(qr, idx3, qr_col[k]);
        if (qs != nullptr) st_hydro(qs, idx3, qs_col[k]);
    }

    if (rain_nc != nullptr) rain_nc[idx2] += sfc_rain_mm;
    if (snow_nc != nullptr) snow_nc[idx2] += sfc_snow_mm;
}

// =============================================================================
// BACKWARDS-COMPATIBLE KESSLER KERNEL
// =============================================================================
__device__ inline float calc_qsat_mixed_legacy(float T, float p, float& L_eff) {
    float Tc = fminf(fmaxf(T - 273.15f, -85.0f), 50.0f);
    float es_w = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    float es_i = 611.2f * expf((21.8745584f * Tc) / (Tc + 265.5f));
    float w_liq = fminf(fmaxf((T - 253.15f) / 20.0f, 0.0f), 1.0f);
    float es    = w_liq * es_w + (1.0f - w_liq) * es_i;
    L_eff       = w_liq * LV   + (1.0f - w_liq) * LS_ICE;
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

extern "C" __global__ void microphysics_kessler_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ qc,
    float* __restrict__ rain_nc,
    float dt_micro
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];
    float precip_flux_mm = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_half_top = A_half[k]     + B_half[k]     * ps_val;
        float p_half_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_mid      = 0.5f * (p_half_top + p_half_bot);
        float dp_lay     = p_half_bot - p_half_top;
        float dm_lay     = dp_lay / GRAV;

        float exner  = powf(p_mid / P_REF, KAPPA);
        float th_val = theta[idx3];
        float T_k    = th_val * exner;
        float qv_val = fmaxf(qv[idx3], 0.0f);
        float qc_val = fmaxf(qc[idx3], 0.0f);

        float L_eff;
        float qsat    = calc_qsat_mixed_legacy(T_k, p_mid, L_eff);
        float psychro = 1.0f + (L_eff * L_eff * qsat) / (CP * RV * T_k * T_k);

        if (qv_val > qsat) {
            const float tau_cond = 600.0f;
            float alpha_cond = 1.0f - expf(-dt_micro / tau_cond);
            float dq_cond = alpha_cond * ((qv_val - qsat) / psychro);
            qv_val -= dq_cond;
            qc_val += dq_cond;
            th_val += (L_eff / (CP * exner)) * dq_cond;
            T_k     = th_val * exner;
        } else if (qc_val > 1.0e-9f && qv_val < qsat) {
            const float tau_evap = 600.0f;
            float alpha_evap = 1.0f - expf(-dt_micro / tau_evap);
            float dq_evap = fminf(qc_val, alpha_evap * ((qsat - qv_val) / psychro));
            qc_val -= dq_evap;
            qv_val += dq_evap;
            th_val -= (L_eff / (CP * exner)) * dq_evap;
            T_k     = th_val * exner;
        }

        if (precip_flux_mm > 1.0e-5f && qv_val < 0.85f * qsat && qc_val < 1.0e-5f) {
            float dq_deficit = (0.85f * qsat - qv_val) / psychro;
            float max_evap_q = (precip_flux_mm / dm_lay) * 0.20f;
            float dq_rain_ev = fminf(dq_deficit * (dt_micro / 1800.0f), max_evap_q);
            qv_val += dq_rain_ev;
            th_val -= (L_eff / (CP * exner)) * dq_rain_ev;
            precip_flux_mm = fmaxf(0.0f, precip_flux_mm - dq_rain_ev * dm_lay);
        }

        float w_liq   = fminf(fmaxf((T_k - 253.15f) / 20.0f, 0.0f), 1.0f);
        float qc_crit = w_liq * 0.00025f + (1.0f - w_liq) * 0.00008f;

        if (qc_val > qc_crit) {
            const float tau_auto = 1500.0f;
            float dq_auto = (qc_val - qc_crit) * (1.0f - expf(-dt_micro / tau_auto));
            qc_val         -= dq_auto;
            precip_flux_mm += dq_auto * dm_lay;
        }

        if (precip_flux_mm > 0.01f && qc_val > 1.0e-6f) {
            float dq_accr = qc_val * (1.0f - expf(-0.0005f * precip_flux_mm * dt_micro));
            qc_val         -= dq_accr;
            precip_flux_mm += dq_accr * dm_lay;
        }

        if (w_liq < 0.5f && qc_val > 1.0e-7f) {
            const float tau_sed = 3600.0f;
            float dq_sed = qc_val * (1.0f - expf(-dt_micro / tau_sed));
            qc_val         -= dq_sed;
            precip_flux_mm += dq_sed * dm_lay;
        }

        theta[idx3] = th_val;
        qv[idx3]    = qv_val;
        qc[idx3]    = qc_val;
    }

    rain_nc[idx2] += precip_flux_mm;
}
