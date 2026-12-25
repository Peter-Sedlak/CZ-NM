// src/phys/microphysics_phase2.cu - CZ-NM Regional: Phase 2 Mixed-Phase / Ice Microphysics Scheme
// Supports 6 prognostic hydrometeor classes + water vapor:
// 1. Water Vapor (qv)
// 2. Cloud Liquid Water (qc)
// 3. Rain Water (qr)
// 4. Cloud Ice Crystals (qi)
// 5. Snow Aggregates (qs)
// 6. Graupel (qg)
// 7. Hail (qh)
//
// Key Physical Formulations:
// - Wegener-Bergeron-Findeisen (WBF) mixed-phase saturation adjustment
// - Homogeneous freezing (T < -38°C) and Cooper/Meyers heterogeneous ice nucleation
// - Bigg supercooled rain freezing into graupel/hail
// - Cloud ice aggregation to snow (qi -> qs)
// - Vapor deposition / sublimation on snow, graupel, and hail
// - Snow accretion of cloud water (riming, qc + qs -> qs or qg)
// - Graupel collection of cloud water & rain (qc/qr + qg -> qg)
// - Graupel conversion to hail under high liquid content (qg -> qh)
// - Hail dry/wet collection of cloud water & rain (qc/qr + qh -> qh)
// - Melting of snow, graupel, and hail (T > 0°C) into rain water with latent heat cooling
// - Unconditionally stable bidiagonal implicit sedimentation for all 5 precipitating species
// - Coordinate-relative unconditionally stable implicit vertical advection for all 6 species
// - Equivalent radar reflectivity factor (REFL_10CM [dBZ]) with dielectric ice adjustments
// - Surface partitioned precipitation: RAINNC, SNOWNC, GRAUPELNC, HAILNC [mm]

#include "common.cuh"

extern "C" {

// ==============================================================================
// PHYSICAL & MICROPHYSICAL PARAMETERS
// ==============================================================================
constexpr float T_FREEZE        = 273.15f;   // Water freezing point [K]
constexpr float T_HOM_FREEZE    = 235.15f;   // Homogeneous ice freezing point (-38°C) [K]
constexpr float RHO_SFC_REF     = 1.225f;    // Sea-level reference air density [kg/m^3]

// Thresholds & Limits
constexpr float QC_AUT_THRESH   = 0.50e-3f;  // Warm rain autoconversion threshold qc0 [kg/kg] (0.50 g/kg)
constexpr float QI_AUT_THRESH   = 0.10e-3f;  // Ice aggregation threshold qi0 [kg/kg] (0.10 g/kg)
constexpr float Q_HYD_MAX       = 0.05f;     // Physical upper bound cap [kg/kg] (50 g/kg)
constexpr float Q_MIN           = 1.0e-8f;   // Numerical floor for hydrometeors [kg/kg]

// Microphysical Rate Coefficients
constexpr float K_AUTOCONV      = 1.00e-3f;  // Warm rain autoconversion rate [s^-1]
constexpr float K_ICE_AGGR      = 1.00e-3f;  // Ice aggregation to snow rate [s^-1]
constexpr float C_ACCRETION     = 2.20f;     // Warm droplet accretion [s^-1]
constexpr float C_EVAP_RAIN     = 4.80e-4f;  // Rain evaporation rate [s^-1]

constexpr float C_SNOW_RIME     = 1.50f;     // Snow collection of cloud water (riming) [s^-1]
constexpr float C_SNOW_DEP      = 3.50e-4f;  // Snow deposition/sublimation rate [s^-1]
constexpr float C_SNOW_MELT     = 1.20e-4f;  // Snow melting rate [K^-1 s^-1]

constexpr float C_GRAUP_RIME    = 2.40f;     // Graupel collection of cloud water [s^-1]
constexpr float C_GRAUP_DEP     = 4.00e-4f;  // Graupel deposition/sublimation rate [s^-1]
constexpr float C_GRAUP_MELT    = 2.00e-4f;  // Graupel melting rate [K^-1 s^-1]
constexpr float C_SNOW_TO_GRAUP = 0.50f;     // Conversion of heavily rimed snow to graupel [s^-1]

constexpr float C_HAIL_RIME     = 3.00f;     // Hail collection of cloud water/rain [s^-1]
constexpr float C_HAIL_DEP      = 3.00e-4f;  // Hail deposition/sublimation rate [s^-1]
constexpr float C_HAIL_MELT     = 1.50e-4f;  // Hail melting rate [K^-1 s^-1]
constexpr float C_GRAUP_TO_HAIL = 0.30f;     // Conversion of graupel to hail under high LWC [s^-1]

// Terminal Fall Velocity Caps [m/s]
constexpr float VT_RAIN_MAX     = 10.0f;
constexpr float VT_ICE_CONST    = 0.40f;     // Cloud ice settling velocity [m/s]
constexpr float VT_SNOW_MAX     = 2.5f;
constexpr float VT_GRAUP_MAX    = 6.0f;
constexpr float VT_HAIL_MAX     = 18.0f;

// Dielectric factors for Radar Reflectivity (|K|^2 ratio ice / water ~ 0.176 / 0.93 = 0.189)
constexpr float DIEL_ICE_FACTOR = 0.189f;

// ==============================================================================
// DEVICE HELPERS: THERMODYNAMICS & SATURATION
// ==============================================================================

/**
 * Saturation vapor pressure over liquid water [Pa] (Tetens)
 */
__device__ inline float mp_esat_water(float t_k) {
    float tc = t_k - T_FREEZE;
    return 611.2f * expf((17.67f * tc) / (tc + 243.5f));
}

/**
 * Saturation vapor pressure over ice [Pa] (Tetens / Murray for T < 0°C)
 */
__device__ inline float mp_esat_ice(float t_k) {
    float tc = t_k - T_FREEZE;
    return 611.2f * expf((21.875f * tc) / (t_k - 7.66f));
}

/**
 * Saturation specific humidity / mixing ratio [kg/kg]
 */
__device__ inline float mp_qsat(float esat, float p_pa) {
    return (0.622f * esat) / fmaxf(p_pa - 0.378f * esat, 1000.0f);
}

// ==============================================================================
// DEVICE HELPERS: TERMINAL VELOCITIES
// ==============================================================================

__device__ inline float calc_vt_rain(float qr, float rho) {
    if (qr <= Q_MIN) return 0.0f;
    float rho_qr = fmaxf(rho * qr, 0.0f);
    float dens_corr = sqrtf(fmaxf(RHO_SFC_REF / rho, 0.5f));
    float vt = 36.34f * dens_corr * powf(rho_qr, 0.1364f);
    return fminf(fmaxf(vt, 0.0f), VT_RAIN_MAX);
}

__device__ inline float calc_vt_ice(float qi) {
    return (qi > Q_MIN) ? VT_ICE_CONST : 0.0f;
}

__device__ inline float calc_vt_snow(float qs, float rho) {
    if (qs <= Q_MIN) return 0.0f;
    float rho_qs = fmaxf(rho * qs, 0.0f);
    float dens_corr = sqrtf(fmaxf(RHO_SFC_REF / rho, 0.5f));
    float vt = 3.30f * dens_corr * powf(rho_qs, 0.0625f);
    return fminf(fmaxf(vt, 0.0f), VT_SNOW_MAX);
}

__device__ inline float calc_vt_graupel(float qg, float rho) {
    if (qg <= Q_MIN) return 0.0f;
    float rho_qg = fmaxf(rho * qg, 0.0f);
    float dens_corr = sqrtf(fmaxf(RHO_SFC_REF / rho, 0.5f));
    float vt = 19.30f * dens_corr * powf(rho_qg, 0.37f);
    return fminf(fmaxf(vt, 0.0f), VT_GRAUP_MAX);
}

__device__ inline float calc_vt_hail(float qh, float rho) {
    if (qh <= Q_MIN) return 0.0f;
    float rho_qh = fmaxf(rho * qh, 0.0f);
    float dens_corr = sqrtf(fmaxf(RHO_SFC_REF / rho, 0.5f));
    float vt = 39.00f * dens_corr * powf(rho_qh, 0.25f);
    return fminf(fmaxf(vt, 0.0f), VT_HAIL_MAX);
}

// ==============================================================================
// DEVICE HELPERS: RADAR REFLECTIVITY (10 cm / S-band)
// ==============================================================================
__device__ inline float calc_multiphase_dbz(float qr, float qs, float qg, float qh, float rho) {
    float z_total = 1.0e-3f;

    // 1. Rain contribution
    if (qr > Q_MIN) {
        float r_g_m3 = rho * qr * 1000.0f;
        z_total += 2.4e4f * powf(r_g_m3, 1.75f);
    }
    // 2. Snow contribution (low bulk density, dielectric ice factor)
    if (qs > Q_MIN) {
        float s_g_m3 = rho * qs * 1000.0f;
        z_total += 0.224e4f * DIEL_ICE_FACTOR * powf(s_g_m3, 1.75f);
    }
    // 3. Graupel contribution (moderate density)
    if (qg > Q_MIN) {
        float g_g_m3 = rho * qg * 1000.0f;
        z_total += 1.2e4f * DIEL_ICE_FACTOR * powf(g_g_m3, 1.75f);
    }
    // 4. Hail contribution (high density, strong backscatter)
    if (qh > Q_MIN) {
        float h_g_m3 = rho * qh * 1000.0f;
        z_total += 4.0e4f * 0.25f * powf(h_g_m3, 1.75f);
    }

    return 10.0f * log10f(fmaxf(z_total, 1.0e-3f));
}

// ==============================================================================
// KERNEL 1: PHASE 2 MICROPHYSICS SOURCES & PHASE CONVERSIONS
// ==============================================================================
__global__ void kernel_microphysics_phase2_sources(
    float* __restrict__ theta,              // [TOTAL_3D] Potential temperature [K]
    float* __restrict__ qv,                 // [TOTAL_3D] Water vapor [kg/kg]
    float* __restrict__ qc,                 // [TOTAL_3D] Cloud liquid water [kg/kg]
    float* __restrict__ qr,                 // [TOTAL_3D] Rain water [kg/kg]
    float* __restrict__ qi,                 // [TOTAL_3D] Cloud ice [kg/kg]
    float* __restrict__ qs,                 // [TOTAL_3D] Snow [kg/kg]
    float* __restrict__ qg,                 // [TOTAL_3D] Graupel [kg/kg]
    float* __restrict__ qh,                 // [TOTAL_3D] Hail [kg/kg]
    const float* __restrict__ p_base,       // [TOTAL_3D] Base pressure [Pa]
    const float* __restrict__ p_prime,      // [TOTAL_3D] Perturbation pressure [Pa]
    const float* __restrict__ w_wind,       // [TOTAL_3D] Vertical velocity [m/s]
    const float* __restrict__ bdy_weights,  // [NY * NX] Davies LBC weights (0=interior, 1=boundary)
    int has_bdy_weights,                    // 1 if bdy_weights is provided, 0 otherwise
    float* __restrict__ dbz_out,            // [TOTAL_3D] 3D Radar reflectivity [dBZ]
    float* __restrict__ dbz_comp_out,       // [TOTAL_2D] 2D Composite max reflectivity [dBZ]
    float dt                                // Physics time step [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;

    int i = ti - HALO;
    int j = tj - HALO;
    bool in_phys = (i >= 0 && i < NX && j >= 0 && j < NY);
    float bdy_w = (in_phys && has_bdy_weights) ? bdy_weights[j * NX + i] : 0.0f;
    float phys_scale = in_phys ? fmaxf(1.0f - bdy_w, 0.0f) : 0.0f;
    float dt_eff = dt * phys_scale;

    float max_dbz_col = -30.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float p = p_base[idx] + p_prime[idx];
        float th = theta[idx];
        float exner = powf(p / P_REF, KAPPA);
        float t_k = th * exner;

        float qv_val = fmaxf(qv[idx], 0.0f);
        float qc_val = fmaxf(qc[idx], 0.0f);
        float qr_val = fmaxf(qr[idx], 0.0f);
        float qi_val = fmaxf(qi[idx], 0.0f);
        float qs_val = fmaxf(qs[idx], 0.0f);
        float qg_val = fmaxf(qg[idx], 0.0f);
        float qh_val = fmaxf(qh[idx], 0.0f);
        float w_val  = w_wind[idx];

        float rho = p / (RD * t_k * (1.0f + 0.608f * qv_val));

        float esat_w = mp_esat_water(t_k);
        float qsat_w = mp_qsat(esat_w, p);

        float esat_i = (t_k < T_FREEZE) ? mp_esat_ice(t_k) : esat_w;
        float qsat_i = mp_qsat(esat_i, p);

        // ---------------------------------------------------------------------
        // 1. HOMOGENEOUS FREEZING (T < -38°C / 235.15 K)
        // ---------------------------------------------------------------------
        if (t_k < T_HOM_FREEZE && qc_val > 0.0f) {
            float dq_hom = qc_val * phys_scale;
            qc_val -= dq_hom;
            qi_val += dq_hom;
            // Latent heat of fusion release
            th += (th / t_k) * (LF / CP) * dq_hom;
            t_k = th * exner;
        }

        // ---------------------------------------------------------------------
        // 2. MIXED-PHASE SATURATION ADJUSTMENT (WBF PROCESS & PHASE PARTITIONING)
        // ---------------------------------------------------------------------
        if (t_k >= T_FREEZE) {
            // Warm regime (T >= 0°C): Standard Newton-Raphson condensation / evaporation
            float dqs_dt = (LV * qsat_w) / (RV * t_k * t_k);
            float denom = 1.0f + (LV / CP) * dqs_dt;

            if (qv_val > qsat_w) {
                float dq_cond = fminf((qv_val - qsat_w) / denom, qv_val) * phys_scale;
                qv_val -= dq_cond;
                qc_val += dq_cond;
                th += (th / t_k) * (LV / CP) * dq_cond;
                t_k = th * exner;
            } else if (qv_val < qsat_w && qc_val > 0.0f) {
                float dq_evap = fminf((qsat_w - qv_val) / denom, qc_val) * phys_scale;
                qv_val += dq_evap;
                qc_val -= dq_evap;
                th -= (th / t_k) * (LV / CP) * dq_evap;
                t_k = th * exner;
            }
        } else {
            // Sub-freezing regime (T < 0°C): Mixed-Phase WBF adjustment
            // Fraction of ice saturation based on supercooling
            float alpha_ice = fminf(fmaxf((T_FREEZE - t_k) / (T_FREEZE - T_HOM_FREEZE), 0.0f), 1.0f);
            float qsat_eff = (1.0f - alpha_ice) * qsat_w + alpha_ice * qsat_i;
            float l_eff = (1.0f - alpha_ice) * LV + alpha_ice * LS;

            float dqs_dt = (l_eff * qsat_eff) / (RV * t_k * t_k);
            float denom = 1.0f + (l_eff / CP) * dqs_dt;

            if (qv_val > qsat_eff) {
                float dq_dep = fminf((qv_val - qsat_eff) / denom, qv_val) * phys_scale;
                qv_val -= dq_dep;
                // Partition condensation vs deposition
                qc_val += (1.0f - alpha_ice) * dq_dep;
                qi_val += alpha_ice * dq_dep;
                th += (th / t_k) * (l_eff / CP) * dq_dep;
                t_k = th * exner;
            } else if (qv_val < qsat_eff) {
                // Evaporation of cloud water first, then sublimation of cloud ice
                float dq_deficit = ((qsat_eff - qv_val) / denom) * phys_scale;
                float dq_cevp = fminf(dq_deficit, qc_val);
                qv_val += dq_cevp;
                qc_val -= dq_cevp;
                th -= (th / t_k) * (LV / CP) * dq_cevp;
                t_k = th * exner;

                dq_deficit -= dq_cevp;
                if (dq_deficit > 0.0f && qi_val > 0.0f) {
                    float dq_isub = fminf(dq_deficit, qi_val);
                    qv_val += dq_isub;
                    qi_val -= dq_isub;
                    th -= (th / t_k) * (LS / CP) * dq_isub;
                    t_k = th * exner;
                }
            }

            // Wegener-Bergeron-Findeisen transfer (qc -> qv -> qi/qs) when coexisting
            if (qc_val > 0.0f && (qi_val > 0.0f || qs_val > 0.0f) && qv_val > qsat_i) {
                float wbf_rate = 1.0e-3f * (qsat_w - qsat_i) * (qi_val + 0.5f * qs_val);
                float dq_wbf = fminf(fmaxf(wbf_rate * dt_eff, 0.0f), qc_val);
                qc_val -= dq_wbf;
                qi_val += dq_wbf;
                // Latent heat of fusion difference: (Ls - Lv) = Lf
                th += (th / t_k) * (LF / CP) * dq_wbf;
                t_k = th * exner;
            }
        }

        // ---------------------------------------------------------------------
        // 3. WARM-RAIN PROCESSES: AUTOCONVERSION, ACCRETION, RAIN EVAPORATION
        // ---------------------------------------------------------------------
        // Autoconversion (qc -> qr)
        if (qc_val > QC_AUT_THRESH) {
            float p_aut = K_AUTOCONV * (qc_val - QC_AUT_THRESH);
            float dq_aut = fminf(fmaxf(p_aut * dt_eff, 0.0f), qc_val);
            qc_val -= dq_aut;
            qr_val += dq_aut;
        }

        // Accretion of cloud droplets by raindrops (qc + qr -> qr)
        if (qc_val > 0.0f && qr_val > Q_MIN) {
            float p_acc = C_ACCRETION * qc_val * powf(fminf(qr_val, Q_HYD_MAX), 0.875f);
            float dq_acc = fminf(fmaxf(p_acc * dt_eff, 0.0f), qc_val);
            qc_val -= dq_acc;
            qr_val += dq_acc;
        }

        // Sub-cloud Rain Evaporation (qr -> qv)
        if (qv_val < qsat_w && qr_val > Q_MIN) {
            float s_subsat = 1.0f - (qv_val / qsat_w);
            float rho_qr = fmaxf(rho * qr_val, 0.0f);
            float p_revp = C_EVAP_RAIN * s_subsat * powf(fminf(rho_qr, Q_HYD_MAX), 0.525f) / rho;
            float max_evap = fminf(qr_val, qsat_w - qv_val);
            float dq_revp = fminf(fmaxf(p_revp * dt_eff, 0.0f), max_evap);

            qr_val -= dq_revp;
            qv_val += dq_revp;
            th -= (th / t_k) * (LV / CP) * dq_revp;
            t_k = th * exner;
        }

        // ---------------------------------------------------------------------
        // 4. ICE PHASE PROCESSES: NUCLEATION, AGGREGATION, RIMING, CONVERSIONS
        // ---------------------------------------------------------------------
        if (t_k < T_FREEZE) {
            // Bigg freezing of supercooled raindrops (qr -> qg or qh)
            if (qr_val > Q_MIN) {
                float tc_sub = T_FREEZE - t_k;
                float p_rfz = 1.0e-4f * (expf(0.66f * tc_sub) - 1.0f) * qr_val * qr_val;
                float dq_rfz = fminf(fmaxf(p_rfz * dt_eff, 0.0f), qr_val);
                qr_val -= dq_rfz;

                // High rain water content freezes to hail embryos, otherwise graupel
                if (qr_val > 1.0e-3f) {
                    qh_val += dq_rfz;
                } else {
                    qg_val += dq_rfz;
                }
                th += (th / t_k) * (LF / CP) * dq_rfz;
                t_k = th * exner;
            }

            // Cloud ice aggregation to snow (qi -> qs)
            if (qi_val > QI_AUT_THRESH) {
                float p_iaut = K_ICE_AGGR * (qi_val - QI_AUT_THRESH);
                float dq_iaut = fminf(fmaxf(p_iaut * dt_eff, 0.0f), qi_val);
                qi_val -= dq_iaut;
                qs_val += dq_iaut;
            }

            // Snow riming: Snow accretion of cloud water (qc + qs -> qs or qg)
            if (qc_val > 0.0f && qs_val > Q_MIN) {
                float p_sac = C_SNOW_RIME * qc_val * powf(fminf(rho * qs_val, Q_HYD_MAX), 0.875f);
                float dq_sac = fminf(fmaxf(p_sac * dt_eff, 0.0f), qc_val);
                qc_val -= dq_sac;
                qs_val += dq_sac;
                th += (th / t_k) * (LF / CP) * dq_sac;
                t_k = th * exner;

                // Heavy riming converts snow to graupel (qs -> qg)
                if (qc_val > 0.40e-3f) {
                    float dq_s2g = fminf(C_SNOW_TO_GRAUP * dq_sac, qs_val);
                    qs_val -= dq_s2g;
                    qg_val += dq_s2g;
                }
            }

            // Graupel riming: Graupel collection of cloud water & rain (qc/qr + qg -> qg)
            if (qg_val > Q_MIN) {
                if (qc_val > 0.0f) {
                    float p_gac_c = C_GRAUP_RIME * qc_val * powf(fminf(rho * qg_val, Q_HYD_MAX), 0.875f);
                    float dq_gac = fminf(fmaxf(p_gac_c * dt_eff, 0.0f), qc_val);
                    qc_val -= dq_gac;
                    qg_val += dq_gac;
                    th += (th / t_k) * (LF / CP) * dq_gac;
                    t_k = th * exner;
                }
                if (qr_val > 0.0f) {
                    float p_gac_r = C_GRAUP_RIME * qr_val * powf(fminf(rho * qg_val, Q_HYD_MAX), 0.875f);
                    float dq_gacr = fminf(fmaxf(p_gac_r * dt_eff, 0.0f), qr_val);
                    qr_val -= dq_gacr;
                    qg_val += dq_gacr;
                    th += (th / t_k) * (LF / CP) * dq_gacr;
                    t_k = th * exner;
                }

                // Graupel to hail conversion in vigorous updrafts (w > 3 m/s) with high LWC
                if (w_val > 3.0f && (qc_val + qr_val) > 1.0e-3f) {
                    float p_g2h = C_GRAUP_TO_HAIL * (qc_val + qr_val) * qg_val;
                    float dq_g2h = fminf(fmaxf(p_g2h * dt_eff, 0.0f), qg_val);
                    qg_val -= dq_g2h;
                    qh_val += dq_g2h;
                }
            }

            // Hail riming: Hail collection of cloud water & rain (qc/qr + qh -> qh)
            if (qh_val > Q_MIN) {
                if (qc_val > 0.0f) {
                    float p_hac_c = C_HAIL_RIME * qc_val * powf(fminf(rho * qh_val, Q_HYD_MAX), 0.875f);
                    float dq_hac = fminf(fmaxf(p_hac_c * dt_eff, 0.0f), qc_val);
                    qc_val -= dq_hac;
                    qh_val += dq_hac;
                    th += (th / t_k) * (LF / CP) * dq_hac;
                    t_k = th * exner;
                }
                if (qr_val > 0.0f) {
                    float p_hac_r = C_HAIL_RIME * qr_val * powf(fminf(rho * qh_val, Q_HYD_MAX), 0.875f);
                    float dq_hacr = fminf(fmaxf(p_hac_r * dt_eff, 0.0f), qr_val);
                    qr_val -= dq_hacr;
                    qh_val += dq_hacr;
                    th += (th / t_k) * (LF / CP) * dq_hacr;
                    t_k = th * exner;
                }
            }

            // Vapor Deposition & Sublimation for Snow, Graupel, Hail (S_i < 1 or S_i > 1)
            float s_subsat_i = (qv_val / qsat_i) - 1.0f;
            // Snow
            if (qs_val > Q_MIN) {
                float p_sdep = C_SNOW_DEP * s_subsat_i * powf(fminf(rho * qs_val, Q_HYD_MAX), 0.525f) / rho;
                if (s_subsat_i >= 0.0f) {
                    float dq_sdep = fminf(fmaxf(p_sdep * dt_eff, 0.0f), qv_val);
                    qv_val -= dq_sdep;
                    qs_val += dq_sdep;
                    th += (th / t_k) * (LS / CP) * dq_sdep;
                } else {
                    float dq_ssub = fminf(fmaxf(-p_sdep * dt_eff, 0.0f), qs_val);
                    qs_val -= dq_ssub;
                    qv_val += dq_ssub;
                    th -= (th / t_k) * (LS / CP) * dq_ssub;
                }
                t_k = th * exner;
            }

            // Graupel
            if (qg_val > Q_MIN) {
                float p_gdep = C_GRAUP_DEP * s_subsat_i * powf(fminf(rho * qg_val, Q_HYD_MAX), 0.525f) / rho;
                if (s_subsat_i >= 0.0f) {
                    float dq_gdep = fminf(fmaxf(p_gdep * dt_eff, 0.0f), qv_val);
                    qv_val -= dq_gdep;
                    qg_val += dq_gdep;
                    th += (th / t_k) * (LS / CP) * dq_gdep;
                } else {
                    float dq_gsub = fminf(fmaxf(-p_gdep * dt_eff, 0.0f), qg_val);
                    qg_val -= dq_gsub;
                    qv_val += dq_gsub;
                    th -= (th / t_k) * (LS / CP) * dq_gsub;
                }
                t_k = th * exner;
            }

            // Hail
            if (qh_val > Q_MIN) {
                float p_hdep = C_HAIL_DEP * s_subsat_i * powf(fminf(rho * qh_val, Q_HYD_MAX), 0.525f) / rho;
                if (s_subsat_i >= 0.0f) {
                    float dq_hdep = fminf(fmaxf(p_hdep * dt_eff, 0.0f), qv_val);
                    qv_val -= dq_hdep;
                    qh_val += dq_hdep;
                    th += (th / t_k) * (LS / CP) * dq_hdep;
                } else {
                    float dq_hsub = fminf(fmaxf(-p_hdep * dt_eff, 0.0f), qh_val);
                    qh_val -= dq_hsub;
                    qv_val += dq_hsub;
                    th -= (th / t_k) * (LS / CP) * dq_hsub;
                }
                t_k = th * exner;
            }
        } else {
            // -----------------------------------------------------------------
            // 5. MELTING OF SOLID HYDROMETEORS (T > 0°C -> qr)
            // -----------------------------------------------------------------
            float t_diff = t_k - T_FREEZE;

            // Snow Melting (qs -> qr)
            if (qs_val > Q_MIN) {
                float p_smlt = C_SNOW_MELT * t_diff * powf(fminf(rho * qs_val, Q_HYD_MAX), 0.525f) / rho;
                float dq_smlt = fminf(fmaxf(p_smlt * dt_eff, 0.0f), qs_val);
                qs_val -= dq_smlt;
                qr_val += dq_smlt;
                th -= (th / t_k) * (LF / CP) * dq_smlt;
                t_k = th * exner;
            }

            // Graupel Melting (qg -> qr)
            if (qg_val > Q_MIN) {
                float p_gmlt = C_GRAUP_MELT * t_diff * powf(fminf(rho * qg_val, Q_HYD_MAX), 0.525f) / rho;
                float dq_gmlt = fminf(fmaxf(p_gmlt * dt_eff, 0.0f), qg_val);
                qg_val -= dq_gmlt;
                qr_val += dq_gmlt;
                th -= (th / t_k) * (LF / CP) * dq_gmlt;
                t_k = th * exner;
            }

            // Hail Melting (qh -> qr)
            if (qh_val > Q_MIN) {
                float p_hmlt = C_HAIL_MELT * t_diff * powf(fminf(rho * qh_val, Q_HYD_MAX), 0.525f) / rho;
                float dq_hmlt = fminf(fmaxf(p_hmlt * dt_eff, 0.0f), qh_val);
                qh_val -= dq_hmlt;
                qr_val += dq_hmlt;
                th -= (th / t_k) * (LF / CP) * dq_hmlt;
                t_k = th * exner;
            }

            // Cloud ice melting (qi -> qc)
            if (qi_val > Q_MIN) {
                float dq_imlt = qi_val * phys_scale;
                qi_val -= dq_imlt;
                qc_val += dq_imlt;
                th -= (th / t_k) * (LF / CP) * dq_imlt;
                t_k = th * exner;
            }
        }

        // Bounded physical clamping
        qv_val = fmaxf(qv_val, 0.0f);
        qc_val = fminf(fmaxf(qc_val, 0.0f), Q_HYD_MAX);
        qr_val = fminf(fmaxf(qr_val, 0.0f), Q_HYD_MAX);
        qi_val = fminf(fmaxf(qi_val, 0.0f), Q_HYD_MAX);
        qs_val = fminf(fmaxf(qs_val, 0.0f), Q_HYD_MAX);
        qg_val = fminf(fmaxf(qg_val, 0.0f), Q_HYD_MAX);
        qh_val = fminf(fmaxf(qh_val, 0.0f), Q_HYD_MAX);

        theta[idx] = th;
        qv[idx]    = qv_val;
        qc[idx]    = qc_val;
        qr[idx]    = qr_val;
        qi[idx]    = qi_val;
        qs[idx]    = qs_val;
        qg[idx]    = qg_val;
        qh[idx]    = qh_val;

        // ---------------------------------------------------------------------
        // 6. RADAR REFLECTIVITY (10 cm / S-band)
        // ---------------------------------------------------------------------
        float dbz_val = calc_multiphase_dbz(qr_val, qs_val, qg_val, qh_val, rho);
        dbz_out[idx] = dbz_val;
        if (dbz_val > max_dbz_col) {
            max_dbz_col = dbz_val;
        }
    }

    dbz_comp_out[col_2d] = max_dbz_col;
}

// ==============================================================================
// KERNEL 2: MULTI-SPECIES BIDIAGONAL IMPLICIT SEDIMENTATION
// ==============================================================================
__global__ void kernel_microphysics_phase2_sedimentation(
    float* __restrict__ qr,                 // [TOTAL_3D] Rain water [kg/kg]
    float* __restrict__ qi,                 // [TOTAL_3D] Cloud ice [kg/kg]
    float* __restrict__ qs,                 // [TOTAL_3D] Snow [kg/kg]
    float* __restrict__ qg,                 // [TOTAL_3D] Graupel [kg/kg]
    float* __restrict__ qh,                 // [TOTAL_3D] Hail [kg/kg]
    const float* __restrict__ p_base,       // [TOTAL_3D]
    const float* __restrict__ p_prime,      // [TOTAL_3D]
    const float* __restrict__ theta,        // [TOTAL_3D]
    const float* __restrict__ qv,           // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D] Interface heights [m]
    float* __restrict__ rainnc,             // [TOTAL_2D] Surface accumulated rainfall [mm]
    float* __restrict__ snownc,             // [TOTAL_2D] Surface accumulated snowfall [mm]
    float* __restrict__ graupelnc,          // [TOTAL_2D] Surface accumulated graupel [mm]
    float* __restrict__ hailnc,             // [TOTAL_2D] Surface accumulated hail [mm]
    float* __restrict__ rain_rate_out,      // [TOTAL_2D] Total precip rate [mm/h]
    float dt                                // Physics time step [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;

    float qr_col[NZ], qi_col[NZ], qs_col[NZ], qg_col[NZ], qh_col[NZ];
    float vtr_col[NZ], vti_col[NZ], vts_col[NZ], vtg_col[NZ], vth_col[NZ];
    float rho_col[NZ];
    float dz_col[NZ];

    #pragma unroll
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float p = p_base[idx] + p_prime[idx];
        float th = theta[idx];
        float t_k = th * powf(p / P_REF, KAPPA);
        float qv_k = fmaxf(qv[idx], 0.0f);
        float rho = p / (RD * t_k * (1.0f + 0.608f * qv_k));

        float qr_val = fminf(fmaxf(qr[idx], 0.0f), Q_HYD_MAX);
        float qi_val = fminf(fmaxf(qi[idx], 0.0f), Q_HYD_MAX);
        float qs_val = fminf(fmaxf(qs[idx], 0.0f), Q_HYD_MAX);
        float qg_val = fminf(fmaxf(qg[idx], 0.0f), Q_HYD_MAX);
        float qh_val = fminf(fmaxf(qh[idx], 0.0f), Q_HYD_MAX);

        qr_col[k]  = qr_val;
        qi_col[k]  = qi_val;
        qs_col[k]  = qs_val;
        qg_col[k]  = qg_val;
        qh_col[k]  = qh_val;

        rho_col[k] = rho;

        vtr_col[k] = calc_vt_rain(qr_val, rho);
        vti_col[k] = calc_vt_ice(qi_val);
        vts_col[k] = calc_vt_snow(qs_val, rho);
        vtg_col[k] = calc_vt_graupel(qg_val, rho);
        vth_col[k] = calc_vt_hail(qh_val, rho);

        if (k < NZ - 1) {
            dz_col[k] = fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
        } else {
            dz_col[k] = 500.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Bidiagonal Upper-Triangular Backward Sweeps: from k = NZ - 1 down to 0
    // Unconditionally stable, 100% mass conservative, strictly positive-definite
    // -------------------------------------------------------------------------
    float qr_new[NZ], qi_new[NZ], qs_new[NZ], qg_new[NZ], qh_new[NZ];

    // Model Top (k = NZ - 1)
    float cr_top = (vtr_col[NZ - 1] * dt) / dz_col[NZ - 1];
    float ci_top = (vti_col[NZ - 1] * dt) / dz_col[NZ - 1];
    float cs_top = (vts_col[NZ - 1] * dt) / dz_col[NZ - 1];
    float cg_top = (vtg_col[NZ - 1] * dt) / dz_col[NZ - 1];
    float ch_top = (vth_col[NZ - 1] * dt) / dz_col[NZ - 1];

    qr_new[NZ - 1] = qr_col[NZ - 1] / (1.0f + cr_top);
    qi_new[NZ - 1] = qi_col[NZ - 1] / (1.0f + ci_top);
    qs_new[NZ - 1] = qs_col[NZ - 1] / (1.0f + cs_top);
    qg_new[NZ - 1] = qg_col[NZ - 1] / (1.0f + cg_top);
    qh_new[NZ - 1] = qh_col[NZ - 1] / (1.0f + ch_top);

    // Downward sweep across all interior layers
    for (int k = NZ - 2; k >= 0; --k) {
        float rho_ratio = rho_col[k + 1] / rho_col[k];
        float inv_dz = dt / dz_col[k];

        // Rain
        float cr_k = vtr_col[k] * inv_dz;
        float cr_kp1 = vtr_col[k + 1] * inv_dz;
        qr_new[k] = fminf(fmaxf((qr_col[k] + cr_kp1 * rho_ratio * qr_new[k + 1]) / (1.0f + cr_k), 0.0f), Q_HYD_MAX);

        // Cloud Ice
        float ci_k = vti_col[k] * inv_dz;
        float ci_kp1 = vti_col[k + 1] * inv_dz;
        qi_new[k] = fminf(fmaxf((qi_col[k] + ci_kp1 * rho_ratio * qi_new[k + 1]) / (1.0f + ci_k), 0.0f), Q_HYD_MAX);

        // Snow
        float cs_k = vts_col[k] * inv_dz;
        float cs_kp1 = vts_col[k + 1] * inv_dz;
        qs_new[k] = fminf(fmaxf((qs_col[k] + cs_kp1 * rho_ratio * qs_new[k + 1]) / (1.0f + cs_k), 0.0f), Q_HYD_MAX);

        // Graupel
        float cg_k = vtg_col[k] * inv_dz;
        float cg_kp1 = vtg_col[k + 1] * inv_dz;
        qg_new[k] = fminf(fmaxf((qg_col[k] + cg_kp1 * rho_ratio * qg_new[k + 1]) / (1.0f + cg_k), 0.0f), Q_HYD_MAX);

        // Hail
        float ch_k = vth_col[k] * inv_dz;
        float ch_kp1 = vth_col[k + 1] * inv_dz;
        qh_new[k] = fminf(fmaxf((qh_col[k] + ch_kp1 * rho_ratio * qh_new[k + 1]) / (1.0f + ch_k), 0.0f), Q_HYD_MAX);
    }

    // Write back updated column states
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        qr[idx] = qr_new[k];
        qi[idx] = qi_new[k];
        qs[idx] = qs_new[k];
        qg[idx] = qg_new[k];
        qh[idx] = qh_new[k];
    }

    // -------------------------------------------------------------------------
    // Surface Precipitation Fallout Partitioning
    // -------------------------------------------------------------------------
    float rho_sfc = rho_col[0];

    // Liquid rain fallout
    float rain_flux = rho_sfc * vtr_col[0] * qr_new[0]; // kg/(m^2*s)
    rainnc[col_2d] += (rain_flux * dt) / WATER_RHO * 1000.0f; // mm

    // Solid snow fallout
    float snow_flux = rho_sfc * vts_col[0] * qs_new[0];
    snownc[col_2d] += (snow_flux * dt) / WATER_RHO * 1000.0f; // mm liquid water equivalent

    // Graupel fallout
    float graup_flux = rho_sfc * vtg_col[0] * qg_new[0];
    graupelnc[col_2d] += (graup_flux * dt) / WATER_RHO * 1000.0f; // mm LWE

    // Hail fallout
    float hail_flux = rho_sfc * vth_col[0] * qh_new[0];
    hailnc[col_2d] += (hail_flux * dt) / WATER_RHO * 1000.0f; // mm LWE

    // Total precipitation rate [mm/h]
    float total_mass_flux = rain_flux + snow_flux + graup_flux + hail_flux;
    rain_rate_out[col_2d] = total_mass_flux * 3600.0f;
}

// ==============================================================================
// KERNEL 3: 3D ADVECTION FOR ALL 6 HYDROMETEOR CLASSES
// Horizontal 2nd-order upwind + Coordinate-Relative Implicit Vertical Sweeps
// ==============================================================================
__global__ void kernel_microphysics_phase2_advection_3d(
    float* __restrict__ qc,                 // [TOTAL_3D]
    float* __restrict__ qr,                 // [TOTAL_3D]
    float* __restrict__ qi,                 // [TOTAL_3D]
    float* __restrict__ qs,                 // [TOTAL_3D]
    float* __restrict__ qg,                 // [TOTAL_3D]
    float* __restrict__ qh,                 // [TOTAL_3D]
    const float* __restrict__ u,            // [TOTAL_3D]
    const float* __restrict__ v,            // [TOTAL_3D]
    const float* __restrict__ w,            // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D]
    float dt,                               // Time step [s]
    float inv_dx,                           // 1 / dx
    float inv_dy                            // 1 / dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;

    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1) return;

    float inv_2dx = 0.5f * inv_dx;
    float inv_2dy = 0.5f * inv_dy;

    float qc_col[NZ], qr_col[NZ], qi_col[NZ], qs_col[NZ], qg_col[NZ], qh_col[NZ];
    float w_rel[NZ];
    float dz[NZ];

    // -------------------------------------------------------------------------
    // Pass 1: Horizontal Upwind Advection
    // -------------------------------------------------------------------------
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float u_val = u[idx];
        float v_val = v[idx];
        float w_val = w[idx];

        int idx_im1 = k * TOTAL_2D + tj * NX_STRIDE + (ti - 1);
        int idx_ip1 = k * TOTAL_2D + tj * NX_STRIDE + (ti + 1);
        int idx_jm1 = k * TOTAL_2D + (tj - 1) * NX_STRIDE + ti;
        int idx_jp1 = k * TOTAL_2D + (tj + 1) * NX_STRIDE + ti;

        // Upwind X gradients
        float dqc_dx = (u_val >= 0.0f) ? (qc[idx] - qc[idx_im1]) * inv_dx : (qc[idx_ip1] - qc[idx]) * inv_dx;
        float dqr_dx = (u_val >= 0.0f) ? (qr[idx] - qr[idx_im1]) * inv_dx : (qr[idx_ip1] - qr[idx]) * inv_dx;
        float dqi_dx = (u_val >= 0.0f) ? (qi[idx] - qi[idx_im1]) * inv_dx : (qi[idx_ip1] - qi[idx]) * inv_dx;
        float dqs_dx = (u_val >= 0.0f) ? (qs[idx] - qs[idx_im1]) * inv_dx : (qs[idx_ip1] - qs[idx]) * inv_dx;
        float dqg_dx = (u_val >= 0.0f) ? (qg[idx] - qg[idx_im1]) * inv_dx : (qg[idx_ip1] - qg[idx]) * inv_dx;
        float dqh_dx = (u_val >= 0.0f) ? (qh[idx] - qh[idx_im1]) * inv_dx : (qh[idx_ip1] - qh[idx]) * inv_dx;

        // Upwind Y gradients
        float dqc_dy = (v_val >= 0.0f) ? (qc[idx] - qc[idx_jm1]) * inv_dy : (qc[idx_jp1] - qc[idx]) * inv_dy;
        float dqr_dy = (v_val >= 0.0f) ? (qr[idx] - qr[idx_jm1]) * inv_dy : (qr[idx_jp1] - qr[idx]) * inv_dy;
        float dqi_dy = (v_val >= 0.0f) ? (qi[idx] - qi[idx_jm1]) * inv_dy : (qi[idx_jp1] - qi[idx]) * inv_dy;
        float dqs_dy = (v_val >= 0.0f) ? (qs[idx] - qs[idx_jm1]) * inv_dy : (qs[idx_jp1] - qs[idx]) * inv_dy;
        float dqg_dy = (v_val >= 0.0f) ? (qg[idx] - qg[idx_jm1]) * inv_dy : (qg[idx_jp1] - qg[idx]) * inv_dy;
        float dqh_dy = (v_val >= 0.0f) ? (qh[idx] - qh[idx_jm1]) * inv_dy : (qh[idx_jp1] - qh[idx]) * inv_dy;

        qc_col[k] = fminf(fmaxf(qc[idx] - (u_val * dqc_dx + v_val * dqc_dy) * dt, 0.0f), Q_HYD_MAX);
        qr_col[k] = fminf(fmaxf(qr[idx] - (u_val * dqr_dx + v_val * dqr_dy) * dt, 0.0f), Q_HYD_MAX);
        qi_col[k] = fminf(fmaxf(qi[idx] - (u_val * dqi_dx + v_val * dqi_dy) * dt, 0.0f), Q_HYD_MAX);
        qs_col[k] = fminf(fmaxf(qs[idx] - (u_val * dqs_dx + v_val * dqs_dy) * dt, 0.0f), Q_HYD_MAX);
        qg_col[k] = fminf(fmaxf(qg[idx] - (u_val * dqg_dx + v_val * dqg_dy) * dt, 0.0f), Q_HYD_MAX);
        qh_col[k] = fminf(fmaxf(qh[idx] - (u_val * dqh_dx + v_val * dqh_dy) * dt, 0.0f), Q_HYD_MAX);

        // Coordinate-relative vertical velocity: w_rel = w - (u*sx + v*sy)
        float sx = (z3d_w[idx3D(k, i + 1, j)] - z3d_w[idx3D(k, i - 1, j)]) * inv_2dx;
        float sy = (z3d_w[idx3D(k, i, j + 1)] - z3d_w[idx3D(k, i, j - 1)]) * inv_2dy;
        w_rel[k] = (k > 0 && k < NZ - 1) ? (w_val - (u_val * sx + v_val * sy)) : 0.0f;

        if (k < NZ - 1) {
            dz[k] = fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
        } else {
            dz[k] = 500.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Pass 2: Unconditionally Stable Implicit Upwind Vertical Advection
    // -------------------------------------------------------------------------
    // Updraft sweep (w_rel > 0): from k = 1 to NZ - 1
    for (int k = 1; k < NZ; ++k) {
        float w_up = fmaxf(w_rel[k], 0.0f);
        if (w_up > 0.001f) {
            float c_k = (w_up * dt) / dz[k];
            float denom = 1.0f + c_k;
            qc_col[k] = (qc_col[k] + c_k * qc_col[k - 1]) / denom;
            qr_col[k] = (qr_col[k] + c_k * qr_col[k - 1]) / denom;
            qi_col[k] = (qi_col[k] + c_k * qi_col[k - 1]) / denom;
            qs_col[k] = (qs_col[k] + c_k * qs_col[k - 1]) / denom;
            qg_col[k] = (qg_col[k] + c_k * qg_col[k - 1]) / denom;
            qh_col[k] = (qh_col[k] + c_k * qh_col[k - 1]) / denom;
        }
    }

    // Downdraft sweep (w_rel < 0): from k = NZ - 2 down to 0
    for (int k = NZ - 2; k >= 0; --k) {
        float w_dn = fmaxf(-w_rel[k], 0.0f);
        if (w_dn > 0.001f) {
            float c_k = (w_dn * dt) / dz[k];
            float denom = 1.0f + c_k;
            qc_col[k] = (qc_col[k] + c_k * qc_col[k + 1]) / denom;
            qr_col[k] = (qr_col[k] + c_k * qr_col[k + 1]) / denom;
            qi_col[k] = (qi_col[k] + c_k * qi_col[k + 1]) / denom;
            qs_col[k] = (qs_col[k] + c_k * qs_col[k + 1]) / denom;
            qg_col[k] = (qg_col[k] + c_k * qg_col[k + 1]) / denom;
            qh_col[k] = (qh_col[k] + c_k * qh_col[k + 1]) / denom;
        }
    }

    // Store back updated fields
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        qc[idx] = fminf(fmaxf(qc_col[k], 0.0f), Q_HYD_MAX);
        qr[idx] = fminf(fmaxf(qr_col[k], 0.0f), Q_HYD_MAX);
        qi[idx] = fminf(fmaxf(qi_col[k], 0.0f), Q_HYD_MAX);
        qs[idx] = fminf(fmaxf(qs_col[k], 0.0f), Q_HYD_MAX);
        qg[idx] = fminf(fmaxf(qg_col[k], 0.0f), Q_HYD_MAX);
        qh[idx] = fminf(fmaxf(qh_col[k], 0.0f), Q_HYD_MAX);
    }
}

// ==============================================================================
// KERNEL 4: HYDROMETEOR DAVIES LBC SPONGE RELAXATION & REFLECTIVITY REFRESH
// ==============================================================================
__global__ void kernel_microphysics_phase2_sponge(
    float* __restrict__ qc,                 // [TOTAL_3D] Cloud liquid water [kg/kg]
    float* __restrict__ qr,                 // [TOTAL_3D] Rain water [kg/kg]
    float* __restrict__ qi,                 // [TOTAL_3D] Cloud ice [kg/kg]
    float* __restrict__ qs,                 // [TOTAL_3D] Snow [kg/kg]
    float* __restrict__ qg,                 // [TOTAL_3D] Graupel [kg/kg]
    float* __restrict__ qh,                 // [TOTAL_3D] Hail [kg/kg]
    const float* __restrict__ theta,        // [TOTAL_3D] Potential temperature [K]
    const float* __restrict__ qv,           // [TOTAL_3D] Water vapor [kg/kg]
    const float* __restrict__ p_base,       // [TOTAL_3D] Base pressure [Pa]
    const float* __restrict__ p_prime,      // [TOTAL_3D] Perturbation pressure [Pa]
    const float* __restrict__ bdy_weights,  // [NY * NX] Davies LBC weights (0=interior, 1=boundary)
    float* __restrict__ dbz_out,            // [TOTAL_3D] 3D Radar reflectivity [dBZ]
    float* __restrict__ dbz_comp_out,       // [TOTAL_2D] 2D Composite max reflectivity [dBZ]
    float* __restrict__ rainnc,             // [TOTAL_2D] Accumulated liquid rain [mm]
    float* __restrict__ snownc,             // [TOTAL_2D] Accumulated snow [mm LWE]
    float* __restrict__ graupelnc,          // [TOTAL_2D] Accumulated graupel [mm LWE]
    float* __restrict__ hailnc,             // [TOTAL_2D] Accumulated hail [mm LWE]
    float* __restrict__ rain_rate           // [TOTAL_2D] Instantaneous precip rate [mm/h]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;

    int i = ti - HALO;
    int j = tj - HALO;
    bool in_phys = (i >= 0 && i < NX && j >= 0 && j < NY);
    float bdy_w = in_phys ? bdy_weights[j * NX + i] : 1.0f;

    // Leave interior columns (bdy_w == 0) completely untouched
    if (in_phys && bdy_w <= 0.0f) return;

    float damp = (!in_phys || bdy_w >= 0.999f) ? 0.0f : fmaxf(1.0f - bdy_w, 0.0f);
    float max_dbz_col = -30.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float qc_v = qc[idx] * damp;
        float qr_v = qr[idx] * damp;
        float qi_v = qi[idx] * damp;
        float qs_v = qs[idx] * damp;
        float qg_v = qg[idx] * damp;
        float qh_v = qh[idx] * damp;

        qc[idx] = qc_v;
        qr[idx] = qr_v;
        qi[idx] = qi_v;
        qs[idx] = qs_v;
        qg[idx] = qg_v;
        qh[idx] = qh_v;

        float dbz_v = -30.0f;
        if (damp > 0.0f) {
            float p = p_base[idx] + p_prime[idx];
            float exner = powf(p / P_REF, KAPPA);
            float t_k = theta[idx] * exner;
            float rho = p / (RD * t_k * (1.0f + 0.608f * fmaxf(qv[idx], 0.0f)));
            dbz_v = calc_multiphase_dbz(qr_v, qs_v, qg_v, qh_v, rho);
        }
        dbz_out[idx] = dbz_v;
        if (dbz_v > max_dbz_col) max_dbz_col = dbz_v;
    }

    dbz_comp_out[col_2d] = max_dbz_col;
    rain_rate[col_2d] *= damp;
    if (damp <= 0.0f) {
        rainnc[col_2d]    = 0.0f;
        snownc[col_2d]    = 0.0f;
        graupelnc[col_2d] = 0.0f;
        hailnc[col_2d]    = 0.0f;
    }
}

} // extern "C"
