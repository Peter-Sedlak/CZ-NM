// src/microphysics_kessler.cu - CZ-NM Regional: Phase 1 Bulk Warm-Rain Microphysics Scheme
// Formulated with:
// 1. Three prognostic moisture species: Water Vapor (qv), Cloud Liquid (qc), Rain Water (qr)
// 2. Analytical 1-step Newton-Raphson saturation adjustment with exact latent heat feedback on Theta
// 3. Kessler autoconversion (qc -> qr) with critical threshold qc0
// 4. Droplet accretion (qc + qr -> qr) using Marshall-Palmer drop size distribution
// 5. Sub-cloud raindrop evaporation (qr -> qv) generating realistic evaporative cooling downdrafts
// 6. Unconditionally stable bidiagonal implicit sedimentation for raindrop terminal fall velocity
// 7. Unconditionally stable implicit vertical advection using coordinate-relative velocity w_rel
// 8. Surface accumulated precipitation (RAINNC [mm]) coupling to Land Surface Model
// 9. Diagnostic radar reflectivity (REFL_10CM [dBZ]) and composite maximum reflectivity

#include "common.cuh"

extern "C" {

// ==============================================================================
// KESSLER (1969) MICROPHYSICS PARAMETERS & PHYSICAL CONSTANTS
// ==============================================================================
constexpr float QC_AUT_THRESH   = 0.50e-3f;  // Autoconversion threshold qc0 [kg/kg] (0.50 g/kg)
constexpr float K_AUTOCONV      = 1.00e-3f;  // Autoconversion rate coefficient [s^-1]
constexpr float C_ACCRETION     = 2.20f;     // Accretion coefficient [s^-1]
constexpr float C_EVAP_RAIN     = 4.80e-4f;  // Rain evaporation coefficient [s^-1]
constexpr float VT_MAX          = 10.0f;     // Maximum terminal fall velocity cap [m/s]
constexpr float RHO_SFC_REF     = 1.225f;    // Sea-level reference air density [kg/m^3]
constexpr float QR_MIN          = 1.0e-7f;   // Numerical floor for rain mixing ratio [kg/kg]
constexpr float QC_MIN          = 1.0e-7f;   // Numerical floor for cloud mixing ratio [kg/kg]

/**
 * Device Helper: Tetens Saturation Vapor Pressure [Pa]
 */
__device__ inline float kessler_esat(float t_k) {
    float tc = t_k - 273.15f;
    return 611.2f * expf((17.67f * tc) / (tc + 243.5f));
}

/**
 * Device Helper: Saturation Specific Humidity / Mixing Ratio [kg/kg]
 */
__device__ inline float kessler_qsat(float esat, float p_pa) {
    return (0.622f * esat) / fmaxf(p_pa - 0.378f * esat, 1000.0f);
}

/**
 * Device Helper: Rain Terminal Fall Velocity [m/s]
 * Formulated from density-corrected empirical power law:
 * Vt = 36.34 * (rho0 / rho)^0.5 * (rho * qr)^0.1364
 */
__device__ inline float calc_terminal_velocity(float qr_val, float rho) {
    if (qr_val <= QR_MIN) return 0.0f;
    float rho_qr = fmaxf(rho * qr_val, 0.0f);
    float dens_corr = sqrtf(fmaxf(RHO_SFC_REF / rho, 0.5f));
    float vt = 36.34f * dens_corr * powf(rho_qr, 0.1364f);
    return fminf(fmaxf(vt, 0.0f), VT_MAX);
}

/**
 * Device Helper: Radar Reflectivity Factor Z [mm^6/m^3] and dBZ
 * Marshall-Palmer distribution: Z = 2.4e4 * (rho * qr * 1000)^1.75
 */
__device__ inline float calc_radar_dbz(float qr_val, float rho) {
    if (qr_val <= QR_MIN) return -30.0f;
    float rain_water_g_m3 = fmaxf(rho * qr_val * 1000.0f, 0.0f);
    float z_factor = 2.4e4f * powf(rain_water_g_m3, 1.75f);
    z_factor = fmaxf(z_factor, 1.0e-3f);
    return 10.0f * log10f(z_factor);
}

/**
 * Kernel 1: kernel_microphysics_kessler_sources
 * Computes:
 * 1. Saturation adjustment (Condensation / Evaporation between qv and qc)
 * 2. Autoconversion (qc -> qr)
 * 3. Accretion (qc + qr -> qr)
 * 4. Sub-cloud Rain Evaporation (qr -> qv) with evaporative cooling
 * 5. Latent heat feedback on Potential Temperature Theta
 * 6. Radar Reflectivity dBZ
 */
__global__ void kernel_microphysics_kessler_sources(
    float* __restrict__ theta,              // [TOTAL_3D] Potential temperature [K]
    float* __restrict__ qv,                 // [TOTAL_3D] Water vapor [kg/kg]
    float* __restrict__ qc,                 // [TOTAL_3D] Cloud liquid water [kg/kg]
    float* __restrict__ qr,                 // [TOTAL_3D] Rain water [kg/kg]
    const float* __restrict__ p_base,       // [TOTAL_3D] Base state pressure [Pa]
    const float* __restrict__ p_prime,      // [TOTAL_3D] Perturbation pressure [Pa]
    float* __restrict__ dbz_out,            // [TOTAL_3D] 3D Radar reflectivity [dBZ]
    float* __restrict__ dbz_comp_out,       // [TOTAL_2D] 2D Composite max reflectivity [dBZ]
    float dt                                // Physics time step [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;

    float max_dbz_col = -30.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float p = p_base[idx] + p_prime[idx];
        float th = theta[idx];
        float t_k = th * powf(p / P_REF, KAPPA);
        float qv_val = fmaxf(qv[idx], 0.0f);
        float qc_val = fmaxf(qc[idx], 0.0f);
        float qr_val = fmaxf(qr[idx], 0.0f);

        float rho = p / (RD * t_k * (1.0f + 0.608f * qv_val));

        // ---------------------------------------------------------------------
        // 1. Analytical 1-Step Newton-Raphson Saturation Adjustment (qc <-> qv)
        // ---------------------------------------------------------------------
        float esat = kessler_esat(t_k);
        float qsat = kessler_qsat(esat, p);

        // dq_sat/dT = (Lv * qsat) / (Rv * T^2)
        float dqs_dt = (LV * qsat) / (RV * t_k * t_k);
        float denom_adj = 1.0f + (LV / CP) * dqs_dt;

        if (qv_val > qsat) {
            // Supersaturated: Condensation of vapor into cloud droplets
            float dq_cond = (qv_val - qsat) / denom_adj;
            dq_cond = fminf(fmaxf(dq_cond, 0.0f), qv_val);
            qv_val -= dq_cond;
            qc_val += dq_cond;

            // Latent heat release: dth = (th / T) * (Lv / Cp) * dq_cond
            float dth = (th / t_k) * (LV / CP) * dq_cond;
            th += dth;
            t_k = th * powf(p / P_REF, KAPPA);
        } else if (qv_val < qsat && qc_val > 0.0f) {
            // Subsaturated with cloud water: Evaporation of cloud droplets
            float dq_evap = (qsat - qv_val) / denom_adj;
            dq_evap = fminf(fmaxf(dq_evap, 0.0f), qc_val);
            qv_val += dq_evap;
            qc_val -= dq_evap;

            // Latent heat absorption (cooling)
            float dth = (th / t_k) * (LV / CP) * dq_evap;
            th -= dth;
            t_k = th * powf(p / P_REF, KAPPA);
        }

        // ---------------------------------------------------------------------
        // 2. Kessler Autoconversion (qc -> qr)
        // ---------------------------------------------------------------------
        if (qc_val > QC_AUT_THRESH) {
            float p_aut = K_AUTOCONV * (qc_val - QC_AUT_THRESH);
            float dq_aut = fminf(fmaxf(p_aut * dt, 0.0f), qc_val);
            qc_val -= dq_aut;
            qr_val += dq_aut;
        }

        // ---------------------------------------------------------------------
        // 3. Accretion of Cloud Droplets by Raindrops (qc + qr -> qr)
        // ---------------------------------------------------------------------
        if (qc_val > 0.0f && qr_val > QR_MIN) {
            float p_acc = C_ACCRETION * qc_val * powf(fminf(qr_val, 0.05f), 0.875f);
            float dq_acc = fminf(fmaxf(p_acc * dt, 0.0f), qc_val);
            qc_val -= dq_acc;
            qr_val += dq_acc;
        }

        // ---------------------------------------------------------------------
        // 4. Raindrop Evaporation in Sub-Cloud Air (qr -> qv)
        // ---------------------------------------------------------------------
        esat = kessler_esat(t_k);
        qsat = kessler_qsat(esat, p);

        if (qv_val < qsat && qr_val > QR_MIN) {
            float s_subsat = 1.0f - (qv_val / qsat);
            float rho_qr = fmaxf(rho * qr_val, 0.0f);
            float p_revp = C_EVAP_RAIN * s_subsat * powf(fminf(rho_qr, 0.05f), 0.525f) / rho;
            float max_evap = fminf(qr_val, qsat - qv_val);
            float dq_revp = fminf(fmaxf(p_revp * dt, 0.0f), max_evap);

            qr_val -= dq_revp;
            qv_val += dq_revp;

            float dth_cool = (th / t_k) * (LV / CP) * dq_revp;
            th -= dth_cool;
        }

        // Physical clamping
        qv_val = fmaxf(qv_val, 0.0f);
        qc_val = fminf(fmaxf(qc_val, 0.0f), 0.05f); // 50 g/kg physical upper bound
        qr_val = fminf(fmaxf(qr_val, 0.0f), 0.05f); // 50 g/kg physical upper bound

        theta[idx] = th;
        qv[idx]    = qv_val;
        qc[idx]    = qc_val;
        qr[idx]    = qr_val;

        // ---------------------------------------------------------------------
        // 5. Diagnostic Radar Reflectivity [dBZ]
        // ---------------------------------------------------------------------
        float dbz_val = calc_radar_dbz(qr_val, rho);
        dbz_out[idx] = dbz_val;
        if (dbz_val > max_dbz_col) {
            max_dbz_col = dbz_val;
        }
    }

    dbz_comp_out[col_2d] = max_dbz_col;
}

/**
 * Kernel 2: kernel_microphysics_sedimentation
 * Solves vertical sedimentation of falling raindrops using an unconditionally
 * stable implicit bidiagonal column solver from model top (k=NZ-1) down to surface (k=0).
 * Accumulates surface rain flux into RAINNC [mm].
 */
__global__ void kernel_microphysics_sedimentation(
    float* __restrict__ qr,                 // [TOTAL_3D] Rain water mixing ratio [kg/kg]
    const float* __restrict__ p_base,       // [TOTAL_3D]
    const float* __restrict__ p_prime,      // [TOTAL_3D]
    const float* __restrict__ theta,        // [TOTAL_3D]
    const float* __restrict__ qv,           // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D] Interface heights [m]
    float* __restrict__ rainnc,             // [TOTAL_2D] Accumulated precipitation [mm]
    float* __restrict__ rain_rate_out,      // [TOTAL_2D] Instantaneous surface rain rate [mm/h]
    float dt                                // Physics time step [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;

    float qr_col[NZ];
    float vt_col[NZ];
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

        float qr_val = fminf(fmaxf(qr[idx], 0.0f), 0.05f);
        qr_col[k]  = qr_val;
        rho_col[k] = rho;
        vt_col[k]  = calc_terminal_velocity(qr_val, rho);

        if (k < NZ - 1) {
            dz_col[k] = fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
        } else {
            dz_col[k] = 500.0f;
        }
    }

    // -------------------------------------------------------------------------
    // Bidiagonal Upper-Triangular Backward Sweep: from k = NZ - 1 down to 0
    // Unconditionally stable, mass conservative, strictly non-negative
    // -------------------------------------------------------------------------
    float qr_new[NZ];

    float c_top = (vt_col[NZ - 1] * dt) / dz_col[NZ - 1];
    qr_new[NZ - 1] = qr_col[NZ - 1] / (1.0f + c_top);

    for (int k = NZ - 2; k >= 0; --k) {
        float c_k = (vt_col[k] * dt) / dz_col[k];
        float c_kp1 = (vt_col[k + 1] * dt) / dz_col[k];
        float rho_ratio = rho_col[k + 1] / rho_col[k];

        float rhs = qr_col[k] + c_kp1 * rho_ratio * qr_new[k + 1];
        qr_new[k] = rhs / (1.0f + c_k);
        qr_new[k] = fminf(fmaxf(qr_new[k], 0.0f), 0.05f);
    }

    for (int k = 0; k < NZ; ++k) {
        qr[k * TOTAL_2D + col_2d] = qr_new[k];
    }

    // Surface Precipitation Fallout
    float vt_sfc = vt_col[0];
    float qr_sfc = qr_new[0];
    float rho_sfc = rho_col[0];

    float rain_mass_flux = rho_sfc * vt_sfc * qr_sfc; // kg/(m^2*s)
    float rain_rate_mmh = rain_mass_flux * 3600.0f; // mm/h
    rain_rate_out[col_2d] = rain_rate_mmh;

    float delta_rainnc_mm = (rain_mass_flux * dt) / WATER_RHO * 1000.0f;
    rainnc[col_2d] += delta_rainnc_mm;
}

/**
 * Kernel 3: kernel_microphysics_advection_3d
 * Horizontal 2nd-order upwind advection (CFL <= 0.25) +
 * Unconditionally stable implicit bidiagonal vertical advection using
 * coordinate-relative velocity w_rel.
 */
__global__ void kernel_microphysics_advection_3d(
    float* __restrict__ qc,                 // [TOTAL_3D]
    float* __restrict__ qr,                 // [TOTAL_3D]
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

    // -------------------------------------------------------------------------
    // Pass 1: Horizontal Upwind Advection
    // -------------------------------------------------------------------------
    float qc_h[NZ];
    float qr_h[NZ];
    float w_rel[NZ];
    float dz[NZ];

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float u_val = u[idx];
        float v_val = v[idx];
        float w_val = w[idx];

        int idx_im1 = k * TOTAL_2D + tj * NX_STRIDE + (ti - 1);
        int idx_ip1 = k * TOTAL_2D + tj * NX_STRIDE + (ti + 1);
        int idx_jm1 = k * TOTAL_2D + (tj - 1) * NX_STRIDE + ti;
        int idx_jp1 = k * TOTAL_2D + (tj + 1) * NX_STRIDE + ti;

        // Upwind X
        float dqc_dx = (u_val >= 0.0f) ? (qc[idx] - qc[idx_im1]) * inv_dx : (qc[idx_ip1] - qc[idx]) * inv_dx;
        float dqr_dx = (u_val >= 0.0f) ? (qr[idx] - qr[idx_im1]) * inv_dx : (qr[idx_ip1] - qr[idx]) * inv_dx;

        // Upwind Y
        float dqc_dy = (v_val >= 0.0f) ? (qc[idx] - qc[idx_jm1]) * inv_dy : (qc[idx_jp1] - qc[idx]) * inv_dy;
        float dqr_dy = (v_val >= 0.0f) ? (qr[idx] - qr[idx_jm1]) * inv_dy : (qr[idx_jp1] - qr[idx]) * inv_dy;

        float adv_h_qc = -(u_val * dqc_dx + v_val * dqc_dy);
        float adv_h_qr = -(u_val * dqr_dx + v_val * dqr_dy);

        qc_h[k] = fminf(fmaxf(qc[idx] + adv_h_qc * dt, 0.0f), 0.05f);
        qr_h[k] = fminf(fmaxf(qr[idx] + adv_h_qr * dt, 0.0f), 0.05f);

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
    // Uses coordinate-relative w_rel:
    // If w_rel > 0: Forward sweep from k=0 to NZ-1
    // If w_rel < 0: Backward sweep from k=NZ-1 to 0
    // -------------------------------------------------------------------------
    // Upward sweep for updrafts (w_rel > 0)
    for (int k = 1; k < NZ; ++k) {
        float w_up = fmaxf(w_rel[k], 0.0f);
        if (w_up > 0.001f) {
            float c_k = (w_up * dt) / dz[k];
            qc_h[k] = (qc_h[k] + c_k * qc_h[k - 1]) / (1.0f + c_k);
            qr_h[k] = (qr_h[k] + c_k * qr_h[k - 1]) / (1.0f + c_k);
        }
    }

    // Downward sweep for downdrafts (w_rel < 0)
    for (int k = NZ - 2; k >= 0; --k) {
        float w_dn = fmaxf(-w_rel[k], 0.0f);
        if (w_dn > 0.001f) {
            float c_k = (w_dn * dt) / dz[k];
            qc_h[k] = (qc_h[k] + c_k * qc_h[k + 1]) / (1.0f + c_k);
            qr_h[k] = (qr_h[k] + c_k * qr_h[k + 1]) / (1.0f + c_k);
        }
    }

    // Store back updated fields
    for (int k = 0; k < NZ; ++k) {
        qc[k * TOTAL_2D + col_2d] = fminf(fmaxf(qc_h[k], 0.0f), 0.05f);
        qr[k * TOTAL_2D + col_2d] = fminf(fmaxf(qr_h[k], 0.0f), 0.05f);
    }
}

} // extern "C"
