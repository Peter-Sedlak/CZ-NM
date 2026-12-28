// src/phys/shallow_cumulus.cu - CZ-NM Regional: Mass-Flux Shallow Cumulus Parameterization
// Bretherton-Park / Tiedtke-style sub-grid shallow convection for 2.0 km grey-zone LAM:
// 1. Triggers from buoyant mixed-layer / PBL thermals (w*, surface TKE, buoyancy flux)
// 2. Entraining Moist-Static-Energy (MSE) + Total-Water parcel solver from k_src to shallow cap top
// 3. Cloud-base mass flux closure M_b = rho * c_mb * w_scale * exp(-CIN / w_scale^2)
// 4. Conservative finite-volume telescoping flux-divergence for (theta, qv) with CFL limiter
// 5. Detrains shallow cloud liquid/ice (qc, qi), light cumulus drizzle (RAINC), and sub-grid CLDFRA_CU

#include "common.cuh"

extern "C" {

constexpr float CU_EPS_BASE     = 0.75e-3f; // Moderate lateral entrainment allowing winter marine congestus [1/m]
constexpr float CU_DEPTH_MAX    = 3600.0f;  // Shallow cloud depth cap (deep cumulus takes over smoothly >= 2.4 km) [m]
constexpr float CU_DEPTH_ABORT  = 4400.0f;  // Only abort shallow when genuine deep convection exceeds 4.4 km [m]
constexpr float CU_TOP_AGL_MAX  = 5500.0f;  // Maximum cloud top AGL [m]
constexpr float CU_C_MB         = 0.032f;   // Cloud-base mass-flux scaling coefficient
constexpr float CU_MB_MAX       = 0.14f;    // Maximum cloud-base mass flux [kg/(m^2*s)]
constexpr float CU_QL_CRIT_RAIN = 0.00055f; // Continental shallow cumulus drizzle threshold [kg/kg]
constexpr float CU_QL_CRIT_OCN  = 0.00022f; // Clean maritime shallow cumulus drizzle threshold [kg/kg]
constexpr float CU_M_DRIZZLE    = 523.5988f * 250.0e-6f * 250.0e-6f * 250.0e-6f; // 250 um drizzle drop [kg]

__device__ inline float cu_qsat_liquid(float T_K, float p_Pa) {
    float Tc = fminf(fmaxf(T_K - 273.15f, -75.0f), 55.0f);
    float es = 610.94f * expf((17.625f * Tc) / (Tc + 243.04f));
    es = fminf(es, 0.5f * p_Pa);
    return (0.622f * es) / fmaxf(p_Pa - 0.378f * es, 100.0f);
}

__device__ inline float cu_dqsat_dT(float T_K, float p_Pa, float qs) {
    return (qs * LV) / (RV * fmaxf(T_K * T_K, 20000.0f));
}

// Solve parcel (T_p, q_vp, q_lp) from Moist Static Energy h_p and Total Water q_tp
__device__ inline void solve_parcel_mse(
    float h_p,
    float qt_p,
    float z_k,
    float p_k,
    float T_guess,
    float* T_out,
    float* qv_out,
    float* ql_out
) {
    // Unsaturated first guess
    float T_dry = (h_p - GRAV * z_k - LV * qt_p) / CP;
    T_dry = fminf(fmaxf(T_dry, 165.0f), 340.0f);
    float qs_dry = cu_qsat_liquid(T_dry, p_k);
    if (qt_p <= qs_dry) {
        *T_out = T_dry;
        *qv_out = qt_p;
        *ql_out = 0.0f;
        return;
    }

    // Saturated: solve CP*T + LV*qs(T,p) + g*z = h_p via 3 Newton steps
    float T = fminf(fmaxf(T_guess, T_dry), 340.0f);
    for (int it = 0; it < 3; ++it) {
        float qs = cu_qsat_liquid(T, p_k);
        float dqs = cu_dqsat_dT(T, p_k, qs);
        float res = CP * T + GRAV * z_k + LV * qs - h_p;
        float jac = CP + LV * dqs;
        T = fminf(fmaxf(T - res / jac, 165.0f), 340.0f);
    }
    float qs_f = cu_qsat_liquid(T, p_k);
    float qv_f = fminf(qt_p, qs_f);
    float ql_f = fmaxf(qt_p - qv_f, 0.0f);
    *T_out = T;
    *qv_out = qv_f;
    *ql_out = ql_f;
}

__global__ void kernel_shallow_cumulus(
    float* __restrict__ theta,
    float* __restrict__ qv,
    hydro_t* __restrict__ qc,               // nullptr-safe
    hydro_t* __restrict__ qi,               // nullptr-safe
    hydro_t* __restrict__ nc,               // nullptr-safe 2M cloud droplet number [#/kg]
    hydro_t* __restrict__ ni,               // nullptr-safe 2M cloud ice number [#/kg]
    hydro_t* __restrict__ qr,               // nullptr-safe rain mixing ratio [kg/kg]
    hydro_t* __restrict__ nr,               // nullptr-safe rain number [#/kg]
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ z3d_w,
    const aux_t* __restrict__ tke,          // nullptr-safe
    const float* __restrict__ pblh,         // nullptr-safe
    const float* __restrict__ hfx,          // nullptr-safe
    const float* __restrict__ qfx,          // nullptr-safe
    const float* __restrict__ fr_land,      // nullptr-safe [TOTAL_2D]
    const float* __restrict__ bdy_weights,  // [NY, NX] or nullptr
    int has_bdy,
    const float* __restrict__ deep_active,  // nullptr-safe [TOTAL_2D] (1=deep cumulus fired -> skip SCU)
    aux_t* __restrict__ cldfra_cu_out,      // [TOTAL_3D]
    float* __restrict__ rainc_out,          // [TOTAL_2D] accumulated convective rain [mm]
    float* __restrict__ rainc_rate_out,     // [TOTAL_2D] instantaneous rate [mm/h]
    float* __restrict__ cu_base_out,        // [TOTAL_2D] LCL AGL [m]
    float* __restrict__ cu_top_out,         // [TOTAL_2D] cloud top AGL [m]
    float* __restrict__ cu_massflux_out,    // [TOTAL_2D] M_b [kg/(m^2*s)]
    float* __restrict__ cu_active_out,      // [TOTAL_2D] trigger mask (0/1)
    float dt
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    bool in_phys = (i >= 0 && i < NX && j >= 0 && j < NY);
    float bdy_w = (has_bdy != 0 && bdy_weights != nullptr && in_phys) ? bdy_weights[j * NX + i] : 0.0f;

    // Clear 3D/2D instant diagnostics first
    auto clear_col = [&]() {
        for (int k = 0; k < NZ; ++k) {
            st_aux(cldfra_cu_out, k * TOTAL_2D + col_2d, 0.0f);
        }
        rainc_rate_out[col_2d] = 0.0f;
        cu_base_out[col_2d] = 0.0f;
        cu_top_out[col_2d] = 0.0f;
        cu_massflux_out[col_2d] = 0.0f;
        cu_active_out[col_2d] = 0.0f;
    };

    // Resolution scale-awareness: taper shallow cumulus smoothly to 0 for convection-permitting dx <= 3 km
    // (0.0 at dx <= 3 km -> 1.0 at dx >= 8 km) to avoid double-counting resolved thermals on CE-3km/2km/LES!
#if defined(CZNM_DX_M)
    float scu_dx_scale = fminf(fmaxf(((float)CZNM_DX_M - 3000.0f) / 5000.0f, 0.0f), 1.0f);
#else
    float scu_dx_scale = 1.0f;
#endif
    if (!in_phys || bdy_w >= 0.99f || scu_dx_scale <= 1.0e-4f) {
        clear_col();
        return;
    }

    // C5 mutual exclusion: if deep cumulus already fired on this column, skip shallow cumulus
    // while preserving cldfra_cu_out and rainc_rate_out written by DeepCumulusEngine.
    if (deep_active != nullptr && deep_active[col_2d] > 0.5f) {
        cu_base_out[col_2d] = 0.0f;
        cu_top_out[col_2d] = 0.0f;
        cu_massflux_out[col_2d] = 0.0f;
        cu_active_out[col_2d] = 0.0f;
        return;
    }

    // 1. Load column state & geometric layer properties
    float z_sfc = z3d_w[col_2d];
    float p_col[NZ], exn_col[NZ], T_col[NZ], th_col[NZ], q_col[NZ], h_col[NZ], rho_col[NZ], z_agl[NZ], dz_col[NZ];
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float pk = fmaxf(p_base[idx] + p_prime[idx], 100.0f);
        if (k > 0 && pk > p_col[k - 1] - 5.0f) {
            pk = fmaxf(p_col[k - 1] - 5.0f, 50.0f);
        }
        p_col[k] = pk;
        float exn = powf(pk / P_REF, KAPPA);
        exn_col[k] = exn;
        float thk = fminf(fmaxf(theta[idx], 150.0f), 650.0f);
        th_col[k] = thk;
        float Tk = fminf(fmaxf(thk * exn, 150.0f), 340.0f);
        T_col[k] = Tk;
        float qk = fminf(fmaxf(qv[idx], 0.0f), 0.05f);
        q_col[k] = qk;
        rho_col[k] = pk / (RD * Tk * (1.0f + 0.608f * qk));

        float zk_mid = (k < NZ - 1) ? 0.5f * (z3d_w[idx] + z3d_w[(k + 1) * TOTAL_2D + col_2d]) : z3d_w[idx] + 250.0f;
        z_agl[k] = fmaxf(zk_mid - z_sfc, 5.0f);
        dz_col[k] = (k < NZ - 1) ? fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 10.0f) : 500.0f;
        h_col[k] = CP * Tk + GRAV * z_agl[k] + LV * qk;
    }

    // 2. PBL Thermal Velocity Scale & Mixed-Layer Launch Level Selection
    float h_flux = (hfx != nullptr) ? hfx[col_2d] : 0.0f;
    float l_flux = (qfx != nullptr) ? qfx[col_2d] : 0.0f;
    float pbl_h  = (pblh != nullptr) ? fminf(fmaxf(pblh[col_2d], 100.0f), 3000.0f) : 600.0f;

    // Compute exact net virtual buoyancy flux BEFORE clamping >= 0 (prevents stable nocturnal H < 0
    // paired with small moisture flux LE > 0 from generating spurious positive w*!)
    float bflux_net = (GRAV / fmaxf(T_col[0], 220.0f)) * (
        h_flux / (rho_col[0] * CP) +
        0.608f * T_col[0] * l_flux / (rho_col[0] * LV)
    );
    float bflux = fmaxf(bflux_net, 0.0f);
    float w_star = cbrtf(fmaxf(bflux * pbl_h, 0.0f));
    float tke_0  = (tke != nullptr) ? fmaxf(ld_aux(tke, col_2d), 0.05f) : 0.10f;
    float w_tke  = sqrtf(2.0f * tke_0);
    float w_scale = fmaxf(w_star, 0.7f * w_tke);

    // Require active convective buoyancy or genuinely turbulent near-neutral BL (C7 nocturnal gate fix:
    // prevents PBL TKE floor e_sfc >= 0.20 from triggering fake nocturnal cumulus over stable inversions)
    if (w_scale < 0.25f || (w_star < 0.12f && (h_flux < -5.0f || tke_0 < 0.35f))) {
        clear_col();
        return;
    }

    // Select launch level inside lower mixed layer with maximum moist static energy
    int k_src = 0;
    float h_best = -1.0e9f;
    for (int k = 0; k < 8 && k < NZ - 5; ++k) {
        if (z_agl[k] > fmaxf(0.5f * pbl_h, 250.0f)) break;
        float h_k = CP * T_col[k] + GRAV * z_agl[k] + LV * q_col[k];
        if (h_k > h_best) {
            h_best = h_k;
            k_src = k;
        }
    }

    // Buoyant thermal perturbation proportional to surface convective velocity scale
    float dT_pert = fminf(0.25f + 0.45f * w_star + 0.15f * w_tke, 1.25f);
    float dq_pert = fminf(0.0001f + 0.00025f * w_star, 0.00045f);

    float T_p0 = T_col[k_src] + dT_pert;
    float qt_p = fminf(q_col[k_src] + dq_pert, 0.045f);
    float h_p  = CP * T_p0 + GRAV * z_agl[k_src] + LV * qt_p;

    // 3. Updraft Entraining Plume Integration
    float h_u[NZ], qt_u[NZ], ql_u[NZ], m_u[NZ];
    for (int k = 0; k < NZ; ++k) {
        h_u[k]  = h_col[k];
        qt_u[k] = q_col[k];
        ql_u[k] = 0.0f;
        m_u[k]  = 0.0f;
    }

    float w_u2 = fmaxf(w_scale * w_scale, 0.36f);
    float w_u2_prev = w_u2;
    float cin_jkg = 0.0f;
    int k_base = -1;
    int k_top  = -1;
    float z_top_cont = 0.0f;

    float T_prev = T_p0;
    for (int k = k_src; k < NZ - 2; ++k) {
        if (k > k_src) {
            float dz_step = fmaxf(z_agl[k] - z_agl[k - 1], 10.0f);
            float eps_k = CU_EPS_BASE + 0.40f / fmaxf(z_agl[k], 200.0f);
            float chi = fminf(eps_k * dz_step, 0.40f);
            h_p  = (1.0f - chi) * h_p  + chi * h_col[k];
            qt_p = (1.0f - chi) * qt_p + chi * q_col[k];
        }

        float Tp, qvp, qlp;
        solve_parcel_mse(h_p, qt_p, z_agl[k], p_col[k], T_prev, &Tp, &qvp, &qlp);
        T_prev = Tp;

        h_u[k]  = h_p;
        qt_u[k] = qt_p;
        ql_u[k] = qlp;

        float Tv_p   = Tp * (1.0f + 0.608f * qvp - qlp);
        float Tv_env = T_col[k] * (1.0f + 0.608f * q_col[k]);
        float buoy   = GRAV * (Tv_p - Tv_env) / fmaxf(Tv_env, 150.0f);

        w_u2_prev = w_u2;
        if (k > k_src) {
            float dz_step = fmaxf(z_agl[k] - z_agl[k - 1], 10.0f);
            float eps_k = CU_EPS_BASE + 0.40f / fmaxf(z_agl[k], 200.0f);
            w_u2 = (w_u2 + 2.0f * 0.50f * buoy * dz_step) / (1.0f + 2.0f * 1.4f * eps_k * dz_step);
            if (buoy < 0.0f && k_base < 0) {
                cin_jkg += (-buoy) * dz_step;
            }
        }

        if (qlp > 1.0e-5f && k_base < 0 && w_u2 > 0.0f && k > k_src) {
            k_base = k;
        }

        if (k_base >= 0) {
            float cld_depth = z_agl[k] - z_agl[k_base];
            if (w_u2 > 0.0f && cld_depth <= CU_DEPTH_MAX && z_agl[k] <= CU_TOP_AGL_MAX) {
                k_top = k;
                z_top_cont = z_agl[k];
            } else if (w_u2 > 0.0f && (cld_depth > CU_DEPTH_ABORT || z_agl[k] > CU_TOP_AGL_MAX + 800.0f)) {
                // Genuine deep convection (>4.4 km) - hand off cleanly to deep_cumulus without a mid-depth dead zone
                clear_col();
                return;
            } else {
                // Continuous zero-crossing height z_top_cont prevents integer k_top level-stepping rings
                if (w_u2 <= 0.0f && k > k_src && k_top >= k_base) {
                    float frac = fminf(fmaxf(w_u2_prev / fmaxf(w_u2_prev - w_u2, 1.0e-6f), 0.0f), 1.0f);
                    z_top_cont = z_agl[k - 1] + frac * (z_agl[k] - z_agl[k - 1]);
                } else if (k_top >= k_base) {
                    z_top_cont = fminf(z_agl[k_base] + CU_DEPTH_MAX, CU_TOP_AGL_MAX);
                }
                break;
            }
        } else if (w_u2 <= 0.0f || z_agl[k] > 3500.0f) {
            break;
        }
    }

    // Must form a coherent shallow cloud layer (at least 2 vertical layers, < 3.6 km depth)
    if (k_base < 1 || k_top <= k_base || (z_agl[k_top] - z_agl[k_base]) < 120.0f || cin_jkg > 35.0f) {
        clear_col();
        return;
    }

    // 4. Cloud-Base Mass Flux Closure + Normalized Mass-Flux Profile m_u[k+1/2]
    float cin_fac = expf(-cin_jkg / fmaxf(w_scale * w_scale + 0.25f, 0.25f));
    float M_b = rho_col[k_base] * CU_C_MB * w_scale * cin_fac * (1.0f - bdy_w) * scu_dx_scale;
    M_b = fminf(fmaxf(M_b, 0.0f), CU_MB_MAX);

    if (M_b < 1.0e-4f) {
        clear_col();
        return;
    }

    float z_base = z_agl[k_base];
    float z_top  = fmaxf(z_top_cont, z_agl[k_top]);
    float depth  = fmaxf(z_top - z_base, 100.0f);

    // Include partial penetration into k_top+1 whenever continuous z_top rises above interface z_int[k_top]
    int k_top_eff = k_top;
    if (k_top < NZ - 2 && z_top > 0.5f * (z_agl[k_top] + z_agl[k_top + 1])) {
        k_top_eff = k_top + 1;
    }

    // Interface mass fluxes at z_int = 0.5*(z[k] + z[k+1]) for k in [k_src .. k_top_eff - 1].
    // C1-smooth cubic top taper (1-s)^2*(1+1.5*s) has zero value AND zero slope at z_top,
    // eliminating discontinuous mass-flux jumps across vertical model levels.
    for (int k = k_src; k < k_top_eff; ++k) {
        float z_int = 0.5f * (z_agl[k] + z_agl[k + 1]);
        float m_raw = 0.0f;
        if (z_int < z_base) {
            float sub_frac = (z_int - z_agl[k_src]) / fmaxf(z_base - z_agl[k_src], 50.0f);
            m_raw = M_b * fminf(fmaxf(0.15f + 0.85f * sub_frac, 0.0f), 1.0f);
        } else if (z_int < z_top) {
            float s = fminf(fmaxf((z_int - z_base) / depth, 0.0f), 1.0f);
            float oms = 1.0f - s;
            m_raw = M_b * oms * oms * (1.0f + 1.5f * s);
        }

        // Strict CFL limiter for conservative explicit mass-flux transport
        float cap_lo = 0.35f * rho_col[k]     * dz_col[k]     / fmaxf(dt, 0.1f);
        float cap_hi = 0.35f * rho_col[k + 1] * dz_col[k + 1] / fmaxf(dt, 0.1f);
        m_u[k] = fminf(m_raw, fminf(cap_lo, cap_hi));
    }
    m_u[k_top_eff] = 0.0f; // Zero mass flux out of cloud top -> exact telescoping conservation

    // 5. Conservative Finite-Volume Mass-Flux Divergence of (MSE h, Total Water qt)
    //    + Detrainment of Shallow Cloud Condensate & Light Drizzle
    float flux_h[NZ], flux_qt[NZ];
    for (int k = 0; k < NZ; ++k) {
        flux_h[k]  = 0.0f;
        flux_qt[k] = 0.0f;
    }

    // Upwind environmental return-flow subsidence (h_col[k+1], q_col[k+1]) eliminates 2*dz
    // centered-difference drying/warming overshoots across sharp stratocumulus inversions.
    for (int k = k_src; k < k_top_eff; ++k) {
        flux_h[k]  = m_u[k] * (h_u[k]  - h_col[k + 1]);
        flux_qt[k] = m_u[k] * (qt_u[k] - q_col[k + 1]);
    }

    float rain_flux_mm_s = 0.0f;
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        if (k >= k_src && k <= k_top_eff) {
            float f_h_dn  = (k > 0) ? flux_h[k - 1]  : 0.0f;
            float f_qt_dn = (k > 0) ? flux_qt[k - 1] : 0.0f;
            float dm_inv  = dt / (rho_col[k] * dz_col[k]);

            float dh  = -(flux_h[k]  - f_h_dn)  * dm_inv;
            float dqt = -(flux_qt[k] - f_qt_dn) * dm_inv;

            float qv_flux_new = fmaxf(q_col[k] + dqt, 1.0e-7f);
            float q_det = 0.0f;
            float dqi_det_k = 0.0f;

            if (k >= k_base && k <= k_top_eff) {
                float s = fminf(fmaxf((z_agl[k] - z_base) / depth, 0.0f), 1.0f);
                float qlk = ql_u[k];

                // Sub-grid shallow cumulus cloud fraction (0.03 to 0.42), scaled by dx awareness
                float cf_cu = fminf(fmaxf((0.06f + 1.8f * (M_b / rho_col[k])) * sqrtf(fmaxf(qlk, 1.0e-6f) / 0.0004f) * (0.4f + 0.6f * sinf(PI * s)) * scu_dx_scale, 0.0f), 0.42f);
                st_aux(cldfra_cu_out, idx, cf_cu);

                // Detrain shallow condensate + light drizzle out of convergent total-water flux
                float m_dn = (k > 0) ? m_u[k - 1] : 0.0f;
                float det_flux = fmaxf(m_dn - m_u[k], 0.0f);
                float q_det_raw = det_flux * qlk * dm_inv;
                float q_avail = fmaxf(qv_flux_new - 1.0e-6f, 0.0f);
                q_det = fminf(q_det_raw, 0.5f * q_avail);

                if (q_det > 0.0f) {
                    float fland = (fr_land != nullptr) ? fr_land[col_2d] : 1.0f;
                    float ql_crit = (fland < 0.5f) ? CU_QL_CRIT_OCN : CU_QL_CRIT_RAIN;
                    float q_precip = 0.0f;
                    float ql_det = q_det;
                    if (qlk > ql_crit) {
                        float p_frac = (fland < 0.5f) ? 0.35f : 0.25f;
                        q_precip = p_frac * q_det;
                        ql_det  -= q_precip;
                        if (qr != nullptr) {
                            float dq_r = 0.60f * q_precip;
                            float q_sfc_drizzle = q_precip - dq_r;
                            st_hydro(qr, idx, fminf(fmaxf(ld_hydro(qr, idx) + dq_r, 0.0f), 0.02f));
                            if (nr != nullptr && dq_r > 0.0f) {
                                st_hydro(nr, idx, fminf(fmaxf(ld_hydro(nr, idx) + dq_r / CU_M_DRIZZLE, 0.0f), 2.0e7f));
                            }
                            rain_flux_mm_s += (q_sfc_drizzle / dm_inv);
                        } else {
                            rain_flux_mm_s += (q_precip / dm_inv); // kg/(m^2*s) == mm/s
                        }
                    }
                    if (ql_det > 0.0f) {
                        float f_ice = fminf(fmaxf((268.15f - T_col[k]) / 12.0f, 0.0f), 1.0f);
                        float dqc_det = ql_det * (1.0f - f_ice);
                        float dqi_det = ql_det * f_ice;
                        dqi_det_k = dqi_det;
                        if (qc != nullptr) {
                            st_hydro(qc, idx, fminf(fmaxf(ld_hydro(qc, idx) + dqc_det, 0.0f), 0.02f));
                        }
                        if (nc != nullptr && dqc_det > 0.0f) {
                            // ~12 um detrained cumulus droplets (m_c = 523.6 * 12um^3 = 9.048e-13 kg)
                            st_hydro(nc, idx, fminf(fmaxf(ld_hydro(nc, idx) + dqc_det / 9.048e-13f, 0.0f), 2.0e9f));
                        }
                        if (qi != nullptr) {
                            st_hydro(qi, idx, fminf(fmaxf(ld_hydro(qi, idx) + dqi_det, 0.0f), 0.02f));
                        }
                        if (ni != nullptr && dqi_det > 0.0f) {
                            // ~30 um detrained cumulus ice crystals (m_i = 261.8 * 30um^3 = 7.069e-12 kg)
                            st_hydro(ni, idx, fminf(fmaxf(ld_hydro(ni, idx) + dqi_det / 7.069e-12f, 0.0f), 2.0e9f));
                        }
                    }
                }
            } else {
                st_aux(cldfra_cu_out, idx, 0.0f);
            }

            float qv_new = fminf(fmaxf(qv_flux_new - q_det, 1.0e-7f), 0.05f);
            float dqv_eff = qv_new - q_col[k];
            // Include L_f latent heat of fusion for detrained ice dqi_det_k!
            float dT = (dh - LV * dqv_eff + LF * dqi_det_k) / CP;
            float th_new = fminf(fmaxf((T_col[k] + dT) / exn_col[k], 150.0f), 650.0f);

            theta[idx] = th_new;
            qv[idx]    = qv_new;
        } else {
            st_aux(cldfra_cu_out, idx, 0.0f);
        }
    }

    rainc_out[col_2d] += rain_flux_mm_s * dt;
    rainc_rate_out[col_2d] = rain_flux_mm_s * 3600.0f;
    cu_base_out[col_2d] = z_base;
    cu_top_out[col_2d]  = z_top;
    cu_massflux_out[col_2d] = M_b;
    cu_active_out[col_2d] = 1.0f;
}

} // extern "C"
