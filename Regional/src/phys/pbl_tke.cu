// src/phys/pbl_tke.cu - CZ-NM Regional: 1.5-Order TKE + Non-Local Counter-Gradient PBL Engine
// Reg-Exp 5 Physics Upgrades:
// - L7:  Snow-aware latent heat (LS over snowpack) in surface moisture flux coupling
// - L8:  Unconditionally stable implicit bulk-aerodynamic surface sensible heat coupling (no 2*dt at dt=90s)
// - L10: Local air density/temperature + virtual moisture buoyancy + full -Kh*N^2 inside CBL + counter-gradient Pb
// - L11: Physical nocturnal turbulence floors (TKE_MIN=0.005, L_MIN=1.0m, PBLH_MIN=30m, ke_floor=0.05)
// - L13: Conservative Holtslag-Boville (1993) non-local counter-gradient transport (theta, qv) + PBL qc/qi diffusion
// - L14: Symmetric conservative TKE vertical diffusion (no diff<=10 cap) + uncrushed free-tropospheric CAT Km
// - L19: Linearly interpolated Ri_b=0.25 PBLH (eliminates vertical level staircases)

#include "common.cuh"

extern "C" {

// ==============================================================================
// 1.5-ORDER TKE PBL PARAMETERS & CONSTANTS
// Wall-consistent neutral law-of-the-wall pair: (C_k^3 / C_eps)^(1/4) = 1.0 exactly,
// and 1 / sqrt(C_k * C_eps) = 3.75 matching surface-layer e_sfc = 3.75 * u*^2!
// ==============================================================================
constexpr float TKE_C_K        = 0.516398f;// Eddy diffusivity constant: Km = C_k * l * sqrt(e)
constexpr float TKE_C_EPS      = 0.137706f;// Dissipation constant: C_eps = C_k^3 -> exact Km = kappa*u*z
constexpr float TKE_PR_NEUT    = 0.85f;    // Neutral/convective turbulent Prandtl number
constexpr float TKE_PR_MAX     = 6.00f;    // Stable-layer Prandtl number cap (suppresses inversion heat leak)
constexpr float TKE_MIN        = 0.005f;   // Background TKE floor [m^2/s^2] (preserves calm winter inversions)
constexpr float TKE_MAX        = 25.0f;    // Safety cap on TKE [m^2/s^2]
constexpr float KM_FREE        = 0.10f;    // Free-troposphere minimum eddy viscosity [m^2/s]
constexpr float KH_FREE        = 0.05f;    // Free-troposphere minimum eddy diffusivity [m^2/s]
constexpr float KM_MAX         = 250.0f;   // Maximum eddy viscosity [m^2/s]
constexpr float KH_MAX         = 350.0f;   // Maximum eddy diffusivity [m^2/s]
constexpr float L_MIN          = 1.0f;     // Minimum mixing length [m] (resolves z_mid=7.5m k=0 law-of-wall!)
constexpr float L_MAX          = 250.0f;   // Maximum mixing length [m]
constexpr float RIB_CRIT       = 0.30f;    // Critical Bulk Richardson number (Vogelezang-Holtslag interpolated PBLH)

// Exact Durran & Klemp (1982) moist Brunt-Vaisala frequency N_m^2 inside saturated cloud layers,
// smoothly falling back to dry/virtual N^2 in clear air.
__device__ __forceinline__ float pbl_calc_n2(
    float th_up, float th_dn,
    float qv_up, float qv_dn,
    float qc_up, float qc_dn,
    float p_up,  float p_dn,
    float inv_dz
) {
    float qv_u = fmaxf(qv_up, 0.0f);
    float qv_d = fmaxf(qv_dn, 0.0f);
    float qc_u = fmaxf(qc_up, 0.0f);
    float qc_d = fmaxf(qc_dn, 0.0f);

    float thv_up = th_up * (1.0f + 0.608f * qv_u);
    float thv_dn = th_dn * (1.0f + 0.608f * qv_d);
    float n2_dry = (GRAV / fmaxf(thv_dn, 180.0f)) * (thv_up - thv_dn) * inv_dz;

    // Require BOTH adjacent layers to contain resolved cloud water before applying
    // saturated Durran-Klemp N_m^2, and blend smoothly over [0, 5e-5 kg/kg] so dry
    // cloud-top inversions never suffer a binary N^2 step across discrete levels.
    float qc_both = fminf(qc_u, qc_d);
    if (qc_both <= 1.0e-7f) {
        return n2_dry;
    }
    float f_sat = fminf(qc_both / 5.0e-5f, 1.0f);

    float p_u = fmaxf(p_up, 500.0f);
    float p_d = fmaxf(p_dn, 500.0f);
    float T_u = fmaxf(th_up * powf(p_u / P_REF, KAPPA), 160.0f);
    float T_d = fmaxf(th_dn * powf(p_d / P_REF, KAPPA), 160.0f);
    float T_m = 0.5f * (T_u + T_d);
    float p_m = 0.5f * (p_u + p_d);

    float Tc = fminf(fmaxf(T_m - 273.15f, -80.0f), 50.0f);
    float es = fminf(611.2f * expf((17.67f * Tc) / (Tc + 243.5f)), 0.5f * p_m);
    float qs = (0.622f * es) / fmaxf(p_m - 0.378f * es, 100.0f);

    float lv_qs_rdt = (LV * qs) / (RD * T_m);
    float gamma_m = (GRAV / CP) * (1.0f + lv_qs_rdt) / (1.0f + (0.622f * LV * LV * qs) / (CP * RD * T_m * T_m));
    float dT_dz = (T_u - T_d) * inv_dz;
    float qt_u = qv_u + qc_u;
    float qt_d = qv_d + qc_d;
    float qt_m = 0.5f * (qt_u + qt_d);
    float dqt_dz = (qt_u - qt_d) * inv_dz;

    float n2_moist = (GRAV / T_m) * (dT_dz + gamma_m) * (1.0f + lv_qs_rdt) - (GRAV / (1.0f + qt_m)) * dqt_dz;
    return (1.0f - f_sat) * n2_dry + f_sat * n2_moist;
}

__device__ __forceinline__ float pbl_van_leer(float a, float b) {
    float prod = a * b;
    return (prod > 0.0f) ? (2.0f * prod / (a + b)) : 0.0f;
}

/**
 * Kernel 0 (Phase 4B): kernel_pbl_advect_tke
 * Positive-definite 3D TVD van Leer horizontal + implicit contravariant vertical advection
 * of prognostic TKE (e), plus zero-gradient lateral halo fill. Reuses idle d_km scratch (0 MB VRAM).
 * Allows mountain-wave rotor and convective plume TKE to advect downwind in sub-km LES!
 */
__global__ void kernel_pbl_advect_tke(
    const aux_t* __restrict__ tke_in,       // [TOTAL_3D]
    aux_t* __restrict__ tke_out,            // [TOTAL_3D] scratch output (e.g. idle d_km)
    const float* __restrict__ u_atm,        // [TOTAL_3D]
    const float* __restrict__ v_atm,        // [TOTAL_3D]
    const float* __restrict__ w_atm,        // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D]
    const float* __restrict__ msft,         // nullable [TOTAL_2D]
    float dt,
    float inv_dx,
    float inv_dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    // Halo cells: zero-gradient copy from nearest physical interior cell (eliminates stale halo TKE!)
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        int ti_c = min(max(ti, HALO), HALO + NX - 1);
        int tj_c = min(max(tj, HALO), HALO + NY - 1);
        int col_c = tj_c * NX_STRIDE + ti_c;
        for (int k = 0; k < NZ; ++k) {
            float ev = fminf(fmaxf(ld_aux(tke_in, k * TOTAL_2D + col_c), TKE_MIN), TKE_MAX);
            st_aux(tke_out, k * TOTAL_2D + col_2d, ev);
        }
        return;
    }

    float m = (msft != nullptr) ? msft[col_2d] : 1.0f;
    float idx_m = inv_dx * m;
    float idy_m = inv_dy * m;
    float inv_2dx = 0.5f * idx_m;
    float inv_2dy = 0.5f * idy_m;

    float e_col[NZ], w_rel[NZ], dz_col[NZ];

    for (int k = 0; k < NZ; ++k) {
        int off = k * TOTAL_2D;
        int idx = off + col_2d;

        int idx_im2 = off + tj * NX_STRIDE + (ti - 2);
        int idx_im1 = off + tj * NX_STRIDE + (ti - 1);
        int idx_ip1 = off + tj * NX_STRIDE + (ti + 1);
        int idx_ip2 = off + tj * NX_STRIDE + (ti + 2);
        int idx_jm2 = off + (tj - 2) * NX_STRIDE + ti;
        int idx_jm1 = off + (tj - 1) * NX_STRIDE + ti;
        int idx_jp1 = off + (tj + 1) * NX_STRIDE + ti;
        int idx_jp2 = off + (tj + 2) * NX_STRIDE + ti;

        float ec   = fmaxf(ld_aux(tke_in, idx), TKE_MIN);
        float exm2 = fmaxf(ld_aux(tke_in, idx_im2), TKE_MIN), exm1 = fmaxf(ld_aux(tke_in, idx_im1), TKE_MIN);
        float exp1 = fmaxf(ld_aux(tke_in, idx_ip1), TKE_MIN), exp2 = fmaxf(ld_aux(tke_in, idx_ip2), TKE_MIN);
        float eym2 = fmaxf(ld_aux(tke_in, idx_jm2), TKE_MIN), eym1 = fmaxf(ld_aux(tke_in, idx_jm1), TKE_MIN);
        float eyp1 = fmaxf(ld_aux(tke_in, idx_jp1), TKE_MIN), eyp2 = fmaxf(ld_aux(tke_in, idx_jp2), TKE_MIN);

        float u_val = u_atm[idx];
        float v_val = v_atm[idx];
        float w_val = (w_atm != nullptr) ? w_atm[idx] : 0.0f;

        float sx = (z3d_w[idx_ip1] - z3d_w[idx_im1]) * inv_2dx;
        float sy = (z3d_w[idx_jp1] - z3d_w[idx_jm1]) * inv_2dy;
        w_rel[k] = (k > 0 && k < NZ - 1) ? (w_val - (u_val * sx + v_val * sy)) : 0.0f;
        dz_col[k] = (k < NZ - 1)
                  ? fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f)
                  : fmaxf(z3d_w[idx] - z3d_w[(k - 1) * TOTAL_2D + col_2d], 5.0f);

        // Positivity-preserving 2D van Leer TVD horizontal advection (CFL-guarded <= 0.45 per axis)
        float cx_raw = fabsf(u_val) * dt * idx_m;
        float cy_raw = fabsf(v_val) * dt * idy_m;
        float c_sum  = cx_raw + cy_raw;
        float c_sc   = (c_sum > 0.85f) ? (0.85f / c_sum) : 1.0f;
        float dt_h   = dt * c_sc;
        float cx     = cx_raw * c_sc;
        float cy     = cy_raw * c_sc;

        float de_dx;
        if (u_val >= 0.0f) {
            float sl_c  = pbl_van_leer(ec   - exm1, exp1 - ec);
            float sl_m1 = pbl_van_leer(exm1 - exm2, ec   - exm1);
            de_dx = ((ec + 0.5f * (1.0f - cx) * sl_c) - (exm1 + 0.5f * (1.0f - cx) * sl_m1)) * idx_m;
        } else {
            float sl_c  = pbl_van_leer(exp1 - ec,   ec   - exm1);
            float sl_p1 = pbl_van_leer(exp2 - exp1, exp1 - ec);
            de_dx = ((exp1 - 0.5f * (1.0f - cx) * sl_p1) - (ec - 0.5f * (1.0f - cx) * sl_c)) * idx_m;
        }

        float de_dy;
        if (v_val >= 0.0f) {
            float sl_c  = pbl_van_leer(ec   - eym1, eyp1 - ec);
            float sl_m1 = pbl_van_leer(eym1 - eym2, ec   - eym1);
            de_dy = ((ec + 0.5f * (1.0f - cy) * sl_c) - (eym1 + 0.5f * (1.0f - cy) * sl_m1)) * idy_m;
        } else {
            float sl_c  = pbl_van_leer(eyp1 - ec,   ec   - eym1);
            float sl_p1 = pbl_van_leer(eyp2 - eyp1, eyp1 - ec);
            de_dy = ((eyp1 - 0.5f * (1.0f - cy) * sl_p1) - (ec - 0.5f * (1.0f - cy) * sl_c)) * idy_m;
        }

        e_col[k] = fminf(fmaxf(ec - dt_h * (u_val * de_dx + v_val * de_dy), TKE_MIN), TKE_MAX);
    }

    // Unconditionally stable implicit upwind vertical advection (k = 1..NZ-2)
    for (int k = 1; k < NZ - 1; ++k) {
        float w_up = fmaxf(w_rel[k], 0.0f);
        if (w_up > 1.0e-3f) {
            float c_up = (w_up * dt) / dz_col[k - 1];
            e_col[k] = (e_col[k] + c_up * e_col[k - 1]) / (1.0f + c_up);
        }
    }
    for (int k = NZ - 2; k >= 1; --k) {
        float w_dn = fmaxf(-w_rel[k], 0.0f);
        if (w_dn > 1.0e-3f) {
            float c_dn = (w_dn * dt) / dz_col[k];
            e_col[k] = (e_col[k] + c_dn * e_col[k + 1]) / (1.0f + c_dn);
        }
    }

    for (int k = 0; k < NZ; ++k) {
        st_aux(tke_out, k * TOTAL_2D + col_2d, fminf(fmaxf(e_col[k], TKE_MIN), TKE_MAX));
    }
}

/**
 * Kernel 1: kernel_pbl_diagnose_length_and_pblh
 * Computes:
 * - Smoothly interpolated Planetary Boundary Layer Height (PBLH) via Bulk Richardson Number (Rib = 0.25)
 * - Master mixing length scale l(z) (Blackadar asymptotic + Deardorff buoyancy length scale)
 */
__global__ void kernel_pbl_diagnose_length_and_pblh(
    const float* __restrict__ u_atm,        // [TOTAL_3D]
    const float* __restrict__ v_atm,        // [TOTAL_3D]
    const float* __restrict__ th_atm,       // [TOTAL_3D] Total potential temperature [K]
    const float* __restrict__ qv_atm,       // [TOTAL_3D] Specific humidity [kg/kg]
    const hydro_t* __restrict__ qc_atm,     // nullable [TOTAL_3D] Cloud liquid water for moist N_m^2
    const float* __restrict__ p_base,       // [TOTAL_3D]
    const float* __restrict__ p_atm,        // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D] Interface heights [m]
    const aux_t* __restrict__ tke,          // [TOTAL_3D] Turbulent Kinetic Energy [m^2/s^2]
    const float* __restrict__ z0_in,        // [TOTAL_2D] Surface roughness length [m]
    const float* __restrict__ hfx,          // [TOTAL_2D] Upward sensible heat flux [W/m^2]
    aux_t* __restrict__ el,                 // [TOTAL_3D] Mixing length scale [m]
    float* __restrict__ pblh_out            // [TOTAL_2D] Diagnostic PBL height [m]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti < HALO || ti >= HALO + NX || tj < HALO || tj >= HALO + NY) return;
    int col_2d = tj * NX_STRIDE + ti;

    float z_sfc = z3d_w[col_2d];
    float z0 = fmaxf(z0_in[col_2d], 0.0001f);

    // -------------------------------------------------------------------------
    // Pass 1: Smoothly Interpolated PBLH using Bulk Richardson Number (Rib = 0.25)
    // -------------------------------------------------------------------------
    int idx_k0 = col_2d;
    float th0 = th_atm[idx_k0];
    float q0  = fmaxf(qv_atm[idx_k0], 0.0f);
    float thv_sfc = th0 * (1.0f + 0.608f * q0);

    float h_sfc = fmaxf(hfx[col_2d], 0.0f);
    // Convective CBL parcel reference tracks running minimum thv up to 150 m AGL as k ascends
    // (never looking ahead past k, so a superadiabatic surface layer can NEVER falsely trigger
    // Rib >= 0.30 and collapse PBLH to 30 m!) plus physical YSU thermal excess (<= 1.0 K).
    // Nocturnal/winter stable layers (h_sfc <= 5 W/m^2) remain bit-for-bit on thv_sfc with 0 excess.
    float thv_ref = thv_sfc;
    float b_excess = (h_sfc > 5.0f) ? fminf(h_sfc * 0.0040f, 1.0f) : 0.0f;

    float z_prev = 0.5f * fmaxf(z3d_w[TOTAL_2D + col_2d] - z_sfc, 5.0f);
    float rib_prev = 0.0f;
    float pblh = (h_sfc > 5.0f) ? 400.0f : 30.0f;
    bool found_pblh = false;

    for (int k = 1; k < NZ - 1; ++k) {
        int idx_k = k * TOTAL_2D + col_2d;
        float z_k = 0.5f * (z3d_w[idx_k] + z3d_w[(k + 1) * TOTAL_2D + col_2d]) - z_sfc;

        float u_k = u_atm[idx_k];
        float v_k = v_atm[idx_k];
        float wspd2 = u_k * u_k + v_k * v_k + 0.25f;

        float th_k = th_atm[idx_k];
        float q_k  = fmaxf(qv_atm[idx_k], 0.0f);
        float thv_k = th_k * (1.0f + 0.608f * q_k);

        if (h_sfc > 5.0f && z_k <= 150.0f) {
            thv_ref = fminf(thv_ref, thv_k);
        }

        float delta_thv = thv_k - (thv_ref + b_excess);
        float rib = (GRAV / fmaxf(thv_sfc, 180.0f)) * delta_thv * z_k / wspd2;

        if (rib >= RIB_CRIT && !found_pblh) {
            // L19: Linear interpolation between z_prev and z_k removes level staircase jumps
            if (k > 1 && rib > rib_prev + 1.0e-5f) {
                float frac = fminf(fmaxf((RIB_CRIT - rib_prev) / (rib - rib_prev), 0.0f), 1.0f);
                pblh = z_prev + frac * (z_k - z_prev);
            } else {
                pblh = z_k;
            }
            found_pblh = true;
            break;
        }
        z_prev = z_k;
        rib_prev = rib;
    }
    pblh = fminf(fmaxf(pblh, 30.0f), 3000.0f);
    pblh_out[col_2d] = pblh;

    // -------------------------------------------------------------------------
    // Pass 2: Master Mixing Length Scale l(z) along all NZ interfaces
    // -------------------------------------------------------------------------
    float l_inf_pbl = fminf(fmaxf(0.20f * pblh, 10.0f), L_MAX);

    for (int k = 0; k < NZ; ++k) {
        int idx_k = k * TOTAL_2D + col_2d;
        float z_agl = fmaxf(z3d_w[idx_k] - z_sfc, 0.0f);

        // Smooth transition of asymptotic scale from PBL to free atmosphere (15 m free-trop CAT scale)
        float l_inf = (z_agl <= pblh)
                    ? l_inf_pbl
                    : (l_inf_pbl * expf(-(z_agl - pblh) / 300.0f) + 15.0f * (1.0f - expf(-(z_agl - pblh) / 300.0f)));
        float kz = VON_KARMAN * (z_agl + z0);
        float l_blackadar = kz / (1.0f + (kz / fmaxf(l_inf, 5.0f)));

        float l_mix = l_blackadar;
        if (k > 0 && k < NZ - 1) {
            int idx_km1 = (k - 1) * TOTAL_2D + col_2d;
            float dz = fmaxf(0.5f * (z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[(k - 1) * TOTAL_2D + col_2d]), 5.0f);
            float qc_up = (qc_atm != nullptr) ? ld_hydro(qc_atm, idx_k)   : 0.0f;
            float qc_dn = (qc_atm != nullptr) ? ld_hydro(qc_atm, idx_km1) : 0.0f;
            float p_up  = p_base[idx_k]   + p_atm[idx_k];
            float p_dn  = p_base[idx_km1] + p_atm[idx_km1];
            float n2 = pbl_calc_n2(th_atm[idx_k], th_atm[idx_km1], qv_atm[idx_k], qv_atm[idx_km1], qc_up, qc_dn, p_up, p_dn, 1.0f / dz);

            if (n2 > 1.0e-5f) {
                float e_val = fmaxf(ld_aux(tke, idx_k), TKE_MIN);
                float l_b = 0.76f * sqrtf(e_val / n2) + L_MIN;
                l_mix = fminf(l_mix, l_b);
            }
            #if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
            // Deardorff (1980) 3D anisotropic LES grid-filter length cap (dx * dy * dz)^(1/3)
            float l_les = cbrtf(CZNM_DX_M * CZNM_DX_M * dz);
            l_mix = fminf(l_mix, l_les);
            #endif
        }

        l_mix = fminf(fmaxf(l_mix, L_MIN), L_MAX);
        st_aux(el, idx_k, l_mix);
    }
}

/**
 * Kernel 2: kernel_pbl_advance_tke
 * Advances prognostic TKE with local density/moisture buoyancy, full -Kh*N^2 stability,
 * Holtslag-Boville counter-gradient CBL production, and conservative vertical TKE diffusion.
 */
__global__ void kernel_pbl_advance_tke(
    aux_t* __restrict__ tke,                // [TOTAL_3D] Prognostic TKE [m^2/s^2]
    const float* __restrict__ u_atm,        // [TOTAL_3D]
    const float* __restrict__ v_atm,        // [TOTAL_3D]
    const float* __restrict__ w_atm,        // nullable [TOTAL_3D] for 3D LES strain production
    const float* __restrict__ th_atm,       // [TOTAL_3D]
    const float* __restrict__ qv_atm,       // [TOTAL_3D]
    const hydro_t* __restrict__ qc_atm,     // nullable [TOTAL_3D] Cloud liquid water for moist N_m^2
    const float* __restrict__ p_base,       // [TOTAL_3D]
    const float* __restrict__ p_atm,        // [TOTAL_3D]
    const float* __restrict__ z3d_w,        // [TOTAL_3D]
    const float* __restrict__ msft,         // nullable [TOTAL_2D] map scale factor for 3D strain
    const aux_t* __restrict__ el,           // [TOTAL_3D] Mixing length scale [m]
    const float* __restrict__ ustar,        // [TOTAL_2D] Friction velocity [m/s]
    const float* __restrict__ hfx,          // [TOTAL_2D] Sensible heat flux [W/m^2]
    const float* __restrict__ qfx,          // [TOTAL_2D] Latent heat flux [W/m^2] (nullable)
    const float* __restrict__ pblh_in,      // [TOTAL_2D] PBL height [m]
    const float* __restrict__ lat_deg,      // nullable [TOTAL_2D] Local latitude [deg] for f(lat)
    aux_t* __restrict__ km_out,             // [TOTAL_3D] Eddy viscosity Km [m^2/s]
    aux_t* __restrict__ kh_out,             // [TOTAL_3D] Eddy diffusivity Kh [m^2/s]
    float dt,                               // Physics time step [s]
    float dx,                               // Grid spacing x [m]
    float dy                                // Grid spacing y [m]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti < HALO || ti >= HALO + NX || tj < HALO || tj >= HALO + NY) return;
    int col_2d = tj * NX_STRIDE + ti;

    float e_col[NZ], l_col[NZ], km_col[NZ], kh_col[NZ], z_col[NZ], pr_col[NZ], ke_col[NZ], n2_col[NZ];

    #pragma unroll
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        e_col[k] = fmaxf(ld_aux(tke, idx), TKE_MIN);
        l_col[k] = ld_aux(el, idx);
        z_col[k] = z3d_w[idx];
    }

    float z_sfc = z_col[0];
    float pblh  = pblh_in[col_2d];
    float ust   = fmaxf(ustar[col_2d], 0.01f);
    float h_sfc = hfx[col_2d];
    float q_sfc = (qfx != nullptr) ? qfx[col_2d] : 0.0f;

    // L10: True local surface density, Exner, and virtual buoyancy flux (H + 0.608*T*LE/LV)
    float p0   = fmaxf(p_base[col_2d] + p_atm[col_2d], 10000.0f);
    float th0  = fmaxf(th_atm[col_2d], 180.0f);
    float q0   = fmaxf(qv_atm[col_2d], 0.0f);
    float pi0  = powf(p0 / P_REF, KAPPA);
    float t0   = th0 * pi0;
    float rho0 = p0 / (RD * t0 * (1.0f + 0.608f * q0));
    float thv0 = th0 * (1.0f + 0.608f * q0);

    float wth_sfc = (h_sfc / (rho0 * CP)) / pi0;
    float wq_sfc  = q_sfc / (rho0 * LV);
    float b_surf  = (GRAV / thv0) * (wth_sfc + 0.608f * th0 * wq_sfc);
    float w_star  = (b_surf > 0.0f) ? cbrtf(b_surf * pblh) : 0.0f;

    // -------------------------------------------------------------------------
    // 1. Physical Surface Boundary Condition: e(z=0) = 3.75 * u*^2 + 0.5 * w*^2
    // -------------------------------------------------------------------------
    float e_sfc = fminf(fmaxf(3.75f * ust * ust + 0.5f * w_star * w_star, TKE_MIN), TKE_MAX);
    e_col[0] = e_sfc;

    // Shin-Hong (2015) / Honnert (2011) gray-zone CBL non-local partition P_NL = (dx/h)^3 / (1 + (dx/h)^3):
    // Drops below 5% once dx/h < 0.37 (e.g. 400 m in 1.5 km CBL -> 1.9%), stopping kh_conv from smothering
    // resolved thermals while keeping smooth subgrid transport in shallow morning/winter BLs (dx/h >= 1)!
    float m_sfc = (msft != nullptr) ? msft[col_2d] : 1.0f;
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
    float dx_h_les = CZNM_DX_M / fmaxf(pblh, 100.0f);
    float dx_h3    = dx_h_les * dx_h_les * dx_h_les;
    float f_nl_les = dx_h3 / (1.0f + dx_h3);
    // Wall-consistent Deardorff (c_k, c_eps) helper: blends cleanly to TKE_C_K/TKE_C_EPS near the wall
    // (preserving Km/(kappa*u*z) = 1.0) and exact Deardorff (0.10, 0.93) aloft!
    auto calc_les_ck_ceps = [&](float z_agl_k, float dz_k, float& ck_out, float& ceps_out) {
        float delta_3d = cbrtf((dx * dy * fmaxf(dz_k, 5.0f)) / fmaxf(m_sfc * m_sfc, 0.25f));
        float z_w_norm = z_agl_k / fmaxf(0.60f * delta_3d, 20.0f);
        float f_wall   = expf(-z_w_norm * z_w_norm);
        float f_blend  = fmaxf(f_wall, f_nl_les);
        // Geometric blend preserves (c_k^3 / c_eps)^(1/4) ~ 1.0 near wall & exact (0.10, 0.93) aloft!
        ck_out   = 0.10f * powf(TKE_C_K / 0.10f, f_blend);
        ceps_out = 0.93f * powf(TKE_C_EPS / 0.93f, f_blend);
    };
#else
    float f_nl_les = 1.0f;
#endif

    // -------------------------------------------------------------------------
    // 2. Pre-estimate Km and stability-dependent Kh (Pr_t(Ri_g)) using moist N_m^2 in clouds
    // -------------------------------------------------------------------------
    float ck_col[NZ], ceps_col[NZ];
    for (int k = 0; k < NZ; ++k) {
        float pr_t = TKE_PR_NEUT;
        float n2_k = 0.0f;
        float dz_k = (k > 0 && k < NZ - 1) ? fmaxf(0.5f * (z_col[k + 1] - z_col[k - 1]), 5.0f) : 15.0f;
        if (k > 0 && k < NZ - 1) {
            int idx_k = k * TOTAL_2D + col_2d;
            int idx_km1 = (k - 1) * TOTAL_2D + col_2d;
            float inv_dz = 1.0f / dz_k;
            float du = (u_atm[idx_k] - u_atm[idx_km1]) * inv_dz;
            float dv = (v_atm[idx_k] - v_atm[idx_km1]) * inv_dz;
            float s2 = du * du + dv * dv + 1.0e-6f;
            float qc_up = (qc_atm != nullptr) ? ld_hydro(qc_atm, idx_k)   : 0.0f;
            float qc_dn = (qc_atm != nullptr) ? ld_hydro(qc_atm, idx_km1) : 0.0f;
            float p_up  = p_base[idx_k]   + p_atm[idx_k];
            float p_dn  = p_base[idx_km1] + p_atm[idx_km1];
            n2_k = pbl_calc_n2(th_atm[idx_k], th_atm[idx_km1], qv_atm[idx_k], qv_atm[idx_km1], qc_up, qc_dn, p_up, p_dn, inv_dz);
            if (n2_k > 0.0f) {
                float ri_g = fminf(n2_k / s2, 10.0f);
                pr_t = fminf(TKE_PR_NEUT * (1.0f + 1.5f * ri_g), TKE_PR_MAX);
            } else if (b_surf > 0.0f && (z_col[k] - z_sfc) < pblh) {
                // Unstable CBL convective Prandtl number (Mellor-Yamada / Holtslag-Boville)
                pr_t = 0.65f;
            }
        }
        n2_col[k] = n2_k;
        pr_col[k] = pr_t;

#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        float ck_k, ceps_k;
        calc_les_ck_ceps(fmaxf(z_col[k] - z_sfc, 0.0f), dz_k, ck_k, ceps_k);
        ck_col[k] = ck_k;
        ceps_col[k] = ceps_k;
#else
        ck_col[k] = TKE_C_K;
        ceps_col[k] = TKE_C_EPS;
#endif
        float km = ck_col[k] * l_col[k] * sqrtf(e_col[k]);
        km = fminf(fmaxf(km, KM_FREE), KM_MAX);
        km_col[k] = km;
        kh_col[k] = fminf(fmaxf(km / pr_t, KH_FREE), KH_MAX);
    }

    // -------------------------------------------------------------------------
    // 3. Shear (Full 3D Strain in LES, 1D in Mesoscale) + Moist Buoyancy + Dissipation
    // -------------------------------------------------------------------------
    float e_prod[NZ];
    e_prod[0] = e_col[0];
    e_prod[NZ - 1] = TKE_MIN;

#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;
    float inv_2dx_s = m_sfc / fmaxf(2.0f * dx, 1.0f);
    float inv_2dy_s = m_sfc / fmaxf(2.0f * dy, 1.0f);
#endif

    for (int k = 1; k < NZ - 1; ++k) {
        int off     = k * TOTAL_2D;
        int idx_k   = off + col_2d;
        int idx_km1 = (k - 1) * TOTAL_2D + col_2d;

        float dz = fmaxf(0.5f * (z_col[k + 1] - z_col[k - 1]), 5.0f);
        float inv_dz = 1.0f / dz;
        float z_agl = z_col[k] - z_sfc;

        float du_dz = (u_atm[idx_k] - u_atm[idx_km1]) * inv_dz;
        float dv_dz = (v_atm[idx_k] - v_atm[idx_km1]) * inv_dz;
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        // Full 3D Deardorff strain-rate tensor shear production: P_s = K_m * (2 * S_ij * S_ij)
        float sx = (z3d_w[off + col_ip] - z3d_w[off + col_im]) * inv_2dx_s;
        float sy = (z3d_w[off + col_jp] - z3d_w[off + col_jm]) * inv_2dy_s;
        float du_dx = (u_atm[off + col_ip] - u_atm[off + col_im]) * inv_2dx_s - sx * du_dz;
        float dv_dx = (v_atm[off + col_ip] - v_atm[off + col_im]) * inv_2dx_s - sx * dv_dz;
        float du_dy = (u_atm[off + col_jp] - u_atm[off + col_jm]) * inv_2dy_s - sy * du_dz;
        float dv_dy = (v_atm[off + col_jp] - v_atm[off + col_jm]) * inv_2dy_s - sy * dv_dz;
        float dw_dz = 0.0f, dw_dx = 0.0f, dw_dy = 0.0f;
        if (w_atm != nullptr) {
            int idx_kp1 = (k + 1) * TOTAL_2D + col_2d;
            float dz_2 = fmaxf(z_col[k + 1] - z_col[k - 1], 5.0f);
            dw_dz = (w_atm[idx_kp1] - w_atm[idx_km1]) / dz_2;
            dw_dx = (w_atm[off + col_ip] - w_atm[off + col_im]) * inv_2dx_s - sx * dw_dz;
            dw_dy = (w_atm[off + col_jp] - w_atm[off + col_jm]) * inv_2dy_s - sy * dw_dz;
        }
        float s12_2 = du_dy + dv_dx;
        float s13_2 = du_dz + dw_dx;
        float s23_2 = dv_dz + dw_dy;
        float s3d2  = 2.0f * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz)
                    + s12_2 * s12_2 + s13_2 * s13_2 + s23_2 * s23_2;
        float ps = km_col[k] * s3d2;
#else
        float ps = km_col[k] * (du_dz * du_dz + dv_dz * dv_dz);
#endif

        // Reuse precomputed moist N_m^2 (clear-air N^2 outside clouds); convex non-double-counted CBL blend!
        float n2 = n2_col[k];
        float pb_local = -kh_col[k] * n2;
        float pb = pb_local;
        if (b_surf > 0.0f && z_agl < pblh) {
            float z_frac = z_agl / fmaxf(pblh, 50.0f);
            float entr_taper = (z_frac < 0.85f)
                             ? (1.0f - 0.85f * z_frac)
                             : (0.2775f - 0.4775f * ((z_frac - 0.85f) / 0.15f));
            float inv_damp = (n2 > 0.0f) ? (kh_col[k] * n2 * (z_frac * z_frac)) : 0.0f;
            float pb_cbl = b_surf * entr_taper - inv_damp;
            // Convex Shin-Hong blend: mesoscale f_nl=1 -> pb_cbl; resolved LES f_nl<0.05 -> local -Kh*N_m^2!
            pb = f_nl_les * pb_cbl + (1.0f - f_nl_les) * pb_local;
        }

        float e_old = e_col[k];
        float l_mix = l_col[k];
        float denom_diss = 1.0f + dt * (ceps_col[k] * sqrtf(e_old) / l_mix + fmaxf(-pb, 0.0f) / e_old);
        float e_new = (e_old + dt * (ps + fmaxf(pb, 0.0f))) / denom_diss;
        e_prod[k] = fminf(fmaxf(e_new, TKE_MIN), TKE_MAX);
    }

    // -------------------------------------------------------------------------
    // 4. Symmetric Conservative Implicit Vertical Diffusion of TKE (L11 & L14: no diff<=10 cap!)
    // -------------------------------------------------------------------------
    for (int k = 0; k < NZ; ++k) {
        float z_agl = z_col[k] - z_sfc;
        float ke_conv = (b_surf > 0.0f && z_agl < pblh)
                      ? (0.35f * f_nl_les * w_star * z_agl * (1.0f - z_agl / fmaxf(pblh, 50.0f)))
                      : 0.0f;
        float ke_floor = (z_agl < pblh) ? 0.15f : 0.05f;
        ke_col[k] = fmaxf(1.2f * km_col[k] + ke_conv, ke_floor);
    }

    float a[NZ], b[NZ], c[NZ], d[NZ];
    a[0] = 0.0f; b[0] = 1.0f; c[0] = 0.0f; d[0] = e_col[0];

    for (int k = 1; k < NZ - 1; ++k) {
        float dz_dn = fmaxf(z_col[k] - z_col[k - 1], 5.0f);
        float dz_up = fmaxf(z_col[k + 1] - z_col[k], 5.0f);
        float dz_mid = 0.5f * (dz_dn + dz_up);

        float ke_dn = 0.5f * (ke_col[k - 1] + ke_col[k]);
        float ke_up = 0.5f * (ke_col[k] + ke_col[k + 1]);
        float diff_dn = ke_dn * dt / (dz_mid * dz_dn);
        float diff_up = ke_up * dt / (dz_mid * dz_up);

        a[k] = -diff_dn;
        b[k] = 1.0f + diff_dn + diff_up;
        c[k] = -diff_up;
        d[k] = e_prod[k];
    }

    a[NZ - 1] = 0.0f; b[NZ - 1] = 1.0f; c[NZ - 1] = 0.0f; d[NZ - 1] = TKE_MIN;

    float c_prime[NZ], d_prime[NZ];
    c_prime[0] = c[0] / b[0];
    d_prime[0] = d[0] / b[0];
    for (int k = 1; k < NZ; ++k) {
        float denom = b[k] - a[k] * c_prime[k - 1];
        c_prime[k] = (k < NZ - 1) ? (c[k] / denom) : 0.0f;
        d_prime[k] = (d[k] - a[k] * d_prime[k - 1]) / denom;
    }

    e_col[NZ - 1] = d_prime[NZ - 1];
    for (int k = NZ - 2; k >= 0; --k) {
        e_col[k] = d_prime[k] - c_prime[k] * e_col[k + 1];
    }

    // -------------------------------------------------------------------------
    // 5. Store back updated TKE and compute final Km and Kh from new TKE
    //    Phase 3 (B5): Add decoupled mechanical Ekman momentum coupling (Km ONLY;
    //    thermal Kh remains strictly local TKE-limited to preserve winter inversions
    //    and stratus) matching Global phys_pbl.cu so winter land cyclones spin down
    //    via Ekman pumping instead of over-deepening over snowpacks.
    // -------------------------------------------------------------------------
    float inv_l_mo = (b_surf < 0.0f)
                   ? fminf((0.40f * (-b_surf)) / fmaxf(ust * ust * ust, 1.0e-5f), 0.15f)
                   : 0.0f;
    // Exact local Coriolis Ekman depth h_pbl_m = 0.18 * u* / |f(lat)| (replaces hardcoded 50N 1636*ust)
    float lat_v = (lat_deg != nullptr) ? lat_deg[col_2d] : 50.0f;
    float f_cor = fmaxf(2.0f * 7.292115e-5f * fabsf(sinf(lat_v * DEG2RAD)), 2.5e-5f);
    float h_pbl_m = fmaxf(pblh, fminf(0.18f * ust / f_cor, 2200.0f));
    float w_s_c = (b_surf > 0.0f) ? cbrtf(ust * ust * ust + 0.6f * w_star * w_star * w_star) : 0.0f;

    for (int k = 0; k < NZ; ++k) {
        float e_updated = fminf(fmaxf(e_col[k], TKE_MIN), TKE_MAX);
        st_aux(tke, k * TOTAL_2D + col_2d, e_updated);

        float km_tke = ck_col[k] * l_col[k] * sqrtf(e_updated);
        km_tke = fminf(fmaxf(km_tke, KM_FREE), KM_MAX);

        float z_agl_k = fmaxf(z_col[k] - z_sfc, 0.0f);
        float km_mech = 0.0f;
        if (z_agl_k > 0.0f && z_agl_k < h_pbl_m) {
            float zm_norm = fminf(z_agl_k / h_pbl_m, 1.0f);
            float phi_m   = (inv_l_mo > 0.0f) ? fminf(1.0f + 1.5f * z_agl_k * inv_l_mo, 2.5f) : 1.0f;
            km_mech = f_nl_les * (VON_KARMAN * ust * z_agl_k * (1.0f - zm_norm) * (1.0f - zm_norm)) / phi_m;
        }
        float km_conv = 0.0f;
        float kh_conv = 0.0f;
        if (b_surf > 0.0f && z_agl_k > 0.0f && z_agl_k < pblh) {
            float zc_norm = fminf(z_agl_k / pblh, 1.0f);
            float stab_gate = 1.0f / (1.0f + fmaxf(n2_col[k], 0.0f) / 5.0e-5f);
            // Shin-Hong (2015) / Honnert (2011) gray-zone CBL handoff: f_nl_les < 5% for dx/h < 0.37!
            // Stops kh_conv from smothering resolved 400 m thermals while wall-consistent c_k handles k=0..3.
            float k_c_base = f_nl_les * stab_gate * VON_KARMAN * w_s_c * z_agl_k * (1.0f - zc_norm) * (1.0f - zc_norm);
            km_conv = k_c_base;
            kh_conv = k_c_base / 0.65f;
        }
        float km = fminf(fmaxf(km_tke, fmaxf(km_mech, km_conv)), KM_MAX);
        float kh = fminf(fmaxf(fmaxf(km_tke, 0.55f * km_mech) / pr_col[k], kh_conv), KH_MAX);
        kh = fmaxf(kh, KH_FREE);

        st_aux(km_out, k * TOTAL_2D + col_2d, km);
        st_aux(kh_out, k * TOTAL_2D + col_2d, kh);
    }
}

/**
 * Kernel 3: kernel_pbl_vertical_diffusion
 * Unconditionally stable mass-conserving implicit vertical diffusion for u, v, th, qv,
 * plus optional qc/qi cloud diffusion, Holtslag-Boville non-local counter-gradient transport,
 * and implicit surface heat coupling (prevents 2*dt oscillations over windy mountains at dt=90s).
 */
__global__ void kernel_pbl_vertical_diffusion(
    float* __restrict__ u_atm,          // [TOTAL_3D]
    float* __restrict__ v_atm,          // [TOTAL_3D]
    float* __restrict__ w_atm,          // nullable [TOTAL_3D] vertical velocity (Phase 4B vertical diffusion!)
    float* __restrict__ th_atm,         // [TOTAL_3D]
    float* __restrict__ qv_atm,         // [TOTAL_3D]
    hydro_t* __restrict__ qc_atm,       // nullable [TOTAL_3D] cloud liquid water (L13)
    hydro_t* __restrict__ qi_atm,       // nullable [TOTAL_3D] cloud ice (L13)
    hydro_t* __restrict__ nc_atm,       // nullable [TOTAL_3D] cloud droplet number [#/kg] (paired with qc)
    hydro_t* __restrict__ ni_atm,       // nullable [TOTAL_3D] cloud ice crystal number [#/kg] (paired with qi)
    const aux_t* __restrict__ km,       // [TOTAL_3D] Eddy viscosity [m^2/s]
    const aux_t* __restrict__ kh,       // [TOTAL_3D] Eddy diffusivity [m^2/s]
    const float* __restrict__ z3d_w,    // [TOTAL_3D] Interface heights [m]
    const float* __restrict__ p_base,   // [TOTAL_3D]
    const float* __restrict__ p_atm,    // [TOTAL_3D]
    const float* __restrict__ tau_x,    // [TOTAL_2D] Surface stress x [N/m^2]
    const float* __restrict__ tau_y,    // [TOTAL_2D] Surface stress y [N/m^2]
    const float* __restrict__ hfx,      // [TOTAL_2D] Upward sensible heat flux [W/m^2]
    const float* __restrict__ qfx,      // [TOTAL_2D] Upward latent heat flux [W/m^2]
    const float* __restrict__ ch_in,    // nullable [TOTAL_2D] Heat exchange coeff Ch (L8 implicit H)
    const float* __restrict__ cd_in,    // nullable [TOTAL_2D] Drag coeff Cd
    const float* __restrict__ ustar_in, // nullable [TOTAL_2D] Friction velocity u*
    const float* __restrict__ pblh_in,  // nullable [TOTAL_2D] PBL height [m] (L13 counter-gradient)
    const float* __restrict__ snow_h_in,// nullable [TOTAL_2D] Snow depth [m] (L7 LS over snow)
    float dt,                           // Physics time step [s]
    const float* __restrict__ f_woody_in// nullable [TOTAL_2D] Persistent woody fraction [0..1]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti < HALO || ti >= HALO + NX || tj < HALO || tj >= HALO + NY) return;
    int col_2d = tj * NX_STRIDE + ti;

    constexpr int NLAY = NZ - 1;
    float dz[NLAY], dz_mid[NLAY - 1], rho_lay[NLAY], km_int[NLAY], kh_int[NLAY], z_int_agl[NLAY];
    float z_sfc = z3d_w[col_2d];

    for (int k = 0; k < NLAY; ++k) {
        int idx_w = k * TOTAL_2D + col_2d;
        int idx_wp1 = (k + 1) * TOTAL_2D + col_2d;
        dz[k] = fmaxf(z3d_w[idx_wp1] - z3d_w[idx_w], 5.0f);
        z_int_agl[k] = fmaxf(z3d_w[idx_wp1] - z_sfc, 5.0f);
        float pk = fmaxf(p_base[idx_w] + p_atm[idx_w], 500.0f);
        float thk = fmaxf(th_atm[idx_w], 150.0f);
        float tk = thk * powf(pk / P_REF, KAPPA);
        float qk = fmaxf(qv_atm[idx_w], 0.0f);
        rho_lay[k] = fmaxf(pk / (RD * tk * (1.0f + 0.608f * qk)), 1.0e-3f);
        km_int[k] = fmaxf(ld_aux(km, idx_wp1), KM_FREE);
        kh_int[k] = fmaxf(ld_aux(kh, idx_wp1), KH_FREE);
    }

    for (int k = 0; k < NLAY - 1; ++k) {
        dz_mid[k] = 0.5f * (dz[k] + dz[k + 1]);
    }

    // Surface thermodynamics & Holtslag-Boville counter-gradient parameters
    int idx_0 = col_2d;
    float p0 = p_base[idx_0] + p_atm[idx_0];
    float th0 = th_atm[idx_0];
    float t0 = th0 * powf(p0 / P_REF, KAPPA);
    float q0 = fmaxf(qv_atm[idx_0], 0.0f);
    float rho0 = p0 / (RD * t0 * (1.0f + 0.608f * q0));
    float inv_rho = 1.0f / rho0;
    float pi_inv = powf(P_REF / p0, KAPPA);

    float fw_pbl = (f_woody_in != nullptr) ? fminf(fmaxf(f_woody_in[col_2d], 0.0f), 1.0f) : 0.0f;
    float h_crit_pbl = 0.05f * (1.0f + 1.5f * fw_pbl);
    float f_snow = (snow_h_in != nullptr)
                 ? fminf(fmaxf(tanhf(fmaxf(snow_h_in[col_2d], 0.0f) / h_crit_pbl), 0.0f), 1.0f - 0.25f * fw_pbl)
                 : 0.0f;
    float l_eff = (1.0f - f_snow) * LV + f_snow * LS;

    float hfx_kin = (hfx[col_2d] * inv_rho / CP) * pi_inv;
    float qfx_kin = (qfx[col_2d] * inv_rho) / l_eff;

    float pblh = (pblh_in != nullptr) ? pblh_in[col_2d] : 0.0f;
    float ust  = (ustar_in != nullptr) ? fmaxf(ustar_in[col_2d], 0.01f) : 0.10f;
    float thv0 = th0 * (1.0f + 0.608f * q0);
    float b_surf = (GRAV / fmaxf(thv0, 180.0f)) * (hfx_kin + 0.608f * th0 * qfx_kin);

    float gamma_th = 0.0f;
    float gamma_q  = 0.0f;
    if (b_surf > 0.0f && pblh > 100.0f) {
        float w_star = cbrtf(b_surf * pblh);
        float w_s = cbrtf(ust * ust * ust + 0.6f * w_star * w_star * w_star);
        float inv_ws_h = 1.0f / fmaxf(w_s * pblh, 1.0f);
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        float dx_h_cg = CZNM_DX_M / fmaxf(pblh, 100.0f);
        float dx_h_cg3 = dx_h_cg * dx_h_cg * dx_h_cg;
        float f_nl_cg = dx_h_cg3 / (1.0f + dx_h_cg3);
#else
        float f_nl_cg = 1.0f;
#endif
        gamma_th = f_nl_cg * fminf(fmaxf(6.5f * hfx_kin * inv_ws_h, 0.0f), 3.0e-3f);
        gamma_q  = f_nl_cg * fminf(fmaxf(2.0f * qfx_kin * inv_ws_h, 0.0f), 2.0e-6f);
    }

    // -------------------------------------------------------------------------
    // Compressible Mass-Conserving 1D Tridiagonal Solver with Optional Non-Local Counter-Gradient
    // -------------------------------------------------------------------------
    auto solve_diffusion = [&](float* field, const float* k_diff, float sfc_flux_scaled, float sfc_drag_rate, float gamma_cg) {
        float a[NLAY], b[NLAY], c[NLAY], d[NLAY];

        // Telescoping counter-gradient upward flux at interface k (top of layer k):
        // F_cg[k] = rho_{k+1/2} * K_{k+1/2} * gamma * (1 - z/h)  for z < h, 0 at surface & top
        auto cg_flux_int = [&](int k_int) -> float {
            if (gamma_cg <= 0.0f || k_int < 0 || k_int >= NLAY - 1) return 0.0f;
            float z_i = z_int_agl[k_int];
            if (z_i >= pblh) return 0.0f;
            float rho_i = 0.5f * (rho_lay[k_int] + rho_lay[k_int + 1]);
            float taper = 1.0f - (z_i / pblh);
            return rho_i * k_diff[k_int] * gamma_cg * taper;
        };

        float rho_int0 = 0.5f * (rho_lay[0] + rho_lay[1]);
        float diff_01 = (rho_int0 * k_diff[0] * dt) / (rho_lay[0] * dz[0] * dz_mid[0]);
        float cg_0 = cg_flux_int(0);

        a[0] = 0.0f;
        b[0] = 1.0f + diff_01 + (sfc_drag_rate * dt / dz[0]);
        c[0] = -diff_01;
        d[0] = field[col_2d] + (sfc_flux_scaled * dt / dz[0]) - (cg_0 * dt / (rho_lay[0] * dz[0]));

        float cg_prev = cg_0;
        for (int k = 1; k < NLAY - 1; ++k) {
            float rho_dn = 0.5f * (rho_lay[k - 1] + rho_lay[k]);
            float rho_up = 0.5f * (rho_lay[k] + rho_lay[k + 1]);
            float inv_rho_dz = dt / (rho_lay[k] * dz[k]);
            float diff_km1 = (rho_dn * k_diff[k - 1]) * inv_rho_dz / dz_mid[k - 1];
            float diff_kp1 = (rho_up * k_diff[k])     * inv_rho_dz / dz_mid[k];
            float cg_up = cg_flux_int(k);

            a[k] = -diff_km1;
            b[k] = 1.0f + diff_km1 + diff_kp1;
            c[k] = -diff_kp1;
            d[k] = field[k * TOTAL_2D + col_2d] - (cg_up - cg_prev) * inv_rho_dz;
            cg_prev = cg_up;
        }

        float rho_top_int = 0.5f * (rho_lay[NLAY - 2] + rho_lay[NLAY - 1]);
        float diff_top = (rho_top_int * k_diff[NLAY - 2] * dt) / (rho_lay[NLAY - 1] * dz[NLAY - 1] * dz_mid[NLAY - 2]);

        a[NLAY - 1] = -diff_top;
        b[NLAY - 1] = 1.0f + diff_top;
        c[NLAY - 1] = 0.0f;
        d[NLAY - 1] = field[(NLAY - 1) * TOTAL_2D + col_2d] + cg_prev * (dt / (rho_lay[NLAY - 1] * dz[NLAY - 1]));

        float c_p[NLAY], d_p[NLAY];
        c_p[0] = c[0] / b[0];
        d_p[0] = d[0] / b[0];
        for (int k = 1; k < NLAY; ++k) {
            float denom = b[k] - a[k] * c_p[k - 1];
            c_p[k] = (k < NLAY - 1) ? (c[k] / denom) : 0.0f;
            d_p[k] = (d[k] - a[k] * d_p[k - 1]) / denom;
        }

        field[(NLAY - 1) * TOTAL_2D + col_2d] = d_p[NLAY - 1];
        for (int k = NLAY - 2; k >= 0; --k) {
            field[k * TOTAL_2D + col_2d] = d_p[k] - c_p[k] * field[(k + 1) * TOTAL_2D + col_2d];
        }
    };

    // Exact implicit surface drag coefficient Cd*|V| [m/s]
    float u0_sfc = u_atm[idx_0];
    float v0_sfc = v_atm[idx_0];
    float spd2_0 = u0_sfc * u0_sfc + v0_sfc * v0_sfc;
    float drag_rate = (spd2_0 > 1.0e-4f)
        ? fminf(fmaxf(-(tau_x[col_2d] * u0_sfc + tau_y[col_2d] * v0_sfc) * inv_rho / spd2_0, 0.0f), 1.0f)
        : 0.0f;

    // 1. Vertical diffusion of U & V momentum (implicit surface drag) + W (zero-Dirichlet wall/top BCs)
    solve_diffusion(u_atm, km_int, 0.0f, drag_rate, 0.0f);
    solve_diffusion(v_atm, km_int, 0.0f, drag_rate, 0.0f);

    if (w_atm != nullptr) {
        // Phase 4B: Unconditionally stable conservative vertical diffusion d/dz(K_m dw/dz) on staggered w[0..NZ-1]
        float aw[NZ], bw[NZ], cw[NZ], dw[NZ];
        aw[0] = 0.0f; bw[0] = 1.0f; cw[0] = 0.0f; dw[0] = 0.0f;
        for (int k = 1; k < NZ - 1; ++k) {
            float rho_dn = rho_lay[k - 1];
            float rho_up = rho_lay[k];
            float rho_wk = 0.5f * (rho_dn + rho_up);
            float dz_wk  = 0.5f * (dz[k - 1] + dz[k]);
            float km_k   = fmaxf(ld_aux(km, k * TOTAL_2D + col_2d), KM_FREE);
            float km_dn  = 0.5f * (fmaxf(ld_aux(km, (k - 1) * TOTAL_2D + col_2d), KM_FREE) + km_k);
            float km_up  = 0.5f * (km_k + fmaxf(ld_aux(km, (k + 1) * TOTAL_2D + col_2d), KM_FREE));
            float diff_dn = (rho_dn * km_dn * dt) / (rho_wk * dz_wk * dz[k - 1]);
            float diff_up = (rho_up * km_up * dt) / (rho_wk * dz_wk * dz[k]);
            aw[k] = -diff_dn;
            bw[k] = 1.0f + diff_dn + diff_up;
            cw[k] = -diff_up;
            dw[k] = w_atm[k * TOTAL_2D + col_2d];
        }
        aw[NZ - 1] = 0.0f; bw[NZ - 1] = 1.0f; cw[NZ - 1] = 0.0f; dw[NZ - 1] = 0.0f;

        float cpw[NZ], dpw[NZ];
        cpw[0] = 0.0f; dpw[0] = 0.0f;
        for (int k = 1; k < NZ; ++k) {
            float denom = bw[k] - aw[k] * cpw[k - 1];
            cpw[k] = (k < NZ - 1) ? (cw[k] / denom) : 0.0f;
            dpw[k] = (dw[k] - aw[k] * dpw[k - 1]) / denom;
        }
        w_atm[(NZ - 1) * TOTAL_2D + col_2d] = 0.0f;
        for (int k = NZ - 2; k >= 1; --k) {
            w_atm[k * TOTAL_2D + col_2d] = dpw[k] - cpw[k] * w_atm[(k + 1) * TOTAL_2D + col_2d];
        }
        w_atm[col_2d] = 0.0f;
    }

    // 2. L13: Moist-conserving vertical diffusion of liquid-ice potential temperature (theta_l)
    //    and cloud condensates (qc, qi): diffusing theta_l = theta - (Lv/Cp/pi)*qc - (Ls/Cp/pi)*qi
    //    prevents double-cooling at cloud-top inversions while conserving total moist static energy.
    //    Uses exact surface sensible heat flux hfx_kin (exact energy closure with LSM SEB!).
    float pi_lay[NLAY];
    bool has_cloud_diff = (qc_atm != nullptr || qi_atm != nullptr);
    if (has_cloud_diff) {
        for (int k = 0; k < NLAY; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            float pk = fmaxf(p_base[idx] + p_atm[idx], 500.0f);
            float pik = powf(pk / P_REF, KAPPA);
            pi_lay[k] = pik;
            float qck = (qc_atm != nullptr) ? fmaxf(ld_hydro(qc_atm, idx), 0.0f) : 0.0f;
            float qik = (qi_atm != nullptr) ? fmaxf(ld_hydro(qi_atm, idx), 0.0f) : 0.0f;
            th_atm[idx] -= (LV / (CP * pik)) * qck + (LS / (CP * pik)) * qik;
        }
    }

    // Activate implicit bulk-aerodynamic surface sensible heat coupling using ch_in * |V| (L8):
    // H^{n+1} = H^n - rho*cp*Ch*|V|*pi*(th0^{n+1} - th0^n) -> eliminates 2*dt thermal oscillations!
    float ch_rate = 0.0f;
    if (ch_in != nullptr && cd_in != nullptr && ustar_in != nullptr) {
        float ch_v = fmaxf(ch_in[col_2d], 0.0f);
        float cd_v = fmaxf(cd_in[col_2d], 1.0e-5f);
        float wspd_s = ustar_in[col_2d] / sqrtf(cd_v);
        ch_rate = fminf(fmaxf(ch_v * wspd_s, 0.0f), 0.5f);
    }
    float th_l0_pre = th_atm[col_2d];
    solve_diffusion(th_atm, kh_int, hfx_kin + ch_rate * th_l0_pre, ch_rate, gamma_th);

    // 3. Vertical diffusion of Water Vapor (snow-aware LS/LV + non-local counter-gradient)
    solve_diffusion(qv_atm, kh_int, qfx_kin, 0.0f, gamma_q);

    // 4. Conservative vertical turbulent diffusion of cloud liquid/ice mass & number (qc, nc, qi, ni)
    //    Uses exact same kh_int as theta_l so MSE AND 2M effective radius r_e ~ (q/N)^(1/3) are conserved!
    if (qc_atm != nullptr) {
        solve_diffusion(qc_atm, kh_int, 0.0f, 0.0f, 0.0f);
    }
    if (nc_atm != nullptr) {
        solve_diffusion(nc_atm, kh_int, 0.0f, 0.0f, 0.0f);
    }
    if (qi_atm != nullptr) {
        solve_diffusion(qi_atm, kh_int, 0.0f, 0.0f, 0.0f);
    }
    if (ni_atm != nullptr) {
        solve_diffusion(ni_atm, kh_int, 0.0f, 0.0f, 0.0f);
    }

    // Positive-definite clamp on moisture & cloud water/number + recover theta from conserved theta_l
    for (int k = 0; k < NLAY; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        qv_atm[idx] = fmaxf(qv_atm[idx], 0.0f);
        float qck_new = 0.0f;
        float qik_new = 0.0f;
        if (qc_atm != nullptr) {
            qck_new = fmaxf(ld_hydro(qc_atm, idx), 0.0f);
            st_hydro(qc_atm, idx, qck_new);
        }
        if (nc_atm != nullptr) {
            st_hydro(nc_atm, idx, fmaxf(ld_hydro(nc_atm, idx), 0.0f));
        }
        if (qi_atm != nullptr) {
            qik_new = fmaxf(ld_hydro(qi_atm, idx), 0.0f);
            st_hydro(qi_atm, idx, qik_new);
        }
        if (ni_atm != nullptr) {
            st_hydro(ni_atm, idx, fmaxf(ld_hydro(ni_atm, idx), 0.0f));
        }
        if (has_cloud_diff) {
            float pik = pi_lay[k];
            th_atm[idx] += (LV / (CP * pik)) * qck_new + (LS / (CP * pik)) * qik_new;
        }
    }
}

} // extern "C"
