// src/phys/horiz_diffusion.cu - CZ-NM Regional: 2D Smagorinsky Horizontal Turbulent Diffusion
// Implements WRF diff_opt=2 / km_opt=4 style horizontal sub-grid mixing:
// 1. Computes resolved 2D horizontal wind deformation |D|
// 2. Evaluates WRF km_opt=4 2D Smagorinsky eddy viscosity K_mh = k_bg + (c_s * Delta)^2 * |D|
//    and scalar eddy diffusivity K_hh = K_mh / Pr_t, strictly CFL-limited for unconditional stability
// 3. Applies conservative flux-form 2D diffusion:
//    - Momentum (u, v, w) on model surfaces
//    - Potential temperature (theta) along constant-z surfaces (insulated rock-wall boundaries, zero slope cooling bias)
//    - Moisture, all 6 hydrometeor species (qc, qr, qi, qs, qg, qh), and TKE with non-negativity clipping

#include "common.cuh"

extern "C" {

constexpr float SMAG_CS       = 0.20f;   // 2D Smagorinsky constant
constexpr float SMAG_PRT      = 0.70f;   // Turbulent Prandtl number (Kh = Km / Pr_t)
constexpr float K_BG_MIN      = 15.0f;   // Mild background 2km horizontal filter [m^2/s]
constexpr float CFL_MAX_DIFF  = 0.16f;   // Max per-direction Fourier number dt*K*m^2/dx^2 (2D sum <= 0.32 < 0.5)

__device__ inline float eval_k_cfl_cap(float m, float dt, float dx, float dy) {
    return CFL_MAX_DIFF * ((dx * dy) / fmaxf(m * m, 0.25f)) / fmaxf(dt, 0.1f);
}

__device__ inline float interp_theta_at_z_col(
    const float* __restrict__ theta,
    const float* __restrict__ z3d_w,
    int ti,
    int tj,
    float z_target,
    bool* valid_out
) {
    int col_2d = tj * NX_STRIDE + ti;
    float z_bot = z3d_w[col_2d];
    if (z_target < z_bot - 1.0f) {
        *valid_out = false;
        return 0.0f;
    }
    *valid_out = true;

    if (z_target <= z_bot) {
        return theta[col_2d];
    }
    int idx_top = (NZ - 1) * TOTAL_2D + col_2d;
    if (z_target >= z3d_w[idx_top]) {
        return theta[idx_top];
    }

    int lo = 0;
    int hi = NZ - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (z3d_w[mid * TOTAL_2D + col_2d] <= z_target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int idx_lo = lo * TOTAL_2D + col_2d;
    int idx_hi = hi * TOTAL_2D + col_2d;
    float zlo = z3d_w[idx_lo];
    float zhi = z3d_w[idx_hi];
    float dz = fmaxf(zhi - zlo, 1.0e-3f);
    float w = fminf(fmaxf((z_target - zlo) / dz, 0.0f), 1.0f);
    return (1.0f - w) * theta[idx_lo] + w * theta[idx_hi];
}

// Exact Durran & Klemp (1982) moist Brunt-Vaisala frequency N_m^2 inside clouds,
// falling back to virtual/dry N^2 in clear air (matches pbl_tke.cu).
__device__ __forceinline__ float hd_calc_n2(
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
    float qc_mid = 0.5f * (qc_u + qc_d);

    if (qc_mid <= 1.0e-5f || p_up <= 0.0f || p_dn <= 0.0f) {
        float thv_up = th_up * (1.0f + 0.608f * qv_u);
        float thv_dn = th_dn * (1.0f + 0.608f * qv_d);
        return (GRAV / fmaxf(thv_dn, 150.0f)) * (thv_up - thv_dn) * inv_dz;
    }

    float T_u = fmaxf(th_up * powf(p_up / P_REF, KAPPA), 160.0f);
    float T_d = fmaxf(th_dn * powf(p_dn / P_REF, KAPPA), 160.0f);
    float T_m = 0.5f * (T_u + T_d);
    float p_m = 0.5f * (p_up + p_dn);
    float Tc  = fminf(fmaxf(T_m - 273.15f, -80.0f), 50.0f);
    float es  = fminf(611.2f * expf((17.67f * Tc) / (Tc + 243.5f)), 0.5f * p_m);
    float qs  = (0.622f * es) / fmaxf(p_m - 0.378f * es, 100.0f);

    float lv_qs_rdt = (LV * qs) / (RD * T_m);
    float gamma_m = (GRAV / CP) * (1.0f + lv_qs_rdt) / (1.0f + (0.622f * LV * LV * qs) / (CP * RD * T_m * T_m));
    float dT_dz = (T_u - T_d) * inv_dz;
    float qt_u = qv_u + qc_u;
    float qt_d = qv_d + qc_d;
    float qt_m = 0.5f * (qt_u + qt_d);
    float dqt_dz = (qt_u - qt_d) * inv_dz;
    return (GRAV / T_m) * (dT_dz + gamma_m) * (1.0f + lv_qs_rdt) - (GRAV / (1.0f + qt_m)) * dqt_dz;
}

__device__ __forceinline__ bool find_z_bracket_exact(
    const float* __restrict__ z3d_w, int ti, int tj, int k_hint, float z_target,
    int* idx_lo_out, int* idx_hi_out, float* w_out
);
__device__ __forceinline__ float sample_bracket(
    const float* __restrict__ f, int idx_lo, int idx_hi, float w
);

// Zangl (2002) slope & vertical-curvature attenuation for constant-z scalar diffusion:
// Eliminates spurious valley cold-pool erosion over steep terrain where linear vertical interpolation
// across strong vertical curvature (inversion lids) produces large artificial horizontal flux errors.
__device__ __forceinline__ float zangl_curv_atten(
    float z_nb_same_k, float z0, float dz_local,
    float w_interp, float curv_v, float f_diff_abs
) {
    float r_slope = fabsf(z_nb_same_k - z0) / fmaxf(dz_local, 5.0f);
    if (r_slope < 0.05f) return 1.0f;
    float f_geom = 1.0f / (1.0f + r_slope * r_slope);
    // Interpolation sag is proportional to 0.5 * w * (1 - w) * |d^2 f / dk^2|
    float err_est = 4.0f * w_interp * (1.0f - w_interp) * curv_v;
    float r_curv = err_est / fmaxf(f_diff_abs, 1.0e-5f);
    float f_curv = 1.0f / (1.0f + r_curv * r_curv);
    return f_geom * f_curv;
}

__global__ void kernel_smagorinsky_2d_eddy_coeff(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,           // nullable [TOTAL_3D] for 3D LES strain
    const float* __restrict__ theta,
    const float* __restrict__ qv,          // nullable [TOTAL_3D] for moist/virtual N_m^2
    const hydro_t* __restrict__ qc,        // nullable [TOTAL_3D] for moist N_m^2
    const float* __restrict__ p_base,      // nullable [TOTAL_3D] for moist N_m^2
    const float* __restrict__ p_prime,     // nullable [TOTAL_3D] for moist N_m^2
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    const float* __restrict__ bdy_weights, // [NY, NX] or nullptr
    int has_bdy,
    aux_t* __restrict__ kmh_out,
    float dt,
    float dx,
    float dy,
    float cs_smag,
    float k_bg
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    // Clamped 1-cell safe neighborhood for halo cells too
    int i_m = max(ti - 1, 0);
    int i_p = min(ti + 1, NX_STRIDE - 1);
    int j_m = max(tj - 1, 0);
    int j_p = min(tj + 1, NY_STRIDE - 1);

    float m = msft[col_2d];
    float d_span_x = (i_p - i_m) * dx;
    float d_span_y = (j_p - j_m) * dy;
    float inv_dx_s = (d_span_x > 0.0f) ? (m / d_span_x) : 0.0f;
    float inv_dy_s = (d_span_y > 0.0f) ? (m / d_span_y) : 0.0f;

    float delta_eff = sqrtf((dx * dy) / fmaxf(m * m, 0.25f));
    float l_smag2 = (cs_smag * delta_eff) * (cs_smag * delta_eff);
    float k_cfl_cap = eval_k_cfl_cap(m, dt, dx, dy);

    float bdy_taper = 1.0f;
    if (has_bdy != 0 && bdy_weights != nullptr) {
        if (i >= 0 && i < NX && j >= 0 && j < NY) {
            bdy_taper = fmaxf(1.0f - bdy_weights[j * NX + i], 0.0f);
        } else {
            bdy_taper = 0.0f;
        }
    }

    int col_im = tj * NX_STRIDE + i_m;
    int col_ip = tj * NX_STRIDE + i_p;
    int col_jm = j_m * NX_STRIDE + ti;
    int col_jp = j_p * NX_STRIDE + ti;

    for (int k = 0; k < NZ; ++k) {
        int off = k * TOTAL_2D;
        int idx_c = off + col_2d;

        float du_dx = (u[off + col_ip] - u[off + col_im]) * inv_dx_s;
        float dv_dx = (v[off + col_ip] - v[off + col_im]) * inv_dx_s;
        float du_dy = (u[off + col_jp] - u[off + col_jm]) * inv_dy_s;
        float dv_dy = (v[off + col_jp] - v[off + col_jm]) * inv_dy_s;

        // Metric terrain-slope correction removes fake horizontal deformation from pure vertical wind shear
        int k_dn = max(k - 1, 0);
        int k_up = min(k + 1, NZ - 1);
        int idx_dn = k_dn * TOTAL_2D + col_2d;
        int idx_up = k_up * TOTAL_2D + col_2d;
        float dz_v = fmaxf(z3d_w[idx_up] - z3d_w[idx_dn], 5.0f);
        float inv_dz_v = 1.0f / dz_v;
        float du_dz = (u[idx_up] - u[idx_dn]) * inv_dz_v;
        float dv_dz = (v[idx_up] - v[idx_dn]) * inv_dz_v;
        float sx = (z3d_w[off + col_ip] - z3d_w[off + col_im]) * inv_dx_s;
        float sy = (z3d_w[off + col_jp] - z3d_w[off + col_jm]) * inv_dy_s;
        du_dx -= sx * du_dz;
        dv_dx -= sx * dv_dz;
        du_dy -= sy * du_dz;
        dv_dy -= sy * dv_dz;

#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        // Full 3D Smagorinsky strain-rate tensor |S_3D|^2 = 2 * S_ij * S_ij (Lilly 1962 / WRF km_opt=3)
        // Restores active subgrid turbulence in sheared & convective stratified LES flows!
        float dw_dz = 0.0f, dw_dx = 0.0f, dw_dy = 0.0f;
        if (w != nullptr) {
            dw_dz = (w[idx_up] - w[idx_dn]) * inv_dz_v;
            dw_dx = (w[off + col_ip] - w[off + col_im]) * inv_dx_s - sx * dw_dz;
            dw_dy = (w[off + col_jp] - w[off + col_jm]) * inv_dy_s - sy * dw_dz;
        }
        float s12_2 = du_dy + dv_dx;
        float s13_2 = du_dz + dw_dx;
        float s23_2 = dv_dz + dw_dy;
        float def2  = 2.0f * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz)
                    + s12_2 * s12_2 + s13_2 * s13_2 + s23_2 * s23_2;

        float qv_u = (qv != nullptr) ? qv[idx_up] : 0.0f;
        float qv_d = (qv != nullptr) ? qv[idx_dn] : 0.0f;
        float qc_u = (qc != nullptr) ? ld_hydro(qc, idx_up) : 0.0f;
        float qc_d = (qc != nullptr) ? ld_hydro(qc, idx_dn) : 0.0f;
        float p_u  = (p_base != nullptr && p_prime != nullptr) ? (p_base[idx_up] + p_prime[idx_up]) : 0.0f;
        float p_d  = (p_base != nullptr && p_prime != nullptr) ? (p_base[idx_dn] + p_prime[idx_dn]) : 0.0f;
        float n2   = hd_calc_n2(theta[idx_up], theta[idx_dn], qv_u, qv_d, qc_u, qc_d, p_u, p_d, inv_dz_v);
        if (n2 > 0.0f) {
            def2 = fmaxf(def2 - n2 / SMAG_PRT, 0.0f);
        }
        float dz_cell = (k < NZ - 1) ? fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx_c], 5.0f) : 0.5f * dz_v;
        float delta_3d = cbrtf((dx * dy * dz_cell) / fmaxf(m * m, 0.25f));
        float l_eff2 = (cs_smag * delta_3d) * (cs_smag * delta_3d);
        float kmh = (k_bg + l_eff2 * sqrtf(fmaxf(def2, 0.0f))) * bdy_taper;
#else
        float tension = du_dx - dv_dy;
        float shear   = dv_dx + du_dy;
        float def2    = tension * tension + shear * shear;
        float kmh = (k_bg + l_smag2 * sqrtf(fmaxf(def2, 0.0f))) * bdy_taper;
#endif
        kmh = fminf(fmaxf(kmh, 0.0f), k_cfl_cap);

        st_aux(kmh_out, idx_c, kmh);
    }
}

__global__ void kernel_horiz_diff_2d_scalar(
    const float* __restrict__ phi_in,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ msft,
    float* __restrict__ phi_out,
    float dt,
    float dx,
    float dy,
    int clip_nonneg,
    int is_scalar
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    // Preserve halos untouched (managed by Davies LBC sponge)
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            float val = phi_in[idx];
            phi_out[idx] = (clip_nonneg != 0) ? fmaxf(val, 0.0f) : val;
        }
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float cap_c = eval_k_cfl_cap(m, dt, dx, dy);
    float cap_e = eval_k_cfl_cap(msft[col_ip], dt, dx, dy);
    float cap_w = eval_k_cfl_cap(msft[col_im], dt, dx, dy);
    float cap_n = eval_k_cfl_cap(msft[col_jp], dt, dx, dy);
    float cap_s = eval_k_cfl_cap(msft[col_jm], dt, dx, dy);

    for (int k = 0; k < NZ; ++k) {
        int off = k * TOTAL_2D;
        int idx = off + col_2d;

        float km_c = ld_aux(kmh_coeff, idx);
        float km_e = ld_aux(kmh_coeff, off + col_ip);
        float km_w = ld_aux(kmh_coeff, off + col_im);
        float km_n = ld_aux(kmh_coeff, off + col_jp);
        float km_s = ld_aux(kmh_coeff, off + col_jm);

        float kc = (is_scalar != 0) ? fminf(km_c / SMAG_PRT, cap_c) : km_c;
        float kc_e = (is_scalar != 0) ? fminf(km_e / SMAG_PRT, cap_e) : km_e;
        float kc_w = (is_scalar != 0) ? fminf(km_w / SMAG_PRT, cap_w) : km_w;
        float kc_n = (is_scalar != 0) ? fminf(km_n / SMAG_PRT, cap_n) : km_n;
        float kc_s = (is_scalar != 0) ? fminf(km_s / SMAG_PRT, cap_s) : km_s;

        float pc  = phi_in[idx];
        float pe  = phi_in[off + col_ip];
        float pw  = phi_in[off + col_im];
        float pn  = phi_in[off + col_jp];
        float ps  = phi_in[off + col_jm];

        float ke = 0.5f * (kc + kc_e);
        float kw = 0.5f * (kc + kc_w);
        float kn = 0.5f * (kc + kc_n);
        float ks = 0.5f * (kc + kc_s);

        float div_x = (ke * (pe - pc) - kw * (pc - pw)) * inv_dx2;
        float div_y = (kn * (pn - pc) - ks * (pc - ps)) * inv_dy2;

        float pnew = pc + dt * (div_x + div_y);
        if (clip_nonneg != 0) {
            pnew = fmaxf(pnew, 0.0f);
        }
        phi_out[idx] = pnew;
    }
}

__global__ void kernel_horiz_diff_theta_z(
    const float* __restrict__ theta_in,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    float* __restrict__ theta_out,
    float dt,
    float dx,
    float dy,
    int clip_nonneg
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            float v_h = theta_in[idx];
            theta_out[idx] = (clip_nonneg != 0) ? fmaxf(v_h, 0.0f) : v_h;
        }
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float cap_c = eval_k_cfl_cap(m, dt, dx, dy);
    float cap_e = eval_k_cfl_cap(msft[col_ip], dt, dx, dy);
    float cap_w = eval_k_cfl_cap(msft[col_im], dt, dx, dy);
    float cap_n = eval_k_cfl_cap(msft[col_jp], dt, dx, dy);
    float cap_s = eval_k_cfl_cap(msft[col_jm], dt, dx, dy);

    for (int k = 0; k < NZ; ++k) {
        int off = k * TOTAL_2D;
        int idx = off + col_2d;

        float z0 = z3d_w[idx];
        float tc = theta_in[idx];
        float kc = fminf(ld_aux(kmh_coeff, idx) / SMAG_PRT, cap_c);

        int k_dn = max(k - 1, 0);
        int k_up = min(k + 1, NZ - 1);
        float dz_local = fmaxf(0.5f * (z3d_w[k_up * TOTAL_2D + col_2d] - z3d_w[k_dn * TOTAL_2D + col_2d]), 5.0f);
        float curv_c = (k > 0 && k < NZ - 1)
                     ? fabsf(theta_in[k_up * TOTAL_2D + col_2d] - 2.0f * tc + theta_in[k_dn * TOTAL_2D + col_2d])
                     : 0.0f;

        int e_lo = 0, e_hi = 0, w_lo = 0, w_hi = 0, n_lo = 0, n_hi = 0, s_lo = 0, s_hi = 0;
        float ew = 0.0f, ww = 0.0f, nw = 0.0f, sw = 0.0f;
        bool ve = find_z_bracket_exact(z3d_w, ti + 1, tj, k, z0, &e_lo, &e_hi, &ew);
        bool vw = find_z_bracket_exact(z3d_w, ti - 1, tj, k, z0, &w_lo, &w_hi, &ww);
        bool vn = find_z_bracket_exact(z3d_w, ti, tj + 1, k, z0, &n_lo, &n_hi, &nw);
        bool vs = find_z_bracket_exact(z3d_w, ti, tj - 1, k, z0, &s_lo, &s_hi, &sw);

        float te = ve ? sample_bracket(theta_in, e_lo, e_hi, ew) : tc;
        float tw = vw ? sample_bracket(theta_in, w_lo, w_hi, ww) : tc;
        float tn = vn ? sample_bracket(theta_in, n_lo, n_hi, nw) : tc;
        float ts = vs ? sample_bracket(theta_in, s_lo, s_hi, sw) : tc;

        float ae = ve ? zangl_curv_atten(z3d_w[off + col_ip], z0, dz_local, ew, curv_c, fabsf(te - tc)) : 0.0f;
        float aw = vw ? zangl_curv_atten(z3d_w[off + col_im], z0, dz_local, ww, curv_c, fabsf(tc - tw)) : 0.0f;
        float an = vn ? zangl_curv_atten(z3d_w[off + col_jp], z0, dz_local, nw, curv_c, fabsf(tn - tc)) : 0.0f;
        float as = vs ? zangl_curv_atten(z3d_w[off + col_jm], z0, dz_local, sw, curv_c, fabsf(tc - ts)) : 0.0f;

        float ke = ae * 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_ip) / SMAG_PRT, cap_e));
        float kw = aw * 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_im) / SMAG_PRT, cap_w));
        float kn = an * 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jp) / SMAG_PRT, cap_n));
        float ks = as * 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jm) / SMAG_PRT, cap_s));

        float fx = (ke * (te - tc) - kw * (tc - tw)) * inv_dx2;
        float fy = (kn * (tn - tc) - ks * (tc - ts)) * inv_dy2;

        float tnew = tc + dt * (fx + fy);
        theta_out[idx] = (clip_nonneg != 0) ? fmaxf(tnew, 0.0f) : tnew;
    }
}

#if CZNM_BF16_LEVEL >= 1
__global__ void kernel_horiz_diff_2d_scalar_bf16(
    const __nv_bfloat16* __restrict__ phi_in,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ msft,
    __nv_bfloat16* __restrict__ phi_out,
    float dt,
    float dx,
    float dy,
    int clip_nonneg,
    int is_scalar
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            float val = __bfloat162float(phi_in[idx]);
            phi_out[idx] = __float2bfloat16((clip_nonneg != 0) ? fmaxf(val, 0.0f) : val);
        }
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float cap_c = eval_k_cfl_cap(m, dt, dx, dy);
    float cap_e = eval_k_cfl_cap(msft[col_ip], dt, dx, dy);
    float cap_w = eval_k_cfl_cap(msft[col_im], dt, dx, dy);
    float cap_n = eval_k_cfl_cap(msft[col_jp], dt, dx, dy);
    float cap_s = eval_k_cfl_cap(msft[col_jm], dt, dx, dy);

    for (int k = 0; k < NZ; ++k) {
        int off = k * TOTAL_2D;
        int idx = off + col_2d;

        float km_c = ld_aux(kmh_coeff, idx);
        float km_e = ld_aux(kmh_coeff, off + col_ip);
        float km_w = ld_aux(kmh_coeff, off + col_im);
        float km_n = ld_aux(kmh_coeff, off + col_jp);
        float km_s = ld_aux(kmh_coeff, off + col_jm);

        float kc = (is_scalar != 0) ? fminf(km_c / SMAG_PRT, cap_c) : km_c;
        float kc_e = (is_scalar != 0) ? fminf(km_e / SMAG_PRT, cap_e) : km_e;
        float kc_w = (is_scalar != 0) ? fminf(km_w / SMAG_PRT, cap_w) : km_w;
        float kc_n = (is_scalar != 0) ? fminf(km_n / SMAG_PRT, cap_n) : km_n;
        float kc_s = (is_scalar != 0) ? fminf(km_s / SMAG_PRT, cap_s) : km_s;

        float pc = __bfloat162float(phi_in[idx]);
        float pe = __bfloat162float(phi_in[off + col_ip]);
        float pw = __bfloat162float(phi_in[off + col_im]);
        float pn = __bfloat162float(phi_in[off + col_jp]);
        float ps = __bfloat162float(phi_in[off + col_jm]);

        float ke = 0.5f * (kc + kc_e);
        float kw = 0.5f * (kc + kc_w);
        float kn = 0.5f * (kc + kc_n);
        float ks = 0.5f * (kc + kc_s);

        float div_x = (ke * (pe - pc) - kw * (pc - pw)) * inv_dx2;
        float div_y = (kn * (pn - pc) - ks * (pc - ps)) * inv_dy2;

        float pnew = pc + dt * (div_x + div_y);
        if (clip_nonneg != 0) {
            pnew = fmaxf(pnew, 0.0f);
        }
        phi_out[idx] = __float2bfloat16(pnew);
    }
}
#endif

// ==============================================================================
// R2: 3D FULL-WARP COALESCED & BATCHED HORIZONTAL DIFFUSION KERNELS (BIT-EXACT)
// ==============================================================================

__device__ __forceinline__ bool find_z_bracket_exact(
    const float* __restrict__ z3d_w,
    int ti,
    int tj,
    int k_hint,
    float z_target,
    int* idx_lo_out,
    int* idx_hi_out,
    float* w_out
) {
    int col_2d = tj * NX_STRIDE + ti;

    // Fast path: check k_hint and k_hint-1 first (hits >90% of cells without reading z_bot/z_top or binary searching).
    // Strictly monotonic z3d_w guarantees unique lo such that z[lo] <= z_target < z[lo+1].
    int kh = (k_hint < NZ - 1) ? k_hint : (NZ - 2);
    int idx_kh  = kh * TOTAL_2D + col_2d;
    int idx_kh1 = (kh + 1) * TOTAL_2D + col_2d;
    float z_kh  = z3d_w[idx_kh];
    float z_kh1 = z3d_w[idx_kh1];
    if (z_kh <= z_target && z_target < z_kh1) {
        if (kh == 0 && z_target == z_kh) {
            *idx_lo_out = col_2d;
            *idx_hi_out = col_2d;
            *w_out = 0.0f;
            return true;
        }
        float dz = fmaxf(z_kh1 - z_kh, 1.0e-3f);
        *idx_lo_out = idx_kh;
        *idx_hi_out = idx_kh1;
        *w_out = fminf(fmaxf((z_target - z_kh) / dz, 0.0f), 1.0f);
        return true;
    }
    if (kh > 0 && z_target < z_kh) {
        int idx_km1 = (kh - 1) * TOTAL_2D + col_2d;
        float z_km1 = z3d_w[idx_km1];
        if (z_km1 <= z_target) {
            if (kh == 1 && z_target == z_km1) {
                *idx_lo_out = col_2d;
                *idx_hi_out = col_2d;
                *w_out = 0.0f;
                return true;
            }
            float dz = fmaxf(z_kh - z_km1, 1.0e-3f);
            *idx_lo_out = idx_km1;
            *idx_hi_out = idx_kh;
            *w_out = fminf(fmaxf((z_target - z_km1) / dz, 0.0f), 1.0f);
            return true;
        }
    }

    // Exact fallback matching interp_theta_at_z_col bit-for-bit on steep slopes / boundaries
    float z_bot = z3d_w[col_2d];
    if (z_target < z_bot - 1.0f) {
        return false;
    }
    if (z_target <= z_bot) {
        *idx_lo_out = col_2d;
        *idx_hi_out = col_2d;
        *w_out = 0.0f;
        return true;
    }
    int idx_top = (NZ - 1) * TOTAL_2D + col_2d;
    if (z_target >= z3d_w[idx_top]) {
        *idx_lo_out = idx_top;
        *idx_hi_out = idx_top;
        *w_out = 0.0f;
        return true;
    }

    int lo = 0;
    int hi = NZ - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (z3d_w[mid * TOTAL_2D + col_2d] <= z_target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int idx_lo = lo * TOTAL_2D + col_2d;
    int idx_hi = hi * TOTAL_2D + col_2d;
    float zlo = z3d_w[idx_lo];
    float zhi = z3d_w[idx_hi];
    float dz = fmaxf(zhi - zlo, 1.0e-3f);
    *idx_lo_out = idx_lo;
    *idx_hi_out = idx_hi;
    *w_out = fminf(fmaxf((z_target - zlo) / dz, 0.0f), 1.0f);
    return true;
}

__device__ __forceinline__ float sample_bracket(
    const float* __restrict__ f, int idx_lo, int idx_hi, float w
) {
    if (w == 0.0f || idx_lo == idx_hi) return f[idx_lo];
    return (1.0f - w) * f[idx_lo] + w * f[idx_hi];
}

__global__ void kernel_smagorinsky_3d_eddy_coeff(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const hydro_t* __restrict__ qc,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    const float* __restrict__ bdy_weights,
    int has_bdy,
    const aux_t* __restrict__ tke_in,      // nullable [TOTAL_3D]: Phase 4B unified 3D Deardorff TKE coupling!
    aux_t* __restrict__ kmh_out,
    float dt,
    float dx,
    float dy,
    float cs_smag,
    float k_bg
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;

    int i_m = max(ti - 1, 0);
    int i_p = min(ti + 1, NX_STRIDE - 1);
    int j_m = max(tj - 1, 0);
    int j_p = min(tj + 1, NY_STRIDE - 1);

    float m = msft[col_2d];
    float d_span_x = (i_p - i_m) * dx;
    float d_span_y = (j_p - j_m) * dy;
    float inv_dx_s = (d_span_x > 0.0f) ? (m / d_span_x) : 0.0f;
    float inv_dy_s = (d_span_y > 0.0f) ? (m / d_span_y) : 0.0f;

    float delta_eff = sqrtf((dx * dy) / fmaxf(m * m, 0.25f));
    float l_smag2 = (cs_smag * delta_eff) * (cs_smag * delta_eff);
    float k_cfl_cap = eval_k_cfl_cap(m, dt, dx, dy);

    float bdy_taper = 1.0f;
    if (has_bdy != 0 && bdy_weights != nullptr) {
        if (i >= 0 && i < NX && j >= 0 && j < NY) {
            bdy_taper = fmaxf(1.0f - bdy_weights[j * NX + i], 0.0f);
        } else {
            bdy_taper = 0.0f;
        }
    }

    int col_im = tj * NX_STRIDE + i_m;
    int col_ip = tj * NX_STRIDE + i_p;
    int col_jm = j_m * NX_STRIDE + ti;
    int col_jp = j_p * NX_STRIDE + ti;

    int off = k * TOTAL_2D;
    int idx_c = off + col_2d;

    float du_dx = (u[off + col_ip] - u[off + col_im]) * inv_dx_s;
    float dv_dx = (v[off + col_ip] - v[off + col_im]) * inv_dx_s;
    float du_dy = (u[off + col_jp] - u[off + col_jm]) * inv_dy_s;
    float dv_dy = (v[off + col_jp] - v[off + col_jm]) * inv_dy_s;

    int k_dn = max(k - 1, 0);
    int k_up = min(k + 1, NZ - 1);
    int idx_dn = k_dn * TOTAL_2D + col_2d;
    int idx_up = k_up * TOTAL_2D + col_2d;
    float dz_v = fmaxf(z3d_w[idx_up] - z3d_w[idx_dn], 5.0f);
    float inv_dz_v = 1.0f / dz_v;
    float du_dz = (u[idx_up] - u[idx_dn]) * inv_dz_v;
    float dv_dz = (v[idx_up] - v[idx_dn]) * inv_dz_v;
    float sx = (z3d_w[off + col_ip] - z3d_w[off + col_im]) * inv_dx_s;
    float sy = (z3d_w[off + col_jp] - z3d_w[off + col_jm]) * inv_dy_s;
    du_dx -= sx * du_dz;
    dv_dx -= sx * dv_dz;
    du_dy -= sy * du_dz;
    dv_dy -= sy * dv_dz;

#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
    // Full 3D strain-rate tensor |S_3D|^2 = 2 * S_ij * S_ij with Durran-Klemp moist N_m^2 stability damping!
    float dw_dz = 0.0f, dw_dx = 0.0f, dw_dy = 0.0f;
    if (w != nullptr) {
        dw_dz = (w[idx_up] - w[idx_dn]) * inv_dz_v;
        dw_dx = (w[off + col_ip] - w[off + col_im]) * inv_dx_s - sx * dw_dz;
        dw_dy = (w[off + col_jp] - w[off + col_jm]) * inv_dy_s - sy * dw_dz;
    }
    float s12_2 = du_dy + dv_dx;
    float s13_2 = du_dz + dw_dx;
    float s23_2 = dv_dz + dw_dy;
    float def2  = 2.0f * (du_dx * du_dx + dv_dy * dv_dy + dw_dz * dw_dz)
                + s12_2 * s12_2 + s13_2 * s13_2 + s23_2 * s23_2;

    float qv_u = (qv != nullptr) ? qv[idx_up] : 0.0f;
    float qv_d = (qv != nullptr) ? qv[idx_dn] : 0.0f;
    float qc_u = (qc != nullptr) ? ld_hydro(qc, idx_up) : 0.0f;
    float qc_d = (qc != nullptr) ? ld_hydro(qc, idx_dn) : 0.0f;
    float p_u  = (p_base != nullptr && p_prime != nullptr) ? (p_base[idx_up] + p_prime[idx_up]) : 0.0f;
    float p_d  = (p_base != nullptr && p_prime != nullptr) ? (p_base[idx_dn] + p_prime[idx_dn]) : 0.0f;
    float n2   = hd_calc_n2(theta[idx_up], theta[idx_dn], qv_u, qv_d, qc_u, qc_d, p_u, p_d, inv_dz_v);
    if (n2 > 0.0f) {
        def2 = fmaxf(def2 - n2 / SMAG_PRT, 0.0f);
    }
    float dz_cell = (k < NZ - 1) ? fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx_c], 5.0f) : 0.5f * dz_v;
    float delta_3d = cbrtf((dx * dy * dz_cell) / fmaxf(m * m, 0.25f));
    float kmh;
    if (tke_in != nullptr) {
        // Phase 4B Unified 3D Deardorff TKE Closure: couple horizontal K_mh directly to the SAME 3D TKE field!
        // Uses Deardorff buoyancy-limited length l_h = min(delta_3d, 0.76*sqrt(e/N_m^2)) & wall-consistent c_k.
        float e_val = fmaxf(ld_aux(tke_in, idx_c), 0.005f);
        float l_h = delta_3d;
        if (n2 > 1.0e-5f) {
            l_h = fminf(l_h, 0.76f * sqrtf(e_val / n2) + 1.0f);
        }
        float z_agl = fmaxf(z3d_w[idx_c] - z3d_w[col_2d], 0.0f);
        float z_w_norm = z_agl / fmaxf(0.60f * delta_3d, 20.0f);
        float f_wall = expf(-z_w_norm * z_w_norm);
        float c_k_h = 0.10f * powf(0.516398f / 0.10f, f_wall);
        kmh = (k_bg + c_k_h * l_h * sqrtf(e_val)) * bdy_taper;
    } else {
        // Fallback 3D-strain Smagorinsky when TKE is not provided
        float l_eff2 = (cs_smag * delta_3d) * (cs_smag * delta_3d);
        kmh = (k_bg + l_eff2 * sqrtf(fmaxf(def2, 0.0f))) * bdy_taper;
    }
#else
    float tension = du_dx - dv_dy;
    float shear   = dv_dx + du_dy;
    float def2    = tension * tension + shear * shear;
    float kmh = (k_bg + l_smag2 * sqrtf(fmaxf(def2, 0.0f))) * bdy_taper;
#endif
    kmh = fminf(fmaxf(kmh, 0.0f), k_cfl_cap);
    st_aux(kmh_out, idx_c, kmh);
}

__global__ void kernel_horiz_diff_2d_batch3(
    const float* __restrict__ f0_in, float* __restrict__ f0_out,
    const float* __restrict__ f1_in, float* __restrict__ f1_out,
    const float* __restrict__ f2_in, float* __restrict__ f2_out,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ msft,
    float dt,
    float dx,
    float dy,
    int clip_nonneg,
    int is_scalar
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int off = k * TOTAL_2D;
    int idx = off + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        float v0 = f0_in[idx], v1 = f1_in[idx], v2 = f2_in[idx];
        f0_out[idx] = (clip_nonneg != 0) ? fmaxf(v0, 0.0f) : v0;
        f1_out[idx] = (clip_nonneg != 0) ? fmaxf(v1, 0.0f) : v1;
        f2_out[idx] = (clip_nonneg != 0) ? fmaxf(v2, 0.0f) : v2;
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float km_c = ld_aux(kmh_coeff, idx);
    float km_e = ld_aux(kmh_coeff, off + col_ip);
    float km_w = ld_aux(kmh_coeff, off + col_im);
    float km_n = ld_aux(kmh_coeff, off + col_jp);
    float km_s = ld_aux(kmh_coeff, off + col_jm);

    float kc, kc_e, kc_w, kc_n, kc_s;
    if (is_scalar != 0) {
        kc   = fminf(km_c / SMAG_PRT, eval_k_cfl_cap(m, dt, dx, dy));
        kc_e = fminf(km_e / SMAG_PRT, eval_k_cfl_cap(msft[col_ip], dt, dx, dy));
        kc_w = fminf(km_w / SMAG_PRT, eval_k_cfl_cap(msft[col_im], dt, dx, dy));
        kc_n = fminf(km_n / SMAG_PRT, eval_k_cfl_cap(msft[col_jp], dt, dx, dy));
        kc_s = fminf(km_s / SMAG_PRT, eval_k_cfl_cap(msft[col_jm], dt, dx, dy));
    } else {
        kc = km_c; kc_e = km_e; kc_w = km_w; kc_n = km_n; kc_s = km_s;
    }

    float ke = 0.5f * (kc + kc_e);
    float kw = 0.5f * (kc + kc_w);
    float kn = 0.5f * (kc + kc_n);
    float ks = 0.5f * (kc + kc_s);

    auto apply_one = [&](const float* __restrict__ fin, float* __restrict__ fout) {
        float pc = fin[idx];
        float pe = fin[off + col_ip], pw = fin[off + col_im];
        float pn = fin[off + col_jp], ps = fin[off + col_jm];
        float div_x = (ke * (pe - pc) - kw * (pc - pw)) * inv_dx2;
        float div_y = (kn * (pn - pc) - ks * (pc - ps)) * inv_dy2;
        float pnew = pc + dt * (div_x + div_y);
        fout[idx] = (clip_nonneg != 0) ? fmaxf(pnew, 0.0f) : pnew;
    };
    apply_one(f0_in, f0_out);
    apply_one(f1_in, f1_out);
    apply_one(f2_in, f2_out);
}

__global__ void kernel_horiz_diff_2d_batch2(
    const float* __restrict__ f0_in, float* __restrict__ f0_out,
    const float* __restrict__ f1_in, float* __restrict__ f1_out,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ msft,
    float dt,
    float dx,
    float dy,
    int clip_nonneg,
    int is_scalar
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int off = k * TOTAL_2D;
    int idx = off + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        float v0 = f0_in[idx], v1 = f1_in[idx];
        f0_out[idx] = (clip_nonneg != 0) ? fmaxf(v0, 0.0f) : v0;
        f1_out[idx] = (clip_nonneg != 0) ? fmaxf(v1, 0.0f) : v1;
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float km_c = ld_aux(kmh_coeff, idx);
    float km_e = ld_aux(kmh_coeff, off + col_ip);
    float km_w = ld_aux(kmh_coeff, off + col_im);
    float km_n = ld_aux(kmh_coeff, off + col_jp);
    float km_s = ld_aux(kmh_coeff, off + col_jm);

    float kc, kc_e, kc_w, kc_n, kc_s;
    if (is_scalar != 0) {
        kc   = fminf(km_c / SMAG_PRT, eval_k_cfl_cap(m, dt, dx, dy));
        kc_e = fminf(km_e / SMAG_PRT, eval_k_cfl_cap(msft[col_ip], dt, dx, dy));
        kc_w = fminf(km_w / SMAG_PRT, eval_k_cfl_cap(msft[col_im], dt, dx, dy));
        kc_n = fminf(km_n / SMAG_PRT, eval_k_cfl_cap(msft[col_jp], dt, dx, dy));
        kc_s = fminf(km_s / SMAG_PRT, eval_k_cfl_cap(msft[col_jm], dt, dx, dy));
    } else {
        kc = km_c; kc_e = km_e; kc_w = km_w; kc_n = km_n; kc_s = km_s;
    }

    float ke = 0.5f * (kc + kc_e);
    float kw = 0.5f * (kc + kc_w);
    float kn = 0.5f * (kc + kc_n);
    float ks = 0.5f * (kc + kc_s);

    auto apply_one = [&](const float* __restrict__ fin, float* __restrict__ fout) {
        float pc = fin[idx];
        float pe = fin[off + col_ip], pw = fin[off + col_im];
        float pn = fin[off + col_jp], ps = fin[off + col_jm];
        float div_x = (ke * (pe - pc) - kw * (pc - pw)) * inv_dx2;
        float div_y = (kn * (pn - pc) - ks * (pc - ps)) * inv_dy2;
        float pnew = pc + dt * (div_x + div_y);
        fout[idx] = (clip_nonneg != 0) ? fmaxf(pnew, 0.0f) : pnew;
    };
    apply_one(f0_in, f0_out);
    apply_one(f1_in, f1_out);
}

__global__ void kernel_horiz_diff_2d_scalar_3d(
    const float* __restrict__ phi_in,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ msft,
    float* __restrict__ phi_out,
    float dt,
    float dx,
    float dy,
    int clip_nonneg,
    int is_scalar
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int off = k * TOTAL_2D;
    int idx = off + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        float val = phi_in[idx];
        phi_out[idx] = (clip_nonneg != 0) ? fmaxf(val, 0.0f) : val;
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float km_c = ld_aux(kmh_coeff, idx);
    float km_e = ld_aux(kmh_coeff, off + col_ip);
    float km_w = ld_aux(kmh_coeff, off + col_im);
    float km_n = ld_aux(kmh_coeff, off + col_jp);
    float km_s = ld_aux(kmh_coeff, off + col_jm);

    float kc   = (is_scalar != 0) ? fminf(km_c / SMAG_PRT, eval_k_cfl_cap(m, dt, dx, dy)) : km_c;
    float kc_e = (is_scalar != 0) ? fminf(km_e / SMAG_PRT, eval_k_cfl_cap(msft[col_ip], dt, dx, dy)) : km_e;
    float kc_w = (is_scalar != 0) ? fminf(km_w / SMAG_PRT, eval_k_cfl_cap(msft[col_im], dt, dx, dy)) : km_w;
    float kc_n = (is_scalar != 0) ? fminf(km_n / SMAG_PRT, eval_k_cfl_cap(msft[col_jp], dt, dx, dy)) : km_n;
    float kc_s = (is_scalar != 0) ? fminf(km_s / SMAG_PRT, eval_k_cfl_cap(msft[col_jm], dt, dx, dy)) : km_s;

    float pc = phi_in[idx];
    float pe = phi_in[off + col_ip], pw = phi_in[off + col_im];
    float pn = phi_in[off + col_jp], ps = phi_in[off + col_jm];

    float ke = 0.5f * (kc + kc_e), kw = 0.5f * (kc + kc_w);
    float kn = 0.5f * (kc + kc_n), ks = 0.5f * (kc + kc_s);

    float div_x = (ke * (pe - pc) - kw * (pc - pw)) * inv_dx2;
    float div_y = (kn * (pn - pc) - ks * (pc - ps)) * inv_dy2;
    float pnew = pc + dt * (div_x + div_y);
    phi_out[idx] = (clip_nonneg != 0) ? fmaxf(pnew, 0.0f) : pnew;
}

__global__ void kernel_horiz_diff_theta_z_batch4(
    const float* __restrict__ f0_in, float* __restrict__ f0_out, int clip0,
    const float* __restrict__ f1_in, float* __restrict__ f1_out, int clip1,
    const float* __restrict__ f2_in, float* __restrict__ f2_out, int clip2,
    const float* __restrict__ f3_in, float* __restrict__ f3_out, int clip3,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    float dt,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int off = k * TOTAL_2D;
    int idx = off + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        float v0 = f0_in[idx], v1 = f1_in[idx], v2 = f2_in[idx], v3 = f3_in[idx];
        f0_out[idx] = (clip0 != 0) ? fmaxf(v0, 0.0f) : v0;
        f1_out[idx] = (clip1 != 0) ? fmaxf(v1, 0.0f) : v1;
        f2_out[idx] = (clip2 != 0) ? fmaxf(v2, 0.0f) : v2;
        f3_out[idx] = (clip3 != 0) ? fmaxf(v3, 0.0f) : v3;
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float cap_c = eval_k_cfl_cap(m, dt, dx, dy);
    float cap_e = eval_k_cfl_cap(msft[col_ip], dt, dx, dy);
    float cap_w = eval_k_cfl_cap(msft[col_im], dt, dx, dy);
    float cap_n = eval_k_cfl_cap(msft[col_jp], dt, dx, dy);
    float cap_s = eval_k_cfl_cap(msft[col_jm], dt, dx, dy);

    float z0 = z3d_w[idx];
    float kc = fminf(ld_aux(kmh_coeff, idx) / SMAG_PRT, cap_c);
    int k_dn = max(k - 1, 0);
    int k_up = min(k + 1, NZ - 1);
    float dz_local = fmaxf(0.5f * (z3d_w[k_up * TOTAL_2D + col_2d] - z3d_w[k_dn * TOTAL_2D + col_2d]), 5.0f);

    int e_lo = 0, e_hi = 0, w_lo = 0, w_hi = 0, n_lo = 0, n_hi = 0, s_lo = 0, s_hi = 0;
    float ew = 0.0f, ww = 0.0f, nw = 0.0f, sw = 0.0f;
    bool ve = find_z_bracket_exact(z3d_w, ti + 1, tj, k, z0, &e_lo, &e_hi, &ew);
    bool vw = find_z_bracket_exact(z3d_w, ti - 1, tj, k, z0, &w_lo, &w_hi, &ww);
    bool vn = find_z_bracket_exact(z3d_w, ti, tj + 1, k, z0, &n_lo, &n_hi, &nw);
    bool vs = find_z_bracket_exact(z3d_w, ti, tj - 1, k, z0, &s_lo, &s_hi, &sw);

    float ke_base = ve ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_ip) / SMAG_PRT, cap_e)) : 0.0f;
    float kw_base = vw ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_im) / SMAG_PRT, cap_w)) : 0.0f;
    float kn_base = vn ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jp) / SMAG_PRT, cap_n)) : 0.0f;
    float ks_base = vs ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jm) / SMAG_PRT, cap_s)) : 0.0f;
    float ze_nb = z3d_w[off + col_ip], zw_nb = z3d_w[off + col_im];
    float zn_nb = z3d_w[off + col_jp], zs_nb = z3d_w[off + col_jm];

    auto apply_one = [&](const float* __restrict__ fin, float* __restrict__ fout, int clip_nn) {
        float tc = fin[idx];
        float curv_c = (k > 0 && k < NZ - 1)
                     ? fabsf(fin[k_up * TOTAL_2D + col_2d] - 2.0f * tc + fin[k_dn * TOTAL_2D + col_2d])
                     : 0.0f;
        float te = ve ? sample_bracket(fin, e_lo, e_hi, ew) : tc;
        float tw = vw ? sample_bracket(fin, w_lo, w_hi, ww) : tc;
        float tn = vn ? sample_bracket(fin, n_lo, n_hi, nw) : tc;
        float ts = vs ? sample_bracket(fin, s_lo, s_hi, sw) : tc;
        float ke = ve ? (ke_base * zangl_curv_atten(ze_nb, z0, dz_local, ew, curv_c, fabsf(te - tc))) : 0.0f;
        float kw = vw ? (kw_base * zangl_curv_atten(zw_nb, z0, dz_local, ww, curv_c, fabsf(tc - tw))) : 0.0f;
        float kn = vn ? (kn_base * zangl_curv_atten(zn_nb, z0, dz_local, nw, curv_c, fabsf(tn - tc))) : 0.0f;
        float ks = vs ? (ks_base * zangl_curv_atten(zs_nb, z0, dz_local, sw, curv_c, fabsf(tc - ts))) : 0.0f;
        float fx = (ke * (te - tc) - kw * (tc - tw)) * inv_dx2;
        float fy = (kn * (tn - tc) - ks * (tc - ts)) * inv_dy2;
        float tnew = tc + dt * (fx + fy);
        fout[idx] = (clip_nn != 0) ? fmaxf(tnew, 0.0f) : tnew;
    };

    apply_one(f0_in, f0_out, clip0);
    apply_one(f1_in, f1_out, clip1);
    apply_one(f2_in, f2_out, clip2);
    apply_one(f3_in, f3_out, clip3);
}

__global__ void kernel_horiz_diff_theta_z_batch2(
    const float* __restrict__ f0_in, float* __restrict__ f0_out, int clip0,
    const float* __restrict__ f1_in, float* __restrict__ f1_out, int clip1,
    const aux_t* __restrict__ kmh_coeff,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    float dt,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int off = k * TOTAL_2D;
    int idx = off + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        float v0 = f0_in[idx], v1 = f1_in[idx];
        f0_out[idx] = (clip0 != 0) ? fmaxf(v0, 0.0f) : v0;
        f1_out[idx] = (clip1 != 0) ? fmaxf(v1, 0.0f) : v1;
        return;
    }

    float m = msft[col_2d];
    float inv_dx2 = (m * m) / (dx * dx);
    float inv_dy2 = (m * m) / (dy * dy);

    int col_im = tj * NX_STRIDE + (ti - 1);
    int col_ip = tj * NX_STRIDE + (ti + 1);
    int col_jm = (tj - 1) * NX_STRIDE + ti;
    int col_jp = (tj + 1) * NX_STRIDE + ti;

    float cap_c = eval_k_cfl_cap(m, dt, dx, dy);
    float cap_e = eval_k_cfl_cap(msft[col_ip], dt, dx, dy);
    float cap_w = eval_k_cfl_cap(msft[col_im], dt, dx, dy);
    float cap_n = eval_k_cfl_cap(msft[col_jp], dt, dx, dy);
    float cap_s = eval_k_cfl_cap(msft[col_jm], dt, dx, dy);

    float z0 = z3d_w[idx];
    float kc = fminf(ld_aux(kmh_coeff, idx) / SMAG_PRT, cap_c);
    int k_dn = max(k - 1, 0);
    int k_up = min(k + 1, NZ - 1);
    float dz_local = fmaxf(0.5f * (z3d_w[k_up * TOTAL_2D + col_2d] - z3d_w[k_dn * TOTAL_2D + col_2d]), 5.0f);

    int e_lo = 0, e_hi = 0, w_lo = 0, w_hi = 0, n_lo = 0, n_hi = 0, s_lo = 0, s_hi = 0;
    float ew = 0.0f, ww = 0.0f, nw = 0.0f, sw = 0.0f;
    bool ve = find_z_bracket_exact(z3d_w, ti + 1, tj, k, z0, &e_lo, &e_hi, &ew);
    bool vw = find_z_bracket_exact(z3d_w, ti - 1, tj, k, z0, &w_lo, &w_hi, &ww);
    bool vn = find_z_bracket_exact(z3d_w, ti, tj + 1, k, z0, &n_lo, &n_hi, &nw);
    bool vs = find_z_bracket_exact(z3d_w, ti, tj - 1, k, z0, &s_lo, &s_hi, &sw);

    float ke_base = ve ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_ip) / SMAG_PRT, cap_e)) : 0.0f;
    float kw_base = vw ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_im) / SMAG_PRT, cap_w)) : 0.0f;
    float kn_base = vn ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jp) / SMAG_PRT, cap_n)) : 0.0f;
    float ks_base = vs ? 0.5f * (kc + fminf(ld_aux(kmh_coeff, off + col_jm) / SMAG_PRT, cap_s)) : 0.0f;
    float ze_nb = z3d_w[off + col_ip], zw_nb = z3d_w[off + col_im];
    float zn_nb = z3d_w[off + col_jp], zs_nb = z3d_w[off + col_jm];

    auto apply_one = [&](const float* __restrict__ fin, float* __restrict__ fout, int clip_nn) {
        float tc = fin[idx];
        float curv_c = (k > 0 && k < NZ - 1)
                     ? fabsf(fin[k_up * TOTAL_2D + col_2d] - 2.0f * tc + fin[k_dn * TOTAL_2D + col_2d])
                     : 0.0f;
        float te = ve ? sample_bracket(fin, e_lo, e_hi, ew) : tc;
        float tw = vw ? sample_bracket(fin, w_lo, w_hi, ww) : tc;
        float tn = vn ? sample_bracket(fin, n_lo, n_hi, nw) : tc;
        float ts = vs ? sample_bracket(fin, s_lo, s_hi, sw) : tc;
        float ke = ve ? (ke_base * zangl_curv_atten(ze_nb, z0, dz_local, ew, curv_c, fabsf(te - tc))) : 0.0f;
        float kw = vw ? (kw_base * zangl_curv_atten(zw_nb, z0, dz_local, ww, curv_c, fabsf(tc - tw))) : 0.0f;
        float kn = vn ? (kn_base * zangl_curv_atten(zn_nb, z0, dz_local, nw, curv_c, fabsf(tn - tc))) : 0.0f;
        float ks = vs ? (ks_base * zangl_curv_atten(zs_nb, z0, dz_local, sw, curv_c, fabsf(tc - ts))) : 0.0f;
        float fx = (ke * (te - tc) - kw * (tc - tw)) * inv_dx2;
        float fy = (kn * (tn - tc) - ks * (tc - ts)) * inv_dy2;
        float tnew = tc + dt * (fx + fy);
        fout[idx] = (clip_nn != 0) ? fmaxf(tnew, 0.0f) : tnew;
    };

    apply_one(f0_in, f0_out, clip0);
    apply_one(f1_in, f1_out, clip1);
}

} // extern "C"
