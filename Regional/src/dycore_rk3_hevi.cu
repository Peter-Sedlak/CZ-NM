// src/dycore_rk3_hevi.cu - Non-Hydrostatic Dynamical Core (RK3 + HEVI Acoustic Split)
// Compliant with strict IEEE 754 precision (NO fast-math)
#include "common.cuh"

extern "C" {

/**
 * 5th-order Upwind Advection operator in x
 */
__device__ inline float advect5_x(const float* __restrict__ q, int k, int i, int j, float u_vel, float inv_60dx) {
    if (u_vel >= 0.0f) {
        float q_m3 = q[idx3D(k, i - 3, j)];
        float q_m2 = q[idx3D(k, i - 2, j)];
        float q_m1 = q[idx3D(k, i - 1, j)];
        float q_0  = q[idx3D(k, i,     j)];
        float q_p1 = q[idx3D(k, i + 1, j)];
        float q_p2 = q[idx3D(k, i + 2, j)];
        return (-2.0f * q_m3 + 15.0f * q_m2 - 60.0f * q_m1 + 20.0f * q_0 + 30.0f * q_p1 - 3.0f * q_p2) * inv_60dx;
    } else {
        float q_m2 = q[idx3D(k, i - 2, j)];
        float q_m1 = q[idx3D(k, i - 1, j)];
        float q_0  = q[idx3D(k, i,     j)];
        float q_p1 = q[idx3D(k, i + 1, j)];
        float q_p2 = q[idx3D(k, i + 2, j)];
        float q_p3 = q[idx3D(k, i + 3, j)];
        return (3.0f * q_m2 - 30.0f * q_m1 - 20.0f * q_0 + 60.0f * q_p1 - 15.0f * q_p2 + 2.0f * q_p3) * inv_60dx;
    }
}

/**
 * 5th-order Upwind Advection operator in y
 */
__device__ inline float advect5_y(const float* __restrict__ q, int k, int i, int j, float v_vel, float inv_60dy) {
    if (v_vel >= 0.0f) {
        float q_m3 = q[idx3D(k, i, j - 3)];
        float q_m2 = q[idx3D(k, i, j - 2)];
        float q_m1 = q[idx3D(k, i, j - 1)];
        float q_0  = q[idx3D(k, i, j    )];
        float q_p1 = q[idx3D(k, i, j + 1)];
        float q_p2 = q[idx3D(k, i, j + 2)];
        return (-2.0f * q_m3 + 15.0f * q_m2 - 60.0f * q_m1 + 20.0f * q_0 + 30.0f * q_p1 - 3.0f * q_p2) * inv_60dy;
    } else {
        float q_m2 = q[idx3D(k, i, j - 2)];
        float q_m1 = q[idx3D(k, i, j - 1)];
        float q_0  = q[idx3D(k, i, j    )];
        float q_p1 = q[idx3D(k, i, j + 1)];
        float q_p2 = q[idx3D(k, i, j + 2)];
        float q_p3 = q[idx3D(k, i, j + 3)];
        return (3.0f * q_m2 - 30.0f * q_m1 - 20.0f * q_0 + 60.0f * q_p1 - 15.0f * q_p2 + 2.0f * q_p3) * inv_60dy;
    }
}

/**
 * Positive-definite monotonicity-limited 5th-order Upwind Advection for scalars theta & qv (x & y).
 * Preserves full UP5 accuracy on smooth gradients while clamping extrema/dry-front edges to
 * TVD bounds [0, 2*g1] (preventing negative undershoots and steep-slope Alpine Gibbs dipoles).
 */
__device__ inline float advect5_posdef_x(const float* __restrict__ q, int k, int i, int j, float u_vel, float inv_60dx) {
    float g5 = advect5_x(q, k, i, j, u_vel, inv_60dx);
    float inv_dx = 60.0f * inv_60dx;
    float q_0  = q[idx3D(k, i,     j)];
    float q_m1 = q[idx3D(k, i - 1, j)];
    float q_p1 = q[idx3D(k, i + 1, j)];
    float g1   = (u_vel >= 0.0f) ? ((q_0 - q_m1) * inv_dx) : ((q_p1 - q_0) * inv_dx);
    float g_dn = (u_vel >= 0.0f) ? ((q_p1 - q_0) * inv_dx) : ((q_0 - q_m1) * inv_dx);
    if (g1 * g_dn <= 0.0f) {
        return g1;
    }
    if (g1 > 0.0f) {
        return fminf(fmaxf(g5, 0.0f), 2.0f * g1);
    }
    return fmaxf(fminf(g5, 0.0f), 2.0f * g1);
}

__device__ inline float advect5_posdef_y(const float* __restrict__ q, int k, int i, int j, float v_vel, float inv_60dy) {
    float g5 = advect5_y(q, k, i, j, v_vel, inv_60dy);
    float inv_dy = 60.0f * inv_60dy;
    float q_0  = q[idx3D(k, i, j    )];
    float q_m1 = q[idx3D(k, i, j - 1)];
    float q_p1 = q[idx3D(k, i, j + 1)];
    float g1   = (v_vel >= 0.0f) ? ((q_0 - q_m1) * inv_dy) : ((q_p1 - q_0) * inv_dy);
    float g_dn = (v_vel >= 0.0f) ? ((q_p1 - q_0) * inv_dy) : ((q_0 - q_m1) * inv_dy);
    if (g1 * g_dn <= 0.0f) {
        return g1;
    }
    if (g1 > 0.0f) {
        return fminf(fmaxf(g5, 0.0f), 2.0f * g1);
    }
    return fmaxf(fminf(g5, 0.0f), 2.0f * g1);
}

/**
 * Hint-guided piecewise-linear interpolation of field f at height z_target in column (ti_nb, tj_nb).
 * Returns false if z_target lies below neighbor ground z_bot (terrain blocking).
 */
__device__ inline bool sample_col_at_z(
    const float* __restrict__ f,
    const float* __restrict__ z_3d_w,
    int ti_nb, int tj_nb,
    int k_hint,
    float z_target,
    float* out_val
) {
    int col_nb = tj_nb * NX_STRIDE + ti_nb;
    // Fast path for flat terrain / upper-air levels where z(k_hint) == z_target
    int kh_clamped = (k_hint < 0) ? 0 : ((k_hint >= NZ) ? (NZ - 1) : k_hint);
    int idx_hint = kh_clamped * TOTAL_2D + col_nb;
    float z_hint = z_3d_w[idx_hint];
    if (fabsf(z_hint - z_target) < 1.0e-3f) {
        *out_val = f[idx_hint];
        return true;
    }

    float z_bot = (kh_clamped == 0) ? z_hint : z_3d_w[col_nb];
    if (z_target < z_bot - 1.0e-3f) {
        return false;
    }
    if (z_target <= z_bot) {
        *out_val = f[col_nb];
        return true;
    }
    float z_top = (kh_clamped == NZ - 1) ? z_hint : z_3d_w[(NZ - 1) * TOTAL_2D + col_nb];
    if (z_target >= z_top) {
        *out_val = f[(NZ - 1) * TOTAL_2D + col_nb];
        return true;
    }

    int kh = (k_hint < 0) ? 0 : ((k_hint >= NZ - 1) ? NZ - 2 : k_hint);
    int m = kh;
    float z_m = (kh == kh_clamped) ? z_hint : z_3d_w[kh * TOTAL_2D + col_nb];
    if (z_target >= z_m) {
        while (m < NZ - 2 && z_target > z_3d_w[(m + 1) * TOTAL_2D + col_nb]) {
            ++m;
        }
    } else {
        while (m > 0 && z_target < z_3d_w[m * TOTAL_2D + col_nb]) {
            --m;
        }
    }

    float z_lo = z_3d_w[m * TOTAL_2D + col_nb];
    float z_hi = z_3d_w[(m + 1) * TOTAL_2D + col_nb];
    float dz = fmaxf(z_hi - z_lo, 1.0e-3f);
    float frac = fminf(fmaxf((z_target - z_lo) / dz, 0.0f), 1.0f);
    float f_lo = f[m * TOTAL_2D + col_nb];
    float f_hi = f[(m + 1) * TOTAL_2D + col_nb];
    *out_val = f_lo + frac * (f_hi - f_lo);
    return true;
}

/**
 * Constant-z 4th-order monotonic biharmonic hyperviscosity (Zangl 2002 + Knievel/Xue 2007).
 * Evaluates stencil on geometric level z0 = z_3d_w(k, i, j) with:
 *   1. Flux-form monotonicity limiter (prevents creating new extrema/overshoots).
 *   2. Zangl vertical-curvature & terrain-offset attenuation (eliminates the +3..+50 K/h
 *      spurious vertical diffusion across sharp winter capping inversions over sloping terrain
 *      caused by piecewise-linear sample_col_at_z Jensen curvature error).
 *   3. Mild eta-level perturbation fallback where blocked by steep neighbor rock walls.
 */
__device__ inline float hypervis4_z_3d(
    const float* __restrict__ f,
    const float* __restrict__ f_ref,
    const float* __restrict__ z_3d_w,
    int k, int i, int j
) {
    int ti = i + HALO;
    int tj = j + HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int idx_c = k * TOTAL_2D + col_2d;
    float c = f[idx_c];
    float z0 = z_3d_w[idx_c];

    // Local vertical curvature |d2f/dz2 * dz^2| and layer thickness for Zangl inversion protection
    float dz_mid = 50.0f;
    float d2z_abs = 0.0f;
    if (k > 0 && k < NZ - 1) {
        int idx_dn = (k - 1) * TOTAL_2D + col_2d;
        int idx_up = (k + 1) * TOTAL_2D + col_2d;
        float dz_dn = fmaxf(z0 - z_3d_w[idx_dn], 5.0f);
        float dz_up = fmaxf(z_3d_w[idx_up] - z0, 5.0f);
        dz_mid = 0.5f * (dz_dn + dz_up);
        float s_dn = (c - f[idx_dn]) / dz_dn;
        float s_up = (f[idx_up] - c) / dz_up;
        d2z_abs = fabsf(s_up - s_dn) * dz_mid;
    }

    auto mono_d4 = [](float fm2, float fm1, float fc, float fp1, float fp2) -> float {
        float d2_m1 = fm2 - 2.0f * fm1 + fc;
        float d2_0  = fm1 - 2.0f * fc  + fp1;
        float d2_p1 = fc  - 2.0f * fp1 + fp2;
        float g_p   = -(d2_p1 - d2_0);
        float g_m   = -(d2_0  - d2_m1);
        if (g_p * (fp1 - fc) <= 0.0f) g_p = 0.0f;
        if (g_m * (fc - fm1) <= 0.0f) g_m = 0.0f;
        return -(g_p - g_m);
    };

    float fx_m2, fx_m1, fx_p1, fx_p2;
    float d4x = 0.0f;
    if (sample_col_at_z(f, z_3d_w, ti - 2, tj, k, z0, &fx_m2) &&
        sample_col_at_z(f, z_3d_w, ti - 1, tj, k, z0, &fx_m1) &&
        sample_col_at_z(f, z_3d_w, ti + 1, tj, k, z0, &fx_p1) &&
        sample_col_at_z(f, z_3d_w, ti + 2, tj, k, z0, &fx_p2)) {
        float d4x_z = mono_d4(fx_m2, fx_m1, c, fx_p1, fx_p2);
        if (f_ref != nullptr) {
            float dz_tx = fmaxf(fabsf(z_3d_w[k * TOTAL_2D + tj * NX_STRIDE + (ti - 1)] - z0),
                                fabsf(z_3d_w[k * TOTAL_2D + tj * NX_STRIDE + (ti + 1)] - z0));
            float sr = dz_tx / fmaxf(dz_mid, 10.0f);
            float w_zangl = 1.0f / (1.0f + (sr * sr) * (1.0f + 16.0f * d2z_abs * d2z_abs));
            // On steep slopes where w_zangl attenuates constant-z interpolation bias, preserve
            // 2*dx checkerboard damping via monotonic eta-surface perturbation filter (f - f_ref).
            int im2 = idx3D(k, i - 2, j);
            int im1 = idx3D(k, i - 1, j);
            int ip1 = idx3D(k, i + 1, j);
            int ip2 = idx3D(k, i + 2, j);
            float d4x_eta = mono_d4(f[im2] - f_ref[im2], f[im1] - f_ref[im1], c - f_ref[idx_c],
                                    f[ip1] - f_ref[ip1], f[ip2] - f_ref[ip2]);
            float w_cliff = fminf(fmaxf((sr - 0.5f) / 1.0f, 0.0f), 1.0f);
            float w_eta_2dx = fmaxf(0.25f * w_zangl * (1.0f - w_zangl) * w_cliff, 0.12f * (1.0f - w_zangl) * w_cliff);
            d4x = 0.30f * w_zangl * d4x_z + w_eta_2dx * d4x_eta;
        } else {
            d4x = 0.35f * d4x_z;
        }
    } else {
        // Blocked by steep neighbor cliff: safe monotonic perturbation 2dx damper (0.12 floor prevents
        // zero-damping Gibbs growth on steep terrain while mono_d4 preserves smooth valley inversions)
        int im2 = idx3D(k, i - 2, j);
        int im1 = idx3D(k, i - 1, j);
        int ip1 = idx3D(k, i + 1, j);
        int ip2 = idx3D(k, i + 2, j);
        float dz_tx = fmaxf(fabsf(z_3d_w[k * TOTAL_2D + tj * NX_STRIDE + (ti - 1)] - z0),
                            fabsf(z_3d_w[k * TOTAL_2D + tj * NX_STRIDE + (ti + 1)] - z0));
        float sr = dz_tx / fmaxf(dz_mid, 10.0f);
        float w_zangl_c = 1.0f / (1.0f + (sr * sr) * (1.0f + 16.0f * d2z_abs * d2z_abs));
        if (f_ref != nullptr) {
            d4x = fmaxf(0.25f * w_zangl_c, 0.12f) * mono_d4(f[im2] - f_ref[im2], f[im1] - f_ref[im1], c - f_ref[idx_c],
                                                            f[ip1] - f_ref[ip1], f[ip2] - f_ref[ip2]);
        } else {
            d4x = fmaxf(0.25f * w_zangl_c, 0.08f) * mono_d4(f[im2], f[im1], c, f[ip1], f[ip2]);
        }
    }

    float fy_m2, fy_m1, fy_p1, fy_p2;
    float d4y = 0.0f;
    if (sample_col_at_z(f, z_3d_w, ti, tj - 2, k, z0, &fy_m2) &&
        sample_col_at_z(f, z_3d_w, ti, tj - 1, k, z0, &fy_m1) &&
        sample_col_at_z(f, z_3d_w, ti, tj + 1, k, z0, &fy_p1) &&
        sample_col_at_z(f, z_3d_w, ti, tj + 2, k, z0, &fy_p2)) {
        float d4y_z = mono_d4(fy_m2, fy_m1, c, fy_p1, fy_p2);
        if (f_ref != nullptr) {
            float dz_ty = fmaxf(fabsf(z_3d_w[k * TOTAL_2D + (tj - 1) * NX_STRIDE + ti] - z0),
                                fabsf(z_3d_w[k * TOTAL_2D + (tj + 1) * NX_STRIDE + ti] - z0));
            float sr = dz_ty / fmaxf(dz_mid, 10.0f);
            float w_zangl = 1.0f / (1.0f + (sr * sr) * (1.0f + 16.0f * d2z_abs * d2z_abs));
            int jm2 = idx3D(k, i, j - 2);
            int jm1 = idx3D(k, i, j - 1);
            int jp1 = idx3D(k, i, j + 1);
            int jp2 = idx3D(k, i, j + 2);
            float d4y_eta = mono_d4(f[jm2] - f_ref[jm2], f[jm1] - f_ref[jm1], c - f_ref[idx_c],
                                    f[jp1] - f_ref[jp1], f[jp2] - f_ref[jp2]);
            float w_cliff = fminf(fmaxf((sr - 0.5f) / 1.0f, 0.0f), 1.0f);
            float w_eta_2dx = fmaxf(0.25f * w_zangl * (1.0f - w_zangl) * w_cliff, 0.12f * (1.0f - w_zangl) * w_cliff);
            d4y = 0.30f * w_zangl * d4y_z + w_eta_2dx * d4y_eta;
        } else {
            d4y = 0.35f * d4y_z;
        }
    } else {
        int jm2 = idx3D(k, i, j - 2);
        int jm1 = idx3D(k, i, j - 1);
        int jp1 = idx3D(k, i, j + 1);
        int jp2 = idx3D(k, i, j + 2);
        float dz_ty = fmaxf(fabsf(z_3d_w[k * TOTAL_2D + (tj - 1) * NX_STRIDE + ti] - z0),
                            fabsf(z_3d_w[k * TOTAL_2D + (tj + 1) * NX_STRIDE + ti] - z0));
        float sr = dz_ty / fmaxf(dz_mid, 10.0f);
        float w_zangl_c = 1.0f / (1.0f + (sr * sr) * (1.0f + 16.0f * d2z_abs * d2z_abs));
        if (f_ref != nullptr) {
            d4y = fmaxf(0.25f * w_zangl_c, 0.12f) * mono_d4(f[jm2] - f_ref[jm2], f[jm1] - f_ref[jm1], c - f_ref[idx_c],
                                                            f[jp1] - f_ref[jp1], f[jp2] - f_ref[jp2]);
        } else {
            d4y = fmaxf(0.25f * w_zangl_c, 0.08f) * mono_d4(f[jm2], f[jm1], c, f[jp1], f[jp2]);
        }
    }

    return d4x + d4y;
}

/**
 * Evaluates perturbation pressure p' at geometric height z_target in column (ti_nb, tj_nb),
 * using exact hypsometric total-pressure extrapolation below terrain minus analytic p_base(z)
 * to preserve resting horizontal balance on steep 400 m winter-inversion slopes (<0.1 Pa error).
 */
__device__ inline float eval_pprime_at_z(
    const float* __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    int ti_nb, int tj_nb,
    int k_hint,
    float z_target,
    float tv_local = 0.0f
) {
    float p_val;
    if (sample_col_at_z(p_prime, z_3d_w, ti_nb, tj_nb, k_hint, z_target, &p_val)) {
        return p_val;
    }
    int col_nb = tj_nb * NX_STRIDE + ti_nb;
    if (z_target >= z_3d_w[(NZ - 1) * TOTAL_2D + col_nb]) {
        return p_prime[(NZ - 1) * TOTAL_2D + col_nb];
    }
    float z_bot = z_3d_w[col_nb];
    float p0 = p_base[col_nb];
    if (p0 <= 0.0f) p0 = 100000.0f;
    float p_tot = fmaxf(p0 + p_prime[col_nb], 1000.0f);
    float th_act = fmaxf(theta[col_nb], 150.0f);
    float qv_act = (qv != nullptr) ? fmaxf(qv[col_nb], 0.0f) : 0.0f;
    float tv_bot = th_act * powf(p_tot / P_REF, KAPPA) * (1.0f + 0.608f * qv_act);
    float dz = z_target - z_bot; // negative underground
    // Zangl (2012) local lapse-aware underground extrapolation: uses 0.5*(tv_bot + tv_local)
    // instead of hardcoded +6.5 K/km -> eliminates ~7.5 m/s resting winter-inversion slope winds!
    float tv_mean = (tv_local > 150.0f)
        ? fmaxf(0.5f * (tv_bot + tv_local), 180.0f)
        : fmaxf(tv_bot - 0.5f * 0.0065f * dz, 190.0f);
    float p_tot_extrap = p_tot * expf(-GRAV * dz / (RD * tv_mean));

    // Exact analytic standard-atmosphere base pressure at z_target (matches dycore.py & lbc_bridge_les.py)
    constexpr float T0_STD = 288.15f;
    constexpr float GAMMA_STD = 0.0065f;
    constexpr float Z_TROP_STD = 11000.0f;
    constexpr float T_TROP_STD = 216.65f;
    constexpr float EXP_STD = GRAV / (RD * GAMMA_STD);
    float p_base_z;
    if (z_target <= Z_TROP_STD) {
        p_base_z = P_REF * powf(fmaxf(1.0f - GAMMA_STD * z_target / T0_STD, 0.1f), EXP_STD);
    } else {
        float p_trop = P_REF * powf(T_TROP_STD / T0_STD, EXP_STD);
        p_base_z = p_trop * expf(-GRAV * (z_target - Z_TROP_STD) / (RD * T_TROP_STD));
    }
    return p_tot_extrap - p_base_z;
}

__device__ inline float layer_dz_w(const float* __restrict__ z_3d_w, int k, int ti, int tj) {
    int col = tj * NX_STRIDE + ti;
    if (k < NZ - 1) {
        return fmaxf(z_3d_w[(k + 1) * TOTAL_2D + col] - z_3d_w[k * TOTAL_2D + col], 5.0f);
    }
    return fmaxf(z_3d_w[(NZ - 1) * TOTAL_2D + col] - z_3d_w[(NZ - 2) * TOTAL_2D + col], 5.0f);
}

/**
 * Monotonic TVD vertical gradient for stretched grids:
 *  - Identical to 0.62*g_upw + 0.38*g_dnw in smooth profiles (zero extra diffusion).
 *  - Smoothly caps downwind slope to 1.5*|g_upw| across sharp inversions (e.g. convective
 *    overshooting tops hitting the tropopause), and falls back to monotone 1st-order upwind
 *    at local extrema (g_upw*g_dnw <= 0) to eliminate 2*dz vertical Gibbs ringing.
 */
__device__ inline float tvd_vert_grad(float w_vel, float g_dn, float g_up) {
    float g_upw = (w_vel >= 0.0f) ? g_dn : g_up;
    float g_dnw = (w_vel >= 0.0f) ? g_up : g_dn;
    if (g_upw * g_dnw <= 0.0f) return g_upw;
    float g_dnw_lim = copysignf(fminf(fabsf(g_dnw), 1.5f * fabsf(g_upw)), g_upw);
    return 0.62f * g_upw + 0.38f * g_dnw_lim;
}

/**
 * Kernel: kernel_slow_tendencies
 * Computes 5th-order horizontal advection, 3rd-order upwind-biased vertical advection,
 * Coriolis acceleration, and 4th-order hyperviscosity.
 */
__global__ void kernel_slow_tendencies(
    const float* __restrict__ u,          // [NZ, TOTAL_2D]
    const float* __restrict__ v,          // [NZ, TOTAL_2D]
    const float* __restrict__ w,          // [NZ, TOTAL_2D]
    const float* __restrict__ theta,      // [NZ, TOTAL_2D]
    const float* __restrict__ qv,         // [NZ, TOTAL_2D]
    const float* __restrict__ p_prime,    // [NZ, TOTAL_2D]
    const float* __restrict__ p_base,     // [NZ, TOTAL_2D]
    const float* __restrict__ theta_base, // [NZ, TOTAL_2D]
    const float* __restrict__ z_3d_w,     // [NZ, TOTAL_2D]
    const float* __restrict__ f_coriolis, // [TOTAL_2D]
    const float* __restrict__ msft,       // [TOTAL_2D]
    const float* __restrict__ z_ref_w,    // [NZ]
    const float* __restrict__ u_top_lbc,  // [TOP_SPONGE_LEVELS, TOTAL_2D] Upper Rayleigh sponge LBC u (k >= NZ - TOP_SPONGE_LEVELS)
    const float* __restrict__ v_top_lbc,  // [TOP_SPONGE_LEVELS, TOTAL_2D] Upper Rayleigh sponge LBC v (k >= NZ - TOP_SPONGE_LEVELS)
    aux_t* __restrict__ ru,               // [NZ, TOTAL_2D] Slow tendency for u
    float* __restrict__ rv,               // [NZ, TOTAL_2D] Slow tendency for v (FP32: shared as hd_tmp & mp_dbz)
    aux_t* __restrict__ rw,               // [NZ, TOTAL_2D] Slow tendency for w
    aux_t* __restrict__ rtheta,           // [NZ, TOTAL_2D] Slow tendency for theta
    aux_t* __restrict__ rqv,              // [NZ, TOTAL_2D] Slow tendency for qv
    float* __restrict__ rp,               // [NZ, TOTAL_2D] Slow 5th-order advection tendency for p'
    const aux_t* __restrict__ rth_phys,   // [NZ, TOTAL_2D] Optional RK3-coupled slow radiative/physics dtheta/dt (nullable)
    float dx,
    float dy,
    float hypervis_coeff                  // e.g. 0.001f
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;

    int col_2d = tj * NX_STRIDE + ti;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        // Zero halo slow tendencies because physics workspace aliases ru..rqv
        // and RK3 scalar updates operate across all TOTAL_3D including halos.
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            st_aux(ru, idx, 0.0f);
            rv[idx] = 0.0f;
            st_aux(rw, idx, 0.0f);
            st_aux(rtheta, idx, 0.0f);
            st_aux(rqv, idx, 0.0f);
            if (rp != nullptr) rp[idx] = 0.0f;
        }
        return;
    }

    float fc = f_coriolis[col_2d];
    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);
    float inv_60dx = m / (60.0f * dx);
    float inv_60dy = m / (60.0f * dy);
    // Exact Lambert conformal map-scale gradients (dm/dx_grid, dm/dy_grid) for metric curvature
    float dm_dx = (msft[tj * NX_STRIDE + (ti + 1)] - msft[tj * NX_STRIDE + (ti - 1)]) / (2.0f * dx);
    float dm_dy = (msft[(tj + 1) * NX_STRIDE + ti] - msft[(tj - 1) * NX_STRIDE + ti]) / (2.0f * dy);

    // Carry over interface coordinate-relative vertical velocity w_rel = w - (u*sx + v*sy)
    // so level-k scalars/momentum (u, v, qv, p') use centered 0.5*(w_rel[k] + w_rel[k+1])
    // phase-locked with HEVI theta & p_star, while w[k] uses interface w_rel[k].
    float w_rel_k = 0.0f; // k=0 surface kinematic BC: w* = 0

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float u_val = u[idx];
        float v_val = v[idx];
        float w_val = w[idx];
        float th_val = theta[idx];
        float qv_val = qv[idx];

        // 1. Horizontal 5th-order upwind advection (TVD-monotonic UP5 on scalars theta & qv prevents steep-slope Gibbs dipoles!)
        float adv_u = -(u_val * advect5_x(u, k, i, j, u_val, inv_60dx) + v_val * advect5_y(u, k, i, j, v_val, inv_60dy));
        float adv_v = -(u_val * advect5_x(v, k, i, j, u_val, inv_60dx) + v_val * advect5_y(v, k, i, j, v_val, inv_60dy));
        float adv_w = -(u_val * advect5_x(w, k, i, j, u_val, inv_60dx) + v_val * advect5_y(w, k, i, j, v_val, inv_60dy));
        float adv_th = -(u_val * advect5_posdef_x(theta, k, i, j, u_val, inv_60dx) + v_val * advect5_posdef_y(theta, k, i, j, v_val, inv_60dy));
        float adv_qv = -(u_val * advect5_posdef_x(qv, k, i, j, u_val, inv_60dx) + v_val * advect5_posdef_y(qv, k, i, j, v_val, inv_60dy));
        float adv_p = -(u_val * advect5_x(p_prime, k, i, j, u_val, inv_60dx) + v_val * advect5_y(p_prime, k, i, j, v_val, inv_60dy));

        // 2. Coordinate-relative vertical velocity at interface k+1 (carried over to next k)
        float w_rel_kp1 = 0.0f;
        if (k < NZ - 2) {
            int idx_p1 = (k + 1) * TOTAL_2D + col_2d;
            float sx_p1 = (z_3d_w[idx3D(k + 1, i + 1, j)] - z_3d_w[idx3D(k + 1, i - 1, j)]) * inv_2dx;
            float sy_p1 = (z_3d_w[idx3D(k + 1, i, j + 1)] - z_3d_w[idx3D(k + 1, i, j - 1)]) * inv_2dy;
            w_rel_kp1 = w[idx_p1] - (u[idx_p1] * sx_p1 + v[idx_p1] * sy_p1);
        }

        // Exact zero-bias stretched-grid TVD vertical advection (including k=0 downdraft arrival!)
        if (k == 0) {
            float w_rel_mid0 = 0.5f * w_rel_kp1;
            if (w_rel_mid0 < 0.0f) {
                int idx_p1 = TOTAL_2D + col_2d;
                float inv_dz0 = 1.0f / fmaxf(z_3d_w[idx_p1] - z_3d_w[idx], 5.0f);
                adv_u  -= w_rel_mid0 * (u[idx_p1] - u_val) * inv_dz0;
                adv_v  -= w_rel_mid0 * (v[idx_p1] - v_val) * inv_dz0;
                adv_qv -= w_rel_mid0 * (qv[idx_p1] - qv_val) * inv_dz0;
                adv_p  -= w_rel_mid0 * (p_prime[idx_p1] - p_prime[idx]) * inv_dz0;
            }
        } else if (k < NZ - 1) {
            float z_km1 = z_3d_w[(k - 1) * TOTAL_2D + col_2d];
            float z_k   = z_3d_w[idx];
            float z_kp1 = z_3d_w[(k + 1) * TOTAL_2D + col_2d];
            float dz_dn = fmaxf(z_k - z_km1, 5.0f);
            float dz_up = fmaxf(z_kp1 - z_k, 5.0f);
            float w_rel_mid = 0.5f * (w_rel_k + w_rel_kp1);
            int idx_m1 = (k - 1) * TOTAL_2D + col_2d;
            int idx_p1 = (k + 1) * TOTAL_2D + col_2d;

            float du_dz  = tvd_vert_grad(w_rel_mid, (u_val - u[idx_m1]) / dz_dn,   (u[idx_p1] - u_val) / dz_up);
            float dv_dz  = tvd_vert_grad(w_rel_mid, (v_val - v[idx_m1]) / dz_dn,   (v[idx_p1] - v_val) / dz_up);
            float dw_dz  = tvd_vert_grad(w_rel_k,   (w_val - w[idx_m1]) / dz_dn,   (w[idx_p1] - w_val) / dz_up);
            float dqv_dz = tvd_vert_grad(w_rel_mid, (qv_val - qv[idx_m1]) / dz_dn, (qv[idx_p1] - qv_val) / dz_up);
            float pc_val = p_prime[idx];
            float dp_dz  = tvd_vert_grad(w_rel_mid, (pc_val - p_prime[idx_m1]) / dz_dn, (p_prime[idx_p1] - pc_val) / dz_up);

            adv_u  -= w_rel_mid * du_dz;
            adv_v  -= w_rel_mid * dv_dz;
            adv_w  -= w_rel_k   * dw_dz;
            adv_qv -= w_rel_mid * dqv_dz;
            adv_p  -= w_rel_mid * dp_dz;
        }
        w_rel_k = w_rel_kp1;

        // 3. Coriolis + Exact Conformal Map-Scale Curvature Acceleration:
        //    du/dt += (f - (v*dm/dx - u*dm/dy)) * v
        //    dv/dt -= (f - (v*dm/dx - u*dm/dy)) * u
        float fc_eff = fc - (v_val * dm_dx - u_val * dm_dy);
        float coriolis_u = fc_eff * v_val;
        float coriolis_v = -fc_eff * u_val;

        // 4. Hybrid Terrain-Aligned Momentum & Constant-z Scalar Biharmonic Hyperviscosity (-nabla^4)
        // Momentum (u, v, w) damps along terrain-following PBL shear surfaces (continuous at steep slopes);
        // Scalars (theta, qv) damp on constant-z planes to avoid adiabatic peak cooling/moistening,
        // falling back cleanly to (f - f_ref) along eta where blocked by steep neighbor rock walls.
        float scalar_hv_th = 0.50f * hypervis_coeff;
        float scalar_hv_qv = 0.25f * hypervis_coeff;
        float diff_u  = -hypervis_coeff * hypervis4_3d(u, k, i, j);
        float diff_v  = -hypervis_coeff * hypervis4_3d(v, k, i, j);
        float diff_w  = -hypervis_coeff * hypervis4_3d(w, k, i, j);
        float diff_th = -scalar_hv_th   * hypervis4_z_3d(theta, theta_base, z_3d_w, k, i, j);
        float diff_qv = -scalar_hv_qv   * hypervis4_z_3d(qv,    nullptr,    z_3d_w, k, i, j);

        // 5. Upper Rayleigh sponge on horizontal velocities (k >= NZ - TOP_SPONGE_LEVELS, z > 14 km)
        // Absorbs upward-propagating gravity wave momentum deposits and prevents artificial stratospheric jet spin-up
        if (k >= NZ - TOP_SPONGE_LEVELS) {
            int top_idx = (k - (NZ - TOP_SPONGE_LEVELS)) * TOTAL_2D + col_2d;
            float sponge_frac = (float)(k - (NZ - TOP_SPONGE_LEVELS)) / (float)TOP_SPONGE_LEVELS;
            float nu_rayleigh = 0.005f * sponge_frac * sponge_frac;
            diff_u -= nu_rayleigh * (u_val - u_top_lbc[top_idx]);
            diff_v -= nu_rayleigh * (v_val - v_top_lbc[top_idx]);
        }

        float rth_p = (rth_phys != nullptr) ? ld_aux(rth_phys, idx) : 0.0f;
        st_aux(ru, idx, adv_u + coriolis_u + diff_u);
        rv[idx] = adv_v + coriolis_v + diff_v;
        st_aux(rw, idx, adv_w + diff_w);
        st_aux(rtheta, idx, adv_th + diff_th + rth_p);
        st_aux(rqv, idx, adv_qv + diff_qv);
        if (rp != nullptr) rp[idx] = adv_p;
    }
}

/**
 * Kernel: kernel_hevi_acoustic_uv
 * Step 1 of Acoustic Sub-step: Forward explicit update for horizontal momentum u, v.
 * Free of inter-thread-block race conditions (fully completed before divergence computation).
 */
__global__ void kernel_hevi_acoustic_uv(
    float* __restrict__ u,                // [NZ, TOTAL_2D]
    float* __restrict__ v,                // [NZ, TOTAL_2D]
    const float* __restrict__ p_prime,    // [NZ, TOTAL_2D]
    const float* __restrict__ p_eff,      // [NZ, TOTAL_2D] (p' + gamma_div*dp_ac for 3D acoustic divergence damping)
    const float* __restrict__ p_base,     // [NZ, TOTAL_2D]
    const float* __restrict__ theta,      // [NZ, TOTAL_2D]
    const float* __restrict__ qv,         // [NZ, TOTAL_2D]
    const float* __restrict__ theta_base, // [NZ, TOTAL_2D]
    const float* __restrict__ z_3d_w,     // [NZ, TOTAL_2D]
    const float* __restrict__ msft,       // [TOTAL_2D]
    const aux_t* __restrict__ ru,         // [NZ, TOTAL_2D]
    const float* __restrict__ rv,         // [NZ, TOTAL_2D]
    float dtau,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;

    if (i < 0 || i >= NX || j < 0 || j >= NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);
    const float* p_pgf = (p_eff != nullptr) ? p_eff : p_prime;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float p0 = p_base[idx];
        float th0 = theta_base[idx];
        if (p0 <= 0.0f) p0 = 100000.0f;
        if (th0 <= 0.0f) th0 = 300.0f;

        float p_tot = fmaxf(p0 + p_pgf[idx], 1000.0f);
        float t_act = fmaxf(theta[idx], 150.0f) * expf(KAPPA * logf(p_tot * (1.0f / P_REF)));
        float qv_k = fmaxf(qv[idx], 0.0f);
        float tv_loc = t_act * (1.0f + 0.608f * qv_k);
        float rho_act = p_tot / (RD * tv_loc);
        float inv_rho = 1.0f / rho_act;

        // Constant-z horizontal pressure gradient using divergence-damped p_eff & local lapse-aware tv_loc
        float z0 = z_3d_w[idx];
        float p_xp1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti + 1, tj, k, z0, tv_loc);
        float p_xm1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti - 1, tj, k, z0, tv_loc);
        float p_yp1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti, tj + 1, k, z0, tv_loc);
        float p_ym1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti, tj - 1, k, z0, tv_loc);

        float dp_dx = (p_xp1 - p_xm1) * inv_2dx;
        float dp_dy = (p_yp1 - p_ym1) * inv_2dy;

        u[idx] += dtau * (-inv_rho * dp_dx + ld_aux(ru, idx));
        v[idx] += dtau * (-inv_rho * dp_dy + rv[idx]);
    }
}

/**
 * Kernel: kernel_moist_factor
 * Precomputes (1 + clamp(qc+qr+qi+qs+qg+qh, 0, 0.05)) / (RD * (1 + 0.608 * max(qv, 0)))
 * once per RK3 stage so kernel_hevi_acoustic_wp reads 1 array instead of (qv + 6 hydrometeors)
 * on every acoustic substep (eliminates 90+ 3D global reads/step with zero extra qhyd buffer).
 */
__global__ void kernel_moist_factor(
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qs,
    const hydro_t* __restrict__ qg,
    const hydro_t* __restrict__ qh,
    const float* __restrict__ qv,
    float* __restrict__ moist_fac_out,
    int n_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_total) return;
    float s = 0.0f;
    if (qc != nullptr) s += fmaxf(ld_hydro(qc, idx), 0.0f);
    if (qr != nullptr) s += fmaxf(ld_hydro(qr, idx), 0.0f);
    if (qi != nullptr) s += fmaxf(ld_hydro(qi, idx), 0.0f);
    if (qs != nullptr) s += fmaxf(ld_hydro(qs, idx), 0.0f);
    if (qg != nullptr) s += fmaxf(ld_hydro(qg, idx), 0.0f);
    if (qh != nullptr) s += fmaxf(ld_hydro(qh, idx), 0.0f);
    float qh_k = fminf(s, 0.05f);
    float qv_k = fmaxf(qv[idx], 0.0f);
    moist_fac_out[idx] = (1.0f + qh_k) / (RD * (1.0f + 0.608f * qv_k));
}

/**
 * Kernel: kernel_hevi_acoustic_wp
 * Step 2 of Acoustic Sub-step (fused single-pass forward Thomas assembly + carry-over z stencil):
 * 1. Computes horizontal divergence Dh from newly synchronized u and v.
 * 2. Fuses Step A/B/C into a single k=0..NZ-1 forward pass (cuts local memory >2x & z reads 5x).
 * 3. Uses time-invariant rho_base and exact identity rho_bar*cs^2 == 1.4*p0 (zero base-state powf/div).
 * 4. Reconstructs p^{n+1}, coupled theta^{n+1}, physical w, and divergence-damped p_eff without re-reading p'/rp.
 */
__global__ void CZNM_LAUNCH_BOUNDS(128, 4) kernel_hevi_acoustic_wp(
    const float* __restrict__ u,          // [NZ, TOTAL_2D]
    const float* __restrict__ v,          // [NZ, TOTAL_2D]
    const float* w_in,                    // [NZ, TOTAL_2D] (may alias w)
    const float* p_in,                    // [NZ, TOTAL_2D] (may alias p_prime)
    const float* th_in,                   // [NZ, TOTAL_2D] (may alias theta)
    float* w,                             // [NZ, TOTAL_2D]
    float* p_prime,                       // [NZ, TOTAL_2D]
    float* __restrict__ p_eff_out,        // [NZ, TOTAL_2D] or nullptr (3D acoustic divergence-damped p'')
    float* theta,                         // [NZ, TOTAL_2D] (updated vertically inside acoustic substeps)
    const float* __restrict__ moist_fac,  // [NZ, TOTAL_2D] precomputed (1+q_hyd)/(RD*(1+0.608*qv))
    const float* __restrict__ rho_base,   // [NZ, TOTAL_2D] precomputed time-invariant rho_bar
    const float* __restrict__ p_base,     // [NZ, TOTAL_2D]
    const float* __restrict__ z_3d_w,     // [NZ, TOTAL_2D]
    const float* __restrict__ msft,       // [TOTAL_2D]
    const aux_t* __restrict__ rw,         // [NZ, TOTAL_2D]
    const aux_t* __restrict__ rtheta,     // [NZ, TOTAL_2D] Slow horizontal+hypervis theta tendency
    const float* __restrict__ rp,         // [NZ, TOTAL_2D] Slow 5th-order advection tendency for p' (race-free!)
    float dtau,
    float dx,
    float dy,
    float beta_hevi,                      // Time-centering parameter (0.6f)
    float gamma_div                       // WRF 3D acoustic divergence damping weight (0.10f)
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;

    if (i < 0 || i >= NX || j < 0 || j >= NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    int col_xp = tj * NX_STRIDE + (ti + 1);
    int col_xm = tj * NX_STRIDE + (ti - 1);
    int col_yp = (tj + 1) * NX_STRIDE + ti;
    int col_ym = (tj - 1) * NX_STRIDE + ti;

    float m = msft[col_2d];
    float inv_2dx = 0.5f * (m / dx);
    float inv_2dy = 0.5f * (m / dy);
    float inv_m_xp = 1.0f / fmaxf(msft[col_xp], 0.5f);
    float inv_m_xm = 1.0f / fmaxf(msft[col_xm], 0.5f);
    float inv_m_yp = 1.0f / fmaxf(msft[col_yp], 0.5f);
    float inv_m_ym = 1.0f / fmaxf(msft[col_ym], 0.5f);
    float m2_inv_2dx = (m * m) / (2.0f * dx);
    float m2_inv_2dy = (m * m) / (2.0f * dy);

    // 6 compact [NZ] local arrays (1440 B): eliminates re-reading p_prime & rp in Step E!
    float c_prime[NZ];
    float w_sol[NZ];      // Thomas d_prime on forward sweep, overwritten with w_star_new on backward sweep
    float p_star[NZ];
    float p_adv[NZ];      // p_old + dtau*adv_p (avoids re-reading p_prime and rp in Step E!)
    float th_arr[NZ];
    float w_star_old[NZ];

    const float one_minus_beta = 1.0f - beta_hevi;
    const float beta_sq = beta_hevi * beta_hevi;
    const float dtau_sq = dtau * dtau;
    const float inv_pref = 1.0f / P_REF;

    // Preload k=0 z heights and slopes (carry forward to eliminate 5x redundant z_3d_w reads!)
    float z_c   = z_3d_w[col_2d];
    float z_xp  = z_3d_w[col_xp];
    float z_xm  = z_3d_w[col_xm];
    float z_yp  = z_3d_w[col_yp];
    float z_ym  = z_3d_w[col_ym];
    float dz_c_prev = 5.0f, dz_xp_prev = 5.0f, dz_xm_prev = 5.0f, dz_yp_prev = 5.0f, dz_ym_prev = 5.0f;

    float sx_k0 = (z_xp - z_xm) * inv_2dx;
    float sy_k0 = (z_yp - z_ym) * inv_2dy;
    float sx_top = 0.0f, sy_top = 0.0f;

    float w_k_val = w_in[col_2d];
    float w_star_k = 0.0f; // k=0 always 0

    // Scalar carry-overs for fused Step B/C (k-1 state)
    float rho_b_prev = 1.0f;
    float rho_a_prev = 1.0f;
    float p0_prev    = 100000.0f;
    float pp_prev    = 0.0f;
    float gp_prev    = 0.0f;
    float z_prev     = z_c;
    float rth_prev   = 0.0f;
    float c_pr_prev  = 0.0f;
    float d_pr_prev  = 0.0f;
    float drho_top_km1 = 0.0f;
    float rho_b_top_km1 = 1.0f;
    float drho_top_last = 0.0f;
    float rho_b_top_last = 1.0f;

    // Fused Forward Pass (Steps A + B + C): k = 0 .. NZ - 1
    for (int k = 0; k < NZ; ++k) {
        int off_k = k * TOTAL_2D;
        int idx = off_k + col_2d;

        // Prefetch k+1 z stencil once per level
        float z_c_n = z_c, z_xp_n = z_xp, z_xm_n = z_xm, z_yp_n = z_yp, z_ym_n = z_ym;
        float dz_k, dz_xp1, dz_xm1, dz_yp1, dz_ym1;
        float w_kp1_val = w_k_val;
        float w_star_kp1 = 0.0f;

        if (k < NZ - 1) {
            int off_kp1 = (k + 1) * TOTAL_2D;
            z_c_n  = z_3d_w[off_kp1 + col_2d];
            z_xp_n = z_3d_w[off_kp1 + col_xp];
            z_xm_n = z_3d_w[off_kp1 + col_xm];
            z_yp_n = z_3d_w[off_kp1 + col_yp];
            z_ym_n = z_3d_w[off_kp1 + col_ym];
            dz_k   = fmaxf(z_c_n  - z_c,  5.0f);
            dz_xp1 = fmaxf(z_xp_n - z_xp, 5.0f);
            dz_xm1 = fmaxf(z_xm_n - z_xm, 5.0f);
            dz_yp1 = fmaxf(z_yp_n - z_yp, 5.0f);
            dz_ym1 = fmaxf(z_ym_n - z_ym, 5.0f);
            dz_c_prev = dz_k; dz_xp_prev = dz_xp1; dz_xm_prev = dz_xm1; dz_yp_prev = dz_yp1; dz_ym_prev = dz_ym1;

            int idx_kp1 = off_kp1 + col_2d;
            w_kp1_val = w_in[idx_kp1];
            if (k < NZ - 2) {
                float sx_kp1 = (z_xp_n - z_xm_n) * inv_2dx;
                float sy_kp1 = (z_yp_n - z_ym_n) * inv_2dy;
                w_star_kp1 = w_kp1_val - (u[idx_kp1] * sx_kp1 + v[idx_kp1] * sy_kp1);
            } else {
                sx_top = (z_xp_n - z_xm_n) * inv_2dx;
                sy_top = (z_yp_n - z_ym_n) * inv_2dy;
            }
        } else {
            dz_k = dz_c_prev; dz_xp1 = dz_xp_prev; dz_xm1 = dz_xm_prev; dz_yp1 = dz_yp_prev; dz_ym1 = dz_ym_prev;
        }

        // Phase 3 (B5): Exact total-pressure compressibility rho_cs2 = 1.4 * p_tot (removes low-pressure
        // deepening asymmetry from fixed base-state 1.4 * p0 in deep cyclones).
        float p0 = fmaxf(p_base[idx], 1000.0f);
        float rho_bar = rho_base[idx];
        float pc = p_in[idx];
        float p_tot = fmaxf(p0 + pc, 1000.0f);
        float rho_cs2 = 1.4f * p_tot;
        float th_k = fmaxf(th_in[idx], 150.0f);
        th_arr[k] = th_k;
        float t_act = th_k * expf(KAPPA * logf(p_tot * inv_pref));
        float rho_act = (p_tot / t_act) * moist_fac[idx];

        // Conformal Jacobian-weighted horizontal divergence
        float du_dx = (dz_xp1 * u[off_k + col_xp] * inv_m_xp - dz_xm1 * u[off_k + col_xm] * inv_m_xm) * m2_inv_2dx / dz_k;
        float dv_dy = (dz_yp1 * v[off_k + col_yp] * inv_m_yp - dz_ym1 * v[off_k + col_ym] * inv_m_ym) * m2_inv_2dy / dz_k;
        float dh = du_dx + dv_dy;

        // Dual-mesh vertical acoustic cell spacing: dz_p = 0.5*(z[k+1]-z[k-1]) for 1<=k<=NZ-2 (eliminates +7.3% acoustic bias!)
        float dz_p = (k > 0 && k < NZ - 1) ? fmaxf(0.5f * (z_c_n - z_prev), 5.0f) : dz_k;
        float gp_k = (dtau * rho_cs2) / dz_p;
        w_star_old[k] = w_star_k;

        float adv_p = (rp != nullptr) ? rp[idx] : 0.0f;
        float w_phys_mid = (k < NZ - 1) ? (0.5f * (w_k_val + w_kp1_val)) : w_k_val;
        float dp_hydro_w = dtau * rho_bar * GRAV * w_phys_mid;
        float p_adv_k = pc + dtau * adv_p;
        p_adv[k] = p_adv_k + dp_hydro_w; // Includes hydrostatic w-term so p_eff_out damps PURE 3D divergence!
        float p_star_k = p_adv_k + dp_hydro_w - dtau * rho_cs2 * dh
                       - one_minus_beta * gp_k * (w_star_kp1 - w_star_k);
        p_star[k] = p_star_k;

        float rth_k = ld_aux(rtheta, idx);

        // Fused Step B + Step C (for interior interfaces k = 1 .. NZ - 2)
        if (k >= 1 && k <= NZ - 2) {
            float dz_w = fmaxf(z_c - z_prev, 5.0f);
            float rho_b_mid = 0.5f * (rho_bar + rho_b_prev);
            float rho_a_mid = fmaxf(0.5f * (rho_act + rho_a_prev), 0.01f);
            float gw = dtau / (rho_a_mid * dz_w);

            float drho_mid = rho_b_mid - rho_a_mid;
            float dp_base_k = p0 - p0_prev;
            float hyd_base_corr = -((dp_base_k + rho_b_mid * GRAV * dz_w) / (rho_a_mid * dz_w));
            float buoyancy = GRAV * (drho_mid / rho_a_mid) + hyd_base_corr;

            float th_km1 = th_arr[k - 1];
            float th_mid = 0.5f * (th_k + th_km1);
            float n2_k = GRAV * fmaxf((th_k - th_km1) / dz_w, 0.0f) / fmaxf(th_mid, 150.0f);
            float rth_mid = 0.5f * (rth_k + rth_prev);

            float nu_w_rayleigh = 0.0f;
            if (k >= NZ - TOP_SPONGE_LEVELS) {
                float sponge_frac = (float)(k - (NZ - TOP_SPONGE_LEVELS)) / (float)TOP_SPONGE_LEVELS;
                nu_w_rayleigh = 0.25f * sponge_frac * sponge_frac;
            }

            // Symmetric self-adjoint buoyancy-advection coupling:
            // theta[k] is advected by centered 0.5*(w*[k] + w*[k+1]) and buoyancy at w*[k] averages
            // 0.5*(b[k] + b[k-1]), yielding symmetric (0.25*w*[k-1] + 0.50*w*[k] + 0.25*w*[k+1])
            // with purely real eigenvalues (eliminates one-sided e^(-i*m*dz/2) stratospheric gravity-wave instability).
            float ws_old_km1 = w_star_old[k - 1];
            float ws_lap_old = 0.25f * ws_old_km1 + 0.50f * w_star_k + 0.25f * w_star_kp1;
            float n2_imp_025 = 0.25f * beta_sq * dtau_sq * n2_k;

            float dp_explicit = pc - pp_prev;
            float w_star_tilde = w_star_k + dtau * (buoyancy + ld_aux(rw, idx)) - one_minus_beta * gw * dp_explicit
                               + beta_hevi * dtau_sq * (GRAV / fmaxf(th_mid, 150.0f)) * rth_mid
                               - beta_hevi * one_minus_beta * dtau_sq * n2_k * ws_lap_old;

            float ak = (k == 1) ? 0.0f : (-gw * gp_prev * beta_sq + n2_imp_025);
            float ck = (k == NZ - 2) ? 0.0f : (-gw * gp_k * beta_sq + n2_imp_025);
            float bk = 1.0f + gw * (gp_k + gp_prev) * beta_sq + 2.0f * n2_imp_025 + dtau * nu_w_rayleigh;
            float dk = w_star_tilde - beta_hevi * gw * (p_star_k - p_star[k - 1]);

            if (k == 1) {
                float inv_b = 1.0f / bk;
                c_pr_prev = ck * inv_b;
                d_pr_prev = dk * inv_b;
            } else {
                float inv_den = 1.0f / (bk - ak * c_pr_prev);
                c_pr_prev = ck * inv_den;
                d_pr_prev = (dk - ak * d_pr_prev) * inv_den;
            }
            c_prime[k] = c_pr_prev;
            w_sol[k]   = d_pr_prev;
        }

        if (k == NZ - 2) {
            drho_top_km1 = rho_bar - rho_act;
            rho_b_top_km1 = rho_bar;
        } else if (k == NZ - 1) {
            drho_top_last = rho_bar - rho_act;
            rho_b_top_last = rho_bar;
        }

        // Advance carry-over state to k+1
        rho_b_prev = rho_bar;
        rho_a_prev = rho_act;
        p0_prev    = p0;
        pp_prev    = pc;
        gp_prev    = gp_k;
        z_prev     = z_c;
        rth_prev   = rth_k;
        z_c = z_c_n; z_xp = z_xp_n; z_xm = z_xm_n; z_yp = z_yp_n; z_ym = z_ym_n;
        w_k_val = w_kp1_val;
        w_star_k = w_star_kp1;
    }

    // Step D: Thomas Algorithm Backward Substitution for w* (in-place into w_sol)
    w_sol[0] = 0.0f;
    w_sol[NZ - 1] = 0.0f;
    for (int k = NZ - 3; k >= 1; --k) {
        w_sol[k] = w_sol[k] - c_prime[k] * w_sol[k + 1];
    }

    // Step E: Back-substitution for p^{n+1}, theta^{n+1}, physical w, and p_eff (zero re-reads of p_prime/rp!)
    float p_new_prev = 0.0f;
    float z_e_prev = z_3d_w[col_2d];
    float z_e_curr = z_e_prev;
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float z_e_next = (k < NZ - 1) ? z_3d_w[(k + 1) * TOTAL_2D + col_2d] : z_e_curr;

        float ws_k = w_sol[k];
        float ws_kp1 = (k < NZ - 1) ? w_sol[k + 1] : 0.0f;

        float p_new;
        if (k < NZ - 1) {
            float dz_e = fmaxf(z_e_next - z_e_curr, 5.0f);
            float dz_p_e = (k > 0) ? fmaxf(0.5f * (z_e_next - z_e_prev), 5.0f) : dz_e;
            float p0_e = fmaxf(p_base[idx], 1000.0f);
            float p_tot_e = fmaxf(p0_e + p_in[idx], 1000.0f);
            float gp_e = (dtau * 1.4f * p_tot_e) / dz_p_e;
            p_new = p_star[k] - beta_hevi * gp_e * (ws_kp1 - ws_k);
        } else {
            int idx_m1 = (NZ - 2) * TOTAL_2D + col_2d;
            float dz_top = fmaxf(z_e_curr - z_e_prev, 5.0f);
            float drho_top = 0.5f * (drho_top_last + drho_top_km1);
            float rho_mid_top = 0.5f * (rho_b_top_last + rho_b_top_km1);
            float dp_base_top = p_base[idx] - p_base[idx_m1];
            float hyd_corr_top = -(dp_base_top + rho_mid_top * GRAV * dz_top);
            p_new = p_new_prev + GRAV * dz_top * drho_top + hyd_corr_top;
        }
        p_new_prev = p_new;

        float dth_vert = 0.0f;
        if (k == 0) {
            float ws_avg0 = 0.5f * (beta_hevi * ws_kp1 + one_minus_beta * w_star_old[1]);
            if (ws_avg0 < 0.0f) {
                float dz_up0 = fmaxf(z_e_next - z_e_curr, 5.0f);
                dth_vert = -ws_avg0 * ((th_arr[1] - th_arr[0]) / dz_up0);
            }
        } else if (k < NZ - 1) {
            float dz_dn = fmaxf(z_e_curr - z_e_prev, 5.0f);
            float dz_up = fmaxf(z_e_next - z_e_curr, 5.0f);
            float ws_old_kp1 = w_star_old[k + 1];
            float ws_avg = 0.5f * (beta_hevi * (ws_k + ws_kp1) + one_minus_beta * (w_star_old[k] + ws_old_kp1));
            float dth_dn = (th_arr[k] - th_arr[k - 1]) / dz_dn;
            float dth_up = (th_arr[k + 1] - th_arr[k]) / dz_up;
            float dth_dz_eff = tvd_vert_grad(ws_avg, dth_dn, dth_up);
            dth_vert = -ws_avg * dth_dz_eff;
        }
        theta[idx] = fmaxf(th_arr[k] + dtau * (ld_aux(rtheta, idx) + dth_vert), 150.0f);

        float w_phys;
        if (k == 0) {
            w_phys = u[idx] * sx_k0 + v[idx] * sy_k0;
        } else if (k == NZ - 1) {
            w_phys = u[idx] * sx_top + v[idx] * sy_top;
        } else {
            w_phys = ws_k + (w_in[idx] - w_star_old[k]);
        }

        w[idx] = w_phys;
        p_prime[idx] = p_new;
        if (p_eff_out != nullptr) {
            float dp_ac = p_new - p_adv[k];
            p_eff_out[idx] = (k < NZ - 1) ? (p_new + gamma_div * dp_ac) : p_new;
        }

        z_e_prev = z_e_curr;
        z_e_curr = z_e_next;
    }
}

/**
 * Kernel: kernel_filter_pprime_2dx
 * Mild constant-z 4th-order biharmonic filter on perturbation pressure p' to suppress
 * the unstaggered A-grid 2*dx checkerboard null-mode with O(dx^4) accuracy and zero slope bias.
 */
__global__ void kernel_filter_pprime_2dx(
    const float* __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    float* __restrict__ p_out,
    float eps_p4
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
            p_out[idx] = p_prime[idx];
        }
        return;
    }

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float pc = p_prime[idx];
        float z0 = z_3d_w[idx];

        // Constant-z 4th-order biharmonic filter where unblocked; zero on cliff-blocked directions
        // (eliminates spurious resting pressure bias from cross-elevation eta-surface filtering!)
        float px_m2, px_m1, px_p1, px_p2;
        float d4x = 0.0f;
        if (sample_col_at_z(p_prime, z_3d_w, ti - 2, tj, k, z0, &px_m2) &&
            sample_col_at_z(p_prime, z_3d_w, ti - 1, tj, k, z0, &px_m1) &&
            sample_col_at_z(p_prime, z_3d_w, ti + 1, tj, k, z0, &px_p1) &&
            sample_col_at_z(p_prime, z_3d_w, ti + 2, tj, k, z0, &px_p2)) {
            d4x = px_m2 - 4.0f * px_m1 + 6.0f * pc - 4.0f * px_p1 + px_p2;
        }

        float py_m2, py_m1, py_p1, py_p2;
        float d4y = 0.0f;
        if (sample_col_at_z(p_prime, z_3d_w, ti, tj - 2, k, z0, &py_m2) &&
            sample_col_at_z(p_prime, z_3d_w, ti, tj - 1, k, z0, &py_m1) &&
            sample_col_at_z(p_prime, z_3d_w, ti, tj + 1, k, z0, &py_p1) &&
            sample_col_at_z(p_prime, z_3d_w, ti, tj + 2, k, z0, &py_p2)) {
            d4y = py_m2 - 4.0f * py_m1 + 6.0f * pc - 4.0f * py_p1 + py_p2;
        }

        p_out[idx] = pc - eps_p4 * (d4x + d4y);
    }
}

/**
 * Kernel: kernel_apply_davies_sponge_and_halo
 * Refreshes all halo cells to pure LBC values and blends the 10-cell perimeter
 * with LBC boundary state using Davies cosine relaxation weights.
 * Relaxes coordinate-relative w* -> 0 so physical w stays tangent to terrain slopes
 * (u*sx + v*sy), preventing spurious vertical CFL spikes on steep mountain rims.
 */
__global__ void kernel_apply_davies_sponge_and_halo(
    float* __restrict__ u,                  // [NZ, TOTAL_2D]
    float* __restrict__ v,                  // [NZ, TOTAL_2D]
    float* __restrict__ w,                  // [NZ, TOTAL_2D]
    float* __restrict__ theta,              // [NZ, TOTAL_2D]
    float* __restrict__ p_prime,            // [NZ, TOTAL_2D]
    float* __restrict__ qv,                 // [NZ, TOTAL_2D]
    const float* __restrict__ u_rim_lbc,    // [NZ, n_rim]
    const float* __restrict__ v_rim_lbc,    // [NZ, n_rim]
    const float* __restrict__ th_rim_lbc,   // [NZ, n_rim]
    const float* __restrict__ pp_rim_lbc,   // [NZ, n_rim]
    const float* __restrict__ qv_rim_lbc,   // [NZ, n_rim]
    const int*   __restrict__ rim_lut,      // [TOTAL_2D] Packed rim index (-1 for free interior)
    const float* __restrict__ bdy_weights,  // [NY, NX]
    const float* __restrict__ z_3d_w,       // [NZ, TOTAL_2D]
    const float* __restrict__ msft,         // [TOTAL_2D]
    float dx,
    float dy,
    int n_rim,
    float dt_step,
    int halo_only
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int rim_id = rim_lut[col_2d];
    if (rim_id < 0) return;

    int i = ti - HALO;
    int j = tj - HALO;
    bool is_halo = (i < 0 || i >= NX || j < 0 || j >= NY);
    if (halo_only == 1 && !is_halo) return;

    int ti_m = max(ti - 1, 0);
    int ti_p = min(ti + 1, NX_STRIDE - 1);
    int tj_m = max(tj - 1, 0);
    int tj_p = min(tj + 1, NY_STRIDE - 1);
    float m = msft[col_2d];
    float inv_dx_s = (ti_p > ti_m) ? (m / ((float)(ti_p - ti_m) * dx)) : 0.0f;
    float inv_dy_s = (tj_p > tj_m) ? (m / ((float)(tj_p - tj_m) * dy)) : 0.0f;
    int col_xm = tj * NX_STRIDE + ti_m;
    int col_xp = tj * NX_STRIDE + ti_p;
    int col_ym = tj_m * NX_STRIDE + ti;
    int col_yp = tj_p * NX_STRIDE + ti;

    // Halo points: enforce pure LBC with terrain-tapered kinematic w_target (1.0 at surface -> 0 aloft)
    // Eliminates fake 2.7-3.0 m/s upper-tropospheric W spikes where jet crosses steep 400m boundary cliffs!
    float z_sfc_col = z_3d_w[col_2d];
    if (is_halo) {
        for (int k = 0; k < NZ; ++k) {
            int k_off = k * TOTAL_2D;
            int idx = k_off + col_2d;
            int r_idx = k * n_rim + rim_id;
            float ul = u_rim_lbc[r_idx];
            float vl = v_rim_lbc[r_idx];
            float sx = (z_3d_w[k_off + col_xp] - z_3d_w[k_off + col_xm]) * inv_dx_s;
            float sy = (z_3d_w[k_off + col_yp] - z_3d_w[k_off + col_ym]) * inv_dy_s;
            float w_taper = expf(-fmaxf(z_3d_w[idx] - z_sfc_col, 0.0f) / 500.0f);
            u[idx] = ul;
            v[idx] = vl;
            w[idx] = w_taper * (ul * sx + vl * sy);
            theta[idx] = th_rim_lbc[r_idx];
            p_prime[idx] = pp_rim_lbc[r_idx];
            qv[idx] = qv_rim_lbc[r_idx];
        }
        return;
    }

    // Physical domain: dx-scaled timestep-invariant Davies exponential relaxation
    // halo_only == 2 (post-PBL boundary guard): pin ONLY d=0 Dirichlet perimeter (w_raw >= 0.999) without
    // double-damping the interior Davies sponge zone.
    float w_raw = bdy_weights[j * NX + i];
    if (w_raw <= 0.0f) return;
    if (halo_only == 2 && w_raw < 0.999f) return;
    float tau_bdy = fminf(fmaxf(180.0f * (dx / 2000.0f), 18.0f), 180.0f);
    float weight = (w_raw >= 0.999f) ? 1.0f : (1.0f - expf(-w_raw * fmaxf(dt_step, 0.25f) / tau_bdy));

    for (int k = 0; k < NZ; ++k) {
        int k_off = k * TOTAL_2D;
        int idx = k_off + col_2d;
        int r_idx = k * n_rim + rim_id;
        float u_old = u[idx];
        float v_old = v[idx];
        float u_new = (1.0f - weight) * u_old + weight * u_rim_lbc[r_idx];
        float v_new = (1.0f - weight) * v_old + weight * v_rim_lbc[r_idx];
        float sx = (z_3d_w[k_off + col_xp] - z_3d_w[k_off + col_xm]) * inv_dx_s;
        float sy = (z_3d_w[k_off + col_yp] - z_3d_w[k_off + col_ym]) * inv_dy_s;
        float w_taper = expf(-fmaxf(z_3d_w[idx] - z_sfc_col, 0.0f) / 500.0f);
        float w_tgt_old = w_taper * (u_old * sx + v_old * sy);
        float w_tgt_new = w_taper * (u_new * sx + v_new * sy);
        float w_anom = (1.0f - weight) * (w[idx] - w_tgt_old);
        u[idx] = u_new;
        v[idx] = v_new;
        w[idx] = w_anom + w_tgt_new;
        theta[idx] = (1.0f - weight) * theta[idx] + weight * th_rim_lbc[r_idx];
        p_prime[idx] = (1.0f - weight) * p_prime[idx] + weight * pp_rim_lbc[r_idx];
        qv[idx] = (1.0f - weight) * qv[idx] + weight * qv_rim_lbc[r_idx];
    }
}

/**
 * Kernel: kernel_compute_cfl_2d
 * Computes per-column maximum horizontal and terrain-relative vertical advective
 * CFL rates [1/s] matching kernel_slow_tendencies (uses coordinate-relative w_rel
 * so steep Alpine slope transport u*sx does not falsely trigger vertical CFL limits).
 */
__global__ void kernel_compute_cfl_2d(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ msft,
    float* __restrict__ cfl_h_rate_2d,
    float* __restrict__ cfl_v_rate_2d,
    float* __restrict__ cfl_3d_rate_2d,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        cfl_h_rate_2d[col_2d] = 0.0f;
        cfl_v_rate_2d[col_2d] = 0.0f;
        if (cfl_3d_rate_2d != nullptr) cfl_3d_rate_2d[col_2d] = 0.0f;
        return;
    }

    float m = msft[col_2d];
    float inv_dx = m / dx;
    float inv_dy = m / dy;
    float inv_2dx = 0.5f * inv_dx;
    float inv_2dy = 0.5f * inv_dy;

    float max_ch = 0.0f;
    float max_cv = 0.0f;
    float max_c3d = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float u_val = u[idx];
        float v_val = v[idx];
        float ch = fabsf(u_val) * inv_dx + fabsf(v_val) * inv_dy;
        if (ch > max_ch) max_ch = ch;

        float cv = 0.0f;
        if (k == 0) {
            int idx_p1 = TOTAL_2D + col_2d;
            float sx1 = (z_3d_w[idx3D(1, i + 1, j)] - z_3d_w[idx3D(1, i - 1, j)]) * inv_2dx;
            float sy1 = (z_3d_w[idx3D(1, i, j + 1)] - z_3d_w[idx3D(1, i, j - 1)]) * inv_2dy;
            float w_rel_1 = w[idx_p1] - (u[idx_p1] * sx1 + v[idx_p1] * sy1);
            if (w_rel_1 < 0.0f) {
                float dz_up = fmaxf(z_3d_w[idx_p1] - z_3d_w[idx], 5.0f);
                cv = (0.5f * fabsf(w_rel_1)) / dz_up;
            }
        } else if (k < NZ - 1) {
            float sx = (z_3d_w[idx3D(k, i + 1, j)] - z_3d_w[idx3D(k, i - 1, j)]) * inv_2dx;
            float sy = (z_3d_w[idx3D(k, i, j + 1)] - z_3d_w[idx3D(k, i, j - 1)]) * inv_2dy;
            float w_rel = w[idx] - (u_val * sx + v_val * sy);
            // Exact upwind vertical grid spacing (dz_dn for upward, dz_up for downward)
            float z_k = z_3d_w[idx];
            float dz_upw = (w_rel >= 0.0f)
                ? fmaxf(z_k - z_3d_w[(k - 1) * TOTAL_2D + col_2d], 5.0f)
                : fmaxf(z_3d_w[(k + 1) * TOTAL_2D + col_2d] - z_k, 5.0f);
            cv = fabsf(w_rel) / dz_upw;
        }
        if (cv > max_cv) max_cv = cv;
        float c3d = ch + cv;
        if (c3d > max_c3d) max_c3d = c3d;
    }

    cfl_h_rate_2d[col_2d] = max_ch;
    cfl_v_rate_2d[col_2d] = max_cv;
    if (cfl_3d_rate_2d != nullptr) cfl_3d_rate_2d[col_2d] = max_c3d;
}

__global__ void kernel_rk3_update_qv(
    float* __restrict__ qv,
    const float* __restrict__ qv0,
    const aux_t* __restrict__ rqv,
    float dt_stage
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        qv[idx] = fmaxf(qv0[idx] + dt_stage * ld_aux(rqv, idx), 0.0f);
    }
}

/**
 * Kernel: kernel_init_kinematic_w
 * Initializes vertical velocity w at t=0 in exact terrain-following kinematic equilibrium:
 *   w[k] = u[k]*(dz/dx) + v[k]*(dz/dy)  (so coordinate-relative w_rel = 0 everywhere at t=0).
 * Eliminates the step-1 terrain gravity-wave shock on steep 400 m LES hills that otherwise
 * triggers spurious short-lived pop-up convective cells in unstable afternoon boundary layers.
 */
__global__ void kernel_init_kinematic_w(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ msft,
    float* __restrict__ w,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) w[k * TOTAL_2D + col_2d] = 0.0f;
        return;
    }

    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);

    for (int k = 0; k < NZ - 1; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float sx = (z_3d_w[idx3D(k, i + 1, j)] - z_3d_w[idx3D(k, i - 1, j)]) * inv_2dx;
        float sy = (z_3d_w[idx3D(k, i, j + 1)] - z_3d_w[idx3D(k, i, j - 1)]) * inv_2dy;
        w[idx] = u[idx] * sx + v[idx] * sy;
    }
    w[(NZ - 1) * TOTAL_2D + col_2d] = 0.0f;
}

/**
 * Kernel: kernel_update_uh_vort_max
 * Accumulates running interval maxima of:
 *   1) 2-5 km AGL Updraft Helicity: UH_25 = integral_{2km}^{5km} max(w, 0) * max(zeta, 0) dz [m^2/s^2]
 *   2) 0-2 km AGL Low-Level Updraft Helicity: UH_02 = integral_{0}^{2km} max(w, 0) * max(zeta, 0) dz [m^2/s^2]
 *   3) 0-2 km AGL Updraft-Gated Cyclonic Vorticity: max(1e3 * max(zeta, 0)) where w_mid > 1.5 m/s [1e-3 s^-1]
 *      (Updraft gating strips out random PBL shear/terrain streaks so only rotating convective updrafts appear!)
 */
__global__ void kernel_update_uh_vort_max(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ msft,
    float* __restrict__ uh_max_2d,
    float* __restrict__ uh02_max_2d,
    float* __restrict__ vort_max_2d,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i <= 0 || i >= NX - 1 || j <= 0 || j >= NY - 1) return;

    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);
    float z_sfc = z_3d_w[col_2d];

    float uh25_acc = 0.0f;
    float uh02_acc = 0.0f;
    float vort_lo_max = 0.0f;

    for (int k = 0; k < NZ - 1; ++k) {
        float z0 = z_3d_w[k * TOTAL_2D + col_2d] - z_sfc;
        float z1 = z_3d_w[(k + 1) * TOTAL_2D + col_2d] - z_sfc;
        if (z0 > 5200.0f) break;

        float w_mid = 0.5f * (w[k * TOTAL_2D + col_2d] + w[(k + 1) * TOTAL_2D + col_2d]);
        if (w_mid <= 0.0f) continue;

        float dv_dx = (v[idx3D(k, i + 1, j)] - v[idx3D(k, i - 1, j)]) * inv_2dx;
        float du_dy = (u[idx3D(k, i, j + 1)] - u[idx3D(k, i, j - 1)]) * inv_2dy;
        float zeta = dv_dx - du_dy;
        if (zeta <= 0.0f) continue;

        // 0-2 km AGL low-level UH + updraft-gated cyclonic vorticity (w_mid > 1.5 m/s kills PBL shear noise!)
        float ov02_hi = fminf(z1, 2000.0f);
        if (ov02_hi > z0) {
            uh02_acc += w_mid * zeta * (ov02_hi - z0);
            if (w_mid > 1.5f) {
                float v_ms = zeta * 1000.0f;
                if (v_ms > vort_lo_max) vort_lo_max = v_ms;
            }
        }

        // Exact overlap of layer [z0, z1] with [2000, 5000] m AGL for 2-5 km Updraft Helicity
        float ov25_lo = fmaxf(z0, 2000.0f);
        float ov25_hi = fminf(z1, 5000.0f);
        if (ov25_hi > ov25_lo) {
            uh25_acc += w_mid * zeta * (ov25_hi - ov25_lo);
        }
    }

    if (uh25_acc > uh_max_2d[col_2d]) uh_max_2d[col_2d] = uh25_acc;
    if (uh02_acc > uh02_max_2d[col_2d]) uh02_max_2d[col_2d] = uh02_acc;
    if (vort_lo_max > vort_max_2d[col_2d]) vort_max_2d[col_2d] = vort_lo_max;
}

// ==============================================================================
// R3: 3D FULL-WARP COALESCED DYCORE KERNELS & FUSED BASE SAVE (BIT-EXACT)
// ==============================================================================

__global__ void kernel_save_rk3_base_3d(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ theta,
    const float* __restrict__ p_prime,
    const float* __restrict__ qv,
    float* __restrict__ u0,
    float* __restrict__ v0,
    float* __restrict__ w0,
    float* __restrict__ th0,
    float* __restrict__ p0,
    float* __restrict__ p_eff,
    float* __restrict__ qv0
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int idx = k * TOTAL_2D + tj * NX_STRIDE + ti;
    float pv = p_prime[idx];
    u0[idx]  = u[idx];
    v0[idx]  = v[idx];
    w0[idx]  = w[idx];
    th0[idx] = theta[idx];
    p0[idx]  = pv;
    qv0[idx] = qv[idx];

    // Only halo cells of p_eff need pre-populating; interior cells are overwritten by k_hevi_wp(sub=0)
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        p_eff[idx] = pv;
    }
}

__global__ void kernel_slow_tendencies_3d(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ f_coriolis,
    const float* __restrict__ msft,
    const float* __restrict__ z_ref_w,
    const float* __restrict__ u_top_lbc,
    const float* __restrict__ v_top_lbc,
    aux_t* __restrict__ ru,
    float* __restrict__ rv,
    aux_t* __restrict__ rw,
    aux_t* __restrict__ rtheta,
    aux_t* __restrict__ rqv,
    float* __restrict__ rp,
    const aux_t* __restrict__ rth_phys,
    float dx,
    float dy,
    float hypervis_coeff
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int idx = k * TOTAL_2D + col_2d;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        st_aux(ru, idx, 0.0f);
        rv[idx] = 0.0f;
        st_aux(rw, idx, 0.0f);
        st_aux(rtheta, idx, 0.0f);
        st_aux(rqv, idx, 0.0f);
        if (rp != nullptr) rp[idx] = 0.0f;
        return;
    }

    float fc = f_coriolis[col_2d];
    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);
    float inv_60dx = m / (60.0f * dx);
    float inv_60dy = m / (60.0f * dy);
    float dm_dx = (msft[tj * NX_STRIDE + (ti + 1)] - msft[tj * NX_STRIDE + (ti - 1)]) / (2.0f * dx);
    float dm_dy = (msft[(tj + 1) * NX_STRIDE + ti] - msft[(tj - 1) * NX_STRIDE + ti]) / (2.0f * dy);

    float u_val  = u[idx];
    float v_val  = v[idx];
    float w_val  = w[idx];
    float qv_val = qv[idx];

    float adv_u  = -(u_val * advect5_x(u,       k, i, j, u_val, inv_60dx) + v_val * advect5_y(u,       k, i, j, v_val, inv_60dy));
    float adv_v  = -(u_val * advect5_x(v,       k, i, j, u_val, inv_60dx) + v_val * advect5_y(v,       k, i, j, v_val, inv_60dy));
    float adv_w  = -(u_val * advect5_x(w,       k, i, j, u_val, inv_60dx) + v_val * advect5_y(w,       k, i, j, v_val, inv_60dy));
    float adv_th = -(u_val * advect5_posdef_x(theta,   k, i, j, u_val, inv_60dx) + v_val * advect5_posdef_y(theta,   k, i, j, v_val, inv_60dy));
    float adv_qv = -(u_val * advect5_posdef_x(qv, k, i, j, u_val, inv_60dx) + v_val * advect5_posdef_y(qv, k, i, j, v_val, inv_60dy));
    float adv_p  = -(u_val * advect5_x(p_prime, k, i, j, u_val, inv_60dx) + v_val * advect5_y(p_prime, k, i, j, v_val, inv_60dy));

    if (k == 0) {
        // Enable vertical advection at k = 0 for downdraft / cold-pool arrival (w_rel_mid = 0.5*w_rel[1] < 0)
        int idx_p1 = TOTAL_2D + col_2d;
        float sx_p1 = (z_3d_w[idx3D(1, i + 1, j)] - z_3d_w[idx3D(1, i - 1, j)]) * inv_2dx;
        float sy_p1 = (z_3d_w[idx3D(1, i, j + 1)] - z_3d_w[idx3D(1, i, j - 1)]) * inv_2dy;
        float w_rel_1 = w[idx_p1] - (u[idx_p1] * sx_p1 + v[idx_p1] * sy_p1);
        float w_rel_mid0 = 0.5f * w_rel_1;
        if (w_rel_mid0 < 0.0f) {
            float inv_dz0 = 1.0f / fmaxf(z_3d_w[idx_p1] - z_3d_w[idx], 5.0f);
            adv_u  -= w_rel_mid0 * (u[idx_p1] - u_val) * inv_dz0;
            adv_v  -= w_rel_mid0 * (v[idx_p1] - v_val) * inv_dz0;
            adv_qv -= w_rel_mid0 * (qv[idx_p1] - qv_val) * inv_dz0;
            adv_p  -= w_rel_mid0 * (p_prime[idx_p1] - p_prime[idx]) * inv_dz0;
        }
    } else if (k < NZ - 1) {
        float sx_k = (z_3d_w[idx3D(k, i + 1, j)] - z_3d_w[idx3D(k, i - 1, j)]) * inv_2dx;
        float sy_k = (z_3d_w[idx3D(k, i, j + 1)] - z_3d_w[idx3D(k, i, j - 1)]) * inv_2dy;
        float w_rel_k = w_val - (u_val * sx_k + v_val * sy_k);

        float w_rel_kp1 = 0.0f;
        if (k < NZ - 2) {
            int idx_p1_w = (k + 1) * TOTAL_2D + col_2d;
            float sx_p1 = (z_3d_w[idx3D(k + 1, i + 1, j)] - z_3d_w[idx3D(k + 1, i - 1, j)]) * inv_2dx;
            float sy_p1 = (z_3d_w[idx3D(k + 1, i, j + 1)] - z_3d_w[idx3D(k + 1, i, j - 1)]) * inv_2dy;
            w_rel_kp1 = w[idx_p1_w] - (u[idx_p1_w] * sx_p1 + v[idx_p1_w] * sy_p1);
        }

        float z_km1 = z_3d_w[(k - 1) * TOTAL_2D + col_2d];
        float z_k   = z_3d_w[idx];
        float z_kp1 = z_3d_w[(k + 1) * TOTAL_2D + col_2d];
        float dz_dn = fmaxf(z_k - z_km1, 5.0f);
        float dz_up = fmaxf(z_kp1 - z_k, 5.0f);
        float w_rel_mid = 0.5f * (w_rel_k + w_rel_kp1);
        int idx_m1 = (k - 1) * TOTAL_2D + col_2d;
        int idx_p1 = (k + 1) * TOTAL_2D + col_2d;

        float du_dz  = tvd_vert_grad(w_rel_mid, (u_val  - u[idx_m1])  / dz_dn, (u[idx_p1]  - u_val)  / dz_up);
        float dv_dz  = tvd_vert_grad(w_rel_mid, (v_val  - v[idx_m1])  / dz_dn, (v[idx_p1]  - v_val)  / dz_up);
        float dw_dz  = tvd_vert_grad(w_rel_k,   (w_val  - w[idx_m1])  / dz_dn, (w[idx_p1]  - w_val)  / dz_up);
        float dqv_dz = tvd_vert_grad(w_rel_mid, (qv_val - qv[idx_m1]) / dz_dn, (qv[idx_p1] - qv_val) / dz_up);
        float pc_val = p_prime[idx];
        float dp_dz  = tvd_vert_grad(w_rel_mid, (pc_val - p_prime[idx_m1]) / dz_dn, (p_prime[idx_p1] - pc_val) / dz_up);

        adv_u  -= w_rel_mid * du_dz;
        adv_v  -= w_rel_mid * dv_dz;
        adv_w  -= w_rel_k   * dw_dz;
        adv_qv -= w_rel_mid * dqv_dz;
        adv_p  -= w_rel_mid * dp_dz;
    }

    float fc_eff = fc - (v_val * dm_dx - u_val * dm_dy);
    float coriolis_u = fc_eff * v_val;
    float coriolis_v = -fc_eff * u_val;

    float scalar_hv_th = 0.50f * hypervis_coeff;
    float scalar_hv_qv = 0.25f * hypervis_coeff;
    float diff_u  = -hypervis_coeff * hypervis4_3d(u, k, i, j);
    float diff_v  = -hypervis_coeff * hypervis4_3d(v, k, i, j);
    float diff_w  = -hypervis_coeff * hypervis4_3d(w, k, i, j);
    float diff_th = -scalar_hv_th   * hypervis4_z_3d(theta, theta_base, z_3d_w, k, i, j);
    float diff_qv = -scalar_hv_qv   * hypervis4_z_3d(qv,    nullptr,    z_3d_w, k, i, j);

    if (k >= NZ - TOP_SPONGE_LEVELS) {
        int top_idx = (k - (NZ - TOP_SPONGE_LEVELS)) * TOTAL_2D + col_2d;
        float sponge_frac = (float)(k - (NZ - TOP_SPONGE_LEVELS)) / (float)TOP_SPONGE_LEVELS;
        float nu_rayleigh = 0.005f * sponge_frac * sponge_frac;
        diff_u -= nu_rayleigh * (u_val - u_top_lbc[top_idx]);
        diff_v -= nu_rayleigh * (v_val - v_top_lbc[top_idx]);
    }

    float rth_p = (rth_phys != nullptr) ? ld_aux(rth_phys, idx) : 0.0f;
    st_aux(ru, idx, adv_u + coriolis_u + diff_u);
    rv[idx] = adv_v + coriolis_v + diff_v;
    st_aux(rw, idx, adv_w + diff_w);
    st_aux(rtheta, idx, adv_th + diff_th + rth_p);
    st_aux(rqv, idx, adv_qv + diff_qv);
    if (rp != nullptr) rp[idx] = adv_p;
}

__global__ void kernel_hevi_acoustic_uv_3d(
    const float* u_in,                    // [NZ, TOTAL_2D] (may alias u)
    const float* v_in,                    // [NZ, TOTAL_2D] (may alias v)
    float* u,                             // [NZ, TOTAL_2D]
    float* v,                             // [NZ, TOTAL_2D]
    const float* __restrict__ p_prime,
    const float* __restrict__ p_eff,
    const float* __restrict__ p_base,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ msft,
    const aux_t* __restrict__ ru,
    const float* __restrict__ rv,
    float dtau,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    int idx = k * TOTAL_2D + col_2d;

    float m = msft[col_2d];
    float inv_2dx = m / (2.0f * dx);
    float inv_2dy = m / (2.0f * dy);
    const float* p_pgf = (p_eff != nullptr) ? p_eff : p_prime;

    float p0 = p_base[idx];
    float th0 = theta_base[idx];
    if (p0 <= 0.0f) p0 = 100000.0f;
    if (th0 <= 0.0f) th0 = 300.0f;

    float p_tot = fmaxf(p0 + p_pgf[idx], 1000.0f);
    float t_act = fmaxf(theta[idx], 150.0f) * expf(KAPPA * logf(p_tot * (1.0f / P_REF)));
    float qv_k = fmaxf(qv[idx], 0.0f);
    float tv_loc = t_act * (1.0f + 0.608f * qv_k);
    float rho_act = p_tot / (RD * tv_loc);
    float inv_rho = 1.0f / rho_act;

    float z0 = z_3d_w[idx];
    float p_xp1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti + 1, tj, k, z0, tv_loc);
    float p_xm1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti - 1, tj, k, z0, tv_loc);
    float p_yp1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti, tj + 1, k, z0, tv_loc);
    float p_ym1 = eval_pprime_at_z(p_pgf, p_base, theta, qv, theta_base, z_3d_w, ti, tj - 1, k, z0, tv_loc);

    float dp_dx = (p_xp1 - p_xm1) * inv_2dx;
    float dp_dy = (p_yp1 - p_ym1) * inv_2dy;

    u[idx] = u_in[idx] + dtau * (-inv_rho * dp_dx + ld_aux(ru, idx));
    v[idx] = v_in[idx] + dtau * (-inv_rho * dp_dy + rv[idx]);
}

__global__ void kernel_filter_pprime_2dx_3d(
    const float* __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    float* __restrict__ p_out,
    float eps_p4
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_2d = tj * NX_STRIDE + ti;
    int idx = k * TOTAL_2D + col_2d;

    float pc = p_prime[idx];
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        p_out[idx] = pc;
        return;
    }

    float z0 = z_3d_w[idx];
    float px_m2, px_m1, px_p1, px_p2;
    float d4x = 0.0f;
    if (sample_col_at_z(p_prime, z_3d_w, ti - 2, tj, k, z0, &px_m2) &&
        sample_col_at_z(p_prime, z_3d_w, ti - 1, tj, k, z0, &px_m1) &&
        sample_col_at_z(p_prime, z_3d_w, ti + 1, tj, k, z0, &px_p1) &&
        sample_col_at_z(p_prime, z_3d_w, ti + 2, tj, k, z0, &px_p2)) {
        d4x = px_m2 - 4.0f * px_m1 + 6.0f * pc - 4.0f * px_p1 + px_p2;
    }

    float py_m2, py_m1, py_p1, py_p2;
    float d4y = 0.0f;
    if (sample_col_at_z(p_prime, z_3d_w, ti, tj - 2, k, z0, &py_m2) &&
        sample_col_at_z(p_prime, z_3d_w, ti, tj - 1, k, z0, &py_m1) &&
        sample_col_at_z(p_prime, z_3d_w, ti, tj + 1, k, z0, &py_p1) &&
        sample_col_at_z(p_prime, z_3d_w, ti, tj + 2, k, z0, &py_p2)) {
        d4y = py_m2 - 4.0f * py_m1 + 6.0f * pc - 4.0f * py_p1 + py_p2;
    }

    p_out[idx] = pc - eps_p4 * (d4x + d4y);
}

__global__ void kernel_rk3_update_qv_1d(
    float* __restrict__ qv,
    const float* __restrict__ qv0,
    const aux_t* __restrict__ rqv,
    float dt_stage,
    int total_3d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_3d) {
        qv[idx] = fmaxf(qv0[idx] + dt_stage * ld_aux(rqv, idx), 0.0f);
    }
}

// ==============================================================================
// R4: FUSED BACKWARD-PASS float4 LOCAL-MEMORY k_hevi_wp (BIT-EXACT)
// ==============================================================================
// Eliminates th_arr[NZ] and p_adv[NZ] local arrays, packs (c_prime, d_prime,
// p_star, w_star_old) into one 16-byte aligned float4[NZ] (1x V4 store/load per k),
// and fuses Step D (Thomas backward substitution) + Step E into a single pass.
__global__ void CZNM_LAUNCH_BOUNDS(128, 2) kernel_hevi_acoustic_wp_v2(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* w_in,
    const float* p_in,
    const float* th_in,
    float* w,
    float* p_prime,
    float* __restrict__ p_eff_out,
    float* theta,
    const float* __restrict__ moist_fac,
    const float* __restrict__ rho_base,
    const float* __restrict__ p_base,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ msft,
    const aux_t* __restrict__ rw,
    const aux_t* __restrict__ rtheta,
    const float* __restrict__ rp,
    float dtau,
    float dx,
    float dy,
    float beta_hevi,
    float gamma_div
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    int col_xp = tj * NX_STRIDE + (ti + 1);
    int col_xm = tj * NX_STRIDE + (ti - 1);
    int col_yp = (tj + 1) * NX_STRIDE + ti;
    int col_ym = (tj - 1) * NX_STRIDE + ti;

    float m = msft[col_2d];
    float inv_2dx = 0.5f * (m / dx);
    float inv_2dy = 0.5f * (m / dy);
    float inv_m_xp = 1.0f / fmaxf(msft[col_xp], 0.5f);
    float inv_m_xm = 1.0f / fmaxf(msft[col_xm], 0.5f);
    float inv_m_yp = 1.0f / fmaxf(msft[col_yp], 0.5f);
    float inv_m_ym = 1.0f / fmaxf(msft[col_ym], 0.5f);
    float m2_inv_2dx = (m * m) / (2.0f * dx);
    float m2_inv_2dy = (m * m) / (2.0f * dy);

    // Single vectorized float4[NZ] workspace: .x=c_prime, .y=d_prime, .z=p_star, .w=w_star_old
    float4 col_buf[NZ];

    const float one_minus_beta = 1.0f - beta_hevi;
    const float beta_sq = beta_hevi * beta_hevi;
    const float dtau_sq = dtau * dtau;
    const float inv_pref = 1.0f / P_REF;

    float z_c   = z_3d_w[col_2d];
    float z_xp  = z_3d_w[col_xp];
    float z_xm  = z_3d_w[col_xm];
    float z_yp  = z_3d_w[col_yp];
    float z_ym  = z_3d_w[col_ym];
    float dz_c_prev = 5.0f, dz_xp_prev = 5.0f, dz_xm_prev = 5.0f, dz_yp_prev = 5.0f, dz_ym_prev = 5.0f;

    float sx_k0 = (z_xp - z_xm) * inv_2dx;
    float sy_k0 = (z_yp - z_ym) * inv_2dy;
    float sx_top = 0.0f, sy_top = 0.0f;

    float w_k_val = w_in[col_2d];
    float w_star_k = 0.0f;

    float rho_b_prev = 1.0f;
    float rho_a_prev = 1.0f;
    float p0_prev    = 100000.0f;
    float pp_prev    = 0.0f;
    float gp_prev    = 0.0f;
    float z_prev     = z_c;
    float rth_prev   = 0.0f;
    float th_prev    = 300.0f;
    float p_star_prev = 0.0f;
    float ws_old_prev = 0.0f;
    float c_pr_prev  = 0.0f;
    float d_pr_prev  = 0.0f;
    float drho_top_km1 = 0.0f;
    float rho_b_top_km1 = 1.0f;
    float drho_top_last = 0.0f;
    float rho_b_top_last = 1.0f;

    // Fused Forward Pass (Steps A + B + C): k = 0 .. NZ - 1
    for (int k = 0; k < NZ; ++k) {
        int off_k = k * TOTAL_2D;
        int idx = off_k + col_2d;

        float z_c_n = z_c, z_xp_n = z_xp, z_xm_n = z_xm, z_yp_n = z_yp, z_ym_n = z_ym;
        float dz_k, dz_xp1, dz_xm1, dz_yp1, dz_ym1;
        float w_kp1_val = w_k_val;
        float w_star_kp1 = 0.0f;

        if (k < NZ - 1) {
            int off_kp1 = (k + 1) * TOTAL_2D;
            z_c_n  = z_3d_w[off_kp1 + col_2d];
            z_xp_n = z_3d_w[off_kp1 + col_xp];
            z_xm_n = z_3d_w[off_kp1 + col_xm];
            z_yp_n = z_3d_w[off_kp1 + col_yp];
            z_ym_n = z_3d_w[off_kp1 + col_ym];
            dz_k   = fmaxf(z_c_n  - z_c,  5.0f);
            dz_xp1 = fmaxf(z_xp_n - z_xp, 5.0f);
            dz_xm1 = fmaxf(z_xm_n - z_xm, 5.0f);
            dz_yp1 = fmaxf(z_yp_n - z_yp, 5.0f);
            dz_ym1 = fmaxf(z_ym_n - z_ym, 5.0f);
            dz_c_prev = dz_k; dz_xp_prev = dz_xp1; dz_xm_prev = dz_xm1; dz_yp_prev = dz_yp1; dz_ym_prev = dz_ym1;

            int idx_kp1 = off_kp1 + col_2d;
            w_kp1_val = w_in[idx_kp1];
            if (k < NZ - 2) {
                float sx_kp1 = (z_xp_n - z_xm_n) * inv_2dx;
                float sy_kp1 = (z_yp_n - z_ym_n) * inv_2dy;
                w_star_kp1 = w_kp1_val - (u[idx_kp1] * sx_kp1 + v[idx_kp1] * sy_kp1);
            } else {
                sx_top = (z_xp_n - z_xm_n) * inv_2dx;
                sy_top = (z_yp_n - z_ym_n) * inv_2dy;
            }
        } else {
            dz_k = dz_c_prev; dz_xp1 = dz_xp_prev; dz_xm1 = dz_xm_prev; dz_yp1 = dz_yp_prev; dz_ym1 = dz_ym_prev;
        }

        float p0 = fmaxf(p_base[idx], 1000.0f);
        float rho_bar = rho_base[idx];
        float pc = p_in[idx];
        float p_tot = fmaxf(p0 + pc, 1000.0f);
        float rho_cs2 = 1.4f * p_tot;
        float th_k = fmaxf(th_in[idx], 150.0f);
        float t_act = th_k * expf(KAPPA * logf(p_tot * inv_pref));
        float rho_act = (p_tot / t_act) * moist_fac[idx];

        float du_dx = (dz_xp1 * u[off_k + col_xp] * inv_m_xp - dz_xm1 * u[off_k + col_xm] * inv_m_xm) * m2_inv_2dx / dz_k;
        float dv_dy = (dz_yp1 * v[off_k + col_yp] * inv_m_yp - dz_ym1 * v[off_k + col_ym] * inv_m_ym) * m2_inv_2dy / dz_k;
        float dh = du_dx + dv_dy;

        // Dual-mesh vertical acoustic cell spacing dz_p = 0.5*(z[k+1]-z[k-1]) (eliminates +7.3% acoustic bias!)
        float dz_p = (k > 0 && k < NZ - 1) ? fmaxf(0.5f * (z_c_n - z_prev), 5.0f) : dz_k;
        float gp_k = (dtau * rho_cs2) / dz_p;
        float adv_p = (rp != nullptr) ? rp[idx] : 0.0f;
        float p_adv_k = pc + dtau * adv_p;
        float w_phys_mid = (k < NZ - 1) ? (0.5f * (w_k_val + w_kp1_val)) : w_k_val;
        float p_star_k = p_adv_k + dtau * (rho_bar * GRAV * w_phys_mid - rho_cs2 * dh)
                       - one_minus_beta * gp_k * (w_star_kp1 - w_star_k);

        float rth_k = ld_aux(rtheta, idx);

        float c_out = 0.0f;
        float d_out = 0.0f;
        if (k >= 1 && k <= NZ - 2) {
            float dz_w = fmaxf(z_c - z_prev, 5.0f);
            float rho_b_mid = 0.5f * (rho_bar + rho_b_prev);
            float rho_a_mid = fmaxf(0.5f * (rho_act + rho_a_prev), 0.01f);
            float gw = dtau / (rho_a_mid * dz_w);

            float drho_mid = rho_b_mid - rho_a_mid;
            float dp_base_k = p0 - p0_prev;
            float hyd_base_corr = -((dp_base_k + rho_b_mid * GRAV * dz_w) / (rho_a_mid * dz_w));
            float buoyancy = GRAV * (drho_mid / rho_a_mid) + hyd_base_corr;

            float th_mid = 0.5f * (th_k + th_prev);
            float n2_k = GRAV * fmaxf((th_k - th_prev) / dz_w, 0.0f) / fmaxf(th_mid, 150.0f);
            float rth_mid = 0.5f * (rth_k + rth_prev);

            float nu_w_rayleigh = 0.0f;
            if (k >= NZ - TOP_SPONGE_LEVELS) {
                float sponge_frac = (float)(k - (NZ - TOP_SPONGE_LEVELS)) / (float)TOP_SPONGE_LEVELS;
                nu_w_rayleigh = 0.25f * sponge_frac * sponge_frac;
            }

            float ws_lap_old = 0.25f * ws_old_prev + 0.50f * w_star_k + 0.25f * w_star_kp1;
            float n2_imp_025 = 0.25f * beta_sq * dtau_sq * n2_k;

            float dp_explicit = pc - pp_prev;
            float w_star_tilde = w_star_k + dtau * (buoyancy + ld_aux(rw, idx)) - one_minus_beta * gw * dp_explicit
                               + beta_hevi * dtau_sq * (GRAV / fmaxf(th_mid, 150.0f)) * rth_mid
                               - beta_hevi * one_minus_beta * dtau_sq * n2_k * ws_lap_old;

            float ak = (k == 1) ? 0.0f : (-gw * gp_prev * beta_sq + n2_imp_025);
            float ck = (k == NZ - 2) ? 0.0f : (-gw * gp_k * beta_sq + n2_imp_025);
            float bk = 1.0f + gw * (gp_k + gp_prev) * beta_sq + 2.0f * n2_imp_025 + dtau * nu_w_rayleigh;
            float dk = w_star_tilde - beta_hevi * gw * (p_star_k - p_star_prev);

            if (k == 1) {
                float inv_b = 1.0f / bk;
                c_pr_prev = ck * inv_b;
                d_pr_prev = dk * inv_b;
            } else {
                float inv_den = 1.0f / (bk - ak * c_pr_prev);
                c_pr_prev = ck * inv_den;
                d_pr_prev = (dk - ak * d_pr_prev) * inv_den;
            }
            c_out = c_pr_prev;
            d_out = d_pr_prev;
        }

        // Single vectorized 128-bit local store
        col_buf[k] = make_float4(c_out, d_out, p_star_k, w_star_k);

        if (k == NZ - 2) {
            drho_top_km1 = rho_bar - rho_act;
            rho_b_top_km1 = rho_bar;
        } else if (k == NZ - 1) {
            drho_top_last = rho_bar - rho_act;
            rho_b_top_last = rho_bar;
        }

        rho_b_prev  = rho_bar;
        rho_a_prev  = rho_act;
        p0_prev     = p0;
        pp_prev     = pc;
        gp_prev     = gp_k;
        z_prev      = z_c;
        rth_prev    = rth_k;
        th_prev     = th_k;
        p_star_prev = p_star_k;
        ws_old_prev = w_star_k;
        z_c = z_c_n; z_xp = z_xp_n; z_xm = z_xm_n; z_yp = z_yp_n; z_ym = z_ym_n;
        w_k_val = w_kp1_val;
        w_star_k = w_star_kp1;
    }

    // Fused Steps D + E: single backward pass k = NZ - 2 .. 0 (handles k = NZ - 1 right after k = NZ - 2)
    int idx_top = (NZ - 1) * TOTAL_2D + col_2d;
    float z_e_next = z_3d_w[idx_top];
    float z_e_curr = z_3d_w[(NZ - 2) * TOTAL_2D + col_2d];
    float th_e_next = fmaxf(th_in[idx_top], 150.0f);
    float th_e_curr = fmaxf(th_in[(NZ - 2) * TOTAL_2D + col_2d], 150.0f);
    float ws_kp1 = 0.0f;
    float ws_old_kp1 = 0.0f; // w_star_old[NZ - 1] == 0
    float w_in_kp1 = w_in[idx_top];

    for (int k = NZ - 2; k >= 0; --k) {
        int idx = k * TOTAL_2D + col_2d;
        float4 cb = col_buf[k]; // Single vectorized 128-bit local load

        float ws_k = (k == 0) ? 0.0f : ((k == NZ - 2) ? cb.y : (cb.y - cb.x * ws_kp1));
        float z_e_prev  = (k > 0) ? z_3d_w[(k - 1) * TOTAL_2D + col_2d] : z_e_curr;
        float th_e_prev = (k > 0) ? fmaxf(th_in[(k - 1) * TOTAL_2D + col_2d], 150.0f) : th_e_curr;

        float dz_e = fmaxf(z_e_next - z_e_curr, 5.0f);
        float dz_p_e = (k > 0) ? fmaxf(0.5f * (z_e_next - z_e_prev), 5.0f) : dz_e;
        float p0_e = fmaxf(p_base[idx], 1000.0f);
        float pc_e = p_in[idx];
        float p_tot_e = fmaxf(p0_e + pc_e, 1000.0f);
        float gp_e = (dtau * 1.4f * p_tot_e) / dz_p_e;
        float p_new = cb.z - beta_hevi * gp_e * (ws_kp1 - ws_k);

        // Emit k = NZ - 1 as soon as p_new[NZ - 2] is ready (zero extra loop!)
        if (k == NZ - 2) {
            float dz_top = fmaxf(z_e_next - z_e_curr, 5.0f);
            float drho_top = 0.5f * (drho_top_last + drho_top_km1);
            float rho_mid_top = 0.5f * (rho_b_top_last + rho_b_top_km1);
            float dp_base_top = p_base[idx_top] - p_base[idx];
            float hyd_corr_top = -(dp_base_top + rho_mid_top * GRAV * dz_top);
            float p_new_top = p_new + GRAV * dz_top * drho_top + hyd_corr_top;

            theta[idx_top] = fmaxf(th_e_next + dtau * ld_aux(rtheta, idx_top), 150.0f);
            w[idx_top] = u[idx_top] * sx_top + v[idx_top] * sy_top;
            p_prime[idx_top] = p_new_top;
            if (p_eff_out != nullptr) {
                p_eff_out[idx_top] = p_new_top;
            }
        }

        float dth_vert = 0.0f;
        if (k == 0) {
            // Enable k=0 downward vertical advection of theta (convective cold-pool arrival at surface!)
            float ws_avg0 = 0.5f * (beta_hevi * ws_kp1 + one_minus_beta * ws_old_kp1);
            if (ws_avg0 < 0.0f) {
                dth_vert = -ws_avg0 * ((th_e_next - th_e_curr) / dz_e);
            }
        } else {
            float dz_dn = fmaxf(z_e_curr - z_e_prev, 5.0f);
            float dz_up = dz_e;
            float ws_avg = 0.5f * (beta_hevi * (ws_k + ws_kp1) + one_minus_beta * (cb.w + ws_old_kp1));
            float dth_dn = (th_e_curr - th_e_prev) / dz_dn;
            float dth_up = (th_e_next - th_e_curr) / dz_up;
            float dth_dz_eff = tvd_vert_grad(ws_avg, dth_dn, dth_up);
            dth_vert = -ws_avg * dth_dz_eff;
        }
        theta[idx] = fmaxf(th_e_curr + dtau * (ld_aux(rtheta, idx) + dth_vert), 150.0f);

        float w_in_curr = w_in[idx];
        float w_phys = (k == 0) ? (u[idx] * sx_k0 + v[idx] * sy_k0) : (ws_k + (w_in_curr - cb.w));
        w[idx] = w_phys;
        p_prime[idx] = p_new;
        if (p_eff_out != nullptr) {
            float adv_p_e = (rp != nullptr) ? rp[idx] : 0.0f;
            // Subtract hydrostatic rho_bar*g*w term so p_eff damps PURE 3D acoustic divergence (zero slope bias!)
            float dp_hydro_w = dtau * rho_base[idx] * GRAV * (0.5f * (w_in_curr + w_in_kp1));
            float dp_ac = p_new - (pc_e + dtau * adv_p_e + dp_hydro_w);
            p_eff_out[idx] = p_new + gamma_div * dp_ac;
        }

        w_in_kp1 = w_in_curr;
        ws_kp1 = ws_k;
        ws_old_kp1 = cb.w;
        z_e_next = z_e_curr;
        z_e_curr = z_e_prev;
        th_e_next = th_e_curr;
        th_e_curr = th_e_prev;
    }
}

/**
 * Kernel: kernel_diabatic_pressure_response_1d
 * Applies the exact compressible Euler isochoric pressure response after microphysics latent heating:
 *   dp' = gamma * p_tot * (dtheta / theta_old + 0.608 * dqv / (1 + 0.608 * qv_old))
 * Preserves exact air density rho_act across mp.step() (drho == 0) and eliminates post-microphysics
 * acoustic shocks in deep convective updrafts. Zero extra 3D VRAM (reuses idle d_th0, d_qv0).
 */
__global__ void kernel_diabatic_pressure_response_1d(
    float*       __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta_new,
    const float* __restrict__ theta_old,
    const float* __restrict__ qv_new,
    const float* __restrict__ qv_old,
    const float* __restrict__ bdy_weights,
    int total_3d
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_3d) return;

    int col_2d = idx % TOTAL_2D;
    int tj = col_2d / NX_STRIDE;
    int ti = col_2d - tj * NX_STRIDE;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) return;
    if (bdy_weights != nullptr && bdy_weights[j * NX + i] >= 0.999f) return;

    float th0 = fmaxf(theta_old[idx], 150.0f);
    float dth = theta_new[idx] - th0;
    float qv0 = fmaxf(qv_old[idx], 0.0f);
    float dqv = fmaxf(qv_new[idx], 0.0f) - qv0;
    float frac = (dth / th0) + (0.608f * dqv) / (1.0f + 0.608f * qv0);
    if (fabsf(frac) < 1.0e-7f) return;

    float p_tot = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
    float dp = fminf(fmaxf(1.4f * p_tot * frac, -0.05f * p_tot), 0.05f * p_tot);
    p_prime[idx] += dp;
}

} // extern "C"
