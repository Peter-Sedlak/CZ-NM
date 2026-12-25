// src/da/var3d_kernels.cu - CUDA Kernels for Matrix-Free GPU 3DVar
// Implements:
//   1. Strictly symmetric, terrain-aware 2D strided diffusion step (self-adjoint C_h^{1/2})
//   2. Column-wise symmetric vertical correlation matrix multiply (C_v^{1/2})
//   3. Observation forward operator H (3D bilinear + log-P) and exact atomicAdd adjoint H^T
//   4. Control-to-physics increment application (dT -> dtheta, dRH -> dqv) & hydrostatic p' balance

#include "common.cuh"

extern "C" {

/**
 * Self-adjoint 2D terrain-aware symmetric diffusion step at grid stride `stride`:
 *   out = in + sum_{nb} w(c, nb) * (in[nb] - in[c])
 * where edge weight w(c, nb) = kappa * exp(-(zs[nb] - zs[c])^2 / hz_sq) is identical
 * in both directions (w_pq == w_qp) and 0 across physical domain walls.
 * Strict symmetry (S == S^T) guarantees exact adjointness in CG.
 */
__global__ void kernel_var3d_diffusion_step_3d(
    const float* __restrict__ field_in,   // [NZ_EFF, TOTAL_2D]
    float* __restrict__ field_out,        // [NZ_EFF, TOTAL_2D]
    const float* __restrict__ zs,         // [TOTAL_2D]
    int nz_eff,
    int stride,
    float kappa,
    float inv_hz_sq
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col_c = tj * NX_STRIDE + ti;

    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < nz_eff; ++k) {
            field_out[k * TOTAL_2D + col_c] = 0.0f;
        }
        return;
    }

    float zc = zs[col_c];

    int im = i - stride, ip = i + stride;
    int jm = j - stride, jp = j + stride;

    int col_xm = tj * NX_STRIDE + (ti - stride);
    int col_xp = tj * NX_STRIDE + (ti + stride);
    int col_ym = (tj - stride) * NX_STRIDE + ti;
    int col_yp = (tj + stride) * NX_STRIDE + ti;

    float wxm = (im >= 0) ? kappa * expf(-(zs[col_xm] - zc) * (zs[col_xm] - zc) * inv_hz_sq) : 0.0f;
    float wxp = (ip < NX) ? kappa * expf(-(zs[col_xp] - zc) * (zs[col_xp] - zc) * inv_hz_sq) : 0.0f;
    float wym = (jm >= 0) ? kappa * expf(-(zs[col_ym] - zc) * (zs[col_ym] - zc) * inv_hz_sq) : 0.0f;
    float wyp = (jp < NY) ? kappa * expf(-(zs[col_yp] - zc) * (zs[col_yp] - zc) * inv_hz_sq) : 0.0f;

    for (int k = 0; k < nz_eff; ++k) {
        int off = k * TOTAL_2D;
        float c = field_in[off + col_c];
        float acc = c;
        if (wxm > 0.0f) acc += wxm * (field_in[off + col_xm] - c);
        if (wxp > 0.0f) acc += wxp * (field_in[off + col_xp] - c);
        if (wym > 0.0f) acc += wym * (field_in[off + col_ym] - c);
        if (wyp > 0.0f) acc += wyp * (field_in[off + col_yp] - c);
        field_out[off + col_c] = acc;
    }
}

/**
 * Symmetric vertical correlation square-root matrix multiply: out[k] = sum_m Cv_half[k, m] * in[m]
 * Applied identically in forward (Cv^{1/2}) and adjoint (Cv^{1/2,T} == Cv^{1/2}).
 */
__global__ void kernel_var3d_vertical_corr(
    const float* __restrict__ field_in,   // [NLAY, TOTAL_2D]
    float* __restrict__ field_out,        // [NLAY, TOTAL_2D]
    const float* __restrict__ cv_half,    // [NLAY * NLAY] symmetric
    int nlay
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col = tj * NX_STRIDE + ti;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < nlay; ++k) field_out[k * TOTAL_2D + col] = 0.0f;
        return;
    }

    float col_v[NZ];
    for (int m = 0; m < nlay; ++m) {
        col_v[m] = field_in[m * TOTAL_2D + col];
    }
    for (int k = 0; k < nlay; ++k) {
        const float* row = cv_half + k * nlay;
        float s = 0.0f;
        for (int m = 0; m < nlay; ++m) {
            s += row[m] * col_v[m];
        }
        field_out[k * TOTAL_2D + col] = s;
    }
}

/**
 * Precomputes vertical log-P bracketing (k0, fz) and evaluates background H(xb)
 * for every observation on GPU.
 * obs_type: 0=U, 1=V, 2=T, 3=RH, 4=PS
 */
__global__ void kernel_var3d_prep_obs(
    int n_obs,
    const int*   __restrict__ obs_type,
    const float* __restrict__ obs_x,      // [0..NX-1]
    const float* __restrict__ obs_y,      // [0..NY-1]
    const float* __restrict__ obs_p,      // <0 for surface, >0 for upper-air [Pa]
    const float* __restrict__ obs_elev,   // station elevation [m]
    const float* __restrict__ obs_val,
    const float* __restrict__ u_bg,
    const float* __restrict__ v_bg,
    const float* __restrict__ th_bg,
    const float* __restrict__ qv_bg,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ zs,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ t2m_offset,
    int*   __restrict__ out_i0,
    int*   __restrict__ out_j0,
    int*   __restrict__ out_k0,
    float* __restrict__ out_fx,
    float* __restrict__ out_fy,
    float* __restrict__ out_fz,
    float* __restrict__ out_innov
) {
    int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= n_obs) return;

    float x = fminf(fmaxf(obs_x[m], 0.0f), (float)(NX - 2) + 0.999f);
    float y = fminf(fmaxf(obs_y[m], 0.0f), (float)(NY - 2) + 0.999f);
    int i0 = (int)floorf(x);
    int j0 = (int)floorf(y);
    float fx = x - (float)i0;
    float fy = y - (float)j0;

    int ti0 = i0 + HALO;
    int tj0 = j0 + HALO;
    int c00 = tj0 * NX_STRIDE + ti0;
    int c10 = tj0 * NX_STRIDE + (ti0 + 1);
    int c01 = (tj0 + 1) * NX_STRIDE + ti0;
    int c11 = (tj0 + 1) * NX_STRIDE + (ti0 + 1);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    auto interp2d_at_k = [&](const float* f3d, int k) -> float {
        int off = k * TOTAL_2D;
        return w00 * f3d[off + c00] + w10 * f3d[off + c10] + w01 * f3d[off + c01] + w11 * f3d[off + c11];
    };

    float p_obs = obs_p[m];
    int k0 = 0;
    float fz = 0.0f;
    float p_sfc_mod = fmaxf(interp2d_at_k(p_base, 0) + interp2d_at_k(p_prime, 0), 100.0f);

    if (p_obs > 0.0f) {
        // DA13: Reject upper-air radiosonde levels >15 hPa underground relative to model terrain
        if (p_obs > p_sfc_mod + 1500.0f) {
            out_i0[m] = i0; out_j0[m] = j0; out_k0[m] = 0;
            out_fx[m] = fx; out_fy[m] = fy; out_fz[m] = 0.0f;
            out_innov[m] = nanf("");
            return;
        }
        float lpo = logf(p_obs);
        float lp_prev = logf(p_sfc_mod);
        if (lpo >= lp_prev) {
            k0 = 0;
            fz = 0.0f;
        } else {
            k0 = NZ - 3;
            fz = 1.0f;
            for (int k = 0; k < NZ - 2; ++k) {
                float lp_next = logf(fmaxf(interp2d_at_k(p_base, k + 1) + interp2d_at_k(p_prime, k + 1), 100.0f));
                if (lpo <= lp_prev && lpo >= lp_next) {
                    k0 = k;
                    fz = (lp_prev - lpo) / fmaxf(lp_prev - lp_next, 1.0e-5f);
                    fz = fminf(fmaxf(fz, 0.0f), 1.0f);
                    break;
                }
                lp_prev = lp_next;
            }
        }
    }

    auto interp3d = [&](const float* f3d) -> float {
        float v0 = interp2d_at_k(f3d, k0);
        if (fz <= 0.0f) return v0;
        float v1 = interp2d_at_k(f3d, k0 + 1);
        return (1.0f - fz) * v0 + fz * v1;
    };

    int tp = obs_type[m];
    float zs_mod = w00 * zs[c00] + w10 * zs[c10] + w01 * zs[c01] + w11 * zs[c11];
    float h_obs = obs_elev[m];
    float val_m = obs_val[m];
    float bg_val = 0.0f;

    // DA8: Surface elevation-mismatch QC & missing-elevation guard
    if (p_obs < 0.0f) {
        if (h_obs < -500.0f) {
            // Missing station elevation sentinel (-9999 m): reject PS; skip elevation adj for T
            if (tp == 4) {
                out_i0[m] = i0; out_j0[m] = j0; out_k0[m] = k0;
                out_fx[m] = fx; out_fy[m] = fy; out_fz[m] = fz;
                out_innov[m] = nanf("");
                return;
            }
            h_obs = zs_mod;
        } else {
            float dh_abs = fabsf(zs_mod - h_obs);
            float max_dh = (tp == 4) ? 500.0f : 600.0f;
            if (dh_abs > max_dh) {
                out_i0[m] = i0; out_j0[m] = j0; out_k0[m] = k0;
                out_fx[m] = fx; out_fy[m] = fy; out_fz[m] = fz;
                out_innov[m] = nanf("");
                return;
            }
        }
    }

    if (tp == 0) {
        bg_val = interp3d(u_bg);
    } else if (tp == 1) {
        bg_val = interp3d(v_bg);
    } else if (tp == 2) {
        float p_m = interp3d(p_base) + interp3d(p_prime);
        float th_m = interp3d(th_bg);
        bg_val = th_m * powf(fmaxf(p_m, 1000.0f) / P_REF, KAPPA);
        if (p_obs < 0.0f) {
            if (t2m_offset != nullptr) {
                // Phase 5: Compare station T2m against background T2m (T_k0 + delta_inv) to prevent
                // nocturnal surface-layer inversions from spuriously cooling mass-layer-0 (7-15 m AGL).
                bg_val += w00 * t2m_offset[c00] + w10 * t2m_offset[c10] + w01 * t2m_offset[c01] + w11 * t2m_offset[c11];
            }
            // Adjust surface station temperature to model terrain elevation
            val_m += 0.0065f * (h_obs - zs_mod);
        }
    } else if (tp == 3) {
        float p_m = fmaxf(interp3d(p_base) + interp3d(p_prime), 1000.0f);
        float t_m = interp3d(th_bg) * powf(p_m / P_REF, KAPPA);
        float qv_m = fmaxf(interp3d(qv_bg), 0.0f);
        float tc = fminf(fmaxf(t_m - 273.15f, -80.0f), 55.0f);
        float es = 611.2f * expf((17.67f * tc) / (tc + 243.5f));
        float qs = (0.622f * es) / fmaxf(p_m - 0.378f * es, 1000.0f);
        bg_val = fminf(fmaxf(qv_m / fmaxf(qs, 1.0e-9f), 0.0f), 1.05f);
    } else if (tp == 4) {
        bg_val = p_sfc_mod;
        // Phase 5: p_sfc_mod = p_base[0] + p_prime[0] lives at mass-layer-0 midpoint z_m0, NOT z_sfc.
        // Hypsometric reduction to exact z_m0 removes the systematic +0.9..+1.8 hPa surface pressure bias.
        float z_target = zs_mod;
        if (z_3d_w != nullptr) {
            z_target = 0.5f * (interp2d_at_k(z_3d_w, 0) + interp2d_at_k(z_3d_w, 1));
        }
        float t_0 = interp2d_at_k(th_bg, 0) * powf(fmaxf(bg_val, 10000.0f) / P_REF, KAPPA);
        float q_0 = fmaxf(interp2d_at_k(qv_bg, 0), 0.0f);
        float tv_0 = t_0 * (1.0f + 0.608f * q_0);
        float tv_mean = fmaxf(tv_0 + 0.5f * 0.0065f * (z_target - h_obs), 210.0f);
        val_m = val_m * expf(-GRAV * (z_target - h_obs) / (RD * tv_mean));
    }

    out_i0[m] = i0;
    out_j0[m] = j0;
    out_k0[m] = k0;
    out_fx[m] = fx;
    out_fy[m] = fy;
    out_fz[m] = fz;
    out_innov[m] = val_m - bg_val;
}

/**
 * Linearized forward observation operator H(dx): evaluates dx at each valid obs location.
 */
__global__ void kernel_var3d_obs_forward(
    int n_obs,
    const int*   __restrict__ obs_type,
    const int*   __restrict__ obs_i0,
    const int*   __restrict__ obs_j0,
    const int*   __restrict__ obs_k0,
    const float* __restrict__ obs_fx,
    const float* __restrict__ obs_fy,
    const float* __restrict__ obs_fz,
    const float* __restrict__ du,
    const float* __restrict__ dv,
    const float* __restrict__ dt,
    const float* __restrict__ drh,
    const float* __restrict__ dps,
    float* __restrict__ hx_out
) {
    int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= n_obs) return;

    int tp = obs_type[m];
    int i0 = obs_i0[m];
    int j0 = obs_j0[m];
    int k0 = obs_k0[m];
    float fx = obs_fx[m];
    float fy = obs_fy[m];
    float fz = obs_fz[m];

    int ti0 = i0 + HALO;
    int tj0 = j0 + HALO;
    int c00 = tj0 * NX_STRIDE + ti0;
    int c10 = tj0 * NX_STRIDE + (ti0 + 1);
    int c01 = (tj0 + 1) * NX_STRIDE + ti0;
    int c11 = (tj0 + 1) * NX_STRIDE + (ti0 + 1);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    if (tp == 4) {
        hx_out[m] = w00 * dps[c00] + w10 * dps[c10] + w01 * dps[c01] + w11 * dps[c11];
        return;
    }

    const float* src = (tp == 0) ? du : ((tp == 1) ? dv : ((tp == 2) ? dt : drh));
    int off0 = k0 * TOTAL_2D;
    float v0 = w00 * src[off0 + c00] + w10 * src[off0 + c10] + w01 * src[off0 + c01] + w11 * src[off0 + c11];
    if (fz <= 0.0f) {
        hx_out[m] = v0;
        return;
    }
    int off1 = (k0 + 1) * TOTAL_2D;
    float v1 = w00 * src[off1 + c00] + w10 * src[off1 + c10] + w01 * src[off1 + c01] + w11 * src[off1 + c11];
    hx_out[m] = (1.0f - fz) * v0 + fz * v1;
}

/**
 * Exact adjoint observation operator H^T(r): scatters weighted residuals onto dx grids.
 */
__global__ void kernel_var3d_obs_adjoint(
    int n_obs,
    const int*   __restrict__ obs_type,
    const int*   __restrict__ obs_i0,
    const int*   __restrict__ obs_j0,
    const int*   __restrict__ obs_k0,
    const float* __restrict__ obs_fx,
    const float* __restrict__ obs_fy,
    const float* __restrict__ obs_fz,
    const float* __restrict__ r_in,
    float* __restrict__ du_adj,
    float* __restrict__ dv_adj,
    float* __restrict__ dt_adj,
    float* __restrict__ drh_adj,
    float* __restrict__ dps_adj
) {
    int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= n_obs) return;

    float rm = r_in[m];
    if (rm == 0.0f) return;

    int tp = obs_type[m];
    int i0 = obs_i0[m];
    int j0 = obs_j0[m];
    int k0 = obs_k0[m];
    float fx = obs_fx[m];
    float fy = obs_fy[m];
    float fz = obs_fz[m];

    int ti0 = i0 + HALO;
    int tj0 = j0 + HALO;
    int c00 = tj0 * NX_STRIDE + ti0;
    int c10 = tj0 * NX_STRIDE + (ti0 + 1);
    int c01 = (tj0 + 1) * NX_STRIDE + ti0;
    int c11 = (tj0 + 1) * NX_STRIDE + (ti0 + 1);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    if (tp == 4) {
        atomicAdd(&dps_adj[c00], rm * w00);
        atomicAdd(&dps_adj[c10], rm * w10);
        atomicAdd(&dps_adj[c01], rm * w01);
        atomicAdd(&dps_adj[c11], rm * w11);
        return;
    }

    float* dst = (tp == 0) ? du_adj : ((tp == 1) ? dv_adj : ((tp == 2) ? dt_adj : drh_adj));
    float s0 = rm * (1.0f - fz);
    int off0 = k0 * TOTAL_2D;
    atomicAdd(&dst[off0 + c00], s0 * w00);
    atomicAdd(&dst[off0 + c10], s0 * w10);
    atomicAdd(&dst[off0 + c01], s0 * w01);
    atomicAdd(&dst[off0 + c11], s0 * w11);

    if (fz > 0.0f) {
        float s1 = rm * fz;
        int off1 = (k0 + 1) * TOTAL_2D;
        atomicAdd(&dst[off1 + c00], s1 * w00);
        atomicAdd(&dst[off1 + c10], s1 * w10);
        atomicAdd(&dst[off1 + c01], s1 * w01);
        atomicAdd(&dst[off1 + c11], s1 * w11);
    }
}

/**
 * Applies physical 3DVar increments (du, dv, dT, dRH, dps) tapered smoothly inside
 * the Davies lateral sponge, integrates INCREMENTAL moist hydrostatic pressure dp'
 * (DA1: zero corruption when dx==0, zero Davies rim cliff, preserves hyd_base_corr!),
 * avoids stratospheric RH>=2% clamping (DA4), and recomputes theta & qv using
 * post-update p_new = p_old + dp' (DA6).
 */
__global__ void kernel_var3d_apply_and_balance(
    float* __restrict__ u,
    float* __restrict__ v,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ p_prime,
    const float* __restrict__ p_base,
    const float* __restrict__ theta_base,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ du,
    const float* __restrict__ dv,
    const float* __restrict__ dt_inc,
    const float* __restrict__ drh_inc,
    const float* __restrict__ dps_inc,
    const float* __restrict__ bdy_weights,
    float* __restrict__ dp_out
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    int col = tj * NX_STRIDE + ti;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        if (dp_out != nullptr) {
            for (int k = 0; k < NZ - 1; ++k) dp_out[k * TOTAL_2D + col] = 0.0f;
        }
        return;
    }

    float bdy_w = (bdy_weights != nullptr) ? bdy_weights[j * NX + i] : 0.0f;
    float taper = fmaxf(1.0f - bdy_w, 0.0f);
    if (taper <= 0.0f) {
        if (dp_out != nullptr) {
            for (int k = 0; k < NZ - 1; ++k) dp_out[k * TOTAL_2D + col] = 0.0f;
        }
        return;
    }

    constexpr int NLAY = NZ - 1;
    float p_old_col[NLAY];
    float t_old_col[NLAY];
    float q_old_col[NLAY];
    float t_new_col[NLAY];
    float rh_new_col[NLAY];
    float es_new_col[NLAY];
    float dp_col[NLAY];
    bool  keep_q_exact[NLAY];

    // Pass 1: Update winds and compute target T_new, RH_new (preserving dry stratosphere verbatim, DA4!)
    for (int k = 0; k < NLAY; ++k) {
        int idx = k * TOTAL_2D + col;
        float p_old = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
        float exner_old = powf(p_old / P_REF, KAPPA);
        float t_old = theta[idx] * exner_old;
        float q_old = fmaxf(qv[idx], 0.0f);

        float du_c = fminf(fmaxf(du[idx] * taper, -12.0f), 12.0f);
        float dv_c = fminf(fmaxf(dv[idx] * taper, -12.0f), 12.0f);
        u[idx] += du_c;
        v[idx] += dv_c;

        float dt_c = fminf(fmaxf(dt_inc[idx] * taper, -8.0f), 8.0f);
        float drh_c = fminf(fmaxf(drh_inc[idx] * taper, -0.45f), 0.45f);
        float t_new = fminf(fmaxf(t_old + dt_c, 160.0f), 335.0f);

        float tc_old = fminf(fmaxf(t_old - 273.15f, -80.0f), 55.0f);
        float es_old = 611.2f * expf((17.67f * tc_old) / (tc_old + 243.5f));
        float qs_old = (0.622f * es_old) / fmaxf(p_old - 0.378f * es_old, 1000.0f);
        // DA4: Never inflate stratospheric RH up to 2%! Floor is min(rh_old, 0.01f).
        float rh_old = fminf(fmaxf(q_old / fmaxf(qs_old, 1.0e-9f), 0.0f), 1.05f);
        float rh_floor = fminf(rh_old, 0.01f);
        float rh_new = fminf(fmaxf(rh_old + drh_c, rh_floor), 1.02f);

        float tc_new = fminf(fmaxf(t_new - 273.15f, -80.0f), 55.0f);
        float es_new = 611.2f * expf((17.67f * tc_new) / (tc_new + 243.5f));

        p_old_col[k] = p_old;
        t_old_col[k] = t_old;
        q_old_col[k] = q_old;
        t_new_col[k] = t_new;
        rh_new_col[k] = rh_new;
        es_new_col[k] = es_new;
        keep_q_exact[k] = (fabsf(dt_c) < 1.0e-7f && fabsf(drh_c) < 1.0e-7f);
    }

    // Pass 2 (DA1): Integrate INCREMENTAL compressible moist hydrostatic dp'(z) upward from k=0:
    //   d(dp')/dz = -g * (rho_new - rho_old)
    // Exact cancellation of rho_base & hyd_base_corr -> dp' == 0 bit-for-bit when dx == 0!
    auto eval_qv = [&](int k, float p_k) -> float {
        if (keep_q_exact[k]) return q_old_col[k];
        float qs = (0.622f * es_new_col[k]) / fmaxf(p_k - 0.378f * es_new_col[k], 1000.0f);
        return fminf(fmaxf(rh_new_col[k] * qs, 1.0e-9f), 0.045f);
    };

    float dps = fminf(fmaxf(dps_inc[col] * taper, -600.0f), 600.0f);
    dp_col[0] = dps;
    for (int k = 0; k < NLAY - 1; ++k) {
        int i0 = k * TOTAL_2D + col;
        int i1 = (k + 1) * TOTAL_2D + col;
        float dz = z_3d_w[i1] - z_3d_w[i0];

        float po0 = p_old_col[k];
        float ro0 = po0 / (RD * t_old_col[k] * (1.0f + 0.608f * q_old_col[k]));
        float pn0 = fmaxf(po0 + dp_col[k], 1000.0f);
        float qn0 = eval_qv(k, pn0);
        float rn0 = pn0 / (RD * t_new_col[k] * (1.0f + 0.608f * qn0));
        float drho0 = rn0 - ro0;

        float dp_pred = dp_col[k] - dz * GRAV * drho0;

        float po1 = p_old_col[k + 1];
        float ro1 = po1 / (RD * t_old_col[k + 1] * (1.0f + 0.608f * q_old_col[k + 1]));
        float pn1 = fmaxf(po1 + dp_pred, 1000.0f);
        float qn1 = eval_qv(k + 1, pn1);
        float rn1 = pn1 / (RD * t_new_col[k + 1] * (1.0f + 0.608f * qn1));
        float drho1 = rn1 - ro1;

        dp_col[k + 1] = dp_col[k] - 0.5f * dz * GRAV * (drho0 + drho1);
    }

    // Pass 3 (DA6): Apply dp' and recompute theta & qv consistently at post-update p_new!
    for (int k = 0; k < NLAY; ++k) {
        int idx = k * TOTAL_2D + col;
        float dpk = dp_col[k];
        p_prime[idx] += dpk;
        if (fabsf(dpk) > 1.0e-7f || !keep_q_exact[k]) {
            float p_new = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
            float exner_new = powf(p_new / P_REF, KAPPA);
            theta[idx] = t_new_col[k] / exner_new;
            qv[idx] = eval_qv(k, p_new);
        }
        if (dp_out != nullptr) {
            dp_out[idx] = dpk;
        }
    }
    // Keep top k=NZ-1 p_prime smoothly consistent with k=NZ-2 increment
    p_prime[(NZ - 1) * TOTAL_2D + col] += dp_col[NLAY - 1];
}

/**
 * Constant-z free-tropospheric incremental geostrophic wind-mass balance (DA1 + DA7):
 * Computes constant-height horizontal pressure-increment gradient:
 *   (d dp/dx)_z = (d dp/dx)_eta - (d dp/dz) * (dz/dx)_eta
 * and relaxes the analyzed wind increment toward geostrophic balance WITHOUT double-counting
 * already-assimilated radiosonde winds:
 *   u += w * (du_g - du_3dvar),   v += w * (dv_g - dv_3dvar)
 */
__global__ void kernel_var3d_geostrophic_balance(
    float* __restrict__ u,
    float* __restrict__ v,
    const float* __restrict__ dp_3d,
    const float* __restrict__ du_3d,
    const float* __restrict__ dv_3d,
    const float* __restrict__ z_3d_w,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ lat_deg,
    const float* __restrict__ msft,
    const float* __restrict__ bdy_weights,
    float dx_m,
    float dy_m,
    float geo_weight
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 1 || i >= NX - 1 || j < 1 || j >= NY - 1) return;

    int col = tj * NX_STRIDE + ti;
    float bdy_w = (bdy_weights != nullptr) ? bdy_weights[j * NX + i] : 0.0f;
    float taper = fmaxf(1.0f - bdy_w, 0.0f);
    if (taper <= 0.01f || geo_weight <= 0.0f) return;

    float lat_rad = lat_deg[col] * (3.14159265f / 180.0f);
    float f_cor = 2.0f * 7.292115e-5f * sinf(lat_rad);
    if (fabsf(f_cor) < 4.5e-5f) return; // Skip near-equatorial latitudes

    float msf = (msft != nullptr) ? msft[col] : 1.0f;
    float inv_2dx = msf / (2.0f * dx_m);
    float inv_2dy = msf / (2.0f * dy_m);
    float w_base = geo_weight * taper * taper;

    int col_xm = tj * NX_STRIDE + (ti - 1);
    int col_xp = tj * NX_STRIDE + (ti + 1);
    int col_ym = (tj - 1) * NX_STRIDE + ti;
    int col_yp = (tj + 1) * NX_STRIDE + ti;

    int k_top_damp = NZ - TOP_SPONGE_LEVELS;
    for (int k = 0; k < NZ - 1; ++k) {
        int off = k * TOTAL_2D;
        int idx = off + col;
        float p_tot = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);

        // Ramp smoothly from 0 in surface Ekman layer (p >= 920 hPa) to 1 above 780 hPa
        float w_vert = fminf(fmaxf((92000.0f - p_tot) / 14000.0f, 0.0f), 1.0f);
        if (k >= k_top_damp) {
            float frac = (float)(NZ - 1 - k) / fmaxf((float)TOP_SPONGE_LEVELS, 1.0f);
            w_vert *= fminf(fmaxf(frac, 0.0f), 1.0f);
        }
        if (w_vert <= 0.01f) continue;

        float t_k = theta[idx] * powf(p_tot / P_REF, KAPPA);
        float rho = p_tot / (RD * fmaxf(t_k, 160.0f) * (1.0f + 0.608f * fmaxf(qv[idx], 0.0f)));
        float inv_rf = 1.0f / (rho * f_cor);

        // DA1: Constant-z metric correction removes spurious mountain-slope geostrophic winds
        float dpdx_eta = (dp_3d[off + col_xp] - dp_3d[off + col_xm]) * inv_2dx;
        float dpdy_eta = (dp_3d[off + col_yp] - dp_3d[off + col_ym]) * inv_2dy;
        float dpdx = dpdx_eta;
        float dpdy = dpdy_eta;
        if (z_3d_w != nullptr) {
            int km = (k > 0) ? (k - 1) : 0;
            int kp = (k < NZ - 2) ? (k + 1) : (NZ - 2);
            float dz_v = fmaxf(z_3d_w[kp * TOTAL_2D + col] - z_3d_w[km * TOTAL_2D + col], 10.0f);
            float ddp_dz = (dp_3d[kp * TOTAL_2D + col] - dp_3d[km * TOTAL_2D + col]) / dz_v;
            float dz_dx = (z_3d_w[off + col_xp] - z_3d_w[off + col_xm]) * inv_2dx;
            float dz_dy = (z_3d_w[off + col_yp] - z_3d_w[off + col_ym]) * inv_2dy;
            dpdx = dpdx_eta - ddp_dz * dz_dx;
            dpdy = dpdy_eta - ddp_dz * dz_dy;
        }

        float du_g = fminf(fmaxf(-dpdy * inv_rf, -6.0f), 6.0f);
        float dv_g = fminf(fmaxf(+dpdx * inv_rf, -6.0f), 6.0f);

        // DA7: Apply only to geostrophic imbalance (du_g - du_3dvar) -> zero double-counting!
        float du_a = (du_3d != nullptr) ? fminf(fmaxf(du_3d[idx] * taper, -12.0f), 12.0f) : 0.0f;
        float dv_a = (dv_3d != nullptr) ? fminf(fmaxf(dv_3d[idx] * taper, -12.0f), 12.0f) : 0.0f;

        float w = w_base * w_vert;
        u[idx] += w * (du_g - du_a);
        v[idx] += w * (dv_g - dv_a);
    }
}

} // extern "C"
