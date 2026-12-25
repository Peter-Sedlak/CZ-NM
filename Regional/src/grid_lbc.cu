// src/grid_lbc.cu - CUDA Kernels for ICON-EU LBC Processing
#include "common.cuh"

extern "C" {

/**
 * Kernel: kernel_rotate_winds_2d
 * Rotates horizontal wind components from Earth-relative (u_E, v_E)
 * to Lambert Conformal grid-relative (u_M, v_M) using precomputed cosa, sina.
 */
__global__ void kernel_rotate_winds_2d(
    const float* __restrict__ u_earth,
    const float* __restrict__ v_earth,
    const float* __restrict__ cosa,
    const float* __restrict__ sina,
    float* __restrict__ u_model,
    float* __restrict__ v_model
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;

    float ue = u_earth[idx];
    float ve = v_earth[idx];
    float c = cosa[idx];
    float s = sina[idx];

    // Grid rotation:
    // u_M =  u_E * cos(alpha) - v_E * sin(alpha)
    // v_M =  u_E * sin(alpha) + v_E * cos(alpha)
    u_model[idx] = ue * c - ve * s;
    v_model[idx] = ue * s + ve * c;
}

/**
 * Kernel: kernel_vertical_interp_logp_column
 * Performs log-linear pressure vertical interpolation from ICON 74 model levels
 * to CZ-NM 60 hybrid eta levels for each vertical column (i, j).
 */
__global__ void kernel_vertical_interp_logp_column(
    const float* __restrict__ icon_p_3d,    // [74, TOTAL_2D] ICON pressures (Pa)
    const float* __restrict__ icon_var_3d,  // [74, TOTAL_2D] ICON variable (U, V, T, or QV)
    int n_icon_levs,                        // 74
    const float* __restrict__ target_p_3d,  // [NZ, TOTAL_2D] Target pressures (Pa)
    float* __restrict__ target_var_3d       // [NZ, TOTAL_2D] Target interpolated variable
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_idx = tj * NX_STRIDE + ti;

    // ICON levels are typically 0 (top, low pressure) to n_icon_levs - 1 (surface, high pressure)
    // Target levels: k=0 (surface, high pressure) to k=NZ-1 (top, P_TOP = 50 hPa)

    for (int kt = 0; kt < NZ; ++kt) {
        int idx_tgt = kt * TOTAL_2D + col_idx;
        float p_tgt = target_p_3d[idx_tgt];
        if (p_tgt <= 0.0f) p_tgt = 5000.0f;
        float log_ptgt = logf(p_tgt);

        // Find bracket in ICON levels
        // Search from bottom (surface) to top
        int k_found = -1;
        float log_p0 = 0.0f;
        float log_p1 = 0.0f;

        // Check if below lowest ICON level (extrapolate near surface)
        float p_sfc_icon = icon_p_3d[(n_icon_levs - 1) * TOTAL_2D + col_idx];
        if (p_tgt >= p_sfc_icon) {
            target_var_3d[idx_tgt] = icon_var_3d[(n_icon_levs - 1) * TOTAL_2D + col_idx];
            continue;
        }

        // Check if above highest ICON level (extrapolate near top)
        float p_top_icon = icon_p_3d[0 * TOTAL_2D + col_idx];
        if (p_tgt <= p_top_icon) {
            target_var_3d[idx_tgt] = icon_var_3d[0 * TOTAL_2D + col_idx];
            continue;
        }

        // Search through the 74 levels
        for (int ks = 0; ks < n_icon_levs - 1; ++ks) {
            float p_up = icon_p_3d[ks * TOTAL_2D + col_idx];
            float p_dn = icon_p_3d[(ks + 1) * TOTAL_2D + col_idx];

            if (p_tgt >= p_up && p_tgt <= p_dn) {
                k_found = ks;
                log_p0 = logf(p_up);
                log_p1 = logf(p_dn);
                break;
            }
        }

        if (k_found >= 0 && fabsf(log_p1 - log_p0) > 1.0e-6f) {
            float weight = (log_ptgt - log_p0) / (log_p1 - log_p0);
            float v0 = icon_var_3d[k_found * TOTAL_2D + col_idx];
            float v1 = icon_var_3d[(k_found + 1) * TOTAL_2D + col_idx];
            target_var_3d[idx_tgt] = (1.0f - weight) * v0 + weight * v1;
        } else if (k_found >= 0) {
            target_var_3d[idx_tgt] = icon_var_3d[k_found * TOTAL_2D + col_idx];
        } else {
            // Safe nearest-pressure fallback if interpolated parent pressure has local non-monotonicity
            int k_near = n_icon_levs - 1;
            float best_dp = 1.0e30f;
            for (int ks = 0; ks < n_icon_levs; ++ks) {
                float dp_s = fabsf(icon_p_3d[ks * TOTAL_2D + col_idx] - p_tgt);
                if (dp_s < best_dp) {
                    best_dp = dp_s;
                    k_near = ks;
                }
            }
            target_var_3d[idx_tgt] = icon_var_3d[k_near * TOTAL_2D + col_idx];
        }
    }
}

/**
 * Kernel: kernel_compute_davies_weights_2d
 * Computes the 2D Davies relaxation sponge weights W(i, j) for a sponge zone of width nbdy.
 * W = 1.0 at outer boundary, decays smoothly via cosine curve to 0.0 at d >= nbdy.
 */
__global__ void kernel_compute_davies_weights_2d(
    float* __restrict__ bdy_weights, // [NY, NX] inside physical domain
    int nx,
    int ny,
    int nbdy
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;

    if (i >= nx || j >= ny) return;

    int dist_x = min(i, nx - 1 - i);
    int dist_y = min(j, ny - 1 - j);
    int d = min(dist_x, dist_y);

    float w = 0.0f;
    if (d == 0) {
        w = 1.0f;
    } else if (d < nbdy) {
        // Cosine relaxation profile (Davies 1976)
        float alpha = ((float)d / (float)nbdy) * PI;
        w = 0.5f * (1.0f + cosf(alpha));
    } else {
        w = 0.0f;
    }

    bdy_weights[j * nx + i] = w;
}

/**
 * Kernel: kernel_compute_theta_and_pressure_perturbation
 * Computes potential temperature theta = T * (P_REF / P)^kappa and p_prime = p - p_base
 */
__global__ void kernel_compute_theta_and_pressure(
    const float* __restrict__ temp,      // [NZ, TOTAL_2D]
    const float* __restrict__ press,     // [NZ, TOTAL_2D]
    const float* __restrict__ press_ref, // [NZ, TOTAL_2D] base-state pressure
    float* __restrict__ theta,           // [NZ, TOTAL_2D]
    float* __restrict__ p_prime          // [NZ, TOTAL_2D]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_idx = tj * NX_STRIDE + ti;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_idx;
        float p = press[idx];
        float t = temp[idx];
        float p0 = press_ref[idx];

        if (p > 0.0f && t > 0.0f) {
            theta[idx] = t * powf(P_REF / p, KAPPA);
            p_prime[idx] = p - p0;
        } else {
            theta[idx] = 300.0f;
            p_prime[idx] = 0.0f;
        }
    }
}

} // extern "C"
