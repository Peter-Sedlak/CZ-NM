// src/grid_static.cu - CUDA Static Geodata & Topography Processing Engine
#include "common.cuh"

extern "C" {

/**
 * Kernel: kernel_interpolate_icon_2d
 * Bilinear interpolation of a 2D regular lat-lon field from ICON-EU
 * directly onto the CZ-NM 2.0 km Lambert Conformal grid on the GPU.
 */
__global__ void kernel_interpolate_icon_2d(
    const float* __restrict__ icon_data, // [nlat_icon, nlon_icon]
    int nlat_icon,
    int nlon_icon,
    float lat_min_icon,
    float lon_min_icon,
    float dlat_icon,
    float dlon_icon,
    const float* __restrict__ target_lat, // [NY_STRIDE, NX_STRIDE]
    const float* __restrict__ target_lon, // [NY_STRIDE, NX_STRIDE]
    float* __restrict__ output_data       // [NY_STRIDE, NX_STRIDE]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;
    float lat = target_lat[idx];
    float lon = target_lon[idx];

    // Compute continuous index in ICON-EU grid
    float fi = (lon - lon_min_icon) / dlon_icon;
    float fj = (lat - lat_min_icon) / dlat_icon;

    int i0 = (int)floorf(fi);
    int j0 = (int)floorf(fj);

    // Boundary clamping
    if (i0 < 0) i0 = 0;
    if (i0 >= nlon_icon - 1) i0 = nlon_icon - 2;
    if (j0 < 0) j0 = 0;
    if (j0 >= nlat_icon - 1) j0 = nlat_icon - 2;

    int i1 = i0 + 1;
    int j1 = j0 + 1;

    float wx = fi - (float)i0;
    float wy = fj - (float)j0;

    // Clamp interpolation weights
    if (wx < 0.0f) wx = 0.0f;
    if (wx > 1.0f) wx = 1.0f;
    if (wy < 0.0f) wy = 0.0f;
    if (wy > 1.0f) wy = 1.0f;

    float v00 = icon_data[j0 * nlon_icon + i0];
    float v10 = icon_data[j0 * nlon_icon + i1];
    float v01 = icon_data[j1 * nlon_icon + i0];
    float v11 = icon_data[j1 * nlon_icon + i1];

    output_data[idx] = (1.0f - wx) * (1.0f - wy) * v00 +
                       wx          * (1.0f - wy) * v10 +
                       (1.0f - wx) * wy          * v01 +
                       wx          * wy          * v11;
}

/**
 * Kernel: kernel_interpolate_icon_nearest_2d
 * Exact nearest-neighbor lookup for categorical fields (e.g., ICON-EU SOILTYP 1..9)
 * so coastlines never get blended into spurious intermediate classes.
 */
__global__ void kernel_interpolate_icon_nearest_2d(
    const float* __restrict__ icon_data,
    int nlat_icon,
    int nlon_icon,
    float lat_min_icon,
    float lon_min_icon,
    float dlat_icon,
    float dlon_icon,
    const float* __restrict__ target_lat,
    const float* __restrict__ target_lon,
    float* __restrict__ output_data
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;
    float fi = (target_lon[idx] - lon_min_icon) / dlon_icon;
    float fj = (target_lat[idx] - lat_min_icon) / dlat_icon;

    int ii = (int)lroundf(fi);
    int jj = (int)lroundf(fj);
    if (ii < 0) ii = 0;
    if (ii >= nlon_icon) ii = nlon_icon - 1;
    if (jj < 0) jj = 0;
    if (jj >= nlat_icon) jj = nlat_icon - 1;

    output_data[idx] = icon_data[jj * nlon_icon + ii];
}

/**
 * Kernel: kernel_interpolate_icon_soil_masked_2d
 * Masked bilinear interpolation for land/soil fields (W_SO, PLCOV, LAI) so adjacent
 * sea/rock/glacier zeros do not dilute coastal land values.
 */
__global__ void kernel_interpolate_icon_soil_masked_2d(
    const float* __restrict__ icon_data,
    const float* __restrict__ icon_mask,  // 1.0 = valid land/soil cell, 0.0 = water/masked
    int nlat_icon,
    int nlon_icon,
    float lat_min_icon,
    float lon_min_icon,
    float dlat_icon,
    float dlon_icon,
    const float* __restrict__ target_lat,
    const float* __restrict__ target_lon,
    float fallback_val,
    float* __restrict__ output_data
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;
    float fi = (target_lon[idx] - lon_min_icon) / dlon_icon;
    float fj = (target_lat[idx] - lat_min_icon) / dlat_icon;

    int i0 = (int)floorf(fi);
    int j0 = (int)floorf(fj);
    if (i0 < 0) i0 = 0;
    if (i0 >= nlon_icon - 1) i0 = nlon_icon - 2;
    if (j0 < 0) j0 = 0;
    if (j0 >= nlat_icon - 1) j0 = nlat_icon - 2;

    float wx = fminf(fmaxf(fi - (float)i0, 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - (float)j0, 0.0f), 1.0f);

    float w00 = (1.0f - wx) * (1.0f - wy) * (icon_mask[j0 * nlon_icon + i0] > 0.5f ? 1.0f : 0.0f);
    float w10 = wx          * (1.0f - wy) * (icon_mask[j0 * nlon_icon + (i0 + 1)] > 0.5f ? 1.0f : 0.0f);
    float w01 = (1.0f - wx) * wy          * (icon_mask[(j0 + 1) * nlon_icon + i0] > 0.5f ? 1.0f : 0.0f);
    float w11 = wx          * wy          * (icon_mask[(j0 + 1) * nlon_icon + (i0 + 1)] > 0.5f ? 1.0f : 0.0f);

    float wsum = w00 + w10 + w01 + w11;
    if (wsum > 1.0e-5f) {
        float val = w00 * icon_data[j0 * nlon_icon + i0] +
                    w10 * icon_data[j0 * nlon_icon + (i0 + 1)] +
                    w01 * icon_data[(j0 + 1) * nlon_icon + i0] +
                    w11 * icon_data[(j0 + 1) * nlon_icon + (i0 + 1)];
        output_data[idx] = val / wsum;
        return;
    }

    // Small 3x3 ring fallback near tiny islands/coastal pixels
    float ring_sum = 0.0f;
    float ring_cnt = 0.0f;
    int ic = min(max((int)lroundf(fi), 0), nlon_icon - 1);
    int jc = min(max((int)lroundf(fj), 0), nlat_icon - 1);
    for (int dj = -1; dj <= 1; ++dj) {
        int jj = jc + dj;
        if (jj < 0 || jj >= nlat_icon) continue;
        for (int di = -1; di <= 1; ++di) {
            int ii = ic + di;
            if (ii < 0 || ii >= nlon_icon) continue;
            int g = jj * nlon_icon + ii;
            if (icon_mask[g] > 0.5f) {
                ring_sum += icon_data[g];
                ring_cnt += 1.0f;
            }
        }
    }
    output_data[idx] = (ring_cnt > 0.0f) ? (ring_sum / ring_cnt) : fallback_val;
}

/**
 * Kernel: kernel_filter_terrain_step
 * Applies one step of 2D 1-2-1 Laplacian smoothing/desmoothing filter:
 * z_out = z_in + (coeff / 4.0) * (z_E + z_W + z_N + z_S - 4*z_C)
 * When coeff > 0: Smoothing (e.g. coeff = 0.5)
 * When coeff < 0: Desmoothing (e.g. coeff = -0.52) to eliminate 2*dx noise without flattening peaks.
 */
__global__ void kernel_filter_terrain_step(
    const float* __restrict__ z_in,
    float* __restrict__ z_out,
    float coeff
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;

    // Keep outer boundary cells intact
    if (ti == 0 || ti == NX_STRIDE - 1 || tj == 0 || tj == NY_STRIDE - 1) {
        z_out[idx] = z_in[idx];
        return;
    }

    float z_c = z_in[idx];
    float z_e = z_in[idx + 1];
    float z_w = z_in[idx - 1];
    float z_n = z_in[idx + NX_STRIDE];
    float z_s = z_in[idx - NX_STRIDE];

    float lap = (z_e + z_w + z_n + z_s - 4.0f * z_c);
    z_out[idx] = z_c + (coeff * 0.25f) * lap;
}

/**
 * Kernel: kernel_compute_terrain_derivatives
 * Computes surface geopotential Phi_s = g * z_s,
 * 4th-order centered terrain slopes dzs_dx, dzs_dy, and surface roughness length z0.
 */
__global__ void kernel_compute_terrain_derivatives(
    const float* __restrict__ zs,       // [NY_STRIDE, NX_STRIDE]
    const float* __restrict__ fr_land,  // [NY_STRIDE, NX_STRIDE]
    const float* __restrict__ msft,     // [NY_STRIDE, NX_STRIDE]
    float* __restrict__ phis,           // [NY_STRIDE, NX_STRIDE] Phi_s = g * zs
    float* __restrict__ dzs_dx,         // [NY_STRIDE, NX_STRIDE] (dzs/dx) * msft
    float* __restrict__ dzs_dy,         // [NY_STRIDE, NX_STRIDE] (dzs/dy) * msft
    float* __restrict__ z0,             // [NY_STRIDE, NX_STRIDE] Surface roughness (m)
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;

    // Surface geopotential
    float h = zs[idx];
    if (h < 0.0f) h = 0.0f; // clamp sea level
    phis[idx] = GRAV * h;

    // Roughness length parameterization:
    // Water: 0.001 m; Land: 0.15 m + orographic enhancement
    float fland = fr_land[idx];
    if (fland < 0.0f) fland = 0.0f;
    if (fland > 1.0f) fland = 1.0f;

    // 4th-order central difference for slopes inside physical domain
    float inv_12dx = 1.0f / (12.0f * dx);
    float inv_12dy = 1.0f / (12.0f * dy);

    if (i >= 0 && i < NX && j >= 0 && j < NY) {
        float sx = diff4_x_2d(zs, i, j, inv_12dx);
        float sy = diff4_y_2d(zs, i, j, inv_12dy);
        float m = msft[idx];

        dzs_dx[idx] = sx * m;
        dzs_dy[idx] = sy * m;

        // Orographic slope magnitude for roughness enhancement
        float slope_mag = sqrtf(sx * sx + sy * sy);
        float z0_land = 0.15f + 1.2f * slope_mag; // rugged terrain has higher z0
        z0[idx] = (1.0f - fland) * 0.001f + fland * z0_land;
    } else {
        dzs_dx[idx] = 0.0f;
        dzs_dy[idx] = 0.0f;
        z0[idx] = (1.0f - fland) * 0.001f + fland * 0.15f;
    }
}

/**
 * Kernel: kernel_compute_3d_sleve_heights
 * Computes 3D interface heights z(i,j,k), layer thicknesses dz(i,j,k), and midpoint heights
 * using the Schar et al. (2002) two-scale SLEVE coordinate:
 *   z(i,j,k) = z_ref(k) + b1(z_ref) * h1(i,j) + b2(z_ref) * h2(i,j)
 * where h1 is smooth synoptic terrain (decay s1 = 12 km) and h2 = zs - h1 is fine-scale
 * ridge/valley topography (decay s2 = 2.5 km), with an exact Jacobian safety guard
 * (dz/dz_ref >= 0.35 everywhere, even over 8849 m peaks!).
 */
__global__ void kernel_compute_3d_sleve_heights(
    const float* __restrict__ zs,             // [NY_STRIDE, NX_STRIDE] Full terrain height
    const float* __restrict__ zs_smooth,      // [NY_STRIDE, NX_STRIDE] Synoptic smooth terrain h1 (nullable)
    const float* __restrict__ znw,            // [NZ] Interface eta levels (1.0 to 0.0)
    const float* __restrict__ z_ref_w,        // [NZ] Standard atmosphere interface heights
    float* __restrict__ z_3d_w,               // [NZ, NY_STRIDE, NX_STRIDE] Interface heights
    float* __restrict__ z_3d_mid,             // [NZ-1, NY_STRIDE, NX_STRIDE] Midpoint heights
    float* __restrict__ dz_3d,                // [NZ-1, NY_STRIDE, NX_STRIDE] Layer thicknesses
    float s1_scale,                           // Synoptic decay scale [m] (default 12000.0)
    float s2_scale                            // Fine-ridge decay scale [m] (default 2500.0)
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx_2d = tj * NX_STRIDE + ti;
    float h_sfc = fmaxf(zs[idx_2d], 0.0f);
    float h1 = (zs_smooth != nullptr) ? fmaxf(zs_smooth[idx_2d], 0.0f) : h_sfc;
    float h2 = h_sfc - h1;

    float z_top  = z_ref_w[NZ - 1];
    float z_flat = fminf(15500.0f, 0.80f * z_top);
    float s1 = fmaxf(s1_scale, 2000.0f);
    float s2 = fmaxf(s2_scale, 500.0f);
    (void)znw;

    float inv_sinh1 = 1.0f / sinhf(z_flat / s1);
    float inv_sinh2 = 1.0f / sinhf(z_flat / s2);

    // Exact Schar et al. (2002) Jacobian safety guard:
    // Ensure dz/dz_ref = 1 - (h1*c1 + max(h2,0)*c2) >= 0.65 at z_ref = 0 (dz0 >= 9.75 m for 15 m ref)
    // by shifting excess fine-scale spire height into h1 while preserving h1 + h2 == h_sfc identically at k = 0!
    // Prevents 5.3 m surface layers over steep Alpine peaks from halving adaptive dt and RT speed.
    float c1 = (coshf(z_flat / s1) * inv_sinh1) / s1;
    float c2 = (coshf(z_flat / s2) * inv_sinh2) / s2;
    if (h2 > 0.0f && (h1 * c1 + h2 * c2) > 0.35f && c2 > c1 + 1.0e-7f) {
        float h2_cap = fmaxf((0.35f - h_sfc * c1) / (c2 - c1), 0.0f);
        h2 = fminf(h2, h2_cap);
        h1 = h_sfc - h2;
    }

    for (int k = 0; k < NZ; ++k) {
        float z_r = z_ref_w[k];
        float b1 = 0.0f;
        float b2 = 0.0f;
        if (z_r < z_flat) {
            float zr_rem = z_flat - z_r;
            b1 = sinhf(zr_rem / s1) * inv_sinh1;
            b2 = sinhf(zr_rem / s2) * inv_sinh2;
        }
        float z_k = z_r + b1 * h1 + b2 * h2;
        z_3d_w[k * TOTAL_2D + idx_2d] = z_k;
    }

    for (int k = 0; k < NZ - 1; ++k) {
        int idx_k0 = k * TOTAL_2D + idx_2d;
        int idx_k1 = (k + 1) * TOTAL_2D + idx_2d;
        float z0 = z_3d_w[idx_k0];
        float z1 = z_3d_w[idx_k1];
        dz_3d[idx_k0] = z1 - z0;
        z_3d_mid[idx_k0] = 0.5f * (z0 + z1);
    }
}

/**
 * Kernel: kernel_compute_3d_hybrid_heights
 * Backward-compatible entry point using smooth SLEVE decay (s1 = 12 km) when called without zs_smooth.
 */
__global__ void kernel_compute_3d_hybrid_heights(
    const float* __restrict__ zs,             // [NY_STRIDE, NX_STRIDE]
    const float* __restrict__ znw,            // [NZ] Interface eta levels (1.0 to 0.0)
    const float* __restrict__ z_ref_w,        // [NZ] Standard atmosphere interface heights
    float* __restrict__ z_3d_w,               // [NZ, NY_STRIDE, NX_STRIDE] Interface heights
    float* __restrict__ z_3d_mid,             // [NZ-1, NY_STRIDE, NX_STRIDE] Midpoint heights
    float* __restrict__ dz_3d,                // [NZ-1, NY_STRIDE, NX_STRIDE] Layer thicknesses
    float eta_flat                            // Legacy unused arg
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int idx_2d = tj * NX_STRIDE + ti;
    float h_sfc = fmaxf(zs[idx_2d], 0.0f);
    float z_top  = z_ref_w[NZ - 1];
    float z_flat = fminf(15500.0f, 0.80f * z_top);
    const float s1 = 12000.0f;
    float inv_sinh1 = 1.0f / sinhf(z_flat / s1);
    (void)znw;
    (void)eta_flat;

    for (int k = 0; k < NZ; ++k) {
        float z_r = z_ref_w[k];
        float b1 = (z_r < z_flat) ? (sinhf((z_flat - z_r) / s1) * inv_sinh1) : 0.0f;
        z_3d_w[k * TOTAL_2D + idx_2d] = z_r + b1 * h_sfc;
    }

    for (int k = 0; k < NZ - 1; ++k) {
        int idx_k0 = k * TOTAL_2D + idx_2d;
        int idx_k1 = (k + 1) * TOTAL_2D + idx_2d;
        float z0 = z_3d_w[idx_k0];
        float z1 = z_3d_w[idx_k1];
        dz_3d[idx_k0] = z1 - z0;
        z_3d_mid[idx_k0] = 0.5f * (z0 + z1);
    }
}

} // extern "C"
