// src/grid_halo.cu - Geometrie Cubed-Sphere C160 a 3D Halo Exchange
#include "common.cuh"

extern "C" __global__ void init_grid_kernel(
    float* __restrict__ lon,
    float* __restrict__ lat,
    float* __restrict__ sqrtG,
    float* __restrict__ g11_inv,
    float* __restrict__ g22_inv,
    float* __restrict__ g12_inv
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float r2 = 1.0f + X * X + Y * Y;
    float r  = sqrtf(r2);
    float inv_r = 1.0f / r;

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    int idx = idx2D(p, i, j);
    lat[idx] = asinf(fminf(fmaxf(cz, -1.0f), 1.0f));
    lon[idx] = atan2f(cy, cx);

    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float R2 = R_EARTH * R_EARTH;

    sqrtG[idx]   = (R2 * ox * oy) / (r2 * r);
    g11_inv[idx] = r2 / (R2 * ox);
    g22_inv[idx] = r2 / (R2 * oy);
    g12_inv[idx] = (r2 * X * Y) / (R2 * ox * oy);
}

extern "C" __global__ void halo_scalar_3d_kernel(
    float* __restrict__ field,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= n_lev || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;

    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    float v00 = field[idx3D(k, p_src, i0,     j0    )];
    float v10 = field[idx3D(k, p_src, i0 + 1, j0    )];
    float v01 = field[idx3D(k, p_src, i0,     j0 + 1)];
    float v11 = field[idx3D(k, p_src, i0 + 1, j0 + 1)];

    field[idx3D(k, p, i, j)] = (1.0f - wx) * (1.0f - wy) * v00
                             + wx          * (1.0f - wy) * v10
                             + (1.0f - wx) * wy          * v01
                             + wx          * wy          * v11;
}

extern "C" __global__ void halo_vector_3d_kernel(
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= n_lev || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float r2 = 1.0f + X * X + Y * Y;
    float inv_r = rsqrtf(r2);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;

    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    int idx00 = idx3D(k, p_src, i0,     j0    );
    int idx10 = idx3D(k, p_src, i0 + 1, j0    );
    int idx01 = idx3D(k, p_src, i0,     j0 + 1);
    int idx11 = idx3D(k, p_src, i0 + 1, j0 + 1);

    float ua_cov_s = (1.0f - wx) * (1.0f - wy) * u_alpha[idx00] + wx * (1.0f - wy) * u_alpha[idx10]
                   + (1.0f - wx) * wy          * u_alpha[idx01] + wx * wy          * u_alpha[idx11];
    float ub_cov_s = (1.0f - wx) * (1.0f - wy) * u_beta[idx00]  + wx * (1.0f - wy) * u_beta[idx10]
                   + (1.0f - wx) * wy          * u_beta[idx01]  + wx * wy          * u_beta[idx11];

    float rs2 = 1.0f + Xs * Xs + Ys * Ys;
    float inv_rs = rsqrtf(rs2);
    float R2 = R_EARTH * R_EARTH;
    float oxs = 1.0f + Xs * Xs;
    float oys = 1.0f + Ys * Ys;

    float g11_inv_s = rs2 / (R2 * oxs);
    float g22_inv_s = rs2 / (R2 * oys);
    float g12_inv_s = (rs2 * Xs * Ys) / (R2 * oxs * oys);

    float ua_s = g11_inv_s * ua_cov_s + g12_inv_s * ub_cov_s;
    float ub_s = g12_inv_s * ua_cov_s + g22_inv_s * ub_cov_s;

    float dXs = oxs * ua_s;
    float dYs = oys * ub_s;
    float dpx, dpy, dpz;
    switch (p_src) {
        case 0: dpx =  0.0f; dpy =  dXs;  dpz =  dYs;  break;
        case 1: dpx = -dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 2: dpx =  0.0f; dpy = -dXs;  dpz =  dYs;  break;
        case 3: dpx =  dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 4: dpx = -dYs;  dpy =  dXs;  dpz =  0.0f; break;
        case 5: dpx =  dYs;  dpy =  dXs;  dpz =  0.0f; break;
    }
    float dot = cx * dpx + cy * dpy + cz * dpz;
    float dcx = (dpx - dot * cx) * inv_rs;
    float dcy = (dpy - dot * cy) * inv_rs;
    float dcz = (dpz - dot * cz) * inv_rs;

    float dX_dst, dY_dst;
    switch (p) {
        case 0: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = ( dcz - Y * dcx) /  cx; break;
        case 1: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = ( dcz - Y * dcy) /  cy; break;
        case 2: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = (-dcz - Y * dcx) /  cx; break;
        case 3: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = (-dcz - Y * dcy) /  cy; break;
        case 4: dX_dst = ( dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
        case 5: dX_dst = (-dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
    }

    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float ua_dst = dX_dst / ox;
    float ub_dst = dY_dst / oy;

    float r4 = r2 * r2;
    float g11_dst = (R2 * ox * ox * oy) / r4;
    float g22_dst = (R2 * ox * oy * oy) / r4;
    float g12_dst = -(R2 * ox * oy * X * Y) / r4;

    int idx = idx3D(k, p, i, j);
    u_alpha[idx] = g11_dst * ua_dst + g12_dst * ub_dst;
    u_beta[idx]  = g12_dst * ua_dst + g22_dst * ub_dst;
}

// Fused 5-scalar 3D halo exchange across cubed-sphere panel seams (e.g. for decoupled aerosol tracers)
// Eliminates 5x repeated trigonometric metric and coordinate projection calculations
extern "C" __global__ void halo_5scalars_3d_kernel(
    float* __restrict__ f1,
    float* __restrict__ f2,
    float* __restrict__ f3,
    float* __restrict__ f4,
    float* __restrict__ f5,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= n_lev || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;

    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx          * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx          * wy;

    int s00 = idx3D(k, p_src, i0,     j0    );
    int s10 = idx3D(k, p_src, i0 + 1, j0    );
    int s01 = idx3D(k, p_src, i0,     j0 + 1);
    int s11 = idx3D(k, p_src, i0 + 1, j0 + 1);
    int dst = idx3D(k, p,     i,      j     );

    f1[dst] = w00 * f1[s00] + w10 * f1[s10] + w01 * f1[s01] + w11 * f1[s11];
    f2[dst] = w00 * f2[s00] + w10 * f2[s10] + w01 * f2[s01] + w11 * f2[s11];
    f3[dst] = w00 * f3[s00] + w10 * f3[s10] + w01 * f3[s01] + w11 * f3[s11];
    f4[dst] = w00 * f4[s00] + w10 * f4[s10] + w01 * f4[s01] + w11 * f4[s11];
    f5[dst] = w00 * f5[s00] + w10 * f5[s10] + w01 * f5[s01] + w11 * f5[s11];
}

// ============================================================================
// Boundary-Only Halo Kernels (Zero interior block waste) + 6-Scalar+ps Fusion
// Launches threads strictly over the N_HALO_PER_PANEL boundary cells per (k, p).
// ============================================================================
constexpr int N_HALO_PER_PANEL = 2 * HALO * N_STRIDE + 2 * HALO * N_CUBE;

__device__ inline void decode_halo_ij(int bid, int& i, int& j) {
    int n_tb = HALO * N_STRIDE;
    if (bid < n_tb) {
        j = (bid / N_STRIDE) - HALO;
        i = (bid % N_STRIDE) - HALO;
        return;
    }
    bid -= n_tb;
    if (bid < n_tb) {
        j = N_CUBE + (bid / N_STRIDE);
        i = (bid % N_STRIDE) - HALO;
        return;
    }
    bid -= n_tb;
    int n_lr = HALO * N_CUBE;
    if (bid < n_lr) {
        j = bid / HALO;
        i = (bid % HALO) - HALO;
        return;
    }
    bid -= n_lr;
    j = bid / HALO;
    i = N_CUBE + (bid % HALO);
}

__device__ inline void compute_halo_bilinear(
    int p, int i, int j,
    int& p_src, int& i0, int& j0,
    float& w00, float& w10, float& w01, float& w11
) {
    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    i0 = static_cast<int>(floorf(fi));
    j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);
    w00 = (1.0f - wx) * (1.0f - wy);
    w10 = wx          * (1.0f - wy);
    w01 = (1.0f - wx) * wy;
    w11 = wx          * wy;
}

template <typename T>
__device__ inline float interp4(
    const T* __restrict__ f,
    int s00, int s10, int s01, int s11,
    float w00, float w10, float w01, float w11
) {
    return w00 * elem_to_f32(f[s00]) + w10 * elem_to_f32(f[s10])
         + w01 * elem_to_f32(f[s01]) + w11 * elem_to_f32(f[s11]);
}

extern "C" __global__ void halo_scalar_bnd_kernel(
    float* __restrict__ field,
    int n_lev
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int kz  = blockIdx.z;
    int k   = kz / 6;
    int p   = kz % 6;
    if (k >= n_lev || bid >= N_HALO_PER_PANEL) return;

    int i, j;
    decode_halo_ij(bid, i, j);
    int p_src, i0, j0;
    float w00, w10, w01, w11;
    compute_halo_bilinear(p, i, j, p_src, i0, j0, w00, w10, w01, w11);

    int s00 = idx3D(k, p_src, i0, j0), s10 = idx3D(k, p_src, i0 + 1, j0);
    int s01 = idx3D(k, p_src, i0, j0 + 1), s11 = idx3D(k, p_src, i0 + 1, j0 + 1);
    field[idx3D(k, p, i, j)] = interp4(field, s00, s10, s01, s11, w00, w10, w01, w11);
}

extern "C" __global__ void halo_5scalars_bnd_kernel(
    float* __restrict__ f1, float* __restrict__ f2, float* __restrict__ f3,
    float* __restrict__ f4, float* __restrict__ f5,
    int n_lev
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int kz  = blockIdx.z;
    int k   = kz / 6;
    int p   = kz % 6;
    if (k >= n_lev || bid >= N_HALO_PER_PANEL) return;

    int i, j;
    decode_halo_ij(bid, i, j);
    int p_src, i0, j0;
    float w00, w10, w01, w11;
    compute_halo_bilinear(p, i, j, p_src, i0, j0, w00, w10, w01, w11);

    int s00 = idx3D(k, p_src, i0, j0), s10 = idx3D(k, p_src, i0 + 1, j0);
    int s01 = idx3D(k, p_src, i0, j0 + 1), s11 = idx3D(k, p_src, i0 + 1, j0 + 1);
    int dst = idx3D(k, p, i, j);

    f1[dst] = interp4(f1, s00, s10, s01, s11, w00, w10, w01, w11);
    f2[dst] = interp4(f2, s00, s10, s01, s11, w00, w10, w01, w11);
    f3[dst] = interp4(f3, s00, s10, s01, s11, w00, w10, w01, w11);
    f4[dst] = interp4(f4, s00, s10, s01, s11, w00, w10, w01, w11);
    f5[dst] = interp4(f5, s00, s10, s01, s11, w00, w10, w01, w11);
}

extern "C" __global__ void halo_6scalars_ps_bnd_kernel(
    float* __restrict__ ps,
    float* __restrict__ f1, float* __restrict__ f2, float* __restrict__ f3,
    float* __restrict__ f4, float* __restrict__ f5, float* __restrict__ f6
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int kz  = blockIdx.z;
    int k   = kz / 6;
    int p   = kz % 6;
    if (k >= NZ || bid >= N_HALO_PER_PANEL) return;

    int i, j;
    decode_halo_ij(bid, i, j);
    int p_src, i0, j0;
    float w00, w10, w01, w11;
    compute_halo_bilinear(p, i, j, p_src, i0, j0, w00, w10, w01, w11);

    int s00_2 = idx2D(p_src, i0, j0), s10_2 = idx2D(p_src, i0 + 1, j0);
    int s01_2 = idx2D(p_src, i0, j0 + 1), s11_2 = idx2D(p_src, i0 + 1, j0 + 1);
    int dst_2 = idx2D(p, i, j);

    if (k == 0) {
        ps[dst_2] = interp4(ps, s00_2, s10_2, s01_2, s11_2, w00, w10, w01, w11);
    }

    int off = k * TOTAL_2D;
    int s00 = off + s00_2, s10 = off + s10_2, s01 = off + s01_2, s11 = off + s11_2, dst = off + dst_2;

    f1[dst] = interp4(f1, s00, s10, s01, s11, w00, w10, w01, w11);
    f2[dst] = interp4(f2, s00, s10, s01, s11, w00, w10, w01, w11);
    f3[dst] = interp4(f3, s00, s10, s01, s11, w00, w10, w01, w11);
    f4[dst] = interp4(f4, s00, s10, s01, s11, w00, w10, w01, w11);
    f5[dst] = interp4(f5, s00, s10, s01, s11, w00, w10, w01, w11);
    f6[dst] = interp4(f6, s00, s10, s01, s11, w00, w10, w01, w11);
}

extern "C" __global__ void halo_vector_bnd_kernel(
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    int n_lev
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    int kz  = blockIdx.z;
    int k   = kz / 6;
    int p   = kz % 6;
    if (k >= n_lev || bid >= N_HALO_PER_PANEL) return;

    int i, j;
    decode_halo_ij(bid, i, j);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float r2 = 1.0f + X * X + Y * Y;
    float inv_r = rsqrtf(r2);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx          * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx          * wy;

    int s00 = idx3D(k, p_src, i0, j0), s10 = idx3D(k, p_src, i0 + 1, j0);
    int s01 = idx3D(k, p_src, i0, j0 + 1), s11 = idx3D(k, p_src, i0 + 1, j0 + 1);

    float ua_cov_s = interp4(u_alpha, s00, s10, s01, s11, w00, w10, w01, w11);
    float ub_cov_s = interp4(u_beta,  s00, s10, s01, s11, w00, w10, w01, w11);

    float rs2 = 1.0f + Xs * Xs + Ys * Ys;
    float inv_rs = rsqrtf(rs2);
    float R2 = R_EARTH * R_EARTH;
    float oxs = 1.0f + Xs * Xs;
    float oys = 1.0f + Ys * Ys;

    float g11_inv_s = rs2 / (R2 * oxs);
    float g22_inv_s = rs2 / (R2 * oys);
    float g12_inv_s = (rs2 * Xs * Ys) / (R2 * oxs * oys);

    float ua_s = g11_inv_s * ua_cov_s + g12_inv_s * ub_cov_s;
    float ub_s = g12_inv_s * ua_cov_s + g22_inv_s * ub_cov_s;

    float dXs = oxs * ua_s;
    float dYs = oys * ub_s;
    float dpx, dpy, dpz;
    switch (p_src) {
        case 0: dpx =  0.0f; dpy =  dXs;  dpz =  dYs;  break;
        case 1: dpx = -dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 2: dpx =  0.0f; dpy = -dXs;  dpz =  dYs;  break;
        case 3: dpx =  dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 4: dpx = -dYs;  dpy =  dXs;  dpz =  0.0f; break;
        case 5: dpx =  dYs;  dpy =  dXs;  dpz =  0.0f; break;
    }
    float dot = cx * dpx + cy * dpy + cz * dpz;
    float dcx = (dpx - dot * cx) * inv_rs;
    float dcy = (dpy - dot * cy) * inv_rs;
    float dcz = (dpz - dot * cz) * inv_rs;

    float dX_dst, dY_dst;
    switch (p) {
        case 0: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = ( dcz - Y * dcx) /  cx; break;
        case 1: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = ( dcz - Y * dcy) /  cy; break;
        case 2: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = (-dcz - Y * dcx) /  cx; break;
        case 3: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = (-dcz - Y * dcy) /  cy; break;
        case 4: dX_dst = ( dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
        case 5: dX_dst = (-dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
    }

    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float ua_dst = dX_dst / ox;
    float ub_dst = dY_dst / oy;

    float r4 = r2 * r2;
    float g11_dst = (R2 * ox * ox * oy) / r4;
    float g22_dst = (R2 * ox * oy * oy) / r4;
    float g12_dst = -(R2 * ox * oy * X * Y) / r4;

    int idx = idx3D(k, p, i, j);
    u_alpha[idx] = g11_dst * ua_dst + g12_dst * ub_dst;
    u_beta[idx]  = g12_dst * ua_dst + g22_dst * ub_dst;
}

// ============================================================================
// Precomputed Static 2D Halo Lookup Table (Eliminates tanf/atanf/floorf/switch
// across all 90 levels & 3800+ calls per step; 11,736 entries fit in L2 cache)
// ============================================================================
constexpr int TOTAL_HALO_CELLS = 6 * N_HALO_PER_PANEL; // 11736

__device__ inline void vec_basis_transform(
    int p, float X, float Y, float cx, float cy, float cz,
    int p_src, float Xs, float Ys,
    float ua_cov_in, float ub_cov_in,
    float& ua_cov_out, float& ub_cov_out
) {
    float rs2 = 1.0f + Xs * Xs + Ys * Ys;
    float inv_rs = rsqrtf(rs2);
    float R2 = R_EARTH * R_EARTH;
    float oxs = 1.0f + Xs * Xs;
    float oys = 1.0f + Ys * Ys;

    float g11_inv_s = rs2 / (R2 * oxs);
    float g22_inv_s = rs2 / (R2 * oys);
    float g12_inv_s = (rs2 * Xs * Ys) / (R2 * oxs * oys);

    float ua_s = g11_inv_s * ua_cov_in + g12_inv_s * ub_cov_in;
    float ub_s = g12_inv_s * ua_cov_in + g22_inv_s * ub_cov_in;

    float dXs = oxs * ua_s;
    float dYs = oys * ub_s;
    float dpx, dpy, dpz;
    switch (p_src) {
        case 0: dpx =  0.0f; dpy =  dXs;  dpz =  dYs;  break;
        case 1: dpx = -dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 2: dpx =  0.0f; dpy = -dXs;  dpz =  dYs;  break;
        case 3: dpx =  dXs;  dpy =  0.0f; dpz =  dYs;  break;
        case 4: dpx = -dYs;  dpy =  dXs;  dpz =  0.0f; break;
        case 5: dpx =  dYs;  dpy =  dXs;  dpz =  0.0f; break;
    }
    float dot = cx * dpx + cy * dpy + cz * dpz;
    float dcx = (dpx - dot * cx) * inv_rs;
    float dcy = (dpy - dot * cy) * inv_rs;
    float dcz = (dpz - dot * cz) * inv_rs;

    float dX_dst, dY_dst;
    switch (p) {
        case 0: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = ( dcz - Y * dcx) /  cx; break;
        case 1: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = ( dcz - Y * dcy) /  cy; break;
        case 2: dX_dst = ( dcy - X * dcx) /  cx; dY_dst = (-dcz - Y * dcx) /  cx; break;
        case 3: dX_dst = (-dcx - X * dcy) /  cy; dY_dst = (-dcz - Y * dcy) /  cy; break;
        case 4: dX_dst = ( dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
        case 5: dX_dst = (-dcy - X * dcz) /  cz; dY_dst = (-dcx - Y * dcz) /  cz; break;
    }

    float r2 = 1.0f + X * X + Y * Y;
    float r4 = r2 * r2;
    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float ua_dst = dX_dst / ox;
    float ub_dst = dY_dst / oy;

    float g11_dst = (R2 * ox * ox * oy) / r4;
    float g22_dst = (R2 * ox * oy * oy) / r4;
    float g12_dst = -(R2 * ox * oy * X * Y) / r4;

    ua_cov_out = g11_dst * ua_dst + g12_dst * ub_dst;
    ub_cov_out = g12_dst * ua_dst + g22_dst * ub_dst;
}

extern "C" __global__ void init_halo_tables_kernel(
    int* __restrict__ h_dst2,
    int* __restrict__ h_s00, int* __restrict__ h_s10,
    int* __restrict__ h_s01, int* __restrict__ h_s11,
    float* __restrict__ h_w00, float* __restrict__ h_w10,
    float* __restrict__ h_w01, float* __restrict__ h_w11,
    float* __restrict__ h_m00, float* __restrict__ h_m01,
    float* __restrict__ h_m10, float* __restrict__ h_m11
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int p   = tid / N_HALO_PER_PANEL;
    int bid = tid - p * N_HALO_PER_PANEL;
    int i, j;
    decode_halo_ij(bid, i, j);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    h_dst2[tid] = idx2D(p, i, j);
    h_s00[tid]  = idx2D(p_src, i0,     j0    );
    h_s10[tid]  = idx2D(p_src, i0 + 1, j0    );
    h_s01[tid]  = idx2D(p_src, i0,     j0 + 1);
    h_s11[tid]  = idx2D(p_src, i0 + 1, j0 + 1);

    h_w00[tid]  = (1.0f - wx) * (1.0f - wy);
    h_w10[tid]  = wx          * (1.0f - wy);
    h_w01[tid]  = (1.0f - wx) * wy;
    h_w11[tid]  = wx          * wy;

    float m00, m10, m01, m11;
    vec_basis_transform(p, X, Y, cx, cy, cz, p_src, Xs, Ys, 1.0f, 0.0f, m00, m10);
    vec_basis_transform(p, X, Y, cx, cy, cz, p_src, Xs, Ys, 0.0f, 1.0f, m01, m11);
    h_m00[tid] = m00; h_m01[tid] = m01;
    h_m10[tid] = m10; h_m11[tid] = m11;
}

extern "C" __global__ void halo_scalar_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    float* __restrict__ field,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2 = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        field[off + dst2] = interp4(field, off + s00, off + s10, off + s01, off + s11, w00, w10, w01, w11);
    }
}

extern "C" __global__ void halo_hydro_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    hydro_t* __restrict__ field,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2 = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        st_hydro(field, off + dst2, interp4(field, off + s00, off + s10, off + s01, off + s11, w00, w10, w01, w11));
    }
}

extern "C" __global__ void halo_5scalars_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    float* __restrict__ f1, float* __restrict__ f2, float* __restrict__ f3,
    float* __restrict__ f4, float* __restrict__ f5,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2 = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        int i00 = off + s00, i10 = off + s10, i01 = off + s01, i11 = off + s11, idst = off + dst2;
        f1[idst] = interp4(f1, i00, i10, i01, i11, w00, w10, w01, w11);
        f2[idst] = interp4(f2, i00, i10, i01, i11, w00, w10, w01, w11);
        f3[idst] = interp4(f3, i00, i10, i01, i11, w00, w10, w01, w11);
        f4[idst] = interp4(f4, i00, i10, i01, i11, w00, w10, w01, w11);
        f5[idst] = interp4(f5, i00, i10, i01, i11, w00, w10, w01, w11);
    }
}

extern "C" __global__ void halo_6scalars_ps_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    float* __restrict__ ps,
    float* __restrict__ f1, float* __restrict__ f2,
    hydro_t* __restrict__ f3, hydro_t* __restrict__ f4,
    hydro_t* __restrict__ f5, hydro_t* __restrict__ f6
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2 = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];

    if (blockIdx.y == 0) {
        ps[dst2] = interp4(ps, s00, s10, s01, s11, w00, w10, w01, w11);
    }

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < NZ) ? (k_start + 6) : NZ;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        int i00 = off + s00, i10 = off + s10, i01 = off + s01, i11 = off + s11, idst = off + dst2;
        f1[idst] = interp4(f1, i00, i10, i01, i11, w00, w10, w01, w11);
        f2[idst] = interp4(f2, i00, i10, i01, i11, w00, w10, w01, w11);
        st_hydro(f3, idst, interp4(f3, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(f4, idst, interp4(f4, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(f5, idst, interp4(f5, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(f6, idst, interp4(f6, i00, i10, i01, i11, w00, w10, w01, w11));
    }
}

extern "C" __global__ void halo_vector_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    const float* __restrict__ h_m00, const float* __restrict__ h_m01,
    const float* __restrict__ h_m10, const float* __restrict__ h_m11,
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2 = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];
    float m00 = h_m00[tid], m01 = h_m01[tid], m10 = h_m10[tid], m11 = h_m11[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        int i00 = off + s00, i10 = off + s10, i01 = off + s01, i11 = off + s11, idst = off + dst2;
        float ua_s = interp4(u_alpha, i00, i10, i01, i11, w00, w10, w01, w11);
        float ub_s = interp4(u_beta,  i00, i10, i01, i11, w00, w10, w01, w11);
        u_alpha[idst] = m00 * ua_s + m01 * ub_s;
        u_beta[idst]  = m10 * ua_s + m11 * ub_s;
    }
}

// ============================================================================
// 4th-Order Bicubic Lagrange Cubed-Sphere Seam Exchange (Phase 1A)
// Eliminates O(da^2) -> O(da) seam accuracy degradation & wavenumber-4 grid
// imprinting on smooth dynamical fields (ps, theta, div_3d, ua, ub) while
// keeping strictly monotone clamped bilinear on moisture & hydrometeors.
// Compact 2D table: 5 arrays x TOTAL_HALO_CELLS (~0.46 MB at C320!).
// ============================================================================
__device__ inline float interp16_cubic_or_bilin(
    const float* __restrict__ f,
    int k_off,
    int p_src, int i0, int j0,
    float wx, float wy
) {
    // Use exact 4x4 cubic Lagrange whenever all 16 source cells are strictly interior [0..N_CUBE-1]
    if (i0 >= 1 && i0 <= N_CUBE - 3 && j0 >= 1 && j0 <= N_CUBE - 3) {
        float lx0 = (-1.0f / 6.0f) * wx * (wx - 1.0f) * (wx - 2.0f);
        float lx1 =  0.5f          * (wx + 1.0f) * (wx - 1.0f) * (wx - 2.0f);
        float lx2 = -0.5f          * (wx + 1.0f) * wx * (wx - 2.0f);
        float lx3 = ( 1.0f / 6.0f) * (wx + 1.0f) * wx * (wx - 1.0f);

        float ly0 = (-1.0f / 6.0f) * wy * (wy - 1.0f) * (wy - 2.0f);
        float ly1 =  0.5f          * (wy + 1.0f) * (wy - 1.0f) * (wy - 2.0f);
        float ly2 = -0.5f          * (wy + 1.0f) * wy * (wy - 2.0f);
        float ly3 = ( 1.0f / 6.0f) * (wy + 1.0f) * wy * (wy - 1.0f);

        int base = k_off + p_src * PANEL_SIZE + (j0 - 1 + HALO) * N_STRIDE + (i0 - 1 + HALO);
        float r0 = lx0 * f[base]                  + lx1 * f[base + 1]                  + lx2 * f[base + 2]                  + lx3 * f[base + 3];
        int b1 = base + N_STRIDE;
        float r1 = lx0 * f[b1]                    + lx1 * f[b1 + 1]                    + lx2 * f[b1 + 2]                    + lx3 * f[b1 + 3];
        int b2 = b1 + N_STRIDE;
        float r2 = lx0 * f[b2]                    + lx1 * f[b2 + 1]                    + lx2 * f[b2 + 2]                    + lx3 * f[b2 + 3];
        int b3 = b2 + N_STRIDE;
        float r3 = lx0 * f[b3]                    + lx1 * f[b3 + 1]                    + lx2 * f[b3 + 2]                    + lx3 * f[b3 + 3];
        return ly0 * r0 + ly1 * r1 + ly2 * r2 + ly3 * r3;
    }
    int base = k_off + idx2D(p_src, i0, j0);
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx          * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx          * wy;
    return w00 * f[base] + w10 * f[base + 1] + w01 * f[base + N_STRIDE] + w11 * f[base + N_STRIDE + 1];
}

extern "C" __global__ void init_halo_cubic_table_kernel(
    int*   __restrict__ h_psrc,
    int*   __restrict__ h_i0,
    int*   __restrict__ h_j0,
    float* __restrict__ h_wx,
    float* __restrict__ h_wy
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int p   = tid / N_HALO_PER_PANEL;
    int bid = tid - p * N_HALO_PER_PANEL;
    int i, j;
    decode_halo_ij(bid, i, j);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);

    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    h_psrc[tid] = p_src;
    h_i0[tid]   = i0;
    h_j0[tid]   = j0;
    h_wx[tid]   = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    h_wy[tid]   = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);
}

extern "C" __global__ void halo_scalar_cubic_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_psrc,
    const int* __restrict__ h_i0,
    const int* __restrict__ h_j0,
    const float* __restrict__ h_wx,
    const float* __restrict__ h_wy,
    float* __restrict__ field,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2  = h_dst2[tid];
    int p_src = h_psrc[tid], i0 = h_i0[tid], j0 = h_j0[tid];
    float wx  = h_wx[tid],   wy = h_wy[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        field[off + dst2] = interp16_cubic_or_bilin(field, off, p_src, i0, j0, wx, wy);
    }
}

extern "C" __global__ void halo_6scalars_ps_cubic_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_s00, const int* __restrict__ h_s10,
    const int* __restrict__ h_s01, const int* __restrict__ h_s11,
    const float* __restrict__ h_w00, const float* __restrict__ h_w10,
    const float* __restrict__ h_w01, const float* __restrict__ h_w11,
    const int* __restrict__ h_psrc,
    const int* __restrict__ h_i0,
    const int* __restrict__ h_j0,
    const float* __restrict__ h_wx,
    const float* __restrict__ h_wy,
    float* __restrict__ ps,
    float* __restrict__ th, float* __restrict__ qv,
    hydro_t* __restrict__ qc, hydro_t* __restrict__ qi,
    hydro_t* __restrict__ qr, hydro_t* __restrict__ qs
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2  = h_dst2[tid];
    int s00 = h_s00[tid], s10 = h_s10[tid], s01 = h_s01[tid], s11 = h_s11[tid];
    float w00 = h_w00[tid], w10 = h_w10[tid], w01 = h_w01[tid], w11 = h_w11[tid];
    int p_src = h_psrc[tid], i0 = h_i0[tid], j0 = h_j0[tid];
    float wx  = h_wx[tid],   wy = h_wy[tid];

    if (blockIdx.y == 0) {
        ps[dst2] = interp16_cubic_or_bilin(ps, 0, p_src, i0, j0, wx, wy);
    }

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < NZ) ? (k_start + 6) : NZ;
    for (int k = k_start; k < k_end; ++k) {
        int off = k * TOTAL_2D;
        int i00 = off + s00, i10 = off + s10, i01 = off + s01, i11 = off + s11, idst = off + dst2;
        th[idst] = interp16_cubic_or_bilin(th, off, p_src, i0, j0, wx, wy);
        // Moisture & hydrometeors stay strictly monotone clamped bilinear (zero negative undershoots!)
        qv[idst] = interp4(qv, i00, i10, i01, i11, w00, w10, w01, w11);
        st_hydro(qc, idst, interp4(qc, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(qi, idst, interp4(qi, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(qr, idst, interp4(qr, i00, i10, i01, i11, w00, w10, w01, w11));
        st_hydro(qs, idst, interp4(qs, i00, i10, i01, i11, w00, w10, w01, w11));
    }
}

extern "C" __global__ void halo_vector_cubic_tbl_kernel(
    const int* __restrict__ h_dst2,
    const int* __restrict__ h_psrc,
    const int* __restrict__ h_i0,
    const int* __restrict__ h_j0,
    const float* __restrict__ h_wx,
    const float* __restrict__ h_wy,
    const float* __restrict__ h_m00, const float* __restrict__ h_m01,
    const float* __restrict__ h_m10, const float* __restrict__ h_m11,
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    int n_lev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= TOTAL_HALO_CELLS) return;

    int dst2  = h_dst2[tid];
    int p_src = h_psrc[tid], i0 = h_i0[tid], j0 = h_j0[tid];
    float wx  = h_wx[tid],   wy = h_wy[tid];
    float m00 = h_m00[tid], m01 = h_m01[tid], m10 = h_m10[tid], m11 = h_m11[tid];

    int k_start = blockIdx.y * 6;
    int k_end   = (k_start + 6 < n_lev) ? (k_start + 6) : n_lev;
    for (int k = k_start; k < k_end; ++k) {
        int off  = k * TOTAL_2D;
        int idst = off + dst2;
        float ua_s = interp16_cubic_or_bilin(u_alpha, off, p_src, i0, j0, wx, wy);
        float ub_s = interp16_cubic_or_bilin(u_beta,  off, p_src, i0, j0, wx, wy);
        u_alpha[idst] = m00 * ua_s + m01 * ub_s;
        u_beta[idst]  = m10 * ua_s + m11 * ub_s;
    }
}

// =============================================================================
// Phase 2A: Ocean Coastal-Safe Halo Exchange Kernels (Zero Land/Sub-Bottom Bleed)
// =============================================================================

// 1. Nearest-neighbor 2D halo exchange for discrete ocean_mask & bathy_h
// (avoids fractional mask smearing and bathymetry/dz_3d mismatch across panel seams)
extern "C" __global__ void halo_nearest_ocean_grid_2d_kernel(
    float* __restrict__ ocean_mask,
    float* __restrict__ bathy_h
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha), Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);
    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    int inr = static_cast<int>(rintf((atanf(Xs) + 0.25f * PI) / d_angle - 0.5f));
    int jnr = static_cast<int>(rintf((atanf(Ys) + 0.25f * PI) / d_angle - 0.5f));
    inr = inr < 0 ? 0 : (inr > N_CUBE - 1 ? N_CUBE - 1 : inr);
    jnr = jnr < 0 ? 0 : (jnr > N_CUBE - 1 ? N_CUBE - 1 : jnr);

    int dst = idx2D(p, i, j);
    int src = idx2D(p_src, inr, jnr);
    ocean_mask[dst] = (ocean_mask[src] > 0.5f) ? 1.0f : 0.0f;
    bathy_h[dst]    = bathy_h[src];
}

// 2. Wet-masked coastal scalar halo exchange (2D when k_bot == nullptr & n_lev == 1, else 3D)
// Normalizes bilinear weights strictly over wet source neighbors so frozen t=0 land/sub-bottom
// values NEVER bleed into live coastal ocean tracers, density, pressure, or SSH!
extern "C" __global__ void halo_scalar_wet_3d_kernel(
    float*       __restrict__ field,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k  = kz / 6;
    int p  = kz % 6;

    if (k >= n_lev || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha), Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);
    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;
    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx          * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx          * wy;

    int s00 = idx2D(p_src, i0,     j0);
    int s10 = idx2D(p_src, i0 + 1, j0);
    int s01 = idx2D(p_src, i0,     j0 + 1);
    int s11 = idx2D(p_src, i0 + 1, j0 + 1);

    auto is_src_wet = [&](int s2) -> float {
        if (ocean_mask[s2] <= 0.5f) return 0.0f;
        if (k_bot != nullptr && k > k_bot[s2]) return 0.0f;
        return 1.0f;
    };

    float m00 = is_src_wet(s00);
    float m10 = is_src_wet(s10);
    float m01 = is_src_wet(s01);
    float m11 = is_src_wet(s11);

    int off = k * TOTAL_2D;
    float f00 = field[off + s00];
    float f10 = field[off + s10];
    float f01 = field[off + s01];
    float f11 = field[off + s11];

    float w_wet = w00 * m00 + w10 * m10 + w01 * m01 + w11 * m11;
    float val;
    if (w_wet > 1.0e-6f) {
        val = (w00 * m00 * f00 + w10 * m10 * f10 + w01 * m01 * f01 + w11 * m11 * f11) / w_wet;
    } else {
        // All 4 source cells are dry/sub-bottom: smooth fallback keeps sub-bottom p_hydro continuous
        val = w00 * f00 + w10 * f10 + w01 * f01 + w11 * f11;
    }
    field[off + idx2D(p, i, j)] = val;
}

// =============================================================================
// Phase 2B: Rank-2 Symmetric Tensor Halo Exchange (Exact 2*theta Seam Rotation)
// Rotates orthonormal sea-ice stress invariants (sig1 = s11+s22, sig2 = s11-s22, sig12)
// across cubed-sphere seams (including exact sign flip across Polar Panels 4 & 5)
// using wet-masked bilinear weights so land never bleeds into coastal ice stress.
// =============================================================================
__device__ inline void panel_orthonormal_frame(
    int p, float cx, float cy, float cz,
    float& e1x, float& e1y, float& e1z,
    float& e2x, float& e2y, float& e2z
) {
    // Tangent vector along +alpha (+X) for each right-handed gnomonic panel
    float vx = 0.0f, vy = 0.0f, vz = 0.0f;
    switch (p) {
        case 0: vx =  0.0f; vy =  1.0f; vz = 0.0f; break;
        case 1: vx = -1.0f; vy =  0.0f; vz = 0.0f; break;
        case 2: vx =  0.0f; vy = -1.0f; vz = 0.0f; break;
        case 3: vx =  1.0f; vy =  0.0f; vz = 0.0f; break;
        case 4: vx =  0.0f; vy =  1.0f; vz = 0.0f; break;
        case 5: vx =  0.0f; vy =  1.0f; vz = 0.0f; break;
    }
    float dot = vx * cx + vy * cy + vz * cz;
    float t1x = vx - dot * cx;
    float t1y = vy - dot * cy;
    float t1z = vz - dot * cz;
    float inv_n = rsqrtf(fmaxf(t1x * t1x + t1y * t1y + t1z * t1z, 1.0e-30f));
    e1x = t1x * inv_n;
    e1y = t1y * inv_n;
    e1z = t1z * inv_n;
    // Right-handed orthogonal second basis vector e2 = c x e1
    e2x = cy * e1z - cz * e1y;
    e2y = cz * e1x - cx * e1z;
    e2z = cx * e1y - cy * e1x;
}

extern "C" __global__ void halo_sym_tensor_2d_kernel(
    float*       __restrict__ sig1,
    float*       __restrict__ sig2,
    float*       __restrict__ sig12,
    const float* __restrict__ ocean_mask
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha), Y = tanf(beta);
    float inv_r = rsqrtf(1.0f + X * X + Y * Y);
    float cx, cy, cz;
    switch (p) {
        case 0: cx =  inv_r;     cy =  X * inv_r; cz =  Y * inv_r; break;
        case 1: cx = -X * inv_r; cy =  inv_r;     cz =  Y * inv_r; break;
        case 2: cx = -inv_r;     cy = -X * inv_r; cz =  Y * inv_r; break;
        case 3: cx =  X * inv_r; cy = -inv_r;     cz =  Y * inv_r; break;
        case 4: cx = -Y * inv_r; cy =  X * inv_r; cz =  inv_r;     break;
        case 5: cx =  Y * inv_r; cy =  X * inv_r; cz = -inv_r;     break;
    }

    float ax = fabsf(cx), ay = fabsf(cy), az = fabsf(cz);
    int p_src;
    float Xs, Ys;
    if (ax >= ay && ax >= az) {
        if (cx > 0.0f) { p_src = 0; Xs =  cy / cx; Ys =  cz / cx; }
        else           { p_src = 2; Xs =  cy / cx; Ys = -cz / cx; }
    } else if (ay >= ax && ay >= az) {
        if (cy > 0.0f) { p_src = 1; Xs = -cx / cy; Ys =  cz / cy; }
        else           { p_src = 3; Xs = -cx / cy; Ys = -cz / cy; }
    } else {
        if (cz > 0.0f) { p_src = 4; Xs =  cy / cz; Ys = -cx / cz; }
        else           { p_src = 5; Xs = -cy / cz; Ys = -cx / cz; }
    }

    float fi = (atanf(Xs) + 0.25f * PI) / d_angle - 0.5f;
    float fj = (atanf(Ys) + 0.25f * PI) / d_angle - 0.5f;
    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    i0 = i0 < 0 ? 0 : (i0 > N_CUBE - 2 ? N_CUBE - 2 : i0);
    j0 = j0 < 0 ? 0 : (j0 > N_CUBE - 2 ? N_CUBE - 2 : j0);

    float wx = fminf(fmaxf(fi - static_cast<float>(i0), 0.0f), 1.0f);
    float wy = fminf(fmaxf(fj - static_cast<float>(j0), 0.0f), 1.0f);

    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx          * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx          * wy;

    int s00 = idx2D(p_src, i0,     j0);
    int s10 = idx2D(p_src, i0 + 1, j0);
    int s01 = idx2D(p_src, i0,     j0 + 1);
    int s11 = idx2D(p_src, i0 + 1, j0 + 1);

    float m00 = (ocean_mask[s00] > 0.5f) ? 1.0f : 0.0f;
    float m10 = (ocean_mask[s10] > 0.5f) ? 1.0f : 0.0f;
    float m01 = (ocean_mask[s01] > 0.5f) ? 1.0f : 0.0f;
    float m11 = (ocean_mask[s11] > 0.5f) ? 1.0f : 0.0f;

    float w_wet = w00 * m00 + w10 * m10 + w01 * m01 + w11 * m11;
    int dst = idx2D(p, i, j);
    if (w_wet <= 1.0e-6f) {
        sig1[dst]  = 0.0f;
        sig2[dst]  = 0.0f;
        sig12[dst] = 0.0f;
        return;
    }

    float inv_w = 1.0f / w_wet;
    float a00 = w00 * m00 * inv_w, a10 = w10 * m10 * inv_w;
    float a01 = w01 * m01 * inv_w, a11 = w11 * m11 * inv_w;

    float s1_src  = a00 * sig1[s00]  + a10 * sig1[s10]  + a01 * sig1[s01]  + a11 * sig1[s11];
    float s2_src  = a00 * sig2[s00]  + a10 * sig2[s10]  + a01 * sig2[s01]  + a11 * sig2[s11];
    float s12_src = a00 * sig12[s00] + a10 * sig12[s10] + a01 * sig12[s01] + a11 * sig12[s11];

    // Exact 2D tangent-plane rotation angle theta between src and dst orthonormal frames
    float d1x, d1y, d1z, d2x, d2y, d2z;
    float r1x, r1y, r1z, r2x, r2y, r2z;
    panel_orthonormal_frame(p,     cx, cy, cz, d1x, d1y, d1z, d2x, d2y, d2z);
    panel_orthonormal_frame(p_src, cx, cy, cz, r1x, r1y, r1z, r2x, r2y, r2z);

    float cos_t = d1x * r1x + d1y * r1y + d1z * r1z;
    float sin_t = d1x * r2x + d1y * r2y + d1z * r2z;
    float cos_2t = 2.0f * cos_t * cos_t - 1.0f;
    float sin_2t = 2.0f * sin_t * cos_t;

    // Exact rank-2 symmetric tensor transformation: S_dst = R(theta) S_src R(theta)^T
    sig1[dst]  = s1_src;
    sig2[dst]  =  cos_2t * s2_src + 2.0f * sin_2t * s12_src;
    sig12[dst] = -0.5f * sin_2t * s2_src + cos_2t * s12_src;
}
