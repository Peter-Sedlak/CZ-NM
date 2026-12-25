// src/phys/phys_held_suarez.cu - Held-Suarez (1994) Benchmark Forcing for General Circulation
// Implements Newtonian thermal relaxation and boundary-layer Rayleigh friction
// adapted to Simmons & Burridge (1981) Hybrid sigma-p Coordinates.
#include "common.cuh"

extern "C" __global__ void held_suarez_forcing_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    float* __restrict__ theta,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float dt,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float lat_rad = lat[idx2];
    float sin_lat = sinf(lat_rad);
    float cos_lat = cosf(lat_rad);
    float ps_val  = ps[idx2];

    const float k_f = 1.0f / 86400.0f;           // 1.0 day^-1 surface Rayleigh friction
    const float k_a = 1.0f / (40.0f * 86400.0f); // 40 days^-1 radiative relaxation
    const float k_s = 1.0f / (4.0f * 86400.0f);  // 4 days^-1 boundary-layer relaxation
    const float sigma_b = 0.70f;
    const float T_strat = 200.0f;
    const float delta_T_y = 60.0f;
    const float delta_th_z = 10.0f;

    float cos2 = cos_lat * cos_lat;
    float cos4 = cos2 * cos2;
    float sin2 = sin_lat * sin_lat;

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);

        // 1. Layer pressure and effective sigma
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_mid = 0.5f * (p_top + p_bot);
        float sig_mid = p_mid / ps_val;

        // 2. Rayleigh momentum friction in boundary layer (sigma > sigma_b)
        if (sig_mid > sigma_b) {
            float w_sig = (sig_mid - sigma_b) / (1.0f - sigma_b);
            float kv = k_f * w_sig;
            float damp = 1.0f / (1.0f + dt * kv);
            ua[idx3] *= damp;
            ub[idx3] *= damp;
        }

        // 3. Held-Suarez analytical radiative equilibrium temperature T_eq
        float p_ratio = p_mid / P_REF;
        float exner = powf(p_ratio, KAPPA);

        float T_eq = (315.0f - delta_T_y * sin2 - delta_th_z * logf(p_ratio) * cos2) * exner;
        T_eq = fmaxf(T_strat, T_eq);

        float th_eq = T_eq / exner;

        // 4. Newtonian thermal relaxation (unconditionally stable implicit update)
        float w_kt = (sig_mid > sigma_b) ? ((sig_mid - sigma_b) / (1.0f - sigma_b)) : 0.0f;
        float kT = k_a + (k_s - k_a) * w_kt * cos4;

        float th_old = theta[idx3];
        theta[idx3] = (th_old + dt * kT * th_eq) / (1.0f + dt * kT);
    }
}

// 5. Rekonstrukce fyzikální zonální (u_lon) a meridionální (v_lat) složky větru z kovariantních (ua, ub)
extern "C" __global__ void reconstruct_wind_kernel(
    const float* __restrict__ ua_cov,
    const float* __restrict__ ub_cov,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ lon,
    const float* __restrict__ lat,
    float* __restrict__ u_lon_out,
    float* __restrict__ v_lat_out,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= n_lev || i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float alpha = -0.25f * PI + (static_cast<float>(i) + 0.5f) * d_angle;
    float beta  = -0.25f * PI + (static_cast<float>(j) + 0.5f) * d_angle;

    float X = tanf(alpha);
    float Y = tanf(beta);
    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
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

    float u1 = ua_cov[idx3];
    float u2 = ub_cov[idx3];

    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    float ua_cnt = g11i * u1 + g12i * u2;
    float ub_cnt = g12i * u1 + g22i * u2;

    float dX = ua_cnt * ox;
    float dY = ub_cnt * oy;

    float dCx = 0.0f, dCy = 0.0f, dCz = 0.0f;
    switch (p) {
        case 0: dCy =  dX; dCz =  dY; break;
        case 1: dCx = -dX; dCz =  dY; break;
        case 2: dCy = -dX; dCz =  dY; break;
        case 3: dCx =  dX; dCz =  dY; break;
        case 4: dCx = -dY; dCy =  dX; break;
        case 5: dCx =  dY; dCy =  dX; break;
    }

    float XYdot = X * dX + Y * dY;
    float dcx = (dCx - cx * XYdot) * inv_r;
    float dcy = (dCy - cy * XYdot) * inv_r;
    float dcz = (dCz - cz * XYdot) * inv_r;

    float lam = lon[idx2];
    float phi_val = lat[idx2];

    float sin_lam = sinf(lam);
    float cos_lam = cosf(lam);
    float sin_phi = sinf(phi_val);
    float cos_phi = cosf(phi_val);

    float vx = R_EARTH * dcx;
    float vy = R_EARTH * dcy;
    float vz = R_EARTH * dcz;

    float u_lon = -vx * sin_lam + vy * cos_lam;
    float v_lat = -sin_phi * (vx * cos_lam + vy * sin_lam) + vz * cos_phi;

    u_lon_out[idx3] = u_lon;
    v_lat_out[idx3] = v_lat;
}
