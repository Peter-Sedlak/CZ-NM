// src/init_cases.cu - Inicializace 3D atmosfery s Hybridnimi sigma-p souradnicemi
#include "common.cuh"

// Ice-aware saturation specific humidity (prevents initial ice supersaturation shock in micro_5class_k)
__device__ inline float calc_qsat_init(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -85.0f), 50.0f);
    float es;
    if (Tc >= 0.0f) {
        es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    } else {
        // Murphy-Koop / Murray saturation over ice (matches esat_ice in phys_micro.cu)
        es = 611.2f * expf((22.514f * Tc) / (Tc + 273.48f));
    }
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

// Smooth vertical jet profile peaking at eta = 0.25 (~250 hPa) and closing to 0 at model top (eta = 0)
__device__ inline float jet_vertical_profile(float eta) {
    float eta_clamped = fminf(fmaxf(eta, 0.0f), 1.0f);
    if (eta_clamped >= 0.25f) {
        float eta_v = (0.5f * PI) * (eta_clamped - 0.25f);
        float c = cosf(eta_v);
        return c * sqrtf(fmaxf(c, 0.0f));
    } else {
        // Smooth half-cosine taper in stratosphere from eta=0.25 down to eta=0.0
        float s = eta_clamped / 0.25f;
        return s * s * (3.0f - 2.0f * s);
    }
}

// Jet geopotential perturbation Phi_jet(p, cos_lat) in exact gradient-wind balance
__device__ inline float analytical_phi_jet(float p, float cos_lat) {
    float eta_p = (p - P_TOP) / (P_REF - P_TOP);
    const float U_amp = 30.0f / 0.185903f;
    float U_sig = U_amp * jet_vertical_profile(eta_p);

    float c2 = cos_lat * cos_lat;
    float c4 = c2 * c2;
    float c6 = c4 * c2;
    float c8 = c4 * c4;
    float c10 = c8 * c2;

    return 2.0f * OMEGA * R_EARTH * U_sig * (0.25f * c4 - (1.0f / 6.0f) * c6 - (0.5f / 12.0f))
         + (U_sig * U_sig) * (-(1.0f / 6.0f) * c6 + 0.25f * c8 - 0.1f * c10 + (0.5f / 60.0f));
}

// Mean + Jet Geopotential Phi(p, cos_lat) with C1-continuous isothermal stratosphere above P_TROP = 220 hPa
__device__ inline float analytical_phi_pressure(float p, float cos_lat) {
    const float T0     = 288.0f;
    const float GAMMA  = 0.005f;
    const float P_TROP = 22000.0f; // 220 hPa tropopause
    const float exp_val = (RD * GAMMA) / GRAV;

    float phi_mean;
    if (p >= P_TROP) {
        phi_mean = (GRAV * T0 / GAMMA) * (1.0f - powf(p / P_REF, exp_val));
    } else {
        float t_trop   = T0 * powf(P_TROP / P_REF, exp_val); // ~229.8 K isothermal stratosphere
        float phi_trop = (GRAV * T0 / GAMMA) * (1.0f - (t_trop / T0));
        phi_mean = phi_trop + RD * t_trop * logf(P_TROP / fmaxf(p, 1.0f));
    }

    return phi_mean + analytical_phi_jet(p, cos_lat);
}

// Exact inversion of Phi(ps, cos_lat) = g * h_surf so mountain columns have zero barotropic PGF shock
__device__ inline float solve_balanced_ps(float h_surf, float cos_lat) {
    const float T0      = 288.0f;
    const float GAMMA   = 0.005f;
    const float inv_exp = GRAV / (RD * GAMMA);

    float ps_local = P_REF;
    for (int iter = 0; iter < 5; ++iter) {
        float phi_j = analytical_phi_jet(ps_local, cos_lat);
        float h_eff = h_surf - (phi_j / GRAV);
        ps_local = P_REF * powf(fmaxf(1.0f - (GAMMA * h_eff) / T0, 0.05f), inv_exp);
    }
    return ps_local;
}

extern "C" __global__ void init_baroclinic_3d_kernel(
    float* __restrict__ ps,
    float* __restrict__ phis,
    const float* __restrict__ h_topo,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    int enable_moisture,
    float pert_amp,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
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

    int idx2 = idx2D(p, i, j);
    float sin_lat = cz;
    float cos_lat = sqrtf(fmaxf(1.0f - sin_lat * sin_lat, 0.0f));
    float lat_val = asinf(fminf(fmaxf(cz, -1.0f), 1.0f));

    float h_surf = h_topo[idx2];
    phis[idx2]   = GRAV * h_surf;

    float ps_local = solve_balanced_ps(h_surf, cos_lat);
    ps[idx2] = ps_local;

    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float R2 = R_EARTH * R_EARTH;
    float r4 = r2 * r2;
    float g11 = (R2 * ox * ox * oy) / r4;
    float g22 = (R2 * ox * oy * oy) / r4;
    float g12 = -(R2 * ox * oy * X * Y) / r4;

    const float U_amp = 30.0f / 0.185903f;

    for (int k = 0; k < NZ; ++k) {
        float p_top = A_half[k]     + B_half[k]     * ps_local;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_local;
        float p_mid = 0.5f * (p_top + p_bot);

        float phi_top = analytical_phi_pressure(p_top, cos_lat);
        float phi_bot = analytical_phi_pressure(p_bot, cos_lat);

        float ln_p_ratio = logf(p_bot / p_top);
        float Tv_target  = (phi_top - phi_bot) / (RD * ln_p_ratio);
        float exner_k    = powf(p_mid / P_REF, KAPPA);

        float T_k = Tv_target;
        float q_init = 0.0f;

        if (enable_moisture != 0 && p_mid > 22000.0f) {
            float sig_mid = fmaxf((p_mid - 22000.0f) / fmaxf(ps_local - 22000.0f, 1000.0f), 0.0f);
            float lat_deg_abs = fabsf(lat_val) * (180.0f / PI);
            float lat_weight  = expf(-((lat_deg_abs - 45.0f) * (lat_deg_abs - 45.0f)) / (35.0f * 35.0f));
            float rh_profile  = (0.40f + 0.35f * lat_weight) * powf(sig_mid, 1.5f);

            for (int iter = 0; iter < 3; ++iter) {
                q_init = rh_profile * calc_qsat_init(T_k, p_mid);
                T_k    = Tv_target / (1.0f + 0.608f * q_init);
            }
        }

        int idx3 = idx3D(k, p, i, j);
        theta[idx3] = T_k / exner_k;
        qv[idx3]    = q_init;

        float eta_mid = (p_mid - P_TOP) / (P_REF - P_TOP);
        float U_sig = U_amp * jet_vertical_profile(eta_mid);
        float u_bg  = U_sig * (cos_lat * cos_lat * cos_lat) * (sin_lat * sin_lat);

        float u_pert = 0.0f;
        if (pert_amp > 0.0f) {
            float lon_val = atan2f(cy, cx);
            const float lon0 = 20.0f * (PI / 180.0f);
            const float lat0 = 40.0f * (PI / 180.0f);
            const float Rp   = R_EARTH / 10.0f;

            float cos_dist = sin_lat * sinf(lat0) + cos_lat * cosf(lat0) * cosf(lon_val - lon0);
            cos_dist = fminf(fmaxf(cos_dist, -1.0f), 1.0f);
            float dist = R_EARTH * acosf(cos_dist);

            u_pert = pert_amp * expf(-(dist / Rp) * (dist / Rp));
        }

        float u_tot = u_bg + u_pert;
        float omega_wind = u_tot / (R_EARTH * fmaxf(cos_lat, 1.0e-5f));

        float dcx = -omega_wind * cy;
        float dcy =  omega_wind * cx;
        float dcz =  0.0f;

        float dX, dY;
        switch (p) {
            case 0: dX = ( dcy - X * dcx) /  cx; dY = ( dcz - Y * dcx) /  cx; break;
            case 1: dX = (-dcx - X * dcy) /  cy; dY = ( dcz - Y * dcy) /  cy; break;
            case 2: dX = ( dcy - X * dcx) /  cx; dY = (-dcz - Y * dcx) /  cx; break;
            case 3: dX = (-dcx - X * dcy) /  cy; dY = (-dcz - Y * dcy) /  cy; break;
            case 4: dX = ( dcy - X * dcz) /  cz; dY = (-dcx - Y * dcz) /  cz; break;
            case 5: dX = (-dcy - X * dcz) /  cz; dY = (-dcx - Y * dcz) /  cz; break;
        }

        float ua = dX / ox;
        float ub = dY / oy;
        u_alpha[idx3] = g11 * ua + g12 * ub;
        u_beta[idx3]  = g12 * ua + g22 * ub;
    }
}

extern "C" __global__ void init_earth_climatology_kernel(
    float* __restrict__ ps,
    float* __restrict__ phis,
    const float* __restrict__ h_topo,
    const float* __restrict__ landmask,
    float* __restrict__ theta,
    float* __restrict__ qv,
    float* __restrict__ u_alpha,
    float* __restrict__ u_beta,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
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

    int idx2 = idx2D(p, i, j);
    float sin_lat = cz;
    float cos_lat = sqrtf(fmaxf(1.0f - sin_lat * sin_lat, 0.0f));
    float lat_val = asinf(fminf(fmaxf(cz, -1.0f), 1.0f));
    float lat_deg = fabsf(lat_val) * (180.0f / PI);

    float h_surf = h_topo[idx2];
    float mask   = landmask[idx2];
    phis[idx2]   = GRAV * h_surf;

    // 1. Exact Iterative Surface Pressure p_s where Phi(p_s, lat) == g * h_surf
    float ps_local = solve_balanced_ps(h_surf, cos_lat);
    ps[idx2] = ps_local;

    // 2. Metric Tensor
    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float R2 = R_EARTH * R_EARTH;
    float r4 = r2 * r2;
    float g11 = (R2 * ox * ox * oy) / r4;
    float g22 = (R2 * ox * oy * oy) / r4;
    float g12 = -(R2 * ox * oy * X * Y) / r4;

    // 3. Climatological Relative Humidity Base (capped below ice saturation)
    float c2 = cos_lat * cos_lat;
    float rh_base = 0.50f + 0.25f * c2;
    if (mask > 0.5f && lat_deg >= 15.0f && lat_deg <= 35.0f) {
        rh_base *= 0.35f; // Subtropical desert dryness
    }

    const float U_amp = 30.0f / 0.185903f;

    for (int k = 0; k < NZ; ++k) {
        float p_top = A_half[k]     + B_half[k]     * ps_local;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_local;
        float p_mid = 0.5f * (p_top + p_bot);

        float phi_top = analytical_phi_pressure(p_top, cos_lat);
        float phi_bot = analytical_phi_pressure(p_bot, cos_lat);

        float ln_p_ratio = logf(p_bot / p_top);
        float Tv_target  = (phi_top - phi_bot) / (RD * ln_p_ratio);
        float exner_k    = powf(p_mid / P_REF, KAPPA);

        float T_k = Tv_target;
        float q_k = 0.0f;

        if (p_mid > 22000.0f) {
            float sig_trop = fmaxf((p_mid - 22000.0f) / fmaxf(ps_local - 22000.0f, 1000.0f), 0.0f);
            float rh_k     = rh_base * powf(sig_trop, 1.8f);
            for (int iter = 0; iter < 3; ++iter) {
                q_k = rh_k * calc_qsat_init(T_k, p_mid);
                T_k = Tv_target / (1.0f + 0.608f * q_k);
            }
        } else {
            // Dry stratosphere (~3 ppmv water vapor)
            q_k = 3.0e-6f;
            T_k = Tv_target / (1.0f + 0.608f * q_k);
        }

        int idx3 = idx3D(k, p, i, j);
        theta[idx3] = T_k / exner_k;
        qv[idx3]    = q_k;

        float eta_mid = (p_mid - P_TOP) / (P_REF - P_TOP);
        float U_sig   = U_amp * jet_vertical_profile(eta_mid);
        float u_tot   = U_sig * (cos_lat * c2) * (sin_lat * sin_lat);

        float omega_wind = u_tot / (R_EARTH * fmaxf(cos_lat, 1.0e-5f));
        float dcx = -omega_wind * cy;
        float dcy =  omega_wind * cx;
        float dcz =  0.0f;

        float dX, dY;
        switch (p) {
            case 0: dX = ( dcy - X * dcx) /  cx; dY = ( dcz - Y * dcx) /  cx; break;
            case 1: dX = (-dcx - X * dcy) /  cy; dY = ( dcz - Y * dcy) /  cy; break;
            case 2: dX = ( dcy - X * dcx) /  cx; dY = (-dcz - Y * dcx) /  cy; break;
            case 3: dX = (-dcx - X * dcy) /  cy; dY = (-dcz - Y * dcy) /  cy; break;
            case 4: dX = ( dcy - X * dcz) /  cz; dY = (-dcx - Y * dcz) /  cz; break;
            case 5: dX = (-dcy - X * dcz) /  cz; dY = (-dcx - Y * dcz) /  cz; break;
        }

        float ua = dX / ox;
        float ub = dY / oy;
        u_alpha[idx3] = g11 * ua + g12 * ub;
        u_beta[idx3]  = g12 * ua + g22 * ub;
    }
}