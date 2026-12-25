// src/post_interp.cu - GPU Post-Processing: Wind Reconstruction, Isobaric Interpolation & Lat-Lon Regridding
#include "common.cuh"

// -----------------------------------------------------------------------------
// 1. Reconstruct Physical Horizontal Wind (u_lon, v_lat in m/s) on Cubed-Sphere
// Converts covariant wind components (u_alpha, u_beta) to true Earth-relative
// zonal wind (eastward u_lon) and meridional wind (northward v_lat).
// -----------------------------------------------------------------------------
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
    float dcx = (dCx - cx * XYdot * inv_r) * inv_r;
    float dcy = (dCy - cy * XYdot * inv_r) * inv_r;
    float dcz = (dCz - cz * XYdot * inv_r) * inv_r;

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

// -----------------------------------------------------------------------------
// Thermodynamic helper functions (Bolton 1980 / RK2 moist adiabat — matches WRFWEB gpu_diagnostics.cu)
// -----------------------------------------------------------------------------
__device__ inline float post_es_hpa(float tc) {
    float t = fminf(fmaxf(tc, -85.0f), 55.0f);
    return 6.112f * expf((17.67f * t) / (t + 243.5f));
}

__device__ inline float post_qv_to_rh(float qv, float p_hpa, float tc) {
    float es = post_es_hpa(tc);
    float qs = (0.622f * es) / fmaxf(p_hpa - 0.378f * es, 1.0f);
    return fminf(fmaxf(100.0f * (fmaxf(qv, 0.0f) / fmaxf(qs, 1.0e-8f)), 0.0f), 100.0f);
}

__device__ inline float post_qv_to_td_c(float qv, float p_hpa, float tc) {
    float q = fmaxf(qv, 1.0e-7f);
    float e = fmaxf((q * p_hpa) / (0.622f + 0.378f * q), 1.0e-4f);
    float ln_e = logf(e / 6.112f);
    float td = (243.5f * ln_e) / fmaxf(17.67f - ln_e, 1.0e-3f);
    return fminf(fmaxf(td, -95.0f), tc);
}

__device__ inline float post_calc_theta_e(float t_k, float td_c, float p_hpa) {
    float tdk = fminf(td_c + 273.15f, t_k);
    float tlcl = 56.0f + 1.0f / (1.0f / fmaxf(tdk - 56.0f, 1.0f) + logf(fmaxf(t_k / tdk, 1.0f)) / 800.0f);
    float e = post_es_hpa(td_c);
    float r_gkg = fminf(fmaxf((622.0f * e) / fmaxf(p_hpa - e, 5.0f), 0.001f), 45.0f);
    float th_dl = t_k * powf(1000.0f / fmaxf(p_hpa - e, 5.0f), 0.2854f) * powf(t_k / fmaxf(tlcl, 120.0f), 0.28e-3f * r_gkg);
    return th_dl * expf(((3036.0f / fmaxf(tlcl, 120.0f)) - 1.78f) * r_gkg * 1.0e-3f * (1.0f + 0.448e-3f * r_gkg));
}

__device__ inline float post_moist_dT_dlnp(float t_k, float p_hpa) {
    const float LV_H2O = 2.501e6f;
    float es = post_es_hpa(t_k - 273.15f);
    float rs = (0.622f * es) / fmaxf(p_hpa - es, 5.0f);
    float num = RD * t_k + LV_H2O * rs;
    float den = CP + (LV_H2O * LV_H2O * rs * 0.622f) / (RD * t_k * t_k);
    return num / fmaxf(den, 100.0f);
}

__device__ inline void post_lift_parcel(
    int nz, int m_start,
    float p0, float t0_k, float td0_c, float z0_m,
    const float* p_col, const float* t_col, const float* qv_col, const float* z_col,
    float& cape_out, float& cin_out
) {
    const float KAPPA = RD / CP;
    float tdk = fminf(td0_c + 273.15f, t0_k);
    float e0 = post_es_hpa(td0_c);
    float r0 = fmaxf((0.622f * e0) / fmaxf(p0 - e0, 5.0f), 1.0e-6f);
    float tlcl = 56.0f + 1.0f / (1.0f / fmaxf(tdk - 56.0f, 1.0f) + logf(fmaxf(t0_k / tdk, 1.0f)) / 800.0f);
    tlcl = fminf(tlcl, t0_k);
    float plcl = p0 * powf(tlcl / t0_k, 1.0f / KAPPA);

    float tp = t0_k;
    float rp = r0;
    float pp = p0;
    bool saturated = (plcl >= p0 - 0.5f);

    float cape = 0.0f;
    float cin_acc = 0.0f;
    float cin_best = 0.0f;
    bool seen_pos = false;

    float prev_z = z0_m;
    float prev_b = 0.0f;

    for (int m = m_start; m < nz; ++m) {
        float pk = p_col[m];
        if (pk >= pp - 0.05f) continue;
        float zk = z_col[m];
        float dz = zk - prev_z;
        if (dz <= 0.0f) continue;

        float p_cur = pp;
        if (!saturated) {
            if (pk >= plcl) {
                tp = t0_k * powf(pk / p0, KAPPA);
                rp = r0;
                p_cur = pk;
            } else {
                tp = tlcl;
                rp = r0;
                p_cur = plcl;
                saturated = true;
            }
        }
        if (saturated && pk < p_cur) {
            float dlnp_tot = logf(pk / p_cur);
            int nsub = (fabsf(dlnp_tot) > 0.12f) ? 3 : 1;
            float dlnp = dlnp_tot / (float)nsub;
            float lnp = logf(p_cur);
            for (int s = 0; s < nsub; ++s) {
                float p_a = expf(lnp);
                float k1 = post_moist_dT_dlnp(tp, p_a);
                float p_m = expf(lnp + 0.5f * dlnp);
                float k2 = post_moist_dT_dlnp(tp + 0.5f * dlnp * k1, p_m);
                tp = fmaxf(tp + dlnp * k2, 130.0f);
                lnp += dlnp;
            }
            float es_k = post_es_hpa(tp - 273.15f);
            rp = fmaxf((0.622f * es_k) / fmaxf(pk - es_k, 5.0f), 1.0e-7f);
        }

        float tv_p = tp * (1.0f + 0.608f * rp);
        float tv_e = t_col[m] * (1.0f + 0.608f * qv_col[m]);
        float b = GRAV * (tv_p - tv_e) / fmaxf(tv_e, 150.0f);

        float avg_b = 0.5f * (prev_b + b);
        if (avg_b > 0.0f) {
            cape += avg_b * dz;
            cin_best = cin_acc;
            seen_pos = true;
        } else {
            cin_acc += avg_b * dz;
        }

        pp = pk;
        prev_z = zk;
        prev_b = b;
        if (pk < 100.0f) break;
    }

    cape_out = fmaxf(cape, 0.0f);
    cin_out = seen_pos ? fmaxf(-cin_best, 0.0f) : 0.0f;
}

// -----------------------------------------------------------------------------
// 2. Vertical Interpolation to Standard Isobaric Levels (plev) on Cubed-Sphere
// Interpolates 3D fields (Z, T, U, V, optional RH%) from 90 hybrid sigma-p levels
// to user-specified isobaric levels (e.g. 850, 700, 500, 300, 200, 50, 10 hPa) in ln(p).
// -----------------------------------------------------------------------------
extern "C" __global__ void vertical_interp_plev_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const float* __restrict__ u_lon,
    const float* __restrict__ v_lat,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ plev_pa,
    int n_plev,
    float* __restrict__ z_plev_out,
    float* __restrict__ t_plev_out,
    float* __restrict__ u_plev_out,
    float* __restrict__ v_plev_out,
    const float* __restrict__ qv,
    float* __restrict__ rh_plev_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    // Compute layer mid-point pressures and log pressures for this column
    float p_mid[NZ];
    float ln_p_mid[NZ];

    for (int k = 0; k < NZ; ++k) {
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float pm = 0.5f * (p_top + p_bot);
        p_mid[k] = pm;
        ln_p_mid[k] = logf(pm);
    }

    const float GAMMA = 0.0065f; // Standard atmospheric lapse rate (K/m)
    const float RG_G  = (RD * GAMMA) / GRAV;
    const bool do_rh  = (qv != nullptr && rh_plev_out != nullptr);

    for (int ip = 0; ip < n_plev; ++ip) {
        float p_target = plev_pa[ip];
        float ln_pt = logf(p_target);

        float z_val  = 0.0f;
        float t_val  = 0.0f;
        float u_val  = 0.0f;
        float v_val  = 0.0f;
        float qv_val = 0.0f;

        // Case A: Target pressure is below lowest model layer mid-point (or underground)
        if (p_target >= p_mid[NZ - 1]) {
            int idx_bot = idx3D(NZ - 1, p, i, j);
            float t_bot = temp[idx_bot];
            float phi_bot = phi[idx_bot];

            if (p_target <= ps_val) {
                // Between lowest mid-level and surface
                float w = (ln_pt - ln_p_mid[NZ - 1]) / (logf(ps_val) - ln_p_mid[NZ - 1] + 1.0e-8f);
                w = fmaxf(fminf(w, 1.0f), 0.0f);
                t_val = t_bot + w * (t_bot * powf(ps_val / p_mid[NZ - 1], RG_G) - t_bot);
                z_val = (phi_bot / GRAV) - (RD * t_bot / GRAV) * (ln_pt - ln_p_mid[NZ - 1]);
                u_val = u_lon[idx_bot];
                v_val = v_lat[idx_bot];
                if (do_rh) qv_val = qv[idx_bot];
            } else {
                // Underground (e.g. 850 hPa over Tibet): Standard WMO barometric extrapolation
                t_val = t_bot * powf(p_target / p_mid[NZ - 1], RG_G);
                float t_avg = 0.5f * (t_bot + t_val);
                z_val = (phi_bot / GRAV) - (RD * t_avg / GRAV) * (ln_pt - ln_p_mid[NZ - 1]);
                u_val = u_lon[idx_bot];
                v_val = v_lat[idx_bot];
                if (do_rh) qv_val = qv[idx_bot];
            }
        }
        // Case B: Target pressure is above highest model layer mid-point (stratosphere top)
        else if (p_target <= p_mid[0]) {
            int idx_top = idx3D(0, p, i, j);
            t_val = temp[idx_top];
            z_val = phi[idx_top] / GRAV;
            u_val = u_lon[idx_top];
            v_val = v_lat[idx_top];
            if (do_rh) qv_val = qv[idx_top];
        }
        // Case C: Between model layers (standard internal interpolation in ln(p))
        else {
            int k_lo = 0;
            for (int k = 0; k < NZ - 1; ++k) {
                if (p_target >= p_mid[k] && p_target < p_mid[k + 1]) {
                    k_lo = k;
                    break;
                }
            }
            int k_hi = k_lo + 1;
            float w = (ln_pt - ln_p_mid[k_lo]) / (ln_p_mid[k_hi] - ln_p_mid[k_lo] + 1.0e-12f);
            w = fmaxf(fminf(w, 1.0f), 0.0f);

            int idx_lo = idx3D(k_lo, p, i, j);
            int idx_hi = idx3D(k_hi, p, i, j);

            t_val = (1.0f - w) * temp[idx_lo]    + w * temp[idx_hi];
            z_val = ((1.0f - w) * phi[idx_lo]    + w * phi[idx_hi]) / GRAV;
            u_val = (1.0f - w) * u_lon[idx_lo]   + w * u_lon[idx_hi];
            v_val = (1.0f - w) * v_lat[idx_lo]   + w * v_lat[idx_hi];
            if (do_rh) qv_val = (1.0f - w) * qv[idx_lo] + w * qv[idx_hi];
        }

        int out_idx = ip * TOTAL_2D + idx2;
        z_plev_out[out_idx] = z_val;
        t_plev_out[out_idx] = t_val;
        u_plev_out[out_idx] = u_val;
        v_plev_out[out_idx] = v_val;
        if (do_rh) {
            float p_ref = (p_target > ps_val) ? p_mid[NZ - 1] : p_target;
            float t_ref = (p_target > ps_val) ? temp[idx3D(NZ - 1, p, i, j)] : t_val;
            rh_plev_out[out_idx] = post_qv_to_rh(qv_val, p_ref * 0.01f, t_ref - 273.15f);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Remap Cubed-Sphere Fields to Standard Regular Lat-Lon Grid on GPU
// Direct analytic inverse gnomonic spherical projection + bilinear interpolation.
// Remaps 2D diagnostics (ps, rain, tskin, cwp, sst) and 3D isobaric (u, v, t, z).
// -----------------------------------------------------------------------------
extern "C" __global__ void remap_cube_to_latlon_kernel(
    // Input 2D fields on Cubed Sphere
    const float* __restrict__ ps,
    const float* __restrict__ rain_nc,
    const float* __restrict__ rain_cv,
    const float* __restrict__ tsurf,
    const float* __restrict__ cwp,
    const float* __restrict__ landmask,
    const float* __restrict__ ice_fraction,
    const float* __restrict__ h_topo,
    const float* __restrict__ snow_water,
    const float* __restrict__ smoist,
    const float* __restrict__ olr,
    const float* __restrict__ swdown,
    const float* __restrict__ lwdown,
    // Input 3D isobaric fields on Cubed Sphere (n_plev * TOTAL_2D)
    const float* __restrict__ z_plev,
    const float* __restrict__ t_plev,
    const float* __restrict__ u_plev,
    const float* __restrict__ v_plev,
    int n_plev,
    // Grid parameters
    float lon_start_rad,
    float dlon_rad,
    int n_lon,
    float lat_start_rad,
    float dlat_rad,
    int n_lat,
    // Output regular 2D arrays (n_lat * n_lon)
    float* __restrict__ out_ps,
    float* __restrict__ out_rain_nc,
    float* __restrict__ out_rain_cv,
    float* __restrict__ out_rain_tot,
    float* __restrict__ out_tskin,
    float* __restrict__ out_cwp,
    float* __restrict__ out_sst,
    float* __restrict__ out_ice,
    float* __restrict__ out_mslp,
    float* __restrict__ out_snow,
    float* __restrict__ out_smoist,
    float* __restrict__ out_olr,
    float* __restrict__ out_swdown,
    float* __restrict__ out_lwdown,
    // Output regular 3D arrays (n_plev * n_lat * n_lon)
    float* __restrict__ out_z,
    float* __restrict__ out_t,
    float* __restrict__ out_u,
    float* __restrict__ out_v
) {
    int ilon = blockIdx.x * blockDim.x + threadIdx.x;
    int ilat = blockIdx.y * blockDim.y + threadIdx.y;

    if (ilon >= n_lon || ilat >= n_lat) return;

    float lon_rad = lon_start_rad + ilon * dlon_rad;
    float lat_rad = lat_start_rad + ilat * dlat_rad;

    // Convert (lon, lat) to 3D Cartesian coordinates on unit sphere
    float cos_lat = cosf(lat_rad);
    float x = cos_lat * cosf(lon_rad);
    float y = cos_lat * sinf(lon_rad);
    float z = sinf(lat_rad);

    float ax = fabsf(x);
    float ay = fabsf(y);
    float az = fabsf(z);

    int p = 0;
    float X = 0.0f, Y = 0.0f;

    if (ax >= ay && ax >= az) {
        if (x > 0.0f) {
            p = 0; X =  y / x; Y =  z / x;
        } else {
            p = 2; X =  y / x; Y = -z / x;
        }
    } else if (ay >= ax && ay >= az) {
        if (y > 0.0f) {
            p = 1; X = -x / y; Y =  z / y;
        } else {
            p = 3; X = -x / y; Y = -z / y;
        }
    } else {
        if (z > 0.0f) {
            p = 4; X =  y / z; Y = -x / z;
        } else {
            p = 5; X = -y / z; Y = -x / z;
        }
    }

    float alpha = atanf(X);
    float beta  = atanf(Y);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float fi = (alpha + 0.25f * PI) / d_angle - 0.5f;
    float fj = (beta  + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    float wi = fi - static_cast<float>(i0);
    float wj = fj - static_cast<float>(j0);

    // 4 corner indices on panel p with halo offset
    int idx00 = idx2D(p, i0,     j0);
    int idx10 = idx2D(p, i0 + 1, j0);
    int idx01 = idx2D(p, i0,     j0 + 1);
    int idx11 = idx2D(p, i0 + 1, j0 + 1);

    float w00 = (1.0f - wi) * (1.0f - wj);
    float w10 = wi * (1.0f - wj);
    float w01 = (1.0f - wi) * wj;
    float w11 = wi * wj;

    int out_2d_idx = ilat * n_lon + ilon;

    // 2D Diagnostics Remapping
    float ps_val   = w00 * ps[idx00]      + w10 * ps[idx10]      + w01 * ps[idx01]      + w11 * ps[idx11];
    float rnc_val  = w00 * rain_nc[idx00] + w10 * rain_nc[idx10] + w01 * rain_nc[idx01] + w11 * rain_nc[idx11];
    float rcv_val  = w00 * rain_cv[idx00] + w10 * rain_cv[idx10] + w01 * rain_cv[idx01] + w11 * rain_cv[idx11];
    float tsk_val  = w00 * tsurf[idx00]   + w10 * tsurf[idx10]   + w01 * tsurf[idx01]   + w11 * tsurf[idx11];
    float cwp_val  = w00 * cwp[idx00]     + w10 * cwp[idx10]     + w01 * cwp[idx01]     + w11 * cwp[idx11];
    float lmask    = w00 * landmask[idx00]+ w10 * landmask[idx10]+ w01 * landmask[idx01]+ w11 * landmask[idx11];
    float ice_val  = w00 * ice_fraction[idx00] + w10 * ice_fraction[idx10] + w01 * ice_fraction[idx01] + w11 * ice_fraction[idx11];
    float h_val    = w00 * h_topo[idx00]  + w10 * h_topo[idx10]  + w01 * h_topo[idx01]  + w11 * h_topo[idx11];
    float snow_val = (snow_water != nullptr) ? (w00 * snow_water[idx00] + w10 * snow_water[idx10] + w01 * snow_water[idx01] + w11 * snow_water[idx11]) : 0.0f;
    float sm_val   = (smoist != nullptr)     ? (w00 * smoist[idx00]     + w10 * smoist[idx10]     + w01 * smoist[idx01]     + w11 * smoist[idx11])     : 0.0f;

    out_ps[out_2d_idx]       = ps_val;
    out_rain_nc[out_2d_idx]  = rnc_val;
    out_rain_cv[out_2d_idx]  = rcv_val;
    out_rain_tot[out_2d_idx] = rnc_val + rcv_val;
    out_tskin[out_2d_idx]    = tsk_val;
    out_cwp[out_2d_idx]      = cwp_val;
    out_ice[out_2d_idx]      = ice_val;

    // Snow water equivalent (SWE) in mm
    if (out_snow != nullptr) {
        out_snow[out_2d_idx] = snow_val;
    }

    // Topsoil volumetric soil moisture (m3/m3) - Seasonal land only (open ocean, sea-ice-only ocean, and permanent glaciers masked)
    if (out_smoist != nullptr) {
        bool is_masked = (lmask < 0.5f) || (lmask > 1.5f) || (sm_val <= 0.001f);
        out_smoist[out_2d_idx] = is_masked ? 1.0e20f : sm_val;
    }

    // Radiation Diagnostics (W/m2)
    if (out_olr != nullptr && olr != nullptr) {
        out_olr[out_2d_idx] = w00 * olr[idx00] + w10 * olr[idx10] + w01 * olr[idx01] + w11 * olr[idx11];
    }
    if (out_swdown != nullptr && swdown != nullptr) {
        out_swdown[out_2d_idx] = w00 * swdown[idx00] + w10 * swdown[idx10] + w01 * swdown[idx01] + w11 * swdown[idx11];
    }
    if (out_lwdown != nullptr && lwdown != nullptr) {
        out_lwdown[out_2d_idx] = w00 * lwdown[idx00] + w10 * lwdown[idx10] + w01 * lwdown[idx01] + w11 * lwdown[idx11];
    }

    // Sea Surface Temperature: interpolate strictly across wet ocean corners so coastal land/ice skin temperatures do not bleed into SST
    if (lmask < 0.5f) {
        float w_ocn = 0.0f, t_ocn_sum = 0.0f;
        const int c_idx[4] = {idx00, idx10, idx01, idx11};
        const float c_w[4] = {w00, w10, w01, w11};
        for (int c = 0; c < 4; ++c) {
            if (landmask[c_idx[c]] < 0.5f) {
                float t_c = (ice_fraction[c_idx[c]] > 0.15f) ? 271.35f : tsurf[c_idx[c]];
                w_ocn += c_w[c];
                t_ocn_sum += c_w[c] * t_c;
            }
        }
        float sst_clean = (w_ocn > 1.0e-5f) ? (t_ocn_sum / w_ocn) : 271.35f;
        out_sst[out_2d_idx] = (ice_val > 0.15f) ? 271.35f : fminf(fmaxf(sst_clean, 271.25f), 308.5f);
    } else {
        out_sst[out_2d_idx] = 1.0e20f;
    }

    // 3D Isobaric Fields Remapping (u, v, t, z across all standard levels)
    int n_points_2d = n_lat * n_lon;
    for (int ip = 0; ip < n_plev; ++ip) {
        int lev_offset = ip * TOTAL_2D;
        int out_3d_idx = ip * n_points_2d + out_2d_idx;

        out_z[out_3d_idx] = w00 * z_plev[lev_offset + idx00] + w10 * z_plev[lev_offset + idx10]
                          + w01 * z_plev[lev_offset + idx01] + w11 * z_plev[lev_offset + idx11];
        out_t[out_3d_idx] = w00 * t_plev[lev_offset + idx00] + w10 * t_plev[lev_offset + idx10]
                          + w01 * t_plev[lev_offset + idx01] + w11 * t_plev[lev_offset + idx11];
        out_u[out_3d_idx] = w00 * u_plev[lev_offset + idx00] + w10 * u_plev[lev_offset + idx10]
                          + w01 * u_plev[lev_offset + idx01] + w11 * u_plev[lev_offset + idx11];
        out_v[out_3d_idx] = w00 * v_plev[lev_offset + idx00] + w10 * v_plev[lev_offset + idx10]
                          + w01 * v_plev[lev_offset + idx01] + w11 * v_plev[lev_offset + idx11];
    }

    // Standard ECMWF IFS (ppmer.f90 / CTSTAR) Barometric MSLP Reduction (hPa)
    // Uses lowest free-air temperature (NOT cold radiative skin temp tsk_val) to avoid
    // artificial 1070+ hPa spikes over snow-covered elevated Asian basins/plateaus.
    float t_star = fmaxf(tsk_val, 210.0f);
    if (n_plev >= 2) {
        // Estimate near-surface air temperature from lowest isobaric level (1000 hPa, extrapolated from T_bot)
        float t_air_sfc = out_t[out_2d_idx] + 0.0065f * (out_z[out_2d_idx] - h_val);
        t_star = fmaxf(t_air_sfc, 210.0f);

        // Over elevated terrain (h > 150 m, excluding Antarctic ice sheet lat < -60 deg),
        // blend smoothly toward free-tropospheric temperature interpolated continuously at
        // z_target = h_val + 400 m between bracketing isobaric levels (eliminates discrete
        // 850->700->500 hPa step cliffs over the Rockies, Andes, and Tibetan Plateau).
        if (h_val > 150.0f && lat_rad > -1.047f) {
            float z_target = h_val + 400.0f;
            float t_at_target = out_t[out_2d_idx] + 0.0065f * (out_z[out_2d_idx] - z_target);
            float z0_lev = out_z[out_2d_idx];
            if (z_target > z0_lev) {
                int ip_hi = n_plev - 1;
                for (int ip = 1; ip < n_plev; ++ip) {
                    if (out_z[ip * n_points_2d + out_2d_idx] >= z_target) {
                        ip_hi = ip;
                        break;
                    }
                }
                int ip_lo = ip_hi - 1;
                float z_lo = out_z[ip_lo * n_points_2d + out_2d_idx];
                float z_hi = out_z[ip_hi * n_points_2d + out_2d_idx];
                float t_lo = out_t[ip_lo * n_points_2d + out_2d_idx];
                float t_hi = out_t[ip_hi * n_points_2d + out_2d_idx];
                float alpha = fminf(fmaxf((z_target - z_lo) / fmaxf(z_hi - z_lo, 1.0f), 0.0f), 1.0f);
                t_at_target = t_lo + alpha * (t_hi - t_lo);
            }
            float t_free_sfc = t_at_target + 0.0065f * 400.0f;
            float w_plat = fminf((h_val - 150.0f) / 600.0f, 1.0f);
            t_star = (1.0f - w_plat) * t_star + w_plat * fmaxf(t_star, t_free_sfc);
        }
    }

    // 1. Smoothly damp shallow surface inversions < 255 K (WMO/IFS standard)
    if (t_star < 255.0f) {
        t_star = 0.5f * (255.0f + t_star);
    }
    // 2. Extrapolate to mean sea level using standard tropospheric lapse rate gamma = 0.0065 K/m
    float t_0 = t_star + 0.0065f * h_val;

    // 3. High temperature damping (smooth continuous quadratic correction)
    if (t_0 > 290.5f) {
        if (t_star <= 290.5f) {
            t_0 = 290.5f;
        } else {
            t_0 = 290.5f - 0.005f * (t_star - 290.5f) * (t_star - 290.5f);
        }
    }

    // 4. Mean virtual temperature of the fictitious column between surface and sea level
    float t_mean = 0.5f * (t_star + t_0);

    // 5. Continuous hydrostatic reduction to mean sea level
    float mslp_pa = ps_val * expf((GRAV * h_val) / (RD * t_mean));
    out_mslp[out_2d_idx] = fminf(fmaxf(mslp_pa / 100.0f, 920.0f), 1080.0f);
}

// -----------------------------------------------------------------------------
// 4. Remap Cubed-Sphere Ocean Fields to Regular Lat-Lon Grid on GPU
// Remaps eta (dynamic topography), u_ocn (surface speed), and ice_thick (ice thickness).
// Land cells are filled with FillValue (1.0e20).
// -----------------------------------------------------------------------------
extern "C" __global__ void remap_ocean_to_latlon_kernel(
    const float* __restrict__ eta,
    const float* __restrict__ u_ocn,
    const float* __restrict__ ice_thick,
    const float* __restrict__ landmask,
    float lon_start_rad,
    float dlon_rad,
    int n_lon,
    float lat_start_rad,
    float dlat_rad,
    int n_lat,
    float* __restrict__ out_eta,
    float* __restrict__ out_u_ocn,
    float* __restrict__ out_ice_thick
) {
    int ilon = blockIdx.x * blockDim.x + threadIdx.x;
    int ilat = blockIdx.y * blockDim.y + threadIdx.y;

    if (ilon >= n_lon || ilat >= n_lat) return;

    float lon_rad = lon_start_rad + ilon * dlon_rad;
    float lat_rad = lat_start_rad + ilat * dlat_rad;

    float cos_lat = cosf(lat_rad);
    float x = cos_lat * cosf(lon_rad);
    float y = cos_lat * sinf(lon_rad);
    float z = sinf(lat_rad);

    float ax = fabsf(x);
    float ay = fabsf(y);
    float az = fabsf(z);

    int p = 0;
    float X = 0.0f, Y = 0.0f;

    if (ax >= ay && ax >= az) {
        if (x > 0.0f) {
            p = 0; X =  y / x; Y =  z / x;
        } else {
            p = 2; X =  y / x; Y = -z / x;
        }
    } else if (ay >= ax && ay >= az) {
        if (y > 0.0f) {
            p = 1; X = -x / y; Y =  z / y;
        } else {
            p = 3; X = -x / y; Y = -z / y;
        }
    } else {
        if (z > 0.0f) {
            p = 4; X =  y / z; Y = -x / z;
        } else {
            p = 5; X = -y / z; Y = -x / z;
        }
    }

    float alpha = atanf(X);
    float beta  = atanf(Y);

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float fi = (alpha + 0.25f * PI) / d_angle - 0.5f;
    float fj = (beta  + 0.25f * PI) / d_angle - 0.5f;

    int i0 = static_cast<int>(floorf(fi));
    int j0 = static_cast<int>(floorf(fj));
    float wi = fi - static_cast<float>(i0);
    float wj = fj - static_cast<float>(j0);

    int idx00 = idx2D(p, i0,     j0);
    int idx10 = idx2D(p, i0 + 1, j0);
    int idx01 = idx2D(p, i0,     j0 + 1);
    int idx11 = idx2D(p, i0 + 1, j0 + 1);

    float w00 = (1.0f - wi) * (1.0f - wj);
    float w10 = wi * (1.0f - wj);
    float w01 = (1.0f - wi) * wj;
    float w11 = wi * wj;

    int out_2d_idx = ilat * n_lon + ilon;

    float lmask = w00 * landmask[idx00] + w10 * landmask[idx10] + w01 * landmask[idx01] + w11 * landmask[idx11];

    if (lmask < 0.5f) {
        out_eta[out_2d_idx]       = (eta != nullptr)       ? (w00 * eta[idx00]       + w10 * eta[idx10]       + w01 * eta[idx01]       + w11 * eta[idx11])       : 0.0f;
        out_u_ocn[out_2d_idx]     = (u_ocn != nullptr)     ? (w00 * u_ocn[idx00]     + w10 * u_ocn[idx10]     + w01 * u_ocn[idx01]     + w11 * u_ocn[idx11])     : 0.0f;
        out_ice_thick[out_2d_idx] = (ice_thick != nullptr) ? (w00 * ice_thick[idx00] + w10 * ice_thick[idx10] + w01 * ice_thick[idx01] + w11 * ice_thick[idx11]) : 0.0f;
    } else {
        out_eta[out_2d_idx]       = 1.0e20f;
        out_u_ocn[out_2d_idx]     = 1.0e20f;
        out_ice_thick[out_2d_idx] = 1.0e20f;
    }
}

// -----------------------------------------------------------------------------
// 5. Fused Column CWP (g/m^2) + Simulated IR 10.8um Brightness Temp (degC)
// Replaces ~20 unfused 3D CuPy temporaries in netcdf_writer.py with 0 MB scratch.
// -----------------------------------------------------------------------------
extern "C" __global__ void compute_cwp_sat_ir_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ tsurf,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ cwp_out,
    float* __restrict__ sat_ir_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    float cwp_sum    = 0.0f;
    float trans      = 1.0f;
    float rad_tot    = 0.0f;

    const float inv_g  = 1.0f / 9.80616f;
    const float C2_108 = 1332.22f; // h*c / (k_B * 10.8e-6 m) [K]

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp    = fmaxf(p_bot - p_top, 0.0f);
        float dp_g  = dp * inv_g;
        float p_mid = 0.5f * (p_top + p_bot);

        float q_liq  = fmaxf(ld_hydro(qc, idx3), 0.0f);
        float q_ice  = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f;
        float q_rain = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
        float q_snow = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;

        float q_tot = q_liq + q_ice + 0.25f * q_rain + 0.35f * q_snow;
        float cf_ir = 0.0f;
        float T_val = 250.0f;
        float qv_val = 0.0f;

        if (qv != nullptr && temp != nullptr) {
            T_val  = fminf(fmaxf(temp[idx3], 165.0f), 340.0f);
            qv_val = fmaxf(qv[idx3], 0.0f);
            float Tc     = fminf(fmaxf(T_val - 273.15f, -85.0f), 50.0f);
            float es_w   = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
            float es_i   = 611.2f * expf((21.8745584f * Tc) / (Tc + 265.5f));
            float f_ice_t = fminf(fmaxf((273.15f - T_val) / 20.0f, 0.0f), 1.0f);
            float es     = fminf(es_w * (1.0f - f_ice_t) + es_i * f_ice_t, 0.5f * p_mid);
            float qsat   = (0.622f * es) / (p_mid - 0.378f * es);
            float rh     = fminf(fmaxf(qv_val / fmaxf(qsat, 1.0e-8f), 0.0f), 1.0f);

            // CWP subgrid diagnostic (unchanged for column water budget)
            float rh_crit = (p_mid > 75000.0f) ? 0.80f : ((p_mid > 40000.0f) ? 0.70f : 0.60f);
            float cf_rh = 0.0f;
            if (rh > rh_crit && p_mid > 10000.0f) {
                float r_ex = (rh - rh_crit) / (1.0f - rh_crit);
                cf_rh = r_ex * r_ex;
            }
            float q_diag_warm = cf_rh * fminf(qsat * 0.0065f, 0.000065f);
            float q_diag_cold = cf_rh * fminf(fmaxf(0.000055f * expf(0.028f * (T_val - 273.15f)), 0.000010f), 0.000065f);
            float q_diag_tot  = q_diag_warm * (1.0f - f_ice_t) + q_diag_cold * f_ice_t;
            float q_subgrid   = fmaxf(q_diag_tot - (q_liq + q_ice), 0.0f);
            q_tot += q_subgrid;

            // Strict high-RH cloud fraction for 10.8um IR (water-referenced below -20C, ice-safe aloft)
            // Prevents clear winter air (75-88% RH) from whitening the simulated IR satellite map
            float qsat_w = (0.622f * fminf(es_w, 0.5f * p_mid)) / (p_mid - 0.378f * fminf(es_w, 0.5f * p_mid));
            float rh_ir  = fminf(fmaxf(qv_val / fmaxf(qsat_w, 1.0e-8f), 0.0f), 1.0f);
            float rh_crit_ir = (p_mid > 70000.0f) ? 0.92f : ((p_mid > 40000.0f) ? 0.90f : 0.85f);
            if (rh_ir > rh_crit_ir && p_mid > 15000.0f) {
                float r_ir = (rh_ir - rh_crit_ir) / (1.0f - rh_crit_ir);
                cf_ir = r_ir * r_ir;
            }
        } else if (temp != nullptr) {
            T_val = fminf(fmaxf(temp[idx3], 165.0f), 340.0f);
        }

        cwp_sum += q_tot * dp_g;

        if (temp != nullptr) {
            // Physical 10.8 um optical depth: hydrometeor absorption + thickness-scaled subgrid cloud + WV continuum
            float tau_hyd = (q_liq * 78.0f + q_ice * 24.0f + q_snow * 7.5f + q_rain * 1.5f) * dp_g;
            float tau_sub = cf_ir * 0.12f * (dp * 1.0e-4f);
            float tau_wv  = 0.0022f * qv_val * (p_mid * 1.0e-5f) * dp_g;
            float tau_layer = tau_hyd + tau_sub + tau_wv;

            float trans_new = trans * expf(-tau_layer);
            float d_emiss   = trans - trans_new;
            float rad_lay   = 1.0f / (expf(C2_108 / T_val) - 1.0f);
            rad_tot += d_emiss * rad_lay;
            trans = trans_new;
        }
    }

    cwp_out[idx2] = fmaxf(cwp_sum * 1000.0f, 0.0f);
    if (temp != nullptr) {
        float t_sfc_k = fminf(fmaxf(tsurf[idx2], 165.0f), 340.0f);
        float rad_sfc = 1.0f / (expf(C2_108 / t_sfc_k) - 1.0f);
        rad_tot += trans * rad_sfc;
        float tb_k = C2_108 / logf(1.0f + 1.0f / fmaxf(rad_tot, 1.0e-12f));
        sat_ir_out[idx2] = fminf(fmaxf(tb_k - 273.15f, -98.0f), 55.0f);
    } else {
        sat_ir_out[idx2] = tsurf[idx2] - 273.15f;
    }
}

// -----------------------------------------------------------------------------
// 6. Fused Column CFL Diagnostics (u_max, u_sfc, sdot_max, t_max, t_mean)
// Eliminates 3D temporary arrays allocated on every diagnostic log step.
// -----------------------------------------------------------------------------
extern "C" __global__ void column_cfl_diagnostics_kernel(
    const float* __restrict__ ua,
    const float* __restrict__ ub,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ sdot,
    const float* __restrict__ temp,
    float* __restrict__ u_max_col_out,
    float* __restrict__ u_sfc_out,
    float* __restrict__ sdot_max_col_out,
    float* __restrict__ t_max_col_out,
    float* __restrict__ t_mean_col_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    float u2_max   = 0.0f;
    float u2_sfc   = 0.0f;
    float sdot_max = 0.0f;
    float t_max    = 0.0f;
    float t_sum    = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float u1 = ua[idx3];
        float u2 = ub[idx3];
        float spd2 = u1 * (g11i * u1 + g12i * u2) + u2 * (g12i * u1 + g22i * u2);
        if (spd2 > u2_max) u2_max = spd2;
        if (k == NZ - 1) u2_sfc = spd2;

        float sd = fabsf(sdot[idx3]);
        if (sd > sdot_max) sdot_max = sd;

        float tk = temp[idx3];
        if (tk > t_max) t_max = tk;
        t_sum += tk;
    }

    int out_idx = (p * N_CUBE + j) * N_CUBE + i;
    u_max_col_out[out_idx]    = sqrtf(fmaxf(u2_max, 0.0f));
    u_sfc_out[out_idx]        = sqrtf(fmaxf(u2_sfc, 0.0f));
    sdot_max_col_out[out_idx] = sdot_max;
    t_max_col_out[out_idx]    = t_max;
    t_mean_col_out[out_idx]   = t_sum / static_cast<float>(NZ);
}

// -----------------------------------------------------------------------------
// 7. Fused Global NWP Column Diagnostics (PWAT, Cloud Cover Tot/Low/Mid/High,
//    MUCAPE, SBCAPE, SBCIN, 0-1/0-3/0-6 km Bulk Wind Shear) — 0 MB 3D scratch!
// -----------------------------------------------------------------------------
extern "C" __global__ void compute_nwp_column_diag_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const float* __restrict__ qv,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const float* __restrict__ u_lon,
    const float* __restrict__ v_lat,
    const float* __restrict__ t2m,
    const float* __restrict__ td2,
    const float* __restrict__ u10,
    const float* __restrict__ v10,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float* __restrict__ pwat_out,
    float* __restrict__ cld_tot_out,
    float* __restrict__ cld_low_out,
    float* __restrict__ cld_mid_out,
    float* __restrict__ cld_high_out,
    float* __restrict__ mucape_out,
    float* __restrict__ sbcape_out,
    float* __restrict__ sbcin_out,
    float* __restrict__ sh01_out,
    float* __restrict__ sh03_out,
    float* __restrict__ sh06_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_pa  = fmaxf(ps[idx2], 30000.0f);
    float ps_hpa = ps_pa * 0.01f;
    float hgt_m  = (phis != nullptr) ? (phis[idx2] / GRAV) : 0.0f;

    float p_col[NZ], t_col[NZ], qv_col[NZ], z_col[NZ], u_col[NZ], v_col[NZ];

    float pwat_sum = 0.0f;
    float cld_tot_p = 1.0f, cld_low_p = 1.0f, cld_mid_p = 1.0f, cld_hi_p = 1.0f;
    const float inv_g = 1.0f / GRAV;

    // Populate bottom-to-top arrays (m=0 -> k=NZ-1 surface, m=NZ-1 -> k=0 top)
    for (int m = 0; m < NZ; ++m) {
        int k = NZ - 1 - m;
        int idx3 = idx3D(k, p, i, j);
        float p_top = A_half[k]     + B_half[k]     * ps_pa;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_pa;
        float dp    = fmaxf(p_bot - p_top, 0.0f);
        float pm_pa = 0.5f * (p_top + p_bot);
        float pm_hpa = pm_pa * 0.01f;

        float tk = fminf(fmaxf(temp[idx3], 150.0f), 340.0f);
        float qk = fmaxf(qv[idx3], 1.0e-7f);
        float zk = phi[idx3] * inv_g;

        p_col[m]  = pm_hpa;
        t_col[m]  = tk;
        qv_col[m] = qk;
        z_col[m]  = zk;
        u_col[m]  = u_lon[idx3];
        v_col[m]  = v_lat[idx3];

        pwat_sum += qk * dp * inv_g;

        // Layer cloud fraction: explicit hydrometeors (qc+qi) + subgrid RH diagnostic
        float q_cond = fmaxf(ld_hydro(qc, idx3), 0.0f) + ((qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f);
        float cf_hyd = fminf(q_cond / 2.5e-5f, 1.0f);
        float tc = tk - 273.15f;
        float es_w = post_es_hpa(tc);
        float es_i = 6.112f * expf((21.8745584f * fminf(fmaxf(tc, -85.0f), 50.0f)) / (fminf(fmaxf(tc, -85.0f), 50.0f) + 265.5f));
        float f_ice = fminf(fmaxf((273.15f - tk) / 20.0f, 0.0f), 1.0f);
        float es = fminf(es_w * (1.0f - f_ice) + es_i * f_ice, 0.5f * pm_hpa);
        float qsat = (0.622f * es) / fmaxf(pm_hpa - 0.378f * es, 1.0f);
        float rh_frac = fminf(fmaxf(qk / fmaxf(qsat, 1.0e-8f), 0.0f), 1.0f);
        float rh_crit = (pm_hpa > 800.0f) ? 0.85f : ((pm_hpa > 400.0f) ? 0.78f : 0.72f);
        float cf_rh = 0.0f;
        if (rh_frac > rh_crit && pm_hpa > 120.0f) {
            float rx = (rh_frac - rh_crit) / (1.0f - rh_crit);
            cf_rh = rx * rx;
        }
        float cf = fminf(fmaxf(cf_hyd, cf_rh * 0.85f), 1.0f);
        if (pm_hpa > 100.0f && cf > 1.0e-4f) {
            cld_tot_p *= (1.0f - cf);
            if (pm_hpa >= 800.0f) cld_low_p *= (1.0f - cf);
            else if (pm_hpa >= 400.0f) cld_mid_p *= (1.0f - cf);
            else cld_hi_p *= (1.0f - cf);
        }
    }

    pwat_out[idx2]     = fmaxf(pwat_sum, 0.0f);
    cld_tot_out[idx2]  = fminf(fmaxf((1.0f - cld_tot_p) * 100.0f, 0.0f), 100.0f);
    cld_low_out[idx2]  = fminf(fmaxf((1.0f - cld_low_p) * 100.0f, 0.0f), 100.0f);
    cld_mid_out[idx2]  = fminf(fmaxf((1.0f - cld_mid_p) * 100.0f, 0.0f), 100.0f);
    cld_high_out[idx2] = fminf(fmaxf((1.0f - cld_hi_p)  * 100.0f, 0.0f), 100.0f);

    // Surface-Based CAPE / CIN (2m parcel)
    float t2_k  = fminf(fmaxf(t2m[idx2], 170.0f), 340.0f);
    float td2_c = fminf(td2[idx2] - 273.15f, t2_k - 273.15f);
    float sbcape = 0.0f, sbcin = 0.0f;
    post_lift_parcel(NZ, 0, ps_hpa, t2_k, td2_c, hgt_m + 2.0f, p_col, t_col, qv_col, z_col, sbcape, sbcin);

    // Most-Unstable CAPE (max theta_e parcel in lowest 350 hPa)
    float best_the = post_calc_theta_e(t2_k, td2_c, ps_hpa);
    int mu_m = -1; // -1 = surface parcel
    for (int m = 0; m < NZ; ++m) {
        if (p_col[m] < ps_hpa - 350.0f) break;
        float tdc = post_qv_to_td_c(qv_col[m], p_col[m], t_col[m] - 273.15f);
        float the = post_calc_theta_e(t_col[m], tdc, p_col[m]);
        if (the > best_the) {
            best_the = the;
            mu_m = m;
        }
    }
    float mucape = sbcape;
    if (mu_m >= 0) {
        float mu_td = post_qv_to_td_c(qv_col[mu_m], p_col[mu_m], t_col[mu_m] - 273.15f);
        float mu_cin_tmp = 0.0f;
        post_lift_parcel(NZ, mu_m + 1, p_col[mu_m], t_col[mu_m], mu_td, z_col[mu_m], p_col, t_col, qv_col, z_col, mucape, mu_cin_tmp);
        if (sbcape > mucape) mucape = sbcape;
    }

    mucape_out[idx2] = fminf(mucape, 12000.0f);
    sbcape_out[idx2] = fminf(sbcape, 12000.0f);
    sbcin_out[idx2]  = fminf(sbcin,  2000.0f);

    // 0-1 km, 0-3 km, 0-6 km Bulk Wind Shear (m/s) relative to 10 m wind
    float u0 = u10[idx2];
    float v0 = v10[idx2];
    const float z_targets[3] = {1000.0f, 3000.0f, 6000.0f};
    float shears[3] = {0.0f, 0.0f, 0.0f};
    for (int st = 0; st < 3; ++st) {
        float zt = hgt_m + z_targets[st];
        float ut = u_col[0], vt = v_col[0];
        if (zt <= z_col[0]) {
            ut = u_col[0]; vt = v_col[0];
        } else {
            bool found = false;
            for (int m = 0; m < NZ - 1; ++m) {
                if (zt >= z_col[m] && zt <= z_col[m + 1]) {
                    float w = (zt - z_col[m]) / fmaxf(z_col[m + 1] - z_col[m], 1.0e-3f);
                    ut = (1.0f - w) * u_col[m] + w * u_col[m + 1];
                    vt = (1.0f - w) * v_col[m] + w * v_col[m + 1];
                    found = true;
                    break;
                }
            }
            if (!found) {
                ut = u_col[NZ - 1]; vt = v_col[NZ - 1];
            }
        }
        shears[st] = hypotf(ut - u0, vt - v0);
    }
    sh01_out[idx2] = shears[0];
    sh03_out[idx2] = shears[1];
    sh06_out[idx2] = shears[2];
}

// -----------------------------------------------------------------------------
// 8. Global Sounding Vertical Profile Extractor on Strided Lat-Lon Grid
// Samples 90 hybrid levels at nearest cubed-sphere column onto N_SND_PLEV fixed
// pressure levels (bottom-to-top, e.g. 1000..70 hPa) for instant Skew-T soundings.
// -----------------------------------------------------------------------------
extern "C" __global__ void extract_global_sounding_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phi,
    const float* __restrict__ temp,
    const float* __restrict__ qv,
    const float* __restrict__ u_lon,
    const float* __restrict__ v_lat,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ snd_plev_hpa, // [n_snd_lev] bottom-to-top (e.g. 1000..70 hPa)
    int n_snd_lev,
    const float* __restrict__ snd_lats_rad, // [ny_s]
    const float* __restrict__ snd_lons_rad, // [nx_s]
    int ny_s,
    int nx_s,
    float* __restrict__ out_tc,             // [n_snd_lev, ny_s, nx_s] degC
    float* __restrict__ out_td,             // [n_snd_lev, ny_s, nx_s] degC
    float* __restrict__ out_u,              // [n_snd_lev, ny_s, nx_s] m/s
    float* __restrict__ out_v,              // [n_snd_lev, ny_s, nx_s] m/s
    float* __restrict__ out_z               // [n_snd_lev, ny_s, nx_s] m
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= nx_s || iy >= ny_s) return;

    float lat_rad = snd_lats_rad[iy];
    float lon_rad = snd_lons_rad[ix];

    float cos_lat = cosf(lat_rad);
    float x = cos_lat * cosf(lon_rad);
    float y = cos_lat * sinf(lon_rad);
    float z = sinf(lat_rad);

    float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    int p = 0;
    float X = 0.0f, Y = 0.0f;
    if (ax >= ay && ax >= az) {
        if (x > 0.0f) { p = 0; X = y / x; Y = z / x; }
        else          { p = 2; X = y / x; Y = -z / x; }
    } else if (ay >= ax && ay >= az) {
        if (y > 0.0f) { p = 1; X = -x / y; Y = z / y; }
        else          { p = 3; X = -x / y; Y = -z / y; }
    } else {
        if (z > 0.0f) { p = 4; X = y / z; Y = -x / z; }
        else          { p = 5; X = -y / z; Y = -x / z; }
    }

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    int ii = min(max((int)floorf((atanf(X) + 0.25f * PI) / d_angle), 0), N_CUBE - 1);
    int jj = min(max((int)floorf((atanf(Y) + 0.25f * PI) / d_angle), 0), N_CUBE - 1);
    int idx2 = idx2D(p, ii, jj);

    float ps_pa = fmaxf(ps[idx2], 30000.0f);
    float p_mid[NZ];
    float ln_p_mid[NZ];
    for (int k = 0; k < NZ; ++k) {
        float pm = 0.5f * ((A_half[k] + B_half[k] * ps_pa) + (A_half[k + 1] + B_half[k + 1] * ps_pa));
        p_mid[k] = pm;
        ln_p_mid[k] = logf(pm);
    }

    int n2_s = ny_s * nx_s;
    int s2 = iy * nx_s + ix;

    for (int il = 0; il < n_snd_lev; ++il) {
        float pt_hpa = snd_plev_hpa[il];
        float pt_pa  = pt_hpa * 100.0f;
        float ln_pt  = logf(pt_pa);

        float t_k, q_val, u_val, v_val, z_val;
        if (pt_pa >= p_mid[NZ - 1]) {
            int idx_b = idx3D(NZ - 1, p, ii, jj);
            t_k   = temp[idx_b];
            q_val = qv[idx_b];
            u_val = u_lon[idx_b];
            v_val = v_lat[idx_b];
            z_val = (phi[idx_b] / GRAV) - (RD * t_k / GRAV) * (ln_pt - ln_p_mid[NZ - 1]);
        } else if (pt_pa <= p_mid[0]) {
            int idx_t = idx3D(0, p, ii, jj);
            t_k   = temp[idx_t];
            q_val = qv[idx_t];
            u_val = u_lon[idx_t];
            v_val = v_lat[idx_t];
            z_val = phi[idx_t] / GRAV;
        } else {
            int k_lo = 0;
            for (int k = 0; k < NZ - 1; ++k) {
                if (pt_pa >= p_mid[k] && pt_pa < p_mid[k + 1]) {
                    k_lo = k;
                    break;
                }
            }
            int k_hi = k_lo + 1;
            float w = fminf(fmaxf((ln_pt - ln_p_mid[k_lo]) / (ln_p_mid[k_hi] - ln_p_mid[k_lo] + 1.0e-12f), 0.0f), 1.0f);
            int i_lo = idx3D(k_lo, p, ii, jj);
            int i_hi = idx3D(k_hi, p, ii, jj);
            t_k   = (1.0f - w) * temp[i_lo]  + w * temp[i_hi];
            q_val = (1.0f - w) * qv[i_lo]    + w * qv[i_hi];
            u_val = (1.0f - w) * u_lon[i_lo] + w * u_lon[i_hi];
            v_val = (1.0f - w) * v_lat[i_lo] + w * v_lat[i_hi];
            z_val = ((1.0f - w) * phi[i_lo]  + w * phi[i_hi]) / GRAV;
        }

        float tc = t_k - 273.15f;
        float td = post_qv_to_td_c(q_val, pt_hpa, tc);
        int o3 = il * n2_s + s2;
        out_tc[o3] = tc;
        out_td[o3] = td;
        out_u[o3]  = u_val;
        out_v[o3]  = v_val;
        out_z[o3]  = z_val;
    }
}
