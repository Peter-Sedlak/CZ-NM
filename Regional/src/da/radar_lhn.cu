// Regional/src/da/radar_lhn.cu — GPU Convective-Scale Radar Latent Heat Nudging (LHN) & Hydrometeor Spin-Up
// =========================================================================================================
// Stephan et al. (2008) / ICON-D2 style radar assimilation for Nowcast-on-Call:
//   - Where observed composite radar (CHMI MAXZ + DWD dmax + RainViewer) shows active storms (>= 20 dBZ)
//     stronger than the model, injects smooth height-weighted mid-tropospheric latent heating, column
//     moistening toward 96% RH, and 2-moment rain/graupel/cloud seeding with consistent number concentrations.
//   - Where calibrated CHMI/DWD coverage reports clear air (<-5 dBZ) while the model has spurious echoes
//     (>= 22 dBZ), gently suppresses false convection.
//   - Strictly tapered to 0 across the Davies lateral relaxation rim and cosine-tapered at window end.
//
// Compiled under strict IEEE-754 (NO --use_fast_math).

#include "common.cuh"

__device__ __forceinline__ float lhn_smoothstep(float e0, float e1, float x) {
    float t = fminf(fmaxf((x - e0) / fmaxf(e1 - e0, 1.0e-5f), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float lhn_qsat_water(float t_k, float p_pa) {
    float tc = fminf(fmaxf(t_k - 273.15f, -75.0f), 55.0f);
    float es = 611.2f * expf((17.67f * tc) / (tc + 243.5f));
    float p_eff = fmaxf(p_pa, es + 500.0f);
    return 0.622f * es / (p_eff - 0.378f * es);
}

__device__ __forceinline__ float lhn_dbz_to_rainrate(float dbz) {
    // Marshall-Palmer Z = 200 * R^1.6  =>  R = (10^(dBZ/10) / 200)^(1/1.6) [mm/h]
    if (dbz < 5.0f) return 0.0f;
    float d_cap = fminf(dbz, 68.0f);
    float z_lin = powf(10.0f, 0.1f * d_cap);
    return fminf(powf(z_lin / 200.0f, 0.625f), 120.0f);
}

extern "C" {

__global__ void kernel_advect_radar_2d(
    const float* __restrict__ dbz_in,        // [NY * NX] interior observed dBZ (NaN outside coverage)
    float* __restrict__ dbz_out,             // [NY * NX] advected observed dBZ
    const float* __restrict__ u_3d,          // [NZ * TOTAL_2D]
    const float* __restrict__ v_3d,          // [NZ * TOTAL_2D]
    const float* __restrict__ msft,          // [TOTAL_2D] map scale factor (nullable)
    int k_lo,
    int k_hi,
    float dt_adv,
    float dx_m,
    float dy_m
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;

    int col = (j + HALO) * NX_STRIDE + (i + HALO);
    float msf = (msft != nullptr) ? msft[col] : 1.0f;

    // Average mid-tropospheric (~750-550 hPa) steering flow over [k_lo..k_hi]
    float u_sum = 0.0f;
    float v_sum = 0.0f;
    int n_k = 0;
    for (int k = k_lo; k <= k_hi; ++k) {
        int idx = k * TOTAL_2D + col;
        u_sum += u_3d[idx];
        v_sum += v_3d[idx];
        ++n_k;
    }
    float inv_k = 1.0f / fmaxf((float)n_k, 1.0f);
    float u_s = u_sum * inv_k;
    float v_s = v_sum * inv_k;

    float x_dep = (float)i - (u_s * msf * dt_adv) / fmaxf(dx_m, 1.0f);
    float y_dep = (float)j - (v_s * msf * dt_adv) / fmaxf(dy_m, 1.0f);

    if (x_dep < 0.0f || x_dep > (float)(NX - 1) || y_dep < 0.0f || y_dep > (float)(NY - 1)) {
        dbz_out[j * NX + i] = nanf("");
        return;
    }

    int i0 = min(max((int)floorf(x_dep), 0), NX - 2);
    int j0 = min(max((int)floorf(y_dep), 0), NY - 2);
    float fx = fminf(fmaxf(x_dep - (float)i0, 0.0f), 1.0f);
    float fy = fminf(fmaxf(y_dep - (float)j0, 0.0f), 1.0f);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    float v00 = dbz_in[j0 * NX + i0];
    float v10 = dbz_in[j0 * NX + (i0 + 1)];
    float v01 = dbz_in[(j0 + 1) * NX + i0];
    float v11 = dbz_in[(j0 + 1) * NX + (i0 + 1)];

    // Strictly NaN-safe bilinear interpolation: blindspots stay NaN without bleeding
    float val_sum = 0.0f;
    float w_sum = 0.0f;
    if (isfinite(v00)) { val_sum += w00 * v00; w_sum += w00; }
    if (isfinite(v10)) { val_sum += w10 * v10; w_sum += w10; }
    if (isfinite(v01)) { val_sum += w01 * v01; w_sum += w01; }
    if (isfinite(v11)) { val_sum += w11 * v11; w_sum += w11; }

    dbz_out[j * NX + i] = (w_sum >= 0.5f) ? (val_sum / w_sum) : nanf("");
}

__global__ void kernel_radar_lhn_step(
    const float* __restrict__ dbz_obs,       // [NY * NX] interior observed dBZ (NaN outside coverage)
    const float* __restrict__ dbz_mod,       // [TOTAL_2D] model composite dBZ
    float* __restrict__ theta,               // [NZ * TOTAL_2D]
    float* __restrict__ qv,                  // [NZ * TOTAL_2D]
    float* __restrict__ qc,                  // [NZ * TOTAL_2D]
    float* __restrict__ nc,                  // [NZ * TOTAL_2D] cloud droplet number conc (Phase 5)
    float* __restrict__ qr,                  // [NZ * TOTAL_2D]
    float* __restrict__ qs,                  // [NZ * TOTAL_2D]
    float* __restrict__ qg,                  // [NZ * TOTAL_2D]
    float* __restrict__ nr,                  // [NZ * TOTAL_2D]
    float* __restrict__ ns,                  // [NZ * TOTAL_2D]
    float* __restrict__ ng,                  // [NZ * TOTAL_2D]
    const float* __restrict__ p_base,        // [NZ * TOTAL_2D]
    const float* __restrict__ p_prime,       // [NZ * TOTAL_2D]
    const float* __restrict__ z3d_w,         // [NZ * TOTAL_2D] interface heights [m]
    const float* __restrict__ davies_w,      // [NY * NX] interior Davies rim weight (nullable)
    float dt,
    float ramp_weight,
    int enable_clear_air_suppression
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= NX || j >= NY) return;

    int in_idx = j * NX + i;
    float z_obs = dbz_obs[in_idx];
    if (!isfinite(z_obs)) return;

    float rim = (davies_w != nullptr) ? davies_w[in_idx] : 0.0f;
    float taper = fmaxf(1.0f - rim, 0.0f) * ramp_weight;
    if (taper < 1.0e-4f) return;

    int col = (j + HALO) * NX_STRIDE + (i + HALO);
    float z_mod = dbz_mod[col];
    if (!isfinite(z_mod)) z_mod = -30.0f;

    bool do_spinup = (z_obs >= 18.0f) && (z_obs > z_mod + 3.0f);
    bool do_suppress = (enable_clear_air_suppression != 0) && (z_obs < -5.0f) && (z_mod >= 22.0f);
    if (!do_spinup && !do_suppress) return;

    float z_sfc = z3d_w[col];
    int nlay = NZ - 1;

    if (do_spinup) {
        float r_obs = lhn_dbz_to_rainrate(z_obs);
        float r_mod = lhn_dbz_to_rainrate(z_mod);
        float d_r = fminf(fmaxf((r_obs - r_mod) / 38.0f, 0.0f), 1.0f);
        float d_z = fminf(fmaxf((z_obs - fmaxf(z_mod, 10.0f)) / 32.0f, 0.0f), 1.0f);
        // Convective fraction: 0 for stratiform rain/snow (< 40 dBZ), ramps 0->1 across 40..52 dBZ (deep cores/hail)
        float conv_frac = lhn_smoothstep(40.0f, 52.0f, z_obs);
        // Target hydrometeor mixing ratio from observed reflectivity [kg/kg]
        float q_targ = fminf(fmaxf(0.00014f * powf(10.0f, (fminf(z_obs, 62.0f) - 24.0f) / 18.0f), 0.0f), 0.0032f);
        float seed_frac = fminf(dt / 260.0f, 0.22f) * taper * d_z;
        float moist_frac = fminf(dt / 360.0f, 0.25f) * taper * d_z;

        for (int k = 0; k < nlay; ++k) {
            int idx = k * TOTAL_2D + col;
            float z_mid = 0.5f * (z3d_w[idx] + z3d_w[idx + TOTAL_2D]);
            float z_agl = z_mid - z_sfc;
            if (z_agl < 300.0f || z_agl > 12500.0f) continue;

            // Smooth heating/moistening envelope peaking 2.0-7.5 km AGL (zero near surface!)
            float w_lo = lhn_smoothstep(750.0f, 2200.0f, z_agl);
            float w_hi = 1.0f - lhn_smoothstep(7500.0f, 11800.0f, z_agl);
            float prof = w_lo * w_hi;

            float p_tot = fmaxf(p_base[idx] + p_prime[idx], 5000.0f);
            float th_c = theta[idx];
            float exner = powf(p_tot / 100000.0f, 0.28571429f);
            float t_k = th_c * exner;
            float qsat = lhn_qsat_water(t_k, p_tot);

            // 1. Mid-tropospheric Latent Heat Nudging (gentle for stratiform, strong for convective cores >= 35 dBZ)
            // Phase 5: Taper heating smoothly as local condensate approaches target so energy+moisture+seeding
            // does not over-cook updrafts on 15-30 min windows.
            if (prof > 1.0e-3f && z_obs >= 22.0f) {
                float q_exist = qc[idx] + qr[idx] + qs[idx] + qg[idx];
                float cond_taper = 1.0f - 0.45f * fminf(q_exist / fmaxf(q_targ, 2.0e-4f), 1.0f);
                float heat_scale = (0.35f + 0.65f * lhn_smoothstep(30.0f, 45.0f, z_obs)) * cond_taper;
                float dth = dt * taper * prof * heat_scale * (0.0025f + 0.0085f * d_r) * d_z;
                dth = fminf(dth, 0.11f);
                theta[idx] = th_c + dth;
            }

            // 2. Column moistening toward 96% RH inside active precip column
            if (prof > 1.0e-3f) {
                float qv_c = qv[idx];
                float qv_t = 0.96f * qsat;
                if (qv_c < qv_t) {
                    qv[idx] = qv_c + moist_frac * prof * (qv_t - qv_c);
                }
            }

            // 3. Physically-Partitioned 2-Moment Hydrometeor Seeding:
            //    - Cloud water (qc + nc): keep 2-moment droplet number consistent (~10-12 um droplets)
            //    - Warm layer (T > 272.15 K): Rain (qr + nr)
            //    - Freezing layer & aloft (T <= 273.15 K): Snow (qs + ns) for stratiform (<40 dBZ),
            //      smoothly transitioning to Graupel (qg + ng) ONLY inside deep convective cores (>= 40 dBZ)!
            float qc_t = 0.00035f * prof * d_z;
            if (qc[idx] < qc_t) {
                float qc_new = qc[idx] + seed_frac * (qc_t - qc[idx]);
                qc[idx] = qc_new;
                if (nc != nullptr) {
                    nc[idx] = fmaxf(nc[idx], qc_new * 1.5e8f);
                }
            }
            if (t_k > 272.15f && z_agl <= 5500.0f) {
                float rain_env = lhn_smoothstep(300.0f, 900.0f, z_agl) * (1.0f - lhn_smoothstep(4000.0f, 5500.0f, z_agl));
                float qr_t = q_targ * rain_env;
                if (qr[idx] < qr_t) {
                    float qr_new = qr[idx] + seed_frac * (qr_t - qr[idx]);
                    qr[idx] = qr_new;
                    nr[idx] = fmaxf(nr[idx], qr_new * 1.8e6f);
                }
            }
            if (t_k <= 273.65f && z_agl >= 400.0f && z_agl <= 11000.0f) {
                float ice_env = lhn_smoothstep(400.0f, 1400.0f, z_agl) * (1.0f - lhn_smoothstep(7500.0f, 11000.0f, z_agl));
                // Stratiform snow (qs) dominates below 40 dBZ -> zero fake hail/graupel in winter rain!
                float qs_t = 0.85f * q_targ * ice_env * (1.0f - 0.70f * conv_frac);
                if (qs[idx] < qs_t) {
                    float qs_new = qs[idx] + seed_frac * (qs_t - qs[idx]);
                    qs[idx] = qs_new;
                    ns[idx] = fmaxf(ns[idx], qs_new * 2.5e6f);
                }
                // Graupel (qg) ONLY seeded in real deep convective cores (z_obs >= 40 dBZ)
                if (conv_frac > 0.01f && z_agl >= 1500.0f) {
                    float qg_t = 0.85f * q_targ * prof * conv_frac;
                    if (qg[idx] < qg_t) {
                        float qg_new = qg[idx] + seed_frac * (qg_t - qg[idx]);
                        qg[idx] = qg_new;
                        ng[idx] = fmaxf(ng[idx], qg_new * 1.2e6f);
                    }
                }
            }
        }
    } else if (do_suppress) {
        float sup_z = fminf(fmaxf((z_mod - 18.0f) / 30.0f, 0.0f), 1.0f);
        float dry_frac = fminf(dt / 600.0f, 0.14f) * taper * sup_z;
        float hyd_keep = 1.0f - fminf(dt / 420.0f, 0.16f) * taper * sup_z;

        for (int k = 0; k < nlay; ++k) {
            int idx = k * TOTAL_2D + col;
            float z_mid = 0.5f * (z3d_w[idx] + z3d_w[idx + TOTAL_2D]);
            float z_agl = z_mid - z_sfc;
            if (z_agl < 600.0f || z_agl > 11500.0f) continue;

            float prof = lhn_smoothstep(800.0f, 2000.0f, z_agl) * (1.0f - lhn_smoothstep(7500.0f, 11500.0f, z_agl));
            float p_tot = fmaxf(p_base[idx] + p_prime[idx], 5000.0f);
            float exner = powf(p_tot / 100000.0f, 0.28571429f);
            float t_k = theta[idx] * exner;
            float qsat = lhn_qsat_water(t_k, p_tot);

            // Gentle spurious-echo damping
            theta[idx] -= fminf(dt * taper * prof * 0.0018f * sup_z, 0.05f);
            float qv_cap = 0.82f * qsat;
            if (qv[idx] > qv_cap) {
                qv[idx] -= dry_frac * prof * (qv[idx] - qv_cap);
            }
            // Phase 5: Scale number concentrations proportionally with mass so mean particle sizes stay physical
            qr[idx] *= hyd_keep;
            qs[idx] *= hyd_keep;
            qg[idx] *= hyd_keep;
            nr[idx] *= hyd_keep;
            ns[idx] *= hyd_keep;
            ng[idx] *= hyd_keep;
        }
    }
}

} // extern "C"
