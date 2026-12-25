// src/phys/phys_lsm.cu - Full Land Surface Model (LSM) & Dynamic Slab Ocean Coupling
// Thin kernel wrapper around lsm_coupled.cuh & sfc_similarity.cuh (Phase 1B).
// Keeps lsm_init_soil_kernel and standalone lsm_surface_balance_kernel available for
// cold-start initialization, unit tests, and legacy drivers; operational run_3d_seasonal.py
// invokes the unified implicit pbl_lsm_coupled_kernel in phys_pbl.cu for exact energy/water closure.
#include "common.cuh"
#include "phys/sfc_similarity.cuh"
#include "phys/lsm_coupled.cuh"

// -----------------------------------------------------------------------------
// 1. Kernel: Soil Thermal Layer & Hydrology Initialization (Cold Start)
// -----------------------------------------------------------------------------
extern "C" __global__ void lsm_init_soil_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ h_topo,
    const float* __restrict__ landmask,
    const int*   __restrict__ soil_type,
    const float* __restrict__ tsurf,
    float* __restrict__ tsoil,
    float* __restrict__ smoist,
    float* __restrict__ snow_water,
    const float* __restrict__ ice_fraction,
    float day_of_year,
    const float* __restrict__ fveg
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float phi_lat = lat[idx2];
    float sin_lat = sinf(phi_lat);
    float cos_lat = cosf(phi_lat);
    float h_m     = h_topo[idx2];
    float mask    = landmask[idx2];
    float t_sfc   = tsurf[idx2];

    int st = (soil_type != nullptr) ? soil_type[idx2] : 6;
    if (st < 1 || st > 16) st = 6;
    float theta_sat  = SOIL_MAXSMC[st];
    float theta_fc   = SOIL_REFSMC[st];
    float theta_wilt = SOIL_WLTSMC[st];

    float t_deep = calc_t_deep(phi_lat, sin_lat, cos_lat, h_m, mask, day_of_year);

    if (mask < 0.5f) {
        float f_ice = (ice_fraction != nullptr) ? ice_fraction[idx2] : 0.0f;
        float t_ocean    = (f_ice > 0.0f) ? T_FREEZE_SEA : fmaxf(t_sfc, T_FREEZE_SEA);
        float t_ice_skin = (f_ice > 0.0f) ? fminf(t_sfc, T_MELT_ICE) : t_ocean;

        tsoil[0 * TOTAL_2D + idx2] = (f_ice > 0.0f) ? t_ice_skin : t_ocean;
        tsoil[1 * TOTAL_2D + idx2] = t_ocean;
        tsoil[2 * TOTAL_2D + idx2] = t_ocean;
        tsoil[3 * TOTAL_2D + idx2] = t_ocean;

        if (snow_water != nullptr) snow_water[idx2] = 0.0f;
        if (smoist != nullptr) {
            for (int k = 0; k < 4; ++k) smoist[k * TOTAL_2D + idx2] = 0.45f;
        }
    } else {
        tsoil[0 * TOTAL_2D + idx2] = 0.90f * t_sfc + 0.10f * t_deep;
        tsoil[1 * TOTAL_2D + idx2] = 0.65f * t_sfc + 0.35f * t_deep;
        tsoil[2 * TOTAL_2D + idx2] = 0.35f * t_sfc + 0.65f * t_deep;
        tsoil[3 * TOTAL_2D + idx2] = 0.05f * t_sfc + 0.95f * t_deep;

        if (smoist != nullptr) {
            float sm_val;
            if (mask > 1.5f || st == 16) {
                sm_val = 0.0f;
            } else {
                float f_clim;
                if (fveg != nullptr) {
                    float fv = fminf(fmaxf(fveg[idx2], 0.0f), 1.0f);
                    f_clim = fminf(fmaxf(0.15f + 0.75f * fv, 0.08f), 0.95f);
                } else {
                    float phi_deg = fabsf(phi_lat * (180.0f / PI));
                    float tropical_wet    = 0.40f * expf(-0.5f * (phi_deg / 12.0f) * (phi_deg / 12.0f));
                    float subtropical_dry = 0.45f * expf(-0.5f * ((phi_deg - 24.0f) / 9.0f) * ((phi_deg - 24.0f) / 9.0f));
                    float temperate_wet   = 0.25f * expf(-0.5f * ((phi_deg - 52.0f) / 14.0f) * ((phi_deg - 52.0f) / 14.0f));
                    f_clim = fminf(fmaxf(0.55f + tropical_wet - subtropical_dry + temperate_wet, 0.08f), 0.95f);
                }
                sm_val = theta_wilt + f_clim * (theta_fc - theta_wilt);
                sm_val = fminf(fmaxf(sm_val, theta_wilt * 0.9f), theta_sat * 0.95f);
            }
            for (int k = 0; k < 4; ++k) smoist[k * TOTAL_2D + idx2] = sm_val;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Standalone LSM Kernel (Backwards-compatible wrapper with unified similarity)
// -----------------------------------------------------------------------------
extern "C" __global__ void lsm_surface_balance_kernel(
    const float* __restrict__ lon,
    const float* __restrict__ lat,
    const float* __restrict__ h_topo,
    const float* __restrict__ landmask,
    const int*   __restrict__ soil_type,
    float* __restrict__ albedo,
    const float* __restrict__ z0,
    const float* __restrict__ swdown,
    const float* __restrict__ lwdown,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ ua,
    const float* __restrict__ ub,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ precip_step,
    float* __restrict__ tsurf,
    float* __restrict__ tsoil,
    float* __restrict__ smoist,
    float* __restrict__ snow_water,
    float* __restrict__ qsurf,
    float* __restrict__ hfx,
    float* __restrict__ qfx,
    float* __restrict__ ghfx,
    float* __restrict__ ice_fraction,
    float dt_lsm,
    float day_of_year,
    int enable_moisture,
    int couple_ocean,
    int enable_aerosol,
    const float* __restrict__ aero_dust,
    const float* __restrict__ aero_bc,
    const float* __restrict__ fveg,
    const float* __restrict__ lai,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ f_woody,
    const float* __restrict__ snow_step,
    float* __restrict__ snow_rho,
    float* __restrict__ snow_albedo,
    float* __restrict__ snow_t,
    float* __restrict__ snow_liq
) {
    (void)lon;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2    = idx2D(p, i, j);
    int idx_bot = idx3D(NZ - 1, p, i, j);

    float ps_val     = ps[idx2];
    float p_half_top = A_half[NZ - 1] + B_half[NZ - 1] * ps_val;
    float p_half_bot = A_half[NZ]     + B_half[NZ]     * ps_val;
    float p_bot      = 0.5f * (p_half_top + p_half_bot);
    float exn_bot    = powf(p_bot  / P_REF, KAPPA);
    float exn_sfc    = powf(ps_val / P_REF, KAPPA);

    float th_bot  = theta[idx_bot];
    float q_air   = (enable_moisture != 0) ? fmaxf(qv[idx_bot], 0.0f) : 0.0f;
    float T_air   = th_bot * exn_bot;
    float Tv_air  = T_air * (1.0f + 0.608f * q_air);
    float rho_air = p_bot / (RD * Tv_air);
    float th_v1   = Tv_air / exn_bot;

    float u1 = ua[idx_bot], u2 = ub[idx_bot];
    float u_cnt = g11_inv[idx2] * u1 + g12_inv[idx2] * u2;
    float v_cnt = g12_inv[idx2] * u1 + g22_inv[idx2] * u2;
    float wspd_bot = sqrtf(fmaxf(u1 * u_cnt + u2 * v_cnt, 0.0f));

    int st = (soil_type != nullptr) ? soil_type[idx2] : 6;
    if (st < 1 || st > 16) st = 6;
    float f_ice = (ice_fraction != nullptr) ? ice_fraction[idx2] : 0.0f;
    float swe   = (snow_water != nullptr) ? snow_water[idx2] : 0.0f;
    float q_sfc_prev = (enable_moisture != 0 && qsurf != nullptr) ? qsurf[idx2] : 0.0f;

    SfcSimResult sim = compute_sfc_similarity(
        landmask[idx2], st, z0[idx2], tsurf[idx2], q_sfc_prev,
        th_v1, ps_val, p_bot, rho_air, wspd_bot, f_ice, swe
    );

    float H_out = 0.0f, E_out = 0.0f;
    solve_lsm_surface_coupled(
        idx2, idx_bot, ps_val, p_bot, exn_bot, exn_sfc, rho_air, T_air, q_air, sim,
        th_bot, 0.0f, q_air, 0.0f,
        lat, h_topo, landmask, soil_type, albedo, swdown, lwdown, precip_step,
        tsurf, tsoil, smoist, snow_water, qsurf, hfx, qfx, ghfx, ice_fraction,
        dt_lsm, day_of_year, enable_moisture, couple_ocean, enable_aerosol,
        aero_dust, aero_bc, fveg, lai, ocean_mask, f_woody, snow_step,
        snow_rho, snow_albedo, snow_t, snow_liq, nullptr, nullptr,
        nullptr, nullptr,
        H_out, E_out
    );
}
