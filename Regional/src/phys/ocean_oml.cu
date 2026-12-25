/*
 * ocean_oml.cu — GPU Shelf-Aware 2-Layer Pollard-Rhines-Thompson / PWP 1D Ocean OML
 * =================================================================================
 * Phase 3A Scientific Upgrades:
 *   1. Real 2D ocean bathymetry cap H_bathy(i,j) on mixed-layer depth (prevents
 *      150 m deepening in 30 m North Sea, Baltic, and northern Adriatic shelves).
 *   2. Exact heat-conserving 2-layer thermal structure (h_ml, t_ml, h_deep, t_rem)
 *      over undisturbed seasonal thermocline T_ref(z) = max(t0 - gamma*(z-h0), Tf):
 *      - Winter cooling convection deepens conservatively without clamping T_sub
 *        to t_flux (fixes winter cooling heat non-conservation!).
 *      - Calm-day / diurnal Monin-Obukhov shoaling conservatively deposits shed
 *        warm water into the remnant layer [h_ml, h_deep] (zero heat destruction!).
 *   3. Analytic Jerlov Type IB shortwave penetration (R=0.67, zeta1=1m, zeta2=17m)
 *      partitioning absorbed SW across [0, h_ml], [h_ml, h_deep], and deep ocean
 *      (with seafloor absorption on shallow shelves where h == H_bathy).
 *   4. Allows frozen sea-ice cells to thaw when net surface flux q_net > 0 instead
 *      of permanently locking cells based on initial t0.
 *   5. Exact analytical Coriolis inertial rotation of slab currents (u_ml, v_ml)
 *      fed back into lsm_surface.cu as relative ocean wind (u0 - uml, v0 - vml).
 *
 * Compiled under strict IEEE-754 (NO --use_fast_math).
 */

#include "common.cuh"

#define OML_RHO_W      1025.0f      // Seawater density [kg/m^3]
#define OML_CP_W       3985.0f      // Seawater specific heat [J/(kg*K)]
#define OML_RHO_CP     4084625.0f   // rho_w * cp_w [J/(m^3*K)]
#define OML_SIGMA_SB   5.670374e-8f // Stefan-Boltzmann constant [W/(m^2*K^4)]
#define OML_EPS_SEA    0.985f       // Open-water broadband LW emissivity
#define OML_OMEGA_E    7.292115e-5f // Earth rotation rate [rad/s]
#define OML_DEG2RAD    0.0174532925f
#define OML_T_FREEZE   271.35f      // Seawater freezing point (-1.8 C) [K]
#define OML_T_MAX      309.15f      // Upper physical SST guard (+36 C) [K]
#define OML_H_MIN      5.0f         // Minimum mixed-layer depth [m]
#define OML_H_MAX      150.0f       // Global upper MLD cap [m]
#define OML_DAMP_INV   (1.0f / (4.0f * 86400.0f)) // 4-day slab current damping [1/s]

__device__ inline float oml_jerlov_I(float z) {
    return 0.67f * expf(-z) + 0.33f * expf(-z * (1.0f / 17.0f));
}

// Exact integral of undisturbed seasonal thermocline T_ref(z) = max(t0 - gamma * max(z - h0, 0), T_FREEZE)
// over [z_a, z_b] assuming z_b >= z_a >= h0.
__device__ inline float oml_thermocline_integral(
    float z_a, float z_b, float t0, float h0, float gamma_lapse
) {
    float dz = fmaxf(z_b - z_a, 0.0f);
    if (dz <= 0.0f) return 0.0f;
    if (gamma_lapse <= 1.0e-7f) {
        return fmaxf(t0, OML_T_FREEZE) * dz;
    }
    float t_a_raw = t0 - gamma_lapse * fmaxf(z_a - h0, 0.0f);
    float t_b_raw = t0 - gamma_lapse * fmaxf(z_b - h0, 0.0f);
    if (t_a_raw <= OML_T_FREEZE) {
        return OML_T_FREEZE * dz;
    }
    if (t_b_raw >= OML_T_FREEZE) {
        return 0.5f * (t_a_raw + t_b_raw) * dz;
    }
    // Freezing floor reached at z_frz inside (z_a, z_b): piecewise exact integral
    float z_frz = h0 + (t0 - OML_T_FREEZE) / gamma_lapse;
    float dz1 = fmaxf(z_frz - z_a, 0.0f);
    float dz2 = fmaxf(z_b - z_frz, 0.0f);
    return 0.5f * (t_a_raw + OML_T_FREEZE) * dz1 + OML_T_FREEZE * dz2;
}

extern "C" {

__global__ void kernel_ocean_oml_step(
    float* __restrict__ tsk,            // [TOTAL_2D] Surface skin temp (updated on water) [K]
    float* __restrict__ tml,            // [TOTAL_2D] Ocean mixed-layer temperature [K]
    const float* __restrict__ t0ml,     // [TOTAL_2D] Initial mixed-layer temperature [K]
    float* __restrict__ hml,            // [TOTAL_2D] Ocean mixed-layer depth [m]
    const float* __restrict__ h0ml,     // [TOTAL_2D] Initial mixed-layer depth [m]
    float* __restrict__ h_deep_arr,     // [TOTAL_2D] Deepest mixed depth >= h_ml (remnant layer base) [m]
    float* __restrict__ t_rem_arr,      // [TOTAL_2D] Remnant layer temperature [h_ml, h_deep] [K]
    float* __restrict__ uml,            // [TOTAL_2D] Mixed-layer eastward current [m/s]
    float* __restrict__ vml,            // [TOTAL_2D] Mixed-layer northward current [m/s]
    const float* __restrict__ bathy_h,  // [TOTAL_2D] Real ocean bathymetry depth [m] (nullable -> OML_H_MAX)
    const float* __restrict__ fr_land,  // [TOTAL_2D] Land fraction (0=water, 1=land)
    const float* __restrict__ lat_deg,  // [TOTAL_2D] Latitude [degrees]
    const float* __restrict__ tau_x,    // [TOTAL_2D] Atmospheric surface drag x [N/m^2] (ocean stress = -tau_x)
    const float* __restrict__ tau_y,    // [TOTAL_2D] Atmospheric surface drag y [N/m^2] (ocean stress = -tau_y)
    const float* __restrict__ hfx,      // [TOTAL_2D] Upward sensible heat flux [W/m^2]
    const float* __restrict__ qfx,      // [TOTAL_2D] Upward latent heat flux [W/m^2]
    const float* __restrict__ swdown,   // [TOTAL_2D] Downward SW flux [W/m^2]
    const float* __restrict__ lwdown,   // [TOTAL_2D] Downward LW flux [W/m^2]
    const float* __restrict__ albedo,   // [TOTAL_2D] Surface albedo
    const float* __restrict__ gsw_in,   // [TOTAL_2D] Exact RRTMG absorbed SW (nullable) [W/m^2]
    const float* __restrict__ bdy_w,    // [NY * NX] Physical-domain Davies boundary sponge weight (nullable) [0..1]
    float gamma_lapse,                  // Deep-water thermocline lapse rate dT/dz [K/m] (default 0.14)
    float dt                            // Physics timestep [s]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int idx = tj * NX_STRIDE + ti;
    bool in_phys = (ti >= HALO && ti < NX + HALO && tj >= HALO && tj < NY + HALO);

    // Only active on water points
    if (fr_land[idx] >= 0.5f) return;

    // Local seafloor bathymetry cap (prevents 150 m deepening on 30 m North Sea / Baltic / Adriatic shelves!)
    float h_max_loc = (bathy_h != nullptr)
        ? fminf(fmaxf(bathy_h[idx], OML_H_MIN), OML_H_MAX)
        : OML_H_MAX;

    float t_cur  = tml[idx];
    float t0     = t0ml[idx];
    float h_old  = fminf(fmaxf(hml[idx], OML_H_MIN), h_max_loc);
    float h0     = fminf(fmaxf(h0ml[idx], OML_H_MIN), h_max_loc);
    float h_deep = fminf(fmaxf(h_deep_arr[idx], fmaxf(h_old, h0)), h_max_loc);
    float t_rem  = t_rem_arr[idx];
    float u_cur  = uml[idx];
    float v_cur  = vml[idx];

    // -------------------------------------------------------------------------
    // 1. Net Ocean Surface Heat Budget [W/m^2] + Jerlov Type IB SW Penetration
    // -------------------------------------------------------------------------
    float sw_abs = (gsw_in != nullptr)
        ? fmaxf(gsw_in[idx], 0.0f)
        : (1.0f - fminf(fmaxf(albedo[idx], 0.04f), 0.75f)) * fmaxf(swdown[idx], 0.0f);
    float t2 = t_cur * t_cur;
    float lw_net  = OML_EPS_SEA * (fmaxf(lwdown[idx], 50.0f) - OML_SIGMA_SB * t2 * t2);
    float q_nonsw = lw_net - hfx[idx] - qfx[idx];
    float q_net   = sw_abs + q_nonsw;

    // Sea-ice covered water (T <= -1.55 C): allow thawing when q_net > 0 instead of permanent lock!
    if (t_cur <= OML_T_FREEZE + 0.25f) {
        float damp_ice = expf(-dt * OML_DAMP_INV);
        uml[idx] = u_cur * damp_ice;
        vml[idx] = v_cur * damp_ice;
        if (q_net <= 0.0f) {
            // Cooling under sea ice: keep pinned at freezing/current ice skin temp
            return;
        }
        // Positive net heat flux: melt/warm toward open-water regime
        float t_thaw = fminf(t_cur + (q_net / (OML_RHO_CP * h_old)) * dt, OML_T_MAX);
        tml[idx] = t_thaw;
        tsk[idx] = t_thaw;
        if (h_deep <= h_old + 1.0e-3f) {
            t_rem_arr[idx] = t_thaw;
        }
        return;
    }

    // Jerlov Type IB shortwave partitioning across [0, h_old] and remnant [h_old, h_deep]
    // On shallow shelves reaching seafloor (h == h_max_loc), I(h_max_loc) = 0 -> seafloor absorbs residual.
    float I_ml   = (h_old  >= h_max_loc - 1.0e-3f) ? 0.0f : oml_jerlov_I(h_old);
    float I_deep = (h_deep >= h_max_loc - 1.0e-3f) ? 0.0f : oml_jerlov_I(h_deep);
    float q_ml   = q_nonsw + sw_abs * (1.0f - I_ml);
    float q_rem  = sw_abs * fmaxf(I_ml - I_deep, 0.0f);

    float t_flux = t_cur + (q_ml / (OML_RHO_CP * h_old)) * dt;
    t_flux = fminf(fmaxf(t_flux, OML_T_FREEZE), OML_T_MAX);

    float dz_rem_init = fmaxf(h_deep - h_old, 0.0f);
    if (dz_rem_init > 1.0e-3f) {
        t_rem = fminf(fmaxf(t_rem + (q_rem / (OML_RHO_CP * dz_rem_init)) * dt, OML_T_FREEZE), OML_T_MAX);
    } else {
        t_rem = t_flux;
    }

    // -------------------------------------------------------------------------
    // 2. Exact Analytical Coriolis Inertial Rotation + Wind Stress Forcing
    //    dU/dt = f*V + ax - damp*U,   dV/dt = -f*U + ay - damp*V
    //    Ocean wind stress is equal and opposite to atmospheric drag (-tau_x, -tau_y)
    // -------------------------------------------------------------------------
    float inv_rho_h = 1.0f / (OML_RHO_W * h_old);
    float tx_val = tau_x[idx];
    float ty_val = tau_y[idx];
    float ax = -tx_val * inv_rho_h;
    float ay = -ty_val * inv_rho_h;

    float f_cor = 2.0f * OML_OMEGA_E * sinf(lat_deg[idx] * OML_DEG2RAD);
    float fdt = f_cor * dt;
    float u_new, v_new;
    if (fabsf(fdt) > 1.0e-4f) {
        float c = cosf(fdt);
        float s = sinf(fdt);
        float u_eq = ay / f_cor;
        float v_eq = -ax / f_cor;
        float du = u_cur - u_eq;
        float dv = v_cur - v_eq;
        u_new = u_eq + du * c + dv * s;
        v_new = v_eq - du * s + dv * c;
    } else {
        u_new = u_cur + (ax + f_cor * v_cur) * dt;
        v_new = v_cur + (ay - f_cor * u_cur) * dt;
    }

    float damp = expf(-dt * OML_DAMP_INV);
    u_new = fminf(fmaxf(u_new * damp, -3.5f), 3.5f);
    v_new = fminf(fmaxf(v_new * damp, -3.5f), 3.5f);

    // -------------------------------------------------------------------------
    // 3. Exact Heat-Conserving 2-Layer PRT Bulk Richardson Entrainment & Winter Convection
    //    Solves g * alpha * (T_mix(h) - T_base(h)) * h = KE_0 * (h_old / h)^2
    //    NEVER clamps T_sub to t_flux -> exact heat conservation during winter cooling!
    // -------------------------------------------------------------------------
    float alpha_w = fminf(fmaxf(1.5e-4f + 1.0e-5f * (t_flux - 283.15f), 5.0e-5f), 3.6e-4f);
    float g_alpha = GRAV * alpha_w;

    float h_new = h_old;
    float t_new = t_flux;
    float ke0 = u_new * u_new + v_new * v_new;
    bool deepened = false;

    auto eval_mix = [&](float z_c, float& t_mix_out, float& t_base_out) {
        // Part 1: Remnant layer [h_old, min(z_c, h_deep)] at exact temperature t_rem
        float z1 = fminf(z_c, h_deep);
        float dh1 = fmaxf(z1 - h_old, 0.0f);
        float E1 = dh1 * t_rem;
        // Part 2: Undisturbed seasonal thermocline [max(h_old, h_deep), z_c]
        float z2 = fmaxf(h_old, h_deep);
        float E2 = oml_thermocline_integral(z2, z_c, t0, h0, gamma_lapse);
        t_mix_out = (h_old * t_flux + E1 + E2) / fmaxf(z_c, OML_H_MIN);
        if (z_c < h_deep - 1.0e-3f) {
            t_base_out = t_rem;
        } else {
            t_base_out = fmaxf(t0 - gamma_lapse * fmaxf(z_c - h0, 0.0f), OML_T_FREEZE);
        }
    };

    if (h_old < h_max_loc - 0.05f) {
        // Actual temperature immediately below current mixed layer base (unclamped!)
        float t_sub_old = (h_deep > h_old + 1.0e-3f)
            ? t_rem
            : fmaxf(t0 - gamma_lapse * fmaxf(h_old - h0, 0.0f), OML_T_FREEZE);
        float dT_old = t_flux - t_sub_old; // Can be negative under winter cooling -> convective overturning!

        // Trigger deepening if statically unstable (dT_old < 0) OR Richardson-unstable (g*alpha*dT*h < ke0)
        if ((dT_old < -1.0e-5f) || (ke0 > 1.0e-4f && g_alpha * dT_old * h_old < ke0)) {
            deepened = true;
            // Check if even full column h_max_loc remains unstable
            float t_mix_max, t_base_max;
            eval_mix(h_max_loc, t_mix_max, t_base_max);
            float ratio_max = h_old / h_max_loc;
            if (g_alpha * (t_mix_max - t_base_max) * h_max_loc <= ke0 * ratio_max * ratio_max) {
                h_new = h_max_loc;
                t_new = t_mix_max;
            } else {
                // 16-step bisection in [h_old, h_max_loc] (< 2 mm precision)
                float lo = h_old;
                float hi = h_max_loc;
                #pragma unroll
                for (int it = 0; it < 16; ++it) {
                    float mid = 0.5f * (lo + hi);
                    float t_mix_m, t_base_m;
                    eval_mix(mid, t_mix_m, t_base_m);
                    float ratio = h_old / mid;
                    float lhs = g_alpha * (t_mix_m - t_base_m) * mid;
                    float rhs = ke0 * ratio * ratio;
                    if (lhs < rhs) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                h_new = 0.5f * (lo + hi);
                float t_base_fin;
                eval_mix(h_new, t_new, t_base_fin);
            }
            if (h_new > h_old) {
                float mom_fac = h_old / h_new;
                u_new *= mom_fac;
                v_new *= mom_fac;
                if (h_new >= h_deep - 1.0e-3f) {
                    h_deep = h_new;
                    t_rem  = t_new;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Exact Heat-Conserving PWP / Monin-Obukhov Calm-Day Shoaling
    //    Shed layer [h_new, h_old] at t_flux is conservatively merged into remnant
    //    layer [h_old, h_deep] -> ZERO artificial heat destruction!
    // -------------------------------------------------------------------------
    if (!deepened && q_ml > 20.0f && h_old > OML_H_MIN + 0.05f) {
        float tau_mag = sqrtf(tx_val * tx_val + ty_val * ty_val);
        float u_star  = sqrtf(tau_mag / OML_RHO_W);
        float B_sfc   = g_alpha * q_ml / OML_RHO_CP;
        float h_mo    = (B_sfc > 1.0e-10f) ? ((u_star * u_star * u_star) / (0.4f * B_sfc)) : h0;
        float h_target = fminf(fmaxf(h_mo, OML_H_MIN), h0);

        if (h_old > h_target + 0.05f) {
            float tau_shoal = (h_old > h0) ? (24.0f * 3600.0f) : (6.0f * 3600.0f);
            float dh_shoal  = fminf((h_old - h_target) * fminf(dt / tau_shoal, 0.25f), h_old - OML_H_MIN);
            if (dh_shoal > 1.0e-5f) {
                h_new = h_old - dh_shoal;
                float dz_rem_old = fmaxf(h_deep - h_old, 0.0f);
                float dz_rem_new = dz_rem_old + dh_shoal;
                t_rem = (dz_rem_old * t_rem + dh_shoal * t_flux) / dz_rem_new;
            }
        }
    }

    // Keep outer Davies boundary rim softly anchored toward initial SST so lateral inflows match LBCs
    if (bdy_w != nullptr) {
        float bw = in_phys
            ? fminf(fmaxf(bdy_w[(tj - HALO) * NX + (ti - HALO)], 0.0f), 1.0f)
            : 1.0f;
        if (bw > 0.01f) {
            float relax = fminf(bw * dt / 3600.0f, 0.25f);
            t_new = t_new + relax * (t0 - t_new);
        }
    }

    t_new  = fminf(fmaxf(t_new, OML_T_FREEZE), OML_T_MAX);
    h_new  = fminf(fmaxf(h_new, OML_H_MIN), h_max_loc);
    h_deep = fminf(fmaxf(h_deep, h_new), h_max_loc);
    t_rem  = fminf(fmaxf(t_rem, OML_T_FREEZE), OML_T_MAX);

    tml[idx]        = t_new;
    hml[idx]        = h_new;
    h_deep_arr[idx] = h_deep;
    t_rem_arr[idx]  = t_rem;
    uml[idx]        = u_new;
    vml[idx]        = v_new;
    tsk[idx]        = t_new;
}

} // extern "C"
