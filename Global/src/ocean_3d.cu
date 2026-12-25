// src/ocean_3d.cu - 3D Baroclinic Hydrostatic Boussinesq Ocean Dynamical Core for CZ-NM
// Split-explicit mode-splitting: fast 2D barotropic subcycling (dt_2d ~ 30s)
// and slow 3D baroclinic momentum and tracer transport (dt_3d = 900s - 1800s).
// Unified C160 Cubed-Sphere memory layout matching atmospheric dycore.

#include "common.cuh"

// -----------------------------------------------------------------------------
// Ocean Model Constants
// -----------------------------------------------------------------------------
#ifndef NZ_OCN_CONFIG
#define NZ_OCN_CONFIG 44
#endif
constexpr int NZ_OCN           = NZ_OCN_CONFIG;
constexpr int TOTAL_3D_OCN     = NZ_OCN * TOTAL_2D;

constexpr float RHO_0          = 1025.0f;     // Reference seawater density (kg/m^3)
constexpr float INV_RHO_0      = 1.0f / RHO_0;
constexpr float CP_SW          = 3996.0f;     // Seawater specific heat capacity (J / (kg * K))
constexpr float INV_CP_SW      = 1.0f / CP_SW;
constexpr float S_REF          = 34.70f;      // Reference salinity (psu)
constexpr float CD_BOT         = 2.5e-3f;     // Bottom drag coefficient
constexpr float OCN_DX_SCALE   = 160.0f / static_cast<float>(N_CUBE);
constexpr float OCN_DX_SCALE2  = OCN_DX_SCALE * OCN_DX_SCALE;
constexpr float NU_H_OCN       = 2.0e4f * OCN_DX_SCALE2; // Horizontal eddy viscosity (m^2/s)
constexpr float NU_DIV_BT      = 2.0e5f * OCN_DX_SCALE2; // Barotropic divergence damping (m^2/s)
constexpr float KAPPA_ETA_BT   = 1.2e5f * OCN_DX_SCALE2; // Barotropic SSH Rhie-Chow stabilization (m^2/s, gentle on gyres)
constexpr float KH_H_OCN       = 6.0e2f * OCN_DX_SCALE;  // Redi/GM isopycnal diffusivity (600 m^2/s @ C160, 375 @ C256, 300 @ C320)
constexpr float S_MAX_GM_REDI  = 5.0e-3f;                // Maximum tapered isopycnal slope for GM/Redi stability
constexpr float KV_BG_OCN      = 1.0e-5f;     // Background vertical diffusivity (m^2/s)
constexpr float KV_MLD_OCN     = 2.5e-3f;     // Mixed layer vertical diffusivity (m^2/s) for winter/wind MLD mixing
constexpr float AV_BG_OCN      = 1.0e-4f;     // Background vertical viscosity (m^2/s)
constexpr float AV_MLD_OCN     = 1.8e-2f;     // Mixed layer vertical viscosity (m^2/s)
constexpr float H_BT_MIN       = 20.0f;       // Minimum effective depth for 2D barotropic drag/wind (m)
constexpr float H_WAVE_BT      = 2500.0f;     // Uniform reference depth for fast 2D gravity-wave relaxation (m)
constexpr float ETA_CLAMP_MAX  = 2.5f;        // Physical SSH dynamic topography safety bound (m)

constexpr float D_ANGLE_OCN    = (0.5f * PI) / static_cast<float>(N_CUBE);
constexpr float INV_DX2_OCN    = 1.0f / (R_EARTH * R_EARTH * D_ANGLE_OCN * D_ANGLE_OCN);

// Localized damping parameters for enclosed & marginal basins (Black Sea, Caspian, Baltic, Persian Gulf, etc.)
constexpr float GAMMA_ETA_MARGINAL = 6.0e-4f;  // Relaxation damping on d_eta/dt in enclosed basins (tau ~ 28 min)
constexpr float R_DRAG_MARGINAL    = 1.0e-3f;  // Linear Rayleigh drag on barotropic flow in enclosed basins (tau ~ 16 min)

// -----------------------------------------------------------------------------
// Seawater Equation of State (Jackett & McDougall 1995: exact potential-temperature EOS)
// Takes potential temperature theta (degC), practical salinity S (psu), gauge pressure p_bar (bar).
// Exact thermobaricity & cabbeling down to 6000 m; check value rho(3C, 35.5, 300 bar) = 1041.83267 kg/m^3.
// -----------------------------------------------------------------------------
__device__ inline float calc_seawater_density(float theta, float S, float p_bar) {
    float T = theta;
    float rhow = 999.842594f + T * (6.793952e-2f + T * (-9.095290e-3f + T * (1.001685e-4f + T * (-1.120083e-6f + T * 6.536332e-9f))));
    float A    = 8.24493e-1f + T * (-4.0899e-3f + T * (7.6438e-5f + T * (-8.2467e-7f + T * 5.3875e-9f)));
    float B    = -5.72466e-3f + T * (1.0227e-4f - 1.6546e-6f * T);
    float C    = 4.8314e-4f;
    float S_safe = fmaxf(S, 0.0f);
    float sqrtS  = sqrtf(S_safe);
    float rho0   = rhow + A * S_safe + B * sqrtS * S_safe + C * S_safe * S_safe;

    // Jackett & McDougall (1995) Table A1 secant bulk modulus K(theta, S, p_bar)
    float Kw = 19659.33f + T * (144.4304f + T * (-1.706103f + T * (9.648704e-3f - 4.190253e-5f * T)));
    float KA = 52.84855f + T * (-3.101089e-1f + T * (6.283263e-3f - 5.084188e-5f * T));
    float KB = 3.886640e-1f + T * (9.085835e-3f - 4.619924e-4f * T);
    float K0 = Kw + KA * S_safe + KB * sqrtS * S_safe;

    float Aw = 3.186519f + T * (2.212276e-2f + T * (-2.984642e-4f + T * 1.956415e-6f));
    float As = S_safe * (6.704388e-3f + T * (-1.847318e-4f + T * 2.059331e-7f)) + 1.480266e-4f * sqrtS * S_safe;
    float Bw = 2.102898e-4f + T * (-1.202016e-5f + T * 1.394680e-7f);
    float Bs = S_safe * (-2.040237e-6f + T * (6.128773e-8f + T * 6.207323e-10f));

    float K = K0 + p_bar * (Aw + As) + (p_bar * p_bar) * (Bw + Bs);
    return rho0 / (1.0f - p_bar / K);
}

// Reconstruct halo k_bot & partial-cell dz_3d directly from nearest-neighbor halo ocean_mask & bathy_h
// Guarantees exact bathy_h == sum(dz_3d) and discrete integer k_bot in all cubed-sphere seam halos.
extern "C" __global__ void ocean_reconstruct_halo_grid_kernel(
    const float* __restrict__ ocean_mask,
    float*       __restrict__ bathy_h,
    const float* __restrict__ z_w,
    const float* __restrict__ dz_nom,
    int*         __restrict__ k_bot,
    float*       __restrict__ dz_3d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;
    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE) return; // Halo cells only

    int idx2 = idx2D(p, i, j);
    if (ocean_mask[idx2] > 0.5f) {
        float h_val = fminf(fmaxf(bathy_h[idx2], 20.0f), 5500.0f);
        int kb = NZ_OCN - 1;
        for (int k = 0; k < NZ_OCN; ++k) {
            if (h_val <= z_w[k + 1]) {
                kb = k;
                break;
            }
        }
        k_bot[idx2] = kb;
        float h_sum = 0.0f;
        for (int k = 0; k < NZ_OCN; ++k) {
            float dz_k = 0.0f;
            if (k < kb) {
                dz_k = dz_nom[k];
            } else if (k == kb) {
                dz_k = fminf(fmaxf(h_val - z_w[kb], 0.2f * dz_nom[kb]), dz_nom[kb]);
            }
            dz_3d[idx3D(k, p, i, j)] = dz_k;
            h_sum += dz_k;
        }
        bathy_h[idx2] = h_sum;
    } else {
        k_bot[idx2]   = -1;
        bathy_h[idx2] = 0.0f;
        for (int k = 0; k < NZ_OCN; ++k) {
            dz_3d[idx3D(k, p, i, j)] = 0.0f;
        }
    }
}

// Seawater freezing point temperature (Millero 1978)
__device__ inline float calc_seawater_freezing_pt(float S) {
    float S_safe = fmaxf(S, 0.0f);
    return -0.0575f * S_safe + 1.710523e-3f * sqrtf(S_safe) * S_safe - 2.154996e-4f * S_safe * S_safe;
}

// -----------------------------------------------------------------------------
// Boundary Helpers for Seamounts & Coastlines
// -----------------------------------------------------------------------------
__device__ inline bool is_wet_2d(const float* __restrict__ ocn_mask, int p, int i, int j) {
    return ocn_mask[idx2D(p, i, j)] > 0.5f;
}

__device__ inline bool is_wet_3d(
    const float* __restrict__ ocn_mask,
    const int*   __restrict__ k_bot,
    int k, int p, int i, int j
) {
    int idx2 = idx2D(p, i, j);
    return (ocn_mask[idx2] > 0.5f) && (k <= k_bot[idx2]);
}

__device__ inline float get_masked_val_3d(
    const float* __restrict__ arr,
    const float* __restrict__ ocn_mask,
    const int*   __restrict__ k_bot,
    int k, int p, int i, int j, float val_center
) {
    int idx2 = idx2D(p, i, j);
    if (ocn_mask[idx2] > 0.5f && k <= k_bot[idx2]) {
        return arr[idx3D(k, p, i, j)];
    }
    return val_center;
}

__device__ inline float get_masked_val_2d(
    const float* __restrict__ arr,
    const float* __restrict__ ocn_mask,
    int p, int i, int j, float val_center
) {
    int idx2 = idx2D(p, i, j);
    if (ocn_mask[idx2] > 0.5f) {
        return arr[idx2];
    }
    return val_center;
}

// -----------------------------------------------------------------------------
// 1. In-Situ Density Perturbation Kernel (rho_prime = rho(T,S,z) - rho_ref(z))
// Runs over full N_STRIDE x N_STRIDE (including halos)
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_eos_density_kernel(
    const float* __restrict__ temp,
    const float* __restrict__ salt,
    const float* __restrict__ z_r,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    float*       __restrict__ rho_prime
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    for (int k = 0; k < NZ_OCN; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_bar = z_r[k] * 0.1f; // 10 m depth ~ 1 bar
        float rho_ref = calc_seawater_density(2.0f, S_REF, p_bar);
        float T_val = temp[idx3];
        float S_val = salt[idx3];
        float rho = calc_seawater_density(T_val, S_val, p_bar);
        rho_prime[idx3] = rho - rho_ref;
    }
}

// -----------------------------------------------------------------------------
// 2a. Hydrostatic Top-Interface Pressure Integration Kernel (Partial-Cell & Halo Exact)
// Stores p_w[k] (pressure at uniform geopotential top interface z_w[k]) across all k
// using smooth extrapolated rho_prime & dz_nom so p_hydro has ZERO discontinuity across
// seafloor steps, coastlines, or bilinear cubed-sphere panel halos.
// For every wet cell k <= k_bot, layers 0..k-1 are full (dz_3d == dz_nom), so p_w[k]
// is exact to machine precision; the partial bottom cell dz_3d[kb] is applied directly
// at the shared face midpoint z_face = z_w[k] + 0.5*min(dz_c, dz_nb) in PGF below.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_hydrostatic_pressure_kernel(
    const float* __restrict__ rho_prime,
    const float* __restrict__ dz_nom,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    float*       __restrict__ p_hydro
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    float p_accum = 0.0f;
    for (int k = 0; k < NZ_OCN; ++k) {
        int idx3 = idx3D(k, p, i, j);
        p_hydro[idx3] = p_accum;
        p_accum += GRAV * rho_prime[idx3] * dz_nom[k];
    }
}

// -----------------------------------------------------------------------------
// 2b. Partial-Cell Skew-Symmetric Baroclinic PGF Kernel (Pacanowski & Gnanadesikan 1998)
// Evaluates both neighboring pressures at the EXACT shared open-face midpoint
// z_face = z_w[k] + 0.5 * min(dz_c, dz_nb) using continuous top-interface p_w[k]:
//   p_c(z_face)  = p_w_c[k]  + 0.5 * g * rho'_c  * dz_f
//   p_nb(z_face) = p_w_nb[k] + 0.5 * g * rho'_nb * dz_f
// Guarantees:
//   (1) Machine-precision ZERO PGF for any resting stratified ocean rho'(z) over steep
//       partial-step slopes AND across cubed-sphere panel seams!
//   (2) Vertical integral (1/H) * sum(PGF_k * dz_k) matches the 2D barotropic PGF operator
//       discretely on every coastline, shelf break, and seamount (artifact-free JEBAR!).
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_baroclinic_pgf_kernel(
    const float* __restrict__ p_hydro,
    const float* __restrict__ rho_prime,
    const float* __restrict__ dz_3d,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    float*       __restrict__ pgf_alpha,
    float*       __restrict__ pgf_beta,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    for (int k = 0; k < NZ_OCN; ++k) {
        int idx3 = idx3D(k, p, i, j);
        if (ocn > 0.5f && k <= kb) {
            float pt_c   = p_hydro[idx3];
            float rhop_c = rho_prime[idx3];
            float dz_c   = dz_3d[idx3];

            auto face_dp = [&](int ip, int jp, float sign_dir) {
                if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return 0.0f;
                int id3_nb  = idx3D(k, p, ip, jp);
                float dz_f  = fminf(dz_c, dz_3d[id3_nb]);
                // Exact geopotential pressure at shared open-face midpoint z_w[k] + 0.5 * dz_f
                float pc_f  = pt_c + 0.5f * GRAV * rhop_c * dz_f;
                float pnb_f = p_hydro[id3_nb] + 0.5f * GRAV * rho_prime[id3_nb] * dz_f;
                return dz_f * sign_dir * (pnb_f - pc_f) * inv_da;
            };

            float dpa_sum = face_dp(i + 1, j, +1.0f) + face_dp(i - 1, j, -1.0f);
            float dpb_sum = face_dp(i, j + 1, +1.0f) + face_dp(i, j - 1, -1.0f);

            float inv_dz = 1.0f / fmaxf(dz_c, 0.5f);
            pgf_alpha[idx3] = -0.5f * INV_RHO_0 * dpa_sum * inv_dz;
            pgf_beta[idx3]  = -0.5f * INV_RHO_0 * dpb_sum * inv_dz;
        } else {
            pgf_alpha[idx3] = 0.0f;
            pgf_beta[idx3]  = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Barotropic Mode Preparation: Vertical Transport & Live JEBAR Forcing G_bc
// Computes depth-averaged velocity u_bar and exact depth-averaged baroclinic PGF:
//   G_bc = (1 / D_col) * sum_{k=0}^{kb} PGF_bc[k] * dz_3d[k]
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_barotropic_prepare_kernel(
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ dz_3d,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ pgf_alpha,
    const float* __restrict__ pgf_beta,
    float*       __restrict__ U_bt_a,
    float*       __restrict__ U_bt_b,
    float*       __restrict__ G_bc_a,
    float*       __restrict__ G_bc_b,
    float jebar_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn > 0.5f && kb >= 0) {
        float D_col = 0.0f;
        float Ua_sum = 0.0f;
        float Ub_sum = 0.0f;
        float Ga_sum = 0.0f;
        float Gb_sum = 0.0f;

        for (int k = 0; k <= kb; ++k) {
            int idx3 = idx3D(k, p, i, j);
            float dz = dz_3d[idx3];
            D_col  += dz;
            Ua_sum += u_alpha[idx3] * dz;
            Ub_sum += u_beta[idx3]  * dz;
            Ga_sum += pgf_alpha[idx3] * dz;
            Gb_sum += pgf_beta[idx3]  * dz;
        }

        float inv_D = 1.0f / fmaxf(D_col, 1.0f);
        U_bt_a[idx2] = Ua_sum * inv_D;
        U_bt_b[idx2] = Ub_sum * inv_D;
        G_bc_a[idx2] = jebar_scale * (Ga_sum * inv_D);
        G_bc_b[idx2] = jebar_scale * (Gb_sum * inv_D);
    } else {
        U_bt_a[idx2] = 0.0f;
        U_bt_b[idx2] = 0.0f;
        G_bc_a[idx2] = 0.0f;
        G_bc_b[idx2] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 3b. Elliptic Steric Dynamic Topography Balance Kernels (Balanced Initial eta_0)
// Solves symmetric positive-definite 2D finite-volume Poisson equation on wet cells:
//   sum_{nb} w_{c,nb} * (eta_c - eta_nb) = -sqrtG_c * div_U(G_bc_0)_c
// where w_{c,nb} = H_face * 0.5*(sG_c*g_diag_c + sG_nb*g_diag_nb) * g / da^2.
// Zero checkerboard nullspace, exact Neumann BCs at coastlines, <0.2s on GPU.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_elliptic_rhs_diag_kernel(
    const float* __restrict__ G_bc_a,
    const float* __restrict__ G_bc_b,
    const float* __restrict__ bathy_h,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float*       __restrict__ rhs_out,
    float*       __restrict__ diag_out,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    if (ocean_mask[idx2] < 0.5f) {
        rhs_out[idx2]  = 0.0f;
        diag_out[idx2] = 1.0f;
        return;
    }

    float H_c  = bathy_h[idx2];
    float sG_c = sqrtG[idx2];
    float sG_g11_c = sG_c * g11_inv[idx2];
    float sG_g22_c = sG_c * g22_inv[idx2];

    auto calc_sG_Ga = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return sqrtG[id2] * (g11_inv[id2] * G_bc_a[id2] + g12_inv[id2] * G_bc_b[id2]);
    };
    auto calc_sG_Gb = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return sqrtG[id2] * (g12_inv[id2] * G_bc_a[id2] + g22_inv[id2] * G_bc_b[id2]);
    };
    auto get_fh = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return is_wet_2d(ocean_mask, p, ip, jp) ? fminf(H_c, bathy_h[id2]) : 0.0f;
    };

    float sG_Ga_c = calc_sG_Ga(i, j);
    float sG_Gb_c = calc_sG_Gb(i, j);

    float Fa_p = 0.5f * get_fh(i + 1, j) * (sG_Ga_c + calc_sG_Ga(i + 1, j));
    float Fa_m = 0.5f * get_fh(i - 1, j) * (calc_sG_Ga(i - 1, j) + sG_Ga_c);
    float Fb_p = 0.5f * get_fh(i, j + 1) * (sG_Gb_c + calc_sG_Gb(i, j + 1));
    float Fb_m = 0.5f * get_fh(i, j - 1) * (calc_sG_Gb(i, j - 1) + sG_Gb_c);

    // Area-integrated RHS: -sqrtG * div_U(G_bc) = -((Fa_p - Fa_m) + (Fb_p - Fb_m)) * inv_da
    rhs_out[idx2] = -((Fa_p - Fa_m) + (Fb_p - Fb_m)) * inv_da;

    float c_scale = GRAV * inv_da * inv_da;
    float w_sum = 0.0f;
    auto add_w = [&](int ip, int jp, bool is_a) {
        if (!is_wet_2d(ocean_mask, p, ip, jp)) return;
        int id2 = idx2D(p, ip, jp);
        float H_f = fminf(H_c, bathy_h[id2]);
        float metric_f = is_a ? 0.5f * (sG_g11_c + sqrtG[id2] * g11_inv[id2])
                              : 0.5f * (sG_g22_c + sqrtG[id2] * g22_inv[id2]);
        w_sum += H_f * metric_f * c_scale;
    };
    add_w(i + 1, j, true);
    add_w(i - 1, j, true);
    add_w(i, j + 1, false);
    add_w(i, j - 1, false);
    diag_out[idx2] = fmaxf(w_sum, 1.0e-12f);
}

extern "C" __global__ void ocean_elliptic_matvec_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ bathy_h,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float*       __restrict__ Ax_out,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;
    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    if (ocean_mask[idx2] < 0.5f) {
        Ax_out[idx2] = 0.0f;
        return;
    }

    float H_c      = bathy_h[idx2];
    float x_c      = x_in[idx2];
    float sG_c     = sqrtG[idx2];
    float sG_g11_c = sG_c * g11_inv[idx2];
    float sG_g22_c = sG_c * g22_inv[idx2];
    float sG_g12_c = sG_c * g12_inv[idx2];

    // Wet-masked centered perpendicular derivative for exact non-orthogonal g^12 cross-fluxes
    auto grad_perp = [&](int ip, int jp, bool is_a) {
        float x0 = x_in[idx2D(p, ip, jp)];
        if (is_a) {
            float xp = get_masked_val_2d(x_in, ocean_mask, p, ip, jp + 1, x0);
            float xm = get_masked_val_2d(x_in, ocean_mask, p, ip, jp - 1, x0);
            return 0.5f * (xp - xm) * inv_da;
        } else {
            float xp = get_masked_val_2d(x_in, ocean_mask, p, ip + 1, jp, x0);
            float xm = get_masked_val_2d(x_in, ocean_mask, p, ip - 1, jp, x0);
            return 0.5f * (xp - xm) * inv_da;
        }
    };

    float d_beta_c  = grad_perp(i, j, true);
    float d_alpha_c = grad_perp(i, j, false);

    float sum = 0.0f;
    auto add_flux = [&](int ip, int jp, bool is_a, float sign_dir) {
        if (!is_wet_2d(ocean_mask, p, ip, jp)) return;
        int id2 = idx2D(p, ip, jp);
        float H_f = fminf(H_c, bathy_h[id2]);
        float sG_nb = sqrtG[id2];
        float metric_diag = is_a ? 0.5f * (sG_g11_c + sG_nb * g11_inv[id2])
                                 : 0.5f * (sG_g22_c + sG_nb * g22_inv[id2]);
        float metric_g12  = 0.5f * (sG_g12_c + sG_nb * g12_inv[id2]);
        float d_perp_f    = 0.5f * ((is_a ? d_beta_c : d_alpha_c) + grad_perp(ip, jp, is_a));
        sum += H_f * GRAV * inv_da * (metric_diag * (x_c - x_in[id2]) * inv_da - sign_dir * metric_g12 * d_perp_f);
    };
    add_flux(i + 1, j, true,  +1.0f);
    add_flux(i - 1, j, true,  -1.0f);
    add_flux(i, j + 1, false, +1.0f);
    add_flux(i, j - 1, false, -1.0f);
    Ax_out[idx2] = sum;
}

// -----------------------------------------------------------------------------
// 4a. Barotropic Subcycling: Sea Surface Height Advance (Forward Step)
// U_a, U_b are depth-averaged covariant velocities u_bar_alpha, u_bar_beta.
// Uses z-level staircase open face depth H_face = min(H_L, H_R) for strict
// skew-symmetry (energy conservation) across steep continental slopes.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_baro_subcycle_eta_kernel(
    const float* __restrict__ eta_in,
    const float* __restrict__ U_a,
    const float* __restrict__ U_b,
    const float* __restrict__ bathy_h,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ emp,
    const float* __restrict__ marginal_mask,
    const float* __restrict__ eta_ref,
    float*       __restrict__ eta_out,
    float*       __restrict__ div_baro_out,
    float dt_2d,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    if (ocean_mask[idx2] < 0.5f) {
        eta_out[idx2] = 0.0f;
        if (div_baro_out != nullptr) div_baro_out[idx2] = 0.0f;
        return;
    }

    float sG_c = sqrtG[idx2];
    float inv_sG = 1.0f / sG_c;

    // Cell-center scaled contravariant velocity sG * u_bar^a, sG * u_bar^b
    auto calc_sG_ua = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return sqrtG[id2] * (g11_inv[id2] * U_a[id2] + g12_inv[id2] * U_b[id2]);
    };
    auto calc_sG_ub = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return sqrtG[id2] * (g12_inv[id2] * U_a[id2] + g22_inv[id2] * U_b[id2]);
    };

    float sG_ua_c = calc_sG_ua(i, j);
    float sG_ub_c = calc_sG_ub(i, j);

    // Open cell-face depths H_face = min(H_c, H_neighbor) strictly 0 at coastlines
    float H_c = bathy_h[idx2];
    auto get_face_h = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return is_wet_2d(ocean_mask, p, ip, jp) ? fminf(H_c, bathy_h[id2]) : 0.0f;
    };

    float Fa_p = 0.5f * get_face_h(i + 1, j) * (sG_ua_c + calc_sG_ua(i + 1, j));
    float Fa_m = 0.5f * get_face_h(i - 1, j) * (calc_sG_ua(i - 1, j) + sG_ua_c);

    float Fb_p = 0.5f * get_face_h(i, j + 1) * (sG_ub_c + calc_sG_ub(i, j + 1));
    float Fb_m = 0.5f * get_face_h(i, j - 1) * (calc_sG_ub(i, j - 1) + sG_ub_c);

    float div_U = ((Fa_p - Fa_m) + (Fb_p - Fb_m)) * inv_da * inv_sG;
    if (div_baro_out != nullptr) {
        div_baro_out[idx2] = div_U;
    }

    // Volume-conserving wet-masked graph biharmonic SSH stabilization (-c4 * L(L(eta))) (Phase 2C):
    // Kills 2*dx checkerboard noise in minutes while preserving 200-1000 km gyres & ENSO Kelvin waves!
    float m_damp = (marginal_mask != nullptr) ? marginal_mask[idx2] : 0.0f;
    float eta_c = eta_in[idx2];
    auto lap_eta_at = [&](int ip, int jp) {
        if (!is_wet_2d(ocean_mask, p, ip, jp)) return 0.0f;
        float e0 = eta_in[idx2D(p, ip, jp)];
        return (get_masked_val_2d(eta_in, ocean_mask, p, ip + 1, jp, e0) - e0)
             + (get_masked_val_2d(eta_in, ocean_mask, p, ip - 1, jp, e0) - e0)
             + (get_masked_val_2d(eta_in, ocean_mask, p, ip, jp + 1, e0) - e0)
             + (get_masked_val_2d(eta_in, ocean_mask, p, ip, jp - 1, e0) - e0);
    };
    float lap_c = lap_eta_at(i, j);
    float biharm_flux = 0.0f;
    auto add_bih_face = [&](int ip, int jp) {
        if (!is_wet_2d(ocean_mask, p, ip, jp)) return;
        float sG_f = 0.5f * (sG_c + sqrtG[idx2D(p, ip, jp)]);
        biharm_flux -= sG_f * (lap_eta_at(ip, jp) - lap_c);
    };
    add_bih_face(i + 1, j);
    add_bih_face(i - 1, j);
    add_bih_face(i, j + 1);
    add_bih_face(i, j - 1);
    // Stability bound: 64 * c4 * dt_2d <= 0.19 < 0.25 (unconditionally stable & volume-conserving)
    float c4_eta   = (0.0015f + 0.0015f * m_damp) / fmaxf(dt_2d, 1.0f);
    float diff_eta = c4_eta * biharm_flux * inv_sG;

    float emp_val = (emp != nullptr) ? emp[idx2] : 0.0f;
    float eta_raw = eta_c + dt_2d * (-div_U - emp_val * INV_RHO_0 + diff_eta);

    // Enhanced damping on SSH anomalies inside enclosed / marginal basins (relative to steric eta_ref
    // so static steric basin tilt is preserved rather than fighting JEBAR)
    float eta_r = (eta_ref != nullptr) ? eta_ref[idx2] : 0.0f;
    float inv_eta_damp = 1.0f / (1.0f + dt_2d * (m_damp * GAMMA_ETA_MARGINAL));
    float eta_new = eta_r + (eta_raw - eta_r) * inv_eta_damp;

    // Physical bounds: clamp within realistic dynamic topography [-2.5, +2.5] m
    eta_out[idx2] = fminf(fmaxf(eta_new, -ETA_CLAMP_MAX), ETA_CLAMP_MAX);
}

// -----------------------------------------------------------------------------
// 4b. Barotropic Subcycling: Depth-Averaged Velocity Advance (Dissipative FB + CN Coriolis)
// Evolves depth-averaged covariant velocity u_bar_alpha, u_bar_beta (m^2/s).
// Uses skew-symmetric PGF and Shchepetkin-McWilliams forward-extrapolated SSH
// (gamma_fb = 0.25) so |G| < 1 unconditionally across all wavenumbers and seams.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_baro_subcycle_u_kernel(
    const float* __restrict__ eta_new,
    const float* __restrict__ div_baro,
    const float* __restrict__ U_a_in,
    const float* __restrict__ U_b_in,
    const float* __restrict__ bathy_h,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ lat,
    const float* __restrict__ tau_a,
    const float* __restrict__ tau_b,
    const float* __restrict__ G_bc_a,
    const float* __restrict__ G_bc_b,
    const float* __restrict__ marginal_mask,
    float*       __restrict__ U_a_out,
    float*       __restrict__ U_b_out,
    float*       __restrict__ U_a_acc,
    float*       __restrict__ U_b_acc,
    float dt_2d,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    if (ocean_mask[idx2] < 0.5f) {
        U_a_out[idx2] = 0.0f;
        U_b_out[idx2] = 0.0f;
        return;
    }

    float H_bathy = fmaxf(bathy_h[idx2], H_BT_MIN);
    float inv_Hb  = 1.0f / H_bathy;

    float sG   = sqrtG[idx2];
    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    // Forward-extrapolated SSH: eta_eff = eta^{m+1} - gamma_fb * dt_2d * div_U
    constexpr float GAMMA_FB = 0.25f;
    auto get_eta_eff = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        float dv = (div_baro != nullptr) ? div_baro[id2] : 0.0f;
        return eta_new[id2] - GAMMA_FB * dt_2d * dv;
    };

    float eta_c = get_eta_eff(i, j);

    // 1. Energy-Conserving Discrete Adjoint Barotropic PGF on u_bar:
    //    Pairs identically with div_U = div(H_face * u) using H_face = min(H_c, H_nb)
    //    so steep continental slopes and coastal corners remain skew-symmetric.
    float H_c_raw = bathy_h[idx2];
    auto get_fh = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return is_wet_2d(ocean_mask, p, ip, jp) ? fminf(H_c_raw, bathy_h[id2]) : 0.0f;
    };
    float inv_Hc_pgf = 1.0f / fmaxf(H_c_raw, 1.0f);

    float deta_ap = is_wet_2d(ocean_mask, p, i + 1, j) ? get_fh(i + 1, j) * (get_eta_eff(i + 1, j) - eta_c) * inv_da : 0.0f;
    float deta_am = is_wet_2d(ocean_mask, p, i - 1, j) ? get_fh(i - 1, j) * (eta_c - get_eta_eff(i - 1, j)) * inv_da : 0.0f;
    float deta_bp = is_wet_2d(ocean_mask, p, i, j + 1) ? get_fh(i, j + 1) * (get_eta_eff(i, j + 1) - eta_c) * inv_da : 0.0f;
    float deta_bm = is_wet_2d(ocean_mask, p, i, j - 1) ? get_fh(i, j - 1) * (eta_c - get_eta_eff(i, j - 1)) * inv_da : 0.0f;

    float cnt_eta_a = (is_wet_2d(ocean_mask, p, i + 1, j) ? 1.0f : 0.0f)
                    + (is_wet_2d(ocean_mask, p, i - 1, j) ? 1.0f : 0.0f);
    float cnt_eta_b = (is_wet_2d(ocean_mask, p, i, j + 1) ? 1.0f : 0.0f)
                    + (is_wet_2d(ocean_mask, p, i, j - 1) ? 1.0f : 0.0f);

    float pgf_baro_a = -0.5f * GRAV * (deta_ap + deta_am) * inv_Hc_pgf;
    float pgf_baro_b = -0.5f * GRAV * (deta_bp + deta_bm) * inv_Hc_pgf;

    // Divergence Damping: (nu_div / H) * grad(div_baro) = nu_div * grad(div(u))
    // (div_baro is volume divergence div(H*u) in m/s; dividing by H yields velocity divergence in 1/s)
    float div_c = (div_baro != nullptr) ? div_baro[idx2] : 0.0f;
    auto get_div = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return (ocean_mask[id2] > 0.5f && div_baro != nullptr) ? div_baro[id2] : div_c;
    };
    float ddiv_ap = is_wet_2d(ocean_mask, p, i + 1, j) ? (get_div(i + 1, j) - div_c) * inv_da : 0.0f;
    float ddiv_am = is_wet_2d(ocean_mask, p, i - 1, j) ? (div_c - get_div(i - 1, j)) * inv_da : 0.0f;
    float ddiv_bp = is_wet_2d(ocean_mask, p, i, j + 1) ? (get_div(i, j + 1) - div_c) * inv_da : 0.0f;
    float ddiv_bm = is_wet_2d(ocean_mask, p, i, j - 1) ? (div_c - get_div(i, j - 1)) * inv_da : 0.0f;

    float inv_H_damp = 1.0f / fmaxf(H_bathy, 50.0f);
    float div_damp_a = (cnt_eta_a > 0.0f) ? (NU_DIV_BT * inv_H_damp) * (ddiv_ap + ddiv_am) / cnt_eta_a : 0.0f;
    float div_damp_b = (cnt_eta_b > 0.0f) ? (NU_DIV_BT * inv_H_damp) * (ddiv_bp + ddiv_bm) / cnt_eta_b : 0.0f;

    // 2. Negative-Definite Harmonic Viscosity on u_bar (no-slip 0 at solid land walls)
    float uba_c = U_a_in[idx2];
    float ubb_c = U_b_in[idx2];

    auto get_uba = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return (ocean_mask[id2] > 0.5f) ? U_a_in[id2] : 0.0f;
    };
    auto get_ubb = [&](int ip, int jp) {
        int id2 = idx2D(p, ip, jp);
        return (ocean_mask[id2] > 0.5f) ? U_b_in[id2] : 0.0f;
    };

    float diff_ua = NU_H_OCN * INV_DX2_OCN * (
          (get_uba(i + 1, j) - uba_c) + (get_uba(i - 1, j) - uba_c)
        + (get_uba(i, j + 1) - uba_c) + (get_uba(i, j - 1) - uba_c)
    );
    float diff_ub = NU_H_OCN * INV_DX2_OCN * (
          (get_ubb(i + 1, j) - ubb_c) + (get_ubb(i - 1, j) - ubb_c)
        + (get_ubb(i, j + 1) - ubb_c) + (get_ubb(i, j - 1) - ubb_c)
    );

    // 3. Surface Wind Stress + Baroclinic Forcing (using local bathymetry H_bathy)
    float tau_a_val = (tau_a != nullptr) ? tau_a[idx2] : 0.0f;
    float tau_b_val = (tau_b != nullptr) ? tau_b[idx2] : 0.0f;
    float H_wind = fmaxf(H_bathy, 50.0f);
    float f_wind_a = (tau_a_val * INV_RHO_0) / H_wind;
    float f_wind_b = (tau_b_val * INV_RHO_0) / H_wind;

    // 4. Exact Crank-Nicolson Coriolis on (u_bar^m + dt * f_wind),
    //    followed by unrotated symmetric Total PGF (pgf_baro + G_bc) + Viscosity + Divergence Damping
    //    so -g*grad(eta) and G_bc cancel identically without Coriolis phase-split residual!
    float ua_pre = uba_c + dt_2d * f_wind_a;
    float ub_pre = ubb_c + dt_2d * f_wind_b;

    float ua_cnt = g11i * ua_pre + g12i * ub_pre;
    float ub_cnt = g12i * ua_pre + g22i * ub_pre;

    float f_cor = 2.0f * OMEGA * sinf(lat[idx2]);
    float half_f_dt = 0.5f * f_cor * dt_2d;

    float ua_star = ua_pre + half_f_dt * sG * ub_cnt;
    float ub_star = ub_pre - half_f_dt * sG * ua_cnt;

    float ua_star_cnt = g11i * ua_star + g12i * ub_star;
    float ub_star_cnt = g12i * ua_star + g22i * ub_star;
    float inv_cor_denom = 1.0f / (1.0f + half_f_dt * half_f_dt);

    float g_bc_a = (G_bc_a != nullptr) ? G_bc_a[idx2] : 0.0f;
    float g_bc_b = (G_bc_b != nullptr) ? G_bc_b[idx2] : 0.0f;

    float ua_rot = (ua_star + half_f_dt * sG * ub_star_cnt) * inv_cor_denom + dt_2d * (pgf_baro_a + g_bc_a + diff_ua + div_damp_a);
    float ub_rot = (ub_star - half_f_dt * sG * ua_star_cnt) * inv_cor_denom + dt_2d * (pgf_baro_b + g_bc_b + diff_ub + div_damp_b);

    // Implicit quadratic + linear bottom drag using local bathymetry H_bathy + Marginal Sea Rayleigh Drag
    float m_damp = (marginal_mask != nullptr) ? marginal_mask[idx2] : 0.0f;
    float U_mag = sqrtf(fmaxf(g11i * ua_rot * ua_rot + 2.0f * g12i * ua_rot * ub_rot + g22i * ub_rot * ub_rot, 0.0f));
    float r_drag = (CD_BOT * fmaxf(U_mag, 0.05f)) * inv_Hb + 1.0e-6f + m_damp * R_DRAG_MARGINAL;
    float inv_drag = 1.0f / (1.0f + dt_2d * r_drag);

    float ua_new = ua_rot * inv_drag;
    float ub_new = ub_rot * inv_drag;

    U_a_out[idx2] = ua_new;
    U_b_out[idx2] = ub_new;

    if (U_a_acc != nullptr && U_b_acc != nullptr) {
        U_a_acc[idx2] += ua_new;
        U_b_acc[idx2] += ub_new;
    }
}

// -----------------------------------------------------------------------------
// 5. Vertical Velocity Diagnosis Kernel (w at layer interfaces)
// Integrates baroclinic (zero-column-sum) mass continuity so w(z=0) = 0 and
// w(z=-H) = 0 identically, decoupling w from barotropic surface gravity waves.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_vertical_velocity_kernel(
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ dz_3d,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float*       __restrict__ w_vert,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn < 0.5f || kb <= 0) {
        for (int k = 0; k <= NZ_OCN; ++k) {
            w_vert[k * TOTAL_2D + idx2] = 0.0f;
        }
        return;
    }

    float V_inv = 1.0f / fmaxf(sqrtG[idx2], 1.0f);

    float div_k_arr[NZ_OCN];
    float dz_arr[NZ_OCN];
    float div_col_sum = 0.0f;
    float D_col = 0.0f;

    for (int k = 0; k <= kb; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float dz = dz_3d[idx3];
        dz_arr[k] = dz;
        D_col += dz;

        auto calc_Fa3d = [&](int ip, int jp) {
            int id2 = idx2D(p, ip, jp);
            int id3 = idx3D(k, p, ip, jp);
            return sqrtG[id2] * (g11_inv[id2] * u_alpha[id3] + g12_inv[id2] * u_beta[id3]);
        };
        auto calc_Fb3d = [&](int ip, int jp) {
            int id2 = idx2D(p, ip, jp);
            int id3 = idx3D(k, p, ip, jp);
            return sqrtG[id2] * (g12_inv[id2] * u_alpha[id3] + g22_inv[id2] * u_beta[id3]);
        };

        float Fa_c = calc_Fa3d(i, j);
        float Fb_c = calc_Fb3d(i, j);

        // Nearest-neighbor cell-face volume fluxes using min(dz_c, dz_nb) to match FV tracer advection identically
        auto face_vol_a = [&](int ip, int jp) {
            if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return 0.0f;
            float dz_f = fminf(dz, dz_3d[idx3D(k, p, ip, jp)]);
            return 0.5f * (Fa_c + calc_Fa3d(ip, jp)) * dz_f;
        };
        auto face_vol_b = [&](int ip, int jp) {
            if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return 0.0f;
            float dz_f = fminf(dz, dz_3d[idx3D(k, p, ip, jp)]);
            return 0.5f * (Fb_c + calc_Fb3d(ip, jp)) * dz_f;
        };

        float Q_ap = face_vol_a(i + 1, j);
        float Q_am = face_vol_a(i - 1, j);
        float Q_bp = face_vol_b(i, j + 1);
        float Q_bm = face_vol_b(i, j - 1);

        float div_dz = ((Q_ap - Q_am) + (Q_bp - Q_bm)) * inv_da * V_inv;
        div_k_arr[k] = div_dz / fmaxf(dz, 1.0f);
        div_col_sum += div_dz;
    }

    float div_bar = div_col_sum / fmaxf(D_col, 10.0f);

    // Seafloor and sub-bottom interfaces: w = 0
    for (int k = kb + 1; k <= NZ_OCN; ++k) {
        w_vert[k * TOTAL_2D + idx2] = 0.0f;
    }

    // Upward integration of internal baroclinic divergence: w_{k} = w_{k+1} - (div_k - div_bar) * dz_k
    float w_accum = 0.0f;
    for (int k = kb; k >= 1; --k) {
        float div_prime = div_k_arr[k] - div_bar;
        w_accum -= div_prime * dz_arr[k];
        w_vert[k * TOTAL_2D + idx2] = w_accum;
    }
    // Surface kinematic condition for internal mode: w(z=0) = 0
    w_vert[0 * TOTAL_2D + idx2] = 0.0f;
}

// -----------------------------------------------------------------------------
// 6. Slow 3D Baroclinic Momentum Advance Kernel (Phase 2C: 2-Stage Midpoint RK2)
//    - Evaluates nonlinear advection & metric-consistent biharmonic viscosity at u_in
//      and advances from u_base (u^n) with Crank-Nicolson Coriolis, implicit bottom drag,
//      and implicit KPP + Pacanowski-Philander shear viscosity below MLD (EUC).
//    - Cut global baroclinic Rayleigh drag 40x (5e-8 s^-1, tau = 231 d) to preserve
//      S2S equatorial Kelvin & Rossby waves across the Pacific!
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_baroclinic_momentum_advance_kernel(
    const float* __restrict__ u_a_in,
    const float* __restrict__ u_b_in,
    const float* __restrict__ u_base_a,
    const float* __restrict__ u_base_b,
    const float* __restrict__ temp_in,
    const float* __restrict__ salt_in,
    const float* __restrict__ U_a_avg,
    const float* __restrict__ U_b_avg,
    const float* __restrict__ w_vert,
    const float* __restrict__ pgf_alpha,
    const float* __restrict__ pgf_beta,
    const float* __restrict__ dz_3d,
    const float* __restrict__ z_w,
    const float* __restrict__ h_mld_in,
    const float* __restrict__ bathy_h,
    const float* __restrict__ eta,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ lat,
    const float* __restrict__ tau_a,
    const float* __restrict__ tau_b,
    float*       __restrict__ u_a_out,
    float*       __restrict__ u_b_out,
    float dt_3d,
    float inv_da
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn < 0.5f || kb < 0) {
        for (int k = 0; k < NZ_OCN; ++k) {
            int idx3 = idx3D(k, p, i, j);
            u_a_out[idx3] = 0.0f;
            u_b_out[idx3] = 0.0f;
        }
        return;
    }

    float sG    = sqrtG[idx2];
    float g11i  = g11_inv[idx2];
    float g22i  = g22_inv[idx2];
    float g12i  = g12_inv[idx2];
    float f_cor = 2.0f * OMEGA * sinf(lat[idx2]);
    float half_f_dt = 0.5f * f_cor * dt_3d;
    float inv_cor_denom = 1.0f / (1.0f + half_f_dt * half_f_dt);

    float tau_a_val = (tau_a != nullptr) ? tau_a[idx2] : 0.0f;
    float tau_b_val = (tau_b != nullptr) ? tau_b[idx2] : 0.0f;

    float u_tilde_a[NZ_OCN];
    float u_tilde_b[NZ_OCN];
    float U_tilde_a = 0.0f;
    float U_tilde_b = 0.0f;
    float D_col = 0.0f;

    for (int k = 0; k <= kb; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float dz = dz_3d[idx3];
        D_col += dz;

        float ua_cov = u_a_in[idx3];
        float ub_cov = u_b_in[idx3];

        float ua_cnt = g11i * ua_cov + g12i * ub_cov;
        float ub_cnt = g12i * ua_cov + g22i * ub_cov;

        // 1. Kinetic energy gradient: grad(0.5 * |u|^2) via nearest neighbors
        float K_c = 0.5f * (ua_cov * ua_cnt + ub_cov * ub_cnt);
        auto calc_K = [&](int ip, int jp) {
            if (is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) {
                int id2 = idx2D(p, ip, jp);
                int id3 = idx3D(k, p, ip, jp);
                float u1 = u_a_in[id3];
                float u2 = u_b_in[id3];
                return 0.5f * (u1 * (g11_inv[id2] * u1 + g12_inv[id2] * u2)
                             + u2 * (g12_inv[id2] * u1 + g22_inv[id2] * u2));
            }
            return K_c;
        };

        float dKa = 0.5f * (calc_K(i + 1, j) - calc_K(i - 1, j)) * inv_da;
        float dKb = 0.5f * (calc_K(i, j + 1) - calc_K(i, j - 1)) * inv_da;

        // 2. Relative vorticity: zeta = (1/sqrtG) * (d(u_beta)/da - d(u_alpha)/db)
        float ub_p1 = get_masked_val_3d(u_b_in, ocean_mask, k_bot, k, p, i + 1, j, ub_cov);
        float ub_m1 = get_masked_val_3d(u_b_in, ocean_mask, k_bot, k, p, i - 1, j, ub_cov);
        float ua_p1 = get_masked_val_3d(u_a_in, ocean_mask, k_bot, k, p, i, j + 1, ua_cov);
        float ua_m1 = get_masked_val_3d(u_a_in, ocean_mask, k_bot, k, p, i, j - 1, ua_cov);

        float dub_da = 0.5f * (ub_p1 - ub_m1) * inv_da;
        float dua_db = 0.5f * (ua_p1 - ua_m1) * inv_da;
        float zeta = (dub_da - dua_db) / sG;

        // Nonlinear rotational advection (Coriolis f_cor is handled via Crank-Nicolson below)
        float adv_a = +zeta * sG * ub_cnt - dKa;
        float adv_b = -zeta * sG * ua_cnt - dKb;

        // 3. Upwind Vertical Momentum Advection: w * du/dz
        float w_top = w_vert[k * TOTAL_2D + idx2];
        float w_bot = w_vert[(k + 1) * TOTAL_2D + idx2];
        float w_cfl_max = 0.4f * dz / dt_3d;
        float w_mid = fminf(fmaxf(0.5f * (w_top + w_bot), -w_cfl_max), w_cfl_max);

        float w_dua_dz = 0.0f;
        float w_dub_dz = 0.0f;
        if (w_mid > 0.0f && k < kb) {
            float dz_dn = dz_3d[idx3D(k + 1, p, i, j)];
            float inv_dza = 1.0f / (0.5f * (dz + dz_dn));
            w_dua_dz = w_mid * (ua_cov - u_a_in[idx3D(k + 1, p, i, j)]) * inv_dza;
            w_dub_dz = w_mid * (ub_cov - u_b_in[idx3D(k + 1, p, i, j)]) * inv_dza;
        } else if (w_mid < 0.0f && k > 0) {
            float dz_up = dz_3d[idx3D(k - 1, p, i, j)];
            float inv_dza = 1.0f / (0.5f * (dz + dz_up));
            w_dua_dz = w_mid * (u_a_in[idx3D(k - 1, p, i, j)] - ua_cov) * inv_dza;
            w_dub_dz = w_mid * (u_b_in[idx3D(k - 1, p, i, j)] - ub_cov) * inv_dza;
        }

        // 4. Full z-level Baroclinic PGF (avoids frozen coastal pgf_ref residual jets)
        float pgf_a = pgf_alpha[idx3];
        float pgf_b = pgf_beta[idx3];

        // 5. Interface-Conservative Vertical Viscosity & Surface/Bottom Stresses
        float f_visc_a = 0.0f;
        float f_visc_b = 0.0f;
        if (k == 0) {
            f_visc_a += (tau_a_val * INV_RHO_0) / dz;
            f_visc_b += (tau_b_val * INV_RHO_0) / dz;
        }
        // Implicit quadratic bottom drag for unconditional stability on thin shaved bottom cells
        float bot_drag_rate = 0.0f;
        if (k == kb) {
            float U_mag = sqrtf(fmaxf(g11i * ua_cov * ua_cov + 2.0f * g12i * ua_cov * ub_cov + g22i * ub_cov * ub_cov, 0.0f));
            bot_drag_rate = (CD_BOT * U_mag) / dz;
        }

        // Upper & lower interface vertical viscosity:
        // Solved implicitly via unconditional Thomas tridiagonal solve below
        // to eliminate shaved-shelf coastal instability (|G| = 1.26 when dz_kb = 2 m).

        // 6. Metric-Consistent Biharmonic Horizontal Viscosity (-nu_4 * grad^4(u))
        //    with coastal free-slip BC + minimal 5e-8 s^-1 (tau = 231 d) Rayleigh floor
        //    (40x weaker than old 2e-6 s^-1 so S2S Kelvin/Rossby waves cross the Pacific undamped!)
        auto lap_3d_at = [&](const float* arr, int ip, int jp) {
            if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return 0.0f;
            float v0 = arr[idx3D(k, p, ip, jp)];
            return (get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip + 1, jp, v0) - v0)
                 + (get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip - 1, jp, v0) - v0)
                 + (get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip, jp + 1, v0) - v0)
                 + (get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip, jp - 1, v0) - v0);
        };
        float lap_a_c = lap_3d_at(u_a_in, i, j);
        float lap_b_c = lap_3d_at(u_b_in, i, j);
        float bih_a = 0.0f, bih_b = 0.0f;
        auto add_bih_u = [&](int ip, int jp) {
            if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return;
            bih_a -= (lap_3d_at(u_a_in, ip, jp) - lap_a_c);
            bih_b -= (lap_3d_at(u_b_in, ip, jp) - lap_b_c);
        };
        add_bih_u(i + 1, j);
        add_bih_u(i - 1, j);
        add_bih_u(i, j + 1);
        add_bih_u(i, j - 1);

        float metric_aniso = fminf(fmaxf(0.5f * (g11i + g22i) / INV_DX2_OCN, 0.5f), 1.5f);
        float c4_u = (0.0018f * metric_aniso) / fmaxf(dt_3d, 60.0f);
        float diff_3d_a = c4_u * bih_a - 5.0e-8f * (ua_cov - U_a_avg[idx2]);
        float diff_3d_b = c4_u * bih_b - 5.0e-8f * (ub_cov - U_b_avg[idx2]);

        float rhs_a = adv_a - w_dua_dz + pgf_a + f_visc_a + diff_3d_a;
        float rhs_b = adv_b - w_dub_dz + pgf_b + f_visc_b + diff_3d_b;

        // 7. Exact Crank-Nicolson Coriolis Advance from u_base (2nd-order RK2 midpoint when u_base != u_in)
        float ua_0 = (u_base_a != nullptr) ? u_base_a[idx3] : ua_cov;
        float ub_0 = (u_base_b != nullptr) ? u_base_b[idx3] : ub_cov;
        float ua_0_cnt = g11i * ua_0 + g12i * ub_0;
        float ub_0_cnt = g12i * ua_0 + g22i * ub_0;

        float ua_star = ua_0 + dt_3d * rhs_a + half_f_dt * sG * ub_0_cnt;
        float ub_star = ub_0 + dt_3d * rhs_b - half_f_dt * sG * ua_0_cnt;

        float ua_star_cnt = g11i * ua_star + g12i * ub_star;
        float ub_star_cnt = g12i * ua_star + g22i * ub_star;

        float inv_bd = 1.0f / (1.0f + dt_3d * bot_drag_rate);
        float u_tilde_val_a = ((ua_star + half_f_dt * sG * ub_star_cnt) * inv_cor_denom) * inv_bd;
        float u_tilde_val_b = ((ub_star - half_f_dt * sG * ua_star_cnt) * inv_cor_denom) * inv_bd;

        u_tilde_a[k] = u_tilde_val_a;
        u_tilde_b[k] = u_tilde_val_b;

        U_tilde_a += u_tilde_val_a * dz;
        U_tilde_b += u_tilde_val_b * dz;
    }

    if constexpr (true) {
        // Unconditionally stable implicit Thomas tridiagonal vertical viscosity solve
        // with resolution-independent KPP/depth-based Av(z, h_mld, u_star).
        // Strictly conserves depth-integrated momentum even on thin 3m surface & shaved bottom cells.
        if (kb > 0) {
            float tau_mag = sqrtf(fmaxf(g11i * tau_a_val * tau_a_val + 2.0f * g12i * tau_a_val * tau_b_val + g22i * tau_b_val * tau_b_val, 0.0f));
            float u_star_m = sqrtf(tau_mag * INV_RHO_0);
            float h_mld_c  = (h_mld_in != nullptr) ? fmaxf(h_mld_in[idx2], 12.0f) : 45.0f;
            auto calc_Av = [&](int k_if) {
                // k_if in [1..kb]: interface between layer k_if - 1 (above) and k_if (below)
                float z_if = z_w[k_if];
                float Av_val = AV_BG_OCN;
                if (z_if < h_mld_c) {
                    float sig = z_if / h_mld_c;
                    float G_kpp = sig * (1.0f - sig) * (1.0f - sig);
                    float Av_kpp = 1.5f * u_star_m * h_mld_c * G_kpp;
                    float Av_sfc = 0.35f * AV_MLD_OCN * (1.0f - sig);
                    Av_val = fminf(fmaxf(fmaxf(Av_kpp, Av_sfc), AV_BG_OCN), 5.0e-2f);
                } else if (z_if <= 500.0f && temp_in != nullptr && salt_in != nullptr) {
                    // Pacanowski-Philander shear viscosity below MLD (Equatorial Undercurrent & thermocline shear)
                    int id_u = idx3D(k_if - 1, p, i, j);
                    int id_d = idx3D(k_if,     p, i, j);
                    float dz_mid = fmaxf(0.5f * (dz_3d[id_u] + dz_3d[id_d]), 1.0f);
                    float p_if = z_if * 0.1f;
                    float rho_u = calc_seawater_density(temp_in[id_u], salt_in[id_u], p_if);
                    float rho_d = calc_seawater_density(temp_in[id_d], salt_in[id_d], p_if);
                    float N2 = (GRAV * INV_RHO_0) * (rho_d - rho_u) / dz_mid;
                    float dua = u_tilde_a[k_if - 1] - u_tilde_a[k_if];
                    float dub = u_tilde_b[k_if - 1] - u_tilde_b[k_if];
                    float du2 = fmaxf(g11i * dua * dua + 2.0f * g12i * dua * dub + g22i * dub * dub, 0.0f);
                    float S2  = du2 / (dz_mid * dz_mid);
                    float Ri  = fmaxf(N2, 0.0f) / (S2 + 2.5e-5f);
                    float stab = 1.0f + 5.0f * Ri;
                    Av_val = fmaxf(AV_BG_OCN, AV_BG_OCN + 5.0e-3f / (stab * stab));
                }
                return Av_val;
            };

            float c_prime[NZ_OCN];
            float rhs_a_t[NZ_OCN];
            float rhs_b_t[NZ_OCN];
            for (int k = 0; k <= kb; ++k) {
                float dz_k = fmaxf(dz_3d[idx3D(k, p, i, j)], 0.5f);
                float c_up = 0.0f;
                float c_dn = 0.0f;
                if (k > 0) {
                    float Av_up = calc_Av(k);
                    float dz_up = fmaxf(dz_3d[idx3D(k - 1, p, i, j)], 0.5f);
                    c_up = dt_3d * Av_up / (0.5f * (dz_k + dz_up) * dz_k);
                }
                if (k < kb) {
                    float Av_dn = calc_Av(k + 1);
                    float dz_dn = fmaxf(dz_3d[idx3D(k + 1, p, i, j)], 0.5f);
                    c_dn = dt_3d * Av_dn / (0.5f * (dz_k + dz_dn) * dz_k);
                }
                float diag_k = 1.0f + c_up + c_dn;
                if (k == 0) {
                    float inv_m = 1.0f / diag_k;
                    c_prime[0] = -c_dn * inv_m;
                    rhs_a_t[0] = u_tilde_a[0] * inv_m;
                    rhs_b_t[0] = u_tilde_b[0] * inv_m;
                } else {
                    float inv_m = 1.0f / (diag_k + c_up * c_prime[k - 1]);
                    c_prime[k] = (k < kb) ? (-c_dn * inv_m) : 0.0f;
                    rhs_a_t[k] = (u_tilde_a[k] + c_up * rhs_a_t[k - 1]) * inv_m;
                    rhs_b_t[k] = (u_tilde_b[k] + c_up * rhs_b_t[k - 1]) * inv_m;
                }
            }
            u_tilde_a[kb] = rhs_a_t[kb];
            u_tilde_b[kb] = rhs_b_t[kb];
            for (int k = kb - 1; k >= 0; --k) {
                u_tilde_a[k] = rhs_a_t[k] - c_prime[k] * u_tilde_a[k + 1];
                u_tilde_b[k] = rhs_b_t[k] - c_prime[k] * u_tilde_b[k + 1];
            }
            U_tilde_a = 0.0f;
            U_tilde_b = 0.0f;
            for (int k = 0; k <= kb; ++k) {
                float dz_k = fmaxf(dz_3d[idx3D(k, p, i, j)], 0.5f);
                U_tilde_a += u_tilde_a[k] * dz_k;
                U_tilde_b += u_tilde_b[k] * dz_k;
            }
        }
    }

    // Recombine with time-averaged barotropic velocity from 2D subcycling:
    // u^{n+1} = u_bar + (u_tilde - u_tilde_bar)
    D_col = fmaxf(D_col, 20.0f);
    float u_bar_a = U_a_avg[idx2];
    float u_bar_b = U_b_avg[idx2];

    float u_tilde_bar_a = U_tilde_a / D_col;
    float u_tilde_bar_b = U_tilde_b / D_col;

    for (int k = 0; k < NZ_OCN; ++k) {
        int idx3 = idx3D(k, p, i, j);
        if (k <= kb) {
            float ua_val = u_bar_a + (u_tilde_a[k] - u_tilde_bar_a);
            float ub_val = u_bar_b + (u_tilde_b[k] - u_tilde_bar_b);

            u_a_out[idx3] = ua_val;
            u_b_out[idx3] = ub_val;
        } else {
            u_a_out[idx3] = 0.0f;
            u_b_out[idx3] = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. 3D Tracer Advection & Diffusion Kernel (T, S)
// Uses Monotonic (TVD) Upwind Advection and Interface-Conservative Vertical Mixing
// -----------------------------------------------------------------------------
__device__ inline float tvd_upwind_grad_1d(
    float val_c,
    float val_up1, bool wet_up1,
    float val_up2, bool wet_up2,
    float val_dn1, bool wet_dn1,
    float sign_u,  float inv_da
) {
    if (!wet_up1) {
        // Solid coastline or seafloor step on upwind side: zero normal advective flux!
        return 0.0f;
    }
    // 1st-order upwind directional derivative (always monotonic/TVD)
    float g1 = sign_u * (val_c - val_up1) * inv_da;

    // If all 3 stencil neighbors are wet, compute 3rd-order upwind (UP3) with TVD limiter
    if (wet_up2 && wet_dn1) {
        float g3 = sign_u * (2.0f * val_dn1 + 3.0f * val_c - 6.0f * val_up1 + val_up2) * (inv_da / 6.0f);
        // Enforce monotonicity: g3 must have the same sign as g1 and not exceed 2 * |g1|
        if (g1 >= 0.0f) {
            return fminf(fmaxf(g3, 0.0f), 2.0f * g1);
        } else {
            return fmaxf(fminf(g3, 0.0f), 2.0f * g1);
        }
    }
    return g1;
}

extern "C" __global__ void ocean_tracer_advection_diffusion_kernel(
    const float* __restrict__ temp_in,
    const float* __restrict__ salt_in,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ w_vert,
    const float* __restrict__ dz_3d,
    const float* __restrict__ z_w,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ q_sw,
    const float* __restrict__ q_nonsw,
    const float* __restrict__ emp,
    const float* __restrict__ h_mld_in,
    float*       __restrict__ temp_out,
    float*       __restrict__ salt_out,
    float*       __restrict__ kv_redi_out,
    float dt_3d,
    float inv_da,
    int   enable_gm_redi
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ_OCN || i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn < 0.5f || k > kb) {
        temp_out[idx3] = temp_in[idx3];
        salt_out[idx3] = salt_in[idx3];
        if (kv_redi_out != nullptr) kv_redi_out[idx3] = 0.0f;
        return;
    }

    float dz   = dz_3d[idx3];
    float sG_c = sqrtG[idx2];
    float V_c  = fmaxf(sG_c * dz, 1.0f);
    float inv_V = 1.0f / V_c;
    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    float ua_cnt = g11i * u_alpha[idx3] + g12i * u_beta[idx3];
    float ub_cnt = g12i * u_alpha[idx3] + g22i * u_beta[idx3];
    float Fa_c = sG_c * ua_cnt;
    float Fb_c = sG_c * ub_cnt;

    float T_k = temp_in[idx3];
    float S_k = salt_in[idx3];

    // 1. Finite-Volume Flux-Form Horizontal Advection (Van Leer TVD)
    //    & Metric-Consistent Steep-Slope Tapered Horizontal Redi Diffusion (Phase 2C: zero Veronis effect!)
    // Precompute local vertical stratification drho/dz at cell center for face-symmetric slope tapering
    float p_lay_bar = (z_w[k] + 0.5f * dz) * 0.1f;
    float rho_lay_c = calc_seawater_density(T_k, S_k, p_lay_bar);
    auto calc_drhodz_at = [&](int ip, int jp) {
        int kb_n = k_bot[idx2D(p, ip, jp)];
        if (kb_n <= 0 || k > kb_n) return 0.0f;
        int ku = (k > 0) ? (k - 1) : k;
        int kd = (k < kb_n) ? (k + 1) : k;
        if (ku == kd) return 0.0f;
        int idu = idx3D(ku, p, ip, jp);
        int idd = idx3D(kd, p, ip, jp);
        float ru = calc_seawater_density(temp_in[idu], salt_in[idu], p_lay_bar);
        float rd = calc_seawater_density(temp_in[idd], salt_in[idd], p_lay_bar);
        float dzz = 0.5f * (dz_3d[idu] + dz_3d[idd]) + ((kd - ku == 2) ? dz_3d[idx3D(k, p, ip, jp)] : 0.0f);
        return fmaxf((rd - ru) / fmaxf(dzz, 1.0f), 0.0f);
    };
    float drdz_c = enable_gm_redi ? calc_drhodz_at(i, j) : 0.0f;

    // Wet-masked perpendicular tracer gradients for metric-exact g^{12} horizontal diffusion
    auto perp_grad_at = [&](const float* arr, int ip, int jp, bool is_a) {
        float c0 = arr[idx3D(k, p, ip, jp)];
        if (is_a) {
            float cp = get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip, jp + 1, c0);
            float cm = get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip, jp - 1, c0);
            return 0.5f * (cp - cm) * inv_da;
        } else {
            float cp = get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip + 1, jp, c0);
            float cm = get_masked_val_3d(arr, ocean_mask, k_bot, k, p, ip - 1, jp, c0);
            return 0.5f * (cp - cm) * inv_da;
        }
    };
    float dT_db_c = perp_grad_at(temp_in, i, j, true);
    float dS_db_c = perp_grad_at(salt_in, i, j, true);
    float dT_da_c = perp_grad_at(temp_in, i, j, false);
    float dS_da_c = perp_grad_at(salt_in, i, j, false);

    float sG_g11_c = sG_c * g11i;
    float sG_g22_c = sG_c * g22i;
    float sG_g12_c = sG_c * g12i;

    float flux_t_h = 0.0f, flux_s_h = 0.0f, flux_1_h = 0.0f, df_t_h = 0.0f, df_s_h = 0.0f;
    auto accum_horiz_flux = [&](int ip, int jp, int im_up2, int jm_up2, int ip_dn, int jp_dn,
                                bool is_a, float sign_dir) {
        if (!is_wet_3d(ocean_mask, k_bot, k, p, ip, jp)) return;
        int id2_nb = idx2D(p, ip, jp);
        int id3_nb = idx3D(k, p, ip, jp);
        float sG_nb = sqrtG[id2_nb];
        float dz_nb = dz_3d[id3_nb];
        float dz_f  = fminf(dz, dz_nb);
        float T_nb  = temp_in[id3_nb];
        float S_nb  = salt_in[id3_nb];

        float F_nb = is_a ? (sG_nb * (g11_inv[id2_nb] * u_alpha[id3_nb] + g12_inv[id2_nb] * u_beta[id3_nb]))
                          : (sG_nb * (g12_inv[id2_nb] * u_alpha[id3_nb] + g22_inv[id2_nb] * u_beta[id3_nb]));
        float F_c = is_a ? Fa_c : Fb_c;
        float flow_out = 0.5f * (F_c + F_nb) * dz_f * sign_dir * inv_da;

        float T_face = (flow_out >= 0.0f) ? T_k : T_nb;
        float S_face = (flow_out >= 0.0f) ? S_k : S_nb;
        if (flow_out >= 0.0f && is_wet_3d(ocean_mask, k_bot, k, p, im_up2, jm_up2)) {
            float dT_up = T_k - temp_in[idx3D(k, p, im_up2, jm_up2)];
            float dT_dn = T_nb - T_k;
            if (dT_up * dT_dn > 0.0f) T_face += (dT_up * dT_dn) / (dT_up + dT_dn + copysignf(1.0e-20f, dT_up + dT_dn));
            float dS_up = S_k - salt_in[idx3D(k, p, im_up2, jm_up2)];
            float dS_dn = S_nb - S_k;
            if (dS_up * dS_dn > 0.0f) S_face += (dS_up * dS_dn) / (dS_up + dS_dn + copysignf(1.0e-20f, dS_up + dS_dn));
        } else if (flow_out < 0.0f && is_wet_3d(ocean_mask, k_bot, k, p, ip_dn, jp_dn)) {
            float dT_up = T_nb - temp_in[idx3D(k, p, ip_dn, jp_dn)];
            float dT_dn = T_k - T_nb;
            if (dT_up * dT_dn > 0.0f) T_face += (dT_up * dT_dn) / (dT_up + dT_dn + copysignf(1.0e-20f, dT_up + dT_dn));
            float dS_up = S_nb - salt_in[idx3D(k, p, ip_dn, jp_dn)];
            float dS_dn = S_k - S_nb;
            if (dS_up * dS_dn > 0.0f) S_face += (dS_up * dS_dn) / (dS_up + dS_dn + copysignf(1.0e-20f, dS_up + dS_dn));
        }
        flux_1_h += flow_out;
        flux_t_h += flow_out * T_face;
        flux_s_h += flow_out * S_face;

        // Exact face-symmetric steep-slope Redi taper f_slope_f (eliminates Veronis effect!)
        float f_slope_f = 1.0f;
        if (enable_gm_redi) {
            float drdz_f = 0.5f * (drdz_c + calc_drhodz_at(ip, jp));
            if (drdz_f > 1.0e-5f) {
                float rho_nb = calc_seawater_density(T_nb, S_nb, p_lay_bar);
                float dr_f   = (rho_nb - rho_lay_c) * inv_da;
                float g_diag_f = is_a ? 0.5f * (g11i + g11_inv[id2_nb]) : 0.5f * (g22i + g22_inv[id2_nb]);
                float S2_f = g_diag_f * (dr_f * dr_f) / (drdz_f * drdz_f);
                f_slope_f = fmaxf(1.0f / (1.0f + S2_f / (S_MAX_GM_REDI * S_MAX_GM_REDI)), 0.05f);
            } else {
                // Unstratified / convecting layer: small background horizontal smoothing
                f_slope_f = 0.10f;
            }
        }

        // Exact metric-consistent face diffusion: K_iso * f_slope_f * dz_f * [sG*g^{ii} dC/d_i + sG*g^{12} dC/d_perp]
        float m_diag_f = is_a ? 0.5f * (sG_g11_c + sG_nb * g11_inv[id2_nb])
                              : 0.5f * (sG_g22_c + sG_nb * g22_inv[id2_nb]);
        float m_g12_f  = 0.5f * (sG_g12_c + sG_nb * g12_inv[id2_nb]);
        float dT_perp_f = 0.5f * ((is_a ? dT_db_c : dT_da_c) + perp_grad_at(temp_in, ip, jp, is_a));
        float dS_perp_f = 0.5f * ((is_a ? dS_db_c : dS_da_c) + perp_grad_at(salt_in, ip, jp, is_a));

        float k_fac = KH_H_OCN * f_slope_f * dz_f * inv_da;
        df_t_h += k_fac * (m_diag_f * (T_nb - T_k) * inv_da + sign_dir * m_g12_f * dT_perp_f);
        df_s_h += k_fac * (m_diag_f * (S_nb - S_k) * inv_da + sign_dir * m_g12_f * dS_perp_f);
    };

    accum_horiz_flux(i + 1, j, i - 1, j, i + 2, j, true,  +1.0f);
    accum_horiz_flux(i - 1, j, i + 1, j, i - 2, j, true,  -1.0f);
    accum_horiz_flux(i, j + 1, i, j - 1, i, j + 2, false, +1.0f);
    accum_horiz_flux(i, j - 1, i, j + 1, i, j - 2, false, -1.0f);

    // 2. 2nd-Order Van Leer TVD Finite-Volume Vertical Tracer Advection (Phase 2C, 0 MB VRAM)
    //    Interface-symmetric reconstruction -> exact column conservation & ~10x less thermocline diffusion!
    float w_top = 0.0f, w_bot = 0.0f;
    if (k > 0) {
        float lim_t = 0.45f * fminf(dz, dz_3d[idx3D(k - 1, p, i, j)]) / dt_3d;
        w_top = fminf(fmaxf(w_vert[k * TOTAL_2D + idx2], -lim_t), lim_t);
    }
    if (k < kb) {
        float lim_b = 0.45f * fminf(dz, dz_3d[idx3D(k + 1, p, i, j)]) / dt_3d;
        w_bot = fminf(fmaxf(w_vert[(k + 1) * TOTAL_2D + idx2], -lim_b), lim_b);
    }

    auto tvd_vert_face = [&](const float* arr, int k_up, int k_dn, float w_if) {
        float c_up = arr[idx3D(k_up, p, i, j)];
        float c_dn = arr[idx3D(k_dn, p, i, j)];
        float dz_u = fmaxf(dz_3d[idx3D(k_up, p, i, j)], 0.5f);
        float dz_d = fmaxf(dz_3d[idx3D(k_dn, p, i, j)], 0.5f);
        float c_face;
        if (w_if >= 0.0f) {
            // Upward flow: donor is k_dn, downwind is k_up, upwind2 is k_dn + 1
            c_face = c_dn;
            if (k_dn < kb) {
                float c_u2  = arr[idx3D(k_dn + 1, p, i, j)];
                float dz_u2 = fmaxf(dz_3d[idx3D(k_dn + 1, p, i, j)], 0.5f);
                float s_dn  = (c_up - c_dn) / (0.5f * (dz_u + dz_d));
                float s_up  = (c_dn - c_u2) / (0.5f * (dz_d + dz_u2));
                if (s_dn * s_up > 0.0f) {
                    float s_lim = (2.0f * s_dn * s_up) / (s_dn + s_up + copysignf(1.0e-20f, s_dn + s_up));
                    c_face = c_dn + 0.5f * dz_d * s_lim;
                }
            }
        } else {
            // Downward flow: donor is k_up, downwind is k_dn, upwind2 is k_up - 1
            c_face = c_up;
            if (k_up > 0) {
                float c_u2  = arr[idx3D(k_up - 1, p, i, j)];
                float dz_u2 = fmaxf(dz_3d[idx3D(k_up - 1, p, i, j)], 0.5f);
                float s_dn  = (c_dn - c_up) / (0.5f * (dz_u + dz_d));
                float s_up  = (c_up - c_u2) / (0.5f * (dz_u + dz_u2));
                if (s_dn * s_up > 0.0f) {
                    float s_lim = (2.0f * s_dn * s_up) / (s_dn + s_up + copysignf(1.0e-20f, s_dn + s_up));
                    c_face = c_up + 0.5f * dz_u * s_lim;
                }
            }
        }
        float c_lo = fminf(c_up, c_dn);
        float c_hi = fmaxf(c_up, c_dn);
        return w_if * fminf(fmaxf(c_face, c_lo), c_hi);
    };

    float F_t_top = 0.0f, F_s_top = 0.0f;
    if (k > 0) {
        F_t_top = tvd_vert_face(temp_in, k - 1, k, w_top);
        F_s_top = tvd_vert_face(salt_in, k - 1, k, w_top);
    }
    float F_t_bot = 0.0f, F_s_bot = 0.0f;
    if (k < kb) {
        F_t_bot = tvd_vert_face(temp_in, k, k + 1, w_bot);
        F_s_bot = tvd_vert_face(salt_in, k, k + 1, w_bot);
    }

    // Residual 3D divergence compensation preserves uniform constants while eliminating FV stretched-grid bias
    float div_3d   = flux_1_h * inv_V + (w_top - w_bot) / dz;
    float adv_t_h  = flux_t_h * inv_V - T_k * div_3d;
    float adv_s_h  = flux_s_h * inv_V - S_k * div_3d;
    float adv_t_v  = (F_t_top - F_t_bot) / dz;
    float adv_s_v  = (F_s_top - F_s_bot) / dz;
    float diff_t_h = df_t_h * inv_V;
    float diff_s_h = df_s_h * inv_V;

    // 2b. Gent-McWilliams (GM) + Redi Isopycnal Skew-Flux (Griffies 1998, kappa_GM = kappa_Redi = KH_H_OCN)
    //     - Horizontal flux: -kappa_iso * grad_h(C) (already accumulated in df_t_h, df_s_h above,
    //       since (kappa_Redi - kappa_GM) == 0 eliminates noisy horizontal-vertical cross terms!)
    //     - Vertical off-diagonal flux at interface k_if (between k_if and k_if+1, strictly 0 at sfc/bot):
    //       F_z_down_off = -2 * kappa_iso * (S_eff . grad_h(C))
    //       Computed identically from both sides of each interface -> exact column conservation!
    //     - Vertical diagonal Redi diffusivity K_zz_redi = kappa_iso * |S_eff|^2 stored in kv_redi_out
    //       and solved unconditionally stably inside the implicit Thomas tridiagonal solver (Stage 7).
    float gm_t_v = 0.0f, gm_s_v = 0.0f;
    float kv_redi_bot = 0.0f;
    if (enable_gm_redi) {
        float h_mld_c = (h_mld_in != nullptr) ? fmaxf(h_mld_in[idx2], 10.0f) : 45.0f;
        auto calc_gm_interface = [&](int k_up, float& fz_t, float& fz_s, float& kv_r) {
            fz_t = 0.0f; fz_s = 0.0f; kv_r = 0.0f;
            int k_dn = k_up + 1;
            if (k_up < 0 || k_dn > kb) return;

            int id_u = idx3D(k_up, p, i, j);
            int id_d = idx3D(k_dn, p, i, j);
            float dz_u = dz_3d[id_u];
            float dz_d = dz_3d[id_d];
            float dz_mid = fmaxf(0.5f * (dz_u + dz_d), 1.0f);
            float z_if = z_w[k_dn];

            // Smooth Danabasoglu-McWilliams surface boundary-layer taper (0 at z=0, 1 for z >= h_mld)
            float f_sfc = 1.0f;
            if (z_if < h_mld_c) {
                float s_val = sinf(0.5f * PI * (z_if / h_mld_c));
                f_sfc = s_val * s_val;
            }
            if (f_sfc < 1.0e-4f) return;

            // Local neutral vertical density gradient referenced to interface pressure p_mid
            float p_mid = z_if * 0.1f;
            float T_u = temp_in[id_u], S_u = salt_in[id_u];
            float T_d = temp_in[id_d], S_d = salt_in[id_d];
            float rho_u = calc_seawater_density(T_u, S_u, p_mid);
            float rho_d = calc_seawater_density(T_d, S_d, p_mid);
            float drho_dz = (rho_d - rho_u) / dz_mid;
            if (drho_dz <= 1.0e-5f) return; // Unstratified / convecting interface -> taper to 0

            // Interface-averaged horizontal T, S, and local neutral rho gradients (masked at solid walls)
            auto iface_grad = [&](int ip, int jp, float sign_dir, float& dT_acc, float& dS_acc, float& drho_acc, float& w_cnt) {
                if (!is_wet_3d(ocean_mask, k_bot, k_dn, p, ip, jp)) return;
                int id_nu = idx3D(k_up, p, ip, jp);
                int id_nd = idx3D(k_dn, p, ip, jp);
                float T_nb_u = temp_in[id_nu], S_nb_u = salt_in[id_nu];
                float T_nb_d = temp_in[id_nd], S_nb_d = salt_in[id_nd];
                float rho_nb_u = calc_seawater_density(T_nb_u, S_nb_u, p_mid);
                float rho_nb_d = calc_seawater_density(T_nb_d, S_nb_d, p_mid);
                dT_acc   += 0.5f * sign_dir * ((T_nb_u - T_u) + (T_nb_d - T_d)) * inv_da;
                dS_acc   += 0.5f * sign_dir * ((S_nb_u - S_u) + (S_nb_d - S_d)) * inv_da;
                drho_acc += 0.5f * sign_dir * ((rho_nb_u - rho_u) + (rho_nb_d - rho_d)) * inv_da;
                w_cnt    += 1.0f;
            };

            float dTa = 0.0f, dSa = 0.0f, dra = 0.0f, ca = 0.0f;
            float dTb = 0.0f, dSb = 0.0f, drb = 0.0f, cb = 0.0f;
            iface_grad(i + 1, j, +1.0f, dTa, dSa, dra, ca);
            iface_grad(i - 1, j, -1.0f, dTa, dSa, dra, ca);
            iface_grad(i, j + 1, +1.0f, dTb, dSb, drb, cb);
            iface_grad(i, j - 1, -1.0f, dTb, dSb, drb, cb);

            if (ca > 0.0f) { float inv_c = 1.0f / ca; dTa *= inv_c; dSa *= inv_c; dra *= inv_c; }
            if (cb > 0.0f) { float inv_c = 1.0f / cb; dTb *= inv_c; dSb *= inv_c; drb *= inv_c; }

            // Covariant isopycnal slope S = -grad_h(rho) / (drho / dz_down)
            float inv_drdz = 1.0f / drho_dz;
            float Sa = -dra * inv_drdz;
            float Sb = -drb * inv_drdz;

            // Physical slope magnitude squared using exact cubed-sphere inverse metric tensor
            float S2 = fmaxf(g11i * Sa * Sa + 2.0f * g12i * Sa * Sb + g22i * Sb * Sb, 0.0f);
            float f_slope = 1.0f / (1.0f + S2 / (S_MAX_GM_REDI * S_MAX_GM_REDI));
            float f_tap = f_sfc * f_slope;

            float Sa_eff = f_tap * Sa;
            float Sb_eff = f_tap * Sb;
            float S2_eff = f_tap * f_tap * S2;

            // Inner product S_eff . grad_h(C) on cubed sphere
            float S_dot_dT = g11i * Sa_eff * dTa + g12i * (Sa_eff * dTb + Sb_eff * dTa) + g22i * Sb_eff * dTb;
            float S_dot_dS = g11i * Sa_eff * dSa + g12i * (Sa_eff * dSb + Sb_eff * dSa) + g22i * Sb_eff * dSb;

            // Downward off-diagonal GM+Redi skew flux: F_z_down = -2 * kappa_iso * (S_eff . grad_h(C))
            fz_t = -2.0f * KH_H_OCN * S_dot_dT;
            fz_s = -2.0f * KH_H_OCN * S_dot_dS;
            // Matching positive semi-definite vertical Redi diffusivity for implicit Thomas solve
            kv_r = KH_H_OCN * S2_eff;
        };

        float fz_t_top = 0.0f, fz_s_top = 0.0f, kv_r_top = 0.0f;
        float fz_t_bot = 0.0f, fz_s_bot = 0.0f;
        if (k > 0)  calc_gm_interface(k - 1, fz_t_top, fz_s_top, kv_r_top);
        if (k < kb) calc_gm_interface(k,     fz_t_bot, fz_s_bot, kv_redi_bot);

        // Conservative vertical divergence of downward GM+Redi skew flux: (F_top - F_bot) / dz
        gm_t_v = (fz_t_top - fz_t_bot) / dz;
        gm_s_v = (fz_s_top - fz_s_bot) / dz;
    }
    if (kv_redi_out != nullptr) {
        kv_redi_out[idx3] = kv_redi_bot;
    }

    // 3. Vertical Diffusion (KPP + PP + Redi K_zz_redi) is solved unconditionally stably
    //    via Implicit Thomas Solver in ocean_vertical_mixing_convection_kernel immediately after.

    // 4. Surface Heat & Freshwater Fluxes (Exact Split Shortwave vs Non-Shortwave)
    float surf_q_tend = 0.0f;
    float surf_emp_tend = 0.0f;
    float Q_sw_val    = (q_sw    != nullptr) ? fmaxf(q_sw[idx2], 0.0f) : 0.0f; // W/m^2 (>= 0)
    float Q_nonsw_val = (q_nonsw != nullptr) ? q_nonsw[idx2] : 0.0f;           // W/m^2 (LW + SH + LH)
    float emp_val     = (emp     != nullptr) ? emp[idx2]     : 0.0f;           // kg/(m^2*s)

    // Freshwater flux (E-P + brine) and non-shortwave heat flux (LW_net + SH + LH)
    // act exclusively on the surface skin layer (k = 0, dz0 = 3m), using LOCAL surface salinity S_k!
    if (k == 0) {
        surf_emp_tend = (emp_val * fmaxf(S_k, 1.0f) * INV_RHO_0) / dz;
        surf_q_tend  += (Q_nonsw_val * INV_RHO_0 * INV_CP_SW) / dz;
    }

    // Penetrative shortwave radiation (Q_sw >= 0):
    // Exact analytic Jerlov Type IB double-exponential profile (Paulson & Simpson 1977:
    // R = 0.67, zeta1 = 1.0 m, zeta2 = 17.0 m), absorbing any seafloor residual in k = kb
    // so column-integrated heating equals Q_sw + Q_nonsw identically.
    if (Q_sw_val > 0.0f) {
        float z_top = z_w[k];
        if (z_top < 150.0f || k == kb) {
            auto jerlov_I = [](float z) {
                return 0.67f * expf(-z * 1.0f) + 0.33f * expf(-z * (1.0f / 17.0f));
            };
            float I_top = jerlov_I(z_top);
            float I_bot = (k < kb) ? jerlov_I(z_top + dz) : 0.0f;
            float f_q   = fmaxf(I_top - I_bot, 0.0f);
            surf_q_tend += (f_q * Q_sw_val * INV_RHO_0 * INV_CP_SW) / dz;
        }
    }

    // 5. Total Tendency & Time Integration (Advection + Horizontal Diffusion + GM/Redi Skew Flux + Surface Forcing)
    float dT_dt = -adv_t_h - adv_t_v + diff_t_h + gm_t_v + surf_q_tend;
    float dS_dt = -adv_s_h - adv_s_v + diff_s_h + gm_s_v + surf_emp_tend;

    float T_new = T_k + dt_3d * dT_dt;
    float S_new = S_k + dt_3d * dS_dt;

    float T_freeze = calc_seawater_freezing_pt(S_new);
    // Allow surface layer k=0 to transiently supercool below T_freeze so step_sea_ice()
    // conservatively converts the exact heat deficit into frazil sea ice formation.
    float T_min_clamp = (k == 0) ? (T_freeze - 2.0f) : T_freeze;
    T_new = fminf(fmaxf(T_new, T_min_clamp), 35.0f);
    S_new = fminf(fmaxf(S_new, 0.0f), 45.0f);

    temp_out[idx3] = T_new;
    salt_out[idx3] = S_new;
}

// -----------------------------------------------------------------------------
// 8. Exact Top-Down Convective Adjustment Helper (Rahmstorf 1993)
//    Strictly conserves column-integrated heat and salt while eliminating all
//    static gravitational inversions across the full water column in 1 step.
// -----------------------------------------------------------------------------
__device__ inline void run_exact_convective_adjustment(
    float* T_c,
    float* S_c,
    const float* dz_c,
    const float* z_r,
    int kb
) {
    for (int pass = 0; pass < NZ_OCN; ++pass) {
        bool any_mixed = false;
        int k = 0;
        while (k < kb) {
            float p_mid = 0.5f * (z_r[k] + z_r[k + 1]) * 0.1f;
            float rho0 = calc_seawater_density(T_c[k],     S_c[k],     p_mid);
            float rho1 = calc_seawater_density(T_c[k + 1], S_c[k + 1], p_mid);
            if (rho0 > rho1 + 1.0e-5f) {
                int k_top = k;
                int k_end = k + 1;
                float dz_sum = dz_c[k_top] + dz_c[k_end];
                float T_sum  = T_c[k_top] * dz_c[k_top] + T_c[k_end] * dz_c[k_end];
                float S_sum  = S_c[k_top] * dz_c[k_top] + S_c[k_end] * dz_c[k_end];
                float T_mix  = T_sum / dz_sum;
                float S_mix  = S_sum / dz_sum;

                // Extend mixed parcel downward until statically stable against layer k_end + 1
                while (k_end < kb) {
                    float p_dn = 0.5f * (z_r[k_end] + z_r[k_end + 1]) * 0.1f;
                    float rho_m  = calc_seawater_density(T_mix, S_mix, p_dn);
                    float rho_dn = calc_seawater_density(T_c[k_end + 1], S_c[k_end + 1], p_dn);
                    if (rho_m > rho_dn + 1.0e-5f) {
                        k_end++;
                        dz_sum += dz_c[k_end];
                        T_sum  += T_c[k_end] * dz_c[k_end];
                        S_sum  += S_c[k_end] * dz_c[k_end];
                        T_mix   = T_sum / dz_sum;
                        S_mix   = S_sum / dz_sum;
                    } else {
                        break;
                    }
                }
                for (int m = k_top; m <= k_end; ++m) {
                    T_c[m] = T_mix;
                    S_c[m] = S_mix;
                }
                any_mixed = true;
                k = k_end;
            } else {
                k++;
            }
        }
        if (!any_mixed) break;
    }
}

extern "C" __global__ void ocean_convective_adjustment_kernel(
    float*       __restrict__ temp,
    float*       __restrict__ salt,
    const float* __restrict__ dz_3d,
    const float* __restrict__ z_r,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn < 0.5f || kb <= 0) return;

    float T_c[NZ_OCN], S_c[NZ_OCN], dz_c[NZ_OCN];
    for (int k = 0; k <= kb; ++k) {
        int id3 = idx3D(k, p, i, j);
        T_c[k]  = temp[id3];
        S_c[k]  = salt[id3];
        dz_c[k] = dz_3d[id3];
    }

    run_exact_convective_adjustment(T_c, S_c, dz_c, z_r, kb);

    for (int k = 0; k <= kb; ++k) {
        int id3 = idx3D(k, p, i, j);
        temp[id3] = T_c[k];
        salt[id3] = S_c[k];
    }
}

// -----------------------------------------------------------------------------
// 8b. Full KPP (Large et al. 1994) Implicit Vertical Diffusion + Convective Adjustment
//     Phase 2C Upgrades:
//       - 600 m MLD cap (resolves deep winter North Atlantic / Labrador / Southern Ocean convection)
//       - Absorbed SW above MLD in daytime L_MO (prevents premature midday MLD collapse)
//       - Salinity / brine buoyancy flux B_S alongside thermal B_T using exact JM95 alpha_T, beta_S
//       - Convective velocity scale w_* and conservative non-local KPP transport (gamma_T, gamma_S)
//       - Exact JM95 EOS N^2 in Pacanowski-Philander interior shear mixing
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_vertical_mixing_convection_kernel(
    float*       __restrict__ temp,
    float*       __restrict__ salt,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ dz_3d,
    const float* __restrict__ z_r,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ lat,
    const float* __restrict__ tau_a,
    const float* __restrict__ tau_b,
    const float* __restrict__ q_sw_ocn,
    const float* __restrict__ q_nonsw_ocn,
    const float* __restrict__ emp_ocn,
    const float* __restrict__ ice_fraction,
    const float* __restrict__ kv_redi_in,
    float*       __restrict__ h_mld_out,
    float dt_3d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];

    if (ocn < 0.5f || kb <= 0) return;

    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];

    float T_c[NZ_OCN], S_c[NZ_OCN], dz_c[NZ_OCN], ua_c[NZ_OCN], ub_c[NZ_OCN];
    for (int k = 0; k <= kb; ++k) {
        int id3 = idx3D(k, p, i, j);
        T_c[k]  = temp[id3];
        S_c[k]  = salt[id3];
        dz_c[k] = dz_3d[id3];
        ua_c[k] = u_alpha[id3];
        ub_c[k] = u_beta[id3];
    }

    // 1. Surface wind friction velocity u_*, thermal + haline buoyancy flux (B_T + B_S),
    //    and Large et al. (1994) KPP mixed-layer depth h_mld (capped at 600 m!)
    float ta = (tau_a != nullptr) ? tau_a[idx2] : 0.0f;
    float tb = (tau_b != nullptr) ? tau_b[idx2] : 0.0f;
    float f_ice = (ice_fraction != nullptr) ? fminf(fmaxf(ice_fraction[idx2], 0.0f), 1.0f) : 0.0f;
    float tau_mag = sqrtf(fmaxf(g11i * ta * ta + 2.0f * g12i * ta * tb + g22i * tb * tb, 0.0f));
    float u_star  = sqrtf((tau_mag * (1.0f - 0.80f * f_ice)) * INV_RHO_0);

    float q_sw_c    = (q_sw_ocn    != nullptr) ? fmaxf(q_sw_ocn[idx2], 0.0f) : 0.0f;
    float q_nonsw_c = (q_nonsw_ocn != nullptr) ? q_nonsw_ocn[idx2] : 0.0f;
    float emp_c     = (emp_ocn     != nullptr) ? emp_ocn[idx2]     : 0.0f;

    // Exact JM95 thermal expansion alpha_T and haline contraction beta_S at surface
    float rho_sfc   = calc_seawater_density(T_c[0], S_c[0], 0.0f);
    float rho_sfc_T = calc_seawater_density(T_c[0] + 0.1f, S_c[0], 0.0f);
    float rho_sfc_S = calc_seawater_density(T_c[0], S_c[0] + 0.1f, 0.0f);
    float alpha_T   = fmaxf((rho_sfc - rho_sfc_T) * (10.0f * INV_RHO_0), 0.0f);
    float beta_S    = fmaxf((rho_sfc_S - rho_sfc) * (10.0f * INV_RHO_0), 0.0f);

    // Jerlov Type IB absorbed SW fraction above depth h: 1 - I(h)
    auto q_eff_above = [&](float h_depth) {
        float I_h = 0.67f * expf(-h_depth) + 0.33f * expf(-h_depth * (1.0f / 17.0f));
        return q_nonsw_c + q_sw_c * (1.0f - I_h);
    };
    // Total buoyancy flux B0 > 0 stabilizing (warming/freshening), B0 < 0 destabilizing (cooling/brine)
    float B_S = -GRAV * beta_S * fmaxf(S_c[0], 1.0f) * emp_c * INV_RHO_0;
    auto calc_B0 = [&](float h_depth) {
        float q_e = q_eff_above(h_depth);
        float B_T = GRAV * alpha_T * q_e * (INV_RHO_0 * INV_CP_SW);
        return B_T + B_S;
    };

    float f_cor = fmaxf(fabsf(2.0f * OMEGA * sinf(lat[idx2])), 2.5e-5f);
    float h_cap = 600.0f;
    float h_ek  = fminf(fmaxf(0.70f * u_star / f_cor, 5.0f), h_cap);

    // Daytime Monin-Obukhov stabilizing limit using absorbed SW above h_mo (2 fixed-point passes)
    float B0_init = calc_B0(h_ek);
    if (B0_init > 1.0e-9f) {
        float h_mo = h_ek;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            float B_loc = calc_B0(h_mo);
            if (B_loc > 1.0e-9f) {
                float L_mo = (u_star * u_star * u_star) / (0.4f * B_loc);
                h_mo = fminf(h_ek, fmaxf(L_mo, 3.5f));
            }
        }
        h_ek = h_mo;
    }

    // Preliminary convective buoyancy for bulk Richardson unresolved turbulence Vt^2(z)
    float B0_conv = calc_B0(fminf(fmaxf(h_ek, 20.0f), z_r[kb]));
    // Allow convective deepening beyond wind Ekman depth when B0 < 0 (winter NH / Southern Ocean)
    float h_search_max = (B0_conv < 0.0f) ? h_cap : h_ek;

    float h_mld = fminf(h_search_max, z_r[kb]);
    float z_prev = z_r[0];
    float rib_prev = 0.0f;
    const float RI_CRIT_KPP = 0.30f; // Large et al. (1994) canonical Ri_c = 0.30

    for (int k = 1; k <= kb; ++k) {
        float zk = z_r[k];
        if (zk > h_search_max) {
            h_mld = h_search_max;
            break;
        }
        float drho = calc_seawater_density(T_c[k], S_c[k], 0.0f) - rho_sfc;
        float dua = ua_c[0] - ua_c[k];
        float dub = ub_c[0] - ub_c[k];
        float du2 = fmaxf(g11i * dua * dua + 2.0f * g12i * dua * dub + g22i * dub * dub, 0.0f);
        // Large et al. (1994) Eq. (23): depth-dependent convective w_*(z) & unresolved shear Vt^2(z) = C_kpp * z * N * w_s + 25 * w_s^2
        float w_star_z = (B0_conv < 0.0f) ? cbrtf(fmaxf(-B0_conv * zk, 0.0f)) : 0.0f;
        float w_turb_z = cbrtf(u_star * u_star * u_star + 1.5f * w_star_z * w_star_z * w_star_z);
        float p_loc = zk * 0.1f;
        float dz_loc = fmaxf(zk - z_prev, 1.0f);
        float rho_km = calc_seawater_density(T_c[k - 1], S_c[k - 1], p_loc);
        float rho_kk = calc_seawater_density(T_c[k],     S_c[k],     p_loc);
        float N_loc  = sqrtf(fmaxf((GRAV * INV_RHO_0) * (rho_kk - rho_km) / dz_loc, 0.0f));
        float Vt2_z  = 4.74f * zk * N_loc * w_turb_z + 25.0f * w_turb_z * w_turb_z + 2.0e-4f;
        float rib = (GRAV * fmaxf(drho, 0.0f) * INV_RHO_0) * zk / (du2 + Vt2_z);
        if (rib >= RI_CRIT_KPP) {
            float frac = (RI_CRIT_KPP - rib_prev) / fmaxf(rib - rib_prev, 1.0e-5f);
            frac = fminf(fmaxf(frac, 0.0f), 1.0f);
            h_mld = z_prev + frac * (zk - z_prev);
            break;
        }
        z_prev = zk;
        rib_prev = rib;
    }
    h_mld = fminf(fmaxf(h_mld, 3.5f), fminf(h_cap, z_r[kb]));
    if (h_mld_out != nullptr) {
        h_mld_out[idx2] = h_mld;
    }

    // Final convective velocity scale w_*, turbulent velocity w_s, and non-local gamma_T, gamma_S
    float B0_mld = calc_B0(h_mld);
    float w_star = (B0_mld < 0.0f) ? cbrtf(fmaxf(-B0_mld * h_mld, 0.0f)) : 0.0f;
    float w_s    = cbrtf(u_star * u_star * u_star + 1.5f * w_star * w_star * w_star);
    float gamma_T = 0.0f;
    float gamma_S = 0.0f;
    if (B0_mld < -1.0e-10f && h_mld > 5.0f) {
        // Large et al. (1994) Eq. 19 non-local counter-gradient transport (C_s = 6.327)
        float inv_ws_h = 6.327f / (fmaxf(w_s, 1.0e-3f) * h_mld);
        float q_e_mld  = q_eff_above(h_mld);
        // Upward surface cooling (q_e_mld < 0) -> positive gamma_T drives upward heat transport
        if (q_e_mld < 0.0f) {
            gamma_T = fminf((-q_e_mld * INV_RHO_0 * INV_CP_SW) * inv_ws_h, 0.05f);
        }
        // Surface salinification (emp_c > 0: evaporation/brine) -> negative gamma_S drives downward salt plumes
        if (emp_c > 0.0f) {
            gamma_S = fmaxf(-(fmaxf(S_c[0], 1.0f) * emp_c * INV_RHO_0) * inv_ws_h, -0.05f);
        }
    }

    // 2. Interface vertical diffusivity Kv[k] & conservative non-local fluxes (between k and k+1)
    float c_if[NZ_OCN];
    float nl_T_if[NZ_OCN];
    float nl_S_if[NZ_OCN];
    float z_if = 0.0f;
    for (int k = 0; k < kb; ++k) {
        z_if += dz_c[k];
        float dz_mid = fmaxf(0.5f * (dz_c[k] + dz_c[k + 1]), 1.0f);

        float Kv_kpp = 0.0f;
        if (z_if < h_mld) {
            float sig = z_if / h_mld;
            float G_kpp = sig * (1.0f - sig) * (1.0f - sig);
            Kv_kpp = fminf(1.2f * w_s * h_mld * G_kpp, 0.10f);
        }
        // Downward non-local flux F_nl_down = -Kv_kpp * gamma (strictly 0 at z=0 and z >= h_mld)
        nl_T_if[k] = -Kv_kpp * gamma_T;
        nl_S_if[k] = -Kv_kpp * gamma_S;

        // Pacanowski-Philander shear + background mixing using exact JM95 EOS N^2
        float Kv_pp = KV_BG_OCN;
        if (z_if <= 500.0f) {
            float p_if_bar = z_if * 0.1f;
            float rho_up   = calc_seawater_density(T_c[k],     S_c[k],     p_if_bar);
            float rho_dn   = calc_seawater_density(T_c[k + 1], S_c[k + 1], p_if_bar);
            float N2       = (GRAV * INV_RHO_0) * (rho_dn - rho_up) / dz_mid;
            float dua = ua_c[k] - ua_c[k + 1];
            float dub = ub_c[k] - ub_c[k + 1];
            float du2 = fmaxf(g11i * dua * dua + 2.0f * g12i * dua * dub + g22i * dub * dub, 0.0f);
            float S2  = du2 / (dz_mid * dz_mid);
            float kv_cap = (z_if <= 25.0f) ? 2.5e-3f : ((z_if <= 80.0f) ? 1.0e-3f : 3.0e-4f);
            if (N2 <= 0.0f) {
                Kv_pp = kv_cap;
            } else {
                float Ri = N2 / (S2 + 2.5e-5f);
                float stab = 1.0f + 5.0f * Ri;
                Kv_pp = fmaxf(KV_BG_OCN, kv_cap / (stab * stab));
            }
        }

        float Kv_redi = (kv_redi_in != nullptr) ? fminf(fmaxf(kv_redi_in[idx3D(k, p, i, j)], 0.0f), 5.0e-2f) : 0.0f;
        float Kv_k = fmaxf(Kv_kpp, Kv_pp) + Kv_redi;
        c_if[k] = Kv_k / dz_mid;
    }

    // 3. Conservative Implicit Backward-Euler Thomas Tridiagonal Solve for T and S
    //    Includes conservative vertical divergence of non-local KPP fluxes (telescoping sum == 0!)
    float c_prime[NZ_OCN], dT_prime[NZ_OCN], dS_prime[NZ_OCN];
    for (int k = 0; k <= kb; ++k) {
        float inv_dz = 1.0f / fmaxf(dz_c[k], 1.0f);
        float a_k = (k > 0)  ? (-dt_3d * c_if[k - 1] * inv_dz) : 0.0f;
        float c_k = (k < kb) ? (-dt_3d * c_if[k]     * inv_dz) : 0.0f;
        float b_k = 1.0f - a_k - c_k;

        float f_nl_t_top = (k > 0)  ? nl_T_if[k - 1] : 0.0f;
        float f_nl_t_bot = (k < kb) ? nl_T_if[k]     : 0.0f;
        float f_nl_s_top = (k > 0)  ? nl_S_if[k - 1] : 0.0f;
        float f_nl_s_bot = (k < kb) ? nl_S_if[k]     : 0.0f;

        float rhs_T = T_c[k] + dt_3d * (f_nl_t_top - f_nl_t_bot) * inv_dz;
        float rhs_S = S_c[k] + dt_3d * (f_nl_s_top - f_nl_s_bot) * inv_dz;

        if (k == 0) {
            float inv_b = 1.0f / b_k;
            c_prime[0]  = c_k * inv_b;
            dT_prime[0] = rhs_T * inv_b;
            dS_prime[0] = rhs_S * inv_b;
        } else {
            float denom = 1.0f / (b_k - a_k * c_prime[k - 1]);
            c_prime[k]  = (k < kb) ? (c_k * denom) : 0.0f;
            dT_prime[k] = (rhs_T - a_k * dT_prime[k - 1]) * denom;
            dS_prime[k] = (rhs_S - a_k * dS_prime[k - 1]) * denom;
        }
    }
    T_c[kb] = dT_prime[kb];
    S_c[kb] = dS_prime[kb];
    for (int k = kb - 1; k >= 0; --k) {
        T_c[k] = dT_prime[k] - c_prime[k] * T_c[k + 1];
        S_c[k] = dS_prime[k] - c_prime[k] * S_c[k + 1];
    }

    // 4. Exact Top-Down Convective Adjustment (deepens NH winter MLD cleanly to 100-250m)
    run_exact_convective_adjustment(T_c, S_c, dz_c, z_r, kb);

    // 5. Write back conservatively clamped tracers
    for (int k = 0; k <= kb; ++k) {
        int id3 = idx3D(k, p, i, j);
        float S_cl = fminf(fmaxf(S_c[k], 0.0f), 45.0f);
        float T_frz = calc_seawater_freezing_pt(S_cl);
        // Preserve transient upper-ocean supercooling (k < 20, <= ~292 m) through KPP so step_sea_ice()
        // converts it conservatively into frazil sea ice instead of annihilating it as phantom heat.
        float T_min = (k < 20) ? (T_frz - 2.0f) : T_frz;
        temp[id3] = fminf(fmaxf(T_c[k], T_min), 35.0f);
        salt[id3] = S_cl;
    }
}

// -----------------------------------------------------------------------------
// 10. Full Total-Pressure Geostrophic Current Initialization Kernel (Barotropic + Baroclinic)
//     Computes balanced 3D geostrophic velocities (Gulf Stream, Kuroshio, North Atlantic Drift,
//     ACC, Agulhas) directly from the total pressure gradient:
//       PGF_tot(k) = PGF_baro(eta_0) + PGF_bc(k)
//     using the exact same skew-symmetric H_face barotropic PGF operator as baro_subcycle_u.
//     When eta_0 satisfies the elliptic JEBAR balance, both the baroclinic thermal-wind shear
//     and the non-zero barotropic transport start in balanced geostrophy with zero SSH shock.
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_init_geostrophic_currents_kernel(
    const float* __restrict__ pgf_alpha,
    const float* __restrict__ pgf_beta,
    const float* __restrict__ eta,
    const float* __restrict__ bathy_h,
    const float* __restrict__ dz_3d,
    const float* __restrict__ z_r,
    const float* __restrict__ ocean_mask,
    const int*   __restrict__ k_bot,
    const float* __restrict__ marginal_mask,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    const float* __restrict__ lat,
    float*       __restrict__ u_alpha_out,
    float*       __restrict__ u_beta_out,
    float inv_da,
    int   use_total_pgf
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ocn = ocean_mask[idx2];
    int kb = k_bot[idx2];
    float is_marg = (marginal_mask != nullptr) ? marginal_mask[idx2] : 0.0f;

    if (ocn < 0.5f || kb < 2 || is_marg > 0.5f) {
        for (int k = 0; k < NZ_OCN; ++k) {
            int idx3 = idx3D(k, p, i, j);
            u_alpha_out[idx3] = 0.0f;
            u_beta_out[idx3]  = 0.0f;
        }
        return;
    }

    // Require all 4 horizontal neighbors wet to avoid coastal boundary-step artifacts
    bool open_interior = is_wet_2d(ocean_mask, p, i + 1, j) && is_wet_2d(ocean_mask, p, i - 1, j)
                      && is_wet_2d(ocean_mask, p, i, j + 1) && is_wet_2d(ocean_mask, p, i, j - 1);
    if (!open_interior) {
        for (int k = 0; k < NZ_OCN; ++k) {
            int idx3 = idx3D(k, p, i, j);
            u_alpha_out[idx3] = 0.0f;
            u_beta_out[idx3]  = 0.0f;
        }
        return;
    }

    float sG   = sqrtG[idx2];
    float g11i = g11_inv[idx2];
    float g22i = g22_inv[idx2];
    float g12i = g12_inv[idx2];
    float det_inv = fmaxf(g11i * g22i - g12i * g12i, 1.0e-30f);
    float g11 =  g22i / det_inv;
    float g22 =  g11i / det_inv;
    float g12 = -g12i / det_inv;

    // Smooth equatorial geostrophic taper (f0 = 2.5e-5 s^-1 ~ 10 deg lat)
    float f_cor = 2.0f * OMEGA * sinf(lat[idx2]);
    const float f0 = 2.5e-5f;
    float inv_f_reg = f_cor / (f_cor * f_cor + f0 * f0);

    // Exact barotropic PGF from balanced steric eta_0 (matching ocean_baro_subcycle_u_kernel)
    float pgf_baro_a = 0.0f;
    float pgf_baro_b = 0.0f;
    if (use_total_pgf && eta != nullptr && bathy_h != nullptr) {
        float H_c_raw = bathy_h[idx2];
        float eta_c   = eta[idx2];
        float inv_Hc  = 1.0f / fmaxf(H_c_raw, 1.0f);
        auto get_fh = [&](int ip, int jp) {
            int id2 = idx2D(p, ip, jp);
            return is_wet_2d(ocean_mask, p, ip, jp) ? fminf(H_c_raw, bathy_h[id2]) : 0.0f;
        };
        float deta_ap = get_fh(i + 1, j) * (eta[idx2D(p, i + 1, j)] - eta_c) * inv_da;
        float deta_am = get_fh(i - 1, j) * (eta_c - eta[idx2D(p, i - 1, j)]) * inv_da;
        float deta_bp = get_fh(i, j + 1) * (eta[idx2D(p, i, j + 1)] - eta_c) * inv_da;
        float deta_bm = get_fh(i, j - 1) * (eta_c - eta[idx2D(p, i, j - 1)]) * inv_da;
        pgf_baro_a = -0.5f * GRAV * (deta_ap + deta_am) * inv_Hc;
        pgf_baro_b = -0.5f * GRAV * (deta_bp + deta_bm) * inv_Hc;
    }

    // Fallback level of no motion (~1500m) when use_total_pgf == 0
    int k_ref = kb;
    if (!use_total_pgf) {
        for (int k = 0; k <= kb; ++k) {
            if (z_r[k] >= 1500.0f) {
                k_ref = k;
                break;
            }
        }
    }
    int id_ref = idx3D(k_ref, p, i, j);
    float pgf_a_ref = pgf_alpha[id_ref];
    float pgf_b_ref = pgf_beta[id_ref];

    float ua_col[NZ_OCN], ub_col[NZ_OCN];
    float D_col = 0.0f, Ua_sum = 0.0f, Ub_sum = 0.0f;

    for (int k = 0; k <= kb; ++k) {
        int id3 = idx3D(k, p, i, j);
        float dz = dz_3d[id3];
        float dpa, dpb;
        if (use_total_pgf) {
            // Total geostrophic balance: PGF_baro(eta_0) + PGF_bc(k) + f * k x u = 0
            dpa = pgf_baro_a + pgf_alpha[id3];
            dpb = pgf_baro_b + pgf_beta[id3];
        } else {
            dpa = (k <= k_ref) ? (pgf_alpha[id3] - pgf_a_ref) : 0.0f;
            dpb = (k <= k_ref) ? (pgf_beta[id3]  - pgf_b_ref) : 0.0f;
        }

        float ua_cnt =  dpb * inv_f_reg / sG;
        float ub_cnt = -dpa * inv_f_reg / sG;

        float ua_cov = g11 * ua_cnt + g12 * ub_cnt;
        float ub_cov = g12 * ua_cnt + g22 * ub_cnt;

        // Smooth speed cap at 1.0 m/s for CFL-safe, shock-free initialization
        float spd = sqrtf(fmaxf(g11i * ua_cov * ua_cov + 2.0f * g12i * ua_cov * ub_cov + g22i * ub_cov * ub_cov, 0.0f));
        if (spd > 1.0f) {
            float sc = 1.0f / spd;
            ua_cov *= sc;
            ub_cov *= sc;
        }
        ua_col[k] = ua_cov;
        ub_col[k] = ub_cov;
        D_col  += dz;
        Ua_sum += ua_cov * dz;
        Ub_sum += ub_cov * dz;
    }

    // When use_total_pgf==1, preserve true balanced barotropic transport; otherwise remove depth-mean
    float u_bar_a = use_total_pgf ? 0.0f : (Ua_sum / fmaxf(D_col, 20.0f));
    float u_bar_b = use_total_pgf ? 0.0f : (Ub_sum / fmaxf(D_col, 20.0f));

    for (int k = 0; k < NZ_OCN; ++k) {
        int id3 = idx3D(k, p, i, j);
        if (k <= kb) {
            u_alpha_out[id3] = ua_col[k] - u_bar_a;
            u_beta_out[id3]  = ub_col[k] - u_bar_b;
        } else {
            u_alpha_out[id3] = 0.0f;
            u_beta_out[id3]  = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Surface Diagnostic Extraction Kernel
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_diagnostics_kernel(
    const float* __restrict__ temp,
    const float* __restrict__ salt,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ eta,
    const float* __restrict__ ocean_mask,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float*       __restrict__ sst_out,
    float*       __restrict__ sss_out,
    float*       __restrict__ diag_stats
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    int idx3_sfc = idx3D(0, p, i, j);
    sst_out[idx2] = temp[idx3_sfc];
    sss_out[idx2] = salt[idx3_sfc];

    if (i >= 0 && i < N_CUBE && j >= 0 && j < N_CUBE && ocean_mask[idx2] > 0.5f) {
        float g11i = g11_inv[idx2];
        float g22i = g22_inv[idx2];
        float g12i = g12_inv[idx2];
        float ua = u_alpha[idx3_sfc];
        float ub = u_beta[idx3_sfc];
        float u_mag = sqrtf(fmaxf(g11i * ua * ua + 2.0f * g12i * ua * ub + g22i * ub * ub, 0.0f));
        atomicMax((int*)&diag_stats[0], __float_as_int(u_mag));
    }
}

// -----------------------------------------------------------------------------
// 10. Climatological Planetary Wind Stress Kernel (Trades & Westerlies)
// Exact covariant metric projection matching grid_halo.cu
// -----------------------------------------------------------------------------
extern "C" __global__ void ocean_climatological_wind_stress_kernel(
    const float* __restrict__ lat,
    float*       __restrict__ tau_a,
    float*       __restrict__ tau_b
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float lat_val = lat[idx2];
    float cos_lat = cosf(lat_val);

    float lat_deg = lat_val * (180.0f / PI);
    float abs_lat = fabsf(lat_deg);

    // Smooth planetary wind stress:
    // 1. Tropical trade easterlies (-0.08 N/m^2) peaked at 15 deg
    // 2. Mid-latitude westerlies (+0.12 N/m^2) peaked at 45 deg
    // 3. Smooth polar taper: westerlies taper to 0 between 48 deg and 62 deg
    //    preventing artificial polar vortex convergence into ice-covered polar basins
    float w_trades = -0.08f * expf(-((abs_lat - 15.0f) / 12.0f) * ((abs_lat - 15.0f) / 12.0f));
    float w_westerlies = 0.12f * expf(-((abs_lat - 45.0f) / 14.0f) * ((abs_lat - 45.0f) / 14.0f));

    float w_polar = 1.0f;
    if (abs_lat > 48.0f) {
        float f_pol = fminf((abs_lat - 48.0f) / 14.0f, 1.0f);
        w_polar = 0.5f * (1.0f + cosf(PI * f_pol));
    }

    float tau_lon = (w_trades + w_westerlies * w_polar) * cos_lat;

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

    float omega_tau = tau_lon / (R_EARTH * fmaxf(cos_lat, 1.0e-5f));
    float dcx = -omega_tau * cy;
    float dcy =  omega_tau * cx;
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

    float ox = 1.0f + X * X;
    float oy = 1.0f + Y * Y;
    float ua = dX / ox;
    float ub = dY / oy;

    float r4 = r2 * r2;
    float R2 = R_EARTH * R_EARTH;
    float g11 = (R2 * ox * ox * oy) / r4;
    float g22 = (R2 * ox * oy * oy) / r4;
    float g12 = -(R2 * ox * oy * X * Y) / r4;

    tau_a[idx2] = g11 * ua + g12 * ub;
    tau_b[idx2] = g12 * ua + g22 * ub;
}
