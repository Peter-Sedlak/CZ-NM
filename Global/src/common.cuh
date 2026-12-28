// src/common.cuh - Sdilene konstanty, indexovani a diferencialni operatory
#pragma once

#ifndef N_CUBE_CONFIG
#define N_CUBE_CONFIG 160
#endif

#ifndef NZ_CONFIG
#define NZ_CONFIG 90
#endif

#ifndef CZNM_BF16_LEVEL
#define CZNM_BF16_LEVEL 0
#endif

#ifndef DT_DYN_CONFIG
#define DT_DYN_CONFIG ((N_CUBE_CONFIG >= 300) ? 60.0f : ((N_CUBE_CONFIG >= 240) ? 75.0f : 120.0f))
#endif

// Portable launch bounds: on AMD HIP/RDNA2, omit the 2nd minBlocks hint to avoid forced VGPR spilling
#if defined(__HIP_PLATFORM_AMD__)
#define CZNM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads)
#else
#define CZNM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads, min_blocks)
#endif

// Mixed-precision global-memory storage helpers (strict IEEE-754 FP32 compute in registers)
__device__ __forceinline__ float elem_to_f32(float v) { return v; }

#if CZNM_BF16_LEVEL >= 1
#if defined(__HIP_PLATFORM_AMD__)
using cznm_bf16_t = unsigned short;
__device__ __forceinline__ float cznm_bf16_to_f32(cznm_bf16_t v) {
    return __uint_as_float(static_cast<unsigned int>(v) << 16);
}
__device__ __forceinline__ cznm_bf16_t cznm_f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<unsigned short>((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return static_cast<unsigned short>((u + 0x7FFFu + lsb) >> 16);
}
#else
#include <cuda_bf16.h>
using cznm_bf16_t = __nv_bfloat16;
__device__ __forceinline__ float cznm_bf16_to_f32(cznm_bf16_t v) { return __bfloat162float(v); }
__device__ __forceinline__ cznm_bf16_t cznm_f32_to_bf16(float f) { return __float2bfloat16(f); }
#endif
using aux_t = cznm_bf16_t;
__device__ __forceinline__ float elem_to_f32(cznm_bf16_t v) { return cznm_bf16_to_f32(v); }
__device__ __forceinline__ float ld_aux(const aux_t* __restrict__ p, int idx) {
    return cznm_bf16_to_f32(p[idx]);
}
__device__ __forceinline__ void st_aux(aux_t* __restrict__ p, int idx, float v) {
    p[idx] = cznm_f32_to_bf16(v);
}
#else
using aux_t = float;
__device__ __forceinline__ float ld_aux(const aux_t* __restrict__ p, int idx) {
    return p[idx];
}
__device__ __forceinline__ void st_aux(aux_t* __restrict__ p, int idx, float v) {
    p[idx] = v;
}
#endif

#if CZNM_BF16_LEVEL >= 2
using hydro_t = cznm_bf16_t;
__device__ __forceinline__ float ld_hydro(const hydro_t* __restrict__ p, int idx) {
    return cznm_bf16_to_f32(p[idx]);
}
__device__ __forceinline__ void st_hydro(hydro_t* __restrict__ p, int idx, float v) {
    p[idx] = cznm_f32_to_bf16(v);
}
#else
using hydro_t = float;
__device__ __forceinline__ float ld_hydro(const hydro_t* __restrict__ p, int idx) {
    return p[idx];
}
__device__ __forceinline__ void st_hydro(hydro_t* __restrict__ p, int idx, float v) {
    p[idx] = v;
}
#endif

constexpr int N_CUBE     = N_CUBE_CONFIG;
constexpr int HALO       = 3;
constexpr int N_STRIDE   = N_CUBE + 2 * HALO;
constexpr int PANEL_SIZE = N_STRIDE * N_STRIDE;
constexpr int TOTAL_2D   = 6 * PANEL_SIZE;
constexpr int NZ         = NZ_CONFIG;

constexpr float DT_DYN_CFG      = static_cast<float>(DT_DYN_CONFIG);
constexpr float MAX_SDOT_CFG    = 0.85f / DT_DYN_CFG;
// Dimensionless per-step biharmonic hyperviscosity (matches C160 dt=120s: 0.0066/120 = 5.5e-5 s^-1)
constexpr float VISC_COEFF_BASE = 0.0066f / DT_DYN_CFG;

constexpr float PI      = 3.14159265358979323846f;
constexpr float R_EARTH = 6371000.0f;
constexpr float OMEGA   = 7.292115e-5f;
constexpr float GRAV    = 9.80616f;
constexpr float RD      = 287.04f;
constexpr float RV      = 461.50f;
constexpr float CP      = 1004.64f;
constexpr float KAPPA   = RD / CP;
constexpr float LV      = 2.501e6f;
constexpr float P_TOP   = 100.0f;     // 1 hPa model top (Pa)
constexpr float P_REF   = 101325.0f;  // 1013.25 hPa reference pressure (Pa)

__device__ inline int idx2D(int p, int i, int j) {
    return p * PANEL_SIZE + (j + HALO) * N_STRIDE + (i + HALO);
}

__device__ inline int idx3D(int k, int p, int i, int j) {
    return k * TOTAL_2D + idx2D(p, i, j);
}

// 4th-order centered differences along alpha (i) and beta (j)
__device__ inline float diff4_alpha_3d(const float* __restrict__ f, int k, int p, int i, int j, float inv_12da) {
    return (-f[idx3D(k, p, i + 2, j)] + 8.0f * f[idx3D(k, p, i + 1, j)]
            - 8.0f * f[idx3D(k, p, i - 1, j)] + f[idx3D(k, p, i - 2, j)]) * inv_12da;
}

__device__ inline float diff4_beta_3d(const float* __restrict__ f, int k, int p, int i, int j, float inv_12da) {
    return (-f[idx3D(k, p, i, j + 2)] + 8.0f * f[idx3D(k, p, i, j + 1)]
            - 8.0f * f[idx3D(k, p, i, j - 1)] + f[idx3D(k, p, i, j - 2)]) * inv_12da;
}

// 4th-order isotropic biharmonic hyperviscosity (-0.5 * (d4a + d4b + 2*d2a*d2b)) to damp 2*dx noise
__device__ inline float hypervis4_3d(const float* __restrict__ f, int k, int p, int i, int j) {
    float c   = f[idx3D(k, p, i, j)];
    float im1 = f[idx3D(k, p, i - 1, j)], ip1 = f[idx3D(k, p, i + 1, j)];
    float jm1 = f[idx3D(k, p, i, j - 1)], jp1 = f[idx3D(k, p, i, j + 1)];
    float d4a = -f[idx3D(k, p, i - 2, j)] + 4.0f * im1 - 6.0f * c + 4.0f * ip1 - f[idx3D(k, p, i + 2, j)];
    float d4b = -f[idx3D(k, p, i, j - 2)] + 4.0f * jm1 - 6.0f * c + 4.0f * jp1 - f[idx3D(k, p, i, j + 2)];
    float diag = f[idx3D(k, p, i + 1, j + 1)] + f[idx3D(k, p, i - 1, j + 1)]
               + f[idx3D(k, p, i + 1, j - 1)] + f[idx3D(k, p, i - 1, j - 1)];
    float d2ab = -(diag - 2.0f * (im1 + ip1 + jm1 + jp1) + 4.0f * c);
    return 0.5f * (d4a + d4b + 2.0f * d2ab);
}
// 3rd-order upwind (UP3) for oscillation-free scalar advection across sharp fronts
template <typename T>
__device__ inline float up3_alpha_3d(const T* __restrict__ f, int k, int p, int i, int j, float ua, float inv_6da) {
    if (ua >= 0.0f) {
        return ( 2.0f * elem_to_f32(f[idx3D(k, p, i + 1, j)]) + 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])
               - 6.0f * elem_to_f32(f[idx3D(k, p, i - 1, j)]) + 1.0f * elem_to_f32(f[idx3D(k, p, i - 2, j)])) * inv_6da;
    } else {
        return (-1.0f * elem_to_f32(f[idx3D(k, p, i + 2, j)]) + 6.0f * elem_to_f32(f[idx3D(k, p, i + 1, j)])
               - 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])     - 2.0f * elem_to_f32(f[idx3D(k, p, i - 1, j)])) * inv_6da;
    }
}

template <typename T>
__device__ inline float up3_beta_3d(const T* __restrict__ f, int k, int p, int i, int j, float ub, float inv_6da) {
    if (ub >= 0.0f) {
        return ( 2.0f * elem_to_f32(f[idx3D(k, p, i, j + 1)]) + 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])
               - 6.0f * elem_to_f32(f[idx3D(k, p, i, j - 1)]) + 1.0f * elem_to_f32(f[idx3D(k, p, i, j - 2)])) * inv_6da;
    } else {
        return (-1.0f * elem_to_f32(f[idx3D(k, p, i, j + 2)]) + 6.0f * elem_to_f32(f[idx3D(k, p, i, j + 1)])
               - 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])     - 2.0f * elem_to_f32(f[idx3D(k, p, i, j - 1)])) * inv_6da;
    }
}
// Vertical 3rd-order upwind (UP3) in sigma coordinate (interior levels 2 <= k <= NZ-3)
template <typename T>
__device__ inline float up3_sigma_3d(const T* __restrict__ f, int k, int p, int i, int j, float sdot_mid, float inv_dsig) {
    if (k >= 2 && k <= NZ - 3) {
        if (sdot_mid > 0.0f) {
            // Downward motion (sdot > 0, index k increases toward ground): bias stencil toward k-2, k-1
            return ( 2.0f * elem_to_f32(f[idx3D(k + 1, p, i, j)]) + 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])
                   - 6.0f * elem_to_f32(f[idx3D(k - 1, p, i, j)]) + 1.0f * elem_to_f32(f[idx3D(k - 2, p, i, j)])) * (inv_dsig / 6.0f);
        } else {
            // Upward motion (sdot < 0, flow from k+1, k+2 upward)
            return (-1.0f * elem_to_f32(f[idx3D(k + 2, p, i, j)]) + 6.0f * elem_to_f32(f[idx3D(k + 1, p, i, j)])
                   - 3.0f * elem_to_f32(f[idx3D(k, p, i, j)])     - 2.0f * elem_to_f32(f[idx3D(k - 1, p, i, j)])) * (inv_dsig / 6.0f);
        }
    } else {
        // Safe 1st-order upwind near top (k=0,1) and bottom (k=NZ-2,NZ-1) domain boundaries
        if (sdot_mid > 0.0f && k > 0) {
            return (elem_to_f32(f[idx3D(k, p, i, j)]) - elem_to_f32(f[idx3D(k - 1, p, i, j)])) * inv_dsig;
        } else if (sdot_mid < 0.0f && k < NZ - 1) {
            return (elem_to_f32(f[idx3D(k + 1, p, i, j)]) - elem_to_f32(f[idx3D(k, p, i, j)])) * inv_dsig;
        }
        return 0.0f;
    }
}

// Exact non-uniform 3rd-order Lagrange vertical upwind derivative: returns dp_k * (df / dp)
// Eliminates the up-to-11.4% stretched-grid vertical advection error of uniform up3_sigma_3d.
template <typename T>
__device__ inline float up3_p_3d(
    const T* __restrict__ f,
    int k, int p, int i, int j,
    float sdot_mid,
    float ps_val,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    if (sdot_mid == 0.0f) return 0.0f;
    auto p_mid_lev = [&](int m) {
        return 0.5f * ((A_half[m] + A_half[m + 1]) + (B_half[m] + B_half[m + 1]) * ps_val);
    };
    float dp_k = fmaxf((A_half[k + 1] - A_half[k]) + (B_half[k + 1] - B_half[k]) * ps_val, 1.0f);
    float pk   = p_mid_lev(k);
    float fk   = elem_to_f32(f[idx3D(k, p, i, j)]);

    if (k >= 2 && k <= NZ - 3) {
        int m0, m1, m3;
        if (sdot_mid > 0.0f) {
            m0 = k - 2; m1 = k - 1; m3 = k + 1;
        } else {
            m0 = k + 2; m1 = k + 1; m3 = k - 1;
        }
        float d0 = p_mid_lev(m0) - pk;
        float d1 = p_mid_lev(m1) - pk;
        float d3 = p_mid_lev(m3) - pk;
        float c0 = (d1 * d3) / (d0 * (d0 - d1) * (d0 - d3));
        float c1 = (d0 * d3) / (d1 * (d1 - d0) * (d1 - d3));
        float c3 = (d0 * d1) / (d3 * (d3 - d0) * (d3 - d1));
        float c2 = -(c0 + c1 + c3);
        float df_dp = c0 * elem_to_f32(f[idx3D(m0, p, i, j)])
                    + c1 * elem_to_f32(f[idx3D(m1, p, i, j)])
                    + c2 * fk
                    + c3 * elem_to_f32(f[idx3D(m3, p, i, j)]);
        return dp_k * df_dp;
    } else {
        if (sdot_mid > 0.0f && k > 0) {
            float pm1 = p_mid_lev(k - 1);
            return dp_k * (fk - elem_to_f32(f[idx3D(k - 1, p, i, j)])) / fmaxf(pk - pm1, 1.0f);
        } else if (sdot_mid < 0.0f && k < NZ - 1) {
            float pp1 = p_mid_lev(k + 1);
            return dp_k * (elem_to_f32(f[idx3D(k + 1, p, i, j)]) - fk) / fmaxf(pp1 - pk, 1.0f);
        }
        return 0.0f;
    }
}

// Monotone 1st-order upwind 3D advection RHS (positive-definite fallback when UP3 undershoots < 0)
template <typename T>
__device__ inline float up1_3d_rhs(
    const T* __restrict__ f,
    int k, int p, int i, int j,
    float ua, float ub, float sdot_mid,
    float inv_da,
    float ps_val,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    float fc = elem_to_f32(f[idx3D(k, p, i, j)]);
    float dfa = (ua >= 0.0f)
        ? (fc - elem_to_f32(f[idx3D(k, p, i - 1, j)])) * inv_da
        : (elem_to_f32(f[idx3D(k, p, i + 1, j)]) - fc) * inv_da;
    float dfb = (ub >= 0.0f)
        ? (fc - elem_to_f32(f[idx3D(k, p, i, j - 1)])) * inv_da
        : (elem_to_f32(f[idx3D(k, p, i, j + 1)]) - fc) * inv_da;
    float v_adv = 0.0f;
    if (sdot_mid != 0.0f) {
        auto p_mid_lev = [&](int m) {
            return 0.5f * ((A_half[m] + A_half[m + 1]) + (B_half[m] + B_half[m + 1]) * ps_val);
        };
        float dp_k = fmaxf((A_half[k + 1] - A_half[k]) + (B_half[k + 1] - B_half[k]) * ps_val, 1.0f);
        float pk   = p_mid_lev(k);
        if (sdot_mid > 0.0f && k > 0) {
            v_adv = -sdot_mid * dp_k * (fc - elem_to_f32(f[idx3D(k - 1, p, i, j)])) / fmaxf(pk - p_mid_lev(k - 1), 1.0f);
        } else if (sdot_mid < 0.0f && k < NZ - 1) {
            v_adv = -sdot_mid * dp_k * (elem_to_f32(f[idx3D(k + 1, p, i, j)]) - fc) / fmaxf(p_mid_lev(k + 1) - pk, 1.0f);
        }
    }
    return -(ua * dfa + ub * dfb) + v_adv;
}