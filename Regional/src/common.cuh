// src/common.cuh - CZ-NM Regional: Constants, Grid Strides, and 2D/3D Indexing
#pragma once

#ifndef CZ_NM_REGIONAL_COMMON_CUH
#define CZ_NM_REGIONAL_COMMON_CUH

// ==============================================================================
// GRID DIMENSIONS & STRIDES (Default: 800 x 700 x 60, overridable via NVRTC -D)
// ==============================================================================
#ifndef NX
#define NX 800
#endif
#ifndef NY
#define NY 700
#endif
#ifndef NZ
#define NZ 60
#endif
#ifndef HALO
#define HALO 3
#endif
#ifndef TOP_SPONGE_LEVELS
#define TOP_SPONGE_LEVELS 15
#endif
#ifndef CZNM_BF16_LEVEL
#define CZNM_BF16_LEVEL 0
#endif

// Portable launch bounds: on AMD HIP/RDNA2, omit the 2nd minBlocks hint to avoid forced VGPR spilling
#if defined(__HIP_PLATFORM_AMD__)
#define CZNM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads)
#else
#define CZNM_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads, min_blocks)
#endif

// ==============================================================================
// MIXED-PRECISION STORAGE HELPERS (Strict IEEE-754 FP32 compute in registers)
// ==============================================================================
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

// Prognostic hydrometeors (qc..qh, nc..nh) are ALWAYS strict IEEE-754 FP32
// to prevent BF16 mantissa stagnation on smooth cloud shields and 2M Dm/dBZ drift.
using hydro_t = float;
__device__ __forceinline__ float ld_hydro(const hydro_t* __restrict__ p, int idx) {
    return p[idx];
}
__device__ __forceinline__ void st_hydro(hydro_t* __restrict__ p, int idx, float v) {
    p[idx] = v;
}

constexpr int NX_STRIDE = NX + 2 * HALO;
constexpr int NY_STRIDE = NY + 2 * HALO;
constexpr int TOTAL_2D  = NX_STRIDE * NY_STRIDE;
constexpr int TOTAL_3D  = NZ * TOTAL_2D;

// ==============================================================================
// SOIL GRID DIMENSIONS (6 Layers, Layer 1 = 2 cm)
// ==============================================================================
constexpr int NSOIL          = 6;
constexpr int TOTAL_SOIL_3D  = NSOIL * TOTAL_2D;

// Soil thermal and hydraulic constants (Typical Central European Loam / Silt Loam)
constexpr float SOIL_C_DRY   = 1.26e6f;  // Dry soil volumetric heat capacity [J/(m^3*K)]
constexpr float WATER_C_VOL  = 4.184e6f; // Liquid water volumetric heat capacity [J/(m^3*K)]
constexpr float WATER_RHO    = 1000.0f;  // Liquid water density [kg/m^3]
constexpr float ICE_C_VOL    = 2.11e6f;  // Ice volumetric heat capacity [J/(m^3*K)]
constexpr float ICE_RHO      = 917.0f;   // Ice density [kg/m^3]
constexpr float ICE_KT       = 2.22f;    // Ice thermal conductivity [W/(m*K)]
constexpr float LF           = 3.34e5f;  // Latent heat of fusion [J/kg]
constexpr float SOIL_KT_REF  = 1.10f;    // Bulk soil thermal conductivity [W/(m*K)]
constexpr float SOIL_THETA_SAT  = 0.43f; // Saturated volumetric soil moisture [m^3/m^3]
constexpr float SOIL_THETA_FC   = 0.28f; // Field capacity [m^3/m^3]
constexpr float SOIL_THETA_WILT = 0.12f; // Wilting point [m^3/m^3]
constexpr float SOIL_KSAT       = 3.5e-6f;// Saturated hydraulic conductivity [m/s]
constexpr float STEFAN_BOLTZ    = 5.670374e-8f; // Stefan-Boltzmann constant [W/(m^2*K^4)]
constexpr float VON_KARMAN      = 0.40f; // von Karman constant

// USDA 12 Soil Texture Classes:
// 1: Sand, 2: Loamy Sand, 3: Sandy Loam, 4: Silt Loam, 5: Loam, 6: Sandy Clay Loam,
// 7: Silt Clay Loam, 8: Clay Loam, 9: Sandy Clay, 10: Silty Clay, 11: Clay, 12: Peat
__constant__ float SOIL_TBL_THSAT[13] = {0.43f, 0.395f, 0.410f, 0.435f, 0.485f, 0.451f, 0.420f, 0.477f, 0.476f, 0.426f, 0.492f, 0.482f, 0.860f};
__constant__ float SOIL_TBL_THFC[13]  = {0.28f, 0.135f, 0.150f, 0.195f, 0.255f, 0.240f, 0.255f, 0.322f, 0.325f, 0.310f, 0.370f, 0.367f, 0.520f};
__constant__ float SOIL_TBL_THWILT[13]= {0.12f, 0.068f, 0.075f, 0.114f, 0.130f, 0.125f, 0.148f, 0.197f, 0.201f, 0.205f, 0.250f, 0.265f, 0.395f};
__constant__ float SOIL_TBL_PSISAT[13]= {0.35f, 0.035f, 0.055f, 0.147f, 0.759f, 0.355f, 0.135f, 0.617f, 0.263f, 0.098f, 0.324f, 0.468f, 0.100f}; // [m]
__constant__ float SOIL_TBL_KSAT[13]  = {3.5e-6f, 1.76e-4f, 1.56e-4f, 3.47e-5f, 7.20e-6f, 6.95e-6f, 6.30e-6f, 1.70e-6f, 2.45e-6f, 2.17e-6f, 1.03e-6f, 1.28e-6f, 8.00e-6f}; // [m/s]
__constant__ float SOIL_TBL_B[13]     = {5.0f,  4.05f,  4.38f,  4.90f,  5.30f,  5.39f,  7.12f,  7.75f,  8.52f, 10.4f,  10.4f,  11.4f,  7.75f};


// ==============================================================================
// PHYSICAL & PLANETARY CONSTANTS
// ==============================================================================
constexpr float PI       = 3.14159265358979323846f;
constexpr float DEG2RAD  = PI / 180.0f;
constexpr float RAD2DEG  = 180.0f / PI;

constexpr float R_EARTH  = 6370000.0f;     // Sphere radius (WRF standard sphere) [m]
constexpr float OMEGA    = 7.292115e-5f;   // Earth angular velocity [rad/s]
constexpr float GRAV     = 9.80616f;       // Gravitational acceleration [m/s^2]
constexpr float RD       = 287.04f;        // Gas constant for dry air [J/(kg*K)]
constexpr float RV       = 461.50f;        // Gas constant for water vapor [J/(kg*K)]
constexpr float CP       = 1004.64f;       // Specific heat of dry air (const pressure) [J/(kg*K)]
constexpr float CV       = CP - RD;        // Specific heat of dry air (const volume) [J/(kg*K)]
constexpr float KAPPA    = RD / CP;        // Poisson constant (R/Cp ~ 0.2857)
constexpr float LV       = 2.501e6f;       // Latent heat of vaporization [J/kg]
constexpr float LS       = 2.834e6f;       // Latent heat of sublimation [J/kg]
constexpr float P_TOP    = 5000.0f;        // 50.0 hPa model top (Pa)
constexpr float P_REF    = 100000.0f;      // 1000.0 hPa reference surface pressure (Pa)

// ==============================================================================
// ARAKAWA C-GRID MEMORY INDEXING (Row-Major: [k, j, i] contiguous in x / i)
// ==============================================================================

// 2D Mass / Scalar index
__device__ __host__ inline int idx2D(int i, int j) {
    return (j + HALO) * NX_STRIDE + (i + HALO);
}

// 3D Mass / Scalar index (contiguous in i for warp coalescence)
__device__ __host__ inline int idx3D(int k, int i, int j) {
    return k * TOTAL_2D + idx2D(i, j);
}

// Staggered U-velocity index (offset in x / i)
__device__ __host__ inline int idx2D_u(int i, int j) {
    return (j + HALO) * NX_STRIDE + (i + HALO);
}
__device__ __host__ inline int idx3D_u(int k, int i, int j) {
    return k * TOTAL_2D + idx2D_u(i, j);
}

// Staggered V-velocity index (offset in y / j)
__device__ __host__ inline int idx2D_v(int i, int j) {
    return (j + HALO) * NX_STRIDE + (i + HALO);
}
__device__ __host__ inline int idx3D_v(int k, int i, int j) {
    return k * TOTAL_2D + idx2D_v(i, j);
}

// Staggered W-velocity index (offset in z / k, k from 0 to NZ)
__device__ __host__ inline int idx3D_w(int k, int i, int j) {
    return k * TOTAL_2D + idx2D(i, j);
}

// Multi-layer Soil Index [k_soil, j, i]
__device__ __host__ inline int idxSoil(int k_soil, int i, int j) {
    return k_soil * TOTAL_2D + idx2D(i, j);
}

// ==============================================================================
// FINITE DIFFERENCE STENCILS (4th-order Centered & Hyperviscosity)
// ==============================================================================

// 4th-order central difference in x
__device__ inline float diff4_x_2d(const float* __restrict__ f, int i, int j, float inv_12dx) {
    return (-f[idx2D(i + 2, j)] + 8.0f * f[idx2D(i + 1, j)]
            - 8.0f * f[idx2D(i - 1, j)] + f[idx2D(i - 2, j)]) * inv_12dx;
}

// 4th-order central difference in y
__device__ inline float diff4_y_2d(const float* __restrict__ f, int i, int j, float inv_12dy) {
    return (-f[idx2D(i, j + 2)] + 8.0f * f[idx2D(i, j + 1)]
            - 8.0f * f[idx2D(i, j - 1)] + f[idx2D(i, j - 2)]) * inv_12dy;
}

// 4th-order central difference 3D in x
__device__ inline float diff4_x_3d(const float* __restrict__ f, int k, int i, int j, float inv_12dx) {
    return (-f[idx3D(k, i + 2, j)] + 8.0f * f[idx3D(k, i + 1, j)]
            - 8.0f * f[idx3D(k, i - 1, j)] + f[idx3D(k, i - 2, j)]) * inv_12dx;
}

// 4th-order central difference 3D in y
__device__ inline float diff4_y_3d(const float* __restrict__ f, int k, int i, int j, float inv_12dy) {
    return (-f[idx3D(k, i, j + 2)] + 8.0f * f[idx3D(k, i, j + 1)]
            - 8.0f * f[idx3D(k, i, j - 1)] + f[idx3D(k, i, j - 2)]) * inv_12dy;
}

// 4th-order biharmonic hyperviscosity operator (nabla^4) for suppressing 2*dx noise
// Returns positive D4 = (d4/dx4 + d4/dy4) * dx^4 such that -coeff * D4 damps short waves
__device__ inline float hypervis4_3d(const float* __restrict__ f, int k, int i, int j) {
    float c = f[idx3D(k, i, j)];
    float d4x = f[idx3D(k, i - 2, j)] - 4.0f * f[idx3D(k, i - 1, j)] + 6.0f * c
                - 4.0f * f[idx3D(k, i + 1, j)] + f[idx3D(k, i + 2, j)];
    float d4y = f[idx3D(k, i, j - 2)] - 4.0f * f[idx3D(k, i, j - 1)] + 6.0f * c
                - 4.0f * f[idx3D(k, i, j + 1)] + f[idx3D(k, i, j + 2)];
    return d4x + d4y;
}

#endif // CZ_NM_REGIONAL_COMMON_CUH
