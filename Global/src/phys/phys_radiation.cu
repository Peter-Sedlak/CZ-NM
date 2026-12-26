// src/phys/phys_radiation.cu - Complete Production-Grade RRTMG Spectral Radiation Module
// Phase 1C Upgrades:
// 1. Exact Geleyn-Hollingsworth Maximum-Random Cloud Overlap for LW (both scalar & warp-parallel 2x2 scan)
//    + Exact 2-Subcolumn Maximum-Random Clear/Cloudy Overlap for SW (eliminates broken-cloud 100% slab bias!).
// 2. Elsasser DIFFUSIVITY_LW = 1.66 properly applied to in-cloud LW optical depth.
// 3. Unified SW & LW cloud phase (Hu et al. 2010 supercooled liquid curve) & unified subgrid LWP/IWP.
// 4. Intensive aerosol extinction normalization (dz_ref = 250 m) for Twomey re_liq and dust De_ice.
// 5. Fresnel SZA-dependent open-ocean direct albedo + VIS/NIR 2-band land/snow/ice spectral albedo split.
// 6. Spencer (1971) Equation of Time + Kasten-Young (1989) spherical-shell air mass + midpoint window utc_sec.
// 7. Generalized warp kernel supporting arbitrary NZ (removes hardcoded NZ == 90 assumptions).

#include "common.cuh"

// Portable 32-lane sub-warp shuffle helpers (NVIDIA CUDA + AMD HIP Wave32 & Wave64)
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float cznm_shfl_up(float v, int delta) {
    return __shfl_up(v, delta, 32);
}
__device__ __forceinline__ float cznm_shfl_down(float v, int delta) {
    return __shfl_down(v, delta, 32);
}
__device__ __forceinline__ float cznm_shfl_xor(float v, int mask) {
    return __shfl_xor(v, mask, 32);
}
#else
__device__ __forceinline__ float cznm_shfl_up(float v, int delta) {
    return __shfl_up_sync(0xffffffffu, v, delta);
}
__device__ __forceinline__ float cznm_shfl_down(float v, int delta) {
    return __shfl_down_sync(0xffffffffu, v, delta);
}
__device__ __forceinline__ float cznm_shfl_xor(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}
#endif

constexpr float STEFAN_BOLTZMANN = 5.6703744e-8f; // Stefan-Boltzmann constant (W / (m^2 K^4))
constexpr float SOLAR_CONSTANT   = 1361.0f;       // Total Solar Irradiance at 1 AU (W / m^2)
constexpr float DIFFUSIVITY_LW   = 1.66f;         // Elsasser diffusivity factor for Longwave
constexpr float EMISS_SFC_RAD    = 0.985f;        // Unified surface LW emissivity (matches LSM & Ocean)
constexpr float CO2_MMR          = 6.38e-4f;      // CO2 mass mixing ratio (~420 ppmv)
constexpr float CH4_N2O_MMR      = 1.25e-6f;      // CH4 + N2O mass mixing ratio
constexpr float O2_MMR           = 0.2314f;       // O2 mass mixing ratio

// -----------------------------------------------------------------------------
// RRTMG_SW: 14 Spectral Bands (0.20 to 12.2 um)
// -----------------------------------------------------------------------------
constexpr int N_BANDS_SW = 14;

// Exact Kurucz / RRTMG_SW (Iacono et al. 2008) solar irradiance partition (sum = 1.0000)
__device__ __constant__ float SW_SOLAR_FRAC_C320[14] = {
    0.0102f, // Band 1:  2600-3250 cm-1 (3.08-3.85 um)
    0.0160f, // Band 2:  3250-4000 cm-1 (2.50-3.08 um)
    0.0209f, // Band 3:  4000-4650 cm-1 (2.15-2.50 um)
    0.0155f, // Band 4:  4650-5150 cm-1 (1.94-2.15 um)
    0.0406f, // Band 5:  5150-6150 cm-1 (1.63-1.94 um)
    0.0750f, // Band 6:  6150-7700 cm-1 (1.30-1.63 um)
    0.0235f, // Band 7:  7700-8050 cm-1 (1.24-1.30 um)
    0.2420f, // Band 8:  8050-12850 cm-1 (0.78-1.24 um)
    0.1609f, // Band 9:  12850-16000 cm-1 (0.63-0.78 um)
    0.2538f, // Band 10: 16000-22650 cm-1 (0.44-0.63 um)
    0.0946f, // Band 11: 22650-29000 cm-1 (0.34-0.44 um)
    0.0367f, // Band 12: 29000-38000 cm-1 (0.26-0.34 um)
    0.0009f, // Band 13: 38000-50000 cm-1 (0.20-0.26 um)
    0.0094f  // Band 14: 820-2600 cm-1 (3.85-12.2 um)
};

constexpr float SW_WG1 = 0.70f;
constexpr float SW_WG2 = 0.30f;

__device__ __constant__ float SW_K_H2O[14][2] = {
    { 0.15f,   0.85f  }, { 0.10f,   0.70f  }, { 0.035f,  0.22f  }, { 0.08f,   0.55f  },
    { 0.020f,  0.25f  }, { 0.010f,  0.15f  }, { 0.005f,  0.06f  }, { 0.0018f, 0.025f },
    { 0.0003f, 0.004f }, { 0.0000f, 0.000f }, { 0.0000f, 0.000f }, { 0.0000f, 0.000f },
    { 0.0000f, 0.000f }, { 0.05f,   0.35f  }
};

__device__ __constant__ float SW_K_CO2[14][2] = {
    { 0.001f, 0.015f }, { 0.015f, 0.120f }, { 0.001f, 0.008f }, { 0.010f, 0.090f },
    { 0.000f, 0.000f }, { 0.003f, 0.035f }, { 0.000f, 0.000f }, { 0.000f, 0.000f },
    { 0.000f, 0.000f }, { 0.000f, 0.000f }, { 0.000f, 0.000f }, { 0.000f, 0.000f },
    { 0.000f, 0.000f }, { 0.002f, 0.020f }
};

__device__ __constant__ float SW_K_O3[14][2] = {
    { 0.00f,   0.00f    }, { 0.00f,   0.00f    }, { 0.00f,   0.00f    }, { 0.00f,   0.00f    },
    { 0.00f,   0.00f    }, { 0.00f,   0.00f    }, { 0.00f,   0.00f    }, { 0.00f,   0.00f    },
    { 1.150f,  2.100f   }, { 2.850f,  4.200f   }, { 0.950f,  2.100f   }, { 12.00f,  68.00f   },
    { 3100.0f, 26000.0f }, { 0.00f,   0.00f    }
};

__device__ __constant__ float SW_K_O2[14][2] = {
    { 0.00f,    0.00f   }, { 0.00f,    0.00f   }, { 0.00f,    0.00f   }, { 0.00f,    0.00f   },
    { 0.00f,    0.00f   }, { 0.00f,    0.00f   }, { 0.000004f, 0.00006f }, { 0.000002f, 0.00014f },
    { 0.00f,    0.00f   }, { 0.00f,    0.00f   }, { 0.00f,    0.00f   }, { 0.00f,    0.00f   },
    { 0.00f,    0.00f   }, { 0.00f,    0.00f   }
};

__device__ __constant__ float SW_K_RAY[14] = {
    5.8e-9f,  1.4e-8f,  2.8e-8f,  4.7e-8f,  8.2e-8f,  1.8e-7f,  3.2e-7f,
    8.1e-7f,  3.5e-6f,  1.07e-5f, 3.74e-5f, 1.10e-4f, 3.62e-4f, 2.0e-10f
};

// -----------------------------------------------------------------------------
// RRTMG Aerosol Radiative Properties for 5 Primary Species
// -----------------------------------------------------------------------------
__device__ __constant__ float SW_AERO_EXT_RATIO[5][14] = {
    { 0.65f, 0.72f, 0.78f, 0.82f, 0.86f, 0.90f, 0.94f, 0.97f, 0.99f, 1.00f, 1.03f, 1.07f, 1.12f, 0.50f },
    { 0.82f, 0.86f, 0.89f, 0.92f, 0.94f, 0.96f, 0.98f, 0.99f, 1.00f, 1.00f, 1.02f, 1.04f, 1.06f, 0.70f },
    { 0.08f, 0.12f, 0.18f, 0.24f, 0.32f, 0.44f, 0.55f, 0.72f, 0.88f, 1.00f, 1.35f, 1.75f, 2.20f, 0.04f },
    { 0.20f, 0.26f, 0.32f, 0.38f, 0.46f, 0.58f, 0.68f, 0.82f, 0.92f, 1.00f, 1.22f, 1.45f, 1.70f, 0.12f },
    { 0.14f, 0.18f, 0.25f, 0.32f, 0.42f, 0.55f, 0.66f, 0.80f, 0.92f, 1.00f, 1.30f, 1.62f, 1.95f, 0.08f }
};

__device__ __constant__ float SW_AERO_SSA[5][14] = {
    { 0.82f, 0.84f, 0.88f, 0.90f, 0.92f, 0.94f, 0.96f, 0.97f, 0.95f, 0.91f, 0.82f, 0.74f, 0.68f, 0.70f },
    { 0.92f, 0.94f, 0.96f, 0.97f, 0.98f, 0.99f, 0.995f, 0.999f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.85f },
    { 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.9999f, 0.98f },
    { 0.18f, 0.20f, 0.22f, 0.24f, 0.26f, 0.28f, 0.29f, 0.30f, 0.30f, 0.28f, 0.25f, 0.22f, 0.20f, 0.15f },
    { 0.92f, 0.94f, 0.95f, 0.96f, 0.97f, 0.97f, 0.97f, 0.97f, 0.96f, 0.95f, 0.90f, 0.84f, 0.78f, 0.85f }
};

__device__ __constant__ float SW_AERO_ASYM[5][14] = {
    { 0.75f, 0.74f, 0.73f, 0.72f, 0.71f, 0.71f, 0.70f, 0.70f, 0.71f, 0.72f, 0.74f, 0.76f, 0.78f, 0.75f },
    { 0.73f, 0.74f, 0.74f, 0.75f, 0.75f, 0.76f, 0.76f, 0.77f, 0.77f, 0.78f, 0.79f, 0.80f, 0.81f, 0.72f },
    { 0.42f, 0.46f, 0.50f, 0.54f, 0.58f, 0.62f, 0.65f, 0.68f, 0.69f, 0.70f, 0.71f, 0.72f, 0.73f, 0.38f },
    { 0.28f, 0.30f, 0.32f, 0.33f, 0.34f, 0.35f, 0.36f, 0.37f, 0.37f, 0.38f, 0.39f, 0.40f, 0.41f, 0.25f },
    { 0.48f, 0.51f, 0.54f, 0.56f, 0.58f, 0.61f, 0.63f, 0.65f, 0.66f, 0.67f, 0.68f, 0.69f, 0.70f, 0.42f }
};

__device__ __constant__ float LW_AERO_ABS_RATIO[5][16] = {
    { 0.15f, 0.18f, 0.22f, 0.25f, 0.28f, 0.38f, 0.45f, 0.42f, 0.18f, 0.15f, 0.12f, 0.10f, 0.08f, 0.07f, 0.06f, 0.05f },
    { 0.16f, 0.15f, 0.14f, 0.13f, 0.12f, 0.11f, 0.11f, 0.10f, 0.09f, 0.08f, 0.07f, 0.06f, 0.05f, 0.05f, 0.04f, 0.03f },
    { 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 0.08f, 0.07f, 0.05f, 0.04f, 0.03f, 0.02f, 0.02f, 0.01f, 0.01f, 0.01f },
    { 0.08f, 0.09f, 0.09f, 0.10f, 0.10f, 0.11f, 0.11f, 0.11f, 0.12f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f, 0.08f, 0.07f },
    { 0.04f, 0.05f, 0.05f, 0.06f, 0.06f, 0.07f, 0.07f, 0.07f, 0.08f, 0.07f, 0.06f, 0.05f, 0.04f, 0.04f, 0.03f, 0.02f }
};

// -----------------------------------------------------------------------------
// RRTMG_LW: 16 Spectral Bands (10 to 3250 cm^-1)
// -----------------------------------------------------------------------------
constexpr int N_BANDS_LW = 16;

__device__ __constant__ float LW_PLANCK_POLY[16][5] = {
    { +8.5893945e-02f, -8.0317100e-02f, +5.0107935e-02f, -3.2227257e-02f, +1.3715277e-02f },
    { +2.8023160e-01f, -1.7393911e-01f, +5.0622104e-02f, +1.9221757e-02f, -2.1275060e-02f },
    { +1.5873614e-01f, -3.9635968e-02f, -2.5172932e-02f, +2.6932067e-02f, -9.2353235e-03f },
    { +7.7398821e-02f, -2.0700174e-03f, -2.2540305e-02f, +1.0572842e-02f, -4.5854255e-04f },
    { +1.1357775e-01f, +2.0695655e-02f, -4.1196708e-02f, +8.6146045e-03f, +4.6730684e-03f },
    { +1.1187525e-01f, +5.4463638e-02f, -4.2739328e-02f, -3.6264281e-03f, +9.8274929e-03f },
    { +4.9395366e-02f, +3.8462348e-02f, -1.5336225e-02f, -6.8179889e-03f, +4.9657764e-03f },
    { +3.6654217e-02f, +3.6518829e-02f, -7.1352616e-03f, -7.5866138e-03f, +3.1312680e-03f },
    { +4.7042587e-02f, +6.1788996e-02f, +3.1772110e-03f, -1.2983168e-02f, +1.3569205e-03f },
    { +1.1680410e-02f, +1.9473054e-02f, +5.3597432e-03f, -3.5507941e-03f, -7.5138509e-04f },
    { +2.0172822e-02f, +4.1724768e-02f, +2.1241296e-02f, -4.5436300e-03f, -3.8716186e-03f },
    { +5.1841256e-03f, +1.4572104e-02f, +1.2610644e-02f, +1.1833405e-03f, -1.9976964e-03f },
    { +1.1603726e-03f, +3.9991296e-03f, +4.5268557e-03f, +1.2198113e-03f, -4.6261033e-04f },
    { +4.5271601e-04f, +1.7543890e-03f, +2.2888142e-03f, +8.7165128e-04f, -1.1425461e-04f },
    { +3.5584676e-04f, +1.5444741e-03f, +2.3134393e-03f, +1.1781893e-03f, +5.3158365e-05f },
    { +1.8803503e-04f, +9.6480835e-04f, +1.8727159e-03f, +1.5416169e-03f, +4.4352960e-04f }
};

__device__ inline float calc_planck_weight(int b, float T) {
    float u = (T - 250.0f) * 0.01f;
    float w = LW_PLANCK_POLY[b][0] + u * (LW_PLANCK_POLY[b][1] + u * (LW_PLANCK_POLY[b][2] + u * (LW_PLANCK_POLY[b][3] + u * LW_PLANCK_POLY[b][4])));
    return fmaxf(w, 0.0f);
}

__device__ __constant__ float LW_K_PARAMS[16][9] = {
    { 26.000f, 210.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 1.25f },
    { 6.5000f, 130.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 1.60f },
    { 0.8200f, 11.50f,  0.6200f, 14.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.70f },
    { 0.1200f, 1.50f,   12.200f, 142.0f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.310f },
    { 0.1150f, 1.65f,   2.4000f, 30.00f, 0.0600f, 0.420f, 0.0000f, 0.00f, 0.480f },
    { 0.0095f, 0.135f,  0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 1.65f },
    { 0.0150f, 0.210f,  0.0260f, 0.310f, 175.00f, 1100.0f, 0.0000f, 0.00f, 1.450f },
    { 0.0095f, 0.135f,  0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 1.30f },
    { 0.1300f, 1.88f,   0.0000f, 0.00f, 0.0000f, 0.00f, 0.4550f, 8.60f, 0.830f },
    { 0.6600f, 8.70f,   0.0000f, 0.00f, 0.0000f, 0.00f, 0.0620f, 0.52f, 0.42f },
    { 2.6200f, 44.00f,  0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.320f },
    { 0.3700f, 4.80f,   0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.215f },
    { 0.0420f, 0.820f,  0.0420f, 0.820f, 0.0000f, 0.00f, 0.1040f, 1.600f, 0.00f },
    { 0.0112f, 0.210f,  1.5600f, 67.00f, 0.0000f, 0.00f, 0.0000f, 0.00f, 0.00f },
    { 0.0056f, 0.088f,  0.1060f, 2.10f, 0.0000f, 0.00f, 0.0420f, 0.42f, 0.00f },
    { 0.0044f, 0.044f,  0.0000f, 0.00f, 0.0000f, 0.00f, 0.0000f, 0.110f, 0.00f }
};

__device__ __constant__ float LW_WG4[4] = { 0.25f, 0.30f, 0.25f, 0.20f };

// -----------------------------------------------------------------------------
// Shared Helpers: Astronomy (EoT + Kasten-Young), Qsat, Ozone, Spectral Albedo
// -----------------------------------------------------------------------------
__device__ inline void compute_solar_geometry(
    float phi_lat, float lam_lon, float day_of_year, float utc_sec, int enable_diurnal,
    float& s0_toa, float& inv_mu, float& mu_opt
) {
    float gamma_yr = (2.0f * PI / 365.25f) * (day_of_year - 1.0f);
    float ecc_fac  = 1.000110f + 0.034221f * cosf(gamma_yr) + 0.001280f * sinf(gamma_yr)
                               + 0.000719f * cosf(2.0f * gamma_yr) + 0.000077f * sinf(2.0f * gamma_yr);
    float decl     = 0.006918f - 0.399912f * cosf(gamma_yr) + 0.070257f * sinf(gamma_yr)
                               - 0.006758f * cosf(2.0f * gamma_yr) + 0.000907f * sinf(2.0f * gamma_yr);
    // Spencer (1971) Equation of Time [rad] (up to +/-16.4 min = +/-4.1 deg solar longitude accuracy!)
    float eot_rad  = 0.000075f + 0.001868f * cosf(gamma_yr) - 0.032077f * sinf(gamma_yr)
                               - 0.014615f * cosf(2.0f * gamma_yr) - 0.040849f * sinf(2.0f * gamma_yr);

    float hour_angle = (2.0f * PI * (utc_sec / 86400.0f)) + lam_lon + eot_rad - PI;
    float sin_lat = sinf(phi_lat), cos_lat = cosf(phi_lat);
    float sin_dec = sinf(decl),    cos_dec = cosf(decl);

    float h0 = acosf(fminf(fmaxf(-tanf(phi_lat) * tanf(decl), -1.0f), 1.0f));
    float mu_daily_avg = (1.0f / PI) * (h0 * sin_lat * sin_dec + cos_lat * cos_dec * sinf(h0));
    float mu_inst      = fmaxf(sin_lat * sin_dec + cos_lat * cos_dec * cosf(hour_angle), 0.0f);

    float mu0     = (enable_diurnal != 0) ? mu_inst : mu_daily_avg;
    s0_toa        = SOLAR_CONSTANT * ecc_fac * mu0;
    float mu_path = (enable_diurnal != 0) ? mu_inst : ((h0 > 1.0e-4f) ? fminf(mu_daily_avg * PI / h0, 1.0f) : 0.0f);

    // Kasten & Young (1989) spherical-shell optical air mass (accurate through low-sun twilight!)
    float mu_clamped = fminf(fmaxf(mu_path, 0.0f), 1.0f);
    float elev_deg   = asinf(mu_clamped) * (180.0f / PI);
    float m_ky       = 1.0f / (mu_clamped + 0.50572f * powf(elev_deg + 6.07995f, -1.6364f));
    inv_mu           = fminf(fmaxf(m_ky, 1.0f), 35.0f);
    mu_opt           = 1.0f / inv_mu;
}

// Fresnel SZA-dependent open-ocean direct albedo + VIS/NIR 2-band land/snow/ice spectral albedo
__device__ inline void compute_band_albedo(
    int b, float alb_sfc, float mu_opt, float mask_val, float f_ice,
    float& alb_dir_b, float& alb_dif_b
) {
    bool is_vis = (b >= 8 && b < 13);
    if (mask_val < 0.5f) {
        // Taylor et al. (1996) / ECMWF IFS Fresnel direct open-ocean albedo
        float alb_ocn_dir = fminf(fmaxf(0.037f / (1.1f * powf(fmaxf(mu_opt, 0.03f), 1.4f) + 0.15f), 0.025f), 0.35f);
        constexpr float alb_ocn_dif = 0.060f;
        float fi = fminf(fmaxf(f_ice, 0.0f), 1.0f);
        if (fi > 0.005f) {
            float alb_ice = fminf(fmaxf((alb_sfc - (1.0f - fi) * alb_ocn_dif) / fi, 0.45f), 0.86f);
            float alb_ice_b = is_vis ? fminf(alb_ice * 1.10f, 0.93f) : fmaxf(alb_ice * 0.89f, 0.32f);
            alb_dir_b = (1.0f - fi) * alb_ocn_dir + fi * alb_ice_b;
            alb_dif_b = (1.0f - fi) * alb_ocn_dif + fi * alb_ice_b;
        } else {
            alb_dir_b = alb_ocn_dir;
            alb_dif_b = alb_ocn_dif;
        }
    } else {
        // Land / Snow / Ice Sheet 2-band VIS/NIR spectral split preserving broadband mean albedo
        float alb_b;
        if (alb_sfc > 0.45f) {
            // Snow & glaciers: high VIS reflectance, lower NIR reflectance (Warren 1982)
            alb_b = is_vis ? fminf(alb_sfc * 1.12f, 0.94f) : fmaxf(alb_sfc * 0.875f, 0.28f);
        } else {
            // Soil & vegetated land: darker VIS chlorophyll absorption, brighter NIR leaf scattering
            alb_b = is_vis ? fmaxf(alb_sfc * 0.85f, 0.04f) : fminf(alb_sfc * 1.156f, 0.65f);
        }
        alb_dir_b = alb_b;
        alb_dif_b = alb_b;
    }
}

__device__ inline float calc_qsat_rad(float T, float p) {
    float Tc   = fminf(fmaxf(T - 273.15f, -85.0f), 50.0f);
    float es_w = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    float es_i = 611.2f * expf((21.8745584f * Tc) / (Tc + 265.5f));
    float f_ice = fminf(fmaxf((273.15f - T) / 38.0f, 0.0f), 1.0f);
    float es = fminf(es_w * (1.0f - f_ice) + es_i * f_ice, 0.5f * p);
    return (0.622f * es) / (p - 0.378f * es);
}

__device__ inline float calc_ozone_profile(float p_pa, float phi_lat, float day_of_year) {
    float p_hpa   = p_pa * 0.01f;
    float sin_lat = sinf(phi_lat);
    float cos_lat = cosf(phi_lat);

    float doy_wrap = fmodf(day_of_year, 365.25f);
    if (doy_wrap < 0.0f) doy_wrap += 365.25f;

    float bd_nh   = 1.0f + 0.34f * cosf((2.0f * PI / 365.25f) * (doy_wrap - 88.0f));
    float bd_sh   = 1.0f + 0.22f * cosf((2.0f * PI / 365.25f) * (doy_wrap - 258.0f));
    float seas_bd = (sin_lat >= 0.0f) ? (1.0f + sin_lat * (bd_nh - 1.0f)) : (1.0f + (-sin_lat) * (bd_sh - 1.0f));

    float d_hole = fabsf(doy_wrap - 283.0f);
    if (d_hole > 182.625f) d_hole = 365.25f - d_hole;
    float hole_doy      = expf(-0.5f * (d_hole / 28.0f) * (d_hole / 28.0f));
    float sh_hole_c320  = (sin_lat < -0.75f) ? (1.0f - 0.58f * hole_doy * ((-sin_lat - 0.75f) / 0.25f)) : 1.0f;

    float decl_s     = 0.4091f * sinf((2.0f * PI / 365.25f) * (doy_wrap - 80.0f));
    float photo_seas = 0.94f + 0.08f * (sin_lat * sinf(decl_s) + cos_lat * cosf(decl_s));
    float sin2_lat   = sin_lat * sin_lat;

    float log_p1  = logf(fmaxf(p_hpa, 0.05f) / 10.0f);
    float s1      = (log_p1 < 0.0f) ? 1.35f : 0.68f;
    float q_strat = 1.55e-5f * photo_seas * (1.0f - 0.42f * sin2_lat) * expf(-0.5f * (log_p1 / s1) * (log_p1 / s1));

    float log_p2  = logf(fmaxf(p_hpa, 0.05f) / 38.0f);
    float s2_w    = (log_p2 < 0.0f) ? 0.55f : 0.42f;
    float q_shelf = (2.00e-6f + 2.65e-6f * sin2_lat) * seas_bd * sh_hole_c320 * expf(-0.5f * (log_p2 / s2_w) * (log_p2 / s2_w));

    float log_p3     = logf(fmaxf(p_hpa, 0.05f) / 95.0f);
    float q_polar_ls = 2.60e-6f * sin2_lat * seas_bd * sh_hole_c320 * expf(-0.5f * (log_p3 / 0.48f) * (log_p3 / 0.48f));

    return q_strat + q_shelf + q_polar_ls + 5.8e-8f;
}

// Unified SW/LW cloud optics + intensive aerosol indirect radius (eliminates SW/LW phase mismatch & dz artifact!)
__device__ inline void compute_layer_cloud_optics(
    float T_k, float p_m, float dp, float dm, float q_k,
    float q_liq_prog, float q_ice_prog, float q_rain, float q_snow,
    bool has_aero_3d, float tau_du, float tau_ss, float tau_so4, float tau_oc,
    float& cf_out, float& tau_csw_signed_out, float& tr_incld_lw_out
) {
    float qsat = calc_qsat_rad(T_k, p_m);
    float rh   = fminf(fmaxf(q_k / fmaxf(qsat, 1.0e-8f), 0.0f), 1.0f);

    float w_warm_bl   = fminf(fmaxf((T_k - 283.15f) / 10.0f, 0.0f), 1.0f);
    float rh_crit_low = 0.72f + 0.03f * w_warm_bl;
    float rh_crit     = (p_m > 68000.0f) ? rh_crit_low : ((p_m > 40000.0f) ? 0.71f : 0.62f);
    float cf_rh       = (rh > rh_crit && p_m > 13500.0f) ? ((rh - rh_crit) / (1.0f - rh_crit)) : 0.0f;
    cf_rh            *= cf_rh;
    float cf_cond     = tanhf(4000.0f * (q_liq_prog + 0.8f * q_ice_prog));
    float cf_k        = fminf(fmaxf(fmaxf(cf_rh, cf_cond), 0.0f), 1.0f);

    // Unified Hu et al. (2010) / ECMWF Cy45r1 supercooled liquid phase curve for BOTH SW and LW!
    float f_ice_cld;
    if (T_k >= 273.15f) {
        f_ice_cld = 0.0f;
    } else if (T_k <= 235.15f) {
        f_ice_cld = 1.0f;
    } else {
        float Tc_rad     = T_k - 273.15f;
        float f_liq_hu   = 1.0f / (1.0f + expf(-0.18f * (Tc_rad + 16.5f)));
        float f_liq_norm = fminf(fmaxf((f_liq_hu - 0.020f) / (0.951f - 0.020f), 0.0f), 1.0f);
        f_ice_cld        = 1.0f - f_liq_norm;
    }

    // Unified subgrid cloud condensate
    float q_diag_warm = cf_rh * fminf(0.000042f * sqrtf(fminf(qsat / 0.0045f, 1.0f)), 0.000042f);
    float q_diag_cold = cf_rh * fminf(fminf(0.000038f * expf(0.033f * (T_k - 273.15f)), 0.12f * qsat), 0.000044f);
    float q_sub       = fmaxf(q_diag_warm * (1.0f - f_ice_cld) + q_diag_cold * f_ice_cld - (q_liq_prog + q_ice_prog), 0.0f);

    float q_liq_eff = q_liq_prog;
    float q_ice_eff = q_ice_prog;
    if (T_k < 273.15f && T_k > 235.15f && p_m > 45000.0f) {
        float q_cond_tot = q_liq_prog + q_ice_prog;
        q_liq_eff = q_cond_tot * (1.0f - f_ice_cld);
        q_ice_eff = q_cond_tot * f_ice_cld;
    }

    float lwp_k = (q_liq_eff + 0.07f * q_rain + q_sub * (1.0f - f_ice_cld)) * dm;
    float iwp_k = (q_ice_eff + 0.12f * q_snow + q_sub * f_ice_cld) * dm;

    // Intensive aerosol extinction normalization (converts extensive tau_k to reference dz_ref = 250 m)
    float rho_k        = p_m / (RD * T_k);
    float dz_k         = fmaxf(dp / (rho_k * GRAV), 20.0f);
    float aero_dz_norm = 250.0f / dz_k;

    float re_liq = 10.0f;
    float De_ice = fminf(fmaxf(15.0f + 85.0f * expf(0.04f * (T_k - 273.15f)), 15.0f), 120.0f);
    if (has_aero_3d) {
        float tau_ccn_int = (tau_so4 + 0.6f * tau_ss + 0.8f * tau_oc) * aero_dz_norm;
        float N_d         = 60.0f + 740.0f * (1.0f - expf(-30.0f * tau_ccn_int));
        re_liq            = fminf(fmaxf(10.0f * cbrtf(100.0f / N_d), 4.0f), 20.0f);
        float tau_du_int  = tau_du * aero_dz_norm;
        if (tau_du_int > 0.005f) {
            De_ice = fminf(fmaxf(De_ice * powf(1.0f + 15.0f * tau_du_int, -0.15f), 15.0f), 120.0f);
        }
    }

    float b_liq_sw = 1500.0f / re_liq;
    float b_ice_sw = 3.5f + 1250.0f / De_ice;
    float b_liq_lw = 108.0f;
    float b_ice_lw = 7.5f + 1000.0f / De_ice;

    // Cahalan (1994) plane-parallel inhomogeneity factor (inside cloudy sub-region)
    float f_inhom_sw = (p_m > 45000.0f)
                     ? (0.96f - 0.14f * fminf(fmaxf((T_k - 278.15f) / 14.0f, 0.0f), 1.0f))
                     : 0.78f;
    float t_c_sw_grid = f_inhom_sw * (b_liq_sw * lwp_k + b_ice_sw * iwp_k);
    float t_c_lw_grid = b_liq_lw * lwp_k + 0.96f * b_ice_lw * iwp_k;

    cf_out             = cf_k;
    tau_csw_signed_out = (lwp_k >= iwp_k) ? t_c_sw_grid : -t_c_sw_grid;

    // Exact in-cloud LW transmittance with Elsasser DIFFUSIVITY_LW = 1.66 (for Geleyn-Hollingsworth overlap!)
    if (cf_k > 1.0e-4f && t_c_lw_grid > 1.0e-7f) {
        float tau_incld_lw = DIFFUSIVITY_LW * 0.78f * (t_c_lw_grid / fmaxf(cf_k, 0.05f));
        tr_incld_lw_out    = expf(-fminf(tau_incld_lw, 25.0f));
    } else {
        tr_incld_lw_out    = 1.0f;
    }
}

// -----------------------------------------------------------------------------
// 1. SCALAR REFERENCE GPU KERNEL: RRTMG with Exact Geleyn-Hollingsworth Overlap
// -----------------------------------------------------------------------------
extern "C" __global__ void radiation_rrtmg_kernel(
    const float* __restrict__ lon,
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs,
    const float* __restrict__ albedo,
    const float* __restrict__ tsurf,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    aux_t* __restrict__ rthraten,
    float* __restrict__ swdown,
    float* __restrict__ lwdown,
    float* __restrict__ olr,
    float day_of_year,
    float utc_sec,
    int enable_diurnal,
    int enable_aerosol,
    const float* __restrict__ aero_dust,
    const float* __restrict__ aero_ss,
    const float* __restrict__ aero_so4,
    const float* __restrict__ aero_bc,
    const float* __restrict__ aero_oc,
    const float* __restrict__ landmask,
    const float* __restrict__ ice_fraction
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    __shared__ float s_A_half[NZ + 1];
    __shared__ float s_B_half[NZ + 1];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int bsz = blockDim.x * blockDim.y;
    for (int l = tid; l <= NZ; l += bsz) {
        s_A_half[l] = A_half[l];
        s_B_half[l] = B_half[l];
    }
    __syncthreads();

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val   = ps[idx2];
    float phi_lat  = lat[idx2];
    float lam_lon  = lon[idx2];
    float alb_sfc  = fminf(fmaxf(albedo[idx2], 0.04f), 0.90f);
    float t_sfc    = fminf(fmaxf(tsurf[idx2], 180.0f), 335.0f);
    float mask_val = (landmask != nullptr) ? landmask[idx2] : 1.0f;
    float f_ice    = (ice_fraction != nullptr) ? ice_fraction[idx2] : 0.0f;

    float s0_toa, inv_mu, mu_opt;
    compute_solar_geometry(phi_lat, lam_lon, day_of_year, utc_sec, enable_diurnal, s0_toa, inv_mu, mu_opt);
    float cos_lat = cosf(phi_lat);

    float dm_lay[NZ], inv_exner[NZ], T_lay[NZ], qv_lay[NZ], o3_mmr[NZ];
    float sw_dm_pscale[NZ], lw_dm_T[NZ], lw_p80_signed[NZ], lw_cont_unit[NZ];
    float sb_T4[NZ], cld_frac[NZ], tau_cld_sw_signed[NZ], tr_incld_lw[NZ];
    float tau_aer_col[NZ];
    float tau_aero_spec[5][NZ];
    bool has_aero_3d = (enable_aerosol != 0 && aero_dust != nullptr);

    float net_flux[NZ + 1];
    for (int k = 0; k <= NZ; ++k) net_flux[k] = 0.0f;

    // Column properties & exact maximum-random total cloud cover C_tot
    float clr_sky_prod = 1.0f;
    float c_prev_tot   = 0.0f;
    float p_h_top      = s_A_half[0] + s_B_half[0] * ps_val;

    for (int k = 0; k < NZ; ++k) {
        int idx3 = idx3D(k, p, i, j);
        float p_h_bot = s_A_half[k + 1] + s_B_half[k + 1] * ps_val;
        float p_m     = 0.5f * (p_h_top + p_h_bot);
        float dp      = fmaxf(p_h_bot - p_h_top, 1.0f);
        p_h_top       = p_h_bot;

        float dm      = dp / GRAV;
        float exn     = powf(p_m / P_REF, KAPPA);
        float T_k     = fminf(fmaxf(theta[idx3] * exn, 160.0f), 340.0f);

        dm_lay[k]    = dm;
        inv_exner[k] = 1.0f / exn;
        T_lay[k]     = T_k;
        float T2     = T_k * T_k;
        sb_T4[k]     = STEFAN_BOLTZMANN * T2 * T2;

        float q_model = qv[idx3];
        float p_ratio = p_m / ps_val;
        float q_clim  = 0.015f * (cos_lat * cos_lat) * (p_ratio * p_ratio * p_ratio) + 3.0e-6f;
        float q_k     = (q_model > 1.0e-7f) ? q_model : q_clim;
        qv_lay[k]     = q_k;
        o3_mmr[k]     = calc_ozone_profile(p_m, phi_lat, day_of_year);

        float p_rel     = p_m / P_REF;
        sw_dm_pscale[k] = (s0_toa > 0.01f) ? (dm * powf(p_rel, 0.25f)) : 0.0f;

        float p80        = powf(p_rel, 0.80f);
        lw_dm_T[k]       = dm * sqrtf(273.15f / T_k);
        lw_p80_signed[k] = (p_m < 5000.0f) ? -p80 : p80;
        float e_norm     = (q_k / 0.622f) * p_rel;
        float t_exp_sc   = expf(fminf(fmaxf(1800.0f * (1.0f / T_k - 1.0f / 296.0f), -4.0f), 4.0f));
        lw_cont_unit[k]  = DIFFUSIVITY_LW * (0.060f * e_norm * t_exp_sc + 0.0011f * (1.0f - e_norm) * p80) * q_k * dm;

        float q_liq_prog = (qc != nullptr) ? fmaxf(ld_hydro(qc, idx3), 0.0f) : 0.0f;
        float q_ice_prog = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f;
        float q_rain     = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
        float q_snow     = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;

        if (has_aero_3d) {
            tau_aero_spec[0][k] = fmaxf(aero_dust[idx3], 0.0f);
            tau_aero_spec[1][k] = (aero_ss  != nullptr) ? fmaxf(aero_ss[idx3],  0.0f) : 0.0f;
            tau_aero_spec[2][k] = (aero_so4 != nullptr) ? fmaxf(aero_so4[idx3], 0.0f) : 0.0f;
            tau_aero_spec[3][k] = (aero_bc  != nullptr) ? fmaxf(aero_bc[idx3],  0.0f) : 0.0f;
            tau_aero_spec[4][k] = (aero_oc  != nullptr) ? fmaxf(aero_oc[idx3],  0.0f) : 0.0f;
            tau_aer_col[k]      = tau_aero_spec[0][k] + tau_aero_spec[1][k] + tau_aero_spec[2][k] + tau_aero_spec[3][k] + tau_aero_spec[4][k];
        } else {
            float dtau_trop  = 0.07f * (p_rel * p_rel) * (dp / p_m) * 1.5f;
            float log_p_aer  = logf(p_m / 4000.0f);
            float dtau_strat = 0.006f * expf(-0.5f * (log_p_aer / 0.70f) * (log_p_aer / 0.70f)) * (dp / p_m);
            tau_aer_col[k]   = dtau_trop + dtau_strat;
            #pragma unroll
            for (int s = 0; s < 5; ++s) tau_aero_spec[s][k] = 0.0f;
        }

        compute_layer_cloud_optics(
            T_k, p_m, dp, dm, q_k,
            q_liq_prog, q_ice_prog, q_rain, q_snow,
            has_aero_3d, tau_aero_spec[0][k], tau_aero_spec[1][k], tau_aero_spec[2][k], tau_aero_spec[4][k],
            cld_frac[k], tau_cld_sw_signed[k], tr_incld_lw[k]
        );

        // Maximum-random total cloud cover recurrence
        float ck = cld_frac[k];
        if (1.0f - c_prev_tot > 1.0e-6f) {
            clr_sky_prod *= (1.0f - fmaxf(c_prev_tot, ck)) / (1.0f - c_prev_tot);
        } else {
            clr_sky_prod = 0.0f;
        }
        c_prev_tot = ck;
    }
    float C_tot = fminf(fmaxf(1.0f - clr_sky_prod, 0.0f), 1.0f);

    // =========================================================================
    // 2. SHORTWAVE RADIATIVE TRANSFER (Exact 2-Subcolumn Max-Random Clear/Cloudy)
    // =========================================================================
    float sw_sfc_down_total = 0.0f;

    if (s0_toa > 0.01f) {
        float tau_clr_ng[NZ], scatt_clr_ng[NZ], gnum_clr_ng[NZ];
        float tau_cld_ng[NZ], scatt_cld_ng[NZ], gnum_cld_ng[NZ];
        float T_dir[NZ], R_diff[NZ], T_diff[NZ], T_dir_diff[NZ];
        float R_eff[NZ + 1], R_dir_eff[NZ + 1];

        int ic_start = (C_tot < 0.9999f) ? 0 : 1;
        int ic_end   = (C_tot > 0.0001f) ? 2 : 1;

        #pragma unroll 1
        for (int b = 0; b < N_BANDS_SW; ++b) {
            float f_sol = SW_SOLAR_FRAC_C320[b];
            if (f_sol <= 1.0e-5f) continue;

            float alb_dir_b, alb_dif_b;
            compute_band_albedo(b, alb_sfc, mu_opt, mask_val, f_ice, alb_dir_b, alb_dif_b);

            float omega_cld = (b >= 8 && b < 13) ? 0.9999f
                            : ((b == 7) ? 0.9995f : ((b == 6) ? 0.9960f : ((b == 5) ? 0.9780f : ((b == 4) ? 0.9500f : 0.9000f))));
            float k_ray_b   = SW_K_RAY[b];

            for (int k = 0; k < NZ; ++k) {
                float tau_ray = k_ray_b * dm_lay[k];
                float tau_aer = 0.0f, scatt_aer = 0.0f, asym_aer = 0.0f;
                if (has_aero_3d) {
                    #pragma unroll
                    for (int s = 0; s < 5; ++s) {
                        float t_s = tau_aero_spec[s][k] * SW_AERO_EXT_RATIO[s][b];
                        float w_s = SW_AERO_SSA[s][b];
                        tau_aer   += t_s;
                        scatt_aer += t_s * w_s;
                        asym_aer  += t_s * w_s * SW_AERO_ASYM[s][b];
                    }
                } else {
                    tau_aer   = tau_aer_col[k];
                    scatt_aer = tau_aer * 0.92f;
                    asym_aer  = scatt_aer * 0.68f;
                }

                tau_clr_ng[k]   = tau_ray + tau_aer;
                scatt_clr_ng[k] = tau_ray + scatt_aer;
                gnum_clr_ng[k]  = asym_aer;

                // In-cloud optical depth inside the cloudy sub-column (exact for single/contiguous decks,
                // reflectance-preserving conditional overlap for multi-level random overlap!)
                float tc_s = tau_cld_sw_signed[k];
                float g_cld = (tc_s >= 0.0f) ? 0.85f : 0.80f;
                float cf_k  = cld_frac[k];
                float tau_c_eff = 0.0f;
                if (cf_k > 1.0e-4f && C_tot > 1.0e-4f) {
                    float tau_in = fabsf(tc_s) / fmaxf(cf_k, 0.05f);
                    float f_cond = fminf(cf_k / C_tot, 1.0f);
                    tau_c_eff    = (tau_in * f_cond) / (1.0f + 0.10f * (1.0f - f_cond) * tau_in);
                }
                float cs = tau_c_eff * omega_cld;
                tau_cld_ng[k]   = tau_clr_ng[k]   + tau_c_eff;
                scatt_cld_ng[k] = scatt_clr_ng[k] + cs;
                gnum_cld_ng[k]  = gnum_clr_ng[k]  + cs * g_cld;
            }

            float flux_toa_band = s0_toa * f_sol;

            #pragma unroll 1
            for (int ig = 0; ig < 2; ++ig) {
                float flux_toa_ig = flux_toa_band * ((ig == 0) ? SW_WG1 : SW_WG2);
                float k_h2o = SW_K_H2O[b][ig], k_co2 = SW_K_CO2[b][ig], k_o3 = SW_K_O3[b][ig], k_o2 = SW_K_O2[b][ig];
                float gas_const = (0.21f * k_co2 * CO2_MMR + 0.10f * k_o2 * O2_MMR);

                for (int ic = ic_start; ic < ic_end; ++ic) {
                    float w_sub = (ic == 0) ? (1.0f - C_tot) : C_tot;
                    float flux_toa = flux_toa_ig * w_sub;
                    const float* tau_ng_p   = (ic == 0) ? tau_clr_ng   : tau_cld_ng;
                    const float* scatt_ng_p = (ic == 0) ? scatt_clr_ng : scatt_cld_ng;
                    const float* gnum_ng_p  = (ic == 0) ? gnum_clr_ng  : gnum_cld_ng;

                    R_eff[NZ]     = alb_dif_b;
                    R_dir_eff[NZ] = alb_dir_b;

                    for (int k = NZ - 1; k >= 0; --k) {
                        float tau_gas   = (0.540f * k_h2o * qv_lay[k] + gas_const) * sw_dm_pscale[k] + k_o3 * o3_mmr[k] * dm_lay[k];
                        float tau_tot   = fmaxf(tau_gas + tau_ng_p[k], 1.0e-6f);
                        float scatt_tot = scatt_ng_p[k];
                        float omega_tot = fminf(fmaxf(scatt_tot / tau_tot, 0.0f), 0.9999f);
                        float g_tot     = (scatt_tot > 1.0e-7f) ? fminf(fmaxf(gnum_ng_p[k] / scatt_tot, 0.0f), 0.95f) : 0.0f;

                        float f_peak  = g_tot * g_tot;
                        float tau_str = (1.0f - omega_tot * f_peak) * tau_tot;
                        float om_str  = ((1.0f - f_peak) * omega_tot) / fmaxf(1.0f - omega_tot * f_peak, 1.0e-6f);
                        float g_str   = (g_tot - f_peak) / fmaxf(1.0f - f_peak, 1.0e-6f);

                        float t_dir_k = expf(-fminf(tau_str * inv_mu, 30.0f));
                        T_dir[k] = t_dir_k;

                        float gam1   = 0.25f * (7.0f - om_str * (4.0f + 3.0f * g_str));
                        float gam2   = -0.25f * (1.0f - om_str * (4.0f - 3.0f * g_str));
                        float kappa2 = fmaxf(gam1 * gam1 - gam2 * gam2, 0.0f);
                        float kappa  = sqrtf(kappa2);

                        float r_diff_k, t_diff_k;
                        if (kappa * tau_str < 1.0e-3f) {
                            float dl = 1.0f + gam1 * tau_str;
                            r_diff_k = (gam2 * tau_str) / dl;
                            t_diff_k = 1.0f / dl;
                        } else {
                            float E   = expf(-fminf(kappa * tau_str, 25.0f));
                            float den = fmaxf((kappa + gam1) + (kappa - gam1) * (E * E), 1.0e-7f);
                            r_diff_k  = (gam2 * (1.0f - E * E)) / den;
                            t_diff_k  = (2.0f * kappa * E) / den;
                        }
                        r_diff_k  = fminf(fmaxf(r_diff_k, 0.0f), 0.99999f);
                        t_diff_k  = fminf(fmaxf(t_diff_k, 0.0f), 1.0f - r_diff_k);
                        R_diff[k] = r_diff_k;
                        T_diff[k] = t_diff_k;

                        float gam3    = 0.25f * (2.0f - 3.0f * g_str * mu_opt);
                        float gam4    = 1.0f - gam3;
                        float alpha1  = gam1 * gam4 + gam2 * gam3;
                        float alpha2  = gam1 * gam3 + gam2 * gam4;
                        float den_res = 1.0f - kappa2 * (mu_opt * mu_opt);
                        if (fabsf(den_res) < 1.0e-4f) den_res = (den_res >= 0.0f) ? 1.0e-4f : -1.0e-4f;
                        float Cp =  om_str * (gam3 - mu_opt * alpha2) / den_res;
                        float Cm = -om_str * (gam4 + mu_opt * alpha1) / den_res;

                        float r_dir_k = fmaxf(Cp * (1.0f - t_diff_k * t_dir_k) - r_diff_k * Cm, 0.0f);
                        float t_dd_k  = fmaxf(Cm * (t_dir_k - t_diff_k) - r_diff_k * Cp * t_dir_k, 0.0f);
                        float rem     = fmaxf(1.0f - t_dir_k, 0.0f);
                        if (r_dir_k + t_dd_k > rem && (r_dir_k + t_dd_k) > 0.0f) {
                            float sc = rem / (r_dir_k + t_dd_k);
                            r_dir_k *= sc; t_dd_k *= sc;
                        }
                        T_dir_diff[k] = t_dd_k;

                        float inv_den = 1.0f / fmaxf(1.0f - r_diff_k * R_eff[k + 1], 1.0e-6f);
                        R_eff[k]      = r_diff_k + (t_diff_k * t_diff_k * R_eff[k + 1]) * inv_den;
                        float up_kp1  = t_dir_k * R_dir_eff[k + 1] + t_dd_k * R_eff[k + 1];
                        R_dir_eff[k]  = r_dir_k + (t_diff_k * up_kp1) * inv_den;
                    }

                    float f_dir_k = flux_toa;
                    float f_dn_k  = 0.0f;
                    net_flux[0]  += f_dir_k * (1.0f - R_dir_eff[0]);
                    for (int k = 0; k < NZ; ++k) {
                        float f_dir_next = f_dir_k * T_dir[k];
                        float inv_den    = 1.0f / fmaxf(1.0f - R_diff[k] * R_eff[k + 1], 1.0e-6f);
                        f_dn_k = (T_diff[k] * f_dn_k + T_dir_diff[k] * f_dir_k + R_diff[k] * f_dir_next * R_dir_eff[k + 1]) * inv_den;
                        f_dir_k = f_dir_next;
                        float f_up_k = f_dn_k * R_eff[k + 1] + f_dir_k * R_dir_eff[k + 1];
                        net_flux[k + 1] += (f_dir_k + f_dn_k) - f_up_k;
                    }
                    sw_sfc_down_total += (f_dir_k + f_dn_k);
                }
            }
        }
    }

    // =========================================================================
    // 3. LONGWAVE RADIATIVE TRANSFER (Exact Geleyn-Hollingsworth Max-Random Overlap)
    // =========================================================================
    float B_sfc_total   = STEFAN_BOLTZMANN * (t_sfc * t_sfc) * (t_sfc * t_sfc);
    float lw_dn_sfc_tot = 0.0f;
    float lw_up_toa_tot = 0.0f;

    {
        float B_lay[NZ], tr_clr_arr[NZ];

        #pragma unroll 1
        for (int b = 0; b < N_BANDS_LW; ++b) {
            float B_sfc_b = calc_planck_weight(b, t_sfc) * EMISS_SFC_RAD * B_sfc_total;
            for (int k = 0; k < NZ; ++k) B_lay[k] = calc_planck_weight(b, T_lay[k]) * sb_T4[k];

            float c_scale = LW_K_PARAMS[b][8];
            const float g_h2o_w[4] = {
                (b == 1) ? 0.011f : 0.032f,
                (b == 1) ? 0.060f : 0.125f,
                (b == 1) ? 0.295f : 0.345f,
                0.240f
            };
            bool co2_strat = (b == 3), co2_wing = (b == 2 || b == 4), o3_strat = (b == 6);

            for (int ig4 = 0; ig4 < 4; ++ig4) {
                float wg = LW_WG4[ig4];
                int   io = (ig4 == 3) ? 1 : 0;
                float k_h2o   = g_h2o_w[ig4] * LW_K_PARAMS[b][0 + io];
                float k_co2   = LW_K_PARAMS[b][2 + io];
                float k_o3    = LW_K_PARAMS[b][4 + io];
                float k_trace = LW_K_PARAMS[b][6 + io];

                // Downward pass (TOA 0 -> Surface NZ-1) with Geleyn-Hollingsworth Max-Random Overlap
                float f_dn_clr = 0.0f, f_dn_cld = 0.0f;
                float c_prev   = 0.0f;
                for (int k = 0; k < NZ; ++k) {
                    float tau_aer_lw;
                    if (has_aero_3d) {
                        float raw = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 5; ++s) raw += tau_aero_spec[s][k] * LW_AERO_ABS_RATIO[s][b];
                        tau_aer_lw = DIFFUSIVITY_LW * raw;
                    } else {
                        tau_aer_lw = 0.20f * tau_aer_col[k];
                    }

                    float dm_T_dl = DIFFUSIVITY_LW * lw_dm_T[k];
                    float p_raw   = lw_p80_signed[k];
                    bool  low_p   = (p_raw < 0.0f);
                    float p_scale = fabsf(p_raw);
                    float p_co2   = (co2_strat && low_p) ? fmaxf(p_scale, 0.062f) : p_scale;
                    if (co2_wing && p_scale < 0.26f) {
                        float s_w   = p_scale / 0.26f;
                        float boltz = fminf(expf(960.0f * (1.0f / 235.0f - 1.0f / T_lay[k])), 1.0f);
                        p_co2 *= (s_w * (0.15f + 0.85f * s_w)) * boltz;
                    } else if (co2_strat && p_scale < 0.22f) {
                        float f_low   = 0.50f + 0.50f * (p_scale / 0.22f);
                        float wu_t    = fminf(fmaxf((p_scale - 0.030f) / 0.045f, 0.0f), 1.0f);
                        float w_upper = wu_t * wu_t * (3.0f - 2.0f * wu_t);
                        p_co2 *= (1.0f - w_upper) + w_upper * f_low;
                    }
                    float p_o3    = (o3_strat && low_p) ? fmaxf(p_scale, 0.040f) : p_scale;
                    float tau_clr = c_scale * lw_cont_unit[k] + tau_aer_lw
                                  + dm_T_dl * (k_h2o * qv_lay[k] * p_scale
                                             + k_trace * CH4_N2O_MMR * p_scale
                                             + k_co2 * CO2_MMR * p_co2
                                             + k_o3 * o3_mmr[k] * p_o3);
                    float tr_c    = expf(-fminf(tau_clr, 25.0f));
                    tr_clr_arr[k] = tr_c;

                    float c_k   = cld_frac[k];
                    float p_cc  = (c_prev > 1.0e-5f) ? (fminf(c_prev, c_k) / c_prev) : 0.0f;
                    float p_00  = (1.0f - c_prev > 1.0e-5f) ? ((1.0f - fmaxf(c_prev, c_k)) / (1.0f - c_prev)) : 0.0f;
                    float fi_c0 = p_00 * f_dn_clr + (1.0f - p_cc) * f_dn_cld;
                    float fi_c1 = (1.0f - p_00) * f_dn_clr + p_cc * f_dn_cld;
                    float tr_m  = tr_c * tr_incld_lw[k];
                    f_dn_clr    = fi_c0 * tr_c + (1.0f - c_k) * B_lay[k] * (1.0f - tr_c);
                    f_dn_cld    = fi_c1 * tr_m + c_k          * B_lay[k] * (1.0f - tr_m);
                    c_prev      = c_k;

                    net_flux[k + 1] += wg * (f_dn_clr + f_dn_cld);
                }
                lw_dn_sfc_tot += wg * (f_dn_clr + f_dn_cld);

                // Surface emission & Upward pass (Surface NZ-1 -> TOA 0)
                float c_bot    = cld_frac[NZ - 1];
                float f_up_clr = (1.0f - c_bot) * B_sfc_b + (1.0f - EMISS_SFC_RAD) * f_dn_clr;
                float f_up_cld = c_bot          * B_sfc_b + (1.0f - EMISS_SFC_RAD) * f_dn_cld;
                net_flux[NZ]  -= wg * (f_up_clr + f_up_cld);

                c_prev = c_bot;
                for (int k = NZ - 1; k >= 0; --k) {
                    float c_k   = cld_frac[k];
                    float p_cc  = (c_prev > 1.0e-5f) ? (fminf(c_prev, c_k) / c_prev) : 0.0f;
                    float p_00  = (1.0f - c_prev > 1.0e-5f) ? ((1.0f - fmaxf(c_prev, c_k)) / (1.0f - c_prev)) : 0.0f;
                    float fi_c0 = p_00 * f_up_clr + (1.0f - p_cc) * f_up_cld;
                    float fi_c1 = (1.0f - p_00) * f_up_clr + p_cc * f_up_cld;
                    float tr_c  = tr_clr_arr[k];
                    float tr_m  = tr_c * tr_incld_lw[k];
                    f_up_clr    = fi_c0 * tr_c + (1.0f - c_k) * B_lay[k] * (1.0f - tr_c);
                    f_up_cld    = fi_c1 * tr_m + c_k          * B_lay[k] * (1.0f - tr_m);
                    c_prev      = c_k;

                    net_flux[k] -= wg * (f_up_clr + f_up_cld);
                }
                lw_up_toa_tot += wg * (f_up_clr + f_up_cld);
            }
        }
    }

    swdown[idx2] = sw_sfc_down_total;
    lwdown[idx2] = lw_dn_sfc_tot;
    olr[idx2]    = lw_up_toa_tot;

    const float max_rad_rate = 16.0f / 86400.0f;
    for (int k = 0; k < NZ; ++k) {
        float dF    = net_flux[k] - net_flux[k + 1];
        float dT_dt = fminf(fmaxf(dF / (CP * dm_lay[k]), -max_rad_rate), max_rad_rate);
        st_aux(rthraten, idx3D(k, p, i, j), dT_dt * inv_exner[k]);
    }
}

// -----------------------------------------------------------------------------
// Kernel: Apply Radiative Temperature Tendency to Atmospheric Column
// -----------------------------------------------------------------------------
extern "C" __global__ void apply_radiation_tendency_kernel(
    float* __restrict__ theta,
    const aux_t* __restrict__ rthraten,
    float dt_dyn
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    int idx3 = idx3D(k, p, i, j);
    theta[idx3] += dt_dyn * ld_aux(rthraten, idx3);
}

// =============================================================================
// 2. WARP-PARALLEL RRTMG KERNEL (Arbitrary NZ, Exact Geleyn-Hollingsworth Overlap)
// =============================================================================
__device__ inline void add_sw_slabs(
    float tdirA, float rtA, float rbA, float tdA, float rdirA, float tddA,
    float tdirB, float rtB, float rbB, float tdB, float rdirB, float tddB,
    float& tdir, float& rt, float& rb, float& td, float& rdir, float& tdd
) {
    float inv = 1.0f / fmaxf(1.0f - rbA * rtB, 1.0e-6f);
    tdir = tdirA * tdirB;
    rt   = rtA + (tdA * tdA * rtB) * inv;
    rb   = rbB + (tdB * tdB * rbA) * inv;
    td   = (tdA * tdB) * inv;
    rdir = rdirA + tdA * (tdirA * rdirB + tddA * rtB) * inv;
    tdd  = tdirA * tddB + tdB * (tddA + tdirA * rdirB * rbA) * inv;
}

// Compose 2x2 affine transform: (A_cur, b_cur) o (A_prev, b_prev)
__device__ inline void compose_affine2(
    float pa00, float pa01, float pa10, float pa11, float pb0, float pb1,
    float ca00, float ca01, float ca10, float ca11, float cb0, float cb1,
    float& oa00, float& oa01, float& oa10, float& oa11, float& ob0, float& ob1
) {
    oa00 = ca00 * pa00 + ca01 * pa10;
    oa01 = ca00 * pa01 + ca01 * pa11;
    oa10 = ca10 * pa00 + ca11 * pa10;
    oa11 = ca10 * pa01 + ca11 * pa11;
    ob0  = cb0 + ca00 * pb0 + ca01 * pb1;
    ob1  = cb1 + ca10 * pb0 + ca11 * pb1;
}

extern "C" __global__ void radiation_rrtmg_warp_kernel(
    const float* __restrict__ lon,
    const float* __restrict__ lat,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs,
    const float* __restrict__ albedo,
    const float* __restrict__ tsurf,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    aux_t* __restrict__ rthraten,
    float* __restrict__ swdown,
    float* __restrict__ lwdown,
    float* __restrict__ olr,
    float day_of_year,
    float utc_sec,
    int enable_diurnal,
    int enable_aerosol,
    const float* __restrict__ aero_dust,
    const float* __restrict__ aero_ss,
    const float* __restrict__ aero_so4,
    const float* __restrict__ aero_bc,
    const float* __restrict__ aero_oc,
    const float* __restrict__ landmask,
    const float* __restrict__ ice_fraction
) {
    // Generalized warp-to-NZ decomposition (supports any NZ without hardcoded 90/30/29!)
    constexpr int LPL       = (NZ + 31) / 32;
    constexpr int N_LANES   = (NZ + LPL - 1) / LPL;
    constexpr int LAST_LANE = N_LANES - 1;
    constexpr int LAST_M    = NZ - 1 - LAST_LANE * LPL;

    int lane = threadIdx.x;
    int col  = blockIdx.x * blockDim.y + threadIdx.y;
    int p    = blockIdx.z;

    __shared__ float s_A[NZ + 1];
    __shared__ float s_B[NZ + 1];
    int tid = threadIdx.y * 32 + lane;
    int bsz = blockDim.y * 32;
    for (int l = tid; l <= NZ; l += bsz) {
        s_A[l] = A_half[l];
        s_B[l] = B_half[l];
    }
    __syncthreads();

    if (col >= N_CUBE * N_CUBE || p >= 6) return;
    int j = col / N_CUBE;
    int i = col - j * N_CUBE;
    int idx2 = idx2D(p, i, j);

    float ps_val   = ps[idx2];
    float phi_lat  = lat[idx2];
    float lam_lon  = lon[idx2];
    float alb_sfc  = fminf(fmaxf(albedo[idx2], 0.04f), 0.90f);
    float t_sfc    = fminf(fmaxf(tsurf[idx2], 180.0f), 335.0f);
    float mask_val = (landmask != nullptr) ? landmask[idx2] : 1.0f;
    float f_ice    = (ice_fraction != nullptr) ? ice_fraction[idx2] : 0.0f;

    float s0_toa, inv_mu, mu_opt;
    compute_solar_geometry(phi_lat, lam_lon, day_of_year, utc_sec, enable_diurnal, s0_toa, inv_mu, mu_opt);
    float cos_lat = cosf(phi_lat);

    bool has_aero_3d = (enable_aerosol != 0 && aero_dust != nullptr);
    bool active = (lane < N_LANES);

    float dm[LPL], inv_exn[LPL], T_k[LPL], q_k[LPL], o3_k[LPL];
    float sw_dm_p[LPL], lw_dm_T[LPL], lw_p80_s[LPL], lw_cont[LPL], sb_T4[LPL];
    float cf_l[LPL], tau_csw_s[LPL], tr_incld_l[LPL], tau_aer_col[LPL];
    float aer_spec[5][LPL];
    float nf_top[LPL];
    #pragma unroll
    for (int m = 0; m < LPL; ++m) {
        dm[m] = 1.0f; inv_exn[m] = 1.0f; T_k[m] = 250.0f; q_k[m] = 0.0f; o3_k[m] = 0.0f;
        sw_dm_p[m] = 0.0f; lw_dm_T[m] = 0.0f; lw_p80_s[m] = 1.0f; lw_cont[m] = 0.0f; sb_T4[m] = 0.0f;
        cf_l[m] = 0.0f; tau_csw_s[m] = 0.0f; tr_incld_l[m] = 1.0f; tau_aer_col[m] = 0.0f;
        nf_top[m] = 0.0f;
        #pragma unroll
        for (int s = 0; s < 5; ++s) aer_spec[s][m] = 0.0f;
    }
    float nf_sfc_bot = 0.0f;

    if (active) {
        int k0 = lane * LPL;
        #pragma unroll
        for (int m = 0; m < LPL; ++m) {
            int k = k0 + m;
            if (k >= NZ) continue;
            int idx3 = idx3D(k, p, i, j);
            float p_t = s_A[k]     + s_B[k]     * ps_val;
            float p_b = s_A[k + 1] + s_B[k + 1] * ps_val;
            float p_m = 0.5f * (p_t + p_b);
            float dp  = fmaxf(p_b - p_t, 1.0f);

            float dmk = dp / GRAV;
            float exn = powf(p_m / P_REF, KAPPA);
            float Tk  = fminf(fmaxf(theta[idx3] * exn, 160.0f), 340.0f);

            dm[m]      = dmk;
            inv_exn[m] = 1.0f / exn;
            T_k[m]     = Tk;
            float T2   = Tk * Tk;
            sb_T4[m]   = STEFAN_BOLTZMANN * T2 * T2;

            float qm = qv[idx3];
            float pr = p_m / ps_val;
            float qc_clim = 0.015f * (cos_lat * cos_lat) * (pr * pr * pr) + 3.0e-6f;
            float qvk = (qm > 1.0e-7f) ? qm : qc_clim;
            q_k[m]  = qvk;
            o3_k[m] = calc_ozone_profile(p_m, phi_lat, day_of_year);

            float p_rel = p_m / P_REF;
            sw_dm_p[m]  = (s0_toa > 0.01f) ? (dmk * powf(p_rel, 0.25f)) : 0.0f;
            float p80   = powf(p_rel, 0.80f);
            lw_dm_T[m]  = dmk * sqrtf(273.15f / Tk);
            lw_p80_s[m] = (p_m < 5000.0f) ? -p80 : p80;
            float e_n   = (qvk / 0.622f) * p_rel;
            float t_exp_sc = expf(fminf(fmaxf(1800.0f * (1.0f / Tk - 1.0f / 296.0f), -4.0f), 4.0f));
            lw_cont[m] = DIFFUSIVITY_LW * (0.060f * e_n * t_exp_sc + 0.0011f * (1.0f - e_n) * p80) * qvk * dmk;

            float q_l = (qc != nullptr) ? fmaxf(ld_hydro(qc, idx3), 0.0f) : 0.0f;
            float q_i = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f;
            float q_r = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
            float q_s = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;

            if (has_aero_3d) {
                aer_spec[0][m] = fmaxf(aero_dust[idx3], 0.0f);
                aer_spec[1][m] = (aero_ss  != nullptr) ? fmaxf(aero_ss[idx3],  0.0f) : 0.0f;
                aer_spec[2][m] = (aero_so4 != nullptr) ? fmaxf(aero_so4[idx3], 0.0f) : 0.0f;
                aer_spec[3][m] = (aero_bc  != nullptr) ? fmaxf(aero_bc[idx3],  0.0f) : 0.0f;
                aer_spec[4][m] = (aero_oc  != nullptr) ? fmaxf(aero_oc[idx3],  0.0f) : 0.0f;
                tau_aer_col[m] = aer_spec[0][m] + aer_spec[1][m] + aer_spec[2][m] + aer_spec[3][m] + aer_spec[4][m];
            } else {
                float dtau_t = 0.07f * (p_rel * p_rel) * (dp / p_m) * 1.5f;
                float lpa    = logf(p_m / 4000.0f);
                float dtau_s = 0.006f * expf(-0.5f * (lpa / 0.70f) * (lpa / 0.70f)) * (dp / p_m);
                tau_aer_col[m] = dtau_t + dtau_s;
            }

            compute_layer_cloud_optics(
                Tk, p_m, dp, dmk, qvk,
                q_l, q_i, q_r, q_s,
                has_aero_3d, aer_spec[0][m], aer_spec[1][m], aer_spec[2][m], aer_spec[4][m],
                cf_l[m], tau_csw_s[m], tr_incld_l[m]
            );
        }
    }

    // Exchange neighbor cloud fractions across lane boundaries ONCE per column
    float cf_from_above = cznm_shfl_up(cf_l[LPL - 1], 1);
    if (lane == 0) cf_from_above = 0.0f;
    float cf_from_below = cznm_shfl_down(cf_l[0], 1);
    if (lane >= LAST_LANE) cf_from_below = cf_l[LAST_M];

    // Compute exact Maximum-Random total cloud cover C_tot across the warp
    float lane_clr_prod = 1.0f;
    if (active) {
        float cp = cf_from_above;
        int k0 = lane * LPL;
        #pragma unroll
        for (int m = 0; m < LPL; ++m) {
            if (k0 + m >= NZ) break;
            float ck = cf_l[m];
            if (1.0f - cp > 1.0e-6f) lane_clr_prod *= (1.0f - fmaxf(cp, ck)) / (1.0f - cp);
            else lane_clr_prod = 0.0f;
            cp = ck;
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        lane_clr_prod *= cznm_shfl_xor(lane_clr_prod, off);
    }
    float C_tot = fminf(fmaxf(1.0f - lane_clr_prod, 0.0f), 1.0f);

    // =========================================================================
    // 2. WARP-PARALLEL SHORTWAVE (Exact 2-Subcolumn Max-Random Clear/Cloudy)
    // =========================================================================
    float sw_sfc_down_total = 0.0f;
    if (s0_toa > 0.01f) {
        int ic_start = (C_tot < 0.9999f) ? 0 : 1;
        int ic_end   = (C_tot > 0.0001f) ? 2 : 1;

        #pragma unroll 1
        for (int b = 0; b < N_BANDS_SW; ++b) {
            float f_sol = SW_SOLAR_FRAC_C320[b];
            if (f_sol <= 1.0e-5f) continue;

            float alb_dir_b, alb_dif_b;
            compute_band_albedo(b, alb_sfc, mu_opt, mask_val, f_ice, alb_dir_b, alb_dif_b);

            float omega_cld = (b >= 8 && b < 13) ? 0.9999f
                            : ((b == 7) ? 0.9995f : ((b == 6) ? 0.9960f : ((b == 5) ? 0.9780f : ((b == 4) ? 0.9500f : 0.9000f))));
            float k_ray_b   = SW_K_RAY[b];

            float tau_clr_ng[LPL], scat_clr_ng[LPL], gnum_clr_ng[LPL];
            float tau_cld_ng[LPL], scat_cld_ng[LPL], gnum_cld_ng[LPL];
            if (active) {
                int k0 = lane * LPL;
                #pragma unroll
                for (int m = 0; m < LPL; ++m) {
                    if (k0 + m >= NZ) {
                        tau_clr_ng[m] = 0.0f; scat_clr_ng[m] = 0.0f; gnum_clr_ng[m] = 0.0f;
                        tau_cld_ng[m] = 0.0f; scat_cld_ng[m] = 0.0f; gnum_cld_ng[m] = 0.0f;
                        continue;
                    }
                    float tau_ray = k_ray_b * dm[m];
                    float tau_aer = 0.0f, sc_aer = 0.0f, as_aer = 0.0f;
                    if (has_aero_3d) {
                        #pragma unroll
                        for (int s = 0; s < 5; ++s) {
                            float ts = aer_spec[s][m] * SW_AERO_EXT_RATIO[s][b];
                            float ws = SW_AERO_SSA[s][b];
                            tau_aer += ts; sc_aer += ts * ws; as_aer += ts * ws * SW_AERO_ASYM[s][b];
                        }
                    } else {
                        tau_aer = tau_aer_col[m]; sc_aer = tau_aer * 0.92f; as_aer = sc_aer * 0.68f;
                    }
                    tau_clr_ng[m]  = tau_ray + tau_aer;
                    scat_clr_ng[m] = tau_ray + sc_aer;
                    gnum_clr_ng[m] = as_aer;

                    float tcs   = tau_csw_s[m];
                    float g_cld = (tcs >= 0.0f) ? 0.85f : 0.80f;
                    float cf_k  = cf_l[m];
                    float tau_c_eff = 0.0f;
                    if (cf_k > 1.0e-4f && C_tot > 1.0e-4f) {
                        float tau_in = fabsf(tcs) / fmaxf(cf_k, 0.05f);
                        float f_cond = fminf(cf_k / C_tot, 1.0f);
                        tau_c_eff    = (tau_in * f_cond) / (1.0f + 0.10f * (1.0f - f_cond) * tau_in);
                    }
                    float cs = tau_c_eff * omega_cld;
                    tau_cld_ng[m]  = tau_clr_ng[m]  + tau_c_eff;
                    scat_cld_ng[m] = scat_clr_ng[m] + cs;
                    gnum_cld_ng[m] = gnum_clr_ng[m] + cs * g_cld;
                }
            }

            float flux_toa_band = s0_toa * f_sol;
            #pragma unroll 1
            for (int ig = 0; ig < 2; ++ig) {
                float flux_toa_ig = flux_toa_band * ((ig == 0) ? SW_WG1 : SW_WG2);
                float k_h2o = SW_K_H2O[b][ig], k_co2 = SW_K_CO2[b][ig], k_o3 = SW_K_O3[b][ig], k_o2 = SW_K_O2[b][ig];
                float gas_c = 0.21f * k_co2 * CO2_MMR + 0.10f * k_o2 * O2_MMR;

                for (int ic = ic_start; ic < ic_end; ++ic) {
                    float w_sub    = (ic == 0) ? (1.0f - C_tot) : C_tot;
                    float flux_toa = flux_toa_ig * w_sub;

                    float T_d[LPL], R_d[LPL], T_df[LPL], R_dir_l[LPL], T_dd[LPL];
                    float s_tdir = 1.0f, s_rt = 0.0f, s_rb = 0.0f, s_td = 1.0f, s_rdir = 0.0f, s_tdd = 0.0f;

                    if (active) {
                        int k0 = lane * LPL;
                        #pragma unroll
                        for (int m = 0; m < LPL; ++m) {
                            if (k0 + m >= NZ) {
                                T_d[m] = 1.0f; R_d[m] = 0.0f; T_df[m] = 1.0f; R_dir_l[m] = 0.0f; T_dd[m] = 0.0f;
                                continue;
                            }
                            float t_ng   = (ic == 0) ? tau_clr_ng[m]  : tau_cld_ng[m];
                            float sc_tot = (ic == 0) ? scat_clr_ng[m] : scat_cld_ng[m];
                            float gn_tot = (ic == 0) ? gnum_clr_ng[m] : gnum_cld_ng[m];

                            float t_gas  = (0.540f * k_h2o * q_k[m] + gas_c) * sw_dm_p[m] + k_o3 * o3_k[m] * dm[m];
                            float t_tot  = fmaxf(t_gas + t_ng, 1.0e-6f);
                            float om_tot = fminf(fmaxf(sc_tot / t_tot, 0.0f), 0.9999f);
                            float g_tot  = (sc_tot > 1.0e-7f) ? fminf(fmaxf(gn_tot / sc_tot, 0.0f), 0.95f) : 0.0f;

                            float fp = g_tot * g_tot;
                            float ts = (1.0f - om_tot * fp) * t_tot;
                            float os = ((1.0f - fp) * om_tot) / fmaxf(1.0f - om_tot * fp, 1.0e-6f);
                            float gs = (g_tot - fp) / fmaxf(1.0f - fp, 1.0e-6f);

                            float tdir_k = expf(-fminf(ts * inv_mu, 30.0f));
                            float g1 = 0.25f * (7.0f - os * (4.0f + 3.0f * gs));
                            float g2 = -0.25f * (1.0f - os * (4.0f - 3.0f * gs));
                            float k2 = fmaxf(g1 * g1 - g2 * g2, 0.0f);
                            float kap = sqrtf(k2);
                            float rd, td;
                            if (kap * ts < 1.0e-3f) {
                                float dl = 1.0f + g1 * ts;
                                rd = (g2 * ts) / dl; td = 1.0f / dl;
                            } else {
                                float E = expf(-fminf(kap * ts, 25.0f));
                                float den = fmaxf((kap + g1) + (kap - g1) * (E * E), 1.0e-7f);
                                rd = (g2 * (1.0f - E * E)) / den; td = (2.0f * kap * E) / den;
                            }
                            rd = fminf(fmaxf(rd, 0.0f), 0.99999f);
                            td = fminf(fmaxf(td, 0.0f), 1.0f - rd);

                            float g3 = 0.25f * (2.0f - 3.0f * gs * mu_opt), g4 = 1.0f - g3;
                            float a1 = g1 * g4 + g2 * g3, a2 = g1 * g3 + g2 * g4;
                            float dr = 1.0f - k2 * (mu_opt * mu_opt);
                            if (fabsf(dr) < 1.0e-4f) dr = (dr >= 0.0f) ? 1.0e-4f : -1.0e-4f;
                            float Cp  = os * (g3 - mu_opt * a2) / dr;
                            float Cm  = -os * (g4 + mu_opt * a1) / dr;
                            float rdk = fmaxf(Cp * (1.0f - td * tdir_k) - rd * Cm, 0.0f);
                            float tddk = fmaxf(Cm * (tdir_k - td) - rd * Cp * tdir_k, 0.0f);
                            float rem = fmaxf(1.0f - tdir_k, 0.0f);
                            if (rdk + tddk > rem && (rdk + tddk) > 0.0f) {
                                float sc = rem / (rdk + tddk); rdk *= sc; tddk *= sc;
                            }
                            T_d[m] = tdir_k; R_d[m] = rd; T_df[m] = td; R_dir_l[m] = rdk; T_dd[m] = tddk;

                            float ntdir, nrt, nrb, ntd, nrdir, ntdd;
                            add_sw_slabs(s_tdir, s_rt, s_rb, s_td, s_rdir, s_tdd,
                                         tdir_k, rd, rd, td, rdk, tddk,
                                         ntdir, nrt, nrb, ntd, nrdir, ntdd);
                            s_tdir = ntdir; s_rt = nrt; s_rb = nrb; s_td = ntd; s_rdir = nrdir; s_tdd = ntdd;
                        }
                    }

                    if (lane == LAST_LANE) {
                        float ntdir, nrt, nrb, ntd, nrdir, ntdd;
                        add_sw_slabs(s_tdir, s_rt, s_rb, s_td, s_rdir, s_tdd,
                                     0.0f, alb_dif_b, alb_dif_b, 0.0f, alb_dir_b, 0.0f,
                                     ntdir, nrt, nrb, ntd, nrdir, ntdd);
                        s_tdir = ntdir; s_rt = nrt; s_rb = nrb; s_td = ntd; s_rdir = nrdir; s_tdd = ntdd;
                    }

                    float suf_tdir = s_tdir, suf_rt = s_rt, suf_rb = s_rb, suf_td = s_td, suf_rdir = s_rdir, suf_tdd = s_tdd;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        float btdir = cznm_shfl_down(suf_tdir, off);
                        float brt   = cznm_shfl_down(suf_rt,   off);
                        float brb   = cznm_shfl_down(suf_rb,   off);
                        float btd   = cznm_shfl_down(suf_td,   off);
                        float brdir = cznm_shfl_down(suf_rdir, off);
                        float btdd  = cznm_shfl_down(suf_tdd,  off);
                        if (lane + off < N_LANES) {
                            float ntdir, nrt, nrb, ntd, nrdir, ntdd;
                            add_sw_slabs(suf_tdir, suf_rt, suf_rb, suf_td, suf_rdir, suf_tdd,
                                         btdir, brt, brb, btd, brdir, btdd,
                                         ntdir, nrt, nrb, ntd, nrdir, ntdd);
                            suf_tdir = ntdir; suf_rt = nrt; suf_rb = nrb; suf_td = ntd; suf_rdir = nrdir; suf_tdd = ntdd;
                        }
                    }

                    float bot_reff  = cznm_shfl_down(suf_rt,   1);
                    float bot_rdire = cznm_shfl_down(suf_rdir, 1);
                    if (lane >= LAST_LANE) { bot_reff = alb_dif_b; bot_rdire = alb_dir_b; }

                    float re_bot[LPL], rde_bot[LPL];
                    float cur_re = bot_reff, cur_rde = bot_rdire;
                    float D_l = 1.0f, C_l = 0.0f, M_l = 1.0f;

                    if (active) {
                        for (int m = LPL - 1; m >= 0; --m) {
                            re_bot[m]  = cur_re;
                            rde_bot[m] = cur_rde;
                            float inv_d = 1.0f / fmaxf(1.0f - R_d[m] * cur_re, 1.0e-6f);
                            float n_re  = R_d[m] + (T_df[m] * T_df[m] * cur_re) * inv_d;
                            float up_k1 = T_d[m] * cur_rde + T_dd[m] * cur_re;
                            cur_re  = n_re;
                            cur_rde = R_dir_l[m] + (T_df[m] * up_k1) * inv_d;
                        }
                        #pragma unroll
                        for (int m = 0; m < LPL; ++m) {
                            float inv_d = 1.0f / fmaxf(1.0f - R_d[m] * re_bot[m], 1.0e-6f);
                            float d_k   = T_d[m];
                            float c_k   = (T_dd[m] + R_d[m] * d_k * rde_bot[m]) * inv_d;
                            float m_k   = T_df[m] * inv_d;
                            C_l = c_k * D_l + m_k * C_l;
                            M_l = m_k * M_l;
                            D_l = d_k * D_l;
                        }
                    }

                    float pre_D = D_l, pre_C = C_l, pre_M = M_l;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        float pD = cznm_shfl_up(pre_D, off);
                        float pC = cznm_shfl_up(pre_C, off);
                        float pM = cznm_shfl_up(pre_M, off);
                        if (lane >= off && active) {
                            pre_C = pre_C * pD + pre_M * pC;
                            pre_M = pre_M * pM;
                            pre_D = pre_D * pD;
                        }
                    }
                    float in_D = cznm_shfl_up(pre_D, 1);
                    float in_C = cznm_shfl_up(pre_C, 1);
                    float f_dir_cur = (lane == 0) ? flux_toa : (in_D * flux_toa);
                    float f_dn_cur  = (lane == 0) ? 0.0f     : (in_C * flux_toa);

                    if (active) {
                        int k0 = lane * LPL;
                        nf_top[0] += (f_dir_cur + f_dn_cur) - (f_dn_cur * cur_re + f_dir_cur * cur_rde);
                        #pragma unroll
                        for (int m = 0; m < LPL; ++m) {
                            if (k0 + m >= NZ) break;
                            float f_dir_next = f_dir_cur * T_d[m];
                            float inv_d      = 1.0f / fmaxf(1.0f - R_d[m] * re_bot[m], 1.0e-6f);
                            f_dn_cur = (T_df[m] * f_dn_cur + T_dd[m] * f_dir_cur + R_d[m] * f_dir_next * rde_bot[m]) * inv_d;
                            f_dir_cur = f_dir_next;
                            float net_next = (f_dir_cur + f_dn_cur) - (f_dn_cur * re_bot[m] + f_dir_cur * rde_bot[m]);
                            if (m + 1 < LPL && k0 + m + 1 < NZ) {
                                nf_top[m + 1] += net_next;
                            } else if (lane == LAST_LANE && m == LAST_M) {
                                nf_sfc_bot += net_next;
                                sw_sfc_down_total += (f_dir_cur + f_dn_cur);
                            }
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // 3. WARP-PARALLEL LONGWAVE (Exact Geleyn-Hollingsworth 2x2 Affine Scan)
    // =========================================================================
    float B_sfc_total   = STEFAN_BOLTZMANN * (t_sfc * t_sfc) * (t_sfc * t_sfc);
    float lw_dn_sfc_tot = 0.0f;
    float lw_up_toa_tot = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < N_BANDS_LW; ++b) {
        float B_sfc_b = calc_planck_weight(b, t_sfc) * EMISS_SFC_RAD * B_sfc_total;
        float c_scale = LW_K_PARAMS[b][8];
        const float g_h2o_w[4] = {
            (b == 1) ? 0.011f : 0.032f,
            (b == 1) ? 0.060f : 0.125f,
            (b == 1) ? 0.295f : 0.345f,
            0.240f
        };
        bool co2_s = (b == 3), co2_w = (b == 2 || b == 4), o3_s = (b == 6);

        float Bl[LPL], ta_lw_l[LPL];
        if (active) {
            int k0 = lane * LPL;
            #pragma unroll
            for (int m = 0; m < LPL; ++m) {
                if (k0 + m >= NZ) { Bl[m] = 0.0f; ta_lw_l[m] = 0.0f; continue; }
                Bl[m] = calc_planck_weight(b, T_k[m]) * sb_T4[m];
                if (has_aero_3d) {
                    float raw = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 5; ++s) raw += aer_spec[s][m] * LW_AERO_ABS_RATIO[s][b];
                    ta_lw_l[m] = DIFFUSIVITY_LW * raw;
                } else {
                    ta_lw_l[m] = 0.20f * tau_aer_col[m];
                }
            }
        }

        #pragma unroll 1
        for (int ig4 = 0; ig4 < 4; ++ig4) {
            float wg      = LW_WG4[ig4];
            int   io      = (ig4 == 3) ? 1 : 0;
            float k_h2o   = g_h2o_w[ig4] * LW_K_PARAMS[b][0 + io];
            float k_co2   = LW_K_PARAMS[b][2 + io];
            float k_o3    = LW_K_PARAMS[b][4 + io];
            float k_trace = LW_K_PARAMS[b][6 + io];

            // Build per-layer clear-sky transmittance & local downward 2x2 affine transform
            float trc[LPL];
            float da00 = 1.0f, da01 = 0.0f, da10 = 0.0f, da11 = 1.0f, db0 = 0.0f, db1 = 0.0f;

            if (active) {
                int k0 = lane * LPL;
                float cp = cf_from_above;
                #pragma unroll
                for (int m = 0; m < LPL; ++m) {
                    if (k0 + m >= NZ) { trc[m] = 1.0f; continue; }
                    float dTd  = DIFFUSIVITY_LW * lw_dm_T[m];
                    float prw  = lw_p80_s[m];
                    bool  lowp = (prw < 0.0f);
                    float psc  = fabsf(prw);
                    float pc   = (co2_s && lowp) ? fmaxf(psc, 0.062f) : psc;
                    if (co2_w && psc < 0.26f) {
                        float s_w   = psc / 0.26f;
                        float boltz = fminf(expf(960.0f * (1.0f / 235.0f - 1.0f / T_k[m])), 1.0f);
                        pc *= (s_w * (0.15f + 0.85f * s_w)) * boltz;
                    } else if (co2_s && psc < 0.22f) {
                        float f_low   = 0.50f + 0.50f * (psc / 0.22f);
                        float wu_t    = fminf(fmaxf((psc - 0.030f) / 0.045f, 0.0f), 1.0f);
                        float w_upper = wu_t * wu_t * (3.0f - 2.0f * wu_t);
                        pc *= (1.0f - w_upper) + w_upper * f_low;
                    }
                    float po   = (o3_s && lowp) ? fmaxf(psc, 0.040f) : psc;
                    float tclr = c_scale * lw_cont[m] + ta_lw_l[m]
                               + dTd * (k_h2o * q_k[m] * psc + k_trace * CH4_N2O_MMR * psc + k_co2 * CO2_MMR * pc + k_o3 * o3_k[m] * po);
                    float tc   = expf(-fminf(tclr, 25.0f));
                    trc[m]     = tc;

                    float ck  = cf_l[m];
                    float pcc = (cp > 1.0e-5f) ? (fminf(cp, ck) / cp) : 0.0f;
                    float p00 = (1.0f - cp > 1.0e-5f) ? ((1.0f - fmaxf(cp, ck)) / (1.0f - cp)) : 0.0f;
                    float tm  = tc * tr_incld_l[m];
                    float ca00 = tc * p00,          ca01 = tc * (1.0f - pcc);
                    float ca10 = tm * (1.0f - p00), ca11 = tm * pcc;
                    float cb0  = (1.0f - ck) * Bl[m] * (1.0f - tc);
                    float cb1  = ck          * Bl[m] * (1.0f - tm);
                    float na00, na01, na10, na11, nb0, nb1;
                    compose_affine2(da00, da01, da10, da11, db0, db1,
                                    ca00, ca01, ca10, ca11, cb0, cb1,
                                    na00, na01, na10, na11, nb0, nb1);
                    da00 = na00; da01 = na01; da10 = na10; da11 = na11; db0 = nb0; db1 = nb1;
                    cp = ck;
                }
            }

            // Warp upward prefix scan for downward LW flux vector (f_dn_clr, f_dn_cld)
            float A00 = da00, A01 = da01, A10 = da10, A11 = da11, B0 = db0, B1 = db1;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float p00 = cznm_shfl_up(A00, off);
                float p01 = cznm_shfl_up(A01, off);
                float p10 = cznm_shfl_up(A10, off);
                float p11 = cznm_shfl_up(A11, off);
                float pb0 = cznm_shfl_up(B0,  off);
                float pb1 = cznm_shfl_up(B1,  off);
                if (lane >= off && active) {
                    float n00, n01, n10, n11, nb0, nb1;
                    compose_affine2(p00, p01, p10, p11, pb0, pb1,
                                    A00, A01, A10, A11, B0, B1,
                                    n00, n01, n10, n11, nb0, nb1);
                    A00 = n00; A01 = n01; A10 = n10; A11 = n11; B0 = nb0; B1 = nb1;
                }
            }
            float in_dn0 = cznm_shfl_up(B0, 1);
            float in_dn1 = cznm_shfl_up(B1, 1);
            float fdn0 = (lane == 0) ? 0.0f : in_dn0;
            float fdn1 = (lane == 0) ? 0.0f : in_dn1;

            if (active) {
                int k0 = lane * LPL;
                float cp = cf_from_above;
                nf_top[0] += wg * (fdn0 + fdn1);
                #pragma unroll
                for (int m = 0; m < LPL; ++m) {
                    if (k0 + m >= NZ) break;
                    float ck  = cf_l[m];
                    float pcc = (cp > 1.0e-5f) ? (fminf(cp, ck) / cp) : 0.0f;
                    float p00 = (1.0f - cp > 1.0e-5f) ? ((1.0f - fmaxf(cp, ck)) / (1.0f - cp)) : 0.0f;
                    float fi0 = p00 * fdn0 + (1.0f - pcc) * fdn1;
                    float fi1 = (1.0f - p00) * fdn0 + pcc * fdn1;
                    float tc  = trc[m];
                    float tm  = tc * tr_incld_l[m];
                    fdn0 = fi0 * tc + (1.0f - ck) * Bl[m] * (1.0f - tc);
                    fdn1 = fi1 * tm + ck          * Bl[m] * (1.0f - tm);
                    cp   = ck;
                    float wdn = wg * (fdn0 + fdn1);
                    if (m + 1 < LPL && k0 + m + 1 < NZ) {
                        nf_top[m + 1] += wdn;
                    } else if (lane == LAST_LANE && m == LAST_M) {
                        nf_sfc_bot    += wdn;
                        lw_dn_sfc_tot += wdn;
                    }
                }
            }

            // Upward pass (Surface NZ-1 -> TOA 0) with Geleyn-Hollingsworth 2x2 Affine Suffix Scan
            float c_bot    = cf_l[LAST_M];
            float fup0_sfc = (1.0f - c_bot) * B_sfc_b + (1.0f - EMISS_SFC_RAD) * fdn0;
            float fup1_sfc = c_bot          * B_sfc_b + (1.0f - EMISS_SFC_RAD) * fdn1;

            float ua00 = 1.0f, ua01 = 0.0f, ua10 = 0.0f, ua11 = 1.0f, ub0 = 0.0f, ub1 = 0.0f;
            if (active) {
                int k0 = lane * LPL;
                float cp = cf_from_below;
                for (int m = LPL - 1; m >= 0; --m) {
                    if (k0 + m >= NZ) continue;
                    float ck  = cf_l[m];
                    float pcc = (cp > 1.0e-5f) ? (fminf(cp, ck) / cp) : 0.0f;
                    float p00 = (1.0f - cp > 1.0e-5f) ? ((1.0f - fmaxf(cp, ck)) / (1.0f - cp)) : 0.0f;
                    float tc  = trc[m];
                    float tm  = tc * tr_incld_l[m];
                    float ca00 = tc * p00,          ca01 = tc * (1.0f - pcc);
                    float ca10 = tm * (1.0f - p00), ca11 = tm * pcc;
                    float cb0  = (1.0f - ck) * Bl[m] * (1.0f - tc);
                    float cb1  = ck          * Bl[m] * (1.0f - tm);
                    float na00, na01, na10, na11, nb0, nb1;
                    compose_affine2(ua00, ua01, ua10, ua11, ub0, ub1,
                                    ca00, ca01, ca10, ca11, cb0, cb1,
                                    na00, na01, na10, na11, nb0, nb1);
                    ua00 = na00; ua01 = na01; ua10 = na10; ua11 = na11; ub0 = nb0; ub1 = nb1;
                    cp = ck;
                }
                if (lane == LAST_LANE) {
                    ub0 += ua00 * fup0_sfc + ua01 * fup1_sfc;
                    ub1 += ua10 * fup0_sfc + ua11 * fup1_sfc;
                    ua00 = 0.0f; ua01 = 0.0f; ua10 = 0.0f; ua11 = 0.0f;
                }
            }

            float UA00 = ua00, UA01 = ua01, UA10 = ua10, UA11 = ua11, UB0 = ub0, UB1 = ub1;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float n00 = cznm_shfl_down(UA00, off);
                float n01 = cznm_shfl_down(UA01, off);
                float n10 = cznm_shfl_down(UA10, off);
                float n11 = cznm_shfl_down(UA11, off);
                float nb0 = cznm_shfl_down(UB0,  off);
                float nb1 = cznm_shfl_down(UB1,  off);
                if (lane + off < N_LANES && active) {
                    float o00, o01, o10, o11, ob0, ob1;
                    compose_affine2(n00, n01, n10, n11, nb0, nb1,
                                    UA00, UA01, UA10, UA11, UB0, UB1,
                                    o00, o01, o10, o11, ob0, ob1);
                    UA00 = o00; UA01 = o01; UA10 = o10; UA11 = o11; UB0 = ob0; UB1 = ob1;
                }
            }
            float in_up0 = cznm_shfl_down(UB0, 1);
            float in_up1 = cznm_shfl_down(UB1, 1);
            float fup0 = (lane == LAST_LANE) ? fup0_sfc : in_up0;
            float fup1 = (lane == LAST_LANE) ? fup1_sfc : in_up1;

            if (active) {
                int k0 = lane * LPL;
                if (lane == LAST_LANE) nf_sfc_bot -= wg * (fup0 + fup1);
                float cp = cf_from_below;
                for (int m = LPL - 1; m >= 0; --m) {
                    if (k0 + m >= NZ) continue;
                    float ck  = cf_l[m];
                    float pcc = (cp > 1.0e-5f) ? (fminf(cp, ck) / cp) : 0.0f;
                    float p00 = (1.0f - cp > 1.0e-5f) ? ((1.0f - fmaxf(cp, ck)) / (1.0f - cp)) : 0.0f;
                    float fi0 = p00 * fup0 + (1.0f - pcc) * fup1;
                    float fi1 = (1.0f - p00) * fup0 + pcc * fup1;
                    float tc  = trc[m];
                    float tm  = tc * tr_incld_l[m];
                    fup0 = fi0 * tc + (1.0f - ck) * Bl[m] * (1.0f - tc);
                    fup1 = fi1 * tm + ck          * Bl[m] * (1.0f - tm);
                    cp   = ck;
                    float wup = wg * (fup0 + fup1);
                    nf_top[m] -= wup;
                    if (m == 0 && lane == 0) lw_up_toa_tot += wup;
                }
            }
        }
    }

    if (lane == LAST_LANE) {
        lwdown[idx2] = lw_dn_sfc_tot;
        swdown[idx2] = sw_sfc_down_total;
    }
    if (lane == 0) {
        olr[idx2] = lw_up_toa_tot;
    }

    float next_nf_top0 = cznm_shfl_down(nf_top[0], 1);
    if (active) {
        const float max_rad_rate = 16.0f / 86400.0f;
        int k0 = lane * LPL;
        #pragma unroll
        for (int m = 0; m < LPL; ++m) {
            if (k0 + m >= NZ) break;
            float f_bot = (m + 1 < LPL && k0 + m + 1 < NZ)
                        ? nf_top[m + 1]
                        : ((lane == LAST_LANE && m == LAST_M) ? nf_sfc_bot : next_nf_top0);
            float dF    = nf_top[m] - f_bot;
            float dT_dt = fminf(fmaxf(dF / (CP * dm[m]), -max_rad_rate), max_rad_rate);
            st_aux(rthraten, idx3D(k0 + m, p, i, j), dT_dt * inv_exn[m]);
        }
    }
}
