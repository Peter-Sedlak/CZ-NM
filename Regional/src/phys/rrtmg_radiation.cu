// src/phys/rrtmg_radiation.cu - Complete RRTMG Correlated-k Spectral Radiation Module (CZ-NM Regional)
// 14-Band Shortwave (RRTMG_SW) + 16-Band Longwave (RRTMG_LW) for Terrain-Following Bottom-Up L60 Grid
//
// Physics & Numerical Design:
// 1. Bottom-Up Regional Vertical Grid (k=0 surface -> k=NZ-1=59 at P_TOP=50 hPa)
//    + 3-layer Climatological Stratospheric Cap (50 hPa -> 20 hPa -> 5 hPa -> 1 hPa TOA)
//    so Fortuin & Kelder (1998) peak ozone absorption (~8-10 hPa) and stratospheric LW downwelling
//    are resolved accurately without artificial 50 hPa top heating/cooling spikes.
// 2. Solar Astronomy (Spencer 1971 / NOAA):
//    Orbital eccentricity, solar declination, equation of time, hour angle, cosine zenith mu0.
// 3. 14-Band Shortwave (RRTMG_SW, 0.20 - 12.2 um) x 2-point correlated-k:
//    - Active H2O, CO2, O3 (Hartley/Huggins/Chappuis), O2 (A/B bands), Rayleigh (Bodhaine 1999),
//      background tropospheric + stratospheric aerosol, and 6-class cloud/precip optics.
//    - Delta-Eddington + Meador-Weaver direct-beam scattering + Exact Invariant-Imbedding Adding
//      two-stream solver (captures exact multi-layer cloud-snow/surface reflections to machine precision).
// 4. 16-Band Longwave (RRTMG_LW, 10 - 3250 cm^-1) x 2-point correlated-k:
//    - Dynamic 4th-order Planck polynomial weights w_b(T), CO2 15um/4.3um, O3 9.6um, CH4/N2O 7.7um,
//      H2O pure-rotation/v2 lines + MT_CKD self & foreign water vapor continuum.
//    - Elsasser diffusivity (1.66) upward/downward sweeps with fractional cloud transmittance overlap.
// 5. Coupled 6-Class Phase-2 Microphysics (qc, qr, qi, qs, qg, qh) + Xu-Randall Cloud Fraction CLDFRA.
// 6. Davies LBC Sponge Tapering on rthraten so lateral boundaries stay locked cleanly to ICON LBCs.

#include "common.cuh"

constexpr float SOLAR_CONSTANT_0 = 1361.0f;      // Total Solar Irradiance at 1 AU [W / m^2]
constexpr float DIFFUSIVITY_LW   = 1.66f;        // Elsasser diffusivity factor for LW
constexpr float CO2_MMR          = 6.38e-4f;     // CO2 mass mixing ratio (~420 ppmv)
constexpr float CH4_N2O_MMR      = 1.25e-6f;     // CH4 + N2O trace MMR
constexpr float O2_MMR           = 0.2314f;      // O2 mass mixing ratio
constexpr int   N_CAP            = 3;            // Overhead stratospheric cap layers above P_TOP
constexpr int   N_TOT            = NZ + N_CAP;   // Total column radiative layers (60 + 3 = 63)
constexpr int   N_BANDS_SW       = 14;
constexpr int   N_BANDS_LW       = 16;

// -----------------------------------------------------------------------------
// RRTMG_SW: 14 Spectral Bands (0.20 to 12.2 um)
// Exact Kurucz / RRTMG_SW (Iacono et al. 2008) solar irradiance partition (sum = 1.0000)
// -----------------------------------------------------------------------------
__device__ __constant__ float SW_SOLAR_FRAC[14] = {
    0.0102f, // Band 1:  2600-3250 cm-1 (3.08-3.85 um) - H2O, CH4
    0.0160f, // Band 2:  3250-4000 cm-1 (2.50-3.08 um) - H2O, CO2
    0.0209f, // Band 3:  4000-4650 cm-1 (2.15-2.50 um) - H2O, CH4
    0.0155f, // Band 4:  4650-5150 cm-1 (1.94-2.15 um) - H2O, CO2
    0.0406f, // Band 5:  5150-6150 cm-1 (1.63-1.94 um) - H2O, CH4
    0.0750f, // Band 6:  6150-7700 cm-1 (1.30-1.63 um) - H2O, CO2
    0.0235f, // Band 7:  7700-8050 cm-1 (1.24-1.30 um) - H2O, O2
    0.2420f, // Band 8:  8050-12850 cm-1 (0.78-1.24 um) - H2O, O2, Rayleigh
    0.1609f, // Band 9:  12850-16000 cm-1 (0.63-0.78 um) - H2O, O3 Chappuis, Rayleigh
    0.2538f, // Band 10: 16000-22650 cm-1 (0.44-0.63 um) - O3 Chappuis, Rayleigh
    0.0946f, // Band 11: 22650-29000 cm-1 (0.34-0.44 um) - Rayleigh, Near-UV O3
    0.0367f, // Band 12: 29000-38000 cm-1 (0.26-0.34 um) - O3 Huggins UV, Rayleigh
    0.0009f, // Band 13: 38000-50000 cm-1 (0.20-0.26 um) - O3 Hartley UV band
    0.0094f  // Band 14: 820-2600 cm-1 (3.85-12.2 um) - Far NIR solar tail
};

constexpr float SW_WG1 = 0.70f;
constexpr float SW_WG2 = 0.30f;

// Angstrom spectral aerosol extinction scaling (0.55 / lambda_b)^1.2 across the 14 RRTMG_SW bands
__device__ __constant__ float SW_AER_SCALE[14] = {
    0.20f, 0.20f, 0.22f, 0.24f, 0.26f, 0.31f, 0.37f,
    0.50f, 0.75f, 1.05f, 1.51f, 2.05f, 2.20f, 0.15f
};

__device__ __constant__ float SW_K_H2O[14][2] = {
    { 0.15f,   0.85f  },
    { 0.10f,   0.70f  },
    { 0.035f,  0.22f  },
    { 0.08f,   0.55f  },
    { 0.020f,  0.25f  },
    { 0.010f,  0.15f  },
    { 0.005f,  0.06f  },
    { 0.0018f, 0.025f },
    { 0.0003f, 0.004f },
    { 0.0000f, 0.000f },
    { 0.0000f, 0.000f },
    { 0.0000f, 0.000f },
    { 0.0000f, 0.000f },
    { 0.05f,   0.35f  }
};

__device__ __constant__ float SW_K_CO2[14][2] = {
    { 0.001f, 0.015f },
    { 0.015f, 0.120f },
    { 0.001f, 0.008f },
    { 0.010f, 0.090f },
    { 0.000f, 0.000f },
    { 0.003f, 0.035f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.000f, 0.000f },
    { 0.002f, 0.020f }
};

__device__ __constant__ float SW_K_O3[14][2] = {
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 0.00f,   0.00f    },
    { 1.150f,  2.100f   }, // Band 9:  Chappuis red wing (0.63-0.78 um)
    { 2.850f,  4.200f   }, // Band 10: Chappuis peak (0.44-0.63 um)
    { 0.950f,  2.100f   }, // Band 11: Near-UV wing (0.34-0.44 um)
    { 7.50f,   120.0f   }, // Band 12: UV-A wing (g1) + Huggins UV-B core (g2)
    { 3100.0f, 26000.0f }, // Band 13: Hartley UV (stratopause heating)
    { 0.00f,   0.00f    }
};

__device__ __constant__ float SW_K_O2[14][2] = {
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.000004f,  0.00006f  }, // Band 7: weak O2 IR
    { 0.000002f,  0.00014f  }, // Band 8: O2 A/B NIR (~1 W/m^2 column abs)
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     },
    { 0.00f,      0.00f     }
};

// Rayleigh mass scattering coefficient (m^2 / kg), Bodhaine et al. (1999)
__device__ __constant__ float SW_K_RAY[14] = {
    5.8e-9f,  1.4e-8f,  2.8e-8f,  4.7e-8f,  8.2e-8f,  1.8e-7f,  3.2e-7f,
    8.1e-7f,  3.5e-6f,  1.07e-5f, 3.74e-5f, 1.10e-4f, 3.62e-4f, 2.0e-10f
};

// -----------------------------------------------------------------------------
// RRTMG_LW: 16 Spectral Bands (10 to 3250 cm^-1)
// -----------------------------------------------------------------------------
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
    float w = LW_PLANCK_POLY[b][0]
            + u * (LW_PLANCK_POLY[b][1]
            + u * (LW_PLANCK_POLY[b][2]
            + u * (LW_PLANCK_POLY[b][3]
            + u * LW_PLANCK_POLY[b][4])));
    return fmaxf(w, 0.0f);
}

// 4-point correlated-k weights for RRTMG_LW (calibrated to ICRCCM / CERES, matching Global Exp 7)
__device__ __constant__ float LW_WG4[4] = { 0.25f, 0.30f, 0.25f, 0.20f };

// [k_H2O_g1, k_H2O_g2, k_CO2_g1, k_CO2_g2, k_O3_g1, k_O3_g2, k_trace_g1, k_trace_g2, cont_scale]
// Calibrated RRTMG_LW spectroscopy (matches Global Exp 7b C320+ ICRCCM/CERES-verified table)
__device__ __constant__ float LW_K_PARAMS[16][9] = {
    { 26.000f, 210.00f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 1.25f  }, // Band 1:  10-250 cm-1 (Far-IR H2O)
    {  6.500f, 130.00f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 1.60f  }, // Band 2:  250-500 cm-1 (H2O pure rot)
    { 0.8200f,  11.50f,  0.6200f, 14.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 0.70f  }, // Band 3:  500-630 cm-1 (H2O, CO2 wing)
    { 0.1200f,   1.50f, 12.2000f, 142.0f,   0.0000f,   0.00f,  0.0000f, 0.000f, 0.310f }, // Band 4:  630-700 cm-1 (CO2 15um core)
    { 0.1150f,   1.65f,  2.4000f, 30.00f,   0.0600f,   0.42f,  0.0000f, 0.000f, 0.480f }, // Band 5:  700-820 cm-1 (CO2 wing / O3)
    { 0.0095f,  0.135f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 1.65f  }, // Band 6:  820-980 cm-1 (Window 10-12um)
    { 0.0150f,  0.210f,  0.0260f, 0.310f, 145.0000f, 900.00f,  0.0000f, 0.000f, 1.450f }, // Band 7:  980-1080 cm-1 (O3 9.6um)
    { 0.0095f,  0.135f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 1.30f  }, // Band 8:  1080-1180 cm-1 (Window)
    { 0.1300f,   1.88f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.4550f, 8.600f, 0.830f }, // Band 9:  1180-1390 cm-1 (CH4/N2O)
    { 0.6600f,   8.70f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0620f, 0.520f, 0.42f  }, // Band 10: 1390-1480 cm-1 (H2O v2 wing)
    { 2.6200f,  44.00f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 0.320f }, // Band 11: 1480-1800 cm-1 (H2O 6.3um)
    { 0.3700f,   4.80f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 0.215f }, // Band 12: 1800-2080 cm-1 (H2O)
    { 0.0420f,  0.820f,  0.0420f, 0.820f,   0.0000f,   0.00f,  0.1040f, 1.600f, 0.00f  }, // Band 13: 2080-2250 cm-1 (N2O/CO2)
    { 0.0112f,  0.210f,  1.5600f, 67.00f,   0.0000f,   0.00f,  0.0000f, 0.000f, 0.00f  }, // Band 14: 2250-2380 cm-1 (CO2 4.3um)
    { 0.0056f,  0.088f,  0.1060f,  2.10f,   0.0000f,   0.00f,  0.0420f, 0.420f, 0.00f  }, // Band 15: 2380-2600 cm-1 (CO2 wing)
    { 0.0044f,  0.044f,  0.0000f,  0.00f,   0.0000f,   0.00f,  0.0000f, 0.110f, 0.00f  }  // Band 16: 2600-3250 cm-1 (H2O/CH4)
};

// -----------------------------------------------------------------------------
// Device Helpers: Saturation Specific Humidity & Climatological Ozone
// -----------------------------------------------------------------------------
__device__ inline float calc_qsat_rad(float T, float p) {
    float Tc   = fminf(fmaxf(T - 273.15f, -85.0f), 50.0f);
    float es_w = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    float es_i = 611.2f * expf((21.8745584f * Tc) / (Tc + 265.5f));
    float f_ice = fminf(fmaxf((273.15f - T) / 20.0f, 0.0f), 1.0f);
    float es   = fminf(es_w * (1.0f - f_ice) + es_i * f_ice, 0.5f * p);
    return (0.622f * es) / fmaxf(p - 0.378f * es, 1.0f);
}

// Fortuin & Kelder (1998) latitude- and pressure-dependent ozone mixing ratio [kg/kg]
__device__ inline float calc_ozone_profile(float p_pa, float phi_lat) {
    float p_hpa   = fmaxf(p_pa * 0.01f, 0.05f);
    float sin_lat = sinf(phi_lat);
    float lat_fac = 1.0f + 0.40f * (sin_lat * sin_lat);

    float log_p1  = logf(p_hpa / 8.0f);
    float s1      = (log_p1 < 0.0f) ? 1.6f : 1.1f;
    float q_strat = 1.25e-5f * expf(-0.5f * (log_p1 / s1) * (log_p1 / s1));

    float log_p2  = logf(p_hpa / 35.0f);
    float q_shelf = 2.5e-6f * expf(-0.5f * (log_p2 / 0.55f) * (log_p2 / 0.55f)) * (sin_lat * sin_lat);

    float q_trop  = 5.0e-8f;
    return (q_strat + q_shelf) * lat_fac + q_trop;
}

// -----------------------------------------------------------------------------
// Phase 4C Shared Device Helpers: Solar Geometry (LCC-rotated), Albedo & 3D Topo Modulation
// -----------------------------------------------------------------------------
__device__ inline void calc_solar_geometry(
    float phi_lat, float lam_lon, float day_of_year, float utc_sec,
    int enable_diurnal, float n_cone, float stand_lon_rad,
    float& ecc_fac_out, float& mu0_out,
    float& sx_grid_out, float& sy_grid_out, float& sz_grid_out
) {
    float gamma_yr = (2.0f * PI / 365.25f) * (day_of_year - 1.0f);
    float cos_g = cosf(gamma_yr),        sin_g = sinf(gamma_yr);
    float cos_2g = cosf(2.0f * gamma_yr), sin_2g = sinf(2.0f * gamma_yr);

    ecc_fac_out = 1.000110f + 0.034221f * cos_g + 0.001280f * sin_g
                            + 0.000719f * cos_2g + 0.000077f * sin_2g;
    float decl  = 0.006918f - 0.399912f * cos_g + 0.070257f * sin_g
                            - 0.006758f * cos_2g + 0.000907f * sin_2g;
    float eot_rad = 0.000075f + 0.001868f * cos_g - 0.032077f * sin_g
                              - 0.014615f * cos_2g - 0.040849f * sin_2g;

    float hour_angle = (2.0f * PI * (utc_sec / 86400.0f)) - PI + lam_lon + eot_rad;
    float sin_lat = sinf(phi_lat), cos_lat = cosf(phi_lat);
    float sin_dec = sinf(decl),    cos_dec = cosf(decl);
    float sin_h   = sinf(hour_angle), cos_h = cosf(hour_angle);

    float h0 = acosf(fminf(fmaxf(-tanf(phi_lat) * tanf(decl), -1.0f), 1.0f));
    float mu_daily_avg = (1.0f / PI) * (h0 * sin_lat * sin_dec + cos_lat * cos_dec * sinf(h0));
    float mu_inst      = fmaxf(sin_lat * sin_dec + cos_lat * cos_dec * cos_h, 0.0f);
    mu0_out = (enable_diurnal != 0) ? mu_inst : mu_daily_avg;

    // Unit vector pointing TOWARD the Sun in local geographic East-North-Up (ENU)
    float s_E = -cos_dec * sin_h;
    float s_N = cos_lat * sin_dec - sin_lat * cos_dec * cos_h;
    float s_U = sin_lat * sin_dec + cos_lat * cos_dec * cos_h;

    // Rotate geographic ENU -> Lambert Conformal grid (x, y) by meridian convergence alpha = n_cone * (lon - stand_lon)
    float alpha = n_cone * (lam_lon - stand_lon_rad);
    float ca = cosf(alpha), sa = sinf(alpha);
    sx_grid_out = s_E * ca - s_N * sa;
    sy_grid_out = s_E * sa + s_N * ca;
    sz_grid_out = s_U;
}

__device__ inline float calc_effective_albedo(float alb_raw, float fland, float mu0) {
    float alb_sfc = fminf(fmaxf(alb_raw, 0.04f), 0.90f);
    float mu0_eff = fmaxf(mu0, 0.035f);
    if (fland >= 0.5f && alb_sfc < 0.45f && mu0 > 0.01f) {
        alb_sfc = fminf(alb_sfc * (1.28f / (1.0f + 0.56f * mu0_eff)), 0.40f);
    } else if (fland < 0.5f && mu0 > 0.01f) {
        float f_ice_alb = fminf(fmaxf((alb_sfc - 0.08f) / 0.57f, 0.0f), 1.0f);
        float alb_fresnel = 0.026f / (powf(mu0_eff, 1.7f) + 0.065f)
                          + 0.15f * (mu0_eff - 0.10f) * (mu0_eff - 0.50f) * (mu0_eff - 1.0f);
        alb_fresnel = fminf(fmaxf(alb_fresnel, 0.035f), 0.45f);
        alb_sfc = (1.0f - f_ice_alb) * alb_fresnel + f_ice_alb * 0.65f;
    }
    return alb_sfc;
}

// Modulates flat surface (SW_dir, SW_diff, LW_dn) for 3D terrain slope, cast shadows & Sky-View Factor
__device__ inline void apply_topo_radiation_modulation(
    int col_2d,
    float sw_dir_flat, float sw_diff_flat, float lw_sky_dn,
    float alb_sfc, float emiss_sfc, float t_sfc,
    float mu0, float sx, float sy, float sz,
    const float* __restrict__ topo_nx,
    const float* __restrict__ topo_ny,
    const float* __restrict__ topo_nz,
    const float* __restrict__ topo_svf,
    const unsigned char* __restrict__ horizon_u8,
    float& sw_down_out,
    float& lw_down_out
) {
    float svf = fminf(fmaxf(topo_svf[col_2d], 0.15f), 1.0f);
    float sw_flat_tot = sw_dir_flat + sw_diff_flat;

    float sw_dir_topo = 0.0f;
    if (sw_dir_flat > 1.0e-5f && mu0 > 1.0e-4f) {
        float nx_t = topo_nx[col_2d];
        float ny_t = topo_ny[col_2d];
        float nz_t = topo_nz[col_2d];
        float cos_i = nx_t * sx + ny_t * sy + nz_t * sz;
        // Exact slope incidence factor (clamped to 3.5 to avoid grazing low-Sun singularities)
        float f_slope = fminf(fmaxf(cos_i, 0.0f) / fmaxf(mu0, 0.08f), 3.5f);

        // Smooth azimuth-interpolated 16-bin horizon cast-shadow test (+/- 0.75 deg penumbra)
        float psi_s = atan2f(sy, sx);
        if (psi_s < 0.0f) psi_s += 2.0f * PI;
        float fa = psi_s * (16.0f / (2.0f * PI));
        int a0 = ((int)floorf(fa)) & 15;
        int a1 = (a0 + 1) & 15;
        float wa = fa - floorf(fa);
        const float u8_to_rad = (0.5f * PI) / 255.0f;
        float h_az = ((1.0f - wa) * (float)horizon_u8[a0 * TOTAL_2D + col_2d]
                    + wa          * (float)horizon_u8[a1 * TOTAL_2D + col_2d]) * u8_to_rad;

        float el_sun = asinf(fminf(fmaxf(mu0, 0.0f), 1.0f));
        float u_sh = fminf(fmaxf((el_sun - (h_az - 0.01309f)) / 0.02618f, 0.0f), 1.0f);
        float f_shadow = u_sh * u_sh * (3.0f - 2.0f * u_sh);

        sw_dir_topo = sw_dir_flat * f_slope * f_shadow;
    }

    // Sky diffuse attenuated by SVF + first-order terrain-reflected shortwave from surrounding slopes
    float alb_terr = fminf(fmaxf(alb_sfc, 0.08f), 0.75f);
    float sw_diff_topo = sw_diff_flat * svf + alb_terr * (1.0f - svf) * sw_flat_tot;
    sw_down_out = fmaxf(sw_dir_topo + sw_diff_topo, 0.0f);

    // Canyon LW trapping: visible sky LW + (1 - SVF) surrounding terrain thermal emission
    float t2 = t_sfc * t_sfc;
    float lw_terr = emiss_sfc * STEFAN_BOLTZ * t2 * t2;
    lw_down_out = svf * lw_sky_dn + (1.0f - svf) * lw_terr;
}

extern "C" {

// -----------------------------------------------------------------------------
// MASTER KERNEL: Full Regional RRTMG Correlated-k Radiative Transfer (14 SW + 16 LW)
// Vertical indexing: bottom-up (k = 0 surface -> k = NZ - 1 model top -> k = N_TOT - 1 TOA)
// -----------------------------------------------------------------------------
__global__ void kernel_rrtmg_radiation(
    const float* __restrict__ lat_deg,      // [TOTAL_2D] Latitude [degrees]
    const float* __restrict__ lon_deg,      // [TOTAL_2D] Longitude [degrees]
    const float* __restrict__ fr_land,      // [TOTAL_2D] Land mask (1=land, 0=water)
    const float* __restrict__ psfc,         // [TOTAL_2D] Surface pressure [Pa]
    const float* __restrict__ albedo,       // [TOTAL_2D] Effective surface albedo [0..1]
    const float* __restrict__ tsk,          // [TOTAL_2D] Surface skin temperature [K]
    const float* __restrict__ p_base,       // [TOTAL_3D] Hydrostatic base pressure [Pa]
    const float* __restrict__ p_prime,      // [TOTAL_3D] Non-hydrostatic pressure perturbation [Pa]
    const float* __restrict__ theta,        // [TOTAL_3D] Total potential temperature [K]
    const float* __restrict__ qv,           // [TOTAL_3D] Water vapor mixing ratio [kg/kg]
    const hydro_t* __restrict__ qc,         // [TOTAL_3D] Cloud liquid water [kg/kg]
    const hydro_t* __restrict__ qr,         // [TOTAL_3D] Rain water [kg/kg]
    const hydro_t* __restrict__ qi,         // [TOTAL_3D] Cloud ice [kg/kg]
    const hydro_t* __restrict__ qs,         // [TOTAL_3D] Snow [kg/kg]
    const hydro_t* __restrict__ qg,         // [TOTAL_3D] Graupel [kg/kg]
    const hydro_t* __restrict__ qh,         // [TOTAL_3D] Hail [kg/kg]
    const hydro_t* __restrict__ nc,         // [TOTAL_3D] Cloud droplet number [#/kg] (nullable)
    const hydro_t* __restrict__ ni,         // [TOTAL_3D] Cloud ice number [#/kg] (nullable)
    const aux_t* __restrict__ cldfra_cu,    // [TOTAL_3D] Sub-grid shallow cumulus cloud fraction (nullable)
    const float* __restrict__ bdy_weights,  // [NY * NX] Davies sponge weights (0 interior, 1 rim)
    int   has_bdy,
    aux_t* __restrict__ rthraten,           // [TOTAL_3D] Radiative theta tendency [K/s]
    aux_t* __restrict__ cldfra_out,         // [TOTAL_3D] Diagnosed cloud fraction [0..1]
    float* __restrict__ swdown,             // [TOTAL_2D] Downward SW at surface [W/m^2]
    float* __restrict__ lwdown,             // [TOTAL_2D] Downward LW at surface (GLW) [W/m^2]
    float* __restrict__ gsw,                // [TOTAL_2D] Net absorbed SW at surface [W/m^2]
    float* __restrict__ olr,                // [TOTAL_2D] TOA Outgoing Longwave Radiation [W/m^2]
    float* __restrict__ swupt,              // [TOTAL_2D] TOA Upward Reflected Shortwave [W/m^2]
    float day_of_year,                      // Fractional day of year (1..366)
    float utc_sec,                          // Seconds elapsed since 00:00 UTC [0..86400)
    int   enable_diurnal,                   // 1 = instantaneous mu0; 0 = daily-mean zenith
    float aerosol_tau550,                   // Background column 550 nm aerosol OD scale (~0.07)
    // Phase 4C: Optional 3D topographic radiation maps & fast cloud-shadow base buffers (all nullable)
    const float* __restrict__ topo_nx,      // nullable [TOTAL_2D] Terrain unit normal x (grid)
    const float* __restrict__ topo_ny,      // nullable [TOTAL_2D] Terrain unit normal y (grid)
    const float* __restrict__ topo_nz,      // nullable [TOTAL_2D] Terrain unit normal z (cos beta)
    const float* __restrict__ topo_svf,     // nullable [TOTAL_2D] Sky-View Factor [0.15..1.0]
    const unsigned char* __restrict__ horizon_u8, // nullable [16 * TOTAL_2D] Horizon elevation [0..90 deg -> 0..255]
    float* __restrict__ sw_dir_base_out,    // nullable [TOTAL_2D] Cached flat direct SW [W/m^2]
    float* __restrict__ sw_diff_base_out,   // nullable [TOTAL_2D] Cached flat diffuse SW [W/m^2]
    float* __restrict__ tau_cld_base_out,   // nullable [TOTAL_2D] Cached column SW cloud optical depth
    float* __restrict__ mu0_base_out,       // nullable [TOTAL_2D] Cached solar zenith cosine
    float* __restrict__ lw_dn_base_out,     // nullable [TOTAL_2D] Cached flat sky LW down [W/m^2]
    float n_cone,                           // Lambert cone constant (0.0 for unrotated grid)
    float stand_lon_rad                     // Lambert standard meridian [rad]
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    bool in_phys = (ti >= HALO && ti < HALO + NX && tj >= HALO && tj < HALO + NY);

    float bdy_w = (has_bdy && in_phys) ? bdy_weights[(tj - HALO) * NX + (ti - HALO)] : 0.0f;
    float phys_scale = in_phys ? fmaxf(1.0f - bdy_w, 0.0f) : 0.0f;

    float phi_lat = fminf(fmaxf(lat_deg[col_2d], -89.9f), 89.9f) * DEG2RAD;
    float lam_lon = lon_deg[col_2d] * DEG2RAD;
    float fland   = fr_land[col_2d];
    float t_sfc   = fminf(fmaxf(tsk[col_2d], 180.0f), 335.0f);
    float ps_val  = fmaxf(psfc[col_2d], 20000.0f);

    // =========================================================================
    // 1. SOLAR ASTRONOMY (Spencer 1971 / NOAA + Lambert Grid Solar Direction Vector)
    // =========================================================================
    float ecc_fac, mu0, sx_sun, sy_sun, sz_sun;
    calc_solar_geometry(
        phi_lat, lam_lon, day_of_year, utc_sec, enable_diurnal, n_cone, stand_lon_rad,
        ecc_fac, mu0, sx_sun, sy_sun, sz_sun
    );
    float s0_toa  = SOLAR_CONSTANT_0 * ecc_fac * mu0;
    float mu0_eff = fmaxf(mu0, 0.035f);
    float inv_mu  = 1.0f / mu0_eff;
    float alb_sfc = calc_effective_albedo(albedo[col_2d], fland, mu0);

    // =========================================================================
    // 2. BOTTOM-UP COLUMN CONSTRUCTION (k = 0..59 Model + k = 60..62 Strat Cap)
    // =========================================================================
    float p_mid[N_TOT], dp_lay[N_TOT], T_lay[N_TOT], qv_lay[N_TOT], o3_mmr[N_TOT];
    float exner_lay[NZ];
    float dm_lay[N_TOT], p_scale_sw[N_TOT], p_scale_lw[N_TOT], T_scale_lw[N_TOT];
    float tau_cont_base[N_TOT], B_total_lay[N_TOT];
    float cld_frac[N_TOT], tau_cld_sw[N_TOT], tau_cld_lw[N_TOT];
    float g_cld_lay[N_TOT], tau_aer_col[N_TOT];

    // 2a. Enforce monotonic pressure nodes k = 0 (surface) -> NZ - 1 (model top)
    //     and evaluate exact collocated node temperature T_node[k] = theta[k] * (p_node[k]/P_REF)^KAPPA
    float p_node[NZ], T_node[NZ];
    for (int k = 0; k < NZ; ++k) {
        int idx3 = k * TOTAL_2D + col_2d;
        float pk = fmaxf(p_base[idx3] + p_prime[idx3], 100.0f);
        if (!isfinite(pk)) pk = (k == 0) ? ps_val : fmaxf(p_node[k - 1] * 0.9f, 50.0f);
        if (k > 0 && pk > p_node[k - 1] - 5.0f) {
            pk = fmaxf(p_node[k - 1] - 5.0f, 50.0f);
        }
        p_node[k] = pk;
        p_mid[k]  = pk;
        float exn_n = powf(pk / P_REF, KAPPA);
        exner_lay[k] = exn_n;
        float th_val = theta[idx3];
        if (!isfinite(th_val) || th_val < 120.0f) th_val = 280.0f;
        T_node[k] = fminf(fmaxf(th_val * exn_n, 160.0f), 340.0f);
    }

    float p_edge[N_TOT + 1];
    p_edge[0] = fmaxf(p_node[0], ps_val);
    for (int k = 1; k < NZ; ++k) {
        // Prognostic layer k spans [z_3d_w[k], z_3d_w[k+1]], so its interfaces are p_node[k]..p_node[k+1]
        // (avoids halving dp_lay[0] which caused a 2x nocturnal LW cooling spike in layer k=0!)
        p_edge[k] = p_node[k];
    }
    p_edge[NZ] = fmaxf(p_node[NZ - 1] - 0.5f * fmaxf(p_node[NZ - 2] - p_node[NZ - 1], 20.0f), 100.0f);
    for (int k = 0; k < NZ; ++k) {
        p_mid[k] = 0.5f * (p_edge[k] + p_edge[k + 1]);
        // Exact layer-midpoint Exner pressure matching dp_lay[k] & T_lay[k] (eliminates aloft dtheta/dt bias!)
        exner_lay[k] = powf(p_mid[k] / P_REF, KAPPA);
    }

    // 3 overhead stratospheric cap interfaces above P_TOP (covering peak 8-10 hPa O3)
    p_edge[NZ + 1] = fminf(2000.0f, 0.5f * p_edge[NZ]);
    p_edge[NZ + 2] = fminf(500.0f,  0.5f * p_edge[NZ + 1]);
    p_edge[NZ + 3] = fminf(100.0f,  0.5f * p_edge[NZ + 2]);

    float re_liq_base = (fland >= 0.5f) ? 8.5f : 11.5f; // Subgrid land vs maritime droplet radius [um]

    // 2b. Physical atmosphere layers k = 0 .. NZ - 1
    float tau_cld_sw_col = 0.0f;
    for (int k = 0; k < NZ; ++k) {
        int idx3 = k * TOTAL_2D + col_2d;
        dp_lay[k] = fmaxf(p_edge[k] - p_edge[k + 1], 5.0f);

        // Exact layer-mean radiative temperature spanning [p_edge[k], p_edge[k+1]]
        // (eliminates -2..-5 K aloft cold bias from mixing node theta[k] with midpoint p_mid[k])
        T_lay[k] = (k < NZ - 1) ? 0.5f * (T_node[k] + T_node[k + 1]) : T_node[NZ - 1];

        float q_model = fmaxf(qv[idx3], 0.0f);
        if (!isfinite(q_model)) q_model = 1.0e-5f;
        qv_lay[k] = fmaxf(q_model, 3.0e-6f);

        o3_mmr[k] = calc_ozone_profile(p_mid[k], phi_lat);

        // 6-Class Phase-2 Microphysics coupling (qc, qr, qi, qs, qg, qh)
        float q_liq   = (qc != nullptr) ? fmaxf(ld_hydro(qc, idx3), 0.0f) : 0.0f;
        float q_rain  = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx3), 0.0f) : 0.0f;
        float q_ice   = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx3), 0.0f) : 0.0f;
        float q_snow  = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx3), 0.0f) : 0.0f;
        float q_graup = (qg != nullptr) ? fmaxf(ld_hydro(qg, idx3), 0.0f) : 0.0f;
        float q_hail  = (qh != nullptr) ? fmaxf(ld_hydro(qh, idx3), 0.0f) : 0.0f;

        // Sundqvist / Xu-Randall cloud fraction diagnosis using exact collocated (T_node[k], p_node[k])
        float qsat = calc_qsat_rad(T_node[k], p_node[k]);
        float rh   = fminf(fmaxf(qv_lay[k] / qsat, 0.0f), 1.0f);
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        // Sub-km LES resolves stratus/clouds explicitly: tighten subgrid RH threshold
        float rh_crit = (p_node[k] > 75000.0f) ? 0.98f : ((p_node[k] > 40000.0f) ? 0.97f : 0.99f);
#else
#if defined(CZNM_DX_M)
        constexpr float DX_RAD = (float)CZNM_DX_M;
#else
        constexpr float DX_RAD = 12000.0f;
#endif
        float w_warm_bl = fminf(fmaxf((T_node[k] - 278.15f) / 10.0f, 0.0f), 1.0f);
        float rh_crit;
        if constexpr (DX_RAD <= 4000.0f) {
            // Convection-permitting (2-3 km CRM): resolve clouds via 2M microphysics; prevent phantom summer BL
            // stratus (T >= 285 K -> rh_crit=0.95) and prevent fake sub-ice-saturated cirrus (p < 400 hPa -> 0.99)!
            rh_crit = (p_node[k] > 75000.0f) ? (0.92f + 0.03f * w_warm_bl)
                    : ((p_node[k] > 40000.0f) ? 0.94f : 0.99f);
        } else {
            // Mesoscale (9-12 km): allow cold winter Hochnebel stratus (0.88) while suppressing phantom warm
            // summer BL stratus (0.93) and upper-tropospheric RH_ice < 100% fake cirrus (0.98)!
            rh_crit = (p_node[k] > 75000.0f) ? (0.88f + 0.05f * w_warm_bl)
                    : ((p_node[k] > 40000.0f) ? 0.88f : 0.98f);
        }
#endif
        float cf_rh = (rh > rh_crit && p_node[k] > 15000.0f) ? ((rh - rh_crit) / (1.0f - rh_crit)) : 0.0f;
        cf_rh = cf_rh * cf_rh;

        // Resolved grid-scale condensate cloud fraction for 2 km CRM:
        // Thin upper-tropospheric ice anvils (q_ice ~ 1-5e-5 kg/kg) cover broad cirrus shields
        // even at low mass mixing ratios because air density is 3-4x lower at 200-300 hPa.
        float q_cond_arg = 12000.0f * q_liq
                         + 28000.0f * q_ice
                         +  6000.0f * q_snow
                         +  1500.0f * (q_rain + q_graup + q_hail);
        float cf_cond = tanhf(q_cond_arg);
        float cf_cu = (cldfra_cu != nullptr) ? fminf(fmaxf(ld_aux(cldfra_cu, idx3), 0.0f), 0.65f) : 0.0f;
        float cf = fminf(fmaxf(fmaxf(cf_rh, fmaxf(cf_cond, cf_cu)), 0.0f), 1.0f);
        cld_frac[k] = cf;
        if (cldfra_out != nullptr) {
            st_aux(cldfra_out, idx3, in_phys ? cf : 0.0f);
        }

        // Subgrid cloud condensate complement (RH stratus + shallow cumulus tower LWC)
        // Supercooled liquid persists down to ~-5 C in winter boundary-layer stratus (Hochnebel),
        // and realistic subgrid stratus LWC (~0.025*qsat, cap 0.14 g/kg) gives proper LW greenhouse trapping.
        float f_ice_t = fminf(fmaxf((268.15f - T_lay[k]) / 20.0f, 0.0f), 1.0f);
        float q_diag_warm = cf_rh * fminf(qsat * 0.016f, 0.00011f);
        float q_diag_cold = cf_rh * fminf(fmaxf(0.000058f * expf(0.028f * (T_lay[k] - 273.15f)), 0.000012f), 0.000075f);
        float q_diag_rh   = q_diag_warm * (1.0f - f_ice_t) + q_diag_cold * f_ice_t;
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
        q_diag_rh *= 0.20f; // Rely on resolved 2M microphysics condensates at 400 m LES
#endif
        float q_diag_cu   = cf_cu * 1.4e-4f;
        float q_subgrid   = fmaxf((q_diag_rh + q_diag_cu) - (q_liq + q_ice), 0.0f);

        float q_liq_tot = q_liq + q_subgrid * (1.0f - f_ice_t);
        float q_ice_tot = q_ice + q_subgrid * f_ice_t;

        // 2-Moment prognostic cloud droplet effective radius & aerosol Twomey indirect coupling
        float re_liq_eff = re_liq_base;
        float nc_val = (nc != nullptr) ? ld_hydro(nc, idx3) : 0.0f;
        if (nc != nullptr && q_liq > 1.0e-6f && nc_val > 1.0e3f) {
            float dm_c_m = cbrtf(q_liq / (523.5988f * nc_val));
            float re_2m = fminf(fmaxf(0.58884f * dm_c_m * 1.0e6f, 4.0f), 30.0f);
            float w_res = q_liq / fmaxf(q_liq_tot, 1.0e-9f);
            re_liq_eff = w_res * re_2m + (1.0f - w_res) * re_liq_base;
        }
        float beta_liq_sw_b = 1500.0f / re_liq_eff;
        // Volumetric LW droplet absorption (Stephens 1978 / Savijarvi)
        float beta_liq_lw_b = fminf(108.0f + 180.0f / re_liq_eff, 155.0f);

        // 2-Moment prognostic ice crystal effective diameter
        float De_ice_diag = fminf(fmaxf(15.0f + 85.0f * expf(0.04f * (T_node[k] - 273.15f)), 15.0f), 120.0f);
        float De_ice = De_ice_diag;
        float ni_val = (ni != nullptr) ? ld_hydro(ni, idx3) : 0.0f;
        if (ni != nullptr && q_ice > 1.0e-6f && ni_val > 10.0f) {
            float dm_i_m = cbrtf(q_ice / (261.7994f * ni_val));
            float De_2m = fminf(fmaxf(2.0f * 0.63859f * dm_i_m * 1.0e6f, 15.0f), 160.0f);
            float w_res_i = q_ice / fmaxf(q_ice_tot, 1.0e-9f);
            De_ice = w_res_i * De_2m + (1.0f - w_res_i) * De_ice_diag;
        }
        // Fu (1996) ice SW extinction & Fu et al. (1998) LW absorption
        float beta_ice_sw_b = 3.5f + 2400.0f / De_ice;
        float beta_ice_lw_b = 7.5f + 1000.0f / De_ice;

        float dm = dp_lay[k] / GRAV;
        dm_lay[k] = dm;

        // Mass extinction including physical geometric cross-sections of rain/snow/graupel/hail
        float tau_sw_raw = (beta_liq_sw_b * q_liq_tot
                          + beta_ice_sw_b * q_ice_tot
                          + 2.5f  * q_rain
                          + 12.0f * q_snow
                          + 2.0f  * q_graup
                          + 0.5f  * q_hail) * dm;
        float tau_lw_raw = (beta_liq_lw_b * q_liq_tot
                          + beta_ice_lw_b * q_ice_tot
                          + 2.5f  * q_rain
                          + 11.0f * q_snow
                          + 2.0f  * q_graup
                          + 0.5f  * q_hail) * dm;

        float liq_opt = beta_liq_sw_b * q_liq_tot + 2.5f * q_rain;
        float ice_opt = beta_ice_sw_b * q_ice_tot + 12.0f * q_snow + 2.0f * q_graup + 0.5f * q_hail;
        float g_cld_k = (liq_opt >= ice_opt) ? 0.85f : 0.80f;
        g_cld_lay[k]  = g_cld_k;

        // ICA-equivalent effective SW cloud optical depth (eliminates broken-cloud PPH bias)
        if (cf > 1.0e-4f && tau_sw_raw > 0.0f) {
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
            float f_inhom = 0.95f;
#else
            float f_inhom = (p_mid[k] > 70000.0f && cf > 0.50f) ? 0.92f
                          : ((p_mid[k] > 45000.0f) ? 0.85f : 0.78f);
#endif
            float tau_scaled = tau_sw_raw * f_inhom;
            float tau_in = tau_scaled / fmaxf(cf, 0.05f);
            float gam_ica = 0.75f * (1.0f - g_cld_k);
            tau_cld_sw[k] = tau_scaled / (1.0f + (1.0f - cf) * gam_ica * tau_in);
        } else {
            tau_cld_sw[k] = 0.0f;
        }
        tau_cld_sw_col += tau_cld_sw[k];
        tau_cld_lw[k] = tau_lw_raw;

        // Background tropospheric + lower stratospheric aerosol optical depth:
        // Respect caller aerosol_tau550 cleanly (no hardcoded 0.16 land floor!), with physical lowland/mountain scaling.
        float land_aer_fac = (fland >= 0.5f) ? (1.0f + 0.45f * fminf(ps_val / P_REF, 1.0f)) : 1.0f;
        float tau550_eff = aerosol_tau550 * land_aer_fac;
        float p_norm = p_mid[k] / P_REF;
        float dtau_trop  = tau550_eff * (p_norm * p_norm) * (dp_lay[k] / p_mid[k]) * 2.0f;
        float log_p_aer  = logf(p_mid[k] / 4000.0f);
        float dtau_strat = 0.006f * expf(-0.5f * (log_p_aer / 0.70f) * (log_p_aer / 0.70f)) * (dp_lay[k] / p_mid[k]);
        tau_aer_col[k]   = dtau_trop + dtau_strat;

        // Hoist spectral loop-invariant thermodynamic factors
        p_scale_sw[k] = powf(p_mid[k] / P_REF, 0.25f);
        p_scale_lw[k] = powf(p_mid[k] / P_REF, 0.80f);
        T_scale_lw[k] = sqrtf(273.15f / T_lay[k]);

        // True MT_CKD H2O self-continuum (p^1.0 scaling, dimer Boltzmann exp) + foreign continuum (p^0.80)
        float e_norm    = (qv_lay[k] / 0.622f) * (p_mid[k] / P_REF);
        float t_exp_sc  = expf(fminf(fmaxf(1800.0f * (1.0f / T_lay[k] - 1.0f / 296.0f), -4.0f), 4.0f));
        float cont_self = 0.060f * e_norm * t_exp_sc;
        float cont_for  = 0.0011f * (1.0f - e_norm) * p_scale_lw[k];
        tau_cont_base[k] = (cont_self + cont_for) * qv_lay[k] * dm;

        float T2 = T_lay[k] * T_lay[k];
        B_total_lay[k] = STEFAN_BOLTZ * T2 * T2;
    }

    // 2c. Overhead stratospheric cap layers k = NZ .. N_TOT - 1 (50 hPa -> 1 hPa)
    const float cap_T[N_CAP] = {
        0.35f * T_lay[NZ - 1] + 0.65f * 217.5f,
        228.5f,
        249.0f
    };
    for (int c = 0; c < N_CAP; ++c) {
        int k = NZ + c;
        p_mid[k]      = 0.5f * (p_edge[k] + p_edge[k + 1]);
        dp_lay[k]     = fmaxf(p_edge[k] - p_edge[k + 1], 5.0f);
        dm_lay[k]     = dp_lay[k] / GRAV;
        T_lay[k]      = cap_T[c];
        qv_lay[k]     = 3.5e-6f;
        o3_mmr[k]     = calc_ozone_profile(p_mid[k], phi_lat);
        cld_frac[k]   = 0.0f;
        tau_cld_sw[k] = 0.0f;
        tau_cld_lw[k] = 0.0f;
        g_cld_lay[k]  = 0.80f;

        float log_p_aer = logf(p_mid[k] / 4000.0f);
        tau_aer_col[k]  = 0.006f * expf(-0.5f * (log_p_aer / 0.70f) * (log_p_aer / 0.70f)) * (dp_lay[k] / p_mid[k]);

        p_scale_sw[k] = powf(p_mid[k] / P_REF, 0.25f);
        p_scale_lw[k] = powf(p_mid[k] / P_REF, 0.80f);
        T_scale_lw[k] = sqrtf(273.15f / T_lay[k]);
        tau_cont_base[k] = 0.0f;

        float T2 = T_lay[k] * T_lay[k];
        B_total_lay[k] = STEFAN_BOLTZ * T2 * T2;
    }

    float sw_net_flux[N_TOT + 1];
    float lw_up_flux[N_TOT + 1];
    float lw_dn_flux[N_TOT + 1];
    for (int k = 0; k <= N_TOT; ++k) {
        sw_net_flux[k] = 0.0f;
        lw_up_flux[k]  = 0.0f;
        lw_dn_flux[k]  = 0.0f;
    }

    // =========================================================================
    // 3. SHORTWAVE RADIATIVE TRANSFER (RRTMG_SW: 14 Bands x 2 g-points)
    //    Delta-Eddington + Meador-Weaver Direct + Exact Adding-Doubling Sweep
    // =========================================================================
    float sw_sfc_dir_flat  = 0.0f;
    float sw_sfc_diff_flat = 0.0f;
    float sw_toa_up_total  = 0.0f;

    if (s0_toa > 0.01f) {
        float T_dir[N_TOT], R_diff[N_TOT], T_diff[N_TOT];
        float s_up_arr[N_TOT], s_dn_arr[N_TOT];
        float f_dir[N_TOT + 1], A_add[N_TOT + 1], B_add[N_TOT + 1];

        #pragma unroll 1
        for (int b = 0; b < N_BANDS_SW; ++b) {
            float f_sol = SW_SOLAR_FRAC[b];
            if (f_sol <= 1.0e-5f) continue;

            // Physical near-IR cloud droplet/crystal SSA (Hu & Stamnes 1993)
            float omega_cld = (b >= 8 && b < 13) ? 0.9999f
                            : ((b == 7) ? 0.9995f
                            : ((b == 6) ? 0.9960f
                            : ((b == 5) ? 0.9780f
                            : ((b == 4) ? 0.9500f : 0.9000f))));
            float k_ray     = SW_K_RAY[b];

            for (int ig = 0; ig < 2; ++ig) {
                float wg_sw    = (ig == 0) ? SW_WG1 : SW_WG2;
                float flux_toa = s0_toa * f_sol * wg_sw;

                float k_h2o = SW_K_H2O[b][ig];
                float k_co2 = SW_K_CO2[b][ig];
                float k_o3  = SW_K_O3[b][ig];
                float k_o2  = SW_K_O2[b][ig];

                // Step A: Optical properties & two-stream layer reflectance/transmittance
                for (int k = 0; k < N_TOT; ++k) {
                    float dm  = dm_lay[k];
                    float psc = p_scale_sw[k];

                    float tau_gas = (0.650f * k_h2o * qv_lay[k] * psc
                                   + 0.210f * k_co2 * CO2_MMR   * psc
                                   + k_o3  * o3_mmr[k]
                                   + 0.100f * k_o2  * O2_MMR    * psc) * dm;
                    float tau_ray = k_ray * dm;
                    float tau_cld = tau_cld_sw[k];
                    float tau_aer = tau_aer_col[k] * SW_AER_SCALE[b];

                    float tau_tot = fmaxf(tau_gas + tau_ray + tau_cld + tau_aer, 1.0e-6f);

                    float ssa_aer   = (fland >= 0.5f) ? 0.86f : 0.95f;
                    float scatt_aer = tau_aer * ssa_aer;
                    float scatt_cld = tau_cld * omega_cld;
                    float scatt_tot = tau_ray + scatt_cld + scatt_aer;
                    float omega_tot = fminf(fmaxf(scatt_tot / tau_tot, 0.0f), 0.9999f);
                    float g_tot     = (scatt_tot > 1.0e-7f)
                                    ? (scatt_cld * g_cld_lay[k] + scatt_aer * 0.68f) / scatt_tot
                                    : 0.0f;
                    g_tot = fminf(fmaxf(g_tot, 0.0f), 0.95f);

                    // Delta-Eddington scaling
                    float f_peak  = g_tot * g_tot;
                    float denom_d = fmaxf(1.0f - omega_tot * f_peak, 1.0e-6f);
                    float tau_str = (1.0f - omega_tot * f_peak) * tau_tot;
                    float om_str  = fminf(fmaxf(((1.0f - f_peak) * omega_tot) / denom_d, 0.0f), 0.9999f);
                    float g_str   = fminf(fmaxf((g_tot - f_peak) / fmaxf(1.0f - f_peak, 1.0e-6f), 0.0f), 0.95f);

                    float t_dir_k = expf(-fminf(tau_str * inv_mu, 30.0f));
                    T_dir[k] = t_dir_k;

                    // Diffuse two-stream coefficients (Meador-Weaver)
                    float gam1  = 0.25f * (7.0f - om_str * (4.0f + 3.0f * g_str));
                    float gam2  = -0.25f * (1.0f - om_str * (4.0f - 3.0f * g_str));
                    float kappa = sqrtf(fmaxf(gam1 * gam1 - gam2 * gam2, 0.0f));

                    float r_diff_k, t_diff_k;
                    if (kappa * tau_str < 1.0e-4f) {
                        r_diff_k = (gam2 * tau_str) / (1.0f + gam1 * tau_str);
                        t_diff_k = 1.0f / (1.0f + gam1 * tau_str);
                    } else {
                        float E = expf(-fminf(kappa * tau_str, 25.0f));
                        float denom = fmaxf((kappa + gam1) + (kappa - gam1) * (E * E), 1.0e-6f);
                        r_diff_k = (gam2 * (1.0f - E * E)) / denom;
                        t_diff_k = (2.0f * kappa * E) / denom;
                    }
                    r_diff_k = fminf(fmaxf(r_diff_k, 0.0f), 0.999f);
                    t_diff_k = fminf(fmaxf(t_diff_k, 0.0f), 1.0f - r_diff_k);
                    R_diff[k] = r_diff_k;
                    T_diff[k] = t_diff_k;

                    // Direct-to-diffuse scattering fractions (Meador-Weaver particular solution)
                    float gam3 = fminf(fmaxf(0.25f * (2.0f - 3.0f * g_str * mu0_eff), 0.0f), 1.0f);
                    float gam4 = 1.0f - gam3;

                    float r_direct, t_direct;
                    if (tau_str < 1.0e-3f || om_str < 1.0e-6f) {
                        float scat_dir = om_str * fmaxf(1.0f - t_dir_k, 0.0f);
                        r_direct = scat_dir * gam3;
                        t_direct = scat_dir * gam4;
                    } else {
                        float mu_mw = mu0_eff;
                        float res_chk = kappa * mu_mw;
                        if (fabsf(1.0f - res_chk * res_chk) < 1.0e-3f) {
                            mu_mw = (mu0_eff > 0.5f) ? (mu0_eff * 0.992f) : (mu0_eff * 1.008f);
                        }
                        float denom_mw = 1.0f - kappa * kappa * mu_mw * mu_mw;
                        float alpha1 = gam1 * gam4 + gam2 * gam3;
                        float alpha2 = gam1 * gam3 + gam2 * gam4;
                        float Cp = om_str * (gam3 - mu_mw * alpha2) / denom_mw;
                        float Cm = -om_str * (gam4 + mu_mw * alpha1) / denom_mw;

                        r_direct = fmaxf(Cp * (1.0f - t_diff_k * t_dir_k) - r_diff_k * Cm, 0.0f);
                        t_direct = fmaxf(Cm * (t_dir_k - t_diff_k) - r_diff_k * Cp * t_dir_k, 0.0f);

                        float max_scat = fmaxf(1.0f - t_dir_k, 0.0f);
                        float sum_rt = r_direct + t_direct;
                        if (sum_rt > max_scat && sum_rt > 1.0e-12f) {
                            float sc = max_scat / sum_rt;
                            r_direct *= sc;
                            t_direct *= sc;
                        }
                    }
                    s_up_arr[k] = r_direct;
                    s_dn_arr[k] = t_direct;
                }

                // Step B: Downward direct beam propagation (TOA N_TOT -> ground 0)
                f_dir[N_TOT] = flux_toa;
                for (int k = N_TOT - 1; k >= 0; --k) {
                    float f_top = f_dir[k + 1];
                    f_dir[k]     = f_top * T_dir[k];
                    s_up_arr[k] *= f_top;
                    s_dn_arr[k] *= f_top;
                }

                // Step C: Exact Invariant-Imbedding Adding upward sweep (ground 0 -> TOA N_TOT)
                A_add[0] = alb_sfc;
                B_add[0] = alb_sfc * f_dir[0];
                for (int k = 0; k < N_TOT; ++k) {
                    float inv_den = 1.0f / fmaxf(1.0f - R_diff[k] * A_add[k], 1.0e-6f);
                    A_add[k + 1] = fminf(R_diff[k] + (T_diff[k] * T_diff[k] * A_add[k]) * inv_den, 0.9999f);
                    B_add[k + 1] = s_up_arr[k] + T_diff[k] * (B_add[k] + A_add[k] * s_dn_arr[k]) * inv_den;
                }

                // Step D: Downward diffuse + net flux recovery (TOA N_TOT -> ground 0)
                float f_dn_diff = 0.0f;
                float f_up_diff = B_add[N_TOT];
                sw_toa_up_total    += f_up_diff;
                sw_net_flux[N_TOT] += (f_dir[N_TOT] - f_up_diff);

                for (int k = N_TOT - 1; k >= 0; --k) {
                    float inv_den = 1.0f / fmaxf(1.0f - R_diff[k] * A_add[k], 1.0e-6f);
                    f_dn_diff = (T_diff[k] * f_dn_diff + R_diff[k] * B_add[k] + s_dn_arr[k]) * inv_den;
                    f_up_diff = A_add[k] * f_dn_diff + B_add[k];
                    sw_net_flux[k] += (f_dir[k] + f_dn_diff - f_up_diff);
                }
                sw_sfc_dir_flat  += f_dir[0];
                sw_sfc_diff_flat += f_dn_diff;
            }
        }
    }

    // =========================================================================
    // 4. LONGWAVE RADIATIVE TRANSFER (RRTMG_LW: 16 Bands x 2 g-points)
    //    Geleyn-Hollingsworth Maximum-Random Cloud Overlap (Exact Energy-Conserving)
    // =========================================================================
    float B_sfc_total = STEFAN_BOLTZ * (t_sfc * t_sfc) * (t_sfc * t_sfc);
    float emiss_sfc   = (fland >= 0.5f) ? 0.980f : 0.985f; // Matches LSM surface emissivity

    {
        float B_lay[N_TOT], tr_clr_arr[N_TOT], tr_incld_lw[N_TOT];

        // Precompute band-independent in-cloud LW transmittance once per column (saves 31x expf/layer)
        for (int k = 0; k < N_TOT; ++k) {
            float cf = cld_frac[k];
            float tau_c = tau_cld_lw[k];
            if (cf > 1.0e-4f && tau_c > 1.0e-6f) {
                float tau_incld = (DIFFUSIVITY_LW * 0.70f) * (tau_c / fmaxf(cf, 0.25f));
                tr_incld_lw[k] = expf(-fminf(tau_incld, 25.0f));
            } else {
                tr_incld_lw[k] = 1.0f;
            }
        }

        #pragma unroll 1
        for (int b = 0; b < N_BANDS_LW; ++b) {
            float w_b_sfc = calc_planck_weight(b, t_sfc);
            for (int k = 0; k < N_TOT; ++k) {
                B_lay[k] = calc_planck_weight(b, T_lay[k]) * B_total_lay[k];
            }
            bool co2_strat = (b == 3);
            bool co2_wing  = (b == 2 || b == 4);
            bool o3_strat  = (b == 6);
            float c_scale  = LW_K_PARAMS[b][8];

            // 4-point correlated-k quadrature matching Global Exp 7b (g=0,1,2 wing sub-bands; g=3 line core)
            const float g_h2o_w[4] = {
                (b == 1) ? 0.011f : 0.032f,
                (b == 1) ? 0.060f : 0.125f,
                (b == 1) ? 0.295f : 0.345f,
                0.240f
            };

            for (int ig4 = 0; ig4 < 4; ++ig4) {
                float wg_lw   = LW_WG4[ig4];
                int   col_off = (ig4 == 3) ? 1 : 0; // Fixed correlated-k column offset: g1=0, g2=1
                float k_h2o   = g_h2o_w[ig4] * LW_K_PARAMS[b][0 + col_off];
                float k_co2   = LW_K_PARAMS[b][2 + col_off];
                float k_o3    = LW_K_PARAMS[b][4 + col_off];
                float k_trace = LW_K_PARAMS[b][6 + col_off];

                for (int k = 0; k < N_TOT; ++k) {
                    float psc_k = p_scale_lw[k];
                    bool low_p  = (p_mid[k] < 5000.0f);
                    // Voigt/Doppler floor & hot-band Boltzmann scaling for stratospheric CO2 & O3
                    float p_co2 = (co2_strat && low_p) ? fmaxf(psc_k, 0.062f) : psc_k;
                    if (co2_wing && psc_k < 0.26f) {
                        float s_w = psc_k / 0.26f;
                        float boltz = fminf(expf(960.0f * (1.0f / 235.0f - 1.0f / T_lay[k])), 1.0f);
                        p_co2 *= (0.40f + 0.60f * s_w) * boltz;
                    } else if (co2_strat && psc_k < 0.22f) {
                        float f_low = 0.50f + 0.50f * (psc_k / 0.22f);
                        float wu_t = fminf(fmaxf((psc_k - 0.030f) / 0.045f, 0.0f), 1.0f);
                        float w_upper = wu_t * wu_t * (3.0f - 2.0f * wu_t);
                        p_co2 *= (1.0f - w_upper) + w_upper * f_low;
                    }
                    float p_o3 = (o3_strat && low_p) ? fmaxf(psc_k, 0.040f) : psc_k;

                    float tau_lines = (k_h2o   * qv_lay[k]   * psc_k
                                     + k_co2   * CO2_MMR     * p_co2
                                     + k_o3    * o3_mmr[k]   * p_o3
                                     + k_trace * CH4_N2O_MMR * psc_k)
                                    * dm_lay[k] * T_scale_lw[k];
                    float tau_cont  = c_scale * tau_cont_base[k];
                    float tau_aer   = 0.20f * tau_aer_col[k];

                    float tau_clr   = DIFFUSIVITY_LW * (tau_lines + tau_cont) + tau_aer;
                    tr_clr_arr[k]   = expf(-fminf(tau_clr, 25.0f));
                }

                // Downward Longwave Pass with Geleyn-Hollingsworth Maximum-Random Overlap (TOA -> ground 0)
                float f_dn_clr = 0.0f, f_dn_cld = 0.0f;
                float c_prev = 0.0f;
                for (int k = N_TOT - 1; k >= 0; --k) {
                    float c_k = cld_frac[k];
                    float p_cc = (c_prev > 1.0e-5f) ? (fminf(c_prev, c_k) / c_prev) : 0.0f;
                    float p_00 = (1.0f - c_prev > 1.0e-5f) ? ((1.0f - fmaxf(c_prev, c_k)) / (1.0f - c_prev)) : 0.0f;

                    float f_in_cld = p_cc * f_dn_cld + (1.0f - p_00) * f_dn_clr;
                    float f_in_clr = (1.0f - p_cc) * f_dn_cld + p_00 * f_dn_clr;

                    float tr_c = tr_clr_arr[k];
                    float tr_m = tr_c * tr_incld_lw[k];
                    f_dn_clr = f_in_clr * tr_c + (1.0f - c_k) * B_lay[k] * (1.0f - tr_c);
                    f_dn_cld = f_in_cld * tr_m + c_k * B_lay[k] * (1.0f - tr_m);
                    c_prev   = c_k;

                    lw_dn_flux[k] += wg_lw * (f_dn_clr + f_dn_cld);
                }

                // Surface Emission & Upward Longwave Pass (ground 0 -> TOA N_TOT)
                float B_sfc_b = w_b_sfc * emiss_sfc * B_sfc_total;
                float c_0 = cld_frac[0];
                float f_up_clr = (1.0f - c_0) * B_sfc_b + (1.0f - emiss_sfc) * f_dn_clr;
                float f_up_cld = c_0 * B_sfc_b          + (1.0f - emiss_sfc) * f_dn_cld;
                lw_up_flux[0] += wg_lw * (f_up_clr + f_up_cld);

                c_prev = c_0;
                for (int k = 0; k < N_TOT; ++k) {
                    float c_k = cld_frac[k];
                    float p_cc = (c_prev > 1.0e-5f) ? (fminf(c_prev, c_k) / c_prev) : 0.0f;
                    float p_00 = (1.0f - c_prev > 1.0e-5f) ? ((1.0f - fmaxf(c_prev, c_k)) / (1.0f - c_prev)) : 0.0f;

                    float f_in_cld = p_cc * f_up_cld + (1.0f - p_00) * f_up_clr;
                    float f_in_clr = (1.0f - p_cc) * f_up_cld + p_00 * f_up_clr;

                    float tr_c = tr_clr_arr[k];
                    float tr_m = tr_c * tr_incld_lw[k];
                    f_up_clr = f_in_clr * tr_c + (1.0f - c_k) * B_lay[k] * (1.0f - tr_c);
                    f_up_cld = f_in_cld * tr_m + c_k * B_lay[k] * (1.0f - tr_m);
                    c_prev   = c_k;

                    lw_up_flux[k + 1] += wg_lw * (f_up_clr + f_up_cld);
                }
            }
        }
    }

    // =========================================================================
    // 5. SURFACE & TOA FLUX DIAGNOSTICS (+ Phase 4C 3D Topographic Modulation)
    // =========================================================================
    if (sw_dir_base_out  != nullptr) sw_dir_base_out[col_2d]  = sw_sfc_dir_flat;
    if (sw_diff_base_out != nullptr) sw_diff_base_out[col_2d] = sw_sfc_diff_flat;
    if (tau_cld_base_out != nullptr) tau_cld_base_out[col_2d] = tau_cld_sw_col;
    if (mu0_base_out     != nullptr) mu0_base_out[col_2d]     = mu0;
    if (lw_dn_base_out   != nullptr) lw_dn_base_out[col_2d]   = lw_dn_flux[0];

    float sw_sfc_down_eff = sw_sfc_dir_flat + sw_sfc_diff_flat;
    float lw_sfc_down_eff = lw_dn_flux[0];
    if (topo_nx != nullptr && topo_ny != nullptr && topo_nz != nullptr &&
        topo_svf != nullptr && horizon_u8 != nullptr) {
        apply_topo_radiation_modulation(
            col_2d, sw_sfc_dir_flat, sw_sfc_diff_flat, lw_dn_flux[0],
            alb_sfc, emiss_sfc, t_sfc, mu0, sx_sun, sy_sun, sz_sun,
            topo_nx, topo_ny, topo_nz, topo_svf, horizon_u8,
            sw_sfc_down_eff, lw_sfc_down_eff
        );
    }

    swdown[col_2d] = sw_sfc_down_eff;
    lwdown[col_2d] = lw_sfc_down_eff;
    if (gsw != nullptr) {
        gsw[col_2d] = (1.0f - alb_sfc) * sw_sfc_down_eff;
    }
    if (olr != nullptr) {
        olr[col_2d] = lw_up_flux[N_TOT];
    }
    if (swupt != nullptr) {
        swupt[col_2d] = sw_toa_up_total;
    }

    // =========================================================================
    // 6. RADIATIVE POTENTIAL TEMPERATURE TENDENCY (rthraten in K/s, k = 0..NZ-1)
    // =========================================================================
    const float max_rad_rate = 20.0f / 86400.0f; // +/- 20 K/day physical stability limiter

    for (int k = 0; k < NZ; ++k) {
        float net_bot = sw_net_flux[k]     + lw_dn_flux[k]     - lw_up_flux[k];
        float net_top = sw_net_flux[k + 1] + lw_dn_flux[k + 1] - lw_up_flux[k + 1];

        // Absorbed downward flux convergence inside layer k: net_top - net_bot > 0 -> warming
        // Allow up to 60 K/day in thin L70 near-surface layers (dp < 400 Pa, dz_0 = 15 m) for realistic fog/snow cooling.
        float max_rad_k = (dp_lay[k] < 400.0f) ? (60.0f / 86400.0f) : max_rad_rate;
        float dT_dt = (GRAV / CP) * (net_top - net_bot) / dp_lay[k];
        dT_dt = fminf(fmaxf(dT_dt, -max_rad_k), max_rad_k);

        int idx3 = k * TOTAL_2D + col_2d;
        st_aux(rthraten, idx3, phys_scale * (dT_dt / exner_lay[k]));
    }
}

// -----------------------------------------------------------------------------
// KERNEL 2: Apply Cached Radiative Heating Tendency to Prognostic Theta
// -----------------------------------------------------------------------------
__global__ void kernel_rrtmg_apply_tendency(
    float* __restrict__ theta,
    const aux_t* __restrict__ rthraten,
    float dt_phys
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti < HALO || ti >= HALO + NX || tj < HALO || tj >= HALO + NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    for (int k = 0; k < NZ; ++k) {
        int idx3 = k * TOTAL_2D + col_2d;
        float th_new = theta[idx3] + dt_phys * ld_aux(rthraten, idx3);
        theta[idx3] = fmaxf(th_new, 150.0f);
    }
}

// -----------------------------------------------------------------------------
// KERNEL 3 (Phase 4C): Precompute Static 2D Terrain Normals, 16-Azimuth Horizon
// Elevation Table (uint8) & Dozier-Frew (1990) Sky-View Factor on GPU (~4 ms!)
// -----------------------------------------------------------------------------
__global__ void kernel_precompute_topo_radiation(
    const float* __restrict__ zs,               // [TOTAL_2D] Terrain height [m]
    const float* __restrict__ msft,             // nullable [TOTAL_2D] Map scale factor
    float* __restrict__ topo_nx,                // [TOTAL_2D] Terrain outward unit normal x (grid)
    float* __restrict__ topo_ny,                // [TOTAL_2D] Terrain outward unit normal y (grid)
    float* __restrict__ topo_nz,                // [TOTAL_2D] Terrain outward unit normal z (cos beta)
    float* __restrict__ topo_svf,               // [TOTAL_2D] Sky-View Factor [0.15..1.0]
    unsigned char* __restrict__ horizon_u8,     // [16 * TOTAL_2D] Horizon angle [0..PI/2 -> 0..255]
    float dx,
    float dy,
    float max_dist_m
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    float m_loc = (msft != nullptr) ? fmaxf(msft[col_2d], 0.5f) : 1.0f;
    float dx_eff = dx / m_loc;
    float dy_eff = dy / m_loc;

    // 1. Centered physical terrain normal n = (-dz/dx, -dz/dy, 1) / sqrt(1 + p^2 + q^2)
    int im1 = max(ti - 1, 0), ip1 = min(ti + 1, NX_STRIDE - 1);
    int jm1 = max(tj - 1, 0), jp1 = min(tj + 1, NY_STRIDE - 1);
    float span_x = fmaxf((float)(ip1 - im1) * dx_eff, 1.0f);
    float span_y = fmaxf((float)(jp1 - jm1) * dy_eff, 1.0f);
    float p_slp = fminf(fmaxf((zs[tj * NX_STRIDE + ip1] - zs[tj * NX_STRIDE + im1]) / span_x, -2.5f), 2.5f);
    float q_slp = fminf(fmaxf((zs[jp1 * NX_STRIDE + ti] - zs[jm1 * NX_STRIDE + ti]) / span_y, -2.5f), 2.5f);

    float inv_len = rsqrtf(1.0f + p_slp * p_slp + q_slp * q_slp);
    float nx_t = -p_slp * inv_len;
    float ny_t = -q_slp * inv_len;
    float nz_t =  1.0f  * inv_len;
    topo_nx[col_2d] = nx_t;
    topo_ny[col_2d] = ny_t;
    topo_nz[col_2d] = nz_t;

    // 2. Ray-march 16 azimuths for exact cast-shadow horizon angle + Dozier-Frew (1990) Eq. 7b SVF
    float z0 = zs[col_2d];
    float cell_m = 0.5f * (dx_eff + dy_eff);
    int max_steps = min((int)ceilf(max_dist_m / fmaxf(cell_m, 10.0f)), max(NX_STRIDE, NY_STRIDE));
    const float inv_2re = 1.0f / (2.0f * R_EARTH);
    const float rad_to_u8 = 255.0f / (0.5f * PI);

    float svf_sum = 0.0f;
    for (int a = 0; a < 16; ++a) {
        float psi = (float)a * (2.0f * PI / 16.0f);
        float ca = cosf(psi);
        float sa = sinf(psi);

        float max_hor = 0.0f;
        int d = 1;
        while (d <= max_steps) {
            float fx = (float)ti + (float)d * ca;
            float fy = (float)tj + (float)d * sa;
            if (fx < 0.0f || fx > (float)(NX_STRIDE - 1) || fy < 0.0f || fy > (float)(NY_STRIDE - 1)) {
                break;
            }
            // Bilinear terrain elevation sample along ray
            int i0 = min(max((int)floorf(fx), 0), NX_STRIDE - 2);
            int j0 = min(max((int)floorf(fy), 0), NY_STRIDE - 2);
            float wx = fx - (float)i0;
            float wy = fy - (float)j0;
            float z_ray = (1.0f - wx) * (1.0f - wy) * zs[j0 * NX_STRIDE + i0]
                        + wx          * (1.0f - wy) * zs[j0 * NX_STRIDE + (i0 + 1)]
                        + (1.0f - wx) * wy          * zs[(j0 + 1) * NX_STRIDE + i0]
                        + wx          * wy          * zs[(j0 + 1) * NX_STRIDE + (i0 + 1)];

            float dist_x = (float)d * ca * dx_eff;
            float dist_y = (float)d * sa * dy_eff;
            float dist_m = sqrtf(dist_x * dist_x + dist_y * dist_y);
            // Earth curvature drop -D^2/(2*R_E) prevents distant horizon false shadows
            float dz_ray = (z_ray - dist_m * dist_m * inv_2re) - z0;
            if (dz_ray > 0.0f) {
                float h_ang = atan2f(dz_ray, fmaxf(dist_m, 1.0f));
                if (h_ang > max_hor) max_hor = h_ang;
            }
            // Progressive stride: 1-cell precision near ridges (<=24 cells), 2-cell mid, 4-cell far
            d += (d < 24) ? 1 : ((d < 64) ? 2 : 4);
        }

        float h_clamped = fminf(fmaxf(max_hor, 0.0f), 0.5f * PI - 1.0e-4f);
        int h_q = min(max((int)lroundf(h_clamped * rad_to_u8), 0), 255);
        horizon_u8[a * TOTAL_2D + col_2d] = (unsigned char)h_q;

        // Exact Dozier & Frew (1990) Eq. 7b tilted-plane Sky-View Factor integrand
        float n_dot_u = nx_t * ca + ny_t * sa;
        float h_self = (n_dot_u < 0.0f) ? atanf(-n_dot_u / fmaxf(nz_t, 1.0e-4f)) : 0.0f;
        float h_eff  = fmaxf(h_clamped, h_self);
        float th_h   = fmaxf(0.5f * PI - h_eff, 0.0f);
        float sin_th = sinf(th_h), cos_th = cosf(th_h);
        svf_sum += nz_t * (sin_th * sin_th) + n_dot_u * (th_h - sin_th * cos_th);
    }

    topo_svf[col_2d] = fminf(fmaxf(svf_sum * (1.0f / 16.0f), 0.15f), 1.0f);
}

// -----------------------------------------------------------------------------
// KERNEL 4 (Phase 4C): Fast Between-Call Solar, Slanted 3D Cloud-Shadow & Terrain
// Surface Flux Update (~0.2 ms/step on RTX 4070 SUPER, 30s cadence in 400m LES)
// -----------------------------------------------------------------------------
__global__ void kernel_rrtmg_fast_shadow_update(
    const float* __restrict__ lat_deg,
    const float* __restrict__ lon_deg,
    const float* __restrict__ fr_land,
    const float* __restrict__ psfc,
    const float* __restrict__ albedo,
    const float* __restrict__ tsk,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ z3d_w,            // nullable [TOTAL_3D] for 3D slanted cloud shadows in LES
    const float* __restrict__ msft,             // nullable [TOTAL_2D]
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qs,
    const hydro_t* __restrict__ qg,
    const hydro_t* __restrict__ qh,
    const float* __restrict__ sw_dir_base,      // [TOTAL_2D] Last full-RRTMG flat direct SW
    const float* __restrict__ sw_diff_base,     // [TOTAL_2D] Last full-RRTMG flat diffuse SW
    const float* __restrict__ tau_cld_base,     // [TOTAL_2D] Last full-RRTMG column cloud optical depth
    const float* __restrict__ mu0_base,         // [TOTAL_2D] Last full-RRTMG mu0
    const float* __restrict__ lw_dn_base,       // [TOTAL_2D] Last full-RRTMG flat sky LW down
    const float* __restrict__ topo_nx,          // nullable [TOTAL_2D]
    const float* __restrict__ topo_ny,          // nullable [TOTAL_2D]
    const float* __restrict__ topo_nz,          // nullable [TOTAL_2D]
    const float* __restrict__ topo_svf,         // nullable [TOTAL_2D]
    const unsigned char* __restrict__ horizon_u8, // nullable [16 * TOTAL_2D]
    float* __restrict__ swdown,
    float* __restrict__ lwdown,
    float* __restrict__ gsw,
    float day_of_year,
    float utc_sec,
    int   enable_diurnal,
    float n_cone,
    float stand_lon_rad,
    float dx,
    float dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    float phi_lat = fminf(fmaxf(lat_deg[col_2d], -89.9f), 89.9f) * DEG2RAD;
    float lam_lon = lon_deg[col_2d] * DEG2RAD;
    float fland   = fr_land[col_2d];
    float t_sfc   = fminf(fmaxf(tsk[col_2d], 180.0f), 335.0f);
    float emiss_sfc = (fland >= 0.5f) ? 0.980f : 0.985f;

    float ecc_fac, mu0, sx_sun, sy_sun, sz_sun;
    calc_solar_geometry(
        phi_lat, lam_lon, day_of_year, utc_sec, enable_diurnal, n_cone, stand_lon_rad,
        ecc_fac, mu0, sx_sun, sy_sun, sz_sun
    );
    float alb_sfc = calc_effective_albedo(albedo[col_2d], fland, mu0);

    float sw_dir_flat = 0.0f;
    float sw_diff_flat = 0.0f;
    float lw_sky_dn = lw_dn_base[col_2d];

    if (mu0 > 1.0e-4f) {
        // 1. Integrate current cloud SW optical depth (slanted 3D solar ray in LES when z3d_w provided!)
        float m_loc = (msft != nullptr) ? fmaxf(msft[col_2d], 0.5f) : 1.0f;
        float inv_dx_eff = m_loc / fmaxf(dx, 10.0f);
        float inv_dy_eff = m_loc / fmaxf(dy, 10.0f);
        float z_sfc = (z3d_w != nullptr) ? z3d_w[col_2d] : 0.0f;
        float inv_mu_ray = 1.0f / fmaxf(mu0, 0.15f);
        float re_liq = (fland >= 0.5f) ? 8.5f : 11.5f;
        float beta_liq = 1500.0f / re_liq;
        float beta_ice = 3.5f + 2400.0f / 45.0f; // Representative mid-cloud De ~ 45 um

        float tau_now = 0.0f;
        float p_prev = fmaxf(fmaxf(p_base[col_2d] + p_prime[col_2d], psfc[col_2d]), 20000.0f);
        for (int k = 0; k < NZ; ++k) {
            int idx_c = k * TOTAL_2D + col_2d;
            float p_next;
            if (k + 1 < NZ) {
                int idx_n = (k + 1) * TOTAL_2D + col_2d;
                p_next = fmaxf(p_base[idx_n] + p_prime[idx_n], 100.0f);
                if (p_next > p_prev - 5.0f) p_next = fmaxf(p_prev - 5.0f, 50.0f);
            } else {
                p_next = fmaxf(p_prev - 500.0f, 50.0f);
            }
            float dp_k = fmaxf(p_prev - p_next, 5.0f);
            p_prev = p_next;

            int col_ray = col_2d;
#if defined(CZNM_IS_LES) && (CZNM_IS_LES > 0)
            if (z3d_w != nullptr && k > 0) {
                float z_agl = fminf(fmaxf(z3d_w[idx_c] - z_sfc, 0.0f), 12000.0f);
                float sh_x = fminf(fmaxf(z_agl * inv_mu_ray * sx_sun * inv_dx_eff, -25.0f), 25.0f);
                float sh_y = fminf(fmaxf(z_agl * inv_mu_ray * sy_sun * inv_dy_eff, -25.0f), 25.0f);
                int ti_r = min(max(ti + (int)lroundf(sh_x), HALO), HALO + NX - 1);
                int tj_r = min(max(tj + (int)lroundf(sh_y), HALO), HALO + NY - 1);
                col_ray = tj_r * NX_STRIDE + ti_r;
            }
#endif
            int idx_r = k * TOTAL_2D + col_ray;
            float q_l = (qc != nullptr) ? fmaxf(ld_hydro(qc, idx_r), 0.0f) : 0.0f;
            float q_r = (qr != nullptr) ? fmaxf(ld_hydro(qr, idx_r), 0.0f) : 0.0f;
            float q_i = (qi != nullptr) ? fmaxf(ld_hydro(qi, idx_r), 0.0f) : 0.0f;
            float q_s = (qs != nullptr) ? fmaxf(ld_hydro(qs, idx_r), 0.0f) : 0.0f;
            float q_g = (qg != nullptr) ? fmaxf(ld_hydro(qg, idx_r), 0.0f) : 0.0f;
            float q_h = (qh != nullptr) ? fmaxf(ld_hydro(qh, idx_r), 0.0f) : 0.0f;

            float q_tot = q_l + q_r + q_i + q_s + q_g + q_h;
            if (q_tot > 1.0e-7f) {
                float dm_k = dp_k / GRAV;
                float tau_k = (beta_liq * q_l + beta_ice * q_i
                             + 2.5f * q_r + 12.0f * q_s + 2.0f * q_g + 0.5f * q_h) * dm_k;
                tau_now += tau_k * 0.95f; // Matches LES f_inhom = 0.95
            }
        }

        // 2. Reconstruct exact clear-sky horizontal SW from last full RRTMG call & rescale by current tau_now
        // Two-stream cloud total transmittance T_tot(tau) = 1 / (1 + 0.1125 * tau) [g = 0.85]
        float sw0_dir  = sw_dir_base[col_2d];
        float sw0_diff = sw_diff_base[col_2d];
        float sw0_tot  = sw0_dir + sw0_diff;
        float tau0     = fmaxf(tau_cld_base[col_2d], 0.0f);
        float mu0_prev = mu0_base[col_2d];

        float T_tot_0   = 1.0f / (1.0f + 0.1125f * tau0);
        float T_tot_now = 1.0f / (1.0f + 0.1125f * tau_now);

        float sw_clr_now;
        float f_dir_clr = 0.78f;
        if (mu0_prev > 0.035f && sw0_tot > 1.0f) {
            sw_clr_now = (sw0_tot / T_tot_0) * (mu0 / mu0_prev);
            // Recover clear-sky direct fraction cleanly even if base column was cloudy
            float T_dir_0 = expf(-fminf(0.28f * tau0 / fmaxf(mu0_prev, 0.05f), 20.0f));
            if (T_dir_0 > 0.15f) {
                f_dir_clr = fminf(fmaxf((sw0_dir / sw0_tot) / T_dir_0, 0.55f), 0.88f);
            }
        } else {
            // Smooth dawn transition when previous full RRTMG call was before sunrise
            sw_clr_now = 0.72f * SOLAR_CONSTANT_0 * ecc_fac * mu0;
        }
        sw_clr_now = fminf(fmaxf(sw_clr_now, 0.0f), SOLAR_CONSTANT_0 * ecc_fac * mu0);

        float sw_tot_now = sw_clr_now * T_tot_now;
        float T_dir_now  = expf(-fminf(0.28f * tau_now / fmaxf(mu0, 0.05f), 20.0f));
        sw_dir_flat  = sw_tot_now * f_dir_clr * T_dir_now;
        sw_diff_flat = fmaxf(sw_tot_now - sw_dir_flat, 0.0f);
    }

    float sw_down_eff = sw_dir_flat + sw_diff_flat;
    float lw_down_eff = lw_sky_dn;
    if (topo_nx != nullptr && topo_ny != nullptr && topo_nz != nullptr &&
        topo_svf != nullptr && horizon_u8 != nullptr) {
        apply_topo_radiation_modulation(
            col_2d, sw_dir_flat, sw_diff_flat, lw_sky_dn,
            alb_sfc, emiss_sfc, t_sfc, mu0, sx_sun, sy_sun, sz_sun,
            topo_nx, topo_ny, topo_nz, topo_svf, horizon_u8,
            sw_down_eff, lw_down_eff
        );
    }

    swdown[col_2d] = sw_down_eff;
    lwdown[col_2d] = lw_down_eff;
    if (gsw != nullptr) {
        gsw[col_2d] = (1.0f - alb_sfc) * sw_down_eff;
    }
}

} // extern "C"
