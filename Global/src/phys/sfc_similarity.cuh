// src/phys/sfc_similarity.cuh - Unified Monin-Obukhov Surface-Layer Similarity (MOST)
// Shared identically by phys_lsm.cu, lsm_coupled.cuh, and phys_pbl.cu to guarantee
// bit-identical Cd, Ch, u*, z0, z0t, and Rib across atmosphere, land, snow, ice, and ocean.
#pragma once
#include "common.cuh"

constexpr float SFC_VON_KARMAN = 0.40f;

struct SfcSimResult {
    float Cd;
    float Ch;
    float Ch_ocn;   // Open-water tile transfer coeff (equals Ch outside MIZ)
    float Ch_ice;   // Sea-ice tile transfer coeff (equals Ch outside MIZ)
    float ustar;
    float z0;
    float z0t;
    float wspd1;
    float z1;
    float Rib;
    bool  is_land_ice;
    bool  is_frozen_sfc;
};

// Dedicated single-tile marine MO transfer coefficients (open-water Charnock/COARE vs pack sea-ice)
// Used for exact 2-tile mosaic MIZ coupling (0 < f_ice < 1) across PBL and LSM.
__device__ inline void compute_marine_tile_transfer(
    float z1,
    float T_tile,
    float q_tile,
    float th_v1,
    float exn_sfc,
    float wspd1,
    bool  is_ice_tile,
    float& Cd_out,
    float& Ch_out
) {
    float th_t  = T_tile / exn_sfc;
    float th_vt = th_t * (1.0f + 0.608f * fmaxf(q_tile, 0.0f));
    float Rib_t = (GRAV / fmaxf(th_v1, 100.0f)) * (th_v1 - th_vt) * z1 / (wspd1 * wspd1);

    float Cd = 0.0012f;
    float Ch = 0.0011f;
    float ustar = fmaxf(0.036f * wspd1, 0.015f);

    const float z0_ice  = 0.0015f;
    const float z0t_ice = 0.0001f;

    int n_it = is_ice_tile ? 1 : 2;
    for (int it = 0; it < n_it; ++it) {
        float z0_val, z0t;
        if (is_ice_tile) {
            z0_val = z0_ice;
            z0t    = z0t_ice;
        } else {
            float z0_ch = (0.0160f / GRAV) * (ustar * ustar) + (0.11f * 1.5e-5f) / ustar;
            z0_val = fminf(fmaxf(z0_ch, 1.0e-5f), 0.010f);
            z0t    = fminf(fmaxf(0.055f * z0_val, 1.5e-5f), 7.0e-5f);
        }

        float lz0  = logf((z1 + z0_val) / z0_val);
        float lz0t = logf((z1 + z0t)    / z0t);
        float C_dn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0);
        float C_hn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0t);

        if (Rib_t < 0.0f) {
            float abs_rib = fabsf(Rib_t);
            float denom_m = 1.0f + 75.0f * C_dn * sqrtf(((z1 + z0_val) / z0_val) * abs_rib);
            float denom_h = 1.0f + 75.0f * C_hn * sqrtf(((z1 + z0t)    / z0t)    * abs_rib);
            Cd = C_dn * (1.0f - 10.0f * Rib_t / denom_m);
            Ch = C_hn * (1.0f - 10.0f * Rib_t / denom_h);
        } else {
            float s_fac_m = sqrtf(1.0f + 5.0f * Rib_t);
            float s_fac_h = sqrtf(1.0f + 3.0f * Rib_t);
            Cd = C_dn / (1.0f + 10.0f * Rib_t / s_fac_m);
            Ch = C_hn / (1.0f + 8.0f  * Rib_t * s_fac_h);
        }

        if (is_ice_tile) {
            Cd = fminf(fmaxf(Cd, (Rib_t >= 0.0f) ? 0.0010f : 0.00045f), 0.0028f);
            Ch = fminf(fmaxf(Ch, (Rib_t >= 0.0f) ? 0.00050f : 0.00035f), 0.00145f);
        } else {
            Cd = fminf(fmaxf(Cd, 0.00045f), 0.0036f);
            Ch = fminf(fmaxf(Ch, 0.00072f), 0.00145f);
        }
        ustar = fmaxf(sqrtf(Cd) * wspd1, 0.015f);
    }

    Cd_out = Cd;
    Ch_out = Ch;
}

__device__ inline SfcSimResult compute_sfc_similarity(
    float mask_val,
    int   soil_type,
    float z0_raw,
    float t_sfc,
    float q_sfc,
    float th_v1,
    float ps_val,
    float p_bot,
    float rho_bot,
    float wspd_bot,
    float ice_frac,
    float snow_swe
) {
    SfcSimResult res;

    // Unified permanent ice-sheet / glacier classification across LSM & PBL
    bool is_land_ice = (mask_val > 1.5f) || (mask_val > 0.5f && soil_type == 16);
    float f_ice = (mask_val <= 0.5f) ? fminf(fmaxf(ice_frac, 0.0f), 1.0f) : 0.0f;
    bool is_frozen_sfc = is_land_ice
                      || (t_sfc < 273.15f)
                      || (mask_val > 0.5f && snow_swe > 0.5f)
                      || (mask_val <= 0.5f && f_ice > 0.05f);

    // Unified minimum wind speed floor (0.5 m/s) and lowest-layer height z1
    float wspd1 = fmaxf(wspd_bot, 0.5f);
    float z1    = fmaxf((ps_val - p_bot) / (rho_bot * GRAV), 5.0f);

    // Virtual potential temperature at surface for exact buoyancy Richardson number
    float exn_sfc = powf(ps_val / P_REF, KAPPA);
    float th_sfc  = t_sfc / exn_sfc;
    float th_vsfc = th_sfc * (1.0f + 0.608f * fmaxf(q_sfc, 0.0f));
    float Rib     = (GRAV / fmaxf(th_v1, 100.0f)) * (th_v1 - th_vsfc) * z1 / (wspd1 * wspd1);

    float z0_val, z0t, Cd, Ch, ustar;

    if (mask_val > 0.5f) {
        // ---------------------------------------------------------------------
        // LAND, SNOW & GLACIERS / ICE SHEETS
        // ---------------------------------------------------------------------
        if (is_land_ice) {
            // Permanent ice sheets & glaciers (Greenland, Antarctica: ECMWF IFS 1.5 mm)
            z0_val = 0.0015f;
        } else {
            z0_val = z0_raw;
            if (t_sfc < 273.15f) {
                float f_cold = fminf((273.15f - t_sfc) / 15.0f, 1.0f);
                float smooth_frac = 0.20f * fminf(fmaxf(1.0f - (z0_val - 0.05f) / 0.20f, 0.0f), 1.0f);
                z0_val = (1.0f - smooth_frac * f_cold) * z0_val + (smooth_frac * f_cold) * 0.04f;
            }
            z0_val = fminf(fmaxf(z0_val, 0.0001f), 1.10f);
        }

        z0t = fmaxf(fminf(0.1f * z0_val, 0.04f), 1.0e-5f);
        float lz0  = logf((z1 + z0_val) / z0_val);
        float lz0t = logf((z1 + z0t)    / z0t);
        float C_dn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0);
        float C_hn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0t);

        if (Rib < 0.0f) {
            float abs_rib = fabsf(Rib);
            float denom_m = 1.0f + 75.0f * C_dn * sqrtf(((z1 + z0_val) / z0_val) * abs_rib);
            float denom_h = 1.0f + 75.0f * C_hn * sqrtf(((z1 + z0t)    / z0t)    * abs_rib);
            Cd = C_dn * (1.0f - 10.0f * Rib / denom_m);
            Ch = C_hn * (1.0f - 15.0f * Rib / denom_h);
        } else {
            float s_fac = sqrtf(1.0f + 5.0f * Rib);
            Cd = C_dn / (1.0f + 10.0f * Rib / s_fac);
            Ch = C_hn / (1.0f + 15.0f * Rib * s_fac);
        }

        float ch_lo = is_land_ice ? 0.00010f : 0.00040f;
        Cd = fminf(fmaxf(Cd, 0.0004f), 0.045f);
        Ch = fminf(fmaxf(Ch, ch_lo),   0.025f);

        if (!is_land_ice && is_frozen_sfc && Rib >= 0.0f) {
            Ch = fmaxf(Ch, 0.00042f);
            Cd = fmaxf(Cd, 0.0014f);
        }
        ustar = fmaxf(sqrtf(Cd) * wspd1, 0.015f);
    } else {
        // ---------------------------------------------------------------------
        // OCEAN & SEA ICE (2-step Charnock / COARE 3.0 + Pack Ice)
        // ---------------------------------------------------------------------
        const float z0_ice  = 0.0015f; // Pack ice momentum roughness (ECMWF IFS 1.5 mm)
        const float z0t_ice = 0.0001f; // Pack ice thermal roughness (0.1 mm)
        ustar = fmaxf(0.036f * wspd1, 0.015f);

        // Two-pass fixed-point iteration for exact Charnock u* <-> z0_ocean consistency
        z0_val = 0.0002f;
        z0t    = 2.0e-5f;
        Cd     = 0.0012f;
        Ch     = 0.0011f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            float z0_ch    = (0.0160f / GRAV) * (ustar * ustar) + (0.11f * 1.5e-5f) / ustar;
            float z0_ocean = fminf(fmaxf(z0_ch, 1.0e-5f), 0.010f);
            float z0t_ocn  = fminf(fmaxf(0.055f * z0_ocean, 1.5e-5f), 7.0e-5f);

            z0_val = (1.0f - f_ice) * z0_ocean + f_ice * z0_ice;
            z0t    = (1.0f - f_ice) * z0t_ocn  + f_ice * z0t_ice;
            z0_val = fmaxf(z0_val, 1.0e-5f);
            z0t    = fmaxf(z0t,    1.0e-5f);

            float lz0  = logf((z1 + z0_val) / z0_val);
            float lz0t = logf((z1 + z0t)    / z0t);
            float C_dn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0);
            float C_hn = (SFC_VON_KARMAN * SFC_VON_KARMAN) / (lz0 * lz0t);

            if (Rib < 0.0f) {
                float abs_rib = fabsf(Rib);
                float denom_m = 1.0f + 75.0f * C_dn * sqrtf(((z1 + z0_val) / z0_val) * abs_rib);
                float denom_h = 1.0f + 75.0f * C_hn * sqrtf(((z1 + z0t)    / z0t)    * abs_rib);
                Cd = C_dn * (1.0f - 10.0f * Rib / denom_m);
                Ch = C_hn * (1.0f - 10.0f * Rib / denom_h);
            } else {
                float s_fac_m = sqrtf(1.0f + 5.0f * Rib);
                float s_fac_h = sqrtf(1.0f + 3.0f * Rib);
                Cd = C_dn / (1.0f + 10.0f * Rib / s_fac_m);
                Ch = C_hn / (1.0f + 8.0f  * Rib * s_fac_h);
            }

            Cd = fminf(fmaxf(Cd, 0.00045f), (f_ice > 0.20f ? 0.0028f : 0.0036f));
            float ch_min_marine = 0.00072f * (1.0f - f_ice) + 0.00035f * f_ice;
            Ch = fminf(fmaxf(Ch, ch_min_marine), 0.00145f);
            if (f_ice > 0.15f && Rib >= 0.0f) {
                Cd = fmaxf(Cd, 0.0010f);
                Ch = fmaxf(Ch, 0.0005f);
            }
            ustar = fmaxf(sqrtf(Cd) * wspd1, 0.015f);
        }
    }

    res.Cd            = Cd;
    res.Ch            = Ch;
    res.Ch_ocn        = Ch;
    res.Ch_ice        = Ch;
    res.ustar         = ustar;
    res.z0            = z0_val;
    res.z0t           = z0t;
    res.wspd1         = wspd1;
    res.z1            = z1;
    res.Rib           = Rib;
    res.is_land_ice   = is_land_ice;
    res.is_frozen_sfc = is_frozen_sfc;
    return res;
}
