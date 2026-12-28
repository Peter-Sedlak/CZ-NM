// src/surface_module.cu - Samostatny modul zemskeho povrchu (Orografie, Maska, SST, Sezonni T_surf)
#include "common.cuh"

// 1. Conservative smoothing of steep orographic slopes (Shapiro filter)
extern "C" __global__ void smooth_orography_kernel(
    const float* __restrict__ h_in,
    float* __restrict__ h_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx = idx2D(p, i, j);
    float center = h_in[idx];
    float neighbors = h_in[idx2D(p, i + 1, j)] + h_in[idx2D(p, i - 1, j)]
                    + h_in[idx2D(p, i, j + 1)] + h_in[idx2D(p, i, j - 1)];

    h_out[idx] = 0.5f * center + 0.125f * neighbors;
}

// 2. Convert elevation h_topo (m) to surface geopotential phis = g * h_topo
extern "C" __global__ void update_phis_from_topo_kernel(
    const float* __restrict__ h_topo,
    float* __restrict__ phis
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx = idx2D(p, i, j);
    phis[idx] = GRAV * h_topo[idx];
}

// 3. Seasonal surface temperature (T_surf) evolution for oceans (SST), land, and ice sheets
extern "C" __global__ void update_surface_temperature_kernel(
    const float* __restrict__ lon,
    const float* __restrict__ lat,
    const float* __restrict__ h_topo,
    const float* __restrict__ landmask,
    const float* __restrict__ albedo,
    float* __restrict__ tsurf,
    const float* __restrict__ ice_fraction,
    float day_of_year
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx = idx2D(p, i, j);
    float phi_lat = lat[idx];
    float lam_lon = lon[idx] * (180.0f / PI);
    float h_m     = h_topo[idx];
    float mask    = landmask[idx];
    float alb     = albedo[idx];

    // Solar declination delta_s (radians) by day of year (0..365)
    float decl = -0.4091f * cosf((2.0f * PI / 365.25f) * (day_of_year + 10.0f));
    float sin_lat = sinf(phi_lat);
    float cos_lat = cosf(phi_lat);

    // Effective solar insolation with seasonal shift
    float insol_factor = fmaxf(cos_lat * cosf(decl) + sin_lat * sinf(decl), 0.0f);

    if (mask < 0.5f) {
        // OCEAN (landmask == 0): High thermal inertia + Gulf Stream and Kuroshio
        float dlon_gs = lam_lon - (-40.0f);
        float dlat_gs = (phi_lat * 180.0f / PI) - 42.0f;
        float gulf_stream = 4.5f * expf(-0.5f * ((dlon_gs / 25.0f) * (dlon_gs / 25.0f) + (dlat_gs / 12.0f) * (dlat_gs / 12.0f)));

        float dlon_ku = lam_lon - 150.0f;
        float dlat_ku = (phi_lat * 180.0f / PI) - 36.0f;
        float kuroshio = 3.5f * expf(-0.5f * ((dlon_ku / 25.0f) * (dlon_ku / 25.0f) + (dlat_ku / 12.0f) * (dlat_ku / 12.0f)));

        float sst_seasonal = 3.0f * sinf(phi_lat) * sinf(decl / 0.4091f);
        float t_open = fmaxf(271.35f, 270.5f + 30.0f * (cos_lat * cos_lat) + gulf_stream + kuroshio + sst_seasonal);

        // Sea ice (from satellite observations / forecast)
        float f_ice = (ice_fraction != nullptr) ? ice_fraction[idx] : 0.0f;
        float t_ice_skin = 245.0f + 15.0f * insol_factor;

        tsurf[idx] = (1.0f - f_ice) * t_open + f_ice * t_ice_skin;
    } else if (mask < 1.5f) {
        // LAND (landmask == 1): Strong seasonal cycle from insolation, albedo, and elevation
        float t_land_eq = 252.0f + 56.0f * (1.0f - alb) * insol_factor - 0.0062f * h_m;
        tsurf[idx] = t_land_eq;
    } else {
        // ICE SHEET (Greenland, Antarctica - landmask == 2): High albedo (0.78), strong radiative cooling
        float t_ice_eq = 232.0f + 35.0f * (1.0f - alb) * insol_factor - 0.0065f * h_m;
        tsurf[idx] = fminf(t_ice_eq, 271.15f);
    }
}