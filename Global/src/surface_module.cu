// src/surface_module.cu - Samostatny modul zemskeho povrchu (Orografie, Maska, SST, Sezonni T_surf)
#include "common.cuh"

// 1. Konzervativní vyhlazení strmých svahů orografie (Shapiro filtr)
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

// 2. Převod nadmořské výšky h_topo (m) na povrchový geopotenciál phis = g * h_topo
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

// 3. Sezónní vývoj teploty povrchu (T_surf) pro oceány (SST), kontinenty a ledovce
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

    // Deklinace Slunce delta_s (v radiánech) podle dne v roce (0..365)
    float decl = -0.4091f * cosf((2.0f * PI / 365.25f) * (day_of_year + 10.0f));
    float sin_lat = sinf(phi_lat);
    float cos_lat = cosf(phi_lat);

    // Efektivní sluneční oslunění se sezónním posuvem
    float insol_factor = fmaxf(cos_lat * cosf(decl) + sin_lat * sinf(decl), 0.0f);

    if (mask < 0.5f) {
        // OCEÁN (landmask == 0): Vysoká tepelná setrvačnost + Golfský proud a Kurošio
        float dlon_gs = lam_lon - (-40.0f);
        float dlat_gs = (phi_lat * 180.0f / PI) - 42.0f;
        float gulf_stream = 4.5f * expf(-0.5f * ((dlon_gs / 25.0f) * (dlon_gs / 25.0f) + (dlat_gs / 12.0f) * (dlat_gs / 12.0f)));

        float dlon_ku = lam_lon - 150.0f;
        float dlat_ku = (phi_lat * 180.0f / PI) - 36.0f;
        float kuroshio = 3.5f * expf(-0.5f * ((dlon_ku / 25.0f) * (dlon_ku / 25.0f) + (dlat_ku / 12.0f) * (dlat_ku / 12.0f)));

        float sst_seasonal = 3.0f * sinf(phi_lat) * sinf(decl / 0.4091f);
        float t_open = fmaxf(271.35f, 270.5f + 30.0f * (cos_lat * cos_lat) + gulf_stream + kuroshio + sst_seasonal);

        // Mořský led (z reálných satelitních pozorování / prognózy)
        float f_ice = (ice_fraction != nullptr) ? ice_fraction[idx] : 0.0f;
        float t_ice_skin = 245.0f + 15.0f * insol_factor;

        tsurf[idx] = (1.0f - f_ice) * t_open + f_ice * t_ice_skin;
    } else if (mask < 1.5f) {
        // PEVNINA (landmask == 1): Silný sezónní chod podle oslunění, albeda a nadmořské výšky
        float t_land_eq = 252.0f + 56.0f * (1.0f - alb) * insol_factor - 0.0062f * h_m;
        tsurf[idx] = t_land_eq;
    } else {
        // LEDOVEC (Grónsko, Antarktida - landmask == 2): Vysoké albedo (0.78), silné radiační prochlazení
        float t_ice_eq = 232.0f + 35.0f * (1.0f - alb) * insol_factor - 0.0065f * h_m;
        tsurf[idx] = fminf(t_ice_eq, 271.15f);
    }
}