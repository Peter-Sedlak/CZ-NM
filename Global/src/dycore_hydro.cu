// src/dycore_hydro.cu - 3D Hydrostaticke Dynamicke Jadro s Hybridnimi sigma-p souradnicemi (Simmons & Burridge 1981)
#include "common.cuh"

// 1a. Standardní hydrostatický integrátor geopotenciálu Phi (k = NZ-1 .. 0) pro zpětnou kompatibilitu
extern "C" __global__ void hydrostatic_phi_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    float* __restrict__ phi,
    float* __restrict__ temp,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];
    float phi_interface = phis[idx2];

    for (int k = NZ - 1; k >= 0; --k) {
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp_lay = p_bot - p_top;
        float p_mid = 0.5f * (p_top + p_bot);
        float exner = expf(KAPPA * logf(p_mid * (1.0f / P_REF)));

        int idx3 = idx3D(k, p, i, j);
        float T_k  = theta[idx3] * exner;
        float Tv_k = T_k * (1.0f + 0.608f * fmaxf(qv[idx3], 0.0f));
        temp[idx3] = T_k;

        float ln_p_ratio = logf(p_bot / p_top);
        float d_phi = RD * Tv_k * ln_p_ratio;
        float alpha_k = 1.0f - (p_top / dp_lay) * ln_p_ratio;
        phi[idx3]     = phi_interface + alpha_k * RD * Tv_k;
        phi_interface += d_phi;
    }
}

// 1b. Hydrostatický integrátor s referenční separací atmosféry pro eliminaci Simmons-Burridge PGF chyby
extern "C" __global__ void hydrostatic_phi_split_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    float* __restrict__ phi,
    float* __restrict__ phi_prime,
    float* __restrict__ temp,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int p = blockIdx.z;

    if (i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];
    float phi_interface = phis[idx2];
    float phi_prime_interface = 0.0f; // Poruchový geopotenciál začíná na nule bez orografického schodu!

    for (int k = NZ - 1; k >= 0; --k) {
        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp_lay = p_bot - p_top;
        float p_mid = 0.5f * (p_top + p_bot);
        float exner = expf(KAPPA * logf(p_mid * (1.0f / P_REF)));

        int idx3 = idx3D(k, p, i, j);
        float T_k  = theta[idx3] * exner;
        float qv_pos = fmaxf(qv[idx3], 0.0f);
        float q_cond = 0.0f;
        if (qc != nullptr) q_cond += fmaxf(ld_hydro(qc, idx3), 0.0f);
        if (qi != nullptr) q_cond += fmaxf(ld_hydro(qi, idx3), 0.0f);
        if (qr != nullptr) q_cond += fmaxf(ld_hydro(qr, idx3), 0.0f);
        if (qs != nullptr) q_cond += fmaxf(ld_hydro(qs, idx3), 0.0f);
        float Tv_k = T_k * (1.0f + 0.608f * qv_pos - q_cond);
        temp[idx3] = T_k;

        float ln_p_ratio = logf(p_bot / p_top);
        float d_phi = RD * Tv_k * ln_p_ratio;
        float alpha_k = 1.0f - (p_top / dp_lay) * ln_p_ratio;

        phi[idx3]     = phi_interface + alpha_k * RD * Tv_k;
        phi_interface += d_phi;

        // Perturbace virtuální teploty vůči referenčnímu profilu T_ref = 270.0 K (optional; skip DRAM write when unused)
        if (phi_prime != nullptr) {
            float Tv_prime = Tv_k - 270.0f;
            float d_phi_prime = RD * Tv_prime * ln_p_ratio;
            phi_prime[idx3]     = phi_prime_interface + alpha_k * RD * Tv_prime;
            phi_prime_interface += d_phi_prime;
        }
    }
}

// 2a. Původní 3D Diagnostika pro zpětnou kompatibilitu benchmarků
extern "C" __global__ void hydro3d_diagnostics_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ phi,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float* __restrict__ flux_alpha,
    float* __restrict__ flux_beta,
    float* __restrict__ energy,
    float* __restrict__ ua_contra,
    float* __restrict__ ub_contra,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float u_a = u_alpha[idx3];
    float u_b = u_beta[idx3];

    float ua = g11_inv[idx2] * u_a + g12_inv[idx2] * u_b;
    float ub = g12_inv[idx2] * u_a + g22_inv[idx2] * u_b;

    ua_contra[idx3] = ua;
    ub_contra[idx3] = ub;

    float ps_val = ps[idx2];
    float p_top = A_half[k]     + B_half[k]     * ps_val;
    float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
    float dp_lay = p_bot - p_top;

    float mass_factor = sqrtG[idx2] * dp_lay;
    flux_alpha[idx3] = mass_factor * ua;
    flux_beta[idx3]  = mass_factor * ub;

    float K = 0.5f * (u_a * ua + u_b * ub);
    energy[idx3] = phi[idx3] + K;
}

// 2b. Plná 3D Diagnostika: hmotnostní toky, mechanická energie, kontravariantní vítr a škálované toky pro 3D divergenci
extern "C" __global__ void hydro3d_diagnostics_split_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ phi,
    const float* __restrict__ phi_prime,
    const float* __restrict__ sqrtG,
    const float* __restrict__ g11_inv,
    const float* __restrict__ g22_inv,
    const float* __restrict__ g12_inv,
    float* __restrict__ flux_alpha,
    float* __restrict__ flux_beta,
    float* __restrict__ energy,
    float* __restrict__ energy_prime,
    float* __restrict__ ua_contra,
    float* __restrict__ ub_contra,
    float* __restrict__ u_scaled_alpha,
    float* __restrict__ u_scaled_beta,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ phis
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x - HALO;
    int j = blockIdx.y * blockDim.y + threadIdx.y - HALO;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i < -HALO || i >= N_CUBE + HALO || j < -HALO || j >= N_CUBE + HALO) return;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float u_a = u_alpha[idx3];
    float u_b = u_beta[idx3];

    float ua = g11_inv[idx2] * u_a + g12_inv[idx2] * u_b;
    float ub = g12_inv[idx2] * u_a + g22_inv[idx2] * u_b;

    ua_contra[idx3] = ua;
    ub_contra[idx3] = ub;

    float sG = sqrtG[idx2];
    if (u_scaled_alpha != nullptr) u_scaled_alpha[idx3] = sG * ua;
    if (u_scaled_beta  != nullptr) u_scaled_beta[idx3]  = sG * ub;

    float ps_val = ps[idx2];
    float p_top = A_half[k]     + B_half[k]     * ps_val;
    float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
    float dp_lay = p_bot - p_top;

    if (flux_alpha != nullptr) {
        float mass_factor = sG * dp_lay;
        flux_alpha[idx3] = mass_factor * ua;
        flux_beta[idx3]  = mass_factor * ub;
    }

    float K = 0.5f * (u_a * ua + u_b * ub);
    if (phis != nullptr) {
        // Exact analytic Simmons-Burridge reference geopotential (T_ref = 270 K)
        // phi_ref_k = phis + RD * 270 * [ln(ps / p_bot) + alpha_k] -> 0 MB extra VRAM!
        constexpr float T_REF_PGF = 270.0f;
        float ln_p_ratio = logf(p_bot / p_top);
        float alpha_k = 1.0f - (p_top / dp_lay) * ln_p_ratio;
        float phi_ref_k = phis[idx2] + RD * T_REF_PGF * (logf(ps_val / p_bot) + alpha_k);
        energy[idx3] = (phi[idx3] - phi_ref_k) + K;
    } else {
        energy[idx3] = (phi_prime != nullptr ? phi_prime[idx3] : phi[idx3]) + K;
    }
    if (energy_prime != nullptr && phi_prime != nullptr) {
        energy_prime[idx3] = phi_prime[idx3] + K;
    }
}

// 3a. Rovnice kontinuity sloupce a vertikální pohyb W = (eta_dot * dp/deta)
extern "C" __global__ void hydro3d_continuity_sdot_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ sqrtG,
    const float* __restrict__ flux_alpha,
    const float* __restrict__ flux_beta,
    float* __restrict__ rhs_ps,
    float* __restrict__ sdot,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    float inv_sG = 1.0f / sqrtG[idx2];
    float ps_val = ps[idx2];

    float div_col[NZ];
    float col_sum = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        float dfa = diff4_alpha_3d(flux_alpha, k, p, i, j, inv_12da);
        float dfb = diff4_beta_3d(flux_beta,   k, p, i, j, inv_12da);
        float div_k = (dfa + dfb) * inv_sG;
        div_col[k] = div_k;
        col_sum += div_k;
    }

    // dp_s / dt = - sum_{k=0}^{NZ-1} D_k
    float dps_dt = -col_sum;
    rhs_ps[idx2] = dps_dt;

    float cum_div = 0.0f;
    // Runtime DT_DYN-aware vertical CFL cap (0.85 / DT_DYN across C160/C256/C320 & custom --dt)
    const float max_sdot = MAX_SDOT_CFG;

    for (int k = 0; k < NZ - 1; ++k) {
        cum_div += div_col[k];
        float B_interface = B_half[k + 1];
        float W_interface = -B_interface * dps_dt - cum_div; // Pa/s

        // Smooth Rayleigh sponge for W strictly in top lid layers (p < ~4 hPa) so 10-50 hPa polar vortex dynamics remain undamped
        const int k_w_sponge = (NZ >= 60) ? 6 : 5;
        if (k < k_w_sponge) {
            float sponge_fac = static_cast<float>(k + 1) / static_cast<float>(k_w_sponge + 1);
            W_interface *= sponge_fac;
        }

        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp_lay = fmaxf(p_bot - p_top, 1.0f);

        // sdot je vertikální layer-crossing rychlost v 1/s pro advekční operátor
        float sdot_raw = W_interface / dp_lay;
        sdot[idx3D(k, p, i, j)] = fminf(fmaxf(sdot_raw, -max_sdot), max_sdot);
    }
    sdot[idx3D(NZ - 1, p, i, j)] = 0.0f;
}

// 3a-opt. Continuity + sdot reading ua_contra/ub_contra directly (eliminates 2x 229MB flux_a/b writes in diag_3d!)
// with optional fused RK3 surface pressure update (Stage 0 & Stage 2)
extern "C" __global__ void hydro3d_continuity_sdot_fused_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    float* __restrict__ rhs_ps,
    const float* ps_base,
    float* ps_out,
    float dt_stage,
    float* __restrict__ sdot,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    float inv_sG = 1.0f / sqrtG[idx2];
    float ps_val = ps[idx2];

    // Hoist all 8 horizontal neighbor 2D (sqrtG, ps) values ONCE for the entire NZ=90 column!
    int ia_m2 = idx2D(p, i - 2, j), ia_m1 = idx2D(p, i - 1, j);
    int ia_p1 = idx2D(p, i + 1, j), ia_p2 = idx2D(p, i + 2, j);
    int ib_m2 = idx2D(p, i, j - 2), ib_m1 = idx2D(p, i, j - 1);
    int ib_p1 = idx2D(p, i, j + 1), ib_p2 = idx2D(p, i, j + 2);

    float sG_am2 = sqrtG[ia_m2], sG_am1 = sqrtG[ia_m1], sG_ap1 = sqrtG[ia_p1], sG_ap2 = sqrtG[ia_p2];
    float sG_bm2 = sqrtG[ib_m2], sG_bm1 = sqrtG[ib_m1], sG_bp1 = sqrtG[ib_p1], sG_bp2 = sqrtG[ib_p2];
    float ps_am2 = ps[ia_m2],    ps_am1 = ps[ia_m1],    ps_ap1 = ps[ia_p1],    ps_ap2 = ps[ia_p2];
    float ps_bm2 = ps[ib_m2],    ps_bm1 = ps[ib_m1],    ps_bp1 = ps[ib_p1],    ps_bp2 = ps[ib_p2];

    float div_col[NZ];
    float col_sum = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        float dA = A_half[k + 1] - A_half[k];
        float dB = B_half[k + 1] - B_half[k];
        int k_off = k * TOTAL_2D;

        float fa_p2 = sG_ap2 * (dA + dB * ps_ap2) * ua_contra[k_off + ia_p2];
        float fa_p1 = sG_ap1 * (dA + dB * ps_ap1) * ua_contra[k_off + ia_p1];
        float fa_m1 = sG_am1 * (dA + dB * ps_am1) * ua_contra[k_off + ia_m1];
        float fa_m2 = sG_am2 * (dA + dB * ps_am2) * ua_contra[k_off + ia_m2];
        float dfa = (-fa_p2 + 8.0f * fa_p1 - 8.0f * fa_m1 + fa_m2) * inv_12da;

        float fb_p2 = sG_bp2 * (dA + dB * ps_bp2) * ub_contra[k_off + ib_p2];
        float fb_p1 = sG_bp1 * (dA + dB * ps_bp1) * ub_contra[k_off + ib_p1];
        float fb_m1 = sG_bm1 * (dA + dB * ps_bm1) * ub_contra[k_off + ib_m1];
        float fb_m2 = sG_bm2 * (dA + dB * ps_bm2) * ub_contra[k_off + ib_m2];
        float dfb = (-fb_p2 + 8.0f * fb_p1 - 8.0f * fb_m1 + fb_m2) * inv_12da;

        float div_k = (dfa + dfb) * inv_sG;
        div_col[k] = div_k;
        col_sum += div_k;
    }

    float dps_dt = -col_sum;
    if (ps_out != nullptr && ps_base != nullptr) {
        ps_out[idx2] = ps_base[idx2] + dt_stage * dps_dt;
    } else if (rhs_ps != nullptr) {
        rhs_ps[idx2] = dps_dt;
    }

    float cum_div = 0.0f;
    const float max_sdot = MAX_SDOT_CFG;

    for (int k = 0; k < NZ - 1; ++k) {
        cum_div += div_col[k];
        float B_interface = B_half[k + 1];
        float W_interface = -B_interface * dps_dt - cum_div;

        const int k_w_sponge = (NZ >= 60) ? 6 : 5;
        if (k < k_w_sponge) {
            float sponge_fac = static_cast<float>(k + 1) / static_cast<float>(k_w_sponge + 1);
            W_interface *= sponge_fac;
        }

        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp_lay = fmaxf(p_bot - p_top, 1.0f);

        float sdot_raw = W_interface / dp_lay;
        sdot[idx3D(k, p, i, j)] = fminf(fmaxf(sdot_raw, -max_sdot), max_sdot);
    }
    sdot[idx3D(NZ - 1, p, i, j)] = 0.0f;
}

// 3a-opt2. Continuity + sdot + 3D Layer Divergence fused into one column pass (eliminates div_3d_contra_k reads of ua/ub/sqrtG!)
extern "C" __global__ void hydro3d_continuity_sdot_div_fused_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    float* __restrict__ rhs_ps,
    const float* ps_base,
    float* ps_out,
    float dt_stage,
    float* __restrict__ sdot,
    float* __restrict__ div_3d,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    float d_angle = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    float sG_c   = sqrtG[idx2];
    float inv_sG = 1.0f / sG_c;
    float ps_val = ps[idx2];

    // Hoist all 8 horizontal neighbor 2D (sqrtG, ps) values ONCE for the entire NZ=90 column
    int ia_m2 = idx2D(p, i - 2, j), ia_m1 = idx2D(p, i - 1, j);
    int ia_p1 = idx2D(p, i + 1, j), ia_p2 = idx2D(p, i + 2, j);
    int ib_m2 = idx2D(p, i, j - 2), ib_m1 = idx2D(p, i, j - 1);
    int ib_p1 = idx2D(p, i, j + 1), ib_p2 = idx2D(p, i, j + 2);

    float sG_am2 = sqrtG[ia_m2], sG_am1 = sqrtG[ia_m1], sG_ap1 = sqrtG[ia_p1], sG_ap2 = sqrtG[ia_p2];
    float sG_bm2 = sqrtG[ib_m2], sG_bm1 = sqrtG[ib_m1], sG_bp1 = sqrtG[ib_p1], sG_bp2 = sqrtG[ib_p2];
    float ps_am2 = ps[ia_m2],    ps_am1 = ps[ia_m1],    ps_ap1 = ps[ia_p1],    ps_ap2 = ps[ia_p2];
    float ps_bm2 = ps[ib_m2],    ps_bm1 = ps[ib_m1],    ps_bp1 = ps[ib_p1],    ps_bp2 = ps[ib_p2];

    float div_col[NZ];
    float col_sum = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        float dA = A_half[k + 1] - A_half[k];
        float dB = B_half[k + 1] - B_half[k];
        int k_off = k * TOTAL_2D;

        float uap2 = ua_contra[k_off + ia_p2];
        float uap1 = ua_contra[k_off + ia_p1];
        float uam1 = ua_contra[k_off + ia_m1];
        float uam2 = ua_contra[k_off + ia_m2];

        float ubp2 = ub_contra[k_off + ib_p2];
        float ubp1 = ub_contra[k_off + ib_p1];
        float ubm1 = ub_contra[k_off + ib_m1];
        float ubm2 = ub_contra[k_off + ib_m2];

        float fa_p2 = sG_ap2 * (dA + dB * ps_ap2) * uap2;
        float fa_p1 = sG_ap1 * (dA + dB * ps_ap1) * uap1;
        float fa_m1 = sG_am1 * (dA + dB * ps_am1) * uam1;
        float fa_m2 = sG_am2 * (dA + dB * ps_am2) * uam2;
        float dfa = (-fa_p2 + 8.0f * fa_p1 - 8.0f * fa_m1 + fa_m2) * inv_12da;

        float fb_p2 = sG_bp2 * (dA + dB * ps_bp2) * ubp2;
        float fb_p1 = sG_bp1 * (dA + dB * ps_bp1) * ubp1;
        float fb_m1 = sG_bm1 * (dA + dB * ps_bm1) * ubm1;
        float fb_m2 = sG_bm2 * (dA + dB * ps_bm2) * ubm2;
        float dfb = (-fb_p2 + 8.0f * fb_p1 - 8.0f * fb_m1 + fb_m2) * inv_12da;

        float div_k = (dfa + dfb) * inv_sG;
        div_col[k] = div_k;
        col_sum += div_k;

        if (div_3d != nullptr) {
            float dUa_da = (-sG_ap2 * uap2 + 8.0f * sG_ap1 * uap1 - 8.0f * sG_am1 * uam1 + sG_am2 * uam2) * inv_12da;
            float dUb_db = (-sG_bp2 * ubp2 + 8.0f * sG_bp1 * ubp1 - 8.0f * sG_bm1 * ubm1 + sG_bm2 * ubm2) * inv_12da;
            div_3d[k_off + idx2] = (dUa_da + dUb_db) / sG_c;
        }
    }

    float dps_dt = -col_sum;
    if (ps_out != nullptr && ps_base != nullptr) {
        ps_out[idx2] = ps_base[idx2] + dt_stage * dps_dt;
    } else if (rhs_ps != nullptr) {
        rhs_ps[idx2] = dps_dt;
    }

    float cum_div = 0.0f;
    const float max_sdot = MAX_SDOT_CFG;

    for (int k = 0; k < NZ - 1; ++k) {
        cum_div += div_col[k];
        float B_interface = B_half[k + 1];
        float W_interface = -B_interface * dps_dt - cum_div;

        const int k_w_sponge = (NZ >= 60) ? 6 : 5;
        if (k < k_w_sponge) {
            float sponge_fac = static_cast<float>(k + 1) / static_cast<float>(k_w_sponge + 1);
            W_interface *= sponge_fac;
        }

        float p_top = A_half[k]     + B_half[k]     * ps_val;
        float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
        float dp_lay = fmaxf(p_bot - p_top, 1.0f);

        float sdot_raw = W_interface / dp_lay;
        sdot[idx3D(k, p, i, j)] = fminf(fmaxf(sdot_raw, -max_sdot), max_sdot);
    }
    sdot[idx3D(NZ - 1, p, i, j)] = 0.0f;
}

// 3b-opt. Layer divergence reading ua_contra/ub_contra directly (eliminates 2x 229MB u_scaled writes in diag_3d!)
extern "C" __global__ void hydro3d_layer_divergence_contra_kernel(
    const float* __restrict__ sqrtG,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    float* __restrict__ div_3d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    int k_off = k * TOTAL_2D;

    int ia_m2 = idx2D(p, i - 2, j), ia_m1 = idx2D(p, i - 1, j);
    int ia_p1 = idx2D(p, i + 1, j), ia_p2 = idx2D(p, i + 2, j);
    int ib_m2 = idx2D(p, i, j - 2), ib_m1 = idx2D(p, i, j - 1);
    int ib_p1 = idx2D(p, i, j + 1), ib_p2 = idx2D(p, i, j + 2);

    float dUa_da = (-sqrtG[ia_p2] * ua_contra[k_off + ia_p2]
                  + 8.0f * sqrtG[ia_p1] * ua_contra[k_off + ia_p1]
                  - 8.0f * sqrtG[ia_m1] * ua_contra[k_off + ia_m1]
                  +        sqrtG[ia_m2] * ua_contra[k_off + ia_m2]) * inv_12da;
    float dUb_db = (-sqrtG[ib_p2] * ub_contra[k_off + ib_p2]
                  + 8.0f * sqrtG[ib_p1] * ub_contra[k_off + ib_p1]
                  - 8.0f * sqrtG[ib_m1] * ub_contra[k_off + ib_m1]
                  +        sqrtG[ib_m2] * ub_contra[k_off + ib_m2]) * inv_12da;

    div_3d[k_off + idx2] = (dUa_da + dUb_db) / sqrtG[idx2];
}

// 3c. Precompute 2D Simmons-Burridge PGF surface gradients once per RK3 stage (hoists 8x logf out of NZ=90 levels!)
extern "C" __global__ void precompute_pgf2d_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ phis,
    float* __restrict__ dlnps_da_out,
    float* __restrict__ dlnps_db_out,
    float* __restrict__ dpsi_da_out,
    float* __restrict__ dpsi_db_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);
    constexpr float T_REF_PGF = 270.0f;
    constexpr float RT_REF    = RD * T_REF_PGF;

    int ia_m2 = idx2D(p, i - 2, j), ia_m1 = idx2D(p, i - 1, j);
    int ia_p1 = idx2D(p, i + 1, j), ia_p2 = idx2D(p, i + 2, j);
    float lps_am2 = logf(ps[ia_m2]), lps_am1 = logf(ps[ia_m1]);
    float lps_ap1 = logf(ps[ia_p1]), lps_ap2 = logf(ps[ia_p2]);

    int ib_m2 = idx2D(p, i, j - 2), ib_m1 = idx2D(p, i, j - 1);
    int ib_p1 = idx2D(p, i, j + 1), ib_p2 = idx2D(p, i, j + 2);
    float lps_bm2 = logf(ps[ib_m2]), lps_bm1 = logf(ps[ib_m1]);
    float lps_bp1 = logf(ps[ib_p1]), lps_bp2 = logf(ps[ib_p2]);

    int idx2 = idx2D(p, i, j);
    dlnps_da_out[idx2] = (-lps_ap2 + 8.0f * lps_ap1 - 8.0f * lps_am1 + lps_am2) * inv_12da;
    dpsi_da_out[idx2]  = (-(phis[ia_p2] + RT_REF * lps_ap2)
                        + 8.0f * (phis[ia_p1] + RT_REF * lps_ap1)
                        - 8.0f * (phis[ia_m1] + RT_REF * lps_am1)
                        +        (phis[ia_m2] + RT_REF * lps_am2)) * inv_12da;

    dlnps_db_out[idx2] = (-lps_bp2 + 8.0f * lps_bp1 - 8.0f * lps_bm1 + lps_bm2) * inv_12da;
    dpsi_db_out[idx2]  = (-(phis[ib_p2] + RT_REF * lps_bp2)
                        + 8.0f * (phis[ib_p1] + RT_REF * lps_bp1)
                        - 8.0f * (phis[ib_m1] + RT_REF * lps_bm1)
                        +        (phis[ib_m2] + RT_REF * lps_bm2)) * inv_12da;
}

// 3b. 3D Vrstevní divergence rychlosti D_k = (1/sqrtG) * [ d(sqrtG*ua)/da + d(sqrtG*ub)/db ]
extern "C" __global__ void hydro3d_layer_divergence_kernel(
    const float* __restrict__ sqrtG,
    const float* __restrict__ u_scaled_alpha,
    const float* __restrict__ u_scaled_beta,
    float* __restrict__ div_3d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float dUa_da = diff4_alpha_3d(u_scaled_alpha, k, p, i, j, inv_12da);
    float dUb_db = diff4_beta_3d(u_scaled_beta,   k, p, i, j, inv_12da);

    div_3d[idx3] = (dUa_da + dUb_db) / sqrtG[idx2];
}

// 4. Sdílená výpočetní logika 3D RHS dynamického jádra s vrstevním tlumením divergence a referenční PGF
__device__ inline void compute_hydro3d_rhs(
    int i, int j, int k, int p,
    const float* __restrict__ lat,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ energy,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const float* __restrict__ div_3d,
    aux_t* __restrict__ rhs_theta,
    aux_t* __restrict__ rhs_qv,
    aux_t* __restrict__ rhs_ua,
    aux_t* __restrict__ rhs_ub,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float nu_div,
    const float* __restrict__ phis
) {
    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);
    float inv_6da  = 1.0f / (6.0f * d_angle);
    const float inv_dsig = 1.0f;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float sG = sqrtG[idx2];
    float inv_sG = 1.0f / sG;
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val = ps[idx2];
    float p_top = A_half[k]     + B_half[k]     * ps_val;
    float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
    float dp_lay = p_bot - p_top;
    float ln_p   = logf(p_bot / p_top);
    float alpha_k = 1.0f - (p_top / dp_lay) * ln_p;
    float delta_B = B_half[k + 1] - B_half[k];

    float Tv_k = temp[idx3] * (1.0f + 0.608f * fmaxf(qv[idx3], 0.0f));

    float dE_da = diff4_alpha_3d(energy, k, p, i, j, inv_12da);
    float dE_db = diff4_beta_3d(energy,  k, p, i, j, inv_12da);

    float pgf_a, pgf_b;
    if (phis != nullptr) {
        // Simmons-Burridge (1981) reference-atmosphere PGF separation (T_ref = 270 K)
        // energy holds phi_prime + K; cancels isothermal steep-orography PGF error identically
        // and cuts realistic standard-atmosphere mountain PGF noise 4-6x across all tropospheric levels.
        constexpr float T_REF_PGF = 270.0f;
        float c_geo = (B_half[k] * ln_p + alpha_k * delta_B) / dp_lay;
        float pgf_prime_ps = RD * (Tv_k - T_REF_PGF) * c_geo * ps_val;

        int ia_m2 = idx2D(p, i - 2, j), ia_m1 = idx2D(p, i - 1, j);
        int ia_p1 = idx2D(p, i + 1, j), ia_p2 = idx2D(p, i + 2, j);
        float lps_am2 = logf(ps[ia_m2]), lps_am1 = logf(ps[ia_m1]);
        float lps_ap1 = logf(ps[ia_p1]), lps_ap2 = logf(ps[ia_p2]);
        float dlnps_da = (-lps_ap2 + 8.0f * lps_ap1 - 8.0f * lps_am1 + lps_am2) * inv_12da;
        float dpsi_da  = (-(phis[ia_p2] + RD * T_REF_PGF * lps_ap2)
                         + 8.0f * (phis[ia_p1] + RD * T_REF_PGF * lps_ap1)
                         - 8.0f * (phis[ia_m1] + RD * T_REF_PGF * lps_am1)
                         +        (phis[ia_m2] + RD * T_REF_PGF * lps_am2)) * inv_12da;

        int ib_m2 = idx2D(p, i, j - 2), ib_m1 = idx2D(p, i, j - 1);
        int ib_p1 = idx2D(p, i, j + 1), ib_p2 = idx2D(p, i, j + 2);
        float lps_bm2 = logf(ps[ib_m2]), lps_bm1 = logf(ps[ib_m1]);
        float lps_bp1 = logf(ps[ib_p1]), lps_bp2 = logf(ps[ib_p2]);
        float dlnps_db = (-lps_bp2 + 8.0f * lps_bp1 - 8.0f * lps_bm1 + lps_bm2) * inv_12da;
        float dpsi_db  = (-(phis[ib_p2] + RD * T_REF_PGF * lps_bp2)
                         + 8.0f * (phis[ib_p1] + RD * T_REF_PGF * lps_bp1)
                         - 8.0f * (phis[ib_m1] + RD * T_REF_PGF * lps_bm1)
                         +        (phis[ib_m2] + RD * T_REF_PGF * lps_bm2)) * inv_12da;

        pgf_a = -(dE_da + pgf_prime_ps * dlnps_da + dpsi_da);
        pgf_b = -(dE_db + pgf_prime_ps * dlnps_db + dpsi_db);
    } else {
        float pgf_factor = (RD * Tv_k / dp_lay) * (B_half[k] * ln_p + alpha_k * delta_B);
        float dps_da = diff4_alpha_3d(ps, 0, p, i, j, inv_12da);
        float dps_db = diff4_beta_3d(ps,  0, p, i, j, inv_12da);
        pgf_a = -(dE_da + pgf_factor * dps_da);
        pgf_b = -(dE_db + pgf_factor * dps_db);
    }

    float dub_da = diff4_alpha_3d(u_beta,  k, p, i, j, inv_12da);
    float dua_db = diff4_beta_3d(u_alpha,  k, p, i, j, inv_12da);
    float abs_vort = (dub_da - dua_db) * inv_sG + 2.0f * OMEGA * sinf(lat[idx2]);

    // Horizontální advekce skalárů schématem Upwind 3. řádu
    float dth_da = up3_alpha_3d(theta, k, p, i, j, ua, inv_6da);
    float dth_db = up3_beta_3d(theta,  k, p, i, j, ub, inv_6da);
    float h_adv_th = -(ua * dth_da + ub * dth_db);

    float dqv_da = up3_alpha_3d(qv, k, p, i, j, ua, inv_6da);
    float dqv_db = up3_beta_3d(qv,  k, p, i, j, ub, inv_6da);
    float h_adv_qv = -(ua * dqv_da + ub * dqv_db);

    // Vertikální advekce 3. řádu (UP3)
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0) {
        // Undo asymmetric dp_{k-1} normalization in sdot[k-1] = W_{k-1/2} / dp_{k-1}
        // so sdot_mid = 0.5 * (W_{k+1/2} + W_{k-1/2}) / dp_lay[k]
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_km1 = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / fmaxf(dp_lay, 1.0f));
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float v_adv_th = -sdot_mid * up3_p_3d(theta,   k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_qv = -sdot_mid * up3_p_3d(qv,      k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_ua = -sdot_mid * up3_p_3d(u_alpha, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_ub = -sdot_mid * up3_p_3d(u_beta,  k, p, i, j, sdot_mid, ps_val, A_half, B_half);

    // Resolution-consistent isotropic biharmonic hyperviscosity + upper-lid thermal wave sponge
    const int k_sponge = (NZ >= 60) ? 10 : 8; // p < ~8 hPa in L90
    float visc_coeff = (k < k_sponge) ? (VISC_COEFF_BASE + 4.0f * VISC_COEFF_BASE * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge)) : VISC_COEFF_BASE;
    float diss_ua = visc_coeff * hypervis4_3d(u_alpha, k, p, i, j);
    float diss_ub = visc_coeff * hypervis4_3d(u_beta,  k, p, i, j);

    // Top-lid excess-speed soft cap ONLY for k < 5 (p < ~3.5 hPa) and wspd > 95 m/s:
    // Prevents >120 m/s lid blowups without applying zonal-mean Rayleigh friction to normal 30-85 m/s polar night jets
    // (which previously forced artificial Downward Control polar warming through 10-50 hPa).
    if (k < 5) {
        float u1 = u_alpha[idx3];
        float u2 = u_beta[idx3];
        float wspd_k = sqrtf(fmaxf(ua * u1 + ub * u2, 0.0f));
        const float w_cap = 95.0f;
        if (wspd_k > w_cap) {
            float s_norm = static_cast<float>(5 - k) / 5.0f;
            float r_cap = (12.0f / 86400.0f) * (s_norm * s_norm) * ((wspd_k - w_cap) / wspd_k);
            diss_ua -= r_cap * u1;
            diss_ub -= r_cap * u2;
        }
    }

    // 3D Divergence Damping:
    // Retains full acoustic/gravity wave damping in upper sponge layer (k < k_sponge),
    // and tapers smoothly through the troposphere to preserve baroclinic frontal convergence (k=4..9)
    float div_damp_a = 0.0f;
    float div_damp_b = 0.0f;
    if (div_3d != nullptr && nu_div > 0.0f) {
        float nu_div_lay;
        if (k < k_sponge) {
            nu_div_lay = nu_div * (1.0f + 2.0f * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge));
        } else {
            // Taper smoothly with height in the troposphere (from nu_div at tropopause to 0.12*nu_div at ground)
            float k_norm = static_cast<float>(k - k_sponge) / static_cast<float>(NZ - 1 - k_sponge);
            nu_div_lay = nu_div * fmaxf(1.0f - 0.88f * (k_norm * k_norm), 0.12f);
        }
        float ddiv_da = diff4_alpha_3d(div_3d, k, p, i, j, inv_12da);
        float ddiv_db = diff4_beta_3d(div_3d, k, p, i, j, inv_12da);
        div_damp_a = nu_div_lay * ddiv_da;
        div_damp_b = nu_div_lay * ddiv_db;
    }

    // 2D Smagorinsky flow-dependent deformation viscosity (all resolutions):
    // Selectively drains downscale enstrophy inside sharp baroclinic fronts & jet streaks
    // while leaving planetary waves (k=1..3) undamped.
    float smag_th = (k < k_sponge) ? (0.5f * visc_coeff * hypervis4_3d(theta, k, p, i, j)) : 0.0f;
    float smag_qv = 0.0f;
    if constexpr (true) {
        if (k >= k_sponge) {
            float inv_2da = 0.5f / d_angle;
            float dua_da = (ua_contra[idx3D(k, p, i + 1, j)] - ua_contra[idx3D(k, p, i - 1, j)]) * inv_2da;
            float dub_db = (ub_contra[idx3D(k, p, i, j + 1)] - ub_contra[idx3D(k, p, i, j - 1)]) * inv_2da;
            float dua_db = (ua_contra[idx3D(k, p, i, j + 1)] - ua_contra[idx3D(k, p, i, j - 1)]) * inv_2da;
            float dub_da = (ub_contra[idx3D(k, p, i + 1, j)] - ub_contra[idx3D(k, p, i - 1, j)]) * inv_2da;
            float def_T  = dua_da - dub_db;
            float def_S  = dua_db + dub_da;
            float def_mag = sqrtf(def_T * def_T + def_S * def_S);
            // C_s = 0.20 (C_s^2 = 0.04); nu_smag / dx^2 = C_s^2 * |D| [s^-1], capped safely for RK3 CFL
            float k_smag = fminf(0.04f * def_mag, 0.0008f);
            float lap_ua = u_alpha[idx3D(k, p, i + 1, j)] + u_alpha[idx3D(k, p, i - 1, j)]
                         + u_alpha[idx3D(k, p, i, j + 1)] + u_alpha[idx3D(k, p, i, j - 1)] - 4.0f * u_alpha[idx3];
            float lap_ub = u_beta[idx3D(k, p, i + 1, j)]  + u_beta[idx3D(k, p, i - 1, j)]
                         + u_beta[idx3D(k, p, i, j + 1)]  + u_beta[idx3D(k, p, i, j - 1)]  - 4.0f * u_beta[idx3];
            float lap_th = theta[idx3D(k, p, i + 1, j)]   + theta[idx3D(k, p, i - 1, j)]
                         + theta[idx3D(k, p, i, j + 1)]   + theta[idx3D(k, p, i, j - 1)]   - 4.0f * theta[idx3];
            float lap_qv = qv[idx3D(k, p, i + 1, j)]      + qv[idx3D(k, p, i - 1, j)]
                         + qv[idx3D(k, p, i, j + 1)]      + qv[idx3D(k, p, i, j - 1)]      - 4.0f * qv[idx3];
            diss_ua += k_smag * lap_ua;
            diss_ub += k_smag * lap_ub;
            // Exp 5: Taper scalar Smagorinsky by (1 - B_mid)^2 so terrain-following sigma levels
            // do not artificially cool mountain peaks (-1.38 K/d) or pump upslope moisture!
            float B_mid = 0.5f * (B_half[k] + B_half[k + 1]);
            float sig_taper = (1.0f - B_mid) * (1.0f - B_mid);
            smag_th  = 0.5f * k_smag * sig_taper * lap_th; // Pr_smag = 2.0
            smag_qv  = 0.5f * k_smag * sig_taper * lap_qv;
        }
    }

    st_aux(rhs_theta, idx3, h_adv_th + v_adv_th + smag_th);
    st_aux(rhs_qv,    idx3, h_adv_qv + v_adv_qv + smag_qv);
    st_aux(rhs_ua,    idx3,  sG * abs_vort * ub + pgf_a + v_adv_ua + diss_ua + div_damp_a);
    st_aux(rhs_ub,    idx3, -sG * abs_vort * ua + pgf_b + v_adv_ub + diss_ub + div_damp_b);
}

// 4a. Původní 3D RHS kernel pro zpětnou kompatibilitu benchmarků
extern "C" __global__ void hydro3d_rhs_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ energy,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    aux_t* __restrict__ rhs_theta,
    aux_t* __restrict__ rhs_qv,
    aux_t* __restrict__ rhs_ua,
    aux_t* __restrict__ rhs_ub,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    compute_hydro3d_rhs(
        i, j, k, p,
        lat, sqrtG, ps, theta, qv, temp,
        u_alpha, u_beta, energy, ua_contra, ub_contra, sdot,
        nullptr, rhs_theta, rhs_qv, rhs_ua, rhs_ub,
        A_half, B_half, 0.0f, nullptr
    );
}

// 4b. Plně tlumený 3D RHS kernel pro operativní předpovědi a S2S simulace
extern "C" __global__ void hydro3d_rhs_damped_kernel(
    const float* __restrict__ lat,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ energy,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const float* __restrict__ div_3d,
    aux_t* __restrict__ rhs_theta,
    aux_t* __restrict__ rhs_qv,
    aux_t* __restrict__ rhs_ua,
    aux_t* __restrict__ rhs_ub,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float nu_div,
    const float* __restrict__ phis
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    compute_hydro3d_rhs(
        i, j, k, p,
        lat, sqrtG, ps, theta, qv, temp,
        u_alpha, u_beta, energy, ua_contra, ub_contra, sdot,
        div_3d, rhs_theta, rhs_qv, rhs_ua, rhs_ub,
        A_half, B_half, nu_div, phis
    );
}

// 4c. Optimized 3D RHS kernel using hoisted 2D PGF gradients & Coriolis + optional fused RK3 update (Stage 0 & 2)
// Eliminates 8x logf(ps[nb]) + sinf(lat) per vertical level across NZ=90, and skips RHS DRAM round-trip on Stage 0 & 2.
extern "C" __global__ void hydro3d_rhs_fused_kernel(
    const float* __restrict__ coriolis,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ps,
    const float* __restrict__ dlnps_da_2d,
    const float* __restrict__ dlnps_db_2d,
    const float* __restrict__ dpsi_da_2d,
    const float* __restrict__ dpsi_db_2d,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ energy,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const float* __restrict__ div_3d,
    aux_t* __restrict__ rhs_theta,
    aux_t* __restrict__ rhs_qv,
    aux_t* __restrict__ rhs_ua,
    aux_t* __restrict__ rhs_ub,
    const float* th_base, float* th_out,
    const float* qv_base, float* qv_out,
    const float* ua_base, float* ua_out,
    const float* ub_base, float* ub_out,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float nu_div,
    float dt_stage,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);
    float inv_6da  = 1.0f / (6.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);

    float sG = sqrtG[idx2];
    float inv_sG = 1.0f / sG;
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val = ps[idx2];
    float p_top = A_half[k]     + B_half[k]     * ps_val;
    float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
    float dp_lay = p_bot - p_top;
    float ln_p   = logf(p_bot / p_top);
    float alpha_k = 1.0f - (p_top / dp_lay) * ln_p;
    float delta_B = B_half[k + 1] - B_half[k];

    float q_cond = 0.0f;
    if (qc != nullptr) q_cond += fmaxf(ld_hydro(qc, idx3), 0.0f);
    if (qi != nullptr) q_cond += fmaxf(ld_hydro(qi, idx3), 0.0f);
    if (qr != nullptr) q_cond += fmaxf(ld_hydro(qr, idx3), 0.0f);
    if (qs != nullptr) q_cond += fmaxf(ld_hydro(qs, idx3), 0.0f);
    float Tv_k = temp[idx3] * (1.0f + 0.608f * fmaxf(qv[idx3], 0.0f) - q_cond);

    float dE_da = diff4_alpha_3d(energy, k, p, i, j, inv_12da);
    float dE_db = diff4_beta_3d(energy,  k, p, i, j, inv_12da);

    constexpr float T_REF_PGF = 270.0f;
    float c_geo = (B_half[k] * ln_p + alpha_k * delta_B) / dp_lay;
    float pgf_prime_ps = RD * (Tv_k - T_REF_PGF) * c_geo * ps_val;
    float pgf_a = -(dE_da + pgf_prime_ps * dlnps_da_2d[idx2] + dpsi_da_2d[idx2]);
    float pgf_b = -(dE_db + pgf_prime_ps * dlnps_db_2d[idx2] + dpsi_db_2d[idx2]);

    int idx_ip1 = idx3D(k, p, i + 1, j), idx_im1 = idx3D(k, p, i - 1, j);
    int idx_ip2 = idx3D(k, p, i + 2, j), idx_im2 = idx3D(k, p, i - 2, j);
    int idx_jp1 = idx3D(k, p, i, j + 1), idx_jm1 = idx3D(k, p, i, j - 1);
    int idx_jp2 = idx3D(k, p, i, j + 2), idx_jm2 = idx3D(k, p, i, j - 2);

    // Load each 2D horizontal stencil ONCE and reuse across diff4, UP3, hypervis4, and Smagorinsky!
    float ua_c = u_alpha[idx3], ua_ip1 = u_alpha[idx_ip1], ua_im1 = u_alpha[idx_im1], ua_jp1 = u_alpha[idx_jp1], ua_jm1 = u_alpha[idx_jm1];
    float ua_ip2 = u_alpha[idx_ip2], ua_im2 = u_alpha[idx_im2], ua_jp2 = u_alpha[idx_jp2], ua_jm2 = u_alpha[idx_jm2];
    float ub_c = u_beta[idx3],  ub_ip1 = u_beta[idx_ip1],  ub_im1 = u_beta[idx_im1],  ub_jp1 = u_beta[idx_jp1],  ub_jm1 = u_beta[idx_jm1];
    float ub_ip2 = u_beta[idx_ip2],  ub_im2 = u_beta[idx_im2],  ub_jp2 = u_beta[idx_jp2],  ub_jm2 = u_beta[idx_jm2];

    float dub_da = (-ub_ip2 + 8.0f * ub_ip1 - 8.0f * ub_im1 + ub_im2) * inv_12da;
    float dua_db = (-ua_jp2 + 8.0f * ua_jp1 - 8.0f * ua_jm1 + ua_jm2) * inv_12da;
    float abs_vort = (dub_da - dua_db) * inv_sG + coriolis[idx2];

    float th_c = theta[idx3], th_ip1 = theta[idx_ip1], th_im1 = theta[idx_im1], th_jp1 = theta[idx_jp1], th_jm1 = theta[idx_jm1];
    float dth_da = (ua >= 0.0f) ? (2.0f * th_ip1 + 3.0f * th_c - 6.0f * th_im1 + theta[idx_im2]) * inv_6da
                                : (-theta[idx_ip2] + 6.0f * th_ip1 - 3.0f * th_c - 2.0f * th_im1) * inv_6da;
    float dth_db = (ub >= 0.0f) ? (2.0f * th_jp1 + 3.0f * th_c - 6.0f * th_jm1 + theta[idx_jm2]) * inv_6da
                                : (-theta[idx_jp2] + 6.0f * th_jp1 - 3.0f * th_c - 2.0f * th_jm1) * inv_6da;
    float h_adv_th = -(ua * dth_da + ub * dth_db);

    float qv_c = qv[idx3], qv_ip1 = qv[idx_ip1], qv_im1 = qv[idx_im1], qv_jp1 = qv[idx_jp1], qv_jm1 = qv[idx_jm1];
    float dqv_da = (ua >= 0.0f) ? (2.0f * qv_ip1 + 3.0f * qv_c - 6.0f * qv_im1 + qv[idx_im2]) * inv_6da
                                : (-qv[idx_ip2] + 6.0f * qv_ip1 - 3.0f * qv_c - 2.0f * qv_im1) * inv_6da;
    float dqv_db = (ub >= 0.0f) ? (2.0f * qv_jp1 + 3.0f * qv_c - 6.0f * qv_jm1 + qv[idx_jm2]) * inv_6da
                                : (-qv[idx_jp2] + 6.0f * qv_jp1 - 3.0f * qv_c - 2.0f * qv_jm1) * inv_6da;
    float h_adv_qv = -(ua * dqv_da + ub * dqv_db);

    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0) {
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_km1 = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / fmaxf(dp_lay, 1.0f));
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float v_adv_th = -sdot_mid * up3_p_3d(theta,   k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_qv = -sdot_mid * up3_p_3d(qv,      k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_ua = -sdot_mid * up3_p_3d(u_alpha, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_ub = -sdot_mid * up3_p_3d(u_beta,  k, p, i, j, sdot_mid, ps_val, A_half, B_half);

    const int k_sponge = (NZ >= 60) ? 10 : 8;
    float visc_coeff = (k < k_sponge) ? (VISC_COEFF_BASE + 4.0f * VISC_COEFF_BASE * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge)) : VISC_COEFF_BASE;
    float ua_diag = u_alpha[idx3D(k, p, i + 1, j + 1)] + u_alpha[idx3D(k, p, i - 1, j + 1)]
                  + u_alpha[idx3D(k, p, i + 1, j - 1)] + u_alpha[idx3D(k, p, i - 1, j - 1)];
    float ub_diag = u_beta[idx3D(k, p, i + 1, j + 1)]  + u_beta[idx3D(k, p, i - 1, j + 1)]
                  + u_beta[idx3D(k, p, i + 1, j - 1)]  + u_beta[idx3D(k, p, i - 1, j - 1)];
    float hv_ua = 0.5f * (-(ua_im2 - 4.0f * ua_im1 + 6.0f * ua_c - 4.0f * ua_ip1 + ua_ip2)
                          -(ua_jm2 - 4.0f * ua_jm1 + 6.0f * ua_c - 4.0f * ua_jp1 + ua_jp2)
                          -2.0f * (ua_diag - 2.0f * (ua_im1 + ua_ip1 + ua_jm1 + ua_jp1) + 4.0f * ua_c));
    float hv_ub = 0.5f * (-(ub_im2 - 4.0f * ub_im1 + 6.0f * ub_c - 4.0f * ub_ip1 + ub_ip2)
                          -(ub_jm2 - 4.0f * ub_jm1 + 6.0f * ub_c - 4.0f * ub_jp1 + ub_jp2)
                          -2.0f * (ub_diag - 2.0f * (ub_im1 + ub_ip1 + ub_jm1 + ub_jp1) + 4.0f * ub_c));
    float diss_ua = visc_coeff * hv_ua;
    float diss_ub = visc_coeff * hv_ub;

    if (k < 5) {
        float wspd_k = sqrtf(fmaxf(ua * ua_c + ub * ub_c, 0.0f));
        const float w_cap = 95.0f;
        if (wspd_k > w_cap) {
            float s_norm = static_cast<float>(5 - k) / 5.0f;
            float r_cap = (12.0f / 86400.0f) * (s_norm * s_norm) * ((wspd_k - w_cap) / wspd_k);
            diss_ua -= r_cap * ua_c;
            diss_ub -= r_cap * ub_c;
        }
    }

    float div_damp_a = 0.0f;
    float div_damp_b = 0.0f;
    if (div_3d != nullptr && nu_div > 0.0f) {
        float nu_div_lay;
        if (k < k_sponge) {
            nu_div_lay = nu_div * (1.0f + 2.0f * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge));
        } else {
            float k_norm = static_cast<float>(k - k_sponge) / static_cast<float>(NZ - 1 - k_sponge);
            nu_div_lay = nu_div * fmaxf(1.0f - 0.88f * (k_norm * k_norm), 0.12f);
        }
        float ddiv_da = diff4_alpha_3d(div_3d, k, p, i, j, inv_12da);
        float ddiv_db = diff4_beta_3d(div_3d, k, p, i, j, inv_12da);
        div_damp_a = nu_div_lay * ddiv_da;
        div_damp_b = nu_div_lay * ddiv_db;
    }

    float smag_th = (k < k_sponge) ? (0.5f * visc_coeff * hypervis4_3d(theta, k, p, i, j)) : 0.0f;
    float smag_qv = 0.0f;
    if (k >= k_sponge) {
        float inv_2da = 0.5f / d_angle;
        float dua_da = (ua_contra[idx_ip1] - ua_contra[idx_im1]) * inv_2da;
        float dub_db = (ub_contra[idx_jp1] - ub_contra[idx_jm1]) * inv_2da;
        float dua_db = (ua_contra[idx_jp1] - ua_contra[idx_jm1]) * inv_2da;
        float dub_da = (ub_contra[idx_ip1] - ub_contra[idx_im1]) * inv_2da;
        float def_T  = dua_da - dub_db;
        float def_S  = dua_db + dub_da;
        float def_mag = sqrtf(def_T * def_T + def_S * def_S);
        float k_smag = fminf(0.04f * def_mag, 0.0008f);
        float lap_ua = ua_ip1 + ua_im1 + ua_jp1 + ua_jm1 - 4.0f * ua_c;
        float lap_ub = ub_ip1 + ub_im1 + ub_jp1 + ub_jm1 - 4.0f * ub_c;
        float lap_th = th_ip1 + th_im1 + th_jp1 + th_jm1 - 4.0f * th_c;
        float lap_qv = qv_ip1 + qv_im1 + qv_jp1 + qv_jm1 - 4.0f * qv_c;
        diss_ua += k_smag * lap_ua;
        diss_ub += k_smag * lap_ub;
        float B_mid = 0.5f * (B_half[k] + B_half[k + 1]);
        float sig_taper = (1.0f - B_mid) * (1.0f - B_mid);
        smag_th  = 0.5f * k_smag * sig_taper * lap_th;
        smag_qv  = 0.5f * k_smag * sig_taper * lap_qv;
    }

    float r_th = h_adv_th + v_adv_th + smag_th;
    float r_qv = h_adv_qv + v_adv_qv + smag_qv;
    float r_ua =  sG * abs_vort * ub + pgf_a + v_adv_ua + diss_ua + div_damp_a;
    float r_ub = -sG * abs_vort * ua + pgf_b + v_adv_ub + diss_ub + div_damp_b;

    if (th_out != nullptr) {
        // Stage 0 passes th_base == nullptr to reuse already-loaded (th_c, qv_c, ua_c, ub_c) in registers!
        float b_th = (th_base != nullptr) ? th_base[idx3] : th_c;
        float b_qv = (qv_base != nullptr) ? qv_base[idx3] : qv_c;
        float b_ua = (ua_base != nullptr) ? ua_base[idx3] : ua_c;
        float b_ub = (ub_base != nullptr) ? ub_base[idx3] : ub_c;
        float qv_next = b_qv + dt_stage * r_qv;
        if (qv_next < 0.0f) {
            float r_qv_up1 = up1_3d_rhs(qv, k, p, i, j, ua, ub, sdot_mid, 1.0f / d_angle, ps_val, A_half, B_half);
            qv_next = fmaxf(b_qv + dt_stage * (r_qv_up1 + smag_qv), 0.0f);
        }
        th_out[idx3] = b_th + dt_stage * r_th;
        qv_out[idx3] = qv_next;
        ua_out[idx3] = b_ua + dt_stage * r_ua;
        ub_out[idx3] = b_ub + dt_stage * r_ub;
    } else {
        st_aux(rhs_theta, idx3, r_th);
        st_aux(rhs_qv,    idx3, r_qv);
        st_aux(rhs_ua,    idx3, r_ua);
        st_aux(rhs_ub,    idx3, r_ub);
    }
}

// 4d. Cache-friendly split of 3D RHS into Scalar (theta, qv) + Momentum (ua, ub) kernels.
// Cuts simultaneous 3D stencil streams in half on C320 (prevents 18-stream L2 thrashing) with zero physics change.
extern "C" __global__ void hydro3d_rhs_scalars_fused_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    aux_t* __restrict__ rhs_theta,
    aux_t* __restrict__ rhs_qv,
    const float* th_base, float* th_out,
    const float* qv_base, float* qv_out,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float dt_stage
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_6da  = 1.0f / (6.0f * d_angle);
    const float inv_dsig = 1.0f;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);
    int idx_ip1 = idx3D(k, p, i + 1, j), idx_im1 = idx3D(k, p, i - 1, j);
    int idx_ip2 = idx3D(k, p, i + 2, j), idx_im2 = idx3D(k, p, i - 2, j);
    int idx_jp1 = idx3D(k, p, i, j + 1), idx_jm1 = idx3D(k, p, i, j - 1);
    int idx_jp2 = idx3D(k, p, i, j + 2), idx_jm2 = idx3D(k, p, i, j - 2);

    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float th_c = theta[idx3], th_ip1 = theta[idx_ip1], th_im1 = theta[idx_im1], th_jp1 = theta[idx_jp1], th_jm1 = theta[idx_jm1];
    float dth_da = (ua >= 0.0f) ? (2.0f * th_ip1 + 3.0f * th_c - 6.0f * th_im1 + theta[idx_im2]) * inv_6da
                                : (-theta[idx_ip2] + 6.0f * th_ip1 - 3.0f * th_c - 2.0f * th_im1) * inv_6da;
    float dth_db = (ub >= 0.0f) ? (2.0f * th_jp1 + 3.0f * th_c - 6.0f * th_jm1 + theta[idx_jm2]) * inv_6da
                                : (-theta[idx_jp2] + 6.0f * th_jp1 - 3.0f * th_c - 2.0f * th_jm1) * inv_6da;
    float h_adv_th = -(ua * dth_da + ub * dth_db);

    float qv_c = qv[idx3], qv_ip1 = qv[idx_ip1], qv_im1 = qv[idx_im1], qv_jp1 = qv[idx_jp1], qv_jm1 = qv[idx_jm1];
    float dqv_da = (ua >= 0.0f) ? (2.0f * qv_ip1 + 3.0f * qv_c - 6.0f * qv_im1 + qv[idx_im2]) * inv_6da
                                : (-qv[idx_ip2] + 6.0f * qv_ip1 - 3.0f * qv_c - 2.0f * qv_im1) * inv_6da;
    float dqv_db = (ub >= 0.0f) ? (2.0f * qv_jp1 + 3.0f * qv_c - 6.0f * qv_jm1 + qv[idx_jm2]) * inv_6da
                                : (-qv[idx_jp2] + 6.0f * qv_jp1 - 3.0f * qv_c - 2.0f * qv_jm1) * inv_6da;
    float h_adv_qv = -(ua * dqv_da + ub * dqv_db);

    float ps_val   = ps[idx2];
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0) {
        float p_top     = A_half[k]     + B_half[k]     * ps_val;
        float p_bot     = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_lay    = fmaxf(p_bot - p_top, 1.0f);
        float dp_km1    = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / dp_lay);
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float v_adv_th = -sdot_mid * up3_p_3d(theta, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_qv = -sdot_mid * up3_p_3d(qv,    k, p, i, j, sdot_mid, ps_val, A_half, B_half);

    const int k_sponge = (NZ >= 60) ? 10 : 8;
    float visc_lid = (k < k_sponge) ? (VISC_COEFF_BASE + 4.0f * VISC_COEFF_BASE * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge)) : 0.0f;
    float smag_th = (k < k_sponge) ? (0.5f * visc_lid * hypervis4_3d(theta, k, p, i, j)) : 0.0f;
    float smag_qv = 0.0f;
    if (k >= k_sponge) {
        float inv_2da = 0.5f / d_angle;
        float dua_da = (ua_contra[idx_ip1] - ua_contra[idx_im1]) * inv_2da;
        float dub_db = (ub_contra[idx_jp1] - ub_contra[idx_jm1]) * inv_2da;
        float dua_db = (ua_contra[idx_jp1] - ua_contra[idx_jm1]) * inv_2da;
        float dub_da = (ub_contra[idx_ip1] - ub_contra[idx_im1]) * inv_2da;
        float def_T  = dua_da - dub_db;
        float def_S  = dua_db + dub_da;
        float k_smag = fminf(0.04f * sqrtf(def_T * def_T + def_S * def_S), 0.0008f);
        float B_mid = 0.5f * (B_half[k] + B_half[k + 1]);
        float sig_taper = (1.0f - B_mid) * (1.0f - B_mid);
        float lap_th = th_ip1 + th_im1 + th_jp1 + th_jm1 - 4.0f * th_c;
        float lap_qv = qv_ip1 + qv_im1 + qv_jp1 + qv_jm1 - 4.0f * qv_c;
        smag_th = 0.5f * k_smag * sig_taper * lap_th;
        smag_qv = 0.5f * k_smag * sig_taper * lap_qv;
    }

    float r_th = h_adv_th + v_adv_th + smag_th;
    float r_qv = h_adv_qv + v_adv_qv + smag_qv;

    if (th_out != nullptr) {
        float b_th = (th_base != nullptr) ? th_base[idx3] : th_c;
        float b_qv = (qv_base != nullptr) ? qv_base[idx3] : qv_c;
        float qv_next = b_qv + dt_stage * r_qv;
        if (qv_next < 0.0f) {
            float r_qv_up1 = up1_3d_rhs(qv, k, p, i, j, ua, ub, sdot_mid, 1.0f / d_angle, ps_val, A_half, B_half);
            qv_next = fmaxf(b_qv + dt_stage * (r_qv_up1 + smag_qv), 0.0f);
        }
        th_out[idx3] = b_th + dt_stage * r_th;
        qv_out[idx3] = qv_next;
    } else {
        st_aux(rhs_theta, idx3, r_th);
        st_aux(rhs_qv,    idx3, r_qv);
    }
}

extern "C" __global__ void hydro3d_rhs_momentum_fused_kernel(
    const float* __restrict__ coriolis,
    const float* __restrict__ sqrtG,
    const float* __restrict__ ps,
    const float* __restrict__ dlnps_da_2d,
    const float* __restrict__ dlnps_db_2d,
    const float* __restrict__ dpsi_da_2d,
    const float* __restrict__ dpsi_db_2d,
    const float* __restrict__ qv,
    const float* __restrict__ temp,
    const float* __restrict__ u_alpha,
    const float* __restrict__ u_beta,
    const float* __restrict__ energy,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const float* __restrict__ div_3d,
    aux_t* __restrict__ rhs_ua,
    aux_t* __restrict__ rhs_ub,
    const float* ua_base, float* ua_out,
    const float* ub_base, float* ub_out,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float nu_div,
    float dt_stage,
    const hydro_t* __restrict__ qc,
    const hydro_t* __restrict__ qi,
    const hydro_t* __restrict__ qr,
    const hydro_t* __restrict__ qs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);
    int idx_ip1 = idx3D(k, p, i + 1, j), idx_im1 = idx3D(k, p, i - 1, j);
    int idx_ip2 = idx3D(k, p, i + 2, j), idx_im2 = idx3D(k, p, i - 2, j);
    int idx_jp1 = idx3D(k, p, i, j + 1), idx_jm1 = idx3D(k, p, i, j - 1);
    int idx_jp2 = idx3D(k, p, i, j + 2), idx_jm2 = idx3D(k, p, i, j - 2);

    float sG = sqrtG[idx2];
    float inv_sG = 1.0f / sG;
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val = ps[idx2];
    float p_top = A_half[k]     + B_half[k]     * ps_val;
    float p_bot = A_half[k + 1] + B_half[k + 1] * ps_val;
    float dp_lay = p_bot - p_top;
    float ln_p   = logf(p_bot / p_top);
    float alpha_k = 1.0f - (p_top / dp_lay) * ln_p;
    float delta_B = B_half[k + 1] - B_half[k];

    float q_cond = 0.0f;
    if (qc != nullptr) q_cond += fmaxf(ld_hydro(qc, idx3), 0.0f);
    if (qi != nullptr) q_cond += fmaxf(ld_hydro(qi, idx3), 0.0f);
    if (qr != nullptr) q_cond += fmaxf(ld_hydro(qr, idx3), 0.0f);
    if (qs != nullptr) q_cond += fmaxf(ld_hydro(qs, idx3), 0.0f);
    float Tv_k = temp[idx3] * (1.0f + 0.608f * fmaxf(qv[idx3], 0.0f) - q_cond);

    float dE_da = diff4_alpha_3d(energy, k, p, i, j, inv_12da);
    float dE_db = diff4_beta_3d(energy,  k, p, i, j, inv_12da);

    constexpr float T_REF_PGF = 270.0f;
    float c_geo = (B_half[k] * ln_p + alpha_k * delta_B) / dp_lay;
    float pgf_prime_ps = RD * (Tv_k - T_REF_PGF) * c_geo * ps_val;
    float pgf_a = -(dE_da + pgf_prime_ps * dlnps_da_2d[idx2] + dpsi_da_2d[idx2]);
    float pgf_b = -(dE_db + pgf_prime_ps * dlnps_db_2d[idx2] + dpsi_db_2d[idx2]);

    float ua_c = u_alpha[idx3], ua_ip1 = u_alpha[idx_ip1], ua_im1 = u_alpha[idx_im1], ua_jp1 = u_alpha[idx_jp1], ua_jm1 = u_alpha[idx_jm1];
    float ua_ip2 = u_alpha[idx_ip2], ua_im2 = u_alpha[idx_im2], ua_jp2 = u_alpha[idx_jp2], ua_jm2 = u_alpha[idx_jm2];
    float ub_c = u_beta[idx3],  ub_ip1 = u_beta[idx_ip1],  ub_im1 = u_beta[idx_im1],  ub_jp1 = u_beta[idx_jp1],  ub_jm1 = u_beta[idx_jm1];
    float ub_ip2 = u_beta[idx_ip2],  ub_im2 = u_beta[idx_im2],  ub_jp2 = u_beta[idx_jp2],  ub_jm2 = u_beta[idx_jm2];

    float dub_da = (-ub_ip2 + 8.0f * ub_ip1 - 8.0f * ub_im1 + ub_im2) * inv_12da;
    float dua_db = (-ua_jp2 + 8.0f * ua_jp1 - 8.0f * ua_jm1 + ua_jm2) * inv_12da;
    float abs_vort = (dub_da - dua_db) * inv_sG + coriolis[idx2];

    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0) {
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_km1 = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / fmaxf(dp_lay, 1.0f));
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float v_adv_ua = -sdot_mid * up3_p_3d(u_alpha, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float v_adv_ub = -sdot_mid * up3_p_3d(u_beta,  k, p, i, j, sdot_mid, ps_val, A_half, B_half);

    const int k_sponge = (NZ >= 60) ? 10 : 8;
    float visc_coeff = (k < k_sponge) ? (VISC_COEFF_BASE + 4.0f * VISC_COEFF_BASE * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge)) : VISC_COEFF_BASE;
    float ua_diag = u_alpha[idx3D(k, p, i + 1, j + 1)] + u_alpha[idx3D(k, p, i - 1, j + 1)]
                  + u_alpha[idx3D(k, p, i + 1, j - 1)] + u_alpha[idx3D(k, p, i - 1, j - 1)];
    float ub_diag = u_beta[idx3D(k, p, i + 1, j + 1)]  + u_beta[idx3D(k, p, i - 1, j + 1)]
                  + u_beta[idx3D(k, p, i + 1, j - 1)]  + u_beta[idx3D(k, p, i - 1, j - 1)];
    float hv_ua = 0.5f * (-(ua_im2 - 4.0f * ua_im1 + 6.0f * ua_c - 4.0f * ua_ip1 + ua_ip2)
                          -(ua_jm2 - 4.0f * ua_jm1 + 6.0f * ua_c - 4.0f * ua_jp1 + ua_jp2)
                          -2.0f * (ua_diag - 2.0f * (ua_im1 + ua_ip1 + ua_jm1 + ua_jp1) + 4.0f * ua_c));
    float hv_ub = 0.5f * (-(ub_im2 - 4.0f * ub_im1 + 6.0f * ub_c - 4.0f * ub_ip1 + ub_ip2)
                          -(ub_jm2 - 4.0f * ub_jm1 + 6.0f * ub_c - 4.0f * ub_jp1 + ub_jp2)
                          -2.0f * (ub_diag - 2.0f * (ub_im1 + ub_ip1 + ub_jm1 + ub_jp1) + 4.0f * ub_c));
    float diss_ua = visc_coeff * hv_ua;
    float diss_ub = visc_coeff * hv_ub;

    if (k < 5) {
        float wspd_k = sqrtf(fmaxf(ua * ua_c + ub * ub_c, 0.0f));
        const float w_cap = 95.0f;
        if (wspd_k > w_cap) {
            float s_norm = static_cast<float>(5 - k) / 5.0f;
            float r_cap = (12.0f / 86400.0f) * (s_norm * s_norm) * ((wspd_k - w_cap) / wspd_k);
            diss_ua -= r_cap * ua_c;
            diss_ub -= r_cap * ub_c;
        }
    }

    float div_damp_a = 0.0f;
    float div_damp_b = 0.0f;
    if (div_3d != nullptr && nu_div > 0.0f) {
        float nu_div_lay;
        if (k < k_sponge) {
            nu_div_lay = nu_div * (1.0f + 2.0f * static_cast<float>(k_sponge - k) / static_cast<float>(k_sponge));
        } else {
            float k_norm = static_cast<float>(k - k_sponge) / static_cast<float>(NZ - 1 - k_sponge);
            nu_div_lay = nu_div * fmaxf(1.0f - 0.88f * (k_norm * k_norm), 0.12f);
        }
        float ddiv_da = diff4_alpha_3d(div_3d, k, p, i, j, inv_12da);
        float ddiv_db = diff4_beta_3d(div_3d, k, p, i, j, inv_12da);
        div_damp_a = nu_div_lay * ddiv_da;
        div_damp_b = nu_div_lay * ddiv_db;
    }

    if (k >= k_sponge) {
        float inv_2da = 0.5f / d_angle;
        float dua_da = (ua_contra[idx_ip1] - ua_contra[idx_im1]) * inv_2da;
        float dub_db = (ub_contra[idx_jp1] - ub_contra[idx_jm1]) * inv_2da;
        float dua_db = (ua_contra[idx_jp1] - ua_contra[idx_jm1]) * inv_2da;
        float dub_da = (ub_contra[idx_ip1] - ub_contra[idx_im1]) * inv_2da;
        float def_T  = dua_da - dub_db;
        float def_S  = dua_db + dub_da;
        float k_smag = fminf(0.04f * sqrtf(def_T * def_T + def_S * def_S), 0.0008f);
        float lap_ua = ua_ip1 + ua_im1 + ua_jp1 + ua_jm1 - 4.0f * ua_c;
        float lap_ub = ub_ip1 + ub_im1 + ub_jp1 + ub_jm1 - 4.0f * ub_c;
        diss_ua += k_smag * lap_ua;
        diss_ub += k_smag * lap_ub;
    }

    float r_ua =  sG * abs_vort * ub + pgf_a + v_adv_ua + diss_ua + div_damp_a;
    float r_ub = -sG * abs_vort * ua + pgf_b + v_adv_ub + diss_ub + div_damp_b;

    if (ua_out != nullptr) {
        float b_ua = (ua_base != nullptr) ? ua_base[idx3] : ua_c;
        float b_ub = (ub_base != nullptr) ? ub_base[idx3] : ub_c;
        ua_out[idx3] = b_ua + dt_stage * r_ua;
        ub_out[idx3] = b_ub + dt_stage * r_ub;
    } else {
        st_aux(rhs_ua, idx3, r_ua);
        st_aux(rhs_ub, idx3, r_ub);
    }
}

// 5. Časový integrátor RK3
extern "C" __global__ void rk3_step_3d_kernel(
    const float* __restrict__ f_base,
    const float* __restrict__ rhs,
    float* __restrict__ f_out,
    float dt_stage,
    int n_lev
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= n_lev || i >= N_CUBE || j >= N_CUBE) return;

    int idx = idx3D(k, p, i, j);
    f_out[idx] = f_base[idx] + dt_stage * rhs[idx];
}

// 6. Globální konzervativní korektor suché hmoty pro sezónní běhy
extern "C" __global__ void apply_mass_fixer_kernel(
    float* __restrict__ ps,
    float scale_factor
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float dry_mass = ps[idx2] - P_TOP;
    ps[idx2] = P_TOP + dry_mass * scale_factor;
}

// 7. 3D Advekce pasivních a aktivních stopovačů (tracerů jako qc, ozon) schématem UP3
extern "C" __global__ void advect_tracer_3d_kernel(
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ tracer,
    float* __restrict__ rhs_tracer
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_6da  = 1.0f / (6.0f * d_angle);
    const float inv_dsig = 1.0f;

    int idx2 = idx2D(p, i, j);
    int idx3 = idx3D(k, p, i, j);
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float dtr_da = up3_alpha_3d(tracer, k, p, i, j, ua, inv_6da);
    float dtr_db = up3_beta_3d(tracer,  k, p, i, j, ub, inv_6da);
    float h_adv  = -(ua * dtr_da + ub * dtr_db);

    float ps_c   = ps[idx2];
    float dp_lay = fmaxf((A_half[k + 1] - A_half[k]) + (B_half[k + 1] - B_half[k]) * ps_c, 1.0f);
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = 0.0f;
    if (k > 0) {
        float dp_km1 = fmaxf((A_half[k] - A_half[k - 1]) + (B_half[k] - B_half[k - 1]) * ps_c, 1.0f);
        sdot_top = sdot[idx3D(k - 1, p, i, j)] * (dp_km1 / dp_lay);
    }
    const float max_sdot_mid = MAX_SDOT_CFG;
    float sdot_mid = fminf(fmaxf(0.5f * (sdot_bot + sdot_top), -max_sdot_mid), max_sdot_mid);
    float v_adv    = -sdot_mid * up3_p_3d(tracer, k, p, i, j, sdot_mid, ps_c, A_half, B_half);

    rhs_tracer[idx3] = h_adv + v_adv;
}

// 8. Sloupcový operátor vyvážení divergence hmoty (tlumení akustického rázu a Lambovy vlny)
extern "C" __global__ void apply_div_balance_step_kernel(
    const float* __restrict__ rhs_ps,
    float* __restrict__ ua,
    float* __restrict__ ub,
    float gamma,
    int nz
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= nz || i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_12da = 1.0f / (12.0f * d_angle);

    float d_da = diff4_alpha_3d(rhs_ps, 0, p, i, j, inv_12da);
    float d_db = diff4_beta_3d(rhs_ps,  0, p, i, j, inv_12da);

    int idx3 = idx3D(k, p, i, j);
    ua[idx3] += gamma * d_da;
    ub[idx3] += gamma * d_db;
}

// 9. Fused 5-Tracer Conservative Horizontal Flux-Form Upwind (UP1) Kernel for Extensive Layer Optical Depth (tau_k)
// Replaces unconditionally unstable Forward-Euler + UP3 advection: strictly monotone, positivity-preserving,
// and horizontally mass-conserving (d(tau)/dt + div_h(u * tau) = 0) with zero extra VRAM (writes into tmp buffers).
extern "C" __global__ void advect_5tracers_horiz_3d_kernel(
    const float* __restrict__ sqrtG,
    const float* __restrict__ u_scaled_a,
    const float* __restrict__ u_scaled_b,
    const float* __restrict__ t1, float* __restrict__ out1,
    const float* __restrict__ t2, float* __restrict__ out2,
    const float* __restrict__ t3, float* __restrict__ out3,
    const float* __restrict__ t4, float* __restrict__ out4,
    const float* __restrict__ t5, float* __restrict__ out5,
    float dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle   = (0.5f * PI) / static_cast<float>(N_CUBE);
    int idx2        = idx2D(p, i, j);
    int idx3        = idx3D(k, p, i, j);
    float dt_inv_sG = dt / (sqrtG[idx2] * d_angle);

    int idx_ip1 = idx3D(k, p, i + 1, j);
    int idx_im1 = idx3D(k, p, i - 1, j);
    int idx_jp1 = idx3D(k, p, i, j + 1);
    int idx_jm1 = idx3D(k, p, i, j - 1);

    float ua_c = u_scaled_a[idx3];
    float ub_c = u_scaled_b[idx3];
    float Ua_p = 0.5f * (ua_c + u_scaled_a[idx_ip1]);
    float Ua_m = 0.5f * (u_scaled_a[idx_im1] + ua_c);
    float Ub_p = 0.5f * (ub_c + u_scaled_b[idx_jp1]);
    float Ub_m = 0.5f * (u_scaled_b[idx_jm1] + ub_c);

    #define ADVECT_HORIZ_UP1(t_in, t_out) { \
        float tc   = fmaxf(t_in[idx3],    0.0f); \
        float tip1 = fmaxf(t_in[idx_ip1], 0.0f); \
        float tim1 = fmaxf(t_in[idx_im1], 0.0f); \
        float tjp1 = fmaxf(t_in[idx_jp1], 0.0f); \
        float tjm1 = fmaxf(t_in[idx_jm1], 0.0f); \
        float Fa_p = (Ua_p >= 0.0f) ? (Ua_p * tc) : (Ua_p * tip1); \
        float Fa_m = (Ua_m >= 0.0f) ? (Ua_m * tim1) : (Ua_m * tc); \
        float Fb_p = (Ub_p >= 0.0f) ? (Ub_p * tc) : (Ub_p * tjp1); \
        float Fb_m = (Ub_m >= 0.0f) ? (Ub_m * tjm1) : (Ub_m * tc); \
        t_out[idx3] = fmaxf(tc - dt_inv_sG * ((Fa_p - Fa_m) + (Fb_p - Fb_m)), 0.0f); \
    }

    ADVECT_HORIZ_UP1(t1, out1);
    ADVECT_HORIZ_UP1(t2, out2);
    ADVECT_HORIZ_UP1(t3, out3);
    ADVECT_HORIZ_UP1(t4, out4);
    ADVECT_HORIZ_UP1(t5, out5);
    #undef ADVECT_HORIZ_UP1
}

// 9b. Fused 5-Tracer Conservative Horizontal UP1 reading ua_contra/ub_contra directly (zero u_scaled writes!)
extern "C" __global__ void advect_5tracers_horiz_contra_3d_kernel(
    const float* __restrict__ sqrtG,
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ t1, float* __restrict__ out1,
    const float* __restrict__ t2, float* __restrict__ out2,
    const float* __restrict__ t3, float* __restrict__ out3,
    const float* __restrict__ t4, float* __restrict__ out4,
    const float* __restrict__ t5, float* __restrict__ out5,
    float dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle   = (0.5f * PI) / static_cast<float>(N_CUBE);
    int idx2        = idx2D(p, i, j);
    int k_off       = k * TOTAL_2D;
    int idx3        = k_off + idx2;
    float sG_c      = sqrtG[idx2];
    float dt_inv_sG = dt / (sG_c * d_angle);

    int i2_ip1 = idx2D(p, i + 1, j), i2_im1 = idx2D(p, i - 1, j);
    int i2_jp1 = idx2D(p, i, j + 1), i2_jm1 = idx2D(p, i, j - 1);
    int idx_ip1 = k_off + i2_ip1, idx_im1 = k_off + i2_im1;
    int idx_jp1 = k_off + i2_jp1, idx_jm1 = k_off + i2_jm1;

    float ua_c = sG_c * ua_contra[idx3];
    float ub_c = sG_c * ub_contra[idx3];
    float Ua_p = 0.5f * (ua_c + sqrtG[i2_ip1] * ua_contra[idx_ip1]);
    float Ua_m = 0.5f * (sqrtG[i2_im1] * ua_contra[idx_im1] + ua_c);
    float Ub_p = 0.5f * (ub_c + sqrtG[i2_jp1] * ub_contra[idx_jp1]);
    float Ub_m = 0.5f * (sqrtG[i2_jm1] * ub_contra[idx_jm1] + ub_c);

    #define ADVECT_HORIZ_UP1_C(t_in, t_out) { \
        float tc   = fmaxf(t_in[idx3],    0.0f); \
        float tip1 = fmaxf(t_in[idx_ip1], 0.0f); \
        float tim1 = fmaxf(t_in[idx_im1], 0.0f); \
        float tjp1 = fmaxf(t_in[idx_jp1], 0.0f); \
        float tjm1 = fmaxf(t_in[idx_jm1], 0.0f); \
        float Fa_p = (Ua_p >= 0.0f) ? (Ua_p * tc) : (Ua_p * tip1); \
        float Fa_m = (Ua_m >= 0.0f) ? (Ua_m * tim1) : (Ua_m * tc); \
        float Fb_p = (Ub_p >= 0.0f) ? (Ub_p * tc) : (Ub_p * tjp1); \
        float Fb_m = (Ub_m >= 0.0f) ? (Ub_m * tjm1) : (Ub_m * tc); \
        t_out[idx3] = fmaxf(tc - dt_inv_sG * ((Fa_p - Fa_m) + (Fb_p - Fb_m)), 0.0f); \
    }

    ADVECT_HORIZ_UP1_C(t1, out1);
    ADVECT_HORIZ_UP1_C(t2, out2);
    ADVECT_HORIZ_UP1_C(t3, out3);
    ADVECT_HORIZ_UP1_C(t4, out4);
    ADVECT_HORIZ_UP1_C(t5, out5);
    #undef ADVECT_HORIZ_UP1_C
}

// 10. Fused 5-Tracer Conservative 2-Substep Vertical Flux-Form Upwind Kernel for Extensive Layer Optical Depth (tau_k)
// Conserves column sum(tau_k) to machine precision across non-uniform L90 dp_k (92.7x thickness ratio)
// and preserves uniform mixing ratio chi_k = tau_k / dp_k. Strictly positive and unconditionally stable (c_out <= 0.96).
__device__ __noinline__ void advect_col_vert_2sub(
    const float* __restrict__ t_in,
    float* __restrict__ t_out,
    int p, int i, int j,
    const float* __restrict__ c_dn,
    const float* __restrict__ c_up
) {
    float q[NZ];
    for (int k = 0; k < NZ; ++k) {
        q[k] = fmaxf(t_in[idx3D(k, p, i, j)], 0.0f);
    }

    for (int sub = 0; sub < 2; ++sub) {
        float flux_prev = 0.0f; // Flux across upper interface (k - 1/2), positive downward
        for (int k = 0; k < NZ; ++k) {
            float q_k   = q[k];
            float q_kp1 = (k < NZ - 1) ? q[k + 1] : 0.0f;
            float flux_bot = c_dn[k] * q_k - c_up[k] * q_kp1;
            q[k] = fmaxf(q_k + flux_prev - flux_bot, 0.0f);
            flux_prev = flux_bot;
        }
    }

    for (int k = 0; k < NZ; ++k) {
        t_out[idx3D(k, p, i, j)] = q[k];
    }
}

extern "C" __global__ void CZNM_LAUNCH_BOUNDS(128, 4) advect_5tracers_vert_2d_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ sdot,
    const float* __restrict__ in1, float* __restrict__ out1,
    const float* __restrict__ in2, float* __restrict__ out2,
    const float* __restrict__ in3, float* __restrict__ out3,
    const float* __restrict__ in4, float* __restrict__ out4,
    const float* __restrict__ in5, float* __restrict__ out5,
    float dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];

    float dt_sub = 0.5f * dt;
    float c_dn[NZ];
    float c_up[NZ];
    float p_top = A_half[0] + B_half[0] * ps_val;
    float p_bot = A_half[1] + B_half[1] * ps_val;
    float dp_k  = fmaxf(p_bot - p_top, 1.0f);
    for (int k = 0; k < NZ - 1; ++k) {
        float p_bot_next = A_half[k + 2] + B_half[k + 2] * ps_val;
        float dp_kp1 = fmaxf(p_bot_next - p_bot, 1.0f);
        float sd = sdot[idx3D(k, p, i, j)];
        if (sd >= 0.0f) {
            c_dn[k] = fminf(sd * dt_sub, 0.48f);
            c_up[k] = 0.0f;
        } else {
            c_dn[k] = 0.0f;
            float r_up = (-sd) * (dp_k / dp_kp1);
            c_up[k] = fminf(r_up * dt_sub, 0.48f);
        }
        p_bot = p_bot_next;
        dp_k  = dp_kp1;
    }
    c_dn[NZ - 1] = 0.0f;
    c_up[NZ - 1] = 0.0f;

    const float* ins[5] = {in1, in2, in3, in4, in5};
    float* outs[5]      = {out1, out2, out3, out4, out5};
    float q[NZ];
    #pragma unroll 1
    for (int s = 0; s < 5; ++s) {
        const float* t_in = ins[s];
        float* t_out      = outs[s];
        for (int k = 0; k < NZ; ++k) {
            q[k] = fmaxf(t_in[k * TOTAL_2D + idx2], 0.0f);
        }
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            float flux_prev = 0.0f;
            for (int k = 0; k < NZ; ++k) {
                float q_k   = q[k];
                float q_kp1 = (k < NZ - 1) ? q[k + 1] : 0.0f;
                float flux_bot = c_dn[k] * q_k - c_up[k] * q_kp1;
                q[k] = fmaxf(q_k + flux_prev - flux_bot, 0.0f);
                flux_prev = flux_bot;
            }
        }
        for (int k = 0; k < NZ; ++k) {
            t_out[k * TOTAL_2D + idx2] = q[k];
        }
    }
}

// 10b. Zero-local-memory outer-k streaming 2-substep vertical upwind advection for 5 aerosol species
// Eliminates 1,424 B/thread local memory (c_dn[NZ], c_up[NZ], q[NZ]) by pipelining substeps 0 and 1
// across all 5 species in scalar registers while keeping exact bit-for-bit arithmetic.
extern "C" __global__ void advect_5tracers_vert_2d_v2_kernel(
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    const float* __restrict__ sdot,
    const float* __restrict__ in1, float* __restrict__ out1,
    const float* __restrict__ in2, float* __restrict__ out2,
    const float* __restrict__ in3, float* __restrict__ out3,
    const float* __restrict__ in4, float* __restrict__ out4,
    const float* __restrict__ in5, float* __restrict__ out5,
    float dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int p = blockIdx.z;

    if (i >= N_CUBE || j >= N_CUBE || p >= 6) return;

    int idx2 = idx2D(p, i, j);
    float ps_val = ps[idx2];
    float dt_sub = 0.5f * dt;

    float p_top = A_half[0] + B_half[0] * ps_val;
    float p_bot = A_half[1] + B_half[1] * ps_val;
    float dp_k  = fmaxf(p_bot - p_top, 1.0f);

    // Level k = 0 Courant numbers
    float p_bot_next = A_half[2] + B_half[2] * ps_val;
    float dp_kp1 = fmaxf(p_bot_next - p_bot, 1.0f);
    float sd0 = sdot[idx2];
    float c_dn_prev, c_up_prev;
    if (sd0 >= 0.0f) {
        c_dn_prev = fminf(sd0 * dt_sub, 0.48f);
        c_up_prev = 0.0f;
    } else {
        c_dn_prev = 0.0f;
        c_up_prev = fminf(((-sd0) * (dp_k / dp_kp1)) * dt_sub, 0.48f);
    }
    p_bot = p_bot_next;
    dp_k  = dp_kp1;

    // Prologue (k = 0): advance substep 0 for k = 0 across all 5 species in scalar registers
    #define INIT_VERT_S(idx_s, in_p) \
        float q0_c##idx_s = fmaxf(in_p[idx2], 0.0f); \
        float q0_n##idx_s = fmaxf(in_p[TOTAL_2D + idx2], 0.0f); \
        float f0_p##idx_s = c_dn_prev * q0_c##idx_s - c_up_prev * q0_n##idx_s; \
        float q1_p##idx_s = fmaxf(q0_c##idx_s - f0_p##idx_s, 0.0f); \
        q0_c##idx_s = q0_n##idx_s; \
        float f1_p##idx_s = 0.0f;

    INIT_VERT_S(1, in1);
    INIT_VERT_S(2, in2);
    INIT_VERT_S(3, in3);
    INIT_VERT_S(4, in4);
    INIT_VERT_S(5, in5);
    #undef INIT_VERT_S

    // Main outer-k streaming loop: compute substep 0 at level k and substep 1 (output) at level k-1
    #define STEP_VERT_S(idx_s, in_p, out_p) { \
        float q0_n = (k < NZ - 1) ? fmaxf(in_p[off_next], 0.0f) : 0.0f; \
        float f0_k = c_dn_k * q0_c##idx_s - c_up_k * q0_n; \
        float q1_k = fmaxf(q0_c##idx_s + f0_p##idx_s - f0_k, 0.0f); \
        float f1_km1 = c_dn_prev * q1_p##idx_s - c_up_prev * q1_k; \
        out_p[off_out] = fmaxf(q1_p##idx_s + f1_p##idx_s - f1_km1, 0.0f); \
        q0_c##idx_s = q0_n; \
        f0_p##idx_s = f0_k; \
        q1_p##idx_s = q1_k; \
        f1_p##idx_s = f1_km1; \
    }

    for (int k = 1; k < NZ; ++k) {
        float c_dn_k = 0.0f;
        float c_up_k = 0.0f;
        if (k < NZ - 1) {
            float p_bot_n = A_half[k + 2] + B_half[k + 2] * ps_val;
            float dp_next = fmaxf(p_bot_n - p_bot, 1.0f);
            float sd = sdot[k * TOTAL_2D + idx2];
            if (sd >= 0.0f) {
                c_dn_k = fminf(sd * dt_sub, 0.48f);
            } else {
                c_up_k = fminf(((-sd) * (dp_k / dp_next)) * dt_sub, 0.48f);
            }
            p_bot = p_bot_n;
            dp_k  = dp_next;
        }

        int off_next = (k + 1) * TOTAL_2D + idx2;
        int off_out  = (k - 1) * TOTAL_2D + idx2;

        STEP_VERT_S(1, in1, out1);
        STEP_VERT_S(2, in2, out2);
        STEP_VERT_S(3, in3, out3);
        STEP_VERT_S(4, in4, out4);
        STEP_VERT_S(5, in5, out5);

        c_dn_prev = c_dn_k;
        c_up_prev = c_up_k;
    }
    #undef STEP_VERT_S

    // Epilogue: level k = NZ - 1 has c_dn[NZ-1] = c_up[NZ-1] = 0 -> flux_bot = 0
    int off_last = (NZ - 1) * TOTAL_2D + idx2;
    out1[off_last] = fmaxf(q1_p1 + f1_p1, 0.0f);
    out2[off_last] = fmaxf(q1_p2 + f1_p2, 0.0f);
    out3[off_last] = fmaxf(q1_p3 + f1_p3, 0.0f);
    out4[off_last] = fmaxf(q1_p4 + f1_p4, 0.0f);
    out5[off_last] = fmaxf(q1_p5 + f1_p5, 0.0f);
}

// 11. Fused 4-Tracer 3D UP3 Spatial Advection Kernel (qc, qi, qr, qs)
extern "C" __global__ void advect_4tracers_3d_kernel(
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const hydro_t* __restrict__ t1, aux_t* __restrict__ rhs1,
    const hydro_t* __restrict__ t2, aux_t* __restrict__ rhs2,
    const hydro_t* __restrict__ t3, aux_t* __restrict__ rhs3,
    const hydro_t* __restrict__ t4, aux_t* __restrict__ rhs4,
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_6da  = 1.0f / (6.0f * d_angle);
    const float inv_dsig = 1.0f;

    int idx3 = idx3D(k, p, i, j);
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val   = (ps != nullptr) ? ps[idx2D(p, i, j)] : P_REF;
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0 && ps != nullptr) {
        float p_top     = A_half[k]     + B_half[k]     * ps_val;
        float p_bot     = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_lay    = fmaxf(p_bot - p_top, 1.0f);
        float dp_km1    = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / dp_lay);
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    st_aux(rhs1, idx3, -(ua * up3_alpha_3d(t1, k, p, i, j, ua, inv_6da)
                       + ub * up3_beta_3d(t1,  k, p, i, j, ub, inv_6da))
                       - sdot_mid * up3_p_3d(t1, k, p, i, j, sdot_mid, ps_val, A_half, B_half));
    st_aux(rhs2, idx3, -(ua * up3_alpha_3d(t2, k, p, i, j, ua, inv_6da)
                       + ub * up3_beta_3d(t2,  k, p, i, j, ub, inv_6da))
                       - sdot_mid * up3_p_3d(t2, k, p, i, j, sdot_mid, ps_val, A_half, B_half));
    st_aux(rhs3, idx3, -(ua * up3_alpha_3d(t3, k, p, i, j, ua, inv_6da)
                       + ub * up3_beta_3d(t3,  k, p, i, j, ub, inv_6da))
                       - sdot_mid * up3_p_3d(t3, k, p, i, j, sdot_mid, ps_val, A_half, B_half));
    st_aux(rhs4, idx3, -(ua * up3_alpha_3d(t4, k, p, i, j, ua, inv_6da)
                       + ub * up3_beta_3d(t4,  k, p, i, j, ub, inv_6da))
                       - sdot_mid * up3_p_3d(t4, k, p, i, j, sdot_mid, ps_val, A_half, B_half));
}

// 11b. Cache-friendly 2-Tracer 3D UP3 Advection with optional fused RK3 update (Stage 0 & 2)
// Halves L2 cache footprint on C320 vs 4-tracer kernel and eliminates RHS DRAM round-trip on Stage 0 & 2.
extern "C" __global__ void advect_2tracers_3d_fused_kernel(
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const hydro_t* __restrict__ t1, aux_t* __restrict__ rhs1, const hydro_t* t1_base, hydro_t* t1_out,
    const hydro_t* __restrict__ t2, aux_t* __restrict__ rhs2, const hydro_t* t2_base, hydro_t* t2_out,
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float dt_stage
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_6da  = 1.0f / (6.0f * d_angle);

    int idx3 = idx3D(k, p, i, j);
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val   = (ps != nullptr) ? ps[idx2D(p, i, j)] : P_REF;
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0 && ps != nullptr) {
        float p_top     = A_half[k]     + B_half[k]     * ps_val;
        float p_bot     = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_lay    = fmaxf(p_bot - p_top, 1.0f);
        float dp_km1    = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / dp_lay);
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float r1 = -(ua * up3_alpha_3d(t1, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t1,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t1, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float r2 = -(ua * up3_alpha_3d(t2, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t2,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t2, k, p, i, j, sdot_mid, ps_val, A_half, B_half);

    if (t1_out != nullptr) {
        float b1 = ld_hydro(t1_base, idx3);
        float b2 = ld_hydro(t2_base, idx3);
        float q1_n = b1 + dt_stage * r1;
        if (q1_n < 0.0f) q1_n = fmaxf(b1 + dt_stage * up1_3d_rhs(t1, k, p, i, j, ua, ub, sdot_mid, 1.0f / d_angle, ps_val, A_half, B_half), 0.0f);
        float q2_n = b2 + dt_stage * r2;
        if (q2_n < 0.0f) q2_n = fmaxf(b2 + dt_stage * up1_3d_rhs(t2, k, p, i, j, ua, ub, sdot_mid, 1.0f / d_angle, ps_val, A_half, B_half), 0.0f);
        st_hydro(t1_out, idx3, q1_n);
        st_hydro(t2_out, idx3, q2_n);
    } else {
        st_aux(rhs1, idx3, r1);
        st_aux(rhs2, idx3, r2);
    }
}

// 11c. L2-resident 4-Tracer 3D UP3 Advection with optional fused RK3 update (for N_CUBE <= 160)
// Reads ua_contra, ub_contra, sdot, and ps once across all 4 hydrometeors (qc, qi, qr, qs)
// and streams one tracer at a time to keep register pressure low.
extern "C" __global__ void advect_4tracers_3d_fused_kernel(
    const float* __restrict__ ua_contra,
    const float* __restrict__ ub_contra,
    const float* __restrict__ sdot,
    const hydro_t* __restrict__ t1, aux_t* __restrict__ rhs1, const hydro_t* t1_base, hydro_t* t1_out,
    const hydro_t* __restrict__ t2, aux_t* __restrict__ rhs2, const hydro_t* t2_base, hydro_t* t2_out,
    const hydro_t* __restrict__ t3, aux_t* __restrict__ rhs3, const hydro_t* t3_base, hydro_t* t3_out,
    const hydro_t* __restrict__ t4, aux_t* __restrict__ rhs4, const hydro_t* t4_base, hydro_t* t4_out,
    const float* __restrict__ ps,
    const float* __restrict__ A_half,
    const float* __restrict__ B_half,
    float dt_stage
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
    float inv_6da  = 1.0f / (6.0f * d_angle);

    int idx3 = idx3D(k, p, i, j);
    float ua = ua_contra[idx3];
    float ub = ub_contra[idx3];

    float ps_val   = (ps != nullptr) ? ps[idx2D(p, i, j)] : P_REF;
    float sdot_bot = (k < NZ - 1) ? sdot[idx3] : 0.0f;
    float sdot_top = (k > 0)      ? sdot[idx3D(k - 1, p, i, j)] : 0.0f;
    if (k > 0 && ps != nullptr) {
        float p_top     = A_half[k]     + B_half[k]     * ps_val;
        float p_bot     = A_half[k + 1] + B_half[k + 1] * ps_val;
        float p_top_km1 = A_half[k - 1] + B_half[k - 1] * ps_val;
        float dp_lay    = fmaxf(p_bot - p_top, 1.0f);
        float dp_km1    = fmaxf(p_top - p_top_km1, 1.0f);
        sdot_top *= (dp_km1 / dp_lay);
    }
    float sdot_mid = 0.5f * (sdot_bot + sdot_top);
    constexpr float max_sdot_mid = MAX_SDOT_CFG;
    sdot_mid = fminf(fmaxf(sdot_mid, -max_sdot_mid), max_sdot_mid);

    float inv_da = 1.0f / d_angle;
    float r1 = -(ua * up3_alpha_3d(t1, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t1,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t1, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float r2 = -(ua * up3_alpha_3d(t2, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t2,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t2, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    if (t1_out != nullptr) {
        float b1 = ld_hydro(t1_base, idx3), q1_n = b1 + dt_stage * r1;
        if (q1_n < 0.0f) q1_n = fmaxf(b1 + dt_stage * up1_3d_rhs(t1, k, p, i, j, ua, ub, sdot_mid, inv_da, ps_val, A_half, B_half), 0.0f);
        float b2 = ld_hydro(t2_base, idx3), q2_n = b2 + dt_stage * r2;
        if (q2_n < 0.0f) q2_n = fmaxf(b2 + dt_stage * up1_3d_rhs(t2, k, p, i, j, ua, ub, sdot_mid, inv_da, ps_val, A_half, B_half), 0.0f);
        st_hydro(t1_out, idx3, q1_n);
        st_hydro(t2_out, idx3, q2_n);
    } else {
        st_aux(rhs1, idx3, r1);
        st_aux(rhs2, idx3, r2);
    }

    float r3 = -(ua * up3_alpha_3d(t3, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t3,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t3, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    float r4 = -(ua * up3_alpha_3d(t4, k, p, i, j, ua, inv_6da)
               + ub * up3_beta_3d(t4,  k, p, i, j, ub, inv_6da))
               - sdot_mid * up3_p_3d(t4, k, p, i, j, sdot_mid, ps_val, A_half, B_half);
    if (t3_out != nullptr) {
        float b3 = ld_hydro(t3_base, idx3), q3_n = b3 + dt_stage * r3;
        if (q3_n < 0.0f) q3_n = fmaxf(b3 + dt_stage * up1_3d_rhs(t3, k, p, i, j, ua, ub, sdot_mid, inv_da, ps_val, A_half, B_half), 0.0f);
        float b4 = ld_hydro(t4_base, idx3), q4_n = b4 + dt_stage * r4;
        if (q4_n < 0.0f) q4_n = fmaxf(b4 + dt_stage * up1_3d_rhs(t4, k, p, i, j, ua, ub, sdot_mid, inv_da, ps_val, A_half, B_half), 0.0f);
        st_hydro(t3_out, idx3, q3_n);
        st_hydro(t4_out, idx3, q4_n);
    } else {
        st_aux(rhs3, idx3, r3);
        st_aux(rhs4, idx3, r4);
    }
}

// 12. Fused RK3 Stage Update for 8x3D Fields + 2D Surface Pressure (optional stage-0 base save)
extern "C" __global__ void rk3_step_8fields_with_ps_kernel(
    float* __restrict__ ps_base,   const float* __restrict__ rhs_ps, float* __restrict__ ps_out,
    float* __restrict__ th_base,   const aux_t* __restrict__ rhs_th, float* __restrict__ th_out,
    float* __restrict__ qv_base,   const aux_t* __restrict__ rhs_qv, float* __restrict__ qv_out,
    hydro_t* __restrict__ qc_base, const aux_t* __restrict__ rhs_qc, hydro_t* __restrict__ qc_out,
    hydro_t* __restrict__ qi_base, const aux_t* __restrict__ rhs_qi, hydro_t* __restrict__ qi_out,
    hydro_t* __restrict__ qr_base, const aux_t* __restrict__ rhs_qr, hydro_t* __restrict__ qr_out,
    hydro_t* __restrict__ qs_base, const aux_t* __restrict__ rhs_qs, hydro_t* __restrict__ qs_out,
    float* __restrict__ ua_base,   const aux_t* __restrict__ rhs_ua, float* __restrict__ ua_out,
    float* __restrict__ ub_base,   const aux_t* __restrict__ rhs_ub, float* __restrict__ ub_out,
    float dt_stage,
    int save_base
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kz = blockIdx.z;
    int k = kz / 6;
    int p = kz % 6;

    if (k >= NZ || i >= N_CUBE || j >= N_CUBE) return;

    int idx = idx3D(k, p, i, j);
    if (save_base) {
        if (k == 0) {
            int idx2 = idx2D(p, i, j);
            float b_ps = ps_out[idx2];
            ps_base[idx2] = b_ps;
            ps_out[idx2]  = b_ps + dt_stage * rhs_ps[idx2];
        }
        float b_th = th_out[idx]; th_base[idx] = b_th; th_out[idx] = b_th + dt_stage * ld_aux(rhs_th, idx);
        float b_qv = qv_out[idx]; qv_base[idx] = b_qv; qv_out[idx] = fmaxf(b_qv + dt_stage * ld_aux(rhs_qv, idx), 0.0f);
        float b_qc = ld_hydro(qc_out, idx); st_hydro(qc_base, idx, b_qc); st_hydro(qc_out, idx, fmaxf(b_qc + dt_stage * ld_aux(rhs_qc, idx), 0.0f));
        float b_qi = ld_hydro(qi_out, idx); st_hydro(qi_base, idx, b_qi); st_hydro(qi_out, idx, fmaxf(b_qi + dt_stage * ld_aux(rhs_qi, idx), 0.0f));
        float b_qr = ld_hydro(qr_out, idx); st_hydro(qr_base, idx, b_qr); st_hydro(qr_out, idx, fmaxf(b_qr + dt_stage * ld_aux(rhs_qr, idx), 0.0f));
        float b_qs = ld_hydro(qs_out, idx); st_hydro(qs_base, idx, b_qs); st_hydro(qs_out, idx, fmaxf(b_qs + dt_stage * ld_aux(rhs_qs, idx), 0.0f));
        float b_ua = ua_out[idx]; ua_base[idx] = b_ua; ua_out[idx] = b_ua + dt_stage * ld_aux(rhs_ua, idx);
        float b_ub = ub_out[idx]; ub_base[idx] = b_ub; ub_out[idx] = b_ub + dt_stage * ld_aux(rhs_ub, idx);
    } else {
        if (k == 0) {
            int idx2 = idx2D(p, i, j);
            ps_out[idx2] = ps_base[idx2] + dt_stage * rhs_ps[idx2];
        }
        th_out[idx] = th_base[idx] + dt_stage * ld_aux(rhs_th, idx);
        qv_out[idx] = fmaxf(qv_base[idx] + dt_stage * ld_aux(rhs_qv, idx), 0.0f);
        st_hydro(qc_out, idx, fmaxf(ld_hydro(qc_base, idx) + dt_stage * ld_aux(rhs_qc, idx), 0.0f));
        st_hydro(qi_out, idx, fmaxf(ld_hydro(qi_base, idx) + dt_stage * ld_aux(rhs_qi, idx), 0.0f));
        st_hydro(qr_out, idx, fmaxf(ld_hydro(qr_base, idx) + dt_stage * ld_aux(rhs_qr, idx), 0.0f));
        st_hydro(qs_out, idx, fmaxf(ld_hydro(qs_base, idx) + dt_stage * ld_aux(rhs_qs, idx), 0.0f));
        ua_out[idx] = ua_base[idx] + dt_stage * ld_aux(rhs_ua, idx);
        ub_out[idx] = ub_base[idx] + dt_stage * ld_aux(rhs_ub, idx);
    }
}
