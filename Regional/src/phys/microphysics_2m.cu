// src/phys/microphysics_2m.cu - CZ-NM Regional: Phase 3 Full Double-Moment (2M) Mixed-Phase Microphysics
// Predicts 6 prognostic hydrometeor mass mixing ratios [kg/kg] AND 6 specific number concentrations [#/kg]:
//   1. Cloud Liquid Water  (qc, nc)   Gamma mu = 4.0
//   2. Rain Water          (qr, nr)   Gamma mu = 2.0
//   3. Cloud Ice Crystals  (qi, ni)   Gamma mu = 2.0
//   4. Snow Aggregates     (qs, ns)   Gamma mu = 2.0
//   5. Graupel             (qg, ng)   Gamma mu = 1.0
//   6. Hail                (qh, nh)   Gamma mu = 1.0
//
// Double-Moment Physical Formulations:
// - Twomey CCN droplet activation coupled to updraft speed, altitude, and land/ocean contrast (fr_land)
// - Cooper (1986) heterogeneous ice nucleation, homogeneous droplet/haze freezing (T < -38 C),
//   and Hallett-Mossop secondary rime-splintering ice multiplication (-8 C to -3 C)
// - Khairoutdinov-Kogan (2000) 2M autoconversion (Aerosol Indirect / Albrecht effect) & accretion
// - Beheng/Seifert rain self-collection and collisional breakup equilibrium
// - Moment-consistent gravitational size sorting via distinct mass-weighted (v_m) and
//   number-weighted (v_n) terminal fall speeds in unconditionally stable bidiagonal columns
// - Passarelli snow self-collection, Bigg volume-dependent rain freezing, riming conversions,
//   thermodynamic Clausius-Clapeyron vapor growth/evaporation/sublimation, and shed-aware melting
// - True 6th-moment S-band (10 cm) radar reflectivity with melting bright-band & Mie hail rolloff
// - Zero additional 3D GPU scratch buffers (all column states kept in registers / local memory)

#include "common.cuh"

extern "C" {

// ==============================================================================
// THERMODYNAMIC & SPECIES GAMMA PSD PARAMETERS
// ==============================================================================
constexpr float T_FREEZE_2M      = 273.15f;
constexpr float T_HOM_FREEZE_2M  = 235.15f;
constexpr float RHO_SFC_2M       = 1.225f;

constexpr float Q_MIN_2M         = 1.0e-8f;   // Numerical floor [kg/kg]
constexpr float Q_HYD_MAX_2M     = 0.05f;     // Mass mixing ratio cap [kg/kg]
constexpr float N_HYD_MAX_2M     = 2.0e9f;    // Number mixing ratio cap [#/kg]

// Particle mass-diameter relations: m(D) = c_x * D^3  (c_x = PI/6 * rho_x)
constexpr float C_CLOUD          = 523.5988f; // rho = 1000 kg/m^3
constexpr float C_RAIN           = 523.5988f; // rho = 1000 kg/m^3
constexpr float C_ICE            = 261.7994f; // rho = 500 kg/m^3
constexpr float C_SNOW           = 52.3599f;  // rho = 100 kg/m^3
constexpr float C_GRAUP          = 209.4395f; // rho = 400 kg/m^3
constexpr float C_HAIL           = 471.2389f; // rho = 900 kg/m^3

// Mass-mean diameter bounds Dm = (q / (c_x * n))^(1/3) [m] & precomputed mass bounds [kg]
constexpr float DM_C_MIN = 4.0e-6f,   DM_C_MAX = 60.0e-6f;
constexpr float M_C_MIN  = C_CLOUD * DM_C_MIN * DM_C_MIN * DM_C_MIN;
constexpr float M_C_MAX  = C_CLOUD * DM_C_MAX * DM_C_MAX * DM_C_MAX;

constexpr float DM_R_MIN = 60.0e-6f,  DM_R_MAX = 2.0e-3f;
constexpr float M_R_MIN  = C_RAIN * DM_R_MIN * DM_R_MIN * DM_R_MIN;
constexpr float M_R_MAX  = C_RAIN * DM_R_MAX * DM_R_MAX * DM_R_MAX;

constexpr float DM_I_MIN = 10.0e-6f,  DM_I_MAX = 400.0e-6f;
constexpr float M_I_MIN  = C_ICE * DM_I_MIN * DM_I_MIN * DM_I_MIN;
constexpr float M_I_MAX  = C_ICE * DM_I_MAX * DM_I_MAX * DM_I_MAX;

constexpr float DM_S_MIN = 80.0e-6f,  DM_S_MAX = 4.0e-3f;
constexpr float M_S_MIN  = C_SNOW * DM_S_MIN * DM_S_MIN * DM_S_MIN;
constexpr float M_S_MAX  = C_SNOW * DM_S_MAX * DM_S_MAX * DM_S_MAX;

constexpr float DM_G_MIN = 150.0e-6f, DM_G_MAX = 4.5e-3f;
constexpr float M_G_MIN  = C_GRAUP * DM_G_MIN * DM_G_MIN * DM_G_MIN;
constexpr float M_G_MAX  = C_GRAUP * DM_G_MAX * DM_G_MAX * DM_G_MAX;

constexpr float DM_H_MIN = 1.0e-3f,   DM_H_MAX = 30.0e-3f;
constexpr float M_H_MIN  = C_HAIL * DM_H_MIN * DM_H_MIN * DM_H_MIN;
constexpr float M_H_MAX  = C_HAIL * DM_H_MAX * DM_H_MAX * DM_H_MAX;

// Exact Gamma-weighted terminal velocity coefficients: v_{m,n} = dens_corr * coeff * Dm^b
constexpr float VM_COEFF_R = 1169.41648f, VN_COEFF_R = 663.23530f, B_RAIN = 0.80f, VT_RAIN_CAP  = 10.0f;
constexpr float VM_COEFF_I = 1072.83300f, VN_COEFF_I = 536.41650f, B_ICE  = 1.00f, VT_ICE_CAP   = 0.70f;
constexpr float VM_COEFF_S = 13.68255f,   VN_COEFF_S = 10.09086f,  B_SNOW = 0.41f, VT_SNOW_CAP  = 2.5f;
constexpr float VM_COEFF_G = 29.93215f,   VN_COEFF_G = 20.58209f,  B_GRAUP= 0.37f, VT_GRAUP_CAP = 7.5f;
constexpr float VM_COEFF_H = 147.03333f,  VN_COEFF_H = 89.62032f,  B_HAIL = 0.50f, VT_HAIL_CAP  = 25.0f;

// Gamma 1st- and 2nd-moment factors: M1/N = (mu+1)/alpha_lam * Dm, M2/N = (mu+2)(mu+1)/alpha_lam^2 * Dm^2
constexpr float M1_FAC_R = 3.0f / 3.914868f;
constexpr float M1_FAC_I = 3.0f / 3.914868f;
constexpr float M1_FAC_S = 3.0f / 3.914868f; // mu_s = 2
constexpr float M1_FAC_G = 2.0f / 2.884499f;
constexpr float M1_FAC_H = 2.0f / 2.884499f;
constexpr float M2_FAC_R = 12.0f / (3.914868f * 3.914868f); // 0.782974 (mu = 2)
constexpr float M2_FAC_S = 12.0f / (3.914868f * 3.914868f); // 0.782974 (mu = 2)
constexpr float M2_FAC_G = 6.0f  / (2.884499f * 2.884499f); // 0.721125 (mu = 1)
constexpr float M2_FAC_H = 6.0f  / (2.884499f * 2.884499f); // 0.721125 (mu = 1)

// Exact 6th-moment radar reflectivity prefactors: Z = Z_PRE * K_diel * G6 * (rho * q^2 / n)
constexpr float Z_PRE_2M     = 3.647563e12f; // 1e18 * (6 / (PI * WATER_RHO))^2
constexpr float DIEL_ICE_2M  = 0.224f;       // Smith (1984) normalized dry-ice dielectric ratio
constexpr float G6_C = 3.428571f;            // mu = 4
constexpr float G6_R = 5.600000f;            // mu = 2
constexpr float G6_I = 5.600000f;            // mu = 2
constexpr float G6_S = 5.600000f;            // mu = 2 (realistic snow aggregate dispersion)
constexpr float G6_G = 8.750000f;            // mu = 1
constexpr float G6_H = 8.750000f;            // mu = 1

// Reference embryo / shedding masses
constexpr float M_R_EMBRYO   = C_RAIN * 80.0e-6f * 80.0e-6f * 80.0e-6f;     // 80 um embryo raindrop
constexpr float M_R_SHED_MAX = C_RAIN * 2.2e-3f  * 2.2e-3f  * 2.2e-3f;      // 2.2 mm max shed raindrop from melting hail
constexpr float M_I_NUC      = C_ICE  * 20.0e-6f * 20.0e-6f * 20.0e-6f;     // 20 um newly nucleated ice crystal
constexpr float M_I_SPLINT   = C_ICE  * 15.0e-6f * 15.0e-6f * 15.0e-6f;     // 15 um Hallett-Mossop ice splinter
constexpr float M_S_EMBRYO   = C_SNOW * 160.0e-6f* 160.0e-6f* 160.0e-6f;    // 160 um snow aggregate embryo
constexpr float M_H_EMBRYO   = C_HAIL * 3.0e-3f  * 3.0e-3f  * 3.0e-3f;      // 3.0 mm hailstone embryo

// ==============================================================================
// DEVICE HELPERS: THERMODYNAMICS, PSD BOUNDS, VELOCITIES & 2M REFLECTIVITY
// ==============================================================================
__device__ inline float mp2m_esat_water(float t_k) {
    float tc = fminf(fmaxf(t_k - T_FREEZE_2M, -110.0f), 60.0f);
    return 611.2f * expf((17.67f * tc) / (tc + 243.5f));
}

__device__ inline float mp2m_esat_ice(float t_k) {
    float t_clamped = fminf(fmaxf(t_k, 140.0f), T_FREEZE_2M);
    float tc = t_clamped - T_FREEZE_2M;
    return 611.2f * expf((21.875f * tc) / (t_clamped - 7.66f));
}

__device__ inline float mp2m_qsat(float esat, float p_pa) {
    return (0.622f * esat) / fmaxf(p_pa - 0.378f * esat, 1000.0f);
}

/**
 * Thermodynamic vapor diffusivity & thermal conduction factor A_B [kg / (m * s)]
 * Exact Clausius-Clapeyron denominator preventing runaway vapor growth/sublimation.
 */
__device__ inline float mp2m_thermo_ab(float t_k, float p_pa, float esat, float latent_h) {
    float ka = 0.0243f * powf(t_k / 273.15f, 0.85f);
    float dv = 2.11e-5f * powf(t_k / 273.15f, 1.94f) * (101325.0f / fmaxf(p_pa, 2000.0f));
    float term_cond = (latent_h * latent_h) / (ka * RV * t_k * t_k);
    float term_diff = (RV * t_k) / (fmaxf(esat, 0.01f) * dv);
    return 1.0f / fmaxf(term_cond + term_diff, 1.0e5f);
}

/**
 * Joint mass-number clamp enforcing physical mean particle diameter bounds [D_min, D_max]
 * and guaranteeing N = 0 whenever q <= Q_MIN_2M.
 */
__device__ inline void clamp_2m_species(float& q, float& n, float m_min, float m_max) {
    if (!isfinite(q) || q <= Q_MIN_2M) {
        q = 0.0f;
        n = 0.0f;
        return;
    }
    q = fminf(q, Q_HYD_MAX_2M);
    float n_min = q / m_max;
    float n_max = fminf(q / m_min, N_HYD_MAX_2M);
    if (!isfinite(n) || n <= 0.0f) {
        n = sqrtf(n_min * n_max);
    }
    n = fminf(fmaxf(n, n_min), n_max);
}

__device__ inline float calc_2m_dm(float q, float n, float c_mass, float d_min, float d_max) {
    if (q <= Q_MIN_2M || n <= 0.0f) return d_min;
    float dm = cbrtf(q / (c_mass * n));
    return fminf(fmaxf(dm, d_min), d_max);
}

/**
 * Moment-weighted mass (v_m) and number (v_n <= v_m) terminal fall speeds [m/s]
 */
__device__ inline void calc_2m_vt(
    float q,
    float n,
    float rho,
    float c_mass,
    float d_min,
    float d_max,
    float vm_coeff,
    float vn_coeff,
    float b_exp,
    float vt_cap,
    float& vm_out,
    float& vn_out
) {
    if (q <= Q_MIN_2M || n <= 0.0f) {
        vm_out = 0.0f;
        vn_out = 0.0f;
        return;
    }
    float dm = calc_2m_dm(q, n, c_mass, d_min, d_max);
    float dens_corr = sqrtf(fminf(fmaxf(RHO_SFC_2M / rho, 0.5f), 4.0f));
    float d_pow = (b_exp == 1.0f) ? dm : ((b_exp == 0.5f) ? sqrtf(dm) : powf(dm, b_exp));
    float vm = dens_corr * vm_coeff * d_pow;
    float vn = dens_corr * vn_coeff * d_pow;
    if (vm > vt_cap) {
        vn *= (vt_cap / vm);
        vm = vt_cap;
    }
    vm_out = fmaxf(vm, 0.0f);
    vn_out = fminf(fmaxf(vn, 0.0f), vm_out);
}

/**
 * True 6th-moment S-band (10 cm) equivalent radar reflectivity factor [dBZ]
 * Captures droplet/raindrop/hail size sensitivity (Z ~ rho * q^2 / N),
 * melting layer bright-band dielectric enhancement, and S-band Mie rolloff for giant hail.
 */
__device__ inline float calc_2m_dbz(
    float qc, float nc,
    float qr, float nr,
    float qi, float ni,
    float qs, float ns,
    float qg, float ng,
    float qh, float nh,
    float rho,
    float t_k
) {
    float z_tot = 1.0e-3f;

    // 1. Liquid droplets & raindrops (|K_w|^2 = 1.0)
    if (qc > Q_MIN_2M && nc > 0.0f) {
        z_tot += Z_PRE_2M * G6_C * ((rho * qc * qc) / nc);
    }
    if (qr > Q_MIN_2M && nr > 0.0f) {
        // Guard against 2M sedimentation size-sorting depleting nr at low-level rain skirts (MDBZ ground ring):
        // enforce a physical minimum Marshall-Palmer drop intercept N0_min = 5e5 m^-4 for reflectivity.
        float n_mp_min = (18803.02f * powf((rho * qr) / (6.0f * C_RAIN), 0.25f)) / fmaxf(rho, 0.1f);
        float nr_eff = fmaxf(nr, n_mp_min);
        z_tot += Z_PRE_2M * G6_R * ((rho * qr * qr) / nr_eff);
    }

    // Wet-coated melting bright-band dielectric factor for frozen species at T > 0 C
    float f_wet = fminf(fmaxf((t_k - T_FREEZE_2M) / 1.5f, 0.0f), 1.0f);
    float diel_melt = DIEL_ICE_2M + (0.40f - DIEL_ICE_2M) * f_wet;

    // 2. Cloud ice
    if (qi > Q_MIN_2M && ni > 0.0f) {
        z_tot += Z_PRE_2M * DIEL_ICE_2M * G6_I * ((rho * qi * qi) / ni);
    }
    // 3. Snow aggregates (enforce temperature-dependent Field/Thompson N0s_min floor against size-sorting dBZ spikes)
    if (qs > Q_MIN_2M && ns > 0.0f) {
        float n0_s = fminf(2.0e6f * expf(0.12f * fmaxf(T_FREEZE_2M - t_k, 0.0f)), 2.0e8f);
        float n0_s_min = 0.25f * n0_s;
        float ns_min = (powf(n0_s_min, 0.75f) / fmaxf(rho, 0.1f)) * powf((rho * qs) / (6.0f * C_SNOW), 0.25f);
        float ns_eff = fmaxf(ns, ns_min);
        z_tot += Z_PRE_2M * diel_melt * G6_S * ((rho * qs * qs) / ns_eff);
    }
    // 4. Graupel: Thompson (2008) mass-adaptive N0g_min floor (1.33e6 m^-4 in light stratiform
    //    graupel to block size-sorting spikes, smoothly relaxing to 3e4 m^-4 in heavy convective
    //    rimed graupel cores so 3-5 g/kg convective graupel yields true 52-58 dBZ instead of ~44 dBZ)
    if (qg > Q_MIN_2M && ng > 0.0f) {
        float rho_qg = rho * qg;
        float r_g = rho_qg / 3.5e-4f;
        float n0g_min = fmaxf(1.33e6f / (1.0f + r_g * sqrtf(r_g)), 3.0e4f);
        float ng_min = (powf(n0g_min, 0.75f) / fmaxf(rho, 0.1f)) * powf(rho_qg / (6.0f * C_GRAUP), 0.25f);
        float ng_eff = fmaxf(ng, ng_min);
        z_tot += Z_PRE_2M * diel_melt * G6_G * ((rho * qg * qg) / ng_eff);
    }
    // 5. Hail: enforce physical N0h_min = 1e4 m^-4 floor (blocks low-mass size-sorting dBZ spikes),
    //    S/C-band Mie backscatter rolloff above ~9.5 mm, and capped wet-hail dielectric (0.28)
    if (qh > Q_MIN_2M && nh > 0.0f) {
        float rho_qh = rho * qh;
        float nh_min = (1000.0f / fmaxf(rho, 0.1f)) * powf(rho_qh / (6.0f * C_HAIL), 0.25f);
        float nh_eff = fmaxf(nh, nh_min);
        float dm_h = calc_2m_dm(qh, nh_eff, C_HAIL, DM_H_MIN, DM_H_MAX);
        float dm_ratio = dm_h / 0.0095f;
        float mie_h = 1.0f / (1.0f + dm_ratio * dm_ratio * dm_ratio * sqrtf(dm_ratio));
        float diel_h = DIEL_ICE_2M + (0.28f - DIEL_ICE_2M) * f_wet;
        z_tot += Z_PRE_2M * diel_h * G6_H * mie_h * ((rho * qh * qh) / nh_eff);
    }

    return 10.0f * log10f(fmaxf(z_tot, 1.0e-3f));
}

__device__ inline void clamp_all_2m(
    float& qc, float& nc,
    float& qr, float& nr,
    float& qi, float& ni,
    float& qs, float& ns,
    float& qg, float& ng,
    float& qh, float& nh
) {
    clamp_2m_species(qc, nc, M_C_MIN, M_C_MAX);
    clamp_2m_species(qr, nr, M_R_MIN, M_R_MAX);
    clamp_2m_species(qi, ni, M_I_MIN, M_I_MAX);
    clamp_2m_species(qs, ns, M_S_MIN, M_S_MAX);
    clamp_2m_species(qg, ng, M_G_MIN, M_G_MAX);
    clamp_2m_species(qh, nh, M_H_MIN, M_H_MAX);
}

// ==============================================================================
// KERNEL 1: DOUBLE-MOMENT MICROPHYSICS SOURCES & MASS-NUMBER TRANSFERS
// ==============================================================================
__global__ void kernel_microphysics_2m_sources(
    float* __restrict__ theta,
    float* __restrict__ qv,
    hydro_t* __restrict__ qc,
    hydro_t* __restrict__ qr,
    hydro_t* __restrict__ qi,
    hydro_t* __restrict__ qs,
    hydro_t* __restrict__ qg,
    hydro_t* __restrict__ qh,
    hydro_t* __restrict__ nc,
    hydro_t* __restrict__ nr,
    hydro_t* __restrict__ ni,
    hydro_t* __restrict__ ns,
    hydro_t* __restrict__ ng,
    hydro_t* __restrict__ nh,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ w_wind,
    const float* __restrict__ fr_land,      // nullable [TOTAL_2D] (defaults to 0.85 if nullptr)
    const float* __restrict__ bdy_weights,  // [NY * NX]
    int has_bdy_weights,
    float* __restrict__ dbz_out,
    float* __restrict__ dbz_comp_out,
    float dt
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    bool in_phys = (i >= 0 && i < NX && j >= 0 && j < NY);
    float bdy_w = (in_phys && has_bdy_weights) ? bdy_weights[j * NX + i] : 0.0f;
    float phys_scale = in_phys ? fmaxf(1.0f - bdy_w, 0.0f) : 0.0f;
    // Quadratic rim taper suppresses spurious vapor-replenishment deposition inside Davies sponge
    float dt_eff = dt * phys_scale * phys_scale;

    float fland = (fr_land != nullptr) ? fminf(fmaxf(fr_land[col_2d], 0.0f), 1.0f) : 0.85f;
    // Surface CCN reference [m^-3]: maritime ~1.2e8/m^3 (120/cc) to continental Europe ~4.8e8/m^3 (480/cc)
    float n_ccn_sfc = 1.2e8f + 3.6e8f * fland;

    float max_dbz_col = -30.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;

        float p = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
        float th = fminf(fmaxf(theta[idx], 150.0f), 650.0f);
        float exner = powf(p / P_REF, KAPPA);
        float t_k = th * exner;

        float qv_val = fmaxf(qv[idx], 0.0f);
        float qc_val = fmaxf(ld_hydro(qc, idx), 0.0f), nc_val = fmaxf(ld_hydro(nc, idx), 0.0f);
        float qr_val = fmaxf(ld_hydro(qr, idx), 0.0f), nr_val = fmaxf(ld_hydro(nr, idx), 0.0f);
        float qi_val = fmaxf(ld_hydro(qi, idx), 0.0f), ni_val = fmaxf(ld_hydro(ni, idx), 0.0f);
        float qs_val = fmaxf(ld_hydro(qs, idx), 0.0f), ns_val = fmaxf(ld_hydro(ns, idx), 0.0f);
        float qg_val = fmaxf(ld_hydro(qg, idx), 0.0f), ng_val = fmaxf(ld_hydro(ng, idx), 0.0f);
        float qh_val = fmaxf(ld_hydro(qh, idx), 0.0f), nh_val = fmaxf(ld_hydro(nh, idx), 0.0f);

        clamp_all_2m(
            qc_val, nc_val, qr_val, nr_val, qi_val, ni_val,
            qs_val, ns_val, qg_val, ng_val, qh_val, nh_val
        );

        float w_val = w_wind[idx];
        float rho = p / (RD * t_k * (1.0f + 0.608f * qv_val));

        float esat_w = mp2m_esat_water(t_k);
        float esat_i = mp2m_esat_ice(t_k);
        float qsat_w = mp2m_qsat(esat_w, p);
        float qsat_i = mp2m_qsat(esat_i, p);

        // Twomey CCN target concentration [#/kg] scaling with altitude & effective updraft
        // NOTE: never multiply target concentration by phys_scale (that shrinks nc in the rim -> fake warm rain!)
        float p_alt_fac = fmaxf(powf(fminf(p / P_REF, 1.05f), 0.55f), 0.22f);
        float w_act = fmaxf(w_val, 0.0f) + 0.30f;
        float n_ccn_target = (n_ccn_sfc * p_alt_fac / rho)
                           * fminf(1.0f, 0.30f + 0.70f * sqrtf(w_act / (w_act + 1.2f)));

        // ---------------------------------------------------------------------
        // 1. HOMOGENEOUS FREEZING (T < -38 C): qc/nc -> qi/ni (1-to-1)
        // ---------------------------------------------------------------------
        if (t_k < T_HOM_FREEZE_2M && qc_val > Q_MIN_2M) {
            float dq_hom = qc_val * phys_scale;
            float dn_hom = nc_val * phys_scale;
            qc_val -= dq_hom;
            nc_val -= dn_hom;
            qi_val += dq_hom;
            ni_val += dn_hom;
            th += (th / t_k) * (LF / CP) * dq_hom;
            t_k = th * exner;
        }

        // ---------------------------------------------------------------------
        // 2. SATURATION ADJUSTMENT, TWOMEY CCN ACTIVATION & ICE NUCLEATION
        // ---------------------------------------------------------------------
        float f_wbf_applied = 0.0f;
        if (t_k >= T_FREEZE_2M) {
            float dqs_dt = (LV * qsat_w) / (RV * t_k * t_k);
            float denom = 1.0f + (LV / CP) * dqs_dt;

            if (qv_val > qsat_w) {
                float qc_old = qc_val;
                float dq_cond = fminf((qv_val - qsat_w) / denom, qv_val) * phys_scale;
                qv_val -= dq_cond;
                qc_val += dq_cond;
                if (dq_cond > 0.0f) {
                    if (qc_old <= Q_MIN_2M) {
                        nc_val = n_ccn_target;
                    } else if (nc_val < n_ccn_target && w_val > 0.02f) {
                        float act_frac = fminf(1.0f, dq_cond / fmaxf(qc_old, 1.0e-5f) + 0.20f);
                        nc_val += (n_ccn_target - nc_val) * act_frac;
                    }
                }
                th += (th / t_k) * (LV / CP) * dq_cond;
                t_k = th * exner;
            } else if (qv_val < qsat_w && qc_val > 0.0f) {
                float dq_evap = fminf((qsat_w - qv_val) / denom, qc_val) * phys_scale;
                float evap_frac = (qc_val > Q_MIN_2M) ? fminf(dq_evap / qc_val, 1.0f) : 1.0f;
                qv_val += dq_evap;
                qc_val -= dq_evap;
                // Partial inhomogeneous mixing depletion of nc (all zeroed if qc <= Q_MIN)
                nc_val = (qc_val > Q_MIN_2M) ? (nc_val * (1.0f - 0.65f * evap_frac)) : 0.0f;
                th -= (th / t_k) * (LV / CP) * dq_evap;
                t_k = th * exner;
            }

            // Rapid melting of stray cloud ice above 0 C (qi/ni -> qc/nc)
            if (qi_val > Q_MIN_2M) {
                float dq_imlt = qi_val * phys_scale;
                float dn_imlt = ni_val * phys_scale;
                qi_val -= dq_imlt;
                ni_val -= dn_imlt;
                qc_val += dq_imlt;
                nc_val += dn_imlt;
                th -= (th / t_k) * (LF / CP) * dq_imlt;
                t_k = th * exner;
            }
        } else {
            // Sub-freezing liquid saturation adjustment ONLY (NO instant ice saturation adjustment!).
            // Upper-tropospheric air can legitimately hold 100-135% RH_ice without forming cirrus;
            // real ice initiation and growth are governed kinetically by Cooper (1986) IN,
            // Koop (2000) homogeneous cirrus nucleation (RH_ice > 138%), WBF, and p_idep/p_sdep.
            if (t_k >= T_HOM_FREEZE_2M) {
                float dqs_dt_w = (LV * qsat_w) / (RV * t_k * t_k);
                float denom_w = 1.0f + (LV / CP) * dqs_dt_w;
                if (qv_val > qsat_w) {
                    float qc_old = qc_val;
                    float dq_l = fminf((qv_val - qsat_w) / denom_w, qv_val) * phys_scale;
                    qv_val -= dq_l;
                    qc_val += dq_l;
                    if (dq_l > 0.0f) {
                        if (qc_old <= Q_MIN_2M) {
                            nc_val = n_ccn_target;
                        } else if (nc_val < n_ccn_target && w_val > 0.02f) {
                            nc_val += (n_ccn_target - nc_val) * fminf(1.0f, dq_l / fmaxf(qc_old, 1.0e-5f) + 0.15f);
                        }
                    }
                    th += (th / t_k) * (LV / CP) * dq_l;
                    t_k = th * exner;
                } else if (qv_val < qsat_w && qc_val > 0.0f) {
                    float dq_cevp = fminf(((qsat_w - qv_val) / denom_w) * phys_scale, qc_val);
                    float f_cevp = fminf(dq_cevp / fmaxf(qc_val, Q_MIN_2M), 1.0f);
                    qv_val += dq_cevp;
                    qc_val -= dq_cevp;
                    nc_val = (qc_val > Q_MIN_2M) ? (nc_val * (1.0f - 0.65f * f_cevp)) : 0.0f;
                    th -= (th / t_k) * (LV / CP) * dq_cevp;
                    t_k = th * exner;
                }
            } else if (dt_eff <= 0.0f) {
                // At t=0 initialization only, diagnose cirrus exclusively where strongly supersaturated (si > 1.38)
                float qsat_hom = 1.38f * qsat_i;
                if (qv_val > qsat_hom) {
                    float dqs_dt_i = (LS * qsat_i) / (RV * t_k * t_k);
                    float denom_i = 1.0f + (LS / CP) * dqs_dt_i;
                    float dq_init_i = fminf((qv_val - qsat_hom) / denom_i, qv_val) * phys_scale;
                    qv_val -= dq_init_i;
                    qi_val += dq_init_i;
                    ni_val += dq_init_i / M_I_NUC;
                    th += (th / t_k) * (LS / CP) * dq_init_i;
                    t_k = th * exner;
                }
            }

            // Refresh qsat_i after liquid adjustment
            esat_i = mp2m_esat_ice(t_k);
            qsat_i = mp2m_qsat(esat_i, p);

            // Cooper (1986) heterogeneous IN target [#/kg] active in mixed-phase regime (-38 C .. -8 C)
            float ni_coop_target = 0.0f;
            if (t_k < 265.15f && t_k >= T_HOM_FREEZE_2M) {
                float n_coop_m3 = fminf(5.0f * expf(0.304f * (T_FREEZE_2M - t_k)), 2.5e5f);
                ni_coop_target = (n_coop_m3 / rho);
            }

            // Explicit Cooper immersion / deposition nucleation (only in mixed-phase -38..-8 C with droplets or si > 1.12)
            float si = qv_val / fmaxf(qsat_i, 1.0e-9f);
            if (dt_eff > 0.0f && t_k < 265.15f && t_k >= T_HOM_FREEZE_2M && ni_val < ni_coop_target && (qc_val > Q_MIN_2M || si > 1.12f)) {
                float dn_nuc = (ni_coop_target - ni_val) * (1.0f - expf(-dt_eff / 30.0f));
                float dq_nuc = dn_nuc * M_I_NUC;
                if (qc_val > dq_nuc) {
                    float fn = dq_nuc / qc_val;
                    nc_val -= nc_val * fn;
                    qc_val -= dq_nuc;
                    qi_val += dq_nuc;
                    ni_val += dn_nuc;
                    th += (th / t_k) * (LF / CP) * dq_nuc;
                    t_k = th * exner;
                } else if (qv_val > 1.12f * qsat_i + dq_nuc) {
                    qv_val -= dq_nuc;
                    qi_val += dq_nuc;
                    ni_val += dn_nuc;
                    th += (th / t_k) * (LS / CP) * dq_nuc;
                    t_k = th * exner;
                }
            }

            // Koop (2000) homogeneous ice-haze cirrus nucleation in ultra-cold upper troposphere (si > 1.38)
            if (dt_eff > 0.0f && t_k < T_HOM_FREEZE_2M && si > 1.38f) {
                float ni_hom_haze = fminf((2.0e5f / rho), fmaxf(qv_val - 1.35f * qsat_i, 0.0f) / M_I_NUC);
                if (ni_val < ni_hom_haze) {
                    float dn_haze = (ni_hom_haze - ni_val) * (1.0f - expf(-dt_eff / 20.0f));
                    float dq_haze = fminf(dn_haze * M_I_NUC, fmaxf(qv_val - qsat_i, 0.0f));
                    if (dq_haze > 0.0f) {
                        qv_val -= dq_haze;
                        qi_val += dq_haze;
                        ni_val += dq_haze / M_I_NUC;
                        th += (th / t_k) * (LS / CP) * dq_haze;
                        t_k = th * exner;
                    }
                }
            }

            // Wegener-Bergeron-Findeisen (WBF) transfer (qc -> qi & qs partitioned by diffusional capacity at fixed N)
            // Exact Maxwell diffusional growth of existing ice/snow at water saturation (qc replenishes vapor)
            // Track applied WBF fraction so Section 4 vapor deposition never double-counts qi/qs growth!
            if (qc_val > Q_MIN_2M && (qi_val > Q_MIN_2M || qs_val > Q_MIN_2M) && qv_val > qsat_i && dt_eff > 0.0f) {
                float ab_wbf = mp2m_thermo_ab(t_k, p, esat_i, LS);
                float s_wbf  = fmaxf((qsat_w - qsat_i) / fmaxf(qsat_i, 1.0e-9f), 0.0f);
                float nu_wbf = 1.45e-5f * (RHO_SFC_2M / fmaxf(rho, 0.1f));
                float cap_i = 0.0f, cap_s = 0.0f;
                if (qi_val > Q_MIN_2M && ni_val > 0.0f) {
                    float dm_i = calc_2m_dm(qi_val, ni_val, C_ICE, DM_I_MIN, DM_I_MAX);
                    cap_i = ni_val * dm_i * M1_FAC_I;
                }
                if (qs_val > Q_MIN_2M && ns_val > 0.0f) {
                    float dm_s = calc_2m_dm(qs_val, ns_val, C_SNOW, DM_S_MIN, DM_S_MAX);
                    float vms = 0.0f, vns = 0.0f;
                    calc_2m_vt(qs_val, ns_val, rho, C_SNOW, DM_S_MIN, DM_S_MAX,
                               VM_COEFF_S, VN_COEFF_S, B_SNOW, VT_SNOW_CAP, vms, vns);
                    float fv_s = 0.78f + 0.25f * sqrtf((vms * dm_s) / fmaxf(nu_wbf, 1.0e-6f));
                    cap_s = 0.5f * ns_val * dm_s * M1_FAC_S * fv_s;
                }
                float cap_sink = cap_i + cap_s;
                // Modulate smoothly for scarce liquid so winter supercooled stratus glaciates realistically
                float f_liq_wbf = qc_val / (qc_val + 1.0e-4f);
                float wbf_full  = 2.0f * PI * ab_wbf * s_wbf * cap_sink * dt_eff;
                float dq_wbf_tmax = fmaxf((CP * (T_FREEZE_2M - t_k)) / LF, 0.0f);
                float dq_wbf    = fminf(fmaxf(wbf_full * f_liq_wbf, 0.0f), fminf(qc_val, dq_wbf_tmax));
                if (dq_wbf > 0.0f && cap_sink > 0.0f) {
                    f_wbf_applied = (wbf_full > 1.0e-12f) ? fminf(dq_wbf / wbf_full, 1.0f) : 0.0f;
                    float f_wbf = dq_wbf / qc_val;
                    qc_val -= dq_wbf;
                    nc_val -= nc_val * f_wbf;
                    float dq_to_i = dq_wbf * (cap_i / cap_sink);
                    float dq_to_s = dq_wbf - dq_to_i;
                    qi_val += dq_to_i;
                    qs_val += dq_to_s;
                    th += (th / t_k) * (LF / CP) * dq_wbf;
                    t_k = th * exner;
                }
            }
        }
        float rem_dep_wbf = fmaxf(1.0f - f_wbf_applied, 0.0f);

        // Refresh thermodynamic quantities after adjustment
        esat_w = mp2m_esat_water(t_k);
        esat_i = mp2m_esat_ice(t_k);
        qsat_w = mp2m_qsat(esat_w, p);
        qsat_i = mp2m_qsat(esat_i, p);

        clamp_all_2m(
            qc_val, nc_val, qr_val, nr_val, qi_val, ni_val,
            qs_val, ns_val, qg_val, ng_val, qh_val, nh_val
        );

        // ---------------------------------------------------------------------
        // 3. WARM-RAIN 2M PROCESSES (KK2000 AUTOCONVERSION, ACCRETION, SELF-COLL, EVAP)
        // ---------------------------------------------------------------------
        // Khairoutdinov & Kogan (2000) double-moment autoconversion (qc, nc -> qr, nr)
        // Exact 1.0x KK2000 for convection-permitting/LES grids (dx <= 4 km); modest Pincus-Klein subgrid
        // cloud-heterogeneity enhancement (1.0 -> 2.5) strictly for coarse grids (dx > 4 km).
        if (dt_eff > 0.0f && qc_val > 5.0e-5f && nc_val > 0.0f) {
            float nc_cm3 = fminf(fmaxf(rho * nc_val * 1.0e-6f, 20.0f), 2000.0f);
#if defined(CZNM_DX_M)
            constexpr float DX_KK = (float)CZNM_DX_M;
#else
            constexpr float DX_KK = 3000.0f;
#endif
            constexpr float KK_T_RAW = (DX_KK - 4000.0f) / 8000.0f;
            constexpr float KK_SUBGRID_FAC = (DX_KK > 4000.0f)
                ? (1.0f + 1.5f * (KK_T_RAW > 1.0f ? 1.0f : KK_T_RAW))
                : 1.0f;
            float p_aut = KK_SUBGRID_FAC * 1350.0f * powf(qc_val, 2.47f) * powf(nc_cm3, -1.79f);
            float dq_aut = fminf(fmaxf(p_aut * dt_eff, 0.0f), qc_val);
            if (dq_aut > 0.0f) {
                float dn_c_lost = nc_val * (dq_aut / qc_val);
                float dn_r_new  = fminf(dq_aut / M_R_EMBRYO, dn_c_lost);
                qc_val -= dq_aut;
                nc_val  = fmaxf(nc_val - dn_c_lost, 0.0f);
                qr_val += dq_aut;
                nr_val += dn_r_new;
            }
        }

        // Khairoutdinov & Kogan (2000) cloud droplet accretion by rain (qc + qr -> qr, nr const)
        if (dt_eff > 0.0f && qc_val > Q_MIN_2M && qr_val > Q_MIN_2M) {
            float p_acc = 67.0f * powf(fmaxf(qc_val * qr_val, 0.0f), 1.15f);
            float dq_acc = fminf(fmaxf(p_acc * dt_eff, 0.0f), qc_val);
            if (dq_acc > 0.0f) {
                float dn_c_lost = nc_val * (dq_acc / qc_val);
                qc_val -= dq_acc;
                nc_val  = fmaxf(nc_val - dn_c_lost, 0.0f);
                qr_val += dq_acc; // nr unchanged -> drops grow larger!
            }
        }

        clamp_2m_species(qc_val, nc_val, M_C_MIN, M_C_MAX);
        clamp_2m_species(qr_val, nr_val, M_R_MIN, M_R_MAX);

        // Rain self-collection & Beheng/Seifert collisional breakup (changes nr at const qr)
        if (dt_eff > 0.0f && qr_val > Q_MIN_2M && nr_val > 0.0f) {
            float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
            float ec_rr = (dm_r <= 0.60e-3f) ? 1.0f : fmaxf(fminf(2.0f - expf(2300.0f * (dm_r - 1.1e-3f)), 1.0f), -2.0f);
            float sc_rate = -3.50f * ec_rr * rho * qr_val * dt_eff;
            nr_val *= expf(fmaxf(fminf(sc_rate, 1.0f), -3.0f));
            clamp_2m_species(qr_val, nr_val, M_R_MIN, M_R_MAX);
        }

        // Ventilated thermodynamic 2M sub-cloud rain evaporation (qr, nr -> qv)
        // Exact Clausius-Clapeyron wet-bulb saturation cap prevents 2*dt evaporation overshoot
        if (dt_eff > 0.0f && qv_val < qsat_w && qr_val > Q_MIN_2M && nr_val > 0.0f) {
            float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
            float vmr = 0.0f, vnr = 0.0f;
            calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                       VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
            float nu_air = 1.45e-5f * (RHO_SFC_2M / fmaxf(rho, 0.1f));
            float re_r = (vmr * dm_r) / fmaxf(nu_air, 1.0e-6f);
            float fv_r = 0.78f + 0.26f * sqrtf(re_r);
            float ab_w = mp2m_thermo_ab(t_k, p, esat_w, LV);
            float s_sub = 1.0f - (qv_val / fmaxf(qsat_w, 1.0e-9f));
            float p_revp = 2.0f * PI * nr_val * dm_r * M1_FAC_R * fv_r * ab_w * s_sub;
            float dqs_dt_w = (LV * qsat_w) / (RV * t_k * t_k);
            float denom_w  = 1.0f + (LV / CP) * dqs_dt_w;
            float max_evp  = fminf(qr_val, fmaxf((qsat_w - qv_val) / denom_w, 0.0f));
            float dq_revp  = fminf(fmaxf(p_revp * dt_eff, 0.0f), max_evp);
            if (dq_revp > 0.0f) {
                float f_evp = dq_revp / qr_val;
                qr_val -= dq_revp;
                qv_val += dq_revp;
                nr_val = (qr_val > Q_MIN_2M) ? (nr_val * (1.0f - 0.50f * f_evp)) : 0.0f;
                th -= (th / t_k) * (LV / CP) * dq_revp;
                t_k = th * exner;
            }
        }

        // ---------------------------------------------------------------------
        // 4. ICE & MIXED-PHASE 2M PROCESSES (T < 0 C)
        // ---------------------------------------------------------------------
        if (t_k < T_FREEZE_2M && dt_eff > 0.0f) {
            esat_i = mp2m_esat_ice(t_k);
            qsat_i = mp2m_qsat(esat_i, p);

            // Bigg (1953) volume-dependent rain freezing with Gamma 6th-moment factor G6_R (qr/nr -> qg/ng or qh/nh)
            if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                float tc_sub = fminf(T_FREEZE_2M - t_k, 40.0f);
                float vol_drop = (qr_val / nr_val) / WATER_RHO;
                // Preferential freezing of larger drops: mass rate = G6_R * number rate (Reisner 1998 / Morrison 2005)
                float p_rfz_n = 100.0f * (expf(0.66f * tc_sub) - 1.0f) * vol_drop;
                float p_rfz_q = G6_R * p_rfz_n;
                float dq_rfz = fminf(fmaxf(qr_val * (1.0f - expf(-p_rfz_q * dt_eff)), 0.0f), qr_val);
                if (dq_rfz > 0.0f) {
                    float qr_old = qr_val;
                    float dm_r = calc_2m_dm(qr_old, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float dn_rfz_raw = nr_val * (1.0f - expf(-p_rfz_n * dt_eff));
                    float dn_rfz = fminf(fmaxf(dn_rfz_raw, dq_rfz / M_R_MAX), fminf(nr_val, dq_rfz / M_R_MIN));
                    qr_val -= dq_rfz;
                    nr_val  = fmaxf(nr_val - dn_rfz, 0.0f);
                    // Smooth scale-aware thresholds: keep proven 2 km thresholds unchanged (f_meso = 0 for dx <= 2 km),
                    // and smoothly relax only for coarser 3+ km grids where grid-averaged W is weaker
#if defined(CZNM_DX_M)
                    const float f_les_trig  = fminf(fmaxf((1000.0f - (float)CZNM_DX_M) / 800.0f, 0.0f), 1.0f);
                    const float f_meso_trig = fminf(fmaxf(((float)CZNM_DX_M - 2000.0f) / 1000.0f, 0.0f), 1.0f);
#else
                    const float f_les_trig  = 0.0f;
                    const float f_meso_trig = 1.0f;
#endif
                    const float W_HAIL_TRIG  = 12.0f + 4.0f * f_les_trig - 6.0f * f_meso_trig;
                    const float QR_HAIL_TRIG = 2.0e-3f - 0.8e-3f * f_meso_trig;
                    if (w_val > W_HAIL_TRIG && (dm_r > 1.6e-3f || qr_old > QR_HAIL_TRIG)) {
                        qh_val += dq_rfz;
                        nh_val += fminf(dn_rfz, dq_rfz / M_H_EMBRYO);
                    } else {
                        qg_val += dq_rfz;
                        ng_val += dn_rfz;
                    }
                    th += (th / t_k) * (LF / CP) * dq_rfz;
                    t_k = th * exner;
                }
            }

            // Cloud ice aggregation to snow (qi/ni -> qs/ns; moderated so upper convective anvils advect downwind)
            if (qi_val > Q_MIN_2M && ni_val > 0.0f) {
                float dm_i = calc_2m_dm(qi_val, ni_val, C_ICE, DM_I_MIN, DM_I_MAX);
                if (qi_val > 0.12e-3f || dm_i > 200.0e-6f) {
                    float size_boost = fminf(powf(dm_i / 180.0e-6f, 2.0f), 4.0f);
                    float p_iaut = 0.85e-3f * size_boost * fmaxf(qi_val - 0.06e-3f, 0.1f * qi_val);
                    float dq_iaut = fminf(fmaxf(p_iaut * dt_eff, 0.0f), qi_val);
                    if (dq_iaut > 0.0f) {
                        float dn_i_lost = ni_val * (dq_iaut / qi_val);
                        float m_snow_new = fmaxf(M_S_EMBRYO, 2.0f * (qi_val / ni_val));
                        qi_val -= dq_iaut;
                        ni_val  = fmaxf(ni_val - dn_i_lost, 0.0f);
                        qs_val += dq_iaut;
                        ns_val += fminf(dq_iaut / m_snow_new, 0.5f * dn_i_lost);
                    }
                }
            }

            // True 2M Snow collection of cloud ice (qi/ni + qs/ns -> qs): swept volume pi/4 * E_si * (rho*ns) * M2_s * |vs - vi| * qi
            if (qi_val > Q_MIN_2M && ni_val > 0.0f && qs_val > Q_MIN_2M && ns_val > 0.0f) {
                float e_si = 0.50f * expf(0.025f * fmaxf(t_k - T_FREEZE_2M, -40.0f));
                float dm_s = calc_2m_dm(qs_val, ns_val, C_SNOW, DM_S_MIN, DM_S_MAX);
                float vms = 0.0f, vns = 0.0f, vmi = 0.0f, vni = 0.0f;
                calc_2m_vt(qs_val, ns_val, rho, C_SNOW, DM_S_MIN, DM_S_MAX,
                           VM_COEFF_S, VN_COEFF_S, B_SNOW, VT_SNOW_CAP, vms, vns);
                calc_2m_vt(qi_val, ni_val, rho, C_ICE, DM_I_MIN, DM_I_MAX,
                           VM_COEFF_I, VN_COEFF_I, B_ICE, VT_ICE_CAP, vmi, vni);
                float dv_si = fmaxf(fabsf(vms - vmi), 0.1f * vms);
                float p_sci = (0.25f * PI) * e_si * (rho * ns_val) * (M2_FAC_S * dm_s * dm_s) * dv_si * qi_val;
                float dq_sci = fminf(fmaxf(p_sci * dt_eff, 0.0f), qi_val);
                if (dq_sci > 0.0f) {
                    float dn_i_lost = ni_val * (dq_sci / qi_val);
                    qi_val -= dq_sci;
                    ni_val  = fmaxf(ni_val - dn_i_lost, 0.0f);
                    qs_val += dq_sci;
                }
            }

            // Snow self-collection (moderated so stratiform aggregates don't runaway-clump to giant dBZ)
            if (qs_val > Q_MIN_2M && ns_val > 0.0f) {
                float e_ss = 0.1f + 0.8f * expf(0.06f * fmaxf(t_k - T_FREEZE_2M, -40.0f));
                float ss_fac = -0.35f * e_ss * rho * qs_val * dt_eff;
                ns_val *= expf(fmaxf(ss_fac, -1.0f));
                clamp_2m_species(qs_val, ns_val, M_S_MIN, M_S_MAX);
            }

            // Combined Hallett-Mossop rime tracker (T between -8 C and -3 C)
            float rime_for_hm = 0.0f;

            // True 2M Snow riming (qc + qs/ns -> qs or qg/ng): swept volume pi/4 * E_sc * (rho*ns) * M2_s * v_ms * qc
            if (qc_val > Q_MIN_2M && qs_val > Q_MIN_2M && ns_val > 0.0f) {
                float dm_s = calc_2m_dm(qs_val, ns_val, C_SNOW, DM_S_MIN, DM_S_MAX);
                float vms = 0.0f, vns = 0.0f;
                calc_2m_vt(qs_val, ns_val, rho, C_SNOW, DM_S_MIN, DM_S_MAX,
                           VM_COEFF_S, VN_COEFF_S, B_SNOW, VT_SNOW_CAP, vms, vns);
                float p_sac = (0.25f * PI) * 0.80f * (rho * ns_val) * (M2_FAC_S * dm_s * dm_s) * vms * qc_val;
                float dq_sac = fminf(fmaxf(p_sac * dt_eff, 0.0f), qc_val);
                if (dq_sac > 0.0f) {
                    float dn_c_lost = nc_val * (dq_sac / qc_val);
                    qc_val -= dq_sac;
                    nc_val  = fmaxf(nc_val - dn_c_lost, 0.0f);
                    qs_val += dq_sac;
                    rime_for_hm += dq_sac;
                    th += (th / t_k) * (LF / CP) * dq_sac;
                    t_k = th * exner;

                    if (qc_val > 0.35e-3f && qs_val > Q_MIN_2M) {
                        float dq_s2g = fminf(0.55f * dq_sac, qs_val);
                        float dn_s2g = ns_val * (dq_s2g / qs_val);
                        qs_val -= dq_s2g;
                        ns_val  = fmaxf(ns_val - dn_s2g, 0.0f);
                        qg_val += dq_s2g;
                        ng_val += dn_s2g;
                    }
                }
            }

            // True 2M Graupel riming (qc/qr + qg/ng -> qg) and conversion to hail
            if (qg_val > Q_MIN_2M && ng_val > 0.0f) {
                float dm_g = calc_2m_dm(qg_val, ng_val, C_GRAUP, DM_G_MIN, DM_G_MAX);
                float vmg = 0.0f, vng = 0.0f;
                calc_2m_vt(qg_val, ng_val, rho, C_GRAUP, DM_G_MIN, DM_G_MAX,
                           VM_COEFF_G, VN_COEFF_G, B_GRAUP, VT_GRAUP_CAP, vmg, vng);
                if (qc_val > Q_MIN_2M) {
                    float p_gacc = (0.25f * PI) * 0.80f * (rho * ng_val) * (M2_FAC_G * dm_g * dm_g) * vmg * qc_val;
                    float dq_gacc = fminf(fmaxf(p_gacc * dt_eff, 0.0f), qc_val);
                    if (dq_gacc > 0.0f) {
                        nc_val  = fmaxf(nc_val * (1.0f - dq_gacc / qc_val), 0.0f);
                        qc_val -= dq_gacc;
                        qg_val += dq_gacc;
                        rime_for_hm += dq_gacc;
                        th += (th / t_k) * (LF / CP) * dq_gacc;
                        t_k = th * exner;
                    }
                }
                if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                    float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float vmr = 0.0f, vnr = 0.0f;
                    calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                               VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
                    float d_cross2 = M2_FAC_G * dm_g * dm_g + 2.0f * M1_FAC_G * M1_FAC_R * dm_g * dm_r + M2_FAC_R * dm_r * dm_r;
                    float dv_gr = sqrtf((vmg - vmr) * (vmg - vmr) + 0.04f * vmg * vmr);
                    float p_gacr = (0.25f * PI) * 1.00f * (rho * ng_val) * d_cross2 * dv_gr * qr_val;
                    float dq_gacr = fminf(fmaxf(p_gacr * dt_eff, 0.0f), qr_val);
                    if (dq_gacr > 0.0f) {
                        nr_val  = fmaxf(nr_val * (1.0f - dq_gacr / qr_val), 0.0f);
                        qr_val -= dq_gacr;
                        qg_val += dq_gacr;
                        th += (th / t_k) * (LF / CP) * dq_gacr;
                        t_k = th * exner;
                    }
                }

                // Graupel -> Hail under strong convective updraft & supercooled LWC
                // Keeps proven <= 2 km thresholds unchanged (f_meso = 0), relaxing only for 3+ km grids
                clamp_2m_species(qg_val, ng_val, M_G_MIN, M_G_MAX);
                if (qg_val > 2.0e-4f && ng_val > 0.0f) {
                    dm_g = calc_2m_dm(qg_val, ng_val, C_GRAUP, DM_G_MIN, DM_G_MAX);
#if defined(CZNM_DX_M)
                    const float f_les_g2h  = fminf(fmaxf((1000.0f - (float)CZNM_DX_M) / 800.0f, 0.0f), 1.0f);
                    const float f_meso_g2h = fminf(fmaxf(((float)CZNM_DX_M - 2000.0f) / 1000.0f, 0.0f), 1.0f);
#else
                    const float f_les_g2h  = 0.0f;
                    const float f_meso_g2h = 1.0f;
#endif
                    const float W_G2H_HI   = 14.5f   + 1.5f * f_les_g2h    - 7.0f * f_meso_g2h;
                    const float W_G2H_LO   = 10.0f   + 1.0f * f_les_g2h    - 5.0f * f_meso_g2h;
                    const float LWC_G2H_HI = 2.8e-3f - 0.6e-3f * f_les_g2h - 1.6e-3f * f_meso_g2h;
                    const float LWC_G2H_LO = 2.0e-3f - 0.4e-3f * f_les_g2h - 1.2e-3f * f_meso_g2h;
                    const float DM_G_TRIG  = 4.0e-3f - 1.0e-3f * f_meso_g2h;
                    const float K_G2H      = 0.24f   + 0.11f * f_les_g2h   + 0.16f * f_meso_g2h;
                    float lwc_sup = qc_val + qr_val;
                    if ((w_val > W_G2H_HI && lwc_sup > LWC_G2H_HI)
                        || (qg_val > 5.0e-4f && dm_g > DM_G_TRIG && w_val > W_G2H_LO && lwc_sup > LWC_G2H_LO)) {
                        float p_g2h = K_G2H * (lwc_sup + 0.2e-3f) * qg_val;
                        float dq_g2h = fminf(fmaxf(p_g2h * dt_eff, 0.0f), qg_val);
                        if (dq_g2h > 0.0f) {
                            float dn_g2h = ng_val * (dq_g2h / qg_val);
                            float m_g_bar = qg_val / ng_val;
                            qg_val -= dq_g2h;
                            ng_val  = fmaxf(ng_val - dn_g2h, 0.0f);
                            qh_val += dq_g2h;
                            nh_val += dq_g2h / fmaxf(m_g_bar, M_H_EMBRYO);
                        }
                    }
                }
            }

            // True 2M Hail collection of cloud water & rain with Schumann-Ludlam wet-growth heat balance limit
            // Uses liquid-film LV (not LS) and conserves evaporated/condensed vapor mass dm_v into qv & enthalpy!
            if (qh_val > Q_MIN_2M && nh_val > 0.0f) {
                float dm_h = calc_2m_dm(qh_val, nh_val, C_HAIL, DM_H_MIN, DM_H_MAX);
                float vmh = 0.0f, vnh = 0.0f;
                calc_2m_vt(qh_val, nh_val, rho, C_HAIL, DM_H_MIN, DM_H_MAX,
                           VM_COEFF_H, VN_COEFF_H, B_HAIL, VT_HAIL_CAP, vmh, vnh);
                float dq_hacc = 0.0f;
                float dq_hacr = 0.0f;
                if (qc_val > Q_MIN_2M) {
                    float p_hacc = (0.25f * PI) * 0.80f * (rho * nh_val) * (M2_FAC_H * dm_h * dm_h) * vmh * qc_val;
                    dq_hacc = fminf(fmaxf(p_hacc * dt_eff, 0.0f), qc_val);
                    if (dq_hacc > 0.0f) {
                        nc_val  = fmaxf(nc_val * (1.0f - dq_hacc / qc_val), 0.0f);
                        qc_val -= dq_hacc;
                    }
                }
                if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                    float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float vmr = 0.0f, vnr = 0.0f;
                    calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                               VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
                    float d_cross2 = M2_FAC_H * dm_h * dm_h + 2.0f * M1_FAC_H * M1_FAC_R * dm_h * dm_r + M2_FAC_R * dm_r * dm_r;
                    float dv_hr = sqrtf((vmh - vmr) * (vmh - vmr) + 0.04f * vmh * vmr);
                    float p_hacr = (0.25f * PI) * 1.00f * (rho * nh_val) * d_cross2 * dv_hr * qr_val;
                    dq_hacr = fminf(fmaxf(p_hacr * dt_eff, 0.0f), qr_val);
                    if (dq_hacr > 0.0f) {
                        nr_val  = fmaxf(nr_val * (1.0f - dq_hacr / qr_val), 0.0f);
                        qr_val -= dq_hacr;
                    }
                }
                float dq_acc_tot = dq_hacc + dq_hacr;
                if (dq_acc_tot > 0.0f) {
                    float tc_sub_h = fmaxf(T_FREEZE_2M - t_k, 0.1f);
                    float ka_h = 0.0243f;
                    float dv_h = 2.11e-5f * (101325.0f / fmaxf(p, 2000.0f));
                    float qsat0_h = mp2m_qsat(611.2f, p);
                    float nu_h = 1.45e-5f * (RHO_SFC_2M / fmaxf(rho, 0.1f));
                    float fv_h = 0.78f + 0.26f * sqrtf((vmh * dm_h) / fmaxf(nu_h, 1.0e-6f));
                    float geom_h = 2.0f * PI * nh_val * dm_h * M1_FAC_H * fv_h;
                    float heat_c_h = ka_h * tc_sub_h;
                    float heat_v_h = LV * dv_h * rho * (qsat0_h - qv_val); // Liquid film at 0 C uses LV!
                    float heat_diss = fmaxf(heat_c_h + heat_v_h, 0.0f);
                    float p_hwet = (geom_h / LF) * heat_diss;
                    float dq_hwet_cap = fmaxf(p_hwet * dt_eff, 0.0f);
                    // Film vapor exchange (positive = evaporation from 0 C liquid film into qv)
                    float wet_frac = (dq_hwet_cap > 1.0e-12f) ? fminf(dq_acc_tot / dq_hwet_cap, 1.0f) : 0.0f;
                    float dm_v_raw = (geom_h * dv_h * rho * (qsat0_h - qv_val) * dt_eff) * wet_frac;
                    float dm_v = (dm_v_raw >= 0.0f)
                               ? fminf(dm_v_raw, fminf(0.5f * dq_acc_tot, fmaxf(qsat0_h - qv_val, 0.0f)))
                               : -fminf(-dm_v_raw, fmaxf(qv_val - qsat0_h, 0.0f));
                    float dq_freeze_avail = fmaxf(dq_acc_tot - dm_v, 0.0f);
                    float dq_freeze = fminf(dq_freeze_avail, dq_hwet_cap);
                    float dq_shed   = fmaxf(dq_freeze_avail - dq_freeze, 0.0f);

                    qv_val += dm_v;
                    if (dq_freeze > 0.0f) {
                        qh_val += dq_freeze;
                    }
                    if (dq_shed > 0.0f) {
                        qr_val += dq_shed;
                        nr_val += dq_shed / M_R_SHED_MAX;
                    }
                    // Exact moist-static-energy balance: +LF * dq_freeze - LV * dm_v
                    th += (th / t_k) * ((LF * dq_freeze - LV * dm_v) / CP);
                    t_k = th * exner;
                }
            }

            // Hallett-Mossop rime-splintering secondary ice production (265.15 K .. 270.15 K)
            if (rime_for_hm > 0.0f && t_k >= 265.15f && t_k <= 270.15f) {
                float f_hm = (t_k <= 268.15f) ? ((t_k - 265.15f) / 3.0f) : ((270.15f - t_k) / 2.0f);
                float dn_hm = 3.5e8f * f_hm * rime_for_hm;
                float dq_hm = fminf(dn_hm * M_I_SPLINT, 0.25f * (qs_val + qg_val));
                if (dq_hm > 0.0f) {
                    float src_tot = qs_val + qg_val;
                    float frac_s = (src_tot > 0.0f) ? (qs_val / src_tot) : 0.0f;
                    qs_val -= dq_hm * frac_s;
                    qg_val -= dq_hm * (1.0f - frac_s);
                    qi_val += dq_hm;
                    ni_val += dq_hm / M_I_SPLINT;
                }
            }

            clamp_all_2m(
                qc_val, nc_val, qr_val, nr_val, qi_val, ni_val,
                qs_val, ns_val, qg_val, ng_val, qh_val, nh_val
            );

            // Two-moment thermodynamic vapor deposition / sublimation for Ice, Snow, Graupel, Hail
            // Joint wet-bulb ice-saturation budget across all 4 frozen species (eliminates unbounded
            // sublimation destruction and 2*dt deposition/sublimation oscillations at dt=60..90s).
            esat_i = mp2m_esat_ice(t_k);
            qsat_i = mp2m_qsat(esat_i, p);
            float ab_i = mp2m_thermo_ab(t_k, p, esat_i, LS);
            float s_ice = (qv_val / fmaxf(qsat_i, 1.0e-9f)) - 1.0f;
            float nu_air = 1.45e-5f * (RHO_SFC_2M / fmaxf(rho, 0.1f));
            float dqs_dt_i = (LS * qsat_i) / (RV * t_k * t_k);
            float denom_i  = 1.0f + (LS / CP) * dqs_dt_i;
            float q_avail_ice = fabsf(qv_val - qsat_i) / denom_i;

            float dq_i = 0.0f, dq_s = 0.0f, dq_g = 0.0f, dq_h = 0.0f;
            float abs_s_ice = fabsf(s_ice);

            if (abs_s_ice > 1.0e-7f && q_avail_ice > 0.0f) {
                // Only deposit the residual fraction (1 - f_wbf_applied) onto qi/qs when WBF already grew them!
                float dep_scale_wbf = (s_ice > 0.0f) ? rem_dep_wbf : 1.0f;
                if (qi_val > Q_MIN_2M && ni_val > 0.0f) {
                    float dm_i = calc_2m_dm(qi_val, ni_val, C_ICE, DM_I_MIN, DM_I_MAX);
                    float rate_i = 2.0f * PI * ni_val * dm_i * M1_FAC_I * ab_i * abs_s_ice * dep_scale_wbf;
                    dq_i = fmaxf(rate_i * dt_eff, 0.0f);
                    if (s_ice < 0.0f) dq_i = fminf(dq_i, qi_val);
                }
                if (qs_val > Q_MIN_2M && ns_val > 0.0f) {
                    float dm_s = calc_2m_dm(qs_val, ns_val, C_SNOW, DM_S_MIN, DM_S_MAX);
                    float vms = 0.0f, vns = 0.0f;
                    calc_2m_vt(qs_val, ns_val, rho, C_SNOW, DM_S_MIN, DM_S_MAX,
                               VM_COEFF_S, VN_COEFF_S, B_SNOW, VT_SNOW_CAP, vms, vns);
                    float fv_s = 0.78f + 0.25f * sqrtf((vms * dm_s) / fmaxf(nu_air, 1.0e-6f));
                    float rate_s = 2.0f * PI * ns_val * dm_s * M1_FAC_S * fv_s * ab_i * abs_s_ice * dep_scale_wbf;
                    dq_s = fmaxf(rate_s * dt_eff, 0.0f);
                    if (s_ice < 0.0f) dq_s = fminf(dq_s, qs_val);
                }
                if (qg_val > Q_MIN_2M && ng_val > 0.0f) {
                    float dm_g = calc_2m_dm(qg_val, ng_val, C_GRAUP, DM_G_MIN, DM_G_MAX);
                    float vmg = 0.0f, vng = 0.0f;
                    calc_2m_vt(qg_val, ng_val, rho, C_GRAUP, DM_G_MIN, DM_G_MAX,
                               VM_COEFF_G, VN_COEFF_G, B_GRAUP, VT_GRAUP_CAP, vmg, vng);
                    float fv_g = 0.78f + 0.26f * sqrtf((vmg * dm_g) / fmaxf(nu_air, 1.0e-6f));
                    float rate_g = 2.0f * PI * ng_val * dm_g * M1_FAC_G * fv_g * ab_i * abs_s_ice;
                    dq_g = fmaxf(rate_g * dt_eff, 0.0f);
                    if (s_ice < 0.0f) dq_g = fminf(dq_g, qg_val);
                }
                if (qh_val > Q_MIN_2M && nh_val > 0.0f) {
                    float dm_h = calc_2m_dm(qh_val, nh_val, C_HAIL, DM_H_MIN, DM_H_MAX);
                    float vmh = 0.0f, vnh = 0.0f;
                    calc_2m_vt(qh_val, nh_val, rho, C_HAIL, DM_H_MIN, DM_H_MAX,
                               VM_COEFF_H, VN_COEFF_H, B_HAIL, VT_HAIL_CAP, vmh, vnh);
                    float fv_h = 0.78f + 0.26f * sqrtf((vmh * dm_h) / fmaxf(nu_air, 1.0e-6f));
                    float rate_h = 2.0f * PI * nh_val * dm_h * M1_FAC_H * fv_h * ab_i * abs_s_ice;
                    dq_h = fmaxf(rate_h * dt_eff, 0.0f);
                    if (s_ice < 0.0f) dq_h = fminf(dq_h, qh_val);
                }

                float dq_sum = dq_i + dq_s + dq_g + dq_h;
                if (dq_sum > q_avail_ice && dq_sum > 0.0f) {
                    float b_sc = q_avail_ice / dq_sum;
                    dq_i *= b_sc;
                    dq_s *= b_sc;
                    dq_g *= b_sc;
                    dq_h *= b_sc;
                    dq_sum = q_avail_ice;
                }

                if (dq_sum > 0.0f) {
                    if (s_ice >= 0.0f) {
                        qv_val -= dq_sum;
                        qi_val += dq_i;
                        qs_val += dq_s;
                        qg_val += dq_g;
                        qh_val += dq_h;
                        th += (th / t_k) * (LS / CP) * dq_sum;
                    } else {
                        if (dq_i > 0.0f) {
                            float f_sub = dq_i / fmaxf(qi_val, Q_MIN_2M);
                            qi_val = fmaxf(qi_val - dq_i, 0.0f);
                            ni_val = (qi_val > Q_MIN_2M) ? (ni_val * (1.0f - 0.50f * f_sub)) : 0.0f;
                        }
                        if (dq_s > 0.0f) {
                            float f_sub = dq_s / fmaxf(qs_val, Q_MIN_2M);
                            qs_val = fmaxf(qs_val - dq_s, 0.0f);
                            ns_val = (qs_val > Q_MIN_2M) ? (ns_val * (1.0f - 0.50f * f_sub)) : 0.0f;
                        }
                        if (dq_g > 0.0f) {
                            float f_sub = dq_g / fmaxf(qg_val, Q_MIN_2M);
                            qg_val = fmaxf(qg_val - dq_g, 0.0f);
                            ng_val = (qg_val > Q_MIN_2M) ? (ng_val * (1.0f - 0.50f * f_sub)) : 0.0f;
                        }
                        if (dq_h > 0.0f) {
                            float f_sub = dq_h / fmaxf(qh_val, Q_MIN_2M);
                            qh_val = fmaxf(qh_val - dq_h, 0.0f);
                            nh_val = (qh_val > Q_MIN_2M) ? (nh_val * (1.0f - 0.50f * f_sub)) : 0.0f;
                        }
                        qv_val += dq_sum;
                        th -= (th / t_k) * (LS / CP) * dq_sum;
                    }
                    t_k = th * exner;
                }
            }
        } else if (t_k > T_FREEZE_2M && dt_eff > 0.0f) {
            // -----------------------------------------------------------------
            // 5. FULL THERMODYNAMIC VENTILATED MELTING OF SNOW, GRAUPEL & HAIL (T > 0 C -> qr/nr)
            //    Includes signed wet-bulb vapor heat exchange (preserves dry-air snowline when Tw <= 0 C),
            //    fractal aggregate capacitance, warm-rain accretion heat, drop shedding, AND
            //    exact thermal cap preventing air from cooling below 0 C in one step.
            // -----------------------------------------------------------------
            float t_diff = t_k - T_FREEZE_2M;
            float ka = 0.0243f;
            float dv = 2.11e-5f * (101325.0f / fmaxf(p, 2000.0f));
            float qsat0 = mp2m_qsat(611.2f, p);
            float melt_base = (2.0f * PI) / (LF * rho);
            float nu_air = 1.45e-5f * (RHO_SFC_2M / fmaxf(rho, 0.1f));
            constexpr float CW_LIQ = 4186.0f; // Specific heat of liquid water [J/(kg*K)]

            // Snow melting (qs/ns -> qr/nr; fractal aggregate capacitance = 2.0)
            // Conserves both subsaturated/supersaturated vapor mass dm_v AND accreted cloud water qc -> qr!
            if (qs_val > Q_MIN_2M && ns_val > 0.0f && t_diff > 0.0f) {
                float dm_s = calc_2m_dm(qs_val, ns_val, C_SNOW, DM_S_MIN, DM_S_MAX);
                float vms = 0.0f, vns = 0.0f;
                calc_2m_vt(qs_val, ns_val, rho, C_SNOW, DM_S_MIN, DM_S_MAX,
                           VM_COEFF_S, VN_COEFF_S, B_SNOW, VT_SNOW_CAP, vms, vns);
                float fv_s = 0.78f + 0.25f * sqrtf((vms * dm_s) / fmaxf(nu_air, 1.0e-6f));
                float heat_c = ka * t_diff;
                float heat_v_signed = LV * dv * rho * (qv_val - qsat0);
                float heat_tot = fmaxf(heat_c + heat_v_signed, 0.0f);
                float p_smlt_diff = 2.0f * melt_base * heat_tot * (rho * ns_val) * dm_s * M1_FAC_S * fv_s;
                float dq_c_acc = 0.0f, dq_r_acc = 0.0f;
                if (qc_val > Q_MIN_2M) {
                    float p_sac_m = (0.25f * PI) * 0.80f * (rho * ns_val) * (M2_FAC_S * dm_s * dm_s) * vms * qc_val;
                    dq_c_acc = fminf(fmaxf(p_sac_m * dt_eff, 0.0f), qc_val);
                }
                if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                    float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float vmr = 0.0f, vnr = 0.0f;
                    calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                               VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
                    float d_cr2 = M2_FAC_S * dm_s * dm_s + 2.0f * M1_FAC_S * M1_FAC_R * dm_s * dm_r + M2_FAC_R * dm_r * dm_r;
                    float dv_sr = sqrtf((vms - vmr) * (vms - vmr) + 0.04f * vms * vmr);
                    float p_sar_m = (0.25f * PI) * 1.00f * (rho * ns_val) * d_cr2 * dv_sr * qr_val;
                    dq_r_acc = fminf(fmaxf(p_sar_m * dt_eff, 0.0f), qr_val);
                }
                float dq_diff_raw = fmaxf(p_smlt_diff * dt_eff, 0.0f);
                float dq_acc_raw  = (CW_LIQ * t_diff / LF) * (dq_c_acc + dq_r_acc);
                float dq_raw = dq_diff_raw + dq_acc_raw;
                float dq = fminf(dq_raw, qs_val);
                if (dq > 0.0f) {
                    float frac_diff = (dq_raw > 1.0e-12f) ? (dq_diff_raw / dq_raw) : 0.0f;
                    float dm_v_raw = (heat_tot > 1.0e-12f)
                                   ? ((LF / LV) * (heat_v_signed / heat_tot) * (dq * frac_diff)) : 0.0f;
                    float dm_v = (dm_v_raw >= 0.0f)
                               ? fminf(dm_v_raw, fmaxf(qv_val - qsat0, 0.0f))
                               : -fminf(-dm_v_raw, fminf(dq, fmaxf(qsat0 - qv_val, 0.0f)));
                    float dt_cool = (LF * dq - LV * dm_v) / CP;
                    if (dt_cool > t_diff && dt_cool > 0.0f) {
                        float m_sc = t_diff / dt_cool;
                        dq *= m_sc;
                        dm_v *= m_sc;
                        dq_c_acc *= m_sc;
                        dt_cool = t_diff;
                    }
                    float m_part = qs_val / ns_val;
                    float dn_lost = ns_val * (dq / qs_val);
                    if (dq_c_acc > 0.0f && qc_val > Q_MIN_2M) {
                        nc_val = fmaxf(nc_val * (1.0f - dq_c_acc / qc_val), 0.0f);
                        qc_val -= dq_c_acc;
                    } else {
                        dq_c_acc = 0.0f;
                    }
                    qs_val -= dq;
                    ns_val  = fmaxf(ns_val - dn_lost, 0.0f);
                    qv_val -= dm_v;
                    qr_val += fmaxf(dq + dm_v + dq_c_acc, 0.0f);
                    nr_val += dq / fminf(m_part, M_R_SHED_MAX);
                    th -= (th / t_k) * fmaxf(dt_cool, 0.0f);
                    t_k = th * exner;
                    t_diff = fmaxf(t_k - T_FREEZE_2M, 0.0f);
                }
            }

            // Graupel melting (qg/ng -> qr/nr; rimed capacitance = 1.4)
            if (qg_val > Q_MIN_2M && ng_val > 0.0f && t_diff > 0.0f) {
                float dm_g = calc_2m_dm(qg_val, ng_val, C_GRAUP, DM_G_MIN, DM_G_MAX);
                float vmg = 0.0f, vng = 0.0f;
                calc_2m_vt(qg_val, ng_val, rho, C_GRAUP, DM_G_MIN, DM_G_MAX,
                           VM_COEFF_G, VN_COEFF_G, B_GRAUP, VT_GRAUP_CAP, vmg, vng);
                float fv_g = 0.78f + 0.26f * sqrtf((vmg * dm_g) / fmaxf(nu_air, 1.0e-6f));
                float heat_c = ka * t_diff;
                float heat_v_signed = LV * dv * rho * (qv_val - qsat0);
                float heat_tot = fmaxf(heat_c + heat_v_signed, 0.0f);
                float p_gmlt_diff = 1.4f * melt_base * heat_tot * (rho * ng_val) * dm_g * M1_FAC_G * fv_g;
                float dq_c_acc = 0.0f, dq_r_acc = 0.0f;
                if (qc_val > Q_MIN_2M) {
                    float p_gac_m = (0.25f * PI) * 0.80f * (rho * ng_val) * (M2_FAC_G * dm_g * dm_g) * vmg * qc_val;
                    dq_c_acc = fminf(fmaxf(p_gac_m * dt_eff, 0.0f), qc_val);
                }
                if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                    float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float vmr = 0.0f, vnr = 0.0f;
                    calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                               VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
                    float d_cr2 = M2_FAC_G * dm_g * dm_g + 2.0f * M1_FAC_G * M1_FAC_R * dm_g * dm_r + M2_FAC_R * dm_r * dm_r;
                    float dv_gr = sqrtf((vmg - vmr) * (vmg - vmr) + 0.04f * vmg * vmr);
                    float p_gar_m = (0.25f * PI) * 1.00f * (rho * ng_val) * d_cr2 * dv_gr * qr_val;
                    dq_r_acc = fminf(fmaxf(p_gar_m * dt_eff, 0.0f), qr_val);
                }
                float dq_diff_raw = fmaxf(p_gmlt_diff * dt_eff, 0.0f);
                float dq_acc_raw  = (CW_LIQ * t_diff / LF) * (dq_c_acc + dq_r_acc);
                float dq_raw = dq_diff_raw + dq_acc_raw;
                float dq = fminf(dq_raw, qg_val);
                if (dq > 0.0f) {
                    float frac_diff = (dq_raw > 1.0e-12f) ? (dq_diff_raw / dq_raw) : 0.0f;
                    float dm_v_raw = (heat_tot > 1.0e-12f)
                                   ? ((LF / LV) * (heat_v_signed / heat_tot) * (dq * frac_diff)) : 0.0f;
                    float dm_v = (dm_v_raw >= 0.0f)
                               ? fminf(dm_v_raw, fmaxf(qv_val - qsat0, 0.0f))
                               : -fminf(-dm_v_raw, fminf(dq, fmaxf(qsat0 - qv_val, 0.0f)));
                    float dt_cool = (LF * dq - LV * dm_v) / CP;
                    if (dt_cool > t_diff && dt_cool > 0.0f) {
                        float m_sc = t_diff / dt_cool;
                        dq *= m_sc;
                        dm_v *= m_sc;
                        dq_c_acc *= m_sc;
                        dt_cool = t_diff;
                    }
                    float m_part = qg_val / ng_val;
                    float dn_lost = ng_val * (dq / qg_val);
                    if (dq_c_acc > 0.0f && qc_val > Q_MIN_2M) {
                        nc_val = fmaxf(nc_val * (1.0f - dq_c_acc / qc_val), 0.0f);
                        qc_val -= dq_c_acc;
                    } else {
                        dq_c_acc = 0.0f;
                    }
                    qg_val -= dq;
                    ng_val  = fmaxf(ng_val - dn_lost, 0.0f);
                    qv_val -= dm_v;
                    qr_val += fmaxf(dq + dm_v + dq_c_acc, 0.0f);
                    nr_val += dq / fminf(m_part, M_R_SHED_MAX);
                    th -= (th / t_k) * fmaxf(dt_cool, 0.0f);
                    t_k = th * exner;
                    t_diff = fmaxf(t_k - T_FREEZE_2M, 0.0f);
                }
            }

            // Hail melting (qh/nh -> qr/nr; giant hail sheds 2.2 mm raindrops!)
            if (qh_val > Q_MIN_2M && nh_val > 0.0f && t_diff > 0.0f) {
                float dm_h = calc_2m_dm(qh_val, nh_val, C_HAIL, DM_H_MIN, DM_H_MAX);
                float vmh = 0.0f, vnh = 0.0f;
                calc_2m_vt(qh_val, nh_val, rho, C_HAIL, DM_H_MIN, DM_H_MAX,
                           VM_COEFF_H, VN_COEFF_H, B_HAIL, VT_HAIL_CAP, vmh, vnh);
                float fv_h = 0.78f + 0.26f * sqrtf((vmh * dm_h) / fmaxf(nu_air, 1.0e-6f));
                float heat_c = ka * t_diff;
                float heat_v_signed = LV * dv * rho * (qv_val - qsat0);
                float heat_tot = fmaxf(heat_c + heat_v_signed, 0.0f);
                // Dense wet hailstones have moderate oblate capacitance ~1.40 (between sphere 1.0 and aggregate 1.8)
                float p_hmlt_diff = 1.40f * melt_base * heat_tot * (rho * nh_val) * dm_h * M1_FAC_H * fv_h;
                float dq_c_acc = 0.0f, dq_r_acc = 0.0f;
                if (qc_val > Q_MIN_2M) {
                    float p_hac_m = (0.25f * PI) * 0.80f * (rho * nh_val) * (M2_FAC_H * dm_h * dm_h) * vmh * qc_val;
                    dq_c_acc = fminf(fmaxf(p_hac_m * dt_eff, 0.0f), qc_val);
                }
                if (qr_val > Q_MIN_2M && nr_val > 0.0f) {
                    float dm_r = calc_2m_dm(qr_val, nr_val, C_RAIN, DM_R_MIN, DM_R_MAX);
                    float vmr = 0.0f, vnr = 0.0f;
                    calc_2m_vt(qr_val, nr_val, rho, C_RAIN, DM_R_MIN, DM_R_MAX,
                               VM_COEFF_R, VN_COEFF_R, B_RAIN, VT_RAIN_CAP, vmr, vnr);
                    float d_cr2 = M2_FAC_H * dm_h * dm_h + 2.0f * M1_FAC_H * M1_FAC_R * dm_h * dm_r + M2_FAC_R * dm_r * dm_r;
                    float dv_hr = sqrtf((vmh - vmr) * (vmh - vmr) + 0.04f * vmh * vmr);
                    float p_har_m = (0.25f * PI) * 1.00f * (rho * nh_val) * d_cr2 * dv_hr * qr_val;
                    dq_r_acc = fminf(fmaxf(p_har_m * dt_eff, 0.0f), qr_val);
                }
                float dq_diff_raw = fmaxf(p_hmlt_diff * dt_eff, 0.0f);
                float dq_acc_raw  = (CW_LIQ * t_diff / LF) * (dq_c_acc + dq_r_acc);
                float dq_raw = dq_diff_raw + dq_acc_raw;
                float dq = fminf(dq_raw, qh_val);
                if (dq > 0.0f) {
                    float frac_diff = (dq_raw > 1.0e-12f) ? (dq_diff_raw / dq_raw) : 0.0f;
                    float dm_v_raw = (heat_tot > 1.0e-12f)
                                   ? ((LF / LV) * (heat_v_signed / heat_tot) * (dq * frac_diff)) : 0.0f;
                    float dm_v = (dm_v_raw >= 0.0f)
                               ? fminf(dm_v_raw, fmaxf(qv_val - qsat0, 0.0f))
                               : -fminf(-dm_v_raw, fminf(dq, fmaxf(qsat0 - qv_val, 0.0f)));
                    float dt_cool = (LF * dq - LV * dm_v) / CP;
                    if (dt_cool > t_diff && dt_cool > 0.0f) {
                        float m_sc = t_diff / dt_cool;
                        dq *= m_sc;
                        dm_v *= m_sc;
                        dq_c_acc *= m_sc;
                        dt_cool = t_diff;
                    }
                    float m_part = qh_val / nh_val;
                    float dn_lost = nh_val * (dq / qh_val);
                    if (dq_c_acc > 0.0f && qc_val > Q_MIN_2M) {
                        nc_val = fmaxf(nc_val * (1.0f - dq_c_acc / qc_val), 0.0f);
                        qc_val -= dq_c_acc;
                    } else {
                        dq_c_acc = 0.0f;
                    }
                    qh_val -= dq;
                    nh_val  = fmaxf(nh_val - dn_lost, 0.0f);
                    qv_val -= dm_v;
                    qr_val += fmaxf(dq + dm_v + dq_c_acc, 0.0f);
                    nr_val += dq / fminf(m_part, M_R_SHED_MAX);
                    th -= (th / t_k) * fmaxf(dt_cool, 0.0f);
                    t_k = th * exner;
                }
            }
        }

        // Final paired clamp & write back
        clamp_all_2m(
            qc_val, nc_val, qr_val, nr_val, qi_val, ni_val,
            qs_val, ns_val, qg_val, ng_val, qh_val, nh_val
        );

        theta[idx] = fminf(fmaxf(th, 150.0f), 650.0f);
        qv[idx]    = fmaxf(qv_val, 0.0f);

        st_hydro(qc, idx, qc_val); st_hydro(nc, idx, nc_val);
        st_hydro(qr, idx, qr_val); st_hydro(nr, idx, nr_val);
        st_hydro(qi, idx, qi_val); st_hydro(ni, idx, ni_val);
        st_hydro(qs, idx, qs_val); st_hydro(ns, idx, ns_val);
        st_hydro(qg, idx, qg_val); st_hydro(ng, idx, ng_val);
        st_hydro(qh, idx, qh_val); st_hydro(nh, idx, nh_val);

        float dbz_k = in_phys ? calc_2m_dbz(
            qc_val, nc_val, qr_val, nr_val, qi_val, ni_val,
            qs_val, ns_val, qg_val, ng_val, qh_val, nh_val, rho, t_k
        ) : -30.0f;
        dbz_out[idx] = dbz_k;
        max_dbz_col = fmaxf(max_dbz_col, dbz_k);
    }

    dbz_comp_out[col_2d] = in_phys ? max_dbz_col : -30.0f;
}

// ==============================================================================
// DEVICE HELPER: SUB-STEPPED CONSERVATIVE TWO-MOMENT BIDIAGONAL SEDIMENTATION
// Exact finite-volume mass conservation, zero dry-layer stalling, zero Q_HYD_MAX clipping,
// and bounded substep Courant number (C_sub <= 2.5) for physical size sorting.
// ==============================================================================
__device__ inline float sediment_species_2m(
    int col_2d,
    hydro_t* __restrict__ q_ptr,
    hydro_t* __restrict__ n_ptr,
    const float* rho_col,
    const float* dz_col,
    float c_mass,
    float d_min,
    float d_max,
    float m_min,
    float m_max,
    float vm_coeff,
    float vn_coeff,
    float b_exp,
    float vt_cap,
    float dt
) {
    float q_col[NZ], n_col[NZ];
    bool has_any = false;
    float cfl_max = 0.0f;

    #pragma unroll
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float qv = ld_hydro(q_ptr, idx);
        float nv = ld_hydro(n_ptr, idx);
        clamp_2m_species(qv, nv, m_min, m_max);
        q_col[k] = qv;
        n_col[k] = nv;
        if (qv > Q_MIN_2M) {
            has_any = true;
            float vmk = 0.0f, vnk = 0.0f;
            calc_2m_vt(qv, nv, rho_col[k], c_mass, d_min, d_max,
                       vm_coeff, vn_coeff, b_exp, vt_cap, vmk, vnk);
            // Also check CFL against lowest layer dz_col[0] if particle can fall through it
            float dz_ref = (k > 0) ? fminf(dz_col[k], dz_col[k - 1]) : dz_col[0];
            cfl_max = fmaxf(cfl_max, vmk * dt / dz_ref);
        }
    }
    if (!has_any || dt <= 0.0f) return 0.0f;

    // Adaptive substepping: explicit 4th-order CW84 PPM flux-form sedimentation for cfl_max <= 22.4
    // (substep CFL <= 0.70, cap 32 covers L60/L70/L90+ including thin 15m surface layers).
    // Falls back seamlessly to unconditionally stable implicit bidiagonal sweep if cfl_max > 22.4.
    float precip_mass_tot = 0.0f; // [kg/m^2] integrated over full dt

    if (cfl_max <= 22.4f) {
        int n_sub = (int)ceilf(cfl_max / 0.70f);
        if (n_sub < 1) n_sub = 1;
        if (n_sub > 32) n_sub = 32;
        float dt_s = dt / (float)n_sub;

        for (int sub = 0; sub < n_sub; ++sub) {
            float dm_in = 0.0f; // Downward mass [kg/m^2] entering top of layer k
            float dn_in = 0.0f; // Downward number [#/m^2] entering top of layer k
            float q_p2 = q_col[NZ - 1], q_p1 = q_col[NZ - 1];
            float n_p2 = n_col[NZ - 1], n_p1 = n_col[NZ - 1];

            for (int k = NZ - 1; k >= 0; --k) {
                float rhok = rho_col[k];
                float dzk  = dz_col[k];
                float mass_air = rhok * dzk; // [kg/m^2]
                float inv_mass_air = 1.0f / mass_air;

                float q_c = q_col[k];
                float n_c = n_col[k];
                float q_m1 = (k > 0) ? q_col[k - 1] : q_c;
                float q_m2 = (k > 1) ? q_col[k - 2] : q_m1;
                float n_m1 = (k > 0) ? n_col[k - 1] : n_c;
                float n_m2 = (k > 1) ? n_col[k - 2] : n_m1;

                if (q_c <= Q_MIN_2M && dm_in <= 0.0f) {
                    q_col[k] = 0.0f;
                    n_col[k] = 0.0f;
                    dm_in = 0.0f;
                    dn_in = 0.0f;
                    q_p2 = q_p1; q_p1 = q_c;
                    n_p2 = n_p1; n_p1 = n_c;
                    continue;
                }

                float dm_out = 0.0f;
                float dn_out = 0.0f;
                if (q_c > Q_MIN_2M) {
                    float vmk = 0.0f, vnk = 0.0f;
                    float n_cl = fminf(fmaxf(n_c, q_c / m_max), fminf(q_c / m_min, N_HYD_MAX_2M));
                    calc_2m_vt(q_c, n_cl, rhok, c_mass, d_min, d_max,
                               vm_coeff, vn_coeff, b_exp, vt_cap, vmk, vnk);
                    // Keep vn/vm bounded >= 0.65 so differential sorting never explodes Dm at rain fronts
                    vnk = fmaxf(vnk, 0.65f * vmk);
                    float cm_k = vmk * (dt_s / dzk);
                    float cn_k = vnk * (dt_s / dzk);
                    if (cm_k <= 0.85f) {
                        // Exact CW84 4th-order PPM downward flux (preserving vm/vn gravitational size sorting)
                        float sl_qu = (q_p1 - q_p2) * (q_c - q_p1) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(q_p1 - q_p2), 2.0f * fabsf(q_c - q_p1)), 0.5f * fabsf(q_c - q_p2)), q_p1 - q_p2) : 0.0f;
                        float sl_qc = (q_c - q_p1) * (q_m1 - q_c) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(q_c - q_p1), 2.0f * fabsf(q_m1 - q_c)), 0.5f * fabsf(q_m1 - q_p1)), q_c - q_p1) : 0.0f;
                        float sl_qd = (q_m1 - q_c) * (q_m2 - q_m1) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(q_m1 - q_c), 2.0f * fabsf(q_m2 - q_m1)), 0.5f * fabsf(q_m2 - q_c)), q_m1 - q_c) : 0.0f;
                        float ql = fminf(fmaxf(0.5f * (q_p1 + q_c) + (sl_qu - sl_qc) * (1.0f / 6.0f), fminf(q_p1, q_c)), fmaxf(q_p1, q_c));
                        float qr = fminf(fmaxf(0.5f * (q_c + q_m1) + (sl_qc - sl_qd) * (1.0f / 6.0f), fminf(q_c, q_m1)), fmaxf(q_c, q_m1));
                        if ((qr - q_c) * (q_c - ql) <= 0.0f) { ql = q_c; qr = q_c; }
                        else {
                            float dq = qr - ql, q6 = 6.0f * (q_c - 0.5f * (ql + qr));
                            if (dq * q6 > dq * dq) ql = fmaxf(0.0f, 3.0f * q_c - 2.0f * qr);
                            else if (-dq * dq > dq * q6) qr = fmaxf(0.0f, 3.0f * q_c - 2.0f * ql);
                        }
                        float q6 = 6.0f * (q_c - 0.5f * (ql + qr));
                        float q_avg = fmaxf(qr - 0.5f * cm_k * ((qr - ql) - (1.0f - (2.0f / 3.0f) * cm_k) * q6), 0.0f);

                        float sl_nu = (n_p1 - n_p2) * (n_c - n_p1) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(n_p1 - n_p2), 2.0f * fabsf(n_c - n_p1)), 0.5f * fabsf(n_c - n_p2)), n_p1 - n_p2) : 0.0f;
                        float sl_nc = (n_c - n_p1) * (n_m1 - n_c) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(n_c - n_p1), 2.0f * fabsf(n_m1 - n_c)), 0.5f * fabsf(n_m1 - n_p1)), n_c - n_p1) : 0.0f;
                        float sl_nd = (n_m1 - n_c) * (n_m2 - n_m1) > 0.0f
                            ? copysignf(fminf(fminf(2.0f * fabsf(n_m1 - n_c), 2.0f * fabsf(n_m2 - n_m1)), 0.5f * fabsf(n_m2 - n_c)), n_m1 - n_c) : 0.0f;
                        float nl = fminf(fmaxf(0.5f * (n_p1 + n_c) + (sl_nu - sl_nc) * (1.0f / 6.0f), fminf(n_p1, n_c)), fmaxf(n_p1, n_c));
                        float nr = fminf(fmaxf(0.5f * (n_c + n_m1) + (sl_nc - sl_nd) * (1.0f / 6.0f), fminf(n_c, n_m1)), fmaxf(n_c, n_m1));
                        if ((nr - n_c) * (n_c - nl) <= 0.0f) { nl = n_c; nr = n_c; }
                        else {
                            float dn = nr - nl, n6 = 6.0f * (n_c - 0.5f * (nl + nr));
                            if (dn * n6 > dn * dn) nl = fmaxf(0.0f, 3.0f * n_c - 2.0f * nr);
                            else if (-dn * dn > dn * n6) nr = fmaxf(0.0f, 3.0f * n_c - 2.0f * nl);
                        }
                        float n6 = 6.0f * (n_c - 0.5f * (nl + nr));
                        float n_avg = fmaxf(nr - 0.5f * cn_k * ((nr - nl) - (1.0f - (2.0f / 3.0f) * cn_k) * n6), 0.0f);

                        // Couple relative departure only in direction of cell mean to prevent Dm edge spikes
                        if (q_c > 1.0e-12f && n_c > 1.0e-12f) {
                            float dq_r = q_avg / q_c - 1.0f;
                            float dn_r = n_avg / n_c - 1.0f;
                            float d_r = (dq_r * dn_r > 0.0f) ? copysignf(fminf(fabsf(dq_r), fabsf(dn_r)), dq_r) : 0.0f;
                            float d_cap = (1.0f / fmaxf(cm_k, 1.0e-5f)) - 1.0f;
                            d_r = fminf(fmaxf(d_r, -1.0f), d_cap);
                            q_avg = q_c * (1.0f + d_r);
                            n_avg = n_c * (1.0f + d_r);
                        }
                        dm_out = fminf(fmaxf(cm_k * mass_air * q_avg, 0.0f), mass_air * q_c);
                        dn_out = fminf(fmaxf(cn_k * mass_air * n_avg, 0.0f), mass_air * n_c);
                    } else {
                        // Local CFL > 0.85 guard: unconditionally stable implicit cell step
                        float q_prov = q_c + dm_in * inv_mass_air;
                        float n_prov = n_c + dn_in * inv_mass_air;
                        float q_imp = q_prov / (1.0f + cm_k);
                        float n_imp = n_prov / (1.0f + cn_k);
                        dm_out = fmaxf(mass_air * (q_prov - q_imp), 0.0f);
                        dn_out = fmaxf(mass_air * (n_prov - n_imp), 0.0f);
                    }
                }

                float q_new = fmaxf((mass_air * q_c + dm_in - dm_out) * inv_mass_air, 0.0f);
                float n_new = fmaxf((mass_air * n_c + dn_in - dn_out) * inv_mass_air, 0.0f);
                if (q_new > Q_MIN_2M) {
                    n_new = fminf(fmaxf(n_new, q_new / m_max), fminf(q_new / m_min, N_HYD_MAX_2M));
                } else {
                    n_new = 0.0f;
                }
                q_col[k] = q_new;
                n_col[k] = n_new;
                dm_in = dm_out;
                dn_in = dn_out;
                q_p2 = q_p1; q_p1 = q_c;
                n_p2 = n_p1; n_p1 = n_c;
            }
            precip_mass_tot += dm_in;
        }
    } else {
        // Extreme fallback (cfl_max > 22.4, e.g. giant hail on thin LES layer): unconditionally stable implicit sweep
        int n_sub = 32;
        float dt_s = dt / (float)n_sub;
        for (int sub = 0; sub < n_sub; ++sub) {
            float flux_m_in = 0.0f;
            float flux_n_in = 0.0f;

            for (int k = NZ - 1; k >= 0; --k) {
                float rhok = rho_col[k];
                float dzk  = dz_col[k];
                float mass_air = rhok * dzk;
                float inv_mass_air = 1.0f / mass_air;

                float q_old = q_col[k];
                float n_old = n_col[k];
                if (q_old <= 0.0f && flux_m_in <= 0.0f) {
                    q_col[k] = 0.0f;
                    n_col[k] = 0.0f;
                    flux_m_in = 0.0f;
                    flux_n_in = 0.0f;
                    continue;
                }

                float q_prov = q_old + dt_s * inv_mass_air * flux_m_in;
                float n_prov = n_old + dt_s * inv_mass_air * flux_n_in;

                float vmk = 0.0f, vnk = 0.0f;
                if (q_prov > Q_MIN_2M) {
                    float n_cl = fminf(fmaxf(n_prov, q_prov / m_max), fminf(q_prov / m_min, N_HYD_MAX_2M));
                    calc_2m_vt(q_prov, n_cl, rhok, c_mass, d_min, d_max,
                               vm_coeff, vn_coeff, b_exp, vt_cap, vmk, vnk);
                    vnk = fmaxf(vnk, 0.65f * vmk);
                }

                float cm_k = vmk * (dt_s / dzk);
                float cn_k = vnk * (dt_s / dzk);
                float q_new = q_prov / (1.0f + cm_k);
                float n_new = n_prov / (1.0f + cn_k);

                if (q_new > Q_MIN_2M) {
                    n_new = fminf(fmaxf(n_new, q_new / m_max), fminf(q_new / m_min, N_HYD_MAX_2M));
                } else {
                    n_new = 0.0f;
                }
                flux_m_in = rhok * vmk * q_new;
                flux_n_in = rhok * vnk * n_new;

                q_col[k] = q_new;
                n_col[k] = n_new;
            }
            precip_mass_tot += flux_m_in * dt_s;
        }
    }

    // Final paired trace cleanup & write back
    for (int k = 0; k < NZ; ++k) {
        clamp_2m_species(q_col[k], n_col[k], m_min, m_max);
        int idx = k * TOTAL_2D + col_2d;
        st_hydro(q_ptr, idx, q_col[k]);
        st_hydro(n_ptr, idx, n_col[k]);
    }

    // Mean surface mass flux [kg / (m^2 * s)] over dt
    return precip_mass_tot / dt;
}

// ==============================================================================
// KERNEL 2: DOUBLE-MOMENT GRAVITATIONAL SIZE-SORTING SEDIMENTATION
// ==============================================================================
__global__ void kernel_microphysics_2m_sedimentation(
    const hydro_t* __restrict__ qc, const hydro_t* __restrict__ nc,
    hydro_t* __restrict__ qr, hydro_t* __restrict__ nr,
    hydro_t* __restrict__ qi, hydro_t* __restrict__ ni,
    hydro_t* __restrict__ qs, hydro_t* __restrict__ ns,
    hydro_t* __restrict__ qg, hydro_t* __restrict__ ng,
    hydro_t* __restrict__ qh, hydro_t* __restrict__ nh,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ z3d_w,
    float* __restrict__ rainnc,
    float* __restrict__ snownc,
    float* __restrict__ graupelnc,
    float* __restrict__ hailnc,
    float* __restrict__ rain_rate_out,
    const float* __restrict__ t2m,          // nullable 2m air temperature [K]
    float* __restrict__ sr_out,             // nullable frozen precip fraction [0..1]
    float* __restrict__ fzrainnc,           // nullable accumulated freezing rain [mm]
    float* __restrict__ hail_maxk1,         // nullable interval-max ground hail diameter [m]
    float* __restrict__ hail_max2d,         // nullable interval-max column hail diameter [m]
    float* __restrict__ dbz_out,            // post-sedimentation 3D reflectivity [dBZ]
    float* __restrict__ dbz_comp_out,       // post-sedimentation 2D composite reflectivity [dBZ]
    float dt
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti < HALO || ti >= HALO + NX || tj < HALO || tj >= HALO + NY) return;

    int col_2d = tj * NX_STRIDE + ti;
    float rho_col[NZ], dz_col[NZ], t_col[NZ];
    float t_k0 = 285.0f;

    #pragma unroll
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float p = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
        float t_k = fmaxf(theta[idx], 150.0f) * powf(p / P_REF, KAPPA);
        t_col[k] = t_k;
        if (k == 0) t_k0 = t_k;
        float qv_k = fmaxf(qv[idx], 0.0f);
        rho_col[k] = p / (RD * t_k * (1.0f + 0.608f * qv_k));
        if (k < NZ - 1) {
            dz_col[k] = fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
        } else {
            dz_col[k] = fmaxf(z3d_w[idx] - z3d_w[(k - 1) * TOTAL_2D + col_2d], 5.0f);
        }
    }

    float flux_r = sediment_species_2m(col_2d, qr, nr, rho_col, dz_col,
        C_RAIN,  DM_R_MIN, DM_R_MAX, M_R_MIN, M_R_MAX, VM_COEFF_R, VN_COEFF_R, B_RAIN,  VT_RAIN_CAP,  dt);
    float flux_i = sediment_species_2m(col_2d, qi, ni, rho_col, dz_col,
        C_ICE,   DM_I_MIN, DM_I_MAX, M_I_MIN, M_I_MAX, VM_COEFF_I, VN_COEFF_I, B_ICE,   VT_ICE_CAP,   dt);
    float flux_s = sediment_species_2m(col_2d, qs, ns, rho_col, dz_col,
        C_SNOW,  DM_S_MIN, DM_S_MAX, M_S_MIN, M_S_MAX, VM_COEFF_S, VN_COEFF_S, B_SNOW,  VT_SNOW_CAP,  dt);
    float flux_g = sediment_species_2m(col_2d, qg, ng, rho_col, dz_col,
        C_GRAUP, DM_G_MIN, DM_G_MAX, M_G_MIN, M_G_MAX, VM_COEFF_G, VN_COEFF_G, B_GRAUP, VT_GRAUP_CAP, dt);
    float flux_h = sediment_species_2m(col_2d, qh, nh, rho_col, dz_col,
        C_HAIL,  DM_H_MIN, DM_H_MAX, M_H_MIN, M_H_MAX, VM_COEFF_H, VN_COEFF_H, B_HAIL,  VT_HAIL_CAP,  dt);

    float scale_mm = (dt / WATER_RHO) * 1000.0f;
    rainnc[col_2d]    += flux_r * scale_mm;
    snownc[col_2d]    += (flux_s + flux_i) * scale_mm;
    graupelnc[col_2d] += flux_g * scale_mm;
    hailnc[col_2d]    += flux_h * scale_mm;
    float tot_flux = flux_r + flux_i + flux_s + flux_g + flux_h;
    rain_rate_out[col_2d] = tot_flux * 3600.0f;

    float t_sfc = (t2m != nullptr) ? t2m[col_2d] : t_k0;
    if (sr_out != nullptr) {
        if (tot_flux > 1.0e-8f) {
            sr_out[col_2d] = fminf(fmaxf((flux_i + flux_s + flux_g + flux_h) / tot_flux, 0.0f), 1.0f);
        } else {
            sr_out[col_2d] = fminf(fmaxf((275.15f - t_sfc) / 2.5f, 0.0f), 1.0f);
        }
    }
    if (fzrainnc != nullptr && flux_r > 0.0f && t_sfc <= 273.15f) {
        fzrainnc[col_2d] += flux_r * scale_mm;
    }

    // 2-Moment simulated max hailstone diameter [m] & post-sedimentation 6th-moment dBZ refresh
    float d_sfc = 0.0f;
    if (hail_maxk1 != nullptr || hail_max2d != nullptr) {
        float qh0 = ld_hydro(qh, col_2d), nh0 = ld_hydro(nh, col_2d);
        if (qh0 > 1.0e-5f && nh0 > 0.0f) {
            float dm_h0 = calc_2m_dm(qh0, nh0, C_HAIL, DM_H_MIN, DM_H_MAX);
            float w_q = fminf(qh0 / 6.0e-5f, 1.0f);
            d_sfc = fminf(3.4f * dm_h0 * w_q, 0.14f);
        }
        float qg0 = ld_hydro(qg, col_2d), ng0 = ld_hydro(ng, col_2d);
        if (qg0 > 1.5e-4f && ng0 > 0.0f) {
            float dm_g0 = calc_2m_dm(qg0, ng0, C_GRAUP, DM_G_MIN, DM_G_MAX);
            d_sfc = fmaxf(d_sfc, fminf(2.2f * dm_g0, 0.015f));
        }
        if (hail_maxk1 != nullptr) {
            hail_maxk1[col_2d] = fmaxf(hail_maxk1[col_2d], d_sfc);
        }
    }

    float d_col = d_sfc;
    float max_dbz = -30.0f;
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float qhk = ld_hydro(qh, idx), nhk = ld_hydro(nh, idx);
        float qgk = ld_hydro(qg, idx), ngk = ld_hydro(ng, idx);
        if (hail_max2d != nullptr) {
            if (qhk > 1.0e-5f && nhk > 0.0f) {
                float dm_hk = calc_2m_dm(qhk, nhk, C_HAIL, DM_H_MIN, DM_H_MAX);
                float w_q = fminf(qhk / 6.0e-5f, 1.0f);
                d_col = fmaxf(d_col, fminf(3.4f * dm_hk * w_q, 0.14f));
            }
            if (qgk > 1.5e-3f && ngk > 0.0f) {
                float dm_gk = calc_2m_dm(qgk, ngk, C_GRAUP, DM_G_MIN, DM_G_MAX);
                d_col = fmaxf(d_col, fminf(2.2f * dm_gk, 0.015f));
            }
        }
        if (dbz_out != nullptr) {
            float dbz_k = calc_2m_dbz(
                ld_hydro(qc, idx), ld_hydro(nc, idx),
                ld_hydro(qr, idx), ld_hydro(nr, idx),
                ld_hydro(qi, idx), ld_hydro(ni, idx),
                ld_hydro(qs, idx), ld_hydro(ns, idx),
                qgk, ngk,
                qhk, nhk, rho_col[k], t_col[k]
            );
            dbz_out[idx] = dbz_k;
            max_dbz = fmaxf(max_dbz, dbz_k);
        }
    }
    if (hail_max2d != nullptr) {
        hail_max2d[col_2d] = fmaxf(hail_max2d[col_2d], d_col);
    }
    if (dbz_comp_out != nullptr) {
        dbz_comp_out[col_2d] = max_dbz;
    }
}

__device__ inline float tvd_van_leer(float a, float b) {
    float prod = a * b;
    return (prod > 0.0f) ? (2.0f * prod / (a + b)) : 0.0f;
}

// Coupled (q, N) 4th-order Colella & Woodward (1984) Piecewise Parabolic Method (PPM):
// - True 4th-order spatial & exact 1-step Courant-integrated flux form (unconditionally stable |c| <= 1)
// - Strictly positive-definite & monotonic (zero overshoots/Gibbs dipoles)
// - Couples relative departure from cell mean across (q, N) so Dm ~ (q/N)^(1/3) & dBZ never spike at edges
// - 5-point upwind-centered stencil [u2, u1, c0, d1, d2] fits strictly inside HALO >= 3!
__device__ __forceinline__ float ppm_mc_slope(float a, float b) {
    if (a * b <= 0.0f) return 0.0f;
    float aa = fabsf(a), ba = fabsf(b);
    float mag = fminf(fminf(2.0f * aa, 2.0f * ba), 0.5f * (aa + ba));
    return (a > 0.0f) ? mag : -mag;
}

__device__ __forceinline__ float ppm_cw84_right_avg(
    float u2, float u1, float c0, float d1, float d2, float cfl
) {
    float sl_u = ppm_mc_slope(u1 - u2, c0 - u1);
    float sl_c = ppm_mc_slope(c0 - u1, d1 - c0);
    float sl_d = ppm_mc_slope(d1 - c0, d2 - d1);

    float al = 0.5f * (u1 + c0) + (sl_u - sl_c) * (1.0f / 6.0f);
    float ar = 0.5f * (c0 + d1) + (sl_c - sl_d) * (1.0f / 6.0f);
    al = fminf(fmaxf(al, fminf(u1, c0)), fmaxf(u1, c0));
    ar = fminf(fmaxf(ar, fminf(c0, d1)), fmaxf(c0, d1));

    if ((ar - c0) * (c0 - al) <= 0.0f) {
        al = c0;
        ar = c0;
    } else {
        float da = ar - al;
        float a6 = 6.0f * (c0 - 0.5f * (al + ar));
        if (da * a6 > da * da) {
            al = fmaxf(0.0f, 3.0f * c0 - 2.0f * ar);
        } else if (-da * da > da * a6) {
            ar = fmaxf(0.0f, 3.0f * c0 - 2.0f * al);
        }
    }
    float a6 = 6.0f * (c0 - 0.5f * (al + ar));
    float avg = ar - 0.5f * cfl * ((ar - al) - (1.0f - (2.0f / 3.0f) * cfl) * a6);
    return fmaxf(avg, 0.0f);
}

__device__ __forceinline__ void ppm_cw84_pair_avg(
    float qu2, float qu1, float qc0, float qd1, float qd2,
    float nu2, float nu1, float nc0, float nd1, float nd2,
    float cfl, float& q_avg, float& n_avg
) {
    q_avg = ppm_cw84_right_avg(qu2, qu1, qc0, qd1, qd2, cfl);
    n_avg = ppm_cw84_right_avg(nu2, nu1, nc0, nd1, nd2, cfl);
    if (qc0 > 1.0e-12f && nc0 > 1.0e-12f) {
        float dq_rel = q_avg / qc0 - 1.0f;
        float dn_rel = n_avg / nc0 - 1.0f;
        float d_rel = 0.0f;
        if (dq_rel * dn_rel > 0.0f) {
            float mag = fminf(fabsf(dq_rel), fabsf(dn_rel));
            d_rel = (dq_rel > 0.0f) ? mag : -mag;
        }
        float d_max = (1.0f / fmaxf(cfl, 1.0e-5f)) - 1.0f;
        d_rel = fminf(fmaxf(d_rel, -1.0f), d_max);
        q_avg = qc0 * (1.0f + d_rel);
        n_avg = nc0 * (1.0f + d_rel);
    }
}

__device__ __forceinline__ void tvd_van_leer_pair(
    float aq, float bq, float an, float bn, float& sl_q, float& sl_n
) {
    float pq = aq * bq;
    float pn = an * bn;
    if (pq > 0.0f && pn > 0.0f) {
        float aa = fabsf(aq), ba = fabsf(bq);
        float an_a = fabsf(an), bn_a = fabsf(bn);
        float phi_q = fminf(fminf(2.0f * aa, 2.0f * ba), 0.5f * (aa + ba)) / aa;
        float phi_n = fminf(fminf(2.0f * an_a, 2.0f * bn_a), 0.5f * (an_a + bn_a)) / an_a;
        float phi   = fminf(phi_q, phi_n);
        sl_q = phi * aq;
        sl_n = phi * an;
    } else {
        sl_q = 0.0f;
        sl_n = 0.0f;
    }
}

__device__ __forceinline__ float mp2m_rho_at(
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    int idx
) {
    float p = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
    float t_k = fmaxf(theta[idx], 150.0f) * powf(p / P_REF, KAPPA);
    return p / (RD * t_k * (1.0f + 0.608f * fmaxf(qv[idx], 0.0f)));
}

__device__ __forceinline__ float mp2m_dz_at(
    const float* __restrict__ z3d_w, int k, int col_2d
) {
    int idx = k * TOTAL_2D + col_2d;
    if (k < NZ - 1) {
        return fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
    }
    return fmaxf(z3d_w[idx] - z3d_w[(k - 1) * TOTAL_2D + col_2d], 5.0f);
}

// ==============================================================================
// KERNEL 3: DIRECTIONALLY-SPLIT (X -> Y+Z) 3D COORDINATE-RELATIVE TVD ADVECTION
// Strictly TVD & positivity-preserving up to 1D CFL <= 1.0 (eliminates unsplit 2D
// c_x + c_y > 0.50 overshoot/clipping mass bias and eliminates 12 cp.copyto/step!).
//   pass_mode == 0 : 1D X van Leer TVD sweep (f_in -> f_out, copies halo)
//   pass_mode == 1 : 1D Y van Leer TVD sweep + race-free vertical implicit sweep
// ==============================================================================
__global__ void kernel_microphysics_2m_advect_field(
    const hydro_t* __restrict__ f_in,
    hydro_t* __restrict__ f_out,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,       // nullable (1.0 if null)
    float dt,
    float inv_dx,
    float inv_dy,
    float val_cap,
    int   pass_mode
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            st_hydro(f_out, idx, fminf(fmaxf(ld_hydro(f_in, idx), 0.0f), val_cap));
        }
        return;
    }

    float m = (msft != nullptr) ? msft[col_2d] : 1.0f;
    float idx_m = inv_dx * m;
    float idy_m = inv_dy * m;

    if (pass_mode == 0) {
        // Pass 1: 1D X van Leer TVD sweep (strictly monotone for |u|*dt/dx <= 1.0)
        for (int k = 0; k < NZ; ++k) {
            int k_off   = k * TOTAL_2D;
            int idx     = k_off + col_2d;
            int idx_im2 = k_off + tj * NX_STRIDE + (ti - 2);
            int idx_im1 = k_off + tj * NX_STRIDE + (ti - 1);
            int idx_ip1 = k_off + tj * NX_STRIDE + (ti + 1);
            int idx_ip2 = k_off + tj * NX_STRIDE + (ti + 2);

            float u_val = u[idx];
            float cx_raw = fabsf(u_val) * dt * idx_m;
            float c_lim  = (cx_raw > 0.98f) ? (0.98f / cx_raw) : 1.0f;
            float cx     = cx_raw * c_lim;
            float dt_x   = dt * c_lim;

            float fc   = ld_hydro(f_in, idx);
            float fxm2 = ld_hydro(f_in, idx_im2), fxm1 = ld_hydro(f_in, idx_im1);
            float fxp1 = ld_hydro(f_in, idx_ip1), fxp2 = ld_hydro(f_in, idx_ip2);

            float df_dx;
            if (u_val >= 0.0f) {
                float sl_c  = tvd_van_leer(fc   - fxm1, fxp1 - fc);
                float sl_m1 = tvd_van_leer(fxm1 - fxm2, fc   - fxm1);
                float f_p = fc   + 0.5f * (1.0f - cx) * sl_c;
                float f_m = fxm1 + 0.5f * (1.0f - cx) * sl_m1;
                df_dx = (f_p - f_m) * idx_m;
            } else {
                float sl_c  = tvd_van_leer(fxp1 - fc,   fc   - fxm1);
                float sl_p1 = tvd_van_leer(fxp2 - fxp1, fxp1 - fc);
                float f_p = fxp1 - 0.5f * (1.0f - cx) * sl_p1;
                float f_m = fc   - 0.5f * (1.0f - cx) * sl_c;
                df_dx = (f_p - f_m) * idx_m;
            }
            float f_new = fminf(fmaxf(fc - u_val * df_dx * dt_x, 0.0f), val_cap);
            st_hydro(f_out, idx, f_new);
        }
        return;
    }

    // Pass 2: 1D Y van Leer TVD sweep + race-free implicit vertical advection
    float inv_2dx = 0.5f * idx_m;
    float inv_2dy = 0.5f * idy_m;
    float col[NZ], col_up[NZ], w_rel[NZ], dz[NZ];

    for (int k = 0; k < NZ; ++k) {
        int k_off   = k * TOTAL_2D;
        int idx     = k_off + col_2d;
        int idx_im1 = k_off + tj * NX_STRIDE + (ti - 1);
        int idx_ip1 = k_off + tj * NX_STRIDE + (ti + 1);
        int idx_jm2 = k_off + (tj - 2) * NX_STRIDE + ti;
        int idx_jm1 = k_off + (tj - 1) * NX_STRIDE + ti;
        int idx_jp1 = k_off + (tj + 1) * NX_STRIDE + ti;
        int idx_jp2 = k_off + (tj + 2) * NX_STRIDE + ti;

        float u_val = u[idx], v_val = v[idx], w_val = w[idx];
        float sx = (z3d_w[idx_ip1] - z3d_w[idx_im1]) * inv_2dx;
        float sy = (z3d_w[idx_jp1] - z3d_w[idx_jm1]) * inv_2dy;
        w_rel[k] = (k > 0 && k < NZ - 1) ? (w_val - (u_val * sx + v_val * sy)) : 0.0f;
        if (k < NZ - 1) {
            dz[k] = fmaxf(z3d_w[(k + 1) * TOTAL_2D + col_2d] - z3d_w[idx], 5.0f);
        } else {
            dz[k] = fmaxf(z3d_w[idx] - z3d_w[(k - 1) * TOTAL_2D + col_2d], 5.0f);
        }

        float cy_raw = fabsf(v_val) * dt * idy_m;
        float c_lim  = (cy_raw > 0.98f) ? (0.98f / cy_raw) : 1.0f;
        float cy     = cy_raw * c_lim;
        float dt_y   = dt * c_lim;

        float fc   = ld_hydro(f_in, idx);
        float fym2 = ld_hydro(f_in, idx_jm2), fym1 = ld_hydro(f_in, idx_jm1);
        float fyp1 = ld_hydro(f_in, idx_jp1), fyp2 = ld_hydro(f_in, idx_jp2);

        float df_dy;
        if (v_val >= 0.0f) {
            float sl_c  = tvd_van_leer(fc   - fym1, fyp1 - fc);
            float sl_m1 = tvd_van_leer(fym1 - fym2, fc   - fym1);
            float f_p = fc   + 0.5f * (1.0f - cy) * sl_c;
            float f_m = fym1 + 0.5f * (1.0f - cy) * sl_m1;
            df_dy = (f_p - f_m) * idy_m;
        } else {
            float sl_c  = tvd_van_leer(fyp1 - fc,   fc   - fym1);
            float sl_p1 = tvd_van_leer(fyp2 - fyp1, fyp1 - fc);
            float f_p = fyp1 - 0.5f * (1.0f - cy) * sl_p1;
            float f_m = fc   - 0.5f * (1.0f - cy) * sl_c;
            df_dy = (f_p - f_m) * idy_m;
        }

        col[k] = fminf(fmaxf(fc - v_val * df_dy * dt_y, 0.0f), val_cap);
        col_up[k] = col[k];
    }

    // Upward implicit flux sweep (w_rel > 0) written to col_up
    for (int k = 1; k < NZ; ++k) {
        float w_up = fmaxf(w_rel[k], 0.0f);
        if (w_up > 0.001f) {
            float c_k = (w_up * dt) / dz[k - 1];
            col_up[k] = (col_up[k] + c_k * col_up[k - 1]) / (1.0f + c_k);
        }
    }

    // Downward implicit flux sweep (w_rel < 0)
    for (int k = NZ - 2; k >= 0; --k) {
        float w_dn = fmaxf(-w_rel[k], 0.0f);
        if (w_dn > 0.001f) {
            float c_k = (w_dn * dt) / dz[k];
            col_up[k] = (col_up[k] + c_k * col_up[k + 1]) / (1.0f + c_k);
        }
    }

    for (int k = 0; k < NZ; ++k) {
        st_hydro(f_out, k * TOTAL_2D + col_2d, fminf(fmaxf(col_up[k], 0.0f), val_cap));
    }
}

// ==============================================================================
// KERNEL 3b: BATCHED 4-TRACER COUPLED (q, N) 3D FLUX-FORM X-SWEEP & CONSERVATIVE
//            RHO-WEIGHTED Y+Z IMPLICIT ADVECTION (0 MB EXTRA VRAM)
// ==============================================================================
// Paired inputs: (f0=qA, f1=nA, f2=qB, f3=nB).
// - X and Y sweeps use conservative finite-volume flux-form on rho*dz with shared
//   (q, N) van Leer limiter so Dm = (q/(c*N))^(1/3) is preserved across cloud rims.
// - Z sweep uses exact face-centered contravariant w_face[k] and finite-volume
//   implicit mass-flux conservation on M_k = rho_k * dz_k * q_k (exact column mass
//   conservation in stratified anvils & updrafts).
__device__ __forceinline__ void mp2m_advect_x_pair(
    const hydro_t* __restrict__ q_in,
    const hydro_t* __restrict__ n_in,
    int k_off, int tj, int ti,
    float u_p, float u_m, float cx_p, float cx_m,
    float fu_p, float fu_m, float rdz_c, float dt_idx_m,
    float q_cap, float n_cap,
    float& q_out, float& n_out
) {
    // 7-point symmetric stencil [ti-3 .. ti+3] fits strictly inside HALO >= 3
    int row     = k_off + tj * NX_STRIDE;
    float qxm3  = ld_hydro(q_in, row + (ti - 3));
    float qxm2  = ld_hydro(q_in, row + (ti - 2));
    float qxm1  = ld_hydro(q_in, row + (ti - 1));
    float qc    = ld_hydro(q_in, row + ti);
    float qxp1  = ld_hydro(q_in, row + (ti + 1));
    float qxp2  = ld_hydro(q_in, row + (ti + 2));
    float qxp3  = ld_hydro(q_in, row + (ti + 3));

    float nxm3  = ld_hydro(n_in, row + (ti - 3));
    float nxm2  = ld_hydro(n_in, row + (ti - 2));
    float nxm1  = ld_hydro(n_in, row + (ti - 1));
    float nc    = ld_hydro(n_in, row + ti);
    float nxp1  = ld_hydro(n_in, row + (ti + 1));
    float nxp2  = ld_hydro(n_in, row + (ti + 2));
    float nxp3  = ld_hydro(n_in, row + (ti + 3));

    // Right face i+1/2 coupled 4th-order CW84 PPM reconstruction (bit-exact match with cell i+1 left face!)
    float q_fp, n_fp;
    if (u_p >= 0.0f) {
        ppm_cw84_pair_avg(qxm2, qxm1, qc, qxp1, qxp2, nxm2, nxm1, nc, nxp1, nxp2, cx_p, q_fp, n_fp);
    } else {
        ppm_cw84_pair_avg(qxp3, qxp2, qxp1, qc, qxm1, nxp3, nxp2, nxp1, nc, nxm1, cx_p, q_fp, n_fp);
    }

    // Left face i-1/2 coupled 4th-order CW84 PPM reconstruction
    float q_fm, n_fm;
    if (u_m >= 0.0f) {
        ppm_cw84_pair_avg(qxm3, qxm2, qxm1, qc, qxp1, nxm3, nxm2, nxm1, nc, nxp1, cx_m, q_fm, n_fm);
    } else {
        ppm_cw84_pair_avg(qxp2, qxp1, qc, qxm1, qxm2, nxp2, nxp1, nc, nxm1, nxm2, cx_m, q_fm, n_fm);
    }

    float inv_rdz = 1.0f / fmaxf(rdz_c, 1.0e-5f);
    q_out = fminf(fmaxf(qc - dt_idx_m * (fu_p * q_fp - fu_m * q_fm) * inv_rdz, 0.0f), q_cap);
    n_out = fminf(fmaxf(nc - dt_idx_m * (fu_p * n_fp - fu_m * n_fm) * inv_rdz, 0.0f), n_cap);
}

__global__ void kernel_microphysics_2m_advect_x_batch4(
    const hydro_t* __restrict__ f0_in, hydro_t* __restrict__ f0_out, float cap0,
    const hydro_t* __restrict__ f1_in, hydro_t* __restrict__ f1_out, float cap1,
    const hydro_t* __restrict__ f2_in, hydro_t* __restrict__ f2_out, float cap2,
    const hydro_t* __restrict__ f3_in, hydro_t* __restrict__ f3_out, float cap3,
    const float* __restrict__ u,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    float dt,
    float inv_dx
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    int k  = blockIdx.z;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE || k >= NZ) return;

    int col_2d = tj * NX_STRIDE + ti;
    int k_off  = k * TOTAL_2D;
    int idx    = k_off + col_2d;

    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        st_hydro(f0_out, idx, fminf(fmaxf(ld_hydro(f0_in, idx), 0.0f), cap0));
        st_hydro(f1_out, idx, fminf(fmaxf(ld_hydro(f1_in, idx), 0.0f), cap1));
        st_hydro(f2_out, idx, fminf(fmaxf(ld_hydro(f2_in, idx), 0.0f), cap2));
        st_hydro(f3_out, idx, fminf(fmaxf(ld_hydro(f3_in, idx), 0.0f), cap3));
        return;
    }

    int col_im1 = tj * NX_STRIDE + (ti - 1);
    int col_ip1 = tj * NX_STRIDE + (ti + 1);
    int idx_im1 = k_off + col_im1;
    int idx_ip1 = k_off + col_ip1;

    float m_c   = (msft != nullptr) ? msft[col_2d]  : 1.0f;
    float m_im1 = (msft != nullptr) ? msft[col_im1] : 1.0f;
    float m_ip1 = (msft != nullptr) ? msft[col_ip1] : 1.0f;
    float idx_m = inv_dx * m_c;

    float rdz_c   = mp2m_rho_at(p_base, p_prime, theta, qv, idx)     * mp2m_dz_at(z3d_w, k, col_2d);
    float rdz_im1 = mp2m_rho_at(p_base, p_prime, theta, qv, idx_im1) * mp2m_dz_at(z3d_w, k, col_im1);
    float rdz_ip1 = mp2m_rho_at(p_base, p_prime, theta, qv, idx_ip1) * mp2m_dz_at(z3d_w, k, col_ip1);

    float u_c   = u[idx];
    float u_p   = 0.5f * (u_c + u[idx_ip1]);
    float u_m   = 0.5f * (u[idx_im1] + u_c);

    float idx_mp = inv_dx * 0.5f * (m_c + m_ip1);
    float idx_mm = inv_dx * 0.5f * (m_im1 + m_c);
    float cx_p_raw = fabsf(u_p) * dt * idx_mp;
    float cx_m_raw = fabsf(u_m) * dt * idx_mm;
    float s_p = (cx_p_raw > 0.95f) ? (0.95f / cx_p_raw) : 1.0f;
    float s_m = (cx_m_raw > 0.95f) ? (0.95f / cx_m_raw) : 1.0f;
    float cx_p = cx_p_raw * s_p;
    float cx_m = cx_m_raw * s_m;

    float fu_p = 0.5f * (rdz_c + rdz_ip1) * (u_p * s_p);
    float fu_m = 0.5f * (rdz_im1 + rdz_c) * (u_m * s_m);
    float dt_idx_m = dt * idx_m;

    float q0, n0, q1, n1;
    mp2m_advect_x_pair(f0_in, f1_in, k_off, tj, ti, u_p, u_m, cx_p, cx_m, fu_p, fu_m, rdz_c, dt_idx_m, cap0, cap1, q0, n0);
    mp2m_advect_x_pair(f2_in, f3_in, k_off, tj, ti, u_p, u_m, cx_p, cx_m, fu_p, fu_m, rdz_c, dt_idx_m, cap2, cap3, q1, n1);

    st_hydro(f0_out, idx, q0);
    st_hydro(f1_out, idx, n0);
    st_hydro(f2_out, idx, q1);
    st_hydro(f3_out, idx, n1);
}

__device__ __forceinline__ void mp2m_advect_y_pair(
    const hydro_t* __restrict__ q_in,
    const hydro_t* __restrict__ n_in,
    int k_off, int tj, int ti,
    float v_p, float v_m, float cy_p, float cy_m,
    float fv_p, float fv_m, float rdz_c, float dt_idy_m,
    float q_cap, float n_cap,
    float& q_out, float& n_out
) {
    float qym3 = ld_hydro(q_in, k_off + (tj - 3) * NX_STRIDE + ti);
    float qym2 = ld_hydro(q_in, k_off + (tj - 2) * NX_STRIDE + ti);
    float qym1 = ld_hydro(q_in, k_off + (tj - 1) * NX_STRIDE + ti);
    float qc   = ld_hydro(q_in, k_off + tj * NX_STRIDE + ti);
    float qyp1 = ld_hydro(q_in, k_off + (tj + 1) * NX_STRIDE + ti);
    float qyp2 = ld_hydro(q_in, k_off + (tj + 2) * NX_STRIDE + ti);
    float qyp3 = ld_hydro(q_in, k_off + (tj + 3) * NX_STRIDE + ti);

    float nym3 = ld_hydro(n_in, k_off + (tj - 3) * NX_STRIDE + ti);
    float nym2 = ld_hydro(n_in, k_off + (tj - 2) * NX_STRIDE + ti);
    float nym1 = ld_hydro(n_in, k_off + (tj - 1) * NX_STRIDE + ti);
    float nc   = ld_hydro(n_in, k_off + tj * NX_STRIDE + ti);
    float nyp1 = ld_hydro(n_in, k_off + (tj + 1) * NX_STRIDE + ti);
    float nyp2 = ld_hydro(n_in, k_off + (tj + 2) * NX_STRIDE + ti);
    float nyp3 = ld_hydro(n_in, k_off + (tj + 3) * NX_STRIDE + ti);

    float q_fp, n_fp;
    if (v_p >= 0.0f) {
        ppm_cw84_pair_avg(qym2, qym1, qc, qyp1, qyp2, nym2, nym1, nc, nyp1, nyp2, cy_p, q_fp, n_fp);
    } else {
        ppm_cw84_pair_avg(qyp3, qyp2, qyp1, qc, qym1, nyp3, nyp2, nyp1, nc, nym1, cy_p, q_fp, n_fp);
    }

    float q_fm, n_fm;
    if (v_m >= 0.0f) {
        ppm_cw84_pair_avg(qym3, qym2, qym1, qc, qyp1, nym3, nym2, nym1, nc, nyp1, cy_m, q_fm, n_fm);
    } else {
        ppm_cw84_pair_avg(qyp2, qyp1, qc, qym1, qym2, nyp2, nyp1, nc, nym1, nym2, cy_m, q_fm, n_fm);
    }

    float inv_rdz = 1.0f / fmaxf(rdz_c, 1.0e-5f);
    q_out = fminf(fmaxf(qc - dt_idy_m * (fv_p * q_fp - fv_m * q_fm) * inv_rdz, 0.0f), q_cap);
    n_out = fminf(fmaxf(nc - dt_idy_m * (fv_p * n_fp - fv_m * n_fm) * inv_rdz, 0.0f), n_cap);
}

__global__ void CZNM_LAUNCH_BOUNDS(128, 2) kernel_microphysics_2m_advect_yz_batch4(
    const hydro_t* __restrict__ f0_in, hydro_t* __restrict__ f0_out, float cap0,
    const hydro_t* __restrict__ f1_in, hydro_t* __restrict__ f1_out, float cap1,
    const hydro_t* __restrict__ f2_in, hydro_t* __restrict__ f2_out, float cap2,
    const hydro_t* __restrict__ f3_in, hydro_t* __restrict__ f3_out, float cap3,
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ z3d_w,
    const float* __restrict__ msft,
    float dt,
    float inv_dx,
    float inv_dy
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    if (i < 0 || i >= NX || j < 0 || j >= NY) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            st_hydro(f0_out, idx, fminf(fmaxf(ld_hydro(f0_in, idx), 0.0f), cap0));
            st_hydro(f1_out, idx, fminf(fmaxf(ld_hydro(f1_in, idx), 0.0f), cap1));
            st_hydro(f2_out, idx, fminf(fmaxf(ld_hydro(f2_in, idx), 0.0f), cap2));
            st_hydro(f3_out, idx, fminf(fmaxf(ld_hydro(f3_in, idx), 0.0f), cap3));
        }
        return;
    }

    int col_jm1 = (tj - 1) * NX_STRIDE + ti;
    int col_jp1 = (tj + 1) * NX_STRIDE + ti;
    float m_c   = (msft != nullptr) ? msft[col_2d]  : 1.0f;
    float m_jm1 = (msft != nullptr) ? msft[col_jm1] : 1.0f;
    float m_jp1 = (msft != nullptr) ? msft[col_jp1] : 1.0f;
    float idx_m   = inv_dx * m_c;
    float idy_m   = inv_dy * m_c;
    float idy_mp  = inv_dy * 0.5f * (m_c + m_jp1);
    float idy_mm  = inv_dy * 0.5f * (m_jm1 + m_c);
    float inv_2dx = 0.5f * idx_m;
    float inv_2dy = 0.5f * idy_m;
    float dt_idy_m = dt * idy_m;

    // Store column air mass M_air[k] = rho_k * dz_k, signed contravariant bottom-face velocity w_face[k],
    // and tracer masses m0..m3 = M_air * q (exact same 6*NZ local memory footprint for any NZ = 60/70/90+!).
    float rdz_col[NZ];
    float w_face[NZ];
    float m0[NZ], m1[NZ], m2[NZ], m3[NZ];

    bool has_any = false;
    float cfl_z_max = 0.0f;
    float u_prev = 0.0f, v_prev = 0.0f;

    for (int k = 0; k < NZ; ++k) {
        int k_off   = k * TOTAL_2D;
        int idx     = k_off + col_2d;
        int idx_jm1 = k_off + col_jm1;
        int idx_jp1 = k_off + col_jp1;

        float u_val = u[idx];
        float v_val = v[idx];
        float dz_k  = mp2m_dz_at(z3d_w, k, col_2d);
        float rho_k = mp2m_rho_at(p_base, p_prime, theta, qv, idx);
        float rdz_c = rho_k * dz_k;
        rdz_col[k]  = rdz_c;

        float rdz_jm1 = mp2m_rho_at(p_base, p_prime, theta, qv, idx_jm1) * mp2m_dz_at(z3d_w, k, col_jm1);
        float rdz_jp1 = mp2m_rho_at(p_base, p_prime, theta, qv, idx_jp1) * mp2m_dz_at(z3d_w, k, col_jp1);

        float v_p = 0.5f * (v_val + v[idx_jp1]);
        float v_m = 0.5f * (v[idx_jm1] + v_val);
        float cy_p_raw = fabsf(v_p) * dt * idy_mp;
        float cy_m_raw = fabsf(v_m) * dt * idy_mm;
        float s_p = (cy_p_raw > 0.95f) ? (0.95f / cy_p_raw) : 1.0f;
        float s_m = (cy_m_raw > 0.95f) ? (0.95f / cy_m_raw) : 1.0f;
        float cy_p = cy_p_raw * s_p;
        float cy_m = cy_m_raw * s_m;
        float fv_p = 0.5f * (rdz_c + rdz_jp1) * (v_p * s_p);
        float fv_m = 0.5f * (rdz_jm1 + rdz_c) * (v_m * s_m);

        float q0_y, n0_y, q1_y, n1_y;
        mp2m_advect_y_pair(f0_in, f1_in, k_off, tj, ti, v_p, v_m, cy_p, cy_m, fv_p, fv_m, rdz_c, dt_idy_m, cap0, cap1, q0_y, n0_y);
        mp2m_advect_y_pair(f2_in, f3_in, k_off, tj, ti, v_p, v_m, cy_p, cy_m, fv_p, fv_m, rdz_c, dt_idy_m, cap2, cap3, q1_y, n1_y);

        // Bottom face k contravariant velocity (between k-1 and k; w_face[0] = 0 at ground)
        float w_bot = 0.0f;
        if (k > 0) {
            int idx_im1 = k_off + tj * NX_STRIDE + (ti - 1);
            int idx_ip1 = k_off + tj * NX_STRIDE + (ti + 1);
            float sx_bot = (z3d_w[idx_ip1] - z3d_w[idx_im1]) * inv_2dx;
            float sy_bot = (z3d_w[idx_jp1] - z3d_w[idx_jm1]) * inv_2dy;
            float u_bot = 0.5f * (u_prev + u_val);
            float v_bot = 0.5f * (v_prev + v_val);
            w_bot = w[idx] - (u_bot * sx_bot + v_bot * sy_bot);
        }
        w_face[k] = w_bot;

        m0[k] = rdz_c * q0_y;
        m1[k] = rdz_c * n0_y;
        m2[k] = rdz_c * q1_y;
        m3[k] = rdz_c * n1_y;
        if (q0_y > 0.0f || q1_y > 0.0f) {
            has_any = true;
        }

        u_prev = u_val;
        v_prev = v_val;
    }

    if (has_any) {
        // Compute max total-outflow vertical Courant number across column
        for (int k = 0; k < NZ; ++k) {
            float dz_k = mp2m_dz_at(z3d_w, k, col_2d);
            float w_top = (k < NZ - 1) ? w_face[k + 1] : 0.0f;
            float w_bot = w_face[k];
            float c_out = (fmaxf(w_top, 0.0f) + fmaxf(-w_bot, 0.0f)) * dt / dz_k;
            cfl_z_max = fmaxf(cfl_z_max, c_out);
        }

        if (cfl_z_max > 1.0e-5f && cfl_z_max <= 11.2f) {
            // Adaptive-substepped explicit 4th-order coupled (q, N) CW84 PPM vertical advection
            // (substep total outflow CFL <= 0.70 -> strictly positive, exact column mass conservation!)
            int n_sub = (int)ceilf(cfl_z_max / 0.70f);
            if (n_sub < 1) n_sub = 1;
            if (n_sub > 16) n_sub = 16;
            float dt_s = dt / (float)n_sub;

            auto get_q = [&](const float* m_arr, int kk) -> float {
                int kc = (kk < 0) ? 0 : ((kk >= NZ) ? (NZ - 1) : kk);
                return m_arr[kc] / fmaxf(rdz_col[kc], 1.0e-5f);
            };

            for (int sub = 0; sub < n_sub; ++sub) {
                float q0_m2 = get_q(m0, 0), q0_m1 = q0_m2;
                float n0_m2 = get_q(m1, 0), n0_m1 = n0_m2;
                float q1_m2 = get_q(m2, 0), q1_m1 = q1_m2;
                float n1_m2 = get_q(m3, 0), n1_m1 = n1_m2;
                float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f, fb3 = 0.0f;

                for (int k = 0; k < NZ; ++k) {
                    float q0_c = get_q(m0, k), n0_c = get_q(m1, k);
                    float q1_c = get_q(m2, k), n1_c = get_q(m3, k);
                    float ft0 = 0.0f, ft1 = 0.0f, ft2 = 0.0f, ft3 = 0.0f;

                    if (k < NZ - 1) {
                        float wf = w_face[k + 1];
                        if (wf > 1.0e-4f) {
                            // Upward across face k+1 from cell k into k+1
                            float dz_up = mp2m_dz_at(z3d_w, k, col_2d);
                            float cf = fminf((wf * dt_s) / dz_up, 0.85f);
                            float dm_air = cf * rdz_col[k];
                            float q0_p1 = get_q(m0, k + 1), q0_p2 = get_q(m0, k + 2);
                            float n0_p1 = get_q(m1, k + 1), n0_p2 = get_q(m1, k + 2);
                            float q1_p1 = get_q(m2, k + 1), q1_p2 = get_q(m2, k + 2);
                            float n1_p1 = get_q(m3, k + 1), n1_p2 = get_q(m3, k + 2);
                            float qa0, na0, qa1, na1;
                            ppm_cw84_pair_avg(q0_m2, q0_m1, q0_c, q0_p1, q0_p2, n0_m2, n0_m1, n0_c, n0_p1, n0_p2, cf, qa0, na0);
                            ppm_cw84_pair_avg(q1_m2, q1_m1, q1_c, q1_p1, q1_p2, n1_m2, n1_m1, n1_c, n1_p1, n1_p2, cf, qa1, na1);
                            ft0 = dm_air * qa0;
                            ft1 = dm_air * na0;
                            ft2 = dm_air * qa1;
                            ft3 = dm_air * na1;
                        } else if (wf < -1.0e-4f) {
                            // Downward across face k+1 from cell k+1 into k (negative flux!)
                            float dz_dn = mp2m_dz_at(z3d_w, k + 1, col_2d);
                            float cf = fminf((-wf * dt_s) / dz_dn, 0.85f);
                            float dm_air = cf * rdz_col[k + 1];
                            float q0_p1 = get_q(m0, k + 1), q0_p2 = get_q(m0, k + 2), q0_p3 = get_q(m0, k + 3);
                            float n0_p1 = get_q(m1, k + 1), n0_p2 = get_q(m1, k + 2), n0_p3 = get_q(m1, k + 3);
                            float q1_p1 = get_q(m2, k + 1), q1_p2 = get_q(m2, k + 2), q1_p3 = get_q(m2, k + 3);
                            float n1_p1 = get_q(m3, k + 1), n1_p2 = get_q(m3, k + 2), n1_p3 = get_q(m3, k + 3);
                            float qa0, na0, qa1, na1;
                            ppm_cw84_pair_avg(q0_p3, q0_p2, q0_p1, q0_c, q0_m1, n0_p3, n0_p2, n0_p1, n0_c, n0_m1, cf, qa0, na0);
                            ppm_cw84_pair_avg(q1_p3, q1_p2, q1_p1, q1_c, q1_m1, n1_p3, n1_p2, n1_p1, n1_c, n1_m1, cf, qa1, na1);
                            ft0 = -dm_air * qa0;
                            ft1 = -dm_air * na0;
                            ft2 = -dm_air * qa1;
                            ft3 = -dm_air * na1;
                        }
                    }

                    m0[k] = fmaxf(m0[k] + fb0 - ft0, 0.0f);
                    m1[k] = fmaxf(m1[k] + fb1 - ft1, 0.0f);
                    m2[k] = fmaxf(m2[k] + fb2 - ft2, 0.0f);
                    m3[k] = fmaxf(m3[k] + fb3 - ft3, 0.0f);

                    fb0 = ft0; fb1 = ft1; fb2 = ft2; fb3 = ft3;
                    q0_m2 = q0_m1; q0_m1 = q0_c;
                    n0_m2 = n0_m1; n0_m1 = n0_c;
                    q1_m2 = q1_m1; q1_m1 = q1_c;
                    n1_m2 = n1_m1; n1_m1 = n1_c;
                }
            }
        } else if (cfl_z_max > 11.2f) {
            // Extreme CFL fallback: unconditionally stable split implicit upward + downward mass sweep
            float fup0 = 0.0f, fup1 = 0.0f, fup2 = 0.0f, fup3 = 0.0f;
            for (int k = 0; k < NZ; ++k) {
                float dz_k = mp2m_dz_at(z3d_w, k, col_2d);
                float w_up_top = (k < NZ - 1) ? fmaxf(w_face[k + 1], 0.0f) : 0.0f;
                float ak = (w_up_top > 1.0e-4f) ? ((w_up_top * dt) / dz_k) : 0.0f;
                float inv_d = 1.0f / (1.0f + ak);
                m0[k] = (m0[k] + fup0) * inv_d; fup0 = ak * m0[k];
                m1[k] = (m1[k] + fup1) * inv_d; fup1 = ak * m1[k];
                m2[k] = (m2[k] + fup2) * inv_d; fup2 = ak * m2[k];
                m3[k] = (m3[k] + fup3) * inv_d; fup3 = ak * m3[k];
            }
            float fdn0 = 0.0f, fdn1 = 0.0f, fdn2 = 0.0f, fdn3 = 0.0f;
            for (int k = NZ - 1; k >= 0; --k) {
                float dz_k = mp2m_dz_at(z3d_w, k, col_2d);
                float w_dn_bot = (k > 0) ? fmaxf(-w_face[k], 0.0f) : 0.0f;
                float bk = (w_dn_bot > 1.0e-4f) ? ((w_dn_bot * dt) / dz_k) : 0.0f;
                float inv_d = 1.0f / (1.0f + bk);
                m0[k] = (m0[k] + fdn0) * inv_d; fdn0 = bk * m0[k];
                m1[k] = (m1[k] + fdn1) * inv_d; fdn1 = bk * m1[k];
                m2[k] = (m2[k] + fdn2) * inv_d; fdn2 = bk * m2[k];
                m3[k] = (m3[k] + fdn3) * inv_d; fdn3 = bk * m3[k];
            }
        }
    }

    // Store final mixing ratios M_k / (rho_k * dz_k)
    for (int k = 0; k < NZ; ++k) {
        float inv_rdz = 1.0f / fmaxf(rdz_col[k], 1.0e-5f);
        int idx = k * TOTAL_2D + col_2d;
        st_hydro(f0_out, idx, fminf(fmaxf(m0[k] * inv_rdz, 0.0f), cap0));
        st_hydro(f1_out, idx, fminf(fmaxf(m1[k] * inv_rdz, 0.0f), cap1));
        st_hydro(f2_out, idx, fminf(fmaxf(m2[k] * inv_rdz, 0.0f), cap2));
        st_hydro(f3_out, idx, fminf(fmaxf(m3[k] * inv_rdz, 0.0f), cap3));
    }
}

__global__ void kernel_microphysics_2m_clamp_all(
    hydro_t* __restrict__ qc, hydro_t* __restrict__ qr, hydro_t* __restrict__ qi,
    hydro_t* __restrict__ qs, hydro_t* __restrict__ qg, hydro_t* __restrict__ qh,
    hydro_t* __restrict__ nc, hydro_t* __restrict__ nr, hydro_t* __restrict__ ni,
    hydro_t* __restrict__ ns, hydro_t* __restrict__ ng, hydro_t* __restrict__ nh
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;
    int col_2d = tj * NX_STRIDE + ti;
    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float qc_v = ld_hydro(qc, idx), nc_v = ld_hydro(nc, idx); clamp_2m_species(qc_v, nc_v, M_C_MIN, M_C_MAX); st_hydro(qc, idx, qc_v); st_hydro(nc, idx, nc_v);
        float qr_v = ld_hydro(qr, idx), nr_v = ld_hydro(nr, idx); clamp_2m_species(qr_v, nr_v, M_R_MIN, M_R_MAX); st_hydro(qr, idx, qr_v); st_hydro(nr, idx, nr_v);
        float qi_v = ld_hydro(qi, idx), ni_v = ld_hydro(ni, idx); clamp_2m_species(qi_v, ni_v, M_I_MIN, M_I_MAX); st_hydro(qi, idx, qi_v); st_hydro(ni, idx, ni_v);
        float qs_v = ld_hydro(qs, idx), ns_v = ld_hydro(ns, idx); clamp_2m_species(qs_v, ns_v, M_S_MIN, M_S_MAX); st_hydro(qs, idx, qs_v); st_hydro(ns, idx, ns_v);
        float qg_v = ld_hydro(qg, idx), ng_v = ld_hydro(ng, idx); clamp_2m_species(qg_v, ng_v, M_G_MIN, M_G_MAX); st_hydro(qg, idx, qg_v); st_hydro(ng, idx, ng_v);
        float qh_v = ld_hydro(qh, idx), nh_v = ld_hydro(nh, idx); clamp_2m_species(qh_v, nh_v, M_H_MIN, M_H_MAX); st_hydro(qh, idx, qh_v); st_hydro(nh, idx, nh_v);
    }
}

// ==============================================================================
// KERNEL 4: DAVIES LBC SPONGE RELAXATION & 2M REFLECTIVITY REFRESH
// ==============================================================================
__device__ inline void mp2m_lbc_seed_numbers(
    float qc_l, float qr_l, float qi_l, float qs_l, float qg_l, float qh_l,
    float p, float rho, float t_k, float fland,
    float& nc_l, float& nr_l, float& ni_l, float& ns_l, float& ng_l, float& nh_l
) {
    float rho_safe = fmaxf(rho, 0.1f);

    // 1. Cloud droplets: Twomey CCN continental/maritime scaling (matches k_sources & _seed_number_concentrations)
    if (qc_l > Q_MIN_2M) {
        float n_ccn_sfc = 1.2e8f + 3.6e8f * fland;
        float p_alt = fmaxf(powf(fminf(p / P_REF, 1.05f), 0.55f), 0.22f);
        float nc_tw = (0.5f * n_ccn_sfc * p_alt) / rho_safe;
        nc_l = fminf(fmaxf(nc_tw, qc_l / M_C_MAX), fminf(qc_l / M_C_MIN, N_HYD_MAX_2M));
    } else {
        nc_l = 0.0f;
    }

    // 2. Rain: Marshall-Palmer N0r = 8e6 m^-4 -> matches 2M equilibrium Z within ~1 dB (no fixed-0.8mm +11 dB bias!)
    if (qr_l > Q_MIN_2M) {
        constexpr float N0R_POW075 = 150424.14f; // (8.0e6)^0.75
        float nr_mp = (N0R_POW075 / rho_safe) * powf((rho_safe * qr_l) / (6.0f * C_RAIN), 0.25f);
        nr_l = fminf(fmaxf(nr_mp, qr_l / M_R_MAX), fminf(qr_l / M_R_MIN, 1.0e7f));
    } else {
        nr_l = 0.0f;
    }

    // 3. Cloud ice: Cooper (1986) capped at 2.2e5/rho (matches k_sources 2.0-2.5e5 cap!) + 120 um max seed diameter
    if (qi_l > Q_MIN_2M) {
        constexpr float M_I_SEED_MAX = C_ICE * 120.0e-6f * 120.0e-6f * 120.0e-6f;
        float ni_coop = fminf(5.0f * expf(0.304f * fmaxf(T_FREEZE_2M - t_k, 0.0f)), 2.2e5f) / rho_safe;
        ni_l = fminf(fmaxf(ni_coop, qi_l / M_I_SEED_MAX), fminf(qi_l / M_I_MIN, N_HYD_MAX_2M));
    } else {
        ni_l = 0.0f;
    }

    // 4. Snow: Field (2005) / Thompson (2008) T-dependent N0s(T) = min(2e6 * exp(0.12*(273.15-T)), 2e8) m^-4
    // Eliminates the +21 dB fake radar echoes caused by fixed 1.8 mm snow seeding on light cold cirrus/snow!
    if (qs_l > Q_MIN_2M) {
        float n0_s = fminf(2.0e6f * expf(0.12f * fmaxf(T_FREEZE_2M - t_k, 0.0f)), 2.0e8f);
        float ns_ft = (powf(n0_s, 0.75f) / rho_safe) * powf((rho_safe * qs_l) / (6.0f * C_SNOW), 0.25f);
        ns_l = fminf(fmaxf(ns_ft, qs_l / M_S_MAX), fminf(qs_l / M_S_MIN, 1.0e7f));
    } else {
        ns_l = 0.0f;
    }

    // 5. Graupel: N0g = 4e6 m^-4
    if (qg_l > Q_MIN_2M) {
        constexpr float N0G_POW075 = 89442.72f; // (4.0e6)^0.75
        float ng_mp = (N0G_POW075 / rho_safe) * powf((rho_safe * qg_l) / (6.0f * C_GRAUP), 0.25f);
        ng_l = fminf(fmaxf(ng_mp, qg_l / M_G_MAX), fminf(qg_l / M_G_MIN, 1.0e6f));
    } else {
        ng_l = 0.0f;
    }

    // 6. Hail: N0h = 4e4 m^-4 (Cheng-English / Milbrandt-Yau convective hail intercept)
    if (qh_l > Q_MIN_2M) {
        constexpr float N0H_POW075 = 2828.427f; // (4.0e4)^0.75
        float nh_mp = (N0H_POW075 / rho_safe) * powf((rho_safe * qh_l) / (6.0f * C_HAIL), 0.25f);
        nh_l = fminf(fmaxf(nh_mp, qh_l / M_H_MAX), fminf(qh_l / M_H_MIN, 1.0e5f));
    } else {
        nh_l = 0.0f;
    }
}

__global__ void kernel_microphysics_2m_sponge(
    hydro_t* __restrict__ qc, hydro_t* __restrict__ qr, hydro_t* __restrict__ qi,
    hydro_t* __restrict__ qs, hydro_t* __restrict__ qg, hydro_t* __restrict__ qh,
    hydro_t* __restrict__ nc, hydro_t* __restrict__ nr, hydro_t* __restrict__ ni,
    hydro_t* __restrict__ ns, hydro_t* __restrict__ ng, hydro_t* __restrict__ nh,
    const float* __restrict__ theta,
    const float* __restrict__ qv,
    const float* __restrict__ p_base,
    const float* __restrict__ p_prime,
    const float* __restrict__ fr_land,
    const float* __restrict__ bdy_weights,
    const int*   __restrict__ rim_lut,
    int   n_rim,
    int   has_hydro_lbc,
    const float* __restrict__ qc_rim_lbc,
    const float* __restrict__ qr_rim_lbc,
    const float* __restrict__ qi_rim_lbc,
    const float* __restrict__ qs_rim_lbc,
    const float* __restrict__ qg_rim_lbc,
    const float* __restrict__ qh_rim_lbc,
    float dt_step,
    float* __restrict__ dbz_out,
    float* __restrict__ dbz_comp_out,
    float* __restrict__ rainnc,
    float* __restrict__ snownc,
    float* __restrict__ graupelnc,
    float* __restrict__ hailnc,
    float* __restrict__ fzrainnc,
    float* __restrict__ hail_maxk1,
    float* __restrict__ hail_max2d,
    float* __restrict__ rain_rate_out
) {
    int ti = blockDim.x * blockIdx.x + threadIdx.x;
    int tj = blockDim.y * blockIdx.y + threadIdx.y;
    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    int col_2d = tj * NX_STRIDE + ti;
    int i = ti - HALO;
    int j = tj - HALO;
    bool in_phys = (i >= 0 && i < NX && j >= 0 && j < NY);
    int rim_id = (has_hydro_lbc != 0 && rim_lut != nullptr) ? rim_lut[col_2d] : -1;
    bool use_hydro_lbc = (has_hydro_lbc != 0 && rim_id >= 0 && rim_id < n_rim);
    float fland = (fr_land != nullptr) ? fminf(fmaxf(fr_land[col_2d], 0.0f), 1.0f) : 0.85f;

    if (!in_phys) {
        for (int k = 0; k < NZ; ++k) {
            int idx = k * TOTAL_2D + col_2d;
            if (use_hydro_lbc) {
                int r_idx = k * n_rim + rim_id;
                float qc_v = fmaxf(qc_rim_lbc[r_idx], 0.0f);
                float qr_v = fmaxf(qr_rim_lbc[r_idx], 0.0f);
                float qi_v = fmaxf(qi_rim_lbc[r_idx], 0.0f);
                float qs_v = fmaxf(qs_rim_lbc[r_idx], 0.0f);
                float qg_v = fmaxf(qg_rim_lbc[r_idx], 0.0f);
                float qh_v = (qh_rim_lbc != nullptr) ? fmaxf(qh_rim_lbc[r_idx], 0.0f) : 0.0f;
                float p = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
                float t_k = fmaxf(theta[idx], 150.0f) * powf(p / P_REF, KAPPA);
                float rho = p / (RD * t_k * (1.0f + 0.608f * fmaxf(qv[idx], 0.0f)));
                float nc_v, nr_v, ni_v, ns_v, ng_v, nh_v;
                mp2m_lbc_seed_numbers(qc_v, qr_v, qi_v, qs_v, qg_v, qh_v, p, rho, t_k, fland, nc_v, nr_v, ni_v, ns_v, ng_v, nh_v);
                clamp_all_2m(qc_v, nc_v, qr_v, nr_v, qi_v, ni_v, qs_v, ns_v, qg_v, ng_v, qh_v, nh_v);
                st_hydro(qc, idx, qc_v); st_hydro(nc, idx, nc_v);
                st_hydro(qr, idx, qr_v); st_hydro(nr, idx, nr_v);
                st_hydro(qi, idx, qi_v); st_hydro(ni, idx, ni_v);
                st_hydro(qs, idx, qs_v); st_hydro(ns, idx, ns_v);
                st_hydro(qg, idx, qg_v); st_hydro(ng, idx, ng_v);
                st_hydro(qh, idx, qh_v); st_hydro(nh, idx, nh_v);
            } else {
                st_hydro(qc, idx, 0.0f); st_hydro(qr, idx, 0.0f); st_hydro(qi, idx, 0.0f);
                st_hydro(qs, idx, 0.0f); st_hydro(qg, idx, 0.0f); st_hydro(qh, idx, 0.0f);
                st_hydro(nc, idx, 0.0f); st_hydro(nr, idx, 0.0f); st_hydro(ni, idx, 0.0f);
                st_hydro(ns, idx, 0.0f); st_hydro(ng, idx, 0.0f); st_hydro(nh, idx, 0.0f);
            }
            dbz_out[idx] = -30.0f;
        }
        dbz_comp_out[col_2d]  = -30.0f;
        rain_rate_out[col_2d] = 0.0f;
        rainnc[col_2d] = snownc[col_2d] = graupelnc[col_2d] = hailnc[col_2d] = 0.0f;
        if (fzrainnc != nullptr) fzrainnc[col_2d] = 0.0f;
        if (hail_maxk1 != nullptr) hail_maxk1[col_2d] = 0.0f;
        if (hail_max2d != nullptr) hail_max2d[col_2d] = 0.0f;
        return;
    }

    float bdy = bdy_weights[j * NX + i];
    if (bdy <= 1.0e-6f) return;

    // Smooth scale-aware Davies relaxation timescale toward parent nest hydrometeors:
    // 120 s mesoscale (>= 1 km) -> 60 s true resolved LES (<= 200 m).
#if defined(CZNM_DX_M)
    const float f_les_bdy = fminf(fmaxf((1000.0f - (float)CZNM_DX_M) / 800.0f, 0.0f), 1.0f);
#else
    const float f_les_bdy = 0.0f;
#endif
    const float TAU_HYD_BDY = 120.0f - 60.0f * f_les_bdy;
    float w_rel = (bdy >= 0.999f) ? 1.0f : (1.0f - expf(-bdy * fmaxf(dt_step, 0.25f) / TAU_HYD_BDY));
    // Legacy clear-sky sponge also uses timestep-invariant exponential damping (1 - w_rel)!
    float scale = 1.0f - w_rel;
    float max_dbz = -30.0f;

    for (int k = 0; k < NZ; ++k) {
        int idx = k * TOTAL_2D + col_2d;
        float p = fmaxf(p_base[idx] + p_prime[idx], 1000.0f);
        float t_k = fmaxf(theta[idx], 150.0f) * powf(p / P_REF, KAPPA);
        float rho = p / (RD * t_k * (1.0f + 0.608f * fmaxf(qv[idx], 0.0f)));

        float qc_v, nc_v, qr_v, nr_v, qi_v, ni_v, qs_v, ns_v, qg_v, ng_v, qh_v, nh_v;
        if (use_hydro_lbc) {
            int r_idx = k * n_rim + rim_id;
            float qc_l = fmaxf(qc_rim_lbc[r_idx], 0.0f);
            float qr_l = fmaxf(qr_rim_lbc[r_idx], 0.0f);
            float qi_l = fmaxf(qi_rim_lbc[r_idx], 0.0f);
            float qs_l = fmaxf(qs_rim_lbc[r_idx], 0.0f);
            float qg_l = fmaxf(qg_rim_lbc[r_idx], 0.0f);
            float qh_l = (qh_rim_lbc != nullptr) ? fmaxf(qh_rim_lbc[r_idx], 0.0f) : 0.0f;
            float nc_l, nr_l, ni_l, ns_l, ng_l, nh_l;
            mp2m_lbc_seed_numbers(qc_l, qr_l, qi_l, qs_l, qg_l, qh_l, p, rho, t_k, fland, nc_l, nr_l, ni_l, ns_l, ng_l, nh_l);

            float omw = 1.0f - w_rel;
            qc_v = omw * ld_hydro(qc, idx) + w_rel * qc_l;  nc_v = omw * ld_hydro(nc, idx) + w_rel * nc_l;
            qr_v = omw * ld_hydro(qr, idx) + w_rel * qr_l;  nr_v = omw * ld_hydro(nr, idx) + w_rel * nr_l;
            qi_v = omw * ld_hydro(qi, idx) + w_rel * qi_l;  ni_v = omw * ld_hydro(ni, idx) + w_rel * ni_l;
            qs_v = omw * ld_hydro(qs, idx) + w_rel * qs_l;  ns_v = omw * ld_hydro(ns, idx) + w_rel * ns_l;
            qg_v = omw * ld_hydro(qg, idx) + w_rel * qg_l;  ng_v = omw * ld_hydro(ng, idx) + w_rel * ng_l;
            qh_v = omw * ld_hydro(qh, idx) + w_rel * qh_l;  nh_v = omw * ld_hydro(nh, idx) + w_rel * nh_l;
        } else {
            // Legacy clear-sky boundary damping (ICON-EU / no parent hydrometeor LBCs)
            qc_v = ld_hydro(qc, idx) * scale; nc_v = ld_hydro(nc, idx) * scale;
            qr_v = ld_hydro(qr, idx) * scale; nr_v = ld_hydro(nr, idx) * scale;
            qi_v = ld_hydro(qi, idx) * scale; ni_v = ld_hydro(ni, idx) * scale;
            qs_v = ld_hydro(qs, idx) * scale; ns_v = ld_hydro(ns, idx) * scale;
            qg_v = ld_hydro(qg, idx) * scale; ng_v = ld_hydro(ng, idx) * scale;
            qh_v = ld_hydro(qh, idx) * scale; nh_v = ld_hydro(nh, idx) * scale;
        }

        clamp_all_2m(qc_v, nc_v, qr_v, nr_v, qi_v, ni_v, qs_v, ns_v, qg_v, ng_v, qh_v, nh_v);

        st_hydro(qc, idx, qc_v); st_hydro(nc, idx, nc_v);
        st_hydro(qr, idx, qr_v); st_hydro(nr, idx, nr_v);
        st_hydro(qi, idx, qi_v); st_hydro(ni, idx, ni_v);
        st_hydro(qs, idx, qs_v); st_hydro(ns, idx, ns_v);
        st_hydro(qg, idx, qg_v); st_hydro(ng, idx, ng_v);
        st_hydro(qh, idx, qh_v); st_hydro(nh, idx, nh_v);

        float dbz_k = calc_2m_dbz(
            qc_v, nc_v, qr_v, nr_v, qi_v, ni_v,
            qs_v, ns_v, qg_v, ng_v, qh_v, nh_v, rho, t_k
        );
        dbz_out[idx] = dbz_k;
        max_dbz = fmaxf(max_dbz, dbz_k);
    }

    dbz_comp_out[col_2d] = max_dbz;
    if (!use_hydro_lbc && bdy >= 0.99f) {
        rain_rate_out[col_2d] = 0.0f;
        rainnc[col_2d] = snownc[col_2d] = graupelnc[col_2d] = hailnc[col_2d] = 0.0f;
        if (fzrainnc != nullptr) fzrainnc[col_2d] = 0.0f;
        if (hail_maxk1 != nullptr) hail_maxk1[col_2d] = 0.0f;
        if (hail_max2d != nullptr) hail_max2d[col_2d] = 0.0f;
    }
}

} // extern "C"
