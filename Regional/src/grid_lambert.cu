// src/grid_lambert.cu - CUDA Lambert Conformal Conic Projection and Metric Engine
#include "common.cuh"

extern "C" {

/**
 * Kernel: compute_lambert_metrics
 * Computes exact geographical coordinates, map scale factors, Coriolis parameter,
 * and grid convergence/rotation angles on the 2D Lambert conformal grid (Arakawa C-grid).
 */
__global__ void compute_lambert_metrics(
    float* __restrict__ lat_deg,      // [NY_STRIDE, NX_STRIDE] Mass latitude (deg N)
    float* __restrict__ lon_deg,      // [NY_STRIDE, NX_STRIDE] Mass longitude (deg E)
    float* __restrict__ msft,         // [NY_STRIDE, NX_STRIDE] Map scale factor at mass points
    float* __restrict__ msfu,         // [NY_STRIDE, NX_STRIDE] Map scale factor at U-staggered points
    float* __restrict__ msfv,         // [NY_STRIDE, NX_STRIDE] Map scale factor at V-staggered points
    float* __restrict__ f_coriolis,   // [NY_STRIDE, NX_STRIDE] Coriolis parameter f = 2*Omega*sin(lat)
    float* __restrict__ cosa,         // [NY_STRIDE, NX_STRIDE] cos(alpha) grid rotation
    float* __restrict__ sina,         // [NY_STRIDE, NX_STRIDE] sin(alpha) grid rotation
    float ref_lat_rad,
    float ref_lon_rad,
    float truelat1_rad,
    float truelat2_rad,
    float stand_lon_rad,
    float dx,
    float dy,
    float r_earth,
    float omega_val
) {
    // 2D grid index including halo
    int ti = blockDim.x * blockIdx.x + threadIdx.x; // 0 <= ti < NX_STRIDE
    int tj = blockDim.y * blockIdx.y + threadIdx.y; // 0 <= tj < NY_STRIDE

    if (ti >= NX_STRIDE || tj >= NY_STRIDE) return;

    // Relative to physical domain center (i_c, j_c)
    // Physical indices: i = ti - HALO (range: -HALO to NX - 1 + HALO)
    // Physical indices: j = tj - HALO (range: -HALO to NY - 1 + HALO)
    int i = ti - HALO;
    int j = tj - HALO;

    float ic = (float)(NX - 1) * 0.5f;
    float jc = (float)(NY - 1) * 0.5f;

    // Cone factor n and projection constant F (supports both Northern & Southern Hemispheres)
    float n_cone;
    if (fabsf(truelat1_rad - truelat2_rad) < 1.0e-7f) {
        n_cone = sinf(truelat1_rad);
    } else {
        n_cone = logf(cosf(truelat1_rad) / cosf(truelat2_rad)) /
                 logf(tanf(0.25f * PI + 0.5f * truelat2_rad) / tanf(0.25f * PI + 0.5f * truelat1_rad));
    }
    if (fabsf(n_cone) < 1.0e-4f) {
        n_cone = (n_cone >= 0.0f) ? 1.0e-4f : -1.0e-4f;
    }
    float sign_n = (n_cone >= 0.0f) ? 1.0f : -1.0f;

    float F_proj = (cosf(truelat1_rad) * powf(tanf(0.25f * PI + 0.5f * truelat1_rad), n_cone)) / n_cone;
    float rho0 = (r_earth * F_proj) / powf(tanf(0.25f * PI + 0.5f * ref_lat_rad), n_cone);

    // Exact Lambert Conformal Conic center offset when ref_lon != stand_lon (Snyder 1987):
    // Reduces bit-for-bit to (0, 0) whenever ref_lon == stand_lon, and removes the ~1 km shift in uk200m!
    float theta_ref = n_cone * (ref_lon_rad - stand_lon_rad);
    float x_ref = rho0 * sinf(theta_ref);
    float y_ref = rho0 * (1.0f - cosf(theta_ref));

    int out_idx = tj * NX_STRIDE + ti;

    // -------------------------------------------------------------------------
    // 1. MASS / SCALAR POINT METRICS (x, y)
    // -------------------------------------------------------------------------
    float x = x_ref + ((float)i - ic) * dx;
    float y = y_ref + ((float)j - jc) * dy;

    float rho_mag = sqrtf(x * x + (rho0 - y) * (rho0 - y));
    float rho_signed = sign_n * rho_mag;
    float theta_prime = atan2f(sign_n * x, sign_n * (rho0 - y));

    float lam_rad = stand_lon_rad + theta_prime / n_cone;
    float phi_rad = 2.0f * atanf(powf((r_earth * F_proj) / rho_signed, 1.0f / n_cone)) - 0.5f * PI;

    lat_deg[out_idx] = phi_rad * RAD2DEG;
    float lon_d = lam_rad * RAD2DEG;
    if (lon_d > 180.0f) lon_d -= 360.0f;
    if (lon_d < -180.0f) lon_d += 360.0f;
    lon_deg[out_idx] = lon_d;

    // Map scale factor: m = (|n| * |rho|) / (r_earth * cos(phi))
    float m_scalar = (fabsf(n_cone) * rho_mag) / (r_earth * cosf(phi_rad));
    msft[out_idx] = m_scalar;

    // Coriolis parameter: f = 2 * Omega * sin(phi)
    f_coriolis[out_idx] = 2.0f * omega_val * sinf(phi_rad);

    // Grid convergence / rotation angle alpha = n * (lam - stand_lon) = theta_prime
    float alpha = theta_prime;
    cosa[out_idx] = cosf(alpha);
    sina[out_idx] = sinf(alpha);

    // -------------------------------------------------------------------------
    // 2. STAGGERED U-VELOCITY POINT (offset by -0.5 dx in x)
    // -------------------------------------------------------------------------
    float x_u = x_ref + ((float)i - 0.5f - ic) * dx;
    float y_u = y;
    float rho_u_mag = sqrtf(x_u * x_u + (rho0 - y_u) * (rho0 - y_u));
    float phi_u = 2.0f * atanf(powf((r_earth * F_proj) / (sign_n * rho_u_mag), 1.0f / n_cone)) - 0.5f * PI;
    msfu[out_idx] = (fabsf(n_cone) * rho_u_mag) / (r_earth * cosf(phi_u));

    // -------------------------------------------------------------------------
    // 3. STAGGERED V-VELOCITY POINT (offset by -0.5 dy in y)
    // -------------------------------------------------------------------------
    float x_v = x;
    float y_v = y_ref + ((float)j - 0.5f - jc) * dy;
    float rho_v_mag = sqrtf(x_v * x_v + (rho0 - y_v) * (rho0 - y_v));
    float phi_v = 2.0f * atanf(powf((r_earth * F_proj) / (sign_n * rho_v_mag), 1.0f / n_cone)) - 0.5f * PI;
    msfv[out_idx] = (fabsf(n_cone) * rho_v_mag) / (r_earth * cosf(phi_v));
}

} // extern "C"
