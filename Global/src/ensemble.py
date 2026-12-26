"""
src/ensemble.py - GPU-Native Ensemble Perturbation & Stochastic Physics (SPPT) for CZ-NM
Provides seam-free spherical initial-condition perturbations and SPPT tendency perturbations
using CuPy/Python only (zero modifications to CUDA .cu kernels).

Key components:
  1. SphereRandomField: Smooth C^infty isotropic Gaussian random fields on the unit sphere S^2,
     supporting both scalar patterns and exact non-divergent spherical-curl wind fields
     projected onto C160 cubed-sphere covariant components (u_alpha, u_beta).
  2. apply_ic_perturbations: Perturbs atmospheric state (theta, qv, ua, ub), seasonal land
     soil moisture (smoist), and open-ocean SST (tsurf) with vertical tapering to zero in
     the upper stratosphere/sponge.
  3. SPPTPerturber: Fast GPU Ornstein-Uhlenbeck (AR1) Stochastically Perturbed Parameterization
     Tendencies (SPPT) applied in-place after the column physics suite.
"""

import numpy as np
import cupy as cp

from src.common_const import (
    N_CUBE, HALO, N_STRIDE, TOTAL_2D, NZ,
    PI, R_EARTH, RD, CP, KAPPA, P_REF
)


def _compute_cube_sphere_geometry():
    """
    Computes exact unit-sphere Cartesian coordinates (cx, cy, cz), local gnomonic
    coordinates (X, Y), panel IDs, and analytical metric tensor components for all
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE grid points (including halos).
    Matches src/grid_halo.cu identically.
    """
    d_angle = (0.5 * np.pi) / N_CUBE
    p_id = np.repeat(np.arange(6, dtype=np.int32), N_STRIDE * N_STRIDE)
    ij = np.tile(np.arange(N_STRIDE * N_STRIDE, dtype=np.int32), 6)
    i_idx = (ij % N_STRIDE) - HALO
    j_idx = (ij // N_STRIDE) - HALO

    alpha = -0.25 * np.pi + (i_idx + 0.5) * d_angle
    beta  = -0.25 * np.pi + (j_idx + 0.5) * d_angle

    X = np.tan(alpha).astype(np.float64)
    Y = np.tan(beta).astype(np.float64)
    r2 = 1.0 + X * X + Y * Y
    inv_r = 1.0 / np.sqrt(r2)

    cx = np.empty(TOTAL_2D, dtype=np.float64)
    cy = np.empty(TOTAL_2D, dtype=np.float64)
    cz = np.empty(TOTAL_2D, dtype=np.float64)

    for p in range(6):
        m = (p_id == p)
        if p == 0:
            cx[m] = inv_r[m];        cy[m] = X[m] * inv_r[m];  cz[m] = Y[m] * inv_r[m]
        elif p == 1:
            cx[m] = -X[m] * inv_r[m]; cy[m] = inv_r[m];        cz[m] = Y[m] * inv_r[m]
        elif p == 2:
            cx[m] = -inv_r[m];       cy[m] = -X[m] * inv_r[m]; cz[m] = Y[m] * inv_r[m]
        elif p == 3:
            cx[m] = X[m] * inv_r[m]; cy[m] = -inv_r[m];        cz[m] = Y[m] * inv_r[m]
        elif p == 4:
            cx[m] = -Y[m] * inv_r[m]; cy[m] = X[m] * inv_r[m]; cz[m] = inv_r[m]
        elif p == 5:
            cx[m] = Y[m] * inv_r[m];  cy[m] = X[m] * inv_r[m]; cz[m] = -inv_r[m]

    ox = 1.0 + X * X
    oy = 1.0 + Y * Y
    R2 = R_EARTH * R_EARTH
    r4 = r2 * r2
    g11 = (R2 * (ox * ox) * oy) / r4
    g22 = (R2 * ox * (oy * oy)) / r4
    g12 = -(R2 * ox * oy * X * Y) / r4

    return {
        "p_id": p_id, "X": X, "Y": Y, "ox": ox, "oy": oy,
        "cx": cx, "cy": cy, "cz": cz,
        "g11": g11, "g22": g22, "g12": g12,
    }


def cartesian_vel_to_covariant(vx, vy, vz, geom):
    """
    Projects 3D Cartesian sphere-tangent wind (vx, vy, vz) in m/s directly onto
    cubed-sphere covariant wind components (ua, ub) across all 6 panels.
    Avoids any polar singularity.
    """
    dcx = vx / R_EARTH
    dcy = vy / R_EARTH
    dcz = vz / R_EARTH

    p_id = geom["p_id"]
    X, Y = geom["X"], geom["Y"]
    cx, cy, cz = geom["cx"], geom["cy"], geom["cz"]

    dX = np.empty_like(vx)
    dY = np.empty_like(vy)

    for p in range(6):
        m = (p_id == p)
        if p == 0:
            dX[m] = (dcy[m] - X[m] * dcx[m]) / cx[m]
            dY[m] = (dcz[m] - Y[m] * dcx[m]) / cx[m]
        elif p == 1:
            dX[m] = (-dcx[m] - X[m] * dcy[m]) / cy[m]
            dY[m] = (dcz[m] - Y[m] * dcy[m]) / cy[m]
        elif p == 2:
            dX[m] = (dcy[m] - X[m] * dcx[m]) / cx[m]
            dY[m] = (-dcz[m] - Y[m] * dcx[m]) / cx[m]
        elif p == 3:
            dX[m] = (-dcx[m] - X[m] * dcy[m]) / cy[m]
            dY[m] = (-dcz[m] - Y[m] * dcy[m]) / cy[m]
        elif p == 4:
            dX[m] = (dcy[m] - X[m] * dcz[m]) / cz[m]
            dY[m] = (-dcx[m] - Y[m] * dcz[m]) / cz[m]
        elif p == 5:
            dX[m] = (-dcy[m] - X[m] * dcz[m]) / cz[m]
            dY[m] = (-dcx[m] - Y[m] * dcz[m]) / cz[m]

    u_cnt = dX / geom["ox"]
    v_cnt = dY / geom["oy"]

    ua = (geom["g11"] * u_cnt + geom["g12"] * v_cnt).astype(np.float32)
    ub = (geom["g12"] * u_cnt + geom["g22"] * v_cnt).astype(np.float32)
    return ua, ub


class SphereRandomField:
    """
    Smooth isotropic Gaussian random field on the unit sphere S^2:
        f(r) = sqrt(2 / M) * sum_{m=1..M} cos(k_m . r + phi_m)
    Evaluates seamlessly across all 6 cubed-sphere panels and both poles.
    """
    def __init__(self, n_modes=128, k_min=6.0, k_max=22.0, seed=42):
        self.n_modes = int(n_modes)
        self.rng = np.random.default_rng(seed)

        # Isotropic random directions on unit sphere
        dirs = self.rng.normal(size=(self.n_modes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        # Band-limited wavenumbers on unit sphere (2*pi*R_earth / k = wavelength)
        k_mags = self.rng.uniform(k_min, k_max, size=(self.n_modes, 1))
        self.k_vecs = (dirs * k_mags).astype(np.float64)
        self.phases = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.n_modes,)).astype(np.float64)

    def sample_scalar(self, geom, coeffs=None):
        """Returns 2D scalar field of shape (TOTAL_2D,) with approx mean 0, std 1."""
        r = np.vstack((geom["cx"], geom["cy"], geom["cz"]))  # (3, TOTAL_2D)
        arg = self.k_vecs @ r + self.phases[:, None]
        if coeffs is None:
            raw = np.sqrt(2.0 / self.n_modes) * np.sum(np.cos(arg), axis=0)
        else:
            raw = np.sqrt(2.0 / self.n_modes) * (coeffs @ np.cos(arg))
        raw -= np.mean(raw)
        std = float(np.std(raw))
        return (raw / max(std, 1.0e-6)).astype(np.float32)

    def sample_nondivergent_wind(self, geom, target_rms=1.0):
        """
        Generates a strictly non-divergent tangent velocity field v = r x grad_s(psi)
        on the sphere, normalized to RMS speed = target_rms (m/s), and projects it
        onto cubed-sphere covariant components (ua, ub).
        """
        r = np.vstack((geom["cx"], geom["cy"], geom["cz"]))  # (3, TOTAL_2D)
        arg = self.k_vecs @ r + self.phases[:, None]
        sin_arg = -np.sin(arg)  # (M, TOTAL_2D)

        # r x k_m for each mode: shape (M, 3, TOTAL_2D) -> accumulate directly
        cx, cy, cz = geom["cx"], geom["cy"], geom["cz"]
        vx = np.zeros(TOTAL_2D, dtype=np.float64)
        vy = np.zeros(TOTAL_2D, dtype=np.float64)
        vz = np.zeros(TOTAL_2D, dtype=np.float64)
        for m in range(self.n_modes):
            kx, ky, kz = self.k_vecs[m]
            w = sin_arg[m]
            vx += w * (cy * kz - cz * ky)
            vy += w * (cz * kx - cx * kz)
            vz += w * (cx * ky - cy * kx)

        spd = np.sqrt(vx * vx + vy * vy + vz * vz)
        rms = float(np.sqrt(np.mean(spd * spd)))
        scale = target_rms / max(rms, 1.0e-8)
        vx *= scale
        vy *= scale
        vz *= scale

        return cartesian_vel_to_covariant(vx, vy, vz, geom)


def _vertical_perturbation_modes(A_half_np, B_half_np):
    """
    Constructs 4 smooth orthogonal-like vertical structure functions across NZ layers,
    tapering smoothly to 0 in the upper sponge/stratosphere (p < 100 hPa).
    Returns array of shape (4, NZ) in float32.
    """
    p_mid = 0.5 * (A_half_np[:-1] + A_half_np[1:]) + 0.5 * (B_half_np[:-1] + B_half_np[1:]) * P_REF
    sigma = np.clip((p_mid - 10000.0) / (P_REF - 10000.0), 0.0, 1.0)
    # Smooth C^1 envelope: 0 for p <= 100 hPa, smoothly rising into troposphere
    env = np.where(p_mid > 10000.0, np.sin(0.5 * np.pi * sigma) ** 1.5, 0.0)

    m0 = env * 1.0                                      # Deep barotropic tropospheric mode
    m1 = env * np.cos(np.pi * sigma)                    # First baroclinic (surface vs upper trop)
    m2 = env * np.sin(2.0 * np.pi * sigma)              # Mid-tropospheric jet/front shear mode
    m3 = env * np.exp(-((1.0 - sigma) / 0.25) ** 2)     # Lower-tropospheric / PBL mode

    modes = np.stack([m0, m1, m2, m3], axis=0)
    # Normalize each mode to unit RMS over active tropospheric levels
    for idx in range(4):
        active = p_mid > 15000.0
        rms = float(np.sqrt(np.mean(modes[idx, active] ** 2)))
        if rms > 1e-6:
            modes[idx] /= rms
    return modes.astype(np.float32)


def apply_ic_perturbations(
    d_ps, d_theta, d_qv, d_ua, d_ub, d_tsurf, d_smoist,
    d_landmask, d_soil_type, d_ice_fraction,
    A_half_np, B_half_np,
    seed=42,
    ic_scale=1.0,
    t_std=0.6,
    u_std=1.2,
    q_rel=0.06,
    sst_std=0.25,
    sm_rel=0.06,
    perturb_ocean_sst=True,
    n_cube=None,
):
    """
    Applies smooth, balanced, seam-free initial condition perturbations in-place
    to GPU state arrays. Safe for CUDA Graphs (modifies existing buffers in-place).
    Intentionally scoped to C160 S2S ensembles (N_CUBE == 160).

    Returns dict of actual applied perturbation statistics (including d_sst_delta GPU
    array if slab ocean layers also need updating).
    """
    if ic_scale <= 0.0:
        return None
    if (n_cube is not None and int(n_cube) != N_CUBE) or d_ps.size != TOTAL_2D:
        raise ValueError(
            f"CZ-NM Ensemble IC perturbations are intentionally C{N_CUBE} S2S-only "
            f"(got n_cube={n_cube}, d_ps.size={d_ps.size}, expected TOTAL_2D={TOTAL_2D})."
        )

    rng = np.random.default_rng(int(seed))
    geom = _compute_cube_sphere_geometry()
    vmodes = _vertical_perturbation_modes(A_half_np, B_half_np)
    n_vmodes = vmodes.shape[0]

    # Synoptic-scale wavelengths (~900 - 3600 km -> k in [11, 44] / 2)
    # Using k in [6, 22] gives correlation length ~450-900 km
    dT_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    dq_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    dua_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    dub_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)

    # Vertical mode weights (favor barotropic + 1st baroclinic modes)
    w_vm = np.array([0.65, 0.55, 0.35, 0.35], dtype=np.float32)
    w_vm /= np.linalg.norm(w_vm)

    for vm in range(n_vmodes):
        s_t = int(rng.integers(0, 2**31 - 1))
        s_w = int(rng.integers(0, 2**31 - 1))
        s_q = int(rng.integers(0, 2**31 - 1))

        f_t = SphereRandomField(n_modes=96, k_min=6.0, k_max=22.0, seed=s_t).sample_scalar(geom)
        ua_m, ub_m = SphereRandomField(n_modes=96, k_min=6.0, k_max=22.0, seed=s_w).sample_nondivergent_wind(
            geom, target_rms=u_std * ic_scale
        )
        f_q = SphereRandomField(n_modes=96, k_min=7.0, k_max=24.0, seed=s_q).sample_scalar(geom)

        prof = vmodes[vm, :, None] * w_vm[vm]
        dT_3d  += (t_std * ic_scale) * prof * f_t[None, :]
        dq_3d  += (q_rel * ic_scale) * prof * f_q[None, :]
        dua_3d += prof * ua_m[None, :]
        dub_3d += prof * ub_m[None, :]

    # Convert temperature perturbation dT -> potential temperature perturbation dtheta = dT / exner
    ps_np = cp.asnumpy(d_ps)
    p_mid_3d = 0.5 * (A_half_np[:-1, None] + A_half_np[1:, None]) + 0.5 * (B_half_np[:-1, None] + B_half_np[1:, None]) * ps_np[None, :]
    exn_3d = (p_mid_3d / P_REF) ** KAPPA
    dth_3d_gpu = cp.asarray((dT_3d / exn_3d).reshape(-1), dtype=cp.float32)
    dq_fac_gpu = cp.exp(cp.clip(cp.asarray(dq_3d.reshape(-1), dtype=cp.float32), -0.35, 0.35))
    dua_3d_gpu = cp.asarray(dua_3d.reshape(-1), dtype=cp.float32)
    dub_3d_gpu = cp.asarray(dub_3d.reshape(-1), dtype=cp.float32)

    # In-place updates preserve GPU buffer addresses
    d_theta += dth_3d_gpu
    cp.maximum(d_theta, 100.0, out=d_theta)
    d_qv *= dq_fac_gpu
    cp.maximum(d_qv, 1.0e-7, out=d_qv)
    d_ua += dua_3d_gpu
    d_ub += dub_3d_gpu

    # S2S Slow Boundary Perturbations: Soil Moisture & Ocean SST
    if sm_rel > 0.0:
        s_sm = int(rng.integers(0, 2**31 - 1))
        f_sm = SphereRandomField(n_modes=96, k_min=6.0, k_max=20.0, seed=s_sm).sample_scalar(geom)
        d_sm_fac = cp.exp(cp.clip(cp.asarray((sm_rel * ic_scale) * f_sm, dtype=cp.float32), -0.25, 0.25))
        seasonal_land = (d_landmask > 0.5) & (d_landmask < 1.5) & (d_soil_type != 16)
        for k_sm in range(4):
            sl = d_smoist[k_sm * TOTAL_2D : (k_sm + 1) * TOTAL_2D]
            sl[:] = cp.where(seasonal_land & (sl > 0.005), cp.clip(sl * d_sm_fac, 0.02, 0.45), sl)

    d_sst_delta = None
    if perturb_ocean_sst and sst_std > 0.0:
        s_sst = int(rng.integers(0, 2**31 - 1))
        # Slightly larger spatial scale for SST anomalies (~700 - 2500 km)
        f_sst = SphereRandomField(n_modes=96, k_min=4.0, k_max=16.0, seed=s_sst).sample_scalar(geom)
        d_sst_raw = cp.asarray((sst_std * ic_scale) * np.clip(f_sst, -3.0, 3.0), dtype=cp.float32)
        open_ocn = (d_landmask < 0.5) & (d_ice_fraction < 0.15)
        d_sst_delta = cp.where(open_ocn, d_sst_raw, 0.0).astype(cp.float32)
        d_tsurf[:] = cp.where(open_ocn, cp.clip(d_tsurf + d_sst_delta, 271.35, 308.5), d_tsurf)

    del dth_3d_gpu, dq_fac_gpu, dua_3d_gpu, dub_3d_gpu

    return {
        "dT_rms": float(np.sqrt(np.mean(dT_3d ** 2))),
        "dT_max": float(np.max(np.abs(dT_3d))),
        "u_std_target": float(u_std * ic_scale),
        "sst_rms": float(cp.sqrt(cp.mean(d_sst_delta[d_landmask < 0.5] ** 2))) if d_sst_delta is not None else 0.0,
        "d_sst_delta": d_sst_delta,
    }


# In-place GPU kernel for SPPT tendency scaling:
#   X_new = X_pre + (1 + alpha_z[k] * xi_2d[idx2]) * (X_curr - X_pre)
_sppt_apply_kernel = cp.ElementwiseKernel(
    'float32 x_pre, raw float32 xi_2d, raw float32 alpha_z, int32 total_2d, float32 x_min',
    'float32 x_curr',
    '''
    int k = i / total_2d;
    int idx2 = i - k * total_2d;
    float tend = x_curr - x_pre;
    float mult = 1.0f + alpha_z[k] * xi_2d[idx2];
    float x_new = x_pre + mult * tend;
    x_curr = (x_new < x_min) ? x_min : x_new;
    ''',
    'sppt_apply_tendency_kernel'
)


class SPPTPerturber:
    """
    Stochastically Perturbed Parameterization Tendencies (SPPT) on GPU.
    Maintains a smooth, zero-mean, bounded Ornstein-Uhlenbeck (AR1) random pattern
    on the unit sphere S^2 and scales net column-physics tendencies in-place.
    """
    def __init__(
        self,
        A_half_np,
        B_half_np,
        sppt_std=0.25,
        tau_hours=12.0,
        lcorr_km=700.0,
        clamp_max=0.55,
        seed=42,
        n_cube=None,
    ):
        if n_cube is not None and int(n_cube) != N_CUBE:
            raise ValueError(
                f"CZ-NM SPPT stochastic physics is intentionally C{N_CUBE} S2S-only "
                f"(got n_cube={n_cube}). Disable --sppt_std for C256/C320 deterministic runs."
            )
        self.sppt_std = float(sppt_std)
        self.tau_sec = float(tau_hours) * 3600.0
        self.clamp_max = float(clamp_max)
        self.rng = np.random.default_rng(int(seed) + 100003)

        # Convert correlation length (km) to sphere wavenumber band
        # Dominant wavelength ~ 2*pi * L_corr -> k ~ R_earth_km / L_corr
        k_center = max(4.0, (R_EARTH / 1000.0) / max(float(lcorr_km), 150.0))
        k_min = 0.65 * k_center
        k_max = 1.65 * k_center
        self.n_modes = 96

        dirs = self.rng.normal(size=(self.n_modes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        k_mags = self.rng.uniform(k_min, k_max, size=(self.n_modes, 1))
        k_vecs = (dirs * k_mags).astype(np.float64)

        geom = _compute_cube_sphere_geometry()
        r = np.vstack((geom["cx"], geom["cy"], geom["cz"]))  # (3, TOTAL_2D)
        arg = k_vecs @ r  # (n_modes, TOTAL_2D)

        # Precompute spatial sine/cosine basis on GPU (2 x 96 x 165336 float32 ~ 121 MB total)
        scale = np.float32(np.sqrt(1.0 / self.n_modes))
        self.d_cos_kr = cp.asarray((scale * np.cos(arg)).astype(np.float32))
        self.d_sin_kr = cp.asarray((scale * np.sin(arg)).astype(np.float32))

        # OU coefficients (initialized at stationary N(0, 1) distribution)
        self.a_coeff = self.rng.normal(size=self.n_modes).astype(np.float32)
        self.b_coeff = self.rng.normal(size=self.n_modes).astype(np.float32)
        self.d_a_coeff = cp.asarray(self.a_coeff)
        self.d_b_coeff = cp.asarray(self.b_coeff)

        # Vertical taper alpha_z[k] matching ECMWF SPPT:
        #   - tapers smoothly near the ground (p > 930 hPa) to preserve surface layer balance
        #   - full 1.0 in free troposphere (930 hPa -> 120 hPa)
        #   - tapers smoothly to 0.0 in stratosphere (p < 100 hPa)
        p_mid = 0.5 * (A_half_np[:-1] + A_half_np[1:]) + 0.5 * (B_half_np[:-1] + B_half_np[1:]) * P_REF
        alpha_z = np.ones(NZ, dtype=np.float32)
        for k in range(NZ):
            pm = float(p_mid[k])
            if pm < 10000.0:
                alpha_z[k] = 0.0
            elif pm < 16000.0:
                alpha_z[k] = 0.5 * (1.0 - np.cos(np.pi * (pm - 10000.0) / 6000.0))
            elif pm > 93000.0:
                s = np.clip((P_REF - pm) / (P_REF - 93000.0), 0.0, 1.0)
                alpha_z[k] = 0.20 + 0.80 * (0.5 * (1.0 - np.cos(np.pi * s)))

        self.d_alpha_z = cp.asarray(alpha_z, dtype=cp.float32)
        self._total_2d_i32 = np.int32(TOTAL_2D)

        # Preallocated 2D/3D work buffers (address-stable, zero step allocations)
        self.d_xi_2d = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_xi_tmp = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_th_pre = cp.zeros(NZ * TOTAL_2D, dtype=cp.float32)
        self.d_qv_pre = cp.zeros(NZ * TOTAL_2D, dtype=cp.float32)
        self.d_ua_pre = cp.zeros(NZ * TOTAL_2D, dtype=cp.float32)
        self.d_ub_pre = cp.zeros(NZ * TOTAL_2D, dtype=cp.float32)

    def snapshot_pre_physics(self, d_theta, d_qv, d_ua, d_ub):
        """Copies prognostic atmospheric fields before the column physics suite runs."""
        cp.copyto(self.d_th_pre, d_theta)
        cp.copyto(self.d_qv_pre, d_qv)
        cp.copyto(self.d_ua_pre, d_ua)
        cp.copyto(self.d_ub_pre, d_ub)

    def step_and_apply(self, dt_phys, d_theta, d_qv, d_ua, d_ub):
        """
        Advances the AR(1) random pattern by dt_phys and scales net physics tendencies
        (X_after - X_pre) in-place across all 90 layers and 165,336 columns.
        """
        rho = np.float32(np.exp(-float(dt_phys) / self.tau_sec))
        sig_innov = np.float32(np.sqrt(max(0.0, 1.0 - float(rho) ** 2)))

        self.a_coeff = rho * self.a_coeff + sig_innov * self.rng.normal(size=self.n_modes).astype(np.float32)
        self.b_coeff = rho * self.b_coeff + sig_innov * self.rng.normal(size=self.n_modes).astype(np.float32)
        self.d_a_coeff.set(self.a_coeff)
        self.d_b_coeff.set(self.b_coeff)

        # Evaluate xi_2d = a . cos_kr + b . sin_kr on GPU (BLAS-free for CUDA & ROCm) and bound to [-clamp_max, +clamp_max]
        cp.sum(self.d_a_coeff[:, None] * self.d_cos_kr, axis=0, out=self.d_xi_2d)
        cp.sum(self.d_b_coeff[:, None] * self.d_sin_kr, axis=0, out=self.d_xi_tmp)
        self.d_xi_2d += self.d_xi_tmp
        cmax = np.float32(self.clamp_max)
        cp.divide(self.d_xi_2d, cmax / np.float32(self.sppt_std), out=self.d_xi_2d)
        cp.tanh(self.d_xi_2d, out=self.d_xi_2d)
        self.d_xi_2d *= cmax

        _sppt_apply_kernel(self.d_th_pre, self.d_xi_2d, self.d_alpha_z, self._total_2d_i32, np.float32(100.0), d_theta)
        _sppt_apply_kernel(self.d_qv_pre, self.d_xi_2d, self.d_alpha_z, self._total_2d_i32, np.float32(1.0e-7), d_qv)
        _sppt_apply_kernel(self.d_ua_pre, self.d_xi_2d, self.d_alpha_z, self._total_2d_i32, np.float32(-1.0e9), d_ua)
        _sppt_apply_kernel(self.d_ub_pre, self.d_xi_2d, self.d_alpha_z, self._total_2d_i32, np.float32(-1.0e9), d_ub)
