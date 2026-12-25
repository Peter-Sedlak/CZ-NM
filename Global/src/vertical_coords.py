"""
Vertical Coordinate Generation for CZ-NM: Hybrid sigma-pressure (Simmons & Burridge 1981)
Supports arbitrary vertical levels (default: 90 levels with p_top = 1 hPa = 100 Pa).
Provides smooth, monotonic stretching across boundary layer, free troposphere,
tropopause, and stratosphere up to the stratopause top.
"""
import numpy as np

def _p_to_z_usa76(p_pa, p0=101325.0):
    """US Standard Atmosphere 1976 pressure (Pa) -> geometric height (m) for smooth S2S dz(z) spacing."""
    rd, g0 = 287.04, 9.80665
    layers = (
        (0.0,     288.15, -0.0065),
        (11000.0, 216.65,  0.0),
        (20000.0, 216.65,  0.0010),
        (32000.0, 228.65,  0.0028),
        (47000.0, 270.65,  0.0),
        (51000.0, 270.65, -0.0028),
    )
    pb = [float(p0)]
    for i in range(len(layers) - 1):
        z0, t0, lr = layers[i]
        z1 = layers[i + 1][0]
        if lr == 0.0:
            pb.append(pb[-1] * np.exp(-g0 * (z1 - z0) / (rd * t0)))
        else:
            pb.append(pb[-1] * ((t0 + lr * (z1 - z0)) / t0) ** (-g0 / (rd * lr)))
    out = np.empty_like(p_pa, dtype=np.float64)
    for i in range(len(layers)):
        z0, t0, lr = layers[i]
        mask = (p_pa <= pb[i]) if i > 0 else np.ones_like(p_pa, dtype=bool)
        if i + 1 < len(layers):
            mask = mask & (p_pa > pb[i + 1])
        if np.any(mask):
            ratio = p_pa[mask] / pb[i]
            if lr == 0.0:
                out[mask] = z0 - (rd * t0 / g0) * np.log(ratio)
            else:
                out[mask] = z0 + (t0 / lr) * (ratio ** (-rd * lr / g0) - 1.0)
    return out


def generate_hybrid_coefficients(nz=90, p_top=100.0, p0=101325.0, p_trans=8000.0, profile="default"):
    """
    Generates A_{k+1/2} and B_{k+1/2} interface coefficients for k = 0 ... nz.
    p_{k+1/2} = A_{k+1/2} + B_{k+1/2} * p_s
    
    Parameters:
      nz: Number of full layers (interfaces = nz + 1, default: 90)
      p_top: Model top pressure in Pa (default: 100 Pa = 1 hPa)
      p0: Standard reference surface pressure in Pa (default: 101325 Pa)
      p_trans: Transition pressure in Pa below which B = 0 (pure isobaric stratosphere, default: 8000 Pa = 80 hPa)
      profile: "default" (C320/NWP standard, gamma=3.0) or "s2s" (C160 QBO/stratosphere-resolving L90:
               shifts ~13 layers from the C160 PBL/troposphere into 100-5 hPa -> ~550-600 m across 15-30 km)
      
    Returns:
      A_half: float32 array of shape (nz + 1,) in Pa
      B_half: float32 array of shape (nz + 1,) dimensionless (0 to 1)
    """
    ln_top = np.log(p_top)
    ln_p0 = np.log(p0)

    if str(profile).strip().lower() == "s2s":
        # Targeted S2S QBO/PV-resolving vertical profile (Option B):
        #   dz_0 ~ 40 m (z_mid ~ 20 m), ~12 layers < 1 km, ~380-460 m mid/upper trop,
        #   ~550-600 m across 15-30 km (100-5 hPa, ~32 layers vs 21 in default), ~1.5 km top sponge.
        x_max = ln_p0 - ln_top
        xf = np.linspace(0.0, x_max, 12000, dtype=np.float64)  # 0 = surface, x_max = p_top
        pf = p0 * np.exp(-xf)
        zf_km = _p_to_z_usa76(pf, p0=p0) / 1000.0
        w_pbl = 1.0 - np.exp(-((zf_km / 2.0) ** 1.25))
        dz_f = 40.0 + (420.0 - 40.0) * w_pbl
        w_qbo = 0.5 * (1.0 + np.tanh((zf_km - 11.0) / 3.5))
        dz_f = dz_f * (1.0 - w_qbo) + 620.0 * w_qbo
        w_spg = 0.5 * (1.0 + np.tanh((zf_km - 36.0) / 3.5))
        dz_f = dz_f * (1.0 - w_spg) + 1600.0 * w_spg
        dz_phys = np.diff(zf_km * 1000.0)
        cdf = np.concatenate(([0.0], np.cumsum(dz_phys / (0.5 * (dz_f[:-1] + dz_f[1:])))))
        cdf /= cdf[-1]
        p_bot2top = np.interp(np.linspace(0.0, 1.0, nz + 1, dtype=np.float64), cdf, pf)
        p_ref = p_bot2top[::-1].copy()  # 0 = top lid, nz = surface
        p_ref[0] = p_top
        p_ref[-1] = p0
    else:
        # Normalized vertical grid index s in [0, 1] (0 = top lid, 1 = surface)
        s = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
        # Smooth, concave stretching in log-pressure space:
        # dz is proportional to d(ln p)/ds, smoothly increasing from ~36 m at surface to ~1.7 km at top
        gamma = 3.0
        c = 0.055
        g = (1.0 - c) * (1.0 - (1.0 - s) ** gamma) + c * s
        p_ref = np.exp(ln_top + (ln_p0 - ln_top) * g)
    
    # Transition to hybrid terrain-following coordinates
    sigma = p_ref / p0
    sigma_trans = p_trans / p0
    
    # Smooth C^2 hybrid ramp: B(mu) = integral_0^mu sin^2(pi*min(t/d0, 1)/2) dt / (1 - d0/2)
    # Bounds max(dB/dsigma) <= 1.220 (vs 1.793 for sigma*sin^2), lowering ps_crit from 448.4 hPa
    # down to 182.7 hPa and eliminating the 18x mid-tropospheric layer collapse over Tibet/Everest
    # while keeping sea-level p_ref = A + B*p0 bit-identical and A >= 0 everywhere.
    d0 = 0.22
    norm_z = 1.0 - 0.5 * d0
    B = np.zeros(nz + 1, dtype=np.float64)
    for i in range(nz + 1):
        if sigma[i] > sigma_trans:
            mu = (sigma[i] - sigma_trans) / (1.0 - sigma_trans)
            if mu < d0:
                B[i] = (0.5 * mu - (d0 / (2.0 * np.pi)) * np.sin(np.pi * mu / d0)) / norm_z
            else:
                B[i] = (mu - 0.5 * d0) / norm_z
            
    A = p_ref - B * p0
    
    # Strict boundary conditions
    A[0] = p_top
    B[0] = 0.0
    A[-1] = 0.0
    B[-1] = 1.0
    
    return A.astype(np.float32), B.astype(np.float32)

if __name__ == "__main__":
    A, B = generate_hybrid_coefficients(90)
    print(f"Generated L90 Hybrid Coordinates: {len(A)} interfaces ({len(A)-1} layers)")
    print(f"Top interface 0:   A = {A[0]:.2f} Pa, B = {B[0]:.4f}")
    print(f"Stratopause:       A[5] = {A[5]:.2f} Pa, B[5] = {B[5]:.4f}")
    print(f"Transition level:  A[22] = {A[22]:.2f} Pa, B[22] = {B[22]:.4f}")
    print(f"Mid-Troposphere:   A[50] = {A[50]:.2f} Pa, B[50] = {B[50]:.4f}")
    print(f"Boundary Layer:    A[80] = {A[80]:.2f} Pa, B[80] = {B[80]:.4f}")
    print(f"Surface layer 90:  A[90] = {A[90]:.2f} Pa, B[90] = {B[90]:.4f}")
