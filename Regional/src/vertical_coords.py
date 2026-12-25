"""
CZ-NM Regional - Vertical Coordinate Engine
Hybrid Terrain-Following Eta Coordinate System (60 Levels / 59 Layers)
Sourced from operational WRF L60 configuration (p_top = 50.0 hPa)
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from src.domain_config import NZ, P_TOP, P_REF, GRAV, RD, CP

# 60 Interface levels (ZNW) from surface (1.0) to model top (0.0)
ETA_INTERFACES_60 = np.array([
    1.00000, 0.99752, 0.99469, 0.99147, 0.98779, 0.98361, 0.97886, 0.97348,
    0.96739, 0.96051, 0.95277, 0.94408, 0.93435, 0.92349, 0.91143, 0.89809,
    0.88340, 0.86731, 0.84977, 0.83079, 0.81036, 0.78852, 0.76534, 0.74091,
    0.71537, 0.68886, 0.66156, 0.63365, 0.60534, 0.57682, 0.54829, 0.51995,
    0.49189, 0.46416, 0.43683, 0.40993, 0.38352, 0.35766, 0.33238, 0.30775,
    0.28380, 0.26058, 0.23813, 0.21648, 0.19568, 0.17575, 0.15672, 0.13861,
    0.12143, 0.10520, 0.08993, 0.07561, 0.06224, 0.05012, 0.03928, 0.02958,
    0.02091, 0.01315, 0.00621, 0.00000
], dtype=np.float32)


# 70 Interface levels (ZNW) from surface (1.0) to model top (0.0) - exp70 profile
# Shared across eu12km, ce3km, and les400m (UK-400m): dz_0 = 15.0 m (z_mid = 7.5 m),
# 18 layers < 1 km, 24 layers < 2 km, smooth stretch 1.145x -> 1.009x up to 50 hPa (20.49 km).
ETA_INTERFACES_70 = np.array([
    1.000000, 0.998129, 0.995988, 0.993551, 0.990760, 0.987592, 0.983975,
    0.979877, 0.975217, 0.969939, 0.963992, 0.957276, 0.949720, 0.941269,
    0.931810, 0.921300, 0.909638, 0.896779, 0.882642, 0.867209, 0.850439,
    0.832321, 0.812879, 0.792143, 0.770175, 0.747061, 0.722925, 0.697882,
    0.672086, 0.645686, 0.618855, 0.591749, 0.564547, 0.537384, 0.510422,
    0.483779, 0.457576, 0.431913, 0.406871, 0.382522, 0.358930, 0.336123,
    0.314154, 0.293011, 0.272684, 0.253161, 0.234430, 0.216479, 0.199294,
    0.182861, 0.167262, 0.152566, 0.138730, 0.125711, 0.113469, 0.101965,
    0.091163, 0.081026, 0.071519, 0.062609, 0.054266, 0.046457, 0.039154,
    0.032329, 0.025955, 0.020007, 0.014460, 0.009292, 0.004478, 0.000000,
], dtype=np.float32)


def generate_eta_interfaces(nz=NZ, p_top=P_TOP, p_ref=P_REF):
    """Returns strictly monotonic hybrid-eta interfaces (1.0 -> 0.0) for any NZ."""
    nz = int(nz)
    if nz == len(ETA_INTERFACES_60):
        return ETA_INTERFACES_60.copy()
    if nz == len(ETA_INTERFACES_70):
        return ETA_INTERFACES_70.copy()
    # Smooth log-pressure stretching pinned to exact 15.0 m first layer (7.5 m midpoint)
    # up to p_top = 50 hPa (~20.5 km) for custom non-60/70 NZ configurations.
    s = np.linspace(0.0, 1.0, nz, dtype=np.float64)
    p_exp = 2.05
    t0, gamma = 288.15, 0.0065
    p_15 = float(p_ref) * ((t0 - gamma * 15.0) / t0) ** (GRAV / (RD * gamma))
    g1_target = np.log(p_15 / float(p_ref)) / np.log(float(p_top) / float(p_ref))
    a = (g1_target - (s[1] ** p_exp)) / (s[1] - (s[1] ** p_exp))
    g = a * s + (1.0 - a) * (s ** p_exp)
    p_prof = np.exp(np.log(float(p_ref)) + (np.log(float(p_top)) - np.log(float(p_ref))) * g)
    eta = np.clip((p_prof - float(p_top)) / (float(p_ref) - float(p_top)), 0.0, 1.0)
    eta[0] = 1.0
    eta[-1] = 0.0
    return eta.astype(np.float32)


ETA_INTERFACES = generate_eta_interfaces(NZ)

class VerticalCoordinate:
    def __init__(self, p_top=P_TOP, p_sfc_ref=P_REF, nz=NZ):
        self.p_top = float(p_top)
        self.p_sfc_ref = float(p_sfc_ref)
        self.p_diff_ref = self.p_sfc_ref - self.p_top
        
        # Interface eta values (NZ values)
        self.znw = generate_eta_interfaces(nz)
        self.nz_interfaces = len(self.znw)
        self.nz_layers = self.nz_interfaces - 1 # 59 layers
        
        # Layer thickness d_eta (59 values)
        # In eta coordinates, surface is eta=1.0 and top is eta=0.0
        # Positive d_eta is znw[k] - znw[k+1]
        self.dnw = self.znw[:-1] - self.znw[1:]
        
        # Layer midpoints (half-levels / mass levels: 59 values)
        self.znu = 0.5 * (self.znw[:-1] + self.znw[1:])
        
        # Reference dry hydrostatic pressure profile
        self.p_ref_interfaces = self.znw * self.p_diff_ref + self.p_top
        self.p_ref_layers = self.znu * self.p_diff_ref + self.p_top
        
        # Compute standard atmosphere heights (AGL) for flat reference surface
        self._compute_reference_atmosphere()

    def _compute_reference_atmosphere(self):
        """
        Integrates standard hydrostatic atmosphere (T0 = 288.15 K, lapse rate 6.5 K/km)
        to calculate reference interface heights z_ref and layer temperatures T_ref.
        """
        t0 = 288.15
        gamma = 0.0065  # 6.5 K/km
        z_trop = 11000.0
        t_trop = t0 - gamma * z_trop
        p_trop = self.p_sfc_ref * (t_trop / t0) ** (GRAV / (RD * gamma))
        
        z_w = np.zeros(self.nz_interfaces, dtype=np.float32)
        t_w = np.zeros(self.nz_interfaces, dtype=np.float32)
        
        for k in range(self.nz_interfaces):
            p = self.p_ref_interfaces[k]
            if p >= p_trop:
                t = t0 * (p / self.p_sfc_ref) ** (RD * gamma / GRAV)
                z = (t0 - t) / gamma
            else:
                z = z_trop + (RD * t_trop / GRAV) * np.log(p_trop / p)
                t = t_trop
            z_w[k] = z
            t_w[k] = t
            
        self.z_ref_interfaces = z_w
        self.t_ref_interfaces = t_w
        self.z_ref_layers = 0.5 * (z_w[:-1] + z_w[1:])
        self.dz_ref = z_w[1:] - z_w[:-1] # negative if top-down or positive if bottom-up

    def get_summary_table(self):
        lines = []
        lines.append(f"{'Level':<6} | {'ETA (ZNW)':<10} | {'Pref (hPa)':<12} | {'Zref AGL (m)':<14} | {'dz (m)':<10}")
        lines.append("-" * 62)
        for k in range(self.nz_interfaces):
            p_hpa = self.p_ref_interfaces[k] / 100.0
            z_m = self.z_ref_interfaces[k]
            dz_m = (self.z_ref_interfaces[k] - self.z_ref_interfaces[k-1]) if k > 0 else 0.0
            dz_str = f"{dz_m:.1f}" if k > 0 else "-"
            lines.append(f"{k+1:<6} | {self.znw[k]:<10.5f} | {p_hpa:<12.2f} | {z_m:<14.1f} | {dz_str:<10}")
        return "\n".join(lines)
