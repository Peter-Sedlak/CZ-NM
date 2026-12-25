"""
tools/inspect_vertical_levels.py - Atmospheric Vertical Level Analysis for CZ-NM
Computes and displays complete layer-by-layer distribution, interface coefficients (A, B),
mid-point pressures, geopotential heights, layer thicknesses (dp and dz), and dynamic regimes.
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from src.vertical_coords import generate_hybrid_coefficients

def analyze_vertical_levels(nz=90, ps_hpa=1013.25, p_top=100.0, p_trans=8000.0, plot=True):
    ps_pa = ps_hpa * 100.0
    A_half, B_half = generate_hybrid_coefficients(nz=nz, p_top=p_top, p0=101325.0, p_trans=p_trans)

    p_half = (A_half + B_half * ps_pa) / 100.0 # hPa
    p_mid  = 0.5 * (p_half[:-1] + p_half[1:])
    dp_hpa = p_half[1:] - p_half[:-1]

    # Geopotential heights using standard barometric scale height H = 7.2 km
    # and US Standard Atmosphere temperature lapse rate in troposphere / stratosphere
    z_half = np.zeros(nz + 1, dtype=np.float64)
    z_mid  = np.zeros(nz, dtype=np.float64)
    dz_m   = np.zeros(nz, dtype=np.float64)

    # Standard barometric approximation: dz = (R * T / g) * (dp / p)
    # Using 1976 US Standard Atmosphere profile
    for k in range(nz - 1, -1, -1):
        pm = p_mid[k]
        # Approximate US standard temperature (K)
        if pm >= 226.32: # Troposphere (up to ~11 km)
            T_k = 288.15 - 0.0065 * (-7200.0 * np.log(pm / 1013.25))
            T_k = np.clip(T_k, 216.65, 310.0)
        elif pm >= 54.75: # Lower Stratosphere (11 to 20 km isothermal)
            T_k = 216.65
        elif pm >= 8.68:  # Middle Stratosphere (20 to 32 km warming)
            z_est = -7200.0 * np.log(pm / 1013.25)
            T_k = 216.65 + 0.0010 * (z_est - 20000.0)
        else:            # Upper Stratosphere (32 to 47 km)
            z_est = -7200.0 * np.log(pm / 1013.25)
            T_k = 228.65 + 0.0028 * (z_est - 32000.0)
            T_k = np.clip(T_k, 200.0, 275.0)

        H_scale = (287.04 * T_k) / 9.80616
        dz_m[k] = H_scale * (dp_hpa[k] / pm)
        z_half[k] = z_half[k + 1] + dz_m[k]
        z_mid[k]  = z_half[k + 1] + 0.5 * dz_m[k]

    print(f"=========================================================================================")
    print(f"     CZ-NM L{nz} HYBRID SIGMA-PRESSURE VERTICAL COORDINATE SPECIFICATION (p_s = {ps_hpa:.1f} hPa)")
    print(f"=========================================================================================")
    print(f" {'k':>2s} | {'p_mid (hPa)':>11s} | {'dp (hPa)':>8s} | {'z_mid (m)':>9s} | {'dz (m)':>7s} | {'A_half (Pa)':>11s} | {'B_half':>7s} | {'Atmospheric Regime'}")
    print(f"----+-------------+----------+-----------+---------+-------------+---------+---------------------")

    for k in range(nz):
        pm = p_mid[k]
        zm = z_mid[k]

        if zm < 1500.0:
            regime = "Planetary Boundary Layer (PBL)"
        elif zm < 5000.0:
            regime = "Lower Free Troposphere"
        elif zm < 10000.0:
            regime = "Mid/Upper Troposphere (Jet Stream)"
        elif zm < 16000.0:
            regime = "Tropopause Layer"
        elif zm < 25000.0:
            regime = "Lower Stratosphere (Ozone Layer)"
        elif zm < 38000.0:
            regime = "Middle Stratosphere"
        else:
            regime = "Upper Stratosphere / Stratopause"

        # Highlight key levels: top, transition, PBL, surface
        marker = ""
        if k == 0: marker = " <-- MODEL TOP"
        elif k == nz - 1: marker = " <-- SURFACE LAYER"
        elif abs(A_half[k] - 8000.0) < 1500.0 and B_half[k] < 0.01: marker = " <-- HYBRID TRANSITION"

        print(f" {k:2d} | {pm:11.2f} | {dp_hpa[k]:8.2f} | {zm:9.1f} | {dz_m[k]:7.1f} | {A_half[k]:11.1f} | {B_half[k]:7.4f} | {regime}{marker}")

    print(f"----+-------------+----------+-----------+---------+-------------+---------+---------------------")
    print(f"Surface Interface ({nz}): p = {p_half[-1]:.2f} hPa, z = 0.0 m (A = {A_half[-1]:.1f} Pa, B = {B_half[-1]:.4f})")
    print(f"\nSummary:")
    print(f"  - Total Layers: {nz} (Interfaces: {nz + 1})")
    print(f"  - Model Top: {p_half[0]:.2f} hPa (~{z_half[0]/1000.0:.1f} km altitude)")
    print(f"  - Lowest Layer Center Height: z_1 = {z_mid[-1]:.1f} m (Thickness: {dz_m[-1]:.1f} m, dp = {dp_hpa[-1]:.2f} hPa)")
    print(f"  - Boundary Layer Resolution (z < 1.5 km): {np.sum(z_mid < 1500.0)} levels")
    print(f"  - Tropospheric Resolution (z < 12 km): {np.sum(z_mid < 12000.0)} levels")
    print(f"  - Stratospheric Resolution (z >= 12 km): {np.sum(z_mid >= 12000.0)} levels")
    print(f"  - Isobaric Stratosphere (B = 0): {np.sum(B_half == 0.0)} interfaces (p <= {p_trans/100.0:.0f} hPa)")

    if plot:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8), dpi=150)

        # Plot 1: Pressure vs Height
        ax1.plot(p_mid, z_mid / 1000.0, "b.-", label=f"L{nz} Layer Midpoints", markersize=4)
        ax1.set_xlabel("Pressure (hPa)", fontweight="bold")
        ax1.set_ylabel("Altitude (km)", fontweight="bold")
        ax1.set_title(f"1. CZ-NM L{nz} Vertical Coordinate Profile", fontweight="bold")
        ax1.set_xlim(1050, 0)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.axhline(1.5, color="green", linestyle="--", alpha=0.7, label="PBL Top (~1.5 km)")
        ax1.axhline(12.0, color="orange", linestyle="--", alpha=0.7, label="Tropopause (~12 km)")
        ax1.legend()

        # Plot 2: Layer Thickness (dz) vs Altitude
        ax2.plot(dz_m, z_mid / 1000.0, "r.-", label="Layer Thickness Δz", markersize=4)
        ax2.set_xlabel("Layer Thickness Δz (m)", fontweight="bold")
        ax2.set_ylabel("Altitude (km)", fontweight="bold")
        ax2.set_title(f"2. Vertical Resolution Δz vs Altitude (Lowest: {dz_m[-1]:.1f}m)", fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.axhline(1.5, color="green", linestyle="--", alpha=0.7)
        ax2.axhline(12.0, color="orange", linestyle="--", alpha=0.7)
        ax2.legend()

        plt.tight_layout()
        os.makedirs("output", exist_ok=True)
        out_png = f"output/vertical_levels_l{nz}_specification.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\nVerification plot saved to: {out_png}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CZ-NM Vertical Level Inspector")
    parser.add_argument("--nz", type=int, default=90, help="Number of vertical levels (default: 90)")
    parser.add_argument("--ps", type=float, default=1013.25, help="Surface pressure in hPa (default: 1013.25)")
    parser.add_argument("--no_plot", action="store_true", help="Disable plot export")
    args = parser.parse_args()

    analyze_vertical_levels(nz=args.nz, ps_hpa=args.ps, plot=not args.no_plot)
