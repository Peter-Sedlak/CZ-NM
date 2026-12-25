"""
Regional/LES/les_config.py - Domain Definition & On-Demand Static Geodata for CZ-NM LES (400 m)

Default fixed production domain (matching WRF Domain Wizard NW Bohemia / Krusne hory box):
  - Center     : 50.503 N, 13.442 E (Chomutov / Most / Krusne hory)
  - Grid       : 600 x 500 x 70, dx = dy = 400 m (240 km x 200 km)
  - Coverage   : NW (51.388, 11.715), NE (51.388, 15.168), SW (49.593, 11.779), SE (49.593, 15.104)
                 Covers Krusne hory, Usti, Most, Chomutov, Karlovy Vary, Pilsen, Prague,
                 Saxony (Dresden, Leipzig, Chemnitz, Zwickau, Bautzen), NE Bavaria.

Also supports arbitrary relocatable domains (--center_lat, --center_lon, --nx, --ny, --dx, --tag)
for historic CERRA/ERA5 storms (medicanes, supercell tornadoes, Vb floods) or storm-following nests.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

REGIONAL_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class LESDomainSpec:
    tag: str = "les400m"
    center_lat: float = 48.000
    center_lon: float = 10.000
    nx: int = 500
    ny: int = 450
    nz: int = 70
    dx: float = 400.0
    is_custom: bool = False
    profile: str = "les400m"

    @property
    def static_filename(self) -> str:
        return f"static_{self.tag}.npz"

    @property
    def static_path(self) -> Path:
        return REGIONAL_ROOT / "data" / "static" / self.static_filename


DEFAULT_CZ400M = LESDomainSpec()
LES_PRESETS = {
    "les400m": DEFAULT_CZ400M,
}


def build_domain_env(
    spec: LESDomainSpec,
    lbc_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Build subprocess/module environment variables consumed by Regional/src/domain_config.py."""
    env = os.environ.copy()
    env["CZNM_PROFILE"] = spec.profile
    if spec.is_custom:
        env["CZNM_CUSTOM_DOMAIN"] = "1"
        env["CZNM_CENTER_LAT"] = f"{spec.center_lat:.5f}"
        env["CZNM_CENTER_LON"] = f"{spec.center_lon:.5f}"
        env["CZNM_NX"] = str(int(spec.nx))
        env["CZNM_NY"] = str(int(spec.ny))
        env["CZNM_NZ"] = str(int(spec.nz))
        env["CZNM_DX"] = f"{spec.dx:.2f}"
        env["CZNM_DOMAIN_TAG"] = spec.tag
    else:
        env.pop("CZNM_CUSTOM_DOMAIN", None)
    if lbc_dir is not None:
        env["CZNM_CUSTOM_LBC_DIR"] = str(lbc_dir)
    if out_dir is not None:
        env["CZNM_CUSTOM_OUT_DIR"] = str(out_dir)
    return env


def ensure_static_geodata(spec: LESDomainSpec, workers: int = 24, rebuild: bool = False) -> Path:
    """
    Ensures high-resolution Copernicus GLO-90 (90m) + CORINE 100m / ESA WorldCover 10m +
    ISRIC SoilGrids 250m static geodata exists for this LES/custom domain.
    """
    static_path = spec.static_path
    if static_path.exists() and not rebuild:
        # Verify it has full land/soil keys AND matching NZ vertical coordinate!
        import numpy as np
        need_z_upgrade = False
        payload = None
        with np.load(static_path) as z:
            exp_n2d = (spec.ny + 6) * (spec.nx + 6)
            exp_n3d = spec.nz * exp_n2d
            if "lu_index" in z.files and "soil_thsat" in z.files and "z_3d_w" in z.files:
                if z["z_3d_w"].size == exp_n3d and z["zs"].size == exp_n2d:
                    from src.vertical_coords import VerticalCoordinate
                    vc_chk = VerticalCoordinate(p_top=5000.0, p_sfc_ref=100000.0, nz=spec.nz)
                    z3 = z["z_3d_w"].reshape((spec.nz, exp_n2d))
                    zs_1d = z["zs"].reshape(-1).astype(np.float32)
                    z_ref1 = float(vc_chk.z_ref_interfaces[1])
                    cs1 = float(((15500.0 - z_ref1) / 15500.0) ** 1.5)
                    dz0_exp_col = z_ref1 + (cs1 - 1.0) * zs_1d
                    if float(np.max(np.abs((z3[1] - z3[0]) - dz0_exp_col))) < 0.25:
                        return static_path
                    payload = {k: np.array(z[k]) for k in z.files}
                    need_z_upgrade = True
                elif z["zs"].size == exp_n2d and z["z_3d_w"].size != exp_n3d:
                    payload = {k: np.array(z[k]) for k in z.files}
                    need_z_upgrade = True
        if need_z_upgrade and payload is not None:
            # Fast in-place vertical coordinate upgrade (e.g. L60 -> L70) without re-downloading tiles!
            print(f"\n[LES Static] Updating z_3d_w in {static_path.name} -> NZ={spec.nz} (Gal-Chen / Klemp 2011)...", flush=True)
            from src.vertical_coords import VerticalCoordinate
            vcoord = VerticalCoordinate(p_top=5000.0, p_sfc_ref=100000.0, nz=spec.nz)
            z_ref = vcoord.z_ref_interfaces.astype(np.float32)
            z_flat = min(15500.0, 0.80 * float(z_ref[-1]))
            cs = np.where(z_ref < z_flat, np.power(np.maximum((z_flat - z_ref) / z_flat, 0.0), 1.5), 0.0).astype(np.float32)
            zs_1d = payload["zs"].reshape(-1).astype(np.float32)
            payload["z_3d_w"] = (z_ref[:, None] + cs[:, None] * zs_1d[None, :]).reshape(-1).astype(np.float32)
            tmp_p = static_path.with_suffix(".tmp.npz")
            np.savez(tmp_p, **payload)
            tmp_p.replace(static_path)
            print(f"  -> Updated {static_path.name} to L{spec.nz} cleanly ({static_path.stat().st_size / (1024**2):.1f} MB)")
            return static_path

    env = build_domain_env(spec)
    dem_res = 30 if spec.dx <= 1000.0 else 90
    print(f"\n[LES Static] Building {dem_res}m Copernicus DEM + 10m/100m LandUse + 250m SoilGrids -> {static_path.name}")
    # Gentle pre-smoothing at sub-km preserves sharp ridges/valleys without 2*dx noise
    sigma_pre = 0.45 if spec.dx < 1000.0 else 0.65
    smooth_passes = 1 if spec.dx < 1000.0 else 2

    cmd_dem = [
        sys.executable, "-u",
        str(REGIONAL_ROOT / "src" / "build_static_copernicus.py"),
        "--dem-res", str(dem_res),
        "--workers", str(int(workers)),
        "--sigma-pre", f"{sigma_pre:.2f}",
        "--smooth-passes", str(int(smooth_passes)),
    ]
    r1 = subprocess.run(cmd_dem, cwd=str(REGIONAL_ROOT), env=env)
    if r1.returncode != 0:
        raise RuntimeError(f"build_static_copernicus.py failed with exit code {r1.returncode}")

    cmd_lu = [
        sys.executable, "-u",
        str(REGIONAL_ROOT / "src" / "build_static_land_soil.py"),
        "--workers", str(int(workers)),
    ]
    r2 = subprocess.run(cmd_lu, cwd=str(REGIONAL_ROOT), env=env)
    if r2.returncode != 0:
        raise RuntimeError(f"build_static_land_soil.py failed with exit code {r2.returncode}")

    if not static_path.exists():
        raise FileNotFoundError(f"Expected static file not created: {static_path}")
    return static_path
