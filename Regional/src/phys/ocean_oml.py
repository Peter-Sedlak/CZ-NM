"""
CZ-NM Regional — Shelf-Aware 2-Layer 1D Ocean Mixed Layer (OML) Engine (`ocean_oml.py`)
======================================================================================
GPU implementation of a heat-conserving 2-layer Pollard-Rhines-Thompson (1973) /
Price-Weller-Pinkel (1986) 1D mixed-layer ocean model with real ETOPO1 seafloor
bathymetry capping, Jerlov Type IB penetrative shortwave radiation, sea-ice thaw,
and relative air-sea wind coupling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import cupy as cp

from src.domain_config import NX, NY, NX_STRIDE, NY_STRIDE, TOTAL_2D, NVRTC_DEFINES


def sample_etopo1_bathymetry(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    fr_land: np.ndarray,
    etopo_path: Optional[Path] = None,
) -> Optional[np.ndarray]:
    """
    Fast vectorized bilinear sampling of NOAA ETOPO1 ocean depth [m] (> 0 over water, 0 over land).
    Uses wet-masked corner weighting so shallow coastal estuaries/fjords (North Sea, Baltic,
    Adriatic) get real shelf depths instead of land altitude bleed.
    """
    if etopo_path is None:
        repo_root = Path(__file__).resolve().parents[3]
        candidates = [
            repo_root / "Global" / "output" / "etopo1_01deg.nc",
            repo_root / "Regional" / "data" / "static" / "etopo1_01deg.nc",
        ]
        etopo_path = next((p for p in candidates if p.exists()), None)
    if etopo_path is None or not Path(etopo_path).exists():
        return None

    try:
        import netCDF4
        with netCDF4.Dataset(str(etopo_path), "r") as nc:
            e_lat = np.asarray(nc.variables["latitude"][:], dtype=np.float64)
            e_lon = np.asarray(nc.variables["longitude"][:], dtype=np.float64)
            alt = np.asarray(nc.variables["altitude"][:], dtype=np.float32)
    except Exception:
        return None

    # Ensure ascending latitude/longitude axes
    if e_lat[0] > e_lat[-1]:
        e_lat = e_lat[::-1]
        alt = alt[::-1, :]
    if e_lon[0] > e_lon[-1]:
        e_lon = e_lon[::-1]
        alt = alt[:, ::-1]

    lat_q = np.asarray(lat_deg, dtype=np.float64).ravel()
    lon_q = np.asarray(lon_deg, dtype=np.float64).ravel()
    if float(e_lon.min()) >= 0.0:
        lon_q = np.mod(lon_q, 360.0)
    else:
        lon_q = ((lon_q + 180.0) % 360.0) - 180.0

    dlat = (e_lat[-1] - e_lat[0]) / max(len(e_lat) - 1, 1)
    dlon = (e_lon[-1] - e_lon[0]) / max(len(e_lon) - 1, 1)
    nlat, nlon = alt.shape

    fy = np.clip((lat_q - e_lat[0]) / dlat, 0.0, nlat - 1.0001)
    fx = np.clip((lon_q - e_lon[0]) / dlon, 0.0, nlon - 1.0001)
    j0 = np.floor(fy).astype(np.int32)
    i0 = np.floor(fx).astype(np.int32)
    j1 = np.minimum(j0 + 1, nlat - 1)
    i1 = np.minimum(i0 + 1, nlon - 1)
    ty = (fy - j0).astype(np.float32)
    tx = (fx - i0).astype(np.float32)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    # Positive water depth = -altitude; mask out land corners (altitude >= 0) so coastlines stay accurate
    d00 = np.maximum(-alt[j0, i0], 0.0)
    d10 = np.maximum(-alt[j0, i1], 0.0)
    d01 = np.maximum(-alt[j1, i0], 0.0)
    d11 = np.maximum(-alt[j1, i1], 0.0)

    m00 = np.where(d00 > 0.5, w00, 0.0)
    m10 = np.where(d10 > 0.5, w10, 0.0)
    m01 = np.where(d01 > 0.5, w01, 0.0)
    m11 = np.where(d11 > 0.5, w11, 0.0)
    wsum = m00 + m10 + m01 + m11

    depth_wet = np.where(
        wsum > 1.0e-5,
        (m00 * d00 + m10 * d10 + m01 * d01 + m11 * d11) / np.maximum(wsum, 1.0e-5),
        15.0,  # Shallow coastal bay / inland lake fallback (15 m) when unresolved by 0.1 deg ETOPO1
    )
    fr_flat = np.asarray(fr_land, dtype=np.float32).ravel()
    bathy = np.where(fr_flat < 0.5, np.clip(depth_wet, 5.0, 5500.0), 0.0).astype(np.float32)
    return bathy


class OceanOMLEngine:
    def __init__(self, hml0: float = 0.0, gamma: float = 0.14):
        """
        Args:
            hml0: Fixed initial mixed-layer depth [m]. If <= 0 (default), auto-computes a
                  latitude- and season-aware climatological mixed-layer depth (25..70 m),
                  locally capped by real 2D bathymetry H_bathy(i,j).
            gamma: Sub-thermocline temperature lapse rate dT/dz [K/m] (default 0.14 K/m, WRF standard).
        """
        self.nx = NX
        self.ny = NY
        self.nx_stride = NX_STRIDE
        self.ny_stride = NY_STRIDE
        self.hml0_override = float(hml0)
        self.gamma = float(gamma)

        self.threads_2d = (16, 16)
        self.blocks_2d = (
            (self.nx_stride + self.threads_2d[0] - 1) // self.threads_2d[0],
            (self.ny_stride + self.threads_2d[1] - 1) // self.threads_2d[1],
        )

        self._compile_cuda()
        self._allocate_gpu_buffers()

    def _compile_cuda(self) -> None:
        phys_dir = Path(__file__).parent
        src_dir = phys_dir.parent
        cuda_file = phys_dir / "ocean_oml.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            f"-I{phys_dir}",
            *NVRTC_DEFINES,
        )
        code = cuda_file.read_text(encoding="utf-8")
        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_oml_step = self.mod.get_function("kernel_ocean_oml_step")

    def _allocate_gpu_buffers(self) -> None:
        self.d_tml    = cp.full(TOTAL_2D, 288.15, dtype=cp.float32)  # Live SST / OML temp [K]
        self.d_t0ml   = cp.full(TOTAL_2D, 288.15, dtype=cp.float32)  # Initial SST [K]
        self.d_hml    = cp.full(TOTAL_2D, 35.0, dtype=cp.float32)    # Live MLD [m]
        self.d_h0ml   = cp.full(TOTAL_2D, 35.0, dtype=cp.float32)    # Initial MLD [m]
        self.d_h_deep = cp.full(TOTAL_2D, 35.0, dtype=cp.float32)    # Deepest mixed depth >= h_ml [m]
        self.d_t_rem  = cp.full(TOTAL_2D, 288.15, dtype=cp.float32)  # Remnant layer temp [K]
        self.d_uml    = cp.zeros(TOTAL_2D, dtype=cp.float32)         # Slab eastward current [m/s]
        self.d_vml    = cp.zeros(TOTAL_2D, dtype=cp.float32)         # Slab northward current [m/s]
        self.d_bathy  = cp.full(TOTAL_2D, 150.0, dtype=cp.float32)   # 2D seafloor bathymetry depth [m]

    def initialize(
        self,
        d_tsk_init: cp.ndarray,
        d_fr_land: cp.ndarray,
        d_lat_deg: cp.ndarray,
        day_of_year: float = 180.0,
        d_lon_deg: Optional[cp.ndarray] = None,
        d_bathy_h: Optional[cp.ndarray] = None,
    ) -> None:
        """
        Initialize 2-layer shelf-aware 1D OML temperature from `d_tsk_init`, load/sample
        real 2D ocean bathymetry `H_bathy(i,j)`, and cap initial MLD `d_h0ml` by `H_bathy`.
        """
        t_init = cp.asarray(d_tsk_init, dtype=cp.float32).ravel()
        fr_gpu = cp.asarray(d_fr_land, dtype=cp.float32).ravel()
        lat_np = cp.asnumpy(cp.asarray(d_lat_deg, dtype=cp.float32).ravel())
        fr_np = cp.asnumpy(fr_gpu)

        # Load real 2D bathymetry (static array if provided, else ETOPO1 0.1 deg on-the-fly)
        bathy_src = "default-150m"
        if d_bathy_h is not None:
            bathy_np = cp.asnumpy(cp.asarray(d_bathy_h, dtype=cp.float32).ravel())
            bathy_np = np.where(fr_np < 0.5, np.clip(bathy_np, 5.0, 5500.0), 0.0).astype(np.float32)
            self.d_bathy[:] = cp.asarray(bathy_np)
            bathy_src = "static"
        elif d_lon_deg is not None:
            lon_np = cp.asnumpy(cp.asarray(d_lon_deg, dtype=cp.float32).ravel())
            bathy_np = sample_etopo1_bathymetry(lat_np, lon_np, fr_np)
            if bathy_np is not None:
                self.d_bathy[:] = cp.asarray(bathy_np)
                bathy_src = "ETOPO1"
            else:
                self.d_bathy.fill(150.0)
        else:
            self.d_bathy.fill(150.0)

        h_cap_gpu = cp.clip(self.d_bathy, 5.0, 150.0)

        self.d_tml[:] = t_init
        self.d_t0ml[:] = t_init
        self.d_t_rem[:] = t_init
        self.d_uml.fill(0.0)
        self.d_vml.fill(0.0)

        if self.hml0_override > 0.0:
            h0_val = float(np.clip(self.hml0_override, 5.0, 150.0))
            self.d_h0ml[:] = cp.minimum(cp.float32(h0_val), h_cap_gpu)
        else:
            abs_lat = np.abs(lat_np)
            hemi_sign = np.where(lat_np >= 0.0, 1.0, -1.0)
            winter_fac = hemi_sign * np.cos(2.0 * np.pi * (float(day_of_year) - 35.0) / 365.25)
            midlat_w = np.clip((abs_lat - 18.0) / 28.0, 0.0, 1.0)
            h0_np = 38.0 * (1.0 - midlat_w) + (45.0 + 20.0 * winter_fac) * midlat_w
            h0_np = np.clip(h0_np, 20.0, 75.0).astype(np.float32)
            self.d_h0ml[:] = cp.minimum(cp.asarray(h0_np), h_cap_gpu)

        self.d_hml[:] = self.d_h0ml
        self.d_h_deep[:] = self.d_h0ml

        is_ocn = (fr_gpu < 0.5) & (self.d_t0ml > 271.6)
        n_ocn = int(cp.sum(is_ocn))
        if n_ocn > 0:
            h_mean = float(cp.mean(self.d_h0ml[is_ocn]))
            t_mean = float(cp.mean(self.d_t0ml[is_ocn])) - 273.15
            b_med = float(cp.median(self.d_bathy[is_ocn]))
            n_shelf = int(cp.sum(is_ocn & (self.d_bathy < 150.0)))
            print(
                f" -> Ocean OML initialized ({n_ocn:,} water cells | bathy={bathy_src}, "
                f"median H={b_med:.0f}m, {n_shelf:,} shelf cells <150m | "
                f"mean SST={t_mean:.2f} C, mean h0={h_mean:.1f} m, gamma={self.gamma:.2f} K/m)."
            )

    def step(
        self,
        dt: float,
        d_tsk: cp.ndarray,
        d_fr_land: cp.ndarray,
        d_lat_deg: cp.ndarray,
        d_tau_x: cp.ndarray,
        d_tau_y: cp.ndarray,
        d_hfx: cp.ndarray,
        d_qfx: cp.ndarray,
        d_swdown: cp.ndarray,
        d_lwdown: cp.ndarray,
        d_albedo: cp.ndarray,
        d_gsw: Optional[cp.ndarray] = None,
        d_bdy_weights: Optional[cp.ndarray] = None,
    ) -> None:
        """Advance the 2-layer shelf-aware 1D Ocean Mixed Layer by `dt` seconds and write live SST into `d_tsk`."""
        self.k_oml_step(
            self.blocks_2d,
            self.threads_2d,
            (
                d_tsk,
                self.d_tml,
                self.d_t0ml,
                self.d_hml,
                self.d_h0ml,
                self.d_h_deep,
                self.d_t_rem,
                self.d_uml,
                self.d_vml,
                self.d_bathy,
                d_fr_land,
                d_lat_deg,
                d_tau_x,
                d_tau_y,
                d_hfx,
                d_qfx,
                d_swdown,
                d_lwdown,
                d_albedo,
                d_gsw if d_gsw is not None else np.uintp(0),
                d_bdy_weights if d_bdy_weights is not None else np.uintp(0),
                np.float32(self.gamma),
                np.float32(dt),
            ),
        )

    def get_diagnostics(self, d_fr_land: cp.ndarray) -> dict:
        is_ocn = (cp.asarray(d_fr_land, dtype=cp.float32).ravel() < 0.5) & (self.d_t0ml > 271.6)
        if int(cp.sum(is_ocn)) == 0:
            return {"sst_dt_min": 0.0, "sst_dt_max": 0.0, "hml_max": 0.0}
        dt_sst = self.d_tml[is_ocn] - self.d_t0ml[is_ocn]
        return {
            "sst_dt_min": float(cp.min(dt_sst)),
            "sst_dt_max": float(cp.max(dt_sst)),
            "hml_max": float(cp.max(self.d_hml[is_ocn])),
        }
