"""
CZ-NM Regional - Static Geodata & Topography Pipeline
Processes ICON-EU HSURF (elevation) and FR_LAND (land-sea mask) onto
the 2.0 km Lambert Conformal grid, applies 2D anti-aliasing terrain filter,
computes 4th-order terrain slopes, roughness length, and 3D hybrid coordinates on GPU.
"""

import os
from pathlib import Path
import numpy as np
import cupy as cp
import xarray as xr

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, P_TOP, P_REF, NVRTC_DEFINES
)
from src.vertical_coords import VerticalCoordinate

class StaticGeodata:
    def __init__(self, data_dir=None):
        if data_dir is None:
            self.data_dir = Path(__file__).parent.parent / "data" / "static"
        else:
            self.data_dir = Path(data_dir)
            
        self.vcoord = VerticalCoordinate(p_top=P_TOP, p_sfc_ref=P_REF)
        self._init_cuda()

    def _init_cuda(self):
        src_dir = Path(__file__).parent
        cuda_file = src_dir / "grid_static.cu"
        nvrtc_opts = (
            "-std=c++17",
            f"-I{src_dir}",
            *NVRTC_DEFINES,
        )
        with open(cuda_file, "r", encoding="utf-8") as f:
            code = f.read()
        self.mod = cp.RawModule(code=code, options=nvrtc_opts)
        self.k_interp = self.mod.get_function("kernel_interpolate_icon_2d")
        self.k_filter = self.mod.get_function("kernel_filter_terrain_step")
        self.k_derivs = self.mod.get_function("kernel_compute_terrain_derivatives")
        self.k_hybrid = self.mod.get_function("kernel_compute_3d_hybrid_heights")
        self.k_sleve  = self.mod.get_function("kernel_compute_3d_sleve_heights")

    def load_and_process(self, d_lat, d_lon, d_msft, smooth_passes=2):
        """
        Loads ICON-EU static GRIB2 files, executes GPU interpolation,
        smoothing, slope computation, and 3D coordinate metric generation.
        """
        # Find HSURF and FR_LAND files
        hsurf_files = list(self.data_dir.glob("*HSURF.grib2"))
        frland_files = list(self.data_dir.glob("*FR_LAND.grib2"))

        if not hsurf_files or not frland_files:
            raise FileNotFoundError(f"Missing HSURF or FR_LAND GRIB2 in {self.data_dir}")

        # Load GRIB2 datasets
        ds_h = xr.open_dataset(hsurf_files[0], engine="cfgrib")
        ds_f = xr.open_dataset(frland_files[0], engine="cfgrib")

        lats_icon = np.ascontiguousarray(ds_h.latitude.values, dtype=np.float32)
        lons_icon = np.ascontiguousarray(ds_h.longitude.values, dtype=np.float32)
        
        var_h = list(ds_h.data_vars.keys())[0]
        var_f = list(ds_f.data_vars.keys())[0]
        hsurf_icon = np.ascontiguousarray(ds_h[var_h].values, dtype=np.float32)
        frland_icon = np.ascontiguousarray(ds_f[var_f].values, dtype=np.float32)

        nlat_icon = len(lats_icon)
        nlon_icon = len(lons_icon)
        lat_min_icon = float(lats_icon[0])
        lon_min_icon = float(lons_icon[0])
        dlat_icon = float(lats_icon[1] - lats_icon[0])
        dlon_icon = float(lons_icon[1] - lons_icon[0])

        # Transfer raw ICON-EU to GPU
        d_icon_hsurf = cp.asarray(hsurf_icon)
        d_icon_frland = cp.asarray(frland_icon)

        # Allocate GPU output buffers
        d_zs_raw = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_zs_filtered = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_zs_tmp = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_frland = cp.zeros(TOTAL_2D, dtype=cp.float32)

        threads_2d = (16, 16)
        blocks_2d = (
            (NX_STRIDE + threads_2d[0] - 1) // threads_2d[0],
            (NY_STRIDE + threads_2d[1] - 1) // threads_2d[1]
        )

        # 1. Bilinear GPU interpolation from ICON-EU to 2km Lambert grid
        self.k_interp(
            blocks_2d, threads_2d,
            (
                d_icon_hsurf, nlat_icon, nlon_icon,
                np.float32(lat_min_icon), np.float32(lon_min_icon),
                np.float32(dlat_icon), np.float32(dlon_icon),
                d_lat, d_lon, d_zs_raw
            )
        )
        self.k_interp(
            blocks_2d, threads_2d,
            (
                d_icon_frland, nlat_icon, nlon_icon,
                np.float32(lat_min_icon), np.float32(lon_min_icon),
                np.float32(dlat_icon), np.float32(dlon_icon),
                d_lat, d_lon, d_frland
            )
        )

        # 2. Topographic anti-aliasing filter (Shuman smoothing-desmoothing)
        # Eliminates 2*dx acoustic noise while restoring true ridge amplitude
        d_zs_filtered[:] = d_zs_raw[:]
        for _ in range(smooth_passes):
            # Step A: Smoothing (coeff = +0.50)
            self.k_filter(blocks_2d, threads_2d, (d_zs_filtered, d_zs_tmp, np.float32(0.50)))
            # Step B: Desmoothing (coeff = -0.52)
            self.k_filter(blocks_2d, threads_2d, (d_zs_tmp, d_zs_filtered, np.float32(-0.52)))

        # 3. Compute surface geopotential, 4th-order slopes, and roughness
        d_phis = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_dzs_dx = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_dzs_dy = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_z0 = cp.zeros(TOTAL_2D, dtype=cp.float32)

        self.k_derivs(
            blocks_2d, threads_2d,
            (
                d_zs_filtered, d_frland, d_msft,
                d_phis, d_dzs_dx, d_dzs_dy, d_z0,
                np.float32(DX), np.float32(DY)
            )
        )

        # 4. Compute 3D Two-Scale SLEVE Terrain-Following Heights (Schar et al. 2002: s1=12 km, s2=2.5 km)
        from scipy.ndimage import gaussian_filter
        zs_np = cp.asnumpy(d_zs_filtered).reshape((NY_STRIDE, NX_STRIDE))
        fr_np = cp.asnumpy(d_frland).reshape((NY_STRIDE, NX_STRIDE))
        sigma_syn = float(np.clip(30000.0 / max(float(DX), 100.0), 2.5, 40.0))
        zs_smooth_np = gaussian_filter(np.maximum(zs_np, 0.0), sigma=sigma_syn, mode="nearest").astype(np.float32)
        zs_smooth_np = np.where(fr_np < 0.02, 0.0, zs_smooth_np).astype(np.float32)
        d_zs_smooth = cp.asarray(zs_smooth_np.reshape(TOTAL_2D), dtype=cp.float32)

        d_znw = cp.asarray(self.vcoord.znw, dtype=cp.float32)
        d_zref_w = cp.asarray(self.vcoord.z_ref_interfaces, dtype=cp.float32)
        d_z3d_w = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_z3d_mid = cp.zeros((NZ - 1) * TOTAL_2D, dtype=cp.float32)
        d_dz3d = cp.zeros((NZ - 1) * TOTAL_2D, dtype=cp.float32)

        self.k_sleve(
            blocks_2d, threads_2d,
            (
                d_zs_filtered, d_zs_smooth, d_znw, d_zref_w,
                d_z3d_w, d_z3d_mid, d_dz3d,
                np.float32(12000.0), np.float32(2500.0),
            )
        )

        return {
            "zs_raw": d_zs_raw,
            "zs": d_zs_filtered,
            "fr_land": d_frland,
            "phis": d_phis,
            "dzs_dx": d_dzs_dx,
            "dzs_dy": d_dzs_dy,
            "z0": d_z0,
            "z_3d_w": d_z3d_w,
            "z_3d_mid": d_z3d_mid,
            "dz_3d": d_dz3d
        }
