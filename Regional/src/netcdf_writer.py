"""
CZ-NM Regional - Standard WRF-Compliant NetCDF Exporter
Module for exporting full 3D and 2D model prognostic and diagnostic fields
in exact WRF-compliant NetCDF format (wrfout_d01_* / cznmout_d01_*).

Compatible with:
- standard WRF-compatible viewers (Panoply, ParaView, PyVista, Vapor)
- wrf-python, ncview, Panoply, Fieldview, QGIS, Cartopy
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
import numpy as np
import netCDF4

try:
    from scipy.ndimage import gaussian_filter as _gaussian_filter
except ImportError:
    _gaussian_filter = None

try:
    import cupy as cp
except ImportError:
    cp = None

from src.domain_config import (
    PROFILE_NAME, DT_DEFAULT,
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D,
    DX, DY, REF_LAT, REF_LON, TRUELAT1, TRUELAT2, STAND_LON,
    P_TOP, P_REF, GRAV, RD,
    NSOIL, SOIL_DZ, SOIL_Z_MID
)
from src.vertical_coords import VerticalCoordinate


class WRFNetCDFWriter:
    """
    Exports CZ-NM Regional model state to a standard WRF NetCDF dataset.
    """

    def __init__(self, p_top=P_TOP, p_sfc_ref=P_REF):
        self.vcoord = VerticalCoordinate(p_top=p_top, p_sfc_ref=p_sfc_ref)
        self.nx = NX
        self.ny = NY
        self.nz = NZ # 60 interfaces, 59 layers
        self.halo = HALO
        self.nsoil = NSOIL
        self.soil_dz = np.array(SOIL_DZ, dtype=np.float32)
        self.soil_z_mid = np.array(SOIL_Z_MID, dtype=np.float32)

    def _to_numpy(self, arr):
        """Converts cupy or numpy array to contiguous float32 numpy array."""
        if cp is not None and isinstance(arr, cp.ndarray):
            return cp.asnumpy(arr)
        return np.asarray(arr)

    def _slice_interior_2d(self, arr):
        """Extracts interior (NY, NX) mass grid from potential halo array."""
        narr = self._to_numpy(arr)
        if narr.ndim == 1 and narr.size == TOTAL_2D:
            narr = narr.reshape((NY_STRIDE, NX_STRIDE))
        elif narr.ndim == 1 and narr.size == self.ny * self.nx:
            narr = narr.reshape((self.ny, self.nx))

        if narr.shape == (NY_STRIDE, NX_STRIDE):
            return narr[self.halo : self.halo + self.ny, self.halo : self.halo + self.nx].astype(np.float32, copy=False)
        elif narr.shape == (self.ny, self.nx):
            return narr.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unexpected 2D shape {narr.shape}, expected ({NY_STRIDE}, {NX_STRIDE}) or ({self.ny}, {self.nx})")

    def _slice_interior_3d_mass(self, arr, nlevels=None):
        """Extracts interior (nlevels, NY, NX) mass grid from 3D array."""
        if nlevels is None:
            nlevels = self.nz - 1
        narr = self._to_numpy(arr)
        if narr.ndim == 1:
            narr = narr.reshape((self.nz, NY_STRIDE, NX_STRIDE))

        if narr.shape == (self.nz, NY_STRIDE, NX_STRIDE):
            return narr[:nlevels, self.halo : self.halo + self.ny, self.halo : self.halo + self.nx].astype(np.float32, copy=False)
        elif narr.shape == (nlevels, self.ny, self.nx):
            return narr.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unexpected 3D shape {narr.shape}")

    def _slice_interior_soil_3d(self, arr):
        """Extracts interior (nsoil, NY, NX) mass grid from 3D soil array."""
        narr = self._to_numpy(arr)
        if narr.ndim == 1:
            narr = narr.reshape((self.nsoil, NY_STRIDE, NX_STRIDE))

        if narr.shape == (self.nsoil, NY_STRIDE, NX_STRIDE):
            return narr[:, self.halo : self.halo + self.ny, self.halo : self.halo + self.nx].astype(np.float32, copy=False)
        elif narr.shape == (self.nsoil, self.ny, self.nx):
            return narr.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unexpected soil 3D shape {narr.shape}")

    def create_dataset(self, filepath, start_date="2026-11-10_00:00:00", compress=True, compact=False):
        """
        Creates and initializes a WRF-compliant NetCDF4 file structure with dimensions,
        global attributes, and variables.
        When compact=True, writes only the ~39 core variables required by WRFWEB (build_run.py),
        wrf-python, and soundings (~35% smaller files). Default compact=False writes all 62 fields.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        if filepath.exists():
            filepath.unlink()

        nc = netCDF4.Dataset(str(filepath), mode="w", format="NETCDF4")

        # 1. Dimensions
        nc.createDimension("Time", None) # UNLIMITED
        nc.createDimension("DateStrLen", 19)
        nc.createDimension("west_east", self.nx)           # 800
        nc.createDimension("south_north", self.ny)         # 700
        nc.createDimension("bottom_top", self.nz - 1)      # 59
        nc.createDimension("bottom_top_stag", self.nz)     # 60
        nc.createDimension("west_east_stag", self.nx + 1)  # 801
        nc.createDimension("south_north_stag", self.ny + 1)# 701
        nc.createDimension("soil_layers_stag", self.nsoil) # 6

        # 2. Global Attributes (matching WRF standard specification)
        nc.TITLE = f"OUTPUT FROM {PROFILE_NAME.upper()} MODEL"
        nc.START_DATE = str(start_date)
        nc.SIMULATION_START_DATE = str(start_date)
        nc.WEST_EAST_GRID_DIMENSION = np.int32(self.nx + 1)
        nc.SOUTH_NORTH_GRID_DIMENSION = np.int32(self.ny + 1)
        nc.BOTTOM_TOP_GRID_DIMENSION = np.int32(self.nz)
        nc.NUM_SOIL_LAYERS = np.int32(self.nsoil)
        # Note: WRF viewer / wrf-python uses hyphenated attribute names
        setattr(nc, "WEST-EAST_GRID_DIMENSION", np.int32(self.nx + 1))
        setattr(nc, "SOUTH-NORTH_GRID_DIMENSION", np.int32(self.ny + 1))
        setattr(nc, "BOTTOM-TOP_GRID_DIMENSION", np.int32(self.nz))
        nc.DX = np.float32(DX)
        nc.DY = np.float32(DY)
        nc.DT = np.float32(DT_DEFAULT)
        nc.CEN_LAT = np.float32(REF_LAT)
        nc.CEN_LON = np.float32(REF_LON)
        nc.TRUELAT1 = np.float32(TRUELAT1)
        nc.TRUELAT2 = np.float32(TRUELAT2)
        nc.MOAD_CEN_LAT = np.float32(REF_LAT)
        nc.STAND_LON = np.float32(STAND_LON)
        nc.POLE_LAT = np.float32(90.0)
        nc.POLE_LON = np.float32(0.0)
        nc.MAP_PROJ = np.int32(1)
        nc.MAP_PROJ_CHAR = "Lambert Conformal"
        nc.GRID_ID = np.int32(1)
        nc.PARENT_ID = np.int32(0)
        nc.I_PARENT_START = np.int32(1)
        nc.J_PARENT_START = np.int32(1)
        nc.PARENT_GRID_RATIO = np.int32(1)
        nc.GRIDTYPE = "C"
        nc.DAMP_OPT = np.int32(3)
        nc.HYBRID_OPT = np.int32(2)

        # Compression & direct full-frame chunking options (bypasses libhdf5 chunk cache RSS bloat)
        zlib_kwargs = {"zlib": True, "complevel": 1, "shuffle": True} if compress else {}
        nlev = self.nz - 1
        kw_soil = {**zlib_kwargs, "chunksizes": (1, self.nsoil, self.ny, self.nx)}
        kw_3d_m = {**zlib_kwargs, "chunksizes": (1, nlev, self.ny, self.nx)}
        kw_3d_w = {**zlib_kwargs, "chunksizes": (1, self.nz, self.ny, self.nx)}
        kw_3d_u = {**zlib_kwargs, "chunksizes": (1, nlev, self.ny, self.nx + 1)}
        kw_3d_v = {**zlib_kwargs, "chunksizes": (1, nlev, self.ny + 1, self.nx)}

        # 3. Coordinate & Time Variables
        v_times = nc.createVariable("Times", "S1", ("Time", "DateStrLen"))
        v_times.description = "Model simulation time string"

        v_xlat = nc.createVariable("XLAT", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_xlat.FieldType = np.int32(104)
        v_xlat.MemoryOrder = "XY "
        v_xlat.description = "LATITUDE, SOUTH IS NEGATIVE"
        v_xlat.units = "degree_north"
        v_xlat.stagger = ""

        v_xlong = nc.createVariable("XLONG", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_xlong.FieldType = np.int32(104)
        v_xlong.MemoryOrder = "XY "
        v_xlong.description = "LONGITUDE, WEST IS NEGATIVE"
        v_xlong.units = "degree_east"
        v_xlong.stagger = ""

        v_cosa = nc.createVariable("COSALPHA", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_cosa.description = "Local cosine of map rotation"
        v_cosa.units = ""
        v_cosa.coordinates = "XLONG XLAT"

        v_sina = nc.createVariable("SINALPHA", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_sina.description = "Local sine of map rotation"
        v_sina.units = ""
        v_sina.coordinates = "XLONG XLAT"

        if not compact:
            v_znu = nc.createVariable("ZNU", "f4", ("Time", "bottom_top"), **zlib_kwargs)
            v_znu.FieldType = np.int32(104)
            v_znu.MemoryOrder = "Z  "
            v_znu.description = "eta values on half (mass) levels"
            v_znu.units = ""
            v_znu.stagger = ""

            v_znw = nc.createVariable("ZNW", "f4", ("Time", "bottom_top_stag"), **zlib_kwargs)
            v_znw.FieldType = np.int32(104)
            v_znw.MemoryOrder = "Z  "
            v_znw.description = "eta values on full (w) levels"
            v_znw.units = ""
            v_znw.stagger = "Z"

        # 4. Surface & 2D Diagnostic Variables
        v_hgt = nc.createVariable("HGT", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_hgt.description = "Terrain Height"
        v_hgt.units = "m"
        v_hgt.coordinates = "XLONG XLAT"

        v_psfc = nc.createVariable("PSFC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_psfc.description = "SFC PRESSURE"
        v_psfc.units = "Pa"
        v_psfc.coordinates = "XLONG XLAT"

        if not compact:
            v_mslp = nc.createVariable("MSLP", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_mslp.description = "Mean Sea Level Pressure"
            v_mslp.units = "hPa"
            v_mslp.coordinates = "XLONG XLAT"

        v_t2 = nc.createVariable("T2", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_t2.description = "TEMP at 2 M"
        v_t2.units = "K"
        v_t2.coordinates = "XLONG XLAT"

        v_q2 = nc.createVariable("Q2", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_q2.description = "QV at 2 M"
        v_q2.units = "kg kg-1"
        v_q2.coordinates = "XLONG XLAT"

        v_u10 = nc.createVariable("U10", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_u10.description = "U at 10 M"
        v_u10.units = "m s-1"
        v_u10.coordinates = "XLONG XLAT"

        v_v10 = nc.createVariable("V10", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_v10.description = "V at 10 M"
        v_v10.units = "m s-1"
        v_v10.coordinates = "XLONG XLAT"

        v_tsk = nc.createVariable("TSK", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_tsk.description = "SURFACE SKIN TEMPERATURE"
        v_tsk.units = "K"
        v_tsk.coordinates = "XLONG XLAT"

        if not compact:
            v_sst = nc.createVariable("SST", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_sst.description = "SEA SURFACE TEMPERATURE"
            v_sst.units = "K"
            v_sst.coordinates = "XLONG XLAT"

            v_mapfac = nc.createVariable("MAPFAC_M", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_mapfac.description = "Map scale factor on mass grid"
            v_mapfac.units = ""
            v_mapfac.coordinates = "XLONG XLAT"

            v_landmask = nc.createVariable("LANDMASK", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_landmask.description = "LAND MASK (1 FOR LAND, 0 FOR WATER)"
            v_landmask.units = ""
            v_landmask.coordinates = "XLONG XLAT"

            v_xland = nc.createVariable("XLAND", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_xland.description = "LAND MASK (1 FOR LAND, 2 FOR WATER)"
            v_xland.units = ""
            v_xland.coordinates = "XLONG XLAT"

            v_lu = nc.createVariable("LU_INDEX", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_lu.description = "LAND USE CATEGORY (MODIS-IGBP 1-20)"
            v_lu.units = ""
            v_lu.coordinates = "XLONG XLAT"

            v_isl = nc.createVariable("ISLTYP", "i4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_isl.description = "DOMINANT SOIL CATEGORY (USDA 1-12)"
            v_isl.units = ""
            v_isl.coordinates = "XLONG XLAT"

        v_pblh = nc.createVariable("PBLH", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_pblh.description = "PBL HEIGHT"
        v_pblh.units = "m"
        v_pblh.coordinates = "XLONG XLAT"

        v_rainnc = nc.createVariable("RAINNC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_rainnc.description = "ACCUMULATED TOTAL GRID SCALE PRECIPITATION"
        v_rainnc.units = "mm"
        v_rainnc.coordinates = "XLONG XLAT"

        v_rainc = nc.createVariable("RAINC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_rainc.description = "ACCUMULATED TOTAL CUMULUS PRECIPITATION"
        v_rainc.units = "mm"
        v_rainc.coordinates = "XLONG XLAT"

        v_snownc = nc.createVariable("SNOWNC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_snownc.description = "ACCUMULATED TOTAL GRID SNOW"
        v_snownc.units = "mm"
        v_snownc.coordinates = "XLONG XLAT"

        v_graupnc = nc.createVariable("GRAUPELNC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_graupnc.description = "ACCUMULATED TOTAL GRID GRAUPEL"
        v_graupnc.units = "mm"
        v_graupnc.coordinates = "XLONG XLAT"

        v_hailnc = nc.createVariable("HAILNC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_hailnc.description = "ACCUMULATED TOTAL GRID HAIL"
        v_hailnc.units = "mm"
        v_hailnc.coordinates = "XLONG XLAT"

        v_fzrain = nc.createVariable("FZRAINNC", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_fzrain.description = "ACCUMULATED FREEZING RAIN"
        v_fzrain.units = "mm"
        v_fzrain.coordinates = "XLONG XLAT"

        v_sr = nc.createVariable("SR", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_sr.description = "FRACTION OF FROZEN PRECIPITATION"
        v_sr.units = ""
        v_sr.coordinates = "XLONG XLAT"

        v_hmk1 = nc.createVariable("HAIL_MAXK1", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_hmk1.description = "MAX SIMULATED HAIL DIAMETER AT SURFACE"
        v_hmk1.units = "m"
        v_hmk1.coordinates = "XLONG XLAT"

        v_hm2d = nc.createVariable("HAIL_MAX2D", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_hm2d.description = "MAX SIMULATED HAIL DIAMETER IN COLUMN"
        v_hm2d.units = "m"
        v_hm2d.coordinates = "XLONG XLAT"

        v_uh = nc.createVariable("UP_HELI_MAX", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_uh.description = "MAX 2-5 KM AGL UPDRAFT HELICITY OVER OUTPUT INTERVAL"
        v_uh.units = "m2 s-2"
        v_uh.coordinates = "XLONG XLAT"

        v_uh02 = nc.createVariable("UP_HELI_MAX02", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_uh02.description = "MAX 0-2 KM AGL LOW-LEVEL UPDRAFT HELICITY OVER OUTPUT INTERVAL"
        v_uh02.units = "m2 s-2"
        v_uh02.coordinates = "XLONG XLAT"

        v_vort = nc.createVariable("VORT_MAX_02KM", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_vort.description = "MAX 0-2 KM AGL UPDRAFT-GATED CYCLONIC VORTICITY OVER OUTPUT INTERVAL"
        v_vort.units = "1e-3 s-1"
        v_vort.coordinates = "XLONG XLAT"

        if not compact:
            v_snow = nc.createVariable("SNOW", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_snow.description = "SNOW WATER EQUIVALENT"
            v_snow.units = "kg m-2"
            v_snow.coordinates = "XLONG XLAT"

        v_snowh = nc.createVariable("SNOWH", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
        v_snowh.description = "PHYSICAL SNOW DEPTH"
        v_snowh.units = "m"
        v_snowh.coordinates = "XLONG XLAT"

        if not compact:
            v_canwat = nc.createVariable("CANWAT", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_canwat.description = "CANOPY WATER"
            v_canwat.units = "kg m-2"
            v_canwat.coordinates = "XLONG XLAT"

            v_albedo = nc.createVariable("ALBEDO", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_albedo.description = "SURFACE ALBEDO"
            v_albedo.units = ""
            v_albedo.coordinates = "XLONG XLAT"

            v_hfx = nc.createVariable("HFX", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_hfx.description = "UPWARD HEAT FLUX AT THE SURFACE"
            v_hfx.units = "W m-2"
            v_hfx.coordinates = "XLONG XLAT"

            v_lh = nc.createVariable("LH", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_lh.description = "UPWARD LATENT HEAT FLUX AT THE SURFACE"
            v_lh.units = "W m-2"
            v_lh.coordinates = "XLONG XLAT"

            v_ust = nc.createVariable("UST", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_ust.description = "U* IN SIMILARITY THEORY"
            v_ust.units = "m s-1"
            v_ust.coordinates = "XLONG XLAT"

            # Multi-layer Soil Variables (6 layers)
            v_zs = nc.createVariable("ZS", "f4", ("soil_layers_stag",))
            v_zs.description = "DEPTHS OF CENTERS OF SOIL LAYERS"
            v_zs.units = "m"
            v_zs[:] = self.soil_z_mid

            v_dzs = nc.createVariable("DZS", "f4", ("soil_layers_stag",))
            v_dzs.description = "THICKNESSES OF SOIL LAYERS"
            v_dzs.units = "m"
            v_dzs[:] = self.soil_dz

            v_tslb = nc.createVariable("TSLB", "f4", ("Time", "soil_layers_stag", "south_north", "west_east"), **kw_soil)
            v_tslb.description = "SOIL TEMPERATURE"
            v_tslb.units = "K"
            v_tslb.coordinates = "XLONG XLAT"

            v_smois = nc.createVariable("SMOIS", "f4", ("Time", "soil_layers_stag", "south_north", "west_east"), **kw_soil)
            v_smois.description = "SOIL MOISTURE"
            v_smois.units = "m3 m-3"
            v_smois.coordinates = "XLONG XLAT"

        # 5. 3D Prognostic & Diagnostic Variables
        v_u = nc.createVariable("U", "f4", ("Time", "bottom_top", "south_north", "west_east_stag"), **kw_3d_u)
        v_u.FieldType = np.int32(104)
        v_u.MemoryOrder = "XYZ"
        v_u.description = "x-wind component"
        v_u.units = "m s-1"
        v_u.stagger = "X"

        v_v = nc.createVariable("V", "f4", ("Time", "bottom_top", "south_north_stag", "west_east"), **kw_3d_v)
        v_v.FieldType = np.int32(104)
        v_v.MemoryOrder = "XYZ"
        v_v.description = "y-wind component"
        v_v.units = "m s-1"
        v_v.stagger = "Y"

        v_w = nc.createVariable("W", "f4", ("Time", "bottom_top_stag", "south_north", "west_east"), **kw_3d_w)
        v_w.FieldType = np.int32(104)
        v_w.MemoryOrder = "XYZ"
        v_w.description = "z-wind component"
        v_w.units = "m s-1"
        v_w.stagger = "Z"

        v_ph = nc.createVariable("PH", "f4", ("Time", "bottom_top_stag", "south_north", "west_east"), **kw_3d_w)
        v_ph.FieldType = np.int32(104)
        v_ph.MemoryOrder = "XYZ"
        v_ph.description = "perturbation geopotential"
        v_ph.units = "m2 s-2"
        v_ph.stagger = "Z"

        v_phb = nc.createVariable("PHB", "f4", ("Time", "bottom_top_stag", "south_north", "west_east"), **kw_3d_w)
        v_phb.FieldType = np.int32(104)
        v_phb.MemoryOrder = "XYZ"
        v_phb.description = "base-state geopotential"
        v_phb.units = "m2 s-2"
        v_phb.stagger = "Z"

        v_p = nc.createVariable("P", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_p.FieldType = np.int32(104)
        v_p.MemoryOrder = "XYZ"
        v_p.description = "perturbation pressure"
        v_p.units = "Pa"
        v_p.stagger = ""

        v_pb = nc.createVariable("PB", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_pb.FieldType = np.int32(104)
        v_pb.MemoryOrder = "XYZ"
        v_pb.description = "BASE STATE PRESSURE"
        v_pb.units = "Pa"
        v_pb.stagger = ""

        if not compact:
            v_qke = nc.createVariable("QKE", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
            v_qke.FieldType = np.int32(104)
            v_qke.MemoryOrder = "XYZ"
            v_qke.description = "2*TKE from PBL scheme"
            v_qke.units = "m2 s-2"
            v_qke.stagger = ""
            v_qke.coordinates = "XLONG XLAT"

        v_t = nc.createVariable("T", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_t.FieldType = np.int32(104)
        v_t.MemoryOrder = "XYZ"
        v_t.description = "perturbation potential temperature (theta-t0)"
        v_t.units = "K"
        v_t.stagger = ""

        v_qv = nc.createVariable("QVAPOR", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qv.FieldType = np.int32(104)
        v_qv.MemoryOrder = "XYZ"
        v_qv.description = "Water vapor mixing ratio"
        v_qv.units = "kg kg-1"
        v_qv.stagger = ""

        # Microphysics placeholders for full viewer compatibility (MDBZ, SIRS)
        v_qc = nc.createVariable("QCLOUD", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qc.description = "Cloud water mixing ratio"
        v_qc.units = "kg kg-1"

        v_qi = nc.createVariable("QICE", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qi.description = "Ice mixing ratio"
        v_qi.units = "kg kg-1"

        v_qr = nc.createVariable("QRAIN", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qr.description = "Rain water mixing ratio"
        v_qr.units = "kg kg-1"

        v_qs = nc.createVariable("QSNOW", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qs.description = "Snow mixing ratio"
        v_qs.units = "kg kg-1"

        v_qg = nc.createVariable("QGRAUP", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_qg.description = "Graupel mixing ratio"
        v_qg.units = "kg kg-1"

        if not compact:
            v_qh = nc.createVariable("QHAIL", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
            v_qh.description = "Hail mixing ratio"
            v_qh.units = "kg kg-1"

        v_refl = nc.createVariable("REFL_10CM", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_refl.description = "Radar reflectivity (10 cm)"
        v_refl.units = "dBz"

        # Radiation & Cloud Diagnostics (RRTMG)
        if not compact:
            v_swd = nc.createVariable("SWDOWN", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_swd.description = "DOWNWARD SHORT WAVE FLUX AT GROUND SURFACE"
            v_swd.units = "W m-2"

            v_glw = nc.createVariable("GLW", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_glw.description = "DOWNWARD LONG WAVE FLUX AT GROUND SURFACE"
            v_glw.units = "W m-2"

            v_gsw = nc.createVariable("GSW", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_gsw.description = "NET SHORT WAVE FLUX AT GROUND SURFACE"
            v_gsw.units = "W m-2"

            v_olr = nc.createVariable("OLR", "f4", ("Time", "south_north", "west_east"), **zlib_kwargs)
            v_olr.description = "TOA OUTGOING LONG WAVE"
            v_olr.units = "W m-2"

        v_cldfra = nc.createVariable("CLDFRA", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
        v_cldfra.description = "CLOUD FRACTION"
        v_cldfra.units = ""

        if not compact:
            v_rth = nc.createVariable("RTHRATEN", "f4", ("Time", "bottom_top", "south_north", "west_east"), **kw_3d_m)
            v_rth.description = "COUPLED THETA TENDENCY DUE TO RADIATION"
            v_rth.units = "K s-1"

        # Disable libhdf5 per-variable 64 MiB default chunk caches across all chunked variables
        for var in nc.variables.values():
            if var.chunking() not in (None, "contiguous"):
                var.set_var_chunk_cache(0, 1, 0.0)

        return nc

    def write_frame(
        self,
        nc,
        time_index,
        time_str,
        # 3D Prognostic fields
        u,
        v,
        w,
        theta,
        p_prime,
        p_base,
        qv,
        # 3D Geometric metrics
        z_3d_w,
        # 2D Static coordinates & metrics
        lat,
        lon,
        zs,
        landmask,
        mapfac,
        # 2D Surface diagnostics
        psfc,
        t2m,
        q2m,
        u10m,
        v10m,
        tsurf=None,
        mslp=None,
        rainnc=None,
        rainc=None,
        snownc=None,
        graupelnc=None,
        hailnc=None,
        fzrainnc=None,
        sr=None,
        hail_maxk1=None,
        hail_max2d=None,
        up_heli_max=None,
        up_heli_max02=None,
        vort_max_02km=None,
        pblh=None,
        tslb=None,
        smois=None,
        hfx=None,
        lh=None,
        ustar=None,
        qke=None,
        snow=None,
        snowh=None,
        canwat=None,
        albedo=None,
        qcloud=None,
        qrain=None,
        qice=None,
        qsnow=None,
        qgraup=None,
        qhail=None,
        refl_10cm=None,
        swdown=None,
        glw=None,
        gsw=None,
        olr=None,
        cldfra=None,
        rthraten=None
    ):
        """
        Writes a complete time slice into the initialized NetCDF file.
        Staggers U and V along X and Y according to Arakawa C-grid conventions.
        """
        # 1. Format Time string
        time_bytes = np.array(list(time_str.ljust(19)[:19]), dtype="S1")
        nc.variables["Times"][time_index, :] = time_bytes

        # 2. Coordinates
        lat_arr = self._slice_interior_2d(lat)
        lon_arr = self._slice_interior_2d(lon)
        nc.variables["XLAT"][time_index, :, :] = lat_arr
        nc.variables["XLONG"][time_index, :, :] = lon_arr

        nc.variables["ZNU"][time_index, :] = self.vcoord.znu.astype(np.float32)
        nc.variables["ZNW"][time_index, :] = self.vcoord.znw.astype(np.float32)

        # 3. Static & Surface 2D
        zs_arr = self._slice_interior_2d(zs)
        nc.variables["HGT"][time_index, :, :] = zs_arr

        lm_arr = self._slice_interior_2d(landmask)
        nc.variables["LANDMASK"][time_index, :, :] = lm_arr
        xland_arr = np.where(lm_arr >= 0.5, 1.0, 2.0).astype(np.float32)
        nc.variables["XLAND"][time_index, :, :] = xland_arr

        mf_arr = self._slice_interior_2d(mapfac)
        nc.variables["MAPFAC_M"][time_index, :, :] = mf_arr

        psfc_arr = self._slice_interior_2d(psfc)
        nc.variables["PSFC"][time_index, :, :] = psfc_arr

        t2m_arr = self._slice_interior_2d(t2m)
        nc.variables["T2"][time_index, :, :] = t2m_arr

        q2m_arr = self._slice_interior_2d(q2m)
        nc.variables["Q2"][time_index, :, :] = q2m_arr

        u10m_arr = self._slice_interior_2d(u10m)
        nc.variables["U10"][time_index, :, :] = u10m_arr

        v10m_arr = self._slice_interior_2d(v10m)
        nc.variables["V10"][time_index, :, :] = v10m_arr

        if tsurf is not None:
            tsk_arr = self._slice_interior_2d(tsurf)
        else:
            tsk_arr = t2m_arr
        nc.variables["TSK"][time_index, :, :] = tsk_arr
        nc.variables["SST"][time_index, :, :] = tsk_arr

        # MSLP computation if not explicitly provided
        if mslp is not None:
            nc.variables["MSLP"][time_index, :, :] = self._slice_interior_2d(mslp)
        else:
            # Standard hypsometric reduction to sea level
            # Tv_sfc = T2m * (1 + 0.608 * Q2m)
            # T_mean = Tv_sfc + 0.5 * 0.0065 * zs
            # P_msl = PSFC * exp(g * zs / (Rd * T_mean))
            tv = t2m_arr * (1.0 + 0.608 * q2m_arr)
            t_mean = tv + 0.5 * 0.0065 * zs_arr
            mslp_calc = (psfc_arr * np.exp((GRAV * zs_arr) / (RD * t_mean))) / 100.0 # hPa
            nc.variables["MSLP"][time_index, :, :] = mslp_calc.astype(np.float32)

        # Precipitation & PBLH
        if rainnc is not None:
            nc.variables["RAINNC"][time_index, :, :] = self._slice_interior_2d(rainnc)
        else:
            nc.variables["RAINNC"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if rainc is not None:
            nc.variables["RAINC"][time_index, :, :] = self._slice_interior_2d(rainc)
        else:
            nc.variables["RAINC"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if snownc is not None:
            nc.variables["SNOWNC"][time_index, :, :] = self._slice_interior_2d(snownc)
        else:
            nc.variables["SNOWNC"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if graupelnc is not None:
            nc.variables["GRAUPELNC"][time_index, :, :] = self._slice_interior_2d(graupelnc)
        else:
            nc.variables["GRAUPELNC"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if hailnc is not None:
            nc.variables["HAILNC"][time_index, :, :] = self._slice_interior_2d(hailnc)
        else:
            nc.variables["HAILNC"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if pblh is not None:
            nc.variables["PBLH"][time_index, :, :] = self._slice_interior_2d(pblh)
        else:
            nc.variables["PBLH"][time_index, :, :] = np.full((self.ny, self.nx), 500.0, dtype=np.float32)

        # Surface Fluxes & Drag
        if hfx is not None:
            nc.variables["HFX"][time_index, :, :] = self._slice_interior_2d(hfx)
        else:
            nc.variables["HFX"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if lh is not None:
            nc.variables["LH"][time_index, :, :] = self._slice_interior_2d(lh)
        else:
            nc.variables["LH"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if ustar is not None:
            nc.variables["UST"][time_index, :, :] = self._slice_interior_2d(ustar)
        else:
            nc.variables["UST"][time_index, :, :] = np.full((self.ny, self.nx), 0.1, dtype=np.float32)

        # Full LSM Snow and Canopy states
        if snow is not None:
            nc.variables["SNOW"][time_index, :, :] = self._slice_interior_2d(snow)
        else:
            nc.variables["SNOW"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if snowh is not None:
            nc.variables["SNOWH"][time_index, :, :] = self._slice_interior_2d(snowh)
        else:
            nc.variables["SNOWH"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if canwat is not None:
            nc.variables["CANWAT"][time_index, :, :] = self._slice_interior_2d(canwat)
        else:
            nc.variables["CANWAT"][time_index, :, :] = np.zeros((self.ny, self.nx), dtype=np.float32)

        if albedo is not None:
            nc.variables["ALBEDO"][time_index, :, :] = self._slice_interior_2d(albedo)
        else:
            nc.variables["ALBEDO"][time_index, :, :] = np.full((self.ny, self.nx), 0.18, dtype=np.float32)

        # Multi-layer Soil States (6 layers)
        if tslb is not None:
            nc.variables["TSLB"][time_index, :, :, :] = self._slice_interior_soil_3d(tslb)
        if smois is not None:
            nc.variables["SMOIS"][time_index, :, :, :] = self._slice_interior_soil_3d(smois)

        # 4. 3D Mass Fields (59 layers)
        p_pert_arr = self._slice_interior_3d_mass(p_prime, nlevels=self.nz - 1)
        nc.variables["P"][time_index, :, :, :] = p_pert_arr

        p_base_arr = self._slice_interior_3d_mass(p_base, nlevels=self.nz - 1)
        nc.variables["PB"][time_index, :, :, :] = p_base_arr

        theta_arr = self._slice_interior_3d_mass(theta, nlevels=self.nz - 1)
        nc.variables["T"][time_index, :, :, :] = (theta_arr - 300.0).astype(np.float32)

        qv_arr = self._slice_interior_3d_mass(qv, nlevels=self.nz - 1)
        nc.variables["QVAPOR"][time_index, :, :, :] = qv_arr

        # TKE / QKE from 1.5-order PBL scheme
        if qke is not None:
            nc.variables["QKE"][time_index, :, :, :] = self._slice_interior_3d_mass(qke, nlevels=self.nz - 1)
        else:
            nc.variables["QKE"][time_index, :, :, :] = np.full((self.nz - 1, self.ny, self.nx), 0.1, dtype=np.float32)

        # Microphysics Hydrometeors and Radar Reflectivity
        zero_3d = np.zeros((self.nz - 1, self.ny, self.nx), dtype=np.float32)
        if qcloud is not None:
            nc.variables["QCLOUD"][time_index, :, :, :] = self._slice_interior_3d_mass(qcloud, nlevels=self.nz - 1)
        else:
            nc.variables["QCLOUD"][time_index, :, :, :] = zero_3d

        if qrain is not None:
            nc.variables["QRAIN"][time_index, :, :, :] = self._slice_interior_3d_mass(qrain, nlevels=self.nz - 1)
        else:
            nc.variables["QRAIN"][time_index, :, :, :] = zero_3d

        if qice is not None:
            nc.variables["QICE"][time_index, :, :, :] = self._slice_interior_3d_mass(qice, nlevels=self.nz - 1)
        else:
            nc.variables["QICE"][time_index, :, :, :] = zero_3d

        if qsnow is not None:
            nc.variables["QSNOW"][time_index, :, :, :] = self._slice_interior_3d_mass(qsnow, nlevels=self.nz - 1)
        else:
            nc.variables["QSNOW"][time_index, :, :, :] = zero_3d

        if qgraup is not None:
            nc.variables["QGRAUP"][time_index, :, :, :] = self._slice_interior_3d_mass(qgraup, nlevels=self.nz - 1)
        else:
            nc.variables["QGRAUP"][time_index, :, :, :] = zero_3d

        if qhail is not None:
            nc.variables["QHAIL"][time_index, :, :, :] = self._slice_interior_3d_mass(qhail, nlevels=self.nz - 1)
        else:
            nc.variables["QHAIL"][time_index, :, :, :] = zero_3d

        if refl_10cm is not None:
            nc.variables["REFL_10CM"][time_index, :, :, :] = self._slice_interior_3d_mass(refl_10cm, nlevels=self.nz - 1)
        else:
            nc.variables["REFL_10CM"][time_index, :, :, :] = np.full_like(zero_3d, -30.0)

        # Radiation & Cloud Diagnostics
        zero_2d = np.zeros((self.ny, self.nx), dtype=np.float32)
        swd_arr = self._slice_interior_2d(swdown) if swdown is not None else zero_2d
        nc.variables["SWDOWN"][time_index, :, :] = swd_arr

        if glw is not None:
            nc.variables["GLW"][time_index, :, :] = self._slice_interior_2d(glw)
        else:
            nc.variables["GLW"][time_index, :, :] = zero_2d

        if gsw is not None:
            nc.variables["GSW"][time_index, :, :] = self._slice_interior_2d(gsw)
        elif swdown is not None and albedo is not None:
            alb_arr = self._slice_interior_2d(albedo)
            nc.variables["GSW"][time_index, :, :] = ((1.0 - alb_arr) * swd_arr).astype(np.float32)
        else:
            nc.variables["GSW"][time_index, :, :] = zero_2d

        if olr is not None:
            nc.variables["OLR"][time_index, :, :] = self._slice_interior_2d(olr)
        else:
            nc.variables["OLR"][time_index, :, :] = zero_2d

        if cldfra is not None:
            nc.variables["CLDFRA"][time_index, :, :, :] = self._slice_interior_3d_mass(cldfra, nlevels=self.nz - 1)
        else:
            nc.variables["CLDFRA"][time_index, :, :, :] = zero_3d

        if rthraten is not None:
            nc.variables["RTHRATEN"][time_index, :, :, :] = self._slice_interior_3d_mass(rthraten, nlevels=self.nz - 1)
        else:
            nc.variables["RTHRATEN"][time_index, :, :, :] = zero_3d

        # 5. Staggered Fields
        # Interface Geopotential (60 interfaces)
        z3d_narr = self._to_numpy(z_3d_w)
        if z3d_narr.ndim == 1:
            z3d_narr = z3d_narr.reshape((self.nz, NY_STRIDE, NX_STRIDE))
        z_w_int = z3d_narr[:self.nz, self.halo : self.halo + self.ny, self.halo : self.halo + self.nx].astype(np.float32)
        phb_arr = GRAV * z_w_int
        nc.variables["PHB"][time_index, :, :, :] = phb_arr
        nc.variables["PH"][time_index, :, :, :] = np.zeros_like(phb_arr)

        # W wind on 60 interfaces
        w_narr = self._to_numpy(w)
        if w_narr.ndim == 1:
            w_narr = w_narr.reshape((self.nz, NY_STRIDE, NX_STRIDE))
        w_stag = w_narr[:self.nz, self.halo : self.halo + self.ny, self.halo : self.halo + self.nx].astype(np.float32)
        nc.variables["W"][time_index, :, :, :] = w_stag

        # U wind staggered in X (801 points in west_east)
        u_narr = self._to_numpy(u)
        if u_narr.ndim == 1:
            u_narr = u_narr.reshape((self.nz, NY_STRIDE, NX_STRIDE))
        # Interior staggered U at cell faces: 0.5 * (u[i] + u[i+1])
        # x-indices: halo - 1 to halo + nx
        u_stag = 0.5 * (
            u_narr[:self.nz - 1, self.halo : self.halo + self.ny, self.halo - 1 : self.halo + self.nx] +
            u_narr[:self.nz - 1, self.halo : self.halo + self.ny, self.halo : self.halo + self.nx + 1]
        ).astype(np.float32)
        nc.variables["U"][time_index, :, :, :] = u_stag

        # V wind staggered in Y (701 points in south_north)
        v_narr = self._to_numpy(v)
        if v_narr.ndim == 1:
            v_narr = v_narr.reshape((self.nz, NY_STRIDE, NX_STRIDE))
        # Interior staggered V at cell faces: 0.5 * (v[j] + v[j+1])
        # y-indices: halo - 1 to halo + ny
        v_stag = 0.5 * (
            v_narr[:self.nz - 1, self.halo - 1 : self.halo + self.ny, self.halo : self.halo + self.nx] +
            v_narr[:self.nz - 1, self.halo : self.halo + self.ny + 1, self.halo : self.halo + self.nx]
        ).astype(np.float32)
        nc.variables["V"][time_index, :, :, :] = v_stag

    def export_simulation(self, filepath, time_records, static_data, compress=True):
        """
        Convenience function to export a full multi-step simulation trajectory.
        `time_records`: list of dicts with (time_str, u, v, w, theta, p_prime, p_base, qv, psfc, t2m, q2m, u10m, v10m, ...)
        `static_data`: dict with (lat, lon, zs, landmask, mapfac, z_3d_w)
        """
        start_date = time_records[0]["time_str"] if time_records else "2026-11-10_00:00:00"
        nc = self.create_dataset(filepath, start_date=start_date, compress=compress)
        try:
            for ti, rec in enumerate(time_records):
                self.write_frame(
                    nc=nc,
                    time_index=ti,
                    time_str=rec["time_str"],
                    u=rec["u"],
                    v=rec["v"],
                    w=rec["w"],
                    theta=rec["theta"],
                    p_prime=rec["p_prime"],
                    p_base=rec["p_base"],
                    qv=rec["qv"],
                    z_3d_w=static_data["z_3d_w"],
                    lat=static_data["lat"],
                    lon=static_data["lon"],
                    zs=static_data["zs"],
                    landmask=static_data["landmask"],
                    mapfac=static_data["mapfac"],
                    psfc=rec["psfc"],
                    t2m=rec["t2m"],
                    q2m=rec["q2m"],
                    u10m=rec["u10m"],
                    v10m=rec["v10m"],
                    tsurf=rec.get("tsurf"),
                    mslp=rec.get("mslp"),
                    rainnc=rec.get("rainnc"),
                    rainc=rec.get("rainc"),
                    snownc=rec.get("snownc"),
                    pblh=rec.get("pblh"),
                    tslb=rec.get("tslb"),
                    smois=rec.get("smois"),
                    hfx=rec.get("hfx"),
                    lh=rec.get("lh"),
                    ustar=rec.get("ustar"),
                    qke=rec.get("qke"),
                    snow=rec.get("snow"),
                    snowh=rec.get("snowh"),
                    canwat=rec.get("canwat"),
                    albedo=rec.get("albedo"),
                    qcloud=rec.get("qcloud"),
                    qrain=rec.get("qrain"),
                    qice=rec.get("qice"),
                    qsnow=rec.get("qsnow"),
                    qgraup=rec.get("qgraup"),
                    qhail=rec.get("qhail"),
                    graupelnc=rec.get("graupelnc"),
                    hailnc=rec.get("hailnc"),
                    refl_10cm=rec.get("refl_10cm"),
                    swdown=rec.get("swdown"),
                    glw=rec.get("glw"),
                    gsw=rec.get("gsw"),
                    olr=rec.get("olr"),
                    cldfra=rec.get("cldfra"),
                    rthraten=rec.get("rthraten")
                )
        finally:
            nc.close()
        print(f"WRF NetCDF export complete: {filepath} ({os.path.getsize(filepath) / (1024*1024):.1f} MB)")

    def open_stream(self, filepath, start_date, static_data, compress=True, async_io=True, compact=False):
        """
        Opens a streaming NetCDF writer that writes one timestep directly to disk at
        append time, eliminating multi-GB host-RAM frame accumulation (~18 GB -> ~2-3 GB).
        When async_io=True, snapshots GPU->CPU in <0.5s with ZERO extra VRAM and overlaps
        HDF5/zlib compression + SSD I/O on a single background thread so GPU never stalls.
        """
        return StreamingWRFWriter(
            self, filepath, start_date, static_data, compress=compress, async_io=async_io, compact=compact
        )


class StreamingWRFWriter:
    """
    Zero-accumulation streaming NetCDF writer with optional zero-VRAM async I/O pipelining.
    Caches static 2D/3D fields once and reuses a single set of preallocated host buffers
    across every appended timestep so memory stays O(1) regardless of simulation length.
    """

    def __init__(self, writer: WRFNetCDFWriter, filepath, start_date, static_data, compress=True, async_io=True, compact=False):
        self.writer = writer
        self.filepath = Path(filepath)
        self.compact = bool(compact)
        self.nc = writer.create_dataset(self.filepath, start_date=start_date, compress=compress, compact=self.compact)
        self.time_index = 0
        self.async_io = bool(async_io)

        nx, ny, nz, halo = writer.nx, writer.ny, writer.nz, writer.halo
        nlev = nz - 1
        nsoil = writer.nsoil

        # Pre-slice & cache static invariants once
        self.lat = np.ascontiguousarray(writer._slice_interior_2d(static_data["lat"]))
        self.lon = np.ascontiguousarray(writer._slice_interior_2d(static_data["lon"]))
        self.zs = np.ascontiguousarray(writer._slice_interior_2d(static_data["zs"]))
        self.landmask = np.ascontiguousarray(writer._slice_interior_2d(static_data["landmask"]))
        self.xland = np.ascontiguousarray(np.where(self.landmask >= 0.5, 1.0, 2.0).astype(np.float32))
        self.lu_index = (
            np.ascontiguousarray(writer._slice_interior_2d(static_data["lu_index"]))
            if static_data.get("lu_index") is not None
            else np.where(self.landmask >= 0.5, 12.0, 17.0).astype(np.float32)
        )
        self.isltyp = (
            np.ascontiguousarray(np.rint(writer._slice_interior_2d(static_data["soil_type"])).astype(np.int32))
            if static_data.get("soil_type") is not None
            else np.where(self.landmask >= 0.5, 4, 14).astype(np.int32)
        )
        self.mapfac = np.ascontiguousarray(writer._slice_interior_2d(static_data["mapfac"]))
        # Exact Lambert Conformal rotation cosines/sines in WRF uvmet convention
        t1, t2 = np.radians(TRUELAT1), np.radians(TRUELAT2)
        if abs(t1 - t2) < 1e-7:
            n_cone = float(np.sin(t1))
        else:
            n_cone = float(
                np.log(np.cos(t1) / np.cos(t2))
                / np.log(np.tan(0.25 * np.pi + 0.5 * t2) / np.tan(0.25 * np.pi + 0.5 * t1))
            )
        alpha = n_cone * np.radians(self.lon.astype(np.float64) - float(STAND_LON))
        self.cosalpha = np.ascontiguousarray(np.cos(alpha), dtype=np.float32)
        self.sinalpha = np.ascontiguousarray(-np.sin(alpha), dtype=np.float32)
        self.znu = writer.vcoord.znu.astype(np.float32)
        self.znw = writer.vcoord.znw.astype(np.float32)

        self.zero_2d = np.zeros((ny, nx), dtype=np.float32)
        self.z3d_w_src = static_data["z_3d_w"]

        # Precompute time-invariant PHB, PB, and zero PH on CPU once (saves 3 GPU copies/frame!)
        self.static_phb = np.empty((nz, ny, nx), dtype=np.float32)
        self._copy_interior_3d(self.z3d_w_src, self.static_phb, nlevels=nz, scale=GRAV)
        self.zero_w = np.zeros((nz, ny, nx), dtype=np.float32)
        self.static_pb = None
        if "p_base" in static_data and static_data["p_base"] is not None:
            self.static_pb = np.empty((nlev, ny, nx), dtype=np.float32)
            self._copy_interior_3d(static_data["p_base"], self.static_pb, nlevels=nlev)

        # Reusable single-frame host buffers (zero extra GPU VRAM)
        max_3d_elems = max(nz * ny * nx, nlev * ny * (nx + 1), nlev * (ny + 1) * nx)
        self._raw_3d = np.empty(max_3d_elems, dtype=np.float32)
        self.buf_2d = np.empty((ny, nx), dtype=np.float32)
        self.buf_2d_b = np.empty((ny, nx), dtype=np.float32)
        self.buf_soil = np.empty((nsoil, ny, nx), dtype=np.float32)
        self.buf_3d = self._raw_3d[: nlev * ny * nx].reshape((nlev, ny, nx))
        self.buf_w = self._raw_3d[: nz * ny * nx].reshape((nz, ny, nx))
        self.buf_u = self._raw_3d[: nlev * ny * (nx + 1)].reshape((nlev, ny, nx + 1))
        self.buf_v = self._raw_3d[: nlev * (ny + 1) * nx].reshape((nlev, ny + 1, nx))

        # Background I/O worker + single reusable O(1) CPU staging slot (~2.1 GB host RAM, 0 B extra VRAM)
        self._io_executor = ThreadPoolExecutor(max_workers=1) if self.async_io else None
        self._io_future = None
        self._stage = None
        if self.async_io:
            v2_all = (
                "PSFC", "T2", "TSK", "Q2", "U10", "V10",
                "RAINNC", "RAINC", "SNOWNC", "GRAUPELNC", "HAILNC",
                "FZRAINNC", "SR", "HAIL_MAXK1", "HAIL_MAX2D", "UP_HELI_MAX", "UP_HELI_MAX02", "VORT_MAX_02KM",
                "HFX", "LH", "SNOW", "SNOWH", "CANWAT", "GLW", "OLR",
                "PBLH", "UST", "SWDOWN", "ALBEDO", "GSW", "MSLP_IN",
            )
            v3_all = (
                "P", "T", "QVAPOR", "QKE",
                "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QHAIL",
                "CLDFRA", "RTHRATEN", "REFL_10CM",
            )
            self._stage = {
                "2d": {k: np.empty((ny, nx), dtype=np.float32) for k in v2_all if (k in self.nc.variables or k == "MSLP_IN")},
                "soil": {
                    k: np.empty((nsoil, ny, nx), dtype=np.float32) for k in ("TSLB", "SMOIS") if k in self.nc.variables
                },
                "3d": {k: np.empty((nlev, ny, nx), dtype=np.float32) for k in v3_all if k in self.nc.variables},
                "W": np.empty((nz, ny, nx), dtype=np.float32),
                "U": np.empty((nlev, ny, nx + 1), dtype=np.float32),
                "V": np.empty((nlev, ny + 1, nx), dtype=np.float32),
            }

    def _copy_interior_2d(self, src, out_2d):
        w = self.writer
        if cp is not None and isinstance(src, cp.ndarray):
            arr = src.reshape((NY_STRIDE, NX_STRIDE)) if src.ndim == 1 else src
            if arr.shape == (NY_STRIDE, NX_STRIDE):
                sub = arr[w.halo : w.halo + w.ny, w.halo : w.halo + w.nx]
            else:
                sub = arr
            cp.ascontiguousarray(sub, dtype=cp.float32).get(out=out_2d)
        else:
            out_2d[:] = w._slice_interior_2d(src)
        return out_2d

    def _copy_interior_soil(self, src, out_soil):
        w = self.writer
        if cp is not None and isinstance(src, cp.ndarray):
            arr = src.reshape((w.nsoil, NY_STRIDE, NX_STRIDE)) if src.ndim == 1 else src
            if arr.shape == (w.nsoil, NY_STRIDE, NX_STRIDE):
                sub = arr[:, w.halo : w.halo + w.ny, w.halo : w.halo + w.nx]
            else:
                sub = arr
            cp.ascontiguousarray(sub, dtype=cp.float32).get(out=out_soil)
        else:
            out_soil[:] = w._slice_interior_soil_3d(src)
        return out_soil

    def _copy_interior_3d(self, src, out_3d, nlevels=None, offset=0.0, scale=1.0):
        w = self.writer
        if nlevels is None:
            nlevels = w.nz - 1
        if cp is not None and isinstance(src, cp.ndarray):
            arr = src.reshape((w.nz, NY_STRIDE, NX_STRIDE)) if src.ndim == 1 else src
            if arr.shape == (w.nz, NY_STRIDE, NX_STRIDE):
                sub = arr[:nlevels, w.halo : w.halo + w.ny, w.halo : w.halo + w.nx]
            else:
                sub = arr[:nlevels]
            # Stream in 12-level slabs to cap GPU scratch & pinned bounce pool at ~27 MB
            k_chunk = 12
            for k0 in range(0, nlevels, k_chunk):
                k1 = min(k0 + k_chunk, nlevels)
                cp.ascontiguousarray(sub[k0:k1], dtype=cp.float32).get(out=out_3d[k0:k1])
        else:
            out_3d[:] = w._slice_interior_3d_mass(src, nlevels=nlevels)

        if scale != 1.0:
            out_3d *= np.float32(scale)
        if offset != 0.0:
            out_3d += np.float32(offset)
        return out_3d

    def _copy_staggered_uv(self, u_src, v_src, out_u, out_v):
        w = self.writer
        nlev, h, nx, ny = w.nz - 1, w.halo, w.nx, w.ny
        k_chunk = 12
        if cp is not None and isinstance(u_src, cp.ndarray):
            u_g = u_src.reshape((w.nz, NY_STRIDE, NX_STRIDE)) if u_src.ndim == 1 else u_src
            for k0 in range(0, nlev, k_chunk):
                k1 = min(k0 + k_chunk, nlev)
                u_slab = cp.float32(0.5) * (
                    u_g[k0:k1, h : h + ny, h - 1 : h + nx] +
                    u_g[k0:k1, h : h + ny, h : h + nx + 1]
                )
                u_slab.astype(cp.float32, copy=False).get(out=out_u[k0:k1])
                del u_slab
        else:
            u_n = self.writer._to_numpy(u_src)
            if u_n.ndim == 1:
                u_n = u_n.reshape((w.nz, NY_STRIDE, NX_STRIDE))
            np.add(
                u_n[:nlev, h : h + ny, h - 1 : h + nx],
                u_n[:nlev, h : h + ny, h : h + nx + 1],
                out=out_u,
            )
            out_u *= np.float32(0.5)

        if cp is not None and isinstance(v_src, cp.ndarray):
            v_g = v_src.reshape((w.nz, NY_STRIDE, NX_STRIDE)) if v_src.ndim == 1 else v_src
            for k0 in range(0, nlev, k_chunk):
                k1 = min(k0 + k_chunk, nlev)
                v_slab = cp.float32(0.5) * (
                    v_g[k0:k1, h - 1 : h + ny, h : h + nx] +
                    v_g[k0:k1, h : h + ny + 1, h : h + nx]
                )
                v_slab.astype(cp.float32, copy=False).get(out=out_v[k0:k1])
                del v_slab
        else:
            v_n = self.writer._to_numpy(v_src)
            if v_n.ndim == 1:
                v_n = v_n.reshape((w.nz, NY_STRIDE, NX_STRIDE))
            np.add(
                v_n[:nlev, h - 1 : h + ny, h : h + nx],
                v_n[:nlev, h : h + ny + 1, h : h + nx],
                out=out_v,
            )
            out_v *= np.float32(0.5)

    def _write_staggered_uv(self, ti, u_src, v_src):
        self._copy_staggered_uv(u_src, v_src, self.buf_u, self.buf_v)
        self.nc.variables["U"][ti, :, :, :] = self.buf_u
        self.nc.variables["V"][ti, :, :, :] = self.buf_v

    def _compute_clean_mslp(self, psfc_arr, t2m_arr, q2m_arr, t_air_arr=None, q_air_arr=None, z1_arr=None):
        """
        WMO/ECMWF IFS (ppmer.f90) Shuell-capped hypsometric MSLP reduction [hPa].
        Uses lowest model free-air temperature (T_k0 + 0.0065*z1) when available instead of
        diurnal 2m skin-coupled T2m to eliminate +-1.2 hPa midday/midnight oscillations over
        elevated terrain (Alps/Carpathians/Bohemian hills), with gentle smoothing for zs > 450 m.
        """
        if t_air_arr is not None:
            q_ref = np.maximum(q_air_arr if q_air_arr is not None else q2m_arr, 0.0)
            z1_ref = z1_arr if z1_arr is not None else 15.0
            t_star = (t_air_arr + 0.0065 * z1_ref) * (1.0 + 0.608 * q_ref)
        else:
            t_star = t2m_arr * (1.0 + 0.608 * np.maximum(q2m_arr, 0.0))
        # WMO/IFS shallow cold-inversion damping below 255 K
        t_star = np.where(t_star < 255.0, 0.5 * (255.0 + t_star), t_star)
        if _gaussian_filter is not None:
            tv_sm = _gaussian_filter(t_star, sigma=2.0, mode="nearest")
            w_hi = np.clip((self.zs - 350.0) / 500.0, 0.0, 1.0)
            tv_eff = (1.0 - w_hi) * t_star + w_hi * tv_sm
        else:
            tv_eff = t_star
        # Standard Shuell sea-level temperature cap prevents warm high-plateau MSLP depressions
        t_sl = np.minimum(tv_eff + 0.0065 * self.zs, 290.5)
        t_mean = np.maximum(0.5 * (tv_eff + t_sl), 220.0)
        mslp = (psfc_arr * np.exp((GRAV * self.zs) / (RD * t_mean))) / 100.0
        if _gaussian_filter is not None:
            mslp_sm = _gaussian_filter(mslp, sigma=1.8, mode="nearest")
            w_hi = np.clip((self.zs - 450.0) / 600.0, 0.0, 1.0)
            mslp = (1.0 - w_hi) * mslp + w_hi * mslp_sm
        return mslp.astype(np.float32, copy=False)

    def _write_staged_frame(self, ti, time_str, has_mslp_in, has_tslb, has_smois):
        nc = self.nc
        st2 = self._stage["2d"]
        st3 = self._stage["3d"]

        time_bytes = np.array(list(time_str.ljust(19)[:19]), dtype="S1")
        nc.variables["Times"][ti, :] = time_bytes
        nc.variables["XLAT"][ti, :, :] = self.lat
        nc.variables["XLONG"][ti, :, :] = self.lon
        nc.variables["COSALPHA"][ti, :, :] = self.cosalpha
        nc.variables["SINALPHA"][ti, :, :] = self.sinalpha
        if "ZNU" in nc.variables:
            nc.variables["ZNU"][ti, :] = self.znu
            nc.variables["ZNW"][ti, :] = self.znw
        nc.variables["HGT"][ti, :, :] = self.zs
        if "LANDMASK" in nc.variables:
            nc.variables["LANDMASK"][ti, :, :] = self.landmask
            nc.variables["XLAND"][ti, :, :] = self.xland
            nc.variables["LU_INDEX"][ti, :, :] = self.lu_index
            nc.variables["ISLTYP"][ti, :, :] = self.isltyp
            nc.variables["MAPFAC_M"][ti, :, :] = self.mapfac

        nc.variables["PSFC"][ti, :, :] = st2["PSFC"]
        nc.variables["T2"][ti, :, :] = st2["T2"]
        nc.variables["TSK"][ti, :, :] = st2["TSK"]
        if "SST" in nc.variables:
            nc.variables["SST"][ti, :, :] = st2["TSK"]
        nc.variables["Q2"][ti, :, :] = st2["Q2"]
        if "MSLP" in nc.variables:
            if has_mslp_in:
                nc.variables["MSLP"][ti, :, :] = st2["MSLP_IN"]
            else:
                t_air0 = None
                q_air0 = None
                z1_0 = None
                if "T" in st3 and "P" in st3:
                    p0_tot = np.maximum(st3["P"][0] + self.static_pb[0], 10000.0)
                    t_air0 = (st3["T"][0] + 300.0) * np.power(p0_tot / 100000.0, RD / 1004.5)
                    q_air0 = st3["QVAPOR"][0] if "QVAPOR" in st3 else st2["Q2"]
                    z1_0 = np.maximum(0.5 * (self.static_phb[1] - self.static_phb[0]) / GRAV, 5.0)
                nc.variables["MSLP"][ti, :, :] = self._compute_clean_mslp(
                    st2["PSFC"], st2["T2"], st2["Q2"], t_air_arr=t_air0, q_air_arr=q_air0, z1_arr=z1_0
                )
        for vname in (
            "U10", "V10", "RAINNC", "RAINC", "SNOWNC", "GRAUPELNC", "HAILNC",
            "FZRAINNC", "SR", "HAIL_MAXK1", "HAIL_MAX2D",
            "HFX", "LH", "SNOW", "SNOWH", "CANWAT", "GLW", "OLR",
            "PBLH", "UST", "SWDOWN", "ALBEDO", "GSW",
        ):
            if vname in nc.variables:
                nc.variables[vname][ti, :, :] = st2[vname]

        if has_tslb and "TSLB" in nc.variables:
            nc.variables["TSLB"][ti, :, :, :] = self._stage["soil"]["TSLB"]
        if has_smois and "SMOIS" in nc.variables:
            nc.variables["SMOIS"][ti, :, :, :] = self._stage["soil"]["SMOIS"]

        nc.variables["PB"][ti, :, :, :] = self.static_pb
        nc.variables["PHB"][ti, :, :, :] = self.static_phb
        nc.variables["PH"][ti, :, :, :] = self.zero_w

        for vname, arr3 in st3.items():
            nc.variables[vname][ti, :, :, :] = arr3

        nc.variables["W"][ti, :, :, :] = self._stage["W"]
        nc.variables["U"][ti, :, :, :] = self._stage["U"]
        nc.variables["V"][ti, :, :, :] = self._stage["V"]
        nc.sync()

    def flush_async(self):
        """Waits for any in-flight background HDF5 write to finish."""
        if self._io_future is not None:
            self._io_future.result()
            self._io_future = None

    def append_engines(
        self,
        time_str,
        dycore,
        lsm,
        pbl,
        mp,
        rrtmg,
        d_psfc,
        shallow_cu=None,
    ):
        """Appends one frame reading directly from live GPU engines with O(1) host RAM."""
        return self.append_state(
            time_str=time_str,
            u=dycore.d_u,
            v=dycore.d_v,
            w=dycore.d_w,
            theta=dycore.d_theta,
            p_prime=dycore.d_pprime,
            p_base=dycore.d_pbase,
            qv=dycore.d_qv,
            psfc=d_psfc,
            t2m=lsm.d_t2m,
            q2m=lsm.d_q2m,
            u10m=lsm.d_u10m,
            v10m=lsm.d_v10m,
            tsurf=lsm.d_tsk,
            rainnc=mp.d_rainnc,
            rainc=shallow_cu.d_rainc if shallow_cu is not None else None,
            snownc=mp.d_snownc,
            graupelnc=mp.d_graupelnc,
            hailnc=mp.d_hailnc,
            fzrainnc=getattr(mp, "d_fzrainnc", None),
            sr=getattr(mp, "d_sr", None),
            hail_maxk1=getattr(mp, "d_hail_maxk1", None),
            hail_max2d=getattr(mp, "d_hail_max2d", None),
            up_heli_max=getattr(dycore, "d_uh_max", None),
            up_heli_max02=getattr(dycore, "d_uh02_max", None),
            vort_max_02km=getattr(dycore, "d_vort_max", None),
            pblh=pbl.d_pblh,
            tslb=lsm.d_soil_t,
            smois=lsm.d_soil_m,
            hfx=lsm.d_hfx,
            lh=lsm.d_qfx,
            ustar=lsm.d_ustar,
            tke=self._maybe_bf16_to_f32(pbl.d_tke),
            snow=lsm.d_snow_we,
            snowh=lsm.d_snow_h,
            canwat=lsm.d_canwat,
            albedo=lsm.d_albedo,
            qcloud=self._maybe_bf16_to_f32(mp.d_qc),
            qrain=self._maybe_bf16_to_f32(mp.d_qr),
            qice=self._maybe_bf16_to_f32(mp.d_qi),
            qsnow=self._maybe_bf16_to_f32(mp.d_qs),
            qgraup=self._maybe_bf16_to_f32(mp.d_qg),
            qhail=self._maybe_bf16_to_f32(mp.d_qh),
            refl_10cm=mp.d_dbz,
            swdown=rrtmg.d_swdown,
            glw=rrtmg.d_lwdown,
            gsw=rrtmg.d_gsw,
            olr=rrtmg.d_olr,
            cldfra=self._maybe_bf16_to_f32(rrtmg.d_cldfra),
            rthraten=self._maybe_bf16_to_f32(rrtmg.d_rthraten),
        )

    @staticmethod
    def _maybe_bf16_to_f32(arr):
        if arr is None:
            return None
        if isinstance(arr, cp.ndarray) and arr.dtype == cp.uint16:
            return (arr.astype(cp.uint32) << cp.uint32(16)).view(cp.float32)
        return arr

    def append_state(
        self,
        time_str,
        u,
        v,
        w,
        theta,
        p_prime,
        p_base,
        qv,
        psfc,
        t2m,
        q2m,
        u10m,
        v10m,
        tsurf=None,
        mslp=None,
        rainnc=None,
        rainc=None,
        snownc=None,
        graupelnc=None,
        hailnc=None,
        fzrainnc=None,
        sr=None,
        hail_maxk1=None,
        hail_max2d=None,
        up_heli_max=None,
        up_heli_max02=None,
        vort_max_02km=None,
        pblh=None,
        tslb=None,
        smois=None,
        hfx=None,
        lh=None,
        ustar=None,
        tke=None,
        qke=None,
        snow=None,
        snowh=None,
        canwat=None,
        albedo=None,
        qcloud=None,
        qrain=None,
        qice=None,
        qsnow=None,
        qgraup=None,
        qhail=None,
        refl_10cm=None,
        swdown=None,
        glw=None,
        gsw=None,
        olr=None,
        cldfra=None,
        rthraten=None,
    ):
        ti = self.time_index
        nc = self.nc
        nlev = self.writer.nz - 1

        if self.async_io and self._stage is not None:
            # Ensure previous background write finished before reusing CPU staging buffers
            self.flush_async()
            if self.static_pb is None:
                self.static_pb = np.empty((nlev, self.writer.ny, self.writer.nx), dtype=np.float32)
                self._copy_interior_3d(p_base, self.static_pb, nlevels=nlev)

            st2 = self._stage["2d"]
            st3 = self._stage["3d"]
            self._copy_interior_2d(psfc, st2["PSFC"])
            self._copy_interior_2d(t2m, st2["T2"])
            if tsurf is not None:
                self._copy_interior_2d(tsurf, st2["TSK"])
            else:
                st2["TSK"][:] = st2["T2"]
            self._copy_interior_2d(q2m, st2["Q2"])
            has_mslp_in = mslp is not None
            if has_mslp_in:
                self._copy_interior_2d(mslp, st2["MSLP_IN"])
            self._copy_interior_2d(u10m, st2["U10"])
            self._copy_interior_2d(v10m, st2["V10"])

            for vname, src in (
                ("RAINNC", rainnc), ("RAINC", rainc), ("SNOWNC", snownc),
                ("GRAUPELNC", graupelnc), ("HAILNC", hailnc),
                ("FZRAINNC", fzrainnc), ("SR", sr), ("HAIL_MAXK1", hail_maxk1), ("HAIL_MAX2D", hail_max2d),
                ("UP_HELI_MAX", up_heli_max), ("UP_HELI_MAX02", up_heli_max02), ("VORT_MAX_02KM", vort_max_02km),
                ("HFX", hfx), ("LH", lh), ("SNOW", snow), ("SNOWH", snowh), ("CANWAT", canwat),
                ("GLW", glw), ("OLR", olr),
            ):
                if vname not in st2:
                    continue
                if src is not None:
                    self._copy_interior_2d(src, st2[vname])
                else:
                    st2[vname].fill(0.0)

            if "PBLH" in st2:
                if pblh is not None:
                    self._copy_interior_2d(pblh, st2["PBLH"])
                else:
                    st2["PBLH"].fill(500.0)
            if "UST" in st2:
                if ustar is not None:
                    self._copy_interior_2d(ustar, st2["UST"])
                else:
                    st2["UST"].fill(0.1)
            if "SWDOWN" in st2:
                if swdown is not None:
                    self._copy_interior_2d(swdown, st2["SWDOWN"])
                else:
                    st2["SWDOWN"].fill(0.0)
            if "ALBEDO" in st2:
                if albedo is not None:
                    self._copy_interior_2d(albedo, st2["ALBEDO"])
                else:
                    st2["ALBEDO"].fill(0.18)
            if "GSW" in st2:
                if gsw is not None:
                    self._copy_interior_2d(gsw, st2["GSW"])
                elif swdown is not None and "ALBEDO" in st2:
                    np.subtract(np.float32(1.0), st2["ALBEDO"], out=st2["GSW"])
                    st2["GSW"] *= st2["SWDOWN"]
                else:
                    st2["GSW"].fill(0.0)

            has_tslb = (tslb is not None) and ("TSLB" in self._stage["soil"])
            has_smois = (smois is not None) and ("SMOIS" in self._stage["soil"])
            if has_tslb:
                self._copy_interior_soil(tslb, self._stage["soil"]["TSLB"])
            if has_smois:
                self._copy_interior_soil(smois, self._stage["soil"]["SMOIS"])

            self._copy_interior_3d(p_prime, st3["P"], nlevels=nlev)
            self._copy_interior_3d(theta, st3["T"], nlevels=nlev, offset=-300.0)
            self._copy_interior_3d(qv, st3["QVAPOR"], nlevels=nlev)
            if "QKE" in st3:
                if qke is not None:
                    self._copy_interior_3d(qke, st3["QKE"], nlevels=nlev)
                elif tke is not None:
                    self._copy_interior_3d(tke, st3["QKE"], nlevels=nlev, scale=2.0)
                else:
                    st3["QKE"].fill(0.1)

            for vname, src in (
                ("QCLOUD", qcloud), ("QRAIN", qrain), ("QICE", qice), ("QSNOW", qsnow),
                ("QGRAUP", qgraup), ("QHAIL", qhail), ("CLDFRA", cldfra), ("RTHRATEN", rthraten),
            ):
                if vname not in st3:
                    continue
                if src is not None:
                    self._copy_interior_3d(src, st3[vname], nlevels=nlev)
                else:
                    st3[vname].fill(0.0)

            if refl_10cm is not None:
                self._copy_interior_3d(refl_10cm, st3["REFL_10CM"], nlevels=nlev)
            else:
                st3["REFL_10CM"].fill(-30.0)

            self._copy_interior_3d(w, self._stage["W"], nlevels=self.writer.nz)
            self._copy_staggered_uv(u, v, self._stage["U"], self._stage["V"])
            if cp is not None:
                cp.get_default_pinned_memory_pool().free_all_blocks()

            self._io_future = self._io_executor.submit(
                self._write_staged_frame, ti, time_str, has_mslp_in, has_tslb, has_smois
            )
            self.time_index += 1
            return ti

        time_bytes = np.array(list(time_str.ljust(19)[:19]), dtype="S1")
        nc.variables["Times"][ti, :] = time_bytes
        nc.variables["XLAT"][ti, :, :] = self.lat
        nc.variables["XLONG"][ti, :, :] = self.lon
        nc.variables["COSALPHA"][ti, :, :] = self.cosalpha
        nc.variables["SINALPHA"][ti, :, :] = self.sinalpha
        if "ZNU" in nc.variables:
            nc.variables["ZNU"][ti, :] = self.znu
            nc.variables["ZNW"][ti, :] = self.znw
        nc.variables["HGT"][ti, :, :] = self.zs
        if "LANDMASK" in nc.variables:
            nc.variables["LANDMASK"][ti, :, :] = self.landmask
            nc.variables["XLAND"][ti, :, :] = self.xland
            nc.variables["LU_INDEX"][ti, :, :] = self.lu_index
            nc.variables["ISLTYP"][ti, :, :] = self.isltyp
            nc.variables["MAPFAC_M"][ti, :, :] = self.mapfac

        psfc_arr = self._copy_interior_2d(psfc, self.buf_2d)
        nc.variables["PSFC"][ti, :, :] = psfc_arr

        t2m_arr = self._copy_interior_2d(t2m, self.buf_2d_b)
        nc.variables["T2"][ti, :, :] = t2m_arr

        if tsurf is not None:
            tsk_arr = self._copy_interior_2d(tsurf, self.buf_2d)
        else:
            tsk_arr = t2m_arr
        nc.variables["TSK"][ti, :, :] = tsk_arr
        if "SST" in nc.variables:
            nc.variables["SST"][ti, :, :] = tsk_arr

        q2m_arr = self._copy_interior_2d(q2m, self.buf_2d)
        nc.variables["Q2"][ti, :, :] = q2m_arr

        if "MSLP" in nc.variables:
            if mslp is not None:
                nc.variables["MSLP"][ti, :, :] = self._copy_interior_2d(mslp, self.buf_2d)
            else:
                self._copy_interior_2d(psfc, self.buf_2d)
                q2_tmp = self._copy_interior_2d(q2m, self.buf_soil[0])
                t_air0 = None
                q_air0 = None
                z1_0 = None
                if theta is not None and p_prime is not None:
                    th0 = self._copy_interior_2d(theta[0], np.empty_like(self.buf_2d))
                    pp0 = self._copy_interior_2d(p_prime[0], np.empty_like(self.buf_2d))
                    p0_tot = np.maximum(pp0 + self.static_pb[0], 10000.0)
                    t_air0 = th0 * np.power(p0_tot / 100000.0, RD / 1004.5)
                    q_air0 = self._copy_interior_2d(qv[0], np.empty_like(self.buf_2d)) if qv is not None else q2_tmp
                    z1_0 = np.maximum(0.5 * (self.static_phb[1] - self.static_phb[0]) / GRAV, 5.0)
                nc.variables["MSLP"][ti, :, :] = self._compute_clean_mslp(
                    self.buf_2d, t2m_arr, q2_tmp, t_air_arr=t_air0, q_air_arr=q_air0, z1_arr=z1_0
                )

        nc.variables["U10"][ti, :, :] = self._copy_interior_2d(u10m, self.buf_2d)
        nc.variables["V10"][ti, :, :] = self._copy_interior_2d(v10m, self.buf_2d)

        for vname, src in (
            ("RAINNC", rainnc),
            ("RAINC", rainc),
            ("SNOWNC", snownc),
            ("GRAUPELNC", graupelnc),
            ("HAILNC", hailnc),
            ("FZRAINNC", fzrainnc),
            ("SR", sr),
            ("HAIL_MAXK1", hail_maxk1),
            ("HAIL_MAX2D", hail_max2d),
            ("UP_HELI_MAX", up_heli_max),
            ("UP_HELI_MAX02", up_heli_max02),
            ("VORT_MAX_02KM", vort_max_02km),
            ("HFX", hfx),
            ("LH", lh),
            ("SNOW", snow),
            ("SNOWH", snowh),
            ("CANWAT", canwat),
            ("GLW", glw),
            ("OLR", olr),
        ):
            if vname in nc.variables:
                nc.variables[vname][ti, :, :] = self._copy_interior_2d(src, self.buf_2d) if src is not None else self.zero_2d

        if "PBLH" in nc.variables:
            if pblh is not None:
                nc.variables["PBLH"][ti, :, :] = self._copy_interior_2d(pblh, self.buf_2d)
            else:
                self.buf_2d.fill(500.0)
                nc.variables["PBLH"][ti, :, :] = self.buf_2d

        if "UST" in nc.variables:
            if ustar is not None:
                nc.variables["UST"][ti, :, :] = self._copy_interior_2d(ustar, self.buf_2d)
            else:
                self.buf_2d.fill(0.1)
                nc.variables["UST"][ti, :, :] = self.buf_2d

        if "SWDOWN" in nc.variables:
            swd_arr = self._copy_interior_2d(swdown, self.buf_2d) if swdown is not None else self.zero_2d
            nc.variables["SWDOWN"][ti, :, :] = swd_arr

        if "ALBEDO" in nc.variables:
            if albedo is not None:
                alb_arr = self._copy_interior_2d(albedo, self.buf_2d_b)
            else:
                self.buf_2d_b.fill(0.18)
                alb_arr = self.buf_2d_b
            nc.variables["ALBEDO"][ti, :, :] = alb_arr

        if "GSW" in nc.variables:
            if gsw is not None:
                nc.variables["GSW"][ti, :, :] = self._copy_interior_2d(gsw, self.buf_2d)
            elif swdown is not None and "ALBEDO" in nc.variables:
                np.subtract(np.float32(1.0), alb_arr, out=self.buf_2d)
                self.buf_2d *= swd_arr
                nc.variables["GSW"][ti, :, :] = self.buf_2d
            else:
                nc.variables["GSW"][ti, :, :] = self.zero_2d

        if tslb is not None and "TSLB" in nc.variables:
            nc.variables["TSLB"][ti, :, :, :] = self._copy_interior_soil(tslb, self.buf_soil)
        if smois is not None and "SMOIS" in nc.variables:
            nc.variables["SMOIS"][ti, :, :, :] = self._copy_interior_soil(smois, self.buf_soil)

        # Stream time-invariant PB, PHB, and zero PH through reusable scratch buffers
        nc.variables["PB"][ti, :, :, :] = self._copy_interior_3d(p_base, self.buf_3d, nlevels=nlev)
        nc.variables["PHB"][ti, :, :, :] = self._copy_interior_3d(
            self.z3d_w_src, self.buf_w, nlevels=self.writer.nz, scale=GRAV
        )
        self.buf_w.fill(0.0)
        nc.variables["PH"][ti, :, :, :] = self.buf_w

        # 3D Mass fields streaming through reusable self.buf_3d
        nc.variables["P"][ti, :, :, :] = self._copy_interior_3d(p_prime, self.buf_3d, nlevels=nlev)
        nc.variables["T"][ti, :, :, :] = self._copy_interior_3d(theta, self.buf_3d, nlevels=nlev, offset=-300.0)
        nc.variables["QVAPOR"][ti, :, :, :] = self._copy_interior_3d(qv, self.buf_3d, nlevels=nlev)

        if "QKE" in nc.variables:
            if qke is not None:
                nc.variables["QKE"][ti, :, :, :] = self._copy_interior_3d(qke, self.buf_3d, nlevels=nlev)
            elif tke is not None:
                nc.variables["QKE"][ti, :, :, :] = self._copy_interior_3d(tke, self.buf_3d, nlevels=nlev, scale=2.0)
            else:
                self.buf_3d.fill(0.1)
                nc.variables["QKE"][ti, :, :, :] = self.buf_3d

        zero_buf_ready = False
        for vname, src in (
            ("QCLOUD", qcloud),
            ("QRAIN", qrain),
            ("QICE", qice),
            ("QSNOW", qsnow),
            ("QGRAUP", qgraup),
            ("QHAIL", qhail),
            ("CLDFRA", cldfra),
            ("RTHRATEN", rthraten),
        ):
            if vname not in nc.variables:
                continue
            if src is not None:
                nc.variables[vname][ti, :, :, :] = self._copy_interior_3d(src, self.buf_3d, nlevels=nlev)
                zero_buf_ready = False
            else:
                if not zero_buf_ready:
                    self.buf_3d.fill(0.0)
                    zero_buf_ready = True
                nc.variables[vname][ti, :, :, :] = self.buf_3d

        if refl_10cm is not None:
            nc.variables["REFL_10CM"][ti, :, :, :] = self._copy_interior_3d(refl_10cm, self.buf_3d, nlevels=nlev)
        else:
            self.buf_3d.fill(-30.0)
            nc.variables["REFL_10CM"][ti, :, :, :] = self.buf_3d

        # Staggered W, U, V
        nc.variables["W"][ti, :, :, :] = self._copy_interior_3d(w, self.buf_w, nlevels=self.writer.nz)
        self._write_staggered_uv(ti, u, v)

        nc.sync()
        if cp is not None:
            cp.get_default_pinned_memory_pool().free_all_blocks()

        self.time_index += 1
        return ti

    def close(self):
        try:
            self.flush_async()
        finally:
            if self._io_executor is not None:
                self._io_executor.shutdown(wait=True)
                self._io_executor = None
            if self.nc is not None:
                self.nc.close()
                self.nc = None
                size_mb = os.path.getsize(self.filepath) / (1024.0 * 1024.0)
                print(f"Streaming WRF NetCDF export complete: {self.filepath} ({size_mb:.1f} MB)")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
