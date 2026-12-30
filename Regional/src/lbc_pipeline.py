"""
CZ-NM Regional - Lateral Boundary Conditions (LBC) & IC Pipeline
Processes ICON-EU 3D and single-level fields for a given forecast hour:
1. GPU bilinear horizontal interpolation to the 2.0 km Lambert grid
2. GPU wind rotation (Earth-relative to Lambert grid-relative)
3. GPU log-linear pressure vertical interpolation (74 ICON levels -> 60 CZ-NM hybrid eta levels)
4. Potential temperature and pressure perturbation calculation
5. Precomputation of 2D Davies relaxation boundary sponge weights
6. Exports optimized LBC/IC package to .npz for direct simulation ingestion
"""

import os
import sys
from pathlib import Path

# Add Regional root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Ensure CUDA Toolkit is available for NVRTC
from src.platform_paths import configure_cuda_env
configure_cuda_env()

import time
import argparse
import numpy as np
import cupy as cp
from scipy.ndimage import distance_transform_edt

try:
    import eccodes
except ImportError:
    eccodes = None
import xarray as xr

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    DX, DY, REF_LAT, REF_LON, TRUELAT1, TRUELAT2, STAND_LON,
    R_EARTH, OMEGA, P_TOP, P_REF, GRAV, RD, KAPPA,
    NSOIL, SOIL_Z_MID, LBC_DIR_DEFAULT, ICON_RAW_DIR_DEFAULT,
    STATIC_FILENAME, NVRTC_DEFINES
)
from src.vertical_coords import VerticalCoordinate
from src.static_geodata import StaticGeodata
from src.lbc_ingestor import build_rim_mapping

class LBCPipeline:
    def __init__(self, data_root=None, output_dir=None, nbdy=10, icon_model="icon-eu"):
        self.src_dir = Path(__file__).parent
        self.data_root = Path(data_root) if data_root else ICON_RAW_DIR_DEFAULT
        self.output_dir = Path(output_dir) if output_dir else LBC_DIR_DEFAULT
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nbdy = int(nbdy)
        self.icon_model = str(icon_model).strip().lower()

        self.vcoord = VerticalCoordinate(p_top=P_TOP, p_sfc_ref=P_REF)
        self._init_cuda()
        self._init_metrics_and_static()
        self._init_base_state()

    def _init_cuda(self):
        from src.gpu_backend import compile_raw_module_file
        self.mod_lambert = compile_raw_module_file(self.src_dir / "grid_lambert.cu", include_dirs=(self.src_dir,), defines=NVRTC_DEFINES)
        self.mod_static = compile_raw_module_file(self.src_dir / "grid_static.cu", include_dirs=(self.src_dir,), defines=NVRTC_DEFINES)
        self.mod_lbc = compile_raw_module_file(self.src_dir / "grid_lbc.cu", include_dirs=(self.src_dir,), defines=NVRTC_DEFINES)

        self.k_metrics = self.mod_lambert.get_function("compute_lambert_metrics")
        self.k_interp_2d = self.mod_static.get_function("kernel_interpolate_icon_2d")
        self.k_interp_nearest = self.mod_static.get_function("kernel_interpolate_icon_nearest_2d")
        self.k_interp_soil_masked = self.mod_static.get_function("kernel_interpolate_icon_soil_masked_2d")
        self.k_rotate = self.mod_lbc.get_function("kernel_rotate_winds_2d")
        self.k_vinterp = self.mod_lbc.get_function("kernel_vertical_interp_logp_column")
        self.k_davies = self.mod_lbc.get_function("kernel_compute_davies_weights_2d")
        self.k_theta_p = self.mod_lbc.get_function("kernel_compute_theta_and_pressure")

    def _init_metrics_and_static(self):
        """Computes and caches horizontal grid metrics and terrain height on GPU."""
        self.d_lat = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_lon = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_msft = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_msfu = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_msfv = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_f = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_cosa = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_sina = cp.zeros(TOTAL_2D, dtype=cp.float32)

        threads_2d = (16, 16)
        blocks_2d = (
            (NX_STRIDE + threads_2d[0] - 1) // threads_2d[0],
            (NY_STRIDE + threads_2d[1] - 1) // threads_2d[1]
        )
        self.threads_2d = threads_2d
        self.blocks_2d = blocks_2d

        self.k_metrics(
            blocks_2d, threads_2d,
            (
                self.d_lat, self.d_lon, self.d_msft, self.d_msfu, self.d_msfv,
                self.d_f, self.d_cosa, self.d_sina,
                np.float32(np.radians(REF_LAT)),
                np.float32(np.radians(REF_LON)),
                np.float32(np.radians(TRUELAT1)),
                np.float32(np.radians(TRUELAT2)),
                np.float32(np.radians(STAND_LON)),
                np.float32(DX), np.float32(DY),
                np.float32(R_EARTH), np.float32(OMEGA)
            )
        )
        cp.cuda.Stream.null.synchronize()

        # Compute Davies boundary weights
        self.d_davies_weights = cp.zeros((NY, NX), dtype=cp.float32)
        blocks_phys = (
            (NX + threads_2d[0] - 1) // threads_2d[0],
            (NY + threads_2d[1] - 1) // threads_2d[1]
        )
        self.k_davies(blocks_phys, threads_2d, (self.d_davies_weights, NX, NY, self.nbdy))
        cp.cuda.Stream.null.synchronize()

    def _init_base_state(self):
        """Caches time-invariant terrain and US Standard Atmosphere hydrostatic base state."""
        cache_file = self.src_dir.parent / "data" / "static" / STATIC_FILENAME
        self.d_fr_land = None
        self._static_soil_thsat = None
        self._static_soil_thfc = None
        self._static_soil_thwilt = None
        if cache_file.exists():
            cdata = np.load(cache_file)
            if "z_3d_w" in cdata and "zs" in cdata:
                self.d_z3d_w = cp.asarray(cdata["z_3d_w"].reshape((NZ, TOTAL_2D)), dtype=cp.float32)
                self.d_zs = cp.asarray(cdata["zs"].reshape(TOTAL_2D), dtype=cp.float32)
                if "fr_land" in cdata:
                    self.d_fr_land = cp.asarray(cdata["fr_land"].reshape(TOTAL_2D), dtype=cp.float32)
                if "soil_thsat" in cdata:
                    self._static_soil_thsat = np.ascontiguousarray(
                        cdata["soil_thsat"], dtype=np.float32
                    ).reshape((NY_STRIDE, NX_STRIDE))
                if "soil_thfc" in cdata:
                    self._static_soil_thfc = np.ascontiguousarray(
                        cdata["soil_thfc"], dtype=np.float32
                    ).reshape((NY_STRIDE, NX_STRIDE))
                if "soil_thwilt" in cdata:
                    self._static_soil_thwilt = np.ascontiguousarray(
                        cdata["soil_thwilt"], dtype=np.float32
                    ).reshape((NY_STRIDE, NX_STRIDE))
            else:
                static = StaticGeodata()
                sf = static.load_and_process(self.d_lat, self.d_lon, self.d_msft, smooth_passes=2)
                self.d_z3d_w = sf["z_3d_w"].reshape((NZ, TOTAL_2D))
                self.d_zs = sf["zs"]
                self.d_fr_land = sf["fr_land"]
        else:
            static = StaticGeodata()
            sf = static.load_and_process(self.d_lat, self.d_lon, self.d_msft, smooth_passes=2)
            self.d_z3d_w = sf["z_3d_w"].reshape((NZ, TOTAL_2D))
            self.d_zs = sf["zs"]
            self.d_fr_land = sf["fr_land"]

        # Load ICON-EU / ICON-D2 native surface elevation (HSURF) FIRST so both the coastal-ocean mask
        # (<= 15 m ASL, excluding Alpine/Czech lakes) and inland lake temperature lapse-rate adjustment work cleanly!
        self.d_hsurf_icon = None
        icon_hsurf_cpu = None
        hsurf_candidates = [
            self.data_root / "invariant" / "HSURF.grib2",
            self.data_root / "invariant" / ("HHL_66.grib2" if self.icon_model == "icon-d2" else "HHL_75.grib2"),
            self.data_root / "invariant" / "HHL_75.grib2",
            self.data_root / "invariant" / "HHL_66.grib2",
        ]
        hsurf_candidates.extend(sorted((self.src_dir.parent / "data" / "static").glob("*HSURF*.grib2")))
        for hs_path in hsurf_candidates:
            if hs_path.exists():
                try:
                    arr_hs, nlat_hs, nlon_hs, lat0_hs, lon0_hs, dlat_hs, dlon_hs = self._read_grib2_2d(hs_path)
                    icon_hsurf_cpu = np.asarray(arr_hs, dtype=np.float32)
                    d_hs_cz = cp.zeros(TOTAL_2D, dtype=cp.float32)
                    self.k_interp_2d(
                        self.blocks_2d, self.threads_2d,
                        (
                            cp.asarray(np.ascontiguousarray(icon_hsurf_cpu)),
                            nlat_hs, nlon_hs,
                            np.float32(lat0_hs), np.float32(lon0_hs),
                            np.float32(dlat_hs), np.float32(dlon_hs),
                            self.d_lat, self.d_lon, d_hs_cz,
                        ),
                    )
                    self.d_hsurf_icon = d_hs_cz
                    break
                except Exception:
                    continue

        # Precompute ICON pure-water & pure-land EDT masks for land/sea-uncontaminated T_G (SST).
        # Ocean-EDT is restricted to physical coastal/open sea (<= 35 km from low-elevation sea AND child zs <= 15 m)
        # so Adriatic/Baltic SST never extrapolates onto inland lakes/rivers (works identically on ICON-EU & ICON-D2).
        self._icon_tg_water_idx = None
        self._icon_tg_land_idx = None
        self._icon_sea_dist = None
        self._icon_mask_shape = None
        self._d_is_coastal_sea = None
        self._d_inland_lake_t = None
        fr_candidates = [self.data_root / "invariant" / "FR_LAND.grib2"]
        fr_candidates.extend(sorted((self.src_dir.parent / "data" / "static").glob("*FR_LAND*.grib2")))
        for fr_path in fr_candidates:
            if fr_path.exists():
                try:
                    icon_fr, nlat_fr, nlon_fr, lat0_fr, lon0_fr, dlat_fr, dlon_fr = self._read_grib2_2d(fr_path)
                    water_pure = icon_fr < 0.05
                    if icon_hsurf_cpu is not None and icon_hsurf_cpu.shape == icon_fr.shape:
                        ocean_pure = water_pure & (icon_hsurf_cpu <= 15.0)
                        if not np.any(ocean_pure):
                            ocean_pure = water_pure
                    else:
                        ocean_pure = water_pure
                    land_pure = icon_fr >= 0.50
                    if np.any(ocean_pure) and np.any(land_pure):
                        dx_fr_km = max(abs(float(dlat_fr)) * 111.1, 1.0)
                        dist_sea_km, water_idx = distance_transform_edt(~ocean_pure, return_distances=True, return_indices=True)
                        self._icon_tg_water_idx = water_idx
                        self._icon_sea_dist = (dist_sea_km * dx_fr_km).astype(np.float32)
                        self._icon_tg_land_idx = distance_transform_edt(~land_pure, return_distances=False, return_indices=True)
                        self._icon_mask_shape = icon_fr.shape
                        d_dist_km = cp.zeros(TOTAL_2D, dtype=cp.float32)
                        self.k_interp_2d(
                            self.blocks_2d, self.threads_2d,
                            (
                                cp.asarray(np.ascontiguousarray(self._icon_sea_dist)),
                                nlat_fr, nlon_fr,
                                np.float32(lat0_fr), np.float32(lon0_fr),
                                np.float32(dlat_fr), np.float32(dlon_fr),
                                self.d_lat, self.d_lon, d_dist_km,
                            ),
                        )
                        if self.d_zs is not None:
                            self._d_is_coastal_sea = (d_dist_km <= 35.0) & (self.d_zs <= 15.0)
                        else:
                            self._d_is_coastal_sea = (d_dist_km <= 35.0)
                    break
                except Exception:
                    continue

        # Cache realistic inland lake water temperature from h000 18 cm soil temperature
        # lapse-adjusted onto high-res Copernicus DEM terrain (multi-day local thermal equilibrium)
        tso18_path = self.data_root / "h000" / "T_SO_18.grib2"
        if tso18_path.exists():
            try:
                arr_t18, nlat_t, nlon_t, lat0_t, lon0_t, dlat_t, dlon_t = self._read_grib2_2d(tso18_path)
                if self._icon_tg_land_idx is not None and arr_t18.shape == self._icon_mask_shape:
                    arr_t18 = np.ascontiguousarray(arr_t18[self._icon_tg_land_idx[0], self._icon_tg_land_idx[1]], dtype=np.float32)
                d_lake_t = cp.zeros(TOTAL_2D, dtype=cp.float32)
                self.k_interp_2d(
                    self.blocks_2d, self.threads_2d,
                    (
                        cp.asarray(np.ascontiguousarray(arr_t18, dtype=np.float32)),
                        nlat_t, nlon_t,
                        np.float32(lat0_t), np.float32(lon0_t),
                        np.float32(dlat_t), np.float32(dlon_t),
                        self.d_lat, self.d_lon, d_lake_t,
                    ),
                )
                if self.d_zs is not None and self.d_hsurf_icon is not None:
                    d_lake_t = d_lake_t - cp.float32(0.0065) * (self.d_zs - self.d_hsurf_icon)
                self._d_inland_lake_t = cp.clip(d_lake_t, 273.5, 305.0)
            except Exception:
                self._d_inland_lake_t = None

        T0 = 288.15
        GAMMA = 0.0065
        Z_TROP = 11000.0
        T_TROP = T0 - GAMMA * Z_TROP
        EXP = GRAV / (RD * GAMMA)
        P_TROP = P_REF * (T_TROP / T0) ** EXP  # Exact continuous 1000 hPa ref (~22336.1 Pa; prevents +2.96 hPa cliff at 11 km)

        self.p_base_3d = cp.where(
            self.d_z3d_w <= Z_TROP,
            P_REF * (1.0 - GAMMA * self.d_z3d_w / T0) ** EXP,
            P_TROP * cp.exp(-GRAV * (self.d_z3d_w - Z_TROP) / (RD * T_TROP)),
        ).astype(cp.float32)
        self.p_base_sfc = self.p_base_3d[0].copy()
        t_base_3d = cp.where(self.d_z3d_w <= Z_TROP, T0 - GAMMA * self.d_z3d_w, T_TROP)
        self.theta_base_3d = (t_base_3d * (100000.0 / self.p_base_3d) ** KAPPA).astype(cp.float32)

    def _get_ico_regridder(self, n_pts: int):
        """Cached 4-NN spherical IDW regridder from native ICON-EU / ICON-D2 icosahedral (DWD v1) -> regular lat-lon."""
        cache = getattr(self, "_ico_regrid_cache", None)
        if cache is not None and cache["n_pts"] == n_pts:
            return cache

        from scipy.spatial import cKDTree
        import urllib.request

        inv_dir = self.data_root / "invariant"
        inv_dir.mkdir(parents=True, exist_ok=True)

        lat_dom = cp.asnumpy(self.d_lat)
        lon_dom = cp.asnumpy(self.d_lon)
        if self.icon_model == "icon-d2":
            step = 0.02
            lat0 = max(43.0, float(np.floor(lat_dom.min() - 0.8)))
            lat1 = min(58.0, float(np.ceil(lat_dom.max() + 0.8)))
            lon0 = max(-4.0, float(np.floor(lon_dom.min() - 1.0)))
            lon1 = min(21.0, float(np.ceil(lon_dom.max() + 1.0)))
            tag_box = f"d2_ico{n_pts}_reg002_{lat0:.0f}_{lat1:.0f}_{lon0:.0f}_{lon1:.0f}"
            dwd_slug = "icon-d2"
        else:
            step = 0.0625
            # Keep default CE cache key intact for standard ce2km/ce3km; expand automatically for medicanes/custom domains
            if float(lat_dom.min()) >= 39.0 and float(lat_dom.max()) <= 61.0 and float(lon_dom.min()) >= -9.0 and float(lon_dom.max()) <= 31.0:
                lat0, lat1, lon0, lon1 = 38.0, 62.0, -10.0, 32.0
                tag_box = f"eu_ico{n_pts}_to_reg00625_ce"
            else:
                lat0 = max(29.5, float(np.floor(lat_dom.min() - 1.5)))
                lat1 = min(70.5, float(np.ceil(lat_dom.max() + 1.5)))
                lon0 = max(-23.5, float(np.floor(lon_dom.min() - 2.0)))
                lon1 = min(62.5, float(np.ceil(lon_dom.max() + 2.0)))
                tag_box = f"eu_ico{n_pts}_reg00625_{lat0:.0f}_{lat1:.0f}_{lon0:.0f}_{lon1:.0f}"
            dwd_slug = "icon-eu"

        w_file = self.src_dir.parent / "data" / "static" / f"icon_{tag_box}_weights.npz"
        nj = int(round((lat1 - lat0) / step)) + 1
        ni = int(round((lon1 - lon0) / step)) + 1

        if w_file.exists():
            z = np.load(w_file)
            idx = z["idx"]
            w = z["w"]
        else:
            clat_p = inv_dir / "CLAT.grib2"
            clon_p = inv_dir / "CLON.grib2"
            for tag, dst in (("CLAT", clat_p), ("CLON", clon_p)):
                if not (dst.exists() and dst.stat().st_size > 100 * 1024):
                    import re
                    base_r = f"https://opendata.dwd.de/weather/nwp/v1/m/{dwd_slug}/p/{tag}/r/"
                    html = urllib.request.urlopen(base_r, timeout=15).read().decode("utf-8", errors="ignore")
                    runs = sorted(set(re.findall(r'href="(\d{4}-\d{2}-\d{2}T\d{2}(?::|%3A)00/)"', html)))
                    urllib.request.urlretrieve(f"{base_r}{runs[-1]}s/PT000H00M.grib2", dst)

            def _rd(p):
                with open(p, "rb") as f:
                    gid = eccodes.codes_grib_new_from_file(f)
                    try:
                        return np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
                    finally:
                        eccodes.codes_release(gid)

            clat = _rd(clat_p)
            clon = _rd(clon_p)
            clon = np.where(clon > 180.0, clon - 360.0, clon)
            mask = (clat >= lat0 - 1.5) & (clat <= lat1 + 1.5) & (clon >= lon0 - 2.0) & (clon <= lon1 + 2.0)
            sub_idx = np.nonzero(mask)[0].astype(np.int32)

            def _xyz(la_d, lo_d):
                la = np.deg2rad(la_d)
                lo = np.deg2rad(lo_d)
                cl = np.cos(la)
                return np.stack([cl * np.cos(lo), cl * np.sin(lo), np.sin(la)], axis=-1)

            lats_1d = np.linspace(lat0, lat1, nj, dtype=np.float64)
            lons_1d = np.linspace(lon0, lon1, ni, dtype=np.float64)
            lo_g, la_g = np.meshgrid(lons_1d, lats_1d)
            tree = cKDTree(_xyz(clat[sub_idx], clon[sub_idx]))
            dists, nn = tree.query(_xyz(la_g.ravel(), lo_g.ravel()), k=4, workers=-1)
            dists = np.maximum(dists, 1e-12)
            inv_d2 = 1.0 / (dists * dists)
            w = (inv_d2 / np.sum(inv_d2, axis=1, keepdims=True)).astype(np.float32)
            idx = sub_idx[nn].astype(np.int32)
            w_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(w_file, idx=idx, w=w)
            print(f" -> Built & cached {dwd_slug.upper()} icosahedral->{step} deg weights ({len(sub_idx):,} cells -> {nj}x{ni})")

        cache = {"n_pts": n_pts, "idx": idx, "w": w, "nj": nj, "ni": ni, "lat0": lat0, "lon0": lon0, "dlat": step, "dlon": step}
        self._ico_regrid_cache = cache
        return cache

    def _read_grib2_2d(self, path):
        """Fast GRIB2 2D slice reader (eccodes primary, handles both regular_ll and DWD v1 unstructured_grid)."""
        if eccodes is not None:
            with open(path, "rb") as f:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    raise ValueError(f"Empty or unreadable GRIB2 message: {path}")
                try:
                    gtype = str(eccodes.codes_get(gid, "gridType"))
                    if gtype == "unstructured_grid":
                        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float32)
                        rg = self._get_ico_regridder(len(vals))
                        if "SOILTYP" in Path(path).name.upper():
                            arr = vals[rg["idx"][:, 0]].reshape((rg["nj"], rg["ni"]))
                        else:
                            arr = np.einsum("ij,ij->i", vals[rg["idx"]], rg["w"]).reshape((rg["nj"], rg["ni"]))
                        return np.ascontiguousarray(arr, dtype=np.float32), rg["nj"], rg["ni"], rg["lat0"], rg["lon0"], rg["dlat"], rg["dlon"]
                    ni = int(eccodes.codes_get(gid, "Ni"))
                    nj = int(eccodes.codes_get(gid, "Nj"))
                    lat0 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    lat1 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                    lon0 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                    lon1 = float(eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
                    if lon0 > 180.0:
                        lon0 -= 360.0
                    if lon1 > 180.0:
                        lon1 -= 360.0
                    dlat = (lat1 - lat0) / max(nj - 1, 1)
                    dlon = (lon1 - lon0) / max(ni - 1, 1)
                    arr = np.ascontiguousarray(eccodes.codes_get_values(gid).reshape((nj, ni)), dtype=np.float32)
                    return arr, nj, ni, lat0, lon0, dlat, dlon
                finally:
                    eccodes.codes_release(gid)

        with xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds:
            vname = list(ds.data_vars.keys())[0]
            arr = np.ascontiguousarray(ds[vname].values, dtype=np.float32)
            lat_icon = np.ascontiguousarray(ds.latitude.values, dtype=np.float32)
            lon_icon = np.ascontiguousarray(ds.longitude.values, dtype=np.float32)
            nj, ni = len(lat_icon), len(lon_icon)
            lat0, lon0 = float(lat_icon[0]), float(lon_icon[0])
            dlat = float(lat_icon[1] - lat_icon[0])
            dlon = float(lon_icon[1] - lon_icon[0])
            return arr, nj, ni, lat0, lon0, dlat, dlon

    def process_hour(self, fhour, skip_existing=False, compress=False, minimal_lbc=False):
        """Processes all 3D and surface fields for forecast hour fhour."""
        fff = f"{fhour:03d}"
        out_file = self.output_dir / f"lbc_t{fff}.npz"
        if skip_existing and out_file.exists() and out_file.stat().st_size > 0:
            print(f"\n--- LBC package already exists, skipping: {out_file} ---")
            return out_file

        hour_dir = self.data_root / f"h{fff}"
        if not hour_dir.exists():
            raise FileNotFoundError(f"Forecast hour directory not found: {hour_dir}")

        t_proc_start = time.time()
        print(f"\n--- Processing LBC / IC for Forecast Hour {fff} ---")

        # 1. Surface Fields
        sfc_vars = ["PS", "T_2M", "QV_2M", "U_10M", "V_10M", "T_G"]
        sfc_data = {}
        grid_meta = None
        for var in sfc_vars:
            path = hour_dir / f"{var}.grib2"
            if not path.exists():
                if var == "QV_2M" and (hour_dir / "TD_2M.grib2").exists():
                    # ICON-D2 v1/m provides TD_2M (2m dewpoint [K]) instead of QV_2M: compute exact qv_2m from TD_2M & PS
                    td_arr, nlat_icon, nlon_icon, lat_min_icon, lon_min_icon, dlat_icon, dlon_icon = self._read_grib2_2d(hour_dir / "TD_2M.grib2")
                    d_td = cp.zeros(TOTAL_2D, dtype=cp.float32)
                    self.k_interp_2d(
                        self.blocks_2d, self.threads_2d,
                        (
                            cp.asarray(td_arr), nlat_icon, nlon_icon,
                            np.float32(lat_min_icon), np.float32(lon_min_icon),
                            np.float32(dlat_icon), np.float32(dlon_icon),
                            self.d_lat, self.d_lon, d_td,
                        ),
                    )
                    td_c = cp.clip(d_td - np.float32(273.15), np.float32(-75.0), np.float32(45.0))
                    e_pa = np.float32(611.2) * cp.exp((np.float32(17.67) * td_c) / (td_c + np.float32(243.5)))
                    ps_eff = cp.maximum(sfc_data["PS"], e_pa + np.float32(500.0))
                    sfc_data["QV_2M"] = cp.clip(np.float32(0.622) * e_pa / (ps_eff - np.float32(0.378) * e_pa), np.float32(1.0e-5), np.float32(0.035))
                    continue
                if var == "QV_2M" and (hour_dir / f"QV_{self.n_levels_icon}.grib2").exists():
                    path = hour_dir / f"QV_{self.n_levels_icon}.grib2"
                else:
                    raise FileNotFoundError(f"Missing required surface file: {path}")
            arr, nlat_icon, nlon_icon, lat_min_icon, lon_min_icon, dlat_icon, dlon_icon = self._read_grib2_2d(path)
            if grid_meta is None:
                grid_meta = (nlat_icon, nlon_icon, lat_min_icon, lon_min_icon, dlat_icon, dlon_icon)

            if (
                var == "T_G"
                and self.d_fr_land is not None
                and self._icon_tg_water_idx is not None
                and arr.shape == self._icon_mask_shape
            ):
                # Separate pure-water SST and pure-land T_G before bilinear interpolation so
                # hot coastal land (34-40 C) NEVER bleeds into narrow bays/coastal SST pixels!
                arr_water = np.ascontiguousarray(arr[self._icon_tg_water_idx[0], self._icon_tg_water_idx[1]], dtype=np.float32)
                arr_land = np.ascontiguousarray(arr[self._icon_tg_land_idx[0], self._icon_tg_land_idx[1]], dtype=np.float32)
                d_out_w = cp.zeros(TOTAL_2D, dtype=cp.float32)
                d_out_l = cp.zeros(TOTAL_2D, dtype=cp.float32)
                self.k_interp_2d(
                    self.blocks_2d, self.threads_2d,
                    (
                        cp.asarray(arr_water), nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, d_out_w
                    )
                )
                self.k_interp_2d(
                    self.blocks_2d, self.threads_2d,
                    (
                        cp.asarray(arr_land), nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, d_out_l
                    )
                )
                if self._d_is_coastal_sea is not None and self._d_inland_lake_t is not None:
                    d_water_eff = cp.where(self._d_is_coastal_sea, d_out_w, self._d_inland_lake_t)
                else:
                    d_water_eff = d_out_w
                sfc_data[var] = cp.where(self.d_fr_land >= 0.5, d_out_l, d_water_eff)
            else:
                d_icon = cp.asarray(arr)
                d_out = cp.zeros(TOTAL_2D, dtype=cp.float32)
                self.k_interp_2d(
                    self.blocks_2d, self.threads_2d,
                    (
                        d_icon, nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, d_out
                    )
                )
                sfc_data[var] = d_out

        # Rotate 10m winds
        d_u10m = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_v10m = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.k_rotate(
            self.blocks_2d, self.threads_2d,
            (sfc_data["U_10M"], sfc_data["V_10M"], self.d_cosa, self.d_sina, d_u10m, d_v10m)
        )

        # 2. 3D Model Levels
        u_files = [p for p in hour_dir.glob("U_*.grib2") if p.stem.split("_")[1].isdigit()]
        u_files.sort(key=lambda p: int(p.stem.split("_")[1]))
        n_icon_levs = len(u_files)
        if n_icon_levs == 0:
            raise FileNotFoundError(f"No 3D model level files found in {hour_dir}")

        lev_indices = [int(p.stem.split("_")[1]) for p in u_files]
        print(f" -> Found {n_icon_levs} ICON 3D model levels (range: {lev_indices[0]} to {lev_indices[-1]})")

        d_u_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32)
        d_v_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32)
        d_t_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32)
        d_qv_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32)
        d_p_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32)

        has_qc = all((hour_dir / f"QC_{lev}.grib2").exists() for lev in lev_indices)
        has_qi = all((hour_dir / f"QI_{lev}.grib2").exists() for lev in lev_indices)
        d_qc_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32) if has_qc else None
        d_qi_icon_3d = cp.zeros((n_icon_levs, TOTAL_2D), dtype=cp.float32) if has_qi else None

        d_ue_slice = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_ve_slice = cp.zeros(TOTAL_2D, dtype=cp.float32)
        nlat_icon, nlon_icon, lat_min_icon, lon_min_icon, dlat_icon, dlon_icon = grid_meta

        def interp_level_2d(fpath, out_buf):
            arr_val = self._read_grib2_2d(fpath)[0]
            d_in = cp.asarray(arr_val)
            self.k_interp_2d(
                self.blocks_2d, self.threads_2d,
                (
                    d_in, nlat_icon, nlon_icon,
                    np.float32(lat_min_icon), np.float32(lon_min_icon),
                    np.float32(dlat_icon), np.float32(dlon_icon),
                    self.d_lat, self.d_lon, out_buf
                )
            )

        for idx, lev in enumerate(lev_indices):
            interp_level_2d(hour_dir / f"U_{lev}.grib2", d_ue_slice)
            interp_level_2d(hour_dir / f"V_{lev}.grib2", d_ve_slice)
            self.k_rotate(self.blocks_2d, self.threads_2d, (d_ue_slice, d_ve_slice, self.d_cosa, self.d_sina, d_u_icon_3d[idx], d_v_icon_3d[idx]))
            interp_level_2d(hour_dir / f"T_{lev}.grib2", d_t_icon_3d[idx])
            interp_level_2d(hour_dir / f"QV_{lev}.grib2", d_qv_icon_3d[idx])
            interp_level_2d(hour_dir / f"P_{lev}.grib2", d_p_icon_3d[idx])
            if has_qc:
                interp_level_2d(hour_dir / f"QC_{lev}.grib2", d_qc_icon_3d[idx])
            if has_qi:
                interp_level_2d(hour_dir / f"QI_{lev}.grib2", d_qi_icon_3d[idx])

        print(f" -> Completed horizontal interpolation and wind rotation for {n_icon_levs} levels.")

        # 3. Use Cached Time-Invariant Hydrostatic Base State
        d_z3d_w = self.d_z3d_w
        p_base_sfc = self.p_base_sfc
        p_base_3d = self.p_base_3d
        theta_base_3d = self.theta_base_3d

        # Synoptic surface pressure anomaly and initial 3D pressure target
        # Adjust ICON-EU 6.5 km PS (at HSURF) hydrostatically to CZ-NM 2.0 km terrain z_3d_w[0].
        # Without this, Alpine peaks/valleys differ by +/-800 m -> +/-90 hPa surface & Z500 error!
        d_ps = sfc_data["PS"]
        if self.d_hsurf_icon is not None:
            GAMMA_TER = 0.0065
            d_z_sfc = d_z3d_w[0]
            d_dz_ter = d_z_sfc - self.d_hsurf_icon

            # Above ICON-EU terrain (peaks): integrate hydrostatic z_icon upward through bottom 25 levels
            # and log-p interpolate at exact d_z_sfc (captures real winter inversions accurately).
            z_prev = self.d_hsurf_icon.copy()
            p_prev = cp.maximum(d_ps, 10000.0)
            tv_prev = cp.clip(sfc_data["T_2M"], 180.0, 340.0) * (1.0 + 0.608 * cp.maximum(sfc_data["QV_2M"], 0.0))
            d_ps_above = p_prev.copy()
            found_above = cp.abs(d_dz_ter) < 1.0e-3
            k_bot_start = n_icon_levs - 1
            k_bot_end = max(0, n_icon_levs - 25)
            for k_ic in range(k_bot_start, k_bot_end - 1, -1):
                p_k = cp.minimum(cp.maximum(d_p_icon_3d[k_ic], 100.0), p_prev)
                tv_k = cp.clip(d_t_icon_3d[k_ic], 180.0, 340.0) * (1.0 + 0.608 * cp.maximum(d_qv_icon_3d[k_ic], 0.0))
                tv_mid = 0.5 * (tv_prev + tv_k)
                dz_step = cp.maximum((RD * tv_mid / GRAV) * cp.log(cp.maximum(p_prev / p_k, 1.0)), 0.0)
                z_k = z_prev + dz_step
                in_bracket = (~found_above) & (d_z_sfc >= z_prev) & (d_z_sfc <= z_k)
                frac = cp.clip((d_z_sfc - z_prev) / cp.maximum(z_k - z_prev, 1.0e-3), 0.0, 1.0)
                p_interp = cp.exp((1.0 - frac) * cp.log(p_prev) + frac * cp.log(p_k))
                d_ps_above = cp.where(in_bracket, p_interp, d_ps_above)
                found_above = found_above | in_bracket
                z_prev = z_k
                p_prev = p_k
                tv_prev = tv_k

            # Below ICON-EU terrain (deep 2 km valleys) or fallback: polytropic moist-virtual extrapolation
            tv_bot = cp.clip(d_t_icon_3d[-1], 220.0, 330.0) * (1.0 + 0.608 * cp.maximum(d_qv_icon_3d[-1], 0.0))
            p_extrap = d_ps * cp.power(cp.maximum(1.0 - GAMMA_TER * d_dz_ter / tv_bot, 0.2), GRAV / (RD * GAMMA_TER))
            d_ps = cp.where(found_above, d_ps_above, p_extrap).astype(cp.float32)

            # Lapse-adjust land T_2M and T_G onto child terrain, and set inland lakes/rivers (non-coastal water)
            # to realistic local thermal equilibrium (0.75 * T_SO_18_adj + 0.25 * T_2M_adj, fallback T_2M_adj).
            if self.d_fr_land is not None:
                is_land = self.d_fr_land >= 0.5
                t2m_adj = cp.clip(sfc_data["T_2M"] - GAMMA_TER * d_dz_ter, 210.0, 335.0)
                sfc_data["T_2M"] = cp.where(is_land, t2m_adj, sfc_data["T_2M"])
                sfc_data["T_G"] = cp.where(is_land, cp.clip(sfc_data["T_G"] - GAMMA_TER * d_dz_ter, 210.0, 335.0), sfc_data["T_G"])
                if self._d_is_coastal_sea is not None:
                    is_inland_water = (~is_land) & (~self._d_is_coastal_sea)
                    if self._d_inland_lake_t is not None:
                        t_lake_eq = cp.clip(cp.float32(0.75) * self._d_inland_lake_t + cp.float32(0.25) * t2m_adj, 273.5, 305.0)
                    else:
                        t_lake_eq = cp.clip(t2m_adj, 273.5, 305.0)
                    sfc_data["T_G"] = cp.where(is_inland_water, t_lake_eq, sfc_data["T_G"])
                    sfc_data["T_2M"] = cp.where(is_inland_water, t2m_adj, sfc_data["T_2M"])
            else:
                sfc_data["T_2M"] = cp.clip(sfc_data["T_2M"] - GAMMA_TER * d_dz_ter, 210.0, 335.0)
                sfc_data["T_G"] = cp.clip(sfc_data["T_G"] - GAMMA_TER * d_dz_ter, 210.0, 335.0)

        dps_synoptic = d_ps - p_base_sfc
        d_target_p = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)
        d_pprime_cz = cp.zeros((NZ, TOTAL_2D), dtype=cp.float32)

        for k in range(NZ):
            ratio = p_base_3d[k] / p_base_sfc
            d_pprime_cz[k] = dps_synoptic * ratio
            d_target_p[k] = p_base_3d[k] + d_pprime_cz[k]

        # 4-5. Fixed-Point Hydrostatic Vertical Interpolation (3 iterations -> < 0.05 hPa convergence!)
        # Includes polytropic valley extrapolation below parent surface (fixes ~5 K Alpine valley bias!)
        # and exact compressible moist hydrostatic integration matching dycore_rk3_hevi.cu (incl. hyd_base_corr).
        d_u_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_v_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_t_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_qv_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)

        d_p_icon_sfc = cp.maximum(d_p_icon_3d[-1], 1000.0)
        d_t_icon_sfc = d_t_icon_3d[-1]
        poly_exp = np.float32(RD * 0.0065 / GRAV)

        def _apply_valley_extrap(d_t_flat, d_qv_flat, d_p_tgt_2d):
            t_2d = d_t_flat.reshape((NZ, TOTAL_2D))
            q_2d = cp.maximum(d_qv_flat.reshape((NZ, TOTAL_2D)), 0.0)
            below = d_p_tgt_2d > d_p_icon_sfc[None, :]
            t_ext = d_t_icon_sfc[None, :] * cp.power(cp.maximum(d_p_tgt_2d / d_p_icon_sfc[None, :], 0.5), poly_exp)
            t_out = cp.where(below, cp.clip(t_ext, 180.0, 340.0), t_2d)
            tc = t_out - 273.15
            es = 611.2 * cp.exp((17.67 * tc) / cp.maximum(tc + 243.5, 50.0))
            qs = (0.622 * es) / cp.maximum(d_p_tgt_2d - 0.378 * es, 1000.0)
            q_out = cp.where(below, cp.minimum(q_2d, qs), q_2d)
            return t_out.reshape(TOTAL_3D).astype(cp.float32), q_out.reshape(TOTAL_3D).astype(cp.float32)

        def _hydrostatic_rebalance_pass(d_th_flat, d_qv_flat):
            # Exact discrete compressible moist hydrostatic integration matching dycore_rk3_hevi.cu
            d_pprime_cz[0] = dps_synoptic
            theta_view = d_th_flat.reshape((NZ, TOTAL_2D))
            qv_view = cp.maximum(d_qv_flat.reshape((NZ, TOTAL_2D)), 0.0)
            for k in range(NZ - 1):
                dz = d_z3d_w[k + 1] - d_z3d_w[k]
                t_b0 = theta_base_3d[k] * (p_base_3d[k] / 100000.0) ** KAPPA
                rho_b0 = p_base_3d[k] / (RD * t_b0)
                p_tot0 = cp.maximum(p_base_3d[k] + d_pprime_cz[k], 1000.0)
                t_act0 = theta_view[k] * (p_tot0 / 100000.0) ** KAPPA
                rho_act0 = p_tot0 / (RD * t_act0 * (1.0 + 0.608 * qv_view[k]))
                pp_pred = d_pprime_cz[k] + dz * GRAV * (rho_b0 - rho_act0)

                t_b1 = theta_base_3d[k + 1] * (p_base_3d[k + 1] / 100000.0) ** KAPPA
                rho_b1 = p_base_3d[k + 1] / (RD * t_b1)
                hyd_base_corr = -((p_base_3d[k + 1] - p_base_3d[k]) + 0.5 * (rho_b0 + rho_b1) * GRAV * dz)
                pp_next = pp_pred + hyd_base_corr
                for _it in range(2):
                    p_tot1 = cp.maximum(p_base_3d[k + 1] + pp_next, 1000.0)
                    t_act1 = theta_view[k + 1] * (p_tot1 / 100000.0) ** KAPPA
                    rho_act1 = p_tot1 / (RD * t_act1 * (1.0 + 0.608 * qv_view[k + 1]))
                    pp_next = d_pprime_cz[k] + 0.5 * dz * GRAV * ((rho_b0 - rho_act0) + (rho_b1 - rho_act1)) + hyd_base_corr
                d_pprime_cz[k + 1] = pp_next

        for _ in range(3):
            self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_t_icon_3d, n_icon_levs, d_target_p, d_t_cz))
            self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_qv_icon_3d, n_icon_levs, d_target_p, d_qv_cz))
            d_t_cz, d_qv_cz = _apply_valley_extrap(d_t_cz, d_qv_cz, d_target_p)
            d_theta_cz = d_t_cz * (100000.0 / cp.maximum(d_target_p.reshape(TOTAL_3D), 1000.0)) ** KAPPA
            _hydrostatic_rebalance_pass(d_theta_cz, d_qv_cz)
            d_target_p = p_base_3d + d_pprime_cz

        # Final interpolation of all prognostic fields at exact converged hydrostatic pressure
        self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_u_icon_3d, n_icon_levs, d_target_p, d_u_cz))
        self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_v_icon_3d, n_icon_levs, d_target_p, d_v_cz))
        self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_t_icon_3d, n_icon_levs, d_target_p, d_t_cz))
        self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_qv_icon_3d, n_icon_levs, d_target_p, d_qv_cz))
        d_t_cz, d_qv_cz = _apply_valley_extrap(d_t_cz, d_qv_cz, d_target_p)
        d_theta_cz = d_t_cz * (100000.0 / cp.maximum(d_target_p.reshape(TOTAL_3D), 1000.0)) ** KAPPA
        # Final exact hydrostatic pass so saved (theta, qv, p_prime) match dycore_rk3_hevi.cu to machine precision
        _hydrostatic_rebalance_pass(d_theta_cz, d_qv_cz)
        d_target_p = p_base_3d + d_pprime_cz

        d_qc_cz = None
        d_qi_cz = None
        if has_qc:
            d_qc_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)
            self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_qc_icon_3d, n_icon_levs, d_target_p, d_qc_cz))
            d_qc_cz = cp.where(d_qc_cz >= cp.float32(1.0e-7), cp.clip(d_qc_cz, cp.float32(0.0), cp.float32(0.015)), cp.float32(0.0))
        if has_qi:
            d_qi_cz = cp.zeros(TOTAL_3D, dtype=cp.float32)
            self.k_vinterp(self.blocks_2d, self.threads_2d, (d_p_icon_3d, d_qi_icon_3d, n_icon_levs, d_target_p, d_qi_cz))
            d_qi_cz = cp.where(d_qi_cz >= cp.float32(1.0e-7), cp.clip(d_qi_cz, cp.float32(0.0), cp.float32(0.015)), cp.float32(0.0))
        if has_qc or has_qi:
            qc_max_g = float(cp.max(d_qc_cz)) * 1000.0 if has_qc else 0.0
            qi_max_g = float(cp.max(d_qi_cz)) * 1000.0 if has_qi else 0.0
            print(f" -> Ingested ICON cloud hydrometeors (QC max={qc_max_g:.3f} g/kg, QI max={qi_max_g:.3f} g/kg).")

        cp.cuda.Stream.null.synchronize()
        t_proc = time.time() - t_proc_start
        print(f" -> GPU processing complete in {t_proc:.2f} s.")

        # 5b. Initial Land, Soil, Snow & Vegetation Conditions (fhour == 0 only, if available)
        land_payload = {}
        if int(fhour) == 0 and (not minimal_lbc):
            land_payload = self._process_initial_land_fields(hour_dir, grid_meta)
            if "snow_we" in land_payload and self.d_fr_land is not None:
                d_swe0 = cp.asarray(land_payload["snow_we"].reshape(TOTAL_2D), dtype=cp.float32)
                has_snow0 = (self.d_fr_land >= 0.5) & (d_swe0 > 0.05)
                sfc_data["T_G"] = cp.where(has_snow0, cp.minimum(sfc_data["T_G"], cp.float32(273.15)), sfc_data["T_G"])

        # 6. Save LBC / IC package
        print(f" -> Saving LBC package to {out_file} (compress={compress}, minimal={minimal_lbc})...")
        payload = {
            "fhour": np.int32(fhour),
            "valid_sec": np.float64(float(fhour) * 3600.0),
            "u": d_u_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE)),
            "v": d_v_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE)),
            "theta": d_theta_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE)),
            "p_prime": d_pprime_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE)),
            "qv": d_qv_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE)),
            "ps": d_ps.get().reshape((NY_STRIDE, NX_STRIDE)),
            "t2m": sfc_data["T_2M"].get().reshape((NY_STRIDE, NX_STRIDE)),
            "q2m": sfc_data["QV_2M"].get().reshape((NY_STRIDE, NX_STRIDE)),
            "u10m": d_u10m.get().reshape((NY_STRIDE, NX_STRIDE)),
            "v10m": d_v10m.get().reshape((NY_STRIDE, NX_STRIDE)),
            "tg": sfc_data["T_G"].get().reshape((NY_STRIDE, NX_STRIDE)),
        }
        if land_payload:
            payload.update(land_payload)
        if not minimal_lbc:
            if d_qc_cz is not None:
                payload["qc"] = d_qc_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE))
            if d_qi_cz is not None:
                payload["qi"] = d_qi_cz.get().reshape((NZ, NY_STRIDE, NX_STRIDE))
            payload["p"] = d_target_p.get().reshape((NZ, NY_STRIDE, NX_STRIDE))
            payload["p_base"] = p_base_3d.get().reshape((NZ, NY_STRIDE, NX_STRIDE))
            payload["theta_base"] = theta_base_3d.get().reshape((NZ, NY_STRIDE, NX_STRIDE))
            payload["davies_weights"] = self.d_davies_weights.get()
        # Pack lateral rim hydrometeors whenever QC/QI are present (including fhour=0 for ICON-EU & ICON-D2!)
        if d_qc_cz is not None or d_qi_cz is not None:
            rim_cols, _ = build_rim_mapping(self.d_davies_weights.get())
            if d_qc_cz is not None:
                qc_2d = d_qc_cz.get().reshape((NZ, TOTAL_2D))
                payload["qc_rim"] = np.ascontiguousarray(qc_2d[:, rim_cols], dtype=np.float32)
            if d_qi_cz is not None:
                qi_2d = d_qi_cz.get().reshape((NZ, TOTAL_2D))
                payload["qi_rim"] = np.ascontiguousarray(qi_2d[:, rim_cols], dtype=np.float32)

        save_fn = np.savez_compressed if compress else np.savez
        save_fn(out_file, **payload)
        del payload
        cp.get_default_pinned_memory_pool().free_all_blocks()
        file_size_mb = out_file.stat().st_size / (1024**2)
        print(f" -> LBC package saved successfully ({file_size_mb:.2f} MB).")
        return out_file

    def _process_initial_land_fields(self, hour_dir, grid_meta):
        """
        Reads ICON-EU initial soil temperature/moisture (T_SO, W_SO), snowpack
        (W_SNOW, H_SNOW, RHO_SNOW), and invariant land surface descriptors
        (SOILTYP, PLCOV, LAI), maps them cleanly to the 2 km Lambert grid with
        coastal-safe masked interpolation, and performs mass-conserving vertical
        depth mapping onto the 6 CZ-NM soil layers.
        """
        nlat_icon, nlon_icon, lat_min_icon, lon_min_icon, dlat_icon, dlon_icon = grid_meta
        invariant_dir = self.data_root / "invariant"
        payload = {}

        def _interp_2d(arr_icon, kernel=None, d_mask=None, fallback=0.0):
            d_in = cp.asarray(np.ascontiguousarray(arr_icon, dtype=np.float32))
            d_out = cp.zeros(TOTAL_2D, dtype=cp.float32)
            if kernel is None or kernel == "bilinear":
                self.k_interp_2d(
                    self.blocks_2d, self.threads_2d,
                    (
                        d_in, nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, d_out,
                    ),
                )
            elif kernel == "nearest":
                self.k_interp_nearest(
                    self.blocks_2d, self.threads_2d,
                    (
                        d_in, nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, d_out,
                    ),
                )
            elif kernel == "masked":
                self.k_interp_soil_masked(
                    self.blocks_2d, self.threads_2d,
                    (
                        d_in, d_mask, nlat_icon, nlon_icon,
                        np.float32(lat_min_icon), np.float32(lon_min_icon),
                        np.float32(dlat_icon), np.float32(dlon_icon),
                        self.d_lat, self.d_lon, np.float32(fallback), d_out,
                    ),
                )
            return d_out.get().reshape((NY_STRIDE, NX_STRIDE))

        # 1. SOILTYP (ICON TERRA 1..9 -> USDA 1..12) + native valid-soil & land masks
        # ICON TERRA: 1=Ice, 2=Rock, 3=Sand, 4=Sandy Loam, 5=Loam, 6=Loamy Clay, 7=Clay, 8=Peat, 9=Sea
        # CZ-NM USDA (common.cuh): 1=Sand, 2=Loamy Sand, 3=Sandy Loam, 4=Silt Loam, 5=Loam,
        #                          8=Clay Loam, 11=Clay, 12=Peat
        icon_soil_path = invariant_dir / "SOILTYP.grib2"
        d_soil_mask = None
        d_land_mask = None
        soil_type_cz = None
        if icon_soil_path.exists():
            arr_st = self._read_grib2_2d(icon_soil_path)[0]
            st_int_icon = np.rint(arr_st).astype(np.int32)
            # Active porous soils (3..8) carry real W_SO > 0 in ICON; 1(Ice), 2(Rock), 9(Sea) have W_SO=0
            d_soil_mask = cp.asarray(((st_int_icon >= 3) & (st_int_icon <= 8)).astype(np.float32))
            d_land_mask = cp.asarray((st_int_icon != 9).astype(np.float32))

            st_cz_raw = np.rint(_interp_2d(arr_st, kernel="nearest")).astype(np.int32)
            st_cz_raw = np.clip(st_cz_raw, 0, 9)
            terra_to_usda = np.array([4, 2, 1, 1, 3, 5, 8, 11, 12, 4], dtype=np.int16)
            soil_type_cz = terra_to_usda[st_cz_raw]
            payload["soil_type"] = soil_type_cz

            # Bilinearly interpolate continuous USDA soil hydraulic tables from ICON-EU SOILTYP
            # (eliminates 6.5 km staircase cliffs on LH, SMOIS, TSK, and T2 across lowlands!)
            usda_icon = terra_to_usda[np.clip(st_int_icon, 0, 9)]
            _tbl_thsat  = np.array([0.43, 0.395, 0.410, 0.435, 0.485, 0.451, 0.420, 0.477, 0.476, 0.426, 0.492, 0.482, 0.860], dtype=np.float32)
            _tbl_thfc   = np.array([0.28, 0.135, 0.150, 0.195, 0.255, 0.240, 0.255, 0.322, 0.325, 0.310, 0.370, 0.367, 0.520], dtype=np.float32)
            _tbl_thwilt = np.array([0.12, 0.068, 0.075, 0.114, 0.130, 0.125, 0.148, 0.197, 0.201, 0.205, 0.250, 0.265, 0.395], dtype=np.float32)
            _tbl_psisat = np.array([0.35, 0.035, 0.055, 0.147, 0.759, 0.355, 0.135, 0.617, 0.263, 0.098, 0.324, 0.468, 0.100], dtype=np.float32)
            _tbl_ksat   = np.array([3.5e-6, 1.76e-4, 1.56e-4, 3.47e-5, 7.20e-6, 6.95e-6, 6.30e-6, 1.70e-6, 2.45e-6, 2.17e-6, 1.03e-6, 1.28e-6, 8.00e-6], dtype=np.float32)
            _tbl_b      = np.array([5.0,  4.05,  4.38,  4.90,  5.30,  5.39,  7.12,  7.75,  8.52,  10.4,  10.4,  11.4,  7.75], dtype=np.float32)
            payload["soil_thsat"]  = _interp_2d(_tbl_thsat[usda_icon],  kernel="masked", d_mask=d_soil_mask, fallback=0.485).astype(np.float32)
            payload["soil_thfc"]   = _interp_2d(_tbl_thfc[usda_icon],   kernel="masked", d_mask=d_soil_mask, fallback=0.255).astype(np.float32)
            payload["soil_thwilt"] = _interp_2d(_tbl_thwilt[usda_icon], kernel="masked", d_mask=d_soil_mask, fallback=0.130).astype(np.float32)
            payload["soil_psisat"] = _interp_2d(_tbl_psisat[usda_icon], kernel="masked", d_mask=d_soil_mask, fallback=0.355).astype(np.float32)
            payload["soil_ksat"]   = np.exp(_interp_2d(np.log(_tbl_ksat[usda_icon]), kernel="masked", d_mask=d_soil_mask, fallback=float(np.log(7.2e-6)))).astype(np.float32)
            payload["soil_bexp"]   = _interp_2d(_tbl_b[usda_icon],      kernel="masked", d_mask=d_soil_mask, fallback=5.30).astype(np.float32)

        # 2. PLCOV (%) -> veg_frac [0..1] and LAI
        plcov_path = invariant_dir / "PLCOV.grib2"
        if plcov_path.exists():
            arr_plc = np.clip(self._read_grib2_2d(plcov_path)[0] / 100.0, 0.0, 1.0)
            if d_land_mask is not None:
                veg_cz = _interp_2d(arr_plc, kernel="masked", d_mask=d_land_mask, fallback=0.4)
            else:
                veg_cz = _interp_2d(arr_plc, kernel="bilinear")
            payload["veg_frac"] = np.clip(veg_cz, 0.0, 1.0).astype(np.float32)

        lai_path = invariant_dir / "LAI.grib2"
        if lai_path.exists():
            arr_lai = np.clip(self._read_grib2_2d(lai_path)[0], 0.0, 7.0)
            if d_land_mask is not None:
                lai_cz = _interp_2d(arr_lai, kernel="masked", d_mask=d_land_mask, fallback=0.5)
            else:
                lai_cz = _interp_2d(arr_lai, kernel="bilinear")
            payload["lai"] = np.clip(lai_cz, 0.05, 6.0).astype(np.float32)

        # 3. Initial Snowpack (W_SNOW [kg/m^2], H_SNOW [m], RHO_SNOW [kg/m^3])
        wsnow_path = hour_dir / "W_SNOW.grib2"
        if wsnow_path.exists():
            arr_wsn = np.maximum(self._read_grib2_2d(wsnow_path)[0], 0.0)
            swe_cz = np.maximum(_interp_2d(arr_wsn, kernel="bilinear"), 0.0)

            hsnow_path = hour_dir / "H_SNOW.grib2"
            if hsnow_path.exists():
                arr_hsn = np.maximum(self._read_grib2_2d(hsnow_path)[0], 0.0)
                sh_cz = np.maximum(_interp_2d(arr_hsn, kernel="bilinear"), 0.0)
            else:
                sh_cz = np.zeros_like(swe_cz)

            rhosnow_path = hour_dir / "RHO_SNOW.grib2"
            if rhosnow_path.exists():
                arr_rsn = self._read_grib2_2d(rhosnow_path)[0]
                if d_land_mask is not None:
                    mask_sn = cp.asarray((arr_rsn > 40.0).astype(np.float32))
                    srho_cz = _interp_2d(arr_rsn, kernel="masked", d_mask=mask_sn, fallback=180.0)
                else:
                    srho_cz = _interp_2d(arr_rsn, kernel="bilinear")
                srho_cz = np.clip(srho_cz, 80.0, 450.0)
            else:
                srho_cz = np.where(sh_cz > 1.0e-3, np.clip(swe_cz / np.maximum(sh_cz, 1.0e-4), 80.0, 450.0), 180.0)

            # Enforce zero depth/default density where SWE negligible (< 0.05 kg/m^2)
            has_snow = swe_cz > 0.05
            swe_cz = np.where(has_snow, swe_cz, 0.0).astype(np.float32)
            srho_cz = np.where(has_snow, np.clip(srho_cz, 80.0, 450.0), 150.0).astype(np.float32)
            sh_cz = np.where(has_snow, np.where(sh_cz > 1.0e-4, sh_cz, swe_cz / srho_cz), 0.0).astype(np.float32)
            payload["snow_we"] = swe_cz
            payload["snow_h"] = sh_cz
            payload["snow_rho"] = srho_cz

            # 3b. Snow-free underlying surface albedo (ALB_RAD [%] masked to snow-free land)
            albrad_path = hour_dir / "ALB_RAD.grib2"
            if albrad_path.exists():
                arr_alb = np.clip(self._read_grib2_2d(albrad_path)[0] / 100.0, 0.05, 0.85)
                if d_land_mask is not None:
                    d_snowfree_mask = cp.asarray(
                        ((st_int_icon != 9) & (arr_wsn < 0.5) & (arr_alb < 0.40)).astype(np.float32)
                    )
                    alb_bare = _interp_2d(arr_alb, kernel="masked", d_mask=d_snowfree_mask, fallback=0.17)
                else:
                    alb_bare = _interp_2d(arr_alb, kernel="bilinear")
                # Under permanent Alpine snowpack where no nearby snow-free cell existed, blend veg fallback
                if "veg_frac" in payload:
                    veg_fallback = 0.22 - 0.08 * payload["veg_frac"]
                    alb_bare = np.where(swe_cz > 10.0, np.minimum(alb_bare, veg_fallback), alb_bare)
                payload["albedo_bare"] = np.clip(alb_bare, 0.08, 0.36).astype(np.float32)

        # 3c. Subgrid land-use + orographic roughness length Z0 [m]
        z0_path = hour_dir / "Z0.grib2"
        if z0_path.exists():
            arr_z0 = np.clip(self._read_grib2_2d(z0_path)[0], 0.0002, 3.0)
            if d_land_mask is not None:
                z0_land_cz = _interp_2d(arr_z0, kernel="masked", d_mask=d_land_mask, fallback=0.15)
                d_sea_mask = cp.asarray((st_int_icon == 9).astype(np.float32))
                z0_sea_cz = _interp_2d(arr_z0, kernel="masked", d_mask=d_sea_mask, fallback=0.001)
                static_cache = self.src_dir.parent / "data" / "static" / STATIC_FILENAME
                if static_cache.exists():
                    with np.load(static_cache) as st_c:
                        if "fr_land" in st_c:
                            is_land_cz = st_c["fr_land"].reshape((NY_STRIDE, NX_STRIDE)) > 0.5
                        else:
                            is_land_cz = _interp_2d(((st_int_icon != 9).astype(np.float32)), kernel="nearest") > 0.5
                else:
                    is_land_cz = _interp_2d(((st_int_icon != 9).astype(np.float32)), kernel="nearest") > 0.5
                z0_cz = np.where(is_land_cz, np.clip(z0_land_cz, 0.01, 2.5), np.clip(z0_sea_cz, 0.0002, 0.005))
            else:
                z0_cz = np.clip(_interp_2d(arr_z0, kernel="bilinear"), 0.0002, 2.5)
            payload["z0"] = z0_cz.astype(np.float32)

        # 4. 6-Layer Soil Temperature T_SO [K] (vertical depth interp -> SOIL_Z_MID)
        tso_depths_cm = [0, 2, 6, 18, 54, 162]
        tso_paths = [hour_dir / f"T_SO_{d}.grib2" for d in tso_depths_cm]
        if all(p.exists() for p in tso_paths):
            z_icon_t = np.array([0.00, 0.02, 0.06, 0.18, 0.54, 1.62], dtype=np.float32)
            z_cz_t = np.array(SOIL_Z_MID, dtype=np.float32)  # [0.01, 0.05, 0.15, 0.37, 0.81, 1.60]
            t_icon_interp = np.stack(
                [
                    _interp_2d(
                        self._read_grib2_2d(p)[0],
                        kernel=("masked" if d_land_mask is not None else "bilinear"),
                        d_mask=d_land_mask,
                        fallback=283.15,
                    )
                    for p in tso_paths
                ],
                axis=0,
            )  # [6, NY_STRIDE, NX_STRIDE]
            soil_t_cz = np.zeros((NSOIL, NY_STRIDE, NX_STRIDE), dtype=np.float32)
            dz_ter_np = None
            is_land_np = None
            if self.d_hsurf_icon is not None:
                dz_ter_np = (self.d_z3d_w[0] - self.d_hsurf_icon).get().reshape((NY_STRIDE, NX_STRIDE))
                if self.d_fr_land is not None:
                    is_land_np = self.d_fr_land.get().reshape((NY_STRIDE, NX_STRIDE)) >= 0.5
            for k in range(NSOIL):
                zk = float(z_cz_t[k])
                idx_hi = int(np.searchsorted(z_icon_t, zk, side="right"))
                idx_hi = min(max(idx_hi, 1), len(z_icon_t) - 1)
                idx_lo = idx_hi - 1
                w = (zk - z_icon_t[idx_lo]) / (z_icon_t[idx_hi] - z_icon_t[idx_lo])
                tk = (1.0 - w) * t_icon_interp[idx_lo] + w * t_icon_interp[idx_hi]
                if dz_ter_np is not None:
                    if is_land_np is not None:
                        tk = np.where(is_land_np, tk - 0.0065 * dz_ter_np, tk)
                    else:
                        tk = tk - 0.0065 * dz_ter_np
                soil_t_cz[k] = np.clip(tk, 230.0, 330.0)
            payload["soil_t"] = soil_t_cz

        # 5. 6-Layer Soil Moisture Transfer via Soil Moisture Index (SMI)
        #    CRITICAL: ICON-EU W_SO is volumetric moisture tied to ICON-EU's 6.5 km TERRA SOILTYP.
        #    Transferring raw volumetric W_SO onto SoilGrids 250m hydraulics causes massive false
        #    wilting (LH ~20 W/m2) or false saturation (LH ~340 W/m2) wherever ICON vs SoilGrids
        #    soil textures differ! Instead, convert W_SO -> dimensionless SMI on ICON-EU's native
        #    grid using official DWD TERRA constants (SOILTYP 3..8), interpolate the smooth SMI
        #    field to 2 km, and reconstruct volumetric soil_m for SoilGrids 250m hydraulics.
        wso_depths_cm = [0, 1, 3, 9, 27, 81]
        wso_dz_m = [0.01, 0.02, 0.06, 0.18, 0.54, 1.62]
        wso_paths = [hour_dir / f"W_SO_{d}.grib2" for d in wso_depths_cm]
        if all(p.exists() for p in wso_paths):
            # Official DWD ICON-EU TERRA soil hydraulic lookup (index = SOILTYP 0..9; active = 3..8)
            terra_ad  = np.array([0.035, 0.035, 0.035, 0.012, 0.030, 0.035, 0.060, 0.065, 0.098, 0.035], dtype=np.float32)
            terra_wp  = np.array([0.110, 0.110, 0.110, 0.042, 0.100, 0.110, 0.185, 0.257, 0.265, 0.110], dtype=np.float32)
            terra_fc  = np.array([0.340, 0.340, 0.340, 0.196, 0.260, 0.340, 0.370, 0.463, 0.763, 0.340], dtype=np.float32)
            terra_sat = np.array([0.455, 0.455, 0.455, 0.364, 0.445, 0.455, 0.475, 0.507, 0.863, 0.455], dtype=np.float32)

            use_native_smi = icon_soil_path.exists()
            if use_native_smi:
                st_c = np.clip(st_int_icon, 0, 9)
                ad_i  = terra_ad[st_c]
                wp_i  = terra_wp[st_c]
                fc_i  = terra_fc[st_c]
                sat_i = terra_sat[st_c]

            smi_icon_cz = []
            theta_icon_cz = []
            for p, dz_m in zip(wso_paths, wso_dz_m):
                arr_wso = np.maximum(self._read_grib2_2d(p)[0], 0.0)
                theta_v = arr_wso / (dz_m * 1000.0)  # kg/m^2 -> volumetric m^3/m^3
                mask_this = d_soil_mask if d_soil_mask is not None else cp.asarray((theta_v > 0.005).astype(np.float32))
                if use_native_smi:
                    s_lo  = -(wp_i - theta_v) / np.maximum(wp_i - ad_i, 1.0e-3)
                    s_mid = (theta_v - wp_i) / np.maximum(fc_i - wp_i, 1.0e-3)
                    s_hi  = 1.0 + (theta_v - fc_i) / np.maximum(sat_i - fc_i, 1.0e-3)
                    smi_v = np.clip(np.where(theta_v < wp_i, s_lo, np.where(theta_v <= fc_i, s_mid, s_hi)), -1.0, 2.0)
                    smi_icon_cz.append(_interp_2d(smi_v, kernel="masked", d_mask=mask_this, fallback=0.45))
                else:
                    theta_icon_cz.append(_interp_2d(theta_v, kernel="masked", d_mask=mask_this, fallback=0.24))

            usda_thsat  = np.array([0.43, 0.395, 0.410, 0.435, 0.485, 0.451, 0.420, 0.477, 0.476, 0.426, 0.492, 0.482, 0.860], dtype=np.float32)
            usda_thfc   = np.array([0.28, 0.135, 0.150, 0.195, 0.255, 0.240, 0.255, 0.322, 0.325, 0.310, 0.370, 0.367, 0.520], dtype=np.float32)
            usda_thwilt = np.array([0.12, 0.068, 0.075, 0.114, 0.130, 0.125, 0.148, 0.197, 0.201, 0.205, 0.250, 0.265, 0.395], dtype=np.float32)
            if self._static_soil_thsat is not None and self._static_soil_thfc is not None and self._static_soil_thwilt is not None:
                thsat_2d  = self._static_soil_thsat
                thfc_2d   = self._static_soil_thfc
                thwilt_2d = self._static_soil_thwilt
            elif "soil_thsat" in payload:
                thsat_2d  = payload["soil_thsat"]
                thfc_2d   = payload["soil_thfc"]
                thwilt_2d = payload["soil_thwilt"]
            elif soil_type_cz is not None:
                st_idx    = np.clip(soil_type_cz, 0, 12)
                thsat_2d  = usda_thsat[st_idx]
                thfc_2d   = usda_thfc[st_idx]
                thwilt_2d = usda_thwilt[st_idx]
            else:
                thsat_2d, thfc_2d, thwilt_2d = np.float32(0.485), np.float32(0.255), np.float32(0.130)

            def _overlap_6(src_6):
                out_6 = np.zeros((NSOIL, NY_STRIDE, NX_STRIDE), dtype=np.float32)
                out_6[0] = 0.5 * src_6[0] + 0.5 * src_6[1]
                out_6[1] = (1.0 / 6.0) * src_6[1] + (5.0 / 6.0) * src_6[2]
                out_6[2] = (1.0 / 14.0) * src_6[2] + (13.0 / 14.0) * src_6[3]
                out_6[3] = (5.0 / 30.0) * src_6[3] + (25.0 / 30.0) * src_6[4]
                out_6[4] = (29.0 / 58.0) * src_6[4] + (29.0 / 58.0) * src_6[5]
                out_6[5] = src_6[5]
                return out_6

            if use_native_smi:
                soil_smi_cz = _overlap_6(smi_icon_cz)
                payload["soil_smi"] = soil_smi_cz
                thad_2d = np.maximum(0.35 * thwilt_2d, 0.015)
                soil_m_cz = np.zeros((NSOIL, NY_STRIDE, NX_STRIDE), dtype=np.float32)
                for k in range(NSOIL):
                    s = soil_smi_cz[k]
                    th_lo  = thwilt_2d + s * np.maximum(thwilt_2d - thad_2d, 1.0e-3)
                    th_mid = thwilt_2d + s * np.maximum(thfc_2d - thwilt_2d, 1.0e-3)
                    th_hi  = thfc_2d + (s - 1.0) * np.maximum(thsat_2d - thfc_2d, 1.0e-3)
                    soil_m_cz[k] = np.clip(np.where(s < 0.0, th_lo, np.where(s <= 1.0, th_mid, th_hi)), 0.03, thsat_2d)
                payload["soil_m"] = soil_m_cz
            else:
                soil_m_cz = _overlap_6(theta_icon_cz)
                for k in range(NSOIL):
                    soil_m_cz[k] = np.clip(soil_m_cz[k], 0.03, thsat_2d)
                payload["soil_m"] = soil_m_cz

        if payload:
            print(f" -> Ingested ICON-EU real land/soil/snow IC fields: {sorted(payload.keys())}")
        else:
            print(" -> No ICON-EU soil/snow GRIB2 files found for h000; LSM will use fallback initialization.")
        return payload

    def process_hours(self, fhours, skip_existing=True, compress=False, minimal_tail=True):
        """Processes a multi-hour forecast sequence (fhours = [0, 1, 2, ...])."""
        files = []
        for idx, fh in enumerate(fhours):
            use_minimal = minimal_tail and (int(fh) > 0) and (idx > 0)
            files.append(
                self.process_hour(
                    int(fh),
                    skip_existing=skip_existing,
                    compress=compress,
                    minimal_lbc=use_minimal,
                )
            )
        return files

def main():
    parser = argparse.ArgumentParser(description="CZ-NM Regional ICON-EU LBC Pipeline")
    parser.add_argument("pos_hours", nargs="*", type=int, help="Optional positional forecast hours")
    parser.add_argument("--hours", type=int, nargs="+", default=None, help="Forecast hours to process (e.g. 0 1 2 3)")
    parser.add_argument("--data_root", type=str, default=None, help="Input ICON-EU directory (contains h000, h001, ...)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output LBC .npz directory")
    parser.add_argument("--skip_existing", action="store_true", help="Skip hours whose .npz already exists")
    parser.add_argument("--compress", action="store_true", help="Use slower zlib compression on .npz outputs")
    parser.add_argument("--full_all", action="store_true", help="Write redundant p_base/theta_base/davies_weights into fhour > 0 too")
    args = parser.parse_args()

    if args.hours is not None:
        fhours = args.hours
    elif args.pos_hours:
        fhours = args.pos_hours
    else:
        fhours = [0]

    pipeline = LBCPipeline(data_root=args.data_root, output_dir=args.output_dir)
    pipeline.process_hours(
        fhours,
        skip_existing=args.skip_existing,
        compress=args.compress,
        minimal_tail=(not args.full_all),
    )

if __name__ == "__main__":
    main()
