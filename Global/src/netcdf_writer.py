"""
src/netcdf_writer.py - High-Performance GPU-Accelerated NetCDF4 Exporter for CZ-NM
Performs GPU vertical interpolation to standard isobaric levels (850, 700, 500, 200, 50, 10 hPa)
and GPU horizontal remapping from C160 Cubed-Sphere to regular Lat-Lon grid.
Saves CF-compliant NetCDF4 files with zlib compression.
"""

import os
import time
from datetime import datetime, timedelta
import numpy as np
import netCDF4 as nc

from src.platform_paths import configure_cuda_env, default_global_out_dir
_CUDA_PATH, _CUDA_INC = configure_cuda_env()
import cupy as cp

from src.common_const import *

class CZNMNetCDFExporter:
    def __init__(
        self,
        output_dir=None,
        filename="cznm_seasonal_run.nc",
        dlat_deg=0.5,
        dlon_deg=0.5,
        plev_hpa=[1000.0, 850.0, 700.0, 500.0, 300.0, 200.0, 150.0, 100.0, 70.0, 50.0, 30.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0],
        zlib=True,
        complevel=2,
        init_date=None,
        n_cube=N_CUBE,
        d_ulon_scratch=None,
        d_vlat_scratch=None,
        bf16_level=0,
        on_step_callback=None,
        enable_nwp_extras=None,
        enable_soundings=None,
    ):
        self.n_cube     = int(n_cube)
        self.bf16_level = int(bf16_level)
        self.on_step_callback = on_step_callback
        self.enable_nwp_extras = (self.n_cube >= 220) if enable_nwp_extras is None else bool(enable_nwp_extras)
        self.enable_soundings  = (self.enable_nwp_extras and (on_step_callback is not None)) if enable_soundings is None else bool(enable_soundings)
        self.halo       = int(HALO)
        self.n_stride   = self.n_cube + 2 * self.halo
        self.panel_size = self.n_stride * self.n_stride
        self.total_2d   = 6 * self.panel_size
        self.total_3d   = NZ * self.total_2d

        self.output_dir = output_dir if output_dir is not None else default_global_out_dir()
        os.makedirs(self.output_dir, exist_ok=True)
        self.filepath = os.path.join(self.output_dir, filename)
        self.init_dt = self._parse_init_date(init_date)

        self.plev_hpa = np.array(plev_hpa, dtype=np.float32)
        self.plev_pa  = self.plev_hpa * 100.0 # Pa
        self.n_plev   = len(self.plev_hpa)

        self.dlat_deg = float(dlat_deg)
        self.dlon_deg = float(dlon_deg)
        self.lats = np.arange(-90.0, 90.0 + 1e-5, self.dlat_deg, dtype=np.float32)
        self.lons = np.arange(-180.0, 180.0, self.dlon_deg, dtype=np.float32)
        self.n_lat = len(self.lats)
        self.n_lon = len(self.lons)

        self.zlib = zlib
        self.complevel = complevel
        self.time_idx = 0

        # Load Post-Processing CUDA Module (Strict IEEE-754)
        nvrtc_opts = (
            "-std=c++17",
            f"-I{os.path.abspath('src')}",
            *([f"-I{_CUDA_INC}"] if _CUDA_INC else []),
            f"-DN_CUBE_CONFIG={self.n_cube}",
            f"-DNZ_CONFIG={NZ}",
            f"-DCZNM_BF16_LEVEL={self.bf16_level}",
        )
        with open("src/post_interp.cu", "r", encoding="utf-8") as f:
            self.mod_post = cp.RawModule(code=f.read(), options=nvrtc_opts)

        self.reconstruct_wind_k = self.mod_post.get_function("reconstruct_wind_kernel")
        self.vertical_interp_k  = self.mod_post.get_function("vertical_interp_plev_kernel")
        self.remap_latlon_k     = self.mod_post.get_function("remap_cube_to_latlon_kernel")
        self.remap_ocean_k      = self.mod_post.get_function("remap_ocean_to_latlon_kernel")
        self.cwp_sat_ir_k       = self.mod_post.get_function("compute_cwp_sat_ir_kernel")
        self.nwp_col_diag_k     = self.mod_post.get_function("compute_nwp_column_diag_kernel") if self.enable_nwp_extras else None
        self.extract_snd_k      = self.mod_post.get_function("extract_global_sounding_kernel") if self.enable_soundings else None

        # GPU buffers (alias caller's dead RK3 scratch for d_ulon/d_vlat when provided to save 2x 3D VRAM)
        self.d_plev_pa = cp.asarray(self.plev_pa, dtype=cp.float32)
        self.d_ulon = d_ulon_scratch if d_ulon_scratch is not None else cp.zeros(self.total_3d, dtype=cp.float32)
        self.d_vlat = d_vlat_scratch if d_vlat_scratch is not None else cp.zeros(self.total_3d, dtype=cp.float32)
        self.d_cwp  = cp.zeros(self.total_2d, dtype=cp.float32)

        self.d_z_plev = cp.zeros(self.n_plev * self.total_2d, dtype=cp.float32)
        self.d_t_plev = cp.zeros(self.n_plev * self.total_2d, dtype=cp.float32)
        self.d_u_plev = cp.zeros(self.n_plev * self.total_2d, dtype=cp.float32)
        self.d_v_plev = cp.zeros(self.n_plev * self.total_2d, dtype=cp.float32)
        self.d_rh_plev = cp.zeros(self.n_plev * self.total_2d, dtype=cp.float32) if self.enable_nwp_extras else None

        # Output regular grid GPU buffers
        n_pts_2d = self.n_lat * self.n_lon
        self.d_out_ps        = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_rain_nc   = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_rain_cv   = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_rain_tot  = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_tskin     = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_cwp       = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_sst       = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_ice       = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_mslp      = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_snow      = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_smoist    = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_olr       = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_swdown    = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_lwdown    = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_eta       = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_u_ocn     = cp.zeros(n_pts_2d, dtype=cp.float32)
        self.d_out_ice_thick = cp.zeros(n_pts_2d, dtype=cp.float32)

        n_pts_3d = self.n_plev * n_pts_2d
        self.d_out_z = cp.zeros(n_pts_3d, dtype=cp.float32)
        self.d_out_t = cp.zeros(n_pts_3d, dtype=cp.float32)
        self.d_out_u = cp.zeros(n_pts_3d, dtype=cp.float32)
        self.d_out_v = cp.zeros(n_pts_3d, dtype=cp.float32)

        # Kernel Launch Grids
        self.threads = (16, 16, 1)
        self.blocks_2d_in = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, 6)
        self.blocks_3d_in = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, 6 * NZ)
        self.blocks_remap = ((self.n_lon + 15) // 16, (self.n_lat + 15) // 16, 1)

        # Precompute cubed-sphere -> lat-lon bilinear indices & weights on GPU for fast 2D extras
        self._init_latlon_remap_weights()
        self.d_t2m_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_td2_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_sat_ir_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_u10_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_v10_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        self.d_mslp_cs = cp.zeros(self.total_2d, dtype=cp.float32)
        if self.enable_nwp_extras:
            self.d_rh2m_cs     = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_gust10m_cs  = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_pwat_cs     = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_cld_tot_cs  = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_cld_low_cs  = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_cld_mid_cs  = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_cld_high_cs = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_mucape_cs   = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sbcape_cs   = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sbcin_cs    = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sh01_cs     = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sh03_cs     = cp.zeros(self.total_2d, dtype=cp.float32)
            self.d_sh06_cs     = cp.zeros(self.total_2d, dtype=cp.float32)
        if self.enable_soundings:
            self.snd_stride = 3 if self.n_lat >= 600 else 2
            self.snd_plev_hpa = np.array(
                [1000, 975, 950, 925, 900, 875, 850, 825, 800, 750, 700, 650,
                 600, 550, 500, 450, 400, 350, 300, 250, 200, 150, 100, 70],
                dtype=np.float32,
            )
            self.d_snd_plev_hpa = cp.asarray(self.snd_plev_hpa, dtype=cp.float32)
            self.snd_lats = self.lats[::self.snd_stride].astype(np.float32)
            self.snd_lons = self.lons[::self.snd_stride].astype(np.float32)
            self.d_snd_lats_rad = cp.asarray(np.radians(self.snd_lats), dtype=cp.float32)
            self.d_snd_lons_rad = cp.asarray(np.radians(self.snd_lons), dtype=cp.float32)
            self._h_ter_static = None
        self._prev_rain_tot = None
        self._prev_snow_nc  = None
        self._static_written = False

        # Initialize NetCDF4 Dataset
        self._init_dataset()

    def _init_latlon_remap_weights(self):
        lon_rad = np.radians(self.lons)[None, :]
        lat_rad = np.radians(self.lats)[:, None]
        cos_lat = np.cos(lat_rad)
        x = np.broadcast_to(cos_lat * np.cos(lon_rad), (self.n_lat, self.n_lon)).ravel()
        y = np.broadcast_to(cos_lat * np.sin(lon_rad), (self.n_lat, self.n_lon)).ravel()
        z = np.broadcast_to(np.sin(lat_rad), (self.n_lat, self.n_lon)).ravel()

        ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
        p = np.zeros_like(x, dtype=np.int32)
        X = np.zeros_like(x, dtype=np.float64)
        Y = np.zeros_like(x, dtype=np.float64)

        m_x = (ax >= ay) & (ax >= az)
        m_p0 = m_x & (x > 0.0)
        m_p2 = m_x & (x <= 0.0)
        p[m_p0] = 0; X[m_p0] = y[m_p0] / x[m_p0];  Y[m_p0] = z[m_p0] / x[m_p0]
        p[m_p2] = 2; X[m_p2] = y[m_p2] / x[m_p2];  Y[m_p2] = -z[m_p2] / x[m_p2]

        m_y = (~m_x) & (ay >= az)
        m_p1 = m_y & (y > 0.0)
        m_p3 = m_y & (y <= 0.0)
        p[m_p1] = 1; X[m_p1] = -x[m_p1] / y[m_p1]; Y[m_p1] = z[m_p1] / y[m_p1]
        p[m_p3] = 3; X[m_p3] = -x[m_p3] / y[m_p3]; Y[m_p3] = -z[m_p3] / y[m_p3]

        m_z = (~m_x) & (~m_y)
        m_p4 = m_z & (z > 0.0)
        m_p5 = m_z & (z <= 0.0)
        p[m_p4] = 4; X[m_p4] = y[m_p4] / z[m_p4];  Y[m_p4] = -x[m_p4] / z[m_p4]
        p[m_p5] = 5; X[m_p5] = -y[m_p5] / z[m_p5]; Y[m_p5] = -x[m_p5] / z[m_p5]

        d_angle = (0.5 * np.pi) / self.n_cube
        fi = (np.arctan(X) + 0.25 * np.pi) / d_angle - 0.5
        fj = (np.arctan(Y) + 0.25 * np.pi) / d_angle - 0.5

        i0 = np.floor(fi).astype(np.int32)
        j0 = np.floor(fj).astype(np.int32)
        wi = (fi - i0).astype(np.float32)
        wj = (fj - j0).astype(np.float32)

        def cs_idx(pi, ii, jj):
            return pi * self.panel_size + (jj + self.halo) * self.n_stride + (ii + self.halo)

        self._cs_idx00 = cp.asarray(cs_idx(p, i0, j0), dtype=cp.int32)
        self._cs_idx10 = cp.asarray(cs_idx(p, i0 + 1, j0), dtype=cp.int32)
        self._cs_idx01 = cp.asarray(cs_idx(p, i0, j0 + 1), dtype=cp.int32)
        self._cs_idx11 = cp.asarray(cs_idx(p, i0 + 1, j0 + 1), dtype=cp.int32)
        self._cs_w00   = cp.asarray((1.0 - wi) * (1.0 - wj), dtype=cp.float32)
        self._cs_w10   = cp.asarray(wi * (1.0 - wj), dtype=cp.float32)
        self._cs_w01   = cp.asarray((1.0 - wi) * wj, dtype=cp.float32)
        self._cs_w11   = cp.asarray(wi * wj, dtype=cp.float32)

    def _remap_2d_gpu(self, d_field):
        out = (
            self._cs_w00 * d_field[self._cs_idx00]
            + self._cs_w10 * d_field[self._cs_idx10]
            + self._cs_w01 * d_field[self._cs_idx01]
            + self._cs_w11 * d_field[self._cs_idx11]
        )
        return cp.asnumpy(out).reshape(self.n_lat, self.n_lon).astype(np.float32)

    def _init_dataset(self):
        if os.path.exists(self.filepath):
            try:
                os.remove(self.filepath)
            except Exception:
                pass

        print(f"Creating NetCDF4 archive: {self.filepath}")
        try:
            self.ds = nc.Dataset(self.filepath, "w", format="NETCDF4")
        except PermissionError:
            base, ext = os.path.splitext(self.filepath)
            self.filepath = f"{base}_active{ext}"
            print(f"Warning: Output file was locked by active viewer. Writing to: {self.filepath}")
            self.ds = nc.Dataset(self.filepath, "w", format="NETCDF4")

        # Global attributes
        self.ds.title = "CZ-NM Global Atmospheric Model Output"
        self.ds.institution = "Czech Numerical Model Project (CZ-NM)"
        self.ds.source = f"CZ-NM C{self.n_cube} L{NZ} Hybrid Dynamical Core + Physical Parameterization Suite"
        self.ds.history = f"Created on {time.ctime(time.time())}"
        self.ds.Conventions = "CF-1.8"

        # Dimensions
        self.ds.createDimension("time", None)
        self.ds.createDimension("DateStrLen", 19)
        self.ds.createDimension("plev", self.n_plev)
        self.ds.createDimension("lat", self.n_lat)
        self.ds.createDimension("lon", self.n_lon)

        self.ds.START_DATE = self.init_dt.strftime("%Y-%m-%d_%H:%M:%S")
        self.v_Times = self.ds.createVariable("Times", "S1", ("time", "DateStrLen"))
        self.v_Times.long_name = "WRF-compatible forecast valid timestamp (UTC)"

        # Coordinate Variables
        v_time = self.ds.createVariable("time", "f8", ("time",))
        v_time.units = "days since start"
        v_time.standard_name = "time"
        v_time.axis = "T"

        v_plev = self.ds.createVariable("plev", "f4", ("plev",))
        v_plev.units = "hPa"
        v_plev.standard_name = "air_pressure"
        v_plev.positive = "down"
        v_plev.axis = "Z"
        v_plev[:] = self.plev_hpa

        v_lat = self.ds.createVariable("lat", "f4", ("lat",))
        v_lat.units = "degrees_north"
        v_lat.standard_name = "latitude"
        v_lat.axis = "Y"
        v_lat[:] = self.lats

        v_lon = self.ds.createVariable("lon", "f4", ("lon",))
        v_lon.units = "degrees_east"
        v_lon.standard_name = "longitude"
        v_lon.axis = "X"
        v_lon[:] = self.lons

        # 2D Surface Variables
        def create_var2d(name, units, std_name, long_name, fill_value=None):
            kwargs = {"zlib": self.zlib, "complevel": self.complevel}
            if fill_value is not None:
                kwargs["fill_value"] = fill_value
            v = self.ds.createVariable(name, "f4", ("time", "lat", "lon"), **kwargs)
            v.units = units
            v.standard_name = std_name
            v.long_name = long_name
            return v

        self.v_ps       = create_var2d("ps", "hPa", "surface_air_pressure", "Surface Pressure")
        self.v_rain_tot = create_var2d("rain_tot", "mm", "precipitation_amount", "Total Accumulated Precipitation")
        self.v_rain_nc  = create_var2d("rain_nc", "mm", "large_scale_precipitation_amount", "Stratiform (Large-Scale) Accumulated Rain")
        self.v_rain_cv  = create_var2d("rain_cv", "mm", "convective_precipitation_amount", "Convective (Cumulus) Accumulated Rain")
        self.v_tskin    = create_var2d("tskin", "K", "surface_temperature", "Surface Skin Temperature")
        self.v_cwp      = create_var2d("cwp", "g m-2", "atmosphere_cloud_condensed_water_content", "Column-Integrated Cloud Water Path")
        self.v_sst      = create_var2d("sst", "K", "sea_surface_temperature", "Sea Surface Temperature (Ocean Only)", fill_value=1.0e20)
        self.v_mslp     = create_var2d("mslp", "hPa", "air_pressure_at_mean_sea_level", "Mean Sea Level Pressure")
        self.v_ice      = create_var2d("ice_fraction", "1", "sea_ice_area_fraction", "Sea Ice Concentration")
        self.v_snow     = create_var2d("snow_water", "mm", "surface_snow_amount", "Snow Water Equivalent (SWE)")
        self.v_smoist   = create_var2d("smoist", "m3 m-3", "volume_fraction_of_water_in_soil_pores", "Topsoil Volumetric Soil Moisture (0-10 cm)", fill_value=1.0e20)
        self.v_olr      = create_var2d("olr", "W m-2", "toa_outgoing_longwave_flux", "Top-of-Atmosphere Outgoing Longwave Radiation")
        self.v_swdown   = create_var2d("swdown", "W m-2", "surface_downwelling_shortwave_flux_in_air", "Surface Downward Solar Radiation")
        self.v_lwdown   = create_var2d("lwdown", "W m-2", "surface_downwelling_longwave_flux_in_air", "Surface Downward Longwave Greenhouse Radiation")
        self.v_eta       = create_var2d("eta", "m", "sea_surface_height_above_geoid", "Sea Surface Height Anomaly / Dynamic Topography", fill_value=1.0e20)
        self.v_u_ocn     = create_var2d("u_ocn", "m s-1", "sea_surface_current_speed", "Surface Ocean Current Speed", fill_value=1.0e20)
        self.v_ice_thick = create_var2d("ice_thick", "m", "sea_ice_thickness", "Thermodynamic Sea Ice Thickness", fill_value=1.0e20)
        self.v_t2m       = create_var2d("t2m", "K", "air_temperature", "2m Air Temperature")
        self.v_td2       = create_var2d("td2", "K", "dew_point_temperature", "2m Dewpoint Temperature")
        self.v_sat_ir    = create_var2d("sat_ir", "degC", "toa_brightness_temperature", "Simulated IR 10.8um Satellite Brightness Temperature")
        self.v_u10       = create_var2d("u10", "m s-1", "eastward_wind", "10m Eastward Wind")
        self.v_v10       = create_var2d("v10", "m s-1", "northward_wind", "10m Northward Wind")
        self.v_snow_nc   = create_var2d("snow_nc", "mm", "snowfall_amount", "Accumulated Snowfall (SWE)")
        self.v_precip_step = create_var2d("precip_step", "mm", "precipitation_amount", "Interval Precipitation Since Previous Output")
        self.v_snow_step   = create_var2d("snow_step", "mm", "snowfall_amount", "Interval Snowfall (SWE) Since Previous Output")
        if self.enable_nwp_extras:
            self.v_rh2m     = create_var2d("rh2m", "%", "relative_humidity", "2m Relative Humidity")
            self.v_gust10m  = create_var2d("gust10m", "m s-1", "wind_speed_of_gust", "10m Wind Gust Speed")
            self.v_pwat     = create_var2d("pwat", "mm", "atmosphere_mass_content_of_water_vapor", "Precipitable Water (PWAT)")
            self.v_cld_tot  = create_var2d("cloud_cover", "%", "cloud_area_fraction", "Total Cloud Cover")
            self.v_cld_low  = create_var2d("cloud_cover_low", "%", "low_type_cloud_area_fraction", "Low Cloud Cover (>800 hPa)")
            self.v_cld_mid  = create_var2d("cloud_cover_mid", "%", "medium_type_cloud_area_fraction", "Mid Cloud Cover (800-400 hPa)")
            self.v_cld_high = create_var2d("cloud_cover_high", "%", "high_type_cloud_area_fraction", "High Cloud Cover (<400 hPa)")
            self.v_cape     = create_var2d("cape", "J kg-1", "atmosphere_convective_available_potential_energy", "Most-Unstable CAPE (MUCAPE)")
            self.v_sbcape   = create_var2d("sbcape", "J kg-1", "atmosphere_convective_available_potential_energy", "Surface-Based CAPE (SBCAPE)")
            self.v_cin      = create_var2d("cin", "J kg-1", "atmosphere_convective_inhibition", "Surface-Based CIN (SBCIN)")
            self.v_sh01     = create_var2d("shear_0_1km", "m s-1", "wind_shear", "0-1 km Bulk Wind Shear")
            self.v_sh03     = create_var2d("shear_0_3km", "m s-1", "wind_shear", "0-3 km Bulk Wind Shear")
            self.v_sh06     = create_var2d("shear_0_6km", "m s-1", "wind_shear", "0-6 km Bulk Wind Shear")

        # Static 2D reference fields
        self.v_landmask = self.ds.createVariable("landmask", "f4", ("lat", "lon"), zlib=self.zlib, complevel=self.complevel)
        self.v_landmask.units = "1"
        self.v_landmask.long_name = "Land-Sea-Ice Mask (0=Ocean, 1=Land, 2=Glacier)"
        self.v_h_topo = self.ds.createVariable("h_topo", "f4", ("lat", "lon"), zlib=self.zlib, complevel=self.complevel)
        self.v_h_topo.units = "m"
        self.v_h_topo.long_name = "Model Surface Elevation"

        # 3D Isobaric Variables (chunk per single level so single-level readers don't decompress all levels)
        def create_var3d(name, units, std_name, long_name):
            v = self.ds.createVariable(name, "f4", ("time", "plev", "lat", "lon"),
                                       zlib=self.zlib, complevel=self.complevel,
                                       chunksizes=(1, 1, self.n_lat, self.n_lon))
            v.units = units
            v.standard_name = std_name
            v.long_name = long_name
            return v

        self.v_u = create_var3d("u", "m s-1", "eastward_wind", "Zonal Wind (Eastward)")
        self.v_v = create_var3d("v", "m s-1", "northward_wind", "Meridional Wind (Northward)")
        self.v_t = create_var3d("t", "K", "air_temperature", "Air Temperature")
        self.v_z = create_var3d("z", "m", "geopotential_height", "Geopotential Height")
        if self.enable_nwp_extras:
            self.v_rh = create_var3d("rh", "%", "relative_humidity", "Relative Humidity")

        self.ds.sync()
        print(f"NetCDF4 schema initialized: {self.n_lat}x{self.n_lon} regular grid, {self.n_plev} isobaric levels.")

    def write_step(
        self,
        sim_day,
        d_ps,
        d_rain_nc,
        d_rain_cv,
        d_tsurf,
        d_landmask,
        d_qc,
        d_phi,
        d_temp,
        d_ua,
        d_ub,
        d_g11_inv,
        d_g22_inv,
        d_g12_inv,
        d_lon,
        d_lat,
        d_A_half,
        d_B_half,
        halo_scalar_3d_k,
        d_ice_fraction=None,
        d_h_topo=None,
        d_snow_water=None,
        d_smoist=None,
        d_olr=None,
        d_swdown=None,
        d_lwdown=None,
        d_qi=None,
        d_qr=None,
        d_qs=None,
        d_qv=None,
        d_eta=None,
        d_u_ocn=None,
        d_ice_thick=None,
        d_phis=None,
        d_z0=None,
        d_snow_nc_cum=None,
        d_ustar=None,
        d_hpbl=None,
        d_qsurf=None,
    ):
        """
        Executes GPU wind reconstruction, vertical isobaric interpolation,
        horizontal lat-lon remapping, and writes frame into NetCDF4 archive.
        """
        t0 = time.perf_counter()

        # 1. Fused GPU Column CWP (g/m^2) + Simulated IR 10.8um Brightness Temp (degC) — 0 MB 3D scratch
        self.cwp_sat_ir_k(
            self.blocks_2d_in, self.threads,
            (d_ps, d_tsurf, d_qc,
             d_qi if d_qi is not None else np.uintp(0),
             d_qr if d_qr is not None else np.uintp(0),
             d_qs if d_qs is not None else np.uintp(0),
             d_qv if d_qv is not None else np.uintp(0),
             d_temp if d_temp is not None else np.uintp(0),
             d_A_half, d_B_half,
             self.d_cwp, self.d_sat_ir_cs)
        )

        # 2. Reconstruct True Earth-Relative Winds (u_lon, v_lat in m/s) on GPU
        self.reconstruct_wind_k(
            self.blocks_3d_in, self.threads,
            (d_ua, d_ub, d_g11_inv, d_g22_inv, d_g12_inv, d_lon, d_lat,
             self.d_ulon, self.d_vlat, np.int32(NZ))
        )

        # 2b. Diagnose 2m Air Temperature (t2m) and 10m Winds (u10, v10) from lowest layer (k = NZ-1)
        bot_off = (NZ - 1) * self.total_2d
        T_bot = d_temp[bot_off : bot_off + self.total_2d]
        u_bot = self.d_ulon[bot_off : bot_off + self.total_2d]
        v_bot = self.d_vlat[bot_off : bot_off + self.total_2d]
        if d_phis is not None:
            z1 = cp.maximum((d_phi[bot_off : bot_off + self.total_2d] - d_phis) / GRAV, 5.0)
        else:
            z1 = cp.full(self.total_2d, 18.0, dtype=cp.float32)

        f_ice_2d = d_ice_fraction if d_ice_fraction is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        z0_ocn = cp.where(f_ice_2d > 0.15, 0.0015, 0.0005)
        if d_z0 is not None:
            # Respect glacier ice-sheet roughness (0.0015 m for landmask==2) and 1.10 m land cap matching LSM/PBL
            z0_eff = cp.where(d_landmask > 1.5, 0.0015, cp.where(d_landmask > 0.5, cp.clip(d_z0, 0.001, 1.10), z0_ocn))
        else:
            z0_eff = cp.where(d_landmask > 0.5, 0.05, z0_ocn)
        z0_eff = cp.minimum(z0_eff, 0.45 * z1)

        # Phase 2 (B2): 10m wind speed (MOST log-law + stability) & sub-layer Ekman turning from z1 (~18 m) to 10 m
        f_u10_neu = cp.clip(cp.log((10.0 + z0_eff) / z0_eff) / cp.maximum(cp.log((z1 + z0_eff) / z0_eff), 0.1), 0.45, 1.0)
        f_u10 = cp.where(z1 <= 10.0, 1.0, f_u10_neu)
        dT_sfc = T_bot - d_tsurf
        stab_u = cp.where(dT_sfc > 0.0, 1.0 / (1.0 + 0.10 * cp.minimum(dT_sfc, 10.0)), 1.0 + 0.08 * cp.minimum(-dT_sfc, 8.0) * (1.0 - f_u10))
        f_u10 = cp.clip(f_u10 * stab_u, 0.40, 1.0)
        # Hemispheric Ekman cross-isobaric sub-layer backing (CCW in NH, CW in SH, tapering smoothly to 0 at Equator)
        hem_ek = cp.tanh(d_lat / 0.2618)  # 0.2618 rad = 15 deg
        rough_w = cp.clip(cp.log10(cp.maximum(z0_eff, 0.001) / 0.03) / 1.5, 0.0, 1.0)
        alpha_deg = cp.where(
            d_landmask > 1.5,
            4.5,
            cp.where(d_landmask > 0.5, 5.5 + 5.0 * rough_w, 2.5),
        )
        stab_turn = 1.0 + 0.30 * cp.clip(dT_sfc / 5.0, 0.0, 1.0)
        alpha_rad = hem_ek * (alpha_deg * stab_turn * (np.pi / 180.0))
        cos_a = cp.cos(alpha_rad)
        sin_a = cp.sin(alpha_rad)
        u10_raw = f_u10 * u_bot
        v10_raw = f_u10 * v_bot
        cp.copyto(self.d_u10_cs, (u10_raw * cos_a - v10_raw * sin_a).astype(cp.float32))
        cp.copyto(self.d_v10_cs, (u10_raw * sin_a + v10_raw * cos_a).astype(cp.float32))

        # 2m air temperature between radiative skin (d_tsurf) and lowest layer (T_bot)
        z0t = cp.where(d_landmask > 0.5, cp.minimum(0.1 * z0_eff, 0.005), 0.0002)
        w_log = cp.clip(cp.log(2.0 / z0t) / cp.maximum(cp.log(z1 / z0t), 0.1), 0.15, 0.85)
        # Continuous MOST weighting across neutral (dT_sfc=0) without unstable sign inversion
        w_t2 = cp.clip(
            w_log + cp.where(dT_sfc < 0.0, 0.12 * cp.minimum(-dT_sfc / 5.0, 1.0), -0.15 * cp.minimum(dT_sfc / 5.0, 1.0)),
            0.15, 0.90,
        )
        T_bot_2m = T_bot + 0.0098 * cp.maximum(z1 - 2.0, 0.0)
        cp.copyto(self.d_t2m_cs, d_tsurf + w_t2 * (T_bot_2m - d_tsurf))

        # Exp 5+Phase1 (B8): Native cubed-sphere WMO/ECMWF IFS (ppmer.f90) MSLP reduction using T_bot
        # with elevated plateau free-troposphere blend (k = NZ-11 ~ 440 m AGL for h > 150 m, lat > -60 deg)
        # to eliminate winter 1070+ hPa cold-dome spikes over Karakoram/Tibetan Plateau while keeping lowlands exact.
        if self.d_mslp_cs is not None:
            h_cs = cp.maximum(d_h_topo, 0.0) if d_h_topo is not None else cp.zeros(self.total_2d, dtype=cp.float32)
            t_star_cs = cp.maximum(T_bot + 0.0065 * z1, 200.0)
            k_free = max(0, NZ - 11)
            free_off = k_free * self.total_2d
            T_free = d_temp[free_off : free_off + self.total_2d]
            if d_phis is not None:
                z_free = cp.maximum((d_phi[free_off : free_off + self.total_2d] - d_phis) / GRAV, z1)
            else:
                z_free = cp.full(self.total_2d, 440.0, dtype=cp.float32)
            t_free_sfc = cp.maximum(T_free + 0.0065 * z_free, 200.0)
            w_plat = cp.where(d_lat > -1.0471976, cp.clip((h_cs - 150.0) / 600.0, 0.0, 1.0), 0.0)
            t_star_cs = (1.0 - w_plat) * t_star_cs + w_plat * cp.maximum(t_star_cs, t_free_sfc)
            t_star_cs = cp.where(t_star_cs < 255.0, 0.5 * (255.0 + t_star_cs), t_star_cs)
            t_0_cs = t_star_cs + 0.0065 * h_cs
            t_0_cs = cp.where(
                t_0_cs > 290.5,
                cp.where(t_star_cs <= 290.5, 290.5, 290.5 - 0.005 * (t_star_cs - 290.5) ** 2),
                t_0_cs,
            )
            t_mean_cs = 0.5 * (t_star_cs + t_0_cs)
            cp.copyto(
                self.d_mslp_cs,
                cp.clip((d_ps * cp.exp((GRAV * h_cs) / (RD * t_mean_cs))) * 0.01, 920.0, 1080.0).astype(cp.float32),
            )

        # Native 10m Wind Gust Diagnostic (ECMWF IFS Cy47r1 mechanical u* + convective PBL gust, capped by BL momentum)
        if self.enable_nwp_extras:
            v10_mag = cp.hypot(self.d_u10_cs, self.d_v10_cs)
            if d_ustar is not None:
                ust_g = cp.maximum(d_ustar, 0.02)
            else:
                ust_g = cp.maximum(0.40 * v10_mag / cp.maximum(cp.log(10.0 / z0_eff), 1.5), 0.02)
            # Stability-modulated turbulent gust factor (ECMWF IFS: ~7.2 neutral, slightly higher unstable, damped stable)
            c_gust = cp.where(
                dT_sfc < 0.0,
                7.2 + 0.35 * cp.minimum(-dT_sfc, 6.0),
                7.2 / (1.0 + 0.12 * cp.minimum(dT_sfc, 8.0)),
            )
            # Convective gust contribution in active daytime boundary layers
            h_pbl_g = cp.clip(d_hpbl, 50.0, 3500.0) if d_hpbl is not None else cp.full(self.total_2d, 600.0, dtype=cp.float32)
            w_conv_g = cp.where(dT_sfc < -0.5, 0.55 * cp.cbrt(cp.maximum((GRAV / cp.maximum(T_bot, 220.0)) * (-dT_sfc) * 0.015 * h_pbl_g, 0.0)), 0.0)
            gust_raw = v10_mag + c_gust * ust_g + w_conv_g
            # Physical momentum ceiling from lower-tropospheric PBL wind (~630 m AGL, k = NZ-14)
            k_pbl_g = max(0, NZ - 14)
            pbl_off = k_pbl_g * self.total_2d
            v_pbl_top = cp.hypot(self.d_ulon[pbl_off : pbl_off + self.total_2d], self.d_vlat[pbl_off : pbl_off + self.total_2d])
            gust_cap = cp.maximum(v10_mag * 1.15, cp.maximum(v_pbl_top * 1.25, v10_mag + 3.0))
            cp.copyto(self.d_gust10m_cs, cp.clip(cp.minimum(gust_raw, gust_cap), v10_mag, 75.0).astype(cp.float32))

        # Phase 2 (B4): 2m dewpoint & RH2m via MOST scalar interpolation between qsurf and qv_bot (Bolton 1980)
        if d_qv is not None:
            qv_bot = cp.maximum(d_qv[bot_off : bot_off + self.total_2d], 1.0e-7)
            if d_qsurf is not None:
                # Guard t=0 (before first LSM step) where d_qsurf is still 0
                q2m_interp = d_qsurf + w_t2 * (qv_bot - d_qsurf)
                qv_2m = cp.where(d_qsurf > 1.0e-6, cp.maximum(q2m_interp, 1.0e-7), qv_bot)
            else:
                qv_2m = qv_bot
            ps_hpa = cp.maximum(d_ps * 0.01, 200.0)
            e_hpa = cp.maximum((qv_2m * ps_hpa) / (0.622 + 0.378 * qv_2m), 1.0e-4)
            ln_e = cp.log(e_hpa / 6.112)
            td_c = (243.5 * ln_e) / cp.maximum(17.67 - ln_e, 1.0e-3)
            td_k = cp.minimum(td_c + 273.15, self.d_t2m_cs)
            cp.copyto(self.d_td2_cs, cp.clip(td_k, 170.0, 325.0).astype(cp.float32))
            if self.enable_nwp_extras:
                t2_c = cp.clip(self.d_t2m_cs - 273.15, -85.0, 55.0)
                es_2m = 6.112 * cp.exp((17.67 * t2_c) / (t2_c + 243.5))
                cp.copyto(self.d_rh2m_cs, cp.clip(100.0 * (e_hpa / cp.maximum(es_2m, 1.0e-4)), 0.0, 100.0).astype(cp.float32))
        else:
            cp.copyto(self.d_td2_cs, self.d_t2m_cs)
            if self.enable_nwp_extras:
                self.d_rh2m_cs.fill(50.0)

        # 2c. Fused Global NWP Column Diagnostics (PWAT, Cloud Cover, MUCAPE/SBCAPE/SBCIN, 0-1/3/6 km Shear)
        if self.enable_nwp_extras and d_qv is not None:
            self.nwp_col_diag_k(
                self.blocks_2d_in, self.threads,
                (d_ps,
                 d_phis if d_phis is not None else np.uintp(0),
                 d_phi, d_temp, d_qv, d_qc,
                 d_qi if d_qi is not None else np.uintp(0),
                 self.d_ulon, self.d_vlat,
                 self.d_t2m_cs, self.d_td2_cs, self.d_u10_cs, self.d_v10_cs,
                 d_A_half, d_B_half,
                 self.d_pwat_cs, self.d_cld_tot_cs, self.d_cld_low_cs, self.d_cld_mid_cs, self.d_cld_high_cs,
                 self.d_mucape_cs, self.d_sbcape_cs, self.d_sbcin_cs,
                 self.d_sh01_cs, self.d_sh03_cs, self.d_sh06_cs)
            )

        # 3. Interpolate 3D fields to standard isobaric levels (850, 700, 500, 300, 200, 50, 10 hPa)
        self.vertical_interp_k(
            self.blocks_2d_in, self.threads,
            (d_ps, d_phi, d_temp, self.d_ulon, self.d_vlat,
             d_A_half, d_B_half, self.d_plev_pa, np.int32(self.n_plev),
             self.d_z_plev, self.d_t_plev, self.d_u_plev, self.d_v_plev,
             d_qv if (self.enable_nwp_extras and d_qv is not None) else np.uintp(0),
             self.d_rh_plev if (self.enable_nwp_extras and self.d_rh_plev is not None) else np.uintp(0))
        )

        # Synchronize halos for 2D fields and isobaric 3D fields before horizontal sampling
        blocks_2d_halo = ((self.n_stride + 15) // 16, (self.n_stride + 15) // 16, 6)
        blocks_plev_halo = ((self.n_stride + 15) // 16, (self.n_stride + 15) // 16, 6 * self.n_plev)

        halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_ps, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_rain_nc, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_rain_cv, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_tsurf, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_cwp, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_landmask, np.int32(1)))
        if d_ice_fraction is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_ice_fraction, np.int32(1)))
        if d_h_topo is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_h_topo, np.int32(1)))
        if d_snow_water is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_snow_water, np.int32(1)))
        if d_smoist is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_smoist, np.int32(1)))
        if d_eta is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_eta, np.int32(1)))
        if d_u_ocn is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_u_ocn, np.int32(1)))
        if d_ice_thick is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_ice_thick, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_t2m_cs, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_td2_cs, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_sat_ir_cs, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_u10_cs, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_v10_cs, np.int32(1)))
        if d_snow_nc_cum is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_snow_nc_cum, np.int32(1)))
        # Sync radiation halos (eliminates 12-edge zero-value seam lines in NetCDF OLR/SW/LW)
        # and native cubed-sphere MSLP halo before lat-lon remapping.
        if d_olr is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_olr, np.int32(1)))
        if d_swdown is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_swdown, np.int32(1)))
        if d_lwdown is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (d_lwdown, np.int32(1)))
        if self.d_mslp_cs is not None:
            halo_scalar_3d_k(blocks_2d_halo, self.threads, (self.d_mslp_cs, np.int32(1)))

        halo_scalar_3d_k(blocks_plev_halo, self.threads, (self.d_z_plev, np.int32(self.n_plev)))
        halo_scalar_3d_k(blocks_plev_halo, self.threads, (self.d_t_plev, np.int32(self.n_plev)))
        halo_scalar_3d_k(blocks_plev_halo, self.threads, (self.d_u_plev, np.int32(self.n_plev)))
        halo_scalar_3d_k(blocks_plev_halo, self.threads, (self.d_v_plev, np.int32(self.n_plev)))
        if self.enable_nwp_extras:
            for _d_ext in (
                self.d_rh2m_cs, self.d_gust10m_cs, self.d_pwat_cs,
                self.d_cld_tot_cs, self.d_cld_low_cs, self.d_cld_mid_cs, self.d_cld_high_cs,
                self.d_mucape_cs, self.d_sbcape_cs, self.d_sbcin_cs,
                self.d_sh01_cs, self.d_sh03_cs, self.d_sh06_cs,
            ):
                halo_scalar_3d_k(blocks_2d_halo, self.threads, (_d_ext, np.int32(1)))
            if self.d_rh_plev is not None:
                halo_scalar_3d_k(blocks_plev_halo, self.threads, (self.d_rh_plev, np.int32(self.n_plev)))

        # 4. Remap from Cubed-Sphere to Regular Lat-Lon Grid
        lon_start_rad = np.radians(self.lons[0])
        dlon_rad      = np.radians(self.dlon_deg)
        lat_start_rad = np.radians(self.lats[0])
        dlat_rad      = np.radians(self.dlat_deg)

        d_ice_in  = d_ice_fraction if d_ice_fraction is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_topo_in = d_h_topo if d_h_topo is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_snow_in = d_snow_water if d_snow_water is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_sm_in   = d_smoist[:self.total_2d] if d_smoist is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_olr_in  = d_olr if d_olr is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_swdn_in = d_swdown if d_swdown is not None else cp.zeros(self.total_2d, dtype=cp.float32)
        d_lwdn_in = d_lwdown if d_lwdown is not None else cp.zeros(self.total_2d, dtype=cp.float32)

        self.remap_latlon_k(
            self.blocks_remap, self.threads,
            (d_ps, d_rain_nc, d_rain_cv, d_tsurf, self.d_cwp, d_landmask, d_ice_in, d_topo_in,
             d_snow_in, d_sm_in, d_olr_in, d_swdn_in, d_lwdn_in,
             self.d_z_plev, self.d_t_plev, self.d_u_plev, self.d_v_plev,
             np.int32(self.n_plev),
             np.float32(lon_start_rad), np.float32(dlon_rad), np.int32(self.n_lon),
             np.float32(lat_start_rad), np.float32(dlat_rad), np.int32(self.n_lat),
             self.d_out_ps, self.d_out_rain_nc, self.d_out_rain_cv, self.d_out_rain_tot,
             self.d_out_tskin, self.d_out_cwp, self.d_out_sst, self.d_out_ice, self.d_out_mslp,
             self.d_out_snow, self.d_out_smoist, self.d_out_olr, self.d_out_swdown, self.d_out_lwdown,
             self.d_out_z, self.d_out_t, self.d_out_u, self.d_out_v)
        )

        has_ocean = (d_eta is not None or d_u_ocn is not None or d_ice_thick is not None)
        if has_ocean:
            d_eta_in    = d_eta if d_eta is not None else cp.zeros(self.total_2d, dtype=cp.float32)
            d_uocn_in   = d_u_ocn if d_u_ocn is not None else cp.zeros(self.total_2d, dtype=cp.float32)
            d_icethk_in = d_ice_thick if d_ice_thick is not None else cp.zeros(self.total_2d, dtype=cp.float32)

            self.remap_ocean_k(
                self.blocks_remap, self.threads,
                (d_eta_in, d_uocn_in, d_icethk_in, d_landmask,
                 np.float32(lon_start_rad), np.float32(dlon_rad), np.int32(self.n_lon),
                 np.float32(lat_start_rad), np.float32(dlat_rad), np.int32(self.n_lat),
                 self.d_out_eta, self.d_out_u_ocn, self.d_out_ice_thick)
            )

        cp.cuda.Stream.null.synchronize()

        # 5. Copy to CPU & Write to NetCDF4
        tid = self.time_idx
        self.ds.variables["time"][tid] = float(sim_day)
        ts_str = (self.init_dt + timedelta(days=float(sim_day))).strftime("%Y-%m-%d_%H:%M:%S")
        self.v_Times[tid, :] = np.frombuffer(ts_str.encode("ascii"), dtype="S1")

        # 2D fields (convert ps from Pa to hPa for meteorological standard)
        h_ps       = (cp.asnumpy(self.d_out_ps).reshape(self.n_lat, self.n_lon) / 100.0).astype(np.float32)
        h_mslp     = self._remap_2d_gpu(self.d_mslp_cs) if self.d_mslp_cs is not None else cp.asnumpy(self.d_out_mslp).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_ice      = cp.asnumpy(self.d_out_ice).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_snow     = cp.asnumpy(self.d_out_snow).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_smoist   = cp.asnumpy(self.d_out_smoist).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_rain_tot = cp.asnumpy(self.d_out_rain_tot).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_rain_nc  = cp.asnumpy(self.d_out_rain_nc).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_rain_cv  = cp.asnumpy(self.d_out_rain_cv).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_tskin    = cp.asnumpy(self.d_out_tskin).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_cwp      = np.maximum(cp.asnumpy(self.d_out_cwp).reshape(self.n_lat, self.n_lon).astype(np.float32), 0.0)
        h_sst      = cp.asnumpy(self.d_out_sst).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_olr      = cp.asnumpy(self.d_out_olr).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_swdown   = cp.asnumpy(self.d_out_swdown).reshape(self.n_lat, self.n_lon).astype(np.float32)
        h_lwdown   = cp.asnumpy(self.d_out_lwdown).reshape(self.n_lat, self.n_lon).astype(np.float32)

        if has_ocean:
            h_eta       = cp.asnumpy(self.d_out_eta).reshape(self.n_lat, self.n_lon).astype(np.float32)
            h_u_ocn     = cp.asnumpy(self.d_out_u_ocn).reshape(self.n_lat, self.n_lon).astype(np.float32)
            h_ice_thick = cp.asnumpy(self.d_out_ice_thick).reshape(self.n_lat, self.n_lon).astype(np.float32)
        else:
            h_eta       = np.full((self.n_lat, self.n_lon), 1.0e20, dtype=np.float32)
            h_u_ocn     = np.full((self.n_lat, self.n_lon), 1.0e20, dtype=np.float32)
            h_ice_thick = np.full((self.n_lat, self.n_lon), 1.0e20, dtype=np.float32)

        self.v_ps[tid]        = h_ps
        self.v_mslp[tid]      = h_mslp
        self.v_ice[tid]       = h_ice
        self.v_snow[tid]      = h_snow
        self.v_smoist[tid]    = h_smoist
        self.v_rain_tot[tid]  = h_rain_tot
        self.v_rain_nc[tid]   = h_rain_nc
        self.v_rain_cv[tid]   = h_rain_cv
        self.v_tskin[tid]     = h_tskin
        self.v_cwp[tid]       = h_cwp
        self.v_sst[tid]       = h_sst
        self.v_olr[tid]       = h_olr
        self.v_swdown[tid]    = h_swdown
        self.v_lwdown[tid]    = h_lwdown
        self.v_eta[tid]       = h_eta
        self.v_u_ocn[tid]     = h_u_ocn
        self.v_ice_thick[tid] = h_ice_thick

        h_t2m = self._remap_2d_gpu(self.d_t2m_cs)
        h_td2 = self._remap_2d_gpu(self.d_td2_cs)
        h_sat_ir = self._remap_2d_gpu(self.d_sat_ir_cs)
        h_u10 = self._remap_2d_gpu(self.d_u10_cs)
        h_v10 = self._remap_2d_gpu(self.d_v10_cs)
        h_snow_nc = self._remap_2d_gpu(d_snow_nc_cum) if d_snow_nc_cum is not None else np.zeros((self.n_lat, self.n_lon), dtype=np.float32)

        if self._prev_rain_tot is None:
            h_precip_step = np.zeros_like(h_rain_tot)
            h_snow_step   = np.zeros_like(h_snow_nc)
        else:
            h_precip_step = np.maximum(h_rain_tot - self._prev_rain_tot, 0.0).astype(np.float32)
            h_snow_step   = np.maximum(h_snow_nc - self._prev_snow_nc, 0.0).astype(np.float32)
        self._prev_rain_tot = h_rain_tot.copy()
        self._prev_snow_nc  = h_snow_nc.copy()

        self.v_t2m[tid]         = h_t2m
        self.v_td2[tid]         = h_td2
        self.v_sat_ir[tid]      = h_sat_ir
        self.v_u10[tid]         = h_u10
        self.v_v10[tid]         = h_v10
        self.v_snow_nc[tid]     = h_snow_nc
        self.v_precip_step[tid] = h_precip_step
        self.v_snow_step[tid]   = h_snow_step

        if not self._static_written:
            self.v_landmask[:] = self._remap_2d_gpu(d_landmask)
            h_ter_2d = self._remap_2d_gpu(d_h_topo) if d_h_topo is not None else np.zeros((self.n_lat, self.n_lon), dtype=np.float32)
            self.v_h_topo[:] = h_ter_2d
            if self.enable_soundings:
                self._h_ter_static = h_ter_2d
            self._static_written = True

        # Optional Global NWP 2D & 3D RH extras (31 km NWP only; skipped on S2S 62 km)
        nwp_extra_dict = {}
        if self.enable_nwp_extras:
            h_rh2m     = np.clip(self._remap_2d_gpu(self.d_rh2m_cs), 0.0, 100.0)
            h_gust10m  = np.maximum(self._remap_2d_gpu(self.d_gust10m_cs), 0.0)
            h_pwat     = np.maximum(self._remap_2d_gpu(self.d_pwat_cs), 0.0)
            h_cld_tot  = np.clip(self._remap_2d_gpu(self.d_cld_tot_cs), 0.0, 100.0)
            h_cld_low  = np.clip(self._remap_2d_gpu(self.d_cld_low_cs), 0.0, 100.0)
            h_cld_mid  = np.clip(self._remap_2d_gpu(self.d_cld_mid_cs), 0.0, 100.0)
            h_cld_high = np.clip(self._remap_2d_gpu(self.d_cld_high_cs), 0.0, 100.0)
            h_mucape   = np.maximum(self._remap_2d_gpu(self.d_mucape_cs), 0.0)
            h_sbcape   = np.maximum(self._remap_2d_gpu(self.d_sbcape_cs), 0.0)
            h_sbcin    = np.maximum(self._remap_2d_gpu(self.d_sbcin_cs), 0.0)
            h_sh01     = np.maximum(self._remap_2d_gpu(self.d_sh01_cs), 0.0)
            h_sh03     = np.maximum(self._remap_2d_gpu(self.d_sh03_cs), 0.0)
            h_sh06     = np.maximum(self._remap_2d_gpu(self.d_sh06_cs), 0.0)

            self.v_rh2m[tid]     = h_rh2m
            self.v_gust10m[tid]  = h_gust10m
            self.v_pwat[tid]     = h_pwat
            self.v_cld_tot[tid]  = h_cld_tot
            self.v_cld_low[tid]  = h_cld_low
            self.v_cld_mid[tid]  = h_cld_mid
            self.v_cld_high[tid] = h_cld_high
            self.v_cape[tid]     = h_mucape
            self.v_sbcape[tid]   = h_sbcape
            self.v_cin[tid]      = h_sbcin
            self.v_sh01[tid]     = h_sh01
            self.v_sh03[tid]     = h_sh03
            self.v_sh06[tid]     = h_sh06

            h_rh = np.empty((self.n_plev, self.n_lat, self.n_lon), dtype=np.float32)
            for ip in range(self.n_plev):
                sl = self.d_rh_plev[ip * self.total_2d : (ip + 1) * self.total_2d]
                h_rh[ip] = np.clip(self._remap_2d_gpu(sl), 0.0, 100.0)
            self.v_rh[tid] = h_rh

            nwp_extra_dict = {
                "rh2m": h_rh2m,
                "gust10m": h_gust10m,
                "pwat": h_pwat,
                "cloud_cover": h_cld_tot,
                "cloud_cover_low": h_cld_low,
                "cloud_cover_mid": h_cld_mid,
                "cloud_cover_high": h_cld_high,
                "cape": h_mucape,
                "sbcape": h_sbcape,
                "cin": h_sbcin,
                "shear_0_1km": h_sh01,
                "shear_0_3km": h_sh03,
                "shear_0_6km": h_sh06,
                "rh": h_rh,
            }

            if self.enable_soundings and d_qv is not None:
                n_sl = int(len(self.snd_plev_hpa))
                ny_s = int(len(self.snd_lats))
                nx_s = int(len(self.snd_lons))
                d_s_tc = cp.empty((n_sl, ny_s, nx_s), dtype=cp.float32)
                d_s_td = cp.empty((n_sl, ny_s, nx_s), dtype=cp.float32)
                d_s_u  = cp.empty((n_sl, ny_s, nx_s), dtype=cp.float32)
                d_s_v  = cp.empty((n_sl, ny_s, nx_s), dtype=cp.float32)
                d_s_z  = cp.empty((n_sl, ny_s, nx_s), dtype=cp.float32)
                blocks_snd = ((nx_s + 15) // 16, (ny_s + 15) // 16, 1)
                self.extract_snd_k(
                    blocks_snd, self.threads,
                    (d_ps, d_phi, d_temp, d_qv, self.d_ulon, self.d_vlat,
                     d_A_half, d_B_half, self.d_snd_plev_hpa, np.int32(n_sl),
                     self.d_snd_lats_rad, self.d_snd_lons_rad, np.int32(ny_s), np.int32(nx_s),
                     d_s_tc, d_s_td, d_s_u, d_s_v, d_s_z)
                )
                s_tc = cp.asnumpy(d_s_tc).astype(np.float16)
                s_td = cp.asnumpy(d_s_td).astype(np.float16)
                s_u  = cp.asnumpy(d_s_u).astype(np.float16)
                s_v  = cp.asnumpy(d_s_v).astype(np.float16)
                s_z  = cp.asnumpy(d_s_z).astype(np.float16)
                del d_s_tc, d_s_td, d_s_u, d_s_v, d_s_z
                ss = self.snd_stride
                nwp_extra_dict["sounding"] = {
                    "plev_hpa": self.snd_plev_hpa,
                    "lats": self.snd_lats,
                    "lons": self.snd_lons,
                    "ter": (self._h_ter_static[::ss, ::ss] if self._h_ter_static is not None else np.zeros((ny_s, nx_s), dtype=np.float32)),
                    "psfc": h_ps[::ss, ::ss].astype(np.float16),
                    "t2": (h_t2m[::ss, ::ss] - 273.15).astype(np.float16),
                    "td2": (h_td2[::ss, ::ss] - 273.15).astype(np.float16),
                    "u10": h_u10[::ss, ::ss].astype(np.float16),
                    "v10": h_v10[::ss, ::ss].astype(np.float16),
                    "pw": h_pwat[::ss, ::ss].astype(np.float16),
                    "sbcape": h_sbcape[::ss, ::ss].astype(np.float16),
                    "sbcin": h_sbcin[::ss, ::ss].astype(np.float16),
                    "mucape": h_mucape[::ss, ::ss].astype(np.float16),
                    "tc": s_tc,
                    "td": s_td,
                    "u": s_u,
                    "v": s_v,
                    "z": s_z,
                }

        # 3D fields shape (n_plev, n_lat, n_lon)
        h_u = cp.asnumpy(self.d_out_u).reshape(self.n_plev, self.n_lat, self.n_lon).astype(np.float32)
        h_v = cp.asnumpy(self.d_out_v).reshape(self.n_plev, self.n_lat, self.n_lon).astype(np.float32)
        h_t = cp.asnumpy(self.d_out_t).reshape(self.n_plev, self.n_lat, self.n_lon).astype(np.float32)
        h_z = cp.asnumpy(self.d_out_z).reshape(self.n_plev, self.n_lat, self.n_lon).astype(np.float32)

        self.v_u[tid] = h_u
        self.v_v[tid] = h_v
        self.v_t[tid] = h_t
        self.v_z[tid] = h_z

        self.ds.sync()
        self.time_idx += 1

        if self.on_step_callback is not None:
            try:
                _cb_payload = {
                    "t2m": h_t2m,
                    "td2": h_td2,
                    "sat_ir": h_sat_ir,
                    "mslp": h_mslp,
                    "u10": h_u10,
                    "v10": h_v10,
                    "sst": h_sst,
                    "ice_fraction": h_ice,
                    "precip_step": h_precip_step,
                    "rain_tot": h_rain_tot,
                    "snow_step": h_snow_step,
                    "snow_nc": h_snow_nc,
                    "snow_water": h_snow,
                    "u": h_u,
                    "v": h_v,
                    "t": h_t,
                    "z": h_z,
                }
                if nwp_extra_dict:
                    _cb_payload.update(nwp_extra_dict)
                self.on_step_callback(float(sim_day), _cb_payload)
            except Exception as cb_err:
                print(f"  [WRFWEB Global Live Warning] Step callback failed: {cb_err}", flush=True)

        t_save = time.perf_counter() - t0
        return t_save

    @staticmethod
    def _parse_init_date(init_date):
        if isinstance(init_date, datetime):
            return init_date
        if init_date is not None:
            s = str(init_date).strip()
            for fmt in ("%Y%m%d%H", "%Y%m%d", "%Y-%m-%d", "%Y-%m-%d_%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                try:
                    return datetime.strptime(s, fmt)
                except ValueError:
                    continue
        return datetime(2026, 3, 21, 0, 0, 0)

    def close(self):
        if hasattr(self, "ds") and self.ds is not None:
            self.ds.close()
            print(f"NetCDF4 archive closed: {self.filepath} ({self.time_idx} frames saved)")
