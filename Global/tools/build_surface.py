import os
import argparse
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

_parser = argparse.ArgumentParser(description="CZ-NM Surface & Topography Builder")
_parser.add_argument("--ncube", "--n_cube", type=int, default=160, help="Cubed-sphere resolution N_CUBE (default: 160)")
_parser.add_argument("--no_plot", action="store_true", help="Skip preview PNG generation")
_args, _ = _parser.parse_known_args()

N_CUBE, HALO = int(_args.ncube), 3
N_STRIDE = N_CUBE + 2 * HALO
TOTAL_2D = 6 * N_STRIDE * N_STRIDE
GRID_BIN = f"grid_c{N_CUBE}.bin"
OUT_SURF = f"output/surface_c{N_CUBE}.npz"
OUT_PLOT = "output/surface_preview.png" if N_CUBE == 160 else f"output/surface_preview_c{N_CUBE}.png"

os.makedirs("output", exist_ok=True)
etopo_cache = "output/etopo1_01deg.nc"
dem30s_cache = "output/earth_relief_30s_g.grd"

grid = np.fromfile(GRID_BIN, dtype=np.float32)
lon_rad = grid[0:TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
lat_rad = grid[TOTAL_2D : 2 * TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
lon_c160 = np.degrees(lon_rad)
lat_c160 = np.degrees(lat_rad)

USE_30S_DEM = (N_CUBE >= 300) and os.path.exists(dem30s_cache)

if USE_30S_DEM:
    import time as _t
    import netCDF4 as _nc4
    print(f"=== CZ-NM High-Res Surface Builder: 30s (~925 m) SRTM15+ Exact Cell Aggregation -> C{N_CUBE} ===")
    _t0 = _t.perf_counter()
    ds30 = _nc4.Dataset(dem30s_cache, "r")
    lat_name = "lat" if "lat" in ds30.variables else "y"
    lon_name = "lon" if "lon" in ds30.variables else "x"
    z_name = "z" if "z" in ds30.variables else ("altitude" if "altitude" in ds30.variables else "elevation")
    lat30 = np.asarray(ds30.variables[lat_name][:], dtype=np.float64)
    lon30 = np.asarray(ds30.variables[lon_name][:], dtype=np.float64)
    z_var = ds30.variables[z_name]
    n_lat30, n_lon30 = len(lat30), len(lon30)
    print(f"  Source DEM: {dem30s_cache} ({n_lat30} x {n_lon30} = {n_lat30*n_lon30/1e6:.1f}M pixels, ~925 m)")

    # Exclude duplicate +180 deg column if grid-node registered (-180..+180)
    use_nlon = n_lon30 - 1 if abs((lon30[-1] - lon30[0]) - 360.0) < 1e-3 else n_lon30
    lon30_rad = np.radians(lon30[:use_nlon])
    cos_lon = np.cos(lon30_rad).astype(np.float32)
    sin_lon = np.sin(lon30_rad).astype(np.float32)
    lon30_deg = lon30[:use_nlon].astype(np.float32)

    n_cells = 6 * N_CUBE * N_CUBE
    sum_w      = np.zeros(n_cells, dtype=np.float64)
    sum_land_w = np.zeros(n_cells, dtype=np.float64)
    sum_h      = np.zeros(n_cells, dtype=np.float64)
    sum_h2     = np.zeros(n_cells, dtype=np.float64)

    d_angle = (0.5 * np.pi) / float(N_CUBE)
    inv_da  = 1.0 / d_angle
    pi_4    = 0.25 * np.pi
    chunk_rows = 256  # ~11M pixels per strip -> low RAM, fast vectorized NumPy bincount

    # Known major dry below-sea-level continental depressions (lon_min, lon_max, lat_min, lat_max, alt_floor)
    _DRY_BASINS = (
        (45.5, 55.0, 44.0, 49.5, -35.0),   # North Caspian Depression (dry steppe, excl. Caspian Sea < -25m below 46.8N)
        (25.5, 30.5, 28.5, 30.6, -150.0),  # Qattara Depression (Egypt)
        (35.0, 36.2, 30.5, 33.0, -450.0),  # Jordan Valley / Dead Sea basin
        (88.0, 91.5, 42.3, 43.5, -170.0),  # Turpan Depression (China)
        (-117.6, -115.0, 32.5, 37.2, -100.0),  # Death Valley / Salton Trough (USA)
        (136.0, 141.0, -31.5, -26.5, -25.0),   # Lake Eyre Basin (Australia)
        (40.0, 42.5, 11.5, 14.5, -160.0),  # Danakil Depression (Ethiopia)
        (4.0, 7.2, 51.8, 53.3, -10.0),     # Netherlands polders
    )

    for r0 in range(0, n_lat30, chunk_rows):
        r1 = min(r0 + chunk_rows, n_lat30)
        alt_blk = np.asarray(z_var[r0:r1, :use_nlon], dtype=np.float32)
        lat_blk_deg = lat30[r0:r1].astype(np.float32)
        lat_blk_rad = np.radians(lat_blk_deg)
        cos_lat = np.cos(lat_blk_rad).astype(np.float32)
        sin_lat = np.sin(lat_blk_rad).astype(np.float32)

        # Area weight = cos(lat) (tiny floor at exact poles)
        w_row = np.maximum(cos_lat, 1.0e-5)

        # Land indicator (alt > 0, plus known dry continental depressions below sea level)
        is_land = (alt_blk > 0.0)
        lat_min_b, lat_max_b = float(lat_blk_deg.min()), float(lat_blk_deg.max())
        for lo0, lo1, la0, la1, afl in _DRY_BASINS:
            if lat_max_b < la0 or lat_min_b > la1:
                continue
            rm = (lat_blk_deg >= la0) & (lat_blk_deg <= la1)
            cm = (lon30_deg >= lo0) & (lon30_deg <= lo1)
            if np.any(rm) and np.any(cm):
                sub = alt_blk[np.ix_(rm, cm)]
                if lo0 == 45.5:
                    # Exclude actual Caspian Sea water (alt < -25 m south of 47.0N)
                    lat_sub = lat_blk_deg[rm][:, None]
                    lon_sub = lon30_deg[cm][None, :]
                    is_casp_sea = (lon_sub > 46.5) & (lon_sub < 54.5) & (lat_sub < 47.0) & (sub < -25.0)
                    fix = (sub > afl) & (~is_casp_sea)
                else:
                    fix = (sub > afl)
                ri = np.where(rm)[0]
                ci = np.where(cm)[0]
                is_land[np.ix_(ri, ci)] |= fix

        h_pos = np.where(is_land, np.maximum(alt_blk, 0.0), 0.0)

        # Exact gnomonic cubed-sphere projection matching src/grid_halo.cu lines 87-99
        cx = cos_lat[:, None] * cos_lon[None, :]
        cy = cos_lat[:, None] * sin_lon[None, :]
        cz = np.broadcast_to(sin_lat[:, None], cx.shape)
        ax, ay, az = np.abs(cx), np.abs(cy), np.abs(cz)

        m_x = (ax >= ay) & (ax >= az)
        m_y = (~m_x) & (ay >= az)
        m_z = (~m_x) & (~m_y)

        panel = np.empty(cx.shape, dtype=np.int32)
        Xs    = np.empty(cx.shape, dtype=np.float32)
        Ys    = np.empty(cx.shape, dtype=np.float32)

        # X faces (0: +x, 2: -x)
        if np.any(m_x):
            inv_cx = 1.0 / cx[m_x]
            pos_x = cx[m_x] > 0.0
            panel[m_x] = np.where(pos_x, 0, 2)
            Xs[m_x] = cy[m_x] * inv_cx
            Ys[m_x] = np.where(pos_x, cz[m_x] * inv_cx, -cz[m_x] * inv_cx)
        # Y faces (1: +y, 3: -y)
        if np.any(m_y):
            inv_cy = 1.0 / cy[m_y]
            pos_y = cy[m_y] > 0.0
            panel[m_y] = np.where(pos_y, 1, 3)
            Xs[m_y] = -cx[m_y] * inv_cy
            Ys[m_y] = np.where(pos_y, cz[m_y] * inv_cy, -cz[m_y] * inv_cy)
        # Z faces (4: +z, 5: -z)
        if np.any(m_z):
            inv_cz = 1.0 / cz[m_z]
            pos_z = cz[m_z] > 0.0
            panel[m_z] = np.where(pos_z, 4, 5)
            Xs[m_z] = np.where(pos_z, cy[m_z] * inv_cz, -cy[m_z] * inv_cz)
            Ys[m_z] = -cx[m_z] * inv_cz

        ii = np.clip(np.floor((np.arctan(Xs) + pi_4) * inv_da).astype(np.int32), 0, N_CUBE - 1)
        jj = np.clip(np.floor((np.arctan(Ys) + pi_4) * inv_da).astype(np.int32), 0, N_CUBE - 1)
        # Note: common.cuh idx2D(p, i, j) = p * PANEL_SIZE + (j + HALO) * N_STRIDE + (i + HALO) -> axis1=j, axis2=i!
        flat_idx = ((panel * N_CUBE + jj) * N_CUBE + ii).ravel()

        w_2d = np.broadcast_to(w_row[:, None], cx.shape).ravel().astype(np.float64)
        hp_r = h_pos.ravel().astype(np.float64)
        il_r = is_land.ravel().astype(np.float64)

        sum_w      += np.bincount(flat_idx, weights=w_2d, minlength=n_cells)
        sum_land_w += np.bincount(flat_idx, weights=w_2d * il_r, minlength=n_cells)
        sum_h      += np.bincount(flat_idx, weights=w_2d * hp_r, minlength=n_cells)
        sum_h2     += np.bincount(flat_idx, weights=w_2d * hp_r * hp_r, minlength=n_cells)

        if (r0 // chunk_rows) % 20 == 0 or r1 == n_lat30:
            print(f"  Aggregated rows {r1:5d}/{n_lat30} ({100.0*r1/n_lat30:5.1f}%) in {_t.perf_counter()-_t0:.1f}s", flush=True)

    ds30.close()
    safe_w = np.maximum(sum_w, 1.0e-12)
    lf_in = (sum_land_w / safe_w).reshape(6, N_CUBE, N_CUBE).astype(np.float32)
    hm_in = (sum_h / safe_w).reshape(6, N_CUBE, N_CUBE).astype(np.float32)
    var_in = np.maximum((sum_h2 / safe_w).reshape(6, N_CUBE, N_CUBE) - hm_in.astype(np.float64) ** 2, 0.0)
    hs_in = np.sqrt(var_in).astype(np.float32)

    # Pure cell-mean orography (0.0 envelope) + strict ocean zeroing -> sharp Po Valley, Genoa, Adriatic!
    lm_in = np.where(lf_in >= 0.50, 1.0, 0.0).astype(np.float32)
    ht_in = np.where(lm_in > 0.5, hm_in, 0.0).astype(np.float32)
    hs_in = np.where(lm_in > 0.5, hs_in, 0.0).astype(np.float32)

    h_topo    = np.zeros((6, N_STRIDE, N_STRIDE), dtype=np.float32)
    h_std     = np.zeros((6, N_STRIDE, N_STRIDE), dtype=np.float32)
    land_frac = np.zeros((6, N_STRIDE, N_STRIDE), dtype=np.float32)
    landmask  = np.zeros((6, N_STRIDE, N_STRIDE), dtype=np.float32)

    h_topo[:, HALO:-HALO, HALO:-HALO]    = ht_in
    h_std[:, HALO:-HALO, HALO:-HALO]     = hs_in
    land_frac[:, HALO:-HALO, HALO:-HALO] = lf_in
    landmask[:, HALO:-HALO, HALO:-HALO]  = lm_in

    # Synchronize 3-cell panel halos cleanly on GPU so panel seams have exact terrain & landmask
    try:
        import sys as _sys
        _sys.path.insert(0, os.path.abspath("."))
        from src.platform_paths import configure_cuda_env
        from src.gpu_backend import compile_raw_module_file
        configure_cuda_env()
        import cupy as _cp
        _mod_g = compile_raw_module_file(
            "src/grid_halo.cu",
            include_dirs=(os.path.abspath("src"),),
            defines=(f"-DN_CUBE_CONFIG={N_CUBE}", "-DNZ_CONFIG=90"),
        )
        _hk = _mod_g.get_function("halo_scalar_3d_kernel")
        _thr = (16, 16, 1)
        _blk = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6)
        for _arr in (h_topo, h_std, land_frac):
            _d = _cp.asarray(_arr.reshape(-1), dtype=_cp.float32)
            _hk(_blk, _thr, (_d, np.int32(1)))
            _arr[:] = _cp.asnumpy(_d).reshape(6, N_STRIDE, N_STRIDE)
        landmask = np.where(land_frac >= 0.50, 1.0, 0.0).astype(np.float32)
        h_topo   = np.where(landmask > 0.5, h_topo, 0.0).astype(np.float32)
        h_std    = np.where(landmask > 0.5, h_std, 0.0).astype(np.float32)
    except Exception as _he:
        print(f"  [Warn] GPU halo sync skipped ({_he}); using edge padding")
        for _arr in (h_topo, h_std, land_frac, landmask):
            _arr[:] = np.pad(_arr[:, HALO:-HALO, HALO:-HALO], ((0, 0), (HALO, HALO), (HALO, HALO)), mode="edge")

    is_ice   = (landmask > 0.5) & ((lat_c160 < -62.0) | ((lat_c160 > 60.0) & (lon_c160 > -65.0) & (lon_c160 < -15.0) & (h_topo > 800.0)))
    landmask = np.where(is_ice, 2.0, landmask).astype(np.float32)
    print(f"  [OK] 925m SRTM15+ aggregation finished in {_t.perf_counter()-_t0:.1f}s | h_topo max={h_topo.max():.0f}m, h_std p99={np.percentile(h_std,99):.1f}m")
else:
    print("=== CZ-NM Surface Builder: Reálná topografie Země (NOAA ETOPO1) ===")

    # 1. Automatické stažení globálního DEM ETOPO1 (rozlišení 0.1° = ~11 km, 13 MB)
    if not os.path.exists(etopo_cache):
        urls = [
            "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude[(-90.0):6:(90.0)][(-180.0):6:(180.0)]",
            "https://cwcgom.aoml.noaa.gov/erddap/griddap/etopo180.nc?altitude[(-90.0):6:(90.0)][(-180.0):6:(180.0)]",
            "https://upwell.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude[(-90.0):6:(90.0)][(-180.0):6:(180.0)]",
        ]
        for url in urls:
            try:
                print(f"Stahuji reálnou topografii NOAA ETOPO1 (13 MB) z:\n  {url} ...")
                urllib.request.urlretrieve(url, etopo_cache)
                print("Stažení úspěšně dokončeno!")
                break
            except Exception as e:
                print(f"  Server nedostupný ({e}), zkouším záložní mirror...")
        else:
            raise RuntimeError("Nepodařilo se stáhnout ETOPO1 z žádného NOAA serveru.")
    else:
        print(f"Používám lokálně uložený dataset {etopo_cache}")

    # 2. Načtení NetCDF-3 souboru (přes scipy nebo přímé binární čtení Int16 matice 1801x3601)
    try:
        from scipy.io import netcdf_file
        with netcdf_file(etopo_cache, "r", mmap=False) as nc:
            lat_dem = nc.variables["latitude"].data.copy().astype(np.float32)
            lon_dem = nc.variables["longitude"].data.copy().astype(np.float32)
            alt_dem = nc.variables["altitude"].data.copy().astype(np.float32)
    except Exception:
        # Čistý NumPy fallback: v NetCDF-3 leží 1801x3601 Int16 pole (big-endian) na konci souboru
        nlat, nlon = 1801, 3601
        lat_dem = np.linspace(-90.0, 90.0, nlat, dtype=np.float32)
        lon_dem = np.linspace(-180.0, 180.0, nlon, dtype=np.float32)
        with open(etopo_cache, "rb") as f:
            f.seek(-nlat * nlon * 2, os.SEEK_END)
            alt_dem = np.frombuffer(f.read(), dtype=">i2").reshape(nlat, nlon).astype(np.float32)

    # 3. Oddělení pevniny a oceánu v 11km rozlišení (oříznutí batymetrie oceánů na 0 m)
    raw_land = (alt_dem > 0.0).astype(np.float32)
    # Odstranění Kaspické prolákliny pod hladinou moře z oceánské masky (vnitrozemí)
    lon_grid, lat_grid = np.meshgrid(lon_dem, lat_dem)
    caspian_sea = (lon_grid > 46.5) & (lon_grid < 54.5) & (lat_grid > 36.5) & (lat_grid < 47.0) & (alt_dem < -25.0)
    raw_land = np.where((alt_dem > -30.0) & (lon_grid > 45.0) & (lon_grid < 56.0) & (lat_grid > 36.0) & (lat_grid < 48.5) & (~caspian_sea), 1.0, raw_land)
    # Filter out below-sea-level dry continental depressions (Lake Eyre, Qattara, Turpan, Death Valley, Dead Sea)
    # by removing any disconnected alt<=0 basin smaller than 500 0.1-deg pixels (~50,000 km^2; keeps Caspian & all seas)
    from scipy.ndimage import label as _nd_label
    _lbl, _ncomp = _nd_label(raw_land < 0.5)
    _sizes = np.bincount(_lbl.ravel())
    _small_dep = (_lbl > 0) & (_sizes[_lbl] < 500)
    raw_land = np.where(_small_dep, 1.0, raw_land).astype(np.float32)
    raw_topo = np.maximum(alt_dem, 0.0)

    # 4. Agregace (plošný průměr + sub-grid směrodatná odchylka) z 0.1° ETOPO1 na buňky C{N_CUBE}
    print(f"Mapuji 6.48 milionu bodů ETOPO1 na Cubed-Sphere C{N_CUBE} (včetně sub-grid drsnosti hor)...")

    # Rychlý klouzavý průměr 5x5 buněk (0.5° x 0.5° okno) v 0.1° rastru před vzorkováním na C160
    def box_filter_2d(arr, radius=2):
        pad_lat = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
        pad_all = np.pad(pad_lat, ((0, 0), (radius, radius)), mode="wrap")
        out = np.zeros_like(arr, dtype=np.float32)
        count = (2 * radius + 1) ** 2
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                out += pad_all[radius + dy : radius + dy + arr.shape[0], radius + dx : radius + dx + arr.shape[1]]
        return out / count

    mean_topo_01 = box_filter_2d(raw_topo, radius=1)
    mean_sq_01   = box_filter_2d(raw_topo ** 2, radius=1)
    std_topo_01  = np.sqrt(np.maximum(mean_sq_01 - mean_topo_01 ** 2, 0.0))
    land_frac_01 = box_filter_2d(raw_land, radius=1)

    # Bilineární vzorkování filtrovaných polí na přesné souřadnice buněk C160
    fi = np.clip((lat_c160 + 90.0) * 10.0, 0.0, 1800.0 - 1e-4)
    fj = ((lon_c160 + 180.0) % 360.0) * 10.0

    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.minimum(i0 + 1, 1800)
    j1 = (j0 + 1) % 3601
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    def sample_bilinear(field_2d):
        return (
            (1.0 - wx) * (1.0 - wy) * field_2d[i0, j0]
            + wx * (1.0 - wy) * field_2d[i0, j1]
            + (1.0 - wx) * wy * field_2d[i1, j0]
            + wx * wy * field_2d[i1, j1]
        ).astype(np.float32)

    h_topo    = sample_bilinear(mean_topo_01)
    h_std     = sample_bilinear(std_topo_01)
    land_frac = sample_bilinear(land_frac_01)

    # 5. Maska povrchu a Envelope orografie (zvýšení efektivní výšky hřebenů pro dynamiku)
    landmask = np.where(land_frac >= 0.45, 1.0, 0.0).astype(np.float32)

    # Envelope orografie: h_envelope = h_mean + 1.0 * h_std (jen na pevnině mimo ledovcové štíty)
    h_envelope = h_topo + 1.0 * h_std
    h_topo   = np.where(landmask > 0.5, h_envelope, 0.0).astype(np.float32)
    is_ice   = (landmask > 0.5) & ((lat_c160 < -62.0) | ((lat_c160 > 60.0) & (lon_c160 > -65.0) & (lon_c160 < -15.0) & (h_topo > 800.0)))
    landmask = np.where(is_ice, 2.0, landmask).astype(np.float32)

# 6. Fyzikální parametry povrchu: Drsnost z0 (m) ze sub-grid členitosti hor h_std, Albedo a SST
# Real Operational Satellite Sea Ice Concentration (NOAA GFS/OISST 0.25° Analysis)
seaice_file = "output/seaice_obs_025deg.npz"
gfs_file = "output/gfs_slice_test.grib2"
loaded_real_seaice = False

if os.path.exists(seaice_file):
    try:
        print("Načítám reálnou pozorovanou koncentraci mořského ledu z:", seaice_file)
        siconc_025 = np.load(seaice_file)["siconc"]
        loaded_real_seaice = True
    except Exception as e:
        print(f"Varování: Načtení {seaice_file} selhalo ({e})")
elif os.path.exists(gfs_file):
    try:
        import cfgrib
        print("Načítám reálnou koncentraci mořského ledu z:", gfs_file)
        ds_gfs = cfgrib.open_datasets(gfs_file, backend_kwargs={"indexpath": ""})
        siconc_025 = [d.siconc.values for d in ds_gfs if "siconc" in d.data_vars][0]
        loaded_real_seaice = True
    except Exception as e:
        print(f"Varování: Načtení {gfs_file} selhalo ({e})")

if loaded_real_seaice:
    fi_ice = np.clip((90.0 - lat_c160) / 0.25, 0.0, 720.0 - 1e-4)
    fj_ice = (((lon_c160 + 360.0) % 360.0) / 0.25) % 1440.0
    i0_i = np.floor(fi_ice).astype(np.int32)
    j0_i = np.floor(fj_ice).astype(np.int32)
    i1_i = np.clip(i0_i + 1, 0, 720)
    j1_i = (j0_i + 1) % 1440
    wy_i = (fi_ice - i0_i).astype(np.float32)
    wx_i = (fj_ice - j0_i).astype(np.float32)

    real_seaice = (
        (1.0 - wx_i) * (1.0 - wy_i) * siconc_025[i0_i, j0_i]
        + wx_i * (1.0 - wy_i) * siconc_025[i0_i, j1_i]
        + (1.0 - wx_i) * wy_i * siconc_025[i1_i, j0_i]
        + wx_i * wy_i * siconc_025[i1_i, j1_i]
    ).astype(np.float32)
    real_seaice = np.clip(np.nan_to_num(real_seaice, nan=0.0), 0.0, 1.0)
    print(f"Reálný mořský led úspěšně namapován na C160! Max={real_seaice.max():.2f}, průměr={real_seaice.mean():.4f}")
else:
    print("Varování: Reálný mořský led nenalezen, použita nulová inicializace mořského ledu.")
    real_seaice = np.zeros_like(lat_c160, dtype=np.float32)

# Line 127: Sea ice is strictly on ocean (landmask == 0.0)
ice_fraction = np.where(landmask == 0.0, real_seaice, 0.0).astype(np.float32)

z0_ocean = (1.0 - real_seaice) * 0.0002 + real_seaice * 0.0015
z0 = np.where(
    landmask == 0.0,
    z0_ocean,
    np.clip(0.08 + 0.0025 * h_std + 0.0002 * h_topo, 0.08, 2.50),
).astype(np.float32)

# Real Satellite/Operational Snow Water Equivalent (SWE mm from NOAA GFS/IMS 0.25°)
snow_file = "output/snow_obs_025deg.npz"
loaded_real_snow = False
if os.path.exists(snow_file):
    print("Načítám reálnou sněhovou pokrývku z:", snow_file)
    swe_025 = np.load(snow_file)["swe"]
    loaded_real_snow = True

if loaded_real_snow:
    fi_sn = np.clip((90.0 - lat_c160) / 0.25, 0.0, 720.0 - 1e-4)
    fj_sn = (((lon_c160 + 360.0) % 360.0) / 0.25) % 1440.0
    i0_s = np.floor(fi_sn).astype(np.int32)
    j0_s = np.floor(fj_sn).astype(np.int32)
    i1_s = np.clip(i0_s + 1, 0, 720)
    j1_s = (j0_s + 1) % 1440
    wy_s = (fi_sn - i0_s).astype(np.float32)
    wx_s = (fj_sn - j0_s).astype(np.float32)

    real_swe = (
        (1.0 - wx_s) * (1.0 - wy_s) * swe_025[i0_s, j0_s]
        + wx_s * (1.0 - wy_s) * swe_025[i0_s, j1_s]
        + (1.0 - wx_s) * wy_s * swe_025[i1_s, j0_s]
        + wx_s * wy_s * swe_025[i1_s, j1_s]
    ).astype(np.float32)
    real_swe = np.clip(np.nan_to_num(real_swe, nan=0.0), 0.0, 5000.0)
    print(f"Reálná sněhová pokrývka namapována na C160! Max={real_swe.max():.1f} mm, průměr={real_swe.mean():.2f} mm")
else:
    real_swe = np.zeros_like(lat_c160, dtype=np.float32)

# Lines 160-163: Snow water is strictly real observed SWE on land
snow_water = np.where(landmask > 0.5, real_swe, 0.0).astype(np.float32)

# Albedo pevniny: real MODIS snow-free albedo (z surface_clim_c*.npz pokud existuje), jinak fallback 0.18
f_snow = np.clip(np.tanh(snow_water / 15.0), 0.0, 1.0)
albedo_ocean = (1.0 - real_seaice) * 0.06 + real_seaice * 0.80
_sclim_path = f"output/surface_clim_c{N_CUBE}.npz"
if os.path.exists(_sclim_path):
    with np.load(_sclim_path) as _sc:
        _alb_bare_init = _sc["albedo_monthly"][10].astype(np.float32)  # November baseline
        _snoalb_init   = _sc["snoalb"].astype(np.float32)
    albedo_land = (1.0 - f_snow) * _alb_bare_init + f_snow * _snoalb_init
    print(f"Používám reálné MODIS snow-free albedo & SNOALB z {_sclim_path}!")
else:
    albedo_land = (1.0 - f_snow) * 0.18 + f_snow * 0.75
albedo = np.where(
    landmask == 0.0, albedo_ocean, np.where(landmask == 2.0, 0.78, albedo_land)
).astype(np.float32)

# 4-Layer Volumetric Soil Moisture Initialization (theta in m3/m3)
# Ingest real continuous 4-layer observational soil moisture if available,
# or use smooth continuous analytical climatology (eliminating all rectangular cuts/boxes)
abs_lat = np.abs(lat_c160)
tropical_wet = 0.12 * np.exp(-0.5 * (abs_lat / 12.0) ** 2)
subtropical_dry = 0.14 * np.exp(-0.5 * ((abs_lat - 24.0) / 9.0) ** 2)
temperate_wet = 0.06 * np.exp(-0.5 * ((abs_lat - 52.0) / 14.0) ** 2)
theta_land = np.clip(0.26 + tropical_wet - subtropical_dry + temperate_wet, 0.08, 0.42).astype(np.float32)

gfs_soil_file = "output/test_gfs_soil.grib2"
loaded_real_soil = False
if os.path.exists(gfs_soil_file):
    try:
        import cfgrib
        print("Načítám reálnou 4-vrstvou půdní vlhkost z NOAA GFS 0.25° (output/test_gfs_soil.grib2)...")
        ds_gfs_soil = cfgrib.open_datasets(gfs_soil_file, backend_kwargs={"indexpath": ""})[0]
        if "soilw" in ds_gfs_soil:
            fi_gfs = np.clip((90.0 - lat_c160) / 0.25, 0.0, 720.0 - 1e-4)
            fj_gfs = ((lon_c160 % 360.0) / 0.25) % 1440.0
            i0_g = np.floor(fi_gfs).astype(np.int32)
            j0_g = np.floor(fj_gfs).astype(np.int32)
            i1_g = np.clip(i0_g + 1, 0, 720)
            j1_g = (j0_g + 1) % 1440
            wy_g = (fi_gfs - i0_g).astype(np.float32)
            wx_g = (fj_gfs - j0_g).astype(np.float32)

            def sample_gfs(f_2d):
                return (
                    (1.0 - wx_g) * (1.0 - wy_g) * f_2d[i0_g, j0_g]
                    + wx_g * (1.0 - wy_g) * f_2d[i0_g, j1_g]
                    + (1.0 - wx_g) * wy_g * f_2d[i1_g, j0_g]
                    + wx_g * wy_g * f_2d[i1_g, j1_g]
                ).astype(np.float32)

            smoist = np.zeros((4, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
            for k in range(4):
                soil_raw = ds_gfs_soil.soilw.values[k]
                valid_mask = (~np.isnan(soil_raw)).astype(np.float32)
                soil_clean = np.nan_to_num(soil_raw, nan=0.0).astype(np.float32)

                sampled_val = sample_gfs(soil_clean)
                sampled_w   = sample_gfs(valid_mask)
                sampled_sm  = np.where(sampled_w > 0.05, sampled_val / np.maximum(sampled_w, 1e-4), theta_land)
                sampled_sm  = np.nan_to_num(sampled_sm, nan=0.28)

                smoist[k] = np.where(
                    landmask == 0.0, 0.45,
                    np.where(landmask == 2.0, 0.10, np.clip(sampled_sm, 0.02, 0.45))
                ).astype(np.float32)

            loaded_real_soil = True
            print("Reálná globální půdní vlhkost úspěšně namapována na síť C160 (s normalizací pobřeží)!")
    except Exception as e:
        print(f"Varování: Načtení GFS půdní vlhkosti selhalo ({e}), použiji hladkou klimatologii.")

if not loaded_real_soil:
    smoist = np.zeros((4, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    for k in range(4):
        smoist[k] = np.where(
            landmask == 0.0, 0.45,
            np.where(landmask == 2.0, 0.10, theta_land)
        ).astype(np.float32)

# 5. Globální 16-kategoriální klasifikace půdních typů USDA/FAO (NCAR WPS 5-minute)
wps_soil_tar = "output/soiltype_top_5m.tar.bz2"
if not os.path.exists(wps_soil_tar):
    try:
        url_soil = "https://www2.mmm.ucar.edu/wrf/src/wps_files/soiltype_top_5m.tar.bz2"
        print(f"Stahuji globální 16-kategoriální klasifikaci půdních typů USDA/FAO (705 KB) z:\n  {url_soil} ...")
        urllib.request.urlretrieve(url_soil, wps_soil_tar)
    except Exception as e:
        print(f"Varování: Stažení WPS soiltype selhalo ({e})")

soil_type = np.full((6, N_STRIDE, N_STRIDE), 6, dtype=np.int32) # Default 6 = Loam
if os.path.exists(wps_soil_tar):
    try:
        import tarfile
        print("Sestavuji globální 5-minutový rastr půdních typů USDA/FAO (2160x4320)...")
        nlat, nlon = 2160, 4320
        global_soil = np.zeros((nlat, nlon), dtype=np.uint8)
        with tarfile.open(wps_soil_tar, "r:bz2") as tar:
            for m in tar.getmembers():
                name = m.name
                if not name.startswith("soiltype_top_5m/") or name.endswith("index"):
                    continue
                base = name.split("/")[-1]
                if "." not in base:
                    continue
                part_x, part_y = base.split(".")
                x0, x1 = int(part_x.split("-")[0]) - 1, int(part_x.split("-")[1])
                y0, y1 = int(part_y.split("-")[0]) - 1, int(part_y.split("-")[1])
                f = tar.extractfile(m)
                raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(24, 246, 246)
                inner = raw[:16, 3:-3, 3:-3]
                dom = (np.argmax(inner, axis=0) + 1).astype(np.uint8)
                global_soil[y0:y1, x0:x1] = dom

        y_idx = np.clip(np.round((lat_c160 + 89.95833) * 12.0).astype(np.int32), 0, 2159)
        x_idx = np.clip(np.round(((lon_c160 + 179.95833) % 360.0) * 12.0).astype(np.int32), 0, 4319)
        sampled_st = global_soil[y_idx, x_idx].astype(np.int32)

        soil_type = np.where(
            landmask == 0.0, 14, # Water
            np.where(landmask == 2.0, 16, # Land Ice
                     np.where(sampled_st == 14, 6, sampled_st)) # Water-on-land fallback to Loam
        ).astype(np.int32)
        print("Půdní typy USDA/FAO úspěšně namapovány na síť C160!")
    except Exception as e:
        print(f"Varování: Zpracování půdních typů selhalo ({e}), použiji výchozí Loam.")

gulf_kuroshio = (
    4.0 * np.exp(-0.5 * (((lon_c160 + 40.0) / 25.0) ** 2 + ((lat_c160 - 42.0) / 12.0) ** 2))
    + 3.5 * np.exp(-0.5 * (((lon_c160 - 150.0) / 25.0) ** 2 + ((lat_c160 - 36.0) / 12.0) ** 2))
)

# Surface temperature with realistic polar sea ice skin temperature
t_ocean_open = 271.35 + 28.5 * (np.cos(lat_rad) ** 2) + gulf_kuroshio
t_ice_skin = np.where(lat_c160 >= 0.0,
                      255.0 - 20.0 * (np.abs(lat_c160) / 90.0),
                      260.0 - 22.0 * (np.abs(lat_c160) / 90.0))

t_ocean_eff = (1.0 - real_seaice) * t_ocean_open + real_seaice * t_ice_skin
t_land = 271.15 + 29.0 * (np.cos(lat_rad) ** 2) - 0.0060 * h_topo
t_glacier = np.where(lat_c160 < -50.0, 222.0 - 0.0065 * h_topo, 245.0 - 0.0065 * h_topo)

tsurf = np.where(
    landmask == 0.0,
    t_ocean_eff,
    np.where(landmask == 2.0, t_glacier, t_land)
).astype(np.float32)

np.savez(
    OUT_SURF,
    h_topo=h_topo,
    h_std=h_std,
    landmask=landmask,
    soil_type=soil_type,
    ice_fraction=ice_fraction,
    snow_water=snow_water,
    smoist=smoist,
    z0=z0,
    albedo=albedo,
    tsurf=tsurf,
)

inner_mask = landmask[:, HALO:-HALO, HALO:-HALO]
inner_topo = h_topo[:, HALO:-HALO, HALO:-HALO]
inner_std  = h_std[:, HALO:-HALO, HALO:-HALO]
print(f"Hotovo! Soubor {OUT_SURF} uložen.")
print(f"Podíl pevniny: {100.0 * np.mean(inner_mask >= 1.0):.1f} % (skutečná Země = 29.2 %)")
print(f"Max průměrná výška buňky C{N_CUBE} (Tibet/Himálaj): {np.max(inner_topo):.0f} m | Max sub-grid členitost: {np.max(inner_std):.0f} m")

if _args.no_plot:
    raise SystemExit(0)

# 7. Vykreslení reálné orografie a pobřeží na síti C{N_CUBE}
lon_in  = lon_c160[:, HALO:-HALO, HALO:-HALO].flatten()
lat_in  = lat_c160[:, HALO:-HALO, HALO:-HALO].flatten()
topo_in = inner_topo.flatten()
mask_in = inner_mask.flatten()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10), sharex=True)

c1 = ax1.tricontourf(lon_in, lat_in, topo_in, levels=np.linspace(0, 5200, 27), cmap="terrain", extend="max")
ax1.tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.8)
plt.colorbar(c1, ax=ax1, label="Nadmořská výška h_topo (m)")
ax1.set_title("CZ-NM Modul Povrchu (C160): Reálná orografie Země (NOAA ETOPO1) a pobřežní čára")
ax1.set_ylabel("Zeměpisná šířka (°)")
ax1.grid(True, linestyle=":", alpha=0.4)

c2 = ax2.tricontourf(lon_in, lat_in, inner_std.flatten(), levels=np.linspace(0, 1200, 25), cmap="magma_r", extend="max")
ax2.tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.7)
plt.colorbar(c2, ax=ax2, label="Sub-grid členitost σ_h (m)")
ax2.set_title("CZ-NM Modul Povrchu (C160): Sub-grid směrodatná odchylka terénu σ_h (drsnost pohoří)")
ax2.set_xlabel("Zeměpisná délka (°)")
ax2.set_ylabel("Zeměpisná šířka (°)")
ax2.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()
plt.savefig("output/surface_preview.png", dpi=150)
plt.close('all')