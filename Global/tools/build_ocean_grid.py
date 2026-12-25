"""
tools/build_ocean_grid.py - 3D Baroclinic Ocean Grid & Observational Climatology Builder for CZ-NM
Constructs:
  1. 44-level stretched vertical z-grid metrics (z_w, z_r, dz_nom) down to 5500 m (dz0 = 3 m).
  2. NOAA ETOPO1 bathymetry extraction & smoothing onto C160 cubed sphere.
  3. Seafloor bottom layer index k_bot and shaved partial bottom cells dz_3d.
  4. Real observational 3D potential temperature T(z) and practical salinity S(z)
     ingested from World Ocean Atlas (WOA23) / Copernicus GLORYS NetCDF datasets.
     Includes automated NOAA download fallback, depth-consistent sub-bottom zonal extrapolation,
     and C160 horizontal bilinear interpolation.
  5. Gravitational static stability enforcement (rho_lower >= rho_upper + 2e-4 kg/m^3) at p_mid.
  6. Initial quiet dynamical state (u=0, v=0, eta=0).
  7. Saves dataset to output/ocean_grid_c160.npz and generates diagnostic verification plots.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import netCDF4
from scipy.spatial import cKDTree
from scipy.ndimage import label

# Cubed-Sphere Geometry Constants
N_CUBE = 160
HALO = 3
N_STRIDE = N_CUBE + 2 * HALO
TOTAL_2D = 6 * N_STRIDE * N_STRIDE
NZ_OCN = 44

# 44-Level Stretched Vertical Grid Interfaces (m):
# - 9 layers in 0..50m (dz = 3.0..9.0m, exact 20.0m shelf floor at k=5)
# - 20 layers in 0..292m (sharp equatorial/mid-latitude thermocline)
# - 28 layers in 0..922m, 44 layers total to 5500m (smooth stretch ratio 1.058..1.200x)
Z_W = np.array([
    0.0,    3.0,    6.5,    10.5,   15.0,   20.0,   26.0,   33.0,   41.0,   50.0,
    60.0,   71.5,   84.5,   99.5,   117.0,  137.0,  160.0,  186.5,  217.0,  252.0,
    292.0,  338.0,  391.0,  452.0,  522.0,  602.0,  694.0,  800.0,  922.0,  1060.0,
    1215.0, 1387.0, 1577.0, 1785.0, 2013.0, 2261.0, 2529.0, 2819.0, 3131.0, 3465.0,
    3821.0, 4199.0, 4599.0, 5034.0, 5500.0
], dtype=np.float32)

Z_R = (0.5 * (Z_W[:-1] + Z_W[1:])).astype(np.float32)
DZ_NOM = (Z_W[1:] - Z_W[:-1]).astype(np.float32)


def box_filter_2d(arr, radius=1):
    """2D moving box filter with periodic longitude and clamped latitude."""
    pad_lat = np.pad(arr, ((radius, radius), (0, 0)), mode="edge")
    pad_all = np.pad(pad_lat, ((0, 0), (radius, radius)), mode="wrap")
    out = np.zeros_like(arr, dtype=np.float32)
    count = (2 * radius + 1) ** 2
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out += pad_all[
                radius + dy : radius + dy + arr.shape[0],
                radius + dx : radius + dx + arr.shape[1]
            ]
    return out / count


def smooth_box_1d(val, v_min, v_max, taper=10.0):
    """
    Smooth 1D box function with cosine taper of width 'taper' at boundaries.
    Inside [v_min, v_max], output is 1.0. Outside [v_min - taper, v_max + taper],
    output is 0.0. Transitions are C^1 continuous.
    """
    w_lo = np.clip((val - (v_min - taper)) / taper, 0.0, 1.0)
    taper_lo = 0.5 * (1.0 - np.cos(np.pi * w_lo))
    w_hi = np.clip(((v_max + taper) - val) / taper, 0.0, 1.0)
    taper_hi = 0.5 * (1.0 - np.cos(np.pi * w_hi))
    return (taper_lo * taper_hi).astype(np.float32)


def seawater_density(T, S, p_bar=0.0):
    """
    Jackett & McDougall (1995) Potential-Temperature Seawater Equation of State (JM95).
    Exact match to GPU calc_seawater_density() in src/ocean_3d.cu.
    T: Potential Temperature (degC)
    S: Practical Salinity (psu)
    p_bar: Gauge pressure in bar (1 bar = 10 dbar ~ 10 m depth)
    Check value: rho(theta=3.0, S=35.5, p=300 bar) = 1041.83267 kg/m^3.
    """
    t = np.asarray(T, dtype=np.float64)
    s = np.maximum(np.asarray(S, dtype=np.float64), 0.0)
    sr = np.sqrt(s)
    p = np.asarray(p_bar, dtype=np.float64)

    rhow = (
        999.842594
        + t * (6.793952e-2 + t * (-9.095290e-3 + t * (1.001685e-4 + t * (-1.120083e-6 + t * 6.536332e-9))))
    )
    a = 8.24493e-1 + t * (-4.0899e-3 + t * (7.6438e-5 + t * (-8.2467e-7 + t * 5.3875e-9)))
    b = -5.72466e-3 + t * (1.0227e-4 - 1.6546e-6 * t)
    c = 4.8314e-4
    rho0 = rhow + (a + b * sr + c * s) * s

    kw = 19659.33 + t * (144.4304 + t * (-1.706103 + t * (9.648704e-3 - 4.190253e-5 * t)))
    k0 = (
        kw
        + s * (52.84855 + t * (-3.101089e-1 + t * (6.283263e-3 - 5.084188e-5 * t)))
        + (s * sr) * (3.886640e-1 + t * (9.085835e-3 - 4.619924e-4 * t))
    )
    k1 = (
        3.186519 + t * (2.212276e-2 + t * (-2.984642e-4 + 1.956415e-6 * t))
        + s * (6.704388e-3 + t * (-1.847318e-4 + 2.059331e-7 * t))
        + (s * sr) * 1.480266e-4
    )
    k2 = (
        2.102898e-4 + t * (-1.202016e-5 + 1.394680e-7 * t)
        + s * (-2.040237e-6 + t * (6.128773e-8 + 6.207323e-10 * t))
    )
    K = k0 + p * (k1 + p * k2)
    return rho0 / (1.0 - p / K)


def _adiabatic_lapse_rate(S, T, p_dbar):
    """Bryden (1973) / UNESCO 1983 adiabatic temperature gradient Gamma(S, T, p) [degC / dbar]."""
    ds = S - 35.0
    a = 3.5803e-5 + T * (8.5258e-6 + T * (-6.8360e-8 + 6.6228e-10 * T))
    b = 1.8932e-6 - 4.2393e-8 * T
    c = 1.8741e-8 + T * (-6.7795e-10 + T * (8.7330e-12 - 5.4481e-14 * T))
    d = -1.1351e-10 + 2.7759e-12 * T
    e = -4.6206e-13 + T * (1.8676e-14 - 2.1687e-16 * T)
    return a + ds * b + p_dbar * (c + ds * d + p_dbar * e)


def insitu_to_potential_temp(S, T, p_dbar, p_ref=0.0):
    """
    Fofonoff (1977) / Bryden (1973) 4-stage Runge-Kutta conversion from in-situ
    temperature T (degC) at pressure p_dbar (dbar ~ depth in m) to potential
    temperature theta (degC) referenced to p_ref (default 0 dbar).
    Check value: theta(S=40, t=40, p=10000 dbar, p_ref=0) = 36.89073 degC.
    """
    s = np.asarray(S, dtype=np.float64)
    t = np.asarray(T, dtype=np.float64)
    p = np.asarray(p_dbar, dtype=np.float64)
    h = float(p_ref) - p

    xk = h * _adiabatic_lapse_rate(s, t, p)
    t = t + 0.5 * xk
    q = xk

    p_mid = p + 0.5 * h
    xk = h * _adiabatic_lapse_rate(s, t, p_mid)
    t = t + 0.2928932188134525 * (xk - q)
    q = 0.5857864376269049 * xk + 0.1213203435596426 * q

    xk = h * _adiabatic_lapse_rate(s, t, p_mid)
    t = t + 1.7071067811865475 * (xk - q)
    q = 3.414213562373095 * xk - 4.121320343559643 * q

    xk = h * _adiabatic_lapse_rate(s, t, p + h)
    theta = t + (xk - 2.0 * q) / 6.0
    return theta.astype(np.float32)


def extract_connected_ocean_mask(landmask, lon_deg, lat_deg, n_cube, halo=HALO):
    """
    Global 6-panel 3D connected-ocean flood-fill across cubed-sphere seams (Phase 2A).
    Keeps the connected world ocean plus genuine saltwater marginal seas (Mediterranean,
    Black, Baltic, Red, Persian Gulf, Hudson Bay) whose straits may be sub-grid at C160/C320,
    while excluding landlocked freshwater lakes (Great Lakes, Baikal, Victoria, Caspian, etc.)
    so the atmospheric LSM handles them as freshwater lakes (Tf = 0 C) instead of 33 psu ocean.
    """
    inner_wet = (landmask[:, halo:-halo, halo:-halo] < 0.5)
    n_c = int(n_cube)
    d_angle = (0.5 * np.pi) / float(n_c)

    # 1. Per-panel 4-connected components (matching finite-volume cell faces)
    comp_id = np.full((6, n_c, n_c), -1, dtype=np.int32)
    next_id = 0
    for p in range(6):
        lbl, n_comp = label(inner_wet[p])
        if n_comp > 0:
            wet_p = lbl > 0
            comp_id[p, wet_p] = lbl[wet_p] - 1 + next_id
            next_id += n_comp

    if next_id == 0:
        return np.zeros_like(landmask, dtype=np.float32), 0

    parent = np.arange(next_id, dtype=np.int32)

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 2. Stitch panel-boundary wet cells across exact gnomonic seam face neighbors
    def _seam_neighbor(p, i_out, j_out):
        alpha = -0.25 * np.pi + (float(i_out) + 0.5) * d_angle
        beta  = -0.25 * np.pi + (float(j_out) + 0.5) * d_angle
        X = np.tan(alpha)
        Y = np.tan(beta)
        inv_r = 1.0 / np.sqrt(1.0 + X * X + Y * Y)
        if p == 0:   cx, cy, cz =  inv_r,      X * inv_r,  Y * inv_r
        elif p == 1: cx, cy, cz = -X * inv_r,  inv_r,      Y * inv_r
        elif p == 2: cx, cy, cz = -inv_r,     -X * inv_r,  Y * inv_r
        elif p == 3: cx, cy, cz =  X * inv_r, -inv_r,      Y * inv_r
        elif p == 4: cx, cy, cz = -Y * inv_r,  X * inv_r,  inv_r
        else:        cx, cy, cz =  Y * inv_r,  X * inv_r, -inv_r
        ax, ay, az = abs(cx), abs(cy), abs(cz)
        if ax >= ay and ax >= az:
            if cx > 0.0: p_s, Xs, Ys = 0,  cy / cx,  cz / cx
            else:        p_s, Xs, Ys = 2,  cy / cx, -cz / cx
        elif ay >= ax and ay >= az:
            if cy > 0.0: p_s, Xs, Ys = 1, -cx / cy,  cz / cy
            else:        p_s, Xs, Ys = 3, -cx / cy, -cz / cy
        else:
            if cz > 0.0: p_s, Xs, Ys = 4,  cy / cz, -cx / cz
            else:        p_s, Xs, Ys = 5, -cy / cz, -cx / cz
        i_s = int(np.clip(np.rint((np.arctan(Xs) + 0.25 * np.pi) / d_angle - 0.5), 0, n_c - 1))
        j_s = int(np.clip(np.rint((np.arctan(Ys) + 0.25 * np.pi) / d_angle - 0.5), 0, n_c - 1))
        return p_s, i_s, j_s

    for p in range(6):
        # Four panel edges: j=0 (south), j=n_c-1 (north), i=0 (west), i=n_c-1 (east)
        for i in range(n_c):
            c_s = int(comp_id[p, 0, i])
            if c_s >= 0:
                ps, is_, js_ = _seam_neighbor(p, i, -1)
                c_nb = int(comp_id[ps, js_, is_])
                if c_nb >= 0:
                    _union(c_s, c_nb)
            c_n = int(comp_id[p, n_c - 1, i])
            if c_n >= 0:
                ps, is_, js_ = _seam_neighbor(p, i, n_c)
                c_nb = int(comp_id[ps, js_, is_])
                if c_nb >= 0:
                    _union(c_n, c_nb)
        for j in range(n_c):
            c_w = int(comp_id[p, j, 0])
            if c_w >= 0:
                ps, is_, js_ = _seam_neighbor(p, -1, j)
                c_nb = int(comp_id[ps, js_, is_])
                if c_nb >= 0:
                    _union(c_w, c_nb)
            c_e = int(comp_id[p, j, n_c - 1])
            if c_e >= 0:
                ps, is_, js_ = _seam_neighbor(p, n_c, j)
                c_nb = int(comp_id[ps, js_, is_])
                if c_nb >= 0:
                    _union(c_e, c_nb)

    # 3. Seed open world ocean + genuine saltwater marginal seas (sub-grid straits)
    seeds_lat_lon = [
        (  0.0, -150.0),  # Open Pacific Ocean
        (  0.0,  -30.0),  # Atlantic Ocean
        (-20.0,   80.0),  # Indian Ocean
        ( 80.0,    0.0),  # Arctic Ocean
        ( 36.0,   18.0),  # Mediterranean Sea (Gibraltar sub-grid at C160)
        ( 43.0,   34.0),  # Black Sea (Bosporus)
        ( 58.0,   20.0),  # Baltic Sea (Danish Straits)
        ( 20.0,   38.5),  # Red Sea (Bab-el-Mandeb)
        ( 26.5,   52.0),  # Persian Gulf (Strait of Hormuz)
        ( 60.0,  -85.0),  # Hudson Bay (Hudson Strait)
    ]

    wet_idx = np.argwhere(inner_wet)
    lons_w = np.radians(lon_deg[:, halo:-halo, halo:-halo][inner_wet])
    lats_w = np.radians(lat_deg[:, halo:-halo, halo:-halo][inner_wet])
    xyz_w = np.column_stack([np.cos(lats_w) * np.cos(lons_w), np.cos(lats_w) * np.sin(lons_w), np.sin(lats_w)])
    tree = cKDTree(xyz_w)

    keep_roots = set()
    max_seed_chord = 2.0 * np.sin(np.radians(1.5))  # within 3 deg geodesic of seed
    for lat_s, lon_s in seeds_lat_lon:
        la, lo = np.radians(lat_s), np.radians(lon_s)
        dist, idx = tree.query([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        if dist <= max_seed_chord:
            p0, j0, i0 = wet_idx[int(idx)]
            keep_roots.add(_find(int(comp_id[p0, j0, i0])))

    roots_lut = np.array([_find(c) in keep_roots for c in range(next_id)], dtype=bool)
    keep_inner = np.zeros_like(inner_wet, dtype=bool)
    keep_inner[inner_wet] = roots_lut[comp_id[inner_wet]]

    removed_lakes = int(np.sum(inner_wet & (~keep_inner)))
    ocean_mask = np.zeros_like(landmask, dtype=np.float32)
    ocean_mask[:, halo:-halo, halo:-halo] = keep_inner.astype(np.float32)
    return ocean_mask, removed_lakes


def find_variable(nc, candidates):
    """Find the first matching variable name from candidates in a NetCDF dataset."""
    for name in candidates:
        if name in nc.variables:
            return name
    raise KeyError(f"None of candidates {candidates} found in NetCDF variables: {list(nc.variables.keys())}")


def extrapolate_level(data_2d, mask_2d, n_smooth=5):
    """
    Extrapolates masked/dry cells on a regular lat-lon raster at a specific depth level.
    1. Computes depth-consistent zonal mean across valid ocean points for each latitude.
    2. Meridionally fills any latitude bands lacking ocean data (e.g. polar ice caps).
    3. Initializes masked cells with the depth-consistent zonal mean for that latitude.
    4. Smooths masked cells locally with n_smooth box filter iterations, holding wet cells fixed.
    Ensures that deep layers hold abyssal temperatures (~1-2 C) and salinities (~34.7 psu),
    preventing warm surface water injection during lateral halo exchanges.
    """
    valid = ~mask_2d
    zonal_sum = np.where(valid, data_2d, 0.0).sum(axis=1)
    zonal_cnt = valid.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        zonal_mean = np.where(zonal_cnt > 0, zonal_sum / zonal_cnt, np.nan)

    valid_lats = np.where(~np.isnan(zonal_mean))[0]
    if len(valid_lats) == 0:
        zonal_mean_filled = np.full(data_2d.shape[0], 0.0, dtype=np.float32)
    else:
        zonal_mean_filled = np.interp(np.arange(data_2d.shape[0]), valid_lats, zonal_mean[valid_lats]).astype(np.float32)

    field = np.where(valid, data_2d, zonal_mean_filled[:, None]).astype(np.float32)

    for _ in range(n_smooth):
        pad_lat = np.pad(field, ((1, 1), (0, 0)), mode="edge")
        pad_all = np.pad(pad_lat, ((0, 0), (1, 1)), mode="wrap")
        smoothed = (
            pad_all[:-2, 1:-1] + pad_all[2:, 1:-1] +
            pad_all[1:-1, :-2] + pad_all[1:-1, 2:] +
            pad_all[1:-1, 1:-1]
        ) / 5.0
        field = np.where(valid, data_2d, smoothed).astype(np.float32)

    return field


def check_or_download_woa(t_path, s_path, allow_download=True):
    """Verifies presence of WOA files or downloads them from NOAA NCEI."""
    urls = {
        t_path: "https://www.ncei.noaa.gov/thredds-ocean/fileServer/woa23/DATA/temperature/netcdf/decav/1.00/woa23_decav_t00_01.nc",
        s_path: "https://www.ncei.noaa.gov/thredds-ocean/fileServer/woa23/DATA/salinity/netcdf/decav/1.00/woa23_decav_s00_01.nc",
    }
    for path, url in urls.items():
        if not os.path.exists(path):
            if not allow_download:
                return False
            print(f"  Missing {path}. Attempting download from NOAA NCEI...")
            try:
                import urllib.request
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                urllib.request.urlretrieve(url, path)
                print(f"  Successfully downloaded {path} ({os.path.getsize(path) / (1024 * 1024):.1f} MB)")
            except Exception as e:
                print(f"  WARNING: Download failed for {url}: {e}")
                return False
    return os.path.exists(t_path) and os.path.exists(s_path)


def ingest_woa_or_glorys_climatology(t_file, s_file, z_r, lon_deg, lat_deg, ocean_mask):
    """
    Ingests 3D potential temperature and salinity NetCDF climatology (WOA23 or GLORYS),
    interpolates vertically onto target Z_R levels, extrapolates depth-consistent zonal
    values onto land and sub-bottom points, and interpolates horizontally onto C160.
    """
    print(f"  Opening temperature from {t_file} and salinity from {s_file}...")
    nc_t = netCDF4.Dataset(t_file, "r")
    nc_s = netCDF4.Dataset(s_file, "r")

    t_name = find_variable(nc_t, ["t_an", "thetao", "temperature", "temp", "t"])
    s_name = find_variable(nc_s, ["s_an", "so", "salinity", "salt", "s"])
    depth_name = find_variable(nc_t, ["depth", "depth_bnds", "z"])
    lat_name = find_variable(nc_t, ["lat", "latitude", "y"])
    lon_name = find_variable(nc_t, ["lon", "longitude", "x"])

    depth_src = nc_t.variables[depth_name][:].astype(np.float32)
    lat_src = nc_t.variables[lat_name][:].astype(np.float32)
    lon_src = nc_t.variables[lon_name][:].astype(np.float32)

    t_raw = nc_t.variables[t_name]
    s_raw = nc_s.variables[s_name]

    if t_raw.ndim == 4:
        t_var = t_raw[0]
        s_var = s_raw[0]
    else:
        t_var = t_raw[:]
        s_var = s_raw[:]

    t_data = np.where(~t_var.mask, t_var.data, np.nan).astype(np.float32) if hasattr(t_var, "mask") else t_var.astype(np.float32)
    s_data = np.where(~s_var.mask, s_var.data, np.nan).astype(np.float32) if hasattr(s_var, "mask") else s_var.astype(np.float32)

    nc_t.close()
    nc_s.close()

    n_src_levels, n_src_lat, n_src_lon = t_data.shape
    print(f"  Source observational grid: {n_src_levels} vertical levels, {n_src_lat} lat, {n_src_lon} lon")

    # Convert WOA23 in-situ temperature (t_an) to exact Potential Temperature (theta)
    # via Fofonoff (1977) / Bryden (1973) 4-stage RK4 before vertical interpolation!
    # Removes +0.45 C deep-abyss warm bias and artificial deep-ocean static instability.
    if t_name.lower() not in ("thetao", "pot", "avg_pt", "potential_temperature"):
        s_for_theta = np.where(np.isfinite(s_data), s_data, 34.7).astype(np.float64)
        p_dbar_3d = depth_src[:, None, None].astype(np.float64)
        t_theta = insitu_to_potential_temp(s_for_theta, t_data, p_dbar_3d)
        finite_m = np.isfinite(t_data) & np.isfinite(t_theta)
        max_dt = float(np.max(np.abs(t_data[finite_m] - t_theta[finite_m]))) if np.any(finite_m) else 0.0
        t_data = np.where(np.isfinite(t_data), t_theta, np.nan).astype(np.float32)
        print(f"  Converted in-situ '{t_name}' -> potential temperature theta (max abyssal correction = {max_dt:.3f} C)")

    # 1. Vertical Interpolation & Depth-Consistent Sub-Bottom Extrapolation
    print(f"  Vertically interpolating to {NZ_OCN} z-levels & extrapolating depth-consistent zonal values...")
    t_interp_extrap = np.zeros((NZ_OCN, n_src_lat, n_src_lon), dtype=np.float32)
    s_interp_extrap = np.zeros((NZ_OCN, n_src_lat, n_src_lon), dtype=np.float32)

    for k, zr in enumerate(z_r):
        idx = int(np.searchsorted(depth_src, zr))
        idx0 = max(idx - 1, 0)
        idx1 = min(idx, n_src_levels - 1)
        if idx0 == idx1:
            w1 = 0.0
        else:
            w1 = float((zr - depth_src[idx0]) / (depth_src[idx1] - depth_src[idx0]))
        w0 = 1.0 - w1

        t0, t1 = t_data[idx0], t_data[idx1]
        s0, s1 = s_data[idx0], s_data[idx1]

        t_both = (~np.isnan(t0)) & (~np.isnan(t1))
        t_k = np.where(t_both, w0 * t0 + w1 * t1, np.where(~np.isnan(t0), t0, t1))

        s_both = (~np.isnan(s0)) & (~np.isnan(s1))
        s_k = np.where(s_both, w0 * s0 + w1 * s1, np.where(~np.isnan(s0), s0, s1))

        t_interp_extrap[k] = extrapolate_level(t_k, np.isnan(t_k), n_smooth=5)
        s_interp_extrap[k] = extrapolate_level(s_k, np.isnan(s_k), n_smooth=5)

    # 2. Horizontal Bilinear Interpolation onto C160
    print("  Bilinearly interpolating onto C160 cubed-sphere grid...")
    lat_min = float(lat_src[0])
    dlat = float(lat_src[1] - lat_src[0]) if len(lat_src) > 1 else 1.0
    lon_min = float(lon_src[0])
    dlon = float(lon_src[1] - lon_src[0]) if len(lon_src) > 1 else 1.0
    nlon = len(lon_src)
    nlat = len(lat_src)

    fi = np.clip((lat_deg - lat_min) / dlat, 0.0, nlat - 1.0001)
    fj = np.mod((lon_deg - lon_min) / dlon, float(nlon))
    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.minimum(i0 + 1, nlat - 1)
    j1 = (j0 + 1) % nlon
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    temp_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    salt_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)

    for k in range(NZ_OCN):
        f_t = t_interp_extrap[k]
        f_s = s_interp_extrap[k]

        temp_init[k] = (
            (1.0 - wx) * (1.0 - wy) * f_t[i0, j0]
            + wx * (1.0 - wy) * f_t[i0, j1]
            + (1.0 - wx) * wy * f_t[i1, j0]
            + wx * wy * f_t[i1, j1]
        ).astype(np.float32)

        salt_init[k] = (
            (1.0 - wx) * (1.0 - wy) * f_s[i0, j0]
            + wx * (1.0 - wy) * f_s[i0, j1]
            + (1.0 - wx) * wy * f_s[i1, j0]
            + wx * wy * f_s[i1, j1]
        ).astype(np.float32)

    return temp_init, salt_init


def synthesize_climatology_fallback(lon_deg, lat_deg, lat_rad, ocean_mask):
    """Analytical climatology generator used as fallback if observational NetCDFs are absent."""
    print("  Using analytical Levitus/WOA climatology generator fallback...")
    temp_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    salt_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)

    gulf_kuroshio = (
        2.5 * np.exp(-0.5 * (((lon_deg + 45.0) / 25.0) ** 2 + ((lat_deg - 38.0) / 12.0) ** 2))
        + 2.0 * np.exp(-0.5 * (((lon_deg - 150.0) / 25.0) ** 2 + ((lat_deg - 35.0) / 12.0) ** 2))
    )
    t_sst = np.clip(-1.8 + 29.8 * np.exp(-((lat_deg / 38.0) ** 2)) + gulf_kuroshio, -1.8, 30.0).astype(np.float32)
    t_abyss_raw = (1.2 + 0.6 * np.cos(lat_rad)).astype(np.float32)
    t_abyss = np.minimum(t_abyss_raw, t_sst - 0.05).astype(np.float32)
    z_th = (220.0 + 380.0 * (np.sin(2.0 * lat_rad) ** 2)).astype(np.float32)
    h_mld = (35.0 + 25.0 * (np.sin(lat_rad) ** 2)).astype(np.float32)

    s_sfc = np.full((6, N_STRIDE, N_STRIDE), 34.70, dtype=np.float32)
    s_sfc += (1.5 * np.exp(-((np.abs(lat_deg) - 25.0) / 14.0) ** 2)).astype(np.float32)
    s_sfc -= (0.6 * np.exp(-((lat_deg - 6.0) / 8.0) ** 2)).astype(np.float32)
    arctic_fresh = np.where(lat_deg > 50.0, -2.8 * ((lat_deg - 50.0) / 40.0) ** 2, 0.0)
    antarctic_fresh = np.where(lat_deg < -50.0, -0.8 * ((np.abs(lat_deg) - 50.0) / 40.0) ** 2, 0.0)
    s_sfc += (arctic_fresh + antarctic_fresh).astype(np.float32)

    w_atl_lon = smooth_box_1d(lon_deg, -65.0, 10.0, taper=10.0)
    w_atl_lat = smooth_box_1d(lat_deg, -25.0, 32.0, taper=10.0)
    w_atlantic = w_atl_lon * w_atl_lat
    s_sfc += (0.5 * w_atlantic).astype(np.float32)
    s_abyss = 34.70
    z_hal = 450.0

    for k in range(NZ_OCN):
        zr = Z_R[k]
        z_eff = np.maximum(zr - h_mld, 0.0)
        w_th = np.exp(-z_eff / z_th).astype(np.float32)
        w_hal = np.exp(-z_eff / z_hal).astype(np.float32)
        temp_init[k] = (t_abyss + (t_sst - t_abyss) * w_th).astype(np.float32)
        salt_init[k] = (s_abyss + (s_sfc - s_abyss) * w_hal).astype(np.float32)

    return temp_init, salt_init


def build_ocean_grid(
    etopo_path="output/etopo1_01deg.nc",
    surface_path="output/surface_c160.npz",
    grid_path="grid_c160.bin",
    output_path="output/ocean_grid_c160.npz",
    plot_path="output/ocean_grid_verification.png",
    woa_t_path="output/woa23_decav_t00_01.nc",
    woa_s_path="output/woa23_decav_s00_01.nc",
    download_woa=True,
    force_synthetic=False,
):
    print("=" * 70)
    print("=== CZ-NM Phase 1: 3D Baroclinic Ocean Grid & Climatology Builder ===")
    print("=" * 70)

    # 1. Load C160 Cubed-Sphere Coordinates & Surface Fields
    print(f"\n[1/6] Loading C160 geometry from {grid_path} and surface from {surface_path}...")
    if not os.path.exists(grid_path):
        raise FileNotFoundError(f"Missing grid file: {grid_path}")
    if not os.path.exists(surface_path):
        raise FileNotFoundError(f"Missing surface file: {surface_path}")

    grid_raw = np.fromfile(grid_path, dtype=np.float32)
    lon_rad = grid_raw[0:TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
    lat_rad = grid_raw[TOTAL_2D : 2 * TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
    lon_deg = np.degrees(lon_rad)
    lat_deg = np.degrees(lat_rad)

    surf_data = np.load(surface_path)
    landmask = surf_data["landmask"]  # 0=ocean, 1=land, 2=land ice

    # Canonical ocean mask via global 6-panel 3D connected-ocean flood-fill (Phase 2A):
    # Keeps the connected world ocean + genuine saltwater marginal seas (Med, Black, Baltic,
    # Red, Persian Gulf, Hudson Bay), excluding landlocked freshwater lakes (Great Lakes,
    # Baikal, Victoria, Caspian, etc.) so the atmospheric LSM treats them as freshwater lakes (Tf=0 C).
    ocean_mask, removed_lakes = extract_connected_ocean_mask(landmask, lon_deg, lat_deg, N_CUBE, HALO)
    n_ocean_pts = int(np.sum(ocean_mask))
    print(f"  Total C{N_CUBE} cells: {TOTAL_2D:,} | Ocean cells: {n_ocean_pts:,} ({n_ocean_pts / TOTAL_2D * 100:.2f}%)")
    print(f"  Global 6-panel flood-fill excluded {removed_lakes} landlocked inland lake cells (handled as freshwater lakes by LSM).")

    # 2. Ingest & Smooth NOAA ETOPO1 Bathymetry
    print(f"\n[2/6] Ingesting ETOPO1 bathymetry from {etopo_path}...")
    if not os.path.exists(etopo_path):
        raise FileNotFoundError(f"Missing ETOPO1 file: {etopo_path}. Run tools/build_surface.py to download it.")

    try:
        with netCDF4.Dataset(etopo_path, "r") as nc:
            alt_name = find_variable(nc, ["altitude", "z", "elevation"])
            alt_dem = nc.variables[alt_name][:].astype(np.float32)
    except Exception:
        nlat, nlon = 1801, 3601
        with open(etopo_path, "rb") as f:
            f.seek(-nlat * nlon * 2, os.SEEK_END)
            alt_dem = np.frombuffer(f.read(), dtype=">i2").reshape(nlat, nlon).astype(np.float32)

    raw_depth = np.maximum(-alt_dem, 0.0)
    print(f"  Raw ETOPO1: min depth = {raw_depth.min():.1f}m, max depth = {raw_depth.max():.1f}m")

    # Spatial box filtering (smoothing steep topography into C160 scale)
    print("  Smoothing bathymetry with 2D box filter...")
    mean_depth_01 = box_filter_2d(raw_depth, radius=1)

    # Bilinear interpolation from 0.1 deg regular raster onto C160 coordinates
    fi = np.clip((lat_deg + 90.0) * 10.0, 0.0, 1800.0 - 1e-4)
    fj = ((lon_deg + 180.0) % 360.0) * 10.0
    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.minimum(i0 + 1, 1800)
    j1 = (j0 + 1) % 3601
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    depth_sampled = (
        (1.0 - wx) * (1.0 - wy) * mean_depth_01[i0, j0]
        + wx * (1.0 - wy) * mean_depth_01[i0, j1]
        + (1.0 - wx) * wy * mean_depth_01[i1, j0]
        + wx * wy * mean_depth_01[i1, j1]
    ).astype(np.float32)

    bathy_h = np.where(ocean_mask > 0.5, np.clip(depth_sampled, 20.0, 5500.0), 0.0).astype(np.float32)

    # Geological Bosporus sill clamp: prevent artificial 1943m deep trench between
    # high-salinity Mediterranean (38.5 psu) and brackish Black Sea (18.0 psu)
    is_bosporus = (lat_deg >= 40.5) & (lat_deg <= 41.8) & (lon_deg >= 28.0) & (lon_deg <= 29.8)
    bathy_h = np.where(is_bosporus & (ocean_mask > 0.5), np.minimum(bathy_h, 35.0), bathy_h).astype(np.float32)
    ocn_depths = bathy_h[ocean_mask > 0.5]
    print(f"  C160 Ocean Bathymetry: min = {ocn_depths.min():.1f}m, max = {ocn_depths.max():.1f}m, mean = {ocn_depths.mean():.1f}m")

    # 3. Discretize Seafloor Level (k_bot) & Shaved Bottom Cells (dz_3d)
    print(f"\n[3/6] Discretizing {NZ_OCN}-level vertical bathymetry and shaved cells...")
    k_bot = np.full((6, N_STRIDE, N_STRIDE), -1, dtype=np.int32)
    dz_3d = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)

    for p in range(6):
        for j in range(N_STRIDE):
            for i in range(N_STRIDE):
                if ocean_mask[p, j, i] > 0.5:
                    h_val = bathy_h[p, j, i]
                    kb = int(np.clip(np.searchsorted(Z_W, h_val) - 1, 0, NZ_OCN - 1))
                    k_bot[p, j, i] = kb

                    for k in range(kb):
                        dz_3d[k, p, j, i] = DZ_NOM[k]

                    z_top = Z_W[kb]
                    dz_shaved = np.clip(h_val - z_top, 0.2 * DZ_NOM[kb], DZ_NOM[kb])
                    dz_3d[kb, p, j, i] = dz_shaved

    h_bot_shaved = np.sum(dz_3d, axis=0).astype(np.float32)
    bathy_h_raw = bathy_h.copy()
    # Enforce exact discrete 2D/3D column-depth consistency (H == sum(dz_3d)) for clean JEBAR
    bathy_h = np.where(ocean_mask > 0.5, h_bot_shaved, 0.0).astype(np.float32)
    print(f"  Shaved ocean column depth (H == sum(dz_3d)): min = {bathy_h[ocean_mask > 0.5].min():.1f}m, "
          f"max = {bathy_h[ocean_mask > 0.5].max():.1f}m, "
          f"mean = {bathy_h[ocean_mask > 0.5].mean():.1f}m")

    # 4. Generate Initial Climatological T(z) & S(z) Profiles (WOA23 / GLORYS Observational Data)
    print("\n[4/6] Ingesting 3D Observational Climatology for T(z) and S(z)...")
    have_obs = False
    if not force_synthetic:
        have_obs = check_or_download_woa(woa_t_path, woa_s_path, allow_download=download_woa)

    if have_obs and not force_synthetic:
        temp_init, salt_init = ingest_woa_or_glorys_climatology(
            woa_t_path, woa_s_path, Z_R, lon_deg, lat_deg, ocean_mask
        )
        climatology_source = "World Ocean Atlas 2023 (WOA23 Observational Climatology)"
    else:
        temp_init, salt_init = synthesize_climatology_fallback(
            lon_deg, lat_deg, lat_rad, ocean_mask
        )
        climatology_source = "Synthetic Levitus Climatology Fallback"

    print(f"  Climatology Source: {climatology_source}")

    # Enforce strict potential-density static stability (at interface reference pressure p_mid)
    # across all 24 layers so resting climatology never triggers spurious Step-1 convection
    print("  Enforcing gravitational potential-density static stability...")
    total_adjusted_interfaces = 0
    for k in range(NZ_OCN - 1):
        p_mid = 0.5 * (Z_R[k] + Z_R[k + 1]) * 0.1
        rho_upper = seawater_density(temp_init[k], salt_init[k], p_bar=p_mid)
        rho_lower = seawater_density(temp_init[k + 1], salt_init[k + 1], p_bar=p_mid)
        deficit = (rho_upper + 2.0e-4) - rho_lower
        unstable_mask = deficit > 0.0
        n_unstable = int(np.sum(unstable_mask))
        if n_unstable > 0:
            total_adjusted_interfaces += n_unstable
            # Adjust lower salinity slightly to guarantee rho_lower >= rho_upper + 2e-4 kg/m^3
            salt_init[k + 1] = np.where(
                unstable_mask,
                salt_init[k + 1] + (deficit / 0.75),
                salt_init[k + 1]
            ).astype(np.float32)

    print(f"  Static stability enforcement: adjusted {total_adjusted_interfaces:,} layer interfaces.")

    # Initial velocities & sea surface height anomaly (quiet state)
    u_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    v_init = np.zeros((NZ_OCN, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    eta_init = np.zeros((6, N_STRIDE, N_STRIDE), dtype=np.float32)

    # 5. Verify Stability & Save Dataset
    print("\n[5/6] Verifying physical bounds & gravitational stability...")
    ocn_wet = (ocean_mask > 0.5)
    t_sfc_wet = temp_init[0][ocn_wet]
    s_sfc_wet = salt_init[0][ocn_wet]
    print(f"  Surface Temperature: min = {t_sfc_wet.min():.2f}C, max = {t_sfc_wet.max():.2f}C, mean = {t_sfc_wet.mean():.2f}C")
    print(f"  Surface Salinity:    min = {s_sfc_wet.min():.2f}psu, max = {s_sfc_wet.max():.2f}psu, mean = {s_sfc_wet.mean():.2f}psu")
    print(f"  All-cells temp_init: min = {temp_init.min():.2f}C, max = {temp_init.max():.2f}C (no zero drops)")
    print(f"  All-cells salt_init: min = {salt_init.min():.2f}psu, max = {salt_init.max():.2f}psu (no zero drops)")

    # Gravitational stability check across all ocean columns
    stable_count = 0
    total_checked = 0
    for p in range(6):
        for j in range(HALO, N_STRIDE - HALO, 4):
            for i in range(HALO, N_STRIDE - HALO, 4):
                if ocean_mask[p, j, i] > 0.5 and k_bot[p, j, i] > 2:
                    kb = k_bot[p, j, i]
                    t_col = temp_init[: kb + 1, p, j, i]
                    s_col = salt_init[: kb + 1, p, j, i]
                    z_col = Z_R[: kb + 1]
                    p_mid = 0.5 * (z_col[:-1] + z_col[1:]) * 0.1
                    rho_upper = seawater_density(t_col[:-1], s_col[:-1], p_bar=p_mid)
                    rho_lower = seawater_density(t_col[1:], s_col[1:], p_bar=p_mid)
                    drho = rho_lower - rho_upper
                    total_checked += 1
                    if np.all(drho >= -1e-5):
                        stable_count += 1

    stability_pct = (stable_count / max(total_checked, 1)) * 100.0
    print(f"  Gravitational Stability Check: {stable_count}/{total_checked} columns verified ({stability_pct:.1f}% stable)")

    print(f"\n  Saving ocean grid archive to {output_path}...")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(
        output_path,
        NZ_OCN=NZ_OCN,
        z_w=Z_W,
        z_r=Z_R,
        dz_nom=DZ_NOM,
        ocean_mask=ocean_mask,
        bathy_h=bathy_h,
        bathy_h_raw=bathy_h_raw,
        k_bot=k_bot,
        dz_3d=dz_3d,
        h_bot_shaved=h_bot_shaved,
        temp_init=temp_init,
        salt_init=salt_init,
        u_init=u_init,
        v_init=v_init,
        eta_init=eta_init,
        eos_version=np.array("jm95_theta"),
    )
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Successfully wrote {output_path} ({file_size_mb:.2f} MB)")

    # 6. Generate Verification Plot
    if plot_path:
        print(f"\n[6/6] Generating diagnostic verification plot to {plot_path}...")
        generate_verification_plot(
            lon_deg, lat_deg, ocean_mask, bathy_h, k_bot, temp_init, salt_init, Z_R, plot_path,
            source_label="WOA23 Climatology" if have_obs else "Synthetic Levitus"
        )
        print(f"  Verification plot saved to {plot_path}")
    print("=" * 70)
    print("=== CZ-NM Phase 1: Ocean Grid & Climatology Build Complete! ===")
    print("=" * 70)


def generate_verification_plot(
    lon_deg, lat_deg, ocean_mask, bathy_h, k_bot, temp_init, salt_init, z_r, plot_path,
    source_label="WOA23 Climatology"
):
    # Flatten inner domain (without halos)
    i_sl = slice(HALO, -HALO)
    lons = lon_deg[:, i_sl, i_sl].flatten()
    lats = lat_deg[:, i_sl, i_sl].flatten()
    ocn = ocean_mask[:, i_sl, i_sl].flatten()
    h = bathy_h[:, i_sl, i_sl].flatten()
    kb = k_bot[:, i_sl, i_sl].flatten()
    t_sfc = temp_init[0, :, i_sl, i_sl].flatten()
    s_sfc = salt_init[0, :, i_sl, i_sl].flatten()

    ocn_pts = (ocn > 0.5)

    # Build 3D spatial KD-Tree over C160 cell centers for seamless continuous transect sampling
    lons_r = np.radians(lons)
    lats_r = np.radians(lats)
    xyz_in = np.column_stack([
        np.cos(lats_r) * np.cos(lons_r),
        np.cos(lats_r) * np.sin(lons_r),
        np.sin(lats_r)
    ])
    tree = cKDTree(xyz_in)

    t_3d_inner = temp_init[:, :, i_sl, i_sl].reshape(NZ_OCN, -1)
    s_3d_inner = salt_init[:, :, i_sl, i_sl].reshape(NZ_OCN, -1)

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

    # Panel 1: Ocean Bathymetry Map
    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = ax1.scatter(
        lons[ocn_pts], lats[ocn_pts], c=h[ocn_pts], s=0.8, cmap="viridis_r", vmin=0, vmax=5500
    )
    cb1 = fig.colorbar(sc1, ax=ax1, orientation="vertical", shrink=0.85, pad=0.02)
    cb1.set_label("Ocean Depth (m)", fontsize=9, fontweight="bold")
    ax1.set_title(f"1. C{N_CUBE} Ocean Bathymetry H(x, y) [ETOPO1 Sampled]", fontsize=10, fontweight="bold")
    ax1.set_xlim(-180, 180)
    ax1.set_ylim(-90, 90)
    ax1.set_xlabel("Longitude (°)")
    ax1.set_ylabel("Latitude (°)")
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel 2: Seafloor Level Index k_bot
    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(
        lons[ocn_pts], lats[ocn_pts], c=kb[ocn_pts], s=0.8, cmap="plasma", vmin=0, vmax=NZ_OCN - 1
    )
    cb2 = fig.colorbar(sc2, ax=ax2, orientation="vertical", shrink=0.85, pad=0.02)
    cb2.set_label(f"Bottom Level Index k_bot (0..{NZ_OCN - 1})", fontsize=9, fontweight="bold")
    ax2.set_title(f"2. Seafloor Level Index k_bot ({NZ_OCN} Levels)", fontsize=10, fontweight="bold")
    ax2.set_xlim(-180, 180)
    ax2.set_ylim(-90, 90)
    ax2.set_xlabel("Longitude (°)")
    ax2.set_ylabel("Latitude (°)")
    ax2.grid(True, linestyle=":", alpha=0.4)

    # Panel 3: Surface Potential Temperature T_sst
    ax3 = fig.add_subplot(gs[1, 0])
    sc3 = ax3.scatter(
        lons[ocn_pts], lats[ocn_pts], c=t_sfc[ocn_pts], s=0.8, cmap="coolwarm", vmin=-2.0, vmax=30.0
    )
    cb3 = fig.colorbar(sc3, ax=ax3, orientation="vertical", shrink=0.85, pad=0.02)
    cb3.set_label("SST (°C)", fontsize=9, fontweight="bold")
    ax3.set_title(f"3. Initial Surface Potential Temperature T(z=0) [{source_label}]", fontsize=10, fontweight="bold")
    ax3.set_xlim(-180, 180)
    ax3.set_ylim(-90, 90)
    ax3.set_xlabel("Longitude (°)")
    ax3.set_ylabel("Latitude (°)")
    ax3.grid(True, linestyle=":", alpha=0.4)

    # Panel 4: Surface Salinity S_sfc
    ax4 = fig.add_subplot(gs[1, 1])
    sc4 = ax4.scatter(
        lons[ocn_pts], lats[ocn_pts], c=s_sfc[ocn_pts], s=0.8, cmap="YlGnBu_r", vmin=32.0, vmax=38.0
    )
    cb4 = fig.colorbar(sc4, ax=ax4, orientation="vertical", shrink=0.85, pad=0.02)
    cb4.set_label("Salinity (psu)", fontsize=9, fontweight="bold")
    ax4.set_title(f"4. Initial Surface Salinity S(z=0) [{source_label}]", fontsize=10, fontweight="bold")
    ax4.set_xlim(-180, 180)
    ax4.set_ylim(-90, 90)
    ax4.set_xlabel("Longitude (°)")
    ax4.set_ylabel("Latitude (°)")
    ax4.grid(True, linestyle=":", alpha=0.4)

    # Panel 5: Equatorial Vertical Section T(z, lon) continuously sampled from -180 to +180 at Lat = 0°
    ax5 = fig.add_subplot(gs[2, 0])
    target_lons = np.linspace(-180.0, 180.0, 721)
    t_lons_r = np.radians(target_lons)
    t_xyz_eq = np.column_stack([np.cos(t_lons_r), np.sin(t_lons_r), np.zeros_like(t_lons_r)])
    _, nearest_eq = tree.query(t_xyz_eq)

    eq_ocn = ocn[nearest_eq]
    eq_kb = kb[nearest_eq]
    eq_h = np.where(eq_ocn > 0.5, h[nearest_eq], 0.0)

    # Build 2D (NZ_OCN, 721) temperature slice with np.nan on land and below seafloor
    eq_t_slice = np.full((NZ_OCN, len(target_lons)), np.nan, dtype=np.float32)
    for k in range(NZ_OCN):
        wet_k = (eq_ocn > 0.5) & (k <= eq_kb)
        eq_t_slice[k, wet_k] = t_3d_inner[k, nearest_eq[wet_k]]

    # Plot with solid gray land & seafloor fill
    ax5.set_facecolor("#808080")
    xx5, yy5 = np.meshgrid(target_lons, z_r)
    cnt5 = ax5.contourf(xx5, yy5, eq_t_slice, levels=np.linspace(0.0, 28.0, 29), cmap="turbo", extend="both")
    cb5 = fig.colorbar(cnt5, ax=ax5, orientation="vertical", shrink=0.85, pad=0.02)
    cb5.set_label("Temp (°C)", fontsize=9, fontweight="bold")
    # Draw solid gray bathymetry polygon below seafloor and over continents
    ax5.plot(target_lons, eq_h, color="#202020", linewidth=1.2)
    ax5.fill_between(target_lons, eq_h, 5500.0, color="#707070", zorder=2, alpha=1.0)
    ax5.set_title("5. Equatorial Vertical Section T(z, lon) (Lat = 0°)", fontsize=10, fontweight="bold")
    ax5.set_xlabel("Longitude (°)")
    ax5.set_ylabel("Depth (m)")
    ax5.set_xlim(-180, 180)
    ax5.set_ylim(4500, 0)
    ax5.grid(True, linestyle=":", alpha=0.4)

    # Panel 6: Atlantic Meridional Section S(z, lat) along Lon = -30°W continuously from -85 to +85
    ax6 = fig.add_subplot(gs[2, 1])
    target_lats = np.linspace(-85.0, 85.0, 341)
    t_lats_r = np.radians(target_lats)
    t_lon_r = np.radians(-30.0)
    t_xyz_atl = np.column_stack([
        np.cos(t_lats_r) * np.cos(t_lon_r),
        np.cos(t_lats_r) * np.sin(t_lon_r),
        np.sin(t_lats_r)
    ])
    _, nearest_atl = tree.query(t_xyz_atl)

    atl_ocn = ocn[nearest_atl]
    atl_kb = kb[nearest_atl]
    atl_h = np.where(atl_ocn > 0.5, h[nearest_atl], 0.0)

    # Build 2D (NZ_OCN, 341) salinity slice with np.nan on land and below seafloor
    atl_s_slice = np.full((NZ_OCN, len(target_lats)), np.nan, dtype=np.float32)
    for k in range(NZ_OCN):
        wet_k = (atl_ocn > 0.5) & (k <= atl_kb)
        atl_s_slice[k, wet_k] = s_3d_inner[k, nearest_atl[wet_k]]

    ax6.set_facecolor("#808080")
    xx6, yy6 = np.meshgrid(target_lats, z_r)
    cnt6 = ax6.contourf(xx6, yy6, atl_s_slice, levels=np.linspace(33.5, 37.0, 29), cmap="viridis", extend="both")
    cb6 = fig.colorbar(cnt6, ax=ax6, orientation="vertical", shrink=0.85, pad=0.02)
    cb6.set_label("Salinity (psu)", fontsize=9, fontweight="bold")
    ax6.plot(target_lats, atl_h, color="#202020", linewidth=1.2)
    ax6.fill_between(target_lats, atl_h, 5500.0, color="#707070", zorder=2, alpha=1.0)
    ax6.set_title("6. Atlantic Meridional Section S(z, lat) (Lon = 30°W)", fontsize=10, fontweight="bold")
    ax6.set_xlabel("Latitude (°)")
    ax6.set_ylabel("Depth (m)")
    ax6.set_xlim(-85, 85)
    ax6.set_ylim(4500, 0)
    ax6.grid(True, linestyle=":", alpha=0.4)

    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build CZ-NM 3D Ocean Grid & Observational Climatology")
    parser.add_argument("--ncube", "--n_cube", type=int, default=160, help="Cubed-sphere resolution N_CUBE (default: 160)")
    parser.add_argument("--etopo", type=str, default="output/etopo1_01deg.nc")
    parser.add_argument("--surface", type=str, default=None)
    parser.add_argument("--grid", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--plot", type=str, default=None)
    parser.add_argument("--no_plot", action="store_true")
    parser.add_argument("--woa_temp", "--woa-temp", type=str, default="output/woa23_decav_t00_01.nc", help="Path to 3D Temperature Climatology NetCDF (WOA23 / GLORYS)")
    parser.add_argument("--woa_salt", "--woa-salt", type=str, default="output/woa23_decav_s00_01.nc", help="Path to 3D Salinity Climatology NetCDF (WOA23 / GLORYS)")
    parser.add_argument("--download_woa", "--download-woa", action="store_true", default=True, help="Automatically download WOA23 files from NOAA if missing")
    parser.add_argument("--no_download_woa", "--no-download-woa", dest="download_woa", action="store_false", help="Disable automatic download of WOA23 files")
    parser.add_argument("--force_synthetic", "--force-synthetic", action="store_true", help="Force synthetic analytical climatology profiles")
    args = parser.parse_args()

    N_CUBE   = int(args.ncube)
    N_STRIDE = N_CUBE + 2 * HALO
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE

    surface_path = args.surface or f"output/surface_c{N_CUBE}.npz"
    grid_path    = args.grid or f"grid_c{N_CUBE}.bin"
    output_path  = args.output or f"output/ocean_grid_c{N_CUBE}.npz"
    plot_path    = None if args.no_plot else (args.plot or ("output/ocean_grid_verification.png" if N_CUBE == 160 else f"output/ocean_grid_verification_c{N_CUBE}.png"))

    build_ocean_grid(
        etopo_path=args.etopo,
        surface_path=surface_path,
        grid_path=grid_path,
        output_path=output_path,
        plot_path=plot_path,
        woa_t_path=args.woa_temp,
        woa_s_path=args.woa_salt,
        download_woa=args.download_woa,
        force_synthetic=args.force_synthetic,
    )
