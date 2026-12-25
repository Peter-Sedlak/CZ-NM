"""
tools/build_surface_clim.py - Build Global 12-Month MODIS Snow-Free Albedo,
MODIS Maximum Snow Albedo (SNOALB), and Annual Mean Deep-Soil Temperature (SOILTEMP)
for CZ-NM Cubed-Sphere Grids (C160, C256, C320).

Uses official NCAR WPS static archives (auto-downloaded if missing):
  - output/albedo_modis.tar.bz2      (0.05 deg, 12-mo snow-free albedo)
  - output/maxsnowalb_modis.tar.bz2  (0.05 deg, maximum snow albedo SNOALB)
  - output/soiltemp_1deg.tar.bz2     (1.00 deg, annual mean deep-soil T in K)

Saves output/surface_clim_c{N_CUBE}.npz with keys:
  - albedo_monthly : (12, 6, N_STRIDE, N_STRIDE) float32
  - snoalb         : (6, N_STRIDE, N_STRIDE) float32
  - t_deep         : (6, N_STRIDE, N_STRIDE) float32
"""
import argparse
import os
import tarfile
import time
import urllib.request
import numpy as np
from scipy.ndimage import distance_transform_edt

HALO = 3
WPS_BASE = "https://www2.mmm.ucar.edu/wrf/src/wps_files/"


def _ensure_archive(filename):
    path = os.path.join("output", filename)
    if not os.path.exists(path):
        os.makedirs("output", exist_ok=True)
        print(f"Downloading {filename} from NCAR WPS...")
        urllib.request.urlretrieve(WPS_BASE + filename, path)
    return path


def _parse_tile_range(basename):
    px, py = basename.split(".")
    x0, x1 = int(px.split("-")[0]) - 1, int(px.split("-")[1])
    y0, y1 = int(py.split("-")[0]) - 1, int(py.split("-")[1])
    return x0, x1, y0, y1


def _fill_nearest_valid(arr2d, valid_mask):
    """Fill invalid cells (e.g. ocean/polar-night) from nearest valid land cell."""
    if np.all(valid_mask):
        return arr2d
    if not np.any(valid_mask):
        return np.zeros_like(arr2d)
    _, idx = distance_transform_edt(~valid_mask, return_indices=True)
    return arr2d[idx[0], idx[1]]


def load_wps_albedo_modis(tar_path):
    """Returns (12, 3600, 7200) float32 in South->North order (row 0 = -89.975), NaN where missing."""
    nlat, nlon = 3600, 7200
    out = np.full((12, nlat, nlon), np.nan, dtype=np.float32)
    t0 = time.perf_counter()
    print(f"Unpacking 12-month MODIS snow-free albedo from {tar_path}...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        for m in tar.getmembers():
            if not m.isfile() or m.name.endswith("index"):
                continue
            base = m.name.split("/")[-1]
            if "." not in base:
                continue
            x0, x1, y0, y1 = _parse_tile_range(base)
            raw = np.frombuffer(tar.extractfile(m).read(), dtype=">i2").reshape(12, 1206, 1206)
            inner = raw[:, 3:-3, 3:-3]
            val = np.where((inner > 0) & (inner <= 10000), inner.astype(np.float32) * 0.0001, np.nan)
            out[:, y0:min(y1, nlat), x0:min(x1, nlon)] = val[:, :min(y1 - y0, nlat - y0), :min(x1 - x0, nlon - x0)]
    # In WRF geogrid binary tiles with dy=-0.05 (row_order=top_bottom), row 0 is +89.975 -> check Sahara!
    # Check mean albedo at 18..28N, 0..30E in July (month index 6) under both orientations
    c0, c1 = int((0.0 + 179.975) / 0.05), int((30.0 + 179.975) / 0.05)
    r_tb0, r_tb1 = int((89.975 - 28.0) / 0.05), int((89.975 - 18.0) / 0.05)
    r_bt0, r_bt1 = int((18.0 + 89.975) / 0.05), int((28.0 + 89.975) / 0.05)
    m_tb = float(np.nanmean(out[6, r_tb0:r_tb1, c0:c1]))
    m_bt = float(np.nanmean(out[6, r_bt0:r_bt1, c0:c1]))
    if m_tb > m_bt:
        print(f"  Verified albedo_modis orientation: top->bottom (Sahara Jul={m_tb:.3f} vs mirror={m_bt:.3f}); flipping to South->North.")
        out = out[:, ::-1, :].copy()
    else:
        print(f"  Verified albedo_modis orientation: bottom->top (Sahara Jul={m_bt:.3f} vs mirror={m_tb:.3f}).")
    print(f"  Unpacked albedo_modis in {time.perf_counter() - t0:.1f}s")
    return out


def load_wps_maxsnowalb(tar_path):
    """Returns (3600, 7200) float32 in South->North order (row 0 = -89.975), NaN where missing."""
    nlat, nlon = 3600, 7200
    out = np.full((nlat, nlon), np.nan, dtype=np.float32)
    t0 = time.perf_counter()
    print(f"Unpacking MODIS max snow albedo (SNOALB) from {tar_path}...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        for m in tar.getmembers():
            if not m.isfile() or m.name.endswith("index"):
                continue
            base = m.name.split("/")[-1]
            if "." not in base:
                continue
            x0, x1, y0, y1 = _parse_tile_range(base)
            raw = np.frombuffer(tar.extractfile(m).read(), dtype=">i2").reshape(1206, 1206)
            inner = raw[3:-3, 3:-3]
            val = np.where((inner > 0) & (inner <= 10000), inner.astype(np.float32) * 0.0001, np.nan)
            out[y0:min(y1, nlat), x0:min(x1, nlon)] = val[:min(y1 - y0, nlat - y0), :min(x1 - x0, nlon - x0)]
    # Verify orientation: boreal Siberia/Canada (55..65N, 60..120E) has dense valid values; ocean SH (55..65S) is empty
    c0, c1 = int((60.0 + 179.975) / 0.05), int((120.0 + 179.975) / 0.05)
    r_tb0, r_tb1 = int((89.975 - 65.0) / 0.05), int((89.975 - 55.0) / 0.05)
    r_bt0, r_bt1 = int((55.0 + 89.975) / 0.05), int((65.0 + 89.975) / 0.05)
    n_tb = int(np.sum(np.isfinite(out[r_tb0:r_tb1, c0:c1])))
    n_bt = int(np.sum(np.isfinite(out[r_bt0:r_bt1, c0:c1])))
    if n_tb > n_bt:
        print(f"  Verified maxsnowalb orientation: top->bottom (Siberia valid={n_tb} vs mirror={n_bt}); flipping to South->North.")
        out = out[::-1, :].copy()
    else:
        print(f"  Verified maxsnowalb orientation: bottom->top (Siberia valid={n_bt} vs mirror={n_tb}).")
    print(f"  Unpacked maxsnowalb_modis in {time.perf_counter() - t0:.1f}s")
    return out


def load_wps_soiltemp(tar_path):
    """Returns (180, 360) float32 in South->North order (row 0 = -89.5), NaN where missing."""
    nlat, nlon = 180, 360
    out = np.full((nlat, nlon), np.nan, dtype=np.float32)
    print(f"Unpacking annual deep-soil temperature (SOILTEMP) from {tar_path}...")
    with tarfile.open(tar_path, "r:bz2") as tar:
        for m in tar.getmembers():
            if not m.isfile() or m.name.endswith("index"):
                continue
            base = m.name.split("/")[-1]
            if "." not in base:
                continue
            x0, x1, y0, y1 = _parse_tile_range(base)
            raw = np.frombuffer(tar.extractfile(m).read(), dtype=">u2").reshape(186, 186)
            inner = raw[3:-3, 3:-3]
            val = np.where((inner > 15000) & (inner < 35000), inner.astype(np.float32) * 0.01, np.nan)
            out[y0:min(y1, nlat), x0:min(x1, nlon)] = val[:min(y1 - y0, nlat - y0), :min(x1 - x0, nlon - x0)]
    # Verify orientation: Sahara (18..28N, 0..30E) should be ~298-303 K, Antarctica (-80..-70S) ~230-250 K
    t_nh = float(np.nanmean(out[108:118, 180:210]))
    t_sh = float(np.nanmean(out[10:20, 180:210]))
    if t_nh < t_sh:
        print(f"  Verified soiltemp orientation: top->bottom; flipping to South->North.")
        out = out[::-1, :].copy()
    else:
        print(f"  Verified soiltemp orientation: bottom->top (Sahara={t_nh:.1f} K, Antarctica={t_sh:.1f} K).")
    return out


def _sample_bilinear_masked(field_2d, lon_deg, lat_deg, lat0, lon0, dlat, dlon):
    """Coastal-normalized bilinear sampling on a global regular South->North lat/lon raster with NaN ocean."""
    nlat, nlon = field_2d.shape
    fi = np.clip((lat_deg - lat0) / dlat, 0.0, float(nlat - 1) - 1e-4)
    fj = (((lon_deg - lon0) % 360.0) / dlon) % float(nlon)
    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.minimum(i0 + 1, nlat - 1)
    j1 = (j0 + 1) % nlon
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    valid = np.isfinite(field_2d)
    f_clean = np.where(valid, field_2d, 0.0).astype(np.float32)
    m_clean = valid.astype(np.float32)

    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    num = w00 * f_clean[i0, j0] + w10 * f_clean[i0, j1] + w01 * f_clean[i1, j0] + w11 * f_clean[i1, j1]
    den = w00 * m_clean[i0, j0] + w10 * m_clean[i0, j1] + w01 * m_clean[i1, j0] + w11 * m_clean[i1, j1]
    return num, den


def build_for_ncube(n_cube, alb_glob, sn_glob, st_glob):
    N_STRIDE = n_cube + 2 * HALO
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE
    grid_file = f"grid_c{n_cube}.bin"
    surf_file = f"output/surface_c{n_cube}.npz"
    if not os.path.exists(grid_file) or not os.path.exists(surf_file):
        print(f"  [Skip] Missing {grid_file} or {surf_file}")
        return

    print(f"\n=== Mapping MODIS Albedo, SNOALB & SOILTEMP -> Cubed-Sphere C{n_cube} ===")
    grid = np.fromfile(grid_file, dtype=np.float32)
    lon_deg = np.degrees(grid[0:TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE))
    lat_deg = np.degrees(grid[TOTAL_2D : 2 * TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE))

    with np.load(surf_file) as surf:
        landmask = surf["landmask"].astype(np.float32)
        h_topo = surf["h_topo"].astype(np.float32)
        soil_type = surf["soil_type"].astype(np.int32) if "soil_type" in surf else np.full_like(landmask, 6, dtype=np.int32)

    is_land = (landmask > 0.5) & (landmask < 1.5) & (soil_type != 16)
    is_ice = (landmask >= 1.5) | (soil_type == 16)

    # 1. 12-month MODIS snow-free albedo
    alb_cs = np.zeros((12, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    # Build annual mean fallback from valid pixels for polar-night NaNs (high latitudes in Dec/Jan)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        alb_ann = np.nanmean(alb_glob, axis=0).astype(np.float32)
    alb_ann_valid = np.isfinite(alb_ann)
    alb_ann_filled = _fill_nearest_valid(np.where(alb_ann_valid, alb_ann, 0.18), alb_ann_valid)

    for mo in range(12):
        # Fill polar-night missing land pixels smoothly with annual mean snow-free albedo
        mo_raw = np.where(np.isfinite(alb_glob[mo]), alb_glob[mo], np.where(alb_ann_valid, alb_ann, np.nan))
        num, den = _sample_bilinear_masked(mo_raw, lon_deg, lat_deg, -89.975, -179.975, 0.05, 0.05)
        fb_num, fb_den = _sample_bilinear_masked(alb_ann_filled, lon_deg, lat_deg, -89.975, -179.975, 0.05, 0.05)
        fb = fb_num / np.maximum(fb_den, 1e-4)
        val = np.where(den > 0.05, num / np.maximum(den, 1e-4), fb)
        # Keep physical MODIS snow-free range [0.06, 0.55] on land (Sahara peaks ~0.40-0.50, boreal ~0.09-0.12)
        val = np.clip(val, 0.06, 0.55)
        alb_cs[mo] = np.where(is_ice, 0.80, np.where(is_land, val, 0.06)).astype(np.float32)

    # 2. MODIS maximum snow albedo (SNOALB)
    sn_num, sn_den = _sample_bilinear_masked(sn_glob, lon_deg, lat_deg, -89.975, -179.975, 0.05, 0.05)
    # Fallback where MODIS has no snow observations (e.g. tropics) or small islands: reasonable open-snow 0.72
    sn_val = np.where(sn_den > 0.05, sn_num / np.maximum(sn_den, 1e-4), 0.72)
    sn_val = np.clip(sn_val, 0.25, 0.85)
    snoalb_cs = np.where(is_ice, 0.85, np.where(is_land, sn_val, 0.84)).astype(np.float32)

    # 3. Annual mean deep-soil temperature (SOILTEMP)
    # NCAR WPS soiltemp_1deg is reduced to mean sea level (+0.0065 K/m); apply exact WRF real.exe
    # lapse-rate correction (-0.0065 * h_topo) so Tibet, Andes, Alps, Greenland & Antarctica are exact!
    st_valid = np.isfinite(st_glob)
    st_filled = _fill_nearest_valid(np.where(st_valid, st_glob, 280.0), st_valid)
    td_num, td_den = _sample_bilinear_masked(st_glob, lon_deg, lat_deg, -89.5, -179.5, 1.0, 1.0)
    td_fb_n, td_fb_d = _sample_bilinear_masked(st_filled, lon_deg, lat_deg, -89.5, -179.5, 1.0, 1.0)
    td_fb = td_fb_n / np.maximum(td_fb_d, 1e-4)
    # Analytical fallback for any extreme edge case (already at terrain height)
    td_ana = 250.0 + 48.0 * np.cos(np.radians(lat_deg)) - 0.0065 * np.maximum(h_topo, 0.0)
    td_sl = np.where(td_den > 0.05, td_num / np.maximum(td_den, 1e-4), td_fb)
    td_val = np.where(
        np.isfinite(td_sl) & (td_sl > 200.0) & (td_sl < 325.0),
        td_sl - 0.0065 * np.maximum(h_topo, 0.0),
        td_ana,
    )
    td_val = np.where(is_ice, np.minimum(td_val, 266.0), td_val)
    t_deep_cs = np.clip(td_val, 210.0, 315.0).astype(np.float32)

    out_file = f"output/surface_clim_c{n_cube}.npz"
    np.savez_compressed(
        out_file,
        albedo_monthly=alb_cs,
        snoalb=snoalb_cs,
        t_deep=t_deep_cs,
    )
    print(f"  Saved {out_file} ({os.path.getsize(out_file) / 1e6:.2f} MB)")

    # Print physical sanity checks over key regions (inner cells only)
    la_i = lat_deg[:, HALO:-HALO, HALO:-HALO]
    lo_i = lon_deg[:, HALO:-HALO, HALO:-HALO]
    lm_i = is_land[:, HALO:-HALO, HALO:-HALO]
    a_jul = alb_cs[6, :, HALO:-HALO, HALO:-HALO]
    a_jan = alb_cs[0, :, HALO:-HALO, HALO:-HALO]
    sn_i = snoalb_cs[:, HALO:-HALO, HALO:-HALO]
    td_i = t_deep_cs[:, HALO:-HALO, HALO:-HALO]

    regions = [
        ("Sahara (20-28N, 0-25E)",       (la_i > 20) & (la_i < 28) & (lo_i > 0) & (lo_i < 25) & lm_i),
        ("Amazon (-8..2N, -70..-55W)",   (la_i > -8) & (la_i < 2) & (lo_i > -70) & (lo_i < -55) & lm_i),
        ("Central EU (48-52N, 12-20E)",  (la_i > 48) & (la_i < 52) & (lo_i > 12) & (lo_i < 20) & lm_i),
        ("Siberia (58-66N, 80-120E)",    (la_i > 58) & (la_i < 66) & (lo_i > 80) & (lo_i < 120) & lm_i),
        ("Tibet (30-36N, 82-98E)",       (la_i > 30) & (la_i < 36) & (lo_i > 82) & (lo_i < 98) & lm_i),
        ("Greenland (70-78N, -48..-32W)",(la_i > 70) & (la_i < 78) & (lo_i > -48) & (lo_i < -32)),
    ]
    print("  Sanity check (region | alb_Jan | alb_Jul | SNOALB | T_deep K):")
    for rname, msk in regions:
        if np.any(msk):
            print(f"    {rname:30s} | {np.mean(a_jan[msk]):.3f}   | {np.mean(a_jul[msk]):.3f}   | {np.mean(sn_i[msk]):.3f}  | {np.mean(td_i[msk]):.1f}")


def main():
    p = argparse.ArgumentParser(description="Build Global MODIS albedo, SNOALB, and SOILTEMP climatologies")
    p.add_argument("--ncubes", type=int, nargs="+", default=[160, 256, 320])
    args = p.parse_args()

    alb_tar = _ensure_archive("albedo_modis.tar.bz2")
    sn_tar = _ensure_archive("maxsnowalb_modis.tar.bz2")
    st_tar = _ensure_archive("soiltemp_1deg.tar.bz2")

    alb_glob = load_wps_albedo_modis(alb_tar)
    sn_glob = load_wps_maxsnowalb(sn_tar)
    st_glob = load_wps_soiltemp(st_tar)

    for nc in args.ncubes:
        build_for_ncube(nc, alb_glob, sn_glob, st_glob)


if __name__ == "__main__":
    main()
