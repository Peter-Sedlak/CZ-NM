"""
tools/ingest_analysis.py - Operational Weather Analysis Ingestion for CZ-NM
Downloads real-time operational global analysis from NOAA GFS or ECMWF IFS,
horizontally remaps fields to C160 Cubed-Sphere, applies orographic and hydrostatic
adjustments to NOAA ETOPO1 topography, vertically interpolates to 90 hybrid sigma-p levels,
projects winds to cubed-sphere covariant components, and saves a ready-to-run initial state.

Usage:
    # 1. Download and ingest latest GFS 0.25° analysis:
    python tools/ingest_analysis.py --source gfs

    # 2. Ingest specific GFS date & cycle:
    python tools/ingest_analysis.py --source gfs --date 20261031 --cycle 00

    # 3. Ingest latest ECMWF IFS open data:
    python tools/ingest_analysis.py --source ecmwf

    # 4. Ingest an already downloaded local GRIB2 file:
    python tools/ingest_analysis.py --file output/my_analysis.grib2 --source gfs
"""

import os
import sys
import time
import argparse
import urllib.request
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.abspath("."))
from src.vertical_coords import generate_hybrid_coefficients

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import numpy as np
import xarray as xr
import cfgrib

# Constants
RD = 287.04
CP = 1004.64
KAPPA = RD / CP
GRAV = 9.80616
P_REF = 101325.0
R_EARTH = 6.371229e6
LAPSE_RATE = 0.0065 # K/m

N_CUBE = 160
HALO = 3
NZ = 90
N_STRIDE = N_CUBE + 2 * HALO
TOTAL_2D = 6 * N_STRIDE * N_STRIDE
TOTAL_3D = NZ * TOTAL_2D

def smooth_c160_topography(h_topo_raw, landmask=None):
    """
    Applies conservative Shapiro smoothing to topography matching the CZ-NM dynamical core.
    Single 2dx Nyquist filter pass + strict ocean clamping (landmask < 0.5 -> 0.0 m) so
    narrow basins stay sharp and open ocean is never lifted above 0 m.
    """
    try:
        import cupy as cp
        from src.gpu_backend import compile_raw_module_file
        defs = (f"-DN_CUBE_CONFIG={N_CUBE}", f"-DNZ_CONFIG={NZ}")
        src_dir = os.path.abspath("src")
        mod_surf = compile_raw_module_file("src/surface_module.cu", include_dirs=(src_dir,), defines=defs)
        mod_grid = compile_raw_module_file("src/grid_halo.cu", include_dirs=(src_dir,), defines=defs)
        smooth_oro_k = mod_surf.get_function("smooth_orography_kernel")
        halo_scalar_3d_k = mod_grid.get_function("halo_scalar_3d_kernel")

        d_h = cp.asarray(h_topo_raw, dtype=cp.float32)
        d_tmp = cp.zeros_like(d_h)
        threads = (16, 16, 1)
        blocks_2d = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6)
        blocks_2d_in = ((N_CUBE + 15) // 16, (N_CUBE + 15) // 16, 6)

        halo_scalar_3d_k(blocks_2d, threads, (d_h, np.int32(1)))
        # 1 gentle Shapiro pass removes 2*dx checkerboard noise without blurring valleys
        smooth_oro_k(blocks_2d_in, threads, (d_h, d_tmp))
        d_h = d_tmp
        if landmask is not None:
            d_lm = cp.asarray(landmask, dtype=cp.float32)
            d_h = cp.where(d_lm > 0.5, d_h, cp.float32(0.0))
        halo_scalar_3d_k(blocks_2d, threads, (d_h, np.int32(1)))

        return cp.asnumpy(d_h)
    except Exception as e:
        print(f"Warning: GPU topography smoothing failed ({e}), using raw topography.")
        return h_topo_raw

def balance_initial_divergence_gpu(ps_np, ua_np, ub_np, A_half_np, B_half_np, n_iter=100, gamma=-1500.0):
    """
    Applies barotropic column mass-divergence balancing to remove initial
    acoustic/external gravity wave shock at t=0, ensuring dps/dt ~ 0.
    """
    try:
        import cupy as cp
        from src.gpu_backend import compile_raw_module, compile_raw_module_file
        print("Balancing initial atmospheric column mass divergence on GPU...")
        defs = (f"-DN_CUBE_CONFIG={N_CUBE}", f"-DNZ_CONFIG={NZ}")
        src_dir = os.path.abspath("src")
        mod_grid = compile_raw_module_file("src/grid_halo.cu", include_dirs=(src_dir,), defines=defs)
        mod_dycore = compile_raw_module_file("src/dycore_hydro.cu", include_dirs=(src_dir,), defines=defs)
        bal_kernel_code = """
        #include "common.cuh"
        extern "C" __global__ void apply_div_balance_step_kernel(
            const float* __restrict__ rhs_ps,
            float* __restrict__ ua,
            float* __restrict__ ub,
            float gamma,
            int nz
        ) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            int j = blockIdx.y * blockDim.y + threadIdx.y;
            int kz = blockIdx.z;
            int k = kz / 6;
            int p = kz % 6;
            if (k >= nz || i >= N_CUBE || j >= N_CUBE || p >= 6) return;
            float d_angle  = (0.5f * PI) / static_cast<float>(N_CUBE);
            float inv_12da = 1.0f / (12.0f * d_angle);
            float d_da = diff4_alpha_3d(rhs_ps, 0, p, i, j, inv_12da);
            float d_db = diff4_beta_3d(rhs_ps,  0, p, i, j, inv_12da);
            int idx3 = idx3D(k, p, i, j);
            ua[idx3] += gamma * d_da;
            ub[idx3] += gamma * d_db;
        }
        """
        mod_bal = compile_raw_module(bal_kernel_code, include_dirs=(src_dir,), defines=defs)

        init_grid_k = mod_grid.get_function("init_grid_kernel")
        halo_scalar_3d_k = mod_grid.get_function("halo_scalar_3d_kernel")
        halo_vector_3d_k = mod_grid.get_function("halo_vector_3d_kernel")
        diag_3d_k = mod_dycore.get_function("hydro3d_diagnostics_kernel")
        cont_sdot_k = mod_dycore.get_function("hydro3d_continuity_sdot_kernel")
        apply_bal_k = mod_bal.get_function("apply_div_balance_step_kernel")

        threads = (16, 16, 1)
        blocks_2d = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6)
        blocks_2d_in = ((N_CUBE + 15) // 16, (N_CUBE + 15) // 16, 6)
        blocks_3d = ((N_STRIDE + 15) // 16, (N_STRIDE + 15) // 16, 6 * NZ)
        blocks_3d_in = ((N_CUBE + 15) // 16, (N_CUBE + 15) // 16, 6 * NZ)

        d_lon = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_lat = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_sqrtG = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_g11_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_g22_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_g12_inv = cp.zeros(TOTAL_2D, dtype=cp.float32)
        init_grid_k(blocks_2d, threads, (d_lon, d_lat, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv))

        d_ps = cp.asarray(ps_np, dtype=cp.float32)
        d_ua = cp.asarray(ua_np, dtype=cp.float32)
        d_ub = cp.asarray(ub_np, dtype=cp.float32)
        d_Ah = cp.asarray(A_half_np, dtype=cp.float32)
        d_Bh = cp.asarray(B_half_np, dtype=cp.float32)

        d_phi = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_flux_a = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_flux_b = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_energy = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_ua_c = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_ub_c = cp.zeros(TOTAL_3D, dtype=cp.float32)
        d_rhs_ps = cp.zeros(TOTAL_2D, dtype=cp.float32)
        d_sdot = cp.zeros(TOTAL_3D, dtype=cp.float32)

        halo_scalar_3d_k(blocks_2d, threads, (d_ps, np.int32(1)))
        halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
        diag_3d_k(blocks_3d, threads, (d_ps, d_ua, d_ub, d_phi, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv, d_flux_a, d_flux_b, d_energy, d_ua_c, d_ub_c, d_Ah, d_Bh))
        cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_Ah, d_Bh))

        raw_rms = float(cp.sqrt(cp.mean(d_rhs_ps**2))) * 36.0
        for _ in range(n_iter):
            halo_scalar_3d_k(blocks_2d, threads, (d_rhs_ps, np.int32(1)))
            apply_bal_k(blocks_3d_in, threads, (d_rhs_ps, d_ua, d_ub, np.float32(gamma), np.int32(NZ)))
            halo_vector_3d_k(blocks_3d, threads, (d_ua, d_ub, np.int32(NZ)))
            diag_3d_k(blocks_3d, threads, (d_ps, d_ua, d_ub, d_phi, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv, d_flux_a, d_flux_b, d_energy, d_ua_c, d_ub_c, d_Ah, d_Bh))
            cont_sdot_k(blocks_2d_in, threads, (d_ps, d_sqrtG, d_flux_a, d_flux_b, d_rhs_ps, d_sdot, d_Ah, d_Bh))

        bal_rms = float(cp.sqrt(cp.mean(d_rhs_ps**2))) * 36.0
        u_diff = cp.asnumpy(cp.sqrt((d_ua - cp.asarray(ua_np))**2 + (d_ub - cp.asarray(ub_np))**2) / 6.371229e6)
        print(f"Column mass balancing complete: initial |dps/dt| RMS {raw_rms:.2f} hPa/h -> {bal_rms:.2f} hPa/h (mean wind adjust: {np.mean(u_diff):.3f} m/s)")
        return cp.asnumpy(d_ua), cp.asnumpy(d_ub)
    except Exception as e:
        print(f"Warning: GPU divergence balancing skipped ({e}).")
        return ua_np, ub_np

def _fetch_gfs_via_idx(base_url, target_file):
    """Downloads only the required GFS GRIB2 records via .idx byte-range HTTP GETs."""
    from concurrent.futures import ThreadPoolExecutor

    idx_url = base_url + ".idx"
    req = urllib.request.Request(idx_url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        idx_lines = resp.read().decode("utf-8", errors="replace").splitlines()

    records = []
    for line in idx_lines:
        parts = line.split(":")
        if len(parts) < 5:
            continue
        try:
            offset = int(parts[1])
        except ValueError:
            continue
        records.append((offset, parts[3].strip(), parts[4].strip()))

    if not records:
        raise RuntimeError(f"Empty or unparseable .idx at {idx_url}")

    iso_levels = {
        f"{l} mb" for l in (
            "1", "2", "3", "5", "7", "10", "20", "30", "50", "70", "100",
            "150", "200", "250", "300", "350", "400", "450", "500", "550",
            "600", "650", "700", "750", "800", "850", "900", "925", "950", "975", "1000",
        )
    }
    iso_vars = {"TMP", "UGRD", "VGRD", "SPFH", "HGT"}
    sfc_vars = {"PRES", "HGT", "TMP", "ICEC", "WEASD"}
    soil_levels = {
        "0-0.1 m below ground",
        "0.1-0.4 m below ground",
        "0.4-1 m below ground",
        "1-2 m below ground",
    }
    soil_vars = {"SOILW", "TSOIL"}

    wanted_ranges = []
    for i, (start, var, lev) in enumerate(records):
        want = (
            (var in iso_vars and lev in iso_levels)
            or (var in sfc_vars and lev == "surface")
            or (var == "TMP" and lev == "2 m above ground")
            or (var in soil_vars and lev in soil_levels)
        )
        if not want:
            continue
        end = records[i + 1][0] - 1 if i + 1 < len(records) else None
        if wanted_ranges and wanted_ranges[-1][1] is not None and wanted_ranges[-1][1] + 1 == start:
            wanted_ranges[-1] = (wanted_ranges[-1][0], end)
        else:
            wanted_ranges.append((start, end))

    if not wanted_ranges:
        raise RuntimeError(f"No matching GFS records found in {idx_url}")

    def _download_chunk(byte_range):
        s, e = byte_range
        rng_hdr = f"bytes={s}-{e}" if e is not None else f"bytes={s}-"
        r = urllib.request.Request(base_url, headers={"User-Agent": "Mozilla/5.0", "Range": rng_hdr})
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.read()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(_download_chunk, wanted_ranges))

    tmp_file = target_file + ".tmp"
    total_bytes = sum(len(c) for c in chunks)
    with open(tmp_file, "wb") as f:
        for c in chunks:
            f.write(c)
    os.replace(tmp_file, target_file)
    t_dl = max(time.perf_counter() - t0, 1e-3)
    print(f"Downloaded GFS analysis via .idx ranges ({total_bytes / 1024 / 1024:.2f} MB in {t_dl:.1f} s, {total_bytes/1024/1024/t_dl:.2f} MB/s)")
    return target_file


def _fetch_gfs_gdex(date_str, cycle_str, target_file, fhour=0):
    """
    Download historical NCEP GFS 0.25 deg GRIB2 from UCAR GDEX d084001 (2015-01-15 -> present, zero-login).
    Tries fast OSDF edge CDN first, then direct data.gdex.ucar.edu HTTPS.
    """
    yyyy = date_str[:4]
    fstr = f"f{int(fhour):03d}"
    rel = f"d084001/{yyyy}/{date_str}/gfs.0p25.{date_str}{cycle_str}.{fstr}.grib2"
    urls = [
        f"https://osdf-director.osg-htc.org/ncar/gdex/{rel}",
        f"https://data.gdex.ucar.edu/{rel}",
    ]
    last_err = None
    for url in urls:
        try:
            print(f"  Fetching UCAR GDEX d084001 ({date_str} {cycle_str}Z {fstr}) -> {url}")
            t0 = time.perf_counter()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            tmp_file = target_file + ".tmp"
            total_bytes = 0
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_file, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    total_bytes += len(chunk)
            if total_bytes < 5 * 1024 * 1024:
                raise RuntimeError(f"GDEX response too small ({total_bytes} bytes)")
            os.replace(tmp_file, target_file)
            t_dl = max(time.perf_counter() - t0, 1e-3)
            print(f"  Downloaded GFS d084001 ({total_bytes / 1024 / 1024:.1f} MB in {t_dl:.1f}s, {total_bytes/1024/1024/t_dl:.1f} MB/s)")
            return target_file
        except Exception as e:
            last_err = e
            print(f"  GDEX mirror failed ({e}); trying next...")
    raise RuntimeError(f"All UCAR GDEX d084001 mirrors failed for {date_str} {cycle_str}Z {fstr}: {last_err}")


def fetch_gfs(date_str, cycle_str, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    target_file = os.path.join(cache_dir, f"gfs_{date_str}_{cycle_str}z.grib2")
    if os.path.exists(target_file) and os.path.getsize(target_file) > 10 * 1024 * 1024:
        print(f"Using cached GFS analysis: {target_file}")
        return target_file

    print(f"Fetching real GFS 0.25° analysis for {date_str} {cycle_str}z...")
    levels = [
        '1', '2', '3', '5', '7', '10', '20', '30', '50', '70', '100',
        '150', '200', '250', '300', '350', '400', '450', '500', '550',
        '600', '650', '700', '750', '800', '850', '900', '925', '950', '975', '1000'
    ]
    lev_params = [f"lev_{l}_mb=on" for l in levels]
    vars_3d = ["var_TMP=on", "var_UGRD=on", "var_VGRD=on", "var_SPFH=on", "var_HGT=on"]
    vars_sfc = ["var_PRES=on", "var_ICEC=on", "var_WEASD=on", "lev_surface=on", "lev_2_m_above_ground=on"]
    vars_soil = [
        "var_SOILW=on", "var_TSOIL=on",
        "lev_0-0.1_m_below_ground=on",
        "lev_0.1-0.4_m_below_ground=on",
        "lev_0.4-1_m_below_ground=on",
        "lev_1-2_m_below_ground=on"
    ]

    params = [
        f"file=gfs.t{cycle_str}z.pgrb2.0p25.f000",
        f"dir=%2Fgfs.{date_str}%2F{cycle_str}%2Fatmos"
    ] + vars_sfc + vars_soil + vars_3d + lev_params

    # Skip live NOMADS for dates older than ~14 days to go straight to AWS S3 / UCAR GDEX
    try:
        age_days = (datetime.now(timezone.utc).date() - datetime.strptime(date_str, "%Y%m%d").date()).days
    except Exception:
        age_days = 0

    if age_days <= 12:
        query_url = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?" + "&".join(params)
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(query_url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            t_dl = max(time.perf_counter() - t0, 1e-3)
            print(f"Downloaded GFS analysis from NOMADS ({len(data) / 1024 / 1024:.2f} MB in {t_dl:.1f} s, {len(data)/1024/1024/t_dl:.2f} MB/s)")
            with open(target_file, "wb") as f:
                f.write(data)
            return target_file
        except Exception as e:
            print(f"  NOMADS filter unavailable ({e}); falling back to NOAA AWS S3 Open Data (.idx byte-range)...")

    s3_base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{date_str}/{cycle_str}/atmos/gfs.t{cycle_str}z.pgrb2.0p25.f000"
    try:
        return _fetch_gfs_via_idx(s3_base, target_file)
    except Exception as s3_err:
        print(f"  AWS S3 byte-range unavailable ({s3_err}); falling back to UCAR GDEX d084001 (2015-present)...")
        try:
            return _fetch_gfs_gdex(date_str, cycle_str, target_file, fhour=0)
        except Exception as gdex_err:
            print(f"  UCAR GDEX failed ({gdex_err}); trying NOMADS /pub/data (.idx byte-range)...")
            nomads_base = f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{date_str}/{cycle_str}/atmos/gfs.t{cycle_str}z.pgrb2.0p25.f000"
            return _fetch_gfs_via_idx(nomads_base, target_file)

def fetch_ecmwf(date_str, cycle_str, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    target_sfc = os.path.join(cache_dir, f"ecmwf_{date_str}_{cycle_str}z_sfc.grib2")
    target_pl  = os.path.join(cache_dir, f"ecmwf_{date_str}_{cycle_str}z_pl.grib2")

    from ecmwf.opendata import Client
    client = Client("azure")
    ec_stream = "oper" if int(cycle_str) in (0, 12) else "scda"
    print(f"Fetching real ECMWF IFS 0.25° open data for {date_str} {cycle_str}z (stream={ec_stream})...")

    if not (os.path.exists(target_sfc) and os.path.getsize(target_sfc) > 100 * 1024):
        print("  Retrieving surface fields (sp, 2t, skt, sd, msl, z, lsm)...")
        client.retrieve(
            date=date_str,
            time=int(cycle_str),
            step=0,
            stream=ec_stream,
            type="fc",
            param=["sp", "2t", "skt", "sd", "msl", "z", "lsm"],
            target=target_sfc
        )

    if not (os.path.exists(target_pl) and os.path.getsize(target_pl) > 5 * 1024 * 1024):
        print("  Retrieving pressure level fields (t, u, v, q, gh)...")
        levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10]
        client.retrieve(
            date=date_str,
            time=int(cycle_str),
            step=0,
            stream=ec_stream,
            type="fc",
            levtype="pl",
            levelist=levels,
            param=["t", "u", "v", "q", "gh"],
            target=target_pl
        )

    return target_sfc, target_pl


def fetch_oisst(date_str, cache_dir):
    """
    Fetches daily 0.25-deg NOAA OISST v2.1 foundation SST (NetCDF, ~1.5 MB) from NCEI.
    Using daily foundation SST (instead of 00Z GFS NSST radiative skin temperature TMP:surface)
    eliminates the -0.5 to -0.9 C cool-skin + nocturnal diurnal skin cold bias in the 3D ocean IC.
    Tries target date and up to 3 preceding days (final first, then preliminary).
    """
    os.makedirs(cache_dir, exist_ok=True)
    dt0 = datetime.strptime(date_str, "%Y%m%d")
    for lag in range(0, 4):
        d_try = dt0 - timedelta(days=lag)
        ds_str = d_try.strftime("%Y%m%d")
        ym_str = d_try.strftime("%Y%m")
        cached = os.path.join(cache_dir, f"oisst_v21_{ds_str}.nc")
        if os.path.exists(cached) and os.path.getsize(cached) > 500 * 1024:
            print(f"Using cached NOAA OISST v2.1 foundation SST: {cached}")
            return cached
        base = f"https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{ym_str}"
        for suffix in ("", "_preliminary"):
            url = f"{base}/oisst-avhrr-v02r01.{ds_str}{suffix}.nc"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                if len(data) > 500 * 1024:
                    tmp = cached + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.replace(tmp, cached)
                    print(f"Downloaded NOAA OISST v2.1 ({ds_str}{suffix}, {len(data)/1024/1024:.2f} MB)")
                    return cached
            except Exception:
                continue
    print("Warning: Could not download NOAA OISST v2.1; falling back to analysis skin temperature over ocean.")
    return None


def sample_oisst_to_cube(oisst_path, lat_deg, lon_deg):
    """Bilinearly samples 0.25-deg NOAA OISST v2.1 (lat -89.875..89.875, lon 0.125..359.875) to C160 with NaN-safe coastal masking."""
    ds_oi = xr.open_dataset(oisst_path)
    try:
        sst_2d = np.asarray(ds_oi["sst"].values[0, 0], dtype=np.float32) # deg C, (720, 1440)
    finally:
        ds_oi.close()

    fi = np.clip((lat_deg - (-89.875)) / 0.25, 0.0, 719.0 - 1e-4)
    fj = ((lon_deg - 0.125) / 0.25) % 1440.0
    i0 = np.floor(fi).astype(np.int32)
    j0 = np.floor(fj).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, 719)
    j1 = (j0 + 1) % 1440
    wy = (fi - i0).astype(np.float32)
    wx = (fj - j0).astype(np.float32)

    valid = np.isfinite(sst_2d).astype(np.float32)
    clean = np.nan_to_num(sst_2d, nan=0.0).astype(np.float32)

    w00 = (1.0 - wx) * (1.0 - wy)
    w10 = wx * (1.0 - wy)
    w01 = (1.0 - wx) * wy
    w11 = wx * wy

    val_s = w00 * clean[i0, j0] + w10 * clean[i0, j1] + w01 * clean[i1, j0] + w11 * clean[i1, j1]
    w_s   = w00 * valid[i0, j0] + w10 * valid[i0, j1] + w01 * valid[i1, j0] + w11 * valid[i1, j1]

    out_k = np.where(w_s > 0.05, (val_s / np.maximum(w_s, 1e-4)) + 273.15, np.nan).astype(np.float32)
    return out_k

def project_winds_to_cube(u_lon, v_lat, lon_rad, lat_rad):
    """
    Analytically projects physical winds (u_lon eastward, v_lat northward)
    onto Cubed-Sphere covariant components (ua, ub) across all 6 panels.
    Exact inverse of reconstruct_wind_kernel.
    """
    n_pts = len(lon_rad)
    d_angle = (0.5 * np.pi) / N_CUBE

    # Panel ID: 0..5
    p_id = np.repeat(np.arange(6), N_STRIDE * N_STRIDE)
    # Local grid indices
    ij = np.tile(np.arange(N_STRIDE * N_STRIDE), 6)
    i_idx = ij % N_STRIDE - HALO
    j_idx = ij // N_STRIDE - HALO

    alpha = -0.25 * np.pi + (i_idx + 0.5) * d_angle
    beta  = -0.25 * np.pi + (j_idx + 0.5) * d_angle

    X = np.tan(alpha)
    Y = np.tan(beta)
    r2 = 1.0 + X**2 + Y**2
    r = np.sqrt(r2)
    inv_r = 1.0 / r

    # Unit sphere coordinates
    cx = np.zeros(n_pts, dtype=np.float32)
    cy = np.zeros(n_pts, dtype=np.float32)
    cz = np.zeros(n_pts, dtype=np.float32)

    for p in range(6):
        m = (p_id == p)
        if p == 0:
            cx[m] = inv_r[m];        cy[m] = X[m] * inv_r[m]; cz[m] = Y[m] * inv_r[m]
        elif p == 1:
            cx[m] = -X[m] * inv_r[m]; cy[m] = inv_r[m];        cz[m] = Y[m] * inv_r[m]
        elif p == 2:
            cx[m] = -inv_r[m];       cy[m] = -X[m] * inv_r[m]; cz[m] = Y[m] * inv_r[m]
        elif p == 3:
            cx[m] = X[m] * inv_r[m]; cy[m] = -inv_r[m];       cz[m] = Y[m] * inv_r[m]
        elif p == 4:
            cx[m] = -Y[m] * inv_r[m]; cy[m] = X[m] * inv_r[m]; cz[m] = inv_r[m]
        elif p == 5:
            cx[m] = Y[m] * inv_r[m];  cy[m] = X[m] * inv_r[m]; cz[m] = -inv_r[m]

    # Physical 3D Cartesian velocity (vx, vy, vz) in m/s
    sin_lam = np.sin(lon_rad)
    cos_lam = np.cos(lon_rad)
    sin_phi = np.sin(lat_rad)
    cos_phi = np.cos(lat_rad)

    vx = -u_lon * sin_lam - v_lat * sin_phi * cos_lam
    vy =  u_lon * cos_lam - v_lat * sin_phi * sin_lam
    vz =  v_lat * cos_phi

    dcx = vx / R_EARTH
    dcy = vy / R_EARTH
    dcz = vz / R_EARTH

    dX = np.zeros(n_pts, dtype=np.float32)
    dY = np.zeros(n_pts, dtype=np.float32)

    for p in range(6):
        m = (p_id == p)
        if p == 0:
            dX[m] = (dcy[m] - X[m] * dcx[m]) / cx[m]
            dY[m] = (dcz[m] - Y[m] * dcx[m]) / cx[m]
        elif p == 1:
            dX[m] = (-dcx[m] - X[m] * dcy[m]) / cy[m]
            dY[m] = ( dcz[m] - Y[m] * dcy[m]) / cy[m]
        elif p == 2:
            dX[m] = (dcy[m] - X[m] * dcx[m]) / cx[m]
            dY[m] = (-dcz[m] - Y[m] * dcx[m]) / cx[m]
        elif p == 3:
            dX[m] = (-dcx[m] - X[m] * dcy[m]) / cy[m]
            dY[m] = (-dcz[m] - Y[m] * dcy[m]) / cy[m]
        elif p == 4:
            dX[m] = ( dcy[m] - X[m] * dcz[m]) / cz[m]
            dY[m] = (-dcx[m] - Y[m] * dcz[m]) / cz[m]
        elif p == 5:
            dX[m] = (-dcy[m] - X[m] * dcz[m]) / cz[m]
            dY[m] = (-dcx[m] - Y[m] * dcz[m]) / cz[m]

    # Contravariant components
    u_cnt = (np.cos(alpha)**2) * dX
    v_cnt = (np.cos(beta)**2) * dY

    # Analytical metric tensor
    ox = 1.0 + X**2
    oy = 1.0 + Y**2
    R2 = R_EARTH * R_EARTH
    r4 = r2 * r2
    g11 = (R2 * (ox**2) * oy) / r4
    g22 = (R2 * ox * (oy**2)) / r4
    g12 = -(R2 * ox * oy * X * Y) / r4

    # Covariant components via metric tensor
    ua = (g11 * u_cnt + g12 * v_cnt).astype(np.float32)
    ub = (g12 * u_cnt + g22 * v_cnt).astype(np.float32)
    return ua, ub

def main():
    global N_CUBE, N_STRIDE, TOTAL_2D, TOTAL_3D
    parser = argparse.ArgumentParser(description="CZ-NM Real Atmospheric Analysis Ingestion Pipeline")
    parser.add_argument("--ncube", "--n_cube", type=int, default=160, help="Target cubed-sphere panel resolution (default: 160; 256 for 39km NWP)")
    parser.add_argument("--source", type=str, default="gfs", choices=["gfs", "ecmwf"], help="Analysis data provider")
    parser.add_argument("--date", type=str, default=None, help="Analysis date (YYYYMMDD). Default: today UTC")
    parser.add_argument("--cycle", type=str, default="00", choices=["00", "06", "12", "18"], help="Model cycle run")
    parser.add_argument("--file", type=str, default=None, help="Path to local GRIB2 file to ingest directly")
    parser.add_argument("--cache_dir", type=str, default="output/analysis_cache", help="Cache directory")
    parser.add_argument("--out", type=str, default=None, help="Target initial state NPZ (default: output/initial_analysis.npz for C160, output/initial_analysis_c{ncube}.npz otherwise)")
    parser.add_argument("--no_oisst", action="store_true", help="Disable NOAA OISST v2.1 foundation SST replacement over open ocean")
    parser.add_argument("--no_ocean_analysis", action="store_true", help="Skip automatic 3D subsurface ocean analysis ingestion (NOAA CDAS / WOA23 monthly)")
    parser.add_argument("--vert_profile", "--vert-profile", type=str, default=None, choices=["default", "s2s"], help="Hybrid vertical level profile (default: auto -> 's2s' for C160, 'default' for C256/C320+)")
    args = parser.parse_args()

    N_CUBE   = int(args.ncube)
    if args.vert_profile is None:
        args.vert_profile = "s2s" if N_CUBE <= 160 else "default"
    N_STRIDE = N_CUBE + 2 * HALO
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE
    TOTAL_3D = NZ * TOTAL_2D
    if args.out is None:
        args.out = "output/initial_analysis.npz" if N_CUBE == 160 else f"output/initial_analysis_c{N_CUBE}.npz"

    date_str = args.date or datetime.now(timezone.utc).strftime("%Y%m%d")
    cycle_str = args.cycle

    print("================================================================================")
    print(f"     CZ-NM OPERATIONAL ANALYSIS INGESTION PIPELINE ({args.source.upper()})")
    print("================================================================================")
    print(f"Source: {args.source.upper()} | Date: {date_str} | Cycle: {cycle_str}z")
    print(f"Target: C{N_CUBE} Cubed-Sphere (6x{N_STRIDE}x{N_STRIDE}, {6*N_CUBE*N_CUBE:,} columns, {NZ} Hybrid levels)")

    # 1. Download or locate files
    if args.file:
        grib_file = args.file
        print(f"Using specified local GRIB file: {grib_file}")
    elif args.source == "gfs":
        grib_file = fetch_gfs(date_str, cycle_str, args.cache_dir)
    elif args.source == "ecmwf":
        sfc_file, pl_file = fetch_ecmwf(date_str, cycle_str, args.cache_dir)

    # 2. Load Geometry and Surface Topography
    grid_file = f"grid_c{N_CUBE}.bin"
    surf_file = f"output/surface_c{N_CUBE}.npz"
    print(f"\nLoading CZ-NM C{N_CUBE} grid geometry ({grid_file}) and ETOPO1 surface topography ({surf_file})...")
    grid = np.fromfile(grid_file, dtype=np.float32)
    lon_rad = grid[0 : TOTAL_2D]
    lat_rad = grid[TOTAL_2D : 2 * TOTAL_2D]

    surf_data = np.load(surf_file)
    h_topo_raw = surf_data["h_topo"].reshape(-1)
    landmask   = surf_data["landmask"].reshape(-1)
    z0         = surf_data["z0"].reshape(-1)
    albedo     = surf_data["albedo"].reshape(-1)
    soil_type  = surf_data["soil_type"].reshape(-1) if "soil_type" in surf_data else np.full(TOTAL_2D, 6, dtype=np.int32)

    print("Harmonizing topography: 1-pass 2dx Nyquist filter + strict ocean clamping (0 m sea)...")
    h_topo_cznm = smooth_c160_topography(h_topo_raw, landmask=landmask)

    lon_deg = (np.degrees(lon_rad) + 360.0) % 360.0
    lat_deg = np.degrees(lat_rad)

    def make_bilinear_sampler(grid_type="gfs"):
        fi = np.clip((90.0 - lat_deg) / 0.25, 0.0, 720.0 - 1e-4)
        if grid_type == "ecmwf":
            # ECMWF 0.25° grid: lon is [-180.0, 179.75] -> index 0 is -180.0°, index 720 is 0.0°
            fj = (((lon_deg + 180.0) % 360.0) / 0.25) % 1440.0
        else:
            # GFS 0.25° grid: lon is [0.0, 359.75] -> index 0 is 0.0°, index 1439 is 359.75°
            fj = (lon_deg / 0.25) % 1440.0

        i0 = np.floor(fi).astype(np.int32)
        j0 = np.floor(fj).astype(np.int32)
        i1 = np.clip(i0 + 1, 0, 720)
        j1 = (j0 + 1) % 1440

        wy = (fi - i0).astype(np.float32)
        wx = (fj - j0).astype(np.float32)

        def sampler(field_2d):
            return (
                (1.0 - wx) * (1.0 - wy) * field_2d[i0, j0]
                + wx * (1.0 - wy) * field_2d[i0, j1]
                + (1.0 - wx) * wy * field_2d[i1, j0]
                + wx * wy * field_2d[i1, j1]
            ).astype(np.float32)

        return sampler

    # 3. Read & Remap GRIB2 Fields
    print("Reading GRIB2 analysis datasets via cfgrib...")
    if args.source == "gfs" or (args.file and args.source != "ecmwf"):
        datasets = cfgrib.open_datasets(grib_file, backend_kwargs={"indexpath": ""})
        sample_bilinear_2d = make_bilinear_sampler("gfs")

        # Merge across split cfgrib groups (full UCAR GDEX d084001 files split surface, 2m, soil, and q/r into multiple datasets!)
        sfc_vars_map = {}
        ds_2m = None
        ds_soil = None
        pl_tuv = None
        pl_q = None
        pl_r = None
        for ds in datasets:
            if "isobaricInhPa" in ds.coords and ds["isobaricInhPa"].ndim >= 1:
                nlev = int(ds["isobaricInhPa"].size)
                if all(k in ds for k in ("t", "u", "v")):
                    if pl_tuv is None or nlev > int(pl_tuv["isobaricInhPa"].size):
                        pl_tuv = ds
                if "q" in ds and (pl_q is None or nlev > int(pl_q["isobaricInhPa"].size)):
                    pl_q = ds
                if "r" in ds and (pl_r is None or nlev > int(pl_r["isobaricInhPa"].size)):
                    pl_r = ds
            if "surface" in ds.coords:
                for k in ("sp", "orog", "t", "siconc", "sdwe"):
                    if k in ds and k not in sfc_vars_map:
                        sfc_vars_map[k] = ds[k].values
            if "heightAboveGround" in ds.coords and "t2m" in ds:
                ds_2m = ds
            if "depthBelowLandLayer" in ds.coords and ("soilw" in ds or "st" in ds):
                if ds_soil is None or ("soilw" in ds and "st" in ds):
                    ds_soil = ds

        if pl_tuv is None:
            raise RuntimeError(f"Could not find isobaric t/u/v dataset in {grib_file}")

        # Check local test soil cache if not directly in main GRIB
        if ds_soil is None and os.path.exists("output/test_gfs_soil.grib2"):
            try:
                ds_soil = cfgrib.open_datasets("output/test_gfs_soil.grib2", backend_kwargs={"indexpath": ""})[0]
            except Exception:
                pass

        smoist_gfs = None
        tsoil_gfs = None
        if ds_soil is not None:
            smoist_gfs = np.zeros((4, TOTAL_2D), dtype=np.float32)
            tsoil_gfs  = np.zeros((4, TOTAL_2D), dtype=np.float32)
            order_soil = np.argsort(ds_soil.depthBelowLandLayer.values)
            for m_k, k_idx in enumerate(order_soil[:4]):
                if "soilw" in ds_soil:
                    soil_raw = ds_soil.soilw.values[k_idx]
                    val_clean = np.nan_to_num(soil_raw, nan=0.0).astype(np.float32)
                    mask_valid = (~np.isnan(soil_raw)).astype(np.float32)
                    sampled_v = sample_bilinear_2d(val_clean)
                    sampled_w = sample_bilinear_2d(mask_valid)
                    sm_k = np.where(sampled_w > 0.05, sampled_v / np.maximum(sampled_w, 1e-4), 0.28)
                    smoist_gfs[m_k] = np.nan_to_num(sm_k, nan=0.28)
                if "st" in ds_soil:
                    t_raw = ds_soil.st.values[k_idx]
                    t_clean = np.nan_to_num(t_raw, nan=0.0).astype(np.float32)
                    mask_valid = (~np.isnan(t_raw)).astype(np.float32)
                    sampled_v = sample_bilinear_2d(t_clean)
                    sampled_w = sample_bilinear_2d(mask_valid)
                    t_k = np.where(sampled_w > 0.05, sampled_v / np.maximum(sampled_w, 1e-4), 280.0)
                    tsoil_gfs[m_k] = np.nan_to_num(t_k, nan=280.0)

        # Surface variables
        sp_model = np.exp(sample_bilinear_2d(np.log(np.maximum(sfc_vars_map["sp"].astype(np.float64), 10000.0)))).astype(np.float32)
        orog_model = sample_bilinear_2d(sfc_vars_map["orog"]) if "orog" in sfc_vars_map else np.zeros_like(sp_model)
        t_skin = sample_bilinear_2d(sfc_vars_map["t"]) if "t" in sfc_vars_map else sample_bilinear_2d(ds_2m.t2m.values)
        t_2m = sample_bilinear_2d(ds_2m.t2m.values) if ds_2m is not None and "t2m" in ds_2m else t_skin
        if "siconc" in sfc_vars_map:
            ice_raw = sfc_vars_map["siconc"]
            ice_clean = np.nan_to_num(ice_raw, nan=0.0).astype(np.float32)
            ice_valid = (~np.isnan(ice_raw)).astype(np.float32)
            iv_v = sample_bilinear_2d(ice_clean)
            iv_w = sample_bilinear_2d(ice_valid)
            ice_cov = np.where(iv_w > 0.05, iv_v / np.maximum(iv_w, 1e-4), 0.0).astype(np.float32)
        else:
            ice_cov = surf_data["ice_fraction"].reshape(-1)
        if "sdwe" in sfc_vars_map:
            sdwe_raw = sfc_vars_map["sdwe"]
            sdwe_clean = np.nan_to_num(sdwe_raw, nan=0.0).astype(np.float32)
            sdwe_valid = (~np.isnan(sdwe_raw)).astype(np.float32)
            sw_v = sample_bilinear_2d(sdwe_clean)
            sw_w = sample_bilinear_2d(sdwe_valid)
            swe = np.where(sw_w > 0.05, sw_v / np.maximum(sw_w, 1e-4), 0.0).astype(np.float32)
        else:
            swe = np.zeros_like(sp_model)

        # Isobaric levels (supports both direct SPFH 'q' and pre-2019 GFS 'r' RH -> q conversion!)
        plev_hpa = pl_tuv.isobaricInhPa.values
        order = np.argsort(-plev_hpa)
        plev_hpa = plev_hpa[order]
        n_iso = len(plev_hpa)
        print(f"Found {n_iso} isobaric levels: {plev_hpa.min():.0f} hPa to {plev_hpa.max():.0f} hPa")

        q_lev_map = {round(float(p), 2): idx for idx, p in enumerate(pl_q.isobaricInhPa.values)} if pl_q is not None else {}
        r_lev_map = {round(float(p), 2): idx for idx, p in enumerate(pl_r.isobaricInhPa.values)} if pl_r is not None else {}

        t_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        u_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        v_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        q_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)

        for m_idx, lev_idx in enumerate(order):
            p_h = float(plev_hpa[m_idx])
            p_key = round(p_h, 2)
            tk = sample_bilinear_2d(pl_tuv.t.values[lev_idx])
            t_iso[m_idx] = tk
            u_iso[m_idx] = sample_bilinear_2d(pl_tuv.u.values[lev_idx])
            v_iso[m_idx] = sample_bilinear_2d(pl_tuv.v.values[lev_idx])
            if p_key in q_lev_map:
                q_iso[m_idx] = np.clip(sample_bilinear_2d(pl_q.q.values[q_lev_map[p_key]]), 1e-7, 0.05)
            elif p_key in r_lev_map:
                rh = np.clip(sample_bilinear_2d(pl_r.r.values[r_lev_map[p_key]]), 0.0, 105.0) * 0.01
                es = 611.2 * np.exp(17.67 * (tk - 273.15) / np.maximum(tk - 29.65, 1.0))
                e_pa = np.minimum(rh * es, 0.5 * p_h * 100.0)
                q_iso[m_idx] = np.clip(0.622 * e_pa / np.maximum(p_h * 100.0 - 0.378 * e_pa, 1.0), 1e-7, 0.05)
            else:
                q_iso[m_idx] = 3.0e-6  # Dry stratosphere above top moisture level

    elif args.source == "ecmwf":
        datasets_sfc = cfgrib.open_datasets(sfc_file, backend_kwargs={"indexpath": ""})
        ds_surf, ds_2m = None, None
        for ds in datasets_sfc:
            if "surface" in ds.coords:
                ds_surf = ds
            elif "heightAboveGround" in ds.coords:
                ds_2m = ds

        ds_pl = xr.open_dataset(pl_file, engine="cfgrib", backend_kwargs={"indexpath": ""})
        sample_bilinear_2d = make_bilinear_sampler("ecmwf")

        sp_model = np.exp(sample_bilinear_2d(np.log(np.maximum(ds_surf.sp.values.astype(np.float64), 10000.0)))).astype(np.float32)
        orog_model = sample_bilinear_2d((ds_surf.z.values / GRAV).astype(np.float32))
        t_skin = sample_bilinear_2d(ds_surf.skt.values) if "skt" in ds_surf else sample_bilinear_2d(ds_2m.t2m.values)
        t_2m = sample_bilinear_2d(ds_2m.t2m.values) if ds_2m is not None else t_skin
        swe = sample_bilinear_2d(ds_surf.sd.values * 1000.0) if "sd" in ds_surf else np.zeros_like(sp_model)
        # ECMWF Open Data free tier does not distribute sea ice concentration; use high-res climatological sea ice
        ice_cov = surf_data["ice_fraction"].reshape(-1)

        plev_hpa = ds_pl.isobaricInhPa.values
        order = np.argsort(-plev_hpa)
        plev_hpa = plev_hpa[order]
        n_iso = len(plev_hpa)
        print(f"Found {n_iso} ECMWF isobaric levels: {plev_hpa.min():.0f} hPa to {plev_hpa.max():.0f} hPa")

        t_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        u_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        v_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)
        q_iso  = np.zeros((n_iso, TOTAL_2D), dtype=np.float32)

        for m_idx, lev_idx in enumerate(order):
            t_iso[m_idx] = sample_bilinear_2d(ds_pl.t.values[lev_idx])
            u_iso[m_idx] = sample_bilinear_2d(ds_pl.u.values[lev_idx])
            v_iso[m_idx] = sample_bilinear_2d(ds_pl.v.values[lev_idx])
            q_iso[m_idx] = sample_bilinear_2d(ds_pl.q.values[lev_idx])

    # 4. Topographic & Hydrostatic Surface Pressure Adjustment
    print("Performing hydrostatic surface pressure and skin temperature adjustments to ETOPO1...")
    delta_h = h_topo_cznm - orog_model
    # Hypsometric reduction applied EVERYWHERE delta_h != 0 (including coastal ocean/lake cells
    # where Shapiro smoothing smeared nearby mountains into h_topo_cznm, preventing 1060+ hPa Day-0 artifacts!)
    t_mean = np.maximum(t_2m - 0.5 * LAPSE_RATE * delta_h, 220.0)
    ps_adj = np.where(
        np.abs(delta_h) > 0.1,
        sp_model * np.exp(- (GRAV * delta_h) / (RD * t_mean)),
        sp_model
    ).astype(np.float32)

    ps_adj = np.clip(ps_adj, 48000.0, 108000.0)

    # Adjust skin temperature with lapse rate on land
    tsurf_adj = np.where(
        landmask > 0.5,
        t_skin - LAPSE_RATE * delta_h,
        t_skin
    ).astype(np.float32)

    # Replace 00Z radiative skin temperature over open ocean with daily NOAA OISST v2.1 foundation SST
    # (eliminates GFS NSST cool-skin + nocturnal diurnal skin cold bias of -0.5..-0.9 C at t=0)
    if not args.no_oisst:
        oisst_file = fetch_oisst(date_str, args.cache_dir)
        if oisst_file is not None:
            try:
                oisst_k = sample_oisst_to_cube(oisst_file, lat_deg, lon_deg)
                ice_safe = np.nan_to_num(np.clip(ice_cov, 0.0, 1.0), nan=0.0)
                ocn_use_oi = (landmask == 0.0) & (ice_safe <= 0.15) & np.isfinite(oisst_k)
                n_oi = int(np.sum(ocn_use_oi))
                if n_oi > 0:
                    mean_corr = float(np.mean(oisst_k[ocn_use_oi] - tsurf_adj[ocn_use_oi]))
                    tsurf_adj = np.where(ocn_use_oi, oisst_k, tsurf_adj).astype(np.float32)
                    print(f"Applied NOAA OISST v2.1 foundation SST over {n_oi:,} open-ocean cells (mean OISST - {args.source.upper()}_skin = {mean_corr:+.3f} C)")
            except Exception as oi_err:
                print(f"Warning: Failed applying OISST foundation SST ({oi_err}); keeping {args.source.upper()} skin temp.")

    # Physical clamping:
    # Open ocean (ice_cov <= 0.05) >= 271.35 K; preserve cold sea-ice skin temps from analysis!
    is_open_ocean = (landmask == 0.0) & (ice_cov <= 0.05)
    is_sea_ice    = (landmask == 0.0) & (ice_cov > 0.05)
    tsurf_adj = np.where(is_open_ocean, np.maximum(tsurf_adj, 271.35), tsurf_adj)
    tsurf_adj = np.where(is_sea_ice, np.clip(tsurf_adj, 215.0, 273.15), tsurf_adj)
    # Glaciers/ice sheets <= 273.15 K
    tsurf_adj = np.where(landmask == 2.0, np.minimum(tsurf_adj, 273.15), tsurf_adj)

    # 5. Vertical Interpolation to 90 Hybrid Levels
    print(f"Vertically interpolating atmospheric column to {NZ} Hybrid sigma-p levels (profile={args.vert_profile}, ln p)...")
    A_half, B_half = generate_hybrid_coefficients(NZ, p_top=100.0, p0=101325.0, p_trans=8000.0, profile=args.vert_profile)

    p_iso_pa = plev_hpa * 100.0 # Pa, descending order
    ln_p_iso = np.log(p_iso_pa)

    theta_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    qv_3d    = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    qc_3d    = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    u_lon_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    v_lat_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)

    # Mid-layer pressures shape (NZ, TOTAL_2D)
    delta_A = A_half[1:] - A_half[:-1]
    delta_B = B_half[1:] - B_half[:-1]
    p_half_top = A_half[:-1, None] + B_half[:-1, None] * ps_adj[None, :]
    p_half_bot = A_half[1:, None]  + B_half[1:, None]  * ps_adj[None, :]
    p_mid_3d   = 0.5 * (p_half_top + p_half_bot)
    ln_pmid_3d = np.log(p_mid_3d)

    # Vectorized vertical interpolation for each hybrid level
    t_2m_adj = np.where(landmask > 0.5, t_2m - LAPSE_RATE * delta_h, t_2m).astype(np.float32)
    ln_ps_adj = np.log(np.maximum(ps_adj, 10000.0))

    for k in range(NZ):
        ln_p_k = ln_pmid_3d[k] # (TOTAL_2D,)

        # Find bracket in isobaric levels (ln_p_iso is descending: e.g. ln(100000) down to ln(100))
        # np.searchsorted on reversed array
        idx_above = np.searchsorted(-ln_p_iso, -ln_p_k) - 1
        idx_above = np.clip(idx_above, 0, n_iso - 2)
        idx_below = idx_above + 1

        p0_val = ln_p_iso[idx_above]
        p1_val = ln_p_iso[idx_below]
        dp_iso = p1_val - p0_val
        w = np.clip((ln_p_k - p0_val) / np.where(np.abs(dp_iso) > 1e-6, dp_iso, 1.0), 0.0, 1.0)

        # Interpolate variables using 1D column index
        col_idx = np.arange(TOTAL_2D)
        t_k = (1.0 - w) * t_iso[idx_above, col_idx] + w * t_iso[idx_below, col_idx]
        u_k = (1.0 - w) * u_iso[idx_above, col_idx] + w * u_iso[idx_below, col_idx]
        v_k = (1.0 - w) * v_iso[idx_above, col_idx] + w * v_iso[idx_below, col_idx]
        q_k = np.maximum((1.0 - w) * q_iso[idx_above, col_idx] + w * q_iso[idx_below, col_idx], 1e-7)

        # Boundary-layer t_2m anchoring & upper-stratopause lapse (eliminates isothermal BL
        # cold bias over oceanic highs, underground warm bias over Tibet/Antarctica, & ECMWF lid shock)
        p_k = p_mid_3d[k]
        below_1000 = p_k > p_iso_pa[0]
        if np.any(below_1000):
            f_bl = np.clip((ln_p_k - ln_p_iso[0]) / np.maximum(ln_ps_adj - ln_p_iso[0], 1e-4), 0.0, 1.0)
            t_bl = (1.0 - f_bl) * t_iso[0] + f_bl * t_2m_adj
            t_k = np.where(below_1000, t_bl, t_k)

        dp_above_sfc = ps_adj - p_k
        elev_bl = (ps_adj < 95000.0) & (dp_above_sfc >= 0.0) & (dp_above_sfc < 4000.0)
        if np.any(elev_bl):
            w_sfc = np.clip(1.0 - dp_above_sfc / 4000.0, 0.0, 1.0)
            z_agl = (RD * np.maximum(t_2m_adj, 200.0) / GRAV) * np.maximum(ln_ps_adj - ln_p_k, 0.0)
            t_sfc_prof = t_2m_adj - LAPSE_RATE * z_agl
            t_k = np.where(elev_bl, (1.0 - w_sfc) * t_k + w_sfc * t_sfc_prof, t_k)

        above_top = (p_k < p_iso_pa[-1]) & (p_iso_pa[-1] > 500.0)
        if np.any(above_top):
            t_strat = np.minimum(t_iso[-1] + 18.0 * np.maximum(ln_p_iso[-1] - ln_p_k, 0.0), 275.0)
            t_k = np.where(above_top, t_strat, t_k)

        # Potential temperature
        exn_k = (p_mid_3d[k] / P_REF) ** KAPPA
        theta_3d[k] = (t_k / exn_k).astype(np.float32)
        qv_3d[k]    = q_k.astype(np.float32)
        u_lon_3d[k] = u_k.astype(np.float32)
        v_lat_3d[k] = v_k.astype(np.float32)

    # 6. Project Winds from (u_lon, v_lat) to Cubed-Sphere Covariant Components (ua, ub)
    print("Projecting physical horizontal winds to Cubed-Sphere covariant components (ua, ub)...")
    ua_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)
    ub_3d = np.zeros((NZ, TOTAL_2D), dtype=np.float32)

    for k in range(NZ):
        ua_k, ub_k = project_winds_to_cube(
            u_lon_3d[k], v_lat_3d[k], lon_rad, lat_rad
        )
        ua_3d[k] = ua_k
        ub_3d[k] = ub_k

    # 6b. Apply barotropic column mass divergence balancing to eliminate initial acoustic/gravity shock
    gamma_bal = -1200.0 * ((160.0 / float(N_CUBE)) ** 2)
    ua_3d, ub_3d = balance_initial_divergence_gpu(ps_adj, ua_3d, ub_3d, A_half, B_half, n_iter=60, gamma=gamma_bal)

    # 7. Multi-layer Soil Initialization from Analysis
    print("Initializing 4-layer soil moisture, soil temperature, and snowpack...")
    tsoil = np.zeros((4, TOTAL_2D), dtype=np.float32)
    smoist_base = surf_data["smoist"].reshape(4, TOTAL_2D)
    smoist = np.zeros((4, TOTAL_2D), dtype=np.float32)

    is_ice_or_water = (landmask == 0.0) | (landmask == 2.0) | (soil_type == 16)
    ice_fraction = np.where(landmask == 0.0, np.nan_to_num(np.clip(ice_cov, 0.0, 1.0), nan=0.0), 0.0).astype(np.float32)

    # Skutečná teplota oceánu (SST) z GFS pro vrstvy tsoil[1..3] a teplota ledu pro tsoil[0]
    t_ocean_init = np.where(ice_fraction > 0.15, 271.35, np.maximum(tsurf_adj, 271.35)).astype(np.float32)
    t_ice_init   = np.where(ice_fraction > 0.005, np.minimum(tsurf_adj, 273.15), t_ocean_init).astype(np.float32)

    if 'smoist_gfs' in locals() and smoist_gfs is not None:
        print("Applying ingested real operational multi-layer soil moisture & temperature...")
        for k in range(4):
            smoist[k] = np.where(is_ice_or_water, 0.0, np.clip(smoist_gfs[k], 0.02, 0.45))
            if 'tsoil_gfs' in locals() and tsoil_gfs is not None:
                delta_t = -LAPSE_RATE * delta_h
                t_land_k = np.clip(tsoil_gfs[k] + delta_t, 180.0, 335.0)
                tsoil[k] = np.where(landmask > 0.5, t_land_k, t_ice_init if k == 0 else t_ocean_init)
            else:
                tsoil[k] = np.where(landmask > 0.5, tsurf_adj, t_ice_init if k == 0 else t_ocean_init)
    else:
        print("Using climatological continuous multi-layer soil moisture & surface skin temperature...")
        for k in range(4):
            tsoil[k]  = np.where(landmask > 0.5, tsurf_adj, t_ice_init if k == 0 else t_ocean_init)
            smoist[k] = np.where(is_ice_or_water, 0.0, np.clip(smoist_base[k], 0.02, 0.45))

    snow_water = np.where(landmask > 0.5, np.nan_to_num(np.maximum(swe, 0.0), nan=0.0), 0.0).astype(np.float32)
    ice_fraction = np.where(landmask == 0.0, np.nan_to_num(np.clip(ice_cov, 0.0, 1.0), nan=0.0), 0.0).astype(np.float32)

    # Surface geopotential
    phis = (GRAV * h_topo_cznm).astype(np.float32)

    # 8. Save State Archive
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(
        args.out,
        ps=ps_adj,
        phis=phis,
        tsurf=tsurf_adj,
        tsoil=tsoil,
        smoist=smoist,
        soil_type=soil_type,
        snow_water=snow_water,
        ice_fraction=ice_fraction,
        theta=theta_3d,
        qv=qv_3d,
        qc=qc_3d,
        ua=ua_3d,
        ub=ub_3d,
        date_str=date_str,
        cycle_str=cycle_str,
        source=args.source,
        vert_profile=args.vert_profile,
        A_half=A_half,
        B_half=B_half
    )

    print("\n================================================================================")
    print(f"Successfully ingested real operational {args.source.upper()} analysis!")
    print(f"Output saved to: {args.out}")
    print(f"Surface pressure: {ps_adj.min()/100.0:.1f} .. {ps_adj.max()/100.0:.1f} hPa (mean={ps_adj.mean()/100.0:.1f} hPa)")
    print(f"Skin temperature: {tsurf_adj.min():.1f} .. {tsurf_adj.max():.1f} K")
    print(f"Snow water (SWE): max={snow_water.max():.1f} mm")
    print(f"Sea ice fraction: max={ice_fraction.max():.2f}")
    _p_ref = 0.5 * ((A_half[:-1] + A_half[1:]) + (B_half[:-1] + B_half[1:]) * 101325.0)
    _k850 = int(np.argmin(np.abs(_p_ref - 85000.0)))
    _k200 = int(np.argmin(np.abs(_p_ref - 20000.0)))
    print(f"Wind speed (~850 hPa, k={_k850}): max={np.hypot(u_lon_3d[_k850], v_lat_3d[_k850]).max():.1f} m/s")
    print(f"Wind speed (~200 hPa, k={_k200}): max={np.hypot(u_lon_3d[_k200], v_lat_3d[_k200]).max():.1f} m/s")
    print("================================================================================")

    if not args.no_ocean_analysis:
        try:
            from tools.ingest_ocean_analysis import ingest_ocean_analysis
            ingest_ocean_analysis(
                n_cube=N_CUBE,
                source="auto",
                date_str=date_str,
                cycle_str=cycle_str,
                cache_dir=args.cache_dir,
            )
        except Exception as e:
            print(f"[Ocean Analysis] Warning: 3D subsurface ocean ingestion skipped ({e}); WOA23 climatology + SST blend remains active.")

if __name__ == "__main__":
    main()
