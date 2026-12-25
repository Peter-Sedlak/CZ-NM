"""
tools/build_aerosol_clim.py - CAMS T0 Ingestion & 12-Month S2S Aerosol Climatology Builder
Constructs 3D monthly aerosol optical depth fields (550 nm) for 5 primary species:
  1. Mineral Dust (DUST) - Coarse mode, absorbing in UV & silicate resonance in 8-12 um LW window.
  2. Sea Salt (SEASALT) - Marine boundary layer, wind-driven scattering aerosol.
  3. Sulfate (SO4) - Submicron anthropogenic pollution & stratospheric background (Junge layer).
  4. Black Carbon (BC) - Strongly absorbing soot from fossil fuel and biomass burning.
  5. Organic Carbon (OC) - Primary & secondary organic carbon from biomass & biogenic VOCs.

Ingestion modes:
  a) Real T0 Initialization: Ingests CAMS analysis NetCDF via --clim_file or CDS API (cdsapi)
     for the simulation start date (duaod550, ssaod550, suaod550, bcaod550, omaod550).
  b) 12-Month Emission Climatology: Generates and stores 12 monthly 2D baseline source fields
     into output/aerosol_monthly_c160.npz for sub-seasonal to seasonal (S2S) calendar blending.

Vertical Coordinate:
  - Maps species onto the CZ-NM L90 hybrid sigma-pressure coordinate levels down to surface,
    strictly conserving total column aerosol optical depth (AOD).

Outputs:
  - output/aerosol_c160.npz: (NZ=90, TOTAL_2D=165336) 3D extinction optical depth fields at T0.
  - output/aerosol_monthly_c160.npz: (12, TOTAL_2D) 2D monthly baseline emission sources.
  - output/aerosol_verification.png: Global verification maps and vertical transects.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Cubed-Sphere Geometry Constants
N_CUBE = 160
HALO = 3
N_STRIDE = N_CUBE + 2 * HALO
TOTAL_2D = 6 * N_STRIDE * N_STRIDE
NZ = 90

# Add repo root to import path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.vertical_coords import generate_hybrid_coefficients


def smooth_box_2d(arr, radius=2):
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


def gaussian_plume(lon_grid, lat_grid, lon_c, lat_c, sig_lon, sig_lat, amp):
    """Computes a 2D spherical-aware Gaussian source plume."""
    dlon = (lon_grid - lon_c + 180.0) % 360.0 - 180.0
    dlat = lat_grid - lat_c
    cos_lat = np.cos(np.radians(lat_c))
    arg = ((dlon * cos_lat) / sig_lon) ** 2 + (dlat / sig_lat) ** 2
    return amp * np.exp(-0.5 * arg)


def interpolate_regular_to_c160(src_lons, src_lats, field_2d, tgt_lons_deg, tgt_lats_deg):
    """
    Bilinear interpolation from regular lat-lon grid onto C160 Cubed Sphere coordinates.
    Handles ascending/descending latitudes and periodic wrap across 0..360 / -180..180.
    """
    from scipy.interpolate import RegularGridInterpolator

    # Ensure latitudes are strictly ascending [-90, 90]
    if src_lats[0] > src_lats[-1]:
        src_lats = src_lats[::-1]
        field_2d = field_2d[::-1, :]

    # Normalize source longitudes to [0, 360) and sort
    src_lons = (src_lons % 360.0)
    sort_lon_idx = np.argsort(src_lons)
    src_lons = src_lons[sort_lon_idx]
    field_2d = field_2d[:, sort_lon_idx]

    # Extend longitude periodically by 1 cell on both ends for continuous [0, 360) interpolation
    dlon = float(src_lons[1] - src_lons[0]) if len(src_lons) > 1 else 1.0
    ext_lons = np.concatenate(([src_lons[0] - dlon], src_lons, [src_lons[-1] + dlon]))
    ext_field = np.concatenate(([field_2d[:, -1]], field_2d.T, [field_2d[:, 0]])).T

    # Normalize target coordinates to [0, 360) and clamp latitude within valid bounds
    tgt_lons_norm = (tgt_lons_deg % 360.0)
    tgt_lats_clamped = np.clip(tgt_lats_deg, float(src_lats[0]), float(src_lats[-1]))

    rgi = RegularGridInterpolator(
        (src_lats, ext_lons), ext_field,
        method="linear", bounds_error=False, fill_value=None
    )
    pts = np.column_stack((tgt_lats_clamped, tgt_lons_norm))
    return np.maximum(rgi(pts).astype(np.float32), 0.0)


def read_cams_netcdf(nc_path):
    """
    Reads CAMS AOD variables from NetCDF file.
    Supports variables:
      - Dust: duaod550, aod550_du, dust_aod
      - Sea salt: ssaod550, aod550_ss, ss_aod
      - Sulfate: suaod550, aod550_so4, so4_aod
      - Black carbon: bcaod550, aod550_bc, bc_aod
      - Organic matter: omaod550, aod550_om, om_aod, oc_aod
    """
    import netCDF4 as nc

    with nc.Dataset(nc_path, "r") as ds:
        var_names = list(ds.variables.keys())
        print(f"  Reading NetCDF file: {nc_path}")
        print(f"  Available variables: {var_names}")

        # Coordinate detection
        lat_key = next((k for k in ["latitude", "lat", "latitudes"] if k in var_names), None)
        lon_key = next((k for k in ["longitude", "lon", "longitudes"] if k in var_names), None)
        if lat_key is None or lon_key is None:
            raise ValueError(f"Could not identify latitude/longitude coordinates in {nc_path}")

        lats = np.array(ds.variables[lat_key][:], dtype=np.float64)
        lons = np.array(ds.variables[lon_key][:], dtype=np.float64)

        def extract_var(aliases):
            for a in aliases:
                if a in var_names:
                    data = np.array(ds.variables[a][:], dtype=np.float32)
                    while data.ndim > 2:
                        data = data[0] # Take first time slice / ensemble member
                    return data
            return None

        duaod = extract_var(["duaod550", "aod550_du", "dust_aod", "du_aod"])
        ssaod = extract_var(["ssaod550", "aod550_ss", "ss_aod", "seasalt_aod"])
        suaod = extract_var(["suaod550", "aod550_so4", "so4_aod", "sulphate_aod", "sulfate_aod"])
        bcaod = extract_var(["bcaod550", "aod550_bc", "bc_aod", "blackcarbon_aod"])
        omaod = extract_var(["omaod550", "aod550_om", "om_aod", "oc_aod", "organicmatter_aod"])

        return lons, lats, duaod, ssaod, suaod, bcaod, omaod


def fetch_cams_analysis(date_str, output_nc):
    """
    Retrieves real CAMS analysis NetCDF via cdsapi for given date (YYYYMMDD).
    """
    try:
        import cdsapi
        client = cdsapi.Client(
            url="https://cds.climate.copernicus.eu/api",
            key="533e64b8-ee27-4a2b-9813-3277779270e8"
            )
        year = date_str[:4]
        month = date_str[4:6]
        day = date_str[6:8]
        formatted_date = f"{year}-{month}-{day}"
        print(f"Submitting CDS API request for CAMS analysis: {formatted_date}...")
        os.makedirs(os.path.dirname(output_nc), exist_ok=True)
        client.retrieve(
            'cams-global-atmospheric-composition-forecasts',
            {
                'date': formatted_date,
                'type': 'analysis',
                'time': '00:00',
                'leadtime_hour': '0',
                'variable': [
                    'dust_aerosol_optical_depth_550nm',
                    'sea_salt_aerosol_optical_depth_550nm',
                    'sulphate_aerosol_optical_depth_550nm',
                    'black_carbon_aerosol_optical_depth_550nm',
                    'total_organic_matter_aerosol_optical_depth_550nm',
                ],
                'format': 'netcdf',
            },
            output_nc
        )
        print(f"CAMS analysis successfully downloaded to {output_nc}!")
        return output_nc
    except Exception as e:
        print(f"Notice: CAMS CDS API fetch failed ({e}). Falling back to high-fidelity climatology.")
        return None


def build_synthetic_aerosol_climatology(lons_deg, lats_deg, landmask, h_topo, month=3):
    """
    Builds realistic 2D column AOD (at 550nm) and 3D vertical distribution functions
    for Dust, Sea Salt, Sulfate, Black Carbon, and Organic Carbon with realistic
    seasonal cycle modulation across the 12 calendar months.
    """
    m = float(month)
    # Seasonal cycle modulation factors
    # 1. Northern Hemisphere dust peak (May-July) vs winter minimum
    nh_dust_factor = 1.0 + 0.35 * np.cos(2.0 * np.pi * (m - 6.0) / 12.0)
    sal_dust_factor = 1.0 + 0.55 * np.cos(2.0 * np.pi * (m - 7.0) / 12.0) # Transatlantic SAL peak June-August
    asia_dust_factor = 1.0 + 0.40 * np.cos(2.0 * np.pi * (m - 4.5) / 12.0) # Spring Asian dust storms
    sh_dust_factor = 1.0 + 0.45 * np.cos(2.0 * np.pi * (m - 1.0) / 12.0) # Austral summer peak

    # 2. Sea salt storm tracks: Austral winter/spring peak vs boreal winter peak
    so_ss_factor = 1.0 + 0.25 * np.cos(2.0 * np.pi * (m - 8.0) / 12.0)
    nh_ss_factor = 1.0 + 0.35 * np.cos(2.0 * np.pi * (m - 1.0) / 12.0)

    # 3. Biomass burning seasonal cycle
    sahel_bc_factor = 1.0 + 0.70 * np.cos(2.0 * np.pi * (m - 1.0) / 12.0) # Sahel dry season burning Dec-Feb
    sh_bio_factor   = 1.0 + 0.75 * np.cos(2.0 * np.pi * (m - 9.0) / 12.0) # Amazon/Southern Africa burning Aug-Oct
    se_asia_factor  = 1.0 + 0.60 * np.cos(2.0 * np.pi * (m - 3.5) / 12.0) # Indochina burning Feb-Apr
    boreal_factor   = 1.0 + 0.85 * np.cos(2.0 * np.pi * (m - 7.0) / 12.0) # Boreal summer wildfires

    # 4. Sulfate winter heating vs summer photochemical oxidation
    so4_factor = 1.0 + 0.20 * np.cos(2.0 * np.pi * (m - 1.0) / 12.0)

    # --------------------------------------------------------------------------
    # 1. MINERAL DUST (DUST)
    # --------------------------------------------------------------------------
    # Saharan core (West & Central Sahara, Bodélé Depression peak in Chad)
    aod_dust = gaussian_plume(lons_deg, lats_deg, -5.0, 24.0, 16.0, 6.0, 0.55 * nh_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 18.0, 17.0, 10.0, 5.0, 0.75 * nh_dust_factor) # Bodélé
    aod_dust += gaussian_plume(lons_deg, lats_deg, 28.0, 26.0, 12.0, 5.5, 0.45 * nh_dust_factor) # East Sahara
    
    # Saharan Air Layer (SAL) Atlantic Outflow plume towards Caribbean
    sal_plume = gaussian_plume(lons_deg, lats_deg, -35.0, 18.0, 22.0, 6.5, 0.38 * sal_dust_factor)
    sal_plume += gaussian_plume(lons_deg, lats_deg, -55.0, 16.0, 15.0, 6.0, 0.22 * sal_dust_factor)
    aod_dust += sal_plume

    # Arabian Peninsula & Middle East corridor
    aod_dust += gaussian_plume(lons_deg, lats_deg, 48.0, 23.0, 12.0, 6.0, 0.50 * nh_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 45.0, 32.0, 8.0, 4.0, 0.35 * nh_dust_factor)

    # Asian Dust (Taklamakan & Gobi deserts) + North Pacific transport
    aod_dust += gaussian_plume(lons_deg, lats_deg, 84.0, 39.0, 9.0, 4.0, 0.48 * asia_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 103.0, 42.0, 14.0, 5.0, 0.40 * asia_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 145.0, 42.0, 25.0, 7.0, 0.18 * asia_dust_factor)

    # Australian Deserts (Lake Eyre / Great Sandy)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 134.0, -27.0, 12.0, 5.5, 0.25 * sh_dust_factor)

    # Southwest US / Patagonia / Kalahari minor sources
    aod_dust += gaussian_plume(lons_deg, lats_deg, -112.0, 33.0, 8.0, 4.0, 0.10 * nh_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, -68.0, -45.0, 8.0, 4.0, 0.12 * sh_dust_factor)
    aod_dust += gaussian_plume(lons_deg, lats_deg, 22.0, -24.0, 8.0, 4.5, 0.15 * sh_dust_factor)

    # Global background dust
    aod_dust = np.maximum(aod_dust, 0.005)

    # --------------------------------------------------------------------------
    # 2. SEA SALT (SEASALT)
    # --------------------------------------------------------------------------
    ocean_mask = (landmask < 0.5).astype(np.float32)

    # Roaring Forties & Furious Fifties (Southern Ocean storm track: 40°S-65°S)
    so_wind_belt = np.exp(-0.5 * ((lats_deg - (-52.0)) / 9.0) ** 2) * 0.18 * so_ss_factor

    # North Atlantic and North Pacific storm tracks (40°N-65°N)
    na_storm = gaussian_plume(lons_deg, lats_deg, -35.0, 52.0, 30.0, 8.0, 0.12 * nh_ss_factor)
    np_storm = gaussian_plume(lons_deg, lats_deg, -170.0, 48.0, 35.0, 8.0, 0.11 * nh_ss_factor)

    # Tropical Trade Winds (10°N-25°N and 10°S-25°S)
    trade_winds = (np.exp(-0.5 * ((lats_deg - 16.0) / 7.0) ** 2) +
                   np.exp(-0.5 * ((lats_deg - (-16.0)) / 7.0) ** 2)) * 0.06

    aod_ss = (so_wind_belt + na_storm + np_storm + trade_winds + 0.03) * ocean_mask

    # --------------------------------------------------------------------------
    # 3. SULFATE (SO4)
    # --------------------------------------------------------------------------
    # East Asia / China industrial megalopolis
    aod_so4 = gaussian_plume(lons_deg, lats_deg, 115.0, 33.0, 14.0, 7.0, 0.42 * so4_factor)
    aod_so4 += gaussian_plume(lons_deg, lats_deg, 118.0, 26.0, 10.0, 6.0, 0.32 * so4_factor)

    # South Asia / Indo-Gangetic Plain
    aod_so4 += gaussian_plume(lons_deg, lats_deg, 80.0, 26.0, 14.0, 5.0, 0.38 * so4_factor)

    # Eastern North America / Industrial Midwest
    aod_so4 += gaussian_plume(lons_deg, lats_deg, -82.0, 38.0, 12.0, 6.0, 0.14 * so4_factor)

    # Western & Central Europe
    aod_so4 += gaussian_plume(lons_deg, lats_deg, 12.0, 50.0, 14.0, 6.0, 0.12 * so4_factor)

    # Middle East oil refineries / Persian Gulf
    aod_so4 += gaussian_plume(lons_deg, lats_deg, 50.0, 27.0, 8.0, 4.0, 0.20 * so4_factor)

    # Marine biogenic dimethyl sulfide (DMS) & volcanic background
    aod_so4 = np.maximum(aod_so4, 0.035)

    # --------------------------------------------------------------------------
    # 4. BLACK CARBON (BC)
    # --------------------------------------------------------------------------
    # African Biomass Burning (Sahel & Central African Savannas)
    aod_bc = gaussian_plume(lons_deg, lats_deg, 22.0, 6.0, 18.0, 6.0, 0.075 * sahel_bc_factor)
    aod_bc += gaussian_plume(lons_deg, lats_deg, 20.0, -10.0, 16.0, 6.0, 0.055 * sh_bio_factor)

    # South American Amazon / Cerrado deforestation fires
    aod_bc += gaussian_plume(lons_deg, lats_deg, -58.0, -10.0, 16.0, 7.0, 0.045 * sh_bio_factor)

    # Southeast Asia / Indochina agricultural burning
    aod_bc += gaussian_plume(lons_deg, lats_deg, 102.0, 18.0, 10.0, 5.0, 0.065 * se_asia_factor)

    # East Asia & South Asia fossil/biofuel combustion
    aod_bc += gaussian_plume(lons_deg, lats_deg, 114.0, 32.0, 12.0, 6.0, 0.060 * so4_factor)
    aod_bc += gaussian_plume(lons_deg, lats_deg, 80.0, 25.0, 12.0, 5.0, 0.050 * so4_factor)

    # Global background soot
    aod_bc = np.maximum(aod_bc, 0.003)

    # --------------------------------------------------------------------------
    # 5. ORGANIC CARBON (OC)
    # --------------------------------------------------------------------------
    # High co-emission with Black Carbon in biomass burning (ratio ~ 3-5x)
    aod_oc = aod_bc * 3.8

    # Biogenic Secondary Organic Aerosols (SOA) over dense tropical/boreal forests
    aod_oc += gaussian_plume(lons_deg, lats_deg, -62.0, -4.0, 20.0, 8.0, 0.12) # Amazon
    aod_oc += gaussian_plume(lons_deg, lats_deg, 24.0, 0.0, 16.0, 7.0, 0.10)  # Congo Basin
    aod_oc += gaussian_plume(lons_deg, lats_deg, 110.0, 0.0, 14.0, 6.0, 0.08) # Maritime Continent

    # Boreal Taiga wildfire band
    boreal_band = np.exp(-0.5 * ((lats_deg - 58.0) / 6.0) ** 2) * 0.04 * boreal_factor * (landmask > 0.5)
    aod_oc += boreal_band
    aod_oc = np.maximum(aod_oc, 0.018)

    return aod_dust, aod_ss, aod_so4, aod_bc, aod_oc


def build_3d_aerosol_layer_fields(
    aod_dust, aod_ss, aod_so4, aod_bc, aod_oc,
    lons_deg, lats_deg, h_topo,
    A_half, B_half, p0=101325.0
):
    """
    Distributes 2D column AOD vertically into the L90 hybrid layers,
    producing 3D extinction optical depth per layer tau_s(k, idx2D)
    strictly satisfying: sum_{k=0}^{NZ-1} tau_s[k] == AOD_s.
    """
    ps = p0 * np.exp(-np.maximum(h_topo, 0.0) / 8400.0)
    
    p_half = A_half[:, None] + B_half[:, None] * ps[None, :]
    p_mid  = 0.5 * (p_half[:-1, :] + p_half[1:, :]) # (NZ, TOTAL_2D)
    dp_lay = p_half[1:, :] - p_half[:-1, :]         # (NZ, TOTAL_2D)

    # Smooth Saharan Air Layer (SAL) transition over ~6-8 degrees in longitude
    f_lon_east  = 0.5 * (1.0 - np.tanh((lons_deg - (-15.0)) / 3.5))
    f_lon_west  = 0.5 * (1.0 + np.tanh((lons_deg - (-65.0)) / 4.0))
    f_lat_south = 0.5 * (1.0 + np.tanh((lats_deg - 5.0) / 3.0))
    f_lat_north = 0.5 * (1.0 - np.tanh((lats_deg - 30.0) / 3.0))
    w_sal_blend = (f_lon_east * f_lon_west * f_lat_south * f_lat_north).astype(np.float32)

    # 1. Dust vertical weight function
    p_norm = p_mid / ps[None, :]
    w_dust_std = (p_norm ** 4.0) * dp_lay
    sal_gaussian = np.exp(-0.5 * ((p_mid - 68000.0) / 12000.0) ** 2) * dp_lay
    w_sal_profile = 0.3 * w_dust_std + 0.7 * sal_gaussian
    w_dust = (1.0 - w_sal_blend[None, :]) * w_dust_std + w_sal_blend[None, :] * w_sal_profile
    w_dust_sum = np.sum(w_dust, axis=0, keepdims=True)
    w_dust = w_dust / np.maximum(w_dust_sum, 1e-12)

    # 2. Sea Salt vertical weight function
    w_ss = (p_norm ** 8.5) * dp_lay
    w_ss_sum = np.sum(w_ss, axis=0, keepdims=True)
    w_ss = w_ss / np.maximum(w_ss_sum, 1e-12)

    # 3. Sulfate vertical weight function
    w_so4_trop = (p_norm ** 3.5) * dp_lay
    w_so4_strat = 0.03 * np.exp(-0.5 * ((np.log(p_mid / 3000.0)) / 0.65) ** 2) * dp_lay
    w_so4 = w_so4_trop + w_so4_strat
    w_so4_sum = np.sum(w_so4, axis=0, keepdims=True)
    w_so4 = w_so4 / np.maximum(w_so4_sum, 1e-12)

    # 4. Black Carbon & Organic Carbon
    w_carb = (p_norm ** 4.2) * dp_lay
    w_carb_sum = np.sum(w_carb, axis=0, keepdims=True)
    w_carb = w_carb / np.maximum(w_carb_sum, 1e-12)

    # Multiply column AOD by normalized vertical layer weights
    tau_dust = (aod_dust[None, :] * w_dust).astype(np.float32)
    tau_ss   = (aod_ss[None, :]   * w_ss).astype(np.float32)
    tau_so4  = (aod_so4[None, :]  * w_so4).astype(np.float32)
    tau_bc   = (aod_bc[None, :]   * w_carb).astype(np.float32)
    tau_oc   = (aod_oc[None, :]   * w_carb).astype(np.float32)

    return tau_dust, tau_ss, tau_so4, tau_bc, tau_oc


def build_12month_emission_climatology(lons_deg, lats_deg, landmask, h_topo, output_path="output/aerosol_monthly_c160.npz"):
    """
    Generates and saves 12 monthly 2D baseline source fields:
      - source_dust: (12, TOTAL_2D)
      - source_so4:  (12, TOTAL_2D)
      - source_bc:   (12, TOTAL_2D)
      - source_oc:   (12, TOTAL_2D)
    """
    print(f"\n================================================================================")
    print(f"       GENERATING 12-MONTH S2S EMISSION CLIMATOLOGY: {output_path}")
    print(f"================================================================================")
    
    monthly_dust = np.zeros((12, TOTAL_2D), dtype=np.float32)
    monthly_so4  = np.zeros((12, TOTAL_2D), dtype=np.float32)
    monthly_bc   = np.zeros((12, TOTAL_2D), dtype=np.float32)
    monthly_oc   = np.zeros((12, TOTAL_2D), dtype=np.float32)

    for m in range(1, 13):
        du, ss, so4, bc, oc = build_synthetic_aerosol_climatology(lons_deg, lats_deg, landmask, h_topo, month=m)
        monthly_dust[m - 1] = du.astype(np.float32)
        monthly_so4[m - 1]  = so4.astype(np.float32)
        monthly_bc[m - 1]   = bc.astype(np.float32)
        monthly_oc[m - 1]   = oc.astype(np.float32)
        print(f"  Month {m:2d}: Mean Dust={np.mean(du):.4f}, SO4={np.mean(so4):.4f}, BC={np.mean(bc):.4f}, OC={np.mean(oc):.4f}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        source_dust=monthly_dust,
        source_so4=monthly_so4,
        source_bc=monthly_bc,
        source_oc=monthly_oc,
        months=np.arange(1, 13, dtype=np.int32)
    )
    file_size_mb = os.path.getsize(output_path) / (1024 ** 2)
    print(f"12-Month Emission Climatology successfully saved to {output_path} ({file_size_mb:.2f} MB).")


def plot_aerosol_verification(
    lons_deg, lats_deg, aod_dust, aod_ss, aod_so4, aod_bc, aod_oc,
    tau_dust, tau_ss, A_half, B_half, output_path="output/aerosol_verification.png"
):
    """Generates multi-panel publication quality verification figure."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(18, 15), dpi=150)
    
    # Filter to inner cells (excluding halo) for map plotting
    inner_mask = np.ones((6, N_STRIDE, N_STRIDE), dtype=bool)
    inner_mask[:, :HALO, :] = False
    inner_mask[:, -HALO:, :] = False
    inner_mask[:, :, :HALO] = False
    inner_mask[:, :, -HALO:] = False
    inner_idx = inner_mask.reshape(-1)

    lon_p = lons_deg[inner_idx]
    lat_p = lats_deg[inner_idx]

    # Total AOD
    aod_tot = aod_dust + aod_ss + aod_so4 + aod_bc + aod_oc

    plots_config = [
        (axes[0, 0], aod_tot[inner_idx],  "1. Total Aerosol Optical Depth (AOD 550nm)", "YlOrRd", 0.0, 0.8),
        (axes[0, 1], aod_dust[inner_idx], "2. Mineral Dust AOD (Sahara, Middle East, Asia & SAL)", "Oranges", 0.0, 0.7),
        (axes[1, 0], aod_ss[inner_idx],   "3. Sea Salt AOD (Southern Ocean, NA/NP Storm Tracks)", "Blues", 0.0, 0.25),
        (axes[1, 1], aod_so4[inner_idx],  "4. Sulfate AOD (East/South Asia Industrial & Background)", "Purples", 0.0, 0.4),
        (axes[2, 0], (aod_bc + aod_oc)[inner_idx], "5. Carbonaceous AOD (Black Carbon + Organic Carbon)", "YlGn", 0.0, 0.35),
    ]

    for ax, data, title, cmap, vmin, vmax in plots_config:
        sc = ax.scatter(lon_p, lat_p, c=data, cmap=cmap, s=0.8, vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.grid(True, linestyle=":", alpha=0.5)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("AOD at 550 nm")

    # Panel 6: Vertical cross-section along the Atlantic Saharan Air Layer transect (Lat = 18°N, Lon = -60° to 30°)
    ax6 = axes[2, 1]
    sal_lat_mask = (np.abs(lat_p - 18.0) < 2.0) & (lon_p >= -65.0) & (lon_p <= 35.0)
    sort_idx = np.argsort(lon_p[sal_lat_mask])
    transect_lon = lon_p[sal_lat_mask][sort_idx]
    
    p_half_std = 0.5 * ((A_half[:-1] + A_half[1:]) + (B_half[:-1] + B_half[1:]) * 101325.0) / 100.0

    tau_du_inner = tau_dust[:, inner_idx]
    dust_sal_transect = tau_du_inner[:, sal_lat_mask][:, sort_idx]

    cf = ax6.contourf(transect_lon, p_half_std, dust_sal_transect, levels=20, cmap="YlOrBr")
    ax6.set_title("6. Vertical Cross-Section: Saharan Air Layer Dust (18°N Transect)", fontsize=11, fontweight="bold")
    ax6.set_xlabel("Longitude (°)")
    ax6.set_ylabel("Pressure (hPa)")
    ax6.set_ylim(1013.0, 200.0)
    ax6.grid(True, linestyle=":", alpha=0.5)
    cbar6 = plt.colorbar(cf, ax=ax6, fraction=0.035, pad=0.02)
    cbar6.set_label("Layer Optical Depth")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Verification plot saved to: {output_path}")


def main():
    global N_CUBE, N_STRIDE, TOTAL_2D
    parser = argparse.ArgumentParser(description="CZ-NM 3D Aerosol Climatology Builder")
    parser.add_argument("--ncube", "--n_cube", type=int, default=160, help="Cubed-sphere resolution N_CUBE (default: 160)")
    parser.add_argument("--output", type=str, default=None, help="Output T0 NPZ path")
    parser.add_argument("--monthly_output", type=str, default=None, help="Output 12-month emission NPZ path")
    parser.add_argument("--clim_file", type=str, default=None, help="Optional external CAMS / MERRA-2 NetCDF file")
    parser.add_argument("--fetch_cams", action="store_true", default=False, help="Attempt to query CDS API for real CAMS analysis")
    parser.add_argument("--date", type=str, default=None, help="Date string YYYYMMDD for CAMS analysis (default: from initial_analysis.npz)")
    parser.add_argument("--month", type=int, default=None, help="Climatological month (1-12, default: inferred from date or 11)")
    parser.add_argument("--generate_monthly", action="store_true", default=True, help="Generate 12-month emission climatology")
    parser.add_argument("--no_monthly", dest="generate_monthly", action="store_false", help="Skip regenerating 12-month emission climatology")
    parser.add_argument("--vert_profile", "--vert-profile", type=str, default=None, choices=["default", "s2s"], help="Hybrid vertical level profile (default: auto -> 's2s' for C160, 'default' for C256/C320+)")
    parser.add_argument("--plot", action="store_true", default=True, help="Generate verification plot")
    parser.add_argument("--no_plot", dest="plot", action="store_false", help="Disable verification plot")
    args = parser.parse_args()

    N_CUBE   = int(args.ncube)
    if args.vert_profile is None:
        args.vert_profile = "s2s" if N_CUBE <= 160 else "default"
    N_STRIDE = N_CUBE + 2 * HALO
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE
    if args.output is None:
        args.output = f"output/aerosol_c{N_CUBE}.npz"
    if args.monthly_output is None:
        args.monthly_output = f"output/aerosol_monthly_c{N_CUBE}.npz"

    grid_file = f"grid_c{N_CUBE}.bin"
    surf_file = f"output/surface_c{N_CUBE}.npz"

    print("================================================================================")
    print(f"       CZ-NM 3D AEROSOL CLIMATOLOGY & CAMS T0 INGESTION PIPELINE (C{N_CUBE})")
    print("================================================================================")

    # 1. Load Metric Coordinates and Surface Landmask
    if not os.path.exists(grid_file):
        raise FileNotFoundError(f"{grid_file} not found! Please build the grid first.")
    
    print(f"Loading C{N_CUBE} horizontal grid coordinates from {grid_file}...")
    grid = np.fromfile(grid_file, dtype=np.float32)
    lon_rad = grid[0 : TOTAL_2D]
    lat_rad = grid[TOTAL_2D : 2 * TOTAL_2D]
    lons_deg = np.degrees(lon_rad)
    lats_deg = np.degrees(lat_rad)

    # Surface data (for landmask and topography)
    if os.path.exists(surf_file):
        surf_data = np.load(surf_file)
        landmask = surf_data["landmask"].reshape(-1)
        h_topo   = surf_data["h_topo"].reshape(-1)
    else:
        print(f"Warning: {surf_file} not found; using zero topography and idealized ocean.")
        landmask = np.zeros(TOTAL_2D, dtype=np.float32)
        h_topo   = np.zeros(TOTAL_2D, dtype=np.float32)

    # 2. Date and Month determination
    target_date = args.date
    if target_date is None and os.path.exists("output/initial_analysis.npz"):
        init_data = np.load("output/initial_analysis.npz")
        if "date_str" in init_data:
            target_date = str(init_data["date_str"])
            print(f"Auto-detected start date from initial analysis: {target_date}")

    if target_date is None:
        target_date = "20261105"

    target_month = args.month
    if target_month is None:
        target_month = int(target_date[4:6]) if len(target_date) >= 6 else 11
    print(f"Target simulation start date: {target_date} (Month {target_month})")

    # 3. Vertical Coordinate Levels (L90 Hybrid)
    print(f"Generating L90 hybrid coordinate table ({NZ} layers, profile={args.vert_profile})...")
    A_half, B_half = generate_hybrid_coefficients(NZ, p_top=100.0, p0=101325.0, p_trans=8000.0, profile=args.vert_profile)

    # 4. Optional CAMS download via cdsapi
    clim_file_to_use = args.clim_file
    if args.fetch_cams and (clim_file_to_use is None or not os.path.exists(clim_file_to_use)):
        cams_dl_path = f"output/cams_analysis_{target_date}.nc"
        clim_file_to_use = fetch_cams_analysis(target_date, cams_dl_path)

    # 5. Ingestion of Real CAMS analysis or high-fidelity synthetic climatology
    real_cams_loaded = False
    if clim_file_to_use and os.path.exists(clim_file_to_use):
        try:
            print(f"Ingesting real CAMS observational analysis from: {clim_file_to_use}...")
            c_lons, c_lats, c_du, c_ss, c_so4, c_bc, c_om = read_cams_netcdf(clim_file_to_use)
            if all(v is not None for v in [c_du, c_ss, c_so4, c_bc, c_om]):
                print("Interpolating CAMS fields horizontally onto C160 cubed-sphere grid...")
                aod_dust = interpolate_regular_to_c160(c_lons, c_lats, c_du, lons_deg, lats_deg)
                aod_ss   = interpolate_regular_to_c160(c_lons, c_lats, c_ss, lons_deg, lats_deg)
                aod_so4  = interpolate_regular_to_c160(c_lons, c_lats, c_so4, lons_deg, lats_deg)
                aod_bc   = interpolate_regular_to_c160(c_lons, c_lats, c_bc, lons_deg, lats_deg)
                aod_oc   = interpolate_regular_to_c160(c_lons, c_lats, c_om, lons_deg, lats_deg)
                # Ensure physical zero over land for sea salt
                aod_ss   = aod_ss * (landmask < 0.5).astype(np.float32)
                real_cams_loaded = True
                print("Successfully ingested and remapped all 5 CAMS species!")
            else:
                print("Warning: One or more CAMS species missing from NetCDF; using high-fidelity climatology.")
        except Exception as e:
            print(f"Warning: Failed to ingest {clim_file_to_use} ({e}); using high-fidelity climatology.")

    if not real_cams_loaded:
        print(f"Synthesizing high-fidelity global aerosol climatology for Month {target_month}...")
        aod_dust, aod_ss, aod_so4, aod_bc, aod_oc = build_synthetic_aerosol_climatology(
            lons_deg, lats_deg, landmask, h_topo, month=target_month
        )

    # 6. Vertical projection onto L90 Hybrid levels
    print("Projecting aerosol fields vertically onto L90 hybrid coordinate levels...")
    tau_dust, tau_ss, tau_so4, tau_bc, tau_oc = build_3d_aerosol_layer_fields(
        aod_dust, aod_ss, aod_so4, aod_bc, aod_oc,
        lons_deg, lats_deg, h_topo, A_half, B_half
    )
    aod_total = aod_dust + aod_ss + aod_so4 + aod_bc + aod_oc

    # Global area-weighted mean statistics (excluding halos)
    inner_mask = np.ones((6, N_STRIDE, N_STRIDE), dtype=bool)
    inner_mask[:, :HALO, :] = False
    inner_mask[:, -HALO:, :] = False
    inner_mask[:, :, :HALO] = False
    inner_mask[:, :, -HALO:] = False
    inner_idx = inner_mask.reshape(-1)

    sqrtG = grid[2 * TOTAL_2D : 3 * TOTAL_2D]
    area_weights = sqrtG[inner_idx]
    area_total = np.sum(area_weights)

    mean_aod_tot  = np.sum(aod_total[inner_idx] * area_weights) / area_total
    mean_aod_du   = np.sum(aod_dust[inner_idx]  * area_weights) / area_total
    mean_aod_ss   = np.sum(aod_ss[inner_idx]    * area_weights) / area_total
    mean_aod_so4  = np.sum(aod_so4[inner_idx]   * area_weights) / area_total
    mean_aod_bc   = np.sum(aod_bc[inner_idx]    * area_weights) / area_total
    mean_aod_oc   = np.sum(aod_oc[inner_idx]    * area_weights) / area_total

    print(f"\nT0 Global Mean Column AOD (550nm):")
    print(f"  Total AOD:         {mean_aod_tot:.4f}")
    print(f"  Mineral Dust:      {mean_aod_du:.4f}  (Max: {np.max(aod_dust):.3f})")
    print(f"  Sea Salt:          {mean_aod_ss:.4f}  (Max: {np.max(aod_ss):.3f})")
    print(f"  Sulfate (SO4):     {mean_aod_so4:.4f} (Max: {np.max(aod_so4):.3f})")
    print(f"  Black Carbon (BC): {mean_aod_bc:.4f}  (Max: {np.max(aod_bc):.3f})")
    print(f"  Organic Carbon:    {mean_aod_oc:.4f}  (Max: {np.max(aod_oc):.3f})")

    # 7. Save T0 state to output/aerosol_c160.npz
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    print(f"\nSaving 3D aerosol T0 fields to {args.output}...")
    np.savez_compressed(
        args.output,
        tau_dust=tau_dust,
        tau_ss=tau_ss,
        tau_so4=tau_so4,
        tau_bc=tau_bc,
        tau_oc=tau_oc,
        aod_dust=aod_dust,
        aod_ss=aod_ss,
        aod_so4=aod_so4,
        aod_bc=aod_bc,
        aod_oc=aod_oc,
        aod_total=aod_total
    )
    file_size_mb = os.path.getsize(args.output) / (1024 ** 2)
    print(f"Successfully saved T0 initial state {args.output} ({file_size_mb:.2f} MB).")

    # 8. Generate 12-Month S2S Emission Climatology
    if args.generate_monthly:
        build_12month_emission_climatology(
            lons_deg, lats_deg, landmask, h_topo, output_path=args.monthly_output
        )

    # 9. Plot Verification
    if args.plot:
        plot_aerosol_verification(
            lons_deg, lats_deg, aod_dust, aod_ss, aod_so4, aod_bc, aod_oc,
            tau_dust, tau_ss, A_half, B_half
        )

    print("\n================================================================================")
    print("      AEROSOL CLIMATOLOGY & S2S PIPELINE BUILD COMPLETED SUCCESSFULLY")
    print("================================================================================")


if __name__ == "__main__":
    main()
