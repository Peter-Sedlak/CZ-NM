# tools/build_vegetation_clim.py - Build 12-Month Climatology of F_veg and LAI for CZ-NM
import os
import argparse
import tarfile
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

N_CUBE, HALO = 160, 3
N_STRIDE = N_CUBE + 2 * HALO
TOTAL_2D = 6 * N_STRIDE * N_STRIDE

def build_vegetation_climatology(n_cube=160, no_plot=False):
    global N_CUBE, N_STRIDE, TOTAL_2D
    N_CUBE   = int(n_cube)
    N_STRIDE = N_CUBE + 2 * HALO
    TOTAL_2D = 6 * N_STRIDE * N_STRIDE
    grid_file = f"grid_c{N_CUBE}.bin"
    surf_file = f"output/surface_c{N_CUBE}.npz"
    print(f"=== CZ-NM Vegetation Climatology Builder (MODIS F_veg & LAI | C{N_CUBE}) ===")
    os.makedirs("output", exist_ok=True)

    # 1. Download official NCAR WPS MODIS archives if needed
    lai_tar = "output/lai_modis_10m.tar.bz2"
    veg_tar = "output/greenfrac_fpar_modis_5m.tar.bz2"

    if not os.path.exists(lai_tar):
        print("Downloading lai_modis_10m.tar.bz2 (2.6 MB)...")
        urllib.request.urlretrieve("https://www2.mmm.ucar.edu/wrf/src/wps_files/lai_modis_10m.tar.bz2", lai_tar)
    if not os.path.exists(veg_tar):
        print("Downloading greenfrac_fpar_modis_5m.tar.bz2 (15.4 MB)...")
        urllib.request.urlretrieve("https://www2.mmm.ucar.edu/wrf/src/wps_files/greenfrac_fpar_modis_5m.tar.bz2", veg_tar)

    # 2. Load Cubed-Sphere Coordinates and Surface Mask
    grid = np.fromfile(grid_file, dtype=np.float32)
    lon_rad = grid[0:TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
    lat_rad = grid[TOTAL_2D : 2 * TOTAL_2D].reshape(6, N_STRIDE, N_STRIDE)
    lon_c160 = np.degrees(lon_rad)
    lat_c160 = np.degrees(lat_rad)

    surf = np.load(surf_file)
    landmask = surf["landmask"] # 0 = ocean, 1 = land, 2 = permanent ice

    # 3. Unpack LAI (1080 x 2160, 10-minute resolution, scale 0.1)
    print("Unpacking 12-Month Leaf Area Index (MODIS 10-minute)...")
    nlat_l, nlon_l = 1080, 2160
    lai_global = np.zeros((12, nlat_l, nlon_l), dtype=np.float32)
    with tarfile.open(lai_tar, "r:bz2") as tar:
        for m in tar.getmembers():
            if not m.name.startswith("lai_modis_10m/") or m.name.endswith("index"):
                continue
            base = m.name.split("/")[-1]
            if "." not in base:
                continue
            px, py = base.split(".")
            x0, x1 = int(px.split("-")[0]) - 1, int(px.split("-")[1])
            y0, y1 = int(py.split("-")[0]) - 1, int(py.split("-")[1])
            f = tar.extractfile(m)
            raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(12, 126, 126)
            inner = raw[:, 3:-3, 3:-3].astype(np.float32)
            inner[inner == 255.0] = 0.0
            inner *= 0.1
            lai_global[:, y0:min(y1, nlat_l), x0:min(x1, nlon_l)] = inner[:, :min(y1-y0, nlat_l-y0), :min(x1-x0, nlon_l-x0)]

    # 4. Unpack Green Vegetation Fraction (2160 x 4320, 5-minute resolution, scale 0.01)
    print("Unpacking 12-Month Green Vegetation Fraction (MODIS 5-minute)...")
    nlat_v, nlon_v = 2160, 4320
    fveg_global = np.zeros((12, nlat_v, nlon_v), dtype=np.float32)
    with tarfile.open(veg_tar, "r:bz2") as tar:
        for m in tar.getmembers():
            if not m.name.startswith("greenfrac_fpar_modis_5m/") or m.name.endswith("index"):
                continue
            base = m.name.split("/")[-1]
            if "." not in base:
                continue
            px, py = base.split(".")
            x0, x1 = int(px.split("-")[0]) - 1, int(px.split("-")[1])
            y0, y1 = int(py.split("-")[0]) - 1, int(py.split("-")[1])
            if y0 >= nlat_v or x0 >= nlon_v:
                continue
            f = tar.extractfile(m)
            raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(12, 606, 606)
            inner = raw[:, 3:-3, 3:-3].astype(np.float32)
            inner[inner == 200.0] = 0.0
            inner *= 0.01
            fveg_global[:, y0:min(y1, nlat_v), x0:min(x1, nlon_v)] = inner[:, :min(y1-y0, nlat_v-y0), :min(x1-x0, nlon_v-x0)]

    # 5. Bilinear Mapping onto C160 with Coastal Weight Normalization
    print("Mapping MODIS LAI & F_veg onto Cubed-Sphere C160 grid...")

    # Indices for LAI
    fi_l = np.clip((lat_c160 + 89.916667) * 6.0, 0.0, float(nlat_l - 1) - 1e-4)
    fj_l = (((lon_c160 + 179.916667) % 360.0) * 6.0) % float(nlon_l)
    i0_l = np.floor(fi_l).astype(np.int32); j0_l = np.floor(fj_l).astype(np.int32)
    i1_l = np.clip(i0_l + 1, 0, nlat_l - 1); j1_l = (j0_l + 1) % nlon_l
    wy_l = (fi_l - i0_l).astype(np.float32); wx_l = (fj_l - j0_l).astype(np.float32)

    def sample_lai_field(arr2d):
        return (
            (1.0 - wx_l) * (1.0 - wy_l) * arr2d[i0_l, j0_l]
            + wx_l * (1.0 - wy_l) * arr2d[i0_l, j1_l]
            + (1.0 - wx_l) * wy_l * arr2d[i1_l, j0_l]
            + wx_l * wy_l * arr2d[i1_l, j1_l]
        ).astype(np.float32)

    # Indices for F_veg
    fi_v = np.clip((lat_c160 + 89.95833) * 12.0, 0.0, float(nlat_v - 1) - 1e-4)
    fj_v = (((lon_c160 + 179.95833) % 360.0) * 12.0) % float(nlon_v)
    i0_v = np.floor(fi_v).astype(np.int32); j0_v = np.floor(fj_v).astype(np.int32)
    i1_v = np.clip(i0_v + 1, 0, nlat_v - 1); j1_v = (j0_v + 1) % nlon_v
    wy_v = (fi_v - i0_v).astype(np.float32); wx_v = (fj_v - j0_v).astype(np.float32)

    def sample_fveg_field(arr2d):
        return (
            (1.0 - wx_v) * (1.0 - wy_v) * arr2d[i0_v, j0_v]
            + wx_v * (1.0 - wy_v) * arr2d[i0_v, j1_v]
            + (1.0 - wx_v) * wy_v * arr2d[i1_v, j0_v]
            + wx_v * wy_v * arr2d[i1_v, j1_v]
        ).astype(np.float32)

    lai_c160  = np.zeros((12, 6, N_STRIDE, N_STRIDE), dtype=np.float32)
    fveg_c160 = np.zeros((12, 6, N_STRIDE, N_STRIDE), dtype=np.float32)

    for mo in range(12):
        # Sample LAI
        l_raw = lai_global[mo]
        l_val = sample_lai_field(l_raw)
        l_msk = sample_lai_field((l_raw > 0.001).astype(np.float32))
        l_norm = np.where(l_msk > 0.05, l_val / np.maximum(l_msk, 1e-4), l_val)

        # Sample F_veg
        v_raw = fveg_global[mo]
        v_val = sample_fveg_field(v_raw)
        v_msk = sample_fveg_field((v_raw > 0.001).astype(np.float32))
        v_norm = np.where(v_msk > 0.05, v_val / np.maximum(v_msk, 1e-4), v_val)

        # Masking: zero over ocean and glaciers/ice sheets, physical bounds on land
        lai_c160[mo]  = np.where(landmask == 1.0, np.clip(l_norm, 0.0, 8.0), 0.0).astype(np.float32)
        fveg_c160[mo] = np.where(landmask == 1.0, np.clip(v_norm, 0.0, 0.99), 0.0).astype(np.float32)

    # 6. Save 12-Month Climatology File
    out_clim_file = f"output/vegetation_monthly_c{N_CUBE}.npz"
    np.savez_compressed(
        out_clim_file,
        fveg_monthly=fveg_c160,
        lai_monthly=lai_c160
    )
    print(f"12-Month vegetation climatology successfully saved to: {out_clim_file}")

    # 7. Update surface_c{N_CUBE}.npz with active baseline fields (Month 11 = November)
    fveg_nov = fveg_c160[10] # 0-indexed: month 10 = November
    lai_nov  = lai_c160[10]

    surf_dict = {k: surf[k] for k in surf.files}
    surf.close()
    surf_dict["fveg"] = fveg_nov
    surf_dict["lai"]  = lai_nov
    np.savez(surf_file, **surf_dict)
    print(f"Updated {surf_file} with baseline fveg and lai!")

    if no_plot:
        return

    # 8. Render Verification Plots
    print("Generating Vegetation Climatology Verification Figure...")
    lon_in  = lon_c160[:, HALO:-HALO, HALO:-HALO].flatten()
    lat_in  = lat_c160[:, HALO:-HALO, HALO:-HALO].flatten()
    mask_in = landmask[:, HALO:-HALO, HALO:-HALO].flatten()

    fveg_jan = fveg_c160[0, :, HALO:-HALO, HALO:-HALO].flatten()
    fveg_jul = fveg_c160[6, :, HALO:-HALO, HALO:-HALO].flatten()
    lai_jan  = lai_c160[0, :, HALO:-HALO, HALO:-HALO].flatten()
    lai_jul  = lai_c160[6, :, HALO:-HALO, HALO:-HALO].flatten()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)

    # Panel 1: F_veg January
    sc1 = axes[0, 0].scatter(lon_in, lat_in, c=fveg_jan, s=0.8, cmap="YlGn", vmin=0.0, vmax=0.95, rasterized=True)
    axes[0, 0].tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.5, alpha=0.6)
    cb1 = plt.colorbar(sc1, ax=axes[0, 0], pad=0.02)
    cb1.set_label("F_veg (fraction)")
    axes[0, 0].set_title("1. Green Vegetation Fraction (F_veg) - January (NH Winter / SH Summer)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlim(-180, 180); axes[0, 0].set_ylim(-90, 90); axes[0, 0].grid(True, linestyle=":", alpha=0.4)

    # Panel 2: F_veg July
    sc2 = axes[0, 1].scatter(lon_in, lat_in, c=fveg_jul, s=0.8, cmap="YlGn", vmin=0.0, vmax=0.95, rasterized=True)
    axes[0, 1].tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.5, alpha=0.6)
    cb2 = plt.colorbar(sc2, ax=axes[0, 1], pad=0.02)
    cb2.set_label("F_veg (fraction)")
    axes[0, 1].set_title("2. Green Vegetation Fraction (F_veg) - July (NH Summer Peak / SH Winter)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlim(-180, 180); axes[0, 1].set_ylim(-90, 90); axes[0, 1].grid(True, linestyle=":", alpha=0.4)

    # Panel 3: LAI January
    sc3 = axes[1, 0].scatter(lon_in, lat_in, c=lai_jan, s=0.8, cmap="Greens", vmin=0.0, vmax=6.0, rasterized=True)
    axes[1, 0].tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.5, alpha=0.6)
    cb3 = plt.colorbar(sc3, ax=axes[1, 0], pad=0.02)
    cb3.set_label("LAI (m²/m²)")
    axes[1, 0].set_title("3. Leaf Area Index (LAI) - January (Mean Land = {:.2f} m²/m²)".format(np.mean(lai_jan[mask_in == 1.0])), fontsize=11, fontweight="bold")
    axes[1, 0].set_xlim(-180, 180); axes[1, 0].set_ylim(-90, 90); axes[1, 0].grid(True, linestyle=":", alpha=0.4)

    # Panel 4: LAI July
    sc4 = axes[1, 1].scatter(lon_in, lat_in, c=lai_jul, s=0.8, cmap="Greens", vmin=0.0, vmax=6.0, rasterized=True)
    axes[1, 1].tricontour(lon_in, lat_in, mask_in, levels=[0.5], colors="black", linewidths=0.5, alpha=0.6)
    cb4 = plt.colorbar(sc4, ax=axes[1, 1], pad=0.02)
    cb4.set_label("LAI (m²/m²)")
    axes[1, 1].set_title("4. Leaf Area Index (LAI) - July (Mean Land = {:.2f} m²/m²)".format(np.mean(lai_jul[mask_in == 1.0])), fontsize=11, fontweight="bold")
    axes[1, 1].set_xlim(-180, 180); axes[1, 1].set_ylim(-90, 90); axes[1, 1].grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    out_plot = "output/vegetation_preview.png"
    plt.savefig(out_plot, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Vegetation verification plot saved to: {out_plot}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build 12-Month MODIS Vegetation Climatology")
    p.add_argument("--ncube", "--n_cube", type=int, default=160)
    p.add_argument("--no_plot", action="store_true")
    a = p.parse_args()
    build_vegetation_climatology(n_cube=a.ncube, no_plot=a.no_plot)
