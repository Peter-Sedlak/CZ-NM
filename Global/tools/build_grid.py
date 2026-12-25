"""tools/build_grid.py - Generate Cubed-Sphere metric grid binary (grid_c{N}.bin).

Layout: 3 * TOTAL_2D float32 values = [lon_rad, lat_rad, sqrtG] computed directly
by src/grid_halo.cu::init_grid_kernel (exact match with the GPU dynamical core).
"""
import argparse
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.platform_paths import configure_cuda_env
configure_cuda_env()
import cupy as cp


def build_grid(n_cube: int = 256, halo: int = 3, out_path: str | None = None) -> str:
    n_cube = int(n_cube)
    halo = int(halo)
    n_stride = n_cube + 2 * halo
    total_2d = 6 * n_stride * n_stride
    if out_path is None:
        out_path = f"grid_c{n_cube}.bin"

    nvrtc_opts = (
        "-std=c++17",
        f"-I{os.path.abspath('src')}",
        f"-DN_CUBE_CONFIG={n_cube}",
    )
    with open("src/grid_halo.cu", "r", encoding="utf-8") as f:
        mod = cp.RawModule(code=f.read(), options=nvrtc_opts)
    init_grid_k = mod.get_function("init_grid_kernel")

    d_lon     = cp.zeros(total_2d, dtype=cp.float32)
    d_lat     = cp.zeros(total_2d, dtype=cp.float32)
    d_sqrtG   = cp.zeros(total_2d, dtype=cp.float32)
    d_g11_inv = cp.zeros(total_2d, dtype=cp.float32)
    d_g22_inv = cp.zeros(total_2d, dtype=cp.float32)
    d_g12_inv = cp.zeros(total_2d, dtype=cp.float32)

    threads = (16, 16, 1)
    blocks = ((n_stride + 15) // 16, (n_stride + 15) // 16, 6)
    init_grid_k(blocks, threads, (d_lon, d_lat, d_sqrtG, d_g11_inv, d_g22_inv, d_g12_inv))
    cp.cuda.Stream.null.synchronize()

    out_arr = np.concatenate([
        cp.asnumpy(d_lon).astype(np.float32),
        cp.asnumpy(d_lat).astype(np.float32),
        cp.asnumpy(d_sqrtG).astype(np.float32),
    ])
    out_arr.tofile(out_path)
    print(f"Wrote {out_path} ({out_arr.nbytes / 1024 / 1024:.2f} MB | C{n_cube}, TOTAL_2D={total_2d:,})")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate CZ-NM Cubed-Sphere grid_c{N}.bin")
    p.add_argument("--ncube", "--n_cube", type=int, default=256)
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()
    build_grid(n_cube=a.ncube, out_path=a.out)
