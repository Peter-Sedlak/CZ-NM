"""CZ-NM Global -> Regional EU-12km Offline 1-Way Nesting Bridge.

Interpolates CZ-NM Global C160 L90 cubed-sphere GPU prognostic fields directly onto
the Regional eu12km Lambert Conformal grid (500 x 400 x 90, dx = 12 km, p_top = 50 hPa)
on GPU, writing Regional-native lbc_t{hhh:03d}.npz keyframes (full 3D at t=0, compact
pre-packed Davies rim + upper Rayleigh sponge + 2D surface for t > 0).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cupy as cp
from src.gpu_backend import compile_raw_module, compile_raw_module_file
import numpy as np


NEST_BRIDGE_CUDA = r"""
#include "common.cuh"

__device__ inline float nest_qsat(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / fmaxf(p - 0.378f * es, 1.0f);
}

extern "C" __global__ void kernel_global_to_lambert_lbc(
    // Precomputed cubed-sphere lookup per Lambert 2D point
    const int*   __restrict__ cs_idx00,
    const int*   __restrict__ cs_idx10,
    const int*   __restrict__ cs_idx01,
    const int*   __restrict__ cs_idx11,
    const float* __restrict__ cs_w00,
    const float* __restrict__ cs_w10,
    const float* __restrict__ cs_w01,
    const float* __restrict__ cs_w11,
    // Lambert static geometry
    const float* __restrict__ lam_z3d_w,   // [NZ_LAM, N2D_LAM]
    const float* __restrict__ lam_pbase,   // [NZ_LAM, N2D_LAM]
    const float* __restrict__ lam_zs,      // [N2D_LAM]
    const float* __restrict__ lam_frland,  // [N2D_LAM]
    const float* __restrict__ lam_cosa,    // [N2D_LAM]
    const float* __restrict__ lam_sina,    // [N2D_LAM]
    // Global C160 L90 GPU state (with halos valid)
    const float* __restrict__ g_ps,
    const float* __restrict__ g_htopo,
    const float* __restrict__ g_tsurf,
    const float* __restrict__ g_sst,       // optional (may be nullptr)
    const float* __restrict__ g_smoist,
    const float* __restrict__ g_snow,
    const float* __restrict__ g_landmask,  // optional (may be nullptr; >=0.5 land, <0.5 ocean)
    const float* __restrict__ g_phi,       // [NZ, TOTAL_2D_G]
    const float* __restrict__ g_temp,      // [NZ, TOTAL_2D_G]
    const float* __restrict__ g_qv,        // [NZ, TOTAL_2D_G]
    const float* __restrict__ g_ulon,      // [NZ, TOTAL_2D_G]
    const float* __restrict__ g_vlat,      // [NZ, TOTAL_2D_G]
    const float* __restrict__ g_A_half,    // [NZ + 1]
    const float* __restrict__ g_B_half,    // [NZ + 1]
    // Output Lambert 3D [NZ_LAM, N2D_LAM] & 2D [N2D_LAM]
    float* __restrict__ out_u,
    float* __restrict__ out_v,
    float* __restrict__ out_theta,
    float* __restrict__ out_pprime,
    float* __restrict__ out_qv,
    float* __restrict__ out_ps,
    float* __restrict__ out_tg,
    float* __restrict__ out_t2m,
    float* __restrict__ out_qv2m,
    float* __restrict__ out_u10m,
    float* __restrict__ out_v10m,
    float* __restrict__ out_sm,
    float* __restrict__ out_snow,
    int n2d_lam,
    int nz_lam,
    int total_2d_g
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n2d_lam) return;

    int i00 = cs_idx00[col];
    int i10 = cs_idx10[col];
    int i01 = cs_idx01[col];
    int i11 = cs_idx11[col];
    float w00 = cs_w00[col];
    float w10 = cs_w10[col];
    float w01 = cs_w01[col];
    float w11 = cs_w11[col];

    auto samp2d = [&](const float* arr) -> float {
        return w00 * arr[i00] + w10 * arr[i10] + w01 * arr[i01] + w11 * arr[i11];
    };

    // Masked corner sampling (prevents 273.15 K ocean land-fill bleeding into coastal seas
    // and ocean zero-moisture diluting coastal European land!)
    auto samp2d_masked = [&](const float* arr, bool want_land, float fallback) -> float {
        float w_sum = 0.0f, v_sum = 0.0f;
        const int idxs[4] = {i00, i10, i01, i11};
        const float ws[4] = {w00, w10, w01, w11};
        for (int c = 0; c < 4; ++c) {
            int ci = idxs[c];
            bool is_land_c = (g_landmask != nullptr)
                ? (g_landmask[ci] >= 0.5f)
                : ((g_smoist != nullptr) ? (g_smoist[ci] > 1.0e-4f) : true);
            if (is_land_c == want_land) {
                float vc = arr[ci];
                if (!want_land && (vc <= 200.0f || vc >= 320.0f)) continue;
                w_sum += ws[c];
                v_sum += ws[c] * vc;
            }
        }
        return (w_sum > 1.0e-5f) ? (v_sum / w_sum) : fallback;
    };

    float ps00 = fmaxf(g_ps[i00], 30000.0f);
    float ps10 = fmaxf(g_ps[i10], 30000.0f);
    float ps01 = fmaxf(g_ps[i01], 30000.0f);
    float ps11 = fmaxf(g_ps[i11], 30000.0f);
    float ps_g = w00 * ps00 + w10 * ps10 + w01 * ps01 + w11 * ps11;
    float h_g  = samp2d(g_htopo);
    float ts_g = samp2d(g_tsurf);
    float sm_g = (g_smoist != nullptr) ? samp2d_masked(g_smoist, true, 0.25f) : 0.25f;
    float sn_g = (g_snow != nullptr)   ? fmaxf(samp2d_masked(g_snow, true, 0.0f), 0.0f) : 0.0f;

    // Sample full 90-level Global column (k_g = 0 top .. NZ-1 surface)
    // Per-corner log(p_mid) weighting eliminates Jensen's inequality (+2..4 hPa) Alpine pressure bias!
    float zg[NZ], lpg[NZ], Tg[NZ], qg[NZ], ug[NZ], vg[NZ];
    for (int kg = 0; kg < NZ; ++kg) {
        int off = kg * total_2d_g;
        float phi_val = w00 * g_phi[off + i00]  + w10 * g_phi[off + i10]  + w01 * g_phi[off + i01]  + w11 * g_phi[off + i11];
        float t_val   = w00 * g_temp[off + i00] + w10 * g_temp[off + i10] + w01 * g_temp[off + i01] + w11 * g_temp[off + i11];
        float q_val   = w00 * g_qv[off + i00]   + w10 * g_qv[off + i10]   + w01 * g_qv[off + i01]   + w11 * g_qv[off + i11];
        float u_val   = w00 * g_ulon[off + i00] + w10 * g_ulon[off + i10] + w01 * g_ulon[off + i01] + w11 * g_ulon[off + i11];
        float v_val   = w00 * g_vlat[off + i00] + w10 * g_vlat[off + i10] + w01 * g_vlat[off + i01] + w11 * g_vlat[off + i11];

        float A_mid = 0.5f * (g_A_half[kg] + g_A_half[kg + 1]);
        float B_mid = 0.5f * (g_B_half[kg] + g_B_half[kg + 1]);
        float lp00 = logf(fmaxf(A_mid + B_mid * ps00, 50.0f));
        float lp10 = logf(fmaxf(A_mid + B_mid * ps10, 50.0f));
        float lp01 = logf(fmaxf(A_mid + B_mid * ps01, 50.0f));
        float lp11 = logf(fmaxf(A_mid + B_mid * ps11, 50.0f));

        zg[kg]  = phi_val / GRAV;
        lpg[kg] = w00 * lp00 + w10 * lp10 + w01 * lp01 + w11 * lp11;
        Tg[kg]  = fmaxf(t_val, 150.0f);
        qg[kg]  = fmaxf(q_val, 1.0e-6f);
        ug[kg]  = u_val;
        vg[kg]  = v_val;
    }

    float c_rot = lam_cosa[col];
    float s_rot = lam_sina[col];
    float zs_l  = lam_zs[col];
    float fr_l  = lam_frland[col];

    // Interpolate bottom-up onto Regional eu12km 90 levels (kr = 0 surface .. nz_lam-1 top)
    int k_search = NZ - 1;
    float ps_lam = ps_g;
    float T_sfc_l = Tg[NZ - 1];
    float q_sfc_l = qg[NZ - 1];
    float u_sfc_l = ug[NZ - 1];
    float v_sfc_l = vg[NZ - 1];

    const float GAMMA_STD = 0.0065f;
    for (int kr = 0; kr < nz_lam; ++kr) {
        int out_idx = kr * n2d_lam + col;
        float zt = lam_z3d_w[out_idx];
        float pt, Tt, qt, ue, ve;

        if (zt <= zg[NZ - 1]) {
            // Below Global lowest mid-layer: hydrostatic extrapolation down to finer Copernicus valley/surface
            float dz_b = zg[NZ - 1] - zt;
            Tt = Tg[NZ - 1] + GAMMA_STD * dz_b;
            float Tv_mean = 0.5f * (Tg[NZ - 1] + Tt) * (1.0f + 0.608f * qg[NZ - 1]);
            pt = expf(lpg[NZ - 1] + (GRAV * dz_b) / (RD * fmaxf(Tv_mean, 180.0f)));
            qt = fminf(qg[NZ - 1], nest_qsat(Tt, pt));
            ue = ug[NZ - 1];
            ve = vg[NZ - 1];
        } else if (zt >= zg[0]) {
            pt = expf(lpg[0]);
            Tt = Tg[0];
            qt = qg[0];
            ue = ug[0];
            ve = vg[0];
        } else {
            // Advance k_search upward until zg[k_search] <= zt <= zg[k_search - 1]
            while (k_search > 1 && zt > zg[k_search - 1]) {
                k_search--;
            }
            int klo = k_search;
            int khi = k_search - 1;
            float dz_g = fmaxf(zg[khi] - zg[klo], 1.0f);
            float f = fminf(fmaxf((zt - zg[klo]) / dz_g, 0.0f), 1.0f);
            pt = expf((1.0f - f) * lpg[klo] + f * lpg[khi]);
            Tt = (1.0f - f) * Tg[klo] + f * Tg[khi];
            qt = fmaxf((1.0f - f) * qg[klo] + f * qg[khi], 1.0e-6f);
            ue = (1.0f - f) * ug[klo] + f * ug[khi];
            ve = (1.0f - f) * vg[klo] + f * vg[khi];
        }

        // Exact Regional Lambert wind rotation (grid_lbc.cu convention)
        float u_m = ue * c_rot - ve * s_rot;
        float v_m = ue * s_rot + ve * c_rot;

        out_u[out_idx]      = u_m;
        out_v[out_idx]      = v_m;
        out_theta[out_idx]  = Tt * powf(100000.0f / fmaxf(pt, 500.0f), KAPPA);
        out_pprime[out_idx] = pt - lam_pbase[out_idx];
        out_qv[out_idx]     = qt;

        if (kr == 0) {
            ps_lam  = pt;
            T_sfc_l = Tt;
            q_sfc_l = qt;
            u_sfc_l = u_m;
            v_sfc_l = v_m;
        }
    }

    // Surface skin / SST field (wet-masked over ocean to avoid 273.15 K land-fill bleed;
    // lapse-adjusted land-masked skin temperature over finer Copernicus terrain on land)
    float tg_l = ts_g;
    if (fr_l < 0.5f) {
        bool is_inland_lake = (zs_l > 15.0f) || (zs_l < -15.0f);
        if (is_inland_lake) {
            // Elevated/endorheic inland lakes & rivers (Czech/Alpine reservoirs, Great Lakes, Caspian):
            // blend local land surface & air temp for smooth thermal equilibrium (never ocean SST!)
            float ts_land_l = samp2d_masked(g_tsurf, true, ts_g);
            float h_land_l  = samp2d_masked(g_htopo, true, h_g);
            float ts_adj = ts_land_l + GAMMA_STD * (h_land_l - zs_l);
            tg_l = fminf(fmaxf(0.5f * ts_adj + 0.5f * T_sfc_l, 273.5f), 305.0f);
        } else {
            float water_t = (g_sst != nullptr)
                ? samp2d_masked(g_sst, false, -1.0f)
                : samp2d_masked(g_tsurf, false, -1.0f);
            if (water_t > 200.0f && water_t < 320.0f) {
                tg_l = water_t;
            } else {
                // Pure inland lake surrounded by Global land: smooth equilibrium instead of raw bare-land skin
                tg_l = fminf(fmaxf(0.5f * ts_g + 0.5f * T_sfc_l, 273.5f), 305.0f);
            }
        }
    } else {
        float ts_land = samp2d_masked(g_tsurf, true, ts_g);
        float h_land  = samp2d_masked(g_htopo, true, h_g);
        tg_l = fminf(fmaxf(ts_land + GAMMA_STD * (h_land - zs_l), 210.0f), 335.0f);
    }

    out_ps[col]   = ps_lam;
    out_tg[col]   = tg_l;
    out_t2m[col]  = T_sfc_l;
    out_qv2m[col] = q_sfc_l;
    out_u10m[col] = u_sfc_l;
    out_v10m[col] = v_sfc_l;
    out_sm[col]   = fminf(fmaxf(sm_g, 0.05f), 0.45f);
    out_snow[col] = sn_g;
}
"""


class GlobalNestLBCBridge:
    """GPU bridge exporting 90-level Global state as Regional eu12km LBC keyframes."""

    # Exact eu12km Lambert parameters matching Regional/src/domain_config.py
    NX = 500
    NY = 400
    NZ_LAM = 70
    HALO = 3
    TOP_SPONGE_LEVELS = 14
    REF_LAT = 49.325
    REF_LON = 6.152
    TRUELAT1 = 49.325
    TRUELAT2 = 49.325
    STAND_LON = 6.152

    def __init__(
        self,
        lbc_out_dir: str | Path,
        static_eu12km_path: Optional[str | Path] = None,
        global_src_dir: Optional[str | Path] = None,
        nbdy: int = 10,
        n_cube: int = 160,
        g_halo: int = 3,
        profile: str = "eu12km",
    ):
        self.profile = str(profile).strip().lower()
        global_root = Path(__file__).resolve().parent.parent
        # Load exact target Lambert grid parameters from Regional/src/domain_config.py
        if self.profile != "eu12km":
            import importlib.util as _ilu
            reg_root = global_root.parent / "Regional"
            if str(reg_root) not in sys.path:
                sys.path.insert(0, str(reg_root))
            _spec = _ilu.spec_from_file_location("_cznm_reg_dcfg", reg_root / "src" / "domain_config.py")
            _dcfg = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_dcfg)
            if self.profile not in _dcfg.PROFILES:
                raise ValueError(f"Unknown Regional nest profile '{self.profile}'. Available: {list(_dcfg.PROFILES.keys())}")
            _pcfg = _dcfg.PROFILES[self.profile]
            self.NX = int(_pcfg["nx"])
            self.NY = int(_pcfg["ny"])
            self.NZ_LAM = int(_pcfg["nz"])
            self.HALO = int(_pcfg["halo"])
            self.TOP_SPONGE_LEVELS = int(_pcfg["top_sponge_levels"])
            self.REF_LAT = float(_pcfg["ref_lat"])
            self.REF_LON = float(_pcfg["ref_lon"])
            self.TRUELAT1 = float(_pcfg["truelat1"])
            self.TRUELAT2 = float(_pcfg["truelat2"])
            self.STAND_LON = float(_pcfg["stand_lon"])
            _static_fname = str(_pcfg["static_filename"])
        else:
            _static_fname = "static_eu12km.npz"

        self.lbc_out_dir = Path(lbc_out_dir)
        self.lbc_out_dir.mkdir(parents=True, exist_ok=True)
        self.nbdy = int(nbdy)
        self.n_cube = int(n_cube)
        self.g_halo = int(g_halo)
        self.g_stride = self.n_cube + 2 * self.g_halo
        self.total_2d_g = 6 * self.g_stride * self.g_stride

        self.nx_stride = self.NX + 2 * self.HALO
        self.ny_stride = self.NY + 2 * self.HALO
        self.n2d_lam = self.nx_stride * self.ny_stride
        self.n3d_lam = self.NZ_LAM * self.n2d_lam

        self.global_src_dir = Path(global_src_dir) if global_src_dir else (global_root / "src")
        if static_eu12km_path is None:
            static_eu12km_path = global_root.parent / "Regional" / "data" / "static" / _static_fname
        self.static_path = Path(static_eu12km_path)
        if not self.static_path.exists():
            raise FileNotFoundError(
                f"Missing {self.profile.upper()} static file: {self.static_path}. "
                f"Run: $env:CZNM_PROFILE='{self.profile}'; python Regional/src/build_static_copernicus.py; python Regional/src/build_static_land_soil.py"
            )

        self._load_static_and_precompute()
        self._compile_cuda()
        self.exported_hours: list[int] = []

    def _load_static_and_precompute(self) -> None:
        with np.load(self.static_path) as st:
            lat_deg = np.ascontiguousarray(st["lat"], dtype=np.float64).reshape(self.n2d_lam)
            lon_deg = np.ascontiguousarray(st["lon"], dtype=np.float64).reshape(self.n2d_lam)
            zs = np.ascontiguousarray(st["zs"], dtype=np.float32).reshape(self.n2d_lam)
            fr_land = np.ascontiguousarray(st["fr_land"], dtype=np.float32).reshape(self.n2d_lam)
            z3d_raw = np.ascontiguousarray(st["z_3d_w"], dtype=np.float32)
            self.NZ_LAM = int(z3d_raw.size // self.n2d_lam)
            self.n3d_lam = self.NZ_LAM * self.n2d_lam
            z3d_w = z3d_raw.reshape((self.NZ_LAM, self.n2d_lam))

        # Exact Lambert convergence angle alpha = n_cone * (lon - stand_lon)
        n_cone = np.sin(np.deg2rad(self.TRUELAT1))
        dlon = ((lon_deg - self.STAND_LON + 180.0) % 360.0) - 180.0
        alpha = n_cone * np.deg2rad(dlon)
        cosa = np.cos(alpha).astype(np.float32)
        sina = np.sin(alpha).astype(np.float32)

        # Exact Regional hydrostatic base state (matching regen_lbc.py / lbc_pipeline.py)
        T0, GAMMA, Z_TROP, P_REF = 288.15, 0.0065, 11000.0, 100000.0
        GRAV, RD, CP = 9.80616, 287.04, 1004.64
        T_TROP = T0 - GAMMA * Z_TROP
        EXP = GRAV / (RD * GAMMA)
        P_TROP = P_REF * (T_TROP / T0) ** EXP  # Exact continuous 1000 hPa ref (~22336.1 Pa; prevents +2.96 hPa cliff at 11 km)
        KAPPA = RD / CP

        p_base = np.where(
            z3d_w <= Z_TROP,
            P_REF * (1.0 - GAMMA * z3d_w / T0) ** EXP,
            P_TROP * np.exp(-GRAV * (z3d_w - Z_TROP) / (RD * T_TROP)),
        ).astype(np.float32)
        t_base = np.where(z3d_w <= Z_TROP, T0 - GAMMA * z3d_w, T_TROP).astype(np.float32)
        th_base = (t_base * (P_REF / p_base) ** KAPPA).astype(np.float32)

        self.p_base_np = p_base
        self.th_base_np = th_base

        # Davies cosine weights [NY, NX] + packed rim column indices
        jj, ii = np.meshgrid(np.arange(self.NY), np.arange(self.NX), indexing="ij")
        d_edge = np.minimum(np.minimum(ii, self.NX - 1 - ii), np.minimum(jj, self.NY - 1 - jj))
        davies = np.where(
            d_edge == 0,
            1.0,
            np.where(d_edge < self.nbdy, 0.5 * (1.0 + np.cos(np.pi * d_edge / float(self.nbdy))), 0.0),
        ).astype(np.float32)
        self.davies_np = davies

        rim_mask = np.ones((self.ny_stride, self.nx_stride), dtype=bool)
        rim_mask[self.HALO : self.HALO + self.NY, self.HALO : self.HALO + self.NX] = (davies > 0.0)
        self.rim_cols = np.flatnonzero(rim_mask.ravel()).astype(np.int32)
        self.top_k0 = self.NZ_LAM - self.TOP_SPONGE_LEVELS

        # Precompute cubed-sphere bilinear lookup indices matching post_interp.cu
        lat_r = np.deg2rad(lat_deg)
        lon_r = np.deg2rad(lon_deg)
        cl = np.cos(lat_r)
        x = cl * np.cos(lon_r)
        y = cl * np.sin(lon_r)
        z = np.sin(lat_r)
        ax, ay, az = np.abs(x), np.abs(y), np.abs(z)

        p = np.zeros(self.n2d_lam, dtype=np.int32)
        X = np.zeros(self.n2d_lam, dtype=np.float64)
        Y = np.zeros(self.n2d_lam, dtype=np.float64)

        mx = (ax >= ay) & (ax >= az)
        my = (~mx) & (ay >= az)
        mz = (~mx) & (~my)

        m0 = mx & (x > 0.0)
        m2 = mx & (x <= 0.0)
        p[m0], X[m0], Y[m0] = 0, y[m0] / x[m0], z[m0] / x[m0]
        p[m2], X[m2], Y[m2] = 2, y[m2] / x[m2], -z[m2] / x[m2]

        m1 = my & (y > 0.0)
        m3 = my & (y <= 0.0)
        p[m1], X[m1], Y[m1] = 1, -x[m1] / y[m1], z[m1] / y[m1]
        p[m3], X[m3], Y[m3] = 3, -x[m3] / y[m3], -z[m3] / y[m3]

        m4 = mz & (z > 0.0)
        m5 = mz & (z <= 0.0)
        p[m4], X[m4], Y[m4] = 4, y[m4] / z[m4], -x[m4] / z[m4]
        p[m5], X[m5], Y[m5] = 5, -y[m5] / z[m5], -x[m5] / z[m5]

        d_ang = (0.5 * np.pi) / float(self.n_cube)
        fi = (np.arctan(X) + 0.25 * np.pi) / d_ang - 0.5
        fj = (np.arctan(Y) + 0.25 * np.pi) / d_ang - 0.5
        i0 = np.floor(fi).astype(np.int32)
        j0 = np.floor(fj).astype(np.int32)
        wi = (fi - i0).astype(np.float32)
        wj = (fj - j0).astype(np.float32)

        def cs_idx2d(pi, ii_c, jj_c):
            return (pi * self.g_stride * self.g_stride + (jj_c + self.g_halo) * self.g_stride + (ii_c + self.g_halo)).astype(np.int32)

        self.d_idx00 = cp.asarray(cs_idx2d(p, i0, j0))
        self.d_idx10 = cp.asarray(cs_idx2d(p, i0 + 1, j0))
        self.d_idx01 = cp.asarray(cs_idx2d(p, i0, j0 + 1))
        self.d_idx11 = cp.asarray(cs_idx2d(p, i0 + 1, j0 + 1))
        self.d_w00 = cp.asarray(((1.0 - wi) * (1.0 - wj)).astype(np.float32))
        self.d_w10 = cp.asarray((wi * (1.0 - wj)).astype(np.float32))
        self.d_w01 = cp.asarray(((1.0 - wi) * wj).astype(np.float32))
        self.d_w11 = cp.asarray((wi * wj).astype(np.float32))

        self.d_lam_z3dw = cp.asarray(z3d_w.ravel())
        self.d_lam_pbase = cp.asarray(p_base.ravel())
        self.d_lam_zs = cp.asarray(zs)
        self.d_lam_frland = cp.asarray(fr_land)
        self.d_lam_cosa = cp.asarray(cosa)
        self.d_lam_sina = cp.asarray(sina)

    def _compile_cuda(self) -> None:
        defines = (
            f"-DN_CUBE_CONFIG={self.n_cube}",
            "-DNZ_CONFIG=90",
        )
        self.mod = compile_raw_module(NEST_BRIDGE_CUDA, include_dirs=(self.global_src_dir,), defines=defines)
        self.k_lbc = self.mod.get_function("kernel_global_to_lambert_lbc")

        post_mod = compile_raw_module_file(
            self.global_src_dir / "post_interp.cu",
            include_dirs=(self.global_src_dir,),
            defines=defines,
        )
        self.k_reconstruct_wind = post_mod.get_function("reconstruct_wind_kernel")

    def export_frame(
        self,
        fhour: int,
        d_ps,
        d_h_topo,
        d_tsurf,
        d_sst,
        d_smoist,
        d_snow_water,
        d_phi,
        d_temp,
        d_qv,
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
        d_ulon_scratch=None,
        d_vlat_scratch=None,
        d_tsoil=None,
        d_landmask=None,
    ) -> float:
        """Interpolate Global 90-level GPU state onto EU-12km Lambert grid and save lbc_t{hhh:03d}.npz."""
        t0 = time.perf_counter()
        nz_g = int(d_A_half.size) - 1
        blocks_3d = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, nz_g * 6)
        blocks_2d = ((self.n_cube + 15) // 16, (self.n_cube + 15) // 16, 6)
        th2 = (16, 16)

        # Earth-relative wind reconstruction (reuse caller's dead RK3 scratch when provided)
        _own_uv = (d_ulon_scratch is None) or (d_vlat_scratch is None)
        d_ulon = cp.empty(nz_g * self.total_2d_g, dtype=cp.float32) if _own_uv else d_ulon_scratch
        d_vlat = cp.empty(nz_g * self.total_2d_g, dtype=cp.float32) if _own_uv else d_vlat_scratch
        self.k_reconstruct_wind(
            blocks_3d, th2,
            (d_ua, d_ub, d_g11_inv, d_g22_inv, d_g12_inv, d_lon, d_lat, d_ulon, d_vlat, np.int32(nz_g)),
        )
        # Ensure halos are fresh for bilinear sampling across cubed-sphere panel edges
        blocks_3d_halo = ((self.g_stride + 15) // 16, (self.g_stride + 15) // 16, nz_g * 6)
        blocks_2d_halo = ((self.g_stride + 15) // 16, (self.g_stride + 15) // 16, 6)
        halo_scalar_3d_k(blocks_3d_halo, th2, (d_ulon, np.int32(nz_g)))
        halo_scalar_3d_k(blocks_3d_halo, th2, (d_vlat, np.int32(nz_g)))
        halo_scalar_3d_k(blocks_3d_halo, th2, (d_temp, np.int32(nz_g)))
        halo_scalar_3d_k(blocks_3d_halo, th2, (d_phi, np.int32(nz_g)))
        halo_scalar_3d_k(blocks_3d_halo, th2, (d_qv, np.int32(nz_g)))
        halo_scalar_3d_k(blocks_2d_halo, th2, (d_ps, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, th2, (d_h_topo, np.int32(1)))
        halo_scalar_3d_k(blocks_2d_halo, th2, (d_tsurf, np.int32(1)))
        if d_sst is not None:
            halo_scalar_3d_k(blocks_2d_halo, th2, (d_sst, np.int32(1)))
        if d_landmask is not None:
            halo_scalar_3d_k(blocks_2d_halo, th2, (d_landmask, np.int32(1)))
        if d_snow_water is not None:
            halo_scalar_3d_k(blocks_2d_halo, th2, (d_snow_water, np.int32(1)))
        if d_smoist is not None:
            n_sm_lay = max(1, int(d_smoist.size) // self.total_2d_g)
            for kl in range(n_sm_lay):
                halo_scalar_3d_k(blocks_2d_halo, th2, (d_smoist[kl * self.total_2d_g : (kl + 1) * self.total_2d_g], np.int32(1)))

        d_out_u = cp.empty(self.n3d_lam, dtype=cp.float32)
        d_out_v = cp.empty(self.n3d_lam, dtype=cp.float32)
        d_out_th = cp.empty(self.n3d_lam, dtype=cp.float32)
        d_out_pp = cp.empty(self.n3d_lam, dtype=cp.float32)
        d_out_qv = cp.empty(self.n3d_lam, dtype=cp.float32)

        d_out_ps = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_tg = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_t2m = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_qv2m = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_u10m = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_v10m = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_sm = cp.empty(self.n2d_lam, dtype=cp.float32)
        d_out_sn = cp.empty(self.n2d_lam, dtype=cp.float32)

        n_blocks_1d = ((self.n2d_lam + 255) // 256,)
        self.k_lbc(
            n_blocks_1d, (256,),
            (
                self.d_idx00, self.d_idx10, self.d_idx01, self.d_idx11,
                self.d_w00, self.d_w10, self.d_w01, self.d_w11,
                self.d_lam_z3dw, self.d_lam_pbase, self.d_lam_zs, self.d_lam_frland,
                self.d_lam_cosa, self.d_lam_sina,
                d_ps, d_h_topo, d_tsurf,
                d_sst if d_sst is not None else np.uintp(0),
                d_smoist if d_smoist is not None else np.uintp(0),
                d_snow_water if d_snow_water is not None else np.uintp(0),
                d_landmask if d_landmask is not None else np.uintp(0),
                d_phi, d_temp, d_qv, d_ulon, d_vlat, d_A_half, d_B_half,
                d_out_u, d_out_v, d_out_th, d_out_pp, d_out_qv,
                d_out_ps, d_out_tg, d_out_t2m, d_out_qv2m, d_out_u10m, d_out_v10m, d_out_sm, d_out_sn,
                np.int32(self.n2d_lam), np.int32(self.NZ_LAM), np.int32(self.total_2d_g),
            ),
        )
        cp.cuda.Stream.null.synchronize()

        out_path = self.lbc_out_dir / f"lbc_t{int(fhour):03d}.npz"
        ps_np = cp.asnumpy(d_out_ps).reshape((self.ny_stride, self.nx_stride))
        tg_np = cp.asnumpy(d_out_tg).reshape((self.ny_stride, self.nx_stride))

        if int(fhour) == 0:
            # Smooth 31 km coarse-grid shoreline bleed strictly inside elevated/endorheic inland lakes
            # (leaves open ocean and land 100% untouched; prevents 0 C shoreline / +10 C interior steps)
            _fl_2d = cp.asnumpy(self.d_lam_frland).reshape((self.ny_stride, self.nx_stride))
            _zs_2d = cp.asnumpy(self.d_lam_zs).reshape((self.ny_stride, self.nx_stride))
            _lake_mask = (_fl_2d < 0.5) & ((_zs_2d > 10.0) | (_zs_2d < -15.0))
            if int(_lake_mask.sum()) >= 25:
                from scipy.ndimage import gaussian_filter
                _m_f = _lake_mask.astype(np.float32)
                _num = gaussian_filter(tg_np * _m_f, sigma=3.0, mode="nearest")
                _den = gaussian_filter(_m_f, sigma=3.0, mode="nearest")
                tg_np[_lake_mask] = np.clip(_num[_lake_mask] / np.maximum(_den[_lake_mask], 1.0e-5), 273.15, 310.0)
                d_out_tg[:] = cp.asarray(tg_np.ravel(), dtype=cp.float32)

            u_np = cp.asnumpy(d_out_u).reshape((self.NZ_LAM, self.ny_stride, self.nx_stride))
            v_np = cp.asnumpy(d_out_v).reshape((self.NZ_LAM, self.ny_stride, self.nx_stride))
            th_np = cp.asnumpy(d_out_th).reshape((self.NZ_LAM, self.ny_stride, self.nx_stride))
            pp_np = cp.asnumpy(d_out_pp).reshape((self.NZ_LAM, self.ny_stride, self.nx_stride))
            qv_np = cp.asnumpy(d_out_qv).reshape((self.NZ_LAM, self.ny_stride, self.nx_stride))
            t2m_np = cp.asnumpy(d_out_t2m).reshape((self.ny_stride, self.nx_stride))
            qv2m_np = cp.asnumpy(d_out_qv2m).reshape((self.ny_stride, self.nx_stride))
            u10m_np = cp.asnumpy(d_out_u10m).reshape((self.ny_stride, self.nx_stride))
            v10m_np = cp.asnumpy(d_out_v10m).reshape((self.ny_stride, self.nx_stride))
            sm_np = cp.asnumpy(d_out_sm).reshape((self.ny_stride, self.nx_stride))
            sn_np = cp.asnumpy(d_out_sn).reshape((self.ny_stride, self.nx_stride))

            # Construct land-masked 6-layer soil temperature & moisture profiles
            # (Regional SOIL_Z_MID = [0.01, 0.05, 0.15, 0.37, 0.81, 1.60] m from Global [0.05, 0.25, 0.70, 1.50] m)
            def _land_masked_2d(field_g):
                if d_landmask is not None:
                    lm00 = (d_landmask[self.d_idx00] >= 0.5).astype(cp.float32)
                    lm10 = (d_landmask[self.d_idx10] >= 0.5).astype(cp.float32)
                    lm01 = (d_landmask[self.d_idx01] >= 0.5).astype(cp.float32)
                    lm11 = (d_landmask[self.d_idx11] >= 0.5).astype(cp.float32)
                    w00m, w10m, w01m, w11m = self.d_w00 * lm00, self.d_w10 * lm10, self.d_w01 * lm01, self.d_w11 * lm11
                    wsum = w00m + w10m + w01m + w11m
                    raw = (self.d_w00 * field_g[self.d_idx00] + self.d_w10 * field_g[self.d_idx10]
                           + self.d_w01 * field_g[self.d_idx01] + self.d_w11 * field_g[self.d_idx11])
                    masked = (w00m * field_g[self.d_idx00] + w10m * field_g[self.d_idx10]
                              + w01m * field_g[self.d_idx01] + w11m * field_g[self.d_idx11]) / cp.maximum(wsum, cp.float32(1e-5))
                    return cp.where(wsum > 1e-5, masked, raw)
                return (self.d_w00 * field_g[self.d_idx00] + self.d_w10 * field_g[self.d_idx10]
                        + self.d_w01 * field_g[self.d_idx01] + self.d_w11 * field_g[self.d_idx11])

            z_dst = np.array([0.01, 0.05, 0.15, 0.37, 0.81, 1.60], dtype=np.float32)
            if d_tsoil is not None:
                for kl in range(4):
                    halo_scalar_3d_k(blocks_2d_halo, th2, (d_tsoil[kl * self.total_2d_g : (kl + 1) * self.total_2d_g], np.int32(1)))
                h_g_lam = _land_masked_2d(d_h_topo)
                dz_topo = self.d_lam_zs - h_g_lam
                tsoil_g = np.empty((4, self.ny_stride, self.nx_stride), dtype=np.float32)
                for kl in range(4):
                    sl_g = d_tsoil[kl * self.total_2d_g : (kl + 1) * self.total_2d_g]
                    ts_lam = _land_masked_2d(sl_g)
                    ts_lam = cp.where(self.d_lam_frland >= 0.5, ts_lam - cp.float32(0.0060) * dz_topo, d_out_tg)
                    tsoil_g[kl] = cp.asnumpy(cp.clip(ts_lam, 220.0, 330.0)).reshape((self.ny_stride, self.nx_stride))

                z_src = np.array([0.0, 0.05, 0.25, 0.70, 1.50], dtype=np.float32)
                t_stack = np.concatenate([tg_np[None, :, :], tsoil_g], axis=0)  # (5, ny, nx)
                soil_t = np.empty((6, self.ny_stride, self.nx_stride), dtype=np.float32)
                for k_out, zd in enumerate(z_dst):
                    if zd <= z_src[0]:
                        soil_t[k_out] = t_stack[0]
                    elif zd >= z_src[-1]:
                        soil_t[k_out] = t_stack[-1]
                    else:
                        hi = int(np.searchsorted(z_src, zd))
                        lo = hi - 1
                        w = float((zd - z_src[lo]) / (z_src[hi] - z_src[lo]))
                        soil_t[k_out] = (1.0 - w) * t_stack[lo] + w * t_stack[hi]
            else:
                soil_t = np.repeat(tg_np[None, :, :], 6, axis=0).astype(np.float32)

            if d_smoist is not None and int(d_smoist.size) >= 4 * self.total_2d_g:
                z_sm_src = np.array([0.05, 0.25, 0.70, 1.50], dtype=np.float32)
                sm_g_4 = np.empty((4, self.ny_stride, self.nx_stride), dtype=np.float32)
                for kl in range(4):
                    sl_m = d_smoist[kl * self.total_2d_g : (kl + 1) * self.total_2d_g]
                    sm_lam = cp.clip(_land_masked_2d(sl_m), 0.05, 0.45)
                    sm_g_4[kl] = cp.asnumpy(sm_lam).reshape((self.ny_stride, self.nx_stride))
                soil_m = np.empty((6, self.ny_stride, self.nx_stride), dtype=np.float32)
                for k_out, zd in enumerate(z_dst):
                    if zd <= z_sm_src[0]:
                        soil_m[k_out] = sm_g_4[0]
                    elif zd >= z_sm_src[-1]:
                        soil_m[k_out] = sm_g_4[-1]
                    else:
                        hi = int(np.searchsorted(z_sm_src, zd))
                        lo = hi - 1
                        w = float((zd - z_sm_src[lo]) / (z_sm_src[hi] - z_sm_src[lo]))
                        soil_m[k_out] = (1.0 - w) * sm_g_4[lo] + w * sm_g_4[hi]
            else:
                soil_m = np.repeat(sm_np[None, :, :], 6, axis=0).astype(np.float32)

            np.savez(
                out_path,
                u=u_np,
                v=v_np,
                theta=th_np,
                p_prime=pp_np,
                qv=qv_np,
                p_base=self.p_base_np.reshape((self.NZ_LAM, self.ny_stride, self.nx_stride)),
                theta_base=self.th_base_np.reshape((self.NZ_LAM, self.ny_stride, self.nx_stride)),
                davies_weights=self.davies_np,
                ps=ps_np,
                tg=tg_np,
                t2m=t2m_np,
                qv2m=qv2m_np,
                u10m=u10m_np,
                v10m=v10m_np,
                soil_t=soil_t,
                soil_m=soil_m,
                snow_we=sn_np,
                fhour=np.int32(fhour),
                valid_sec=np.float64(fhour * 3600.0),
            )
        else:
            # Compact pre-packed rim + top sponge (~66 MB vs 352 MB full 3D)
            d_rim_idx = cp.asarray(self.rim_cols, dtype=cp.int32)
            def _pack_rim(d3):
                return cp.asnumpy(d3.reshape((self.NZ_LAM, self.n2d_lam))[:, d_rim_idx]).ravel().astype(np.float32)

            top_off = self.top_k0 * self.n2d_lam
            np.savez(
                out_path,
                u_rim=_pack_rim(d_out_u),
                v_rim=_pack_rim(d_out_v),
                th_rim=_pack_rim(d_out_th),
                pp_rim=_pack_rim(d_out_pp),
                qv_rim=_pack_rim(d_out_qv),
                u_top=cp.asnumpy(d_out_u[top_off:]).astype(np.float32),
                v_top=cp.asnumpy(d_out_v[top_off:]).astype(np.float32),
                ps=ps_np,
                tg=tg_np,
                fhour=np.int32(fhour),
                valid_sec=np.float64(fhour * 3600.0),
            )
            del d_rim_idx

        if _own_uv:
            del d_ulon, d_vlat
        del d_out_u, d_out_v, d_out_th, d_out_pp, d_out_qv
        del d_out_ps, d_out_tg, d_out_t2m, d_out_qv2m, d_out_u10m, d_out_v10m, d_out_sm, d_out_sn
        cp.get_default_memory_pool().free_all_blocks()
        self.exported_hours.append(int(fhour))
        return time.perf_counter() - t0

    def close(self) -> None:
        """Release GPU lookup tables before launching offline Regional subprocess."""
        for attr in (
            "d_idx00", "d_idx10", "d_idx01", "d_idx11",
            "d_w00", "d_w10", "d_w01", "d_w11",
            "d_lam_z3dw", "d_lam_pbase", "d_lam_zs", "d_lam_frland",
            "d_lam_cosa", "d_lam_sina",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        cp.get_default_memory_pool().free_all_blocks()


def launch_eu12km_nest(
    lbc_dir: str | Path,
    date_str: str,
    init_str: str = "00",
    hours: int = 168,
    out_interval_min: int = 60,
    out_dir: Optional[str | Path] = None,
    wrfweb: bool = False,
    compact: bool = False,
    verify: bool = False,
    da: bool = False,
    nest_ce3km: bool = False,
    nest_ce3km_hours: int = 72,
    nest_ce3km_da: bool = False,
    nest_ce3km_wrfweb: bool = False,
    nest_ce3km_verify: bool = False,
    delete_nc: bool = False,
    profile: str = "eu12km",
) -> int:
    """Invoke Regional offline 1-way nest subprocess (eu9km/eu12km) after Global finishes."""
    profile = str(profile).strip().lower()
    regional_root = Path(__file__).resolve().parent.parent.parent / "Regional"
    run_script = regional_root / "run_forecast.py"
    if not run_script.exists():
        raise FileNotFoundError(f"Regional driver not found: {run_script}")

    cmd = [
        sys.executable,
        str(run_script),
        "--profile", profile,
        "--lbc_source", "global_nest",
        "--date", str(date_str),
        "--init", str(init_str),
        "--hours", str(int(hours)),
        "--out_interval_min", str(int(out_interval_min)),
        "--lbc_dir", str(lbc_dir),
    ]
    if out_dir is not None:
        cmd.extend(["--out_dir", str(out_dir)])
    if da:
        cmd.append("--da")
    if wrfweb:
        cmd.append("--wrfweb")
    if compact:
        cmd.append("--compact")
    if verify:
        cmd.append("--verify")
    if delete_nc:
        cmd.append("--delete_nc_after_export")
    if nest_ce3km:
        cmd.extend(["--nest_ce3km", "--nest_ce3km_hours", str(int(nest_ce3km_hours))])
        if nest_ce3km_da:
            cmd.append("--nest_ce3km_da")
        if nest_ce3km_wrfweb:
            cmd.append("--nest_ce3km_wrfweb")
        if nest_ce3km_verify:
            cmd.append("--nest_ce3km_verify")

    env = os.environ.copy()
    env["CZNM_PROFILE"] = profile
    print("\n" + "=" * 84)
    print(f" [Offline Nest] Launching {profile.upper()} for {hours}h ({out_interval_min}-min output)...")
    print(f" Command: {' '.join(cmd)}")
    print("=" * 84)
    proc = subprocess.run(cmd, cwd=str(regional_root), env=env)
    return int(proc.returncode)
