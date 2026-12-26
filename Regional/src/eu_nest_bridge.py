"""CZ-NM Regional EU-12km -> CE-3km Offline 1-Way Nesting Bridge.

Interpolates live EU-12km (500 x 400 x 70, dx = 12 km) GPU prognostic fields directly onto
the upright CE-3km Lambert Conformal grid (700 x 600 x 70, dx = 3 km, stand_lon = 11.074 E)
on GPU, rotating horizontal winds cleanly between the two Lambert projections and writing
Regional-native lbc_t{hhh:03d}.npz keyframes (full 3D + 6-layer soil/snow at t=0, compact
pre-packed Davies rim + upper Rayleigh sponge + 2D surface at hourly t > 0).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import cupy as cp
import numpy as np


EU_TO_CE3KM_CUDA = r"""
#include "common.cuh"

__device__ inline float nest3_qsat(float T, float p) {
    float Tc = fminf(fmaxf(T - 273.15f, -80.0f), 50.0f);
    float es = 611.2f * expf((17.67f * Tc) / (Tc + 243.5f));
    es = fminf(es, 0.5f * p);
    return (0.622f * es) / fmaxf(p - 0.378f * es, 1.0f);
}

extern "C" __global__ void kernel_eu12_to_ce3_lbc(
    // Precomputed bilinear lookup into EU-12km [NY_P_STRIDE, NX_P_STRIDE]
    const int*   __restrict__ p_idx00,
    const int*   __restrict__ p_idx10,
    const int*   __restrict__ p_idx01,
    const int*   __restrict__ p_idx11,
    const float* __restrict__ p_w00,
    const float* __restrict__ p_w10,
    const float* __restrict__ p_w01,
    const float* __restrict__ p_w11,
    const int*   __restrict__ p_nn_land,   // Nearest parent land cell (nullable)
    const int*   __restrict__ p_nn_water,  // Nearest parent water cell (nullable)
    const float* __restrict__ rot_cos,     // cos(theta_child - theta_parent)
    const float* __restrict__ rot_sin,     // sin(theta_child - theta_parent)
    // Child CE-3km static geometry
    const float* __restrict__ c_z3d_w,     // [NZ_C, N2D_C]
    const float* __restrict__ c_pbase,     // [NZ_C, N2D_C]
    const float* __restrict__ c_thbase,    // [NZ_C, N2D_C]
    const float* __restrict__ c_zs,        // [N2D_C]
    const float* __restrict__ c_frland,    // [N2D_C]
    // Parent EU-12km GPU state [NZ_P, N2D_P] & [N2D_P]
    const float* __restrict__ p_z3d_w,
    const float* __restrict__ p_pbase,
    const float* __restrict__ p_pprime,
    const float* __restrict__ p_theta,
    const float* __restrict__ p_qv,
    const float* __restrict__ p_u,
    const float* __restrict__ p_v,
    const float* __restrict__ p_zs,
    const float* __restrict__ p_frland,    // Parent land fraction (nullable)
    const float* __restrict__ p_tsk,
    const float* __restrict__ p_t2m,
    // Output Child CE-3km 3D [NZ_C, N2D_C] & 2D [N2D_C]
    float* __restrict__ out_u,
    float* __restrict__ out_v,
    float* __restrict__ out_theta,
    float* __restrict__ out_pprime,
    float* __restrict__ out_qv,
    float* __restrict__ out_ps,
    float* __restrict__ out_tg,
    float* __restrict__ out_t2m,
    int n2d_c,
    int nz_c,
    int n2d_p,
    int nz_p
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n2d_c) return;

    int i00 = p_idx00[col];
    int i10 = p_idx10[col];
    int i01 = p_idx01[col];
    int i11 = p_idx11[col];
    float w00 = p_w00[col];
    float w10 = p_w10[col];
    float w01 = p_w01[col];
    float w11 = p_w11[col];

    auto samp2d = [&](const float* arr) -> float {
        return w00 * arr[i00] + w10 * arr[i10] + w01 * arr[i01] + w11 * arr[i11];
    };

    float fr_c = c_frland[col];
    bool want_land = (fr_c >= 0.5f);

    // Coastal-safe wet/dry masked surface sampler (prevents land/sea SST bleed)
    auto samp2d_coastal = [&](const float* arr) -> float {
        if (p_frland == nullptr) return samp2d(arr);
        float m00 = ((p_frland[i00] >= 0.5f) == want_land) ? w00 : 0.0f;
        float m10 = ((p_frland[i10] >= 0.5f) == want_land) ? w10 : 0.0f;
        float m01 = ((p_frland[i01] >= 0.5f) == want_land) ? w01 : 0.0f;
        float m11 = ((p_frland[i11] >= 0.5f) == want_land) ? w11 : 0.0f;
        float wsum = m00 + m10 + m01 + m11;
        if (wsum > 1.0e-5f) {
            return (m00 * arr[i00] + m10 * arr[i10] + m01 * arr[i01] + m11 * arr[i11]) / wsum;
        }
        const int* nn_tbl = want_land ? p_nn_land : p_nn_water;
        if (nn_tbl != nullptr) {
            int inn = nn_tbl[col];
            if (inn >= 0 && inn < n2d_p) return arr[inn];
        }
        return samp2d(arr);
    };

    float zs_p  = samp2d(p_zs);
    float tsk_p = samp2d_coastal(p_tsk);
    float t2m_p = (p_t2m != nullptr) ? samp2d_coastal(p_t2m) : tsk_p;

    // Sample full parent column (bottom-up: kp = 0 surface .. nz_p-1 top)
    float zp[NZ], lpp[NZ], Tp[NZ], qp[NZ], up[NZ], vp[NZ];
    for (int kp = 0; kp < nz_p; ++kp) {
        int off = kp * n2d_p;
        float z_v  = w00 * p_z3d_w[off + i00] + w10 * p_z3d_w[off + i10] + w01 * p_z3d_w[off + i01] + w11 * p_z3d_w[off + i11];
        float pb_v = w00 * p_pbase[off + i00] + w10 * p_pbase[off + i10] + w01 * p_pbase[off + i01] + w11 * p_pbase[off + i11];
        float pp_v = w00 * p_pprime[off + i00] + w10 * p_pprime[off + i10] + w01 * p_pprime[off + i01] + w11 * p_pprime[off + i11];
        float th_v = w00 * p_theta[off + i00] + w10 * p_theta[off + i10] + w01 * p_theta[off + i01] + w11 * p_theta[off + i11];
        float q_v  = w00 * p_qv[off + i00]    + w10 * p_qv[off + i10]    + w01 * p_qv[off + i01]    + w11 * p_qv[off + i11];
        float u_v  = w00 * p_u[off + i00]     + w10 * p_u[off + i10]     + w01 * p_u[off + i01]     + w11 * p_u[off + i11];
        float v_v  = w00 * p_v[off + i00]     + w10 * p_v[off + i10]     + w01 * p_v[off + i01]     + w11 * p_v[off + i11];

        float ptot = fmaxf(pb_v + pp_v, 100.0f);
        zp[kp]  = z_v;
        lpp[kp] = logf(ptot);
        Tp[kp]  = fmaxf(th_v * powf(ptot / P_REF, KAPPA), 150.0f);
        qp[kp]  = fmaxf(q_v, 1.0e-6f);
        up[kp]  = u_v;
        vp[kp]  = v_v;
    }

    float c_rel = rot_cos[col];
    float s_rel = rot_sin[col];
    float zs_c  = c_zs[col];
    const float GAMMA_STD = 0.0065f;

    // Interpolate T, qv, u, v bottom-up onto Child CE-3km levels
    float zc_arr[NZ], Tc_arr[NZ], qc_arr[NZ];
    int k_search = 0;
    float ps_c = expf(lpp[0]);
    for (int kc = 0; kc < nz_c; ++kc) {
        int out_idx = kc * n2d_c + col;
        float zt = c_z3d_w[out_idx];
        float pt, Tt, qt, u_p, v_p;

        if (zt <= zp[0]) {
            // Child 3 km valley lies deeper than 12 km terrain: smooth polytropic hydrostatic extrapolation
            float dz_b = zp[0] - zt;
            Tt = Tp[0] + GAMMA_STD * dz_b;
            float Tv_mean = 0.5f * (Tp[0] + Tt) * (1.0f + 0.608f * qp[0]);
            pt = expf(lpp[0] + (GRAV * dz_b) / (RD * fmaxf(Tv_mean, 180.0f)));
            qt = fminf(qp[0], nest3_qsat(Tt, pt));
            u_p = up[0];
            v_p = vp[0];
        } else if (zt >= zp[nz_p - 1]) {
            pt  = expf(lpp[nz_p - 1]);
            Tt  = Tp[nz_p - 1];
            qt  = qp[nz_p - 1];
            u_p = up[nz_p - 1];
            v_p = vp[nz_p - 1];
        } else {
            while (k_search < nz_p - 2 && zt > zp[k_search + 1]) {
                k_search++;
            }
            int klo = k_search;
            int khi = k_search + 1;
            float dz_p = fmaxf(zp[khi] - zp[klo], 1.0f);
            float f = fminf(fmaxf((zt - zp[klo]) / dz_p, 0.0f), 1.0f);
            pt  = expf((1.0f - f) * lpp[klo] + f * lpp[khi]);
            Tt  = (1.0f - f) * Tp[klo] + f * Tp[khi];
            qt  = fmaxf((1.0f - f) * qp[klo] + f * qp[khi], 1.0e-6f);
            u_p = (1.0f - f) * up[klo] + f * up[khi];
            v_p = (1.0f - f) * vp[klo] + f * vp[khi];
        }

        // Exact relative Lambert wind rotation (parent grid -> child grid)
        out_u[out_idx]  = u_p * c_rel - v_p * s_rel;
        out_v[out_idx]  = u_p * s_rel + v_p * c_rel;
        out_qv[out_idx] = qt;

        zc_arr[kc] = zt;
        Tc_arr[kc] = Tt;
        qc_arr[kc] = qt;
        if (kc == 0) {
            ps_c = pt;
        }
    }

    // Exact discrete compressible moist hydrostatic rebalance matching dycore_rk3_hevi.cu (incl. hyd_base_corr!)
    // Eliminates initial acoustic shock & hourly boundary pressure-gradient discontinuities.
    float pp_cur = ps_c - c_pbase[col];
    {
        float pb0 = c_pbase[col];
        float pt0 = fmaxf(pb0 + pp_cur, 500.0f);
        out_pprime[col] = pp_cur;
        out_theta[col]  = Tc_arr[0] * powf(P_REF / pt0, KAPPA);
    }
    for (int kc = 0; kc < nz_c - 1; ++kc) {
        int id0 = kc * n2d_c + col;
        int id1 = (kc + 1) * n2d_c + col;
        float dz_k = fmaxf(zc_arr[kc + 1] - zc_arr[kc], 5.0f);
        float pb0 = c_pbase[id0];
        float pb1 = c_pbase[id1];
        float tb0 = c_thbase[id0] * powf(pb0 / P_REF, KAPPA);
        float tb1 = c_thbase[id1] * powf(pb1 / P_REF, KAPPA);
        float rb0 = pb0 / (RD * tb0);
        float rb1 = pb1 / (RD * tb1);

        float pt0 = fmaxf(pb0 + pp_cur, 500.0f);
        float ra0 = pt0 / (RD * Tc_arr[kc] * (1.0f + 0.608f * qc_arr[kc]));
        float hyd_base_corr = -((pb1 - pb0) + 0.5f * (rb0 + rb1) * GRAV * dz_k);

        float pp_next = pp_cur + dz_k * GRAV * (rb0 - ra0) + hyd_base_corr;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            float pt1 = fmaxf(pb1 + pp_next, 500.0f);
            float ra1 = pt1 / (RD * Tc_arr[kc + 1] * (1.0f + 0.608f * qc_arr[kc + 1]));
            pp_next = pp_cur + 0.5f * dz_k * GRAV * ((rb0 - ra0) + (rb1 - ra1)) + hyd_base_corr;
        }
        pp_cur = pp_next;
        float pt1 = fmaxf(pb1 + pp_cur, 500.0f);
        out_pprime[id1] = pp_cur;
        out_theta[id1]  = Tc_arr[kc + 1] * powf(P_REF / pt1, KAPPA);
    }

    // Lapse-adjust skin temperature and 2 m temp over finer 3 km land terrain; preserve SST on ocean
    float dz_ter = zs_p - zs_c;
    float tg_c  = want_land ? fminf(fmaxf(tsk_p + GAMMA_STD * dz_ter, 210.0f), 335.0f) : tsk_p;
    float t2m_c = want_land ? fminf(fmaxf(t2m_p + GAMMA_STD * dz_ter, 210.0f), 335.0f) : t2m_p;

    out_ps[col]  = ps_c;
    out_tg[col]  = tg_c;
    out_t2m[col] = t2m_c;
}

extern "C" __global__ void kernel_eu12_to_ce3_2d_stack(
    const int*   __restrict__ p_idx00,
    const int*   __restrict__ p_idx10,
    const int*   __restrict__ p_idx01,
    const int*   __restrict__ p_idx11,
    const float* __restrict__ p_w00,
    const float* __restrict__ p_w10,
    const float* __restrict__ p_w01,
    const float* __restrict__ p_w11,
    const float* __restrict__ p_frland,    // Nullable: when set, masks to parent land cells
    const int*   __restrict__ p_nn_land,   // Nullable: nearest parent land fallback
    const float* __restrict__ src_stack,   // [NLEV, N2D_P]
    float*       __restrict__ dst_stack,   // [NLEV, N2D_C]
    int nlev,
    int n2d_c,
    int n2d_p,
    int land_only
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n2d_c) return;

    int i00 = p_idx00[col];
    int i10 = p_idx10[col];
    int i01 = p_idx01[col];
    int i11 = p_idx11[col];
    float w00 = p_w00[col];
    float w10 = p_w10[col];
    float w01 = p_w01[col];
    float w11 = p_w11[col];

    int use_nn = -1;
    if (land_only != 0 && p_frland != nullptr) {
        float m00 = (p_frland[i00] >= 0.5f) ? w00 : 0.0f;
        float m10 = (p_frland[i10] >= 0.5f) ? w10 : 0.0f;
        float m01 = (p_frland[i01] >= 0.5f) ? w01 : 0.0f;
        float m11 = (p_frland[i11] >= 0.5f) ? w11 : 0.0f;
        float wsum = m00 + m10 + m01 + m11;
        if (wsum > 1.0e-5f) {
            float inv = 1.0f / wsum;
            w00 = m00 * inv; w10 = m10 * inv; w01 = m01 * inv; w11 = m11 * inv;
        } else if (p_nn_land != nullptr) {
            use_nn = p_nn_land[col];
        }
    }

    for (int k = 0; k < nlev; ++k) {
        int off_p = k * n2d_p;
        int off_c = k * n2d_c;
        if (use_nn >= 0 && use_nn < n2d_p) {
            dst_stack[off_c + col] = src_stack[off_p + use_nn];
        } else {
            dst_stack[off_c + col] = w00 * src_stack[off_p + i00] + w10 * src_stack[off_p + i10]
                                   + w01 * src_stack[off_p + i01] + w11 * src_stack[off_p + i11];
        }
    }
}

extern "C" __global__ void kernel_eu12_to_ce3_3d_zinterp(
    const int*   __restrict__ col_list,    // Nullable: if set, evaluate only col_list[0..n_cols-1] (packed rim!)
    const int*   __restrict__ p_idx00,
    const int*   __restrict__ p_idx10,
    const int*   __restrict__ p_idx01,
    const int*   __restrict__ p_idx11,
    const float* __restrict__ p_w00,
    const float* __restrict__ p_w10,
    const float* __restrict__ p_w01,
    const float* __restrict__ p_w11,
    const float* __restrict__ c_z3d_w,     // [NZ_C, N2D_C]
    const float* __restrict__ p_z3d_w,     // [NZ_P, N2D_P]
    const float* __restrict__ p_field,     // [NZ_P, N2D_P]
    float*       __restrict__ out_field,   // [NZ_C, n_cols]
    int n_cols,
    int n2d_c,
    int nz_c,
    int n2d_p,
    int nz_p
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cols) return;
    int col = (col_list != nullptr) ? col_list[tid] : tid;

    int i00 = p_idx00[col];
    int i10 = p_idx10[col];
    int i01 = p_idx01[col];
    int i11 = p_idx11[col];
    float w00 = p_w00[col];
    float w10 = p_w10[col];
    float w01 = p_w01[col];
    float w11 = p_w11[col];

    float zp[NZ], qp[NZ];
    for (int kp = 0; kp < nz_p; ++kp) {
        int off = kp * n2d_p;
        zp[kp] = w00 * p_z3d_w[off + i00] + w10 * p_z3d_w[off + i10] + w01 * p_z3d_w[off + i01] + w11 * p_z3d_w[off + i11];
        qp[kp] = fmaxf(w00 * p_field[off + i00] + w10 * p_field[off + i10] + w01 * p_field[off + i01] + w11 * p_field[off + i11], 0.0f);
    }

    int k_search = 0;
    for (int kc = 0; kc < nz_c; ++kc) {
        float zt = c_z3d_w[kc * n2d_c + col];
        float val;
        if (zt <= zp[0]) {
            val = qp[0];
        } else if (zt >= zp[nz_p - 1]) {
            val = qp[nz_p - 1];
        } else {
            while (k_search < nz_p - 2 && zt > zp[k_search + 1]) {
                k_search++;
            }
            float dz_p = fmaxf(zp[k_search + 1] - zp[k_search], 1.0f);
            float f = fminf(fmaxf((zt - zp[k_search]) / dz_p, 0.0f), 1.0f);
            val = (1.0f - f) * qp[k_search] + f * qp[k_search + 1];
        }
        out_field[kc * n_cols + tid] = (val >= 1.0e-9f) ? val : 0.0f;
    }
}
"""


def _lambert_params(ref_lat: float, truelat1: float, truelat2: float, stand_lon: float, r_earth: float):
    phi1 = math.radians(truelat1)
    phi2 = math.radians(truelat2)
    phi0 = math.radians(ref_lat)
    lam0 = math.radians(stand_lon)
    if abs(phi1 - phi2) < 1.0e-7:
        n_cone = math.sin(phi1)
    else:
        n_cone = math.log(math.cos(phi1) / math.cos(phi2)) / math.log(
            math.tan(0.25 * math.pi + 0.5 * phi2) / math.tan(0.25 * math.pi + 0.5 * phi1)
        )
    f_proj = (math.cos(phi1) * (math.tan(0.25 * math.pi + 0.5 * phi1) ** n_cone)) / n_cone
    rho0 = (r_earth * f_proj) / (math.tan(0.25 * math.pi + 0.5 * phi0) ** n_cone)
    return n_cone, f_proj, rho0, lam0


class EUNestLBCBridge:
    """GPU bridge exporting live EU-12km state as CE-3km (700x600x70) LBC keyframes."""

    def __init__(
        self,
        lbc_out_dir: str | Path,
        child_profile: str = "ce3km",
        static_child_path: Optional[str | Path] = None,
        nbdy: int = 12,
    ):
        from src.domain_config import (
            PROFILES, PROFILE as PARENT_PROFILE,
            NX as NX_P, NY as NY_P, NZ as NZ_P, HALO as HALO_P,
            NX_STRIDE as NX_P_STRIDE, NY_STRIDE as NY_P_STRIDE, TOTAL_2D as N2D_P,
            DX as DX_P, DY as DY_P, REF_LAT as REF_LAT_P, TRUELAT1 as T1_P, TRUELAT2 as T2_P, STAND_LON as SLON_P,
            R_EARTH, P_TOP, P_REF, GRAV, RD, CP, NVRTC_DEFINES,
        )

        if child_profile not in PROFILES:
            raise ValueError(f"Unknown child profile '{child_profile}'")
        ccfg = PROFILES[child_profile]

        self.parent_profile = PARENT_PROFILE
        self.child_profile = child_profile
        self.lbc_out_dir = Path(lbc_out_dir)
        self.lbc_out_dir.mkdir(parents=True, exist_ok=True)
        self.nbdy = int(nbdy)

        self.nx_p, self.ny_p, self.nz_p, self.halo_p = NX_P, NY_P, NZ_P, HALO_P
        self.nx_p_stride, self.ny_p_stride, self.n2d_p = NX_P_STRIDE, NY_P_STRIDE, N2D_P

        self.nx_c = int(ccfg["nx"])
        self.ny_c = int(ccfg["ny"])
        self.nz_c = int(ccfg["nz"])
        self.halo_c = int(ccfg["halo"])
        self.top_sponge_c = int(ccfg["top_sponge_levels"])
        self.top_k0_c = self.nz_c - self.top_sponge_c
        self.nx_c_stride = self.nx_c + 2 * self.halo_c
        self.ny_c_stride = self.ny_c + 2 * self.halo_c
        self.n2d_c = self.nx_c_stride * self.ny_c_stride
        self.n3d_c = self.nz_c * self.n2d_c

        regional_root = Path(__file__).resolve().parent.parent
        self.src_dir = regional_root / "src"
        if static_child_path is None:
            static_child_path = regional_root / "data" / "static" / ccfg["static_filename"]
        self.static_path = Path(static_child_path)
        if not self.static_path.exists():
            raise FileNotFoundError(
                f"Missing {child_profile} static file: {self.static_path}. "
                f"Build it via CZNM_PROFILE={child_profile} python src/build_static_copernicus.py && build_static_land_soil.py."
            )

        with np.load(self.static_path) as st:
            lat_c = np.ascontiguousarray(st["lat"].reshape(self.n2d_c), dtype=np.float64)
            lon_c = np.ascontiguousarray(st["lon"].reshape(self.n2d_c), dtype=np.float64)
            z3dw_c = np.ascontiguousarray(st["z_3d_w"].reshape(self.n3d_c), dtype=np.float32)
            zs_c = np.ascontiguousarray(st["zs"].reshape(self.n2d_c), dtype=np.float32)
            fr_c = np.ascontiguousarray(st["fr_land"].reshape(self.n2d_c), dtype=np.float32)

        # Standard atmosphere reference base state on child z_3d_w (matching DycoreEngine / VerticalCoordinate)
        z_trop = 11000.0
        t0, gamma = 288.15, 0.0065
        t_trop = t0 - gamma * z_trop
        p_trop = float(P_REF) * (t_trop / t0) ** (GRAV / (RD * gamma))
        z64 = z3dw_c.astype(np.float64)
        in_trop = z64 <= z_trop
        t_ref = np.where(in_trop, t0 - gamma * z64, t_trop)
        p_base_c = np.where(
            in_trop,
            float(P_REF) * (t_ref / t0) ** (GRAV / (RD * gamma)),
            p_trop * np.exp(-GRAV * (z64 - z_trop) / (RD * t_trop)),
        ).astype(np.float32)
        th_base_c = (t_ref * (float(P_REF) / np.maximum(p_base_c.astype(np.float64), 100.0)) ** (RD / CP)).astype(np.float32)

        self.p_base_np = p_base_c
        self.th_base_np = th_base_c

        # Build child Davies sponge weights & packed rim columns
        jj, ii = np.meshgrid(np.arange(self.ny_c), np.arange(self.nx_c), indexing="ij")
        d_edge = np.minimum(np.minimum(ii, self.nx_c - 1 - ii), np.minimum(jj, self.ny_c - 1 - jj)).astype(np.float32)
        davies = np.zeros((self.ny_c, self.nx_c), dtype=np.float32)
        in_rim = d_edge < float(self.nbdy)
        x_r = 1.0 - (d_edge[in_rim] / float(self.nbdy))
        davies[in_rim] = (x_r * x_r).astype(np.float32)
        davies[d_edge == 0] = 1.0
        self.davies_np = davies

        rim_mask = np.ones((self.ny_c_stride, self.nx_c_stride), dtype=bool)
        rim_mask[self.halo_c : self.halo_c + self.ny_c, self.halo_c : self.halo_c + self.nx_c] = (davies > 0.0)
        self.rim_cols = np.ascontiguousarray(np.flatnonzero(rim_mask.ravel()), dtype=np.int32)

        # Precompute exact bilinear lookup of child (lat_c, lon_c) inside parent EU-12km Lambert grid
        n_p, f_p, rho0_p, lam0_p = _lambert_params(REF_LAT_P, T1_P, T2_P, SLON_P, R_EARTH)
        n_c, _, _, lam0_c = _lambert_params(
            ccfg["ref_lat"], ccfg["truelat1"], ccfg["truelat2"], ccfg["stand_lon"], R_EARTH
        )

        phi = np.radians(lat_c)
        lam = np.radians(lon_c)
        dlam_p = (lam - lam0_p + math.pi) % (2.0 * math.pi) - math.pi
        theta_p = n_p * dlam_p
        rho_p = (R_EARTH * f_p) / (np.tan(0.25 * math.pi + 0.5 * phi) ** n_p)
        x_m = rho_p * np.sin(theta_p)
        y_m = rho0_p - rho_p * np.cos(theta_p)

        x_idx = x_m / DX_P + 0.5 * (NX_P - 1) + HALO_P
        y_idx = y_m / DY_P + 0.5 * (NY_P - 1) + HALO_P
        if float(x_idx.min()) < 1.0 or float(x_idx.max()) > (NX_P_STRIDE - 2.0) or float(y_idx.min()) < 1.0 or float(y_idx.max()) > (NY_P_STRIDE - 2.0):
            raise ValueError(
                f"Child '{child_profile}' footprint exceeds parent '{PARENT_PROFILE}' grid! "
                f"x=[{x_idx.min():.1f}, {x_idx.max():.1f}]/{NX_P_STRIDE-1}, y=[{y_idx.min():.1f}, {y_idx.max():.1f}]/{NY_P_STRIDE-1}"
            )

        i0 = np.floor(x_idx).astype(np.int32)
        j0 = np.floor(y_idx).astype(np.int32)
        fx = (x_idx - i0).astype(np.float32)
        fy = (y_idx - j0).astype(np.float32)

        idx00 = (j0 * NX_P_STRIDE + i0).astype(np.int32)
        idx10 = (j0 * NX_P_STRIDE + (i0 + 1)).astype(np.int32)
        idx01 = ((j0 + 1) * NX_P_STRIDE + i0).astype(np.int32)
        idx11 = ((j0 + 1) * NX_P_STRIDE + (i0 + 1)).astype(np.int32)

        w00 = ((1.0 - fx) * (1.0 - fy)).astype(np.float32)
        w10 = (fx * (1.0 - fy)).astype(np.float32)
        w01 = ((1.0 - fx) * fy).astype(np.float32)
        w11 = (fx * fy).astype(np.float32)

        # Relative Lambert grid wind rotation angle: theta_child - theta_parent
        dlam_c = (lam - lam0_c + math.pi) % (2.0 * math.pi) - math.pi
        theta_c = n_c * dlam_c
        dtheta = theta_c - theta_p
        rot_cos = np.cos(dtheta).astype(np.float32)
        rot_sin = np.sin(dtheta).astype(np.float32)

        # Upload static lookup tables to GPU (~32 MB for 700x600)
        self.d_idx00 = cp.asarray(idx00)
        self.d_idx10 = cp.asarray(idx10)
        self.d_idx01 = cp.asarray(idx01)
        self.d_idx11 = cp.asarray(idx11)
        self.d_w00 = cp.asarray(w00)
        self.d_w10 = cp.asarray(w10)
        self.d_w01 = cp.asarray(w01)
        self.d_w11 = cp.asarray(w11)
        self.d_rot_cos = cp.asarray(rot_cos)
        self.d_rot_sin = cp.asarray(rot_sin)
        self.d_c_z3dw = cp.asarray(z3dw_c)
        self.d_c_pbase = cp.asarray(p_base_c)
        self.d_c_thbase = cp.asarray(th_base_c)
        self.d_c_zs = cp.asarray(zs_c)
        self.d_c_frland = cp.asarray(fr_c)
        self.d_rim_cols = cp.asarray(self.rim_cols, dtype=cp.int32)
        self._p_i0_np = i0
        self._p_j0_np = j0
        self.d_nn_land = None
        self.d_nn_water = None

        from src.gpu_backend import compile_raw_module
        self.mod = compile_raw_module(EU_TO_CE3KM_CUDA, include_dirs=(self.src_dir,), defines=NVRTC_DEFINES)
        self.k_lbc = self.mod.get_function("kernel_eu12_to_ce3_lbc")
        self.k_2d_stack = self.mod.get_function("kernel_eu12_to_ce3_2d_stack")
        self.k_3d_zinterp = self.mod.get_function("kernel_eu12_to_ce3_3d_zinterp")

        self.exported_hours: list[int] = []
        print(
            f"  [EU->CE3km Bridge] Initialized {PARENT_PROFILE} ({NX_P}x{NY_P}x{NZ_P}) -> "
            f"{child_profile} ({self.nx_c}x{self.ny_c}x{self.nz_c}, nbdy={self.nbdy}, n_rim={self.rim_cols.size}) | "
            f"Out: {self.lbc_out_dir}"
        )

    def _ensure_coastal_nn(self, d_frland_parent: Optional[cp.ndarray]) -> None:
        """Lazily build nearest parent land & water fallback indices for coastal islands/bays."""
        if d_frland_parent is None or self.d_nn_land is not None:
            return
        from scipy.ndimage import distance_transform_edt
        fr_p = cp.asnumpy(d_frland_parent).reshape((self.ny_p_stride, self.nx_p_stride))
        is_land = fr_p >= 0.5
        is_water = ~is_land
        if np.any(is_land):
            idx_l = distance_transform_edt(~is_land, return_distances=False, return_indices=True)
            nn_l = (idx_l[0, self._p_j0_np, self._p_i0_np] * self.nx_p_stride + idx_l[1, self._p_j0_np, self._p_i0_np]).astype(np.int32)
            self.d_nn_land = cp.asarray(nn_l)
        if np.any(is_water):
            idx_w = distance_transform_edt(~is_water, return_distances=False, return_indices=True)
            nn_w = (idx_w[0, self._p_j0_np, self._p_i0_np] * self.nx_p_stride + idx_w[1, self._p_j0_np, self._p_i0_np]).astype(np.int32)
            self.d_nn_water = cp.asarray(nn_w)

    def _interp_2d_stack(
        self,
        d_src: cp.ndarray,
        nlev: int,
        d_frland_parent: Optional[cp.ndarray] = None,
        land_only: bool = False,
    ) -> np.ndarray:
        d_dst = cp.empty(nlev * self.n2d_c, dtype=cp.float32)
        n_blk = ((self.n2d_c + 255) // 256,)
        self.k_2d_stack(
            n_blk, (256,),
            (
                self.d_idx00, self.d_idx10, self.d_idx01, self.d_idx11,
                self.d_w00, self.d_w10, self.d_w01, self.d_w11,
                d_frland_parent if d_frland_parent is not None else np.uintp(0),
                self.d_nn_land if self.d_nn_land is not None else np.uintp(0),
                d_src, d_dst, np.int32(nlev), np.int32(self.n2d_c), np.int32(self.n2d_p),
                np.int32(1 if land_only else 0),
            ),
        )
        out = cp.asnumpy(d_dst)
        del d_dst
        if nlev == 1:
            return out.reshape((self.ny_c_stride, self.nx_c_stride))
        return out.reshape((nlev, self.ny_c_stride, self.nx_c_stride))

    def _interp_3d_z(
        self,
        d_p_z3dw: cp.ndarray,
        d_src_3d: cp.ndarray,
        rim_only: bool = False,
    ) -> cp.ndarray:
        """Exact 3D geometric-height interpolation from EU-12km -> CE-3km (full grid or packed rim)."""
        n_cols = int(self.rim_cols.size) if rim_only else self.n2d_c
        d_dst = cp.empty(self.nz_c * n_cols, dtype=cp.float32)
        n_blk = ((n_cols + 255) // 256,)
        self.k_3d_zinterp(
            n_blk, (256,),
            (
                self.d_rim_cols if rim_only else np.uintp(0),
                self.d_idx00, self.d_idx10, self.d_idx01, self.d_idx11,
                self.d_w00, self.d_w10, self.d_w01, self.d_w11,
                self.d_c_z3dw, d_p_z3dw, d_src_3d, d_dst,
                np.int32(n_cols), np.int32(self.n2d_c), np.int32(self.nz_c),
                np.int32(self.n2d_p), np.int32(self.nz_p),
            ),
        )
        return d_dst

    def dump_frame(
        self,
        fhour: int,
        dycore,
        lsm,
        d_zs_parent: cp.ndarray,
        mp=None,
        d_frland_parent: Optional[cp.ndarray] = None,
    ) -> float:
        """Interpolates current EU-12km GPU state -> CE-3km lbc_t{fhour:03d}.npz."""
        t0 = time.perf_counter()
        self._ensure_coastal_nn(d_frland_parent)

        d_out_u = cp.empty(self.n3d_c, dtype=cp.float32)
        d_out_v = cp.empty(self.n3d_c, dtype=cp.float32)
        d_out_th = cp.empty(self.n3d_c, dtype=cp.float32)
        d_out_pp = cp.empty(self.n3d_c, dtype=cp.float32)
        d_out_qv = cp.empty(self.n3d_c, dtype=cp.float32)
        d_out_ps = cp.empty(self.n2d_c, dtype=cp.float32)
        d_out_tg = cp.empty(self.n2d_c, dtype=cp.float32)
        d_out_t2m = cp.empty(self.n2d_c, dtype=cp.float32)

        n_blk = ((self.n2d_c + 255) // 256,)
        self.k_lbc(
            n_blk, (256,),
            (
                self.d_idx00, self.d_idx10, self.d_idx01, self.d_idx11,
                self.d_w00, self.d_w10, self.d_w01, self.d_w11,
                self.d_nn_land if self.d_nn_land is not None else np.uintp(0),
                self.d_nn_water if self.d_nn_water is not None else np.uintp(0),
                self.d_rot_cos, self.d_rot_sin,
                self.d_c_z3dw, self.d_c_pbase, self.d_c_thbase, self.d_c_zs, self.d_c_frland,
                dycore.d_z3d_w, dycore.d_pbase, dycore.d_pprime,
                dycore.d_theta, dycore.d_qv, dycore.d_u, dycore.d_v,
                d_zs_parent,
                d_frland_parent if d_frland_parent is not None else np.uintp(0),
                lsm.d_tsk, lsm.d_t2m,
                d_out_u, d_out_v, d_out_th, d_out_pp, d_out_qv,
                d_out_ps, d_out_tg, d_out_t2m,
                np.int32(self.n2d_c), np.int32(self.nz_c),
                np.int32(self.n2d_p), np.int32(self.nz_p),
            ),
        )
        cp.cuda.Stream.null.synchronize()

        out_path = self.lbc_out_dir / f"lbc_t{int(fhour):03d}.npz"
        ps_np = cp.asnumpy(d_out_ps).reshape((self.ny_c_stride, self.nx_c_stride))
        tg_np = cp.asnumpy(d_out_tg).reshape((self.ny_c_stride, self.nx_c_stride))

        if int(fhour) == 0:
            u_np = cp.asnumpy(d_out_u).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride))
            v_np = cp.asnumpy(d_out_v).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride))
            th_np = cp.asnumpy(d_out_th).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride))
            pp_np = cp.asnumpy(d_out_pp).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride))
            qv_np = cp.asnumpy(d_out_qv).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride))
            t2m_np = cp.asnumpy(d_out_t2m).reshape((self.ny_c_stride, self.nx_c_stride))

            # Coastal-safe transfer of 6-layer soil T/moisture & snowpack from EU-12km LSM (land-only weights!)
            soil_t = self._interp_2d_stack(lsm.d_soil_t, lsm.nsoil, d_frland_parent=d_frland_parent, land_only=True)
            d_soil_tot = lsm.d_soil_m + lsm.d_soil_ice
            soil_m = self._interp_2d_stack(d_soil_tot, lsm.nsoil, d_frland_parent=d_frland_parent, land_only=True)
            del d_soil_tot
            snow_we = np.maximum(self._interp_2d_stack(lsm.d_snow_we, 1, d_frland_parent=d_frland_parent, land_only=True), 0.0)
            snow_h = np.maximum(self._interp_2d_stack(lsm.d_snow_h, 1, d_frland_parent=d_frland_parent, land_only=True), 0.0)
            snow_rho = np.clip(self._interp_2d_stack(lsm.d_snow_rho, 1, d_frland_parent=d_frland_parent, land_only=True), 80.0, 450.0)

            save_dict = dict(
                u=u_np,
                v=v_np,
                theta=th_np,
                p_prime=pp_np,
                qv=qv_np,
                p_base=self.p_base_np.reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride)),
                theta_base=self.th_base_np.reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride)),
                davies_weights=self.davies_np,
                ps=ps_np,
                tg=tg_np,
                t2m=t2m_np,
                soil_t=soil_t,
                soil_m=soil_m,
                snow_we=snow_we,
                snow_h=snow_h,
                snow_rho=snow_rho,
                fhour=np.int32(fhour),
                valid_sec=np.float64(fhour * 3600.0),
            )
            # Warm-start all 6 3D-vertically-interpolated FP32 hydrometeors (qc..qh) & packed Davies rim
            if mp is not None:
                from src.bf16_utils import to_f32
                for qname, d_q in (("qc", mp.d_qc), ("qr", mp.d_qr), ("qi", mp.d_qi), ("qs", mp.d_qs), ("qg", mp.d_qg), ("qh", mp.d_qh)):
                    d_q_f = to_f32(d_q)
                    if float(cp.max(d_q_f)) > 1.0e-8:
                        d_q_child = self._interp_3d_z(dycore.d_z3d_w, d_q_f, rim_only=False)
                        q_child_3d = cp.asnumpy(d_q_child).reshape((self.nz_c, self.ny_c_stride, self.nx_c_stride)).astype(np.float32)
                        save_dict[qname] = q_child_3d
                        save_dict[f"{qname}_rim"] = cp.asnumpy(
                            d_q_child.reshape((self.nz_c, self.n2d_c))[:, self.d_rim_cols]
                        ).ravel().astype(np.float32)
                        del d_q_child
                    else:
                        save_dict[f"{qname}_rim"] = np.zeros(self.nz_c * self.rim_cols.size, dtype=np.float32)
            np.savez(out_path, **save_dict)
        else:
            def _pack_rim(d3: cp.ndarray) -> np.ndarray:
                return cp.asnumpy(d3.reshape((self.nz_c, self.n2d_c))[:, self.d_rim_cols]).ravel().astype(np.float32)

            top_off = self.top_k0_c * self.n2d_c
            save_dict = dict(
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
            # Export time-varying 3D-z-interpolated lateral rim hydrometeors (qc_rim..qh_rim, FP32)
            if mp is not None:
                from src.bf16_utils import to_f32
                for qname, d_q in (("qc", mp.d_qc), ("qr", mp.d_qr), ("qi", mp.d_qi), ("qs", mp.d_qs), ("qg", mp.d_qg), ("qh", mp.d_qh)):
                    d_q_f = to_f32(d_q)
                    if float(cp.max(d_q_f)) > 1.0e-8:
                        d_q_rim = self._interp_3d_z(dycore.d_z3d_w, d_q_f, rim_only=True)
                        save_dict[f"{qname}_rim"] = cp.asnumpy(d_q_rim).ravel().astype(np.float32)
                        del d_q_rim
                    else:
                        save_dict[f"{qname}_rim"] = np.zeros(self.nz_c * self.rim_cols.size, dtype=np.float32)
            np.savez(out_path, **save_dict)

        del d_out_u, d_out_v, d_out_th, d_out_pp, d_out_qv, d_out_ps, d_out_tg, d_out_t2m
        cp.get_default_memory_pool().free_all_blocks()
        self.exported_hours.append(int(fhour))
        return time.perf_counter() - t0

    def close(self) -> None:
        for attr in (
            "d_idx00", "d_idx10", "d_idx01", "d_idx11",
            "d_w00", "d_w10", "d_w01", "d_w11",
            "d_rot_cos", "d_rot_sin",
            "d_c_z3dw", "d_c_pbase", "d_c_thbase", "d_c_zs", "d_c_frland",
            "d_rim_cols", "d_nn_land", "d_nn_water",
        ):
            if hasattr(self, attr):
                delattr(self, attr)
        cp.get_default_memory_pool().free_all_blocks()


def launch_ce3km_nest(
    lbc_dir: str | Path,
    date_str: str,
    init_str: str = "00",
    hours: int = 48,
    out_interval_min: int = 30,
    out_dir: Optional[str | Path] = None,
    wrfweb: bool = False,
    compact: bool = False,
    da: bool = True,
    verify: bool = False,
    delete_nc: bool = False,
) -> int:
    """Invoke Regional ce3km offline 1-way nest subprocess after EU-12km finishes."""
    regional_root = Path(__file__).resolve().parent.parent
    run_script = regional_root / "run_forecast.py"
    if not run_script.exists():
        raise FileNotFoundError(f"Regional driver not found: {run_script}")

    cmd = [
        sys.executable,
        "-u",
        str(run_script),
        "--profile", "ce3km",
        "--lbc_source", "eu12km_nest",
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
    if verify:
        cmd.append("--verify")
    if wrfweb:
        cmd.append("--wrfweb")
    if compact:
        cmd.append("--compact")
    if delete_nc:
        cmd.append("--delete_nc_after_export")

    env = os.environ.copy()
    env["CZNM_PROFILE"] = "ce3km"
    print("\n" + "=" * 84)
    print(f" [Offline Nest] Launching CE-3km (700x600x70) for {hours}h ({out_interval_min}-min output, DA={'ON' if da else 'OFF'})...")
    print(f" Command: {' '.join(cmd)}")
    print("=" * 84)
    proc = subprocess.run(cmd, cwd=str(regional_root), env=env)
    return int(proc.returncode)
