"""
CZ-NM Regional - Time-Varying Lateral Boundary Conditions (LBC) GPU Ingestor
Manages multi-hour ICON-EU boundary keyframes (lbc_t000.npz, lbc_t001.npz, ...),
performs smooth linear temporal interpolation on GPU every physics/dycore step,
and pre-fetches upcoming boundary frames asynchronously from disk.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.platform_paths import configure_cuda_env
configure_cuda_env()

import numpy as np
import cupy as cp

from src.domain_config import (
    NX, NY, NZ, HALO, NX_STRIDE, NY_STRIDE, TOTAL_2D, TOTAL_3D,
    TOP_SPONGE_LEVELS, NVRTC_DEFINES
)


def build_rim_mapping(davies_weights_2d):
    """Builds packed halo + Davies sponge column indices and reverse 2D lookup table."""
    bdy_w = np.asarray(davies_weights_2d, dtype=np.float32).reshape((NY, NX))
    rim_mask = np.ones((NY_STRIDE, NX_STRIDE), dtype=bool)
    rim_mask[HALO : HALO + NY, HALO : HALO + NX] = (bdy_w > 0.0)
    rim_cols = np.flatnonzero(rim_mask.ravel()).astype(np.int32)
    rim_lut = np.full(TOTAL_2D, -1, dtype=np.int32)
    rim_lut[rim_cols] = np.arange(rim_cols.size, dtype=np.int32)
    return rim_cols, rim_lut


LBC_INTERP_CUDA = r"""
#include "common.cuh"

extern "C" {

__global__ void kernel_interpolate_lbc_rim_5vars(
    const float* __restrict__ u0,
    const float* __restrict__ v0,
    const float* __restrict__ th0,
    const float* __restrict__ pp0,
    const float* __restrict__ qv0,
    const float* __restrict__ u1,
    const float* __restrict__ v1,
    const float* __restrict__ th1,
    const float* __restrict__ pp1,
    const float* __restrict__ qv1,
    float* __restrict__ u_rim_lbc,
    float* __restrict__ v_rim_lbc,
    float* __restrict__ th_rim_lbc,
    float* __restrict__ pp_rim_lbc,
    float* __restrict__ qv_rim_lbc,
    float w0,
    float w1,
    int n_elem_rim
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elem_rim) return;

    u_rim_lbc[idx]  = w0 * u0[idx]  + w1 * u1[idx];
    v_rim_lbc[idx]  = w0 * v0[idx]  + w1 * v1[idx];
    th_rim_lbc[idx] = w0 * th0[idx] + w1 * th1[idx];
    pp_rim_lbc[idx] = w0 * pp0[idx] + w1 * pp1[idx];
    qv_rim_lbc[idx] = fmaxf(w0 * qv0[idx] + w1 * qv1[idx], 0.0f);
}

__global__ void kernel_interpolate_lbc_rim_6hydro(
    const float* __restrict__ qc0,
    const float* __restrict__ qr0,
    const float* __restrict__ qi0,
    const float* __restrict__ qs0,
    const float* __restrict__ qg0,
    const float* __restrict__ qh0,
    const float* __restrict__ qc1,
    const float* __restrict__ qr1,
    const float* __restrict__ qi1,
    const float* __restrict__ qs1,
    const float* __restrict__ qg1,
    const float* __restrict__ qh1,
    float* __restrict__ qc_rim_lbc,
    float* __restrict__ qr_rim_lbc,
    float* __restrict__ qi_rim_lbc,
    float* __restrict__ qs_rim_lbc,
    float* __restrict__ qg_rim_lbc,
    float* __restrict__ qh_rim_lbc,
    float w0,
    float w1,
    int n_elem_rim
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elem_rim) return;

    qc_rim_lbc[idx] = fmaxf(w0 * qc0[idx] + w1 * qc1[idx], 0.0f);
    qr_rim_lbc[idx] = fmaxf(w0 * qr0[idx] + w1 * qr1[idx], 0.0f);
    qi_rim_lbc[idx] = fmaxf(w0 * qi0[idx] + w1 * qi1[idx], 0.0f);
    qs_rim_lbc[idx] = fmaxf(w0 * qs0[idx] + w1 * qs1[idx], 0.0f);
    qg_rim_lbc[idx] = fmaxf(w0 * qg0[idx] + w1 * qg1[idx], 0.0f);
    qh_rim_lbc[idx] = fmaxf(w0 * qh0[idx] + w1 * qh1[idx], 0.0f);
}

__global__ void kernel_interpolate_lbc_top_uv(
    const float* __restrict__ u0_top,
    const float* __restrict__ v0_top,
    const float* __restrict__ u1_top,
    const float* __restrict__ v1_top,
    float* __restrict__ u_top_lbc,
    float* __restrict__ v_top_lbc,
    float w0,
    float w1,
    int n_elem_top
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elem_top) return;

    u_top_lbc[idx] = w0 * u0_top[idx] + w1 * u1_top[idx];
    v_top_lbc[idx] = w0 * v0_top[idx] + w1 * v1_top[idx];
}

__global__ void kernel_interpolate_lbc_2d_and_sst(
    const float* __restrict__ ps0,
    const float* __restrict__ tg0,
    const float* __restrict__ ps1,
    const float* __restrict__ tg1,
    float* __restrict__ ps_lbc,
    float* __restrict__ tg_lbc,
    const float* __restrict__ fr_land,
    float* __restrict__ tsk,
    int update_ocean_sst,
    float w0,
    float w1,
    int n_elem_2d
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n_elem_2d) return;

    float ps_val = w0 * ps0[idx] + w1 * ps1[idx];
    float tg_val = w0 * tg0[idx] + w1 * tg1[idx];
    if (ps_lbc != nullptr) ps_lbc[idx] = ps_val;
    if (tg_lbc != nullptr) tg_lbc[idx] = tg_val;

    if (update_ocean_sst != 0 && fr_land != nullptr && tsk != nullptr) {
        if (fr_land[idx] < 0.5f && tg_val > 200.0f && tg_val < 340.0f) {
            tsk[idx] = tg_val;
        }
    }
}

} // extern "C"
"""


class LBCIngestor:
    """
    GPU-accelerated time-varying LBC interpolator across sorted ICON-EU keyframes.
    """

    TOP_SPONGE_LEVELS = TOP_SPONGE_LEVELS
    FIELDS_3D = ("u", "v", "theta", "p_prime", "qv")
    RIM_SOURCE_MAP = (("u", "u_rim"), ("v", "v_rim"), ("theta", "th_rim"), ("p_prime", "pp_rim"), ("qv", "qv_rim"))
    RIM_KEYS = ("u_rim", "v_rim", "th_rim", "pp_rim", "qv_rim")
    HYDRO_RIM_KEYS = ("qc_rim", "qr_rim", "qi_rim", "qs_rim", "qg_rim", "qh_rim")
    TOP_KEYS = ("u_top", "v_top")
    FIELDS_2D = ("ps", "tg")

    def __init__(self, lbc_source, prefetch=True, rim_cols=None, initial_prev_gpu=None, pp_rim_offset=None):
        """
        Args:
            lbc_source: Path to directory containing lbc_t*.npz files, OR an explicit
                        sequence of .npz file paths.
            prefetch: Use a 1-thread background worker to decompress/stage upcoming .npz keyframes.
            rim_cols: Optional precomputed 1D int32 array of active rim+halo col_2d indices.
            initial_prev_gpu: Optional dict of packed GPU rim/top arrays for frame 0 to skip duplicate 3D read.
            pp_rim_offset: Optional GPU float32 array [NZ * n_rim] added to incoming pp_rim frames when
                           auto-correcting legacy p_base tropopause offsets.
        """
        self.src_dir = Path(__file__).parent
        self._pp_rim_offset = pp_rim_offset
        self.keyframes = self.discover_keyframes(lbc_source)
        if not self.keyframes:
            raise FileNotFoundError(f"No valid LBC keyframes found in {lbc_source}")

        with np.load(self.keyframes[0]["path"]) as d0:
            if rim_cols is None:
                rim_cols, _ = build_rim_mapping(d0["davies_weights"])
            self.has_hydro_lbc = any(k in d0.files for k in self.HYDRO_RIM_KEYS)
        if not self.has_hydro_lbc and len(self.keyframes) > 1:
            with np.load(self.keyframes[1]["path"]) as d1:
                self.has_hydro_lbc = any(k in d1.files for k in self.HYDRO_RIM_KEYS)
        self.rim_cols = np.ascontiguousarray(rim_cols, dtype=np.int32)
        self.n_rim = int(self.rim_cols.size)
        self.rim_elems = NZ * self.n_rim
        self.top_k0 = NZ - self.TOP_SPONGE_LEVELS
        self.top_elems = self.TOP_SPONGE_LEVELS * TOTAL_2D

        self.use_prefetch = bool(prefetch) and len(self.keyframes) > 2
        self._executor = ThreadPoolExecutor(max_workers=1) if self.use_prefetch else None
        self._prefetch_future = None
        self._prefetch_idx = None

        self._compile_cuda()
        self._allocate_gpu_slots()

        # Load initial bracketing window (packed rim + top-15 + optional hydrometeor rim)
        self.idx_prev = 0
        self.idx_next = 1 if len(self.keyframes) > 1 else 0
        if initial_prev_gpu is not None:
            for k in self.RIM_KEYS + self.TOP_KEYS:
                self.d_prev[k][:] = initial_prev_gpu[k][:]
            self._upload_2d_and_hydro(self.d_prev, self.keyframes[self.idx_prev]["path"], self.rim_cols, self.has_hydro_lbc, self.rim_elems)
        else:
            self._upload_npz_direct(self.d_prev, self.keyframes[self.idx_prev]["path"], self.rim_cols, self.top_k0, self.has_hydro_lbc, self.rim_elems)
            if self._pp_rim_offset is not None:
                self.d_prev["pp_rim"] += self._pp_rim_offset

        if self.idx_next != self.idx_prev:
            self._upload_npz_direct(self.d_next, self.keyframes[self.idx_next]["path"], self.rim_cols, self.top_k0, self.has_hydro_lbc, self.rim_elems)
            if self._pp_rim_offset is not None:
                self.d_next["pp_rim"] += self._pp_rim_offset
        else:
            copy_keys = self.RIM_KEYS + self.TOP_KEYS + self.FIELDS_2D + (self.HYDRO_RIM_KEYS if self.has_hydro_lbc else ())
            for k in copy_keys:
                self.d_next[k][:] = self.d_prev[k][:]

        if self.has_hydro_lbc:
            for k in self.HYDRO_RIM_KEYS:
                self.d_hydro_rim_lbc[k][:] = self.d_prev[k][:]
            print(f" -> [LBCIngestor] Enabled time-varying lateral hydrometeor LBCs ({', '.join(self.HYDRO_RIM_KEYS)})")

        self.t_prev = self.keyframes[self.idx_prev]["time_sec"]
        self.t_next = self.keyframes[self.idx_next]["time_sec"]
        self._warned_past_end = False

        # Start async prefetch of frame 2 immediately
        self._schedule_prefetch(self.idx_next + 1)

    @staticmethod
    def _parse_time_sec_from_name(path):
        m = re.search(r"lbc_t(\d+)(?:m(\d+))?(?:s(\d+))?\.npz$", path.name)
        if not m:
            return 0.0
        hh = int(m.group(1))
        mm = int(m.group(2)) if m.group(2) is not None else 0
        ss = int(m.group(3)) if m.group(3) is not None else 0
        return float(hh * 3600 + mm * 60 + ss)

    @classmethod
    def _parse_fhour_from_name(cls, path):
        return cls._parse_time_sec_from_name(path) / 3600.0

    @classmethod
    def discover_keyframes(cls, lbc_source):
        if isinstance(lbc_source, (str, Path)):
            p = Path(lbc_source)
            if p.is_file():
                paths = [p]
            elif p.is_dir():
                paths = sorted(p.glob("lbc_t*.npz"), key=cls._parse_time_sec_from_name)
            else:
                raise FileNotFoundError(f"LBC path does not exist: {p}")
        else:
            paths = [Path(x) for x in lbc_source]

        keyframes = []
        for path in paths:
            with np.load(path) as d:
                if "valid_sec" in d:
                    t_sec = float(np.asarray(d["valid_sec"]).item())
                elif "fhour" in d:
                    t_sec = float(np.asarray(d["fhour"]).item()) * 3600.0
                else:
                    t_sec = cls._parse_time_sec_from_name(path)
            keyframes.append({"time_sec": t_sec, "path": path})

        keyframes.sort(key=lambda item: item["time_sec"])
        return keyframes

    def _compile_cuda(self):
        from src.gpu_backend import compile_raw_module
        self.mod = compile_raw_module(LBC_INTERP_CUDA, include_dirs=(self.src_dir,), defines=NVRTC_DEFINES)
        self.k_interp_rim = self.mod.get_function("kernel_interpolate_lbc_rim_5vars")
        self.k_interp_hydro_rim = self.mod.get_function("kernel_interpolate_lbc_rim_6hydro")
        self.k_interp_top = self.mod.get_function("kernel_interpolate_lbc_top_uv")
        self.k_interp_2d_sst = self.mod.get_function("kernel_interpolate_lbc_2d_and_sst")

        self.threads_1d = (256,)
        self.blocks_rim = ((self.rim_elems + 255) // 256,)
        self.blocks_top = ((self.top_elems + 255) // 256,)
        self.blocks_2d = ((TOTAL_2D + 255) // 256,)

    def _allocate_gpu_slots(self):
        def make_slot():
            slot = {
                **{k: cp.zeros(self.rim_elems, dtype=cp.float32) for k in self.RIM_KEYS},
                **{k: cp.zeros(self.top_elems, dtype=cp.float32) for k in self.TOP_KEYS},
                **{k: cp.zeros(TOTAL_2D, dtype=cp.float32) for k in self.FIELDS_2D},
            }
            if self.has_hydro_lbc:
                for k in self.HYDRO_RIM_KEYS:
                    slot[k] = cp.zeros(self.rim_elems, dtype=cp.float32)
            return slot

        self.d_prev = make_slot()
        self.d_next = make_slot()
        self.d_ps_lbc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_tg_lbc = cp.zeros(TOTAL_2D, dtype=cp.float32)
        self.d_hydro_rim_lbc = (
            {k: cp.zeros(self.rim_elems, dtype=cp.float32) for k in self.HYDRO_RIM_KEYS}
            if self.has_hydro_lbc else None
        )

    def get_hydro_rim_lbc(self):
        """Returns (d_qc_rim, d_qr_rim, d_qi_rim, d_qs_rim, d_qg_rim, d_qh_rim) or None if unavailable."""
        if not self.has_hydro_lbc or self.d_hydro_rim_lbc is None:
            return None
        return tuple(self.d_hydro_rim_lbc[k] for k in self.HYDRO_RIM_KEYS)

    @classmethod
    def _upload_2d_fields(cls, slot, npz_data):
        for k in cls.FIELDS_2D:
            if k in npz_data:
                slot[k].set(np.ascontiguousarray(npz_data[k], dtype=np.float32).reshape(TOTAL_2D))
            else:
                slot[k].fill(0.0)

    @classmethod
    def _upload_hydro_fields(cls, slot, npz_data, rim_cols, has_hydro_lbc, rim_elems):
        if not has_hydro_lbc:
            return
        for k in cls.HYDRO_RIM_KEYS:
            if k in npz_data:
                arr = np.ascontiguousarray(npz_data[k], dtype=np.float32).ravel()
                if arr.size == rim_elems:
                    slot[k].set(arr)
                else:
                    slot[k].fill(0.0)
            else:
                src_3d = k[:-4] if k.endswith("_rim") else None
                if src_3d and src_3d in npz_data:
                    arr_3d = np.asarray(npz_data[src_3d], dtype=np.float32).reshape((NZ, TOTAL_2D))
                    slot[k].set(np.ascontiguousarray(arr_3d[:, rim_cols], dtype=np.float32).ravel())
                    del arr_3d
                else:
                    slot[k].fill(0.0)

    @classmethod
    def _upload_2d_and_hydro(cls, slot, path, rim_cols, has_hydro_lbc, rim_elems):
        with np.load(path) as d:
            cls._upload_2d_fields(slot, d)
            cls._upload_hydro_fields(slot, d, rim_cols, has_hydro_lbc, rim_elems)
        cp.get_default_pinned_memory_pool().free_all_blocks()

    @classmethod
    def _upload_npz_direct(cls, slot, path, rim_cols, top_k0, has_hydro_lbc=False, rim_elems=0):
        """Extracts packed rim + top sponge directly per key (supports both full-3D and pre-packed rim .npz)."""
        with np.load(path) as d:
            if "u_rim" in d and "u_top" in d:
                for rim_key in cls.RIM_KEYS:
                    slot[rim_key].set(np.ascontiguousarray(d[rim_key], dtype=np.float32).ravel())
                for top_key in cls.TOP_KEYS:
                    slot[top_key].set(np.ascontiguousarray(d[top_key], dtype=np.float32).ravel())
            else:
                for src_key, rim_key in cls.RIM_SOURCE_MAP:
                    arr_3d = np.asarray(d[src_key], dtype=np.float32).reshape((NZ, TOTAL_2D))
                    slot[rim_key].set(np.ascontiguousarray(arr_3d[:, rim_cols], dtype=np.float32).ravel())
                    if src_key == "u":
                        slot["u_top"].set(np.ascontiguousarray(arr_3d[top_k0:, :], dtype=np.float32).ravel())
                    elif src_key == "v":
                        slot["v_top"].set(np.ascontiguousarray(arr_3d[top_k0:, :], dtype=np.float32).ravel())
                    del arr_3d
            cls._upload_2d_fields(slot, d)
            cls._upload_hydro_fields(slot, d, rim_cols, has_hydro_lbc, rim_elems)
        cp.get_default_pinned_memory_pool().free_all_blocks()

    @classmethod
    def _load_host_frame(cls, path, rim_cols, top_k0, has_hydro_lbc=False, rim_elems=0):
        host = {}
        with np.load(path) as d:
            if "u_rim" in d and "u_top" in d:
                for rim_key in cls.RIM_KEYS:
                    host[rim_key] = np.ascontiguousarray(d[rim_key], dtype=np.float32).ravel()
                for top_key in cls.TOP_KEYS:
                    host[top_key] = np.ascontiguousarray(d[top_key], dtype=np.float32).ravel()
            else:
                for src_key, rim_key in cls.RIM_SOURCE_MAP:
                    arr_3d = np.asarray(d[src_key], dtype=np.float32).reshape((NZ, TOTAL_2D))
                    host[rim_key] = np.ascontiguousarray(arr_3d[:, rim_cols], dtype=np.float32).ravel()
                    if src_key == "u":
                        host["u_top"] = np.ascontiguousarray(arr_3d[top_k0:, :], dtype=np.float32).ravel()
                    elif src_key == "v":
                        host["v_top"] = np.ascontiguousarray(arr_3d[top_k0:, :], dtype=np.float32).ravel()
                    del arr_3d
            for k in cls.FIELDS_2D:
                if k in d:
                    host[k] = np.ascontiguousarray(d[k], dtype=np.float32).reshape(TOTAL_2D)
                else:
                    host[k] = np.zeros(TOTAL_2D, dtype=np.float32)
            if has_hydro_lbc:
                for k in cls.HYDRO_RIM_KEYS:
                    if k in d:
                        arr = np.ascontiguousarray(d[k], dtype=np.float32).ravel()
                        host[k] = arr if arr.size == rim_elems else np.zeros(rim_elems, dtype=np.float32)
                    else:
                        src_3d = k[:-4] if k.endswith("_rim") else None
                        if src_3d and src_3d in d:
                            arr_3d = np.asarray(d[src_3d], dtype=np.float32).reshape((NZ, TOTAL_2D))
                            host[k] = np.ascontiguousarray(arr_3d[:, rim_cols], dtype=np.float32).ravel()
                            del arr_3d
                        else:
                            host[k] = np.zeros(rim_elems, dtype=np.float32)
        return host

    @classmethod
    def _upload_slot(cls, slot, host, has_hydro_lbc=False):
        keys = cls.RIM_KEYS + cls.TOP_KEYS + cls.FIELDS_2D + (cls.HYDRO_RIM_KEYS if has_hydro_lbc else ())
        for k in keys:
            slot[k].set(host[k])
        host.clear()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    def _schedule_prefetch(self, target_idx):
        if not self.use_prefetch or target_idx >= len(self.keyframes):
            self._prefetch_future = None
            self._prefetch_idx = None
            return
        if self._prefetch_idx == target_idx and self._prefetch_future is not None:
            return
        path = self.keyframes[target_idx]["path"]
        self._prefetch_idx = target_idx
        self._prefetch_future = self._executor.submit(
            self._load_host_frame, path, self.rim_cols, self.top_k0, self.has_hydro_lbc, self.rim_elems
        )

    def _advance_window_if_needed(self, sim_time_sec):
        rolled_over = False
        while sim_time_sec > self.t_next and (self.idx_next + 1) < len(self.keyframes):
            new_next_idx = self.idx_next + 1

            # Wait for prefetched frame or load directly
            if self._prefetch_idx == new_next_idx and self._prefetch_future is not None:
                host_next = self._prefetch_future.result()
            else:
                host_next = self._load_host_frame(
                    self.keyframes[new_next_idx]["path"], self.rim_cols, self.top_k0, self.has_hydro_lbc, self.rim_elems
                )

            # Swap GPU dict references cleanly (zero device-to-device copy)
            self.d_prev, self.d_next = self.d_next, self.d_prev
            self.idx_prev = self.idx_next
            self.t_prev = self.t_next

            self.idx_next = new_next_idx
            self.t_next = self.keyframes[new_next_idx]["time_sec"]
            self._upload_slot(self.d_next, host_next, self.has_hydro_lbc)
            if self._pp_rim_offset is not None:
                self.d_next["pp_rim"] += self._pp_rim_offset
            self._schedule_prefetch(self.idx_next + 1)
            rolled_over = True

        return rolled_over

    def update(self, sim_time_sec, dycore, d_tsk=None, d_fr_land=None, update_ocean_sst=True):
        """
        Interpolates packed rim and top-15 boundary arrays to `sim_time_sec` and writes directly
        into dycore.d_*_rim_lbc and dycore.d_*_top_lbc (and optionally ocean skin temperature in d_tsk).
        """
        sim_t = float(sim_time_sec)
        rolled = self._advance_window_if_needed(sim_t)

        if len(self.keyframes) == 1 or self.t_next <= self.t_prev:
            alpha = 0.0
        elif sim_t >= self.t_next:
            alpha = 1.0
            if not self._warned_past_end and sim_t > self.t_next + 1.0:
                print(
                    f"Warning [LBCIngestor]: sim_time={sim_t:.0f}s exceeds last LBC frame "
                    f"t={self.t_next:.0f}s; holding boundary constant."
                )
                self._warned_past_end = True
        elif sim_t <= self.t_prev:
            alpha = 0.0
        else:
            alpha = (sim_t - self.t_prev) / (self.t_next - self.t_prev)

        w1 = np.float32(alpha)
        w0 = np.float32(1.0 - alpha)

        self.k_interp_rim(
            self.blocks_rim,
            self.threads_1d,
            (
                self.d_prev["u_rim"], self.d_prev["v_rim"], self.d_prev["th_rim"],
                self.d_prev["pp_rim"], self.d_prev["qv_rim"],
                self.d_next["u_rim"], self.d_next["v_rim"], self.d_next["th_rim"],
                self.d_next["pp_rim"], self.d_next["qv_rim"],
                dycore.d_u_rim_lbc, dycore.d_v_rim_lbc,
                dycore.d_th_rim_lbc, dycore.d_pp_rim_lbc, dycore.d_qv_rim_lbc,
                w0, w1, np.int32(self.rim_elems),
            ),
        )

        if self.has_hydro_lbc and self.d_hydro_rim_lbc is not None:
            self.k_interp_hydro_rim(
                self.blocks_rim,
                self.threads_1d,
                (
                    self.d_prev["qc_rim"], self.d_prev["qr_rim"], self.d_prev["qi_rim"],
                    self.d_prev["qs_rim"], self.d_prev["qg_rim"], self.d_prev["qh_rim"],
                    self.d_next["qc_rim"], self.d_next["qr_rim"], self.d_next["qi_rim"],
                    self.d_next["qs_rim"], self.d_next["qg_rim"], self.d_next["qh_rim"],
                    self.d_hydro_rim_lbc["qc_rim"], self.d_hydro_rim_lbc["qr_rim"],
                    self.d_hydro_rim_lbc["qi_rim"], self.d_hydro_rim_lbc["qs_rim"],
                    self.d_hydro_rim_lbc["qg_rim"], self.d_hydro_rim_lbc["qh_rim"],
                    w0, w1, np.int32(self.rim_elems),
                ),
            )

        self.k_interp_top(
            self.blocks_top,
            self.threads_1d,
            (
                self.d_prev["u_top"], self.d_prev["v_top"],
                self.d_next["u_top"], self.d_next["v_top"],
                dycore.d_u_top_lbc, dycore.d_v_top_lbc,
                w0, w1, np.int32(self.top_elems),
            ),
        )

        upd_sst = np.int32(1 if (update_ocean_sst and d_tsk is not None and d_fr_land is not None) else 0)
        fr_ptr = d_fr_land if d_fr_land is not None else np.uintp(0)
        tsk_ptr = d_tsk if d_tsk is not None else np.uintp(0)

        self.k_interp_2d_sst(
            self.blocks_2d,
            self.threads_1d,
            (
                self.d_prev["ps"], self.d_prev["tg"],
                self.d_next["ps"], self.d_next["tg"],
                self.d_ps_lbc, self.d_tg_lbc,
                fr_ptr, tsk_ptr, upd_sst,
                w0, w1, np.int32(TOTAL_2D),
            ),
        )

        return {
            "t_prev": self.t_prev,
            "t_next": self.t_next,
            "alpha": float(alpha),
            "rolled_over": rolled,
        }

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self):
        self.close()
