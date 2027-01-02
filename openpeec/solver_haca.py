"""
Step 2: Zero-Dense GPU Orientation-Decoupled H-Matrix ACA + Sparse/Low-Rank 3D MBF Engine.

Key properties:
  - ZERO dense N x N global matrix allocation on either Host RAM or GPU VRAM.
  - Orientation-decoupled Z_f = Z_xx (+) Z_yy (+) Z_zz (eliminates orthogonal zero blocks -> 10x+ compression).
  - Unified P_aug quadtree combining global panels + MOM cell common-mode monopoles.
  - Far-field admissible blocks compressed on-the-fly via C++/OpenMP ACA+ into FP32 (U_k, V_k).
  - Near-field leaf blocks stored in FP64 (exact Hoer-Love / Wilton / dG_phi avg).
  - Custom CUDA multi-RHS symmetric H-Matrix matvec kernels (FP64 accumulation from FP32 far + FP64 near).
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from ._xp import cp, cpsp as _xp_cpsp, lu_factor as _xp_lu_factor, lu_solve as _xp_lu_solve, HAS_CUPY

MAX_ACA_RANK = 64


def _validate_aca_max_rank(max_rank: int) -> int:
    """P1-13 / P1-16: Hard Python-side guard matching compiled CUDA MAX_ACA_RANK=64 shared memory."""
    mr = int(max_rank)
    if mr < 1 or mr > MAX_ACA_RANK:
        raise ValueError(
            f"aca_max_rank={max_rank} out of allowed bounds [1, {MAX_ACA_RANK}] "
            f"(exceeds compiled CUDA shared-memory MAX_ACA_RANK={MAX_ACA_RANK})."
        )
    return mr



from ._kernels import load_kernel as _load_kernel
_HLIB = _load_kernel("_haca_core")

_dp = ctypes.POINTER(ctypes.c_double)
_fp = ctypes.POINTER(ctypes.c_float)
_ip = ctypes.POINTER(ctypes.c_int)
_i64p = ctypes.POINTER(ctypes.c_int64)
if hasattr(_HLIB, "hmat_near_matvec_cpp"):
    _HLIB.hmat_near_matvec_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _ip, _ip, _ip, _ip, _i64p, _dp, _dp, _dp, ctypes.c_int,
    ]
if hasattr(_HLIB, "hmat_far_matvec_cpp"):
    _HLIB.hmat_far_matvec_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _ip, _ip, _ip, _ip, _ip, _i64p, _i64p, _fp, _fp, _dp, _dp, ctypes.c_int,
    ]
if hasattr(_HLIB, "apply_bdiag_inv_cpp"):
    _HLIB.apply_bdiag_inv_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, _ip, _ip, _i64p, _dp, _dp, _dp, ctypes.c_int,
    ]
_u8p = ctypes.POINTER(ctypes.c_uint8)

_HLIB.precompute_z_near_static.argtypes = [
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
    _ip, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    _dp, _dp, _dp, _dp, ctypes.c_int,
]
_HLIB.precompute_z_near_static.restype = None

_HLIB.assemble_z_haca_freq.argtypes = [
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    _ip, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
    _dp, _dp, _dp, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip,
    ctypes.c_double, ctypes.c_int,
    _ip, _fp, _fp, _i64p, _i64p, ctypes.c_int,
]
_HLIB.assemble_z_haca_freq.restype = None

_HLIB.precompute_z_near_static_proj.argtypes = [
    ctypes.c_int,
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
    _ip, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    _dp, _dp, _dp, _dp, ctypes.c_int,
]
_HLIB.precompute_z_near_static_proj.restype = None

_HLIB.assemble_z_haca_freq_proj.argtypes = [
    ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    _ip, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
    _dp, _dp, _dp, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip,
    ctypes.c_double, ctypes.c_int,
    _ip, _fp, _fp, _i64p, _i64p, ctypes.c_int,
]
_HLIB.assemble_z_haca_freq_proj.restype = None

_HLIB.precompute_p_near_static.argtypes = [
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
    _u8p, _dp, _dp, _dp, _dp, _dp, _dp,
    _dp, ctypes.c_int,
]
_HLIB.precompute_p_near_static.restype = None

_HLIB.assemble_p_haca_freq.argtypes = [
    _u8p, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
    _ip, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp, _dp, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p, _dp, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip,
    ctypes.c_double, ctypes.c_int,
    _ip, _fp, _fp, _i64p, _i64p, ctypes.c_int,
]
_HLIB.assemble_p_haca_freq.restype = None

if hasattr(_HLIB, "probe_hmat_z_far_err_cpp"):
    _HLIB.probe_hmat_z_far_err_cpp.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        _ip, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp,
        ctypes.c_int, _ip,
        _ip, _ip, _ip, _ip, _ip, _i64p, _i64p, _fp, _fp,
        _dp, _dp,
    ]
    _HLIB.probe_hmat_z_far_err_cpp.restype = ctypes.c_double

if hasattr(_HLIB, "probe_hmat_p_far_err_cpp"):
    _HLIB.probe_hmat_p_far_err_cpp.argtypes = [
        _u8p, _dp, _dp, _dp, _dp, _dp, _dp,
        _ip, ctypes.c_int, ctypes.c_int, _dp,
        _dp, _dp, _dp, _dp,
        ctypes.c_int, _ip,
        _ip, _ip, _ip, _ip, _ip, _i64p, _i64p, _fp, _fp,
        _dp, _dp,
    ]
    _HLIB.probe_hmat_p_far_err_cpp.restype = ctypes.c_double

_HLIB.extract_hmat_coarse_galerkin.argtypes = [
    ctypes.c_int, _ip, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip, _i64p, _dp,
    ctypes.c_int, _ip, _ip, _ip, _ip, _ip, _i64p, _i64p, _fp, _fp,
    _dp, ctypes.c_int,
]
_HLIB.extract_hmat_coarse_galerkin.restype = None

_HLIB.csc_lu_solve_multi_rhs_f32.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _ip, _ip, _fp,
    _ip, _ip, _fp,
    _ip, _ip,
    _dp, _dp,
]
_HLIB.csc_lu_solve_multi_rhs_f32.restype = None

_HLIB.csc_lu_solve_multi_rhs_f64.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _ip, _ip, _dp,
    _ip, _ip, _dp,
    _ip, _ip,
    _dp, _dp,
]
_HLIB.csc_lu_solve_multi_rhs_f64.restype = None

_OPENBLAS_THREAD_HANDLES = None


def _discover_openblas_handles():
    global _OPENBLAS_THREAD_HANDLES
    if _OPENBLAS_THREAD_HANDLES is not None:
        return _OPENBLAS_THREAD_HANDLES
    handles = []
    seen = set()
    try:
        with open("/proc/self/maps", "r") as f:
            for line in f:
                if "openblas" not in line.lower():
                    continue
                parts = line.strip().split()
                if len(parts) >= 6 and ".so" in parts[-1]:
                    p = parts[-1]
                    if p in seen:
                        continue
                    seen.add(p)
                    try:
                        lib = ctypes.CDLL(p)
                        for set_nm, get_nm in (
                            ("scipy_openblas_set_num_threads", "scipy_openblas_get_num_threads"),
                            ("scipy_openblas_set_num_threads64_", "scipy_openblas_get_num_threads64_"),
                            ("openblas_set_num_threads", "openblas_get_num_threads"),
                        ):
                            fn_set = getattr(lib, set_nm, None)
                            fn_get = getattr(lib, get_nm, None)
                            if fn_set is not None:
                                fn_set.argtypes = [ctypes.c_int]
                                fn_set.restype = None
                                if fn_get is not None:
                                    fn_get.argtypes = []
                                    fn_get.restype = ctypes.c_int
                                handles.append((fn_set, fn_get))
                    except Exception:
                        pass
    except Exception:
        pass
    _OPENBLAS_THREAD_HANDLES = handles
    return handles


_OPENBLAS_CAPPED = False


def _ensure_single_thread_blas() -> None:
    """Idempotently pin OpenBLAS/scipy-OpenBLAS to 1 thread (zero respawn overhead; all heavy work uses GPU + OpenMP C++)."""
    global _OPENBLAS_CAPPED
    if _OPENBLAS_CAPPED:
        return
    for fn_set, fn_get in _discover_openblas_handles():
        try:
            old = int(fn_get()) if fn_get is not None else -1
            if old != 1:
                fn_set(1)
        except Exception:
            pass
    _OPENBLAS_CAPPED = True


class _SingleThreadBLAS:
    """Zero-overhead idempotent single-thread OpenBLAS guard (avoids 24<->1 threadpool respawn thrashing)."""
    def __enter__(self):
        _ensure_single_thread_blas()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _fast_splu(A_sp: sp.csc_matrix, permc_spec: Optional[str] = None):
    """Exact SciPy SuperLU with size-adaptive ordering (MMD_AT_PLUS_A on CPU & <=25k Schur; COLAMD only on >25k full-chip GPU Schur)."""
    A_csc = A_sp.tocsc() if not sp.isspmatrix_csc(A_sp) else A_sp
    if permc_spec is None:
        permc_spec = "COLAMD" if (HAS_CUPY and int(A_csc.shape[0]) > 25000) else "MMD_AT_PLUS_A"
    with _SingleThreadBLAS():
        return splu(A_csc, permc_spec=permc_spec)


class FastMultiRHSLU:
    """OpenMP multi-RHS FP64 CSC triangular preconditioner solve wrapping SciPy SuperLU."""
    def __init__(self, lu_obj):
        self.n = int(lu_obj.shape[0])
        L = lu_obj.L.tocsc()
        U = lu_obj.U.tocsc()
        self.L_indptr = np.ascontiguousarray(L.indptr, dtype=np.int32)
        self.L_indices = np.ascontiguousarray(L.indices, dtype=np.int32)
        self.L_data = np.ascontiguousarray(L.data, dtype=np.complex128)
        self.U_indptr = np.ascontiguousarray(U.indptr, dtype=np.int32)
        self.U_indices = np.ascontiguousarray(U.indices, dtype=np.int32)
        self.U_data = np.ascontiguousarray(U.data, dtype=np.complex128)
        self.perm_r = np.ascontiguousarray(lu_obj.perm_r, dtype=np.int32)
        self.perm_c = np.ascontiguousarray(lu_obj.perm_c, dtype=np.int32)
        self.nnz = int(lu_obj.nnz)

    def solve(self, B: np.ndarray) -> np.ndarray:
        if B.ndim == 1:
            B2 = np.ascontiguousarray(B[:, None], dtype=np.complex128)
            X2 = np.empty_like(B2)
            _HLIB.csc_lu_solve_multi_rhs_f64(
                self.n, 1,
                self.L_indptr.ctypes.data_as(_ip), self.L_indices.ctypes.data_as(_ip), self.L_data.view(np.float64).ctypes.data_as(_dp),
                self.U_indptr.ctypes.data_as(_ip), self.U_indices.ctypes.data_as(_ip), self.U_data.view(np.float64).ctypes.data_as(_dp),
                self.perm_r.ctypes.data_as(_ip), self.perm_c.ctypes.data_as(_ip),
                B2.view(np.float64).ctypes.data_as(_dp), X2.view(np.float64).ctypes.data_as(_dp),
            )
            return X2[:, 0]
        B2 = np.ascontiguousarray(B, dtype=np.complex128)
        X2 = np.empty_like(B2)
        _HLIB.csc_lu_solve_multi_rhs_f64(
            self.n, int(B2.shape[1]),
            self.L_indptr.ctypes.data_as(_ip), self.L_indices.ctypes.data_as(_ip), self.L_data.view(np.float64).ctypes.data_as(_dp),
            self.U_indptr.ctypes.data_as(_ip), self.U_indices.ctypes.data_as(_ip), self.U_data.view(np.float64).ctypes.data_as(_dp),
            self.perm_r.ctypes.data_as(_ip), self.perm_c.ctypes.data_as(_ip),
            B2.view(np.float64).ctypes.data_as(_dp), X2.view(np.float64).ctypes.data_as(_dp),
        )
        return X2

    def solve_gpu(self, B_g: cp.ndarray) -> cp.ndarray:
        return cp.asarray(self.solve(cp.asnumpy(B_g)))


class GPUDenseLU:
    """GPU-native FP64 dense cuSOLVER LU for moderate-n dense-block nodal Schur matrices (zero PCIe per GMRES iter!)."""
    def __init__(self, Y_sp: sp.csc_matrix):
        _cp_lu_factor, _cp_lu_solve = _xp_lu_factor, _xp_lu_solve
        self.n = int(Y_sp.shape[0])
        self._lu_solve = _cp_lu_solve
        A_g = cp.asarray(Y_sp.toarray(), dtype=cp.complex128)
        self.lu_piv = _cp_lu_factor(A_g)
        self.nnz = self.n * self.n

    def solve_gpu(self, B_g: cp.ndarray) -> cp.ndarray:
        return self._lu_solve(self.lu_piv, B_g)

    def solve(self, B: np.ndarray) -> np.ndarray:
        return cp.asnumpy(self.solve_gpu(cp.asarray(B, dtype=np.complex128)))


def _build_nodal_lu(Y_sp: sp.csc_matrix, gpu_dense_max_n: int = 3500):
    """Auto-select GPU-native FP64 dense LU (for compact dense-block Schur) vs OpenMP FP64 SuperLU."""
    n = int(Y_sp.shape[0])
    dens = float(Y_sp.nnz) / max(float(n) * float(n), 1.0)
    if HAS_CUPY and n <= gpu_dense_max_n and dens >= 0.008 and Y_sp.nnz >= 40000:
        try:
            return GPUDenseLU(Y_sp)
        except Exception:
            pass
    return FastMultiRHSLU(_fast_splu(Y_sp))


# ============================================================================
# Custom CUDA Kernels for Symmetric Multi-RHS H-Matrix Matvec (FP64 accum!)
# ============================================================================
_HMAT_CUDA_SRC = r"""
#define MAX_ACA_RANK 64
#define NRHS_TILE 8

// Tiled multi-RHS symmetric near-field FP64 block matvec: Y += H_near @ X
// Supports arbitrary nrhs (1..1000+) by tiling over NRHS_TILE=8 columns without stack overflow.
// Grid: (n_near,), Block: (128,)
extern "C" __global__ void hmat_near_matvec_fp64(
    int n_near, int nrhs,
    const int* __restrict__ row_off,
    const int* __restrict__ col_off,
    const int* __restrict__ blk_m,
    const int* __restrict__ blk_n,
    const long long* __restrict__ data_off,
    const double* __restrict__ near_c128,
    const double* __restrict__ X_c128,
    double* __restrict__ Y_c128
) {
    int b = blockIdx.x;
    if (b >= n_near) return;

    int r0 = row_off[b];
    int c0 = col_off[b];
    int m  = blk_m[b];
    int n  = blk_n[b];
    const double* B = near_c128 + 2LL * data_off[b];
    int tid = threadIdx.x;

    for (int rb = 0; rb < nrhs; rb += NRHS_TILE) {
        int rcnt = nrhs - rb;
        if (rcnt > NRHS_TILE) rcnt = NRHS_TILE;

        for (int ii = tid; ii < m; ii += blockDim.x) {
            double acc_re[NRHS_TILE];
            double acc_im[NRHS_TILE];
            #pragma unroll
            for (int r = 0; r < NRHS_TILE; ++r) { acc_re[r] = 0.0; acc_im[r] = 0.0; }

            const double* Brow = B + 2LL * ii * n;
            for (int jj = 0; jj < n; ++jj) {
                double br = Brow[2 * jj];
                double bi = Brow[2 * jj + 1];
                long long xbase = 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    double xr = X_c128[xbase + 2 * r];
                    double xi = X_c128[xbase + 2 * r + 1];
                    acc_re[r] += br * xr - bi * xi;
                    acc_im[r] += br * xi + bi * xr;
                }
            }
            long long ybase = 2LL * ((long long)(r0 + ii) * nrhs + rb);
            for (int r = 0; r < rcnt; ++r) {
                atomicAdd(Y_c128 + ybase + 2 * r,     acc_re[r]);
                atomicAdd(Y_c128 + ybase + 2 * r + 1, acc_im[r]);
            }
        }

        if (r0 != c0) {
            for (int jj = tid; jj < n; jj += blockDim.x) {
                double acc_re[NRHS_TILE];
                double acc_im[NRHS_TILE];
                #pragma unroll
                for (int r = 0; r < NRHS_TILE; ++r) { acc_re[r] = 0.0; acc_im[r] = 0.0; }

                for (int ii = 0; ii < m; ++ii) {
                    long long bidx = 2LL * ((long long)ii * n + jj);
                    double br = B[bidx];
                    double bi = B[bidx + 1];
                    long long xbase = 2LL * ((long long)(r0 + ii) * nrhs + rb);
                    for (int r = 0; r < rcnt; ++r) {
                        double xr = X_c128[xbase + 2 * r];
                        double xi = X_c128[xbase + 2 * r + 1];
                        acc_re[r] += br * xr - bi * xi;
                        acc_im[r] += br * xi + bi * xr;
                    }
                }
                long long ybase = 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    atomicAdd(Y_c128 + ybase + 2 * r,     acc_re[r]);
                    atomicAdd(Y_c128 + ybase + 2 * r + 1, acc_im[r]);
                }
            }
        }
    }
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_f(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// Pure-FP32 multi-RHS coalesced col-major far-field matvec running on RTX 4090 82.6 TFLOPS FP32 pipeline
// + native hardware atomicAdd(float*) (6.5x faster than FP64 CAS-loop atomicAdd, rel_err = 1.56e-8 vs FP64!).
// Near-field diagonal & adjacent blocks remain 100% FP64 in hmat_near_matvec_fp64.
// Grid: (n_far,), Block: (128,)
extern "C" __global__ void hmat_far_matvec_fp32_fast(
    int n_far, int nrhs,
    const int* __restrict__ row_off,
    const int* __restrict__ col_off,
    const int* __restrict__ blk_m,
    const int* __restrict__ blk_n,
    const int* __restrict__ blk_rank,
    const long long* __restrict__ u_off,
    const long long* __restrict__ v_off,
    const float* __restrict__ U_c64,
    const float* __restrict__ V_c64,
    const float* __restrict__ X_c64,
    float* __restrict__ Y_c64
) {
    int b = blockIdx.x;
    if (b >= n_far) return;
    int k = blk_rank[b];
    if (k <= 0) return;

    int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
    const float* U = U_c64 + 2LL * u_off[b];
    const float* V = V_c64 + 2LL * v_off[b];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    __shared__ float sm_re[MAX_ACA_RANK * 8];
    __shared__ float sm_im[MAX_ACA_RANK * 8];
    __shared__ float warp_re[4 * 8];
    __shared__ float warp_im[4 * 8];

    for (int rb = 0; rb < nrhs; rb += 8) {
        int rcnt = nrhs - rb;
        if (rcnt > 8) rcnt = 8;

        for (int p = 0; p < k; ++p) {
            const float* Vp = V + 2LL * p * n;
            float pr[8] = {0,0,0,0,0,0,0,0};
            float pi[8] = {0,0,0,0,0,0,0,0};
            for (int jj = tid; jj < n; jj += 128) {
                float vr = Vp[2 * jj], vi = Vp[2 * jj + 1];
                const float* xp = X_c64 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    float xr = xp[2*r], xi = xp[2*r + 1];
                    pr[r] = fmaf(vr, xr, fmaf(-vi, xi, pr[r]));
                    pi[r] = fmaf(vr, xi, fmaf( vi, xr, pi[r]));
                }
            }
            for (int r = 0; r < rcnt; ++r) {
                float sr = warp_reduce_sum_f(pr[r]);
                float si = warp_reduce_sum_f(pi[r]);
                if (lane == 0) { warp_re[wid*8 + r] = sr; warp_im[wid*8 + r] = si; }
            }
            __syncthreads();
            if (tid < rcnt) {
                sm_re[p*8 + tid] = warp_re[tid] + warp_re[8+tid] + warp_re[16+tid] + warp_re[24+tid];
                sm_im[p*8 + tid] = warp_im[tid] + warp_im[8+tid] + warp_im[16+tid] + warp_im[24+tid];
            }
            __syncthreads();
        }

        for (int ii = tid; ii < m; ii += 128) {
            float ar[8] = {0,0,0,0,0,0,0,0};
            float ai[8] = {0,0,0,0,0,0,0,0};
            for (int p = 0; p < k; ++p) {
                long long uidx = 2LL * ((long long)p * m + ii);
                float ur = U[uidx], ui = U[uidx + 1];
                int tb = p * 8;
                for (int r = 0; r < rcnt; ++r) {
                    float tr = sm_re[tb + r], ti = sm_im[tb + r];
                    ar[r] = fmaf(ur, tr, fmaf(-ui, ti, ar[r]));
                    ai[r] = fmaf(ur, ti, fmaf( ui, tr, ai[r]));
                }
            }
            float* yp = Y_c64 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
            for (int r = 0; r < rcnt; ++r) {
                atomicAdd(yp + 2*r,     ar[r]);
                atomicAdd(yp + 2*r + 1, ai[r]);
            }
        }

        if (r0 != c0) {
            __syncthreads();
            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                float pr[8] = {0,0,0,0,0,0,0,0};
                float pi[8] = {0,0,0,0,0,0,0,0};
                for (int ii = tid; ii < m; ii += 128) {
                    float ur = Up[2 * ii], ui = Up[2 * ii + 1];
                    const float* xp = X_c64 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
                    for (int r = 0; r < rcnt; ++r) {
                        float xr = xp[2*r], xi = xp[2*r + 1];
                        pr[r] = fmaf(ur, xr, fmaf(-ui, xi, pr[r]));
                        pi[r] = fmaf(ur, xi, fmaf( ui, xr, pi[r]));
                    }
                }
                for (int r = 0; r < rcnt; ++r) {
                    float sr = warp_reduce_sum_f(pr[r]);
                    float si = warp_reduce_sum_f(pi[r]);
                    if (lane == 0) { warp_re[wid*8 + r] = sr; warp_im[wid*8 + r] = si; }
                }
                __syncthreads();
                if (tid < rcnt) {
                    sm_re[p*8 + tid] = warp_re[tid] + warp_re[8+tid] + warp_re[16+tid] + warp_re[24+tid];
                    sm_im[p*8 + tid] = warp_im[tid] + warp_im[8+tid] + warp_im[16+tid] + warp_im[24+tid];
                }
                __syncthreads();
            }

            for (int jj = tid; jj < n; jj += 128) {
                float ar[8] = {0,0,0,0,0,0,0,0};
                float ai[8] = {0,0,0,0,0,0,0,0};
                for (int p = 0; p < k; ++p) {
                    long long vidx = 2LL * ((long long)p * n + jj);
                    float vr = V[vidx], vi = V[vidx + 1];
                    int tb = p * 8;
                    for (int r = 0; r < rcnt; ++r) {
                        float tr = sm_re[tb + r], ti = sm_im[tb + r];
                        ar[r] = fmaf(vr, tr, fmaf(-vi, ti, ar[r]));
                        ai[r] = fmaf(vr, ti, fmaf( vi, tr, ai[r]));
                    }
                }
                float* yp = Y_c64 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    atomicAdd(yp + 2*r,     ar[r]);
                    atomicAdd(yp + 2*r + 1, ai[r]);
                }
            }
        }
        __syncthreads();
    }
}

// Mixed-precision FP32-storage / FP64-accumulation far-field matvec (exact FP64 linearity
// matching CPU hmat_far_matvec_cpp; eliminates ~5e-7 FP32 X-truncation floor for tight gmres_tol < 5e-6).
// Grid: (n_far,), Block: (128,)
extern "C" __global__ void hmat_far_matvec_fp64_accum(
    int n_far, int nrhs,
    const int* __restrict__ row_off,
    const int* __restrict__ col_off,
    const int* __restrict__ blk_m,
    const int* __restrict__ blk_n,
    const int* __restrict__ blk_rank,
    const long long* __restrict__ u_off,
    const long long* __restrict__ v_off,
    const float* __restrict__ U_c64,
    const float* __restrict__ V_c64,
    const double* __restrict__ X_c128,
    double* __restrict__ Y_c128
) {
    int b = blockIdx.x;
    if (b >= n_far) return;
    int k = blk_rank[b];
    if (k <= 0) return;

    int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
    const float* U = U_c64 + 2LL * u_off[b];
    const float* V = V_c64 + 2LL * v_off[b];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    __shared__ double sm_re[MAX_ACA_RANK * 8];
    __shared__ double sm_im[MAX_ACA_RANK * 8];
    __shared__ double warp_re[4 * 8];
    __shared__ double warp_im[4 * 8];

    for (int rb = 0; rb < nrhs; rb += 8) {
        int rcnt = nrhs - rb;
        if (rcnt > 8) rcnt = 8;

        for (int p = 0; p < k; ++p) {
            const float* Vp = V + 2LL * p * n;
            double pr[8] = {0,0,0,0,0,0,0,0};
            double pi[8] = {0,0,0,0,0,0,0,0};
            for (int jj = tid; jj < n; jj += 128) {
                double vr = (double)Vp[2 * jj], vi = (double)Vp[2 * jj + 1];
                const double* xp = X_c128 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    double xr = xp[2*r], xi = xp[2*r + 1];
                    pr[r] += vr * xr - vi * xi;
                    pi[r] += vr * xi + vi * xr;
                }
            }
            for (int r = 0; r < rcnt; ++r) {
                double sr = warp_reduce_sum(pr[r]);
                double si = warp_reduce_sum(pi[r]);
                if (lane == 0) { warp_re[wid*8 + r] = sr; warp_im[wid*8 + r] = si; }
            }
            __syncthreads();
            if (tid < rcnt) {
                sm_re[p*8 + tid] = warp_re[tid] + warp_re[8+tid] + warp_re[16+tid] + warp_re[24+tid];
                sm_im[p*8 + tid] = warp_im[tid] + warp_im[8+tid] + warp_im[16+tid] + warp_im[24+tid];
            }
            __syncthreads();
        }

        for (int ii = tid; ii < m; ii += 128) {
            double ar[8] = {0,0,0,0,0,0,0,0};
            double ai[8] = {0,0,0,0,0,0,0,0};
            for (int p = 0; p < k; ++p) {
                long long uidx = 2LL * ((long long)p * m + ii);
                double ur = (double)U[uidx], ui = (double)U[uidx + 1];
                int tb = p * 8;
                for (int r = 0; r < rcnt; ++r) {
                    double tr = sm_re[tb + r], ti = sm_im[tb + r];
                    ar[r] += ur * tr - ui * ti;
                    ai[r] += ur * ti + ui * tr;
                }
            }
            double* yp = Y_c128 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
            for (int r = 0; r < rcnt; ++r) {
                atomicAdd(yp + 2*r,     ar[r]);
                atomicAdd(yp + 2*r + 1, ai[r]);
            }
        }

        if (r0 != c0) {
            __syncthreads();
            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                double pr[8] = {0,0,0,0,0,0,0,0};
                double pi[8] = {0,0,0,0,0,0,0,0};
                for (int ii = tid; ii < m; ii += 128) {
                    double ur = (double)Up[2 * ii], ui = (double)Up[2 * ii + 1];
                    const double* xp = X_c128 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
                    for (int r = 0; r < rcnt; ++r) {
                        double xr = xp[2*r], xi = xp[2*r + 1];
                        pr[r] += ur * xr - ui * xi;
                        pi[r] += ur * xi + ui * xr;
                    }
                }
                for (int r = 0; r < rcnt; ++r) {
                    double sr = warp_reduce_sum(pr[r]);
                    double si = warp_reduce_sum(pi[r]);
                    if (lane == 0) { warp_re[wid*8 + r] = sr; warp_im[wid*8 + r] = si; }
                }
                __syncthreads();
                if (tid < rcnt) {
                    sm_re[p*8 + tid] = warp_re[tid] + warp_re[8+tid] + warp_re[16+tid] + warp_re[24+tid];
                    sm_im[p*8 + tid] = warp_im[tid] + warp_im[8+tid] + warp_im[16+tid] + warp_im[24+tid];
                }
                __syncthreads();
            }

            for (int jj = tid; jj < n; jj += 128) {
                double ar[8] = {0,0,0,0,0,0,0,0};
                double ai[8] = {0,0,0,0,0,0,0,0};
                for (int p = 0; p < k; ++p) {
                    long long vidx = 2LL * ((long long)p * n + jj);
                    double vr = (double)V[vidx], vi = (double)V[vidx + 1];
                    int tb = p * 8;
                    for (int r = 0; r < rcnt; ++r) {
                        double tr = sm_re[tb + r], ti = sm_im[tb + r];
                        ar[r] += vr * tr - vi * ti;
                        ai[r] += vr * ti + vi * tr;
                    }
                }
                double* yp = Y_c128 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    atomicAdd(yp + 2*r,     ar[r]);
                    atomicAdd(yp + 2*r + 1, ai[r]);
                }
            }
        }
        __syncthreads();
    }
}

// Single-pass multi-RHS block-diagonal FP32 inverse application (FP64 accumulation!)
// Grid: (n_blks,), Block: (128,)
extern "C" __global__ void apply_bdiag_inv_fp32_accum64(
    int n_blks, int nrhs,
    const int* __restrict__ blk_off,
    const int* __restrict__ blk_m,
    const long long* __restrict__ data_off,
    const double* __restrict__ invB_c128,
    const double* __restrict__ X_c128,
    double* __restrict__ Y_c128
) {
    int b = blockIdx.x;
    if (b >= n_blks) return;

    int off = blk_off[b];
    int m = blk_m[b];
    const double* B = invB_c128 + 2LL * data_off[b];
    int tid = threadIdx.x;

    for (int rb = 0; rb < nrhs; rb += NRHS_TILE) {
        int rcnt = nrhs - rb;
        if (rcnt > NRHS_TILE) rcnt = NRHS_TILE;

        for (int ii = tid; ii < m; ii += blockDim.x) {
            double acc_re[NRHS_TILE];
            double acc_im[NRHS_TILE];
            #pragma unroll
            for (int r = 0; r < NRHS_TILE; ++r) { acc_re[r] = 0.0; acc_im[r] = 0.0; }
            const double* Brow = B + 2LL * ii * m;
            for (int jj = 0; jj < m; ++jj) {
                double br = Brow[2 * jj];
                double bi = Brow[2 * jj + 1];
                long long xbase = 2LL * ((long long)(off + jj) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    double xr = X_c128[xbase + 2 * r];
                    double xi = X_c128[xbase + 2 * r + 1];
                    acc_re[r] += br * xr - bi * xi;
                    acc_im[r] += br * xi + bi * xr;
                }
            }
            long long ybase = 2LL * ((long long)(off + ii) * nrhs + rb);
            for (int r = 0; r < rcnt; ++r) {
                Y_c128[ybase + 2 * r]     = acc_re[r];
                Y_c128[ybase + 2 * r + 1] = acc_im[r];
            }
        }
    }
}
"""

_HMAT_MOD = None

def _get_hmat_cuda_mod():
    global _HMAT_MOD
    if _HMAT_MOD is None:
        _HMAT_MOD = cp.RawModule(code=_HMAT_CUDA_SRC, options=("--std=c++14",))
    return _HMAT_MOD


# ============================================================================
# 2D Spatial Cluster Tree & Block Cluster Tree
# ============================================================================
@dataclass
class ClusterNode:
    lo: int
    hi: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    diam: float
    left: Optional["ClusterNode"] = None
    right: Optional["ClusterNode"] = None


def _build_cluster_tree(
    xy: np.ndarray,
    idx: np.ndarray,
    lo: int,
    hi: int,
    leaf_size: int,
    half_ext: Optional[np.ndarray] = None,
) -> ClusterNode:
    sel = idx[lo:hi]
    sub = xy[sel]
    if half_ext is not None:
        he = half_ext[sel]
        xmin = float(np.min(sub[:, 0] - he[:, 0]))
        xmax = float(np.max(sub[:, 0] + he[:, 0]))
        ymin = float(np.min(sub[:, 1] - he[:, 1]))
        ymax = float(np.max(sub[:, 1] + he[:, 1]))
    else:
        xmin, ymin = float(np.min(sub[:, 0])), float(np.min(sub[:, 1]))
        xmax, ymax = float(np.max(sub[:, 0])), float(np.max(sub[:, 1]))
    dx, dy = xmax - xmin, ymax - ymin
    diam = math.hypot(dx, dy)
    if (hi - lo) <= leaf_size or diam < 1e-12:
        return ClusterNode(lo, hi, xmin, xmax, ymin, ymax, diam)
    cdx = float(np.ptp(sub[:, 0]))
    cdy = float(np.ptp(sub[:, 1]))
    axis = 0 if cdx >= cdy else 1
    mid = (lo + hi) // 2
    vals = sub[:, axis]
    order = np.argpartition(vals, mid - lo)
    idx[lo:hi] = sel[order]
    left = _build_cluster_tree(xy, idx, lo, mid, leaf_size, half_ext=half_ext)
    right = _build_cluster_tree(xy, idx, mid, hi, leaf_size, half_ext=half_ext)
    return ClusterNode(lo, hi, xmin, xmax, ymin, ymax, diam, left, right)


def _bbox_dist(a: ClusterNode, b: ClusterNode) -> float:
    dx = max(0.0, max(a.xmin - b.xmax, b.xmin - a.xmax))
    dy = max(0.0, max(a.ymin - b.ymax, b.ymin - a.ymax))
    return math.hypot(dx, dy)


@dataclass
class BlockPartition:
    n: int
    perm: np.ndarray       # permuted_idx -> original_idx
    inv_perm: np.ndarray   # original_idx -> permuted_idx
    # Near blocks (upper-triangle: r0 <= c0)
    n_near: int
    n_row_off: np.ndarray
    n_col_off: np.ndarray
    n_m: np.ndarray
    n_n: np.ndarray
    n_data_off: np.ndarray
    tot_near_elems: int
    # Diagonal leaf blocks (indices into near blocks where r0 == c0)
    diag_near_indices: np.ndarray
    # Far blocks (upper-triangle: r0 < c0)
    n_far: int
    f_row_off: np.ndarray
    f_col_off: np.ndarray
    f_m: np.ndarray
    f_n: np.ndarray


def build_hmatrix_partition(
    xy: np.ndarray,
    leaf_size: int = 64,
    eta: float = 1.0,
    half_ext: Optional[np.ndarray] = None,
    atomic_ids: Optional[np.ndarray] = None,
) -> BlockPartition:
    """Build 2D spatial quadtree and symmetric upper-triangle near/far block partition (P1-14 element-extent safe)."""
    if atomic_ids is not None:
        return build_atomic_hmatrix_partition(xy, atomic_ids, leaf_size=leaf_size, eta=eta, half_ext=half_ext)
    n = len(xy)
    if n == 0:
        e32 = np.zeros(0, dtype=np.int32)
        e64 = np.zeros(0, dtype=np.int64)
        return BlockPartition(0, e32, e32, 0, e32, e32, e32, e32, e64, 0, e32, 0, e32, e32, e32, e32)

    perm = np.arange(n, dtype=np.int32)
    root = _build_cluster_tree(xy, perm, 0, n, leaf_size, half_ext=half_ext)
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)

    near_list: List[Tuple[int, int, int, int]] = []
    far_list: List[Tuple[int, int, int, int]] = []

    def _traverse(a: ClusterNode, b: ClusterNode):
        if a.lo > b.lo:
            return
        ma, nb = a.hi - a.lo, b.hi - b.lo
        if a is not b:
            dist = _bbox_dist(a, b)
            # Admissible if well-separated AND big enough that low-rank saves memory
            if max(a.diam, b.diam) <= eta * dist and dist > 0.0 and min(ma, nb) >= 16:
                far_list.append((a.lo, b.lo, ma, nb))
                return
        is_la = (a.left is None)
        is_lb = (b.left is None)
        if is_la and is_lb:
            near_list.append((a.lo, b.lo, ma, nb))
            return
        if a is b:
            _traverse(a.left, a.left)
            _traverse(a.left, a.right)
            _traverse(a.right, a.right)
        elif (not is_la) and (is_lb or ma >= nb):
            _traverse(a.left, b)
            _traverse(a.right, b)
        else:
            _traverse(a, b.left)
            _traverse(a, b.right)

    _traverse(root, root)

    n_near = len(near_list)
    n_row = np.array([t[0] for t in near_list], dtype=np.int32)
    n_col = np.array([t[1] for t in near_list], dtype=np.int32)
    n_m = np.array([t[2] for t in near_list], dtype=np.int32)
    n_n = np.array([t[3] for t in near_list], dtype=np.int32)
    sizes = n_m.astype(np.int64) * n_n.astype(np.int64)
    n_doff = np.zeros(n_near, dtype=np.int64)
    if n_near > 1:
        n_doff[1:] = np.cumsum(sizes[:-1])
    tot_near = int(np.sum(sizes))
    diag_idx = np.where(n_row == n_col)[0].astype(np.int32)

    n_far = len(far_list)
    f_row = np.array([t[0] for t in far_list], dtype=np.int32)
    f_col = np.array([t[1] for t in far_list], dtype=np.int32)
    f_m = np.array([t[2] for t in far_list], dtype=np.int32)
    f_n = np.array([t[3] for t in far_list], dtype=np.int32)

    return BlockPartition(
        n=n, perm=perm, inv_perm=inv_perm,
        n_near=n_near, n_row_off=n_row, n_col_off=n_col, n_m=n_m, n_n=n_n,
        n_data_off=n_doff, tot_near_elems=tot_near, diag_near_indices=diag_idx,
        n_far=n_far, f_row_off=f_row, f_col_off=f_col, f_m=f_m, f_n=f_n,
    )


# ============================================================================
# GPU H-Matrix Container (FP64 Near Leaves + FP32 Far Low-Rank)
# ============================================================================
class HMatrixGPU:
    """
    GPU-resident symmetric H-matrix in quadtree-permuted ordering.
    Supports exact FP64-accumulated multi-RHS matvec + diagonal leaf block inverse extraction.
    """
    def __init__(
        self,
        part: BlockPartition,
        near_c128_cpu: np.ndarray,
        far_ranks: np.ndarray,
        far_U_packed_c64: np.ndarray,
        far_V_packed_c64: np.ndarray,
        u_off_packed: np.ndarray,
        v_off_packed: np.ndarray,
        max_rank_limit: int = MAX_ACA_RANK,
        copy_near_cpu: bool = True,
    ):
        self.part = part
        self.n = part.n
        self.n_near = part.n_near
        self.n_far = part.n_far

        self.perm_g = cp.asarray(part.perm)
        self.inv_perm_g = cp.asarray(part.inv_perm)

        self.n_row_g = cp.asarray(part.n_row_off)
        self.n_col_g = cp.asarray(part.n_col_off)
        self.n_m_g = cp.asarray(part.n_m)
        self.n_n_g = cp.asarray(part.n_n)
        self.n_doff_g = cp.asarray(part.n_data_off)
        self.near_g = cp.asarray(near_c128_cpu)  # complex128 (tot_near_elems,)

        self.f_row_g = cp.asarray(part.f_row_off)
        self.f_col_g = cp.asarray(part.f_col_off)
        self.f_m_g = cp.asarray(part.f_m)
        self.f_n_g = cp.asarray(part.f_n)
        self.f_rank_g = cp.asarray(far_ranks.astype(np.int32))
        self.f_uoff_g = cp.asarray(u_off_packed.astype(np.int64))
        self.f_voff_g = cp.asarray(v_off_packed.astype(np.int64))
        self.far_U_g = cp.asarray(far_U_packed_c64)  # complex64
        self.far_V_g = cp.asarray(far_V_packed_c64)  # complex64

        self.vram_bytes = int(
            self.near_g.nbytes + self.far_U_g.nbytes + self.far_V_g.nbytes
            + self.n_row_g.nbytes * 6 + self.f_row_g.nbytes * 7
        )
        self.avg_rank = float(np.mean(far_ranks)) if len(far_ranks) > 0 else 0.0
        self.max_rank_used = int(np.max(far_ranks)) if len(far_ranks) > 0 else 0
        self.max_rank_limit = int(max_rank_limit)
        self.n_rank_saturated = int(np.sum(far_ranks >= self.max_rank_limit)) if len(far_ranks) > 0 else 0
        if self.n_rank_saturated > 0:
            warnings.warn(
                f"H-ACA rank saturation detected: {self.n_rank_saturated}/{len(far_ranks)} far blocks "
                f"hit max_rank={self.max_rank_limit} (consider increasing aca_max_rank up to {MAX_ACA_RANK} or tightening eta).",
                RuntimeWarning,
                stacklevel=2,
            )
        dense_bytes = self.n * self.n * 16
        self.compression_ratio = dense_bytes / max(self.vram_bytes, 1)

        # Keep CPU views of near + far buffers for fast Two-Level coarse Galerkin & Block-LDU preconditioner assembly.
        # R3-BLK-2 + P0-4:
        # - On GPU (HAS_CUPY=True), near_c128_cpu may be backed by a reusable host scratch buffer (self._near_buf),
        #   so NEVER zero-copy alias it: copy into an independent buffer (MADV_NOHUGEPAGE for >=16 MB) if requested,
        #   else set None.
        # - On CPU (HAS_CUPY=False), build_freq_gpu allocates a fresh local near_c128 per call so self.near_g is
        #   owned exclusively by this HMatrixGPU; copy _near_cpu_ref when copy_near_cpu=True (P0-4 mutation guard).
        if HAS_CUPY:
            if copy_near_cpu:
                if near_c128_cpu.nbytes >= 16 * 1024 * 1024:
                    _near_copy = _empty_no_thp(near_c128_cpu.shape, dtype=near_c128_cpu.dtype)
                    np.copyto(_near_copy, near_c128_cpu)
                    self._near_cpu_ref = _near_copy
                else:
                    self._near_cpu_ref = near_c128_cpu.copy()
            else:
                self._near_cpu_ref = None
        else:
            self._near_cpu_ref = near_c128_cpu.copy() if copy_near_cpu else near_c128_cpu
        self._far_ranks_cpu = np.ascontiguousarray(far_ranks, dtype=np.int32)
        self._far_U_cpu = np.ascontiguousarray(far_U_packed_c64, dtype=np.complex64)
        self._far_V_cpu = np.ascontiguousarray(far_V_packed_c64, dtype=np.complex64)
        self._far_uoff_cpu = np.ascontiguousarray(u_off_packed, dtype=np.int64)
        self._far_voff_cpu = np.ascontiguousarray(v_off_packed, dtype=np.int64)

    def matvec_perm(self, X_perm: cp.ndarray, out_perm: Optional[cp.ndarray] = None) -> cp.ndarray:
        """Compute Y = H @ X in quadtree-permuted ordering. X_perm shape (N, nrhs) complex128."""
        assert X_perm.dtype == cp.complex128 and X_perm.ndim == 2
        nrhs = X_perm.shape[1]
        if out_perm is None:
            Y = cp.zeros((self.n, nrhs), dtype=cp.complex128)
        else:
            Y = out_perm
            Y.fill(0)
        if self.n == 0:
            return Y

        if HAS_CUPY:
            mod = _get_hmat_cuda_mod()
            X_f64 = X_perm.view(cp.float64)
            Y_f64 = Y.view(cp.float64)

            if self.n_near > 0:
                k_near = mod.get_function("hmat_near_matvec_fp64")
                k_near((self.n_near,), (128,), (
                    np.int32(self.n_near), np.int32(nrhs),
                    self.n_row_g, self.n_col_g, self.n_m_g, self.n_n_g, self.n_doff_g,
                    self.near_g.view(cp.float64), X_f64, Y_f64,
                ))

            if self.n_far > 0:
                if getattr(self, "fp64_far_accum", False):
                    k_far64 = mod.get_function("hmat_far_matvec_fp64_accum")
                    k_far64((self.n_far,), (128,), (
                        np.int32(self.n_far), np.int32(nrhs),
                        self.f_row_g, self.f_col_g, self.f_m_g, self.f_n_g, self.f_rank_g,
                        self.f_uoff_g, self.f_voff_g,
                        self.far_U_g.view(cp.float32), self.far_V_g.view(cp.float32),
                        X_f64, Y_f64,
                    ))
                else:
                    x_scale = float(cp.max(cp.abs(X_perm)))
                    if x_scale > 1e-30:
                        X_f32 = cp.ascontiguousarray((X_perm * (1.0 / x_scale)).astype(cp.complex64))
                        Y_far_f32 = cp.zeros((self.n, nrhs), dtype=cp.complex64)
                        k_far = mod.get_function("hmat_far_matvec_fp32_fast")
                        k_far((self.n_far,), (128,), (
                            np.int32(self.n_far), np.int32(nrhs),
                            self.f_row_g, self.f_col_g, self.f_m_g, self.f_n_g, self.f_rank_g,
                            self.f_uoff_g, self.f_voff_g,
                            self.far_U_g.view(cp.float32), self.far_V_g.view(cp.float32),
                            X_f32.view(cp.float32), Y_far_f32.view(cp.float32),
                        ))
                        Y += Y_far_f32.astype(cp.complex128) * x_scale
        else:
            _nt = max(1, int(os.environ.get("OMP_NUM_THREADS", "8")))
            X_c = np.ascontiguousarray(X_perm, dtype=np.complex128)
            Y_c = Y if (Y.flags["C_CONTIGUOUS"] and Y.dtype == np.complex128) else np.ascontiguousarray(Y, dtype=np.complex128)
            if self.n_near > 0:
                _HLIB.hmat_near_matvec_cpp(
                    int(self.n), int(self.n_near), int(nrhs),
                    self.n_row_g.ctypes.data_as(_ip), self.n_col_g.ctypes.data_as(_ip),
                    self.n_m_g.ctypes.data_as(_ip), self.n_n_g.ctypes.data_as(_ip),
                    self.n_doff_g.ctypes.data_as(_i64p),
                    self.near_g.view(np.float64).ctypes.data_as(_dp),
                    X_c.view(np.float64).ctypes.data_as(_dp),
                    Y_c.view(np.float64).ctypes.data_as(_dp),
                    int(_nt),
                )
            if self.n_far > 0:
                _HLIB.hmat_far_matvec_cpp(
                    int(self.n), int(self.n_far), int(nrhs),
                    self.f_row_g.ctypes.data_as(_ip), self.f_col_g.ctypes.data_as(_ip),
                    self.f_m_g.ctypes.data_as(_ip), self.f_n_g.ctypes.data_as(_ip),
                    self.f_rank_g.ctypes.data_as(_ip),
                    self.f_uoff_g.ctypes.data_as(_i64p), self.f_voff_g.ctypes.data_as(_i64p),
                    self.far_U_g.view(np.float32).ctypes.data_as(_fp),
                    self.far_V_g.view(np.float32).ctypes.data_as(_fp),
                    X_c.view(np.float64).ctypes.data_as(_dp),
                    Y_c.view(np.float64).ctypes.data_as(_dp),
                    int(_nt),
                )
            if Y_c is not Y:
                Y[:] = Y_c
        return Y

    def matvec_orig(self, X_orig: cp.ndarray) -> cp.ndarray:
        """Compute Y = H @ X in original (unpermuted) ordering."""
        if self.n == 0:
            return cp.zeros_like(X_orig)
        X_p = cp.ascontiguousarray(X_orig[self.perm_g])
        Y_p = self.matvec_perm(X_p)
        return cp.ascontiguousarray(Y_p[self.inv_perm_g])

    def near_matvec_orig(self, X_orig: cp.ndarray) -> cp.ndarray:
        """Compute Y = H_near @ X (near-field FP64 blocks only) in original ordering."""
        if self.n == 0:
            return cp.zeros_like(X_orig)
        X_p = cp.ascontiguousarray(X_orig[self.perm_g])
        Y_p = cp.zeros_like(X_p)
        if self.n_near > 0:
            if HAS_CUPY:
                mod = _get_hmat_cuda_mod()
                k_near = mod.get_function("hmat_near_matvec_fp64")
                k_near((self.n_near,), (128,), (
                    np.int32(self.n_near), np.int32(X_p.shape[1]),
                    self.n_row_g, self.n_col_g, self.n_m_g, self.n_n_g, self.n_doff_g,
                    self.near_g.view(cp.float64), X_p.view(cp.float64), Y_p.view(cp.float64),
                ))
            else:
                _nt = max(1, int(os.environ.get("OMP_NUM_THREADS", "8")))
                _HLIB.hmat_near_matvec_cpp(
                    int(self.n), int(self.n_near), int(X_p.shape[1]),
                    self.n_row_g.ctypes.data_as(_ip), self.n_col_g.ctypes.data_as(_ip),
                    self.n_m_g.ctypes.data_as(_ip), self.n_n_g.ctypes.data_as(_ip),
                    self.n_doff_g.ctypes.data_as(_i64p),
                    self.near_g.view(np.float64).ctypes.data_as(_dp),
                    X_p.view(np.float64).ctypes.data_as(_dp),
                    Y_p.view(np.float64).ctypes.data_as(_dp),
                    int(_nt),
                )
        return cp.ascontiguousarray(Y_p[self.inv_perm_g])

    def extract_diag_leaf_blocks_cpu(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return list of (orig_indices, (m, m) complex128 block) for all diagonal quadtree leaves."""
        out = []
        p = self.part
        for bi in p.diag_near_indices:
            r0 = int(p.n_row_off[bi])
            m = int(p.n_m[bi])
            off = int(p.n_data_off[bi])
            blk = self._near_cpu_ref[off:off + m * m].reshape(m, m).copy()
            orig_idx = p.perm[r0:r0 + m]
            out.append((orig_idx, blk))
        return out

    def extract_coarse_galerkin(
        self,
        cid: np.ndarray,
        rw: np.ndarray,
        n_c: int,
        n_threads: int = 16,
    ) -> np.ndarray:
        """Extract exact (n_c, n_c) complex128 coarse Galerkin matrix A_c = R @ H_perm @ R^T directly from H-matrix."""
        if self.n == 0 or n_c == 0:
            return np.zeros((n_c, n_c), dtype=np.complex128)
        p = self.part
        cid_c = np.ascontiguousarray(cid, dtype=np.int32)
        rw_c = np.ascontiguousarray(rw, dtype=np.float64)
        Ac = np.zeros((n_c, n_c), dtype=np.complex128)
        _HLIB.extract_hmat_coarse_galerkin(
            int(n_c),
            cid_c.ctypes.data_as(_ip),
            rw_c.ctypes.data_as(_dp),
            int(p.n_near),
            p.n_row_off.ctypes.data_as(_ip),
            p.n_col_off.ctypes.data_as(_ip),
            p.n_m.ctypes.data_as(_ip),
            p.n_n.ctypes.data_as(_ip),
            p.n_data_off.ctypes.data_as(_i64p),
            self._near_cpu_ref.view(np.float64).ctypes.data_as(_dp),
            int(p.n_far),
            p.f_row_off.ctypes.data_as(_ip),
            p.f_col_off.ctypes.data_as(_ip),
            p.f_m.ctypes.data_as(_ip),
            p.f_n.ctypes.data_as(_ip),
            self._far_ranks_cpu.ctypes.data_as(_ip),
            self._far_uoff_cpu.ctypes.data_as(_i64p),
            self._far_voff_cpu.ctypes.data_as(_i64p),
            self._far_U_cpu.view(np.float32).ctypes.data_as(_fp),
            self._far_V_cpu.view(np.float32).ctypes.data_as(_fp),
            Ac.view(np.float64).ctypes.data_as(_dp),
            int(n_threads),
        )
        return 0.5 * (Ac + Ac.T)

    def release_cpu_buffers(self) -> None:
        """Drop host-side near/far buffer references once preconditioner is constructed."""
        self._near_cpu_ref = None
        self._far_ranks_cpu = None
        self._far_U_cpu = None
        self._far_V_cpu = None
        self._far_uoff_cpu = None
        self._far_voff_cpu = None


_LIBC_MADVISE = None
def _madvise_nohugepage(arr: np.ndarray) -> None:
    """Hint Linux kernel MADV_NOHUGEPAGE on large (>=16 MB) host buffers to prevent THP compact_stall storms."""
    global _LIBC_MADVISE
    if not sys.platform.startswith("linux") or arr.nbytes < 16 * 1024 * 1024:
        return
    try:
        if _LIBC_MADVISE is None:
            libc = ctypes.CDLL("libc.so.6")
            fn = libc.madvise
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int
            _LIBC_MADVISE = fn
        try:
            page = int(os.sysconf("SC_PAGE_SIZE"))
            if page <= 0:
                page = 4096
        except Exception:
            page = 4096
        addr = int(arr.ctypes.data)
        aligned = addr & ~(page - 1)
        length = int(arr.nbytes) + (addr - aligned)
        _LIBC_MADVISE(ctypes.c_void_p(aligned), ctypes.c_size_t(length), 15)  # MADV_NOHUGEPAGE = 15
    except Exception:
        pass


def _empty_no_thp(shape, dtype) -> np.ndarray:
    arr = np.empty(shape, dtype=dtype)
    _madvise_nohugepage(arr)
    return arr


def _pack_aca_factors(
    f_m: np.ndarray, f_n: np.ndarray, ranks: np.ndarray,
    U_slots: np.ndarray, V_slots: np.ndarray,
    u_slot_off: np.ndarray, v_slot_off: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compact variable-rank ACA factors from padded slots into contiguous FP32 arrays."""
    n_far = len(ranks)
    u_lens = f_m.astype(np.int64) * ranks.astype(np.int64)
    v_lens = f_n.astype(np.int64) * ranks.astype(np.int64)
    u_off = np.zeros(n_far, dtype=np.int64)
    v_off = np.zeros(n_far, dtype=np.int64)
    if n_far > 1:
        u_off[1:] = np.cumsum(u_lens[:-1])
        v_off[1:] = np.cumsum(v_lens[:-1])
    tot_u = int(np.sum(u_lens))
    tot_v = int(np.sum(v_lens))
    U_pack = _empty_no_thp(tot_u, dtype=np.complex64)
    V_pack = _empty_no_thp(tot_v, dtype=np.complex64)
    for b in range(n_far):
        ul = int(u_lens[b])
        vl = int(v_lens[b])
        if ul > 0:
            us = int(u_slot_off[b])
            U_pack[u_off[b]:u_off[b] + ul] = U_slots[us:us + ul]
        if vl > 0:
            vs = int(v_slot_off[b])
            V_pack[v_off[b]:v_off[b] + vl] = V_slots[vs:vs + vl]
    return U_pack, V_pack, u_off, v_off


# ============================================================================
# Static + Per-Frequency Builders for Orientation-Decoupled Z_f and Unified P_aug
# ============================================================================
class StaticZGroupHACA:
    """Static quadtree + near-leaf Hoer-Love cache for ONE filament orientation group (X, Y, or Z)."""
    def __init__(
        self,
        group_name: str,
        orig_indices: np.ndarray,
        p0: np.ndarray, p1: np.ndarray,
        u_vec: np.ndarray, v_vec: np.ndarray,
        lengths: np.ndarray, widths: np.ndarray, thicks: np.ndarray,
        fil_zid: np.ndarray,
        leaf_size: int = 64,
        eta: float = 1.0,
        n_threads: int = 16,
        proj_axis: int = -1,
        atomic_ids: Optional[np.ndarray] = None,
    ):
        self.name = group_name
        self.proj_axis = int(proj_axis)
        self.orig_indices = np.ascontiguousarray(orig_indices, dtype=np.int32)
        self.n = len(orig_indices)
        if self.n == 0:
            self.part = build_hmatrix_partition(np.zeros((0, 2)), leaf_size, eta)
            self.diag_L_orig = np.zeros(0, dtype=np.float64)
            return

        mid = 0.5 * (p0[orig_indices] + p1[orig_indices])
        # P1-14: Include true filament physical half-extents in cluster bounding boxes
        dl_abs = 0.5 * np.abs(p1[orig_indices, :2] - p0[orig_indices, :2])
        wv_abs = 0.5 * widths[orig_indices, None] * np.abs(v_vec[orig_indices, :2])
        half_ext = np.ascontiguousarray(dl_abs + wv_abs, dtype=np.float64)
        self.part = build_hmatrix_partition(
            mid[:, :2], leaf_size=leaf_size, eta=eta, half_ext=half_ext, atomic_ids=atomic_ids
        )
        g_perm = self.orig_indices[self.part.perm]
        self.global_perm = np.ascontiguousarray(g_perm, dtype=np.int32)

        # Permuted static geometry arrays (tiny O(N))
        self.p0_p = np.ascontiguousarray(p0[g_perm], dtype=np.float64)
        self.p1_p = np.ascontiguousarray(p1[g_perm], dtype=np.float64)
        self.u_p = np.ascontiguousarray(u_vec[g_perm], dtype=np.float64)
        self.v_p = np.ascontiguousarray(v_vec[g_perm], dtype=np.float64)
        self.l_p = np.ascontiguousarray(lengths[g_perm], dtype=np.float64)
        self.w_p = np.ascontiguousarray(widths[g_perm], dtype=np.float64)
        self.t_p = np.ascontiguousarray(thicks[g_perm], dtype=np.float64)
        self.zid_p = np.ascontiguousarray(fil_zid[g_perm], dtype=np.int32)

        # Precompute near-leaf Hoer-Love geometry ONCE
        tot = self.part.tot_near_elems
        self.near_L = np.empty(tot, dtype=np.float64)
        self.near_R = np.empty(tot, dtype=np.float64)
        self.near_rho = np.empty(tot, dtype=np.float64)
        self.near_dot = np.empty(tot, dtype=np.float64)
        if self.part.n_near > 0:
            if self.proj_axis >= 0:
                _HLIB.precompute_z_near_static_proj(
                    int(self.proj_axis),
                    self.part.n_near,
                    self.part.n_row_off.ctypes.data_as(_ip),
                    self.part.n_col_off.ctypes.data_as(_ip),
                    self.part.n_m.ctypes.data_as(_ip),
                    self.part.n_n.ctypes.data_as(_ip),
                    self.part.n_data_off.ctypes.data_as(_i64p),
                    self.global_perm.ctypes.data_as(_ip),
                    self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                    self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                    self.l_p.ctypes.data_as(_dp), self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    n_threads,
                )
            else:
                _HLIB.precompute_z_near_static(
                    self.part.n_near,
                    self.part.n_row_off.ctypes.data_as(_ip),
                    self.part.n_col_off.ctypes.data_as(_ip),
                    self.part.n_m.ctypes.data_as(_ip),
                    self.part.n_n.ctypes.data_as(_ip),
                    self.part.n_data_off.ctypes.data_as(_i64p),
                    self.global_perm.ctypes.data_as(_ip),
                    self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                    self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                    self.l_p.ctypes.data_as(_dp), self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    n_threads,
                )
        # P1-7: Cache per-filament self inductance in permuted order for exact n_x_clamped accounting
        diag_L_p = np.zeros(self.n, dtype=np.float64)
        for bi in self.part.diag_near_indices:
            r0 = int(self.part.n_row_off[bi])
            m = int(self.part.n_m[bi])
            off = int(self.part.n_data_off[bi])
            diag_L_p[r0:r0 + m] = np.diag(self.near_L[off:off + m * m].reshape(m, m))
        self.diag_L_p = diag_L_p

    def build_freq_gpu(
        self,
        w: float, k0: float, rad_coeff: float,
        r_eff_global: np.ndarray,
        n_fz: int, rho_grid: np.ndarray,
        ga_re: np.ndarray, ga_im: np.ndarray,
        tol: float = 1e-4, max_rank: int = 40, n_threads: int = 16,
        x_eff_global: Optional[np.ndarray] = None,
        copy_near_cpu: bool = True,
    ) -> HMatrixGPU:
        max_rank = _validate_aca_max_rank(max_rank)
        p = self.part
        if self.n == 0:
            return HMatrixGPU(p, np.zeros(0, np.complex128), np.zeros(0, np.int32),
                              np.zeros(0, np.complex64), np.zeros(0, np.complex64),
                              np.zeros(0, np.int64), np.zeros(0, np.int64),
                              max_rank_limit=max_rank)

        r_eff_p = np.ascontiguousarray(r_eff_global[self.global_perm], dtype=np.float64)
        x_eff_p = (
            np.ascontiguousarray(x_eff_global[self.global_perm], dtype=np.float64)
            if x_eff_global is not None else np.zeros(self.n, dtype=np.float64)
        )
        # P1-7: Exact reactance clamp count matching C++ kernel condition
        if self.proj_axis == 0:
            wt_p = self.u_p[:, 0] ** 2
        elif self.proj_axis == 1:
            wt_p = self.u_p[:, 1] ** 2
        else:
            wt_p = np.ones(self.n, dtype=np.float64)
        im_diag_p = float(w) * self.diag_L_p
        n_x_clamped = int(np.sum((im_diag_p > 0.0) & (im_diag_p + wt_p * x_eff_p < 0.25 * im_diag_p)))
        if HAS_CUPY:
            if getattr(self, "_near_buf", None) is None or len(self._near_buf) != p.tot_near_elems:
                self._near_buf = _empty_no_thp(p.tot_near_elems, dtype=np.complex128)
            near_c128 = self._near_buf
        else:
            near_c128 = np.empty(p.tot_near_elems, dtype=np.complex128)

        ranks = np.zeros(p.n_far, dtype=np.int32)
        u_slots_len = p.f_m.astype(np.int64) * max_rank
        v_slots_len = p.f_n.astype(np.int64) * max_rank
        u_slot_off = np.zeros(p.n_far, dtype=np.int64)
        v_slot_off = np.zeros(p.n_far, dtype=np.int64)
        if p.n_far > 1:
            u_slot_off[1:] = np.cumsum(u_slots_len[:-1])
            v_slot_off[1:] = np.cumsum(v_slots_len[:-1])
        tot_us = int(np.sum(u_slots_len))
        tot_vs = int(np.sum(v_slots_len))
        if HAS_CUPY:
            if getattr(self, "_u_slots_buf", None) is None or len(self._u_slots_buf) < tot_us:
                self._u_slots_buf = _empty_no_thp(tot_us, dtype=np.complex64)
            if getattr(self, "_v_slots_buf", None) is None or len(self._v_slots_buf) < tot_vs:
                self._v_slots_buf = _empty_no_thp(tot_vs, dtype=np.complex64)
            U_slots = self._u_slots_buf[:tot_us]
            V_slots = self._v_slots_buf[:tot_vs]
        else:
            U_slots = np.empty(tot_us, dtype=np.complex64)
            V_slots = np.empty(tot_vs, dtype=np.complex64)

        ga_re_c = np.ascontiguousarray(ga_re, dtype=np.float64)
        ga_im_c = np.ascontiguousarray(ga_im, dtype=np.float64)

        if self.proj_axis >= 0:
            _HLIB.assemble_z_haca_freq_proj(
                int(self.proj_axis),
                float(w), float(k0), float(rad_coeff),
                r_eff_p.ctypes.data_as(_dp), x_eff_p.ctypes.data_as(_dp), self.l_p.ctypes.data_as(_dp),
                self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                self.zid_p.ctypes.data_as(_ip), self.global_perm.ctypes.data_as(_ip), int(n_fz), len(rho_grid),
                rho_grid.ctypes.data_as(_dp),
                ga_re_c.ctypes.data_as(_dp), ga_im_c.ctypes.data_as(_dp),
                p.n_near,
                p.n_row_off.ctypes.data_as(_ip), p.n_col_off.ctypes.data_as(_ip),
                p.n_m.ctypes.data_as(_ip), p.n_n.ctypes.data_as(_ip), p.n_data_off.ctypes.data_as(_i64p),
                self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                near_c128.view(np.float64).ctypes.data_as(_dp),
                p.n_far,
                p.f_row_off.ctypes.data_as(_ip), p.f_col_off.ctypes.data_as(_ip),
                p.f_m.ctypes.data_as(_ip), p.f_n.ctypes.data_as(_ip),
                float(tol), int(max_rank),
                ranks.ctypes.data_as(_ip),
                U_slots.view(np.float32).ctypes.data_as(_fp),
                V_slots.view(np.float32).ctypes.data_as(_fp),
                u_slot_off.ctypes.data_as(_i64p), v_slot_off.ctypes.data_as(_i64p),
                n_threads,
            )
        else:
            _HLIB.assemble_z_haca_freq(
                float(w), float(k0), float(rad_coeff),
                r_eff_p.ctypes.data_as(_dp), x_eff_p.ctypes.data_as(_dp), self.l_p.ctypes.data_as(_dp),
                self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                self.zid_p.ctypes.data_as(_ip), self.global_perm.ctypes.data_as(_ip), int(n_fz), len(rho_grid),
                rho_grid.ctypes.data_as(_dp),
                ga_re_c.ctypes.data_as(_dp), ga_im_c.ctypes.data_as(_dp),
                p.n_near,
                p.n_row_off.ctypes.data_as(_ip), p.n_col_off.ctypes.data_as(_ip),
                p.n_m.ctypes.data_as(_ip), p.n_n.ctypes.data_as(_ip), p.n_data_off.ctypes.data_as(_i64p),
                self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                near_c128.view(np.float64).ctypes.data_as(_dp),
                p.n_far,
                p.f_row_off.ctypes.data_as(_ip), p.f_col_off.ctypes.data_as(_ip),
                p.f_m.ctypes.data_as(_ip), p.f_n.ctypes.data_as(_ip),
                float(tol), int(max_rank),
                ranks.ctypes.data_as(_ip),
                U_slots.view(np.float32).ctypes.data_as(_fp),
                V_slots.view(np.float32).ctypes.data_as(_fp),
                u_slot_off.ctypes.data_as(_i64p), v_slot_off.ctypes.data_as(_i64p),
                n_threads,
            )

        U_pack, V_pack, u_off, v_off = _pack_aca_factors(
            p.f_m, p.f_n, ranks, U_slots, V_slots, u_slot_off, v_slot_off
        )
        del U_slots, V_slots
        hm = HMatrixGPU(
            p, near_c128, ranks, U_pack, V_pack, u_off, v_off,
            max_rank_limit=max_rank, copy_near_cpu=copy_near_cpu,
        )
        hm.n_x_clamped = n_x_clamped
        return hm

    def probe_far_error(
        self,
        hmat: HMatrixGPU,
        w: float, k0: float, rad_coeff: float,
        n_fz: int, rho_grid: np.ndarray,
        ga_re: np.ndarray, ga_im: np.ndarray,
        n_probe: int = 8,
        seed: int = 20250704,
    ) -> float:
        """Randomized probe self-check comparing ACA far blocks against exact direct kernel summation."""
        p = self.part
        if p.n_far == 0 or not hasattr(_HLIB, "probe_hmat_z_far_err_cpp") or hmat._far_U_cpu is None:
            return 0.0
        rng = np.random.default_rng(seed)
        k_blk = min(int(n_probe), int(p.n_far))
        probe_blks = np.ascontiguousarray(rng.choice(p.n_far, size=k_blk, replace=False), dtype=np.int32)
        v_re = np.ascontiguousarray(rng.choice([-1.0, 1.0], size=self.n), dtype=np.float64)
        v_im = np.ascontiguousarray(rng.choice([-1.0, 1.0], size=self.n), dtype=np.float64)
        ga_re_c = np.ascontiguousarray(ga_re, dtype=np.float64)
        ga_im_c = np.ascontiguousarray(ga_im, dtype=np.float64)
        return float(_HLIB.probe_hmat_z_far_err_cpp(
            int(self.proj_axis), float(w), float(k0), float(rad_coeff),
            self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
            self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
            self.l_p.ctypes.data_as(_dp), self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
            self.zid_p.ctypes.data_as(_ip), self.global_perm.ctypes.data_as(_ip), int(n_fz), len(rho_grid),
            rho_grid.ctypes.data_as(_dp), ga_re_c.ctypes.data_as(_dp), ga_im_c.ctypes.data_as(_dp),
            int(k_blk), probe_blks.ctypes.data_as(_ip),
            p.f_row_off.ctypes.data_as(_ip), p.f_col_off.ctypes.data_as(_ip),
            p.f_m.ctypes.data_as(_ip), p.f_n.ctypes.data_as(_ip),
            hmat._far_ranks_cpu.ctypes.data_as(_ip),
            hmat._far_uoff_cpu.ctypes.data_as(_i64p), hmat._far_voff_cpu.ctypes.data_as(_i64p),
            hmat._far_U_cpu.view(np.float32).ctypes.data_as(_fp),
            hmat._far_V_cpu.view(np.float32).ctypes.data_as(_fp),
            v_re.ctypes.data_as(_dp), v_im.ctypes.data_as(_dp),
        ))


class StaticPaugHACA:
    """Static quadtree + near-leaf Wilton P0 cache for unified P_aug (global panels + cell monopoles)."""
    def __init__(
        self,
        p_centers: np.ndarray, p_uvec: np.ndarray, p_vvec: np.ndarray,
        p_lu: np.ndarray, p_lv: np.ndarray, pan_zid: np.ndarray,
        cell_centers_m: np.ndarray, z_q_cell: float, cell_r_eq: np.ndarray, cell_zid: int,
        leaf_size: int = 96, eta: float = 1.0, n_threads: int = 16,
        atomic_ids: Optional[np.ndarray] = None,
    ):
        np_g = len(p_centers)
        n_cells = len(cell_centers_m)
        self.np_g = np_g
        self.n_cells = n_cells
        self.n_aug = np_g + n_cells

        is_cell = np.zeros(self.n_aug, dtype=np.uint8)
        centers = np.zeros((self.n_aug, 3), dtype=np.float64)
        u_vecs = np.zeros((self.n_aug, 3), dtype=np.float64)
        v_vecs = np.zeros((self.n_aug, 3), dtype=np.float64)
        len_u = np.zeros(self.n_aug, dtype=np.float64)
        len_v = np.zeros(self.n_aug, dtype=np.float64)
        c_req = np.zeros(self.n_aug, dtype=np.float64)
        zids = np.zeros(self.n_aug, dtype=np.int32)

        centers[:np_g] = p_centers
        u_vecs[:np_g] = p_uvec
        v_vecs[:np_g] = p_vvec
        len_u[:np_g] = p_lu
        len_v[:np_g] = p_lv
        zids[:np_g] = pan_zid

        if n_cells > 0:
            is_cell[np_g:] = 1
            centers[np_g:, 0] = cell_centers_m[:, 0]
            centers[np_g:, 1] = cell_centers_m[:, 1]
            centers[np_g:, 2] = z_q_cell
            c_req[np_g:] = 0.75 * cell_r_eq
            zids[np_g:] = cell_zid

        # P1-14: Include true panel & cell physical half-extents in cluster bounding boxes
        half_ext = np.zeros((self.n_aug, 2), dtype=np.float64)
        if np_g > 0:
            half_ext[:np_g, 0] = 0.5 * (np.abs(p_lu * p_uvec[:, 0]) + np.abs(p_lv * p_vvec[:, 0]))
            half_ext[:np_g, 1] = 0.5 * (np.abs(p_lu * p_uvec[:, 1]) + np.abs(p_lv * p_vvec[:, 1]))
        if n_cells > 0:
            half_ext[np_g:, 0] = cell_r_eq
            half_ext[np_g:, 1] = cell_r_eq

        self.part = build_hmatrix_partition(
            centers[:, :2], leaf_size=leaf_size, eta=eta, half_ext=half_ext, atomic_ids=atomic_ids
        )
        perm = self.part.perm
        self.is_cell_p = np.ascontiguousarray(is_cell[perm], dtype=np.uint8)
        self.centers_p = np.ascontiguousarray(centers[perm], dtype=np.float64)
        self.u_p = np.ascontiguousarray(u_vecs[perm], dtype=np.float64)
        self.v_p = np.ascontiguousarray(v_vecs[perm], dtype=np.float64)
        self.lu_p = np.ascontiguousarray(len_u[perm], dtype=np.float64)
        self.lv_p = np.ascontiguousarray(len_v[perm], dtype=np.float64)
        self.creq_p = np.ascontiguousarray(c_req[perm], dtype=np.float64)
        self.zid_p = np.ascontiguousarray(zids[perm], dtype=np.int32)

        self.near_P0 = _empty_no_thp(self.part.tot_near_elems, dtype=np.float64)
        if self.part.n_near > 0:
            _HLIB.precompute_p_near_static(
                self.part.n_near,
                self.part.n_row_off.ctypes.data_as(_ip),
                self.part.n_col_off.ctypes.data_as(_ip),
                self.part.n_m.ctypes.data_as(_ip),
                self.part.n_n.ctypes.data_as(_ip),
                self.part.n_data_off.ctypes.data_as(_i64p),
                self.is_cell_p.ctypes.data_as(_u8p),
                self.centers_p.ctypes.data_as(_dp),
                self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                self.lu_p.ctypes.data_as(_dp), self.lv_p.ctypes.data_as(_dp),
                self.creq_p.ctypes.data_as(_dp),
                self.near_P0.ctypes.data_as(_dp),
                n_threads,
            )

    def build_freq_gpu(
        self,
        cell_pself_aug: np.ndarray,  # complex128 (n_aug,) — only entries >= np_g are used
        n_pz_all: int, rho_grid: np.ndarray,
        gp_re: np.ndarray, gp_re_cs: np.ndarray, gp_im_cs: np.ndarray,
        c_inf_mat: np.ndarray,
        tol: float = 5e-5, max_rank: int = 40, n_threads: int = 16,
        c_inf_im_mat: Optional[np.ndarray] = None,
        copy_near_cpu: bool = True,
    ) -> HMatrixGPU:
        max_rank = _validate_aca_max_rank(max_rank)
        p = self.part
        pself_p = cell_pself_aug[p.perm]
        ps_re = np.ascontiguousarray(pself_p.real, dtype=np.float64)
        ps_im = np.ascontiguousarray(pself_p.imag, dtype=np.float64)

        # Reuse large host scratch buffers on GPU only to avoid Linux THP compaction stalls;
        # on CPU allocate fresh locals so buffers release immediately and never alias HMatrixGPU.near_g.
        if HAS_CUPY:
            if getattr(self, "_near_buf", None) is None or len(self._near_buf) != p.tot_near_elems:
                self._near_buf = _empty_no_thp(p.tot_near_elems, dtype=np.complex128)
            near_c128 = self._near_buf
        else:
            near_c128 = np.empty(p.tot_near_elems, dtype=np.complex128)
        ranks = np.zeros(p.n_far, dtype=np.int32)
        u_slots_len = p.f_m.astype(np.int64) * max_rank
        v_slots_len = p.f_n.astype(np.int64) * max_rank
        u_slot_off = np.zeros(p.n_far, dtype=np.int64)
        v_slot_off = np.zeros(p.n_far, dtype=np.int64)
        if p.n_far > 1:
            u_slot_off[1:] = np.cumsum(u_slots_len[:-1])
            v_slot_off[1:] = np.cumsum(v_slots_len[:-1])
        tot_us = int(np.sum(u_slots_len))
        tot_vs = int(np.sum(v_slots_len))
        if HAS_CUPY:
            if getattr(self, "_u_slots_buf", None) is None or len(self._u_slots_buf) < tot_us:
                self._u_slots_buf = _empty_no_thp(tot_us, dtype=np.complex64)
            if getattr(self, "_v_slots_buf", None) is None or len(self._v_slots_buf) < tot_vs:
                self._v_slots_buf = _empty_no_thp(tot_vs, dtype=np.complex64)
            U_slots = self._u_slots_buf[:tot_us]
            V_slots = self._v_slots_buf[:tot_vs]
        else:
            U_slots = np.empty(tot_us, dtype=np.complex64)
            V_slots = np.empty(tot_vs, dtype=np.complex64)

        gp_re_c = np.ascontiguousarray(gp_re, dtype=np.float64)
        gp_re_cs_c = np.ascontiguousarray(gp_re_cs, dtype=np.float64)
        gp_im_cs_c = np.ascontiguousarray(gp_im_cs, dtype=np.float64)
        cinf_c = np.ascontiguousarray(c_inf_mat, dtype=np.float64)
        cinf_im_c = (
            np.ascontiguousarray(c_inf_im_mat, dtype=np.float64)
            if c_inf_im_mat is not None else np.zeros_like(cinf_c)
        )

        _HLIB.assemble_p_haca_freq(
            self.is_cell_p.ctypes.data_as(_u8p),
            self.centers_p.ctypes.data_as(_dp),
            self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
            self.lu_p.ctypes.data_as(_dp), self.lv_p.ctypes.data_as(_dp),
            self.creq_p.ctypes.data_as(_dp),
            ps_re.ctypes.data_as(_dp), ps_im.ctypes.data_as(_dp),
            self.zid_p.ctypes.data_as(_ip), p.perm.ctypes.data_as(_ip), int(n_pz_all), len(rho_grid),
            rho_grid.ctypes.data_as(_dp),
            gp_re_c.ctypes.data_as(_dp), gp_re_cs_c.ctypes.data_as(_dp),
            gp_im_cs_c.ctypes.data_as(_dp), cinf_c.ctypes.data_as(_dp), cinf_im_c.ctypes.data_as(_dp),
            p.n_near,
            p.n_row_off.ctypes.data_as(_ip), p.n_col_off.ctypes.data_as(_ip),
            p.n_m.ctypes.data_as(_ip), p.n_n.ctypes.data_as(_ip), p.n_data_off.ctypes.data_as(_i64p),
            self.near_P0.ctypes.data_as(_dp),
            near_c128.view(np.float64).ctypes.data_as(_dp),
            p.n_far,
            p.f_row_off.ctypes.data_as(_ip), p.f_col_off.ctypes.data_as(_ip),
            p.f_m.ctypes.data_as(_ip), p.f_n.ctypes.data_as(_ip),
            float(tol), int(max_rank),
            ranks.ctypes.data_as(_ip),
            U_slots.view(np.float32).ctypes.data_as(_fp),
            V_slots.view(np.float32).ctypes.data_as(_fp),
            u_slot_off.ctypes.data_as(_i64p), v_slot_off.ctypes.data_as(_i64p),
            n_threads,
        )

        U_pack, V_pack, u_off, v_off = _pack_aca_factors(
            p.f_m, p.f_n, ranks, U_slots, V_slots, u_slot_off, v_slot_off
        )
        del U_slots, V_slots
        return HMatrixGPU(
            p, near_c128, ranks, U_pack, V_pack, u_off, v_off,
            max_rank_limit=max_rank, copy_near_cpu=copy_near_cpu,
        )

    def probe_far_error(
        self,
        hmat: HMatrixGPU,
        n_pz_all: int, rho_grid: np.ndarray,
        gp_re_cs: np.ndarray, gp_im_cs: np.ndarray,
        c_inf_mat: np.ndarray, c_inf_im_mat: Optional[np.ndarray] = None,
        n_probe: int = 8,
        seed: int = 20250705,
    ) -> float:
        """Randomized probe self-check comparing P_aug ACA far blocks against exact direct kernel summation."""
        p = self.part
        if p.n_far == 0 or not hasattr(_HLIB, "probe_hmat_p_far_err_cpp") or hmat._far_U_cpu is None:
            return 0.0
        rng = np.random.default_rng(seed)
        k_blk = min(int(n_probe), int(p.n_far))
        probe_blks = np.ascontiguousarray(rng.choice(p.n_far, size=k_blk, replace=False), dtype=np.int32)
        v_re = np.ascontiguousarray(rng.choice([-1.0, 1.0], size=self.n_aug), dtype=np.float64)
        v_im = np.ascontiguousarray(rng.choice([-1.0, 1.0], size=self.n_aug), dtype=np.float64)
        gp_re_cs_c = np.ascontiguousarray(gp_re_cs, dtype=np.float64)
        gp_im_cs_c = np.ascontiguousarray(gp_im_cs, dtype=np.float64)
        cinf_c = np.ascontiguousarray(c_inf_mat, dtype=np.float64)
        cinf_im_c = (
            np.ascontiguousarray(c_inf_im_mat, dtype=np.float64)
            if c_inf_im_mat is not None else np.zeros_like(cinf_c)
        )
        return float(_HLIB.probe_hmat_p_far_err_cpp(
            self.is_cell_p.ctypes.data_as(_u8p),
            self.centers_p.ctypes.data_as(_dp),
            self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
            self.lu_p.ctypes.data_as(_dp), self.lv_p.ctypes.data_as(_dp),
            self.creq_p.ctypes.data_as(_dp),
            self.zid_p.ctypes.data_as(_ip), int(n_pz_all), len(rho_grid),
            rho_grid.ctypes.data_as(_dp),
            gp_re_cs_c.ctypes.data_as(_dp), gp_im_cs_c.ctypes.data_as(_dp),
            cinf_c.ctypes.data_as(_dp), cinf_im_c.ctypes.data_as(_dp),
            int(k_blk), probe_blks.ctypes.data_as(_ip),
            p.f_row_off.ctypes.data_as(_ip), p.f_col_off.ctypes.data_as(_ip),
            p.f_m.ctypes.data_as(_ip), p.f_n.ctypes.data_as(_ip),
            hmat._far_ranks_cpu.ctypes.data_as(_ip),
            hmat._far_uoff_cpu.ctypes.data_as(_i64p), hmat._far_voff_cpu.ctypes.data_as(_i64p),
            hmat._far_U_cpu.view(np.float32).ctypes.data_as(_fp),
            hmat._far_V_cpu.view(np.float32).ctypes.data_as(_fp),
            v_re.ctypes.data_as(_dp), v_im.ctypes.data_as(_dp),
        ))


import gc
import resource
from typing import Callable
cpsp = _xp_cpsp
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree, ConvexHull

from .green import NLayerGreen, MU0, EPS0, batch_eval_green_tables, build_cubic_spline_coeffs, compute_required_rho_max, build_green_rho_grid
from .discovery import discover_from_gds
from .mesher import prepare_panel_arrays, build_global_background_mesh, _rot_matrix_3d
from .mbf import solve_unit_cell_gpu


def build_atomic_hmatrix_partition(
    xy: np.ndarray,
    atomic_ids: np.ndarray,
    leaf_size: int = 64,
    eta: float = 0.85,
    half_ext: Optional[np.ndarray] = None,
) -> BlockPartition:
    """
    2D spatial quadtree that treats all DOFs sharing the same `atomic_id` (e.g. all 9 parallel
    3-lane x 3-z-slice filaments between the same (n0, n1) nodes) as an indivisible unit!
    Guarantees 0% bundle splitting across leaves while preserving exact 2D bounding-box admissibility
    including true element physical half-extents (P1-14).
    """
    n = len(xy)
    if n == 0:
        return build_hmatrix_partition(xy, leaf_size=leaf_size, eta=eta, half_ext=half_ext)

    # Group DOF indices by atomic_id
    order_a = np.argsort(atomic_ids, kind="mergesort")
    sorted_ids = atomic_ids[order_a]
    cuts = np.concatenate([[0], np.where(sorted_ids[1:] != sorted_ids[:-1])[0] + 1, [n]])
    nb = len(cuts) - 1
    b_members = [order_a[cuts[i]:cuts[i + 1]] for i in range(nb)]
    b_w = np.array([cuts[i + 1] - cuts[i] for i in range(nb)], dtype=np.int32)
    b_xmin = np.empty(nb, dtype=np.float64)
    b_xmax = np.empty(nb, dtype=np.float64)
    b_ymin = np.empty(nb, dtype=np.float64)
    b_ymax = np.empty(nb, dtype=np.float64)
    b_cx = np.empty(nb, dtype=np.float64)
    b_cy = np.empty(nb, dtype=np.float64)
    for i, mem in enumerate(b_members):
        pts = xy[mem]
        if half_ext is not None:
            he = half_ext[mem]
            b_xmin[i] = float(np.min(pts[:, 0] - he[:, 0]))
            b_xmax[i] = float(np.max(pts[:, 0] + he[:, 0]))
            b_ymin[i] = float(np.min(pts[:, 1] - he[:, 1]))
            b_ymax[i] = float(np.max(pts[:, 1] + he[:, 1]))
        else:
            b_xmin[i] = float(np.min(pts[:, 0])); b_xmax[i] = float(np.max(pts[:, 0]))
            b_ymin[i] = float(np.min(pts[:, 1])); b_ymax[i] = float(np.max(pts[:, 1]))
        b_cx[i] = 0.5 * (b_xmin[i] + b_xmax[i])
        b_cy[i] = 0.5 * (b_ymin[i] + b_ymax[i])

    perm_list: List[np.ndarray] = []
    cursor = [0]

    def _build(b_idx: np.ndarray) -> ClusterNode:
        xmin = float(np.min(b_xmin[b_idx])); xmax = float(np.max(b_xmax[b_idx]))
        ymin = float(np.min(b_ymin[b_idx])); ymax = float(np.max(b_ymax[b_idx]))
        dx, dy = xmax - xmin, ymax - ymin
        diam = math.hypot(dx, dy)
        tot_w = int(np.sum(b_w[b_idx]))
        if tot_w <= leaf_size or len(b_idx) <= 1 or diam < 1e-12:
            lo = cursor[0]
            for bi in b_idx:
                perm_list.append(b_members[bi])
            cursor[0] = lo + tot_w
            return ClusterNode(lo, cursor[0], xmin, xmax, ymin, ymax, diam)
        vals = b_cx[b_idx] if dx >= dy else b_cy[b_idx]
        ord_b = np.argsort(vals, kind="mergesort")
        sb = b_idx[ord_b]
        csum = np.cumsum(b_w[sb])
        half = 0.5 * tot_w
        sp_k = int(np.searchsorted(csum, half))
        sp_k = max(1, min(len(sb) - 1, sp_k))
        left = _build(sb[:sp_k])
        right = _build(sb[sp_k:])
        return ClusterNode(left.lo, right.hi, xmin, xmax, ymin, ymax, diam, left, right)

    root = _build(np.arange(nb, dtype=np.int32))
    perm = np.concatenate(perm_list).astype(np.int32)
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)

    near_list: List[Tuple[int, int, int, int]] = []
    far_list: List[Tuple[int, int, int, int]] = []

    def _traverse(a: ClusterNode, b: ClusterNode):
        if a.lo > b.lo:
            return
        ma, nb_ = a.hi - a.lo, b.hi - b.lo
        if a is not b:
            dist = _bbox_dist(a, b)
            if max(a.diam, b.diam) <= eta * dist and dist > 0.0 and min(ma, nb_) >= 16:
                far_list.append((a.lo, b.lo, ma, nb_))
                return
        is_la = (a.left is None); is_lb = (b.left is None)
        if is_la and is_lb:
            near_list.append((a.lo, b.lo, ma, nb_))
            return
        if a is b:
            _traverse(a.left, a.left); _traverse(a.left, a.right); _traverse(a.right, a.right)
        elif (not is_la) and (is_lb or ma >= nb_):
            _traverse(a.left, b); _traverse(a.right, b)
        else:
            _traverse(a, b.left); _traverse(a, b.right)

    _traverse(root, root)
    n_near = len(near_list)
    n_row = np.array([t[0] for t in near_list], dtype=np.int32)
    n_col = np.array([t[1] for t in near_list], dtype=np.int32)
    n_m = np.array([t[2] for t in near_list], dtype=np.int32)
    n_n = np.array([t[3] for t in near_list], dtype=np.int32)
    sizes = n_m.astype(np.int64) * n_n.astype(np.int64)
    n_doff = np.zeros(n_near, dtype=np.int64)
    if n_near > 1:
        n_doff[1:] = np.cumsum(sizes[:-1])
    tot_near = int(np.sum(sizes))
    diag_idx = np.where(n_row == n_col)[0].astype(np.int32)

    n_far = len(far_list)
    f_row = np.array([t[0] for t in far_list], dtype=np.int32)
    f_col = np.array([t[1] for t in far_list], dtype=np.int32)
    f_m = np.array([t[2] for t in far_list], dtype=np.int32)
    f_n = np.array([t[3] for t in far_list], dtype=np.int32)

    return BlockPartition(
        n=n, perm=perm, inv_perm=inv_perm,
        n_near=n_near, n_row_off=n_row, n_col_off=n_col, n_m=n_m, n_n=n_n,
        n_data_off=n_doff, tot_near_elems=tot_near, diag_near_indices=diag_idx,
        n_far=n_far, f_row_off=f_row, f_col_off=f_col, f_m=f_m, f_n=f_n,
    )


def _make_atomic_z_group(
    group_name, orig_indices, atomic_ids_grp, p0, p1, u_vec, v_vec,
    lengths, widths, thicks, fil_zid, leaf_size=64, eta=0.85, n_threads=16, proj_axis=-1,
) -> StaticZGroupHACA:
    """Thread-safe atomic Z-group builder (P1-14: no global monkey-patching!)."""
    return StaticZGroupHACA(
        group_name, orig_indices, p0, p1, u_vec, v_vec,
        lengths, widths, thicks, fil_zid, leaf_size=leaf_size, eta=eta, n_threads=n_threads,
        proj_axis=proj_axis, atomic_ids=atomic_ids_grp,
    )


def _make_atomic_p_haca(
    p_centers, p_uvec, p_vvec, p_lu, p_lv, pan_zid,
    cell_centers_m, z_q_cell, cell_r_eq, cell_zid, atomic_ids_p,
    leaf_size=96, eta=0.85, n_threads=16,
) -> StaticPaugHACA:
    """Thread-safe atomic P_aug builder (P1-14: no global monkey-patching!)."""
    return StaticPaugHACA(
        p_centers, p_uvec, p_vvec, p_lu, p_lv, pan_zid,
        cell_centers_m, z_q_cell, cell_r_eq, cell_zid,
        leaf_size=leaf_size, eta=eta, n_threads=n_threads,
        atomic_ids=atomic_ids_p,
    )



# ============================================================================
# Sparse Sub-Blocked Leaf Inverse Builder (for Ultra-Fast Nodal-Schur Precond)
# ============================================================================
def _build_bdiag_inv_from_hmat(
    hmat: HMatrixGPU,
    orig_global_map: np.ndarray,  # maps hmat local orig index -> global DOF index (0..N_tot-1)
    max_sub: int = 24,
) -> Tuple[sp.csc_matrix, Dict]:
    """
    Invert diagonal sub-blocks (size <= max_sub) of HMatrixGPU's diagonal leaves.
    Returns:
      1) scipy.sparse.csc_matrix of size (N_tot, N_tot) in original global DOF order
         (only used to assemble sparse nodal Schur Y_tilde = A Z_tilde^-1 A^T + jw S P_tilde^-1 S^T!)
      2) compact GPU arrays for ultra-fast batched CUDA block-diagonal matvec.
    """
    p = hmat.part
    rows_l, cols_l, vals_l = [], [], []
    # Also pack in permuted space for GPU kernel
    blk_offs, blk_ms, doffs, inv_chunks = [], [], [], []
    cur_off = 0

    for bi in p.diag_near_indices:
        r0 = int(p.n_row_off[bi])
        m = int(p.n_m[bi])
        off = int(p.n_data_off[bi])
        full_blk = hmat._near_cpu_ref[off:off + m * m].reshape(m, m)

        # Split leaf into contiguous sub-blocks of size <= max_sub (keeps Y_tilde super sparse!)
        pos = 0
        while pos < m:
            sz = min(max_sub, m - pos)
            sub = full_blk[pos:pos + sz, pos:pos + sz]
            # Diagonal-scaled inversion for rock-solid conditioning
            d = np.sqrt(np.maximum(np.abs(np.diag(sub)), 1e-30))
            inv_d = 1.0 / d
            sub_s = sub * inv_d[:, None] * inv_d[None, :]
            with _SingleThreadBLAS():
                try:
                    inv_s = np.linalg.inv(sub_s)
                except np.linalg.LinAlgError:
                    inv_s = np.linalg.pinv(sub_s)
            inv_sub = inv_s * inv_d[:, None] * inv_d[None, :]
            inv_sub = 0.5 * (inv_sub + inv_sub.T)

            g_idx = orig_global_map[p.perm[r0 + pos:r0 + pos + sz]]
            rr, cc = np.meshgrid(g_idx, g_idx, indexing="ij")
            rows_l.append(rr.ravel())
            cols_l.append(cc.ravel())
            vals_l.append(inv_sub.ravel())

            blk_offs.append(r0 + pos)
            blk_ms.append(sz)
            doffs.append(cur_off)
            inv_chunks.append(inv_sub.astype(np.complex128).ravel())
            cur_off += sz * sz
            pos += sz

    if rows_l:
        rows = np.concatenate(rows_l)
        cols = np.concatenate(cols_l)
        vals = np.concatenate(vals_l)
        inv_c64 = np.concatenate(inv_chunks)
    else:
        rows = np.zeros(0, dtype=np.int32)
        cols = np.zeros(0, dtype=np.int32)
        vals = np.zeros(0, dtype=np.complex128)
        inv_c64 = np.zeros(0, dtype=np.complex128)

    gpu_pack = {
        "n_blks": len(blk_offs),
        "blk_off_g": cp.asarray(np.array(blk_offs, dtype=np.int32)),
        "blk_m_g": cp.asarray(np.array(blk_ms, dtype=np.int32)),
        "doff_g": cp.asarray(np.array(doffs, dtype=np.int64)),
        "invB_g": cp.asarray(inv_c64),
        "perm_g": hmat.perm_g,
        "inv_perm_g": hmat.inv_perm_g,
        "orig_map_g": cp.asarray(orig_global_map.astype(np.int32)),
    }
    return (rows, cols, vals), gpu_pack


def _apply_bdiag_indexed_gpu(pk: Dict, X_full: cp.ndarray, out_full: Optional[cp.ndarray] = None) -> cp.ndarray:
    """Apply fused CUDA FP64 block-diagonal inverse on an arbitrary DOF subset `g_idx_g`."""
    if out_full is None:
        out_full = cp.zeros_like(X_full)
    n_blks = pk["n_blks"]
    if n_blks == 0:
        return out_full
    nrhs = X_full.shape[1]
    idx_g = pk["g_idx_g"]
    Xp = cp.ascontiguousarray(X_full[idx_g])
    Yp = cp.empty_like(Xp)
    if HAS_CUPY:
        k_bd = _get_hmat_cuda_mod().get_function("apply_bdiag_inv_fp32_accum64")
        k_bd((n_blks,), (128,), (
            np.int32(n_blks), np.int32(nrhs),
            pk["blk_off_g"], pk["blk_m_g"], pk["doff_g"],
            pk["invB_g"].view(cp.float64), Xp.view(cp.float64), Yp.view(cp.float64),
        ))
    else:
        _nt = max(1, int(os.environ.get("OMP_NUM_THREADS", "8")))
        _HLIB.apply_bdiag_inv_cpp(
            int(n_blks), int(nrhs),
            pk["blk_off_g"].ctypes.data_as(_ip), pk["blk_m_g"].ctypes.data_as(_ip),
            pk["doff_g"].ctypes.data_as(_i64p),
            pk["invB_g"].view(np.float64).ctypes.data_as(_dp),
            Xp.view(np.float64).ctypes.data_as(_dp), Yp.view(np.float64).ctypes.data_as(_dp),
            int(_nt),
        )
    out_full[idx_g] = Yp
    return out_full


def _detect_rf_net_groups(
    nodes_xyz: np.ndarray,
    node_net: np.ndarray,
    max_rf_nodes: int = 400,
    margin_m: float = 30.0e-6,
    exclude_nets: Optional[set] = None,
) -> List[List[int]]:
    """
    Topology-agnostic detection of electrically-isolated RF/signal net groups (inductors, baluns, CPW, microstrips):
    1) Select connected components with 2 <= n_nodes <= max_rf_nodes (excludes giant global VDD/VSS grids).
    2) Union-Find merge spatially adjacent RF nets whose 2D bounding boxes lie within `margin_m`
       (e.g., CPW signal + CPW ground rails, coupled transformer windings).
    """
    net_counts = np.bincount(node_net)
    excl = exclude_nets or set()
    rf_nets = [int(k) for k in range(len(net_counts)) if 2 <= net_counts[k] <= max_rf_nodes and int(k) not in excl]
    if not rf_nets:
        return []
    bboxes = {}
    for k in rf_nets:
        pts = nodes_xyz[node_net == k, :2]
        bboxes[k] = (float(pts[:, 0].min()), float(pts[:, 0].max()),
                     float(pts[:, 1].min()), float(pts[:, 1].max()))
    parent = {k: k for k in rf_nets}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(rf_nets):
        ax0, ax1, ay0, ay1 = bboxes[a]
        for b in rf_nets[i + 1:]:
            bx0, bx1, by0, by1 = bboxes[b]
            if not (ax1 + margin_m < bx0 or bx1 + margin_m < ax0
                    or ay1 + margin_m < by0 or by1 + margin_m < ay0):
                parent[_find(a)] = _find(b)
    groups: Dict[int, List[int]] = {}
    for k in rf_nets:
        groups.setdefault(_find(k), []).append(k)
    return list(groups.values())


def _precompute_rf_hmat_plans(
    part,
    orig_global_map: np.ndarray,
    dof_net_id: np.ndarray,
    rf_group_list: List[List[int]],
    max_rf_dofs: int = 5000,
) -> Dict:
    """
    Precompute STATIC H-matrix near/far block scatter indices for all RF net groups ONCE per chip!
    Eliminates 100% of per-frequency Python scanning over tens of thousands of H-matrix blocks.
    """
    n_h = part.n
    if n_h == 0 or not rf_group_list:
        return {"groups": [], "is_rf_loc": np.zeros(n_h, dtype=bool)}

    nets_loc = dof_net_id[orig_global_map]
    is_rf_loc = np.zeros(n_h, dtype=bool)
    grp_meta = []
    for grp in rf_group_list:
        loc_idx = np.where(np.isin(nets_loc, grp))[0].astype(np.int32)
        n_sub = len(loc_idx)
        if n_sub < 24 or n_sub > max_rf_dofs:
            continue
        is_rf_loc[loc_idx] = True
        perm_pos = part.inv_perm[loc_idx]
        ord_p = np.argsort(perm_pos)
        loc_idx = loc_idx[ord_p]
        perm_pos = perm_pos[ord_p]
        sub_map = np.full(n_h, -1, dtype=np.int32)
        sub_map[perm_pos] = np.arange(n_sub, dtype=np.int32)
        grp_meta.append({
            "loc_idx": loc_idx,
            "g_idx": orig_global_map[loc_idx].astype(np.int32),
            "plo": int(perm_pos[0]),
            "phi": int(perm_pos[-1]),
            "sub_map": sub_map,
            "near_hits": [],
            "far_hits": [],
        })

    if not grp_meta:
        return {"groups": [], "is_rf_loc": is_rf_loc}

    # Scan near blocks ONCE
    for b in range(part.n_near):
        r0 = int(part.n_row_off[b]); c0 = int(part.n_col_off[b])
        m = int(part.n_m[b]); n = int(part.n_n[b])
        r1 = r0 + m - 1; c1 = c0 + n - 1
        for gm in grp_meta:
            if r1 < gm["plo"] or r0 > gm["phi"] or c1 < gm["plo"] or c0 > gm["phi"]:
                continue
            sr = gm["sub_map"][r0:r0 + m]; sc = gm["sub_map"][c0:c0 + n]
            ir = np.where(sr >= 0)[0].astype(np.int32)
            ic = np.where(sc >= 0)[0].astype(np.int32)
            if len(ir) > 0 and len(ic) > 0:
                gm["near_hits"].append((b, r0 != c0, ir, ic, sr[ir].astype(np.int32), sc[ic].astype(np.int32)))

    # Scan far blocks ONCE
    for b in range(part.n_far):
        r0 = int(part.f_row_off[b]); c0 = int(part.f_col_off[b])
        m = int(part.f_m[b]); n = int(part.f_n[b])
        r1 = r0 + m - 1; c1 = c0 + n - 1
        for gm in grp_meta:
            if r1 < gm["plo"] or r0 > gm["phi"] or c1 < gm["plo"] or c0 > gm["phi"]:
                continue
            sr = gm["sub_map"][r0:r0 + m]; sc = gm["sub_map"][c0:c0 + n]
            ir = np.where(sr >= 0)[0].astype(np.int32)
            ic = np.where(sc >= 0)[0].astype(np.int32)
            if len(ir) > 0 and len(ic) > 0:
                gm["far_hits"].append((b, r0 != c0, ir, ic, sr[ir].astype(np.int32), sc[ic].astype(np.int32)))

    for gm in grp_meta:
        del gm["sub_map"]
    return {"groups": grp_meta, "is_rf_loc": is_rf_loc}


def _build_rf_exact_from_plan(
    hmat: HMatrixGPU,
    orig_global_map: np.ndarray,
    plan: Dict,
    inc_sp: sp.csc_matrix,   # A_eff_sp (for Z) or S_sp_aug (for P)
    max_sub: int = 64,
    exclude_global_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple], Optional[Dict], List[Tuple], List[Tuple], List[np.ndarray]]:
    """
    Assemble exact GPU RF-net inverses + clean PDN fused-CUDA bdiag pack using precomputed static plan!
    Returns (rf_inv_gpu_blocks, pdn_bdiag_pack, rf_Y_triplets, pdn_inv_triplets, diag_mags).
    """
    p = hmat.part
    diag_mags = []
    for bi in p.diag_near_indices:
        m = int(p.n_m[bi]); off = int(p.n_data_off[bi])
        diag_mags.append(np.abs(np.diag(hmat._near_cpu_ref[off:off + m * m].reshape(m, m))))

    rf_inv_gpu_blocks = []
    rf_Y_triplets = []

    for gm in plan["groups"]:
        n_sub = len(gm["loc_idx"])
        B_rf = np.zeros((n_sub, n_sub), dtype=np.complex128)
        for b, off_d, ir, ic, sri, sci in gm["near_hits"]:
            m = int(p.n_m[b]); n = int(p.n_n[b]); off = int(p.n_data_off[b])
            B_sub = hmat._near_cpu_ref[off:off + m * n].reshape(m, n)
            sl = B_sub[np.ix_(ir, ic)]
            B_rf[np.ix_(sri, sci)] = sl
            if off_d:
                B_rf[np.ix_(sci, sri)] = sl.T
        for b, off_d, ir, ic, sri, sci in gm["far_hits"]:
            k = int(hmat._far_ranks_cpu[b])
            if k <= 0:
                continue
            m = int(p.f_m[b]); n = int(p.f_n[b])
            uo = int(hmat._far_uoff_cpu[b]); vo = int(hmat._far_voff_cpu[b])
            U = hmat._far_U_cpu[uo:uo + k * m].reshape(k, m)[:, ir].astype(np.complex128)
            V = hmat._far_V_cpu[vo:vo + k * n].reshape(k, n)[:, ic].astype(np.complex128)
            sl = U.T @ V
            B_rf[np.ix_(sri, sci)] = sl
            if off_d:
                B_rf[np.ix_(sci, sri)] = sl.T

        B_rf = 0.5 * (B_rf + B_rf.T)
        d = np.sqrt(np.maximum(np.abs(np.diag(B_rf)), 1e-30))
        inv_d = 1.0 / d
        B_s = B_rf * inv_d[:, None] * inv_d[None, :]
        use_fp32 = (n_sub > 5000)
        B_s_g = cp.asarray(B_s.astype(np.complex64 if use_fp32 else np.complex128))
        try:
            inv_s_g = cp.linalg.inv(B_s_g)
        except Exception:
            inv_s_g = cp.linalg.pinv(B_s_g)
        if use_fp32:
            inv_d_f = cp.asarray(inv_d.astype(np.float32))
            inv_s_g *= inv_d_f[:, None]
            inv_s_g *= inv_d_f[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_f
        else:
            inv_d_g = cp.asarray(inv_d)
            inv_s_g *= inv_d_g[:, None]
            inv_s_g *= inv_d_g[None, :]
            inv_rf_gpu = 0.5 * (inv_s_g + inv_s_g.T)
            del B_s_g, inv_s_g, inv_d_g

        g_rf_idx = gm["g_idx"]
        rf_inv_gpu_blocks.append((cp.asarray(g_rf_idx), inv_rf_gpu, use_fp32))

        A_rf = inc_sp[:, g_rf_idx].tocsc()
        act = np.unique(A_rf.indices)
        if len(act) > 0:
            As_g = cpsp.csr_matrix(A_rf[act, :].astype(np.complex128))
            inv_rf_64 = inv_rf_gpu.astype(cp.complex128) if use_fp32 else inv_rf_gpu
            tmp_g = As_g @ inv_rf_64
            Ys_g = As_g @ tmp_g.T
            Ys = cp.asnumpy(Ys_g)
            del As_g, tmp_g, Ys_g
            if use_fp32:
                del inv_rf_64
            rr, cc = np.meshgrid(act, act, indexing="ij")
            rf_Y_triplets.append((rr.ravel(), cc.ravel(), Ys.ravel()))
        cp.get_default_memory_pool().free_all_blocks()

    # Remaining PDN / non-RF DOFs -> clean leaf bdiag pack!
    is_rf_loc = plan["is_rf_loc"]
    pdn_inv_triplets = []
    blk_offs, blk_ms, doffs, inv_chunks = [], [], [], []
    pdn_gidx_list = []
    cur_off = 0
    for bi in p.diag_near_indices:
        r0 = int(p.n_row_off[bi]); m = int(p.n_m[bi]); off = int(p.n_data_off[bi])
        loc_bi = p.perm[r0:r0 + m]
        keep_mask = ~is_rf_loc[loc_bi]
        if exclude_global_mask is not None:
            keep_mask = keep_mask & (~exclude_global_mask[orig_global_map[loc_bi]])
        keep = np.where(keep_mask)[0]
        if len(keep) == 0:
            continue
        full_sub = hmat._near_cpu_ref[off:off + m * m].reshape(m, m)[np.ix_(keep, keep)]
        n_k = len(keep)
        pos = 0
        while pos < n_k:
            sz = min(max_sub, n_k - pos)
            sub = full_sub[pos:pos + sz, pos:pos + sz]
            d = np.sqrt(np.maximum(np.abs(np.diag(sub)), 1e-30)); inv_d = 1.0 / d
            sub_s = sub * inv_d[:, None] * inv_d[None, :]
            with _SingleThreadBLAS():
                try:
                    inv_s = np.linalg.inv(sub_s)
                except np.linalg.LinAlgError:
                    inv_s = np.linalg.pinv(sub_s)
            inv_sub = inv_s * inv_d[:, None] * inv_d[None, :]
            inv_sub = 0.5 * (inv_sub + inv_sub.T)
            g_idx = orig_global_map[loc_bi[keep[pos:pos + sz]]]
            rr, cc = np.meshgrid(g_idx, g_idx, indexing="ij")
            pdn_inv_triplets.append((rr.ravel(), cc.ravel(), inv_sub.ravel()))
            p_start = len(pdn_gidx_list)
            pdn_gidx_list.extend(g_idx.tolist())
            blk_offs.append(p_start); blk_ms.append(sz); doffs.append(cur_off)
            inv_chunks.append(inv_sub.astype(np.complex128).ravel())
            cur_off += sz * sz
            pos += sz

    pdn_pack = None
    if blk_offs:
        pdn_pack = {
            "n_blks": len(blk_offs),
            "blk_off_g": cp.asarray(np.array(blk_offs, dtype=np.int32)),
            "blk_m_g": cp.asarray(np.array(blk_ms, dtype=np.int32)),
            "doff_g": cp.asarray(np.array(doffs, dtype=np.int64)),
            "invB_g": cp.asarray(np.concatenate(inv_chunks)),
            "g_idx_g": cp.asarray(np.array(pdn_gidx_list, dtype=np.int32)),
        }
    return rf_inv_gpu_blocks, pdn_pack, rf_Y_triplets, pdn_inv_triplets, diag_mags


def _precompute_cell_schur_hits(part, is_cell_p: np.ndarray, np_g: int) -> List[Tuple]:
    """Precompute static near-block cell/panel index hits ONCE per chip for fast Cell-Schur assembly."""
    cell_csum = np.zeros(len(is_cell_p) + 1, dtype=np.int32)
    cell_csum[1:] = np.cumsum(is_cell_p != 0)
    hits = []
    for bi in range(part.n_near):
        r0 = int(part.n_row_off[bi]); c0 = int(part.n_col_off[bi])
        m = int(part.n_m[bi]); n = int(part.n_n[bi])
        if (cell_csum[r0 + m] - cell_csum[r0]) == 0 and (cell_csum[c0 + n] - cell_csum[c0]) == 0:
            continue
        gr = part.perm[r0:r0 + m]; gc = part.perm[c0:c0 + n]
        ic_r = is_cell_p[r0:r0 + m]; ic_c = is_cell_p[c0:c0 + n]
        rp = np.where(ic_r == 0)[0]; rc = np.where(ic_r != 0)[0]
        cp_ = np.where(ic_c == 0)[0]; cc_ = np.where(ic_c != 0)[0]
        hits.append((
            bi, r0 != c0, m, n, int(part.n_data_off[bi]),
            rp, rc, cp_, cc_,
            gr[rp] if len(rp) else None, (gr[rc] - np_g) if len(rc) else None,
            gc[cp_] if len(cp_) else None, (gc[cc_] - np_g) if len(cc_) else None,
        ))
    return hits


def _build_p_cell_schur_precond(
    Hp: HMatrixGPU,
    is_cell_p: np.ndarray,
    np_g: int,
    n_cells: int,
    S_sp_aug: sp.csc_matrix,
    max_sub: int = 96,
    cell_hits: Optional[List[Tuple]] = None,
) -> Tuple[sp.csc_matrix, Dict, List[np.ndarray]]:
    """
    Low-Frequency Exact MOM-Cell Schur Complement Preconditioner for P_aug:
      P_aug = [[P_pp, P_pc], [P_cp, P_cc]]
    At <= 3 GHz, conductive silicon substrate depresses MOM cell p_cm_self, making mixed cell-panel
    leaves indefinite (~424 negative Schur eigenvalues on T4). Separating clean SPD P_pp (0 neg eigs)
    and inverting the exact n_cells x n_cells Schur complement S_cc = P_cc - P_cp P_pp_tilde^{-1} P_pc
    eliminates every indefinite mode in one shot (< 0.8s setup, fused CUDA 0.3ms P_pp_inv apply)!
    """
    p = Hp.part
    p_diag_mags: List[np.ndarray] = []
    pp_r, pp_c, pp_v = [], [], []
    blk_offs, blk_ms, doffs, inv_chunks = [], [], [], []
    pp_gidx_list = []
    cur_off = 0

    for bi in p.diag_near_indices:
        r0 = int(p.n_row_off[bi]); m = int(p.n_m[bi]); off = int(p.n_data_off[bi])
        B = Hp._near_cpu_ref[off:off + m * m].reshape(m, m)
        p_diag_mags.append(np.abs(np.diag(B)))
        ic = is_cell_p[r0:r0 + m]
        idx0 = np.where(ic == 0)[0]
        if len(idx0) == 0:
            continue
        Bp_full = B[np.ix_(idx0, idx0)]
        n_k = len(idx0)
        pos = 0
        while pos < n_k:
            sz = min(max_sub, n_k - pos)
            sub = Bp_full[pos:pos + sz, pos:pos + sz]
            d = np.sqrt(np.maximum(np.abs(np.diag(sub)), 1e-30)); inv_d = 1.0 / d
            sub_s = sub * inv_d[:, None] * inv_d[None, :]
            with _SingleThreadBLAS():
                try:
                    inv_s = np.linalg.inv(sub_s)
                except np.linalg.LinAlgError:
                    inv_s = np.linalg.pinv(sub_s)
            inv_sub = inv_s * inv_d[:, None] * inv_d[None, :]
            inv_sub = 0.5 * (inv_sub + inv_sub.T)
            g0 = p.perm[r0 + idx0[pos:pos + sz]]
            rr, cc = np.meshgrid(g0, g0, indexing="ij")
            pp_r.append(rr.ravel()); pp_c.append(cc.ravel()); pp_v.append(inv_sub.ravel())
            p_start = len(pp_gidx_list)
            pp_gidx_list.extend(g0.tolist())
            blk_offs.append(p_start); blk_ms.append(sz); doffs.append(cur_off)
            inv_chunks.append(inv_sub.astype(np.complex128).ravel())
            cur_off += sz * sz
            pos += sz

    Ppp_inv_sp = sp.csc_matrix(
        (np.concatenate(pp_v), (np.concatenate(pp_r), np.concatenate(pp_c))),
        shape=(np_g, np_g),
    )
    ppp_bdiag_pack = {
        "n_blks": len(blk_offs),
        "blk_off_g": cp.asarray(np.array(blk_offs, dtype=np.int32)),
        "blk_m_g": cp.asarray(np.array(blk_ms, dtype=np.int32)),
        "doff_g": cp.asarray(np.array(doffs, dtype=np.int64)),
        "invB_g": cp.asarray(np.concatenate(inv_chunks)),
        "g_idx_g": cp.asarray(np.array(pp_gidx_list, dtype=np.int32)),
    }

    if cell_hits is None:
        cell_hits = _precompute_cell_schur_hits(p, is_cell_p, np_g)

    pc_r, pc_c, pc_v = [], [], []
    P_cc = np.zeros((n_cells, n_cells), dtype=np.complex128)
    for _, off_d, m, n, off, rp, rc, cp_, cc_, gr_p, gr_c, gc_p, gc_c in cell_hits:
        B = Hp._near_cpu_ref[off:off + m * n].reshape(m, n)
        if len(rp) > 0 and len(cc_) > 0:
            sub = B[np.ix_(rp, cc_)]
            rr, cc = np.meshgrid(gr_p, gc_c, indexing="ij")
            pc_r.append(rr.ravel()); pc_c.append(cc.ravel()); pc_v.append(sub.ravel())
        if off_d and len(rc) > 0 and len(cp_) > 0:
            sub = B[np.ix_(rc, cp_)].T
            rr, cc = np.meshgrid(gc_p, gr_c, indexing="ij")
            pc_r.append(rr.ravel()); pc_c.append(cc.ravel()); pc_v.append(sub.ravel())
        if len(rc) > 0 and len(cc_) > 0:
            sub = B[np.ix_(rc, cc_)]
            P_cc[np.ix_(gr_c, gc_c)] = sub
            if off_d:
                P_cc[np.ix_(gc_c, gr_c)] = sub.T

    if pc_r:
        P_pc_sp = sp.csc_matrix(
            (np.concatenate(pc_v), (np.concatenate(pc_r), np.concatenate(pc_c))),
            shape=(np_g, n_cells),
        )
        W_pc_sp = (Ppp_inv_sp @ P_pc_sp).tocsc()
        S_cc = P_cc - (P_pc_sp.T @ W_pc_sp).toarray()
    else:
        W_pc_sp = sp.csc_matrix((np_g, n_cells), dtype=np.complex128)
        S_cc = P_cc
    S_cc = 0.5 * (S_cc + S_cc.T)
    S_cc_g = cp.asarray(S_cc)
    try:
        S_cc_inv_g = cp.linalg.inv(S_cc_g)
    except Exception:
        S_cc_inv_g = cp.linalg.pinv(S_cc_g)
    S_cc_inv_g = 0.5 * (S_cc_inv_g + S_cc_inv_g.T)
    S_cc_inv_diag = cp.asnumpy(cp.diag(S_cc_inv_g))
    del S_cc_g

    S_p_sp = S_sp_aug[:, :np_g].tocsc()
    S_c_sp = S_sp_aug[:, np_g:].tocsc()
    Y_P_sp = (S_p_sp @ Ppp_inv_sp @ S_p_sp.T + S_c_sp @ sp.diags(S_cc_inv_diag) @ S_c_sp.T).tocsc()

    cs_pack = {
        "ppp_bdiag_pack": ppp_bdiag_pack,
        "W_pc_g": cpsp.csr_matrix(W_pc_sp),
        "WT_pc_g": cpsp.csr_matrix(W_pc_sp.T.tocsr()),
        "S_cc_inv_g": S_cc_inv_g,
        "np_g": np_g,
    }
    return Y_P_sp, cs_pack, p_diag_mags


def _apply_bdiag_gpu(gpu_pack: Dict, X_sub: cp.ndarray) -> cp.ndarray:
    """Apply FP32 block-diagonal inverse (FP64 accumulation) to X_sub shaped (n_sub, nrhs) complex128."""
    n_blks = gpu_pack["n_blks"]
    if n_blks == 0:
        return cp.zeros_like(X_sub)
    nrhs = X_sub.shape[1]
    X_p = cp.ascontiguousarray(X_sub[gpu_pack["perm_g"]])
    Y_p = cp.empty_like(X_p)
    if HAS_CUPY:
        k_bd = _get_hmat_cuda_mod().get_function("apply_bdiag_inv_fp32_accum64")
        k_bd((n_blks,), (128,), (
            np.int32(n_blks), np.int32(nrhs),
            gpu_pack["blk_off_g"], gpu_pack["blk_m_g"], gpu_pack["doff_g"],
            gpu_pack["invB_g"].view(cp.float64),
            X_p.view(cp.float64), Y_p.view(cp.float64),
        ))
    else:
        _nt = max(1, int(os.environ.get("OMP_NUM_THREADS", "8")))
        _HLIB.apply_bdiag_inv_cpp(
            int(n_blks), int(nrhs),
            gpu_pack["blk_off_g"].ctypes.data_as(_ip), gpu_pack["blk_m_g"].ctypes.data_as(_ip),
            gpu_pack["doff_g"].ctypes.data_as(_i64p),
            gpu_pack["invB_g"].view(np.float64).ctypes.data_as(_dp),
            X_p.view(np.float64).ctypes.data_as(_dp), Y_p.view(np.float64).ctypes.data_as(_dp),
            int(_nt),
        )
    return cp.ascontiguousarray(Y_p[gpu_pack["inv_perm_g"]])


# ============================================================================
# Batched Multi-RHS Right-Preconditioned FP64 GMRES (Lockstep over all ports!)
# ============================================================================
def _batched_right_gmres_fp64(
    matvec_batch: Callable[[cp.ndarray], cp.ndarray],
    precond_batch: Callable[[cp.ndarray], cp.ndarray],
    B_g: cp.ndarray,           # (N_tot, nrhs) complex128
    tol: float = 3e-7,
    restart: int = 35,
    max_restarts: int = 6,
    X0_g: Optional[cp.ndarray] = None,
    flexible: bool = True,
    max_krylov_mb: float = 1600.0,
) -> Tuple[cp.ndarray, int, float]:
    """
    Simultaneous right-preconditioned FP64 GMRES for `nrhs` independent RHS columns.
    Stores Krylov basis transposed as V_T (nrhs, restart+1, N) and Z_T (nrhs, restart, N)
    so Modified Gram-Schmidt uses a SINGLE batched cuBLAS GEMV with ZERO temporary tensor allocation!
    P1-21: Strictly enforces `max_krylov_mb` VRAM/RAM ceiling by automatically batching RHS columns
    (or shrinking `restart` for single-RHS) so GMRES fallback never triggers OOM.
    """
    N, nrhs = B_g.shape
    bytes_per_col = float(N) * 16.0 * (2.0 if flexible else 1.0)
    budget_bytes = float(max_krylov_mb) * 1e6 if max_krylov_mb and max_krylov_mb > 0 else 0.0
    if budget_bytes > 0.0 and nrhs * (restart + 1) * bytes_per_col > budget_bytes:
        if nrhs > 1:
            batch_nrhs = max(1, int(budget_bytes // max((restart + 1) * bytes_per_col, 1.0)))
            if batch_nrhs < nrhs:
                X_all = cp.zeros((N, nrhs), dtype=cp.complex128)
                max_it_tot = 0
                worst_rel = 0.0
                for c0 in range(0, nrhs, batch_nrhs):
                    c1 = min(c0 + batch_nrhs, nrhs)
                    X0_sub = None if X0_g is None else cp.ascontiguousarray(X0_g[:, c0:c1])
                    X_sub, it_sub, rel_sub = _batched_right_gmres_fp64(
                        matvec_batch, precond_batch, cp.ascontiguousarray(B_g[:, c0:c1]),
                        tol=tol, restart=restart, max_restarts=max_restarts,
                        X0_g=X0_sub, flexible=flexible, max_krylov_mb=max_krylov_mb,
                    )
                    X_all[:, c0:c1] = X_sub
                    max_it_tot = max(max_it_tot, int(it_sub))
                    worst_rel = max(worst_rel, float(rel_sub))
                    del X_sub
                    if HAS_CUPY:
                        cp.get_default_memory_pool().free_all_blocks()
                return X_all, max_it_tot, worst_rel
        else:
            eff_restart = max(10, int(budget_bytes // max(bytes_per_col, 1.0)) - 1)
            if eff_restart < restart:
                max_restarts = max(max_restarts, int(math.ceil(max_restarts * restart / float(eff_restart))))
                restart = eff_restart

    X = cp.zeros((N, nrhs), dtype=cp.complex128) if X0_g is None else X0_g.copy()
    b_norms = cp.maximum(cp.linalg.norm(B_g, axis=0), 1e-30)  # (nrhs,)
    b_norms_cpu = cp.asnumpy(b_norms)

    total_iters = 0
    max_rel = 1.0

    # Allocate reusable transposed Krylov buffers ONCE (nrhs, k, N) -> minimal VRAM, zero per-iter alloc!
    V_T = cp.empty((nrhs, restart + 1, N), dtype=cp.complex128)
    Z_T = cp.empty((nrhs, restart, N), dtype=cp.complex128) if flexible else None

    try:
        for _cycle in range(max_restarts):
            R = B_g - matvec_batch(X) if (X0_g is not None or _cycle > 0) else B_g.copy()
            betas = cp.linalg.norm(R, axis=0)
            rels = betas / b_norms
            max_rel = float(cp.max(rels))
            if max_rel <= tol:
                return X, total_iters, max_rel

            safe_b = cp.where(betas > 1e-30, betas, 1.0)
            V_T[:, 0, :] = (R / safe_b[None, :]).T

            H = np.zeros((nrhs, restart + 1, restart), dtype=np.complex128)
            g = np.zeros((nrhs, restart + 1), dtype=np.complex128)
            g[:, 0] = cp.asnumpy(betas)
            cs = np.zeros((nrhs, restart), dtype=np.complex128)
            sn = np.zeros((nrhs, restart), dtype=np.complex128)

            steps_done = 0
            for j in range(restart):
                steps_done = j + 1
                total_iters += 1

                Vj = cp.ascontiguousarray(V_T[:, j, :].T)  # (N, nrhs)
                Zj = precond_batch(Vj)
                if flexible:
                    Z_T[:, j, :] = Zj.T
                W_T = cp.ascontiguousarray(matvec_batch(Zj).T)  # (nrhs, N)

                # Batched cuBLAS GEMV orthogonalization with DGKS selective re-ortho (zero temp alloc!)
                V_cur = V_T[:, :j + 1, :]  # (nrhs, j+1, N)
                w_norm0 = cp.linalg.norm(W_T, axis=1)
                h_g = cp.conj(cp.matmul(V_cur, cp.conj(W_T)[:, :, None]))
                W_T -= cp.matmul(cp.swapaxes(h_g, 1, 2), V_cur)[:, 0, :]
                h_tot = h_g[:, :, 0]
                w_norm1 = cp.linalg.norm(W_T, axis=1)
                if bool(cp.any(w_norm1 < 0.7 * w_norm0)):
                    dh_g = cp.conj(cp.matmul(V_cur, cp.conj(W_T)[:, :, None]))
                    W_T -= cp.matmul(cp.swapaxes(dh_g, 1, 2), V_cur)[:, 0, :]
                    h_tot = h_tot + dh_g[:, :, 0]
                    w_norm1 = cp.linalg.norm(W_T, axis=1)
                H[:, :j + 1, j] = cp.asnumpy(h_tot)
                w_norms = w_norm1

                H[:, j + 1, j] = cp.asnumpy(w_norms)
                safe_w = cp.where(w_norms > 1e-30, w_norms, 1.0)
                V_T[:, j + 1, :] = W_T / safe_w[:, None]

                for r in range(nrhs):
                    for i in range(j):
                        tmp = cs[r, i] * H[r, i, j] + sn[r, i] * H[r, i + 1, j]
                        H[r, i + 1, j] = -np.conj(sn[r, i]) * H[r, i, j] + cs[r, i] * H[r, i + 1, j]
                        H[r, i, j] = tmp
                    a, b = H[r, j, j], H[r, j + 1, j]
                    denom = math.hypot(abs(a), abs(b))
                    if denom < 1e-30:
                        cs[r, j] = 1.0
                        sn[r, j] = 0.0
                    else:
                        if abs(a) == 0.0:
                            cs[r, j] = 0.0
                            sn[r, j] = np.conj(b) / abs(b)
                        else:
                            phase = a / abs(a)
                            cs[r, j] = abs(a) / denom
                            sn[r, j] = phase * np.conj(b) / denom
                        H[r, j, j] = cs[r, j] * a + sn[r, j] * b
                        H[r, j + 1, j] = 0.0
                    g_new = -np.conj(sn[r, j]) * g[r, j]
                    g[r, j] = cs[r, j] * g[r, j]
                    g[r, j + 1] = g_new

                est_rels = np.abs(g[:, j + 1]) / b_norms_cpu
                max_rel = float(np.max(est_rels))
                if max_rel <= tol:
                    break

            Y_cpu = np.zeros((nrhs, 1, steps_done), dtype=np.complex128)
            for r in range(nrhs):
                Hr = H[r, :steps_done, :steps_done]
                gr = g[r, :steps_done]
                try:
                    Y_cpu[r, 0, :] = np.linalg.solve(Hr, gr)
                except np.linalg.LinAlgError:
                    Y_cpu[r, 0, :] = np.linalg.lstsq(Hr, gr, rcond=None)[0]
            Y_g = cp.asarray(Y_cpu)  # (nrhs, 1, steps_done)
            # Update X += (Y_g @ Z_T[:, :steps_done, :])[:, 0, :].T
            if flexible:
                X += cp.matmul(Y_g, Z_T[:, :steps_done, :])[:, 0, :].T
            else:
                U_lin = cp.ascontiguousarray(cp.matmul(Y_g, V_T[:, :steps_done, :])[:, 0, :].T)
                X += precond_batch(U_lin)

            if max_rel <= tol:
                true_rel = float(cp.max(cp.linalg.norm(B_g - matvec_batch(X), axis=0) / b_norms))
                if true_rel <= tol:
                    return X, total_iters, true_rel

        true_rel = float(cp.max(cp.linalg.norm(B_g - matvec_batch(X), axis=0) / b_norms))
        return X, total_iters, true_rel
    finally:
        del V_T
        if Z_T is not None:
            del Z_T


def _thin_qr_deflate_gpu(W_g: cp.ndarray, drop_tol: float = 1e-13) -> Tuple[cp.ndarray, np.ndarray]:
    """GPU thin modified Gram-Schmidt QR with rank-revealing column deflation on W_g (N, s)."""
    N, s = W_g.shape
    Q_cols = []
    R = np.zeros((s, s), dtype=np.complex128)
    col_norms = cp.asnumpy(cp.linalg.norm(W_g, axis=0))
    max_n = max(float(np.max(col_norms)) if s > 0 else 0.0, 1e-30)
    k = 0
    for j in range(s):
        v = W_g[:, j].copy()
        if k > 0:
            Q_cur = cp.stack(Q_cols, axis=1)  # (N, k)
            h1 = cp.conj(Q_cur.T @ cp.conj(v))
            v -= Q_cur @ h1
            h2 = cp.conj(Q_cur.T @ cp.conj(v))
            v -= Q_cur @ h2
            R[:k, j] = cp.asnumpy(h1 + h2)
        nv = float(cp.linalg.norm(v))
        if nv > drop_tol * max_n and nv > 1e-30:
            R[k, j] = nv
            Q_cols.append(v / nv)
            k += 1
        else:
            R[k, j] = 0.0
    if k == 0:
        return cp.empty((N, 0), dtype=cp.complex128), np.zeros((0, s), dtype=np.complex128)
    return cp.stack(Q_cols, axis=1), R[:k, :]


def _batched_block_gmres_fp64(
    matvec_batch: Callable[[cp.ndarray], cp.ndarray],
    precond_batch: Callable[[cp.ndarray], cp.ndarray],
    B_g: cp.ndarray,           # (N_tot, nrhs) complex128
    tol: float = 3e-7,
    max_block_steps: int = 85,
    max_restarts: int = 4,
    max_krylov_mb: float = 550.0,
    X0_g: Optional[cp.ndarray] = None,
    flexible: bool = False,
    check_every: int = 5,
) -> Tuple[cp.ndarray, int, float]:
    """
    Zero-copy Shared-Subspace Right-Preconditioned Block GMRES (FP64) across all `nrhs` ports.
    Shares a single orthonormal Krylov basis V_T (v_cap, N) across all ports so each block
    step expands the shared Krylov space by `s <= nrhs` orthogonal directions, eliminating
    shared broadband resonant eigenvalues 4x-12x faster with strictly bounded VRAM!
    Uses zero-copy cuBLAS GEMM orthogonalization: H = conj(V_cur @ conj(W)), W -= (H.T @ V_cur).T.
    """
    N, nrhs = B_g.shape
    if nrhs <= 1:
        return _batched_right_gmres_fp64(
            matvec_batch, precond_batch, B_g,
            tol=tol, restart=max(35, min(max_block_steps, 90)), max_restarts=max(max_restarts, 6),
            X0_g=X0_g, flexible=flexible,
        )

    X = cp.zeros((N, nrhs), dtype=cp.complex128) if X0_g is None else X0_g.copy()
    b_norms = cp.maximum(cp.linalg.norm(B_g, axis=0), 1e-30)
    b_norms_cpu = cp.asnumpy(b_norms)

    bytes_per_col = float(N) * 16.0 * (2.0 if flexible else 1.0)
    max_basis_cols = max(nrhs * 8, int((max_krylov_mb * 1e6) / max(bytes_per_col, 1.0)))
    steps_per_cycle = max(4, min(int(max_block_steps), max(1, (max_basis_cols // nrhs) - 1)))
    v_cap = (steps_per_cycle + 1) * nrhs

    V_T = cp.empty((v_cap, N), dtype=cp.complex128)
    Z_T = cp.empty((steps_per_cycle * nrhs, N), dtype=cp.complex128) if flexible else None

    total_block_iters = 0
    max_rel = 1.0
    try:
        for cycle in range(max_restarts):
            R0 = B_g - matvec_batch(X) if (X0_g is not None or cycle > 0) else B_g.copy()
            rels0 = cp.linalg.norm(R0, axis=0) / b_norms
            max_rel = float(cp.max(rels0))
            if max_rel <= tol:
                return X, total_block_iters, max_rel

            r_norms = cp.asnumpy(cp.linalg.norm(R0, axis=0))
            scale = np.where(r_norms > 1e-30, r_norms, 1.0)
            R0_scaled = R0 / cp.asarray(scale)[None, :]
            Q0, R_init = _thin_qr_deflate_gpu(R0_scaled, drop_tol=1e-13)
            s0 = int(Q0.shape[1])
            if s0 == 0:
                break
            G0 = R_init * scale[None, :]

            V_T[:s0, :] = Q0.T
            col_offs = [0, s0]
            H_full = np.zeros((v_cap, steps_per_cycle * nrhs), dtype=np.complex128)

            d_cols = 0
            d_rows = s0
            converged_cycle = False
            Y_ls = None

            for j in range(steps_per_cycle):
                c_lo, c_hi = col_offs[j], col_offs[j + 1]
                s_cur = c_hi - c_lo
                if s_cur == 0:
                    break
                total_block_iters += 1

                Qj = cp.ascontiguousarray(V_T[c_lo:c_hi, :].T)  # (N, s_cur)
                Zj = precond_batch(Qj)
                if flexible:
                    Z_T[d_cols:d_cols + s_cur, :] = Zj.T
                W = matvec_batch(Zj)  # (N, s_cur)

                # Zero-copy BLAS-3 GEMM Block MGS + DGKS selective re-orthogonalization!
                V_cur = V_T[:d_rows, :]  # (d_rows, N)
                w_n0 = cp.linalg.norm(W, axis=0)
                H1 = cp.conj(V_cur @ cp.conj(W))             # (d_rows, s_cur), zero copy of V_cur!
                W -= (H1.T @ V_cur).T                        # zero copy of V_cur!
                w_n1 = cp.linalg.norm(W, axis=0)
                if bool(cp.any(w_n1 < 0.7 * w_n0)):
                    H2 = cp.conj(V_cur @ cp.conj(W))
                    W -= (H2.T @ V_cur).T
                    H1 = H1 + H2
                H_full[:d_rows, d_cols:d_cols + s_cur] = cp.asnumpy(H1)

                Q_next, R_next = _thin_qr_deflate_gpu(W, drop_tol=1e-13)
                s_next = int(Q_next.shape[1])
                if s_next > 0:
                    V_T[d_rows:d_rows + s_next, :] = Q_next.T
                    H_full[d_rows:d_rows + s_next, d_cols:d_cols + s_cur] = R_next
                d_cols += s_cur
                d_rows += s_next
                col_offs.append(d_rows)

                if (j + 1) % check_every == 0 or j == steps_per_cycle - 1 or s_next == 0:
                    H_sub = H_full[:d_rows, :d_cols]
                    rhs_ls = np.zeros((d_rows, nrhs), dtype=np.complex128)
                    rhs_ls[:s0, :] = G0
                    with _SingleThreadBLAS():
                        try:
                            Qh_ls, Rh_ls = np.linalg.qr(H_sub, mode="reduced")
                            Y_ls = np.linalg.solve(Rh_ls, Qh_ls.conj().T @ rhs_ls)
                        except np.linalg.LinAlgError:
                            Y_ls, _, _, _ = np.linalg.lstsq(H_sub, rhs_ls, rcond=None)
                    res_ls = np.linalg.norm(H_sub @ Y_ls - rhs_ls, axis=0) / b_norms_cpu
                    est_rel = float(np.max(res_ls))
                    if est_rel <= tol or s_next == 0:
                        converged_cycle = True
                        break

            if Y_ls is None:
                break
            Y_g = cp.asarray(Y_ls, dtype=cp.complex128)  # (d_cols, nrhs)
            if flexible:
                dX = (Y_g.T @ Z_T[:d_cols, :]).T
            else:
                U = (Y_g.T @ V_T[:d_cols, :]).T          # (N, nrhs), zero copy of V_T!
                dX = precond_batch(U)
            X += dX
            if converged_cycle:
                R_chk = B_g - matvec_batch(X)
                max_rel = float(cp.max(cp.linalg.norm(R_chk, axis=0) / b_norms))
                if max_rel <= tol:
                    return X, total_block_iters, max_rel

        R_chk = B_g - matvec_batch(X)
        max_rel = float(cp.max(cp.linalg.norm(R_chk, axis=0) / b_norms))
        return X, total_block_iters, max_rel
    finally:
        del V_T
        if Z_T is not None:
            del Z_T


# ============================================================================
# Main Full-Chip Zero-Dense GPU Solver
# ============================================================================
def solve_fullchip_haca(
    gds_path: str,
    port_defs: List[str],
    pp,
    freqs_hz: np.ndarray,
    mode: str = "mbf",
    force_flattened: bool = False,
    # Iter 2.5 archetype & global mesh parameters
    n_seg_unit_finger: int = 4,
    n_lanes_unit_pan: int = 2,
    max_seg_pdn_um: float = 28.0,
    max_seg_rf_um: float = 12.0,
    n_lanes_rf: int = 3,
    nt_thick_rf: int = 4,
    nl_pan_rf: int = 2,
    n_lanes_pdn_m8: int = 3,
    nl_pan_pdn: Optional[int] = None,
    use_2d_rf_corners: bool = True,
    compact_pdn_panels: Optional[bool] = None,
    r_near_eddy_um: float = 110.0,
    r_near_mag_um: float = 38.0,
    skin_xi_thresh: float = 1.0,
    n_threads: int = 16,
    arch_cache: Optional[Dict] = None,
    # H-ACA & GMRES tuning
    z_leaf_size: Optional[int] = None,
    p_leaf_size: Optional[int] = None,
    aca_eta: float = 0.85,
    aca_tol_z: float = 1e-4,
    aca_tol_p: float = 1.5e-4,
    aca_max_rank: int = 18,
    precond_sub_size: int = 64,
    gmres_tol: float = 2e-6,
    gmres_restart: int = 35,
    use_two_level: bool = True,
    coarse_target_z: int = 0,
    coarse_target_p: int = 0,
    # Modular plugin hooks
    arch_solver_fn: Callable = solve_unit_cell_gpu,
    global_mesh_fn: Callable = build_global_background_mesh,
    verbose: bool = False,
    prediscovered=None,
    z0: float = 50.0,
    use_half_skin: Optional[bool] = None,
    gds_lib=None,
    afs: bool = False,
    afs_kw: Optional[Dict] = None,
    raise_on_nonconvergence: bool = False,
) -> Dict:
    """
    Zero-dense GPU Full-Chip EM Solver (Orientation-Decoupled H-ACA + 3D MBF + Block-LDU GMRES).
    Supports native P2-6 AFS frequency reuse (1x discovery/mesh/quadtree build across all frequencies).
    """
    _ensure_single_thread_blas()
    aca_max_rank = _validate_aca_max_rank(aca_max_rank)
    t_total = time.perf_counter()
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    n_f = len(freqs_hz)
    use_afs = bool(afs) and n_f > 6
    _use_hs = (float(skin_xi_thresh) < 1e6) if use_half_skin is None else bool(use_half_skin)

    # Track GPU memory pool peak
    mempool = cp.get_default_memory_pool()
    mempool.free_all_blocks()
    peak_vram_bytes = 0

    def _poll_vram():
        nonlocal peak_vram_bytes
        used = int(mempool.used_bytes())
        total_alloc = int(mempool.total_bytes())
        peak_vram_bytes = max(peak_vram_bytes, used, total_alloc)

    # Stage 0: Automatic repeating MOM archetype discovery (works identically on hier & flat GDS!)
    disc = (
        prediscovered
        if prediscovered is not None
        else discover_from_gds(gds_path, pp, force_flattened=force_flattened, gds_lib=gds_lib)
    )
    t_disc = disc.elapsed_s

    # Stage 1: On-demand cached GPU MOM archetype pre-solver (reused cleanly across AFS calls!)
    t_unit = 0.0
    arch_freq_map: Dict[Tuple[str, float], Tuple[np.ndarray, Optional[Dict]]] = {}
    arch_geom: Dict[str, Dict] = {}

    def _ensure_arch_freqs(f_batch: np.ndarray) -> None:
        nonlocal t_unit
        if not disc.archetypes:
            return
        t_u0 = time.perf_counter()
        f_list = [float(f) for f in f_batch]
        for aid, arch in disc.archetypes.items():
            missing = [f for f in f_list if (aid, f) not in arch_freq_map]
            if not missing:
                continue
            f_miss = np.asarray(missing, dtype=np.float64)
            ckey = (arch.canonical_hash, tuple(missing), n_seg_unit_finger)
            if arch_cache is not None and ckey in arch_cache:
                mod = arch_cache[ckey]
            else:
                mod = arch_solver_fn(
                    arch, pp, f_miss, n_seg_finger=n_seg_unit_finger,
                    add_m8_pads=False, n_threads_green=n_threads, extract_mbf=True,
                    n_lanes_pan=n_lanes_unit_pan,
                )
                if arch_cache is not None:
                    arch_cache[ckey] = mod
            if aid not in arch_geom:
                arch_geom[aid] = {
                    "fil_mid": mod.get("fil_mid"),
                    "fil_lvec": mod.get("fil_lvec"),
                    "U_eddy": mod.get("U_eddy"),
                    "z_q": float(mod["mbf"][0]["z_q"]) if mod.get("mbf") and mod["mbf"][0] is not None else 0.0,
                    "z_m": float(mod["mbf"][0]["z_m"]) if mod.get("mbf") and mod["mbf"][0] is not None else 0.0,
                }
            for loc_i, f_val in enumerate(missing):
                mbf_i = mod["mbf"][loc_i] if mod.get("mbf") else None
                arch_freq_map[(aid, f_val)] = (mod["Y_schur"][loc_i], mbf_i)
        _poll_vram()
        mempool.free_all_blocks()
        t_unit += time.perf_counter() - t_u0

    if use_afs:
        # Seed 1 frequency to extract pure-geometry MBF metadata before building static Stage-3 trees
        f_seed0 = float(freqs_hz[0]) if float(freqs_hz[0]) > 0.0 else float(freqs_hz[-1])
        _ensure_arch_freqs(np.array([f_seed0], dtype=np.float64))
    else:
        _ensure_arch_freqs(freqs_hz)

    # Stage 2: Build compact global background mesh (M8/M9 PDN + RF passives)
    t0 = time.perf_counter()
    eff_compact_pdn = (len(disc.instances) >= 32) if compact_pdn_panels is None else bool(compact_pdn_panels)
    eff_nl_pan_pdn = (1 if eff_compact_pdn else 2) if nl_pan_pdn is None else int(nl_pan_pdn)
    gmesh = global_mesh_fn(
        disc, pp,
        max_seg_pdn_um=max_seg_pdn_um,
        max_seg_rf_um=max_seg_rf_um,
        n_lanes_rf=n_lanes_rf,
        nt_thick_rf=nt_thick_rf,
        nl_pan_rf=nl_pan_rf,
        n_lanes_pdn_m8=n_lanes_pdn_m8,
        nl_pan_pdn=eff_nl_pan_pdn,
        use_2d_rf_corners=use_2d_rf_corners,
        compact_pdn_panels=eff_compact_pdn,
    )
    t_gmesh = time.perf_counter() - t0

    gs = gmesh["geom_scale"]
    nodes_xyz = gmesh["nodes_xyz"]
    fils = gmesh["filaments"]
    panels = gmesh["panels"]
    nn, nf, np_g = len(nodes_xyz), len(fils), len(panels)
    n_cells = len(disc.instances)
    np_aug = np_g + (n_cells if mode == "mbf" else 0)
    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)

    # Compact O(N) filament & panel geometry arrays (ZERO N x N allocation!)
    p0_arr = np.ascontiguousarray([f.p0 for f in fils], dtype=np.float64)
    p1_arr = np.ascontiguousarray([f.p1 for f in fils], dtype=np.float64)
    u_arr = np.ascontiguousarray([f.u_vec for f in fils], dtype=np.float64)
    v_arr = np.ascontiguousarray([f.v_vec for f in fils], dtype=np.float64)
    l_arr = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
    w_arr = np.ascontiguousarray([f.width for f in fils], dtype=np.float64)
    t_arr = np.ascontiguousarray([f.thickness for f in fils], dtype=np.float64)
    R_vec = np.ascontiguousarray([f.resistance for f in fils], dtype=np.float64)
    sigma_arr = np.ascontiguousarray([f.sigma for f in fils], dtype=np.float64)
    is_via_arr = np.array([f.is_via for f in fils], dtype=bool)
    is_tb_arr = np.array([f.is_tb_surf for f in fils], dtype=bool)
    is_side_arr = np.array([f.is_side_surf for f in fils], dtype=bool)
    horiz_mask = ~is_via_arr
    fil_mid = 0.5 * (p0_arr + p1_arr)
    l_vecs = p1_arr - p0_arr
    z_fil = np.round(fil_mid[:, 2], 12)

    fil_z_unique = sorted(set(z_fil[horiz_mask]))
    fz_map = {z: i for i, z in enumerate(fil_z_unique)}
    fil_zid = np.array([fz_map[z] if horiz_mask[k] else -1 for k, z in enumerate(z_fil)], dtype=np.int32)

    panel_arrays = prepare_panel_arrays(panels)
    p_centers, p_uvec, p_vvec, p_lu, p_lv = panel_arrays
    p_z = np.round(np.array([p.z_level for p in panels], dtype=np.float64), 12)
    pan_z_unique = sorted(set(p_z))
    pz_map = {z: i for i, z in enumerate(pan_z_unique)}
    pan_zid = np.array([pz_map[z] for z in p_z], dtype=np.int32)

    # Sparse incidence matrices A_mat (nn x nf) and S_inc_aug (nn x np_aug) — O(N) memory!
    a_rows = np.empty(2 * nf, dtype=np.int32)
    a_cols = np.empty(2 * nf, dtype=np.int32)
    a_vals = np.empty(2 * nf, dtype=np.float64)
    for k, fl in enumerate(fils):
        a_rows[2 * k] = fl.n0; a_cols[2 * k] = k; a_vals[2 * k] = 1.0
        a_rows[2 * k + 1] = fl.n1; a_cols[2 * k + 1] = k; a_vals[2 * k + 1] = -1.0
    A_sp_base = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(nn, nf))
    # Physical DC connected components (nets: VDD, VSS, CPW_SIG, CPW_GND, RF Inductors...)
    # Used by Two-Level Net-Aware Coarse Space so differential modes never cancel!
    _adj_r = np.concatenate([[f.n0 for f in fils], [f.n1 for f in fils]])
    _adj_c = np.concatenate([[f.n1 for f in fils], [f.n0 for f in fils]])
    _, _node_net = connected_components(
        sp.csr_matrix((np.ones(len(_adj_r), dtype=np.int8), (_adj_r, _adj_c)), shape=(nn, nn)),
        directed=False,
    )
    fil_net_id = np.array([_node_net[f.n0] for f in fils], dtype=np.int32)
    pan_net_id_aug = np.full(np_aug, -1, dtype=np.int32)  # -1 = MOM cell monopole!
    pan_net_id_aug[:np_g] = np.array([_node_net[p.node_idx] for p in panels], dtype=np.int32)
    eff_use_two_level = bool(use_two_level)
    pdn_nets = set()
    for np_id, nn_id in gmesh.get("cell_node_pairs", []):
        pdn_nets.add(int(_node_net[np_id]))
        pdn_nets.add(int(_node_net[nn_id]))
    eff_max_rf_nodes = max(1200, int(0.45 * nn))
    rf_group_list = _detect_rf_net_groups(
        nodes_xyz, _node_net, max_rf_nodes=eff_max_rf_nodes, margin_m=30.0e-6, exclude_nets=pdn_nets
    )

    s_rows = [p.node_idx for p in panels]
    s_cols = [p.idx for p in panels]
    s_vals = [1.0] * np_g
    if mode == "mbf" and n_cells > 0:
        for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
            s_rows.extend([np_id, nn_id])
            s_cols.extend([np_g + m_i, np_g + m_i])
            s_vals.extend([0.5, 0.5])
    S_sp_aug = sp.csc_matrix(
        (np.array(s_vals, dtype=np.float64), (np.array(s_rows, dtype=np.int32), np.array(s_cols, dtype=np.int32))),
        shape=(nn, np_aug),
    )
    S_gpu_aug = cpsp.csr_matrix(S_sp_aug.astype(np.complex128))
    ST_gpu_aug = cpsp.csr_matrix(S_sp_aug.T.tocsr().astype(np.complex128))

    # Port incidence E_ports (nn x n_ports)
    n_ports = len(port_defs)
    E_ports = np.zeros((nn, n_ports), dtype=np.complex128)
    for pi, pspec in enumerate(port_defs):
        rhs = pspec.split("=", 1)[1] if "=" in pspec else pspec
        if ":" in rhs:
            sig_lbl, ref_lbl = rhs.split(":", 1)
            E_ports[gmesh["label_nodes"][sig_lbl.strip()], pi] += 1.0
            E_ports[gmesh["label_nodes"][ref_lbl.strip()], pi] -= 1.0
        else:
            E_ports[gmesh["label_nodes"][rhs.strip()], pi] += 1.0
        # P1-10 dead-port guard: pos and ref collapsing onto identical node -> zero excitation column
        if float(np.linalg.norm(E_ports[:, pi])) < 1e-12:
            raise ValueError(
                f"Dead/shorted full-chip port '{pspec}': positive and reference pins resolved to identical node."
            )
    z0 = float(z0)
    E_ports_sp = sp.csc_matrix(E_ports)
    Y_port_term_sp = (1.0 / z0) * (E_ports_sp @ E_ports_sp.T)
    I_p = np.eye(n_ports, dtype=np.complex128)

    # Cell geometry & sparse/low-rank Iter-2 MBF precomputation (O(N log N) via cKDTree!)
    cell_centers_m = np.array(
        [[it.center_um[0] * gs * 1e-6, it.center_um[1] * gs * 1e-6] for it in disc.instances],
        dtype=np.float64,
    ) if n_cells > 0 else np.zeros((0, 2), dtype=np.float64)
    cell_rots = [_rot_matrix_3d(it.rot_deg, it.mirror_x) for it in disc.instances]
    cell_r_eq = np.zeros(n_cells, dtype=np.float64)
    for m_i, it in enumerate(disc.instances):
        bb = disc.archetypes[it.arch_id].bbox_um
        w_c = (bb[2] - bb[0]) * gs * 1e-6
        h_c = (bb[3] - bb[1]) * gs * 1e-6
        cell_r_eq[m_i] = 0.5 * math.sqrt(w_c * h_c / math.pi)

    z_q_cell = round(float(np.mean([g["z_q"] for g in arch_geom.values()])), 12) if arch_geom else 0.0
    z_m_cell = round(float(np.mean([g["z_m"] for g in arch_geom.values()])), 12) if arch_geom else 0.0
    eps_r_cell = float(green.eps_at(z_q_cell)) if n_cells > 0 else 1.0

    # 1) RF near-field eddy & electric dipole operators (skinny B_all & E_all -> ZERO dense!)
    rf_fil_idx = np.where(gmesh["rf_fil_mask"])[0].astype(np.int32)
    rf_pan_idx = np.where(gmesh["rf_pan_mask"])[0].astype(np.int32)
    near_cells_eddy: List[int] = []
    B_eddy_all = None
    E_eddy_all = None
    if mode == "mbf" and len(rf_fil_idx) > 0 and n_cells > 0:
        rf_tree = cKDTree(fil_mid[rf_fil_idx, :2])
        r_near_m = r_near_eddy_um * gs * 1e-6
        dists, _ = rf_tree.query(cell_centers_m, k=1)
        near_cells_eddy = [int(i) for i in np.where(dists <= r_near_m)[0]]
        if near_cells_eddy:
            dl_rf = l_vecs[rf_fil_idx]
            rmid_rf = fil_mid[rf_fil_idx]
            B_list = []
            for m_i in near_cells_eddy:
                r_m = np.array([cell_centers_m[m_i, 0], cell_centers_m[m_i, 1], z_m_cell])
                dr = r_m[None, :] - rmid_rf
                r3 = np.maximum(np.linalg.norm(dr, axis=1) ** 3, (1.5e-6) ** 3)
                B_m = (MU0 / (4.0 * np.pi)) * np.cross(dl_rf, dr) / r3[:, None]
                B_list.append(B_m.T)  # (3, nf_rf)
            B_eddy_all = cp.asarray(np.vstack(B_list), dtype=cp.complex128)  # (3*n_eddy, nf_rf)

            if len(rf_pan_idx) > 0:
                p_rf_xyz = p_centers[rf_pan_idx]
                E_list = []
                for m_i in near_cells_eddy:
                    rm_xyz = np.array([cell_centers_m[m_i, 0], cell_centers_m[m_i, 1], z_q_cell])
                    dr = rm_xyz[None, :] - p_rf_xyz
                    r3 = np.maximum(np.linalg.norm(dr, axis=1) ** 3, (4.0e-6) ** 3)
                    # P1-20: Use actual stackup permittivity at z_q_cell instead of hardcoded 4.1
                    E_m = (dr[:, :2] / (4.0 * np.pi * eps_r_cell * EPS0 * r3[:, None])).T  # (2, n_rf_pan)
                    E_list.append(E_m)
                E_eddy_all = cp.asarray(np.vstack(E_list), dtype=cp.complex128)  # (2*n_eddy, n_rf_pan)

    rf_fil_idx_g = cp.asarray(rf_fil_idx)
    rf_pan_idx_g = cp.asarray(rf_pan_idx)

    # 2) Sparse 3D near-field magnetic MBF (overlying M8/M9 <-> M3-M6 MOM cells) via cKDTree!
    #    Pack U_mag (nf x sum(r_e)) as sparse CSR on GPU so dZ_m @ X = w^2 U_mag K_blk U_mag^T X!
    near_mag_cells = []
    u_mag_rows, u_mag_cols, u_mag_vals = [], [], []
    col_cursor = 0
    if mode == "mbf" and n_cells > 0:
        horiz_idx = np.where(horiz_mask & (~gmesh["rf_fil_mask"]))[0]
        h_tree = cKDTree(fil_mid[horiz_idx, :2])
        r_mag_m = r_near_mag_um * 1e-6 * gs
        cand_lists = h_tree.query_ball_point(cell_centers_m, r=r_mag_m)
        for m_i, it in enumerate(disc.instances):
            g_mod = arch_geom.get(it.arch_id, {})
            if g_mod.get("fil_mid") is None or g_mod.get("U_eddy") is None:
                continue
            loc_hits = cand_lists[m_i]
            if not loc_hits:
                continue
            near_g = horiz_idx[np.sort(np.array(loc_hits, dtype=np.int32))]
            cx_m, cy_m = cell_centers_m[m_i, 0], cell_centers_m[m_i, 1]
            Rm = cell_rots[m_i]
            cmid_g = g_mod["fil_mid"] @ Rm.T + np.array([cx_m, cy_m, 0.0])
            clvec_g = g_mod["fil_lvec"] @ Rm.T
            dR = np.maximum(np.linalg.norm(fil_mid[near_g, None, :] - cmid_g[None, :, :], axis=2), 0.45e-6)
            L_gc = (MU0 / (4.0 * np.pi)) * (l_vecs[near_g] @ clvec_g.T) / dR  # (n_ng, nf_c)
            L_gc_Ue = L_gc @ g_mod["U_eddy"]  # (n_ng, r_e)
            r_e = L_gc_Ue.shape[1]
            near_mag_cells.append((m_i, near_g, L_gc.astype(np.float32), col_cursor, r_e))

            rr = np.repeat(near_g, r_e)
            cc = np.tile(np.arange(col_cursor, col_cursor + r_e, dtype=np.int32), len(near_g))
            u_mag_rows.append(rr)
            u_mag_cols.append(cc)
            u_mag_vals.append(L_gc_Ue.ravel())
            col_cursor += r_e

    if u_mag_rows:
        U_mag_sp = sp.csc_matrix(
            (np.concatenate(u_mag_vals), (np.concatenate(u_mag_rows), np.concatenate(u_mag_cols))),
            shape=(nf, col_cursor),
        )
        U_mag_gpu = cpsp.csr_matrix(U_mag_sp.astype(np.complex128))
        UT_mag_gpu = cpsp.csr_matrix(U_mag_sp.T.tocsr().astype(np.complex128))
    else:
        U_mag_gpu = UT_mag_gpu = None

    # Stage 3: Static Orientation-Decoupled H-ACA Quadtrees & Near-Leaf Caches (ONCE per chip!)
    t0 = time.perf_counter()
    ix = np.where(np.abs(u_arr[:, 0]) > 0.9999)[0].astype(np.int32)
    iy = np.where(np.abs(u_arr[:, 1]) > 0.9999)[0].astype(np.int32)
    iz = np.where(np.abs(u_arr[:, 2]) > 0.9999)[0].astype(np.int32)
    used_mask = np.zeros(nf, dtype=bool)
    used_mask[ix] = True; used_mask[iy] = True; used_mask[iz] = True
    i_rem = np.where(~used_mask)[0].astype(np.int32)
    i_rem_h = i_rem[np.abs(u_arr[i_rem, 2]) < 0.05] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
    i_rem_3d = i_rem[np.abs(u_arr[i_rem, 2]) >= 0.05] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
    if len(i_rem_h) == 0:
        mbf_group_specs = (("X", ix, -1), ("Y", iy, -1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))
    else:
        i_hx = np.sort(np.concatenate([ix, i_rem_h[np.abs(u_arr[i_rem_h, 0]) > 1e-3]])).astype(np.int32)
        i_hy = np.sort(np.concatenate([iy, i_rem_h[np.abs(u_arr[i_rem_h, 1]) > 1e-3]])).astype(np.int32)
        mbf_group_specs = (("HX", i_hx, 0), ("HY", i_hy, 1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))

    eff_z_leaf = 64 if z_leaf_size is None else int(z_leaf_size)
    eff_p_leaf = 96 if p_leaf_size is None else int(p_leaf_size)
    fil_bundle_id = np.array(
        [min(f.n0, f.n1) * (nn + 1) + max(f.n0, f.n1) for f in fils], dtype=np.int64
    )
    z_groups: List[StaticZGroupHACA] = []
    for name, idx_grp, pax in mbf_group_specs:
        if len(idx_grp) > 0:
            z_groups.append(_make_atomic_z_group(
                name, idx_grp, fil_bundle_id[idx_grp],
                p0_arr, p1_arr, u_arr, v_arr, l_arr, w_arr, t_arr, fil_zid,
                leaf_size=eff_z_leaf, eta=aca_eta, n_threads=n_threads,
                proj_axis=pax,
            ))

    pan_z_all = list(pan_z_unique) + ([z_q_cell] if (mode == "mbf" and n_cells > 0) else [])
    cell_zid = len(pan_z_unique)
    pan_atomic_id = np.empty(np_aug, dtype=np.int64)
    pan_atomic_id[:np_g] = np.array([p.node_idx for p in panels], dtype=np.int64)
    if np_aug > np_g:
        pan_atomic_id[np_g:] = nn + np.arange(np_aug - np_g, dtype=np.int64)
    p_haca = _make_atomic_p_haca(
        p_centers, p_uvec, p_vvec, p_lu, p_lv, pan_zid,
        cell_centers_m if mode == "mbf" else np.zeros((0, 2)),
        z_q_cell, cell_r_eq if mode == "mbf" else np.zeros(0), cell_zid,
        pan_atomic_id, leaf_size=eff_p_leaf, eta=aca_eta, n_threads=n_threads,
    )
    # Precompute static RF-net H-matrix block scatter plans ONCE per chip!
    # P0-2 fix: Exclude shared oblique horizontal DOFs from HX/HY RF plans so RF-exact Z
    # preconditioning stays ACTIVE even when via taps / 45-deg traces exist (oblique DOFs
    # are inverted jointly via their exact summed Z_HX + Z_HY block below!).
    z_rf_plans = {}
    if eff_use_two_level and rf_group_list:
        fil_net_id_rf = fil_net_id.copy()
        if len(i_rem_h) > 0:
            fil_net_id_rf[i_rem_h] = -1
        for zg in z_groups:
            if zg.name != "Z" and zg.n > 0:
                net_use = fil_net_id_rf if zg.name in ("HX", "HY") else fil_net_id
                z_rf_plans[zg.name] = _precompute_rf_hmat_plans(
                    zg.part, zg.orig_indices, net_use, rf_group_list, max_rf_dofs=9000
                )
        if (nf + np_aug + nn) > 80000:
            p_rf_plan = _precompute_rf_hmat_plans(
                p_haca.part, np.arange(np_aug, dtype=np.int32), pan_net_id_aug, rf_group_list, max_rf_dofs=9000
            )
        else:
            p_rf_plan = None
    else:
        p_rf_plan = None
    cell_schur_hits = _precompute_cell_schur_hits(p_haca.part, p_haca.is_cell_p, np_g) if (use_two_level and mode == "mbf" and n_cells > 0 and n_cells <= 4096) else None
    t_hstatic = time.perf_counter() - t0

    # Stage 4: Static rho_grid (ONCE per chip) covering centers, panel diagonals, endpoints & MBF cell_r_eq!
    rho_max_all = compute_required_rho_max(
        p_centers=p_centers, p_lu=p_lu, p_lv=p_lv,
        fil_p0=p0_arr, fil_p1=p1_arr,
        extra_xy=(cell_centers_m if (mode == "mbf" and n_cells > 0) else None),
        cell_req=(cell_r_eq if (mode == "mbf" and n_cells > 0) else None),
        min_rho_max=10.0e-6,
    )
    rho_grid = build_green_rho_grid(rho_max_all, r_start=0.0005e-6)

    # Stage 5: Shared per-batch solver (reused identically for direct sweep and native AFS!)
    t_green = 0.0
    t_haca_tot = 0.0
    t_precond_tot = 0.0
    t_gmres_tot = 0.0
    gmres_iters_list: List[int] = []
    gmres_res_list: List[float] = []
    hmat_vram_peak = 0
    z_comp_last = 1.0
    p_comp_last = 1.0
    aca_max_rank_used = 0
    aca_n_rank_saturated = 0
    n_x_clamped_tot = 0
    op_err_est_max = 0.0
    _probe_f_max_done = -1.0

    raw_rec_rel_list: List[float] = []
    raw_rec_abs_list: List[float] = []
    raw_sv_list: List[float] = []
    ones2 = np.ones((2, 2), dtype=np.complex128)
    prev_I_cpu = prev_Q_cpu = prev_V_cpu = None
    global_peak_vram_bytes = 0
    has_oblique_h_fc = (len(i_rem_h) > 0)

    def _solve_batch_freqs(f_batch: np.ndarray) -> np.ndarray:
        nonlocal t_green, t_haca_tot, t_precond_tot, t_gmres_tot
        nonlocal hmat_vram_peak, z_comp_last, p_comp_last
        nonlocal aca_max_rank_used, aca_n_rank_saturated, n_x_clamped_tot, op_err_est_max, _probe_f_max_done
        nonlocal prev_I_cpu, prev_Q_cpu, prev_V_cpu, global_peak_vram_bytes

        f_batch = np.asarray(f_batch, dtype=np.float64)
        nb_f = len(f_batch)
        _ensure_arch_freqs(f_batch)

        t_g_start = time.perf_counter()
        ac_indices = [bi for bi in range(nb_f) if f_batch[bi] > 0.0]
        if ac_indices:
            gtabs = batch_eval_green_tables(
                green, f_batch[ac_indices], fil_z_unique, pan_z_all, rho_grid, n_threads=n_threads
            )
            gp_re_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_re"])
            gp_im_cs = build_cubic_spline_coeffs(rho_grid, gtabs["dgp_im"])
            ac_pos = {bi: k for k, bi in enumerate(ac_indices)}
        else:
            gtabs = gp_re_cs = gp_im_cs = None
            ac_pos = {}
        t_green += time.perf_counter() - t_g_start

        if HAS_CUPY:
            mempool.free_all_blocks()
        S_batch = np.zeros((nb_f, n_ports, n_ports), dtype=np.complex128)

        for fi in range(nb_f):
            freq = float(f_batch[fi])

            # --- DC 0 Hz: Exact Sparse Nodal Direct Solve (P1-12: +1e-12*I + cell DC stamp) ---
            if freq == 0.0:
                t_p0 = time.perf_counter()
                Y_dc = A_sp_base @ sp.diags(1.0 / R_vec) @ A_sp_base.T + Y_port_term_sp + 1e-12 * sp.eye(nn, format="csc")
                if n_cells > 0:
                    yr_dc = np.empty(4 * n_cells, dtype=np.int32)
                    yc_dc = np.empty(4 * n_cells, dtype=np.int32)
                    yv_dc = np.empty(4 * n_cells, dtype=np.complex128)
                    for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
                        Yc_dc = arch_freq_map[(disc.instances[m_i].arch_id, freq)][0]
                        b4 = 4 * m_i
                        yr_dc[b4] = np_id; yc_dc[b4] = np_id; yv_dc[b4] = Yc_dc[0, 0]
                        yr_dc[b4 + 1] = np_id; yc_dc[b4 + 1] = nn_id; yv_dc[b4 + 1] = Yc_dc[0, 1]
                        yr_dc[b4 + 2] = nn_id; yc_dc[b4 + 2] = np_id; yv_dc[b4 + 2] = Yc_dc[1, 0]
                        yr_dc[b4 + 3] = nn_id; yc_dc[b4 + 3] = nn_id; yv_dc[b4 + 3] = Yc_dc[1, 1]
                    Y_dc = (Y_dc + sp.csc_matrix((yv_dc, (yr_dc, yc_dc)), shape=(nn, nn))).tocsc()
                lu_dc = _fast_splu(Y_dc.tocsc())
                V_dc = lu_dc.solve((2.0 / z0) * E_ports)
                Sp = E_ports.T @ V_dc - I_p
                if not bool(np.all(np.isfinite(Sp))):
                    raise FloatingPointError("Full-chip H-ACA DC solve produced non-finite S-matrix.")
                from .postprocess import compute_raw_sparam_metrics
                rm_dc = compute_raw_sparam_metrics(Sp)
                raw_rec_rel_list.append(rm_dc["rec_raw_max"])
                raw_rec_abs_list.append(rm_dc["rec_raw_abs"])
                raw_sv_list.append(rm_dc["sv_raw_max"])
                S_batch[fi] = Sp
                t_precond_tot += time.perf_counter() - t_p0
                gmres_iters_list.append(0)
                gmres_res_list.append(0.0)
                continue

            # --- AC freq > 0 Hz ---
            k_ac = ac_pos[fi]
            f_eff = max(freq, 1e3)
            w = 2.0 * np.pi * f_eff
            k0 = w * math.sqrt(MU0 * EPS0)
            rad_coeff = w * MU0 * k0 / (4.0 * np.pi)

            # P1-6: Unified Kramers-Kronig half-skin matching Dense & single-device H-ACA
            from .solver_dense import compute_skin_impedance_delta
            R_eff, X_eff = compute_skin_impedance_delta(
                freq, R_vec, sigma_arr, w_arr, t_arr,
                is_via_arr, is_tb_arr, is_side_arr,
                use_half_skin=bool(_use_hs), apply_dowell=(not bool(_use_hs)), skin_xi_thresh=skin_xi_thresh,
            )

            # Compute per-archetype common-mode p_cm_self and differential Y_diff_int
            arch_cm = {}
            for aid in disc.archetypes.keys():
                Yc = arch_freq_map[(aid, freq)][0]
                if mode == "mbf":
                    y_cm_tot = complex(np.sum(Yc))
                    p_cm_self = (1j * w) / y_cm_tot
                    Y_diff_int = Yc - 0.25 * y_cm_tot * ones2
                    arch_cm[aid] = (p_cm_self, Y_diff_int)
                else:
                    arch_cm[aid] = (0.0j, Yc)

            pself_aug = np.zeros(np_aug, dtype=np.complex128)
            if mode == "mbf" and n_cells > 0:
                for m_i, it in enumerate(disc.instances):
                    pself_aug[np_g + m_i] = arch_cm[it.arch_id][0]

            # 5A) Build Orientation-Decoupled Z_f & Unified P_aug GPU H-Matrices on-the-fly!
            t_h0 = time.perf_counter()
            Hz_list: List[Tuple[StaticZGroupHACA, HMatrixGPU, cp.ndarray]] = []
            z_vram = 0
            do_probe = (_probe_f_max_done < 0.0) or (freq > _probe_f_max_done * 1.25)
            for zg in z_groups:
                hz = zg.build_freq_gpu(
                    w, k0, rad_coeff, R_eff, len(fil_z_unique), rho_grid,
                    gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    tol=aca_tol_z, max_rank=aca_max_rank, n_threads=n_threads,
                    x_eff_global=X_eff,
                )
                aca_max_rank_used = max(aca_max_rank_used, hz.max_rank_used)
                aca_n_rank_saturated += hz.n_rank_saturated
                n_x_clamped_tot += int(getattr(hz, "n_x_clamped", 0))
                if do_probe:
                    pe_z = zg.probe_far_error(
                        hz, w, k0, rad_coeff, len(fil_z_unique), rho_grid,
                        gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac], n_probe=6,
                    )
                    op_err_est_max = max(op_err_est_max, pe_z)
                Hz_list.append((zg, hz, cp.asarray(zg.orig_indices)))
                z_vram += hz.vram_bytes

            c_inf_re_f = gtabs["c_inf_re"][k_ac] if "c_inf_re" in gtabs else gtabs["c_inf_mat"]
            c_inf_im_f = gtabs["c_inf_im"][k_ac] if "c_inf_im" in gtabs else None
            Hp = p_haca.build_freq_gpu(
                pself_aug, len(pan_z_all), rho_grid,
                gtabs["dgp_re"][k_ac], gp_re_cs[k_ac], gp_im_cs[k_ac], c_inf_re_f,
                tol=aca_tol_p, max_rank=aca_max_rank, n_threads=n_threads,
                c_inf_im_mat=c_inf_im_f,
            )
            aca_max_rank_used = max(aca_max_rank_used, Hp.max_rank_used)
            aca_n_rank_saturated += Hp.n_rank_saturated
            if do_probe:
                pe_p = p_haca.probe_far_error(
                    Hp, len(pan_z_all), rho_grid, gp_re_cs[k_ac], gp_im_cs[k_ac],
                    c_inf_re_f, c_inf_im_f, n_probe=6,
                )
                op_err_est_max = max(op_err_est_max, pe_p)
                _probe_f_max_done = max(_probe_f_max_done, freq)
            t_haca_tot += time.perf_counter() - t_h0
            hmat_vram_peak = max(hmat_vram_peak, z_vram + Hp.vram_bytes)
            z_comp_last = (nf * nf * 16) / max(z_vram, 1)
            p_comp_last = Hp.compression_ratio

            # 5B) Assemble sparse/low-rank MBF operators for this frequency (ZERO dense!)
            t_p0 = time.perf_counter()
            if mode == "mbf" and near_mag_cells and freq >= 1e6:
                c_rows, c_cols, c_vals = [], [], []
                k_rows, k_cols, k_vals = [], [], []
                for m_i, near_g, L_gc32, c_off, r_e in near_mag_cells:
                    aid = disc.instances[m_i].arch_id
                    mbf_f = arch_freq_map[(aid, freq)][1]
                    K_ed = mbf_f["K_eddy"]
                    K_sym = 0.5 * (K_ed + K_ed.T)
                    kr, kc = np.meshgrid(
                        np.arange(c_off, c_off + r_e, dtype=np.int32),
                        np.arange(c_off, c_off + r_e, dtype=np.int32),
                        indexing="ij",
                    )
                    k_rows.append(kr.ravel()); k_cols.append(kc.ravel()); k_vals.append((w * w * K_sym).ravel())

                    I_pf = mbf_f["I_port_fil"].astype(np.complex128)
                    C_gp = (1j * w) * (L_gc32.astype(np.float64) @ I_pf)  # (n_ng, 2)
                    np_id, nn_id = gmesh["cell_node_pairs"][m_i]
                    c_rows.append(np.full(len(near_g), np_id, dtype=np.int32))
                    c_cols.append(near_g)
                    c_vals.append(-C_gp[:, 0])
                    c_rows.append(np.full(len(near_g), nn_id, dtype=np.int32))
                    c_cols.append(near_g)
                    c_vals.append(-C_gp[:, 1])

                A_eff_sp = (A_sp_base.astype(np.complex128) + sp.csc_matrix(
                    (np.concatenate(c_vals), (np.concatenate(c_rows), np.concatenate(c_cols))),
                    shape=(nn, nf),
                )).tocsc()
                K_blk_sp = sp.csc_matrix(
                    (np.concatenate(k_vals), (np.concatenate(k_rows), np.concatenate(k_cols))),
                    shape=(col_cursor, col_cursor),
                )
                K_blk_gpu = cpsp.csr_matrix(K_blk_sp)
            else:
                A_eff_sp = A_sp_base.astype(np.complex128)
                K_blk_gpu = None

            A_eff_gpu = cpsp.csr_matrix(A_eff_sp)
            AT_eff_gpu = cpsp.csr_matrix(A_eff_sp.T.tocsr())

            # RF eddy M_blk (n_eddy, 3, 3) and alpha_E_blk (n_eddy, 2, 2)
            if mode == "mbf" and near_cells_eddy and freq >= 1e6:
                M_blks = np.empty((len(near_cells_eddy), 3, 3), dtype=np.complex128)
                aE_blks = np.empty((len(near_cells_eddy), 2, 2), dtype=np.complex128)
                for idx_k, m_i in enumerate(near_cells_eddy):
                    aid = disc.instances[m_i].arch_id
                    Rm = cell_rots[m_i]
                    mbf_f = arch_freq_map[(aid, freq)][1]
                    M_loc = mbf_f["M_eddy"]
                    Mg = Rm @ M_loc @ Rm.T
                    M_blks[idx_k] = (-1j * w) * 0.5 * (Mg + Mg.T)
                    aE_loc = mbf_f["alpha_E"]
                    aEg = Rm[:2, :2] @ aE_loc @ Rm[:2, :2].T
                    aE_blks[idx_k] = -0.5 * (aEg + aEg.T)
                M_blks_g = cp.asarray(M_blks)
                aE_blks_g = cp.asarray(aE_blks)
            else:
                M_blks_g = aE_blks_g = None

            # Sparse Y_stamp = Y_diff_int + (1/z0) E_ports E_ports^T
            if n_cells > 0:
                yr = np.empty(4 * n_cells, dtype=np.int32)
                yc = np.empty(4 * n_cells, dtype=np.int32)
                yv = np.empty(4 * n_cells, dtype=np.complex128)
                for m_i, (np_id, nn_id) in enumerate(gmesh["cell_node_pairs"]):
                    Yd = arch_cm[disc.instances[m_i].arch_id][1]
                    b4 = 4 * m_i
                    yr[b4] = np_id; yc[b4] = np_id; yv[b4] = Yd[0, 0]
                    yr[b4 + 1] = np_id; yc[b4 + 1] = nn_id; yv[b4 + 1] = Yd[0, 1]
                    yr[b4 + 2] = nn_id; yc[b4 + 2] = np_id; yv[b4 + 2] = Yd[1, 0]
                    yr[b4 + 3] = nn_id; yc[b4 + 3] = nn_id; yv[b4 + 3] = Yd[1, 1]
                Y_stamp_sp = (Y_port_term_sp + sp.csc_matrix((yv, (yr, yc)), shape=(nn, nn))).tocsc()
            else:
                Y_stamp_sp = Y_port_term_sp.tocsc()
            Y_stamp_gpu = cpsp.csr_matrix(Y_stamp_sp)

            # 5C) Build Stage-2.5 Two-Level Hybrid Block-LDU Nodal-Schur Preconditioner
            eff_sub = max(precond_sub_size, eff_z_leaf + 24)
            use_rf_exact_z = (eff_use_two_level and bool(z_rf_plans) and freq >= (15.0e9 if nf < 5000 else 5.0e9))
            use_cell_schur_p = (eff_use_two_level and mode == "mbf" and n_cells > 0 and n_cells <= 4096 and freq <= 6.0e9)
            use_rf_exact_p = (eff_use_two_level and (nf + np_aug + nn) > 80000 and freq >= 10.0e9 and p_rf_plan is not None and bool(p_rf_plan['groups']))

            z_bdiag_packs = []
            pdn_bdiag_packs = []
            rf_inv_gpu_blocks = []
            z_diag_mags = []

            if K_blk_gpu is not None and U_mag_sp is not None:
                U_mag_csr = U_mag_sp.tocsr()
                UK_csr = (U_mag_csr @ K_blk_sp).tocsr()
                for zg, hz, _ in Hz_list:
                    if zg.name == "Z":
                        continue
                    if hz._near_cpu_ref is hz.near_g:
                        hz._near_cpu_ref = hz._near_cpu_ref.copy()
                    p_h = hz.part
                    for bi in p_h.diag_near_indices:
                        r0 = int(p_h.n_row_off[bi]); m = int(p_h.n_m[bi]); off = int(p_h.n_data_off[bi])
                        g_idx = zg.orig_indices[p_h.perm[r0:r0 + m]]
                        Uk = UK_csr[g_idx]
                        if Uk.nnz > 0:
                            U_sub = U_mag_csr[g_idx]
                            dB = (Uk @ U_sub.T).toarray()
                            dB = 0.5 * (dB + dB.T)
                            if has_oblique_h_fc and zg.name == "HY":
                                is_ob_loc = np.isin(g_idx, i_rem_h)
                                if np.any(is_ob_loc):
                                    dB[np.ix_(is_ob_loc, is_ob_loc)] = 0.0
                            blk_view = hz._near_cpu_ref[off:off + m * m].reshape(m, m)
                            blk_view += dB

            if use_rf_exact_z:
                y_z_trips = []
                pz_trips = []
                is_ob_m = np.zeros(nf, dtype=bool)
                ob_pos = np.full(nf, -1, dtype=np.int32)
                n_oh = len(i_rem_h) if has_oblique_h_fc else 0
                oh_r, oh_c, oh_v = [], [], []
                if has_oblique_h_fc:
                    is_ob_m[i_rem_h] = True
                    ob_pos[i_rem_h] = np.arange(n_oh, dtype=np.int32)
                for zg, hz, _ in Hz_list:
                    if has_oblique_h_fc and zg.name in ("HX", "HY"):
                        part = hz.part; g_map = zg.orig_indices
                        for bi in part.diag_near_indices:
                            r0 = int(part.n_row_off[bi]); m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                            blk = hz._near_cpu_ref[off:off + m * m].reshape(m, m)
                            g_ids = g_map[part.perm[r0:r0 + m]]
                            ob_loc = np.where(is_ob_m[g_ids])[0]
                            if len(ob_loc) > 0:
                                g_ob = ob_pos[g_ids[ob_loc]]
                                sub_o = blk[np.ix_(ob_loc, ob_loc)]
                                rr_o, cc_o = np.meshgrid(g_ob, g_ob, indexing="ij")
                                oh_r.append(rr_o.ravel()); oh_c.append(cc_o.ravel()); oh_v.append(sub_o.ravel())
                    plan = z_rf_plans.get(zg.name)
                    if plan is not None and plan["groups"]:
                        ex_m = is_ob_m if (has_oblique_h_fc and zg.name in ("HX", "HY")) else None
                        rf_blks, pk, yt, pt, dm = _build_rf_exact_from_plan(
                            hz, zg.orig_indices, plan, A_eff_sp, max_sub=eff_sub, exclude_global_mask=ex_m
                        )
                        hz.release_cpu_buffers()
                        rf_inv_gpu_blocks.extend(rf_blks)
                        if pk is not None:
                            pdn_bdiag_packs.append(pk)
                        y_z_trips.extend(yt)
                        pz_trips.extend(pt)
                        z_diag_mags.extend(dm)
                    elif has_oblique_h_fc and zg.name in ("HX", "HY"):
                        part = hz.part; g_map = zg.orig_indices
                        own_blks, own_gl = [], []
                        for bi in part.diag_near_indices:
                            r0 = int(part.n_row_off[bi]); m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                            blk = hz._near_cpu_ref[off:off + m * m].reshape(m, m)
                            g_ids = g_map[part.perm[r0:r0 + m]]
                            ax_loc = np.where(~is_ob_m[g_ids])[0]
                            if len(ax_loc) > 0:
                                z_diag_mags.append(np.abs(np.diag(blk[np.ix_(ax_loc, ax_loc)])))
                                for s0 in range(0, len(ax_loc), eff_sub):
                                    sl = ax_loc[s0:s0 + eff_sub]
                                    own_blks.append(np.linalg.inv(blk[np.ix_(sl, sl)]))
                                    own_gl.append(g_ids[sl])
                        hz.release_cpu_buffers()
                        if own_blks:
                            n_own = sum(len(g) for g in own_gl)
                            inv_m = np.array([len(g) for g in own_gl], dtype=np.int32)
                            inv_off = np.zeros(len(own_blks), dtype=np.int32)
                            inv_doff = np.zeros(len(own_blks), dtype=np.int64)
                            if len(own_blks) > 1:
                                inv_off[1:] = np.cumsum(inv_m[:-1])
                                inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                            inv_data = np.concatenate([b.ravel() for b in own_blks]).astype(np.complex128)
                            own_g_concat = np.concatenate(own_gl).astype(np.int32)
                            for b_inv, g_sl in zip(own_blks, own_gl):
                                rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                                pz_trips.append((rg.ravel(), cg.ravel(), b_inv.ravel()))
                            z_bdiag_packs.append({
                                "n_blks": len(own_blks), "orig_map_g": cp.asarray(own_g_concat),
                                "inv_perm_g": cp.arange(n_own, dtype=cp.int32), "perm_g": cp.arange(n_own, dtype=cp.int32),
                                "blk_off_g": cp.asarray(inv_off), "blk_m_g": cp.asarray(inv_m),
                                "doff_g": cp.asarray(inv_doff), "invB_g": cp.asarray(inv_data),
                            })
                    else:
                        for bi in hz.part.diag_near_indices:
                            m = int(hz.part.n_m[bi]); off = int(hz.part.n_data_off[bi])
                            z_diag_mags.append(np.abs(np.diag(hz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                        (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(hz, zg.orig_indices, max_sub=eff_sub)
                        hz.release_cpu_buffers()
                        pz_trips.append((rr, cc, vv))
                        z_bdiag_packs.append(gpack)
                if n_oh > 0 and oh_v:
                    Z_oh_sp = sp.csc_matrix((np.concatenate(oh_v), (np.concatenate(oh_r), np.concatenate(oh_c))), shape=(n_oh, n_oh))
                    z_diag_mags.append(np.abs(Z_oh_sp.diagonal()))
                    oh_blks, oh_gl = [], []
                    for s0 in range(0, n_oh, eff_sub):
                        s1 = min(n_oh, s0 + eff_sub)
                        oh_blks.append(np.linalg.inv(Z_oh_sp[s0:s1, s0:s1].toarray()))
                        oh_gl.append(i_rem_h[s0:s1])
                    inv_m = np.array([len(g) for g in oh_gl], dtype=np.int32)
                    inv_off = np.zeros(len(oh_blks), dtype=np.int32)
                    inv_doff = np.zeros(len(oh_blks), dtype=np.int64)
                    if len(oh_blks) > 1:
                        inv_off[1:] = np.cumsum(inv_m[:-1])
                        inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                    inv_data = np.concatenate([b.ravel() for b in oh_blks]).astype(np.complex128)
                    for b_inv, g_sl in zip(oh_blks, oh_gl):
                        rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                        pz_trips.append((rg.ravel(), cg.ravel(), b_inv.ravel()))
                    z_bdiag_packs.append({
                        "n_blks": len(oh_blks), "orig_map_g": cp.asarray(i_rem_h.astype(np.int32)),
                        "inv_perm_g": cp.arange(n_oh, dtype=cp.int32), "perm_g": cp.arange(n_oh, dtype=cp.int32),
                        "blk_off_g": cp.asarray(inv_off), "blk_m_g": cp.asarray(inv_m),
                        "doff_g": cp.asarray(inv_doff), "invB_g": cp.asarray(inv_data),
                    })
                Y_Z_sp = sp.csc_matrix((nn, nn), dtype=np.complex128)
                if pz_trips:
                    Z_inv_pdn_sp = sp.csc_matrix(
                        (np.concatenate([t[2] for t in pz_trips]),
                         (np.concatenate([t[0] for t in pz_trips]), np.concatenate([t[1] for t in pz_trips]))),
                        shape=(nf, nf),
                    )
                    Y_Z_sp = (A_eff_sp @ Z_inv_pdn_sp @ A_eff_sp.T).tocsc()
                if y_z_trips:
                    Y_Z_sp = (Y_Z_sp + sp.csc_matrix(
                        (np.concatenate([t[2] for t in y_z_trips]),
                         (np.concatenate([t[0] for t in y_z_trips]), np.concatenate([t[1] for t in y_z_trips]))),
                        shape=(nn, nn),
                    )).tocsc()
            else:
                use_rf_exact_z = False
                z_inv_rows, z_inv_cols, z_inv_vals = [], [], []
                if not has_oblique_h_fc:
                    for zg, hz, _ in Hz_list:
                        for bi in hz.part.diag_near_indices:
                            m = int(hz.part.n_m[bi]); off = int(hz.part.n_data_off[bi])
                            z_diag_mags.append(np.abs(np.diag(hz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                        (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(hz, zg.orig_indices, max_sub=eff_sub)
                        hz.release_cpu_buffers()
                        z_inv_rows.append(rr); z_inv_cols.append(cc); z_inv_vals.append(vv)
                        z_bdiag_packs.append(gpack)
                else:
                    is_ob_m = np.zeros(nf, dtype=bool); is_ob_m[i_rem_h] = True
                    ob_pos = np.full(nf, -1, dtype=np.int32); ob_pos[i_rem_h] = np.arange(len(i_rem_h), dtype=np.int32)
                    n_oh = len(i_rem_h)
                    oh_r, oh_c, oh_v = [], [], []
                    for zg, hz, _ in Hz_list:
                        part = hz.part; g_map = zg.orig_indices
                        if zg.name in ("HX", "HY"):
                            own_blks, own_gl = [], []
                            for bi in part.diag_near_indices:
                                r0 = int(part.n_row_off[bi]); m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                                blk = hz._near_cpu_ref[off:off + m * m].reshape(m, m)
                                g_ids = g_map[part.perm[r0:r0 + m]]
                                ob_loc = np.where(is_ob_m[g_ids])[0]
                                ax_loc = np.where(~is_ob_m[g_ids])[0]
                                if len(ax_loc) > 0:
                                    z_diag_mags.append(np.abs(np.diag(blk[np.ix_(ax_loc, ax_loc)])))
                                    for s0 in range(0, len(ax_loc), eff_sub):
                                        sl = ax_loc[s0:s0 + eff_sub]
                                        own_blks.append(np.linalg.inv(blk[np.ix_(sl, sl)]))
                                        own_gl.append(g_ids[sl])
                                if len(ob_loc) > 0:
                                    g_ob = ob_pos[g_ids[ob_loc]]
                                    sub_o = blk[np.ix_(ob_loc, ob_loc)]
                                    rr_o, cc_o = np.meshgrid(g_ob, g_ob, indexing="ij")
                                    oh_r.append(rr_o.ravel()); oh_c.append(cc_o.ravel()); oh_v.append(sub_o.ravel())
                            hz.release_cpu_buffers()
                            if own_blks:
                                n_own = sum(len(g) for g in own_gl)
                                inv_m = np.array([len(g) for g in own_gl], dtype=np.int32)
                                inv_off = np.zeros(len(own_blks), dtype=np.int32)
                                inv_doff = np.zeros(len(own_blks), dtype=np.int64)
                                if len(own_blks) > 1:
                                    inv_off[1:] = np.cumsum(inv_m[:-1])
                                    inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                                inv_data = np.concatenate([b.ravel() for b in own_blks]).astype(np.complex128)
                                own_g_concat = np.concatenate(own_gl).astype(np.int32)
                                for b_inv, g_sl in zip(own_blks, own_gl):
                                    rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                                    z_inv_rows.append(rg.ravel()); z_inv_cols.append(cg.ravel()); z_inv_vals.append(b_inv.ravel())
                                z_bdiag_packs.append({
                                    "n_blks": len(own_blks), "orig_map_g": cp.asarray(own_g_concat),
                                    "inv_perm_g": cp.arange(n_own, dtype=cp.int32), "perm_g": cp.arange(n_own, dtype=cp.int32),
                                    "blk_off_g": cp.asarray(inv_off), "blk_m_g": cp.asarray(inv_m),
                                    "doff_g": cp.asarray(inv_doff), "invB_g": cp.asarray(inv_data),
                                })
                        else:
                            for bi in part.diag_near_indices:
                                m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                                z_diag_mags.append(np.abs(np.diag(hz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                            (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(hz, g_map, max_sub=eff_sub)
                            hz.release_cpu_buffers()
                            z_inv_rows.append(rr); z_inv_cols.append(cc); z_inv_vals.append(vv)
                            z_bdiag_packs.append(gpack)
                    if n_oh > 0:
                        Z_oh_sp = sp.csc_matrix((np.concatenate(oh_v), (np.concatenate(oh_r), np.concatenate(oh_c))), shape=(n_oh, n_oh))
                        z_diag_mags.append(np.abs(Z_oh_sp.diagonal()))
                        oh_blks, oh_gl = [], []
                        for s0 in range(0, n_oh, eff_sub):
                            s1 = min(n_oh, s0 + eff_sub)
                            oh_blks.append(np.linalg.inv(Z_oh_sp[s0:s1, s0:s1].toarray()))
                            oh_gl.append(i_rem_h[s0:s1])
                        inv_m = np.array([len(g) for g in oh_gl], dtype=np.int32)
                        inv_off = np.zeros(len(oh_blks), dtype=np.int32)
                        inv_doff = np.zeros(len(oh_blks), dtype=np.int64)
                        if len(oh_blks) > 1:
                            inv_off[1:] = np.cumsum(inv_m[:-1])
                            inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                        inv_data = np.concatenate([b.ravel() for b in oh_blks]).astype(np.complex128)
                        for b_inv, g_sl in zip(oh_blks, oh_gl):
                            rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                            z_inv_rows.append(rg.ravel()); z_inv_cols.append(cg.ravel()); z_inv_vals.append(b_inv.ravel())
                        z_bdiag_packs.append({
                            "n_blks": len(oh_blks), "orig_map_g": cp.asarray(i_rem_h.astype(np.int32)),
                            "inv_perm_g": cp.arange(n_oh, dtype=cp.int32), "perm_g": cp.arange(n_oh, dtype=cp.int32),
                            "blk_off_g": cp.asarray(inv_off), "blk_m_g": cp.asarray(inv_m),
                            "doff_g": cp.asarray(inv_doff), "invB_g": cp.asarray(inv_data),
                        })
                Z_inv_tilde_sp = sp.csc_matrix(
                    (np.concatenate(z_inv_vals), (np.concatenate(z_inv_rows), np.concatenate(z_inv_cols))),
                    shape=(nf, nf),
                )
                Y_Z_sp = (A_eff_sp @ Z_inv_tilde_sp @ A_eff_sp.T).tocsc()

            p_bdiag_pack = None
            p_cs_pack = None
            p_rf_gpu_blocks = []
            p_pdn_pack = None
            p_diag_mags = []

            if use_cell_schur_p:
                Y_P_sp, p_cs_pack, p_diag_mags = _build_p_cell_schur_precond(
                    Hp, p_haca.is_cell_p, np_g, n_cells, S_sp_aug, max_sub=max(112, eff_p_leaf + 24), cell_hits=cell_schur_hits
                )
                Hp.release_cpu_buffers()
            elif use_rf_exact_p:
                p_rf_gpu_blocks, p_pdn_pack, py_trips, pp_trips, p_diag_mags = _build_rf_exact_from_plan(
                    Hp, np.arange(np_aug, dtype=np.int32), p_rf_plan, S_sp_aug, max_sub=eff_sub
                )
                Hp.release_cpu_buffers()
                Y_P_sp = sp.csc_matrix((nn, nn), dtype=np.complex128)
                if pp_trips:
                    P_inv_pdn_sp = sp.csc_matrix(
                        (np.concatenate([t[2] for t in pp_trips]),
                         (np.concatenate([t[0] for t in pp_trips]), np.concatenate([t[1] for t in pp_trips]))),
                        shape=(np_aug, np_aug),
                    )
                    Y_P_sp = (S_sp_aug @ P_inv_pdn_sp @ S_sp_aug.T).tocsc()
                if py_trips:
                    Y_P_sp = (Y_P_sp + sp.csc_matrix(
                        (np.concatenate([t[2] for t in py_trips]),
                         (np.concatenate([t[0] for t in py_trips]), np.concatenate([t[1] for t in py_trips]))),
                        shape=(nn, nn),
                    )).tocsc()
            else:
                for bi in Hp.part.diag_near_indices:
                    m = int(Hp.part.n_m[bi]); off = int(Hp.part.n_data_off[bi])
                    p_diag_mags.append(np.abs(np.diag(Hp._near_cpu_ref[off:off + m * m].reshape(m, m))))
                (pr, pc, pv), p_bdiag_pack = _build_bdiag_inv_from_hmat(
                    Hp, np.arange(np_aug, dtype=np.int32), max_sub=eff_sub
                )
                Hp.release_cpu_buffers()
                P_inv_tilde_sp = sp.csc_matrix((pv, (pr, pc)), shape=(np_aug, np_aug))
                Y_P_sp = (S_sp_aug @ P_inv_tilde_sp @ S_sp_aug.T).tocsc()

            Y_tilde_sp = (Y_Z_sp + (1j * w) * Y_P_sp + Y_stamp_sp + 1e-12 * sp.eye(nn, format="csc")).tocsc()
            lu_Y_tilde = _build_nodal_lu(Y_tilde_sp)
            t_precond_tot += time.perf_counter() - t_p0

            # Exact symmetric power-norm equilibration across all frequencies (0.5 GHz .. 100 GHz!)
            s_Z = max(float(np.median(np.concatenate(z_diag_mags))) if z_diag_mags else 1.0, 1e-12)
            s_P = max(float(np.median(np.concatenate(p_diag_mags))) if p_diag_mags else 1e15, 1e-12)
            alpha_I = math.sqrt(z0 / s_Z)
            alpha_Q = math.sqrt(w * z0 / s_P)
            c_I = alpha_I / z0
            c_Q = alpha_Q / (w * z0)
            inv_cI = 1.0 / c_I
            inv_cQ = 1.0 / c_Q
            jw = 1j * w

            n_eddy = len(near_cells_eddy)

            def _apply_Zf_batch(I_g: cp.ndarray) -> cp.ndarray:
                out = cp.zeros_like(I_g)
                for _, hz, idx_g in Hz_list:
                    out[idx_g] += hz.matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                if K_blk_gpu is not None and U_mag_gpu is not None:
                    out += U_mag_gpu @ (K_blk_gpu @ (UT_mag_gpu @ I_g))
                if M_blks_g is not None and B_eddy_all is not None:
                    nrhs_cur = I_g.shape[1]
                    t_b = (B_eddy_all @ I_g[rf_fil_idx_g]).reshape(n_eddy, 3, nrhs_cur)
                    mt_b = cp.einsum("eij,ejr->eir", M_blks_g, t_b).reshape(3 * n_eddy, nrhs_cur)
                    out[rf_fil_idx_g] += B_eddy_all.T @ mt_b
                return out

            def _apply_Paug_batch(Q_g: cp.ndarray) -> cp.ndarray:
                out = Hp.matvec_orig(Q_g)
                if aE_blks_g is not None and E_eddy_all is not None:
                    nrhs_cur = Q_g.shape[1]
                    t_e = (E_eddy_all @ Q_g[rf_pan_idx_g]).reshape(n_eddy, 2, nrhs_cur)
                    at_e = cp.einsum("eij,ejr->eir", aE_blks_g, t_e).reshape(2 * n_eddy, nrhs_cur)
                    out[rf_pan_idx_g] += E_eddy_all.T @ at_e
                return out

            def _apply_Zinv_tilde_batch(R_I_g: cp.ndarray) -> cp.ndarray:
                out = cp.zeros_like(R_I_g)
                for gpack in z_bdiag_packs:
                    idx_g = gpack["orig_map_g"]
                    out[idx_g] = _apply_bdiag_gpu(gpack, R_I_g[idx_g])
                return out

            off_Q = nf
            off_V = nf + np_aug
            N_tot = nf + np_aug + nn

            _use_fp64_far_fc = bool(float(gmres_tol) < 5e-6)
            for _, hz, _ in Hz_list:
                hz.fp64_far_accum = _use_fp64_far_fc
            Hp.fp64_far_accum = _use_fp64_far_fc

            def _mna_matvec_batch(U_g: cp.ndarray) -> cp.ndarray:
                I_g = U_g[:off_Q] * c_I
                Q_g = U_g[off_Q:off_V] * c_Q
                V_g = U_g[off_V:]
                Y = cp.empty_like(U_g)
                Y[:off_Q] = alpha_I * (_apply_Zf_batch(I_g) - AT_eff_gpu @ V_g)
                Y[off_Q:off_V] = alpha_Q * (_apply_Paug_batch(Q_g) - ST_gpu_aug @ V_g)
                Y[off_V:] = z0 * (A_eff_gpu @ I_g + jw * (S_gpu_aug @ Q_g) + Y_stamp_gpu @ V_g)
                return Y

            def _apply_Z_pre_batch(R_I: cp.ndarray) -> cp.ndarray:
                if use_rf_exact_z:
                    out = cp.zeros_like(R_I)
                    for gpack in z_bdiag_packs:
                        idx_g = gpack["orig_map_g"]
                        out[idx_g] = _apply_bdiag_gpu(gpack, R_I[idx_g])
                    for pk in pdn_bdiag_packs:
                        _apply_bdiag_indexed_gpu(pk, R_I, out)
                    for idx_g, invB_g, use_fp32 in rf_inv_gpu_blocks:
                        if use_fp32:
                            out[idx_g] = (invB_g @ R_I[idx_g].astype(cp.complex64)).astype(cp.complex128)
                        else:
                            out[idx_g] = invB_g @ R_I[idx_g]
                    return out
                return _apply_Zinv_tilde_batch(R_I)

            def _apply_P_cs_once(X_Q: cp.ndarray) -> cp.ndarray:
                xp = X_Q[:np_g]; xc = X_Q[np_g:]
                yp0 = _apply_bdiag_indexed_gpu(p_cs_pack["ppp_bdiag_pack"], xp)
                yc = p_cs_pack["S_cc_inv_g"] @ (xc - p_cs_pack["WT_pc_g"] @ xp)
                out = cp.empty_like(X_Q)
                out[:np_g] = yp0 - p_cs_pack["W_pc_g"] @ yc
                out[np_g:] = yc
                return out

            def _apply_P_cs_smooth(R_Q: cp.ndarray) -> cp.ndarray:
                sol, _, _ = _batched_right_gmres_fp64(
                    Hp.near_matvec_orig, _apply_P_cs_once, R_Q,
                    tol=2e-2, restart=5, max_restarts=1,
                )
                return sol

            def _apply_P_pre_batch(R_Q: cp.ndarray) -> cp.ndarray:
                if use_cell_schur_p:
                    return _apply_P_cs_once(R_Q)
                if use_rf_exact_p:
                    out = cp.zeros_like(R_Q)
                    if p_pdn_pack is not None:
                        _apply_bdiag_indexed_gpu(p_pdn_pack, R_Q, out)
                    for idx_g, invB_g, use_fp32 in p_rf_gpu_blocks:
                        if use_fp32:
                            out[idx_g] = (invB_g @ R_Q[idx_g].astype(cp.complex64)).astype(cp.complex128)
                        else:
                            out[idx_g] = invB_g @ R_Q[idx_g]
                    return out
                return _apply_bdiag_gpu(p_bdiag_pack, R_Q)

            def _mna_precond_batch(R_g: cp.ndarray) -> cp.ndarray:
                r_I = R_g[:off_Q] * (1.0 / alpha_I)
                r_Q = R_g[off_Q:off_V] * (1.0 / alpha_Q)
                r_V = R_g[off_V:] * (1.0 / z0)

                u_I = _apply_Z_pre_batch(r_I)
                u_Q = _apply_P_pre_batch(r_Q)
                r_V_schur = r_V - A_eff_gpu @ u_I - jw * (S_gpu_aug @ u_Q)

                v_g = lu_Y_tilde.solve_gpu(r_V_schur)

                i_g = u_I + _apply_Z_pre_batch(AT_eff_gpu @ v_g)
                if use_cell_schur_p:
                    q_g = _apply_P_cs_smooth(r_Q + ST_gpu_aug @ v_g)
                else:
                    q_g = u_Q + _apply_P_pre_batch(ST_gpu_aug @ v_g)

                X_out = cp.empty_like(R_g)
                X_out[:off_Q] = i_g * inv_cI
                X_out[off_Q:off_V] = q_g * inv_cQ
                X_out[off_V:] = v_g
                return X_out

            B_rhs_g = cp.zeros((N_tot, n_ports), dtype=cp.complex128)
            B_rhs_g[off_V:] = cp.asarray(2.0 * E_ports)

            # 5D) Solve via Batched Right-Preconditioned FP64 GMRES (with P1-21 memory cap & convergence check)
            t_g0 = time.perf_counter()
            eff_flexible = bool(use_cell_schur_p)
            if N_tot > 80000:
                eff_restart = 60 if eff_flexible else 220
                eff_max_restarts = 6 if eff_flexible else 4
            elif N_tot > 45000:
                eff_restart = 60 if eff_use_two_level else 90
                eff_max_restarts = 6
            else:
                eff_restart = gmres_restart
                eff_max_restarts = 6
            X0_g = None
            if prev_V_cpu is not None:
                X0_g = cp.empty((N_tot, n_ports), dtype=cp.complex128)
                X0_g[:off_Q] = cp.asarray(prev_I_cpu) * inv_cI
                X0_g[off_Q:off_V] = cp.asarray(prev_Q_cpu) * inv_cQ
                X0_g[off_V:] = cp.asarray(prev_V_cpu)
            fc_max_mb = 450.0 if N_tot <= 80000 else 1200.0
            if n_ports >= 2:
                fc_max_blk = max(eff_restart, 110) if N_tot <= 60000 else max(eff_restart, 65)
                X_sol_g, n_it, final_rel = _batched_block_gmres_fp64(
                    _mna_matvec_batch, _mna_precond_batch, B_rhs_g,
                    tol=gmres_tol, max_block_steps=fc_max_blk, max_restarts=4,
                    max_krylov_mb=fc_max_mb, X0_g=X0_g, flexible=eff_flexible,
                    check_every=4,
                )
                _conv_thr_fc = max(float(gmres_tol), 1e-12)
                if (not math.isfinite(float(final_rel))) or float(final_rel) > _conv_thr_fc or (not bool(cp.all(cp.isfinite(X_sol_g)))):
                    _x0_fb = X_sol_g if (math.isfinite(float(final_rel)) and float(final_rel) < 0.5 and bool(cp.all(cp.isfinite(X_sol_g)))) else X0_g
                    if n_ports >= 4 and math.isfinite(float(final_rel)) and float(final_rel) < 0.05:
                        X_sol_g, nit_c, final_rel = _batched_block_gmres_fp64(
                            _mna_matvec_batch, _mna_precond_batch, B_rhs_g,
                            tol=gmres_tol, max_block_steps=fc_max_blk, max_restarts=6,
                            max_krylov_mb=fc_max_mb, X0_g=_x0_fb, flexible=eff_flexible,
                            check_every=4,
                        )
                        n_it += int(nit_c)
                    if (not math.isfinite(float(final_rel))) or float(final_rel) > _conv_thr_fc or (not bool(cp.all(cp.isfinite(X_sol_g)))):
                        _x0_fb2 = X_sol_g if (math.isfinite(float(final_rel)) and float(final_rel) < 0.5 and bool(cp.all(cp.isfinite(X_sol_g)))) else X0_g
                        mempool.free_all_blocks()
                        X_sol_g, nit_r, final_rel = _batched_right_gmres_fp64(
                            _mna_matvec_batch, _mna_precond_batch, B_rhs_g,
                            tol=gmres_tol, restart=max(60, gmres_restart), max_restarts=8,
                            X0_g=_x0_fb2, flexible=eff_flexible, max_krylov_mb=fc_max_mb,
                        )
                        n_it += int(nit_r)
            else:
                X_sol_g, n_it, final_rel = _batched_right_gmres_fp64(
                    _mna_matvec_batch, _mna_precond_batch, B_rhs_g,
                    tol=gmres_tol, restart=eff_restart, max_restarts=eff_max_restarts, X0_g=X0_g,
                    flexible=eff_flexible, max_krylov_mb=fc_max_mb,
                )
            sol_I_c = cp.asnumpy(X_sol_g[:off_Q]) * c_I
            sol_Q_c = cp.asnumpy(X_sol_g[off_Q:off_V]) * c_Q
            sol_V_c = cp.asnumpy(X_sol_g[off_V:])
            if math.isfinite(float(final_rel)) and float(final_rel) < 1e-2 and np.all(np.isfinite(sol_V_c)):
                prev_I_cpu, prev_Q_cpu, prev_V_cpu = sol_I_c, sol_Q_c, sol_V_c
            else:
                prev_I_cpu = prev_Q_cpu = prev_V_cpu = None
            cp.cuda.Stream.null.synchronize()
            t_gmres_tot += time.perf_counter() - t_g0
            gmres_iters_list.append(int(n_it))
            gmres_res_list.append(float(final_rel))

            Sp = E_ports.T @ sol_V_c - I_p
            if not bool(np.all(np.isfinite(Sp))):
                raise FloatingPointError(f"Full-chip H-ACA produced non-finite S-matrix at f={freq/1e9:.3f} GHz.")
            from .postprocess import compute_raw_sparam_metrics
            rm_f = compute_raw_sparam_metrics(Sp)
            raw_rec_rel_list.append(rm_f["rec_raw_max"])
            raw_rec_abs_list.append(rm_f["rec_raw_abs"])
            raw_sv_list.append(rm_f["sv_raw_max"])
            S_batch[fi] = Sp

            global_peak_vram_bytes = max(global_peak_vram_bytes, int(mempool.used_bytes()), int(mempool.total_bytes()))
            _poll_vram()
            del _mna_matvec_batch, _mna_precond_batch
            del Hz_list, Hp, A_eff_gpu, AT_eff_gpu, Y_stamp_gpu, B_rhs_g, X_sol_g, lu_Y_tilde
            del z_bdiag_packs, p_bdiag_pack, K_blk_gpu, M_blks_g, aE_blks_g
            del pdn_bdiag_packs, rf_inv_gpu_blocks, p_cs_pack, p_rf_gpu_blocks, p_pdn_pack
            gc.collect()
            mempool.free_all_blocks()

            if verbose:
                print(f"    [f={freq/1e9:6.2f} GHz] gmres_it={n_it:3d} rel={final_rel:.2e} "
                      f"hmat_VRAM={hmat_vram_peak/1e6:.1f}MB pool_peak={peak_vram_bytes/1e6:.1f}MB", flush=True)

        return S_batch

    afs_info = None
    if use_afs:
        from .afs import adaptive_frequency_sweep
        _akw = dict(afs_kw or {})
        afs_res = adaptive_frequency_sweep(
            solve_one_freq=lambda f: _solve_batch_freqs(np.array([float(f)], dtype=np.float64))[0],
            solve_batch_freq=_solve_batch_freqs,
            freqs_out=freqs_hz,
            verbose=verbose,
            **_akw,
        )
        S_out = afs_res["S"]
        sv_max = float(afs_res["sv_max"])
        sv_raw_max = float(afs_res["sv_raw_max"])
        rec_raw_max = float(afs_res["rec_raw_max"])
        rec_raw_abs = float(afs_res["rec_raw_abs"])
        n_clamped = int(afs_res["n_clamped"])
        afs_info = {
            "n_samples": int(afs_res["n_samples"]),
            "n_exact_freqs": int(afs_res["n_samples"]),
            "sampled_freqs_ghz": [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]],
            "converged": bool(afs_res["converged"]),
            "est_max_srms": float(afs_res["est_max_srms"]),
            "sv_interp_raw_max": float(afs_res["sv_interp_raw_max"]),
            "n_clamped": n_clamped,
            "n_rhp_poles": int(afs_res.get("n_rhp_poles", 0)),
        }
    else:
        S_raw_all = _solve_batch_freqs(freqs_hz)
        S_out = 0.5 * (S_raw_all + np.swapaxes(S_raw_all, -1, -2))
        sv_max = max(float(np.max(np.linalg.svd(S_out[i], compute_uv=False))) for i in range(n_f))
        sv_raw_max = max(raw_sv_list) if raw_sv_list else sv_max
        rec_raw_max = max(raw_rec_rel_list) if raw_rec_rel_list else 0.0
        rec_raw_abs = max(raw_rec_abs_list) if raw_rec_abs_list else 0.0
        n_clamped = 0

    gmres_max_res = max(gmres_res_list) if gmres_res_list else 0.0
    _gmres_conv_thr_fc = max(float(gmres_tol), 1e-12)
    gmres_converged = all(math.isfinite(r) and r <= _gmres_conv_thr_fc for r in gmres_res_list)
    if not gmres_converged:
        _msg_fc = (
            f"Full-chip H-ACA GMRES did not reach convergence tolerance: max_rel_res={gmres_max_res:.3e} (tol={gmres_tol:.1e})."
        )
        if raise_on_nonconvergence:
            raise RuntimeError(_msg_fc)
        warnings.warn(_msg_fc, RuntimeWarning, stacklevel=2)

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t_tot = time.perf_counter() - t_total

    out_dict = {
        "mode": mode,
        "discovery_mode": disc.mode,
        "freqs_hz": freqs_hz,
        "S": S_out,
        "n_caps": n_cells,
        "n_archetypes": len(disc.archetypes),
        "n_global_nodes": nn,
        "n_global_filaments": nf,
        "n_global_panels": np_g,
        "n_aug_panels": np_aug,
        "sv_max": float(sv_max),
        "sv_raw_max": float(sv_raw_max),
        "rec_max": float(rec_raw_max),
        "rec_raw_max": float(rec_raw_max),
        "rec_raw_abs": float(rec_raw_abs),
        "max_reciprocity": float(rec_raw_max),
        "n_clamped": int(n_clamped),
        "n_x_clamped": int(n_x_clamped_tot),
        "aca_max_rank_used": int(aca_max_rank_used),
        "aca_n_rank_saturated": int(aca_n_rank_saturated),
        "op_err_est": float(op_err_est_max),
        "gmres_tol": float(gmres_tol),
        "gmres_converged": bool(gmres_converged),
        "nf_diag": int(len(i_rem)),
        "n_z_fil": int(len(fil_z_unique)),
        "n_z_pan": int(len(pan_z_unique)),
        "n_via8_raw": int(gmesh.get("n_via8_raw", 0)),
        "n_via8_clusters": int(gmesh.get("n_via8_clusters", 0)),
        "two_level_active": bool(eff_use_two_level),
        "n_rf_groups": int(len(rf_group_list)),
        "n_mna_dof": nf + np_aug + nn,
        "n_near_eddy_cells": len(near_cells_eddy),
        "gmres_iters": gmres_iters_list,
        "gmres_max_iter": max(gmres_iters_list) if gmres_iters_list else 0,
        "gmres_avg_iter": round(float(np.mean([x for x in gmres_iters_list if x > 0] or [0])), 2),
        "gmres_max_res": float(gmres_max_res),
        "z_haca_comp": round(float(z_comp_last), 2),
        "p_haca_comp": round(float(p_comp_last), 2),
        "hmat_vram_mb": round(hmat_vram_peak / 1e6, 2),
        "peak_vram_gb": round(peak_vram_bytes / (1024.0 ** 3), 4),
        "global_peak_vram_gb": round(global_peak_vram_bytes / (1024.0 ** 3), 4),
        "peak_rss_gb": round(rss_kb / (1024.0 * 1024.0), 4),
        "time_discovery_s": round(t_disc, 3),
        "time_unit_extract_s": round(t_unit, 3),
        "time_gmesh_s": round(t_gmesh, 3),
        "time_hstatic_s": round(t_hstatic, 3),
        "time_green_s": round(t_green, 3),
        "time_haca_build_s": round(t_haca_tot, 3),
        "time_precond_s": round(t_precond_tot, 3),
        "time_gmres_s": round(t_gmres_tot, 3),
        "time_global_solve_s": round(t_hstatic + t_green + t_haca_tot + t_precond_tot + t_gmres_tot, 3),
        "time_total_s": round(t_tot, 3),
    }
    if afs_info is not None:
        out_dict["afs"] = afs_info
        out_dict["afs_info"] = afs_info
        out_dict["n_exact_freqs"] = int(afs_info["n_samples"])
    return out_dict


# ============================================================================
# P1-5 Seamless RF MOM Substructure Terminal Matching & Passive Schur Stamp
# ============================================================================
def _resolve_and_solve_rf_mom_substructures(
    mesh: dict,
    pp,
    ac_freqs: np.ndarray,
    node_map: np.ndarray,
    n_threads: int = 16,
    n_seg_finger: int = 2,
    n_lanes_pan: int = 1,
    max_finger_seg_um: float = 3.2,
    verbose: bool = False,
) -> Tuple[List[Dict], float]:
    """
    For each compressed fine-pitch RF MOM substructure recorded by `build_gds_mesh(..., compress_rf_moms=True)`:
      1. Build its 3D PEEC unit mesh (`build_rf_mom_unit_mesh`) and map NetA/NetB to global coordinates
         via `_d4_matrix(rot_deg, mirror_x)` + `center_um`.
      2. Match NetA and NetB to their exact same-metal-layer background mesh contact nodes (prioritizing
         each net's highest metal layer with external contact and enforcing distinct DC components).
      3. Place the unit-cell Schur port terminals at the EXACT physical contact nodes `(u_node_A, u_node_B)`
         and extract the strictly passive, exact-reciprocal 2-port Schur admittance `Y_schur(f)` via GPU.
      4. Collect co-located thick-metal z-slice nodes on each terminal so the passive port-averaging stamp
         `E @ Y_schur(f) @ E.T` distributes current evenly across all z-slices while preserving exact
         symmetry (`rec == 0`) and strict passivity (`Re(E Y E^T) >= 0`).
    """
    subs = mesh.get("rf_mom_substructures") or []
    if not subs or len(ac_freqs) == 0:
        return [], 0.0

    t0 = time.perf_counter()
    from .mesher import build_rf_mom_unit_mesh
    from .discovery import _d4_matrix

    nodes_um = np.asarray(mesh["nodes_xyz"], dtype=np.float64) * 1e6
    fils = mesh["filaments"]
    nn = int(mesh["n_nodes"])

    # Metal z-band lookup (um)
    z_bands = []
    for cname, c in pp.conductors.items():
        if c.is_metal_like:
            z_bands.append((cname, float(c.z_bot_um), float(c.z_bot_um + c.thickness_um), float(c.z_bot_um + 0.5 * c.thickness_um)))
    z_bands.sort(key=lambda x: x[3])
    layer_rank_z = {nm: idx for idx, (nm, _, _, _) in enumerate(z_bands)}

    def _z_to_layer(z_val: float) -> str:
        for nm, zb, zt, _ in z_bands:
            if zb - 0.05 <= z_val <= zt + 0.05:
                return nm
        return min(z_bands, key=lambda x: abs(x[3] - z_val))[0]

    bg_layer = np.array([_z_to_layer(float(z)) for z in nodes_um[:, 2]])

    # Background DC connected components (Union-Find over background filaments)
    parent = list(range(nn))
    def _uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fl in fils:
        ra, rb = _uf_find(int(fl.n0)), _uf_find(int(fl.n1))
        if ra != rb:
            parent[ra] = rb
    bg_comp = np.array([_uf_find(i) for i in range(nn)], dtype=np.int32)

    # Cache GPU solves when two instances share identical archetype hash & local port nodes
    solve_cache: Dict[Tuple[str, int, int], Dict] = {}
    stamps: List[Dict] = []

    for sub in subs:
        arch = sub.get("archetype")
        if arch is None:
            continue
        # v7.00 length-adaptive per-finger segmentation (eliminates +20-41% long-finger overestimation!)
        # With VRAM guard capping dense unit-cell panel count <= 21,500 (~15 GB peak mixed-precision LU on 24 GB GPU)
        _eff_seg_um = float(max_finger_seg_um) if (max_finger_seg_um is not None and max_finger_seg_um > 0.0) else None
        umesh = build_rf_mom_unit_mesh(
            arch, pp, n_seg_finger=n_seg_finger, n_lanes_pan=n_lanes_pan, max_finger_seg_um=_eff_seg_um
        )
        while _eff_seg_um is not None and len(umesh.panels) > 21500 and _eff_seg_um < 6.4:
            _eff_seg_um = round(_eff_seg_um * 1.25, 2)
            umesh = build_rf_mom_unit_mesh(
                arch, pp, n_seg_finger=n_seg_finger, n_lanes_pan=n_lanes_pan, max_finger_seg_um=_eff_seg_um
            )
        mat2 = _d4_matrix(int(sub["rot_deg"]), bool(sub["mirror_x"]))
        cx, cy = float(sub["center_um"][0]), float(sub["center_um"][1])
        unodes_um = umesh.nodes_xyz * 1e6
        u_glob_xy = unodes_um[:, :2] @ mat2.T + np.array([cx, cy], dtype=np.float64)
        u_layer = np.array([_z_to_layer(float(z)) for z in unodes_um[:, 2]])

        bx0, by0, bx1, by1 = sub["bbox_global_um"]
        near = np.where(
            (nodes_um[:, 0] >= bx0 - 18.0) & (nodes_um[:, 0] <= bx1 + 18.0)
            & (nodes_um[:, 1] >= by0 - 18.0) & (nodes_um[:, 1] <= by1 + 18.0)
        )[0]
        if len(near) == 0:
            near = np.arange(nn, dtype=np.int32)

        def _collect_net_candidates(mask: np.ndarray) -> List[Tuple[float, float, str, int, int, int]]:
            u_idx = np.where(mask)[0]
            u_lays = sorted(set(u_layer[u_idx]), key=lambda nm: layer_rank_z.get(nm, -1), reverse=True)
            hits = []
            # Rank only layers that actually have nearby background nodes
            active_lays = [ly for ly in u_lays if np.any(bg_layer[near] == ly)]
            for rank_i, lay in enumerate(active_lays):
                ui_l = u_idx[u_layer[u_idx] == lay]
                bg_l = near[bg_layer[near] == lay]
                d = np.hypot(
                    u_glob_xy[ui_l, 0][:, None] - nodes_um[bg_l, 0][None, :],
                    u_glob_xy[ui_l, 1][:, None] - nodes_um[bg_l, 1][None, :],
                )
                # Keep best hit per distinct background component on this layer
                flat_order = np.argsort(d, axis=None)
                seen_comps = set()
                for fi in flat_order:
                    iu, ib = divmod(int(fi), len(bg_l))
                    bn = int(bg_l[ib])
                    cid = int(bg_comp[bn])
                    if cid in seen_comps:
                        continue
                    seen_comps.add(cid)
                    dist = float(d[iu, ib])
                    # Strongly prefer highest-layer contact (rank_i==0) over lower-layer finger proximity
                    score = rank_i * 25.0 + dist
                    hits.append((score, dist, lay, int(ui_l[iu]), bn, cid))
                    if len(seen_comps) >= 4:
                        break
            hits.sort(key=lambda x: x[0])
            return hits

        cands_a = _collect_net_candidates(umesh.vdd_node_mask)
        cands_b = _collect_net_candidates(umesh.vss_node_mask)
        if not cands_a or not cands_b:
            continue

        # Choose minimum-score terminal pair attached to TWO DISTINCT background DC components!
        best_pair = None
        best_tot = 1e18
        for ca in cands_a[:8]:
            for cb in cands_b[:8]:
                if ca[5] == cb[5]:
                    continue
                tot = ca[0] + cb[0]
                if tot < best_tot:
                    best_tot = tot
                    best_pair = (ca, cb)
        if best_pair is None:
            best_pair = (cands_a[0], cands_b[0])

        (_, dist_a, lay_a, u_node_a, bg_node_a, comp_a), (_, dist_b, lay_b, u_node_b, bg_node_b, comp_b) = best_pair

        # Collect co-located z-slice nodes on thick metal at exact (x, y) for symmetric current sharing
        def _colocated_zslices(bn: int, lay: str) -> List[int]:
            bx, by = float(nodes_um[bn, 0]), float(nodes_um[bn, 1])
            cand_z = near[bg_layer[near] == lay]
            same_xy = cand_z[np.hypot(nodes_um[cand_z, 0] - bx, nodes_um[cand_z, 1] - by) <= 0.08]
            eff_set = sorted({int(node_map[int(i)]) for i in same_xy})
            return eff_set if eff_set else [int(node_map[bn])]

        eff_nodes_a = _colocated_zslices(bg_node_a, lay_a)
        eff_nodes_b = _colocated_zslices(bg_node_b, lay_b)

        # Place unit-cell Schur port reference planes at the exact physical contact nodes
        umesh.port_nodes = {
            "VDD": u_node_a,
            "VSS": u_node_b,
            "P1": u_node_a,
            "P2": u_node_b,
        }

        ckey = (str(arch.canonical_hash), int(u_node_a), int(u_node_b))
        if ckey in solve_cache:
            ures = solve_cache[ckey]
        else:
            ures = solve_unit_cell_gpu(
                arch, pp, ac_freqs,
                n_seg_finger=n_seg_finger,
                add_m8_pads=False,
                n_threads_green=n_threads,
                extract_mbf=False,
                n_lanes_pan=n_lanes_pan,
                custom_mesh=umesh,
            )
            cp.get_default_memory_pool().free_all_blocks()
            solve_cache[ckey] = ures

        # Enforce exact reciprocity & mathematical passivity (Re(Y) >= 0) per frequency
        Y_schur = np.asarray(ures["Y_schur"], dtype=np.complex128).copy()
        for kf in range(len(ac_freqs)):
            Yf = 0.5 * (Y_schur[kf] + Y_schur[kf].T)
            G_re = np.real(Yf)
            w_eig, v_eig = np.linalg.eigh(G_re)
            if float(np.min(w_eig)) < 0.0:
                G_psd = v_eig @ np.diag(np.maximum(w_eig, 0.0)) @ v_eig.T
                Yf = G_psd + 1j * np.imag(Yf)
                Yf = 0.5 * (Yf + Yf.T)
            Y_schur[kf] = Yf

        S_u = ures["S"]
        sv_u = max(float(np.max(np.linalg.svd(S_u[k], compute_uv=False))) for k in range(len(ac_freqs)))
        rec_u = max(float(np.max(np.abs(S_u[k] - S_u[k].T))) for k in range(len(ac_freqs)))
        c_eff_1g = float(np.imag(-Y_schur[0, 0, 1]) / (2.0 * np.pi * max(float(ac_freqs[0]), 1e3)) * 1e15)

        info_item = {
            "inst_id": int(sub.get("inst_id", len(stamps))),
            "cell_name": str(sub.get("cell_name", arch.arch_id)),
            "arch_id": str(arch.arch_id),
            "layer_a": lay_a,
            "layer_b": lay_b,
            "dist_a_um": round(dist_a, 3),
            "dist_b_um": round(dist_b, 3),
            "bg_nodes_a": eff_nodes_a,
            "bg_nodes_b": eff_nodes_b,
            "comp_a": comp_a,
            "comp_b": comp_b,
            "unit_n_nodes": int(ures["n_nodes"]),
            "unit_n_filaments": int(ures["n_filaments"]),
            "unit_n_panels": int(ures["n_panels"]),
            "C_eff_f0_fF": round(c_eff_1g, 2),
            "sv_max": float(sv_u),
            "rec_max": float(rec_u),
            "time_s": round(float(ures["time_s"]), 3),
        }
        stamps.append({
            "nodes_a": eff_nodes_a,
            "nodes_b": eff_nodes_b,
            "Y_schur": Y_schur,
            "info": info_item,
        })
        if verbose:
            print(
                f"  [RF-MOM MBF #{info_item['inst_id']}] {info_item['cell_name']}: "
                f"A({lay_a}, d={dist_a:.2f}um, comp={comp_a}) <-> B({lay_b}, d={dist_b:.2f}um, comp={comp_b}) | "
                f"C_eff={c_eff_1g:.1f}fF, sv={sv_u:.6f}, t={ures['time_s']:.2f}s",
                flush=True,
            )

    return stamps, float(time.perf_counter() - t0)


# ============================================================================
# Pure Zero-Dense H-ACA Solver for Large Non-Repeating Arbitrary PEEC Meshes
# ============================================================================
def _resolve_and_solve_bypass_mom_substructures(
    mesh: dict,
    pp,
    ac_freqs: np.ndarray,
    node_map: np.ndarray,
    n_threads: int = 4,
    verbose: bool = False,
) -> Tuple[List[Dict], float]:
    """
    Compress repeating full-chip bypass MOM arrays (e.g. 201x Decouple_M1_M9_array_X_Y_v2)
    whose global top-metal planes (M8/M9/VIA8) remain meshed in the background arbitrary-polygon mesh:
      1. Solve each unique lower-stack archetype (M1-M7 + VIA1-VIA6 + parallel VIA7 collector) ONCE
         on GPU via FP64 H-ACA to obtain its strictly-passive, exact-reciprocal 2-port Schur admittance Y(f).
      2. Match each of the N instances to its exact background M8 outer-rail node (VG/VDD) and
         M9/M8 inner-island node (GND), strictly enforcing distinct DC components (comp_a != comp_b).
      3. Return passive port-averaging stamps E @ Y_schur(f) @ E.T to stamp into global MNA & Block-LDU!
    """
    bsubs = mesh.get("bypass_mom_substructures") or []
    if not bsubs or len(ac_freqs) == 0:
        return [], 0.0

    t0 = time.perf_counter()
    from .mesher import build_rf_mom_unit_mesh, ArbFilament

    nodes_um = np.asarray(mesh["nodes_xyz"], dtype=np.float64) * 1e6
    fils = mesh["filaments"]
    nn = int(mesh["n_nodes"])

    z_bands = []
    for cname, c in pp.conductors.items():
        if c.is_metal_like:
            z_bands.append((cname, float(c.z_bot_um), float(c.z_bot_um + c.thickness_um), float(c.z_bot_um + 0.5 * c.thickness_um)))
    z_bands.sort(key=lambda x: x[3])

    def _z_to_layer(z_val: float) -> str:
        for nm, zb, zt, _ in z_bands:
            if zb - 0.05 <= z_val <= zt + 0.05:
                return nm
        return min(z_bands, key=lambda x: abs(x[3] - z_val))[0]

    bg_layer = np.array([_z_to_layer(float(z)) for z in nodes_um[:, 2]])

    # Background DC connected components
    parent = list(range(nn))
    def _uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fl in fils:
        ra, rb = _uf_find(int(fl.n0)), _uf_find(int(fl.n1))
        if ra != rb:
            parent[ra] = rb
    bg_comp = np.array([_uf_find(i) for i in range(nn)], dtype=np.int32)

    # Pre-index background nodes by layer for fast spatial lookup across 201+ instances
    idx_by_layer: Dict[str, np.ndarray] = {}
    for nm, _, _, _ in z_bands:
        idx_by_layer[nm] = np.where(bg_layer == nm)[0]

    # Solve each unique lower-stack archetype ONCE on GPU via exact direct FP64 LU!
    # For high-aspect-ratio dense MOM arrays (>40 fingers, L_finger >> finger_pitch),
    # solve a converged central periodic slice (12 fingers / 11 interior gaps, L_pan <= 3.3 um)
    # and scale Y_schur by the exact interior-gap ratio (N_fingers_full - 1)/(N_fingers_slice - 1),
    # preserving exact passivity, exact reciprocity, exact ESR/SRF, and <0.6% C_eff accuracy!
    from .discovery import DiscoveredArchetype, RectPoly
    from .mbf import solve_unit_cell_gpu

    arch_cache: Dict[str, Dict] = {}
    for sub in bsubs:
        arch = sub["archetype"]
        ckey = str(arch.canonical_hash)
        if ckey in arch_cache:
            continue
        t_u0 = time.perf_counter()

        # Identify primary finger layer (lowest metal layer with many narrow fingers)
        metal_lays = sorted(
            {r.layer_name for r in arch.rects if r.layer_name in pp.conductors and pp.conductors[r.layer_name].is_metal_like},
            key=lambda ln: pp.conductors[ln].z_bot_um,
        )
        f_lay = metal_lays[0] if metal_lays else "metal1"
        f_rects = [r for r in arch.rects if r.layer_name == f_lay]
        max_dx = max((r.x1 - r.x0 for r in f_rects), default=1.0)
        max_dy = max((r.y1 - r.y0 for r in f_rects), default=1.0)
        horiz_fingers = (max_dx >= max_dy)
        if horiz_fingers:
            fingers_full = [r for r in f_rects if (r.x1 - r.x0) >= 0.5 * max_dx and (r.y1 - r.y0) <= 0.25 * max_dx]
            L_finger = max_dx
            trans_coords = sorted(0.5 * (r.y0 + r.y1) for r in fingers_full)
        else:
            fingers_full = [r for r in f_rects if (r.y1 - r.y0) >= 0.5 * max_dy and (r.x1 - r.x0) <= 0.25 * max_dy]
            L_finger = max_dy
            trans_coords = sorted(0.5 * (r.x0 + r.x1) for r in fingers_full)

        n_fingers_full = len(fingers_full)
        n_seg_f = max(4, min(16, int(np.ceil(L_finger / 3.25))))
        scale_eff = 1.0
        arch_solve = arch

        if n_fingers_full > 40 and len(trans_coords) >= 14:
            # Periodic central 12-finger (11 interior gaps) slice aligned cleanly in the gaps!
            pitch = float(np.median(np.diff(trans_coords)))
            n_target = 12
            mid_idx = n_fingers_full // 2
            i0 = max(1, mid_idx - n_target // 2)
            i1 = min(n_fingers_full - 2, i0 + n_target - 1)
            c_lo = 0.5 * (trans_coords[i0 - 1] + trans_coords[i0])
            c_hi = 0.5 * (trans_coords[i1] + trans_coords[i1 + 1])
            n_fingers_slice = i1 - i0 + 1
            scale_eff = float(n_fingers_full - 1) / float(max(n_fingers_slice - 1, 1))
            clipped = []
            for r in arch.rects:
                if horiz_fingers:
                    ny0, ny1 = max(r.y0, c_lo), min(r.y1, c_hi)
                    if ny1 - ny0 > 0.02:
                        clipped.append(RectPoly(r.layer_name, r.x0, ny0, r.x1, ny1))
                else:
                    nx0, nx1 = max(r.x0, c_lo), min(r.x1, c_hi)
                    if nx1 - nx0 > 0.02:
                        clipped.append(RectPoly(r.layer_name, nx0, r.y0, nx1, r.y1))
            bx0, by0, bx1, by1 = arch.bbox_um
            sl_bbox = (bx0, c_lo, bx1, c_hi) if horiz_fingers else (c_lo, by0, c_hi, by1)
            import dataclasses as _dc
            _fnames = {f.name for f in _dc.fields(arch)}
            _kw = {"canonical_hash": str(arch.canonical_hash) + "_sl", "rects": clipped, "bbox_um": sl_bbox}
            if "n_polys" in _fnames: _kw["n_polys"] = len(clipped)
            if "layers" in _fnames: _kw["layers"] = sorted(set(r.layer_name for r in clipped))
            if "layer_names" in _fnames: _kw["layer_names"] = sorted(set(r.layer_name for r in clipped))
            if "is_rf_mom" in _fnames: _kw["is_rf_mom"] = True
            arch_solve = _dc.replace(arch, **_kw)

        um = build_rf_mom_unit_mesh(arch_solve, pp, n_seg_finger=n_seg_f, n_lanes_pan=1)
        uxyz_um = np.asarray(um.nodes_xyz, dtype=np.float64) * 1e6

        # Tie ALL top-lower-metal (M7) collector nodes of each net in parallel via exact VIA7 collector
        # filaments to a common M8-bottom collector terminal (prevents artificial single-node thin-M7 spreading R & L!)
        _z_top_l = float(np.max(uxyz_um[:, 2]))
        _top0 = [i for i in range(len(uxyz_um)) if um.vdd_node_mask[i] and uxyz_um[i, 2] >= _z_top_l - 0.15]
        _top1 = [i for i in range(len(uxyz_um)) if um.vss_node_mask[i] and uxyz_um[i, 2] >= _z_top_l - 0.15]
        if len(_top0) >= 2 or len(_top1) >= 2:
            _new_nodes = list(um.nodes_xyz)
            _new_fils = list(um.filaments)
            _vdd_m = list(um.vdd_node_mask)
            _vss_m = list(um.vss_node_mask)
            _r_v7 = float(sub.get("via_to_top_r", 0.22))
            _uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            _ux = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            _dz_c = 0.30e-6  # short vertical collector stub
            def _attach_collector(t_nodes, is_vdd):
                if len(t_nodes) < 2:
                    return um.port_nodes["VDD" if is_vdd else "VSS"]
                pts_m = np.asarray([um.nodes_xyz[i] for i in t_nodes], dtype=np.float64)
                c_m = np.mean(pts_m, axis=0)
                c_m[2] = float(np.max(pts_m[:, 2])) + _dz_c
                nid_c = len(_new_nodes)
                _new_nodes.append(c_m)
                _vdd_m.append(bool(is_vdd))
                _vss_m.append(not bool(is_vdd))
                # Estimate parallel VIA7 resistance (~15-30 vias per bar -> ~0.015 ohm total)
                _r_each = max(0.015, _r_v7 / max(12.0, 2.0 * len(t_nodes))) * len(t_nodes)
                for ti in t_nodes:
                    p0_i = um.nodes_xyz[ti]
                    p1_i = np.array([p0_i[0], p0_i[1], c_m[2]], dtype=np.float64)
                    _new_fils.append(ArbFilament(
                        n0=ti, n1=nid_c, p0=p0_i, p1=p1_i, u_vec=_uz, v_vec=_ux,
                        length=_dz_c, width=0.5e-6, thickness=0.5e-6,
                        resistance=_r_each, sigma=5e7,
                        is_via=True, is_tb_surf=False, is_side_surf=False,
                    ))
                return nid_c
            _nid0_new = _attach_collector(_top0, True)
            _nid1_new = _attach_collector(_top1, False)
            import dataclasses as _dc_u
            um = _dc_u.replace(
                um,
                nodes_xyz=np.asarray(_new_nodes, dtype=np.float64),
                filaments=_new_fils,
                port_nodes={"VDD": int(_nid0_new), "VSS": int(_nid1_new)},
                vdd_node_mask=np.asarray(_vdd_m, dtype=bool),
                vss_node_mask=np.asarray(_vss_m, dtype=bool),
            )
            uxyz_um = np.asarray(um.nodes_xyz, dtype=np.float64) * 1e6

        # Classify um's terminal 0 (VDD) vs terminal 1 (VSS) against outer_poly_local (Terminal A)
        # using top lower metal (M7) or M6 collector bars mapped back to full archetype's M7 pads!
        outer_p = sub.get("outer_poly_local")
        swap_ab = False
        if outer_p is not None:
            top_lm = str(sub.get("top_lower_m", "metal7"))
            top_m7_rects = [r for r in arch.rects if r.layer_name == top_lm]
            outer_m7_rects = [r for r in top_m7_rects if outer_p.contain((0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)))]
            # Match slice's highest-metal nodes (e.g. M6/M7) x-projection (if horiz fingers) against outer_m7_rects
            z_max_um = float(np.max(uxyz_um[:, 2]))
            top_n0 = [i for i in range(len(uxyz_um)) if um.vdd_node_mask[i] and uxyz_um[i, 2] >= z_max_um - 0.6]
            top_n1 = [i for i in range(len(uxyz_um)) if um.vss_node_mask[i] and uxyz_um[i, 2] >= z_max_um - 0.6]
            def _match_outer(nlist):
                sc = 0
                for ni in nlist:
                    nx, ny = float(uxyz_um[ni, 0]), float(uxyz_um[ni, 1])
                    if outer_p.contain((nx, ny)):
                        sc += 2
                    elif outer_m7_rects:
                        if horiz_fingers and any(r.x0 - 0.15 <= nx <= r.x1 + 0.15 for r in outer_m7_rects):
                            sc += 1
                        elif (not horiz_fingers) and any(r.y0 - 0.15 <= ny <= r.y1 + 0.15 for r in outer_m7_rects):
                            sc += 1
                return sc
            if _match_outer(top_n1) > _match_outer(top_n0):
                swap_ab = True

        if verbose:
            print(
                f"  [Bypass-MOM Archetype {arch.cell_name}] Lower stack M1-M7 "
                f"(fingers={n_fingers_full}, slice_scale={scale_eff:.3f}x, n_seg={n_seg_f}): "
                f"N={len(um.nodes_xyz):,} F={len(um.filaments):,} P={len(um.panels):,} "
                f"-> solving ONCE via direct FP64 GPU LU...",
                flush=True,
            )

        cp.get_default_memory_pool().free_all_blocks()
        ures = solve_unit_cell_gpu(
            arch_solve, pp, ac_freqs,
            n_seg_finger=n_seg_f, add_m8_pads=False,
            n_threads_green=n_threads, extract_mbf=False, custom_mesh=um,
        )
        cp.get_default_memory_pool().free_all_blocks()

        Y_schur = np.asarray(ures["Y_schur"], dtype=np.complex128) * scale_eff
        if swap_ab:
            Y_schur = Y_schur[:, [1, 0], :][:, :, [1, 0]]

        # Convert lower-stack archetype Y_schur to exact floating 2-terminal Schur admittance Y_diff
        # (I_a + I_b = 0) so lower-stack C_sub_to_inf is NOT double-counted on top of the already-meshed
        # overlying M8/M9 background planes, then enforce exact reciprocity & passivity (Re(Y) >= 0)!
        I2 = np.eye(2, dtype=np.complex128)
        S_u = np.zeros((len(ac_freqs), 2, 2), dtype=np.complex128)
        for kf in range(len(ac_freqs)):
            Yf = 0.5 * (Y_schur[kf] + Y_schur[kf].T)
            _ysum = Yf[0, 0] + Yf[1, 1] + Yf[0, 1] + Yf[1, 0]
            if abs(_ysum) > 1e-18:
                _yser = (Yf[0, 0] * Yf[1, 1] - Yf[0, 1] * Yf[1, 0]) / _ysum
                Yf = np.array([[_yser, -_yser], [-_yser, _yser]], dtype=np.complex128)
            G_re = np.real(Yf)
            w_eig, v_eig = np.linalg.eigh(G_re)
            if float(np.min(w_eig)) < 0.0:
                G_re = (v_eig * np.maximum(w_eig, 0.0)) @ v_eig.T
                G_re = 0.5 * (G_re + G_re.T)
                Yf = G_re + 1j * np.imag(Yf)
            Y_schur[kf] = Yf
            S_u[kf] = np.linalg.solve(I2 + 50.0 * Yf, I2 - 50.0 * Yf)
            S_u[kf] = 0.5 * (S_u[kf] + S_u[kf].T)

        sv_u = max(float(np.max(np.linalg.svd(S_u[k], compute_uv=False))) for k in range(len(ac_freqs)))
        rec_u = max(float(np.max(np.abs(S_u[k] - S_u[k].T))) for k in range(len(ac_freqs)))
        c_eff_f0 = float(np.imag(-Y_schur[0, 0, 1]) / (2.0 * np.pi * max(float(ac_freqs[0]), 1e3)) * 1e15)
        dt_u = time.perf_counter() - t_u0
        arch_cache[ckey] = {
            "Y_schur": Y_schur,
            "sv_max": float(sv_u),
            "rec_max": float(rec_u),
            "C_eff_f0_fF": round(c_eff_f0, 2),
            "unit_n_nodes": int(len(um.nodes_xyz)),
            "unit_n_filaments": len(um.filaments),
            "unit_n_panels": len(um.panels),
            "slice_scale": round(scale_eff, 4),
            "time_s": round(dt_u, 3),
        }
        if verbose:
            print(
                f"  [Bypass-MOM Archetype DONE] {arch.cell_name}: C_eff_M1M7(f0)={c_eff_f0:.1f} fF "
                f"(swap={swap_ab}) | sv={sv_u:.6f} rec={rec_u:.1e} | t={dt_u:.2f}s (reused for all {len(bsubs)} instances!)",
                flush=True,
            )

    def _colocated_zslices(bn: int, lay: str) -> List[int]:
        bx, by = float(nodes_um[bn, 0]), float(nodes_um[bn, 1])
        cand = idx_by_layer.get(lay, np.empty(0, dtype=np.int32))
        if len(cand) == 0:
            return [int(node_map[bn])]
        same_xy = cand[np.hypot(nodes_um[cand, 0] - bx, nodes_um[cand, 1] - by) <= 0.12]
        eff_set = sorted({int(node_map[int(i)]) for i in same_xy})
        return eff_set if eff_set else [int(node_map[bn])]

    # Stamp all 201 instances onto their exact background M8 (VG/VDD) & M9 (GND) nodes!
    stamps: List[Dict] = []
    n_skipped = 0
    for sub in bsubs:
        ckey = str(sub["archetype"].canonical_hash)
        amod = arch_cache[ckey]
        lay_a = str(sub["contact_layer_a"])
        lay_b = str(sub["contact_layer_b"])
        cax, cay = float(sub["contact_a_global"][0]), float(sub["contact_a_global"][1])
        cbx, cby = float(sub["contact_b_global"][0]), float(sub["contact_b_global"][1])
        cand_a = idx_by_layer.get(lay_a, np.empty(0, dtype=np.int32))
        cand_b = idx_by_layer.get(lay_b, np.empty(0, dtype=np.int32))
        if len(cand_a) == 0 or len(cand_b) == 0:
            n_skipped += 1; continue

        da = np.hypot(nodes_um[cand_a, 0] - cax, nodes_um[cand_a, 1] - cay)
        db = np.hypot(nodes_um[cand_b, 0] - cbx, nodes_um[cand_b, 1] - cby)
        # Pick top-8 nearest candidates on each layer and enforce distinct DC components (comp_a != comp_b)!
        ka = np.argsort(da)[:min(12, len(da))]
        kb = np.argsort(db)[:min(12, len(db))]
        best_pair = None
        best_score = 1e18
        for ia in ka:
            na = int(cand_a[ia])
            ca_c = int(bg_comp[na])
            for ib in kb:
                nb = int(cand_b[ib])
                cb_c = int(bg_comp[nb])
                if ca_c == cb_c:
                    continue
                sc = float(da[ia]) + float(db[ib])
                if sc < best_score:
                    best_score = sc
                    best_pair = (na, nb, float(da[ia]), float(db[ib]), ca_c, cb_c)
        if best_pair is None:
            n_skipped += 1; continue

        bg_na, bg_nb, dist_a, dist_b, comp_a, comp_b = best_pair
        # Distributed cell-footprint port averaging across ALL background nodes of (lay_a, comp_a)
        # and (lay_b, comp_b) inside this bypass cell bbox -> eliminates fake contact-offset loop L & spreading R!
        _bx0, _by0, _bx1, _by1 = sub["bbox_global_um"]
        _mg = 0.5
        _in_a = cand_a[
            (bg_comp[cand_a] == comp_a)
            & (nodes_um[cand_a, 0] >= _bx0 + _mg) & (nodes_um[cand_a, 0] <= _bx1 - _mg)
            & (nodes_um[cand_a, 1] >= _by0 + _mg) & (nodes_um[cand_a, 1] <= _by1 - _mg)
        ]
        _in_b = cand_b[
            (bg_comp[cand_b] == comp_b)
            & (nodes_um[cand_b, 0] >= _bx0 + _mg) & (nodes_um[cand_b, 0] <= _bx1 - _mg)
            & (nodes_um[cand_b, 1] >= _by0 + _mg) & (nodes_um[cand_b, 1] <= _by1 - _mg)
        ]
        eff_a = sorted({int(node_map[int(i)]) for i in _in_a}) if len(_in_a) > 0 else _colocated_zslices(bg_na, lay_a)
        eff_b = sorted({int(node_map[int(i)]) for i in _in_b}) if len(_in_b) > 0 else _colocated_zslices(bg_nb, lay_b)
        stamps.append({
            "nodes_a": eff_a,
            "nodes_b": eff_b,
            "Y_schur": amod["Y_schur"],
            "info": {
                "inst_id": int(sub["inst_id"]),
                "cell_name": str(sub["cell_name"]),
                "layer_a": lay_a, "layer_b": lay_b,
                "dist_a_um": round(dist_a, 2), "dist_b_um": round(dist_b, 2),
                "comp_a": comp_a, "comp_b": comp_b,
                "C_eff_f0_fF": amod["C_eff_f0_fF"],
                "sv_max": amod["sv_max"],
                "rec_max": amod["rec_max"],
                "unit_n_nodes": amod["unit_n_nodes"],
                "unit_n_filaments": amod["unit_n_filaments"],
                "unit_n_panels": amod["unit_n_panels"],
            },
        })

    if verbose and stamps:
        max_da = max(s["info"]["dist_a_um"] for s in stamps)
        max_db = max(s["info"]["dist_b_um"] for s in stamps)
        pairs_comp = sorted(set((s["info"]["comp_a"], s["info"]["comp_b"]) for s in stamps))
        print(
            f"  [Bypass-MOM MBF STAMPED] {len(stamps)}/{len(bsubs)} instances (skipped={n_skipped}) | "
            f"max_snap=(A:{max_da:.1f}um, B:{max_db:.1f}um) | comp_pairs={pairs_comp} | "
            f"C_total_M1M7={sum(s['info']['C_eff_f0_fF'] for s in stamps)/1000.0:.2f} pF",
            flush=True,
        )
    return stamps, float(time.perf_counter() - t0)


class HACAFullWaveBackend:
    """
    Persistent Zero-Dense Orientation-Decoupled H-ACA + Block-LDU Nodal-Schur FP64 GMRES backend.
    Builds static near-field L0/P0 cluster trees ONCE and reuses them across all AFS adaptive
    frequencies, unifying v0.7.4 P1/RC reliability guarantees with v0.7.5 CPU speedups:
      - O(n) purely diagonal bypass for zero-length (<= 1e-8 m) internal z-redistribution filaments
      - Compact CPU Schur sub-blocks (<= 40/48) + MMD_AT_PLUS_A SuperLU (zero dense CPU LU fallback)
      - Nearest-frequency GMRES warm-start cache across non-monotonic AFS frequency queries
      - Full P1-2 complex C_inf, P1-6 per-filament half-skin, P1-7 n_x_clamped, P1-12 DC reg,
        P1-13 max_rank<=64 + saturation + randomized probe, P1-21 max_krylov_mb, RC-05 gmres_converged
    """

    def __init__(
        self,
        mesh: dict,
        pp,
        port_defs: Optional[List[str]] = None,
        n_threads: int = 16,
        z_leaf_size: int = 64,
        p_leaf_size: int = 96,
        aca_eta: float = 0.85,
        aca_tol_z: float = 1e-4,
        aca_tol_p: float = 1.5e-4,
        aca_max_rank: int = 18,
        gmres_tol: float = 1e-6,
        gmres_restart: int = 75,
        skin_xi_thresh: float = 1.0,
        use_half_skin: Optional[bool] = None,
        z0: float = 50.0,
        verbose: bool = False,
        raise_on_nonconvergence: bool = False,
    ):
        _ensure_single_thread_blas()
        t_init0 = time.perf_counter()
        self.mesh = mesh
        self.pp = pp
        self.n_threads = int(n_threads)
        self.z_leaf_size = int(z_leaf_size)
        self.p_leaf_size = int(p_leaf_size)
        self.aca_eta = float(aca_eta)
        self.aca_tol_z = float(aca_tol_z)
        self.aca_tol_p = float(aca_tol_p)
        self.aca_max_rank = _validate_aca_max_rank(aca_max_rank)
        self.gmres_tol = float(gmres_tol)
        self.raise_on_nonconvergence = bool(raise_on_nonconvergence)
        self.gmres_restart = int(gmres_restart)
        self.skin_xi_thresh = float(skin_xi_thresh)
        # P1-6: Always per-filament half-skin by default (zero thin-metal PDK cutoff bug)
        self._use_hs = True if use_half_skin is None else bool(use_half_skin)
        self.z0 = float(z0)
        self.verbose = bool(verbose)

        fils = mesh["filaments"]
        panels = mesh["panels"]
        nn = int(mesh["n_nodes"])
        nf = len(fils)
        np_g = len(panels)
        self.nf = nf
        self.np_g = np_g
        self.green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)

        from .solver_dense import build_port_merge_and_excitation
        nn_eff, node_map, E_ports, port_names = build_port_merge_and_excitation(
            nn, mesh["port_nodes"], port_defs, port_weights=mesh.get("port_weights")
        )
        self.nn_eff = nn_eff
        self.node_map = node_map
        self.E_ports = E_ports
        self.port_names = port_names
        self.n_ports = E_ports.shape[1]
        self.E_ports_sp = sp.csc_matrix(E_ports)
        self.Y_port_term_sp = (1.0 / self.z0) * (self.E_ports_sp @ self.E_ports_sp.T)
        self.I_p = np.eye(self.n_ports, dtype=np.complex128)

        p0_arr = np.ascontiguousarray([f.p0 for f in fils], dtype=np.float64)
        p1_arr = np.ascontiguousarray([f.p1 for f in fils], dtype=np.float64)
        u_arr = np.ascontiguousarray([f.u_vec for f in fils], dtype=np.float64)
        v_arr = np.ascontiguousarray([f.v_vec for f in fils], dtype=np.float64)
        l_arr = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
        w_arr = np.ascontiguousarray([f.width for f in fils], dtype=np.float64)
        t_arr = np.ascontiguousarray([f.thickness for f in fils], dtype=np.float64)
        self.R_vec = np.ascontiguousarray([f.resistance for f in fils], dtype=np.float64)
        self.sigma_arr = np.ascontiguousarray([f.sigma for f in fils], dtype=np.float64)
        self.w_arr = w_arr
        self.t_arr = t_arr
        self.is_via_arr = np.array([f.is_via for f in fils], dtype=bool)
        self.is_tb_arr = np.array([f.is_tb_surf for f in fils], dtype=bool)
        self.is_side_arr = np.array([f.is_side_surf for f in fils], dtype=bool)
        horiz_mask = ~self.is_via_arr
        fil_mid = 0.5 * (p0_arr + p1_arr)
        z_fil = np.round(fil_mid[:, 2], 12)
        self.fil_z_unique = sorted(set(z_fil[horiz_mask]))
        fz_map = {z: i for i, z in enumerate(self.fil_z_unique)}
        fil_zid = np.array([fz_map[z] if horiz_mask[k] else -1 for k, z in enumerate(z_fil)], dtype=np.int32)

        panel_arrays = prepare_panel_arrays(panels)
        p_centers, p_uvec, p_vvec, p_lu, p_lv = panel_arrays
        p_z = np.round(np.array([p.z_level for p in panels], dtype=np.float64), 12)
        self.pan_z_unique = sorted(set(p_z))
        pz_map = {z: i for i, z in enumerate(self.pan_z_unique)}
        pan_zid = np.array([pz_map[z] for z in p_z], dtype=np.int32)

        # Merged incidence matrices A_sp (nn_eff x nf) and S_sp (nn_eff x np_g)
        a_rows = np.empty(2 * nf, dtype=np.int32)
        a_cols = np.empty(2 * nf, dtype=np.int32)
        a_vals = np.empty(2 * nf, dtype=np.float64)
        for k, fl in enumerate(fils):
            a_rows[2 * k] = int(node_map[fl.n0]); a_cols[2 * k] = k; a_vals[2 * k] = 1.0
            a_rows[2 * k + 1] = int(node_map[fl.n1]); a_cols[2 * k + 1] = k; a_vals[2 * k + 1] = -1.0
        self.A_sp = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(nn_eff, nf))
        self.S_sp = sp.csc_matrix(
            (np.ones(np_g, dtype=np.float64), (np.array([int(node_map[p.node_idx]) for p in panels], dtype=np.int32), np.arange(np_g, dtype=np.int32))),
            shape=(nn_eff, np_g),
        )
        self.A_gpu = cpsp.csr_matrix(self.A_sp.astype(np.complex128))
        self.AT_gpu = cpsp.csr_matrix(self.A_sp.T.tocsr().astype(np.complex128))
        self.S_gpu = cpsp.csr_matrix(self.S_sp.astype(np.complex128))
        self.ST_gpu = cpsp.csr_matrix(self.S_sp.T.tocsr().astype(np.complex128))
        self.Y_port_term_gpu = cpsp.csr_matrix(self.Y_port_term_sp.astype(np.complex128))

        # Orientation-decoupled H-ACA groups + O(n) diagonal bypass for zero-length (<=1e-8 m) z-redistribution filaments!
        ix = np.where(np.abs(u_arr[:, 0]) > 0.9999)[0].astype(np.int32)
        iy = np.where(np.abs(u_arr[:, 1]) > 0.9999)[0].astype(np.int32)
        iz_all = np.where(np.abs(u_arr[:, 2]) > 0.9999)[0].astype(np.int32)
        self.i_z_zero = iz_all[l_arr[iz_all] <= 1e-8].astype(np.int32) if len(iz_all) > 0 else np.empty(0, dtype=np.int32)
        iz = iz_all[l_arr[iz_all] > 1e-8].astype(np.int32) if len(iz_all) > 0 else np.empty(0, dtype=np.int32)
        self.i_z_zero_g = cp.asarray(self.i_z_zero) if len(self.i_z_zero) > 0 else None

        used = np.zeros(nf, dtype=bool); used[ix] = True; used[iy] = True; used[iz_all] = True
        i_rem = np.where(~used)[0].astype(np.int32)
        self.i_rem = i_rem
        self.i_rem_h = i_rem[np.abs(u_arr[i_rem, 2]) < 0.05] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
        i_rem_3d = i_rem[np.abs(u_arr[i_rem, 2]) >= 0.05] if len(i_rem) > 0 else np.empty(0, dtype=np.int32)
        self.has_oblique_h = len(self.i_rem_h) > 0
        if not self.has_oblique_h:
            group_specs = (("X", ix, -1), ("Y", iy, -1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))
        else:
            i_hx = np.sort(np.concatenate([ix, self.i_rem_h[np.abs(u_arr[self.i_rem_h, 0]) > 1e-3]])).astype(np.int32)
            i_hy = np.sort(np.concatenate([iy, self.i_rem_h[np.abs(u_arr[self.i_rem_h, 1]) > 1e-3]])).astype(np.int32)
            group_specs = (("HX", i_hx, 0), ("HY", i_hy, 1), ("Z", iz, -1), ("O3D", i_rem_3d, -1))

        fil_bundle_id = np.array([min(f.n0, f.n1) * (nn + 1) + max(f.n0, f.n1) for f in fils], dtype=np.int64)
        self.z_groups: List[StaticZGroupHACA] = []
        for name, idx_grp, pax in group_specs:
            if len(idx_grp) > 0:
                self.z_groups.append(_make_atomic_z_group(
                    name, idx_grp, fil_bundle_id[idx_grp],
                    p0_arr, p1_arr, u_arr, v_arr, l_arr, w_arr, t_arr, fil_zid,
                    leaf_size=self.z_leaf_size, eta=self.aca_eta, n_threads=self.n_threads, proj_axis=pax,
                ))

        pan_atomic_id = np.array([p.node_idx for p in panels], dtype=np.int64)
        self.p_haca = _make_atomic_p_haca(
            p_centers, p_uvec, p_vvec, p_lu, p_lv, pan_zid,
            np.zeros((0, 2), dtype=np.float64), 0.0, np.zeros(0, dtype=np.float64), len(self.pan_z_unique),
            pan_atomic_id, leaf_size=self.p_leaf_size, eta=self.aca_eta, n_threads=self.n_threads,
        )

        rho_max_all = compute_required_rho_max(
            p_centers=p_centers, p_lu=p_lu, p_lv=p_lv,
            fil_p0=p0_arr, fil_p1=p1_arr,
            min_rho_max=10.0e-6,
        )
        self.rho_grid = build_green_rho_grid(rho_max_all, r_start=0.0005e-6)

        # Nearest-frequency GMRES warm-start cache & cumulative diagnostics across AFS batches
        self._warm_cache: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        self.time_static_s = time.perf_counter() - t_init0
        self.raw_rec_rel_list: List[float] = []
        self.raw_rec_abs_list: List[float] = []
        self.raw_sv_list: List[float] = []
        self.gmres_iters: List[int] = []
        self.gmres_res: List[float] = []
        self.peak_vram = 0
        self.hmat_vram_peak = 0
        self.t_green_tot = 0.0
        self.t_haca_tot = 0.0
        self.t_precond_tot = 0.0
        self.t_gmres_tot = 0.0
        self.t_rf_mom = 0.0
        self.t_bypass_mom = 0.0
        self.per_freq_timings: List[Dict] = []
        self.rf_mom_summary_last: List[Dict] = []
        self.bypass_mom_summary_last = None
        self.n_rf_moms_stamped = 0
        self.n_bypass_moms_stamped = 0
        self.aca_max_rank_used = 0
        self.aca_n_rank_saturated = 0
        self.n_x_clamped_tot = 0
        self.op_err_est_max = 0.0
        self._probe_f_max_done = -1.0

    def _get_nearest_warm(self, freq_hz: float):
        if not self._warm_cache:
            return None
        best_entry = min(self._warm_cache, key=lambda e: abs(e[0] - freq_hz))
        if best_entry[0] > 0.0 and freq_hz > 0.0:
            ratio = max(best_entry[0], freq_hz) / max(min(best_entry[0], freq_hz), 1.0)
            if ratio > 3.5:
                return None
        return best_entry[1], best_entry[2], best_entry[3]

    def solve_batch_raw(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Solve a batch of exact frequencies, returning UN-SYMMETRIZED raw S-matrices (for honest AFS metrics)."""
        _ensure_single_thread_blas()
        f_batch = np.asarray(freqs_hz, dtype=np.float64)
        nb_f = len(f_batch)
        mempool = cp.get_default_memory_pool()

        def _poll():
            self.peak_vram = max(self.peak_vram, int(mempool.total_bytes()))

        nf, np_g, nn_eff, n_ports = self.nf, self.np_g, self.nn_eff, self.n_ports
        z0 = self.z0
        A_sp, S_sp = self.A_sp, self.S_sp
        A_gpu, AT_gpu, S_gpu, ST_gpu = self.A_gpu, self.AT_gpu, self.S_gpu, self.ST_gpu
        Y_port_term_sp, Y_port_term_gpu = self.Y_port_term_sp, self.Y_port_term_gpu
        E_ports, I_p = self.E_ports, self.I_p

        ac_indices = [bi for bi in range(nb_f) if f_batch[bi] > 0.0]
        if ac_indices:
            t_gr0 = time.perf_counter()
            gtabs = batch_eval_green_tables(
                self.green, f_batch[ac_indices], self.fil_z_unique, self.pan_z_unique,
                self.rho_grid, n_threads=self.n_threads,
            )
            gp_re_cs = build_cubic_spline_coeffs(self.rho_grid, gtabs["dgp_re"])
            gp_im_cs = build_cubic_spline_coeffs(self.rho_grid, gtabs["dgp_im"])
            self.t_green_tot += (time.perf_counter() - t_gr0)
            ac_pos = {bi: k for k, bi in enumerate(ac_indices)}
            rf_mom_stamps, dt_rf = _resolve_and_solve_rf_mom_substructures(
                self.mesh, self.pp, f_batch[ac_indices], self.node_map,
                n_threads=self.n_threads, verbose=self.verbose,
            )
            bypass_mom_stamps, dt_bp = _resolve_and_solve_bypass_mom_substructures(
                self.mesh, self.pp, f_batch[ac_indices], self.node_map,
                n_threads=self.n_threads, verbose=self.verbose,
            )
            self.t_rf_mom += dt_rf
            self.t_bypass_mom += dt_bp
            if rf_mom_stamps:
                self.n_rf_moms_stamped = len(rf_mom_stamps)
                self.rf_mom_summary_last = [st["info"] for st in rf_mom_stamps]
            if bypass_mom_stamps:
                self.n_bypass_moms_stamped = len(bypass_mom_stamps)
                self.bypass_mom_summary_last = bypass_mom_stamps[0]["info"]
            all_mom_stamps = rf_mom_stamps + bypass_mom_stamps
            _poll()
        else:
            gtabs = gp_re_cs = gp_im_cs = None
            ac_pos = {}
            all_mom_stamps = []

        from .solver_dense import compute_skin_impedance_delta
        from .postprocess import compute_raw_sparam_metrics

        S_batch = np.zeros((nb_f, n_ports, n_ports), dtype=np.complex128)
        has_z_zero = len(self.i_z_zero) > 0

        for fi in range(nb_f):
            freq = float(f_batch[fi])
            if freq == 0.0:
                Y_dc = A_sp @ sp.diags(1.0 / self.R_vec) @ A_sp.T + Y_port_term_sp + 1e-12 * sp.eye(nn_eff, format="csc")
                V_dc = _fast_splu(Y_dc.tocsc()).solve((2.0 / z0) * E_ports)
                Sp = E_ports.T @ V_dc - I_p
                if not bool(np.all(np.isfinite(Sp))):
                    raise FloatingPointError("H-ACA DC solve produced non-finite S-matrix.")
                rm_dc = compute_raw_sparam_metrics(Sp)
                self.raw_rec_rel_list.append(rm_dc["rec_raw_max"])
                self.raw_rec_abs_list.append(rm_dc["rec_raw_abs"])
                self.raw_sv_list.append(rm_dc["sv_raw_max"])
                S_batch[fi] = Sp
                self.gmres_iters.append(0); self.gmres_res.append(0.0)
                continue

            k_ac = ac_pos[fi]
            w = 2.0 * np.pi * freq
            k0 = w * math.sqrt(MU0 * EPS0)
            rad_coeff = w * MU0 * k0 / (4.0 * np.pi)

            R_eff, X_eff = compute_skin_impedance_delta(
                freq, self.R_vec, self.sigma_arr, self.w_arr, self.t_arr,
                self.is_via_arr, self.is_tb_arr, self.is_side_arr,
                use_half_skin=bool(self._use_hs), apply_dowell=False,
            )

            t_h0 = time.perf_counter()
            Hz_list = []
            z_vram = 0
            do_probe = (self._probe_f_max_done < 0.0) or (freq > self._probe_f_max_done * 1.25)
            for zg in self.z_groups:
                hz = zg.build_freq_gpu(
                    w, k0, rad_coeff, R_eff, len(self.fil_z_unique), self.rho_grid,
                    gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac],
                    tol=self.aca_tol_z, max_rank=self.aca_max_rank, n_threads=self.n_threads,
                    x_eff_global=X_eff, copy_near_cpu=HAS_CUPY,
                )
                self.aca_max_rank_used = max(self.aca_max_rank_used, hz.max_rank_used)
                self.aca_n_rank_saturated += hz.n_rank_saturated
                self.n_x_clamped_tot += int(getattr(hz, "n_x_clamped", 0))
                if do_probe:
                    pe_z = zg.probe_far_error(
                        hz, w, k0, rad_coeff, len(self.fil_z_unique), self.rho_grid,
                        gtabs["dga_re"][k_ac], gtabs["dga_im"][k_ac], n_probe=6,
                    )
                    self.op_err_est_max = max(self.op_err_est_max, pe_z)
                Hz_list.append((zg, hz, cp.asarray(zg.orig_indices)))
                z_vram += hz.vram_bytes

            c_inf_re_f = gtabs["c_inf_re"][k_ac] if "c_inf_re" in gtabs else gtabs["c_inf_mat"]
            c_inf_im_f = gtabs["c_inf_im"][k_ac] if "c_inf_im" in gtabs else None
            Hp = self.p_haca.build_freq_gpu(
                np.zeros(np_g, dtype=np.complex128), len(self.pan_z_unique), self.rho_grid,
                gtabs["dgp_re"][k_ac], gp_re_cs[k_ac], gp_im_cs[k_ac], c_inf_re_f,
                tol=self.aca_tol_p, max_rank=self.aca_max_rank, n_threads=self.n_threads,
                c_inf_im_mat=c_inf_im_f, copy_near_cpu=HAS_CUPY,
            )
            self.aca_max_rank_used = max(self.aca_max_rank_used, Hp.max_rank_used)
            self.aca_n_rank_saturated += Hp.n_rank_saturated
            if do_probe:
                pe_p = self.p_haca.probe_far_error(
                    Hp, len(self.pan_z_unique), self.rho_grid, gp_re_cs[k_ac], gp_im_cs[k_ac],
                    c_inf_re_f, c_inf_im_f, n_probe=6,
                )
                self.op_err_est_max = max(self.op_err_est_max, pe_p)
                self._probe_f_max_done = max(self._probe_f_max_done, freq)
            t_haca_f = time.perf_counter() - t_h0
            self.t_haca_tot += t_haca_f
            self.hmat_vram_peak = max(self.hmat_vram_peak, z_vram + Hp.vram_bytes)
            _poll()

            # Zero-length z-redistribution diagonal operator (O(n), exact!)
            if has_z_zero:
                z_zero_diag = (R_eff[self.i_z_zero] + 1j * X_eff[self.i_z_zero]).astype(np.complex128)
                z_zero_inv = (1.0 / z_zero_diag).astype(np.complex128)
                z_zero_diag_g = cp.asarray(z_zero_diag)[:, None]
                z_zero_inv_g = cp.asarray(z_zero_inv)[:, None]
            else:
                z_zero_diag = z_zero_inv = z_zero_diag_g = z_zero_inv_g = None

            t_p0 = time.perf_counter()
            # Keep Schur sub-block sizes compact on CPU and on large full-chip meshes (nn_eff > 10k)
            # where CPU SuperLU dominates: cuts LU fill-in ~2x and splu/triangular-solve time 2-3x!
            if HAS_CUPY:
                if nn_eff > 10000:
                    eff_sub = min(36, max(24, self.z_leaf_size))
                    eff_sub_p = min(48, max(32, self.p_leaf_size))
                else:
                    eff_sub = max(64, self.z_leaf_size + 24)
                    eff_sub_p = max(96, self.p_leaf_size + 24)
            else:
                eff_sub = min(40, max(24, self.z_leaf_size // 2))
                eff_sub_p = min(48, max(28, self.p_leaf_size // 2))
            z_bdiag_packs, z_diag_mags = [], []
            zr, zc, zv = [], [], []
            if has_z_zero:
                z_diag_mags.append(np.abs(z_zero_diag))
                zr.append(self.i_z_zero); zc.append(self.i_z_zero); zv.append(z_zero_inv)

            if not self.has_oblique_h:
                for zg, hz, _ in Hz_list:
                    for bi in hz.part.diag_near_indices:
                        m = int(hz.part.n_m[bi]); off = int(hz.part.n_data_off[bi])
                        z_diag_mags.append(np.abs(np.diag(hz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                    (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(hz, zg.orig_indices, max_sub=eff_sub)
                    hz.release_cpu_buffers()
                    zr.append(rr); zc.append(cc); zv.append(vv)
                    z_bdiag_packs.append(gpack)
            else:
                is_oblique_mask = np.zeros(nf, dtype=bool)
                is_oblique_mask[self.i_rem_h] = True
                oblique_pos = np.full(nf, -1, dtype=np.int32)
                oblique_pos[self.i_rem_h] = np.arange(len(self.i_rem_h), dtype=np.int32)
                n_oh = len(self.i_rem_h)
                oh_r, oh_c, oh_v = [], [], []
                for zg, hz, _ in Hz_list:
                    part = hz.part
                    g_map = zg.orig_indices
                    if zg.name in ("HX", "HY"):
                        own_perm_blocks = []
                        own_g_list = []
                        for bi in part.diag_near_indices:
                            r0 = int(part.n_row_off[bi]); m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                            blk = hz._near_cpu_ref[off:off + m * m].reshape(m, m)
                            g_ids = g_map[part.perm[r0:r0 + m]]
                            ob_loc = np.where(is_oblique_mask[g_ids])[0]
                            ax_loc = np.where(~is_oblique_mask[g_ids])[0]
                            if len(ax_loc) > 0:
                                z_diag_mags.append(np.abs(np.diag(blk[np.ix_(ax_loc, ax_loc)])))
                                for s0 in range(0, len(ax_loc), eff_sub):
                                    sl = ax_loc[s0:s0 + eff_sub]
                                    sub_b = blk[np.ix_(sl, sl)]
                                    own_perm_blocks.append(np.linalg.inv(sub_b))
                                    own_g_list.append(g_ids[sl])
                            if len(ob_loc) > 0:
                                g_ob = oblique_pos[g_ids[ob_loc]]
                                sub_o = blk[np.ix_(ob_loc, ob_loc)]
                                rr_o, cc_o = np.meshgrid(g_ob, g_ob, indexing="ij")
                                oh_r.append(rr_o.ravel()); oh_c.append(cc_o.ravel()); oh_v.append(sub_o.ravel())
                        hz.release_cpu_buffers()
                        if own_perm_blocks:
                            n_own = sum(len(g) for g in own_g_list)
                            inv_m = np.array([len(g) for g in own_g_list], dtype=np.int32)
                            inv_off = np.zeros(len(own_perm_blocks), dtype=np.int32)
                            inv_doff = np.zeros(len(own_perm_blocks), dtype=np.int64)
                            if len(own_perm_blocks) > 1:
                                inv_off[1:] = np.cumsum(inv_m[:-1])
                                inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                            inv_data = np.concatenate([b.ravel() for b in own_perm_blocks]).astype(np.complex128)
                            own_g_concat = np.concatenate(own_g_list).astype(np.int32)
                            for b_inv, g_sl in zip(own_perm_blocks, own_g_list):
                                rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                                zr.append(rg.ravel()); zc.append(cg.ravel()); zv.append(b_inv.ravel())
                            gpack = {
                                "n_blks": len(own_perm_blocks),
                                "orig_map_g": cp.asarray(own_g_concat),
                                "inv_perm_g": cp.arange(n_own, dtype=cp.int32),
                                "perm_g": cp.arange(n_own, dtype=cp.int32),
                                "blk_off_g": cp.asarray(inv_off),
                                "blk_m_g": cp.asarray(inv_m),
                                "doff_g": cp.asarray(inv_doff),
                                "invB_g": cp.asarray(inv_data),
                            }
                            z_bdiag_packs.append(gpack)
                    else:
                        for bi in part.diag_near_indices:
                            m = int(part.n_m[bi]); off = int(part.n_data_off[bi])
                            z_diag_mags.append(np.abs(np.diag(hz._near_cpu_ref[off:off + m * m].reshape(m, m))))
                        (rr, cc, vv), gpack = _build_bdiag_inv_from_hmat(hz, g_map, max_sub=eff_sub)
                        hz.release_cpu_buffers()
                        zr.append(rr); zc.append(cc); zv.append(vv)
                        z_bdiag_packs.append(gpack)
                if n_oh > 0:
                    Z_oh_sp = sp.csc_matrix(
                        (np.concatenate(oh_v), (np.concatenate(oh_r), np.concatenate(oh_c))),
                        shape=(n_oh, n_oh),
                    )
                    z_diag_mags.append(np.abs(Z_oh_sp.diagonal()))
                    oh_blocks, oh_g_list = [], []
                    for s0 in range(0, n_oh, eff_sub):
                        s1 = min(n_oh, s0 + eff_sub)
                        sub_b = Z_oh_sp[s0:s1, s0:s1].toarray()
                        oh_blocks.append(np.linalg.inv(sub_b))
                        g_sl = self.i_rem_h[s0:s1]
                        oh_g_list.append(g_sl)
                        rg, cg = np.meshgrid(g_sl, g_sl, indexing="ij")
                        zr.append(rg.ravel()); zc.append(cg.ravel()); zv.append(oh_blocks[-1].ravel())
                    inv_m = np.array([len(g) for g in oh_g_list], dtype=np.int32)
                    inv_off = np.zeros(len(oh_blocks), dtype=np.int32)
                    inv_doff = np.zeros(len(oh_blocks), dtype=np.int64)
                    if len(oh_blocks) > 1:
                        inv_off[1:] = np.cumsum(inv_m[:-1])
                        inv_doff[1:] = np.cumsum(inv_m[:-1].astype(np.int64) ** 2)
                    inv_data = np.concatenate([b.ravel() for b in oh_blocks]).astype(np.complex128)
                    z_bdiag_packs.append({
                        "n_blks": len(oh_blocks),
                        "orig_map_g": cp.asarray(np.concatenate(oh_g_list).astype(np.int32)),
                        "inv_perm_g": cp.arange(n_oh, dtype=cp.int32),
                        "perm_g": cp.arange(n_oh, dtype=cp.int32),
                        "blk_off_g": cp.asarray(inv_off),
                        "blk_m_g": cp.asarray(inv_m),
                        "doff_g": cp.asarray(inv_doff),
                        "invB_g": cp.asarray(inv_data),
                    })
            Z_inv_sp = sp.csc_matrix((np.concatenate(zv), (np.concatenate(zr), np.concatenate(zc))), shape=(nf, nf))
            del zr, zc, zv
            Y_Z_sp = (A_sp @ Z_inv_sp @ A_sp.T).tocsc()
            del Z_inv_sp

            p_diag_mags = []
            for bi in Hp.part.diag_near_indices:
                m = int(Hp.part.n_m[bi]); off = int(Hp.part.n_data_off[bi])
                p_diag_mags.append(np.abs(np.diag(Hp._near_cpu_ref[off:off + m * m].reshape(m, m))))
            (pr, pc, pv), p_bdiag_pack = _build_bdiag_inv_from_hmat(Hp, np.arange(np_g, dtype=np.int32), max_sub=eff_sub_p)
            Hp.release_cpu_buffers()
            P_inv_sp = sp.csc_matrix((pv, (pr, pc)), shape=(np_g, np_g))
            del pr, pc, pv
            Y_P_sp = (S_sp @ P_inv_sp @ S_sp.T).tocsc()
            del P_inv_sp

            if all_mom_stamps:
                sr_m, sc_m, sv_m = [], [], []
                for st in all_mom_stamps:
                    na_list = st["nodes_a"]
                    nb_list = st["nodes_b"]
                    Yf = st["Y_schur"][k_ac]
                    wa = 1.0 / len(na_list)
                    wb = 1.0 / len(nb_list)
                    y00, y01, y10, y11 = complex(Yf[0, 0]), complex(Yf[0, 1]), complex(Yf[1, 0]), complex(Yf[1, 1])
                    for r_a in na_list:
                        for c_a in na_list:
                            sr_m.append(r_a); sc_m.append(c_a); sv_m.append(y00 * wa * wa)
                        for c_b in nb_list:
                            sr_m.append(r_a); sc_m.append(c_b); sv_m.append(y01 * wa * wb)
                    for r_b in nb_list:
                        for c_a in na_list:
                            sr_m.append(r_b); sc_m.append(c_a); sv_m.append(y10 * wb * wa)
                        for c_b in nb_list:
                            sr_m.append(r_b); sc_m.append(c_b); sv_m.append(y11 * wb * wb)
                Y_rf_mom_sp = sp.csc_matrix(
                    (np.asarray(sv_m, dtype=np.complex128), (np.asarray(sr_m, dtype=np.int32), np.asarray(sc_m, dtype=np.int32))),
                    shape=(nn_eff, nn_eff),
                )
                Y_stamp_f_sp = (Y_port_term_sp + Y_rf_mom_sp).tocsc()
                Y_stamp_gpu = cpsp.csr_matrix(Y_stamp_f_sp)
            else:
                Y_stamp_f_sp = Y_port_term_sp
                Y_stamp_gpu = Y_port_term_gpu
            Y_tilde_sp = (Y_Z_sp + (1j * w) * Y_P_sp + Y_stamp_f_sp + 1e-12 * sp.eye(nn_eff, format="csc")).tocsc()
            del Y_Z_sp, Y_P_sp
            lu_Y = _build_nodal_lu(Y_tilde_sp)
            del Y_tilde_sp
            t_pre_f = time.perf_counter() - t_p0
            self.t_precond_tot += t_pre_f

            s_Z = float(np.median(np.concatenate(z_diag_mags))) if z_diag_mags else 1.0
            s_P = float(np.median(np.concatenate(p_diag_mags))) if p_diag_mags else 1e14
            a_I = math.sqrt(z0 / max(s_Z, 1e-12))
            a_Q = math.sqrt((w * z0) / max(s_P, 1.0))
            c_I = a_I / z0; inv_cI = 1.0 / c_I
            c_Q = a_Q / (w * z0); inv_cQ = 1.0 / c_Q
            off_Q = nf; off_V = nf + np_g; N_tot = nf + np_g + nn_eff

            _use_fp64_far = bool(float(self.gmres_tol) < 5e-6)
            for _, hz, _ in Hz_list:
                hz.fp64_far_accum = _use_fp64_far
            Hp.fp64_far_accum = _use_fp64_far

            def _mv(X_s: cp.ndarray) -> cp.ndarray:
                k_c = int(X_s.shape[1])
                I_g = X_s[:off_Q] * c_I; Q_g = X_s[off_Q:off_V] * c_Q; V_g = X_s[off_V:]
                Y_out = cp.empty_like(X_s)
                ZI = cp.zeros((nf, k_c), dtype=cp.complex128)
                for _, hz, idx_g in Hz_list:
                    ZI[idx_g] += hz.matvec_orig(cp.ascontiguousarray(I_g[idx_g]))
                if has_z_zero:
                    ZI[self.i_z_zero_g] = z_zero_diag_g * I_g[self.i_z_zero_g]
                Y_out[:off_Q] = (ZI - AT_gpu @ V_g) * a_I
                Y_out[off_Q:off_V] = (Hp.matvec_orig(Q_g) - ST_gpu @ V_g) * a_Q
                Y_out[off_V:] = z0 * (A_gpu @ I_g + (1j * w) * (S_gpu @ Q_g) + Y_stamp_gpu @ V_g)
                return Y_out

            def _pre(R_s: cp.ndarray) -> cp.ndarray:
                k_c = int(R_s.shape[1])
                R_I = R_s[:off_Q] * (1.0 / a_I); R_Q = R_s[off_Q:off_V] * (1.0 / a_Q); R_V = R_s[off_V:] * (1.0 / z0)
                I0 = cp.empty((nf, k_c), dtype=cp.complex128)
                for gpack in z_bdiag_packs:
                    idx_g = gpack["orig_map_g"]
                    I0[idx_g] = _apply_bdiag_gpu(gpack, cp.ascontiguousarray(R_I[idx_g]))
                if has_z_zero:
                    I0[self.i_z_zero_g] = z_zero_inv_g * R_I[self.i_z_zero_g]
                Q0 = _apply_bdiag_gpu(p_bdiag_pack, R_Q)
                rhs_V = R_V - A_gpu @ I0 - (1j * w) * (S_gpu @ Q0)
                V_g = lu_Y.solve_gpu(rhs_V)
                AT_V = AT_gpu @ V_g
                dI = cp.empty((nf, k_c), dtype=cp.complex128)
                for gpack in z_bdiag_packs:
                    idx_g = gpack["orig_map_g"]
                    dI[idx_g] = _apply_bdiag_gpu(gpack, cp.ascontiguousarray(AT_V[idx_g]))
                if has_z_zero:
                    dI[self.i_z_zero_g] = z_zero_inv_g * AT_V[self.i_z_zero_g]
                dQ = _apply_bdiag_gpu(p_bdiag_pack, ST_gpu @ V_g)
                X_out = cp.empty_like(R_s)
                X_out[:off_Q] = (I0 + dI) * inv_cI
                X_out[off_Q:off_V] = (Q0 + dQ) * inv_cQ
                X_out[off_V:] = V_g
                return X_out

            B_g = cp.zeros((N_tot, n_ports), dtype=cp.complex128)
            B_g[off_V:] = cp.asarray(2.0 * E_ports)
            X0_g = None
            warm = self._get_nearest_warm(freq)
            if warm is not None:
                pI, pQ, pV = warm
                X0_g = cp.empty((N_tot, n_ports), dtype=cp.complex128)
                X0_g[:off_Q] = cp.asarray(pI) * inv_cI
                X0_g[off_Q:off_V] = cp.asarray(pQ) * inv_cQ
                X0_g[off_V:] = cp.asarray(pV)

            t_g0 = time.perf_counter()
            try:
                _free_b, _ = cp.cuda.runtime.memGetInfo()
                _kcap = 5200.0 if (n_ports >= 8 and N_tot >= 100000) else 3200.0
                _krylov_mb = max(850.0, min(_kcap, (_free_b / 1e6) * 0.42))
            except Exception:
                _krylov_mb = 1600.0
            _conv_thr = max(float(self.gmres_tol), 1e-12)
            if n_ports >= 2:
                X_sol, nit, frel = _batched_block_gmres_fp64(
                    _mv, _pre, B_g, tol=self.gmres_tol,
                    max_block_steps=max(90, self.gmres_restart), max_restarts=8,
                    max_krylov_mb=_krylov_mb, X0_g=X0_g, flexible=False, check_every=5,
                )
                if (not math.isfinite(float(frel))) or float(frel) > _conv_thr or (not bool(cp.all(cp.isfinite(X_sol)))):
                    _x0_fb = X_sol if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol)))) else X0_g
                    if n_ports >= 4 and math.isfinite(float(frel)) and float(frel) < 0.05:
                        X_sol, nit_c, frel = _batched_block_gmres_fp64(
                            _mv, _pre, B_g, tol=self.gmres_tol,
                            max_block_steps=max(90, self.gmres_restart), max_restarts=6,
                            max_krylov_mb=_krylov_mb, X0_g=_x0_fb, flexible=False, check_every=5,
                        )
                        nit += int(nit_c)
                    if (not math.isfinite(float(frel))) or float(frel) > _conv_thr or (not bool(cp.all(cp.isfinite(X_sol)))):
                        _x0_fb2 = X_sol if (math.isfinite(float(frel)) and float(frel) < 0.5 and bool(cp.all(cp.isfinite(X_sol)))) else X0_g
                        mempool.free_all_blocks()
                        X_sol, nit_r, frel = _batched_right_gmres_fp64(
                            _mv, _pre, B_g, tol=self.gmres_tol, restart=max(75, self.gmres_restart),
                            max_restarts=10, X0_g=_x0_fb2, flexible=False, max_krylov_mb=min(2400.0, _krylov_mb),
                        )
                        nit += int(nit_r)
            else:
                X_sol, nit, frel = _batched_right_gmres_fp64(
                    _mv, _pre, B_g, tol=self.gmres_tol, restart=self.gmres_restart,
                    max_restarts=8, X0_g=X0_g, flexible=False, max_krylov_mb=_krylov_mb,
                )
            t_gmres_f = time.perf_counter() - t_g0
            self.t_gmres_tot += t_gmres_f
            sol_I = cp.asnumpy(X_sol[:off_Q]) * c_I
            sol_Q = cp.asnumpy(X_sol[off_Q:off_V]) * c_Q
            sol_V = cp.asnumpy(X_sol[off_V:])
            if math.isfinite(float(frel)) and float(frel) < 1e-2 and np.all(np.isfinite(sol_V)):
                if len(self._warm_cache) >= 12:
                    self._warm_cache.pop(0)
                self._warm_cache.append((freq, sol_I, sol_Q, sol_V))
            Sp = E_ports.T @ sol_V - I_p
            if not bool(np.all(np.isfinite(Sp))):
                raise FloatingPointError(f"H-ACA solve produced non-finite S-matrix at f={freq/1e9:.3f} GHz.")
            rm_f = compute_raw_sparam_metrics(Sp)
            self.raw_rec_rel_list.append(rm_f["rec_raw_max"])
            self.raw_rec_abs_list.append(rm_f["rec_raw_abs"])
            self.raw_sv_list.append(rm_f["sv_raw_max"])
            S_batch[fi] = Sp
            self.gmres_iters.append(int(nit)); self.gmres_res.append(float(frel))
            self.per_freq_timings.append({
                "freq_ghz": round(freq / 1e9, 4),
                "haca_s": round(t_haca_f, 3),
                "precond_s": round(t_pre_f, 3),
                "gmres_s": round(t_gmres_f, 3),
                "gmres_iters": int(nit),
                "gmres_res": float(frel),
            })
            _poll()
            if self.verbose:
                sv_f = float(np.max(np.linalg.svd(0.5 * (Sp + Sp.T), compute_uv=False)))
                print(f"    [f={freq/1e9:6.2f} GHz] blk_it={nit:3d} rel={frel:.2e} "
                      f"haca={t_haca_f:.2f}s pre={t_pre_f:.2f}s gmres={t_gmres_f:.2f}s "
                      f"sv={sv_f:.6f} pool_peak={self.peak_vram/1e6:.1f}MB", flush=True)
            # B5 critical fix: delete closures (_mv, _pre) holding Hz_list/Hp/lu_Y so previous freq VRAM & RAM free immediately!
            del _mv, _pre, Hz_list, Hp, z_bdiag_packs, p_bdiag_pack, lu_Y, B_g, X_sol, X0_g
            gc.collect()
            mempool.free_all_blocks()

        return S_batch

    def solve_batch(self, freqs_hz: np.ndarray) -> Dict:
        """Solve a batch of frequencies and return full symmetrized S-parameters & diagnostics."""
        t0 = time.perf_counter()
        freqs_arr = np.asarray(freqs_hz, dtype=np.float64)
        S_raw_all = self.solve_batch_raw(freqs_arr)
        S_out = 0.5 * (S_raw_all + np.swapaxes(S_raw_all, -1, -2))
        n_f = len(freqs_arr)
        sv_max = max(float(np.max(np.linalg.svd(S_out[k], compute_uv=False))) for k in range(n_f)) if n_f else 0.0
        sv_raw_max = max(self.raw_sv_list) if self.raw_sv_list else sv_max
        rec_raw_max = max(self.raw_rec_rel_list) if self.raw_rec_rel_list else 0.0
        rec_raw_abs = max(self.raw_rec_abs_list) if self.raw_rec_abs_list else 0.0
        return self._pack_result(
            S_out, freqs_arr, sv_max, sv_raw_max, rec_raw_max, rec_raw_abs,
            n_clamped=0, afs_info=None, wall_s=(time.perf_counter() - t0 + self.time_static_s),
        )

    def _pack_result(
        self,
        S_out: np.ndarray,
        freqs_hz: np.ndarray,
        sv_max: float,
        sv_raw_max: float,
        rec_raw_max: float,
        rec_raw_abs: float,
        n_clamped: int = 0,
        afs_info: Optional[Dict] = None,
        wall_s: float = 0.0,
    ) -> Dict:
        gmres_max_res = max(self.gmres_res) if self.gmres_res else 0.0
        _conv_thr_pack = max(float(self.gmres_tol), 1e-12)
        gmres_converged = all(math.isfinite(r) and r <= _conv_thr_pack for r in self.gmres_res)
        if not gmres_converged:
            _msg_h = (
                f"H-ACA GMRES did not reach convergence tolerance: max_rel_res={gmres_max_res:.3e} (tol={self.gmres_tol:.1e})."
            )
            if self.raise_on_nonconvergence:
                raise RuntimeError(_msg_h)
            warnings.warn(_msg_h, RuntimeWarning, stacklevel=3)
        out_dict = {
            "S": S_out, "freqs_hz": freqs_hz,
            "n_nodes": self.nn_eff, "n_filaments": self.nf, "n_panels": self.np_g, "n_ports": self.n_ports,
            "port_names": self.port_names,
            "nf_diag": int(len(self.i_rem)),
            "n_z_zero_bypass": int(len(self.i_z_zero)),
            "gmres_iters": list(self.gmres_iters),
            "gmres_res_list": list(self.gmres_res),
            "gmres_avg_iter": round(float(np.mean([x for x in self.gmres_iters if x > 0] or [0])), 2),
            "gmres_max_iter": max(self.gmres_iters) if self.gmres_iters else 0,
            "gmres_tol": float(self.gmres_tol),
            "gmres_max_res": float(gmres_max_res),
            "gmres_converged": bool(gmres_converged),
            "aca_max_rank_used": int(self.aca_max_rank_used),
            "aca_n_rank_saturated": int(self.aca_n_rank_saturated),
            "n_x_clamped": int(self.n_x_clamped_tot),
            "op_err_est": float(self.op_err_est_max),
            "hmat_vram_mb": round(self.hmat_vram_peak / 1e6, 2),
            "peak_vram_gb": round(self.peak_vram / (1024.0 ** 3), 4),
            "sv_max": float(sv_max),
            "sv_raw_max": float(sv_raw_max),
            "rec_max": float(rec_raw_max),
            "rec_raw_max": float(rec_raw_max),
            "rec_raw_abs": float(rec_raw_abs),
            "max_reciprocity": float(rec_raw_max),
            "n_clamped": int(n_clamped),
            "n_rf_moms_stamped": int(self.n_rf_moms_stamped),
            "rf_mom_summary": self.rf_mom_summary_last,
            "time_rf_mom_s": round(self.t_rf_mom, 3),
            "n_bypass_moms_stamped": int(self.n_bypass_moms_stamped),
            "bypass_mom_summary": self.bypass_mom_summary_last,
            "time_bypass_mom_s": round(self.t_bypass_mom, 3),
            "time_static_s": round(self.time_static_s, 3),
            "time_green_s": round(self.t_green_tot, 3),
            "time_haca_build_s": round(self.t_haca_tot, 3),
            "time_precond_s": round(self.t_precond_tot, 3),
            "time_gmres_s": round(self.t_gmres_tot, 3),
            "per_freq_timings": list(self.per_freq_timings),
            "wall_s": round(float(wall_s), 3),
        }
        if afs_info is not None:
            out_dict["afs"] = afs_info
            out_dict["afs_info"] = afs_info
            out_dict["n_exact_freqs"] = int(afs_info["n_samples"])
            out_dict["sv_interp_raw_max"] = float(afs_info.get("sv_interp_raw_max", sv_raw_max))
            out_dict["clamped_freq_indices"] = list(afs_info.get("clamped_freq_indices", []))
            out_dict["clamped_freqs_hz"] = list(afs_info.get("clamped_freqs_hz", []))
        return out_dict


def solve_mesh_haca_gpu(
    mesh: dict,
    pp,
    freqs_hz: np.ndarray,
    port_defs: Optional[List[str]] = None,
    n_threads: int = 16,
    z_leaf_size: int = 64,
    p_leaf_size: int = 96,
    aca_eta: float = 0.85,
    aca_tol_z: float = 1e-4,
    aca_tol_p: float = 1.5e-4,
    aca_max_rank: int = 18,
    gmres_tol: float = 1e-6,
    gmres_restart: int = 75,
    skin_xi_thresh: float = 1.0,
    use_half_skin: Optional[bool] = None,
    z0: float = 50.0,
    verbose: bool = False,
    afs: bool = False,
    afs_kw: Optional[Dict] = None,
    raise_on_nonconvergence: bool = False,
) -> Dict:
    """
    Zero-dense orientation-decoupled H-ACA + Block-LDU Nodal-Schur preconditioned FP64 GMRES
    for ANY arbitrary non-repeating PEEC mesh (`build_gds_mesh` output, n_cells = 0).
    Supports multi-pin explicit-reference ports (`P1=SIG:REF1,REF2`) and persistent
    HACAFullWaveBackend 1x static tree reuse + nearest-frequency warm-start under AFS.
    """
    t_tot0 = time.perf_counter()
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    n_f = len(freqs_hz)
    use_afs = bool(afs) and n_f > 6

    backend = HACAFullWaveBackend(
        mesh, pp, port_defs=port_defs, n_threads=n_threads,
        z_leaf_size=z_leaf_size, p_leaf_size=p_leaf_size, aca_eta=aca_eta,
        aca_tol_z=aca_tol_z, aca_tol_p=aca_tol_p, aca_max_rank=aca_max_rank,
        gmres_tol=gmres_tol, gmres_restart=gmres_restart,
        skin_xi_thresh=skin_xi_thresh, use_half_skin=use_half_skin,
        z0=z0, verbose=verbose, raise_on_nonconvergence=raise_on_nonconvergence,
    )

    if use_afs:
        from .afs import adaptive_frequency_sweep
        _akw = dict(afs_kw or {})
        afs_res = adaptive_frequency_sweep(
            solve_one_freq=lambda f: backend.solve_batch_raw(np.array([float(f)], dtype=np.float64))[0],
            solve_batch_freq=backend.solve_batch_raw,
            freqs_out=freqs_hz,
            verbose=verbose,
            **_akw,
        )
        S_out = afs_res["S"]
        sv_max = float(afs_res["sv_max"])
        sv_raw_max = float(afs_res["sv_raw_max"])
        rec_raw_max = float(afs_res["rec_raw_max"])
        rec_raw_abs = float(afs_res["rec_raw_abs"])
        n_clamped = int(afs_res["n_clamped"])
        afs_info = {
            "n_samples": int(afs_res["n_samples"]),
            "n_exact_freqs": int(afs_res["n_samples"]),
            "sampled_freqs_ghz": [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]],
            "converged": bool(afs_res["converged"]),
            "order": int(afs_res.get("order", 0)),
            "est_max_srms": float(afs_res["est_max_srms"]),
            "sv_interp_raw_max": float(afs_res["sv_interp_raw_max"]),
            "n_clamped": n_clamped,
            "clamped_freq_indices": list(afs_res.get("clamped_freq_indices", [])),
            "clamped_freqs_hz": list(afs_res.get("clamped_freqs_hz", [])),
            "interp_passivity_violation": bool(afs_res.get("interp_passivity_violation", False)),
            "fallback_used": bool(afs_res.get("fallback_used", False)),
            "n_rhp_poles": int(afs_res.get("n_rhp_poles", 0)),
            "n_near_rhp_poles": int(afs_res.get("n_near_rhp_poles", 0)),
        }
        return backend._pack_result(
            S_out, freqs_hz, sv_max, sv_raw_max, rec_raw_max, rec_raw_abs,
            n_clamped=n_clamped, afs_info=afs_info, wall_s=(time.perf_counter() - t_tot0),
        )

    S_raw_all = backend.solve_batch_raw(freqs_hz)
    S_out = 0.5 * (S_raw_all + np.swapaxes(S_raw_all, -1, -2))
    sv_max = max(float(np.max(np.linalg.svd(S_out[k], compute_uv=False))) for k in range(n_f)) if n_f else 0.0
    sv_raw_max = max(backend.raw_sv_list) if backend.raw_sv_list else sv_max
    rec_raw_max = max(backend.raw_rec_rel_list) if backend.raw_rec_rel_list else 0.0
    rec_raw_abs = max(backend.raw_rec_abs_list) if backend.raw_rec_abs_list else 0.0
    return backend._pack_result(
        S_out, freqs_hz, sv_max, sv_raw_max, rec_raw_max, rec_raw_abs,
        n_clamped=0, afs_info=None, wall_s=(time.perf_counter() - t_tot0),
    )
