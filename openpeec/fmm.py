"""
OpenPEEC GPU 2.5D Multilevel Black-Box Chebyshev FMM v2.0 (ML-bbFMM + M2L SVD) Engine.

Designed specifically for multilayer lossy silicon substrates (NLayerGreen, 0-110+ GHz):
  - Adaptive multilevel 2D Quadtree in (x, y) with exact discrete z-layer preservation
  - Multilevel element assignment (loose-quadtree invariant) guaranteeing zero W/X-lists,
    exact completeness (every pair covered once and only once), and exponential Chebyshev
    convergence even for mixed-scale chip layouts (1 um vias + 100 um PDN buses)
  - Exact 2-point / 2x2 Gauss-Legendre Galerkin P2M / L2P interpolation weights
  - FMM v2.0 2-Stage Cross-Layer Tucker + Canonical Half-Plane Per-Shift M2L SVD:
      * Stage A: Real orthonormal shared z-lateral basis Q_l (D -> R_l) eliminates O(N_z^2)
        blowup on dense 9-layer CMOS stackups while preserving exact complex symmetry
      * Stage B: Canonical half-plane (K_{-d} = K_{+d}^T) variable-rank truncated SVD
        K_core[c] = A_c @ B_c^T cuts M2L VRAM & FLOPs by 10x-60x with ||A - A^T|| ~ 1e-15!
  - Tiled multi-RHS (NRHS_TILE=8) upper-triangular symmetric FP64 P2P supporting arbitrary
    port counts (1..1000+ ports, zero MAX_NRHS limit, 3x-6x less P2P VRAM bandwidth)
  - Full GPU-resident FP64 pipeline with zero PCIe round-trips during matvec
  - Drop-in interface compatible with HMatrixGPU (matvec_orig, matvec, rmatvec,
    near_matvec_orig, extract_diag_leaf_blocks_cpu, release_cpu_buffers)
"""
from __future__ import annotations

import ctypes
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ._xp import cp, HAS_CUPY, FMM_GPU_REQUIRED_MSG
import numpy as np


# ============================================================================
# Load C++/OpenMP P2P Library (_fmm_p2p.so)
# ============================================================================
def _load_fmm_p2p_lib():
    from ._kernels import load_kernel
    lib = load_kernel("_fmm_p2p")
    _ip = ctypes.POINTER(ctypes.c_int)
    _i64p = ctypes.POINTER(ctypes.c_int64)
    _u8p = ctypes.POINTER(ctypes.c_uint8)
    _dp = ctypes.POINTER(ctypes.c_double)

    lib.fmm_precompute_z_p2p_static_proj.argtypes = [
        ctypes.c_int,
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p, _ip,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        _dp, _dp, _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_precompute_z_p2p_static_proj.restype = None

    lib.fmm_assemble_z_p2p_freq_proj.argtypes = [
        ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        _dp, _dp, _dp, _dp, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp,
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
        _dp, _dp, _dp, _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_assemble_z_p2p_freq_proj.restype = None

    lib.fmm_precompute_z_p2p_static.argtypes = [
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p, _ip,
        _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        _dp, _dp, _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_precompute_z_p2p_static.restype = None

    lib.fmm_assemble_z_p2p_freq.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        _dp, _dp, _dp, _ip, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp,
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
        _dp, _dp, _dp, _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_assemble_z_p2p_freq.restype = None

    lib.fmm_precompute_p_p2p_static.argtypes = [
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
        _u8p, _dp, _dp, _dp, _dp, _dp, _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_precompute_p_p2p_static.restype = None

    lib.fmm_assemble_p_p2p_freq.argtypes = [
        _u8p, _dp, _dp, _dp, _dp, _dp, _dp, _dp, _dp,
        _ip, _ip, ctypes.c_int, ctypes.c_int, _dp,
        _dp, _dp, _dp, _dp, _dp, _dp, ctypes.c_int,
        ctypes.c_int, _ip, _ip, _ip, _ip, _i64p,
        _dp, _dp, ctypes.c_int,
    ]
    lib.fmm_assemble_p_p2p_freq.restype = None
    return lib


_FLIB = _load_fmm_p2p_lib()
_ip = ctypes.POINTER(ctypes.c_int)
_i64p = ctypes.POINTER(ctypes.c_int64)
_u8p = ctypes.POINTER(ctypes.c_uint8)
_dp = ctypes.POINTER(ctypes.c_double)


# ============================================================================
# GPU CUDA Kernels for 6-Stage ML-bbFMM v2.0 + M2L SVD + Tiled Multi-RHS P2P
# ============================================================================
_FMM_CUDA_SRC = r"""
#define FMM_NRHS_TILE 8
static constexpr double K_COUL_DEV   = 8.987551792261171e9; // 1 / (4*pi*eps0)
static constexpr double MU0_4PI_DEV  = 1.0e-7;

__device__ __forceinline__ double interp_lin_dev(
    double rho, int n_grid, const double* __restrict__ rho_grid,
    const double* __restrict__ tab
) {
    if (rho <= rho_grid[0]) return tab[0];
    if (rho >= rho_grid[n_grid - 1]) return tab[n_grid - 1];
    int lo = 0, hi = n_grid - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (rho_grid[mid] <= rho) lo = mid;
        else hi = mid;
    }
    double t = (rho - rho_grid[lo]) / (rho_grid[hi] - rho_grid[lo]);
    return tab[lo] + t * (tab[hi] - tab[lo]);
}

__device__ __forceinline__ double eval_cs_dev(
    double rho, int n_grid, const double* __restrict__ rho_grid,
    const double* __restrict__ c4
) {
    int n_seg = n_grid - 1;
    int lo = 0;
    double r = rho;
    if (r <= rho_grid[0]) { r = rho_grid[0]; lo = 0; }
    else if (r >= rho_grid[n_seg]) { r = rho_grid[n_seg]; lo = n_seg - 1; }
    else {
        int hi = n_seg;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (rho_grid[mid] <= r) lo = mid;
            else hi = mid;
        }
    }
    double dx = r - rho_grid[lo];
    const double* p = c4 + 4 * lo;
    return ((p[0] * dx + p[1]) * dx + p[2]) * dx + p[3];
}

// 1) Tiled multi-RHS upper-triangular symmetric P2P near-field matvec (FP64 complex128)
//    Supports arbitrary nrhs (1..1000+) by tiling over FMM_NRHS_TILE=8 columns!
//    Reads each B[i, j] ONCE per tile of 8 RHS (up to 8x less VRAM bandwidth on multi-port LNAs).
extern "C" __global__ void fmm_p2p_sym_matvec_fp64(
    int n_blocks, int nrhs,
    const int* __restrict__ row_off,
    const int* __restrict__ col_off,
    const int* __restrict__ blk_m,
    const int* __restrict__ blk_n,
    const long long* __restrict__ data_off,
    const double* __restrict__ B_c128,
    const double* __restrict__ X_c128,
    double* __restrict__ Y_c128
) {
    int b = blockIdx.x;
    if (b >= n_blocks) return;
    int r0 = row_off[b], c0 = col_off[b];
    int m = blk_m[b], n = blk_n[b];
    long long off = data_off[b];
    const double* B = B_c128 + 2 * off;
    int tid = threadIdx.x;

    for (int rb = 0; rb < nrhs; rb += FMM_NRHS_TILE) {
        int rcnt = nrhs - rb;
        if (rcnt > FMM_NRHS_TILE) rcnt = FMM_NRHS_TILE;

        // Pass 1: Y[r0 + i] += sum_j B[i, j] * X[c0 + j]
        for (int i = tid; i < m; i += blockDim.x) {
            double acc_re[FMM_NRHS_TILE];
            double acc_im[FMM_NRHS_TILE];
            #pragma unroll
            for (int r = 0; r < FMM_NRHS_TILE; ++r) { acc_re[r] = 0.0; acc_im[r] = 0.0; }

            const double* Bi = B + 2LL * i * n;
            for (int j = 0; j < n; ++j) {
                double br = Bi[2 * j];
                double bi = Bi[2 * j + 1];
                long long xbase = 2LL * ((long long)(c0 + j) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    double xr = X_c128[xbase + 2 * r];
                    double xi = X_c128[xbase + 2 * r + 1];
                    acc_re[r] += br * xr - bi * xi;
                    acc_im[r] += br * xi + bi * xr;
                }
            }
            long long ybase = 2LL * ((long long)(r0 + i) * nrhs + rb);
            for (int r = 0; r < rcnt; ++r) {
                atomicAdd(&Y_c128[ybase + 2 * r], acc_re[r]);
                atomicAdd(&Y_c128[ybase + 2 * r + 1], acc_im[r]);
            }
        }

        // Pass 2 (off-diagonal only): Y[c0 + j] += sum_i B[i, j] * X[r0 + i]
        if (r0 != c0) {
            for (int j = tid; j < n; j += blockDim.x) {
                double acc_re[FMM_NRHS_TILE];
                double acc_im[FMM_NRHS_TILE];
                #pragma unroll
                for (int r = 0; r < FMM_NRHS_TILE; ++r) { acc_re[r] = 0.0; acc_im[r] = 0.0; }

                for (int i = 0; i < m; ++i) {
                    long long bidx = 2LL * ((long long)i * n + j);
                    double br = B[bidx];
                    double bi = B[bidx + 1];
                    long long xbase = 2LL * ((long long)(r0 + i) * nrhs + rb);
                    for (int r = 0; r < rcnt; ++r) {
                        double xr = X_c128[xbase + 2 * r];
                        double xi = X_c128[xbase + 2 * r + 1];
                        acc_re[r] += br * xr - bi * xi;
                        acc_im[r] += br * xi + bi * xr;
                    }
                }
                long long ybase = 2LL * ((long long)(c0 + j) * nrhs + rb);
                for (int r = 0; r < rcnt; ++r) {
                    atomicAdd(&Y_c128[ybase + 2 * r], acc_re[r]);
                    atomicAdd(&Y_c128[ybase + 2 * r + 1], acc_im[r]);
                }
            }
        }
    }
}

// 2) P2M: M[slot, m, c] = sum_{i in [e_lo, e_hi)} W[v, i, m] * X[i, rhs]
extern "C" __global__ void fmm_p2m_fp64(
    int n_slices, int r_node, int nrhs, int n_vec, int N_tot,
    const int* __restrict__ slice_slot,
    const int* __restrict__ slice_lo,
    const int* __restrict__ slice_hi,
    const double* __restrict__ W_f64,
    const double* __restrict__ X_c128,
    double* __restrict__ M_c128
) {
    int n_ch = n_vec * nrhs;
    int s_idx = blockIdx.x;
    int ch = blockIdx.y;
    if (s_idx >= n_slices || ch >= n_ch) return;
    int m = threadIdx.x;
    if (m >= r_node) return;

    int v = ch / nrhs;
    int rhs = ch - v * nrhs;
    int slot = slice_slot[s_idx];
    int lo = slice_lo[s_idx];
    int hi = slice_hi[s_idx];

    double acc_re = 0.0, acc_im = 0.0;
    const double* Wv = W_f64 + (long long)v * N_tot * r_node;
    for (int i = lo; i < hi; ++i) {
        double w = Wv[(long long)i * r_node + m];
        long long xidx = 2LL * ((long long)i * nrhs + rhs);
        acc_re += w * X_c128[xidx];
        acc_im += w * X_c128[xidx + 1];
    }
    long long midx = 2LL * (((long long)slot * r_node + m) * n_ch + ch);
    M_c128[midx]     += acc_re;
    M_c128[midx + 1] += acc_im;
}

// 3) M2M: for each parent slot at level l-1, accumulate T[quad] @ M_child[c_slot]
extern "C" __global__ void fmm_m2m_fp64(
    int n_parents, int r_node, int n_ch,
    const int* __restrict__ p_child_ptr,
    const int* __restrict__ p_child_slot,
    const int* __restrict__ p_child_quad,
    const double* __restrict__ T_f64,
    const double* __restrict__ M_child_c128,
    double* __restrict__ M_parent_c128
) {
    extern __shared__ double smem[];
    double* sM_re = smem;
    double* sM_im = smem + r_node;

    int p_slot = blockIdx.x;
    int ch = blockIdx.y;
    if (p_slot >= n_parents || ch >= n_ch) return;
    int m = threadIdx.x;

    double acc_re = 0.0, acc_im = 0.0;
    int e0 = p_child_ptr[p_slot];
    int e1 = p_child_ptr[p_slot + 1];
    for (int e = e0; e < e1; ++e) {
        int c_slot = p_child_slot[e];
        int q = p_child_quad[e];
        if (m < r_node) {
            long long cidx = 2LL * (((long long)c_slot * r_node + m) * n_ch + ch);
            sM_re[m] = M_child_c128[cidx];
            sM_im[m] = M_child_c128[cidx + 1];
        }
        __syncthreads();
        if (m < r_node) {
            const double* Tm = T_f64 + ((long long)q * r_node + m) * r_node;
            for (int n = 0; n < r_node; ++n) {
                double tv = Tm[n];
                acc_re += tv * sM_re[n];
                acc_im += tv * sM_im[n];
            }
        }
        __syncthreads();
    }
    if (m < r_node) {
        long long pidx = 2LL * (((long long)p_slot * r_node + m) * n_ch + ch);
        M_parent_c128[pidx]     += acc_re;
        M_parent_c128[pidx + 1] += acc_im;
    }
}

// 4A) Uncompressed Slot-Level M2L (CSR, v1.0 baseline / ablation mode)
extern "C" __global__ void fmm_m2l_csr_fp64(
    int n_targets, int r_node, int n_ch,
    const int* __restrict__ row_ptr,
    const int* __restrict__ src_slot,
    const int* __restrict__ ker_id,
    const double* __restrict__ M2L_c128,
    const double* __restrict__ M_c128,
    double* __restrict__ L_c128
) {
    extern __shared__ double smem[];
    double* sM_re = smem;
    double* sM_im = smem + r_node;

    int t_slot = blockIdx.x;
    int ch = blockIdx.y;
    if (t_slot >= n_targets || ch >= n_ch) return;
    int m = threadIdx.x;

    int e0 = row_ptr[t_slot];
    int e1 = row_ptr[t_slot + 1];
    if (e0 == e1) return;

    double acc_re = 0.0, acc_im = 0.0;
    for (int e = e0; e < e1; ++e) {
        int s = src_slot[e];
        int k = ker_id[e];
        if (m < r_node) {
            long long midx = 2LL * (((long long)s * r_node + m) * n_ch + ch);
            sM_re[m] = M_c128[midx];
            sM_im[m] = M_c128[midx + 1];
        }
        __syncthreads();
        if (m < r_node) {
            const double* Kbase = M2L_c128 + 2LL * ((long long)k * r_node * r_node);
            for (int n = 0; n < r_node; ++n) {
                long long kidx = 2LL * ((long long)n * r_node + m);
                double kr = Kbase[kidx];
                double ki = Kbase[kidx + 1];
                double mr = sM_re[n];
                double mi = sM_im[n];
                acc_re += kr * mr - ki * mi;
                acc_im += kr * mi + ki * mr;
            }
        }
        __syncthreads();
    }
    if (m < r_node) {
        long long lidx = 2LL * (((long long)t_slot * r_node + m) * n_ch + ch);
        L_c128[lidx]     += acc_re;
        L_c128[lidx + 1] += acc_im;
    }
}

// 4B-1) FMM v2.0 Cross-Layer Box Multipole Compression:
//       M_tilde[b, a, ch] = sum_{slot in box b} sum_{m=0..r-1} Q[zloc, m, a] * M[slot, m, ch]
extern "C" __global__ void fmm_m2l_compress_box_fp64(
    int n_boxes, int r_node, int R_l, int n_ch,
    const int* __restrict__ box_slot_ptr,
    const int* __restrict__ box_slot_id,
    const int* __restrict__ box_slot_zloc,
    const double* __restrict__ Q_f64,     // (n_z_lv, r_node, R_l)
    const double* __restrict__ M_c128,    // (n_slots, r_node, n_ch)
    double* __restrict__ M_tilde_c128     // (n_boxes, R_l, n_ch)
) {
    int b = blockIdx.x;
    int ch = blockIdx.y;
    if (b >= n_boxes || ch >= n_ch) return;

    int e0 = box_slot_ptr[b];
    int e1 = box_slot_ptr[b + 1];
    for (int a = threadIdx.x; a < R_l; a += blockDim.x) {
        double acc_re = 0.0, acc_im = 0.0;
        for (int e = e0; e < e1; ++e) {
            int slot = box_slot_id[e];
            int zloc = box_slot_zloc[e];
            const double* Qz = Q_f64 + ((long long)zloc * r_node) * R_l + a;
            for (int m = 0; m < r_node; ++m) {
                double q = Qz[(long long)m * R_l];
                long long midx = 2LL * (((long long)slot * r_node + m) * n_ch + ch);
                acc_re += q * M_c128[midx];
                acc_im += q * M_c128[midx + 1];
            }
        }
        long long oidx = 2LL * (((long long)b * R_l + a) * n_ch + ch);
        M_tilde_c128[oidx]     = acc_re;
        M_tilde_c128[oidx + 1] = acc_im;
    }
}

// 4B-2a) FMM v2.0 Compressed Box-Level M2L (Dense Tucker Core K_core[c, m, n] + Half-Plane Symmetry)
extern "C" __global__ void fmm_m2l_box_core_fp64(
    int n_boxes, int R_l, int n_ch,
    const int* __restrict__ row_ptr,
    const int* __restrict__ src_box,
    const int* __restrict__ shift_id,
    const unsigned char* __restrict__ is_trans,
    const double* __restrict__ K_core_c128, // (n_canon, R_l, R_l) row-major [c, m, n]
    const double* __restrict__ M_tilde_c128,
    double* __restrict__ L_tilde_c128
) {
    extern __shared__ double smem[];
    double* sM_re = smem;
    double* sM_im = smem + R_l;

    int t_box = blockIdx.x;
    int ch = blockIdx.y;
    if (t_box >= n_boxes || ch >= n_ch) return;

    int e0 = row_ptr[t_box];
    int e1 = row_ptr[t_box + 1];
    if (e0 == e1) {
        for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
            long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
            L_tilde_c128[oidx] = 0.0;
            L_tilde_c128[oidx + 1] = 0.0;
        }
        return;
    }

    // Support R_l > blockDim.x via outer tile over target modes (or register acc if R_l <= blockDim.x)
    if (R_l <= blockDim.x) {
        int m = threadIdx.x;
        double acc_re = 0.0, acc_im = 0.0;
        for (int e = e0; e < e1; ++e) {
            int sb = src_box[e];
            int c = shift_id[e];
            unsigned char tr = is_trans[e];
            if (m < R_l) {
                long long midx = 2LL * (((long long)sb * R_l + m) * n_ch + ch);
                sM_re[m] = M_tilde_c128[midx];
                sM_im[m] = M_tilde_c128[midx + 1];
            }
            __syncthreads();
            if (m < R_l) {
                const double* Kc = K_core_c128 + 2LL * ((long long)c * R_l * R_l);
                if (!tr) {
                    const double* Krow = Kc + 2LL * ((long long)m * R_l);
                    for (int n = 0; n < R_l; ++n) {
                        double kr = Krow[2 * n], ki = Krow[2 * n + 1];
                        double mr = sM_re[n], mi = sM_im[n];
                        acc_re += kr * mr - ki * mi;
                        acc_im += kr * mi + ki * mr;
                    }
                } else {
                    for (int n = 0; n < R_l; ++n) {
                        long long kidx = 2LL * ((long long)n * R_l + m);
                        double kr = Kc[kidx], ki = Kc[kidx + 1];
                        double mr = sM_re[n], mi = sM_im[n];
                        acc_re += kr * mr - ki * mi;
                        acc_im += kr * mi + ki * mr;
                    }
                }
            }
            __syncthreads();
        }
        if (m < R_l) {
            long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
            L_tilde_c128[oidx]     = acc_re;
            L_tilde_c128[oidx + 1] = acc_im;
        }
    } else {
        for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
            long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
            L_tilde_c128[oidx] = 0.0;
            L_tilde_c128[oidx + 1] = 0.0;
        }
        __syncthreads();
        for (int e = e0; e < e1; ++e) {
            int sb = src_box[e];
            int c = shift_id[e];
            unsigned char tr = is_trans[e];
            for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
                long long midx = 2LL * (((long long)sb * R_l + m) * n_ch + ch);
                sM_re[m] = M_tilde_c128[midx];
                sM_im[m] = M_tilde_c128[midx + 1];
            }
            __syncthreads();
            const double* Kc = K_core_c128 + 2LL * ((long long)c * R_l * R_l);
            for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
                double acc_re = 0.0, acc_im = 0.0;
                if (!tr) {
                    const double* Krow = Kc + 2LL * ((long long)m * R_l);
                    for (int n = 0; n < R_l; ++n) {
                        double kr = Krow[2 * n], ki = Krow[2 * n + 1];
                        acc_re += kr * sM_re[n] - ki * sM_im[n];
                        acc_im += kr * sM_im[n] + ki * sM_re[n];
                    }
                } else {
                    for (int n = 0; n < R_l; ++n) {
                        long long kidx = 2LL * ((long long)n * R_l + m);
                        double kr = Kc[kidx], ki = Kc[kidx + 1];
                        acc_re += kr * sM_re[n] - ki * sM_im[n];
                        acc_im += kr * sM_im[n] + ki * sM_re[n];
                    }
                }
                long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
                L_tilde_c128[oidx]     += acc_re;
                L_tilde_c128[oidx + 1] += acc_im;
            }
            __syncthreads();
        }
    }
}

// 4B-2b) FMM v2.0 2-Stage Compressed Box-Level M2L (Tucker + Per-Shift Truncated SVD A_c @ B_c^T)
//        A_pack, B_pack store (k_c, R_l) complex128 per canonical shift c at offset svd_off[c] * R_l!
//        Direct (tr=0): K_core[c] @ m = A_c^T @ (B_c @ m)  [here A_c stored as (k_c, R_l), B_c as (k_c, R_l)]
//        Trans  (tr=1): K_core[c]^T @ m = B_c^T @ (A_c @ m) -> exact complex symmetry!
extern "C" __global__ void fmm_m2l_box_svd_fp64(
    int n_boxes, int R_l, int n_ch,
    const int* __restrict__ row_ptr,
    const int* __restrict__ src_box,
    const int* __restrict__ shift_id,
    const unsigned char* __restrict__ is_trans,
    const int* __restrict__ svd_rank,
    const int* __restrict__ svd_off,
    const double* __restrict__ svd_A_c128,
    const double* __restrict__ svd_B_c128,
    const double* __restrict__ M_tilde_c128,
    double* __restrict__ L_tilde_c128
) {
    extern __shared__ double smem[];
    double* sM_re = smem;
    double* sM_im = smem + R_l;
    double* sT_re = smem + 2 * R_l;
    double* sT_im = smem + 3 * R_l;

    int t_box = blockIdx.x;
    int ch = blockIdx.y;
    if (t_box >= n_boxes || ch >= n_ch) return;

    int e0 = row_ptr[t_box];
    int e1 = row_ptr[t_box + 1];
    if (e0 == e1) {
        for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
            long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
            L_tilde_c128[oidx] = 0.0;
            L_tilde_c128[oidx + 1] = 0.0;
        }
        return;
    }

    if (R_l <= blockDim.x) {
        int tid = threadIdx.x;
        double acc_re = 0.0, acc_im = 0.0;
        for (int e = e0; e < e1; ++e) {
            int sb = src_box[e];
            int c = shift_id[e];
            unsigned char tr = is_trans[e];
            int kc = svd_rank[c];
            long long base = 2LL * (long long)svd_off[c] * R_l;
            const double* P1 = (tr ? svd_A_c128 : svd_B_c128) + base;
            const double* P2 = (tr ? svd_B_c128 : svd_A_c128) + base;

            if (tid < R_l) {
                long long midx = 2LL * (((long long)sb * R_l + tid) * n_ch + ch);
                sM_re[tid] = M_tilde_c128[midx];
                sM_im[tid] = M_tilde_c128[midx + 1];
            }
            __syncthreads();

            if (tid < kc) {
                const double* P1k = P1 + 2LL * (long long)tid * R_l;
                double tre = 0.0, tim = 0.0;
                for (int n = 0; n < R_l; ++n) {
                    double pr = P1k[2 * n], pi = P1k[2 * n + 1];
                    double mr = sM_re[n], mi = sM_im[n];
                    tre += pr * mr - pi * mi;
                    tim += pr * mi + pi * mr;
                }
                sT_re[tid] = tre;
                sT_im[tid] = tim;
            }
            __syncthreads();

            if (tid < R_l) {
                for (int k = 0; k < kc; ++k) {
                    long long p2idx = 2LL * ((long long)k * R_l + tid);
                    double pr = P2[p2idx], pi = P2[p2idx + 1];
                    double trv = sT_re[k], tiv = sT_im[k];
                    acc_re += pr * trv - pi * tiv;
                    acc_im += pr * tiv + pi * trv;
                }
            }
            __syncthreads();
        }
        if (tid < R_l) {
            long long oidx = 2LL * (((long long)t_box * R_l + tid) * n_ch + ch);
            L_tilde_c128[oidx]     = acc_re;
            L_tilde_c128[oidx + 1] = acc_im;
        }
    } else {
        for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
            long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
            L_tilde_c128[oidx] = 0.0;
            L_tilde_c128[oidx + 1] = 0.0;
        }
        __syncthreads();
        for (int e = e0; e < e1; ++e) {
            int sb = src_box[e];
            int c = shift_id[e];
            unsigned char tr = is_trans[e];
            int kc = svd_rank[c];
            long long base = 2LL * (long long)svd_off[c] * R_l;
            const double* P1 = (tr ? svd_A_c128 : svd_B_c128) + base;
            const double* P2 = (tr ? svd_B_c128 : svd_A_c128) + base;

            for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
                long long midx = 2LL * (((long long)sb * R_l + m) * n_ch + ch);
                sM_re[m] = M_tilde_c128[midx];
                sM_im[m] = M_tilde_c128[midx + 1];
            }
            __syncthreads();

            for (int k = threadIdx.x; k < kc; k += blockDim.x) {
                const double* P1k = P1 + 2LL * (long long)k * R_l;
                double tre = 0.0, tim = 0.0;
                for (int n = 0; n < R_l; ++n) {
                    double pr = P1k[2 * n], pi = P1k[2 * n + 1];
                    tre += pr * sM_re[n] - pi * sM_im[n];
                    tim += pr * sM_im[n] + pi * sM_re[n];
                }
                sT_re[k] = tre;
                sT_im[k] = tim;
            }
            __syncthreads();

            for (int m = threadIdx.x; m < R_l; m += blockDim.x) {
                double acc_re = 0.0, acc_im = 0.0;
                for (int k = 0; k < kc; ++k) {
                    long long p2idx = 2LL * ((long long)k * R_l + m);
                    double pr = P2[p2idx], pi = P2[p2idx + 1];
                    acc_re += pr * sT_re[k] - pi * sT_im[k];
                    acc_im += pr * sT_im[k] + pi * sT_re[k];
                }
                long long oidx = 2LL * (((long long)t_box * R_l + m) * n_ch + ch);
                L_tilde_c128[oidx]     += acc_re;
                L_tilde_c128[oidx + 1] += acc_im;
            }
            __syncthreads();
        }
    }
}

// 4B-3) FMM v2.0 Cross-Layer Box Local Decompression:
//       L[slot, m, ch] += sum_{a=0..R_l-1} Q[zloc, m, a] * L_tilde[box_of_slot, a, ch]
extern "C" __global__ void fmm_m2l_decompress_box_fp64(
    int n_slots, int r_node, int R_l, int n_ch,
    const int* __restrict__ slot_box_id,
    const int* __restrict__ slot_z_local,
    const double* __restrict__ Q_f64,
    const double* __restrict__ L_tilde_c128,
    double* __restrict__ L_c128
) {
    int slot = blockIdx.x;
    int ch = blockIdx.y;
    if (slot >= n_slots || ch >= n_ch) return;
    int m = threadIdx.x;
    if (m >= r_node) return;

    int b = slot_box_id[slot];
    int zloc = slot_z_local[slot];
    const double* Qrow = Q_f64 + ((long long)zloc * r_node + m) * R_l;
    double acc_re = 0.0, acc_im = 0.0;
    for (int a = 0; a < R_l; ++a) {
        double q = Qrow[a];
        long long lidx = 2LL * (((long long)b * R_l + a) * n_ch + ch);
        acc_re += q * L_tilde_c128[lidx];
        acc_im += q * L_tilde_c128[lidx + 1];
    }
    long long oidx = 2LL * (((long long)slot * r_node + m) * n_ch + ch);
    L_c128[oidx]     += acc_re;
    L_c128[oidx + 1] += acc_im;
}

// 5) L2L: for each child slot at level l, L_child[c_slot] += T[quad]^T @ L_parent[p_slot]
extern "C" __global__ void fmm_l2l_fp64(
    int n_children, int r_node, int n_ch,
    const int* __restrict__ c_parent_slot,
    const int* __restrict__ c_quad,
    const double* __restrict__ T_f64,
    const double* __restrict__ L_parent_c128,
    double* __restrict__ L_child_c128
) {
    extern __shared__ double smem[];
    double* sL_re = smem;
    double* sL_im = smem + r_node;

    int c_slot = blockIdx.x;
    int ch = blockIdx.y;
    if (c_slot >= n_children || ch >= n_ch) return;
    int m = threadIdx.x;

    int p_slot = c_parent_slot[c_slot];
    int q = c_quad[c_slot];
    if (m < r_node) {
        long long pidx = 2LL * (((long long)p_slot * r_node + m) * n_ch + ch);
        sL_re[m] = L_parent_c128[pidx];
        sL_im[m] = L_parent_c128[pidx + 1];
    }
    __syncthreads();
    if (m < r_node) {
        const double* Tq = T_f64 + (long long)q * r_node * r_node;
        double acc_re = 0.0, acc_im = 0.0;
        for (int n = 0; n < r_node; ++n) {
            double tv = Tq[(long long)n * r_node + m];
            acc_re += tv * sL_re[n];
            acc_im += tv * sL_im[n];
        }
        long long cidx = 2LL * (((long long)c_slot * r_node + m) * n_ch + ch);
        L_child_c128[cidx]     += acc_re;
        L_child_c128[cidx + 1] += acc_im;
    }
}

// 6) L2P: Y[i, rhs] += sum_{v=0..n_vec-1} sum_{m=0..r_node-1} W[v, i, m] * L[slot_of_i, m, v*nrhs+rhs]
extern "C" __global__ void fmm_l2p_fp64(
    int n_slices, int r_node, int nrhs, int n_vec, int N_tot,
    const int* __restrict__ slice_slot,
    const int* __restrict__ slice_lo,
    const int* __restrict__ slice_hi,
    const double* __restrict__ W_f64,
    const double* __restrict__ L_c128,
    double* __restrict__ Y_c128
) {
    int s_idx = blockIdx.x;
    if (s_idx >= n_slices) return;
    int slot = slice_slot[s_idx];
    int lo = slice_lo[s_idx];
    int hi = slice_hi[s_idx];
    int cnt = hi - lo;
    int n_ch = n_vec * nrhs;

    for (int idx = threadIdx.x; idx < cnt * nrhs; idx += blockDim.x) {
        int local_i = idx / nrhs;
        int rhs = idx - local_i * nrhs;
        int i = lo + local_i;
        double acc_re = 0.0, acc_im = 0.0;
        for (int v = 0; v < n_vec; ++v) {
            int ch = v * nrhs + rhs;
            const double* Wi = W_f64 + ((long long)v * N_tot + i) * r_node;
            for (int m = 0; m < r_node; ++m) {
                double w = Wi[m];
                long long lidx = 2LL * (((long long)slot * r_node + m) * n_ch + ch);
                acc_re += w * L_c128[lidx];
                acc_im += w * L_c128[lidx + 1];
            }
        }
        long long yidx = 2LL * ((long long)i * nrhs + rhs);
        Y_c128[yidx]     += acc_re;
        Y_c128[yidx + 1] += acc_im;
    }
}

// 7A) GPU Assembly of unique Z M2L matrices (v1.0 uncompressed slot mode)
extern "C" __global__ void fmm_assemble_m2l_z_gpu(
    int n_uniq, int p_ord, double h_level,
    double w, double k0, int has_refl, int use_cubic,
    const double* __restrict__ t_nodes,
    const double* __restrict__ z_vals,
    const int* __restrict__ uniq_zt,
    const int* __restrict__ uniq_zs,
    const int* __restrict__ uniq_dx,
    const int* __restrict__ uniq_dy,
    int n_fz, int n_grid,
    const double* __restrict__ rho_grid,
    const double* __restrict__ ga_re,
    const double* __restrict__ ga_im,
    const double* __restrict__ ga_re_cs,
    const double* __restrict__ ga_im_cs,
    double* __restrict__ out_M2L_c128
) {
    int k = blockIdx.x;
    if (k >= n_uniq) return;
    int r = p_ord * p_ord;
    int zt = uniq_zt[k];
    int zs = uniq_zs[k];
    double dx_b = (double)uniq_dx[k];
    double dy_b = (double)uniq_dy[k];
    double dz = z_vals[zt] - z_vals[zs];
    double dz2 = dz * dz;
    int z_lo = (zt < zs) ? zt : zs;
    int z_hi = (zt < zs) ? zs : zt;
    int zpair = has_refl ? (z_lo * n_fz + z_hi) : 0;
    int goff = zpair * n_grid;
    const double* cs_re = (has_refl && use_cubic && ga_re_cs) ? (ga_re_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
    const double* cs_im = (has_refl && use_cubic && ga_im_cs) ? (ga_im_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;

    for (int tid = threadIdx.x; tid < r * r; tid += blockDim.x) {
        int n_col = tid / r;
        int m_row = tid - n_col * r;
        int at = m_row / p_ord, bt = m_row - at * p_ord;
        int as = n_col / p_ord, bs = n_col - as * p_ord;

        double rx = h_level * (dx_b + 0.5 * (t_nodes[at] - t_nodes[as]));
        double ry = h_level * (dy_b + 0.5 * (t_nodes[bt] - t_nodes[bs]));
        double rho = hypot(rx, ry);
        double R = sqrt(rho * rho + dz2);
        double ang = k0 * R;
        double s_ang, c_ang;
        sincos(ang, &s_ang, &c_ang);
        double coeff = (w * MU0_4PI_DEV) / R;
        double re = coeff * s_ang;
        double im = coeff * c_ang;
        if (has_refl) {
            re += cs_re ? eval_cs_dev(rho, n_grid, rho_grid, cs_re) : interp_lin_dev(rho, n_grid, rho_grid, ga_re + goff);
            im += cs_im ? eval_cs_dev(rho, n_grid, rho_grid, cs_im) : interp_lin_dev(rho, n_grid, rho_grid, ga_im + goff);
        }
        long long oidx = 2LL * ((long long)k * r * r + (long long)n_col * r + m_row);
        out_M2L_c128[oidx]     = re;
        out_M2L_c128[oidx + 1] = im;
    }
}

// 7B) GPU Assembly of unique P M2L matrices (v1.0 uncompressed slot mode)
extern "C" __global__ void fmm_assemble_m2l_p_gpu(
    int n_uniq, int p_ord, double h_level,
    const double* __restrict__ t_nodes,
    const double* __restrict__ z_vals,
    const int* __restrict__ uniq_zt,
    const int* __restrict__ uniq_zs,
    const int* __restrict__ uniq_dx,
    const int* __restrict__ uniq_dy,
    int n_pz, int n_grid, int use_cubic_re, int use_cubic_im,
    const double* __restrict__ rho_grid,
    const double* __restrict__ gp_re,
    const double* __restrict__ gp_im,
    const double* __restrict__ gp_re_cs,
    const double* __restrict__ gp_im_cs,
    const double* __restrict__ c_inf_mat,
    const double* __restrict__ c_inf_im_mat,
    int has_c_inf_im,
    double* __restrict__ out_M2L_c128
) {
    int k = blockIdx.x;
    if (k >= n_uniq) return;
    int r = p_ord * p_ord;
    int zt = uniq_zt[k];
    int zs = uniq_zs[k];
    double dx_b = (double)uniq_dx[k];
    double dy_b = (double)uniq_dy[k];
    double dz = z_vals[zt] - z_vals[zs];
    double dz2 = dz * dz;
    int z_lo = (zt < zs) ? zt : zs;
    int z_hi = (zt < zs) ? zs : zt;
    int zpair = z_lo * n_pz + z_hi;
    double c_inf = c_inf_mat[zpair];
    double c_inf_im = has_c_inf_im ? c_inf_im_mat[zpair] : 0.0;
    const double* tab_re = gp_re + (long long)zpair * n_grid;
    const double* tab_im = gp_im + (long long)zpair * n_grid;
    const double* cs_re = (use_cubic_re && gp_re_cs) ? (gp_re_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
    const double* cs_im = (use_cubic_im && gp_im_cs) ? (gp_im_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;

    for (int tid = threadIdx.x; tid < r * r; tid += blockDim.x) {
        int n_col = tid / r;
        int m_row = tid - n_col * r;
        int at = m_row / p_ord, bt = m_row - at * p_ord;
        int as = n_col / p_ord, bs = n_col - as * p_ord;

        double rx = h_level * (dx_b + 0.5 * (t_nodes[at] - t_nodes[as]));
        double ry = h_level * (dy_b + 0.5 * (t_nodes[bt] - t_nodes[bs]));
        double rho = hypot(rx, ry);
        double R = sqrt(rho * rho + dz2);
        double p0_coul = K_COUL_DEV / R;
        double re = c_inf * p0_coul + (cs_re ? eval_cs_dev(rho, n_grid, rho_grid, cs_re) : interp_lin_dev(rho, n_grid, rho_grid, tab_re));
        double im = c_inf_im * p0_coul + (cs_im ? eval_cs_dev(rho, n_grid, rho_grid, cs_im) : interp_lin_dev(rho, n_grid, rho_grid, tab_im));
        long long oidx = 2LL * ((long long)k * r * r + (long long)n_col * r + m_row);
        out_M2L_c128[oidx]     = re;
        out_M2L_c128[oidx + 1] = im;
    }
}

// 7C) FMM v2.0 GPU Assembly of canonical half-plane multi-layer Z M2L tensor:
//     out_K[c, zt_loc*r + m_row, zs_loc*r + n_col] complex128 (row-major!)
extern "C" __global__ void fmm_assemble_m2l_z_canon_gpu(
    int n_canon, int n_z_lv, int p_ord, double h_level,
    double w, double k0, int has_refl, int use_cubic,
    const double* __restrict__ t_nodes,
    const double* __restrict__ z_vals,
    const int* __restrict__ active_z_lv,
    const int* __restrict__ canon_dx,
    const int* __restrict__ canon_dy,
    int n_fz, int n_grid,
    const double* __restrict__ rho_grid,
    const double* __restrict__ ga_re,
    const double* __restrict__ ga_im,
    const double* __restrict__ ga_re_cs,
    const double* __restrict__ ga_im_cs,
    double* __restrict__ out_K_c128   // (n_canon, D, D) where D = n_z_lv * r
) {
    int c = blockIdx.x;
    if (c >= n_canon) return;
    int r = p_ord * p_ord;
    int D = n_z_lv * r;
    double dx_b = (double)canon_dx[c];
    double dy_b = (double)canon_dy[c];
    long long tot = (long long)D * D;

    for (long long tid = threadIdx.x; tid < tot; tid += blockDim.x) {
        int row = (int)(tid / D);
        int col = (int)(tid - (long long)row * D);
        int ztl = row / r, m_row = row - ztl * r;
        int zsl = col / r, n_col = col - zsl * r;
        int zt = active_z_lv[ztl];
        int zs = active_z_lv[zsl];
        int at = m_row / p_ord, bt = m_row - at * p_ord;
        int as = n_col / p_ord, bs = n_col - as * p_ord;

        double rx = h_level * (dx_b + 0.5 * (t_nodes[at] - t_nodes[as]));
        double ry = h_level * (dy_b + 0.5 * (t_nodes[bt] - t_nodes[bs]));
        double rho = hypot(rx, ry);
        double dz = z_vals[zt] - z_vals[zs];
        double R = sqrt(rho * rho + dz * dz);
        double ang = k0 * R;
        double s_ang, c_ang;
        sincos(ang, &s_ang, &c_ang);
        double coeff = (w * MU0_4PI_DEV) / R;
        double re = coeff * s_ang;
        double im = coeff * c_ang;
        if (has_refl) {
            int z_lo = (zt < zs) ? zt : zs;
            int z_hi = (zt < zs) ? zs : zt;
            int zpair = z_lo * n_fz + z_hi;
            const double* cs_re = (use_cubic && ga_re_cs) ? (ga_re_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
            const double* cs_im = (use_cubic && ga_im_cs) ? (ga_im_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
            re += cs_re ? eval_cs_dev(rho, n_grid, rho_grid, cs_re) : interp_lin_dev(rho, n_grid, rho_grid, ga_re + (long long)zpair * n_grid);
            im += cs_im ? eval_cs_dev(rho, n_grid, rho_grid, cs_im) : interp_lin_dev(rho, n_grid, rho_grid, ga_im + (long long)zpair * n_grid);
        }
        long long oidx = 2LL * ((long long)c * tot + tid);
        out_K_c128[oidx]     = re;
        out_K_c128[oidx + 1] = im;
    }
}

// 7D) FMM v2.0 GPU Assembly of canonical half-plane multi-layer P M2L tensor
extern "C" __global__ void fmm_assemble_m2l_p_canon_gpu(
    int n_canon, int n_z_lv, int p_ord, double h_level,
    const double* __restrict__ t_nodes,
    const double* __restrict__ z_vals,
    const int* __restrict__ active_z_lv,
    const int* __restrict__ canon_dx,
    const int* __restrict__ canon_dy,
    int n_pz, int n_grid, int use_cubic_re, int use_cubic_im,
    const double* __restrict__ rho_grid,
    const double* __restrict__ gp_re,
    const double* __restrict__ gp_im,
    const double* __restrict__ gp_re_cs,
    const double* __restrict__ gp_im_cs,
    const double* __restrict__ c_inf_mat,
    const double* __restrict__ c_inf_im_mat,
    int has_c_inf_im,
    double* __restrict__ out_K_c128
) {
    int c = blockIdx.x;
    if (c >= n_canon) return;
    int r = p_ord * p_ord;
    int D = n_z_lv * r;
    double dx_b = (double)canon_dx[c];
    double dy_b = (double)canon_dy[c];
    long long tot = (long long)D * D;

    for (long long tid = threadIdx.x; tid < tot; tid += blockDim.x) {
        int row = (int)(tid / D);
        int col = (int)(tid - (long long)row * D);
        int ztl = row / r, m_row = row - ztl * r;
        int zsl = col / r, n_col = col - zsl * r;
        int zt = active_z_lv[ztl];
        int zs = active_z_lv[zsl];
        int at = m_row / p_ord, bt = m_row - at * p_ord;
        int as = n_col / p_ord, bs = n_col - as * p_ord;

        double rx = h_level * (dx_b + 0.5 * (t_nodes[at] - t_nodes[as]));
        double ry = h_level * (dy_b + 0.5 * (t_nodes[bt] - t_nodes[bs]));
        double rho = hypot(rx, ry);
        double dz = z_vals[zt] - z_vals[zs];
        double R = sqrt(rho * rho + dz * dz);
        int z_lo = (zt < zs) ? zt : zs;
        int z_hi = (zt < zs) ? zs : zt;
        int zpair = z_lo * n_pz + z_hi;
        double c_inf = c_inf_mat[zpair];
        double c_inf_im = has_c_inf_im ? c_inf_im_mat[zpair] : 0.0;
        const double* tab_re = gp_re + (long long)zpair * n_grid;
        const double* tab_im = gp_im + (long long)zpair * n_grid;
        const double* cs_re = (use_cubic_re && gp_re_cs) ? (gp_re_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
        const double* cs_im = (use_cubic_im && gp_im_cs) ? (gp_im_cs + (long long)zpair * (n_grid - 1) * 4) : nullptr;
        double p0_coul = K_COUL_DEV / R;
        double re = c_inf * p0_coul + (cs_re ? eval_cs_dev(rho, n_grid, rho_grid, cs_re) : interp_lin_dev(rho, n_grid, rho_grid, tab_re));
        double im = c_inf_im * p0_coul + (cs_im ? eval_cs_dev(rho, n_grid, rho_grid, cs_im) : interp_lin_dev(rho, n_grid, rho_grid, tab_im));
        long long oidx = 2LL * ((long long)c * tot + tid);
        out_K_c128[oidx]     = re;
        out_K_c128[oidx + 1] = im;
    }
}
"""

_FMM_CUDA_MOD = None


def _get_fmm_cuda_mod():
    global _FMM_CUDA_MOD
    if not HAS_CUPY:
        raise RuntimeError(FMM_GPU_REQUIRED_MSG)
    if _FMM_CUDA_MOD is None:
        _FMM_CUDA_MOD = cp.RawModule(code=_FMM_CUDA_SRC, options=("--std=c++14",))
    return _FMM_CUDA_MOD


# ============================================================================
# Chebyshev Interpolation & Transfer Matrices
# ============================================================================
def cheb_nodes_1d(p: int) -> np.ndarray:
    k = np.arange(p, dtype=np.float64)
    return np.cos((2.0 * k + 1.0) * np.pi / (2.0 * p))


def cheb_interp_1d(x: np.ndarray, t_nodes: np.ndarray) -> np.ndarray:
    """Evaluate S_k(x) for k=0..p-1 via Chebyshev polynomials T_n. Output shape (len(x), p)."""
    x = np.asarray(x, dtype=np.float64)
    p = len(t_nodes)
    M = len(x)
    if M == 0:
        return np.zeros((0, p), dtype=np.float64)
    T_x = np.empty((p, M), dtype=np.float64)
    T_t = np.empty((p, p), dtype=np.float64)
    T_x[0] = 1.0
    T_t[0] = 1.0
    if p > 1:
        T_x[1] = x
        T_t[1] = t_nodes
        for n in range(2, p):
            T_x[n] = 2.0 * x * T_x[n - 1] - T_x[n - 2]
            T_t[n] = 2.0 * t_nodes * T_t[n - 1] - T_t[n - 2]
    S = np.full((M, p), 1.0 / p, dtype=np.float64)
    if p > 1:
        S += (2.0 / p) * (T_x[1:].T @ T_t[1:])
    return S


def cheb_m2m_matrices(p: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build 4 child->parent 2D Chebyshev M2M matrices T_child[q] of shape (p^2, p^2).
    Quadrant q = 2*qx + qy where qx, qy in {0, 1} corresponds to child center shift
    (-0.5 if qx==0 else +0.5, -0.5 if qy==0 else +0.5) in parent [-1, 1]^2 coordinates.
    """
    t = cheb_nodes_1d(p)
    r = p * p
    T_child = np.empty((4, r, r), dtype=np.float64)
    for qx in (0, 1):
        sx = -0.5 if qx == 0 else 0.5
        Ex = cheb_interp_1d(0.5 * t + sx, t)
        for qy in (0, 1):
            sy = -0.5 if qy == 0 else 0.5
            Ey = cheb_interp_1d(0.5 * t + sy, t)
            q = 2 * qx + qy
            T2 = np.einsum("ca,db->abcd", Ex, Ey).reshape(r, r)
            T_child[q] = np.ascontiguousarray(T2, dtype=np.float64)
    return t, T_child


# ============================================================================
# Adaptive Multilevel 2D Quadtree with Exact Multilevel Completeness
# ============================================================================
class _QBox:
    __slots__ = (
        "level", "ix", "iy", "cx", "cy", "h", "parent", "quad", "children",
        "direct_elems", "dir_lo", "dir_hi", "sub_lo", "sub_hi",
        "active_zs", "z_slot", "box_id",
    )

    def __init__(self, level: int, ix: int, iy: int, cx: float, cy: float, h: float,
                 parent: Optional["_QBox"] = None, quad: int = 0):
        self.level = level
        self.ix = ix
        self.iy = iy
        self.cx = cx
        self.cy = cy
        self.h = h
        self.parent = parent
        self.quad = quad
        self.children: List["_QBox"] = []
        self.direct_elems: np.ndarray = np.empty(0, dtype=np.int32)
        self.dir_lo = 0
        self.dir_hi = 0
        self.sub_lo = 0
        self.sub_hi = 0
        self.active_zs: List[int] = []
        self.z_slot: Dict[int, int] = {}
        self.box_id = -1


@dataclass
class LevelPlan:
    level: int
    h: float
    n_slots: int
    slice_slot: np.ndarray
    slice_lo: np.ndarray
    slice_hi: np.ndarray
    m2m_p_ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    m2m_c_slot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    m2m_c_quad: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    l2l_p_slot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    l2l_c_quad: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    # Uncompressed slot-level M2L (v1.0 compatibility / ablation)
    m2l_row_ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    m2l_src_slot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    m2l_ker_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    uniq_zt: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    uniq_zs: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    uniq_dx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    uniq_dy: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    # FMM v2.0 Box-level cross-layer M2L SVD structures
    n_boxes: int = 0
    active_z_lv: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    box_slot_ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    box_slot_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    box_slot_zloc: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    slot_box_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    slot_z_local: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    canon_dx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    canon_dy: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bm2l_row_ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    bm2l_src_box: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bm2l_shift_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bm2l_is_trans: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))


class FMMQuadtree2D:
    """
    Adaptive multilevel 2D quadtree with:
      - DFS-contiguous permutation `perm` / `inv_perm`
      - Upper-triangular contiguous P2P blocks (including diagonal leaf blocks)
      - Level-by-level active (box, z) slots, M2M/L2L maps, slot-level M2L CSR lists,
        AND v2.0 box-level canonical half-plane M2L CSR lists for cross-layer M2L SVD!
    """
    def __init__(
        self,
        xy: np.ndarray,
        elem_diam: np.ndarray,
        zids: np.ndarray,
        atomic_id: Optional[np.ndarray] = None,
        leaf_size: int = 64,
        max_level: int = 10,
        diam_ratio: float = 0.75,
        build_slot_m2l: bool = True,
    ):
        xy = np.asarray(xy, dtype=np.float64)
        elem_diam = np.asarray(elem_diam, dtype=np.float64)
        zids = np.asarray(zids, dtype=np.int32)
        N = len(xy)
        self.n = N
        self.leaf_size = int(leaf_size)
        self.max_level = int(max_level)
        self.build_slot_m2l = bool(build_slot_m2l)

        if N == 0:
            self.perm = np.zeros(0, dtype=np.int32)
            self.inv_perm = np.zeros(0, dtype=np.int32)
            self.n_levels = 0
            self.levels: List[LevelPlan] = []
            self.p2p_row_off = np.zeros(0, dtype=np.int32)
            self.p2p_col_off = np.zeros(0, dtype=np.int32)
            self.p2p_m = np.zeros(0, dtype=np.int32)
            self.p2p_n = np.zeros(0, dtype=np.int32)
            self.p2p_data_off = np.zeros(0, dtype=np.int64)
            self.tot_p2p_elems = 0
            self.diag_p2p_indices = np.zeros(0, dtype=np.int32)
            self.elem_box_cx = np.zeros(0, dtype=np.float64)
            self.elem_box_cy = np.zeros(0, dtype=np.float64)
            self.elem_box_h = np.zeros(0, dtype=np.float64)
            self.n_m2l_pairs = 0
            self.n_uniq_m2l = 0
            self.n_bm2l_pairs = 0
            self.n_nonleaf_direct = 0
            return

        if atomic_id is not None:
            aid = np.asarray(atomic_id, dtype=np.int64)
            order = np.argsort(aid, kind="mergesort")
            aid_s = aid[order]
            splits = np.flatnonzero(np.diff(aid_s)) + 1
            b_starts = np.concatenate([[0], splits]).astype(np.int32)
            b_ends = np.concatenate([splits, [N]]).astype(np.int32)
            b_counts = (b_ends - b_starts).astype(np.int32)
            n_b = len(b_counts)
            b_xy = np.empty((n_b, 2), dtype=np.float64)
            b_diam = np.empty(n_b, dtype=np.float64)
            xy_s = xy[order]
            d_s = elem_diam[order]
            b_xy[:, 0] = np.add.reduceat(xy_s[:, 0], b_starts) / b_counts
            b_xy[:, 1] = np.add.reduceat(xy_s[:, 1], b_starts) / b_counts
            b_diam[:] = np.maximum.reduceat(d_s, b_starts)
            if np.any(b_counts > 1):
                dx_span = np.maximum.reduceat(xy_s[:, 0], b_starts) - np.minimum.reduceat(xy_s[:, 0], b_starts)
                dy_span = np.maximum.reduceat(xy_s[:, 1], b_starts) - np.minimum.reduceat(xy_s[:, 1], b_starts)
                # P1-18: Bundle bounding diameter covers full element extent + centroid span (keeps loose-tree |u| bounded)
                b_diam = b_diam + np.hypot(dx_span, dy_span)
            bundle_order = order.astype(np.int32)
        else:
            n_b = N
            b_starts = np.arange(N, dtype=np.int32)
            b_ends = b_starts + 1
            b_counts = np.ones(N, dtype=np.int32)
            b_xy = xy
            b_diam = elem_diam
            bundle_order = np.arange(N, dtype=np.int32)

        xmin, ymin = float(np.min(b_xy[:, 0])), float(np.min(b_xy[:, 1]))
        xmax, ymax = float(np.max(b_xy[:, 0])), float(np.max(b_xy[:, 1]))
        span = max(xmax - xmin, ymax - ymin, float(np.max(b_diam)) * 2.0, 1.0e-6)
        L0 = span * 1.02
        cx0 = 0.5 * (xmin + xmax)
        cy0 = 0.5 * (ymin + ymax)
        self.L0 = L0
        self.cx0 = cx0
        self.cy0 = cy0

        root = _QBox(0, 0, 0, cx0, cy0, L0, parent=None, quad=0)
        boxes_by_level: List[List[_QBox]] = [[root]]
        grid_by_level: List[Dict[Tuple[int, int], _QBox]] = [{(0, 0): root}]

        def _expand_bundles(b_idxs: np.ndarray) -> np.ndarray:
            if len(b_idxs) == 0:
                return np.empty(0, dtype=np.int32)
            if atomic_id is None:
                return b_idxs.astype(np.int32)
            parts = [bundle_order[b_starts[bi]:b_ends[bi]] for bi in b_idxs]
            return np.concatenate(parts).astype(np.int32)

        def _build(box: _QBox, b_idxs: np.ndarray):
            tot_cnt = int(np.sum(b_counts[b_idxs]))
            if tot_cnt <= leaf_size or box.level >= max_level:
                box.direct_elems = _expand_bundles(b_idxs)
                return

            h_child = 0.5 * box.h
            stay_mask = b_diam[b_idxs] > (diam_ratio * h_child)
            if np.any(stay_mask):
                stay_b = b_idxs[stay_mask]
                pass_b = b_idxs[~stay_mask]
                box.direct_elems = _expand_bundles(stay_b)
            else:
                pass_b = b_idxs

            if len(pass_b) == 0 or int(np.sum(b_counts[pass_b])) <= leaf_size // 4:
                if len(pass_b) > 0:
                    extra = _expand_bundles(pass_b)
                    box.direct_elems = extra if len(box.direct_elems) == 0 else np.concatenate([box.direct_elems, extra])
                return

            qx = (b_xy[pass_b, 0] >= box.cx).astype(np.int32)
            qy = (b_xy[pass_b, 1] >= box.cy).astype(np.int32)
            qcode = 2 * qx + qy

            nxt_lv = box.level + 1
            while len(boxes_by_level) <= nxt_lv:
                boxes_by_level.append([])
                grid_by_level.append({})

            for q in range(4):
                sub_b = pass_b[qcode == q]
                if len(sub_b) == 0:
                    continue
                qxi = q >> 1
                qyi = q & 1
                c_ix = 2 * box.ix + qxi
                c_iy = 2 * box.iy + qyi
                c_cx = box.cx + (0.25 if qxi else -0.25) * box.h
                c_cy = box.cy + (0.25 if qyi else -0.25) * box.h
                child = _QBox(nxt_lv, c_ix, c_iy, c_cx, c_cy, h_child, parent=box, quad=q)
                box.children.append(child)
                boxes_by_level[nxt_lv].append(child)
                grid_by_level[nxt_lv][(c_ix, c_iy)] = child
                _build(child, sub_b)

        _build(root, np.arange(n_b, dtype=np.int32))
        self.n_levels = len(boxes_by_level)

        perm_chunks: List[np.ndarray] = []
        elem_box_cx = np.empty(N, dtype=np.float64)
        elem_box_cy = np.empty(N, dtype=np.float64)
        elem_box_h = np.empty(N, dtype=np.float64)
        cursor = [0]
        nonleaf_direct = [0]

        def _dfs_assign(box: _QBox):
            box.sub_lo = cursor[0]
            box.dir_lo = cursor[0]
            if len(box.direct_elems) > 0:
                if len(box.children) > 0:
                    nonleaf_direct[0] += len(box.direct_elems)
                de = box.direct_elems
                ord_z = np.argsort(zids[de], kind="mergesort")
                de_sorted = de[ord_z]
                perm_chunks.append(de_sorted)
                lo = cursor[0]
                hi = lo + len(de_sorted)
                elem_box_cx[lo:hi] = box.cx
                elem_box_cy[lo:hi] = box.cy
                elem_box_h[lo:hi] = box.h
                cursor[0] = hi
            box.dir_hi = cursor[0]

            z_set = set()
            if len(box.direct_elems) > 0:
                z_set.update(int(z) for z in np.unique(zids[box.direct_elems]))
            for ch in box.children:
                _dfs_assign(ch)
                z_set.update(ch.active_zs)
            box.sub_hi = cursor[0]
            box.active_zs = sorted(z_set)

        _dfs_assign(root)
        self.n_nonleaf_direct = int(nonleaf_direct[0])
        self.perm = np.concatenate(perm_chunks).astype(np.int32)
        self.inv_perm = np.empty(N, dtype=np.int32)
        self.inv_perm[self.perm] = np.arange(N, dtype=np.int32)
        self.elem_box_cx = elem_box_cx
        self.elem_box_cy = elem_box_cy
        self.elem_box_h = elem_box_h

        # Build upper-triangular P2P blocks (guaranteed exact completeness & zero overlap!)
        p2p_r, p2p_c, p2p_m, p2p_n = [], [], [], []
        diag_indices = []
        for lv in range(self.n_levels):
            g_lv = grid_by_level[lv]
            for boxA in boxes_by_level[lv]:
                dir_cnt_A = boxA.dir_hi - boxA.dir_lo
                if dir_cnt_A == 0:
                    continue
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        boxB = g_lv.get((boxA.ix + dx, boxA.iy + dy))
                        if boxB is None:
                            continue
                        dir_cnt_B = boxB.dir_hi - boxB.dir_lo
                        if dir_cnt_B > 0 and boxA.dir_lo <= boxB.dir_lo:
                            if boxA is boxB:
                                diag_indices.append(len(p2p_r))
                            p2p_r.append(boxA.dir_lo)
                            p2p_c.append(boxB.dir_lo)
                            p2p_m.append(dir_cnt_A)
                            p2p_n.append(dir_cnt_B)
                        desc_cnt_B = boxB.sub_hi - boxB.dir_hi
                        if desc_cnt_B > 0:
                            ra, ca, ma, na = boxA.dir_lo, boxB.dir_hi, dir_cnt_A, desc_cnt_B
                            if ra > ca:
                                ra, ca, ma, na = ca, ra, na, ma
                            p2p_r.append(ra)
                            p2p_c.append(ca)
                            p2p_m.append(ma)
                            p2p_n.append(na)

        self.p2p_row_off = np.array(p2p_r, dtype=np.int32)
        self.p2p_col_off = np.array(p2p_c, dtype=np.int32)
        self.p2p_m = np.array(p2p_m, dtype=np.int32)
        self.p2p_n = np.array(p2p_n, dtype=np.int32)
        self.diag_p2p_indices = np.array(diag_indices, dtype=np.int32)
        n_p2p = len(self.p2p_row_off)
        self.p2p_data_off = np.zeros(n_p2p, dtype=np.int64)
        if n_p2p > 1:
            self.p2p_data_off[1:] = np.cumsum(self.p2p_m[:-1].astype(np.int64) * self.p2p_n[:-1].astype(np.int64))
        self.tot_p2p_elems = int(np.sum(self.p2p_m.astype(np.int64) * self.p2p_n.astype(np.int64)))

        # Build LevelPlans for levels 2..n_levels-1 (both slot-level & v2.0 box-level!)
        zids_perm = zids[self.perm]
        self.levels: List[LevelPlan] = []
        for lv in range(self.n_levels):
            h_lv = self.L0 / (2.0 ** lv)
            if lv < 2:
                self.levels.append(LevelPlan(
                    level=lv, h=h_lv, n_slots=0,
                    slice_slot=np.zeros(0, dtype=np.int32),
                    slice_lo=np.zeros(0, dtype=np.int32),
                    slice_hi=np.zeros(0, dtype=np.int32),
                ))
                continue

            lv_boxes = boxes_by_level[lv]
            n_boxes = len(lv_boxes)
            lv_z_set = set()
            for bi, box in enumerate(lv_boxes):
                box.box_id = bi
                lv_z_set.update(box.active_zs)
            active_z_lv = np.array(sorted(lv_z_set), dtype=np.int32)
            z_to_loc = {int(zv): li for li, zv in enumerate(active_z_lv)}

            slot_cnt = 0
            sl_slot, sl_lo, sl_hi = [], [], []
            box_slot_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
            box_slot_id: List[int] = []
            box_slot_zloc: List[int] = []
            slot_box_id: List[int] = []
            slot_z_local: List[int] = []

            for bi, box in enumerate(lv_boxes):
                for z in box.active_zs:
                    box.z_slot[z] = slot_cnt
                    zloc = z_to_loc[z]
                    box_slot_id.append(slot_cnt)
                    box_slot_zloc.append(zloc)
                    slot_box_id.append(bi)
                    slot_z_local.append(zloc)
                    slot_cnt += 1
                box_slot_ptr[bi + 1] = len(box_slot_id)
                if box.dir_hi > box.dir_lo:
                    z_sub = zids_perm[box.dir_lo:box.dir_hi]
                    chg = np.flatnonzero(np.diff(z_sub)) + 1
                    starts = np.concatenate([[0], chg])
                    ends = np.concatenate([chg, [len(z_sub)]])
                    for s0, s1 in zip(starts, ends):
                        zv = int(z_sub[s0])
                        sl_slot.append(box.z_slot[zv])
                        sl_lo.append(box.dir_lo + int(s0))
                        sl_hi.append(box.dir_lo + int(s1))

            plan = LevelPlan(
                level=lv, h=h_lv, n_slots=slot_cnt,
                slice_slot=np.array(sl_slot, dtype=np.int32),
                slice_lo=np.array(sl_lo, dtype=np.int32),
                slice_hi=np.array(sl_hi, dtype=np.int32),
                n_boxes=n_boxes,
                active_z_lv=active_z_lv,
                box_slot_ptr=box_slot_ptr,
                box_slot_id=np.array(box_slot_id, dtype=np.int32),
                box_slot_zloc=np.array(box_slot_zloc, dtype=np.int32),
                slot_box_id=np.array(slot_box_id, dtype=np.int32),
                slot_z_local=np.array(slot_z_local, dtype=np.int32),
            )

            if lv >= 3:
                n_par = self.levels[lv - 1].n_slots
                p_children: List[List[Tuple[int, int]]] = [[] for _ in range(n_par)]
                l2l_ps = np.empty(slot_cnt, dtype=np.int32)
                l2l_q = np.empty(slot_cnt, dtype=np.int32)
                for box in lv_boxes:
                    pbox = box.parent
                    q = box.quad
                    for z, c_sl in box.z_slot.items():
                        p_sl = pbox.z_slot[z]
                        p_children[p_sl].append((c_sl, q))
                        l2l_ps[c_sl] = p_sl
                        l2l_q[c_sl] = q
                ptr = np.zeros(n_par + 1, dtype=np.int32)
                c_sl_list, c_q_list = [], []
                for p_sl, chs in enumerate(p_children):
                    for c_sl, q in chs:
                        c_sl_list.append(c_sl)
                        c_q_list.append(q)
                    ptr[p_sl + 1] = len(c_sl_list)
                plan.m2m_p_ptr = ptr
                plan.m2m_c_slot = np.array(c_sl_list, dtype=np.int32)
                plan.m2m_c_quad = np.array(c_q_list, dtype=np.int32)
                plan.l2l_p_slot = l2l_ps
                plan.l2l_c_quad = l2l_q

            g_par = grid_by_level[lv - 1]
            # Box-level canonical half-plane interaction list (O(n_boxes), NEVER O(N_z^2)!)
            canon_map: Dict[Tuple[int, int], int] = {}
            c_dx_list, c_dy_list = [], []
            bm2l_ptr = np.zeros(n_boxes + 1, dtype=np.int32)
            bm2l_src, bm2l_sid, bm2l_tr = [], [], []

            # Optional slot-level M2L (for uncompressed v1.0 ablation)
            uniq_map: Dict[Tuple[int, int, int, int], int] = {}
            u_zt, u_zs, u_dx, u_dy = [], [], [], []
            tgt_edges: Optional[List[List[Tuple[int, int]]]] = [[] for _ in range(slot_cnt)] if self.build_slot_m2l else None

            for boxA in lv_boxes:
                pA = boxA.parent
                v_sources: List[Tuple[_QBox, int, int]] = []
                for pdx in (-1, 0, 1):
                    for pdy in (-1, 0, 1):
                        pB = g_par.get((pA.ix + pdx, pA.iy + pdy))
                        if pB is None:
                            continue
                        for boxB in pB.children:
                            dx = boxA.ix - boxB.ix
                            dy = boxA.iy - boxB.iy
                            if max(abs(dx), abs(dy)) >= 2:
                                v_sources.append((boxB, dx, dy))
                for boxB, dx, dy in v_sources:
                    if dx > 0 or (dx == 0 and dy > 0):
                        ckey = (dx, dy)
                        tr = 0
                    else:
                        ckey = (-dx, -dy)
                        tr = 1
                    cid = canon_map.get(ckey)
                    if cid is None:
                        cid = len(c_dx_list)
                        canon_map[ckey] = cid
                        c_dx_list.append(ckey[0])
                        c_dy_list.append(ckey[1])
                    bm2l_src.append(boxB.box_id)
                    bm2l_sid.append(cid)
                    bm2l_tr.append(tr)
                bm2l_ptr[boxA.box_id + 1] = len(bm2l_src)

                if tgt_edges is not None and v_sources:
                    for zt, t_sl in boxA.z_slot.items():
                        edges = tgt_edges[t_sl]
                        for boxB, dx, dy in v_sources:
                            for zs, s_sl in boxB.z_slot.items():
                                key = (zt, zs, dx, dy)
                                kid = uniq_map.get(key)
                                if kid is None:
                                    kid = len(u_zt)
                                    uniq_map[key] = kid
                                    u_zt.append(zt); u_zs.append(zs)
                                    u_dx.append(dx); u_dy.append(dy)
                                edges.append((s_sl, kid))

            plan.canon_dx = np.array(c_dx_list, dtype=np.int32)
            plan.canon_dy = np.array(c_dy_list, dtype=np.int32)
            plan.bm2l_row_ptr = bm2l_ptr
            plan.bm2l_src_box = np.array(bm2l_src, dtype=np.int32)
            plan.bm2l_shift_id = np.array(bm2l_sid, dtype=np.int32)
            plan.bm2l_is_trans = np.array(bm2l_tr, dtype=np.uint8)

            if tgt_edges is not None:
                m2l_ptr = np.zeros(slot_cnt + 1, dtype=np.int32)
                m2l_src, m2l_kid = [], []
                for t_sl, edges in enumerate(tgt_edges):
                    for s_sl, kid in edges:
                        m2l_src.append(s_sl)
                        m2l_kid.append(kid)
                    m2l_ptr[t_sl + 1] = len(m2l_src)
                plan.m2l_row_ptr = m2l_ptr
                plan.m2l_src_slot = np.array(m2l_src, dtype=np.int32)
                plan.m2l_ker_id = np.array(m2l_kid, dtype=np.int32)
                plan.uniq_zt = np.array(u_zt, dtype=np.int32)
                plan.uniq_zs = np.array(u_zs, dtype=np.int32)
                plan.uniq_dx = np.array(u_dx, dtype=np.int32)
                plan.uniq_dy = np.array(u_dy, dtype=np.int32)
            self.levels.append(plan)

        self.n_m2l_pairs = sum(len(lv.m2l_src_slot) for lv in self.levels)
        self.n_uniq_m2l = sum(len(lv.uniq_zt) for lv in self.levels)
        self.n_bm2l_pairs = sum(len(lv.bm2l_src_box) for lv in self.levels)

        # Compact topology-only tree snapshot for exact sibling/parent P2P preconditioner coalescing
        def _pack_tree_node(box: _QBox):
            return (box.dir_lo, box.dir_hi, box.sub_lo, box.sub_hi, tuple(_pack_tree_node(ch) for ch in box.children))

        self._precond_root = _pack_tree_node(root)
        self._precond_plan_cache: Dict[int, Dict] = {}

    def get_coalesced_precond_plan(self, target_size: int = 80) -> Dict:
        """
        Build (and cache) an exact P2P block-coalescing partition of [0..N) up to `target_size`.
        Theorem: Every parent box's `direct_elems` has exact P2P blocks to all its descendants,
        and all 4 sibling children of a parent satisfy |dx|<=1, |dy|<=1 (mutually 1-ring P2P).
        Coalescing tiny quadtree leaves + parent non-leaf direct elements into ~64-96 DOF spatial
        blocks guarantees 100% exact matrix entries already present in `p2p_c128` (zero missing
        entries, zero extra FMM eval, zero extra VRAM) while matching H-ACA KD-tree preconditioner strength!
        """
        ts = max(16, int(target_size))
        cached = self._precond_plan_cache.get(ts)
        if cached is not None:
            return cached

        if self.n == 0:
            plan = {"n_groups": 0, "group_perm_idx": [], "group_sizes": [], "copy_ops": []}
            self._precond_plan_cache[ts] = plan
            return plan

        raw_groups: List[List[Tuple[int, int]]] = []

        def _flush_chunks(chunks: List[Tuple[int, int]]):
            cur: List[Tuple[int, int]] = []
            cur_sz = 0
            for lo, hi in chunks:
                pos = lo
                while pos < hi:
                    rem = hi - pos
                    if rem >= ts:
                        if cur:
                            raw_groups.append(cur)
                            cur, cur_sz = [], 0
                        raw_groups.append([(pos, pos + ts)])
                        pos += ts
                    else:
                        if cur_sz + rem > ts and cur:
                            raw_groups.append(cur)
                            cur, cur_sz = [], 0
                        cur.append((pos, hi))
                        cur_sz += rem
                        pos = hi
            if cur:
                raw_groups.append(cur)

        def _walk(nd):
            d_lo, d_hi, s_lo, s_hi, chs = nd
            if not chs:
                if d_hi > d_lo:
                    _flush_chunks([(d_lo, d_hi)])
                return
            all_leaf_ch = all(len(c[4]) == 0 for c in chs)
            if all_leaf_ch and (s_hi - s_lo) <= ts:
                if s_hi > s_lo:
                    raw_groups.append([(s_lo, s_hi)])
                return
            local_chunks: List[Tuple[int, int]] = []
            if d_hi > d_lo:
                local_chunks.append((d_lo, d_hi))
            for ch in chs:
                if len(ch[4]) == 0:
                    if ch[1] > ch[0]:
                        local_chunks.append((ch[0], ch[1]))
                else:
                    _walk(ch)
            if local_chunks:
                _flush_chunks(local_chunks)

        _walk(self._precond_root)

        def _build_copy_plan(groups_spec: List[List[Tuple[int, int]]]):
            grp_id = np.full(self.n, -1, dtype=np.int32)
            loc_pos = np.empty(self.n, dtype=np.int32)
            perm_idx_list: List[np.ndarray] = []
            sizes: List[int] = []
            for gi, ivs in enumerate(groups_spec):
                parts = []
                cur = 0
                for lo, hi in ivs:
                    ln = hi - lo
                    grp_id[lo:hi] = gi
                    loc_pos[lo:hi] = np.arange(cur, cur + ln, dtype=np.int32)
                    parts.append(np.arange(lo, hi, dtype=np.int32))
                    cur += ln
                perm_idx_list.append(np.concatenate(parts) if len(parts) > 1 else parts[0])
                sizes.append(cur)

            # Map each P2P block b into contiguous (row_run, col_run) scatter ops for its matching group(s)
            copy_ops: List[List[Tuple[int, int, int, int, int, int, int, bool]]] = [[] for _ in range(len(groups_spec))]
            filled = np.zeros(len(groups_spec), dtype=np.int64)
            n_p2p = len(self.p2p_row_off)
            for b in range(n_p2p):
                r0 = int(self.p2p_row_off[b]); c0 = int(self.p2p_col_off[b])
                m = int(self.p2p_m[b]); n = int(self.p2p_n[b])
                rg = grp_id[r0:r0 + m]
                cg = grp_id[c0:c0 + n]
                u_rg = np.unique(rg)
                if len(u_rg) == 1:
                    g = int(u_rg[0])
                    if g < 0:
                        continue
                    c_hits = np.flatnonzero(cg == g)
                    if len(c_hits) == 0:
                        continue
                    common_gs = [g]
                else:
                    u_cg = np.unique(cg)
                    common_gs = [int(g) for g in np.intersect1d(u_rg, u_cg) if g >= 0]
                if not common_gs:
                    continue
                diag_blk = (r0 == c0)
                for g in common_gs:
                    rs = np.flatnonzero(rg == g)
                    cs = np.flatnonzero(cg == g)
                    # Split rs / cs into contiguous runs (almost always 1 run each!)
                    r_splits = np.flatnonzero(np.diff(rs) != 1) + 1
                    r_runs = np.split(rs, r_splits) if len(r_splits) else [rs]
                    c_splits = np.flatnonzero(np.diff(cs) != 1) + 1
                    c_runs = np.split(cs, c_splits) if len(c_splits) else [cs]
                    for rr in r_runs:
                        rs0, rs1 = int(rr[0]), int(rr[-1]) + 1
                        lr0 = int(loc_pos[r0 + rs0])
                        rlen = rs1 - rs0
                        for cc in c_runs:
                            cs0, cs1 = int(cc[0]), int(cc[-1]) + 1
                            lc0 = int(loc_pos[c0 + cs0])
                            clen = cs1 - cs0
                            copy_ops[g].append((b, rs0, rs1, cs0, cs1, lr0, lc0, not diag_blk))
                            filled[g] += (rlen * clen) if diag_blk else (2 * rlen * clen)
            return perm_idx_list, sizes, copy_ops, filled

        perm_idx_list, sizes, copy_ops, filled = _build_copy_plan(raw_groups)
        # Defensive exactness check: verify 100% of every coalesced block is backed by exact P2P entries!
        need_fix = any(int(filled[g]) < sizes[g] * sizes[g] for g in range(len(raw_groups)))
        if need_fix:
            fixed_groups: List[List[Tuple[int, int]]] = []
            for g, ivs in enumerate(raw_groups):
                if int(filled[g]) >= sizes[g] * sizes[g]:
                    fixed_groups.append(ivs)
                else:
                    for iv in ivs:
                        fixed_groups.append([iv])
            perm_idx_list, sizes, copy_ops, filled = _build_copy_plan(fixed_groups)

        plan = {
            "n_groups": len(perm_idx_list),
            "group_perm_idx": perm_idx_list,
            "group_sizes": sizes,
            "copy_ops": copy_ops,
        }
        self._precond_plan_cache[ts] = plan
        return plan

    def assemble_coalesced_diag_blocks(self, p2p_c128_cpu: np.ndarray, target_size: int = 80) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Assemble exact dense coalesced diagonal blocks (in permuted space) from `p2p_c128_cpu`."""
        plan = self.get_coalesced_precond_plan(target_size=target_size)
        n_grp = plan["n_groups"]
        blocks: List[np.ndarray] = []
        p_m = self.p2p_m
        p_n = self.p2p_n
        p_doff = self.p2p_data_off
        for g in range(n_grp):
            sz = plan["group_sizes"][g]
            B = np.zeros((sz, sz), dtype=np.complex128)
            for b, rs0, rs1, cs0, cs1, lr0, lc0, mirror in plan["copy_ops"][g]:
                m = int(p_m[b]); n = int(p_n[b]); off = int(p_doff[b])
                sub = p2p_c128_cpu[off:off + m * n].reshape(m, n)[rs0:rs1, cs0:cs1]
                rlen = rs1 - rs0; clen = cs1 - cs0
                B[lr0:lr0 + rlen, lc0:lc0 + clen] = sub
                if mirror:
                    B[lc0:lc0 + clen, lr0:lr0 + rlen] = sub.T
            blocks.append(B)
        return blocks, plan["group_perm_idx"]


def compute_fmm_kh_max(tree: FMMQuadtree2D, f_max_hz: float, eps_max: float = 11.7) -> float:
    """P1-17: Maximum electrical box size k*h across active M2L levels (level >= 2)."""
    if f_max_hz <= 0.0 or tree.n_levels <= 2:
        return 0.0
    k_eff = (2.0 * math.pi * float(f_max_hz) / 299792458.0) * math.sqrt(max(float(eps_max), 1.0))
    kh_max = 0.0
    for lv in tree.levels:
        if lv.level >= 2 and (len(lv.canon_dx) > 0 or len(lv.uniq_zt) > 0):
            kh_max = max(kh_max, k_eff * float(lv.h))
    return float(kh_max)


def select_fmm_p_ord_for_kh(
    base_p_ord: int,
    L0_est: float,
    f_max_hz: float,
    eps_max: float = 11.7,
    auto_p_ord: bool = True,
) -> Tuple[int, float]:
    """
    P1-17: Estimate level-2 electrical box size k*h_lv2 = k * (L0 / 4) and auto-upgrade
    Chebyshev order p_ord when k*h enters the oscillatory regime (> 1.5 -> p=5, > 3.0 -> p=6).
    """
    if f_max_hz <= 0.0 or L0_est <= 0.0:
        return int(base_p_ord), 0.0
    k_eff = (2.0 * math.pi * float(f_max_hz) / 299792458.0) * math.sqrt(max(float(eps_max), 1.0))
    kh_est = k_eff * (0.25 * float(L0_est))
    eff_p = int(base_p_ord)
    if auto_p_ord:
        if kh_est > 3.0:
            eff_p = max(eff_p, 6)
        elif kh_est > 1.5:
            eff_p = max(eff_p, 5)
    return eff_p, float(kh_est)


# ============================================================================
# GPU 2-Stage Cross-Layer Tucker + Per-Shift Canonical Half-Plane M2L SVD
# ============================================================================
def _compress_m2l_level_gpu(
    K_full: cp.ndarray,  # (n_canon, D, D) complex128
    m2l_svd_tol: float,
    n_z_lv: int,
    r_node: int,
) -> Dict:
    """
    2-stage GPU SVD compression of canonical half-plane multi-layer M2L kernels:
      Stage A: Shared real orthonormal basis Q_l (D x R_l) from symmetric Gram matrix
               G = sum_c (Re(K)Re(K)^T + Im(K)Im(K)^T + Re(K)^T Re(K) + Im(K)^T Im(K)).
               Collapses O(N_z^2) vertical layers into R_l << N_z * r modes with EXACT
               complex symmetry (Q_l^T K_{-d} Q_l = (Q_l^T K_{+d} Q_l)^T)!
      Stage B: Batched per-shift truncated SVD K_core[c] = A_c^T @ B_c (rank k_c <= R_l)
               for additional 2x-4x VRAM & FLOP savings when beneficial.
    """
    n_canon, D, _ = K_full.shape
    raw_full_bytes = int(2 * n_canon * D * D * 16)  # equivalent uncompressed (+/-d) bytes

    # Stage A: Real symmetric Gram matrix eigendecomposition (D x D, ~0.1 ms on GPU)
    Kr = K_full.real
    Ki = K_full.imag
    G = (
        cp.einsum("cij,ckj->ik", Kr, Kr)
        + cp.einsum("cij,ckj->ik", Ki, Ki)
        + cp.einsum("cji,cjk->ik", Kr, Kr)
        + cp.einsum("cji,cjk->ik", Ki, Ki)
    )
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = cp.linalg.eigh(G)
    lam_max = float(eigvals[-1])
    if lam_max <= 0.0:
        R_l = 1
    else:
        thresh = (0.20 * m2l_svd_tol) ** 2 * lam_max
        R_l = max(1, int(cp.sum(eigvals >= thresh)))
    Q_l = cp.ascontiguousarray(eigvecs[:, D - R_l:], dtype=cp.float64)  # (D, R_l)
    # Reshape as (n_z_lv, r_node, R_l) for compress/decompress kernels
    Q_l_3d = Q_l.reshape(n_z_lv, r_node, R_l)

    # Project all canonical shifts into compressed basis: K_core[c] = Q_l^T @ K_full[c] @ Q_l
    K_core = cp.ascontiguousarray(cp.einsum("ai,cab,bj->cij", Q_l, K_full, Q_l), dtype=cp.complex128)
    del G, eigvals, eigvecs, Kr, Ki

    # Stage B: Batched per-shift truncated SVD on K_core (n_canon, R_l, R_l)
    use_factored = False
    svd_pack: Dict = {
        "mode": "core",
        "D": int(D),
        "R_l": int(R_l),
        "n_canon": int(n_canon),
        "Q_g": Q_l_3d,
        "raw_m2l_bytes": raw_full_bytes,
    }

    if R_l >= 8:
        U_all, S_all, Vh_all = cp.linalg.svd(K_core, full_matrices=False)
        S_cpu = cp.asnumpy(S_all)
        ranks = np.ones(n_canon, dtype=np.int32)
        tol2 = (0.50 * m2l_svd_tol) ** 2
        for c in range(n_canon):
            sc = S_cpu[c]
            frob2 = float(np.sum(sc * sc))
            if frob2 <= 0.0:
                ranks[c] = 1
                continue
            tail2 = np.cumsum((sc[::-1]) ** 2)[::-1]
            # tail2[k] = sum_{j>=k} sc[j]^2 for k < R_l
            k_sel = R_l
            for k in range(1, R_l):
                if tail2[k] <= tol2 * frob2:
                    k_sel = k
                    break
            ranks[c] = k_sel

        tot_k = int(np.sum(ranks))
        svd_elems = 2 * tot_k * R_l
        core_elems = n_canon * R_l * R_l
        if svd_elems < int(0.88 * core_elems):
            use_factored = True
            offs = np.zeros(n_canon, dtype=np.int32)
            if n_canon > 1:
                offs[1:] = np.cumsum(ranks[:-1])
            svd_A = cp.empty((tot_k, R_l), dtype=cp.complex128)
            svd_B = cp.empty((tot_k, R_l), dtype=cp.complex128)
            sqrt_S = cp.sqrt(cp.maximum(S_all, 0.0))
            # Pack A_c = (U_c[:, :k_c] * sqrt(s)).T -> (k_c, R_l), B_c = Vh_c[:k_c, :] * sqrt(s)[:, None] -> (k_c, R_l)
            for c in range(n_canon):
                kc = int(ranks[c])
                o0 = int(offs[c])
                ss = sqrt_S[c, :kc]
                svd_A[o0:o0 + kc, :] = U_all[c, :, :kc].T * ss[:, None]
                svd_B[o0:o0 + kc, :] = Vh_all[c, :kc, :] * ss[:, None]
            svd_pack.update({
                "mode": "svd",
                "avg_rank": float(np.mean(ranks)),
                "max_rank": int(np.max(ranks)),
                "svd_rank_g": cp.asarray(ranks),
                "svd_off_g": cp.asarray(offs),
                "svd_A_g": svd_A,
                "svd_B_g": svd_B,
                "data_bytes": int(Q_l_3d.nbytes + svd_A.nbytes + svd_B.nbytes + ranks.nbytes * 2),
            })
        del U_all, S_all, Vh_all

    if not use_factored:
        svd_pack.update({
            "mode": "core",
            "avg_rank": float(R_l),
            "max_rank": int(R_l),
            "K_core_g": K_core,
            "data_bytes": int(Q_l_3d.nbytes + K_core.nbytes),
        })
    else:
        del K_core

    return svd_pack


# ============================================================================
# GPU FMM Operator Container (Drop-in Compatible with HMatrixGPU)
# ============================================================================
class _FMMPartView:
    """Lightweight HMatrixGPU.part-compatible view over FMMQuadtree2D's P2P partition."""
    __slots__ = (
        "n", "perm", "inv_perm", "n_near", "n_far",
        "n_row_off", "n_col_off", "n_m", "n_n", "n_data_off", "diag_near_indices",
        "f_row_off", "f_col_off", "f_m", "f_n",
    )

    def __init__(self, tree: FMMQuadtree2D):
        self.n = tree.n
        self.perm = tree.perm
        self.inv_perm = tree.inv_perm
        self.n_near = len(tree.p2p_row_off)
        self.n_far = 0
        self.n_row_off = tree.p2p_row_off
        self.n_col_off = tree.p2p_col_off
        self.n_m = tree.p2p_m
        self.n_n = tree.p2p_n
        self.n_data_off = tree.p2p_data_off
        self.diag_near_indices = tree.diag_p2p_indices
        self.f_row_off = np.zeros(0, dtype=np.int32)
        self.f_col_off = np.zeros(0, dtype=np.int32)
        self.f_m = np.zeros(0, dtype=np.int32)
        self.f_n = np.zeros(0, dtype=np.int32)


class FMMOperatorGPU:
    """
    GPU-resident 2.5D ML-bbFMM v2.0 operator in quadtree-permuted ordering.
    Supports both uncompressed slot-level M2L (m2l_svd_tol=0) and 2-stage
    Cross-Layer Tucker + Per-Shift Canonical Half-Plane M2L SVD (m2l_svd_tol>0).
    """
    def __init__(
        self,
        tree: FMMQuadtree2D,
        p_ord: int,
        n_vec: int,
        W_g: cp.ndarray,
        T_child_g: cp.ndarray,
        level_gpu: List[Dict],
        m2l_mats_gpu: List[Optional[cp.ndarray]],
        near_c128_cpu: np.ndarray,
        p2p_idx_gpu: Dict[str, cp.ndarray],
        perm_g: cp.ndarray,
        inv_perm_g: cp.ndarray,
        m2l_svd_gpu: Optional[List[Optional[Dict]]] = None,
    ):
        self.tree = tree
        self.part = _FMMPartView(tree)
        self.n = tree.n
        self.p_ord = p_ord
        self.r_node = p_ord * p_ord
        self.n_vec = n_vec
        self.W_g = W_g
        self.T_child_g = T_child_g
        self.level_gpu = level_gpu
        self.m2l_mats_gpu = m2l_mats_gpu
        self.m2l_svd_gpu = m2l_svd_gpu
        self.use_m2l_svd = m2l_svd_gpu is not None and any(x is not None for x in m2l_svd_gpu)
        self.p2p_idx_gpu = p2p_idx_gpu
        self.perm_g = perm_g
        self.inv_perm_g = inv_perm_g

        self.near_g = cp.asarray(near_c128_cpu)
        self._near_cpu_ref = near_c128_cpu

        self.p2p_vram_bytes = int(self.near_g.nbytes + sum(a.nbytes for a in p2p_idx_gpu.values()))
        if self.use_m2l_svd:
            m2l_bytes = sum(int(x["data_bytes"]) for x in m2l_svd_gpu if x is not None)
            raw_m2l_bytes = sum(int(x["raw_m2l_bytes"]) for x in m2l_svd_gpu if x is not None)
            # Only count active box-level & tree indices (exclude unused slot-level M2L arrays)
            _skip_keys = {"m2l_row_ptr", "m2l_src_slot", "m2l_ker_id", "uniq_zt", "uniq_zs", "uniq_dx", "uniq_dy"}
            idx_bytes = sum(
                sum(int(v.nbytes) for k, v in lv.items() if k not in _skip_keys)
                for lv in level_gpu
            )
            svd_levels = [x for x in m2l_svd_gpu if x is not None]
            self.m2l_svd_stats = {
                "enabled": True,
                "raw_m2l_mb": round(raw_m2l_bytes / 1e6, 3),
                "svd_m2l_mb": round(m2l_bytes / 1e6, 3),
                "m2l_compression": round(raw_m2l_bytes / max(m2l_bytes, 1), 2),
                "avg_D": round(float(np.mean([x["D"] for x in svd_levels])), 2) if svd_levels else 0.0,
                "avg_R_l": round(float(np.mean([x["R_l"] for x in svd_levels])), 2) if svd_levels else 0.0,
                "avg_rank": round(float(np.mean([x["avg_rank"] for x in svd_levels])), 2) if svd_levels else 0.0,
                "modes": [x["mode"] for x in svd_levels],
            }
        else:
            m2l_bytes = sum(int(m.nbytes) for m in m2l_mats_gpu if m is not None)
            _skip_keys = {
                "active_z_lv", "box_slot_ptr", "box_slot_id", "box_slot_zloc",
                "slot_box_id", "slot_z_local", "canon_dx", "canon_dy",
                "bm2l_row_ptr", "bm2l_src_box", "bm2l_shift_id", "bm2l_is_trans",
            }
            idx_bytes = sum(
                sum(int(v.nbytes) for k, v in lv.items() if k not in _skip_keys)
                for lv in level_gpu
            )
            self.m2l_svd_stats = {
                "enabled": False,
                "raw_m2l_mb": round(m2l_bytes / 1e6, 3),
                "svd_m2l_mb": round(m2l_bytes / 1e6, 3),
                "m2l_compression": 1.0,
            }

        self.m2l_vram_bytes = int(m2l_bytes)
        self.fmm_vram_bytes = int(self.W_g.nbytes + self.T_child_g.nbytes + m2l_bytes + idx_bytes + perm_g.nbytes * 2)
        self.vram_bytes = self.p2p_vram_bytes + self.fmm_vram_bytes
        self.n_p2p_blocks = len(tree.p2p_row_off)
        self.n_m2l_pairs = tree.n_bm2l_pairs if self.use_m2l_svd else tree.n_m2l_pairs
        self.n_uniq_m2l = tree.n_uniq_m2l
        dense_bytes = self.n * self.n * 16
        self.compression_ratio = dense_bytes / max(self.vram_bytes, 1)
        # Single-slot flat reusable work buffers (eliminates multi-n_ch VRAM leak!)
        self._work_cap_ch: int = 0
        self._work_flat_M: List[Optional[cp.ndarray]] = [None] * tree.n_levels
        self._work_flat_L: List[Optional[cp.ndarray]] = [None] * tree.n_levels
        self._svd_cap_ch: int = 0
        self._svd_flat_Mt: List[Optional[cp.ndarray]] = [None] * tree.n_levels
        self._svd_flat_Lt: List[Optional[cp.ndarray]] = [None] * tree.n_levels

    def _get_work_bufs(self, n_ch: int):
        n_lv = self.tree.n_levels
        r = self.r_node
        if n_ch > self._work_cap_ch:
            self._work_flat_M = [None] * n_lv
            self._work_flat_L = [None] * n_lv
            for lv in range(2, n_lv):
                ns = self.tree.levels[lv].n_slots
                if ns > 0:
                    self._work_flat_M[lv] = cp.empty(ns * r * n_ch, dtype=cp.complex128)
                    self._work_flat_L[lv] = cp.empty(ns * r * n_ch, dtype=cp.complex128)
            self._work_cap_ch = int(n_ch)
        M_bufs: List[Optional[cp.ndarray]] = [None] * n_lv
        L_bufs: List[Optional[cp.ndarray]] = [None] * n_lv
        for lv in range(2, n_lv):
            ns = self.tree.levels[lv].n_slots
            if ns > 0 and self._work_flat_M[lv] is not None:
                sz = ns * r * n_ch
                vM = self._work_flat_M[lv][:sz].reshape(ns, r, n_ch)
                vL = self._work_flat_L[lv][:sz].reshape(ns, r, n_ch)
                vM.fill(0)
                vL.fill(0)
                M_bufs[lv] = vM
                L_bufs[lv] = vL
        return M_bufs, L_bufs

    def _get_svd_work_bufs(self, n_ch: int):
        n_lv = self.tree.n_levels
        if n_ch > self._svd_cap_ch:
            self._svd_flat_Mt = [None] * n_lv
            self._svd_flat_Lt = [None] * n_lv
            for lv in range(2, n_lv):
                sp = self.m2l_svd_gpu[lv] if self.m2l_svd_gpu is not None else None
                nb = self.tree.levels[lv].n_boxes
                if sp is not None and nb > 0:
                    R_l = sp["R_l"]
                    self._svd_flat_Mt[lv] = cp.empty(nb * R_l * n_ch, dtype=cp.complex128)
                    self._svd_flat_Lt[lv] = cp.empty(nb * R_l * n_ch, dtype=cp.complex128)
            self._svd_cap_ch = int(n_ch)
        Mt_bufs: List[Optional[cp.ndarray]] = [None] * n_lv
        Lt_bufs: List[Optional[cp.ndarray]] = [None] * n_lv
        for lv in range(2, n_lv):
            sp = self.m2l_svd_gpu[lv] if self.m2l_svd_gpu is not None else None
            nb = self.tree.levels[lv].n_boxes
            if sp is not None and nb > 0 and self._svd_flat_Mt[lv] is not None:
                R_l = sp["R_l"]
                sz = nb * R_l * n_ch
                Mt_bufs[lv] = self._svd_flat_Mt[lv][:sz].reshape(nb, R_l, n_ch)
                Lt_bufs[lv] = self._svd_flat_Lt[lv][:sz].reshape(nb, R_l, n_ch)
        return Mt_bufs, Lt_bufs

    def release_work_buffers(self) -> None:
        """Release transient GPU multipole/local scratch buffers (e.g. before GMRES fallback)."""
        n_lv = self.tree.n_levels
        self._work_flat_M = [None] * n_lv
        self._work_flat_L = [None] * n_lv
        self._svd_flat_Mt = [None] * n_lv
        self._svd_flat_Lt = [None] * n_lv
        self._work_cap_ch = 0
        self._svd_cap_ch = 0

    def matvec_perm(self, X_perm: cp.ndarray, out_perm: Optional[cp.ndarray] = None) -> cp.ndarray:
        """Compute Y = A_fmm @ X in quadtree-permuted ordering. X_perm shape (N, nrhs) complex128."""
        assert X_perm.dtype == cp.complex128 and X_perm.ndim == 2
        nrhs = X_perm.shape[1]
        if out_perm is None:
            Y = cp.zeros((self.n, nrhs), dtype=cp.complex128)
        else:
            Y = out_perm
            Y.fill(0)
        if self.n == 0:
            return Y

        mod = _get_fmm_cuda_mod()
        r = self.r_node
        n_ch = self.n_vec * nrhs
        n_lv = self.tree.n_levels

        # Stage 0: Tiled Multi-RHS Symmetric P2P near-field (FP64)
        if self.n_p2p_blocks > 0:
            k_p2p = mod.get_function("fmm_p2p_sym_matvec_fp64")
            k_p2p((self.n_p2p_blocks,), (128,), (
                np.int32(self.n_p2p_blocks), np.int32(nrhs),
                self.p2p_idx_gpu["row_off"], self.p2p_idx_gpu["col_off"],
                self.p2p_idx_gpu["m"], self.p2p_idx_gpu["n"], self.p2p_idx_gpu["data_off"],
                self.near_g.view(cp.float64),
                X_perm.view(cp.float64), Y.view(cp.float64),
            ))

        if n_lv <= 2:
            return Y

        M_bufs, L_bufs = self._get_work_bufs(n_ch)

        # Stage 1: P2M
        k_p2m = mod.get_function("fmm_p2m_fp64")
        for lv in range(2, n_lv):
            n_sl = len(self.tree.levels[lv].slice_slot)
            if n_sl > 0:
                lg = self.level_gpu[lv]
                k_p2m((n_sl, n_ch), (r,), (
                    np.int32(n_sl), np.int32(r), np.int32(nrhs), np.int32(self.n_vec), np.int32(self.n),
                    lg["slice_slot"], lg["slice_lo"], lg["slice_hi"],
                    self.W_g, X_perm.view(cp.float64), M_bufs[lv].view(cp.float64),
                ))

        # Stage 2: M2M (upward pass)
        k_m2m = mod.get_function("fmm_m2m_fp64")
        smem_bytes = 2 * r * 8
        for lv in range(n_lv - 1, 2, -1):
            n_par = self.tree.levels[lv - 1].n_slots
            if n_par > 0 and self.tree.levels[lv].n_slots > 0:
                lg = self.level_gpu[lv]
                k_m2m((n_par, n_ch), (r,), (
                    np.int32(n_par), np.int32(r), np.int32(n_ch),
                    lg["m2m_p_ptr"], lg["m2m_c_slot"], lg["m2m_c_quad"],
                    self.T_child_g,
                    M_bufs[lv].view(cp.float64), M_bufs[lv - 1].view(cp.float64),
                ), shared_mem=smem_bytes)

        # Stage 3: M2L (FMM v2.0 Compressed Cross-Layer Tucker+SVD OR v1.0 Uncompressed Slot CSR)
        if self.use_m2l_svd:
            Mt_bufs, Lt_bufs = self._get_svd_work_bufs(n_ch)
            k_comp = mod.get_function("fmm_m2l_compress_box_fp64")
            k_core = mod.get_function("fmm_m2l_box_core_fp64")
            k_svd = mod.get_function("fmm_m2l_box_svd_fp64")
            k_decomp = mod.get_function("fmm_m2l_decompress_box_fp64")
            for lv in range(2, n_lv):
                sp = self.m2l_svd_gpu[lv]
                nb = self.tree.levels[lv].n_boxes
                ns = self.tree.levels[lv].n_slots
                if sp is None or nb == 0 or ns == 0:
                    continue
                R_l = sp["R_l"]
                lg = self.level_gpu[lv]
                tpb_r = min(256, max(32, ((R_l + 31) // 32) * 32))
                # 3a) Compress M[slot, m, ch] -> M_tilde[box, a, ch]
                k_comp((nb, n_ch), (tpb_r,), (
                    np.int32(nb), np.int32(r), np.int32(R_l), np.int32(n_ch),
                    lg["box_slot_ptr"], lg["box_slot_id"], lg["box_slot_zloc"],
                    sp["Q_g"], M_bufs[lv].view(cp.float64), Mt_bufs[lv].view(cp.float64),
                ))
                # 3b) Box-level compressed M2L with canonical half-plane symmetry
                if sp["mode"] == "svd":
                    k_svd((nb, n_ch), (tpb_r,), (
                        np.int32(nb), np.int32(R_l), np.int32(n_ch),
                        lg["bm2l_row_ptr"], lg["bm2l_src_box"], lg["bm2l_shift_id"], lg["bm2l_is_trans"],
                        sp["svd_rank_g"], sp["svd_off_g"],
                        sp["svd_A_g"].view(cp.float64), sp["svd_B_g"].view(cp.float64),
                        Mt_bufs[lv].view(cp.float64), Lt_bufs[lv].view(cp.float64),
                    ), shared_mem=4 * R_l * 8)
                else:
                    k_core((nb, n_ch), (tpb_r,), (
                        np.int32(nb), np.int32(R_l), np.int32(n_ch),
                        lg["bm2l_row_ptr"], lg["bm2l_src_box"], lg["bm2l_shift_id"], lg["bm2l_is_trans"],
                        sp["K_core_g"].view(cp.float64),
                        Mt_bufs[lv].view(cp.float64), Lt_bufs[lv].view(cp.float64),
                    ), shared_mem=2 * R_l * 8)
                # 3c) Decompress L_tilde[box, a, ch] -> L[slot, m, ch]
                k_decomp((ns, n_ch), (r,), (
                    np.int32(ns), np.int32(r), np.int32(R_l), np.int32(n_ch),
                    lg["slot_box_id"], lg["slot_z_local"],
                    sp["Q_g"], Lt_bufs[lv].view(cp.float64), L_bufs[lv].view(cp.float64),
                ))
        else:
            k_m2l = mod.get_function("fmm_m2l_csr_fp64")
            for lv in range(2, n_lv):
                ns = self.tree.levels[lv].n_slots
                if ns > 0 and self.m2l_mats_gpu[lv] is not None:
                    lg = self.level_gpu[lv]
                    k_m2l((ns, n_ch), (r,), (
                        np.int32(ns), np.int32(r), np.int32(n_ch),
                        lg["m2l_row_ptr"], lg["m2l_src_slot"], lg["m2l_ker_id"],
                        self.m2l_mats_gpu[lv].view(cp.float64),
                        M_bufs[lv].view(cp.float64), L_bufs[lv].view(cp.float64),
                    ), shared_mem=smem_bytes)

        # Stage 4: L2L (downward pass)
        k_l2l = mod.get_function("fmm_l2l_fp64")
        for lv in range(3, n_lv):
            ns = self.tree.levels[lv].n_slots
            if ns > 0 and self.tree.levels[lv - 1].n_slots > 0:
                lg = self.level_gpu[lv]
                k_l2l((ns, n_ch), (r,), (
                    np.int32(ns), np.int32(r), np.int32(n_ch),
                    lg["l2l_p_slot"], lg["l2l_c_quad"],
                    self.T_child_g,
                    L_bufs[lv - 1].view(cp.float64), L_bufs[lv].view(cp.float64),
                ), shared_mem=smem_bytes)

        # Stage 5: L2P
        k_l2p = mod.get_function("fmm_l2p_fp64")
        for lv in range(2, n_lv):
            n_sl = len(self.tree.levels[lv].slice_slot)
            if n_sl > 0:
                lg = self.level_gpu[lv]
                k_l2p((n_sl,), (128,), (
                    np.int32(n_sl), np.int32(r), np.int32(nrhs), np.int32(self.n_vec), np.int32(self.n),
                    lg["slice_slot"], lg["slice_lo"], lg["slice_hi"],
                    self.W_g, L_bufs[lv].view(cp.float64), Y.view(cp.float64),
                ))

        return Y

    def matvec_orig(self, X_orig: cp.ndarray) -> cp.ndarray:
        """Compute Y = A_fmm @ X in original ordering. Accepts (N,) or (N, nrhs) complex128."""
        squeeze = (X_orig.ndim == 1)
        X2 = X_orig[:, None] if squeeze else X_orig
        X_perm = cp.ascontiguousarray(X2[self.perm_g])
        Y_perm = self.matvec_perm(X_perm)
        Y_orig = cp.ascontiguousarray(Y_perm[self.inv_perm_g])
        return Y_orig[:, 0] if squeeze else Y_orig

    def matvec(self, X_orig: cp.ndarray) -> cp.ndarray:
        return self.matvec_orig(X_orig)

    def rmatvec(self, X_orig: cp.ndarray) -> cp.ndarray:
        return cp.conj(self.matvec_orig(cp.conj(X_orig)))

    def near_matvec_perm(self, X_perm: cp.ndarray) -> cp.ndarray:
        """Compute Y = A_p2p @ X in quadtree-permuted ordering."""
        assert X_perm.dtype == cp.complex128 and X_perm.ndim == 2
        nrhs = X_perm.shape[1]
        Y_perm = cp.zeros((self.n, nrhs), dtype=cp.complex128)
        if self.n_p2p_blocks > 0:
            mod = _get_fmm_cuda_mod()
            k_p2p = mod.get_function("fmm_p2p_sym_matvec_fp64")
            k_p2p((self.n_p2p_blocks,), (128,), (
                np.int32(self.n_p2p_blocks), np.int32(nrhs),
                self.p2p_idx_gpu["row_off"], self.p2p_idx_gpu["col_off"],
                self.p2p_idx_gpu["m"], self.p2p_idx_gpu["n"], self.p2p_idx_gpu["data_off"],
                self.near_g.view(cp.float64),
                X_perm.view(cp.float64), Y_perm.view(cp.float64),
            ))
        return Y_perm

    def near_matvec_orig(self, X_orig: cp.ndarray) -> cp.ndarray:
        """Compute Y = A_p2p @ X in original ordering (near-field P2P only, for Cell-Schur smoothing)."""
        squeeze = (X_orig.ndim == 1)
        X2 = X_orig[:, None] if squeeze else X_orig
        X_perm = cp.ascontiguousarray(X2[self.perm_g])
        Y_perm = self.near_matvec_perm(X_perm)
        Y_orig = cp.ascontiguousarray(Y_perm[self.inv_perm_g])
        return Y_orig[:, 0] if squeeze else Y_orig

    def extract_diag_leaf_blocks_cpu(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Extract exact FP64 diagonal leaf P2P blocks for Block-LDU / Schur preconditioning."""
        near_cpu = cp.asnumpy(self.near_g) if self._near_cpu_ref is None else self._near_cpu_ref
        blocks: List[Tuple[np.ndarray, np.ndarray]] = []
        for bi in self.tree.diag_p2p_indices:
            r0 = int(self.tree.p2p_row_off[bi])
            m = int(self.tree.p2p_m[bi])
            off = int(self.tree.p2p_data_off[bi])
            orig_idx = self.tree.perm[r0:r0 + m]
            blk = near_cpu[off:off + m * m].reshape(m, m).copy()
            blocks.append((orig_idx, blk))
        return blocks

    def release_cpu_buffers(self) -> None:
        self._near_cpu_ref = None

    def extract_submatrix_cpu(self, loc_idx: np.ndarray, batch_cols: int = 32) -> np.ndarray:
        """Extract exact FMM submatrix A[loc_idx, loc_idx] via batched GPU matvec (for RF-exact precond)."""
        loc_idx = np.asarray(loc_idx, dtype=np.int32)
        m = len(loc_idx)
        if m == 0:
            return np.zeros((0, 0), dtype=np.complex128)
        loc_g = cp.asarray(loc_idx)
        B = np.empty((m, m), dtype=np.complex128)
        for c0 in range(0, m, batch_cols):
            c1 = min(m, c0 + batch_cols)
            k = c1 - c0
            E = cp.zeros((self.n, k), dtype=cp.complex128)
            E[loc_g[c0:c1], cp.arange(k)] = 1.0
            Y = self.matvec_orig(E)
            B[:, c0:c1] = cp.asnumpy(Y[loc_g])
        return 0.5 * (B + B.T)


# ============================================================================
# Helper to upload static quadtree index arrays to GPU once
# ============================================================================
def _upload_tree_static_gpu(tree: FMMQuadtree2D, upload_slot_m2l: bool = True):
    perm_g = cp.asarray(tree.perm)
    inv_perm_g = cp.asarray(tree.inv_perm)
    p2p_idx_gpu = {
        "row_off": cp.asarray(tree.p2p_row_off),
        "col_off": cp.asarray(tree.p2p_col_off),
        "m": cp.asarray(tree.p2p_m),
        "n": cp.asarray(tree.p2p_n),
        "data_off": cp.asarray(tree.p2p_data_off),
    }
    level_gpu: List[Dict[str, cp.ndarray]] = []
    for lv in tree.levels:
        d: Dict[str, cp.ndarray] = {}
        if lv.level >= 2:
            d["slice_slot"] = cp.asarray(lv.slice_slot)
            d["slice_lo"] = cp.asarray(lv.slice_lo)
            d["slice_hi"] = cp.asarray(lv.slice_hi)
            # Box-level M2L SVD arrays (tiny!)
            d["active_z_lv"] = cp.asarray(lv.active_z_lv)
            d["box_slot_ptr"] = cp.asarray(lv.box_slot_ptr)
            d["box_slot_id"] = cp.asarray(lv.box_slot_id)
            d["box_slot_zloc"] = cp.asarray(lv.box_slot_zloc)
            d["slot_box_id"] = cp.asarray(lv.slot_box_id)
            d["slot_z_local"] = cp.asarray(lv.slot_z_local)
            d["canon_dx"] = cp.asarray(lv.canon_dx)
            d["canon_dy"] = cp.asarray(lv.canon_dy)
            d["bm2l_row_ptr"] = cp.asarray(lv.bm2l_row_ptr)
            d["bm2l_src_box"] = cp.asarray(lv.bm2l_src_box)
            d["bm2l_shift_id"] = cp.asarray(lv.bm2l_shift_id)
            d["bm2l_is_trans"] = cp.asarray(lv.bm2l_is_trans)
            if upload_slot_m2l and tree.build_slot_m2l:
                d["m2l_row_ptr"] = cp.asarray(lv.m2l_row_ptr)
                d["m2l_src_slot"] = cp.asarray(lv.m2l_src_slot)
                d["m2l_ker_id"] = cp.asarray(lv.m2l_ker_id)
                d["uniq_zt"] = cp.asarray(lv.uniq_zt)
                d["uniq_zs"] = cp.asarray(lv.uniq_zs)
                d["uniq_dx"] = cp.asarray(lv.uniq_dx)
                d["uniq_dy"] = cp.asarray(lv.uniq_dy)
        if lv.level >= 3:
            d["m2m_p_ptr"] = cp.asarray(lv.m2m_p_ptr)
            d["m2m_c_slot"] = cp.asarray(lv.m2m_c_slot)
            d["m2m_c_quad"] = cp.asarray(lv.m2m_c_quad)
            d["l2l_p_slot"] = cp.asarray(lv.l2l_p_slot)
            d["l2l_c_quad"] = cp.asarray(lv.l2l_c_quad)
        level_gpu.append(d)
    return perm_g, inv_perm_g, p2p_idx_gpu, level_gpu


# ============================================================================
# Static Z-Group FMM Builder (Supports X, Y, Z, and Unified 2-Ch Horizontal H)
# ============================================================================
class StaticZGroupFMM:
    """
    Precomputes quadtree, Galerkin Chebyshev P2M/L2P weights, and static Hoer-Love P2P
    geometry once per mesh. Frequency assembly (including M2L SVD) takes only milliseconds!
    """
    def __init__(
        self,
        name: str,
        orig_indices: np.ndarray,
        p0_all: np.ndarray, p1_all: np.ndarray,
        u_all: np.ndarray, v_all: np.ndarray,
        l_all: np.ndarray, w_all: np.ndarray, t_all: np.ndarray,
        fil_zid_all: np.ndarray,
        fil_z_unique: List[float],
        atomic_id: Optional[np.ndarray] = None,
        p_ord: int = 4,
        leaf_size: int = 64,
        max_level: int = 10,
        galerkin_quad: bool = True,
        n_threads: int = 4,
        build_slot_m2l: bool = True,
        proj_axis: int = -1,
    ):
        if not HAS_CUPY:
            raise RuntimeError(FMM_GPU_REQUIRED_MSG)
        self.name = name
        if proj_axis < 0:
            if name == "HX":
                proj_axis = 0
            elif name == "HY":
                proj_axis = 1
        self.proj_axis = int(proj_axis)
        self._galerkin_quad = bool(galerkin_quad)
        self.orig_indices = np.ascontiguousarray(orig_indices, dtype=np.int32)
        self.n = len(self.orig_indices)
        self.p_ord = int(p_ord)
        self.r_node = self.p_ord * self.p_ord

        p0 = p0_all[self.orig_indices]
        p1 = p1_all[self.orig_indices]
        u = u_all[self.orig_indices]
        v = v_all[self.orig_indices]
        ll = l_all[self.orig_indices]
        ww = w_all[self.orig_indices]
        tt = t_all[self.orig_indices]
        zid_raw = fil_zid_all[self.orig_indices]
        mid = 0.5 * (p0 + p1)

        self.has_refl = bool(np.all(zid_raw >= 0))
        if self.has_refl:
            self.z_vals = np.ascontiguousarray(fil_z_unique, dtype=np.float64)
            zids_tree = zid_raw.astype(np.int32)
        else:
            z_rnd = np.round(mid[:, 2], 12)
            z_u = sorted(set(z_rnd))
            z_map = {zv: i for i, zv in enumerate(z_u)}
            self.z_vals = np.ascontiguousarray(z_u, dtype=np.float64)
            zids_tree = np.array([z_map[zv] for zv in z_rnd], dtype=np.int32)

        self.n_vec = 2 if name == "H" else (3 if name == "O3D" else 1)

        # P1-18: Pass true planar element extent max(length, width) into quadtree loose-tree check
        elem_diam = np.maximum(ll, ww)
        self.tree = FMMQuadtree2D(
            mid[:, :2], elem_diam, zids_tree,
            atomic_id=atomic_id, leaf_size=leaf_size, max_level=max_level,
            build_slot_m2l=build_slot_m2l,
        )
        perm = self.tree.perm

        self.p0_p = np.ascontiguousarray(p0[perm], dtype=np.float64)
        self.p1_p = np.ascontiguousarray(p1[perm], dtype=np.float64)
        self.u_p = np.ascontiguousarray(u[perm], dtype=np.float64)
        self.v_p = np.ascontiguousarray(v[perm], dtype=np.float64)
        self.l_p = np.ascontiguousarray(ll[perm], dtype=np.float64)
        self.w_p = np.ascontiguousarray(ww[perm], dtype=np.float64)
        self.t_p = np.ascontiguousarray(tt[perm], dtype=np.float64)
        self.zid_p = np.ascontiguousarray(zid_raw[perm], dtype=np.int32)
        self.zids_tree_p = np.ascontiguousarray(zids_tree[perm], dtype=np.int32)
        self.orig_p = np.ascontiguousarray(self.orig_indices[perm], dtype=np.int32)

        self.t_nodes, T_child = cheb_m2m_matrices(self.p_ord)
        self.t_nodes_g = cp.asarray(self.t_nodes)
        self.T_child_g = cp.asarray(T_child)
        self.z_vals_g = cp.asarray(self.z_vals)

        self.max_cheb_u = 0.0
        W_base = self._build_cheb_weights(galerkin_quad)
        if self.max_cheb_u > 1.35:
            warnings.warn(
                f"StaticZGroupFMM({name}): max normalized Chebyshev coordinate |u|={self.max_cheb_u:.3f} > 1.35; "
                "loose-tree extrapolation may degrade far-field accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        # Mask virtual zero-length filaments (z-split L_zz=0 connectors & port ties, l <= 1e-8 m)
        # so far-field P2M/L2P matches exact P2P zero-inductance guard bit-for-bit.
        l_far = np.where(self.l_p > 1e-8, self.l_p, 0.0)
        if name in ("X", "HX"):
            W_all = ((l_far * self.u_p[:, 0])[:, None] * W_base)[None, :, :]
        elif name in ("Y", "HY"):
            W_all = ((l_far * self.u_p[:, 1])[:, None] * W_base)[None, :, :]
        elif name == "Z":
            W_all = ((l_far * self.u_p[:, 2])[:, None] * W_base)[None, :, :]
        elif name == "H":
            Wx = (l_far * self.u_p[:, 0])[:, None] * W_base
            Wy = (l_far * self.u_p[:, 1])[:, None] * W_base
            W_all = np.stack([Wx, Wy], axis=0)
        elif name == "O3D":
            Wx = (l_far * self.u_p[:, 0])[:, None] * W_base
            Wy = (l_far * self.u_p[:, 1])[:, None] * W_base
            Wz = (l_far * self.u_p[:, 2])[:, None] * W_base
            W_all = np.stack([Wx, Wy, Wz], axis=0)
        else:
            raise ValueError(f"Unknown Z FMM group name: {name}")
        self.W_g = cp.asarray(np.ascontiguousarray(W_all, dtype=np.float64))

        self.perm_g, self.inv_perm_g, self.p2p_idx_gpu, self.level_gpu = _upload_tree_static_gpu(
            self.tree, upload_slot_m2l=build_slot_m2l
        )

        tot = self.tree.tot_p2p_elems
        self.near_L = np.empty(tot, dtype=np.float64)
        self.near_R = np.empty(tot, dtype=np.float64)
        self.near_rho = np.empty(tot, dtype=np.float64)
        self.near_dot = np.empty(tot, dtype=np.float64)
        if len(self.tree.p2p_row_off) > 0:
            if self.proj_axis >= 0:
                _FLIB.fmm_precompute_z_p2p_static_proj(
                    int(self.proj_axis),
                    len(self.tree.p2p_row_off),
                    self.tree.p2p_row_off.ctypes.data_as(_ip),
                    self.tree.p2p_col_off.ctypes.data_as(_ip),
                    self.tree.p2p_m.ctypes.data_as(_ip),
                    self.tree.p2p_n.ctypes.data_as(_ip),
                    self.tree.p2p_data_off.ctypes.data_as(_i64p),
                    self.orig_p.ctypes.data_as(_ip),
                    self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                    self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                    self.l_p.ctypes.data_as(_dp), self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    n_threads,
                )
            else:
                _FLIB.fmm_precompute_z_p2p_static(
                    len(self.tree.p2p_row_off),
                    self.tree.p2p_row_off.ctypes.data_as(_ip),
                    self.tree.p2p_col_off.ctypes.data_as(_ip),
                    self.tree.p2p_m.ctypes.data_as(_ip),
                    self.tree.p2p_n.ctypes.data_as(_ip),
                    self.tree.p2p_data_off.ctypes.data_as(_i64p),
                    self.orig_p.ctypes.data_as(_ip),
                    self.p0_p.ctypes.data_as(_dp), self.p1_p.ctypes.data_as(_dp),
                    self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                    self.l_p.ctypes.data_as(_dp), self.w_p.ctypes.data_as(_dp), self.t_p.ctypes.data_as(_dp),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    n_threads,
                )

        # Cache permuted diagonal L_ii for exact P1-7 n_x_clamped accounting
        self.diag_L_p = np.zeros(self.n, dtype=np.float64)
        for bi in self.tree.diag_p2p_indices:
            r0 = int(self.tree.p2p_row_off[bi])
            m = int(self.tree.p2p_m[bi])
            off = int(self.tree.p2p_data_off[bi])
            self.diag_L_p[r0:r0 + m] = np.diag(self.near_L[off:off + m * m].reshape(m, m))

    def _build_cheb_weights(self, galerkin_quad: bool) -> np.ndarray:
        N = self.n
        r = self.r_node
        if N == 0:
            self.max_cheb_u = 0.0
            return np.zeros((0, r), dtype=np.float64)
        cx = self.tree.elem_box_cx
        cy = self.tree.elem_box_cy
        inv_half_h = 2.0 / self.tree.elem_box_h

        if not galerkin_quad or not self.has_refl:
            mid = 0.5 * (self.p0_p + self.p1_p)
            ux = (mid[:, 0] - cx) * inv_half_h
            uy = (mid[:, 1] - cy) * inv_half_h
            self.max_cheb_u = float(max(np.max(np.abs(ux)), np.max(np.abs(uy))))
            Sx = cheb_interp_1d(ux, self.t_nodes)
            Sy = cheb_interp_1d(uy, self.t_nodes)
            return (Sx[:, :, None] * Sy[:, None, :]).reshape(N, r)

        xi_gl = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        mid = 0.5 * (self.p0_p + self.p1_p)
        half_d = 0.5 * (self.p1_p - self.p0_p)
        W = np.zeros((N, r), dtype=np.float64)
        max_u = 0.0
        for xi in xi_gl:
            pts = mid + xi * half_d
            ux = (pts[:, 0] - cx) * inv_half_h
            uy = (pts[:, 1] - cy) * inv_half_h
            max_u = max(max_u, float(np.max(np.abs(ux))), float(np.max(np.abs(uy))))
            Sx = cheb_interp_1d(ux, self.t_nodes)
            Sy = cheb_interp_1d(uy, self.t_nodes)
            W += 0.5 * (Sx[:, :, None] * Sy[:, None, :]).reshape(N, r)
        self.max_cheb_u = max_u
        return W

    def build_freq_gpu(
        self,
        w: float, k0: float, rad_coeff: float,
        r_eff_all: np.ndarray,
        n_fz: int, rho_grid: np.ndarray,
        ga_re: np.ndarray, ga_im: np.ndarray,
        ga_re_cs: Optional[np.ndarray] = None,
        ga_im_cs: Optional[np.ndarray] = None,
        bochner_rad: bool = True,
        m2l_svd_tol: float = 1e-5,
        n_threads: int = 4,
        x_eff_all: Optional[np.ndarray] = None,
    ) -> FMMOperatorGPU:
        r_eff_p = np.ascontiguousarray(r_eff_all[self.orig_indices][self.tree.perm], dtype=np.float64)
        x_eff_p = (
            np.ascontiguousarray(x_eff_all[self.orig_indices][self.tree.perm], dtype=np.float64)
            if x_eff_all is not None else np.zeros(self.n, dtype=np.float64)
        )
        ga_re_c = np.ascontiguousarray(ga_re, dtype=np.float64)
        ga_im_c = np.ascontiguousarray(ga_im, dtype=np.float64)

        near_c128 = np.empty(self.tree.tot_p2p_elems, dtype=np.complex128)
        if len(self.tree.p2p_row_off) > 0:
            if self.proj_axis >= 0:
                _FLIB.fmm_assemble_z_p2p_freq_proj(
                    int(self.proj_axis),
                    float(w), float(k0), float(rad_coeff), int(1 if bochner_rad else 0),
                    r_eff_p.ctypes.data_as(_dp), x_eff_p.ctypes.data_as(_dp),
                    self.l_p.ctypes.data_as(_dp), self.u_p.ctypes.data_as(_dp),
                    self.zid_p.ctypes.data_as(_ip), int(n_fz), len(rho_grid),
                    rho_grid.ctypes.data_as(_dp),
                    ga_re_c.ctypes.data_as(_dp), ga_im_c.ctypes.data_as(_dp),
                    len(self.tree.p2p_row_off),
                    self.tree.p2p_row_off.ctypes.data_as(_ip),
                    self.tree.p2p_col_off.ctypes.data_as(_ip),
                    self.tree.p2p_m.ctypes.data_as(_ip),
                    self.tree.p2p_n.ctypes.data_as(_ip),
                    self.tree.p2p_data_off.ctypes.data_as(_i64p),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    near_c128.view(np.float64).ctypes.data_as(_dp),
                    n_threads,
                )
            else:
                _FLIB.fmm_assemble_z_p2p_freq(
                    float(w), float(k0), float(rad_coeff), int(1 if bochner_rad else 0),
                    r_eff_p.ctypes.data_as(_dp), x_eff_p.ctypes.data_as(_dp), self.l_p.ctypes.data_as(_dp),
                    self.zid_p.ctypes.data_as(_ip), int(n_fz), len(rho_grid),
                    rho_grid.ctypes.data_as(_dp),
                    ga_re_c.ctypes.data_as(_dp), ga_im_c.ctypes.data_as(_dp),
                    len(self.tree.p2p_row_off),
                    self.tree.p2p_row_off.ctypes.data_as(_ip),
                    self.tree.p2p_col_off.ctypes.data_as(_ip),
                    self.tree.p2p_m.ctypes.data_as(_ip),
                    self.tree.p2p_n.ctypes.data_as(_ip),
                    self.tree.p2p_data_off.ctypes.data_as(_i64p),
                    self.near_L.ctypes.data_as(_dp), self.near_R.ctypes.data_as(_dp),
                    self.near_rho.ctypes.data_as(_dp), self.near_dot.ctypes.data_as(_dp),
                    near_c128.view(np.float64).ctypes.data_as(_dp),
                    n_threads,
                )

        use_cs = (ga_re_cs is not None and ga_im_cs is not None)
        rho_grid_g = cp.asarray(rho_grid)
        ga_re_g = cp.asarray(ga_re_c)
        ga_im_g = cp.asarray(ga_im_c)
        ga_re_cs_g = cp.asarray(np.ascontiguousarray(ga_re_cs, dtype=np.float64)) if use_cs else cp.zeros(1, dtype=cp.float64)
        ga_im_cs_g = cp.asarray(np.ascontiguousarray(ga_im_cs, dtype=np.float64)) if use_cs else cp.zeros(1, dtype=cp.float64)
        mod = _get_fmm_cuda_mod()
        r = self.r_node

        use_svd = (m2l_svd_tol is not None) and (float(m2l_svd_tol) > 0.0)
        m2l_mats_gpu: List[Optional[cp.ndarray]] = [None] * self.tree.n_levels
        m2l_svd_gpu: Optional[List[Optional[Dict]]] = ([None] * self.tree.n_levels) if use_svd else None

        if use_svd:
            k_asm_c = mod.get_function("fmm_assemble_m2l_z_canon_gpu")
            for lv in range(2, self.tree.n_levels):
                plan = self.tree.levels[lv]
                n_canon = len(plan.canon_dx)
                n_z_lv = len(plan.active_z_lv)
                if n_canon > 0 and n_z_lv > 0:
                    D = n_z_lv * r
                    K_full = cp.empty((n_canon, D, D), dtype=cp.complex128)
                    lg = self.level_gpu[lv]
                    tpb = min(256, max(32, D * D))
                    k_asm_c((n_canon,), (tpb,), (
                        np.int32(n_canon), np.int32(n_z_lv), np.int32(self.p_ord), np.float64(plan.h),
                        np.float64(w), np.float64(k0), np.int32(1 if self.has_refl else 0),
                        np.int32(1 if use_cs else 0),
                        self.t_nodes_g, self.z_vals_g, lg["active_z_lv"],
                        lg["canon_dx"], lg["canon_dy"],
                        np.int32(n_fz), np.int32(len(rho_grid)),
                        rho_grid_g, ga_re_g, ga_im_g, ga_re_cs_g, ga_im_cs_g,
                        K_full.view(cp.float64),
                    ))
                    m2l_svd_gpu[lv] = _compress_m2l_level_gpu(K_full, float(m2l_svd_tol), n_z_lv, r)
                    del K_full
        else:
            k_asm = mod.get_function("fmm_assemble_m2l_z_gpu")
            for lv in range(2, self.tree.n_levels):
                n_uniq = len(self.tree.levels[lv].uniq_zt)
                if n_uniq > 0:
                    out_m = cp.empty((n_uniq, r, r), dtype=cp.complex128)
                    lg = self.level_gpu[lv]
                    tpb = min(256, r * r)
                    k_asm((n_uniq,), (tpb,), (
                        np.int32(n_uniq), np.int32(self.p_ord), np.float64(self.tree.levels[lv].h),
                        np.float64(w), np.float64(k0), np.int32(1 if self.has_refl else 0),
                        np.int32(1 if use_cs else 0),
                        self.t_nodes_g, self.z_vals_g,
                        lg["uniq_zt"], lg["uniq_zs"], lg["uniq_dx"], lg["uniq_dy"],
                        np.int32(n_fz), np.int32(len(rho_grid)),
                        rho_grid_g, ga_re_g, ga_im_g, ga_re_cs_g, ga_im_cs_g,
                        out_m.view(cp.float64),
                    ))
                    m2l_mats_gpu[lv] = out_m

        op = FMMOperatorGPU(
            self.tree, self.p_ord, self.n_vec, self.W_g, self.T_child_g,
            self.level_gpu, m2l_mats_gpu, near_c128,
            self.p2p_idx_gpu, self.perm_g, self.inv_perm_g,
            m2l_svd_gpu=m2l_svd_gpu,
        )
        # P1-7: Exact diagonal reactance clamp accounting
        if x_eff_all is not None and self.n > 0:
            if self.proj_axis == 0:
                wt_ii = self.u_p[:, 0] ** 2
            elif self.proj_axis == 1:
                wt_ii = self.u_p[:, 1] ** 2
            else:
                wt_ii = np.ones(self.n, dtype=np.float64)
            im_diag = float(w) * self.diag_L_p
            x_add = wt_ii * x_eff_p
            cmask = (im_diag > 0.0) & (im_diag + x_add < 0.25 * im_diag)
            op.n_x_clamped = int(np.sum(cmask))
            op.clamped_orig_indices = self.orig_p[cmask].copy()
        else:
            op.n_x_clamped = 0
            op.clamped_orig_indices = np.empty(0, dtype=np.int32)
        return op

    def probe_far_error(
        self,
        op: FMMOperatorGPU,
        w: float, k0: float,
        n_fz: int, rho_grid: np.ndarray,
        ga_re: np.ndarray, ga_im: np.ndarray,
        n_rows: int = 8,
        n_probe: int = 4,
        seed: int = 202604,
    ) -> float:
        """
        Randomized probe self-check estimating ||(Z_fmm - Z_exact) x|| / ||Z_fmm x||
        over `n_rows` random target rows against exact vectorized far-field summation.
        """
        if self.n == 0 or self.tree.n_levels <= 2 or (self.tree.n_bm2l_pairs == 0 and self.tree.n_m2l_pairs == 0):
            return 0.0
        rng = np.random.default_rng(seed)
        X_cpu = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(self.n, n_probe)).astype(np.complex128)
        X_g = cp.asarray(X_cpu)
        Y_tot_g = op.matvec_perm(X_g)
        Y_near_g = op.near_matvec_perm(X_g)
        Y_far_g = Y_tot_g - Y_near_g

        k_rows = min(int(n_rows), self.n)
        r_idx = rng.choice(self.n, size=k_rows, replace=False)
        Y_fmm_sub = cp.asnumpy(Y_far_g[r_idx])
        Y_tot_sub = cp.asnumpy(Y_tot_g[r_idx])
        del X_g, Y_tot_g, Y_near_g, Y_far_g

        mid_p = 0.5 * (self.p0_p + self.p1_p)
        l_far = np.where(self.l_p > 1e-8, self.l_p, 0.0)
        p2p_r = self.tree.p2p_row_off
        p2p_c = self.tree.p2p_col_off
        p2p_m = self.tree.p2p_m
        p2p_n = self.tree.p2p_n
        use_gl2 = bool(self._galerkin_quad and self.has_refl)
        half_d = 0.5 * (self.p1_p - self.p0_p) if use_gl2 else None
        xi_gl = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
        mu_w = float(w) * 1.0e-7

        Y_ex_sub = np.zeros((k_rows, n_probe), dtype=np.complex128)
        for ri, gi in enumerate(r_idx):
            gi_i = int(gi)
            if l_far[gi_i] <= 0.0:
                continue
            # Build exact near-field exclusion mask for permuted row gi
            near_mask = np.zeros(self.n, dtype=bool)
            hit_r = np.where((p2p_r <= gi_i) & (gi_i < p2p_r + p2p_m))[0]
            for bi in hit_r:
                c0 = int(p2p_c[bi])
                near_mask[c0:c0 + int(p2p_n[bi])] = True
            hit_c = np.where((p2p_c <= gi_i) & (gi_i < p2p_c + p2p_n))[0]
            for bi in hit_c:
                r0 = int(p2p_r[bi])
                near_mask[r0:r0 + int(p2p_m[bi])] = True
            far_cols = np.where((~near_mask) & (l_far > 0.0))[0]
            if len(far_cols) == 0:
                continue

            if self.name in ("X", "HX"):
                wt = (l_far[gi_i] * self.u_p[gi_i, 0]) * (l_far[far_cols] * self.u_p[far_cols, 0])
            elif self.name in ("Y", "HY"):
                wt = (l_far[gi_i] * self.u_p[gi_i, 1]) * (l_far[far_cols] * self.u_p[far_cols, 1])
            elif self.name == "Z":
                wt = (l_far[gi_i] * self.u_p[gi_i, 2]) * (l_far[far_cols] * self.u_p[far_cols, 2])
            elif self.name == "H":
                wt = l_far[gi_i] * l_far[far_cols] * (
                    self.u_p[gi_i, 0] * self.u_p[far_cols, 0] + self.u_p[gi_i, 1] * self.u_p[far_cols, 1]
                )
            else:
                wt = l_far[gi_i] * l_far[far_cols] * (self.u_p[far_cols] @ self.u_p[gi_i])

            # Midpoint exact kernel for all far columns (with 2x2 GL refinement on closer far pairs if galerkin_quad)
            dr = mid_p[far_cols] - mid_p[gi_i]
            rho = np.hypot(dr[:, 0], dr[:, 1])
            R = np.sqrt(rho * rho + dr[:, 2] * dr[:, 2])
            ang = float(k0) * R
            ker = (mu_w / R) * (np.sin(ang) + 1j * np.cos(ang))
            if self.has_refl:
                zt = int(self.zid_p[gi_i])
                zs_far = self.zid_p[far_cols]
                for zs_u in np.unique(zs_far):
                    m_z = (zs_far == zs_u)
                    z_lo, z_hi = (zt, int(zs_u)) if zt <= int(zs_u) else (int(zs_u), zt)
                    ker[m_z] += (
                        np.interp(rho[m_z], rho_grid, ga_re[z_lo, z_hi])
                        + 1j * np.interp(rho[m_z], rho_grid, ga_im[z_lo, z_hi])
                    )
            if use_gl2:
                close_m = R < 5.0 * np.maximum(self.tree.elem_box_h[gi_i], self.tree.elem_box_h[far_cols])
                if np.any(close_m):
                    c_idx = np.where(close_m)[0]
                    fc_c = far_cols[c_idx]
                    k_gl = np.zeros(len(fc_c), dtype=np.complex128)
                    zt = int(self.zid_p[gi_i])
                    zs_c = self.zid_p[fc_c]
                    u_zs_c = np.unique(zs_c)
                    for xia in xi_gl:
                        pa = mid_p[gi_i] + xia * half_d[gi_i]
                        for xib in xi_gl:
                            pb = mid_p[fc_c] + xib * half_d[fc_c]
                            d_ab = pb - pa
                            rh_ab = np.hypot(d_ab[:, 0], d_ab[:, 1])
                            R_ab = np.sqrt(rh_ab * rh_ab + d_ab[:, 2] * d_ab[:, 2])
                            ang_ab = float(k0) * R_ab
                            kv = (mu_w / R_ab) * (np.sin(ang_ab) + 1j * np.cos(ang_ab))
                            for zs_u in u_zs_c:
                                m_z = (zs_c == zs_u)
                                z_lo, z_hi = (zt, int(zs_u)) if zt <= int(zs_u) else (int(zs_u), zt)
                                kv[m_z] += (
                                    np.interp(rh_ab[m_z], rho_grid, ga_re[z_lo, z_hi])
                                    + 1j * np.interp(rh_ab[m_z], rho_grid, ga_im[z_lo, z_hi])
                                )
                            k_gl += 0.25 * kv
                    ker[c_idx] = k_gl
            Y_ex_sub[ri] = (wt * ker) @ X_cpu[far_cols]

        denom = max(float(np.linalg.norm(Y_tot_sub)), float(np.linalg.norm(Y_ex_sub)), 1e-30)
        if float(np.linalg.norm(Y_ex_sub)) <= 1e-12 * denom:
            return 0.0
        return float(np.linalg.norm(Y_fmm_sub - Y_ex_sub) / denom)


# ============================================================================
# Static P / P_aug FMM Builder (Panels + Optional Full-Chip MOM Monopoles)
# ============================================================================
class StaticPaugFMM:
    """
    Precomputes quadtree, 2x2 Gauss-Legendre Galerkin Chebyshev weights, and static Wilton
    P2P geometry for panel potential matrix P (or unified full-chip P_aug).
    """
    def __init__(
        self,
        centers: np.ndarray,
        u_vecs: np.ndarray, v_vecs: np.ndarray,
        len_u: np.ndarray, len_v: np.ndarray,
        pan_zids: np.ndarray,
        pan_z_unique: List[float],
        is_cell: Optional[np.ndarray] = None,
        cell_req: Optional[np.ndarray] = None,
        atomic_id: Optional[np.ndarray] = None,
        p_ord: int = 4,
        leaf_size: int = 96,
        max_level: int = 10,
        galerkin_quad: bool = True,
        n_threads: int = 4,
        build_slot_m2l: bool = True,
    ):
        if not HAS_CUPY:
            raise RuntimeError(FMM_GPU_REQUIRED_MSG)
        self.n = len(centers)
        self.p_ord = int(p_ord)
        self.r_node = self.p_ord * self.p_ord

        if is_cell is None:
            is_cell = np.zeros(self.n, dtype=np.uint8)
        else:
            is_cell = np.asarray(is_cell, dtype=np.uint8)
        if cell_req is None:
            cell_req = np.zeros(self.n, dtype=np.float64)
        else:
            cell_req = np.asarray(cell_req, dtype=np.float64)

        elem_diam = np.where(is_cell > 0, 2.0 * cell_req, np.hypot(len_u, len_v))
        self.tree = FMMQuadtree2D(
            centers[:, :2], elem_diam, pan_zids,
            atomic_id=atomic_id, leaf_size=leaf_size, max_level=max_level,
            build_slot_m2l=build_slot_m2l,
        )
        perm = self.tree.perm

        self.is_cell_p = np.ascontiguousarray(is_cell[perm], dtype=np.uint8)
        self.centers_p = np.ascontiguousarray(centers[perm], dtype=np.float64)
        self.u_p = np.ascontiguousarray(u_vecs[perm], dtype=np.float64)
        self.v_p = np.ascontiguousarray(v_vecs[perm], dtype=np.float64)
        self.lu_p = np.ascontiguousarray(len_u[perm], dtype=np.float64)
        self.lv_p = np.ascontiguousarray(len_v[perm], dtype=np.float64)
        self.creq_p = np.ascontiguousarray(cell_req[perm], dtype=np.float64)
        self.zid_p = np.ascontiguousarray(pan_zids[perm], dtype=np.int32)
        self.z_vals = np.ascontiguousarray(pan_z_unique, dtype=np.float64)

        self.t_nodes, T_child = cheb_m2m_matrices(self.p_ord)
        self.t_nodes_g = cp.asarray(self.t_nodes)
        self.T_child_g = cp.asarray(T_child)
        self.z_vals_g = cp.asarray(self.z_vals)
        self._galerkin_quad = bool(galerkin_quad)
        self.max_cheb_u = 0.0

        W_base = self._build_cheb_weights(galerkin_quad)
        if self.max_cheb_u > 1.35:
            warnings.warn(
                f"StaticPaugFMM: max normalized Chebyshev coordinate |u|={self.max_cheb_u:.3f} > 1.35; "
                "loose-tree extrapolation may degrade far-field accuracy.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.W_g = cp.asarray(np.ascontiguousarray(W_base[None, :, :], dtype=np.float64))

        self.perm_g, self.inv_perm_g, self.p2p_idx_gpu, self.level_gpu = _upload_tree_static_gpu(
            self.tree, upload_slot_m2l=build_slot_m2l
        )

        self.near_P0 = np.empty(self.tree.tot_p2p_elems, dtype=np.float64)
        if len(self.tree.p2p_row_off) > 0:
            _FLIB.fmm_precompute_p_p2p_static(
                len(self.tree.p2p_row_off),
                self.tree.p2p_row_off.ctypes.data_as(_ip),
                self.tree.p2p_col_off.ctypes.data_as(_ip),
                self.tree.p2p_m.ctypes.data_as(_ip),
                self.tree.p2p_n.ctypes.data_as(_ip),
                self.tree.p2p_data_off.ctypes.data_as(_i64p),
                self.is_cell_p.ctypes.data_as(_u8p),
                self.centers_p.ctypes.data_as(_dp),
                self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                self.lu_p.ctypes.data_as(_dp), self.lv_p.ctypes.data_as(_dp),
                self.creq_p.ctypes.data_as(_dp),
                self.near_P0.ctypes.data_as(_dp),
                n_threads,
            )

    def _build_cheb_weights(self, galerkin_quad: bool) -> np.ndarray:
        N = self.n
        r = self.r_node
        if N == 0:
            self.max_cheb_u = 0.0
            return np.zeros((0, r), dtype=np.float64)
        cx = self.tree.elem_box_cx
        cy = self.tree.elem_box_cy
        inv_half_h = 2.0 / self.tree.elem_box_h

        if not galerkin_quad:
            ux = (self.centers_p[:, 0] - cx) * inv_half_h
            uy = (self.centers_p[:, 1] - cy) * inv_half_h
            self.max_cheb_u = float(max(np.max(np.abs(ux)), np.max(np.abs(uy))))
            Sx = cheb_interp_1d(ux, self.t_nodes)
            Sy = cheb_interp_1d(uy, self.t_nodes)
            return (Sx[:, :, None] * Sy[:, None, :]).reshape(N, r)

        xi_gl = (-0.5 / math.sqrt(3.0), 0.5 / math.sqrt(3.0))
        W = np.zeros((N, r), dtype=np.float64)
        du_xy = self.lu_p[:, None] * self.u_p[:, :2]
        dv_xy = self.lv_p[:, None] * self.v_p[:, :2]
        mask_c = self.is_cell_p > 0
        if np.any(mask_c):
            du_xy[mask_c] = 0.0
            dv_xy[mask_c] = 0.0
        max_u = 0.0
        for a in xi_gl:
            for b in xi_gl:
                pts = self.centers_p[:, :2] + a * du_xy + b * dv_xy
                ux = (pts[:, 0] - cx) * inv_half_h
                uy = (pts[:, 1] - cy) * inv_half_h
                max_u = max(max_u, float(np.max(np.abs(ux))), float(np.max(np.abs(uy))))
                Sx = cheb_interp_1d(ux, self.t_nodes)
                Sy = cheb_interp_1d(uy, self.t_nodes)
                W += 0.25 * (Sx[:, :, None] * Sy[:, None, :]).reshape(N, r)
        self.max_cheb_u = max_u
        return W

    def build_freq_gpu(
        self,
        cell_pself_aug: np.ndarray,
        n_pz_all: int, rho_grid: np.ndarray,
        gp_re: np.ndarray, gp_im: np.ndarray,
        c_inf_mat: np.ndarray,
        gp_re_cs: Optional[np.ndarray] = None,
        gp_im_cs: Optional[np.ndarray] = None,
        use_cubic_spline: bool = False,
        m2l_svd_tol: float = 1e-5,
        n_threads: int = 4,
        c_inf_im_mat: Optional[np.ndarray] = None,
    ) -> FMMOperatorGPU:
        pself_p = cell_pself_aug[self.tree.perm]
        ps_re = np.ascontiguousarray(pself_p.real, dtype=np.float64)
        ps_im = np.ascontiguousarray(pself_p.imag, dtype=np.float64)

        gp_re_c = np.ascontiguousarray(gp_re, dtype=np.float64)
        gp_im_c = np.ascontiguousarray(gp_im, dtype=np.float64)
        cinf_c = np.ascontiguousarray(c_inf_mat, dtype=np.float64)
        cinf_im_c = np.ascontiguousarray(c_inf_im_mat, dtype=np.float64) if c_inf_im_mat is not None else None
        gp_re_cs_c = np.ascontiguousarray(gp_re_cs, dtype=np.float64) if gp_re_cs is not None else None
        gp_im_cs_c = np.ascontiguousarray(gp_im_cs, dtype=np.float64) if gp_im_cs is not None else None

        near_c128 = np.empty(self.tree.tot_p2p_elems, dtype=np.complex128)
        if len(self.tree.p2p_row_off) > 0:
            _FLIB.fmm_assemble_p_p2p_freq(
                self.is_cell_p.ctypes.data_as(_u8p),
                self.centers_p.ctypes.data_as(_dp),
                self.u_p.ctypes.data_as(_dp), self.v_p.ctypes.data_as(_dp),
                self.lu_p.ctypes.data_as(_dp), self.lv_p.ctypes.data_as(_dp),
                self.creq_p.ctypes.data_as(_dp),
                ps_re.ctypes.data_as(_dp), ps_im.ctypes.data_as(_dp),
                self.zid_p.ctypes.data_as(_ip), self.tree.perm.ctypes.data_as(_ip),
                int(n_pz_all), len(rho_grid), rho_grid.ctypes.data_as(_dp),
                gp_re_c.ctypes.data_as(_dp), gp_im_c.ctypes.data_as(_dp),
                gp_re_cs_c.ctypes.data_as(_dp) if gp_re_cs_c is not None else ctypes.cast(0, _dp),
                gp_im_cs_c.ctypes.data_as(_dp) if gp_im_cs_c is not None else ctypes.cast(0, _dp),
                cinf_c.ctypes.data_as(_dp),
                cinf_im_c.ctypes.data_as(_dp) if cinf_im_c is not None else ctypes.cast(0, _dp),
                int(1 if use_cubic_spline else 0),
                len(self.tree.p2p_row_off),
                self.tree.p2p_row_off.ctypes.data_as(_ip),
                self.tree.p2p_col_off.ctypes.data_as(_ip),
                self.tree.p2p_m.ctypes.data_as(_ip),
                self.tree.p2p_n.ctypes.data_as(_ip),
                self.tree.p2p_data_off.ctypes.data_as(_i64p),
                self.near_P0.ctypes.data_as(_dp),
                near_c128.view(np.float64).ctypes.data_as(_dp),
                n_threads,
            )

        use_cs_re = bool(use_cubic_spline and gp_re_cs_c is not None)
        use_cs_im = bool(use_cubic_spline and gp_im_cs_c is not None)
        has_cinf_im = cinf_im_c is not None
        rho_grid_g = cp.asarray(rho_grid)
        gp_re_g = cp.asarray(gp_re_c)
        gp_im_g = cp.asarray(gp_im_c)
        gp_re_cs_g = cp.asarray(gp_re_cs_c) if use_cs_re else cp.zeros(1, dtype=cp.float64)
        gp_im_cs_g = cp.asarray(gp_im_cs_c) if use_cs_im else cp.zeros(1, dtype=cp.float64)
        cinf_g = cp.asarray(cinf_c)
        cinf_im_g = cp.asarray(cinf_im_c) if has_cinf_im else cp.zeros(1, dtype=cp.float64)
        mod = _get_fmm_cuda_mod()
        r = self.r_node

        use_svd = (m2l_svd_tol is not None) and (float(m2l_svd_tol) > 0.0)
        m2l_mats_gpu: List[Optional[cp.ndarray]] = [None] * self.tree.n_levels
        m2l_svd_gpu: Optional[List[Optional[Dict]]] = ([None] * self.tree.n_levels) if use_svd else None

        if use_svd:
            k_asm_c = mod.get_function("fmm_assemble_m2l_p_canon_gpu")
            for lv in range(2, self.tree.n_levels):
                plan = self.tree.levels[lv]
                n_canon = len(plan.canon_dx)
                n_z_lv = len(plan.active_z_lv)
                if n_canon > 0 and n_z_lv > 0:
                    D = n_z_lv * r
                    K_full = cp.empty((n_canon, D, D), dtype=cp.complex128)
                    lg = self.level_gpu[lv]
                    tpb = min(256, max(32, D * D))
                    k_asm_c((n_canon,), (tpb,), (
                        np.int32(n_canon), np.int32(n_z_lv), np.int32(self.p_ord), np.float64(plan.h),
                        self.t_nodes_g, self.z_vals_g, lg["active_z_lv"],
                        lg["canon_dx"], lg["canon_dy"],
                        np.int32(n_pz_all), np.int32(len(rho_grid)),
                        np.int32(1 if use_cs_re else 0),
                        np.int32(1 if use_cs_im else 0),
                        rho_grid_g, gp_re_g, gp_im_g, gp_re_cs_g, gp_im_cs_g,
                        cinf_g, cinf_im_g, np.int32(1 if has_cinf_im else 0),
                        K_full.view(cp.float64),
                    ))
                    m2l_svd_gpu[lv] = _compress_m2l_level_gpu(K_full, float(m2l_svd_tol), n_z_lv, r)
                    del K_full
        else:
            k_asm = mod.get_function("fmm_assemble_m2l_p_gpu")
            for lv in range(2, self.tree.n_levels):
                n_uniq = len(self.tree.levels[lv].uniq_zt)
                if n_uniq > 0:
                    out_m = cp.empty((n_uniq, r, r), dtype=cp.complex128)
                    lg = self.level_gpu[lv]
                    tpb = min(256, r * r)
                    k_asm((n_uniq,), (tpb,), (
                        np.int32(n_uniq), np.int32(self.p_ord), np.float64(self.tree.levels[lv].h),
                        self.t_nodes_g, self.z_vals_g,
                        lg["uniq_zt"], lg["uniq_zs"], lg["uniq_dx"], lg["uniq_dy"],
                        np.int32(n_pz_all), np.int32(len(rho_grid)),
                        np.int32(1 if use_cs_re else 0),
                        np.int32(1 if use_cs_im else 0),
                        rho_grid_g, gp_re_g, gp_im_g, gp_re_cs_g, gp_im_cs_g,
                        cinf_g, cinf_im_g, np.int32(1 if has_cinf_im else 0),
                        out_m.view(cp.float64),
                    ))
                    m2l_mats_gpu[lv] = out_m

        return FMMOperatorGPU(
            self.tree, self.p_ord, 1, self.W_g, self.T_child_g,
            self.level_gpu, m2l_mats_gpu, near_c128,
            self.p2p_idx_gpu, self.perm_g, self.inv_perm_g,
            m2l_svd_gpu=m2l_svd_gpu,
        )

    def probe_far_error(
        self,
        op: FMMOperatorGPU,
        rho_grid: np.ndarray,
        gp_re: np.ndarray, gp_im: np.ndarray,
        c_inf_mat: np.ndarray,
        c_inf_im_mat: Optional[np.ndarray] = None,
        n_rows: int = 8,
        n_probe: int = 4,
        seed: int = 202605,
    ) -> float:
        """
        Randomized probe self-check estimating ||(P_fmm - P_exact) q|| / ||P_fmm q||
        over `n_rows` random target rows against exact vectorized far-field summation.
        """
        if self.n == 0 or self.tree.n_levels <= 2 or (self.tree.n_bm2l_pairs == 0 and self.tree.n_m2l_pairs == 0):
            return 0.0
        rng = np.random.default_rng(seed)
        X_cpu = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(self.n, n_probe)).astype(np.complex128)
        X_g = cp.asarray(X_cpu)
        Y_tot_g = op.matvec_perm(X_g)
        Y_near_g = op.near_matvec_perm(X_g)
        Y_far_g = Y_tot_g - Y_near_g

        k_rows = min(int(n_rows), self.n)
        r_idx = rng.choice(self.n, size=k_rows, replace=False)
        Y_fmm_sub = cp.asnumpy(Y_far_g[r_idx])
        Y_tot_sub = cp.asnumpy(Y_tot_g[r_idx])
        del X_g, Y_tot_g, Y_near_g, Y_far_g

        p2p_r = self.tree.p2p_row_off
        p2p_c = self.tree.p2p_col_off
        p2p_m = self.tree.p2p_m
        p2p_n = self.tree.p2p_n
        k_coul = 8.987551792261171e9

        Y_ex_sub = np.zeros((k_rows, n_probe), dtype=np.complex128)
        for ri, gi in enumerate(r_idx):
            gi_i = int(gi)
            near_mask = np.zeros(self.n, dtype=bool)
            hit_r = np.where((p2p_r <= gi_i) & (gi_i < p2p_r + p2p_m))[0]
            for bi in hit_r:
                c0 = int(p2p_c[bi])
                near_mask[c0:c0 + int(p2p_n[bi])] = True
            hit_c = np.where((p2p_c <= gi_i) & (gi_i < p2p_c + p2p_n))[0]
            for bi in hit_c:
                r0 = int(p2p_r[bi])
                near_mask[r0:r0 + int(p2p_m[bi])] = True
            far_cols = np.where(~near_mask)[0]
            if len(far_cols) == 0:
                continue

            dr = self.centers_p[far_cols] - self.centers_p[gi_i]
            rho = np.hypot(dr[:, 0], dr[:, 1])
            R = np.sqrt(rho * rho + dr[:, 2] * dr[:, 2])
            p0 = k_coul / R
            zt = int(self.zid_p[gi_i])
            zs_far = self.zid_p[far_cols]
            ker = np.empty(len(far_cols), dtype=np.complex128)
            for zs_u in np.unique(zs_far):
                m_z = (zs_far == zs_u)
                z_lo, z_hi = (zt, int(zs_u)) if zt <= int(zs_u) else (int(zs_u), zt)
                c_re = float(c_inf_mat[z_lo, z_hi])
                c_im = float(c_inf_im_mat[z_lo, z_hi]) if c_inf_im_mat is not None else 0.0
                ker[m_z] = (
                    c_re * p0[m_z] + np.interp(rho[m_z], rho_grid, gp_re[z_lo, z_hi])
                    + 1j * (c_im * p0[m_z] + np.interp(rho[m_z], rho_grid, gp_im[z_lo, z_hi]))
                )
            Y_ex_sub[ri] = ker @ X_cpu[far_cols]

        denom = max(float(np.linalg.norm(Y_tot_sub)), float(np.linalg.norm(Y_ex_sub)), 1e-30)
        if float(np.linalg.norm(Y_ex_sub)) <= 1e-12 * denom:
            return 0.0
        return float(np.linalg.norm(Y_fmm_sub - Y_ex_sub) / denom)
