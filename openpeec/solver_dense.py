"""
Modular CUDA/CuPy GPU Backend for OpenPEEC Full-Wave Arbitrary-Angle Layered-Media MPIE.

Decoupled from geometry/PDK parsing so it works transparently with any mesh produced by
`build_arbitrary_mesh` (including V4/V5 adaptive skin-depth lanes and independent 3D nodes).

Key accelerations on NVIDIA GPUs (e.g., RTX 4090):
  1. Custom CUDA RawKernels (NVRTC) for one-time geometry assembly directly in VRAM:
     - Exact Hoer-Love (1965) / parallel Neumann / 4x4 oblique GL filament inductance L_f
     - Exact Wilton (1984) analytical panel potential P0_unit
  2. Fused per-frequency CUDA RawKernels directly in VRAM (zero matrix PCIe transfers):
     - Z_f assembly (retardation + reflected Green table interpolation + skin resistance)
     - P_tot assembly (direct Wilton retardation + exact Ghosh 1D PDF & close-GL dG_phi)
  3. Pipelined multi-threaded CPU Sommerfeld Green table precomputation overlapped with GPU solves.
  4. Equilibrated FP32-Schur Preconditioned FP64 Block-MNA Right-Preconditioned GMRES
     (delivers FP64 accuracy max|dS| < 1e-7..1e-10 with 5-10x speedup over GPU FP64 and
      30-100x+ speedup over multi-core CPU, with automatic FP64 fallback if residual > 1e-7).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as spsp
from ._xp import cp, cpsp, lu_factor, lu_solve, HAS_CUPY

from scipy.special import jv
from .green import MU0, EPS0, NLayerGreen, _proper_kz, compute_required_rho_max, build_green_rho_grid
# adaptive_aaa_sweep defined below
import ctypes
import os as _os

from ._kernels import load_kernel as _load_kernel
_GREEN_LIB = _load_kernel("_fast_green", required=False)
if _GREEN_LIB is not None:
    _c_dp = ctypes.POINTER(ctypes.c_double)
    _c_ip = ctypes.POINTER(ctypes.c_int)
    _GREEN_LIB.eval_sommerfeld_tasks_omp.argtypes = [
        ctypes.c_int, ctypes.c_int,
        _c_dp, _c_dp, _c_dp, _c_dp, _c_dp, _c_dp,
        ctypes.c_double,
        ctypes.c_int, _c_dp,
        ctypes.c_int,
        _c_dp, _c_ip,
        _c_ip, _c_ip, _c_dp, _c_dp, _c_dp, _c_dp,
        _c_ip, _c_ip, _c_dp, _c_dp, _c_dp, _c_dp,
        _c_dp, _c_dp,
        ctypes.c_int,
    ]
    if hasattr(_GREEN_LIB, "eval_hankel64_tasks_omp"):
        _GREEN_LIB.eval_hankel64_tasks_omp.argtypes = [
            ctypes.c_int, ctypes.c_int,
            _c_dp, _c_dp, _c_dp, _c_dp, _c_dp, _c_dp,
            ctypes.c_double,
            ctypes.c_int, _c_dp,
            ctypes.c_int,
            _c_dp, _c_ip,
            _c_ip, _c_ip, _c_dp, _c_dp, _c_dp, _c_dp,
            _c_dp,
            _c_ip, _c_ip, _c_dp, _c_dp,
            _c_ip, _c_ip, _c_dp, _c_dp, _c_dp, _c_dp, _c_dp,
            _c_dp, _c_dp,
            ctypes.c_int,
        ]



# ============================================================================
# Custom CUDA C++ Kernels (compiled once via NVRTC and cached by CuPy)
# ============================================================================

_CUDA_SRC = r"""
#define INV_4PI_MU0 1.0e-7
#define EPS0_VAL    8.8541878128e-12
#define M_PI_VAL    3.14159265358979323846

__device__ __forceinline__ double phi_hl(double x, double y, double z) {
    double ax = fabs(x), ay = fabs(y), az = fabs(z);
    double x2 = ax * ax, y2 = ay * ay, z2 = az * az;
    double x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
    double r = sqrt(x2 + y2 + z2);
    if (r == 0.0) return 0.0;

    double out = (1.0 / 60.0) * (x4 + y4 + z4 - 3.0 * (x2 * y2 + y2 * z2 + z2 * x2)) * r;

    double yz = sqrt(y2 + z2);
    if (ax > 0.0 && yz > 0.0)
        out += (0.25 * y2 * z2 - (y4 + z4) / 24.0) * ax * asinh(ax / yz);

    double zx = sqrt(z2 + x2);
    if (ay > 0.0 && zx > 0.0)
        out += (0.25 * z2 * x2 - (z4 + x4) / 24.0) * ay * asinh(ay / zx);

    double xy = sqrt(x2 + y2);
    if (az > 0.0 && xy > 0.0)
        out += (0.25 * x2 * y2 - (x4 + y4) / 24.0) * az * asinh(az / xy);

    if (ax > 0.0 && ay > 0.0 && az > 0.0) {
        out -= (1.0 / 6.0) * ax * ay * az * (
            x2 * atan((ay * az) / (ax * r)) +
            y2 * atan((az * ax) / (ay * r)) +
            z2 * atan((ax * ay) / (az * r))
        );
    }
    return out;
}

__device__ __forceinline__ double hl_mutual_scalar(
    double t1a1, double t1b1, double t2a1, double t2b1, double sa1, double sb1,
    double t1a2, double t1b2, double t2a2, double t2b2, double sa2, double sb2
) {
    double xs1[2] = {t1a1, t1b1}, xs2[2] = {t1a2, t1b2};
    double ys1[2] = {t2a1, t2b1}, ys2[2] = {t2a2, t2b2};
    double zs1[2] = {sa1, sb1},   zs2[2] = {sa2, sb2};
    double acc = 0.0;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
        double dx = xs1[i] - xs2[j];
        for (int k = 0; k < 2; ++k)
          for (int m = 0; m < 2; ++m) {
            double dy = ys1[k] - ys2[m];
            for (int p = 0; p < 2; ++p)
              for (int q = 0; q < 2; ++q) {
                double dz = zs1[p] - zs2[q];
                double sgn = ((i + j + k + m + p + q) & 1) ? -1.0 : 1.0;
                acc += sgn * phi_hl(dx, dy, dz);
              }
          }
      }
    double a1 = (t1b1 - t1a1) * (t2b1 - t2a1);
    double a2 = (t1b2 - t1a2) * (t2b2 - t2a2);
    return INV_4PI_MU0 * (-acc) / (a1 * a2);
}

__device__ __forceinline__ double g_thin(double u, double d) {
    return u * asinh(u / d) - hypot(u, d);
}

__device__ __forceinline__ double g_thin_collinear_safe(double u, double d) {
    double au = fabs(u);
    double r = hypot(au, d);
    if (au == 0.0) return -d;
    return au * log(au + r) - r;
}

__device__ __forceinline__ double eval_parallel_mutual_L(
    double li, double wi, double ti,
    double lj, double wj, double tj,
    double t1j, double t2j, double saj, double sbj
) {
    double d_trans = hypot(t1j, t2j);
    double s_gap = fmax(0.0, fmax(-sbj, saj - li));
    double d_3d = hypot(d_trans, s_gap);
    double xsec = fmax(wi + wj, ti + tj);

    if (d_3d < 4.0 * xsec) {
        return hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            t1j - 0.5*wj, t1j + 0.5*wj, t2j - 0.5*tj, t2j + 0.5*tj, saj, sbj
        );
    }
    double lmax = fmax(li, lj);
    if (d_3d >= 1.5 * lmax) {
        const double gl_x[4] = {0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262};
        const double gl_w[4] = {0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693};
        double d2 = d_trans * d_trans;
        double acc = 0.0;
        for (int a = 0; a < 4; ++a) {
            double sa = gl_x[a] * li;
            double wa = gl_w[a];
            for (int b = 0; b < 4; ++b) {
                double sb = saj + gl_x[b] * lj;
                double ds = sa - sb;
                acc += (wa * gl_w[b]) / sqrt(ds * ds + d2);
            }
        }
        return INV_4PI_MU0 * li * lj * acc;
    }
    if (s_gap > 0.0) {
        double I_far = g_thin_collinear_safe(li - saj, d_trans)
                     - g_thin_collinear_safe(0.0 - saj, d_trans)
                     - g_thin_collinear_safe(li - sbj, d_trans)
                     + g_thin_collinear_safe(0.0 - sbj, d_trans);
        return INV_4PI_MU0 * I_far;
    }
    double I_far = g_thin(li - saj, d_trans)
                 - g_thin(0.0 - saj, d_trans)
                 - g_thin(li - sbj, d_trans)
                 + g_thin(0.0 - sbj, d_trans);
    return INV_4PI_MU0 * I_far;
}

extern "C" __global__ void assemble_arbitrary_L_gpu(
    int n,
    const double* __restrict__ p0,
    const double* __restrict__ p1,
    const double* __restrict__ u_vec,
    const double* __restrict__ v_vec,
    const double* __restrict__ lengths,
    const double* __restrict__ widths,
    const double* __restrict__ thicks,
    double* __restrict__ out_L,
    double* __restrict__ out_Rff,
    double* __restrict__ out_rho,
    double* __restrict__ out_dot_ll
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n || j < i) return;

    double p0ix = p0[3*i], p0iy = p0[3*i+1], p0iz = p0[3*i+2];
    double p1ix = p1[3*i], p1iy = p1[3*i+1], p1iz = p1[3*i+2];
    double cix = 0.5*(p0ix + p1ix), ciy = 0.5*(p0iy + p1iy), ciz = 0.5*(p0iz + p1iz);
    double uix = u_vec[3*i], uiy = u_vec[3*i+1], uiz = u_vec[3*i+2];
    double vix = v_vec[3*i], viy = v_vec[3*i+1];
    double li = lengths[i], wi = widths[i], ti = thicks[i];

    long long idx_ij = (long long)i * n + j;
    long long idx_ji = (long long)j * n + i;

    if (i == j) {
        out_Rff[idx_ij] = 0.0;
        out_rho[idx_ij] = 0.0;
        if (li <= 1e-8) {
            out_L[idx_ij] = 0.0;
            out_dot_ll[idx_ij] = 0.0;
            return;
        }
        out_L[idx_ij] = hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li
        );
        out_dot_ll[idx_ij] = li * li;
        return;
    }

    double p0jx = p0[3*j], p0jy = p0[3*j+1], p0jz = p0[3*j+2];
    double p1jx = p1[3*j], p1jy = p1[3*j+1], p1jz = p1[3*j+2];
    double cjx = 0.5*(p0jx + p1jx), cjy = 0.5*(p0jy + p1jy), cjz = 0.5*(p0jz + p1jz);
    double ujx = u_vec[3*j], ujy = u_vec[3*j+1], ujz = u_vec[3*j+2];
    double lj = lengths[j], wj = widths[j], tj = thicks[j];

    double dcx = cix - cjx, dcy = ciy - cjy, dcz = ciz - cjz;
    double r_cc = sqrt(dcx*dcx + dcy*dcy + dcz*dcz);
    double rho_cc = hypot(dcx, dcy);
    double dot_u = uix*ujx + uiy*ujy + uiz*ujz;

    out_Rff[idx_ij] = out_Rff[idx_ji] = r_cc;
    out_rho[idx_ij] = out_rho[idx_ji] = rho_cc;
    out_dot_ll[idx_ij] = out_dot_ll[idx_ji] = dot_u * li * lj;

    if (li <= 1e-8 || lj <= 1e-8 || fabs(dot_u) < 1e-12) {
        out_L[idx_ij] = out_L[idx_ji] = 0.0;
        if (li <= 1e-8 || lj <= 1e-8) out_dot_ll[idx_ij] = out_dot_ll[idx_ji] = 0.0;
        return;
    }

    double val = 0.0;
    if (fabs(dot_u) > 0.999999 && fabs(uiz) < 0.01 && fabs(ujz) < 0.01) {
        double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
        double d0x = p0jx - p0ix, d0y = p0jy - p0iy;
        double d1x = p1jx - p0ix, d1y = p1jy - p0iy;
        double s0j = d0x*uix + d0y*uiy;
        double s1j = d1x*uix + d1y*uiy;
        double saj = fmin(s0j, s1j), sbj = fmax(s0j, s1j);
        double t1j = 0.5*((d0x + d1x)*vix + (d0y + d1y)*viy);
        double t2j = cjz - ciz;
        val = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, t1j, t2j, saj, sbj);
    } else if (fabs(dot_u) > 0.999999 && fabs(uiz) > 0.99) {
        double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
        double dx = cjx - cix, dy = cjy - ciy;
        double sai = fmin(p0iz, p1iz);
        double saj = fmin(p0jz, p1jz) - sai;
        double sbj = fmax(p0jz, p1jz) - sai;
        val = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, dx, dy, saj, sbj);
    } else {
        const double gl_x[4] = {0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262};
        const double gl_w[4] = {0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693};
        double gmd_i = 0.22313 * (wi + ti);
        double gmd_j = 0.22313 * (wj + tj);
        double gmd2 = 0.25 * (gmd_i + gmd_j) * (gmd_i + gmd_j);
        double acc = 0.0;
        for (int a = 0; a < 4; ++a) {
            double ax = p0ix + gl_x[a] * (p1ix - p0ix);
            double ay = p0iy + gl_x[a] * (p1iy - p0iy);
            double az = p0iz + gl_x[a] * (p1iz - p0iz);
            for (int b = 0; b < 4; ++b) {
                double bx = p0jx + gl_x[b] * (p1jx - p0jx);
                double by = p0jy + gl_x[b] * (p1jy - p0jy);
                double bz = p0jz + gl_x[b] * (p1jz - p0jz);
                double dx = ax - bx, dy = ay - by, dz = az - bz;
                double d = sqrt(dx*dx + dy*dy + dz*dz + gmd2);
                acc += (gl_w[a] * gl_w[b]) / d;
            }
        }
        val = INV_4PI_MU0 * dot_u * li * lj * acc;
    }
    out_L[idx_ij] = out_L[idx_ji] = val;
}

__device__ __forceinline__ double rect_self_pot(double a, double b) {
    double r = hypot(a, b);
    double val = (a*a*a + b*b*b - r*r*r) / (3.0 * a * b)
               + a * asinh(b / a)
               + b * asinh(a / b);
    return 2.0 * val / (a * b);
}

__device__ __forceinline__ double wilton_corner_F(double x, double y, double z) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double r = sqrt(x2 + y2 + z2);
    double val = 0.0;
    double ryz = sqrt(y2 + z2);
    if (fabs(y) > 0.0 && ryz > 1e-30) val += y * asinh(x / ryz);
    double rxz = sqrt(x2 + z2);
    if (fabs(x) > 0.0 && rxz > 1e-30) val += x * asinh(y / rxz);
    if (z > 1e-18 && r > 1e-30) val -= z * atan2(x * y, z * r);
    return val;
}

__device__ __forceinline__ double wilton_rect_pot(
    double px, double py, double pz,
    double cx, double cy, double cz,
    double ux, double uy, double uz,
    double vx, double vy, double vz,
    double lu, double lv
) {
    double dx = px - cx, dy = py - cy, dz = pz - cz;
    double u0 = dx * ux + dy * uy + dz * uz;
    double v0 = dx * vx + dy * vy + dz * vz;
    double nx = uy * vz - uz * vy;
    double ny = uz * vx - ux * vz;
    double nz = ux * vy - uy * vx;
    double w0 = fabs(dx * nx + dy * ny + dz * nz);
    double a = 0.5 * lu, b = 0.5 * lv;
    double xm = -a - u0, xp = a - u0;
    double ym = -b - v0, yp = b - v0;
    double I = wilton_corner_F(xp, yp, w0)
             - wilton_corner_F(xm, yp, w0)
             - wilton_corner_F(xp, ym, w0)
             + wilton_corner_F(xm, ym, w0);
    return I / (lu * lv);
}

__device__ __forceinline__ double coaxial_rect_F(double x, double y, double z, double a, double b) {
    double r = sqrt(x * x + y * y + z * z);
    double t1 = 0.0;
    if (y > 0.0) {
        double d1 = sqrt(y * y + z * z);
        if (d1 > 0.0) t1 += y * asinh(x / d1);
    }
    if (x > 0.0) {
        double d2 = sqrt(x * x + z * z);
        if (d2 > 0.0) t1 += x * asinh(y / d2);
    }
    if (z > 0.0 && x > 0.0 && y > 0.0 && r > 0.0) {
        t1 -= z * atan((x * y) / (z * r));
    }
    double t2 = 0.5 * y * r;
    double d2sq = x * x + z * z;
    if (d2sq > 0.0) t2 += 0.5 * d2sq * asinh(y / sqrt(d2sq));
    double t3 = 0.5 * x * r;
    double d1sq = y * y + z * z;
    if (d1sq > 0.0) t3 += 0.5 * d1sq * asinh(x / sqrt(d1sq));
    double t4 = (r * r * r) / 3.0;
    return a * b * t1 - b * t2 - a * t3 + t4;
}

__device__ __forceinline__ double exact_coaxial_rect_pot(double a, double b, double dz) {
    double z = fabs(dz);
    double val = coaxial_rect_F(a, b, z, a, b)
               - coaxial_rect_F(a, 0.0, z, a, b)
               - coaxial_rect_F(0.0, b, z, a, b)
               + coaxial_rect_F(0.0, 0.0, z, a, b);
    return 4.0 * val / (a * a * b * b);
}


__device__ __forceinline__ double exact_rect_G4(double x, double y, double z) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double r = sqrt(x2 + y2 + z2);
    double az = fabs(z);
    double val = -(x2 + y2 - 2.0 * z2) * r / 6.0;
    if (az <= 1e-18) {
        double ay = fabs(y), ax = fabs(x);
        if (ax > 0.0 && ay > 1e-30) val += 0.5 * y2 * x * asinh(x / ay);
        if (ay > 0.0 && ax > 1e-30) val += 0.5 * x2 * y * asinh(y / ax);
        return val;
    }
    double ryz = sqrt(y2 + z2);
    if (fabs(x) > 0.0 && ryz > 1e-30) {
        val += 0.5 * (y2 - z2) * x * asinh(x / ryz);
    }
    double rxz = sqrt(x2 + z2);
    if (fabs(y) > 0.0 && rxz > 1e-30) {
        val += 0.5 * (x2 - z2) * y * asinh(y / rxz);
    }
    if (r > 1e-30) {
        val -= x * y * az * atan2(x * y, az * r);
    }
    return val;
}

__device__ __forceinline__ bool try_exact_parallel_rect_pot(
    double cix, double ciy, double ciz,
    double uix, double uiy, double uiz,
    double vix, double viy, double viz,
    double lui, double lvi,
    double cjx, double cjy, double cjz,
    double ujx, double ujy, double ujz,
    double vjx, double vjy, double vjz,
    double luj, double lvj,
    double r,
    double& out_pot
) {
    // Guard against 4th-order difference cancellation for tiny slivers far apart
    double smax_loc = max(max(lui, lvi), max(luj, lvj));
    if (r >= 1.6 * smax_loc) return false;
    double smin = min(min(lui, lvi), min(luj, lvj));
    if (r > 0.0 && smin <= 0.05 * r) return false;
    // Check parallel planes: |n_i . n_j| > 0.999999
    double nix = uiy*viz - uiz*viy, niy = uiz*vix - uix*viz, niz = uix*viy - uiy*vix;
    double njx = ujy*vjz - ujz*vjy, njy = ujz*vjx - ujx*vjz, njz = ujx*vjy - ujy*vjx;
    if (fabs(nix*njx + niy*njy + niz*njz) < 0.999999) return false;
    // Check axis-aligned in-plane orientation: |u_i . u_j| ~ 1 or |u_i . v_j| ~ 1
    double uu = fabs(uix*ujx + uiy*ujy + uiz*ujz);
    double uv = fabs(uix*vjx + uiy*vjy + uiz*vjz);
    double luj_eff, lvj_eff;
    if (uu > 0.999999) {
        luj_eff = luj; lvj_eff = lvj;
    } else if (uv > 0.999999) {
        luj_eff = lvj; lvj_eff = luj;
    } else {
        return false;
    }
    double dcx = cjx - cix, dcy = cjy - ciy, dcz = cjz - ciz;
    double u0 = dcx*uix + dcy*uiy + dcz*uiz;
    double v0 = dcx*vix + dcy*viy + dcz*viz;
    double w0 = fabs(dcx*nix + dcy*niy + dcz*niz);
    if (w0 >= 0.35 * smax_loc) return false;

    const double xi[2] = { -0.5 * lui, 0.5 * lui };
    const double xj[2] = { u0 - 0.5 * luj_eff, u0 + 0.5 * luj_eff };
    const double yi[2] = { -0.5 * lvi, 0.5 * lvi };
    const double yj[2] = { v0 - 0.5 * lvj_eff, v0 + 0.5 * lvj_eff };
    const double sg[2] = { -1.0, 1.0 };
    double tot = 0.0;
    for (int p = 0; p < 2; ++p) {
        for (int q = 0; q < 2; ++q) {
            double dx = xi[p] - xj[q];
            double spq = sg[p] * sg[q];
            for (int rr = 0; rr < 2; ++rr) {
                for (int tt = 0; tt < 2; ++tt) {
                    double dy = yi[rr] - yj[tt];
                    tot += (spq * sg[rr] * sg[tt]) * exact_rect_G4(dx, dy, w0);
                }
            }
        }
    }
    out_pot = tot / (lui * lvi * luj_eff * lvj_eff);
    return isfinite(out_pot) && out_pot > 0.0;
}

extern "C" __global__ void assemble_panel_p0_wilton_gpu(
    int n,
    const double* __restrict__ centers,
    const double* __restrict__ u_vecs,
    const double* __restrict__ v_vecs,
    const double* __restrict__ len_u,
    const double* __restrict__ len_v,
    double k_coul,
    double* __restrict__ out_P0,
    double* __restrict__ out_Rpp
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n || j < i) return;

    long long idx_ij = (long long)i * n + j;
    long long idx_ji = (long long)j * n + i;

    double cix = centers[3*i], ciy = centers[3*i+1], ciz = centers[3*i+2];
    double lui = len_u[i], lvi = len_v[i];

    if (i == j) {
        out_Rpp[idx_ij] = 0.0;
        out_P0[idx_ij] = k_coul * rect_self_pot(lui, lvi);
        return;
    }

    double cjx = centers[3*j], cjy = centers[3*j+1], cjz = centers[3*j+2];
    double dx = cix - cjx, dy = ciy - cjy, dz = ciz - cjz;
    double r = sqrt(dx*dx + dy*dy + dz*dz);
    out_Rpp[idx_ij] = out_Rpp[idx_ji] = r;

    double luj = len_u[j], lvj = len_v[j];
    double smax = fmax(fmax(lui, lvi), fmax(luj, lvj));
    double uix0 = u_vecs[3*i], uiy0 = u_vecs[3*i+1], uiz0 = u_vecs[3*i+2];
    double vix0 = v_vecs[3*i], viy0 = v_vecs[3*i+1], viz0 = v_vecs[3*i+2];
    double ujx0 = u_vecs[3*j], ujy0 = u_vecs[3*j+1], ujz0 = u_vecs[3*j+2];
    double vjx0 = v_vecs[3*j], vjy0 = v_vecs[3*j+1], vjz0 = v_vecs[3*j+2];
    bool both_h = (fabs(uiz0) < 1e-6 && fabs(viz0) < 1e-6 && fabs(ujz0) < 1e-6 && fabs(vjz0) < 1e-6);
    bool coaxial_p = both_h && (hypot(dx, dy) < 1e-9)
        && ((fabs(uix0*ujx0 + uiy0*ujy0) > 0.9999 && fabs(lui - luj) < 1e-9 && fabs(lvi - lvj) < 1e-9)
         || (fabs(uix0*vjx0 + uiy0*vjy0) > 0.9999 && fabs(lui - lvj) < 1e-9 && fabs(lvi - luj) < 1e-9));
    double val;
    double exact_p = 0.0;
    if (coaxial_p) {
        val = k_coul * exact_coaxial_rect_pot(lui, lvi, dz);
    } else if (r < 2.5 * smax && try_exact_parallel_rect_pot(
                   cix, ciy, ciz, uix0, uiy0, uiz0, vix0, viy0, viz0, lui, lvi,
                   cjx, cjy, cjz, ujx0, ujy0, ujz0, vjx0, vjy0, vjz0, luj, lvj, r, exact_p)) {
        val = k_coul * exact_p;
    } else if (both_h && r < 1.6 * smax && fabs(dz) < 0.12e-6) {
        const double x5[5] = { -0.45308992296933199, -0.26923465505284155, 0.0, 0.26923465505284155, 0.45308992296933199 };
        const double w5[5] = {  0.11846344252809454,  0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454 };
        double acc_ij = 0.0, acc_ji = 0.0;
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                double wab = w5[a] * w5[b];
                double px = cix + x5[a]*lui*uix0 + x5[b]*lvi*vix0;
                double py = ciy + x5[a]*lui*uiy0 + x5[b]*lvi*viy0;
                double pz = ciz + x5[a]*lui*uiz0 + x5[b]*lvi*viz0;
                acc_ij += wab * wilton_rect_pot(px, py, pz, cjx, cjy, cjz, ujx0, ujy0, ujz0, vjx0, vjy0, vjz0, luj, lvj);
                double qx = cjx + x5[a]*luj*ujx0 + x5[b]*lvj*vjx0;
                double qy = cjy + x5[a]*luj*ujy0 + x5[b]*lvj*vjy0;
                double qz = cjz + x5[a]*luj*ujz0 + x5[b]*lvj*vjz0;
                acc_ji += wab * wilton_rect_pot(qx, qy, qz, cix, ciy, ciz, uix0, uiy0, uiz0, vix0, viy0, viz0, lui, lvi);
            }
        }
        val = k_coul * 0.5 * (acc_ij + acc_ji);
    } else if (r < 2.5 * smax) {
        const double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
        const double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double ujx = u_vecs[3*j], ujy = u_vecs[3*j+1], ujz = u_vecs[3*j+2];
        double vjx = v_vecs[3*j], vjy = v_vecs[3*j+1], vjz = v_vecs[3*j+2];
        double acc_ij = 0.0, acc_ji = 0.0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double wab = w3[a] * w3[b];
                double px = cix + x3[a]*lui*uix + x3[b]*lvi*vix;
                double py = ciy + x3[a]*lui*uiy + x3[b]*lvi*viy;
                double pz = ciz + x3[a]*lui*uiz + x3[b]*lvi*viz;
                acc_ij += wab * wilton_rect_pot(px, py, pz, cjx, cjy, cjz, ujx, ujy, ujz, vjx, vjy, vjz, luj, lvj);

                double qx = cjx + x3[a]*luj*ujx + x3[b]*lvj*vjx;
                double qy = cjy + x3[a]*luj*ujy + x3[b]*lvj*vjy;
                double qz = cjz + x3[a]*luj*ujz + x3[b]*lvj*vjz;
                acc_ji += wab * wilton_rect_pot(qx, qy, qz, cix, ciy, ciz, uix, uiy, uiz, vix, viy, viz, lui, lvi);
            }
        }
        val = k_coul * 0.5 * (acc_ij + acc_ji);
    } else if (r < 5.0 * smax) {
        const double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
        const double w2[2] = { 0.5, 0.5 };
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double ujx = u_vecs[3*j], ujy = u_vecs[3*j+1], ujz = u_vecs[3*j+2];
        double vjx = v_vecs[3*j], vjy = v_vecs[3*j+1], vjz = v_vecs[3*j+2];
        double acc = 0.0;
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                double px = cix + x2[a]*lui*uix + x2[b]*lvi*vix;
                double py = ciy + x2[a]*lui*uiy + x2[b]*lvi*viy;
                double pz = ciz + x2[a]*lui*uiz + x2[b]*lvi*viz;
                acc += w2[a]*w2[b] * wilton_rect_pot(px, py, pz, cjx, cjy, cjz, ujx, ujy, ujz, vjx, vjy, vjz, luj, lvj);
            }
        val = k_coul * acc;
    } else {
        val = k_coul / r;
    }
    out_P0[idx_ij] = out_P0[idx_ji] = val;
}

__device__ __forceinline__ void interp_tab_complex_dev(
    double rho, int n_grid, const double* __restrict__ rho_grid,
    const double* __restrict__ tab_re, const double* __restrict__ tab_im,
    double& out_re, double& out_im
) {
    if (rho <= rho_grid[0]) {
        out_re = tab_re[0]; out_im = tab_im[0]; return;
    }
    if (rho >= rho_grid[n_grid - 1]) {
        out_re = tab_re[n_grid - 1]; out_im = tab_im[n_grid - 1]; return;
    }
    int lo = 0, hi = n_grid - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (rho_grid[mid] <= rho) lo = mid;
        else hi = mid;
    }
    double t = (rho - rho_grid[lo]) / (rho_grid[hi] - rho_grid[lo]);
    out_re = tab_re[lo] + t * (tab_re[hi] - tab_re[lo]);
    out_im = tab_im[lo] + t * (tab_im[hi] - tab_im[lo]);
}

extern "C" __global__ void assemble_Zf_gpu(
    int nf,
    double w,
    double kA,
    double rad_coeff,
    int bochner_rad,
    const double* __restrict__ r_eff,
    const double* __restrict__ x_eff,
    const double* __restrict__ L_f,
    const double* __restrict__ R_ff,
    const double* __restrict__ rho_ff,
    const double* __restrict__ dot_ll,
    const int* __restrict__ fil_zid,
    int n_fz,
    int n_grid,
    const double* __restrict__ rho_grid,
    const double* __restrict__ ga_re, // (n_fz, n_fz, n_grid)
    const double* __restrict__ ga_im,
    double* __restrict__ out_Zf       // interleaved complex128 (2 * nf * nf)
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nf || j >= nf || j < i) return;

    long long idx_ij = (long long)i * nf + j;
    long long idx_ji = (long long)j * nf + i;

    double lf = L_f[idx_ij];
    double rff = R_ff[idx_ij];
    double ang = kA * rff;
    double s_ang, c_ang;
    sincos(ang, &s_ang, &c_ang);
    double re, im;
    if (bochner_rad) {
        // Exact smooth Bochner-PSD free-space radiation real part: (w*mu0*k0/4pi) * dot_ll * sinc(k0*R)
        // Automatically includes diagonal self-radiation +(w*mu0*k0/4pi)*l_i^2 with ZERO Jensen 1/r bias!
        double sinc_val = (ang > 1e-12) ? (s_ang / ang) : 1.0;
        re = rad_coeff * dot_ll[idx_ij] * sinc_val;
        im = w * lf * c_ang;
    } else {
        re = w * lf * s_ang;
        im = w * lf * c_ang;
    }
    if (i == j) {
        re += r_eff[i];
        if (x_eff && im > 0.0) {
            double x_add = x_eff[i];
            if (im + x_add < 0.25 * im) x_add = -0.75 * im;
            im += x_add;
        }
    }

    int zi = fil_zid[i];
    int zj = fil_zid[j];
    if (zi >= 0 && zj >= 0) {
        int off = (zi * n_fz + zj) * n_grid;
        double vr, vi;
        interp_tab_complex_dev(rho_ff[idx_ij], n_grid, rho_grid, ga_re + off, ga_im + off, vr, vi);
        double dll = dot_ll[idx_ij];
        re += dll * vr;
        im += dll * vi;
    }

    out_Zf[2 * idx_ij]     = re;
    out_Zf[2 * idx_ij + 1] = im;
    if (i != j) {
        out_Zf[2 * idx_ji]     = re;
        out_Zf[2 * idx_ji + 1] = im;
    }
}

__device__ __forceinline__ double ghosh_rect_pdf_dev(double rho, double a, double b) {
    if (rho <= 0.0) return 0.0;
    double rmax = sqrt(a * a + b * b);
    if (rho >= rmax) return 0.0;
    double phi;
    if (rho <= a) {
        phi = 0.5 * M_PI_VAL * a * b - (a + b) * rho + 0.5 * rho * rho;
    } else if (rho <= b) {
        phi = a * b * asin(a / rho) + b * sqrt(fmax(0.0, rho * rho - a * a)) - b * rho - 0.5 * a * a;
    } else {
        phi = a * b * (asin(a / rho) + asin(b / rho) - 0.5 * M_PI_VAL)
            + a * sqrt(fmax(0.0, rho * rho - b * b))
            + b * sqrt(fmax(0.0, rho * rho - a * a))
            - 0.5 * (a * a + b * b + rho * rho);
    }
    return (4.0 * rho / (a * a * b * b)) * fmax(0.0, phi);
}

extern "C" __global__ void assemble_Ptot_gpu(
    int np_cnt,
    const double* __restrict__ P0_unit,
    const double* __restrict__ R_pp,
    const double* __restrict__ centers,
    const double* __restrict__ u_vecs,
    const double* __restrict__ v_vecs,
    const double* __restrict__ len_u,
    const double* __restrict__ len_v,
    const int* __restrict__ pan_zid,
    int n_pz,
    int n_grid,
    const double* __restrict__ rho_grid,
    const double* __restrict__ gp_re,     // (n_pz, n_pz, n_grid)
    const double* __restrict__ gp_im,
    const double* __restrict__ c_inf_mat, // (n_pz, n_pz) Re(C_inf)
    const double* __restrict__ c_inf_im_mat, // (n_pz, n_pz) Im(C_inf), nullable
    const double* __restrict__ k_pair_mat,// (n_pz, n_pz)
    int static_direct,
    double* __restrict__ out_P            // interleaved complex128 (2 * np * np)
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= np_cnt || j >= np_cnt || j < i) return;

    long long idx_ij = (long long)i * np_cnt + j;
    long long idx_ji = (long long)j * np_cnt + i;

    int zi = pan_zid[i];
    int zj = pan_zid[j];
    int zpair = zi * n_pz + zj;
    double c_inf_re = c_inf_mat[zpair];
    double c_inf_im = c_inf_im_mat ? c_inf_im_mat[zpair] : 0.0;
    double k_pair = k_pair_mat[zpair];
    const double* tab_re = gp_re + zpair * n_grid;
    const double* tab_im = gp_im + zpair * n_grid;

    double p0 = P0_unit[idx_ij];
    double dir_re, dir_im;
    if (static_direct) {
        dir_re = c_inf_re * p0;
        dir_im = c_inf_im * p0;
    } else if (i == j) {
        double k_s = k_pair / (4.0 * M_PI_VAL * EPS0_VAL);
        dir_re = c_inf_re * p0 + c_inf_im * k_s;
        dir_im = c_inf_im * p0 - c_inf_re * k_s;
    } else {
        double ang = k_pair * R_pp[idx_ij];
        double s_ang, c_ang;
        sincos(ang, &s_ang, &c_ang);
        double re_p = p0 * c_ang;
        double im_p = -p0 * s_ang;
        dir_re = c_inf_re * re_p - c_inf_im * im_p;
        dir_im = c_inf_re * im_p + c_inf_im * re_p;
    }

    double cix = centers[3*i], ciy = centers[3*i+1], ciz = centers[3*i+2];
    double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
    double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
    double lui = len_u[i], lvi = len_v[i];

    double cjx_c = centers[3*j], cjy_c = centers[3*j+1], cjz_c = centers[3*j+2];
    double ujx_c = u_vecs[3*j], ujy_c = u_vecs[3*j+1], ujz_c = u_vecs[3*j+2];
    double vjx_c = v_vecs[3*j], vjy_c = v_vecs[3*j+1], vjz_c = v_vecs[3*j+2];
    double luj_c = len_u[j], lvj_c = len_v[j];
    bool both_horiz = (fabs(uiz) < 1e-6 && fabs(viz) < 1e-6 && fabs(ujz_c) < 1e-6 && fabs(vjz_c) < 1e-6);
    bool coaxial_mim = (i != j) && both_horiz
        && (hypot(cix - cjx_c, ciy - cjy_c) < 1e-9)
        && ((fabs(uix*ujx_c + uiy*ujy_c) > 0.9999 && fabs(lui - luj_c) < 1e-9 && fabs(lvi - lvj_c) < 1e-9)
         || (fabs(uix*vjx_c + uiy*vjy_c) > 0.9999 && fabs(lui - lvj_c) < 1e-9 && fabs(lvi - luj_c) < 1e-9));

    double dgp_re = 0.0, dgp_im = 0.0;
    if (i == j || coaxial_mim) {
        bool is_horiz = (fabs(uiz) < 1e-6 && fabs(viz) < 1e-6);
        if (is_horiz) {
            double a = fmin(lui, lvi), b = fmax(lui, lvi);
            double rmax = sqrt(a * a + b * b);
            const int NQ = 64;
            double dt = 1.0 / NQ;
            double wsum = 0.0, rsum = 0.0, isum = 0.0;
            for (int k = 0; k < NQ; ++k) {
                double t = (k + 0.5) * dt;
                double rho = rmax * t * t * t;
                double drho = 3.0 * rmax * t * t * dt;
                double wt = ghosh_rect_pdf_dev(rho, a, b) * drho;
                double vr, vi;
                interp_tab_complex_dev(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                rsum += wt * vr;
                isum += wt * vi;
                wsum += wt;
            }
            double invw = 1.0 / fmax(wsum, 1e-30);
            dgp_re = rsum * invw;
            dgp_im = isum * invw;
        } else {
            double lh_u = lui * sqrt(uix*uix + uiy*uiy);
            double lh_v = lvi * sqrt(vix*vix + viy*viy);
            double lh = fmax(lh_u, lh_v);
            if (lh < 1e-12) {
                interp_tab_complex_dev(0.0, n_grid, rho_grid, tab_re, tab_im, dgp_re, dgp_im);
            } else {
                const int NQ = 32;
                double dt = 1.0 / NQ;
                double wsum = 0.0, rsum = 0.0, isum = 0.0;
                for (int k = 0; k < NQ; ++k) {
                    double t = (k + 0.5) * dt;
                    double rho = lh * t * t;
                    double drho = 2.0 * lh * t * dt;
                    double wt = (2.0 / lh) * (1.0 - rho / lh) * drho;
                    double vr, vi;
                    interp_tab_complex_dev(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                    rsum += wt * vr;
                    isum += wt * vi;
                    wsum += wt;
                }
                double invw = 1.0 / fmax(wsum, 1e-30);
                dgp_re = rsum * invw;
                dgp_im = isum * invw;
            }
        }
    } else {
        double cjx = centers[3*j], cjy = centers[3*j+1];
        double dx = cix - cjx, dy = ciy - cjy;
        double rho_cc = sqrt(dx*dx + dy*dy);
        double luj = len_u[j], lvj = len_v[j];
        double smax = fmax(fmax(lui, lvi), fmax(luj, lvj));
        if (both_horiz && rho_cc < 1.55 * smax && fabs(ciz - cjz_c) < 0.12e-6 && fabs(tab_re[0]) > 5.0e13) {
            const double x6[6] = { -0.46623475710157600, -0.33060469323313224, -0.11930959304159845, 0.11930959304159845, 0.33060469323313224, 0.46623475710157600 };
            const double w6[6] = {  0.08566224618958517,  0.18038078652406930,  0.23395696728634552, 0.23395696728634552, 0.18038078652406930, 0.08566224618958517 };
            const double x7[7] = { -0.47455395617137920, -0.37076559279969723, -0.20292257568869860, 0.0, 0.20292257568869860, 0.37076559279969723, 0.47455395617137920 };
            const double w7[7] = {  0.06474248308443485,  0.13985269574463834,  0.19091502525255947, 0.20897959183673470, 0.19091502525255947, 0.13985269574463834, 0.06474248308443485 };
            int pa = (zi <= zj) ? i : j;
            int pb = (zi <= zj) ? j : i;
            double cax = centers[3*pa], cay = centers[3*pa+1];
            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
            double lua = len_u[pa], lva = len_v[pa];
            double cbx = centers[3*pb], cby = centers[3*pb+1];
            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
            double lub = len_u[pb], lvb = len_v[pb];
            double rsum = 0.0, isum = 0.0;
            for (int a1 = 0; a1 < 6; ++a1) {
                for (int a2 = 0; a2 < 6; ++a2) {
                    double wa = w6[a1] * w6[a2];
                    double px = cax + x6[a1]*lua*uax + x6[a2]*lva*vax;
                    double py = cay + x6[a1]*lua*uay + x6[a2]*lva*vay;
                    for (int b1 = 0; b1 < 7; ++b1) {
                        for (int b2 = 0; b2 < 7; ++b2) {
                            double wb = w7[b1] * w7[b2];
                            double qx = cbx + x7[b1]*lub*ubx + x7[b2]*lvb*vbx;
                            double qy = cby + x7[b1]*lub*uby + x7[b2]*lvb*vby;
                            double rho = sqrt((px - qx)*(px - qx) + (py - qy)*(py - qy));
                            double vr, vi;
                            interp_tab_complex_dev(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                            rsum += wa * wb * vr;
                            isum += wa * wb * vi;
                        }
                    }
                }
            }
            dgp_re = rsum;
            dgp_im = isum;
        } else if (rho_cc < 2.2 * smax && fabs(ciz - cjz_c) < 0.25e-6 && fabs(tab_re[0]) > 5.0e13) {
            // Ultra-thin MIM (< 250 nm) sharp image-spike quadrature: 4x4 x 5x5 GL resolves touching-edge 50 nm spikes!
            const double x4[4] = { -0.43056815579702624, -0.16999052179242813, 0.16999052179242813, 0.43056815579702624 };
            const double w4[4] = {  0.17392742256872693,  0.32607257743127310, 0.32607257743127310, 0.17392742256872693 };
            const double x5[5] = { -0.45308992296933199, -0.26923465505284155, 0.0, 0.26923465505284155, 0.45308992296933199 };
            const double w5[5] = {  0.11846344252809454,  0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454 };
            int pa = (zi <= zj) ? i : j;
            int pb = (zi <= zj) ? j : i;
            double cax = centers[3*pa], cay = centers[3*pa+1];
            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
            double lua = len_u[pa], lva = len_v[pa];
            double cbx = centers[3*pb], cby = centers[3*pb+1];
            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
            double lub = len_u[pb], lvb = len_v[pb];
            double rsum = 0.0, isum = 0.0;
            for (int a1 = 0; a1 < 4; ++a1) {
                for (int a2 = 0; a2 < 4; ++a2) {
                    double wa = w4[a1] * w4[a2];
                    double px = cax + x4[a1]*lua*uax + x4[a2]*lva*vax;
                    double py = cay + x4[a1]*lua*uay + x4[a2]*lva*vay;
                    for (int b1 = 0; b1 < 5; ++b1) {
                        for (int b2 = 0; b2 < 5; ++b2) {
                            double wb = w5[b1] * w5[b2];
                            double qx = cbx + x5[b1]*lub*ubx + x5[b2]*lvb*vbx;
                            double qy = cby + x5[b1]*lub*uby + x5[b2]*lvb*vby;
                            double rho = sqrt((px - qx)*(px - qx) + (py - qy)*(py - qy));
                            double vr, vi;
                            interp_tab_complex_dev(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                            rsum += wa * wb * vr;
                            isum += wa * wb * vi;
                        }
                    }
                }
            }
            dgp_re = rsum;
            dgp_im = isum;
        } else if (rho_cc < 1.8 * smax) {
            const double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
            const double w2[2] = { 0.5, 0.5 };
            const double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
            const double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
            // Match CPU za <= zb ordering: panel a (2x2) has lower z_id (or smaller index if same z_id)
            int pa = (zi <= zj) ? i : j;
            int pb = (zi <= zj) ? j : i;
            double cax = centers[3*pa], cay = centers[3*pa+1];
            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
            double lua = len_u[pa], lva = len_v[pa];
            double cbx = centers[3*pb], cby = centers[3*pb+1];
            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
            double lub = len_u[pb], lvb = len_v[pb];
            double rsum = 0.0, isum = 0.0;
            for (int a1 = 0; a1 < 2; ++a1) {
                for (int a2 = 0; a2 < 2; ++a2) {
                    double wa = w2[a1] * w2[a2];
                    double px = cax + x2[a1]*lua*uax + x2[a2]*lva*vax;
                    double py = cay + x2[a1]*lua*uay + x2[a2]*lva*vay;
                    for (int b1 = 0; b1 < 3; ++b1) {
                        for (int b2 = 0; b2 < 3; ++b2) {
                            double wb = w3[b1] * w3[b2];
                            double qx = cbx + x3[b1]*lub*ubx + x3[b2]*lvb*vbx;
                            double qy = cby + x3[b1]*lub*uby + x3[b2]*lvb*vby;
                            double rho = sqrt((px - qx)*(px - qx) + (py - qy)*(py - qy));
                            double vr, vi;
                            interp_tab_complex_dev(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                            rsum += wa * wb * vr;
                            isum += wa * wb * vi;
                        }
                    }
                }
            }
            dgp_re = rsum;
            dgp_im = isum;
        } else {
            interp_tab_complex_dev(rho_cc, n_grid, rho_grid, tab_re, tab_im, dgp_re, dgp_im);
        }
    }

    double tot_re = dir_re + dgp_re;
    double tot_im = dir_im + dgp_im;
    out_P[2 * idx_ij]     = tot_re;
    out_P[2 * idx_ij + 1] = tot_im;
    if (i != j) {
        out_P[2 * idx_ji]     = tot_re;
        out_P[2 * idx_ji + 1] = tot_im;
    }
}
"""

_FAST_LIB = _load_kernel("_fast_kernels", required=False)
if _FAST_LIB is not None:
    _c_dp2 = ctypes.POINTER(ctypes.c_double)
    _c_ip2 = ctypes.POINTER(ctypes.c_int)
    _FAST_LIB.assemble_arbitrary_L_cpp.argtypes = [
        ctypes.c_int, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2,
        _c_dp2, _c_dp2, _c_dp2, _c_dp2, ctypes.c_int,
    ]
    _FAST_LIB.assemble_panel_p0_wilton_cpp.argtypes = [
        ctypes.c_int, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, ctypes.c_double,
        _c_dp2, _c_dp2, ctypes.c_int,
    ]
    if hasattr(_FAST_LIB, "assemble_Zf_cpp"):
        _FAST_LIB.assemble_Zf_cpp.argtypes = [
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2,
            _c_ip2, ctypes.c_int, ctypes.c_int, _c_dp2, _c_dp2, _c_dp2, _c_dp2, ctypes.c_int,
        ]
    if hasattr(_FAST_LIB, "assemble_Ptot_cpp"):
        _FAST_LIB.assemble_Ptot_cpp.argtypes = [
            ctypes.c_int, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2,
            _c_ip2, ctypes.c_int, ctypes.c_int, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2, _c_dp2,
            ctypes.c_int, _c_dp2, ctypes.c_int,
        ]

if HAS_CUPY:
    _MOD = cp.RawModule(code=_CUDA_SRC, options=("--std=c++14",))
    _K_ASM_L = _MOD.get_function("assemble_arbitrary_L_gpu")
    _K_ASM_P0 = _MOD.get_function("assemble_panel_p0_wilton_gpu")
    _K_ASM_ZF = _MOD.get_function("assemble_Zf_gpu")
    _K_ASM_PTOT = _MOD.get_function("assemble_Ptot_gpu")
else:
    _MOD = _K_ASM_L = _K_ASM_P0 = _K_ASM_ZF = _K_ASM_PTOT = None


def _half_layer_skin_complex_np(d_arr: np.ndarray, delta_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact 1D Maxwell surface-skin impedance factor u*coth(u), u=(1+j)*x, x=0.5*d/delta.
    Returns (f_re, f_im_delta):
      f_re       = Re(u*coth u) >= 1.0             (AC skin resistance multiplier)
      f_im_delta = Im(u*coth u) - (2/3)*x^2 <= 0.0 (causal internal inductance drop vs DC Hoer-Love L_self)
    """
    x = 0.5 * d_arr / np.maximum(delta_arr, 1e-12)
    u = (1.0 + 1j) * x
    e2 = np.exp(-2.0 * u)
    active = x > 0.15
    uc = u * (1.0 + e2) / np.where(active, 1.0 - e2, 1.0)
    f_re = np.where(active, np.maximum(np.real(uc), 1.0), 1.0)
    f_im_delta = np.where(active, np.minimum(np.imag(uc) - (2.0 / 3.0) * (x * x), 0.0), 0.0)
    return f_re, f_im_delta


def _half_layer_skin_np(d_arr: np.ndarray, delta_arr: np.ndarray) -> np.ndarray:
    return _half_layer_skin_complex_np(d_arr, delta_arr)[0]


def compute_skin_impedance_delta(
    freq_hz: float,
    R_dc: np.ndarray,
    sigma_arr: np.ndarray,
    w_arr: np.ndarray,
    t_arr: np.ndarray,
    is_via_arr: np.ndarray,
    is_tb_arr: np.ndarray,
    is_side_arr: np.ndarray,
    use_half_skin: bool = True,
    apply_dowell: bool = False,
    skin_xi_thresh: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unified v7.2 Kramers-Kronig 2D surface-skin complex diagonal impedance shared identically
    across Dense (GPU/CPU), H-ACA (GPU/CPU), and FMM v2.0 (GPU).
    Returns (r_eff, x_skin_delta) as contiguous float64 arrays.
    """
    r_eff = np.ascontiguousarray(R_dc, dtype=np.float64).copy()
    x_delta = np.zeros_like(r_eff)
    if freq_hz <= 1e6:
        return r_eff, x_delta

    w_rad = 2.0 * np.pi * float(freq_hz)
    delta = np.sqrt(2.0 / (w_rad * MU0 * np.maximum(sigma_arr, 1.0)))

    if use_half_skin:
        ft_re, ft_im = _half_layer_skin_complex_np(t_arr, delta)
        fw_re, fw_im = _half_layer_skin_complex_np(w_arr, delta)
        nv = ~is_via_arr
        tb_v = nv & is_tb_arr
        sd_v = nv & is_side_arr & (w_arr <= 6.0 * t_arr)
        both_v = tb_v & sd_v
        tb_only = tb_v & (~sd_v)
        sd_only = (~tb_v) & sd_v

        a_crn = (1.0 / ft_re) + (1.0 / fw_re) - (1.0 / (ft_re * fw_re))
        f_crn = 1.0 / np.maximum(a_crn, 1e-6)
        f_re = np.where(both_v, f_crn, np.where(tb_only, ft_re, np.where(sd_only, fw_re, 1.0)))
        r_eff = np.ascontiguousarray(R_dc * f_re, dtype=np.float64)

        f_im_crn = np.where(t_arr <= w_arr, ft_im, fw_im)
        f_im = np.where(
            both_v, f_im_crn,
            np.where(tb_only & (t_arr <= 2.0 * w_arr), ft_im,
                     np.where(sd_only & (w_arr <= 2.0 * t_arr), fw_im, 0.0)),
        )
        x_delta = np.ascontiguousarray(R_dc * f_im, dtype=np.float64)
        return r_eff, x_delta

    if apply_dowell:
        surf_mask = (~is_via_arr) & (is_tb_arr | is_side_arr)
        if np.any(surf_mask):
            idx_s = np.where(surf_mask)[0]
            both = is_tb_arr[idx_s] & is_side_arr[idx_s]
            tb_only = is_tb_arr[idx_s] & (~is_side_arr[idx_s])
            d_eff = np.where(
                both,
                (w_arr[idx_s] * t_arr[idx_s]) / np.maximum(w_arr[idx_s] + t_arr[idx_s], 1e-12),
                np.where(tb_only, t_arr[idx_s], w_arr[idx_s]),
            )
            xi = d_eff / np.maximum(delta[idx_s], 1e-12)
            fac = np.ones_like(xi)
            m_hi = xi > 15.0
            m_mid = (xi > skin_xi_thresh) & (~m_hi)
            fac[m_hi] = xi[m_hi]
            if np.any(m_mid):
                x2 = 2.0 * xi[m_mid]
                fac[m_mid] = xi[m_mid] * (np.sinh(x2) + np.sin(x2)) / np.maximum(np.cosh(x2) - np.cos(x2), 1e-15)
            r_eff[idx_s] = R_dc[idx_s] * np.maximum(1.0, fac)
    return r_eff, x_delta




def parse_port_specs(port_defs: Optional[List[str]], port_nodes: Dict[str, int]) -> List[Tuple[str, List[str], List[str]]]:
    """
    Parse port definitions into [(port_name, pos_pins, ref_pins), ...].
    Supports standard port syntaxes:
      - "P1"                   -> ("P1", ["P1"], [])
      - "P1=P1"                -> ("P1", ["P1"], [])
      - "P01=Ap:GAP"           -> ("P01", ["Ap"], ["GAP"])
      - "P1=P1:G1T,G1B"        -> ("P1", ["P1"], ["G1T", "G1B"])
      - "P1:G1"                -> ("P1", ["P1"], ["G1"])
      - None                   -> sorted single-ended ports from port_nodes
    """
    if not port_defs:
        return [(pname, [pname], []) for pname in sorted(port_nodes.keys())]
    specs = []
    for raw in port_defs:
        s = raw.strip()
        if "=" in s:
            pname, rhs = s.split("=", 1)
            pname = pname.strip()
        else:
            rhs = s
            pname = s.split(":", 1)[0].strip()
        if ":" in rhs:
            pos_str, ref_str = rhs.split(":", 1)
            pos_pins = [x.strip() for x in pos_str.split(",") if x.strip()]
            ref_pins = [x.strip() for x in ref_str.split(",") if x.strip()]
        else:
            pos_pins = [x.strip() for x in rhs.split(",") if x.strip()]
            ref_pins = []
        for pin in pos_pins + ref_pins:
            if pin not in port_nodes:
                raise KeyError(f"Port pin '{pin}' in spec '{raw}' not found in mesh port_nodes {sorted(port_nodes.keys())}")
        specs.append((pname, pos_pins, ref_pins))
    return specs


def build_port_merge_and_excitation(
    nn_orig: int,
    port_nodes: Dict[str, int],
    port_defs: Optional[List[str]] = None,
    port_weights: Optional[Dict[str, List[Tuple[int, float]]]] = None,
) -> Tuple[int, np.ndarray, np.ndarray, List[str]]:
    """
    Build terminal node-merge map and exact power-conjugate port excitation matrix E_ports.
    - Single-node multi-pin terminals (e.g., G1T,G1B in 'P1=P1:G1T,G1B') are merged via union-find
      into one equipotential KCL node (preserving exact CPW/GCPW differential-pair semantics).
    - Distributed uniform-current terminals (mesh['port_weights'][lbl] = [(nid_k, w_k), ...],
      sum(w_k)=1.0, exact uniform current-density boundary condition) inject weighted
      currents I_k = w_k * I_p and sense V_p = sum(w_k * V_k) with ZERO shorting across wide
      conductor edges, preserving strict passivity (sv_max <= 1) and reciprocity (S = S^T).

    Returns: (nn_eff, node_map[nn_orig], E_ports[nn_eff, n_ports], port_names)
    """
    specs = parse_port_specs(port_defs, port_nodes)
    pw_map = port_weights or {}
    parent = list(range(nn_orig))

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _is_dist(pin_list):
        return any(len(pw_map.get(p, ())) > 1 for p in pin_list)

    # Merge multi-pin single-node terminals into one equipotential KCL node
    for _, pos_pins, ref_pins in specs:
        if len(pos_pins) > 1 and not _is_dist(pos_pins):
            n0 = port_nodes[pos_pins[0]]
            for p in pos_pins[1:]:
                _union(n0, port_nodes[p])
        if len(ref_pins) > 1 and not _is_dist(ref_pins):
            n0 = port_nodes[ref_pins[0]]
            for r in ref_pins[1:]:
                _union(n0, port_nodes[r])

    # Compress roots into compact 0..nn_eff-1 indexing
    root_to_new = {}
    node_map = np.empty(nn_orig, dtype=np.int64)
    for i in range(nn_orig):
        r = _find(i)
        if r not in root_to_new:
            root_to_new[r] = len(root_to_new)
        node_map[i] = root_to_new[r]
    nn_eff = len(root_to_new)

    n_ports = len(specs)
    port_names = [sp[0] for sp in specs]
    E_ports = np.zeros((nn_eff, n_ports), dtype=np.complex128)
    for pi, (_, pos_pins, ref_pins) in enumerate(specs):
        if _is_dist(pos_pins):
            scale = 1.0 / float(len(pos_pins))
            for pin in pos_pins:
                wlist = pw_map.get(pin)
                if wlist:
                    wsum = sum(float(w) for _, w in wlist)
                    inv_ws = (scale / wsum) if wsum > 0.0 else 0.0
                    for nid, w in wlist:
                        E_ports[node_map[int(nid)], pi] += float(w) * inv_ws
                else:
                    E_ports[node_map[port_nodes[pin]], pi] += scale
        else:
            p_idx = node_map[port_nodes[pos_pins[0]]]
            E_ports[p_idx, pi] += 1.0
        if ref_pins:
            if _is_dist(ref_pins):
                scale = 1.0 / float(len(ref_pins))
                for pin in ref_pins:
                    wlist = pw_map.get(pin)
                    if wlist:
                        wsum = sum(float(w) for _, w in wlist)
                        inv_ws = (scale / wsum) if wsum > 0.0 else 0.0
                        for nid, w in wlist:
                            E_ports[node_map[int(nid)], pi] -= float(w) * inv_ws
                    else:
                        E_ports[node_map[port_nodes[pin]], pi] -= scale
            else:
                r_idx = node_map[port_nodes[ref_pins[0]]]
                E_ports[r_idx, pi] -= 1.0
        # P1-10 dead-port guard: pos and ref collapsing onto identical node(s) -> zero column
        if float(np.linalg.norm(E_ports[:, pi])) < 1e-12:
            raise ValueError(
                f"Dead/shorted port '{port_names[pi]}': positive pins {pos_pins} and reference pins {ref_pins} "
                f"resolved to identical node(s), producing a zero excitation column."
            )
    return nn_eff, node_map, E_ports, port_names


class GPUFullWaveBackend:
    """
    VRAM-resident GPU Full-Wave MPIE solver backend.

    Accepts a mesh dict from `build_arbitrary_mesh` and an `NLayerGreen` instance.
    Keeps all static geometry matrices (L_f, R_ff, rho_ff, dot_ll, P0_unit, R_pp, A, S)
    resident in GPU VRAM across the entire frequency sweep.
    """

    def __init__(
        self,
        mesh: dict,
        green: NLayerGreen,
        z0: float = 50.0,
        precision: str = "auto",
        gmres_tol: float = 1e-10,
        gmres_max_iter: int = 20,
        green_workers: int = 16,
        port_defs: Optional[List[str]] = None,
        use_half_skin: bool = True,
        v5_passivity: bool = True,
        v6_hankel_tail: bool = True,
    ):
        assert precision in ("auto", "mixed", "fp64", "fp32"), f"Invalid precision: {precision}"
        self.mesh = mesh
        self.green = green
        self.z0 = float(z0)
        self.precision = ("fp64" if len(mesh["filaments"]) < 1200 else "mixed") if precision == "auto" else precision
        self.gmres_tol = float(gmres_tol)
        self.gmres_max_iter = int(gmres_max_iter)
        self.green_workers = int(green_workers)
        self.use_half_skin = bool(use_half_skin)
        self.v5_passivity = bool(v5_passivity)
        self.v6_hankel_tail = bool(v6_hankel_tail)

        self.timings = {
            "setup_L_gpu": 0.0,
            "setup_P0_gpu": 0.0,
            "setup_sparse_h2d": 0.0,
            "green_wait": 0.0,
            "h2d_tables": 0.0,
            "asm_Zf_gpu": 0.0,
            "asm_Ptot_gpu": 0.0,
            "solve_gpu": 0.0,
            "n_freqs_solved": 0,
            "n_fallbacks_fp64": 0,
            "n_p_fp64_promoted": 0,
            "n_small_fp64_direct": 0,
            "gmres_iters": [],
            "gmres_res": [],
            "gmres_converged": True,
            "n_x_clamped": 0,
            "n_x_clamped_per_freq": [],
        }

        fils = mesh["filaments"]
        panels = mesh["panels"]
        nn_orig = int(mesh["n_nodes"])
        self.nf = int(len(fils))
        self.np_cnt = int(len(panels))
        self.port_defs = port_defs

        nn_eff, node_map, E_ports, port_names = build_port_merge_and_excitation(
            nn_orig, mesh["port_nodes"], port_defs=port_defs, port_weights=mesh.get("port_weights")
        )
        self.nn = int(nn_eff)
        self.node_map = node_map
        self.port_names = port_names
        self.n_ports = len(self.port_names)
        self.I_p = np.eye(self.n_ports, dtype=np.complex128)
        self.E_g = cp.asarray(E_ports)

        # Effective reference permittivity for TE vector potential
        panel_eps = np.array([green.eps_at(p.z_level) for p in panels], dtype=np.float64)
        self.eps_ref_phi = float(np.median(panel_eps))
        self.eps_ref_A = 1.0 if self.v5_passivity else self.eps_ref_phi

        # 1) Filament arrays -> GPU -> assemble L_f, R_ff, rho_ff, dot_ll directly in VRAM!
        t0 = time.perf_counter()
        p0_h = np.ascontiguousarray([f.p0 for f in fils], dtype=np.float64)
        p1_h = np.ascontiguousarray([f.p1 for f in fils], dtype=np.float64)
        u_h = np.ascontiguousarray([f.u_vec for f in fils], dtype=np.float64)
        v_h = np.ascontiguousarray([f.v_vec for f in fils], dtype=np.float64)
        l_h = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
        self.w_arr_h = np.ascontiguousarray([f.width for f in fils], dtype=np.float64)
        self.t_arr_h = np.ascontiguousarray([f.thickness for f in fils], dtype=np.float64)
        self.R_vec_h = np.ascontiguousarray([f.resistance for f in fils], dtype=np.float64)
        self.l_arr_h = np.ascontiguousarray([f.length for f in fils], dtype=np.float64)
        self.sigma_vec_h = np.ascontiguousarray([f.sigma for f in fils], dtype=np.float64)
        self.tb_mask_h = np.array([f.is_tb_surf for f in fils], dtype=bool)
        self.via_mask_h = np.array([bool(f.is_via) for f in mesh["filaments"]], dtype=bool)
        self.side_mask_h = np.array([f.is_side_surf for f in fils], dtype=bool)
        horiz_mask = np.array([not f.is_via for f in fils], dtype=bool)
        z_fil = np.round(0.5 * (p0_h[:, 2] + p1_h[:, 2]), 12)

        p0_g = cp.asarray(p0_h)
        p1_g = cp.asarray(p1_h)
        u_g = cp.asarray(u_h)
        v_g = cp.asarray(v_h)
        l_g = cp.asarray(l_h)
        w_g = cp.asarray(self.w_arr_h)
        t_g = cp.asarray(self.t_arr_h)

        self.L_f_g = cp.empty((self.nf, self.nf), dtype=cp.float64)
        self.R_ff_g = cp.empty((self.nf, self.nf), dtype=cp.float64)
        self.rho_ff_g = cp.empty((self.nf, self.nf), dtype=cp.float64)
        self.dot_ll_g = cp.empty((self.nf, self.nf), dtype=cp.float64)

        bx, by = 16, 16
        if HAS_CUPY:
            gx = (self.nf + bx - 1) // bx
            gy = (self.nf + by - 1) // by
            _K_ASM_L(
                (gx, gy), (bx, by),
                (self.nf, p0_g, p1_g, u_g, v_g, l_g, w_g, t_g,
                 self.L_f_g, self.R_ff_g, self.rho_ff_g, self.dot_ll_g)
            )
        else:
            _nt = max(1, int(_os.environ.get("OMP_NUM_THREADS", str(self.green_workers))))
            _dp_c = ctypes.POINTER(ctypes.c_double)
            _FAST_LIB.assemble_arbitrary_L_cpp(
                int(self.nf),
                p0_h.ctypes.data_as(_dp_c), p1_h.ctypes.data_as(_dp_c),
                u_h.ctypes.data_as(_dp_c), v_h.ctypes.data_as(_dp_c),
                l_h.ctypes.data_as(_dp_c), self.w_arr_h.ctypes.data_as(_dp_c), self.t_arr_h.ctypes.data_as(_dp_c),
                self.L_f_g.ctypes.data_as(_dp_c), self.R_ff_g.ctypes.data_as(_dp_c),
                self.rho_ff_g.ctypes.data_as(_dp_c), self.dot_ll_g.ctypes.data_as(_dp_c),
                int(_nt),
            )
        cp.cuda.Stream.null.synchronize()
        self.L_diag_h = cp.asnumpy(cp.diag(self.L_f_g)).astype(np.float64, copy=True)
        self.timings["setup_L_gpu"] = time.perf_counter() - t0

        # 2) Panel arrays -> GPU -> assemble P0_unit, R_pp directly in VRAM!
        t0 = time.perf_counter()
        pc_h = np.ascontiguousarray([p.center for p in panels], dtype=np.float64)
        pu_h = np.ascontiguousarray([p.u_vec for p in panels], dtype=np.float64)
        pv_h = np.ascontiguousarray([p.v_vec for p in panels], dtype=np.float64)
        plu_h = np.ascontiguousarray([p.len_u for p in panels], dtype=np.float64)
        plv_h = np.ascontiguousarray([p.len_v for p in panels], dtype=np.float64)
        p_z = np.round(np.array([p.z_level for p in panels], dtype=np.float64), 12)

        self.pc_g = cp.asarray(pc_h)
        self.pu_g = cp.asarray(pu_h)
        self.pv_g = cp.asarray(pv_h)
        self.plu_g = cp.asarray(plu_h)
        self.plv_g = cp.asarray(plv_h)

        self.P0_unit_g = cp.empty((self.np_cnt, self.np_cnt), dtype=cp.float64)
        self.R_pp_g = cp.empty((self.np_cnt, self.np_cnt), dtype=cp.float64)
        k_coul_unit = 1.0 / (4.0 * np.pi * EPS0)
        if HAS_CUPY:
            gpx = (self.np_cnt + bx - 1) // bx
            gpy = (self.np_cnt + by - 1) // by
            _K_ASM_P0(
                (gpx, gpy), (bx, by),
                (self.np_cnt, self.pc_g, self.pu_g, self.pv_g, self.plu_g, self.plv_g,
                 np.float64(k_coul_unit), self.P0_unit_g, self.R_pp_g)
            )
        else:
            _nt = max(1, int(_os.environ.get("OMP_NUM_THREADS", str(self.green_workers))))
            _dp_c = ctypes.POINTER(ctypes.c_double)
            _FAST_LIB.assemble_panel_p0_wilton_cpp(
                int(self.np_cnt),
                pc_h.ctypes.data_as(_dp_c), pu_h.ctypes.data_as(_dp_c), pv_h.ctypes.data_as(_dp_c),
                plu_h.ctypes.data_as(_dp_c), plv_h.ctypes.data_as(_dp_c),
                float(k_coul_unit),
                self.P0_unit_g.ctypes.data_as(_dp_c), self.R_pp_g.ctypes.data_as(_dp_c),
                int(_nt),
            )
        cp.cuda.Stream.null.synchronize()
        self.timings["setup_P0_gpu"] = time.perf_counter() - t0

        # 3) Sparse incidence matrices + z-level indexing + rho_grid
        t0 = time.perf_counter()
        self.fil_z_unique = sorted(set(z_fil[horiz_mask]))
        self.pan_z_unique = sorted(set(p_z))
        self.n_fz = len(self.fil_z_unique)
        self.n_pz = len(self.pan_z_unique)
        fz_map = {z: i for i, z in enumerate(self.fil_z_unique)}
        pz_map = {z: i for i, z in enumerate(self.pan_z_unique)}
        fil_zid_h = np.array([fz_map[z] if hm else -1 for z, hm in zip(z_fil, horiz_mask)], dtype=np.int32)
        pan_zid_h = np.array([pz_map[z] for z in p_z], dtype=np.int32)
        self.fil_zid_g = cp.asarray(fil_zid_h)
        self.pan_zid_g = cp.asarray(pan_zid_h)

        # Max horizontal distance covering centers, filament endpoints, AND panel self/near-GL diagonals!
        rho_max = compute_required_rho_max(
            p_centers=pc_h, p_lu=plu_h, p_lv=plv_h,
            fil_p0=p0_h, fil_p1=p1_h,
            min_rho_max=1.0e-6,
        )
        self.rho_grid_h = build_green_rho_grid(rho_max, r_start=0.0002e-6)
        self.n_grid = len(self.rho_grid_h)
        self.rho_grid_g = cp.asarray(self.rho_grid_h)

        A_rows = np.concatenate([node_map[[f.n0 for f in fils]], node_map[[f.n1 for f in fils]]])
        A_cols = np.concatenate([np.arange(self.nf), np.arange(self.nf)])
        A_vals = np.concatenate([np.ones(self.nf), -np.ones(self.nf)])
        A_csr_cpu = spsp.csr_matrix((A_vals, (A_rows, A_cols)), shape=(self.nn, self.nf), dtype=np.float64)

        S_rows = node_map[np.array([p.node_idx for p in panels], dtype=np.int64)]
        S_cols = np.array([p.idx for p in panels], dtype=np.int64)
        S_csr_cpu = spsp.csr_matrix((np.ones(self.np_cnt), (S_rows, S_cols)), shape=(self.nn, self.np_cnt), dtype=np.float64)

        self.A_csr_c128 = cpsp.csr_matrix(A_csr_cpu.astype(np.complex128))
        self.AT_csr_c128 = cpsp.csr_matrix(A_csr_cpu.T.tocsr().astype(np.complex128))
        self.A_csr_c64 = cpsp.csr_matrix(A_csr_cpu.astype(np.complex64))
        self.AT_dense_c64 = cp.asarray(A_csr_cpu.T.toarray().astype(np.complex64))
        self.AT_dense_c128 = cp.asarray(A_csr_cpu.T.toarray().astype(np.complex128)) if precision == "fp64" else None

        self.S_csr_c128 = cpsp.csr_matrix(S_csr_cpu.astype(np.complex128))
        self.ST_csr_c128 = cpsp.csr_matrix(S_csr_cpu.T.tocsr().astype(np.complex128))
        self.S_csr_c64 = cpsp.csr_matrix(S_csr_cpu.astype(np.complex64))
        self.ST_dense_c64 = cp.asarray(S_csr_cpu.T.toarray().astype(np.complex64))
        self.ST_dense_c128 = cp.asarray(S_csr_cpu.T.toarray().astype(np.complex128)) if precision == "fp64" else None

        # Pre-allocate reusable per-frequency matrix buffers in VRAM!
        self.Z_f_g = cp.empty((self.nf, self.nf), dtype=cp.complex128)
        self.P_tot_g = cp.empty((self.np_cnt, self.np_cnt), dtype=cp.complex128)

        cp.cuda.Stream.null.synchronize()
        self.timings["setup_sparse_h2d"] = time.perf_counter() - t0

    def _compute_green_tables_cpu(self, freq_hz: float):
        """
        Exact grouped-contour N-layer Sommerfeld evaluator:
        Groups (za, zb) pairs that share the EXACT same (z_tail, k_hi) contour as NLayerGreen,
        computing the 43-layer TE/TM transmission-line cascade and Bessel J0 matrix ONCE per
        unique contour group (~10x faster, bit-for-bit < 1e-13 match to CPU NLayerGreen).
        """
        f_eff = max(float(freq_hz), 1e3)
        w = 2.0 * np.pi * f_eff
        kA = w * np.sqrt(MU0 * EPS0 * self.eps_ref_A)
        green = self.green
        layers = green.layers
        n_ly = len(layers)

        def _prepare_contour(kr, dk, need_tm: bool):
            n_kr = len(kr)
            wt = (kr * dk) / (2.0 * np.pi)
            J0 = jv(0, self.rho_grid_h[:, None] * kr[None, :])
            kz_list = []
            Z_te_list, Z_tm_list = [], []
            for ly in layers:
                eps_c = EPS0 * ly.eps_r * (1.0 - 1j * ly.tan_delta) - 1j * ly.sigma / w
                k2 = w * w * MU0 * eps_c
                kz = _proper_kz(k2, kr)
                kz_list.append(kz)
                Z_te_list.append((w * MU0) / kz)
                if need_tm:
                    Z_tm_list.append(kz / (w * eps_c))

            def _cascade(Z_list):
                Z_down_bot = [None] * n_ly
                Z_in = np.zeros(n_kr, dtype=np.complex128) if green.bottom_bc == "PEC" else Z_list[0].copy()
                Z_down_bot[0] = Z_in
                for m in range(n_ly - 1):
                    Zm = Z_list[m]
                    dm = layers[m].thick
                    if np.isfinite(dm):
                        G = (Z_in - Zm) / (Z_in + Zm)
                        G_top = G * np.exp(-2j * kz_list[m] * dm)
                        Z_in = Zm * (1.0 + G_top) / (1.0 - G_top)
                    else:
                        Z_in = Zm.copy()
                    Z_down_bot[m + 1] = Z_in

                Gu_top = [None] * n_ly
                Gu_top[n_ly - 1] = np.zeros(n_kr, dtype=np.complex128)
                Z_up = Z_list[-1].copy()
                for m in range(n_ly - 2, -1, -1):
                    Zm = Z_list[m]
                    Gu_m = (Z_up - Zm) / (Z_up + Zm)
                    Gu_top[m] = Gu_m
                    dm = layers[m].thick
                    if np.isfinite(dm):
                        Gu_bot = Gu_m * np.exp(-2j * kz_list[m] * dm)
                        Z_up = Zm * (1.0 + Gu_bot) / (1.0 - Gu_bot)
                    else:
                        Z_up = Zm.copy()

                prop_full = [None] * n_ly
                for m in range(n_ly - 1):
                    dm = layers[m].thick
                    if np.isfinite(dm):
                        Gu_bot = Gu_top[m] * np.exp(-2j * kz_list[m] * dm)
                        prop_full[m] = np.exp(-1j * kz_list[m] * dm) * (1.0 + Gu_top[m]) / (1.0 + Gu_bot)
                return Z_down_bot, Gu_top, prop_full

            te_data = (Z_te_list, *_cascade(Z_te_list))
            tm_data = (Z_tm_list, *_cascade(Z_tm_list)) if need_tm else None
            return kr, wt, J0, kz_list, te_data, tm_data

        def _eval_V(z_a, z_b, kz_list, mode_data):
            Z_list, Zd_bot, Gu_top, prop_full = mode_data
            zp, z = (z_a, z_b) if z_a <= z_b else (z_b, z_a)
            s_src = green.locate_layer(zp)
            s_obs = green.locate_layer(z)
            Z_s = Z_list[s_src]
            if np.isfinite(layers[s_src].z_bot):
                Gd_src_bot = (Zd_bot[s_src] - Z_s) / (Zd_bot[s_src] + Z_s)
                Gd_at_zp = Gd_src_bot * np.exp(-2j * kz_list[s_src] * (zp - layers[s_src].z_bot))
                Z_down_zp = Z_s * (1.0 + Gd_at_zp) / (1.0 - Gd_at_zp)
            else:
                Z_down_zp = Z_s
            if np.isfinite(layers[s_src].z_top):
                Gu_at_zp = Gu_top[s_src] * np.exp(-2j * kz_list[s_src] * (layers[s_src].z_top - zp))
                Z_up_zp = Z_s * (1.0 + Gu_at_zp) / (1.0 - Gu_at_zp)
            else:
                Gu_at_zp = 0.0
                Z_up_zp = Z_s
            V = (Z_down_zp * Z_up_zp) / (Z_down_zp + Z_up_zp)
            if s_obs == s_src:
                dz = z - zp
                if np.isfinite(layers[s_src].z_top):
                    Gu_at_z = Gu_top[s_src] * np.exp(-2j * kz_list[s_src] * (layers[s_src].z_top - z))
                    return V * np.exp(-1j * kz_list[s_src] * dz) * (1.0 + Gu_at_z) / (1.0 + Gu_at_zp)
                return V * np.exp(-1j * kz_list[s_src] * dz)
            V = V * np.exp(-1j * kz_list[s_src] * (layers[s_src].z_top - zp)) * (1.0 + Gu_top[s_src]) / (1.0 + Gu_at_zp)
            for m in range(s_src + 1, s_obs):
                V = V * prop_full[m]
            dz_last = z - layers[s_obs].z_bot
            if np.isfinite(layers[s_obs].thick):
                dm_obs = layers[s_obs].thick
                Gu_bot_obs = Gu_top[s_obs] * np.exp(-2j * kz_list[s_obs] * dm_obs)
                Gu_at_z = Gu_top[s_obs] * np.exp(-2j * kz_list[s_obs] * (layers[s_obs].z_top - z))
                return V * np.exp(-1j * kz_list[s_obs] * dz_last) * (1.0 + Gu_at_z) / (1.0 + Gu_bot_obs)
            return V * np.exp(-1j * kz_list[s_obs] * dz_last)

        def _snap(zv):
            for ly in layers[:-1]:
                if abs(zv - ly.z_top) <= 0.5e-9:
                    return ly.z_top
            return zv

        # 1) Filament TE tables: exact contour z_tail = max(abs(za - zb), 1.5e-6)
        ga_groups = {}
        for ia in range(self.n_fz):
            for ib in range(ia, self.n_fz):
                za, zb = self.fil_z_unique[ia], self.fil_z_unique[ib]
                dz_sep = abs(za - zb)
                z_tail = max(dz_sep, 1.5e-6)
                key = round(z_tail, 12)
                ga_groups.setdefault(key, []).append((ia, ib, za, zb, dz_sep))

        ga_re = np.zeros((self.n_fz, self.n_fz, self.n_grid), dtype=np.float64)
        ga_im = np.zeros((self.n_fz, self.n_fz, self.n_grid), dtype=np.float64)
        kA_2 = w * w * MU0 * EPS0 * self.eps_ref_A
        rho_max_g = float(self.rho_grid_h[-1]) if self.n_grid > 0 else 0.0
        for z_tail, pairs in ga_groups.items():
            kr, dk = green._build_contour(w, z_tail, rho_max=rho_max_g)
            kr, wt, J0, kz_list, te_data, _ = _prepare_contour(kr, dk, need_tm=False)
            kz_A = _proper_kz(kA_2, kr)
            spec = np.empty((len(kr), len(pairs)), dtype=np.complex128)
            for pi, (ia, ib, za, zb, dz_sep) in enumerate(pairs):
                V_te = _eval_V(za, zb, kz_list, te_data)
                V_te_hom = (0.5 * w * MU0 / kz_A) * np.exp(-1j * kz_A * dz_sep)
                spec[:, pi] = (V_te - V_te_hom) * wt
            res = J0 @ spec
            for pi, (ia, ib, _, _, _) in enumerate(pairs):
                col = res[:, pi]
                ga_re[ia, ib] = ga_re[ib, ia] = col.real
                ga_im[ia, ib] = ga_im[ib, ia] = col.imag

        # 2) Panel exact-asymptotic tables: exact (z_tail, k_hi) matching evaluate_reflected_table_exact
        gp_groups = {}
        c_inf_re_mat = np.zeros((self.n_pz, self.n_pz), dtype=np.float64)
        c_inf_im_mat = np.zeros((self.n_pz, self.n_pz), dtype=np.float64)
        k_pair_mat = np.zeros((self.n_pz, self.n_pz), dtype=np.float64)
        for ia in range(self.n_pz):
            for ib in range(ia, self.n_pz):
                za = _snap(self.pan_z_unique[ia])
                zb = _snap(self.pan_z_unique[ib])
                dz_sep = abs(za - zb)
                c_inf_real = float(green.exact_c_inf(za, zb))
                c_inf_c = green.exact_c_inf_complex(za, zb, f_eff)
                eps_asym = 1.0 / max(c_inf_real, 1e-12)
                kp = w * np.sqrt(MU0 * EPS0 * eps_asym)
                c_inf_re_mat[ia, ib] = c_inf_re_mat[ib, ia] = c_inf_c.real
                c_inf_im_mat[ia, ib] = c_inf_im_mat[ib, ia] = c_inf_c.imag
                k_pair_mat[ia, ib] = k_pair_mat[ib, ia] = kp
                z_tail = max(dz_sep, 1.5e-6)
                k_hi = min(1.5e8, max(2.5e7, 22.0 / max(dz_sep, 0.15e-6)))
                key = (round(z_tail, 12), round(k_hi, 1))
                gp_groups.setdefault(key, []).append((ia, ib, za, zb, dz_sep, c_inf_c, eps_asym))

        gp_re = np.zeros((self.n_pz, self.n_pz, self.n_grid), dtype=np.float64)
        gp_im = np.zeros((self.n_pz, self.n_pz, self.n_grid), dtype=np.float64)
        for (z_tail, k_hi), pairs in gp_groups.items():
            kr, dk = green._build_contour_multiscale(w, z_tail, k_hi=k_hi, rho_max=rho_max_g)
            kr, wt, J0, kz_list, te_data, tm_data = _prepare_contour(kr, dk, need_tm=True)
            w_over_jkr2 = w / (1j * kr * kr)
            spec = np.empty((len(kr), len(pairs)), dtype=np.complex128)
            for pi, (ia, ib, za, zb, dz_sep, c_inf_c, eps_asym) in enumerate(pairs):
                V_te = _eval_V(za, zb, kz_list, te_data)
                V_tm = _eval_V(za, zb, kz_list, tm_data)
                G_phi_full = w_over_jkr2 * (V_te - V_tm)
                if self.v5_passivity:
                    G_phi_direct = c_inf_c * np.exp(-kr * dz_sep) / (2.0 * EPS0 * kr)
                else:
                    kp_2 = w * w * MU0 * EPS0 * eps_asym + 0j
                    kz_p = _proper_kz(kp_2, kr)
                    G_phi_direct = c_inf_c * np.exp(-1j * kz_p * dz_sep) / (2j * EPS0 * kz_p)
                spec[:, pi] = (G_phi_full - G_phi_direct) * wt
            res = J0 @ spec
            for pi, (ia, ib, _, _, _, _, _) in enumerate(pairs):
                col = res[:, pi]
                gp_re[ia, ib] = gp_re[ib, ia] = col.real
                gp_im[ia, ib] = gp_im[ib, ia] = col.imag

        is_via_h = self.via_mask_h if hasattr(self, "via_mask_h") else np.zeros(self.nf, dtype=bool)
        r_eff_h, x_eff_h = compute_skin_impedance_delta(
            f_eff, self.R_vec_h, self.sigma_vec_h, self.w_arr_h, self.t_arr_h,
            is_via_h, self.tb_mask_h, self.side_mask_h, use_half_skin=bool(self.use_half_skin),
        )
        return (f_eff, w, kA, r_eff_h, x_eff_h, ga_re, ga_im, gp_re, gp_im, c_inf_re_mat, c_inf_im_mat, k_pair_mat)

    def _assemble_on_gpu(self, pkg):
        f_eff, w, kA, r_eff_h, x_eff_h, ga_re_h, ga_im_h, gp_re_h, gp_im_h, c_inf_re_h, c_inf_im_h, k_pair_h = pkg

        # P1-7: Transparently count diagonal skin-reactance clamps (exact match to kernel condition)
        im_diag_h = w * self.L_diag_h
        n_xc = int(np.sum((im_diag_h > 0.0) & (im_diag_h + x_eff_h < 0.25 * im_diag_h)))
        self.timings["n_x_clamped"] += n_xc
        self.timings["n_x_clamped_per_freq"].append(n_xc)

        t0 = time.perf_counter()
        r_eff_g = cp.asarray(r_eff_h)
        x_eff_g = cp.asarray(x_eff_h)
        ga_re_g = cp.asarray(ga_re_h)
        ga_im_g = cp.asarray(ga_im_h)
        gp_re_g = cp.asarray(gp_re_h)
        gp_im_g = cp.asarray(gp_im_h)
        c_inf_re_g = cp.asarray(c_inf_re_h)
        c_inf_im_g = cp.asarray(c_inf_im_h)
        k_pair_g = cp.asarray(k_pair_h)
        self.timings["h2d_tables"] += time.perf_counter() - t0

        bx, by = 16, 16
        t0 = time.perf_counter()
        rad_coeff = (w * MU0 * kA) / (4.0 * np.pi)
        if HAS_CUPY:
            gx = (self.nf + bx - 1) // bx
            gy = (self.nf + by - 1) // by
            _K_ASM_ZF(
                (gx, gy), (bx, by),
                (self.nf, np.float64(w), np.float64(kA), np.float64(rad_coeff), np.int32(1 if self.v5_passivity else 0),
                 r_eff_g, x_eff_g, self.L_f_g, self.R_ff_g, self.rho_ff_g, self.dot_ll_g,
                 self.fil_zid_g, self.n_fz, self.n_grid, self.rho_grid_g,
                 ga_re_g, ga_im_g, self.Z_f_g.view(cp.float64))
            )
            cp.cuda.Stream.null.synchronize()
        else:
            _nt = max(1, int(_os.environ.get("OMP_NUM_THREADS", str(self.green_workers))))
            _dp_c = ctypes.POINTER(ctypes.c_double)
            _ip_c = ctypes.POINTER(ctypes.c_int)
            r_eff_c = np.ascontiguousarray(r_eff_h, dtype=np.float64)
            x_eff_c = np.ascontiguousarray(x_eff_h, dtype=np.float64)
            ga_re_c = np.ascontiguousarray(ga_re_h, dtype=np.float64)
            ga_im_c = np.ascontiguousarray(ga_im_h, dtype=np.float64)
            _FAST_LIB.assemble_Zf_cpp(
                int(self.nf), float(w), float(kA), float(rad_coeff), int(1 if self.v5_passivity else 0),
                r_eff_c.ctypes.data_as(_dp_c), x_eff_c.ctypes.data_as(_dp_c), self.L_f_g.ctypes.data_as(_dp_c),
                self.R_ff_g.ctypes.data_as(_dp_c), self.rho_ff_g.ctypes.data_as(_dp_c),
                self.dot_ll_g.ctypes.data_as(_dp_c), self.fil_zid_g.ctypes.data_as(_ip_c),
                int(self.n_fz), int(self.n_grid), self.rho_grid_g.ctypes.data_as(_dp_c),
                ga_re_c.ctypes.data_as(_dp_c), ga_im_c.ctypes.data_as(_dp_c),
                self.Z_f_g.view(np.float64).ctypes.data_as(_dp_c), int(_nt),
            )
        self.timings["asm_Zf_gpu"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        if HAS_CUPY:
            gpx = (self.np_cnt + bx - 1) // bx
            gpy = (self.np_cnt + by - 1) // by
            _K_ASM_PTOT(
                (gpx, gpy), (bx, by),
                (self.np_cnt, self.P0_unit_g, self.R_pp_g,
                 self.pc_g, self.pu_g, self.pv_g, self.plu_g, self.plv_g,
                 self.pan_zid_g, self.n_pz, self.n_grid, self.rho_grid_g,
                 gp_re_g, gp_im_g, c_inf_re_g, c_inf_im_g, k_pair_g, np.int32(1 if self.v5_passivity else 0), self.P_tot_g.view(cp.float64))
            )
        else:
            _nt = max(1, int(_os.environ.get("OMP_NUM_THREADS", str(self.green_workers))))
            _dp_c = ctypes.POINTER(ctypes.c_double)
            _ip_c = ctypes.POINTER(ctypes.c_int)
            gp_re_c = np.ascontiguousarray(gp_re_h, dtype=np.float64)
            gp_im_c = np.ascontiguousarray(gp_im_h, dtype=np.float64)
            c_inf_re_c = np.ascontiguousarray(c_inf_re_h, dtype=np.float64)
            c_inf_im_c = np.ascontiguousarray(c_inf_im_h, dtype=np.float64)
            k_pair_c = np.ascontiguousarray(k_pair_h, dtype=np.float64)
            _FAST_LIB.assemble_Ptot_cpp(
                int(self.np_cnt), self.P0_unit_g.ctypes.data_as(_dp_c), self.R_pp_g.ctypes.data_as(_dp_c),
                self.pc_g.ctypes.data_as(_dp_c), self.pu_g.ctypes.data_as(_dp_c), self.pv_g.ctypes.data_as(_dp_c),
                self.plu_g.ctypes.data_as(_dp_c), self.plv_g.ctypes.data_as(_dp_c),
                self.pan_zid_g.ctypes.data_as(_ip_c), int(self.n_pz), int(self.n_grid),
                self.rho_grid_g.ctypes.data_as(_dp_c), gp_re_c.ctypes.data_as(_dp_c), gp_im_c.ctypes.data_as(_dp_c),
                c_inf_re_c.ctypes.data_as(_dp_c), c_inf_im_c.ctypes.data_as(_dp_c), k_pair_c.ctypes.data_as(_dp_c),
                int(1 if self.v5_passivity else 0), self.P_tot_g.view(np.float64).ctypes.data_as(_dp_c), int(_nt),
            )
        cp.cuda.Stream.null.synchronize()
        self.timings["asm_Ptot_gpu"] += time.perf_counter() - t0

    def _solve_fp64(self, w: float) -> cp.ndarray:
        if self.AT_dense_c128 is None:
            self.AT_dense_c128 = self.AT_dense_c64.astype(cp.complex128)
            self.ST_dense_c128 = self.ST_dense_c64.astype(cp.complex128)
        X = cp.linalg.solve(self.Z_f_g, self.AT_dense_c128)
        Y_L = self.A_csr_c128 @ X
        Q = cp.linalg.solve(self.P_tot_g, self.ST_dense_c128)
        C_node = self.S_csr_c128 @ Q
        inv_z0 = 1.0 / self.z0
        Y_term = Y_L + (1j * w) * C_node + inv_z0 * (self.E_g @ self.E_g.T)
        V_g = cp.linalg.solve(Y_term, (2.0 * inv_z0) * self.E_g)
        if not bool(cp.all(cp.isfinite(V_g))):
            raise FloatingPointError(f"Dense FP64 linear solve produced non-finite node voltages at w={w:.3e} rad/s.")
        return V_g

    def _solve_fp32(self, w: float) -> cp.ndarray:
        X = cp.linalg.solve(self.Z_f_g.astype(cp.complex64), self.AT_dense_c64)
        Y_L = (self.A_csr_c64 @ X).astype(cp.complex128)
        Q = cp.linalg.solve(self.P_tot_g.astype(cp.complex64), self.ST_dense_c64)
        C_node = (self.S_csr_c64 @ Q).astype(cp.complex128)
        inv_z0 = 1.0 / self.z0
        Y_term = Y_L + (1j * w) * C_node + inv_z0 * (self.E_g @ self.E_g.T)
        V_g = cp.linalg.solve(Y_term, (2.0 * inv_z0) * self.E_g)
        if not bool(cp.all(cp.isfinite(V_g))):
            self.timings["n_fallbacks_fp64"] += 1
            return self._solve_fp64(w)
        return V_g

    def _solve_mixed_gmres(self, f_eff: float, w: float) -> cp.ndarray:
        """
        Equilibrated FP32-Schur Preconditioned FP64 Block-MNA Right-Preconditioned GMRES.
        Solves all n_ports simultaneously with BLAS-3 GEMM for Z_g @ X_ports, achieving
        full FP64 accuracy (< 1e-8) at FP32 speed. Automatic FP64 fallback if residual > 1e-7.
        """
        nf, np_cnt, nn, n_ports = self.nf, self.np_cnt, self.nn, self.n_ports
        Z_g, P_g = self.Z_f_g, self.P_tot_g

        # 1) Equilibrated FP32 LU of Z_f and P_tot + FP32 Schur complement
        dZ = cp.sqrt(cp.maximum(cp.abs(cp.diag(Z_g)), 1e-30))
        inv_dZ = 1.0 / dZ
        inv_dZ32 = inv_dZ.astype(cp.float32)
        Z_eq32 = (Z_g * inv_dZ[:, None] * inv_dZ[None, :]).astype(cp.complex64)
        luZ, pivZ = lu_factor(Z_eq32)
        X_eq32 = lu_solve((luZ, pivZ), inv_dZ32[:, None] * self.AT_dense_c64)
        YL32 = (self.A_csr_c64 @ (inv_dZ32[:, None] * X_eq32)).astype(cp.complex128)

        dP = cp.sqrt(cp.maximum(cp.abs(cp.diag(P_g)), 1e-30))
        inv_dP = 1.0 / dP
        inv_dP32 = inv_dP.astype(cp.float32)
        P_eq = P_g * inv_dP[:, None] * inv_dP[None, :]
        # Detect ultra-thin MIM / tight sub-micron gap ill-conditioning: off-diagonal |P_eq| > 0.90!
        # Also if np_cnt <= 1800, FP64 LU on P_tot costs only ~2-12ms and completely avoids FP32 P ill-conditioning.
        P_abs_off = cp.abs(P_eq)
        cp.fill_diagonal(P_abs_off, 0.0)
        max_p_coupling = float(cp.max(P_abs_off)) if np_cnt > 1 else 0.0
        use_p_fp64 = (max_p_coupling > 0.90) or (np_cnt <= 1800 and max_p_coupling > 0.75)
        if use_p_fp64:
            self.timings["n_p_fp64_promoted"] += 1
            if self.ST_dense_c128 is None:
                self.ST_dense_c128 = self.ST_dense_c64.astype(cp.complex128)
            luP, pivP = lu_factor(P_eq)
            Q_eq64 = lu_solve((luP, pivP), inv_dP[:, None] * self.ST_dense_c128)
            C32 = self.S_csr_c128 @ (inv_dP[:, None] * Q_eq64)
        else:
            luP, pivP = lu_factor(P_eq.astype(cp.complex64))
            Q_eq32 = lu_solve((luP, pivP), inv_dP32[:, None] * self.ST_dense_c64)
            C32 = (self.S_csr_c64 @ (inv_dP32[:, None] * Q_eq32)).astype(cp.complex128)

        inv_z0 = 1.0 / self.z0
        Y_tot = YL32 + (1j * w) * C32 + inv_z0 * (self.E_g @ self.E_g.T)
        Y_tot = 0.5 * (Y_tot + Y_tot.T)
        # P0-6: Immediate FP64 fallback if FP32 LU preconditioner overflowed / went singular (NaN/Inf)
        if not (bool(cp.all(cp.isfinite(YL32))) and bool(cp.all(cp.isfinite(C32))) and bool(cp.all(cp.isfinite(Y_tot)))):
            self.timings["n_fallbacks_fp64"] += 1
            return self._solve_fp64(w)

        # Always factor Y_tot in FP64 (nn << nf, takes ~3-30 ms and slashes GMRES iters by 2-3x!)
        use_y_fp32 = False
        try:
            luY, pivY = lu_factor(Y_tot)
        except Exception:
            self.timings["n_fallbacks_fp64"] += 1
            return self._solve_fp64(w)

        sZ = float(cp.median(dZ))
        sP = float(cp.median(dP))
        inv_sZ = 1.0 / sZ
        inv_sP = 1.0 / sP

        def matvec_block(X_mat):
            # X_mat shape: (N_mna, m) -> single BLAS-3 GEMM for all m ports!
            xI = X_mat[:nf, :]
            xQ = X_mat[nf:nf+np_cnt, :]
            xV = X_mat[nf+np_cnt:, :]
            y1 = inv_sZ * (Z_g @ xI - self.AT_csr_c128 @ xV)
            y2 = inv_sP * (P_g @ xQ - self.ST_csr_c128 @ xV)
            y3 = self.A_csr_c128 @ xI + (1j * w) * (self.S_csr_c128 @ xQ) + inv_z0 * (self.E_g @ (self.E_g.T @ xV))
            return cp.vstack([y1, y2, y3])

        def precond_block(R_mat, skip_iq=False):
            rV = R_mat[nf+np_cnt:, :]
            if skip_iq:
                rhsV = rV
                rI = None
                rQ = None
            else:
                rI = sZ * R_mat[:nf, :]
                rQ = sP * R_mat[nf:nf+np_cnt, :]
                tI = (inv_dZ32[:, None] * lu_solve((luZ, pivZ), inv_dZ32[:, None] * rI.astype(cp.complex64))).astype(cp.complex128)
                if use_p_fp64:
                    tQ = inv_dP[:, None] * lu_solve((luP, pivP), inv_dP[:, None] * rQ)
                else:
                    tQ = (inv_dP32[:, None] * lu_solve((luP, pivP), inv_dP32[:, None] * rQ.astype(cp.complex64))).astype(cp.complex128)
                rhsV = rV - self.A_csr_c128 @ tI - (1j * w) * (self.S_csr_c128 @ tQ)

            if use_y_fp32:
                dV = (inv_dY32[:, None] * lu_solve((luY, pivY), inv_dY32[:, None] * rhsV.astype(cp.complex64))).astype(cp.complex128)
            else:
                dV = lu_solve((luY, pivY), rhsV)

            uI = (self.AT_csr_c128 @ dV) if skip_iq else (rI + self.AT_csr_c128 @ dV)
            uQ = (self.ST_csr_c128 @ dV) if skip_iq else (rQ + self.ST_csr_c128 @ dV)
            dI = (inv_dZ32[:, None] * lu_solve((luZ, pivZ), inv_dZ32[:, None] * uI.astype(cp.complex64))).astype(cp.complex128)
            if use_p_fp64:
                dQ = inv_dP[:, None] * lu_solve((luP, pivP), inv_dP[:, None] * uQ)
            else:
                dQ = (inv_dP32[:, None] * lu_solve((luP, pivP), inv_dP32[:, None] * uQ.astype(cp.complex64))).astype(cp.complex128)
            return cp.vstack([dI, dQ, dV])

        # Simultaneous independent Krylov subspaces (restarted GMRES(m), up to 2 cycles)
        N_mna = nf + np_cnt + nn
        B = cp.zeros((N_mna, n_ports), dtype=cp.complex128)
        B[nf+np_cnt:, :] = (2.0 * inv_z0) * self.E_g
        bnorms_orig_h = cp.asnumpy(cp.linalg.norm(B, axis=0))

        X_sol = cp.zeros((N_mna, n_ports), dtype=cp.complex128)
        R_cur = B.copy()
        total_iters = 0
        max_res = 1.0

        for cycle in range(2):
            rnorms_g = cp.linalg.norm(R_cur, axis=0)
            rnorms_h = cp.asnumpy(rnorms_g)
            safe_r = cp.maximum(rnorms_g, 1e-30)
            V_list = [R_cur / safe_r[None, :]]
            Z_list = []
            H = np.zeros((n_ports, self.gmres_max_iter + 1, self.gmres_max_iter), dtype=np.complex128)
            e1 = np.zeros((n_ports, self.gmres_max_iter + 1), dtype=np.complex128)
            e1[:, 0] = rnorms_h
            k_done = 0
            y_ls_all = [None] * n_ports

            for k in range(self.gmres_max_iter):
                Zk = precond_block(V_list[k], skip_iq=(cycle == 0 and k == 0))
                Z_list.append(Zk)
                Wk = matvec_block(Zk)

                # Two-pass CGS/MGS on GPU (zero inner-loop host syncs, rock-solid orthogonality for ill-conditioned MIM/vias!)
                h_col_g = cp.empty((k + 1, n_ports), dtype=cp.complex128)
                for j in range(k + 1):
                    hij_g = cp.sum(cp.conj(V_list[j]) * Wk, axis=0)
                    h_col_g[j, :] = hij_g
                    Wk = Wk - V_list[j] * hij_g[None, :]
                # Re-orthogonalization pass for extreme ill-conditioning stability
                for j in range(k + 1):
                    dh_g = cp.sum(cp.conj(V_list[j]) * Wk, axis=0)
                    h_col_g[j, :] += dh_g
                    Wk = Wk - V_list[j] * dh_g[None, :]
                H[:, :k + 1, k] = cp.asnumpy(h_col_g).T

                h_next_g = cp.linalg.norm(Wk, axis=0)
                h_next_h = cp.asnumpy(h_next_g)
                H[:, k + 1, k] = h_next_h
                k_done = k + 1
                total_iters += 1

                max_res = 0.0
                nonfinite_gmres = (
                    (not bool(np.all(np.isfinite(H[:, :k + 2, :k + 1]))))
                    or (not bool(np.all(np.isfinite(e1[:, :k + 2]))))
                )
                if not nonfinite_gmres:
                    for p in range(n_ports):
                        Hp = H[p, :k + 2, :k + 1]
                        yp, _, _, _ = np.linalg.lstsq(Hp, e1[p, :k + 2], rcond=None)
                        if not bool(np.all(np.isfinite(yp))):
                            nonfinite_gmres = True
                            break
                        y_ls_all[p] = yp
                        rp = float(np.linalg.norm(Hp @ yp - e1[p, :k + 2]) / max(bnorms_orig_h[p], 1e-30))
                        if not np.isfinite(rp):
                            nonfinite_gmres = True
                            break
                        if rp > max_res:
                            max_res = rp
                if nonfinite_gmres:
                    max_res = float("inf")
                    break

                if max_res < self.gmres_tol:
                    break
                safe_h = cp.maximum(h_next_g, 1e-30)
                V_list.append(Wk / safe_h[None, :])

            if not np.isfinite(max_res):
                break
            for j in range(k_done):
                yj_g = cp.asarray(np.array([y_ls_all[p][j] for p in range(n_ports)], dtype=np.complex128))
                X_sol += Z_list[j] * yj_g[None, :]

            if not bool(cp.all(cp.isfinite(X_sol))):
                max_res = float("inf")
                break
            if max_res < self.gmres_tol:
                break
            R_cur = B - matvec_block(X_sol)
            true_res_h = cp.asnumpy(cp.linalg.norm(R_cur, axis=0)) / np.maximum(bnorms_orig_h, 1e-30)
            if not bool(np.all(np.isfinite(true_res_h))):
                max_res = float("inf")
                break
            max_res = float(np.max(true_res_h))
            if max_res < self.gmres_tol:
                break

        self.timings["gmres_iters"].append(total_iters)
        self.timings["gmres_res"].append(float(max_res))

        # P0-6 & A5 safety net: strictly honor self.gmres_tol and finiteness — fall back to exact FP64 direct LU!
        _mixed_tol_thr = max(float(self.gmres_tol), 1e-12)
        if (not np.isfinite(max_res)) or (max_res > _mixed_tol_thr) or (not bool(cp.all(cp.isfinite(X_sol)))):
            self.timings["n_fallbacks_fp64"] += 1
            return self._solve_fp64(w)

        return X_sol[nf+np_cnt:, :]

    def _compute_green_tables_batch_cpp(self, freqs_list: List[float]):
        """
        GIL-free C++/OpenMP multi-frequency Sommerfeld evaluator across all CPU cores.
        Evaluates all (freq, contour_group) tasks in ONE parallel OpenMP call (< 0.05s for 21 freqs!).
        """
        green = self.green
        layers = green.layers
        n_ly = len(layers)
        bottom_pec = 1 if green.bottom_bc == "PEC" else 0
        ly_zbot = np.ascontiguousarray([ly.z_bot for ly in layers], dtype=np.float64)
        ly_ztop = np.ascontiguousarray([ly.z_top for ly in layers], dtype=np.float64)
        ly_thick = np.ascontiguousarray([ly.thick for ly in layers], dtype=np.float64)
        ly_epsr = np.ascontiguousarray([ly.eps_r for ly in layers], dtype=np.float64)
        ly_sigma = np.ascontiguousarray([ly.sigma for ly in layers], dtype=np.float64)
        ly_tand = np.ascontiguousarray([ly.tan_delta for ly in layers], dtype=np.float64)

        def _snap(zv):
            for ly in layers[:-1]:
                if abs(zv - ly.z_top) <= 0.5e-9:
                    return ly.z_top
            return zv

        # Pre-group geometry pairs (independent of frequency!)
        ga_groups = {}
        for ia in range(self.n_fz):
            for ib in range(ia, self.n_fz):
                za, zb = self.fil_z_unique[ia], self.fil_z_unique[ib]
                z_tail = max(abs(za - zb), 2.0e-6)
                ga_groups.setdefault(round(z_tail, 12), []).append((ia, ib, za, zb))

        gp_groups = {}
        c_inf_mat_base = np.zeros((self.n_pz, self.n_pz), dtype=np.float64)
        eps_asym_mat = np.zeros((self.n_pz, self.n_pz), dtype=np.float64)
        for ia in range(self.n_pz):
            for ib in range(ia, self.n_pz):
                za = _snap(self.pan_z_unique[ia])
                zb = _snap(self.pan_z_unique[ib])
                dz_sep = abs(za - zb)
                c_inf = green.exact_c_inf(za, zb)
                eps_asym = 1.0 / max(c_inf, 1e-12)
                c_inf_mat_base[ia, ib] = c_inf_mat_base[ib, ia] = c_inf
                eps_asym_mat[ia, ib] = eps_asym_mat[ib, ia] = eps_asym
                z_tail = max(dz_sep, 1.5e-6)
                k_hi = min(1.5e8, max(2.5e7, 22.0 / max(dz_sep, 0.15e-6)))
                gp_groups.setdefault((round(z_tail, 12), round(k_hi, 1)), []).append((ia, ib, za, zb, c_inf, eps_asym))

        # Flatten all (freq, contour_group) tasks into contiguous buffers for 1 OpenMP call
        _dp = ctypes.POINTER(ctypes.c_double)
        _ip = ctypes.POINTER(ctypes.c_int)
        n_f = len(freqs_list)
        rho_max_g = float(self.rho_grid_h[-1]) if self.n_grid > 0 else 0.0
        c_inf_re_all = [c_inf_mat_base.copy() for _ in range(n_f)]
        c_inf_im_all = [np.zeros((self.n_pz, self.n_pz), dtype=np.float64) for _ in range(n_f)]
        if self.v6_hankel_tail and hasattr(_GREEN_LIB, "eval_hankel64_tasks_omp"):
            # V6/v0.7.4 Exact 45-deg Deformed Diagonal Hankel-64 Tail (P1-1 stable contour + P1-2 complex C_inf!)
            ga_h64: Dict[float, list] = {}
            for _zt, plist in ga_groups.items():
                for (ia, ib, za, zb) in plist:
                    dz_s = abs(za - zb)
                    s_max = min(2.0e10, max(4.0e8, 30.0 / max(dz_s, 0.001e-6)))
                    s_key = float(f"{s_max:.6e}")
                    ga_h64.setdefault(s_key, []).append((ia, ib, za, zb))
            gp_h64: Dict[float, list] = {}
            for _gk, plist in gp_groups.items():
                for (ia, ib, za, zb, c_inf, eps_asym) in plist:
                    dz_s = abs(za - zb)
                    s_max = min(2.0e10, max(4.0e8, 30.0 / max(dz_s, 0.001e-6)))
                    s_key = float(f"{s_max:.6e}")
                    gp_h64.setdefault(s_key, []).append((ia, ib, za, zb, c_inf, eps_asym))

            task_w, task_mode = [], []
            task_boff, task_blen, task_ksplit, task_toff, task_tlen = [], [], [], [], []
            task_pair_off, task_pair_len = [], []
            bkr_re_ch, bkr_im_ch, bdk_re_ch, bdk_im_ch = [], [], [], []
            s_ch, ds_ch = [], []
            za_list, zb_list, cinf_re_list, cinf_im_list, epsa_list = [], [], [], [], []
            task_meta = []
            b_cur = t_cur = pair_cursor = 0
            gp_mode = 2 if self.v5_passivity else 1

            for fi, freq_hz in enumerate(freqs_list):
                f_eff = max(float(freq_hz), 1e3)
                w = 2.0 * np.pi * f_eff
                kr_b, dk_b, k_split = green._build_base_contour_hankel(w, rho_max=rho_max_g)
                n_b = len(kr_b)
                b_off_f = b_cur
                bkr_re_ch.append(kr_b.real); bkr_im_ch.append(kr_b.imag)
                bdk_re_ch.append(dk_b.real); bdk_im_ch.append(dk_b.imag)
                b_cur += n_b

                s0 = max(k_split, 500.0)
                tail_cache_f: Dict[float, Tuple[int, int]] = {}
                def _get_tail(s_max_val: float):
                    nonlocal t_cur
                    if s_max_val not in tail_cache_f:
                        u_max = np.log(1.0 + s_max_val / s0)
                        u_s = 0.5 * (green._gl_xt + 1.0) * u_max
                        du_s = 0.5 * u_max * green._gl_wt
                        s_pts = s0 * (np.exp(u_s) - 1.0)
                        ds_pts = s0 * np.exp(u_s) * du_s
                        tail_cache_f[s_max_val] = (t_cur, len(s_pts))
                        s_ch.append(s_pts); ds_ch.append(ds_pts)
                        t_cur += len(s_pts)
                    return tail_cache_f[s_max_val]

                for s_max_val, pairs in ga_h64.items():
                    t_off, t_len = _get_tail(s_max_val)
                    task_w.append(w); task_mode.append(0)
                    task_boff.append(b_off_f); task_blen.append(n_b); task_ksplit.append(k_split)
                    task_toff.append(t_off); task_tlen.append(t_len)
                    task_pair_off.append(pair_cursor); task_pair_len.append(len(pairs))
                    for (ia, ib, za, zb) in pairs:
                        za_list.append(za); zb_list.append(zb)
                        cinf_re_list.append(0.0); cinf_im_list.append(0.0); epsa_list.append(1.0)
                    task_meta.append((fi, 0, pair_cursor, [(ia, ib) for (ia, ib, _, _) in pairs]))
                    pair_cursor += len(pairs)

                for s_max_val, pairs in gp_h64.items():
                    t_off, t_len = _get_tail(s_max_val)
                    task_w.append(w); task_mode.append(gp_mode)
                    task_boff.append(b_off_f); task_blen.append(n_b); task_ksplit.append(k_split)
                    task_toff.append(t_off); task_tlen.append(t_len)
                    task_pair_off.append(pair_cursor); task_pair_len.append(len(pairs))
                    for (ia, ib, za, zb, _c_inf_real, eps_asym) in pairs:
                        c_inf_c = green.exact_c_inf_complex(za, zb, f_eff)
                        c_inf_re_all[fi][ia, ib] = c_inf_re_all[fi][ib, ia] = c_inf_c.real
                        c_inf_im_all[fi][ia, ib] = c_inf_im_all[fi][ib, ia] = c_inf_c.imag
                        za_list.append(za); zb_list.append(zb)
                        cinf_re_list.append(c_inf_c.real); cinf_im_list.append(c_inf_c.imag); epsa_list.append(eps_asym)
                    task_meta.append((fi, gp_mode, pair_cursor, [(ia, ib) for (ia, ib, _, _, _, _) in pairs]))
                    pair_cursor += len(pairs)

            n_tasks = len(task_w)
            arr_w = np.ascontiguousarray(task_w, dtype=np.float64)
            arr_mode = np.ascontiguousarray(task_mode, dtype=np.int32)
            arr_boff = np.ascontiguousarray(task_boff, dtype=np.int32)
            arr_blen = np.ascontiguousarray(task_blen, dtype=np.int32)
            arr_bkr_re = np.ascontiguousarray(np.concatenate(bkr_re_ch), dtype=np.float64)
            arr_bkr_im = np.ascontiguousarray(np.concatenate(bkr_im_ch), dtype=np.float64)
            arr_bdk_re = np.ascontiguousarray(np.concatenate(bdk_re_ch), dtype=np.float64)
            arr_bdk_im = np.ascontiguousarray(np.concatenate(bdk_im_ch), dtype=np.float64)
            arr_ksplit = np.ascontiguousarray(task_ksplit, dtype=np.float64)
            arr_toff = np.ascontiguousarray(task_toff, dtype=np.int32)
            arr_tlen = np.ascontiguousarray(task_tlen, dtype=np.int32)
            arr_s = np.ascontiguousarray(np.concatenate(s_ch), dtype=np.float64)
            arr_ds = np.ascontiguousarray(np.concatenate(ds_ch), dtype=np.float64)
            arr_poff = np.ascontiguousarray(task_pair_off, dtype=np.int32)
            arr_plen = np.ascontiguousarray(task_pair_len, dtype=np.int32)
            arr_za = np.ascontiguousarray(za_list, dtype=np.float64)
            arr_zb = np.ascontiguousarray(zb_list, dtype=np.float64)
            arr_cinf_re = np.ascontiguousarray(cinf_re_list, dtype=np.float64)
            arr_cinf_im = np.ascontiguousarray(cinf_im_list, dtype=np.float64)
            arr_epsa = np.ascontiguousarray(epsa_list, dtype=np.float64)
            all_out_re = np.empty((pair_cursor, self.n_grid), dtype=np.float64)
            all_out_im = np.empty((pair_cursor, self.n_grid), dtype=np.float64)

            _GREEN_LIB.eval_hankel64_tasks_omp(
                n_ly, bottom_pec,
                ly_zbot.ctypes.data_as(_dp), ly_ztop.ctypes.data_as(_dp), ly_thick.ctypes.data_as(_dp),
                ly_epsr.ctypes.data_as(_dp), ly_sigma.ctypes.data_as(_dp), ly_tand.ctypes.data_as(_dp),
                self.eps_ref_A,
                self.n_grid, self.rho_grid_h.ctypes.data_as(_dp),
                n_tasks,
                arr_w.ctypes.data_as(_dp), arr_mode.ctypes.data_as(_ip),
                arr_boff.ctypes.data_as(_ip), arr_blen.ctypes.data_as(_ip),
                arr_bkr_re.ctypes.data_as(_dp), arr_bkr_im.ctypes.data_as(_dp),
                arr_bdk_re.ctypes.data_as(_dp), arr_bdk_im.ctypes.data_as(_dp),
                arr_ksplit.ctypes.data_as(_dp),
                arr_toff.ctypes.data_as(_ip), arr_tlen.ctypes.data_as(_ip),
                arr_s.ctypes.data_as(_dp), arr_ds.ctypes.data_as(_dp),
                arr_poff.ctypes.data_as(_ip), arr_plen.ctypes.data_as(_ip),
                arr_za.ctypes.data_as(_dp), arr_zb.ctypes.data_as(_dp),
                arr_cinf_re.ctypes.data_as(_dp), arr_cinf_im.ctypes.data_as(_dp), arr_epsa.ctypes.data_as(_dp),
                all_out_re.ctypes.data_as(_dp), all_out_im.ctypes.data_as(_dp),
                self.green_workers,
            )
        else:
            task_w, task_mode, task_kr_off, task_kr_len = [], [], [], []
            task_pair_off, task_pair_len = [], []
            kr_re_chunks, kr_im_chunks, dk_re_chunks, dk_im_chunks = [], [], [], []
            za_list, zb_list, cinf_list, epsa_list = [], [], [], []
            task_meta = []

            kr_cursor = 0
            pair_cursor = 0
            for fi, freq_hz in enumerate(freqs_list):
                f_eff = max(float(freq_hz), 1e3)
                w = 2.0 * np.pi * f_eff
                for z_tail, pairs in ga_groups.items():
                    kr, dk = green._build_contour(w, z_tail, rho_max=rho_max_g)
                    n_kr = len(kr)
                    task_w.append(w); task_mode.append(0)
                    task_kr_off.append(kr_cursor); task_kr_len.append(n_kr)
                    kr_re_chunks.append(kr.real); kr_im_chunks.append(kr.imag)
                    dk_re_chunks.append(dk.real); dk_im_chunks.append(dk.imag)
                    kr_cursor += n_kr
                    task_pair_off.append(pair_cursor); task_pair_len.append(len(pairs))
                    for (ia, ib, za, zb) in pairs:
                        za_list.append(za); zb_list.append(zb); cinf_list.append(0.0); epsa_list.append(1.0)
                    task_meta.append((fi, 0, pair_cursor, [(ia, ib) for (ia, ib, _, _) in pairs]))
                    pair_cursor += len(pairs)

                for (z_tail, k_hi), pairs in gp_groups.items():
                    kr_b, dk_b = green._build_contour(w, z_tail, rho_max=rho_max_g)
                    k_end = float(np.real(kr_b[-1]))
                    if k_hi > k_end * 1.15:
                        if not hasattr(self, "_gl40"):
                            self._gl40 = np.polynomial.legendre.leggauss(180)
                        xg40, wg40 = self._gl40
                        u0, u1 = np.log(k_end), np.log(k_hi)
                        u = 0.5 * (u1 - u0) * xg40 + 0.5 * (u1 + u0)
                        du = 0.5 * (u1 - u0) * wg40
                        kr_hi = np.exp(u) + 0j
                        dk_hi = kr_hi * du
                        kr = np.concatenate([kr_b, kr_hi])
                        dk = np.concatenate([dk_b, dk_hi])
                    else:
                        kr, dk = kr_b, dk_b
                    n_kr = len(kr)
                    gp_mode = 2 if self.v5_passivity else 1
                    task_w.append(w); task_mode.append(gp_mode)
                    task_kr_off.append(kr_cursor); task_kr_len.append(n_kr)
                    kr_re_chunks.append(kr.real); kr_im_chunks.append(kr.imag)
                    dk_re_chunks.append(dk.real); dk_im_chunks.append(dk.imag)
                    kr_cursor += n_kr
                    task_pair_off.append(pair_cursor); task_pair_len.append(len(pairs))
                    for (ia, ib, za, zb, c_inf, eps_asym) in pairs:
                        za_list.append(za); zb_list.append(zb); cinf_list.append(c_inf); epsa_list.append(eps_asym)
                    task_meta.append((fi, gp_mode, pair_cursor, [(ia, ib) for (ia, ib, _, _, _, _) in pairs]))
                    pair_cursor += len(pairs)

            n_tasks = len(task_w)
            arr_w = np.ascontiguousarray(task_w, dtype=np.float64)
            arr_mode = np.ascontiguousarray(task_mode, dtype=np.int32)
            arr_koff = np.ascontiguousarray(task_kr_off, dtype=np.int32)
            arr_klen = np.ascontiguousarray(task_kr_len, dtype=np.int32)
            arr_kr_re = np.ascontiguousarray(np.concatenate(kr_re_chunks), dtype=np.float64)
            arr_kr_im = np.ascontiguousarray(np.concatenate(kr_im_chunks), dtype=np.float64)
            arr_dk_re = np.ascontiguousarray(np.concatenate(dk_re_chunks), dtype=np.float64)
            arr_dk_im = np.ascontiguousarray(np.concatenate(dk_im_chunks), dtype=np.float64)
            arr_poff = np.ascontiguousarray(task_pair_off, dtype=np.int32)
            arr_plen = np.ascontiguousarray(task_pair_len, dtype=np.int32)
            arr_za = np.ascontiguousarray(za_list, dtype=np.float64)
            arr_zb = np.ascontiguousarray(zb_list, dtype=np.float64)
            arr_cinf = np.ascontiguousarray(cinf_list, dtype=np.float64)
            arr_epsa = np.ascontiguousarray(epsa_list, dtype=np.float64)
            all_out_re = np.empty((pair_cursor, self.n_grid), dtype=np.float64)
            all_out_im = np.empty((pair_cursor, self.n_grid), dtype=np.float64)

            _GREEN_LIB.eval_sommerfeld_tasks_omp(
                n_ly, bottom_pec,
                ly_zbot.ctypes.data_as(_dp), ly_ztop.ctypes.data_as(_dp), ly_thick.ctypes.data_as(_dp),
                ly_epsr.ctypes.data_as(_dp), ly_sigma.ctypes.data_as(_dp), ly_tand.ctypes.data_as(_dp),
                self.eps_ref_A,
                self.n_grid, self.rho_grid_h.ctypes.data_as(_dp),
                n_tasks,
                arr_w.ctypes.data_as(_dp), arr_mode.ctypes.data_as(_ip),
                arr_koff.ctypes.data_as(_ip), arr_klen.ctypes.data_as(_ip),
                arr_kr_re.ctypes.data_as(_dp), arr_kr_im.ctypes.data_as(_dp),
                arr_dk_re.ctypes.data_as(_dp), arr_dk_im.ctypes.data_as(_dp),
                arr_poff.ctypes.data_as(_ip), arr_plen.ctypes.data_as(_ip),
                arr_za.ctypes.data_as(_dp), arr_zb.ctypes.data_as(_dp),
                arr_cinf.ctypes.data_as(_dp), arr_epsa.ctypes.data_as(_dp),
                all_out_re.ctypes.data_as(_dp), all_out_im.ctypes.data_as(_dp),
                self.green_workers,
            )

        # Unpack into per-frequency packages
        n_f = len(freqs_list)
        ga_re_all = [np.zeros((self.n_fz, self.n_fz, self.n_grid), dtype=np.float64) for _ in range(n_f)]
        ga_im_all = [np.zeros((self.n_fz, self.n_fz, self.n_grid), dtype=np.float64) for _ in range(n_f)]
        gp_re_all = [np.zeros((self.n_pz, self.n_pz, self.n_grid), dtype=np.float64) for _ in range(n_f)]
        gp_im_all = [np.zeros((self.n_pz, self.n_pz, self.n_grid), dtype=np.float64) for _ in range(n_f)]

        for fi, mode_flag, poff, pairs_ij in task_meta:
            for pi, (ia, ib) in enumerate(pairs_ij):
                r = all_out_re[poff + pi]
                im = all_out_im[poff + pi]
                if mode_flag == 0:
                    ga_re_all[fi][ia, ib] = ga_re_all[fi][ib, ia] = r
                    ga_im_all[fi][ia, ib] = ga_im_all[fi][ib, ia] = im
                else:
                    gp_re_all[fi][ia, ib] = gp_re_all[fi][ib, ia] = r
                    gp_im_all[fi][ia, ib] = gp_im_all[fi][ib, ia] = im

        pkgs = []
        for fi, freq_hz in enumerate(freqs_list):
            f_eff = max(float(freq_hz), 1e3)
            w = 2.0 * np.pi * f_eff
            kA = w * np.sqrt(MU0 * EPS0 * self.eps_ref_A)
            k_pair_mat = w * np.sqrt(MU0 * EPS0 * eps_asym_mat)
            is_via_h = self.via_mask_h if hasattr(self, "via_mask_h") else np.zeros(self.nf, dtype=bool)
            r_eff_h, x_eff_h = compute_skin_impedance_delta(
                f_eff, self.R_vec_h, self.sigma_vec_h, self.w_arr_h, self.t_arr_h,
                is_via_h, self.tb_mask_h, self.side_mask_h, use_half_skin=bool(self.use_half_skin),
            )
            pkgs.append((
                f_eff, w, kA, r_eff_h, x_eff_h,
                ga_re_all[fi], ga_im_all[fi], gp_re_all[fi], gp_im_all[fi],
                c_inf_re_all[fi], c_inf_im_all[fi], k_pair_mat,
            ))
        return pkgs

    def solve_batch(self, freqs_batch: np.ndarray) -> np.ndarray:
        """
        Solve a batch of frequencies:
        Uses GIL-free C++/OpenMP batch Sommerfeld evaluation (< 50ms for 21 freqs!)
        followed by VRAM-resident CUDA assembly and GPU linear solves.
        """
        freqs_list = [float(f) for f in freqs_batch]
        n_f = len(freqs_list)
        S_out = np.empty((n_f, self.n_ports, self.n_ports), dtype=np.complex128)

        if _GREEN_LIB is not None:
            t0 = time.perf_counter()
            pkgs = self._compute_green_tables_batch_cpp(freqs_list)
            self.timings["green_wait"] += time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(self.green_workers, max(1, n_f))) as ex:
                pkgs = list(ex.map(self._compute_green_tables_cpu, freqs_list))
            self.timings["green_wait"] += time.perf_counter() - t0

        for fi, pkg in enumerate(pkgs):
            f_eff, w = pkg[0], pkg[1]
            self._assemble_on_gpu(pkg)

            t0 = time.perf_counter()
            if self.precision == "mixed":
                if max(self.nf, self.np_cnt) <= 750:
                    self.timings["n_small_fp64_direct"] += 1
                    V_g = self._solve_fp64(w)
                else:
                    V_g = self._solve_mixed_gmres(f_eff, w)
            elif self.precision == "fp64":
                V_g = self._solve_fp64(w)
            else:
                V_g = self._solve_fp32(w)
            Sp = cp.asnumpy(self.E_g.T @ V_g) - self.I_p
            cp.cuda.Stream.null.synchronize()
            if not bool(np.all(np.isfinite(Sp))):
                raise FloatingPointError(f"Dense solve produced non-finite S-matrix at f={f_eff:.3e} Hz.")
            self.timings["solve_gpu"] += time.perf_counter() - t0
            self.timings["n_freqs_solved"] += 1
            # P0-13: Return raw unsymmetrized Sp so callers/AFS/doctor see genuine raw reciprocity!
            S_out[fi] = Sp

        return S_out

# ============================================================================
# Adaptive AAA Rational Frequency Sweep (folded cleanly from fast_sweep)
# ============================================================================
def barycentric_rational_fit(z_supp: np.ndarray, f_supp: np.ndarray, z_eval: np.ndarray) -> np.ndarray:
    """
    Fit a vector-valued barycentric rational function on normalized support points z_supp (m,)
    with matrix values f_supp (m, d) using SVD null-space Loewner weights, and evaluate on z_eval (M,).
    """
    m, d = f_supp.shape
    # Normalize z to [-1, 1] for numerical stability
    z_min, z_max = float(np.min(z_supp)), float(np.max(z_supp))
    scale = max(0.5 * (z_max - z_min), 1.0)
    z_mid = 0.5 * (z_min + z_max)
    zs = (z_supp - z_mid) / scale
    ze = (z_eval - z_mid) / scale

    # Choose half the points as greedy AAA support nodes via exact barycentric AAA on the vector data!
    # Start with mean of f_supp as initial constant approximant
    mean_f = np.mean(f_supp, axis=0, keepdims=True)
    R = np.repeat(mean_f, m, axis=0)
    J = list(range(m))
    z_nodes = []
    f_nodes = []
    w = np.array([1.0], dtype=np.complex128)
    best_w, best_zn, best_fn, best_err = None, None, None, 1e99

    max_deg = min(m - 1, 24)
    for step in range(max_deg):
        # Pick sample in J with largest residual across all S-matrix entries
        errs = np.linalg.norm(f_supp[J] - R[J], axis=1)
        idx_rel = int(np.argmax(errs))
        cur_err = float(errs[idx_rel])
        if cur_err < best_err and step >= 2:
            best_err = cur_err
            best_w = w.copy()
            best_zn = np.array(z_nodes, dtype=float)
            best_fn = np.array(f_nodes, dtype=np.complex128)
        if cur_err < 1e-6 and step >= 3:
            break

        j_pick = J.pop(idx_rel)
        z_nodes.append(zs[j_pick])
        f_nodes.append(f_supp[j_pick])
        if len(J) == 0:
            break

        zn = np.array(z_nodes, dtype=float)
        fn = np.array(f_nodes, dtype=np.complex128)  # (k, d)
        zj = zs[J]                                   # (r,)
        fj = f_supp[J]                               # (r, d)

        # Cauchy matrix C_{ab} = 1 / (zj_a - zn_b), shape (r, k)
        C = 1.0 / (zj[:, None] - zn[None, :])
        # Stacked Loewner matrix across all d components: shape (r*d, k)
        # For each component c: L^{(c)}_{ab} = (fj_{a,c} - fn_{b,c}) * C_{ab}
        L_blocks = (fj[:, None, :] - fn[None, :, :]) * C[:, :, None]  # (r, k, d)
        L_mat = np.transpose(L_blocks, (0, 2, 1)).reshape(-1, len(zn))

        _, _, Vh = np.linalg.svd(L_mat, full_matrices=False)
        w = Vh[-1].conj()

        # Re-evaluate R on remaining J
        num = (C * w[None, :]) @ fn  # (r, d)
        den = C @ w                  # (r,)
        R[J] = num / den[:, None]

    if best_w is None:
        best_w = w
        best_zn = np.array(z_nodes, dtype=float)
        best_fn = np.array(f_nodes, dtype=np.complex128)

    # Evaluate final barycentric rational approximant on ze
    out = np.empty((len(ze), d), dtype=np.complex128)
    for i, z in enumerate(ze):
        diffs = z - best_zn
        min_idx = int(np.argmin(np.abs(diffs)))
        if abs(diffs[min_idx]) < 1e-13:
            out[i] = best_fn[min_idx]
        else:
            inv_d = best_w / diffs
            out[i] = (inv_d @ best_fn) / np.sum(inv_d)
    return out


def adaptive_aaa_sweep(
    freqs_target: np.ndarray,
    solve_batch_fn: Callable[[np.ndarray], np.ndarray],
    n_init: int = 12,
    batch_add: int = 6,
    max_samples: int = 36,
    tol: float = 5e-4,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    P1-15: Unified Adaptive Frequency Sweep delegating directly to openpeec.afs.adaptive_frequency_sweep
    (conjugate-symmetric Vector-AAA, causal RHP/Froissart pole guard, exact-sample honest QC).
    Eliminates duplicate unguarded AAA implementations across solvers.
    """
    from .afs import adaptive_frequency_sweep

    freqs_arr = np.asarray(freqs_target, dtype=np.float64)
    n_tot = len(freqs_arr)
    if n_tot <= min(int(n_init), 6):
        S_all = solve_batch_fn(freqs_arr)
        from .postprocess import compute_raw_sparam_metrics
        rm = compute_raw_sparam_metrics(S_all)
        return S_all, freqs_arr, {
            "n_exact": n_tot,
            "converged": True,
            "max_diff": 0.0,
            "sv_raw_max": rm["sv_raw_max"],
            "sv_interp_raw_max": rm["sv_raw_max"],
            "rec_raw_max": rm["rec_raw_max"],
            "rec_raw_abs": rm["rec_raw_abs"],
            "n_clamped": 0,
            "clamped_freq_indices": [],
            "clamped_freqs_hz": [],
            "n_rhp_poles": 0,
            "afs_engine": "openpeec.afs",
        }

    eff_init = min(max(4, int(n_init)), max(4, n_tot - 1), int(max_samples))
    res = adaptive_frequency_sweep(
        solve_one_freq=lambda f: solve_batch_fn(np.array([float(f)], dtype=np.float64))[0],
        solve_batch_freq=solve_batch_fn,
        freqs_out=freqs_arr,
        tol=float(tol),
        min_samples=min(eff_init + 1, int(max_samples), n_tot),
        max_samples=min(int(max_samples), n_tot),
        n_init=eff_init,
        enforce_passivity=True,
        enforce_reciprocity=True,
    )
    info = {
        "n_exact": int(res["n_samples"]),
        "n_samples": int(res["n_samples"]),
        "sampled_freqs_ghz": [round(float(x / 1e9), 4) for x in res["sampled_freqs_hz"]],
        "converged": bool(res["converged"]),
        "max_diff": float(res["est_max_srms"]),
        "est_max_srms": float(res["est_max_srms"]),
        "sv_raw_max": float(res["sv_raw_max"]),
        "sv_interp_raw_max": float(res["sv_interp_raw_max"]),
        "rec_raw_max": float(res["rec_raw_max"]),
        "rec_raw_abs": float(res["rec_raw_abs"]),
        "n_clamped": int(res["n_clamped"]),
        "clamped_freq_indices": list(res.get("clamped_freq_indices", [])),
        "clamped_freqs_hz": list(res.get("clamped_freqs_hz", [])),
        "n_rhp_poles": int(res.get("n_rhp_poles", 0)),
        "afs_engine": "openpeec.afs",
    }
    return res["S"], res["sampled_freqs_hz"], info


# ============================================================================
# Unified Dense GPU Solver Entry (V6.0 Mixed-Precision FP32-Schur / FP64-GMRES)
# ============================================================================
def estimate_dense_vram_gb(nf: int, np_cnt: int, nn: int, precision: str = "auto") -> float:
    """Conservative peak VRAM estimate (GB) for GPUFullWaveBackend (exact V6.0 1.65x guard)."""
    eff_prec = ("fp64" if nf < 1200 else "mixed") if precision == "auto" else precision
    static_b = 4 * (nf ** 2) * 8 + 2 * (np_cnt ** 2) * 8
    active_b = (nf ** 2 + np_cnt ** 2) * 16
    if eff_prec == "mixed":
        work_b = (nf ** 2 + np_cnt ** 2) * 8 + (nf * nn + np_cnt * nn) * 12 + (nn ** 2) * 32
    else:
        work_b = (nf ** 2 + np_cnt ** 2) * 16 + (nf * nn + np_cnt * nn) * 16
    return round(0.65 + 1.65 * (static_b + active_b + work_b) / 1e9, 3)


def solve_mesh_dense_gpu(
    mesh: dict,
    pp,
    freqs_hz: np.ndarray,
    port_defs: Optional[List[str]] = None,
    precision: str = "auto",
    fast_sweep: bool = True,
    aaa_tol: float = 5e-4,
    green_workers: int = 4,
    use_half_skin: Optional[bool] = None,
    v5_passivity: bool = True,
    z0: float = 50.0,
    allow_haca_fallback: bool = True,
    accuracy: str = "standard",
    haca_fallback_kw: Optional[Dict] = None,
) -> Dict:
    """Solve any single-device or compact PEEC mesh on GPU with V6.31 Dense Backend (auto FP64 H-ACA fallback on VRAM pressure, NEVER silent fp32!)."""
    t0 = time.perf_counter()
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    # P1-6: Always enable per-filament Kramers-Kronig half-skin by default (naturally returns 1.0+0j when 0.5*d/delta <= 0.15)
    if use_half_skin is None:
        use_half_skin = True
    acc_tier = str(accuracy or "standard").strip().lower()

    def _build_haca_fb_kw() -> Dict:
        # P0-5: Preserve full accuracy/high tolerances during Dense -> H-ACA internal fallback!
        fb = dict(haca_fallback_kw or {})
        fb.pop("z0", None)
        fb.setdefault("n_threads", max(1, int(green_workers)))
        fb.setdefault("use_half_skin", use_half_skin)
        if acc_tier == "high":
            fb.setdefault("aca_tol_z", 5e-5)
            fb.setdefault("aca_tol_p", 5e-5)
            fb.setdefault("gmres_tol", 5e-7)
        return fb

    # Defect 3: forbid silent fp32 on multi-port circuits; warn if explicitly requested
    n_ports_est = len(port_defs) if port_defs else len(mesh.get("port_nodes", {}))
    if precision == "fp32" and n_ports_est >= 4:
        import warnings as _w
        _w.warn(
            f"precision='fp32' on {n_ports_est}-port circuit risks passivity violation (sv_max > 1.0) and circuit simulation divergence; "
            f"upgrading to FP64 H-ACA or mixed precision is strongly recommended."
        )
    # Defect 3: proactive VRAM check -> seamlessly route to strictly-passive FP64 H-ACA instead of OOM or fp32!
    if allow_haca_fallback and precision != "fp32":
        est_gb = estimate_dense_vram_gb(len(mesh["filaments"]), len(mesh["panels"]), int(mesh["n_nodes"]), precision)
        try:
            free_gb = cp.cuda.Device().mem_info[0] / 1e9
        except Exception:
            free_gb = 20.0
        if est_gb > max(free_gb - 1.2, 1.0):
            from .solver_haca import solve_mesh_haca_gpu
            cp.get_default_memory_pool().free_all_blocks()
            hres = solve_mesh_haca_gpu(
                mesh, pp, freqs_hz, port_defs=port_defs, z0=z0, **_build_haca_fb_kw()
            )
            hres["fallback_from_dense"] = f"VRAM est={est_gb:.2f}GB > free={free_gb:.2f}GB -> FP64 H-ACA"
            hres["accuracy"] = acc_tier
            return hres

    from .green import NLayerGreen
    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)
    try:
        backend = GPUFullWaveBackend(
            mesh, green, z0=z0, precision=precision, green_workers=green_workers,
            port_defs=port_defs, use_half_skin=use_half_skin, v5_passivity=v5_passivity,
        )
    except cp.cuda.memory.OutOfMemoryError:
        if not allow_haca_fallback:
            raise
        cp.get_default_memory_pool().free_all_blocks()
        from .solver_haca import solve_mesh_haca_gpu
        hres = solve_mesh_haca_gpu(
            mesh, pp, freqs_hz, port_defs=port_defs, z0=z0, **_build_haca_fb_kw()
        )
        hres["fallback_from_dense"] = "CUDA OOM in Dense init -> FP64 H-ACA"
        hres["accuracy"] = acc_tier
        return hres
    n_freq = len(freqs_hz)
    try:
        if fast_sweep and n_freq > 14:
            S_arr, _, info = adaptive_aaa_sweep(
                freqs_hz, backend.solve_batch, n_init=12, batch_add=6, max_samples=26, tol=aaa_tol
            )
            sw_info = {"fast_sweep": True, **info}
        else:
            S_arr = backend.solve_batch(freqs_hz)
            sw_info = {"fast_sweep": False, "n_exact": n_freq, "converged": True, "n_clamped": 0, "clamped_freq_indices": [], "clamped_freqs_hz": []}
    except cp.cuda.memory.OutOfMemoryError:
        if not allow_haca_fallback:
            raise
        del backend
        cp.get_default_memory_pool().free_all_blocks()
        from .solver_haca import solve_mesh_haca_gpu
        hres = solve_mesh_haca_gpu(
            mesh, pp, freqs_hz, port_defs=port_defs, z0=z0, **_build_haca_fb_kw()
        )
        hres["fallback_from_dense"] = "CUDA OOM in Dense solve -> FP64 H-ACA"
        hres["accuracy"] = acc_tier
        return hres

    # P0-13 & P1-15: Preserve honest pre-symmetrization & unclamped exact-sample metrics!
    from .postprocess import compute_raw_sparam_metrics
    if sw_info.get("fast_sweep") and "rec_raw_max" in sw_info:
        raw_m = {
            "sv_raw_max": float(sw_info["sv_raw_max"]),
            "rec_raw_max": float(sw_info["rec_raw_max"]),
            "rec_raw_abs": float(sw_info["rec_raw_abs"]),
        }
        n_clamped = int(sw_info.get("n_clamped", 0))
    else:
        raw_m = compute_raw_sparam_metrics(S_arr)
        for fi in range(n_freq):
            S_arr[fi] = 0.5 * (S_arr[fi] + S_arr[fi].T)
        n_clamped = 0

    vram_gb = float(cp.get_default_memory_pool().total_bytes() / (1024.0 ** 3))
    cp.get_default_memory_pool().free_all_blocks()
    wall_s = time.perf_counter() - t0
    sv_max = max(float(np.max(np.linalg.svd(S_arr[k], compute_uv=False))) for k in range(n_freq))
    out_d = {
        "S": S_arr,
        "freqs_hz": freqs_hz,
        "port_names": backend.port_names,
        "n_nodes": backend.nn,
        "n_filaments": backend.nf,
        "n_panels": backend.np_cnt,
        "n_ports": S_arr.shape[1],
        "n_exact_freqs": int(sw_info.get("n_exact", n_freq)),
        "sv_max": float(sv_max),
        "sv_raw_max": raw_m["sv_raw_max"],
        "sv_interp_raw_max": float(sw_info.get("sv_interp_raw_max", raw_m["sv_raw_max"])),
        "rec_max": raw_m["rec_raw_max"],
        "rec_raw_max": raw_m["rec_raw_max"],
        "rec_raw_abs": raw_m["rec_raw_abs"],
        "max_reciprocity": raw_m["rec_raw_max"],
        "n_clamped": n_clamped,
        "clamped_freq_indices": list(sw_info.get("clamped_freq_indices", [])),
        "clamped_freqs_hz": list(sw_info.get("clamped_freqs_hz", [])),
        "n_x_clamped": int(backend.timings.get("n_x_clamped", 0)),
        "peak_vram_gb": round(vram_gb, 4),
        "wall_s": round(wall_s, 3),
        "sweep_info": sw_info,
        "accuracy": acc_tier,
        "timings": backend.timings,
    }
    if sw_info.get("fast_sweep"):
        out_d["afs_info"] = sw_info
    return out_d
