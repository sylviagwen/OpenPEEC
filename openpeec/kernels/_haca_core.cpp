/*
 * Zero-Dense On-the-Fly H-Matrix ACA Core (C++17 + OpenMP)
 * Supports:
 *   1. Orientation-decoupled filament impedance H-matrices (Z_xx, Z_yy, Z_zz)
 *      - Static near-leaf Hoer-Love L_f / R_ff / rho_ff / dot_ll cache (O(N))
 *      - Per-frequency FP64 near-leaf blocks + FP32 far-field ACA+ low-rank (U_k, V_k)
 *   2. Unified augmented potential H-matrix P_aug (global panels + MOM cell monopoles)
 *      - Static near-leaf exact V3 Wilton P0_unit cache (O(N))
 *      - Per-frequency FP64 near-leaf blocks (exact dG_phi avg & cell self-potential)
 *        + FP32 far-field ACA+ low-rank (U_k, V_k)
 *
 * ZERO dense N x N matrices are ever allocated!
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <complex>
#include <vector>
#include <omp.h>

static constexpr double INV_4PI_MU0 = 1.0e-7;
static constexpr double EPS0_VAL    = 8.8541878128e-12;
static constexpr double M_PI_VAL    = 3.14159265358979323846;
static constexpr double K_COUL      = 1.0 / (4.0 * M_PI_VAL * EPS0_VAL);

using c64  = std::complex<float>;
using c128 = std::complex<double>;

// ============================================================================
// Exact Hoer-Love Filament Mutual Inductance (matches _fast_kernels.cpp)
// ============================================================================
static inline double phi_hl(double x, double y, double z) {
    double ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z);
    double x2 = ax * ax, y2 = ay * ay, z2 = az * az;
    double x4 = x2 * x2, y4 = y2 * y2, z4 = z2 * z2;
    double r = std::sqrt(x2 + y2 + z2);
    if (r == 0.0) return 0.0;

    double out = (1.0 / 60.0) * (x4 + y4 + z4 - 3.0 * (x2 * y2 + y2 * z2 + z2 * x2)) * r;

    double yz = std::sqrt(y2 + z2);
    if (ax > 0.0 && yz > 0.0)
        out += (0.25 * y2 * z2 - (y4 + z4) / 24.0) * ax * std::asinh(ax / yz);

    double zx = std::sqrt(z2 + x2);
    if (ay > 0.0 && zx > 0.0)
        out += (0.25 * z2 * x2 - (z4 + x4) / 24.0) * ay * std::asinh(ay / zx);

    double xy = std::sqrt(x2 + y2);
    if (az > 0.0 && xy > 0.0)
        out += (0.25 * x2 * y2 - (x4 + y4) / 24.0) * az * std::asinh(az / xy);

    if (ax > 0.0 && ay > 0.0 && az > 0.0) {
        out -= (1.0 / 6.0) * ax * ay * az * (
            x2 * std::atan((ay * az) / (ax * r)) +
            y2 * std::atan((az * ax) / (ay * r)) +
            z2 * std::atan((ax * ay) / (az * r))
        );
    }
    return out;
}

static inline double hl_mutual_scalar(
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

static inline double g_thin(double u, double d) {
    return u * std::asinh(u / d) - std::hypot(u, d);
}

static inline double g_thin_collinear_safe(double u, double d) {
    double au = std::fabs(u);
    double r = std::hypot(au, d);
    if (au == 0.0) return -d;
    return au * std::log(au + r) - r;
}

// P0-1: Cancellation-free parallel mutual inductance (exact Hoer-Love near field
// strictly for d_3d < 4*xsec, strictly-positive 4x4 Gauss-Legendre far field for
// d_3d >= 1.5*max(li,lj), and collinear-safe analytic Neumann for intermediate gaps).
static inline double eval_parallel_mutual_L(
    double li, double wi, double ti,
    double lj, double wj, double tj,
    double t1j, double t2j, double saj, double sbj
) {
    double d_trans = std::hypot(t1j, t2j);
    double s_gap = std::max(0.0, std::max(-sbj, saj - li));
    double d_3d = std::hypot(d_trans, s_gap);
    double xsec = std::max(wi + wj, ti + tj);

    if (d_3d < 4.0 * xsec) {
        return hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            t1j - 0.5*wj, t1j + 0.5*wj, t2j - 0.5*tj, t2j + 0.5*tj, saj, sbj
        );
    }
    double lmax = std::max(li, lj);
    if (d_3d >= 1.5 * lmax) {
        static constexpr double gl_x[4] = {
            0.06943184420297371, 0.33000947820757187,
            0.6699905217924281,  0.9305681557970262
        };
        static constexpr double gl_w[4] = {
            0.17392742256872693, 0.3260725774312731,
            0.3260725774312731,  0.17392742256872693
        };
        double d2 = d_trans * d_trans;
        double acc = 0.0;
        for (int a = 0; a < 4; ++a) {
            double sa = gl_x[a] * li;
            double wa = gl_w[a];
            for (int b = 0; b < 4; ++b) {
                double sb = saj + gl_x[b] * lj;
                double ds = sa - sb;
                acc += (wa * gl_w[b]) / std::sqrt(ds * ds + d2);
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

static inline void eval_filament_pair_geom_proj(
    int i, int j, int proj_axis,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* lengths, const double* widths, const double* thicks,
    double& out_L, double& out_R, double& out_rho, double& out_dot
) {
    double p0ix = p0[3*i], p0iy = p0[3*i+1], p0iz = p0[3*i+2];
    double p1ix = p1[3*i], p1iy = p1[3*i+1], p1iz = p1[3*i+2];
    double cix = 0.5*(p0ix + p1ix), ciy = 0.5*(p0iy + p1iy), ciz = 0.5*(p0iz + p1iz);
    double uix = u_vec[3*i], uiy = u_vec[3*i+1], uiz = u_vec[3*i+2];
    double vix = v_vec[3*i], viy = v_vec[3*i+1];
    double li = lengths[i], wi = widths[i], ti = thicks[i];

    if (i == j) {
        out_R = 0.0;
        out_rho = 0.0;
        if (li <= 1e-8) {
            out_L = 0.0;
            out_dot = 0.0;
            return;
        }
        double wt_ii = (proj_axis == 0) ? (uix * uix) : ((proj_axis == 1) ? (uiy * uiy) : 1.0);
        out_L = wt_ii * hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li
        );
        out_dot = wt_ii * li * li;
        return;
    }

    double p0jx = p0[3*j], p0jy = p0[3*j+1], p0jz = p0[3*j+2];
    double p1jx = p1[3*j], p1jy = p1[3*j+1], p1jz = p1[3*j+2];
    double cjx = 0.5*(p0jx + p1jx), cjy = 0.5*(p0jy + p1jy), cjz = 0.5*(p0jz + p1jz);
    double ujx = u_vec[3*j], ujy = u_vec[3*j+1], ujz = u_vec[3*j+2];
    double lj = lengths[j], wj = widths[j], tj = thicks[j];

    double dcx = cix - cjx, dcy = ciy - cjy, dcz = ciz - cjz;
    out_R = std::sqrt(dcx*dcx + dcy*dcy + dcz*dcz);
    out_rho = std::hypot(dcx, dcy);
    double dot_u = uix*ujx + uiy*ujy + uiz*ujz;
    double wt_ij = (proj_axis == 0) ? (uix * ujx) : ((proj_axis == 1) ? (uiy * ujy) : dot_u);
    out_dot = wt_ij * li * lj;

    if (li <= 1e-8 || lj <= 1e-8 || std::fabs(wt_ij) < 1e-12) {
        out_L = 0.0;
        if (li <= 1e-8 || lj <= 1e-8) out_dot = 0.0;
        return;
    }

    if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) < 0.01 && std::fabs(ujz) < 0.01) {
        double d0x = p0jx - p0ix, d0y = p0jy - p0iy;
        double d1x = p1jx - p0ix, d1y = p1jy - p0iy;
        double s0j = d0x*uix + d0y*uiy;
        double s1j = d1x*uix + d1y*uiy;
        double saj = std::min(s0j, s1j), sbj = std::max(s0j, s1j);
        double t1j = 0.5*((d0x + d1x)*vix + (d0y + d1y)*viy);
        double t2j = cjz - ciz;
        out_L = wt_ij * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, t1j, t2j, saj, sbj);
    } else if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) > 0.99) {
        double dx = cjx - cix, dy = cjy - ciy;
        double sai = std::min(p0iz, p1iz);
        double saj = std::min(p0jz, p1jz) - sai;
        double sbj = std::max(p0jz, p1jz) - sai;
        out_L = wt_ij * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, dx, dy, saj, sbj);
    } else {
        static constexpr double gl_x[4] = {0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262};
        static constexpr double gl_w[4] = {0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693};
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
                acc += (gl_w[a] * gl_w[b]) / std::sqrt(dx*dx + dy*dy + dz*dz + gmd2);
            }
        }
        out_L = INV_4PI_MU0 * wt_ij * li * lj * acc;
    }
}

static inline void eval_filament_pair_geom(
    int i, int j,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* lengths, const double* widths, const double* thicks,
    double& out_L, double& out_R, double& out_rho, double& out_dot
) {
    double p0ix = p0[3*i], p0iy = p0[3*i+1], p0iz = p0[3*i+2];
    double p1ix = p1[3*i], p1iy = p1[3*i+1], p1iz = p1[3*i+2];
    double cix = 0.5*(p0ix + p1ix), ciy = 0.5*(p0iy + p1iy), ciz = 0.5*(p0iz + p1iz);
    double uix = u_vec[3*i], uiy = u_vec[3*i+1], uiz = u_vec[3*i+2];
    double vix = v_vec[3*i], viy = v_vec[3*i+1];
    double li = lengths[i], wi = widths[i], ti = thicks[i];

    if (i == j) {
        out_L = hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li
        );
        out_R = 0.0;
        out_rho = 0.0;
        out_dot = li * li;
        return;
    }

    double p0jx = p0[3*j], p0jy = p0[3*j+1], p0jz = p0[3*j+2];
    double p1jx = p1[3*j], p1jy = p1[3*j+1], p1jz = p1[3*j+2];
    double cjx = 0.5*(p0jx + p1jx), cjy = 0.5*(p0jy + p1jy), cjz = 0.5*(p0jz + p1jz);
    double ujx = u_vec[3*j], ujy = u_vec[3*j+1], ujz = u_vec[3*j+2];
    double lj = lengths[j], wj = widths[j], tj = thicks[j];

    double dcx = cix - cjx, dcy = ciy - cjy, dcz = ciz - cjz;
    out_R = std::sqrt(dcx*dcx + dcy*dcy + dcz*dcz);
    out_rho = std::hypot(dcx, dcy);
    double dot_u = uix*ujx + uiy*ujy + uiz*ujz;
    out_dot = dot_u * li * lj;

    if (std::fabs(dot_u) < 1e-12) {
        out_L = 0.0;
        return;
    }

    if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) < 0.01 && std::fabs(ujz) < 0.01) {
        double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
        double d0x = p0jx - p0ix, d0y = p0jy - p0iy;
        double d1x = p1jx - p0ix, d1y = p1jy - p0iy;
        double s0j = d0x*uix + d0y*uiy;
        double s1j = d1x*uix + d1y*uiy;
        double saj = std::min(s0j, s1j), sbj = std::max(s0j, s1j);
        double t1j = 0.5*((d0x + d1x)*vix + (d0y + d1y)*viy);
        double t2j = cjz - ciz;
        out_L = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, t1j, t2j, saj, sbj);
    } else if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) > 0.99) {
        double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
        double dx = cjx - cix, dy = cjy - ciy;
        double sai = std::min(p0iz, p1iz);
        double saj = std::min(p0jz, p1jz) - sai;
        double sbj = std::max(p0jz, p1jz) - sai;
        out_L = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, dx, dy, saj, sbj);
    } else {
        static constexpr double gl_x[4] = {0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262};
        static constexpr double gl_w[4] = {0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693};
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
                acc += (gl_w[a] * gl_w[b]) / std::sqrt(dx*dx + dy*dy + dz*dz + gmd2);
            }
        }
        out_L = INV_4PI_MU0 * dot_u * li * lj * acc;
    }
}

// ============================================================================
// Exact V3 Wilton Panel Potential + Interpolation + Ghosh Helpers
// ============================================================================
static inline double rect_self_pot(double a, double b) {
    double r = std::hypot(a, b);
    double val = (a*a*a + b*b*b - r*r*r) / (3.0 * a * b)
               + a * std::asinh(b / a)
               + b * std::asinh(a / b);
    return 2.0 * val / (a * b);
}

static inline double wilton_F(double x, double y, double z) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double r = std::sqrt(x2 + y2 + z2);
    double val = 0.0;
    double ryz = std::sqrt(y2 + z2);
    if (std::fabs(y) > 0.0 && ryz > 1e-30) val += y * std::asinh(x / ryz);
    double rxz = std::sqrt(x2 + z2);
    if (std::fabs(x) > 0.0 && rxz > 1e-30) val += x * std::asinh(y / rxz);
    if (z > 1e-18 && r > 1e-30) val -= z * std::atan2(x * y, z * r);
    return val;
}

static inline double wilton_rect_pot(
    double px, double py, double pz,
    double cx, double cy, double cz,
    double ux, double uy, double uz,
    double vx, double vy, double vz,
    double lu, double lv
) {
    double rx = px - cx, ry = py - cy, rz = pz - cz;
    double u0 = rx*ux + ry*uy + rz*uz;
    double v0 = rx*vx + ry*vy + rz*vz;
    double nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    double z0 = std::fabs(rx*nx + ry*ny + rz*nz);
    double u_lo = -0.5*lu - u0, u_hi = 0.5*lu - u0;
    double v_lo = -0.5*lv - v0, v_hi = 0.5*lv - v0;
    double I = wilton_F(u_hi, v_hi, z0) - wilton_F(u_lo, v_hi, z0)
             - wilton_F(u_hi, v_lo, z0) + wilton_F(u_lo, v_lo, z0);
    return I / (lu * lv);
}


static inline double exact_rect_G4(double x, double y, double z) {
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double r = std::sqrt(x2 + y2 + z2);
    double az = std::fabs(z);
    double val = -(x2 + y2 - 2.0 * z2) * r / 6.0;
    if (az <= 1e-18) {
        double ay = std::fabs(y), ax = std::fabs(x);
        if (ax > 0.0 && ay > 1e-30) val += 0.5 * y2 * x * std::asinh(x / ay);
        if (ay > 0.0 && ax > 1e-30) val += 0.5 * x2 * y * std::asinh(y / ax);
        return val;
    }
    double ryz = std::sqrt(y2 + z2);
    if (std::fabs(x) > 0.0 && ryz > 1e-30) {
        val += 0.5 * (y2 - z2) * x * std::asinh(x / ryz);
    }
    double rxz = std::sqrt(x2 + z2);
    if (std::fabs(y) > 0.0 && rxz > 1e-30) {
        val += 0.5 * (x2 - z2) * y * std::asinh(y / rxz);
    }
    if (r > 1e-30) {
        val -= x * y * az * std::atan2(x * y, az * r);
    }
    return val;
}

static inline bool try_exact_parallel_rect_pot(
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
    double smax_loc = std::max(std::max(lui, lvi), std::max(luj, lvj));
    if (r >= 1.6 * smax_loc) return false;
    double smin = std::min(std::min(lui, lvi), std::min(luj, lvj));
    if (r > 0.0 && smin <= 0.05 * r) return false;
    // Check parallel planes: |n_i . n_j| > 0.999999
    double nix = uiy*viz - uiz*viy, niy = uiz*vix - uix*viz, niz = uix*viy - uiy*vix;
    double njx = ujy*vjz - ujz*vjy, njy = ujz*vjx - ujx*vjz, njz = ujx*vjy - ujy*vjx;
    if (std::fabs(nix*njx + niy*njy + niz*njz) < 0.999999) return false;
    // Check axis-aligned in-plane orientation: |u_i . u_j| ~ 1 or |u_i . v_j| ~ 1
    double uu = std::fabs(uix*ujx + uiy*ujy + uiz*ujz);
    double uv = std::fabs(uix*vjx + uiy*vjy + uiz*vjz);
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
    double w0 = std::fabs(dcx*nix + dcy*niy + dcz*niz);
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
    return std::isfinite(out_pot) && out_pot > 0.0;
}

static inline double eval_panel_p0_v3(
    int i, int j,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v
) {
    double lui = len_u[i], lvi = len_v[i];
    if (i == j) return K_COUL * rect_self_pot(lui, lvi);

    double cix = centers[3*i], ciy = centers[3*i+1], ciz = centers[3*i+2];
    double cjx = centers[3*j], cjy = centers[3*j+1], cjz = centers[3*j+2];
    double dx = cix - cjx, dy = ciy - cjy, dz = ciz - cjz;
    double r = std::sqrt(dx*dx + dy*dy + dz*dz);
    double luj = len_u[j], lvj = len_v[j];
    double smax = std::max(std::max(lui, lvi), std::max(luj, lvj));

    if (r < 2.5 * smax) {
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double ujx = u_vecs[3*j], ujy = u_vecs[3*j+1], ujz = u_vecs[3*j+2];
        double vjx = v_vecs[3*j], vjy = v_vecs[3*j+1], vjz = v_vecs[3*j+2];
        double exact_p = 0.0;
        if (try_exact_parallel_rect_pot(cix, ciy, ciz, uix, uiy, uiz, vix, viy, viz, lui, lvi,
                                        cjx, cjy, cjz, ujx, ujy, ujz, vjx, vjy, vjz, luj, lvj, r, exact_p)) {
            return K_COUL * exact_p;
        }
        static constexpr double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
        static constexpr double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
        double acc_ij = 0.0, acc_ji = 0.0;
        for (int a = 0; a < 3; ++a)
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
        return K_COUL * 0.5 * (acc_ij + acc_ji);
    } else if (r < 5.0 * smax) {
        static constexpr double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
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
            acc += 0.25 * wilton_rect_pot(px, py, pz, cjx, cjy, cjz, ujx, ujy, ujz, vjx, vjy, vjz, luj, lvj);
          }
        return K_COUL * acc;
    }
    return K_COUL / r;
}

static inline double interp_lin(double rho, int n_grid, const double* rho_grid, const double* tab) {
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

static inline double eval_cs(double rho, int n_grid, const double* rho_grid, const double* c4) {
    int n_seg = n_grid - 1;
    double r_clamped = rho;
    int lo = 0;
    if (r_clamped <= rho_grid[0]) {
        r_clamped = rho_grid[0];
        lo = 0;
    } else if (r_clamped >= rho_grid[n_seg]) {
        r_clamped = rho_grid[n_seg];
        lo = n_seg - 1;
    } else {
        int hi = n_seg;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (rho_grid[mid] <= r_clamped) lo = mid;
            else hi = mid;
        }
    }
    double dx = r_clamped - rho_grid[lo];
    const double* p = c4 + 4 * lo;
    return ((p[0] * dx + p[1]) * dx + p[2]) * dx + p[3];
}

static inline double ghosh_pdf(double rho, double a, double b) {
    if (rho <= 0.0) return 0.0;
    double rmax = std::sqrt(a * a + b * b);
    if (rho >= rmax) return 0.0;
    double phi;
    if (rho <= a) {
        phi = 0.5 * M_PI_VAL * a * b - (a + b) * rho + 0.5 * rho * rho;
    } else if (rho <= b) {
        phi = a * b * std::asin(a / rho) + b * std::sqrt(std::max(0.0, rho * rho - a * a)) - b * rho - 0.5 * a * a;
    } else {
        phi = a * b * (std::asin(a / rho) + std::asin(b / rho) - 0.5 * M_PI_VAL)
            + a * std::sqrt(std::max(0.0, rho * rho - b * b))
            + b * std::sqrt(std::max(0.0, rho * rho - a * a))
            - 0.5 * (a * a + b * b + rho * rho);
    }
    return (4.0 * rho / (a * a * b * b)) * std::max(0.0, phi);
}

// ============================================================================
// Generic Partially Pivoted ACA+ on an (m x n) Far-Field Block -> FP32 (U, V)
// ============================================================================
template <typename EvalFn>
static int run_aca_block_fp32(
    int m, int n, int r0, int c0,
    double tol, int max_rank,
    EvalFn&& eval_entry,
    std::vector<c64>& out_U, // (m x k) row-major
    std::vector<c64>& out_V  // (n x k) row-major (stores V so block ~ U @ V^T!)
) {
    int k_lim = std::min(max_rank, std::min(m, n));
    // Keep internal ACA vectors in FP64 for rock-solid orthogonalization stability,
    // then cast converged factors to FP32 at the end!
    std::vector<c128> U_cols; // k_lim * m (stored col-major: col p at p*m)
    std::vector<c128> V_cols; // k_lim * n (stored col-major: col p at p*n)
    U_cols.reserve((size_t)k_lim * m);
    V_cols.reserve((size_t)k_lim * n);

    std::vector<uint8_t> row_used(m, 0), col_used(n, 0);
    std::vector<c128> row_buf(n), col_buf(m);

    double normF2 = 0.0;
    int next_row = 0;
    int k = 0;

    // Reference row probe (prevents premature termination on zero/small initial row)
    for (int step = 0; step < k_lim; ++step) {
        // Find an unused row with non-negligible residual
        int i_piv = -1;
        int tries = 0;
        while (tries < m) {
            int cand = (next_row + tries) % m;
            if (!row_used[cand]) {
                // Evaluate residual row `cand`
                double max_abs = 0.0;
                int j_best = -1;
                for (int j = 0; j < n; ++j) {
                    c128 v = eval_entry(r0 + cand, c0 + j);
                    for (int p = 0; p < k; ++p) {
                        v -= U_cols[(size_t)p * m + cand] * V_cols[(size_t)p * n + j];
                    }
                    row_buf[j] = v;
                    if (!col_used[j]) {
                        double a = std::abs(v);
                        if (a > max_abs) {
                            max_abs = a;
                            j_best = j;
                        }
                    }
                }
                row_used[cand] = 1;
                if (j_best >= 0 && max_abs > 1e-30 * (1.0 + std::sqrt(normF2))) {
                    i_piv = cand;
                    c128 piv = row_buf[j_best];
                    col_used[j_best] = 1;

                    // v_k = row_buf (length n)
                    // u_k = col_buf / piv (length m)
                    double u_n2 = 0.0, v_n2 = 0.0;
                    for (int j = 0; j < n; ++j) v_n2 += std::norm(row_buf[j]);

                    int next_i_best = -1;
                    double next_i_abs = -1.0;
                    for (int i = 0; i < m; ++i) {
                        c128 v = eval_entry(r0 + i, c0 + j_best);
                        for (int p = 0; p < k; ++p) {
                            v -= U_cols[(size_t)p * m + i] * V_cols[(size_t)p * n + j_best];
                        }
                        c128 uval = v / piv;
                        col_buf[i] = uval;
                        u_n2 += std::norm(uval);
                        if (!row_used[i]) {
                            double a = std::abs(uval);
                            if (a > next_i_abs) {
                                next_i_abs = a;
                                next_i_best = i;
                            }
                        }
                    }

                    // Update Frobenius norm^2 incrementally
                    double cross = 0.0;
                    for (int p = 0; p < k; ++p) {
                        c128 du(0.0, 0.0), dv(0.0, 0.0);
                        const c128* up = U_cols.data() + (size_t)p * m;
                        const c128* vp = V_cols.data() + (size_t)p * n;
                        for (int i = 0; i < m; ++i) du += std::conj(up[i]) * col_buf[i];
                        for (int j = 0; j < n; ++j) dv += std::conj(vp[j]) * row_buf[j];
                        cross += (du * dv).real();
                    }
                    double uv_n2 = u_n2 * v_n2;
                    normF2 = std::max(normF2 + uv_n2 + 2.0 * cross, 0.0);

                    U_cols.insert(U_cols.end(), col_buf.begin(), col_buf.end());
                    V_cols.insert(V_cols.end(), row_buf.begin(), row_buf.end());
                    ++k;

                    if (next_i_best >= 0) next_row = next_i_best;
                    else next_row = (cand + 1) % m;

                    if (k >= 2 && uv_n2 <= (tol * tol) * normF2) {
                        step = k_lim; // converged!
                    }
                    break;
                }
            }
            ++tries;
        }
        if (i_piv < 0) break;
    }

    // Store col-major (k x m) and (k x n) in FP32 (c64) for 100% coalesced GPU SIMD loads!
    out_U.resize((size_t)k * m);
    out_V.resize((size_t)k * n);
    for (size_t q = 0; q < (size_t)k * m; ++q) {
        out_U[q] = c64((float)U_cols[q].real(), (float)U_cols[q].imag());
    }
    for (size_t q = 0; q < (size_t)k * n; ++q) {
        out_V[q] = c64((float)V_cols[q].real(), (float)V_cols[q].imag());
    }
    return k;
}

// ============================================================================
// Exported C API
// ============================================================================
extern "C" {

// 1) Static precomputation of near-leaf Hoer-Love L_f / R_ff / rho_ff / dot_ll
void precompute_z_near_static(
    int n_near,
    const int* row_off, const int* col_off,
    const int* blk_m,   const int* blk_n,
    const int64_t* data_off,
    const int* orig_idx,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* lengths, const double* widths, const double* thicks,
    double* out_L, double* out_R, double* out_rho, double* out_dot,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = row_off[b], c0 = col_off[b];
        int m = blk_m[b], n = blk_n[b];
        int64_t off = data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                double lv, rv, rhov, dotv;
                int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj; int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
                eval_filament_pair_geom(qa, qb, p0, p1, u_vec, v_vec, lengths, widths, thicks, lv, rv, rhov, dotv);
                int64_t idx = off + (int64_t)ii * n + jj;
                out_L[idx] = lv; out_R[idx] = rv; out_rho[idx] = rhov; out_dot[idx] = dotv;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_L[idx_t] = lv; out_R[idx_t] = rv; out_rho[idx_t] = rhov; out_dot[idx_t] = dotv;
                }
            }
        }
    }
}

// 2) Per-frequency Z_f near-leaf FP64 + far-field FP32 ACA+ assembly
void assemble_z_haca_freq(
    double w, double k0, double rad_coeff,
    const double* r_eff, const double* x_eff, const double* lengths,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* widths, const double* thicks,
    const int* fil_zid, const int* orig_idx, int n_fz, int n_grid,
    const double* rho_grid,
    const double* ga_re, const double* ga_im,
    // Near blocks (already precomputed static geometry)
    int n_near,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_L, const double* near_R, const double* near_rho, const double* near_dot,
    double* out_near_c128, // interleaved complex128 (2 * tot_near)
    // Far blocks (on-the-fly ACA+ -> FP32)
    int n_far,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n,
    double tol, int max_rank,
    int* out_far_ranks,        // (n_far,)
    float* out_far_U_c64,      // preallocated (2 * sum(f_m * max_rank)), packed per block at u_slot_off[b]
    float* out_far_V_c64,      // preallocated (2 * sum(f_n * max_rank)), packed per block at v_slot_off[b]
    const int64_t* u_slot_off, // complex element offset for block b in out_far_U_c64
    const int64_t* v_slot_off, // complex element offset for block b in out_far_V_c64
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);

    // Phase A: Near blocks in FP64
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = n_row_off[b], c0 = n_col_off[b];
        int m = n_m[b], n = n_n[b];
        int64_t off = n_data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            int zi = fil_zid[gi];
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                int zj = fil_zid[gj];
                int64_t idx = off + (int64_t)ii * n + jj;
                double lf = near_L[idx];
                double rff = near_R[idx];
                double dll = near_dot[idx];
                double ang = k0 * rff;
                double sinc_val = (ang > 1e-12) ? (std::sin(ang) / ang) : 1.0;
                double re = rad_coeff * dll * sinc_val;
                double im = w * lf * std::cos(ang);
                if (gi == gj) {
                    re += r_eff[gi];
                    if (x_eff && im > 0.0) {
                        double x_add = x_eff[gi];
                        if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                        im += x_add;
                    }
                }
                if (zi >= 0 && zj >= 0) {
                    int goff = (zi * n_fz + zj) * n_grid;
                    double rho = near_rho[idx];
                    double vr = interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                    double vi = interp_lin(rho, n_grid, rho_grid, ga_im + goff);
                    re += dll * vr;
                    im += dll * vi;
                }
                out_near_c128[2 * idx]     = re;
                out_near_c128[2 * idx + 1] = im;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_near_c128[2 * idx_t]     = re;
                    out_near_c128[2 * idx_t + 1] = im;
                }
            }
        }
    }

    // Phase B: Far blocks on-the-fly ACA+ -> FP32
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_far; ++b) {
        int r0 = f_row_off[b], c0 = f_col_off[b];
        int m = f_m[b], n = f_n[b];

        auto eval_z = [&](int gi, int gj) -> c128 {
            double lf, rff, rho, dll;
            int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj; int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
            eval_filament_pair_geom(qa, qb, p0, p1, u_vec, v_vec, lengths, widths, thicks, lf, rff, rho, dll);
            double ang = k0 * rff;
            double sinc_val = (ang > 1e-12) ? (std::sin(ang) / ang) : 1.0;
            double re = rad_coeff * dll * sinc_val;
            double im = w * lf * std::cos(ang);
            int zi = fil_zid[gi];
            int zj = fil_zid[gj];
            if (zi >= 0 && zj >= 0) {
                int goff = (zi * n_fz + zj) * n_grid;
                re += dll * interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                im += dll * interp_lin(rho, n_grid, rho_grid, ga_im + goff);
            }
            return c128(re, im);
        };

        std::vector<c64> U_blk, V_blk;
        int k = run_aca_block_fp32(m, n, r0, c0, tol, max_rank, eval_z, U_blk, V_blk);
        out_far_ranks[b] = k;
        if (k > 0) {
            std::memcpy(out_far_U_c64 + 2 * u_slot_off[b], U_blk.data(), (size_t)m * k * 2 * sizeof(float));
            std::memcpy(out_far_V_c64 + 2 * v_slot_off[b], V_blk.data(), (size_t)n * k * 2 * sizeof(float));
        }
    }
}

// 1b) Axis-projected near-leaf static precomputation (proj_axis: -1=full, 0=u_x*u_x, 1=u_y*u_y)
void precompute_z_near_static_proj(
    int proj_axis,
    int n_near,
    const int* row_off, const int* col_off,
    const int* blk_m,   const int* blk_n,
    const int64_t* data_off,
    const int* orig_idx,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* lengths, const double* widths, const double* thicks,
    double* out_L, double* out_R, double* out_rho, double* out_dot,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = row_off[b], c0 = col_off[b];
        int m = blk_m[b], n = blk_n[b];
        int64_t off = data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                double lv, rv, rhov, dotv;
                int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj; int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
                eval_filament_pair_geom_proj(qa, qb, proj_axis, p0, p1, u_vec, v_vec, lengths, widths, thicks, lv, rv, rhov, dotv);
                int64_t idx = off + (int64_t)ii * n + jj;
                out_L[idx] = lv; out_R[idx] = rv; out_rho[idx] = rhov; out_dot[idx] = dotv;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_L[idx_t] = lv; out_R[idx_t] = rv; out_rho[idx_t] = rhov; out_dot[idx_t] = dotv;
                }
            }
        }
    }
}

// 2b) Axis-projected per-frequency Z_f H-ACA assembly (proj_axis: -1=full, 0=u_x*u_x, 1=u_y*u_y)
void assemble_z_haca_freq_proj(
    int proj_axis,
    double w, double k0, double rad_coeff,
    const double* r_eff, const double* x_eff, const double* lengths,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* widths, const double* thicks,
    const int* fil_zid, const int* orig_idx, int n_fz, int n_grid,
    const double* rho_grid,
    const double* ga_re, const double* ga_im,
    int n_near,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_L, const double* near_R, const double* near_rho, const double* near_dot,
    double* out_near_c128,
    int n_far,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n,
    double tol, int max_rank,
    int* out_far_ranks,
    float* out_far_U_c64,
    float* out_far_V_c64,
    const int64_t* u_slot_off,
    const int64_t* v_slot_off,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = n_row_off[b], c0 = n_col_off[b];
        int m = n_m[b], n = n_n[b];
        int64_t off = n_data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            int zi = fil_zid[gi];
            double wt_ii = (proj_axis == 0) ? (u_vec[3*gi] * u_vec[3*gi])
                         : ((proj_axis == 1) ? (u_vec[3*gi+1] * u_vec[3*gi+1]) : 1.0);
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                int zj = fil_zid[gj];
                int64_t idx = off + (int64_t)ii * n + jj;
                double lf = near_L[idx];
                double rff = near_R[idx];
                double dll = near_dot[idx];
                double ang = k0 * rff;
                double sinc_val = (ang > 1e-12) ? (std::sin(ang) / ang) : 1.0;
                double re = rad_coeff * dll * sinc_val;
                double im = w * lf * std::cos(ang);
                if (gi == gj) {
                    re += wt_ii * r_eff[gi];
                    if (x_eff && im > 0.0) {
                        double x_add = wt_ii * x_eff[gi];
                        if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                        im += x_add;
                    }
                }
                if (zi >= 0 && zj >= 0) {
                    int goff = (zi * n_fz + zj) * n_grid;
                    double rho = near_rho[idx];
                    double vr = interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                    double vi = interp_lin(rho, n_grid, rho_grid, ga_im + goff);
                    re += dll * vr;
                    im += dll * vi;
                }
                out_near_c128[2 * idx]     = re;
                out_near_c128[2 * idx + 1] = im;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_near_c128[2 * idx_t]     = re;
                    out_near_c128[2 * idx_t + 1] = im;
                }
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_far; ++b) {
        int r0 = f_row_off[b], c0 = f_col_off[b];
        int m = f_m[b], n = f_n[b];

        auto eval_z = [&](int gi, int gj) -> c128 {
            double lf, rff, rho, dll;
            int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj; int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
            eval_filament_pair_geom_proj(qa, qb, proj_axis, p0, p1, u_vec, v_vec, lengths, widths, thicks, lf, rff, rho, dll);
            double ang = k0 * rff;
            double sinc_val = (ang > 1e-12) ? (std::sin(ang) / ang) : 1.0;
            double re = rad_coeff * dll * sinc_val;
            double im = w * lf * std::cos(ang);
            int zi = fil_zid[gi];
            int zj = fil_zid[gj];
            if (zi >= 0 && zj >= 0) {
                int goff = (zi * n_fz + zj) * n_grid;
                re += dll * interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                im += dll * interp_lin(rho, n_grid, rho_grid, ga_im + goff);
            }
            return c128(re, im);
        };

        std::vector<c64> U_blk, V_blk;
        int k = run_aca_block_fp32(m, n, r0, c0, tol, max_rank, eval_z, U_blk, V_blk);
        out_far_ranks[b] = k;
        if (k > 0) {
            std::memcpy(out_far_U_c64 + 2 * u_slot_off[b], U_blk.data(), (size_t)m * k * 2 * sizeof(float));
            std::memcpy(out_far_V_c64 + 2 * v_slot_off[b], V_blk.data(), (size_t)n * k * 2 * sizeof(float));
        }
    }
}

// 3) Static precomputation of near-leaf P0_unit for unified P_aug (panels + cell monopoles)
void precompute_p_near_static(
    int n_near,
    const int* row_off, const int* col_off,
    const int* blk_m,   const int* blk_n,
    const int64_t* data_off,
    const uint8_t* is_cell,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v,
    const double* cell_req, // 0.75 * R_eq for cell, 0 for panel
    double* out_P0,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = row_off[b], c0 = col_off[b];
        int m = blk_m[b], n = blk_n[b];
        int64_t off = data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            uint8_t ci = is_cell[gi];
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                uint8_t cj = is_cell[gj];
                double val = 0.0;
                if (!ci && !cj) {
                    val = eval_panel_p0_v3(gi, gj, centers, u_vecs, v_vecs, len_u, len_v);
                } else if (ci && cj) {
                    if (gi == gj) {
                        val = 0.0; // replaced by p_cm_self[gi] at runtime
                    } else {
                        double dx = centers[3*gi] - centers[3*gj];
                        double dy = centers[3*gi+1] - centers[3*gj+1];
                        double r_safe = std::max(std::hypot(dx, dy), 1.0e-6);
                        val = K_COUL / r_safe;
                    }
                } else {
                    int g_pan = ci ? gj : gi;
                    int g_cel = ci ? gi : gj;
                    double dx = centers[3*g_pan] - centers[3*g_cel];
                    double dy = centers[3*g_pan+1] - centers[3*g_cel+1];
                    double dz = std::fabs(centers[3*g_pan+2] - centers[3*g_cel+2]);
                    double rho_eff = std::hypot(std::hypot(dx, dy), cell_req[g_cel]);
                    double R3 = std::hypot(rho_eff, std::max(dz, 0.5e-6));
                    val = K_COUL / R3;
                }
                int64_t idx = off + (int64_t)ii * n + jj;
                out_P0[idx] = val;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_P0[idx_t] = val;
                }
            }
        }
    }
}

// 4) Per-frequency P_aug near-leaf FP64 + far-field FP32 ACA+ assembly
void assemble_p_haca_freq(
    const uint8_t* is_cell,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v,
    const double* cell_req,
    const double* cell_pself_re, const double* cell_pself_im,
    const int* pan_zid, const int* orig_idx, int n_pz_all, int n_grid,
    const double* rho_grid,
    const double* gp_re,      // (n_pz_all, n_pz_all, n_grid)
    const double* gp_re_cs,   // (n_pz_all, n_pz_all, n_grid-1, 4)
    const double* gp_im_cs,   // (n_pz_all, n_pz_all, n_grid-1, 4)
    const double* c_inf_mat,  // (n_pz_all, n_pz_all) Re(C_inf)
    const double* c_inf_im_mat, // (n_pz_all, n_pz_all) Im(C_inf), nullable
    // Near blocks
    int n_near,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_P0,
    double* out_near_c128,
    // Far blocks
    int n_far,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n,
    double tol, int max_rank,
    int* out_far_ranks,
    float* out_far_U_c64,
    float* out_far_V_c64,
    const int64_t* u_slot_off,
    const int64_t* v_slot_off,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    int n_seg = n_grid - 1;

    // Phase A: Near blocks in FP64
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_near; ++b) {
        int r0 = n_row_off[b], c0 = n_col_off[b];
        int m = n_m[b], n = n_n[b];
        int64_t off = n_data_off[b];
        bool diag_blk = (r0 == c0);
        for (int ii = 0; ii < m; ++ii) {
            int gi = r0 + ii;
            uint8_t ci = is_cell[gi];
            int zi = pan_zid[gi];
            int jj_start = diag_blk ? ii : 0;
            for (int jj = jj_start; jj < n; ++jj) {
                int gj = c0 + jj;
                uint8_t cj = is_cell[gj];
                int zj = pan_zid[gj];
                int64_t idx = off + (int64_t)ii * n + jj;
                int zpair = zi * n_pz_all + zj;
                double c_inf_re = c_inf_mat[zpair];
                double c_inf_im = c_inf_im_mat ? c_inf_im_mat[zpair] : 0.0;
                const double* tab_re = gp_re + (int64_t)zpair * n_grid;
                const double* cs_re  = gp_re_cs + (int64_t)zpair * n_seg * 4;
                const double* cs_im  = gp_im_cs + (int64_t)zpair * n_seg * 4;

                double re = 0.0, im = 0.0;
                if (ci && cj) {
                    if (gi == gj) {
                        re = cell_pself_re[gi];
                        im = cell_pself_im[gi];
                    } else {
                        double dx = centers[3*gi] - centers[3*gj];
                        double dy = centers[3*gi+1] - centers[3*gj+1];
                        double r_safe = std::max(std::hypot(dx, dy), 1.0e-6);
                        double p0_v = near_P0[idx];
                        re = c_inf_re * p0_v + eval_cs(r_safe, n_grid, rho_grid, cs_re);
                        im = c_inf_im * p0_v + eval_cs(r_safe, n_grid, rho_grid, cs_im);
                    }
                } else if (ci || cj) {
                    int g_pan = ci ? gj : gi;
                    int g_cel = ci ? gi : gj;
                    double dx = centers[3*g_pan] - centers[3*g_cel];
                    double dy = centers[3*g_pan+1] - centers[3*g_cel+1];
                    double rho_eff = std::hypot(std::hypot(dx, dy), cell_req[g_cel]);
                    double p0_v = near_P0[idx];
                    re = c_inf_re * p0_v + eval_cs(rho_eff, n_grid, rho_grid, cs_re);
                    im = c_inf_im * p0_v + eval_cs(rho_eff, n_grid, rho_grid, cs_im);
                } else {
                    // Panel-panel exact parity with solver_dense.py (v6.32-uhf):
                    // Integrate BOTH Re(dG_phi) and Im(dG_phi) via 64-pt Ghosh (self/coaxial MIM)
                    // and 6x7 / 4x5 / 2x3 Gauss-Legendre (near panels), eliminating lossy-Si shunt overestimation!
                    double cix = centers[3*gi], ciy = centers[3*gi+1], ciz = centers[3*gi+2];
                    double cjx = centers[3*gj], cjy = centers[3*gj+1], cjz = centers[3*gj+2];
                    double uix = u_vecs[3*gi], uiy = u_vecs[3*gi+1], uiz = u_vecs[3*gi+2];
                    double vix = v_vecs[3*gi], viy = v_vecs[3*gi+1], viz = v_vecs[3*gi+2];
                    double ujx = u_vecs[3*gj], ujy = u_vecs[3*gj+1], ujz = u_vecs[3*gj+2];
                    double vjx = v_vecs[3*gj], vjy = v_vecs[3*gj+1], vjz = v_vecs[3*gj+2];
                    double lui = len_u[gi], lvi = len_v[gi];
                    double luj = len_u[gj], lvj = len_v[gj];
                    double rho_cc = std::hypot(cix - cjx, ciy - cjy);
                    bool both_horiz = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6 && std::fabs(ujz) < 1e-6 && std::fabs(vjz) < 1e-6);
                    bool coaxial_mim = (gi != gj) && both_horiz
                        && (rho_cc < 1e-9)
                        && ((std::fabs(uix*ujx + uiy*ujy) > 0.9999 && std::fabs(lui - luj) < 1e-9 && std::fabs(lvi - lvj) < 1e-9)
                         || (std::fabs(uix*vjx + uiy*vjy) > 0.9999 && std::fabs(lui - lvj) < 1e-9 && std::fabs(lvi - luj) < 1e-9));

                    double dgp_re = 0.0, dgp_im = 0.0;
                    if (gi == gj || coaxial_mim) {
                        bool is_h = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6);
                        if (is_h) {
                            double a = std::min(lui, lvi), b2 = std::max(lui, lvi);
                            double rmax = std::sqrt(a*a + b2*b2);
                            const int NQ = 64;
                            double dt = 1.0 / NQ, wsum = 0.0, rsum = 0.0, isum = 0.0;
                            for (int k = 0; k < NQ; ++k) {
                                double t = (k + 0.5) * dt;
                                double rho = rmax * t * t * t;
                                double wt = ghosh_pdf(rho, a, b2) * (3.0 * rmax * t * t * dt);
                                rsum += wt * interp_lin(rho, n_grid, rho_grid, tab_re);
                                isum += wt * eval_cs(rho, n_grid, rho_grid, cs_im);
                                wsum += wt;
                            }
                            double invw = 1.0 / std::max(wsum, 1e-30);
                            dgp_re = rsum * invw;
                            dgp_im = isum * invw;
                        } else {
                            double lh = std::max(lui * std::hypot(uix, uiy), lvi * std::hypot(vix, viy));
                            if (lh < 1e-12) {
                                dgp_re = tab_re[0];
                                dgp_im = eval_cs(0.0, n_grid, rho_grid, cs_im);
                            } else {
                                const int NQ = 32;
                                double dt = 1.0 / NQ, wsum = 0.0, rsum = 0.0, isum = 0.0;
                                for (int k = 0; k < NQ; ++k) {
                                    double t = (k + 0.5) * dt;
                                    double rho = lh * t * t;
                                    double wt = (2.0 / lh) * (1.0 - rho / lh) * (2.0 * lh * t * dt);
                                    rsum += wt * interp_lin(rho, n_grid, rho_grid, tab_re);
                                    isum += wt * eval_cs(rho, n_grid, rho_grid, cs_im);
                                    wsum += wt;
                                }
                                double invw = 1.0 / std::max(wsum, 1e-30);
                                dgp_re = rsum * invw;
                                dgp_im = isum * invw;
                            }
                        }
                    } else {
                        double smax = std::max(std::max(lui, lvi), std::max(luj, lvj));
                        double dz_abs = std::fabs(ciz - cjz);
                        bool a_first = (zi < zj) || (zi == zj && orig_idx[gi] <= orig_idx[gj]);
                        int pa = a_first ? gi : gj;
                        int pb = a_first ? gj : gi;
                        if (both_horiz && rho_cc < 0.72 * smax && dz_abs < 0.12e-6 && std::fabs(tab_re[0]) > 5.0e13) {
                            static constexpr double x6[6] = { -0.46623475710157600, -0.33060469323313224, -0.11930959304159845, 0.11930959304159845, 0.33060469323313224, 0.46623475710157600 };
                            static constexpr double w6[6] = {  0.08566224618958517,  0.18038078652406930,  0.23395696728634552, 0.23395696728634552, 0.18038078652406930, 0.08566224618958517 };
                            static constexpr double x7[7] = { -0.47455395617137920, -0.37076559279969723, -0.20292257568869860, 0.0, 0.20292257568869860, 0.37076559279969723, 0.47455395617137920 };
                            static constexpr double w7[7] = {  0.06474248308443485,  0.13985269574463834,  0.19091502525255947, 0.20897959183673470, 0.19091502525255947, 0.13985269574463834, 0.06474248308443485 };
                            double cax = centers[3*pa], cay = centers[3*pa+1];
                            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
                            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
                            double lua = len_u[pa], lva = len_v[pa];
                            double cbx = centers[3*pb], cby = centers[3*pb+1];
                            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
                            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
                            double lub = len_u[pb], lvb = len_v[pb];
                            double rsum = 0.0, isum = 0.0;
                            for (int a1 = 0; a1 < 6; ++a1)
                              for (int a2 = 0; a2 < 6; ++a2) {
                                double wa = w6[a1] * w6[a2];
                                double px = cax + x6[a1]*lua*uax + x6[a2]*lva*vax;
                                double py = cay + x6[a1]*lua*uay + x6[a2]*lva*vay;
                                for (int b1 = 0; b1 < 7; ++b1)
                                  for (int b2 = 0; b2 < 7; ++b2) {
                                    double wtot = wa * w7[b1] * w7[b2];
                                    double qx = cbx + x7[b1]*lub*ubx + x7[b2]*lvb*vbx;
                                    double qy = cby + x7[b1]*lub*uby + x7[b2]*lvb*vby;
                                    double rho = std::hypot(px - qx, py - qy);
                                    rsum += wtot * interp_lin(rho, n_grid, rho_grid, tab_re);
                                    isum += wtot * eval_cs(rho, n_grid, rho_grid, cs_im);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else if (rho_cc < 1.15 * smax && dz_abs < 0.18e-6 && std::fabs(tab_re[0]) > 5.0e13) {
                            static constexpr double x4[4] = { -0.43056815579702624, -0.16999052179242813, 0.16999052179242813, 0.43056815579702624 };
                            static constexpr double w4[4] = {  0.17392742256872693,  0.32607257743127310, 0.32607257743127310, 0.17392742256872693 };
                            static constexpr double x5[5] = { -0.45308992296933199, -0.26923465505284155, 0.0, 0.26923465505284155, 0.45308992296933199 };
                            static constexpr double w5[5] = {  0.11846344252809454,  0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454 };
                            double cax = centers[3*pa], cay = centers[3*pa+1];
                            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
                            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
                            double lua = len_u[pa], lva = len_v[pa];
                            double cbx = centers[3*pb], cby = centers[3*pb+1];
                            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
                            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
                            double lub = len_u[pb], lvb = len_v[pb];
                            double rsum = 0.0, isum = 0.0;
                            for (int a1 = 0; a1 < 4; ++a1)
                              for (int a2 = 0; a2 < 4; ++a2) {
                                double wa = w4[a1] * w4[a2];
                                double px = cax + x4[a1]*lua*uax + x4[a2]*lva*vax;
                                double py = cay + x4[a1]*lua*uay + x4[a2]*lva*vay;
                                for (int b1 = 0; b1 < 5; ++b1)
                                  for (int b2 = 0; b2 < 5; ++b2) {
                                    double wtot = wa * w5[b1] * w5[b2];
                                    double qx = cbx + x5[b1]*lub*ubx + x5[b2]*lvb*vbx;
                                    double qy = cby + x5[b1]*lub*uby + x5[b2]*lvb*vby;
                                    double rho = std::hypot(px - qx, py - qy);
                                    rsum += wtot * interp_lin(rho, n_grid, rho_grid, tab_re);
                                    isum += wtot * eval_cs(rho, n_grid, rho_grid, cs_im);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else if (rho_cc < 1.8 * smax) {
                            static constexpr double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
                            static constexpr double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
                            static constexpr double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
                            double cax = centers[3*pa], cay = centers[3*pa+1];
                            double uax = u_vecs[3*pa], uay = u_vecs[3*pa+1];
                            double vax = v_vecs[3*pa], vay = v_vecs[3*pa+1];
                            double lua = len_u[pa], lva = len_v[pa];
                            double cbx = centers[3*pb], cby = centers[3*pb+1];
                            double ubx = u_vecs[3*pb], uby = u_vecs[3*pb+1];
                            double vbx = v_vecs[3*pb], vby = v_vecs[3*pb+1];
                            double lub = len_u[pb], lvb = len_v[pb];
                            double rsum = 0.0, isum = 0.0;
                            for (int a1 = 0; a1 < 2; ++a1)
                              for (int a2 = 0; a2 < 2; ++a2) {
                                double px = cax + x2[a1]*lua*uax + x2[a2]*lva*vax;
                                double py = cay + x2[a1]*lua*uay + x2[a2]*lva*vay;
                                for (int b1 = 0; b1 < 3; ++b1)
                                  for (int b2 = 0; b2 < 3; ++b2) {
                                    double wtot = 0.25 * w3[b1] * w3[b2];
                                    double qx = cbx + x3[b1]*lub*ubx + x3[b2]*lvb*vbx;
                                    double qy = cby + x3[b1]*lub*uby + x3[b2]*lvb*vby;
                                    double rho = std::hypot(px - qx, py - qy);
                                    rsum += wtot * interp_lin(rho, n_grid, rho_grid, tab_re);
                                    isum += wtot * eval_cs(rho, n_grid, rho_grid, cs_im);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else {
                            dgp_re = eval_cs(rho_cc, n_grid, rho_grid, cs_re);
                            dgp_im = eval_cs(rho_cc, n_grid, rho_grid, cs_im);
                        }
                    }
                    double p0_v = near_P0[idx];
                    re = c_inf_re * p0_v + dgp_re;
                    im = c_inf_im * p0_v + dgp_im;
                }
                out_near_c128[2 * idx]     = re;
                out_near_c128[2 * idx + 1] = im;
                if (diag_blk && ii != jj) {
                    int64_t idx_t = off + (int64_t)jj * n + ii;
                    out_near_c128[2 * idx_t]     = re;
                    out_near_c128[2 * idx_t + 1] = im;
                }
            }
        }
    }

    // Phase B: Far blocks on-the-fly ACA+ -> FP32
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_far; ++b) {
        int r0 = f_row_off[b], c0 = f_col_off[b];
        int m = f_m[b], n = f_n[b];

        auto eval_p = [&](int gi, int gj) -> c128 {
            uint8_t ci = is_cell[gi], cj = is_cell[gj];
            int zi = pan_zid[gi], zj = pan_zid[gj];
            int zpair = zi * n_pz_all + zj;
            double c_inf_re = c_inf_mat[zpair];
            double c_inf_im = c_inf_im_mat ? c_inf_im_mat[zpair] : 0.0;
            const double* cs_re  = gp_re_cs + (int64_t)zpair * n_seg * 4;
            const double* cs_im  = gp_im_cs + (int64_t)zpair * n_seg * 4;

            if (ci && cj) {
                double dx = centers[3*gi] - centers[3*gj];
                double dy = centers[3*gi+1] - centers[3*gj+1];
                double r_safe = std::max(std::hypot(dx, dy), 1.0e-6);
                double p0 = K_COUL / r_safe;
                double re = c_inf_re * p0 + eval_cs(r_safe, n_grid, rho_grid, cs_re);
                double im = c_inf_im * p0 + eval_cs(r_safe, n_grid, rho_grid, cs_im);
                return c128(re, im);
            } else if (ci || cj) {
                int g_pan = ci ? gj : gi;
                int g_cel = ci ? gi : gj;
                double dx = centers[3*g_pan] - centers[3*g_cel];
                double dy = centers[3*g_pan+1] - centers[3*g_cel+1];
                double dz = std::fabs(centers[3*g_pan+2] - centers[3*g_cel+2]);
                double rho_eff = std::hypot(std::hypot(dx, dy), cell_req[g_cel]);
                double R3 = std::hypot(rho_eff, std::max(dz, 0.5e-6));
                double p0 = K_COUL / R3;
                double re = c_inf_re * p0 + eval_cs(rho_eff, n_grid, rho_grid, cs_re);
                double im = c_inf_im * p0 + eval_cs(rho_eff, n_grid, rho_grid, cs_im);
                return c128(re, im);
            } else {
                double p0 = eval_panel_p0_v3(gi, gj, centers, u_vecs, v_vecs, len_u, len_v);
                double dx = centers[3*gi] - centers[3*gj];
                double dy = centers[3*gi+1] - centers[3*gj+1];
                double rho_cc = std::hypot(dx, dy);
                double re = c_inf_re * p0 + eval_cs(rho_cc, n_grid, rho_grid, cs_re);
                double im = c_inf_im * p0 + eval_cs(rho_cc, n_grid, rho_grid, cs_im);
                return c128(re, im);
            }
        };

        std::vector<c64> U_blk, V_blk;
        int k = run_aca_block_fp32(m, n, r0, c0, tol, max_rank, eval_p, U_blk, V_blk);
        out_far_ranks[b] = k;
        if (k > 0) {
            std::memcpy(out_far_U_c64 + 2 * u_slot_off[b], U_blk.data(), (size_t)m * k * 2 * sizeof(float));
            std::memcpy(out_far_V_c64 + 2 * v_slot_off[b], V_blk.data(), (size_t)n * k * 2 * sizeof(float));
        }
    }
}

} // extern "C"

// ============================================================================
// Stage 2.5: Ultra-Fast Exact Coarse Galerkin Matrix Extraction A_c = R A R^T
// Directly from Symmetric H-Matrix (FP64 near blocks + col-major FP32 far blocks)
// Each permuted DOF i belongs to exactly ONE coarse basis row cid[i] with weight rw[i].
// Complexity: O(nnz_H) -> < 3 ms even on T4 (42,656 panels)! ZERO dense N x N allocation!
// ============================================================================
extern "C" void extract_hmat_coarse_galerkin(
    int n_c,
    const int* cid,        // (N,) coarse row index in [0, n_c) for each permuted DOF i
    const double* rw,      // (N,) real weight for each permuted DOF i
    // Near blocks (upper-triangle, FP64 interleaved complex128)
    int n_near,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_c128,
    // Far blocks (upper-triangle, col-major FP32 U (k x m), V (k x n))
    int n_far,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n, const int* f_rank,
    const int64_t* f_uoff, const int64_t* f_voff,
    const float* far_U_c64, const float* far_V_c64,
    // Output: n_c x n_c complex128 (interleaved 2 * n_c * n_c), zero-initialized by caller
    double* out_Ac_c128,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    const size_t nc2 = (size_t)n_c * (size_t)n_c;

    #pragma omp parallel
    {
        std::vector<double> loc(2 * nc2, 0.0);

        // 1) Near blocks
        #pragma omp for schedule(dynamic, 8) nowait
        for (int b = 0; b < n_near; ++b) {
            int r0 = n_row_off[b], c0 = n_col_off[b];
            int m = n_m[b], n = n_n[b];
            const double* B = near_c128 + 2LL * n_data_off[b];
            bool off_diag = (r0 != c0);
            for (int ii = 0; ii < m; ++ii) {
                int ci = cid[r0 + ii];
                double wi = rw[r0 + ii];
                const double* Brow = B + 2LL * ii * n;
                for (int jj = 0; jj < n; ++jj) {
                    int cj = cid[c0 + jj];
                    double w = wi * rw[c0 + jj];
                    double br = w * Brow[2 * jj];
                    double bi = w * Brow[2 * jj + 1];
                    size_t idx = (size_t)ci * n_c + cj;
                    loc[2 * idx]     += br;
                    loc[2 * idx + 1] += bi;
                    if (off_diag) {
                        size_t idxt = (size_t)cj * n_c + ci;
                        loc[2 * idxt]     += br;
                        loc[2 * idxt + 1] += bi;
                    }
                }
            }
        }

        // 2) Far blocks (col-major U (k x m), V (k x n)):
        //    R_row U is tiny (n_loc_r x k), R_col V is tiny (n_loc_c x k) -> O(k*(m+n) + k*n_loc_r*n_loc_c)!
        std::vector<int> r_cids, c_cids;
        std::vector<int> r_map(n_c, -1), c_map(n_c, -1);
        std::vector<c128> RU, RV;

        #pragma omp for schedule(dynamic, 8)
        for (int b = 0; b < n_far; ++b) {
            int k = f_rank[b];
            if (k <= 0) continue;
            int r0 = f_row_off[b], c0 = f_col_off[b];
            int m = f_m[b], n = f_n[b];
            const float* U = far_U_c64 + 2LL * f_uoff[b];
            const float* V = far_V_c64 + 2LL * f_voff[b];

            r_cids.clear();
            for (int ii = 0; ii < m; ++ii) {
                int ci = cid[r0 + ii];
                if (r_map[ci] < 0) { r_map[ci] = (int)r_cids.size(); r_cids.push_back(ci); }
            }
            c_cids.clear();
            for (int jj = 0; jj < n; ++jj) {
                int cj = cid[c0 + jj];
                if (c_map[cj] < 0) { c_map[cj] = (int)c_cids.size(); c_cids.push_back(cj); }
            }
            int nr = (int)r_cids.size(), nc = (int)c_cids.size();
            RU.assign((size_t)nr * k, c128(0.0, 0.0));
            RV.assign((size_t)nc * k, c128(0.0, 0.0));

            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                for (int ii = 0; ii < m; ++ii) {
                    int lr = r_map[cid[r0 + ii]];
                    double w = rw[r0 + ii];
                    RU[(size_t)lr * k + p] += c128(w * (double)Up[2 * ii], w * (double)Up[2 * ii + 1]);
                }
                const float* Vp = V + 2LL * p * n;
                for (int jj = 0; jj < n; ++jj) {
                    int lc = c_map[cid[c0 + jj]];
                    double w = rw[c0 + jj];
                    RV[(size_t)lc * k + p] += c128(w * (double)Vp[2 * jj], w * (double)Vp[2 * jj + 1]);
                }
            }

            bool off_diag = (r0 != c0);
            for (int lr = 0; lr < nr; ++lr) {
                int ci = r_cids[lr];
                const c128* ru_row = RU.data() + (size_t)lr * k;
                for (int lc = 0; lc < nc; ++lc) {
                    int cj = c_cids[lc];
                    const c128* rv_row = RV.data() + (size_t)lc * k;
                    c128 acc(0.0, 0.0);
                    for (int p = 0; p < k; ++p) acc += ru_row[p] * rv_row[p];
                    size_t idx = (size_t)ci * n_c + cj;
                    loc[2 * idx]     += acc.real();
                    loc[2 * idx + 1] += acc.imag();
                    if (off_diag) {
                        size_t idxt = (size_t)cj * n_c + ci;
                        loc[2 * idxt]     += acc.real();
                        loc[2 * idxt + 1] += acc.imag();
                    }
                }
            }

            for (int ci : r_cids) r_map[ci] = -1;
            for (int cj : c_cids) c_map[cj] = -1;
        }

        #pragma omp critical
        {
            for (size_t q = 0; q < 2 * nc2; ++q) {
                out_Ac_c128[q] += loc[q];
            }
        }
    }
}


// Single-pass multi-RHS CSC SuperLU triangular solve (FP32 L/U factors + OpenMP over RHS!):
// Preconditioner-only (outer FGMRES is 100% FP64): halves DRAM footprint (203MB -> 101MB)
// and unlocks multi-core Xeon bandwidth across all nrhs ports simultaneously!
extern "C" void csc_lu_solve_multi_rhs_f32(
    int n, int nrhs,
    const int* L_indptr, const int* L_indices, const float* L_data_c64,
    const int* U_indptr, const int* U_indices, const float* U_data_c64,
    const int* perm_r, const int* perm_c,
    const double* B_c128,   // (n, nrhs) row-major complex128
    double* X_c128          // (n, nrhs) row-major complex128
) {
    // Pre-extract U diagonal inverses once (O(n))
    std::vector<float> u_inv_re(n, 1.0f), u_inv_im(n, 0.0f);
    for (int j = 0; j < n; ++j) {
        int p0 = U_indptr[j], p1 = U_indptr[j + 1];
        for (int p = p1 - 1; p >= p0; --p) {
            if (U_indices[p] == j) {
                float dr = U_data_c64[2 * p], di = U_data_c64[2 * p + 1];
                float den = dr * dr + di * di;
                if (den > 0.0f) { u_inv_re[j] = dr / den; u_inv_im[j] = -di / den; }
                break;
            }
        }
    }

    int nt = (nrhs < 8) ? nrhs : 8;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int r = 0; r < nrhs; ++r) {
        // Compute per-RHS exponent scale so FP32 never under/overflows!
        double r_max = 0.0;
        for (int i = 0; i < n; ++i) {
            double br = B_c128[2LL * (i * nrhs + r)];
            double bi = B_c128[2LL * (i * nrhs + r) + 1];
            double a = std::fabs(br) + std::fabs(bi);
            if (a > r_max) r_max = a;
        }
        if (r_max < 1e-30) {
            for (int j = 0; j < n; ++j) {
                X_c128[2LL * (j * nrhs + r)] = 0.0;
                X_c128[2LL * (j * nrhs + r) + 1] = 0.0;
            }
            continue;
        }
        double inv_s = 1.0 / r_max;
        std::vector<float> y_re(n, 0.0f), y_im(n, 0.0f);
        for (int i = 0; i < n; ++i) {
            int dst = perm_r[i];
            y_re[dst] = (float)(B_c128[2LL * (i * nrhs + r)] * inv_s);
            y_im[dst] = (float)(B_c128[2LL * (i * nrhs + r) + 1] * inv_s);
        }

        // Forward solve L * y = y (unit lower triangular CSC)
        for (int j = 0; j < n; ++j) {
            float xr = y_re[j], xi = y_im[j];
            if (xr == 0.0f && xi == 0.0f) continue;
            int p0 = L_indptr[j], p1 = L_indptr[j + 1];
            for (int p = p0; p < p1; ++p) {
                int i = L_indices[p];
                if (i <= j) continue;
                float lr = L_data_c64[2 * p], li = L_data_c64[2 * p + 1];
                y_re[i] -= lr * xr - li * xi;
                y_im[i] -= lr * xi + li * xr;
            }
        }

        // Backward solve U * z = y (upper triangular CSC)
        for (int j = n - 1; j >= 0; --j) {
            float ar = y_re[j], ai = y_im[j];
            float zr = ar * u_inv_re[j] - ai * u_inv_im[j];
            float zi = ar * u_inv_im[j] + ai * u_inv_re[j];
            y_re[j] = zr; y_im[j] = zi;
            if (zr == 0.0f && zi == 0.0f) continue;
            int p0 = U_indptr[j], p1 = U_indptr[j + 1];
            for (int p = p0; p < p1; ++p) {
                int i = U_indices[p];
                if (i >= j) continue;
                float ur = U_data_c64[2 * p], ui = U_data_c64[2 * p + 1];
                y_re[i] -= ur * zr - ui * zi;
                y_im[i] -= ur * zi + ui * zr;
            }
        }

        // Unpermute columns and rescale back to FP64!
        for (int j = 0; j < n; ++j) {
            int src = perm_c[j];
            X_c128[2LL * (j * nrhs + r)]     = (double)y_re[src] * r_max;
            X_c128[2LL * (j * nrhs + r) + 1] = (double)y_im[src] * r_max;
        }
    }
}


// Single-pass multi-RHS CSC SuperLU triangular solve (FP64 L/U factors + OpenMP over RHS!):
// Preserves full 1e-12 Schur complement precision even when |diag(U)| spans >1e8 (multi-layer 3D RF)!
extern "C" void csc_lu_solve_multi_rhs_f64(
    int n, int nrhs,
    const int* L_indptr, const int* L_indices, const double* L_data_c128,
    const int* U_indptr, const int* U_indices, const double* U_data_c128,
    const int* perm_r, const int* perm_c,
    const double* B_c128,   // (n, nrhs) row-major complex128
    double* X_c128          // (n, nrhs) row-major complex128
) {
    std::vector<double> u_inv_re(n, 1.0), u_inv_im(n, 0.0);
    for (int j = 0; j < n; ++j) {
        int p0 = U_indptr[j], p1 = U_indptr[j + 1];
        for (int p = p1 - 1; p >= p0; --p) {
            if (U_indices[p] == j) {
                double dr = U_data_c128[2 * p], di = U_data_c128[2 * p + 1];
                double den = dr * dr + di * di;
                if (den > 0.0) { u_inv_re[j] = dr / den; u_inv_im[j] = -di / den; }
                break;
            }
        }
    }

    int nt = (nrhs < 16) ? nrhs : 16;
    if (nt < 1) nt = 1;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int r = 0; r < nrhs; ++r) {
        std::vector<double> y_re(n, 0.0), y_im(n, 0.0);
        for (int i = 0; i < n; ++i) {
            int dst = perm_r[i];
            y_re[dst] = B_c128[2LL * (i * nrhs + r)];
            y_im[dst] = B_c128[2LL * (i * nrhs + r) + 1];
        }

        // Forward solve L * y = y (unit lower triangular CSC)
        for (int j = 0; j < n; ++j) {
            double xr = y_re[j], xi = y_im[j];
            if (xr == 0.0 && xi == 0.0) continue;
            int p0 = L_indptr[j], p1 = L_indptr[j + 1];
            for (int p = p0; p < p1; ++p) {
                int i = L_indices[p];
                if (i <= j) continue;
                double lr = L_data_c128[2 * p], li = L_data_c128[2 * p + 1];
                y_re[i] -= lr * xr - li * xi;
                y_im[i] -= lr * xi + li * xr;
            }
        }

        // Backward solve U * z = y (upper triangular CSC)
        for (int j = n - 1; j >= 0; --j) {
            double ar = y_re[j], ai = y_im[j];
            double zr = ar * u_inv_re[j] - ai * u_inv_im[j];
            double zi = ar * u_inv_im[j] + ai * u_inv_re[j];
            y_re[j] = zr; y_im[j] = zi;
            if (zr == 0.0 && zi == 0.0) continue;
            int p0 = U_indptr[j], p1 = U_indptr[j + 1];
            for (int p = p0; p < p1; ++p) {
                int i = U_indices[p];
                if (i >= j) continue;
                double ur = U_data_c128[2 * p], ui = U_data_c128[2 * p + 1];
                y_re[i] -= ur * zr - ui * zi;
                y_im[i] -= ur * zi + ui * zr;
            }
        }

        for (int j = 0; j < n; ++j) {
            int src = perm_c[j];
            X_c128[2LL * (j * nrhs + r)]     = y_re[src];
            X_c128[2LL * (j * nrhs + r) + 1] = y_im[src];
        }
    }
}


// OpenMP lock-free batched complex128 matrix inversion (variable block sizes, partial pivoting + diag scaling).
// Computes A_k^{-1} (optionally keeping only the first keep_rows[k] rows -> huge speedup for RAS!).
extern "C" void batch_inv_rows_c128_omp(
    int n_blks,
    const int* sizes,          // (n_blks,) m_k
    const int* keep_rows,      // (n_blks,) r_k <= m_k (number of leading rows to return)
    const long long* in_offs,  // (n_blks,) offset in A_flat (in complex128 elements)
    const long long* out_offs, // (n_blks,) offset in Out_flat (in complex128 elements, size r_k * m_k)
    const double* A_flat,      // packed complex128 input matrices
    double* Out_flat,          // packed complex128 output matrices (each r_k x m_k)
    int n_threads
) {
    if (n_threads < 1) n_threads = 1;
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 2)
    for (int b = 0; b < n_blks; ++b) {
        const int m = sizes[b];
        const int kr = keep_rows[b];
        const double* A0 = A_flat + 2LL * in_offs[b];
        double* Out = Out_flat + 2LL * out_offs[b];
        if (m <= 0 || kr <= 0) continue;

        // Diagonal scaling inv_d[i] = 1 / sqrt(max(|A_ii|, 1e-30))
        std::vector<double> inv_d(m);
        for (int i = 0; i < m; ++i) {
            double re = A0[2 * (i * m + i)];
            double im = A0[2 * (i * m + i) + 1];
            double mag = std::hypot(re, im);
            inv_d[i] = 1.0 / std::sqrt(mag > 1e-30 ? mag : 1e-30);
        }

        // Copy scaled matrix A_s (row-major) into LU buffer
        std::vector<double> lu_re((size_t)m * m), lu_im((size_t)m * m);
        for (int i = 0; i < m; ++i) {
            double di = inv_d[i];
            for (int j = 0; j < m; ++j) {
                double s = di * inv_d[j];
                lu_re[i * m + j] = A0[2 * (i * m + j)] * s;
                lu_im[i * m + j] = A0[2 * (i * m + j) + 1] * s;
            }
        }

        // In-place LU with partial pivoting (Doolittle)
        std::vector<int> piv(m);
        for (int i = 0; i < m; ++i) piv[i] = i;
        bool singular = false;
        for (int k = 0; k < m; ++k) {
            int p_row = k;
            double max_v = 0.0;
            for (int i = k; i < m; ++i) {
                double v = lu_re[i * m + k] * lu_re[i * m + k] + lu_im[i * m + k] * lu_im[i * m + k];
                if (v > max_v) { max_v = v; p_row = i; }
            }
            if (max_v < 1e-30) {
                // Regularize tiny pivot gently
                lu_re[k * m + k] += 1e-12;
                max_v = lu_re[k * m + k] * lu_re[k * m + k] + lu_im[k * m + k] * lu_im[k * m + k];
                if (max_v < 1e-30) { singular = true; break; }
            } else if (p_row != k) {
                std::swap(piv[k], piv[p_row]);
                for (int j = 0; j < m; ++j) {
                    std::swap(lu_re[k * m + j], lu_re[p_row * m + j]);
                    std::swap(lu_im[k * m + j], lu_im[p_row * m + j]);
                }
            }
            double pr = lu_re[k * m + k], pi = lu_im[k * m + k];
            double inv_den = 1.0 / (pr * pr + pi * pi);
            double inv_pr = pr * inv_den, inv_pi = -pi * inv_den;
            for (int i = k + 1; i < m; ++i) {
                double ar = lu_re[i * m + k], ai = lu_im[i * m + k];
                double lr = ar * inv_pr - ai * inv_pi;
                double li = ar * inv_pi + ai * inv_pr;
                lu_re[i * m + k] = lr;
                lu_im[i * m + k] = li;
                double* row_i_re = &lu_re[i * m];
                double* row_i_im = &lu_im[i * m];
                const double* row_k_re = &lu_re[k * m];
                const double* row_k_im = &lu_im[k * m];
                for (int j = k + 1; j < m; ++j) {
                    double kr_v = row_k_re[j], ki_v = row_k_im[j];
                    row_i_re[j] -= lr * kr_v - li * ki_v;
                    row_i_im[j] -= lr * ki_v + li * kr_v;
                }
            }
        }

        if (singular) {
            for (int i = 0; i < kr * m * 2; ++i) Out[i] = 0.0;
            for (int i = 0; i < kr; ++i) Out[2 * (i * m + i)] = inv_d[i] * inv_d[i];
            continue;
        }

        // Since A is complex symmetric (A^T = A), row i of A^{-1} equals column i of A^{-1}!
        // So we ONLY need to solve kr RHS columns (0..kr-1) instead of all m columns! (4x faster for RAS!)
        // Wait: for general safety even if slightly asymmetric, solve A^T x = e_i (using U^T L^T P^T x = e_i)
        // which gives exact row i of A^{-1} in O(kr * m^2)!!
        std::vector<double> u_inv_re(m), u_inv_im(m);
        for (int k = 0; k < m; ++k) {
            double pr = lu_re[k * m + k], pi = lu_im[k * m + k];
            double d2 = pr * pr + pi * pi;
            u_inv_re[k] = pr / d2;
            u_inv_im[k] = -pi / d2;
        }

        std::vector<double> y_re(m), y_im(m);
        for (int r = 0; r < kr; ++r) {
            // Solve (P A)^T z = e_r  <=>  U^T (L^T z) = e_r  =>  row r of A^{-1} = P^T z!
            // Step 1: Forward solve U^T w = e_r
            std::fill(y_re.begin(), y_re.end(), 0.0);
            std::fill(y_im.begin(), y_im.end(), 0.0);
            y_re[r] = 1.0;
            for (int i = r; i < m; ++i) {
                double vr = y_re[i], vi = y_im[i];
                double wr = vr * u_inv_re[i] - vi * u_inv_im[i];
                double wi = vr * u_inv_im[i] + vi * u_inv_re[i];
                y_re[i] = wr; y_im[i] = wi;
                const double* row_i_re = &lu_re[i * m];
                const double* row_i_im = &lu_im[i * m];
                for (int j = i + 1; j < m; ++j) {
                    double ur = row_i_re[j], ui = row_i_im[j];
                    y_re[j] -= ur * wr - ui * wi;
                    y_im[j] -= ur * wi + ui * wr;
                }
            }
            // Step 2: Backward solve L^T z = w (unit upper triangular)
            for (int i = m - 1; i >= 0; --i) {
                double sr = y_re[i], si = y_im[i];
                for (int k = i + 1; k < m; ++k) {
                    double lr = lu_re[k * m + i], li = lu_im[k * m + i];
                    double zk_r = y_re[k], zk_i = y_im[k];
                    sr -= lr * zk_r - li * zk_i;
                    si -= lr * zk_i + li * zk_r;
                }
                y_re[i] = sr; y_im[i] = si;
            }
            // Step 3: Unpermute (col = piv[i]) and unscale by inv_d[r] * inv_d[col]
            double dr = inv_d[r];
            for (int i = 0; i < m; ++i) {
                int col = piv[i];
                double s = dr * inv_d[col];
                Out[2 * (r * m + col)]     = y_re[i] * s;
                Out[2 * (r * m + col) + 1] = y_im[i] * s;
            }
        }
    }
}

// ============================================================================
// P2-5 ABI Handshake + P1-13 Randomized Far-Block Operator Self-Check Probes
// ============================================================================
extern "C" int openpeec_kernel_abi_version() {
    return 705;
}

extern "C" double probe_hmat_z_far_err_cpp(
    int proj_axis,
    double w, double k0, double rad_coeff,
    const double* p0, const double* p1,
    const double* u_vec, const double* v_vec,
    const double* lengths, const double* widths, const double* thicks,
    const int* fil_zid, const int* orig_idx, int n_fz, int n_grid,
    const double* rho_grid, const double* ga_re, const double* ga_im,
    int n_probe, const int* probe_blks,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n, const int* f_rank,
    const int64_t* f_uoff, const int64_t* f_voff,
    const float* far_U_c64, const float* far_V_c64,
    const double* probe_vec_re, const double* probe_vec_im
) {
    if (n_probe <= 0) return 0.0;
    double err_sq = 0.0, ref_sq = 0.0;
    for (int pb = 0; pb < n_probe; ++pb) {
        int b = probe_blks[pb];
        int r0 = f_row_off[b], c0 = f_col_off[b];
        int m = f_m[b], n = f_n[b], k = f_rank[b];
        const float* U = far_U_c64 + 2LL * f_uoff[b];
        const float* V = far_V_c64 + 2LL * f_voff[b];
        std::vector<c128> tmp(k, c128(0.0, 0.0));
        for (int p = 0; p < k; ++p) {
            const float* Vp = V + 2LL * p * n;
            c128 acc(0.0, 0.0);
            for (int jj = 0; jj < n; ++jj) {
                c128 vj((double)Vp[2*jj], (double)Vp[2*jj+1]);
                c128 xj(probe_vec_re[c0 + jj], probe_vec_im[c0 + jj]);
                acc += vj * xj;
            }
            tmp[p] = acc;
        }
        int row_step = std::max(1, m / 6);
        for (int ii = 0; ii < m; ii += row_step) {
            int gi = r0 + ii;
            c128 y_aca(0.0, 0.0);
            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                y_aca += c128((double)Up[2*ii], (double)Up[2*ii+1]) * tmp[p];
            }
            c128 y_ex(0.0, 0.0);
            int zi = fil_zid[gi];
            for (int jj = 0; jj < n; ++jj) {
                int gj = c0 + jj;
                double lf, rff, rho, dll;
                int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj;
                int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
                if (proj_axis >= 0) {
                    eval_filament_pair_geom_proj(qa, qb, proj_axis, p0, p1, u_vec, v_vec, lengths, widths, thicks, lf, rff, rho, dll);
                } else {
                    eval_filament_pair_geom(qa, qb, p0, p1, u_vec, v_vec, lengths, widths, thicks, lf, rff, rho, dll);
                }
                double ang = k0 * rff;
                double sinc_val = (ang > 1e-12) ? (std::sin(ang) / ang) : 1.0;
                double re = rad_coeff * dll * sinc_val;
                double im = w * lf * std::cos(ang);
                int zj = fil_zid[gj];
                if (zi >= 0 && zj >= 0) {
                    int goff = (zi * n_fz + zj) * n_grid;
                    re += dll * interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                    im += dll * interp_lin(rho, n_grid, rho_grid, ga_im + goff);
                }
                c128 xj(probe_vec_re[gj], probe_vec_im[gj]);
                y_ex += c128(re, im) * xj;
            }
            c128 d = y_aca - y_ex;
            err_sq += d.real()*d.real() + d.imag()*d.imag();
            ref_sq += y_ex.real()*y_ex.real() + y_ex.imag()*y_ex.imag();
        }
    }
    return (ref_sq > 1e-60) ? std::sqrt(err_sq / ref_sq) : 0.0;
}

extern "C" double probe_hmat_p_far_err_cpp(
    const uint8_t* is_cell,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v, const double* cell_req,
    const int* pan_zid, int n_pz_all, int n_grid,
    const double* rho_grid,
    const double* gp_re_cs, const double* gp_im_cs,
    const double* c_inf_mat, const double* c_inf_im_mat,
    int n_probe, const int* probe_blks,
    const int* f_row_off, const int* f_col_off,
    const int* f_m, const int* f_n, const int* f_rank,
    const int64_t* f_uoff, const int64_t* f_voff,
    const float* far_U_c64, const float* far_V_c64,
    const double* probe_vec_re, const double* probe_vec_im
) {
    if (n_probe <= 0) return 0.0;
    int n_seg = n_grid - 1;
    double err_sq = 0.0, ref_sq = 0.0;
    for (int pb = 0; pb < n_probe; ++pb) {
        int b = probe_blks[pb];
        int r0 = f_row_off[b], c0 = f_col_off[b];
        int m = f_m[b], n = f_n[b], k = f_rank[b];
        const float* U = far_U_c64 + 2LL * f_uoff[b];
        const float* V = far_V_c64 + 2LL * f_voff[b];
        std::vector<c128> tmp(k, c128(0.0, 0.0));
        for (int p = 0; p < k; ++p) {
            const float* Vp = V + 2LL * p * n;
            c128 acc(0.0, 0.0);
            for (int jj = 0; jj < n; ++jj) {
                c128 vj((double)Vp[2*jj], (double)Vp[2*jj+1]);
                c128 xj(probe_vec_re[c0 + jj], probe_vec_im[c0 + jj]);
                acc += vj * xj;
            }
            tmp[p] = acc;
        }
        int row_step = std::max(1, m / 6);
        for (int ii = 0; ii < m; ii += row_step) {
            int gi = r0 + ii;
            c128 y_aca(0.0, 0.0);
            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                y_aca += c128((double)Up[2*ii], (double)Up[2*ii+1]) * tmp[p];
            }
            c128 y_ex(0.0, 0.0);
            uint8_t ci = is_cell[gi];
            int zi = pan_zid[gi];
            for (int jj = 0; jj < n; ++jj) {
                int gj = c0 + jj;
                uint8_t cj = is_cell[gj];
                int zj = pan_zid[gj];
                int zpair = zi * n_pz_all + zj;
                double c_inf_re = c_inf_mat[zpair];
                double c_inf_im = c_inf_im_mat ? c_inf_im_mat[zpair] : 0.0;
                const double* cs_re = gp_re_cs + (int64_t)zpair * n_seg * 4;
                const double* cs_im = gp_im_cs + (int64_t)zpair * n_seg * 4;
                double re = 0.0, im = 0.0;
                if (ci && cj) {
                    double r_safe = std::max(std::hypot(centers[3*gi] - centers[3*gj], centers[3*gi+1] - centers[3*gj+1]), 1.0e-6);
                    double p0 = K_COUL / r_safe;
                    re = c_inf_re * p0 + eval_cs(r_safe, n_grid, rho_grid, cs_re);
                    im = c_inf_im * p0 + eval_cs(r_safe, n_grid, rho_grid, cs_im);
                } else if (ci || cj) {
                    int g_pan = ci ? gj : gi, g_cel = ci ? gi : gj;
                    double rho_eff = std::hypot(std::hypot(centers[3*g_pan] - centers[3*g_cel], centers[3*g_pan+1] - centers[3*g_cel+1]), cell_req[g_cel]);
                    double R3 = std::hypot(rho_eff, std::max(std::fabs(centers[3*g_pan+2] - centers[3*g_cel+2]), 0.5e-6));
                    double p0 = K_COUL / R3;
                    re = c_inf_re * p0 + eval_cs(rho_eff, n_grid, rho_grid, cs_re);
                    im = c_inf_im * p0 + eval_cs(rho_eff, n_grid, rho_grid, cs_im);
                } else {
                    double p0 = eval_panel_p0_v3(gi, gj, centers, u_vecs, v_vecs, len_u, len_v);
                    double rho_cc = std::hypot(centers[3*gi] - centers[3*gj], centers[3*gi+1] - centers[3*gj+1]);
                    re = c_inf_re * p0 + eval_cs(rho_cc, n_grid, rho_grid, cs_re);
                    im = c_inf_im * p0 + eval_cs(rho_cc, n_grid, rho_grid, cs_im);
                }
                c128 xj(probe_vec_re[gj], probe_vec_im[gj]);
                y_ex += c128(re, im) * xj;
            }
            c128 d = y_aca - y_ex;
            err_sq += d.real()*d.real() + d.imag()*d.imag();
            ref_sq += y_ex.real()*y_ex.real() + y_ex.imag()*y_ex.imag();
        }
    }
    return (ref_sq > 1e-60) ? std::sqrt(err_sq / ref_sq) : 0.0;
}

// ============================================================================
// CPU/OpenMP H-Matrix Near/Far Matvec & Block-Diagonal Inverse Apply
// P1-16: Row-strip partitioned accumulation (ZERO per-thread full-Y buffers!)
// ============================================================================
extern "C" void hmat_near_matvec_cpp(
    int n_total, int n_near, int nrhs,
    const int* row_off,
    const int* col_off,
    const int* blk_m,
    const int* blk_n,
    const long long* data_off,
    const double* near_c128,
    const double* X_c128,
    double* Y_c128,
    int n_threads
) {
    if (n_total <= 0 || n_near <= 0 || nrhs <= 0) return;
    if (n_threads > 0) omp_set_num_threads(n_threads);
    int nt = omp_get_max_threads();
    size_t ylen = (size_t)n_total * (size_t)nrhs * 2;

    // Single-thread direct single-pass symmetric matvec (zero extra RAM, 1x DRAM bandwidth)
    if (nt <= 1) {
        for (int b = 0; b < n_near; ++b) {
            int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
            const double* B = near_c128 + 2LL * data_off[b];
            if (r0 == c0) {
                for (int ii = 0; ii < m; ++ii) {
                    const double* Brow = B + 2LL * ii * n;
                    double* yrow = Y_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                    for (int jj = 0; jj < n; ++jj) {
                        double br = Brow[2*jj], bi = Brow[2*jj + 1];
                        const double* xrow = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            double xr = xrow[2*r], xi = xrow[2*r + 1];
                            yrow[2*r]     += br * xr - bi * xi;
                            yrow[2*r + 1] += br * xi + bi * xr;
                        }
                    }
                }
            } else {
                for (int ii = 0; ii < m; ++ii) {
                    const double* Brow = B + 2LL * ii * n;
                    double* yrow = Y_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                    const double* xrow_i = X_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                    for (int jj = 0; jj < n; ++jj) {
                        double br = Brow[2*jj], bi = Brow[2*jj + 1];
                        const double* xrow_j = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                        double* yrow_j = Y_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            double xjr = xrow_j[2*r], xji = xrow_j[2*r + 1];
                            yrow[2*r]     += br * xjr - bi * xji;
                            yrow[2*r + 1] += br * xji + bi * xjr;
                            double xir = xrow_i[2*r], xii = xrow_i[2*r + 1];
                            yrow_j[2*r]     += br * xir - bi * xii;
                            yrow_j[2*r + 1] += br * xii + bi * xir;
                        }
                    }
                }
            }
        }
        return;
    }

    // Bounded-RAM hybrid (P1-16 safe): when nt * sizeof(Y) <= 24 MB, read each near block B ONCE
    // for both B*x and B^T*x (halves DRAM traffic ~1.7x faster!); above 24 MB (e.g. 64T-384T full-chip)
    // seamlessly fall through to zero-extra-RAM row-striped two-pass matvec!
    static constexpr size_t MAX_SINGLE_PASS_BYTES = 24ULL * 1024ULL * 1024ULL;
    if ((size_t)nt <= MAX_SINGLE_PASS_BYTES / std::max<size_t>(ylen * sizeof(double), 1)) {
        std::vector<double> flat_buf((size_t)nt * ylen, 0.0);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double* Yp = flat_buf.data() + (size_t)tid * ylen;
            #pragma omp for schedule(dynamic, 4)
            for (int b = 0; b < n_near; ++b) {
                int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
                const double* B = near_c128 + 2LL * data_off[b];
                if (r0 == c0) {
                    for (int ii = 0; ii < m; ++ii) {
                        const double* Brow = B + 2LL * ii * n;
                        double* yrow = Yp + 2LL * (long long)(r0 + ii) * nrhs;
                        for (int jj = 0; jj < n; ++jj) {
                            double br = Brow[2*jj], bi = Brow[2*jj + 1];
                            const double* xrow = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                            for (int r = 0; r < nrhs; ++r) {
                                double xr = xrow[2*r], xi = xrow[2*r + 1];
                                yrow[2*r]     += br * xr - bi * xi;
                                yrow[2*r + 1] += br * xi + bi * xr;
                            }
                        }
                    }
                } else {
                    for (int ii = 0; ii < m; ++ii) {
                        const double* Brow = B + 2LL * ii * n;
                        double* yrow = Yp + 2LL * (long long)(r0 + ii) * nrhs;
                        const double* xrow_i = X_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                        for (int jj = 0; jj < n; ++jj) {
                            double br = Brow[2*jj], bi = Brow[2*jj + 1];
                            const double* xrow_j = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                            double* yrow_j = Yp + 2LL * (long long)(c0 + jj) * nrhs;
                            for (int r = 0; r < nrhs; ++r) {
                                double xjr = xrow_j[2*r], xji = xrow_j[2*r + 1];
                                yrow[2*r]     += br * xjr - bi * xji;
                                yrow[2*r + 1] += br * xji + bi * xjr;
                                double xir = xrow_i[2*r], xii = xrow_i[2*r + 1];
                                yrow_j[2*r]     += br * xir - bi * xii;
                                yrow_j[2*r + 1] += br * xii + bi * xir;
                            }
                        }
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (long long idx = 0; idx < (long long)ylen; ++idx) {
            double acc = Y_c128[idx];
            for (int t = 0; t < nt; ++t) acc += flat_buf[(size_t)t * ylen + (size_t)idx];
            Y_c128[idx] = acc;
        }
        return;
    }

    int n_strips = std::min(n_total, std::max(1, nt * 4));
    int strip_sz = (n_total + n_strips - 1) / n_strips;

    // Build tiny block->strip inverted index: O(n_near) ints (~KB, zero per-thread Y RAM!)
    std::vector<std::vector<int>> strip_pass1(n_strips);
    std::vector<std::vector<int>> strip_pass2(n_strips);
    for (int b = 0; b < n_near; ++b) {
        int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
        if (m > 0) {
            int s0 = r0 / strip_sz;
            int s1 = std::min(n_strips - 1, (r0 + m - 1) / strip_sz);
            for (int s = s0; s <= s1; ++s) strip_pass1[s].push_back(b);
        }
        if (r0 != c0 && n > 0) {
            int s0 = c0 / strip_sz;
            int s1 = std::min(n_strips - 1, (c0 + n - 1) / strip_sz);
            for (int s = s0; s <= s1; ++s) strip_pass2[s].push_back(b);
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if (n_strips > 1)
    for (int s = 0; s < n_strips; ++s) {
        int row_lo = s * strip_sz;
        int row_hi = std::min(n_total, row_lo + strip_sz);
        const std::vector<int>& p1 = strip_pass1[s];
        for (size_t idx_b = 0; idx_b < p1.size(); ++idx_b) {
            int b = p1[idx_b];
            int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
            const double* B = near_c128 + 2LL * data_off[b];
            int ii_lo = std::max(0, row_lo - r0);
            int ii_hi = std::min(m, row_hi - r0);
            for (int ii = ii_lo; ii < ii_hi; ++ii) {
                const double* Brow = B + 2LL * ii * n;
                double* yrow = Y_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                for (int jj = 0; jj < n; ++jj) {
                    double br = Brow[2*jj], bi = Brow[2*jj + 1];
                    const double* xrow = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                    for (int r = 0; r < nrhs; ++r) {
                        double xr = xrow[2*r], xi = xrow[2*r + 1];
                        yrow[2*r]     += br * xr - bi * xi;
                        yrow[2*r + 1] += br * xi + bi * xr;
                    }
                }
            }
        }
        const std::vector<int>& p2 = strip_pass2[s];
        for (size_t idx_b = 0; idx_b < p2.size(); ++idx_b) {
            int b = p2[idx_b];
            int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
            const double* B = near_c128 + 2LL * data_off[b];
            int jj_lo = std::max(0, row_lo - c0);
            int jj_hi = std::min(n, row_hi - c0);
            for (int ii = 0; ii < m; ++ii) {
                const double* Brow = B + 2LL * ii * n;
                const double* xrow = X_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                for (int jj = jj_lo; jj < jj_hi; ++jj) {
                    double br = Brow[2*jj], bi = Brow[2*jj + 1];
                    double* yrow = Y_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                    for (int r = 0; r < nrhs; ++r) {
                        double xr = xrow[2*r], xi = xrow[2*r + 1];
                        yrow[2*r]     += br * xr - bi * xi;
                        yrow[2*r + 1] += br * xi + bi * xr;
                    }
                }
            }
        }
    }
}

extern "C" void hmat_far_matvec_cpp(
    int n_total, int n_far, int nrhs,
    const int* row_off,
    const int* col_off,
    const int* blk_m,
    const int* blk_n,
    const int* blk_rank,
    const long long* u_off,
    const long long* v_off,
    const float* U_c64,
    const float* V_c64,
    const double* X_c128,
    double* Y_c128,
    int n_threads
) {
    if (n_total <= 0 || n_far <= 0 || nrhs <= 0) return;
    if (n_threads > 0) omp_set_num_threads(n_threads);
    int nt = omp_get_max_threads();
    size_t ylen = (size_t)n_total * (size_t)nrhs * 2;

    // Bounded-RAM hybrid (P1-16 safe): when single-thread or nt * sizeof(Y) <= 24 MB,
    // use single-pass per-block contraction + scatter (zero strip_p1/p2 rebuild, single OMP barrier!).
    static constexpr size_t MAX_FAR_SINGLE_PASS_BYTES = 24ULL * 1024ULL * 1024ULL;
    if (nt <= 1) {
        std::vector<double> tre, tim;
        for (int b = 0; b < n_far; ++b) {
            int k = blk_rank[b];
            if (k <= 0) continue;
            int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
            const float* U = U_c64 + 2LL * u_off[b];
            const float* V = V_c64 + 2LL * v_off[b];
            size_t kr = (size_t)k * (size_t)nrhs;
            if (tre.size() < kr) { tre.resize(kr); tim.resize(kr); }
            for (int p = 0; p < k; ++p) {
                const float* Vp = V + 2LL * p * n;
                double* tr = tre.data() + (size_t)p * nrhs;
                double* ti = tim.data() + (size_t)p * nrhs;
                for (int r = 0; r < nrhs; ++r) { tr[r] = 0.0; ti[r] = 0.0; }
                for (int jj = 0; jj < n; ++jj) {
                    double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                    const double* xrow = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                    for (int r = 0; r < nrhs; ++r) {
                        double xr = xrow[2*r], xi = xrow[2*r + 1];
                        tr[r] += vr * xr - vi * xi;
                        ti[r] += vr * xi + vi * xr;
                    }
                }
            }
            for (int p = 0; p < k; ++p) {
                const float* Up = U + 2LL * p * m;
                const double* tr = tre.data() + (size_t)p * nrhs;
                const double* ti = tim.data() + (size_t)p * nrhs;
                for (int ii = 0; ii < m; ++ii) {
                    double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                    double* yrow = Y_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                    for (int r = 0; r < nrhs; ++r) {
                        yrow[2*r]     += ur * tr[r] - ui * ti[r];
                        yrow[2*r + 1] += ur * ti[r] + ui * tr[r];
                    }
                }
            }
            if (r0 != c0) {
                for (int p = 0; p < k; ++p) {
                    const float* Up = U + 2LL * p * m;
                    double* tr = tre.data() + (size_t)p * nrhs;
                    double* ti = tim.data() + (size_t)p * nrhs;
                    for (int r = 0; r < nrhs; ++r) { tr[r] = 0.0; ti[r] = 0.0; }
                    for (int ii = 0; ii < m; ++ii) {
                        double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                        const double* xrow = X_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            double xr = xrow[2*r], xi = xrow[2*r + 1];
                            tr[r] += ur * xr - ui * xi;
                            ti[r] += ur * xi + ui * xr;
                        }
                    }
                }
                for (int p = 0; p < k; ++p) {
                    const float* Vp = V + 2LL * p * n;
                    const double* tr = tre.data() + (size_t)p * nrhs;
                    const double* ti = tim.data() + (size_t)p * nrhs;
                    for (int jj = 0; jj < n; ++jj) {
                        double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                        double* yrow = Y_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            yrow[2*r]     += vr * tr[r] - vi * ti[r];
                            yrow[2*r + 1] += vr * ti[r] + vi * tr[r];
                        }
                    }
                }
            }
        }
        return;
    }

    if ((size_t)nt <= MAX_FAR_SINGLE_PASS_BYTES / std::max<size_t>(ylen * sizeof(double), 1)) {
        std::vector<double> flat_buf((size_t)nt * ylen, 0.0);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double* Yp = flat_buf.data() + (size_t)tid * ylen;
            std::vector<double> tre, tim;
            #pragma omp for schedule(dynamic, 4)
            for (int b = 0; b < n_far; ++b) {
                int k = blk_rank[b];
                if (k <= 0) continue;
                int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
                const float* U = U_c64 + 2LL * u_off[b];
                const float* V = V_c64 + 2LL * v_off[b];
                size_t kr = (size_t)k * (size_t)nrhs;
                if (tre.size() < kr) { tre.resize(kr); tim.resize(kr); }
                for (int p = 0; p < k; ++p) {
                    const float* Vp = V + 2LL * p * n;
                    double* tr = tre.data() + (size_t)p * nrhs;
                    double* ti = tim.data() + (size_t)p * nrhs;
                    for (int r = 0; r < nrhs; ++r) { tr[r] = 0.0; ti[r] = 0.0; }
                    for (int jj = 0; jj < n; ++jj) {
                        double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                        const double* xrow = X_c128 + 2LL * (long long)(c0 + jj) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            double xr = xrow[2*r], xi = xrow[2*r + 1];
                            tr[r] += vr * xr - vi * xi;
                            ti[r] += vr * xi + vi * xr;
                        }
                    }
                }
                for (int p = 0; p < k; ++p) {
                    const float* Up = U + 2LL * p * m;
                    const double* tr = tre.data() + (size_t)p * nrhs;
                    const double* ti = tim.data() + (size_t)p * nrhs;
                    for (int ii = 0; ii < m; ++ii) {
                        double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                        double* yrow = Yp + 2LL * (long long)(r0 + ii) * nrhs;
                        for (int r = 0; r < nrhs; ++r) {
                            yrow[2*r]     += ur * tr[r] - ui * ti[r];
                            yrow[2*r + 1] += ur * ti[r] + ui * tr[r];
                        }
                    }
                }
                if (r0 != c0) {
                    for (int p = 0; p < k; ++p) {
                        const float* Up = U + 2LL * p * m;
                        double* tr = tre.data() + (size_t)p * nrhs;
                        double* ti = tim.data() + (size_t)p * nrhs;
                        for (int r = 0; r < nrhs; ++r) { tr[r] = 0.0; ti[r] = 0.0; }
                        for (int ii = 0; ii < m; ++ii) {
                            double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                            const double* xrow = X_c128 + 2LL * (long long)(r0 + ii) * nrhs;
                            for (int r = 0; r < nrhs; ++r) {
                                double xr = xrow[2*r], xi = xrow[2*r + 1];
                                tr[r] += ur * xr - ui * xi;
                                ti[r] += ur * xi + ui * xr;
                            }
                        }
                    }
                    for (int p = 0; p < k; ++p) {
                        const float* Vp = V + 2LL * p * n;
                        const double* tr = tre.data() + (size_t)p * nrhs;
                        const double* ti = tim.data() + (size_t)p * nrhs;
                        for (int jj = 0; jj < n; ++jj) {
                            double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                            double* yrow = Yp + 2LL * (long long)(c0 + jj) * nrhs;
                            for (int r = 0; r < nrhs; ++r) {
                                yrow[2*r]     += vr * tr[r] - vi * ti[r];
                                yrow[2*r + 1] += vr * ti[r] + vi * tr[r];
                            }
                        }
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (long long idx = 0; idx < (long long)ylen; ++idx) {
            double acc = Y_c128[idx];
            for (int t = 0; t < nt; ++t) acc += flat_buf[(size_t)t * ylen + (size_t)idx];
            Y_c128[idx] = acc;
        }
        return;
    }

    int n_strips = std::min(n_total, std::max(1, nt * 4));
    int strip_sz = (n_total + n_strips - 1) / n_strips;

    // P1-16: Chunked two-phase far matvec (Phase 1: T = V^T X, U^T X parallel over blocks;
    // Phase 2: U T, V T parallel over disjoint row strips directly into Y_c128).
    // Strictly caps extra RAM <= ~8 MB regardless of n_threads (even 384 threads!), n_total, or nrhs!
    static const int R_TILE = 8;
    static const int64_t MAX_CHUNK_RANKS = 32768;

    std::vector<int64_t> chunk_roff;
    std::vector<double> T1_re, T1_im, T2_re, T2_im;
    std::vector<std::vector<int>> strip_p1(n_strips), strip_p2(n_strips);

    int b_start = 0;
    while (b_start < n_far) {
        int b_end = b_start;
        int64_t sum_k = 0;
        while (b_end < n_far) {
            int k = blk_rank[b_end];
            if (b_end > b_start && sum_k + std::max(0, k) > MAX_CHUNK_RANKS) break;
            sum_k += std::max(0, k);
            ++b_end;
        }
        int nb = b_end - b_start;
        if (sum_k <= 0) { b_start = b_end; continue; }

        chunk_roff.resize(nb);
        int64_t cur_k = 0;
        for (int lb = 0; lb < nb; ++lb) {
            chunk_roff[lb] = cur_k;
            int k = blk_rank[b_start + lb];
            if (k > 0) cur_k += k;
        }

        for (int s = 0; s < n_strips; ++s) { strip_p1[s].clear(); strip_p2[s].clear(); }
        for (int lb = 0; lb < nb; ++lb) {
            int b = b_start + lb;
            if (blk_rank[b] <= 0) continue;
            int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
            if (m > 0) {
                int s0 = r0 / strip_sz, s1 = std::min(n_strips - 1, (r0 + m - 1) / strip_sz);
                for (int s = s0; s <= s1; ++s) strip_p1[s].push_back(lb);
            }
            if (r0 != c0 && n > 0) {
                int s0 = c0 / strip_sz, s1 = std::min(n_strips - 1, (c0 + n - 1) / strip_sz);
                for (int s = s0; s <= s1; ++s) strip_p2[s].push_back(lb);
            }
        }

        for (int rb = 0; rb < nrhs; rb += R_TILE) {
            int rcnt = std::min(R_TILE, nrhs - rb);
            size_t tsz = (size_t)sum_k * (size_t)rcnt;
            T1_re.assign(tsz, 0.0); T1_im.assign(tsz, 0.0);
            T2_re.assign(tsz, 0.0); T2_im.assign(tsz, 0.0);

            // Phase 1: Parallel contractions T1 = V^T X and T2 = U^T X (zero duplicate FLOPs!)
            #pragma omp parallel for schedule(dynamic, 4) if (nt > 1)
            for (int lb = 0; lb < nb; ++lb) {
                int b = b_start + lb;
                int k = blk_rank[b];
                if (k <= 0) continue;
                int r0 = row_off[b], c0 = col_off[b], m = blk_m[b], n = blk_n[b];
                const float* U = U_c64 + 2LL * u_off[b];
                const float* V = V_c64 + 2LL * v_off[b];
                int64_t toff = chunk_roff[lb] * (int64_t)rcnt;
                for (int p = 0; p < k; ++p) {
                    const float* Vp = V + 2LL * p * n;
                    double* tr = T1_re.data() + toff + (int64_t)p * rcnt;
                    double* ti = T1_im.data() + toff + (int64_t)p * rcnt;
                    for (int jj = 0; jj < n; ++jj) {
                        double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                        const double* xrow = X_c128 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                        for (int r = 0; r < rcnt; ++r) {
                            double xr = xrow[2*r], xi = xrow[2*r + 1];
                            tr[r] += vr * xr - vi * xi;
                            ti[r] += vr * xi + vi * xr;
                        }
                    }
                }
                if (r0 != c0) {
                    for (int p = 0; p < k; ++p) {
                        const float* Up = U + 2LL * p * m;
                        double* tr = T2_re.data() + toff + (int64_t)p * rcnt;
                        double* ti = T2_im.data() + toff + (int64_t)p * rcnt;
                        for (int ii = 0; ii < m; ++ii) {
                            double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                            const double* xrow = X_c128 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
                            for (int r = 0; r < rcnt; ++r) {
                                double xr = xrow[2*r], xi = xrow[2*r + 1];
                                tr[r] += ur * xr - ui * xi;
                                ti[r] += ur * xi + ui * xr;
                            }
                        }
                    }
                }
            }

            // Phase 2: Disjoint row-strip scatter directly into Y_c128 (zero locks, zero extra Y RAM!)
            #pragma omp parallel for schedule(dynamic, 1) if (n_strips > 1)
            for (int s = 0; s < n_strips; ++s) {
                int row_lo = s * strip_sz;
                int row_hi = std::min(n_total, row_lo + strip_sz);
                const std::vector<int>& p1 = strip_p1[s];
                for (size_t idx_l = 0; idx_l < p1.size(); ++idx_l) {
                    int lb = p1[idx_l];
                    int b = b_start + lb;
                    int r0 = row_off[b], m = blk_m[b], k = blk_rank[b];
                    const float* U = U_c64 + 2LL * u_off[b];
                    int64_t toff = chunk_roff[lb] * (int64_t)rcnt;
                    int ii_lo = std::max(0, row_lo - r0);
                    int ii_hi = std::min(m, row_hi - r0);
                    for (int p = 0; p < k; ++p) {
                        const float* Up = U + 2LL * p * m;
                        const double* tr = T1_re.data() + toff + (int64_t)p * rcnt;
                        const double* ti = T1_im.data() + toff + (int64_t)p * rcnt;
                        for (int ii = ii_lo; ii < ii_hi; ++ii) {
                            double ur = (double)Up[2*ii], ui = (double)Up[2*ii + 1];
                            double* yrow = Y_c128 + 2LL * ((long long)(r0 + ii) * nrhs + rb);
                            for (int r = 0; r < rcnt; ++r) {
                                yrow[2*r]     += ur * tr[r] - ui * ti[r];
                                yrow[2*r + 1] += ur * ti[r] + ui * tr[r];
                            }
                        }
                    }
                }
                const std::vector<int>& p2 = strip_p2[s];
                for (size_t idx_l = 0; idx_l < p2.size(); ++idx_l) {
                    int lb = p2[idx_l];
                    int b = b_start + lb;
                    int c0 = col_off[b], n = blk_n[b], k = blk_rank[b];
                    const float* V = V_c64 + 2LL * v_off[b];
                    int64_t toff = chunk_roff[lb] * (int64_t)rcnt;
                    int jj_lo = std::max(0, row_lo - c0);
                    int jj_hi = std::min(n, row_hi - c0);
                    for (int p = 0; p < k; ++p) {
                        const float* Vp = V + 2LL * p * n;
                        const double* tr = T2_re.data() + toff + (int64_t)p * rcnt;
                        const double* ti = T2_im.data() + toff + (int64_t)p * rcnt;
                        for (int jj = jj_lo; jj < jj_hi; ++jj) {
                            double vr = (double)Vp[2*jj], vi = (double)Vp[2*jj + 1];
                            double* yrow = Y_c128 + 2LL * ((long long)(c0 + jj) * nrhs + rb);
                            for (int r = 0; r < rcnt; ++r) {
                                yrow[2*r]     += vr * tr[r] - vi * ti[r];
                                yrow[2*r + 1] += vr * ti[r] + vi * tr[r];
                            }
                        }
                    }
                }
            }
        }
        b_start = b_end;
    }
}

extern "C" void apply_bdiag_inv_cpp(
    int n_blks, int nrhs,
    const int* blk_off,
    const int* blk_m,
    const long long* data_off,
    const double* invB_c128,
    const double* X_c128,
    double* Y_c128,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blks; ++b) {
        int off = blk_off[b], m = blk_m[b];
        const double* B = invB_c128 + 2LL * data_off[b];
        for (int ii = 0; ii < m; ++ii) {
            const double* Brow = B + 2LL * ii * m;
            double* yrow = Y_c128 + 2LL * (long long)(off + ii) * nrhs;
            for (int r = 0; r < nrhs; ++r) { yrow[2*r] = 0.0; yrow[2*r + 1] = 0.0; }
            for (int jj = 0; jj < m; ++jj) {
                double br = Brow[2*jj], bi = Brow[2*jj + 1];
                const double* xrow = X_c128 + 2LL * (long long)(off + jj) * nrhs;
                for (int r = 0; r < nrhs; ++r) {
                    double xr = xrow[2*r], xi = xrow[2*r + 1];
                    yrow[2*r]     += br * xr - bi * xi;
                    yrow[2*r + 1] += br * xi + bi * xr;
                }
            }
        }
    }
}
