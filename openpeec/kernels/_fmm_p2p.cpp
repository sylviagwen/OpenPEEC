/*
 * OpenPEEC 2.5D ML-bbFMM Exact Near-Field (P2P) C++17 + OpenMP Core
 *
 * Supports:
 *   1. Upper-triangular symmetric P2P blocks for Filament Impedance Z
 *      - Exact Hoer-Love static near-field geometry cache (O(N))
 *      - Per-frequency FP64 assembly with exact Bochner-PSD radiation damping
 *        (matching V6.0 Dense bit-for-bit) or H-ACA legacy damping
 *   2. Upper-triangular symmetric P2P blocks for Panel Potential P / P_aug
 *      - Exact V3 Wilton P0_unit static cache (O(N)) + fullchip MOM cell monopoles
 *      - Per-frequency FP64 assembly with exact Ghosh self/coaxial & 2x2x3x3 near quadrature
 */
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>

static constexpr double INV_4PI_MU0 = 1.0e-7;
static constexpr double EPS0_VAL    = 8.8541878128e-12;
static constexpr double M_PI_VAL    = 3.14159265358979323846;
static constexpr double K_COUL      = 1.0 / (4.0 * M_PI_VAL * EPS0_VAL);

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
        out_R = 0.0;
        out_rho = 0.0;
        if (li <= 1e-8) {
            out_L = 0.0;
            out_dot = 0.0;
            return;
        }
        out_L = hl_mutual_scalar(
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li,
            -0.5*wi, 0.5*wi, -0.5*ti, 0.5*ti, 0.0, li
        );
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

    if (li <= 1e-8 || lj <= 1e-8 || std::fabs(dot_u) < 1e-12) {
        out_L = 0.0;
        if (li <= 1e-8 || lj <= 1e-8) out_dot = 0.0;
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

extern "C" {

int openpeec_kernel_abi_version() {
    return 705;
}

void fmm_precompute_z_p2p_static_proj(
    int proj_axis,
    int n_blocks,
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
    for (int b = 0; b < n_blocks; ++b) {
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
                int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj;
                int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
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

void fmm_assemble_z_p2p_freq_proj(
    int proj_axis,
    double w, double k0, double rad_coeff, int bochner_rad,
    const double* r_eff, const double* x_eff, const double* lengths, const double* u_vec,
    const int* fil_zid, int n_fz, int n_grid,
    const double* rho_grid,
    const double* ga_re, const double* ga_im,
    int n_blocks,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_L, const double* near_R, const double* near_rho, const double* near_dot,
    double* out_near_c128,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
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
                double s_ang = std::sin(ang);
                double c_ang = std::cos(ang);
                double re, im;
                if (bochner_rad) {
                    double sinc_val = (ang > 1e-12) ? (s_ang / ang) : 1.0;
                    re = rad_coeff * dll * sinc_val;
                    im = w * lf * c_ang;
                    if (gi == gj) {
                        re += wt_ii * r_eff[gi];
                        if (x_eff && im > 0.0) {
                            double x_add = wt_ii * x_eff[gi];
                            if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                            im += x_add;
                        }
                    }
                } else {
                    re = w * lf * s_ang;
                    im = w * lf * c_ang;
                    if (gi == gj) {
                        double li = lengths[gi];
                        re += wt_ii * (r_eff[gi] + rad_coeff * li * li);
                        if (x_eff && im > 0.0) {
                            double x_add = wt_ii * x_eff[gi];
                            if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                            im += x_add;
                        }
                    }
                }
                if (zi >= 0 && zj >= 0 && dll != 0.0) {
                    int goff = (zi * n_fz + zj) * n_grid;
                    double rho = near_rho[idx];
                    re += dll * interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                    im += dll * interp_lin(rho, n_grid, rho_grid, ga_im + goff);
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
}

void fmm_precompute_z_p2p_static(
    int n_blocks,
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
    for (int b = 0; b < n_blocks; ++b) {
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
                int qa = (orig_idx[gi] <= orig_idx[gj]) ? gi : gj;
                int qb = (orig_idx[gi] <= orig_idx[gj]) ? gj : gi;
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

void fmm_assemble_z_p2p_freq(
    double w, double k0, double rad_coeff, int bochner_rad,
    const double* r_eff, const double* x_eff, const double* lengths,
    const int* fil_zid, int n_fz, int n_grid,
    const double* rho_grid,
    const double* ga_re, const double* ga_im,
    int n_blocks,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_L, const double* near_R, const double* near_rho, const double* near_dot,
    double* out_near_c128,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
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
                double s_ang = std::sin(ang);
                double c_ang = std::cos(ang);
                double re, im;
                if (bochner_rad) {
                    double sinc_val = (ang > 1e-12) ? (s_ang / ang) : 1.0;
                    re = rad_coeff * dll * sinc_val;
                    im = w * lf * c_ang;
                    if (gi == gj) {
                        re += r_eff[gi];
                        if (x_eff && im > 0.0) {
                            double x_add = x_eff[gi];
                            if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                            im += x_add;
                        }
                    }
                } else {
                    re = w * lf * s_ang;
                    im = w * lf * c_ang;
                    if (gi == gj) {
                        double li = lengths[gi];
                        re += r_eff[gi] + rad_coeff * li * li;
                        if (x_eff && im > 0.0) {
                            double x_add = x_eff[gi];
                            if (im + x_add < 0.25 * im) x_add = -0.75 * im;
                            im += x_add;
                        }
                    }
                }
                if (zi >= 0 && zj >= 0 && dll != 0.0) {
                    int goff = (zi * n_fz + zj) * n_grid;
                    double rho = near_rho[idx];
                    re += dll * interp_lin(rho, n_grid, rho_grid, ga_re + goff);
                    im += dll * interp_lin(rho, n_grid, rho_grid, ga_im + goff);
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
}

void fmm_precompute_p_p2p_static(
    int n_blocks,
    const int* row_off, const int* col_off,
    const int* blk_m,   const int* blk_n,
    const int64_t* data_off,
    const uint8_t* is_cell,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v,
    const double* cell_req,
    double* out_P0,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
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
                    if (gi == gj) val = 0.0;
                    else {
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

void fmm_assemble_p_p2p_freq(
    const uint8_t* is_cell,
    const double* centers, const double* u_vecs, const double* v_vecs,
    const double* len_u, const double* len_v,
    const double* cell_req,
    const double* cell_pself_re, const double* cell_pself_im,
    const int* pan_zid, const int* orig_idx, int n_pz_all, int n_grid,
    const double* rho_grid,
    const double* gp_re, const double* gp_im,
    const double* gp_re_cs, const double* gp_im_cs,
    const double* c_inf_mat,
    const double* c_inf_im_mat,
    int use_cubic_spline,
    int n_blocks,
    const int* n_row_off, const int* n_col_off,
    const int* n_m, const int* n_n, const int64_t* n_data_off,
    const double* near_P0,
    double* out_near_c128,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    int n_seg = n_grid - 1;
    static constexpr double x2[2] = {-0.28867513459481287, 0.28867513459481287};
    static constexpr double x3[3] = {-0.3872983346207417, 0.0, 0.3872983346207417};
    static constexpr double w3[3] = {0.2777777777777778, 0.4444444444444444, 0.2777777777777778};

    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < n_blocks; ++b) {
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
                double c_inf = c_inf_mat[zpair];
                double c_inf_im = c_inf_im_mat ? c_inf_im_mat[zpair] : 0.0;
                const double* tab_re = gp_re + (int64_t)zpair * n_grid;
                const double* tab_im = gp_im + (int64_t)zpair * n_grid;
                const double* cs_re  = gp_re_cs ? (gp_re_cs + (int64_t)zpair * n_seg * 4) : nullptr;
                const double* cs_im  = gp_im_cs ? (gp_im_cs + (int64_t)zpair * n_seg * 4) : nullptr;

                double re = 0.0, im = 0.0;
                if (ci && cj) {
                    if (gi == gj) {
                        re = cell_pself_re[gi];
                        im = cell_pself_im[gi];
                    } else {
                        double dx = centers[3*gi] - centers[3*gj];
                        double dy = centers[3*gi+1] - centers[3*gj+1];
                        double r_safe = std::max(std::hypot(dx, dy), 1.0e-6);
                        double gr = (use_cubic_spline && cs_re) ? eval_cs(r_safe, n_grid, rho_grid, cs_re) : interp_lin(r_safe, n_grid, rho_grid, tab_re);
                        double gi_v = (use_cubic_spline && cs_im) ? eval_cs(r_safe, n_grid, rho_grid, cs_im) : interp_lin(r_safe, n_grid, rho_grid, tab_im);
                        re = c_inf * near_P0[idx] + gr;
                        im = c_inf_im * near_P0[idx] + gi_v;
                    }
                } else if (ci || cj) {
                    int g_pan = ci ? gj : gi;
                    int g_cel = ci ? gi : gj;
                    double dx = centers[3*g_pan] - centers[3*g_cel];
                    double dy = centers[3*g_pan+1] - centers[3*g_cel+1];
                    double rho_eff = std::hypot(std::hypot(dx, dy), cell_req[g_cel]);
                    double gr = (use_cubic_spline && cs_re) ? eval_cs(rho_eff, n_grid, rho_grid, cs_re) : interp_lin(rho_eff, n_grid, rho_grid, tab_re);
                    double gi_v = (use_cubic_spline && cs_im) ? eval_cs(rho_eff, n_grid, rho_grid, cs_im) : interp_lin(rho_eff, n_grid, rho_grid, tab_im);
                    re = c_inf * near_P0[idx] + gr;
                    im = c_inf_im * near_P0[idx] + gi_v;
                } else {
                    // Exact v6.32-uhf parity with _haca_core.cpp / solver_dense.py:
                    // 64-pt cubic Ghosh (horiz self/coaxial), 32-pt triangular 1D (vert sidewall self!),
                    // and 6x7 / 4x5 / 2x3 Gauss-Legendre near-panel quadrature.
                    double cix = centers[3*gi], ciy = centers[3*gi+1], ciz = centers[3*gi+2];
                    double cjx = centers[3*gj], cjy = centers[3*gj+1], cjz = centers[3*gj+2];
                    double uix = u_vecs[3*gi], uiy = u_vecs[3*gi+1], uiz = u_vecs[3*gi+2];
                    double vix = v_vecs[3*gi], viy = v_vecs[3*gi+1], viz = v_vecs[3*gi+2];
                    double ujx = u_vecs[3*gj], ujy = u_vecs[3*gj+1], ujz = u_vecs[3*gj+2];
                    double vjx = v_vecs[3*gj], vjy = v_vecs[3*gj+1], vjz = v_vecs[3*gj+2];
                    double lui = len_u[gi], lvi = len_v[gi];
                    double luj = len_u[gj], lvj = len_v[gj];
                    double rho_cc = std::hypot(cix - cjx, ciy - cjy);
                    bool both_horiz = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6
                                    && std::fabs(ujz) < 1e-6 && std::fabs(vjz) < 1e-6);
                    bool coaxial = (gi != gj) && both_horiz && (rho_cc < 1e-9)
                        && ((std::fabs(uix*ujx + uiy*ujy) > 0.9999 && std::fabs(lui - luj) < 1e-9 && std::fabs(lvi - lvj) < 1e-9)
                         || (std::fabs(uix*vjx + uiy*vjy) > 0.9999 && std::fabs(lui - lvj) < 1e-9 && std::fabs(lvi - luj) < 1e-9));

                    auto eval_im = [&](double r) -> double {
                        return (use_cubic_spline && cs_im) ? eval_cs(r, n_grid, rho_grid, cs_im) : interp_lin(r, n_grid, rho_grid, tab_im);
                    };
                    auto eval_re_far = [&](double r) -> double {
                        return (use_cubic_spline && cs_re) ? eval_cs(r, n_grid, rho_grid, cs_re) : interp_lin(r, n_grid, rho_grid, tab_re);
                    };

                    double dgp_re = 0.0, dgp_im = 0.0;
                    if (gi == gj || coaxial) {
                        bool is_horiz = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6);
                        if (is_horiz) {
                            double a = std::min(lui, lvi), bb = std::max(lui, lvi);
                            double rmax = std::sqrt(a * a + bb * bb);
                            const int NQ = 64;
                            double dt = 1.0 / NQ;
                            double wsum = 0.0, rsum = 0.0, isum = 0.0;
                            for (int k = 0; k < NQ; ++k) {
                                double t = (k + 0.5) * dt;
                                double rho = rmax * t * t * t;
                                double wt = ghosh_pdf(rho, a, bb) * (3.0 * rmax * t * t * dt);
                                wsum += wt;
                                rsum += wt * interp_lin(rho, n_grid, rho_grid, tab_re);
                                isum += wt * eval_im(rho);
                            }
                            double invw = 1.0 / std::max(wsum, 1e-30);
                            dgp_re = rsum * invw;
                            dgp_im = isum * invw;
                        } else {
                            double lh = std::max(lui * std::hypot(uix, uiy), lvi * std::hypot(vix, viy));
                            if (lh < 1e-12) {
                                dgp_re = tab_re[0];
                                dgp_im = eval_im(0.0);
                            } else {
                                const int NQ = 32;
                                double dt = 1.0 / NQ;
                                double wsum = 0.0, rsum = 0.0, isum = 0.0;
                                for (int k = 0; k < NQ; ++k) {
                                    double t = (k + 0.5) * dt;
                                    double rho = lh * t * t;
                                    double wt = (2.0 / lh) * (1.0 - rho / lh) * (2.0 * lh * t * dt);
                                    wsum += wt;
                                    rsum += wt * interp_lin(rho, n_grid, rho_grid, tab_re);
                                    isum += wt * eval_im(rho);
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
                        if (both_horiz && rho_cc < 1.55 * smax && dz_abs < 0.12e-6 && std::fabs(tab_re[0]) > 5.0e13) {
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
                                    isum += wtot * eval_im(rho);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else if (rho_cc < 2.2 * smax && dz_abs < 0.25e-6 && std::fabs(tab_re[0]) > 5.0e13) {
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
                                    isum += wtot * eval_im(rho);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else if (rho_cc < 1.8 * smax) {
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
                                    isum += wtot * eval_im(rho);
                                  }
                              }
                            dgp_re = rsum;
                            dgp_im = isum;
                        } else {
                            dgp_re = eval_re_far(rho_cc);
                            dgp_im = eval_im(rho_cc);
                        }
                    }
                    re = c_inf * near_P0[idx] + dgp_re;
                    im = c_inf_im * near_P0[idx] + dgp_im;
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
}

} // extern "C"
