#include <cmath>
#include <algorithm>
#include <omp.h>

static constexpr double MU0 = 4.0 * 3.14159265358979323846e-7;
static constexpr double INV_4PI_MU0 = 1.0e-7;

static inline double phi_hl(double x, double y, double z) {
    double ax = std::fabs(x);
    double ay = std::fabs(y);
    double az = std::fabs(z);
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


// [Unified OpenPEEC] Active V3 C++/OpenMP kernels (Hoer-Love L, Wilton P0, Panel dG_phi)
static inline double rect_self_pot(double a, double b) {
    double r = std::hypot(a, b);
    double val = (a*a*a + b*b*b - r*r*r) / (3.0 * a * b)
               + a * std::asinh(b / a)
               + b * std::asinh(a / b);
    return 2.0 * val / (a * b);
}


extern "C" void assemble_arbitrary_L_cpp(
    int n,
    const double* p0,      // n x 3 start points (m)
    const double* p1,      // n x 3 end points (m)
    const double* u_vec,   // n x 3 unit direction vectors
    const double* v_vec,   // n x 3 unit transverse width vectors
    const double* lengths, // n
    const double* widths,  // n (transverse w along v_vec)
    const double* thicks,  // n (vertical t along z, or second transverse dim for vias)
    double* out_L,         // n x n
    double* out_Rff,       // n x n center-to-center 3D distances
    double* out_rho,       // n x n horizontal radial distances
    double* out_dot_ll,    // n x n (u_i . u_j) * l_i * l_j
    int n_threads
) {
    // 4-point Gauss-Legendre on [0, 1]
    static constexpr double gl_x[4] = {
        0.06943184420297371, 0.33000947820757187,
        0.6699905217924281,  0.9305681557970262
    };
    static constexpr double gl_w[4] = {
        0.1739274225687269,  0.3260725774312731,
        0.3260725774312731,  0.1739274225687269
    };

    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        double p0ix = p0[3*i], p0iy = p0[3*i+1], p0iz = p0[3*i+2];
        double p1ix = p1[3*i], p1iy = p1[3*i+1], p1iz = p1[3*i+2];
        double cix = 0.5*(p0ix + p1ix), ciy = 0.5*(p0iy + p1iy), ciz = 0.5*(p0iz + p1iz);
        double uix = u_vec[3*i], uiy = u_vec[3*i+1], uiz = u_vec[3*i+2];
        double vix = v_vec[3*i], viy = v_vec[3*i+1], viz = v_vec[3*i+2];
        double li = lengths[i], wi = widths[i], ti = thicks[i];
        double gmd_i = 0.22313 * (wi + ti);

        // Diagonal: exact Hoer-Love self inductance (zero for virtual zero-length ties)
        out_Rff[i*n + i] = 0.0;
        out_rho[i*n + i] = 0.0;
        if (li <= 1e-8) {
            out_L[i*n + i] = 0.0;
            out_dot_ll[i*n + i] = 0.0;
        } else {
            out_L[i*n + i] = hl_mutual_scalar(0, wi, 0, ti, 0, li, 0, wi, 0, ti, 0, li);
            out_dot_ll[i*n + i] = li * li;
        }

        for (int j = i + 1; j < n; ++j) {
            double p0jx = p0[3*j], p0jy = p0[3*j+1], p0jz = p0[3*j+2];
            double p1jx = p1[3*j], p1jy = p1[3*j+1], p1jz = p1[3*j+2];
            double cjx = 0.5*(p0jx + p1jx), cjy = 0.5*(p0jy + p1jy), cjz = 0.5*(p0jz + p1jz);
            double ujx = u_vec[3*j], ujy = u_vec[3*j+1], ujz = u_vec[3*j+2];
            double lj = lengths[j], wj = widths[j], tj = thicks[j];

            double dcx = cix - cjx, dcy = ciy - cjy, dcz = ciz - cjz;
            double r_cc = std::sqrt(dcx*dcx + dcy*dcy + dcz*dcz);
            double rho_cc = std::hypot(dcx, dcy);
            double dot_u = uix*ujx + uiy*ujy + uiz*ujz;

            out_Rff[i*n + j] = out_Rff[j*n + i] = r_cc;
            out_rho[i*n + j] = out_rho[j*n + i] = rho_cc;
            out_dot_ll[i*n + j] = out_dot_ll[j*n + i] = dot_u * li * lj;

            if (li <= 1e-8 || lj <= 1e-8 || std::fabs(dot_u) < 1e-12) {
                out_L[i*n + j] = out_L[j*n + i] = 0.0;
                if (li <= 1e-8 || lj <= 1e-8) out_dot_ll[i*n + j] = out_dot_ll[j*n + i] = 0.0;
                continue;
            }

            double val = 0.0;
            // Case 1: Parallel or anti-parallel filaments (|dot_u| > 0.999999)
            // Transform into filament i's local orthogonal frame (v_i, w_i = u_i x v_i, u_i)
            // and use EXACT Hoer & Love (1965) for close pairs and exact parallel Neumann for far pairs!
            if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) < 0.01 && std::fabs(ujz) < 0.01) {
                double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
                double d0x = p0jx - p0ix, d0y = p0jy - p0iy;
                double d1x = p1jx - p0ix, d1y = p1jy - p0iy;
                double s0j = d0x*uix + d0y*uiy;
                double s1j = d1x*uix + d1y*uiy;
                double saj = std::min(s0j, s1j), sbj = std::max(s0j, s1j);
                double t1j = 0.5*((d0x + d1x)*vix + (d0y + d1y)*viy);
                double t2j = cjz - ciz;
                val = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, t1j, t2j, saj, sbj);
            } else if (std::fabs(dot_u) > 0.999999 && std::fabs(uiz) > 0.99) {
                // Parallel vertical vias (shift axis origin to sai so bar i is [0, li])
                double sgn = (dot_u > 0.0) ? 1.0 : -1.0;
                double dx = cjx - cix, dy = cjy - ciy;
                double sai = std::min(p0iz, p1iz);
                double saj = std::min(p0jz, p1jz) - sai;
                double sbj = std::max(p0jz, p1jz) - sai;
                val = sgn * eval_parallel_mutual_L(li, wi, ti, lj, wj, tj, dx, dy, saj, sbj);
            } else {
                // Case 2: Oblique (e.g. 45-degree) filaments: 4x4 Gauss-Legendre Neumann integral
                // with cross-section GMD floor for touching miter joints
                double gmd2 = 0.25 * (gmd_i + 0.22313 * (wj + tj)) * (gmd_i + 0.22313 * (wj + tj));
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
                        double d = std::sqrt(dx*dx + dy*dy + dz*dz + gmd2);
                        acc += (gl_w[a] * gl_w[b]) / d;
                    }
                }
                val = INV_4PI_MU0 * dot_u * li * lj * acc;
            }
            out_L[i*n + j] = out_L[j*n + i] = val;
        }
    }
}


static inline double wilton_corner_F(double x, double y, double z) {
    // F(x, y, z) = y*asinh(x/sqrt(y^2+z^2)) + x*asinh(y/sqrt(x^2+z^2)) - z*atan(x*y / (z*sqrt(x^2+y^2+z^2)))
    double x2 = x * x, y2 = y * y, z2 = z * z;
    double r = std::sqrt(x2 + y2 + z2);
    double val = 0.0;
    double ryz = std::sqrt(y2 + z2);
    if (std::abs(y) > 0.0 && ryz > 1e-30) {
        val += y * std::asinh(x / ryz);
    }
    double rxz = std::sqrt(x2 + z2);
    if (std::abs(x) > 0.0 && rxz > 1e-30) {
        val += x * std::asinh(y / rxz);
    }
    if (z > 1e-18 && r > 1e-30) {
        val -= z * std::atan2(x * y, z * r);
    }
    return val;
}

static inline double wilton_rect_pot(
    double px, double py, double pz,
    double cx, double cy, double cz,
    double ux, double uy, double uz,
    double vx, double vy, double vz,
    double lu, double lv
) {
    // Exact (1 / (lu * lv)) * \iint_{rect} (1 / |r - r'|) dS' for arbitrary 3D point p
    double dx = px - cx, dy = py - cy, dz = pz - cz;
    double u0 = dx * ux + dy * uy + dz * uz;
    double v0 = dx * vx + dy * vy + dz * vz;
    // Normal n = u x v
    double nx = uy * vz - uz * vy;
    double ny = uz * vx - ux * vz;
    double nz = ux * vy - uy * vx;
    double w0 = std::abs(dx * nx + dy * ny + dz * nz);

    double a = 0.5 * lu;
    double b = 0.5 * lv;
    double xm = -a - u0, xp = a - u0;
    double ym = -b - v0, yp = b - v0;

    double I = wilton_corner_F(xp, yp, w0)
             - wilton_corner_F(xm, yp, w0)
             - wilton_corner_F(xp, ym, w0)
             + wilton_corner_F(xm, ym, w0);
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

extern "C" void assemble_panel_p0_wilton_cpp(
    int n,
    const double* centers,
    const double* u_vecs,
    const double* v_vecs,
    const double* len_u,
    const double* len_v,
    double k_coul,
    double* out_P0,
    double* out_Rpp,
    int n_threads
) {
    // 3-pt and 2-pt Gauss-Legendre on [-0.5, 0.5]
    static constexpr double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
    static constexpr double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
    static constexpr double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
    static constexpr double w2[2] = { 0.5, 0.5 };

    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        double cix = centers[3*i], ciy = centers[3*i+1], ciz = centers[3*i+2];
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double lui = len_u[i], lvi = len_v[i];
        double si = std::max(lui, lvi);
        out_Rpp[i*n + i] = 0.0;
        out_P0[i*n + i] = k_coul * rect_self_pot(lui, lvi);

        for (int j = i + 1; j < n; ++j) {
            double cjx = centers[3*j], cjy = centers[3*j+1], cjz = centers[3*j+2];
            double dx = cix - cjx, dy = ciy - cjy, dz = ciz - cjz;
            double r = std::sqrt(dx*dx + dy*dy + dz*dz);
            out_Rpp[i*n + j] = out_Rpp[j*n + i] = r;

            double luj = len_u[j], lvj = len_v[j];
            double smax = std::max(si, std::max(luj, lvj));
            double val;
            if (r < 2.5 * smax) {
                double ujx = u_vecs[3*j], ujy = u_vecs[3*j+1], ujz = u_vecs[3*j+2];
                double vjx = v_vecs[3*j], vjy = v_vecs[3*j+1], vjz = v_vecs[3*j+2];
                double exact_p = 0.0;
                if (try_exact_parallel_rect_pot(cix, ciy, ciz, uix, uiy, uiz, vix, viy, viz, lui, lvi,
                                                cjx, cjy, cjz, ujx, ujy, ujz, vjx, vjy, vjz, luj, lvj, r, exact_p)) {
                    val = k_coul * exact_p;
                } else {
                // Symmetrized 3x3 outer GL + exact Wilton inner analytical integral!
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
                }
            } else if (r < 5.0 * smax) {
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
            out_P0[i*n + j] = out_P0[j*n + i] = val;
        }
    }
}

static inline void interp_tab_complex(
    double rho, int n_grid, const double* rho_grid,
    const double* tab_re, const double* tab_im,
    double& out_re, double& out_im
) {
    if (rho <= rho_grid[0]) {
        out_re = tab_re[0];
        out_im = tab_im[0];
        return;
    }
    if (rho >= rho_grid[n_grid - 1]) {
        out_re = tab_re[n_grid - 1];
        out_im = tab_im[n_grid - 1];
        return;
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

static inline double ghosh_rect_pdf(double rho, double a, double b) {
    // Exact Ghosh (1951) PDF f(rho) for distance between two uniform random points in rectangle a x b (0 < a <= b)
    if (rho <= 0.0) return 0.0;
    double rmax = std::sqrt(a * a + b * b);
    if (rho >= rmax) return 0.0;
    double phi;
    if (rho <= a) {
        phi = 0.5 * M_PI * a * b - (a + b) * rho + 0.5 * rho * rho;
    } else if (rho <= b) {
        phi = a * b * std::asin(a / rho) + b * std::sqrt(std::max(0.0, rho * rho - a * a)) - b * rho - 0.5 * a * a;
    } else {
        phi = a * b * (std::asin(a / rho) + std::asin(b / rho) - 0.5 * M_PI)
            + a * std::sqrt(std::max(0.0, rho * rho - b * b))
            + b * std::sqrt(std::max(0.0, rho * rho - a * a))
            - 0.5 * (a * a + b * b + rho * rho);
    }
    return (4.0 * rho / (a * a * b * b)) * std::max(0.0, phi);
}

extern "C" void eval_block_dgp_avg_cpp(
    int na, const int* idx_a,
    int nb, const int* idx_b,
    int same_block,
    const double* centers,
    const double* u_vecs,
    const double* v_vecs,
    const double* len_u,
    const double* len_v,
    int n_grid, const double* rho_grid,
    const double* tab_re, const double* tab_im,
    double* out_re, // na x nb
    double* out_im, // na x nb
    int n_threads
) {
    // Non-matching 3x3 (panel i) x 4x4 (panel j) Gauss-Legendre on [-0.5, 0.5] so close pairs never collide at rho=0
    static constexpr double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
    static constexpr double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };
    static constexpr double x4[4] = { -0.4305681557970263, -0.16999052179242814, 0.16999052179242814, 0.4305681557970263 };
    static constexpr double w4[4] = { 0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693 };

    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int ia = 0; ia < na; ++ia) {
        int i = idx_a[ia];
        double cix = centers[3*i], ciy = centers[3*i+1];
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double lui = len_u[i], lvi = len_v[i];
        double si = std::max(lui, lvi);

        int jb_start = same_block ? ia : 0;
        for (int ib = jb_start; ib < nb; ++ib) {
            int j = idx_b[ib];
            double re_val = 0.0, im_val = 0.0;

            if (i == j) {
                // Exact 1D self-panel average of delta_Gphi(rho)!
                bool is_horiz = (std::abs(uiz) < 1e-6 && std::abs(viz) < 1e-6);
                if (is_horiz) {
                    // Exact Ghosh (1951) 1D integration over [0, sqrt(a^2+b^2)] using 48 quadratic-clustered nodes (resolves rho->0!)
                    double a = std::min(lui, lvi), b = std::max(lui, lvi);
                    double rmax = std::sqrt(a * a + b * b);
                    const int NQ = 48;
                    double wsum = 0.0, rsum = 0.0, isum = 0.0;
                    // Integrate rho = rmax * t^2, drho = 2 * rmax * t * dt, midpoint rule on t in [0, 1]
                    double dt = 1.0 / NQ;
                    for (int k = 0; k < NQ; ++k) {
                        double t = (k + 0.5) * dt;
                        double rho = rmax * t * t;
                        double drho = 2.0 * rmax * t * dt;
                        double wt = ghosh_rect_pdf(rho, a, b) * drho;
                        double vr, vi;
                        interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                        rsum += wt * vr;
                        isum += wt * vi;
                        wsum += wt;
                    }
                    re_val = rsum / std::max(wsum, 1e-30);
                    im_val = isum / std::max(wsum, 1e-30);
                } else {
                    // Vertical sidewall panel: horizontal projection is 1D segment of length L_h!
                    // Exact 1D triangle PDF on [0, L_h]: f(rho) = (2/L_h)*(1 - rho/L_h)
                    double lh_u = lui * std::sqrt(uix*uix + uiy*uiy);
                    double lh_v = lvi * std::sqrt(vix*vix + viy*viy);
                    double lh = std::max(lh_u, lh_v);
                    if (lh < 1e-12) {
                        interp_tab_complex(0.0, n_grid, rho_grid, tab_re, tab_im, re_val, im_val);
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
                            interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                            rsum += wt * vr;
                            isum += wt * vi;
                            wsum += wt;
                        }
                        re_val = rsum / std::max(wsum, 1e-30);
                        im_val = isum / std::max(wsum, 1e-30);
                    }
                }
            } else {
                double cjx = centers[3*j], cjy = centers[3*j+1];
                double dx = cix - cjx, dy = ciy - cjy;
                double rho_cc = std::sqrt(dx*dx + dy*dy);
                double luj = len_u[j], lvj = len_v[j];
                double smax = std::max(si, std::max(luj, lvj));

                if (rho_cc < 1.8 * smax) {
                    static constexpr double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
                    static constexpr double w2[2] = { 0.5, 0.5 };
                    double ujx = u_vecs[3*j], ujy = u_vecs[3*j+1];
                    double vjx = v_vecs[3*j], vjy = v_vecs[3*j+1];
                    double rsum = 0.0, isum = 0.0;
                    // 2x2 on i, 3x3 on j (36 non-matching nodes, 4x faster on smooth reflected remainder!)
                    for (int a1 = 0; a1 < 2; ++a1) {
                        for (int a2 = 0; a2 < 2; ++a2) {
                            double wa = w2[a1] * w2[a2];
                            double px = cix + x2[a1]*lui*uix + x2[a2]*lvi*vix;
                            double py = ciy + x2[a1]*lui*uiy + x2[a2]*lvi*viy;
                            for (int b1 = 0; b1 < 3; ++b1) {
                                for (int b2 = 0; b2 < 3; ++b2) {
                                    double wb = w3[b1] * w3[b2];
                                    double qx = cjx + x3[b1]*luj*ujx + x3[b2]*lvj*vjx;
                                    double qy = cjy + x3[b1]*luj*ujy + x3[b2]*lvj*vjy;
                                    double rho = std::sqrt((px - qx)*(px - qx) + (py - qy)*(py - qy));
                                    double vr, vi;
                                    interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                                    rsum += wa * wb * vr;
                                    isum += wa * wb * vi;
                                }
                            }
                        }
                    }
                    re_val = rsum;
                    im_val = isum;
                } else {
                    interp_tab_complex(rho_cc, n_grid, rho_grid, tab_re, tab_im, re_val, im_val);
                }
            }

            out_re[ia * nb + ib] = re_val;
            out_im[ia * nb + ib] = im_val;
            if (same_block && ib != ia) {
                out_re[ib * nb + ia] = re_val;
                out_im[ib * nb + ia] = im_val;
            }
        }
    }
}

// ============================================================================
// CPU/OpenMP Dense Z_f & P_tot assembly (exact mirror of solver_dense.py CUDA)
// ============================================================================
static constexpr double EPS0_FK = 8.854187817e-12;

extern "C" int openpeec_kernel_abi_version() {
    return 705;
}

extern "C" void assemble_Zf_cpp(
    int nf,
    double w,
    double kA,
    double rad_coeff,
    int bochner_rad,
    const double* r_eff,
    const double* x_eff,
    const double* L_f,
    const double* R_ff,
    const double* rho_ff,
    const double* dot_ll,
    const int* fil_zid,
    int n_fz,
    int n_grid,
    const double* rho_grid,
    const double* ga_re,
    const double* ga_im,
    double* out_Zf,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nf; ++i) {
        int zi = fil_zid[i];
        for (int j = i; j < nf; ++j) {
            long long idx_ij = (long long)i * nf + j;
            long long idx_ji = (long long)j * nf + i;

            double lf = L_f[idx_ij];
            double rff = R_ff[idx_ij];
            double ang = kA * rff;
            double s_ang = std::sin(ang);
            double c_ang = std::cos(ang);
            double re, im;
            if (bochner_rad) {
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

            int zj = fil_zid[j];
            if (zi >= 0 && zj >= 0) {
                int off = (zi * n_fz + zj) * n_grid;
                double vr, vi;
                interp_tab_complex(rho_ff[idx_ij], n_grid, rho_grid, ga_re + off, ga_im + off, vr, vi);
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
    }
}

extern "C" void assemble_Ptot_cpp(
    int np_cnt,
    const double* P0_unit,
    const double* R_pp,
    const double* centers,
    const double* u_vecs,
    const double* v_vecs,
    const double* len_u,
    const double* len_v,
    const int* pan_zid,
    int n_pz,
    int n_grid,
    const double* rho_grid,
    const double* gp_re,
    const double* gp_im,
    const double* c_inf_mat,
    const double* c_inf_im_mat,
    const double* k_pair_mat,
    int static_direct,
    double* out_P,
    int n_threads
) {
    static constexpr double x6[6] = { -0.46623475710157600, -0.33060469323313224, -0.11930959304159845, 0.11930959304159845, 0.33060469323313224, 0.46623475710157600 };
    static constexpr double w6[6] = {  0.08566224618958517,  0.18038078652406930,  0.23395696728634552, 0.23395696728634552, 0.18038078652406930, 0.08566224618958517 };
    static constexpr double x7[7] = { -0.47455395617137920, -0.37076559279969723, -0.20292257568869860, 0.0, 0.20292257568869860, 0.37076559279969723, 0.47455395617137920 };
    static constexpr double w7[7] = {  0.06474248308443485,  0.13985269574463834,  0.19091502525255947, 0.20897959183673470, 0.19091502525255947, 0.13985269574463834, 0.06474248308443485 };
    static constexpr double x4[4] = { -0.43056815579702624, -0.16999052179242813, 0.16999052179242813, 0.43056815579702624 };
    static constexpr double w4[4] = {  0.17392742256872693,  0.32607257743127310, 0.32607257743127310, 0.17392742256872693 };
    static constexpr double x5[5] = { -0.45308992296933199, -0.26923465505284155, 0.0, 0.26923465505284155, 0.45308992296933199 };
    static constexpr double w5[5] = {  0.11846344252809454,  0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454 };
    static constexpr double x2[2] = { -0.28867513459481287, 0.28867513459481287 };
    static constexpr double w2[2] = { 0.5, 0.5 };
    static constexpr double x3[3] = { -0.3872983346207417, 0.0, 0.3872983346207417 };
    static constexpr double w3[3] = { 0.2777777777777778, 0.4444444444444444, 0.2777777777777778 };

    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < np_cnt; ++i) {
        int zi = pan_zid[i];
        double cix = centers[3*i], ciy = centers[3*i+1], ciz = centers[3*i+2];
        double uix = u_vecs[3*i], uiy = u_vecs[3*i+1], uiz = u_vecs[3*i+2];
        double vix = v_vecs[3*i], viy = v_vecs[3*i+1], viz = v_vecs[3*i+2];
        double lui = len_u[i], lvi = len_v[i];

        for (int j = i; j < np_cnt; ++j) {
            long long idx_ij = (long long)i * np_cnt + j;
            long long idx_ji = (long long)j * np_cnt + i;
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
                double k_s = k_pair / (4.0 * M_PI * EPS0_FK);
                dir_re = c_inf_re * p0 + c_inf_im * k_s;
                dir_im = c_inf_im * p0 - c_inf_re * k_s;
            } else {
                double ang = k_pair * R_pp[idx_ij];
                double re_p = p0 * std::cos(ang);
                double im_p = -p0 * std::sin(ang);
                dir_re = c_inf_re * re_p - c_inf_im * im_p;
                dir_im = c_inf_re * im_p + c_inf_im * re_p;
            }

            double cjx_c = centers[3*j], cjy_c = centers[3*j+1], cjz_c = centers[3*j+2];
            double ujx_c = u_vecs[3*j], ujy_c = u_vecs[3*j+1], ujz_c = u_vecs[3*j+2];
            double vjx_c = v_vecs[3*j], vjy_c = v_vecs[3*j+1], vjz_c = v_vecs[3*j+2];
            double luj_c = len_u[j], lvj_c = len_v[j];
            bool both_horiz = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6 && std::fabs(ujz_c) < 1e-6 && std::fabs(vjz_c) < 1e-6);
            bool coaxial_mim = (i != j) && both_horiz
                && (std::hypot(cix - cjx_c, ciy - cjy_c) < 1e-9)
                && ((std::fabs(uix*ujx_c + uiy*ujy_c) > 0.9999 && std::fabs(lui - luj_c) < 1e-9 && std::fabs(lvi - lvj_c) < 1e-9)
                 || (std::fabs(uix*vjx_c + uiy*vjy_c) > 0.9999 && std::fabs(lui - lvj_c) < 1e-9 && std::fabs(lvi - luj_c) < 1e-9));

            double dgp_re = 0.0, dgp_im = 0.0;
            if (i == j || coaxial_mim) {
                bool is_horiz = (std::fabs(uiz) < 1e-6 && std::fabs(viz) < 1e-6);
                if (is_horiz) {
                    double a = std::min(lui, lvi), b = std::max(lui, lvi);
                    double rmax = std::sqrt(a * a + b * b);
                    const int NQ = 64;
                    double dt = 1.0 / NQ;
                    double wsum = 0.0, rsum = 0.0, isum = 0.0;
                    for (int k = 0; k < NQ; ++k) {
                        double t = (k + 0.5) * dt;
                        double rho = rmax * t * t * t;
                        double drho = 3.0 * rmax * t * t * dt;
                        double wt = ghosh_rect_pdf(rho, a, b) * drho;
                        double vr, vi;
                        interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                        rsum += wt * vr;
                        isum += wt * vi;
                        wsum += wt;
                    }
                    double invw = 1.0 / std::max(wsum, 1e-30);
                    dgp_re = rsum * invw;
                    dgp_im = isum * invw;
                } else {
                    double lh_u = lui * std::sqrt(uix*uix + uiy*uiy);
                    double lh_v = lvi * std::sqrt(vix*vix + viy*viy);
                    double lh = std::max(lh_u, lh_v);
                    if (lh < 1e-12) {
                        interp_tab_complex(0.0, n_grid, rho_grid, tab_re, tab_im, dgp_re, dgp_im);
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
                            interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                            rsum += wt * vr;
                            isum += wt * vi;
                            wsum += wt;
                        }
                        double invw = 1.0 / std::max(wsum, 1e-30);
                        dgp_re = rsum * invw;
                        dgp_im = isum * invw;
                    }
                }
            } else {
                double dx = cix - cjx_c, dy = ciy - cjy_c;
                double rho_cc = std::sqrt(dx*dx + dy*dy);
                double smax = std::max(std::max(lui, lvi), std::max(luj_c, lvj_c));
                auto eval_gl = [&](int na, const double* xa, const double* wa_arr, int nb, const double* xb, const double* wb_arr) {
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
                    for (int a1 = 0; a1 < na; ++a1) {
                        for (int a2 = 0; a2 < na; ++a2) {
                            double wa = wa_arr[a1] * wa_arr[a2];
                            double px = cax + xa[a1]*lua*uax + xa[a2]*lva*vax;
                            double py = cay + xa[a1]*lua*uay + xa[a2]*lva*vay;
                            for (int b1 = 0; b1 < nb; ++b1) {
                                for (int b2 = 0; b2 < nb; ++b2) {
                                    double wb = wb_arr[b1] * wb_arr[b2];
                                    double qx = cbx + xb[b1]*lub*ubx + xb[b2]*lvb*vbx;
                                    double qy = cby + xb[b1]*lub*uby + xb[b2]*lvb*vby;
                                    double rho = std::sqrt((px - qx)*(px - qx) + (py - qy)*(py - qy));
                                    double vr, vi;
                                    interp_tab_complex(rho, n_grid, rho_grid, tab_re, tab_im, vr, vi);
                                    rsum += wa * wb * vr;
                                    isum += wa * wb * vi;
                                }
                            }
                        }
                    }
                    dgp_re = rsum;
                    dgp_im = isum;
                };
                if (both_horiz && rho_cc < 1.55 * smax && std::fabs(ciz - cjz_c) < 0.12e-6 && std::fabs(tab_re[0]) > 5.0e13) {
                    eval_gl(6, x6, w6, 7, x7, w7);
                } else if (rho_cc < 2.2 * smax && std::fabs(ciz - cjz_c) < 0.25e-6 && std::fabs(tab_re[0]) > 5.0e13) {
                    eval_gl(4, x4, w4, 5, x5, w5);
                } else if (rho_cc < 1.8 * smax) {
                    eval_gl(2, x2, w2, 3, x3, w3);
                } else {
                    interp_tab_complex(rho_cc, n_grid, rho_grid, tab_re, tab_im, dgp_re, dgp_im);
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
    }
}
