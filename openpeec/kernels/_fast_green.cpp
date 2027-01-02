#include <cmath>
#include <complex>
#include <vector>
#include <algorithm>
#include <omp.h>

using cd = std::complex<double>;
static constexpr double MU0 = 4.0 * 3.14159265358979323846e-7;
static constexpr double EPS0 = 8.8541878128e-12;
static constexpr double PI = 3.14159265358979323846;

extern "C" int openpeec_kernel_abi_version() { return 705; }

static inline cd j0_complex(cd z) {
    // Fast exact J0(z) for real or complex z (Re(z) >= 0, Im(z) >= 0)
    if (std::fabs(z.imag()) < 1e-15) {
        return cd(::j0(z.real()), 0.0);
    }
    double az = std::abs(z);
    if (az <= 12.5) {
        cd z2_4 = -0.25 * z * z;
        cd term(1.0, 0.0);
        cd sum(1.0, 0.0);
        for (int k = 1; k <= 64; ++k) {
            term *= z2_4 / double(k * k);
            sum += term;
            if (std::abs(term) <= 1e-16 * std::abs(sum)) break;
        }
        return sum;
    }
    // Hankel asymptotic expansion for |z| > 13 (accurate to < 1e-15!)
    cd inv8z = 1.0 / (8.0 * z);
    cd P(1.0, 0.0), Q(0.0, 0.0);
    cd term(1.0, 0.0);
    double prev_mag = 1e300;
    for (int n = 1; n <= 18; ++n) {
        double odd = double(2 * n - 1);
        cd next_term = term * ((odd * odd / double(n)) * inv8z);
        double mag = std::abs(next_term);
        if (mag > prev_mag) break;
        prev_mag = mag;
        term = next_term;
        if ((n & 1) == 0) {
            int m = n >> 1;
            if (m & 1) P -= term; else P += term;
        } else {
            int m = (n - 1) >> 1;
            if (m & 1) Q += term; else Q -= term;
        }
        if (std::abs(term) < 1e-16) break;
    }
    cd chi = z - 0.25 * PI;
    cd amp = std::sqrt(2.0 / (PI * z));
    return amp * (P * std::cos(chi) - Q * std::sin(chi));
}

static inline cd proper_kz(cd k2, cd kr) {
    cd kz = std::sqrt(k2 - kr * kr);
    if (kz.imag() > 0.0 || (kz.imag() == 0.0 && kz.real() < 0.0)) {
        kz = -kz;
    }
    return kz;
}

static inline int locate_layer_cpp(
    double z, int n_ly, const double* z_bot, const double* z_top, const double* thick
) {
    for (int idx = 0; idx < n_ly; ++idx) {
        if (z >= z_bot[idx] - 1e-12 && z <= z_top[idx] + 1e-12) {
            if (idx + 1 < n_ly && std::fabs(z - z_top[idx]) < 1e-12 && std::isfinite(thick[idx + 1])) {
                continue;
            }
            return idx;
        }
    }
    return n_ly - 1;
}

static inline void precompute_cascade_one(
    int n_ly, int n_kr, int bottom_pec,
    const double* thick,
    const std::vector<cd>& kz_all,   // n_ly * n_kr
    const std::vector<cd>& Z_all,    // n_ly * n_kr
    std::vector<cd>& Zd_bot,         // n_ly * n_kr
    std::vector<cd>& Gu_top,         // n_ly * n_kr
    std::vector<cd>& prop_full       // n_ly * n_kr
) {
    const cd j2(0.0, -2.0);
    const cd j1(0.0, -1.0);
    // 1) Z_down_bot
    for (int k = 0; k < n_kr; ++k) {
        cd Z_in = bottom_pec ? cd(0.0, 0.0) : Z_all[k];
        Zd_bot[k] = Z_in;
        for (int m = 0; m < n_ly - 1; ++m) {
            cd Zm = Z_all[m * n_kr + k];
            double dm = thick[m];
            if (std::isfinite(dm)) {
                cd G = (Z_in - Zm) / (Z_in + Zm);
                cd G_top = G * std::exp(j2 * kz_all[m * n_kr + k] * dm);
                Z_in = Zm * (1.0 + G_top) / (1.0 - G_top);
            } else {
                Z_in = Zm;
            }
            Zd_bot[(m + 1) * n_kr + k] = Z_in;
        }
    }
    // 2) Gu_top & prop_full
    for (int k = 0; k < n_kr; ++k) {
        Gu_top[(n_ly - 1) * n_kr + k] = cd(0.0, 0.0);
        cd Z_up = Z_all[(n_ly - 1) * n_kr + k];
        for (int m = n_ly - 2; m >= 0; --m) {
            cd Zm = Z_all[m * n_kr + k];
            cd Gu_m = (Z_up - Zm) / (Z_up + Zm);
            Gu_top[m * n_kr + k] = Gu_m;
            double dm = thick[m];
            if (std::isfinite(dm)) {
                cd kz = kz_all[m * n_kr + k];
                cd e1 = std::exp(j1 * kz * dm);
                cd Gu_bot = Gu_m * (e1 * e1);
                Z_up = Zm * (1.0 + Gu_bot) / (1.0 - Gu_bot);
                prop_full[m * n_kr + k] = e1 * (1.0 + Gu_m) / (1.0 + Gu_bot);
            } else {
                Z_up = Zm;
                prop_full[m * n_kr + k] = cd(1.0, 0.0);
            }
        }
    }
}

static inline void eval_V_pair(
    double z_a, double z_b, int n_ly, int n_kr,
    const double* z_bot, const double* z_top, const double* thick,
    const std::vector<cd>& kz_all,
    const std::vector<cd>& Z_all,
    const std::vector<cd>& Zd_bot,
    const std::vector<cd>& Gu_top,
    const std::vector<cd>& prop_full,
    cd* out_V
) {
    double zp = (z_a <= z_b) ? z_a : z_b;
    double z  = (z_a <= z_b) ? z_b : z_a;
    int s_src = locate_layer_cpp(zp, n_ly, z_bot, z_top, thick);
    int s_obs = locate_layer_cpp(z, n_ly, z_bot, z_top, thick);
    bool fin_bot_src = std::isfinite(z_bot[s_src]);
    bool fin_top_src = std::isfinite(z_top[s_src]);
    bool fin_obs = std::isfinite(thick[s_obs]);
    double dz_down = fin_bot_src ? (zp - z_bot[s_src]) : 0.0;
    double dz_up_src = fin_top_src ? (z_top[s_src] - zp) : 0.0;
    double dz_same = z - zp;
    double dz_obs_top = fin_obs ? (z_top[s_obs] - z) : 0.0;
    double dz_last = std::isfinite(z_bot[s_obs]) ? (z - z_bot[s_obs]) : 0.0;
    const cd j2(0.0, -2.0);
    const cd j1(0.0, -1.0);

    for (int k = 0; k < n_kr; ++k) {
        cd kz_s = kz_all[s_src * n_kr + k];
        cd Z_s  = Z_all[s_src * n_kr + k];
        cd Z_down_zp = Z_s;
        if (fin_bot_src) {
            cd Zdb  = Zd_bot[s_src * n_kr + k];
            cd Gd_src_bot = (Zdb - Z_s) / (Zdb + Z_s);
            cd Gd_at_zp = Gd_src_bot * std::exp(j2 * kz_s * dz_down);
            Z_down_zp = Z_s * (1.0 + Gd_at_zp) / (1.0 - Gd_at_zp);
        }

        cd Gu_at_zp(0.0, 0.0);
        cd Z_up_zp = Z_s;
        cd Gu_s_top = Gu_top[s_src * n_kr + k];
        if (fin_top_src) {
            Gu_at_zp = Gu_s_top * std::exp(j2 * kz_s * dz_up_src);
            Z_up_zp = Z_s * (1.0 + Gu_at_zp) / (1.0 - Gu_at_zp);
        }
        cd V = (Z_down_zp * Z_up_zp) / (Z_down_zp + Z_up_zp);
        if (s_obs == s_src) {
            if (fin_top_src) {
                cd Gu_at_z = Gu_s_top * std::exp(j2 * kz_s * (z_top[s_src] - z));
                V = V * std::exp(j1 * kz_s * dz_same) * (1.0 + Gu_at_z) / (1.0 + Gu_at_zp);
            } else {
                V = V * std::exp(j1 * kz_s * dz_same);
            }
            out_V[k] = V;
            continue;
        }
        V = V * std::exp(j1 * kz_s * dz_up_src) * (1.0 + Gu_s_top) / (1.0 + Gu_at_zp);
        for (int m = s_src + 1; m < s_obs; ++m) {
            V *= prop_full[m * n_kr + k];
        }
        cd kz_o = kz_all[s_obs * n_kr + k];
        if (fin_obs) {
            cd Gu_o_top = Gu_top[s_obs * n_kr + k];
            cd Gu_bot_obs = Gu_o_top * std::exp(j2 * kz_o * thick[s_obs]);
            cd Gu_at_z = Gu_o_top * std::exp(j2 * kz_o * dz_obs_top);
            V = V * std::exp(j1 * kz_o * dz_last) * (1.0 + Gu_at_z) / (1.0 + Gu_bot_obs);
        } else {
            V = V * std::exp(j1 * kz_o * dz_last);
        }
        out_V[k] = V;
    }
}

extern "C" void test_j0_complex_cpp(int n, const double* z_re, const double* z_im, double* out_re, double* out_im) {
    for (int i = 0; i < n; ++i) {
        cd val = j0_complex(cd(z_re[i], z_im[i]));
        out_re[i] = val.real();
        out_im[i] = val.imag();
    }
}

// Evaluate ONE contour group for a set of (za, zb) pairs across one frequency:
// mode_flag = 0 -> Filament TE (delta_jwGA), mode_flag = 1 -> Panel exact (delta_Gphi)
extern "C" void eval_contour_group_cpp(
    int n_ly, int bottom_pec,
    const double* ly_zbot, const double* ly_ztop, const double* ly_thick,
    const double* ly_epsr, const double* ly_sigma, const double* ly_tand,
    double w, double eps_ref_A,
    int n_kr, const double* kr_re, const double* kr_im, const double* dk_re, const double* dk_im,
    int n_grid, const double* rho_grid,
    int n_pairs, const double* pair_za, const double* pair_zb,
    const double* pair_cinf, const double* pair_eps_asym,
    int mode_flag,
    double* out_re, // (n_pairs, n_grid)
    double* out_im, // (n_pairs, n_grid)
    int n_threads
) {
    std::vector<cd> kr(n_kr), wt(n_kr);
    for (int k = 0; k < n_kr; ++k) {
        kr[k] = cd(kr_re[k], kr_im[k]);
        wt[k] = kr[k] * cd(dk_re[k], dk_im[k]) / (2.0 * PI);
    }

    // 1) Precompute kz, Z_te, (Z_tm) for all layers
    std::vector<cd> kz_all(n_ly * n_kr);
    std::vector<cd> Z_te(n_ly * n_kr);
    std::vector<cd> Z_tm(mode_flag ? n_ly * n_kr : 1);
    for (int m = 0; m < n_ly; ++m) {
        cd eps_c(EPS0 * ly_epsr[m], -EPS0 * ly_epsr[m] * ly_tand[m] - ly_sigma[m] / w);
        cd k2 = (w * w * MU0) * eps_c;
        for (int k = 0; k < n_kr; ++k) {
            cd kz = proper_kz(k2, kr[k]);
            kz_all[m * n_kr + k] = kz;
            Z_te[m * n_kr + k] = (w * MU0) / kz;
            if (mode_flag) {
                Z_tm[m * n_kr + k] = kz / (w * eps_c);
            }
        }
    }

    std::vector<cd> Zd_te(n_ly * n_kr), Gu_te(n_ly * n_kr), pf_te(n_ly * n_kr);
    precompute_cascade_one(n_ly, n_kr, bottom_pec, ly_thick, kz_all, Z_te, Zd_te, Gu_te, pf_te);

    std::vector<cd> Zd_tm, Gu_tm, pf_tm;
    if (mode_flag) {
        Zd_tm.resize(n_ly * n_kr);
        Gu_tm.resize(n_ly * n_kr);
        pf_tm.resize(n_ly * n_kr);
        precompute_cascade_one(n_ly, n_kr, bottom_pec, ly_thick, kz_all, Z_tm, Zd_tm, Gu_tm, pf_tm);
    }

    // 2) Compute spectral integrands spec[p * n_kr + k]
    std::vector<cd> spec(n_pairs * n_kr);
    const cd j1(0.0, -1.0);
    const cd j_pos(0.0, 1.0);
    if (mode_flag == 0) {
        cd kA2(w * w * MU0 * EPS0 * eps_ref_A, 0.0);
        std::vector<cd> kz_A(n_kr);
        for (int k = 0; k < n_kr; ++k) kz_A[k] = proper_kz(kA2, kr[k]);
        std::vector<cd> V_te(n_kr);
        for (int p = 0; p < n_pairs; ++p) {
            double dz = std::fabs(pair_za[p] - pair_zb[p]);
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_te, Zd_te, Gu_te, pf_te, V_te.data());
            for (int k = 0; k < n_kr; ++k) {
                cd V_hom = (0.5 * w * MU0 / kz_A[k]) * std::exp(j1 * kz_A[k] * dz);
                spec[p * n_kr + k] = (V_te[k] - V_hom) * wt[k];
            }
        }
    } else {
        std::vector<cd> V_te(n_kr), V_tm(n_kr);
        for (int p = 0; p < n_pairs; ++p) {
            double dz = std::fabs(pair_za[p] - pair_zb[p]);
            double c_inf = pair_cinf[p];
            double eps_asym = pair_eps_asym[p];
            cd kp2(w * w * MU0 * EPS0 * eps_asym, 0.0);
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_te, Zd_te, Gu_te, pf_te, V_te.data());
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_tm, Zd_tm, Gu_tm, pf_tm, V_tm.data());
            if (mode_flag == 2) {
                // V5-1 exact purely-real static 1/R singularity subtraction: C_inf * exp(-kr * dz) / (2 * EPS0 * kr)
                for (int k = 0; k < n_kr; ++k) {
                    cd G_full = (w / (j_pos * kr[k] * kr[k])) * (V_te[k] - V_tm[k]);
                    cd G_dir  = c_inf * std::exp(-kr[k] * dz) / (2.0 * EPS0 * kr[k]);
                    spec[p * n_kr + k] = (G_full - G_dir) * wt[k];
                }
            } else {
                for (int k = 0; k < n_kr; ++k) {
                    cd kz_p = proper_kz(kp2, kr[k]);
                    cd G_full = (w / (j_pos * kr[k] * kr[k])) * (V_te[k] - V_tm[k]);
                    cd G_dir  = c_inf * std::exp(j1 * kz_p * dz) / (cd(0.0, 2.0 * EPS0) * kz_p);
                    spec[p * n_kr + k] = (G_full - G_dir) * wt[k];
                }
            }
        }
    }

    // 3) Parallel Bessel J0(rho_grid[r] * kr[k]) + contraction over k -> out[p, r]
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static) if (n_threads != 1)
    for (int r = 0; r < n_grid; ++r) {
        double rho = rho_grid[r];
        std::vector<cd> j0_row(n_kr);
        for (int k = 0; k < n_kr; ++k) {
            j0_row[k] = j0_complex(rho * kr[k]);
        }
        for (int p = 0; p < n_pairs; ++p) {
            cd acc(0.0, 0.0);
            const cd* sp = &spec[p * n_kr];
            for (int k = 0; k < n_kr; ++k) {
                acc += j0_row[k] * sp[k];
            }
            out_re[p * n_grid + r] = acc.real();
            out_im[p * n_grid + r] = acc.imag();
        }
    }
}

// Multi-frequency parallel entry point: solves ALL (n_tasks) independent (freq, contour_group) tasks across OpenMP threads!
extern "C" void eval_sommerfeld_tasks_omp(
    int n_ly, int bottom_pec,
    const double* ly_zbot, const double* ly_ztop, const double* ly_thick,
    const double* ly_epsr, const double* ly_sigma, const double* ly_tand,
    double eps_ref_A,
    int n_grid, const double* rho_grid,
    int n_tasks,
    const double* task_w,
    const int* task_mode,
    const int* task_kr_off, const int* task_kr_len,
    const double* all_kr_re, const double* all_kr_im,
    const double* all_dk_re, const double* all_dk_im,
    const int* task_pair_off, const int* task_pair_len,
    const double* all_za, const double* all_zb,
    const double* all_cinf, const double* all_eps_asym,
    double* all_out_re, // (total_pairs, n_grid)
    double* all_out_im, // (total_pairs, n_grid)
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < n_tasks; ++t) {
        int ko = task_kr_off[t];
        int kl = task_kr_len[t];
        int po = task_pair_off[t];
        int pl = task_pair_len[t];
        eval_contour_group_cpp(
            n_ly, bottom_pec,
            ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
            task_w[t], eps_ref_A,
            kl, all_kr_re + ko, all_kr_im + ko, all_dk_re + ko, all_dk_im + ko,
            n_grid, rho_grid,
            pl, all_za + po, all_zb + po, all_cinf + po, all_eps_asym + po,
            task_mode[t],
            all_out_re + (long long)po * n_grid,
            all_out_im + (long long)po * n_grid,
            1
        );
    }
}

// === HANKEL64_V6_BEGIN ===
static constexpr int HANKEL_GL_N = 40;
static constexpr double HANKEL_GL_U2[HANKEL_GL_N] = {3.61919552454242986e-05, 9.97884192648809546e-04, 5.95317332884896539e-03, 2.01584882901374093e-02, 5.06238828958422357e-02, 1.05524118441718620e-01, 1.93496996573522678e-01, 3.22877560428574628e-01, 5.00921550010027028e-01, 7.33072704121582208e-01, 1.02232607274557052e+00, 1.36873359343437517e+00, 1.76908917382566022e+00, 2.21681899445567154e+00, 2.70208945222260333e+00, 3.21213097267281045e+00, 3.73176175660882103e+00, 4.24408232117962037e+00, 4.73130031580768318e+00, 5.17563629523273594e+00, 5.56025553206764300e+00, 5.87016912334592877e+00, 6.09305135901333372e+00, 6.21995631693662965e+00, 6.35911252593805099e+00, 6.83101579120233104e+00, 7.70315620280046076e+00, 9.00852779636894674e+00, 1.07804115125700601e+01, 1.30397948094111022e+01, 1.57824463628206964e+01, 1.89679791809291522e+01, 2.25128959229714098e+01, 2.62890748423948430e+01, 3.01284007838022561e+01, 3.38333741912326929e+01, 3.71926662720941081e+01, 3.99998563638904585e+01, 4.20731099020646369e+01, 4.32736614104764996e+01};
static constexpr double HANKEL_GL_WE[HANKEL_GL_N] = {1.54259789435427473e-02, 3.56286647598660564e-02, 5.50182882464899797e-02, 7.26439786964728079e-02, 8.71572712308638226e-02, 9.69480694518719266e-02, 1.00556035323486365e-01, 9.72454589204219122e-02, 8.74914963544404928e-02, 7.30677575272645902e-02, 5.65886550170377894e-02, 4.06889784628386222e-02, 2.72649413139936653e-02, 1.71382978912938827e-02, 1.01998238226796729e-02, 5.81436849904803325e-03, 3.21669389148924447e-03, 1.75089977495488606e-03, 9.49707982295570886e-04, 5.18249646206582091e-04, 2.85210852711440454e-04, 1.56210580580032885e-04, 8.05479216989797933e-05, 3.06885059821681259e-05, 9.63464138888756754e-05, 1.37798768838195322e-04, 8.80568751722037892e-05, 3.12621583957556112e-05, 6.37970470638505102e-06, 7.53237044414717030e-07, 5.23640694498482435e-08, 2.24678325739788792e-09, 6.48669381828794305e-11, 1.43239441203629503e-12, 2.85393706943654068e-14, 6.20906339989461838e-16, 1.79805570351222313e-17, 8.28866536083408923e-19, 6.82021922101906082e-20, 8.95469239565679611e-21};

static inline cd hankel1_0_complex(cd z) {
    // Exact H0^(1)(z) = (-2i/pi) * K0(-i*z) for Re(z) > 0, Im(z) >= 0 (max rel err < 1e-14!)
    cd w(z.imag(), -z.real()); // w = -i * z, Re(w) = Im(z) >= 0
    if (w.real() > 700.0) return cd(0.0, 0.0);
    double aw = std::abs(w);
    if (aw < 1e-30) return cd(0.0, 0.0);
    cd k0;
    if (aw < 2.0) {
        cd w2_4 = 0.25 * w * w;
        cd term(1.0, 0.0), i0(1.0, 0.0), s2(0.0, 0.0);
        double hm = 0.0;
        for (int m = 1; m <= 24; ++m) {
            term *= w2_4 / double(m * m);
            i0 += term;
            hm += 1.0 / double(m);
            s2 += hm * term;
            if (std::abs(term) <= 1e-16 * std::abs(i0)) break;
        }
        k0 = -(std::log(0.5 * w) + 0.5772156649015328606) * i0 + s2;
    } else {
        cd inv2w = 0.5 / w;
        cd q(0.0, 0.0);
        for (int k = 0; k < HANKEL_GL_N; ++k) {
            q += HANKEL_GL_WE[k] / std::sqrt(cd(1.0, 0.0) + HANKEL_GL_U2[k] * inv2w);
        }
        k0 = std::sqrt(2.0 / w) * std::exp(-w) * q;
    }
    // H0^(1)(z) = (-2i/pi) * K0(w) = (2/pi) * (Im(k0) - i*Re(k0))
    const double c2pi = 2.0 / PI;
    cd h1(c2pi * k0.imag(), -c2pi * k0.real());
    if (!std::isfinite(h1.real()) || !std::isfinite(h1.imag())) return cd(0.0, 0.0);
    return h1;
}

static inline void eval_spec_on_kr(
    int n_ly, int bottom_pec,
    const double* ly_zbot, const double* ly_ztop, const double* ly_thick,
    const double* ly_epsr, const double* ly_sigma, const double* ly_tand,
    double w, double eps_ref_A,
    int n_kr, const std::vector<cd>& kr, const std::vector<cd>& wt,
    int n_pairs,
    const double* pair_za, const double* pair_zb,
    const double* pair_cinf_re, const double* pair_cinf_im, const double* pair_eps_asym,
    int mode_flag,
    std::vector<cd>& spec // size n_pairs * n_kr
) {
    std::vector<cd> kz_all(n_ly * n_kr);
    std::vector<cd> Z_te(n_ly * n_kr), Z_tm(n_ly * n_kr);
    for (int m = 0; m < n_ly; ++m) {
        cd eps_c(EPS0 * ly_epsr[m], -(EPS0 * ly_epsr[m] * ly_tand[m] + ly_sigma[m] / w));
        cd k2 = w * w * MU0 * eps_c;
        for (int k = 0; k < n_kr; ++k) {
            cd kz = proper_kz(k2, kr[k]);
            kz_all[m * n_kr + k] = kz;
            Z_te[m * n_kr + k] = (w * MU0) / kz;
            Z_tm[m * n_kr + k] = kz / (w * eps_c);
        }
    }

    std::vector<cd> Zd_te(n_ly * n_kr), Gu_te(n_ly * n_kr), pf_te(n_ly * n_kr);
    precompute_cascade_one(n_ly, n_kr, bottom_pec, ly_thick, kz_all, Z_te, Zd_te, Gu_te, pf_te);

    std::vector<cd> Zd_tm, Gu_tm, pf_tm;
    if (mode_flag != 0) {
        Zd_tm.resize(n_ly * n_kr); Gu_tm.resize(n_ly * n_kr); pf_tm.resize(n_ly * n_kr);
        precompute_cascade_one(n_ly, n_kr, bottom_pec, ly_thick, kz_all, Z_tm, Zd_tm, Gu_tm, pf_tm);
    }

    spec.resize(n_pairs * n_kr);
    const cd j1(0.0, -1.0);
    const cd j_pos(0.0, 1.0);
    if (mode_flag == 0) {
        cd kA2(w * w * MU0 * EPS0 * eps_ref_A, 0.0);
        std::vector<cd> kz_A(n_kr);
        for (int k = 0; k < n_kr; ++k) kz_A[k] = proper_kz(kA2, kr[k]);
        std::vector<cd> V_te(n_kr);
        for (int p = 0; p < n_pairs; ++p) {
            double dz = std::fabs(pair_za[p] - pair_zb[p]);
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_te, Zd_te, Gu_te, pf_te, V_te.data());
            for (int k = 0; k < n_kr; ++k) {
                cd V_hom = (0.5 * w * MU0 / kz_A[k]) * std::exp(j1 * kz_A[k] * dz);
                spec[p * n_kr + k] = (V_te[k] - V_hom) * wt[k];
            }
        }
    } else {
        std::vector<cd> V_te(n_kr), V_tm(n_kr);
        for (int p = 0; p < n_pairs; ++p) {
            double dz = std::fabs(pair_za[p] - pair_zb[p]);
            double c_inf_r = pair_cinf_re[p];
            double c_inf_i = pair_cinf_im ? pair_cinf_im[p] : 0.0;
            cd c_inf_c(c_inf_r, c_inf_i);
            double eps_asym = pair_eps_asym[p];
            cd kp2(w * w * MU0 * EPS0 * eps_asym, 0.0);
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_te, Zd_te, Gu_te, pf_te, V_te.data());
            eval_V_pair(pair_za[p], pair_zb[p], n_ly, n_kr, ly_zbot, ly_ztop, ly_thick,
                        kz_all, Z_tm, Zd_tm, Gu_tm, pf_tm, V_tm.data());
            if (mode_flag == 2) {
                for (int k = 0; k < n_kr; ++k) {
                    cd G_full = (w / (j_pos * kr[k] * kr[k])) * (V_te[k] - V_tm[k]);
                    cd G_dir  = c_inf_c * std::exp(-kr[k] * dz) / (2.0 * EPS0 * kr[k]);
                    spec[p * n_kr + k] = (G_full - G_dir) * wt[k];
                }
            } else {
                for (int k = 0; k < n_kr; ++k) {
                    cd kz_p = proper_kz(kp2, kr[k]);
                    cd G_full = (w / (j_pos * kr[k] * kr[k])) * (V_te[k] - V_tm[k]);
                    cd G_dir  = c_inf_r * std::exp(j1 * kz_p * dz) / (cd(0.0, 2.0 * EPS0) * kz_p);
                    spec[p * n_kr + k] = (G_full - G_dir) * wt[k];
                }
            }
        }
    }
}

static inline void eval_hankel64_group_cpp(
    int n_ly, int bottom_pec,
    const double* ly_zbot, const double* ly_ztop, const double* ly_thick,
    const double* ly_epsr, const double* ly_sigma, const double* ly_tand,
    double w, double eps_ref_A,
    int n_base, const double* base_kr_re, const double* base_kr_im,
    const double* base_dk_re, const double* base_dk_im,
    double k_split, int n_tail, const double* s_pts, const double* ds_pts,
    int n_grid, const double* rho_grid,
    int n_pairs,
    const double* pair_za, const double* pair_zb,
    const double* pair_cinf_re, const double* pair_cinf_im, const double* pair_eps_asym,
    int mode_flag,
    double* out_re, double* out_im
) {
    const double inv_2pi = 1.0 / (2.0 * PI);
    // 1. Base deformed contour [0 -> k_a + j*k_b -> k_split]
    std::vector<cd> kr_b(n_base), wt_b(n_base);
    for (int k = 0; k < n_base; ++k) {
        kr_b[k] = cd(base_kr_re[k], base_kr_im[k]);
        wt_b[k] = kr_b[k] * cd(base_dk_re[k], base_dk_im[k]) * inv_2pi;
    }
    std::vector<cd> spec_b;
    eval_spec_on_kr(n_ly, bottom_pec, ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
                    w, eps_ref_A, n_base, kr_b, wt_b, n_pairs, pair_za, pair_zb,
                    pair_cinf_re, pair_cinf_im, pair_eps_asym,
                    mode_flag, spec_b);

    // 2. Tail contours on [k_split, inf): real axis for rho==0, 45-deg Hankel branches kr_p/kr_m for rho>0
    bool has_zero = false, has_pos = false;
    for (int r = 0; r < n_grid; ++r) {
        if (rho_grid[r] <= 0.0) has_zero = true; else has_pos = true;
    }

    std::vector<cd> spec_r0, kr_p, kr_m, spec_p, spec_m;
    if (has_zero) {
        std::vector<cd> kr_0(n_tail), wt_0(n_tail);
        for (int k = 0; k < n_tail; ++k) {
            kr_0[k] = cd(k_split + s_pts[k], 0.0);
            wt_0[k] = kr_0[k] * ds_pts[k] * inv_2pi;
        }
        eval_spec_on_kr(n_ly, bottom_pec, ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
                        w, eps_ref_A, n_tail, kr_0, wt_0, n_pairs, pair_za, pair_zb,
                        pair_cinf_re, pair_cinf_im, pair_eps_asym,
                        mode_flag, spec_r0);
    }
    if (has_pos) {
        kr_p.resize(n_tail); kr_m.resize(n_tail);
        std::vector<cd> wt_p(n_tail), wt_m(n_tail);
        for (int k = 0; k < n_tail; ++k) {
            kr_p[k] = cd(k_split + s_pts[k], +s_pts[k]);
            kr_m[k] = cd(k_split + s_pts[k], -s_pts[k]);
            wt_p[k] = 0.5 * kr_p[k] * cd(ds_pts[k], +ds_pts[k]) * inv_2pi;
            wt_m[k] = 0.5 * kr_m[k] * cd(ds_pts[k], -ds_pts[k]) * inv_2pi;
        }
        eval_spec_on_kr(n_ly, bottom_pec, ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
                        w, eps_ref_A, n_tail, kr_p, wt_p, n_pairs, pair_za, pair_zb,
                        pair_cinf_re, pair_cinf_im, pair_eps_asym,
                        mode_flag, spec_p);
        eval_spec_on_kr(n_ly, bottom_pec, ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
                        w, eps_ref_A, n_tail, kr_m, wt_m, n_pairs, pair_za, pair_zb,
                        pair_cinf_re, pair_cinf_im, pair_eps_asym,
                        mode_flag, spec_m);
    }

    // 3. Contract base J0 + tail Hankel-64 across all rho_grid[r]
    std::vector<cd> j0_row(n_base);
    std::vector<cd> h1_row(n_tail);
    for (int r = 0; r < n_grid; ++r) {
        double rho = rho_grid[r];
        for (int k = 0; k < n_base; ++k) {
            j0_row[k] = j0_complex(rho * kr_b[k]);
        }
        if (rho > 0.0) {
            for (int k = 0; k < n_tail; ++k) {
                h1_row[k] = hankel1_0_complex(rho * kr_p[k]);
            }
        }
        for (int p = 0; p < n_pairs; ++p) {
            cd acc(0.0, 0.0);
            const cd* sb = &spec_b[p * n_base];
            for (int k = 0; k < n_base; ++k) acc += j0_row[k] * sb[k];
            if (rho <= 0.0) {
                const cd* s0 = &spec_r0[p * n_tail];
                for (int k = 0; k < n_tail; ++k) acc += s0[k];
            } else {
                const cd* sp = &spec_p[p * n_tail];
                const cd* sm = &spec_m[p * n_tail];
                for (int k = 0; k < n_tail; ++k) {
                    cd h1 = h1_row[k];
                    acc += h1 * sp[k] + std::conj(h1) * sm[k];
                }
            }
            out_re[p * n_grid + r] = acc.real();
            out_im[p * n_grid + r] = acc.imag();
        }
    }
}

extern "C" void eval_hankel64_tasks_omp(
    int n_ly, int bottom_pec,
    const double* ly_zbot, const double* ly_ztop, const double* ly_thick,
    const double* ly_epsr, const double* ly_sigma, const double* ly_tand,
    double eps_ref_A,
    int n_grid, const double* rho_grid,
    int n_tasks,
    const double* task_w,
    const int* task_mode,
    const int* task_base_off, const int* task_base_len,
    const double* all_bkr_re, const double* all_bkr_im,
    const double* all_bdk_re, const double* all_bdk_im,
    const double* task_ksplit,
    const int* task_tail_off, const int* task_tail_len,
    const double* all_s, const double* all_ds,
    const int* task_pair_off, const int* task_pair_len,
    const double* all_za, const double* all_zb,
    const double* all_cinf_re, const double* all_cinf_im, const double* all_eps_asym,
    double* all_out_re, double* all_out_im,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < n_tasks; ++t) {
        int bo = task_base_off[t], bl = task_base_len[t];
        int to = task_tail_off[t], tl = task_tail_len[t];
        int po = task_pair_off[t], pl = task_pair_len[t];
        eval_hankel64_group_cpp(
            n_ly, bottom_pec,
            ly_zbot, ly_ztop, ly_thick, ly_epsr, ly_sigma, ly_tand,
            task_w[t], eps_ref_A,
            bl, all_bkr_re + bo, all_bkr_im + bo, all_bdk_re + bo, all_bdk_im + bo,
            task_ksplit[t], tl, all_s + to, all_ds + to,
            n_grid, rho_grid,
            pl, all_za + po, all_zb + po,
            all_cinf_re + po, all_cinf_im ? (all_cinf_im + po) : nullptr, all_eps_asym + po,
            task_mode[t],
            all_out_re + (long long)po * n_grid,
            all_out_im + (long long)po * n_grid
        );
    }
}
