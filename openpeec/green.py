"""
Exact Arbitrary N-Layer Full-Wave Sommerfeld Green's Functions (Michalski & Zheng 1990, IEEE TAP).

Handles real multi-layer foundry BEOL stackups (up to 70+ layers: HR-Si, trap-rich, BOX, low-k IMD,
SiN etch-stop, passivation, air) using overflow-proof reflection-coefficient cascading.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import ctypes
import math
import os
from typing import Dict, List, Optional, Tuple
from scipy.interpolate import CubicSpline
from scipy.special import jv, hankel1, hankel2, roots_legendre

MU0 = 4.0 * np.pi * 1e-7
EPS0 = 8.8541878128e-12


@dataclass
class DielectricLayer:
    z_bot: float      # m (bottom coordinate; layer 0 starts at 0.0)
    z_top: float      # m (top coordinate; top air layer has np.inf)
    thick: float      # m (np.inf for unbounded layer)
    eps_r: float
    sigma: float = 0.0
    tan_delta: float = 0.0


def _proper_kz(k2: complex, kr: np.ndarray) -> np.ndarray:
    kz = np.sqrt(k2 - kr * kr + 0j)
    flip = (np.imag(kz) > 0.0) | ((np.imag(kz) == 0.0) & (np.real(kz) < 0.0))
    return np.where(flip, -kz, kz)


class NLayerGreen:
    """
    Exact N-layer planar stratified media Green's function evaluator.
    Layers are ordered from bottom (index 0, backed by PEC or INF at z=0) to top (index N-1, infinite air).
    """

    def __init__(self, layers: List[DielectricLayer], bottom_bc: str = "PEC"):
        # Merge adjacent identical layers for speed without changing physics
        merged: List[DielectricLayer] = []
        for ly in layers:
            if merged and np.isfinite(merged[-1].thick) and np.isfinite(ly.thick):
                prev = merged[-1]
                if (abs(prev.eps_r - ly.eps_r) < 1e-4 and
                    abs(prev.sigma - ly.sigma) < 1e-6 * max(1.0, abs(ly.sigma)) and
                    abs(prev.tan_delta - ly.tan_delta) < 1e-5):
                    merged[-1] = DielectricLayer(
                        prev.z_bot, ly.z_top, prev.thick + ly.thick,
                        prev.eps_r, prev.sigma, prev.tan_delta,
                    )
                    continue
            merged.append(ly)

        # Ensure top layer is infinite air
        if np.isfinite(merged[-1].thick):
            z_last = merged[-1].z_top
            merged.append(DielectricLayer(z_last, np.inf, np.inf, 1.0, 0.0, 0.0))

        self.layers = merged
        self.bottom_bc = bottom_bc
        self.eps_max = max(ly.eps_r for ly in self.layers)

        self._gl_x1, self._gl_w1 = roots_legendre(36)
        self._gl_x2, self._gl_w2 = roots_legendre(36)
        self._gl_x3, self._gl_w3 = roots_legendre(88)
        self._gl_xt, self._gl_wt = roots_legendre(64)

    def locate_layer(self, z: float) -> int:
        for idx, ly in enumerate(self.layers):
            if ly.z_bot - 1e-12 <= z <= ly.z_top + 1e-12:
                # If on exact boundary between two finite layers, prefer the upper one if z > z_bot
                if idx + 1 < len(self.layers) and abs(z - ly.z_top) < 1e-12 and np.isfinite(self.layers[idx + 1].thick):
                    continue
                return idx
        return len(self.layers) - 1

    def eps_at(self, z: float) -> float:
        return self.layers[self.locate_layer(z)].eps_r

    def complex_eps_r(self, layer_idx: int, freq_hz: float) -> complex:
        """Exact frequency-dependent complex relative permittivity eps_r*(1 - j*tan_d) - j*sigma/(w*EPS0)."""
        ly = self.layers[layer_idx]
        if ly.tan_delta == 0.0 and ly.sigma == 0.0:
            return complex(ly.eps_r, 0.0)
        w = 2.0 * np.pi * max(float(freq_hz), 1.0)
        return complex(ly.eps_r, -(ly.eps_r * ly.tan_delta + ly.sigma / (w * EPS0)))

    def _build_base_contour_hankel(self, w: float, rho_max: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        P1-1: Numerically stable base Sommerfeld contour [0 -> k_a + j*k_b -> 2*k_a] paired with
        the 45-deg Hankel tail on [2*k_a, inf):
          1. Excludes conductive k_lossy from k_a (the lower 45-deg ray k_- = (2*k_a + s) - j*s
             satisfies Re(k_-^2) > k_diel^2 for all s >= 0 regardless of substrate sigma).
          2. Dynamically caps k_b <= 3.0 / max(rho_max, 1e-6) so exp(rho * k_b) <= e^3 ~ 20,
             preventing J0(rho * kr) exponential blowup & cancellation at high freq / large rho.
          3. Adaptively subdivides each triangle leg into composite 36-pt Gauss-Legendre panels
             whenever rho_max * k_a or k_a / k_b is large, eliminating high-freq undersampling.
        """
        k0 = w * np.sqrt(MU0 * EPS0)
        k_diel = k0 * np.sqrt(self.eps_max)
        k_a = max(1.3 * k_diel, 200.0)
        rho_eff = max(float(rho_max), 1.0e-6)
        k_b = min(0.25 * k_a, 4000.0, 3.0 / rho_eff)
        k_b = max(k_b, 1.0e-6)
        k_split = 2.0 * k_a

        n_sub_osc = int(np.ceil((rho_eff * k_a) / 14.0))
        n_sub_pole = int(np.ceil((k_a / max(k_b, 1.0e-3)) / 10.0))
        n_sub = max(1, min(32, max(n_sub_osc, n_sub_pole)))

        p0, p1, p2 = 0.0 + 0j, k_a + 1j * k_b, k_split + 0j
        t1 = 0.5 * (self._gl_x1 + 1.0)
        w1 = 0.5 * self._gl_w1
        t2 = 0.5 * (self._gl_x2 + 1.0)
        w2 = 0.5 * self._gl_w2
        if n_sub == 1:
            kr_b = np.concatenate([p0 + (p1 - p0) * t1, p1 + (p2 - p1) * t2])
            dk_b = np.concatenate([(p1 - p0) * w1, (p2 - p1) * w2])
        else:
            kr_parts, dk_parts = [], []
            for a, b, tu, wu in ((p0, p1, t1, w1), (p1, p2, t2, w2)):
                seg = (b - a) / float(n_sub)
                for s_i in range(n_sub):
                    pa = a + s_i * seg
                    kr_parts.append(pa + seg * tu)
                    dk_parts.append(seg * wu)
            kr_b = np.concatenate(kr_parts)
            dk_b = np.concatenate(dk_parts)
        return kr_b, dk_b, float(k_split)

    def _build_contour(self, w: float, z_tail_scale: float, rho_max: float = 0.0):
        kr_b, dk_b, k_split = self._build_base_contour_hankel(w, rho_max=rho_max)
        k_a = 0.5 * k_split
        k_max = max(22.0 / max(z_tail_scale, 1.5e-6), 20.0 * k_a)
        s0 = max(k_split, 0.25 / max(z_tail_scale, 1.5e-6))
        u_max = np.log(1.0 + (k_max - k_split) / s0)
        u3 = 0.5 * (self._gl_x3 + 1.0) * u_max
        du3 = 0.5 * u_max * self._gl_w3
        kr3 = (k_split + s0 * (np.exp(u3) - 1.0)) + 0j
        dk3 = s0 * np.exp(u3) * du3
        return np.concatenate([kr_b, kr3]), np.concatenate([dk_b, dk3])

    def _tl_voltage_green(self, w: float, z: float, zp: float, kr: np.ndarray, mode: str) -> np.ndarray:
        """
        Exact N-layer transmission-line voltage Green's function V_i(z, zp; kr)
        for a unit shunt current source I=1 at zp (mode = 'TE' or 'TM').
        Overflow-proof reflection coefficient cascading across all N layers!
        """
        # Symmetry: V_i(z, zp) == V_i(zp, z), ensure zp <= z
        if z < zp:
            z, zp = zp, z

        n_ly = len(self.layers)
        n_kr = len(kr)
        kz_list = []
        Z_list = []
        for ly in self.layers:
            eps_c = EPS0 * ly.eps_r * (1.0 - 1j * ly.tan_delta) - 1j * ly.sigma / w
            k2 = w * w * MU0 * eps_c
            kz = _proper_kz(k2, kr)
            kz_list.append(kz)
            if mode == "TE":
                Z_list.append((w * MU0) / kz)
            else:
                Z_list.append(kz / (w * eps_c))

        # Locate source layer s_src (at zp) and observation layer s_obs (at z >= zp)
        s_src = self.locate_layer(zp)
        s_obs = self.locate_layer(z)

        # 1. Cascade input impedance Z_down looking DOWN from each interface z_top[m] for m < s_src
        # Start at bottom of layer 0 (z = 0)
        if self.bottom_bc == "PEC":
            Z_in = np.zeros(n_kr, dtype=np.complex128)
        else:
            Z_in = Z_list[0].copy()

        for m in range(s_src):
            Zm = Z_list[m]
            dm = self.layers[m].thick
            if np.isfinite(dm):
                G = (Z_in - Zm) / (Z_in + Zm)
                G_top = G * np.exp(-2j * kz_list[m] * dm)
                Z_in = Zm * (1.0 + G_top) / (1.0 - G_top)
            else:
                Z_in = Zm.copy()
        # Now Z_in is the impedance looking DOWN at the bottom boundary of s_src (z_bot[s_src])
        Z_s = Z_list[s_src]
        if np.isfinite(self.layers[s_src].z_bot):
            Gd_src_bot = (Z_in - Z_s) / (Z_in + Z_s)
            # Reflection looking DOWN from zp inside s_src
            dz_down = zp - self.layers[s_src].z_bot
            Gd_at_zp = Gd_src_bot * np.exp(-2j * kz_list[s_src] * dz_down)
            Z_down_zp = Z_s * (1.0 + Gd_at_zp) / (1.0 - Gd_at_zp)
        else:
            Z_down_zp = Z_s.copy()

        # 2. Cascade input impedance Z_up looking UP from top (layer n_ly - 1, infinite air) down to s_src
        # Store reflection coefficient Gu_top[m] looking UP at the TOP boundary of layer m (for m >= s_src)
        Gu_top = {}
        Z_up = Z_list[-1].copy()  # infinite air at top
        for m in range(n_ly - 2, s_src - 1, -1):
            Zm = Z_list[m]
            Gu_m = (Z_up - Zm) / (Z_up + Zm)
            Gu_top[m] = Gu_m
            dm = self.layers[m].thick
            if m > s_src:
                if np.isfinite(dm):
                    Gu_bot = Gu_m * np.exp(-2j * kz_list[m] * dm)
                    Z_up = Zm * (1.0 + Gu_bot) / (1.0 - Gu_bot)
                else:
                    Z_up = Zm.copy()

        # Impedance looking UP from zp inside s_src
        if np.isfinite(self.layers[s_src].z_top):
            dz_up = self.layers[s_src].z_top - zp
            Gu_at_zp = Gu_top[s_src] * np.exp(-2j * kz_list[s_src] * dz_up)
            Z_up_zp = Z_s * (1.0 + Gu_at_zp) / (1.0 - Gu_at_zp)
        else:
            Gu_at_zp = np.zeros(n_kr, dtype=np.complex128)
            Z_up_zp = Z_s.copy()

        # Exact voltage at source plane zp: V(zp) = (Z_down_zp || Z_up_zp)
        V_cur = (Z_down_zp * Z_up_zp) / (Z_down_zp + Z_up_zp)

        # 3. Propagate voltage UPWARD from zp (in s_src) to z (in s_obs >= s_src)!
        # Inside any layer m with reflection Gu_top[m] at z_top[m]:
        #   V(z_hi) / V(z_lo) = exp(-j*kz*(z_hi - z_lo)) * (1 + Gu(z_hi)) / (1 + Gu(z_lo))
        if s_obs == s_src:
            dz = z - zp
            if np.isfinite(self.layers[s_src].z_top):
                Gu_at_z = Gu_top[s_src] * np.exp(-2j * kz_list[s_src] * (self.layers[s_src].z_top - z))
                V_cur = V_cur * np.exp(-1j * kz_list[s_src] * dz) * (1.0 + Gu_at_z) / (1.0 + Gu_at_zp)
            else:
                V_cur = V_cur * np.exp(-1j * kz_list[s_src] * dz)
            return V_cur

        # First propagate from zp to top of s_src
        dz0 = self.layers[s_src].z_top - zp
        V_cur = V_cur * np.exp(-1j * kz_list[s_src] * dz0) * (1.0 + Gu_top[s_src]) / (1.0 + Gu_at_zp)

        # Propagate across full intermediate layers m = s_src + 1 .. s_obs - 1
        for m in range(s_src + 1, s_obs):
            dm = self.layers[m].thick
            Gu_bot_m = Gu_top[m] * np.exp(-2j * kz_list[m] * dm)
            V_cur = V_cur * np.exp(-1j * kz_list[m] * dm) * (1.0 + Gu_top[m]) / (1.0 + Gu_bot_m)

        # Finally propagate from bottom of s_obs to z
        dz_last = z - self.layers[s_obs].z_bot
        if np.isfinite(self.layers[s_obs].thick):
            dm_obs = self.layers[s_obs].thick
            Gu_bot_obs = Gu_top[s_obs] * np.exp(-2j * kz_list[s_obs] * dm_obs)
            Gu_at_z = Gu_top[s_obs] * np.exp(-2j * kz_list[s_obs] * (self.layers[s_obs].z_top - z))
            V_cur = V_cur * np.exp(-1j * kz_list[s_obs] * dz_last) * (1.0 + Gu_at_z) / (1.0 + Gu_bot_obs)
        else:
            V_cur = V_cur * np.exp(-1j * kz_list[s_obs] * dz_last)

        return V_cur

    def evaluate_reflected_table(
        self,
        freq_hz: float,
        z: float,
        zp: float,
        rho_grid: np.ndarray,
        eps_ref_phi: float,
        eps_ref_A: float = 1.0,
    ):
        """
        Evaluate exact N-layer Sommerfeld reflected remainders relative to homogeneous references:
          - delta_jwGA(rho) : full j*w*G_A^{xx} minus homogeneous(eps_ref_A) direct term
          - delta_Gphi(rho) : full G_phi minus homogeneous(eps_ref_phi) direct term
        """
        w = 2.0 * np.pi * max(freq_hz, 1.0)
        # Estimate shortest distance to nearest dielectric interface for tail cutoff
        s1, s2 = self.locate_layer(z), self.locate_layer(zp)
        dz_sep = abs(z - zp)
        z_tail = max(dz_sep, 2.0e-6)
        rho_max = float(np.max(rho_grid)) if len(rho_grid) > 0 else 0.0
        kr, dk = self._build_contour(w, z_tail, rho_max=rho_max)

        V_te = self._tl_voltage_green(w, z, zp, kr, "TE")
        V_tm = self._tl_voltage_green(w, z, zp, kr, "TM")

        # Subtract homogeneous direct term for TE (with eps_ref_A)
        kA_2 = w * w * MU0 * EPS0 * eps_ref_A
        kz_A = _proper_kz(kA_2, kr)
        V_te_hom = (0.5 * w * MU0 / kz_A) * np.exp(-1j * kz_A * dz_sep)
        dV_te = V_te - V_te_hom

        # Subtract homogeneous direct term for G_phi (with eps_ref_phi)
        eps_p_c = EPS0 * eps_ref_phi + 0j
        kp_2 = w * w * MU0 * eps_p_c
        kz_p = _proper_kz(kp_2, kr)
        G_phi_full = (w / (1j * kr * kr)) * (V_te - V_tm)
        G_phi_hom = np.exp(-1j * kz_p * dz_sep) / (2j * eps_p_c * kz_p)
        dG_phi = G_phi_full - G_phi_hom

        # Analytically extract quasi-static reflection from top passivation->air interface if close to top!
        z_ox_top = self.layers[-1].z_bot  # boundary to infinite air
        extracted_air = False
        if z < z_ox_top and zp < z_ox_top and (2.0 * z_ox_top - z - zp) < 4.0e-6 and s1 == s2 and s1 == len(self.layers) - 2:
            eps_top_ox = EPS0 * self.layers[s1].eps_r
            gamma_air = (eps_top_ox - EPS0 * self.layers[-1].eps_r) / (eps_top_ox + EPS0 * self.layers[-1].eps_r)
            kz_top = _proper_kz(w * w * MU0 * eps_top_ox, kr)
            g_air1_spec = gamma_air * np.exp(-1j * kz_top * (2.0 * z_ox_top - z - zp)) / (2j * eps_top_ox * kz_top)
            dG_phi = dG_phi - g_air1_spec
            extracted_air = True

        J0 = jv(0, rho_grid[:, None] * kr[None, :])
        wt = (kr * dk) / (2.0 * np.pi)
        delta_jwGA = J0 @ (dV_te * wt)
        delta_Gphi = J0 @ (dG_phi * wt)

        if extracted_air:
            eps_top_ox = EPS0 * self.layers[s1].eps_r
            gamma_air = (eps_top_ox - EPS0 * self.layers[-1].eps_r) / (eps_top_ox + EPS0 * self.layers[-1].eps_r)
            k_top = w * np.sqrt(MU0 * eps_top_ox)
            r_top = np.sqrt(rho_grid * rho_grid + (2.0 * z_ox_top - z - zp) ** 2)
            delta_Gphi = delta_Gphi + gamma_air * np.exp(-1j * k_top * r_top) / (4.0 * np.pi * eps_top_ox * r_top)

        return delta_jwGA, delta_Gphi



    def exact_c_inf(self, z: float, zp: float, freq_hz: Optional[float] = None):
        """
        Exact reciprocal k_rho -> infinity static asymptotic coefficient C_inf(z, zp; omega) such that:
            G_phi_full(k_rho; z, zp) ~ C_inf(z, zp; omega) * exp(-k_rho * |z - zp|) / (2 * EPS0 * k_rho)
        Handles exact-on-interface heights and arbitrary N-layer dielectric crossings!
        - When `freq_hz is None`: returns real lossless float (backward compatible).
        - When `freq_hz is not None` (P1-2): uses complex permittivity eps_r*(1-j*tan_d) - j*sigma/(w*EPS0)
          and returns complex, ensuring Im(dG_phi) decays to 0 as k_rho -> inf in lossy layers!
        """
        tol = 2e-9
        z1, z2 = (z, zp) if z <= zp else (zp, z)
        n_ly = len(self.layers)
        use_complex = freq_hz is not None
        if use_complex:
            eps_list = [self.complex_eps_r(m, float(freq_hz)) for m in range(n_ly)]
        else:
            eps_list = [float(ly.eps_r) for ly in self.layers]

        def _iface_pair(zv: float):
            """If zv is within tol of interface between layer m and m+1, return (m, m+1), else None."""
            for m in range(n_ly - 1):
                if abs(zv - self.layers[m].z_top) <= tol:
                    return (m, m + 1)
            return None

        if abs(z2 - z1) <= tol:
            ip = _iface_pair(z1)
            if ip is not None:
                e_lo = eps_list[ip[0]]
                e_hi = eps_list[ip[1]]
                val = 2.0 / (e_lo + e_hi)
                return complex(val) if use_complex else float(val)
            s = self.locate_layer(z1)
            val = 1.0 / eps_list[s]
            return complex(val) if use_complex else float(val)

        # z1 < z2: propagate upward from z1 to z2 using exact static TM transmission 2*eps_m/(eps_m + eps_{m+1})
        ip1 = _iface_pair(z1)
        if ip1 is not None:
            e_lo, e_hi = eps_list[ip1[0]], eps_list[ip1[1]]
            c_val = 2.0 / (e_lo + e_hi)
            cur_layer = ip1[1]
        else:
            cur_layer = self.locate_layer(z1)
            c_val = 1.0 / eps_list[cur_layer]

        ip2 = _iface_pair(z2)
        if ip2 is not None:
            target_layer = ip2[0]
        else:
            target_layer = self.locate_layer(z2)

        for m in range(cur_layer, target_layer):
            em = eps_list[m]
            en = eps_list[m + 1]
            c_val *= (2.0 * em) / (em + en)

        if ip2 is not None:
            em = eps_list[ip2[0]]
            en = eps_list[ip2[1]]
            c_val *= (2.0 * em) / (em + en)

        return complex(c_val) if use_complex else float(c_val)

    def exact_c_inf_complex(self, z: float, zp: float, freq_hz: float) -> complex:
        """Convenience wrapper returning frequency-dependent complex C_inf(z, zp; omega)."""
        return complex(self.exact_c_inf(z, zp, freq_hz=max(float(freq_hz), 1.0)))

    def _build_contour_multiscale(self, w: float, z_tail: float, k_hi: float = 1.2e8, rho_max: float = 0.0):
        """Base deformed Sommerfeld contour + log-spaced high-kr real-axis tail to resolve thin (~0.02 um) SiN layers."""
        kr_base, dk_base = self._build_contour(w, z_tail, rho_max=rho_max)
        k_end = float(np.real(kr_base[-1]))
        if k_hi <= k_end * 1.15:
            return kr_base, dk_base
        # 40-point Gauss-Legendre in u = ln(k_rho) from k_end to k_hi
        n_hi = 180
        xg, wg = np.polynomial.legendre.leggauss(n_hi)
        u0, u1 = np.log(k_end), np.log(k_hi)
        u = 0.5 * (u1 - u0) * xg + 0.5 * (u1 + u0)
        du = 0.5 * (u1 - u0) * wg
        kr_hi = np.exp(u) + 0j
        dk_hi = kr_hi * du
        return np.concatenate([kr_base, kr_hi]), np.concatenate([dk_base, dk_hi])

    def evaluate_reflected_table_exact(
        self,
        freq_hz: float,
        z: float,
        zp: float,
        rho_grid: np.ndarray,
        eps_ref_A: float = 1.0,
        static_direct: bool = True,
        use_hankel_tail: bool = True,
    ):
        """
        Evaluate exact N-layer Sommerfeld remainders using the EXACT pair-specific asymptotic
        coefficient C_inf(z, zp) so that dG_phi(k_rho) ALWAYS decays exponentially to 0 as k_rho -> inf.

        V6 Upgrade (use_hankel_tail=True, default):
          - Base deformed contour [0 -> k_a + j*k_b -> 2*k_a] explicitly encloses all dielectric &
            conductive substrate complex wavenumbers (k_lossy).
          - For ALL k_rho in [2*k_a, inf):
              * rho == 0: 64-pt exponential real-axis GL (zero oscillation).
              * rho > 0 : exact 45-deg deformed diagonal Hankel contour k_+ = 2*k_a + s*(1+i) [H0^(1)]
                          and k_- = 2*k_a + s*(1-i) [H0^(2)], where BOTH exp(-k*d) and H0(k*rho) decay
                          monotonically exponentially -> ZERO Bessel aliasing for arbitrary rho (0..10mm)
                          and arbitrary thin layers (down to 1 nm MIM / SiN etch-stops)!
        Returns: (delta_jwGA, delta_Gphi, c_inf, eps_asym)
        """
        f_eff = max(float(freq_hz), 1.0)
        w = 2.0 * np.pi * f_eff
        for ly in self.layers[:-1]:
            if abs(z - ly.z_top) <= 0.5e-9:
                z = ly.z_top
            if abs(zp - ly.z_top) <= 0.5e-9:
                zp = ly.z_top
        dz_sep = abs(z - zp)
        c_inf = self.exact_c_inf_complex(z, zp, f_eff) if static_direct else complex(self.exact_c_inf(z, zp), 0.0)
        eps_asym = 1.0 / max(c_inf.real, 1e-12)
        kA_2 = w * w * MU0 * EPS0 * eps_ref_A
        rho_max = float(np.max(rho_grid)) if len(rho_grid) > 0 else 0.0

        def _eval_spec(kr_arr):
            vt = self._tl_voltage_green(w, z, zp, kr_arr, "TE")
            vm = self._tl_voltage_green(w, z, zp, kr_arr, "TM")
            kz_a = _proper_kz(kA_2, kr_arr)
            dv_te = vt - (0.5 * w * MU0 / kz_a) * np.exp(-1j * kz_a * dz_sep)
            gp = (w / (1j * kr_arr * kr_arr)) * (vt - vm)
            if static_direct:
                dg_p = gp - c_inf * np.exp(-kr_arr * dz_sep) / (2.0 * EPS0 * kr_arr)
            else:
                kz_p = _proper_kz(w * w * MU0 * EPS0 * eps_asym + 0j, kr_arr)
                dg_p = gp - c_inf.real * np.exp(-1j * kz_p * dz_sep) / (2j * EPS0 * kz_p)
            return dv_te, dg_p

        if not use_hankel_tail:
            z_tail = max(dz_sep, 1.5e-6)
            k_hi = min(1.5e8, max(2.5e7, 22.0 / max(dz_sep, 0.15e-6)))
            kr, dk = self._build_contour_multiscale(w, z_tail, k_hi=k_hi, rho_max=rho_max)
            dV_te, dG_phi = _eval_spec(kr)
            J0 = jv(0, rho_grid[:, None] * kr[None, :])
            wt = (kr * dk) / (2.0 * np.pi)
            return J0 @ (dV_te * wt), J0 @ (dG_phi * wt), c_inf, eps_asym

        # 1. P1-1 Deformed low-kr base contour [0 -> k_a + j*k_b -> 2*k_a] (rho-bounded k_b + adaptive GL!)
        kr_b, dk_b, k_split = self._build_base_contour_hankel(w, rho_max=rho_max)

        dv_b, dg_b = _eval_spec(kr_b)
        J0_b = jv(0, rho_grid[:, None] * kr_b[None, :])
        wt_b = (kr_b * dk_b) / (2.0 * np.pi)
        delta_jwGA = J0_b @ (dv_b * wt_b)
        delta_Gphi = J0_b @ (dg_b * wt_b)

        # 2. Exact Deformed-Diagonal Hankel Tail for k_rho in [2*k_a, inf)
        s0 = max(k_split, 500.0)
        s_max = min(2.0e10, max(4.0e8, 30.0 / max(dz_sep, 0.001e-6)))
        u_max = np.log(1.0 + s_max / s0)
        u_s = 0.5 * (self._gl_xt + 1.0) * u_max
        du_s = 0.5 * u_max * self._gl_wt
        s_pts = s0 * (np.exp(u_s) - 1.0)
        ds_pts = s0 * np.exp(u_s) * du_s

        nz = rho_grid > 0.0
        if np.any(~nz):
            kr_r0 = k_split + s_pts + 0j
            dv0, dg0 = _eval_spec(kr_r0)
            w0 = (kr_r0 * ds_pts) / (2.0 * np.pi)
            delta_jwGA[~nz] += np.sum(dv0 * w0)
            delta_Gphi[~nz] += np.sum(dg0 * w0)
        if np.any(nz):
            kr_p = k_split + s_pts * (1.0 + 1j)
            dk_p = ds_pts * (1.0 + 1j)
            kr_m = k_split + s_pts * (1.0 - 1j)
            dk_m = ds_pts * (1.0 - 1j)
            dv_p, dg_p = _eval_spec(kr_p)
            dv_m, dg_m = _eval_spec(kr_m)
            H1 = hankel1(0, rho_grid[nz, None] * kr_p[None, :])
            H2 = hankel2(0, rho_grid[nz, None] * kr_m[None, :])
            H1 = np.where(np.isfinite(H1), H1, 0.0)
            H2 = np.where(np.isfinite(H2), H2, 0.0)
            delta_jwGA[nz] += 0.5 * (H1 @ (dv_p * kr_p * dk_p) + H2 @ (dv_m * kr_m * dk_m)) / (2.0 * np.pi)
            delta_Gphi[nz] += 0.5 * (H1 @ (dg_p * kr_p * dk_p) + H2 @ (dg_m * kr_m * dk_m)) / (2.0 * np.pi)

        return delta_jwGA, delta_Gphi, c_inf, eps_asym

# ============================================================================
# GIL-Free Multi-Frequency C++/OpenMP Green Table Batch Evaluator & Splines
# ============================================================================

from ._kernels import load_kernel as _load_kernel
_GREEN_LIB = _load_kernel("_fast_green")
_dp = ctypes.POINTER(ctypes.c_double)
_ip = ctypes.POINTER(ctypes.c_int)

_GREEN_LIB.eval_hankel64_tasks_omp.argtypes = [
    ctypes.c_int, ctypes.c_int,
    _dp, _dp, _dp, _dp, _dp, _dp,
    ctypes.c_double,
    ctypes.c_int, _dp,
    ctypes.c_int,
    _dp, _ip,
    _ip, _ip,
    _dp, _dp, _dp, _dp,
    _dp,
    _ip, _ip, _dp, _dp,
    _ip, _ip,
    _dp, _dp, _dp, _dp, _dp,
    _dp, _dp,
    ctypes.c_int,
]
_GREEN_LIB.eval_hankel64_tasks_omp.restype = None


def batch_eval_green_tables(
    green: NLayerGreen,
    freqs_hz: np.ndarray,
    fil_z_unique: List[float],
    pan_z_unique: List[float],
    rho_grid: np.ndarray,
    n_threads: int = 16,
    eps_ref_A: float = 1.0,
) -> Dict:
    """
    Evaluate ALL (freq, za, zb) Hankel-64 reflected Green's tables in ONE OpenMP C++ call.
    Returns:
      - dga_re, dga_im: (n_f, n_fz, n_fz, n_grid) float64
      - dgp_re, dgp_im: (n_f, n_pz, n_pz, n_grid) float64
      - c_inf_mat:      (n_pz, n_pz) float64
    """
    layers = green.layers
    n_ly = len(layers)
    bottom_pec = 1 if green.bottom_bc == "PEC" else 0
    ly_zbot = np.ascontiguousarray([ly.z_bot for ly in layers], dtype=np.float64)
    ly_ztop = np.ascontiguousarray([ly.z_top for ly in layers], dtype=np.float64)
    ly_thick = np.ascontiguousarray([ly.thick for ly in layers], dtype=np.float64)
    ly_epsr = np.ascontiguousarray([ly.eps_r for ly in layers], dtype=np.float64)
    ly_sigma = np.ascontiguousarray([ly.sigma for ly in layers], dtype=np.float64)
    ly_tand = np.ascontiguousarray([ly.tan_delta for ly in layers], dtype=np.float64)

    rho_grid = np.ascontiguousarray(rho_grid, dtype=np.float64)
    n_grid = len(rho_grid)
    n_f = len(freqs_hz)
    n_fz = len(fil_z_unique)
    n_pz = len(pan_z_unique)

    def _snap(zv: float) -> float:
        for ly in layers[:-1]:
            if abs(zv - ly.z_top) <= 0.5e-9:
                return ly.z_top
        return zv

    ga_h64: Dict[float, list] = {}
    for ia in range(n_fz):
        for ib in range(ia, n_fz):
            za, zb = float(fil_z_unique[ia]), float(fil_z_unique[ib])
            dz_s = abs(za - zb)
            s_max = min(2.0e10, max(4.0e8, 30.0 / max(dz_s, 0.001e-6)))
            s_key = float(f"{s_max:.6e}")
            ga_h64.setdefault(s_key, []).append((ia, ib, za, zb))

    gp_h64: Dict[float, list] = {}
    c_inf_mat = np.zeros((n_pz, n_pz), dtype=np.float64)
    c_inf_re_f = np.zeros((n_f, n_pz, n_pz), dtype=np.float64)
    c_inf_im_f = np.zeros((n_f, n_pz, n_pz), dtype=np.float64)
    for ia in range(n_pz):
        for ib in range(ia, n_pz):
            za = _snap(float(pan_z_unique[ia]))
            zb = _snap(float(pan_z_unique[ib]))
            c_inf_real = float(green.exact_c_inf(za, zb))
            eps_asym = 1.0 / max(c_inf_real, 1e-12)
            c_inf_mat[ia, ib] = c_inf_mat[ib, ia] = c_inf_real
            dz_s = abs(za - zb)
            s_max = min(2.0e10, max(4.0e8, 30.0 / max(dz_s, 0.001e-6)))
            s_key = float(f"{s_max:.6e}")
            gp_h64.setdefault(s_key, []).append((ia, ib, za, zb, eps_asym))

    rho_max_grid = float(np.max(rho_grid)) if n_grid > 0 else 0.0

    task_w, task_mode = [], []
    task_boff, task_blen, task_ksplit, task_toff, task_tlen = [], [], [], [], []
    task_pair_off, task_pair_len = [], []
    bkr_re_ch, bkr_im_ch, bdk_re_ch, bdk_im_ch = [], [], [], []
    s_ch, ds_ch = [], []
    za_list, zb_list, cinf_re_list, cinf_im_list, epsa_list = [], [], [], [], []
    task_meta = []

    b_cur = t_cur = pair_cursor = 0

    for fi, freq_hz in enumerate(freqs_hz):
        f_eff = max(float(freq_hz), 1e3)
        w = 2.0 * np.pi * f_eff
        # P1-1: Unified stable base contour (no k_lossy blowup, rho-bounded k_b, adaptive composite GL)
        kr_b, dk_b, k_split = green._build_base_contour_hankel(w, rho_max=rho_max_grid)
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
            task_w.append(w); task_mode.append(2)  # static_direct=True (P1-2 complex C_inf!)
            task_boff.append(b_off_f); task_blen.append(n_b); task_ksplit.append(k_split)
            task_toff.append(t_off); task_tlen.append(t_len)
            task_pair_off.append(pair_cursor); task_pair_len.append(len(pairs))
            for (ia, ib, za, zb, eps_asym) in pairs:
                c_inf_c = green.exact_c_inf_complex(za, zb, f_eff)
                c_inf_re_f[fi, ia, ib] = c_inf_re_f[fi, ib, ia] = c_inf_c.real
                c_inf_im_f[fi, ia, ib] = c_inf_im_f[fi, ib, ia] = c_inf_c.imag
                za_list.append(za); zb_list.append(zb)
                cinf_re_list.append(c_inf_c.real); cinf_im_list.append(c_inf_c.imag)
                epsa_list.append(eps_asym)
            task_meta.append((fi, 2, pair_cursor, [(ia, ib) for (ia, ib, _, _, _) in pairs]))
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
    all_out_re = np.empty((pair_cursor, n_grid), dtype=np.float64)
    all_out_im = np.empty((pair_cursor, n_grid), dtype=np.float64)

    _GREEN_LIB.eval_hankel64_tasks_omp(
        n_ly, bottom_pec,
        ly_zbot.ctypes.data_as(_dp), ly_ztop.ctypes.data_as(_dp), ly_thick.ctypes.data_as(_dp),
        ly_epsr.ctypes.data_as(_dp), ly_sigma.ctypes.data_as(_dp), ly_tand.ctypes.data_as(_dp),
        float(eps_ref_A),
        n_grid, rho_grid.ctypes.data_as(_dp),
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
        int(n_threads),
    )

    dga_re = np.zeros((n_f, n_fz, n_fz, n_grid), dtype=np.float64)
    dga_im = np.zeros((n_f, n_fz, n_fz, n_grid), dtype=np.float64)
    dgp_re = np.zeros((n_f, n_pz, n_pz, n_grid), dtype=np.float64)
    dgp_im = np.zeros((n_f, n_pz, n_pz, n_grid), dtype=np.float64)

    for fi, mode, p0_idx, pair_ij in task_meta:
        for k, (ia, ib) in enumerate(pair_ij):
            re_v = all_out_re[p0_idx + k]
            im_v = all_out_im[p0_idx + k]
            if mode == 0:
                dga_re[fi, ia, ib] = dga_re[fi, ib, ia] = re_v
                dga_im[fi, ia, ib] = dga_im[fi, ib, ia] = im_v
            else:
                dgp_re[fi, ia, ib] = dgp_re[fi, ib, ia] = re_v
                dgp_im[fi, ia, ib] = dgp_im[fi, ib, ia] = im_v

    return {
        "rho_grid": rho_grid,
        "dga_re": dga_re,
        "dga_im": dga_im,
        "dgp_re": dgp_re,
        "dgp_im": dgp_im,
        "c_inf_mat": c_inf_mat,
        "c_inf_re": c_inf_re_f,
        "c_inf_im": c_inf_im_f,
    }


def build_cubic_spline_coeffs(rho_grid: np.ndarray, tabs: np.ndarray) -> np.ndarray:
    """
    Build CubicSpline polynomial coefficients for a batch of tables shaped (..., n_grid).
    Returns contiguous float64 array shaped (..., n_grid - 1, 4) where coeffs[..., idx, :] = [c3, c2, c1, c0]
    so val(x) = ((c3*dx + c2)*dx + c1)*dx + c0 with dx = x - rho_grid[idx].
    """
    orig_shape = tabs.shape[:-1]
    n_g = tabs.shape[-1]
    flat = tabs.reshape(-1, n_g)
    cs = CubicSpline(rho_grid, flat, axis=1)
    # cs.c has shape (4, n_g - 1, batch) -> transpose to (batch, n_g - 1, 4)
    c = np.ascontiguousarray(np.transpose(cs.c, (2, 1, 0)), dtype=np.float64)
    return c.reshape(*orig_shape, n_g - 1, 4)


def compute_required_rho_max(
    p_centers: Optional[np.ndarray] = None,
    p_lu: Optional[np.ndarray] = None,
    p_lv: Optional[np.ndarray] = None,
    fil_p0: Optional[np.ndarray] = None,
    fil_p1: Optional[np.ndarray] = None,
    fil_mid: Optional[np.ndarray] = None,
    extra_xy: Optional[np.ndarray] = None,
    cell_req: Optional[np.ndarray] = None,
    min_rho_max: float = 1.0e-6,
    safety_factor: float = 1.05,
    pad_m: float = 1.0e-6,
) -> float:
    """
    Compute a mathematically safe upper bound `rho_max` (meters) for radial Green's
    function tables covering ALL kernel lookup distances:
      1. Center-to-center / endpoint-to-endpoint horizontal separations;
      2. Self-panel & coaxial Ghosh quadrature span `sqrt(len_u^2 + len_v^2)`;
      3. Near-panel Gauss-Legendre quadrature span `rho_cc + 0.5*(d_i + d_j)`;
      4. Full-chip MBF monopole effective radii `hypot(rho_cc, cell_req)`;
      5. Any solver-specific lower bound (e.g. FMM M2L Chebyshev diameter `1.45*L0`).

    Guarantees no native C++/CUDA kernel ever clamps a panel self-term or near-field
    quadrature query to `rho_grid[-1]` (preventing negative electrostatic self terms).
    """
    xy_chunks: List[np.ndarray] = []
    for arr in (p_centers, fil_p0, fil_p1, fil_mid, extra_xy):
        if arr is not None:
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim == 2 and a.shape[0] > 0 and a.shape[1] >= 2:
                xy_chunks.append(a[:, :2])

    max_pair = 0.0
    if xy_chunks:
        all_xy = np.vstack(xy_chunks)
        if len(all_xy) >= 2:
            if len(all_xy) <= 256:
                dx = all_xy[:, 0:1] - all_xy[None, :, 0]
                dy = all_xy[:, 1:2] - all_xy[None, :, 1]
                max_pair = float(np.max(np.hypot(dx, dy)))
            else:
                try:
                    from scipy.spatial import ConvexHull
                    hp = all_xy[ConvexHull(all_xy).vertices]
                    max_pair = float(np.max(np.hypot(hp[:, 0:1] - hp[None, :, 0], hp[:, 1:2] - hp[None, :, 1])))
                except Exception:
                    max_pair = math.hypot(float(np.ptp(all_xy[:, 0])), float(np.ptp(all_xy[:, 1])))

    max_panel_diag = 0.0
    if p_lu is not None and p_lv is not None:
        lu_a = np.asarray(p_lu, dtype=np.float64)
        lv_a = np.asarray(p_lv, dtype=np.float64)
        if lu_a.size > 0 and lv_a.size > 0:
            max_panel_diag = float(np.max(np.hypot(lu_a, lv_a)))

    rho_need = max(max_pair + max_panel_diag, max_panel_diag * 1.15)
    if cell_req is not None:
        cr_a = np.asarray(cell_req, dtype=np.float64)
        if cr_a.size > 0:
            max_creq = float(np.max(cr_a))
            if max_creq > 0.0:
                rho_need = max(rho_need, math.hypot(max_pair, max_creq) + 0.5 * max_panel_diag)

    return float(max(rho_need * float(safety_factor) + float(pad_m), float(min_rho_max), 1.0e-6))


def build_green_rho_grid(
    rho_max: float,
    *,
    r_start: float = 0.0005e-6,
    n_near: int = 72,
    n_mid: int = 56,
) -> np.ndarray:
    """
    Build a strictly monotonically increasing 3-segment radial grid `[0.0, ..., rho_max]`
    with sub-nm near resolution, smooth geometric mid-zone, and <= 8 um far spacing.
    """
    r_lo = max(float(r_start), 1.0e-12)
    rmax = max(float(rho_max), max(20.0 * r_lo, 1.0e-6))
    r1_end = min(4.0e-6, 0.25 * rmax)
    r_lo = min(r_lo, 0.1 * r1_end)
    r_z1 = np.geomspace(r_lo, r1_end, int(n_near))
    if rmax > 16.0e-6:
        r2_end = min(80.0e-6, 0.50 * rmax)
        if r2_end > r1_end * 1.25:
            r_z2 = np.geomspace(r_z1[-1], r2_end, int(n_mid))[1:]
            n_far = max(128, min(384, int(math.ceil((rmax - r_z2[-1]) / 8.0e-6)) + 1))
            r_z3 = np.linspace(r_z2[-1], rmax, n_far)[1:]
            grid = np.concatenate([[0.0], r_z1, r_z2, r_z3])
            return np.ascontiguousarray(grid, dtype=np.float64)
    n_far = max(96, min(256, int(math.ceil((rmax - r_z1[-1]) / 4.0e-6)) + 1))
    r_far = np.linspace(r_z1[-1], rmax, n_far)[1:]
    grid = np.concatenate([[0.0], r_z1, r_far])
    return np.ascontiguousarray(grid, dtype=np.float64)
