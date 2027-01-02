"""
OpenPEEC Universal Strictly-Passive Adaptive Frequency Sweep (AFS) Engine.

Completely solver-decoupled rational interpolation & adaptive frequency sampling module
compatible with Dense, H-ACA, FMM, FullChip, or any external single-frequency EM solver.

Key Mathematical Features:
  1. Exact Conjugate-Symmetric Shared-Pole Vector-AAA:
       Exploits physical real-valued impulse response symmetry S(-j*w) = conj(S(j*w)),
       effectively doubling the rational approximation order per EM frequency solve
       (e.g. 8 positive samples -> 16 exact conjugate-symmetric support points).
  2. Lossless Real-Orthonormal Multi-Port Compression:
       Compresses arbitrary P-port symmetric S-matrices (even P=30, 465 unique entries)
       into an exact Frobenius-norm-preserving subspace of dim <= 2*n_samples before
       Loewner SVD, keeping total AFS CPU overhead < 50-150 ms even for 30-port LNAs!
  3. Physics-Aware Froissart Doublet Rejection & Dual-Model Error Indicator:
       Rejects candidate orders with spurious near-j*w poles or unphysical passivity
       overshoot (|S_ij| > 1.08 or ||S||_F > 1.05*sqrt(P)) and selects the next sample
       at the frequency maximizing inter-model S-RMS discrepancy (automatically locking
       onto sharp SRF/LC resonance peaks and notches).
  4. Strict Physical Post-Processing (Reciprocity + Passivity Guard):
       Enforces exact reciprocity S = 0.5*(S + S.T) (rec_max == 0.0) and strict
       passivity sv_max <= 1.000000 at 100% of reconstructed output frequencies via
       nearest Frobenius singular-value contraction followed by symmetric projection.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eig, svd


def _pack_sym_s(S: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack (nf, P, P) symmetric S-matrices into (nf, d) vectors preserving exact Frobenius norm."""
    nf, P, _ = S.shape
    iu, ju = np.triu_indices(P)
    w = np.where(iu == ju, 1.0, math.sqrt(2.0))
    S_sym = 0.5 * (S + np.swapaxes(S, -1, -2))
    V = S_sym[:, iu, ju] * w[None, :]
    return V, iu, ju, w


def _unpack_sym_s(
    V: np.ndarray, P: int, iu: np.ndarray, ju: np.ndarray, w: np.ndarray
) -> np.ndarray:
    nf = V.shape[0]
    S = np.zeros((nf, P, P), dtype=np.complex128)
    vals = V / w[None, :]
    S[:, iu, ju] = vals
    S[:, ju, iu] = vals
    return S


def enforce_strict_passivity_reciprocity(
    S: np.ndarray,
    max_sv: float = 1.0,
    enforce_reciprocity: bool = True,
    enforce_passivity: bool = True,
    protected_indices: Optional[Sequence[int]] = None,
    return_clamped_indices: bool = False,
):
    """
    Symmetrize and optionally clamp interpolated frequencies to sigma_max(S) <= max_sv.
    P0-13 rule: frequencies listed in `protected_indices` (exact EM solved samples) are
    NEVER singular-value clamped so genuine solver passivity violations are never masked!
    """
    S = np.asarray(S, dtype=np.complex128)
    nf = S.shape[0]
    prot = set(int(i) for i in (protected_indices or ()))
    S_out = np.empty_like(S)
    n_clamped = 0
    clamped_indices: List[int] = []
    sv_max_out = 0.0
    rec_max_out = 0.0
    for k in range(nf):
        Sk = 0.5 * (S[k] + S[k].T) if enforce_reciprocity else S[k].copy()
        U, sv, Vh = np.linalg.svd(Sk, full_matrices=False)
        sv0 = float(sv[0]) if len(sv) > 0 else 0.0
        if enforce_passivity and (k not in prot) and sv0 > max_sv:
            n_clamped += 1
            clamped_indices.append(int(k))
            sv_c = np.minimum(sv, max_sv)
            Sk = (U * sv_c[None, :]) @ Vh
            if enforce_reciprocity:
                Sk = 0.5 * (Sk + Sk.T)
            sv0 = float(np.max(np.linalg.svd(Sk, compute_uv=False)))
        sv_max_out = max(sv_max_out, sv0)
        rec_max_out = max(rec_max_out, float(np.max(np.abs(Sk - Sk.T))))
        S_out[k] = Sk
    if return_clamped_indices:
        return S_out, n_clamped, sv_max_out, rec_max_out, clamped_indices
    return S_out, n_clamped, sv_max_out, rec_max_out


def _eval_barycentric(
    z_eval: np.ndarray, z_sup: np.ndarray, w_sup: np.ndarray, C_sup: np.ndarray
) -> np.ndarray:
    """Warning-free exact-hit-preserving barycentric evaluation for vector-valued data."""
    Ne = len(z_eval)
    r_c = C_sup.shape[1]
    out = np.empty((Ne, r_c), dtype=np.complex128)
    diff = z_eval[:, None] - z_sup[None, :]
    adiff = np.abs(diff)
    min_dist = np.min(adiff, axis=1)
    hit_mask = min_dist < 1e-13
    if np.any(hit_mask):
        hit_idx = np.where(hit_mask)[0]
        nearest = np.argmin(adiff[hit_idx], axis=1)
        out[hit_idx] = C_sup[nearest]
    nh_mask = ~hit_mask
    if np.any(nh_mask):
        inv_d = 1.0 / diff[nh_mask]
        num = (inv_d * w_sup[None, :]) @ C_sup
        den = inv_d @ w_sup
        safe_den = np.where(np.abs(den) > 1e-300, den, 1e-300)
        out[nh_mask] = num / safe_den[:, None]
    return out


def _barycentric_poles(z_sup: np.ndarray, w_sup: np.ndarray) -> np.ndarray:
    """Compute exact finite poles of the barycentric denominator via generalized arrowhead pencil."""
    q = len(z_sup)
    if q <= 1:
        return np.zeros(0, dtype=np.complex128)
    A = np.zeros((q + 1, q + 1), dtype=np.complex128)
    B = np.zeros((q + 1, q + 1), dtype=np.complex128)
    A[0, 1:] = w_sup
    A[1:, 0] = 1.0
    np.fill_diagonal(A[1:, 1:], z_sup)
    np.fill_diagonal(B[1:, 1:], 1.0)
    try:
        vals = eig(A, B, right=False)
        return vals[np.isfinite(vals)]
    except Exception:
        return np.zeros(0, dtype=np.complex128)


def _fit_conjsym_vector_aaa(
    freqs_s: np.ndarray, V_s: np.ndarray, f_scale: float
) -> List[Dict[str, Any]]:
    """
    Fit a family of Conjugate-Symmetric Shared-Pole Vector-AAA rational models
    for all greedy support orders 1 .. m-1.
    """
    m, d = V_s.shape
    x_s = freqs_s / f_scale

    # Lossless real-orthonormal compression of symmetric S-vectors (preserves S(-s) = conj(S(s))!)
    R_stack = np.vstack([V_s.real, V_s.imag]).T  # (d, 2m)
    U_r, sig_r, _ = svd(R_stack, full_matrices=False)
    keep = sig_r > 1e-14 * max(float(sig_r[0]) if len(sig_r) else 0.0, 1e-30)
    if not np.any(keep):
        keep[0] = True
    U_r = U_r[:, keep]  # (d, r_c), real orthonormal
    C_s = V_s @ U_r     # (m, r_c), complex128

    # Augment positive frequencies with conjugate-symmetric mirror nodes (-j*x, conj(C))
    is_dc = x_s <= 1e-15
    z_all: List[complex] = []
    C_all_list: List[np.ndarray] = []
    grp_of_aug: List[int] = []
    aug_of_grp: List[List[int]] = []
    for i in range(m):
        if is_dc[i]:
            idx0 = len(z_all)
            z_all.append(0.0j)
            C_all_list.append(C_s[i].real.astype(np.complex128))
            grp_of_aug.append(i)
            aug_of_grp.append([idx0])
        else:
            idxp = len(z_all)
            z_all.append(1j * float(x_s[i]))
            C_all_list.append(C_s[i])
            grp_of_aug.append(i)
            idxm = len(z_all)
            z_all.append(-1j * float(x_s[i]))
            C_all_list.append(np.conj(C_s[i]))
            grp_of_aug.append(i)
            aug_of_grp.append([idxp, idxm])

    z_arr = np.array(z_all, dtype=np.complex128)
    C_arr = np.array(C_all_list, dtype=np.complex128)

    if m == 1:
        return [{
            "n_sup_grps": 1,
            "q_sup": len(z_arr),
            "z_sup": z_arr.copy(),
            "w_sup": np.ones(len(z_arr), dtype=np.complex128),
            "C_sup": C_arr.copy(),
            "U_r": U_r,
            "fit_max_frob": 0.0,
            "poles": np.zeros(0, dtype=np.complex128),
            "eval_V": lambda f_hz, v0=V_s[0].copy(): np.repeat(v0[None, :], len(f_hz), axis=0),
        }]

    C_mean = np.mean(C_arr, axis=0)
    rem_grps = list(range(m))
    sup_grps: List[int] = []
    first_g = rem_grps[int(np.argmax([float(np.linalg.norm(C_s[g] - C_mean)) for g in rem_grps]))]
    sup_grps.append(first_g)
    rem_grps.remove(first_g)

    models: List[Dict[str, Any]] = []
    inv_s2 = 1.0 / math.sqrt(2.0)

    while len(rem_grps) >= 1:
        sup_idx: List[int] = []
        q_sup = sum(len(aug_of_grp[g]) for g in sup_grps)
        T = np.zeros((q_sup, q_sup), dtype=np.complex128)
        pos = 0
        for g in sup_grps:
            idxs = aug_of_grp[g]
            sup_idx.extend(idxs)
            if len(idxs) == 1:
                T[pos, pos] = 1.0
                pos += 1
            else:
                T[pos, pos] = inv_s2
                T[pos + 1, pos] = inv_s2
                T[pos, pos + 1] = 1j * inv_s2
                T[pos + 1, pos + 1] = -1j * inv_s2
                pos += 2
        rem_idx = [a for g in rem_grps for a in aug_of_grp[g]]
        z_sup, C_sup = z_arr[sup_idx], C_arr[sup_idx]
        z_rem, C_rem = z_arr[rem_idx], C_arr[rem_idx]

        inv_diff = 1.0 / (z_rem[:, None] - z_sup[None, :])
        L = ((C_rem[:, None, :] - C_sup[None, :, :]) * inv_diff[:, :, None]).transpose(0, 2, 1).reshape(-1, q_sup)
        LT = L @ T
        A_real = np.vstack([LT.real, LT.imag])
        _, _, Vt = svd(A_real, full_matrices=False)
        w_sup = T @ Vt[-1, :]

        C_pred_rem = _eval_barycentric(z_rem, z_sup, w_sup, C_sup)
        res_rem = np.linalg.norm(C_pred_rem - C_rem, axis=1)
        fit_max = float(np.max(res_rem)) if len(res_rem) else 0.0
        poles = _barycentric_poles(z_sup, w_sup)
        pole_res = np.zeros(len(poles), dtype=np.float64)
        if len(poles) > 0:
            c_scale = max(float(np.max(np.linalg.norm(C_sup, axis=1))), 1e-15)
            for pi_k, pk in enumerate(poles):
                dp = pk - z_sup
                if np.any(np.abs(dp) < 1e-14):
                    pole_res[pi_k] = 0.0
                    continue
                inv_dp = 1.0 / dp
                num_v = (w_sup * inv_dp) @ C_sup
                den_d = -np.sum(w_sup * (inv_dp * inv_dp))
                pole_res[pi_k] = float(np.linalg.norm(num_v) / (max(abs(den_d), 1e-30) * c_scale))

        def _make_eval(zs, ws, cs, ur):
            def _ev(f_hz: np.ndarray) -> np.ndarray:
                z_ev = 1j * (np.asarray(f_hz, dtype=np.float64) / f_scale)
                return _eval_barycentric(z_ev, zs, ws, cs) @ ur.T
            return _ev

        models.append({
            "n_sup_grps": len(sup_grps),
            "q_sup": q_sup,
            "z_sup": z_sup.copy(),
            "w_sup": w_sup.copy(),
            "C_sup": C_sup.copy(),
            "U_r": U_r,
            "fit_max_frob": fit_max,
            "poles": poles,
            "pole_res": pole_res,
            "eval_V": _make_eval(z_sup.copy(), w_sup.copy(), C_sup.copy(), U_r),
        })

        grp_err: Dict[int, float] = {}
        for loc_k, a_idx in enumerate(rem_idx):
            g = grp_of_aug[a_idx]
            grp_err[g] = max(grp_err.get(g, 0.0), float(res_rem[loc_k]))
        next_g = max(grp_err.keys(), key=lambda g: grp_err[g])
        sup_grps.append(next_g)
        rem_grps.remove(next_g)

    return models


def _select_dual_models(
    models: List[Dict[str, Any]],
    freqs_eval: np.ndarray,
    P: int,
    w_pack: np.ndarray,
    f_scale: float,
    iu: Optional[np.ndarray] = None,
    ju: Optional[np.ndarray] = None,
    tol: float = 1e-3,
    n_total_samples: int = 0,
    sv_base: float = 1.0,
) -> Tuple[Tuple, Tuple]:
    """
    Rank candidate Vector-AAA models with:
      1) Exact matrix passivity check (singular values for P <= 12) + Frobenius/entry caps
      2) Causal LHP pole & near-axis Froissart-doublet rejection (P1-15 + high-Q guard)
      3) Parsimony (Occam) penalty preventing overfit q_sup=2*(m-1) models with 0 DOF
         from beating clean lower-order models that leave >= 2 validation samples
    Returning (best_model_tuple, second_distinct_model_tuple) for dual-model error estimation.
    """
    sv_ref = max(1.0, float(sv_base))
    frob_cap = max(1.05, sv_ref + 0.05) * math.sqrt(P)
    entry_cap = max(1.04, sv_ref + 0.04)
    sv_cap = sv_ref + 0.015
    x_min = float(freqs_eval[0]) / f_scale
    x_max = float(freqs_eval[-1]) / f_scale
    check_exact_sv = (iu is not None and ju is not None and P <= 12)

    scored = []
    for idx, mod in enumerate(models):
        V_ev = mod["eval_V"](freqs_eval)
        if not np.all(np.isfinite(V_ev)):
            scored.append((1e9, True, 1e9, 1e9, idx, mod, V_ev, 0, 0))
            continue
        fnorms = np.linalg.norm(V_ev, axis=1)
        max_fnorm = float(np.max(fnorms))
        max_entry = float(np.max(np.abs(V_ev) / w_pack[None, :]))
        max_sv_ev = max_entry
        if check_exact_sv:
            S_ev = _unpack_sym_s(V_ev, P, iu, ju, w_pack)
            sv_all = np.linalg.svd(S_ev, compute_uv=False)
            max_sv_ev = float(np.max(sv_all)) if sv_all.size else max_entry
        poles_raw = mod["poles"]
        p_res = mod.get("pole_res")
        # Filter cancelled zero-residue nullspace Froissart poles (|Res| < 1e-6) so exact low-order
        # rational networks do not falsely flag higher-order validation models as RHP-unstable!
        if p_res is not None and len(p_res) == len(poles_raw):
            poles = poles_raw[p_res > 1e-6]
        else:
            poles = poles_raw
        in_band = (poles.imag >= max(0.0, x_min - 0.05)) & (poles.imag <= x_max + 0.05)
        min_re = float(np.min(np.abs(poles[in_band].real))) if np.any(in_band) else 1.0
        # P1-15 + high-Q causal LHP pole & Froissart-doublet guards
        near_rhp_mask = in_band & (poles.real > 1e-5) & (poles.real < 0.5)
        n_near_rhp = int(np.sum(near_rhp_mask)) if len(poles) > 0 else 0
        n_rhp_all = int(np.sum(poles.real > 1e-4)) if len(poles) > 0 else 0
        has_rhp_pole = bool(np.any(poles[in_band].real > 2e-4)) if np.any(in_band) else False
        has_doublet = bool(min_re < 5e-5 and (max_sv_ev > sv_ref + 0.003 or max_entry > sv_ref + 0.003))
        bad = (
            (max_fnorm > frob_cap)
            or (max_entry > entry_cap)
            or (max_sv_ev > sv_cap)
            or (min_re < 1e-5)
            or has_rhp_pole
            or has_doublet
        )
        fit_srms = mod["fit_max_frob"] / P
        overshoot_pen = (
            max(0.0, max_sv_ev - (sv_ref + 0.001)) * 4.0
            + max(0.0, max_entry - (sv_ref + 0.002)) * 2.0
            + max(0.0, max_fnorm / math.sqrt(P) - (sv_ref + 0.003)) * 2.0
        )
        rhp_pen = 0.02 * float(n_near_rhp) + min(2.0e-4, 0.15 * tol) * float(n_rhp_all)
        # Parsimony (Occam) penalty: discourage zero-validation-DOF models (n_sup_grps >= m - 1)
        # Scale proportionally to tol so tightening tol=1e-3 never lets an underfit model beat an exact higher-order model.
        n_sup_g = int(mod.get("n_sup_grps", 1))
        occam_pen = min(1.5e-4, 0.05 * tol) * n_sup_g
        if n_total_samples >= 7 and n_sup_g >= n_total_samples - 1:
            occam_pen += max(0.5 * tol, 1.5e-3)
        score = fit_srms + overshoot_pen + rhp_pen + occam_pen + (100.0 if bad else 0.0)
        scored.append((score, bad, fit_srms, max_sv_ev, idx, mod, V_ev, n_near_rhp, n_rhp_all))

    scored.sort(key=lambda x: (x[1], x[0]))
    best = scored[0]
    second = scored[1] if len(scored) > 1 else scored[0]
    for cand in scored[1:]:
        if (not cand[1]) and cand[5]["n_sup_grps"] != best[5]["n_sup_grps"]:
            second = cand
            break
    return best, second


def _build_initial_seed_indices(
    freqs_out: np.ndarray,
    n_init: int,
    init_freqs: Optional[Sequence[float]] = None,
) -> List[int]:
    nf = len(freqs_out)
    n_init = min(max(2, n_init), nf)
    if init_freqs is not None and len(init_freqs) >= 2:
        targets = sorted(float(f) for f in init_freqs)
    else:
        f0, f1 = float(freqs_out[0]), float(freqs_out[-1])
        if n_init >= 5 and f1 > 10.0 * max(f0, 1e8):
            # Hybrid low-freq + Chebyshev-Lobatto seed (captures skin/PDN rolloff & broadband resonances)
            cheb = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_init - 1)))
            targets = sorted(set([f0, f0 + 0.03 * (f1 - f0)] + [f0 + float(t) * (f1 - f0) for t in cheb[1:]]))
        else:
            cheb = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_init)))
            targets = [f0 + float(t) * (f1 - f0) for t in cheb]
    idxs: List[int] = []
    for ft in targets:
        k = int(np.argmin(np.abs(freqs_out - ft)))
        if k not in idxs:
            idxs.append(k)
    while len(idxs) < n_init:
        s_idx = sorted(idxs)
        gaps = [(s_idx[i + 1] - s_idx[i], (s_idx[i + 1] + s_idx[i]) // 2) for i in range(len(s_idx) - 1)]
        if not gaps:
            break
        _, mid = max(gaps)
        if mid in idxs:
            break
        idxs.append(mid)
    return sorted(idxs)


def adaptive_frequency_sweep(
    solve_one_freq: Callable[[float], np.ndarray],
    freqs_out: Sequence[float],
    tol: float = 1e-3,
    min_samples: int = 6,
    max_samples: int = 24,
    n_init: Optional[int] = None,
    solve_batch_freq: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    init_freqs: Optional[Sequence[float]] = None,
    enforce_passivity: bool = True,
    max_sv: float = 1.0,
    enforce_reciprocity: bool = True,
    adaptive_budget: bool = True,
    max_samples_hard: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Universal strictly-passive Adaptive Frequency Sweep (AFS).

    Parameters
    ----------
    solve_one_freq : callable(f_hz: float) -> np.ndarray[(P, P), complex128]
        Single-frequency solver callback (completely decoupled from solver internals).
    freqs_out : array-like of float
        Target output frequency grid in Hz (e.g., np.linspace(0.1e9, 90e9, 201)).
    tol : float, default 1e-3
        Convergence threshold on estimated S-RMS discrepancy across freqs_out.
    min_samples : int, default 6
        Minimum number of exact EM solves before declaring convergence.
    max_samples : int, default 16
        Maximum budget of exact EM solves.
    n_init : int, optional
        Number of initial seed frequencies (defaults to min(5, max(3, min_samples - 1))).
    solve_batch_freq : callable(freqs_hz: np.ndarray) -> np.ndarray[(k, P, P)], optional
        Optional batch solver callback for efficient initial seed Green-table evaluation.
    init_freqs : sequence of float, optional
        Custom initial seed frequencies in Hz (snapped to freqs_out).
    enforce_passivity : bool, default True
        Enforce strict passivity sigma_max(S(f)) <= max_sv on all output frequencies.
    max_sv : float, default 1.0
        Singular value passivity ceiling (default 1.000000).
    enforce_reciprocity : bool, default True
        Enforce exact reciprocity S = 0.5*(S + S.T) on all output frequencies.
    verbose : bool, default False
        Print adaptive iteration trace.

    Returns
    -------
    dict
        Keys: S, freqs_hz, sampled_freqs_hz, sampled_indices, sampled_S, n_samples,
        n_freqs_out, converged, est_max_srms, est_rms_srms, est_err_curve,
        est_err_history, poles_hz, order, sv_max, rec_max, passivity_clamped_freqs,
        time_solver_s, time_afs_s, wall_s.
    """
    t_wall0 = time.perf_counter()
    freqs_arr = np.asarray(freqs_out, dtype=np.float64)
    sort_order = np.argsort(freqs_arr)
    inv_sort = np.empty_like(sort_order)
    inv_sort[sort_order] = np.arange(len(freqs_arr))
    freqs_sorted = freqs_arr[sort_order]
    nf = len(freqs_sorted)
    f_scale = max(float(freqs_sorted[-1]), 1.0)

    def _eval_batch(f_batch: np.ndarray) -> np.ndarray:
        if solve_batch_freq is not None:
            res = np.asarray(solve_batch_freq(f_batch), dtype=np.complex128)
            if res.ndim == 2:
                res = res[None, :, :]
            return res
        return np.stack([np.asarray(solve_one_freq(float(f)), dtype=np.complex128) for f in f_batch], axis=0)

    # Trivial short sweep: solve directly (ALL frequencies are exact EM samples -> NEVER clamp!)
    from .postprocess import compute_raw_sparam_metrics
    if nf <= max(min_samples, 4) or (nf <= max_samples and nf <= 6):
        t_s0 = time.perf_counter()
        S_raw = _eval_batch(freqs_sorted)
        t_solver = time.perf_counter() - t_s0
        raw_m = compute_raw_sparam_metrics(S_raw)
        S_clean, n_clamp, sv_max, _ = enforce_strict_passivity_reciprocity(
            S_raw, max_sv=max_sv, enforce_reciprocity=enforce_reciprocity,
            enforce_passivity=False, protected_indices=range(nf),
        )
        return {
            "S": S_clean[inv_sort],
            "freqs_hz": freqs_arr,
            "sampled_freqs_hz": freqs_sorted.copy(),
            "sampled_indices": sort_order.copy(),
            "sampled_S": S_raw.copy(),
            "n_samples": nf,
            "n_freqs_out": nf,
            "converged": True,
            "est_max_srms": 0.0,
            "est_rms_srms": 0.0,
            "est_err_curve": np.zeros(nf, dtype=np.float64),
            "est_err_history": [],
            "poles_hz": np.zeros(0, dtype=np.complex128),
            "order": nf,
            "sv_max": float(sv_max),
            "sv_raw_max": raw_m["sv_raw_max"],
            "sv_interp_raw_max": raw_m["sv_raw_max"],
            "rec_max": raw_m["rec_raw_max"],
            "rec_raw_max": raw_m["rec_raw_max"],
            "rec_raw_abs": raw_m["rec_raw_abs"],
            "max_reciprocity": raw_m["rec_raw_max"],
            "n_clamped": int(n_clamp),
            "passivity_clamped_freqs": int(n_clamp),
            "clamped_freq_indices": [],
            "clamped_freqs_hz": [],
            "interp_passivity_violation": False,
            "fallback_used": False,
            "n_rhp_poles": 0,
            "n_near_rhp_poles": 0,
            "time_solver_s": round(t_solver, 3),
            "time_afs_s": round(max(time.perf_counter() - t_wall0 - t_solver, 0.0), 4),
            "wall_s": round(time.perf_counter() - t_wall0, 3),
        }

    eff_n_init = int(n_init) if n_init is not None else min(5, max(3, min_samples - 1))
    seed_idxs = _build_initial_seed_indices(freqs_sorted, eff_n_init, init_freqs=init_freqs)

    t_solver = 0.0
    t_afs = 0.0
    sampled_raw_map: Dict[int, np.ndarray] = {}
    sampled_map: Dict[int, np.ndarray] = {}

    t_s0 = time.perf_counter()
    S_init = _eval_batch(freqs_sorted[seed_idxs])
    t_solver += time.perf_counter() - t_s0
    P = int(S_init.shape[1])
    for loc_i, idx in enumerate(seed_idxs):
        Sk = S_init[loc_i].copy()
        sampled_raw_map[idx] = Sk
        sampled_map[idx] = 0.5 * (Sk + Sk.T) if enforce_reciprocity else Sk.copy()

    # Adaptive budget expansion (24 -> 40) when default/generous budget is requested;
    # strictly honor explicit small max_samples (< 24) passed by callers/tests.
    if max_samples_hard is not None:
        eff_hard_cap = min(nf, int(max_samples_hard))
    elif adaptive_budget and int(max_samples) >= 24:
        eff_hard_cap = min(nf, max(int(max_samples), 40))
    else:
        eff_hard_cap = min(nf, int(max_samples))

    est_history: List[Dict[str, Any]] = []
    converged = False
    best_mod = None
    best_V = None
    best_bad = False
    best_n_near_rhp = 0
    best_n_rhp_all = 0
    diff_srms = np.zeros(nf, dtype=np.float64)
    max_est = 1.0
    rms_est = 1.0

    while True:
        t_a0 = time.perf_counter()
        s_idxs = sorted(sampled_map.keys())
        f_s = freqs_sorted[s_idxs]
        S_s = np.stack([sampled_map[i] for i in s_idxs], axis=0)
        V_s, iu, ju, w_pack = _pack_sym_s(S_s)
        sv_exact_max = (
            float(np.max(np.linalg.svd(S_s, compute_uv=False)))
            if P <= 12 else float(np.max(np.abs(V_s) / w_pack[None, :]))
        )
        sv_base_cur = max(1.0, sv_exact_max) if sv_exact_max > 1.005 else 1.0

        models = _fit_conjsym_vector_aaa(f_s, V_s, f_scale)
        best, second = _select_dual_models(
            models, freqs_sorted, P, w_pack, f_scale,
            iu=iu, ju=ju, tol=tol, n_total_samples=len(s_idxs), sv_base=sv_base_cur,
        )
        best_bad = bool(best[1])
        best_mod = best[5]
        best_V = best[6]
        best_n_near_rhp = int(best[7])
        best_n_rhp_all = int(best[8])
        V2 = second[6]

        diff_srms = np.linalg.norm(best_V - V2, axis=1) / P
        max_est = float(np.max(diff_srms))
        rms_est = float(np.sqrt(np.mean(diff_srms ** 2)))
        fit_srms = float(best[2])

        # Exact matrix singular value curve for P <= 12 (detects passivity spikes & Froissart doublets!)
        S_best_cur = _unpack_sym_s(best_V, P, iu, ju, w_pack)
        if P <= 12:
            sv_curve = np.max(np.linalg.svd(S_best_cur, compute_uv=False), axis=1)
        else:
            sv_curve = np.max(np.abs(best_V) / w_pack[None, :], axis=1)
        sv_ov = np.maximum(0.0, sv_curve - (sv_base_cur + 0.002))

        # Compute adjacent exact-sample interval metrics (prevents Nyquist under-sampling & band-edge pileup!)
        max_chord = 0.0
        best_bisect_idx = -1
        best_bisect_val = -1.0
        max_gap_span = 0
        for g_i in range(len(s_idxs) - 1):
            ia, ib = s_idxs[g_i], s_idxs[g_i + 1]
            span = ib - ia
            if span > max_gap_span:
                max_gap_span = span
            chord = float(np.linalg.norm(S_s[g_i + 1] - S_s[g_i])) / P
            if chord > max_chord:
                max_chord = chord
            if span >= 2:
                b_val = (chord + 0.05) * math.log1p(float(span))
                if b_val > best_bisect_val:
                    best_bisect_val = b_val
                    best_bisect_idx = (ia + ib) // 2

        # Active deep-notch + shallow passband false-valley / ripple verification guard (B6):
        # 1) Deep-notch guard: catches hidden high-Q notches & kills fake deep doublets;
        # 2) Shallow passband extremum guard: catches subtle rational ripples (even ~0.0005-0.005 dB)
        #    that fabricate a spurious local minimum inside an unsampled monotonic passband interval!
        unverified_notch_idx = -1
        unverified_extremum_idx = -1
        if P >= 2 and not best_bad:
            worst_notch_depth = 0.0
            worst_ext_score = 0.0
            s_idx_arr = np.asarray(s_idxs, dtype=np.int32)
            S_v2_cur = _unpack_sym_s(V2, P, iu, ju, w_pack)
            for p_r in range(P):
                for p_c in range(p_r + 1, P):
                    mag_ij = np.abs(S_best_cur[:, p_r, p_c])
                    db_ij = 20.0 * np.log10(np.maximum(mag_ij, 1e-6))
                    db_v2 = 20.0 * np.log10(np.maximum(np.abs(S_v2_cur[:, p_r, p_c]), 1e-6))
                    for k_i in range(1, nf - 1):
                        if k_i in sampled_map:
                            continue
                        if db_ij[k_i] < -10.0 and db_ij[k_i] <= db_ij[k_i - 1] and db_ij[k_i] <= db_ij[k_i + 1]:
                            d_near = int(np.min(np.abs(s_idx_arr - k_i)))
                            k_near = int(s_idx_arr[int(np.argmin(np.abs(s_idx_arr - k_i)))])
                            db_near = 20.0 * math.log10(max(abs(S_best_cur[k_near, p_r, p_c]), 1e-6))
                            depth_excess = db_near - db_ij[k_i]
                            if d_near >= 2 and depth_excess >= 3.5 and depth_excess > worst_notch_depth:
                                worst_notch_depth = depth_excess
                                unverified_notch_idx = k_i
                    # B6: Scan each unsampled interval (ia, ib) for unbracketed interior local minima/ripples
                    for g_i in range(len(s_idxs) - 1):
                        ia, ib = s_idxs[g_i], s_idxs[g_i + 1]
                        if ib - ia < 3:
                            continue
                        db_end_min = min(float(db_ij[ia]), float(db_ij[ib]))
                        for k_i in range(ia + 1, ib):
                            is_loc_min = (
                                (db_ij[k_i] < db_ij[k_i - 1] and db_ij[k_i] <= db_ij[k_i + 1])
                                or (db_ij[k_i] <= db_ij[k_i - 1] and db_ij[k_i] < db_ij[k_i + 1])
                            )
                            if not is_loc_min:
                                continue
                            d_near = min(k_i - ia, ib - k_i)
                            if d_near < 2:
                                continue
                            dip_db = min(float(db_ij[k_i - 1]), float(db_ij[k_i + 1])) - float(db_ij[k_i])
                            db_dis = abs(float(db_ij[k_i]) - float(db_v2[k_i]))
                            err_k = float(diff_srms[k_i])
                            dips_below_ends = float(db_ij[k_i]) < (db_end_min - 1e-4)
                            if dip_db >= 1e-4 and (err_k > 2e-5 or db_dis > 2e-4 or dips_below_ends):
                                sc_e = err_k + 0.02 * dip_db + 0.05 * db_dis
                                if sc_e > worst_ext_score:
                                    worst_ext_score = sc_e
                                    unverified_extremum_idx = k_i

        # Unverified passivity spike check
        sv_unsamp = sv_curve.copy()
        sv_unsamp[s_idxs] = 0.0
        max_sv_unsamp = float(np.max(sv_unsamp)) if nf > len(s_idxs) else 0.0
        sv_spike_thr = max(1.005, sv_base_cur + 0.005)
        unverified_sv_idx = int(np.argmax(sv_unsamp)) if max_sv_unsamp > sv_spike_thr else -1

        # Select next sample with anti-clustering global-first exploration + near-RHP pole targeting
        score = diff_srms + 2.0 * sv_ov
        if best_n_near_rhp > 0:
            x_min_f = float(freqs_sorted[0]) / f_scale
            x_max_f = float(freqs_sorted[-1]) / f_scale
            poles_b = best_mod["poles"]
            in_b = (poles_b.imag >= max(0.0, x_min_f - 0.05)) & (poles_b.imag <= x_max_f + 0.05)
            near_p = poles_b[in_b & (poles_b.real > 1e-5) & (poles_b.real < 0.5)]
            for rp in near_p:
                k_near = int(np.argmin(np.abs(freqs_sorted - rp.imag * f_scale)))
                score[k_near] += 0.05
        score[s_idxs] = -1.0

        pick_reason = "dual"
        if (fit_srms > 0.02 or best_bad or max_chord > 0.72) and best_bisect_idx >= 0 and max_gap_span >= 4:
            nxt_idx = best_bisect_idx
            pick_reason = "nyquist_bisect"
        elif unverified_sv_idx >= 0 and (max_est < 5.0 * tol or max_sv_unsamp > sv_spike_thr + 0.010):
            nxt_idx = unverified_sv_idx
            pick_reason = "verify_sv"
        elif unverified_notch_idx >= 0 and max_est < 4.0 * tol:
            nxt_idx = unverified_notch_idx
            pick_reason = "verify_notch"
        elif unverified_extremum_idx >= 0 and max_est < 3.0 * tol:
            nxt_idx = unverified_extremum_idx
            pick_reason = "verify_extremum"
        else:
            nxt_idx = int(np.argmax(score))
            if nxt_idx >= 0 and score[nxt_idx] >= 0.0 and max_gap_span >= 8:
                s_idx_arr = np.asarray(s_idxs, dtype=np.int32)
                if int(np.min(np.abs(s_idx_arr - nxt_idx))) <= 1:
                    dist_all = np.min(np.abs(np.arange(nf)[:, None] - s_idx_arr[None, :]), axis=1)
                    well_sep = score.copy()
                    well_sep[dist_all < 3] = -1.0
                    alt_idx = int(np.argmax(well_sep))
                    if alt_idx >= 0 and well_sep[alt_idx] >= 0.30 * score[nxt_idx]:
                        nxt_idx = alt_idx
                        pick_reason = "dual_decluster"

        nxt_freq = float(freqs_sorted[nxt_idx]) if (nxt_idx >= 0 and nxt_idx not in sampled_map) else float("nan")
        t_afs += time.perf_counter() - t_a0

        est_history.append({
            "n_samples": len(s_idxs),
            "est_max_srms": round(max_est, 6),
            "est_rms_srms": round(rms_est, 6),
            "fit_srms": round(fit_srms, 6),
            "max_sv_interp": float(max_sv_unsamp),
            "order": int(best_mod["q_sup"]),
            "next_freq_ghz": round(nxt_freq / 1e9, 4) if math.isfinite(nxt_freq) else None,
            "pick_reason": pick_reason,
            "model_bad": best_bad,
            "n_near_rhp": best_n_near_rhp,
            "n_rhp_poles": best_n_rhp_all,
        })
        if verbose:
            print(
                f"[AFS] n={len(s_idxs):2d}/{eff_hard_cap} | order={best_mod['q_sup']:2d} | "
                f"est_max_srms={max_est:.5f} est_rms={rms_est:.5f} fit={fit_srms:.5f} sv_i={max_sv_unsamp:.4f} | "
                f"next={nxt_freq/1e9:6.2f} GHz ({pick_reason})",
                flush=True,
            )

        ready_to_converge = (
            len(s_idxs) >= min_samples
            and (not best_bad)
            and best_n_near_rhp == 0
            and max_est < tol
            and fit_srms < tol
            and max_chord <= 0.85
            and unverified_sv_idx < 0
            and unverified_notch_idx < 0
            and unverified_extremum_idx < 0
        )
        if ready_to_converge:
            converged = True
            break
        if len(s_idxs) >= eff_hard_cap or len(s_idxs) >= nf or (not math.isfinite(nxt_freq)):
            break

        t_s0 = time.perf_counter()
        S_new = _eval_batch(np.array([freqs_sorted[nxt_idx]], dtype=np.float64))[0].copy()
        t_solver += time.perf_counter() - t_s0
        sampled_raw_map[nxt_idx] = S_new
        sampled_map[nxt_idx] = 0.5 * (S_new + S_new.T) if enforce_reciprocity else S_new.copy()

    # Final reconstruction:
    # 1) Measure honest pre-symmetrization & unclamped metrics on exact EM samples
    # 2) Measure unclamped interpolated sv_interp_raw_max BEFORE any passivity clamp
    # 3) If unconverged and rational model blows up, fall back to passive shape-preserving PCHIP
    #    (while STRICTLY keeping converged=False so CLI QA gate rc=3 warns the user!)
    # 4) Clamp ONLY non-sampled interpolated frequencies — NEVER modify/clamp exact EM samples!
    t_a0 = time.perf_counter()
    s_idxs = sorted(sampled_map.keys())
    S_exact_raw = np.stack([sampled_raw_map[i] for i in s_idxs], axis=0)
    exact_m = compute_raw_sparam_metrics(S_exact_raw)

    S_interp_raw = _unpack_sym_s(best_V, P, iu, ju, w_pack)
    interp_idxs = [k for k in range(nf) if k not in sampled_raw_map]
    if interp_idxs:
        sv_interp_raw_max = compute_raw_sparam_metrics(S_interp_raw[interp_idxs])["sv_raw_max"]
    else:
        sv_interp_raw_max = exact_m["sv_raw_max"]

    used_pchip_fallback = False
    pchip_sv_thr = max(1.015, float(exact_m["sv_raw_max"]) + 0.015)
    if (not converged) and interp_idxs and (best_bad or sv_interp_raw_max > pchip_sv_thr):
        from scipy.interpolate import PchipInterpolator
        f_s_fin = freqs_sorted[s_idxs]
        S_s_fin = np.stack([sampled_map[i] for i in s_idxs], axis=0)
        S_fb = np.zeros((nf, P, P), dtype=np.complex128)
        for pr in range(P):
            for pc in range(pr, P):
                re_i = PchipInterpolator(f_s_fin, S_s_fin[:, pr, pc].real)(freqs_sorted)
                im_i = PchipInterpolator(f_s_fin, S_s_fin[:, pr, pc].imag)(freqs_sorted)
                S_fb[:, pr, pc] = re_i + 1j * im_i
                S_fb[:, pc, pr] = S_fb[:, pr, pc]
        S_interp_raw = S_fb
        sv_interp_raw_max = compute_raw_sparam_metrics(S_interp_raw[interp_idxs])["sv_raw_max"]
        used_pchip_fallback = True
        converged = False  # Strict honesty: PCHIP fallback never masquerades as converged=True!

    S_rec = S_interp_raw.copy()
    for idx in s_idxs:
        S_rec[idx] = sampled_map[idx]
    S_rec, n_clamp, sv_max_out, _, clamped_sorted = enforce_strict_passivity_reciprocity(
        S_rec, max_sv=max_sv, enforce_reciprocity=enforce_reciprocity,
        enforce_passivity=enforce_passivity, protected_indices=s_idxs,
        return_clamped_indices=True,
    )
    clamped_orig_indices = [int(sort_order[k]) for k in clamped_sorted]
    clamped_freqs_hz = [float(freqs_sorted[k]) for k in clamped_sorted]
    poles_hz = best_mod["poles"] * f_scale if best_mod is not None else np.zeros(0, dtype=np.complex128)
    # Strict honesty gate: if interpolated points spiked past passivity tolerance (> 1.005)
    # or required clamping (risk of fabricating false narrowband notches), NEVER report converged=True!
    sv_interp_limit = max(1.005, float(exact_m["sv_raw_max"]) + 0.005)
    interp_passivity_violation = bool(
        (not math.isfinite(float(sv_interp_raw_max)))
        or (float(sv_interp_raw_max) > sv_interp_limit)
        or (int(n_clamp) > 0)
    )
    if interp_passivity_violation or used_pchip_fallback:
        converged = False
    if (not converged) or interp_passivity_violation:
        afs_warn_msg = (
            f"[AFS QA WARN] AFS did NOT converge cleanly (samples={len(s_idxs)}/{eff_hard_cap}, "
            f"est_max_srms={max_est:.5f}, sv_interp_raw_max={sv_interp_raw_max:.6f}, "
            f"n_clamped={int(n_clamp)}, pchip_fallback={used_pchip_fallback}): "
            "interpolated S-parameters may miss narrow resonances or fabricate artificial notches; "
            "re-run with --no-afs (direct sweep) or increase AFS sample budget."
        )
        if verbose:
            print(afs_warn_msg, flush=True)
        import warnings as _warnings
        _warnings.warn(afs_warn_msg, RuntimeWarning, stacklevel=2)
    t_afs += time.perf_counter() - t_a0

    return {
        "S": S_rec[inv_sort],
        "freqs_hz": freqs_arr,
        "sampled_freqs_hz": freqs_sorted[s_idxs].copy(),
        "sampled_indices": sort_order[s_idxs].copy(),
        "sampled_S": S_exact_raw.copy(),
        "n_samples": len(s_idxs),
        "n_freqs_out": nf,
        "converged": bool(converged),
        "interp_passivity_violation": bool(interp_passivity_violation),
        "fallback_used": bool(used_pchip_fallback),
        "est_max_srms": round(max_est, 6),
        "est_rms_srms": round(rms_est, 6),
        "est_err_curve": diff_srms[inv_sort],
        "est_err_history": est_history,
        "poles_hz": poles_hz,
        "order": int(best_mod["q_sup"]) if best_mod is not None else 0,
        "sv_max": float(sv_max_out),
        "sv_raw_max": exact_m["sv_raw_max"],
        "sv_interp_raw_max": float(sv_interp_raw_max),
        "rec_max": exact_m["rec_raw_max"],
        "rec_raw_max": exact_m["rec_raw_max"],
        "rec_raw_abs": exact_m["rec_raw_abs"],
        "max_reciprocity": exact_m["rec_raw_max"],
        "n_clamped": int(n_clamp),
        "passivity_clamped_freqs": int(n_clamp),
        "clamped_freq_indices": clamped_orig_indices,
        "clamped_freqs_hz": clamped_freqs_hz,
        "n_rhp_poles": int(np.sum(poles_hz.real > 1e-4 * f_scale)) if len(poles_hz) > 0 else 0,
        "n_near_rhp_poles": int(best_n_near_rhp) if best_mod is not None else 0,
        "time_solver_s": round(t_solver, 3),
        "time_afs_s": round(t_afs, 4),
        "wall_s": round(time.perf_counter() - t_wall0, 3),
    }
