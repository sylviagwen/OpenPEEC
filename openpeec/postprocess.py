"""
Unified OpenPEEC Post-Processing: Touchstone 1.0/2.0 .sNp I/O, Port Alignment & EM Quality Audit.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def read_touchstone_snp(
    path: str,
    return_z0: bool = False,
):
    """
    Pure-NumPy Touchstone 1.0 & 2.0 .sNp reader supporting RI/MA/DB, FULL/LOWER/UPPER,
    Touchstone 1.0 default format MA, and `# ... R <z0>` / `[Reference]` impedance parsing.
    Returns `(freqs, S)` by default, or `(freqs, S, z0)` when `return_z0=True`.
    """
    fname = os.path.basename(path).lower()
    ext = fname.rsplit(".", 1)[-1]
    n_ports: Optional[int] = (
        int(ext[1:-1]) if (ext.startswith("s") and ext.endswith("p") and ext[1:-1].isdigit()) else None
    )

    freq_scale = 1e9
    fmt = "MA"  # Touchstone 1.0 specification default format when omitted from `#` option line
    z0_val = 50.0
    mfmt = "FULL"
    in_data = False
    has_v2_hdr = False
    nums: List[float] = []
    with open(path, "r") as f:
        for raw in f:
            line = raw.split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("["):
                has_v2_hdr = True
                sl = line.lower()
                if sl.startswith("[number of ports]"):
                    n_ports = int(line.split()[-1])
                elif sl.startswith("[matrix format]"):
                    mfmt = line.split()[-1].upper()
                elif sl.startswith("[reference]"):
                    ref_toks = line[len("[reference]"):].split()
                    if ref_toks:
                        try:
                            z0_val = float(ref_toks[0])
                        except ValueError:
                            pass
                elif sl.startswith("[network data]"):
                    in_data = True
                elif sl.startswith("[end]"):
                    break
                continue
            if line.startswith("#"):
                toks = line[1:].upper().split()
                ti = 0
                while ti < len(toks):
                    tok = toks[ti]
                    if tok == "HZ":
                        freq_scale = 1.0
                    elif tok == "KHZ":
                        freq_scale = 1e3
                    elif tok == "MHZ":
                        freq_scale = 1e6
                    elif tok == "GHZ":
                        freq_scale = 1e9
                    elif tok in ("RI", "MA", "DB"):
                        fmt = tok
                    elif tok == "R" and ti + 1 < len(toks):
                        try:
                            z0_val = float(toks[ti + 1])
                        except ValueError:
                            pass
                        ti += 1
                    ti += 1
                if not has_v2_hdr:
                    in_data = True
                continue
            if in_data or not has_v2_hdr:
                nums.extend(float(x) for x in line.split())

    if n_ports is None:
        n_ports = 2
    if mfmt in ("LOWER", "UPPER"):
        per_freq = 1 + n_ports * (n_ports + 1)
    else:
        per_freq = 1 + 2 * n_ports * n_ports
    n_f = len(nums) // per_freq
    arr = np.asarray(nums[: n_f * per_freq], dtype=np.float64).reshape(n_f, per_freq)
    freqs = arr[:, 0] * freq_scale
    v1, v2 = arr[:, 1::2], arr[:, 2::2]
    if fmt == "RI":
        cvals = v1 + 1j * v2
    elif fmt == "MA":
        rad = np.deg2rad(v2)
        cvals = v1 * (np.cos(rad) + 1j * np.sin(rad))
    else:
        mag = 10.0 ** (v1 / 20.0)
        rad = np.deg2rad(v2)
        cvals = mag * (np.cos(rad) + 1j * np.sin(rad))

    S = np.empty((n_f, n_ports, n_ports), dtype=np.complex128)
    if mfmt == "LOWER":
        for fi in range(n_f):
            k = 0
            for r in range(n_ports):
                for col in range(r + 1):
                    S[fi, r, col] = S[fi, col, r] = cvals[fi, k]
                    k += 1
    elif mfmt == "UPPER":
        for fi in range(n_f):
            k = 0
            for r in range(n_ports):
                for col in range(r, n_ports):
                    S[fi, r, col] = S[fi, col, r] = cvals[fi, k]
                    k += 1
    elif n_ports == 2:
        S[:, 0, 0] = cvals[:, 0]
        S[:, 1, 0] = cvals[:, 1]
        S[:, 0, 1] = cvals[:, 2]
        S[:, 1, 1] = cvals[:, 3]
    else:
        S = cvals.reshape(n_f, n_ports, n_ports)
    if return_z0:
        return freqs, S, float(z0_val)
    return freqs, S


def write_touchstone_snp(
    path: str,
    freqs_hz: np.ndarray,
    S: np.ndarray,
    port_names: Optional[Sequence[str]] = None,
    z0: float = 50.0,
    qa_meta: Optional[Dict] = None,
) -> str:
    """Export complex S(f) tensor (n_freq, N, N) to standard Touchstone .sNp (Hz, RI, Z0)."""
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    S = np.asarray(S, dtype=np.complex128)
    n_f, n_p, _ = S.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("! Generated by OpenPEEC v0.7.5 (Unified Full-Wave PEEC/MPIE + FMM v2.0 + Passive AFS)\n")
        if port_names:
            f.write("! Ports: " + ", ".join(f"P{i+1}={p}" for i, p in enumerate(port_names)) + "\n")
        if qa_meta:
            afs_m = qa_meta.get("afs_info") or qa_meta.get("sweep_info") or {}
            n_cl = int(qa_meta.get("n_clamped", afs_m.get("n_clamped", 0)) or 0)
            sv_raw = qa_meta.get("sv_raw_max", afs_m.get("sv_raw_max"))
            sv_iraw = qa_meta.get("sv_interp_raw_max", afs_m.get("sv_interp_raw_max"))
            rec_raw = qa_meta.get("rec_raw_max", afs_m.get("rec_raw_max"))
            cl_idx = qa_meta.get("clamped_freq_indices", afs_m.get("clamped_freq_indices", []))
            cl_f = qa_meta.get("clamped_freqs_hz", afs_m.get("clamped_freqs_hz", []))
            qa_bits = [f"n_clamped={n_cl}"]
            if sv_raw is not None:
                qa_bits.append(f"sv_raw_max={float(sv_raw):.9f}")
            if sv_iraw is not None:
                qa_bits.append(f"sv_interp_raw_max={float(sv_iraw):.9f}")
            if rec_raw is not None:
                qa_bits.append(f"rec_raw_max={float(rec_raw):.3e}")
            gmres_conv_m = qa_meta.get("gmres_converged")
            if gmres_conv_m is not None:
                qa_bits.append(f"gmres_converged={bool(gmres_conv_m)}")
            f.write("! QA: " + ", ".join(qa_bits) + "\n")
            if gmres_conv_m is False:
                f.write(
                    f"! WARNING: GMRES_NOT_CONVERGED gmres_max_res={qa_meta.get('gmres_max_res')} "
                    f"gmres_tol={qa_meta.get('gmres_tol')}\n"
                )
            if n_cl > 0:
                idx_s = ",".join(str(int(i)) for i in cl_idx) if cl_idx else "unspecified"
                ghz_s = ",".join(f"{float(v)/1e9:g}" for v in cl_f) if cl_f else "unspecified"
                f.write(
                    f"! WARNING: PASSIVITY_CLAMPED_INTERP_FREQS count={n_cl} "
                    f"indices=[{idx_s}] freqs_ghz=[{ghz_s}]"
                    + (f" sv_interp_raw_max={float(sv_iraw):.9f}" if sv_iraw is not None else "")
                    + "\n"
                )
        f.write(f"# HZ S RI R {z0:g}\n")
        for k in range(n_f):
            fk = freqs_hz[k]
            Sk = S[k]
            if n_p == 2:
                vals = [Sk[0, 0], Sk[1, 0], Sk[0, 1], Sk[1, 1]]
                f.write(f"{fk:.6e} " + " ".join(f"{v.real:.10e} {v.imag:.10e}" for v in vals) + "\n")
            else:
                for i in range(n_p):
                    prefix = f"{fk:.6e} " if i == 0 else "             "
                    row_s = " ".join(f"{Sk[i, j].real:.10e} {Sk[i, j].imag:.10e}" for j in range(n_p))
                    f.write(prefix + row_s + "\n")
    return path


def resolve_touchstone_ports(meta: dict) -> Optional[List[str]]:
    port_defs = meta.get("port_defs") or meta.get("ports")
    if not port_defs:
        return port_defs

    def _pname(spec: str) -> str:
        return str(spec).split("=", 1)[0].split(":", 1)[0].strip()

    def _sig_pin(spec: str) -> str:
        rhs = str(spec).split("=", 1)[1] if "=" in str(spec) else str(spec)
        return rhs.split(":", 1)[0].strip()

    by_name = {}
    for s in port_defs:
        by_name[_pname(s)] = s
        by_name[_sig_pin(s)] = s
    ts_order = meta.get("touchstone_port_order")
    if ts_order and len(ts_order) == len(port_defs) and all(str(k) in by_name for k in ts_order):
        ordered = [by_name[str(k)] for k in ts_order]
        if len(set(ordered)) == len(port_defs):
            return ordered

    solver_cmd = [str(tok) for tok in meta.get("solver_cmd", [])]
    if "-p" in solver_cmd and not any(tok.startswith("--port") for tok in solver_cmd):
        return sorted(port_defs, key=_pname)
    return list(port_defs)


def compute_raw_sparam_metrics(S_raw: np.ndarray) -> Dict[str, float]:
    """
    Compute honest pre-symmetrization reciprocity and unclamped passivity metrics
    directly on raw solver output S_raw before any 0.5*(S + S.T) or SVD clamping.

    Returns:
      - sv_raw_max:  max_f sigma_max(S_raw[f])
      - rec_raw_max: max_f ||S_raw[f] - S_raw[f].T||_F / max(||S_raw[f]||_F, 1e-30)
      - rec_raw_abs: max_f max_{i,j} |S_raw[f,i,j] - S_raw[f,j,i]|
      - all_finite:  bool indicating every entry is finite (no NaN/Inf)
    """
    arr = np.asarray(S_raw, dtype=np.complex128)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    nf = int(arr.shape[0])
    if nf == 0 or arr.size == 0:
        return {
            "sv_raw_max": 0.0,
            "rec_raw_max": 0.0,
            "rec_raw_abs": 0.0,
            "all_finite": True,
        }
    if not bool(np.all(np.isfinite(arr))):
        return {
            "sv_raw_max": float("nan"),
            "rec_raw_max": float("nan"),
            "rec_raw_abs": float("nan"),
            "all_finite": False,
        }
    sv_raw_max = 0.0
    rec_raw_max = 0.0
    rec_raw_abs = 0.0
    for k in range(nf):
        Sk = arr[k]
        sv_k = float(np.max(np.linalg.svd(Sk, compute_uv=False))) if Sk.size else 0.0
        diff = Sk - Sk.T
        abs_k = float(np.max(np.abs(diff))) if diff.size else 0.0
        rel_k = float(np.linalg.norm(diff) / max(float(np.linalg.norm(Sk)), 1e-30))
        if sv_k > sv_raw_max:
            sv_raw_max = sv_k
        if rel_k > rec_raw_max:
            rec_raw_max = rel_k
        if abs_k > rec_raw_abs:
            rec_raw_abs = abs_k
    return {
        "sv_raw_max": float(sv_raw_max),
        "rec_raw_max": float(rec_raw_max),
        "rec_raw_abs": float(rec_raw_abs),
        "all_finite": True,
    }


def audit_sparams(
    freqs_hz: np.ndarray,
    S_pred: np.ndarray,
    ref_snp_path: Optional[str] = None,
    S_ref: Optional[np.ndarray] = None,
    stype: str = "",
    solver_res: Optional[Dict] = None,
    z0: Optional[float] = None,
) -> Dict:
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    S_pred = np.asarray(S_pred, dtype=np.complex128)
    n_f, n_p, _ = S_pred.shape

    direct_m = compute_raw_sparam_metrics(S_pred)
    sv_pred = direct_m["sv_raw_max"]
    rec_sym_rel = direct_m["rec_raw_max"]
    rec_sym_abs = direct_m["rec_raw_abs"]

    # Propagate pre-symmetrization / pre-clamp honest metrics from solver_res when available
    if solver_res is not None:
        sv_raw_max = float(solver_res.get("sv_raw_max", sv_pred))
        rec_raw_max = float(solver_res.get("rec_raw_max", solver_res.get("rec_max", rec_sym_rel)))
        rec_raw_abs = float(solver_res.get("rec_raw_abs", rec_sym_abs))
        afs_info = solver_res.get("afs_info") or {}
        sw_info = solver_res.get("sweep_info") or {}
        sv_interp_raw_max = solver_res.get(
            "sv_interp_raw_max", afs_info.get("sv_interp_raw_max", sw_info.get("sv_interp_raw_max"))
        )
        n_clamped = int(
            solver_res.get(
                "n_clamped",
                afs_info.get("n_clamped", afs_info.get("passivity_clamped_freqs", sw_info.get("n_clamped", 0))),
            ) or 0
        )
        clamped_freq_indices = list(
            solver_res.get(
                "clamped_freq_indices",
                afs_info.get("clamped_freq_indices", sw_info.get("clamped_freq_indices", [])),
            ) or []
        )
        if afs_info:
            afs_converged = bool(afs_info.get("converged", True))
        elif sw_info.get("fast_sweep"):
            afs_converged = bool(sw_info.get("converged", True))
        else:
            afs_converged = True
        gmres_converged = bool(solver_res.get("gmres_converged", True))
        gmres_max_res = solver_res.get("gmres_max_res")
        gmres_tol = solver_res.get("gmres_tol")
    else:
        sv_raw_max = sv_pred
        rec_raw_max = rec_sym_rel
        rec_raw_abs = rec_sym_abs
        sv_interp_raw_max = None
        n_clamped = 0
        clamped_freq_indices = []
        afs_converged = True
        gmres_converged = True
        gmres_max_res = None
        gmres_tol = None

    interp_fin = (sv_interp_raw_max is None) or bool(np.isfinite(sv_interp_raw_max))
    interp_passive_ok = (sv_interp_raw_max is None) or bool(np.isfinite(sv_interp_raw_max) and float(sv_interp_raw_max) <= 1.005)
    all_fin = bool(direct_m["all_finite"] and np.isfinite(sv_raw_max) and np.isfinite(rec_raw_max) and interp_fin)
    out: Dict = {
        "n_freqs": n_f,
        "n_ports": n_p,
        "sv_max": float(sv_pred) if np.isfinite(sv_pred) else float("nan"),
        "sv_raw_max": float(sv_raw_max) if np.isfinite(sv_raw_max) else float("nan"),
        "rec_max": float(rec_raw_max),
        "rec_raw_max": float(rec_raw_max),
        "rec_raw_abs": float(rec_raw_abs),
        "rec_sym_max": float(rec_sym_rel),
        "n_clamped": int(n_clamped),
        "clamped_freq_indices": clamped_freq_indices,
        "afs_converged": bool(afs_converged),
        "gmres_converged": bool(gmres_converged),
        "gmres_ok": bool(gmres_converged),
        "all_finite": all_fin,
        "passive_ok": bool(all_fin and sv_raw_max <= 1.005 and interp_passive_ok),
        "reciprocal_ok": bool(all_fin and rec_raw_max <= 1e-2),
    }
    if gmres_max_res is not None:
        out["gmres_max_res"] = float(gmres_max_res) if np.isfinite(float(gmres_max_res)) else float("nan")
    if gmres_tol is not None:
        out["gmres_tol"] = float(gmres_tol)
    if sv_interp_raw_max is not None:
        out["sv_interp_raw_max"] = float(sv_interp_raw_max) if np.isfinite(sv_interp_raw_max) else float("nan")

    f_cmp = freqs_hz
    S_pred_cmp = S_pred
    z0_ref: Optional[float] = None
    if S_ref is None and ref_snp_path is not None and os.path.exists(ref_snp_path):
        f_ref, S_ref_raw, z0_ref = read_touchstone_snp(ref_snp_path, return_z0=True)
        if len(f_ref) == n_f and n_f > 0 and np.max(np.abs(f_ref - freqs_hz)) <= 1e3:
            S_ref = S_ref_raw
            out["n_overlap_freqs"] = int(n_f)
            out["ref_overlap_ok"] = True
        else:
            # Match exact overlapping frequency points (NEVER fabricate rms_all on zero overlap!)
            ov_p, ov_r = [], []
            if len(f_ref) > 0 and n_f > 0:
                for kr, fr in enumerate(f_ref):
                    jp = int(np.argmin(np.abs(freqs_hz - fr)))
                    if abs(freqs_hz[jp] - fr) <= max(1e6, 1e-4 * max(abs(fr), 1.0)):
                        ov_p.append(jp)
                        ov_r.append(kr)
            if ov_p:
                f_cmp = freqs_hz[ov_p]
                S_pred_cmp = S_pred[ov_p]
                S_ref = S_ref_raw[ov_r]
                out["n_overlap_freqs"] = len(ov_p)
                out["ref_overlap_ok"] = True
            else:
                out["n_overlap_freqs"] = 0
                out["ref_overlap_ok"] = False
                sim_rng = (
                    f"[{float(np.min(freqs_hz))/1e9:g}, {float(np.max(freqs_hz))/1e9:g}] GHz"
                    if n_f > 0 else "[]"
                )
                ref_rng = (
                    f"[{float(np.min(f_ref))/1e9:g}, {float(np.max(f_ref))/1e9:g}] GHz"
                    if len(f_ref) > 0 else "[]"
                )
                out["ref_overlap_warning"] = (
                    f"No overlapping frequency points between simulation {sim_rng} and reference {ref_rng}; "
                    "refusing to fabricate S-RMS."
                )
                S_ref = None
    elif S_ref is not None:
        out["n_overlap_freqs"] = int(len(f_cmp))
        out["ref_overlap_ok"] = True

    if z0 is not None:
        z0_eff = float(z0)
    elif solver_res is not None and solver_res.get("z0") is not None:
        z0_eff = float(solver_res["z0"])
    elif z0_ref is not None:
        z0_eff = float(z0_ref)
    else:
        z0_eff = 50.0
    out["z0"] = z0_eff

    if S_ref is not None:
        S_ref = np.asarray(S_ref, dtype=np.complex128)
        if S_ref.ndim != 3 or S_ref.shape[1:] != S_pred_cmp.shape[1:]:
            raise ValueError(
                f"Port count mismatch between simulated S-parameters ({S_pred_cmp.shape[1]} ports, shape={S_pred_cmp.shape}) "
                f"and reference S-parameters ({S_ref.shape[1] if S_ref.ndim == 3 else '?'} ports, shape={S_ref.shape}); "
                "refusing silent NumPy broadcasting."
            )
        if S_ref.shape[0] != S_pred_cmp.shape[0]:
            raise ValueError(
                f"Frequency count mismatch between simulated S-parameters ({S_pred_cmp.shape[0]} freqs) "
                f"and reference S-parameters ({S_ref.shape[0]} freqs)."
            )
        diff = np.abs(S_pred_cmp - S_ref)
        sv_ref = max(float(np.max(np.linalg.svd(S_ref[k], compute_uv=False))) for k in range(len(f_cmp)))
        out["rms_all"] = round(float(np.sqrt(np.mean(diff ** 2))), 6)
        out["max_all"] = round(float(np.max(diff)), 6)
        out["ref_sv_max"] = round(sv_ref, 6)
        out["abs_sv_diff"] = round(abs(sv_pred - sv_ref), 6)

        for label, mask in [
            ("0_40g", f_cmp <= 40.01e9),
            ("0_60g", f_cmp <= 60.01e9),
            ("lt30", f_cmp < 30.0e9),
            ("30_110", (f_cmp >= 30.0e9) & (f_cmp <= 110.0e9)),
            ("110_200", f_cmp > 110.0e9),
        ]:
            if np.any(mask):
                out[f"rms_{label}"] = round(float(np.sqrt(np.mean(diff[mask] ** 2))), 6)

        if n_p >= 2:
            out["rms_pdn"] = round(float(np.sqrt(np.mean(diff[:, :2, :2] ** 2))), 5)
            i_low = int(np.argmin(np.abs(f_cmp - (0.5e9 if n_p == 2 else 1.0e9))))
            if f_cmp[i_low] == 0.0 and len(f_cmp) > 1:
                i_low = 1
            f_l = f_cmp[i_low]
            if f_l > 0.0:
                try:
                    def _c_ext(S2):
                        Y2 = np.linalg.solve(np.eye(2) + S2, np.eye(2) - S2) / z0_eff
                        Z2 = np.linalg.inv(Y2)
                        Zuse = (Z2[0, 0] + Z2[1, 1] - Z2[0, 1] - Z2[1, 0]) if n_p == 2 else Z2[0, 0]
                        return float(-1.0 / (2.0 * np.pi * f_l * Zuse.imag) * 1e12)
                    cp_, ce_ = _c_ext(S_pred_cmp[i_low, :2, :2]), _c_ext(S_ref[i_low, :2, :2])
                    if abs(ce_) > 1e-12:
                        out["C_pdn_peec_pF"] = round(cp_, 4)
                        out["C_pdn_ref_pF"] = round(ce_, 4)
                        out["C_pdn_err_pct"] = round((cp_ - ce_) / ce_ * 100.0, 2)
                except np.linalg.LinAlgError:
                    pass
        if n_p >= 3:
            out["rms_ind1"] = round(float(np.sqrt(np.mean(diff[:, 2, 2] ** 2))), 5)
            i10 = int(np.argmin(np.abs(f_cmp - 10e9)))
            if f_cmp[i10] > 0.0:
                f10 = f_cmp[i10]
                Zp = z0_eff * (1.0 + S_pred_cmp[i10, 2, 2]) / (1.0 - S_pred_cmp[i10, 2, 2])
                Ze = z0_eff * (1.0 + S_ref[i10, 2, 2]) / (1.0 - S_ref[i10, 2, 2])
                Lp, Le = Zp.imag / (2 * np.pi * f10) * 1e9, Ze.imag / (2 * np.pi * f10) * 1e9
                Qp, Qe = Zp.imag / max(Zp.real, 1e-12), Ze.imag / max(Ze.real, 1e-12)
                if abs(Le) > 1e-12 and abs(Qe) > 1e-12:
                    out["IND1_L_err_pct"] = round(float((Lp - Le) / Le * 100.0), 2)
                    out["IND1_Q_err_pct"] = round(float((Qp - Qe) / Qe * 100.0), 2)
        if n_p >= 5:
            out["rms_cpw"] = round(float(np.sqrt(np.mean(diff[:, -2:, -2:] ** 2))), 5)
    return out
