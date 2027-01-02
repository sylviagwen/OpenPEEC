#!/usr/bin/env python3
"""
Shared utilities for the OpenPEEC IHP SG13G2 open-source demo suite.
Zero hardcoded paths — all locations resolve relative to this file.
"""
from __future__ import annotations

import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DEMOS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMOS_ROOT.parent
STACKUP_DIR = DEMOS_ROOT / "stackup"
RESULTS_DIR = DEMOS_ROOT / "results"


def find_openpeec_cmd() -> List[str]:
    """Locate the OpenPEEC CLI launcher relative to demos/, via PATH, or fallback to `python -m openpeec`."""
    env_bin = os.environ.get("OPENPEEC_BIN")
    if env_bin and Path(env_bin).is_file():
        return [str(Path(env_bin))]
    cand = PROJECT_ROOT / "bin" / "openpeec"
    if cand.is_file():
        return [str(cand)]
    if (PROJECT_ROOT / "openpeec").is_dir():
        return [sys.executable, "-m", "openpeec"]
    which = shutil.which("openpeec")
    if which:
        return [str(Path(which))]
    raise FileNotFoundError(
        "Cannot locate `openpeec` executable. Set OPENPEEC_BIN or ensure `bin/openpeec` or `openpeec/` exists."
    )


def find_openpeec_bin() -> Path:
    """Locate the OpenPEEC CLI launcher relative to demos/ or via PATH."""
    env_bin = os.environ.get("OPENPEEC_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    cand = PROJECT_ROOT / "bin" / "openpeec"
    if cand.is_file():
        return cand
    which = shutil.which("openpeec")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "Cannot locate `openpeec` executable. Set OPENPEEC_BIN or ensure `bin/openpeec` exists."
    )


def ensure_openpeec_importable() -> None:
    """Add OpenPEEC repository root to sys.path when invoked directly via Python."""
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path and (PROJECT_ROOT / "openpeec").is_dir():
        sys.path.insert(0, root_str)


def read_touchstone(path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """Read Touchstone 1.0 or 2.0 (.s1p/.s2p/.s3p/...) returning (freqs_hz, S[nf, np, np])."""
    p = Path(path)
    ext = p.suffix.lower()
    if len(ext) < 4 or not ext.startswith(".s") or not ext.endswith("p"):
        raise ValueError(f"Unsupported Touchstone extension: {p}")
    n_p = int(ext[2:-1])
    unit = 1e9
    fmt = "MA"
    mfmt = "FULL"
    in_data = True
    nums: List[float] = []

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("["):
                up = line.upper()
                if "[VERSION]" in up:
                    in_data = False
                elif "[MATRIX FORMAT]" in up:
                    mfmt = up.split()[-1]
                elif "[NETWORK DATA]" in up:
                    in_data = True
                elif "[END]" in up:
                    in_data = False
                continue
            if line.startswith("#"):
                toks = line.upper().split()
                if "GHZ" in toks:
                    unit = 1e9
                elif "MHZ" in toks:
                    unit = 1e6
                elif "KHZ" in toks:
                    unit = 1e3
                elif "HZ" in toks:
                    unit = 1.0
                for key in ("RI", "MA", "DB"):
                    if key in toks:
                        fmt = key
                continue
            if not in_data:
                continue
            nums.extend(float(tok) for tok in line.split())

    def _to_complex(pairs: np.ndarray) -> np.ndarray:
        if fmt == "RI":
            return pairs[..., 0] + 1j * pairs[..., 1]
        if fmt == "MA":
            return pairs[..., 0] * np.exp(1j * np.deg2rad(pairs[..., 1]))
        if fmt == "DB":
            return (10.0 ** (pairs[..., 0] / 20.0)) * np.exp(1j * np.deg2rad(pairs[..., 1]))
        raise ValueError(f"Unknown Touchstone format: {fmt}")

    if mfmt in ("LOWER", "UPPER"):
        n_ent = n_p * (n_p + 1) // 2
        arr = np.asarray(nums, dtype=np.float64).reshape(-1, 1 + 2 * n_ent)
        freqs = arr[:, 0] * unit
        vals = _to_complex(arr[:, 1:].reshape(-1, n_ent, 2))
        S = np.zeros((len(freqs), n_p, n_p), dtype=np.complex128)
        idx = 0
        if mfmt == "LOWER":
            for r in range(n_p):
                for c in range(r + 1):
                    S[:, r, c] = vals[:, idx]
                    S[:, c, r] = vals[:, idx]
                    idx += 1
        else:
            for r in range(n_p):
                for c in range(r, n_p):
                    S[:, r, c] = vals[:, idx]
                    S[:, c, r] = vals[:, idx]
                    idx += 1
        return freqs, S

    arr = np.asarray(nums, dtype=np.float64).reshape(-1, 1 + 2 * n_p * n_p)
    freqs = arr[:, 0] * unit
    S = _to_complex(arr[:, 1:].reshape(-1, n_p, n_p, 2))
    # Touchstone 1.0 2-port order is S11, S21, S12, S22
    if n_p == 2:
        S = np.transpose(S, (0, 2, 1))
    return freqs, S


def compare_sparams(
    f_eval: np.ndarray,
    S_eval: np.ndarray,
    f_ref: np.ndarray,
    S_ref: np.ndarray,
) -> Dict[str, float]:
    """Compare complex S-matrices over overlapping frequency range (linear interpolation)."""
    mask = (f_eval >= f_ref[0] - 1.0) & (f_eval <= f_ref[-1] + 1.0)
    fe = f_eval[mask]
    Se = S_eval[mask]
    if len(fe) == 0:
        return {"n_freqs": 0, "ref_overlap_ok": False}
    n_p = S_eval.shape[1]
    Sr = np.zeros_like(Se)
    for i in range(n_p):
        for j in range(n_p):
            Sr[:, i, j] = (
                np.interp(fe, f_ref, S_ref[:, i, j].real)
                + 1j * np.interp(fe, f_ref, S_ref[:, i, j].imag)
            )
    s_rms = float(np.sqrt(np.mean(np.abs(Se - Sr) ** 2)))
    max_ds = float(np.max(np.abs(Se - Sr)))
    out = {
        "n_freqs": int(len(fe)),
        "s_rms_pct": round(s_rms * 100.0, 2),
        "max_ds": round(max_ds, 4),
    }
    if n_p >= 2:
        s21_e = 20.0 * np.log10(np.maximum(np.abs(Se[:, 1, 0]), 1e-12))
        s21_r = 20.0 * np.log10(np.maximum(np.abs(Sr[:, 1, 0]), 1e-12))
        diff = np.abs(s21_e - s21_r)
        out["max_ds21_db"] = round(float(np.max(diff)), 3)
        out["rms_ds21_db"] = round(float(np.sqrt(np.mean(diff ** 2))), 3)
    return out


def extract_diff_inductor_lq(
    freqs_hz: np.ndarray, S: np.ndarray, z0: float = 50.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract differential inductance L_eff (nH) and quality factor Q_eff from 2-port S."""
    I2 = np.eye(2, dtype=np.complex128)
    L_nh = np.zeros(len(freqs_hz), dtype=np.float64)
    Q_eff = np.zeros(len(freqs_hz), dtype=np.float64)
    for k, f in enumerate(freqs_hz):
        Z = z0 * np.linalg.solve(I2 - S[k] + 1e-15 * I2, I2 + S[k])
        Zdiff = Z[0, 0] + Z[1, 1] - Z[0, 1] - Z[1, 0]
        w = 2.0 * np.pi * max(float(f), 1.0)
        L_nh[k] = float(Zdiff.imag / w * 1e9)
        Q_eff[k] = float(Zdiff.imag / max(abs(Zdiff.real), 1e-12))
    return L_nh, Q_eff


def audit_passivity_reciprocity(S: np.ndarray) -> Tuple[float, float]:
    S = np.asarray(S, dtype=np.complex128)
    if S.size == 0 or not bool(np.all(np.isfinite(S))):
        return float("nan"), float("nan")
    sv_max = max(float(np.max(np.linalg.svd(S[k], compute_uv=False))) for k in range(len(S)))
    rec_max = max(float(np.max(np.abs(S[k] - S[k].T))) for k in range(len(S)))
    return float(sv_max), float(rec_max)


def audit_demo_qa(
    freqs_hz: np.ndarray,
    S: np.ndarray,
    solver_res: Optional[Dict[str, Any]] = None,
    sv_tol: float = 1.005,
    rec_tol: float = 1e-2,
    srms_pct: Optional[float] = None,
    max_srms_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Honest QA gate for demo runs checking:
      - all_finite (no NaN / Inf in S-parameters or metrics)
      - sv_raw_max <= sv_tol (pre-clamp exact-sample passivity)
      - rec_raw_max <= rec_tol (pre-symmetrization reciprocity)
      - n_clamped == 0 (zero passivity clamping on exact samples)
      - afs_converged & gmres_converged
    """
    S_arr = np.asarray(S, dtype=np.complex128)
    all_fin_s = bool(S_arr.size > 0 and np.all(np.isfinite(S_arr)))
    if all_fin_s:
        sv_pred = max(float(np.max(np.linalg.svd(S_arr[k], compute_uv=False))) for k in range(len(S_arr)))
        rec_sym_abs = max(float(np.max(np.abs(S_arr[k] - S_arr[k].T))) for k in range(len(S_arr)))
        rec_sym_rel = max(
            float(np.max(np.abs(S_arr[k] - S_arr[k].T))) / max(float(np.max(np.abs(S_arr[k]))), 1e-12)
            for k in range(len(S_arr))
        )
    else:
        sv_pred = float("nan")
        rec_sym_abs = float("nan")
        rec_sym_rel = float("nan")

    if solver_res is not None:
        sv_raw_max = float(solver_res.get("sv_raw_max", sv_pred))
        rec_raw_max = float(solver_res.get("rec_raw_max", solver_res.get("rec_max", rec_sym_rel)))
        rec_raw_abs = float(solver_res.get("rec_raw_abs", rec_sym_abs))
        afs_info = solver_res.get("afs_info") or {}
        n_clamped = int(solver_res.get("n_clamped", afs_info.get("n_clamped", 0)) or 0)
        afs_converged = bool(afs_info.get("converged", True)) if afs_info else True
        gmres_converged = bool(solver_res.get("gmres_converged", True))
    else:
        sv_raw_max = sv_pred
        rec_raw_max = rec_sym_rel
        rec_raw_abs = rec_sym_abs
        n_clamped = 0
        afs_converged = True
        gmres_converged = True

    all_finite = bool(all_fin_s and math.isfinite(sv_raw_max) and math.isfinite(rec_raw_max))
    passive_ok = bool(all_finite and sv_raw_max <= sv_tol)
    reciprocal_ok = bool(all_finite and rec_raw_max <= rec_tol)
    n_clamped_ok = bool(n_clamped == 0)

    failures: List[str] = []
    if not all_finite:
        failures.append("NON-FINITE S-parameters or QA metrics (NaN/Inf)")
    if not passive_ok:
        failures.append(f"Passivity violation: sv_raw_max={sv_raw_max:.6f} > {sv_tol}")
    if not reciprocal_ok:
        failures.append(f"Reciprocity violation: rec_raw_max={rec_raw_max:.3e} > {rec_tol:.1e}")
    if not n_clamped_ok:
        failures.append(f"Passivity clamping detected: n_clamped={n_clamped} != 0")
    if not afs_converged:
        failures.append("AFS did NOT converge")
    if not gmres_converged:
        failures.append("Iterative GMRES did NOT converge")
    acc_ok = True
    if srms_pct is not None and max_srms_pct is not None:
        if (not math.isfinite(float(srms_pct))) or float(srms_pct) > float(max_srms_pct):
            acc_ok = False
            failures.append(f"Reference accuracy violation: S-RMS={float(srms_pct):.2f}% > {float(max_srms_pct):.2f}%")

    return {
        "n_freqs": int(len(freqs_hz)),
        "n_ports": int(S_arr.shape[1]) if S_arr.ndim == 3 else 0,
        "all_finite": all_finite,
        "sv_max": float(sv_pred) if math.isfinite(sv_pred) else None,
        "sv_raw_max": float(sv_raw_max) if math.isfinite(sv_raw_max) else None,
        "rec_max": float(rec_raw_max) if math.isfinite(rec_raw_max) else None,
        "rec_raw_max": float(rec_raw_max) if math.isfinite(rec_raw_max) else None,
        "rec_raw_abs": float(rec_raw_abs) if math.isfinite(rec_raw_abs) else None,
        "n_clamped": int(n_clamped),
        "passive_ok": passive_ok,
        "reciprocal_ok": reciprocal_ok,
        "afs_converged": afs_converged,
        "gmres_converged": gmres_converged,
        "accuracy_ok": acc_ok,
        "srms_pct": round(float(srms_pct), 4) if srms_pct is not None and math.isfinite(float(srms_pct)) else None,
        "max_srms_pct": float(max_srms_pct) if max_srms_pct is not None else None,
        "qa_passed": bool(len(failures) == 0),
        "qa_failures": failures,
    }


def parse_touchstone_qa_header(out_snp: Path) -> Dict[str, Any]:
    """Extract pre-symmetrization / pre-clamp `! QA:` metadata written by OpenPEEC CLI."""
    out: Dict[str, Any] = {}
    if not out_snp.is_file():
        return out
    try:
        with out_snp.open("r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                if s.startswith("#") or (not s.startswith("!")):
                    break
                if "! QA:" in s:
                    m_cl = re.search(r"n_clamped\s*=\s*(\d+)", s)
                    if m_cl:
                        out["n_clamped"] = int(m_cl.group(1))
                    m_sv = re.search(r"sv_raw_max\s*=\s*([0-9eE.+\-]+)", s)
                    if m_sv:
                        out["sv_raw_max"] = float(m_sv.group(1))
                    m_rc = re.search(r"rec_raw_max\s*=\s*([0-9eE.+\-]+)", s)
                    if m_rc:
                        out["rec_raw_max"] = float(m_rc.group(1))
    except Exception:
        pass
    return out


def qa_json_path_for(out_snp: Path) -> Path:
    return Path(str(out_snp) + ".qa.json")


def write_demo_qa_json(out_snp: Path, qa: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Path:
    qp = qa_json_path_for(out_snp)
    payload = dict(qa)
    hdr_qa = parse_touchstone_qa_header(out_snp)
    if hdr_qa:
        if "rec_raw_max" in hdr_qa and (payload.get("rec_raw_max") in (None, 0.0)):
            payload["rec_raw_max"] = float(hdr_qa["rec_raw_max"])
            payload["rec_max"] = float(hdr_qa["rec_raw_max"])
        if "sv_raw_max" in hdr_qa and payload.get("sv_raw_max") is not None:
            payload["sv_raw_max"] = float(max(float(payload["sv_raw_max"]), float(hdr_qa["sv_raw_max"])))
        if "n_clamped" in hdr_qa:
            payload["n_clamped"] = max(int(payload.get("n_clamped", 0) or 0), int(hdr_qa["n_clamped"]))
    if extra:
        payload.update(extra)
    payload["out_snp"] = str(out_snp.resolve())
    qp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return qp


def verify_demo_outputs(
    out_snp: Path,
    qa_json: Optional[Path] = None,
    sv_tol: float = 1.005,
    rec_tol: float = 1e-2,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """
    Independent post-run verification of a demo's Touchstone + QA JSON outputs.
    Used by `run_all_demos.py` so PASS can NEVER be granted on rc==0 alone!
    """
    failures: List[str] = []
    metrics: Dict[str, Any] = {}
    if not out_snp.is_file():
        return False, metrics, [f"Missing output Touchstone: {out_snp}"]

    try:
        f_out, S_out = read_touchstone(out_snp)
        hdr_qa = parse_touchstone_qa_header(out_snp)
        snp_qa = audit_demo_qa(f_out, S_out, solver_res=hdr_qa or None, sv_tol=sv_tol, rec_tol=rec_tol)
        metrics.update(snp_qa)
        if not snp_qa["qa_passed"]:
            failures.extend(f"Touchstone: {msg}" for msg in snp_qa["qa_failures"])
    except Exception as exc:
        failures.append(f"Failed to parse Touchstone {out_snp}: {exc}")

    qp = qa_json if qa_json is not None else qa_json_path_for(out_snp)
    if qp.is_file():
        try:
            qdata = json.loads(qp.read_text(encoding="utf-8"))
            metrics["qa_json"] = qdata
            if not qdata.get("all_finite", False):
                failures.append("QA JSON: all_finite is False")
            sv_r = qdata.get("sv_raw_max")
            if sv_r is None or not math.isfinite(float(sv_r)) or float(sv_r) > sv_tol or not qdata.get("passive_ok", False):
                failures.append(f"QA JSON: passivity failed (sv_raw_max={sv_r}, passive_ok={qdata.get('passive_ok')})")
            rec_r = qdata.get("rec_raw_max")
            if rec_r is None or not math.isfinite(float(rec_r)) or float(rec_r) > rec_tol or not qdata.get("reciprocal_ok", False):
                failures.append(f"QA JSON: reciprocity failed (rec_raw_max={rec_r}, reciprocal_ok={qdata.get('reciprocal_ok')})")
            n_cl = int(qdata.get("n_clamped", 0) or 0)
            if n_cl != 0:
                failures.append(f"QA JSON: exact-sample clamping detected (n_clamped={n_cl})")
            if not qdata.get("qa_passed", False):
                for msg in qdata.get("qa_failures", []):
                    if msg not in failures:
                        failures.append(f"QA JSON: {msg}")
        except Exception as exc:
            failures.append(f"Failed to parse QA JSON {qp}: {exc}")
    else:
        failures.append(f"Missing honest QA sidecar JSON: {qp}")

    return len(failures) == 0, metrics, failures


def run_openpeec_cli(
    gds_path: Path,
    proc_path: Path,
    freq_spec: str,
    ports: List[str],
    out_snp: Path,
    extra_args: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Invoke `openpeec run` as a clean subprocess and measure exact wall time & child peak RSS."""
    cmd = find_openpeec_cmd() + [
        "run",
        str(gds_path),
        "--proc",
        str(proc_path),
        "--freq",
        freq_spec,
        "--out",
        str(out_snp),
    ]
    for p in ports:
        cmd.extend(["-p", p])
    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    if (PROJECT_ROOT / "openpeec").is_dir():
        cur_pp = env.get("PYTHONPATH", "")
        root_s = str(PROJECT_ROOT)
        if root_s not in cur_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{root_s}{os.pathsep}{cur_pp}" if cur_pp else root_s

    t0 = time.perf_counter()
    cp = subprocess.run(cmd, check=False, env=env)
    wall_s = time.perf_counter() - t0
    if cp.returncode != 0:
        raise RuntimeError(f"OpenPEEC CLI exited with code {cp.returncode}: {' '.join(cmd)}")

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    # On Linux ru_maxrss is in KiB; on macOS it is in bytes
    rss_gb = (ru.ru_maxrss / (1024.0 ** 3)) if sys.platform == "darwin" else (ru.ru_maxrss / (1024.0 ** 2))
    return {"wall_s": round(wall_s, 2), "peak_ram_gb": round(rss_gb, 2)}
