#!/usr/bin/env python3
"""
Shared utilities for the OpenPEEC IHP SG13G2 open-source demo suite.
Zero hardcoded paths — all locations resolve relative to this file.
"""
from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


DEMOS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMOS_ROOT.parent
STACKUP_DIR = DEMOS_ROOT / "stackup"
RESULTS_DIR = DEMOS_ROOT / "results"


def find_openpeec_cmd() -> Tuple[List[str], Dict[str, str]]:
    """Locate the OpenPEEC CLI command via OPENPEEC_BIN, PATH, or `python -m openpeec`."""
    env = os.environ.copy()
    env_bin = env.get("OPENPEEC_BIN")
    if env_bin and Path(env_bin).is_file():
        return [env_bin], env
    which = shutil.which("openpeec")
    if which:
        return [which], env
    if (PROJECT_ROOT / "openpeec").is_dir():
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{prev_pp}" if prev_pp else str(PROJECT_ROOT)
        return [sys.executable, "-m", "openpeec"], env
    raise FileNotFoundError(
        "Cannot locate `openpeec` CLI. Install via `pip install -e .` or set OPENPEEC_BIN."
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
    fmt = "RI"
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
    sv_max = max(float(np.max(np.linalg.svd(S[k], compute_uv=False))) for k in range(len(S)))
    rec_max = max(float(np.max(np.abs(S[k] - S[k].T))) for k in range(len(S)))
    return round(sv_max, 6), float(rec_max)


def run_openpeec_cli(
    gds_path: Path,
    proc_path: Path,
    freq_spec: str,
    ports: List[str],
    out_snp: Path,
    extra_args: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Invoke `openpeec run` as a clean subprocess and measure exact wall time & child peak RSS."""
    base_cmd, sub_env = find_openpeec_cmd()
    cmd = [
        *base_cmd,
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

    t0 = time.perf_counter()
    cp = subprocess.run(cmd, env=sub_env, check=False)
    wall_s = time.perf_counter() - t0
    if cp.returncode != 0:
        raise RuntimeError(f"OpenPEEC CLI exited with code {cp.returncode}: {' '.join(cmd)}")

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    # On Linux ru_maxrss is in KiB; on macOS it is in bytes
    rss_gb = (ru.ru_maxrss / (1024.0 ** 3)) if sys.platform == "darwin" else (ru.ru_maxrss / (1024.0 ** 2))
    return {"wall_s": round(wall_s, 2), "peak_ram_gb": round(rss_gb, 2)}
