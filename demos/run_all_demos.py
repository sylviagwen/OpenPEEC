#!/usr/bin/env python3
"""
One-click runner for the OpenPEEC v0.7.5 open-source IHP SG13G2 Demo Suite.
Runs all 4 benchmarks sequentially, independently audits honest QA metrics
(all_finite, sv_raw_max/passive_ok, rec_raw_max/reciprocal_ok, n_clamped==0),
prints a summary table (marking QA_FAIL and exiting non-zero on any violation),
and regenerates social showcase figures.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

DEMOS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMOS_ROOT))

from _common import qa_json_path_for, verify_demo_outputs  # noqa: E402


def _run_py(script: Path, extra: list[str]) -> tuple[int, float]:
    t0 = time.perf_counter()
    cp = subprocess.run([sys.executable, str(script), *extra], check=False)
    return cp.returncode, time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all OpenPEEC IHP SG13G2 open-source demos")
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--skip-plot", action="store_true", help="Skip regenerating showcase PNGs")
    ap.add_argument("--only", nargs="*", help="Optional subset: 1 2 3 4")
    args = ap.parse_args()

    selected = set(args.only) if args.only else {"1", "2", "3", "4"}
    jobs = [
        ("1", "Demo 01: Real Silicon 6.2 nH Spiral (Wafer VNA + AWS Palace 3D FEM)",
         DEMOS_ROOT / "demo_01_silicon_spiral_vna" / "run.py",
         DEMOS_ROOT / "demo_01_silicon_spiral_vna" / "out_openpeec.s2p",
         ["--device", args.device]),
        ("2", "Demo 02: 100-200 GHz D-Band Balun (AWS Palace 3D FEM AMR5)",
         DEMOS_ROOT / "demo_02_dband_balun_200g" / "run.py",
         DEMOS_ROOT / "demo_02_dband_balun_200g" / "out_openpeec.s3p",
         ["--device", args.device]),
        ("3", "Demo 03: 40 nm MIM Balun 7,811 polys (AWS Palace 3D FEM AMR2)",
         DEMOS_ROOT / "demo_03_mim_balun_40nm" / "run.py",
         DEMOS_ROOT / "demo_03_mim_balun_40nm" / "out_openpeec.s3p",
         ["--device", args.device]),
        ("4", "Demo 04: 64-Bypass (3,840-Finger) Chip-Scale RF Frontend",
         DEMOS_ROOT / "demo_04_high_bypass_chip_scale" / "run.py",
         DEMOS_ROOT / "demo_04_high_bypass_chip_scale" / "out_openpeec.s3p",
         []),
    ]

    summary = []
    any_qa_fail = False
    t_all0 = time.perf_counter()
    for tag, title, script, out_snp, extra in jobs:
        if tag not in selected:
            continue
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
        # Remove stale outputs so previous runs can never falsely satisfy the QA audit
        qp = qa_json_path_for(out_snp)
        for stale in (out_snp, qp):
            if stale.is_file():
                stale.unlink()
        rc, dt = _run_py(script, [*extra, "--out", str(out_snp)])
        qa_ok, qa_metrics, qa_failures = verify_demo_outputs(out_snp, qp)
        if rc == 0 and qa_ok:
            st = "PASS"
        elif rc == 3 or (rc == 0 and not qa_ok):
            st = "QA_FAIL"
            any_qa_fail = True
            print(f"[QA_FAIL] Demo {tag} failed honest QA gate: {qa_failures}", flush=True)
        else:
            st = f"FAIL({rc})"
            if not qa_ok:
                print(f"[QA_FAIL] Demo {tag} rc={rc}, QA details: {qa_failures}", flush=True)
        summary.append((tag, title, st, dt, qa_metrics))

    print(f"\n{'=' * 78}\nOpenPEEC IHP SG13G2 Demo Suite Summary (total {time.perf_counter() - t_all0:.1f}s)\n{'=' * 78}")
    for tag, title, st, dt, qm in summary:
        qjson = qm.get("qa_json", qm)
        sv_s = qjson.get("sv_raw_max", "-")
        rec_s = qjson.get("rec_raw_max", "-")
        cl_s = qjson.get("n_clamped", "-")
        rec_disp = f"{rec_s:.1e}" if isinstance(rec_s, (int, float)) else str(rec_s)
        print(f"  [{tag}] {st:8s} {dt:7.1f}s  sv_raw={sv_s} rec_raw={rec_disp} clamped={cl_s}  {title}")

    if not args.skip_plot:
        plot_script = DEMOS_ROOT / "plot_social_showcase.py"
        if plot_script.is_file():
            print("\n=== Regenerating 300 DPI Showcase Charts ===", flush=True)
            rc_p, _ = _run_py(plot_script, [])
            if rc_p != 0:
                print(f"[WARN] plot_social_showcase.py exited with {rc_p}")

    if all(st == "PASS" for _, _, st, _, _ in summary):
        return 0
    return 3 if any_qa_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
