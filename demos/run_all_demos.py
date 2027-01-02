#!/usr/bin/env python3
"""
One-click runner for the OpenPEEC v0.7.3 open-source IHP SG13G2 Demo Suite.
Runs all 4 benchmarks sequentially, prints a summary table, and regenerates social showcase figures.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

DEMOS_ROOT = Path(__file__).resolve().parent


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
         DEMOS_ROOT / "demo_01_silicon_spiral_vna" / "run.py", ["--device", args.device]),
        ("2", "Demo 02: 100-200 GHz D-Band Balun (AWS Palace 3D FEM AMR5)",
         DEMOS_ROOT / "demo_02_dband_balun_200g" / "run.py", ["--device", args.device]),
        ("3", "Demo 03: 40 nm MIM Balun 7,811 polys (AWS Palace 3D FEM AMR2)",
         DEMOS_ROOT / "demo_03_mim_balun_40nm" / "run.py", ["--device", args.device]),
        ("4", "Demo 04: 64-Bypass (3,840-Finger) Chip-Scale RF Frontend",
         DEMOS_ROOT / "demo_04_high_bypass_chip_scale" / "run.py", []),
    ]

    summary = []
    t_all0 = time.perf_counter()
    for tag, title, script, extra in jobs:
        if tag not in selected:
            continue
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
        rc, dt = _run_py(script, extra)
        summary.append((tag, title, "PASS" if rc == 0 else f"FAIL({rc})", dt))

    print(f"\n{'=' * 78}\nOpenPEEC IHP SG13G2 Demo Suite Summary (total {time.perf_counter() - t_all0:.1f}s)\n{'=' * 78}")
    for tag, title, st, dt in summary:
        print(f"  [{tag}] {st:8s} {dt:7.1f}s  {title}")

    if not args.skip_plot:
        plot_script = DEMOS_ROOT / "plot_social_showcase.py"
        if plot_script.is_file():
            print("\n=== Regenerating 300 DPI Showcase Charts ===", flush=True)
            rc_p, _ = _run_py(plot_script, [])
            if rc_p != 0:
                print(f"[WARN] plot_social_showcase.py exited with {rc_p}")

    return 0 if all(st == "PASS" for _, _, st, _ in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
