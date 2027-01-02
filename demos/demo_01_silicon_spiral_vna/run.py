#!/usr/bin/env python3
"""
Demo 01: Real Fabricated IHP SG13G2 6.2 nH Spiral Inductor (0.5-14 GHz, 28 pts)
Compares OpenPEEC v0.7.5 against:
  - Real silicon wafer VNA measurement (de-embedded)
  - Open-source AWS Palace 3D FEM (1 um conformal 3D passivation)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR.parent))

from _common import (  # noqa: E402
    STACKUP_DIR,
    audit_demo_qa,
    audit_passivity_reciprocity,
    compare_sparams,
    extract_diff_inductor_lq,
    parse_touchstone_qa_header,
    read_touchstone,
    run_openpeec_cli,
    write_demo_qa_json,
)


def main() -> dict:
    ap = argparse.ArgumentParser(description="Run OpenPEEC Demo 01 (IHP SG13G2 6.2 nH Silicon Spiral)")
    ap.add_argument("--out", default=str(DEMO_DIR / "out_openpeec.s2p"), help="Output Touchstone path")
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    out_snp = Path(args.out)
    out_snp.parent.mkdir(parents=True, exist_ok=True)
    extra = ["--device", args.device]
    if args.threads is not None:
        extra.extend(["--threads", str(args.threads)])

    print("=== [Demo 01] IHP SG13G2 6.2 nH Real Silicon Spiral (0.5-14 GHz, 28 pts) ===")
    perf = run_openpeec_cli(
        gds_path=DEMO_DIR / "A01_L6n2_Spiral_VNA_Palace.gds",
        proc_path=STACKUP_DIR / "ihp_sg13g2.proc",
        freq_spec="0.5:14:0.5",
        ports=["P1=P1_S:P1_G", "P2=P2_S:P2_G"],
        out_snp=out_snp,
        extra_args=extra,
    )

    f_p, S_p = read_touchstone(out_snp)
    sv_max, rec_max = audit_passivity_reciprocity(S_p)
    L_p, Q_p = extract_diff_inductor_lq(f_p, S_p)
    comps = {}
    for key, fname in [
        ("vs_vna_measured", "ref_vna_measured.s2p"),
        ("vs_palace_fem", "ref_palace_fem.s2p"),
    ]:
        ref_p = DEMO_DIR / fname
        if ref_p.is_file():
            fr, Sr = read_touchstone(ref_p)
            comps[key] = compare_sparams(f_p, S_p, fr, Sr)

    qa = audit_demo_qa(f_p, S_p, solver_res=parse_touchstone_qa_header(out_snp) or None)
    write_demo_qa_json(out_snp, qa, extra={"id": "demo_01_silicon_spiral_vna", **perf, "comparisons": comps})

    print(
        f"[Demo 01 RESULT] wall={perf['wall_s']:.2f}s | peak_RAM={perf['peak_ram_gb']:.2f} GB | "
        f"sv_max={sv_max:.6f} | rec_max={rec_max:.1e} | Q_peak={Q_p.max():.2f} | "
        f"vs_VNA={comps.get('vs_vna_measured', {}).get('s_rms_pct', '-')}% | "
        f"vs_Palace={comps.get('vs_palace_fem', {}).get('s_rms_pct', '-')}%"
    )
    if not qa["qa_passed"]:
        print(f"[Demo 01 QA_FAIL] {qa['qa_failures']}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    return {"id": "demo_01_silicon_spiral_vna", **perf, "sv_max": sv_max, "rec_max": rec_max, "comparisons": comps, "qa": qa}


if __name__ == "__main__":
    main()
