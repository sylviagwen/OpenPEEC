#!/usr/bin/env python3
"""
Demo 02: IHP SG13G2 100-200 GHz Sub-THz D-Band Edge-Coupled Balun (26 pts)
Compares OpenPEEC v0.7.5 against open-source AWS Palace 3D FEM (AMR5).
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
    parse_touchstone_qa_header,
    read_touchstone,
    run_openpeec_cli,
    write_demo_qa_json,
)


def main() -> dict:
    ap = argparse.ArgumentParser(description="Run OpenPEEC Demo 02 (100-200 GHz D-Band Balun)")
    ap.add_argument("--out", default=str(DEMO_DIR / "out_openpeec.s3p"), help="Output Touchstone path")
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    out_snp = Path(args.out)
    out_snp.parent.mkdir(parents=True, exist_ok=True)
    extra = ["--device", args.device]
    if args.threads is not None:
        extra.extend(["--threads", str(args.threads)])

    print("=== [Demo 02] IHP SG13G2 100-200 GHz D-Band Balun (26 pts, AFS) ===")
    perf = run_openpeec_cli(
        gds_path=DEMO_DIR / "A03_DBand_Balun_140_170G.gds",
        proc_path=STACKUP_DIR / "ihp_sg13g2_nosub.proc",
        freq_spec="100:200:4",
        ports=["P1=P1_S:P1_G", "P2=P2_S:P2_G", "P3=P3_S:P3_G"],
        out_snp=out_snp,
        extra_args=extra,
    )

    f_p, S_p = read_touchstone(out_snp)
    sv_max, rec_max = audit_passivity_reciprocity(S_p)
    comps = {}
    for key, fname in [
        ("vs_palace_amr5", "ref_palace_amr5.s3p"),
    ]:
        ref_p = DEMO_DIR / fname
        if ref_p.is_file():
            fr, Sr = read_touchstone(ref_p)
            comps[key] = compare_sparams(f_p, S_p, fr, Sr)

    qa = audit_demo_qa(f_p, S_p, solver_res=parse_touchstone_qa_header(out_snp) or None)
    write_demo_qa_json(out_snp, qa, extra={"id": "demo_02_dband_balun_200g", **perf, "comparisons": comps})

    print(
        f"[Demo 02 RESULT] wall={perf['wall_s']:.2f}s | peak_RAM={perf['peak_ram_gb']:.2f} GB | "
        f"sv_max={sv_max:.6f} | rec_max={rec_max:.1e} | "
        f"vs_Palace_AMR5 S-RMS={comps.get('vs_palace_amr5', {}).get('s_rms_pct', '-')}% "
        f"(max|dS21|={comps.get('vs_palace_amr5', {}).get('max_ds21_db', '-')} dB)"
    )
    if not qa["qa_passed"]:
        print(f"[Demo 02 QA_FAIL] {qa['qa_failures']}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    return {"id": "demo_02_dband_balun_200g", **perf, "sv_max": sv_max, "rec_max": rec_max, "comparisons": comps, "qa": qa}


if __name__ == "__main__":
    main()
