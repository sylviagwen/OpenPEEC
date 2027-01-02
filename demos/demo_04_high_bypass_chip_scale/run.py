#!/usr/bin/env python3
"""
Demo 04: Open-Source IHP SG13G2 Chip-Scale High-Bypass RF Frontend (0.3-15.0 GHz, 50 pts)
  - 64 tiled Metal4/Metal5 fine-pitch bypass MOM cells (3,840 fine 0.35 um fingers, 7.08 pF)
  - Dual-stage TopMetal2 RF spiral matching inductors + shunt bias-feed to decoupled VDD bus
  - Grounded 7-layer perimeter sealring (480 x 507 um die)

Demonstrates OpenPEEC v0.7.5 GPU Archetype MBF Bypass Compression + 2.5D ML-bbFMM v2.0 +
Strictly-Passive AFS on an open-source 64-bypass chip-scale RF frontend layout.
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR.parent))

from _common import (  # noqa: E402
    STACKUP_DIR,
    audit_demo_qa,
    audit_passivity_reciprocity,
    ensure_openpeec_importable,
    write_demo_qa_json,
)


def main() -> dict:
    ap = argparse.ArgumentParser(description="Run OpenPEEC Demo 04 (IHP SG13G2 64-Bypass RF Chip)")
    ap.add_argument("--out", default=str(DEMO_DIR / "out_openpeec.s3p"), help="Output Touchstone path")
    ap.add_argument("--regenerate-gds", action="store_true", help="Regenerate GDS before solving")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    gds_path = DEMO_DIR / "ihp_64bypass_rf_chip.gds"
    if args.regenerate_gds or not gds_path.is_file():
        from generate_ihp_rf_bypass_chip import generate_chip

        info = generate_chip(gds_path)
        print(f"[Demo 04] Generated open-source GDS: {info['n_bypass_cells']} bypass MOMs ({info['total_mom_fingers']} fingers)")

    ensure_openpeec_importable()
    from openpeec import HAS_CUPY
    from openpeec.mesher import build_gds_mesh
    from openpeec.postprocess import write_touchstone_snp
    from openpeec.solver_fmm import solve_mesh_fmm_gpu
    from openpeec.solver_haca import solve_mesh_haca_gpu
    from openpeec.stackup import load_process

    out_snp = Path(args.out)
    out_snp.parent.mkdir(parents=True, exist_ok=True)
    proc_path = STACKUP_DIR / "ihp_sg13g2.proc"
    ports = ["P1=P1_S:P1_G", "P2=P2_S:P2_G", "P3=P3_S:P3_G"]
    freqs_hz = np.arange(0.3, 15.05, 0.3) * 1e9  # 50 pts: 0.3..15.0 GHz

    print("=== [Demo 04] IHP SG13G2 64-Bypass (3,840-Finger) RF Chip (0.3-15.0 GHz, 50 pts) ===")
    t0 = time.perf_counter()
    pp = load_process("ihp_sg13g2", str(proc_path))
    for vs in pp.vias.values():
        if getattr(vs, "r_ohm_per_via", None) is None:
            vs.r_ohm_per_via = 0.50

    mesh = build_gds_mesh(
        str(gds_path),
        "IHP_Bypass_RF_Chip",
        pp,
        port_defs=ports,
        f_max_hz=float(freqs_hz.max()),
        gnd_outer_seg_um=30.0,
        adaptive_lanes=True,
        rf_adaptive_refine=True,
        compress_bypass_moms=True,
    )
    print(
        f"  [Mesh] N={mesh['n_nodes']:,} | F={len(mesh['filaments']):,} | P={len(mesh['panels']):,} | "
        f"Bypass MOMs compressed={len(mesh.get('bypass_mom_substructures', []))}"
    )

    if HAS_CUPY:
        res = solve_mesh_fmm_gpu(
            mesh, pp, freqs_hz, port_defs=ports, n_threads=args.threads, afs=True, verbose=True
        )
        engine = "fmm_mbf_gpu"
    else:
        res = solve_mesh_haca_gpu(
            mesh, pp, freqs_hz, port_defs=ports, n_threads=args.threads, verbose=True
        )
        engine = "haca_mbf_cpu"

    wall_s = time.perf_counter() - t0
    write_touchstone_snp(str(out_snp), freqs_hz, res["S"], port_names=res.get("port_names"))
    sv_max, rec_max = audit_passivity_reciprocity(res["S"])

    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_ram_gb = (ru.ru_maxrss / (1024.0 ** 3)) if sys.platform == "darwin" else (ru.ru_maxrss / (1024.0 ** 2))
    peak_vram_gb = float(res.get("peak_vram_gb", res.get("global_peak_vram_gb", 0.0)))

    qa = audit_demo_qa(freqs_hz, res["S"], solver_res=res)
    write_demo_qa_json(
        out_snp,
        qa,
        extra={
            "id": "demo_04_high_bypass_chip_scale",
            "engine": engine,
            "wall_s": round(wall_s, 2),
            "peak_ram_gb": round(peak_ram_gb, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
        },
    )

    print(
        f"[Demo 04 RESULT] engine={engine} | wall={wall_s:.2f}s | peak_RAM={peak_ram_gb:.2f} GB | "
        f"peak_VRAM={peak_vram_gb:.2f} GB | sv_raw={qa['sv_raw_max']} | rec_raw={qa['rec_raw_max']:.1e} | "
        f"n_clamped={qa['n_clamped']}"
    )
    if not qa["qa_passed"]:
        print(f"[Demo 04 QA_FAIL] {qa['qa_failures']}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    return {
        "id": "demo_04_high_bypass_chip_scale",
        "engine": engine,
        "wall_s": round(wall_s, 2),
        "peak_ram_gb": round(peak_ram_gb, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "sv_max": sv_max,
        "rec_max": rec_max,
        "qa": qa,
    }


if __name__ == "__main__":
    main()
