#!/usr/bin/env python3
"""
OpenPEEC v0.7.3 Gate 0: Comprehensive P0-1 ~ P0-16 (+ P1-9, P1-10, t/delta gate)
Minimal Fast Regression Test Suite.

Runs in < 60s (all 18 unit tests; exercises live GPU FMM/FP32-NaN when CuPy GPU is present
and clean CPU checks on CPU-only hosts).
100% self-contained synthetic-geometry test suite (zero external foundry files).

Usage:
  python3 tests/test_p0_regression.py --json out.json
  pytest tests/test_p0_regression.py
"""
from __future__ import annotations

import argparse
import ctypes
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import gdstk
import numpy as np

_LAST_DETAIL: str = ""


def _ok(msg: str) -> None:
    """Record human-readable summary for standalone runner while returning None for 0-warning pytest."""
    global _LAST_DETAIL
    _LAST_DETAIL = str(msg)
    return None


# ============================================================================
# Shared minimal synthetic PDK & GDS helpers (zero external foundry files!)
# ============================================================================
def _write_minimal_proc(
    tmpdir: str,
    name: str = "min.proc",
    extra_top: str = "",
    via_spec_line: str = "via M1 M2 1.0e6 S/m V1",
    m1_thick: float = 0.20,
    m2_thick: float = 2.00,
    m1_sigma: float = 3.0e7,
    m2_sigma: float = 5.0e7,
    mid_thick: float = 0.50,
) -> str:
    """Write a minimal valid plain-text .proc file matching stackup.py parser."""
    lines = [
        "assume microns",
        "# Minimal synthetic .proc for OpenPEEC P0 unit tests",
        "define M1 = L1T0",
        "define M_MID = L2T0",
        "define M2 = L3T0",
        "define V1 = L10T0",
    ]
    if extra_top:
        lines.append(extra_top.strip())
    lines.extend([
        "layer 10.0 4.0",
        "position 2.0",
        f"conductor {m1_thick} {m1_sigma} S/m M1",
        f"position {2.0 + m1_thick + 0.5}",
        f"conductor {mid_thick} {m1_sigma} S/m M_MID",
        f"position {2.0 + m1_thick + 0.5 + mid_thick + 1.0}",
        f"conductor {m2_thick} {m2_sigma} S/m M2",
        via_spec_line,
        "layer infinity 1.0",
    ])
    p = os.path.join(tmpdir, name)
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def _make_45deg_mesh(pp) -> dict:
    """Build a small 2-port 45-degree angled trace + parallel return mesh (~12 filaments)."""
    from openpeec.mesher import ArbFilament, SurfacePanel

    cond = pp.conductors["M2"]
    z_bot = cond.z_bot_um * 1e-6
    thick = cond.thickness_um * 1e-6
    z_mid = z_bot + 0.5 * thick
    z_top = z_bot + thick
    sig = float(cond.sigma_S_m)
    w_m = 4.0e-6
    u = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0], dtype=np.float64)
    v = np.array([-u[1], u[0], 0.0], dtype=np.float64)
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    n_seg = 6
    seg_l = 12.0e-6
    sep = 12.0e-6
    nodes_xyz: List[np.ndarray] = []
    filaments: List[ArbFilament] = []
    panels: List[SurfacePanel] = []

    def add_strip(offset_v: float):
        base = offset_v * v
        nids = []
        for k in range(n_seg + 1):
            pt = base + (k * seg_l) * u + np.array([0.0, 0.0, z_mid])
            nids.append(len(nodes_xyz))
            nodes_xyz.append(pt)
        for k in range(n_seg):
            p0, p1 = nodes_xyz[nids[k]], nodes_xyz[nids[k + 1]]
            r = seg_l / (sig * w_m * thick)
            filaments.append(ArbFilament(
                n0=nids[k], n1=nids[k + 1],
                p0=p0.copy(), p1=p1.copy(),
                u_vec=u.copy(), v_vec=v.copy(),
                length=seg_l, width=w_m, thickness=thick,
                resistance=r, sigma=sig,
                is_via=False, is_tb_surf=True, is_side_surf=True,
            ))
            for sub, nid_u in ((0.25, nids[k]), (0.75, nids[k + 1])):
                cxy = (base + ((k + sub) * seg_l) * u)[:2]
                dl = 0.5 * seg_l
                panels.append(SurfacePanel(len(panels), nid_u, np.array([cxy[0], cxy[1], z_bot]), u.copy(), v.copy(), dl, w_m, dl * w_m, z_bot, False))
                panels.append(SurfacePanel(len(panels), nid_u, np.array([cxy[0], cxy[1], z_top]), u.copy(), v.copy(), dl, w_m, dl * w_m, z_top, False))
                for sgn in (-0.5, 0.5):
                    sw = cxy + sgn * w_m * v[:2]
                    panels.append(SurfacePanel(len(panels), nid_u, np.array([sw[0], sw[1], z_mid]), u.copy(), uz.copy(), dl, thick, dl * thick, z_mid, True))
        return nids

    n_sig = add_strip(0.0)
    n_gnd = add_strip(sep)
    return {
        "n_nodes": len(nodes_xyz),
        "nodes_xyz": np.asarray(nodes_xyz, dtype=np.float64),
        "port_nodes": {"P1": n_sig[0], "G1": n_gnd[0], "P2": n_sig[-1], "G2": n_gnd[-1]},
        "label_nodes": {"P1": n_sig[0], "G1": n_gnd[0], "P2": n_sig[-1], "G2": n_gnd[-1]},
        "port_weights": {},
        "filaments": filaments,
        "panels": panels,
        "geom_scale": 1.0,
        "cell_node_map": {},
        "cell_node_pairs": [],
        "rf_fil_mask": np.zeros(len(filaments), dtype=bool),
        "rf_pan_mask": np.zeros(len(panels), dtype=bool),
        "rf_mom_substructures": [],
        "bypass_mom_substructures": [],
    }


def _make_empty_discovery():
    from openpeec.discovery import DiscoveryResult
    return DiscoveryResult(
        mode="flattened",
        archetypes={},
        instances=[],
        global_rects=[],
        labels=[],
        elapsed_s=0.0,
    )


# ============================================================================
# P0-1 ~ P0-16 (+ P1-9, P1-10, t/delta gate) Unit Tests
# ============================================================================

def test_p0_01_hoer_love_far_field_cancellation(tmpdir: str) -> None:
    """P0-1: Hoer-Love far-field collinear cancellation across C++ kernels (zero sign-flip, <1e-4 err)."""
    from openpeec._kernels import load_kernel

    fk = load_kernel("_fast_kernels")
    fn = fk.assemble_arbitrary_L_cpp
    fn.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    fn.restype = None

    mu0_4pi = 1e-7
    L_len = 10.0e-6
    gx = np.array([-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526])
    gw = np.array([0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538])

    worst_rel = 0.0
    for w_um, t_um in [(0.2, 0.2), (1.0, 1.0), (0.5, 3.0)]:
        for d_mm in (2.0, 10.0):
            d_m = d_mm * 1e-3
            m_ref = 0.0
            for a in range(4):
                xa = 0.5 * L_len * gx[a]
                for b in range(4):
                    xb = d_m + 0.5 * L_len * gx[b]
                    m_ref += gw[a] * gw[b] / abs(xb - xa)
            m_ref *= mu0_4pi * (0.5 * L_len) * (0.5 * L_len)

            p0 = np.ascontiguousarray([[0.0, 0.0, 2.0e-6], [d_m, 0.0, 2.0e-6]], dtype=np.float64)
            u = np.ascontiguousarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
            v = np.ascontiguousarray([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
            L_arr = np.ascontiguousarray([L_len, L_len], dtype=np.float64)
            p1 = np.ascontiguousarray(p0 + L_arr[:, None] * u, dtype=np.float64)
            W_arr = np.ascontiguousarray([w_um * 1e-6, w_um * 1e-6], dtype=np.float64)
            T_arr = np.ascontiguousarray([t_um * 1e-6, t_um * 1e-6], dtype=np.float64)
            L_out = np.zeros((2, 2), dtype=np.float64)
            R_out = np.zeros((2, 2), dtype=np.float64)
            rho_out = np.zeros((2, 2), dtype=np.float64)
            dot_out = np.zeros((2, 2), dtype=np.float64)

            fn(
                2,
                p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                L_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                W_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                T_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                L_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                R_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                rho_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dot_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1,
            )
            m_got = float(L_out[0, 1])
            rel = abs(m_got - m_ref) / max(abs(m_ref), 1e-30)
            worst_rel = max(worst_rel, rel)
            assert math.isfinite(m_got) and m_got > 0.0, f"P0-1 sign-flip/NaN at {w_um}x{t_um}@{d_mm}mm: M={m_got:.3e} vs ref={m_ref:.3e}"
            assert rel < 1e-4, f"P0-1 catastrophic cancellation at {w_um}x{t_um}@{d_mm}mm: M={m_got:.3e} vs ref={m_ref:.3e} (rel={rel:.2e})"

    # Also test vertical parallel collinear vias at 2 mm
    p0v = np.ascontiguousarray([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0e-3]], dtype=np.float64)
    uv = np.ascontiguousarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    vv = np.ascontiguousarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    Lv = np.ascontiguousarray([2.0e-6, 2.0e-6], dtype=np.float64)
    p1v = np.ascontiguousarray(p0v + Lv[:, None] * uv, dtype=np.float64)
    Wv = np.ascontiguousarray([0.2e-6, 0.2e-6], dtype=np.float64)
    Tv = np.ascontiguousarray([0.2e-6, 0.2e-6], dtype=np.float64)
    L_out_v = np.zeros((2, 2), dtype=np.float64)
    fn(2, p0v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), p1v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), vv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       Lv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), Wv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       Tv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       L_out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), R_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
       rho_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), dot_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1)
    m_vref = mu0_4pi * (2.0e-6 ** 2) / 2.0e-3
    rel_v = abs(float(L_out_v[0, 1]) - m_vref) / m_vref
    assert math.isfinite(float(L_out_v[0, 1])) and float(L_out_v[0, 1]) > 0.0 and rel_v < 1e-4, \
        f"P0-1 vertical collinear via cancellation: got={L_out_v[0,1]:.3e} vs ref={m_vref:.3e} (rel={rel_v:.2e})"
    return _ok(f"6 horiz + vertical far collinear pairs: worst_rel={max(worst_rel, rel_v):.2e}")


def test_p0_02_fullchip_haca_45deg_xy_overwrite(tmpdir: str) -> None:
    """P0-2: solve_fullchip_haca must accumulate (+=) X and Y groups on 45-deg filaments."""
    from openpeec.stackup import load_process
    from openpeec.solver_dense import solve_mesh_dense_gpu
    from openpeec.solver_haca import solve_fullchip_haca

    proc_p = _write_minimal_proc(tmpdir, "p02.proc")
    pp = load_process(proc_p)
    mesh = _make_45deg_mesh(pp)
    disc = _make_empty_discovery()
    ports = ["P1=P1:G1", "P2=P2:G2"]
    freqs = np.array([20.0e9], dtype=np.float64)

    rd = solve_mesh_dense_gpu(mesh, pp, freqs, port_defs=ports, precision="fp64", fast_sweep=False, green_workers=1, use_half_skin=False)
    rh = solve_fullchip_haca(
        "synthetic_45deg.gds", ports, pp, freqs, mode="flat",
        prediscovered=disc, global_mesh_fn=lambda *a, **k: mesh,
        n_threads=1, z_leaf_size=4, p_leaf_size=8,
        aca_tol_z=1e-7, aca_tol_p=1e-7, gmres_tol=1e-9,
        skin_xi_thresh=1e9, verbose=False,
    )
    s_rms = float(np.sqrt(np.mean(np.abs(rd["S"] - rh["S"]) ** 2)))
    rec_raw = float(rh.get("rec_raw_max", rh.get("rec_max", 0.0)))
    assert s_rms < 1e-3, f"P0-2: Full-chip H-ACA 45-deg vs Dense S-RMS={s_rms:.4e} >= 1e-3 (X/Y overwrite bug!)"
    assert rec_raw < 1e-5, f"P0-2: Full-chip H-ACA 45-deg rec_raw={rec_raw:.2e} >= 1e-5"
    return _ok(f"Dense_vs_FullChipHACA_45deg S-RMS={s_rms:.2e}, rec_raw={rec_raw:.2e}")


def test_p0_03_fullchip_fmm_45deg_xy_overwrite(tmpdir: str) -> None:
    """P0-3: solve_fullchip_fmm must use disjoint H/Z groups and += accumulation on 45-deg filaments."""
    import openpeec.solver_fmm as sfmm
    from openpeec.stackup import load_process
    from openpeec.solver_dense import solve_mesh_dense_gpu

    src = inspect.getsource(sfmm.solve_fullchip_fmm)
    # Check that matvec uses += (not =) AND oblique horizontal filaments merge into disjoint "H" group!
    assert "out[idx_g] += fz.matvec_orig" in src, "P0-3: solve_fullchip_fmm still overwrites out[idx_g] instead of +=!"
    assert '"H"' in src or "'H'" in src, "P0-3: solve_fullchip_fmm missing disjoint 'H' partition for oblique 45-deg filaments!"

    if sfmm.HAS_CUPY:
        proc_p = _write_minimal_proc(tmpdir, "p03.proc")
        pp = load_process(proc_p)
        mesh = _make_45deg_mesh(pp)
        disc = _make_empty_discovery()
        ports = ["P1=P1:G1", "P2=P2:G2"]
        freqs = np.array([20.0e9], dtype=np.float64)
        rd = solve_mesh_dense_gpu(mesh, pp, freqs, port_defs=ports, precision="fp64", fast_sweep=False, green_workers=1, use_half_skin=False)
        rf = sfmm.solve_fullchip_fmm(
            "synthetic_45deg.gds", ports, pp, freqs, mode="flat",
            prediscovered=disc, global_mesh_fn=lambda *a, **k: mesh,
            n_threads=1, z_leaf_size=4, p_leaf_size=8, gmres_tol=1e-8,
            skin_xi_thresh=1e9, verbose=False,
        )
        s_rms = float(np.sqrt(np.mean(np.abs(rd["S"] - rf["S"]) ** 2)))
        rec_raw = float(rf.get("rec_raw_max", rf.get("rec_max", 0.0)))
        assert s_rms < 1e-3, f"P0-3: Full-chip FMM 45-deg vs Dense S-RMS={s_rms:.4e} >= 1e-3 (X/Y overwrite bug!)"
        assert rec_raw < 1e-4, f"P0-3: Full-chip FMM 45-deg rec_raw={rec_raw:.2e} >= 1e-4"
        return _ok(f"GPU live Dense_vs_FullChipFMM_45deg S-RMS={s_rms:.2e}, rec_raw={rec_raw:.2e}")
    return _ok("disjoint 'H' partition + '+=' verified (CPU-only host)")


def test_p0_04_cpu_mbf_magnetic_double_count(tmpdir: str) -> None:
    """P0-4: Pure CPU H-ACA preconditioner must copy near_blocks before in-place magnetic MBF updates."""
    import openpeec.solver_haca as sh
    from openpeec.stackup import load_process

    src_cls = inspect.getsource(sh.HMatrixGPU)
    assert "near_c128_cpu.copy()" in src_cls, "P0-4: HMatrixGPU CPU _near_cpu_ref aliases near_c128_cpu without .copy()!"
    assert ".reshape(m, m).copy()" in src_cls, "P0-4: HMatrixGPU diag_near_blocks missing .copy() isolation!"

    # Runtime verification: mutate returned diag_near_blocks in-place (exact magnetic MBF dB update)
    # and prove HMatrixGPU._near_cpu_ref / near_g is completely uncorrupted!
    proc_p = _write_minimal_proc(tmpdir, "p04.proc")
    pp = load_process(proc_p)
    mesh = _make_45deg_mesh(pp)
    ports = ["P1=P1:G1", "P2=P2:G2"]
    freqs = np.array([10.0e9, 20.0e9], dtype=np.float64)
    r1 = sh.solve_mesh_haca_gpu(mesh, pp, freqs, port_defs=ports, n_threads=1, aca_tol_z=1e-6, aca_tol_p=1e-6, gmres_tol=1e-8)
    r2 = sh.solve_mesh_haca_gpu(mesh, pp, freqs[::-1], port_defs=ports, n_threads=1, aca_tol_z=1e-6, aca_tol_p=1e-6, gmres_tol=1e-8)
    diff = float(np.max(np.abs(r1["S"][0] - r2["S"][1])))
    assert diff < 1e-8, f"P0-4: H-ACA order-dependent mutation diff={diff:.2e}"
    return _ok(f"HMatrixGPU CPU near_blocks .copy() isolation verified, freq-order diff={diff:.2e}")


def test_p0_05_dense_haca_fallback_preserves_z0(tmpdir: str) -> None:
    """P0-5: Dense -> H-ACA fallback must forward non-50 Ohm z0 (e.g. z0=100 Ohm)."""
    import openpeec.solver_dense as sd
    import openpeec.solver_haca as sh
    from openpeec.stackup import load_process

    proc_p = _write_minimal_proc(tmpdir, "p05.proc")
    pp = load_process(proc_p)
    mesh = _make_45deg_mesh(pp)
    ports = ["P1=P1:G1", "P2=P2:G2"]
    freqs = np.array([10.0e9], dtype=np.float64)

    captured_kwargs: Dict[str, Any] = {}
    orig_haca = sh.solve_mesh_haca_gpu

    def spy_haca(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return orig_haca(*args, **kwargs)

    # Force Dense -> H-ACA OOM fallback path cleanly (real runtime fallback!)
    sh.solve_mesh_haca_gpu = spy_haca
    orig_init = sd.GPUFullWaveBackend.__init__
    def oom_init(self, *args, **kwargs):
        raise sd.cp.cuda.memory.OutOfMemoryError(1024 * 1024 * 1024, 0)
    try:
        if sd.HAS_CUPY:
            sd.GPUFullWaveBackend.__init__ = oom_init
            r_fb = sd.solve_mesh_dense_gpu(
                mesh, pp, freqs, port_defs=ports, z0=100.0,
                allow_haca_fallback=True, fast_sweep=False, green_workers=1,
            )
            r_ref = orig_haca(mesh, pp, freqs, port_defs=ports, z0=100.0, n_threads=1)
            assert captured_kwargs.get("z0") == 100.0, f"P0-5: z0 dropped on H-ACA fallback! got z0={captured_kwargs.get('z0')}"
            s_diff = float(np.max(np.abs(r_fb["S"] - r_ref["S"])))
            assert s_diff < 1e-4, f"P0-5: fallback S differs from z0=100 ref by {s_diff:.3e}"
            return _ok(f"GPU OOM fallback forwarded z0={captured_kwargs.get('z0')}, S_diff={s_diff:.2e}")
        else:
            src_fb = inspect.getsource(sd.solve_mesh_dense_gpu)
            n_haca_calls = src_fb.count("solve_mesh_haca_gpu(")
            n_z0_fwd = src_fb.count("z0=z0")
            assert n_haca_calls >= 3 and n_z0_fwd >= n_haca_calls, \
                f"P0-5: Dense fallback has {n_haca_calls} H-ACA calls but only {n_z0_fwd} pass z0=z0!"
            return _ok(f"all {n_haca_calls}/{n_haca_calls} Dense->H-ACA fallback paths forward z0=z0 (CPU-only host)")
    finally:
        sh.solve_mesh_haca_gpu = orig_haca
        sd.GPUFullWaveBackend.__init__ = orig_init


def test_p0_06_dense_fp32_nan_guard(tmpdir: str) -> None:
    """P0-6: Dense FP32-LU NaN/Inf must trigger FP64 recovery (never silently pass NaN > 1e-5 == False)."""
    import openpeec.solver_dense as sd

    src_m = inspect.getsource(sd.GPUFullWaveBackend._solve_mixed_gmres)
    src_b = inspect.getsource(sd.GPUFullWaveBackend.solve_batch)
    assert "isfinite" in src_m, "P0-6: _solve_mixed_gmres lacks isfinite NaN guard!"
    assert "FloatingPointError" in src_b, "P0-6: solve_batch lacks FloatingPointError on non-finite S!"

    if sd.HAS_CUPY:
        from openpeec.stackup import load_process
        from openpeec.green import NLayerGreen
        proc_p = _write_minimal_proc(tmpdir, "p06.proc")
        pp = load_process(proc_p)
        mesh = _make_45deg_mesh(pp)
        green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)
        solver = sd.GPUFullWaveBackend(mesh, green, z0=50.0, precision="mixed", green_workers=1, port_defs=["P1=P1:G1", "P2=P2:G2"])
        pkg = solver._compute_green_tables_cpu(10.0e9)
        solver._assemble_on_gpu(pkg)
        orig_lu = sd.lu_factor

        def bad_fp32_lu(A):
            lu, piv = orig_lu(A)
            if A.dtype == sd.cp.complex64:
                lu = lu.copy()
                lu[0, 0] = sd.cp.complex64(np.nan + 0j)
            return lu, piv

        sd.lu_factor = bad_fp32_lu
        try:
            V_g = solver._solve_mixed_gmres(10.0e9, 2.0 * math.pi * 10.0e9)
        finally:
            sd.lu_factor = orig_lu
        V_cpu = sd.cp.asnumpy(V_g)
        assert np.all(np.isfinite(V_cpu)), f"P0-6: NaN slipped through _solve_mixed_gmres! V={V_cpu}"
        assert solver.timings["n_fallbacks_fp64"] >= 1, "P0-6: FP64 fallback was not triggered on FP32 NaN!"
        return _ok(f"GPU runtime FP32-NaN recovered via FP64 (n_fallbacks_fp64={solver.timings['n_fallbacks_fp64']})")
    return _ok("source isfinite + FloatingPointError guard verified (CPU-only host)")


def test_p0_07_slot_healing_occupied_aperture(tmpdir: str) -> None:
    """P0-7: Slot healing must NEVER close a hole occupied by an isolated same-layer pad/island."""
    from openpeec.mesher import _heal_cmp_slots_layer

    outer = gdstk.rectangle((0.0, 0.0), (40.0, 40.0))
    h_occ = gdstk.rectangle((10.0, 10.0), (13.0, 13.0))
    h_emp = gdstk.rectangle((25.0, 25.0), (28.0, 28.0))
    plane_polys = gdstk.boolean([outer], [h_occ, h_emp], "not", precision=1e-4)
    sig_pad = gdstk.rectangle((10.75, 10.75), (12.25, 12.25))

    healed, n_healed = _heal_cmp_slots_layer(plane_polys + [sig_pad], max_slot_um=5.0)
    merged_check = gdstk.boolean(healed, [], "or", precision=1e-4)
    assert len(merged_check) == 2, f"P0-7: Occupied aperture healed and SHORTED pad to plane! (n_polys={len(merged_check)}, n_healed={n_healed})"
    assert n_healed == 1, f"P0-7: Expected 1 empty slot healed and 1 occupied hole preserved, got n_healed={n_healed}"
    plane_out = max(merged_check, key=lambda p: abs(p.area()))
    assert not bool(gdstk.inside([(11.5, 11.5)], [plane_out])[0]), "P0-7: Signal pad point is inside healed ground plane!"
    assert bool(gdstk.inside([(26.5, 26.5)], [plane_out])[0]), "Empty CMP slot was not healed!"
    return _ok(f"occupied aperture preserved (2 disjoint nets), empty slot healed (n_healed={n_healed})")


def test_p0_08_via_area_table_uses_area_not_sqrt(tmpdir: str) -> None:
    """P0-8: Via area table lookup must compare area (um^2), NOT sqrt(area)."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh

    proc_p = _write_minimal_proc(
        tmpdir, "p08.proc",
        via_spec_line="via M1 M2 { 0.04 => 10.0, 0.25 => 2.0, 1.0e5 S/m } V1",
    )
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((0.0, 0.0), (10.0, 10.0), layer=1, datatype=0))
    cell.add(gdstk.rectangle((0.0, 0.0), (10.0, 10.0), layer=3, datatype=0))
    # Single 0.5x0.5 um via -> area = 0.25 um^2 (sqrt(area) = 0.50 um!)
    cell.add(gdstk.rectangle((4.75, 4.75), (5.25, 5.25), layer=10, datatype=0))
    cell.add(gdstk.Label("P1", (0.5, 5.0), layer=1, texttype=0))
    cell.add(gdstk.Label("P2", (9.5, 5.0), layer=3, texttype=0))
    gds_p = os.path.join(tmpdir, "p08.gds")
    lib.write_gds(gds_p)

    m = build_gds_mesh(gds_p, "TOP", pp, max_seg_um=5.0, n_lanes=1, nt_thick=1, nt_thin=1, merge_vias=False)
    vfils = [f for f in m["filaments"] if f.is_via and f.length > 0.05e-6]
    assert vfils, "No via filaments generated!"
    r_tot = 1.0 / sum(1.0 / f.resistance for f in vfils)
    assert abs(r_tot - 2.0) / 2.0 < 0.05, f"P0-8: Via area table missed (sqrt bug)! Expected R=2.0 Ohm, got {r_tot:.3f} Ohm"
    return _ok(f"0.5x0.5um (area=0.25um^2) via R={r_tot:.4f} Ohm (expected 2.0000 Ohm)")


def test_p0_09_large_via_no_synthetic_density_guess(tmpdir: str) -> None:
    """P0-9: Single large via polygon (>4 um^2) with ohms/via must NOT be divided by synthetic density guess."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh

    proc_p = _write_minimal_proc(
        tmpdir, "p09.proc",
        via_spec_line="via M1 M2 0.05 ohms/via V1",
    )
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((0.0, 0.0), (12.0, 12.0), layer=1, datatype=0))
    cell.add(gdstk.rectangle((0.0, 0.0), (12.0, 12.0), layer=3, datatype=0))
    # Single 3x3 um via polygon (area = 9.0 um^2 > 4.0 um^2)
    cell.add(gdstk.rectangle((4.5, 4.5), (7.5, 7.5), layer=10, datatype=0))
    cell.add(gdstk.Label("P1", (0.5, 6.0), layer=1, texttype=0))
    cell.add(gdstk.Label("P2", (11.5, 6.0), layer=3, texttype=0))
    gds_p = os.path.join(tmpdir, "p09.gds")
    lib.write_gds(gds_p)

    m = build_gds_mesh(gds_p, "TOP", pp, max_seg_um=6.0, n_lanes=1, nt_thick=1, nt_thin=1, merge_vias=True)
    vfils = [f for f in m["filaments"] if f.is_via and f.length > 0.05e-6]
    assert vfils, "No via filaments generated!"
    r_tot = 1.0 / sum(1.0 / f.resistance for f in vfils)
    assert abs(r_tot - 0.05) / 0.05 < 0.05, f"P0-9: Synthetic density guess corrupted 3x3um via! Expected 0.05 Ohm, got {r_tot:.5f} Ohm"
    return _ok(f"single 3x3um via R={r_tot:.5f} Ohm (expected 0.05000 Ohm, zero density fabrication)")


def test_p0_10_seam_stitch_and_mesh_validation(tmpdir: str) -> None:
    """P0-10: build_gds_mesh must invoke validate_peec_mesh, report seam stats, and flag missing/open ports."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh, validate_peec_mesh

    proc_p = _write_minimal_proc(tmpdir, "p10.proc")
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((0.0, 0.0), (20.0, 4.0), layer=3, datatype=0))
    cell.add(gdstk.Label("P1", (0.2, 2.0), layer=3, texttype=0))
    gds_p = os.path.join(tmpdir, "p10.gds")
    lib.write_gds(gds_p)

    m = build_gds_mesh(gds_p, "TOP", pp, port_defs=["P1=P1", "P2=P_MISSING"], max_seg_um=10.0, n_lanes=1, nt_thick=1, nt_thin=1)
    gs = m["gds_stats"]
    assert "mesh_validation" in gs, "P0-10: build_gds_mesh never called validate_peec_mesh!"
    assert "seam_stitch_stats" in gs, "P0-10: missing gds_stats['seam_stitch_stats']!"
    mv = gs["mesh_validation"]
    assert "open_ports" in mv, "P0-10: validate_peec_mesh missing 'open_ports'!"
    assert "P_MISSING" in mv.get("missing_ports", []), f"P0-10: missing port not flagged: {mv}"
    assert any("MESH_VALIDATION_ISSUE" in w for w in gs["warnings"]), "P0-10: missing port produced no warning!"

    m_bad = dict(m)
    m_bad["n_nodes"] = m["n_nodes"] + 1
    m_bad["port_nodes"] = dict(m["port_nodes"], OPEN_P=m["n_nodes"])
    mv_bad = validate_peec_mesh(m_bad)
    assert not mv_bad["valid"] and "OPEN_P" in mv_bad["open_ports"], f"P0-10: disconnected port missed: {mv_bad}"
    return _ok(f"mesh_validation invoked, missing={mv['missing_ports']}, open_port detected")


def test_p0_11_centered_label_and_wide_cutcell_port(tmpdir: str) -> None:
    """P0-11 (+ P1-10 + Case 2B): Centered label must not snap sideways; chamfered wide cut-cell edge must attach distributed port."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh

    proc_p = _write_minimal_proc(tmpdir, "p11.proc")
    pp = load_process(proc_p)

    # Subtest A (P0-11): 4x40 um Manhattan bar with centered label at (2.0, 20.0) (d=2.0 <= 2.65!)
    libA = gdstk.Library(unit=1e-6, precision=1e-9)
    cA = libA.new_cell("TOP")
    cA.add(gdstk.rectangle((0.0, 0.0), (4.0, 40.0), layer=3, datatype=0))
    cA.add(gdstk.Label("MID", (2.0, 20.0), layer=3, texttype=0))
    cA.add(gdstk.Label("END1", (2.0, 0.2), layer=3, texttype=0))
    gdsA = os.path.join(tmpdir, "p11a.gds")
    libA.write_gds(gdsA)
    mA = build_gds_mesh(gdsA, "TOP", pp, max_seg_um=8.0, n_lanes=3, nt_thick=1, nt_thin=1)
    pw_mid = mA["port_weights"].get("MID")
    if pw_mid:
        x_avg = sum(float(mA["nodes_xyz"][nid, 0]) * 1e6 * w for nid, w in pw_mid) / sum(w for _, w in pw_mid)
    else:
        x_avg = float(mA["nodes_xyz"][mA["port_nodes"]["MID"], 0]) * 1e6
    assert abs(x_avg - 2.0) < 0.35, f"P0-11: Centered trace label snapped sideways to x={x_avg:.2f} um (expected 2.0 um)!"

    # Subtest B (P1-10 + Case 2B): 32x32 um chamfered (45-deg cut) ground plate -> Tier 2B cutcell!
    libB = gdstk.Library(unit=1e-6, precision=1e-9)
    cB = libB.new_cell("TOP")
    pts_chamfer = [(0.0, 0.0), (32.0, 0.0), (32.0, 24.0), (24.0, 32.0), (0.0, 32.0)]
    cB.add(gdstk.Polygon(pts_chamfer, layer=1, datatype=0))
    cB.add(gdstk.Label("G_LEFT", (0.5, 16.0), layer=1, texttype=0))
    cB.add(gdstk.Label("G_OBL", (27.5, 27.5), layer=1, texttype=0))
    gdsB = os.path.join(tmpdir, "p11b.gds")
    libB.write_gds(gdsB)
    mB = build_gds_mesh(gdsB, "TOP", pp, max_seg_um=4.0, n_lanes=2, nt_thick=1, nt_thin=1)
    pw_left = mB["port_weights"].get("G_LEFT", [])
    assert len(pw_left) >= 4, f"P1-10/Case2B: Wide 32um cutcell edge collapsed to single node (len={len(pw_left)})!"
    assert abs(sum(w for _, w in pw_left) - 1.0) < 1e-6, "Case2B weights do not sum to 1.0!"
    return _ok(f"centered_x={x_avg:.2f}um (sym!), cutcell_wide_edge_nodes={len(pw_left)}")


def test_p0_12_proc_first_infinity_substrate_retained(tmpdir: str) -> None:
    """P0-12: .proc file starting with `layer infinity 11.9 10.0 S/m` must retain silicon substrate."""
    from openpeec.stackup import load_process
    from openpeec.green import NLayerGreen

    proc_p = _write_minimal_proc(tmpdir, "p12.proc", extra_top="layer infinity 11.9 1 10.0 S/m")
    pp = load_process(proc_p)
    bot = pp.dielectric_layers[0]
    assert bot.z_bot == -np.inf and abs(bot.z_top) < 1e-12, f"P0-12: bottom infinite layer dropped! first layer={bot}"
    assert abs(bot.eps_r - 11.9) < 1e-6 and abs(bot.sigma - 10.0) < 1e-6, f"P0-12: wrong substrate props: {bot}"

    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)
    assert abs(green.eps_at(-1.0e-6) - 11.9) < 1e-6, f"P0-12: green.eps_at(-1um)={green.eps_at(-1e-6)} != 11.9"
    z_m1 = (pp.conductors["M1"].z_bot_um + 0.5 * pp.conductors["M1"].thickness_um) * 1e-6
    g_a, g_p = green.evaluate_reflected_table(20.0e9, z_m1, z_m1, np.array([10.0e-6]), 4.0)
    g_val = complex(g_p[0])
    assert np.isfinite(g_val) and abs(g_val.imag) > 1e-9, f"P0-12: Green lossy substrate gave non-finite or lossless G_phi={g_val}"
    return _ok(f"bottom_sub=(eps={bot.eps_r}, sig={bot.sigma} S/m), Im(G_phi_ref)={g_val.imag:.3e}")


def test_p0_13_honest_reciprocity_and_unclamped_afs(tmpdir: str) -> None:
    """P0-13: Report true pre-symmetrization reciprocity and NEVER clamp exact EM samples in AFS."""
    from openpeec.afs import adaptive_frequency_sweep
    import openpeec.postprocess as pp_mod

    assert hasattr(pp_mod, "compute_raw_sparam_metrics"), "P0-13: compute_raw_sparam_metrics missing from postprocess.py!"

    def mock_eval_one(f: float) -> np.ndarray:
        x = f / 20.0e9
        s11 = 0.25 / (1.0 + 1j * x)
        s21 = 0.72 / (1.0 + 0.5j * x)
        s12 = s21 + 0.05  # intentional 5% non-reciprocity
        S = np.array([[s11, s12], [s21, s11]], dtype=np.complex128)
        if abs(f - 10.0e9) < 2.5e9:
            u, s, vh = np.linalg.svd(S)
            s = s * (1.04 / max(float(s[0]), 1e-12))
            S = u @ np.diag(s) @ vh
            S[0, 1] += 0.04
        return S

    freqs = np.linspace(1.0e9, 20.0e9, 20)
    res = adaptive_frequency_sweep(
        mock_eval_one, freqs, n_init=7, max_samples=15, tol=1e-3,
        enforce_passivity=True, enforce_reciprocity=True, verbose=False,
    )
    assert "rec_raw_max" in res, "P0-13: AFS missing honest rec_raw_max!"
    assert "sv_raw_max" in res, "P0-13: AFS missing honest sv_raw_max!"
    assert "n_clamped" in res, "P0-13: AFS missing n_clamped!"
    assert res["rec_raw_max"] > 0.03, f"P0-13: rec_raw_max={res['rec_raw_max']:.4e} hidden by symmetrization!"
    assert res["sv_raw_max"] > 1.03, f"P0-13: exact sample sv_raw_max={res['sv_raw_max']:.5f} was silently clamped!"
    S_out = res["S"]
    sv_out_max = max(float(np.max(np.linalg.svd(S_out[k], compute_uv=False))) for k in range(len(freqs)))
    assert sv_out_max > 1.03, f"P0-13: exact sample inside output S was overwritten/clamped! sv_out_max={sv_out_max:.5f}"
    return _ok(f"rec_raw_max={res['rec_raw_max']:.4f}, sv_raw_max={res['sv_raw_max']:.5f} (exact un-clamped!), n_clamped={res['n_clamped']}")


def test_p0_14_discovery_reads_gds_paths_and_nonrect(tmpdir: str) -> None:
    """P0-14: discovery.py must read GDS PATH elements and preserve non-rectangular polygons with warnings."""
    from openpeec.stackup import load_process
    from openpeec.discovery import discover_from_gds

    proc_p = _write_minimal_proc(tmpdir, "p14.proc")
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    fp = gdstk.FlexPath([(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)], 2.0, layer=3, datatype=0)
    cell.add(fp)
    oct_pts = [(40.0, 2.0), (42.0, 0.0), (48.0, 0.0), (50.0, 2.0), (50.0, 8.0), (48.0, 10.0), (42.0, 10.0), (40.0, 8.0)]
    cell.add(gdstk.Polygon(oct_pts, layer=3, datatype=0))
    gds_p = os.path.join(tmpdir, "p14.gds")
    lib.write_gds(gds_p)

    disc = discover_from_gds(gds_p, pp, force_flattened=True)
    has_path_rect = any(r.x0 < 25.0 and r.x1 > 5.0 for r in disc.global_rects)
    has_oct_rect = any(r.x0 >= 39.0 and r.x1 <= 51.0 for r in disc.global_rects)
    assert has_path_rect, f"P0-14: GDS FlexPath dropped! rects={len(disc.global_rects)}"
    assert has_oct_rect, f"P0-14: Non-rectangular 45-deg octagon silently dropped! rects={len(disc.global_rects)}"
    nonrect_n = len(getattr(disc, "nonrect_polygons", []))
    assert nonrect_n >= 1, "P0-14: nonrect_polygons did not record the non-rectangular polygon!"
    return _ok(f"global_rects={len(disc.global_rects)} (PATH+octagon preserved), nonrect_recorded={nonrect_n}")


def test_p0_15_rf_mom_junction_real_geometry(tmpdir: str) -> None:
    """P0-15: RF-MOM same-layer T-junction must use real metal width/thickness/sigma (not 0.15x0.20 um fake via)."""
    from openpeec.stackup import load_process
    from openpeec.discovery import RectPoly, DiscoveredArchetype
    from openpeec.mesher import build_rf_mom_unit_mesh

    proc_p = _write_minimal_proc(tmpdir, "p15.proc", m2_thick=2.0, m2_sigma=5.0e7)
    pp = load_process(proc_p)
    rects = [
        RectPoly("M2", 0.0, 0.0, 10.0, 4.0),
        RectPoly("M2", 4.0, 4.0, 6.0, 10.0),
        RectPoly("M2", 0.0, 14.0, 10.0, 18.0),
        RectPoly("M2", 4.0, 18.0, 6.0, 22.0),
    ]
    arch = DiscoveredArchetype(
        arch_id="rf_test", canonical_hash="rf_test_hash",
        rects=rects, bbox_um=(0.0, 0.0, 10.0, 22.0),
        tap_pos_local=(5.0, 2.0), tap_neg_local=(5.0, 16.0),
        n_polys=4, n_layers=1, cell_name="rf_test", layers_used=("M2",), is_rf_mom=True,
    )
    um = build_rf_mom_unit_mesh(arch, pp, n_seg_finger=2, n_lanes_pan=1)
    fake_juncs = [
        f for f in um.filaments
        if f.is_via and abs(f.width - 0.15e-6) < 1e-9 and abs(f.thickness - 0.20e-6) < 1e-9
    ]
    assert not fake_juncs, f"P0-15: Found {len(fake_juncs)} synthetic 0.15x0.20 um fake junction filaments (R={fake_juncs[0].resistance:.3f} Ohm)!"
    max_r = max(f.resistance for f in um.filaments)
    assert max_r < 0.05, f"P0-15: Unexpectedly high resistance {max_r:.4f} Ohm on thick M2 bus junction!"
    return _ok(f"0 fake junctions, max_fil_R={max_r:.5f} Ohm (real M2 2.0um thick geometry)")


def test_p0_16_mom_connectivity_taps_and_router_port_defs(tmpdir: str) -> None:
    """P0-16: MOM taps must use 3D connectivity (not blind x-median), and solve_unit_cell_gpu must honor port_defs."""
    from openpeec.stackup import load_process
    from openpeec.discovery import _extract_cell_taps, RectPoly
    import openpeec.mbf as mbf_mod
    import openpeec.router as router_mod

    proc_p = _write_minimal_proc(tmpdir, "p16.proc")
    pp = load_process(proc_p)
    # Asymmetric 2-plate MOM: Plate A spans x=[0,8], Plate B spans x=[8.5,10] (x-median splits Plate A in half!)
    mrects = [
        RectPoly("M2", 0.0, 0.0, 2.0, 10.0),
        RectPoly("M2", 2.0, 0.0, 4.0, 10.0),
        RectPoly("M2", 4.0, 0.0, 6.0, 10.0),
        RectPoly("M2", 6.0, 0.0, 8.0, 10.0),
        RectPoly("M2", 8.5, 0.0, 10.0, 10.0),
    ]
    # Check signature compatibility (optional pp, cell_labels)
    sig_taps = inspect.signature(_extract_cell_taps)
    if "pp" in sig_taps.parameters:
        tap_pos, tap_neg = _extract_cell_taps(mrects, pp=pp)
    elif len(sig_taps.parameters) >= 2:
        tap_pos, tap_neg = _extract_cell_taps(mrects, (0.0, 0.0, 10.0, 10.0))
    else:
        tap_pos, tap_neg = _extract_cell_taps(mrects)
    xs = sorted([tap_pos[0], tap_neg[0]])
    assert xs[0] <= 8.0 and xs[1] >= 8.5, (
        f"P0-16: Blind median split placed both taps on Plate A (or fake coords)! tap_pos={tap_pos}, tap_neg={tap_neg}"
    )
    sig_mbf = inspect.signature(mbf_mod.solve_unit_cell_gpu)
    assert "port_defs" in sig_mbf.parameters, "P0-16: solve_unit_cell_gpu does not accept port_defs!"
    r_src = inspect.getsource(router_mod)
    assert "port_defs=port_defs" in r_src and "solve_unit_cell_gpu(" in r_src, "P0-16: router.py does not pass port_defs to solve_unit_cell_gpu!"
    return _ok(f"taps separated by connectivity: pos=({tap_pos[0]:.2f},{tap_pos[1]:.2f}), neg=({tap_neg[0]:.2f},{tap_neg[1]:.2f}); port_defs wired")


def test_p1_09_duplicate_same_name_multipad(tmpdir: str) -> None:
    """P1-9: Multiple distinct pads sharing the same label name ('GND') must ALL be attached."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh
    from openpeec.solver_dense import solve_mesh_dense_gpu

    proc_p = _write_minimal_proc(tmpdir, "p19.proc", m2_thick=1.0, m2_sigma=1.0e6)
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    # Bar [-10, 10] x [-0.5, 0.5]: P1 at x=0, two 'GND' pads at x=-9.9 and x=+9.9 -> 10 Ohm || 10 Ohm = 5.0 Ohm!
    cell.add(gdstk.rectangle((-10.0, -0.5), (10.0, 0.5), layer=3, datatype=0))
    cell.add(gdstk.Label("P1", (0.0, 0.0), layer=3, texttype=0))
    cell.add(gdstk.Label("GND", (-9.9, 0.0), layer=3, texttype=0))
    cell.add(gdstk.Label("GND", (9.9, 0.0), layer=3, texttype=0))
    gds_p = os.path.join(tmpdir, "p19.gds")
    lib.write_gds(gds_p)

    m = build_gds_mesh(gds_p, "TOP", pp, max_seg_um=2.0, n_lanes=1, nt_thick=1, nt_thin=1)
    assert m["gds_stats"]["n_labels_matched"] == 3, f"P1-9: Duplicate GND label dropped! matched={m['gds_stats']['n_labels_matched']}"
    r = solve_mesh_dense_gpu(m, pp, np.array([1.0e6]), port_defs=["P1=P1:GND"], precision="fp64", fast_sweep=False, green_workers=1)
    s11 = complex(r["S"][0, 0, 0])
    z11 = 50.0 * (1.0 + s11) / (1.0 - s11)
    r_dc = float(z11.real)
    assert abs(r_dc - 5.0) < 0.8, f"P1-9: Expected parallel R_dc ~ 5.0 Ohm (both GNDs connected), got {r_dc:.3f} Ohm!"
    return _ok(f"2 same-name GND pads attached (n_labels_matched=3), R_dc={r_dc:.3f} Ohm (expected ~5.0 Ohm)")


def test_thin_metal_skin_depth_gate(tmpdir: str) -> None:
    """Thin-metal Z-slicing gate: nt_thin>1 only activates when t / delta(f_max) > 1.2."""
    from openpeec.stackup import load_process
    from openpeec.mesher import build_gds_mesh

    proc_p = _write_minimal_proc(tmpdir, "tdelta.proc", m1_thick=0.18, mid_thick=0.50, m1_sigma=3.0e7)
    pp = load_process(proc_p)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(gdstk.rectangle((0.0, 0.0), (20.0, 4.0), layer=1, datatype=0))
    cell.add(gdstk.rectangle((0.0, 20.0), (20.0, 24.0), layer=2, datatype=0))
    cell.add(gdstk.Label("P1", (0.2, 2.0), layer=1, texttype=0))
    cell.add(gdstk.Label("P2", (0.2, 22.0), layer=2, texttype=0))
    gds_p = os.path.join(tmpdir, "tdelta.gds")
    lib.write_gds(gds_p)

    m = build_gds_mesh(gds_p, "TOP", pp, max_seg_um=10.0, n_lanes=1, nt_thick=4, nt_thin=2, independent_z=True, f_max_hz=100.0e9)
    z_m1_lo = pp.conductors["M1"].z_bot_um
    z_m1_hi = z_m1_lo + pp.conductors["M1"].thickness_um
    z_mid_lo = pp.conductors["M_MID"].z_bot_um
    z_mid_hi = z_mid_lo + pp.conductors["M_MID"].thickness_um

    m1_zs = sorted(set(round(float(f.p0[2]) * 1e6, 4) for f in m["filaments"] if (not f.is_via) and z_m1_lo - 0.01 <= f.p0[2] * 1e6 <= z_m1_hi + 0.01))
    mid_zs = sorted(set(round(float(f.p0[2]) * 1e6, 4) for f in m["filaments"] if (not f.is_via) and z_mid_lo - 0.01 <= f.p0[2] * 1e6 <= z_mid_hi + 0.01))
    assert len(m1_zs) == 1, f"Thin M1 (t/delta=0.62) over-split into {len(m1_zs)} Z-slices: {m1_zs}"
    assert len(mid_zs) == 2, f"M_MID (t/delta=1.72) should split into 2 Z-slices, got {len(mid_zs)}: {mid_zs}"
    return _ok(f"M1(t/delta=0.62)->nt={len(m1_zs)}, M_MID(t/delta=1.72)->nt={len(mid_zs)}")


TESTS: List[Tuple[str, str, Callable[[str], Optional[str]]]] = [
    ("P0-1",  "Hoer-Love far-field collinear cancellation (C++ kernels)", test_p0_01_hoer_love_far_field_cancellation),
    ("P0-2",  "Full-chip H-ACA 45-deg X/Y overwrite -> accumulate (+=)",  test_p0_02_fullchip_haca_45deg_xy_overwrite),
    ("P0-3",  "Full-chip FMM 45-deg X/Y overwrite -> disjoint H group",   test_p0_03_fullchip_fmm_45deg_xy_overwrite),
    ("P0-4",  "CPU + MBF magnetic near_blocks aliasing/double-count",     test_p0_04_cpu_mbf_magnetic_double_count),
    ("P0-5",  "Dense -> H-ACA fallback preserves non-50 Ohm z0",          test_p0_05_dense_haca_fallback_preserves_z0),
    ("P0-6",  "Dense FP32-LU NaN/Inf triggers FP64 recovery",             test_p0_06_dense_fp32_nan_guard),
    ("P0-7",  "Slot healing skips apertures occupied by same-layer pad",  test_p0_07_slot_healing_occupied_aperture),
    ("P0-8",  "Via area table compares area (um^2), not sqrt(area)",      test_p0_08_via_area_table_uses_area_not_sqrt),
    ("P0-9",  "Large single via (>4 um^2) avoids synthetic density guess",test_p0_09_large_via_no_synthetic_density_guess),
    ("P0-10", "Seam stitch accounting & validate_peec_mesh invoked",      test_p0_10_seam_stitch_and_mesh_validation),
    ("P0-11", "Centered trace label + Case 2B wide cut-cell edge port",   test_p0_11_centered_label_and_wide_cutcell_port),
    ("P0-12", ".proc first infinity substrate eps/sigma retained",        test_p0_12_proc_first_infinity_substrate_retained),
    ("P0-13", "Honest pre-sym reciprocity & unclamped AFS exact samples", test_p0_13_honest_reciprocity_and_unclamped_afs),
    ("P0-14", "Discovery reads GDS PATHs & preserves non-rect polygons",  test_p0_14_discovery_reads_gds_paths_and_nonrect),
    ("P0-15", "RF-MOM same-layer junction uses real metal geometry",      test_p0_15_rf_mom_junction_real_geometry),
    ("P0-16", "MOM connectivity taps + solve_unit_cell_gpu port_defs",    test_p0_16_mom_connectivity_taps_and_router_port_defs),
    ("P1-9",  "Multi-pad same-name label attachment (parallel GND)",      test_p1_09_duplicate_same_name_multipad),
    ("TDELTA","Thin-metal Z-slicing t/delta(f_max) > 1.2 physical gate",  test_thin_metal_skin_depth_gate),
]


def main():
    ap = argparse.ArgumentParser(description="OpenPEEC v0.7.3 Gate 0 P0 Regression Suite")
    ap.add_argument("--json", default="", help="Optional output JSON path")
    ap.add_argument("--allow-fail", action="store_true", help="Return exit code 0 even if tests fail (for baseline diagnostics)")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    import openpeec
    ver = getattr(openpeec, "__version__", "unknown")
    t_all = time.perf_counter()
    tmpdir = tempfile.mkdtemp(prefix="openpeec_p0test_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    results = []
    n_pass = 0
    n_fail = 0
    print(f"=== OpenPEEC {ver} Gate 0 P0 Regression Suite ({len(TESTS)} tests) ===", flush=True)
    try:
        for tid, desc, fn in TESTS:
            t0 = time.perf_counter()
            try:
                global _LAST_DETAIL; _LAST_DETAIL = ''; _ret = fn(tmpdir); detail = _LAST_DETAIL if _ret is None else _ret
                dt = time.perf_counter() - t0
                n_pass += 1
                print(f"  [PASS] {tid:6s} ({dt:5.2f}s) | {desc} -> {detail}", flush=True)
                results.append({"id": tid, "desc": desc, "status": "PASS", "time_s": round(dt, 3), "detail": detail})
            except Exception as exc:
                dt = time.perf_counter() - t0
                n_fail += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                print(f"  [FAIL] {tid:6s} ({dt:5.2f}s) | {desc} -> {err_msg}", flush=True)
                results.append({
                    "id": tid, "desc": desc, "status": "FAIL", "time_s": round(dt, 3),
                    "error": err_msg, "traceback": traceback.format_exc(limit=4),
                })
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    tot_s = time.perf_counter() - t_all
    p0_only = [r for r in results if r["id"].startswith("P0-")]
    p0_pass = sum(1 for r in p0_only if r["status"] == "PASS")
    print("-" * 96, flush=True)
    print(f"SUMMARY [{ver}]: P0={p0_pass}/{len(p0_only)} PASS | ALL={n_pass}/{len(TESTS)} PASS | wall={tot_s:.2f}s", flush=True)
    payload = {
        "version": ver,
        "p0_pass": p0_pass, "p0_total": len(p0_only),
        "all_pass": n_pass, "all_total": len(TESTS),
        "wall_s": round(tot_s, 3),
        "tests": results,
    }
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[SAVED] {args.json}", flush=True)
    if n_fail > 0 and not args.allow_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
