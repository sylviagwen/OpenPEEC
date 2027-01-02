"""
Regression tests for the 5 critical v0.7.5 code-review findings (A1-A5):
  A1: Green-table range error producing negative electrostatic self coefficient P_ii < 0
      in native-kernel fixtures (Dense, H-ACA, MBF, FMM).
  A2: Lost conductor area and incorrect units/transforms in discovery paths
      (nm GDS + nested AREF, _poly_to_rect dropping rs[1:], sub-50nm orthogonal drop,
       long/narrow 45-deg staircase cap, non-D4 magnification/rotation snapping).
  A3: History-dependent material caching in mesher.py (_mesher_*_cache + coarse _qdim)
      and stackup.py (load_process memoize_evals ignoring conductor/num_env mutations).
  A4: Explicit 1Hz interpreted as 1GHz (+ full SI units & sub-Hz range endpoint).
  A5: Unconverged GMRES results (strict tol without 2x slack, opt-in raise_on_nonconvergence,
      audit_sparams / Touchstone header / _wrap_afs_generic aggregation / CLI rc=3 / Dense mixed tol)
      and --no-afs disabling legacy Dense AAA interpolation.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import warnings
from pathlib import Path

import gdstk
import numpy as np
import pytest


def _write_basic_proc(path: Path, extra_metals: bool = False) -> str:
    if extra_metals:
        txt = (
            "define M1 = L10T0\n"
            "define M2 = L11T0\n"
            "define M3 = L12T0\n"
            "define metal8 = L18T0\n"
            "define V1 = L20T0\n"
            "define V2 = L21T0\n"
            "layer 50.0 4.0\n"
            "conductor 0.5 4.0e7 S/m M1\n"
            "via 0.5 1.0e7 S/m V1 M1 M2\n"
            "conductor 0.5 4.0e7 S/m M2\n"
            "via 0.5 1.0e7 S/m V2 M2 M3\n"
            "conductor 0.5 4.0e7 S/m M3\n"
            "conductor 1.0 5.0e7 S/m metal8\n"
            "layer infinity 1.0\n"
        )
    else:
        txt = (
            "define M1 = L10T0\n"
            "layer 50.0 4.0\n"
            "conductor 1.0 5.0e7 S/m M1\n"
            "layer infinity 1.0\n"
        )
    path.write_text(txt, encoding="utf-8")
    return str(path)


# ============================================================================
# A1: Green-table range error -> negative electrostatic self coefficient
# ============================================================================

def _build_coax_wide_panel_fixture():
    from openpeec.green import DielectricLayer, NLayerGreen
    from openpeec.mesher import ArbFilament, SurfacePanel

    diel = [
        DielectricLayer(0.0, 20e-6, 20e-6, eps_r=4.0, sigma=0.0, tan_delta=0.0),
        DielectricLayer(20e-6, float("inf"), float("inf"), eps_r=1.0, sigma=0.0, tan_delta=0.0),
    ]
    green = NLayerGreen(diel, bottom_bc="PEC")
    z0_m, z1_m = 5e-6, 6e-6
    nodes_xyz = np.array([[0.0, 0.0, z0_m], [0.0, 0.0, z1_m]], dtype=np.float64)
    fils = [
        ArbFilament(
            n0=0, n1=1, p0=nodes_xyz[0], p1=nodes_xyz[1],
            u_vec=np.array([0.0, 0.0, 1.0]), v_vec=np.array([1.0, 0.0, 0.0]),
            length=1e-6, width=2e-6, thickness=2e-6, resistance=0.1, sigma=3e7,
            is_via=True, is_tb_surf=False, is_side_surf=False,
        )
    ]
    panels = [
        SurfacePanel(
            0, 0, np.array([0.0, 0.0, z0_m]),
            np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
            50e-6, 50e-6, 2500e-12, z0_m, False,
        ),
        SurfacePanel(
            1, 1, np.array([0.0, 0.0, z1_m]),
            np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
            50e-6, 50e-6, 2500e-12, z1_m, False,
        ),
    ]
    mesh = {
        "n_nodes": 2,
        "nodes_xyz": nodes_xyz,
        "port_nodes": {"P1": 0, "P2": 1},
        "filaments": fils,
        "panels": panels,
    }
    return mesh, green, diel


def test_a1_dense_native_kernel_coax_wide_panels_positive_self_P() -> None:
    """A1: Dense native C++ assemble_Ptot_cpp must cover panel diagonals and produce P_ii > 0."""
    from openpeec.green import EPS0
    from openpeec.solver_dense import GPUFullWaveBackend

    mesh, green, _ = _build_coax_wide_panel_fixture()
    be = GPUFullWaveBackend(
        mesh, green, z0=50.0, green_workers=2, port_defs=["P1=P1", "P2=P2"],
    )
    pan_diag = math.hypot(50e-6, 50e-6)
    assert be.rho_grid_h[-1] >= pan_diag, (
        f"A1: Dense rho_grid[-1]={be.rho_grid_h[-1]*1e6:.2f} um < panel diagonal {pan_diag*1e6:.2f} um!"
    )
    assert bool(np.all(np.diff(be.rho_grid_h) > 0.0)), "A1: Dense rho_grid is not strictly monotonic!"

    pkgs = be._compute_green_tables_batch_cpp([1e9])
    be._assemble_on_gpu(pkgs[0])
    _P_np = be.P_tot_g.get() if hasattr(be.P_tot_g, "get") else np.asarray(be.P_tot_g)
    P_diag = np.real(np.diag(_P_np))
    assert bool(np.all(P_diag > 0.0)), (
        f"A1: Negative electrostatic self coefficient in Dense native kernel: P_diag={P_diag}"
    )
    # Physical sanity: parallel-plate estimate P_00 ~ d/(eps0*epsr*A) = 5e-6/(4*eps0*2500e-12) ~ 5.65e13 F^-1
    p_pp = 5e-6 / (4.0 * EPS0 * 2500e-12)
    assert 0.3 * p_pp <= P_diag[0] <= 1.5 * p_pp, (
        f"A1: P_00={P_diag[0]:.3e} outside physical range around parallel-plate {p_pp:.3e}"
    )
    S_1g = be.solve_batch(np.array([1e9]))
    sv_max = float(np.max(np.linalg.svd(S_1g[0], compute_uv=False)))
    assert sv_max <= 1.001, f"A1: Coaxial plates non-passive at 1 GHz: sv_max={sv_max:.6f}"


def test_a1_haca_native_kernel_coax_wide_panels_positive_self_P(tmp_path: Path) -> None:
    """A1: H-ACA native C++ _haca_core must cover panel diagonals and produce P_ii > 0."""
    from openpeec.green import batch_eval_green_tables, build_cubic_spline_coeffs
    from openpeec.solver_haca import HACAFullWaveBackend
    from openpeec.stackup import load_process

    mesh, _, diel = _build_coax_wide_panel_fixture()
    proc_p = _write_basic_proc(tmp_path / "a1_haca.proc")
    pp = load_process("a1_haca", proc_p)
    pp.dielectric_layers = diel
    pp.bottom_bc = "PEC"

    hb = HACAFullWaveBackend(mesh, pp, port_defs=["P1=P1:P2"], n_threads=2, verbose=False)
    pan_diag = math.hypot(50e-6, 50e-6)
    assert hb.rho_grid[-1] >= pan_diag, (
        f"A1: H-ACA rho_grid[-1]={hb.rho_grid[-1]*1e6:.2f} um < panel diagonal {pan_diag*1e6:.2f} um!"
    )
    gt = batch_eval_green_tables(hb.green, np.array([1e9]), hb.fil_z_unique, hb.pan_z_unique, hb.rho_grid, n_threads=2)
    gp_re_cs = build_cubic_spline_coeffs(hb.rho_grid, gt["dgp_re"])
    gp_im_cs = build_cubic_spline_coeffs(hb.rho_grid, gt["dgp_im"])
    Hp = hb.p_haca.build_freq_gpu(
        np.zeros(2, dtype=np.complex128), len(hb.pan_z_unique), hb.rho_grid,
        gt["dgp_re"][0], gp_re_cs[0], gp_im_cs[0], gt["c_inf_re"][0],
        tol=1e-4, max_rank=16, n_threads=2, c_inf_im_mat=gt["c_inf_im"][0], copy_near_cpu=True,
    )
    P_diag = np.real(np.diag(Hp._near_cpu_ref[:4].reshape(2, 2)))
    assert bool(np.all(P_diag > 0.0)), (
        f"A1: Negative electrostatic self coefficient in H-ACA native kernel: P_diag={P_diag}"
    )


def test_a1_rho_grid_helper_covers_diag_endpoints_cell_req_and_monotonic() -> None:
    """A1: Shared compute_required_rho_max & build_green_rho_grid cover all geometry extents."""
    from openpeec.green import build_green_rho_grid, compute_required_rho_max

    # Coaxial single-center wide panel + cell_req
    rmax = compute_required_rho_max(
        p_centers=np.array([[0.0, 0.0, 5e-6]]),
        p_lu=np.array([60e-6]),
        p_lv=np.array([80e-6]),
        cell_req=np.array([25e-6]),
    )
    assert rmax >= 100e-6 * 1.15
    g = build_green_rho_grid(rmax)
    assert g[0] == 0.0 and abs(g[-1] - rmax) <= 1e-15
    assert bool(np.all(np.diff(g) > 0.0))

    # Tiny geometry floor stays strictly monotonic
    g_small = build_green_rho_grid(2e-6)
    assert g_small[0] == 0.0 and g_small[-1] >= 2e-6
    assert bool(np.all(np.diff(g_small) > 0.0))


# ============================================================================
# A2: Discovery lost conductor area and incorrect units / transforms
# ============================================================================

def test_a2_nm_gds_and_nested_aref_transforms(tmp_path: Path) -> None:
    """A2: nm-unit GDS with nested AREF + rot + x_reflection + magnification matches gdstk.flatten()."""
    from openpeec.discovery import discover_from_gds
    from openpeec.stackup import load_process

    pp = load_process("a2_nm", _write_basic_proc(tmp_path / "a2_nm.proc"))
    lib = gdstk.Library(unit=1e-9, precision=1e-12)
    leaf = lib.new_cell("LEAF")
    leaf.add(gdstk.rectangle((1000, 2000), (4000, 3500), layer=10, datatype=0))
    leaf.add(gdstk.Label("P1", (1500, 2500), layer=10, texttype=0))
    mid = lib.new_cell("MID")
    mid.add(gdstk.Reference(
        leaf, origin=(5000, 1000), rotation=math.pi / 2, magnification=1.5,
        x_reflection=True, columns=2, rows=2, spacing=(6000, 8000),
    ))
    top = lib.new_cell("TOP")
    top.add(gdstk.Reference(
        mid, origin=(20000, -10000), rotation=math.pi, magnification=2.0,
        x_reflection=True, columns=2, rows=1, spacing=(50000, 0),
    ))
    gp = str(tmp_path / "nested_aref_nm.gds")
    lib.write_gds(gp)

    flat = top.copy("GT")
    flat.flatten()
    gt_boxes = sorted(
        (round(bb[0][0] * 1e-3, 4), round(bb[0][1] * 1e-3, 4),
         round(bb[1][0] * 1e-3, 4), round(bb[1][1] * 1e-3, 4))
        for p in flat.polygons for bb in [p.bounding_box()]
    )
    gt_lbls = sorted(
        (lb.text, round(lb.origin[0] * 1e-3, 4), round(lb.origin[1] * 1e-3, 4))
        for lb in flat.labels
    )

    for flat_mode in (False, True):
        disc = discover_from_gds(gp, pp, force_flattened=flat_mode)
        got_boxes = sorted((round(r.x0, 4), round(r.y0, 4), round(r.x1, 4), round(r.y1, 4)) for r in disc.global_rects)
        got_lbls = sorted((t, round(xy[0], 4), round(xy[1], 4)) for t, _, xy in disc.labels)
        assert got_boxes == gt_boxes, f"A2 (flat={flat_mode}): boxes mismatch {got_boxes} != {gt_boxes}"
        assert got_lbls == gt_lbls, f"A2 (flat={flat_mode}): labels mismatch {got_lbls} != {gt_lbls}"


def test_a2_mom_cell_nonrect_and_riser_no_lost_area(tmp_path: Path) -> None:
    """A2: Hierarchical MOM cell (<=400 polys) with U-shaped polygons & L-shaped riser loses 0% area."""
    from openpeec.discovery import discover_from_gds
    from openpeec.stackup import load_process

    pp = load_process("a2_mom", _write_basic_proc(tmp_path / "a2_mom.proc", extra_metals=True))
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    mom = lib.new_cell("mom_u_cell")
    u_pts = [(0, 0), (10, 0), (10, 8), (8, 8), (8, 2), (2, 2), (2, 8), (0, 8)]  # exact area = 44 um^2
    for lyr in (10, 11, 12):
        mom.add(gdstk.Polygon(u_pts, layer=lyr, datatype=0))
        for k in range(6):
            mom.add(gdstk.rectangle((2.5 + k * 0.9, 3.0), (2.9 + k * 0.9, 7.5), layer=lyr, datatype=0))
    # L-shaped M8 riser pad (exact area = 10*2 + 2*4 = 28 um^2)
    l_riser = [(0, 0), (10, 0), (10, 2), (2, 2), (2, 6), (0, 6)]
    mom.add(gdstk.Polygon(l_riser, layer=18, datatype=0))

    top = lib.new_cell("TOP")
    for k in range(4):
        top.add(gdstk.Reference(mom, origin=(k * 20.0, 0.0)))
    gp = str(tmp_path / "mom_u.gds")
    lib.write_gds(gp)

    disc = discover_from_gds(gp, pp, force_flattened=False)
    assert len(disc.archetypes) == 1 and len(disc.instances) == 4
    arch = next(iter(disc.archetypes.values()))
    exact_core_area = 3 * (44.0 + 6 * 0.4 * 4.5)  # 3 * (44 + 10.8) = 164.4 um^2
    got_core_area = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in arch.rects)
    assert abs(got_core_area - exact_core_area) <= 1e-2, (
        f"A2: MOM core area lost! got={got_core_area:.4f} vs exact={exact_core_area:.4f}"
    )
    got_riser_area = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in disc.global_rects if r.layer_name == "metal8")
    assert abs(got_riser_area - 4 * 28.0) <= 1e-2, (
        f"A2: L-shaped riser area lost! got={got_riser_area:.4f} vs exact={4*28.0:.4f}"
    )


def test_a2_sub50nm_orthogonal_poly_no_lost_area() -> None:
    """A2: Sub-50nm (40 nm) orthogonal L-shaped conductor must lose 0% area in _poly_to_rects."""
    from openpeec.discovery import _poly_to_rects

    # 40 nm wide L-shape: (0..5, 0..0.04) U (0..0.04, 0..5) -> area = 0.2 + 0.2 - 0.0016 = 0.3984 um^2
    l40 = gdstk.Polygon(
        [(0.0, 0.0), (5.0, 0.0), (5.0, 0.04), (0.04, 0.04), (0.04, 5.0), (0.0, 5.0)],
        layer=10, datatype=0,
    )
    rects = _poly_to_rects(l40, {(10, 0): "M1"})
    exact_a = abs(float(l40.area()))
    got_a = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in rects)
    assert len(rects) >= 2 and abs(got_a - exact_a) <= 1e-4 * exact_a, (
        f"A2: 40nm L-shape lost area: got={got_a:.6f} vs exact={exact_a:.6f} (n_rects={len(rects)})"
    )


def test_a2_long_narrow_45deg_trace_inscribed_coverage() -> None:
    """A2: Long narrow 45-deg trace (W=1um, span=251um) must retain >=75% inscribed area with <=1.001x cap."""
    from openpeec.discovery import _poly_to_rects

    w = 1.0
    w_x = w * math.sqrt(2.0)
    span = 250.0
    p45 = gdstk.Polygon(
        [(0.0, 0.0), (w_x, 0.0), (span + w_x, span), (span, span)],
        layer=10, datatype=0,
    )
    dropped = []
    rects = _poly_to_rects(p45, {(10, 0): "M1"}, dropped_area_out=dropped)
    exact_a = abs(float(p45.area()))
    got_a = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in rects)
    ratio = got_a / exact_a
    assert 0.75 <= ratio <= 1.001, (
        f"A2: Long 45-deg trace inscribed area ratio={ratio:.4f} (got={got_a:.2f}, exact={exact_a:.2f})"
    )
    assert len(rects) >= 200
    # Also verify fine 0.15 um 45-deg trace retains >=75% inscribed area
    w2 = 0.15
    w2_x = w2 * math.sqrt(2.0)
    p45_fine = gdstk.Polygon([(0.0, 0.0), (w2_x, 0.0), (15.0 + w2_x, 15.0), (15.0, 15.0)], layer=10, datatype=0)
    r2 = _poly_to_rects(p45_fine, {(10, 0): "M1"})
    a2_exact = abs(float(p45_fine.area()))
    a2_got = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in r2)
    assert 0.75 <= a2_got / a2_exact <= 1.001, f"A2: Fine 0.15um 45-deg ratio={a2_got/a2_exact:.4f}"


def test_a2_mom_cell_magnification_and_45deg_rot_fallback(tmp_path: Path) -> None:
    """A2: MOM cell instantiated with magnification!=1 or non-90deg rotation must NOT snap to unit D4."""
    from openpeec.discovery import discover_from_gds
    from openpeec.stackup import load_process

    pp = load_process("a2_tr", _write_basic_proc(tmp_path / "a2_tr.proc", extra_metals=True))
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    mom = lib.new_cell("mom_unit")
    for lyr in (10, 11, 12):
        for k in range(8):
            mom.add(gdstk.rectangle((0.0, k * 1.0), (10.0, k * 1.0 + 0.4), layer=lyr, datatype=0))
    mom.add(gdstk.Label("T1", (1.0, 1.0), layer=10, texttype=0))

    # Case 1: 4 instances all magnified by 2.0 (would have been emitted as 10x7.4 instead of 20x14.8!)
    top_mag = lib.new_cell("TOP_MAG")
    for k in range(4):
        top_mag.add(gdstk.Reference(mom, origin=(k * 40.0, 0.0), magnification=2.0))
    gp_mag = str(tmp_path / "mom_mag.gds")
    lib.write_gds(gp_mag)

    disc_mag = discover_from_gds(gp_mag, pp, cell_name="TOP_MAG", force_flattened=False)
    assert len(disc_mag.instances) == 0 and len(disc_mag.archetypes) == 0, (
        "A2: Magnified MOM refs should fall back to exact affine global_rects, not unit-scale D4 instances!"
    )
    exact_mag_area = 4 * (3 * 8 * (10.0 * 0.4) * (2.0 ** 2))  # 4 * 96 * 4 = 1536 um^2
    got_mag_area = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in disc_mag.global_rects)
    assert abs(got_mag_area - exact_mag_area) <= 1e-2, (
        f"A2: Magnified MOM area mismatch: got={got_mag_area:.2f} vs exact={exact_mag_area:.2f}"
    )
    # Check scaled label coordinate (origin 0,0 + 2.0*(1,1) = (2,2))
    assert any(t == "T1" and abs(xy[0] - 2.0) < 1e-4 and abs(xy[1] - 2.0) < 1e-4 for t, _, xy in disc_mag.labels)

    # Case 2: 4 instances rotated by 45 degrees (non-D4!)
    top_r45 = lib.new_cell("TOP_R45")
    for k in range(4):
        top_r45.add(gdstk.Reference(mom, origin=(k * 40.0, 0.0), rotation=math.pi / 4.0))
    gp_r45 = str(tmp_path / "mom_r45.gds")
    lib.write_gds(gp_r45)

    disc_r45 = discover_from_gds(gp_r45, pp, cell_name="TOP_R45", force_flattened=False)
    assert len(disc_r45.instances) == 0 and len(disc_r45.archetypes) == 0, (
        "A2: 45-deg rotated MOM refs must NOT snap to D4 rot=0 instances!"
    )
    exact_r45_area = 4 * (3 * 8 * (10.0 * 0.4))
    got_r45_area = sum((r.x1 - r.x0) * (r.y1 - r.y0) for r in disc_r45.global_rects)
    assert 0.70 * exact_r45_area <= got_r45_area <= 1.005 * exact_r45_area, (
        f"A2: 45-deg MOM fallback area ratio={got_r45_area/exact_r45_area:.3f}"
    )


# ============================================================================
# A3: History-dependent material caching
# ============================================================================

def test_a3_mesher_history_independent_material_eval(tmp_path: Path) -> None:
    """A3: Reusing ParsedProcess across build_gds_mesh calls must be 100% history-independent."""
    from openpeec.mesher import build_gds_mesh
    from openpeec.stackup import load_process

    proc_p = tmp_path / "a3_tbl.proc"
    proc_p.write_text(
        "define M1 = L10T0\n"
        "assume ohms/sq\n"
        "layer 100.0 11.9\n"
        "layer 2.0 4.0\n"
        "conductor 1.0 table(width) { 10 => 0.020, 20 => 0.040, 100 => 0.100 } M1\n"
        "layer infinity 1.0\n",
        encoding="utf-8",
    )

    def _mk_line(name: str, width_um: float) -> str:
        gp = str(tmp_path / name)
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        c = lib.new_cell("TOP")
        c.add(gdstk.rectangle((0.0, 0.0), (400.0, width_um), layer=10, datatype=0))
        c.add(gdstk.Label("P1", (1.0, 0.5 * width_um), layer=10, texttype=0))
        c.add(gdstk.Label("P2", (399.0, 0.5 * width_um), layer=10, texttype=0))
        lib.write_gds(gp)
        return gp

    g_a = _mk_line("w12p6.gds", 12.6)
    g_b = _mk_line("w17p4.gds", 17.4)

    pp_clean = load_process("a3", str(proc_p))
    m_b_clean = build_gds_mesh(
        g_b, "TOP", pp_clean, port_defs=["P1=P1", "P2=P2"],
        max_seg_um=50.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=1e9,
    )
    sig_clean = float(np.mean([f.sigma for f in m_b_clean["filaments"]]))

    # Shared ParsedProcess: A then B (previously collided in _qdim bin 15.0 -> 38.1% error!)
    pp_shared = load_process("a3", str(proc_p))
    _ = build_gds_mesh(
        g_a, "TOP", pp_shared, port_defs=["P1=P1", "P2=P2"],
        max_seg_um=50.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=1e9,
    )
    m_b_after = build_gds_mesh(
        g_b, "TOP", pp_shared, port_defs=["P1=P1", "P2=P2"],
        max_seg_um=50.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=1e9,
    )
    sig_after = float(np.mean([f.sigma for f in m_b_after["filaments"]]))

    assert not hasattr(pp_shared, "_mesher_sig_cache"), "A3: build_gds_mesh mutated parsed_proc with _mesher_sig_cache!"
    assert not hasattr(pp_shared, "_mesher_bias_cache"), "A3: build_gds_mesh mutated parsed_proc with _mesher_bias_cache!"
    assert abs(sig_after - sig_clean) <= 1e-9 * sig_clean, (
        f"A3: History-dependent conductivity! clean={sig_clean:.6e} vs afterA={sig_after:.6e}"
    )

    # Also verify within-single-mesh polygon-order independence (A+B vs B+A in same GDS)
    def _mk_pair(name: str, order_ab: bool) -> str:
        gp = str(tmp_path / name)
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        c = lib.new_cell("TOP")
        r_a = gdstk.rectangle((0.0, 0.0), (400.0, 12.6), layer=10, datatype=0)
        r_b = gdstk.rectangle((0.0, 50.0), (400.0, 67.4), layer=10, datatype=0)
        for r in ((r_a, r_b) if order_ab else (r_b, r_a)):
            c.add(r)
        c.add(gdstk.Label("P1", (1.0, 6.3), layer=10, texttype=0))
        c.add(gdstk.Label("P2", (1.0, 58.7), layer=10, texttype=0))
        lib.write_gds(gp)
        return gp

    m_ab = build_gds_mesh(
        _mk_pair("ab.gds", True), "TOP", load_process("a3", str(proc_p)),
        port_defs=["P1=P1", "P2=P2"], max_seg_um=50.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=1e9,
    )
    m_ba = build_gds_mesh(
        _mk_pair("ba.gds", False), "TOP", load_process("a3", str(proc_p)),
        port_defs=["P1=P1", "P2=P2"], max_seg_um=50.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=1e9,
    )
    sig_b_ab = float(np.mean([f.sigma for f in m_ab["filaments"] if f.p0[1] > 30e-6]))
    sig_b_ba = float(np.mean([f.sigma for f in m_ba["filaments"] if f.p0[1] > 30e-6]))
    assert abs(sig_b_ab - sig_b_ba) <= 1e-9 * sig_b_ab, (
        f"A3: Single-mesh polygon-order dependent sigma! AB={sig_b_ab:.6e} vs BA={sig_b_ba:.6e}"
    )


def test_a3_stackup_memoize_tracks_mutations(tmp_path: Path) -> None:
    """A3: load_process(memoize_evals=True) must invalidate automatically on conductor/num_env mutation."""
    from openpeec.stackup import load_process

    proc_p = tmp_path / "a3_mut.proc"
    proc_p.write_text(
        "define M1 = L10T0\n"
        "tc = 1.0\n"
        "layer 50.0 4.0\n"
        "conductor 1.0 5.0e7 S/m M1\n"
        "layer infinity 1.0\n",
        encoding="utf-8",
    )
    pp = load_process("a3_mut", str(proc_p), memoize_evals=True)
    assert abs(pp.eval_conductor_sigma("M1", 10.0, 2.0) - 5.0e7) < 1.0

    # Mutate nominal sigma_S_m (after clearing parsed sigma_expr)
    pp.conductors["M1"].sigma_expr = ""
    pp.conductors["M1"].sigma_S_m = 1.234e7
    assert abs(pp.eval_conductor_sigma("M1", 10.0, 2.0) - 1.234e7) < 1.0

    # Mutate dynamic expression & num_env (e.g. temperature scaling)
    pp.conductors["M1"].sigma_expr = "4.0e7 * tc"
    pp.num_env["tc"] = 1.0
    assert abs(pp.eval_conductor_sigma("M1", 10.0, 2.0) - 4.0e7) < 1.0
    pp.num_env["tc"] = 0.5
    assert abs(pp.eval_conductor_sigma("M1", 10.0, 2.0) - 2.0e7) < 1.0

    # Mutate bias_um
    assert abs(pp.eval_conductor_bias_um("M1", 10.0, 2.0) - 0.0) < 1e-12
    pp.conductors["M1"].bias_expr = ""
    pp.conductors["M1"].bias_um = -0.15
    assert abs(pp.eval_conductor_bias_um("M1", 10.0, 2.0) - (-0.15)) < 1e-12


# ============================================================================
# A4: Explicit 1Hz interpreted as 1GHz
# ============================================================================

def test_a4_explicit_hz_and_subhz_sweep_parsing() -> None:
    """A4: Explicit Hz/kHz/MHz/GHz/THz tokens & sub-Hz ranges parse with zero GHz fallback bug."""
    from openpeec.cli import OpenPEECUserError, _parse_single_freq_hz, parse_freq_args

    cases = [
        ("1Hz", 1.0),
        ("1hz", 1.0),
        ("1 Hz", 1.0),
        ("0Hz", 0.0),
        ("1000000000Hz", 1e9),
        ("1e9Hz", 1e9),
        ("1e-3Hz", 1e-3),
        ("1kHz", 1e3),
        ("1MHz", 1e6),
        ("1GHz", 1e9),
        ("1THz", 1e12),
        ("1", 1e9),
    ]
    for tok, exp in cases:
        got = _parse_single_freq_hz(tok, default_unit="G")
        assert abs(got - exp) <= 1e-12 * max(exp, 1.0), f"A4: {tok!r} -> {got} != {exp}"

    f_hz, _ = parse_freq_args("1Hz:100Hz:10Hz", None, None, None)
    assert abs(f_hz[0] - 1.0) < 1e-12 and abs(f_hz[-1] - 100.0) < 1e-12

    # Sub-uHz sweep must retain final endpoint (no 1.0 Hz floor on step tolerance!)
    f_sub, _ = parse_freq_args("1e-7Hz:3.5e-7Hz:1e-7Hz", None, None, None)
    assert abs(f_sub[-1] - 3.5e-7) < 1e-15, f"A4: Sub-Hz range dropped endpoint: {f_sub}"

    for bad_tok in ("-1Hz", "Hz", "GHz", "1foo", "nanHz", "infHz"):
        with pytest.raises(OpenPEECUserError):
            _parse_single_freq_hz(bad_tok, default_unit="G")


# ============================================================================
# A5: Unconverged GMRES & --no-afs disabling legacy Dense AAA interpolation
# ============================================================================

def test_a5_no_afs_disables_legacy_dense_interpolation(tmp_path: Path) -> None:
    """A5: CLI --no-afs --mode dense on 25 freqs must run 25/25 exact solves (zero AAA interp)."""
    import openpeec.cli as cli_mod
    import openpeec.solver_dense as sd

    proc_p = _write_basic_proc(tmp_path / "a5_dense.proc")
    gds_p = str(tmp_path / "a5_dense.gds")
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    c = lib.new_cell("TOP")
    c.add(gdstk.rectangle((0.0, 0.0), (40.0, 4.0), layer=10, datatype=0))
    c.add(gdstk.Label("P1", (1.0, 2.0), layer=10, texttype=0))
    c.add(gdstk.Label("P2", (39.0, 2.0), layer=10, texttype=0))
    lib.write_gds(gds_p)

    seen_freqs = []
    orig_sb = sd.GPUFullWaveBackend.solve_batch

    def _spy(self, f_arr):
        seen_freqs.extend(np.asarray(f_arr, dtype=np.float64).tolist())
        return orig_sb(self, f_arr)

    sd.GPUFullWaveBackend.solve_batch = _spy
    out_s2p = str(tmp_path / "a5_25.s2p")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = cli_mod.main([
                "run", gds_p, "--proc", proc_p, "-p", "P1=P1", "-p", "P2=P2",
                "--freq", "1:25:1", "--mode", "dense", "--no-afs", "--skip-check",
                "--device", "cpu", "--out", out_s2p, "--allow-nonpassive-unreferenced",
            ])
    finally:
        sd.GPUFullWaveBackend.solve_batch = orig_sb
    assert rc == 0, f"A5: CLI --no-afs returned rc={rc}\n{buf.getvalue()}"
    assert len(seen_freqs) == 25, f"A5: Expected 25 exact solves under --no-afs, got {len(seen_freqs)}"


def test_a5_unconverged_gmres_strict_tol_qa_touchstone_and_afs_agg(tmp_path: Path) -> None:
    """A5: Strict gmres_tol (no 2x slack), raise_on_nonconvergence, audit_sparams, Touchstone & AFS aggregation."""
    import openpeec.cli as cli_mod
    import openpeec.router as router_mod
    import openpeec.solver_haca as sh
    from openpeec.mesher import build_gds_mesh
    from openpeec.postprocess import audit_sparams, write_touchstone_snp
    from openpeec.stackup import load_process

    proc_p = _write_basic_proc(tmp_path / "a5_gmres.proc")
    gds_p = str(tmp_path / "a5_gmres.gds")
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    c = lib.new_cell("TOP")
    c.add(gdstk.rectangle((0.0, 0.0), (30.0, 6.0), layer=10, datatype=0))
    c.add(gdstk.rectangle((0.0, -20.0), (30.0, -10.0), layer=10, datatype=0))
    c.add(gdstk.Label("P1", (1.0, 3.0), layer=10, texttype=0))
    c.add(gdstk.Label("G1", (1.0, -15.0), layer=10, texttype=0))
    lib.write_gds(gds_p)

    pp = load_process("a5_g", proc_p)
    mesh = build_gds_mesh(
        gds_p, "TOP", pp, port_defs=["P1=P1:G1"],
        max_seg_um=15.0, n_lanes=1, nt_thick=1, nt_thin=1, f_max_hz=10e9,
    )

    orig_rg = sh._batched_right_gmres_fp64
    try:
        # Inject residual 1.5e-6 with gmres_tol=1e-6 (previously falsely accepted by 2.0*tol slack!)
        def _fake_slightly_unconv(mv, pre, B_g, **kw):
            X, nit, _ = orig_rg(mv, pre, B_g, **kw)
            return X, nit, 1.5e-6

        sh._batched_right_gmres_fp64 = _fake_slightly_unconv

        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always")
            hres = sh.solve_mesh_haca_gpu(
                mesh, pp, np.array([5e9]), port_defs=["P1=P1:G1"],
                n_threads=2, gmres_tol=1e-6, verbose=False,
            )
        assert hres["gmres_converged"] is False, (
            f"A5: Residual 1.5e-6 > tol=1e-6 falsely passed as gmres_converged={hres['gmres_converged']}!"
        )
        assert any(issubclass(w.category, RuntimeWarning) for w in wlog)

        # Opt-in fail-fast exception on unconverged GMRES
        with pytest.raises(RuntimeError, match="GMRES did not reach convergence"):
            sh.solve_mesh_haca_gpu(
                mesh, pp, np.array([5e9]), port_defs=["P1=P1:G1"],
                n_threads=2, gmres_tol=1e-6, verbose=False, raise_on_nonconvergence=True,
            )

        # audit_sparams must expose gmres_converged=False & gmres_ok=False
        qa = audit_sparams(np.array([5e9]), hres["S"], solver_res=hres)
        assert qa["gmres_converged"] is False and qa["gmres_ok"] is False
        assert qa["gmres_max_res"] >= 1.49e-6 and abs(qa["gmres_tol"] - 1e-6) < 1e-12

        # Touchstone header must explicitly flag unconverged GMRES
        snp_p = str(tmp_path / "unconv.s1p")
        write_touchstone_snp(snp_p, np.array([5e9]), hres["S"], port_names=["P1"], qa_meta=hres)
        hdr = "\n".join(ln for ln in Path(snp_p).read_text(encoding="utf-8").splitlines() if ln.startswith("!"))
        assert "GMRES_NOT_CONVERGED" in hdr and "gmres_converged=False" in hdr

        # CLI must return exit code 3 on unconverged GMRES (and emit RuntimeWarning)
        out_cli = str(tmp_path / "cli_unconv.s1p")
        buf = io.StringIO()
        with pytest.warns(RuntimeWarning, match="GMRES did not reach convergence"):
            with contextlib.redirect_stdout(buf):
                rc = cli_mod.main([
                    "run", gds_p, "--proc", proc_p, "-p", "P1=P1:G1",
                    "--freq", "5", "--mode", "haca", "--no-afs", "--skip-check",
                    "--device", "cpu", "--out", out_cli,
                ])
        assert rc == 3, f"A5: CLI returned rc={rc} (expected 3) for res=1.5e-6 > tol=1e-6!"
    finally:
        sh._batched_right_gmres_fp64 = orig_rg

    # router._wrap_afs_generic must preserve earlier batch's gmres_converged=False
    call_idx = {"k": 0}

    def _fake_batch_solver(f_b: np.ndarray):
        call_idx["k"] += 1
        S_b = np.zeros((len(f_b), 1, 1), dtype=np.complex128)
        for i, fv in enumerate(f_b):
            S_b[i, 0, 0] = 0.2 / (1.0 + 1j * fv / 50e9)
        failed_here = (call_idx["k"] == 1)
        return {
            "S": S_b,
            "freqs_hz": f_b,
            "gmres_converged": (not failed_here),
            "gmres_max_res": 2.5e-3 if failed_here else 1.0e-8,
            "rec_raw_max": 0.0,
            "sv_raw_max": 0.2,
        }

    freqs_afs = np.linspace(1e9, 20e9, 20, dtype=np.float64)
    _, _, meta = router_mod._wrap_afs_generic(
        _fake_batch_solver, freqs_afs,
        afs_kw={"min_samples": 6, "max_samples": 12, "tol": 1e-3},
        verbose=False,
    )
    assert meta["gmres_converged"] is False, (
        f"A5: _wrap_afs_generic overwrote earlier batch gmres_converged=False with {meta}"
    )
    assert meta["gmres_max_res"] >= 2.5e-3

    # Dense mixed-precision GMRES fallback must respect self.gmres_tol (no hardcoded 1e-7 slack)
    import inspect
    import openpeec.solver_dense as sd
    mixed_src = inspect.getsource(sd.GPUFullWaveBackend._solve_mixed_gmres)
    assert "max_res > 1e-7" not in mixed_src and "self.gmres_tol" in mixed_src
