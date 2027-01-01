"""
Unified OpenPEEC Auto-Router (`inspect_gds` + `solve`) — v0.7.3.

Automatically inspects any GDSII layout (< 1 s) and dispatches to the optimal GPU engine
without manual tuning, with optional universal strictly-passive Adaptive Frequency Sweep
(`afs=True`) across ALL engines (Dense, H-ACA, FMM v2.0, FullChip):
  1. `fullchip`: Repeating MOM / bypass-cap array (`n_caps >= 4` with top-metal PDN/RF)
                 -> GPU Archetype MBF Pre-Solver + Atomic H-ACA (or FMM v2.0 via `mode="fmm"`).
  2. `dense`:    Single devices, real taped-out passives, or standalone MOM unit cells
                 (`n_caps < 4` and estimated DOFs <= `dense_dof_threshold`)
                 -> V6.31 Dense GPU Backend (with automatic FP64 H-ACA VRAM guard).
  3. `haca`:     Large non-repeating layouts exceeding the dense sweet spot
                 -> Pure Zero-Dense Orientation-Decoupled H-ACA + Block-LDU GMRES.
  4. `fmm`:      2.5D GPU ML-bbFMM v2.0 (Cell-Schur inner smoother + M2L SVD compression)
                 supporting both arbitrary meshes (incl. 45-deg oblique & 30p+ LNAs)
                 and repeating full-chip MOM arrays.
"""
from __future__ import annotations

import math
import os
import resource
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import gdstk
import numpy as np

from .afs import adaptive_frequency_sweep
from .stackup import ParsedProcess, load_process
from .discovery import discover_from_gds, DiscoveryResult
from .mesher import build_gds_mesh
from .mbf import solve_unit_cell_gpu
from .solver_dense import estimate_dense_vram_gb, solve_mesh_dense_gpu
from .solver_haca import solve_fullchip_haca, solve_mesh_haca_gpu
from .solver_fmm import solve_fullchip_fmm, solve_mesh_fmm_gpu
from .postprocess import resolve_touchstone_emx_ports, write_touchstone_snp, audit_sparams
from ._xp import cp, HAS_CUPY, FMM_GPU_REQUIRED_MSG


def _count_cell_tree(
    cell: gdstk.Cell,
    memo: Optional[Dict[str, Tuple[int, int, int, int, bool]]] = None,
    _stack: Optional[set] = None,
) -> Tuple[int, int, int, int, bool]:
    if memo is None:
        memo = {}
    if _stack is None:
        _stack = set()
    cname = cell.name
    if cname in memo:
        return memo[cname]
    if cname in _stack:
        return (0, 0, 0, 0, False)
    _stack.add(cname)

    n_polys = len(cell.polygons)
    n_refs = 0
    n_labels = len(cell.labels)
    max_depth = 0
    has_vdd = any("VDD" in (lbl.text or "").upper() for lbl in cell.labels)

    for ref in cell.references:
        if ref.cell is None:
            continue
        rep = max(1, int(ref.repetition.size)) if (ref.repetition and ref.repetition.size > 1) else 1
        cp, cr, cl, cd, cv = _count_cell_tree(ref.cell, memo, _stack)
        n_polys += cp * rep
        n_refs += rep + cr * rep
        n_labels += cl * rep
        if cd + 1 > max_depth:
            max_depth = cd + 1
        if cv:
            has_vdd = True

    _stack.remove(cname)
    res = (n_polys, n_refs, n_labels, max_depth, has_vdd)
    memo[cname] = res
    return res


def _pick_top_cell(lib: gdstk.Library, cell_name: Optional[str] = None) -> gdstk.Cell:
    if cell_name:
        for c in lib.cells:
            if c.name == cell_name:
                return c
    tops = lib.top_level()
    if not tops:
        return lib.cells[0]
    memo: Dict[str, Tuple[int, int, int, int, bool]] = {}
    return max(
        tops,
        key=lambda c: (
            _count_cell_tree(c, memo)[2],
            _count_cell_tree(c, memo)[0],
            len(c.references),
            len(c.polygons),
        ),
    )


def inspect_gds(
    gds_path: str,
    pp: Any,
    cell_name: Optional[str] = None,
    force_flattened: bool = False,
    dense_dof_threshold: int = 36000,
    emx_ports: Optional[Sequence[str]] = None,
    meta: Optional[dict] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if isinstance(pp, str):
        pp = load_process(pp)
    lib = gdstk.read_gds(gds_path)
    top = _pick_top_cell(lib, cell_name)
    n_refs = len(top.references)
    n_polys, n_refs_expanded, n_labels, max_depth, has_vdd_label = _count_cell_tree(top)

    disc: Optional[DiscoveryResult] = None
    n_caps = 0
    n_arch = 0
    n_global = 0
    n_rf_moms = 0
    if n_polys >= 24 or n_refs >= 1:
        try:
            disc = discover_from_gds(
                gds_path, pp, force_flattened=force_flattened, cell_name=top.name
            )
            n_caps = len(disc.instances)
            n_arch = len(disc.archetypes)
            n_global = len(disc.global_rects)
            n_rf_moms = len(disc.rf_mom_instances)
        except Exception:
            disc = None
            n_caps = n_arch = n_global = n_rf_moms = 0

    est_dofs = int(n_polys * 18)

    if n_caps >= 4 and n_arch >= 1 and n_global > 0:
        rec_mode = "fullchip"
        sub_route = "fullchip_mbf_haca"
        reason = f"Repeating bypass-cap array detected ({n_caps} cells, {n_arch} archetypes, {n_global} global PDN/RF rects)"
    elif n_caps == 1 and n_arch == 1 and n_global <= 4 and has_vdd_label and (emx_ports is None or len(emx_ports) == 2):
        rec_mode = "dense"
        sub_route = "mom_unit_dense"
        reason = "Standalone multi-layer MOM unit cell detected (1 cell, 2-port VDD/VSS) -> dense GPU unit solver"
    elif est_dofs > dense_dof_threshold and n_caps < 4:
        rec_mode = "haca"
        sub_route = "pure_haca"
        reason = f"Large non-repeating layout ({n_polys} polys, est_dofs={est_dofs} > {dense_dof_threshold}) -> zero-dense H-ACA"
    else:
        rec_mode = "dense"
        sub_route = "v6_dense"
        reason = f"Single device / compact module ({n_polys} polys, est_dofs={est_dofs} <= {dense_dof_threshold}) -> V6.31 dense GPU"

    return {
        "recommended_mode": rec_mode,
        "sub_route": sub_route,
        "top_cell": top.name,
        "n_polygons_flat": int(n_polys),
        "n_refs": int(n_refs),
        "n_refs_expanded": int(n_refs_expanded),
        "max_depth": int(max_depth),
        "n_labels": int(n_labels),
        "n_caps": int(n_caps),
        "n_archetypes": int(n_arch),
        "n_rf_moms": int(n_rf_moms),
        "n_global_rects": int(n_global),
        "est_dofs": est_dofs,
        "reason": reason,
        "inspect_s": round(time.perf_counter() - t0, 3),
        "_disc": disc,
    }


def _wrap_afs_generic(
    solve_batch_fn,
    freqs_arr: np.ndarray,
    afs_kw: Optional[Dict[str, Any]],
    verbose: bool,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Run universal AFS over any solver returning a dict containing 'S' while preserving honest raw metrics."""
    last_meta: Dict[str, Any] = {}
    max_rec_raw = 0.0
    max_rec_abs = 0.0
    max_sv_raw = 0.0

    def _batch_cb(f_b: np.ndarray) -> np.ndarray:
        nonlocal last_meta, max_rec_raw, max_rec_abs, max_sv_raw
        r = solve_batch_fn(f_b)
        last_meta = {k: v for k, v in r.items() if k not in ("S", "freqs_hz")}
        max_rec_raw = max(max_rec_raw, float(r.get("rec_raw_max", r.get("rec_max", 0.0)) or 0.0))
        max_rec_abs = max(max_rec_abs, float(r.get("rec_raw_abs", 0.0) or 0.0))
        max_sv_raw = max(max_sv_raw, float(r.get("sv_raw_max", r.get("sv_max", 0.0)) or 0.0))
        return r["S"]

    akw = dict(afs_kw or {})
    akw.setdefault("tol", 3e-3)
    akw.setdefault("min_samples", 6)
    akw.setdefault("max_samples", 16)
    akw.setdefault("verbose", verbose)
    afs_res = adaptive_frequency_sweep(
        lambda f_hz: _batch_cb(np.array([f_hz], dtype=np.float64))[0],
        freqs_arr,
        solve_batch_freq=_batch_cb,
        **akw,
    )
    afs_info = {k: v for k, v in afs_res.items() if k not in ("S", "sampled_S", "est_err_curve", "poles_hz", "freqs_hz")}
    afs_info["sampled_freqs_ghz"] = [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]]
    # Preserve raw solver metrics captured before any inner symmetrization
    afs_info["rec_raw_max"] = max(float(afs_info.get("rec_raw_max", 0.0)), max_rec_raw)
    afs_info["rec_raw_abs"] = max(float(afs_info.get("rec_raw_abs", 0.0)), max_rec_abs)
    afs_info["rec_max"] = afs_info["rec_raw_max"]
    afs_info["sv_raw_max"] = max(float(afs_info.get("sv_raw_max", 0.0)), max_sv_raw)
    return afs_res["S"], afs_info, last_meta


def solve(
    gds_path: str,
    proc_path: str,
    freqs_hz: Sequence[float],
    ports: Optional[List[str]] = None,
    *,
    cell_name: Optional[str] = None,
    pdk_name: Optional[str] = None,
    def_files: Optional[List[str]] = None,
    parsed_proc: Optional[ParsedProcess] = None,
    mode: str = "auto",
    accuracy: str = "standard",
    force_flattened: bool = False,
    dense_dof_threshold: int = 36000,
    fmm_dof_threshold: int = 80000,
    vram_cap_gb: float = 13.5,
    z0: float = 50.0,
    precision: str = "auto",
    fast_sweep: bool = True,
    afs: bool = False,
    afs_kw: Optional[dict] = None,
    green_workers: int = 4,
    n_threads: int = 4,
    meta: Optional[dict] = None,
    out_snp: Optional[str] = None,
    mesh_kw: Optional[dict] = None,
    fullchip_kw: Optional[dict] = None,
    haca_kw: Optional[dict] = None,
    fmm_kw: Optional[dict] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Unified OpenPEEC Entry Point (Dense + H-ACA + FMM v2.0 + FullChip + Passive AFS).

    Parameters
    ----------
    mode : {"auto", "dense", "haca", "fmm", "fullchip"}
        Solver route selector.
    afs : bool, default False
        Enable universal strictly-passive Adaptive Frequency Sweep (`openpeec.afs`),
        evaluating only ~7-11 adaptive frequencies to reconstruct dense broadband sweeps
        (e.g. 201 frequencies) with strict `sv_max <= 1.000000` and S-RMS < 0.005.
    afs_kw : dict, optional
        Keyword arguments forwarded to `adaptive_frequency_sweep` (e.g. `tol`, `min_samples`, `max_samples`).
    """
    t_entry0 = time.perf_counter()
    freqs_arr = np.asarray(freqs_hz, dtype=np.float64)
    pdk_lbl = pdk_name or (meta.get("pdk") if meta else None) or os.path.splitext(os.path.basename(proc_path))[0]
    defs = def_files if def_files is not None else (meta.get("def_files", []) if meta else [])
    pp = parsed_proc if parsed_proc is not None else load_process(pdk_lbl, proc_path, def_files=defs)

    emx_ports = list(ports) if ports is not None else (resolve_touchstone_emx_ports(meta) if meta else None)

    info = inspect_gds(
        gds_path, pp, cell_name=cell_name, force_flattened=force_flattened,
        dense_dof_threshold=dense_dof_threshold, emx_ports=emx_ports, meta=meta,
    )
    if mode == "auto":
        route = info["recommended_mode"]
        sub_route = info["sub_route"]
    else:
        route = mode.lower()
        if route not in ("dense", "haca", "fmm", "fullchip"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose from: auto, dense, haca, fmm, fullchip.")
        sub_route = {
            "dense": "mom_unit_dense" if info["sub_route"] == "mom_unit_dense" else "v6_dense",
            "haca": "pure_haca",
            "fmm": "fullchip_mbf_fmm" if info["recommended_mode"] == "fullchip" else "pure_fmm",
            "fullchip": "fullchip_mbf_haca",
        }[route]
    if route == "fmm" and not HAS_CUPY:
        raise RuntimeError(FMM_GPU_REQUIRED_MSG)

    if verbose:
        print(f"[OpenPEEC router] mode={mode} -> route={route} ({sub_route}) afs={afs} | {info['reason']}", flush=True)

    # ------------------------------------------------------------------------
    # Route A: Full-Chip MBF + Atomic H-ACA (or Full-Chip MBF + FMM v2.0)
    # ------------------------------------------------------------------------
    if route == "fullchip":
        if not emx_ports:
            raise ValueError("Full-chip mode requires explicit EMX port definitions.")
        fkw = dict(fullchip_kw or {})
        if info["n_caps"] >= 500:
            fkw.setdefault("aca_tol_z", 1.5e-4)
            fkw.setdefault("aca_tol_p", 2.0e-4)
            fkw.setdefault("aca_max_rank", 18)
        if afs and len(freqs_arr) > 6:
            S_afs, afs_info, meta_last = _wrap_afs_generic(
                lambda fb: solve_fullchip_haca(
                    gds_path, emx_ports, pp, fb,
                    force_flattened=force_flattened, n_threads=n_threads, verbose=verbose,
                    prediscovered=info.get("_disc"), z0=z0, **fkw,
                ),
                freqs_arr, afs_kw, verbose,
            )
            res = {**meta_last, "S": S_afs, "freqs_hz": freqs_arr, "afs_info": afs_info}
            res["sv_max"] = afs_info["sv_max"]
            res["sv_raw_max"] = afs_info["sv_raw_max"]
            res["sv_interp_raw_max"] = afs_info.get("sv_interp_raw_max", afs_info["sv_raw_max"])
            res["rec_max"] = afs_info["rec_raw_max"]
            res["rec_raw_max"] = afs_info["rec_raw_max"]
            res["rec_raw_abs"] = afs_info.get("rec_raw_abs", 0.0)
            res["n_clamped"] = int(afs_info.get("n_clamped", 0))
        else:
            res = solve_fullchip_haca(
                gds_path, emx_ports, pp, freqs_arr,
                force_flattened=force_flattened, n_threads=n_threads, verbose=verbose,
                prediscovered=info.get("_disc"), z0=z0, **fkw,
            )
        res["route_selected"] = "fullchip"
        res["sub_route"] = sub_route
        res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
        res["wall_s"] = round(time.perf_counter() - t_entry0, 3)

    elif route == "fmm" and sub_route == "fullchip_mbf_fmm":
        if not emx_ports:
            raise ValueError("Full-chip FMM mode requires explicit EMX port definitions.")
        fkw = dict(fmm_kw or {}); eff_v = fkw.pop("verbose", verbose)
        res = solve_fullchip_fmm(
            gds_path, emx_ports, pp, freqs_arr,
            force_flattened=force_flattened, n_threads=fkw.pop("n_threads", n_threads), verbose=eff_v,
            prediscovered=info.get("_disc"), afs=fkw.pop("afs", afs), afs_kw=fkw.pop("afs_kw", afs_kw), z0=z0, **fkw,
        )
        res["route_selected"] = "fmm"
        res["sub_route"] = sub_route
        res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
        res["wall_s"] = round(time.perf_counter() - t_entry0, 3)

    # ------------------------------------------------------------------------
    # Route B1: Standalone Multi-Layer MOM Unit Cell (Dense GPU Unit Solver)
    # ------------------------------------------------------------------------
    elif route == "dense" and sub_route == "mom_unit_dense":
        t_d0 = time.perf_counter()
        disc = info.get("_disc") if info.get("_disc") is not None else discover_from_gds(gds_path, pp, force_flattened=True)
        t_disc = time.perf_counter() - t_d0
        arch = next(iter(disc.archetypes.values()))
        # P0-16: Map GDS label coordinates into canonical archetype frame and forward emx_ports!
        port_lbl_local: Dict[str, Tuple[float, float]] = {}
        if disc.labels and disc.instances:
            inst0 = disc.instances[0]
            cx0, cy0 = inst0.center_um
            for ltxt, _, (lx, ly) in disc.labels:
                dx, dy = lx - cx0, ly - cy0
                # Inverse of instance (mirror_x then rot_deg)
                r_inv = (-int(inst0.rot_deg)) % 360
                if r_inv == 90:
                    dx, dy = -dy, dx
                elif r_inv == 180:
                    dx, dy = -dx, -dy
                elif r_inv == 270:
                    dx, dy = dy, -dx
                if inst0.mirror_x:
                    dx = -dx
                port_lbl_local[ltxt] = (float(dx), float(dy))
        if afs and len(freqs_arr) > 6:
            S_arr, afs_info, ures = _wrap_afs_generic(
                lambda fb: solve_unit_cell_gpu(
                    arch, pp, fb, n_seg_finger=4, add_m8_pads=True, n_lanes_pan=2, z0=z0,
                    emx_ports=emx_ports, port_label_coords=port_lbl_local or None,
                ),
                freqs_arr, afs_kw, verbose,
            )
            ures["S"] = S_arr
            ures["afs_info"] = afs_info
            sv_raw_max = float(afs_info["sv_raw_max"])
            rec_raw_max = float(afs_info["rec_raw_max"])
            rec_raw_abs = float(afs_info.get("rec_raw_abs", 0.0))
        else:
            ures = solve_unit_cell_gpu(
                arch, pp, freqs_arr, n_seg_finger=4, add_m8_pads=True, n_lanes_pan=2, z0=z0,
                emx_ports=emx_ports, port_label_coords=port_lbl_local or None,
            )
            S_arr = ures["S"]
            sv_raw_max = float(ures.get("sv_raw_max", 0.0))
            rec_raw_max = float(ures.get("rec_raw_max", 0.0))
            rec_raw_abs = float(ures.get("rec_raw_abs", 0.0))
        sv_max = max(float(np.max(np.linalg.svd(S_arr[k], compute_uv=False))) for k in range(len(freqs_arr)))
        vram_gb = float(cp.get_default_memory_pool().total_bytes() / (1024.0 ** 3))
        cp.get_default_memory_pool().free_all_blocks()
        res = {
            **ures,
            "route_selected": "dense",
            "sub_route": "mom_unit_dense",
            "inspect_info": {k: v for k, v in info.items() if k != "_disc"},
            "n_ports": S_arr.shape[1],
            "sv_max": round(sv_max, 6),
            "sv_raw_max": round(sv_raw_max, 6),
            "rec_max": float(rec_raw_max),
            "rec_raw_max": float(rec_raw_max),
            "rec_raw_abs": float(rec_raw_abs),
            "max_reciprocity": float(rec_raw_max),
            "peak_vram_gb": round(vram_gb, 4),
            "global_peak_vram_gb": round(vram_gb, 4),
            "time_discovery_s": round(t_disc, 3),
            "wall_s": round(time.perf_counter() - t_entry0, 3),
        }

    # ------------------------------------------------------------------------
    # Route B2, C, D: Arbitrary-Polygon GDS -> Dense OR H-ACA OR FMM v2.0
    # ------------------------------------------------------------------------
    else:
        cname = cell_name or (meta.get("cell_name") if meta else None) or info["top_cell"]
        acc_tier = str(accuracy or "standard").strip().lower()
        if acc_tier not in ("standard", "high"):
            raise ValueError(f"Unsupported accuracy '{accuracy}'. Choose from: standard, high.")
        cur_kw = dict(mesh_kw or {})
        f_max_req = float(np.max(freqs_arr)) if len(freqs_arr) > 0 else 50e9
        cur_kw.setdefault("f_max_hz", f_max_req)
        has_thick_metal = any(c.thickness_um >= 1.5 for c in pp.conductors.values())
        max_thick_um = max((c.thickness_um for c in pp.conductors.values()), default=0.5)
        is_large_flat = (info.get("n_polygons_flat", 0) >= 50000)

        # v7.2 Unified Dual-Tier First-Principles Accuracy Controls:
        # - standard: compact DOF + universal physics (distributed wide vias, conformal 45-deg strips,
        #             delta(f_max)-graded 2D skin, Kramers-Kronig complex half-layer skin ALWAYS on thick metals)
        # - high:     tapeout sign-off (finer delta(f_max) 2D cross-section & wavelength-capped panels/segments
        #             + tighter H-ACA/FMM/GMRES tolerances, bounded safely within GPU VRAM)
        if acc_tier == "high":
            if is_large_flat:
                cur_kw.setdefault("max_seg_um", 14.0)
                cur_kw.setdefault("gnd_outer_seg_um", 30.0)
                cur_kw.setdefault("max_panel_um", 28.0)
                cur_kw.setdefault("n_lanes", 3)
                cur_kw.setdefault("nt_thick", 3)
                cur_kw.setdefault("nt_thin", 1)
            else:
                lam_g_um = (3e8 / max(f_max_req, 1e9)) / math.sqrt(4.1) * 1e6
                cur_kw.setdefault("max_seg_um", round(min(7.5, max(5.0, lam_g_um / 45.0)), 2))
                cur_kw.setdefault("max_panel_um", round(min(15.0, max(10.0, lam_g_um / 28.0)), 2))
                cur_kw.setdefault("gnd_outer_seg_um", 18.0)
                cur_kw.setdefault("n_lanes", 5 if has_thick_metal else 4)
                cur_kw.setdefault("nt_thick", 6 if (max_thick_um >= 2.0 and f_max_req >= 75e9) else 5)
                cur_kw.setdefault("nt_thin", 2)
                cur_kw.setdefault("independent_z", True)
        else:
            if has_thick_metal and (not is_large_flat) and max_thick_um >= 2.5 and f_max_req >= 120e9:
                cur_kw.setdefault("nt_thick", 5)

        if has_thick_metal:
            if "n_lanes" in cur_kw and int(cur_kw["n_lanes"]) < 2:
                cur_kw["n_lanes"] = 2
            if "nt_thick" in cur_kw and int(cur_kw["nt_thick"]) < 2:
                cur_kw["nt_thick"] = 2
            cur_kw.setdefault("adaptive_lanes", True)
        cur_kw.setdefault("rf_adaptive_refine", True)
        # v7.2 Track B1: Enable Kramers-Kronig complex 2D half-layer skin whenever thick metal is present
        use_half_skin = cur_kw.pop("use_half_skin", True if (has_thick_metal or max_thick_um >= 0.85) else False)

        if route in ("haca", "fmm"):
            if info.get("n_rf_moms", 0) > 0:
                cur_kw.setdefault("compress_rf_moms", True)
            if mode == "auto" and is_large_flat:
                cur_kw.setdefault("max_seg_um", 18.0)
                cur_kw.setdefault("gnd_outer_seg_um", 40.0)
                cur_kw.setdefault("n_lanes", 2)
                cur_kw.setdefault("nt_thick", 2)
                cur_kw.setdefault("nt_thin", 1)
                cur_kw.setdefault("merge_vias", True)
                cur_kw.setdefault("heal_slots_um", 5.0)
        mesh = build_gds_mesh(gds_path, cname, pp, meta=meta, emx_ports=emx_ports, **cur_kw)
        nf, np_cnt, nn = len(mesh["filaments"]), len(mesh["panels"]), int(mesh["n_nodes"])
        n_mna = nf + np_cnt + nn

        if mode == "auto":
            if n_mna >= fmm_dof_threshold and HAS_CUPY:
                route = "fmm"
                sub_route = "pure_fmm_auto_upgrade"
            elif route == "dense" and ((n_mna > dense_dof_threshold) or ((not HAS_CUPY) and (nf > 2200 or np_cnt > 2200))):
                route = "haca"
                sub_route = "pure_haca_cpu_auto_upgrade" if not HAS_CUPY else "pure_haca_auto_upgrade"

        if route == "fmm":
            fkw = dict(fmm_kw or {}); eff_v = fkw.pop("verbose", verbose)
            fkw.setdefault("use_half_skin", use_half_skin)
            if acc_tier == "high":
                fkw.setdefault("gmres_tol", 5e-7)
                fkw.setdefault("m2l_svd_tol", 5e-5)
            res = solve_mesh_fmm_gpu(
                mesh, pp, freqs_arr, emx_ports=emx_ports, n_threads=fkw.pop("n_threads", n_threads),
                afs=fkw.pop("afs", afs), afs_kw=fkw.pop("afs_kw", afs_kw), z0=z0, verbose=eff_v, **fkw,
            )
            res["route_selected"] = "fmm"
            res["sub_route"] = sub_route
            res["gds_stats"] = mesh.get("gds_stats", {})
            res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
            res["wall_s"] = round(time.perf_counter() - t_entry0, 3)

        elif route == "haca":
            hkw = dict(haca_kw or {})
            if mode == "auto" and info.get("n_polygons_flat", 0) >= 50000:
                hkw.setdefault("gmres_tol", 5e-6)
            hkw.setdefault("use_half_skin", use_half_skin)
            if acc_tier == "high":
                hkw.setdefault("aca_tol_z", 5e-5)
                hkw.setdefault("aca_tol_p", 5e-5)
                hkw.setdefault("gmres_tol", 5e-7)
            hkw.setdefault("z0", z0)
            if afs and len(freqs_arr) > 6:
                res = _solve_mesh_haca_with_afs(
                    mesh, pp, freqs_arr, emx_ports=emx_ports, n_threads=n_threads,
                    afs_kw=afs_kw, verbose=verbose, haca_kw=hkw,
                )
            else:
                res = solve_mesh_haca_gpu(
                    mesh, pp, freqs_arr, emx_ports=emx_ports, n_threads=n_threads, verbose=verbose, **hkw
                )
            res["route_selected"] = "haca"
            res["sub_route"] = "pure_haca_rf_mom_mbf" if res.get("n_rf_moms_stamped", 0) > 0 else sub_route
            res["gds_stats"] = mesh.get("gds_stats", {})
            res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
            res["wall_s"] = round(time.perf_counter() - t_entry0, 3)

        else:
            est_v = estimate_dense_vram_gb(len(mesh["filaments"]), len(mesh["panels"]), int(mesh["n_nodes"]), precision)
            try:
                free_v = cp.cuda.Device().mem_info[0] / 1e9
            except Exception:
                free_v = vram_cap_gb
            eff_cap = min(vram_cap_gb, max(free_v - 1.5, 1.0))
            if est_v > eff_cap and mode == "auto":
                hkw = dict(haca_kw or {})
                hkw.setdefault("use_half_skin", use_half_skin)
                if acc_tier == "high":
                    hkw.setdefault("aca_tol_z", 5e-5)
                    hkw.setdefault("aca_tol_p", 5e-5)
                    hkw.setdefault("gmres_tol", 5e-7)
                hkw.setdefault("z0", z0)
                if afs and len(freqs_arr) > 6:
                    res = _solve_mesh_haca_with_afs(
                        mesh, pp, freqs_arr, emx_ports=emx_ports, n_threads=n_threads,
                        afs_kw=afs_kw, verbose=verbose, haca_kw=hkw,
                    )
                else:
                    res = solve_mesh_haca_gpu(
                        mesh, pp, freqs_arr, emx_ports=emx_ports, n_threads=n_threads, verbose=verbose, **hkw
                    )
                res["vram_coarsened"] = False
                res["route_selected"] = "haca"
                res["sub_route"] = "pure_haca_vram_upgrade"
                res["gds_stats"] = mesh.get("gds_stats", {})
                res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
                res["wall_s"] = round(time.perf_counter() - t_entry0, 3)
            else:
                if afs and len(freqs_arr) > 6:
                    from .green import NLayerGreen
                    from .solver_dense import GPUFullWaveBackend
                    green = NLayerGreen(pp.dielectric_layers, bottom_bc=pp.bottom_bc)
                    backend = GPUFullWaveBackend(
                        mesh, green, z0=z0, precision=precision, green_workers=green_workers,
                        emx_ports=emx_ports, use_half_skin=use_half_skin, v5_passivity=True,
                    )
                    akw = dict(afs_kw or {})
                    akw.setdefault("tol", 3e-3)
                    akw.setdefault("min_samples", 6)
                    akw.setdefault("max_samples", 16)
                    akw.setdefault("verbose", verbose)
                    afs_res = adaptive_frequency_sweep(
                        lambda f_hz: backend.solve_batch(np.array([f_hz], dtype=np.float64))[0],
                        freqs_arr,
                        solve_batch_freq=backend.solve_batch,
                        **akw,
                    )
                    afs_info = {k: v for k, v in afs_res.items() if k not in ("S", "sampled_S", "est_err_curve", "poles_hz", "freqs_hz")}
                    afs_info["sampled_freqs_ghz"] = [round(float(x / 1e9), 4) for x in afs_res["sampled_freqs_hz"]]
                    res = {
                        "S": afs_res["S"], "freqs_hz": freqs_arr,
                        "n_nodes": int(mesh["n_nodes"]), "n_filaments": nf, "n_panels": np_cnt,
                        "n_ports": afs_res["S"].shape[1],
                        "port_names": list(backend.port_names),
                        "sv_max": afs_info["sv_max"],
                        "sv_raw_max": afs_info["sv_raw_max"],
                        "sv_interp_raw_max": afs_info.get("sv_interp_raw_max", afs_info["sv_raw_max"]),
                        "rec_max": afs_info["rec_raw_max"],
                        "rec_raw_max": afs_info["rec_raw_max"],
                        "rec_raw_abs": afs_info.get("rec_raw_abs", 0.0),
                        "max_reciprocity": afs_info["rec_raw_max"],
                        "n_clamped": int(afs_info.get("n_clamped", 0)),
                        "peak_vram_gb": round(float(cp.get_default_memory_pool().total_bytes() / (1024.0 ** 3)), 4),
                        "afs_info": afs_info,
                    }
                    del backend
                else:
                    res = solve_mesh_dense_gpu(
                        mesh, pp, freqs_arr, emx_ports=emx_ports, z0=z0, precision=precision,
                        fast_sweep=fast_sweep, green_workers=green_workers, use_half_skin=use_half_skin,
                    )
                res["vram_coarsened"] = False
                res["route_selected"] = "haca" if res.get("fallback_from_dense") else "dense"
                res["sub_route"] = "pure_haca_vram_upgrade" if res.get("fallback_from_dense") else sub_route
                res["gds_stats"] = mesh.get("gds_stats", {})
                res["inspect_info"] = {k: v for k, v in info.items() if k != "_disc"}
                res["wall_s"] = round(time.perf_counter() - t_entry0, 3)

    res.setdefault("accuracy", str(accuracy or "standard").strip().lower())
    res.setdefault("z0", float(z0))
    res.setdefault("device_used", "gpu" if HAS_CUPY else "cpu")
    res.setdefault("peak_ram_gb", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3))
    if out_snp:
        write_touchstone_snp(out_snp, freqs_arr, res["S"], port_names=res.get("port_names"), z0=float(z0))
        res["out_snp"] = os.path.abspath(out_snp)
    return res


def _solve_mesh_haca_with_afs(
    mesh: dict,
    pp,
    freqs_arr: np.ndarray,
    emx_ports: Optional[List[str]] = None,
    n_threads: int = 4,
    afs_kw: Optional[Dict[str, Any]] = None,
    verbose: bool = False,
    haca_kw: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Helper invoking solve_mesh_haca_gpu with universal strictly-passive AFS."""
    hkw = dict(haca_kw or {})
    S_afs, afs_info, meta_last = _wrap_afs_generic(
        lambda fb: solve_mesh_haca_gpu(
            mesh, pp, fb, emx_ports=emx_ports, n_threads=n_threads, verbose=verbose, **hkw
        ),
        freqs_arr, afs_kw, verbose,
    )
    out = {**meta_last, "S": S_afs, "freqs_hz": freqs_arr, "afs_info": afs_info}
    out["sv_max"] = afs_info["sv_max"]
    out["sv_raw_max"] = afs_info["sv_raw_max"]
    out["sv_interp_raw_max"] = afs_info.get("sv_interp_raw_max", afs_info["sv_raw_max"])
    out["rec_max"] = afs_info["rec_raw_max"]
    out["rec_raw_max"] = afs_info["rec_raw_max"]
    out["rec_raw_abs"] = afs_info.get("rec_raw_abs", 0.0)
    out["max_reciprocity"] = afs_info["rec_raw_max"]
    out["n_clamped"] = int(afs_info.get("n_clamped", 0))
    return out
