"""
OpenPEEC v0.7.5 Pre-Simulation Layout Health Check (`precheck`).

Performs a fast (< 2-3 s even on 44 MB / 13.7M-polygon tape-out GDSII) non-destructive audit:
  1. Dummy Fill (`FMET/FODPO/fill_m*`, dummy datatypes) & Seal Ring / CDU detection + one-click filtering.
  2. Unstripped Active Devices (`OD/PO/CO` transistors, `NMOS/PMOS/nch/pch`) & Suspected High-R Poly
     Resistors (`RPO/RH/PO`, `res_*`, `rppoly*`) detection with exact cell/bbox locations.
  3. 3D Port & Pin Connectivity Audit against `.proc` metal/via stack, actively catching
     floating/open ports (e.g. RF GSG pads on `AP` missing `RV(85,0)` vias, recommending sink to `M9`).

Python API:
  rep = openpeec.precheck(gds_path, proc_path, ports=...)
  print(rep.summary_text())

CLI:
  python -m openpeec.precheck TOPcell.gds TOPcell process.proc [--clean-gds cleaned.gds]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import gdstk
import numpy as np

from .stackup import ParsedProcess, load_process
from .discovery import (
    _DUMMY_CELL_RE,
    _SEALRING_CELL_RE,
    _PAD_CELL_RE,
    _ref_affine_matrix,
)

# Common foundry layer numbers for active/resistor/pin detection (standard CMOS/BiCMOS conventions)
_ACTIVE_CELL_RE = re.compile(r"^(nmos|pmos|nch|pch|mos_|fet_|bjt_|hbt_|diode_)", re.IGNORECASE)
_RESISTOR_CELL_RE = re.compile(r"^(res_|rppoly|rpoly|rnpoly|rmetal|rhigh|rhrpo|resistor)", re.IGNORECASE)
_BYPASS_CELL_RE = re.compile(r"(decouple|decap|bypass)", re.IGNORECASE)
_RF_MOM_CELL_RE = re.compile(r"(^mom_|crtmom|momcap)", re.IGNORECASE)

# Standard foundry pin (layer, datatype) -> conductor name hints (also augmented dynamically from .proc)
_STD_PIN_LDT_TO_METAL_HINT = {
    (126, 0): "ap",
    (131, 0): "metal1",
    (132, 0): "metal2",
    (133, 0): "metal3",
    (134, 0): "metal4",
    (135, 0): "metal5",
    (136, 0): "metal6",
    (137, 0): "metal7",
    (138, 0): "metal8",
    (139, 0): "metal9",
    (140, 0): "metal10",
}


@dataclass
class PortCheckItem:
    name: str
    xy_um: Tuple[float, float]
    layer_name: str
    gds_ldt: Tuple[int, int]
    status: str  # "OK" | "FLOATING" | "MISSING_METAL" | "UNMAPPED_LAYER"
    has_metal_at_port: bool
    n_connecting_vias: int
    connected_vias: List[str] = field(default_factory=list)
    missing_vias: List[str] = field(default_factory=list)
    overlapping_adjacent_metals: List[str] = field(default_factory=list)
    recommendation: str = ""
    sidewall_warning: str = ""


@dataclass
class PrecheckReport:
    gds_path: str
    proc_path: str
    top_cell: str
    elapsed_s: float
    status: str  # "PASS" | "WARN" | "BLOCKER"
    n_cells: int
    max_depth: int
    n_polygons_expanded: int
    bbox_um: Optional[Tuple[float, float, float, float]]
    # Category 1: Dummy fill & seal ring
    dummy_fill: Dict[str, Any]
    seal_ring: Dict[str, Any]
    # Category 2: Active devices & high-R resistors
    active_devices: Dict[str, Any]
    poly_resistors: Dict[str, Any]
    # Category 3: Layout scale / MOM / via / slot diagnostics
    layout_highlights: Dict[str, Any]
    # Category 4: 3D port connectivity
    ports_checked: List[PortCheckItem]
    floating_ports: List[PortCheckItem]
    # Aggregated messages
    blockers: List[str]
    warnings: List[str]
    recommendations: List[str]
    cleaned_gds_path: Optional[str] = None
    layer_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gds_path": self.gds_path,
            "proc_path": self.proc_path,
            "top_cell": self.top_cell,
            "elapsed_s": round(self.elapsed_s, 3),
            "status": self.status,
            "n_cells": self.n_cells,
            "max_depth": self.max_depth,
            "n_polygons_expanded": self.n_polygons_expanded,
            "bbox_um": self.bbox_um,
            "dummy_fill": self.dummy_fill,
            "seal_ring": self.seal_ring,
            "active_devices": self.active_devices,
            "poly_resistors": self.poly_resistors,
            "layout_highlights": self.layout_highlights,
            "n_ports_checked": len(self.ports_checked),
            "n_floating_ports": len(self.floating_ports),
            "ports_checked": [
                {
                    "name": p.name, "xy_um": p.xy_um, "layer_name": p.layer_name,
                    "gds_ldt": list(p.gds_ldt), "status": p.status,
                    "has_metal_at_port": p.has_metal_at_port,
                    "n_connecting_vias": p.n_connecting_vias,
                    "connected_vias": p.connected_vias,
                    "missing_vias": p.missing_vias,
                    "overlapping_adjacent_metals": p.overlapping_adjacent_metals,
                    "recommendation": p.recommendation,
                    "sidewall_warning": p.sidewall_warning,
                }
                for p in self.ports_checked
            ],
            "blockers": self.blockers,
            "warnings": self.warnings,
            "recommendations": self.recommendations,
            "cleaned_gds_path": self.cleaned_gds_path,
            "layer_summary": self.layer_summary,
        }

    def summary_text(self) -> str:
        lines = [
            f"=== OpenPEEC v0.7.5 Layout Precheck Report [{self.status}] ({self.elapsed_s:.3f} s) ===",
            f"  GDS      : {self.gds_path} (top={self.top_cell}, cells={self.n_cells}, depth={self.max_depth}, polys={self.n_polygons_expanded:,})",
            f"  Process  : {self.proc_path}",
            f"  [1] Dummy Fill   : {self.dummy_fill['n_polygons']:,} polys across {self.dummy_fill['n_unique_cells']} cells ({self.dummy_fill['n_instances']:,} refs) | dummy_datatypes={self.dummy_fill['dummy_datatypes'][:6]}",
            f"  [2] Seal Ring/CDU: {self.seal_ring['n_polygons']:,} polys across {self.seal_ring['n_unique_cells']} cells ({self.seal_ring['n_instances']:,} refs)",
            f"  [3] Active (MOS) : {self.active_devices['n_instances']} insts ({self.active_devices['n_polygons']:,} polys) | cells={self.active_devices['cells']}",
            f"  [4] Poly Resistor: {self.poly_resistors['n_instances']} insts ({self.poly_resistors['n_polygons']:,} polys) | cells={self.poly_resistors['cells']}",
            f"  [5] 3D Ports/Pins: checked={len(self.ports_checked)}, OK={sum(1 for p in self.ports_checked if p.status == 'OK')}, FLOATING={len(self.floating_ports)}",
            f"  [6] .proc Layers : metals={len(self.layer_summary.get('matched_conductors', {}))}, via_layers={len(self.layer_summary.get('matched_vias', {}))}, raw_vias={self.layer_summary.get('raw_via_count', 0):,}",
        ]
        if self.floating_ports:
            for fp in self.floating_ports:
                lines.append(
                    f"      ! FLOATING [{fp.name}] @ ({fp.xy_um[0]:.2f}, {fp.xy_um[1]:.2f}) um on {fp.layer_name} "
                    f"(vias=0, missing={fp.missing_vias}) -> {fp.recommendation}"
                )
        if self.blockers:
            lines.append("  BLOCKERS:")
            for b in self.blockers:
                lines.append(f"    [X] {b}")
        if self.warnings:
            lines.append("  WARNINGS:")
            for w in self.warnings:
                lines.append(f"    [!] {w}")
        if self.recommendations:
            lines.append("  RECOMMENDATIONS:")
            for r in self.recommendations:
                lines.append(f"    -> {r}")
        if self.cleaned_gds_path:
            lines.append(f"  Cleaned GDS written: {self.cleaned_gds_path}")
        return "\n".join(lines)


def _pick_top_cell_fast(lib: gdstk.Library, cell_name: Optional[str] = None) -> gdstk.Cell:
    if cell_name:
        for c in lib.cells:
            if c.name == cell_name:
                return c
    tops = lib.top_level()
    if not tops:
        return lib.cells[0]
    memo: Dict[str, int] = {}

    def _cnt(c: gdstk.Cell, st: Set[str]) -> int:
        if c.name in memo:
            return memo[c.name]
        if c.name in st:
            return 0
        st.add(c.name)
        tot = len(c.polygons)
        for r in c.references:
            if r.cell is None:
                continue
            rep = max(1, int(r.repetition.size)) if (r.repetition and r.repetition.size > 1) else 1
            tot += _cnt(r.cell, st) * rep
        st.remove(c.name)
        memo[c.name] = tot
        return tot

    return max(tops, key=lambda c: (_cnt(c, set()), len(c.references), len(c.polygons)))


def filter_gds_clutter(
    gds_path: str,
    out_gds_path: str,
    *,
    strip_dummy: bool = True,
    strip_sealring: bool = True,
    strip_active: bool = False,
    strip_resistors: bool = False,
    strip_cell_names: Optional[Set[str]] = None,
    dummy_datatypes: Optional[Set[Tuple[int, int]]] = None,
    cell_name: Optional[str] = None,
    gds_lib: Optional[gdstk.Library] = None,
) -> Dict[str, Any]:
    """
    One-click non-destructive GDSII clutter stripper (Dummy Fill, Seal Ring, optional Active/Resistors).
    Writes a clean hierarchical GDS to `out_gds_path` without modifying `gds_path`.
    """
    t0 = time.perf_counter()
    lib = gds_lib if gds_lib is not None else gdstk.read_gds(gds_path)
    top = _pick_top_cell_fast(lib, cell_name)
    explicit_strip = set(strip_cell_names or ())
    dummy_ldts = set(dummy_datatypes or ())

    removed_refs = 0
    removed_polys = 0
    out_lib = gdstk.Library(unit=lib.unit, precision=lib.precision)
    copied: Dict[str, gdstk.Cell] = {}

    def _should_drop_cell(cname: str) -> bool:
        if cname in explicit_strip:
            return True
        if strip_dummy and _DUMMY_CELL_RE.match(cname):
            return True
        if strip_sealring and _SEALRING_CELL_RE.match(cname):
            return True
        if strip_active and _ACTIVE_CELL_RE.match(cname):
            return True
        if strip_resistors and _RESISTOR_CELL_RE.match(cname):
            return True
        return False

    def _clone(c: gdstk.Cell) -> gdstk.Cell:
        nonlocal removed_refs, removed_polys
        if c.name in copied:
            return copied[c.name]
        nc = out_lib.new_cell(c.name)
        copied[c.name] = nc
        for p in c.polygons:
            if strip_dummy and (int(p.layer), int(p.datatype)) in dummy_ldts:
                removed_polys += 1
                continue
            nc.add(p.copy())
        for pa in c.paths:
            nc.add(pa.copy())
        for lb in c.labels:
            nc.add(lb.copy())
        for rf in c.references:
            if rf.cell is None:
                continue
            if _should_drop_cell(rf.cell.name):
                rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
                removed_refs += rep
                continue
            ch = _clone(rf.cell)
            nrf = gdstk.Reference(
                ch, origin=rf.origin, rotation=rf.rotation,
                magnification=rf.magnification, x_reflection=rf.x_reflection,
            )
            if rf.repetition is not None and rf.repetition.size > 1:
                nrf.repetition = rf.repetition
            nc.add(nrf)
        return nc

    _clone(top)
    os.makedirs(os.path.dirname(os.path.abspath(out_gds_path)), exist_ok=True)
    out_lib.write_gds(out_gds_path)
    return {
        "out_gds_path": os.path.abspath(out_gds_path),
        "n_cells_out": len(out_lib.cells),
        "removed_refs": removed_refs,
        "removed_polys": removed_polys,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def precheck(
    gds_path: str,
    proc: Any,
    ports: Optional[Sequence[Any]] = None,
    *,
    cell_name: Optional[str] = None,
    pdk_name: Optional[str] = None,
    def_files: Optional[List[str]] = None,
    out_clean_gds: Optional[str] = None,
    strip_dummy: bool = True,
    strip_sealring: bool = True,
    strip_active: bool = False,
    strip_resistors: bool = False,
    verbose: bool = False,
    gds_lib: Optional[gdstk.Library] = None,
) -> PrecheckReport:
    """
    Fast (< 2-3 s on 44 MB full-chip GDS) pre-simulation tape-out layout health check.

    Parameters
    ----------
    gds_path : str
        Path to GDSII file.
    proc : str or ParsedProcess
        Path to plain-text `.proc` stackup file or pre-loaded `ParsedProcess`.
    ports : sequence, optional
        Optional port specifications: either port strings (`"P1=RFIN:RFIN_GN"`) or
        explicit tuples `(name, x_um, y_um, layer_name_or_ldt)`.
        Even if omitted, automatically checks all GDS pin rectangles (`*.pin`) and text labels!
    out_clean_gds : str, optional
        If provided, writes a one-click cleaned GDS with Dummy Fill / Seal Ring (and optional
        active/resistors) stripped.
    """
    t0 = time.perf_counter()
    if isinstance(proc, str):
        pdk_lbl = pdk_name or os.path.splitext(os.path.basename(proc))[0]
        pp = load_process(pdk_lbl, proc, def_files=def_files or [])
        proc_path = proc
    else:
        pp = proc
        proc_path = getattr(pp, "proc_path", "<ParsedProcess>")

    lib = gds_lib if gds_lib is not None else gdstk.read_gds(gds_path)
    # P1-27: Convert GDS coordinates to micrometers according to lib.unit (supports nm-unit GDS!)
    unit_to_um = float(lib.unit) / 1e-6
    top = _pick_top_cell_fast(lib, cell_name)
    cell_by_name = {c.name: c for c in lib.cells}

    # Build .proc layer maps
    cond_ldt_to_name: Dict[Tuple[int, int], str] = {}
    cond_layer_nums: Set[int] = set()
    metal_names: Set[str] = set()
    for c in pp.conductors.values():
        cond_ldt_to_name[(int(c.gds_layer), int(c.gds_datatype))] = c.name
        cond_layer_nums.add(int(c.gds_layer))
        if getattr(c, "is_metal_like", True):
            metal_names.add(c.name)

    via_ldt_to_specs: Dict[Tuple[int, int], List[Any]] = defaultdict(list)
    vias_by_metal: Dict[str, List[Any]] = defaultdict(list)
    for v in pp.vias.values():
        via_ldt_to_specs[(int(v.gds_layer), int(v.gds_datatype))].append(v)
        vias_by_metal[v.from_layer].append(v)
        vias_by_metal[v.to_layer].append(v)

    # Map pin layers dynamically from .proc metal layers + standard foundry pin map
    pin_ldt_to_metal: Dict[Tuple[int, int], str] = {}
    for ldt, mhint in _STD_PIN_LDT_TO_METAL_HINT.items():
        if mhint in pp.conductors:
            pin_ldt_to_metal[ldt] = mhint
    # Also support (m.gds_layer + 100, 0) convention dynamically
    for c in pp.conductors.values():
        if getattr(c, "is_metal_like", True) and 10 <= c.gds_layer <= 90:
            pin_ldt_to_metal.setdefault((int(c.gds_layer) + 100, 0), c.name)

    # ------------------------------------------------------------------------
    # Stage 1: Memoized recursive tree statistics (O(n_cells), < 30 ms!)
    # ------------------------------------------------------------------------
    poly_cnt_memo: Dict[str, int] = {}
    depth_memo: Dict[str, int] = {}
    cell_ldt_memo: Dict[str, Counter] = {}
    inst_counts: Counter = Counter()

    def _direct_ldts(c: gdstk.Cell) -> Counter:
        if c.name not in cell_ldt_memo:
            cell_ldt_memo[c.name] = Counter((int(p.layer), int(p.datatype)) for p in c.polygons)
        return cell_ldt_memo[c.name]

    def _tree_stats(c: gdstk.Cell, st: Set[str]) -> Tuple[int, int]:
        if c.name in poly_cnt_memo:
            return poly_cnt_memo[c.name], depth_memo[c.name]
        if c.name in st:
            return 0, 0
        st.add(c.name)
        np_tot = len(c.polygons)
        md = 0
        for r in c.references:
            if r.cell is None:
                continue
            rep = max(1, int(r.repetition.size)) if (r.repetition and r.repetition.size > 1) else 1
            cp, cd = _tree_stats(r.cell, st)
            np_tot += cp * rep
            if cd + 1 > md:
                md = cd + 1
        st.remove(c.name)
        poly_cnt_memo[c.name] = np_tot
        depth_memo[c.name] = md
        return np_tot, md

    n_polys_expanded, max_depth = _tree_stats(top, set())
    top_bb = top.bounding_box()
    bbox_um = (
        (round(float(top_bb[0][0]) * unit_to_um, 3), round(float(top_bb[0][1]) * unit_to_um, 3),
         round(float(top_bb[1][0]) * unit_to_um, 3), round(float(top_bb[1][1]) * unit_to_um, 3))
        if top_bb is not None else None
    )

    # Categorize cells cleanly by top-down traversal (stopping at categorized boundaries so we don't double count!)
    dummy_cells: Counter = Counter()
    dummy_polys_total = 0
    dummy_dts_seen: Counter = Counter()

    sr_cells: Counter = Counter()
    sr_polys_total = 0

    active_cells: Counter = Counter()
    active_polys_total = 0
    active_bboxes: List[Dict[str, Any]] = []

    res_cells: Counter = Counter()
    res_polys_total = 0
    res_bboxes: List[Dict[str, Any]] = []

    bypass_cap_insts = 0
    rf_mom_cells: Counter = Counter()
    dc_pad_insts = 0

    # Fast subtree layer summary (which cells contain OD+PO+CO or RPO/RH+PO)
    subtree_flags_memo: Dict[str, Tuple[bool, bool]] = {}

    def _subtree_active_res_flags(c: gdstk.Cell, st: Set[str]) -> Tuple[bool, bool]:
        """Return (has_od_po_co, has_rpo_rh_po) inside cell c (excluding dummy cells)."""
        if c.name in subtree_flags_memo:
            return subtree_flags_memo[c.name]
        if c.name in st or _DUMMY_CELL_RE.match(c.name) or _SEALRING_CELL_RE.match(c.name):
            return (False, False)
        st.add(c.name)
        ldts = _direct_ldts(c)
        has_od = (6, 0) in ldts
        has_po = (17, 0) in ldts
        has_co = (30, 0) in ldts
        has_rpo = ((25, 0) in ldts) or ((115, 0) in ldts) or ((29, 0) in ldts)
        is_act = (has_od and has_po and has_co) or bool(_ACTIVE_CELL_RE.match(c.name))
        is_res = (has_po and has_rpo) or bool(_RESISTOR_CELL_RE.match(c.name))
        if not (is_act and is_res):
            for rf in c.references:
                if rf.cell is None:
                    continue
                ca, cr = _subtree_active_res_flags(rf.cell, st)
                is_act = is_act or ca
                is_res = is_res or cr
        st.remove(c.name)
        subtree_flags_memo[c.name] = (is_act, is_res)
        return (is_act, is_res)

    # Identify known dummy datatypes across the library
    def _is_dummy_ldt(l: int, dt: int) -> bool:
        if (l, dt) in cond_ldt_to_name or (l, dt) in via_ldt_to_specs:
            return False
        if l in cond_layer_nums and dt in (1, 7, 41, 61):
            return True
        if (l, dt) in ((6, 1), (17, 1)):
            return True
        return False

    # Collect dummy datatypes across all reachable cells (fast: once per unique cell)
    visited_unique: Set[str] = set()

    def _scan_dummy_dts(c: gdstk.Cell) -> None:
        if c.name in visited_unique:
            return
        visited_unique.add(c.name)
        # Skip huge pad/bypass leaf cells (>20k polys) during dummy-datatype scan (they are drawing layers)
        if not (_PAD_CELL_RE.match(c.name) or (_BYPASS_CELL_RE.search(c.name) and len(c.references) == 0)) and len(c.polygons) <= 50000:
            for (l, dt), cnt in _direct_ldts(c).items():
                if _is_dummy_ldt(l, dt):
                    dummy_dts_seen[(l, dt)] += cnt
        for r in c.references:
            if r.cell is not None:
                _scan_dummy_dts(r.cell)
        return
        for (l, dt), cnt in _direct_ldts(c).items():
            if _is_dummy_ldt(l, dt):
                dummy_dts_seen[(l, dt)] += cnt
        for r in c.references:
            if r.cell is not None:
                _scan_dummy_dts(r.cell)

    _scan_dummy_dts(top)

    # Top-down classification walk (stops at atomic dummy, sealring, active device, resistor, bypass, dcpad!)
    def _walk_classify(c: gdstk.Cell, mat: np.ndarray, mult: int, st: Set[str]) -> None:
        nonlocal dummy_polys_total, sr_polys_total, active_polys_total, res_polys_total
        nonlocal bypass_cap_insts, dc_pad_insts
        if c.name in st:
            return
        st.add(c.name)

        # Count direct dummy-datatype polygons in non-dummy cells (skip huge >20k via-pad leaves)
        if len(c.polygons) <= 20000:
            for (l, dt), cnt in _direct_ldts(c).items():
                if _is_dummy_ldt(l, dt):
                    dummy_polys_total += cnt * mult

        for rf in c.references:
            if rf.cell is None:
                continue
            rc = rf.cell
            rn = rc.name
            rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
            tot_m = mult * rep
            inst_counts[rn] += tot_m

            if _DUMMY_CELL_RE.match(rn):
                dummy_cells[rn] += tot_m
                dummy_polys_total += poly_cnt_memo.get(rn, len(rc.polygons)) * tot_m
                continue
            if _SEALRING_CELL_RE.match(rn):
                sr_cells[rn] += tot_m
                sr_polys_total += poly_cnt_memo.get(rn, len(rc.polygons)) * tot_m
                continue
            if _PAD_CELL_RE.match(rn) and "dcpad" in rn.lower() and "rf" not in rn.lower():
                dc_pad_insts += tot_m
                continue
            if _BYPASS_CELL_RE.search(rn) and len(rc.references) == 0 and poly_cnt_memo.get(rn, 0) >= 100:
                bypass_cap_insts += tot_m
                continue
            if _RF_MOM_CELL_RE.search(rn) and poly_cnt_memo.get(rn, 0) >= 50:
                rf_mom_cells[rn] += tot_m
                continue

            # Detect compact active device cells (e.g. NMOS_M1_M7_48UM_LNA*) or resistor cells (res_15k, res_20)
            rc_bb = rc.bounding_box()
            is_compact = (
                rc_bb is not None
                and max(float(rc_bb[1][0] - rc_bb[0][0]), float(rc_bb[1][1] - rc_bb[0][1])) * unit_to_um <= 120.0
            )
            if is_compact:
                c_act, c_res = _subtree_active_res_flags(rc, set())
                if _RESISTOR_CELL_RE.match(rn) or (c_res and not _ACTIVE_CELL_RE.match(rn) and not c_act):
                    res_cells[rn] += tot_m
                    res_polys_total += poly_cnt_memo.get(rn, len(rc.polygons)) * tot_m
                    if len(res_bboxes) < 32 and rc_bb is not None:
                        sub_refs = ([rf.copy()] + rf.copy().apply_repetition()) if rep > 1 else [rf]
                        for sr in sub_refs[:8]:
                            ms = mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um)
                            pts = np.array([
                                [rc_bb[0][0], rc_bb[0][1]], [rc_bb[1][0], rc_bb[0][1]],
                                [rc_bb[1][0], rc_bb[1][1]], [rc_bb[0][0], rc_bb[1][1]],
                            ], dtype=np.float64) * unit_to_um
                            gp = pts @ ms[:2, :2].T + ms[:2, 2]
                            res_bboxes.append({
                                "cell": rn,
                                "bbox_um": [round(float(gp[:, 0].min()), 2), round(float(gp[:, 1].min()), 2),
                                            round(float(gp[:, 0].max()), 2), round(float(gp[:, 1].max()), 2)],
                            })
                    continue
                if _ACTIVE_CELL_RE.match(rn) or (c_act and len(rc.references) <= 400 and poly_cnt_memo.get(rn, 0) < 20000):
                    active_cells[rn] += tot_m
                    active_polys_total += poly_cnt_memo.get(rn, len(rc.polygons)) * tot_m
                    if len(active_bboxes) < 32 and rc_bb is not None:
                        sub_refs = ([rf.copy()] + rf.copy().apply_repetition()) if rep > 1 else [rf]
                        for sr in sub_refs[:8]:
                            ms = mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um)
                            pts = np.array([
                                [rc_bb[0][0], rc_bb[0][1]], [rc_bb[1][0], rc_bb[0][1]],
                                [rc_bb[1][0], rc_bb[1][1]], [rc_bb[0][0], rc_bb[1][1]],
                            ], dtype=np.float64) * unit_to_um
                            gp = pts @ ms[:2, :2].T + ms[:2, 2]
                            active_bboxes.append({
                                "cell": rn,
                                "bbox_um": [round(float(gp[:, 0].min()), 2), round(float(gp[:, 1].min()), 2),
                                            round(float(gp[:, 0].max()), 2), round(float(gp[:, 1].max()), 2)],
                            })
                    continue

            # Recurse into structural wrapper cells
            if rep == 1:
                _walk_classify(rc, mat @ _ref_affine_matrix(rf, unit_to_um=unit_to_um), tot_m, st)
            else:
                # For repeated wrappers (like bypasscell_m8_apm9 AREFs), traverse once with multiplicity
                _walk_classify(rc, mat @ _ref_affine_matrix(rf, unit_to_um=unit_to_um), tot_m, st)

        st.remove(c.name)

    _walk_classify(top, np.eye(3, dtype=np.float64), 1, set())

    # ------------------------------------------------------------------------
    # Stage 2: Collect Ports / Pins & Run Fast Localized 3D Connectivity Check
    # ------------------------------------------------------------------------
    # Gather GDS text labels and *.pin rectangles from structural cells (skipping dummy/sr/bypass/dcpad!)
    discovered_ports: List[Tuple[str, float, float, str, Tuple[int, int]]] = []
    label_map: Dict[str, Tuple[float, float, str, Tuple[int, int]]] = {}
    pin_rects_by_metal: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    pin_counter: Counter = Counter()

    def _collect_ports_walk(c: gdstk.Cell, mat: np.ndarray, st: Set[str]) -> None:
        if c.name in st:
            return
        if (_DUMMY_CELL_RE.match(c.name) or _SEALRING_CELL_RE.match(c.name) or
            _ACTIVE_CELL_RE.match(c.name) or _RESISTOR_CELL_RE.match(c.name) or
            (_PAD_CELL_RE.match(c.name) and "dcpad" in c.name.lower() and "rf" not in c.name.lower()) or
            (_BYPASS_CELL_RE.search(c.name) and len(c.references) == 0)):
            return
        st.add(c.name)
        for lb in c.labels:
            txt = (lb.text or "").strip()
            if not txt or txt.startswith("&") or "PDK_" in txt:
                continue
            ld = (int(lb.layer), int(lb.texttype))
            mname = cond_ldt_to_name.get(ld) or pin_ldt_to_metal.get(ld)
            if mname is not None:
                gp = mat[:2, :2] @ np.array([float(lb.origin[0]) * unit_to_um, float(lb.origin[1]) * unit_to_um]) + mat[:2, 2]
                label_map[txt] = (float(gp[0]), float(gp[1]), mname, ld)
        for p in c.polygons:
            ld = (int(p.layer), int(p.datatype))
            mname = pin_ldt_to_metal.get(ld)
            if mname is not None:
                pts = np.asarray(p.points, dtype=np.float64) * unit_to_um
                gpts = pts @ mat[:2, :2].T + mat[:2, 2]
                bx0, by0 = float(gpts[:, 0].min()), float(gpts[:, 1].min())
                bx1, by1 = float(gpts[:, 0].max()), float(gpts[:, 1].max())
                cx = 0.5 * (bx0 + bx1)
                cy = 0.5 * (by0 + by1)
                pin_rects_by_metal[mname].append((bx0, by0, bx1, by1))
                pin_counter[mname] += 1
                discovered_ports.append((f"{mname.upper()}_PIN_{pin_counter[mname]}", cx, cy, mname, ld))
        for rf in c.references:
            if rf.cell is None:
                continue
            rn = rf.cell.name
            if (_DUMMY_CELL_RE.match(rn) or _SEALRING_CELL_RE.match(rn) or
                _ACTIVE_CELL_RE.match(rn) or _RESISTOR_CELL_RE.match(rn) or
                (_PAD_CELL_RE.match(rn) and "dcpad" in rn.lower() and "rf" not in rn.lower()) or
                (_BYPASS_CELL_RE.search(rn) and len(rf.cell.references) == 0)):
                continue
            rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
            if rep <= 8:
                sub_refs = ([rf.copy()] + rf.copy().apply_repetition()) if rep > 1 else [rf]
                for sr in sub_refs:
                    _collect_ports_walk(rf.cell, mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um), st)
        st.remove(c.name)

    _collect_ports_walk(top, np.eye(3, dtype=np.float64), set())

    # Resolve user-provided ports (if any), else use discovered labels + pin rectangles
    ports_to_check: List[Tuple[str, float, float, str, Tuple[int, int]]] = []
    missing_requested_pins: List[str] = []
    if ports:
        for item in ports:
            if isinstance(item, (tuple, list)) and len(item) >= 4:
                pname, px, py, lay = item[0], float(item[1]), float(item[2]), item[3]
                if isinstance(lay, tuple):
                    mname = cond_ldt_to_name.get(lay) or pin_ldt_to_metal.get(lay) or f"L{lay[0]}T{lay[1]}"
                    ld = lay
                else:
                    mname = str(lay)
                    c_obj = pp.conductors.get(mname)
                    ld = (int(c_obj.gds_layer), int(c_obj.gds_datatype)) if c_obj else (-1, -1)
                ports_to_check.append((str(pname), px, py, mname, ld))
            elif isinstance(item, str):
                # Parse port spec like "P1=RFIN:RFIN_GN,RFIN_GS"
                rhs = item.split("=", 1)[1] if "=" in item else item
                for tok in re.split(r"[:,]", rhs):
                    t = tok.strip()
                    if not t:
                        continue
                    if t in label_map:
                        gx, gy, mn, ld = label_map[t]
                        ports_to_check.append((t, gx, gy, mn, ld))
                    elif t not in missing_requested_pins:
                        missing_requested_pins.append(t)
    else:
        # Use GDS labels if present, plus any pin rectangles not already covered by a label
        used_xy = []
        for ltxt, (gx, gy, mn, ld) in label_map.items():
            ports_to_check.append((ltxt, gx, gy, mn, ld))
            used_xy.append((gx, gy, mn))
        for pname, gx, gy, mn, ld in discovered_ports:
            if any(abs(gx - ux) < 5.0 and abs(gy - uy) < 5.0 and mn == um for ux, uy, um in used_xy):
                continue
            ports_to_check.append((pname, gx, gy, mn, ld))

    # Localized polygon extraction around port coordinates (skips dummy/sealring/bypass/dcpad -> < 0.1 s!)
    ports_checked: List[PortCheckItem] = []
    floating_ports: List[PortCheckItem] = []

    if ports_to_check:
        # Expand query boxes around every port (+/- 95 um captures full bondpad & adjacent metal/via neighborhood!)
        q_rad = 95.0
        q_boxes_list = [(px - q_rad, py - q_rad, px + q_rad, py + q_rad) for _, px, py, _, _ in ports_to_check]
        ux0 = min(b[0] for b in q_boxes_list)
        uy0 = min(b[1] for b in q_boxes_list)
        ux1 = max(b[2] for b in q_boxes_list)
        uy1 = max(b[3] for b in q_boxes_list)

        local_metal_polys: Dict[str, List[gdstk.Polygon]] = defaultdict(list)
        local_via_polys: Dict[str, List[gdstk.Polygon]] = defaultdict(list)

        def _bbox_hits_any_port(bb_g: Tuple[float, float, float, float]) -> bool:
            bx0, by0, bx1, by1 = bb_g
            if bx1 < ux0 or bx0 > ux1 or by1 < uy0 or by0 > uy1:
                return False
            for qx0, qy0, qx1, qy1 in q_boxes_list:
                if bx0 <= qx1 and bx1 >= qx0 and by0 <= qy1 and by1 >= qy0:
                    return True
            return False

        def _collect_local_geom(c: gdstk.Cell, mat: np.ndarray, st: Set[str]) -> None:
            if c.name in st:
                return
            rn = c.name
            if (_DUMMY_CELL_RE.match(rn) or _SEALRING_CELL_RE.match(rn) or
                (_PAD_CELL_RE.match(rn) and "dcpad" in rn.lower() and "rf" not in rn.lower()) or
                (_BYPASS_CELL_RE.search(rn) and len(c.references) == 0) or
                _RF_MOM_CELL_RE.search(rn)):
                return
            cbb = c.bounding_box()
            if cbb is not None:
                cpts = np.array([
                    [cbb[0][0], cbb[0][1]], [cbb[1][0], cbb[0][1]],
                    [cbb[1][0], cbb[1][1]], [cbb[0][0], cbb[1][1]],
                ], dtype=np.float64) * unit_to_um
                cg = cpts @ mat[:2, :2].T + mat[:2, 2]
                if not _bbox_hits_any_port((float(cg[:, 0].min()), float(cg[:, 1].min()),
                                            float(cg[:, 0].max()), float(cg[:, 1].max()))):
                    return
            st.add(rn)
            is_id = bool(np.allclose(mat, np.eye(3)) and abs(unit_to_um - 1.0) <= 1e-9)
            # Fast path for dense raw via-array subcells (e.g. M*_M*_CDNS_* with hundreds/thousands of vias):
            # record the cell's transformed bounding box once per via layer instead of iterating 128k tiny rects!
            if len(c.polygons) > 32 and len(c.references) == 0:
                ld_sample = _direct_ldts(c)
                via_only_ldts = [ld for ld in ld_sample if ld in via_ldt_to_specs]
                cond_only_ldts = [ld for ld in ld_sample if ld in cond_ldt_to_name]
                if via_only_ldts and cbb is not None:
                    cpts2 = np.array([[cbb[0][0], cbb[0][1]], [cbb[1][0], cbb[0][1]],
                                      [cbb[1][0], cbb[1][1]], [cbb[0][0], cbb[1][1]]], dtype=np.float64) * unit_to_um
                    cg2 = cpts2 @ mat[:2, :2].T + mat[:2, 2]
                    vr_box = gdstk.rectangle((float(cg2[:, 0].min()), float(cg2[:, 1].min())),
                                             (float(cg2[:, 0].max()), float(cg2[:, 1].max())))
                    for ld_v in via_only_ldts:
                        for vs in via_ldt_to_specs[ld_v]:
                            local_via_polys[vs.name].append(vr_box)
                    if not cond_only_ldts or sum(ld_sample[ld] for ld in cond_only_ldts) <= 8:
                        for p in c.polygons:
                            ld = (int(p.layer), int(p.datatype))
                            mn = cond_ldt_to_name.get(ld)
                            if mn is not None:
                                gp = p if is_id else gdstk.Polygon((np.asarray(p.points, dtype=np.float64) * unit_to_um) @ mat[:2, :2].T + mat[:2, 2], layer=p.layer, datatype=p.datatype)
                                local_metal_polys[mn].append(gp)
                        st.remove(rn)
                        return
            for p in c.polygons:
                ld = (int(p.layer), int(p.datatype))
                mname = cond_ldt_to_name.get(ld)
                vlist = via_ldt_to_specs.get(ld)
                if mname is None and not vlist:
                    continue
                pbb = p.bounding_box()
                if pbb is None:
                    continue
                if is_id:
                    gbb = (float(pbb[0][0]), float(pbb[0][1]), float(pbb[1][0]), float(pbb[1][1]))
                    gp = p
                else:
                    pts = np.asarray(p.points, dtype=np.float64) * unit_to_um
                    gpts = pts @ mat[:2, :2].T + mat[:2, 2]
                    gbb = (float(gpts[:, 0].min()), float(gpts[:, 1].min()),
                           float(gpts[:, 0].max()), float(gpts[:, 1].max()))
                    gp = gdstk.Polygon(gpts, layer=p.layer, datatype=p.datatype)
                if not _bbox_hits_any_port(gbb):
                    continue
                if mname is not None:
                    local_metal_polys[mname].append(gp)
                if vlist:
                    for vs in vlist:
                        local_via_polys[vs.name].append(gp)
            for rf in c.references:
                if rf.cell is None:
                    continue
                rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
                sub_refs = ([rf.copy()] + rf.copy().apply_repetition()) if rep > 1 else [rf]
                for sr in sub_refs:
                    _collect_local_geom(rf.cell, mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um), st)
            st.remove(rn)

        _collect_local_geom(top, np.eye(3, dtype=np.float64), set())

        # Merge local metal polygons per layer (only tiny neighborhood polys, super fast!)
        merged_local_metals: Dict[str, List[gdstk.Polygon]] = {}
        for mn, plist in local_metal_polys.items():
            # Skip merging if huge raw polygon list; bbox pre-filter already keeps it small
            merged_local_metals[mn] = gdstk.boolean(plist, [], "or", precision=1e-4)

        # Precompute via bounding boxes per via layer for O(1) intersection checks
        via_bbs_by_name: Dict[str, np.ndarray] = {}
        for vn, vlist in local_via_polys.items():
            bbs = []
            for vp in vlist:
                vbb = vp.bounding_box()
                if vbb is not None:
                    bbs.append((float(vbb[0][0]), float(vbb[0][1]), float(vbb[1][0]), float(vbb[1][1])))
            if bbs:
                via_bbs_by_name[vn] = np.asarray(bbs, dtype=np.float64)

        # Pre-resolve each port's local metal island so we can distinguish legal inter-layer
        # parallel-plate / MIM capacitors (two distinct ported plates overlapping capacitively in XY
        # with no DC via between them) from genuinely broken floating pads!
        resolved_port_islands: List[Optional[Tuple[gdstk.Polygon, Tuple[float, float, float, float]]]] = []
        for pname, px, py, mname, ld in ports_to_check:
            if mname not in pp.conductors:
                resolved_port_islands.append(None)
                continue
            m_polys = merged_local_metals.get(mname, [])
            hit_isl = None
            pt_arr = np.array([[px, py]], dtype=np.float64)
            for mp in m_polys:
                mbb = mp.bounding_box()
                if mbb is None:
                    continue
                if mbb[0][0] - 0.5 <= px <= mbb[1][0] + 0.5 and mbb[0][1] - 0.5 <= py <= mbb[1][1] + 0.5:
                    if bool(gdstk.inside(pt_arr, [mp])[0]):
                        hit_isl = mp
                        break
                    if hit_isl is None:
                        hit_isl = mp
            if hit_isl is None:
                resolved_port_islands.append(None)
            else:
                ibb0 = hit_isl.bounding_box()
                resolved_port_islands.append((
                    hit_isl,
                    (float(ibb0[0][0]), float(ibb0[0][1]), float(ibb0[1][0]), float(ibb0[1][1])),
                ))

        # Audit each port's 3D connectivity!
        for p_idx, (pname, px, py, mname, ld) in enumerate(ports_to_check):
            if mname not in pp.conductors:
                item = PortCheckItem(
                    name=pname, xy_um=(round(px, 3), round(py, 3)), layer_name=mname, gds_ldt=ld,
                    status="UNMAPPED_LAYER", has_metal_at_port=False, n_connecting_vias=0,
                    recommendation=f"Layer {mname} ({ld}) is not defined in .proc.",
                )
                ports_checked.append(item)
                floating_ports.append(item)
                continue

            isl_rec = resolved_port_islands[p_idx]
            if isl_rec is None:
                item = PortCheckItem(
                    name=pname, xy_um=(round(px, 3), round(py, 3)), layer_name=mname, gds_ldt=ld,
                    status="MISSING_METAL", has_metal_at_port=False, n_connecting_vias=0,
                    recommendation=f"No {mname} metal polygon found at ({px:.2f}, {py:.2f}) um!",
                )
                ports_checked.append(item)
                floating_ports.append(item)
                continue

            hit_island, (ix0, iy0, ix1, iy1) = isl_rec
            # Check all .proc vias connecting `mname` to adjacent layers!
            island_area = abs(float(hit_island.area()))
            island_span = max(ix1 - ix0, iy1 - iy0)

            conn_vias: List[str] = []
            miss_vias: List[str] = []
            n_vias_hit = 0
            adj_metals_overlapping: List[str] = []

            for vs in vias_by_metal.get(mname, []):
                other_m = vs.to_layer if vs.from_layer == mname else vs.from_layer
                # Check if other_m overlaps this port point (px, py)
                other_polys = merged_local_metals.get(other_m, [])
                other_here = False
                for op in other_polys:
                    obb = op.bounding_box()
                    if obb is not None and obb[0][0] - 0.5 <= px <= obb[1][0] + 0.5 and obb[0][1] - 0.5 <= py <= obb[1][1] + 0.5:
                        other_here = True
                        break
                if other_here and other_m not in adj_metals_overlapping:
                    adj_metals_overlapping.append(other_m)

                vbbs = via_bbs_by_name.get(vs.name)
                if vbbs is None or len(vbbs) == 0:
                    miss_vias.append(f"{vs.name}(L{vs.gds_layer}T{vs.gds_datatype})")
                    continue
                mask = (vbbs[:, 0] <= ix1 + 0.1) & (vbbs[:, 2] >= ix0 - 0.1) & (vbbs[:, 1] <= iy1 + 0.1) & (vbbs[:, 3] >= iy0 - 0.1)
                n_hit = int(np.sum(mask))
                if n_hit > 0:
                    n_vias_hit += n_hit
                    conn_vias.append(f"{vs.name}({n_hit})")
                else:
                    miss_vias.append(f"{vs.name}(L{vs.gds_layer}T{vs.gds_datatype})")

            # Determine if this port sits on an isolated floating pad/island (0 connecting vias AND compact isolated metal!)
            # Note: a long continuous routing trace or inductor on M7/M8/M9 (span > 250 um or connected to circuit)
            # may legitimately have vias further away than 95 um, whereas an isolated bondpad on AP (span <= 200 um)
            # with 0 vias over an underlying metal9 pad is a definitive DC-open floating port!
            # Sidewall / narrow-line label warning (helps avoid edge-port vs centerline-label mismatch!)
            has_explicit_pin_rect = any(
                (bx0 - 0.5 <= px <= bx1 + 0.5 and by0 - 0.5 <= py <= by1 + 0.5)
                for bx0, by0, bx1, by1 in pin_rects_by_metal.get(mname, ())
            )
            sw_warn = ""
            if not has_explicit_pin_rect:
                iw = max(ix1 - ix0, 0.0)
                ih = max(iy1 - iy0, 0.0)
                w_short = min(iw, ih)
                l_long = max(iw, ih)
                aspect = l_long / max(w_short, 1e-6)
                if l_long >= 20.0 and (w_short <= 15.0 or aspect >= 3.0):
                    if iw >= ih:
                        d_end = min(abs(px - ix0), abs(ix1 - px))
                        d_side = min(abs(py - iy0), abs(iy1 - py))
                    else:
                        d_end = min(abs(py - iy0), abs(iy1 - py))
                        d_side = min(abs(px - ix0), abs(ix1 - px))
                    near_sidewall = (d_end > max(1.5, 0.35 * w_short)) and (d_side <= max(1.5, 0.55 * w_short))
                    if near_sidewall:
                        loc_tag = "长侧壁/线内居中"
                        sw_warn = (
                            f"Port '{pname}' ({mname}, {w_short:.1f}x{l_long:.1f} um, L/W={aspect:.1f}, "
                            f"d_end={d_end:.1f} um, d_side={d_side:.2f} um): "
                            f"{loc_tag}文本标签且无显式端口矩形 (pin rect)，在不同端口边界语义下可能存在差异（建议使用显式 pin 矩形或按需启用 --equipotential-ports）。"
                        )

            # Distinguish legal inter-layer parallel-plate / MIM capacitors (two distinct ported plates
            # overlapping capacitively in 2D XY with no DC via between them) from floating bondpads!
            cap_coupled_ports: List[str] = []
            if n_vias_hit == 0 and mname.lower() not in ("ap", "al", "rdl", "pad"):
                for q_idx, (qname, _qx, _qy, qmname, _qld) in enumerate(ports_to_check):
                    if q_idx == p_idx or qmname == mname:
                        continue
                    q_rec = resolved_port_islands[q_idx]
                    if q_rec is None:
                        continue
                    q_island, (qx0, qy0, qx1, qy1) = q_rec
                    if qx1 < ix0 or qx0 > ix1 or qy1 < iy0 or qy0 > iy1:
                        continue
                    ov_polys = gdstk.boolean([hit_island], [q_island], "and", precision=1e-4)
                    ov_area = sum(abs(float(op.area())) for op in ov_polys) if ov_polys else 0.0
                    if ov_area > 0.01:
                        cap_coupled_ports.append(f"{qname}({qmname}, ov={ov_area:.1f}um^2)")

            is_isolated_pad = (
                (n_vias_hit == 0)
                and (len(cap_coupled_ports) == 0)
                and (island_span <= 220.0)
                and (len(adj_metals_overlapping) > 0 or mname.lower() in ("ap", "al", "rdl", "pad"))
            )
            if is_isolated_pad:
                rec_target = adj_metals_overlapping[0] if adj_metals_overlapping else "underlying routing metal"
                rec_msg = (
                    f"Port '{pname}' on {mname} has 0 connecting vias (missing {', '.join(miss_vias)}); "
                    f"DC-open floating pad! Underlying {adj_metals_overlapping} found directly beneath -> "
                    f"recommend sinking port from '{mname}' down to '{rec_target}'."
                )
                item = PortCheckItem(
                    name=pname, xy_um=(round(px, 3), round(py, 3)), layer_name=mname, gds_ldt=ld,
                    status="FLOATING", has_metal_at_port=True, n_connecting_vias=0,
                    connected_vias=conn_vias, missing_vias=miss_vias,
                    overlapping_adjacent_metals=adj_metals_overlapping,
                    recommendation=rec_msg,
                    sidewall_warning=sw_warn,
                )
                ports_checked.append(item)
                floating_ports.append(item)
            else:
                # Count how many ports share this exact same-layer metal island
                same_isl_ports = 0
                for q_idx, (_qname, _qx, _qy, qmname, _qld) in enumerate(ports_to_check):
                    if qmname == mname and resolved_port_islands[q_idx] is not None:
                        if resolved_port_islands[q_idx][0] is hit_island:
                            same_isl_ports += 1
                if cap_coupled_ports:
                    cap_note = f"Inter-layer capacitive plate coupling detected with {cap_coupled_ports} (no DC via expected)."
                elif n_vias_hit == 0 and same_isl_ports <= 1 and island_span <= 220.0:
                    cap_note = (
                        f"ISOLATED_PORT_NOTICE: Port '{pname}' on {mname} sits on a single-port DC-isolated island "
                        f"(0 connecting vias, 0 inter-layer capacitive overlaps); verify intentional open/coplanar coupling."
                    )
                else:
                    cap_note = ""
                ports_checked.append(PortCheckItem(
                    name=pname, xy_um=(round(px, 3), round(py, 3)), layer_name=mname, gds_ldt=ld,
                    status="OK", has_metal_at_port=True, n_connecting_vias=n_vias_hit,
                    connected_vias=conn_vias, missing_vias=miss_vias,
                    overlapping_adjacent_metals=adj_metals_overlapping,
                    recommendation=cap_note,
                    sidewall_warning=sw_warn,
                ))

    # ------------------------------------------------------------------------
    # Stage 3: Build Structured Findings, Blockers, Warnings & Optional Clean GDS
    # ------------------------------------------------------------------------
    blockers: List[str] = []
    warnings: List[str] = []
    recommendations: List[str] = []

    if missing_requested_pins:
        avail_sample = sorted(label_map.keys())[:10]
        for mp_name in missing_requested_pins:
            ports_checked.append(PortCheckItem(
                name=mp_name, xy_um=(0.0, 0.0), layer_name="MISSING", gds_ldt=(-1, -1),
                status="MISSING_LABEL", has_metal_at_port=False, n_connecting_vias=0,
                recommendation=f"Requested port pin '{mp_name}' does not exist among GDS labels (available: {avail_sample}).",
            ))
        blockers.append(
            f"Requested -p/--ports pin(s) not found in GDS labels: {missing_requested_pins} "
            f"(available labels sample: {avail_sample})!"
        )
        recommendations.append(
            "Verify exact case-sensitive GDS text label names via `openpeec check` and fix `-p/--ports`."
        )

    if floating_ports:
        fp_names = [f"{fp.name}({fp.layer_name})" for fp in floating_ports[:8]]
        blockers.append(
            f"{len(floating_ports)} FLOATING/OPEN port(s) detected with 0 connecting vias: {fp_names}!"
        )
        by_pair = Counter((fp.layer_name, fp.overlapping_adjacent_metals[0] if fp.overlapping_adjacent_metals else "?") for fp in floating_ports)
        for (src_l, dst_l), cnt in by_pair.items():
            recommendations.append(
                f"Sink {cnt} floating port(s) from '{src_l}' down to '{dst_l}' (or add missing connecting via)."
            )

    if active_cells:
        blockers.append(
            f"Unstripped active transistor cells detected: {sum(active_cells.values())} instances ({active_polys_total:,} polys) -> {dict(active_cells)}."
        )
        recommendations.append(
            "Strip active MOSFET/BJT cells before passive EM extraction and inject port labels at the cut terminals."
        )

    if res_cells:
        blockers.append(
            f"Unstripped suspected high-R poly resistor cells detected: {sum(res_cells.values())} instances ({res_polys_total:,} polys) -> {dict(res_cells)}."
        )
        recommendations.append(
            "Strip poly resistor cells (RPO/RH/PO) before EM extraction to prevent .proc low-R salicided poly from shorting bias/damping resistors."
        )

    sidewall_ports = [p for p in ports_checked if p.sidewall_warning]
    if sidewall_ports:
        sw_names = [p.name for p in sidewall_ports[:6]]
        warnings.append(
            f"Narrow-line / long-sidewall text-label port(s) without explicit pin rectangle ({len(sidewall_ports)}): "
            f"{sw_names} — 窄线居中/长侧壁无显式端口矩形标签，请注意侧壁边界端口定义差异。"
        )
        recommendations.append(
            "For consistent port-boundary definition on narrow traces or long sidewalls, draw explicit pin rectangles on the pin layer "
            "(or place labels precisely on the intended terminal edge)."
        )

    isolated_ok_ports = [p for p in ports_checked if p.status == "OK" and p.recommendation.startswith("ISOLATED_PORT_NOTICE:")]
    if isolated_ok_ports:
        for ip in isolated_ok_ports:
            warnings.append(ip.recommendation)

    if dummy_polys_total > 0 or dummy_cells:
        warnings.append(
            f"Dummy Fill present: {dummy_polys_total:,} polys across {len(dummy_cells)} cell types ({sum(dummy_cells.values()):,} refs)."
        )
        recommendations.append(
            "Filter Dummy Fill (precheck(..., out_clean_gds=...) or filter_gds_clutter) before EM solve."
        )

    if sr_polys_total > 0 or sr_cells:
        warnings.append(
            f"Seal Ring / Chip CDU present: {sr_polys_total:,} polys across {len(sr_cells)} cell types ({sum(sr_cells.values()):,} refs)."
        )
        recommendations.append("Strip outer Seal Ring / CDU unless substrate-ring coupling is explicitly studied.")

    if bypass_cap_insts >= 4:
        recommendations.append(
            f"Detected {bypass_cap_insts} repeating bypass MOM capacitors -> auto-route will use MBF + GPU H-ACA compression."
        )
    if rf_mom_cells:
        recommendations.append(
            f"Detected {sum(rf_mom_cells.values())} fine-pitch RF signal MOM capacitor(s) ({list(rf_mom_cells.keys())}) -> enable compress_rf_moms=True for MBF substructure compression."
        )

    cleaned_path = None
    if out_clean_gds:
        flt = filter_gds_clutter(
            gds_path, out_clean_gds,
            strip_dummy=strip_dummy, strip_sealring=strip_sealring,
            strip_active=strip_active, strip_resistors=strip_resistors,
            dummy_datatypes=set(dummy_dts_seen.keys()),
            cell_name=top.name,
            gds_lib=lib,
        )
        cleaned_path = flt["out_gds_path"]

    # Fast memoized expanded layer-count summary for .proc layer matching & raw via count
    _ldt_exp_memo: Dict[str, Counter] = {}

    def _expanded_ldts(c: gdstk.Cell, st: Set[str]) -> Counter:
        if c.name in _ldt_exp_memo:
            return _ldt_exp_memo[c.name]
        if c.name in st:
            return Counter()
        st.add(c.name)
        acc = Counter(_direct_ldts(c))
        for r in c.references:
            if r.cell is None:
                continue
            rep_n = max(1, int(r.repetition.size)) if (r.repetition and r.repetition.size > 1) else 1
            sub = _expanded_ldts(r.cell, st)
            if rep_n == 1:
                acc.update(sub)
            else:
                for k, v in sub.items():
                    acc[k] += v * rep_n
        st.remove(c.name)
        _ldt_exp_memo[c.name] = acc
        return acc

    _all_ldts = _expanded_ldts(top, set())
    matched_conds: Dict[str, int] = {}
    matched_vias: Dict[str, int] = {}
    unmatched_ldts: Dict[str, int] = {}
    raw_via_count = 0
    for ldt, cnt in _all_ldts.items():
        if ldt in cond_ldt_to_name:
            cname_m = cond_ldt_to_name[ldt]
            matched_conds[cname_m] = matched_conds.get(cname_m, 0) + int(cnt)
        elif ldt in via_ldt_to_specs:
            vname_m = via_ldt_to_specs[ldt][0].name
            matched_vias[vname_m] = matched_vias.get(vname_m, 0) + int(cnt)
            raw_via_count += int(cnt)
        else:
            unmatched_ldts[f"L{ldt[0]}T{ldt[1]}"] = int(cnt)

    if not matched_conds:
        blockers.append(
            "GDS 中未匹配到任何 .proc 金属层（0 matched conductor layers）。请核对 GDS 图层号/Datatype 与 .proc 定义是否一致。"
        )

    overall_status = "BLOCKER" if blockers else ("WARN" if warnings else "PASS")

    rep = PrecheckReport(
        gds_path=os.path.abspath(gds_path),
        proc_path=proc_path,
        top_cell=top.name,
        elapsed_s=time.perf_counter() - t0,
        status=overall_status,
        n_cells=len(lib.cells),
        max_depth=max_depth,
        n_polygons_expanded=n_polys_expanded,
        bbox_um=bbox_um,
        dummy_fill={
            "n_unique_cells": len(dummy_cells),
            "n_instances": int(sum(dummy_cells.values())),
            "n_polygons": int(dummy_polys_total),
            "top_cells": dict(dummy_cells.most_common(10)),
            "dummy_datatypes": [list(k) for k in sorted(dummy_dts_seen.keys())],
        },
        seal_ring={
            "n_unique_cells": len(sr_cells),
            "n_instances": int(sum(sr_cells.values())),
            "n_polygons": int(sr_polys_total),
            "cells": dict(sr_cells.most_common(10)),
        },
        active_devices={
            "n_unique_cells": len(active_cells),
            "n_instances": int(sum(active_cells.values())),
            "n_polygons": int(active_polys_total),
            "cells": dict(active_cells),
            "bboxes": active_bboxes,
        },
        poly_resistors={
            "n_unique_cells": len(res_cells),
            "n_instances": int(sum(res_cells.values())),
            "n_polygons": int(res_polys_total),
            "cells": dict(res_cells),
            "bboxes": res_bboxes,
        },
        layout_highlights={
            "n_bypass_caps": bypass_cap_insts,
            "rf_mom_cells": dict(rf_mom_cells),
            "n_dc_pad_refs": dc_pad_insts,
        },
        ports_checked=ports_checked,
        floating_ports=floating_ports,
        blockers=blockers,
        warnings=warnings,
        recommendations=recommendations,
        cleaned_gds_path=cleaned_path,
        layer_summary={
            "matched_conductors": matched_conds,
            "matched_vias": matched_vias,
            "raw_via_count": int(raw_via_count),
            "unmatched_layers": dict(sorted(unmatched_ldts.items(), key=lambda kv: -kv[1])[:12]),
        },
    )
    if verbose:
        print(rep.summary_text(), flush=True)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="openpeec-precheck",
        description="OpenPEEC v0.7.5 Pre-Simulation Layout Health Check",
    )
    ap.add_argument("gds", help="Input GDSII file path")
    ap.add_argument("topcell", help="Top cell name (or 'AUTO')")
    ap.add_argument("proc", help="Plain-text .proc stackup file path")
    ap.add_argument("-p", "--port", action="append", default=None, help="Optional port spec (repeatable)")
    ap.add_argument("--definitions-file", action="append", default=[], help="Optional .proc definitions file(s)")
    ap.add_argument("--clean-gds", type=str, default=None, help="Write one-click cleaned GDS (strip dummy/sealring)")
    ap.add_argument("--strip-active", action="store_true", help="Also strip detected active MOS cells in --clean-gds")
    ap.add_argument("--strip-resistors", action="store_true", help="Also strip detected poly resistor cells in --clean-gds")
    ap.add_argument("--json", type=str, default=None, help="Write structured JSON report to path")
    args = ap.parse_args(argv)

    cname = None if args.topcell.upper() == "AUTO" else args.topcell
    rep = precheck(
        args.gds, args.proc, ports=args.port, cell_name=cname,
        def_files=args.definitions_file, out_clean_gds=args.clean_gds,
        strip_active=args.strip_active, strip_resistors=args.strip_resistors,
        verbose=True,
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep.to_dict(), f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
