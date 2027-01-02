"""
Iter 0 / v6.30: Universal Automatic Repeating MOM & RF-MOM Cell Archetype Discovery.
Supports BOTH:
  1. Multi-level Hierarchical GDSII (arbitrary wrapper depth, SREF / AREF expansion,
     dynamic .proc M1-M9 layer stack, in-cell .proc via merging, Dummy Fill & Seal Ring
     stripping, plus single/few-instance fine-pitch RF signal MOM detection), AND
  2. Flattened GDSII (blind 2D spatial connected-component clustering + D4 rotation/mirror-invariant
     canonical geometric hashing -> zero hardcoded templates, zero double-counting partition!).
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import gdstk
import numpy as np


# Patterns for tape-out non-EM clutter (Dummy Fill, Seal Ring, CDU, Pads, Active/Resistors)
_DUMMY_CELL_RE = re.compile(
    r"^(fmet|fodpo|dmy|dummy|fill_m\d|fill_od|fill_po|od_fill|po_fill|m\d+_fill|metal_fill|cmp_fill)",
    re.IGNORECASE,
)
_SEALRING_CELL_RE = re.compile(
    r"^(corner_|ucsrn|seal|sr_|.*chipcdu.*|.*cdu\d*.*|guardring_chip)",
    re.IGNORECASE,
)
_PAD_CELL_RE = re.compile(
    r"^(dcpad|rfpad|rfdcpad|pad_|bondpad|iopad|gndpad|vddpad)",
    re.IGNORECASE,
)
_ACTIVE_RES_CELL_RE = re.compile(
    r"^(nmos|pmos|nch|pch|mos_|res_|rppoly|rpoly|rnpoly|esd_)",
    re.IGNORECASE,
)
_MOM_NAME_RE = re.compile(r"(mom|decouple|decap|bypass|mim)", re.IGNORECASE)


@dataclass
class RectPoly:
    layer_name: str
    x0: float
    y0: float
    x1: float
    y1: float
    via_count: int = 1
    raw_via_area_um2: float = 0.0


@dataclass
class DiscoveredArchetype:
    arch_id: str
    canonical_hash: str
    rects: List[RectPoly]          # centered at (0, 0) in canonical orientation
    bbox_um: Tuple[float, float, float, float]
    tap_pos_local: Tuple[float, float]   # terminal A (VDD / P+) tap in canonical local coords
    tap_neg_local: Tuple[float, float]   # terminal B (VSS / P-) tap in canonical local coords
    n_polys: int
    n_layers: int
    cell_name: str = ""
    layers_used: Tuple[str, ...] = ()
    is_rf_mom: bool = False


@dataclass
class DiscoveredInstance:
    inst_id: int
    arch_id: str
    center_um: Tuple[float, float]
    rot_deg: int       # 0, 90, 180, 270 (applied to canonical archetype to match instance)
    mirror_x: bool     # whether canonical archetype is mirrored across x before rotation
    tap_pos_global: Tuple[float, float]
    tap_neg_global: Tuple[float, float]
    cell_name: str = ""
    bbox_global_um: Optional[Tuple[float, float, float, float]] = None


@dataclass
class DiscoveryResult:
    mode: str  # "hierarchical" or "flattened"
    archetypes: Dict[str, DiscoveredArchetype]
    instances: List[DiscoveredInstance]
    global_rects: List[RectPoly]   # non-cell polygons (global PDN M8/M9/via8 + RF inductors + RF lines)
    labels: List[Tuple[str, str, Tuple[float, float]]]  # (text, layer_name, (x, y))
    elapsed_s: float
    rf_mom_archetypes: Dict[str, DiscoveredArchetype] = field(default_factory=dict)
    rf_mom_instances: List[DiscoveredInstance] = field(default_factory=list)
    stripped_dummy_cells: int = 0
    stripped_sealring_cells: int = 0
    stripped_pad_cells: int = 0
    nonrect_polygons: List[Tuple[str, gdstk.Polygon]] = field(default_factory=list)
    dropped_nonrect_area_um2: float = 0.0
    warnings: List[str] = field(default_factory=list)


def _cell_all_polygons(c: gdstk.Cell) -> List[gdstk.Polygon]:
    """P0-14: Collect BOTH c.polygons AND GDS PATH geometries converted via to_polygons()."""
    out = list(c.polygons)
    for path in getattr(c, "paths", ()):
        try:
            ps = path.to_polygons()
            if ps:
                out.extend(ps)
        except Exception:
            pass
    return out


def _build_gds_to_name_map(pp) -> Dict[Tuple[int, int], str]:
    mp: Dict[Tuple[int, int], str] = {}
    for c in pp.conductors.values():
        mp[(int(c.gds_layer), int(c.gds_datatype))] = c.name
    for v in pp.vias.values():
        mp[(int(v.gds_layer), int(v.gds_datatype))] = v.name
    return mp


def _dynamic_metal_and_via_sets(pp) -> Tuple[Set[str], Set[str], List[str]]:
    """Return (metal_names, via_names, metals_sorted_high_to_low) dynamically from .proc."""
    metals_list = [c for c in pp.conductors.values() if getattr(c, "is_metal_like", True)]
    metals_sorted = [
        c.name for c in sorted(metals_list, key=lambda c: c.z_bot_um + 0.5 * c.thickness_um, reverse=True)
    ]
    metal_names = set(metals_sorted)
    via_names = set(pp.vias.keys())
    return metal_names, via_names, metals_sorted


def _scanline_intervals(pts: np.ndarray, axis: str, coord: float) -> List[Tuple[float, float]]:
    """Exact interior cross-section intervals of a simple 2D polygon at x=coord (axis='x') or y=coord (axis='y')."""
    n = len(pts)
    if n < 3:
        return []
    c_idx = 0 if axis == "x" else 1
    v_idx = 1 if axis == "x" else 0
    hits: List[float] = []
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        c0, c1 = float(p0[c_idx]), float(p1[c_idx])
        # Half-open crossing test avoids double-counting vertices
        if (c0 <= coord < c1) or (c1 <= coord < c0):
            t = (coord - c0) / (c1 - c0)
            hits.append(float(p0[v_idx]) + t * (float(p1[v_idx]) - float(p0[v_idx])))
    if len(hits) < 2:
        return []
    hits.sort()
    out: List[Tuple[float, float]] = []
    for k in range(0, len(hits) - 1, 2):
        if hits[k + 1] - hits[k] > 1e-4:
            out.append((hits[k], hits[k + 1]))
    return out


def _intersect_interval_lists(
    a_list: List[Tuple[float, float]],
    b_list: List[Tuple[float, float]],
    min_dim: float = 1e-4,
) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for a0, a1 in a_list:
        for b0, b1 in b_list:
            lo = max(a0, b0)
            hi = min(a1, b1)
            if hi - lo > min_dim:
                out.append((lo, hi))
    return out


def _poly_to_rects(
    poly: gdstk.Polygon,
    gds_map: Dict[Tuple[int, int], str],
    nonrect_out: Optional[List[Tuple[str, gdstk.Polygon]]] = None,
    dropped_area_out: Optional[List[float]] = None,
) -> List[RectPoly]:
    """Convert any GDS polygon into non-overlapping RectPolys, preserving non-rectangular
    geometry via strictly inscribed staircase slicing (zero area inflation, zero cross-line
    shorting) + recording exact non-rectangular polygons & real dropped area (P0-14)."""
    lname = gds_map.get((int(poly.layer), int(poly.datatype)))
    if lname is None:
        return []
    bb = poly.bounding_box()
    if bb is None:
        return []
    (x0, y0), (x1, y1) = bb
    area_bb = (x1 - x0) * (y1 - y0)
    area_p = abs(float(poly.area()))
    if area_bb <= 1e-8 or area_p <= 1e-8:
        return []
    # Fast path: simple axis-aligned rectangle (area matches bbox within 0.5%)
    if abs(area_p - area_bb) <= 0.005 * area_bb:
        return [RectPoly(lname, float(x0), float(y0), float(x1), float(y1))]

    # Exact 2D orthogonal decomposition (plus strictly inscribed staircase for 45-deg / non-Manhattan pieces)
    pts = np.asarray(poly.points, dtype=float)
    ys = sorted(set(round(float(y), 5) for y in pts[:, 1]))
    raw_rects: List[Tuple[float, float, float, float]] = []

    def _staircase_nonrect(np_poly: gdstk.Polygon) -> None:
        if nonrect_out is not None:
            nonrect_out.append((lname, np_poly))
        nbb = np_poly.bounding_box()
        if nbb is None:
            return
        (nx0, ny0), (nx1, ny1) = nbb
        nw, nh = nx1 - nx0, ny1 - ny0
        orig_a = abs(float(np_poly.area()))
        if nw <= 1e-4 or nh <= 1e-4 or orig_a <= 1e-8:
            if dropped_area_out is not None and orig_a > 0.0:
                dropped_area_out.append(orig_a)
            return
        axis = "x" if nw >= nh else "y"
        span = max(nw, nh)
        perim = max(float(np_poly.perimeter()), 1e-6)
        # True local trace width estimate (no artificial 0.15 um floor or 128-step cap that starves long/narrow 45-deg traces)
        w_est = max(1e-3, min(min(nw, nh), 2.0 * orig_a / perim))
        step_um = min(0.5, max(1e-3, 0.20 * w_est))
        n_steps = max(4, min(4096, int(math.ceil(span / step_um))))
        min_slice_dim = min(1e-3, max(1e-4, 0.02 * w_est))
        if axis == "x":
            cuts = [nx0 + (k / n_steps) * nw for k in range(1, n_steps)]
        else:
            cuts = [ny0 + (k / n_steps) * nh for k in range(1, n_steps)]
        emitted_area = 0.0
        for sl in gdstk.slice(np_poly, cuts, axis=axis):
            for sp_piece in sl:
                pbb = sp_piece.bounding_box()
                if pbb is None:
                    continue
                (px0, py0), (px1, py1) = pbb
                if (px1 - px0) <= min_slice_dim or (py1 - py0) <= min_slice_dim or abs(float(sp_piece.area())) <= 1e-8:
                    continue
                sp_pts = np.asarray(sp_piece.points, dtype=float)
                if axis == "x":
                    eps_c = max(1e-6, 1e-3 * (px1 - px0))
                    iv_l = _scanline_intervals(sp_pts, "x", px0 + eps_c)
                    iv_r = _scanline_intervals(sp_pts, "x", px1 - eps_c)
                    ivs = _intersect_interval_lists(iv_l, iv_r, min_dim=min_slice_dim)
                    for ya, yb in ivs:
                        if (px1 - px0) > min_slice_dim and (yb - ya) > min_slice_dim:
                            r_tup = (round(float(px0), 5), round(float(ya), 5),
                                     round(float(px1), 5), round(float(yb), 5))
                            raw_rects.append(r_tup)
                            emitted_area += max(0.0, (r_tup[2] - r_tup[0]) * (r_tup[3] - r_tup[1]))
                else:
                    eps_c = max(1e-6, 1e-3 * (py1 - py0))
                    iv_b = _scanline_intervals(sp_pts, "y", py0 + eps_c)
                    iv_t = _scanline_intervals(sp_pts, "y", py1 - eps_c)
                    ivs = _intersect_interval_lists(iv_b, iv_t, min_dim=min_slice_dim)
                    for xa, xb in ivs:
                        if (xb - xa) > min_slice_dim and (py1 - py0) > min_slice_dim:
                            r_tup = (round(float(xa), 5), round(float(py0), 5),
                                     round(float(xb), 5), round(float(py1), 5))
                            raw_rects.append(r_tup)
                            emitted_area += max(0.0, (r_tup[2] - r_tup[0]) * (r_tup[3] - r_tup[1]))
        if dropped_area_out is not None:
            dropped_area_out.append(max(0.0, orig_a - emitted_area))

    def _emit_x_sliced(sp: gdstk.Polygon) -> None:
        sbb = sp.bounding_box()
        if sbb is None:
            return
        (sx0, sy0), (sx1, sy1) = sbb
        if (sx1 - sx0) <= 1e-4 or (sy1 - sy0) <= 1e-4:
            if dropped_area_out is not None:
                sa = abs(float(sp.area()))
                if sa > 0.0:
                    dropped_area_out.append(sa)
            return
        s_area_bb = (sx1 - sx0) * (sy1 - sy0)
        if abs(abs(float(sp.area())) - s_area_bb) <= 0.005 * s_area_bb:
            raw_rects.append((round(float(sx0), 5), round(float(sy0), 5), round(float(sx1), 5), round(float(sy1), 5)))
            return
        spts = np.asarray(sp.points, dtype=float)
        sxs = sorted(set(round(float(x), 5) for x in spts[:, 0]))
        if len(sxs) <= 2:
            if abs(abs(float(sp.area())) - s_area_bb) <= 0.02 * s_area_bb:
                raw_rects.append((round(float(sx0), 5), round(float(sy0), 5), round(float(sx1), 5), round(float(sy1), 5)))
            else:
                _staircase_nonrect(sp)
            return
        for xsl in gdstk.slice(sp, sxs[1:-1], axis="x"):
            for xsp in xsl:
                xbb = xsp.bounding_box()
                if xbb is None:
                    continue
                (xx0, xy0), (xx1, xy1) = xbb
                if (xx1 - xx0) > 1e-4 and (xy1 - xy0) > 1e-4:
                    xa_bb = (xx1 - xx0) * (xy1 - xy0)
                    if abs(abs(float(xsp.area())) - xa_bb) <= 0.01 * xa_bb:
                        raw_rects.append((round(float(xx0), 5), round(float(xy0), 5), round(float(xx1), 5), round(float(xy1), 5)))
                    else:
                        _staircase_nonrect(xsp)
                elif dropped_area_out is not None:
                    xa = abs(float(xsp.area()))
                    if xa > 0.0:
                        dropped_area_out.append(xa)

    if len(ys) > 2:
        for sl in gdstk.slice(poly, ys[1:-1], axis="y"):
            for sp in sl:
                _emit_x_sliced(sp)
    else:
        _emit_x_sliced(poly)

    raw_rects.sort(key=lambda t: (t[0], t[2], t[1]))
    merged_v: List[Tuple[float, float, float, float]] = []
    for r in raw_rects:
        if merged_v and abs(merged_v[-1][0] - r[0]) < 1e-4 and abs(merged_v[-1][2] - r[2]) < 1e-4 and abs(merged_v[-1][3] - r[1]) < 1e-4:
            prev = merged_v[-1]
            merged_v[-1] = (prev[0], prev[1], prev[2], r[3])
        else:
            merged_v.append(r)

    merged_v.sort(key=lambda t: (t[1], t[3], t[0]))
    merged: List[Tuple[float, float, float, float]] = []
    for r in merged_v:
        if merged and abs(merged[-1][1] - r[1]) < 1e-4 and abs(merged[-1][3] - r[3]) < 1e-4 and abs(merged[-1][2] - r[0]) < 1e-4:
            prev = merged[-1]
            merged[-1] = (prev[0], prev[1], r[2], prev[3])
        else:
            merged.append(r)
    return [RectPoly(lname, rx0, ry0, rx1, ry1) for (rx0, ry0, rx1, ry1) in merged]


def _poly_to_rect(poly: gdstk.Polygon, gds_map: Dict[Tuple[int, int], str]) -> Optional[RectPoly]:
    rs = _poly_to_rects(poly, gds_map)
    return rs[0] if rs else None


def _transform_rect(r: RectPoly, rot_deg: int, mirror_x: bool) -> RectPoly:
    pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
    out_pts = []
    for x, y in pts:
        if mirror_x:
            x = -x
        if rot_deg == 90:
            x, y = -y, x
        elif rot_deg == 180:
            x, y = -x, -y
        elif rot_deg == 270:
            x, y = y, -x
        out_pts.append((x, y))
    xs = [p[0] for p in out_pts]
    ys = [p[1] for p in out_pts]
    return RectPoly(
        r.layer_name, min(xs), min(ys), max(xs), max(ys),
        via_count=r.via_count, raw_via_area_um2=r.raw_via_area_um2,
    )


def _canonicalize_cluster(local_rects: List[RectPoly]) -> Tuple[str, int, bool, List[RectPoly]]:
    """
    Compute D4-invariant canonical signature of a centered polygon cluster.
    Returns (canonical_hash, inv_rot_deg, inv_mirror_x, canonical_rects) such that applying
    (rot_deg, mirror_x) to canonical_rects reproduces local_rects!
    """
    best_key = None
    best_info = None
    for mx in (False, True):
        for rot in (0, 90, 180, 270):
            trects = [_transform_rect(r, rot, mx) for r in local_rects]
            qlist = sorted(
                (r.layer_name, int(round(r.x0 * 20.0 + 1e-6)), int(round(r.y0 * 20.0 + 1e-6)),
                 int(round(r.x1 * 20.0 + 1e-6)), int(round(r.y1 * 20.0 + 1e-6)))
                for r in trects
            )
            key = hashlib.sha256(repr(qlist).encode("ascii")).hexdigest()[:16]
            if best_key is None or key < best_key:
                best_key = key
                if mx:
                    inst_rot = rot % 360
                    inst_mx = True
                else:
                    inst_rot = (-rot) % 360
                    inst_mx = False
                best_info = (key, inst_rot, inst_mx, trects)
    return best_info


def _extract_cell_taps(
    canon_rects: List[RectPoly],
    metals_high_to_low: Optional[List[str]] = None,
    pp=None,
    cell_labels: Optional[List[Tuple[str, str, Tuple[float, float]]]] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    P0-16: Extract the 2 terminal tap centers of a canonical MOM cell using true 3D
    metal+via electrical connectivity (and cell labels when present) rather than blind
    geometric median splitting or fabricated (-10, 0)/(10, 0) coordinates!
    """
    if not canon_rects:
        raise ValueError("Cannot extract MOM cell taps from an empty rectangle list.")

    via_map: Dict[str, Tuple[str, str]] = {}
    if pp is not None:
        for vn, vs in pp.vias.items():
            via_map[vn] = (vs.from_layer, vs.to_layer)

    metal_set = set(metals_high_to_low) if metals_high_to_low else {r.layer_name for r in canon_rects if r.layer_name not in via_map}
    m_rects = [r for r in canon_rects if r.layer_name in metal_set]
    v_rects = [r for r in canon_rects if r.layer_name in via_map]
    if not m_rects:
        m_rects = list(canon_rects)

    nm = len(m_rects)
    parent = list(range(nm))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    tol = 0.02
    by_lay: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(m_rects):
        by_lay[r.layer_name].append(i)

    # 1) Same-layer touching / overlapping metal rects
    for lname, idxs in by_lay.items():
        k_n = len(idxs)
        for a_i in range(k_n):
            i = idxs[a_i]; ri = m_rects[i]
            for b_i in range(a_i + 1, k_n):
                j = idxs[b_i]; rj = m_rects[j]
                if not (ri.x1 + tol < rj.x0 or rj.x1 + tol < ri.x0 or ri.y1 + tol < rj.y0 or rj.y1 + tol < ri.y0):
                    _union(i, j)

    # 2) Inter-layer via connections
    for vr in v_rects:
        fl, tl = via_map[vr.layer_name]
        f_hits = [i for i in by_lay.get(fl, ()) if not (m_rects[i].x1 + tol < vr.x0 or vr.x1 + tol < m_rects[i].x0 or m_rects[i].y1 + tol < vr.y0 or vr.y1 + tol < m_rects[i].y0)]
        t_hits = [j for j in by_lay.get(tl, ()) if not (m_rects[j].x1 + tol < vr.x0 or vr.x1 + tol < m_rects[j].x0 or m_rects[j].y1 + tol < vr.y0 or vr.y1 + tol < m_rects[j].y0)]
        if f_hits and t_hits:
            r0 = f_hits[0]
            for h in f_hits[1:]:
                _union(r0, h)
            for h in t_hits:
                _union(r0, h)

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(nm):
        comps[_find(i)].append(i)

    layer_rank = {m: idx for idx, m in enumerate(metals_high_to_low or [])}

    def _comp_tap(idxs: List[int]) -> Tuple[float, float]:
        best_l = min({m_rects[i].layer_name for i in idxs}, key=lambda ln: layer_rank.get(ln, 999))
        top_rs = [m_rects[i] for i in idxs if m_rects[i].layer_name == best_l]
        ws = np.array([max((r.x1 - r.x0) * (r.y1 - r.y0), 1e-6) for r in top_rs], dtype=np.float64)
        xs = np.array([0.5 * (r.x0 + r.x1) for r in top_rs], dtype=np.float64)
        ys = np.array([0.5 * (r.y0 + r.y1) for r in top_rs], dtype=np.float64)
        return (float(np.sum(xs * ws) / np.sum(ws)), float(np.sum(ys * ws) / np.sum(ws)))

    # 3) If cell labels identify 2 distinct electrical components, use them directly!
    if cell_labels and len(comps) >= 2:
        lbl_comp_pts: List[Tuple[int, Tuple[float, float]]] = []
        seen_c = set()
        for _, lyr, (lx, ly) in cell_labels:
            cand_i = None
            for i, r in enumerate(m_rects):
                if (lyr == r.layer_name or lyr not in by_lay) and (r.x0 - 0.5 <= lx <= r.x1 + 0.5 and r.y0 - 0.5 <= ly <= r.y1 + 0.5):
                    cand_i = i
                    break
            if cand_i is not None:
                rc = _find(cand_i)
                if rc not in seen_c:
                    seen_c.add(rc)
                    lbl_comp_pts.append((rc, (float(lx), float(ly))))
            if len(lbl_comp_pts) == 2:
                return lbl_comp_pts[0][1], lbl_comp_pts[1][1]

    # 4) Otherwise select the 2 largest electrically disjoint components (the 2 capacitor electrodes!)
    if len(comps) >= 2:
        comp_sorted = sorted(
            comps.values(),
            key=lambda idxs: (len(idxs), sum((m_rects[i].x1 - m_rects[i].x0) * (m_rects[i].y1 - m_rects[i].y0) for i in idxs)),
            reverse=True,
        )
        p0 = _comp_tap(comp_sorted[0])
        p1 = _comp_tap(comp_sorted[1])
        if (round(p0[0], 3), round(p0[1], 3)) > (round(p1[0], 3), round(p1[1], 3)):
            p0, p1 = p1, p0
        return p0, p1

    # 5) Degenerate single-component fallback: actual metal geometry extrema (NEVER fabricated (-10,0)/(10,0)!)
    x_min, x_max = min(r.x0 for r in m_rects), max(r.x1 for r in m_rects)
    y_min, y_max = min(r.y0 for r in m_rects), max(r.y1 for r in m_rects)
    if (x_max - x_min) >= (y_max - y_min):
        ym = 0.5 * (y_min + y_max)
        return (float(x_min), float(ym)), (float(x_max), float(ym))
    xm = 0.5 * (x_min + x_max)
    return (float(xm), float(y_min)), (float(xm), float(y_max))


def _apply_inst_transform(pt: Tuple[float, float], cx: float, cy: float, rot_deg: int, mirror_x: bool) -> Tuple[float, float]:
    x, y = pt
    if mirror_x:
        x = -x
    if rot_deg == 90:
        x, y = -y, x
    elif rot_deg == 180:
        x, y = -x, -y
    elif rot_deg == 270:
        x, y = y, -x
    return (cx + x, cy + y)


def _scale_poly_um(poly: gdstk.Polygon, unit_to_um: float) -> gdstk.Polygon:
    """Scale GDS polygon vertices into micrometers when library unit != 1e-6 m."""
    if abs(unit_to_um - 1.0) <= 1e-9:
        return poly
    pts = np.asarray(poly.points, dtype=np.float64) * unit_to_um
    return gdstk.Polygon(pts, layer=poly.layer, datatype=poly.datatype)


def _ref_affine_matrix(ref: gdstk.Reference, unit_to_um: float = 1.0) -> np.ndarray:
    """Return 3x3 homogeneous 2D affine matrix for a single gdstk.Reference placement (in um)."""
    ox, oy = float(ref.origin[0]) * unit_to_um, float(ref.origin[1]) * unit_to_um
    rad = float(ref.rotation or 0.0)
    ca, sa = math.cos(rad), math.sin(rad)
    sy = -1.0 if bool(ref.x_reflection) else 1.0
    mag = float(ref.magnification or 1.0)
    return np.array([
        [mag * ca, -mag * sa * sy, ox],
        [mag * sa,  mag * ca * sy, oy],
        [0.0,       0.0,           1.0],
    ], dtype=np.float64)


def _d4_matrix(rot_deg: int, mirror_x: bool) -> np.ndarray:
    """2x2 matrix matching _apply_inst_transform (x -> -x if mirror_x, then CCW rot_deg)."""
    rad = math.radians(rot_deg)
    ca, sa = round(math.cos(rad)), round(math.sin(rad))
    sx = -1.0 if mirror_x else 1.0
    return np.array([[ca * sx, -sa], [sa * sx, ca]], dtype=np.float64)


def _decompose_d4(mat2: np.ndarray) -> Tuple[int, bool]:
    """Decompose an orthogonal 2x2 matrix into (rot_deg, mirror_x) matching _apply_inst_transform."""
    best = (0, False)
    best_err = 1e9
    for mx in (False, True):
        for rot in (0, 90, 180, 270):
            err = float(np.sum(np.abs(_d4_matrix(rot, mx) - mat2)))
            if err < best_err:
                best_err = err
                best = (rot, mx)
    return best


def _decompose_d4_checked(mat2: np.ndarray, tol: float = 1e-3) -> Optional[Tuple[int, bool]]:
    """Decompose a 2x2 matrix into (rot_deg, mirror_x) ONLY if it is a unit-scale D4 isometry within `tol`."""
    best = (0, False)
    best_err = 1e9
    for mx in (False, True):
        for rot in (0, 90, 180, 270):
            err = float(np.sum(np.abs(_d4_matrix(rot, mx) - mat2)))
            if err < best_err:
                best_err = err
                best = (rot, mx)
    return best if best_err <= float(tol) else None


def _extract_cell_rects_merged(
    rcell: gdstk.Cell,
    pp,
    gds_map: Dict[Tuple[int, int], str],
    metal_names: Set[str],
    via_names: Set[str],
    metals_high_to_low: List[str],
    merge_dense_vias: bool = True,
    unit_to_um: float = 1.0,
) -> Tuple[List[RectPoly], List[RectPoly]]:
    """
    Extract (core_rects, riser_global_rects) from a MOM cell (flattening any tiny subcells
    such as CDNS via arrays inside it). Automatically merges raw metal segments & dense
    raw vias per .proc merge_dist_um when the cell contains > 400 raw polygons!

    Preserves 100% parity with T1/T2/T3/X1 (M3-M7 core + <= 4 M8 riser pads emitted to global)
    while capturing FULL M1-M9 + VIA1-VIA8 stacks with ZERO leakage for real tape-out bypass caps!
    """
    if len(rcell.references) > 0:
        tmp = rcell.copy(f"{rcell.name}__mflat")
        tmp.flatten()
        src_polys = _cell_all_polygons(tmp)
    else:
        src_polys = _cell_all_polygons(rcell)

    by_layer: Dict[str, List[gdstk.Polygon]] = defaultdict(list)
    for p in src_polys:
        lname = gds_map.get((int(p.layer), int(p.datatype)))
        if lname is not None:
            by_layer[lname].append(_scale_poly_um(p, unit_to_um))

    # Check legacy T1/T2/T3/X1 riser pattern:
    # Cell has M3-M7 core layers + <= 4 simple metal8 riser pads (and NO metal9 and NO metal1/metal2).
    present_metals = {ln for ln in by_layer if ln in metal_names}
    is_legacy_m3_m7_with_m8_pads = (
        "metal8" in present_metals
        and len(by_layer["metal8"]) <= 4
        and "metal9" not in present_metals
        and "metal1" not in present_metals
        and "metal2" not in present_metals
        and len(present_metals - {"metal8"}) >= 3
    )

    if is_legacy_m3_m7_with_m8_pads:
        riser_layers: Set[str] = {"metal8"} | {
            vn for vn in by_layer
            if vn in via_names and vn != "via7"
            and (pp.vias[vn].to_layer == "metal8" or pp.vias[vn].from_layer == "metal8")
        }
    else:
        riser_layers = set()
    n_total_raw = sum(len(v) for v in by_layer.values())
    do_merge = merge_dense_vias and (n_total_raw > 400)

    core_rects: List[RectPoly] = []
    riser_rects: List[RectPoly] = []
    gs = float(getattr(pp, "geom_scale", 1.0))

    for lname, plist in by_layer.items():
        if lname in riser_layers:
            for p in plist:
                riser_rects.extend(_poly_to_rects(p, gds_map))
            continue

        if do_merge and lname in via_names and len(plist) >= 2:
            vspec = pp.vias.get(lname)
            md = float(vspec.merge_dist_um) * gs if (vspec and vspec.merge_dist_um) else (max((float(vv.merge_dist_um) * gs for vv in pp.vias.values() if vspec and (vv.gds_layer, vv.gds_datatype) == (vspec.gds_layer, vspec.gds_datatype) and vv.merge_dist_um), default=0.0))
            if md <= 0.0 and len(plist) >= 32:
                sample_s = []
                for sp in plist[:32]:
                    sbb = sp.bounding_box()
                    if sbb is not None:
                        sample_s.append(max(float(sbb[1][0] - sbb[0][0]), float(sbb[1][1] - sbb[0][1])))
                md = min(max(1.5 * (float(np.median(sample_s)) if sample_s else 0.2), 0.20), 1.50)
            if md > 0.0:
                r_off = 0.52 * md
                v1 = gdstk.offset(plist, r_off, join="miter", precision=1e-4)
                v2 = gdstk.boolean(v1, [], "or", precision=1e-4) if v1 else []
                merged_v = gdstk.offset(v2, -r_off, join="miter", precision=1e-4) if v2 else []
            else:
                merged_v = gdstk.boolean(plist, [], "or", precision=1e-4)
            # P0-9: Count exact raw GDS via polygons absorbed into each merged via bar (ZERO synthetic area/merge_dist^2 guessing!)
            _n_raw_v = len(plist)
            _rcx = np.full(_n_raw_v, 1e30, dtype=np.float64)
            _rcy = np.full(_n_raw_v, 1e30, dtype=np.float64)
            _rar = np.zeros(_n_raw_v, dtype=np.float64)
            for _ri, _rp_v in enumerate(plist):
                _rbb = _rp_v.bounding_box()
                if _rbb is not None:
                    _rcx[_ri] = 0.5 * (float(_rbb[0][0]) + float(_rbb[1][0]))
                    _rcy[_ri] = 0.5 * (float(_rbb[0][1]) + float(_rbb[1][1]))
                    _rar[_ri] = abs(float(_rp_v.area()))
            for vp in merged_v:
                vbb = vp.bounding_box()
                v_ar = abs(float(vp.area()))
                if vbb is not None and v_ar >= 1e-6:
                    vx0, vy0 = float(vbb[0][0]), float(vbb[0][1])
                    vx1, vy1 = float(vbb[1][0]), float(vbb[1][1])
                    _cand = np.where(
                        (_rcx >= vx0 - 1e-3) & (_rcx <= vx1 + 1e-3) &
                        (_rcy >= vy0 - 1e-3) & (_rcy <= vy1 + 1e-3)
                    )[0]
                    if len(_cand) > 0 and abs(v_ar - (vx1 - vx0) * (vy1 - vy0)) > 0.02 * max((vx1 - vx0) * (vy1 - vy0), 1e-12):
                        _in_m = np.asarray(gdstk.inside(np.column_stack([_rcx[_cand], _rcy[_cand]]), [vp]), dtype=bool)
                        _cand = _cand[_in_m]
                    _k_exact = max(1, int(len(_cand)))
                    _s_ar = float(np.mean(_rar[_cand])) if len(_cand) > 0 else v_ar
                    core_rects.append(RectPoly(
                        lname, vx0, vy0, vx1, vy1,
                        via_count=_k_exact, raw_via_area_um2=_s_ar,
                    ))
        elif do_merge and lname in metal_names and len(plist) > 64:
            # Merge redundant fragmented metal rectangles cleanly per layer
            merged_m = gdstk.boolean(plist, [], "or", precision=1e-4)
            for mp in merged_m:
                # Set layer/datatype for _poly_to_rects lookup via temporary mapping
                bb = mp.bounding_box()
                if bb is None or abs(float(mp.area())) < 1e-6:
                    continue
                area_bb = (bb[1][0] - bb[0][0]) * (bb[1][1] - bb[0][1])
                if abs(abs(float(mp.area())) - area_bb) <= 0.005 * area_bb:
                    core_rects.append(RectPoly(lname, float(bb[0][0]), float(bb[0][1]),
                                               float(bb[1][0]), float(bb[1][1])))
                else:
                    # Decompose orthogonal merged metal cleanly
                    c_obj = pp.conductors[lname]
                    mp2 = gdstk.Polygon(mp.points, layer=int(c_obj.gds_layer), datatype=int(c_obj.gds_datatype))
                    core_rects.extend(_poly_to_rects(mp2, gds_map))
        else:
            for p in plist:
                core_rects.extend(_poly_to_rects(p, gds_map))

    return core_rects, riser_rects


def _is_dummy_cell_name(name: str) -> bool:
    return bool(_DUMMY_CELL_RE.match(name))


def _is_sealring_cell_name(name: str) -> bool:
    return bool(_SEALRING_CELL_RE.match(name))


def _is_pad_cell_name(name: str) -> bool:
    return bool(_PAD_CELL_RE.match(name))


def _is_active_or_res_cell_name(name: str) -> bool:
    return bool(_ACTIVE_RES_CELL_RE.match(name))


def _pick_top_cell_disc(lib: gdstk.Library, cell_name: Optional[str] = None) -> gdstk.Cell:
    if cell_name:
        for c in lib.cells:
            if c.name == cell_name:
                return c
    tops = lib.top_level()
    if not tops:
        return lib.cells[0]
    memo: Dict[str, Tuple[int, int]] = {}

    def _cnt(c: gdstk.Cell, stack: Set[str]) -> Tuple[int, int]:
        if c.name in memo:
            return memo[c.name]
        if c.name in stack:
            return (0, 0)
        stack.add(c.name)
        np_tot = len(c.polygons)
        nl_tot = len(c.labels)
        for rf in c.references:
            if rf.cell is None:
                continue
            rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
            cp, cl = _cnt(rf.cell, stack)
            np_tot += cp * rep
            nl_tot += cl * rep
        stack.remove(c.name)
        memo[c.name] = (np_tot, nl_tot)
        return memo[c.name]

    return max(tops, key=lambda c: (_cnt(c, set())[1], _cnt(c, set())[0], len(c.references), len(c.polygons)))


def discover_from_gds(
    gds_path: str,
    pp,
    force_flattened: bool = False,
    cell_name: Optional[str] = None,
    strip_dummy_and_sealring: bool = True,
    detect_rf_moms: bool = True,
    min_repeating_count: int = 4,
    skip_global_rects: bool = False,
    gds_lib: Optional[gdstk.Library] = None,
) -> DiscoveryResult:
    """
    Discover all repeating MOM bypass capacitor archetypes & instances (and optionally
    single/few-instance fine-pitch RF signal MOM cells) from EITHER multi-level
    hierarchical (SREF/AREF) or flattened GDSII, partitioning cell vs global geometry cleanly!
    """
    t0 = time.time()
    lib = gds_lib if gds_lib is not None else gdstk.read_gds(gds_path)
    # P1-27: Convert all GDS coordinates cleanly to micrometers regardless of lib.unit (e.g. nm GDS)
    unit_to_um = float(lib.unit) / 1e-6
    top = _pick_top_cell_disc(lib, cell_name)
    gds_map = _build_gds_to_name_map(pp)
    metal_names, via_names, metals_high_to_low = _dynamic_metal_and_via_sets(pp)

    # Dynamically derived from .proc: exclude thick top routing metals (or top-2 on >=4-metal stacks)
    # so top PDN rails do not merge separate flattened MOM cells into one cluster!
    top_pdn_metals: Set[str] = set()
    for idx_m, m in enumerate(metals_high_to_low):
        c = pp.conductors[m]
        if c.thickness_um >= 0.75 or (len(metals_high_to_low) >= 4 and idx_m < 2):
            top_pdn_metals.add(m)
    flat_mom_layers: Set[str] = (metal_names - top_pdn_metals) | {
        vn for vn, v in pp.vias.items()
        if (v.from_layer not in top_pdn_metals) and (v.to_layer not in top_pdn_metals)
    }

    # Path 1: Multi-level Hierarchical SREF / AREF extraction
    if (not force_flattened) and len(top.references) > 0:
        cell_by_name: Dict[str, gdstk.Cell] = {c.name: c for c in lib.cells}

        # Pass 1a: Count expanded placements of every cell (skipping dummy/sealring subtrees)
        inst_counts: Counter = Counter()
        stripped_dummy = 0
        stripped_sr = 0
        stripped_pad = 0

        def _count_placements(c: gdstk.Cell, mult: int, stack: Set[str]) -> None:
            nonlocal stripped_dummy, stripped_sr, stripped_pad
            if c.name in stack:
                return
            stack.add(c.name)
            for rf in c.references:
                if rf.cell is None:
                    continue
                rn = rf.cell.name
                rep = max(1, int(rf.repetition.size)) if (rf.repetition and rf.repetition.size > 1) else 1
                if strip_dummy_and_sealring and _is_dummy_cell_name(rn):
                    stripped_dummy += mult * rep
                    continue
                if strip_dummy_and_sealring and _is_sealring_cell_name(rn):
                    stripped_sr += mult * rep
                    continue
                inst_counts[rn] += mult * rep
                _count_placements(rf.cell, mult * rep, stack)
            stack.remove(c.name)

        _count_placements(top, 1, set())

        # Pass 1b: Memoized bottom-up classification of atomic MOM cells (both repeating & RF signal MOMs)
        # Compute per-cell lightweight metal/via layer signature (including non-MOM leaf children like via arrays)
        mom_repeating_cells: Set[str] = set()
        mom_rf_cells: Set[str] = set()
        has_mom_desc_memo: Dict[str, bool] = {}

        def _cell_layer_stats(c: gdstk.Cell, depth: int = 0) -> Tuple[Set[str], int, int, bool]:
            """Return (metal_layer_set, n_cond_via_polys, n_fine_metal_polys, has_active_or_pad_layer)."""
            mset: Set[str] = set()
            n_cv = 0
            n_fine = 0
            has_non_mom = False
            for p in _cell_all_polygons(c):
                ld = (int(p.layer), int(p.datatype))
                ln = gds_map.get(ld)
                # Only treat non-.proc active/resistor marker layers as disqualifiers (never override valid .proc layers!)
                if ln is None and ld in ((17, 0), (30, 0), (76, 0), (86, 0), (115, 0), (25, 0)):
                    has_non_mom = True
                if ln is not None:
                    n_cv += 1
                    if ln in metal_names:
                        mset.add(ln)
                        if n_fine < 40:
                            bb = p.bounding_box()
                            if bb is not None:
                                w_min = min(float(bb[1][0] - bb[0][0]), float(bb[1][1] - bb[0][1])) * unit_to_um
                                w_max = max(float(bb[1][0] - bb[0][0]), float(bb[1][1] - bb[0][1])) * unit_to_um
                                if w_min <= 0.65 and w_max >= 2.0 * max(w_min, 1e-4):
                                    n_fine += 1
            if depth < 2 and len(c.references) <= 16:
                for rf in c.references:
                    if rf.cell is None:
                        continue
                    cm, cn, cf, cnm = _cell_layer_stats(rf.cell, depth + 1)
                    mset |= cm
                    n_cv += cn
                    n_fine += cf
                    has_non_mom = has_non_mom or cnm
            return mset, n_cv, n_fine, has_non_mom

        def _classify_bottom_up(c: gdstk.Cell, stack: Set[str]) -> bool:
            if c.name in has_mom_desc_memo:
                return has_mom_desc_memo[c.name]
            if c.name in stack:
                return False
            stack.add(c.name)
            child_has_mom = False
            for rf in c.references:
                if rf.cell is None:
                    continue
                rn = rf.cell.name
                if strip_dummy_and_sealring and (_is_dummy_cell_name(rn) or _is_sealring_cell_name(rn)):
                    continue
                if _classify_bottom_up(rf.cell, stack):
                    child_has_mom = True
            stack.remove(c.name)

            if child_has_mom:
                has_mom_desc_memo[c.name] = True
                return True

            # Never classify the top cell itself, pads, active/resistors, or huge chip wrappers as an atomic MOM cell
            if c.name == top.name:
                has_mom_desc_memo[c.name] = False
                return False
            if _is_pad_cell_name(c.name) or _is_active_or_res_cell_name(c.name):
                has_mom_desc_memo[c.name] = False
                return False
            if _is_dummy_cell_name(c.name) or _is_sealring_cell_name(c.name):
                has_mom_desc_memo[c.name] = False
                return False

            cnt = inst_counts.get(c.name, 0)
            if cnt <= 0:
                has_mom_desc_memo[c.name] = False
                return False

            bb = c.bounding_box()
            if bb is None:
                has_mom_desc_memo[c.name] = False
                return False
            bw = float(bb[1][0] - bb[0][0]) * unit_to_um
            bh = float(bb[1][1] - bb[0][1]) * unit_to_um
            if max(bw, bh) > 250.0 or min(bw, bh) < 1.0:
                has_mom_desc_memo[c.name] = False
                return False

            mset, n_cv, n_fine, has_non_mom = _cell_layer_stats(c, depth=0)
            if has_non_mom:
                has_mom_desc_memo[c.name] = False
                return False

            # Multi-layer MOM criteria: >= 3 distinct metal layers AND >= 20 conductor/via polygons
            is_mom_geom = (len(mset) >= 3 and n_cv >= 20)
            if is_mom_geom:
                if cnt >= min_repeating_count:
                    mom_repeating_cells.add(c.name)
                    has_mom_desc_memo[c.name] = True
                    return True
                elif detect_rf_moms and (n_fine >= 12 or _MOM_NAME_RE.search(c.name)):
                    # Single/few-instance fine-pitch RF signal MOM capacitor (e.g. mom_100f/200f/400f)
                    mom_rf_cells.add(c.name)
                    # Note: do NOT mark parent as having a repeating bypass MOM, just record RF MOM!
                    has_mom_desc_memo[c.name] = False
                    return False

            has_mom_desc_memo[c.name] = False
            return False

        _classify_bottom_up(top, set())

        # Special case: 1-level standalone unit cell hierarchy (cnt == 1 and top has only 1 ref)
        if not mom_repeating_cells and len(mom_rf_cells) == 1 and len(top.references) == 1 and len(top.polygons) <= 4:
            mom_repeating_cells = set(mom_rf_cells)
            mom_rf_cells.clear()

        # Pass 1c: Build archetype cache for each atomic MOM cell (repeating + RF MOM)
        archetypes: Dict[str, DiscoveredArchetype] = {}
        hash_to_aid: Dict[str, str] = {}
        rf_archetypes: Dict[str, DiscoveredArchetype] = {}
        rf_hash_to_aid: Dict[str, str] = {}
        # cell_name -> (aid, c_rot, c_mx, (cx0, cy0), riser_rects, is_rf)
        cell_cache: Dict[str, Tuple[str, int, bool, Tuple[float, float], List[RectPoly], bool]] = {}

        for cname in sorted(mom_repeating_cells | mom_rf_cells):
            is_rf = cname in mom_rf_cells
            rcell = cell_by_name[cname]
            core_rects, riser_rects = _extract_cell_rects_merged(
                rcell, pp, gds_map, metal_names, via_names, metals_high_to_low,
                merge_dense_vias=True, unit_to_um=unit_to_um,
            )
            if not core_rects:
                continue
            xs = [r.x0 for r in core_rects] + [r.x1 for r in core_rects]
            ys = [r.y0 for r in core_rects] + [r.y1 for r in core_rects]
            cx0, cy0 = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
            centered = [
                RectPoly(
                    r.layer_name, r.x0 - cx0, r.y0 - cy0, r.x1 - cx0, r.y1 - cy0,
                    via_count=r.via_count, raw_via_area_um2=r.raw_via_area_um2,
                )
                for r in core_rects
            ]
            chash, irot, imx, canon_rects = _canonicalize_cluster(centered)

            target_archs = rf_archetypes if is_rf else archetypes
            target_hmap = rf_hash_to_aid if is_rf else hash_to_aid
            prefix = "RFMOM_" if is_rf else "ARCH_"
            if chash not in target_hmap:
                aid = f"{prefix}{len(target_hmap)}"
                target_hmap[chash] = aid
                cxs = [r.x0 for r in canon_rects] + [r.x1 for r in canon_rects]
                cys = [r.y0 for r in canon_rects] + [r.y1 for r in canon_rects]
                cell_lbls_canon: List[Tuple[str, str, Tuple[float, float]]] = []
                if len(rcell.references) > 0:
                    _lbl_tmp = rcell.copy(f"{rcell.name}__lflat")
                    _lbl_tmp.flatten()
                    _src_cell_labels = _lbl_tmp.labels
                else:
                    _src_cell_labels = rcell.labels
                for lb in _src_cell_labels:
                    ln = gds_map.get((int(lb.layer), int(lb.texttype)), f"L{lb.layer}T{lb.texttype}")
                    lx, ly = float(lb.origin[0]) * unit_to_um - cx0, float(lb.origin[1]) * unit_to_um - cy0
                    if imx:
                        lx, ly = _apply_inst_transform((lx, ly), 0.0, 0.0, irot, True)
                    else:
                        lx, ly = _apply_inst_transform((lx, ly), 0.0, 0.0, (-irot) % 360, False)
                    cell_lbls_canon.append((lb.text, ln, (lx, ly)))
                tp, tn = _extract_cell_taps(canon_rects, metals_high_to_low, pp=pp, cell_labels=cell_lbls_canon or None)
                layers_used = tuple(sorted({r.layer_name for r in canon_rects}))
                target_archs[aid] = DiscoveredArchetype(
                    arch_id=aid, canonical_hash=chash, rects=canon_rects,
                    bbox_um=(min(cxs), min(cys), max(cxs), max(cys)),
                    tap_pos_local=tp, tap_neg_local=tn,
                    n_polys=len(canon_rects), n_layers=len(layers_used),
                    cell_name=cname, layers_used=layers_used, is_rf_mom=is_rf,
                )
            cell_cache[cname] = (target_hmap[chash], irot, imx, (cx0, cy0), riser_rects, is_rf)

        # Pass 2: Recursive affine-composed traversal collecting instances, global_rects, and labels
        instances: List[DiscoveredInstance] = []
        rf_instances: List[DiscoveredInstance] = []
        global_rects: List[RectPoly] = []
        nonrect_polys: List[Tuple[str, gdstk.Polygon]] = []
        dropped_area_hier: List[float] = []
        disc_warnings: List[str] = []
        labels: List[Tuple[str, str, Tuple[float, float]]] = []
        raw_global_vias_by_layer: Dict[str, List[gdstk.Polygon]] = defaultdict(list)

        # Decide whether to defer/merge global vias (only if non-MOM cells contain massive raw via arrays)
        est_non_mom_vias = 0
        for cn, cnt in inst_counts.items():
            if cn in cell_cache or _is_pad_cell_name(cn):
                continue
            cc = cell_by_name.get(cn)
            if cc is not None and len(cc.polygons) >= 16:
                est_non_mom_vias += cnt * len(cc.polygons)
        merge_global_vias = est_non_mom_vias > 5000

        def _transform_poly_to_global(poly: gdstk.Polygon, mat: np.ndarray) -> gdstk.Polygon:
            if np.allclose(mat, np.eye(3)) and abs(unit_to_um - 1.0) <= 1e-9:
                return poly
            pts = np.asarray(poly.points, dtype=np.float64) * unit_to_um
            gpts = pts @ mat[:2, :2].T + mat[:2, 2]
            return gdstk.Polygon(gpts, layer=poly.layer, datatype=poly.datatype)

        def _walk_emit(c: gdstk.Cell, mat: np.ndarray, stack: Set[str]) -> None:
            nonlocal stripped_pad
            if c.name in stack:
                return
            stack.add(c.name)

            # Collect labels (transformed to global coords in um)
            for lb in c.labels:
                ln = gds_map.get((int(lb.layer), int(lb.texttype)), f"L{lb.layer}T{lb.texttype}")
                lp = mat[:2, :2] @ np.array([float(lb.origin[0]) * unit_to_um, float(lb.origin[1]) * unit_to_um]) + mat[:2, 2]
                labels.append((lb.text, ln, (float(lp[0]), float(lp[1]))))

            # Collect direct polygons AND paths (P0-14) of this non-MOM cell into global_rects
            is_ident = bool(np.allclose(mat, np.eye(3)) and abs(unit_to_um - 1.0) <= 1e-9)
            for poly in ([] if skip_global_rects else _cell_all_polygons(c)):
                lname = gds_map.get((int(poly.layer), int(poly.datatype)))
                if lname is None:
                    continue
                gp = poly if is_ident else _transform_poly_to_global(poly, mat)
                if merge_global_vias and lname in via_names:
                    raw_global_vias_by_layer[lname].append(gp)
                else:
                    global_rects.extend(
                        _poly_to_rects(gp, gds_map, nonrect_out=nonrect_polys, dropped_area_out=dropped_area_hier)
                    )

            # Traverse child references (expanding AREFs cleanly)
            for ref in c.references:
                if ref.cell is None:
                    continue
                rn = ref.cell.name
                rep = max(1, int(ref.repetition.size)) if (ref.repetition and ref.repetition.size > 1) else 1
                if strip_dummy_and_sealring and (_is_dummy_cell_name(rn) or _is_sealring_cell_name(rn)):
                    continue
                if strip_dummy_and_sealring and _is_pad_cell_name(rn) and "dcpad" in rn.lower():
                    stripped_pad += rep
                    continue

                if ref.repetition and ref.repetition.size > 1:
                    _rcopy = ref.copy()
                    sub_refs = [_rcopy] + _rcopy.apply_repetition()
                else:
                    sub_refs = [ref]

                if rn in cell_cache:
                    aid, c_rot, c_mx, (cx0, cy0), riser_rects, is_rf = cell_cache[rn]
                    arch = rf_archetypes[aid] if is_rf else archetypes[aid]
                    c_mat = _d4_matrix(c_rot, c_mx)
                    for sr in sub_refs:
                        m_sr = mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um)
                        # Compose canonical -> cell -> global transform
                        m_canon_to_glob = m_sr[:2, :2] @ c_mat
                        d4 = _decompose_d4_checked(m_canon_to_glob, tol=1e-3)
                        if d4 is None:
                            # Non-unit magnification or non-90-deg rotation cannot be faithfully represented
                            # by a unit-scale D4 archetype instance; emit exact affine geometry & labels instead!
                            _walk_emit(ref.cell, m_sr, stack)
                            continue
                        tot_rot, tot_mx = d4
                        # Global center of the cell's core bbox center (cx0, cy0)
                        g_ctr = m_sr[:2, :2] @ np.array([cx0, cy0]) + m_sr[:2, 2]
                        gx, gy = float(g_ctr[0]), float(g_ctr[1])
                        tpg = _apply_inst_transform(arch.tap_pos_local, gx, gy, tot_rot, tot_mx)
                        tng = _apply_inst_transform(arch.tap_neg_local, gx, gy, tot_rot, tot_mx)
                        # Global bbox of the canonical archetype
                        bx0, by0, bx1, by1 = arch.bbox_um
                        corners = [
                            _apply_inst_transform((bx0, by0), gx, gy, tot_rot, tot_mx),
                            _apply_inst_transform((bx1, by0), gx, gy, tot_rot, tot_mx),
                            _apply_inst_transform((bx1, by1), gx, gy, tot_rot, tot_mx),
                            _apply_inst_transform((bx0, by1), gx, gy, tot_rot, tot_mx),
                        ]
                        gbb = (
                            min(p[0] for p in corners), min(p[1] for p in corners),
                            max(p[0] for p in corners), max(p[1] for p in corners),
                        )
                        target_insts = rf_instances if is_rf else instances
                        target_insts.append(DiscoveredInstance(
                            inst_id=len(target_insts), arch_id=aid, center_um=(gx, gy),
                            rot_deg=tot_rot, mirror_x=tot_mx,
                            tap_pos_global=tpg, tap_neg_global=tng,
                            cell_name=rn, bbox_global_um=gbb,
                        ))
                        # Emit any legacy M8 riser pads (T1/T2/T3/X1) into global_rects
                        for rp in riser_rects:
                            rpts = np.array([
                                [rp.x0, rp.y0], [rp.x1, rp.y0], [rp.x1, rp.y1], [rp.x0, rp.y1]
                            ], dtype=np.float64)
                            gpts = rpts @ m_sr[:2, :2].T + m_sr[:2, 2]
                            global_rects.append(RectPoly(
                                rp.layer_name,
                                float(np.min(gpts[:, 0])), float(np.min(gpts[:, 1])),
                                float(np.max(gpts[:, 0])), float(np.max(gpts[:, 1])),
                            ))
                else:
                    for sr in sub_refs:
                        m_sr = mat @ _ref_affine_matrix(sr, unit_to_um=unit_to_um)
                        _walk_emit(ref.cell, m_sr, stack)

            stack.remove(c.name)

        _walk_emit(top, np.eye(3, dtype=np.float64), set())

        # Prune any cached archetypes whose placements all fell back to exact affine _walk_emit
        used_aids = {it.arch_id for it in instances}
        archetypes = {k: v for k, v in archetypes.items() if k in used_aids}
        used_rf_aids = {it.arch_id for it in rf_instances}
        rf_archetypes = {k: v for k, v in rf_archetypes.items() if k in used_rf_aids}

        # Merge deferred dense global vias per .proc merge_dist_um (e.g. LNA RF core 128k raw vias -> ~200 blocks!)
        if raw_global_vias_by_layer:
            gs = float(getattr(pp, "geom_scale", 1.0))
            for vname, vplist in raw_global_vias_by_layer.items():
                vspec = pp.vias.get(vname)
                md = float(vspec.merge_dist_um) * gs if (vspec and vspec.merge_dist_um) else (max((float(vv.merge_dist_um) * gs for vv in pp.vias.values() if vspec and (vv.gds_layer, vv.gds_datatype) == (vspec.gds_layer, vspec.gds_datatype) and vv.merge_dist_um), default=0.0))
                if md > 0.0 and len(vplist) >= 2:
                    r_off = 0.52 * md
                    v1 = gdstk.offset(vplist, r_off, join="miter", precision=1e-4)
                    v2 = gdstk.boolean(v1, [], "or", precision=1e-4) if v1 else []
                    v_out = gdstk.offset(v2, -r_off, join="miter", precision=1e-4) if v2 else []
                else:
                    v_out = gdstk.boolean(vplist, [], "or", precision=1e-4)
                # P0-9: Count exact raw GDS vias absorbed into each merged global via block
                _n_gv = len(vplist)
                _gcx = np.full(_n_gv, 1e30, dtype=np.float64)
                _gcy = np.full(_n_gv, 1e30, dtype=np.float64)
                _gar = np.zeros(_n_gv, dtype=np.float64)
                for _gi, _gp_v in enumerate(vplist):
                    _gbb = _gp_v.bounding_box()
                    if _gbb is not None:
                        _gcx[_gi] = 0.5 * (float(_gbb[0][0]) + float(_gbb[1][0]))
                        _gcy[_gi] = 0.5 * (float(_gbb[0][1]) + float(_gbb[1][1]))
                        _gar[_gi] = abs(float(_gp_v.area()))
                for vp in v_out:
                    bb = vp.bounding_box()
                    v_ar = abs(float(vp.area()))
                    if bb is not None and v_ar >= 1e-6:
                        vx0, vy0 = float(bb[0][0]), float(bb[0][1])
                        vx1, vy1 = float(bb[1][0]), float(bb[1][1])
                        _cand = np.where(
                            (_gcx >= vx0 - 1e-3) & (_gcx <= vx1 + 1e-3) &
                            (_gcy >= vy0 - 1e-3) & (_gcy <= vy1 + 1e-3)
                        )[0]
                        if len(_cand) > 0 and abs(v_ar - (vx1 - vx0) * (vy1 - vy0)) > 0.02 * max((vx1 - vx0) * (vy1 - vy0), 1e-12):
                            _in_m = np.asarray(gdstk.inside(np.column_stack([_gcx[_cand], _gcy[_cand]]), [vp]), dtype=bool)
                            _cand = _cand[_in_m]
                        _k_exact = max(1, int(len(_cand)))
                        _s_ar = float(np.mean(_gar[_cand])) if len(_cand) > 0 else v_ar
                        global_rects.append(RectPoly(
                            vname, vx0, vy0, vx1, vy1,
                            via_count=_k_exact, raw_via_area_um2=_s_ar,
                        ))

        dropped_hier_um2 = round(float(sum(dropped_area_hier)), 4)
        if nonrect_polys:
            nr_area = sum(abs(float(p.area())) for _, p in nonrect_polys)
            disc_warnings.append(
                f"DISCOVERY_NONRECT_STAIRCASE: {len(nonrect_polys)} non-rectangular polygon(s) "
                f"(area={nr_area:.2f} um^2, dropped_area={dropped_hier_um2:.4f} um^2) inscribed-staircased into global_rects."
            )
        return DiscoveryResult(
            mode="hierarchical",
            archetypes=archetypes,
            instances=instances,
            global_rects=global_rects,
            labels=labels,
            elapsed_s=time.time() - t0,
            rf_mom_archetypes=rf_archetypes,
            rf_mom_instances=rf_instances,
            stripped_dummy_cells=stripped_dummy,
            stripped_sealring_cells=stripped_sr,
            stripped_pad_cells=stripped_pad,
            nonrect_polygons=nonrect_polys,
            dropped_nonrect_area_um2=dropped_hier_um2,
            warnings=disc_warnings,
        )

    # Path 2: Blind Flattened-GDS Spatial Clustering + D4 Canonical Hashing!
    if len(top.references) > 0:
        top = top.copy("FLAT_TMP")
        top.flatten()

    labels = []
    for lb in top.labels:
        ln = gds_map.get((int(lb.layer), int(lb.texttype)), f"L{lb.layer}T{lb.texttype}")
        labels.append((lb.text, ln, (float(lb.origin[0]) * unit_to_um, float(lb.origin[1]) * unit_to_um)))

    mom_polys: List[RectPoly] = []
    global_rects: List[RectPoly] = []
    nonrect_polys_flat: List[Tuple[str, gdstk.Polygon]] = []
    dropped_area_flat: List[float] = []
    disc_warnings_flat: List[str] = []
    for poly in _cell_all_polygons(top):
        for rp in _poly_to_rects(
            _scale_poly_um(poly, unit_to_um), gds_map,
            nonrect_out=nonrect_polys_flat, dropped_area_out=dropped_area_flat,
        ):
            if rp.layer_name in flat_mom_layers:
                mom_polys.append(rp)
            else:
                global_rects.append(rp)

    # Fast 2D grid spatial hashing + Union-Find to cluster overlapping/adjacent (<1.2 um) MOM polygons
    n_m = len(mom_polys)
    parent = list(range(n_m))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    bin_sz = 4.0  # um
    tol = 1.2     # um
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i, r in enumerate(mom_polys):
        ix0 = int(math.floor((r.x0 - tol) / bin_sz))
        ix1 = int(math.floor((r.x1 + tol) / bin_sz))
        iy0 = int(math.floor((r.y0 - tol) / bin_sz))
        iy1 = int(math.floor((r.y1 + tol) / bin_sz))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for j in grid[(ix, iy)]:
                    rj = mom_polys[j]
                    if not (r.x1 + tol < rj.x0 or rj.x1 + tol < r.x0 or r.y1 + tol < rj.y0 or rj.y1 + tol < r.y0):
                        union(i, j)
                grid[(ix, iy)].append(i)

    clusters: Dict[int, List[RectPoly]] = defaultdict(list)
    for i, r in enumerate(mom_polys):
        clusters[find(i)].append(r)

    archetypes = {}
    hash_to_aid = {}
    instances = []
    inst_id = 0
    for cid, crects in clusters.items():
        n_ly = len({r.layer_name for r in crects if r.layer_name in metal_names})
        if len(crects) < 20 or n_ly < 3:
            global_rects.extend(crects)
            continue
        xs = [r.x0 for r in crects] + [r.x1 for r in crects]
        ys = [r.y0 for r in crects] + [r.y1 for r in crects]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        centered = [
            RectPoly(
                r.layer_name, r.x0 - cx, r.y0 - cy, r.x1 - cx, r.y1 - cy,
                via_count=r.via_count, raw_via_area_um2=r.raw_via_area_um2,
            )
            for r in crects
        ]
        chash, irot, imx, canon_rects = _canonicalize_cluster(centered)
        if chash not in hash_to_aid:
            aid = f"ARCH_{len(hash_to_aid)}"
            hash_to_aid[chash] = aid
            cxs = [r.x0 for r in canon_rects] + [r.x1 for r in canon_rects]
            cys = [r.y0 for r in canon_rects] + [r.y1 for r in canon_rects]
            tp, tn = _extract_cell_taps(canon_rects, metals_high_to_low, pp=pp)
            layers_used = tuple(sorted({r.layer_name for r in canon_rects}))
            archetypes[aid] = DiscoveredArchetype(
                arch_id=aid, canonical_hash=chash, rects=canon_rects,
                bbox_um=(min(cxs), min(cys), max(cxs), max(cys)),
                tap_pos_local=tp, tap_neg_local=tn,
                n_polys=len(canon_rects), n_layers=len(layers_used),
                layers_used=layers_used,
            )
        aid = hash_to_aid[chash]
        arch = archetypes[aid]
        tpg = _apply_inst_transform(arch.tap_pos_local, cx, cy, irot, imx)
        tng = _apply_inst_transform(arch.tap_neg_local, cx, cy, irot, imx)
        instances.append(DiscoveredInstance(
            inst_id=inst_id, arch_id=aid, center_um=(cx, cy),
            rot_deg=irot, mirror_x=imx,
            tap_pos_global=tpg, tap_neg_global=tng,
        ))
        inst_id += 1

    instances.sort(key=lambda it: (round(it.center_um[1], 1), round(it.center_um[0], 1)))
    for k, it in enumerate(instances):
        it.inst_id = k

    dropped_flat_um2 = round(float(sum(dropped_area_flat)), 4)
    if nonrect_polys_flat:
        nr_area = sum(abs(float(p.area())) for _, p in nonrect_polys_flat)
        disc_warnings_flat.append(
            f"DISCOVERY_NONRECT_STAIRCASE: {len(nonrect_polys_flat)} non-rectangular polygon(s) "
            f"(area={nr_area:.2f} um^2, dropped_area={dropped_flat_um2:.4f} um^2) inscribed-staircased into global_rects."
        )
    return DiscoveryResult(
        "flattened", archetypes, instances, global_rects, labels, time.time() - t0,
        nonrect_polygons=nonrect_polys_flat, dropped_nonrect_area_um2=dropped_flat_um2, warnings=disc_warnings_flat,
    )
