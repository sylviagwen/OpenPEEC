"""
Unified OpenPEEC PEEC/MPIE Mesher (Single-Device V6.0 + Full-Chip v2.5).

Canonical geometry discretization layer for both single-device and full-chip flows:
  1. Core PEEC primitives: `ArbFilament`, `SurfacePanel`, `UnitCellMesh`, `prepare_panel_arrays`
  2. Single-device V6.0 arbitrary-polygon GDS mesher (`build_gds_mesh`, `validate_peec_mesh`)
  3. Full-chip Iter 2.5 MOM archetype unit-cell mesher (`build_mom_archetype_mesh`)
  4. Full-chip Iter 2.5 global PDN/RF mesher (`build_global_background_mesh`, `nf_diag = 0`)
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import gdstk
import numpy as np

from .stackup import (
    ParsedProcess, ParsedConductor, ParsedVia,
    parsed_process_to_stackup_dict, parse_ohms_per_via_map,
    compute_via_resistance_ohm, lookup_via_area_table,
)
from .discovery import DiscoveredArchetype, DiscoveryResult, RectPoly


@dataclass
class SurfacePanel:
    idx: int
    node_idx: int
    center: np.ndarray  # [x, y, z] m
    u_vec: np.ndarray   # unit tangent 1 (length direction)
    v_vec: np.ndarray   # unit tangent 2 (width or height direction)
    len_u: float        # m
    len_v: float        # m
    area: float         # m^2
    z_level: float      # representative z for Sommerfeld table (m)
    is_vertical: bool

@dataclass
class ArbFilament:
    n0: int
    n1: int
    p0: np.ndarray      # m (3,)
    p1: np.ndarray      # m (3,)
    u_vec: np.ndarray   # unit vector along filament
    v_vec: np.ndarray   # unit transverse width vector
    length: float       # m
    width: float        # m
    thickness: float    # m
    resistance: float   # Ohm
    sigma: float
    is_via: bool
    is_tb_surf: bool
    is_side_surf: bool


def _nonuniform_partition(n: int, ratio: float = 2.2) -> np.ndarray:
    """Symmetric non-uniform normalized sub-widths (thinner near surfaces for skin effect)."""
    if n <= 1:
        return np.array([1.0], dtype=float)
    if n == 2:
        return np.array([0.5, 0.5], dtype=float)
    half = n // 2
    raw = [ratio ** k for k in range(half)]
    if n % 2 == 1:
        weights = raw + [ratio ** half] + raw[::-1]
    else:
        weights = raw + raw[::-1]
    w = np.array(weights, dtype=float)
    return w / np.sum(w)


def _miter_offset_points(pts: np.ndarray, offset: float) -> np.ndarray:
    """Compute exact miter-intersected offset polyline at transverse offset eta from centerline."""
    m = len(pts)
    out = np.zeros_like(pts)
    # Segment unit vectors u_k and left-normals v_k
    segs = pts[1:] - pts[:-1]
    lens = np.linalg.norm(segs, axis=1)
    u = segs / lens[:, None]
    v = np.column_stack([-u[:, 1], u[:, 0]])

    out[0] = pts[0] + offset * v[0]
    out[-1] = pts[-1] + offset * v[-1]
    for k in range(1, m - 1):
        denom = 1.0 + float(np.dot(v[k - 1], v[k]))
        if denom < 0.05:
            out[k] = pts[k] + offset * v[k]
        else:
            out[k] = pts[k] + offset * (v[k - 1] + v[k]) / denom
    return out

def prepare_panel_arrays(panels: Sequence[SurfacePanel]):
    """Pack SurfacePanel geometry into contiguous FP64 arrays for C++/CUDA kernels."""
    centers = np.ascontiguousarray([p.center for p in panels], dtype=np.float64)
    u_vecs = np.ascontiguousarray([p.u_vec for p in panels], dtype=np.float64)
    v_vecs = np.ascontiguousarray([p.v_vec for p in panels], dtype=np.float64)
    len_u = np.ascontiguousarray([p.len_u for p in panels], dtype=np.float64)
    len_v = np.ascontiguousarray([p.len_v for p in panels], dtype=np.float64)
    return centers, u_vecs, v_vecs, len_u, len_v


# ============================================================================
# Part 1: Single-Device V6.0 Arbitrary-Polygon 2D/3D GDS Mesher
# ============================================================================
def _clean_ring(pts: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Vectorized removal of consecutive duplicate and collinear vertices from a closed 2D polygon ring."""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 3:
        return arr
    tol2 = tol * tol
    # Drop closing duplicate if present
    d0 = arr[0] - arr[-1]
    if d0[0] * d0[0] + d0[1] * d0[1] < tol2:
        arr = arr[:-1]
    if len(arr) < 3:
        return arr
    # Vectorized consecutive deduplication
    diffs = arr[1:] - arr[:-1]
    keep_d = (diffs[:, 0] * diffs[:, 0] + diffs[:, 1] * diffs[:, 1]) > tol2
    arr = arr[np.concatenate([[True], keep_d])]
    if len(arr) >= 2:
        de = arr[0] - arr[-1]
        if de[0] * de[0] + de[1] * de[1] <= tol2:
            arr = arr[:-1]
    if len(arr) < 3:
        return arr

    # Vectorized collinear vertex removal (preserving keyhole bridges by checking dot > 0.9999)
    for _ in range(16):
        if len(arr) < 3:
            break
        p_prev = np.roll(arr, 1, axis=0)
        p_next = np.roll(arr, -1, axis=0)
        v1 = arr - p_prev
        v2 = p_next - arr
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        denom = l1 * l2
        short = (l1 < tol) | (l2 < tol)
        safe_d = np.where(short, 1.0, denom)
        cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]) / safe_d
        dot = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / safe_d
        drop = short | ((cross < 1e-5) & (dot > 0.9999))
        if not np.any(drop):
            break
        arr = arr[~drop]
    return arr


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    return pts[::-1].copy() if _signed_area(pts) < 0.0 else pts


def _is_manhattan(pts: np.ndarray, tol_sin: float = 1e-3) -> bool:
    """True iff every edge of polygon is horizontal (0 deg) or vertical (90 deg)."""
    n = len(pts)
    if n < 3:
        return False
    dp = np.roll(pts, -1, axis=0) - pts
    lens = np.linalg.norm(dp, axis=1)
    valid = lens > 1e-6
    if not np.any(valid):
        return False
    dx = np.abs(dp[valid, 0]) / lens[valid]
    dy = np.abs(dp[valid, 1]) / lens[valid]
    return bool(np.all((dx < tol_sin) | (dy < tol_sin)))


def _cluster_coords(vals: Sequence[float], tol: float = 0.02) -> np.ndarray:
    """Sort and merge coordinates closer than tol (um)."""
    if not vals:
        return np.empty(0, dtype=np.float64)
    s = np.sort(np.asarray(vals, dtype=np.float64))
    out = [float(s[0])]
    for v in s[1:]:
        if v - out[-1] > tol:
            out.append(float(v))
    return np.asarray(out, dtype=np.float64)


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray, float]:
    """Return (dist, closest_point, t in [0,1]) from 2D point p to segment [a, b]."""
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-18:
        return float(np.linalg.norm(p - a)), a.copy(), 0.0
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / l2)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), proj, t


def _estimate_island_width_um(poly: gdstk.Polygon) -> float:
    """Estimate characteristic trace/plate width (um): 2*Area/Perim for traces/spirals, min(bx,by) for solid plates."""
    area = abs(float(poly.area()))
    perim = float(poly.perimeter())
    bb = poly.bounding_box()
    if bb is None or perim < 1e-9:
        return 4.0
    bx = abs(bb[1][0] - bb[0][0])
    by = abs(bb[1][1] - bb[0][1])
    fill = area / max(bx * by, 1e-12)
    w_est = 2.0 * area / perim
    # Pure axis-aligned rectangle (fill > 0.985) or solid wide plate -> exact width is min(bx, by)
    # (avoids 2*A/P underestimating rectangular trace widths by W/(L+W) during rsh_table lookup!)
    if fill > 0.985 or (fill > 0.72 and max(bx, by) < 2.5 * min(bx, by)):
        return max(0.08, min(bx, by))
    return max(0.08, min(min(bx, by), w_est))


def _estimate_per_island_spacings_um(polys: List[gdstk.Polygon], default_isolated_um: float = 5.0) -> List[float]:
    """Compute per-island nearest-neighbor spacing (um) on a layer (vectorized O(N^2) bbox check)."""
    n = len(polys)
    if n < 2:
        return [float(default_isolated_um)] * n
    bbs = np.empty((n, 4), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for i, p in enumerate(polys):
        bb = p.bounding_box()
        if bb is not None:
            bbs[i] = (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
            valid[i] = True
    out = [float(default_isolated_um)] * n
    if n <= 4000:
        for i in range(n):
            if not valid[i]:
                continue
            gx = np.maximum(0.0, np.maximum(bbs[i, 0] - bbs[:, 2], bbs[:, 0] - bbs[i, 2]))
            gy = np.maximum(0.0, np.maximum(bbs[i, 1] - bbs[:, 3], bbs[:, 1] - bbs[i, 3]))
            g = np.hypot(gx, gy)
            g[i] = 1e9
            g[~valid] = 1e9
            pos = g[g > 1e-4]
            if len(pos) > 0:
                mn = float(np.min(pos))
                out[i] = mn if mn < 100.0 else float(default_isolated_um)
    else:
        g_layer = _estimate_layer_spacing_um(polys)
        out = [float(g_layer)] * n
    return out


def _estimate_layer_spacing_um(polys: List[gdstk.Polygon]) -> float:
    """Fast estimate of minimum edge-to-edge neighbor spacing (um) on a layer."""
    if len(polys) < 2:
        return 3.0
    bbs = [p.bounding_box() for p in polys]
    min_gap = 1e9
    for i in range(len(bbs)):
        if bbs[i] is None:
            continue
        ax0, ay0 = bbs[i][0]
        ax1, ay1 = bbs[i][1]
        for j in range(i + 1, len(bbs)):
            if bbs[j] is None:
                continue
            bx0, by0 = bbs[j][0]
            bx1, by1 = bbs[j][1]
            gx = max(0.0, max(ax0 - bx1, bx0 - ax1))
            gy = max(0.0, max(ay0 - by1, by0 - ay1))
            g = math.hypot(gx, gy)
            if 1e-4 < g < min_gap:
                min_gap = g
    return float(min_gap) if min_gap < 100.0 else 3.0


def compute_skin_lane_ratio(
    width_um: float,
    delta_um: float,
    n_lanes: int,
    base_ratio: float = 2.2,
) -> float:
    """First-principles delta(f_max)-anchored horizontal transverse lane grading ratio (dual of _skin_z_ratio)."""
    if n_lanes < 3 or delta_um <= 0.0 or width_um <= 1.5 or width_um < 3.0 * delta_um:
        return float(base_ratio)
    target_frac = min(0.42 / max(n_lanes / 2.0, 1.0), max(0.04, (2.0 * delta_um) / width_um))
    r_max = 2.85 if n_lanes >= 5 else 2.65
    lo_r, hi_r = max(1.8, float(base_ratio)), max(r_max, float(base_ratio))
    if float(_nonuniform_partition(n_lanes, ratio=lo_r)[0]) <= target_frac:
        return lo_r
    for _ in range(20):
        mid_r = 0.5 * (lo_r + hi_r)
        if float(_nonuniform_partition(n_lanes, ratio=mid_r)[0]) > target_frac:
            lo_r = mid_r
        else:
            hi_r = mid_r
    return hi_r


def _refine_interval_1d(
    a: float,
    b: float,
    exp_left: bool,
    exp_right: bool,
    max_seg_um: float,
    n_lanes: int,
    adaptive_lanes: bool,
    min_cell_um: float = 0.08,
    lane_ratio: float = 2.2,
    rf_arm: bool = False,
) -> List[float]:
    """
    Subdivide 1D interval [a, b] into interior coordinates (strictly between a and b).
    - Narrow trace widths exposed on both sides -> exact `_nonuniform_partition(n_eff, ratio)` skin lanes!
    - Wide plates / long spans -> thin refined edge strips on exposed sides + uniform interior <= max_seg_um.
    """
    d = b - a
    if d <= 2.0 * min_cell_um:
        return []

    # Narrow trace / RF microstrip exposed on BOTH sides (allow up to 32 um for RF traces)
    if exp_left and exp_right and d <= (max(2.2 * max_seg_um, 32.0) if rf_arm else 2.2 * max_seg_um):
        if d <= 0.35:
            return []
        if d <= 0.85:
            n_eff = min(2, max(1, n_lanes))
        elif adaptive_lanes:
            if d < 1.8:
                n_eff = min(2, n_lanes)
            elif rf_arm and d >= 8.0 and n_lanes >= 3:
                n_eff = max(n_lanes, 5)
            elif rf_arm and d >= 2.8:
                n_eff = max(n_lanes, 4)
            elif d >= 3.5:
                n_eff = max(n_lanes, 3)
            else:
                n_eff = n_lanes
        else:
            n_eff = n_lanes
        if n_eff <= 1:
            return []
        eff_ratio = lane_ratio if n_eff >= 3 else 2.2
        fracs = _nonuniform_partition(n_eff, ratio=eff_ratio)
        # Ensure smallest lane >= min_cell_um
        if float(np.min(fracs)) * d < min_cell_um:
            n_eff = max(1, int(d / max(min_cell_um * 1.5, 0.12)))
            if n_eff <= 1:
                return []
            fracs = _nonuniform_partition(n_eff, ratio=2.2)
        cum = np.cumsum(fracs)[:-1]
        return [float(a + f * d) for f in cum]

    # General span (long trace leg or wide plate)
    # Place refined skin-edge strip on exposed sides when interval is wide enough
    cuts: List[float] = []
    lo, hi = a, b
    edge_target = min(0.20 * d, max(0.8, 0.22 * max_seg_um))
    if d > 2.5 * max_seg_um or (d > max_seg_um and (exp_left or exp_right)):
        if exp_left and edge_target >= min_cell_um and (hi - lo) > 2.5 * edge_target:
            lo = a + edge_target
            cuts.append(lo)
        if exp_right and edge_target >= min_cell_um and (hi - lo) > 2.5 * edge_target:
            hi = b - edge_target
            cuts.append(hi)

    span = hi - lo
    if span > max_seg_um * 1.05:
        n_sub = max(2, int(math.ceil(span / max_seg_um)))
        for k in range(1, n_sub):
            cuts.append(lo + span * (k / n_sub))

    cuts.sort()
    return cuts


# ============================================================================
# Island Mesh Record (for port attachment & cross-layer via connection)
# ============================================================================

@dataclass
class _CellNodeRecord:
    layer: str
    xy_um: np.ndarray        # (2,) cell center in um
    dx_um: float
    dy_um: float
    z_nodes: List[int]       # node IDs per z-slice (length nz_nodes: 0=bottom .. -1=top)
    bot_node: int
    top_node: int
    mid_node: int
    exposed_edges: Tuple[bool, bool, bool, bool]  # (left, right, bot, top)


@dataclass
class _IslandData:
    layer: str
    cond: ParsedConductor
    poly: gdstk.Polygon
    tier: str
    cells: List[_CellNodeRecord]
    # For Tier 1 Manhattan grid: direct lookup + grid arrays
    xs: Optional[np.ndarray] = None
    ys: Optional[np.ndarray] = None
    active: Optional[np.ndarray] = None
    node_grid: Optional[np.ndarray] = None  # shape (nx, ny, nz_nodes), -1 where inactive
    t_centers: Optional[np.ndarray] = None
    t_edges: Optional[np.ndarray] = None
    sigma: float = 3.0e7
    use_3d_z: bool = True
    # For Tier 2A strip: endpoint records [(end_xy_um, u_in_2d, lane_nodes_2d, lane_fracs, w_um)]
    strip_ends: Optional[List[dict]] = None
    # For Tier 1B block-structured local-arm + 2D-corner Manhattan mesh
    blocks: Optional[List[dict]] = None
    # Parent merged GDS polygon ID (scopes same-layer cut-seam stitching strictly to sibling sub-polygons!)
    parent_poly_id: int = -1


# ============================================================================
# Tier 2A: Exact Parallel-Edge Strip Extractor (45-deg octagons & angled arms)
# ============================================================================

def _try_extract_constant_width_strip(pts_ccw: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """
    Detect if a clean CCW non-Manhattan polygon is an open constant-width mitered polyline
    (e.g., 45-deg octagonal spiral inductor, 45-deg balun winding, 45-deg bent trace).
    Returns (centerline_pts_um, width_um) if exact reconstruction matches area within 2.5%,
    else None (caller falls through to Tier 2B general cut-cell mesher).
    """
    n = len(pts_ccw)
    if n < 4 or (n % 2) != 0:
        return None
    poly_area = abs(_signed_area(pts_ccw))
    if poly_area < 1e-6:
        return None

    # Compute edge vectors, lengths, unit directions
    edges = np.roll(pts_ccw, -1, axis=0) - pts_ccw
    lens = np.linalg.norm(edges, axis=1)
    if np.any(lens < 1e-5):
        return None
    u = edges / lens[:, None]

    # Candidate end-cap edges: edges perpendicular to BOTH adjacent edges (|u_prev . u_i| < 0.02 and |u_i . u_next| < 0.02)
    caps = []
    for i in range(n):
        u_prev = u[(i - 1) % n]
        u_cur = u[i]
        u_next = u[(i + 1) % n]
        if abs(float(np.dot(u_prev, u_cur))) < 0.03 and abs(float(np.dot(u_cur, u_next))) < 0.03:
            # Also check prev & next edges are anti-parallel!
            if float(np.dot(u_prev, u_next)) < -0.98:
                caps.append(i)

    if len(caps) < 2:
        return None

    # Try pairs of caps separated by exactly half the vertex ring (n // 2)
    half = n // 2
    for c0 in caps:
        c1 = (c0 + half) % n
        if c1 not in caps:
            continue
        w0, w1 = float(lens[c0]), float(lens[c1])
        if abs(w0 - w1) / max(w0, w1, 1e-9) > 0.06:
            continue

        # Walk forward along side A: vertices (c0+1), (c0+2), ..., c1
        # Walk backward along side B: vertices c0, (c0-1), ..., (c1+1)
        m_pts = half
        side_a = np.array([pts_ccw[(c0 + 1 + k) % n] for k in range(m_pts)], dtype=np.float64)
        side_b = np.array([pts_ccw[(c0 - k) % n] for k in range(m_pts)], dtype=np.float64)

        # Verify each pair of opposite edges is parallel and separated by nearly constant width
        ok = True
        d_perps = []
        seg_ws = []
        for k in range(m_pts - 1):
            ea = side_a[k + 1] - side_a[k]
            eb = side_b[k + 1] - side_b[k]
            la = float(np.linalg.norm(ea))
            lb = float(np.linalg.norm(eb))
            if la < 1e-5 or lb < 1e-5:
                ok = False
                break
            ua = ea / la
            ub = eb / lb
            if float(np.dot(ua, ub)) < 0.995:
                ok = False
                break
            d_perp = abs(ua[0] * (side_b[k, 1] - side_a[k, 1]) - ua[1] * (side_b[k, 0] - side_a[k, 0]))
            d_perps.append(d_perp)
            seg_ws.append(0.5 * (la + lb))
        if not ok or not d_perps:
            continue
        w = float(np.sum(np.array(d_perps) * np.array(seg_ws)) / max(float(np.sum(seg_ws)), 1e-9))
        if any(abs(dp - w) / max(w, 1e-9) > 0.085 for dp in d_perps) or abs(0.5 * (w0 + w1) - w) / max(w, 1e-9) > 0.085:
            continue

        centerline = 0.5 * (side_a + side_b)
        fp = gdstk.FlexPath(centerline.tolist(), w, joins="miter", ends="flush")
        rec_polys = fp.to_polygons()
        rec_area = sum(abs(float(p.area())) for p in rec_polys)
        if abs(rec_area - poly_area) / poly_area > 0.06:
            continue
        xor_res = gdstk.boolean([gdstk.Polygon(pts_ccw)], rec_polys, "xor", precision=1e-4)
        xor_area = sum(abs(float(p.area())) for p in xor_res)
        if xor_area / poly_area > 0.07:
            continue
        return centerline, w

    return None


# ============================================================================
# Core GDS -> PEEC Mesh Builder
# ============================================================================

# ============================================================================
# Tier 1B: Block-Structured Local Per-Arm + 2D Corner Junction Decomposer
# ============================================================================

def _wide_via_subcuts(v0: float, v1: float, step_um: float = 3.8, max_sub: int = 4) -> List[float]:
    """Return matched 1D sub-grid coordinates across a wide via footprint [v0, v1]."""
    span = v1 - v0
    if span <= 1.25 * step_um or span > 35.0:
        return [v0, v1]
    n_sub = min(max_sub, max(2, int(math.ceil(span / max(step_um, 1.5)))))
    return [v0 + span * (k / n_sub) for k in range(n_sub + 1)]


def _try_decompose_manhattan_blocks(
    poly: gdstk.Polygon,
    pts_clean: np.ndarray,
    w_est: float,
    max_seg_eff: float,
    n_lanes: int,
    adaptive_lanes: bool,
    min_cell: float,
    layer_vboxes: List[Tuple[float, float, float, float]],
    min_mim_gap: float,
    lane_ratio: float = 2.2,
    rf_arm: bool = False,
    layer_port_xys: Optional[List[Tuple[float, float]]] = None,
) -> Optional[dict]:
    """
    Decompose a multi-turn / bent Manhattan polygon (spirals, meanders, windings)
    into conforming rectangular blocks:
      - Straight horizontal/vertical arms ('H'/'V') meshed locally along their axis
        without projecting inner-turn skin-lane cuts across outer turns!
      - Exact 2D corner / junction squares ('J') meshed with full n_lanes x n_lanes
        2D skin grids that conform 1-to-1 with every adjoining arm interface.
    Returns None (clean fallback to Global Tier 1 Manhattan) for single rectangles,
    wide plates, slotted planes, ultra-thin MIM plates, or non-conforming junctions.
    """
    if min_mim_gap <= 0.15 or len(pts_clean) < 6:
        return None
    poly_area = abs(float(poly.area()))
    if poly_area < 1e-6:
        return None

    snap_tol = max(0.015, min(0.04, 0.12 * w_est))
    cx = _cluster_coords(list(pts_clean[:, 0]), tol=snap_tol)
    cy = _cluster_coords(list(pts_clean[:, 1]), tol=snap_tol)
    if len(cx) < 3 or len(cy) < 3:
        return None

    ncx, ncy = len(cx) - 1, len(cy) - 1
    c_xm = 0.5 * (cx[:-1] + cx[1:])
    c_ym = 0.5 * (cy[:-1] + cy[1:])
    gx_c, gy_c = np.meshgrid(c_xm, c_ym, indexing="ij")
    c_pts = np.column_stack([gx_c.ravel(), gy_c.ravel()])
    c_act = np.asarray(gdstk.inside(c_pts, [poly]), dtype=bool).reshape(ncx, ncy)
    if not np.any(c_act):
        return None

    # Verify coarse grid matches polygon area exactly (rejects polygons with subtle holes/steps)
    dx_c = cx[1:] - cx[:-1]
    dy_c = cy[1:] - cy[:-1]
    coarse_area = float(np.sum(np.outer(dx_c, dy_c)[c_act]))
    if abs(coarse_area - poly_area) / poly_area > 2e-3:
        return None

    # Classify coarse cells into pure-H arm, pure-V arm, or 2D Junction/Corner ('J')
    is_junc = np.zeros((ncx, ncy), dtype=bool)
    is_h_arm = np.zeros((ncx, ncy), dtype=bool)
    is_v_arm = np.zeros((ncx, ncy), dtype=bool)
    for ix in range(ncx):
        for iy in range(ncy):
            if not c_act[ix, iy]:
                continue
            has_l = ix > 0 and bool(c_act[ix - 1, iy])
            has_r = ix + 1 < ncx and bool(c_act[ix + 1, iy])
            has_d = iy > 0 and bool(c_act[ix, iy - 1])
            has_u = iy + 1 < ncy and bool(c_act[ix, iy + 1])
            has_h = has_l or has_r
            has_v = has_d or has_u
            if (has_h and has_v) or (not has_h and not has_v):
                # Reject wide junction/plate blocks (keep wide plates on Global Tier 1)
                if dx_c[ix] > 2.2 * max_seg_eff or dy_c[iy] > 2.2 * max_seg_eff:
                    return None
                is_junc[ix, iy] = True
            elif has_h:
                if dy_c[iy] > 2.2 * max_seg_eff:
                    return None
                is_h_arm[ix, iy] = True
            else:
                if dx_c[ix] > 2.2 * max_seg_eff:
                    return None
                is_v_arm[ix, iy] = True

    if not np.any(is_h_arm) and not np.any(is_v_arm):
        return None

    # Merge contiguous pure-H runs along x and pure-V runs along y into rectangular blocks
    blocks: List[dict] = []
    cell_to_bid: Dict[Tuple[int, int], int] = {}

    for iy in range(ncy):
        ix = 0
        while ix < ncx:
            if is_h_arm[ix, iy]:
                i0 = ix
                while ix < ncx and is_h_arm[ix, iy]:
                    ix += 1
                i1 = ix - 1
                bid = len(blocks)
                ccells = [(k, iy) for k in range(i0, i1 + 1)]
                for cc in ccells:
                    cell_to_bid[cc] = bid
                blocks.append({
                    "bid": bid, "kind": "H",
                    "x0": float(cx[i0]), "x1": float(cx[i1 + 1]),
                    "y0": float(cy[iy]), "y1": float(cy[iy + 1]),
                    "coarse_cells": ccells,
                    "has_L": False, "has_R": False, "has_B": False, "has_T": False,
                })
            else:
                ix += 1

    for ix in range(ncx):
        iy = 0
        while iy < ncy:
            if is_v_arm[ix, iy]:
                j0 = iy
                while iy < ncy and is_v_arm[ix, iy]:
                    iy += 1
                j1 = iy - 1
                bid = len(blocks)
                ccells = [(ix, k) for k in range(j0, j1 + 1)]
                for cc in ccells:
                    cell_to_bid[cc] = bid
                blocks.append({
                    "bid": bid, "kind": "V",
                    "x0": float(cx[ix]), "x1": float(cx[ix + 1]),
                    "y0": float(cy[j0]), "y1": float(cy[j1 + 1]),
                    "coarse_cells": ccells,
                    "has_L": False, "has_R": False, "has_B": False, "has_T": False,
                })
            else:
                iy += 1

    for ix in range(ncx):
        for iy in range(ncy):
            if is_junc[ix, iy]:
                bid = len(blocks)
                cell_to_bid[(ix, iy)] = bid
                blocks.append({
                    "bid": bid, "kind": "J",
                    "x0": float(cx[ix]), "x1": float(cx[ix + 1]),
                    "y0": float(cy[iy]), "y1": float(cy[iy + 1]),
                    "coarse_cells": [(ix, iy)],
                    "has_L": False, "has_R": False, "has_B": False, "has_T": False,
                })

    if len(cell_to_bid) != int(np.sum(c_act)):
        return None

    # Local 1D partition helpers
    def _lane_axis(a: float, b: float) -> np.ndarray:
        cuts = _refine_interval_1d(
            a, b, True, True, max_seg_eff, n_lanes, adaptive_lanes,
            min_cell_um=min_cell, lane_ratio=lane_ratio, rf_arm=rf_arm,
        )
        return _cluster_coords([a] + cuts + [b], tol=0.008)

    def _long_axis(a: float, b: float, extra_cuts: List[float]) -> np.ndarray:
        anchors = [a, b]
        for v in extra_cuts:
            if a + 0.35 < v < b - 0.35:
                anchors.append(v)
        anchors = list(_cluster_coords(anchors, tol=0.15))
        pts_out = [anchors[0]]
        for k in range(len(anchors) - 1):
            sa, sb = anchors[k], anchors[k + 1]
            span = sb - sa
            if span > max_seg_eff * 1.05:
                nsub = max(2, int(math.ceil(span / max_seg_eff)))
                for m in range(1, nsub):
                    pts_out.append(sa + span * (m / nsub))
            pts_out.append(sb)
        return _cluster_coords(pts_out, tol=0.008)

    # Build local conforming (xs, ys) for each block
    for B in blocks:
        x0, x1, y0, y1 = B["x0"], B["x1"], B["y0"], B["y1"]
        # Collect local via boxes overlapping this block
        b_vias = []
        for (vx0, vy0, vx1, vy1) in layer_vboxes:
            if vx1 > x0 + 0.05 and vx0 < x1 - 0.05 and vy1 > y0 + 0.05 and vy0 < y1 - 0.05:
                b_vias.append((vx0, vy0, vx1, vy1))
        B["local_vias"] = b_vias
        b_ports = []
        if layer_port_xys:
            for (px, py) in layer_port_xys:
                if x0 - 0.6 <= px <= x1 + 0.6 and y0 - 0.6 <= py <= y1 + 0.6:
                    b_ports.append((px, py))
        B["local_ports"] = b_ports

        _vstep_1b = min(max_seg_eff, 3.8)
        if B["kind"] == "H":
            B["ys"] = _lane_axis(y0, y1)
            vcuts = []
            for (vx0, _, vx1, _) in b_vias:
                vcuts.extend(_wide_via_subcuts(max(x0, vx0), min(x1, vx1), _vstep_1b))
            for (px, _py) in b_ports:
                if x0 + 0.35 < px < x1 - 0.35:
                    vcuts.extend([px - 1.0, px + 1.0])
            B["xs"] = _long_axis(x0, x1, vcuts)
        elif B["kind"] == "V":
            B["xs"] = _lane_axis(x0, x1)
            vcuts = []
            for (_, vy0, _, vy1) in b_vias:
                vcuts.extend(_wide_via_subcuts(max(y0, vy0), min(y1, vy1), _vstep_1b))
            for (_px, py) in b_ports:
                if y0 + 0.35 < py < y1 - 0.35:
                    vcuts.extend([py - 1.0, py + 1.0])
            B["ys"] = _long_axis(y0, y1, vcuts)
        else:  # 'J' 2D corner/junction square
            B["xs"] = _lane_axis(x0, x1)
            B["ys"] = _lane_axis(y0, y1)
        if len(B["xs"]) < 2 or len(B["ys"]) < 2:
            return None

    # Discover all cross-block interfaces and strictly enforce 1-to-1 conformance
    interfaces_x: List[Tuple[int, int]] = []
    interfaces_y: List[Tuple[int, int]] = []
    seen_ix, seen_iy = set(), set()

    for (ix, iy), b1 in cell_to_bid.items():
        if (ix + 1, iy) in cell_to_bid:
            b2 = cell_to_bid[(ix + 1, iy)]
            if b1 != b2 and (b1, b2) not in seen_ix:
                seen_ix.add((b1, b2))
                B1, B2 = blocks[b1], blocks[b2]
                if (
                    abs(B1["y0"] - B2["y0"]) > 1e-3
                    or abs(B1["y1"] - B2["y1"]) > 1e-3
                    or len(B1["ys"]) != len(B2["ys"])
                    or not np.allclose(B1["ys"], B2["ys"], atol=2e-3)
                ):
                    return None
                B1["has_R"] = True
                B2["has_L"] = True
                interfaces_x.append((b1, b2))
        if (ix, iy + 1) in cell_to_bid:
            b2 = cell_to_bid[(ix, iy + 1)]
            if b1 != b2 and (b1, b2) not in seen_iy:
                seen_iy.add((b1, b2))
                B1, B2 = blocks[b1], blocks[b2]
                if (
                    abs(B1["x0"] - B2["x0"]) > 1e-3
                    or abs(B1["x1"] - B2["x1"]) > 1e-3
                    or len(B1["xs"]) != len(B2["xs"])
                    or not np.allclose(B1["xs"], B2["xs"], atol=2e-3)
                ):
                    return None
                B1["has_T"] = True
                B2["has_B"] = True
                interfaces_y.append((b1, b2))

    # Require meaningful reduction vs global projection (prevents overhead on trivial shapes)
    n_local_cells = sum((len(B["xs"]) - 1) * (len(B["ys"]) - 1) for B in blocks)
    # Estimate global cell count from coarse grid refined along both axes
    est_gx = sum(max(1, len(_lane_axis(cx[i], cx[i + 1])) - 1) for i in range(ncx) if np.any(c_act[i, :]))
    est_gy = sum(max(1, len(_lane_axis(cy[j], cy[j + 1])) - 1) for j in range(ncy) if np.any(c_act[:, j]))
    est_global_cells = max(1, int(est_gx * est_gy * (coarse_area / max((cx[-1] - cx[0]) * (cy[-1] - cy[0]), 1e-9))))
    if n_local_cells >= 0.90 * est_global_cells and len(blocks) < 5:
        return None

    return {
        "blocks": blocks,
        "interfaces_x": interfaces_x,
        "interfaces_y": interfaces_y,
        "n_local_cells": n_local_cells,
    }


# ============================================================================
# Tier 2A Pre-Splitter: T-Junction & End-Pad Decomposition for Angled Strips
# ============================================================================

def _ray_segment_intersect(
    orig: np.ndarray, rdir: np.ndarray, a: np.ndarray, b: np.ndarray
) -> Optional[Tuple[float, float, np.ndarray]]:
    """Intersect ray orig + t*rdir (t > 1e-4) with segment a + s*(b - a) (s in [0, 1])."""
    ab = b - a
    denom = rdir[0] * ab[1] - rdir[1] * ab[0]
    if abs(denom) < 1e-10:
        return None
    ao = a - orig
    t = (ao[0] * ab[1] - ao[1] * ab[0]) / denom
    s = (ao[0] * rdir[1] - ao[1] * rdir[0]) / denom
    if t > 1e-4 and -1e-4 <= s <= 1.0 + 1e-4:
        s_clamped = max(0.0, min(1.0, float(s)))
        return float(t), s_clamped, orig + t * rdir
    return None


def _is_clean_tier1_or_2a(pts_ccw: np.ndarray) -> bool:
    if len(pts_ccw) < 3:
        return False
    if _is_manhattan(pts_ccw):
        return True
    return _try_extract_constant_width_strip(pts_ccw) is not None


def _split_polygon_t_junctions(
    poly: gdstk.Polygon, w_est: float, max_depth: int = 6, min_clean_frac: float = 0.85
) -> Tuple[List[gdstk.Polygon], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Recursively decompose a non-Manhattan polygon that fails Tier 2A strip extraction
    (e.g. a 45-deg octagonal balun coil with a center-tap T-branch or end via-pad step)
    into clean Tier 1 Manhattan + Tier 2A angled_strip sub-polygons + watertight cut seams.
    If splitting cannot reduce cut-cell fallback area, returns ([poly], []) unchanged.
    """
    pts0 = _ensure_ccw(_clean_ring(np.asarray(poly.points, dtype=np.float64), tol=1e-4))
    if len(pts0) < 6 or _is_clean_tier1_or_2a(pts0):
        return [poly], []

    def _has_keyhole_slit(ring: np.ndarray) -> bool:
        # Detect GDS hole-connecting zero-width keyhole slits: repeated vertex OR anti-parallel overlapping collinear edges
        nr = len(ring)
        for ii in range(nr):
            pi = ring[ii]
            for jj in range(ii + 2, nr):
                if ii == 0 and jj == nr - 1:
                    continue
                if abs(pi[0] - ring[jj][0]) < 1e-3 and abs(pi[1] - ring[jj][1]) < 1e-3:
                    return True
        for ii in range(nr):
            a0, a1 = ring[ii], ring[(ii + 1) % nr]
            va = a1 - a0; la = float(np.linalg.norm(va))
            if la < 1e-4:
                continue
            ua = va / la; na = np.array([-ua[1], ua[0]])
            for jj in range(ii + 2, nr):
                if ii == 0 and jj == nr - 1:
                    continue
                b0, b1 = ring[jj], ring[(jj + 1) % nr]
                vb = b1 - b0; lb = float(np.linalg.norm(vb))
                if lb < 1e-4:
                    continue
                ub = vb / lb
                if float(np.dot(ua, ub)) < -0.999 and abs(float(np.dot(b0 - a0, na))) < 1e-3:
                    s0 = float(np.dot(b1 - a0, ua)); s1 = float(np.dot(b0 - a0, ua))
                    if min(la, max(s0, s1)) - max(0.0, min(s0, s1)) > 1e-3:
                        return True
        return False

    if _has_keyhole_slit(pts0):
        return [poly], []

    area0 = abs(float(poly.area()))
    if area0 < 1e-3:
        return [poly], []

    def _recurse(cur_poly: gdstk.Polygon, depth: int) -> Tuple[List[gdstk.Polygon], List[Tuple[np.ndarray, np.ndarray]]]:
        pts = _ensure_ccw(_clean_ring(np.asarray(cur_poly.points, dtype=np.float64), tol=1e-4))
        n = len(pts)
        if depth <= 0 or n < 6 or _is_clean_tier1_or_2a(pts):
            return [cur_poly], []

        cur_area = abs(float(cur_poly.area()))
        # Identify reflex vertices (CCW ring -> cross(e_in, e_out) < 0)
        u_in = np.zeros((n, 2), dtype=np.float64)
        u_out = np.zeros((n, 2), dtype=np.float64)
        cross_v = np.zeros(n, dtype=np.float64)
        dot_v = np.zeros(n, dtype=np.float64)
        reflex_idx = []
        for i in range(n):
            e1 = pts[i] - pts[(i - 1) % n]
            e2 = pts[(i + 1) % n] - pts[i]
            l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            u1, u2 = e1 / l1, e2 / l2
            u_in[i], u_out[i] = u1, u2
            cr = u1[0] * u2[1] - u1[1] * u2[0]
            dt = u1[0] * u2[0] + u1[1] * u2[1]
            cross_v[i], dot_v[i] = cr, dt
            if cr < -0.05:
                reflex_idx.append(i)

        if not reflex_idx:
            return [cur_poly], []

        max_cut_w = max(22.0, 4.5 * w_est)

        # Rule 1: Collinear reflex-pair T-branch cut (works at 0/90/45 deg!)
        best_r1 = None
        for i in reflex_idx:
            for j in reflex_idx:
                if i == j:
                    continue
                # Incoming edge into i and outgoing edge from j must be collinear & same-direction
                if float(np.dot(u_in[i], u_out[j])) < 0.996:
                    continue
                d = pts[j] - pts[i]
                L = float(np.linalg.norm(d))
                if not (0.02 <= L <= max_cut_w):
                    continue
                ud = d / L
                if float(np.dot(ud, u_in[i])) < 0.996:
                    continue
                if abs(ud[0] * u_in[i][1] - ud[1] * u_in[i][0]) > 0.02:
                    continue
                # Midpoint must lie inside or on boundary of polygon
                mid = 0.5 * (pts[i] + pts[j])
                # Build the two split rings
                if i < j:
                    r_a = pts[i:j + 1]
                    r_b = np.vstack([pts[j:], pts[:i + 1]])
                else:
                    r_a = np.vstack([pts[i:], pts[:j + 1]])
                    r_b = pts[j:i + 1]
                r_a = _clean_ring(r_a, tol=1e-4)
                r_b = _clean_ring(r_b, tol=1e-4)
                if len(r_a) < 3 or len(r_b) < 3:
                    continue
                pa, pb = gdstk.Polygon(r_a), gdstk.Polygon(r_b)
                aa, ab = abs(float(pa.area())), abs(float(pb.area()))
                if aa < 0.25 or ab < 0.25:
                    continue
                if abs((aa + ab) - cur_area) / max(cur_area, 1e-9) > 5e-3:
                    continue
                # Verify disjointness (overlap area negligible)
                ov = gdstk.boolean([pa], [pb], "and", precision=1e-4)
                if sum(abs(float(q.area())) for q in ov) > 0.02 * min(aa, ab):
                    continue
                # Score: prefer shorter clean T-mouth cut
                if best_r1 is None or L < best_r1[0]:
                    best_r1 = (L, pa, pb, pts[i].copy(), pts[j].copy())

        if best_r1 is not None:
            _, pa, pb, sa, sb = best_r1
            ps_a, cuts_a = _recurse(pa, depth - 1)
            ps_b, cuts_b = _recurse(pb, depth - 1)
            return ps_a + ps_b, [(sa, sb)] + cuts_a + cuts_b

        # Rule 2: Single -90 deg reflex ray-cut (via-pad ear / step-width overhang)
        best_r2 = None
        for i in reflex_idx:
            if abs(dot_v[i]) > 0.08 or cross_v[i] > -0.95:
                continue
            for rdir in (u_in[i], -u_out[i]):
                # Find closest intersection on any non-adjacent edge
                nearest = None
                for k in range(n):
                    if k == i or k == (i - 1) % n:
                        continue
                    hit = _ray_segment_intersect(pts[i], rdir, pts[k], pts[(k + 1) % n])
                    if hit is not None:
                        t_h, s_h, p_h = hit
                        if 0.02 <= t_h <= max_cut_w:
                            if nearest is None or t_h < nearest[0]:
                                nearest = (t_h, s_h, p_h, k)
                if nearest is None:
                    continue
                t_h, s_h, p_h, k = nearest
                mid = pts[i] + 0.5 * t_h * rdir
                if not bool(gdstk.inside([mid], [cur_poly])[0]):
                    continue

                # Construct two split rings by inserting p_h on edge (k -> k+1)
                # Walk forward from i to k (then p_h -> i) and from p_h to k+1 .. i
                chain1 = [pts[i]]
                idx = (i + 1) % n
                while True:
                    chain1.append(pts[idx])
                    if idx == k:
                        break
                    idx = (idx + 1) % n
                if float(np.linalg.norm(p_h - chain1[-1])) > 1e-4:
                    chain1.append(p_h)

                chain2 = [p_h]
                idx = (k + 1) % n
                while True:
                    if float(np.linalg.norm(pts[idx] - chain2[-1])) > 1e-4:
                        chain2.append(pts[idx])
                    if idx == i:
                        break
                    idx = (idx + 1) % n

                r_a = _clean_ring(np.asarray(chain1, dtype=np.float64), tol=1e-4)
                r_b = _clean_ring(np.asarray(chain2, dtype=np.float64), tol=1e-4)
                if len(r_a) < 3 or len(r_b) < 3:
                    continue
                pa, pb = gdstk.Polygon(r_a), gdstk.Polygon(r_b)
                aa, ab = abs(float(pa.area())), abs(float(pb.area()))
                if aa < 0.12 or ab < 0.12:
                    continue
                if abs((aa + ab) - cur_area) / max(cur_area, 1e-9) > 5e-3:
                    continue
                ov = gdstk.boolean([pa], [pb], "and", precision=1e-4)
                if sum(abs(float(q.area())) for q in ov) > 0.02 * min(aa, ab):
                    continue
                ra_ccw = _ensure_ccw(r_a)
                rb_ccw = _ensure_ccw(r_b)
                clean_a = _is_clean_tier1_or_2a(ra_ccw)
                clean_b = _is_clean_tier1_or_2a(rb_ccw)
                if not (clean_a or clean_b):
                    continue
                # Prefer cuts that make BOTH pieces clean, then shortest cut
                score = (0 if (clean_a and clean_b) else 1, t_h)
                if best_r2 is None or score < best_r2[0]:
                    best_r2 = (score, pa, pb, pts[i].copy(), p_h.copy())

        if best_r2 is not None:
            _, pa, pb, sa, sb = best_r2
            ps_a, cuts_a = _recurse(pa, depth - 1)
            ps_b, cuts_b = _recurse(pb, depth - 1)
            return ps_a + ps_b, [(sa, sb)] + cuts_a + cuts_b

        # Rule 3: General reflex perpendicular cross-cut (handles -135 deg chamfer / tapered port stubs)
        best_r3 = None
        for i in reflex_idx:
            # Inward normals to incoming & outgoing edges of CCW ring: (-uy, ux)
            cand_dirs = (
                np.array([-u_in[i][1], u_in[i][0]], dtype=np.float64),
                np.array([-u_out[i][1], u_out[i][0]], dtype=np.float64),
            )
            for rdir in cand_dirs:
                nearest = None
                for k in range(n):
                    if k == i or k == (i - 1) % n:
                        continue
                    hit = _ray_segment_intersect(pts[i], rdir, pts[k], pts[(k + 1) % n])
                    if hit is not None:
                        t_h, s_h, p_h = hit
                        if 0.02 <= t_h <= max_cut_w:
                            if nearest is None or t_h < nearest[0]:
                                nearest = (t_h, s_h, p_h, k)
                if nearest is None:
                    continue
                t_h, s_h, p_h, k = nearest
                mid = pts[i] + 0.5 * t_h * rdir
                if not bool(gdstk.inside([mid], [cur_poly])[0]):
                    continue
                chain1 = [pts[i]]
                idx = (i + 1) % n
                while True:
                    chain1.append(pts[idx])
                    if idx == k:
                        break
                    idx = (idx + 1) % n
                if float(np.linalg.norm(p_h - chain1[-1])) > 1e-4:
                    chain1.append(p_h)
                chain2 = [p_h]
                idx = (k + 1) % n
                while True:
                    if float(np.linalg.norm(pts[idx] - chain2[-1])) > 1e-4:
                        chain2.append(pts[idx])
                    if idx == i:
                        break
                    idx = (idx + 1) % n
                r_a = _clean_ring(np.asarray(chain1, dtype=np.float64), tol=1e-4)
                r_b = _clean_ring(np.asarray(chain2, dtype=np.float64), tol=1e-4)
                if len(r_a) < 3 or len(r_b) < 3:
                    continue
                pa, pb = gdstk.Polygon(r_a), gdstk.Polygon(r_b)
                aa, ab = abs(float(pa.area())), abs(float(pb.area()))
                if aa < 0.12 or ab < 0.12:
                    continue
                if abs((aa + ab) - cur_area) / max(cur_area, 1e-9) > 5e-3:
                    continue
                ov = gdstk.boolean([pa], [pb], "and", precision=1e-4)
                if sum(abs(float(q.area())) for q in ov) > 0.02 * min(aa, ab):
                    continue
                clean_a = _is_clean_tier1_or_2a(_ensure_ccw(r_a))
                clean_b = _is_clean_tier1_or_2a(_ensure_ccw(r_b))
                if not (clean_a or clean_b):
                    continue
                c_frac = ((aa if clean_a else 0.0) + (ab if clean_b else 0.0)) / max(cur_area, 1e-9)
                score = (0 if (clean_a and clean_b) else 1, -c_frac, t_h)
                if best_r3 is None or score < best_r3[0]:
                    best_r3 = (score, pa, pb, pts[i].copy(), p_h.copy())

        if best_r3 is not None:
            _, pa, pb, sa, sb = best_r3
            ps_a, cuts_a = _recurse(pa, depth - 1)
            ps_b, cuts_b = _recurse(pb, depth - 1)
            return ps_a + ps_b, [(sa, sb)] + cuts_a + cuts_b

        return [cur_poly], []

    sub_polys, cuts = _recurse(poly, max_depth)
    if len(sub_polys) <= 1:
        return [poly], []

    # Final acceptance gate: ONLY accept if the split eliminates cut-cell fallback on >= 85% of area!
    clean_area = 0.0
    for sp in sub_polys:
        sp_pts = _ensure_ccw(_clean_ring(np.asarray(sp.points, dtype=np.float64), tol=1e-4))
        if _is_clean_tier1_or_2a(sp_pts):
            clean_area += abs(float(sp.area()))
    if clean_area < min_clean_frac * area0:
        return [poly], []

    return sub_polys, cuts


def _extract_parallel_angled_strips(
    poly: gdstk.Polygon, w_est: float, max_strips: int = 8
) -> Tuple[List[gdstk.Polygon], List[Tuple[np.ndarray, np.ndarray]]]:
    """
    First-principles conformal 45-deg / arbitrary-angle strip extractor for complex
    non-Manhattan polygons (including polygons with CMP keyhole slots or mitered junctions).
    Detects anti-parallel non-Manhattan sidewall pairs, carves exact flush-cap rotated
    rectangles (guaranteed Tier 2A angled_strip) via boolean subtraction, and records
    watertight cut seams wherever a strip end-cap meets the remaining polygon pieces.
    """
    area0 = abs(float(poly.area()))
    if area0 < 1.0:
        return [poly], []
    max_strip_w = max(24.0, 4.5 * w_est)

    pending: List[gdstk.Polygon] = [poly]
    out_strips: List[gdstk.Polygon] = []
    out_rem: List[gdstk.Polygon] = []
    out_cuts: List[Tuple[np.ndarray, np.ndarray]] = []

    while pending and len(out_strips) < max_strips:
        cur = pending.pop(0)
        cur_area = abs(float(cur.area()))
        pts = _ensure_ccw(_clean_ring(np.asarray(cur.points, dtype=np.float64), tol=1e-4))
        nv = len(pts)
        if cur_area < 1.0 or nv < 5 or _is_clean_tier1_or_2a(pts):
            out_rem.append(cur)
            continue

        edges = []
        for k in range(nv):
            p0 = pts[k]
            p1 = pts[(k + 1) % nv]
            ev = p1 - p0
            L = float(np.linalg.norm(ev))
            if L < 1.5:
                continue
            u = ev / L
            if abs(u[0]) > 0.05 and abs(u[1]) > 0.05:
                edges.append((k, p0, p1, u, L))

        best = None
        for ia in range(len(edges)):
            _, pa0, pa1, ua, La = edges[ia]
            n_in = np.array([-ua[1], ua[0]], dtype=np.float64)
            for ib in range(ia + 1, len(edges)):
                _, pb0, pb1, ub, Lb = edges[ib]
                if float(np.dot(ua, ub)) > -0.995:
                    continue
                w0 = float(np.dot(pb0 - pa0, n_in))
                w1 = float(np.dot(pb1 - pa0, n_in))
                if w0 * w1 <= 0.0:
                    continue
                if w0 < 0.0:
                    ref_p, ref_u, ref_n, ref_L = pb0, ub, np.array([-ub[1], ub[0]], dtype=np.float64), Lb
                    opp_p0, opp_p1 = pa0, pa1
                    w_a = float(np.dot(opp_p0 - ref_p, ref_n))
                    w_b = float(np.dot(opp_p1 - ref_p, ref_n))
                else:
                    ref_p, ref_u, ref_n, ref_L = pa0, ua, n_in, La
                    opp_p0, opp_p1 = pb0, pb1
                    w_a, w_b = w0, w1
                # Strictly inscribed width: prevents irrational-angle (e.g. 60-deg) GDS grid rounding
                # from overhanging raw metal by >1 nm and triggering air-bridge violations.
                if min(w_a, w_b) <= 0.0 or abs(w_a - w_b) > 0.05:
                    continue
                w = min(w_a, w_b)

                if not (0.35 <= w <= max_strip_w):
                    continue
                s_o0 = float(np.dot(opp_p1 - ref_p, ref_u))
                s_o1 = float(np.dot(opp_p0 - ref_p, ref_u))
                s0 = max(0.0, min(s_o0, s_o1))
                s1 = min(ref_L, max(s_o0, s_o1))
                L_ov = s1 - s0
                if L_ov < max(1.5, 0.75 * w):
                    continue
                a_r = L_ov * w
                if best is not None and a_r <= best[0]:
                    continue

                c0 = ref_p + s0 * ref_u
                c1 = ref_p + s1 * ref_u
                c2 = c1 + w * ref_n
                c3 = c0 + w * ref_n
                R = gdstk.Polygon(np.array([c0, c1, c2, c3], dtype=np.float64))
                # Strict containment gate: all 4 corners + edge midpoints must lie within 0.5 nm of cur
                cur_buf = gdstk.offset([cur], 5e-4, tolerance=1e-4)
                chk_pts = [tuple(c0), tuple(c1), tuple(c2), tuple(c3),
                           tuple(0.5 * (c0 + c1)), tuple(0.5 * (c2 + c3)), tuple(0.25 * (c0 + c1 + c2 + c3))]
                if not all(any(gdstk.inside([pt], bp)[0] for bp in cur_buf) for pt in chk_pts):
                    continue
                ov = gdstk.boolean([R], [cur], "and", precision=1e-4)
                if sum(abs(float(q.area())) for q in ov) < 0.998 * a_r:
                    continue
                rem_raw = gdstk.boolean([cur], [R], "not", precision=1e-4)
                rem = [q for q in rem_raw if abs(float(q.area())) >= 1e-3]
                rem_area = sum(abs(float(q.area())) for q in rem)
                if abs((a_r + rem_area) - cur_area) > 2e-3 * max(cur_area, 1e-9):
                    continue
                if any(abs(float(q.area())) < 0.12 for q in rem):
                    continue
                best = (a_r, R, c0, c1, c2, c3, ref_u, rem)

        if best is None:
            out_rem.append(cur)
            continue

        _, R, c0, c1, c2, c3, ref_u, rem = best
        out_strips.append(R)
        if rem:
            for (ca, cb, u_out) in ((c0, c3, -ref_u), (c1, c2, ref_u)):
                probes = np.array([
                    0.25 * ca + 0.75 * cb + 0.02 * u_out,
                    0.50 * ca + 0.50 * cb + 0.02 * u_out,
                    0.75 * ca + 0.25 * cb + 0.02 * u_out,
                ], dtype=np.float64)
                if bool(np.any(gdstk.inside(probes, rem))):
                    out_cuts.append((ca.copy(), cb.copy()))
            pending.extend(rem)

    if not out_strips:
        return [poly], []

    final_polys: List[gdstk.Polygon] = list(out_strips)
    final_cuts: List[Tuple[np.ndarray, np.ndarray]] = list(out_cuts)
    for rp in (out_rem + pending):
        rpts = _ensure_ccw(_clean_ring(np.asarray(rp.points, dtype=np.float64), tol=1e-4))
        if len(rpts) >= 6 and (not _is_clean_tier1_or_2a(rpts)):
            sp2, sc2 = _split_polygon_t_junctions(rp, w_est, min_clean_frac=0.50)
            final_polys.extend(sp2)
            final_cuts.extend(sc2)
        else:
            final_polys.append(rp)

    tot_a = sum(abs(float(q.area())) for q in final_polys)
    if abs(tot_a - area0) > 3e-3 * max(area0, 1e-9):
        return [poly], []
    return final_polys, final_cuts


def _union_welding_abutting(
    plist: List[gdstk.Polygon],
    weld_um: float = 5e-4,
) -> List[gdstk.Polygon]:
    """
    Boolean OR union that reliably welds zero-overlap edge-abutting GDS polygons
    (where IEEE-754 rounding leaves 0 nm abutting edges unmerged in gdstk.boolean).
    Uses sub-DBU (0.5 nm) morphological closing guarded by strict 1e-3 area conservation.
    """
    plain = gdstk.boolean(plist, [], "or", precision=1e-4)
    if len(plist) <= 1 or len(plain) <= 1:
        return plain
    try:
        a_plain = sum(abs(float(p.area())) for p in plain)
        w1 = gdstk.offset(plain, weld_um, join="miter", precision=1e-5, use_union=True)
        if not w1:
            return plain
        w2 = gdstk.offset(w1, -weld_um, join="miter", precision=1e-5, use_union=True)
        if w2 and len(w2) < len(plain):
            a_w2 = sum(abs(float(p.area())) for p in w2)
            if abs(a_w2 - a_plain) <= 1e-3 * max(a_plain, 1e-9):
                return w2
    except Exception:
        pass
    return plain


def _heal_cmp_slots_layer(
    polys: List[gdstk.Polygon],
    max_slot_um: float = 5.0,
    return_filled: bool = False,
):
    """
    Electrically-small CMP density slot healing (P1-4 / P0-7 safe).

    Uses exact topological interior-hole extraction (`padded_bbox NOT poly`) so ONLY
    strictly-interior enclosed holes inside large metal planes (area >= 400 um^2,
    min span >= 8 um) with narrow side <= max_slot_um and long side <= 2*max_slot_um
    and hole area <= 10% of parent polygon area are closed.
    P0-7 guard: any hole that contains or intersects ANY other polygon on the same
    layer (e.g. an isolated pad, via landing island, or signal trace inside a ground
    cutout) is NEVER healed, eliminating catastrophic short circuits.
    Exterior routing gaps, CPW gaps, inductor turns/inner openings, and MOM finger gaps
    are NEVER touched (zero false positives).
    """
    if not polys or max_slot_um is None or max_slot_um <= 0.0:
        return (polys, 0, []) if return_filled else (polys, 0)
    out: List[gdstk.Polygon] = []
    filled_all: List[gdstk.Polygon] = []
    n_healed = 0
    # Precompute bounding boxes of all same-layer polygons for P0-7 occupied-aperture guard
    all_bbs = [q.bounding_box() for q in polys]
    for pi, p in enumerate(polys):
        if len(p.points) < 16:
            out.append(p)
            continue
        area_p = abs(float(p.area()))
        if area_p < 400.0:
            out.append(p)
            continue
        bb = all_bbs[pi]
        if bb is None:
            out.append(p)
            continue
        bw = float(bb[1][0] - bb[0][0])
        bh = float(bb[1][1] - bb[0][1])
        if min(bw, bh) < 8.0:
            out.append(p)
            continue
        pad = 1.0
        bbox_r = gdstk.rectangle((float(bb[0][0]) - pad, float(bb[0][1]) - pad),
                                 (float(bb[1][0]) + pad, float(bb[1][1]) + pad))
        inv = gdstk.boolean([bbox_r], [p], "not", precision=1e-4)
        to_fill: List[gdstk.Polygon] = []
        for hp in inv:
            hbb = hp.bounding_box()
            if hbb is None:
                continue
            if (hbb[0][0] <= bb[0][0] - 0.5 * pad or hbb[1][0] >= bb[1][0] + 0.5 * pad or
                hbb[0][1] <= bb[0][1] - 0.5 * pad or hbb[1][1] >= bb[1][1] + 0.5 * pad):
                continue
            hw = float(hbb[1][0] - hbb[0][0])
            hh = float(hbb[1][1] - hbb[0][1])
            ha = abs(float(hp.area()))
            if min(hw, hh) <= max_slot_um and max(hw, hh) <= 2.0 * max_slot_um and ha <= 0.10 * area_p:
                # P0-7: Refuse to heal any hole containing or overlapping another same-layer polygon
                hx0, hy0 = float(hbb[0][0]) - 2e-3, float(hbb[0][1]) - 2e-3
                hx1, hy1 = float(hbb[1][0]) + 2e-3, float(hbb[1][1]) + 2e-3
                occupied = False
                cand_others: List[gdstk.Polygon] = []
                for qi, qbb in enumerate(all_bbs):
                    if qi == pi or qbb is None:
                        continue
                    if qbb[1][0] < hx0 or qbb[0][0] > hx1 or qbb[1][1] < hy0 or qbb[0][1] > hy1:
                        continue
                    cand_others.append(polys[qi])
                if cand_others:
                    hp_chk = gdstk.offset([hp], 2e-3, join="miter", precision=1e-4) or [hp]
                    if gdstk.boolean(hp_chk, cand_others, "and", precision=1e-4):
                        occupied = True
                if occupied:
                    continue
                off = gdstk.offset([hp], 1e-3, join="miter", precision=1e-4)
                to_fill.extend(off if off else [hp])
                n_healed += 1
        if to_fill:
            filled_all.extend(to_fill)
            healed = gdstk.boolean([p] + to_fill, [], "or", precision=1e-4)
            out.extend(healed if healed else [p])
        else:
            out.append(p)
    if return_filled:
        return out, n_healed, filled_all
    return out, n_healed


def _lookup_via_area_table(
    vat: Optional[List[Tuple[float, float]]],
    area_um2: float,
    rel_tol: float = 0.15,
) -> Optional[float]:
    """
    P0-8 unified via area-table lookup: strictly compares polygon area (um^2)
    against stackup.py `via_area_table` entries `[(area_um2, r_ohm), ...]`.
    """
    if not vat or area_um2 <= 0.0:
        return None
    best_r: Optional[float] = None
    best_rel = float(rel_tol)
    a_val = float(area_um2)
    for a_tbl, r_tbl in vat:
        if a_tbl <= 0.0:
            continue
        rel = abs(a_val - float(a_tbl)) / float(a_tbl)
        if rel <= best_rel:
            best_rel = rel
            best_r = float(r_tbl)
    return best_r



def _polygon_interior_centroid(poly: gdstk.Polygon) -> Tuple[float, float]:
    """Return an area-weighted centroid strictly inside `poly` (safe for concave pieces)."""
    pts = np.asarray(poly.points, dtype=np.float64)
    if len(pts) < 3:
        return (float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))) if len(pts) else (0.0, 0.0)
    x = pts[:, 0]
    y = pts[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cross = x * y2 - x2 * y
    a2 = float(np.sum(cross))
    if abs(a2) > 1e-12:
        cx = float(np.sum((x + x2) * cross) / (3.0 * a2))
        cy = float(np.sum((y + y2) * cross) / (3.0 * a2))
    else:
        cx, cy = float(np.mean(x)), float(np.mean(y))
    if bool(gdstk.inside([[cx, cy]], [poly])[0]):
        return cx, cy
    # Concave polygon fallback: scan horizontal & vertical lines for longest interior chord
    bb = poly.bounding_box()
    if bb is None:
        return cx, cy
    x0, y0 = float(bb[0][0]), float(bb[0][1])
    x1, y1 = float(bb[1][0]), float(bb[1][1])
    best_len = -1.0
    best_pt = (cx, cy)
    n = len(pts)
    for frac in (0.15, 0.28, 0.40, 0.50, 0.60, 0.72, 0.85):
        ys_q = y0 + frac * (y1 - y0)
        xs_int = []
        for k in range(n):
            ya, yb = pts[k, 1], pts[(k + 1) % n, 1]
            if (ya > ys_q) != (yb > ys_q):
                xa, xb = pts[k, 0], pts[(k + 1) % n, 0]
                xs_int.append(xa + (ys_q - ya) * (xb - xa) / (yb - ya))
        xs_int.sort()
        for m in range(0, len(xs_int) - 1, 2):
            seg = xs_int[m + 1] - xs_int[m]
            if seg > best_len:
                cand = (0.5 * (xs_int[m] + xs_int[m + 1]), ys_q)
                if bool(gdstk.inside([cand], [poly])[0]):
                    best_len = seg
                    best_pt = cand
        xs_q = x0 + frac * (x1 - x0)
        ys_int = []
        for k in range(n):
            xa, xb = pts[k, 0], pts[(k + 1) % n, 0]
            if (xa > xs_q) != (xb > xs_q):
                ya, yb = pts[k, 1], pts[(k + 1) % n, 1]
                ys_int.append(ya + (xs_q - xa) * (yb - ya) / (xb - xa))
        ys_int.sort()
        for m in range(0, len(ys_int) - 1, 2):
            seg = ys_int[m + 1] - ys_int[m]
            if seg > best_len:
                cand = (xs_q, 0.5 * (ys_int[m] + ys_int[m + 1]))
                if bool(gdstk.inside([cand], [poly])[0]):
                    best_len = seg
                    best_pt = cand
    return best_pt


def _merge_intervals_1d(ivs: List[Tuple[float, float]], tol: float = 1e-4) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    ivs_s = sorted((min(a, b), max(a, b)) for a, b in ivs)
    out = [ivs_s[0]]
    for a, b in ivs_s[1:]:
        if a <= out[-1][1] + tol:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _shared_wall_overlap_1d(
    pts_a: np.ndarray, pts_b: np.ndarray, axis: int, wall_val: float, tol: float = 2e-3
) -> Tuple[float, float]:
    """Compute exact 1D overlap length and midpoint of two clipped cell polygons along a shared grid wall."""
    trans = 1 - axis
    def _wall_ivs(pts: np.ndarray) -> List[Tuple[float, float]]:
        p2 = np.roll(pts, -1, axis=0)
        on_wall = (np.abs(pts[:, axis] - wall_val) <= tol) & (np.abs(p2[:, axis] - wall_val) <= tol)
        idxs = np.nonzero(on_wall)[0]
        ivs = []
        for k in idxs:
            t0, t1 = float(pts[k, trans]), float(p2[k, trans])
            if abs(t1 - t0) > 1e-4:
                ivs.append((min(t0, t1), max(t0, t1)))
        return _merge_intervals_1d(ivs)

    ivs_a = _wall_ivs(pts_a)
    if not ivs_a:
        return 0.0, 0.0
    ivs_b = _wall_ivs(pts_b)
    if not ivs_b:
        return 0.0, 0.0

    total_ov = 0.0
    best_len = 0.0
    best_mid = 0.0
    for a0, a1 in ivs_a:
        for b0, b1 in ivs_b:
            lo = max(a0, b0)
            hi = min(a1, b1)
            if hi > lo + 1e-4:
                ov = hi - lo
                total_ov += ov
                if ov > best_len:
                    best_len = ov
                    best_mid = 0.5 * (lo + hi)
    return total_ov, best_mid


def _segment_inside_polys(
    p0_um: np.ndarray, p1_um: np.ndarray, polys: List[gdstk.Polygon], n_samples: int = 7
) -> bool:
    """Strict interior check: length-adaptive sampling always covering audit_mesh_topology points [0.05, 0.25, 0.50, 0.75, 0.95]."""
    seg_len = float(np.linalg.norm(p1_um - p0_um))
    n_eff = max(int(n_samples), min(41, int(math.ceil(seg_len / 1.0)) + 2))
    ts_base = np.linspace(0.0, 1.0, n_eff)
    ts = np.unique(np.concatenate([ts_base, np.array([0.05, 0.25, 0.50, 0.75, 0.95], dtype=np.float64)]))[:, None]
    pts = (1.0 - ts) * p0_um[None, :] + ts * p1_um[None, :]
    return bool(np.all(gdstk.inside(pts, polys)))


def _build_cutcell_grid_1d(
    pts_clean: np.ndarray,
    bx0: float, bx1: float, by0: float, by1: float,
    w_est: float, area_um2: float,
    max_seg_eff: float, gnd_outer_seg_um: float,
    port_xys: List[Tuple[float, float]],
    via_xys: List[Tuple[float, float]],
    via_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Narrow-neck-aware & vertex-aligned adaptive grid for Tier 2B cut-cell polygons.
    - Never discards narrow bridge (<20 um) or port/via coordinates into a blind uniform grid.
    - Uses gnd_outer_seg_um on wide outer ground-plane spans far from ports/narrow necks.
    """
    span_x = bx1 - bx0
    span_y = by1 - by0
    is_large_plane = (area_um2 >= 5000.0 and w_est >= 14.0 and max(span_x, span_y) >= 180.0)
    v_tol = 0.25 if is_large_plane else min(0.90, max(0.20, 0.14 * w_est))

    raw_x = list(pts_clean[:, 0])
    raw_y = list(pts_clean[:, 1])
    key_x = []
    key_y = []
    for px, py in port_xys:
        if bx0 - 2.0 <= px <= bx1 + 2.0 and by0 - 2.0 <= py <= by1 + 2.0:
            raw_x.append(min(bx1, max(bx0, px)))
            raw_y.append(min(by1, max(by0, py)))
            key_x.append(px)
            key_y.append(py)
    if via_boxes and (not is_large_plane) and len(via_boxes) <= 40:
        _vstep_cc = min(max_seg_eff, 3.8)
        for (vx0, vy0, vx1, vy1) in via_boxes:
            if vx1 < bx0 - 0.1 or vx0 > bx1 + 0.1 or vy1 < by0 - 0.1 or vy0 > by1 + 0.1:
                continue
            cx0, cx1 = max(bx0, vx0), min(bx1, vx1)
            cy0, cy1 = max(by0, vy0), min(by1, vy1)
            if (cx1 - cx0) >= 0.25:
                for xc in _wide_via_subcuts(cx0, cx1, _vstep_cc):
                    raw_x.append(xc)
                    key_x.append(xc)
            if (cy1 - cy0) >= 0.25:
                for yc in _wide_via_subcuts(cy0, cy1, _vstep_cc):
                    raw_y.append(yc)
                    key_y.append(yc)
    else:
        for vx, vy in via_xys:
            if bx0 - 2.0 <= vx <= bx1 + 2.0 and by0 - 2.0 <= vy <= by1 + 2.0:
                raw_x.append(min(bx1, max(bx0, vx)))
                raw_y.append(min(by1, max(by0, vy)))
                key_x.append(vx)
                key_y.append(vy)

    cx = _cluster_coords(raw_x, tol=v_tol)
    cy = _cluster_coords(raw_y, tol=v_tol)

    def _refine_axis(coords: np.ndarray, keys: List[float], is_plane: bool) -> np.ndarray:
        if len(coords) < 2:
            return coords
        out = [float(coords[0])]
        far_step = max(max_seg_eff, float(gnd_outer_seg_um)) if is_plane else min(max_seg_eff, max(1.8, min(w_est * 0.5, 4.5)))
        near_step = min(max_seg_eff, 22.0) if is_plane else min(max_seg_eff, max(1.5, min(w_est * 0.45, 3.8)))
        for k in range(len(coords) - 1):
            a, b = float(coords[k]), float(coords[k + 1])
            d = b - a
            mid = 0.5 * (a + b)
            near_key = any(abs(mid - kv) <= 30.0 or (a - 5.0 <= kv <= b + 5.0) for kv in keys)
            if is_plane:
                if d <= 20.0:
                    # Preserve narrow bridges (<20 um) intact; gently split 12..20 um only near ports
                    n_s = 2 if (d > 12.0 and near_key) else 1
                else:
                    st = near_step if near_key else far_step
                    n_s = max(1, int(math.ceil(d / max(st, 2.0))))
            else:
                st = near_step if near_key else far_step
                n_s = max(1, int(math.ceil(d / max(st, 1.2))))
            for s in range(1, n_s + 1):
                out.append(a + d * (s / n_s))
        return _cluster_coords(out, tol=0.05)

    xs = _refine_axis(cx, key_x, is_large_plane)
    ys = _refine_axis(cy, key_y, is_large_plane)

    max_budget = 4800 if is_large_plane else 3600
    if (len(xs) - 1) * (len(ys) - 1) > max_budget:
        for relax_tol in (0.6, 1.2, 2.0):
            if (len(xs) - 1) * (len(ys) - 1) <= max_budget:
                break
            def _soft_prune(arr: np.ndarray, keys: List[float], tol_r: float) -> np.ndarray:
                if len(arr) <= 4:
                    return arr
                keep = [float(arr[0])]
                for idx_c in range(1, len(arr) - 1):
                    v = float(arr[idx_c])
                    dl = v - keep[-1]
                    dr = float(arr[idx_c + 1]) - v
                    is_key = any(abs(v - kv) <= 2.5 for kv in keys)
                    is_bridge_edge = (1.5 <= dl <= 18.0) or (1.5 <= dr <= 18.0)
                    if (not is_key) and (not is_bridge_edge) and dl < tol_r:
                        continue
                    keep.append(v)
                keep.append(float(arr[-1]))
                return np.asarray(keep, dtype=np.float64)
            xs = _soft_prune(xs, key_x, relax_tol)
            ys = _soft_prune(ys, key_y, relax_tol)

    return xs, ys


def audit_mesh_topology(
    mesh: dict,
    raw_polys_by_layer: Dict[str, List[gdstk.Polygon]],
    parsed_proc: ParsedProcess,
    port_defs: Optional[List[str]] = None,
    tol_um: float = 1e-3,
    max_detour_ratio: float = 2.5,
) -> dict:
    """
    Mandatory Post-Mesh Topology Gate:
    1. Air-gap bridge audit: verify every horizontal (non-via) filament's endpoints & interior
       sample points (t = 0.05, 0.25, 0.50, 0.75, 0.95) lie inside the same layer's real GDS
       metal polygons (with `tol_um` = 1 nm floating-point tolerance).
    2. Ground-net detour ratio audit: compute mesh-graph Dijkstra shortest path vs Euclidean
       distance across ground-reference port label pairs; flag anomalous detours (> max_detour_ratio).
    """
    import heapq
    fils = mesh["filaments"]
    xyz_um = np.asarray(mesh["nodes_xyz"], dtype=np.float64) * 1e6
    nn = int(mesh["n_nodes"])

    healed_map = mesh.get("healed_slots_by_layer", {}) or {}
    layer_z_info = []
    for cname, plist in raw_polys_by_layer.items():
        if cname not in parsed_proc.conductors or not plist:
            continue
        cd = parsed_proc.conductors[cname]
        z_lo = cd.z_bot_um - 0.05
        z_hi = cd.z_bot_um + cd.thickness_um + 0.05
        eff_plist = list(plist) + list(healed_map.get(cname, []))
        buf_polys = gdstk.offset(eff_plist, max(tol_um, 1e-3), join="miter", precision=1e-4) or eff_plist
        layer_z_info.append((cname, z_lo, z_hi, buf_polys))

    fils_by_layer: Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]] = {}
    for fidx, f in enumerate(fils):
        if f.is_via:
            continue
        zmid = 0.5 * (float(f.p0[2]) + float(f.p1[2])) * 1e6
        if abs(float(f.p0[2]) - float(f.p1[2])) * 1e6 > 0.25:
            continue
        for cname, z_lo, z_hi, _ in layer_z_info:
            if z_lo <= zmid <= z_hi:
                fils_by_layer.setdefault(cname, []).append((fidx, f.p0[:2] * 1e6, f.p1[:2] * 1e6))
                break

    air_bridges: List[dict] = []
    air_bridges_by_layer: Dict[str, int] = {}
    sample_ts = np.array([0.05, 0.25, 0.50, 0.75, 0.95], dtype=np.float64)
    for cname, _, _, buf_polys in layer_z_info:
        flist = fils_by_layer.get(cname, [])
        if not flist:
            air_bridges_by_layer[cname] = 0
            continue
        p0s = np.array([x[1] for x in flist], dtype=np.float64)
        p1s = np.array([x[2] for x in flist], dtype=np.float64)
        pts = (1.0 - sample_ts[None, :, None]) * p0s[:, None, :] + sample_ts[None, :, None] * p1s[:, None, :]
        ok_all = np.asarray(gdstk.inside(pts.reshape(-1, 2), buf_polys), dtype=bool).reshape(len(flist), len(sample_ts))
        bad_mask = ~np.all(ok_all, axis=1)
        bad_idxs = np.nonzero(bad_mask)[0]
        air_bridges_by_layer[cname] = int(len(bad_idxs))
        for bi in bad_idxs:
            fidx, pa, pb = flist[int(bi)]
            air_bridges.append({
                "fil_idx": int(fidx),
                "layer": cname,
                "p0_um": [round(float(pa[0]), 3), round(float(pa[1]), 3)],
                "p1_um": [round(float(pb[0]), 3), round(float(pb[1]), 3)],
                "mid_ok": bool(ok_all[int(bi), 2]),
            })

    gnd_labels: List[str] = []
    if port_defs:
        seen_g = set()
        for spec in port_defs:
            if "=" in spec and ":" in spec:
                rhs = spec.split("=", 1)[1]
                gpart = rhs.split(":", 1)[1]
                for gl in gpart.split(","):
                    gl = gl.strip()
                    if gl and gl not in seen_g and gl in mesh.get("port_nodes", {}):
                        seen_g.add(gl)
                        gnd_labels.append(gl)

    gnd_detour_warnings: List[dict] = []
    max_detour = 1.0
    worst_pair = None
    if len(gnd_labels) >= 2 and nn > 0:
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(nn)]
        for f in fils:
            a, b = int(f.n0), int(f.n1)
            if 0 <= a < nn and 0 <= b < nn and a != b:
                d = float(np.linalg.norm(xyz_um[a] - xyz_um[b]))
                adj[a].append((b, d))
                adj[b].append((a, d))
        pnodes = mesh["port_nodes"]
        gnd_nids = [int(pnodes[gl]) for gl in gnd_labels]
        for i_g in range(len(gnd_labels)):
            src_n = gnd_nids[i_g]
            dist = [1e18] * nn
            dist[src_n] = 0.0
            pq = [(0.0, src_n)]
            while pq:
                du, u = heapq.heappop(pq)
                if du > dist[u]:
                    continue
                for v, w in adj[u]:
                    nd = du + w
                    if nd < dist[v]:
                        dist[v] = nd
                        heapq.heappush(pq, (nd, v))
            for j_g in range(i_g + 1, len(gnd_labels)):
                dst_n = gnd_nids[j_g]
                sp = dist[dst_n]
                if sp >= 1e17:
                    continue
                eucl = float(np.linalg.norm(xyz_um[src_n] - xyz_um[dst_n]))
                if eucl < 25.0:
                    continue
                ratio = sp / eucl
                if ratio > max_detour:
                    max_detour = ratio
                    worst_pair = (gnd_labels[i_g], gnd_labels[j_g], round(eucl, 1), round(sp, 1), round(ratio, 2))
                if ratio > max_detour_ratio and sp > 80.0:
                    # Distinguish a true broken ground bridge from a geometrically hollow ground ring/CPW cutout:
                    # only warn on moderate detours (<= 4.0) if continuous raw metal exists along the straight corridor.
                    is_real_detour = (ratio > 4.0)
                    if not is_real_detour and layer_z_info:
                        _p_a = xyz_um[src_n][:2]; _p_b = xyz_um[dst_n][:2]
                        _z_a = float(xyz_um[src_n][2]); _z_b = float(xyz_um[dst_n][2])
                        _ts_c = np.linspace(0.1, 0.9, 9)[:, None]
                        _pts_c = (1.0 - _ts_c) * _p_a[None, :] + _ts_c * _p_b[None, :]
                        for _cn, _zl, _zh, _bp in layer_z_info:
                            if (_zl <= _z_a <= _zh) and (_zl <= _z_b <= _zh):
                                if bool(np.all(gdstk.inside(_pts_c, _bp))):
                                    is_real_detour = True
                                    break
                    if not is_real_detour:
                        continue
                    gnd_detour_warnings.append({
                        "from": gnd_labels[i_g],
                        "to": gnd_labels[j_g],
                        "eucl_um": round(eucl, 2),
                        "mesh_sp_um": round(sp, 2),
                        "detour_ratio": round(ratio, 2),
                    })

    open_ports = []
    long_span_ports = []
    pnodes_all = mesh.get("port_nodes", {})
    if pnodes_all:
        pdeg = [0] * nn
        pmaxd = [0.0] * nn
        for f in mesh["filaments"]:
            a, b = int(f.n0), int(f.n1)
            if 0 <= a < nn and 0 <= b < nn and a != b:
                pdeg[a] += 1; pdeg[b] += 1
                d_um = float(np.linalg.norm(xyz_um[a] - xyz_um[b]))
                if d_um > pmaxd[a]: pmaxd[a] = d_um
                if d_um > pmaxd[b]: pmaxd[b] = d_um
        for lbl, nid in pnodes_all.items():
            nid = int(nid)
            if pdeg[nid] == 0:
                open_ports.append(lbl)
            elif pmaxd[nid] > 15.0:
                long_span_ports.append({"label": lbl, "max_nb_dist_um": round(pmaxd[nid], 2)})

    return {
        "n_air_bridges": len(air_bridges),
        "air_bridges_by_layer": air_bridges_by_layer,
        "air_bridges_sample": air_bridges[:20],
        "n_open_ports": len(open_ports),
        "open_ports": open_ports,
        "n_long_span_ports": len(long_span_ports),
        "long_span_ports": long_span_ports[:20],
        "n_gnd_labels_checked": len(gnd_labels),
        "max_gnd_detour_ratio": round(float(max_detour), 3),
        "worst_gnd_pair": worst_pair,
        "gnd_detour_warnings": gnd_detour_warnings[:20],
        "passed": (len(air_bridges) == 0 and len(open_ports) == 0 and len(gnd_detour_warnings) == 0),
    }


def build_gds_mesh(
    gds_path: str,
    cell_name: Optional[str],
    parsed_proc: ParsedProcess,
    meta: Optional[dict] = None,
    max_seg_um: float = 9.0,
    n_lanes: int = 3,
    nt_thick: int = 4,
    nt_thin: int = 2,
    adaptive_lanes: bool = True,
    independent_z: bool = True,
    apply_bias: bool = True,
    port_defs: Optional[List[str]] = None,
    max_panel_um: Optional[float] = None,
    local_arm_blocks: bool = True,
    arm_transverse_fils: bool = False,
    gnd_outer_seg_um: float = 28.0,
    merge_vias: bool = True,
    heal_slots_um: Optional[float] = 5.0,
    f_max_hz: Optional[float] = None,
    exclude_cell_names: Optional[set] = None,
    compress_rf_moms: bool = False,
    compress_bypass_moms: bool = False,
    sink_floating_pad_ports: bool = True,
    rf_adaptive_refine: bool = True,
    uniform_sources: bool = True,
    gds_lib: Optional[gdstk.Library] = None,
) -> dict:
    """
    Parse a GDSII layout using `parsed_proc` layer/via definitions and generate a complete
    3D full-wave PEEC mesh dict (`n_nodes`, `port_nodes`, `filaments`, `panels`, `gds_stats`).

    Signature matches `run_gpu_batch_regression.py`'s `gds_mesher(gds_path, cell_name, pp, meta)` hook!
    """
    t0 = time.perf_counter()
    lib = gds_lib if gds_lib is not None else gdstk.read_gds(gds_path)
    unit_to_um = float(lib.unit) / 1e-6
    gs = float(getattr(parsed_proc, "geom_scale", 1.0))
    # A3: Strictly call-local, high-precision (0.1 nm) memoization — never mutate parsed_proc
    # with persistent cross-call caches and never bucket distinct widths into coarse history-dependent bins!
    _bias_cache: Dict[Tuple[str, float, float], float] = {}
    _sig_cache: Dict[Tuple[str, float, float], float] = {}
    def _eval_bias(cn: str, w_u: float, sp_u: float) -> float:
        w_q = round(float(w_u), 4)
        sp_q = round(float(sp_u), 4)
        key = (cn, w_q, sp_q)
        val = _bias_cache.get(key)
        if val is None:
            val = parsed_proc.eval_conductor_bias_um(cn, w_q, sp_q)
            _bias_cache[key] = val
        return val
    def _eval_sig(cn: str, w_u: float, sp_u: float) -> float:
        w_q = round(float(w_u), 4)
        sp_q = round(float(sp_u), 4)
        key = (cn, w_q, sp_q)
        val = _sig_cache.get(key)
        if val is None:
            val = parsed_proc.eval_conductor_sigma(cn, w_q, sp_q)
            _sig_cache[key] = val
        return val
    scale_um = unit_to_um * gs

    # Locate target cell (fallback to top-level cell)
    cell = None
    if cell_name:
        for c in lib.cells:
            if c.name == cell_name:
                cell = c
                break
    if cell is None:
        tops = lib.top_level()
        if not tops:
            raise ValueError(f"GDS {gds_path} has no top-level cells")
        cell = tops[0]

    # P1-5: Optional RF-MOM Substructure Compression (auto-detects 1-5+ fine-pitch RF MOM cells
    # in hierarchical OR flattened GDS, excludes them from dense conformal meshing, and attaches
    # exact MBF substructure descriptors!)
    rf_mom_substructures: List[dict] = []
    bypass_mom_substructures: List[dict] = []
    bypass_keep_ldts: Dict[str, Set[Tuple[int, int]]] = {}
    rf_mom_flat_exclude_boxes: List[Tuple[float, float, float, float, Set[str]]] = []
    eff_exclude_cells: Set[str] = set(exclude_cell_names) if exclude_cell_names else set()
    if (compress_rf_moms or compress_bypass_moms) and len(cell.references) > 0:
        try:
            from .discovery import discover_from_gds as _disc_rf, DiscoveredArchetype as _DiscArch, _d4_matrix as _d4m
            _d_rf = _disc_rf(gds_path, parsed_proc, force_flattened=False, cell_name=cell.name, detect_rf_moms=True, skip_global_rects=True)
            if compress_rf_moms and _d_rf.rf_mom_instances:
                for _inst in _d_rf.rf_mom_instances:
                    _arch = _d_rf.rf_mom_archetypes[_inst.arch_id]
                    if _inst.cell_name:
                        eff_exclude_cells.add(_inst.cell_name)
                    rf_mom_substructures.append({
                        "inst_id": _inst.inst_id,
                        "arch_id": _inst.arch_id,
                        "cell_name": _inst.cell_name,
                        "archetype": _arch,
                        "center_um": _inst.center_um,
                        "rot_deg": _inst.rot_deg,
                        "mirror_x": _inst.mirror_x,
                        "tap_pos_global": _inst.tap_pos_global,
                        "tap_neg_global": _inst.tap_neg_global,
                        "bbox_global_um": _inst.bbox_global_um,
                    })
            if compress_bypass_moms and _d_rf.instances:
                # For repeating bypass MOM cells (e.g. Decouple_M1_M9_array_X_Y_v2):
                # Retain their continuous global top-metal tiling planes (e.g. M8, M9, VIA8) in the
                # arbitrary-polygon background mesh, while compressing their fine-pitch lower stack
                # (M1-M7 + VIA1-VIA6) into a 1-archetype GPU MBF Schur stamp (zero double-counting!).
                _arch_lower_cache: Dict[str, Dict] = {}
                for _aid, _barch in _d_rf.archetypes.items():
                    _bx0, _by0, _bx1, _by1 = _barch.bbox_um
                    _bw, _bh = max(_bx1 - _bx0, 1e-3), max(_by1 - _by0, 1e-3)
                    _present_m = sorted(
                        {r.layer_name for r in _barch.rects if r.layer_name in parsed_proc.conductors and parsed_proc.conductors[r.layer_name].is_metal_like},
                        key=lambda nm: parsed_proc.conductors[nm].z_bot_um,
                    )
                    # Identify top tiling metal planes (top-2 metals spanning >= 85% of cell bbox)
                    _top_retain_m: List[str] = []
                    for _mn in reversed(_present_m):
                        if len(_top_retain_m) >= 2:
                            break
                        _mrects = [r for r in _barch.rects if r.layer_name == _mn]
                        _x0m = min(r.x0 for r in _mrects); _x1m = max(r.x1 for r in _mrects)
                        _y0m = min(r.y0 for r in _mrects); _y1m = max(r.y1 for r in _mrects)
                        if (_x1m - _x0m) >= 0.85 * _bw and (_y1m - _y0m) >= 0.85 * _bh:
                            _top_retain_m.append(_mn)
                        else:
                            break
                    _retain_ldts: Set[Tuple[int, int]] = set()
                    for _mn in _top_retain_m:
                        _cd = parsed_proc.conductors[_mn]
                        _retain_ldts.add((int(_cd.gds_layer), int(_cd.gds_datatype)))
                    _top_retain_set = set(_top_retain_m)
                    _retain_vias: Set[str] = set()
                    for _vn, _vs in parsed_proc.vias.items():
                        if _vs.from_layer in _top_retain_set and _vs.to_layer in _top_retain_set:
                            _retain_ldts.add((int(_vs.gds_layer), int(_vs.gds_datatype)))
                            _retain_vias.add(_vn)
                    # Lowest retained top-metal (e.g. metal8) holds the outer rail frame & inner GND island
                    _contact_m_a = min(_top_retain_m, key=lambda nm: parsed_proc.conductors[nm].z_bot_um) if _top_retain_m else (_present_m[-1] if _present_m else "metal8")
                    _contact_m_b = max(_top_retain_m, key=lambda nm: parsed_proc.conductors[nm].z_bot_um) if _top_retain_m else _contact_m_a
                    _ma_rects = [r for r in _barch.rects if r.layer_name == _contact_m_a]
                    _ma_polys = gdstk.boolean([gdstk.rectangle((r.x0, r.y0), (r.x1, r.y1)) for r in _ma_rects], [], "or", precision=1e-4)
                    _ma_polys.sort(key=lambda p: -abs(p.area()))
                    _outer_poly = _ma_polys[0] if _ma_polys else None
                    _inner_polys = _ma_polys[1:] if len(_ma_polys) > 1 else []
                    # Pick verified interior contact point on outer frame (NetA = VG/VDD rail) and inner island (NetB = GND)
                    _ca_loc = (0.0, _by0 + 0.15 * _bh)
                    if _outer_poly is not None:
                        _obb = _outer_poly.bounding_box()
                        for _ty in (0.10, 0.90, 0.20, 0.80, 0.50):
                            for _tx in (0.50, 0.15, 0.85):
                                _pt = (_obb[0][0] + _tx * (_obb[1][0] - _obb[0][0]), _obb[0][1] + _ty * (_obb[1][1] - _obb[0][1]))
                                if _outer_poly.contain(_pt):
                                    _ca_loc = (float(_pt[0]), float(_pt[1])); break
                            else:
                                continue
                            break
                    _cb_loc = (0.0, 0.0)
                    if _inner_polys:
                        _ibb = _inner_polys[0].bounding_box()
                        _cb_loc = (float(0.5 * (_ibb[0][0] + _ibb[1][0])), float(0.5 * (_ibb[0][1] + _ibb[1][1])))
                    # Lower-stack rects: ONLY non-retained metals & vias connecting lower metals (ZERO M8/M9 duplication!)
                    _lower_m_set = set(_present_m) - _top_retain_set
                    _lower_v_set = {
                        _vn for _vn, _vs in parsed_proc.vias.items()
                        if _vs.from_layer in _lower_m_set and _vs.to_layer in _lower_m_set
                    }
                    _lower_rects = [r for r in _barch.rects if (r.layer_name in _lower_m_set or r.layer_name in _lower_v_set)]
                    _top_lower_m = max(_lower_m_set, key=lambda nm: parsed_proc.conductors[nm].z_bot_um) if _lower_m_set else "metal7"
                    # Compute via7 resistance info connecting _top_lower_m -> _contact_m_a
                    _via_to_top = None
                    for _vn, _vs in parsed_proc.vias.items():
                        if {_vs.from_layer, _vs.to_layer} == {_top_lower_m, _contact_m_a}:
                            _via_to_top = _vs; break
                    _arch_lower = _DiscArch(
                        arch_id=f"{_aid}_LOWER",
                        canonical_hash=f"{_barch.canonical_hash}_lower",
                        rects=_lower_rects,
                        bbox_um=_barch.bbox_um,
                        tap_pos_local=_ca_loc,
                        tap_neg_local=_cb_loc,
                        n_polys=len(_lower_rects),
                        n_layers=len(_lower_m_set),
                        cell_name=_barch.cell_name,
                        layers_used=sorted(_lower_m_set | _lower_v_set),
                        is_rf_mom=True,
                    )
                    if _barch.cell_name and _retain_ldts:
                        bypass_keep_ldts[_barch.cell_name] = _retain_ldts
                    _arch_lower_cache[_aid] = {
                        "arch_lower": _arch_lower,
                        "outer_poly": _outer_poly,
                        "inner_polys": _inner_polys,
                        "contact_a_local": _ca_loc,
                        "contact_b_local": _cb_loc,
                        "contact_layer_a": _contact_m_a,
                        "contact_layer_b": _contact_m_b,
                        "top_lower_m": _top_lower_m,
                        "via_to_top_r": float(_via_to_top.r_ohm_per_via) if _via_to_top else 0.22,
                    }
                for _inst in _d_rf.instances:
                    _ci = _arch_lower_cache[_inst.arch_id]
                    _m2 = _d4m(int(_inst.rot_deg), bool(_inst.mirror_x))
                    _cxy = np.asarray(_inst.center_um, dtype=np.float64)
                    _ca_g = tuple((_m2 @ np.asarray(_ci["contact_a_local"], dtype=np.float64) + _cxy).tolist())
                    _cb_g = tuple((_m2 @ np.asarray(_ci["contact_b_local"], dtype=np.float64) + _cxy).tolist())
                    bypass_mom_substructures.append({
                        "inst_id": _inst.inst_id,
                        "arch_id": _inst.arch_id,
                        "cell_name": _inst.cell_name,
                        "archetype": _ci["arch_lower"],
                        "outer_poly_local": _ci["outer_poly"],
                        "inner_polys_local": _ci["inner_polys"],
                        "top_lower_m": _ci["top_lower_m"],
                        "via_to_top_r": _ci["via_to_top_r"],
                        "center_um": _inst.center_um,
                        "rot_deg": _inst.rot_deg,
                        "mirror_x": _inst.mirror_x,
                        "contact_a_global": _ca_g,
                        "contact_b_global": _cb_g,
                        "contact_layer_a": _ci["contact_layer_a"],
                        "contact_layer_b": _ci["contact_layer_b"],
                        "bbox_global_um": _inst.bbox_global_um,
                    })
        except Exception as _exc_mbf:
            import traceback as _tb_mbf
            print(f"[build_gds_mesh] MOM discovery warning: {_exc_mbf}", flush=True)
            _tb_mbf.print_exc()

    # Flatten hierarchy onto a copy so original library is untouched
    if eff_exclude_cells or bypass_keep_ldts:
        # Deep-copy only needed cells while pruning excluded subcells (e.g. compressed RF MOM cells)
        # and retaining ONLY global top-metal planes inside compressed repeating bypass MOM cells!
        def _copy_pruned(c_src, seen_map):
            if c_src.name in seen_map:
                return seen_map[c_src.name]
            nc = gdstk.Cell(f"{c_src.name}__pruned_{len(seen_map)}")
            seen_map[c_src.name] = nc
            _keep_ld = bypass_keep_ldts.get(c_src.name)
            if _keep_ld is not None:
                # Retain continuous global top-metal planes (e.g. M8 rail + M9 GND) as clean
                # hole-free slabs (eliminating 201+ inner GND-island cutouts & redundant VIA8 hubs
                # because the bypass MBF Schur stamp connects directly between M8 and M9!)
                _by_l_b = {}
                for p in c_src.polygons:
                    _ld_p = (int(p.layer), int(p.datatype))
                    if _ld_p in _keep_ld:
                        _by_l_b.setdefault(_ld_p, []).append(p)
                for _ld_p, _plist_b in _by_l_b.items():
                    # Skip internal VIA8 between M8 inner GND island & M9 (handled by bypass MBF stamp!)
                    if any((int(v.gds_layer), int(v.gds_datatype)) == _ld_p for v in parsed_proc.vias.values()):
                        continue
                    # Preserve exact outer metal polygon (keeps real M8 cutout area -> zero phantom M8-M9 cap!)
                    # while dropping disconnected inner GND island polygons!
                    _m_b = gdstk.boolean(_plist_b, [], "or", precision=1e-4, layer=_ld_p[0], datatype=_ld_p[1])
                    if _m_b:
                        _m_b.sort(key=lambda _pp: -abs(_pp.area()))
                        nc.add(_m_b[0])
            else:
                for p in c_src.polygons:
                    nc.add(p.copy())
                for pa in c_src.paths:
                    nc.add(pa.copy())
            for lb in c_src.labels:
                nc.add(lb.copy())
            for rf in c_src.references:
                if rf.cell is None or rf.cell.name in eff_exclude_cells:
                    continue
                child_nc = _copy_pruned(rf.cell, seen_map)
                nrf = gdstk.Reference(
                    child_nc,
                    origin=rf.origin,
                    rotation=rf.rotation,
                    magnification=rf.magnification,
                    x_reflection=rf.x_reflection,
                )
                if rf.repetition is not None and rf.repetition.size > 1:
                    nrf.repetition = rf.repetition
                nc.add(nrf)
            return nc
        flat_cell = _copy_pruned(cell, {})
        flat_cell.flatten()
    else:
        flat_cell = cell.copy(f"{cell.name}_flat")
        flat_cell.flatten()

    # Build (gds_layer, gds_datatype) -> conductor list / via lookup tables (preserves MIM variants like QT1 vs QT!)
    used_layers_hint = set((meta or {}).get("extra_meta", {}).get("used_layers", []) or [])
    cond_list_by_ldt: Dict[Tuple[int, int], List[ParsedConductor]] = {}
    cond_by_layer: Dict[int, List[ParsedConductor]] = {}
    for cname, cond in parsed_proc.conductors.items():
        if not cond.is_metal_like:
            continue
        cond_list_by_ldt.setdefault((cond.gds_layer, cond.gds_datatype), []).append(cond)
        cond_by_layer.setdefault(cond.gds_layer, []).append(cond)

    def _pick_primary_cond(cands: List[ParsedConductor]) -> ParsedConductor:
        if len(cands) == 1:
            return cands[0]
        for c in cands:
            if c.name in used_layers_hint:
                return c
        # Default to lowest z_bot (e.g. active MIM top plate QT1 directly above MT instead of stepped-up QT)
        return min(cands, key=lambda c: c.z_bot_um)

    # Primary conductor lookup (for label resolution) + 1-to-many lists for BOTH conductors & vias!
    cond_by_ldt: Dict[Tuple[int, int], ParsedConductor] = {
        k: _pick_primary_cond(v) for k, v in cond_list_by_ldt.items()
    }

    via_list_by_ldt: Dict[Tuple[int, int], List[ParsedVia]] = {}
    for vname, via in parsed_proc.vias.items():
        via_list_by_ldt.setdefault((via.gds_layer, via.gds_datatype), []).append(via)

    # Group raw polygons & paths by conductor layer and via layer (scaled to um)
    raw_cond_polys: Dict[str, List[gdstk.Polygon]] = {}
    raw_via_polys: Dict[str, List[gdstk.Polygon]] = {}
    n_vias_raw_unique = 0

    _unit_scale = abs(scale_um - 1.0) < 1e-9

    def _collect_poly(poly_obj: gdstk.Polygon, lnum: int, dt: int):
        nonlocal n_vias_raw_unique
        c_list = cond_list_by_ldt.get((lnum, dt))
        v_list = via_list_by_ldt.get((lnum, dt))
        if not c_list and not v_list:
            return
        if _unit_scale:
            p_um = poly_obj
            if len(p_um.points) < 3 or abs(float(p_um.area())) < 1e-8:
                return
        else:
            pts = np.asarray(poly_obj.points, dtype=np.float64) * scale_um
            if len(pts) < 3:
                return
            p_um = gdstk.Polygon(pts, layer=lnum, datatype=dt)
            if abs(float(p_um.area())) < 1e-8:
                return
        if c_list:
            for cond in c_list:
                raw_cond_polys.setdefault(cond.name, []).append(p_um)
        if v_list:
            n_vias_raw_unique += 1
            for via in v_list:
                raw_via_polys.setdefault(via.name, []).append(p_um)

    for poly in flat_cell.polygons:
        _collect_poly(poly, poly.layer, poly.datatype)
    for path in flat_cell.paths:
        for poly in path.to_polygons():
            _collect_poly(poly, poly.layer, poly.datatype)

    # Extract all GDS text labels (scaled to um)
    raw_labels: List[Tuple[str, np.ndarray, int, int]] = []
    for lbl in flat_cell.labels:
        txt = lbl.text.strip()
        if not txt:
            continue
        xy = np.asarray(lbl.origin, dtype=np.float64) * scale_um
        raw_labels.append((txt, xy, int(lbl.layer), int(lbl.texttype)))

    # Boolean OR merge per conductor layer + optional 2D etch bias + spacing estimation
    merged_cond_polys: Dict[str, List[gdstk.Polygon]] = {}
    layer_spacings: Dict[str, float] = {}
    total_area_gds_um2 = 0.0
    n_slots_healed_total = 0
    # Compute effective CMP slot healing cap (<= lambda_min / 50 when f_max_hz is provided)
    # Thick-metal physics guard (Defect 3): warn if thick RF metal (>=1.5 um) is downgraded to nl1/nt1
    max_cond_thick_um = max((c.thickness_um for c in parsed_proc.conductors.values()), default=0.0)
    _early_warnings: List[str] = []
    if max_cond_thick_um >= 1.5 and (int(n_lanes) < 2 or int(nt_thick) < 2):
        _early_warnings.append(
            f"THICK_METAL_UNDER_RESOLVED: process has thick metal ({max_cond_thick_um:.2f} um >= 1.5 um) "
            f"but n_lanes={n_lanes}, nt_thick={nt_thick} (< 2); skin/crowding accuracy will degrade."
        )

    # Wavelength-aware mmWave ground/panel dispersion guard (Defect 4):
    # Prevent coarse ground planes (e.g. 85-130 um) from shifting >50 GHz silicon/substrate modes.
    _compact_chip_mode = bool(compress_rf_moms or compress_bypass_moms)
    if f_max_hz is not None and float(f_max_hz) >= 25e9:
        eps_max_sub = max((float(ly.eps_r) for ly in parsed_proc.dielectric_layers), default=4.2)
        lam_sub_um = (2.99792458e8 / (float(f_max_hz) * math.sqrt(max(eps_max_sub, 1.0)))) * 1e6
        if _compact_chip_mode:
            gnd_cap = max(16.0, lam_sub_um / 28.0)
            seg_cap = max(10.0, lam_sub_um / 45.0)
        else:
            gnd_cap = max(18.0, lam_sub_um / 22.0)
            seg_cap = max(9.0, lam_sub_um / 45.0)
        if float(gnd_outer_seg_um) > gnd_cap:
            gnd_outer_seg_um = gnd_cap
        if float(max_seg_um) > seg_cap:
            max_seg_um = seg_cap
        if max_panel_um is not None and float(max_panel_um) > gnd_cap:
            max_panel_um = gnd_cap
        elif max_panel_um is None and float(f_max_hz) >= 40e9:
            max_panel_um = gnd_cap
    elif f_max_hz is not None and 0.0 < float(f_max_hz) <= 2.5e9:
        # Electrically tiny DC/low-GHz regime (lambda > 60 mm): relax default longitudinal
        # segment length on non-capacitor layouts (min vertical conductor gap >= 2.0 um),
        # preserving fine panel aspect ratios on close-gap MIM/parallel-plate capacitors.
        _act_cs = [parsed_proc.conductors[cn] for cn in raw_cond_polys.keys() if cn in parsed_proc.conductors]
        _min_vgap = 1e9
        for _i in range(len(_act_cs)):
            for _j in range(_i + 1, len(_act_cs)):
                _a, _b = _act_cs[_i], _act_cs[_j]
                _vg = max(0.0, max(_a.z_bot_um - (_b.z_bot_um + _b.thickness_um), _b.z_bot_um - (_a.z_bot_um + _a.thickness_um)))
                if _vg < _min_vgap:
                    _min_vgap = _vg
        if _min_vgap >= 2.0:
            if abs(float(max_seg_um) - 9.0) < 1e-6:
                max_seg_um = 22.0
            if abs(float(gnd_outer_seg_um) - 28.0) < 1e-6:
                gnd_outer_seg_um = 40.0

    eff_heal_um = float(heal_slots_um) if (heal_slots_um is not None and heal_slots_um > 0.0) else 0.0
    if eff_heal_um > 0.0 and f_max_hz is not None and f_max_hz > 0.0:
        # Assume max eps_r ~ 4.2 in BEOL oxide -> lambda_min_um = c / (f_max * sqrt(eps_r)) * 1e6
        lam_min_um = (2.99792458e8 / (float(f_max_hz) * 2.05)) * 1e6
        eff_heal_um = min(eff_heal_um, lam_min_um / 50.0)

    healed_slots_by_layer: Dict[str, List[gdstk.Polygon]] = {}
    for cname, plist in raw_cond_polys.items():
        merged = _union_welding_abutting(plist, weld_um=5e-4)
        if not merged:
            continue
        if eff_heal_um > 0.0:
            merged, n_h_lay, h_fills = _heal_cmp_slots_layer(merged, max_slot_um=eff_heal_um * gs, return_filled=True)
            n_slots_healed_total += n_h_lay
            if h_fills:
                healed_slots_by_layer[cname] = h_fills
        merged_cond_polys[cname] = merged
        total_area_gds_um2 += sum(abs(float(p.area())) for p in merged)

    # P1-5 Flattened GDS fallback: if compress_rf_moms=True and no hierarchical RF MOM cells were found,
    # detect compact multi-layer fine-pitch interdigitated comb clusters (width <= 0.45 um, >= 3 layers)!
    if compress_rf_moms and not rf_mom_substructures and len(merged_cond_polys) >= 3:
        _fine_cand: List[Tuple[str, int, Tuple[float, float, float, float], float]] = []
        for _cn, _plist in merged_cond_polys.items():
            for _pi, _p in enumerate(_plist):
                if len(_p.points) >= 30:
                    _w_est = _estimate_island_width_um(_p)
                    _bb = _p.bounding_box()
                    if _bb is not None and _w_est <= 0.65:
                        _bw = float(_bb[1][0] - _bb[0][0])
                        _bh = float(_bb[1][1] - _bb[0][1])
                        if 3.0 <= max(_bw, _bh) <= 65.0 and min(_bw, _bh) >= 2.0:
                            _fine_cand.append((_cn, _pi, (float(_bb[0][0]), float(_bb[0][1]), float(_bb[1][0]), float(_bb[1][1])), abs(float(_p.area()))))
        if len(_fine_cand) >= 6:
            # Cluster overlapping fine-pitch multi-layer comb polygons by bbox overlap
            _nf_c = len(_fine_cand)
            _fp = list(range(_nf_c))
            def _ffind(a):
                while _fp[a] != a: _fp[a] = _fp[_fp[a]]; a = _fp[a]
                return a
            for _i in range(_nf_c):
                _b1 = _fine_cand[_i][2]
                for _j in range(_i + 1, _nf_c):
                    _b2 = _fine_cand[_j][2]
                    if not (_b1[2] + 1.0 < _b2[0] or _b2[2] + 1.0 < _b1[0] or _b1[3] + 1.0 < _b2[1] or _b2[3] + 1.0 < _b1[1]):
                        _ra, _rb = _ffind(_i), _ffind(_j)
                        if _ra != _rb: _fp[_ra] = _rb
            _fclus: Dict[int, List[int]] = {}
            for _i in range(_nf_c):
                _fclus.setdefault(_ffind(_i), []).append(_i)
            _drop_by_layer: Dict[str, Set[int]] = {}
            for _cid, _idxs in _fclus.items():
                _lays = {_fine_cand[_k][0] for _k in _idxs}
                if len(_lays) >= 3:
                    _bx0 = min(_fine_cand[_k][2][0] for _k in _idxs)
                    _by0 = min(_fine_cand[_k][2][1] for _k in _idxs)
                    _bx1 = max(_fine_cand[_k][2][2] for _k in _idxs)
                    _by1 = max(_fine_cand[_k][2][3] for _k in _idxs)
                    # Only compress when embedded inside a larger circuit (total area > 3x cluster area)
                    _c_area = (_bx1 - _bx0) * (_by1 - _by0)
                    if total_area_gds_um2 > 3.0 * _c_area:
                        for _k in _idxs:
                            _drop_by_layer.setdefault(_fine_cand[_k][0], set()).add(_fine_cand[_k][1])
                        # Also drop tiny fine finger islands strictly inside this RF MOM bbox on those layers
                        for _cn in _lays:
                            for _pi, _p in enumerate(merged_cond_polys[_cn]):
                                _bb = _p.bounding_box()
                                if _bb is not None and _bb[0][0] >= _bx0 - 0.5 and _bb[1][0] <= _bx1 + 0.5 and _bb[0][1] >= _by0 - 0.5 and _bb[1][1] <= _by1 + 0.5:
                                    _drop_by_layer.setdefault(_cn, set()).add(_pi)
                        rf_mom_substructures.append({
                            "inst_id": len(rf_mom_substructures),
                            "arch_id": f"FLAT_RFMOM_{len(rf_mom_substructures)}",
                            "cell_name": f"flat_rf_mom_{len(rf_mom_substructures)}",
                            "archetype": None,
                            "center_um": (0.5 * (_bx0 + _bx1), 0.5 * (_by0 + _by1)),
                            "rot_deg": 0,
                            "mirror_x": False,
                            "tap_pos_global": (_bx0, 0.5 * (_by0 + _by1)),
                            "tap_neg_global": (_bx1, 0.5 * (_by0 + _by1)),
                            "bbox_global_um": (_bx0, _by0, _bx1, _by1),
                            "layers": sorted(_lays),
                        })
            if _drop_by_layer:
                for _cn, _dset in _drop_by_layer.items():
                    merged_cond_polys[_cn] = [p for idx_p, p in enumerate(merged_cond_polys[_cn]) if idx_p not in _dset]
                    if not merged_cond_polys[_cn]:
                        del merged_cond_polys[_cn]

    raw_merged_by_layer: Dict[str, List[gdstk.Polygon]] = {k: list(v) for k, v in merged_cond_polys.items()}
    island_spacings_by_layer: Dict[str, List[float]] = {}
    total_area_gds_um2 = 0.0
    for cname in list(merged_cond_polys.keys()):
        merged = merged_cond_polys[cname]
        per_isl_sp_pre = _estimate_per_island_spacings_um(merged, default_isolated_um=5.0)
        sp_um = min(per_isl_sp_pre) if per_isl_sp_pre else 5.0
        layer_spacings[cname] = sp_um
        if apply_bias:
            # Evaluate conductor etch bias per island using each island's local (width, spacing)!
            biased = []
            for p_idx_b, p in enumerate(merged):
                w_est = _estimate_island_width_um(p)
                sp_i = per_isl_sp_pre[p_idx_b] if p_idx_b < len(per_isl_sp_pre) else sp_um
                b_um = _eval_bias(cname, w_est, sp_i)
                if abs(b_um) > 1e-4:
                    off = gdstk.offset([p], b_um, join="miter", precision=1e-4, use_union=True)
                    biased.extend(off if off else [p])
                else:
                    biased.append(p)
            merged = gdstk.boolean(biased, [], "or", precision=1e-4) if biased else merged
        merged_cond_polys[cname] = merged
        island_spacings_by_layer[cname] = _estimate_per_island_spacings_um(merged, default_isolated_um=5.0)
        total_area_gds_um2 += sum(abs(float(p.area())) for p in merged)

    # Cross-layer overlap vertex injection for vertically close conductor layers (<= 3.0 um gap: MIM, MOM, crossovers!)
    cross_xy_by_metal: Dict[str, List[Tuple[Tuple[float, float, float, float], np.ndarray, float]]] = {}
    active_cnames = list(merged_cond_polys.keys())
    for i_l1 in range(len(active_cnames)):
        c1 = active_cnames[i_l1]
        cd1 = parsed_proc.conductors[c1]
        z1_lo, z1_hi = cd1.z_bot_um, cd1.z_bot_um + cd1.thickness_um
        for i_l2 in range(i_l1 + 1, len(active_cnames)):
            c2 = active_cnames[i_l2]
            cd2 = parsed_proc.conductors[c2]
            z2_lo, z2_hi = cd2.z_bot_um, cd2.z_bot_um + cd2.thickness_um
            z_gap = max(0.0, max(z1_lo - z2_hi, z2_lo - z1_hi))
            if z_gap > 0.35:
                continue
            ov_polys = gdstk.boolean(merged_cond_polys[c1], merged_cond_polys[c2], "and", precision=1e-4)
            for ovp in ov_polys:
                if abs(float(ovp.area())) < 0.25:
                    continue
                obb = ovp.bounding_box()
                if obb is None:
                    continue
                obox = (float(obb[0][0]), float(obb[0][1]), float(obb[1][0]), float(obb[1][1]))
                opts = np.asarray(ovp.points, dtype=np.float64)
                cross_xy_by_metal.setdefault(c1, []).append((obox, opts, z_gap))
                cross_xy_by_metal.setdefault(c2, []).append((obox, opts, z_gap))

    # Signal-footprint-guided local refinement for wide reference ground planes (0.35 < z_gap <= 14.0 um)
    # Records (x_bands, y_bands, min_z_gap) for each wide lower conductor overlapping a narrower upper conductor!
    gnd_proj_by_metal: Dict[str, List[Tuple[List[Tuple[float, float]], List[Tuple[float, float]], float]]] = {}
    tight_microstrip_boxes: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for i_lo in range(len(active_cnames)):
        c_lo = active_cnames[i_lo]
        cd_lo = parsed_proc.conductors[c_lo]
        z_lo_hi = cd_lo.z_bot_um + cd_lo.thickness_um
        # Quick check: does c_lo contain at least one wide ground-like island?
        wide_lo = [
            p for p in merged_cond_polys[c_lo]
            if abs(float(p.area())) >= 700.0 and _estimate_island_width_um(p) >= 16.0
        ]
        if not wide_lo:
            continue
        for i_hi in range(len(active_cnames)):
            if i_hi == i_lo:
                continue
            c_hi = active_cnames[i_hi]
            cd_hi = parsed_proc.conductors[c_hi]
            z_gap = cd_hi.z_bot_um - z_lo_hi
            if not (0.35 < z_gap <= 14.0):
                continue
            # Check if upper layer has narrower signal-like strips overlapping the wide ground plane
            ov_g = gdstk.boolean(wide_lo, merged_cond_polys[c_hi], "and", precision=1e-4)
            if not ov_g:
                continue
            x_bands: List[Tuple[float, float]] = []
            y_bands: List[Tuple[float, float]] = []
            pad = min(max(1.5 * z_gap, 2.5), 7.5)
            for ovp in ov_g:
                _ov_area = abs(float(ovp.area()))
                if _ov_area < 10.0 or _ov_area >= 8000.0:
                    continue  # tiny fragment or giant perforated power/ground plane, not an RF signal trace
                w_sig = _estimate_island_width_um(ovp)
                if w_sig >= 16.0:
                    continue  # another wide plate, not a signal trace
                if z_gap <= 4.0:
                    obb_ms = ovp.bounding_box()
                    if obb_ms is not None:
                        tight_microstrip_boxes.setdefault(c_hi, []).append((
                            float(obb_ms[0][0]), float(obb_ms[0][1]),
                            float(obb_ms[1][0]), float(obb_ms[1][1]),
                        ))
                opts = _clean_ring(np.asarray(ovp.points, dtype=np.float64), tol=1e-4)
                if len(opts) < 4:
                    continue
                ox_u = _cluster_coords(list(opts[:, 0]), tol=0.05)
                oy_u = _cluster_coords(list(opts[:, 1]), tol=0.05)
                # Detect narrow X-spans (vertical signal legs) and narrow Y-spans (horizontal signal legs)
                if len(ox_u) >= 2 and len(oy_u) >= 2:
                    for ix_o in range(len(ox_u) - 1):
                        w_ix = float(ox_u[ix_o + 1] - ox_u[ix_o])
                        if 0.4 <= w_ix <= max(16.0, 2.2 * w_sig):
                            xm_o = 0.5 * float(ox_u[ix_o] + ox_u[ix_o + 1])
                            # Check if this X strip actually belongs to ovp interior (at least one Y interval inside)
                            ys_mid = 0.5 * (oy_u[:-1] + oy_u[1:])
                            pts_t = np.column_stack([np.full_like(ys_mid, xm_o), ys_mid])
                            in_m = np.asarray(gdstk.inside(pts_t, [ovp]), dtype=bool)
                            if np.any(in_m) and float(np.sum((oy_u[1:] - oy_u[:-1])[in_m])) > w_ix * 1.1:
                                x_bands.append((float(ox_u[ix_o]), float(ox_u[ix_o + 1])))
                    for iy_o in range(len(oy_u) - 1):
                        w_iy = float(oy_u[iy_o + 1] - oy_u[iy_o])
                        if 0.4 <= w_iy <= max(16.0, 2.2 * w_sig):
                            ym_o = 0.5 * float(oy_u[iy_o] + oy_u[iy_o + 1])
                            xs_mid = 0.5 * (ox_u[:-1] + ox_u[1:])
                            pts_t = np.column_stack([xs_mid, np.full_like(xs_mid, ym_o)])
                            in_m = np.asarray(gdstk.inside(pts_t, [ovp]), dtype=bool)
                            if np.any(in_m) and float(np.sum((ox_u[1:] - ox_u[:-1])[in_m])) > w_iy * 1.1:
                                y_bands.append((float(oy_u[iy_o]), float(oy_u[iy_o + 1])))
            if x_bands or y_bands:
                gnd_proj_by_metal.setdefault(c_lo, []).append((x_bands, y_bands, float(z_gap)))

    # Pre-extract via overlap polygons per layer so Manhattan grids align to via footprints!
    # P0-1: .proc automatic morphological via merging (preserving exact parallel DC resistance & raw area)
    #       + spatial bounding-box pre-filter + per-layer batch metal intersection!
    via_boxes_by_metal: Dict[str, List[Tuple[float, float, float, float]]] = {}
    # Each entry: (via_spec, via_poly, from_ov_polys, to_ov_polys, eff_area_um2, is_offset, r_override_ohm, k_merged)
    validated_vias: List[Tuple[ParsedVia, gdstk.Polygon, List[gdstk.Polygon], List[gdstk.Polygon], float, bool, Optional[float], int]] = []
    n_vias_raw = n_vias_raw_unique
    n_vias_merged_blocks = 0

    def _via_dz_um(vn: str) -> float:
        vs = parsed_proc.vias[vn]
        cf = parsed_proc.conductors.get(vs.from_layer)
        ct = parsed_proc.conductors.get(vs.to_layer)
        if cf is None or ct is None:
            return 1e9
        lo, hi = (cf, ct) if cf.z_bot_um <= ct.z_bot_um else (ct, cf)
        return max(0.0, hi.z_bot_um - (lo.z_bot_um + lo.thickness_um))

    # Precompute bounding boxes of merged conductor polygons once per layer for fast O(1) spatial filtering
    cond_bbs_by_layer: Dict[str, np.ndarray] = {}
    for _cn, _plist in merged_cond_polys.items():
        _bbs = []
        for _p in _plist:
            _bb = _p.bounding_box()
            if _bb is not None:
                _bbs.append((float(_bb[0][0]), float(_bb[0][1]), float(_bb[1][0]), float(_bb[1][1])))
            else:
                _bbs.append((1e30, 1e30, -1e30, -1e30))
        cond_bbs_by_layer[_cn] = np.asarray(_bbs, dtype=np.float64) if _bbs else np.empty((0, 4), dtype=np.float64)

    # Process shared-GDS vias in shortest vertical span (dz) order!
    # Etch-stop physics: a via mask descending from top metal stops on the FIRST (highest) metal it hits
    # (e.g. MKTOPMIM / HY / HT) and NEVER punches through it to short into BOTMIM / QY / QT below!
    claimed_by_via_key: Dict[Tuple[int, int, str], List[gdstk.Polygon]] = {}
    for vname in sorted(raw_via_polys.keys(), key=_via_dz_um):
        vplist = raw_via_polys[vname]
        via_spec = parsed_proc.vias[vname]
        m_from = merged_cond_polys.get(via_spec.from_layer)
        m_to = merged_cond_polys.get(via_spec.to_layer)
        if not m_from or not m_to:
            continue
        cf_s = parsed_proc.conductors[via_spec.from_layer]
        ct_s = parsed_proc.conductors[via_spec.to_layer]
        top_m_name = via_spec.to_layer if ct_s.z_bot_um >= cf_s.z_bot_um else via_spec.from_layer
        v_key = (via_spec.gds_layer, via_spec.gds_datatype, top_m_name)
        lo_c, hi_c = (cf_s, ct_s) if cf_s.z_bot_um <= ct_s.z_bot_um else (ct_s, cf_s)
        dz_v_m = max(abs((hi_c.z_bot_um - (lo_c.z_bot_um + lo_c.thickness_um)) * 1e-6),
                     max(via_spec.thickness_um * 1e-6, 0.05e-6))

        # Determine morphological merge distance from .proc (with safe fallback for dense raw arrays)
        d_merge = 0.0
        if merge_vias and len(vplist) >= 2:
            if via_spec.merge_dist_um is not None and via_spec.merge_dist_um > 0.0:
                d_merge = float(via_spec.merge_dist_um) * gs
            elif len(vplist) >= 64:
                sample_sides = []
                for sp in vplist[:64]:
                    sbb = sp.bounding_box()
                    if sbb is not None:
                        sample_sides.append(max(float(sbb[1][0] - sbb[0][0]), float(sbb[1][1] - sbb[0][1])))
                w_med = float(np.median(sample_sides)) if sample_sides else 0.2
                d_merge = min(max(1.5 * w_med, 0.20), 1.50)

        did_morph_merge = False
        raw_cx = raw_cy = raw_ar = None
        # P0-9 & P1-22: Record raw via centers/bboxes/areas for exact parallel resistance
        # AND island-pair-scoped morphological closing (prevents cross-net bridging & ghost vias!)
        n_rv = len(vplist)
        raw_cx = np.empty(n_rv, dtype=np.float64)
        raw_cy = np.empty(n_rv, dtype=np.float64)
        raw_ar = np.empty(n_rv, dtype=np.float64)
        raw_bbs = np.empty((n_rv, 4), dtype=np.float64)
        for idx_r, rp in enumerate(vplist):
            rbb = rp.bounding_box()
            if rbb is not None:
                rx0, ry0, rx1, ry1 = float(rbb[0][0]), float(rbb[0][1]), float(rbb[1][0]), float(rbb[1][1])
                raw_cx[idx_r] = 0.5 * (rx0 + rx1)
                raw_cy[idx_r] = 0.5 * (ry0 + ry1)
                raw_ar[idx_r] = abs(float(rp.area()))
                raw_bbs[idx_r] = (rx0, ry0, rx1, ry1)
            else:
                raw_cx[idx_r] = raw_cy[idx_r] = raw_ar[idx_r] = 0.0
                raw_bbs[idx_r] = (0.0, 0.0, 0.0, 0.0)

        mf_bbs = cond_bbs_by_layer[via_spec.from_layer]
        mt_bbs = cond_bbs_by_layer[via_spec.to_layer]
        claimed_here = claimed_by_via_key.get(v_key, [])

        # Helper to compute exact equivalent parallel resistance & raw area for a merged via block
        def _merged_via_equiv(ov_poly: gdstk.Polygon, ov_area_um2: float) -> Tuple[float, Optional[float], int]:
            if n_rv < 2:
                return ov_area_um2, None, 1
            obb = ov_poly.bounding_box()
            if obb is None:
                return ov_area_um2, None, 1
            ox0, oy0, ox1, oy1 = float(obb[0][0]), float(obb[0][1]), float(obb[1][0]), float(obb[1][1])
            in_bb = np.where((raw_cx >= ox0 - 1e-4) & (raw_cx <= ox1 + 1e-4) &
                             (raw_cy >= oy0 - 1e-4) & (raw_cy <= oy1 + 1e-4))[0]
            if len(in_bb) <= 1:
                return ov_area_um2, None, 1
            bb_a = max((ox1 - ox0) * (oy1 - oy0), 1e-12)
            if len(ov_poly.points) > 4 or abs(ov_area_um2 - bb_a) > 0.01 * bb_a:
                pts_cand = np.column_stack([raw_cx[in_bb], raw_cy[in_bb]])
                in_poly = np.asarray(gdstk.inside(pts_cand, [ov_poly]), dtype=bool)
                in_bb = in_bb[in_poly]
            k_raw = len(in_bb)
            if k_raw <= 1:
                return ov_area_um2, None, 1
            sub_ar = raw_ar[in_bb]
            raw_sum = float(np.sum(sub_ar))
            if raw_sum > 1.05 * ov_area_um2:
                med_a = max(float(np.median(sub_ar)), 1e-6)
                k_eff = max(1, int(round(ov_area_um2 / med_a)))
                a_eff_out = ov_area_um2
                scale_ov = ov_area_um2 / max(raw_sum, 1e-12)
            else:
                k_eff = k_raw
                a_eff_out = max(raw_sum, 1e-6)
                scale_ov = 1.0

            r_eq, _ = compute_via_resistance_ohm(
                via_spec, a_eff_out, dz_v_m,
                k_merged=k_eff, raw_areas_um2=sub_ar.tolist(), scale_overlap=scale_ov, rel_tol=0.15,
            )
            return a_eff_out, r_eq, k_eff

        def _has_raw_via_witness(ov_poly: gdstk.Polygon, grp_idx: Optional[np.ndarray] = None) -> bool:
            """P1-22: Reject any morphological bridge sliver containing zero original raw vias."""
            obb = ov_poly.bounding_box()
            if obb is None:
                return False
            ox0, oy0, ox1, oy1 = float(obb[0][0]), float(obb[0][1]), float(obb[1][0]), float(obb[1][1])
            bbs_src = raw_bbs if grp_idx is None else raw_bbs[grp_idx]
            hit_m = (
                (bbs_src[:, 0] <= ox1 + 1e-4) & (bbs_src[:, 2] >= ox0 - 1e-4) &
                (bbs_src[:, 1] <= oy1 + 1e-4) & (bbs_src[:, 3] >= oy0 - 1e-4)
            )
            hit_loc = np.where(hit_m)[0]
            if len(hit_loc) == 0:
                return False
            g_hits = hit_loc if grp_idx is None else grp_idx[hit_loc]
            # Fast check: any raw via center strictly inside ov_poly
            pts_c = np.column_stack([raw_cx[g_hits], raw_cy[g_hits]])
            if np.any(gdstk.inside(pts_c, [ov_poly])):
                return True
            # Corner-touching fallback: exact boolean intersection against candidate raw vias
            for gi_r in g_hits[:16]:
                if gdstk.boolean([ov_poly], [vplist[int(gi_r)]], "and", precision=1e-4):
                    return True
            return False

        def _assign_raw_vias_to_islands(m_polys: List[gdstk.Polygon], m_bbs: np.ndarray) -> np.ndarray:
            """Vectorized assignment of each raw via center to its enclosing merged metal island."""
            owner = np.full(n_rv, -1, dtype=np.int32)
            for mi, mp in enumerate(m_polys):
                mx0, my0, mx1, my1 = float(m_bbs[mi, 0]), float(m_bbs[mi, 1]), float(m_bbs[mi, 2]), float(m_bbs[mi, 3])
                cand = np.where(
                    (owner < 0) &
                    (raw_cx >= mx0 - 1e-4) & (raw_cx <= mx1 + 1e-4) &
                    (raw_cy >= my0 - 1e-4) & (raw_cy <= my1 + 1e-4)
                )[0]
                if len(cand) == 0:
                    continue
                bb_a = max((mx1 - mx0) * (my1 - my0), 1e-12)
                if len(mp.points) <= 4 and abs(abs(float(mp.area())) - bb_a) <= 0.005 * bb_a:
                    owner[cand] = mi
                else:
                    pts = np.column_stack([raw_cx[cand], raw_cy[cand]])
                    ins = np.asarray(gdstk.inside(pts, [mp]), dtype=bool)
                    owner[cand[ins]] = mi
            return owner

        ov_both_bbs: List[Tuple[float, float, float, float]] = []
        v_unmatched_cands: List[gdstk.Polygon] = []
        v_unmatched_bbs: List[Tuple[float, float, float, float]] = []

        if d_merge > 0.0:
            # P1-22: Partition raw vias by (m_from_island, m_to_island) pair BEFORE morphological
            # closing, and clip every merged via strictly against its own (m_from[fi], m_to[ti])!
            via_fi = _assign_raw_vias_to_islands(m_from, mf_bbs)
            via_ti = _assign_raw_vias_to_islands(m_to, mt_bbs)
            groups_ft: Dict[Tuple[int, int], List[int]] = {}
            unmatched_idx: List[int] = []
            for idx_r in range(n_rv):
                fi_r = int(via_fi[idx_r])
                ti_r = int(via_ti[idx_r])
                if fi_r >= 0 and ti_r >= 0:
                    groups_ft.setdefault((fi_r, ti_r), []).append(idx_r)
                else:
                    unmatched_idx.append(idx_r)

            r_off = 0.52 * d_merge
            for (fi_r, ti_r), g_indices in groups_ft.items():
                grp_polys = [vplist[k] for k in g_indices]
                if len(grp_polys) >= 2:
                    v_exp = gdstk.offset(grp_polys, r_off, join="miter", precision=1e-4)
                    v_uni = gdstk.boolean(v_exp, [], "or", precision=1e-4) if v_exp else []
                    v_grp = gdstk.offset(v_uni, -r_off, join="miter", precision=1e-4, use_union=True) if v_uni else []
                    did_morph_merge = True
                else:
                    v_grp = grp_polys
                if claimed_here and v_grp:
                    v_grp = gdstk.boolean(v_grp, claimed_here, "not", precision=1e-4)
                if not v_grp:
                    continue
                n_vias_merged_blocks += len(v_grp)
                # Strictly clip to this group's exact (m_from[fi_r], m_to[ti_r]) metal pair!
                ov_f = gdstk.boolean(v_grp, [m_from[fi_r]], "and", precision=1e-4)
                ov_b = gdstk.boolean(ov_f, [m_to[ti_r]], "and", precision=1e-4) if ov_f else []
                grp_arr = np.asarray(g_indices, dtype=np.int32)
                for ovp in ov_b:
                    a_um2 = abs(float(ovp.area()))
                    if a_um2 < 1e-6:
                        continue
                    if not _has_raw_via_witness(ovp, grp_arr):
                        continue
                    a_eff_um2, r_eq, k_eff = _merged_via_equiv(ovp, a_um2)
                    validated_vias.append((via_spec, ovp, [ovp], [ovp], a_eff_um2, False, r_eq, k_eff))
                    claimed_by_via_key.setdefault(v_key, []).append(ovp)
                    bb = ovp.bounding_box()
                    if bb is not None:
                        box = (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
                        ov_both_bbs.append(box)
                        via_boxes_by_metal.setdefault(via_spec.from_layer, []).append(box)
                        via_boxes_by_metal.setdefault(via_spec.to_layer, []).append(box)

            # Edge/offset raw vias (center outside one metal): plain boolean-or ONLY (zero dilation!)
            if unmatched_idx:
                u_polys = [vplist[k] for k in unmatched_idx]
                v_u = gdstk.boolean(u_polys, [], "or", precision=1e-4)
                if claimed_here and v_u:
                    v_u = gdstk.boolean(v_u, claimed_here, "not", precision=1e-4)
                for vp in (v_u or []):
                    if abs(float(vp.area())) < 1e-6:
                        continue
                    vbb = vp.bounding_box()
                    if vbb is None:
                        continue
                    vx0, vy0, vx1, vy1 = float(vbb[0][0]), float(vbb[0][1]), float(vbb[1][0]), float(vbb[1][1])
                    if not np.any((mf_bbs[:, 0] <= vx1 + 1e-4) & (mf_bbs[:, 2] >= vx0 - 1e-4) &
                                  (mf_bbs[:, 1] <= vy1 + 1e-4) & (mf_bbs[:, 3] >= vy0 - 1e-4)):
                        continue
                    if not np.any((mt_bbs[:, 0] <= vx1 + 1e-4) & (mt_bbs[:, 2] >= vx0 - 1e-4) &
                                  (mt_bbs[:, 1] <= vy1 + 1e-4) & (mt_bbs[:, 3] >= vy0 - 1e-4)):
                        continue
                    v_unmatched_cands.append(vp)
                    v_unmatched_bbs.append((vx0, vy0, vx1, vy1))
        else:
            v_merged = gdstk.boolean(vplist, [], "or", precision=1e-4)
            if claimed_here and v_merged:
                v_merged = gdstk.boolean(v_merged, claimed_here, "not", precision=1e-4)
            for vp in (v_merged or []):
                if abs(float(vp.area())) < 1e-6:
                    continue
                vbb = vp.bounding_box()
                if vbb is None:
                    continue
                vx0, vy0, vx1, vy1 = float(vbb[0][0]), float(vbb[0][1]), float(vbb[1][0]), float(vbb[1][1])
                if not np.any((mf_bbs[:, 0] <= vx1 + 1e-4) & (mf_bbs[:, 2] >= vx0 - 1e-4) &
                              (mf_bbs[:, 1] <= vy1 + 1e-4) & (mf_bbs[:, 3] >= vy0 - 1e-4)):
                    continue
                if not np.any((mt_bbs[:, 0] <= vx1 + 1e-4) & (mt_bbs[:, 2] >= vx0 - 1e-4) &
                              (mt_bbs[:, 1] <= vy1 + 1e-4) & (mt_bbs[:, 3] >= vy0 - 1e-4)):
                    continue
                v_unmatched_cands.append(vp)
                v_unmatched_bbs.append((vx0, vy0, vx1, vy1))

        if not v_unmatched_cands:
            continue
        v_cands = v_unmatched_cands
        v_cand_bbs = v_unmatched_bbs
        n_vias_merged_blocks += len(v_cands)

        # Restrict m_from / m_to to polygons overlapping union bbox of surviving non-morph via candidates
        vc_arr = np.asarray(v_cand_bbs, dtype=np.float64)
        ux0, uy0 = float(np.min(vc_arr[:, 0])) - 1e-3, float(np.min(vc_arr[:, 1])) - 1e-3
        ux1, uy1 = float(np.max(vc_arr[:, 2])) + 1e-3, float(np.max(vc_arr[:, 3])) + 1e-3
        mf_mask = (mf_bbs[:, 0] <= ux1) & (mf_bbs[:, 2] >= ux0) & (mf_bbs[:, 1] <= uy1) & (mf_bbs[:, 3] >= uy0)
        mt_mask = (mt_bbs[:, 0] <= ux1) & (mt_bbs[:, 2] >= ux0) & (mt_bbs[:, 1] <= uy1) & (mt_bbs[:, 3] >= uy0)
        m_from_near = [m_from[i] for i in np.where(mf_mask)[0]]
        m_to_near = [m_to[i] for i in np.where(mt_mask)[0]]
        if not m_from_near or not m_to_near:
            continue

        # Batch per-layer metal intersection for non-morph / edge-offset vias
        ov_f_all = gdstk.boolean(v_cands, m_from_near, "and", precision=1e-4)
        ov_both_all = gdstk.boolean(ov_f_all, m_to_near, "and", precision=1e-4) if ov_f_all else []
        for ovp in ov_both_all:
            a_um2 = abs(float(ovp.area()))
            if a_um2 < 1e-6:
                continue
            a_eff_um2, r_eq, k_eff = _merged_via_equiv(ovp, a_um2)
            validated_vias.append((via_spec, ovp, [ovp], [ovp], a_eff_um2, False, r_eq, k_eff))
            claimed_by_via_key.setdefault(v_key, []).append(ovp)
            bb = ovp.bounding_box()
            if bb is not None:
                box = (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
                ov_both_bbs.append(box)
                via_boxes_by_metal.setdefault(via_spec.from_layer, []).append(box)
                via_boxes_by_metal.setdefault(via_spec.to_layer, []).append(box)

        # Offset-via fallback ONLY for rare candidates that had NO aligned overlap
        ob_arr = np.asarray(ov_both_bbs, dtype=np.float64) if ov_both_bbs else np.empty((0, 4), dtype=np.float64)
        mf_near_bbs = mf_bbs[mf_mask]
        mt_near_bbs = mt_bbs[mt_mask]
        for vp, (vx0, vy0, vx1, vy1) in zip(v_cands, v_cand_bbs):
            if len(ob_arr) > 0:
                hit_al = np.any((ob_arr[:, 0] <= vx1 + 1e-4) & (ob_arr[:, 2] >= vx0 - 1e-4) &
                                (ob_arr[:, 1] <= vy1 + 1e-4) & (ob_arr[:, 3] >= vy0 - 1e-4))
                if hit_al:
                    continue
            mf_sub = [m_from_near[i] for i in np.where(
                (mf_near_bbs[:, 0] <= vx1 + 1e-4) & (mf_near_bbs[:, 2] >= vx0 - 1e-4) &
                (mf_near_bbs[:, 1] <= vy1 + 1e-4) & (mf_near_bbs[:, 3] >= vy0 - 1e-4)
            )[0]]
            if not mf_sub:
                continue
            mt_sub = [m_to_near[i] for i in np.where(
                (mt_near_bbs[:, 0] <= vx1 + 1e-4) & (mt_near_bbs[:, 2] >= vx0 - 1e-4) &
                (mt_near_bbs[:, 1] <= vy1 + 1e-4) & (mt_near_bbs[:, 3] >= vy0 - 1e-4)
            )[0]]
            if not mt_sub:
                continue
            ov_from = gdstk.boolean([vp], mf_sub, "and", precision=1e-4)
            if not ov_from:
                continue
            ov_to = gdstk.boolean([vp], mt_sub, "and", precision=1e-4)
            if not ov_to:
                continue
            a_from = sum(abs(float(q.area())) for q in ov_from)
            a_to = sum(abs(float(q.area())) for q in ov_to)
            a_eff = min(a_from, a_to)
            if a_eff >= 1e-6:
                a_eff_um2, r_eq, k_eff = _merged_via_equiv(vp, a_eff)
                validated_vias.append((via_spec, vp, ov_from, ov_to, a_eff_um2, True, r_eq, k_eff))
                claimed_by_via_key.setdefault(v_key, []).append(vp)
                for q in ov_from:
                    bb = q.bounding_box()
                    if bb is not None:
                        via_boxes_by_metal.setdefault(via_spec.from_layer, []).append(
                            (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
                        )
                for q in ov_to:
                    bb = q.bounding_box()
                    if bb is not None:
                        via_boxes_by_metal.setdefault(via_spec.to_layer, []).append(
                            (float(bb[0][0]), float(bb[0][1]), float(bb[1][0]), float(bb[1][1]))
                        )

    # Master PEEC mesh containers
    nodes_xyz: List[np.ndarray] = []
    filaments: List[ArbFilament] = []
    panels: List[SurfacePanel] = []
    port_nodes: Dict[str, int] = {}
    islands: List[_IslandData] = []
    tier_counts = {"manhattan": 0, "manhattan_blocks": 0, "angled_strip": 0, "cutcell": 0}
    same_layer_cuts: List[Tuple[str, int, gdstk.Polygon, np.ndarray, np.ndarray]] = []
    parent_id_counter = 0
    warnings: List[str] = list(_early_warnings)
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ux = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    uy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    total_area_mesh_um2 = 0.0
    max_seg_eff = max_seg_um * gs

    # v7.2 Track B2: First-principles delta(f_max)-anchored geometric progression ratio
    # Targets outer surface slice ~1.15 * delta(f_max) while bounding r <= r_max
    # to prevent mid-band impedance-step overshoot across 1-200 GHz.
    def _skin_z_ratio(cond: ParsedConductor, nt_val: int, base_ratio: float) -> float:
        if nt_val < 3 or f_max_hz is None or f_max_hz <= 1e8 or cond.thickness_um < 0.85:
            return base_ratio if nt_val >= 3 else 2.2
        sig_c = max(float(cond.sigma_S_m), 1e5)
        delta_um = math.sqrt(1.0 / (math.pi * float(f_max_hz) * (4e-7 * math.pi) * sig_c)) * 1e6
        if cond.thickness_um < 2.0 * delta_um:
            return base_ratio
        target_frac = min(0.48 / max(nt_val / 2.0, 1.0), max(0.035, (1.15 * delta_um) / cond.thickness_um))
        r_max = 2.55 if nt_val >= 6 else (2.75 if nt_val >= 5 else 2.65)
        lo_r, hi_r = max(1.8, base_ratio), max(r_max, base_ratio)
        if float(_nonuniform_partition(nt_val, ratio=lo_r)[0]) <= target_frac:
            return lo_r
        for _ in range(20):
            mid_r = 0.5 * (lo_r + hi_r)
            if float(_nonuniform_partition(nt_val, ratio=mid_r)[0]) > target_frac:
                lo_r = mid_r
            else:
                hi_r = mid_r
        return hi_r

    def _skin_lane_ratio(cond: ParsedConductor, w_um: float, nl_val: int, base_ratio: float) -> float:
        """First-principles delta(f_max)-anchored horizontal transverse lane ratio (analog of _skin_z_ratio)."""
        if nl_val < 3 or f_max_hz is None or f_max_hz <= 1e9 or w_um <= 1.5:
            return base_ratio
        sig_c = max(float(cond.sigma_S_m), 1e5)
        delta_um = math.sqrt(1.0 / (math.pi * float(f_max_hz) * (4e-7 * math.pi) * sig_c)) * 1e6
        return compute_skin_lane_ratio(w_um, delta_um, nl_val, base_ratio=base_ratio)

    # Helper to compute z-slices for a conductor
    def _z_slicing(cond: ParsedConductor, nt_override: Optional[int] = None, z_ratio: float = 2.2, force_3d_z: Optional[bool] = None):
        z_bot = cond.z_bot_um * 1e-6
        thick = cond.thickness_um * 1e-6
        z_top = z_bot + thick
        z_mid = 0.5 * (z_bot + z_top)
        if nt_override is not None:
            nt = int(nt_override)
        elif cond.thickness_um <= 0.15:
            # Ultra-thin sheet (e.g. 50 nm SUBGND/ideal reference sheet): geometric thickness is
            # negligible (t << dielectric height); splitting into 25 nm slices doubles DOFs with 0 physics gain.
            nt = 1
        elif cond.thickness_um >= 0.85:
            nt = int(nt_thick)
        else:
            # v7.3 first-principles skin-depth gate for thin metals: only enable nt_thin > 1
            # when t / delta(f_max) > 1.2 (avoids over-splitting electrically thin lower metals
            # where Z current density is already uniform, e.g. thin-metal baluns in high tier).
            nt = int(nt_thin)
            if nt > 1 and f_max_hz is not None and f_max_hz > 0.0:
                sig_c = max(float(cond.sigma_S_m), 1e4)
                delta_um = math.sqrt(1.0 / (math.pi * float(f_max_hz) * (4e-7 * math.pi) * sig_c)) * 1e6
                if cond.thickness_um <= 1.2 * delta_um:
                    nt = 1
        eff_zr = _skin_z_ratio(cond, nt, z_ratio)
        t_fracs = _nonuniform_partition(nt, ratio=eff_zr)
        t_edges = z_bot + np.concatenate([[0.0], np.cumsum(t_fracs)]) * thick
        t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
        _ind_z = independent_z if force_3d_z is None else bool(force_3d_z)
        use_3d_z = bool(_ind_z and nt > 1)
        nz_nodes = nt if use_3d_z else 1
        return z_bot, thick, z_top, z_mid, nt, t_edges, t_centers, use_3d_z, nz_nodes

    # Map each label to its target conductor layer (pre-resolve so port X/Y can align if needed)
    def _resolve_label_layer(lnum: int, dt: int, xy_um: np.ndarray) -> Optional[str]:
        # 1) Exact (layer, datatype) match among active conductor layers
        c = cond_by_ldt.get((lnum, dt))
        if c is not None and c.name in merged_cond_polys:
            return c.name
        # 2) Same GDS layer number (different texttype, common in foundry pin layers)
        for cand in cond_by_layer.get(lnum, []):
            if cand.name in merged_cond_polys:
                return cand.name
        # 3) Geometric fallback: search active conductor layers from TOPMOST physical metal downward
        # (NEVER iterate dict/alphabetical order where bottom M1 hijacks layout text/pin labels over top-metal pads!)
        best_name, best_d = None, 1e9
        pt = xy_um.reshape(1, 2)
        ordered_cnames = sorted(
            merged_cond_polys.keys(),
            key=lambda cn: (
                bool(getattr(parsed_proc.conductors[cn], "is_metal_like", True)),
                float(parsed_proc.conductors[cn].z_bot_um + parsed_proc.conductors[cn].thickness_um),
            ),
            reverse=True,
        )
        for cname in ordered_cnames:
            plist = merged_cond_polys[cname]
            if any(gdstk.inside(pt, plist)):
                return cname
            for p in plist:
                bb = p.bounding_box()
                if bb is None:
                    continue
                dx = max(0.0, bb[0][0] - xy_um[0], xy_um[0] - bb[1][0])
                dy = max(0.0, bb[0][1] - xy_um[1], xy_um[1] - bb[1][1])
                d = math.hypot(dx, dy)
                if d < best_d - 1e-6:
                    best_d = d
                    best_name = cname
        return best_name if best_d < 5.0 else None

    resolved_labels: List[Tuple[str, np.ndarray, str]] = []
    sunk_floating_ports: List[Tuple[str, str, str]] = []
    _pad_layer_names = {"ap", "alpad", "alucap", "pad", "rdl", "al_rdl", "ubm"}
    _down_targets_by_pad: Dict[str, List[str]] = {}
    if sink_floating_pad_ports:
        for _v in parsed_proc.vias.values():
            _cf = parsed_proc.conductors.get(_v.from_layer)
            _ct = parsed_proc.conductors.get(_v.to_layer)
            if _cf is None or _ct is None:
                continue
            _hi, _lo = (_ct, _cf) if _ct.z_bot_um >= _cf.z_bot_um else (_cf, _ct)
            if _hi.name.lower() in _pad_layer_names and _lo.name in merged_cond_polys:
                _down_targets_by_pad.setdefault(_hi.name, [])
                if _lo.name not in _down_targets_by_pad[_hi.name]:
                    _down_targets_by_pad[_hi.name].append(_lo.name)
        for _hn, _los in _down_targets_by_pad.items():
            _los.sort(key=lambda nm: parsed_proc.conductors[nm].z_bot_um, reverse=True)

    for txt, xy, lnum, dt in raw_labels:
        lname = _resolve_label_layer(lnum, dt, xy)
        if lname is not None:
            if (
                sink_floating_pad_ports
                and lname.lower() in _pad_layer_names
                and len(via_boxes_by_metal.get(lname, [])) == 0
                and lname in _down_targets_by_pad
            ):
                _pt = xy.reshape(1, 2)
                _sunk = None
                for _lo_name in _down_targets_by_pad[lname]:
                    _lo_polys = merged_cond_polys.get(_lo_name, [])
                    if _lo_polys and any(gdstk.inside(_pt, _lo_polys)):
                        _sunk = _lo_name
                        break
                    for _lp in _lo_polys:
                        _bb = _lp.bounding_box()
                        if _bb is None:
                            continue
                        _dx = max(0.0, _bb[0][0] - xy[0], xy[0] - _bb[1][0])
                        _dy = max(0.0, _bb[0][1] - xy[1], xy[1] - _bb[1][1])
                        if math.hypot(_dx, _dy) <= 2.0:
                            _sunk = _lo_name
                            break
                    if _sunk:
                        break
                if _sunk is not None:
                    sunk_floating_ports.append((txt, lname, _sunk))
                    warnings.append(
                        f"Auto-sunk floating pad port '{txt}' from '{lname}' (0 connecting vias) down to '{_sunk}'"
                    )
                    lname = _sunk
            resolved_labels.append((txt, xy, lname))
        else:
            warnings.append(f"Unmatched GDS label '{txt}' on layer ({lnum},{dt}) at {xy.tolist()}")

    # Fix #2 & #3: Strictly conformal shared X/Y grids for close parallel-plate overlaps (z_gap <= 0.20 um)
    # Guarantees 100% of facing MIM panels align bit-for-bit (dx=0, dy=0, same size) so ALL facing pairs
    # hit the exact 48-pt coaxial Ghosh (1951) integral in _fast_kernels_v3 instead of non-coaxial GL!
    conformal_mim_grids: Dict[str, List[Tuple[float, float, float, float, float, np.ndarray, np.ndarray]]] = {}
    for i_l1 in range(len(active_cnames)):
        c1 = active_cnames[i_l1]
        cd1 = parsed_proc.conductors[c1]
        z1_lo, z1_hi = cd1.z_bot_um, cd1.z_bot_um + cd1.thickness_um
        for i_l2 in range(i_l1 + 1, len(active_cnames)):
            c2 = active_cnames[i_l2]
            cd2 = parsed_proc.conductors[c2]
            z2_lo, z2_hi = cd2.z_bot_um, cd2.z_bot_um + cd2.thickness_um
            z_gap = max(0.0, max(z1_lo - z2_hi, z2_lo - z1_hi))
            if not (0.0 < z_gap <= 0.20):
                continue
            ov_polys = gdstk.boolean(merged_cond_polys[c1], merged_cond_polys[c2], "and", precision=1e-4)
            for ovp in ov_polys:
                if abs(float(ovp.area())) < 1.0:
                    continue
                obb = ovp.bounding_box()
                if obb is None:
                    continue
                ox0, oy0, ox1, oy1 = float(obb[0][0]), float(obb[0][1]), float(obb[1][0]), float(obb[1][1])
                if (ox1 - ox0) < 1.0 or (oy1 - oy0) < 1.0:
                    continue
                sx_raw = [ox0, ox1]
                sy_raw = [oy0, oy1]
                for cm in (c1, c2):
                    for mp in merged_cond_polys[cm]:
                        mpts = np.asarray(mp.points, dtype=np.float64)
                        for px_m, py_m in mpts:
                            if ox0 + 0.05 < px_m < ox1 - 0.05:
                                sx_raw.append(float(px_m))
                            if oy0 + 0.05 < py_m < oy1 - 0.05:
                                sy_raw.append(float(py_m))
                    for (vx0, vy0, vx1, vy1) in via_boxes_by_metal.get(cm, []):
                        if vx1 >= ox0 - 0.05 and vx0 <= ox1 + 0.05 and vy1 >= oy0 - 0.05 and vy0 <= oy1 + 0.05:
                            for vx_c in (vx0, vx1):
                                if ox0 + 0.08 < vx_c < ox1 - 0.08:
                                    sx_raw.append(float(vx_c))
                            for vy_c in (vy0, vy1):
                                if oy0 + 0.08 < vy_c < oy1 - 0.08:
                                    sy_raw.append(float(vy_c))
                cx_sh = _cluster_coords(sx_raw, tol=0.05)
                cy_sh = _cluster_coords(sy_raw, tol=0.05)
                loc_seg = min(max_seg_eff, max(2.2, 30.0 * z_gap))
                span_x, span_y = ox1 - ox0, oy1 - oy0
                loc_seg_x = max(loc_seg, span_x / 14.0)
                loc_seg_y = max(loc_seg, span_y / 14.0)
                fx_sh = list(cx_sh)
                for ii in range(len(cx_sh) - 1):
                    a_i, b_i = float(cx_sh[ii]), float(cx_sh[ii + 1])
                    fx_sh.extend(_refine_interval_1d(
                        a_i, b_i, ii == 0, ii == len(cx_sh) - 2,
                        loc_seg_x, n_lanes, adaptive_lanes, min_cell_um=0.25
                    ))
                fy_sh = list(cy_sh)
                for jj in range(len(cy_sh) - 1):
                    a_j, b_j = float(cy_sh[jj]), float(cy_sh[jj + 1])
                    fy_sh.extend(_refine_interval_1d(
                        a_j, b_j, jj == 0, jj == len(cy_sh) - 2,
                        loc_seg_y, n_lanes, adaptive_lanes, min_cell_um=0.25
                    ))
                xs_sh = _cluster_coords(fx_sh, tol=0.01)
                ys_sh = _cluster_coords(fy_sh, tol=0.01)
                conformal_mim_grids.setdefault(c1, []).append((z_gap, ox0, oy0, ox1, oy1, xs_sh, ys_sh))
                conformal_mim_grids.setdefault(c2, []).append((z_gap, ox0, oy0, ox1, oy1, xs_sh, ys_sh))

    # ========================================================================
    # Mesh Every Conductor Island Across All Layers
    # ========================================================================
    for cname, plist in merged_cond_polys.items():
        cond = parsed_proc.conductors[cname]
        z_bot, thick, z_top, z_mid, nt_layer, t_edges_layer, t_centers_layer, use_3d_z_layer, nz_nodes_layer = _z_slicing(cond)
        sp_um = layer_spacings.get(cname, 3.0)
        layer_vboxes = via_boxes_by_metal.get(cname, [])
        layer_int_ports = [
            (float(lxy[0]), float(lxy[1]))
            for (_, lxy, ln) in resolved_labels
            if ln == cname
        ]

        # Pre-split angled polygons with T-junctions / via-pad steps into clean Tier 1 + Tier 2A pieces
        per_isl_sp_layer = island_spacings_by_layer.get(cname, [])
        work_polys: List[Tuple[gdstk.Polygon, int, float, float, float]] = []
        for idx_rp, raw_p in enumerate(plist):
            pid = parent_id_counter
            parent_id_counter += 1
            raw_area = abs(float(raw_p.area()))
            raw_west = _estimate_island_width_um(raw_p)
            sp_local_p = per_isl_sp_layer[idx_rp] if idx_rp < len(per_isl_sp_layer) else sp_um
            pts_chk = _ensure_ccw(_clean_ring(np.asarray(raw_p.points, dtype=np.float64), tol=1e-4))
            if len(pts_chk) >= 5 and (not _is_manhattan(pts_chk)) and (_try_extract_constant_width_strip(pts_chk) is None):
                sub_ps, sub_cuts = _split_polygon_t_junctions(raw_p, raw_west, min_clean_frac=0.85)
                if len(sub_ps) <= 1:
                    sub_ps, sub_cuts = _extract_parallel_angled_strips(raw_p, raw_west)
                if len(sub_ps) <= 1:
                    sub_ps, sub_cuts = _split_polygon_t_junctions(raw_p, raw_west, min_clean_frac=0.50)
                for sp_i in sub_ps:
                    work_polys.append((sp_i, pid, raw_area, raw_west, sp_local_p))
                for (sa, sb) in sub_cuts:
                    same_layer_cuts.append((cname, pid, raw_p, sa, sb))
            else:
                work_polys.append((raw_p, pid, raw_area, raw_west, sp_local_p))

        for poly, parent_pid, parent_area, parent_west, sp_local_isl in work_polys:
            pts_raw = np.asarray(poly.points, dtype=np.float64)
            pts_clean = _ensure_ccw(_clean_ring(pts_raw, tol=1e-4))
            if len(pts_clean) < 3:
                continue
            w_est = _estimate_island_width_um(poly)
            b_est_isl = _eval_bias(cname, w_est, sp_local_isl) if apply_bias else 0.0
            w_drawn_isl = max(0.05, w_est - 2.0 * b_est_isl) if apply_bias else w_est
            sigma = _eval_sig(cname, w_drawn_isl, sp_local_isl)
            bb = poly.bounding_box()
            bx0, by0 = float(bb[0][0]), float(bb[0][1])
            bx1, by1 = float(bb[1][0]), float(bb[1][1])

            # v6.32-uhf Local Adaptive RF-Arm 2D Skin Refinement:
            # Automatically classify narrow/medium thick-metal RF traces & inductors vs giant chip ground planes
            # so RF signal arms receive skin-clustered 2D discretization while wide ground planes stay compact!
            poly_area_cur = max(abs(float(poly.area())), 1e-6)
            is_tight_ms = any(
                (max(0.0, min(bx1, ox1) - max(bx0, ox0)) * max(0.0, min(by1, oy1) - max(by0, oy0))) >= 0.5 * poly_area_cur
                for (ox0, oy0, ox1, oy1) in tight_microstrip_boxes.get(cname, [])
            )
            # Classify RF signal arms vs wide ground planes, sealrings, and chip power grids.
            # Always classify from parent_area / parent_west (never split sub-piece poly_area_cur / w_est)
            # so sibling pieces from _split_polygon_t_junctions keep identical z-slicing across cut seams!
            _is_clean_rf_strip = bool(
                (not _compact_chip_mode)
                and _is_manhattan(pts_clean)
                and len(pts_clean) <= 24
                and parent_west <= 32.0
                and 40.0 <= parent_area <= 30000.0
            )
            is_giant_gnd = bool(
                cond.thickness_um >= 1.5
                and parent_area >= 8000.0
                and parent_west >= (36.0 if _is_clean_rf_strip else 18.0)
            )
            is_rf_arm = bool(
                rf_adaptive_refine
                and adaptive_lanes
                and cond.thickness_um >= 1.5
                and (not is_giant_gnd)
                and (not is_tight_ms)
                and (
                    (parent_west <= 16.0 and 40.0 <= parent_area <= 4500.0)
                    or _is_clean_rf_strip
                )
            )
            if is_rf_arm:
                nt_p = max(nt_layer, 3)
                z_ratio_p = 2.6 if cond.thickness_um >= 2.0 else 2.2
                z_bot, thick, z_top, z_mid, nt, t_edges, t_centers, use_3d_z, nz_nodes = _z_slicing(
                    cond, nt_override=nt_p, z_ratio=z_ratio_p
                )
                if f_max_hz is not None and float(f_max_hz) >= 80e9 and w_est >= 4.0 and _is_manhattan(pts_clean):
                    nl_isl = max(n_lanes, 5)
                    lane_ratio_isl = _skin_lane_ratio(cond, w_est, nl_isl, 2.4)
                elif f_max_hz is not None and float(f_max_hz) >= 25e9 and w_est >= 2.8:
                    nl_isl = max(n_lanes, 4)
                    lane_ratio_isl = _skin_lane_ratio(cond, w_est, nl_isl, 2.4)
                else:
                    nl_isl = max(n_lanes, 4) if w_est >= 2.8 else max(n_lanes, 3)
                    lane_ratio_isl = 2.6
                max_seg_isl = min(max_seg_eff, 14.0) if (f_max_hz is not None and f_max_hz >= 45e9) else max_seg_eff
            else:
                nt, t_edges, t_centers, use_3d_z, nz_nodes = (
                    nt_layer, t_edges_layer, t_centers_layer, use_3d_z_layer, nz_nodes_layer
                )
                nl_isl = n_lanes
                lane_ratio_isl = 2.2
                max_seg_isl = max_seg_eff

            # ----------------------------------------------------------------
            # TIER 1B: Block-Structured Local Per-Arm + 2D Corner Junction Mesh
            # ----------------------------------------------------------------
            if _is_manhattan(pts_clean):
                min_mim_gap_pre = 1e9
                for (ox0, oy0, ox1, oy1), _, zg in cross_xy_by_metal.get(cname, []):
                    if ox1 >= bx0 - 0.1 and ox0 <= bx1 + 0.1 and oy1 >= by0 - 0.1 and oy0 <= by1 + 0.1:
                        min_mim_gap_pre = min(min_mim_gap_pre, zg)
                min_cell_pre = max(0.06, min(0.25, 0.22 * w_est))
                has_gnd_proj = bool(
                    cname in gnd_proj_by_metal
                    and abs(float(poly.area())) >= 700.0
                    and w_est >= 16.0
                )
                has_conf_mim = any(
                    ox1 >= bx0 - 0.1 and ox0 <= bx1 + 0.1 and oy1 >= by0 - 0.1 and oy0 <= by1 + 0.1
                    for (_zg_c, ox0, oy0, ox1, oy1, _, _) in conformal_mim_grids.get(cname, [])
                )
                blk_plan = (
                    _try_decompose_manhattan_blocks(
                        poly, pts_clean, w_est, max_seg_isl, nl_isl,
                        adaptive_lanes, min_cell_pre, layer_vboxes, min_mim_gap_pre,
                        lane_ratio=lane_ratio_isl, rf_arm=is_rf_arm,
                        layer_port_xys=layer_int_ports,
                    )
                    if (local_arm_blocks and not has_gnd_proj and not has_conf_mim) else None
                )
                if blk_plan is not None:
                    tier_counts["manhattan_blocks"] += 1
                    blocks = blk_plan["blocks"]
                    island_cells: List[_CellNodeRecord] = []

                    # Emit nodes, panels, and intra-block filaments for every conforming block
                    # (evaluates per-block local width + per-island local spacing in rsh_table!)
                    for B in blocks:
                        xs_b, ys_b = B["xs"], B["ys"]
                        nx_b, ny_b = len(xs_b) - 1, len(ys_b) - 1
                        xm_b = 0.5 * (xs_b[:-1] + xs_b[1:])
                        ym_b = 0.5 * (ys_b[:-1] + ys_b[1:])
                        dx_b = xs_b[1:] - xs_b[:-1]
                        dy_b = ys_b[1:] - ys_b[:-1]
                        if B["kind"] == "H":
                            w_blk_um = float(ys_b[-1] - ys_b[0])
                        elif B["kind"] == "V":
                            w_blk_um = float(xs_b[-1] - xs_b[0])
                        else:
                            w_blk_um = min(float(xs_b[-1] - xs_b[0]), float(ys_b[-1] - ys_b[0]))
                        b_blk_um = _eval_bias(cname, w_blk_um, sp_local_isl) if apply_bias else 0.0
                        w_blk_drawn = max(0.05, w_blk_um - 2.0 * b_blk_um) if apply_bias else w_blk_um
                        sig_b = _eval_sig(cname, w_blk_drawn, sp_local_isl)
                        B["sigma_blk"] = sig_b
                        ngrid_b = np.full((nx_b, ny_b, nz_nodes), -1, dtype=np.int32)
                        B["xm"], B["ym"], B["dx"], B["dy"], B["node_grid"] = xm_b, ym_b, dx_b, dy_b, ngrid_b

                        # Check which cells overlap any local via box or port station (need full 3D x/y/z spreading)
                        via_cell = np.zeros((nx_b, ny_b), dtype=bool)
                        for (vx0, vy0, vx1, vy1) in B["local_vias"]:
                            for ix in range(nx_b):
                                if xs_b[ix + 1] > vx0 - 0.1 and xs_b[ix] < vx1 + 0.1:
                                    for iy in range(ny_b):
                                        if ys_b[iy + 1] > vy0 - 0.1 and ys_b[iy] < vy1 + 0.1:
                                            via_cell[ix, iy] = True
                        port_cell = np.zeros((nx_b, ny_b), dtype=bool)
                        for (px, py) in B.get("local_ports", []):
                            if B["kind"] == "V":
                                for iy in range(ny_b):
                                    if ys_b[iy] - 0.25 <= py <= ys_b[iy + 1] + 0.25:
                                        port_cell[:, iy] = True
                            elif B["kind"] == "H":
                                for ix in range(nx_b):
                                    if xs_b[ix] - 0.25 <= px <= xs_b[ix + 1] + 0.25:
                                        port_cell[ix, :] = True

                        for ix in range(nx_b):
                            dx_m = float(dx_b[ix]) * 1e-6
                            xcm = float(xm_b[ix]) * 1e-6
                            for iy in range(ny_b):
                                dy_m = float(dy_b[iy]) * 1e-6
                                ycm = float(ym_b[iy]) * 1e-6
                                total_area_mesh_um2 += float(dx_b[ix] * dy_b[iy])

                                z_nids = []
                                for kz in range(nz_nodes):
                                    nid = len(nodes_xyz)
                                    zc = float(t_centers[kz]) if use_3d_z else z_mid
                                    nodes_xyz.append(np.array([xcm, ycm, zc], dtype=np.float64))
                                    ngrid_b[ix, iy, kz] = nid
                                    z_nids.append(nid)

                                nid_bot, nid_top, nid_mid = z_nids[0], z_nids[-1], z_nids[nz_nodes // 2]
                                exp_l = (ix == 0) and (not B["has_L"])
                                exp_r = (ix == nx_b - 1) and (not B["has_R"])
                                exp_b = (iy == 0) and (not B["has_B"])
                                exp_t = (iy == ny_b - 1) and (not B["has_T"])

                                island_cells.append(_CellNodeRecord(
                                    layer=cname,
                                    xy_um=np.array([float(xm_b[ix]), float(ym_b[iy])], dtype=np.float64),
                                    dx_um=float(dx_b[ix]), dy_um=float(dy_b[iy]),
                                    z_nodes=z_nids, bot_node=nid_bot, top_node=nid_top, mid_node=nid_mid,
                                    exposed_edges=(exp_l, exp_r, exp_b, exp_t),
                                ))

                                area_h = dx_m * dy_m
                                panels.append(SurfacePanel(
                                    len(panels), nid_bot, np.array([xcm, ycm, z_bot]),
                                    ux, uy, dx_m, dy_m, area_h, z_bot, False
                                ))
                                panels.append(SurfacePanel(
                                    len(panels), nid_top, np.array([xcm, ycm, z_top]),
                                    ux, uy, dx_m, dy_m, area_h, z_top, False
                                ))
                                if exp_l:
                                    panels.append(SurfacePanel(
                                        len(panels), nid_mid, np.array([float(xs_b[ix]) * 1e-6, ycm, z_mid]),
                                        uy, uz, dy_m, thick, dy_m * thick, z_mid, True
                                    ))
                                if exp_r:
                                    panels.append(SurfacePanel(
                                        len(panels), nid_mid, np.array([float(xs_b[ix + 1]) * 1e-6, ycm, z_mid]),
                                        uy, uz, dy_m, thick, dy_m * thick, z_mid, True
                                    ))
                                if exp_b:
                                    panels.append(SurfacePanel(
                                        len(panels), nid_mid, np.array([xcm, float(ys_b[iy]) * 1e-6, z_mid]),
                                        ux, uz, dx_m, thick, dx_m * thick, z_mid, True
                                    ))
                                if exp_t:
                                    panels.append(SurfacePanel(
                                        len(panels), nid_mid, np.array([xcm, float(ys_b[iy + 1]) * 1e-6, z_mid]),
                                        ux, uz, dx_m, thick, dx_m * thick, z_mid, True
                                    ))

                                # Vertical z-redistribution filaments: full in J/via/arm-ends, every 2nd station mid-arm
                                emit_z = (
                                    (B["kind"] == "J")
                                    or bool(via_cell[ix, iy])
                                    or bool(port_cell[ix, iy])
                                    or (B["kind"] == "H" and (ix == 0 or ix == nx_b - 1 or ix % 2 == 0))
                                    or (B["kind"] == "V" and (iy == 0 or iy == ny_b - 1 or iy % 2 == 0))
                                )
                                if use_3d_z and emit_z:
                                    for kz in range(nz_nodes - 1):
                                        z0_v, z1_v = float(t_centers[kz]), float(t_centers[kz + 1])
                                        dz_v = abs(z1_v - z0_v)
                                        if dz_v < 1e-12:
                                            continue
                                        r_zv = dz_v / (sig_b * dx_m * dy_m)
                                        zm_v = 0.5 * (z0_v + z1_v)
                                        filaments.append(ArbFilament(
                                            n0=z_nids[kz], n1=z_nids[kz + 1],
                                            p0=np.array([xcm, ycm, zm_v]),
                                            p1=np.array([xcm, ycm, zm_v]),
                                            u_vec=uz, v_vec=ux,
                                            length=1e-10, width=dx_m, thickness=dy_m,
                                            resistance=r_zv, sigma=sig_b,
                                            is_via=True, is_tb_surf=False, is_side_surf=False,
                                        ))

                        # X-directed intra-block filaments
                        for ix in range(nx_b - 1):
                            x0_m, x1_m = float(xm_b[ix]) * 1e-6, float(xm_b[ix + 1]) * 1e-6
                            seg_l = x1_m - x0_m
                            if seg_l < 1e-11:
                                continue
                            for iy in range(ny_b):
                                # In V-arms, X is transverse: emit at ends, via/port cells, or if arm_transverse_fils=True
                                if B["kind"] == "V" and (not arm_transverse_fils):
                                    if not (iy == 0 or iy == ny_b - 1 or via_cell[ix, iy] or via_cell[ix + 1, iy] or port_cell[ix, iy] or port_cell[ix + 1, iy]):
                                        continue
                                ycm = float(ym_b[iy]) * 1e-6
                                dw = float(dy_b[iy]) * 1e-6
                                is_side = ((iy == 0 and not B["has_B"]) or (iy == ny_b - 1 and not B["has_T"]))
                                for it in range(nt):
                                    kz = it if use_3d_z else 0
                                    ct = float(t_centers[it])
                                    dt = float(t_edges[it + 1] - t_edges[it])
                                    filaments.append(ArbFilament(
                                        n0=int(ngrid_b[ix, iy, kz]), n1=int(ngrid_b[ix + 1, iy, kz]),
                                        p0=np.array([x0_m, ycm, ct]), p1=np.array([x1_m, ycm, ct]),
                                        u_vec=ux, v_vec=uy,
                                        length=seg_l, width=dw, thickness=dt,
                                        resistance=seg_l / (sig_b * dw * dt), sigma=sig_b,
                                        is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                    ))

                        # Y-directed intra-block filaments
                        for ix in range(nx_b):
                            xcm = float(xm_b[ix]) * 1e-6
                            dw = float(dx_b[ix]) * 1e-6
                            is_side = ((ix == 0 and not B["has_L"]) or (ix == nx_b - 1 and not B["has_R"]))
                            for iy in range(ny_b - 1):
                                # In H-arms, Y is transverse: emit at ends, via/port cells, or if arm_transverse_fils=True
                                if B["kind"] == "H" and (not arm_transverse_fils):
                                    if not (ix == 0 or ix == nx_b - 1 or via_cell[ix, iy] or via_cell[ix, iy + 1] or port_cell[ix, iy] or port_cell[ix, iy + 1]):
                                        continue
                                y0_m, y1_m = float(ym_b[iy]) * 1e-6, float(ym_b[iy + 1]) * 1e-6
                                seg_l = y1_m - y0_m
                                if seg_l < 1e-11:
                                    continue
                                for it in range(nt):
                                    kz = it if use_3d_z else 0
                                    ct = float(t_centers[it])
                                    dt = float(t_edges[it + 1] - t_edges[it])
                                    filaments.append(ArbFilament(
                                        n0=int(ngrid_b[ix, iy, kz]), n1=int(ngrid_b[ix, iy + 1, kz]),
                                        p0=np.array([xcm, y0_m, ct]), p1=np.array([xcm, y1_m, ct]),
                                        u_vec=uy, v_vec=np.array([-1.0, 0.0, 0.0]),
                                        length=seg_l, width=dw, thickness=dt,
                                        resistance=seg_l / (sig_b * dw * dt), sigma=sig_b,
                                        is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                    ))

                    # Emit 1-to-1 conforming cross-block X and Y interface filaments
                    for b1, b2 in blk_plan["interfaces_x"]:
                        B1, B2 = blocks[b1], blocks[b2]
                        sig_if = 0.5 * (float(B1.get("sigma_blk", sigma)) + float(B2.get("sigma_blk", sigma)))
                        x0_m = float(B1["xm"][-1]) * 1e-6
                        x1_m = float(B2["xm"][0]) * 1e-6
                        seg_l = x1_m - x0_m
                        if seg_l < 1e-11:
                            continue
                        ny_if = len(B1["ym"])
                        for iy in range(ny_if):
                            ycm = float(B1["ym"][iy]) * 1e-6
                            dw = float(B1["dy"][iy]) * 1e-6
                            is_side = (
                                (iy == 0 and (not B1["has_B"] and not B2["has_B"]))
                                or (iy == ny_if - 1 and (not B1["has_T"] and not B2["has_T"]))
                            )
                            for it in range(nt):
                                kz = it if use_3d_z else 0
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=int(B1["node_grid"][-1, iy, kz]),
                                    n1=int(B2["node_grid"][0, iy, kz]),
                                    p0=np.array([x0_m, ycm, ct]), p1=np.array([x1_m, ycm, ct]),
                                    u_vec=ux, v_vec=uy,
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sig_if * dw * dt), sigma=sig_if,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))

                    for b1, b2 in blk_plan["interfaces_y"]:
                        B1, B2 = blocks[b1], blocks[b2]
                        sig_if = 0.5 * (float(B1.get("sigma_blk", sigma)) + float(B2.get("sigma_blk", sigma)))
                        y0_m = float(B1["ym"][-1]) * 1e-6
                        y1_m = float(B2["ym"][0]) * 1e-6
                        seg_l = y1_m - y0_m
                        if seg_l < 1e-11:
                            continue
                        nx_if = len(B1["xm"])
                        for ix in range(nx_if):
                            xcm = float(B1["xm"][ix]) * 1e-6
                            dw = float(B1["dx"][ix]) * 1e-6
                            is_side = (
                                (ix == 0 and (not B1["has_L"] and not B2["has_L"]))
                                or (ix == nx_if - 1 and (not B1["has_R"] and not B2["has_R"]))
                            )
                            for it in range(nt):
                                kz = it if use_3d_z else 0
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=int(B1["node_grid"][ix, -1, kz]),
                                    n1=int(B2["node_grid"][ix, 0, kz]),
                                    p0=np.array([xcm, y0_m, ct]), p1=np.array([xcm, y1_m, ct]),
                                    u_vec=uy, v_vec=np.array([-1.0, 0.0, 0.0]),
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sig_if * dw * dt), sigma=sig_if,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))

                    islands.append(_IslandData(
                        layer=cname, cond=cond, poly=poly, tier="manhattan_blocks",
                        cells=island_cells, blocks=blocks,
                        t_centers=t_centers, t_edges=t_edges, sigma=sigma, use_3d_z=use_3d_z,
                        parent_poly_id=parent_pid,
                    ))
                    continue

                # ----------------------------------------------------------------
                # TIER 1: Exact 2D Adaptive Global Manhattan Grid (plates/slotted/MIM)
                # ----------------------------------------------------------------
                tier_counts["manhattan"] += 1
                raw_x = list(pts_clean[:, 0])
                raw_y = list(pts_clean[:, 1])

                # Inject cross-layer overlap boundaries (conforming MIM plates / crossover underpasses!)
                for (ox0, oy0, ox1, oy1), opts, _zg in cross_xy_by_metal.get(cname, []):
                    if ox1 >= bx0 - 0.1 and ox0 <= bx1 + 0.1 and oy1 >= by0 - 0.1 and oy0 <= by1 + 0.1:
                        for px_o, py_o in opts:
                            if bx0 + 0.05 < px_o < bx1 - 0.05:
                                raw_x.append(float(px_o))
                            if by0 + 0.05 < py_o < by1 - 0.05:
                                raw_y.append(float(py_o))

                # Bug #5: Inject signal-footprint return-current bands on wide reference ground planes!
                gnd_x_zones: List[Tuple[float, float, float]] = []
                gnd_y_zones: List[Tuple[float, float, float]] = []
                if has_gnd_proj:
                    for x_bs, y_bs, zg_p in gnd_proj_by_metal.get(cname, []):
                        pad_g = min(max(1.5 * zg_p, 2.5), 7.5)
                        for x0_s, x1_s in x_bs:
                            if x1_s >= bx0 - 0.1 and x0_s <= bx1 + 0.1:
                                for xc in (x0_s - pad_g, x0_s, x1_s, x1_s + pad_g):
                                    if bx0 + 0.2 < xc < bx1 - 0.2:
                                        raw_x.append(float(xc))
                                gnd_x_zones.append((x0_s - pad_g, x1_s + pad_g, zg_p))
                        for y0_s, y1_s in y_bs:
                            if y1_s >= by0 - 0.1 and y0_s <= by1 + 0.1:
                                for yc in (y0_s - pad_g, y0_s, y1_s, y1_s + pad_g):
                                    if by0 + 0.2 < yc < by1 - 0.2:
                                        raw_y.append(float(yc))
                                gnd_y_zones.append((y0_s - pad_g, y1_s + pad_g, zg_p))

                # Inject overlapping via footprint boundaries + matched wide-via sub-grid
                _vstep_t1 = min(max_seg_isl, 3.8)
                _sub_vias_t1 = (len(layer_vboxes) <= 60 or poly_area_cur <= 8000.0)
                for (vx0, vy0, vx1, vy1) in layer_vboxes:
                    if vx1 >= bx0 - 0.1 and vx0 <= bx1 + 0.1 and vy1 >= by0 - 0.1 and vy0 <= by1 + 0.1:
                        cx0_v, cx1_v = max(bx0, vx0), min(bx1, vx1)
                        cy0_v, cy1_v = max(by0, vy0), min(by1, vy1)
                        if (cx1_v - cx0_v) >= 0.25:
                            raw_x.extend(_wide_via_subcuts(cx0_v, cx1_v, _vstep_t1) if _sub_vias_t1 else [cx0_v, cx1_v])
                        if (cy1_v - cy0_v) >= 0.25:
                            raw_y.extend(_wide_via_subcuts(cy0_v, cy1_v, _vstep_t1) if _sub_vias_t1 else [cy0_v, cy1_v])

                # Inject interior port-label cell brackets on wide planes so ground/interior taps stay <0.5 um accurate
                # Sliver guard: only inject if >= 0.35 um away from all existing coordinates (prevents thin high-AR sliver rows)
                if layer_int_ports and (bx1 - bx0) > 8.0 and (by1 - by0) > 8.0:
                    for (px_p, py_p) in layer_int_ports:
                        if bx0 + 0.5 < px_p < bx1 - 0.5 and by0 + 0.5 < py_p < by1 - 0.5:
                            for _dxp in (-0.6, 0.6):
                                _cxp = float(px_p + _dxp)
                                if bx0 + 0.35 < _cxp < bx1 - 0.35 and all(abs(_cxp - _ex) >= 0.35 for _ex in raw_x):
                                    raw_x.append(_cxp)
                            for _dyp in (-0.6, 0.6):
                                _cyp = float(py_p + _dyp)
                                if by0 + 0.35 < _cyp < by1 - 0.35 and all(abs(_cyp - _ey) >= 0.35 for _ey in raw_y):
                                    raw_y.append(_cyp)



                snap_tol = max(0.015, min(0.04, 0.12 * w_est))
                cx = _cluster_coords(raw_x, tol=snap_tol)
                cy = _cluster_coords(raw_y, tol=snap_tol)
                if len(cx) < 2 or len(cy) < 2:
                    continue

                # Coarse inside classification
                ncx, ncy = len(cx) - 1, len(cy) - 1
                c_xm = 0.5 * (cx[:-1] + cx[1:])
                c_ym = 0.5 * (cy[:-1] + cy[1:])
                gx_c, gy_c = np.meshgrid(c_xm, c_ym, indexing="ij")
                c_pts = np.column_stack([gx_c.ravel(), gy_c.ravel()])
                c_act = np.asarray(gdstk.inside(c_pts, [poly]), dtype=bool).reshape(ncx, ncy)
                if not np.any(c_act):
                    continue

                # Track cross-layer overlap X/Y boundaries so both overlapping plates refine identically!
                ov_x_coords = []
                ov_y_coords = []
                min_mim_gap = 1e9
                for (ox0, oy0, ox1, oy1), _, zg in cross_xy_by_metal.get(cname, []):
                    if ox1 >= bx0 - 0.1 and ox0 <= bx1 + 0.1 and oy1 >= by0 - 0.1 and oy0 <= by1 + 0.1:
                        ov_x_coords.extend([ox0, ox1])
                        ov_y_coords.extend([oy0, oy1])
                        min_mim_gap = min(min_mim_gap, zg)

                local_max_seg = min(max_seg_isl, max(2.5, 30.0 * min_mim_gap)) if min_mim_gap <= 0.085 else max_seg_isl

                # Sort largest z_gap first so the tightest MIM dielectric gap ALWAYS takes priority!
                active_conf_mims = sorted(
                    [
                        (zg_c, ox0, oy0, ox1, oy1, xs_sh, ys_sh)
                        for (zg_c, ox0, oy0, ox1, oy1, xs_sh, ys_sh) in conformal_mim_grids.get(cname, [])
                        if ox1 >= bx0 - 0.1 and ox0 <= bx1 + 0.1 and oy1 >= by0 - 0.1 and oy0 <= by1 + 0.1
                    ],
                    key=lambda t: -t[0],
                )
                active_conf_mims = [(ox0, oy0, ox1, oy1, xs_sh, ys_sh) for (_, ox0, oy0, ox1, oy1, xs_sh, ys_sh) in active_conf_mims]

                min_cell = max(0.06, min(0.25, 0.22 * w_est))
                fx_list = list(cx)
                for i in range(ncx):
                    if not np.any(c_act[i, :]):
                        continue
                    a_i, b_i = float(cx[i]), float(cx[i + 1])
                    mid_i = 0.5 * (a_i + b_i)
                    if any(ox0 - 0.02 <= mid_i <= ox1 + 0.02 for (ox0, _, ox1, _, _, _) in active_conf_mims):
                        continue
                    exp_l = bool(np.any(c_act[i, :] & (True if i == 0 else ~c_act[i - 1, :])))
                    exp_r = bool(np.any(c_act[i, :] & (True if i == ncx - 1 else ~c_act[i + 1, :])))
                    if ov_x_coords:
                        exp_l = exp_l or any(abs(a_i - ox) < 0.08 for ox in ov_x_coords)
                        exp_r = exp_r or any(abs(b_i - ox) < 0.08 for ox in ov_x_coords)
                    seg_i, nl_i = local_max_seg, nl_isl
                    if gnd_x_zones:
                        hits_x = [zg_p for (z0, z1, zg_p) in gnd_x_zones if z0 - 0.1 <= mid_i <= z1 + 0.1]
                        if hits_x:
                            seg_i = min(local_max_seg, max(2.5, min(6.5, 0.65 * min(hits_x))))
                            nl_i = max(n_lanes, 3)
                        else:
                            _g_out = (
                                min(float(gnd_outer_seg_um), 18.0)
                                if (len(pts_clean) > 4 and not _compact_chip_mode)
                                else float(gnd_outer_seg_um)
                            )
                            seg_i = max(local_max_seg, _g_out)
                            nl_i = 2
                    fx_list.extend(_refine_interval_1d(
                        a_i, b_i, exp_l, exp_r,
                        seg_i, nl_i, adaptive_lanes, min_cell_um=min_cell,
                        lane_ratio=(lane_ratio_isl if not gnd_x_zones else 2.2),
                        rf_arm=(is_rf_arm and not gnd_x_zones),
                    ))
                fy_list = list(cy)
                for j in range(ncy):
                    if not np.any(c_act[:, j]):
                        continue
                    a_j, b_j = float(cy[j]), float(cy[j + 1])
                    mid_j = 0.5 * (a_j + b_j)
                    if any(oy0 - 0.02 <= mid_j <= oy1 + 0.02 for (_, oy0, _, oy1, _, _) in active_conf_mims):
                        continue
                    exp_b = bool(np.any(c_act[:, j] & (True if j == 0 else ~c_act[:, j - 1])))
                    exp_t = bool(np.any(c_act[:, j] & (True if j == ncy - 1 else ~c_act[:, j + 1])))
                    if ov_y_coords:
                        exp_b = exp_b or any(abs(a_j - oy) < 0.08 for oy in ov_y_coords)
                        exp_t = exp_t or any(abs(b_j - oy) < 0.08 for oy in ov_y_coords)
                    seg_j, nl_j = local_max_seg, nl_isl
                    if gnd_y_zones:
                        hits_y = [zg_p for (z0, z1, zg_p) in gnd_y_zones if z0 - 0.1 <= mid_j <= z1 + 0.1]
                        if hits_y:
                            seg_j = min(local_max_seg, max(2.5, min(6.5, 0.65 * min(hits_y))))
                            nl_j = max(n_lanes, 3)
                        else:
                            _g_out = (
                                min(float(gnd_outer_seg_um), 18.0)
                                if (len(pts_clean) > 4 and not _compact_chip_mode)
                                else float(gnd_outer_seg_um)
                            )
                            seg_j = max(local_max_seg, _g_out)
                            nl_j = 2
                    fy_list.extend(_refine_interval_1d(
                        a_j, b_j, exp_b, exp_t,
                        seg_j, nl_j, adaptive_lanes, min_cell_um=min_cell,
                        lane_ratio=(lane_ratio_isl if not gnd_y_zones else 2.2),
                        rf_arm=(is_rf_arm and not gnd_y_zones),
                    ))

                if active_conf_mims:
                    for (ox0, oy0, ox1, oy1, xs_sh, ys_sh) in active_conf_mims:
                        fx_list = [x for x in fx_list if not (ox0 + 0.02 < x < ox1 - 0.02)]
                        fy_list = [y for y in fy_list if not (oy0 + 0.02 < y < oy1 - 0.02)]
                        fx_list.extend(float(x) for x in xs_sh if bx0 - 0.01 <= x <= bx1 + 0.01)
                        fy_list.extend(float(y) for y in ys_sh if by0 - 0.01 <= y <= by1 + 0.01)

                xs = _cluster_coords(fx_list, tol=0.01)
                ys = _cluster_coords(fy_list, tol=0.01)
                nx, ny = len(xs) - 1, len(ys) - 1
                xm = 0.5 * (xs[:-1] + xs[1:])
                ym = 0.5 * (ys[:-1] + ys[1:])
                dx_arr = xs[1:] - xs[:-1]
                dy_arr = ys[1:] - ys[:-1]
                gx, gy = np.meshgrid(xm, ym, indexing="ij")
                f_pts = np.column_stack([gx.ravel(), gy.ravel()])
                active = np.asarray(gdstk.inside(f_pts, [poly]), dtype=bool).reshape(nx, ny)
                if not np.any(active):
                    continue

                # Fix #5: Thin wide reference ground plane (t < 0.35 um, t/delta_200G < 1.3) uses 1 z-slice
                if has_gnd_proj and cond.thickness_um < 0.35 and nt > 1:
                    nt_isl, t_edges_isl, t_centers_isl, use_3d_z_isl, nz_nodes_isl = (
                        1, np.array([z_bot, z_top], dtype=np.float64), np.array([z_mid], dtype=np.float64), False, 1
                    )
                else:
                    nt_isl, t_edges_isl, t_centers_isl, use_3d_z_isl, nz_nodes_isl = (
                        nt, t_edges, t_centers, use_3d_z, nz_nodes
                    )
                # Allocate 3D node grid (nx, ny, nz_nodes_isl)
                node_grid = np.full((nx, ny, nz_nodes_isl), -1, dtype=np.int32)
                island_cells: List[_CellNodeRecord] = []

                for ix in range(nx):
                    dx_m = float(dx_arr[ix]) * 1e-6
                    xcm = float(xm[ix]) * 1e-6
                    for iy in range(ny):
                        if not active[ix, iy]:
                            continue
                        dy_m = float(dy_arr[iy]) * 1e-6
                        ycm = float(ym[iy]) * 1e-6
                        total_area_mesh_um2 += float(dx_arr[ix] * dy_arr[iy])

                        z_nids = []
                        for kz in range(nz_nodes_isl):
                            nid = len(nodes_xyz)
                            zc = float(t_centers_isl[kz]) if use_3d_z_isl else z_mid
                            nodes_xyz.append(np.array([xcm, ycm, zc], dtype=np.float64))
                            node_grid[ix, iy, kz] = nid
                            z_nids.append(nid)

                        nid_bot = z_nids[0]
                        nid_top = z_nids[-1]
                        nid_mid = z_nids[nz_nodes_isl // 2]

                        # Exposed boundary flags
                        exp_l = (ix == 0) or (not active[ix - 1, iy])
                        exp_r = (ix == nx - 1) or (not active[ix + 1, iy])
                        exp_b = (iy == 0) or (not active[ix, iy - 1])
                        exp_t = (iy == ny - 1) or (not active[ix, iy + 1])

                        island_cells.append(_CellNodeRecord(
                            layer=cname,
                            xy_um=np.array([float(xm[ix]), float(ym[iy])], dtype=np.float64),
                            dx_um=float(dx_arr[ix]), dy_um=float(dy_arr[iy]),
                            z_nodes=z_nids, bot_node=nid_bot, top_node=nid_top, mid_node=nid_mid,
                            exposed_edges=(exp_l, exp_r, exp_b, exp_t),
                        ))

                        # Bottom & top horizontal surface panels (exact cell footprint)
                        area_h = dx_m * dy_m
                        panels.append(SurfacePanel(
                            len(panels), nid_bot, np.array([xcm, ycm, z_bot]),
                            ux, uy, dx_m, dy_m, area_h, z_bot, False
                        ))
                        panels.append(SurfacePanel(
                            len(panels), nid_top, np.array([xcm, ycm, z_top]),
                            ux, uy, dx_m, dy_m, area_h, z_top, False
                        ))

                        # Exposed vertical sidewall panels (exterior & hole edges only; skip ultra-thin <=0.15 um sheets!)
                        if cond.thickness_um > 0.15:
                            if exp_l:
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([float(xs[ix]) * 1e-6, ycm, z_mid]),
                                    uy, uz, dy_m, thick, dy_m * thick, z_mid, True
                                ))
                            if exp_r:
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([float(xs[ix + 1]) * 1e-6, ycm, z_mid]),
                                    uy, uz, dy_m, thick, dy_m * thick, z_mid, True
                                ))
                            if exp_b:
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([xcm, float(ys[iy]) * 1e-6, z_mid]),
                                    ux, uz, dx_m, thick, dx_m * thick, z_mid, True
                                ))
                            if exp_t:
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([xcm, float(ys[iy + 1]) * 1e-6, z_mid]),
                                    ux, uz, dx_m, thick, dx_m * thick, z_mid, True
                                ))

                        # Vertical z-redistribution filaments inside cell
                        if use_3d_z_isl:
                            for kz in range(nz_nodes_isl - 1):
                                z0_v, z1_v = float(t_centers_isl[kz]), float(t_centers_isl[kz + 1])
                                dz_v = abs(z1_v - z0_v)
                                if dz_v < 1e-12:
                                    continue
                                r_zv = dz_v / (sigma * dx_m * dy_m)
                                zm_v = 0.5 * (z0_v + z1_v)
                                filaments.append(ArbFilament(
                                    n0=z_nids[kz], n1=z_nids[kz + 1],
                                    p0=np.array([xcm, ycm, zm_v]),
                                    p1=np.array([xcm, ycm, zm_v]),
                                    u_vec=uz, v_vec=ux,
                                    length=1e-10, width=dx_m, thickness=dy_m,
                                    resistance=r_zv, sigma=sigma,
                                    is_via=True, is_tb_surf=False, is_side_surf=False,
                                ))

                # Vectorized air-bridge guard for complex/holey Tier 1 polygons (sub-grid keyhole holes)
                _x_edge_ok = None
                _y_edge_ok = None
                if len(pts_clean) > 4:
                    _t1_buf = gdstk.offset([poly], 1e-3, join="miter", precision=1e-4) or [poly]
                    _ts_ab = np.array([0.2, 0.35, 0.5, 0.65, 0.8], dtype=np.float64)
                    if nx > 1:
                        _xa, _ya = np.nonzero(active[:-1, :] & active[1:, :])
                        if len(_xa) > 0:
                            _p0 = np.column_stack([xm[_xa], ym[_ya]])
                            _p1 = np.column_stack([xm[_xa + 1], ym[_ya]])
                            _pts = (1.0 - _ts_ab[None, :, None]) * _p0[:, None, :] + _ts_ab[None, :, None] * _p1[:, None, :]
                            _ok = np.all(np.asarray(gdstk.inside(_pts.reshape(-1, 2), _t1_buf), dtype=bool).reshape(len(_xa), 5), axis=1)
                            _x_edge_ok = np.zeros((nx - 1, ny), dtype=bool)
                            _x_edge_ok[_xa[_ok], _ya[_ok]] = True
                    if ny > 1:
                        _xb, _yb = np.nonzero(active[:, :-1] & active[:, 1:])
                        if len(_xb) > 0:
                            _p0 = np.column_stack([xm[_xb], ym[_yb]])
                            _p1 = np.column_stack([xm[_xb], ym[_yb + 1]])
                            _pts = (1.0 - _ts_ab[None, :, None]) * _p0[:, None, :] + _ts_ab[None, :, None] * _p1[:, None, :]
                            _ok = np.all(np.asarray(gdstk.inside(_pts.reshape(-1, 2), _t1_buf), dtype=bool).reshape(len(_xb), 5), axis=1)
                            _y_edge_ok = np.zeros((nx, ny - 1), dtype=bool)
                            _y_edge_ok[_xb[_ok], _yb[_ok]] = True

                # Local contiguous cross-section width for per-arm rsh_table(width, spacing) lookup on multi-width Tier-1A islands
                has_dyn_rsh = bool(getattr(cond, "sigma_expr", "")) and (len(pts_clean) > 4)
                col_w_y = None
                row_w_x = None
                if has_dyn_rsh:
                    col_w_y = np.zeros((nx, ny), dtype=np.float64)
                    for _ix in range(nx):
                        _iy = 0
                        while _iy < ny:
                            if not active[_ix, _iy]:
                                _iy += 1
                                continue
                            _j = _iy
                            _wsum = 0.0
                            while _j < ny and active[_ix, _j]:
                                _wsum += float(dy_arr[_j])
                                _j += 1
                            col_w_y[_ix, _iy:_j] = _wsum
                            _iy = _j
                    row_w_x = np.zeros((nx, ny), dtype=np.float64)
                    for _iy in range(ny):
                        _ix = 0
                        while _ix < nx:
                            if not active[_ix, _iy]:
                                _ix += 1
                                continue
                            _j = _ix
                            _wsum = 0.0
                            while _j < nx and active[_j, _iy]:
                                _wsum += float(dx_arr[_j])
                                _j += 1
                            row_w_x[_ix:_j, _iy] = _wsum
                            _ix = _j

                # X-directed volume filaments between adjacent active cells (ix, iy) <-> (ix+1, iy)
                for ix in range(nx - 1):
                    x0_m, x1_m = float(xm[ix]) * 1e-6, float(xm[ix + 1]) * 1e-6
                    seg_l = x1_m - x0_m
                    if seg_l < 1e-11:
                        continue
                    for iy in range(ny):
                        if not (active[ix, iy] and active[ix + 1, iy]):
                            continue
                        if _x_edge_ok is not None and not _x_edge_ok[ix, iy]:
                            continue
                        ycm = float(ym[iy]) * 1e-6
                        dw = float(dy_arr[iy]) * 1e-6
                        if col_w_y is not None:
                            w_lx = min(float(col_w_y[ix, iy]), float(col_w_y[ix + 1, iy]))
                            b_lx = _eval_bias(cname, w_lx, sp_local_isl) if apply_bias else 0.0
                            sig_x = _eval_sig(cname, max(0.05, w_lx - 2.0 * b_lx) if apply_bias else w_lx, sp_local_isl)
                        else:
                            sig_x = sigma
                        is_side = (
                            (iy == 0) or (not active[ix, iy - 1] and not active[ix + 1, iy - 1])
                            or (iy == ny - 1) or (not active[ix, iy + 1] and not active[ix + 1, iy + 1])
                        )
                        for it in range(nt_isl):
                            kz = it if use_3d_z_isl else 0
                            n0, n1 = int(node_grid[ix, iy, kz]), int(node_grid[ix + 1, iy, kz])
                            ct = float(t_centers_isl[it])
                            dt = float(t_edges_isl[it + 1] - t_edges_isl[it])
                            r_dc = seg_l / (sig_x * dw * dt)
                            filaments.append(ArbFilament(
                                n0=n0, n1=n1,
                                p0=np.array([x0_m, ycm, ct]),
                                p1=np.array([x1_m, ycm, ct]),
                                u_vec=ux, v_vec=uy,
                                length=seg_l, width=dw, thickness=dt,
                                resistance=r_dc, sigma=sig_x,
                                is_via=False,
                                is_tb_surf=(it == 0 or it == nt_isl - 1),
                                is_side_surf=is_side,
                            ))

                # Y-directed volume filaments between adjacent active cells (ix, iy) <-> (ix, iy+1)
                for ix in range(nx):
                    xcm = float(xm[ix]) * 1e-6
                    dw = float(dx_arr[ix]) * 1e-6
                    for iy in range(ny - 1):
                        if not (active[ix, iy] and active[ix, iy + 1]):
                            continue
                        if _y_edge_ok is not None and not _y_edge_ok[ix, iy]:
                            continue
                        y0_m, y1_m = float(ym[iy]) * 1e-6, float(ym[iy + 1]) * 1e-6
                        seg_l = y1_m - y0_m
                        if seg_l < 1e-11:
                            continue
                        if row_w_x is not None:
                            w_ly = min(float(row_w_x[ix, iy]), float(row_w_x[ix, iy + 1]))
                            b_ly = _eval_bias(cname, w_ly, sp_local_isl) if apply_bias else 0.0
                            sig_y = _eval_sig(cname, max(0.05, w_ly - 2.0 * b_ly) if apply_bias else w_ly, sp_local_isl)
                        else:
                            sig_y = sigma
                        is_side = (
                            (ix == 0) or (not active[ix - 1, iy] and not active[ix - 1, iy + 1])
                            or (ix == nx - 1) or (not active[ix + 1, iy] and not active[ix + 1, iy + 1])
                        )
                        for it in range(nt_isl):
                            kz = it if use_3d_z_isl else 0
                            n0, n1 = int(node_grid[ix, iy, kz]), int(node_grid[ix, iy + 1, kz])
                            ct = float(t_centers_isl[it])
                            dt = float(t_edges_isl[it + 1] - t_edges_isl[it])
                            r_dc = seg_l / (sig_y * dw * dt)
                            filaments.append(ArbFilament(
                                n0=n0, n1=n1,
                                p0=np.array([xcm, y0_m, ct]),
                                p1=np.array([xcm, y1_m, ct]),
                                u_vec=uy, v_vec=np.array([-1.0, 0.0, 0.0]),
                                length=seg_l, width=dw, thickness=dt,
                                resistance=r_dc, sigma=sig_y,
                                is_via=False,
                                is_tb_surf=(it == 0 or it == nt_isl - 1),
                                is_side_surf=is_side,
                            ))

                islands.append(_IslandData(
                    layer=cname, cond=cond, poly=poly, tier="manhattan",
                    cells=island_cells, xs=xs, ys=ys, active=active, node_grid=node_grid,
                    t_centers=t_centers_isl, t_edges=t_edges_isl, sigma=sigma, use_3d_z=use_3d_z_isl,
                    parent_poly_id=parent_pid,
                ))
                continue

            # ----------------------------------------------------------------
            # TIER 2A: Exact Parallel-Edge 45-deg / Arbitrary-Angle Strip Mesher
            # ----------------------------------------------------------------
            strip_info = _try_extract_constant_width_strip(pts_clean)
            if strip_info is not None:
                tier_counts["angled_strip"] += 1
                raw_pts, w_um = strip_info
                total_area_mesh_um2 += abs(float(poly.area()))

                # Choose transverse lane count with local RF-arm skin clustering (v6.32-uhf)
                if adaptive_lanes:
                    if w_um < 2.2:
                        tr_n_lanes = max(2, min(nl_isl, 2))
                    elif is_rf_arm and w_um >= 8.0 and n_lanes >= 3:
                        tr_n_lanes = max(nl_isl, 5)
                    elif is_rf_arm and w_um >= 2.8:
                        tr_n_lanes = max(nl_isl, 4)
                    elif w_um >= 5.0:
                        tr_n_lanes = max(nl_isl, 4)
                    else:
                        tr_n_lanes = max(nl_isl, 3)
                else:
                    tr_n_lanes = nl_isl
                tr_lane_fracs = _nonuniform_partition(tr_n_lanes, ratio=(lane_ratio_isl if tr_n_lanes >= 3 else 2.2))
                tr_lane_edges = np.concatenate([[0.0], np.cumsum(tr_lane_fracs)]) - 0.5
                tr_lane_centers = 0.5 * (tr_lane_edges[:-1] + tr_lane_edges[1:])
                lane_polys = [_miter_offset_points(raw_pts, float(lc) * w_um) for lc in tr_lane_centers]

                sub_center = [raw_pts[0]]
                sub_lanes = [[lp[0]] for lp in lane_polys]
                layer_cuts_here = [(sa, sb) for (cl, pid_c, _rp, sa, sb) in same_layer_cuts if cl == cname and pid_c == parent_pid]
                for k in range(len(raw_pts) - 1):
                    p_k, p_kn = raw_pts[k], raw_pts[k + 1]
                    leg_v = p_kn - p_k
                    leg_len = float(np.linalg.norm(leg_v))
                    n_sub = max(1, int(math.ceil(leg_len / max_seg_isl)))
                    alphas = [s / n_sub for s in range(1, n_sub + 1)]
                    # Inject exact stations at any same-layer T-junction cut seam along this leg!
                    if layer_cuts_here and leg_len > 1e-4:
                        u_leg = leg_v / leg_len
                        for (sa, sb) in layer_cuts_here:
                            for qpt in (sa, 0.5 * (sa + sb), sb):
                                d_q, _, t_q = _point_to_segment_dist(qpt, p_k, p_kn)
                                if d_q <= max(1.25 * w_um, 2.5) and 0.02 < t_q < 0.98:
                                    alphas.append(float(t_q))
                        alphas.sort()
                        # Cluster nearly-coincident stations (within 0.25 um)
                        dedup = []
                        for a in alphas:
                            if not dedup or (a - dedup[-1]) * leg_len >= 0.25:
                                dedup.append(a)
                            elif a == 1.0:
                                dedup[-1] = 1.0
                        if dedup[-1] < 1.0:
                            dedup.append(1.0)
                        alphas = dedup
                    for alpha in alphas:
                        sub_center.append((1.0 - alpha) * p_k + alpha * p_kn)
                        for j in range(tr_n_lanes):
                            sub_lanes[j].append((1.0 - alpha) * lane_polys[j][k] + alpha * lane_polys[j][k + 1])

                sub_center = np.asarray(sub_center, dtype=np.float64)
                sub_lanes = [np.asarray(sl, dtype=np.float64) for sl in sub_lanes]
                n_st = len(sub_center)
                s_grid = np.empty((n_st, tr_n_lanes, nz_nodes), dtype=np.int32)
                island_cells = []

                for s in range(n_st):
                    for j in range(tr_n_lanes):
                        lx = float(sub_lanes[j][s, 0]) * 1e-6
                        ly = float(sub_lanes[j][s, 1]) * 1e-6
                        z_nids = []
                        for kz in range(nz_nodes):
                            nid = len(nodes_xyz)
                            zc = float(t_centers[kz]) if use_3d_z else z_mid
                            nodes_xyz.append(np.array([lx, ly, zc], dtype=np.float64))
                            s_grid[s, j, kz] = nid
                            z_nids.append(nid)
                        dw_um = float(tr_lane_fracs[j]) * w_um
                        island_cells.append(_CellNodeRecord(
                            layer=cname,
                            xy_um=np.array([float(sub_lanes[j][s, 0]), float(sub_lanes[j][s, 1])]),
                            dx_um=dw_um, dy_um=dw_um,
                            z_nodes=z_nids, bot_node=z_nids[0], top_node=z_nids[-1], mid_node=z_nids[nz_nodes // 2],
                            exposed_edges=(s == 0, s == n_st - 1, j == 0, j == tr_n_lanes - 1),
                        ))

                # Longitudinal filaments + exposed 3D surface panels
                for s in range(n_st - 1):
                    for j in range(tr_n_lanes):
                        p0_xy = sub_lanes[j][s] * 1e-6
                        p1_xy = sub_lanes[j][s + 1] * 1e-6
                        dp = p1_xy - p0_xy
                        seg_l = float(np.linalg.norm(dp))
                        if seg_l < 1e-11:
                            continue
                        u_2d = dp / seg_l
                        u_3d = np.array([u_2d[0], u_2d[1], 0.0])
                        v_3d = np.array([-u_2d[1], u_2d[0], 0.0])
                        dw = float(tr_lane_fracs[j]) * w_um * 1e-6
                        is_side = (j == 0 or j == tr_n_lanes - 1)
                        for it in range(nt):
                            kz = it if use_3d_z else 0
                            n0, n1 = int(s_grid[s, j, kz]), int(s_grid[s + 1, j, kz])
                            ct = float(t_centers[it])
                            dt = float(t_edges[it + 1] - t_edges[it])
                            filaments.append(ArbFilament(
                                n0=n0, n1=n1,
                                p0=np.array([p0_xy[0], p0_xy[1], ct]),
                                p1=np.array([p1_xy[0], p1_xy[1], ct]),
                                u_vec=u_3d, v_vec=v_3d,
                                length=seg_l, width=dw, thickness=dt,
                                resistance=seg_l / (sigma * dw * dt), sigma=sigma,
                                is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                            ))
                        half_l = 0.5 * seg_l
                        for h_idx, st_idx in enumerate((s, s + 1)):
                            c_xy = p0_xy + dp * (0.25 if h_idx == 0 else 0.75)
                            nid_bot = int(s_grid[st_idx, j, 0])
                            nid_top = int(s_grid[st_idx, j, -1])
                            nid_mid = int(s_grid[st_idx, j, nz_nodes // 2])
                            panels.append(SurfacePanel(
                                len(panels), nid_bot, np.array([c_xy[0], c_xy[1], z_bot]),
                                u_3d, v_3d, half_l, dw, half_l * dw, z_bot, False
                            ))
                            panels.append(SurfacePanel(
                                len(panels), nid_top, np.array([c_xy[0], c_xy[1], z_top]),
                                u_3d, v_3d, half_l, dw, half_l * dw, z_top, False
                            ))
                            if j == 0:
                                c_sw = c_xy - 0.5 * dw * np.array([v_3d[0], v_3d[1]])
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([c_sw[0], c_sw[1], z_mid]),
                                    u_3d, uz, half_l, thick, half_l * thick, z_mid, True
                                ))
                            if j == tr_n_lanes - 1:
                                c_sw = c_xy + 0.5 * dw * np.array([v_3d[0], v_3d[1]])
                                panels.append(SurfacePanel(
                                    len(panels), nid_mid, np.array([c_sw[0], c_sw[1], z_mid]),
                                    u_3d, uz, half_l, thick, half_l * thick, z_mid, True
                                ))

                # Transverse & vertical redistribution links at stations
                for s in range(n_st):
                    l_prev = float(np.linalg.norm(sub_center[s] - sub_center[s - 1])) * 1e-6 if s > 0 else 0.0
                    l_next = float(np.linalg.norm(sub_center[s + 1] - sub_center[s])) * 1e-6 if s < n_st - 1 else 0.0
                    cell_l = max(0.5 * (l_prev + l_next), 0.25e-6)
                    for j in range(tr_n_lanes - 1):
                        p0_xy = sub_lanes[j][s] * 1e-6
                        p1_xy = sub_lanes[j + 1][s] * 1e-6
                        dp = p1_xy - p0_xy
                        t_len = float(np.linalg.norm(dp))
                        if t_len < 1e-11:
                            continue
                        u_2d = dp / t_len
                        u_3d = np.array([u_2d[0], u_2d[1], 0.0])
                        v_3d = np.array([-u_2d[1], u_2d[0], 0.0])
                        for kz in range(nz_nodes):
                            dt_k = float(t_edges[kz + 1] - t_edges[kz]) if use_3d_z else thick
                            zc_k = float(t_centers[kz]) if use_3d_z else z_mid
                            filaments.append(ArbFilament(
                                n0=int(s_grid[s, j, kz]), n1=int(s_grid[s, j + 1, kz]),
                                p0=np.array([p0_xy[0], p0_xy[1], zc_k]),
                                p1=np.array([p1_xy[0], p1_xy[1], zc_k]),
                                u_vec=u_3d, v_vec=v_3d,
                                length=t_len, width=cell_l, thickness=dt_k,
                                resistance=t_len / (sigma * cell_l * dt_k), sigma=sigma,
                                is_via=False, is_tb_surf=False, is_side_surf=False,
                            ))
                    if use_3d_z:
                        for j in range(tr_n_lanes):
                            px, py = float(sub_lanes[j][s, 0]) * 1e-6, float(sub_lanes[j][s, 1]) * 1e-6
                            dw = float(tr_lane_fracs[j]) * w_um * 1e-6
                            for kz in range(nz_nodes - 1):
                                z0_v, z1_v = float(t_centers[kz]), float(t_centers[kz + 1])
                                dz_v = abs(z1_v - z0_v)
                                if dz_v < 1e-12:
                                    continue
                                zm_v = 0.5 * (z0_v + z1_v)
                                filaments.append(ArbFilament(
                                    n0=int(s_grid[s, j, kz]), n1=int(s_grid[s, j, kz + 1]),
                                    p0=np.array([px, py, zm_v]), p1=np.array([px, py, zm_v]),
                                    u_vec=uz, v_vec=ux,
                                    length=1e-10, width=dw, thickness=cell_l,
                                    resistance=dz_v / (sigma * dw * cell_l), sigma=sigma,
                                    is_via=True, is_tb_surf=False, is_side_surf=False,
                                ))

                _v0_s = (sub_center[1] - sub_center[0]) if n_st >= 2 else np.array([1.0, 0.0])
                _v1_s = (sub_center[-2] - sub_center[-1]) if n_st >= 2 else np.array([-1.0, 0.0])
                strip_ends = [
                    {"xy_um": sub_center[0].copy(), "u_in": _v0_s / max(float(np.linalg.norm(_v0_s)), 1e-12), "nodes_2d": s_grid[0].copy(), "w_um": w_um},
                    {"xy_um": sub_center[-1].copy(), "u_in": _v1_s / max(float(np.linalg.norm(_v1_s)), 1e-12), "nodes_2d": s_grid[-1].copy(), "w_um": w_um},
                ]
                islands.append(_IslandData(
                    layer=cname, cond=cond, poly=poly, tier="angled_strip",
                    cells=island_cells, strip_ends=strip_ends,
                    t_centers=t_centers, t_edges=t_edges, sigma=sigma, use_3d_z=use_3d_z,
                    parent_poly_id=parent_pid,
                ))
                continue

            # ----------------------------------------------------------------
            # TIER 2B: Narrow-Neck-Aware Multi-Piece Exact Shared-Wall Cut-Cell Mesher (v6.31)
            # ----------------------------------------------------------------
            tier_counts["cutcell"] += 1
            poly_area_um2 = abs(float(poly.area()))
            port_xys_isl = [
                (float(lxy[0]), float(lxy[1]))
                for (_, lxy, l_lay, _) in raw_labels
                if l_lay == cond.gds_layer and (bx0 - 2.0 <= lxy[0] <= bx1 + 2.0 and by0 - 2.0 <= lxy[1] <= by1 + 2.0)
            ]
            via_boxes_isl = [
                vb for vb in layer_vboxes
                if not (vb[2] < bx0 - 1.0 or vb[0] > bx1 + 1.0 or vb[3] < by0 - 1.0 or vb[1] > by1 + 1.0)
            ]
            via_xys_isl = [(0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])) for vb in via_boxes_isl]
            max_seg_cc = min(max_seg_isl, max(3.0, 0.70 * w_est)) if is_rf_arm else max_seg_isl
            xs, ys = _build_cutcell_grid_1d(
                pts_clean, bx0, bx1, by0, by1,
                w_est, poly_area_um2,
                max_seg_cc, float(gnd_outer_seg_um),
                port_xys_isl, via_xys_isl,
                via_boxes=via_boxes_isl,
            )
            nx, ny = len(xs) - 1, len(ys) - 1
            xm = 0.5 * (xs[:-1] + xs[1:])
            ym = 0.5 * (ys[:-1] + ys[1:])
            dx_arr = xs[1:] - xs[:-1]
            dy_arr = ys[1:] - ys[:-1]

            raw_layer_chk = list(raw_merged_by_layer.get(cname, [poly])) + list(healed_slots_by_layer.get(cname, []))
            raw_layer_chk_buf = gdstk.offset(raw_layer_chk, 1e-3, join="miter", precision=1e-4) or raw_layer_chk

            gx, gy = np.meshgrid(xm, ym, indexing="ij")
            cen_in = np.asarray(gdstk.inside(np.column_stack([gx.ravel(), gy.ravel()]), [poly]), dtype=bool).reshape(nx, ny)
            cxg, cyg = np.meshgrid(xs, ys, indexing="ij")
            cor_in = np.asarray(gdstk.inside(np.column_stack([cxg.ravel(), cyg.ravel()]), [poly]), dtype=bool).reshape(nx + 1, ny + 1)

            p_next = np.roll(pts_clean, -1, axis=0)
            ex0 = np.minimum(pts_clean[:, 0], p_next[:, 0])
            ex1 = np.maximum(pts_clean[:, 0], p_next[:, 0])
            ey0 = np.minimum(pts_clean[:, 1], p_next[:, 1])
            ey1 = np.maximum(pts_clean[:, 1], p_next[:, 1])
            edge_hits = np.zeros((nx, ny), dtype=bool)
            ix0_e = np.clip(np.searchsorted(xs, ex0, side="right") - 1, 0, nx - 1)
            ix1_e = np.clip(np.searchsorted(xs, ex1, side="left") - 1, 0, nx - 1)
            iy0_e = np.clip(np.searchsorted(ys, ey0, side="right") - 1, 0, ny - 1)
            iy1_e = np.clip(np.searchsorted(ys, ey1, side="left") - 1, 0, ny - 1)
            for ek in range(len(pts_clean)):
                edge_hits[ix0_e[ek]:ix1_e[ek] + 1, iy0_e[ek]:iy1_e[ek] + 1] = True

            cell_pieces: Dict[Tuple[int, int], List[dict]] = {}
            island_cells = []

            for ix in range(nx):
                x0_c, x1_c = float(xs[ix]), float(xs[ix + 1])
                dxc = float(dx_arr[ix])
                for iy in range(ny):
                    y0_c, y1_c = float(ys[iy]), float(ys[iy + 1])
                    dyc = float(dy_arr[iy])
                    all4 = bool(cor_in[ix, iy] and cor_in[ix + 1, iy] and cor_in[ix, iy + 1] and cor_in[ix + 1, iy + 1])
                    any4 = bool(cor_in[ix, iy] or cor_in[ix + 1, iy] or cor_in[ix, iy + 1] or cor_in[ix + 1, iy + 1])
                    ehit = bool(edge_hits[ix, iy])
                    if all4 and bool(cen_in[ix, iy]) and (not ehit):
                        rect_pts = np.array([[x0_c, y0_c], [x1_c, y0_c], [x1_c, y1_c], [x0_c, y1_c]], dtype=np.float64)
                        pieces_raw = [(rect_pts, dxc * dyc, float(xm[ix]), float(ym[iy]), dxc, dyc)]
                    elif any4 or bool(cen_in[ix, iy]) or ehit:
                        rect = gdstk.rectangle((x0_c, y0_c), (x1_c, y1_c))
                        clipped = gdstk.boolean([rect], [poly], "and", precision=1e-4)
                        if not clipped:
                            continue
                        pieces_raw = []
                        cell_a = dxc * dyc
                        for cp_i in clipped:
                            a_i = abs(float(cp_i.area()))
                            if a_i < 0.05 * cell_a and a_i < 0.25:
                                continue
                            cx_i, cy_i = _polygon_interior_centroid(cp_i)
                            if not bool(gdstk.inside([[cx_i, cy_i]], raw_layer_chk_buf)[0]):
                                raw_clip = gdstk.boolean([cp_i], raw_layer_chk_buf, "and", precision=1e-4)
                                if raw_clip:
                                    best_rc = max(raw_clip, key=lambda q: abs(float(q.area())))
                                    cx_i, cy_i = _polygon_interior_centroid(best_rc)
                            cbb = cp_i.bounding_box()
                            bw = max(float(cbb[1][0] - cbb[0][0]), 0.1) if cbb is not None else dxc
                            bh = max(float(cbb[1][1] - cbb[0][1]), 0.1) if cbb is not None else dyc
                            sc = math.sqrt(a_i / max(bw * bh, 1e-12))
                            pieces_raw.append((np.asarray(cp_i.points, dtype=np.float64), a_i, cx_i, cy_i, bw * sc, bh * sc))
                        if not pieces_raw:
                            continue
                    else:
                        continue

                    plist_cell = []
                    for pts_p, a_um2, cx_i, cy_i, eff_dx_um, eff_dy_um in pieces_raw:
                        total_area_mesh_um2 += a_um2
                        dx_m = eff_dx_um * 1e-6
                        dy_m = eff_dy_um * 1e-6
                        xcm = cx_i * 1e-6
                        ycm = cy_i * 1e-6

                        z_nids = []
                        for kz in range(nz_nodes):
                            nid = len(nodes_xyz)
                            zc = float(t_centers[kz]) if use_3d_z else z_mid
                            nodes_xyz.append(np.array([xcm, ycm, zc], dtype=np.float64))
                            z_nids.append(nid)

                        rec_c = _CellNodeRecord(
                            layer=cname,
                            xy_um=np.array([cx_i, cy_i], dtype=np.float64),
                            dx_um=eff_dx_um, dy_um=eff_dy_um,
                            z_nodes=z_nids, bot_node=z_nids[0], top_node=z_nids[-1], mid_node=z_nids[nz_nodes // 2],
                            exposed_edges=(True, True, True, True),
                        )
                        island_cells.append(rec_c)
                        plist_cell.append({
                            "pts": pts_p,
                            "cx": cx_i, "cy": cy_i,
                            "z_nodes": z_nids,
                            "rec": rec_c,
                        })
                        panels.append(SurfacePanel(
                            len(panels), z_nids[0], np.array([xcm, ycm, z_bot]),
                            ux, uy, dx_m, dy_m, dx_m * dy_m, z_bot, False
                        ))
                        panels.append(SurfacePanel(
                            len(panels), z_nids[-1], np.array([xcm, ycm, z_top]),
                            ux, uy, dx_m, dy_m, dx_m * dy_m, z_top, False
                        ))
                        if use_3d_z:
                            for kz in range(nz_nodes - 1):
                                z0_v, z1_v = float(t_centers[kz]), float(t_centers[kz + 1])
                                dz_v = abs(z1_v - z0_v)
                                if dz_v > 1e-12:
                                    zm_v = 0.5 * (z0_v + z1_v)
                                    filaments.append(ArbFilament(
                                        n0=z_nids[kz], n1=z_nids[kz + 1],
                                        p0=np.array([xcm, ycm, zm_v]), p1=np.array([xcm, ycm, zm_v]),
                                        u_vec=uz, v_vec=ux,
                                        length=1e-10, width=dx_m, thickness=dy_m,
                                        resistance=dz_v / (sigma * dx_m * dy_m), sigma=sigma,
                                        is_via=True, is_tb_surf=False, is_side_surf=False,
                                    ))
                    if plist_cell:
                        cell_pieces[(ix, iy)] = plist_cell

            if not island_cells:
                continue

            # Place exact angled sidewall panels along the TRUE polygon edges!
            n_pv = len(pts_clean)
            cell_xys = np.array([c.xy_um for c in island_cells], dtype=np.float64)
            for k in range(n_pv):
                pa, pb = pts_clean[k], pts_clean[(k + 1) % n_pv]
                ev = pb - pa
                elen = float(np.linalg.norm(ev))
                if elen < 0.05:
                    continue
                n_sub = max(1, int(math.ceil(elen / max_seg_eff)))
                u_2d = ev / elen
                u_3d = np.array([u_2d[0], u_2d[1], 0.0])
                sub_l_m = (elen / n_sub) * 1e-6
                for s in range(n_sub):
                    emid = pa + ev * ((s + 0.5) / n_sub)
                    dists = np.linalg.norm(cell_xys - emid[None, :], axis=1)
                    nearest_c = island_cells[int(np.argmin(dists))]
                    panels.append(SurfacePanel(
                        len(panels), nearest_c.mid_node,
                        np.array([emid[0] * 1e-6, emid[1] * 1e-6, z_mid]),
                        u_3d, uz, sub_l_m, thick, sub_l_m * thick, z_mid, True
                    ))

            def _add_cutcell_fil(n0_list: List[int], n1_list: List[int], pa_um: np.ndarray, pb_um: np.ndarray, dw_um: float):
                p0_m = pa_um * 1e-6
                p1_m = pb_um * 1e-6
                dp = p1_m - p0_m
                seg_l = float(np.linalg.norm(dp))
                if seg_l < 1e-11:
                    return
                u_2d = dp / seg_l
                u_3d = np.array([u_2d[0], u_2d[1], 0.0])
                v_2d = np.array([-u_2d[1], u_2d[0]], dtype=np.float64)
                v_3d = np.array([v_2d[0], v_2d[1], 0.0])
                dw_m = max(dw_um, 0.05) * 1e-6
                # Detect true lateral sidewall exposure for cutcell filaments (v6.32-uhf)
                mid_um = 0.5 * (pa_um + pb_um)
                off_s = max(0.55 * dw_um, 0.25)
                chk_pts = np.array([mid_um + off_s * v_2d, mid_um - off_s * v_2d], dtype=np.float64)
                in_lr = gdstk.inside(chk_pts, [poly])
                is_side_cc = not (bool(in_lr[0]) and bool(in_lr[1]))
                for it in range(nt):
                    kz = it if use_3d_z else 0
                    ct = float(t_centers[it])
                    dt = float(t_edges[it + 1] - t_edges[it])
                    filaments.append(ArbFilament(
                        n0=int(n0_list[kz]), n1=int(n1_list[kz]),
                        p0=np.array([p0_m[0], p0_m[1], ct]), p1=np.array([p1_m[0], p1_m[1], ct]),
                        u_vec=u_3d, v_vec=v_3d, length=seg_l, width=dw_m, thickness=dt,
                        resistance=seg_l / (sigma * dw_m * dt), sigma=sigma,
                        is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side_cc,
                    ))

            def _connect_piece_pair(pc_a: dict, pc_b: dict, axis: int, wall_val: float):
                w_ov, wall_mid_t = _shared_wall_overlap_1d(pc_a["pts"], pc_b["pts"], axis, wall_val)
                if w_ov < 1e-3:
                    return
                pa_um = np.array([pc_a["cx"], pc_a["cy"]], dtype=np.float64)
                pb_um = np.array([pc_b["cx"], pc_b["cy"]], dtype=np.float64)
                if _segment_inside_polys(pa_um, pb_um, [poly], 7) and _segment_inside_polys(pa_um, pb_um, raw_layer_chk_buf, 7):
                    _add_cutcell_fil(pc_a["z_nodes"], pc_b["z_nodes"], pa_um, pb_um, w_ov)
                else:
                    hw_um = np.array([wall_val, wall_mid_t], dtype=np.float64) if axis == 0 else np.array([wall_mid_t, wall_val], dtype=np.float64)
                    if (
                        _segment_inside_polys(pa_um, hw_um, raw_layer_chk_buf, 5)
                        and _segment_inside_polys(hw_um, pb_um, raw_layer_chk_buf, 5)
                    ):
                        h_z_nodes = []
                        for kz in range(nz_nodes):
                            nid = len(nodes_xyz)
                            zc = float(t_centers[kz]) if use_3d_z else z_mid
                            nodes_xyz.append(np.array([hw_um[0] * 1e-6, hw_um[1] * 1e-6, zc], dtype=np.float64))
                            h_z_nodes.append(nid)
                        _add_cutcell_fil(pc_a["z_nodes"], h_z_nodes, pa_um, hw_um, w_ov)
                        _add_cutcell_fil(h_z_nodes, pc_b["z_nodes"], hw_um, pb_um, w_ov)

            n_fil_before_cc = len(filaments)
            for (ix, iy), plist_a in cell_pieces.items():
                if (ix + 1, iy) in cell_pieces:
                    x_wall = float(xs[ix + 1])
                    for pc_a in plist_a:
                        for pc_b in cell_pieces[(ix + 1, iy)]:
                            _connect_piece_pair(pc_a, pc_b, axis=0, wall_val=x_wall)
                if (ix, iy + 1) in cell_pieces:
                    y_wall = float(ys[iy + 1])
                    for pc_a in plist_a:
                        for pc_b in cell_pieces[(ix, iy + 1)]:
                            _connect_piece_pair(pc_a, pc_b, axis=1, wall_val=y_wall)

            # Tier 2B orphan-sliver protection: ensure every cut-cell piece inside a multi-piece
            # polygon connects to its nearest sibling piece so tiny boundary slivers never produce isolated_nodes.
            if len(island_cells) > 1:
                cc_connected: Set[int] = set()
                for fl_cc in filaments[n_fil_before_cc:]:
                    cc_connected.add(int(fl_cc.n0))
                    cc_connected.add(int(fl_cc.n1))
                all_pcs = [pc for plist_c in cell_pieces.values() for pc in plist_c]
                conn_pcs = [pc for pc in all_pcs if pc["z_nodes"][0] in cc_connected]
                if conn_pcs:
                    conn_xys = np.array([[pc["cx"], pc["cy"]] for pc in conn_pcs], dtype=np.float64)
                    for pc in all_pcs:
                        if pc["z_nodes"][0] in cc_connected:
                            continue
                        p_xy = np.array([pc["cx"], pc["cy"]], dtype=np.float64)
                        dists = np.linalg.norm(conn_xys - p_xy[None, :], axis=1)
                        order = np.argsort(dists)
                        best_nb = None
                        for idx_o in order[:24]:
                            cand = conn_pcs[int(idx_o)]
                            c_xy = np.array([cand["cx"], cand["cy"]], dtype=np.float64)
                            if _segment_inside_polys(p_xy, c_xy, [poly], 7) and _segment_inside_polys(p_xy, c_xy, raw_layer_chk_buf, 7):
                                best_nb = cand
                                break
                        eff_w_sl = max(0.25, min(float(pc["rec"].dx_um), float(pc["rec"].dy_um)))
                        if best_nb is not None:
                            nb_xy = np.array([best_nb["cx"], best_nb["cy"]], dtype=np.float64)
                            _add_cutcell_fil(pc["z_nodes"], best_nb["z_nodes"], p_xy, nb_xy, eff_w_sl)
                        else:
                            # Concave-corner sliver: route through a strictly interior vertex/edge hinge (zero air-bridges!)
                            hinged = False
                            pc_pts = np.asarray(pc["pts"], dtype=np.float64)
                            cand_hinges = []
                            if len(pc_pts) >= 2:
                                for vi in range(len(pc_pts)):
                                    va = pc_pts[vi]
                                    vb = pc_pts[(vi + 1) % len(pc_pts)]
                                    cand_hinges.append(0.5 * (va + vb))
                                    cand_hinges.append(0.9 * (0.5 * (va + vb)) + 0.1 * p_xy)
                            for idx_o in order[:12]:
                                cand = conn_pcs[int(idx_o)]
                                c_xy = np.array([cand["cx"], cand["cy"]], dtype=np.float64)
                                for hw_um in cand_hinges:
                                    if (
                                        _segment_inside_polys(p_xy, hw_um, raw_layer_chk_buf, 7)
                                        and _segment_inside_polys(hw_um, c_xy, raw_layer_chk_buf, 7)
                                    ):
                                        h_z_nodes = []
                                        for kz in range(nz_nodes):
                                            nid = len(nodes_xyz)
                                            zc = float(t_centers[kz]) if use_3d_z else z_mid
                                            nodes_xyz.append(np.array([hw_um[0] * 1e-6, hw_um[1] * 1e-6, zc], dtype=np.float64))
                                            h_z_nodes.append(nid)
                                        _add_cutcell_fil(pc["z_nodes"], h_z_nodes, p_xy, hw_um, eff_w_sl)
                                        _add_cutcell_fil(h_z_nodes, cand["z_nodes"], hw_um, c_xy, eff_w_sl)
                                        hinged = True
                                        break
                                if hinged:
                                    break

            islands.append(_IslandData(
                layer=cname, cond=cond, poly=poly, tier="cutcell",
                cells=island_cells, xs=xs, ys=ys, active=None, node_grid=None,
                t_centers=t_centers, t_edges=t_edges, sigma=sigma, use_3d_z=use_3d_z,
                parent_poly_id=parent_pid,
            ))

    # ========================================================================
    # Same-Layer T-Junction / End-Pad Cut Seam Stitching (Tier 2A Pre-Split)
    # ========================================================================
    n_seam_total = 0
    n_seam_stitched = 0
    n_seam_failed = 0
    seam_failures: List[dict] = []
    if same_layer_cuts:
        # 1. Remove phantom interior vertical sidewall panels lying directly on cut seams
        keep_panels: List[SurfacePanel] = []
        cut_by_z: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
        for cname_c, pid_c, _rp_c, sa, sb in same_layer_cuts:
            ccond = parsed_proc.conductors[cname_c]
            z_lo_c = ccond.z_bot_um * 1e-6 - 1e-9
            z_hi_c = (ccond.z_bot_um + ccond.thickness_um) * 1e-6 + 1e-9
            cut_by_z.append((z_lo_c, z_hi_c, sa, sb))
        for p in panels:
            drop = False
            if p.is_vertical:
                pxy_um = p.center[:2] * 1e6
                for z_lo_c, z_hi_c, sa, sb in cut_by_z:
                    if z_lo_c <= p.z_level <= z_hi_c:
                        d_cut, _, _ = _point_to_segment_dist(pxy_um, sa, sb)
                        if d_cut < 0.08:
                            drop = True
                            break
            if not drop:
                keep_panels.append(SurfacePanel(
                    len(keep_panels), p.node_idx, p.center, p.u_vec, p.v_vec,
                    p.len_u, p.len_v, p.area, p.z_level, p.is_vertical
                ))
        panels = keep_panels

        # 2. Stitch opposing boundary cells across each cut seam (STRICTLY scoped to sibling sub-polygons
        #    AND verified to stay 100% inside parent_poly so a multi-turn spiral NEVER shorts across an air gap!)
        for cname_c, pid_c, parent_poly_c, sa, sb in same_layer_cuts:
            d_seg = sb - sa
            L_cut_um = float(np.linalg.norm(d_seg))
            if L_cut_um < 1e-4:
                continue
            n_seam_total += 1
            u_cut = d_seg / L_cut_um
            n_cut = np.array([-u_cut[1], u_cut[0]], dtype=np.float64)

            parent_chk_polys = gdstk.offset([parent_poly_c], 1e-3, join="miter", precision=1e-4) or [parent_poly_c]
            def _cell_reaches_seam_inside(c_xy: np.ndarray, t_p: float) -> bool:
                tc = max(0.05, min(0.95, t_p))
                q_seam = sa + tc * d_seg
                pts_chk = np.array([
                    0.50 * c_xy + 0.50 * q_seam,
                ], dtype=np.float64)
                return bool(np.all(gdstk.inside(pts_chk, parent_chk_polys)))

            # Collect ONLY sibling islands from the SAME parent GDS polygon whose cells reach the seam inside parent_poly!
            cand_pos: List[Tuple[float, float, _CellNodeRecord, _IslandData]] = []
            cand_neg: List[Tuple[float, float, _CellNodeRecord, _IslandData]] = []
            for isl in islands:
                if isl.layer != cname_c or isl.parent_poly_id != pid_c or not isl.cells:
                    continue
                bb_i = isl.poly.bounding_box()
                if bb_i is None:
                    continue
                mx0 = min(sa[0], sb[0]) - 2.0; mx1 = max(sa[0], sb[0]) + 2.0
                my0 = min(sa[1], sb[1]) - 2.0; my1 = max(sa[1], sb[1]) + 2.0
                if bb_i[1][0] < mx0 or bb_i[0][0] > mx1 or bb_i[1][1] < my0 or bb_i[0][1] > my1:
                    continue
                for c in isl.cells:
                    rel = c.xy_um - sa
                    t_proj = float(np.dot(rel, u_cut)) / L_cut_um
                    if t_proj < -0.15 or t_proj > 1.15:
                        continue
                    s_dist = float(np.dot(rel, n_cut))
                    max_n = max(1.15 * max(c.dx_um, c.dy_um), 1.5)
                    if abs(s_dist) <= max_n and _cell_reaches_seam_inside(c.xy_um, t_proj):
                        # When a Tier 2A strip endpoint sits directly ON the cut seam (|s_dist| < 0.05),
                        # determine its side from its island's interior cells (prevents both sides landing in cand_pos!)
                        side_val = s_dist
                        if abs(side_val) < 0.05:
                            # Use LOCAL inward direction of isl at this seam (strip_ends u_in or local bbox/neighbor cell!)
                            local_s = None
                            if isl.strip_ends:
                                best_er = min(isl.strip_ends, key=lambda er: float(np.linalg.norm(er["xy_um"] - c.xy_um)))
                                u_vec_er = best_er.get("u_in", best_er.get("u_in_2d"))
                                if u_vec_er is not None and float(np.linalg.norm(best_er["xy_um"] - c.xy_um)) <= max(L_cut_um, 4.0):
                                    local_s = float(np.dot(u_vec_er, n_cut))
                            if local_s is None or abs(local_s) < 1e-3:
                                # Nearest cell in isl with |s_dist| >= 0.2 that ALSO lies inside parent_chk_polys from c
                                nbrs = [
                                    (float(np.linalg.norm(cc.xy_um - c.xy_um)), float(np.dot(cc.xy_um - sa, n_cut)))
                                    for cc in isl.cells
                                    if abs(float(np.dot(cc.xy_um - sa, n_cut))) >= 0.2
                                    and bool(gdstk.inside([0.5 * (cc.xy_um + c.xy_um)], parent_chk_polys)[0])
                                ]
                                if nbrs:
                                    local_s = min(nbrs, key=lambda z: z[0])[1]
                            if local_s is not None:
                                side_val = local_s
                        if side_val >= 0.0:
                            cand_pos.append((t_proj, abs(s_dist), c, isl))
                        else:
                            cand_neg.append((t_proj, abs(s_dist), c, isl))

            if not cand_pos or not cand_neg:
                mid_c = 0.5 * (sa + sb)
                fb_pos, fb_neg = [], []
                for isl in islands:
                    if isl.layer != cname_c or isl.parent_poly_id != pid_c or not isl.cells:
                        continue
                    for c in isl.cells:
                        rel = c.xy_um - sa
                        s_dist = float(np.dot(rel, n_cut))
                        d_mid = float(np.linalg.norm(c.xy_um - mid_c))
                        t_proj = float(np.dot(rel, u_cut)) / L_cut_um
                        if d_mid <= max(L_cut_um * 2.0, 8.0) and _cell_reaches_seam_inside(c.xy_um, t_proj):
                            side_v2 = s_dist
                            if abs(side_v2) < 0.05:
                                nbrs2 = [
                                    (float(np.linalg.norm(cc.xy_um - c.xy_um)), float(np.dot(cc.xy_um - sa, n_cut)))
                                    for cc in isl.cells
                                    if abs(float(np.dot(cc.xy_um - sa, n_cut))) >= 0.2
                                ]
                                if nbrs2:
                                    side_v2 = min(nbrs2, key=lambda z: z[0])[1]
                            if side_v2 >= 0.0:
                                fb_pos.append((t_proj, d_mid, c, isl))
                            else:
                                fb_neg.append((t_proj, d_mid, c, isl))
                if not cand_pos and fb_pos:
                    cand_pos.extend(fb_pos)
                if not cand_neg and fb_neg:
                    cand_neg.extend(fb_neg)
            if not cand_pos or not cand_neg:
                # P0-10: Do not silently drop failed cut-seam stitches! Record & warn explicitly.
                n_seam_failed += 1
                seam_failures.append({
                    "layer": cname_c,
                    "sa_um": [round(float(sa[0]), 3), round(float(sa[1]), 3)],
                    "sb_um": [round(float(sb[0]), 3), round(float(sb[1]), 3)],
                    "reason": "missing_opposing_cells",
                    "n_pos": len(cand_pos),
                    "n_neg": len(cand_neg),
                })
                warnings.append(
                    f"SEAM_STITCH_FAILED: layer='{cname_c}' cut {sa.round(3).tolist()}->{sb.round(3).tolist()} "
                    f"has no opposing cells (n_pos={len(cand_pos)}, n_neg={len(cand_neg)})"
                )
                continue

            # Keep only the closest boundary row on each side of the cut seam
            min_dp = min(x[1] for x in cand_pos)
            min_dn = min(x[1] for x in cand_neg)
            row_pos = [x for x in cand_pos if x[1] <= max(min_dp * 1.9, min_dp + 0.6)]
            row_neg = [x for x in cand_neg if x[1] <= max(min_dn * 1.9, min_dn + 0.6)]

            # Pair every cell on both sides with its nearest opposite-side neighbor along t_proj,
            # verifying that every emitted filament stays strictly inside the true 1 nm parent_poly!
            # When a direct chord clips a re-entrant / 45-deg concave corner, route cleanly through
            # a strictly-interior hinge node placed directly on the cut seam [sa, sb] (zero air bridges!).
            def _seg_inside_parent(a_xy: np.ndarray, b_xy: np.ndarray) -> bool:
                return _segment_inside_polys(a_xy, b_xy, parent_chk_polys, 9)

            def _find_seam_hinge(a_xy: np.ndarray, b_xy: np.ndarray, t_hint: float) -> Optional[np.ndarray]:
                t_c = max(0.05, min(0.95, float(t_hint)))
                cand_ts = [t_c, 0.5, 0.25, 0.75, 0.12, 0.37, 0.63, 0.88, 0.05, 0.95]
                for th in cand_ts:
                    hq = sa + th * d_seg
                    if _seg_inside_parent(a_xy, hq) and _seg_inside_parent(hq, b_xy):
                        return hq
                return None

            pairs_seen = set()
            seam_pairs: List[Tuple[_CellNodeRecord, _CellNodeRecord, _IslandData, Optional[np.ndarray]]] = []
            for tp, _, cp_c, isl_p in row_pos:
                valid_n = [x for x in row_neg if _seg_inside_parent(cp_c.xy_um, x[2].xy_um)]
                if valid_n:
                    best_n = min(valid_n, key=lambda x: abs(x[0] - tp) * L_cut_um + 0.25 * x[1])
                    key = (id(cp_c), id(best_n[2]))
                    if key not in pairs_seen:
                        pairs_seen.add(key)
                        seam_pairs.append((cp_c, best_n[2], isl_p, None))
                else:
                    # Try strictly interior 2-segment seam-hinge around concave corner
                    sorted_n = sorted(row_neg, key=lambda x: abs(x[0] - tp) * L_cut_um + 0.25 * x[1])
                    for cand_n in sorted_n[:4]:
                        hq = _find_seam_hinge(cp_c.xy_um, cand_n[2].xy_um, 0.5 * (tp + cand_n[0]))
                        if hq is not None:
                            key = (id(cp_c), id(cand_n[2]))
                            if key not in pairs_seen:
                                pairs_seen.add(key)
                                seam_pairs.append((cp_c, cand_n[2], isl_p, hq))
                            break
            for tn, _, cn_c, isl_n in row_neg:
                valid_p = [x for x in row_pos if _seg_inside_parent(x[2].xy_um, cn_c.xy_um)]
                if valid_p:
                    best_p = min(valid_p, key=lambda x: abs(x[0] - tn) * L_cut_um + 0.25 * x[1])
                    key = (id(best_p[2]), id(cn_c))
                    if key not in pairs_seen:
                        pairs_seen.add(key)
                        seam_pairs.append((best_p[2], cn_c, isl_n, None))
                else:
                    sorted_p = sorted(row_pos, key=lambda x: abs(x[0] - tn) * L_cut_um + 0.25 * x[1])
                    for cand_p in sorted_p[:4]:
                        hq = _find_seam_hinge(cand_p[2].xy_um, cn_c.xy_um, 0.5 * (tn + cand_p[0]))
                        if hq is not None:
                            key = (id(cand_p[2]), id(cn_c))
                            if key not in pairs_seen:
                                pairs_seen.add(key)
                                seam_pairs.append((cand_p[2], cn_c, isl_n, hq))
                            break

            if not seam_pairs:
                n_seam_failed += 1
                seam_failures.append({
                    "layer": cname_c,
                    "sa_um": [round(float(sa[0]), 3), round(float(sa[1]), 3)],
                    "sb_um": [round(float(sb[0]), 3), round(float(sb[1]), 3)],
                    "reason": "no_valid_interior_pairs",
                    "n_pos": len(row_pos),
                    "n_neg": len(row_neg),
                })
                warnings.append(
                    f"SEAM_STITCH_FAILED: layer='{cname_c}' cut {sa.round(3).tolist()}->{sb.round(3).tolist()} "
                    f"produced 0 valid interior stitch pairs (row_pos={len(row_pos)}, row_neg={len(row_neg)})"
                )
                continue
            n_seam_stitched += 1
            dw_eff = (L_cut_um * 1e-6) / max(len(seam_pairs), 1)
            for c_a, c_b, isl_ref, hinge_xy in seam_pairs:
                nt_s = len(isl_ref.t_centers)
                nz_s = len(c_a.z_nodes)
                sig_s = isl_ref.sigma
                if hinge_xy is None:
                    legs = [(c_a.z_nodes, c_a.xy_um, c_b.z_nodes, c_b.xy_um)]
                else:
                    n_hz = min(nz_s, len(c_b.z_nodes))
                    z_mid_s = 0.5 * (float(isl_ref.t_edges[0]) + float(isl_ref.t_edges[-1]))
                    h_z_nodes = []
                    for kz in range(n_hz):
                        nid_h = len(nodes_xyz)
                        zc_h = float(isl_ref.t_centers[kz]) if isl_ref.use_3d_z else z_mid_s
                        nodes_xyz.append(np.array([hinge_xy[0] * 1e-6, hinge_xy[1] * 1e-6, zc_h], dtype=np.float64))
                        h_z_nodes.append(nid_h)
                    legs = [
                        (c_a.z_nodes, c_a.xy_um, h_z_nodes, hinge_xy),
                        (h_z_nodes, hinge_xy, c_b.z_nodes, c_b.xy_um),
                    ]
                for zn_0, xy_0, zn_1, xy_1 in legs:
                    dp_m = (xy_1 - xy_0) * 1e-6
                    seg_l = max(float(np.linalg.norm(dp_m)), 1e-9)
                    u_2d = dp_m / seg_l
                    u_3d = np.array([u_2d[0], u_2d[1], 0.0], dtype=np.float64)
                    v_3d = np.array([-u_2d[1], u_2d[0], 0.0], dtype=np.float64)
                    for it in range(nt_s):
                        kz = min(it if isl_ref.use_3d_z else 0, len(zn_0) - 1, len(zn_1) - 1)
                        ct = float(isl_ref.t_centers[it])
                        dt = float(isl_ref.t_edges[it + 1] - isl_ref.t_edges[it])
                        r_br = seg_l / (sig_s * dw_eff * dt)
                        filaments.append(ArbFilament(
                            n0=int(zn_0[kz]), n1=int(zn_1[kz]),
                            p0=np.array([xy_0[0] * 1e-6, xy_0[1] * 1e-6, ct]),
                            p1=np.array([xy_1[0] * 1e-6, xy_1[1] * 1e-6, ct]),
                            u_vec=u_3d, v_vec=v_3d,
                            length=seg_l, width=dw_eff, thickness=dt,
                            resistance=r_br, sigma=sig_s,
                            is_via=False, is_tb_surf=(it == 0 or it == nt_s - 1), is_side_surf=False,
                        ))

    # ========================================================================
    # Cross-Layer Via Pillar & Dense Via Array Extraction
    # ========================================================================
    # Group all cell records by layer for fast spatial lookup
    cells_by_layer: Dict[str, List[_CellNodeRecord]] = {}
    xy_by_layer: Dict[str, np.ndarray] = {}
    for isl in islands:
        cells_by_layer.setdefault(isl.layer, []).extend(isl.cells)
    for lname, clist in cells_by_layer.items():
        xy_by_layer[lname] = np.array([c.xy_um for c in clist], dtype=np.float64)

    n_vias_connected = 0
    for via_spec, ovp, ov_from_polys, ov_to_polys, a_um2, is_offset_via, r_override_ohm, k_merged in validated_vias:
        c_from = cells_by_layer.get(via_spec.from_layer)
        c_to = cells_by_layer.get(via_spec.to_layer)
        if not c_from or not c_to:
            continue
        bb = ovp.bounding_box()
        if bb is None:
            continue
        vx0, vy0 = float(bb[0][0]), float(bb[0][1])
        vx1, vy1 = float(bb[1][0]), float(bb[1][1])
        vc = np.array([0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1)], dtype=np.float64)
        vw_m = max((vx1 - vx0) * 1e-6, 0.1e-6)
        vh_m = max((vy1 - vy0) * 1e-6, 0.1e-6)
        area_m2 = max(a_um2 * 1e-12, 1e-15)

        cond_from = parsed_proc.conductors[via_spec.from_layer]
        cond_to = parsed_proc.conductors[via_spec.to_layer]
        # Determine lower vs upper metal layer physically by z_bot
        if cond_from.z_bot_um <= cond_to.z_bot_um:
            lo_layer, hi_layer = via_spec.from_layer, via_spec.to_layer
            ov_lo_polys, ov_hi_polys = ov_from_polys, ov_to_polys
            z_lo_m = (cond_from.z_bot_um + cond_from.thickness_um) * 1e-6
            z_hi_m = cond_to.z_bot_um * 1e-6
        else:
            lo_layer, hi_layer = via_spec.to_layer, via_spec.from_layer
            ov_lo_polys, ov_hi_polys = ov_to_polys, ov_from_polys
            z_lo_m = (cond_to.z_bot_um + cond_to.thickness_um) * 1e-6
            z_hi_m = cond_from.z_bot_um * 1e-6

        dz_m = abs(z_hi_m - z_lo_m)
        if dz_m < 1e-11:
            dz_m = max(via_spec.thickness_um * 1e-6, 0.05e-6)

        # Exact via resistance via SINGLE authoritative P0-8/P0-9 function (`compute_via_resistance_ohm`):
        is_lumped_via = False
        if r_override_ohm is not None:
            r_via_tot = float(r_override_ohm)
            sig_v = dz_m / max(r_via_tot * area_m2, 1e-18)
            is_lumped_via = (k_merged <= 1)
        else:
            r_via_tot, sig_v = compute_via_resistance_ohm(via_spec, a_um2, dz_m, k_merged=1, rel_tol=0.15)
            is_lumped_via = (a_um2 <= 4.0) and (
                via_spec.r_ohm_per_via is not None or bool(getattr(via_spec, "via_area_table", None))
            )
            if via_spec.r_ohm_per_via is not None and a_um2 > 4.0:
                warnings.append(
                    f"Single large via polygon on '{via_spec.name}' (area={a_um2:.2f} um^2) with ohms/via={r_via_tot:g}; "
                    f"using exact single-via R={r_via_tot:g} Ohm (no synthetic density scaling)"
                )

        # Find all cells on lo_layer and hi_layer inside their respective via overlap footprints
        xy_lo = xy_by_layer[lo_layer]
        xy_hi = xy_by_layer[hi_layer]
        in_lo = np.where(gdstk.inside(xy_lo, ov_lo_polys))[0]
        in_hi = np.where(gdstk.inside(xy_hi, ov_hi_polys))[0]
        if len(in_lo) == 0:
            bb_l = ov_lo_polys[0].bounding_box()
            c_l = np.array([0.5 * (bb_l[0][0] + bb_l[1][0]), 0.5 * (bb_l[0][1] + bb_l[1][1])]) if bb_l is not None else vc
            in_lo = np.array([int(np.argmin(np.linalg.norm(xy_lo - c_l[None, :], axis=1)))])
        if len(in_hi) == 0:
            bb_h = ov_hi_polys[0].bounding_box()
            c_h = np.array([0.5 * (bb_h[0][0] + bb_h[1][0]), 0.5 * (bb_h[0][1] + bb_h[1][1])]) if bb_h is not None else vc
            in_hi = np.array([int(np.argmin(np.linalg.norm(xy_hi - c_h[None, :], axis=1)))])

        lo_cells = [cells_by_layer[lo_layer][int(i)] for i in in_lo]
        hi_cells = [cells_by_layer[hi_layer][int(i)] for i in in_hi]

        # v7.2 Track A1: Never collapse a wide via array/bar into a single equipotential hub!
        # Only physically compact single vias (<= 2.2 um span & <= 4 um^2) or non-overlapping offset vias use hub nodes.
        is_wide_via = (not is_offset_via) and (max(vx1 - vx0, vy1 - vy0) > 2.2 or a_um2 > 4.0)
        if is_wide_via:
            is_lumped_via = False

        if (is_lumped_via or is_offset_via) and (len(lo_cells) > 1 or len(hi_cells) > 1 or is_offset_via):
            # Compact single-via / offset-via lumped hub model
            vc_m = vc * 1e-6
            hub_lo = len(nodes_xyz)
            nodes_xyz.append(np.array([vc_m[0], vc_m[1], z_lo_m]))
            hub_hi = len(nodes_xyz)
            nodes_xyz.append(np.array([vc_m[0], vc_m[1], z_hi_m]))
            w_eff_v = math.sqrt(area_m2)
            filaments.append(ArbFilament(
                n0=hub_lo, n1=hub_hi,
                p0=np.array([vc_m[0], vc_m[1], z_lo_m]),
                p1=np.array([vc_m[0], vc_m[1], z_hi_m]),
                u_vec=uz, v_vec=ux,
                length=dz_m, width=w_eff_v, thickness=w_eff_v,
                resistance=r_via_tot, sigma=sig_v,
                is_via=True, is_tb_surf=False, is_side_surf=False,
            ))
            for lc in lo_cells:
                mid_l = 0.5 * (nodes_xyz[lc.top_node] + nodes_xyz[hub_lo])
                filaments.append(ArbFilament(
                    n0=lc.top_node, n1=hub_lo,
                    p0=mid_l.copy(), p1=mid_l.copy(),
                    u_vec=uz, v_vec=ux, length=1e-9, width=1e-6, thickness=1e-6,
                    resistance=1e-4, sigma=1e9, is_via=True, is_tb_surf=False, is_side_surf=False,
                ))
            for hc in hi_cells:
                mid_h = 0.5 * (nodes_xyz[hub_hi] + nodes_xyz[hc.bot_node])
                filaments.append(ArbFilament(
                    n0=hub_hi, n1=hc.bot_node,
                    p0=mid_h.copy(), p1=mid_h.copy(),
                    u_vec=uz, v_vec=ux, length=1e-9, width=1e-6, thickness=1e-6,
                    resistance=1e-4, sigma=1e9, is_via=True, is_tb_surf=False, is_side_surf=False,
                ))
        else:
            # v7.2 Track A1: Exact 2D cell-to-cell overlap-area-weighted distributed vertical filaments
            # Preserves exact DC conductance sum(1/R_ij) = 1/r_via_tot, exact copper area sum(w_ij^2) = area_m2,
            # and strict H/Z orthogonality (pure vertical via + pure horizontal metal tap if offset > 0.65 um).
            pairs = []
            for lc in lo_cells:
                lx0 = lc.xy_um[0] - 0.5 * lc.dx_um
                lx1 = lc.xy_um[0] + 0.5 * lc.dx_um
                ly0 = lc.xy_um[1] - 0.5 * lc.dy_um
                ly1 = lc.xy_um[1] + 0.5 * lc.dy_um
                bx_l0, bx_l1 = max(vx0, lx0), min(vx1, lx1)
                by_l0, by_l1 = max(vy0, ly0), min(vy1, ly1)
                if bx_l1 <= bx_l0 + 1e-4 or by_l1 <= by_l0 + 1e-4:
                    continue
                for hc in hi_cells:
                    hx0 = hc.xy_um[0] - 0.5 * hc.dx_um
                    hx1 = hc.xy_um[0] + 0.5 * hc.dx_um
                    hy0 = hc.xy_um[1] - 0.5 * hc.dy_um
                    hy1 = hc.xy_um[1] + 0.5 * hc.dy_um
                    ix0, ix1 = max(bx_l0, hx0), min(bx_l1, hx1)
                    iy0, iy1 = max(by_l0, hy0), min(by_l1, hy1)
                    if ix1 > ix0 + 1e-4 and iy1 > iy0 + 1e-4:
                        _aov = (ix1 - ix0) * (iy1 - iy0)
                        if _aov >= 0.05 * min(lc.dx_um * lc.dy_um, hc.dx_um * hc.dy_um):
                            pairs.append((lc, hc, _aov, 0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1), ix1 - ix0, iy1 - iy0))

            if not pairs:
                seen_p = set()
                hi_pts = np.array([c.xy_um for c in hi_cells])
                lo_pts = np.array([c.xy_um for c in lo_cells])
                for lc in lo_cells:
                    hc = hi_cells[int(np.argmin(np.linalg.norm(hi_pts - lc.xy_um[None, :], axis=1)))]
                    key_p = (id(lc), id(hc))
                    if key_p not in seen_p:
                        seen_p.add(key_p)
                        mid_xy = 0.5 * (lc.xy_um + hc.xy_um)
                        pairs.append((lc, hc, max(min(lc.dx_um * lc.dy_um, hc.dx_um * hc.dy_um), 1e-4), float(mid_xy[0]), float(mid_xy[1]), min(lc.dx_um, hc.dx_um), min(lc.dy_um, hc.dy_um)))
                for hc in hi_cells:
                    lc = lo_cells[int(np.argmin(np.linalg.norm(lo_pts - hc.xy_um[None, :], axis=1)))]
                    key_p = (id(lc), id(hc))
                    if key_p not in seen_p:
                        seen_p.add(key_p)
                        mid_xy = 0.5 * (lc.xy_um + hc.xy_um)
                        pairs.append((lc, hc, max(min(lc.dx_um * lc.dy_um, hc.dx_um * hc.dy_um), 1e-4), float(mid_xy[0]), float(mid_xy[1]), min(lc.dx_um, hc.dx_um), min(lc.dy_um, hc.dy_um)))

            a_sum_raw = sum(p[2] for p in pairs)
            if len(pairs) > 8 and a_sum_raw > 0.0:
                pruned = [p for p in pairs if p[2] >= 0.002 * a_sum_raw]
                if pruned:
                    pairs = pruned
            a_sum = max(sum(p[2] for p in pairs), 1e-12)

            cond_lo_v = parsed_proc.conductors[lo_layer]
            cond_hi_v = parsed_proc.conductors[hi_layer]
            raw_lo_chk = raw_merged_by_layer.get(lo_layer, merged_cond_polys.get(lo_layer, []))
            raw_hi_chk = raw_merged_by_layer.get(hi_layer, merged_cond_polys.get(hi_layer, []))
            sp_lo_v = layer_spacings.get(lo_layer, 3.0)
            sp_hi_v = layer_spacings.get(hi_layer, 3.0)

            for lc, hc, a_cell, cx_ov, cy_ov, dx_ov, dy_ov in pairs:
                n0 = lc.top_node
                n1 = hc.bot_node
                if n0 == n1:
                    continue
                frac = a_cell / a_sum
                c_ov_um = np.array([cx_ov, cy_ov], dtype=np.float64)
                cx_m = cx_ov * 1e-6
                cy_m = cy_ov * 1e-6

                # Orthogonal horizontal metal tap whenever a via sub-pillar is laterally displaced > 0.35 um
                # from the landing cell centroid (prevents zero-inductance horizontal teleportation across wide pads!)
                d_lo_um = float(np.linalg.norm(lc.xy_um - c_ov_um))
                if d_lo_um > 0.35 and _segment_inside_polys(lc.xy_um, c_ov_um, raw_lo_chk, 5):
                    p_lc = nodes_xyz[lc.top_node]
                    tap_lo = len(nodes_xyz)
                    nodes_xyz.append(np.array([cx_m, cy_m, float(p_lc[2])], dtype=np.float64))
                    dp_l = np.array([cx_m - float(p_lc[0]), cy_m - float(p_lc[1]), 0.0], dtype=np.float64)
                    sl_l = float(np.linalg.norm(dp_l))
                    if sl_l > 1e-11:
                        u_l = dp_l / sl_l
                        v_l = np.array([-u_l[1], u_l[0], 0.0], dtype=np.float64)
                        w_perp_l = max(abs(u_l[1]) * dx_ov + abs(u_l[0]) * dy_ov, math.sqrt(a_cell), 0.5)
                        w_tl = w_perp_l * 1e-6
                        t_tl = max(cond_lo_v.thickness_um, 0.05) * 1e-6
                        sig_tl = _eval_sig(lo_layer, w_perp_l, sp_lo_v)
                        filaments.append(ArbFilament(
                            n0=lc.top_node, n1=tap_lo,
                            p0=p_lc.copy(), p1=nodes_xyz[tap_lo].copy(),
                            u_vec=u_l, v_vec=v_l,
                            length=sl_l, width=w_tl, thickness=t_tl,
                            resistance=sl_l / (sig_tl * w_tl * t_tl), sigma=sig_tl,
                            is_via=False, is_tb_surf=True, is_side_surf=False,
                        ))
                        n0 = tap_lo

                d_hi_um = float(np.linalg.norm(hc.xy_um - c_ov_um))
                if d_hi_um > 0.35 and _segment_inside_polys(hc.xy_um, c_ov_um, raw_hi_chk, 5):
                    p_hc = nodes_xyz[hc.bot_node]
                    tap_hi = len(nodes_xyz)
                    nodes_xyz.append(np.array([cx_m, cy_m, float(p_hc[2])], dtype=np.float64))
                    dp_h = np.array([float(p_hc[0]) - cx_m, float(p_hc[1]) - cy_m, 0.0], dtype=np.float64)
                    sl_h = float(np.linalg.norm(dp_h))
                    if sl_h > 1e-11:
                        u_h = dp_h / sl_h
                        v_h = np.array([-u_h[1], u_h[0], 0.0], dtype=np.float64)
                        w_perp_h = max(abs(u_h[1]) * dx_ov + abs(u_h[0]) * dy_ov, math.sqrt(a_cell), 0.5)
                        w_th = w_perp_h * 1e-6
                        t_th = max(cond_hi_v.thickness_um, 0.05) * 1e-6
                        sig_th = _eval_sig(hi_layer, w_perp_h, sp_hi_v)
                        filaments.append(ArbFilament(
                            n0=tap_hi, n1=hc.bot_node,
                            p0=nodes_xyz[tap_hi].copy(), p1=p_hc.copy(),
                            u_vec=u_h, v_vec=v_h,
                            length=sl_h, width=w_th, thickness=t_th,
                            resistance=sl_h / (sig_th * w_th * t_th), sigma=sig_th,
                            is_via=False, is_tb_surf=True, is_side_surf=False,
                        ))
                        n1 = tap_hi

                w_sub = math.sqrt(area_m2 * frac)
                filaments.append(ArbFilament(
                    n0=n0, n1=n1,
                    p0=np.array([cx_m, cy_m, z_lo_m]),
                    p1=np.array([cx_m, cy_m, z_hi_m]),
                    u_vec=uz, v_vec=ux,
                    length=dz_m, width=w_sub, thickness=w_sub,
                    resistance=r_via_tot / frac, sigma=sig_v,
                    is_via=True, is_tb_surf=False, is_side_surf=False,
                ))
        n_vias_connected += 1

    # ========================================================================
    # Port Label Snapping & Exact Half-Cell Boundary Terminal Attachment
    # ========================================================================
    # Filter to labels referenced in port_defs (if provided) or attach ALL resolved labels
    needed_labels = None
    if port_defs:
        needed_labels = set()
        for spec in port_defs:
            rhs = spec.split("=", 1)[1] if "=" in spec else spec
            for part in rhs.split(":"):
                for tok in part.split(","):
                    t = tok.strip()
                    if t:
                        needed_labels.add(t)

    # Precompute global layout bounding box across all merged conductors for outer-boundary port detection
    _g_x0, _g_y0, _g_x1, _g_y1 = 1e30, 1e30, -1e30, -1e30
    for _plist in merged_cond_polys.values():
        for _p in _plist:
            _bb = _p.bounding_box()
            if _bb is not None:
                _g_x0 = min(_g_x0, float(_bb[0][0])); _g_y0 = min(_g_y0, float(_bb[0][1]))
                _g_x1 = max(_g_x1, float(_bb[1][0])); _g_y1 = max(_g_y1, float(_bb[1][1]))

    def _analyze_nearest_edge(xy_pt: np.ndarray, pts_ring: np.ndarray, bias_pos_um: float):
        best_e = None
        best_d = 1e9
        best_p = xy_pt.copy()
        n_r = len(pts_ring)
        edges_info = []
        for k in range(n_r):
            ea, eb = pts_ring[k], pts_ring[(k + 1) % n_r]
            if float(np.linalg.norm(eb - ea)) < 1e-4:
                continue
            d, proj, _ = _point_to_segment_dist(xy_pt, ea, eb)
            edges_info.append((d, ea, eb, proj))
            if d < best_d:
                best_d = d
                best_e = (ea, eb)
                best_p = proj
        if best_e is None:
            return None, 1e9, xy_pt.copy(), 1e9, False, False
        ea, eb = best_e
        e_vec = eb - ea
        e_len = float(np.linalg.norm(e_vec))
        u_e1 = e_vec / max(e_len, 1e-12)
        is_v = abs(ea[0] - eb[0]) < 1e-3
        is_h = abs(ea[1] - eb[1]) < 1e-3
        d_unb = max(0.0, best_d - bias_pos_um)
        # P0-11: Prevent snapping trace/bar-centered labels sideways onto one sidewall
        # (generalized to both narrow >=0.4 um and wide traces, orthogonal and oblique!)
        is_centered = False
        if best_d >= 0.2:
            v_best = best_p - xy_pt
            nb = float(np.linalg.norm(v_best))
            if nb > 1e-6:
                u_best = v_best / nb
                sym_tol = min(0.45, 0.35 * best_d)
                for d2, ea2, eb2, p2 in edges_info:
                    e2_vec = eb2 - ea2
                    e2_len = float(np.linalg.norm(e2_vec))
                    if e2_len < 1e-4:
                        continue
                    u_e2 = e2_vec / e2_len
                    if abs(float(np.dot(u_e1, u_e2))) < 0.98:
                        continue
                    v2 = p2 - xy_pt
                    n2 = float(np.linalg.norm(v2))
                    if n2 > 1e-6 and float(np.dot(u_best, v2 / n2)) < -0.9 and abs(d2 - best_d) <= sym_tol:
                        is_centered = True
                        break
        outer_tol = 1.2 + bias_pos_um
        is_outer = False
        if is_v:
            xe = 0.5 * (ea[0] + eb[0])
            is_outer = (abs(xe - _g_x0) <= outer_tol) or (abs(xe - _g_x1) <= outer_tol)
        elif is_h:
            ye = 0.5 * (ea[1] + eb[1])
            is_outer = (abs(ye - _g_y0) <= outer_tol) or (abs(ye - _g_y1) <= outer_tol)
        return best_e, best_d, best_p, d_unb, is_centered, is_outer

    # P1-9: Group all resolved labels by port name, deduplicating only near-identical pin text
    # (< 0.5 um apart on the same layer) so legitimate multi-pad same-name labels are all attached!
    labels_by_name: Dict[str, List[Tuple[np.ndarray, str]]] = {}
    for txt, xy_um, lname in resolved_labels:
        if needed_labels is not None and txt not in needed_labels:
            continue
        prev_list = labels_by_name.setdefault(txt, [])
        if any(pl == lname and float(np.linalg.norm(xy_um - pxy)) < 0.5 for pxy, pl in prev_list):
            continue
        prev_list.append((xy_um, lname))

    def _find_best_island_for_label(xy_um: np.ndarray, lname: str, max_dist_um: float = 20.0) -> Optional[_IslandData]:
        cand_islands = [isl for isl in islands if isl.layer == lname]
        if not cand_islands:
            return None
        best_isl, best_d = None, 1e9
        for isl in cand_islands:
            if gdstk.inside(xy_um.reshape(1, 2), [isl.poly])[0]:
                return isl
            pts = np.asarray(isl.poly.points, dtype=np.float64)
            for k in range(len(pts)):
                d, _, _ = _point_to_segment_dist(xy_um, pts[k], pts[(k + 1) % len(pts)])
                if d < best_d:
                    best_d = d
                    best_isl = isl
        if best_d > float(max_dist_um):
            warnings.append(
                f"LABEL_OUT_OF_RANGE: label at ({xy_um[0]:.2f}, {xy_um[1]:.2f}) um on '{lname}' is "
                f"{best_d:.2f} um from nearest metal island (> {max_dist_um:.1f} um cap); refusing cross-chip snap."
            )
            return None
        return best_isl

    def _edge_shared_by_other_port(cur_txt: str, cur_layer: str, ea: np.ndarray, eb: np.ndarray) -> bool:
        """True if another distinct port label on the same layer sits within 1.5 um of segment (ea, eb)."""
        for o_txt, o_locs in labels_by_name.items():
            if o_txt == cur_txt:
                continue
            for o_xy, o_lay in o_locs:
                if o_lay != cur_layer:
                    continue
                od, _, _ = _point_to_segment_dist(o_xy, ea, eb)
                if od <= 1.5:
                    return True
        return False

    def _attach_label_location(
        cur_txt: str,
        xy_um: np.ndarray,
        best_isl: _IslandData,
        shared_pidx: Optional[int] = None,
    ) -> Tuple[int, Optional[List[Tuple[int, float]]], float]:
        """
        Attach one physical label location to `best_isl`.
        Returns `(rep_node_id, port_weights_or_None, eff_span_um)`.
        When `shared_pidx` is provided and the attachment is a compact single-node terminal,
        local half-cell filaments attach directly to `shared_pidx` (zero orphan nodes, zero
        spatial bridge filaments, exact multi-pad equipotential KCL for P1-9).
        """
        cond = best_isl.cond
        z_mid = (cond.z_bot_um + 0.5 * cond.thickness_um) * 1e-6
        t_centers = best_isl.t_centers
        t_edges = best_isl.t_edges
        nt = len(t_centers)
        sigma = best_isl.sigma

        def _get_pidx(pos_xyz: np.ndarray) -> int:
            if shared_pidx is not None:
                return int(shared_pidx)
            pid_new = len(nodes_xyz)
            nodes_xyz.append(pos_xyz)
            return pid_new

        # Case 1: Tier 2A Angled Strip — snap to nearest strip endpoint ONLY when near an end
        if best_isl.tier == "angled_strip" and best_isl.strip_ends:
            d0 = float(np.linalg.norm(xy_um - best_isl.strip_ends[0]["xy_um"]))
            d1 = float(np.linalg.norm(xy_um - best_isl.strip_ends[1]["xy_um"]))
            _end_tol = max(4.0, 0.75 * _estimate_island_width_um(best_isl.poly))
            if min(d0, d1) <= _end_tol:
                end_rec = best_isl.strip_ends[0] if d0 <= d1 else best_isl.strip_ends[1]
            else:
                end_rec = None
        else:
            end_rec = None
        if end_rec is not None:
            exy = end_rec["xy_um"]
            pidx = _get_pidx(np.array([exy[0] * 1e-6, exy[1] * 1e-6, z_mid]))
            nodes_2d = end_rec["nodes_2d"]
            n_ln, n_kz = nodes_2d.shape
            for j in range(n_ln):
                for kz in range(n_kz):
                    nid = int(nodes_2d[j, kz])
                    p_t = nodes_xyz[nid]
                    dp = p_t - np.array([exy[0] * 1e-6, exy[1] * 1e-6, z_mid])
                    dl = max(float(np.linalg.norm(dp)), 1e-9)
                    u_v = dp / dl if float(np.linalg.norm(dp)) > 1e-12 else ux
                    v_v = np.array([-u_v[1], u_v[0], 0.0]) if abs(u_v[2]) < 0.9 else ux
                    mid_pt = 0.5 * (np.array([exy[0] * 1e-6, exy[1] * 1e-6, z_mid]) + p_t)
                    filaments.append(ArbFilament(
                        n0=pidx, n1=nid,
                        p0=mid_pt.copy(), p1=mid_pt.copy(),
                        u_vec=u_v, v_vec=v_v,
                        length=1e-9, width=1e-6, thickness=1e-6,
                        resistance=1e-5, sigma=1e9,
                        is_via=True, is_tb_surf=False, is_side_surf=False,
                    ))
            return pidx, None, max(_estimate_island_width_um(best_isl.poly), 1.0)

        bias_pos_um = max(0.0, float(getattr(cond, "bias_um", 0.0)))
        pts_c = _clean_ring(np.asarray(best_isl.poly.points, dtype=np.float64), tol=1e-4)
        best_edge, best_edist, best_proj, d_unb, is_centered, is_outer = _analyze_nearest_edge(xy_um, pts_c, bias_pos_um)
        edge_dist_lim = 2.65

        def _is_narrow_sidewall_edge(ea_e: np.ndarray, eb_e: np.ndarray, proj_e: np.ndarray, d_unb_e: float, poly_e) -> bool:
            """True if a wide edge (>16 um) is a long sidewall of a narrow strip/bus rather than a wide-edge wave port."""
            ev = eb_e - ea_e
            el = float(np.linalg.norm(ev))
            if el <= 16.0:
                return False
            if d_unb_e > 1.35:
                return True
            ue = ev / el
            nc = np.array([-ue[1], ue[0]], dtype=np.float64)
            if bool(gdstk.inside([proj_e + 0.05 * nc], [poly_e])[0]):
                nin = nc
            elif bool(gdstk.inside([proj_e - 0.05 * nc], [poly_e])[0]):
                nin = -nc
            else:
                return True
            req_d = 0.25 * el
            s_steps = np.linspace(0.05, req_d, 8)
            tan_off = min(2.5, 0.15 * el)
            for du in (0.0, -tan_off, tan_off):
                base = proj_e + du * ue
                if all(gdstk.inside([base + float(s) * nin for s in s_steps], [poly_e])):
                    return False
            return True

        # Case 1B: Tier 1B Block-Structured Local-Arm Manhattan — EXACT half-cell boundary-edge filaments!
        # P0-11: Enforces `not is_centered` so trace-centered labels never snap sideways onto one sidewall.
        if best_isl.tier == "manhattan_blocks" and best_isl.blocks:
            if best_edge is not None and d_unb <= edge_dist_lim and not is_centered and not _is_narrow_sidewall_edge(best_edge[0], best_edge[1], best_proj, d_unb, best_isl.poly):
                ea, eb = best_edge
                is_vert_edge = abs(ea[0] - eb[0]) < 1e-3
                edge_recs = []
                if is_vert_edge:
                    x_e_um = 0.5 * (ea[0] + eb[0])
                    y_lo_e, y_hi_e = min(ea[1], eb[1]), max(ea[1], eb[1])
                    cand_recs = []
                    for B in best_isl.blocks:
                        if B["y1"] < y_lo_e - 0.05 or B["y0"] > y_hi_e + 0.05:
                            continue
                        if (not B["has_L"]) and abs(B["x0"] - x_e_um) < 0.06:
                            for iy in range(len(B["ym"])):
                                cand_recs.append((B, 0, iy, "L", x_e_um))
                        elif (not B["has_R"]) and abs(B["x1"] - x_e_um) < 0.06:
                            for iy in range(len(B["ym"])):
                                cand_recs.append((B, len(B["xm"]) - 1, iy, "R", x_e_um))
                    if cand_recs:
                        edge_recs = cand_recs
                elif abs(ea[1] - eb[1]) < 1e-3:
                    y_e_um = 0.5 * (ea[1] + eb[1])
                    x_lo_e, x_hi_e = min(ea[0], eb[0]), max(ea[0], eb[0])
                    cand_recs = []
                    for B in best_isl.blocks:
                        if B["x1"] < x_lo_e - 0.05 or B["x0"] > x_hi_e + 0.05:
                            continue
                        if (not B["has_B"]) and abs(B["y0"] - y_e_um) < 0.06:
                            for ix in range(len(B["xm"])):
                                cand_recs.append((B, ix, 0, "B", y_e_um))
                        elif (not B["has_T"]) and abs(B["y1"] - y_e_um) < 0.06:
                            for ix in range(len(B["xm"])):
                                cand_recs.append((B, ix, len(B["ym"]) - 1, "T", y_e_um))
                    if cand_recs:
                        edge_recs = cand_recs

                if edge_recs:
                    tot_span_um = sum(float(r[0]["dy"][r[2]] if r[3] in ("L", "R") else r[0]["dx"][r[1]]) for r in edge_recs)
                    use_unif = bool(uniform_sources and tot_span_um > 16.0 and len(edge_recs) > 1)
                    pidx = -1
                    if not use_unif:
                        pidx = _get_pidx(np.array([best_proj[0] * 1e-6, best_proj[1] * 1e-6, z_mid]))
                    pw_list = []
                    best_enid = -1
                    best_ed_p = 1e30
                    for (B, ix, iy, side, coord_um) in edge_recs:
                        ngrid_b = B["node_grid"]
                        if side in ("L", "R"):
                            x_e = coord_um * 1e-6
                            x_c = float(B["xm"][ix]) * 1e-6
                            y_c = float(B["ym"][iy]) * 1e-6
                            seg_l = abs(x_c - x_e)
                            dw_um = float(B["dy"][iy])
                            dw = dw_um * 1e-6
                            u_3d = ux if x_c >= x_e else -ux
                            v_3d = uy if x_c >= x_e else -uy
                            is_side = ((iy == 0 and not B["has_B"]) or (iy == len(B["ym"]) - 1 and not B["has_T"]))
                            if use_unif:
                                enid = len(nodes_xyz)
                                nodes_xyz.append(np.array([x_e, y_c, z_mid]))
                                pw_list.append((enid, dw_um / tot_span_um))
                                d_p = abs(float(B["ym"][iy]) - best_proj[1])
                                if d_p < best_ed_p:
                                    best_ed_p = d_p; best_enid = enid
                            else:
                                enid = pidx
                            for it in range(nt):
                                kz = it if best_isl.use_3d_z else 0
                                nid = int(ngrid_b[ix, iy, kz])
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=enid, n1=nid,
                                    p0=np.array([x_e, y_c, ct]), p1=np.array([x_c, y_c, ct]),
                                    u_vec=u_3d, v_vec=v_3d,
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sigma * dw * dt), sigma=sigma,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))
                        else:
                            y_e = coord_um * 1e-6
                            x_c = float(B["xm"][ix]) * 1e-6
                            y_c = float(B["ym"][iy]) * 1e-6
                            seg_l = abs(y_c - y_e)
                            dw_um = float(B["dx"][ix])
                            dw = dw_um * 1e-6
                            u_3d = uy if y_c >= y_e else -uy
                            v_3d = -ux if y_c >= y_e else ux
                            is_side = ((ix == 0 and not B["has_L"]) or (ix == len(B["xm"]) - 1 and not B["has_R"]))
                            if use_unif:
                                enid = len(nodes_xyz)
                                nodes_xyz.append(np.array([x_c, y_e, z_mid]))
                                pw_list.append((enid, dw_um / tot_span_um))
                                d_p = abs(float(B["xm"][ix]) - best_proj[0])
                                if d_p < best_ed_p:
                                    best_ed_p = d_p; best_enid = enid
                            else:
                                enid = pidx
                            for it in range(nt):
                                kz = it if best_isl.use_3d_z else 0
                                nid = int(ngrid_b[ix, iy, kz])
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=enid, n1=nid,
                                    p0=np.array([x_c, y_e, ct]), p1=np.array([x_c, y_c, ct]),
                                    u_vec=u_3d, v_vec=v_3d,
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sigma * dw * dt), sigma=sigma,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))
                    if use_unif:
                        return best_enid, pw_list, tot_span_um
                    return pidx, None, tot_span_um

        # Case 2: Tier 1 Manhattan Grid — EXACT half-cell boundary-edge filaments!
        # P0-11: Enforces `not is_centered` so trace-centered labels never snap sideways onto one sidewall.
        if best_isl.tier == "manhattan" and best_isl.active is not None and best_isl.node_grid is not None:
            xs, ys, active, ngrid = best_isl.xs, best_isl.ys, best_isl.active, best_isl.node_grid
            nx, ny = active.shape
            xm = 0.5 * (xs[:-1] + xs[1:])
            ym = 0.5 * (ys[:-1] + ys[1:])
            dx_arr = xs[1:] - xs[:-1]
            dy_arr = ys[1:] - ys[:-1]

            if best_edge is not None and d_unb <= edge_dist_lim and not is_centered and not _is_narrow_sidewall_edge(best_edge[0], best_edge[1], best_proj, d_unb, best_isl.poly):
                ea, eb = best_edge
                is_vert_edge = abs(ea[0] - eb[0]) < 1e-3
                edge_cells = []
                if is_vert_edge:
                    x_edge = 0.5 * (ea[0] + eb[0])
                    ix_line = int(np.argmin(np.abs(xs - x_edge)))
                    cands = []
                    for iy in range(ny):
                        if ix_line < nx and active[ix_line, iy] and (ix_line == 0 or not active[ix_line - 1, iy]):
                            cands.append((ix_line, iy, "L", x_edge))
                        elif ix_line > 0 and active[ix_line - 1, iy] and (ix_line == nx or not active[ix_line, iy]):
                            cands.append((ix_line - 1, iy, "R", x_edge))
                    if cands:
                        near_k = int(np.argmin([abs(ym[c[1]] - best_proj[1]) for c in cands]))
                        run = [cands[near_k]]
                        k = near_k - 1
                        while k >= 0 and cands[k][1] == run[0][1] - 1:
                            run.insert(0, cands[k]); k -= 1
                        k = near_k + 1
                        while k < len(cands) and cands[k][1] == run[-1][1] + 1:
                            run.append(cands[k]); k += 1
                        run_span = float(ys[run[-1][1] + 1] - ys[run[0][1]])
                        _t_edge_v = (float(best_proj[1]) - float(ys[run[0][1]])) / max(run_span, 1e-6)
                        _d_end_v = min(float(best_proj[1]) - float(ys[run[0][1]]), float(ys[run[-1][1] + 1]) - float(best_proj[1]))
                        _shared_v = (run_span > 16.0) and _edge_shared_by_other_port(cur_txt, best_isl.layer, ea, eb)
                        _vtx_v = (run_span > 16.0) and (_d_end_v < 0.8)
                        _corner_v = (run_span > 26.0 and (_t_edge_v < 0.12 or _t_edge_v > 0.88) and (run_span > 50.0 or _d_end_v < 1.2 or best_edist > 1.2) and not (is_outer and _d_end_v >= 1.5 and best_edist <= 0.8))
                        if _shared_v or _vtx_v or _corner_v:
                            edge_cells = [c for c in run if abs(ym[c[1]] - best_proj[1]) <= 2.5] or [cands[near_k]]
                        else:
                            edge_cells = run
                elif abs(ea[1] - eb[1]) < 1e-3:
                    y_edge = 0.5 * (ea[1] + eb[1])
                    iy_line = int(np.argmin(np.abs(ys - y_edge)))
                    cands = []
                    for ix in range(nx):
                        if iy_line < ny and active[ix, iy_line] and (iy_line == 0 or not active[ix, iy_line - 1]):
                            cands.append((ix, iy_line, "B", y_edge))
                        elif iy_line > 0 and active[ix, iy_line - 1] and (iy_line == ny or not active[ix, iy_line]):
                            cands.append((ix, iy_line - 1, "T", y_edge))
                    if cands:
                        near_k = int(np.argmin([abs(xm[c[0]] - best_proj[0]) for c in cands]))
                        run = [cands[near_k]]
                        k = near_k - 1
                        while k >= 0 and cands[k][0] == run[0][0] - 1:
                            run.insert(0, cands[k]); k -= 1
                        k = near_k + 1
                        while k < len(cands) and cands[k][0] == run[-1][0] + 1:
                            run.append(cands[k]); k += 1
                        run_span = float(xs[run[-1][0] + 1] - xs[run[0][0]])
                        _t_edge_h = (float(best_proj[0]) - float(xs[run[0][0]])) / max(run_span, 1e-6)
                        _d_end_h = min(float(best_proj[0]) - float(xs[run[0][0]]), float(xs[run[-1][0] + 1]) - float(best_proj[0]))
                        _shared_h = (run_span > 16.0) and _edge_shared_by_other_port(cur_txt, best_isl.layer, ea, eb)
                        _vtx_h = (run_span > 16.0) and (_d_end_h < 0.8)
                        _corner_h = (run_span > 26.0 and (_t_edge_h < 0.12 or _t_edge_h > 0.88) and (run_span > 50.0 or _d_end_h < 1.2 or best_edist > 1.2) and not (is_outer and _d_end_h >= 1.5 and best_edist <= 0.8))
                        if _shared_h or _vtx_h or _corner_h:
                            edge_cells = [c for c in run if abs(xm[c[0]] - best_proj[0]) <= 2.5] or [cands[near_k]]
                        else:
                            edge_cells = run

                valid_edge_cells = []
                for (ix, iy, side, coord_um) in edge_cells:
                    if side in ("L", "R"):
                        if bool(gdstk.inside([[0.95 * coord_um + 0.05 * float(xm[ix]), float(ym[iy])]], [best_isl.poly])[0]):
                            valid_edge_cells.append((ix, iy, side, coord_um))
                    else:
                        if bool(gdstk.inside([[float(xm[ix]), 0.95 * coord_um + 0.05 * float(ym[iy])]], [best_isl.poly])[0]):
                            valid_edge_cells.append((ix, iy, side, coord_um))
                if valid_edge_cells:
                    tot_span_um = sum(float(dy_arr[c[1]] if c[2] in ("L", "R") else dx_arr[c[0]]) for c in valid_edge_cells)
                    use_unif = bool(uniform_sources and tot_span_um > 16.0 and len(valid_edge_cells) > 1)
                    pidx = -1
                    if not use_unif:
                        pidx = _get_pidx(np.array([best_proj[0] * 1e-6, best_proj[1] * 1e-6, z_mid]))
                    pw_list = []
                    best_enid = -1
                    best_ed_p = 1e30
                    for (ix, iy, side, coord_um) in valid_edge_cells:
                        if side in ("L", "R"):
                            x_e = coord_um * 1e-6
                            x_c = float(xm[ix]) * 1e-6
                            y_c = float(ym[iy]) * 1e-6
                            seg_l = abs(x_c - x_e)
                            dw_um = float(dy_arr[iy])
                            dw = dw_um * 1e-6
                            u_3d = ux if x_c >= x_e else -ux
                            v_3d = uy if x_c >= x_e else -uy
                            is_side = (iy == 0 or not active[ix, iy - 1] or iy == ny - 1 or not active[ix, iy + 1])
                            if use_unif:
                                enid = len(nodes_xyz)
                                nodes_xyz.append(np.array([x_e, y_c, z_mid]))
                                pw_list.append((enid, dw_um / tot_span_um))
                                d_p = abs(float(ym[iy]) - best_proj[1])
                                if d_p < best_ed_p:
                                    best_ed_p = d_p; best_enid = enid
                            else:
                                enid = pidx
                            for it in range(nt):
                                kz = it if best_isl.use_3d_z else 0
                                nid = int(ngrid[ix, iy, kz])
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=enid, n1=nid,
                                    p0=np.array([x_e, y_c, ct]),
                                    p1=np.array([x_c, y_c, ct]),
                                    u_vec=u_3d, v_vec=v_3d,
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sigma * dw * dt), sigma=sigma,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))
                        else:
                            y_e = coord_um * 1e-6
                            x_c = float(xm[ix]) * 1e-6
                            y_c = float(ym[iy]) * 1e-6
                            seg_l = abs(y_c - y_e)
                            dw_um = float(dx_arr[ix])
                            dw = dw_um * 1e-6
                            u_3d = uy if y_c >= y_e else -uy
                            v_3d = -ux if y_c >= y_e else ux
                            is_side = (ix == 0 or not active[ix - 1, iy] or ix == nx - 1 or not active[ix + 1, iy])
                            if use_unif:
                                enid = len(nodes_xyz)
                                nodes_xyz.append(np.array([x_c, y_e, z_mid]))
                                pw_list.append((enid, dw_um / tot_span_um))
                                d_p = abs(float(xm[ix]) - best_proj[0])
                                if d_p < best_ed_p:
                                    best_ed_p = d_p; best_enid = enid
                            else:
                                enid = pidx
                            for it in range(nt):
                                kz = it if best_isl.use_3d_z else 0
                                nid = int(ngrid[ix, iy, kz])
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=enid, n1=nid,
                                    p0=np.array([x_c, y_e, ct]),
                                    p1=np.array([x_c, y_c, ct]),
                                    u_vec=u_3d, v_vec=v_3d,
                                    length=seg_l, width=dw, thickness=dt,
                                    resistance=seg_l / (sigma * dw * dt), sigma=sigma,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))
                    if use_unif:
                        return best_enid, pw_list, tot_span_um
                    return pidx, None, tot_span_um

        # Case 2B (v7.3 breakthrough): Tier 2B Cut-Cell & Oblique Boundary-Edge Ports!
        # Attaches labels near vertical, horizontal, OR 45-deg/oblique edges on cut-cell islands
        # via exact half-cell boundary filaments and power-conjugate uniform-current excitation
        # (wide edges > 16 um), eliminating single-node spreading resistance & inductance (+6-15 pH / +0.6 Ohm).
        if best_isl.tier == "cutcell" and best_isl.cells and best_edge is not None and d_unb <= edge_dist_lim and not is_centered and not _is_narrow_sidewall_edge(best_edge[0], best_edge[1], best_proj, d_unb, best_isl.poly):
            ea, eb = best_edge
            e_vec = eb - ea
            e_len = float(np.linalg.norm(e_vec))
            if e_len >= 0.25:
                u_e = e_vec / e_len
                n_cand = np.array([-u_e[1], u_e[0]], dtype=np.float64)
                if bool(gdstk.inside([best_proj + 0.05 * n_cand], [best_isl.poly])[0]):
                    n_in = n_cand
                elif bool(gdstk.inside([best_proj - 0.05 * n_cand], [best_isl.poly])[0]):
                    n_in = -n_cand
                else:
                    n_in = n_cand if float(np.dot(xy_um - best_proj, n_cand)) >= 0.0 else -n_cand

                raw_bcells = []
                for c in best_isl.cells:
                    rel = c.xy_um - ea
                    t_u = float(np.dot(rel, u_e))
                    s_in = float(np.dot(rel, n_in))
                    w_t = max(abs(u_e[0]) * c.dx_um + abs(u_e[1]) * c.dy_um, 0.1)
                    h_n = max(0.5 * (abs(n_in[0]) * c.dx_um + abs(n_in[1]) * c.dy_um), 0.1)
                    if t_u < -0.25 * w_t or t_u > e_len + 0.25 * w_t:
                        continue
                    if s_in < -0.05 or s_in > max(1.85 * h_n, h_n + 1.0):
                        continue
                    tc = max(0.0, min(e_len, t_u))
                    p_e = ea + tc * u_e
                    if not _segment_inside_polys(0.95 * p_e + 0.05 * c.xy_um, c.xy_um, [best_isl.poly], 5):
                        continue
                    raw_bcells.append((tc, max(s_in, 0.0), w_t, p_e, c))

                if raw_bcells:
                    # Retain strictly the outermost boundary row along the edge (no second-row duplicates)
                    raw_bcells.sort(key=lambda item: item[0])
                    min_s = min(item[1] for item in raw_bcells)
                    dedup_bc: List[Tuple[float, float, float, np.ndarray, _CellNodeRecord]] = []
                    for item in raw_bcells:
                        tc, s_in, w_t, p_e, c = item
                        h_n = max(0.5 * (abs(n_in[0]) * c.dx_um + abs(n_in[1]) * c.dy_um), 0.1)
                        if s_in > max(1.55 * h_n, min_s + 0.65):
                            continue
                        if dedup_bc and abs(tc - dedup_bc[-1][0]) < 0.45 * min(w_t, dedup_bc[-1][2]):
                            if s_in < dedup_bc[-1][1]:
                                dedup_bc[-1] = item
                        else:
                            dedup_bc.append(item)

                    if dedup_bc:
                        t_proj_lbl = float(np.dot(best_proj - ea, u_e))
                        _t_frac = t_proj_lbl / max(e_len, 1e-6)
                        _d_end = min(t_proj_lbl, e_len - t_proj_lbl)
                        _shared_b = (e_len > 16.0) and _edge_shared_by_other_port(cur_txt, best_isl.layer, ea, eb)
                        _vtx_b = (e_len > 16.0) and (_d_end < 0.8)
                        _corner_b = (e_len > 26.0 and (_t_frac < 0.12 or _t_frac > 0.88) and (e_len > 50.0 or _d_end < 1.2 or best_edist > 1.2) and not (is_outer and _d_end >= 1.5 and best_edist <= 0.8))
                        if _shared_b or _vtx_b or _corner_b:
                            loc_bc = [it for it in dedup_bc if abs(it[0] - t_proj_lbl) <= 2.5]
                            dedup_bc = loc_bc if loc_bc else [min(dedup_bc, key=lambda it: abs(it[0] - t_proj_lbl))]

                        # Partition edge tangent span cleanly via Voronoi midpoints along u_e
                        n_bc = len(dedup_bc)
                        t_arr = [it[0] for it in dedup_bc]
                        dw_list_um = []
                        for idx_b in range(n_bc):
                            wt_i = dedup_bc[idx_b][2]
                            lo_t = max(0.0, t_arr[idx_b] - 0.5 * wt_i) if idx_b == 0 else 0.5 * (t_arr[idx_b - 1] + t_arr[idx_b])
                            hi_t = min(e_len, t_arr[idx_b] + 0.5 * wt_i) if idx_b == n_bc - 1 else 0.5 * (t_arr[idx_b] + t_arr[idx_b + 1])
                            dw_i = max(min(hi_t - lo_t, 1.5 * wt_i), 0.35 * wt_i, 0.1)
                            dw_list_um.append(dw_i)

                        tot_span_um = float(sum(dw_list_um))
                        use_unif = bool(uniform_sources and tot_span_um > 16.0 and n_bc > 1)
                        pidx = -1
                        if not use_unif:
                            pidx = _get_pidx(np.array([best_proj[0] * 1e-6, best_proj[1] * 1e-6, z_mid]))
                        pw_list = []
                        best_enid = -1
                        best_ed_p = 1e30
                        for idx_b, (tc, _, _, p_e_um, c_b) in enumerate(dedup_bc):
                            dw_um = dw_list_um[idx_b]
                            dw_m = dw_um * 1e-6
                            p0_2d = p_e_um * 1e-6
                            p1_2d = c_b.xy_um * 1e-6
                            dp_2d = p1_2d - p0_2d
                            seg_l = max(float(np.linalg.norm(dp_2d)), 0.05e-6)
                            if float(np.linalg.norm(dp_2d)) > 1e-12:
                                u_2d = dp_2d / float(np.linalg.norm(dp_2d))
                            else:
                                u_2d = n_in
                            u_3d = np.array([u_2d[0], u_2d[1], 0.0], dtype=np.float64)
                            v_3d = np.array([-u_2d[1], u_2d[0], 0.0], dtype=np.float64)
                            is_side = (idx_b == 0 or idx_b == n_bc - 1)
                            if use_unif:
                                enid = len(nodes_xyz)
                                nodes_xyz.append(np.array([p0_2d[0], p0_2d[1], z_mid]))
                                pw_list.append((enid, dw_um / tot_span_um))
                                d_p = abs(tc - t_proj_lbl)
                                if d_p < best_ed_p:
                                    best_ed_p = d_p; best_enid = enid
                            else:
                                enid = pidx
                            nz_c = len(c_b.z_nodes)
                            for it in range(nt):
                                kz = min(it if best_isl.use_3d_z else 0, nz_c - 1)
                                nid = int(c_b.z_nodes[kz])
                                ct = float(t_centers[it])
                                dt = float(t_edges[it + 1] - t_edges[it])
                                filaments.append(ArbFilament(
                                    n0=enid, n1=nid,
                                    p0=np.array([p0_2d[0], p0_2d[1], ct]),
                                    p1=np.array([p1_2d[0], p1_2d[1], ct]),
                                    u_vec=u_3d, v_vec=v_3d,
                                    length=seg_l, width=dw_m, thickness=dt,
                                    resistance=seg_l / (sigma * dw_m * dt), sigma=sigma,
                                    is_via=False, is_tb_surf=(it == 0 or it == nt - 1), is_side_surf=is_side,
                                ))
                        if use_unif:
                            return best_enid, pw_list, tot_span_um
                        return pidx, None, tot_span_um

        # Case 3 (P1-10): General / Centered Interior Distributed Tap
        # - Sub-case 3A (`is_centered`): power-conjugate transverse cross-section across all lanes!
        # - Sub-case 3B (interior plate tap): compact power-conjugate local pad cluster (no pinhole constriction, no horizontal shorting)!
        c_xys = np.array([c.xy_um for c in best_isl.cells], dtype=np.float64)
        c_dists = np.linalg.norm(c_xys - xy_um[None, :], axis=1)
        i_near = int(np.argmin(c_dists))
        c_near = best_isl.cells[i_near]

        cluster_items: List[Tuple[_CellNodeRecord, float]] = []
        if is_centered and best_edge is not None and len(best_isl.cells) > 1:
            # Sub-case 3A: Centered on a finite-width trace/bar — tap full transverse cross-section
            ea_c, eb_c = best_edge
            ev_c = eb_c - ea_c
            el_c = max(float(np.linalg.norm(ev_c)), 1e-9)
            u_along = ev_c / el_c
            n_trans = np.array([-u_along[1], u_along[0]], dtype=np.float64)
            step_along = max(abs(u_along[0]) * c_near.dx_um + abs(u_along[1]) * c_near.dy_um, 0.5)
            half_w_lim = best_edist + 0.5
            for c_cand in best_isl.cells:
                rel_c = c_cand.xy_um - c_near.xy_um
                d_along = abs(float(np.dot(rel_c, u_along)))
                d_trans = abs(float(np.dot(rel_c, n_trans)))
                if d_along <= 0.55 * step_along and d_trans <= half_w_lim:
                    if c_cand is c_near or _segment_inside_polys(c_near.xy_um, c_cand.xy_um, [best_isl.poly], 5):
                        w_trans = max(abs(n_trans[0]) * c_cand.dx_um + abs(n_trans[1]) * c_cand.dy_um, 0.1)
                        cluster_items.append((c_cand, w_trans))
        elif best_edist > edge_dist_lim and max(c_near.dx_um, c_near.dy_um) <= 3.0 and len(best_isl.cells) > 1:
            # Sub-case 3B: Deep interior tap ONLY on a genuinely small pinhole cell (<= 3 um in both axes)
            # — compact <= 2.5 um pad cluster prevents pinhole constriction without over-grabbing wide pad cells
            # or breaking multi-pin GSG equipotential ground merging.
            r_tap = min(2.5, max(1.15 * max(c_near.dx_um, c_near.dy_um), min(2.0, 0.75 * best_edist)))
            cand_idx = np.where(c_dists <= r_tap)[0]
            cand_idx = cand_idx[np.argsort(c_dists[cand_idx])][:9]
            for ci in cand_idx:
                c_cand = best_isl.cells[int(ci)]
                if c_cand is c_near or _segment_inside_polys(c_near.xy_um, c_cand.xy_um, [best_isl.poly], 5):
                    cluster_items.append((c_cand, max(c_cand.dx_um * c_cand.dy_um, 0.05)))

        if len(cluster_items) > 1:
            tot_w = sum(w for _, w in cluster_items)
            pw_list: List[Tuple[int, float]] = []
            rep_enid = -1
            for c_item, w_item in cluster_items:
                enid = len(nodes_xyz)
                nodes_xyz.append(np.array([c_item.xy_um[0] * 1e-6, c_item.xy_um[1] * 1e-6, z_mid]))
                for nid in c_item.z_nodes:
                    mid_pt = 0.5 * (nodes_xyz[enid] + nodes_xyz[nid])
                    filaments.append(ArbFilament(
                        n0=enid, n1=nid,
                        p0=mid_pt.copy(), p1=mid_pt.copy(),
                        u_vec=uz, v_vec=ux,
                        length=1e-9, width=1e-6, thickness=1e-6,
                        resistance=1e-5, sigma=1e9,
                        is_via=True, is_tb_surf=False, is_side_surf=False,
                    ))
                pw_list.append((enid, float(w_item) / max(tot_w, 1e-12)))
                if c_item is c_near:
                    rep_enid = enid
            if rep_enid < 0:
                rep_enid = pw_list[0][0]
            eff_span = max(math.sqrt(tot_w) if not is_centered else tot_w, 1.0)
            return rep_enid, pw_list, eff_span

        pidx = _get_pidx(np.array([c_near.xy_um[0] * 1e-6, c_near.xy_um[1] * 1e-6, z_mid]))
        for nid in c_near.z_nodes:
            mid_pt = 0.5 * (np.array([c_near.xy_um[0] * 1e-6, c_near.xy_um[1] * 1e-6, z_mid]) + nodes_xyz[nid])
            filaments.append(ArbFilament(
                n0=pidx, n1=nid,
                p0=mid_pt.copy(), p1=mid_pt.copy(),
                u_vec=uz, v_vec=ux,
                length=1e-9, width=1e-6, thickness=1e-6,
                resistance=1e-5, sigma=1e9,
                is_via=True, is_tb_surf=False, is_side_surf=False,
            ))
        return pidx, None, max(c_near.dx_um, c_near.dy_um, 1.0)

    port_weights: Dict[str, List[Tuple[int, float]]] = {}
    n_labels_matched = 0
    for txt, locs in labels_by_name.items():
        valid_locs = []
        for xy_um, lname in locs:
            isl_m = _find_best_island_for_label(xy_um, lname)
            if isl_m is not None:
                valid_locs.append((xy_um, isl_m))
        if not valid_locs:
            continue

        if len(valid_locs) == 1:
            rep_nid, pw_list, _ = _attach_label_location(txt, valid_locs[0][0], valid_locs[0][1])
            port_nodes[txt] = rep_nid
            if pw_list is not None:
                port_weights[txt] = pw_list
            n_labels_matched += 1
        else:
            # P1-9: Attach ALL distinct pads sharing port name `txt`!
            # First location establishes whether this port is distributed or compact;
            # if all pads are compact single-node terminals, share one equipotential pidx
            # (exact KCL without spatial bridge filaments). If any pad is distributed,
            # merge all pads via span-proportional power-conjugate port_weights.
            atts: List[Tuple[int, Optional[List[Tuple[int, float]]], float]] = []
            # Attach first pad to inspect
            r0, pw0, sp0 = _attach_label_location(txt, valid_locs[0][0], valid_locs[0][1], shared_pidx=None)
            atts.append((r0, pw0, sp0))
            use_shared = (pw0 is None)
            for xy_m, isl_m in valid_locs[1:]:
                rm, pwm, spm = _attach_label_location(
                    txt, xy_m, isl_m, shared_pidx=(r0 if use_shared else None)
                )
                atts.append((rm, pwm, spm))
                if pwm is not None:
                    use_shared = False
            port_nodes[txt] = r0
            if any(pw is not None for _, pw, _ in atts):
                tot_sp = sum(max(sp, 1e-6) for _, _, sp in atts)
                merged_pw: Dict[int, float] = {}
                for r_i, pw_i, sp_i in atts:
                    pad_frac = max(sp_i, 1e-6) / max(tot_sp, 1e-12)
                    if pw_i is not None:
                        wsum_i = sum(w for _, w in pw_i)
                        for nid_k, w_k in pw_i:
                            merged_pw[nid_k] = merged_pw.get(nid_k, 0.0) + pad_frac * (w_k / max(wsum_i, 1e-12))
                    else:
                        merged_pw[r_i] = merged_pw.get(r_i, 0.0) + pad_frac
                port_weights[txt] = list(merged_pw.items())
            n_labels_matched += len(valid_locs)

    # Optional lossless long-panel subdivision (splits horizontal & sidewall panels > max_panel_um
    # into sub-panels bound to the exact same potential nodes — zero extra filaments or nodes!)
    if max_panel_um is not None and max_panel_um > 0.2:
        lim_m = max_panel_um * gs * 1e-6
        sub_panels: List[SurfacePanel] = []
        for p in panels:
            nu = max(1, int(math.ceil(p.len_u / lim_m))) if p.len_u > lim_m * 1.05 else 1
            nv = max(1, int(math.ceil(p.len_v / lim_m))) if (not p.is_vertical and p.len_v > lim_m * 1.05) else 1
            if nu == 1 and nv == 1:
                sub_panels.append(SurfacePanel(
                    len(sub_panels), p.node_idx, p.center, p.u_vec, p.v_vec,
                    p.len_u, p.len_v, p.area, p.z_level, p.is_vertical
                ))
            else:
                du = p.len_u / nu
                dv = p.len_v / nv
                for iu in range(nu):
                    off_u = ((iu + 0.5) / nu - 0.5) * p.len_u
                    for iv in range(nv):
                        off_v = ((iv + 0.5) / nv - 0.5) * p.len_v
                        c = p.center + off_u * p.u_vec + off_v * p.v_vec
                        sub_panels.append(SurfacePanel(
                            len(sub_panels), p.node_idx, c, p.u_vec, p.v_vec,
                            du, dv, du * dv, p.z_level, p.is_vertical
                        ))
        panels = sub_panels

    mesh_out = {
        "n_nodes": len(nodes_xyz),
        "nodes_xyz": np.asarray(nodes_xyz, dtype=np.float64) if nodes_xyz else np.empty((0, 3)),
        "port_nodes": port_nodes,
        "port_weights": port_weights,
        "filaments": filaments,
        "panels": panels,
        "rf_mom_substructures": rf_mom_substructures,
        "bypass_mom_substructures": bypass_mom_substructures,
        "healed_slots_by_layer": healed_slots_by_layer,
    }

    # P0-10: Run mandatory mesh topological & port-connectivity integrity check at build completion!
    mesh_validation = validate_peec_mesh(mesh_out, port_defs=port_defs, seam_failed=n_seam_failed)
    missing_ports = sorted(lbl for lbl in (needed_labels or set()) if lbl not in port_nodes)
    mesh_validation["missing_ports"] = missing_ports
    if missing_ports:
        mesh_validation["valid"] = False
    if not mesh_validation["valid"] or missing_ports:
        warnings.append(
            f"MESH_VALIDATION_ISSUE: valid={mesh_validation['valid']} "
            f"disconnected_ports={mesh_validation['disconnected_ports']} "
            f"open_ports={mesh_validation['open_ports']} "
            f"shorted_ports={mesh_validation.get('shorted_ports', [])} "
            f"isolated_port_comp={mesh_validation.get('isolated_port_components', [])} "
            f"missing_ports={missing_ports} "
            f"seam_failed={n_seam_failed} "
            f"isolated_nodes={mesh_validation['isolated_nodes']} "
            f"oob={mesh_validation['oob']} bad_r={mesh_validation['bad_r_fils']}"
        )

    topo_audit = audit_mesh_topology(
        mesh_out, merged_cond_polys, parsed_proc,
        port_defs=port_defs, tol_um=1e-3, max_detour_ratio=2.5,
    )
    n_air_bridges = int(topo_audit.get("n_air_bridges", 0) or 0)
    mesh_validation["air_bridges"] = n_air_bridges
    mesh_validation["air_bridges_by_layer"] = dict(topo_audit.get("air_bridges_by_layer", {}) or {})
    if n_air_bridges > 0:
        mesh_validation["valid"] = False
        warnings.append(
            f"TOPOLOGY_AUDIT_AIR_BRIDGES: {n_air_bridges} horizontal filament(s) "
            f"crossed outside raw metal polygons: {topo_audit['air_bridges_by_layer']}"
        )
    if topo_audit["gnd_detour_warnings"]:
        wp = topo_audit["worst_gnd_pair"]
        warnings.append(
            f"TOPOLOGY_AUDIT_GND_DETOUR: {len(topo_audit['gnd_detour_warnings'])} ground pair(s) "
            f"exceeded 2.5x detour (worst={wp})"
        )

    mesh_time_s = time.perf_counter() - t0
    area_rel_err = abs(total_area_mesh_um2 - total_area_gds_um2) / max(total_area_gds_um2, 1e-9)
    mesh_out["gds_stats"] = {
        "gds_path": gds_path,
        "cell_name": cell.name,
        "mesh_time_s": round(mesh_time_s, 4),
        "n_islands": len(islands),
        "tier_counts": tier_counts,
        "n_vias_raw": n_vias_raw,
        "n_vias_merged_blocks": n_vias_merged_blocks,
        "n_vias_connected": n_vias_connected,
        "n_slots_healed": n_slots_healed_total,
        "n_rf_moms_compressed": len(rf_mom_substructures),
        "n_bypass_moms_compressed": len(bypass_mom_substructures),
        "sunk_floating_ports": sunk_floating_ports,
        "n_labels_raw": len(raw_labels),
        "n_labels_matched": n_labels_matched,
        "total_area_gds_um2": round(total_area_gds_um2, 3),
        "total_area_mesh_um2": round(total_area_mesh_um2, 3),
        "area_rel_err": round(area_rel_err, 5),
        "seam_stitch_stats": {
            "n_total": n_seam_total,
            "n_stitched": n_seam_stitched,
            "n_failed": n_seam_failed,
            "failures": seam_failures,
        },
        "mesh_validation": mesh_validation,
        "topology_audit": topo_audit,
        "warnings": warnings,
    }
    return mesh_out


def validate_peec_mesh(
    mesh: dict,
    port_defs: Optional[List[str]] = None,
    seam_failed: int = 0,
    n_air_bridges: Optional[int] = None,
) -> dict:
    """
    Real topological & port-connectivity integrity check on a PEEC mesh dict (P0-10, B2, B4).

    Uses two distinct union-find graphs:
      - `uf_all` (all valid filaments): checks physical DC connectivity (open/isolated port detection,
        and `port_pos_ref_dc_connected` / `port_pos_ref_same_comp` — note: DC continuity through real
        finite-impedance conductor filaments is valid and expected for 1-port inductors, baluns, and stubs).
      - `uf_short` (zero-length `l <= 1e-8 m` or ultra-low-R `< 1e-5 Ohm` virtual tie/shorting edges):
        flags true electrical shorts (`shorted_ports`, `port_pos_ref_shorted`) when `pos` and `ref` share
        any node ID or fall in the same zero-impedance equivalence class -> sets `valid = False`.
    """
    nn = int(mesh["n_nodes"])
    fils = mesh["filaments"]
    pans = mesh["panels"]
    pnodes = mesh["port_nodes"]
    pweights = mesh.get("port_weights", {}) or {}
    if n_air_bridges is None:
        _ta_existing = (mesh.get("gds_stats") or {}).get("topology_audit") or {}
        n_air_bridges_eff = int(_ta_existing.get("n_air_bridges", 0) or 0)
    else:
        n_air_bridges_eff = int(n_air_bridges)

    deg = np.zeros(nn, dtype=np.int32)
    zero_len = 0
    bad_r = 0
    oob = 0
    for f in fils:
        if not (0 <= f.n0 < nn and 0 <= f.n1 < nn) or f.n0 == f.n1:
            oob += 1
        else:
            deg[f.n0] += 1
            deg[f.n1] += 1
        if not (math.isfinite(f.length) and f.length > 0.0):
            zero_len += 1
        if not (math.isfinite(f.resistance) and f.resistance > 0.0):
            bad_r += 1

    bad_pan = 0
    for p in pans:
        if not (0 <= p.node_idx < nn):
            oob += 1
        if not (math.isfinite(p.area) and p.area > 1e-18 and p.len_u > 0.0 and p.len_v > 0.0):
            bad_pan += 1

    disconnected_ports = []
    open_ports = []
    for k, v in pnodes.items():
        wlist = pweights.get(k)
        if wlist:
            wsum = sum(float(w) for _, w in wlist)
            bad_w = any(not (0 <= int(nid) < nn and deg[int(nid)] >= 1) for nid, _ in wlist)
            if bad_w or not (math.isfinite(wsum) and abs(wsum) > 1e-12):
                disconnected_ports.append(k)
                open_ports.append(k)
        elif not (0 <= v < nn and deg[v] >= 1):
            disconnected_ports.append(k)
            open_ports.append(k)
    isolated_nodes = int(np.sum(deg == 0))

    # Dual union-find:
    # 1) uf_all (all filaments) -> physical connectivity / open-port & DC-path audit
    # 2) uf_short (zero-length <= 1e-8 m or ultra-low-R < 1e-5 Ohm tie/short edges) -> dead-short port audit
    parent = list(range(nn))
    parent_short = list(range(nn))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _find_short(x: int) -> int:
        while parent_short[x] != x:
            parent_short[x] = parent_short[parent_short[x]]
            x = parent_short[x]
        return x

    for f in fils:
        if 0 <= f.n0 < nn and 0 <= f.n1 < nn:
            ra, rb = _find(f.n0), _find(f.n1)
            if ra != rb:
                parent[ra] = rb
            is_short_edge = (
                (not (math.isfinite(f.length) and float(f.length) > 1e-8))
                or (math.isfinite(f.resistance) and float(f.resistance) < 1e-5)
            )
            if is_short_edge:
                sa, sb = _find_short(f.n0), _find_short(f.n1)
                if sa != sb:
                    parent_short[sa] = sb

    comp_phys_fils: Dict[int, int] = defaultdict(int)
    for f in fils:
        if 0 <= f.n0 < nn and 0 <= f.n1 < nn and (not f.is_via) and float(f.length) > 1e-8:
            comp_phys_fils[_find(f.n0)] += 1
    n_comp = len(set(_find(i) for i in range(nn))) if nn > 0 else 0

    port_components: Dict[str, int] = {}
    isolated_port_components: List[str] = []
    for k, v in pnodes.items():
        if 0 <= v < nn:
            rc = _find(int(v))
            port_components[k] = int(rc)
            if comp_phys_fils.get(rc, 0) == 0:
                isolated_port_components.append(k)
                if k not in open_ports:
                    open_ports.append(k)

    def _label_nids(lbl: str) -> set:
        s: set = set()
        wlist = pweights.get(lbl)
        if wlist:
            for nid_w, _ in wlist:
                if 0 <= int(nid_w) < nn:
                    s.add(int(nid_w))
        if lbl in pnodes and 0 <= int(pnodes[lbl]) < nn:
            s.add(int(pnodes[lbl]))
        return s

    # B2: Distinguish true electrical dead-shorts (same node OR zero-length/ultra-low-R tie in uf_short)
    # from legitimate physical DC conductive continuity (e.g. 1-port spiral inductor / balun winding in uf_all).
    shorted_ports: List[str] = []
    port_pos_ref_shorted: Dict[str, bool] = {}
    port_pos_ref_dc_connected: Dict[str, bool] = {}
    port_pos_ref_same_comp: Dict[str, bool] = {}
    if port_defs:
        for spec in port_defs:
            pname = spec.split("=", 1)[0].strip() if "=" in spec else spec.strip()
            rhs = spec.split("=", 1)[1].strip() if "=" in spec else spec.strip()
            if ":" in rhs:
                pos_s, ref_s = rhs.split(":", 1)
                pos_lbls = [t.strip() for t in pos_s.split(",") if t.strip()]
                ref_lbls = [t.strip() for t in ref_s.split(",") if t.strip()]
                pos_nids: set = set()
                for t in pos_lbls:
                    pos_nids.update(_label_nids(t))
                ref_nids: set = set()
                for t in ref_lbls:
                    ref_nids.update(_label_nids(t))
                is_shorted = False
                if pos_nids and ref_nids:
                    if pos_nids & ref_nids:
                        is_shorted = True
                    else:
                        pos_sc = {_find_short(n) for n in pos_nids}
                        ref_sc = {_find_short(n) for n in ref_nids}
                        if pos_sc & ref_sc:
                            is_shorted = True
                port_pos_ref_shorted[pname] = bool(is_shorted)
                if is_shorted:
                    shorted_ports.append(pname)
                pos_cs = {_find(n) for n in pos_nids} if pos_nids else {port_components[t] for t in pos_lbls if t in port_components}
                ref_cs = {_find(n) for n in ref_nids} if ref_nids else {port_components[t] for t in ref_lbls if t in port_components}
                if pos_cs and ref_cs:
                    dc_conn = bool(pos_cs & ref_cs)
                    port_pos_ref_dc_connected[pname] = dc_conn
                    # Legacy key: physical DC conductive path continuity (NOT electrical dead-short!)
                    port_pos_ref_same_comp[pname] = dc_conn

    ok = (
        oob == 0 and zero_len == 0 and bad_r == 0 and bad_pan == 0
        and not disconnected_ports and not open_ports
        and not shorted_ports and not isolated_port_components
        and isolated_nodes == 0 and int(seam_failed) == 0
        and int(n_air_bridges_eff) == 0
    )
    return {
        "valid": ok,
        "n_nodes": nn,
        "n_filaments": len(fils),
        "n_panels": len(pans),
        "n_ports_raw": len(pnodes),
        "n_components": n_comp,
        "oob": oob,
        "zero_len_fils": zero_len,
        "bad_r_fils": bad_r,
        "bad_panels": bad_pan,
        "isolated_nodes": isolated_nodes,
        "seam_failed": int(seam_failed),
        "air_bridges": int(n_air_bridges_eff),
        "disconnected_ports": disconnected_ports,
        "open_ports": open_ports,
        "shorted_ports": shorted_ports,
        "isolated_port_components": isolated_port_components,
        "port_components": port_components,
        "port_pos_ref_shorted": port_pos_ref_shorted,
        "port_pos_ref_dc_connected": port_pos_ref_dc_connected,
        "port_pos_ref_same_comp": port_pos_ref_same_comp,
    }

# ============================================================================
# Part 2: Full-Chip Iter 2.5 MOM Archetype Unit-Cell Mesher
# ============================================================================
@dataclass
class UnitCellMesh:
    arch_id: str
    nodes_xyz: np.ndarray        # (nn, 3) meters
    filaments: List[ArbFilament]
    panels: List[SurfacePanel]
    port_nodes: Dict[str, int]   # {"VDD": nid_pos, "VSS": nid_neg}
    vdd_node_mask: np.ndarray    # bool (nn,) — internal net polarity
    vss_node_mask: np.ndarray    # bool (nn,)
    geom_scale: float


def build_mom_archetype_mesh(
    arch: DiscoveredArchetype,
    pp,
    n_seg_finger: int = 4,
    add_m8_pads: bool = True,
    n_lanes_pan: int = 3,
) -> UnitCellMesh:
    """
    Build a clean, zero-overlap 3D PEEC/MPIE mesh directly from a DiscoveredArchetype's rectangles!
    Handles arbitrary finger count, spacing, layers (M3..M6), stacked bus vias (via3..via5),
    and riser pads (via6 -> M7 -> via7 -> M8).
    """
    gs = float(getattr(pp, "geom_scale", 1.0))
    stackup = parsed_process_to_stackup_dict(pp)
    layers_info = stackup["layers"]

    # Separate metal rects vs via rects; note M3..M6 are MOM core layers, M7/M8 are riser pads
    metal_rects: Dict[str, List[RectPoly]] = {}
    via_rects: Dict[str, List[RectPoly]] = {}
    for r in arch.rects:
        if r.layer_name in pp.conductors:
            metal_rects.setdefault(r.layer_name, []).append(r)
        elif r.layer_name in pp.vias:
            via_rects.setdefault(r.layer_name, []).append(r)

    # Optionally add M8 landing pads matching M7 riser pads (for T0 standalone where ports sit on M8!)
    if add_m8_pads and "metal7" in metal_rects and "metal8" not in metal_rects:
        metal_rects["metal8"] = [RectPoly("metal8", r.x0, r.y0, r.x1, r.y1) for r in metal_rects["metal7"]]

    nodes_xyz: List[np.ndarray] = []
    filaments: List[ArbFilament] = []
    panels: List[SurfacePanel] = []
    uz = np.array([0.0, 0.0, 1.0], dtype=float)

    def add_node(x_m: float, y_m: float, z_m: float) -> int:
        nid = len(nodes_xyz)
        nodes_xyz.append(np.array([x_m, y_m, z_m], dtype=float))
        return nid

    # Store per-layer station records: (layer_name, x_m, y_m, z_mid_m, nid) for via stitching
    layer_nodes: Dict[str, List[Tuple[float, float, int]]] = {}

    # 1. Mesh each metal layer (bus bars + fingers + riser pads) with exact bias & dynamic sigma!
    for mname, rects in sorted(metal_rects.items()):
        c = pp.conductors[mname]
        z_bot = c.z_bot_um * 1e-6
        thick = c.thickness_um * 1e-6
        z_top = z_bot + thick
        z_mid = z_bot + 0.5 * thick
        layer_nodes[mname] = []

        # Distinguish long narrow fingers (aspect > 4) vs bus bars / riser pads
        fingers = []
        buses = []
        for r in rects:
            dx = r.x1 - r.x0
            dy = r.y1 - r.y0
            if max(dx, dy) / max(min(dx, dy), 1e-6) > 5.0 and min(dx, dy) <= 1.2:
                fingers.append(r)
            else:
                buses.append(r)

        # Estimate finger spacing on this layer for exact dynamic bias & Rsh table lookup!
        finger_sp = 0.5 * gs
        if len(fingers) >= 2:
            # Determine finger orientation (horizontal if dx > dy)
            horiz_f = (fingers[0].x1 - fingers[0].x0) >= (fingers[0].y1 - fingers[0].y0)
            coords = sorted(0.5 * (r.y0 + r.y1) if horiz_f else 0.5 * (r.x0 + r.x1) for r in fingers)
            w_nom = (fingers[0].y1 - fingers[0].y0) if horiz_f else (fingers[0].x1 - fingers[0].x0)
            pitches = [coords[k + 1] - coords[k] for k in range(len(coords) - 1) if coords[k + 1] - coords[k] > 0.1]
            if pitches:
                finger_sp = max(0.05, (float(np.median(pitches)) - w_nom) * gs)

        # 1a. Mesh bus bars / riser pads first, placing nodes at every contacting finger y (or x) coordinate!
        bus_edge_nodes: List[Tuple[RectPoly, List[Tuple[float, float, int]]]] = []
        for b in buses:
            dx_um = (b.x1 - b.x0) * gs
            dy_um = (b.y1 - b.y0) * gs
            w_bus_um = min(dx_um, dy_um)
            b_bias = pp.eval_conductor_bias_um(mname, w_bus_um, max(finger_sp, 1.0))
            b_sig = pp.eval_conductor_sigma(mname, w_bus_um, max(finger_sp, 1.0))
            # Bus runs along its longer axis
            is_vert = dy_um >= dx_um
            bx0, by0, bx1, by1 = b.x0 * gs, b.y0 * gs, b.x1 * gs, b.y1 * gs
            # Apply 2D etch bias on outer exposed edges
            bx0_e, bx1_e = bx0 - b_bias, bx1 + b_bias
            by0_e, by1_e = by0 - b_bias, by1 + b_bias
            b_w = (bx1_e - bx0_e) * 1e-6 if is_vert else (by1_e - by0_e) * 1e-6

            # Collect split coordinates along bus major axis from contacting fingers + uniform subdiv
            if is_vert:
                xc_m = 0.5 * (bx0_e + bx1_e) * 1e-6
                splits = [by0_e, by1_e]
                for f in fingers:
                    fx0, fx1 = f.x0 * gs, f.x1 * gs
                    fyc = 0.5 * (f.y0 + f.y1) * gs
                    if (abs(fx0 - bx1) < 0.25 or abs(fx1 - bx0) < 0.25) and (by0 - 0.5 <= fyc <= by1 + 0.5):
                        splits.append(fyc)
                # Ensure at least 3 stations on riser pads / buses
                if len(splits) <= 2:
                    splits.append(0.5 * (by0_e + by1_e))
                splits = sorted(set(round(v, 4) for v in splits))
                # Merge stations closer than 0.25 um
                clean_sp = [splits[0]]
                for v in splits[1:]:
                    if v - clean_sp[-1] >= 0.25:
                        clean_sp.append(v)
                if clean_sp[-1] < splits[-1] - 0.05:
                    clean_sp[-1] = splits[-1]

                nids = [add_node(xc_m, yv * 1e-6, z_mid) for yv in clean_sp]
                rec_pts = [(xc_m, yv * 1e-6, nid) for yv, nid in zip(clean_sp, nids)]
                layer_nodes[mname].extend(rec_pts)
                bus_edge_nodes.append((b, rec_pts))

                # Filaments & panels along vertical bus segments
                for k in range(len(nids) - 1):
                    y0_m, y1_m = clean_sp[k] * 1e-6, clean_sp[k + 1] * 1e-6
                    sl = abs(y1_m - y0_m)
                    if sl < 1e-10:
                        continue
                    yc_m = 0.5 * (y0_m + y1_m)
                    u_v = np.array([0.0, 1.0, 0.0])
                    v_v = np.array([-1.0, 0.0, 0.0])
                    r_fil = sl / (b_sig * b_w * thick)
                    filaments.append(ArbFilament(
                        n0=nids[k], n1=nids[k + 1],
                        p0=np.array([xc_m, y0_m, z_mid]), p1=np.array([xc_m, y1_m, z_mid]),
                        u_vec=u_v, v_vec=v_v, length=sl, width=b_w, thickness=thick,
                        resistance=r_fil, sigma=b_sig, is_via=False, is_tb_surf=True, is_side_surf=True,
                    ))
                    # Attach 3D surface panels (bottom, top, outer & inner sidewalls) to nearest endpoint (split half-half)
                    for sub_i, nid_use in ((0, nids[k]), (1, nids[k + 1])):
                        ys_c = y0_m + (0.25 if sub_i == 0 else 0.75) * sl
                        dl = 0.5 * sl
                        nb_l = 2 if n_lanes_pan >= 2 else 1
                        b_fr = np.array([0.5, 0.5]) if nb_l == 2 else np.array([1.0])
                        b_ed = np.concatenate([[0.0], np.cumsum(b_fr)]) - 0.5
                        b_ct = 0.5 * (b_ed[:-1] + b_ed[1:])
                        for jb in range(nb_l):
                            dw_b = float(b_fr[jb]) * b_w
                            xk_b = xc_m + float(b_ct[jb]) * b_w
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xk_b, ys_c, z_bot]), u_v, v_v, dl, dw_b, dl * dw_b, z_bot, False))
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xk_b, ys_c, z_top]), u_v, v_v, dl, dw_b, dl * dw_b, z_top, False))
                        # Left & Right vertical sidewalls
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xc_m - 0.5 * b_w, ys_c, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xc_m + 0.5 * b_w, ys_c, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                # Exposed bottom & top end-caps of bus bar
                for end_y, nid_e in ((clean_sp[0] * 1e-6, nids[0]), (clean_sp[-1] * 1e-6, nids[-1])):
                    panels.append(SurfacePanel(len(panels), nid_e, np.array([xc_m, end_y, z_mid]), np.array([1.0, 0.0, 0.0]), uz, b_w, thick, b_w * thick, z_mid, True))
            else:
                # Horizontal bus bar / pad
                yc_m = 0.5 * (by0_e + by1_e) * 1e-6
                splits = [bx0_e, bx1_e]
                for f in fingers:
                    fy0, fy1 = f.y0 * gs, f.y1 * gs
                    fxc = 0.5 * (f.x0 + f.x1) * gs
                    if (abs(fy0 - by1) < 0.25 or abs(fy1 - by0) < 0.25) and (bx0 - 0.5 <= fxc <= bx1 + 0.5):
                        splits.append(fxc)
                if len(splits) <= 2:
                    splits.append(0.5 * (bx0_e + bx1_e))
                splits = sorted(set(round(v, 4) for v in splits))
                clean_sp = [splits[0]]
                for v in splits[1:]:
                    if v - clean_sp[-1] >= 0.25:
                        clean_sp.append(v)
                if clean_sp[-1] < splits[-1] - 0.05:
                    clean_sp[-1] = splits[-1]

                nids = [add_node(xv * 1e-6, yc_m, z_mid) for xv in clean_sp]
                rec_pts = [(xv * 1e-6, yc_m, nid) for xv, nid in zip(clean_sp, nids)]
                layer_nodes[mname].extend(rec_pts)
                bus_edge_nodes.append((b, rec_pts))

                for k in range(len(nids) - 1):
                    x0_m, x1_m = clean_sp[k] * 1e-6, clean_sp[k + 1] * 1e-6
                    sl = abs(x1_m - x0_m)
                    if sl < 1e-10:
                        continue
                    u_v = np.array([1.0, 0.0, 0.0])
                    v_v = np.array([0.0, 1.0, 0.0])
                    r_fil = sl / (b_sig * b_w * thick)
                    filaments.append(ArbFilament(
                        n0=nids[k], n1=nids[k + 1],
                        p0=np.array([x0_m, yc_m, z_mid]), p1=np.array([x1_m, yc_m, z_mid]),
                        u_vec=u_v, v_vec=v_v, length=sl, width=b_w, thickness=thick,
                        resistance=r_fil, sigma=b_sig, is_via=False, is_tb_surf=True, is_side_surf=True,
                    ))
                    for sub_i, nid_use in ((0, nids[k]), (1, nids[k + 1])):
                        xs_c = x0_m + (0.25 if sub_i == 0 else 0.75) * sl
                        dl = 0.5 * sl
                        nb_l = 2 if n_lanes_pan >= 2 else 1
                        b_fr = np.array([0.5, 0.5]) if nb_l == 2 else np.array([1.0])
                        b_ed = np.concatenate([[0.0], np.cumsum(b_fr)]) - 0.5
                        b_ct = 0.5 * (b_ed[:-1] + b_ed[1:])
                        for jb in range(nb_l):
                            dw_b = float(b_fr[jb]) * b_w
                            yk_b = yc_m + float(b_ct[jb]) * b_w
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yk_b, z_bot]), u_v, v_v, dl, dw_b, dl * dw_b, z_bot, False))
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yk_b, z_top]), u_v, v_v, dl, dw_b, dl * dw_b, z_top, False))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yc_m - 0.5 * b_w, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yc_m + 0.5 * b_w, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                for end_x, nid_e in ((clean_sp[0] * 1e-6, nids[0]), (clean_sp[-1] * 1e-6, nids[-1])):
                    panels.append(SurfacePanel(len(panels), nid_e, np.array([end_x, yc_m, z_mid]), np.array([0.0, 1.0, 0.0]), uz, b_w, thick, b_w * thick, z_mid, True))

        # 1b. Mesh each interdigitated finger (zero overlap with bus bar; connects via short edge bridge to bus node!)
        for f in fingers:
            dx_um = (f.x1 - f.x0) * gs
            dy_um = (f.y1 - f.y0) * gs
            horiz = dx_um >= dy_um
            w_f_um = dy_um if horiz else dx_um
            f_bias = pp.eval_conductor_bias_um(mname, w_f_um, finger_sp)
            f_sig = pp.eval_conductor_sigma(mname, w_f_um, finger_sp)
            w_eff = max(0.05, w_f_um + 2.0 * f_bias) * 1e-6

            if horiz:
                fx0, fx1 = f.x0 * gs, f.x1 * gs
                fyc_m = 0.5 * (f.y0 + f.y1) * gs * 1e-6
                # Determine which end touches a bus bar and which end is the open tip!
                touch_left, touch_right = None, None
                for b, rec_pts in bus_edge_nodes:
                    bx0, bx1 = b.x0 * gs, b.x1 * gs
                    if abs(fx0 - bx1) < 0.25:
                        touch_left = min(rec_pts, key=lambda t: abs(t[1] - fyc_m))[2]
                    elif abs(fx1 - bx0) < 0.25:
                        touch_right = min(rec_pts, key=lambda t: abs(t[1] - fyc_m))[2]
                # Grow open end outward by +f_bias; trim attached end by +b_bias_adj so zero overlap with grown bus edge!
                b_bus_adj = pp.eval_conductor_bias_um(mname, 1.5 * gs, max(finger_sp, 1.0))
                x_start = (fx0 + max(b_bus_adj, 0.0)) if touch_left is not None else (fx0 - f_bias)
                x_end = (fx1 - max(b_bus_adj, 0.0)) if touch_right is not None else (fx1 + f_bias)
                xs_m = np.linspace(x_start * 1e-6, x_end * 1e-6, n_seg_finger + 1)
                fnids = [add_node(xv, fyc_m, z_mid) for xv in xs_m]
                # Connect touching end to bus centerline node via low-R bridge filament!
                if touch_left is not None:
                    p_bus = nodes_xyz[touch_left]
                    p_edge = nodes_xyz[fnids[0]]
                    dp = p_edge - p_bus
                    sl = float(np.linalg.norm(dp))
                    u_br = dp / max(sl, 1e-12)
                    v_br = np.array([-u_br[1], u_br[0], 0.0])
                    r_br = 0.5 * sl / (f_sig * w_eff * thick)
                    filaments.append(ArbFilament(touch_left, fnids[0], p_bus, p_edge, u_br, v_br, max(sl, 1e-9), w_eff, thick, r_br, f_sig, False, False, False))
                if touch_right is not None:
                    p_bus = nodes_xyz[touch_right]
                    p_edge = nodes_xyz[fnids[-1]]
                    dp = p_bus - p_edge
                    sl = float(np.linalg.norm(dp))
                    u_br = dp / max(sl, 1e-12)
                    v_br = np.array([-u_br[1], u_br[0], 0.0])
                    r_br = 0.5 * sl / (f_sig * w_eff * thick)
                    filaments.append(ArbFilament(fnids[-1], touch_right, p_edge, p_bus, u_br, v_br, max(sl, 1e-9), w_eff, thick, r_br, f_sig, False, False, False))

                u_v = np.array([1.0, 0.0, 0.0])
                v_v = np.array([0.0, 1.0, 0.0])
                for k in range(n_seg_finger):
                    x0_m, x1_m = xs_m[k], xs_m[k + 1]
                    sl = abs(x1_m - x0_m)
                    r_fil = sl / (f_sig * w_eff * thick)
                    filaments.append(ArbFilament(
                        fnids[k], fnids[k + 1],
                        np.array([x0_m, fyc_m, z_mid]), np.array([x1_m, fyc_m, z_mid]),
                        u_v, v_v, sl, w_eff, thick, r_fil, f_sig, False, True, True,
                    ))
                    for sub_i, nid_use in ((0, fnids[k]), (1, fnids[k + 1])):
                        xs_c = x0_m + (0.25 if sub_i == 0 else 0.75) * sl
                        dl = 0.5 * sl
                        l_fr = np.array([1.0]) if n_lanes_pan == 1 else (np.array([0.5, 0.5]) if n_lanes_pan == 2 else np.array([0.18, 0.64, 0.18]))
                        l_ed = np.concatenate([[0.0], np.cumsum(l_fr)]) - 0.5
                        l_ct = 0.5 * (l_ed[:-1] + l_ed[1:])
                        for jl in range(len(l_fr)):
                            dw_f = float(l_fr[jl]) * w_eff
                            yk_f = fyc_m + float(l_ct[jl]) * w_eff
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yk_f, z_bot]), u_v, v_v, dl, dw_f, dl * dw_f, z_bot, False))
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, yk_f, z_top]), u_v, v_v, dl, dw_f, dl * dw_f, z_top, False))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, fyc_m - 0.5 * w_eff, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([xs_c, fyc_m + 0.5 * w_eff, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                # Exposed end-cap on open finger tip!
                if touch_left is None:
                    panels.append(SurfacePanel(len(panels), fnids[0], np.array([xs_m[0], fyc_m, z_mid]), v_v, uz, w_eff, thick, w_eff * thick, z_mid, True))
                if touch_right is None:
                    panels.append(SurfacePanel(len(panels), fnids[-1], np.array([xs_m[-1], fyc_m, z_mid]), v_v, uz, w_eff, thick, w_eff * thick, z_mid, True))
            else:
                # Vertical finger (analogous for rotated canonical orientations!)
                fy0, fy1 = f.y0 * gs, f.y1 * gs
                fxc_m = 0.5 * (f.x0 + f.x1) * gs * 1e-6
                touch_bot, touch_top = None, None
                for b, rec_pts in bus_edge_nodes:
                    by0, by1 = b.y0 * gs, b.y1 * gs
                    if abs(fy0 - by1) < 0.25:
                        touch_bot = min(rec_pts, key=lambda t: abs(t[0] - fxc_m))[2]
                    elif abs(fy1 - by0) < 0.25:
                        touch_top = min(rec_pts, key=lambda t: abs(t[0] - fxc_m))[2]
                b_bus_adj = pp.eval_conductor_bias_um(mname, 1.5 * gs, max(finger_sp, 1.0))
                y_start = (fy0 + max(b_bus_adj, 0.0)) if touch_bot is not None else (fy0 - f_bias)
                y_end = (fy1 - max(b_bus_adj, 0.0)) if touch_top is not None else (fy1 + f_bias)
                ys_m = np.linspace(y_start * 1e-6, y_end * 1e-6, n_seg_finger + 1)
                fnids = [add_node(fxc_m, yv, z_mid) for yv in ys_m]
                if touch_bot is not None:
                    p_bus, p_edge = nodes_xyz[touch_bot], nodes_xyz[fnids[0]]
                    dp = p_edge - p_bus; sl = float(np.linalg.norm(dp))
                    u_br = dp / max(sl, 1e-12); v_br = np.array([-u_br[1], u_br[0], 0.0])
                    filaments.append(ArbFilament(touch_bot, fnids[0], p_bus, p_edge, u_br, v_br, max(sl, 1e-9), w_eff, thick, 0.5 * sl / (f_sig * w_eff * thick), f_sig, False, False, False))
                if touch_top is not None:
                    p_bus, p_edge = nodes_xyz[touch_top], nodes_xyz[fnids[-1]]
                    dp = p_bus - p_edge; sl = float(np.linalg.norm(dp))
                    u_br = dp / max(sl, 1e-12); v_br = np.array([-u_br[1], u_br[0], 0.0])
                    filaments.append(ArbFilament(fnids[-1], touch_top, p_edge, p_bus, u_br, v_br, max(sl, 1e-9), w_eff, thick, 0.5 * sl / (f_sig * w_eff * thick), f_sig, False, False, False))

                u_v = np.array([0.0, 1.0, 0.0])
                v_v = np.array([-1.0, 0.0, 0.0])
                for k in range(n_seg_finger):
                    y0_m, y1_m = ys_m[k], ys_m[k + 1]
                    sl = abs(y1_m - y0_m)
                    r_fil = sl / (f_sig * w_eff * thick)
                    filaments.append(ArbFilament(
                        fnids[k], fnids[k + 1],
                        np.array([fxc_m, y0_m, z_mid]), np.array([fxc_m, y1_m, z_mid]),
                        u_v, v_v, sl, w_eff, thick, r_fil, f_sig, False, True, True,
                    ))
                    for sub_i, nid_use in ((0, fnids[k]), (1, fnids[k + 1])):
                        ys_c = y0_m + (0.25 if sub_i == 0 else 0.75) * sl
                        dl = 0.5 * sl
                        l_fr = np.array([1.0]) if n_lanes_pan == 1 else (np.array([0.5, 0.5]) if n_lanes_pan == 2 else np.array([0.18, 0.64, 0.18]))
                        l_ed = np.concatenate([[0.0], np.cumsum(l_fr)]) - 0.5
                        l_ct = 0.5 * (l_ed[:-1] + l_ed[1:])
                        for jl in range(len(l_fr)):
                            dw_f = float(l_fr[jl]) * w_eff
                            xk_f = fxc_m + float(l_ct[jl]) * w_eff
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xk_f, ys_c, z_bot]), u_v, v_v, dl, dw_f, dl * dw_f, z_bot, False))
                            panels.append(SurfacePanel(len(panels), nid_use, np.array([xk_f, ys_c, z_top]), u_v, v_v, dl, dw_f, dl * dw_f, z_top, False))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([fxc_m - 0.5 * w_eff, ys_c, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([fxc_m + 0.5 * w_eff, ys_c, z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                if touch_bot is None:
                    panels.append(SurfacePanel(len(panels), fnids[0], np.array([fxc_m, ys_m[0], z_mid]), v_v, uz, w_eff, thick, w_eff * thick, z_mid, True))
                if touch_top is None:
                    panels.append(SurfacePanel(len(panels), fnids[-1], np.array([fxc_m, ys_m[-1], z_mid]), v_v, uz, w_eff, thick, w_eff * thick, z_mid, True))

    # 2. Connect vertical vias (via3..via7) using exact V6 braced via conductivity / area table!
    for vname, vrects in sorted(via_rects.items()):
        vinfo = layers_info.get(vname)
        if vinfo is None:
            continue
        fl, tl = vinfo["from_layer"], vinfo["to_layer"]
        if fl not in layer_nodes or tl not in layer_nodes or not layer_nodes[fl] or not layer_nodes[tl]:
            continue
        v_h = float(vinfo["thickness_um"]) * 1e-6
        z_bot_v = (layers_info[fl]["z_bot_um"] + layers_info[fl]["thickness_um"]) * 1e-6
        z_top_v = layers_info[tl]["z_bot_um"] * 1e-6
        dz_v_arch = max(abs(z_top_v - z_bot_v), max(v_h, 0.05e-6))

        for vr in vrects:
            vx_m = 0.5 * (vr.x0 + vr.x1) * gs * 1e-6
            vy_m = 0.5 * (vr.y0 + vr.y1) * gs * 1e-6
            vw = (vr.x1 - vr.x0) * gs * 1e-6
            vh = (vr.y1 - vr.y0) * gs * 1e-6
            v_area = vw * vh
            v_area_um2 = v_area * 1e12

            nb = min(layer_nodes[fl], key=lambda t: (t[0] - vx_m) ** 2 + (t[1] - vy_m) ** 2)[2]
            nt = min(layer_nodes[tl], key=lambda t: (t[0] - vx_m) ** 2 + (t[1] - vy_m) ** 2)[2]

            # P0-8 & P0-9: Unified authoritative via resistance rule using exact merged raw via count
            k_via = max(1, int(getattr(vr, "via_count", 1)))
            raw_a = float(getattr(vr, "raw_via_area_um2", 0.0)) * (gs * gs)
            eff_a = (raw_a * k_via) if raw_a > 0.0 else v_area_um2
            raw_alist = ([raw_a] * k_via) if (k_via > 1 and raw_a > 0.0) else None
            r_v, v_sig_eff = compute_via_resistance_ohm(
                vinfo, eff_a, dz_v_arch, k_merged=k_via, raw_areas_um2=raw_alist, rel_tol=0.15,
            )

            filaments.append(ArbFilament(
                n0=nb, n1=nt,
                p0=np.array([vx_m, vy_m, z_bot_v]),
                p1=np.array([vx_m, vy_m, z_top_v]),
                u_vec=uz, v_vec=np.array([1.0, 0.0, 0.0]),
                length=dz_v_arch, width=vw, thickness=vh,
                resistance=r_v, sigma=v_sig_eff,
                is_via=True, is_tb_surf=False, is_side_surf=False,
            ))

    # 3. Identify the 2 terminal port nodes on the highest populated metal layer (PDK-agnostic, P1-27!)
    populated_layers = [ln for ln, nlist in layer_nodes.items() if nlist and ln in layers_info]
    if not populated_layers:
        raise ValueError(f"MOM archetype {arch.arch_id} produced zero metal nodes.")
    port_layer = max(
        populated_layers,
        key=lambda ln: float(layers_info[ln]["z_bot_um"]) + 0.5 * float(layers_info[ln]["thickness_um"]),
    )
    tp_m = (arch.tap_pos_local[0] * gs * 1e-6, arch.tap_pos_local[1] * gs * 1e-6)
    tn_m = (arch.tap_neg_local[0] * gs * 1e-6, arch.tap_neg_local[1] * gs * 1e-6)
    nid_vdd = min(layer_nodes[port_layer], key=lambda t: (t[0] - tp_m[0]) ** 2 + (t[1] - tp_m[1]) ** 2)[2]
    nid_vss = min(layer_nodes[port_layer], key=lambda t: (t[0] - tn_m[0]) ** 2 + (t[1] - tn_m[1]) ** 2)[2]

    # BFS connected components to label internal VDD vs VSS net polarity (0-overhead sanity check: MUST be 2 disjoint nets!)
    nn = len(nodes_xyz)
    adj: List[List[int]] = [[] for _ in range(nn)]
    for fl in filaments:
        adj[fl.n0].append(fl.n1)
        adj[fl.n1].append(fl.n0)

    def bfs(start: int) -> np.ndarray:
        vis = np.zeros(nn, dtype=bool)
        stk = [start]
        vis[start] = True
        while stk:
            u = stk.pop()
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    stk.append(v)
        return vis

    vdd_mask = bfs(nid_vdd)
    vss_mask = bfs(nid_vss)
    assert not vdd_mask[nid_vss], f"SHORT DETECTED between VDD and VSS inside {arch.arch_id}!"

    return UnitCellMesh(
        arch_id=arch.arch_id,
        nodes_xyz=np.array(nodes_xyz, dtype=np.float64),
        filaments=filaments,
        panels=panels,
        port_nodes={"VDD": nid_vdd, "VSS": nid_vss},
        vdd_node_mask=vdd_mask,
        vss_node_mask=vss_mask,
        geom_scale=gs,
    )



def build_rf_mom_unit_mesh(
    arch: DiscoveredArchetype,
    pp,
    n_seg_finger: int = 2,
    n_lanes_pan: int = 1,
    max_finger_seg_um: Optional[float] = None,
) -> UnitCellMesh:
    """
    P1-5: Universal 3D Orthogonal Cross-Woven RF-MOM Unit-Cell Mesher.
    Handles arbitrary M1-M9 / M3-M7 / M5-M7 cross-woven (`crtmom`) and parallel-comb
    fine-pitch (0.10-0.20 um) RF MOM capacitors with:
      - Automatic exact 3D DC 2-net decomposition (Net A / Net B, zero shorts)
      - Both horizontal AND vertical fine fingers stitched at exact T-junction nodes
      - Distributed multi-filament via bars for merged via stripes
      - Exact .proc dynamic etch bias & conductivity
      - Zero-overlap top/bottom/sidewall panels (compact ~2k-8k panels vs 28k-200k conformal!)
    """
    from collections import defaultdict
    gs = float(getattr(pp, "geom_scale", 1.0))
    stackup = parsed_process_to_stackup_dict(pp)
    layers_info = stackup["layers"]

    # 1. Separate metal-like rects (excluding diff/poly) and via rects,
    #    and enforce 100% DISJOINT non-overlapping metal rectangles per layer (prevents singular P0!)
    from .discovery import _poly_to_rects as _disc_poly_to_rects
    raw_mrects_in: Dict[str, List[gdstk.Polygon]] = defaultdict(list)
    raw_vrects: List[RectPoly] = []
    gds_name_map_loc: Dict[Tuple[int, int], str] = {}
    for r in arch.rects:
        c = pp.conductors.get(r.layer_name)
        if c is not None and getattr(c, "is_metal_like", True):
            ldt = (int(c.gds_layer), int(c.gds_datatype))
            gds_name_map_loc[ldt] = r.layer_name
            if (r.x1 - r.x0) > 1e-4 and (r.y1 - r.y0) > 1e-4:
                raw_mrects_in[r.layer_name].append(
                    gdstk.rectangle((r.x0, r.y0), (r.x1, r.y1), layer=ldt[0], datatype=ldt[1])
                )
        elif r.layer_name in pp.vias:
            raw_vrects.append(r)

    raw_mrects: List[RectPoly] = []
    for mname_d, plist_d in sorted(raw_mrects_in.items()):
        c_d = pp.conductors[mname_d]
        ldt_d = (int(c_d.gds_layer), int(c_d.gds_datatype))
        merged_d = gdstk.boolean(plist_d, [], "or", precision=1e-4, layer=ldt_d[0], datatype=ldt_d[1])
        for mp_d in merged_d:
            raw_mrects.extend(_disc_poly_to_rects(mp_d, gds_name_map_loc))

    if not raw_mrects:
        raise ValueError(f"RF MOM archetype {arch.arch_id} has no metal rectangles!")

    # Resolve shared-GDS via layer names (e.g. via7ctm -> connect metal7 and metal8 if both exist)
    present_metals = {r.layer_name for r in raw_mrects}

    def _resolve_via_pair(vname: str) -> Optional[Tuple[str, str, ParsedVia]]:
        vs = pp.vias.get(vname)
        if vs is None:
            return None
        if vs.from_layer in present_metals and vs.to_layer in present_metals:
            return (vs.from_layer, vs.to_layer, vs)
        # Fallback: find another via sharing the same GDS (layer, datatype) whose metals are both present
        for vv in pp.vias.values():
            if (vv.gds_layer, vv.gds_datatype) == (vs.gds_layer, vs.gds_datatype):
                if vv.from_layer in present_metals and vv.to_layer in present_metals:
                    return (vv.from_layer, vv.to_layer, vv)
        return None

    # 2. Exact 3D DC connectivity Union-Find across metal rects & vias -> pick 2 main capacitor plates!
    n_m = len(raw_mrects)
    par = list(range(n_m))

    def _uf_find(a: int) -> int:
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def _uf_union(a: int, b: int) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra != rb:
            par[ra] = rb

    by_lay_idx: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(raw_mrects):
        by_lay_idx[r.layer_name].append(i)

    tol = 0.02
    same_layer_edges: List[Tuple[int, int]] = []
    for ln, idxs in by_lay_idx.items():
        for ak in range(len(idxs)):
            i = idxs[ak]
            ri = raw_mrects[i]
            for bk in range(ak + 1, len(idxs)):
                j = idxs[bk]
                rj = raw_mrects[j]
                if not (ri.x1 + tol < rj.x0 or rj.x1 + tol < ri.x0 or ri.y1 + tol < rj.y0 or rj.y1 + tol < ri.y0):
                    _uf_union(i, j)
                    same_layer_edges.append((i, j))

    resolved_vias: List[Tuple[RectPoly, str, str, ParsedVia]] = []
    for vr in raw_vrects:
        vp = _resolve_via_pair(vr.layer_name)
        if vp is None:
            continue
        fl, tl, vs = vp
        hits_f = [
            i for i in by_lay_idx.get(fl, [])
            if not (raw_mrects[i].x1 + tol < vr.x0 or vr.x1 + tol < raw_mrects[i].x0 or
                    raw_mrects[i].y1 + tol < vr.y0 or vr.y1 + tol < raw_mrects[i].y0)
        ]
        hits_t = [
            i for i in by_lay_idx.get(tl, [])
            if not (raw_mrects[i].x1 + tol < vr.x0 or vr.x1 + tol < raw_mrects[i].x0 or
                    raw_mrects[i].y1 + tol < vr.y0 or vr.y1 + tol < raw_mrects[i].y0)
        ]
        if hits_f and hits_t:
            resolved_vias.append((vr, fl, tl, vs))
            for hf in hits_f:
                for ht in hits_t:
                    _uf_union(hf, ht)

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_m):
        comps[_uf_find(i)].append(i)
    comp_list = sorted(comps.values(), key=lambda c: len(c), reverse=True)
    if len(comp_list) < 2:
        raise ValueError(f"RF MOM {arch.arch_id} collapsed into {len(comp_list)} DC net(s) — expected 2!")

    net_of_rect: Dict[int, int] = {}
    for idx in comp_list[0]:
        net_of_rect[idx] = 0
    for idx in comp_list[1]:
        net_of_rect[idx] = 1
    active_rect_set = set(net_of_rect.keys())

    # 3. Mesh each active metal rectangle along its longer axis, recording station nodes per rect
    nodes_xyz: List[np.ndarray] = []
    node_net: List[int] = []
    filaments: List[ArbFilament] = []
    panels: List[SurfacePanel] = []
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def add_node(x_m: float, y_m: float, z_m: float, nid_net: int) -> int:
        nid = len(nodes_xyz)
        nodes_xyz.append(np.array([x_m, y_m, z_m], dtype=np.float64))
        node_net.append(nid_net)
        return nid

    # Build adjacency of same-layer touching rects for exact T-junction splits
    touch_adj: Dict[int, List[int]] = defaultdict(list)
    for i, j in same_layer_edges:
        if i in active_rect_set and j in active_rect_set and net_of_rect[i] == net_of_rect[j]:
            touch_adj[i].append(j)
            touch_adj[j].append(i)

    # rect_idx -> list of (x_m, y_m, nid)
    rect_nodes: Dict[int, List[Tuple[float, float, int]]] = {}
    # P0-15: rect_idx -> (w_eff_m, thick_m, sigma_S_m) for physically accurate same-layer junctions
    rect_geom: Dict[int, Tuple[float, float, float]] = {}
    # (layer_name, net_id) -> list of (x_m, y_m, nid)
    layer_net_nodes: Dict[Tuple[str, int], List[Tuple[float, float, int]]] = defaultdict(list)
    layer_net_bus_nodes: Dict[Tuple[str, int], List[Tuple[float, float, int]]] = defaultdict(list)

    for mname, idxs in sorted(by_lay_idx.items()):
        active_idxs = [i for i in idxs if i in active_rect_set]
        if not active_idxs:
            continue
        cond = pp.conductors[mname]
        z_bot = cond.z_bot_um * 1e-6
        thick = cond.thickness_um * 1e-6
        z_top = z_bot + thick
        z_mid = z_bot + 0.5 * thick

        # Estimate fine finger spacing on this layer for accurate .proc etch bias & Rsh
        finger_sp = 0.20 * gs
        fine_rects = [raw_mrects[i] for i in active_idxs if min(raw_mrects[i].x1 - raw_mrects[i].x0, raw_mrects[i].y1 - raw_mrects[i].y0) <= 0.4]
        if len(fine_rects) >= 4:
            hf = (fine_rects[0].x1 - fine_rects[0].x0) >= (fine_rects[0].y1 - fine_rects[0].y0)
            coords = sorted(0.5 * (r.y0 + r.y1) if hf else 0.5 * (r.x0 + r.x1) for r in fine_rects)
            w_nom = (fine_rects[0].y1 - fine_rects[0].y0) if hf else (fine_rects[0].x1 - fine_rects[0].x0)
            diffs = [coords[k + 1] - coords[k] for k in range(len(coords) - 1) if coords[k + 1] - coords[k] > 0.05]
            if diffs:
                finger_sp = max(0.05, (float(np.median(diffs)) - w_nom) * gs)

        for i in active_idxs:
            r = raw_mrects[i]
            net_id = net_of_rect[i]
            dx_um = (r.x1 - r.x0) * gs
            dy_um = (r.y1 - r.y0) * gs
            is_vert = dy_um > dx_um
            w_um = min(dx_um, dy_um)
            l_um = max(dx_um, dy_um)
            if l_um < 1e-4 or w_um < 1e-4:
                continue

            b_um = pp.eval_conductor_bias_um(mname, w_um, finger_sp if w_um <= 0.5 else max(finger_sp, 1.0))
            sig = pp.eval_conductor_sigma(mname, w_um, finger_sp if w_um <= 0.5 else max(finger_sp, 1.0))
            # Clamp bias expansion strictly below 35% of finger spacing so adjacent sidewalls never collide
            b_safe = min(b_um, 0.35 * finger_sp) if w_um <= 0.5 else b_um
            w_eff = max((w_um + 2.0 * b_safe), 0.3 * w_um) * 1e-6

            a0 = (r.y0 if is_vert else r.x0) * gs
            a1 = (r.y1 if is_vert else r.x1) * gs
            c_minor_m = 0.5 * ((r.x0 + r.x1) if is_vert else (r.y0 + r.y1)) * gs * 1e-6

            # Collect T-junction split coordinates from same-layer touching neighbors
            splits = [a0, a1]
            for nb in touch_adj.get(i, []):
                rn = raw_mrects[nb]
                na_c = 0.5 * ((rn.y0 + rn.y1) if is_vert else (rn.x0 + rn.x1)) * gs
                if a0 + 0.02 < na_c < a1 - 0.02:
                    splits.append(na_c)

            # Subdivide long spans (per-finger adaptive segmentation when max_finger_seg_um is set; pads/buses use ~4 um)
            if w_um <= 0.5:
                if max_finger_seg_um is not None and max_finger_seg_um > 0.0:
                    n_sub = max(int(n_seg_finger), int(math.ceil(l_um / float(max_finger_seg_um))))
                else:
                    n_sub = max(1, int(n_seg_finger))
            else:
                n_sub = max(2, int(math.ceil(l_um / 4.0)))
            for k in range(1, n_sub):
                splits.append(a0 + (a1 - a0) * (k / n_sub))

            splits = sorted(set(round(v, 4) for v in splits))
            # Merge overly close stations (< 0.12 um) except endpoints
            clean_sp = [splits[0]]
            for v in splits[1:-1]:
                if v - clean_sp[-1] >= 0.12 and splits[-1] - v >= 0.12:
                    clean_sp.append(v)
            if splits[-1] - clean_sp[-1] >= 1e-4:
                clean_sp.append(splits[-1])
            elif len(clean_sp) == 1:
                clean_sp.append(a1)

            if is_vert:
                u_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                v_v = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
                nids = [add_node(c_minor_m, sv * 1e-6, z_mid, net_id) for sv in clean_sp]
                rpts = [(c_minor_m, sv * 1e-6, nid) for sv, nid in zip(clean_sp, nids)]
            else:
                u_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                v_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                nids = [add_node(sv * 1e-6, c_minor_m, z_mid, net_id) for sv in clean_sp]
                rpts = [(sv * 1e-6, c_minor_m, nid) for sv, nid in zip(clean_sp, nids)]

            rect_nodes[i] = rpts
            rect_geom[i] = (w_eff, thick, sig)
            layer_net_nodes[(mname, net_id)].extend(rpts)
            if w_um > 0.35 or len(touch_adj.get(i, ())) >= 3:
                layer_net_bus_nodes[(mname, net_id)].extend(rpts)

            # Determine panel transverse lanes (1 for fine fingers, 2 for wide pads)
            nl_p = 1 if w_um <= 0.6 else max(1, min(2, int(n_lanes_pan)))
            l_fr = np.array([1.0]) if nl_p == 1 else np.array([0.5, 0.5])
            l_ed = np.concatenate([[0.0], np.cumsum(l_fr)]) - 0.5
            l_ct = 0.5 * (l_ed[:-1] + l_ed[1:])

            for k in range(len(nids) - 1):
                s0_m, s1_m = clean_sp[k] * 1e-6, clean_sp[k + 1] * 1e-6
                sl = abs(s1_m - s0_m)
                if sl < 1e-10:
                    continue
                p0_v = nodes_xyz[nids[k]].copy()
                p1_v = nodes_xyz[nids[k + 1]].copy()
                r_fil = sl / (sig * w_eff * thick)
                filaments.append(ArbFilament(
                    n0=nids[k], n1=nids[k + 1],
                    p0=p0_v, p1=p1_v,
                    u_vec=u_v, v_vec=v_v,
                    length=sl, width=w_eff, thickness=thick,
                    resistance=r_fil, sigma=sig,
                    is_via=False, is_tb_surf=True, is_side_surf=True,
                ))
                # Half-segment top/bottom/sidewall panels (zero overlap!)
                dl = 0.5 * sl
                for sub_i, nid_use in ((0, nids[k]), (1, nids[k + 1])):
                    sc_m = s0_m + (0.25 if sub_i == 0 else 0.75) * sl
                    base_xy = np.array([c_minor_m, sc_m]) if is_vert else np.array([sc_m, c_minor_m])
                    for jl in range(len(l_fr)):
                        dw_f = float(l_fr[jl]) * w_eff
                        off_m = float(l_ct[jl]) * w_eff
                        c_xy = base_xy + off_m * v_v[:2]
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0], c_xy[1], z_bot]), u_v, v_v, dl, dw_f, dl * dw_f, z_bot, False))
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0], c_xy[1], z_top]), u_v, v_v, dl, dw_f, dl * dw_f, z_top, False))
                    # 2 sidewall panels
                    for sgn in (-0.5, 0.5):
                        sw_xy = base_xy + (sgn * w_eff) * v_v[:2]
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([sw_xy[0], sw_xy[1], z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))

    # 4. Stitch same-layer touching rectangles (exact low-R T-junction connectors within same net)
    stitched_pairs: Set[Tuple[int, int]] = set()
    for i, j in same_layer_edges:
        if i not in rect_nodes or j not in rect_nodes or net_of_rect[i] != net_of_rect[j]:
            continue
        ri_pts = rect_nodes[i]
        rj_pts = rect_nodes[j]
        # Connect closest pair of nodes between the two touching rectangles
        best_d2 = 1e30
        best_pair = None
        for xi, yi, ni in ri_pts:
            for xj, yj, nj in rj_pts:
                d2 = (xi - xj) ** 2 + (yi - yj) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pair = (ni, nj)
        if best_pair is not None and best_pair[0] != best_pair[1]:
            key_p = (min(best_pair), max(best_pair))
            if key_p not in stitched_pairs:
                stitched_pairs.add(key_p)
                p0_v, p1_v = nodes_xyz[best_pair[0]], nodes_xyz[best_pair[1]]
                dvec = p1_v - p0_v
                dl_j = float(np.linalg.norm(dvec))
                u_j = (dvec / dl_j) if dl_j > 1e-10 else np.array([1.0, 0.0, 0.0])
                v_j = np.array([-u_j[1], u_j[0], 0.0])
                # P0-15: Use true physical layer thickness, overlap contact width, and conductivity
                # instead of a synthetic 0.15x0.20 um via filament that injects ~0.3-1.1 Ohm fake ESR!
                ri_r, rj_r = raw_mrects[i], raw_mrects[j]
                wi_m, ti_m, sig_i = rect_geom[i]
                wj_m, tj_m, sig_j = rect_geom[j]
                ov_x = max(0.0, min(ri_r.x1, rj_r.x1) - max(ri_r.x0, rj_r.x0)) * gs * 1e-6
                ov_y = max(0.0, min(ri_r.y1, rj_r.y1) - max(ri_r.y0, rj_r.y0)) * gs * 1e-6
                w_contact = max(ov_x, ov_y)
                w_j = max(min(max(w_contact, min(wi_m, wj_m)), max(wi_m, wj_m)), 0.05e-6)
                t_j = max(0.5 * (ti_m + tj_m), 0.05e-6)
                sig_j_eff = max(0.5 * (sig_i + sig_j), 1e5)
                r_j = max(dl_j / (sig_j_eff * w_j * t_j), 1e-5)
                filaments.append(ArbFilament(
                    n0=best_pair[0], n1=best_pair[1],
                    p0=p0_v.copy(), p1=p1_v.copy(),
                    u_vec=u_j, v_vec=v_j,
                    length=max(dl_j, 1e-9), width=w_j, thickness=t_j,
                    resistance=r_j, sigma=sig_j_eff,
                    is_via=False, is_tb_surf=True, is_side_surf=False,
                ))

    # 5. Connect distributed inter-layer via bars (strictly same-net nodes!)
    for vr, fl, tl, vs in resolved_vias:
        c_f = pp.conductors[fl]
        c_t = pp.conductors[tl]
        lo_l, hi_l = (fl, tl) if c_f.z_bot_um <= c_t.z_bot_um else (tl, fl)
        c_lo, c_hi = pp.conductors[lo_l], pp.conductors[hi_l]
        z_bot_v = (c_lo.z_bot_um + c_lo.thickness_um) * 1e-6
        z_top_v = c_hi.z_bot_um * 1e-6
        dz_v = max(abs(z_top_v - z_bot_v), max(vs.thickness_um * 1e-6, 0.05e-6))

        vx0_m, vy0_m = (vr.x0 - 0.15) * gs * 1e-6, (vr.y0 - 0.15) * gs * 1e-6
        vx1_m, vy1_m = (vr.x1 + 0.15) * gs * 1e-6, (vr.y1 + 0.15) * gs * 1e-6
        vw_m = max((vr.x1 - vr.x0) * gs * 1e-6, 0.1e-6)
        vh_m = max((vr.y1 - vr.y0) * gs * 1e-6, 0.1e-6)
        v_area = vw_m * vh_m
        v_area_um2 = v_area * 1e12
        # P0-8 & P0-9: Unified authoritative via resistance using exact raw via count from discovery (ZERO synthetic area/merge_dist^2 guessing!)
        k_via = max(1, int(getattr(vr, "via_count", 1)))
        raw_a = float(getattr(vr, "raw_via_area_um2", 0.0)) * (gs * gs)
        eff_a = (raw_a * k_via) if raw_a > 0.0 else v_area_um2
        raw_alist = ([raw_a] * k_via) if (k_via > 1 and raw_a > 0.0) else None
        r_v_tot, v_sig = compute_via_resistance_ohm(
            vs, eff_a, dz_v, k_merged=k_via, raw_areas_um2=raw_alist, rel_tol=0.15,
        )

        for nid_net in (0, 1):
            lo_n = [t for t in layer_net_nodes.get((lo_l, nid_net), []) if vx0_m <= t[0] <= vx1_m and vy0_m <= t[1] <= vy1_m]
            hi_n = [t for t in layer_net_nodes.get((hi_l, nid_net), []) if vx0_m <= t[0] <= vx1_m and vy0_m <= t[1] <= vy1_m]
            # Fallback to nodes on any overlapping same-net rectangle (handles wide M8/M9 pads whose centerline is >0.15 um from via!)
            if not lo_n:
                vcx_m, vcy_m = 0.5 * (vx0_m + vx1_m), 0.5 * (vy0_m + vy1_m)
                for ri_idx in by_lay_idx.get(lo_l, []):
                    if ri_idx in rect_nodes and net_of_rect.get(ri_idx) == nid_net:
                        rm = raw_mrects[ri_idx]
                        if not (rm.x1 + tol < vr.x0 or vr.x1 + tol < rm.x0 or rm.y1 + tol < vr.y0 or vr.y1 + tol < rm.y0):
                            lo_n.append(min(rect_nodes[ri_idx], key=lambda t: (t[0] - vcx_m) ** 2 + (t[1] - vcy_m) ** 2))
            if not hi_n:
                vcx_m, vcy_m = 0.5 * (vx0_m + vx1_m), 0.5 * (vy0_m + vy1_m)
                for ri_idx in by_lay_idx.get(hi_l, []):
                    if ri_idx in rect_nodes and net_of_rect.get(ri_idx) == nid_net:
                        rm = raw_mrects[ri_idx]
                        if not (rm.x1 + tol < vr.x0 or vr.x1 + tol < rm.x0 or rm.y1 + tol < vr.y0 or vr.y1 + tol < rm.y0):
                            hi_n.append(min(rect_nodes[ri_idx], key=lambda t: (t[0] - vcx_m) ** 2 + (t[1] - vcy_m) ** 2))
            if not lo_n or not hi_n:
                continue
            vpairs: List[Tuple[Tuple[float, float, int], Tuple[float, float, int]]] = []
            used_p: Set[Tuple[int, int]] = set()
            for a in lo_n:
                b = min(hi_n, key=lambda t: (t[0] - a[0]) ** 2 + (t[1] - a[1]) ** 2)
                if (a[2], b[2]) not in used_p:
                    used_p.add((a[2], b[2]))
                    vpairs.append((a, b))
            for b in hi_n:
                a = min(lo_n, key=lambda t: (t[0] - b[0]) ** 2 + (t[1] - b[1]) ** 2)
                if (a[2], b[2]) not in used_p:
                    used_p.add((a[2], b[2]))
                    vpairs.append((a, b))
            n_vp = max(len(vpairs), 1)
            w_sub = math.sqrt(v_area / n_vp)
            for a, b in vpairs:
                cx_m = 0.5 * (a[0] + b[0])
                cy_m = 0.5 * (a[1] + b[1])
                filaments.append(ArbFilament(
                    n0=a[2], n1=b[2],
                    p0=np.array([cx_m, cy_m, z_bot_v]),
                    p1=np.array([cx_m, cy_m, z_top_v]),
                    u_vec=uz, v_vec=np.array([1.0, 0.0, 0.0]),
                    length=dz_v, width=w_sub, thickness=w_sub,
                    resistance=r_v_tot * n_vp, sigma=v_sig,
                    is_via=True, is_tb_surf=False, is_side_surf=False,
                ))

    # 6. Pick the 2 terminal port nodes (highest metal layer in Net 0 & Net 1)
    metals_hi_to_lo = [
        c.name for c in sorted(
            [c for c in pp.conductors.values() if getattr(c, "is_metal_like", True)],
            key=lambda c: c.z_bot_um + 0.5 * c.thickness_um,
            reverse=True,
        )
    ]

    def _pick_port_node(nid_net: int) -> int:
        for m in metals_hi_to_lo:
            pts = layer_net_bus_nodes.get((m, nid_net), []) or layer_net_nodes.get((m, nid_net), [])
            if pts:
                cx = float(np.mean([t[0] for t in pts]))
                cy = float(np.mean([t[1] for t in pts]))
                return min(pts, key=lambda t: (t[0] - cx) ** 2 + (t[1] - cy) ** 2)[2]
        raise ValueError(f"No nodes found for net {nid_net} in {arch.arch_id}")

    nid_p0 = _pick_port_node(0)
    nid_p1 = _pick_port_node(1)

    # 7. Verify BFS connectivity and prune any isolated orphan nodes/panels (keeps Y_ii non-singular!)
    nn_raw = len(nodes_xyz)
    adj: List[List[int]] = [[] for _ in range(nn_raw)]
    for fl in filaments:
        adj[fl.n0].append(fl.n1)
        adj[fl.n1].append(fl.n0)

    def _bfs(start: int) -> np.ndarray:
        vis = np.zeros(nn_raw, dtype=bool)
        stk = [start]
        vis[start] = True
        while stk:
            u = stk.pop()
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    stk.append(v)
        return vis

    m0 = _bfs(nid_p0)
    m1 = _bfs(nid_p1)
    assert not m0[nid_p1], f"SHORT DETECTED between Net 0 and Net 1 in RF MOM {arch.arch_id}!"
    keep_mask = m0 | m1

    if not np.all(keep_mask):
        old_to_new = np.full(nn_raw, -1, dtype=np.int32)
        new_nodes = []
        for idx_o in range(nn_raw):
            if keep_mask[idx_o]:
                old_to_new[idx_o] = len(new_nodes)
                new_nodes.append(nodes_xyz[idx_o])
        new_fils = []
        for fl in filaments:
            n0_n, n1_n = int(old_to_new[fl.n0]), int(old_to_new[fl.n1])
            if n0_n >= 0 and n1_n >= 0:
                new_fils.append(ArbFilament(
                    n0_n, n1_n, fl.p0, fl.p1, fl.u_vec, fl.v_vec,
                    fl.length, fl.width, fl.thickness, fl.resistance, fl.sigma,
                    fl.is_via, fl.is_tb_surf, fl.is_side_surf,
                ))
        new_pans = []
        for pn in panels:
            nn_p = int(old_to_new[pn.node_idx])
            if nn_p >= 0:
                new_pans.append(SurfacePanel(
                    len(new_pans), nn_p, pn.center, pn.u_vec, pn.v_vec,
                    pn.len_u, pn.len_v, pn.area, pn.z_level, pn.is_vertical,
                ))
        nodes_xyz = new_nodes
        filaments = new_fils
        panels = new_pans
        nid_p0 = int(old_to_new[nid_p0])
        nid_p1 = int(old_to_new[nid_p1])
        m0 = m0[keep_mask]
        m1 = m1[keep_mask]

    return UnitCellMesh(
        arch_id=arch.arch_id,
        nodes_xyz=np.asarray(nodes_xyz, dtype=np.float64),
        filaments=filaments,
        panels=panels,
        port_nodes={"VDD": nid_p0, "VSS": nid_p1, "P1": nid_p0, "P2": nid_p1},
        vdd_node_mask=m0,
        vss_node_mask=m1,
        geom_scale=gs,
    )

# ============================================================================
# Part 3: Full-Chip Iter 2.5 Global Background PDN/RF Mesher (nf_diag = 0)
# ============================================================================
def _rot_matrix_3d(rot_deg: int, mirror_x: bool) -> np.ndarray:
    """3x3 orthogonal matrix mapping canonical archetype local (x, y, z) -> instance global (x, y, z)."""
    M = np.eye(3, dtype=np.float64)
    if mirror_x:
        M[0, 0] = -1.0
    th = math.radians(rot_deg)
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R @ M


def _split_rf_rects_at_corners(rects: List[RectPoly]) -> List[Tuple[float, float, float, float, str]]:
    """Decompose orthogonal abutting RF rectangles into explicit w x w corner squares and H/V arms."""
    h_idx = [i for i, r in enumerate(rects) if (r.x1 - r.x0) >= (r.y1 - r.y0)]
    v_idx = [i for i, r in enumerate(rects) if (r.x1 - r.x0) < (r.y1 - r.y0)]
    x_cuts = {i: [rects[i].x0, rects[i].x1] for i in h_idx}
    y_cuts = {i: [rects[i].y0, rects[i].y1] for i in v_idx}
    for ih in h_idx:
        rh = rects[ih]
        for iv in v_idx:
            rv = rects[iv]
            if rv.x1 >= rh.x0 - 0.15 and rv.x0 <= rh.x1 + 0.15 and rv.y1 >= rh.y0 - 0.15 and rv.y0 <= rh.y1 + 0.15:
                if rh.x0 + 0.15 < rv.x0 < rh.x1 - 0.15:
                    x_cuts[ih].append(rv.x0)
                if rh.x0 + 0.15 < rv.x1 < rh.x1 - 0.15:
                    x_cuts[ih].append(rv.x1)
                if rv.y0 + 0.15 < rh.y0 < rv.y1 - 0.15:
                    y_cuts[iv].append(rh.y0)
                if rv.y0 + 0.15 < rh.y1 < rv.y1 - 0.15:
                    y_cuts[iv].append(rh.y1)
    pieces: List[Tuple[float, float, float, float, str]] = []
    for ih in h_idx:
        rh = rects[ih]
        xs = sorted(set(round(v, 4) for v in x_cuts[ih]))
        for k in range(len(xs) - 1):
            if xs[k + 1] - xs[k] < 0.1:
                continue
            x0, x1, y0, y1 = xs[k], xs[k + 1], rh.y0, rh.y1
            pieces.append((x0, y0, x1, y1, "corner" if abs((x1 - x0) - (y1 - y0)) < 0.35 else "H"))
    for iv in v_idx:
        rv = rects[iv]
        ys = sorted(set(round(v, 4) for v in y_cuts[iv]))
        for k in range(len(ys) - 1):
            if ys[k + 1] - ys[k] < 0.1:
                continue
            x0, x1, y0, y1 = rv.x0, rv.x1, ys[k], ys[k + 1]
            pieces.append((x0, y0, x1, y1, "corner" if abs((x1 - x0) - (y1 - y0)) < 0.35 else "V"))
    return pieces


def build_global_background_mesh(
    disc: DiscoveryResult,
    pp,
    max_seg_pdn_um: float = 28.0,
    max_seg_rf_um: float = 12.0,
    n_lanes_rf: int = 3,
    nt_thick_rf: int = 4,
    nl_pan_rf: int = 2,
    n_lanes_pdn_m8: int = 2,
    nl_pan_pdn: int = 2,
    use_2d_rf_corners: bool = True,
    compact_pdn_panels: bool = False,
) -> Dict:
    """
    Build Iter 2.5 global background PEEC/MPIE mesh (strictly X/Y/Z Cartesian for GPU H-ACA!):
      - RF metal9 passives: 2D Cartesian Corner-Square (nl x nl) + independent longitudinal lanes + 2-lane panels.
      - RF metal8 underpasses: crossover-split 2x2 filaments + 2-lane panels.
      - Global M8/M9 PDN: 2-lane transverse filaments & panels (X/Y aligned!).
      - via8 stitches: clustered into exact parallel via8 Hub filaments per (metal8, metal9) junction!
    """
    gs = pp.geom_scale
    stack = parsed_process_to_stackup_dict(pp)
    layers_info = stack["layers"]

    # Identify RF port locations (non-PDN labels)
    rf_label_pts: List[Tuple[float, float]] = []
    for txt, lname, xy in disc.labels:
        if not txt.upper().startswith("PDN"):
            rf_label_pts.append(xy)

    # P1-27: Dynamically resolve top routing metal, underpass metal, and connecting via from .proc
    # (preserves exact metal8/metal9/via8 behavior while supporting arbitrary PDK layer naming!)
    metals_sorted = [
        c.name for c in sorted(
            (c for c in pp.conductors.values() if getattr(c, "is_metal_like", True)),
            key=lambda c: c.z_bot_um + 0.5 * c.thickness_um,
        )
    ]
    present_glob_m = {r.layer_name for r in disc.global_rects if r.layer_name in pp.conductors}
    present_sorted_m = [m for m in metals_sorted if m in present_glob_m]
    if "metal8" in pp.conductors and "metal9" in pp.conductors and ({"metal8", "metal9"} & present_glob_m):
        m_under, m_top = "metal8", "metal9"
    elif len(present_sorted_m) >= 2:
        m_under, m_top = present_sorted_m[-2], present_sorted_m[-1]
    elif len(metals_sorted) >= 2:
        m_under, m_top = metals_sorted[-2], metals_sorted[-1]
    elif metals_sorted:
        m_under = m_top = metals_sorted[-1]
    else:
        raise ValueError("build_global_background_mesh: no metal conductors found in ParsedProcess.")

    present_glob_v = {r.layer_name for r in disc.global_rects if r.layer_name in pp.vias}
    via_top: Optional[str] = None
    for vn, vs in pp.vias.items():
        if {vs.from_layer, vs.to_layer} == {m_under, m_top}:
            if vn in present_glob_v or via_top is None:
                via_top = vn
                if vn in present_glob_v:
                    break
    if via_top is None and "via8" in pp.vias:
        via_top = "via8"

    # Separate m_under, m_top, via_top rectangles; drop redundant tiny under-metal riser pads inside PDN stubs
    metal_rects: Dict[str, List[RectPoly]] = {m_under: [], m_top: []}
    via_rects: List[RectPoly] = []
    m8_raw = [r for r in disc.global_rects if r.layer_name == m_under]
    m9_raw = [r for r in disc.global_rects if r.layer_name == m_top] if m_top != m_under else []
    for r in disc.global_rects:
        if via_top is not None and r.layer_name == via_top:
            via_rects.append(r)

    m8_large = [r for r in m8_raw if max(r.x1 - r.x0, r.y1 - r.y0) > 4.0]
    for r in m8_raw:
        if max(r.x1 - r.x0, r.y1 - r.y0) <= 4.0:
            inside = any(
                (lr.x0 - 0.1 <= r.x0 and r.x1 <= lr.x1 + 0.1 and lr.y0 - 0.1 <= r.y0 and r.y1 <= lr.y1 + 0.1)
                for lr in m8_large
            )
            if inside:
                continue
        metal_rects[m_under].append(RectPoly(r.layer_name, r.x0, r.y0, r.x1, r.y1))
    if m_top != m_under:
        metal_rects[m_top] = [RectPoly(r.layer_name, r.x0, r.y0, r.x1, r.y1) for r in m9_raw]

    # Classify each m_under / m_top rect as RF vs PDN
    if disc.instances:
        pdn_x0 = min(it.center_um[0] for it in disc.instances) - 22.0
        pdn_x1 = max(it.center_um[0] for it in disc.instances) + 22.0
        pdn_y0 = min(it.center_um[1] for it in disc.instances) - 22.0
        pdn_y1 = max(it.center_um[1] for it in disc.instances) + 22.0
    else:
        pdn_x0 = pdn_x1 = pdn_y0 = pdn_y1 = 1e18

    def _is_rf_rect(r: RectPoly) -> bool:
        if not disc.instances:
            return True
        touches_rf_lbl = any(
            (r.x0 - 2.0 <= p[0] <= r.x1 + 2.0 and r.y0 - 2.0 <= p[1] <= r.y1 + 2.0)
            for p in rf_label_pts
        )
        rcx, rcy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
        in_pdn_box = (pdn_x0 <= rcx <= pdn_x1) and (pdn_y0 <= rcy <= pdn_y1)
        return touches_rf_lbl or (not in_pdn_box)

    m9_rf_rects = [r for r in metal_rects[m_top] if _is_rf_rect(r)] if m_top != m_under else []
    m9_pdn_rects = [r for r in metal_rects[m_top] if not _is_rf_rect(r)] if m_top != m_under else []
    m8_rf_rects = [r for r in metal_rects[m_under] if _is_rf_rect(r)]
    m8_pdn_rects = [r for r in metal_rects[m_under] if not _is_rf_rect(r)]

    # Node registry per layer
    nodes_xyz: List[np.ndarray] = []
    filaments: List[ArbFilament] = []
    panels: List[SurfacePanel] = []
    layer_node_list: Dict[str, List[Tuple[float, float, int]]] = {m_under: [], m_top: []}
    rf_fil_mask: List[bool] = []
    rf_pan_mask: List[bool] = []
    ux = np.array([1.0, 0.0, 0.0])
    uy = np.array([0.0, 1.0, 0.0])
    uz = np.array([0.0, 0.0, 1.0])

    def get_or_add_node(mname: str, x_m: float, y_m: float, z_m: float, merge_tol_m: float = 0.65e-6) -> int:
        best_d2 = merge_tol_m * merge_tol_m
        best_id = -1
        for nx, ny, nid in layer_node_list[mname]:
            d2 = (nx - x_m) ** 2 + (ny - y_m) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_id = nid
        if best_id >= 0:
            return best_id
        nid = len(nodes_xyz)
        nodes_xyz.append(np.array([x_m, y_m, z_m], dtype=float))
        layer_node_list[mname].append((x_m, y_m, nid))
        return nid

    # =========================================================================
    # PART 1: RF top metal with 2D Cartesian Corner-Square + Independent-Lane Mesh
    # =========================================================================
    c9 = pp.conductors[m_top]
    z9_bot, t9 = c9.z_bot_um * 1e-6, c9.thickness_um * 1e-6
    z9_top, z9_mid = z9_bot + t9, z9_bot + 0.5 * t9

    rf_port_nodes: Dict[str, int] = {}
    if use_2d_rf_corners and m9_rf_rects:
        # Pre-register RF top-metal port label nodes so all lanes tie cleanly to uniform-source port node!
        for txt, lname, xy in disc.labels:
            if lname == m_top and not txt.upper().startswith("PDN"):
                rf_port_nodes[txt] = get_or_add_node(m_top, xy[0] * gs * 1e-6, xy[1] * gs * 1e-6, z9_mid, merge_tol_m=0.05e-6)

        pieces = _split_rf_rects_at_corners(m9_rf_rects)
        nl = max(n_lanes_rf, 3)
        nt = max(nt_thick_rf, 4)
        l_fracs = _nonuniform_partition(nl, ratio=4.0)
        l_edges = np.concatenate([[0.0], np.cumsum(l_fracs)]) - 0.5
        l_ctrs = 0.5 * (l_edges[:-1] + l_edges[1:])
        t_fracs = _nonuniform_partition(nt, ratio=4.0)
        t_edges = z9_bot + np.concatenate([[0.0], np.cumsum(t_fracs)]) * t9
        t_ctrs = 0.5 * (t_edges[:-1] + t_edges[1:])

        def _has_nb(x0, y0, x1, y1, side):
            for px0, py0, px1, py1, _ in pieces:
                if abs(px0 - x0) < 1e-3 and abs(py0 - y0) < 1e-3 and abs(px1 - x1) < 1e-3 and abs(py1 - y1) < 1e-3:
                    continue
                if side == "L" and abs(px1 - x0) < 0.15 and py1 > y0 + 0.1 and py0 < y1 - 0.1:
                    return True
                if side == "R" and abs(px0 - x1) < 0.15 and py1 > y0 + 0.1 and py0 < y1 - 0.1:
                    return True
                if side == "B" and abs(py1 - y0) < 0.15 and px1 > x0 + 0.1 and px0 < x1 - 0.1:
                    return True
                if side == "T" and abs(py0 - y1) < 0.15 and px1 > x0 + 0.1 and px0 < x1 - 0.1:
                    return True
            return False

        # Group RF metal9 nodes separately with tight 0.08 um tolerance so lane nodes never merge sideways!
        rf_m9_nodes: List[Tuple[float, float, int]] = []
        for txt, nid in rf_port_nodes.items():
            rf_m9_nodes.append((nodes_xyz[nid][0], nodes_xyz[nid][1], nid))

        def get_rf_m9_node(x_m: float, y_m: float, tol_m: float = 0.08e-6) -> int:
            t2 = tol_m * tol_m
            for nx, ny, nid in rf_m9_nodes:
                if (nx - x_m) ** 2 + (ny - y_m) ** 2 < t2:
                    return nid
            nid = len(nodes_xyz)
            nodes_xyz.append(np.array([x_m, y_m, z9_mid], dtype=float))
            rf_m9_nodes.append((x_m, y_m, nid))
            layer_node_list[m_top].append((x_m, y_m, nid))
            return nid

        for x0, y0, x1, y1, kind in pieces:
            w_nom_um = min(x1 - x0, y1 - y0) * gs
            b9 = pp.eval_conductor_bias_um(m_top, w_nom_um, 3.0)
            sig9 = pp.eval_conductor_sigma(m_top, w_nom_um, 3.0)

            if kind == "corner":
                wm = max(0.2, (x1 - x0) * gs + 2.0 * b9) * 1e-6
                hm = max(0.2, (y1 - y0) * gs + 2.0 * b9) * 1e-6
                xc = 0.5 * (x0 + x1) * gs * 1e-6
                yc = 0.5 * (y0 + y1) * gs * 1e-6
                x0m, x1m = x0 * gs * 1e-6, x1 * gs * 1e-6
                y0m, y1m = y0 * gs * 1e-6, y1 * gs * 1e-6
                xsc, ysc = xc + l_ctrs * wm, yc + l_ctrs * hm
                dxs, dys = l_fracs * wm, l_fracs * hm
                gn = np.array([[get_rf_m9_node(xsc[ix], ysc[iy]) for iy in range(nl)] for ix in range(nl)])
                for ix in range(nl - 1):
                    sl = xsc[ix + 1] - xsc[ix]
                    for iy in range(nl):
                        dw = float(dys[iy])
                        for kt in range(nt):
                            dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                            filaments.append(ArbFilament(
                                int(gn[ix, iy]), int(gn[ix + 1, iy]),
                                np.array([xsc[ix], ysc[iy], zc]), np.array([xsc[ix + 1], ysc[iy], zc]),
                                ux, uy, sl, dw, dz, sl / (sig9 * dw * dz), sig9, False,
                                kt in (0, nt - 1), iy in (0, nl - 1),
                            ))
                            rf_fil_mask.append(True)
                for iy in range(nl - 1):
                    sl = ysc[iy + 1] - ysc[iy]
                    for ix in range(nl):
                        dw = float(dxs[ix])
                        for kt in range(nt):
                            dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                            filaments.append(ArbFilament(
                                int(gn[ix, iy]), int(gn[ix, iy + 1]),
                                np.array([xsc[ix], ysc[iy], zc]), np.array([xsc[ix], ysc[iy + 1], zc]),
                                uy, -ux, sl, dw, dz, sl / (sig9 * dw * dz), sig9, False,
                                kt in (0, nt - 1), ix in (0, nl - 1),
                            ))
                            rf_fil_mask.append(True)
                for side in ("L", "R", "B", "T"):
                    if not _has_nb(x0, y0, x1, y1, side):
                        continue
                    if side in ("L", "R"):
                        bx = x0m if side == "L" else x1m
                        ix_e = 0 if side == "L" else nl - 1
                        for iy in range(nl):
                            nb = get_rf_m9_node(bx, ysc[iy])
                            n_in = int(gn[ix_e, iy])
                            a_x, b_x = (bx, xsc[0]) if side == "L" else (xsc[nl - 1], bx)
                            n0, n1 = (nb, n_in) if side == "L" else (n_in, nb)
                            sl, dw = abs(b_x - a_x), float(dys[iy])
                            if sl < 1e-10:
                                continue
                            for kt in range(nt):
                                dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                                filaments.append(ArbFilament(
                                    n0, n1, np.array([a_x, ysc[iy], zc]), np.array([b_x, ysc[iy], zc]),
                                    ux, uy, sl, dw, dz, sl / (sig9 * dw * dz), sig9, False,
                                    kt in (0, nt - 1), iy in (0, nl - 1),
                                ))
                                rf_fil_mask.append(True)
                    else:
                        by = y0m if side == "B" else y1m
                        iy_e = 0 if side == "B" else nl - 1
                        for ix in range(nl):
                            nb = get_rf_m9_node(xsc[ix], by)
                            n_in = int(gn[ix, iy_e])
                            a_y, b_y = (by, ysc[0]) if side == "B" else (ysc[nl - 1], by)
                            n0, n1 = (nb, n_in) if side == "B" else (n_in, nb)
                            sl, dw = abs(b_y - a_y), float(dxs[ix])
                            if sl < 1e-10:
                                continue
                            for kt in range(nt):
                                dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                                filaments.append(ArbFilament(
                                    n0, n1, np.array([xsc[ix], a_y, zc]), np.array([xsc[ix], b_y, zc]),
                                    uy, -ux, sl, dw, dz, sl / (sig9 * dw * dz), sig9, False,
                                    kt in (0, nt - 1), ix in (0, nl - 1),
                                ))
                                rf_fil_mask.append(True)
                pf = np.full(nl_pan_rf, 1.0 / nl_pan_rf)
                pe = np.concatenate([[0.0], np.cumsum(pf)]) - 0.5
                pc = 0.5 * (pe[:-1] + pe[1:])
                for ip in range(nl_pan_rf):
                    for jp in range(nl_pan_rf):
                        pxp, pyp = xc + pc[ip] * wm, yc + pc[jp] * hm
                        nidp = int(gn[int(np.argmin(np.abs(xsc - pxp))), int(np.argmin(np.abs(ysc - pyp)))])
                        lu, lv = float(pf[ip] * wm), float(pf[jp] * hm)
                        panels.append(SurfacePanel(len(panels), nidp, np.array([pxp, pyp, z9_bot]), ux, uy, lu, lv, lu * lv, z9_bot, False))
                        rf_pan_mask.append(True)
                        panels.append(SurfacePanel(len(panels), nidp, np.array([pxp, pyp, z9_top]), ux, uy, lu, lv, lu * lv, z9_top, False))
                        rf_pan_mask.append(True)
                if not _has_nb(x0, y0, x1, y1, "L"):
                    panels.append(SurfacePanel(len(panels), int(gn[0, nl // 2]), np.array([xc - 0.5 * wm, yc, z9_mid]), uy, uz, hm, t9, hm * t9, z9_mid, True))
                    rf_pan_mask.append(True)
                if not _has_nb(x0, y0, x1, y1, "R"):
                    panels.append(SurfacePanel(len(panels), int(gn[nl - 1, nl // 2]), np.array([xc + 0.5 * wm, yc, z9_mid]), uy, uz, hm, t9, hm * t9, z9_mid, True))
                    rf_pan_mask.append(True)
                if not _has_nb(x0, y0, x1, y1, "B"):
                    panels.append(SurfacePanel(len(panels), int(gn[nl // 2, 0]), np.array([xc, yc - 0.5 * hm, z9_mid]), ux, uz, wm, t9, wm * t9, z9_mid, True))
                    rf_pan_mask.append(True)
                if not _has_nb(x0, y0, x1, y1, "T"):
                    panels.append(SurfacePanel(len(panels), int(gn[nl // 2, nl - 1]), np.array([xc, yc + 0.5 * hm, z9_mid]), ux, uz, wm, t9, wm * t9, z9_mid, True))
                    rf_pan_mask.append(True)
            else:
                horiz = (kind == "H")
                a0, a1 = (x0, x1) if horiz else (y0, y1)
                trc = 0.5 * (y0 + y1) if horiz else 0.5 * (x0 + x1)
                wm = max(0.2, ((y1 - y0) if horiz else (x1 - x0)) * gs + 2.0 * b9) * 1e-6
                uv, vv = (ux, uy) if horiz else (uy, -ux)
                raw_sp = [a0, a1]
                # Split at via8 centers, RF port labels, and metal8 crossover edges!
                for vr in via_rects:
                    vx, vy = 0.5 * (vr.x0 + vr.x1), 0.5 * (vr.y0 + vr.y1)
                    if x0 - 0.2 <= vx <= x1 + 0.2 and y0 - 0.2 <= vy <= y1 + 0.2:
                        raw_sp.append(vx if horiz else vy)
                for txt, lname, xy in disc.labels:
                    if lname == m_top and (x0 - 0.2 <= xy[0] <= x1 + 0.2 and y0 - 0.2 <= xy[1] <= y1 + 0.2):
                        raw_sp.append(xy[0] if horiz else xy[1])
                for r8 in m8_rf_rects:
                    if r8.x1 > x0 and r8.x0 < x1 and r8.y1 > y0 and r8.y0 < y1:
                        for ce in ((r8.x0, r8.x1) if horiz else (r8.y0, r8.y1)):
                            if a0 + 0.2 < ce < a1 - 0.2:
                                raw_sp.append(ce)
                raw_sp = sorted(set(round(v, 4) for v in raw_sp))
                # Deduplicate close splits (<0.4 um) except endpoints
                clean_sp = [raw_sp[0]]
                for v in raw_sp[1:]:
                    if v - clean_sp[-1] >= 0.4:
                        clean_sp.append(v)
                    else:
                        if v == raw_sp[-1]:
                            clean_sp[-1] = v
                if len(clean_sp) == 1:
                    clean_sp.append(a1)
                sub_sp = [clean_sp[0]]
                for k in range(len(clean_sp) - 1):
                    da = clean_sp[k + 1] - clean_sp[k]
                    if da < 0.1:
                        continue
                    ns = max(1, int(math.ceil(da / max_seg_rf_um)))
                    for si in range(1, ns + 1):
                        sub_sp.append(clean_sp[k] + da * si / ns)
                trcm = trc * gs * 1e-6
                lcs = trcm + l_ctrs * wm
                stn = np.zeros((len(sub_sp), nl), dtype=int)
                for k, av in enumerate(sub_sp):
                    am = av * gs * 1e-6
                    pm = None
                    for txt, lname, xy in disc.labels:
                        if txt in rf_port_nodes:
                            px, py = xy[0] * gs * 1e-6, xy[1] * gs * 1e-6
                            if (horiz and abs(am - px) < 0.25e-6 and abs(trcm - py) < 0.6 * wm) or (
                                (not horiz) and abs(am - py) < 0.25e-6 and abs(trcm - px) < 0.6 * wm
                            ):
                                pm = rf_port_nodes[txt]
                                break
                    for jl in range(nl):
                        if pm is not None:
                            stn[k, jl] = pm
                        else:
                            stn[k, jl] = get_rf_m9_node(am, lcs[jl]) if horiz else get_rf_m9_node(lcs[jl], am)
                for k in range(len(sub_sp) - 1):
                    am0, am1 = sub_sp[k] * gs * 1e-6, sub_sp[k + 1] * gs * 1e-6
                    sl = am1 - am0
                    if sl < 1e-9:
                        continue
                    for jl in range(nl):
                        n0, n1 = int(stn[k, jl]), int(stn[k + 1, jl])
                        if n0 == n1:
                            continue
                        dw = float(l_fracs[jl]) * wm
                        for kt in range(nt):
                            dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                            p0 = np.array([am0, lcs[jl], zc]) if horiz else np.array([lcs[jl], am0, zc])
                            p1 = np.array([am1, lcs[jl], zc]) if horiz else np.array([lcs[jl], am1, zc])
                            filaments.append(ArbFilament(
                                n0, n1, p0, p1, uv, vv, sl, dw, dz, sl / (sig9 * dw * dz), sig9, False,
                                kt in (0, nt - 1), jl in (0, nl - 1),
                            ))
                            rf_fil_mask.append(True)
                    pf = np.full(nl_pan_rf, 1.0 / nl_pan_rf)
                    pe = np.concatenate([[0.0], np.cumsum(pf)]) - 0.5
                    pc = 0.5 * (pe[:-1] + pe[1:])
                    for sub_i, ku in ((0, k), (1, k + 1)):
                        ac = am0 + (0.25 if sub_i == 0 else 0.75) * sl
                        dl = 0.5 * sl
                        for jp in range(nl_pan_rf):
                            tcp = trcm + pc[jp] * wm
                            nidp = int(stn[ku, int(np.argmin(np.abs(lcs - tcp)))])
                            dwp = float(pf[jp]) * wm
                            cxy = np.array([ac, tcp]) if horiz else np.array([tcp, ac])
                            panels.append(SurfacePanel(len(panels), nidp, np.array([cxy[0], cxy[1], z9_bot]), uv, vv, dl, dwp, dl * dwp, z9_bot, False))
                            rf_pan_mask.append(True)
                            panels.append(SurfacePanel(len(panels), nidp, np.array([cxy[0], cxy[1], z9_top]), uv, vv, dl, dwp, dl * dwp, z9_top, False))
                            rf_pan_mask.append(True)
                        for ss, jls in ((-0.5, 0), (+0.5, nl - 1)):
                            tcs = trcm + ss * wm
                            cxy = np.array([ac, tcs]) if horiz else np.array([tcs, ac])
                            panels.append(SurfacePanel(len(panels), int(stn[ku, jls]), np.array([cxy[0], cxy[1], z9_mid]), uv, uz, dl, t9, dl * t9, z9_mid, True))
                            rf_pan_mask.append(True)
                # Transverse lane tie at via8 stations
                for k, av in enumerate(sub_sp):
                    is_vs = any(
                        abs((0.5 * (vr.x0 + vr.x1) if horiz else 0.5 * (vr.y0 + vr.y1)) - av) < 0.8
                        and (x0 - 0.3 <= 0.5 * (vr.x0 + vr.x1) <= x1 + 0.3 and y0 - 0.3 <= 0.5 * (vr.y0 + vr.y1) <= y1 + 0.3)
                        for vr in via_rects
                    )
                    if is_vs and len(set(stn[k])) > 1:
                        am = av * gs * 1e-6
                        tv = uy if horiz else ux
                        for jl in range(nl - 1):
                            st = lcs[jl + 1] - lcs[jl]
                            dwt = min(2.5e-6, 0.5 * wm)
                            for kt in range(nt):
                                dz, zc = float(t_edges[kt + 1] - t_edges[kt]), float(t_ctrs[kt])
                                p0 = np.array([am, lcs[jl], zc]) if horiz else np.array([lcs[jl], am, zc])
                                p1 = np.array([am, lcs[jl + 1], zc]) if horiz else np.array([lcs[jl + 1], am, zc])
                                filaments.append(ArbFilament(
                                    int(stn[k, jl]), int(stn[k, jl + 1]), p0, p1, tv, uv, st, dwt, dz,
                                    st / (sig9 * dwt * dz), sig9, False, False, False,
                                ))
                                rf_fil_mask.append(True)

    # =========================================================================
    # PART 2: PDN (m_under + m_top) & RF underpasses (and fallback RF m_top if use_2d_rf_corners=False)
    # =========================================================================
    active_bg_metals = [m_under] if m_top == m_under else [m_under, m_top]
    rem_rects: Dict[str, List[Tuple[RectPoly, bool]]] = {
        m_under: [(r, True) for r in m8_rf_rects] + [(r, False) for r in m8_pdn_rects],
    }
    if m_top != m_under:
        rem_rects[m_top] = ([] if use_2d_rf_corners else [(r, True) for r in m9_rf_rects]) + [(r, False) for r in m9_pdn_rects]

    # Collect junction points per layer (from via_top, MOM taps, port labels, and cross-rectangle intersections!)
    junc_pts: Dict[str, List[Tuple[float, float]]] = {m: [] for m in active_bg_metals}
    for vr in via_rects:
        vx, vy = 0.5 * (vr.x0 + vr.x1), 0.5 * (vr.y0 + vr.y1)
        junc_pts[m_under].append((vx, vy))
        if m_top != m_under:
            junc_pts[m_top].append((vx, vy))
    for inst in disc.instances:
        junc_pts[m_under].append(inst.tap_pos_global)
        junc_pts[m_under].append(inst.tap_neg_global)
    for txt, lname, xy in disc.labels:
        if lname in junc_pts:
            junc_pts[lname].append(xy)

    for mname in active_bg_metals:
        rlist = [pair[0] for pair in rem_rects[mname]]
        n_r = len(rlist)
        for i in range(n_r):
            ri = rlist[i]
            hi = (ri.x1 - ri.x0) >= (ri.y1 - ri.y0)
            for j in range(i + 1, n_r):
                rj = rlist[j]
                hj = (rj.x1 - rj.x0) >= (rj.y1 - rj.y0)
                ox0, ox1 = max(ri.x0, rj.x0), min(ri.x1, rj.x1)
                oy0, oy1 = max(ri.y0, rj.y0), min(ri.y1, rj.y1)
                if ox1 >= ox0 - 0.15 and oy1 >= oy0 - 0.15:
                    if hi != hj and (oy1 - oy0) < 0.25:
                        rh, rv = (ri, rj) if hi else (rj, ri)
                        yc_h, xc_v = 0.5 * (rh.y0 + rh.y1), 0.5 * (rv.x0 + rv.x1)
                        if abs(rv.y0 - rh.y1) < 0.25:
                            rv.y0 = yc_h
                        elif abs(rv.y1 - rh.y0) < 0.25:
                            rv.y1 = yc_h
                        if abs(rv.x0 - rh.x0) < 0.25 and (rh.x1 - xc_v) > 1.0:
                            rh.x0 = xc_v
                        elif abs(rv.x1 - rh.x1) < 0.25 and (xc_v - rh.x0) > 1.0:
                            rh.x1 = xc_v
                        junc_pts[mname].append((xc_v, yc_h))
                    elif hi != hj and (ox1 - ox0) < 0.25:
                        rh, rv = (ri, rj) if hi else (rj, ri)
                        xc_v, yc_h = 0.5 * (rv.x0 + rv.x1), 0.5 * (rh.y0 + rh.y1)
                        if abs(rh.x0 - rv.x1) < 0.25:
                            rh.x0 = xc_v
                        elif abs(rh.x1 - rv.x0) < 0.25:
                            rh.x1 = xc_v
                        if abs(rh.y0 - rv.y0) < 0.25 and (rv.y1 - yc_h) > 1.0:
                            rv.y0 = yc_h
                        elif abs(rh.y1 - rv.y1) < 0.25 and (yc_h - rv.y0) > 1.0:
                            rv.y1 = yc_h
                        junc_pts[mname].append((xc_v, yc_h))
                    else:
                        junc_pts[mname].append((0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)))

    for mname in active_bg_metals:
        c = pp.conductors[mname]
        z_bot = c.z_bot_um * 1e-6
        thick = c.thickness_um * 1e-6
        z_top = z_bot + thick
        z_mid = z_bot + 0.5 * thick
        is_m9 = (mname == m_top)

        for r, is_rf in rem_rects[mname]:
            dx_um = r.x1 - r.x0
            dy_um = r.y1 - r.y0
            if dx_um < 0.1 or dy_um < 0.1:
                continue
            horiz = dx_um >= dy_um
            w_um = dy_um if horiz else dx_um
            w_scaled_um = w_um * gs
            b_um = pp.eval_conductor_bias_um(mname, w_scaled_um, 3.0)
            sig = pp.eval_conductor_sigma(mname, w_scaled_um, 3.0)
            w_eff_m = max(0.2, w_scaled_um + 2.0 * b_um) * 1e-6
            max_seg = max_seg_rf_um if is_rf else max_seg_pdn_um

            if horiz:
                yc_um = 0.5 * (r.y0 + r.y1)
                a0, a1 = r.x0, r.x1
                raw_splits = [a0, a1]
                for jx, jy in junc_pts[mname]:
                    if (a0 - 0.5 <= jx <= a1 + 0.5) and (r.y0 - 0.5 <= jy <= r.y1 + 0.5):
                        raw_splits.append(float(np.clip(jx, a0, a1)))
                # Split RF metal8 underpasses at metal9 crossover edges!
                if is_rf and not is_m9:
                    for r9 in m9_rf_rects:
                        if r9.x1 > r.x0 and r9.x0 < r.x1 and r9.y1 > r.y0 and r9.y0 < r.y1:
                            for ce in (r9.x0, r9.x1):
                                if a0 + 0.2 < ce < a1 - 0.2:
                                    raw_splits.append(ce)
            else:
                xc_um = 0.5 * (r.x0 + r.x1)
                a0, a1 = r.y0, r.y1
                raw_splits = [a0, a1]
                for jx, jy in junc_pts[mname]:
                    if (r.x0 - 0.5 <= jx <= r.x1 + 0.5) and (a0 - 0.5 <= jy <= a1 + 0.5):
                        raw_splits.append(float(np.clip(jy, a0, a1)))
                if is_rf and not is_m9:
                    for r9 in m9_rf_rects:
                        if r9.x1 > r.x0 and r9.x0 < r.x1 and r9.y1 > r.y0 and r9.y0 < r.y1:
                            for ce in (r9.y0, r9.y1):
                                if a0 + 0.2 < ce < a1 - 0.2:
                                    raw_splits.append(ce)

            raw_splits = sorted(raw_splits)
            clean_sp = [raw_splits[0]]
            for v in raw_splits[1:]:
                if v - clean_sp[-1] >= 0.6:
                    clean_sp.append(v)
                else:
                    clean_sp[-1] = 0.5 * (clean_sp[-1] + v)
            if clean_sp[-1] < a1 - 0.6:
                clean_sp.append(a1)
            elif len(clean_sp) == 1:
                clean_sp.append(a1)

            sub_sp = [clean_sp[0]]
            for k in range(len(clean_sp) - 1):
                da = clean_sp[k + 1] - clean_sp[k]
                n_sub = max(1, int(math.ceil(da / max_seg)))
                for s_i in range(1, n_sub + 1):
                    sub_sp.append(clean_sp[k] + da * s_i / n_sub)

            st_nids = []
            for av in sub_sp:
                if horiz:
                    nid = get_or_add_node(mname, av * gs * 1e-6, yc_um * gs * 1e-6, z_mid)
                else:
                    nid = get_or_add_node(mname, xc_um * gs * 1e-6, av * gs * 1e-6, z_mid)
                st_nids.append(nid)

            if is_rf and is_m9:
                nl, nt = max(n_lanes_rf, 5), max(nt_thick_rf, 5)
                l_fracs = _nonuniform_partition(nl, ratio=4.5)
                t_fracs = _nonuniform_partition(nt, ratio=4.5)
                nl_pan = nl_pan_rf
            elif is_rf and not is_m9:
                nl, nt = 2, 2
                l_fracs = np.array([0.5, 0.5])
                t_fracs = np.array([0.5, 0.5])
                nl_pan = 2
            elif is_m9:
                nl = max(2, int(n_lanes_pdn_m8))
                nt = 3
                l_fracs = _nonuniform_partition(nl, ratio=3.5) if nl >= 3 else np.array([0.5, 0.5])
                t_fracs = _nonuniform_partition(3, ratio=3.0)
                nl_pan = nl_pan_pdn
            else:
                nl = max(1, int(n_lanes_pdn_m8))
                nt = 1
                l_fracs = _nonuniform_partition(nl, ratio=3.5) if nl >= 3 else np.full(nl, 1.0 / nl)
                t_fracs = np.array([1.0])
                nl_pan = max(1, int(nl_pan_pdn))

            l_edges = np.concatenate([[0.0], np.cumsum(l_fracs)]) - 0.5
            l_centers = 0.5 * (l_edges[:-1] + l_edges[1:])
            t_edges = z_bot + np.concatenate([[0.0], np.cumsum(t_fracs)]) * thick
            t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
            u_v = ux if horiz else uy
            v_v = uy if horiz else -ux

            p_fracs = np.full(nl_pan, 1.0 / nl_pan)
            p_edges = np.concatenate([[0.0], np.cumsum(p_fracs)]) - 0.5
            p_ctrs = 0.5 * (p_edges[:-1] + p_edges[1:])

            for k in range(len(st_nids) - 1):
                n0, n1 = st_nids[k], st_nids[k + 1]
                if n0 == n1:
                    continue
                if horiz:
                    p0_xy = np.array([sub_sp[k] * gs * 1e-6, yc_um * gs * 1e-6])
                    p1_xy = np.array([sub_sp[k + 1] * gs * 1e-6, yc_um * gs * 1e-6])
                else:
                    p0_xy = np.array([xc_um * gs * 1e-6, sub_sp[k] * gs * 1e-6])
                    p1_xy = np.array([xc_um * gs * 1e-6, sub_sp[k + 1] * gs * 1e-6])
                sl = float(np.linalg.norm(p1_xy - p0_xy))
                if sl < 1e-9:
                    continue
                for jl in range(nl):
                    dw = float(l_fracs[jl]) * w_eff_m
                    off_v = float(l_centers[jl]) * w_eff_m * v_v[:2]
                    for kt in range(nt):
                        dt_z = float(t_edges[kt + 1] - t_edges[kt])
                        zc_k = float(t_centers[kt])
                        r_f = sl / (sig * dw * dt_z)
                        filaments.append(ArbFilament(
                            n0=n0, n1=n1,
                            p0=np.array([p0_xy[0] + off_v[0], p0_xy[1] + off_v[1], zc_k]),
                            p1=np.array([p1_xy[0] + off_v[0], p1_xy[1] + off_v[1], zc_k]),
                            u_vec=u_v, v_vec=v_v, length=sl, width=dw, thickness=dt_z,
                            resistance=r_f, sigma=sig, is_via=False,
                            is_tb_surf=(kt == 0 or kt == nt - 1),
                            is_side_surf=(jl == 0 or jl == nl - 1),
                        ))
                        rf_fil_mask.append(is_rf)

                for sub_i, nid_use in ((0, n0), (1, n1)):
                    frac_c = 0.25 if sub_i == 0 else 0.75
                    c_xy = p0_xy + frac_c * (p1_xy - p0_xy)
                    dl = 0.5 * sl
                    for jp in range(nl_pan):
                        dw_p = float(p_fracs[jp]) * w_eff_m
                        poff = float(p_ctrs[jp]) * w_eff_m * v_v[:2]
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0] + poff[0], c_xy[1] + poff[1], z_bot]), u_v, v_v, dl, dw_p, dl * dw_p, z_bot, False))
                        rf_pan_mask.append(is_rf)
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0] + poff[0], c_xy[1] + poff[1], z_top]), u_v, v_v, dl, dw_p, dl * dw_p, z_top, False))
                        rf_pan_mask.append(is_rf)
                    if not (compact_pdn_panels and (not is_rf) and (not is_m9)):
                        sw_off = 0.5 * w_eff_m * v_v[:2]
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0] - sw_off[0], c_xy[1] - sw_off[1], z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        rf_pan_mask.append(is_rf)
                        panels.append(SurfacePanel(len(panels), nid_use, np.array([c_xy[0] + sw_off[0], c_xy[1] + sw_off[1], z_mid]), u_v, uz, dl, thick, dl * thick, z_mid, True))
                        rf_pan_mask.append(is_rf)

    # =========================================================================
    # PART 3: Exact Parallel Top-Via Hub Clustering (handles single via blocks & tiled arrays cleanly!)
    # =========================================================================
    via_clusters: List[List[RectPoly]] = []
    if via_top is not None and via_top in layers_info and via_rects and layer_node_list[m_under] and layer_node_list[m_top]:
        v8info = layers_info[via_top]
        v8_sig = float(v8info["sigma_S_m"])
        v8_h = float(v8info["thickness_um"]) * 1e-6
        z_bot_v8 = (layers_info[m_under]["z_bot_um"] + layers_info[m_under]["thickness_um"]) * 1e-6
        z_top_v8 = layers_info[m_top]["z_bot_um"] * 1e-6
        v8_len = max(abs(z_top_v8 - z_bot_v8), 0.1e-6)

        used_v = [False] * len(via_rects)
        for i, vr in enumerate(via_rects):
            if used_v[i]:
                continue
            used_v[i] = True
            cl = [vr]
            queue = [vr]
            while queue:
                cur = queue.pop()
                for j, vj in enumerate(via_rects):
                    if used_v[j]:
                        continue
                    if (vj.x0 <= cur.x1 + 1.8 and vj.x1 >= cur.x0 - 1.8 and
                            vj.y0 <= cur.y1 + 1.8 and vj.y1 >= cur.y0 - 1.8):
                        used_v[j] = True
                        cl.append(vj)
                        queue.append(vj)
            via_clusters.append(cl)

        v8_spec = pp.vias.get(via_top) or v8info
        for cl in via_clusters:
            x0_c = min(v.x0 for v in cl) * gs * 1e-6
            x1_c = max(v.x1 for v in cl) * gs * 1e-6
            y0_c = min(v.y0 for v in cl) * gs * 1e-6
            y1_c = max(v.y1 for v in cl) * gs * 1e-6
            vx_m, vy_m = 0.5 * (x0_c + x1_c), 0.5 * (y0_c + y1_c)
            vw_c, vh_c = max(x1_c - x0_c, 0.2e-6), max(y1_c - y0_c, 0.2e-6)
            k_cl_tot = sum(max(1, int(getattr(vr, "via_count", 1))) for vr in cl)
            raw_cl_areas = []
            for vr in cl:
                kv = max(1, int(getattr(vr, "via_count", 1)))
                ra = float(getattr(vr, "raw_via_area_um2", 0.0)) * (gs * gs)
                if ra <= 0.0:
                    ra = max(((vr.x1 - vr.x0) * gs) * ((vr.y1 - vr.y0) * gs) / kv, 1e-4)
                raw_cl_areas.extend([ra] * kv)
            r_hub, v8_sig_eff = compute_via_resistance_ohm(
                v8_spec, sum(raw_cl_areas), v8_len,
                k_merged=k_cl_tot, raw_areas_um2=raw_cl_areas, rel_tol=0.15,
            )
            nb = min(layer_node_list[m_under], key=lambda t: (t[0] - vx_m) ** 2 + (t[1] - vy_m) ** 2)[2]
            nt_n = min(layer_node_list[m_top], key=lambda t: (t[0] - vx_m) ** 2 + (t[1] - vy_m) ** 2)[2]
            filaments.append(ArbFilament(
                n0=nb, n1=nt_n,
                p0=np.array([vx_m, vy_m, z_bot_v8]), p1=np.array([vx_m, vy_m, z_top_v8]),
                u_vec=uz, v_vec=ux, length=v8_len, width=vw_c, thickness=vh_c,
                resistance=r_hub, sigma=v8_sig_eff, is_via=True, is_tb_surf=False, is_side_surf=False,
            ))
            rf_fil_mask.append(False)

    # Map each MOM cell instance's global VDD/VSS tap onto exact under-metal (or top-metal) nodes!
    tap_cand_nodes = layer_node_list[m_under] if layer_node_list[m_under] else layer_node_list[m_top]
    cell_node_pairs: List[Tuple[int, int]] = []
    for inst in disc.instances:
        tpx, tpy = inst.tap_pos_global[0] * gs * 1e-6, inst.tap_pos_global[1] * gs * 1e-6
        tnx, tny = inst.tap_neg_global[0] * gs * 1e-6, inst.tap_neg_global[1] * gs * 1e-6
        n_pos = min(tap_cand_nodes, key=lambda t: (t[0] - tpx) ** 2 + (t[1] - tpy) ** 2)[2]
        n_neg = min(tap_cand_nodes, key=lambda t: (t[0] - tnx) ** 2 + (t[1] - tny) ** 2)[2]
        cell_node_pairs.append((n_pos, n_neg))

    # Map all GDS labels to global nodes (preserving exact RF port nodes!)
    fallback_nodes = layer_node_list[m_top] if layer_node_list[m_top] else layer_node_list[m_under]
    label_nodes: Dict[str, int] = {}
    for txt, lname, xy in disc.labels:
        if txt in rf_port_nodes:
            label_nodes[txt] = rf_port_nodes[txt]
        else:
            lx, ly = xy[0] * gs * 1e-6, xy[1] * gs * 1e-6
            cand = layer_node_list.get(lname) or fallback_nodes
            label_nodes[txt] = min(cand, key=lambda t: (t[0] - lx) ** 2 + (t[1] - ly) ** 2)[2]

    return {
        "nodes_xyz": np.array(nodes_xyz, dtype=np.float64),
        "filaments": filaments,
        "panels": panels,
        "cell_node_pairs": cell_node_pairs,
        "label_nodes": label_nodes,
        "rf_fil_mask": np.array(rf_fil_mask, dtype=bool),
        "rf_pan_mask": np.array(rf_pan_mask, dtype=bool),
        "geom_scale": gs,
        "top_metal": m_top,
        "under_metal": m_under,
        "top_via": via_top,
        "n_via8_clusters": len(via_clusters),
        "n_via8_raw": len(via_rects),
    }

build_global_background_mesh_v25 = build_global_background_mesh
