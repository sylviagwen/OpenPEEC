#!/usr/bin/env python3
"""
Generate a 100% open-source IHP SG13G2 (Apache-2.0 stackup) chip-scale RF passive
benchmark with a high-density tiled fine-pitch bypass MOM decoupling array:
  - 64-cell (8 x 8) tiled bypass MOM array (cell = 34 x 34 um):
      * Continuous TopMetal2 global GND shield plane
      * Continuous TopMetal1 outer VDD power grid + inner GND island stitched via TopVia2
      * Fine-pitch Metal4 + Metal5 interdigitated MOM fingers (30 fingers/layer,
        w=0.35 um, s=0.35 um, stitched via Via4 & TopVia1 -> 3,840 fine MOM fingers)
  - Dual-stage TopMetal2 RF spiral matching inductors with TopMetal1 underpasses
  - Shunt RF bias-feed connecting the interstage RF node to the decoupled VDD grid
  - Grounded multi-layer perimeter sealring (Metal1-TopMetal2)
  - 3 paired RF/PDN ports: P1 (RFIN), P2 (RFOUT), P3 (VDD PDN)

All GDS layers strictly follow open-source IHP SG13G2 (`ihp_sg13g2.proc`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import gdstk


# Official open-source IHP SG13G2 GDSII layer map (matches ihp_sg13g2.proc)
L_M1, L_V1 = 8, 19
L_M2, L_V2 = 10, 29
L_M3, L_V3 = 30, 49
L_M4, L_V4 = 50, 66
L_M5, L_TV1 = 67, 125
L_TM1, L_TV2 = 126, 133
L_TM2 = 134

M_STACK_ALL = [L_M1, L_M2, L_M3, L_M4, L_M5, L_TM1, L_TM2]
V_STACK_ALL = [L_V1, L_V2, L_V3, L_V4, L_TV1, L_TV2]


def _rect(x0: float, y0: float, x1: float, y1: float, layer: int) -> gdstk.Polygon:
    return gdstk.rectangle((min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), layer=layer, datatype=0)


def build_tiled_bypass_mom_cell(
    lib: gdstk.Library,
    name: str = "ihp_bypass_mom_cell",
    cell_size: float = 34.0,
    n_fingers: int = 30,
    w_f: float = 0.35,
    s_f: float = 0.35,
) -> gdstk.Cell:
    """
    Build one DRC-clean IHP SG13G2 tiled bypass MOM cell (34 x 34 um):
      - TopMetal2: continuous GND shield slab across the full cell footprint
      - TopMetal1: continuous outer VDD perimeter frame (4 clean rectangles, rim=4.0 um)
                   + central GND island stitched up to TopMetal2 with TopVia2
      - Metal4 + Metal5: fine-pitch interdigitated MOM fingers between left VDD busbar
                         (stitched via TopVia1 to TopMetal1 outer VDD frame) and right GND
                         busbar (stitched via TopVia1 to TopMetal1 inner GND island)
    """
    cell = lib.new_cell(name)
    h = 0.5 * cell_size   # 17.0 um
    ov = 0.15             # seamless tile weld overlap between adjacent cells

    # 1. TopMetal2 continuous GND plane
    cell.add(_rect(-h - ov, -h - ov, h + ov, h + ov, L_TM2))

    # 2. TopMetal1 outer VDD perimeter frame (4 clean rectangles -> exact span=100%)
    rim = 4.0
    cell.add(_rect(-h - ov, -h - ov, h + ov, -h + rim, L_TM1))   # bottom rim
    cell.add(_rect(-h - ov, h - rim, h + ov, h + ov, L_TM1))     # top rim
    cell.add(_rect(-h - ov, -h - ov, -h + rim, h + ov, L_TM1))   # left rim
    cell.add(_rect(h - rim, -h - ov, h + ov, h + ov, L_TM1))     # right rim

    # Inner TopMetal1 GND island strictly separated from outer VDD frame by >= 2.2 um
    gnd_x0, gnd_x1 = -1.5, h - rim - 2.2
    gnd_y0, gnd_y1 = -(h - rim - 2.2), h - rim - 2.2
    cell.add(_rect(gnd_x0, gnd_y0, gnd_x1, gnd_y1, L_TM1))
    # Stitch inner TopMetal1 GND island up to TopMetal2 GND plane via TopVia2
    cell.add(_rect(gnd_x0 + 1.0, gnd_y0 + 1.0, gnd_x1 - 1.0, gnd_y1 - 1.0, L_TV2))

    # 3. Lower fine-pitch MOM stack (Metal4 + Metal5 + Via4 + TopVia1)
    # Left VDD busbar directly under left rim of TopMetal1 outer VDD frame
    xl0, xl1 = -h + 1.2, -h + 2.8
    # Right GND busbar directly under TopMetal1 inner GND island
    xr0, xr1 = gnd_x1 - 2.6, gnd_x1 - 1.0
    pitch_f = w_f + s_f
    yb_span = 0.5 * (n_fingers - 1) * pitch_f + 0.5 * w_f + 0.15
    yb0, yb1 = -yb_span, yb_span
    gap_tip = 0.40

    for m_layer in (L_M4, L_M5):
        cell.add(_rect(xl0, yb0, xl1, yb1, m_layer))
        cell.add(_rect(xr0, yb0, xr1, yb1, m_layer))
        for k in range(n_fingers):
            yc = -0.5 * (n_fingers - 1) * pitch_f + k * pitch_f
            fy0, fy1 = yc - 0.5 * w_f, yc + 0.5 * w_f
            if k % 2 == 0:
                cell.add(_rect(xl1 - 0.25, fy0, xr0 - gap_tip, fy1, m_layer))
            else:
                cell.add(_rect(xl1 + gap_tip, fy0, xr0 + 0.25, fy1, m_layer))

    # Via4 stitching Metal4 <-> Metal5 along both busbars
    cell.add(_rect(xl0 + 0.3, yb0 + 0.4, xl1 - 0.3, yb1 - 0.4, L_V4))
    cell.add(_rect(xr0 + 0.3, yb0 + 0.4, xr1 - 0.3, yb1 - 0.4, L_V4))
    # TopVia1 stitching Metal5 <-> TopMetal1 (left bus -> VDD frame, right bus -> inner GND island)
    cell.add(_rect(xl0 + 0.3, yb0 + 0.4, xl1 - 0.3, yb1 - 0.4, L_TV1))
    cell.add(_rect(xr0 + 0.3, yb0 + 0.4, xr1 - 0.3, yb1 - 0.4, L_TV1))

    return cell


def add_square_spiral(
    cell: gdstk.Cell,
    cx: float,
    cy: float,
    outer_size: float = 104.0,
    w: float = 6.0,
    s: float = 4.0,
    turns: int = 3,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Add a 3-turn TopMetal2 square spiral inductor with TopMetal1 underpass & TopVia2 bridge."""
    p = w + s
    half = 0.5 * outer_size
    x_in_entry = cx - half
    y_in_entry = cy - half + 0.5 * w

    for t in range(turns):
        off = t * p
        xl, xr = cx - half + off, cx + half - off
        yb, yt = cy - half + off, cy + half - off
        xb0 = xl if t == 0 else (xl - p)
        cell.add(_rect(xb0, yb, xr, yb + w, L_TM2))
        cell.add(_rect(xr - w, yb, xr, yt, L_TM2))
        cell.add(_rect(xl, yt - w, xr, yt, L_TM2))
        if t < turns - 1:
            cell.add(_rect(xl, yb + p, xl + w, yt, L_TM2))
        else:
            yc_inner = cy
            cell.add(_rect(xl, yc_inner - 0.5 * w, xl + w, yt, L_TM2))
            cell.add(_rect(xl + 0.8, yc_inner - 0.5 * w + 0.8, xl + w - 0.8, yc_inner + 0.5 * w - 0.8, L_TV2))
            x_exit = cx + half + 10.0
            cell.add(_rect(xl, yc_inner - 0.5 * w, x_exit, yc_inner + 0.5 * w, L_TM1))
            cell.add(_rect(x_exit - w + 0.8, yc_inner - 0.5 * w + 0.8, x_exit - 0.8, yc_inner + 0.5 * w - 0.8, L_TV2))
            cell.add(_rect(x_exit - w, yc_inner - 0.5 * w, x_exit + 6.0, yc_inner + 0.5 * w, L_TM2))
            out_pt = (x_exit + 6.0, yc_inner)

    cell.add(_rect(x_in_entry - 12.0, y_in_entry - 0.5 * w, x_in_entry + w, y_in_entry + 0.5 * w, L_TM2))
    return (x_in_entry - 12.0, y_in_entry), out_pt


def add_closed_sealring(cell: gdstk.Cell, x0: float, y0: float, x1: float, y1: float, w: float = 6.0) -> None:
    """Add a closed multi-layer IHP SG13G2 perimeter sealring (Metal1-TopMetal2 stitched with vias)."""
    for m_layer in M_STACK_ALL:
        cell.add(_rect(x0, y0, x1, y0 + w, m_layer))
        cell.add(_rect(x0, y1 - w, x1, y1, m_layer))
        cell.add(_rect(x0, y0, x0 + w, y1, m_layer))
        cell.add(_rect(x1 - w, y0, x1, y1, m_layer))
    m = 1.2
    for v_layer in V_STACK_ALL:
        cell.add(_rect(x0 + m, y0 + m, x1 - m, y0 + w - m, v_layer))
        cell.add(_rect(x0 + m, y1 - w + m, x1 - m, y1 - m, v_layer))
        cell.add(_rect(x0 + m, y0 + m, x0 + w - m, y1 - m, v_layer))
        cell.add(_rect(x1 - w + m, y0 + m, x1 - m, y1 - m, v_layer))


def generate_chip(
    out_gds: Path,
    n_cols: int = 8,
    n_rows: int = 8,
    cell_size: float = 34.0,
    n_fingers: int = 30,
    w_f: float = 0.35,
    s_f: float = 0.35,
) -> dict:
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    mom_cell = build_tiled_bypass_mom_cell(lib, cell_size=cell_size, n_fingers=n_fingers, w_f=w_f, s_f=s_f)
    top = lib.new_cell("IHP_Bypass_RF_Chip")

    arr_w = n_cols * cell_size
    arr_h = n_rows * cell_size
    chip_x0, chip_y0 = 0.0, 0.0
    chip_x1 = max(480.0, arr_w + 180.0)
    arr_x0 = 0.5 * (chip_x1 - arr_w)
    arr_y0 = 40.0
    y_arr_top = arr_y0 + arr_h
    chip_y1 = y_arr_top + 195.0
    mid_x = 0.5 * (chip_x0 + chip_x1)

    # 1. Closed perimeter grounded sealring
    add_closed_sealring(top, chip_x0, chip_y0, chip_x1, chip_y1, w=6.0)

    # 2. Tiled bypass MOM array (seamless TopMetal1 VDD grid + TopMetal2 GND plane)
    n_cells = n_cols * n_rows
    for c in range(n_cols):
        cx = arr_x0 + (c + 0.5) * cell_size
        for r in range(n_rows):
            cy = arr_y0 + (r + 0.5) * cell_size
            top.add(gdstk.Reference(mom_cell, origin=(cx, cy)))

    # Tie continuous TopMetal2 GND plane of bypass array cleanly to bottom sealring
    for k in range(4):
        bx = arr_x0 + (k + 0.5) * arr_w / 4.0
        top.add(_rect(bx - 4.0, chip_y0 + 1.0, bx + 4.0, arr_y0 + 2.0, L_TM2))

    # Dedicated VDD distribution bar on TopMetal1 just above the bypass array
    y_vdd_bar = y_arr_top + 8.0
    top.add(_rect(arr_x0, y_arr_top - 1.5, arr_x0 + arr_w, y_vdd_bar + 4.0, L_TM1))

    # 3. Dual-stage RF passive core in upper half (two 3-turn TopMetal2 spirals + shunt bias tap)
    y_rf_c = y_vdd_bar + 98.0
    w_rf = 6.0
    l1_in, l1_out = add_square_spiral(top, mid_x - 104.0, y_rf_c, outer_size=104.0, w=w_rf, s=4.0, turns=3)
    l2_in, l2_out = add_square_spiral(top, mid_x + 104.0, y_rf_c, outer_size=104.0, w=w_rf, s=4.0, turns=3)

    # Interstage RF trace connecting L1_out -> L2_in on TopMetal2
    top.add(_rect(l1_out[0] - 2.0, l1_out[1] - 0.5 * w_rf, mid_x + 0.5 * w_rf, l1_out[1] + 0.5 * w_rf, L_TM2))
    top.add(_rect(mid_x - 0.5 * w_rf, l2_in[1] - 0.5 * w_rf, mid_x + 0.5 * w_rf, l1_out[1] + 0.5 * w_rf, L_TM2))
    top.add(_rect(mid_x - 0.5 * w_rf, l2_in[1] - 0.5 * w_rf, l2_in[0] + 2.0, l2_in[1] + 0.5 * w_rf, L_TM2))

    # Shunt RF bias-feed choke connecting interstage node down to TopMetal1 VDD bar via TopVia2
    top.add(_rect(mid_x - 2.0, y_vdd_bar - 2.0, mid_x + 2.0, l2_in[1] + 1.0, L_TM2))
    top.add(_rect(mid_x - 1.5, y_vdd_bar - 1.5, mid_x + 1.5, y_vdd_bar + 2.5, L_TV2))

    # RF Input launch (P1 on left) and RF Output launch (P2 on right) on TopMetal2
    x_p1 = 34.0
    x_p2 = chip_x1 - 34.0
    top.add(_rect(x_p1, l1_in[1] - 0.5 * w_rf, l1_in[0] + 2.0, l1_in[1] + 0.5 * w_rf, L_TM2))
    top.add(_rect(l2_out[0] - 2.0, l2_out[1] - 0.5 * w_rf, x_p2, l2_out[1] + 0.5 * w_rf, L_TM2))

    y_p1g = l1_in[1] - 12.0
    top.add(_rect(chip_x0 + 2.0, y_p1g - 3.0, x_p1 + 8.0, y_p1g + 3.0, L_TM2))
    y_p2g = l2_out[1] - 12.0
    top.add(_rect(x_p2 - 8.0, y_p2g - 3.0, chip_x1 - 2.0, y_p2g + 3.0, L_TM2))

    # P3 (VDD PDN port) on TopMetal1
    x_p3 = 34.0
    top.add(_rect(x_p3, y_vdd_bar - 3.0, arr_x0 + 2.0, y_vdd_bar + 3.0, L_TM1))
    y_p3g = y_vdd_bar - 12.0
    top.add(_rect(chip_x0 + 2.0, y_p3g - 3.0, x_p3 + 8.0, y_p3g + 3.0, L_TM1))

    # Paired port labels (signal/ground pairs for OpenPEEC auto-pairing)
    top.add(gdstk.Label("P1_S", (x_p1 + 2.0, l1_in[1]), layer=L_TM2, texttype=0))
    top.add(gdstk.Label("P1_G", (x_p1 + 2.0, y_p1g), layer=L_TM2, texttype=0))
    top.add(gdstk.Label("P2_S", (x_p2 - 2.0, l2_out[1]), layer=L_TM2, texttype=0))
    top.add(gdstk.Label("P2_G", (x_p2 - 2.0, y_p2g), layer=L_TM2, texttype=0))
    top.add(gdstk.Label("P3_S", (x_p3 + 2.0, y_vdd_bar), layer=L_TM1, texttype=0))
    top.add(gdstk.Label("P3_G", (x_p3 + 2.0, y_p3g), layer=L_TM1, texttype=0))

    out_gds.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out_gds))

    n_polys_flat = len(top.polygons) + n_cells * len(mom_cell.polygons)
    return {
        "gds": str(out_gds),
        "top_cell": top.name,
        "n_bypass_cells": n_cells,
        "grid": f"{n_cols}x{n_rows}",
        "fingers_per_cell": 2 * n_fingers,
        "total_mom_fingers": 2 * n_fingers * n_cells,
        "die_um": [round(chip_x1 - chip_x0, 1), round(chip_y1 - chip_y0, 1)],
        "n_polys_flat": n_polys_flat,
        "ports": ["P1=P1_S:P1_G", "P2=P2_S:P2_G", "P3=P3_S:P3_G"],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ihp_64bypass_rf_chip.gds")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--cell-size", type=float, default=34.0)
    ap.add_argument("--fingers", type=int, default=30)
    ap.add_argument("--wf", type=float, default=0.35)
    ap.add_argument("--sf", type=float, default=0.35)
    args = ap.parse_args()
    info = generate_chip(
        Path(args.out), n_cols=args.cols, n_rows=args.rows,
        cell_size=args.cell_size, n_fingers=args.fingers, w_f=args.wf, s_f=args.sf,
    )
    print(f"[OK] Generated {info['gds']}: {info}")
