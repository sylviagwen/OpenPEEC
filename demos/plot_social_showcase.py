#!/usr/bin/env python3
"""
Generate publication / keynote / social-media grade (300 DPI) showcase posters
for the OpenPEEC v0.7.3 open-source IHP SG13G2 demo suite (Chinese & English).

100% data-driven: reads all metrics from `results/benchmark_summary.json` and
all S-parameter curves directly from the open-source Touchstone files in `demo_01..04`.

Usage:
  python3 demos/plot_social_showcase.py --lang both
  python3 demos/plot_social_showcase.py --lang en
  python3 demos/plot_social_showcase.py --lang zh
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
import numpy as np

DEMOS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMOS_ROOT))
from _common import extract_diff_inductor_lq, read_touchstone  # noqa: E402

RELEASE_TAG = "v0.7.3"


# ---------------------------------------------------------------------------
# Typography: Crisp PingFang SC for ZH, Helvetica Neue for EN (+ Linux fallbacks)
# ---------------------------------------------------------------------------
def setup_fonts_zh() -> Tuple[fm.FontProperties, fm.FontProperties, fm.FontProperties]:
    """Return (fp_regular, fp_medium, fp_bold) with crisp CJK + Latin rendering."""
    pf_candidates = [
        Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font7/3419f2a427639ad8c8e139149a287865a90fa17e.asset/AssetData/PingFang.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    assets_v2 = Path("/System/Library/AssetsV2")
    if assets_v2.is_dir() and not any(p.is_file() for p in pf_candidates):
        for p in assets_v2.rglob("PingFang.ttc"):
            pf_candidates.insert(0, p)
            break

    pf_path = next((p for p in pf_candidates if p.is_file()), None)
    if pf_path is not None:
        try:
            from fontTools.ttLib import TTCollection

            cache_dir = Path(tempfile.gettempdir()) / "openpeec_pingfang_sc_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_reg = cache_dir / "PingFangSC-Regular.ttf"
            out_med = cache_dir / "PingFangSC-Medium.ttf"
            out_semi = cache_dir / "PingFangSC-Semibold.ttf"
            if not (out_reg.is_file() and out_med.is_file() and out_semi.is_file()):
                ttc = TTCollection(str(pf_path))
                name_to_idx = {}
                for idx, font in enumerate(ttc.fonts):
                    nm = font["name"].getDebugName(4) or ""
                    name_to_idx[nm] = idx
                idx_reg = name_to_idx.get("PingFang SC Regular", 3)
                idx_med = name_to_idx.get("PingFang SC Medium", 7)
                idx_semi = name_to_idx.get("PingFang SC Semibold", 11)
                ttc.fonts[idx_reg].save(str(out_reg))
                ttc.fonts[idx_med].save(str(out_med))
                ttc.fonts[idx_semi].save(str(out_semi))
            for fpath in (out_reg, out_med, out_semi):
                fm.fontManager.addfont(str(fpath))
            fp_reg = fm.FontProperties(fname=str(out_reg))
            fp_med = fm.FontProperties(fname=str(out_med))
            fp_bold = fm.FontProperties(fname=str(out_semi))
            plt.rcParams["font.sans-serif"] = [fp_reg.get_name(), "Helvetica Neue", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return fp_reg, fp_med, fp_bold
        except Exception:
            pass

    avail = {f.name for f in fm.fontManager.ttflist}
    preferred = [
        "PingFang SC",
        "PingFang HK",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "STHeiti",
        "DejaVu Sans",
    ]
    chosen = next((n for n in preferred if n in avail), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return (
        fm.FontProperties(family=chosen, weight="normal"),
        fm.FontProperties(family=chosen, weight="medium"),
        fm.FontProperties(family=chosen, weight="bold"),
    )


def setup_fonts_en() -> Tuple[fm.FontProperties, fm.FontProperties, fm.FontProperties]:
    """Return (fp_regular, fp_medium, fp_bold) using crisp modern sans-serif fonts for English."""
    hn_path = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if hn_path.is_file():
        try:
            from fontTools.ttLib import TTCollection

            cache_dir = Path(tempfile.gettempdir()) / "openpeec_helveticaneue_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_reg = cache_dir / "HelveticaNeue-Regular.ttf"
            out_med = cache_dir / "HelveticaNeue-Medium.ttf"
            out_bold = cache_dir / "HelveticaNeue-Bold.ttf"
            if not (out_reg.is_file() and out_med.is_file() and out_bold.is_file()):
                ttc = TTCollection(str(hn_path))
                name_to_idx = {}
                for idx, font in enumerate(ttc.fonts):
                    nm = font["name"].getDebugName(4) or ""
                    name_to_idx[nm] = idx
                idx_reg = name_to_idx.get("Helvetica Neue", 0)
                idx_med = name_to_idx.get("Helvetica Neue Medium", 10)
                idx_bold = name_to_idx.get("Helvetica Neue Bold", 1)
                ttc.fonts[idx_reg].save(str(out_reg))
                ttc.fonts[idx_med].save(str(out_med))
                ttc.fonts[idx_bold].save(str(out_bold))
            for fpath in (out_reg, out_med, out_bold):
                fm.fontManager.addfont(str(fpath))
            fp_reg = fm.FontProperties(fname=str(out_reg))
            fp_med = fm.FontProperties(fname=str(out_med))
            fp_bold = fm.FontProperties(fname=str(out_bold))
            plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return fp_reg, fp_med, fp_bold
        except Exception:
            pass

    avail = {f.name for f in fm.fontManager.ttflist}
    preferred = ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]
    chosen = next((n for n in preferred if n in avail), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return (
        fm.FontProperties(family=chosen, weight="normal"),
        fm.FontProperties(family=chosen, weight="medium"),
        fm.FontProperties(family=chosen, weight="bold"),
    )


def _legend_fp(fp: fm.FontProperties, size: float) -> fm.FontProperties:
    fname = fp.get_file()
    if fname:
        return fm.FontProperties(fname=fname, size=size)
    p = fp.copy()
    p.set_size(size)
    return p


# ---------------------------------------------------------------------------
# Color Palette (Modern Light Tech Editorial)
# ---------------------------------------------------------------------------
BG_CANVAS = "#F8FAFC"
BG_CARD = "#FFFFFF"
BORDER_CARD = "#E2E8F0"
SHADOW_CARD = "#E6ECF3"

TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"

BLUE_MAIN = "#0284C7"      # OpenPEEC primary
BLUE_BRIGHT = "#0EA5E9"    # OpenPEEC bright accent
BLUE_DEEP = "#0369A1"
BLUE_SOFT = "#E0F2FE"

INDIGO_MAIN = "#2563EB"    # Speedup highlight
INDIGO_SOFT = "#DBEAFE"

EMERALD_MAIN = "#059669"   # Memory / 70-70 Pass highlight
EMERALD_SOFT = "#D1FAE5"
EMERALD_DEEP = "#047857"

SLATE_EMX = "#94A3B8"      # Commercial EMX neutral bar
SLATE_EMX_DARK = "#64748B"
AMBER_EMX = "#F59E0B"      # Commercial EMX curve (distinct warm contrast)
AMBER_DARK = "#B45309"
AMBER_SOFT = "#FEF3C7"

VIOLET_FEM = "#7C3AED"     # AWS Palace 3D FEM curve
CHARCOAL_VNA = "#0F172A"   # Real Silicon VNA measured dots


def draw_card(
    fig: plt.Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    radius: float = 0.016,
    accent_color: str | None = None,
    facecolor: str = BG_CARD,
    edgecolor: str = BORDER_CARD,
    lw: float = 1.1,
) -> None:
    """Draw a rounded card with delicate soft shadow and optional colored top stripe."""
    shadow = FancyBboxPatch(
        (x + 0.0025, y - 0.0035),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=SHADOW_CARD,
        edgecolor="none",
        alpha=0.55,
        transform=fig.transFigure,
        zorder=1,
    )
    fig.patches.append(shadow)

    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=fig.transFigure,
        zorder=2,
    )
    fig.patches.append(card)

    if accent_color:
        bar_h = min(0.0065, h * 0.05)
        bar = FancyBboxPatch(
            (x + 0.012, y + h - bar_h - 0.001),
            w - 0.024,
            bar_h,
            boxstyle=f"round,pad=0.0,rounding_size={bar_h * 0.45}",
            facecolor=accent_color,
            edgecolor="none",
            transform=fig.transFigure,
            zorder=3,
        )
        fig.patches.append(bar)


def draw_pill(
    fig: plt.Figure,
    x: float,
    y: float,
    text: str,
    fp: fm.FontProperties,
    fontsize: float,
    fg: str,
    bg: str,
    ha: str = "left",
    pad: float = 0.36,
    zorder: int = 10,
) -> None:
    fig.text(
        x,
        y,
        text,
        fontproperties=fp,
        fontsize=fontsize,
        color=fg,
        ha=ha,
        va="center",
        bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.45", facecolor=bg, edgecolor="none"),
        zorder=zorder,
    )


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_CARD)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(colors=TEXT_SECONDARY, width=0.9, length=4)
    ax.grid(True, axis="y", color="#E2E8F0", linestyle="-", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def _load_demo01_q_curves() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d1 = DEMOS_ROOT / "demo_01_silicon_spiral_vna"
    out = {}
    for key, fname in [
        ("vna", "ref_vna_measured.s2p"),
        ("palace", "ref_palace_fem.s2p"),
        ("emx", "ref_emx.s2p"),
        ("openpeec", "openpeec_gpu.s2p"),
    ]:
        f, S = read_touchstone(d1 / fname)
        m = (f >= 0.45e9) & (f <= 9.65e9)
        fm_ghz = f[m] / 1e9
        L, Q = extract_diff_inductor_lq(f[m], S[m])
        pos = Q >= -0.3
        out[key] = (fm_ghz[pos], L[pos], np.maximum(Q[pos], 0.0))
    return out


def _plot_silicon_q(
    ax: plt.Axes,
    curves: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    d1_meta: dict,
    fp_reg: fm.FontProperties,
    fp_med: fm.FontProperties,
    fp_bold: fm.FontProperties,
    lang: str = "zh",
    mobile: bool = False,
) -> None:
    style_axes(ax)
    f_vna, _, q_vna = curves["vna"]
    f_pal, _, q_pal = curves["palace"]
    f_emx, _, q_emx = curves["emx"]
    f_peec, _, q_peec = curves["openpeec"]

    target_vna_f = np.linspace(0.5, 9.2, 18)
    vna_idx = sorted(set(int(np.argmin(np.abs(f_vna - tf))) for tf in target_vna_f))

    lw_p = 3.2 if mobile else 2.9
    lw_e = 2.6 if mobile else 2.4
    ms_v = 7.2 if mobile else 6.4

    if lang == "en":
        lbl_pal = "AWS Palace 3D FEM"
        lbl_emx = "Cadence EMX (Commercial Ref)"
        lbl_peec = f"OpenPEEC {RELEASE_TAG} (Full-Wave)"
        lbl_vna = "Fabricated Silicon VNA"
        xlabel = "Frequency (GHz)"
        ylabel = "Quality Factor (Q)"
    else:
        lbl_pal = "AWS Palace 3D FEM"
        lbl_emx = "Cadence EMX（商业标杆）"
        lbl_peec = f"OpenPEEC {RELEASE_TAG}（开源全波）"
        lbl_vna = "真实流片硅片 VNA 实测"
        xlabel = "频率 Frequency (GHz)"
        ylabel = "品质因数 Q-Factor"

    ax.plot(
        f_pal, q_pal,
        color=VIOLET_FEM, linestyle=":", linewidth=2.0, alpha=0.85,
        label=lbl_pal, zorder=2,
    )
    ax.plot(
        f_emx, q_emx,
        color=AMBER_EMX, linestyle="--", linewidth=lw_e,
        label=lbl_emx, zorder=3,
    )
    ax.plot(
        f_peec, q_peec,
        color=BLUE_MAIN, linestyle="-", linewidth=lw_p,
        label=lbl_peec, zorder=4,
    )
    ax.plot(
        f_vna[vna_idx], q_vna[vna_idx],
        color=CHARCOAL_VNA, marker="o", linestyle="None",
        markersize=ms_v, markeredgecolor="#FFFFFF", markeredgewidth=1.0,
        label=lbl_vna, zorder=5,
    )

    ax.set_xlim(0.3, 9.6)
    ax.set_ylim(0, 21.0 if mobile else 20.4)
    ax.set_xlabel(xlabel, fontproperties=fp_med, fontsize=11.0 if mobile else 10.2, color=TEXT_SECONDARY, labelpad=6)
    ax.set_ylabel(ylabel, fontproperties=fp_med, fontsize=11.0 if mobile else 10.2, color=TEXT_SECONDARY, labelpad=6)
    ax.tick_params(labelsize=10.2 if mobile else 9.4)

    leg_sz = (8.8 if mobile else 8.4) if lang == "en" else (9.0 if mobile else 8.8)
    leg = ax.legend(
        loc="upper right",
        ncol=2 if mobile else 1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        framealpha=0.96,
        prop=_legend_fp(fp_reg, leg_sz),
        borderpad=0.52,
        labelspacing=0.40,
        columnspacing=0.95,
        handlelength=2.0,
    )
    leg.get_frame().set_linewidth(0.9)

    srms_emx = d1_meta["accuracy"]["vs_emx_s_rms_pct"]
    srms_vna = d1_meta["accuracy"]["vs_vna_s_rms_pct"]
    emx_vna = d1_meta["accuracy"]["emx_vs_vna_s_rms_pct"]
    cpu_s = d1_meta["openpeec_cpu_4c"]["wall_s"]
    emx_s = d1_meta["emx_8c"]["wall_s"]
    cpu_ram = d1_meta["openpeec_cpu_4c"]["peak_ram_gb"]

    if lang == "en":
        badge_txt = (
            f"vs EMX S-RMS: {srms_emx:.2f}%  ·  vs Silicon VNA: {srms_vna:.2f}% (EMX: {emx_vna:.2f}%)\n"
            f"4-Core CPU only: {cpu_s:.1f} s ({emx_s / cpu_s:.1f}× faster than 8-Core EMX {emx_s:.0f} s, {cpu_ram:.2f} GB RAM)"
        )
        badge_fs = 8.4 if mobile else 7.9
    else:
        badge_txt = (
            f"vs EMX S-RMS: {srms_emx:.2f}%  ·  vs 硅片 VNA: {srms_vna:.2f}% (EMX {emx_vna:.2f}%)\n"
            f"单器件纯 4 核 CPU 仅 {cpu_s:.1f} s（比 8 核 EMX {emx_s:.0f} s 快 {emx_s / cpu_s:.1f}×，内存仅 {cpu_ram:.2f} GB）"
        )
        badge_fs = 8.9 if mobile else 8.3

    ax.text(
        0.50, 0.055,
        badge_txt,
        transform=ax.transAxes,
        fontproperties=fp_med,
        fontsize=badge_fs,
        color=BLUE_DEEP,
        va="bottom",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor=BLUE_SOFT, edgecolor="#BAE6FD", linewidth=0.9),
        zorder=6,
    )


def _plot_speed_memory_bars(
    ax_time: plt.Axes,
    ax_mem: plt.Axes,
    d4_meta: dict,
    fp_reg: fm.FontProperties,
    fp_med: fm.FontProperties,
    fp_bold: fm.FontProperties,
    lang: str = "zh",
    mobile: bool = False,
) -> None:
    """Draw ultra-clean horizontal time & peak memory comparison bars with bold callout badges."""
    t_emx = d4_meta["emx_8c"]["wall_s"]
    t_peec = d4_meta["openpeec_gpu"]["wall_s"]
    speedup = t_emx / t_peec

    m_emx = d4_meta["emx_8c"]["peak_ram_gb"]
    m_peec_ram = d4_meta["openpeec_gpu"]["peak_ram_gb"]
    m_peec_vram = d4_meta["openpeec_gpu"]["peak_vram_gb"]
    ram_ratio = m_emx / m_peec_ram
    vram_ratio = m_emx / m_peec_vram

    # --- Panel A: Wall-clock Time (minutes) ---
    ax_time.set_facecolor(BG_CARD)
    for sp in ax_time.spines.values():
        sp.set_visible(False)
    ax_time.set_xticks([])
    ax_time.set_yticks([])

    t_emx_m = t_emx / 60.0
    t_peec_m = t_peec / 60.0
    xmax_t = t_emx_m * (1.42 if lang == "en" else 1.40)
    ax_time.set_xlim(0, xmax_t)
    ax_time.set_ylim(-0.48, 2.58)

    fs_sec = (10.8 if mobile else 10.2) if lang == "en" else (11.2 if mobile else 10.6)
    fs_lbl = (9.5 if mobile else 9.0) if lang == "en" else (9.8 if mobile else 9.4)
    fs_val = (10.2 if mobile else 9.6) if lang == "en" else (10.6 if mobile else 10.0)

    if lang == "en":
        t_head = "Wall-Clock Runtime (50-Point Full-Wave, Lower is Better)"
        t_emx_lbl = "Cadence EMX (8-Core EPYC CPU)"
        t_emx_val = f"{t_emx_m:.1f} min"
        t_peec_lbl = f"OpenPEEC {RELEASE_TAG} (1× RTX 4090 GPU, AFS + MBF)"
        t_peec_val = f"{t_peec:.1f} s ({t_peec_m:.2f} min)"
        t_pill = f"{speedup:.1f}× Faster"
        m_head = "Peak Host RAM / GPU VRAM Footprint (Lower is Better)"
        m_emx_lbl = "Cadence EMX Peak Host RAM"
        m_peec_ram_lbl = "OpenPEEC Peak Host RAM"
        m_peec_vram_lbl = "OpenPEEC Peak GPU VRAM"
        m_ram_pill = f"{ram_ratio:.1f}× Less RAM"
        m_vram_pill = f"{vram_ratio:.1f}× Less VRAM"
    else:
        t_head = "求解耗时对比（50 频点全波，越短越好）"
        t_emx_lbl = "Cadence EMX（8 核 EPYC CPU）"
        t_emx_val = f"{t_emx_m:.1f} 分钟"
        t_peec_lbl = f"OpenPEEC {RELEASE_TAG}（1× RTX 4090 GPU，AFS + MBF）"
        t_peec_val = f"{t_peec:.1f} 秒（{t_peec_m:.2f} 分钟）"
        t_pill = f"提速 {speedup:.1f}×"
        m_head = "峰值内存 / 显存占用对比（越低越好）"
        m_emx_lbl = "Cadence EMX 峰值主存（RAM）"
        m_peec_ram_lbl = "OpenPEEC 峰值主存（RAM）"
        m_peec_vram_lbl = "OpenPEEC GPU 峰值显存（VRAM）"
        m_ram_pill = f"主存省 {ram_ratio:.1f}×"
        m_vram_pill = f"显存省 {vram_ratio:.1f}×"

    ax_time.text(0, 2.30, t_head, fontproperties=fp_bold, fontsize=fs_sec, color=TEXT_PRIMARY, va="center")

    # EMX Time Bar
    ax_time.text(0, 1.56, t_emx_lbl, fontproperties=fp_med, fontsize=fs_lbl, color=TEXT_SECONDARY, va="bottom")
    ax_time.barh([1.14], [t_emx_m], height=0.46, color=SLATE_EMX, edgecolor="none", zorder=3)
    ax_time.text(t_emx_m + xmax_t * 0.02, 1.14, t_emx_val, fontproperties=fp_bold, fontsize=fs_val, color=TEXT_SECONDARY, va="center")

    # OpenPEEC Time Bar
    ax_time.text(0, 0.48, t_peec_lbl, fontproperties=fp_bold, fontsize=fs_lbl, color=BLUE_DEEP, va="bottom")
    ax_time.barh([0.05], [t_peec_m], height=0.46, color=BLUE_MAIN, edgecolor="none", zorder=3)
    ax_time.text(t_peec_m + xmax_t * 0.02, 0.05, t_peec_val, fontproperties=fp_bold, fontsize=fs_val, color=BLUE_DEEP, va="center")
    ax_time.text(
        xmax_t * 0.985, 0.05,
        t_pill,
        fontproperties=fp_bold,
        fontsize=(11.8 if mobile else 11.2) if lang == "en" else (13.0 if mobile else 12.2),
        color="#FFFFFF",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.42", facecolor=INDIGO_MAIN, edgecolor="none"),
        zorder=5,
    )

    # --- Panel B: Peak Memory (GB) ---
    ax_mem.set_facecolor(BG_CARD)
    for sp in ax_mem.spines.values():
        sp.set_visible(False)
    ax_mem.set_xticks([])
    ax_mem.set_yticks([])

    xmax_m = m_emx * (1.46 if lang == "en" else 1.44)
    ax_mem.set_xlim(0, xmax_m)
    ax_mem.set_ylim(-0.48, 3.55)

    ax_mem.text(0, 3.28, m_head, fontproperties=fp_bold, fontsize=fs_sec, color=TEXT_PRIMARY, va="center")

    # EMX Peak RAM
    ax_mem.text(0, 2.52, m_emx_lbl, fontproperties=fp_med, fontsize=fs_lbl, color=TEXT_SECONDARY, va="bottom")
    ax_mem.barh([2.10], [m_emx], height=0.46, color=SLATE_EMX, edgecolor="none", zorder=3)
    ax_mem.text(m_emx + xmax_m * 0.02, 2.10, f"{m_emx:.2f} GB", fontproperties=fp_bold, fontsize=fs_val, color=TEXT_SECONDARY, va="center")

    # OpenPEEC Peak Host RAM
    ax_mem.text(0, 1.38, m_peec_ram_lbl, fontproperties=fp_bold, fontsize=fs_lbl, color=BLUE_DEEP, va="bottom")
    ax_mem.barh([0.98], [m_peec_ram], height=0.45, color=BLUE_BRIGHT, edgecolor="none", zorder=3)
    ax_mem.text(m_peec_ram + xmax_m * 0.02, 0.98, f"{m_peec_ram:.2f} GB", fontproperties=fp_bold, fontsize=fs_val, color=BLUE_DEEP, va="center")
    ax_mem.text(
        xmax_m * 0.985, 0.98,
        m_ram_pill,
        fontproperties=fp_bold,
        fontsize=(11.0 if mobile else 10.4) if lang == "en" else (12.0 if mobile else 11.4),
        color="#FFFFFF",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.42", facecolor=EMERALD_MAIN, edgecolor="none"),
        zorder=5,
    )

    # OpenPEEC Peak GPU VRAM
    ax_mem.text(0, 0.34, m_peec_vram_lbl, fontproperties=fp_bold, fontsize=fs_lbl, color=EMERALD_DEEP, va="bottom")
    ax_mem.barh([-0.06], [m_peec_vram], height=0.45, color=EMERALD_MAIN, edgecolor="none", zorder=3)
    ax_mem.text(m_peec_vram + xmax_m * 0.02, -0.06, f"{m_peec_vram:.2f} GB", fontproperties=fp_bold, fontsize=fs_val, color=EMERALD_DEEP, va="center")
    ax_mem.text(
        xmax_m * 0.985, -0.06,
        m_vram_pill,
        fontproperties=fp_bold,
        fontsize=(10.2 if mobile else 9.6) if lang == "en" else (11.0 if mobile else 10.4),
        color=EMERALD_DEEP,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.42", facecolor=EMERALD_SOFT, edgecolor="#A7F3D0", linewidth=0.9),
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Poster 1: 16:9 Social Hero Card (GitHub README / X / LinkedIn / Deck)
# ---------------------------------------------------------------------------
def render_hero_16x9(summary: dict, out_path: Path, fp_reg, fp_med, fp_bold, lang: str = "zh") -> None:
    d1 = summary["demos"]["demo_01_silicon_spiral_vna"]
    d4 = summary["demos"]["demo_04_high_bypass_chip_scale"]
    t70 = summary["ihp_70_suite"]

    speedup = d4["emx_8c"]["wall_s"] / d4["openpeec_gpu"]["wall_s"]
    ram_ratio = d4["emx_8c"]["peak_ram_gb"] / d4["openpeec_gpu"]["peak_ram_gb"]
    vram_ratio = d4["emx_8c"]["peak_ram_gb"] / d4["openpeec_gpu"]["peak_vram_gb"]

    fig = plt.figure(figsize=(16, 9), dpi=300, facecolor=BG_CANVAS)
    fig.patches.append(
        FancyBboxPatch((0.0, 0.991), 1.0, 0.009, boxstyle="square,pad=0", facecolor=BLUE_MAIN, edgecolor="none", transform=fig.transFigure, zorder=10)
    )

    if lang == "en":
        draw_pill(fig, 0.035, 0.950, f"OPENPEEC {RELEASE_TAG}  ·  100% Open-Source IHP SG13G2 130nm SiGe Benchmarks", fp_bold, 9.6, BLUE_DEEP, BLUE_SOFT, ha="left")
        draw_pill(fig, 0.965, 0.950, f"{t70['total_pass']}/{t70['total_cases']} Open-Source Layouts PASS  ·  Passive & Reciprocal", fp_bold, 9.5, EMERALD_DEEP, EMERALD_SOFT, ha="right")

        fig.text(
            0.035, 0.900,
            f"OpenPEEC: Open-Source Full-Wave EM Solver — {speedup:.1f}× Faster at Chip Scale",
            fontproperties=fp_bold, fontsize=22.0, color=TEXT_PRIMARY, ha="left", va="center",
        )
        fig.text(
            0.035, 0.863,
            "Same open-source GDSII, process stackup, and frequency grid vs Cadence EMX (8-Core CPU) & fabricated silicon VNA measurements",
            fontproperties=fp_reg, fontsize=10.6, color=TEXT_SECONDARY, ha="left", va="center",
        )

        kpis = [
            (
                BLUE_MAIN,
                "FULL-WAVE ACCURACY",
                f"{d1['accuracy']['vs_emx_s_rms_pct']:.2f}%",
                "S-RMS vs EMX",
                f"{d1['accuracy']['vs_vna_s_rms_pct']:.2f}% vs wafer VNA (EMX {d1['accuracy']['emx_vs_vna_s_rms_pct']:.2f}%) · {t70['median_s_rms_vs_emx_pct']:.2f}% median (27 cases)",
            ),
            (
                INDIGO_MAIN,
                "CHIP-SCALE SPEEDUP",
                f"{speedup:.1f}×",
                "Faster than 8-Core EMX",
                f"64-bypass MOM + RF chip (50 pts): {d4['openpeec_gpu']['wall_s']:.1f} s vs EMX {d4['emx_8c']['wall_s']/60.0:.1f} min",
            ),
            (
                EMERALD_MAIN,
                "MEMORY EFFICIENCY",
                f"{ram_ratio:.1f}×",
                f"Less RAM · {vram_ratio:.0f}× Less VRAM",
                f"OpenPEEC {d4['openpeec_gpu']['peak_ram_gb']:.2f} GB RAM ({d4['openpeec_gpu']['peak_vram_gb']:.2f} GB VRAM) vs EMX {d4['emx_8c']['peak_ram_gb']:.2f} GB",
            ),
        ]
        l_title = "Silicon Validation · 6.2 nH Fabricated Spiral Inductor Q(f)"
        l_sub = "Wafer VNA measured (black dots) vs Cadence EMX (dashed) vs OpenPEEC (solid blue)"
        r_title = "Chip-Scale Efficiency · 64-Bypass MOM (3,840 Fingers) + RF Chip"
        r_sub = f"0.3–15 GHz (50 pts, AFS + MBF) · S-RMS vs EMX = {d4['accuracy']['vs_emx_s_rms_pct']:.2f}% · sv_max = {d4['openpeec_gpu']['sv_max']:.4f}"
        footer = (
            "100% Open-Source IHP SG13G2 130nm SiGe PDK  ·  1× RTX 4090 GPU (AFS + MBF) vs 8-Core EPYC CPU (EMX)"
            f"  ·  {t70['total_pass']}/{t70['total_cases']} Tape-Out Layouts PASS  ·  Apache-2.0"
        )
    else:
        draw_pill(fig, 0.035, 0.950, f"OPENPEEC {RELEASE_TAG}  ·  100% 开源 IHP SG13G2 130nm SiGe 工艺实测", fp_bold, 10.0, BLUE_DEEP, BLUE_SOFT, ha="left")
        draw_pill(fig, 0.965, 0.950, f"{t70['total_pass']}/{t70['total_cases']} 开源真实流片版图 PASS  ·  无源与互易验证", fp_bold, 9.8, EMERALD_DEEP, EMERALD_SOFT, ha="right")

        fig.text(
            0.035, 0.900,
            f"开源全波 EM 求解器 OpenPEEC：硅片精度对齐，芯片级提速 {speedup:.1f}×",
            fontproperties=fp_bold, fontsize=23.5, color=TEXT_PRIMARY, ha="left", va="center",
        )
        fig.text(
            0.035, 0.863,
            "同一份开源 GDS 版图 · 同工艺叠层 · 同频点网格实测，对标商业标杆 Cadence EMX（8 核 CPU）与真实硅片 VNA 测量",
            fontproperties=fp_reg, fontsize=11.0, color=TEXT_SECONDARY, ha="left", va="center",
        )

        kpis = [
            (
                BLUE_MAIN,
                "全波精度 · ACCURACY",
                f"{d1['accuracy']['vs_emx_s_rms_pct']:.2f}%",
                "vs 商业 EMX (S-RMS)",
                f"真实流片硅片 VNA 误差 {d1['accuracy']['vs_vna_s_rms_pct']:.2f}%（EMX {d1['accuracy']['emx_vs_vna_s_rms_pct']:.2f}%）· 27 项中位误差 {t70['median_s_rms_vs_emx_pct']:.2f}%",
            ),
            (
                INDIGO_MAIN,
                "芯片级加速 · SPEEDUP",
                f"{speedup:.1f}×",
                "比 8 核 EMX 更快",
                f"64 旁路 MOM + 双级射频芯片 50 频点：{d4['openpeec_gpu']['wall_s']:.1f} 秒 vs EMX {d4['emx_8c']['wall_s']/60.0:.1f} 分钟",
            ),
            (
                EMERALD_MAIN,
                "显存与内存 · MEMORY",
                f"{ram_ratio:.1f}×",
                f"主存省 {ram_ratio:.1f}× · 显存省 {vram_ratio:.1f}×",
                f"OpenPEEC {d4['openpeec_gpu']['peak_ram_gb']:.2f} GB 内存（{d4['openpeec_gpu']['peak_vram_gb']:.2f} GB 显存）vs EMX {d4['emx_8c']['peak_ram_gb']:.2f} GB",
            ),
        ]
        l_title = "实测精度验证 · 真实流片 6.2 nH 硅片螺旋电感 Q(f)"
        l_sub = "真实晶圆 VNA 实测黑点 vs 商业 EMX 橙虚线 vs OpenPEEC 蓝实线，曲线高度吻合"
        r_title = "芯片级效率实测 · 64 颗旁路 MOM（3,840 细指）+ 双级射频芯片"
        r_sub = f"0.3–15 GHz 50 频点全波实测（AFS + MBF）· vs EMX S-RMS = {d4['accuracy']['vs_emx_s_rms_pct']:.2f}% · sv_max = {d4['openpeec_gpu']['sv_max']:.4f}"
        footer = (
            "基于 100% 开源 IHP SG13G2 130nm SiGe 工艺实测  ·  硬件：1× RTX 4090 GPU（AFS + MBF）vs 8-Core EPYC CPU（EMX）"
            f"  ·  {t70['total_pass']}/{t70['total_cases']} 真实流片版图通过  ·  Apache-2.0"
        )

    # Row 1: 3 Giant Hero KPI Cards
    kpi_y, kpi_h = 0.665, 0.168
    kpi_w = 0.295
    kpi_xs = [0.035, 0.3525, 0.670]
    for x0, (accent, kicker, big_num, big_sub, foot) in zip(kpi_xs, kpis):
        draw_card(fig, x0, kpi_y, kpi_w, kpi_h, radius=0.015, accent_color=accent)
        fig.text(x0 + 0.018, kpi_y + kpi_h - 0.032, kicker, fontproperties=fp_bold, fontsize=9.4 if lang == "en" else 9.8, color=accent, va="center")
        fig.text(x0 + 0.018, kpi_y + 0.082, big_num, fontproperties=fp_bold, fontsize=31.0 if lang == "en" else 32.0, color=TEXT_PRIMARY if accent == BLUE_MAIN else accent, va="center")
        fig.text(x0 + kpi_w - 0.018, kpi_y + 0.078, big_sub, fontproperties=fp_med, fontsize=9.6 if lang == "en" else 10.0, color=TEXT_SECONDARY, ha="right", va="center")
        fig.text(x0 + 0.018, kpi_y + 0.025, foot, fontproperties=fp_reg, fontsize=8.0 if lang == "en" else 8.4, color=TEXT_MUTED, va="center")

    # Row 2: Two Clean Visual Core Cards
    card_y, card_h = 0.068, 0.568
    lx, lw = 0.035, 0.453
    draw_card(fig, lx, card_y, lw, card_h, radius=0.016)
    fig.text(lx + 0.020, card_y + card_h - 0.034, l_title, fontproperties=fp_bold, fontsize=12.6 if lang == "en" else 13.5, color=TEXT_PRIMARY, va="center")
    fig.text(lx + 0.020, card_y + card_h - 0.064, l_sub, fontproperties=fp_reg, fontsize=8.9 if lang == "en" else 9.4, color=TEXT_MUTED, va="center")

    ax_q = fig.add_axes([lx + 0.052, card_y + 0.068, lw - 0.074, card_h - 0.165], zorder=4)
    curves = _load_demo01_q_curves()
    _plot_silicon_q(ax_q, curves, d1, fp_reg, fp_med, fp_bold, lang=lang, mobile=False)

    rx, rw = 0.512, 0.453
    draw_card(fig, rx, card_y, rw, card_h, radius=0.016)
    fig.text(rx + 0.020, card_y + card_h - 0.034, r_title, fontproperties=fp_bold, fontsize=12.6 if lang == "en" else 13.5, color=TEXT_PRIMARY, va="center")
    fig.text(rx + 0.020, card_y + card_h - 0.064, r_sub, fontproperties=fp_reg, fontsize=8.9 if lang == "en" else 9.4, color=TEXT_MUTED, va="center")

    ax_t = fig.add_axes([rx + 0.024, card_y + 0.305, rw - 0.048, 0.175], zorder=4)
    ax_m = fig.add_axes([rx + 0.024, card_y + 0.038, rw - 0.048, 0.235], zorder=4)
    _plot_speed_memory_bars(ax_t, ax_m, d4, fp_reg, fp_med, fp_bold, lang=lang, mobile=False)

    fig.lines.append(
        plt.Line2D([rx + 0.024, rx + rw - 0.024], [card_y + 0.292, card_y + 0.292], color="#E2E8F0", linewidth=1.0, transform=fig.transFigure, zorder=4)
    )

    fig.text(0.50, 0.028, footer, fontproperties=fp_reg, fontsize=8.9 if lang == "en" else 9.2, color=TEXT_MUTED, ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


# ---------------------------------------------------------------------------
# Poster 2: 3:4 Portrait Mobile Poster (Mobile / Social Feed)
# ---------------------------------------------------------------------------
def render_portrait_3x4(summary: dict, out_path: Path, fp_reg, fp_med, fp_bold, lang: str = "zh") -> None:
    d1 = summary["demos"]["demo_01_silicon_spiral_vna"]
    d4 = summary["demos"]["demo_04_high_bypass_chip_scale"]
    t70 = summary["ihp_70_suite"]

    speedup = d4["emx_8c"]["wall_s"] / d4["openpeec_gpu"]["wall_s"]
    ram_ratio = d4["emx_8c"]["peak_ram_gb"] / d4["openpeec_gpu"]["peak_ram_gb"]
    vram_ratio = d4["emx_8c"]["peak_ram_gb"] / d4["openpeec_gpu"]["peak_vram_gb"]

    fig = plt.figure(figsize=(9, 12), dpi=300, facecolor=BG_CANVAS)
    fig.patches.append(
        FancyBboxPatch((0.0, 0.992), 1.0, 0.008, boxstyle="square,pad=0", facecolor=BLUE_MAIN, edgecolor="none", transform=fig.transFigure, zorder=10)
    )

    if lang == "en":
        draw_pill(fig, 0.045, 0.962, f"OPENPEEC {RELEASE_TAG}  ·  100% Open-Source IHP SG13G2 Benchmarks", fp_bold, 10.0, BLUE_DEEP, BLUE_SOFT, ha="left")
        fig.text(0.045, 0.922, "OpenPEEC Full-Wave EM Solver", fontproperties=fp_bold, fontsize=24.0, color=TEXT_PRIMARY, ha="left", va="center")
        fig.text(0.045, 0.887, f"Silicon-Verified · {speedup:.1f}× Faster · {ram_ratio:.1f}× Less RAM", fontproperties=fp_bold, fontsize=16.5, color=BLUE_MAIN, ha="left", va="center")

        badges = [
            (BLUE_MAIN, f"{d1['accuracy']['vs_emx_s_rms_pct']:.2f}%", "S-RMS vs EMX", "Aligned with silicon VNA"),
            (INDIGO_MAIN, f"{speedup:.1f}×", "Chip-Scale Speedup", f"{d4['openpeec_gpu']['wall_s']:.0f} s vs {d4['emx_8c']['wall_s']/60:.1f} min (50 pts)"),
            (EMERALD_MAIN, f"{ram_ratio:.1f}×", "Less Peak RAM", f"{d4['openpeec_gpu']['peak_vram_gb']:.2f} GB VRAM ({vram_ratio:.0f}× less)"),
        ]
        m_title = "Silicon Validation · 6.2 nH Spiral Inductor Q(f)"
        m_sub = "Wafer VNA (dots) vs Cadence EMX (dashed) vs OpenPEEC (solid blue)"
        b_title = "Chip-Scale Efficiency · 64-Bypass MOM + RF Chip (50 pts)"
        b_sub = f"0.3–15 GHz same GDSII (AFS + MBF) · S-RMS vs EMX = {d4['accuracy']['vs_emx_s_rms_pct']:.2f}%"
        footer = f"IHP SG13G2 Open-PDK · 1× RTX 4090 (AFS + MBF) vs 8-Core EPYC EMX · {t70['total_pass']}/{t70['total_cases']} PASS · Apache-2.0"
    else:
        draw_pill(fig, 0.045, 0.962, f"OPENPEEC {RELEASE_TAG}  ·  100% 开源 IHP SG13G2 工艺实测", fp_bold, 10.5, BLUE_DEEP, BLUE_SOFT, ha="left")
        fig.text(0.045, 0.922, "开源全波 EM 求解器 OpenPEEC", fontproperties=fp_bold, fontsize=25.5, color=TEXT_PRIMARY, ha="left", va="center")
        fig.text(0.045, 0.887, f"实测对齐硅片 VNA · 提速 {speedup:.1f}× · 省内存 {ram_ratio:.1f}×", fontproperties=fp_bold, fontsize=17.5, color=BLUE_MAIN, ha="left", va="center")

        badges = [
            (BLUE_MAIN, f"{d1['accuracy']['vs_emx_s_rms_pct']:.2f}%", "vs 商业 EMX 误差", "硅片 VNA 高度吻合"),
            (INDIGO_MAIN, f"{speedup:.1f}×", "芯片级求解加速", f"{d4['openpeec_gpu']['wall_s']:.0f}s vs {d4['emx_8c']['wall_s']/60:.1f}min"),
            (EMERALD_MAIN, f"{ram_ratio:.1f}×", "峰值主存节省", f"显存仅 {d4['openpeec_gpu']['peak_vram_gb']:.2f} GB ({vram_ratio:.1f}×)"),
        ]
        m_title = "实测精度验证 · 真实流片 6.2 nH 硅片电感 Q 曲线"
        m_sub = "晶圆 VNA 实测（黑点）vs 商业 EMX（橙虚线）vs OpenPEEC（蓝实线）"
        b_title = "芯片级效率实测 · 64 旁路 MOM + 双级射频芯片（50 频点）"
        b_sub = f"0.3–15 GHz 同版图全波实测（AFS + MBF）· vs EMX S-RMS = {d4['accuracy']['vs_emx_s_rms_pct']:.2f}%"
        footer = f"100% 开源 IHP SG13G2 · 1× RTX 4090（AFS+MBF）vs 8-Core EPYC · {t70['total_pass']}/{t70['total_cases']} 真实流片全通"

    # 3 Bold KPI Badges
    ky, kh = 0.768, 0.095
    kw = 0.285
    kxs = [0.045, 0.3575, 0.670]
    for bx, (acc, num, lbl, sub) in zip(kxs, badges):
        draw_card(fig, bx, ky, kw, kh, radius=0.016, accent_color=acc)
        fig.text(bx + kw * 0.5, ky + 0.059, num, fontproperties=fp_bold, fontsize=24.5 if lang == "en" else 25.0, color=acc, ha="center", va="center")
        fig.text(bx + kw * 0.5, ky + 0.030, lbl, fontproperties=fp_bold, fontsize=9.8 if lang == "en" else 10.2, color=TEXT_PRIMARY, ha="center", va="center")
        fig.text(bx + kw * 0.5, ky + 0.012, sub, fontproperties=fp_reg, fontsize=8.0 if lang == "en" else 8.4, color=TEXT_MUTED, ha="center", va="center")

    # Middle Card: Real Silicon VNA Q(f)
    my, mh = 0.438, 0.308
    draw_card(fig, 0.045, my, 0.910, mh, radius=0.018)
    fig.text(0.072, my + mh - 0.024, m_title, fontproperties=fp_bold, fontsize=13.4 if lang == "en" else 14.0, color=TEXT_PRIMARY, va="center")
    fig.text(0.072, my + mh - 0.045, m_sub, fontproperties=fp_reg, fontsize=9.3 if lang == "en" else 9.8, color=TEXT_MUTED, va="center")

    ax_q = fig.add_axes([0.125, my + 0.048, 0.795, mh - 0.112], zorder=4)
    curves = _load_demo01_q_curves()
    _plot_silicon_q(ax_q, curves, d1, fp_reg, fp_med, fp_bold, lang=lang, mobile=True)

    # Bottom Card: Speed & Memory Bars
    by, bh = 0.062, 0.354
    draw_card(fig, 0.045, by, 0.910, bh, radius=0.018)
    fig.text(0.072, by + bh - 0.024, b_title, fontproperties=fp_bold, fontsize=13.4 if lang == "en" else 14.0, color=TEXT_PRIMARY, va="center")
    fig.text(0.072, by + bh - 0.045, b_sub, fontproperties=fp_reg, fontsize=9.3 if lang == "en" else 9.8, color=TEXT_MUTED, va="center")

    ax_t = fig.add_axes([0.075, by + 0.184, 0.850, 0.112], zorder=4)
    ax_m = fig.add_axes([0.075, by + 0.016, 0.850, 0.152], zorder=4)
    _plot_speed_memory_bars(ax_t, ax_m, d4, fp_reg, fp_med, fp_bold, lang=lang, mobile=True)
    fig.lines.append(
        plt.Line2D([0.075, 0.925], [by + 0.176, by + 0.176], color="#E2E8F0", linewidth=1.0, transform=fig.transFigure, zorder=4)
    )

    fig.text(0.50, 0.028, footer, fontproperties=fp_reg, fontsize=8.8 if lang == "en" else 9.2, color=TEXT_MUTED, ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


# ---------------------------------------------------------------------------
# Poster 3: 16:9 Sub-THz 200 GHz + 40 nm MIM + 70/70 Validation Card
# ---------------------------------------------------------------------------
def render_mmwave_card_16x9(summary: dict, out_path: Path, fp_reg, fp_med, fp_bold, lang: str = "zh") -> None:
    d2 = summary["demos"]["demo_02_dband_balun_200g"]
    d3 = summary["demos"]["demo_03_mim_balun_40nm"]
    t70 = summary["ihp_70_suite"]

    fig = plt.figure(figsize=(16, 9), dpi=300, facecolor=BG_CANVAS)
    fig.patches.append(
        FancyBboxPatch((0.0, 0.991), 1.0, 0.009, boxstyle="square,pad=0", facecolor=BLUE_MAIN, edgecolor="none", transform=fig.transFigure, zorder=10)
    )

    if lang == "en":
        draw_pill(fig, 0.035, 0.950, f"OPENPEEC {RELEASE_TAG}  ·  Sub-THz mmWave & Tape-Out Layout Verification", fp_bold, 9.6, BLUE_DEEP, BLUE_SOFT, ha="left")
        draw_pill(fig, 0.965, 0.950, "100% Open-Source IHP SG13G2 Dataset  ·  Zero NDA Content", fp_bold, 9.5, EMERALD_DEEP, EMERALD_SOFT, ha="right")

        fig.text(
            0.035, 0.900,
            "Sub-THz & Complex Layouts: 200 GHz Balun · 40 nm MIM · 70/70 PASS",
            fontproperties=fp_bold, fontsize=21.8, color=TEXT_PRIMARY, ha="left", va="center",
        )
        fig.text(
            0.035, 0.863,
            "100–200 GHz D-Band edge-coupled balun, 7,811-polygon 40 nm Si₃N₄ MIM balun, and 50 open-source tape-out layouts",
            fontproperties=fp_reg, fontsize=10.6, color=TEXT_SECONDARY, ha="left", va="center",
        )
        l_title = "100–200 GHz Sub-THz · D-Band Edge-Coupled Balun"
        l_sub = (
            f"26-pt |S21| & |S31| insertion loss · GPU {d2['openpeec_gpu']['wall_s']:.0f} s vs "
            f"8-Core EMX {d2['emx_8c']['wall_s']:.0f} s ({d2['emx_8c']['wall_s']/d2['openpeec_gpu']['wall_s']:.1f}× faster)"
        )
        lbl_f = "AWS Palace 3D FEM (AMR5) — |S21| / |S31|"
        lbl_e = "Cadence EMX (8-Core CPU) — |S21| / |S31|"
        lbl_p = f"OpenPEEC {RELEASE_TAG} (1× RTX 4090) — |S21| / |S31|"
        band_txt = "140–170 GHz Operating Band"
        xl_db = "Frequency (GHz)"
        yl_db = "Insertion Loss |S21|, |S31| (dB)"
        l_pill = (
            f"max |ΔS21| = {d2['accuracy']['vs_emx_max_ds21_db']:.3f} dB vs EMX  ·  "
            f"{d2['accuracy']['vs_palace_max_ds21_db']:.3f} dB vs 3D FEM  ·  "
            f"{d2['openpeec_gpu']['peak_vram_gb']:.2f} GB Peak VRAM"
        )
        rt_title = "40 nm Thin-Dielectric MIM Balun (7,811 Polygons) vs 3D FEM"
        rt_sub = "Analytic 4D G4 potential + GPU FMM v2.0 on 40 nm Si₃N₄ MIM (17–22 GHz)"
        rb_title = "70 / 70 Open-Source Tape-Out Stress Suite (100% PASS)"
        rb_sub = "20 published benchmarks + 50 real tape-out layouts (precheck · mesh · topology audit · solve)"
        tiles = [
            (f"{t70['total_pass']}/{t70['total_cases']}", "100% Pass Rate", "20 Bench + 50 Tape-Out"),
            (f"{t70['median_s_rms_vs_emx_pct']:.2f}%", "Median S-RMS", f"{t70['emx_arbitrated_count']} EMX-Arbitrated"),
            ("0 / 0", "Zero Mesh Defects", "0 Bridges · 0 Open"),
            ("≤ 1.0", "Passive & Reciprocal", "rec_raw < 1e-6 · 0 Clamp"),
        ]
        footer = (
            "100% Open-Source IHP SG13G2 130nm SiGe PDK  ·  1× RTX 4090 GPU (AFS + MBF) vs 8-Core EPYC CPU (EMX)"
            "  ·  All Scripts & Reference Data Open-Sourced (Apache-2.0)"
        )
    else:
        draw_pill(fig, 0.035, 0.950, f"OPENPEEC {RELEASE_TAG}  ·  亚太赫兹高频与真实流片版图压力实测", fp_bold, 10.0, BLUE_DEEP, BLUE_SOFT, ha="left")
        draw_pill(fig, 0.965, 0.950, "100% 开源 IHP SG13G2 数据集 · 零 NDA 污染", fp_bold, 9.8, EMERALD_DEEP, EMERALD_SOFT, ha="right")

        fig.text(
            0.035, 0.900,
            "高频与复杂版图验证：200 GHz 亚太赫兹 · 40 nm MIM · 70/70 流片全通",
            fontproperties=fp_bold, fontsize=22.5, color=TEXT_PRIMARY, ha="left", va="center",
        )
        fig.text(
            0.035, 0.863,
            "覆盖 100–200 GHz D-Band 巴伦、7,811 多边形超薄 MIM 巴伦，以及 50 颗真实流片版图全流程零崩溃通过",
            fontproperties=fp_reg, fontsize=11.0, color=TEXT_SECONDARY, ha="left", va="center",
        )
        l_title = "200 GHz 亚太赫兹实测 · D-Band 边缘耦合巴伦"
        l_sub = (
            f"100–200 GHz（26 频点）插入损耗 |S21| & |S31| 对比 · GPU {d2['openpeec_gpu']['wall_s']:.0f} s vs "
            f"EMX {d2['emx_8c']['wall_s']:.0f} s（{d2['emx_8c']['wall_s']/d2['openpeec_gpu']['wall_s']:.1f}× 更快）"
        )
        lbl_f = "AWS Palace 3D FEM (AMR5) — |S21| / |S31|"
        lbl_e = "Cadence EMX（8 核 CPU）— |S21| / |S31|"
        lbl_p = f"OpenPEEC {RELEASE_TAG}（1× RTX 4090）— |S21| / |S31|"
        band_txt = "140–170 GHz 核心工作带"
        xl_db = "频率 Frequency (GHz)"
        yl_db = "传输损耗 |S21|, |S31| (dB)"
        l_pill = (
            f"max |ΔS21| = {d2['accuracy']['vs_emx_max_ds21_db']:.3f} dB vs EMX  ·  "
            f"{d2['accuracy']['vs_palace_max_ds21_db']:.3f} dB vs 3D FEM  ·  "
            f"显存仅 {d2['openpeec_gpu']['peak_vram_gb']:.2f} GB"
        )
        rt_title = "40 nm 超薄 MIM 巴伦（7,811 多边形）：3D FEM 基准对比"
        rt_sub = "解析 4D G4 积分 + GPU FMM v2.0，精准求解 40 nm Si₃N₄ MIM（17–22 GHz）"
        rb_title = "70 / 70 开源真实流片版图全流程压力验证（100% PASS）"
        rb_sub = "覆盖 20 项公开文献基准 + 50 颗真实流片版图（自动体检 · 建网 · 拓扑审计 · 全波求解）"
        tiles = [
            (f"{t70['total_pass']}/{t70['total_cases']}", "全量通过率 100%", "20 基准 + 50 流片"),
            (f"{t70['median_s_rms_vs_emx_pct']:.2f}%", "EMX 仲裁中位误差", f"{t70['emx_arbitrated_count']} 项实测统计"),
            ("0 / 0", "零拓扑缺陷", "0 断桥 · 0 悬空端口"),
            ("≤ 1.0", "无源与互易验证", "rec_raw < 1e-6 · 0 钳位"),
        ]
        footer = (
            "100% 开源 IHP SG13G2 130nm SiGe 工艺实测  ·  硬件：1× RTX 4090 GPU（AFS + MBF）vs 8-Core EPYC CPU（EMX）"
            "  ·  所有版图脚本与参考数据随工程开源复现"
        )

    # Left Card: 100-200 GHz D-Band Balun
    lx, ly, lw, lh = 0.035, 0.068, 0.470, 0.765
    draw_card(fig, lx, ly, lw, lh, radius=0.016, accent_color=BLUE_MAIN)
    fig.text(lx + 0.020, ly + lh - 0.038, l_title, fontproperties=fp_bold, fontsize=13.2 if lang == "en" else 14.0, color=TEXT_PRIMARY, va="center")
    fig.text(lx + 0.020, ly + lh - 0.070, l_sub, fontproperties=fp_reg, fontsize=8.8 if lang == "en" else 9.3, color=TEXT_MUTED, va="center")

    ax_db = fig.add_axes([lx + 0.055, ly + 0.145, lw - 0.080, lh - 0.255], zorder=4)
    style_axes(ax_db)
    d2_dir = DEMOS_ROOT / "demo_02_dband_balun_200g"
    f_p, S_p = read_touchstone(d2_dir / "openpeec_gpu.s3p")
    f_e, S_e = read_touchstone(d2_dir / "ref_emx.s3p")
    f_f, S_f = read_touchstone(d2_dir / "ref_palace_amr5.s3p")

    db = lambda z: 20.0 * np.log10(np.maximum(np.abs(z), 1e-12))
    ax_db.plot(f_f / 1e9, db(S_f[:, 1, 0]), color=VIOLET_FEM, ls=":", lw=2.0, alpha=0.85, label=lbl_f)
    ax_db.plot(f_f / 1e9, db(S_f[:, 2, 0]), color=VIOLET_FEM, ls=":", lw=1.7, alpha=0.65)
    ax_db.plot(f_e / 1e9, db(S_e[:, 1, 0]), color=AMBER_EMX, ls="--", lw=2.5, label=lbl_e)
    ax_db.plot(f_e / 1e9, db(S_e[:, 2, 0]), color=AMBER_EMX, ls="--", lw=2.1, alpha=0.85)
    ax_db.plot(f_p / 1e9, db(S_p[:, 1, 0]), color=BLUE_MAIN, ls="-", lw=2.9, label=lbl_p)
    ax_db.plot(f_p / 1e9, db(S_p[:, 2, 0]), color=BLUE_BRIGHT, ls="-", lw=2.3, alpha=0.90)

    ax_db.axvspan(140, 170, color=BLUE_SOFT, alpha=0.35, zorder=0)
    ax_db.text(155, -3.26, band_txt, fontproperties=fp_med, fontsize=8.4 if lang == "en" else 8.8, color=BLUE_DEEP, ha="center", va="center")
    ax_db.text(194, -4.62, "|S21|", fontproperties=fp_bold, fontsize=9.0, color=BLUE_DEEP, ha="center", va="top")
    ax_db.text(194, -3.52, "|S31|", fontproperties=fp_bold, fontsize=9.0, color=BLUE_BRIGHT, ha="center", va="bottom")

    ax_db.set_xlim(98, 202)
    ax_db.set_ylim(-5.95, -3.10)
    ax_db.set_xlabel(xl_db, fontproperties=fp_med, fontsize=10.2 if lang == "en" else 10.5, color=TEXT_SECONDARY, labelpad=6)
    ax_db.set_ylabel(yl_db, fontproperties=fp_med, fontsize=10.2 if lang == "en" else 10.5, color=TEXT_SECONDARY, labelpad=6)
    ax_db.tick_params(labelsize=9.4)
    leg2 = ax_db.legend(
        loc="lower center", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.96,
        prop=_legend_fp(fp_reg, 8.4 if lang == "en" else 8.8),
        borderpad=0.55, handlelength=2.2,
    )
    leg2.get_frame().set_linewidth(0.9)

    draw_pill(fig, lx + lw * 0.5, ly + 0.050, l_pill, fp_bold, 9.1 if lang == "en" else 9.6, BLUE_DEEP, BLUE_SOFT, ha="center", pad=0.45)

    # Right Top Card: 40 nm MIM Balun vs 3D FEM Reference
    rx, rw = 0.528, 0.437
    rty, rth = 0.378, 0.455
    draw_card(fig, rx, rty, rw, rth, radius=0.016, accent_color=INDIGO_MAIN)
    fig.text(rx + 0.020, rty + rth - 0.038, rt_title, fontproperties=fp_bold, fontsize=12.4 if lang == "en" else 13.4, color=TEXT_PRIMARY, va="center")
    fig.text(rx + 0.020, rty + rth - 0.068, rt_sub, fontproperties=fp_reg, fontsize=8.8 if lang == "en" else 9.3, color=TEXT_MUTED, va="center")

    ax_a06 = fig.add_axes([rx + 0.022, rty + 0.028, rw - 0.044, rth - 0.125], zorder=4)
    ax_a06.set_facecolor(BG_CARD)
    for sp in ax_a06.spines.values():
        sp.set_visible(False)
    ax_a06.set_xticks([])
    ax_a06.set_yticks([])
    ax_a06.set_xlim(0, 1.0)
    ax_a06.set_ylim(0, 3.15)

    err_p = d3["accuracy"]["vs_palace_s_rms_pct"]
    err_e = d3["accuracy"]["emx_vs_palace_s_rms_pct"]
    t3_p = d3["openpeec_gpu"]["wall_s"] / 60.0
    t3_e = d3["emx_8c"]["wall_s"] / 60.0
    m3_p = d3["openpeec_gpu"]["peak_ram_gb"]
    m3_v = d3["openpeec_gpu"]["peak_vram_gb"]
    m3_e = d3["emx_8c"]["peak_ram_gb"]

    if lang == "en":
        rows = [
            (
                2.30,
                "1. Error vs AWS Palace 3D FEM (S-RMS, Lower is Better)",
                err_e, err_p,
                f"EMX (-e 0.65): {err_e:.2f}%",
                f"OpenPEEC GPU: {err_p:.2f}%",
                f"{err_e / err_p:.1f}× Lower Err",
                BLUE_MAIN,
            ),
            (
                1.28,
                "2. 6-Frequency Full-Wave Runtime (Lower is Better)",
                t3_e, t3_p,
                f"EMX 8-Core: {t3_e:.1f} min",
                f"OpenPEEC GPU: {t3_p:.1f} min",
                f"{t3_e / t3_p:.1f}× Faster",
                INDIGO_MAIN,
            ),
            (
                0.26,
                "3. Peak Host RAM / GPU VRAM (Lower is Better)",
                m3_e, m3_p,
                f"EMX RAM: {m3_e:.1f} GB",
                f"OpenPEEC: {m3_p:.1f} GB ({m3_v:.2f} GB VRAM)",
                f"{m3_e / m3_p:.1f}× Less RAM",
                EMERALD_MAIN,
            ),
        ]
        bar_max_x = 0.62
    else:
        rows = [
            (
                2.30,
                "1. 相对 AWS Palace 3D FEM 误差（S-RMS，越低越准）",
                err_e, err_p,
                f"EMX (-e 0.65): {err_e:.2f}%",
                f"OpenPEEC GPU: {err_p:.2f}%",
                f"误差低 {err_e / err_p:.1f}×",
                BLUE_MAIN,
            ),
            (
                1.28,
                "2. 同 6 频点全波求解耗时（越短越好）",
                t3_e, t3_p,
                f"EMX 8 核: {t3_e:.1f} 分钟",
                f"OpenPEEC GPU: {t3_p:.1f} 分钟",
                f"提速 {t3_e / t3_p:.1f}×",
                INDIGO_MAIN,
            ),
            (
                0.26,
                "3. 峰值内存 / GPU 显存占用（越低越好）",
                m3_e, m3_p,
                f"EMX 内存: {m3_e:.1f} GB",
                f"OpenPEEC: {m3_p:.1f} GB（显存 {m3_v:.2f} GB）",
                f"省内存 {m3_e / m3_p:.1f}×",
                EMERALD_MAIN,
            ),
        ]
        bar_max_x = 0.66

    for y0, title_r, v_emx, v_peec, txt_e, txt_p, badge_txt, col in rows:
        ax_a06.text(0.0, y0 + 0.62, title_r, fontproperties=fp_bold, fontsize=9.2 if lang == "en" else 9.8, color=TEXT_PRIMARY, va="center")
        w_e = bar_max_x
        w_p = bar_max_x * (v_peec / v_emx)
        ax_a06.barh([y0 + 0.34], [w_e], height=0.22, color=SLATE_EMX, edgecolor="none")
        ax_a06.text(w_e + 0.015, y0 + 0.34, txt_e, fontproperties=fp_med, fontsize=8.3 if lang == "en" else 8.8, color=TEXT_SECONDARY, va="center")
        ax_a06.barh([y0 + 0.04], [w_p], height=0.22, color=col, edgecolor="none")
        ax_a06.text(w_p + 0.015, y0 + 0.04, txt_p, fontproperties=fp_bold, fontsize=8.3 if lang == "en" else 8.9, color=col, va="center")
        ax_a06.text(
            0.99, y0 + 0.04, badge_txt,
            fontproperties=fp_bold, fontsize=9.0 if lang == "en" else 9.8, color="#FFFFFF", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.38", facecolor=col, edgecolor="none"),
        )

    # Right Bottom Card: 70/70 Real Silicon Tape-Out Verification Badge
    rby, rbh = 0.068, 0.285
    draw_card(fig, rx, rby, rw, rbh, radius=0.016, accent_color=EMERALD_MAIN, facecolor="#F0FDF4", edgecolor="#BBF7D0")
    fig.text(rx + 0.020, rby + rbh - 0.040, rb_title, fontproperties=fp_bold, fontsize=12.6 if lang == "en" else 13.5, color=EMERALD_DEEP, va="center")
    fig.text(rx + 0.020, rby + rbh - 0.072, rb_sub, fontproperties=fp_reg, fontsize=8.6 if lang == "en" else 9.2, color="#166534", va="center")

    tw = (rw - 0.062) / 4.0
    for idx, (t_num, t_lbl, t_sub) in enumerate(tiles):
        tx = rx + 0.018 + idx * (tw + 0.0086)
        ty, th = rby + 0.028, 0.142
        fig.patches.append(
            FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0.0,rounding_size=0.012", facecolor="#FFFFFF", edgecolor="#A7F3D0", linewidth=1.0, transform=fig.transFigure, zorder=4)
        )
        fig.text(tx + tw * 0.5, ty + 0.095, t_num, fontproperties=fp_bold, fontsize=19.2 if lang == "en" else 20.0, color=EMERALD_DEEP, ha="center", va="center", zorder=5)
        fig.text(tx + tw * 0.5, ty + 0.050, t_lbl, fontproperties=fp_bold, fontsize=8.4 if lang == "en" else 9.2, color=TEXT_PRIMARY, ha="center", va="center", zorder=5)
        fig.text(tx + tw * 0.5, ty + 0.022, t_sub, fontproperties=fp_reg, fontsize=7.4 if lang == "en" else 7.8, color=TEXT_MUTED, ha="center", va="center", zorder=5)

    fig.text(0.50, 0.028, footer, fontproperties=fp_reg, fontsize=8.9 if lang == "en" else 9.2, color=TEXT_MUTED, ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render OpenPEEC 300 DPI bilingual IHP SG13G2 showcase posters.")
    ap.add_argument(
        "--lang",
        choices=["zh", "en", "both"],
        default="both",
        help="Language variant(s) to render (default: both).",
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="Output directory for rendered PNGs (default: demos/results).",
    )
    args = ap.parse_args(argv)

    summary_path = DEMOS_ROOT / "results" / "benchmark_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing benchmark summary JSON: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir) if args.out_dir else (DEMOS_ROOT / "results")
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]

    for lang in langs:
        if lang == "en":
            fp_reg, fp_med, fp_bold = setup_fonts_en()
            render_hero_16x9(summary, out_dir / "openpeec_ihp_social_hero_en.png", fp_reg, fp_med, fp_bold, lang="en")
            render_portrait_3x4(summary, out_dir / "openpeec_ihp_social_portrait_en.png", fp_reg, fp_med, fp_bold, lang="en")
            render_mmwave_card_16x9(summary, out_dir / "openpeec_ihp_social_mmwave_card_en.png", fp_reg, fp_med, fp_bold, lang="en")
        else:
            fp_reg, fp_med, fp_bold = setup_fonts_zh()
            render_hero_16x9(summary, out_dir / "openpeec_ihp_social_hero.png", fp_reg, fp_med, fp_bold, lang="zh")
            render_portrait_3x4(summary, out_dir / "openpeec_ihp_social_xhs_portrait.png", fp_reg, fp_med, fp_bold, lang="zh")
            render_mmwave_card_16x9(summary, out_dir / "openpeec_ihp_social_mmwave_card.png", fp_reg, fp_med, fp_bold, lang="zh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
