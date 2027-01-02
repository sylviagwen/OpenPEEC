"""
Unified Command-Line Interface for OpenPEEC v0.7.5.

Subcommands:
  openpeec doctor              Environment, kernel ABI, GPU/CPU, and 1-second physics self-test
  openpeec version             Print version and active runtime backend
  openpeec check <gds> ...     Fast pre-simulation layout health check (1-2 s)
  openpeec run   <gds> ...     Unified EM solver (Dense / H-ACA / FMM v2.0 + Passive AFS)
  openpeec examples            Show bundled Apache-2.0 IHP SG13G2 examples & quick commands
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

__VERSION__ = "0.7.5"


class OpenPEECUserError(Exception):
    """User-facing error with clear bilingual message and actionable fix hint (no traceback)."""

    def __init__(self, message: str, hint: str = "", exit_code: int = 2):
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.exit_code = int(exit_code)


# ---------------------------------------------------------------------------
# Pre-import Runtime Environment & Safety Guards (Threads, Device, Disk /)
# ---------------------------------------------------------------------------
_AUTO_TMP_DIRS: List[str] = []


def _cleanup_auto_tmps() -> None:
    for d in _AUTO_TMP_DIRS:
        try:
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


atexit.register(_cleanup_auto_tmps)


def _root_disk_pct() -> Tuple[float, float]:
    """Return (used_percent, free_gb) for root filesystem '/'."""
    try:
        st = os.statvfs("/")
        tot = st.f_blocks * st.f_frsize
        avail = st.f_bavail * st.f_frsize
        used = tot - (st.f_bfree * st.f_frsize)
        pct = (100.0 * used / tot) if tot > 0 else 0.0
        return round(pct, 1), round(avail / (1024.0 ** 3), 2)
    except Exception:
        return 0.0, 999.0


def _same_fs(path_a: str, path_b: str) -> bool:
    try:
        return os.stat(path_a).st_dev == os.stat(path_b).st_dev
    except Exception:
        return False


def _enforce_root_disk_guard(out_path: Optional[str] = None, quiet: bool = False) -> Optional[str]:
    """
    If '/' usage >= 92% and TMPDIR / CUPY_CACHE_DIR resides on '/', automatically
    redirect temp & kernel cache to /dev/shm (or beside output dir) with atexit cleanup.
    """
    pct, _ = _root_disk_pct()
    if pct < 92.0:
        return None
    cur_tmp = os.environ.get("TMPDIR") or tempfile.gettempdir()
    redirected = None
    if _same_fs(cur_tmp, "/"):
        user = os.environ.get("USER") or f"u{os.getuid()}"
        base = None
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                st_shm = os.statvfs("/dev/shm")
                if (st_shm.f_bavail * st_shm.f_frsize) > 2 * (1024 ** 3):
                    base = "/dev/shm"
            except Exception:
                base = None
        if base is None and out_path:
            odir = os.path.dirname(os.path.abspath(out_path))
            if os.path.isdir(odir) and os.access(odir, os.W_OK) and not _same_fs(odir, "/"):
                base = odir
        if base is not None:
            tdir = os.path.join(base, f"openpeec_tmp_{user}_{os.getpid()}")
            os.makedirs(tdir, mode=0o700, exist_ok=True)
            os.environ["TMPDIR"] = tdir
            os.environ["TEMP"] = tdir
            os.environ["TMP"] = tdir
            tempfile.tempdir = tdir
            _AUTO_TMP_DIRS.append(tdir)
            redirected = tdir
    # Also protect CuPy NVRTC cache from writing onto nearly-full '/'
    cupy_cache = os.environ.get("CUPY_CACHE_DIR")
    if not cupy_cache and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        user = os.environ.get("USER") or f"u{os.getuid()}"
        cdir = os.path.join("/dev/shm", f"openpeec_cupy_{user}")
        try:
            os.makedirs(cdir, mode=0o700, exist_ok=True)
            os.environ["CUPY_CACHE_DIR"] = cdir
        except Exception:
            pass
    if redirected and not quiet:
        print(
            f"[Safety Guard] 根分区 '/' 使用率 {pct:.1f}% >= 92%，已自动将临时目录改道至 {redirected}（退出自动清理）。",
            flush=True,
        )
    return redirected


def _default_polite_threads() -> int:
    ncpu = os.cpu_count() or 4
    if ncpu <= 32:
        return min(4, ncpu)
    if ncpu >= 64:
        return 8
    return 4


def _probe_nvidia_gpu_fast() -> Optional[Dict[str, Any]]:
    """Fast nvidia-smi check before importing CuPy (avoids init errors on low-VRAM or CPU nodes)."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=3, text=True,
        ).strip().splitlines()
        if not out:
            return None
        parts = [x.strip() for x in out[0].split(",")]
        if len(parts) < 4:
            return None
        return {
            "name": parts[0],
            "temp_c": float(parts[1]),
            "free_gb": float(parts[2]) / 1024.0,
            "total_gb": float(parts[3]) / 1024.0,
        }
    except Exception:
        return None


def _configure_runtime_env(
    device: str = "auto",
    threads: Optional[int] = None,
    out_path: Optional[str] = None,
    quiet: bool = False,
) -> int:
    """Configure thread limits, GPU/CPU backend selection, and disk guards BEFORE importing openpeec."""
    _enforce_root_disk_guard(out_path=out_path, quiet=quiet)

    ncpu = os.cpu_count() or 4
    eff_threads = int(threads) if (threads is not None and threads > 0) else _default_polite_threads()
    if eff_threads > ncpu:
        eff_threads = ncpu
    os.environ["OMP_NUM_THREADS"] = str(eff_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    dev = (device or "auto").lower()
    if dev == "cpu":
        os.environ["OPENPEEC_FORCE_CPU"] = "1"
    elif dev == "gpu":
        os.environ["OPENPEEC_FORCE_CPU"] = "0"
        gpu_info = _probe_nvidia_gpu_fast()
        if gpu_info is None:
            raise OpenPEECUserError(
                "已指定 `--device gpu`，但当前服务器未检测到可用 NVIDIA GPU。",
                hint="请改用 `--device auto` 或 `--device cpu`，或切换到支持 NVIDIA CUDA 的 GPU 节点运行。",
            )
    else:
        # auto: check if GPU exists with >= 1.5 GB free VRAM; otherwise smoothly fall back to CPU
        gpu_info = _probe_nvidia_gpu_fast()
        if gpu_info is None:
            os.environ["OPENPEEC_FORCE_CPU"] = "1"
        elif gpu_info["free_gb"] < 1.5:
            os.environ["OPENPEEC_FORCE_CPU"] = "1"
            if not quiet:
                print(
                    f"[Device] 检测到 GPU ({gpu_info['name']}) 空闲显存仅 {gpu_info['free_gb']:.2f} GB (< 1.5 GB)，自动平滑切换至 CPU OpenMP 模式。",
                    flush=True,
                )
        else:
            os.environ["OPENPEEC_FORCE_CPU"] = "0"
            if gpu_info["temp_c"] >= 82.0 and not quiet:
                print(
                    f"[Thermal Warning] GPU 当前温度 {gpu_info['temp_c']:.1f}°C >= 82°C，请注意服务器散热或稍后再跑大任务！",
                    flush=True,
                )
    return eff_threads


# ---------------------------------------------------------------------------
# Frequency, Port, and GDS Helpers
# ---------------------------------------------------------------------------
def _parse_single_freq_hz(token: str, default_unit: str = "G") -> float:
    s = token.strip().upper()
    if not s:
        raise OpenPEECUserError(f"频率参数格式无效：'{token}'", hint="示例：--freq 0:90:1 或 --freq 0.1,1,10,50,90")
    # Ordered suffix matching: full SI suffixes first (THZ/GHZ/MHZ/KHZ/HZ),
    # then shorthand (T/G/M/K); explicit HZ strictly uses multiplier 1.0 (never default_unit)!
    suffix_mults = (
        ("THZ", 1e12),
        ("GHZ", 1e9),
        ("MHZ", 1e6),
        ("KHZ", 1e3),
        ("HZ", 1.0),
        ("T", 1e12),
        ("G", 1e9),
        ("M", 1e6),
        ("K", 1e3),
    )
    default_mult_map = {
        "": 1.0, "HZ": 1.0,
        "K": 1e3, "KHZ": 1e3,
        "M": 1e6, "MHZ": 1e6,
        "G": 1e9, "GHZ": 1e9,
        "T": 1e12, "THZ": 1e12,
    }
    mult: Optional[float] = None
    num_s = s
    for suf, mval in suffix_mults:
        if s.endswith(suf):
            cand = s[:-len(suf)].strip()
            if cand:
                num_s = cand
                mult = mval
                break
    if mult is None:
        mult = default_mult_map.get((default_unit or "").strip().upper(), 1e9)
    try:
        val = float(num_s) * mult
    except ValueError:
        raise OpenPEECUserError(
            f"无法解析频率值：'{token}'",
            hint="支持单位 Hz/kHz/MHz/GHz/THz（或 K/M/G/T；省略单位默认 GHz），例如 `--freq 0:50:1` 或 `--freq 1Hz:10Hz:1Hz`。",
        )
    if val < 0.0 or not math.isfinite(val):
        raise OpenPEECUserError(f"频率不能为负数或非有限数：{token}")
    return val


def parse_freq_args(
    freq_spec: Optional[str],
    fmin: Optional[float],
    fmax: Optional[float],
    nfreq: Optional[int],
) -> Tuple[Any, str]:
    """
    Parse CLI frequency arguments into sorted unique numpy float64 Hz array.
    Supports:
      - --freq 0:90:1           (start:stop:step in GHz -> 0, 1, ..., 90 GHz)
      - --freq 0:90G:1G         (explicit units)
      - --freq 0.1,1,10,50,90   (comma list in GHz)
      - --fmin 0 --fmax 50 --nfreq 51
      - Default (if all omitted): 0:50:1 GHz (51 points)
    """
    import numpy as np

    if freq_spec and (fmin is not None or fmax is not None or nfreq is not None):
        raise OpenPEECUserError(
            "不能同时指定 `--freq` 与 `--fmin/--fmax/--nfreq`。",
            hint="请二选一，例如 `--freq 0:50:1` 或 `--fmin 0 --fmax 50 --nfreq 51`。",
        )

    if freq_spec:
        spec = freq_spec.strip()
        if ":" in spec and "," not in spec:
            parts = spec.split(":")
            if len(parts) != 3:
                raise OpenPEECUserError(
                    f"`--freq {spec}` 区间语法应为 start:stop:step（3 段）。",
                    hint="示例：`--freq 0:90:1`（0 到 90 GHz，步进 1 GHz）或 `--freq 1:50:0.5`。",
                )
            f0 = _parse_single_freq_hz(parts[0], "G")
            f1 = _parse_single_freq_hz(parts[1], "G")
            step = _parse_single_freq_hz(parts[2], "G")
            if step <= 0.0:
                raise OpenPEECUserError(f"频率步进必须 > 0：{parts[2]}")
            if f1 < f0:
                raise OpenPEECUserError(f"终止频率 ({parts[1]}) 必须 >= 起始频率 ({parts[0]})。")
            n_steps = int(math.floor((f1 - f0) / step + 1e-9))
            if n_steps + 1 > 20001:
                raise OpenPEECUserError(f"频点数过多 ({n_steps + 1})，请增大步进（如 `--freq 0:90:0.5`）。")
            freqs = f0 + np.arange(n_steps + 1, dtype=np.float64) * step
            if len(freqs) == 0 or abs(freqs[-1] - f1) > 1e-6 * step:
                if len(freqs) == 0 or freqs[-1] < f1 - 1e-6 * step:
                    freqs = np.append(freqs, f1)
            if len(freqs) > 20001:
                raise OpenPEECUserError(f"频点数过多 ({len(freqs)})，请增大步进（如 `--freq 0:90:0.5`）。")
            desc = f"{freqs[0]/1e9:g}–{freqs[-1]/1e9:g} GHz (step={step/1e9:g} GHz, {len(freqs)} pts)"
            return np.ascontiguousarray(freqs, dtype=np.float64), desc
        else:
            # Support comma-separated list (and even mixed ranges like 0.1,1:10:1)
            vals: List[float] = []
            for tok in spec.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if ":" in tok:
                    sub, _ = parse_freq_args(tok, None, None, None)
                    vals.extend(float(x) for x in sub)
                else:
                    vals.append(_parse_single_freq_hz(tok, "G"))
            if not vals:
                raise OpenPEECUserError(f"`--freq {spec}` 未解析到任何有效频点。")
            freqs = np.unique(np.asarray(vals, dtype=np.float64))
            desc = f"{freqs[0]/1e9:g}–{freqs[-1]/1e9:g} GHz (list, {len(freqs)} pts)"
            return freqs, desc

    if fmin is not None or fmax is not None or nfreq is not None:
        lo = 0.0 if fmin is None else float(fmin)
        hi = 50.0 if fmax is None else float(fmax)
        nf = 51 if nfreq is None else int(nfreq)
        if lo < 0.0 or hi < lo or nf < 1:
            raise OpenPEECUserError(
                f"无效的频段参数：fmin={lo} GHz, fmax={hi} GHz, nfreq={nf}",
                hint="请确保 0 <= fmin <= fmax 且 nfreq >= 1。",
            )
        freqs = np.linspace(lo * 1e9, hi * 1e9, nf, dtype=np.float64)
        desc = f"{lo:g}–{hi:g} GHz (linspace, {nf} pts)"
        return freqs, desc

    # Explicit default when omitted: 0:50:1 GHz
    freqs = np.arange(0.0, 50.0 + 1e-9, 1.0, dtype=np.float64) * 1e9
    return freqs, "0–50 GHz (default 0:50:1 GHz, 51 pts)"


def parse_cli_port_specs(port_args: Optional[List[str]], ports_str: Optional[List[str]]) -> Optional[List[str]]:
    """
    Parse repeatable `-p/--port` and `--ports` arguments into port spec list.
    Supports:
      - `-p p1=RFIN:GND -p p2=RFOUT:GND`
      - `-p P1=RFIN:GN,GS` (multi-pin ground reference preserved intact!)
      - `--ports "P1=P1_S:P1_G,P2=P2_S:P2_G"` or `--ports "P1=P1_S:P1_G;P2=P2_S:P2_G"`
    """
    raw_items: List[str] = []
    for item in (port_args or []):
        raw_items.append(item.strip())
    for item in (ports_str or []):
        s = item.strip()
        if not s:
            continue
        # Split on semicolon or whitespace first
        chunks = [c.strip() for c in re.split(r"[;\s]+", s) if c.strip()]
        for ch in chunks:
            # Split comma-separated `NAME=...` entries without breaking `P1=IN:GN,GS`
            if ch.count("=") >= 2:
                sub = re.split(r",(?=[A-Za-z0-9_.\-]+=)", ch)
                raw_items.extend(x.strip() for x in sub if x.strip())
            else:
                raw_items.append(ch)
    out = [x for x in raw_items if x]
    return out if out else None


def _natural_sort_key(text: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _validate_and_load_inputs(
    gds_path: str,
    proc_path: str,
    def_files: Optional[List[str]],
    top_cell: Optional[str],
):
    """Validate file paths, load GDS & .proc, and resolve top cell with ambiguity detection."""
    import gdstk
    from .stackup import load_process

    if not os.path.isfile(gds_path):
        raise OpenPEECUserError(
            f"找不到输入 GDS 文件：{gds_path}",
            hint="请检查文件路径是否正确，或运行 `openpeec examples` 查看内置开源示例。",
        )
    if not os.path.isfile(proc_path):
        raise OpenPEECUserError(
            f"找不到工艺栈 .proc 文件：{proc_path}",
            hint="请通过 `--proc <path/to/process.proc>` 指定有效的纯文本 .proc 文件。",
        )
    for df in (def_files or []):
        if not os.path.isfile(df):
            raise OpenPEECUserError(f"找不到 definitions 文件：{df}")

    try:
        lib = gdstk.read_gds(gds_path)
    except Exception as exc:
        raise OpenPEECUserError(
            f"GDS 文件无法读取或已损坏：{gds_path} ({exc})",
            hint="请确认文件为标准 GDSII 格式且导出完整（非空文件或 OASIS 格式）。",
        )
    if not lib.cells:
        raise OpenPEECUserError(
            f"GDS 文件不包含任何 Cell：{gds_path}",
            hint="请检查版图导出选项。",
        )

    # Resolve top cell (strict ambiguity check when multiple non-empty top cells exist)
    cell_by_name = {c.name: c for c in lib.cells}
    if top_cell:
        if top_cell not in cell_by_name:
            tops = [c.name for c in lib.top_level()] or [c.name for c in lib.cells[:10]]
            raise OpenPEECUserError(
                f"GDS 中未找到指定的顶层 Cell：'{top_cell}'",
                hint=f"当前 GDS 候选顶层 Cell：{', '.join(tops[:12])}。请使用 `--top <CellName>` 指定。",
            )
        chosen = cell_by_name[top_cell]
    else:
        tops = lib.top_level()
        if not tops:
            chosen = lib.cells[0]
        elif len(tops) == 1:
            chosen = tops[0]
        else:
            # Filter out totally empty orphan cells (0 polys, 0 refs, 0 labels)
            non_empty = [c for c in tops if (len(c.polygons) + len(c.references) + len(c.labels)) > 0]
            if len(non_empty) == 1:
                chosen = non_empty[0]
            else:
                cands = non_empty if non_empty else tops
                cand_desc = ", ".join(
                    f"{c.name} (polys={len(c.polygons)}, refs={len(c.references)}, labels={len(c.labels)})"
                    for c in cands[:10]
                )
                raise OpenPEECUserError(
                    f"GDS 中存在 {len(cands)} 个候选顶层 Cell，无法自动唯一确定。",
                    hint=f"候选顶层：{cand_desc}\n请通过 `--top <CellName>` 显式指定目标顶层 Cell。",
                )

    try:
        pdk_lbl = os.path.splitext(os.path.basename(proc_path))[0]
        pp = load_process(pdk_lbl, proc_path, def_files=def_files or [])
    except Exception as exc:
        raise OpenPEECUserError(
            f"无法解析 .proc 工艺文件：{proc_path} ({exc})",
            hint="请确认该文件为纯文本 .proc 格式（非二进制/加密文件），必要时配合 `--definitions-file`。",
        )
    if not pp.conductors:
        raise OpenPEECUserError(
            f".proc 文件中未解析到任何金属导体层：{proc_path}",
            hint="请检查 .proc 中的 `define` 与 `conductor` 语法。",
        )

    return lib, chosen, pp


def _collect_gds_labels_with_layers(top_cell, pp, unit_to_um: float = 1.0) -> Dict[str, Dict[str, Any]]:
    """Collect text labels in top cell (plus 1-level refs if top has none) mapped to .proc layer names."""
    cond_l_to_name: Dict[int, str] = {}
    cond_ldt_to_name: Dict[Tuple[int, int], str] = {}
    for c in pp.conductors.values():
        cond_ldt_to_name[(int(c.gds_layer), int(c.gds_datatype))] = c.name
        cond_l_to_name.setdefault(int(c.gds_layer), c.name)
    # Also support standard +100 pin layers
    for c in pp.conductors.values():
        if getattr(c, "is_metal_like", True) and 10 <= c.gds_layer <= 90:
            cond_l_to_name.setdefault(int(c.gds_layer) + 100, c.name)

    def _layer_label(layer: int, tt: int) -> str:
        if (layer, tt) in cond_ldt_to_name:
            return cond_ldt_to_name[(layer, tt)]
        if (layer, 0) in cond_ldt_to_name:
            return cond_ldt_to_name[(layer, 0)]
        if layer in cond_l_to_name:
            return cond_l_to_name[layer]
        return f"L{layer}T{tt}"

    out: Dict[str, Dict[str, Any]] = {}
    labels = list(top_cell.labels)
    if not labels:
        try:
            labels = list(top_cell.get_labels(depth=2))
        except Exception:
            labels = []
    for lb in labels:
        txt = (lb.text or "").strip()
        if not txt:
            continue
        if txt not in out:
            out[txt] = {
                "name": txt,
                "xy_um": (round(float(lb.origin[0]) * unit_to_um, 2), round(float(lb.origin[1]) * unit_to_um, 2)),
                "layer_num": int(lb.layer),
                "texttype": int(lb.texttype),
                "layer_name": _layer_label(int(lb.layer), int(lb.texttype)),
            }
    return out


def _infer_auto_ports(label_map: Dict[str, Dict[str, Any]]) -> Tuple[List[str], str]:
    """
    When --ports / -p is omitted, infer clean port specs from GDS labels:
      1. If labels cleanly follow paired `<base>_S` & `<base>_G` (or `<base>_SIG` & `<base>_GND`),
         automatically pair them as `<base>=<base>_S:<base>_G` (natural sorted).
      2. Otherwise, create single-ended ports for all labels in natural sort order.
    """
    names = sorted(label_map.keys(), key=_natural_sort_key)
    if not names:
        return [], "none"

    # Check exact *_S / *_G pairing (e.g. P1_S + P1_G, P2_S + P2_G)
    s_bases = {}
    g_bases = {}
    other = []
    for nm in names:
        m_s = re.match(r"^(.+?)(?:_S|_SIG)$", nm, flags=re.IGNORECASE)
        m_g = re.match(r"^(.+?)(?:_G|_GND)$", nm, flags=re.IGNORECASE)
        if m_s:
            s_bases[m_s.group(1)] = nm
        elif m_g:
            g_bases[m_g.group(1)] = nm
        else:
            other.append(nm)

    if s_bases and set(s_bases.keys()) == set(g_bases.keys()) and not other:
        specs = []
        for base in sorted(s_bases.keys(), key=_natural_sort_key):
            specs.append(f"{base}={s_bases[base]}:{g_bases[base]}")
        return specs, "auto_paired_sg"

    return [f"{nm}={nm}" for nm in names], "auto_single_ended"


def _format_port_table(
    port_defs: List[str],
    label_map: Dict[str, Dict[str, Any]],
    z0: float,
    source_note: str = "",
) -> str:
    """Format a clear pre-solve Port Index <-> Label <-> Layer <-> Reference Ground table."""
    hdr = f"=== 端口映射表 / Port Table ({len(port_defs)} ports, Z0 = {z0:g} Ohm) ==="
    if source_note:
        hdr += f"\n  [{source_note}]"
    lines = [
        hdr,
        f"  {'#':>2s} | {'Port':<12s} | {'Signal Pin(s)':<18s} | {'Ref Ground':<18s} | {'Metal Layer(s)'}",
        "  " + "-" * 78,
    ]
    for idx, raw in enumerate(port_defs, 1):
        s = raw.strip()
        if "=" in s:
            pname, rhs = s.split("=", 1)
            pname = pname.strip()
        else:
            rhs = s
            pname = s.split(":", 1)[0].strip()
        if ":" in rhs:
            pos_s, ref_s = rhs.split(":", 1)
            pos_pins = [x.strip() for x in pos_s.split(",") if x.strip()]
            ref_pins = [x.strip() for x in ref_s.split(",") if x.strip()]
        else:
            pos_pins = [x.strip() for x in rhs.split(",") if x.strip()]
            ref_pins = []
        pos_layers = [label_map.get(p, {}).get("layer_name", "?") for p in pos_pins]
        ref_layers = [label_map.get(p, {}).get("layer_name", "?") for p in ref_pins]
        ref_disp = ",".join(ref_pins) if ref_pins else "<Global GND>"
        lay_disp = ",".join(pos_layers) + (f" : {','.join(ref_layers)}" if ref_layers else "")
        lines.append(
            f"  {idx:>2d} | {pname:<12s} | {','.join(pos_pins):<18s} | {ref_disp:<18s} | {lay_disp}"
        )
    return "\n".join(lines)


def _estimate_resources(n_mna: int, n_freqs: int, route: str, has_gpu: bool, use_afs: bool) -> Tuple[str, str]:
    """Return human-readable (mem_estimate, time_estimate) strings."""
    eff_f = min(n_freqs, 10) if (use_afs and n_freqs >= 12) else n_freqs
    if route == "dense":
        # Rough upper bound from matrix sizes (nf ~ 0.5*n_mna, np ~ 0.25*n_mna)
        nf_est = max(1, int(0.5 * n_mna))
        mem_gb = max(0.05, (nf_est * nf_est * 16.0 * 3.0) / 1e9)
        per_f = max(0.05, (n_mna / 12000.0) ** 2.4 * (0.35 if has_gpu else 2.2))
    elif route == "fmm":
        mem_gb = max(0.15, (n_mna / 100000.0) * 1.2)
        per_f = max(0.4, (n_mna / 50000.0) * 3.5)
    else:  # haca / fullchip
        mem_gb = max(0.10, (n_mna / 50000.0) * 1.5)
        per_f = max(0.3, (n_mna / 30000.0) * (1.8 if has_gpu else 10.0))
    tot_s = max(0.5, per_f * max(1, eff_f))
    mem_tag = "VRAM" if has_gpu else "RAM"
    mem_str = f"~{mem_gb:.2f} GB {mem_tag}"
    time_str = f"~{tot_s:.0f} s" if tot_s < 120 else f"~{tot_s/60.0:.1f} min"
    return mem_str, time_str


# ---------------------------------------------------------------------------
# Subcommand 1: version & doctor
# ---------------------------------------------------------------------------
def cmd_version(_args: argparse.Namespace) -> int:
    from . import __version__, HAS_CUPY, detect_abi_tag
    dev = "CUDA GPU" if HAS_CUPY else "CPU OpenMP"
    print(f"OpenPEEC {__version__} ({dev} | ABI={detect_abi_tag()} | Python {sys.version.split()[0]})")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    import platform
    import numpy as np
    import scipy
    import gdstk

    _configure_runtime_env(device=args.device, threads=args.threads, quiet=True)
    from . import __version__, HAS_CUPY, device_summary, kernel_status, detect_abi_tag
    from ._kernels import detect_glibc_version

    if (args.device or "").lower() == "gpu" and not HAS_CUPY:
        raise OpenPEECUserError(
            "已指定 `--device gpu`，但当前 Python 环境的 CuPy/CUDA 运行时不可用（禁止静默回退 CPU）。",
            hint="请确认在支持 CUDA/CuPy 的虚拟环境中运行，或改用 `--device auto` / `--device cpu`。",
            exit_code=2,
        )

    dinfo = device_summary()
    kstat = kernel_status()
    root_pct, root_free = _root_disk_pct()
    glibc_maj, glibc_min = detect_glibc_version()
    host = socket.gethostname()
    pkg_dir = os.path.dirname(os.path.abspath(__file__))

    print(f"=== OpenPEEC {__version__} Environment Doctor ===", flush=True)
    print(f"  Host       : {host} ({platform.system()} {platform.machine()}, glibc {glibc_maj}.{glibc_min}, ABI={detect_abi_tag()})", flush=True)
    print(f"  Package    : {pkg_dir}", flush=True)
    print(f"  Python     : {sys.version.split()[0]} ({sys.executable})", flush=True)
    print(f"  Libraries  : numpy={np.__version__}, scipy={scipy.__version__}, gdstk={gdstk.__version__}", flush=True)
    print(f"  CPU / RAM  : {dinfo['cpu_cores']} cores (OMP={os.environ.get('OMP_NUM_THREADS')}, BLAS=1) | RAM free {dinfo['ram_avail_gb']:.1f} / {dinfo['ram_total_gb']:.1f} GB", flush=True)
    disk_note = " [SHM temp guard ACTIVE]" if root_pct >= 92.0 else ""
    print(f"  Root Disk  : '/' used {root_pct:.1f}% ({root_free:.1f} GB free){disk_note}", flush=True)
    if HAS_CUPY:
        t_str = f", temp={dinfo['gpu_temp_c']:.0f}°C" if dinfo["gpu_temp_c"] is not None else ""
        print(
            f"  GPU / CUDA : {dinfo['gpu_name']} | VRAM free {dinfo['vram_free_gb']:.2f} / {dinfo['vram_total_gb']:.2f} GB"
            f" | CuPy {dinfo['cupy_version']} (CUDA {dinfo['cuda_runtime']}){t_str}",
            flush=True,
        )
    else:
        print("  GPU / CUDA : None / CPU-only OpenMP mode (Dense & H-ACA active; FMM requires an NVIDIA CUDA GPU)", flush=True)

    print("  C++ Kernels:", flush=True)
    all_k_ok = True
    for kname, ks in kstat.items():
        tag = "OK  " if ks["loaded"] else "FAIL"
        if not ks["loaded"]:
            all_k_ok = False
        detail = ks["path"] if ks["loaded"] else (ks["error"] or "missing")
        abi_s = f" (ABI v{ks['abi_version']})" if ks.get("abi_version") is not None else ""
        print(f"    [{tag}] {kname:<14s} -> {detail}{abi_s}", flush=True)

    if not all_k_ok:
        print("[FAIL] C++ 内核未全部就绪，请检查 prebuilt 目录或运行 `bash openpeec/kernels/build.sh`。", flush=True)
        return 1

    # Built-in ~1-second matrix assembly + passivity/reciprocity physics self-test
    print("  Self-Test  : Running 2-port microstrip full-wave assembly & passivity check (1 & 20 GHz)...", flush=True)
    t0 = time.perf_counter()
    try:
        from .green import DielectricLayer, NLayerGreen
        from .mesher import ArbFilament, SurfacePanel
        from .solver_dense import GPUFullWaveBackend

        # Minimal 2-layer dielectric stackup: 180 um Si (eps=11.9, sigma=2 S/m) + 15 um SiO2 (eps=4.1) + air
        diel = [
            DielectricLayer(0.0, 180e-6, 180e-6, 11.9, 2.0, 0.0),
            DielectricLayer(180e-6, 195e-6, 15e-6, 4.1, 0.0, 0.0),
            DielectricLayer(195e-6, float("inf"), float("inf"), 1.0, 0.0, 0.0),
        ]
        green = NLayerGreen(diel, bottom_bc="PEC")
        z_m = 190e-6
        w_m, t_m, seg_l = 5e-6, 2e-6, 25e-6
        sigma_m = 3.0e7
        nodes_xyz = np.array([[i * seg_l, 0.0, z_m] for i in range(4)], dtype=np.float64)
        ux = np.array([1.0, 0.0, 0.0])
        uy = np.array([0.0, 1.0, 0.0])
        fils = [
            ArbFilament(
                n0=i, n1=i + 1, p0=nodes_xyz[i], p1=nodes_xyz[i + 1],
                u_vec=ux, v_vec=uy, length=seg_l, width=w_m, thickness=t_m,
                resistance=seg_l / (sigma_m * w_m * t_m), sigma=sigma_m,
                is_via=False, is_tb_surf=True, is_side_surf=True,
            )
            for i in range(3)
        ]
        panels = []
        for i in range(4):
            lu = seg_l * (0.5 if i in (0, 3) else 1.0)
            cx = nodes_xyz[i, 0] + (0.25 * seg_l if i == 0 else (-0.25 * seg_l if i == 3 else 0.0))
            for dz in (-0.5 * t_m, 0.5 * t_m):
                panels.append(SurfacePanel(
                    idx=len(panels), node_idx=i,
                    center=np.array([cx, 0.0, z_m + dz]),
                    u_vec=ux, v_vec=uy, len_u=lu, len_v=w_m,
                    area=lu * w_m, z_level=z_m + dz, is_vertical=False,
                ))
        mesh = {
            "n_nodes": 4, "nodes_xyz": nodes_xyz,
            "port_nodes": {"P1": 0, "P2": 3},
            "filaments": fils, "panels": panels,
        }
        freqs = np.array([1e9, 20e9], dtype=np.float64)
        backend = GPUFullWaveBackend(mesh, green, z0=50.0, green_workers=2, port_defs=["P1=P1", "P2=P2"])
        S = backend.solve_batch(freqs)
        sv_max = max(float(np.max(np.linalg.svd(S[k], compute_uv=False))) for k in range(2))
        rec_max = max(float(np.max(np.abs(S[k] - S[k].T))) for k in range(2))
        # Extract series inductance at 1 GHz from 2-port Z-matrix
        I2 = np.eye(2, dtype=np.complex128)
        Z1 = 50.0 * np.linalg.solve(I2 - S[0], I2 + S[0])
        L_nh = float((Z1[0, 0] - Z1[0, 1]).imag / (2.0 * np.pi * 1e9)) * 1e9
        dt = time.perf_counter() - t0
        ok = (sv_max <= 1.00001) and (rec_max <= 1e-10) and np.all(np.isfinite(S)) and (0.01 < L_nh < 0.3)
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] Self-test finished in {dt:.2f} s | backend={'GPU' if HAS_CUPY else 'CPU'} | "
            f"sv_max={sv_max:.6f} | rec_max={rec_max:.1e} | L_1GHz={L_nh:.4f} nH",
            flush=True,
        )
        if not ok:
            return 1
    except Exception as exc:
        print(f"  [FAIL] Self-test raised error: {exc}", flush=True)
        if args.debug:
            traceback.print_exc()
        return 1

    print(f"[OK] OpenPEEC {__version__} is healthy and ready to use on {host}!", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: check
# ---------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace) -> int:
    _configure_runtime_env(device="cpu", threads=args.threads, quiet=True)
    lib, top, pp = _validate_and_load_inputs(args.gds, args.proc, args.definitions_file, args.top)
    unit_to_um = float(lib.unit) / 1e-6
    port_specs = parse_cli_port_specs(args.port, args.ports)
    label_map = _collect_gds_labels_with_layers(top, pp, unit_to_um=unit_to_um)

    from .precheck import precheck
    from .router import inspect_gds

    rep = precheck(
        args.gds, pp, ports=port_specs, cell_name=top.name,
        def_files=args.definitions_file or [],
        out_clean_gds=args.clean_gds, verbose=False,
        gds_lib=lib,
    )
    info = inspect_gds(
        args.gds, pp, cell_name=top.name, port_defs=port_specs,
        gds_lib=lib,
    )

    # Estimate target engine & resources (reflecting actual host GPU availability via nvidia-smi)
    gpu_info = _probe_nvidia_gpu_fast()
    has_gpu = gpu_info is not None and gpu_info["free_gb"] >= 1.5
    est_dofs = int(info["est_dofs"])
    rec_route = info["recommended_mode"]
    if rec_route == "haca" and est_dofs >= 80000 and has_gpu:
        rec_route = "fmm"
    mem_est, time_est = _estimate_resources(est_dofs, 51, rec_route, has_gpu, use_afs=True)

    lsum = rep.layer_summary or {}
    m_conds = lsum.get("matched_conductors", {})
    m_vias = lsum.get("matched_vias", {})
    unmatched = lsum.get("unmatched_layers", {})
    raw_vias = int(lsum.get("raw_via_count", 0))

    print(f"=== OpenPEEC {__VERSION__} 版图体检报告 / Layout Precheck [{rep.status}] ({rep.elapsed_s:.2f} s) ===", flush=True)
    print(f"  GDS 文件    : {os.path.abspath(args.gds)}", flush=True)
    print(f"  顶层 Cell   : {rep.top_cell} (cells={rep.n_cells}, depth={rep.max_depth}, polys={rep.n_polygons_expanded:,})", flush=True)
    if rep.bbox_um:
        w_um = rep.bbox_um[2] - rep.bbox_um[0]
        h_um = rep.bbox_um[3] - rep.bbox_um[1]
        print(f"  版图尺寸    : {w_um:.1f} × {h_um:.1f} um  bbox={rep.bbox_um}", flush=True)
    print(f"  工艺文件    : {os.path.abspath(args.proc)}", flush=True)
    print(f"  [1] 图层匹配 : 金属层 {len(m_conds)} 层 ({', '.join(list(m_conds.keys())[:8]) or '无'}) | "
          f"过孔层 {len(m_vias)} 层 | 原始过孔数 {raw_vias:,}", flush=True)
    if unmatched:
        top_unm = ", ".join(f"{k}({v:,})" for k, v in list(unmatched.items())[:6])
        print(f"      未映射层 : {top_unm}（非金属辅助层/未在 .proc 中定义）", flush=True)
    n_ok_p = sum(1 for p in rep.ports_checked if p.status == "OK")
    print(f"  [2] 端口扫描 : 标签 {len(label_map)} 个 | 已校验端口 {len(rep.ports_checked)} (OK={n_ok_p}, 浮空/异常={len(rep.floating_ports)})", flush=True)
    if rep.floating_ports:
        for fp in rep.floating_ports[:12]:
            print(
                f"      [!] 浮空端口 {fp.name} @ ({fp.xy_um[0]:.2f}, {fp.xy_um[1]:.2f}) um "
                f"on {fp.layer_name} (vias={fp.n_connecting_vias}, 缺失={fp.missing_vias}) -> {fp.recommendation}",
                flush=True,
            )
    print(f"  [3] 有源/电阻: 疑似未扣管子 {rep.active_devices['n_instances']} 个 ({rep.active_devices['n_polygons']:,} polys) | "
          f"多晶硅电阻 {rep.poly_resistors['n_instances']} 个 ({rep.poly_resistors['n_polygons']:,} polys)", flush=True)
    if rep.active_devices["cells"]:
        print(f"      管子单元 : {dict(list(rep.active_devices['cells'].items())[:8])}", flush=True)
    if rep.poly_resistors["cells"]:
        print(f"      电阻单元 : {dict(list(rep.poly_resistors['cells'].items())[:8])}", flush=True)
    print(f"  [4] 杂散结构 : Dummy Fill {rep.dummy_fill['n_polygons']:,} polys ({rep.dummy_fill['n_instances']:,} refs) | "
          f"Seal Ring/CDU {rep.seal_ring['n_polygons']:,} polys ({rep.seal_ring['n_instances']:,} refs)", flush=True)
    has_array = bool(rep.layout_highlights.get("n_bypass_caps", 0) or rep.layout_highlights.get("rf_mom_cells"))
    if has_array:
        print(f"  [5] 阵列特征 : 旁路 MOM 电容 {rep.layout_highlights.get('n_bypass_caps', 0)} 个 | "
              f"RF MOM {rep.layout_highlights.get('rf_mom_cells', {})}", flush=True)
    dev_lbl = f"GPU ({gpu_info['name']})" if has_gpu else "CPU OpenMP"
    idx_s = 6 if has_array else 5
    if raw_vias > 50000 or rec_route == "fullchip":
        print(f"  [{idx_s}] 规模预估 : 原始展开图形 {rep.n_polygons_expanded:,}（含 {raw_vias:,} 原始过孔，自动合并+MBF压缩后典型 50k–300k DOF）| "
              f"推荐引擎 `fmm`/`fullchip` ({dev_lbl}) | 建议 GPU 节点运行", flush=True)
    else:
        print(f"  [{idx_s}] 规模预估 : 预估自由度 ~{est_dofs:,} | 推荐引擎 `{rec_route}` ({dev_lbl}) | 预估资源 {mem_est}, {time_est} (51 pts AFS)", flush=True)

    if not label_map and not port_specs:
        rep.blockers.append("GDS 顶层未检测到任何端口文本标签（Text Labels），请先在金属层添加端口标签或通过 `-p` 指定。")
        rep.status = "BLOCKER"

    if rep.blockers:
        print("  阻断项 / BLOCKERS:", flush=True)
        for b in rep.blockers:
            print(f"    [X] {b}", flush=True)
    if rep.warnings:
        print("  告警项 / WARNINGS:", flush=True)
        for w in rep.warnings:
            print(f"    [!] {w}", flush=True)
    if rep.recommendations:
        print("  修复建议 / RECOMMENDATIONS:", flush=True)
        for r in rep.recommendations:
            print(f"    -> {r}", flush=True)
    if rep.cleaned_gds_path:
        print(f"  已输出清洗版图: {rep.cleaned_gds_path}", flush=True)

    if args.json:
        payload = rep.to_dict()
        payload["inspect"] = {k: v for k, v in info.items() if k not in ("_disc", "_lib")}
        payload["recommended_engine"] = rec_route
        payload["estimated_memory"] = mem_est
        payload["estimated_time"] = time_est
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"  JSON 报告已保存: {os.path.abspath(args.json)}", flush=True)

    if not m_conds or (not label_map and not port_specs):
        return 2
    return 1 if rep.status == "BLOCKER" else 0


# ---------------------------------------------------------------------------
# Subcommand 3: run
# ---------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    t_wall0 = time.perf_counter()
    if not args.dry_run and not args.out:
        raise OpenPEECUserError(
            "缺少输出文件路径 `--out <out.sNp>`。",
            hint="请添加 `--out result.s2p`，或使用 `--dry-run` 仅执行体检、建网与规模预估。",
        )

    eff_threads = _configure_runtime_env(
        device=args.device, threads=args.threads, out_path=args.out, quiet=args.quiet,
    )
    freqs_hz, freq_desc = parse_freq_args(args.freq, args.fmin, args.fmax, args.nfreq)
    lib, top, pp = _validate_and_load_inputs(args.gds, args.proc, args.definitions_file, args.top)
    unit_to_um = float(lib.unit) / 1e-6
    label_map = _collect_gds_labels_with_layers(top, pp, unit_to_um=unit_to_um)

    explicit_ports = parse_cli_port_specs(args.port, args.ports)
    if explicit_ports:
        port_defs = explicit_ports
        port_src_note = "用户显式指定 / User-specified ports"
    else:
        port_defs, pair_mode = _infer_auto_ports(label_map)
        if not port_defs:
            raise OpenPEECUserError(
                f"GDS 顶层 '{top.name}' 未检测到任何端口文本标签（Labels）。",
                hint="请在版图金属层上添加端口标签（例如 P1_S / P1_G / P2_S / P2_G），或通过 `-p P1=IN:GND` 显式指定。",
            )
        if pair_mode == "auto_paired_sg":
            port_src_note = "自动识别配对端口 (*_S:*_G)，可用 `-p` 覆盖"
        else:
            port_src_note = "自动识别单端端口（参考全局地），可用 `-p P1=SIG:GND` 指定显式地参考"

    from . import __version__, HAS_CUPY, device_summary
    from ._xp import FMM_GPU_REQUIRED_MSG
    from .precheck import precheck
    from .router import inspect_gds, solve
    from .mesher import build_gds_mesh
    from .postprocess import audit_sparams
    from .solver_dense import parse_port_specs

    # P1-27: Never silently fall back to CPU when the user explicitly requests `--device gpu`
    if (args.device or "").lower() == "gpu" and not HAS_CUPY:
        raise OpenPEECUserError(
            "已指定 `--device gpu`，但当前 Python 环境的 CuPy/CUDA 运行时不可用（禁止静默回退 CPU）。",
            hint="请确认在支持 CUDA/CuPy 的虚拟环境中运行，或改用 `--device auto` / `--device cpu`。",
            exit_code=2,
        )

    if args.mode == "fmm" and not HAS_CUPY:
        raise OpenPEECUserError(
            FMM_GPU_REQUIRED_MSG,
            hint="在当前纯 CPU 节点请改用 `--mode haca` 或 `--mode auto`。",
            exit_code=2,
        )

    # Pre-solve Precheck Gate (reuses already-parsed gds_lib -> 1 GDS parse total!)
    if not args.skip_check:
        rep = precheck(
            args.gds, pp, ports=port_defs, cell_name=top.name,
            def_files=args.definitions_file or [], verbose=False,
            gds_lib=lib,
        )
        if rep.status == "BLOCKER":
            blk_txt = "\n".join(f"  [X] {b}" for b in rep.blockers)
            rec_txt = "\n".join(f"  -> {r}" for r in rep.recommendations[:5])
            raise OpenPEECUserError(
                f"求解前版图体检发现阻断项 (BLOCKER)，已停止求解以避免浪费算力或得到错误结果：\n{blk_txt}",
                hint=(f"修复建议：\n{rec_txt}\n" if rec_txt else "")
                     + f"运行 `openpeec check {args.gds} --proc {args.proc}` 查看完整详情；若确认强制仿真可加 `--skip-check`。",
                exit_code=1,
            )
        if rep.warnings and not args.quiet:
            print(f"[Precheck] PASS with {len(rep.warnings)} warning(s): {rep.warnings[0]}", flush=True)

    # Always print Port Mapping Table before meshing/solving
    print(_format_port_table(port_defs, label_map, z0=args.z0, source_note=port_src_note), flush=True)

    # Auto-AFS decision (enabled when n_freq >= 25 unless --no-afs)
    if args.no_afs:
        use_afs = False
    elif args.afs:
        use_afs = len(freqs_hz) > 6
    else:
        use_afs = len(freqs_hz) >= 25

    if not args.quiet:
        dinfo = device_summary()
        dev_txt = f"GPU ({dinfo['gpu_name']}, free {dinfo['vram_free_gb']:.1f} GB)" if HAS_CUPY else f"CPU OpenMP ({eff_threads} threads)"
        afs_txt = "ON (Strictly-Passive AFS)" if use_afs else "OFF (direct frequency sweep)"
        print(
            f"[OpenPEEC {__version__}] Cell={top.name} | Freq={freq_desc} | Mode={args.mode} | Device={dev_txt} | AFS={afs_txt}",
            flush=True,
        )

    # Dry-run mode: precheck + mesh + topology audit + resource estimate, no solve
    if args.dry_run:
        t_m0 = time.perf_counter()
        info = inspect_gds(args.gds, pp, cell_name=top.name, port_defs=port_defs, gds_lib=lib)
        mesh_kw: Dict[str, Any] = {"rf_adaptive_refine": True, "f_max_hz": float(max(freqs_hz))}
        if getattr(args, "equipotential_ports", False):
            mesh_kw["uniform_sources"] = False
        if any(c.thickness_um >= 1.5 for c in pp.conductors.values()):
            mesh_kw["adaptive_lanes"] = True
        mesh = build_gds_mesh(args.gds, top.name, pp, port_defs=port_defs, gds_lib=lib, **mesh_kw)
        dt_mesh = time.perf_counter() - t_m0

        # Validate port specs against meshed port_nodes
        try:
            parse_port_specs(port_defs, mesh["port_nodes"])
        except KeyError as exc:
            raise OpenPEECUserError(
                f"端口标签与网格端口不匹配：{exc}",
                hint="请检查端口标签是否落在 .proc 定义的金属图形内，或运行 `openpeec check` 定位浮空标签。",
            )

        nn = int(mesh["n_nodes"])
        nf = len(mesh["filaments"])
        np_c = len(mesh["panels"])
        n_mna = nn + nf + np_c
        topo = mesh.get("gds_stats", {}).get("topology_audit", {})
        n_air = int(topo.get("n_air_bridges", 0))
        n_open = int(topo.get("n_open_ports", 0))
        n_detour = len(topo.get("gnd_detour_warnings", []))

        sel_route = args.mode
        if sel_route == "auto":
            if info["recommended_mode"] == "fullchip":
                sel_route = "fullchip"
            elif n_mna >= 80000 and HAS_CUPY:
                sel_route = "fmm"
            elif n_mna > 36000 or ((not HAS_CUPY) and (nf > 2200 or np_c > 2200)):
                sel_route = "haca"
            else:
                sel_route = "dense"
        mem_est, time_est = _estimate_resources(n_mna, len(freqs_hz), sel_route, HAS_CUPY, use_afs)
        print(f"=== Dry-Run 建网与拓扑审计汇总 / Mesh & Topology Audit ({dt_mesh:.2f} s) ===", flush=True)
        print(f"  精确网格规模 : Nodes={nn:,} | Filaments={nf:,} | Panels={np_c:,} | Total MNA DOF={n_mna:,}", flush=True)
        print(f"  拓扑门禁结果 : air_bridges={n_air} | broken_bridges={n_detour} | open_ports={n_open} | passed={topo.get('passed', True)}", flush=True)
        print(f"  选定求解引擎 : {sel_route} ({'GPU' if HAS_CUPY else 'CPU OpenMP'}) | AFS={'ON' if use_afs else 'OFF'}", flush=True)
        print(f"  预估资源开销 : {mem_est} | 预估耗时 {time_est}", flush=True)
        if n_open > 0:
            raise OpenPEECUserError(
                f"拓扑门禁检测到 {n_open} 个断路/悬空端口 (open_ports={n_open})。",
                hint="请检查 GDS 端口标签位置与金属/过孔连通性。",
                exit_code=1,
            )
        print("[DRY-RUN PASS] 建网与拓扑审计通过，移除 `--dry-run` 并添加 `--out <file.sNp>` 即可开始求解。", flush=True)
        return 0

    # Full unified solve
    try:
        res = solve(
            args.gds, args.proc, freqs_hz,
            ports=port_defs,
            cell_name=top.name,
            def_files=args.definitions_file or [],
            parsed_proc=pp,
            mode=args.mode,
            accuracy=getattr(args, "accuracy", "standard"),
            mesh_kw=({"uniform_sources": False} if getattr(args, "equipotential_ports", False) else None),
            z0=float(args.z0),
            afs=use_afs,
            fast_sweep=use_afs,
            green_workers=eff_threads,
            n_threads=eff_threads,
            out_snp=args.out,
            verbose=(not args.quiet),
            gds_lib=lib,
        )
    except KeyError as exc:
        raise OpenPEECUserError(
            f"端口映射错误：{exc}",
            hint="请确认 `-p/--ports` 中的引脚名与 GDS 文本标签完全一致（区分大小写）。",
        )
    except RuntimeError as exc:
        raise OpenPEECUserError(str(exc), exit_code=2)

    # Post-mesh topology summary & Post-solve QA card (P0-13 + P0-10 honest pre-symmetrization, unclamped & topology QC)
    gds_stats = res.get("gds_stats", {}) or {}
    topo = gds_stats.get("topology_audit", {}) or {}
    mesh_val = gds_stats.get("mesh_validation", {}) or {}
    seam_st = gds_stats.get("seam_stitch_stats", {}) or {}
    qa = audit_sparams(freqs_hz, res["S"], ref_snp_path=args.ref_snp, solver_res=res, z0=float(args.z0))
    n_p = int(res["S"].shape[1])
    port_names = res.get("port_names") or [f"P{i+1}" for i in range(n_p)]
    peak_ram = float(res.get("peak_ram_gb") or (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)))
    peak_vram = float(res.get("peak_vram_gb", res.get("global_peak_vram_gb", 0.0)) or 0.0)
    gmres_res = res.get("gmres_max_res", res.get("max_gmres_rel_res", res.get("gmres_max_rel_res", res.get("max_rel_res"))))
    afs_info = res.get("afs_info")
    sw_info = res.get("sweep_info") or {}
    total_wall = time.perf_counter() - t_wall0

    # Warn gently if output filename extension .sNp doesn't match n_ports
    m_ext = re.search(r"\.s(\d+)p$", os.path.basename(args.out).lower())
    if m_ext and int(m_ext.group(1)) != n_p:
        print(
            f"[Warning] 输出文件后缀为 .s{m_ext.group(1)}p，但实际仿真端口数为 {n_p} 端口（建议命名为 .s{n_p}p）。",
            flush=True,
        )

    has_explicit_ref = bool(port_defs) and all(":" in str(p) for p in port_defs)
    allow_nonpassive_unref = bool(getattr(args, "allow_nonpassive_unreferenced", False))
    sv_raw_max = float(qa.get("sv_raw_max", qa["sv_max"]))
    rec_raw_max = float(qa.get("rec_raw_max", qa["rec_max"]))
    rec_raw_abs = float(qa.get("rec_raw_abs", 0.0))
    n_clamped = int(qa.get("n_clamped", 0))
    clamped_idx = list(qa.get("clamped_freq_indices", []))
    afs_conv = bool(qa.get("afs_converged", True))
    n_open_ports = max(
        int(topo.get("n_open_ports", 0) or 0),
        len(mesh_val.get("open_ports", []) or []),
        len(mesh_val.get("missing_ports", []) or []),
    )
    n_seam_failed = int(seam_st.get("n_failed", 0) or 0)
    n_air_bridges = max(
        int(topo.get("n_air_bridges", 0) or 0),
        int(mesh_val.get("air_bridges", 0) or 0),
    )
    mesh_valid = bool(mesh_val.get("valid", True)) if mesh_val else True
    if n_air_bridges > 0:
        mesh_valid = False
    qa_failures: List[str] = []
    qa_notices: List[str] = []
    if not qa.get("all_finite", True):
        qa_failures.append("NON-FINITE S-parameters (NaN/Inf detected)")
    if (afs_info or sw_info.get("fast_sweep")) and not afs_conv:
        est_e = (afs_info or sw_info).get("est_max_srms", (afs_info or sw_info).get("max_diff"))
        n_s_used = (afs_info or sw_info).get("n_samples", (afs_info or sw_info).get("n_exact"))
        qa_failures.append(
            f"AFS/AAA interpolation hit budget without converging (n_samples={n_s_used}, est_max_srms={est_e}); "
            "interpolated curve may miss narrowband resonances or fabricate false notches — re-run with --no-afs or increase AFS budget"
        )
    if (not math.isfinite(sv_raw_max)) or sv_raw_max > 1.005:
        if has_explicit_ref:
            qa_failures.append(f"Exact-sample passivity violation on explicit-ref ports: sv_raw_max={sv_raw_max:.12g} > 1.005")
        else:
            unref_msg = (
                f"Unreferenced single-ended port(s) without ':ref' exhibit sv_raw_max={sv_raw_max:.12g} > 1.005 "
                "(physical return-path-to-infinity effect on unreferenced ports; may inject non-passive gain in circuit simulation)"
            )
            if allow_nonpassive_unref:
                qa_notices.append(unref_msg + " [allowed via --allow-nonpassive-unreferenced]")
            else:
                qa_failures.append(
                    unref_msg + "; add explicit ':ref' ground return or pass --allow-nonpassive-unreferenced"
                )
    if (not math.isfinite(rec_raw_max)) or rec_raw_max > 1e-2:
        qa_failures.append(f"Raw reciprocity violation before symmetrization: rec_raw_max={rec_raw_max:.3e} > 1e-2")
    sv_interp_raw_val = qa.get("sv_interp_raw_max")
    sv_interp_spike = False
    if (afs_info or sw_info.get("fast_sweep")) and sv_interp_raw_val is not None:
        sv_i_f = float(sv_interp_raw_val)
        # B1: Unconditional interpolated passivity ceiling (> 1.005); --allow-nonpassive-unreferenced never relaxes this.
        if (not math.isfinite(sv_i_f)) or sv_i_f > 1.005:
            sv_interp_spike = True
    if n_clamped > 0 or sv_interp_spike:
        qa_failures.append(
            f"AFS interpolation passivity violation / clamping detected "
            f"(sv_interp_raw_max={sv_interp_raw_val}, n_clamped={n_clamped}, indices={clamped_idx[:8]}) — "
            "risk of spurious notches; re-run with --no-afs (direct sweep) or increase AFS sample budget"
        )
    if res.get("gmres_converged") is False:
        qa_failures.append(f"Iterative GMRES did NOT converge (max_res={gmres_res}, tol={res.get('gmres_tol')})")
    if not mesh_valid:
        qa_failures.append(
            f"Mesh topological validation failed (valid=False, air_bridges={n_air_bridges}, "
            f"disconnected={mesh_val.get('disconnected_ports', [])}, "
            f"shorted={mesh_val.get('shorted_ports', [])}, isolated_port_comp={mesh_val.get('isolated_port_components', [])})"
        )
    if n_air_bridges > 0:
        qa_failures.append(
            f"Mesh air-bridge violation: {n_air_bridges} horizontal filament(s) crossed outside raw metal polygons "
            f"(by_layer={topo.get('air_bridges_by_layer', mesh_val.get('air_bridges_by_layer', {}))})"
        )
    if n_open_ports > 0:
        qa_failures.append(
            f"Open/disconnected port(s) detected: n_open_ports={n_open_ports} "
            f"(open={mesh_val.get('open_ports', [])}, missing={mesh_val.get('missing_ports', [])})"
        )
    if n_seam_failed > 0:
        qa_failures.append(f"Mesh seam stitching failed on {n_seam_failed} junction(s)")

    print("", flush=True)
    print(f"================ OpenPEEC {__version__} 质检汇总卡 / QA Summary ================", flush=True)
    print(f"  输出文件    : {res.get('out_snp', os.path.abspath(args.out))}", flush=True)
    print(f"  端口顺序    : {n_p} ports -> " + ", ".join(f"P{i+1}={p}" for i, p in enumerate(port_names)), flush=True)
    freq_line = f"{len(freqs_hz)} pts ({freqs_hz[0]/1e9:g}–{freqs_hz[-1]/1e9:g} GHz)"
    if afs_info:
        n_samp = len(afs_info.get("sampled_freqs_ghz", [])) or int(afs_info.get("n_samples", afs_info.get("n_exact", 0)))
        freq_line += f" [AFS: {n_samp} exact solves, converged={afs_conv}, n_clamped={n_clamped}]"
    else:
        n_ex_d = int(res.get("n_exact_freqs", len(freqs_hz)))
        freq_line += f" [Direct: {n_ex_d}/{len(freqs_hz)} exact solves]"
    print(f"  频点网格    : {freq_line} | Z0 = {args.z0:g} Ohm", flush=True)
    print(f"  求解引擎    : {res.get('route_selected', '?')} ({res.get('sub_route', '?')}) | accuracy={res.get('accuracy', 'standard')} | device={res.get('device_used', 'cpu')}", flush=True)
    if topo or mesh_val or seam_st:
        print(
            f"  拓扑门禁    : mesh_valid={mesh_valid} | air_bridges={n_air_bridges} | "
            f"broken_bridges={len(topo.get('gnd_detour_warnings', []))} | open_ports={n_open_ports} | seam_failed={n_seam_failed}",
            flush=True,
        )
    if math.isfinite(sv_raw_max) and sv_raw_max <= 1.0001:
        sv_tag = "PASS"
    elif math.isfinite(sv_raw_max) and sv_raw_max <= 1.005:
        sv_tag = "WARN"
    elif (not has_explicit_ref) and allow_nonpassive_unref:
        sv_tag = "UNREF_WARN"
    else:
        sv_tag = "FAIL"
    res_str = f" | max_res={float(gmres_res):.2e}" if gmres_res is not None else ""
    interp_str = (
        f" | sv_interp_raw={qa['sv_interp_raw_max']:.6f} (n_clamped={n_clamped})"
        if "sv_interp_raw_max" in qa else ""
    )
    print(
        f"  物理质检    : sv_raw_max={sv_raw_max:.6f} ({sv_tag}) | rec_raw_max={rec_raw_max:.2e} "
        f"(abs={rec_raw_abs:.2e}){interp_str}{res_str}",
        flush=True,
    )
    for nmsg in qa_notices:
        print(f"  [PASSIVITY WARN] : {nmsg}", flush=True)
    diag_bits: List[str] = []
    if "op_err_est" in res and res["op_err_est"] is not None:
        diag_bits.append(f"op_err_est={float(res['op_err_est']):.2e}")
    if "n_x_clamped" in res:
        diag_bits.append(f"n_x_clamped={int(res['n_x_clamped'])}")
    if "aca_max_rank_used" in res:
        diag_bits.append(f"aca_max_rank={int(res['aca_max_rank_used'])} (sat={int(res.get('aca_n_rank_saturated', 0))})")
    if "kh_max" in res:
        diag_bits.append(f"kh_max={float(res['kh_max']):.2f} (p={int(res.get('p_ord_used', res.get('p_ord', 4)))})")
    if diag_bits:
        print("  算子自检    : " + " | ".join(diag_bits), flush=True)
    if "rms_all" in qa:
        ov_s = f" ({qa['n_overlap_freqs']} overlap pts)" if "n_overlap_freqs" in qa else ""
        print(f"  参考对标    : S-RMS={qa['rms_all']*100:.2f}% | max|dS|={qa['max_all']*100:.2f}%{ov_s}", flush=True)
    elif qa.get("ref_overlap_ok") is False:
        print(
            f"  参考对标    : [WARN] 频段无重叠 (n_overlap_freqs=0) — {qa.get('ref_overlap_warning', '仿真与参考频段无重叠，未计算 S-RMS')}",
            flush=True,
        )
    print(f"  资源与耗时  : peak_RAM={peak_ram:.2f} GB | peak_VRAM={peak_vram:.2f} GB | wall={total_wall:.2f} s", flush=True)
    if qa_failures:
        for msg in qa_failures:
            print(f"  [QA FAIL]   : {msg}", flush=True)
    print("===========================================================================", flush=True)
    return 3 if qa_failures else 0


# ---------------------------------------------------------------------------
# Subcommand 4: examples
# ---------------------------------------------------------------------------
def cmd_examples(_args: argparse.Namespace) -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ex_dir = os.path.join(root, "examples")
    bin_path = os.path.join(root, "bin", "openpeec")
    cli_cmd = bin_path if os.path.isfile(bin_path) else "openpeec"

    print(f"=== OpenPEEC {__VERSION__} 内置开源示例（Apache-2.0 IHP SG13G2）===")
    print(f"  示例目录 : {ex_dir}")
    print("  包含文件 :")
    print("    - ihp_sg13g2.proc            IHP SG13G2 开源 BiCMOS 工艺栈")
    print("    - inductor_50g.gds           50 GHz 方形带环电感（2 端口，1–50 GHz 宽带 AFS 提取）")
    print("    - mim_280f.gds               280 fF 标称 MIM 电容（1 端口，0.1–20 GHz 提取）")
    print("")
    print("  一键体验命令（复制粘贴即可运行）：")
    print(f"    # 1. 环境自检（2 秒）")
    print(f"    {cli_cmd} doctor")
    print("")
    print(f"    # 2. 版图体检（1 秒）")
    print(f"    {cli_cmd} check {ex_dir}/inductor_50g.gds --proc {ex_dir}/ihp_sg13g2.proc")
    print("")
    print(f"    # 3. 预检建网与规模估算（不求解）")
    print(f"    {cli_cmd} run {ex_dir}/inductor_50g.gds --proc {ex_dir}/ihp_sg13g2.proc --dry-run")
    print("")
    print(f"    # 4. 完整 1–50 GHz 扫频求解（自动 AFS 加速 + 输出标准 Touchstone .s2p）")
    print(f"    {cli_cmd} run {ex_dir}/inductor_50g.gds --proc {ex_dir}/ihp_sg13g2.proc --freq 1:50:1 --out ./inductor_50g.s2p")
    print("")
    print(f"    # 5. 一键运行全部示例并自动执行物理质检")
    print(f"    bash {ex_dir}/run_examples.sh")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser & Main Dispatch
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Quick Start:\n"
        "  openpeec doctor\n"
        "  openpeec check layout.gds --proc process.proc\n"
        "  openpeec run   layout.gds --proc process.proc --freq 0:50:1 --out out.s2p\n"
        "  openpeec examples\n"
    )
    ap = argparse.ArgumentParser(
        prog="openpeec",
        description=f"OpenPEEC {__VERSION__} — Unified Full-Wave PEEC/MPIE EM Simulator (GPU CUDA + CPU OpenMP)",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-V", "--version", action="store_true", help="Print version and exit")
    sub = ap.add_subparsers(dest="command", metavar="{doctor,version,check,run,examples}")

    # version
    p_ver = sub.add_parser("version", help="显示版本与当前硬件/ABI 状态")
    p_ver.set_defaults(func=cmd_version)

    # doctor
    p_doc = sub.add_parser("doctor", help="2 秒环境体检、内核检查与物理求解自检")
    p_doc.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="自检设备 (默认 auto)")
    p_doc.add_argument("--threads", type=int, default=None, help="OpenMP 线程数")
    p_doc.add_argument("--debug", action="store_true", help="出错时打印完整 Python 堆栈")
    p_doc.set_defaults(func=cmd_doctor)

    # check
    p_chk = sub.add_parser("check", help="1–2 秒快速版图体检（图层/端口/浮空/管子/杂散/规模预估）")
    p_chk.add_argument("gds", help="输入 GDSII 版图路径")
    p_chk.add_argument("--proc", required=True, help="纯文本 .proc 工艺栈路径")
    p_chk.add_argument("--top", default=None, help="顶层 Cell 名（省略则自动识别）")
    p_chk.add_argument("-p", "--port", action="append", default=None, help="可选端口映射，可重复（如 -p P1=IN:GND）")
    p_chk.add_argument("--ports", action="append", default=None, help="可选端口映射字符串（分号/逗号分隔）")
    p_chk.add_argument("--definitions-file", action="append", default=[], help="可选 .proc definitions 文件")
    p_chk.add_argument("--clean-gds", default=None, help="可选：输出剔除 dummy/sealring 后的干净 GDS")
    p_chk.add_argument("--json", default=None, help="可选：保存结构化 JSON 体检报告")
    p_chk.add_argument("--threads", type=int, default=None, help="OpenMP 线程数")
    p_chk.add_argument("--debug", action="store_true", help="出错时打印完整 Python 堆栈")
    p_chk.set_defaults(func=cmd_check)

    # run
    p_run = sub.add_parser("run", help="统一全波 EM 求解（自动路由 Dense / H-ACA / FMM v2.0 + Passive AFS）")
    p_run.add_argument("gds", help="输入 GDSII 版图路径")
    p_run.add_argument("--proc", required=True, help="纯文本 .proc 工艺栈路径")
    p_run.add_argument("-o", "--out", default=None, help="输出 Touchstone .sNp 路径（--dry-run 时可省略）")
    p_run.add_argument("--top", default=None, help="顶层 Cell 名（省略则自动识别）")
    p_run.add_argument("--freq", default=None, help="频点设置：start:stop:step（如 0:90:1，默认 GHz，支持 Hz/kHz/MHz/GHz/THz 显式单位）或列表（如 1Hz,500MHz,10GHz）；默认 0:50:1 GHz")
    p_run.add_argument("--fmin", type=float, default=None, help="起始频率 (GHz)")
    p_run.add_argument("--fmax", type=float, default=None, help="终止频率 (GHz)")
    p_run.add_argument("--nfreq", type=int, default=None, help="均匀频点总数")
    p_run.add_argument("-p", "--port", action="append", default=None, help="端口映射，可重复（如 -p p1=RFIN:GND -p p2=RFOUT:GND）")
    p_run.add_argument("--ports", action="append", default=None, help="端口映射（如 --ports 'P1=P1_S:P1_G,P2=P2_S:P2_G'）")
    p_run.add_argument("--definitions-file", action="append", default=[], help="可选 .proc definitions 文件")
    p_run.add_argument("--mode", choices=["auto", "dense", "haca", "fmm"], default="auto", help="求解引擎（默认 auto）")
    p_run.add_argument("--accuracy", choices=["standard", "high"], default="standard", help="精度档位：standard（默认，普适高精度）或 high（流片签核极限精度）")
    p_run.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto", help="计算设备（默认 auto）")
    p_run.add_argument("--threads", type=int, default=None, help="OpenMP 线程数（默认礼貌限核：<=32核用4，>=64核用8）")
    p_run.add_argument("--no-afs", action="store_true", help="关闭自动 Passive AFS（逐频点直接求解）")
    p_run.add_argument("--equipotential-ports", action="store_true", help="宽边端口使用等电位边界条件；默认采用均匀电流密度宽边端口边界条件")
    p_run.add_argument("--afs", action="store_true", help="强制开启 Passive AFS（当频点数 > 6）")
    p_run.add_argument("--dry-run", action="store_true", help="仅跑体检 + 建网 + 拓扑审计并输出自由度/资源预估，不求解")
    p_run.add_argument("--skip-check", action="store_true", help="跳过求解前 precheck 阻断门禁")
    p_run.add_argument(
        "--allow-nonpassive-unreferenced", action="store_true",
        help="允许无显式 ':ref' 地参考单端口出现 sv_raw > 1.005 而不返回退出码 3（仍打印物理告警）",
    )
    p_run.add_argument("--z0", type=float, default=50.0, help="端口参考阻抗 Ohm（默认 50）")
    p_run.add_argument("--ref-snp", default=None, help="可选：参考 Touchstone .sNp 文件路径（求解后自动计算 S-RMS 对比）")
    p_run.add_argument("-q", "--quiet", action="store_true", help="精简日志输出")
    p_run.add_argument("--debug", action="store_true", help="出错时打印完整 Python 堆栈")
    p_run.set_defaults(func=cmd_run)

    # examples
    p_ex = sub.add_parser("examples", help="显示内置 Apache-2.0 IHP SG13G2 示例路径与一键命令")
    p_ex.set_defaults(func=cmd_examples)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.version:
        return cmd_version(args)
    if not args.command:
        ap.print_help()
        return 0
    debug = bool(getattr(args, "debug", False))
    try:
        return int(args.func(args))
    except OpenPEECUserError as exc:
        print(f"\n[错误 / Error] {exc.message}", file=sys.stderr, flush=True)
        if exc.hint:
            print(f"[建议 / Hint]  {exc.hint}", file=sys.stderr, flush=True)
        if debug:
            traceback.print_exc()
        return exc.exit_code
    except KeyboardInterrupt:
        print("\n[已中断 / Interrupted] 用户手动取消运行。", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        print(f"\n[内部异常 / Unexpected Error] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        print("[建议 / Hint]  请附加 `--debug` 重新运行并将完整日志反馈给维护者。", file=sys.stderr, flush=True)
        if debug:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
