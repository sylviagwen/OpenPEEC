"""
OpenPEEC v0.7.5 — Unified Full-Wave PEEC/MPIE EM Engine (GPU CUDA + CPU OpenMP).

Single unified entry point covering both single passive devices and full-chip multi-device
layouts via automatic engine selection across:
  - GPU CUDA / CPU OpenMP Dense PEEC/MPIE (`solver_dense.py`)
  - Zero-Dense Orientation-Decoupled H-ACA + Block-LDU GMRES (`solver_haca.py`)
  - 2.5D GPU Multilevel Black-Box FMM v2.0 (`fmm.py` + `solver_fmm.py`)
  - Adaptive Frequency Sweep with Read-Only Exact Samples (`afs.py`)
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.7.5"

_LAZY_EXPORTS = {
    "load_process": (".stackup", "load_process"),
    "parse_proc_file": (".stackup", "parse_proc_file"),
    "ParsedProcess": (".stackup", "ParsedProcess"),
    "inspect_gds": (".router", "inspect_gds"),
    "solve": (".router", "solve"),
    "precheck": (".precheck", "precheck"),
    "filter_gds_clutter": (".precheck", "filter_gds_clutter"),
    "PrecheckReport": (".precheck", "PrecheckReport"),
    "read_touchstone_snp": (".postprocess", "read_touchstone_snp"),
    "write_touchstone_snp": (".postprocess", "write_touchstone_snp"),
    "audit_sparams": (".postprocess", "audit_sparams"),
    "compute_raw_sparam_metrics": (".postprocess", "compute_raw_sparam_metrics"),
    "adaptive_frequency_sweep": (".afs", "adaptive_frequency_sweep"),
    "HAS_CUPY": ("._xp", "HAS_CUPY"),
    "device_summary": ("._xp", "device_summary"),
    "kernel_status": ("._kernels", "kernel_status"),
    "KERNEL_ABI_VERSION": ("._kernels", "KERNEL_ABI_VERSION"),
    "detect_abi_tag": ("._kernels", "detect_abi_tag"),
}

__all__ = [
    "__version__",
    "HAS_CUPY",
    "device_summary",
    "kernel_status",
    "KERNEL_ABI_VERSION",
    "detect_abi_tag",
    "load_process",
    "parse_proc_file",
    "ParsedProcess",
    "inspect_gds",
    "solve",
    "precheck",
    "filter_gds_clutter",
    "PrecheckReport",
    "read_touchstone_snp",
    "write_touchstone_snp",
    "audit_sparams",
    "compute_raw_sparam_metrics",
    "adaptive_frequency_sweep",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
