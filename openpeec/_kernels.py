"""
Unified multi-ABI C++/OpenMP kernel loader for OpenPEEC v7.1.0.

Automatically selects the matching prebuilt shared library (`el7_x86_64` for glibc < 2.28,
`el8_x86_64` for glibc >= 2.28) or honors `OPENPEEC_KERNEL_DIR`, eliminating per-module
`ctypes.CDLL` duplication and cross-server ABI mismatches.
"""
from __future__ import annotations

import ctypes
import os
import platform
from typing import Any, Dict, List, Optional, Tuple

KERNEL_NAMES: Tuple[str, ...] = (
    "_fast_green",
    "_fast_kernels",
    "_haca_core",
    "_fmm_p2p",
)

_LOADED_LIBS: Dict[str, ctypes.CDLL] = {}
_LOADED_PATHS: Dict[str, str] = {}
_LOAD_ERRORS: Dict[str, str] = {}


def detect_glibc_version() -> Tuple[int, int]:
    """Return host GNU libc (major, minor) tuple, e.g. (2, 17) or (2, 28)."""
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION") or ""
        parts = raw.split()
        if len(parts) >= 2:
            nums = parts[1].split(".")
            return (int(nums[0]), int(nums[1]))
    except Exception:
        pass
    try:
        _, ver = platform.libc_ver()
        if ver:
            nums = ver.split(".")
            return (int(nums[0]), int(nums[1]))
    except Exception:
        pass
    return (2, 17)


def detect_abi_tag() -> str:
    """Return prebuilt kernel ABI tag matching the current Linux host."""
    arch = platform.machine() or "x86_64"
    maj, min_v = detect_glibc_version()
    os_tag = "el8" if (maj, min_v) >= (2, 28) else "el7"
    return f"{os_tag}_{arch}"


def _candidate_paths(name: str) -> List[str]:
    fname = name if name.endswith(".so") else f"{name}.so"
    kdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
    abi = detect_abi_tag()
    cands: List[str] = []
    env_dir = os.environ.get("OPENPEEC_KERNEL_DIR", "").strip()
    if env_dir:
        cands.append(os.path.join(env_dir, fname))
    cands.append(os.path.join(kdir, "prebuilt", abi, fname))
    cands.append(os.path.join(kdir, fname))
    # glibc 2.17 (EL7) libraries are forward-compatible on newer glibc hosts as fallback
    if abi != "el7_x86_64":
        cands.append(os.path.join(kdir, "prebuilt", "el7_x86_64", fname))
    out: List[str] = []
    for p in cands:
        if p not in out:
            out.append(p)
    return out


def load_kernel(name: str, required: bool = True) -> Optional[ctypes.CDLL]:
    """Load and cache an OpenPEEC C++/OpenMP shared library with ABI auto-selection."""
    key = name[:-3] if name.endswith(".so") else name
    if key in _LOADED_LIBS:
        return _LOADED_LIBS[key]

    errs: List[str] = []
    for path in _candidate_paths(key):
        if not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            _LOADED_LIBS[key] = lib
            _LOADED_PATHS[key] = path
            _LOAD_ERRORS.pop(key, None)
            return lib
        except OSError as exc:
            errs.append(f"{path}: {exc}")

    err_msg = (
        f"Failed to load OpenPEEC C++ kernel '{key}.so' (host ABI={detect_abi_tag()}). "
        + ("; ".join(errs) if errs else f"No matching binary found under kernels/prebuilt/{detect_abi_tag()}/.")
        + " Run `bash openpeec/kernels/build.sh` on this host to build native kernels."
    )
    _LOAD_ERRORS[key] = err_msg
    if required:
        raise OSError(err_msg)
    return None


def kernel_status() -> Dict[str, Dict[str, Any]]:
    """Probe loadability of all 4 OpenPEEC C++/OpenMP kernels (used by `openpeec doctor`)."""
    abi = detect_abi_tag()
    status: Dict[str, Dict[str, Any]] = {}
    for name in KERNEL_NAMES:
        lib = load_kernel(name, required=False)
        status[name] = {
            "loaded": lib is not None,
            "path": _LOADED_PATHS.get(name),
            "abi": abi,
            "error": _LOAD_ERRORS.get(name),
        }
    return status
