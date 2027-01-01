"""
Unified GPU (CuPy) / CPU (NumPy + SciPy + OpenMP C++) array backend shim for OpenPEEC.

When a working CUDA GPU + CuPy installation is present (and OPENPEEC_FORCE_CPU != "1"),
this exports the exact real CuPy / CuPyX symbols with zero overhead.
On CPU-only hosts, it transparently falls back to NumPy + SciPy + OpenMP C++ kernels
so all OpenPEEC engines (Dense, H-ACA, Precheck, Mesher, AFS) run natively with
bit-equivalent physics.
"""
from __future__ import annotations

import os
import numpy as np
import scipy.sparse as _spsp
import scipy.linalg as _spla

_FORCE_CPU = os.environ.get("OPENPEEC_FORCE_CPU", "0").strip() in ("1", "true", "True", "yes")
HAS_CUPY = False
cp = None
cpsp = None
lu_factor = None
lu_solve = None

if not _FORCE_CPU:
    try:
        import cupy as _real_cp
        if _real_cp.cuda.runtime.getDeviceCount() > 0:
            import cupyx.scipy.sparse as _real_cpsp
            from cupyx.scipy.linalg import lu_factor as _real_luf, lu_solve as _real_lus
            cp = _real_cp
            cpsp = _real_cpsp
            lu_factor = _real_luf
            lu_solve = _real_lus
            HAS_CUPY = True
    except Exception:
        HAS_CUPY = False


def _host_mem_info() -> tuple[int, int]:
    avail = 32 * (1024 ** 3)
    total = 64 * (1024 ** 3)
    try:
        with open("/proc/meminfo", "r") as f:
            kv = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    kv[parts[0].strip()] = int(parts[1].strip().split()[0]) * 1024
            total = kv.get("MemTotal", total)
            avail = kv.get("MemAvailable", kv.get("MemFree", avail))
    except Exception:
        pass
    return (int(avail), int(total))


if not HAS_CUPY:
    class _NullStream:
        def synchronize(self):
            return None

    class _StreamCls:
        null = _NullStream()

    class _MemoryNS:
        OutOfMemoryError = MemoryError

    class _Device:
        def __init__(self, device_id: int = 0):
            self.id = device_id
        @property
        def mem_info(self):
            return _host_mem_info()

    class _RuntimeNS:
        @staticmethod
        def memGetInfo():
            return _host_mem_info()
        @staticmethod
        def getDeviceCount():
            return 0

    class _CudaNS:
        Stream = _StreamCls
        memory = _MemoryNS
        Device = _Device
        runtime = _RuntimeNS

    class _MemPool:
        def free_all_blocks(self):
            return None
        def total_bytes(self) -> int:
            return 0
        def used_bytes(self) -> int:
            return 0

    class _CpuCupyShim:
        cuda = _CudaNS()
        _pool = _MemPool()

        @staticmethod
        def asnumpy(a):
            return np.asarray(a)

        @staticmethod
        def get_default_memory_pool():
            return _CpuCupyShim._pool

        @staticmethod
        def get_default_pinned_memory_pool():
            return _CpuCupyShim._pool

        def __getattr__(self, name):
            return getattr(np, name)

    cp = _CpuCupyShim()
    cpsp = _spsp
    lu_factor = _spla.lu_factor
    lu_solve = _spla.lu_solve
FMM_GPU_REQUIRED_MSG = (
    "OpenPEEC FMM v2.0 引擎当前需要 NVIDIA CUDA GPU 环境；"
    "检测到当前处于纯 CPU 环境。请改用 `--mode haca` 或 `--mode auto`（纯 CPU OpenMP 加速），"
    "或切换到支持 NVIDIA CUDA 的 GPU 节点运行。\n"
    "[EN] FMM v2.0 currently requires an NVIDIA CUDA GPU host. "
    "CPU-only mode detected: please switch to `--mode haca` or `--mode auto`, or run on a CUDA GPU node."
)


def device_summary() -> dict:
    """Return structured host CPU/RAM/GPU runtime diagnostics."""
    import shutil
    import subprocess

    ram_avail_b, ram_total_b = _host_mem_info()
    info = {
        "has_cupy": bool(HAS_CUPY),
        "force_cpu": bool(_FORCE_CPU),
        "backend": "gpu" if HAS_CUPY else "cpu",
        "cpu_cores": int(os.cpu_count() or 1),
        "ram_avail_gb": round(ram_avail_b / (1024.0 ** 3), 2),
        "ram_total_gb": round(ram_total_b / (1024.0 ** 3), 2),
        "gpu_name": None,
        "vram_free_gb": 0.0,
        "vram_total_gb": 0.0,
        "gpu_temp_c": None,
        "cupy_version": None,
        "cuda_runtime": None,
    }
    if HAS_CUPY:
        try:
            free_b, tot_b = cp.cuda.runtime.memGetInfo()
            info["vram_free_gb"] = round(free_b / (1024.0 ** 3), 2)
            info["vram_total_gb"] = round(tot_b / (1024.0 ** 3), 2)
            props = cp.cuda.runtime.getDeviceProperties(0)
            gname = props.get("name", b"NVIDIA GPU")
            info["gpu_name"] = gname.decode("utf-8", errors="ignore") if isinstance(gname, bytes) else str(gname)
            info["cupy_version"] = getattr(cp, "__version__", None)
            ver = cp.cuda.runtime.runtimeGetVersion()
            info["cuda_runtime"] = f"{ver // 1000}.{(ver % 1000) // 10}"
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.free,memory.total",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=3, text=True,
            ).strip().splitlines()
            if out:
                parts = [x.strip() for x in out[0].split(",")]
                if len(parts) >= 4:
                    if not info["gpu_name"]:
                        info["gpu_name"] = parts[0]
                    info["gpu_temp_c"] = float(parts[1])
                    if not HAS_CUPY:
                        info["vram_free_gb"] = round(float(parts[2]) / 1024.0, 2)
                        info["vram_total_gb"] = round(float(parts[3]) / 1024.0, 2)
        except Exception:
            pass
    return info
