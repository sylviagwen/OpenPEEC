<div align="center">

# OpenPEEC

**Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver for RF, mmWave, Sub-THz & Analog IC**  
**面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的开源全波 2.5D/3D 电磁求解器**

[![Version](https://img.shields.io/badge/version-v7.1.0-2563EB.svg)](https://github.com/sylviagwen/OpenPEEC/releases/tag/v7.1.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB.svg)](pyproject.toml)
[![Backend](https://img.shields.io/badge/backend-CUDA%20GPU%20%2B%20CPU%20OpenMP-7C3AED.svg)](docs/CODE_READING_GUIDE.md)
[![IHP SG13G2](https://img.shields.io/badge/IHP%20SG13G2-70%2F70%20PASS-059669.svg)](demos/README.md)

<br/>

<img src="docs/assets/openpeec_ihp_social_hero.png" alt="OpenPEEC v7.1.0 Hero Benchmark on IHP SG13G2" width="96%"/>

</div>

---

## Highlights / 核心亮点

**OpenPEEC v7.1.0** is a unified, production-oriented full-wave 2.5D/3D PEEC/MPIE electromagnetic extraction engine taking standard **GDSII + plain-text EMX `.proc` stackups** directly to **strictly passive & reciprocal Touchstone `.sNp` S-parameters**—from single spiral inductors and 40 nm MIM capacitors up to chip-scale multi-device RF frontends on a single GPU or multi-core CPU.

**OpenPEEC v7.1.0** 提供**单器件到全芯片统一入口**的全波电磁提取管线：直接输入标准 **GDSII 版图** 与纯文本 **EMX `.proc` 工艺栈**，一键输出严格无源（$\sigma_{\max}(S) \le 1.0$）、严格互易（$S = S^T$）的标准 **Touchstone `.sNp`** S 参数。

| Metric / 指标 | OpenPEEC v7.1.0 | Baseline / 对标 | Open-Source Benchmark / 开源实测基准 |
|---|---:|---|---|
| **Real Silicon Accuracy / 真实硅片精度** | **`0.51%`** S-RMS (`4.55%` vs VNA) | EMX (`4.53%` vs VNA) | [Demo 01](demos/demo_01_silicon_spiral_vna/): 6.2 nH fabricated IHP SG13G2 spiral (`0.5–14 GHz`) |
| **Sub-THz Accuracy / 200 GHz 亚太赫兹精度** | **`0.065 dB`** max `\|ΔS21\|` | EMX & AWS Palace AMR5 | [Demo 02](demos/demo_02_dband_balun_200g/): `100–200 GHz` D-Band edge-coupled balun |
| **40 nm Ultra-Thin MIM / 超薄介质精度** | **`2.22%`** S-RMS (**`4.3×`** tighter) | EMX `9.56%` vs Palace 3D FEM | [Demo 03](demos/demo_03_mim_balun_40nm/): 40 nm Si₃N₄ MIM balun (`7,811` polys, **`4.7×`** faster) |
| **Chip-Scale Speedup / 芯片级加速** | **`77.7 s`** (`66.5×` faster) | 8-core EMX `86.1 min` | [Demo 04](demos/demo_04_high_bypass_chip_scale/): 64 bypass MOMs (`3,840` fingers) + dual-stage RF (`50` pts) |
| **Peak Memory / 峰值内存与显存** | **`3.86 GB`** RAM / **`1.67 GB`** VRAM | 8-core EMX `116.93 GB` RAM | **`30.3×`** less host RAM · **`70.0×`** less GPU VRAM (`1.59%` S-RMS) |
| **Tape-Out Stress Suite / 开源流片压力测试** | **`70 / 70 PASS`** (`0.99%` median) | 27 EMX-arbitrated cases | `0` air bridges · `0` broken bridges · `0` open ports · `rec_max = 0.0` |

<div align="center">
<img src="docs/assets/openpeec_ihp_social_mmwave_card.png" alt="OpenPEEC Sub-THz 200 GHz, 40nm MIM & 70/70 Validation Card" width="96%"/>
</div>

---

## 3-Step Quick Start / 三步极速上手

> **Platform**: Linux x86_64/aarch64 with GCC (`g++` + OpenMP) and Python 3.8+. CPU-only workstations run Dense & H-ACA natively via OpenMP; adding an NVIDIA CUDA GPU + CuPy unlocks GPU Dense/H-ACA and **2.5D ML-bbFMM v2.0**.

### Step 1: Clone & Install Python Package / 克隆并安装

```bash
git clone https://github.com/sylviagwen/OpenPEEC.git
cd OpenPEEC
pip install -e .

# Optional: enable NVIDIA CUDA GPU & FMM v2.0 acceleration (match your CUDA version)
pip install cupy-cuda12x
```

### Step 2: Compile Native C++/OpenMP Kernels / 编译本地 C++/OpenMP 内核

```bash
bash openpeec/kernels/build.sh
```

This builds the 4 native C++/OpenMP acceleration libraries (`_fast_green.so`, `_fast_kernels.so`, `_haca_core.so`, `_fmm_p2p.so`) matched automatically to your host glibc/GCC ABI.

### Step 3: Verify & Run Your First Full-Wave Extraction / 自检并运行首次全波仿真

```bash
# 1. 2-second environment, kernel ABI & physics self-test
openpeec doctor

# 2. Fast 1-second layout health check (layers, floating ports, unstripped actives, dummy fill)
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc

# 3. Full-wave 1-50 GHz broadband extraction (automatic strictly-passive AFS + EMX ref audit)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g.s2p \
  --emx-ref examples/inductor_50g_emx_ref.s2p
```

Or run the bundled open-source quick verification script:

```bash
bash examples/run_examples.sh
```

---

## Reproducible Open-Source Benchmarks (IHP SG13G2) / 开源可复现基准套件

All 4 showcase benchmarks live under [`demos/`](demos/README.md) with 100% open-source Apache-2.0 IHP SG13G2 `.proc` stackups, GDSII layouts, reference Touchstone S-parameters (VNA measurement, AWS Palace 3D FEM, and same-GDS Cadence EMX), exact benchmark telemetry ([`demos/results/benchmark_summary.json`](demos/results/benchmark_summary.json)), and the 300 DPI plotting script ([`demos/plot_social_showcase.py`](demos/plot_social_showcase.py)).

| # | Benchmark | Freq Grid | OpenPEEC v7.1.0 | Baseline (8-Core EMX) | Accuracy & Physics | One-Click Repro |
|---|---|---|---:|---:|---|---|
| **01** | **6.2 nH Real Fabricated Silicon Spiral** | `0.5–14 GHz` (28 pts) | GPU `17.7 s` (`0.38 GB` VRAM)<br>4-core CPU `22.2 s` (`1.23 GB` RAM) | `79.0 s`<br>`3.29 GB` RAM | **`0.51%`** S-RMS vs EMX<br>**`4.55%`** vs wafer VNA (EMX `4.53%`) | `python3 demos/demo_01_silicon_spiral_vna/run.py` |
| **02** | **100–200 GHz Sub-THz D-Band Balun** | `100–200 GHz` (26 pts) | GPU `110.8 s`<br>`3.57 GB` RAM / `1.12 GB` VRAM | `205.8 s`<br>`5.61 GB` RAM | **`0.065 dB`** max `\|ΔS21\|` vs EMX<br>**`0.175 dB`** vs Palace 3D FEM AMR5 | `python3 demos/demo_02_dband_balun_200g/run.py` |
| **03** | **40 nm Ultra-Thin MIM Balun** (`7,811` polys) | `17–22 GHz` (6 pts / 26 pts AFS) | GPU `115.8 s`<br>`4.14 GB` RAM / `1.84 GB` VRAM | `539.9 s`<br>`16.54 GB` RAM | **`2.22%`** vs Palace 3D FEM (EMX `9.56%`)<br>**`4.3×`** tighter · **`4.7×`** faster · **`4.0×`** less RAM | `python3 demos/demo_03_mim_balun_40nm/run.py` |
| **04** | **64-Bypass MOM (`3,840` Fingers) + Dual-Stage RF Chip** | `0.3–15.0 GHz` (50 pts) | GPU `77.7 s`<br>`3.86 GB` RAM / `1.67 GB` VRAM | `5,163.0 s` (`86.1 min`)<br>`116.93 GB` RAM | **`1.59%`** S-RMS vs EMX · `sv_max=0.9934`<br>**`66.5×`** faster · **`30.3×`** less RAM · **`70.0×`** less VRAM | `python3 demos/demo_04_high_bypass_chip_scale/run.py` |

Run all 4 demos and regenerate the 300 DPI showcase figures in one command:

```bash
python3 demos/run_all_demos.py
```

---

## Architecture Overview / 核心架构导览

OpenPEEC unifies single-device extraction and full-chip multi-device simulation behind a single automatic router (`openpeec.router.solve`):

```mermaid
flowchart LR
    IN["GDSII + .proc"] --> PRE["precheck.py\n1-2s Layout Audit"]
    IN --> STACK["stackup.py\nN-Layer .proc Parser"]
    PRE & STACK --> DISC["discovery.py\nRepeating MOM Archetypes"]
    DISC --> MESH["mesher.py\n3-Tier Adaptive PEEC Mesh\n+ Topology Gate"]
    MESH --> ROUTE{"router.py\nmode='auto'"}
    ROUTE -->|"Compact\nGPU MNA<=36k"| DENSE["solver_dense.py\nCUDA / OpenMP Dense LU"]
    ROUTE -->|"Mid-Large / CPU"| HACA["solver_haca.py\nZero-Dense H-ACA\n+ Block-LDU GMRES"]
    ROUTE -->|"Chip-Scale\nGPU MNA>=80k"| FMM["fmm.py + solver_fmm.py\n2.5D ML-bbFMM v2.0\n+ M2L SVD + MBF"]
    DENSE & HACA & FMM --> GREEN["green.py + C++/OpenMP Kernels\nN-Layer Sommerfeld + Analytic 4D G4"]
    DENSE & HACA & FMM --> AFS["afs.py\nStrictly-Passive Loewner/AAA AFS"]
    AFS --> OUT["postprocess.py\nTouchstone .sNp + QA Card"]
```

### Key Technical Pillars

- **Full-Wave N-Layer Sommerfeld Green's Function (`green.py`, `_fast_green.cpp`)**: Handles arbitrary multi-layer lossy silicon, SOI, and BEOL dielectric stacks with OpenMP-accelerated 64-point Hankel integration and smooth 3-segment cubic spline tables.
- **Analytic 4D Closed-Form Parallel-Plate Potential (`exact_rect_G4`)**: Eliminates quadrature breakdown on ultra-thin dielectrics (e.g., 40 nm Si₃N₄ MIM capacitors) across all 4 C++/OpenMP and CUDA kernels.
- **Zero-Dense Orientation-Decoupled H-ACA (`solver_haca.py`, `_haca_core.cpp`)**: Hierarchical ACA compression with Block-LDU / Nodal-Schur preconditioned GMRES for both CUDA GPU and CPU OpenMP hosts.
- **2.5D GPU ML-bbFMM v2.0 + Archetype MBF (`fmm.py`, `solver_fmm.py`, `mbf.py`, `_fmm_p2p.cpp`)**: Cross-layer Tucker + canonical half-plane M2L SVD compression with Two-Level Cell-Schur inner smoother, Flexible Block-GMRES, and repeating bypass-MOM Macro Basis Function reuse.
- **Strictly-Passive Adaptive Frequency Sweep (`afs.py`)**: Conjugate-symmetric vector Loewner/AAA interpolation with singular-value passivity ($\sigma_{\max}(S) \le 1$) and reciprocity ($S = S^T$) enforcement—reducing 50-point broadband sweeps to ~6 exact solves.
- **Tape-Out Pre-Simulation Health Check (`precheck.py`)**: 1–2 second non-destructive audit catching floating pad ports, unstripped active transistors/poly resistors, dummy fill, and seal rings before meshing.

---

## Repository Structure / 仓库目录结构

```text
OpenPEEC/
├── README.md                          # Project overview, benchmarks & quick start
├── LICENSE                            # Apache License 2.0
├── pyproject.toml                     # PEP 621 packaging & `openpeec` CLI entry point
├── requirements.txt                   # Core Python dependencies (+ optional CuPy/Matplotlib)
├── openpeec/                          # OpenPEEC v7.1.0 Python + C++/OpenMP engine
│   ├── cli.py                         # EMX-friendly CLI (doctor / check / run / examples)
│   ├── router.py                      # Unified auto-router (Dense / H-ACA / FMM / FullChip + AFS)
│   ├── stackup.py                     # Plain-text EMX .proc parser
│   ├── precheck.py                    # 1-2 s layout health check & clutter filter
│   ├── discovery.py                   # Repeating MOM & RF-MOM archetype detector
│   ├── mesher.py                      # 3-tier adaptive PEEC/MPIE mesher + topology gate
│   ├── green.py                       # N-layer lossy Sommerfeld Green's function
│   ├── mbf.py                         # 3D Galerkin Macro Basis Function pre-solver
│   ├── solver_dense.py                # GPU CUDA + CPU OpenMP Dense full-wave solver
│   ├── solver_haca.py                 # Zero-Dense H-ACA + Block-LDU GMRES solver
│   ├── fmm.py & solver_fmm.py         # 2.5D GPU ML-bbFMM v2.0 + M2L SVD solver
│   ├── afs.py                         # Strictly-passive Loewner/AAA AFS
│   ├── postprocess.py                 # Touchstone .sNp I/O & S-parameter QA audit
│   ├── _xp.py & _kernels.py           # GPU/CPU backend shim & multi-ABI kernel loader
│   └── kernels/                       # 4 C++/OpenMP kernels + ABI-aware build.sh
├── docs/
│   ├── USER_GUIDE.md                  # Full CLI & workflow user guide (中文 / English friendly)
│   ├── CODE_READING_GUIDE.md          # 15-minute developer architecture & math map
│   └── assets/                        # 300 DPI showcase figures
├── examples/                          # Lightweight 2-device quick-start examples (IHP SG13G2)
└── demos/                             # Complete 4-benchmark IHP SG13G2 verification suite
```

---

## Documentation / 文档导航

- **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** — Installation, CLI parameter & EMX syntax reference table, port annotation guidelines, troubleshooting, and known limitations.
- **[Code Reading Guide (`docs/CODE_READING_GUIDE.md`)](docs/CODE_READING_GUIDE.md)** — Complete dataflow diagram, module-by-module index, MNA equations, auto-routing logic, and contributor pointers.
- **[Open-Source Demo Suite (`demos/README.md`)](demos/README.md)** — Detailed setup, hardware disclosures, and reproduction commands for all 4 IHP SG13G2 benchmarks.

---

## Open-Source Attribution / 开源致谢

- **IHP SG13G2 Process Stackup**: Derived from the open-source [IHP-GmbH/IHP-Open-PDK](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 130 nm SiGe BiCMOS PDK (Apache-2.0 License).
- **Silicon VNA & 3D FEM Reference Benchmarks (`demo_01`–`demo_03`)**: Derived from open-source IHP SG13G2 electromagnetic validation examples in [VolkerMuehlhaus/gds2palace_ihp_sg13g2](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2).
- **Zero-NDA Policy**: This repository contains **100% open-source code, stackups, layouts, and reference data** with zero proprietary commercial foundry PDK content.

---

## License & Citation / 开源协议与引用

OpenPEEC is released under the **[Apache License 2.0](LICENSE)**.

```bibtex
@software{openpeec_2027,
  author       = {Sylvia Gwen},
  title        = {{OpenPEEC v7.1.0}: Unified Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver with GPU ML-bbFMM v2.0 and Strictly-Passive AFS},
  year         = {2027},
  version      = {7.1.0},
  url          = {https://github.com/sylviagwen/OpenPEEC},
  license      = {Apache-2.0}
}
```
