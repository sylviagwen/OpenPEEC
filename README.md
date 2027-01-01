<div align="center">

# OpenPEEC

**Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver for RF, mmWave, Sub-THz & Analog IC**  
**面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的开源全波 2.5D/3D 电磁求解器**

[![Version](https://img.shields.io/badge/version-v0.7.3-2563EB.svg)](https://github.com/sylviagwen/OpenPEEC/releases/tag/v0.7.3)
[![License](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB.svg)](pyproject.toml)
[![Backend](https://img.shields.io/badge/backend-CUDA%20GPU%20%2B%20CPU%20OpenMP-7C3AED.svg)](docs/CODE_READING_GUIDE.md)
[![IHP SG13G2](https://img.shields.io/badge/IHP%20SG13G2-70%2F70%20PASS-059669.svg)](demos/README.md)

<br/>

<img src="docs/assets/openpeec_ihp_social_hero_en.png" alt="OpenPEEC v0.7.3 Benchmark Overview on IHP SG13G2" width="96%"/>

<sub>
300 DPI Posters — English: <a href="docs/assets/openpeec_ihp_social_hero_en.png">Hero (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_portrait_en.png">Portrait (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card_en.png">Sub-THz &amp; MIM (16:9)</a> &nbsp;|&nbsp; 中文版海报：<a href="docs/assets/openpeec_ihp_social_hero.png">横版总览 (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_xhs_portrait.png">竖版信息卡 (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card.png">亚太赫兹与 MIM 专题 (16:9)</a>
</sub>

</div>

---

## Highlights / 核心概览

**OpenPEEC v0.7.3** is a unified full-wave 2.5D/3D PEEC/MPIE electromagnetic extraction engine taking standard **GDSII + plain-text EMX `.proc` stackups** directly to **Touchstone `.sNp` S-parameters** with transparent pre-symmetrization reciprocity and unclamped passivity QA—covering single spiral inductors, 40 nm MIM capacitors, 200 GHz D-Band baluns, and chip-scale multi-device RF frontends on a single CUDA GPU or multi-core CPU.

**OpenPEEC v0.7.3** 提供**单器件到全芯片统一入口**的全波电磁提取管线：直接输入标准 **GDSII 版图** 与纯文本 **EMX `.proc` 工艺栈**，输出标准 **Touchstone `.sNp`** S 参数并自动打印对称化前原始互易（`rec_raw_max`）与未钳位原始无源（`sv_raw_max`）诚实质检卡。

> **Versioning Note**: Starting with `v0.7.3`, OpenPEEC adopts standard open-source Semantic Versioning (`0.7.x`), normalized from earlier internal `7.x` prototype tags (`v7.1.0` and `v7.2.0` remain preserved for compatibility; `v0.7.3` is the current Latest Release).

---

## What's New in v0.7.3 / v0.7.3 核心里程碑

Building on the conformal meshing, distributed wide via, causal complex skin impedance, and `--accuracy standard|high` architecture, **`v0.7.3`** focuses on numerical hardening, honest physical QA auditing, and wide boundary-edge port excitation:

1. **All 16 Code-Audit P0 Defects Resolved + Self-Contained Regression Suite (`tests/test_p0_regression.py`)**:
   - **Solvers & C++ Kernels (`P0-1`–`P0-6`)**: Eliminated Hoer-Love far-field collinear mutual-inductance cancellation (`rel < 1.7e-7`), fixed 45° oblique filament accumulation (`+=`) and disjoint `'H'` grouping in full-chip H-ACA and FMM, isolated CPU MBF `near_blocks` against aliasing, preserved non-50 Ω `z0` across Dense → H-ACA fallbacks, and added `isfinite` FP32-LU NaN/Inf detection with automatic FP64 recovery.
   - **Mesher, Vias, Stackup & Discovery (`P0-7`–`P0-16`, `P1-9`, $t/\delta$ gate)**: Guarded CMP slot healing against closing apertures occupied by isolated pads/islands, fixed via area-table lookup (comparing area in µm² rather than $\sqrt{\text{area}}$) and removed synthetic density guesses on single large vias, wired `validate_peec_mesh` seam/open-port auditing into `build_gds_mesh`, fixed centered trace label snapping and multi-pad same-name parallel attachment, retained leading `layer infinity` lossy silicon substrates in `.proc`, enabled GDS `PATH` and non-rectangular polygon handling in `discovery.py`, replaced synthetic RF-MOM T-junctions with real metal geometry, upgraded MOM tap discovery to 3D connectivity with `emx_ports` pass-through, and gated thin-metal Z-slicing on $t / \delta(f_{\max}) > 1.2$.
   - **18/18 Self-Contained Unit Tests**: `tests/test_p0_regression.py` uses 100% synthetic GDSII/stackup geometries with zero external foundry files and runs cleanly via `python3 tests/test_p0_regression.py` or `pytest`.
2. **Honest Pre-Symmetrization & Unclamped QA Telemetry (`postprocess.py`, `afs.py`, `cli.py`)**:
   - Reports pre-symmetrization raw reciprocity (`rec_raw_max`, `rec_raw_abs`) and unclamped exact-sample singular values (`sv_raw_max`) directly in the QA Summary Card.
   - Exact EM samples in AFS are strictly read-only (`protected_indices`) and never singular-value clamped; `n_clamped` transparently counts any clamped interpolated points (typically `0`).
   - CLI exits with status code **`3`** if any QA gate fails (non-finite S-parameters, AFS non-convergence, `sv_raw_max > 1.005` on explicit-reference ports, or `rec_raw_max > 1e-2`).
3. **Internal Wide-Edge Distributed Ports (`mesher.py`, Case 2B)**:
   - Labels placed near wide (`> 16 µm`) Tier 2B cut-cell or 45°/oblique boundary edges automatically attach via outermost half-cell boundary filaments with power-conjugate uniform-current weights (`port_weights`), eliminating single-node spreading resistance and inductance artifacts while preserving strict reciprocity.
4. **Bilingual 300 DPI Showcase Suite (`demos/plot_social_showcase.py --lang zh|en|both`)**:
   - Added publication-grade English 300 DPI posters alongside refreshed Chinese posters driven 100% from open-source IHP SG13G2 data.

### Open-Source IHP SG13G2 Validation (`v0.7.3`)

Verified on the 100% open-source IHP SG13G2 70-case suite under honest un-clamped / pre-symmetrization QA (`0` air bridges, `0` broken bridges, `0` open ports, `max_rec_raw = 6.1e-7`, `n_clamped = 0`):

| Open-Source IHP SG13G2 Case / Suite | v0.7.3 S-RMS vs EMX | Honest QA Telemetry | Notes |
|---|---:|---|---|
| **Full Tape-Out Stress Suite (70 Cases)** | **`70 / 70 PASS`** | `max_rec_raw = 6.1e-7` · `0` clamped | `0` air/broken bridges · `0` open ports |
| **Tier A EMX-Arbitrated Mean (19 Cases)** | **`1.00%`** | `sv_raw_max ≤ 1.000002` | Default `--accuracy standard` |
| **Tier B Tape-Out EMX Mean (8 Cases)** | **`0.62%`** | `max 1.75%` across 8 real tape-out ICs | 140–207 GHz LNAs, PAs, Oscillators, GPS Inductors |
| **`A01` 6.2 nH Silicon Spiral (`0.5–14 GHz`)** | **`0.33%`** | `vs VNA 4.55%` (EMX `4.53%`) | Distributed wide vias + complex skin impedance |
| **`A02` 50 GHz Square Inductor (`1–50 GHz`)** | **`0.32%` / `0.26%`** | `rec_raw = 2.4e-10` · `0` clamped | `--accuracy standard` (`0.32%`) / `high` (`0.26%`) |
| **`A03` 140–170 GHz D-Band Balun** | **`1.72%` / `1.33%`** | `max \|ΔS21\| = 0.065 dB` (`100–200 GHz`) | `--accuracy standard` (`1.72%`) / `high` (`1.33%`) |
| **`Gate 0` Self-Contained P0 Regression** | **`18 / 18 PASS`** | `16/16 P0` + `P1-9` + `t/δ` gate | Runs in `< 4 s` on GPU / CPU (`tests/test_p0_regression.py`) |

<div align="center">
<img src="docs/assets/openpeec_ihp_social_mmwave_card_en.png" alt="OpenPEEC v0.7.3 Sub-THz 200 GHz, 40nm MIM & 70/70 Validation Card" width="96%"/>
</div>

---

## 3-Step Quick Start / 三步上手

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

### Step 3: Verify, Test & Run Your First Full-Wave Extraction / 自检、回归与首次求解

```bash
# 1. 2-second environment, kernel ABI & physics self-test
openpeec version
openpeec doctor

# 2. Run the 18 self-contained P0 regression unit tests (< 4 s)
python3 tests/test_p0_regression.py

# 3. Fast 1-second layout health check (layers, floating ports, unstripped actives, dummy fill)
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc

# 4. Full-wave 1-50 GHz broadband extraction (default --accuracy standard, AFS)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p \
  --emx-ref examples/inductor_50g_emx_ref.s2p

# 5. Signoff-grade extraction with --accuracy high
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p \
  --emx-ref examples/inductor_50g_emx_ref.s2p
```

Or run the bundled open-source quick verification script:

```bash
bash examples/run_examples.sh
```

---

## Reproducible Open-Source Benchmarks (IHP SG13G2) / 开源可复现基准套件

All 4 showcase benchmarks live under [`demos/`](demos/README.md) with 100% open-source Apache-2.0 IHP SG13G2 `.proc` stackups, GDSII layouts, reference Touchstone S-parameters (wafer VNA measurement, AWS Palace 3D FEM, and same-GDS Cadence EMX), recorded benchmark telemetry ([`demos/results/benchmark_summary.json`](demos/results/benchmark_summary.json)), and the bilingual 300 DPI plotting script ([`demos/plot_social_showcase.py`](demos/plot_social_showcase.py)).

| # | Benchmark | Freq Grid | OpenPEEC (`demos/` Baseline) | Baseline (8-Core EMX) | Accuracy & Physics | One-Click Repro |
|---|---|---|---:|---:|---|---|
| **01** | **6.2 nH Real Fabricated Silicon Spiral** | `0.5–14 GHz` (28 pts) | GPU `17.7 s` (`0.38 GB` VRAM)<br>4-core CPU `22.2 s` (`1.23 GB` RAM) | `79.0 s`<br>`3.29 GB` RAM | **`0.51%`** S-RMS vs EMX (`0.33%` in v0.7.3)<br>**`4.55%`** vs wafer VNA (EMX `4.53%`) | `python3 demos/demo_01_silicon_spiral_vna/run.py` |
| **02** | **100–200 GHz Sub-THz D-Band Balun** | `100–200 GHz` (26 pts) | GPU `110.8 s`<br>`3.57 GB` RAM / `1.12 GB` VRAM | `205.8 s`<br>`5.61 GB` RAM | **`0.065 dB`** max `\|ΔS21\|` vs EMX<br>**`0.175 dB`** vs Palace 3D FEM AMR5 | `python3 demos/demo_02_dband_balun_200g/run.py` |
| **03** | **40 nm Ultra-Thin MIM Balun** (`7,811` polys) | `17–22 GHz` (6 pts / 26 pts AFS) | GPU `115.8 s`<br>`4.14 GB` RAM / `1.84 GB` VRAM | `539.9 s`<br>`16.54 GB` RAM | **`2.22%`** vs Palace 3D FEM (EMX `9.56%`)<br>**`4.3×`** lower err · **`4.7×`** faster · **`4.0×`** less RAM | `python3 demos/demo_03_mim_balun_40nm/run.py` |
| **04** | **64-Bypass MOM (`3,840` Fingers) + Dual-Stage RF Chip** | `0.3–15.0 GHz` (50 pts) | GPU `77.7 s` (AFS + MBF)<br>`3.86 GB` RAM / `1.67 GB` VRAM | `5,163.0 s` (`86.1 min`)<br>`116.93 GB` RAM | **`1.59%`** S-RMS vs EMX · `sv_max=0.9934`<br>**`66.5×`** faster · **`30.3×`** less RAM · **`70.0×`** less VRAM | `python3 demos/demo_04_high_bypass_chip_scale/run.py` |

Run all 4 demos or regenerate both English and Chinese 300 DPI posters:

```bash
python3 demos/run_all_demos.py
python3 demos/plot_social_showcase.py --lang both
```

---

## Architecture Overview / 核心架构导览

OpenPEEC unifies single-device extraction and full-chip multi-device simulation behind a single automatic router (`openpeec.router.solve`):

```mermaid
flowchart LR
    IN["GDSII + .proc"] --> PRE["precheck.py\n1-2s Layout Audit"]
    IN --> STACK["stackup.py\nN-Layer .proc Parser"]
    PRE & STACK --> DISC["discovery.py\nPATH/Non-Rect + 3D MOM Taps"]
    DISC --> MESH["mesher.py\nWide Vias + Conformal Strips\n+ Case 2B Ports + Validation"]
    MESH --> ROUTE{"router.py\nmode='auto'\naccuracy='standard|high'"}
    ROUTE -->|"Compact\nGPU MNA<=36k"| DENSE["solver_dense.py\nCUDA / OpenMP Dense LU\n+ FP32-NaN Recovery"]
    ROUTE -->|"Mid-Large / CPU"| HACA["solver_haca.py\nZero-Dense H-ACA\n+ Block-LDU GMRES"]
    ROUTE -->|"Chip-Scale\nGPU MNA>=80k"| FMM["fmm.py + solver_fmm.py\n2.5D ML-bbFMM v2.0\n+ M2L SVD + MBF"]
    DENSE & HACA & FMM --> GREEN["green.py + C++/OpenMP Kernels\nN-Layer Sommerfeld + 4D G4"]
    DENSE & HACA & FMM --> AFS["afs.py\nRead-Only-Exact Loewner/AAA AFS"]
    AFS --> OUT["postprocess.py\nTouchstone .sNp + Honest QA (rc=3)"]
```

### Key Technical Pillars

- **Full-Wave N-Layer Sommerfeld Green's Function (`green.py`, `_fast_green.cpp`)**: Handles arbitrary multi-layer lossy silicon, SOI, and BEOL dielectric stacks (including leading `layer infinity` substrates) with OpenMP-accelerated 64-point Hankel integration and smooth 3-segment cubic spline tables.
- **Analytic 4D Closed-Form Parallel-Plate Potential (`exact_rect_G4`) & Far-Field-Safe Hoer-Love Inductance**: Eliminates quadrature breakdown on ultra-thin dielectrics (e.g., 40 nm Si₃N₄ MIM capacitors) and prevents far-field collinear mutual-inductance cancellation across all C++/OpenMP and CUDA kernels.
- **Distributed Wide Vias, Conformal Angled Strips, Case 2B Wide-Edge Ports & Causal Complex Skin (`mesher.py`, `solver_dense.py`)**: Resolves 3D via current spreading, angled trace geometry, wide cut-cell/oblique boundary port excitation, $t/\delta$-gated thin-metal Z-slicing, and high-frequency internal reactance $X_{\text{eff}}(\omega)$ uniformly across Dense, H-ACA, and FMM engines.
- **Zero-Dense Orientation-Decoupled H-ACA (`solver_haca.py`, `_haca_core.cpp`)**: Hierarchical ACA compression with Block-LDU / Nodal-Schur preconditioned GMRES for both CUDA GPU and CPU OpenMP hosts.
- **2.5D GPU ML-bbFMM v2.0 + Archetype MBF (`fmm.py`, `solver_fmm.py`, `mbf.py`, `_fmm_p2p.cpp`)**: Cross-layer Tucker + canonical half-plane M2L SVD compression with Two-Level Cell-Schur inner smoother, Flexible Block-GMRES, and repeating bypass-MOM Macro Basis Function reuse.
- **Honest Adaptive Frequency Sweep & QA Gate (`afs.py`, `postprocess.py`, `cli.py`)**: Conjugate-symmetric vector Loewner/AAA interpolation keeping exact EM samples strictly unclamped (`protected_indices`), reporting pre-symmetrization `rec_raw_max` and `sv_raw_max`, and returning CLI exit code `3` on QA violation.
- **Pre-Simulation Layout Health Check (`precheck.py`)**: 1–2 second non-destructive audit catching floating pad ports, unstripped active transistors/poly resistors, dummy fill, and seal rings before meshing.

---

## Repository Structure / 仓库目录结构

```text
OpenPEEC/
├── README.md                          # Project overview, benchmarks & quick start
├── LICENSE                            # Apache License 2.0
├── pyproject.toml                     # PEP 621 packaging & `openpeec` CLI entry point
├── requirements.txt                   # Core Python dependencies (+ optional CuPy/Matplotlib)
├── openpeec/                          # OpenPEEC v0.7.3 Python + C++/OpenMP engine
│   ├── cli.py                         # EMX-friendly CLI + honest QA Summary Card (exit code 3)
│   ├── router.py                      # Unified auto-router + --accuracy standard|high tiering
│   ├── stackup.py                     # Plain-text EMX .proc parser
│   ├── precheck.py                    # 1-2 s layout health check & clutter filter
│   ├── discovery.py                   # Repeating MOM & RF-MOM archetype detector
│   ├── mesher.py                      # Adaptive PEEC/MPIE mesher (wide vias, Case 2B ports, 2D skin)
│   ├── green.py                       # N-layer lossy Sommerfeld Green's function
│   ├── mbf.py                         # 3D Galerkin Macro Basis Function pre-solver
│   ├── solver_dense.py                # GPU CUDA + CPU OpenMP Dense solver + FP32-NaN recovery
│   ├── solver_haca.py                 # Zero-Dense H-ACA + Block-LDU GMRES solver
│   ├── fmm.py & solver_fmm.py         # 2.5D GPU ML-bbFMM v2.0 + M2L SVD solver
│   ├── afs.py                         # Loewner/AAA AFS with read-only exact EM samples
│   ├── postprocess.py                 # Touchstone .sNp I/O & honest raw S-parameter QA audit
│   ├── _xp.py & _kernels.py           # GPU/CPU backend shim & multi-ABI kernel loader
│   └── kernels/                       # 4 C++/OpenMP kernels + ABI-aware build.sh
├── tests/
│   └── test_p0_regression.py          # 18 self-contained synthetic-geometry P0 unit tests
├── docs/
│   ├── USER_GUIDE.md                  # Full CLI, QA exit code 3 & workflow guide
│   ├── CODE_READING_GUIDE.md          # 15-minute developer architecture & math map
│   └── assets/                        # 300 DPI bilingual (EN + ZH) showcase figures
├── examples/                          # Lightweight 2-device quick-start examples (IHP SG13G2)
└── demos/                             # Complete 4-benchmark IHP SG13G2 verification suite
```

---

## Documentation / 文档导航

- **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** — Installation, `v0.7.3` P0 hardening & honest QA guide (`sv_raw_max`, `rec_raw_max`, exit code `3`), `--accuracy standard|high`, CLI & EMX syntax table, port annotation rules, and troubleshooting.
- **[Code Reading Guide (`docs/CODE_READING_GUIDE.md`)](docs/CODE_READING_GUIDE.md)** — Complete dataflow diagram, module-by-module index, MNA equations, auto-routing logic, and regression testing guide.
- **[Open-Source Demo Suite (`demos/README.md`)](demos/README.md)** — Detailed setup, hardware disclosures, and reproduction commands for all 4 IHP SG13G2 benchmarks.

---

## Open-Source Attribution / 开源致谢

- **IHP SG13G2 Process Stackup**: Derived from the open-source [IHP-GmbH/IHP-Open-PDK](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 130 nm SiGe BiCMOS PDK (Apache-2.0 License).
- **Silicon VNA & 3D FEM Reference Benchmarks (`demo_01`–`demo_03`)**: Derived from open-source IHP SG13G2 electromagnetic validation examples in [VolkerMuehlhaus/gds2palace_ihp_sg13g2](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2).
- **Zero-NDA Policy**: This repository contains **100% open-source code, stackups, layouts, unit tests, and reference data** with zero proprietary commercial foundry PDK content.

---

## License & Citation / 开源协议与引用

OpenPEEC is released under the **[Apache License 2.0](LICENSE)**.

```bibtex
@software{openpeec_2027,
  author       = {Sylvia Gwen},
  title        = {{OpenPEEC v0.7.3}: Unified Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver with Conformal Meshing, Distributed Wide-Edge Ports, GPU ML-bbFMM v2.0, and Honest QA},
  year         = {2027},
  version      = {0.7.3},
  url          = {https://github.com/sylviagwen/OpenPEEC},
  license      = {Apache-2.0}
}
```
