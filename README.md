<div align="center">

<p><strong>English</strong> &nbsp;|&nbsp; <a href="README_CN.md">简体中文</a></p>

# OpenPEEC

**Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver for RF, mmWave, Sub-THz & Analog IC**  
**面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的开源全波 2.5D/3D 电磁求解器**

[![Version](https://img.shields.io/badge/version-v0.7.5-2563EB.svg)](https://github.com/sylviagwen/OpenPEEC/releases/tag/v0.7.5)
[![License](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB.svg)](pyproject.toml)
[![Backend](https://img.shields.io/badge/backend-CUDA%20GPU%20%2B%20CPU%20OpenMP-7C3AED.svg)](docs/CODE_READING_GUIDE.md)
[![Tests](https://img.shields.io/badge/pytest-79%2F79%20PASS-059669.svg)](tests/)
[![IHP SG13G2](https://img.shields.io/badge/IHP%20SG13G2-70%2F70%20PASS-059669.svg)](demos/README.md)

<br/>

<img src="docs/assets/openpeec_ihp_social_hero_en.png" alt="OpenPEEC v0.7.5 Benchmark Overview on IHP SG13G2" width="96%"/>

<sub>
300 DPI Posters — English: <a href="docs/assets/openpeec_ihp_social_hero_en.png">Hero (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_portrait_en.png">Portrait (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card_en.png">Sub-THz &amp; MIM (16:9)</a> &nbsp;|&nbsp; 中文版海报：<a href="docs/assets/openpeec_ihp_social_hero.png">横版总览 (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_xhs_portrait.png">竖版信息卡 (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card.png">亚太赫兹与 MIM 专题 (16:9)</a>
</sub>

</div>

---

## Highlights / 核心概览

**OpenPEEC v0.7.5** is a unified full-wave 2.5D/3D PEEC/MPIE electromagnetic extraction engine taking standard **GDSII + plain-text `.proc` stackups** directly to **Touchstone `.sNp` S-parameters** with transparent pre-symmetrization reciprocity and unclamped passivity QA—covering single spiral inductors, 40 nm MIM capacitors, 200 GHz D-Band baluns, and chip-scale multi-device RF frontends on a single CUDA GPU or multi-core CPU.

**OpenPEEC v0.7.5** 提供**单器件到全芯片统一入口**的全波电磁提取管线：直接输入标准 **GDSII 版图** 与纯文本 **`.proc` 工艺栈**，输出标准 **Touchstone `.sNp`** S 参数并自动打印对称化前原始互易（`rec_raw_max`）与未钳位原始无源（`sv_raw_max`）诚实质检卡。

> **Versioning Note**: OpenPEEC adopts standard open-source Semantic Versioning (`0.7.x`), with **`v0.7.5`** as the current Latest Release. See [`CHANGELOG.md`](CHANGELOG.md) for the complete release history.

---

## What's New in v0.7.5 / v0.7.5 核心更新

Building on the `v0.7.3` numerical hardening and honest QA foundation, **`v0.7.5`** resolves Issue `#1`, fixes 5 deep code-review findings, adds high-Q / thick-metal physics improvements, and delivers major CPU/GPU memory and kernel upgrades—backed by **79/79** self-contained regression tests (`0` failures, `0` warnings):

1. **CLI `--freq` Explicit Unit Parsing & OOM Guard (Fixes [#1](https://github.com/sylviagwen/OpenPEEC/issues/1))**:
   - Fixed `_parse_single_freq_hz` so explicit unprefixed `Hz` values (`1Hz`, `1000000000Hz`, `1Hz:3Hz:1Hz`) are parsed strictly in Hz while bare numbers continue to default to GHz; added an upfront sweep-size guard rejecting excessive frequency counts before memory allocation.
2. **5 Critical Code-Review Fixes (`tests/test_review_5findings.py`)**:
   - **Green's Table Diagonal `rho_grid` Coverage (`green.py`, `solver_dense.py`, `solver_haca.py`)**: Extended diagonal/coaxial `rho_grid` bounds monotonically across wide-panel equivalent radii, preventing negative self-potential coefficients (`P_ii < 0`) in native Dense and H-ACA kernels.
   - **GDS Discovery Fidelity (`discovery.py`)**: Fixed nm-unit GDS scaling, nested `AREF` transforms, non-rectangular/riser area accounting, sub-50 nm orthogonal polygon preservation, long narrow 45° trace inscribed coverage, and safe fallback on magnification or non-D4 rotations.
   - **History-Independent Caching (`mesher.py`, `stackup.py`)**: Removed cross-call material/mesh history dependence and tracked `ParsedProcess` mutations in stackup memoization.
   - **Sub-Hz Frequency Endpoints (`cli.py`)**: Preserved exact sub-Hz sweep endpoints and explicit unit suffixes across lists and `start:stop:step` ranges.
   - **Strict `1.0x` GMRES Gate, `--no-afs` Direct Solve & Honest QA Exposure (`solver_haca.py`, `solver_fmm.py`, `router.py`, `afs.py`, `postprocess.py`, `cli.py`)**: Enforced strict `<= 1.0x` GMRES tolerance convergence checks, propagated `gmres_converged` through AFS and Touchstone QA headers, ensured `--no-afs` / `afs=False` solves every requested frequency directly without legacy Dense interpolation, and prevented fabricated `rms_all` metrics on non-overlapping reference grids.
3. **Physics & Numerical Enhancements**:
   - **Thick-Metal Edge Skin-Effect & Causal Complex Skin (`mesher.py`, `solver_dense.py`)**: Enhanced thick-metal edge skin discretization, unified complex skin impedance across Dense/H-ACA/FMM, stabilized complex Sommerfeld contour integration through 100–200 GHz, and extracted complex `C_inf` on lossy dielectrics.
   - **Wide-Port Boundary Option (`--equipotential-ports`)**: Added equipotential wide-edge port boundaries alongside the default uniform current-density wide-edge port excitation.
   - **High-Q Adaptive Frequency Sweep (`afs.py`)**: Refactored high-Q Loewner/AAA adaptive refinement with causal RHP pole guards to eliminate spurious passband notches while keeping exact EM samples strictly read-only (`protected_indices`).
   - **Far-Field FP64 Accumulation GPU Kernel & Kernel ABI `v705` (`solver_dense.py`, `fmm.py`, `_kernels.py`)**: Added FP64 far-field accumulation, dynamic `green.eps_at()` dielectric lookup, `kh_max`-adaptive FMM Chebyshev order, and mandatory `openpeec_kernel_abi_version() == 705` ABI verification on load.
4. **Memory & Performance Upgrades**:
   - **H-ACA `MADV_NOHUGEPAGE` Guard (`_haca_core.cpp`)**: Prevents Linux Transparent Huge Page stalls on large H-ACA buffers.
   - **Zero-Copy Aliasing Fix & Row-Strip CPU Matvec (`solver_haca.py`, `_haca_core.cpp`)**: Eliminated CPU/GPU zero-copy buffer aliasing and removed per-thread full-vector `Y_local` allocations.
   - **Tiered CPU/GPU Schur LU Ordering & Persistent AFS Tree (`solver_haca.py`)**: Applied `MMD_AT_PLUS_A` / `COLAMD` ordering to significantly cut CPU peak RAM while maintaining full-wave speed, with `1x` static H-ACA tree reuse across adaptive frequency sweeps.
   - **FMM VRAM Reclamation & Full-Precision Passivity Audit (`fmm.py`, `solver_fmm.py`, `postprocess.py`)**: Added single-slot work buffers, GMRES `max_krylov_mb` column batching, explicit GPU VRAM reclamation, Touchstone 1.0 default `MA` + `R z0` propagation, and full-precision passivity/reciprocity auditing.

### Open-Source Verification Summary (`v0.7.5`)

| Open-Source Suite / IHP SG13G2 Benchmark | Open-Source / Measured Validation | Honest QA Telemetry | Notes |
|---|---:|---|---|
| **Self-Contained Regression Suite (`tests/`)** | **`79 / 79 PASS`** | `0` failures · `0` warnings | 18 P0 + 48 P1/P2/Perf + 13 Code-Review A1–A5 tests (GPU & CPU) |
| **IHP SG13G2 Full Stress Suite (70 Cases)** | **`70 / 70 PASS`** | `0` air/broken bridges · `0` open ports | Strict unclamped / pre-symmetrization QA (`n_clamped = 0`) |
| **`Demo 01` 6.2 nH Silicon Spiral (`0.5–14 GHz`)** | **`2.92%`** vs Palace 3D FEM · **`4.55%`** vs VNA | `sv_max = 0.9916` · `rec_max = 0` | GPU `17.7 s` (`0.38 GB` VRAM) / 4-core CPU `22.2 s` |
| **`Demo 02` 100–200 GHz D-Band Balun** | **`0.175 dB`** max `\|ΔS21\|` vs Palace AMR5 | `sv_max = 0.9559` · `rec_max = 0` | `0.128 dB` RMS `\|ΔS21\|`, `4.26%` S-RMS, `1.12 GB` VRAM |
| **`Demo 03` 40 nm Ultra-Thin MIM Balun (`7,811` polys)** | **`2.22%`** S-RMS vs Palace AMR2 | `sv_max = 0.9407` · `max \|ΔS21\| = 0.131 dB` | Analytic 4D `G4` + GPU FMM v2.0 (`115.2 s` for 26-pt AFS) |
| **`Demo 04` 64-Bypass MOM (`3,840` Fingers) + RF Chip** | **`77.7 s`** (50 pts AFS + MBF) | `sv_max = 0.9934` · `rec_max = 0` | Single RTX 4090 GPU: `3.86 GB` RAM / `1.67 GB` VRAM |

<div align="center">
<img src="docs/assets/openpeec_ihp_social_mmwave_card_en.png" alt="OpenPEEC Sub-THz 200 GHz, 40nm MIM & 70/70 Validation Card" width="96%"/>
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

This builds the 4 native C++/OpenMP acceleration libraries (`_fast_green.so`, `_fast_kernels.so`, `_haca_core.so`, `_fmm_p2p.so`) exporting ABI `v705`, matched automatically to your host glibc/GCC ABI.

### Step 3: Verify, Test & Run Your First Full-Wave Extraction / 自检、回归与首次求解

```bash
# 1. 2-second environment, kernel ABI v705 & physics self-test
openpeec --version
openpeec doctor

# 2. Run all 79 self-contained synthetic regression tests
pytest -q tests/

# 3. Fast 1-second layout health check (layers, floating ports, unstripped actives, dummy fill)
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc

# 4. Full-wave 1-50 GHz broadband extraction (default --accuracy standard, AFS)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p

# 5. Signoff-grade extraction with --accuracy high (or explicit Hz units, e.g. --freq 1Hz,1MHz,1GHz)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p
```

Or run the bundled open-source quick verification script:

```bash
bash examples/run_examples.sh
```

---

## Reproducible Open-Source Benchmarks (IHP SG13G2) / 开源可复现基准套件

All 4 showcase benchmarks live under [`demos/`](demos/README.md) with 100% open-source Apache-2.0 IHP SG13G2 `.proc` stackups, GDSII layouts, open-source/measured reference Touchstone S-parameters (fabricated silicon wafer VNA measurement and open-source AWS Palace 3D FEM), recorded benchmark telemetry ([`demos/results/benchmark_summary.json`](demos/results/benchmark_summary.json)), honest demo QA verification (`audit_demo_qa` / `verify_demo_outputs`), and the bilingual 300 DPI plotting script ([`demos/plot_social_showcase.py`](demos/plot_social_showcase.py)).

| # | Benchmark | Freq Grid | OpenPEEC Runtime & Memory | Open-Source / Measured Accuracy & Physics | One-Click Repro |
|---|---|---|---:|---|---|
| **01** | **6.2 nH Real Fabricated Silicon Spiral** | `0.5–14 GHz` (28 pts) | GPU `17.7 s` (`1.77 GB` RAM / `0.38 GB` VRAM)<br>4-core CPU `22.2 s` (`1.23 GB` RAM) | **`2.92%`** S-RMS vs Palace 3D FEM<br>**`4.55%`** vs wafer VNA · `sv_max=0.9916` | `python3 demos/demo_01_silicon_spiral_vna/run.py` |
| **02** | **100–200 GHz Sub-THz D-Band Balun** | `100–200 GHz` (26 pts) | GPU `110.8 s` (6 AFS solves)<br>`3.57 GB` RAM / `1.12 GB` VRAM | **`0.175 dB`** max `\|ΔS21\|` vs Palace AMR5<br>**`4.26%`** S-RMS · `sv_max=0.9559` | `python3 demos/demo_02_dband_balun_200g/run.py` |
| **03** | **40 nm Ultra-Thin MIM Balun** (`7,811` polys) | `17–22 GHz` (6 pts / 26 pts AFS) | GPU `115.2 s` (26-pt AFS)<br>`4.14 GB` RAM / `1.84 GB` VRAM | **`2.22%`** S-RMS vs Palace 3D FEM AMR2<br>**`0.131 dB`** max `\|ΔS21\|` · `sv_max=0.9407` | `python3 demos/demo_03_mim_balun_40nm/run.py` |
| **04** | **64-Bypass MOM (`3,840` Fingers) + Dual-Stage RF Chip** | `0.3–15.0 GHz` (50 pts) | GPU `77.7 s` (6 AFS solves + MBF)<br>`3.86 GB` RAM / `1.67 GB` VRAM | Chip-scale `480 × 507 µm` die (`7.08 pF` MOMs)<br>`sv_max=0.9934` · strictly passive & reciprocal | `python3 demos/demo_04_high_bypass_chip_scale/run.py` |

Run all 4 demos with independent honest QA auditing or regenerate both English and Chinese 300 DPI posters:

```bash
python3 demos/run_all_demos.py
python3 demos/plot_social_showcase.py --lang both
```

---

## Independent Open-Source Silicon Blind Benchmark (`em-reference-suite`, 0.01–240 GHz)

To validate **OpenPEEC v0.7.5** end-to-end without tuning any stackup parameter or masking edge cases, we executed an independent blind benchmark across all **8 open-source, zero-NDA silicon passive layouts** in [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) — spanning **SPARX160 80–240 GHz sub-THz passives** (4 layouts up to 135.8k MNA DOFs) and **IHP SG13G2 130 nm SiGe BiCMOS passives** (4 layouts across 0.01–200 GHz) — compared strictly against **measured silicon wafer VNA data** and **open-source [`awslabs/palace`](https://github.com/awslabs/palace) 3D FEM**.

- **Full Report, Ablations & Reproduction Guide**: [`docs/benchmarks/em_reference_suite_v075/README.md`](docs/benchmarks/em_reference_suite_v075/README.md) ([简体中文](docs/benchmarks/em_reference_suite_v075/README_CN.md))
- **Open-Source `.proc` Stackups**: [`docs/benchmarks/em_reference_suite_v075/stackups/`](docs/benchmarks/em_reference_suite_v075/stackups/) (`sparx_sg13g2_nosub.proc`, `ihp_sg13g2_planar.proc`, `ihp_sg13g2_barefloor.proc`)
- **Machine-Readable Telemetry & Metrics JSON**: [`docs/benchmarks/em_reference_suite_v075/oss_8layouts_v075_summary.json`](docs/benchmarks/em_reference_suite_v075/oss_8layouts_v075_summary.json)

### Speed, Memory & Unknowns vs. Open-Source AWS Palace 3D FEM

Strictly using **verified published upstream measurements** (zero extrapolated timings; OpenPEEC CPU runs on **8 OpenMP threads**, AWS Palace runs on **16-core workstations**):

<div align="center">
<img src="docs/assets/fig_oss_speedup_ram_vs_palace_v075_en.png" alt="OpenPEEC v0.7.5 vs. Open-Source AWS Palace 3D FEM Runtime, Memory & DOF Comparison" width="96%"/>
</div>

<br/>

| Benchmark & Band | OpenPEEC v0.7.5 (8-thread CPU) | Published AWS Palace 3D FEM (16-core Workstations) | Verified Advantage & Accuracy Notes |
|---|---|---|---|
| **`ihp_sg13g2_line880`**<br>`0.5–110 GHz` | `20,974` DOF · **`49.1 s`** (AFS) / `73.4 s` (direct)<br>**`0.52–0.57 GB`** RAM | Order-2: `589k` DOF, `1,409.7 s`<br>Order-3 (converged): `1.72M` DOF, **`6,163.3 s`**, **`17.0 GB`** | **`123×` faster** (`~246×` core-s), **`33×` less RAM**, **`82×` fewer DOFs** vs. Order-3 (`28.7×` faster vs. Order-2); **`2.30%`** vs. Palace, **`3.10%`** vs. VNA |
| **`ihp_sg13g2_l6n2`**<br>OP `0.1–50 GHz` vs Pal `0–14 GHz` | `32,461` DOF · **`111 s`** *(3.6× wider band)*<br>**`1.18 GB`** RAM | Vol 2 µm planar: `1.16M` DOF, `461 s`, `16.48 GB`<br>Vol 2 µm conformal: `1.44M` DOF, `1,317 s`, `21.19 GB`<br>Vol 1 µm sign-off: `2.88M` DOF, **`2,085 s`**, **`39.82 GB`** | **`4.1×–18.6×` faster**, **`14×–34×` less RAM**, **`36×–89×` fewer DOFs** across a 3.6× wider sweep; **`1.85%`** (0.1–15G) vs. VNA |
| **`ihp_sg13g2_transformer`**<br>`0.01–200 GHz` (5 ports) | `13,596` DOF · **`69.6 s`**<br>**`0.65 GB`** RAM | Surf-Imp 1 µm *(Q +23–30%)*: `582k` DOF, `81 s`, `6.0 GB` (`Qp=12.43`)<br>Vol-Skin `'solve_inside_skin'` 1 µm *(true-Q golden)*: `1.45M` DOF, **`300 s`** (`Qp=9.53, Qs=9.21`); 3-pass AMR **`31 min / 21.3 GB`** | Matches 1.45M-DOF Vol-Skin golden Q to **`0.5%` (`Qp=9.48 vs. 9.53`) & `1.6%` (`Qs=9.36 vs. 9.21`)** with **`107×` fewer DOFs, `4.3×` faster (`8.6×` core-s), `~10×–33×` less RAM** |
| **`SPARX160` (4 layouts) & `l2n0`** | `wpd`: **`13.4 s / 0.17 GB`** (CPU 8T)<br>`core` (135.8k DOF): **`11m 56s / 3.61 GB VRAM`** (RTX 4090) | Upstream exact timings unpublished (`SG13CMOS_SPARX` README notes `wpd` is slowest regression step / skipped by default, and `core` takes `~20×` the 3 sub-blocks combined / excluded from `make all`) | Transparently excluded from bar chart; full 8-layout telemetry in `oss_8layouts_v075_summary.json` |

### S-Parameter & RF FoM Visual Validation (All 8 Layouts)

<div align="center">
<img src="docs/assets/fig_oss_sparx160_80_240g_v075.png" alt="OpenPEEC v0.7.5 Blind Benchmark — SPARX160 Sub-THz Silicon Suite (80–240 GHz)" width="96%"/>
<br/>
<sub><b>Group A — SPARX160 Sub-THz Silicon Suite (80–240 GHz, IHP SG13G2 BEOL)</b>: OpenPEEC v0.7.5 (solid) vs. AWS Palace 3D FEM (dashed).</sub>
<br/><br/>
<img src="docs/assets/fig_oss_ihp_sg13g2_4layouts_v075.png" alt="OpenPEEC v0.7.5 Blind Benchmark — IHP SG13G2 130 nm Open SiGe BiCMOS Suite" width="96%"/>
<br/>
<sub><b>Group B — IHP SG13G2 130 nm SiGe BiCMOS Suite (0.01–200 GHz)</b>: OpenPEEC v0.7.5 vs. Measured Wafer VNA &amp; AWS Palace 3D FEM.</sub>
</div>

<br/>

### 8-Layout Blind Benchmark Summary (`v0.7.5`)

| Group / Layout | Ports & Band | MNA DOFs / Device | Runtime & Peak Mem | Accuracy vs. Open-Source Reference | Key Physics & Honest QA Highlights |
|---|---|---:|---:|---|---|
| **SPARX160** `sparx160_blc`<br>*(90° branch-line coupler)* | 4p · `80–240 GHz` | 25.0k · CPU 8T | `98.4 s` · `0.82 GB` | **`2.38%`** S-RMS vs. Palace (`1.47°` med. phase) | @160G `Δφ = 87.8° vs. 86.6°` · `sv_raw = 0.9951` · `n_clamped = 0` |
| **SPARX160** `sparx160_bpf`<br>*(hairpin bandpass filter)* | 2p · `80–240 GHz` | 51.9k · CPU 8T | `400.8 s` · `2.20 GB` | **`4.74%`** S-RMS (`0.38 dB` RMSE > −40 dB) | **Exact `f0 = 158.4 GHz` & `3 dB BW = 20.8 GHz`** (`150.4–171.2 GHz`) vs. Palace |
| **SPARX160** `sparx160_core`<br>*(six-port receiver core)* | 7p · `80–240 GHz` | **135.8k** · RTX 4090 | `715.9 s` · `3.61 GB` VRAM | **`4.24%`** full (**`3.59%`** passband) after `P2_G` local fix *(raw `8.34%`)* | Raw exposed `V076-BUG-01`; local `P2_G` cuts `S22` RMS **10.4×** (`33.6% -> 3.22%`), exact `158.4 GHz` RF peaks |
| **SPARX160** `sparx160_wpd`<br>*(Wilkinson divider)* | 3p · `80–240 GHz` | 6.5k · CPU 8T | **`13.4 s`** · `0.17 GB` | `7.73%` raw S-RMS (`2.49°` med. phase) | Clean `92.5%` power sum; Palace `published/palace.s3p` has 65% P2/P3 port overhang (`Re(Z22)=17.6 vs. 4.2 Ω`, `Re(Z11)` matches to `0.01 Ω`) |
| **IHP SG13G2** `ihp_sg13g2_line880`<br>*(880 µm microstrip)* | 2p · `0.5–110 GHz` | 21.0k · CPU 8T | **`49.1 s`** AFS / `73.4 s` `--no-afs`<br>`0.52–0.57 GB` | **`2.30%`** vs. Palace · **`3.10%`** vs. VNA *(bare-floor)* | **`123×` faster & `33×` less RAM** than Palace Ord-3 (`6,163.3 s`, `17.0 GB`); AFS exposes `V076-BUG-02` (`--no-afs` passes `exit=0`) |
| **IHP SG13G2** `ihp_sg13g2_transformer`<br>*(center-tapped 30 GHz xfmr)* | 5p · `0.01–200 GHz` | 13.6k · CPU 8T | `69.6 s` · `0.65 GB` | **`1.22%`** (60G) / **`1.52%`** (110G) / **`2.65%`** (200G) | `k = 0.7018 vs. 0.7079` · **Exact DC Ohm's Law** (`Rp = 5.33 Ω`, `Rs = 3.87 Ω` @ 10 MHz vs. analytical `5.04–5.30 / 3.72–3.87 Ω`; Palace `3.19 / 2.24 Ω`) |
| **IHP SG13G2** `ihp_sg13g2_l2n0`<br>*(2 nH spiral inductor)* | 1p diff · `0.1–50 GHz` | 16.4k · CPU 8T | `11.5–14.6 s` · `0.42 GB` | **`2.48%`** `Sdd11`-RMS *(bare-floor)* vs. VNA | **Clean VNA SRF bracketing**: `23.72 < VNA 25.57 < 25.79 GHz` · `Q_pk = 23.55 vs. 23.52` |
| **IHP SG13G2** `ihp_sg13g2_l6n2`<br>*(6.2 nH 4-turn spiral)* | 2p · `0.1–50 GHz` | 32.5k · CPU 8T | `110.5–112.2 s` · `1.18 GB` | **`1.85%`** (0.1–15G) *(bare-floor)* vs. VNA | **Clean VNA SRF bracketing**: `10.20 < VNA 11.07 < 11.35 GHz` · `L@1G = 5.033 vs. 5.009 nH` |

### Transparently Disclosed Known Issues Scheduled for `v0.7.6`

This blind benchmark surfaced **2 real bugs in `v0.7.5`**, both reproduced cleanly and scheduled for fix in **`v0.7.6`** (see [Section 8 of the full report](docs/benchmarks/em_reference_suite_v075/README.md#8-honest-defect-audit--actionable-v076-roadmap)):

1. **`V076-BUG-01` (HIGH — `openpeec/mesher.py` unshared ground-edge port over-grabbing)**: On `sparx160_core`, ground label `P2_G` sits within `0.10 µm` of an unshared `263.44 µm` Metal5 ground-plane boundary, causing `mesher.py` Case 1B/Case 2 to distribute `P2_G` across 45 nodes (`> λ_g/4` at 160 GHz) instead of matching the `7.2 µm` signal port width (`S22` RMS `33.62%`). Moving `P2_G` `3.0 µm` inward restores local attachment and cuts `S22` RMS **10.4×** (`3.22%`) and full 7×7 S-RMS from `8.34%` to `4.24%`. **Fix for `v0.7.6`**: cap `:ref` ground-edge attachment span to the paired signal-port width window.
2. **`V076-BUG-02` (MEDIUM — `openpeec/afs.py` & CLI QA gate on ultra-low-loss dense non-uniform grids)**: On `ihp_sg13g2_line880` (`sv_raw = 0.999999` near 0.5 GHz, 419-pt non-uniform grid), a `1.3e-6` rational-fit rounding wiggle (`sv_interp_raw = 1.0000013`) triggers `n_clamped = 3` and hard `exit = 3` QA failure while the `B6` extremum scanner stalls on `-45 dB` `|S11|` dips. Direct `--no-afs` exits cleanly (`exit = 0`, `n_clamped = 0`) and agrees to `0.001 dB`. **Fix for `v0.7.6`**: allow a small numerical passivity-rounding epsilon (`1e-4`) before failing QA on near-lossless clamped points and guard `B6` against re-selecting already-sampled indices.

---

## Architecture Overview / 核心架构导览

OpenPEEC unifies single-device extraction and full-chip multi-device simulation behind a single automatic router (`openpeec.router.solve`):

```mermaid
flowchart LR
    IN["GDSII + .proc"] --> PRE["precheck.py\n1-2s Layout Audit"]
    IN --> STACK["stackup.py\nAST-Safe .proc Parser"]
    PRE & STACK --> DISC["discovery.py\nPATH/Non-Rect + 3D MOM Taps"]
    DISC --> MESH["mesher.py\nWide Vias + Edge Skin\n+ Case 2B / Equipotential Ports"]
    MESH --> ROUTE{"router.py\nmode='auto'\naccuracy='standard|high'"}
    ROUTE -->|"Compact\nGPU MNA<=36k"| DENSE["solver_dense.py\nCUDA / OpenMP Dense LU\n+ Far-Field FP64 + NaN Recovery"]
    ROUTE -->|"Mid-Large / CPU"| HACA["solver_haca.py\nZero-Dense H-ACA\n+ Tiered Schur LU + Strict GMRES"]
    ROUTE -->|"Chip-Scale\nGPU MNA>=80k"| FMM["fmm.py + solver_fmm.py\n2.5D ML-bbFMM v2.0\n+ M2L SVD + MBF"]
    DENSE & HACA & FMM --> GREEN["green.py + C++/OpenMP Kernels\nABI v705 Sommerfeld + 4D G4"]
    DENSE & HACA & FMM --> AFS["afs.py\nHigh-Q Read-Only-Exact AFS"]
    AFS --> OUT["postprocess.py\nTouchstone .sNp + Honest QA (rc=3)"]
```

### Key Technical Pillars

- **Full-Wave N-Layer Sommerfeld Green's Function (`green.py`, `_fast_green.cpp`)**: Handles arbitrary multi-layer lossy silicon, SOI, and BEOL dielectric stacks with deformed diagonal Hankel-64 contour stability through 100–200 GHz, complex static `C_inf` extraction on lossy dielectrics, and wide-panel monotonic `rho_grid` splines.
- **Analytic 4D Closed-Form Parallel-Plate Potential (`exact_rect_G4`) & Far-Field-Safe Hoer-Love Inductance**: Eliminates quadrature breakdown on ultra-thin dielectrics (e.g., 40 nm Si₃N₄ MIM capacitors) and prevents far-field collinear mutual-inductance cancellation across all ABI `v705` C++/OpenMP and CUDA kernels.
- **Thick-Metal Edge Skin, Distributed Wide Vias & Wide-Edge Ports (`mesher.py`, `solver_dense.py`)**: Resolves 3D via current spreading, angled trace geometry, thick-metal edge skin effects, uniform-current or `--equipotential-ports` wide-edge port boundaries, $t/\delta$-gated thin-metal Z-slicing, and causal complex skin impedance uniformly across Dense, H-ACA, and FMM engines.
- **Zero-Dense Orientation-Decoupled H-ACA (`solver_haca.py`, `_haca_core.cpp`)**: Hierarchical ACA compression with `MADV_NOHUGEPAGE`, row-strip OpenMP matvec, tiered `MMD_AT_PLUS_A`/`COLAMD` Schur LU ordering, persistent AFS tree reuse, and strict `1.0x` GMRES convergence auditing.
- **2.5D GPU ML-bbFMM v2.0 + Archetype MBF (`fmm.py`, `solver_fmm.py`, `mbf.py`, `_fmm_p2p.cpp`)**: Cross-layer Tucker + canonical half-plane M2L SVD compression with `kh_max`-adaptive Chebyshev order, single-slot work buffers, Flexible Block-GMRES, and repeating bypass-MOM Macro Basis Function reuse.
- **Honest Adaptive Frequency Sweep & QA Gate (`afs.py`, `postprocess.py`, `cli.py`)**: High-Q conjugate-symmetric Loewner/AAA interpolation with causal RHP pole guards, strictly read-only exact EM samples (`protected_indices`), full-precision `rec_raw_max`/`sv_raw_max` telemetry, and CLI exit code `3` on QA violation.

---

## Known Scope & Limitations / 已知适用范围与限制

1. **Planar 2.5D Layered Substrates**: OpenPEEC uses a 2.5D planar multilayer Sommerfeld Green's function targeting DC–200 GHz planar CMOS / BiCMOS / SOI interconnects and passive structures. Non-planar 3D dielectric cavities, wirebond/solder-ball packages, and far-field antenna radiation patterns are outside scope—use a full 3D FEM solver (such as AWS Palace) for those problems.
2. **Passive Extraction Only**: Active transistors (MOS/BJT) and high-sheet-resistance polysilicon resistors must be stripped from the layout before extraction with ports placed at the device terminals (`openpeec check` automatically flags unstripped active cells).
3. **GPU Requirement for `--mode fmm`**: The 2.5D ML-bbFMM v2.0 engine currently requires an NVIDIA CUDA GPU (`cupy`). On CPU-only hosts, `--mode auto` seamlessly runs OpenMP Dense and H-ACA with identical PEEC/MPIE physics.
4. **Plain-Text `.proc` Stackups Only**: Encrypted or proprietary binary stackup formats are not supported.
5. **Unreferenced Single-Ended Ports**: Ports without an explicit local return reference (`:ref`) use return-path-to-infinity semantics, which can physically exhibit `sv_raw_max > 1.005` at high frequencies; specify explicit local ground references (`-p P1=SIG:GND`) for passive S-parameter extraction in circuit simulation.

---

## Repository Structure / 仓库目录结构

```text
OpenPEEC/
├── README.md / README_CN.md           # Bilingual project overview, benchmarks & quick start
├── CHANGELOG.md / CHANGELOG_CN.md     # Bilingual release changelog (v0.7.5, v0.7.3)
├── LICENSE                            # Apache License 2.0
├── pyproject.toml                     # PEP 621 packaging & `openpeec` CLI entry point
├── requirements.txt                   # Core Python dependencies (+ optional CuPy/Matplotlib)
├── openpeec/                          # OpenPEEC v0.7.5 Python + C++/OpenMP engine
│   ├── cli.py                         # Unified CLI, unit-aware --freq & honest QA (exit code 3)
│   ├── router.py                      # Unified auto-router + --accuracy standard|high tiering
│   ├── stackup.py                     # AST-safe plain-text .proc stackup parser
│   ├── precheck.py                    # 1-2 s layout health check & clutter filter
│   ├── discovery.py                   # Repeating MOM & RF-MOM archetype detector
│   ├── mesher.py                      # Adaptive PEEC/MPIE mesher (wide vias, edge skin, Case 2B ports)
│   ├── green.py                       # N-layer lossy Sommerfeld Green's function
│   ├── mbf.py                         # 3D Galerkin Macro Basis Function pre-solver
│   ├── solver_dense.py                # GPU CUDA + CPU OpenMP Dense solver + far-field FP64
│   ├── solver_haca.py                 # Zero-Dense H-ACA + tiered Schur LU + strict GMRES
│   ├── fmm.py & solver_fmm.py         # 2.5D GPU ML-bbFMM v2.0 + M2L SVD solver
│   ├── afs.py                         # High-Q Loewner/AAA AFS with read-only exact EM samples
│   ├── postprocess.py                 # Touchstone .sNp I/O & full-precision honest QA audit
│   ├── _xp.py & _kernels.py           # GPU/CPU backend shim & ABI v705 kernel loader
│   └── kernels/                       # 4 C++/OpenMP kernels (ABI v705) + build.sh
├── tests/
│   ├── test_p0_regression.py          # 18 self-contained synthetic-geometry P0 unit tests
│   ├── test_p1_regression.py          # 48 self-contained P1/P2/performance/QA unit tests
│   └── test_review_5findings.py       # 13 self-contained code-review (A1-A5) regression tests
├── docs/
│   ├── USER_GUIDE.md / USER_GUIDE_CN.md               # Bilingual CLI, QA exit code 3 & workflow guide
│   ├── CODE_READING_GUIDE.md / CODE_READING_GUIDE_CN.md # Bilingual architecture & math map
│   ├── assets/                                        # 300 DPI EN/ZH showcase posters & benchmark plots
│   └── benchmarks/
│       └── em_reference_suite_v075/                   # Bilingual 8-layout blind benchmark report, JSON & .proc stackups
├── examples/                                          # Lightweight 2-device quick-start examples (IHP SG13G2, EN/ZH)
└── demos/                                             # Complete 4-benchmark IHP SG13G2 verification suite (EN/ZH)
```

---

## Documentation / 文档导航

- **[Changelog (`CHANGELOG.md`)](CHANGELOG.md)** ([简体中文](CHANGELOG_CN.md)) — Detailed release notes for `v0.7.5` and `v0.7.3`.
- **[User Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** ([简体中文](docs/USER_GUIDE_CN.md)) — Installation, `v0.7.5` upgrades, honest QA (`sv_raw_max`, `rec_raw_max`, exit code `3`), `--accuracy standard|high`, `--equipotential-ports`, CLI reference table, and troubleshooting.
- **[Code Reading Guide (`docs/CODE_READING_GUIDE.md`)](docs/CODE_READING_GUIDE.md)** ([简体中文](docs/CODE_READING_GUIDE_CN.md)) — Complete dataflow diagram, module-by-module index, MNA equations, auto-routing logic, and regression testing guide.
- **[Open-Source Demo Suite (`demos/README.md`)](demos/README.md)** ([简体中文](demos/README_CN.md)) — Detailed setup, hardware disclosures, honest QA gate, and reproduction commands for all 4 IHP SG13G2 benchmarks.
- **[Quick-Start Examples (`examples/README.md`)](examples/README.md)** ([简体中文](examples/README_CN.md)) — Lightweight IHP SG13G2 spiral inductor & MIM capacitor quick-start examples.
- **[8-Layout Open-Source Silicon Blind Benchmark (`docs/benchmarks/em_reference_suite_v075/README.md`)](docs/benchmarks/em_reference_suite_v075/README.md)** ([简体中文](docs/benchmarks/em_reference_suite_v075/README_CN.md)) — Complete `SPARX160` (80–240 GHz) and `IHP SG13G2` (0.01–200 GHz) blind benchmark report, AWS Palace speed/RAM/DOF comparison, ablations, `v0.7.6` defect roadmap, sanitized telemetry JSON, and open-source [`.proc` stackups (`docs/benchmarks/em_reference_suite_v075/stackups/`)](docs/benchmarks/em_reference_suite_v075/stackups/).

---

## Open-Source Attribution / 开源致谢

- **8-Layout Blind Benchmark Suite**: Layouts, YAML stackup definitions, and curated open-source reference datasets from [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite).
- **SPARX160 160 GHz Sub-THz Receiver Passives**: Open-source layouts from Johannes Kepler University Linz [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) (Apache-2.0 / SHL-2.1).
- **IHP SG13G2 Process Stackup & Silicon PDK**: Derived from the open-source [`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 130 nm SiGe BiCMOS PDK (Apache-2.0).
- **IHP SG13G2 VNA & 3D FEM Reference Examples (`demo_01`–`demo_03` & Group B)**: Derived from open-source IHP SG13G2 electromagnetic validation workflows in [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) (GPL-3.0).
- **3D FEM Reference Solver**: Open-source 3D finite-element S-parameter references generated with [`awslabs/palace`](https://github.com/awslabs/palace) (Apache-2.0).
- **Zero-NDA Policy**: This repository contains **100% open-source code, stackups, layouts, unit tests, and reference data** with zero proprietary foundry PDK content or closed-source tool benchmark artifacts.

---

## License & Citation / 开源协议与引用

OpenPEEC is released under the **[Apache License 2.0](LICENSE)**.

```bibtex
@software{openpeec_2027,
  author       = {Sylvia Gwen},
  title        = {{OpenPEEC v0.7.5}: Unified Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver with Thick-Metal Skin Modeling, Wide-Edge Ports, GPU ML-bbFMM v2.0, and Honest QA},
  year         = {2027},
  version      = {0.7.5},
  url          = {https://github.com/sylviagwen/OpenPEEC},
  license      = {Apache-2.0}
}
```
