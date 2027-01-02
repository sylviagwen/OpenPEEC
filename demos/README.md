**English** | [简体中文](README_CN.md)

# OpenPEEC v0.7.5 — Open-Source IHP SG13G2 Demo Suite

100% open-source, zero-NDA, one-click reproducible electromagnetic verification suite built on the **IHP SG13G2 130 nm SiGe BiCMOS Open-PDK** (Apache-2.0 stackup) and published open-source silicon / 3D FEM benchmarks.

> Every accuracy, wall-clock runtime, and peak memory metric reported in `results/benchmark_summary.json` and rendered in the 300 DPI showcase figures is measured on the **exact same open-source GDSII layout, `.proc` stackup, and frequency grid** comparing **OpenPEEC** against **open-source AWS Palace 3D FEM** and **real fabricated silicon wafer VNA measurements**, together with chip-scale single-GPU resource and physical QA telemetry.

---

## Visual Showcase (300 DPI, English & Chinese)

**English Edition**:
- **16:9 Hero Poster** (GitHub / X / LinkedIn / Keynote): [`results/openpeec_ihp_social_hero_en.png`](results/openpeec_ihp_social_hero_en.png)
- **3:4 Portrait Card** (Mobile / Social Feed): [`results/openpeec_ihp_social_portrait_en.png`](results/openpeec_ihp_social_portrait_en.png)
- **16:9 Sub-THz & 40 nm MIM Card**: [`results/openpeec_ihp_social_mmwave_card_en.png`](results/openpeec_ihp_social_mmwave_card_en.png)

**Chinese Edition (中文版)**:
- **16:9 Hero Poster**: [`results/openpeec_ihp_social_hero.png`](results/openpeec_ihp_social_hero.png)
- **3:4 Portrait Card**: [`results/openpeec_ihp_social_xhs_portrait.png`](results/openpeec_ihp_social_xhs_portrait.png)
- **16:9 Sub-THz & 70/70 Validation Card**: [`results/openpeec_ihp_social_mmwave_card.png`](results/openpeec_ihp_social_mmwave_card.png)

---

## Demo Catalog

| # | Directory | Benchmark Structure | Frequency Grid | Reference Data Included | Key Highlight |
|---|---|---|---|---|---|
| 1 | `demo_01_silicon_spiral_vna/` | Real fabricated 6.2 nH octagonal spiral inductor (`TopMetal2`) | `0.5–14 GHz` (28 pts) | Wafer VNA measurement + AWS Palace 3D FEM | **2.92%** S-RMS vs Palace 3D FEM; **4.55%** vs real silicon VNA; GPU **17.7 s** (`0.38 GB` VRAM) / 4-core CPU **22.2 s** (`1.23 GB` RAM) |
| 2 | `demo_02_dband_balun_200g/` | 100–200 GHz sub-THz D-Band edge-coupled balun | `100–200 GHz` (26 pts) | AWS Palace 3D FEM (AMR5) | **0.175 dB** max `|ΔS21|` (`0.128 dB` RMS, **4.26%** S-RMS) vs 3D FEM; GPU **110.8 s** (`1.12 GB` VRAM) |
| 3 | `demo_03_mim_balun_40nm/` | 40 nm ultra-thin Si₃N₄ MIM balun (7,811 polygons) | `17–22 GHz` (6 pts / 26 pts AFS) | AWS Palace 3D FEM (AMR2) | Analytic 4D `G4` + GPU FMM v2.0 achieves **2.22%** S-RMS (**0.131 dB** max `|ΔS21|`) vs 3D FEM in **115.2 s** (26-pt AFS, **4.14 GB** RAM / **1.84 GB** VRAM) |
| 4 | `demo_04_high_bypass_chip_scale/` | 64-cell tiled bypass MOM (**3,840** fine `0.35 µm` fingers, `7.08 pF`) + dual-stage RF spirals + 7-layer sealring | `0.3–15.0 GHz` (50 pts) | Open-source GDS generator (`gdstk`) + recorded GPU Touchstone | Archetype MBF + GPU 2.5D ML-bbFMM v2.0 + Passive AFS: **77.7 s** (6 AFS solves) · **3.86 GB RAM** · **1.67 GB VRAM** · `sv_max = 0.9934` · strictly passive & reciprocal |

---

## Quick Start (One-Click Reproduction)

Run all 4 demos sequentially and regenerate the 300 DPI showcase posters:

```bash
python3 demos/run_all_demos.py
```

Or run any individual demo:

```bash
# Demo 01: Real silicon VNA spiral (works great on CPU or GPU!)
python3 demos/demo_01_silicon_spiral_vna/run.py

# Demo 02: 100-200 GHz sub-THz D-Band balun
python3 demos/demo_02_dband_balun_200g/run.py

# Demo 03: 40 nm MIM balun (7,811 polygons)
python3 demos/demo_03_mim_balun_40nm/run.py

# Demo 04: 64-bypass (3,840-finger) chip-scale RF frontend
python3 demos/demo_04_high_bypass_chip_scale/run.py

# Re-render all 6 bilingual (EN + ZH) 300 DPI showcase posters from benchmark_summary.json
python3 demos/plot_social_showcase.py --lang both
```

To regenerate the Demo 04 open-source GDSII layout from scratch:

```bash
python3 demos/demo_04_high_bypass_chip_scale/generate_ihp_rf_bypass_chip.py \
  --out demos/demo_04_high_bypass_chip_scale/ihp_64bypass_rf_chip.gds
```

---

## Open-Source Attribution & Provenance

- **Process Stackup (`stackup/ihp_sg13g2.proc`)**: Derived from the open-source [IHP-GmbH/IHP-Open-PDK](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 stackup (Apache-2.0).
- **Silicon VNA & AWS Palace 3D FEM Reference Benchmarks (`demo_01`–`demo_03`)**: Derived from open-source IHP SG13G2 electromagnetic validation examples in [VolkerMuehlhaus/gds2palace_ihp_sg13g2](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2).
- **Chip-Scale Bypass RF Frontend (`demo_04`)**: Programmatically generated with `gdstk` strictly on open-source IHP SG13G2 metal/via layers (`generate_ihp_rf_bypass_chip.py`).
- **Hardware Used for Reference Measurements**:
  - OpenPEEC GPU: `1× RTX 4090 GPU (24 GB VRAM)` + `4-Core Host CPU` (`OMP_NUM_THREADS=4`)
  - OpenPEEC CPU: `4-Core Desktop CPU` (OpenMP, `CUDA_VISIBLE_DEVICES=""`)
