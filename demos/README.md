# OpenPEEC v0.7.3 — Open-Source IHP SG13G2 Demo Suite

100% open-source, zero-NDA, one-click reproducible electromagnetic verification suite built on the **IHP SG13G2 130 nm SiGe BiCMOS Open-PDK** (Apache-2.0 stackup) and published open-source silicon / 3D FEM benchmarks.

> Every accuracy, wall-clock runtime, and peak memory metric reported in `results/benchmark_summary.json` and rendered in the 300 DPI showcase figures is measured on the **exact same GDSII layout, exact same `.proc` stackup, and exact same frequency grid** comparing **OpenPEEC** against **Cadence EMX (8-core CPU)**, **AWS Palace 3D FEM**, and **real fabricated silicon wafer VNA measurements**.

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
| 1 | `demo_01_silicon_spiral_vna/` | Real fabricated 6.2 nH octagonal spiral inductor (`TopMetal2`) | `0.5–14 GHz` (28 pts) | Wafer VNA measurement + EMX + Palace 3D FEM | **0.51%** S-RMS vs EMX; **4.55%** vs real silicon VNA (EMX **4.53%**); pure 4-core CPU **22.2 s** (`3.6×` faster than 8-core EMX) |
| 2 | `demo_02_dband_balun_200g/` | 100–200 GHz sub-THz D-Band edge-coupled balun | `100–200 GHz` (26 pts) | EMX + Palace 3D FEM (AMR5) | **0.065 dB** max `|ΔS21|` vs EMX (`0.175 dB` vs 3D FEM); **1.9×** faster (`1.12 GB` VRAM) |
| 3 | `demo_03_mim_balun_40nm/` | 40 nm ultra-thin Si₃N₄ MIM balun (7,811 polygons) | `17–22 GHz` (6 pts / 26 pts AFS) | Palace 3D FEM (AMR2) + EMX | Analytic 4D `G4` + GPU FMM v2.0 beats EMX on all 3 axes: **4.3×** more accurate vs 3D FEM (**2.22%** vs **9.56%**), **4.7×** faster, **4.0×** less RAM |
| 4 | `demo_04_high_bypass_chip_scale/` | 64-cell tiled bypass MOM (**3,840** fine `0.35 µm` fingers, `7.08 pF`) + dual-stage RF spirals + 7-layer sealring | `0.3–15.0 GHz` (50 pts) | Same-GDS 50-pt EMX + open-source GDS generator | Archetype MBF + GPU 2.5D ML-bbFMM v2.0 + Passive AFS: **77.7 s** / **3.86 GB RAM** (**1.67 GB VRAM**) vs EMX **86.1 min** / **116.9 GB RAM** (**66.5× faster**, **30.3× less RAM**, **70.0× less VRAM**, **1.59% S-RMS**) |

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
  - Cadence EMX Baseline: `8-Core EPYC Server CPU` (`--parallel=8 --simultaneous-frequencies=4`, `--accuracy=standard --double-precision --full-wave --uniform-sources`)
