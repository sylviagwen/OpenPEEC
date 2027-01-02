**English** | [简体中文](README_CN.md)

# OpenPEEC v0.7.5 Open-Source Silicon Blind Benchmark Report
## 8 Zero-NDA On-Chip RF / Sub-THz Layouts (`SPARX160` 80–240 GHz + `IHP SG13G2`)

> [!IMPORTANT]
> **100% Open-Source & Zero-NDA Compliance Statement**: All layouts, process stackups, and reference S-parameter datasets in this benchmark originate exclusively from the public open-source repository [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) (upstream sources: Johannes Kepler University Linz [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) Apache-2.0 / SHL-2.1, [`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) Apache-2.0, and [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) GPL-3.0). All reference comparisons are strictly against **measured silicon wafer VNA data** and **open-source [`awslabs/palace`](https://github.com/awslabs/palace) 3D FEM** (Apache-2.0, plus published openEMS figures). Zero proprietary PDK files or closed-source commercial EDA data were used anywhere in this workflow.

---

## 1. Executive Summary & Engine Provenance

Using **OpenPEEC v0.7.5** (unmodified `python3 -m openpeec.cli run` / `openpeec run` CLI, native kernel ABI `v705`), we executed an honest, end-to-end blind validation across all **8 silicon on-chip passive layouts** in [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite):

- **Group A — SPARX160 Sub-THz Receiver Suite (80–240 GHz, IHP SG13G2 BEOL)**: `sparx160_core` (7-port six-port receiver core, 135.8k DOF), `sparx160_blc` (4-port 90° branch-line coupler), `sparx160_bpf` (2-port hairpin coupled-line bandpass filter), and `sparx160_wpd` (3-port Wilkinson power divider).
- **Group B — IHP SG13G2 130 nm Open SiGe BiCMOS Suite (0.01–200 GHz)**: `ihp_sg13g2_l2n0` (2 nH octagonal spiral inductor), `ihp_sg13g2_l6n2` (6.2 nH 4-turn spiral inductor), `ihp_sg13g2_line880` (880 µm TopMetal2/Metal1 microstrip line), and `ihp_sg13g2_transformer` (5-port center-tapped 30 GHz transformer).

### Key Headline Outcomes

1. **Sub-THz Accuracy & Passivity (80–240 GHz)**:
   - `sparx160_blc`: **2.38% S-RMS** across 80–240 GHz vs. AWS Palace 3D FEM (`1.47°` median phase error, `87.8°` vs. `86.6°` quadrature phase at 160 GHz) in **98.4 s** and **0.82 GB RAM** on 8 CPU threads.
   - `sparx160_bpf`: **4.74% S-RMS**, **0.38 dB** magnitude RMSE (> −40 dB), with an **exact center frequency (`158.4 GHz`) and 3 dB bandwidth (`20.8 GHz`, `150.4–171.2 GHz`)** match to Palace 3D FEM.
   - `sparx160_core` (135,751 MNA DOFs, 7 ports, NVIDIA RTX 4090): Raw blind run exposed a concrete v0.7.5 ground-edge port-attachment bug (`V076-BUG-01`, raw S-RMS **8.34%**). Isolating that single ground label (`P2_G` moved 3.0 µm inward) cut Port-2 `S22` RMS **10.4×** (`33.62% -> 3.22%`) and full 7×7 80–240 GHz S-RMS nearly in half to **4.24%** (**3.59%** across 145–175 GHz, all 4 RF detector peaks matching `158.4 GHz` exact, quadrature detector phase error `-2.9°` to `-4.7°`, **715.9 s / 3.61 GB VRAM**).
   - `sparx160_wpd`: Raw S-RMS **7.73%** (`2.49°` median phase error, **13.4 s / 0.17 GB RAM**), traced via Z-matrix and power-conservation decomposition to an **upstream Palace port-definition artifact** (`published/palace.s3p` suffers 25.2%–27.2% flat power loss across 80–240 GHz because its 7.2 µm P2/P3 vertical lumped-port sheets overhang the 2.51 µm TopMetal2 arms by 65%, injecting `+13.35 Ω` parasitic resistance at Ports 2–3 while `Re(Z11)` matches OpenPEEC to `0.01 Ω`).
2. **IHP SG13G2 Silicon Correlation & Verified Speed / Memory Advantage vs. AWS Palace 3D FEM**:
   - `ihp_sg13g2_line880` (0.5–110 GHz): **2.30% S-RMS vs. AWS Palace 3D FEM** and **3.10% S-RMS vs. Measured VNA** (bare-floor planar stack), solving in **49.1 s (AFS) / 73.4 s (direct)** and **0.52–0.57 GB RAM** on 8 CPU threads (`20,974` DOFs) — **`123×` faster wall-clock (`~246×` fewer core-s), `33×` less RAM, and `82×` fewer DOFs** than the suite's converged AWS Palace v0.19.0 Order-3 run (`6,163.3 s`, `17.0 GB RAM`, `1,718,208` DOFs on 16-core Ryzen 9 5950X; also **`28.7×` faster** than Palace Order-2).
   - `ihp_sg13g2_l6n2` (6.2 nH 4-turn spiral): **111 s / 1.18 GB RAM / 32,461 DOFs** across a wider `0.1–50 GHz` sweep on 8 CPU threads — **`4.1×–18.6×` faster, `14×–34×` less RAM, and `36×–89×` fewer DOFs** than Volker Mühlhaus's published 16-core AWS Palace v0.18 `0–14 GHz` runs (`461–2,085 s`, `16.48–39.82 GB RAM`, `1.16M–2.88M` DOFs).
   - `ihp_sg13g2_transformer` (0.01–200 GHz, 5 ports): **1.22% S-RMS (0.01–60 GHz)**, **1.52% (0.01–110 GHz)**, and **2.65% (0.01–200 GHz)** vs. Palace 3D FEM (`k = 0.7018` vs. `0.7079`, `Lp = 742.4` vs. `749.1 pH`) in **69.6 s / 0.65 GB RAM / 13,596 DOFs**. Both our 10 MHz DC Ohm's Law audit (`Rp = 5.33 Ω`, `Rs = 3.87 Ω` vs. analytical `5.04–5.30 Ω` / `3.72–3.87 Ω`) and Volker Mühlhaus's independent 1.45M-DOF volumetric-skin `'solve_inside_skin'` Palace 0.20.0 study (`Qp = 9.53, Qs = 9.21` in `300 s`, 3-pass AMR `31 min / 21.3 GB`) confirm OpenPEEC matches the true-Q golden reference to **`0.5%` (`Qp = 9.48 vs. 9.53`)** and **`1.6%` (`Qs = 9.36 vs. 9.21`)** while using **`107×` fewer DOFs, `4.3×` less wall time (`8.6×` fewer core-s), and `~10×–33×` less RAM**.
   - `ihp_sg13g2_l2n0` & `ihp_sg13g2_l6n2` (vs. Measured Silicon VNA): OpenPEEC's planarized (`SiO2 = 15.73 µm`) and bare-floor (`SiO2 = 12.73 µm`) stacks cleanly bracket the physical 3D conformal TopMetal2 passivation (`l2n0` SRF: `23.72 < VNA 25.57 < 25.79 GHz`, bare-floor `Sdd11-RMS = 2.48%`, `Q_pk = 23.55 vs. 23.52`; `l6n2` SRF: `10.20 < VNA 11.07 < 11.35 GHz`, bare-floor `0.1–15 GHz S-RMS = 1.85%`, `L@1G = 5.033 vs. 5.009 nH`).
3. **Zero-Cover-Up v0.7.6 Engineering Findings**: Two real OpenPEEC v0.7.5 bugs were caught and isolated with exact root causes: `V076-BUG-01` (unshared wide ground-edge over-grabbing in `openpeec/mesher.py` on `sparx160_core`) and `V076-BUG-02` (AFS `exit=3` false QA failure on ultra-low-loss lines due to `1.3e-6` passivity rounding overshoot + `B6` extremum stall on dense 419-pt non-uniform grids in `ihp_sg13g2_line880`).

---

## 2. Master Benchmark Scorecard (All 8 Layouts)

### Table 2.1 — Solver Mesh, Convergence, Passivity, and Compute Footprint

All 8 layouts passed dry-run topology checks with **`air_bridges = 0`**, **`broken_bridges = 0`**, **`open_ports = 0`**, and **`gmres_converged = True`** (`max_res <= 9.99e-7`). CPU runs executed on an **AMD EPYC CPU (8 OpenMP threads per job, `OPENBLAS_NUM_THREADS=1`)**; the 135.8k-DOF `sparx160_core` executed on a single **NVIDIA RTX 4090 (24 GB VRAM, 4 CPU threads)**.

| # | Layout | Ports | Band (GHz) | Nodes | Filaments | Panels | MNA DOFs | Mode / Device | AFS (Samples / Conv.) | `gmres_max_res` | `sv_raw_max` | `rec_raw_max` | `n_clamped` | Wall (s) | Peak RAM / VRAM |
|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `sparx160_core` (raw) | 7 | 80–240 | 33,168 | 77,493 | 25,090 | 135,751 | H-ACA / RTX 4090 | ON (33 / True) | `9.73e-7` | `0.979187` | `1.31e-7` | 0 | 804.4 | 8.07 GB / 3.57 GB |
| 1b | `sparx160_core` (`P2_G` local) | 7 | 80–240 | 33,168 | 77,493 | 25,090 | 135,751 | H-ACA / RTX 4090 | ON (30 / True) | `9.79e-7` | `0.979183` | `9.42e-8` | 0 | 715.9 | 8.21 GB / 3.61 GB |
| 2 | `sparx160_blc` | 4 | 80–240 | 5,896 | 14,380 | 4,724 | 25,000 | H-ACA / CPU 8T | ON (9 / True) | `9.78e-7` | `0.995129` | `9.54e-8` | 0 | 98.4 | 0.82 GB / — |
| 3 | `sparx160_bpf` | 2 | 80–240 | 13,206 | 27,734 | 10,992 | 51,932 | H-ACA / CPU 8T | ON (17 / True) | `9.18e-7` | `0.979285` | `1.40e-7` | 0 | 400.8 | 2.20 GB / — |
| 4 | `sparx160_wpd` | 3 | 80–240 | 1,666 | 3,374 | 1,508 | 6,548 | H-ACA / CPU 8T | ON (9 / True) | `8.86e-7` | `0.997474` | `2.84e-8` | 0 | 13.4 | 0.17 GB / — |
| 5 | `ihp_sg13g2_l2n0` (1p diff) | 1 (diff) | 0.1–50 | 3,543 | 8,819 | 4,016 | 16,378 | H-ACA / CPU 8T | ON (9 / True) | `9.99e-7` | `0.983459` | `0.00e+0` | 0 | 14.6 | 0.42 GB / — |
| 5b | `ihp_sg13g2_l2n0` (bare-floor) | 1 (diff) | 0.1–50 | 3,543 | 8,819 | 4,016 | 16,378 | H-ACA / CPU 8T | ON (8 / True) | `9.73e-7` | `0.984568` | `0.00e+0` | 0 | 11.5 | 0.42 GB / — |
| 6 | `ihp_sg13g2_l6n2` (planar) | 2 | 0.1–50 | 7,080 | 17,655 | 7,726 | 32,461 | H-ACA / CPU 8T | ON (10 / True) | `9.03e-7` | `0.999348` | `5.50e-8` | 0 | 112.2 | 1.18 GB / — |
| 6b | `ihp_sg13g2_l6n2` (bare-floor) | 2 | 0.1–50 | 7,080 | 17,655 | 7,726 | 32,461 | H-ACA / CPU 8T | ON (10 / True) | `9.45e-7` | `0.999388` | `4.09e-8` | 0 | 110.5 | 1.18 GB / — |
| 7 | `ihp_sg13g2_line880` (AFS)* | 2 | 0.5–110 | 4,812 | 11,902 | 4,260 | 20,974 | H-ACA / CPU 8T | ON (12 / False)* | `9.76e-7` | `1.000000` | `9.01e-8` | 3* | 49.1 | 0.52 GB / — |
| 7b | `ihp_sg13g2_line880` (`--no-afs`) | 2 | 0.5–110 | 4,812 | 11,902 | 4,260 | 20,974 | H-ACA / CPU 8T | OFF (23 direct) | `9.77e-7` | `1.000000` | `1.07e-6` | 0 | 73.4 | 0.57 GB / — |
| 8 | `ihp_sg13g2_transformer` | 5 | 0.01–200 | 2,939 | 6,923 | 3,734 | 13,596 | H-ACA / CPU 8T | ON (12 / True) | `9.47e-7` | `1.000000` | `4.80e-8` | 0 | 69.6 | 0.65 GB / — |

*\*Note on `#7`: `ihp_sg13g2_line880` AFS exited with code 3 (`V076-BUG-02`, `sv_interp_raw = 1.000001` planar / `1.000014` bare-floor, `n_clamped = 3` near 0.5–1.5 GHz), while direct `--no-afs` (`#7b`) exited cleanly with `exit = 0`, `n_clamped = 0`, matching AFS to `0.001 dB`.*

### Table 2.2 — Quantitative S-Parameter & RF FoM Accuracy vs. Open-Source References

| Layout | Reference | Freq Band (Exact Match Pts) | Complex S-RMS (%) | `max \|dS\|` | RMSE dB (> −40 dB) | Median Phase Err (deg) | Key RF FoM Summary (OpenPEEC vs. Reference) |
|---|---|---|---:|---:|---:|---:|---|
| `sparx160_core` (raw) | Palace 3D FEM | 80–240 GHz (101) | **8.34%** | 0.7331 | 1.99 dB | 6.87° | Raw hits `V076-BUG-01` on `P2_G` (`S22` RMS 33.6%); RF peak `158.4/158.4 GHz` |
| `sparx160_core` (`P2_G` local) | Palace 3D FEM | 80–240 GHz (101) / 145–175 (19) | **4.24%** / **3.59%** | 0.1788 / 0.1069 | 1.57 / 1.16 dB | 3.15° / 3.76° | `S22` RMS `3.22%`; `S62` `-6.36/-6.49 dB`; `S77` `-11.53/-11.62 dB`; 6-port phase err `-2.9°..-4.7°` |
| `sparx160_blc` | Palace 3D FEM | 80–240 GHz (101) | **2.38%** | 0.0503 | 0.75 dB | 1.47° | @160G: `S31=-3.09/-3.13`, `S21=-4.51/-4.75`, `S41=-16.42/-16.17 dB`, `Δφ=87.8°/86.6°` |
| `sparx160_bpf` | Palace 3D FEM | 80–240 GHz (101) | **4.74%** | 0.1048 | 0.38 dB | 3.42° | Exact `f0=158.4/158.4 GHz`, exact 3 dB BW `20.8/20.8 GHz`; peak `|S21|=-9.11/-9.87 dB` |
| `sparx160_wpd` | Palace 3D FEM | 80–240 GHz (101) | **7.73%** | 0.1540 | 1.43 dB | 2.49° | @160G: `S21=-3.35/-4.42 dB`, `∠S21=-88.3°/-90.9°`; upstream Palace 65% port overhang (`Re(Z22)=17.6 vs 4.2 Ω`) |
| `ihp_sg13g2_l2n0` (plan / bare) | VNA `die_x2y7` | 0.1–50 GHz (201, `Sdd11`) | **6.31%** / **2.48%** | 0.1963 / 0.1253 | 0.04 / 0.04 dB | 0.18° / 0.27° | `L@1G=1.664/1.674 nH`, `Q_pk=23.55/23.52`, `SRF: 23.72 < VNA 25.57 < 25.79 GHz` |
| `ihp_sg13g2_l6n2` (plan / bare) | VNA `ihp.s2p` | 0.1–15 GHz (162) / 0.1–50 (201) | **2.74% / 1.85%** (15G) | 0.1259 / 0.0801 | 2.65 / 1.39 dB | 0.26° / 0.53° | `L@1G=5.033/5.009 nH`, `Q_pk=15.52/15.96`, `SRF: 10.20 < VNA 11.07 < 11.35 GHz` |
| `ihp_sg13g2_line880` (plan / bare) | Palace 3D FEM | 0.5–110 GHz (201) | **4.41%** / **2.30%** | 0.1171 / 0.0433 | 1.63 / 1.90 dB | 6.31° / 2.50° | @40G: `|S21|=-0.38/-0.39 dB`, `Z0=53.3/52.5 Ω`, `ε_eff=3.48/3.59`; **123× faster than Palace** |
| `ihp_sg13g2_line880` (plan / bare) | VNA `ihp.s2p` | 0.5–110 GHz (220) | **6.41%** / **3.10%** | 0.1785 / 0.0676 | 2.90 / 4.20 dB | 5.57° / 2.15° | @110G: `|S21|=-0.98/-0.89 dB` (Palace `-0.76`), `∠S21=144.1°/145.0°` |
| `ihp_sg13g2_transformer` | Palace 3D FEM | 0.01–60 / 110 / 200 GHz (202) | **1.22% / 1.52% / 2.65%** | 0.0266 / 0.0434 / 0.1069 | 0.35 / 0.30 / 0.55 dB | 0.85° / 1.14° / 1.53° | @30G: `Lp=742/749`, `Ls=970/986 pH`, `k=0.7018/0.7079`; `Qp=9.48` vs Vol-Skin golden `9.53` (`0.5%`) |

---

## 3. Speed, Memory & Unknowns vs. Open-Source AWS Palace 3D FEM

Every AWS Palace wall-clock time, peak RAM, and DOF number below is taken **verbatim from published upstream benchmark logs**—no unpublished numbers are extrapolated or fabricated.

![OpenPEEC v0.7.5 vs. AWS Palace 3D FEM Runtime, Memory & DOF Comparison](../../assets/fig_oss_speedup_ram_vs_palace_v075_en.png)

### Table 3.1 — Verified Upstream Compute Cost Comparison (OpenPEEC v0.7.5 vs. AWS Palace 3D FEM)

> **Hardware Basis Disclosure**: All OpenPEEC CPU runs used **8 OpenMP threads** (AMD EPYC, `OPENBLAS_NUM_THREADS=1`). Published AWS Palace runs executed on **16-core workstations** (`ihp_sg13g2_line880`: 16-core AMD Ryzen 9 5950X, Palace v0.19.0; `ihp_sg13g2_l6n2` & `ihp_sg13g2_transformer`: 16-core workstation `hpz2`, Palace v0.18 / v0.20.0). Because OpenPEEC used half the CPU threads, core-second efficiency gains are **~2× larger** than wall-clock ratios.

| Benchmark & Band | Solver / Configuration | Unknowns (DOF) | Wall-Clock Time | Peak RAM | Speedup / Savings vs. Palace | Upstream Source |
|---|---|---:|---:|---:|---|---|
| **`ihp_sg13g2_line880`**<br>`0.5–110 GHz` | **OpenPEEC v0.7.5** (CPU 8T, AFS / direct) | **20,974** | **49.1 s** / 73.4 s | **0.52–0.57 GB** | Baseline (`2.30%` vs Palace, `3.10%` vs VNA) | This archive |
| | AWS Palace v0.19.0 Order-2 (16C Ryzen 9 5950X) | 589,204 | 1,409.7 s (23.5 m) | — *(unpublished)* | **`28.7×` faster**, **`28.1×` fewer DOFs** | `em-reference-suite` `line880/palace/meta.yaml` |
| | AWS Palace v0.19.0 Order-3 *(converged ref)* | 1,718,208 | **6,163.3 s** (1h 43m) | **17.0 GB** | **`123×` faster** (`~246×` core-s), **`33×` less RAM**, **`82×` fewer DOFs** | `em-reference-suite` `line880/palace/meta.yaml` |
| **`ihp_sg13g2_l6n2`**<br>OP `0.1–50 GHz` vs Pal `0–14 GHz` | **OpenPEEC v0.7.5** (CPU 8T, 3.6× wider band) | **32,461** | **111 s** (1m 51s) | **1.18 GB** | Baseline (`1.85%` 0.1–15G vs VNA) | This archive |
| | AWS Palace v0.18 Vol 2 µm planar (16C `hpz2`) | 1,163,958 | 461 s (7m 41s) | 16.48 GB | **`4.1×` faster**, **`14×` less RAM**, **`36×` fewer DOFs** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| | AWS Palace v0.18 Vol 2 µm conformal (16C) | 1,442,856 | 1,317 s (21m 57s) | 21.19 GB | **`11.9×` faster**, **`18×` less RAM**, **`44×` fewer DOFs** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| | AWS Palace v0.18 Vol 1 µm sign-off conformal | 2,875,590 | **2,085 s** (34m 45s) | **39.82 GB** | **`18.6×` faster**, **`34×` less RAM**, **`89×` fewer DOFs** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| **`ihp_sg13g2_transformer`**<br>`0.01–200 GHz` (5 ports) | **OpenPEEC v0.7.5** (CPU 8T, standard) | **13,596** | **69.6 s** | **0.65 GB** | Matches 1.45M-DOF Vol-Skin Q to **`0.5% / 1.6%`** (`Qp=9.48, Qs=9.36`) | This archive |
| | AWS Palace v0.20.0 1 µm surf-imp *(Q +23–30%)* | 581,542 | 81 s | 6.0 GB | `Qp=12.43, Qs=11.34` (DC R ~40% low); **`9.2×` less RAM**, **`43×` fewer DOFs** | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |
| | AWS Palace v0.20.0 1 µm `'solve_inside_skin'` *(true-Q golden)* | 1,450,000 | **300 s** (5m) | — *(AMR: 21.3 GB)* | **`4.3×` faster** (`8.6×` core-s), **`107×` fewer DOFs** (`Qp=9.53, Qs=9.21, k=0.710`) | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |
| | AWS Palace v0.20.0 3-pass AMR (16C `hpz2`) | — | **1,860 s** (31m) | **21.3 GB** | **`26.7×` faster**, **`33×` less RAM** | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |

### Note on `SPARX160` 4-Layout Suite & `ihp_sg13g2_l2n0` (Unpublished Upstream Timings)

Upstream repositories do not publish exact wall-clock seconds or peak RAM for `ihp_sg13g2_l2n0` or the 4 `SPARX160` layouts, so they are intentionally excluded from the bar chart above. For qualitative context from [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX)'s own README:
- The `wpd` (Wilkinson divider) FEM simulation is noted as the **slowest step** in its regression suite and is **skipped by default**; OpenPEEC v0.7.5 solves `sparx160_wpd` across 80–240 GHz in **`13.4 s` and `0.17 GB` RAM** on 8 CPU threads.
- The 7-port full receiver `core` FEM simulation takes roughly **`20×` the combined runtime** of the three sub-blocks (`blc` + `bpf` + `wpd`) and is therefore **excluded from default `make all`**; OpenPEEC v0.7.5 solves all 135,751 MNA DOFs across 80–240 GHz on a single **NVIDIA RTX 4090** in **`11m 56s` (`715.9 s`) and `3.61 GB` VRAM**.

---

## 4. Faithful Stackup Conversion & Port Mapping Audit

Every stackup `.proc` file in [`./stackups/`](./stackups/) was transcribed verbatim from the YAML stackup definitions in `milanofthe/em-reference-suite/stacks/` without tuning any material constant, thickness, or conductivity:

1. **[`./stackups/sparx_sg13g2_nosub.proc`](./stackups/sparx_sg13g2_nosub.proc)** (from `stacks/sparx_sg13g2_nosub.yaml`, used for all 4 SPARX160 layouts):
   - Open bottom and open top boundaries (`layer infinity 1` at `z < 0` and `z > 18.1303 µm`, verifying `bottom_bc = INF` in `NLayerGreen`).
   - Lossless BEOL oxide `17.7303 µm` (`2.0 µm` spacing + `15.7303 µm` SiO2, $\varepsilon_r = 4.1$) capped by `0.40 µm` Si3N4 passivation ($\varepsilon_r = 6.6$).
   - Exact metal elevations (`z = 3.04..16.2303 µm`) and conductivities (`Metal1` 21.64, `Metal2–Metal5` 23.19, `TopMetal1` 27.80, `TopMetal2` 30.30 MS/m) and vertical via conductivities (`Via1–Via4` 1.66, `TopVia1` 2.191, `TopVia2` 3.143 MS/m). Note: Palace models vias with anisotropic 0.1× lateral conductivity (`[0.1σ, 0.1σ, σ]`), whereas OpenPEEC uses isotropic vertical conductivity `σ` on via filaments (which only carry vertical current).
2. **[`./stackups/ihp_sg13g2_planar.proc`](./stackups/ihp_sg13g2_planar.proc) & [`./stackups/ihp_sg13g2_barefloor.proc`](./stackups/ihp_sg13g2_barefloor.proc)** (from `stacks/ihp_sg13g2.yaml` & `stacks/ihp_sg13g2_transformer.yaml`):
   - Open bottom and open top boundaries (`layer infinity 1`), `180.0 µm` bulk silicon ($\varepsilon_r = 11.9$, $\sigma = 2.0\ \text{S/m} = 50\ \Omega\cdot\text{cm}$), `3.75 µm` EPI silicon ($\varepsilon_r = 11.9$, $\sigma = 5.0\ \text{S/m} = 20\ \Omega\cdot\text{cm}$), ideal `SUBGND` (`L250T0`, `z = 180.0..183.75 µm`, $\sigma = 10^{10}\ \text{S/m}$), and `0.40 µm` Si3N4 passivation ($\varepsilon_r = 6.6$).
   - **Planar vs. Conformal Passivation Transparency**: `stacks/ihp_sg13g2.yaml` defines a 3D conformal `TM2 oxide shell` (`1.9 µm` top, `0.6 µm` sidewall) over `3.0 µm`-thick `TopMetal2` sitting on a `12.7303 µm` oxide floor. Because OpenPEEC uses a 2.5D planar stratified Green's function, we simulated BOTH physical planar bounds without tuning any dielectric constant: (i) **Planarized** (`SiO2 = 15.7303 µm`, matching `ihp_sg13g2_transformer.yaml` and `em-reference-suite`'s own planarization rule), and (ii) **Bare-floor** (`SiO2 = 12.7303 µm`, leaving the upper half of `TopMetal2` in air).
3. **GDS Layers & Non-Conductive Marker Audit**:
   - Upstream GDS files contain non-conductive marker/slit layers explicitly listed under `ignore_layers` in `case.yaml`: `L67T24` (712 Metal5 slit markers in `sparx160_core`/`sparx160_bpf`, ignored by mapping only `Metal5 = L67T0`), `L75T0` (inductor boundary in `l2n0`), `L27T0` (marker in `l6n2`), and port marker polygons `L201T0..L207T0`.
   - Zero conductor polygons were altered. Only exact GDS text labels (`P{k}_S`, `P{k}_G`) were placed at the exact `case.yaml` port segment midpoints on the corresponding signal and return layers so `python3 -m openpeec.cli run` maps every port natively:
     - `sparx160_wpd` `P2`/`P3`: Upstream markers (`L202T0`, `L203T0`) span `y = ±[76.01, 83.21]` across a `2.51 µm` wide TopMetal2 arm (`y = ±[77.10, 79.61]`) at `x = 155.52 µm`; labels were placed centered on the TopMetal2 arm cross-section `(155.52, ±78.355)` directly matching `x = 155.52 µm`.
     - `sparx160_core` `P7`: Coplanar Metal1 resistor-gap port (`0.62 µm` wide, `2.20 µm` gap) with `P7_S` (plus) at `(729.51, 269.34)` and `P7_G` (minus) at `(727.31, 269.34)` on `L8T0`, preserving exact polarity.
     - `ihp_sg13g2_l2n0`: No ground polygon exists in `layout.gds` (`reference: common_node`). Following `em-reference-suite`'s own recommendation, primary extraction uses 1-port series differential (`-p P1=P1_S:P2_S`, strictly passive) paired with an unreferenced 2-port ablation (`-p P1=P1_S -p P2=P2_S --allow-nonpassive-unreferenced`).

---

## 5. Group A Deep Dive: SPARX160 Sub-THz Silicon Suite (80–240 GHz)

![SPARX160 80-240 GHz OpenPEEC v0.7.5 vs AWS Palace 3D FEM](../../assets/fig_oss_sparx160_80_240g_v075.png)

### 5.1 `sparx160_core` (7-Port 160 GHz Six-Port Receiver Core — 135,751 MNA DOFs)

`sparx160_core` integrates the hairpin BPF (`P1` RF input), branch-line couplers, Wilkinson divider (`P2` LO input), four quadrature detector outputs (`P3–P6`), and the coplanar Metal1 termination port (`P7`) across a `730.9 × 772.2 µm` die area (extending to ~0.83 $\lambda_g$ at 240 GHz).

- **Critical v0.7.5 Defect Caught & Proven (`V076-BUG-01`)**:
  - In our pre-solve 3D port-attachment audit, we detected that `P2_G` on `Metal5` at `(721.36, 502.86)` sits within `0.10 µm` of an **unshared `263.44 µm` long vertical boundary** of the Metal5 ground plane (`x = 721.46, y = 277.90..541.34`). Because no other port shares that edge (`_edge_shared_by_other_port == False`), `mesher.py` Case 1B/Case 2 distributed `P2_G` across **45 nodes spanning the entire `263.44 µm` edge** (> $\lambda_g / 4$ at 160 GHz!) instead of matching the `7.2 µm` width of `P2_S`.
  - **Raw blind run** (exact `case.yaml` coordinates): Full 7×7 S-RMS = **8.34%**, driven overwhelmingly by Port 2 (`P2` column S-RMS **15.82%**, `S22` RMS **33.62%**, `S22@160G = -10.43 dB` vs. Palace `-16.32 dB`).
  - **Controlled ablation (`sparx160_core_p2g_local`)**: Moving **only `P2_G`** `3.0 µm` inward to `(718.36, 502.86)` (just past `edge_dist_lim = 2.65 µm`) restored compact 2-node local ground attachment directly beneath the `P2_S` feed. Immediately:
    - `S22` RMS plunged **10.4×** (`33.62% -> 3.22%`, `S22@160G = -17.09 vs. -16.32 dB`);
    - `P2` column S-RMS plunged **6.7×** (`15.82% -> 2.35%`);
    - Full 7×7 80–240 GHz S-RMS dropped nearly in half (**`8.34% -> 4.24%`**), and passband (145–175 GHz) S-RMS reached **`3.59%`** (`RMSE = 1.16 dB`, `med_deg = 3.15°`);
    - All four LO-to-detector paths at 160 GHz match Palace within **`0.13–0.30 dB`** (`S32: -7.43/-7.73`, `S42: -10.42/-10.69`, `S52: -7.11/-7.33`, `S62: -6.36/-6.49 dB`), all four RF-to-detector paths peak at the **exact same frequency (`158.4 GHz`)**, the 6-port quadrature phase constellation `arg(S_k1 / S_k2)` agrees within **`-2.93°` to `-4.67°`** across `P3..P6`, and the miniature `0.62 µm` Metal1 coplanar termination port `P7` achieves **`2.03%`** column S-RMS (`S77@160G = -11.53 vs. -11.62 dB`, `0.09 dB` delta!).
- **Remaining `+1.1 dB` RF-path delta (`S31..S61`)**: RF signal entering `P1` passes straight through the integrated hairpin BPF (`sparx160_bpf`), directly inheriting the `+0.78 dB` BPF passband loss difference analyzed in Section 5.3.

### 5.2 `sparx160_blc` (4-Port 90° Branch-Line Coupler — 25,000 MNA DOFs)

- **Exceptional D-Band / Sub-THz Correlation**: Across the full 80–240 GHz band (101 pts), OpenPEEC v0.7.5 achieves **`2.38%` complex S-RMS**, **`0.0503` max |dS|**, **`0.75 dB` RMSE (> −40 dB)**, and **`1.47°` median phase error** vs. AWS Palace 3D FEM, running in **98.4 s** and **0.82 GB RAM** on 8 CPU threads (9 AFS solves, `sv_raw_max = 0.9951`, `rec = 9.5e-8`, `n_clamped = 0`).
- **160 GHz Coupler FoMs (OpenPEEC vs. Palace)**:
  - Thru `|S21|`: `-4.51` vs. `-4.75 dB` (`+0.24 dB`) | Coupled `|S31|`: `-3.09` vs. `-3.13 dB` (`+0.04 dB`)
  - Return Loss `|S11|`: `-22.31` vs. `-20.67 dB` | Isolation `|S41|`: `-16.42` vs. `-16.17 dB`
  - Amplitude Imbalance `||S21| - |S31||`: `1.41` vs. `1.62 dB` | Quadrature Phase `arg(S21/S31)`: **`87.79°` vs. `86.59°`** (`+1.20°` diff!).
- **Port-Model Ablation (`--equipotential-ports`)**: Identical to 3 decimal places (`2.376%` vs. `2.376%`), because the `7.2 µm` TopMetal2 microstrip width is below `mesher.py`'s `16.0 µm` uniform-source threshold and is already equipotential by default.

### 5.3 `sparx160_bpf` (2-Port Hairpin Coupled-Line Bandpass Filter — 51,932 MNA DOFs)

- **Exact Resonant Frequency & Bandwidth Match**: OpenPEEC v0.7.5 matches Palace 3D FEM at **`f0 = 158.4 GHz`** (exact to the 1.6 GHz grid!) and **`3 dB BW = 20.8 GHz` (`150.4–171.2 GHz`, exact!)**, with full-band S-RMS = **`4.74%`** and in-band/skirt `RMSE_dB (> -40 dB) = 0.38 dB` (`max_dB = 0.89 dB`, `med_deg = 3.42°`), solved in **400.8 s / 2.20 GB RAM** (17 AFS solves, `sv_raw_max = 0.9793`, `n_clamped = 0`).
- **Passband Loss Diagnostic (`-9.11 dB` vs. Palace `-9.87 dB`)**: Running `--accuracy high` on 9 key frequencies (`100.8–219.2 GHz`) yields **`-9.09 dB`** at 158.4 GHz (`0.02 dB` change from `standard`), confirming OpenPEEC's mesh is converged. At 160 GHz, skin depth in `3.0 µm` TopMetal2 is $\delta = 0.229\ \mu\text{m}$ ($t/\delta = 13.1$). The `+0.78 dB` lower loss in OpenPEEC (~`8%` higher resonator unloaded Q) reflects the difference between OpenPEEC's graded volumetric filament skin discretization and Palace's 2D Leontovich surface-impedance BC (run without adaptive mesh refinement) on closely coupled `2.5 µm` hairpin resonators (`V076-PHYS-04`).

### 5.4 `sparx160_wpd` (3-Port Wilkinson Power Divider — 6,548 MNA DOFs)

- **Raw Metrics & Upstream Reference Discovery (`UPSTREAM-REF-01`)**:
  - OpenPEEC solves `sparx160_wpd` in **13.4 s / 0.17 GB RAM** (9 AFS solves, `sv_raw_max = 0.9975`), giving physically clean divider behavior at 160 GHz: `S11 = -27.77 dB`, `S21 = -3.35 dB`, `S31 = -3.36 dB` (`0.34 dB` conductor loss beyond ideal `-3.01 dB` split), `S32 = -7.05 dB` (unterminated WPD without external isolation resistor), and `∠S21 = -88.34°` vs. Palace `-90.89°` (`2.55°` phase diff). Both `--accuracy high` (`-3.38 dB`) and `--equipotential-ports` (`-3.35 dB`) agree to `0.03 dB`.
  - Against `published/palace.s3p` (`S21 = -4.42 dB`), the headline S-RMS is **`7.73%`**. Why does Palace show `1.07 dB` extra insertion loss across the **entire** 80–240 GHz band?
  - **First-Principles Proof via Power Conservation & Z-Matrix**:
    - Power sum $\sum_{k=1}^3 |S_{k1}|^2$ in OpenPEEC is **`93.2%` (80 GHz) → `92.5%` (160 GHz) → `92.4%` (240 GHz)** (physical conductor loss ~`7.5%`). In `published/palace.s3p`, power sum is **`74.8%` (80 GHz) → `73.3%` (160 GHz) → `72.8%` (240 GHz)** — an anomalous, **frequency-independent 25%–27% power loss** despite zero dielectric loss and zero isolation resistor in Palace's public `config.json`!
    - Converting to `Z`-matrices at 80 GHz: at Port 1 (`7.2 µm` port on `7.2 µm` trace), **`Re(Z11) = 0.82 Ω` (OpenPEEC) vs. `0.83 Ω` (Palace)** — an **exact `0.01 Ω` match**! At Ports 2 & 3 (`7.2 µm` port sheet spanning a **`2.51 µm` wide** TopMetal2 arm in `port_information.json`), **`Re(Z22) = 4.22 Ω` (OpenPEEC) vs. `17.57 Ω` (Palace)** — **`+13.35 Ω` of frequency-independent parasitic port resistance** (`20.62 Ω` vs. `6.43 Ω` at 240 GHz) injected because **65% (`4.69 µm / 7.20 µm`) of Palace's 50 Ω resistive lumped-port sheet overhangs bare SiO2 without top metal contact**.

---

## 6. Group B Deep Dive: IHP SG13G2 130 nm Silicon Suite

![IHP SG13G2 4-Layout OpenPEEC v0.7.5 vs VNA & Palace 3D FEM](../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png)

### 6.1 `ihp_sg13g2_l2n0` (2 nH Octagonal Spiral Inductor — 16,378 MNA DOFs)

- **Clean Conformal-Passivation Bracketing vs. Measured Wafer VNA (`die_x2y7` & `die_x5y8`)**:
  - **VNA Wafer Spread**: `L@1G = 1.674 / 1.672 nH`, `Q_pk = 23.52 / 23.11 @ 9.05 GHz`, **`SRF = 25.565 / 25.417 GHz`**.
  - **OpenPEEC Planarized (`SiO2 = 15.73 µm`)**: `L@1G = 1.665 nH` (`-0.5%`), `Q_pk = 22.64 @ 9.63 GHz`, **`SRF = 23.715 GHz`** (`-7.2%` vs. VNA; closer to VNA than IHP's published planar openEMS result of `22.7 GHz`), `Sdd11-RMS = 6.31%` (`14.6 s / 0.42 GB`).
  - **OpenPEEC Bare-Floor (`SiO2 = 12.73 µm`)**: `L@1G = 1.664 nH` (`-0.6%`), **`Q_pk = 23.55 @ 10.25 GHz` (`+0.1%` vs. VNA!)**, **`SRF = 25.794 GHz` (`+0.9%` vs. VNA!)**, **`Sdd11-RMS = 2.48%`** (`2.92%` vs. `die_x5y8`, **`11.5 s / 0.42 GB`**).
- **1-Port Differential vs. 2-Port Unreferenced Ablation**: Running unreferenced `-p P1=P1_S -p P2=P2_S --allow-nonpassive-unreferenced` recovers the **identical** differential impedance (`L = 1.664 nH`, `Q_pk = 22.65`, `SRF = 23.714 GHz`, `Sdd11-RMS = 6.31%`) and `2-port S-RMS = 6.58%`, while exhibiting the expected unreferenced return-to-infinity passivity warning (`sv_raw_max = 1.385`), validating `em-reference-suite`'s 1-port series recommendation for floating inductors.

### 6.2 `ihp_sg13g2_l6n2` (6.2 nH 4-Turn Octagonal Spiral — 32,461 MNA DOFs)

- **Identical Physical Bracket Against Measured Wafer VNA (`ihp.s2p`)**:
  - **Measured VNA**: `L@1G = 5.009 nH`, `Q_pk = 15.96 @ 4.71 GHz`, **`SRF = 11.070 GHz`**.
  - **OpenPEEC Planarized (`SiO2 = 15.73 µm`)**: `L@1G = 5.040 nH` (`+0.6%`), `Q_pk = 14.72 @ 4.57 GHz`, **`SRF = 10.196 GHz`**, `0.1–15 GHz S-RMS = 2.74%` (`0.1–50 GHz = 12.95%`, dominated by post-SRF higher-order modes above `2× SRF`), **`112.2 s / 1.18 GB RAM`**.
  - **OpenPEEC Bare-Floor (`SiO2 = 12.73 µm`)**: `L@1G = 5.033 nH` (`+0.5%`), **`Q_pk = 15.52 @ 5.02 GHz` (`-2.8%`)**, **`SRF = 11.353 GHz` (`+2.5%`)**, **`0.1–15 GHz S-RMS = 1.85%`** (`0.1–50 GHz = 10.55%`, **`110.5 s / 1.18 GB RAM`**).
- Both spirals demonstrate textbook first-principles behavior: the real 3D conformal oxide shell (`0.6 µm` sidewall coating + air trench between `3 µm`-tall TopMetal2 turns) lies squarely between the planarized (`10.20 / 23.72 GHz`) and bare-floor (`11.35 / 25.79 GHz`) planar bounds, closer to bare-floor due to the air trench dominating inter-turn fringing capacitance.
- **Compute Comparison**: On an 8-thread CPU across `0.1–50 GHz`, OpenPEEC (`111 s / 1.18 GB / 32.5k DOFs`) is **`4.1×–18.6×` faster** and uses **`14×–34×` less RAM** than published 16-core AWS Palace v0.18 `0–14 GHz` volumetric runs (`461–2,085 s`, `16.48–39.82 GB RAM`, `1.16M–2.88M` DOFs).

### 6.3 `ihp_sg13g2_line880` (880 µm TopMetal2/Metal1 Microstrip — 20,974 MNA DOFs, 0.5–110 GHz)

- **Three-Way Benchmark (OpenPEEC vs. AWS Palace 3D FEM vs. Measured Silicon VNA)**:
  - **Bare-Floor Stack**: **`2.30%` S-RMS vs. AWS Palace 3D FEM** (`201` exact pts, `med_deg = 2.50°`, `max|dS| = 0.0433`) and **`3.10%` S-RMS vs. Measured VNA** (`220` exact pts, `med_deg = 2.15°`).
  - **Planarized Stack**: **`4.41%` S-RMS vs. Palace** and **`6.41%` S-RMS vs. VNA** (full SiO2 above TopMetal2 raises $\varepsilon_{\text{eff}}$ from `3.48` to `3.78`, lagging phase by ~7° at 110 GHz).
  - **Transmission Line FoMs at 40 GHz & 110 GHz**:
    - @40 GHz: `|S21| = -0.380 dB` (OpenPEEC bare) vs. `-0.392 dB` (Palace) vs. `-0.416 dB` (VNA); `Z0 = 53.34` (bare) / `51.25` (plan) vs. `52.54` (Palace) vs. `50.49 Ω` (VNA); `ε_eff = 3.48` (bare) / `3.78` (plan) vs. `3.59` (Palace) vs. `3.54` (VNA).
    - @110 GHz: `|S21| = -0.976 dB` (OpenPEEC) vs. `-0.755 dB` (Palace) vs. **`-0.889 dB` (VNA)**; `∠S21 = 144.06°` (OpenPEEC bare) vs. `142.19°` (Palace) vs. **`144.96°` (VNA)**. Direct `--no-afs` and `--accuracy high` (`-0.992 dB`) confirm the slight 100–110 GHz loss roll-off is converged substrate-mode physics in OpenPEEC's infinite silicon slab ($\lambda_{\text{Si}} = 790\ \mu\text{m}$), actually **closer to the wafer VNA (`-0.89 dB`)** than Palace's laterally truncated `±195 µm` box (`-0.76 dB`).
- **Compute Efficiency vs. Published Palace Cost** (`cases/ihp_sg13g2_line880/references/palace/meta.yaml`):
  - **AWS Palace v0.19.0 (Order 3, 1.72M unknowns, 16-core Ryzen 9 5950X)**: **`6,163.3 s` (1.71 h)**, **`17.0 GB` RAM** (Order 2: `1,409.7 s`, 589k unknowns).
  - **OpenPEEC v0.7.5 (H-ACA CPU, 21.0k DOFs, 8 threads)**: **`49.1 s`** (AFS) / **`73.4 s`** (23-pt direct `--no-afs`), **`0.52–0.57 GB` RAM** → **`123×` faster wall-clock (`~246×` core-s) and `33×` less RAM** vs. Order 3!

### 6.4 `ihp_sg13g2_transformer` (5-Port 30 GHz Center-Tapped Transformer — 13,596 MNA DOFs, 0.01–200 GHz)

- **Broadband 200 GHz Fidelity**: Across all 25 entries of the 5×5 S-matrix (`202` exact frequencies from 10 MHz to 200 GHz), OpenPEEC achieves **`1.22%` S-RMS (0.01–60 GHz)**, **`1.52%` (0.01–110 GHz)**, and **`2.65%` (0.01–200 GHz)** (`0.55 dB` RMSE, `1.53°` median phase error) in **69.6 s / 0.65 GB RAM** (`sv_raw_max = 1.000000`, `rec = 4.8e-8`, `n_clamped = 0`). Running `--accuracy high` (`187.4 s / 1.71 GB`) confirms full convergence (`1.19%` over 0.01–60 GHz, `1.48%` over 0.01–110 GHz, `2.75%` over 0.01–200 GHz).
- **30 GHz Transformer FoMs**: `Lp = 742.4 pH` vs. Palace `749.1 pH` (`-0.9%`), `Ls = 969.6 pH` vs. `986.3 pH` (`-1.7%`), **`k = 0.7018` vs. `0.7079` (`-0.86%`)**, `|Sdd21| = -4.04` vs. `-3.78 dB`.
- **DC Ohm's Law Proof & Upstream 1.45M-DOF Volumetric-Skin Confirmation (`UPSTREAM-REF-02`)**:
  - At 30 GHz, OpenPEEC yields **`Qp = 9.48`** (`9.74` high) / **`Qs = 9.36`** (`9.64` high) vs. `published/palace.s5p` `12.46` / `11.43`.
  - **10 MHz Pure-DC Audit**: Analytical Ohm's Law ($R = \rho L / A$) from GDS polygons gives Primary = **`5.04–5.30 Ω`** and Secondary = **`3.72–3.87 Ω`**. **OpenPEEC v0.7.5 @ 10 MHz gives `Rp = 5.33 Ω`, `Rs = 3.87 Ω` (exact DC Ohm's Law)**, whereas `published/palace.s5p` gives `Rp = 3.19 Ω`, `Rs = 2.24 Ω` (~40% low because `gds2palace`'s surface-impedance BC applies sheet resistance in parallel to top and bottom faces of extruded metal boxes when $\delta \gg t$).
  - **Independent Upstream Confirmation (`VolkerMuehlhaus/gds2palace_ihp_sg13g2`, `mesh_convergence_transformer/README.md`)**: When the upstream author replaced Palace's 1 µm surface-impedance model (`581,542` DOFs, `81 s`, `6.0 GB`, `Qp = 12.43, Qs = 11.34`) with full volumetric conductor meshing (`'solve_inside_skin'` at 1 µm, **`1,450,000` DOFs, `300 s`** on 16-core `hpz2`; 3-pass AMR **`31 min / 21.3 GB`**), Palace's true-Q reference dropped straight to **`Qp = 9.53, Qs = 9.21, Lp = 0.753 nH, k = 0.710`**—matching OpenPEEC's **13.6k-DOF, `69.6 s`, `0.65 GB`** result to **`0.5%` on `Qp`** and **`1.6%` on `Qs`**!

---

## 7. Controlled Ablation Summary

| Ablation Run | Baseline Comparison | Result | Key Takeaway |
|---|---|---|---|
| `sparx160_core_p2g_local` | vs. `sparx160_core` raw | `8.34% -> 4.24%` (`S22`: `33.6% -> 3.22%`) | Proves `V076-BUG-01` (263 µm unshared ground-edge grab) |
| `sparx160_blc_equipot` | vs. default uniform | `2.376%` vs. `2.376%` (identical) | Narrow `7.2 µm` (`<= 16 µm`) microstrip ports already equipotential |
| `sparx160_wpd_equipot` / `_high` | vs. default standard | `7.729%` / `7.622%` (`S21`: `-3.35` vs `-3.38 dB`) | Confirms OpenPEEC convergence (`0.03 dB`) & Palace overhang artifact |
| `sparx160_bpf_high_9f` | vs. default standard | Peak `|S21|`: `-9.09` vs. `-9.11 dB` | `0.02 dB` mesh convergence; `+0.78 dB` gap is volumetric vs. surface-BC skin loss |
| `line880_noafs_23f` (bare/plan) | vs. 419-pt AFS | `exit=0` (`n_clamped=0`), `0.001 dB` match | Confirms `V076-BUG-02` is purely an AFS QA/stopping bug, not solver error |
| `line880_planar_high_12f` | vs. standard | `@110G |S21|: -0.992 vs -0.989 dB` | Confirms 100–110 GHz substrate-mode roll-off is converged physics |
| `ihp_sg13g2_transformer_high` | vs. standard | `S-RMS(60G): 1.19% vs 1.22%`; `Qp: 9.74 vs 9.48` | Fully converged; matches 1.45M-DOF Vol-Skin golden Q |
| `ihp_sg13g2_l2n0_2p` | vs. 1-port series | `L=1.664 nH`, `SRF=23.714 GHz` (identical `Zdiff`) | Unreferenced 2p has `sv_raw=1.385` (return-to-infinity); 1p series strictly passive |

---

## 8. Honest Defect Audit & Actionable `v0.7.6` Roadmap

> [!WARNING]
> Two genuine OpenPEEC v0.7.5 bugs (`V076-BUG-01`, `V076-BUG-02`) and two physical modeling boundaries (`V076-PHYS-03`, `V076-PHYS-04`) were surfaced by this blind suite. None were masked or fitted.

1. **`V076-BUG-01` (HIGH — `openpeec/mesher.py` Case 1B / Case 2)**:
   - **Root Cause**: When a `:ref` ground label (e.g., `P2_G` in `sparx160_core`) sits within `edge_dist_lim = 2.65 µm` of a long, unshared ground-plane edge (`run_span = 263.44 µm > 16 µm`), `mesher.py` treats the entire ground-plane perimeter as a wide wave-port edge (45 nodes across `> λ_g/4`), severely corrupting port return inductance and `S22` (`33.6%` RMS).
   - **Scheduled `v0.7.6` Fix**: Pass paired signal-port width `w_sig` into `_attach_label_location` for `:ref` pins, and whenever `is_ref_pin` attaches to a ground edge with `run_span > max(2.5 * w_sig, 16.0 µm)`, restrict edge-cell attachment to the local window `±max(0.6 * w_sig, 4.0 µm)` around `best_proj`.
2. **`V076-BUG-02` (MEDIUM — `openpeec/afs.py` lines 665–765 & CLI QA gate)**:
   - **Root Cause**: On ultra-low-loss lines near DC (`sv_raw = 0.999999` on `ihp_sg13g2_line880`), a `1.3e-6` rational-fit rounding wiggle (`sv_interp_raw = 1.0000013`) triggers `n_clamped = 3` and hard `exit = 3` QA failure; simultaneously, on dense non-uniform union grids (`419` pts, min step `0.0025 GHz`), the `B6` extremum scanner stalls on `-45 dB` `|S11|` dips and exits early at `13/40` samples even though `est_max_srms = 3.8e-4 < tol = 1e-3`.
   - **Scheduled `v0.7.6` Fix**: Allow a numerical passivity rounding epsilon (`sv_interp_raw <= 1.0 + 1e-4`) before failing QA on clamped near-lossless points, and guard `unverified_extremum_idx` against already-sampled indices or dips deeper than `-35 dB` when `est_max_srms < 0.5 * tol`.
3. **`V076-PHYS-03` (Physics Limit — 3D Conformal Passivation)**:
   - Planar 2.5D Green's functions cannot explicitly mesh 3D conformal oxide trenches around thick (`3 µm`) `TopMetal2` spirals. Planarized vs. bare-floor runs cleanly bound measured VNA SRF within `[-8%, +2.5%]`. Future enhancement: optional effective-oxide thickness estimator based on turn spacing-to-thickness ratio (`s / t`).
4. **`V076-PHYS-04` (Sub-THz Skin-Effect Calibration at $t/\delta > 10$)**:
   - On 160 GHz coupled-line resonators (`sparx160_bpf`, $t/\delta = 13.1$), OpenPEEC's converged passband loss (`-9.09 dB`) is `0.78 dB` lower than Palace's 2D surface-impedance BC (`-9.87 dB`). Recommend benchmarking a canonical 160 GHz coupled-line resonator against an independent volume-meshed 3D FEM reference to determine whether corner skin-crowding in `mesher.py` needs finer sidewall grading above 150 GHz.

---

## 9. Reproduction Guide, Archive Contents & Upstream Attribution

### 9.1 Files in This Benchmark Archive

- [`README.md`](./README.md) / [`README_CN.md`](./README_CN.md) — Full 8-layout blind benchmark report (English & Simplified Chinese).
- [`oss_8layouts_v075_summary.json`](./oss_8layouts_v075_summary.json) — Machine-readable JSON containing exact CLI flags, mesh/DOF counts, solver & AFS telemetry, unclamped passivity (`sv_raw_max`), pre-symmetrization reciprocity (`rec_raw_max`), and quantitative comparisons across all 8 layouts and ablations.
- [`stackups/sparx_sg13g2_nosub.proc`](./stackups/sparx_sg13g2_nosub.proc) — Open-source IHP SG13G2 BEOL stackup without silicon substrate (transcribed from `milanofthe/em-reference-suite` `stacks/sparx_sg13g2_nosub.yaml`).
- [`stackups/ihp_sg13g2_planar.proc`](./stackups/ihp_sg13g2_planar.proc) — Open-source IHP SG13G2 130 nm BEOL + 183.75 µm silicon stackup, planarized passivation bound (transcribed from `stacks/ihp_sg13g2.yaml` and `stacks/ihp_sg13g2_transformer.yaml`).
- [`stackups/ihp_sg13g2_barefloor.proc`](./stackups/ihp_sg13g2_barefloor.proc) — Open-source IHP SG13G2 bare-floor `SiO2 = 12.7303 µm` bound (transcribed from `stacks/ihp_sg13g2.yaml`) for planar-vs-conformal passivation bracketing.
- High-resolution 300 DPI figures: [`../../assets/fig_oss_speedup_ram_vs_palace_v075_en.png`](../../assets/fig_oss_speedup_ram_vs_palace_v075_en.png), [`../../assets/fig_oss_sparx160_80_240g_v075.png`](../../assets/fig_oss_sparx160_80_240g_v075.png), and [`../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png`](../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png).

### 9.2 Step-by-Step Reproduction

1. **Install OpenPEEC v0.7.5 & compile ABI `v705` C++/OpenMP kernels**:
   ```bash
   git clone https://github.com/sylviagwen/OpenPEEC.git
   cd OpenPEEC
   pip install -e .
   bash openpeec/kernels/build.sh
   openpeec doctor
   ```
2. **Fetch the upstream open-source layouts and reference datasets**:
   ```bash
   git clone https://github.com/milanofthe/em-reference-suite.git
   ```
   Each case directory `em-reference-suite/cases/<case_name>/` provides the unmodified `layout.gds`, port coordinates & `ignore_layers` in `case.yaml`, and open-source reference Touchstone files under `references/palace/` and `references/measured/`.
3. **Add GDS text labels at `case.yaml` port midpoints** (zero conductor polygon edits; see Section 4 for the `sparx160_wpd`, `sparx160_core` `P7`, and `ihp_sg13g2_l2n0` port-mapping details) and run `openpeec` directly against the `.proc` files in [`./stackups/`](./stackups/). Representative commands from [`oss_8layouts_v075_summary.json`](./oss_8layouts_v075_summary.json):
   ```bash
   # Example 1: SPARX160 90-deg Branch-Line Coupler (80-240 GHz, 8-thread CPU, ~98 s)
   python3 -m openpeec.cli run ./layouts/sparx160_blc.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/sparx_sg13g2_nosub.proc \
     --top sparx_blc_em_sim --freq 80:240:1.6 --afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G \
     -o ./outputs/sparx160_blc.s4p

   # Example 2: SPARX160 7-Port Six-Port Core (80-240 GHz, 135.8k DOF, RTX 4090 GPU, ~716 s)
   python3 -m openpeec.cli run ./layouts/sparx160_core_p2g_local.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/sparx_sg13g2_nosub.proc \
     --top sparx_core_em_sim --freq 80:240:1.6 --afs --mode haca --device gpu --threads 4 \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G \
     -p P5=P5_S:P5_G -p P6=P6_S:P6_G -p P7=P7_S:P7_G \
     -o ./outputs/sparx160_core_p2g_local_gpu.s7p

   # Example 3: IHP SG13G2 5-Port 30 GHz Transformer (0.01-200 GHz, 8-thread CPU, ~70 s)
   python3 -m openpeec.cli run ./layouts/ihp_sg13g2_transformer.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/ihp_sg13g2_planar.proc \
     --top Transformer_IMN --freq 0.01,0.02,1:200:1 --afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G -p P5=P5_S:P5_G \
     -o ./outputs/ihp_sg13g2_transformer.s5p

   # Example 4: IHP SG13G2 880 um Microstrip Line (0.5-110 GHz, 8-thread CPU, direct --no-afs)
   python3 -m openpeec.cli run ./layouts/ihp_sg13g2_line880.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/ihp_sg13g2_barefloor.proc \
     --top ihp_sg13g2_line880 --freq 0.5,1,5:110:5 --no-afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G \
     -o ./outputs/ihp_sg13g2_line880_barefloor.s2p
   ```

### 9.3 Upstream Open-Source Projects & Licenses

| Upstream Project | Role in Benchmark | License |
|---|---|---|
| [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) | Standardized 8-layout silicon benchmark suite, YAML stackups, Palace `line880` timing logs & curated reference datasets | Open-source benchmark aggregator |
| [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) | 160 GHz sub-THz six-port receiver passive layouts (`core`, `blc`, `bpf`, `wpd`) | Apache-2.0 / SHL-2.1 |
| [`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) | IHP SG13G2 130 nm SiGe BiCMOS open PDK stackup parameters & measured silicon data | Apache-2.0 |
| [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) | Open-source IHP SG13G2 passive GDS layouts (`l2n0`, `l6n2`, `line880`, `transformer`), Palace `l6n2` & `transformer` volumetric-skin timing/RAM benchmarks | GPL-3.0 |
| [`awslabs/palace`](https://github.com/awslabs/palace) | Open-source 3D finite-element EM solver generating all 3D FEM reference S-parameters | Apache-2.0 |
