**English** | [简体中文](USER_GUIDE_CN.md)

# OpenPEEC v0.7.5 User Guide

> **Version**: `OpenPEEC v0.7.5` (Semantic Versioning `0.7.x`; see [`CHANGELOG.md`](../CHANGELOG.md))  
> **License**: `Apache License 2.0`  
> **Scope**: Unified full-wave 2.5D/3D PEEC/MPIE electromagnetic solver for RF, mmWave, sub-THz, and analog ICs (standard GDSII + plain-text `.proc` stackups, single-device and chip-scale unified entry point, NVIDIA CUDA GPU acceleration and multi-core CPU OpenMP)

---

## 1. Installation & 1-Minute Setup

### 1.1 Requirements
- **Operating System**: Linux (`x86_64` / `aarch64`) with an OpenMP-capable C++ compiler (`g++ >= 4.8.5`, `g++ >= 8` recommended)
- **Python**: `Python >= 3.8` (core dependencies: `numpy`, `scipy`, `gdstk`)
- **GPU (Optional, recommended for chip-scale and FMM solves)**: NVIDIA CUDA GPU + matching `cupy` package (e.g., `cupy-cuda12x`). CPU-only servers or workstations natively run OpenMP Dense and H-ACA solvers with identical PEEC/MPIE physics.

### 1.2 Install Python Package & Build C++/OpenMP Kernels

```bash
git clone https://github.com/sylviagwen/OpenPEEC.git
cd OpenPEEC

# Install OpenPEEC and the `openpeec` CLI entry point
pip install -e .

# (Optional) Install CuPy on NVIDIA CUDA GPU hosts to enable GPU & FMM v2.0 acceleration
pip install cupy-cuda12x

# Build the 4 native C++/OpenMP acceleration kernels (exporting ABI v705, auto-matched to host glibc/GCC)
bash openpeec/kernels/build.sh
```

### 1.3 Run Environment Self-Test & 79 Regression Tests

```bash
openpeec --version
openpeec doctor
pytest -q tests/
```

Seeing `[OK] OpenPEEC 0.7.5 is healthy and ready to use on ...!` and `79 passed` (`0 warnings`) confirms that Python dependencies, all 4 ABI `v705` C++/OpenMP kernels, GPU/CPU backends, and all regression checks are ready.

---

## 2. v0.7.5 Key Upgrades & Honest QA Gate

While keeping all public CLI and Python APIs backward-compatible, `v0.7.5` focuses on physical modeling fidelity, large-scale memory/runtime performance, 5 code-review fixes, and CLI frequency unit parsing (Fixes `#1`):

1. **CLI `--freq` Explicit Unit Parsing & OOM Guard (Fixes `#1`)**:
   - Fixed `_parse_single_freq_hz` so explicit unprefixed `Hz` values (`1Hz`, `1000000000Hz`, `1Hz:3Hz:1Hz`) resolve strictly in Hz while bare numbers continue to default to GHz; added exact sub-Hz endpoint preservation and upfront grid-size OOM protection.
2. **5 Deep Code-Review Fixes + 79 Self-Contained Regression Tests (`tests/`)**:
   - Extended diagonal/coaxial `rho_grid` coverage in Green's function tables, eliminating negative self-potential coefficients on wide panels in native Dense/H-ACA kernels;
   - Fixed GDS `discovery.py` nm-unit scaling, nested `AREF` transforms, non-rectangular/riser area accounting, sub-50 nm polygon preservation, 45° narrow-trace coverage, and safe fallback on non-D4 rotations/magnification;
   - Removed cross-call history dependence in `mesher.py` / `stackup.py` caches and tracked in-place `ParsedProcess` mutations;
   - Enforced strict `1.0x` GMRES convergence checks, made `--no-afs` completely disable legacy Dense interpolation for direct per-point solves, blocked fabricated `rms_all` metrics on non-overlapping grids, and propagated `gmres_converged` to AFS and Touchstone QA headers.
3. **Physics & Wide-Port Enhancements**:
   - Upgraded thick-metal edge skin discretization, complex Sommerfeld contour integration through 100–200 GHz, and complex static `C_inf` extraction on lossy dielectrics;
   - Added `--equipotential-ports` for equipotential wide-edge ports alongside the default uniform current-density wide-edge port boundary;
   - Refactored high-Q Adaptive Frequency Sweep (AFS) with causal RHP pole guards to eliminate spurious passband notches; added GPU far-field FP64 accumulation and strict ABI `v705` handshake verification.
4. **Memory & Performance Upgrades**:
   - Added `MADV_NOHUGEPAGE` in `_haca_core.cpp` to prevent Linux THP compaction stalls, switched CPU OpenMP matvec to row-strip accumulation (eliminating per-thread full-vector allocations), and fixed CPU/GPU zero-copy buffer aliasing;
   - Applied tiered Schur LU ordering (`MMD_AT_PLUS_A` / `COLAMD`) to slash CPU peak RAM, enabled single-build persistent H-ACA tree reuse across AFS sweeps, and added explicit GPU VRAM reclamation in FMM.
5. **Honest QA Summary Card & Exit Code `3`**:
   - Directly prints pre-symmetrization reciprocity (`rec_raw_max` / `rec_raw_abs`) and unclamped exact-sample passivity (`sv_raw_max`);
   - Exact EM samples in AFS are strictly read-only (never silently clamped); `n_clamped` records only rational-interpolation clamping;
   - Any non-finite value, AFS/GMRES non-convergence, `sv_raw_max > 1.005` on explicitly referenced ports, or `rec_raw_max > 1e-2` prints `[QA FAIL]` and exits with code **`3`**.
6. **Unified `--accuracy standard|high` Tiering**:

| Tier | CLI Flag | Recommended Use Case | Open-Source IHP SG13G2 Reference Behavior |
|---|---|---|---|
| **Standard (Default)** | `--accuracy standard` (optional) | **Daily design iterations, sweeps, batch extraction, routine chip-scale runs** | 70/70 PASS (`0` clamped); tracks wafer VNA (`4.55%` S-RMS) and AWS Palace 3D FEM (40 nm MIM balun `2.22%`, D-Band `0.175 dB` max `\|ΔS21\|`) |
| **High (Signoff)** | `--accuracy high` | **Tapeout signoff, mmWave/D-Band baluns, thick-metal high-Q inductor verification** | Finer mesh, wavelength panel limits, skin slicing, and tighter H-ACA/FMM/GMRES tolerances (~`1.5×–2.5×` runtime of `standard`) |

---

## 3. Three-Step Hands-On Walkthrough (Bundled Open-Source IHP SG13G2 Examples)

Inspect bundled Apache-2.0 IHP SG13G2 examples and ready-to-run commands:

```bash
openpeec examples
```

### Step 1: Fast Layout Health Check (1–2 s, recommended before every solve)

```bash
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc
```

Within 1–2 seconds, `openpeec check` inspects:
- Metal/via layer matches against `.proc` and raw via counts;
- Port label locations and any **floating / un-via'd ports** (e.g., top pads missing downward vias);
- Remaining **unstripped active devices (MOS/BJT) or polysilicon resistors**;
- Presence of Dummy Fill / Seal Ring / bypass MOM arrays;
- Estimated DOFs, recommended solver engine, and memory/runtime budget.

### Step 2: Dry-Run Mesh & Topology Audit (`--dry-run`, no solve)

```bash
openpeec run examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc --dry-run
```

Prints the exact **port mapping table**, exact mesh counts (Nodes / Filaments / Panels / MNA DOFs), post-mesh topology gate (`air_bridges=0 / broken_bridges=0 / open_ports=0`), chosen solver backend, and runtime estimate.

### Step 3: Full-Wave Broadband Solve (Automatic AFS + Honest QA + `.sNp` Output)

```bash
# Example 1: 50 GHz spiral inductor 1-50 GHz daily iteration (default --accuracy standard)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p

# Example 2: Tapeout signoff tier (--accuracy high)
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p

# Example 3: Explicit multi-ground reference ports (standard -p syntax)
openpeec run my_rf_block.gds \
  --proc /path/to/your_stackup.proc \
  --top my_top_cell \
  -p P1=RFIN:RFIN_GN,RFIN_GS \
  -p P2=RFOUT:RFOUT_GN,RFOUT_GS \
  --accuracy high \
  --freq 0:90:1 \
  --out ./my_rf_block.s2p
```

After completion, OpenPEEC prints the **Honest QA Summary Card** reporting port order, output `.sNp` path, frequency count (including AFS exact samples, `converged`, `n_clamped`), accuracy tier, raw passivity `sv_raw_max`, pre-symmetrization reciprocity `rec_raw_max`, peak RAM/VRAM, and wall-clock time. Exit code `0` indicates full QA pass; exit code `3` indicates a QA violation.

---

## 4. CLI Options Quick Reference

| Need | OpenPEEC Flag | Description |
|---|---|---|
| Top cell name | `--top CELL_NAME` | Specify top GDS cell (auto-detected if unique) |
| Stackup file | `--proc xxx.proc` | Plain-text `.proc` stackup (optional `--definitions-file`) |
| Frequency range | `--freq 0:90:1` | `start:stop:step` (bare numbers default to GHz; explicit `Hz`/`kHz`/`MHz`/`GHz`/`THz` supported, e.g., `1Hz:3Hz:1Hz`) |
| Discrete frequencies | `--freq 1Hz,500MHz,10GHz` | Comma-separated frequency list (explicit units supported; bare numbers default to GHz) |
| Linear sweep | `--fmin 0 --fmax 90 --nfreq 91` | Equivalent to `0:90:1` |
| Explicit port mapping | `-p P1=IN:GND -p P2=OUT:GND` | Signal/reference port mapping; supports multi-pin return `P1=IN:GN,GS` |
| Equipotential wide ports | `--equipotential-ports` | Use equipotential wide-edge port boundary (default: uniform current density) |
| Output Touchstone | `-o out.s2p` / `--out out.s2p` | Output Touchstone `.sNp` (optional `--ref-snp` for reference comparison) |
| Port impedance | `--z0 50` | Reference impedance in Ohms (default `50`, propagated through all paths) |
| Accuracy tier | `--accuracy standard\|high` | Default `standard` (daily iteration); `high` for signoff & tight high-frequency coupling |
| Solver engine | `--mode auto\|dense\|haca\|fmm` | Default `auto`; `fmm` requires NVIDIA CUDA GPU |
| Compute device | `--device auto\|gpu\|cpu` | Default `auto` (selects GPU if sufficient free VRAM, else seamlessly runs CPU) |
| CPU thread count | `--threads 8` | Built-in polite default (`4` on `<=32`-core hosts, `8` on `>=64`-core hosts) |
| Disable AFS | `--no-afs` | Completely disable AFS & interpolation; solve every requested frequency directly |
| Force AFS | `--afs` | Enable AFS whenever frequency count `> 6` |
| Bypass precheck block | `--skip-check` | Proceed past `precheck` blocking warnings |
| Dry-run audit only | `--dry-run` | Run precheck + meshing + topology check without solving |

---

## 5. Port Labeling Guidelines & Troubleshooting

### Port Labeling Guidelines
1. **Automatic Pairing Rules** (when `-p` is omitted):
   - Paired labels named `P1_S` / `P1_G`, `P2_S` / `P2_G` (or `*_SIG` / `*_GND`) are **automatically paired** into `P1=P1_S:P1_G`, `P2=P2_S:P2_G`;
   - Other labels are naturally sorted as single-ended ports referenced to global ground;
   - **Recommendation**: For RF/mmWave layouts, explicitly specify local return references with `-p P1=SIG:GND` and verify the printed **port mapping table** before solving.
2. **Label Placement**: Label origins must lie inside or on the boundary of the target metal polygon (on a layer matching `.proc` metal or standard pin layers). Wide boundary ports (`> 16 µm`) automatically enable distributed excitation (uniform current density by default, or equipotential via `--equipotential-ports`). Multiple pads sharing the same label name (e.g., multiple `GND` pads) are automatically connected in parallel.

### Common Errors & Quick Fixes

| Symptom / Error Keyword | Cause | Resolution |
|---|---|---|
| `[QA FAIL]` with exit code `3` | Honest physical QA gate triggered (`sv_raw_max > 1.005`, `rec_raw_max > 1e-2`, AFS/GMRES non-convergence, or NaN/Inf) | Check missing local ground references, floating metal, or extreme mesh distortion; test with `--accuracy high` or `--no-afs` |
| `FLOATING / floating port (vias=0)` | Port placed on a top-metal pad whose exported GDS lacks downward vias | Move the label to connected lower metal or include connecting vias in GDS export |
| `Unstripped active transistor cells` | Active MOS/BJT cells were not stripped from the layout | Strip active devices and high-R poly resistors in the layout editor and place port labels at cut boundaries (or pass `--skip-check` if intentional) |
| `No .proc metal layers matched in GDS` | GDS layer/datatype numbers disagree with `.proc`, or wrong stackup file selected | Check layer map against `--proc` and inspect unmapped layers printed by `openpeec check` |
| `FMM v2.0 engine requires NVIDIA CUDA GPU` | `--mode fmm` passed on a CPU-only host | Remove `--mode fmm` to use `--mode auto` (or `--mode haca`), or run on a CUDA GPU host |
| `Failed to load OpenPEEC C++ kernel` / `ABI version mismatch` | Native kernels not built or mismatched with ABI `v705` | Rebuild from repo root: `bash openpeec/kernels/build.sh` |
| `N candidate top cells found` | GDS contains multiple top-level cells | Specify `--top <CELL_NAME>` |
| Need full Python traceback | Verbose tracebacks hidden by default | Re-run with `--debug` |

---

## 6. Hardware Selection & Built-In Resource Guards

| Workload Type | Recommended Hardware | Recommended Mode | Notes |
|---|---|---|---|
| **Single inductors, transformers, baluns, MIM/MOM caps, standard passives** | Multi-core CPU workstation/server, or any NVIDIA GPU | `--mode auto` (default) | A 4-core CPU solves a 6.2 nH silicon spiral across 28 points in ~20 s |
| **Large layouts, multi-port RF frontends, dense bypass MOM arrays, large `--accuracy high` meshes** | NVIDIA CUDA GPU (`>= 12 GB` VRAM recommended) | `--mode auto` or `--mode fmm` | Unlocks GPU 2.5D ML-bbFMM v2.0 + Macro Basis Functions (MBF) + AFS |
| **Batch sweeps on shared servers** | Shared multi-core server | `--threads 4`–`8` | Avoids memory-bandwidth contention with neighboring jobs |

> **Built-In Safety Guards**: On startup, OpenPEEC automatically pins `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` (preventing nested OpenMP + BLAS thread oversubscription) and reroutes temporary/CUDA cache files to RAM tmpfs (`/dev/shm`) with automatic cleanup on exit whenever root filesystem `/` usage exceeds `92%`.

---

## 7. Known Limitations (Transparent Disclosure)

1. **Active Devices & High-R Poly Resistors Must Be Stripped**: Like other passive EM extractors, MOS/BJT actives and high-sheet-resistance polysilicon resistors must be removed before extraction with ports placed at the cut interfaces (`openpeec check` flags unstripped cell coordinates automatically).
2. **`--mode fmm` (ML-bbFMM v2.0) Requires NVIDIA CUDA GPU**: On CPU-only hosts, `--mode auto` automatically runs OpenMP Dense / H-ACA with identical PEEC/MPIE physics.
3. **Non-Planar 3D Dielectrics / Wirebond Packages / Far-Field Antennas**: OpenPEEC uses a 2.5D planar multilayer Sommerfeld Green's function targeting DC–200 GHz planar CMOS/BiCMOS/SOI interconnects and passives (`0.3–200 GHz` verified across 70/70 IHP SG13G2 cases and `0.01–240 GHz` across the 8-layout blind suite). For 3D dielectric cavities, wirebond/BGA packages, or antenna far-field patterns, pair with a full 3D FEM solver such as AWS Palace.
4. **Plain-Text `.proc` Stackups Only**: Encrypted binary stackup files are not supported.

---

## 8. Bug Reports & Contributions

Bug reports, open-source accuracy benchmarks, and Pull Requests are welcome on GitHub [Issues](https://github.com/sylviagwen/OpenPEEC/issues). Please never upload any NDA-protected layout or `.proc` file; include:

```text
1. Command & flags: e.g. openpeec run demo.gds --proc ihp_sg13g2.proc --accuracy standard --freq 1:50:1 -o out.s2p
2. Observed issue: error message / QA summary card (sv_raw_max / rec_raw_max) / accuracy delta (e.g. L or Q off by X% over XX-XX GHz)
3. Environment output: paste `openpeec --version`, `openpeec doctor`, and `openpeec check ...`
4. Minimal open-source reproducer: public GDS / .proc / reference .sNp (e.g. based on IHP SG13G2)
5. On crash: re-run with `--debug` and attach the last 30 lines of log output
```
