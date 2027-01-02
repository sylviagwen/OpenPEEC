**English** | [简体中文](CODE_READING_GUIDE_CN.md)

# OpenPEEC v0.7.5 Code Reading Guide (15-Minute Architecture Map)

> **Audience**: OpenPEEC developers, computational EM researchers, and open-source contributors  
> **Version**: `0.7.5` (Semantic Versioning `0.7.x`; single-device + chip-scale unified entry, GPU CUDA + CPU OpenMP dual backend, `--accuracy standard|high` tiering, ABI `v705` handshake, 79 self-contained regression tests)  
> **Repository**: `https://github.com/sylviagwen/OpenPEEC`

---

## 1. End-to-End Dataflow & Unified Entry Point

OpenPEEC v0.7.5 follows a strict **one-solver, one-entry** architecture: whether the input is a single spiral inductor, an ultra-thin MIM capacitor, a 200 GHz sub-THz balun, or a chip-scale RF frontend with dense bypass MOM arrays, every layout travels through the same parsing, precheck, conformal meshing, complex skin-impedance assembly, compressed linear solve, honest physical QA, and Touchstone output pipeline.

```mermaid
flowchart TD
    CLI["openpeec CLI -> cli.py\n(version / doctor / check / run / examples)\nExplicit-unit --freq · --equipotential-ports · QA exit code 3"] --> PRE["precheck.py\n1-2s Layout Audit\n(layers/floating ports/actives/resistors/dummy)"]
    CLI --> ROUTER["router.py\ninspect_gds() + solve()\nUnified Auto-Router + --no-afs Direct Guarantee"]
    ROUTER --> STACK["stackup.py\nparse_proc_file()\nAST-Whitelist .proc Parser + Mutation-Aware Cache"]
    ROUTER --> DISC["discovery.py\ndiscover_from_gds()\nnm GDS / Nested AREF / PATH & Non-Rect / 3D Taps"]
    ROUTER --> MESH["mesher.py\nbuild_gds_mesh() + validate_peec_mesh()\nEdge Skin + Wide Vias + Case 2B / Equipotential Ports"]

    MESH --> DEC{"Auto Engine Dispatch\nmode='auto'"}
    DEC -->|"Compact\nGPU: MNA<=36k\nCPU: F,P<=2.2k"| DENSE["solver_dense.py\nGPUFullWaveBackend + compute_skin_impedance_delta\nDense LU + Far-Field FP64 + FP32-NaN Recovery"]
    DEC -->|"Mid-Large / CPU\nGPU: 36k < MNA < 80k\nCPU: F or P > 2.2k"| HACA["solver_haca.py\nHMatrixGPU + Tiered Schur LU (MMD/COLAMD)\nStrict 1.0x GMRES + Persistent AFS Tree Reuse"]
    DEC -->|"Chip-Scale\nGPU: MNA >= 80k or --mode fmm"| FMM["solver_fmm.py + fmm.py\n2.5D ML-bbFMM v2.0 + kh_max Adaptive p_ord\nSingle-Slot Work Buffers + VRAM Reclamation"]
    DEC -->|"Repeating MBF Arrays"| MBF["mbf.py\nsolve_unit_cell_gpu()\n3D Galerkin Macro Basis Pre-Solver (port_defs)"]

    DENSE & HACA & FMM & MBF --> GREEN["green.py\nNLayerGreen\nN-Layer Complex Sommerfeld + Wide-Panel rho_grid"]
    GREEN & DENSE & HACA & FMM --> KERN["C++/OpenMP Kernels (_kernels.py, ABI v705)\n_fast_green / _fast_kernels / _haca_core (MADV_NOHUGEPAGE) / _fmm_p2p"]
    DENSE & HACA & FMM --> AFS["afs.py\nadaptive_frequency_sweep()\nHigh-Q Loewner/AAA + Causal Pole Guards + Read-Only Exact"]
    AFS --> POST["postprocess.py\ncompute_raw_sparam_metrics() + write_touchstone_snp()\nFull-Precision Passivity/Reciprocity + Non-Overlap Guard"]
```

---

## 2. Module Inventory, Line Counts & Key Symbols (18 Python + 4 C++, 36,177 LOC; +4,510 LOC Tests)

Ordered by recommended reading path (**outside-in: Entry -> Geometry/Physics -> Three Solvers -> Native Kernels -> Regression Tests**):

### A. Entry Points, CLI & Runtime Infrastructure (2,420 LOC, ~3 min)

| Module | LOC | Responsibility | Key Functions / Classes |
|---|---:|---|---|
| `__init__.py` | 69 | Lazy top-level API exports & version `"0.7.5"` | `solve`, `precheck`, `inspect_gds`, `load_process`, `audit_sparams`, `compute_raw_sparam_metrics` |
| `__main__.py` | 5 | Enables `python -m openpeec` | Invokes `cli.main()` |
| `_xp.py` | 179 | **Unified GPU (CuPy) / CPU (NumPy+SciPy) array shim** | `HAS_CUPY`, `cp`, `cpsp`, `lu_factor`, `lu_solve`, `device_summary()`, `FMM_GPU_REQUIRED_MSG` |
| `_kernels.py` | 142 | **Multi-ABI C++/OpenMP dynamic loader + ABI `v705` handshake** | `KERNEL_ABI_VERSION`, `verify_kernel_abi()`, `detect_abi_tag()`, `load_kernel()`, `kernel_status()` |
| `cli.py` | 1,364 | Unified planar EM CLI (explicit `Hz` parsing, OOM sweep guard, `--equipotential-ports`, honest QA summary & exit code `3`) | `cmd_version`, `cmd_doctor`, `cmd_check`, `cmd_run`, `cmd_examples`, `parse_freq_args`, `_infer_auto_ports` |
| `router.py` | 661 | **Unified auto-router** (`accuracy` tiering, `--no-afs` direct solve, Dense / H-ACA / FMM / FullChip + AFS) | `inspect_gds()`, `solve()`, `_solve_mesh_haca_with_afs()` |

### B. Stackup Parsing, Precheck, Archetype Discovery & Meshing (11,462 LOC, ~5 min)

| Module | LOC | Responsibility | Key Functions / Classes |
|---|---:|---|---|
| `stackup.py` | 1,229 | AST-whitelisted `.proc` parser (nominal tolerance stripping, mutation-aware memoization, leading `layer infinity` substrate preservation) | `load_process()`, `parse_proc_file()`, `ParsedProcess` |
| `precheck.py` | 1,236 | 1–2 s tapeout layout health audit (layers, floating ports, unstripped actives/resistors, dummy/sealring, invalid `-p` blocking) | `precheck()`, `filter_gds_clutter()`, `PrecheckReport` |
| `discovery.py` | 1,328 | Hierarchical/flat GDS array discovery (nm scaling, nested `AREF`, non-rect/riser & sub-50 nm preservation, 45° narrow-trace coverage, non-D4 fallback, 3D taps) | `discover_from_gds()`, `_extract_cell_taps()`, `DiscoveryResult`, `DiscoveredArchetype` |
| `mesher.py` | 7,669 | 3-tier adaptive PEEC/MPIE mesher + **thick-metal edge skin, history-independent caches, island-scoped via merging, distributed wide vias, Case 2B/equipotential wide ports & `validate_peec_mesh` audit** | `build_gds_mesh()`, `_heal_cmp_slots_layer()`, `_lookup_via_area_table()`, `_wide_via_subcuts()`, `_extract_parallel_angled_strips()`, `_skin_z_ratio()`, `validate_peec_mesh()` |

### C. Multilayer Green's Function, Post-Processing & Adaptive Frequency Sweep (2,214 LOC, ~2 min)

| Module | LOC | Responsibility | Key Functions / Classes |
|---|---:|---|---|
| `green.py` | 857 | Arbitrary N-layer lossy Sommerfeld Green's function (complex contour anti-oscillation, lossy complex `C_inf`, wide-panel diagonal `rho_grid` extension) | `NLayerGreen`, `batch_eval_green_tables()`, `build_cubic_spline_coeffs()` |
| `afs.py` | 872 | High-Q adaptive frequency sweep (Loewner/AAA + causal RHP pole guards + read-only unclamped exact EM samples + `gmres_converged` aggregation) | `adaptive_frequency_sweep()`, `enforce_strict_passivity_reciprocity()` |
| `postprocess.py` | 485 | Touchstone 1.0/2.0 `.sNp` I/O (default `MA` + `R z0` propagation) + full-precision raw QA metrics + non-overlapping grid guard | `compute_raw_sparam_metrics()`, `read_touchstone_snp()`, `write_touchstone_snp()`, `audit_sparams()` |

### D. Three Core Solvers & Macro Basis Functions (14,845 LOC, ~5 min)

| Module | LOC | Responsibility | Key Functions / Classes |
|---|---:|---|---|
| `mbf.py` | 1,064 | Exact 3D MOM unit-cell pre-solver & Galerkin Macro Basis Functions (supports explicit `port_defs`) | `solve_unit_cell_gpu()`, `solve_rf_mom_substructure_gpu()` |
| `solver_dense.py` | 2,614 | **Full-wave Dense solver** (GPU CUDA + CPU OpenMP) + complex skin impedance + **far-field FP64 GPU kernel + FP32-NaN fallback + unified `afs.py` sweep** | `GPUFullWaveBackend`, `compute_skin_impedance_delta()`, `solve_mesh_dense_gpu()`, `parse_port_specs()`, `build_port_merge_and_excitation()` |
| `solver_haca.py` | 5,529 | **Zero-Dense orientation-decoupled H-ACA solver** (physical half-span bounding boxes, zero-copy aliasing fix, tiered Schur LU `MMD_AT_PLUS_A`/`COLAMD`, persistent AFS tree reuse, strict `1.0x` GMRES gate) | `HMatrixGPU`, `HACAFullWaveBackend`, `StaticZGroupHACA`, `StaticPaugHACA`, `solve_mesh_haca_gpu()`, `solve_fullchip_haca()` |
| `fmm.py` | 3,149 | **2.5D GPU multilayer kernel-independent Chebyshev FMM v2.0 operator** (`kh_max`-adaptive `p_ord`, single-slot buffers, VRAM reclamation, dynamic `green.eps_at()`) | `FMMQuadtree2D`, `FMMOperatorGPU`, `StaticZGroupFMM`, `StaticPaugFMM` |
| `solver_fmm.py` | 2,489 | **ML-bbFMM v2.0 solver integration** (chip-scale floating-island regularization, GMRES `max_krylov_mb` column batching, strict `1.0x` convergence gate & full-chip MBF) | `solve_mesh_fmm_gpu()`, `solve_fullchip_fmm()` |

### E. Native C++/OpenMP Acceleration Kernels (`openpeec/kernels/`, 5,236 LOC, ABI `v705`)

| File | LOC | Responsibility | Built Artifact (Local Only, Untracked) |
|---|---:|---|---|
| `_fast_green.cpp` | 630 | 64-point complex-contour Hankel / Sommerfeld OpenMP batch integrator (ABI `v705`) | `prebuilt/<abi>/_fast_green.so` |
| `_fast_kernels.cpp` | 934 | Far-field-safe Hoer-Love mutual inductance, closed-form `exact_rect_G4`, Wilton/Ghosh, CPU Dense assembly (ABI `v705`) | `prebuilt/<abi>/_fast_kernels.so` |
| `_haca_core.cpp` | 2,551 | H-ACA near/far assembly, `MADV_NOHUGEPAGE` THP guard, row-strip OpenMP matvec, block-diagonal inversion (ABI `v705`) | `prebuilt/<abi>/_haca_core.so` |
| `_fmm_p2p.cpp` | 1,121 | FMM symmetric upper-triangular near-field P2P static geometry precomputation & frequency assembly (ABI `v705`) | `prebuilt/<abi>/_fmm_p2p.so` |

### F. 100% Self-Contained Regression Suite (`tests/`, 4,510 LOC, 79 Tests)

| File | LOC | Tests | Coverage |
|---|---:|---:|---|
| `tests/test_p0_regression.py` | 870 | 18 | Synthetic-geometry P0-1 through P0-16, P1-9 multi-pad parallel ports & $t/\delta > 1.2$ thin-metal gates |
| `tests/test_p1_regression.py` | 2,960 | 48 | Complex Sommerfeld contour, lossy `C_inf`, AST-safe parser, H-ACA/FMM memory & tree reuse, Touchstone/QA gates, wide ports, demo QA gates |
| `tests/test_review_5findings.py` | 680 | 13 | 5 independent code-review fixes (A1 Green `rho_grid`, A2 GDS discovery, A3 history-free caching, A4 explicit Hz/sub-Hz parsing, A5 `--no-afs` & strict `1.0x` GMRES gate) |

> **Cross-Platform ABI Mechanism**: `openpeec/kernels/build.sh` compiles shared libraries into `openpeec/kernels/prebuilt/<abi>/` matched to host glibc & GCC (`-std=c++11` or `-std=c++17`), and `_kernels.py` verifies `openpeec_kernel_abi_version() == 705` at load time to prevent stale-binary `CXXABI` or struct-offset mismatches.

---

## 3. Core Physics Equations & Unified Solver Dispatch

### 3.1 Frequency-Domain PEEC/MPIE MNA System

For any 3D multilayer conductor network at angular frequency $\omega = 2\pi f$, OpenPEEC assembles and solves the symmetric Modified Nodal Analysis (MNA) system:

$$
\begin{bmatrix}
Z_f(\omega) & 0 & -A^T \\
0 & P(\omega) & -S^T \\
A & j\omega S & Y_{\text{port}} + Y_{\text{MBF}}(\omega)
\end{bmatrix}
\begin{bmatrix}
I \\ Q \\ V
\end{bmatrix}
=
\begin{bmatrix}
0 \\ 0 \\ \frac{2}{Z_0} E_{\text{ports}}
\end{bmatrix}
$$

- **$Z_f(\omega) = R_{\text{eff}}(\omega) + j X_{\text{eff}}(\omega) + j\omega L_f \cos(k_A R) + \text{rad} + \Delta G_A^{xx}(\rho, z_i, z_j) \cdot (\mathbf{l}_i \cdot \mathbf{l}_j)$**:
  - **Kramers-Kronig causal complex skin impedance (`compute_skin_impedance_delta`)**: Computes AC resistance $R_{\text{eff}}(\omega)$ and internal inductance correction $X_{\text{eff}}(\omega)$ for thick-metal surface and edge filaments, injected uniformly across Dense (CUDA & OpenMP), H-ACA, and FMM diagonals;
  - **Hardened Hoer-Love mutual inductance (P0-1)**: Switches collinear far-field filaments to high-precision quadrature to prevent catastrophic floating-point cancellation;
  - Intra-layer z-split vertical connectors and port virtual filaments (`length <= 1e-8 m`) enforce $L_{zz}=0, \text{dot}=0$ (pure series resistance);
  - High-frequency radiation uses a Bochner positive-definite sinc kernel to preserve passivity.
- **$P(\omega) = c_\infty P_0 + \Delta G_\phi(\rho, z_i, z_j)$**:
  - Close parallel rectangular panels use the **analytic 4D closed-form potential `exact_rect_G4`**, eliminating numerical quadrature error on ultra-thin MIM dielectrics (e.g., 40 nm Si₃N₄);
  - Lossy dielectric stacks use complex static $c_\infty$ and extended diagonal `rho_grid` splines to guarantee positive self-potentials on wide panels.
- **Port Excitation & Honest Post-Processing (`mesher.py`, `solver_dense.py`, `postprocess.py`)**:
  - Wide-edge ports support uniform current-density weighting (default) and `--equipotential-ports` equipotential boundaries;
  - Extracts $S = E_{\text{ports}}^T V - I_p$ and records full-precision pre-symmetrization `rec_raw_max` and unclamped `sv_raw_max` via `compute_raw_sparam_metrics`.

### 3.2 Unified Routing Flow inside `router.solve()`

```text
router.solve(gds, proc, freqs, mode="auto", accuracy="standard", ...)
  │
  ├─ 1. inspect_gds()             -> polygon count, hierarchy depth, discovery.py repeating MOM detection
  │
  ├─ 2. Accuracy tiering (accuracy="standard" | "high"):
  │    ├─ standard                -> compact DOFs + full physics (wide vias / angled traces / edge skin / wide ports)
  │    └─ high                    -> refined mesh & skin slicing (tapeout signoff & tight high-frequency coupling)
  │
  ├─ 3. Engine dispatch (mode="auto"):
  │    ├─ Repeating bypass array (n_caps >= 4) -> solve_fullchip_haca() (or --mode fmm -> solve_fullchip_fmm())
  │    ├─ Standalone MOM unit cell             -> solve_unit_cell_gpu() (passes port_defs, GPU CUDA / CPU OpenMP)
  │    └─ General layout after build_gds_mesh() + validate_peec_mesh():
  │         ├─ GPU: MNA <= 36k                 -> solve_mesh_dense_gpu() (CUDA Dense LU + far-field FP64 + NaN recovery)
  │         ├─ GPU: 36k < MNA < 80k            -> solve_mesh_haca_gpu()  (GPU H-ACA + persistent AFS tree + strict GMRES)
  │         ├─ GPU: MNA >= 80k                 -> solve_mesh_fmm_gpu()   (GPU 2.5D ML-bbFMM v2.0 + M2L SVD)
  │         ├─ CPU: F <= 2.2k & P <= 2.2k      -> solve_mesh_dense_gpu() (OpenMP Dense + SciPy LU)
  │         └─ CPU: F > 2.2k or P > 2.2k       -> solve_mesh_haca_gpu()  (OpenMP H-ACA + tiered Schur LU / GMRES)
  │
  └─ 4. Frequency sweep & honest QA:
       ├─ CLI nfreq >= 25 (without --no-afs)   -> wraps afs.adaptive_frequency_sweep() (high-Q + read-only exact)
       ├─ --no-afs / afs=False                 -> disables all interpolation, solves every point directly
       └─ Writes standard Touchstone .sNp + prints honest QA summary card (exit code 3 on violation)
```

---

## 4. Quick Contributor & Regression Testing Map

- **Run all 79 self-contained regression tests**: `pytest -q tests/`
- **Layer / `.proc` stackup parsing**: `openpeec/stackup.py` (`parse_proc_file`) and `openpeec/discovery.py`
- **Meshing, edge skin, wide vias, wide ports & topology audit**: `openpeec/mesher.py`
- **Complex skin impedance or Dense/far-field kernels**: `openpeec/solver_dense.py`
- **H-ACA / FMM solvers & strict GMRES gates**: `openpeec/solver_haca.py`, `openpeec/fmm.py`, `openpeec/solver_fmm.py`
- **Honest QA telemetry & Touchstone I/O**: `openpeec/postprocess.py`, `openpeec/afs.py`, `openpeec/cli.py`
- **Native C++ kernels**: update `openpeec/kernels/*.cpp` and rebuild with `bash openpeec/kernels/build.sh`
