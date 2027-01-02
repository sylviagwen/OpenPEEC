**English** | [简体中文](CHANGELOG_CN.md)

# Changelog

All notable changes to **OpenPEEC** are documented in this file.
OpenPEEC follows Semantic Versioning (`0.7.x`).

---

## [0.7.5] — 2027-01-02

### Bug Fixes & Issue Resolution
- **Explicit `--freq` Unit Parsing & Sub-Hz Accuracy (Fixes #1)**:
  - Fixed `_parse_single_freq_hz` so explicit unprefixed `Hz` values (e.g., `1Hz`, `1000000000Hz`, `1Hz:3Hz:1Hz`) are no longer misread as `GHz`; bare numbers without a unit continue to default to `GHz`.
  - Fixed sub-Hz sweep endpoint precision and added an upfront grid-size guard rejecting excessive frequency sweeps before memory allocation to prevent OOM.
- **5 Critical Code-Review Fixes (`tests/test_review_5findings.py`)**:
  - **Green's Function Table `rho_grid` Coverage (`green.py`, `solver_dense.py`, `solver_haca.py`)**: Extended diagonal/coaxial `rho_grid` endpoint range to cover wide-panel equivalent radii with strict monotonicity, preventing negative self-potential coefficients (`P_ii < 0`) in native Dense and H-ACA kernels.
  - **GDS Discovery Geometry & Transform Fidelity (`discovery.py`)**: Fixed GDS unit scaling (including nm-unit GDSII), nested `AREF` transforms, non-rectangular / riser cell area accounting, sub-50 nm orthogonal polygon preservation, long narrow 45° trace inscribed coverage, and safe fallback on magnification or non-D4 rotations.
  - **History-Independent Stackup & Mesh Caching (`mesher.py`, `stackup.py`)**: Eliminated cross-call material/mesh history dependence and tracked in-place `ParsedProcess` mutations in stackup memoization.
  - **Sub-Hz Frequency Endpoint Parsing (`cli.py`)**: Ensured exact sub-Hz endpoints and explicit `Hz`/`kHz`/`MHz`/`GHz`/`THz` units across lists and `start:stop:step` sweeps.
  - **Strict `1.0x` GMRES Convergence Gate, `--no-afs` Direct Solve & QA/Touchstone Warnings (`solver_haca.py`, `solver_fmm.py`, `router.py`, `afs.py`, `postprocess.py`, `cli.py`)**: Enforced strict `<= 1.0x` GMRES tolerance convergence checks, propagated `gmres_converged` through AFS aggregation and Touchstone QA headers/summaries, ensured `--no-afs` / `afs=False` completely disables legacy Dense interpolation so every requested frequency is solved directly, and refused fabricated `rms_all` metrics when reference and simulated frequency grids do not overlap.

### Physics & Numerical Enhancements
- **Thick-Metal Edge Skin-Effect Modeling (`mesher.py`, `solver_dense.py`)**: Improved edge-current skin discretization and unified causal complex skin impedance across Dense, H-ACA, and FMM solvers; added `n_x_clamped` transparent telemetry and zero-inductance vertical connector guards.
- **Wide-Port Boundary Condition Option (`cli.py`, `mesher.py`, `solver_dense.py`)**: Added `--equipotential-ports` CLI option for equipotential wide-edge port boundaries alongside the default uniform current-density wide-edge port excitation.
- **High-Q Adaptive Frequency Sweep (`afs.py`)**: Refactored high-Q Loewner/AAA adaptive refinement with causal RHP pole guards to eliminate spurious passband notches while keeping exact EM samples strictly read-only and unclamped (`protected_indices`).
- **Far-Field FP64 Accumulation GPU Kernel (`solver_dense.py`, `fmm.py`)**: Added FP64 accumulation for far-field GPU interactions, dynamic dielectric lookup via `green.eps_at()` (removing hardcoded permittivity constants), and `kh_max`-adaptive FMM Chebyshev order (`p_ord`).
- **Complex Sommerfeld Contour & Lossy Static Tail (`green.py`, `_fast_green.cpp`)**: Stabilized deformed diagonal Hankel-64 contour integration through 100–200 GHz and extracted complex static `C_inf` on lossy dielectrics.
- **Strict Kernel ABI Handshake (`_kernels.py`, `openpeec/kernels/*.cpp`)**: Added exported `openpeec_kernel_abi_version()` (`ABI v705`) verified on load to prevent silent crashes from stale shared libraries.
- **Safe `.proc` Expression Evaluation & Topology Guards (`stackup.py`, `precheck.py`, `mesher.py`)**: Hardened `.proc` expression evaluation with an AST whitelist and nominal tolerance stripping, added island-scoped via merging, dead/shorted port rejection, top-metal text-label preference, and strict `demos/` QA verification (`audit_demo_qa` / `verify_demo_outputs`).

### Memory & Performance Improvements
- **H-ACA `MADV_NOHUGEPAGE` Guard (`_haca_core.cpp`)**: Prevented Linux Transparent Huge Page compaction stalls on large H-ACA buffers.
- **CPU/GPU Zero-Copy Buffer Aliasing Fix (`solver_haca.py`, `_haca_core.cpp`)**: Eliminated zero-copy buffer aliasing and switched CPU `_haca_core.cpp` matvec to row-strip accumulation (eliminating per-thread full-vector `Y_local` allocations).
- **Tiered CPU/GPU Schur LU Ordering (`solver_haca.py`)**: Selected `MMD_AT_PLUS_A` / `COLAMD` fill-reducing ordering for CPU/GPU Schur-complement LU factorization, substantially reducing CPU peak memory while maintaining full-wave throughput, paired with persistent H-ACA tree reuse across AFS sweeps (`1x` static tree build per sweep).
- **FMM VRAM Reclamation & Full-Precision Passivity Audit (`fmm.py`, `solver_fmm.py`, `postprocess.py`)**: Added single-slot FMM work buffers, explicit GPU memory reclamation, GMRES `max_krylov_mb` column-batching, Touchstone 1.0 default `MA` + `R z0` propagation, and full-precision unclamped passivity/reciprocity auditing.

### Verification
- **79 / 79 Self-Contained Synthetic Regression Tests (`tests/`)**: Expanded from 18 to **79** unit tests (`test_p0_regression.py` + `test_p1_regression.py` + `test_review_5findings.py`) passing with `0` failures and `0` warnings on both CUDA GPU and CPU OpenMP hosts.

---

## [0.7.3] — 2027-01-01

- Resolved all 16 code-audit P0 defects (`tests/test_p0_regression.py`, 18/18 synthetic regression tests).
- Introduced honest pre-symmetrization reciprocity (`rec_raw_max`), unclamped exact-sample passivity (`sv_raw_max`), read-only AFS exact samples (`protected_indices`), and CLI exit code `3` on QA violation.
- Added Case 2B wide cut-cell / oblique boundary distributed ports.
- Added 100% open-source Apache-2.0 IHP SG13G2 demo suite (`demos/`) validated against wafer VNA measurements and open-source AWS Palace 3D FEM, plus bilingual 300 DPI showcase figures.
