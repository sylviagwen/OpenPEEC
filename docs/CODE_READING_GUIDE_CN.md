[English](CODE_READING_GUIDE.md) | **简体中文**

# OpenPEEC v0.7.5 源码阅读指南（15 分钟通读地图）

> **面向读者**：OpenPEEC 开发者、电磁算法研究者与开源贡献者  
> **版本**：`0.7.5`（采用开源 SemVer `0.7.x` 编号；单器件 + 全芯片统一入口、GPU CUDA + CPU OpenMP 双后端、`--accuracy standard|high` 双档、ABI `v705` 握手校验、79 项自包含回归测试）  
> **仓库地址**：`https://github.com/sylviagwen/OpenPEEC`

---

## 1. 一张图看懂全库数据流与统一入口

OpenPEEC v0.7.5 坚持**单一软件、单一入口**原则：无论输入是单颗螺旋电感、超薄 MIM 电容、200 GHz 亚太赫兹巴伦，还是包含大规模旁路 MOM 阵列的全芯片级射频前端版图，都经由同一套管线完成解析、体检、共形建网、复趋肤阻抗装配、矩阵压缩求解、诚实物理质检与 Touchstone 输出。

```mermaid
flowchart TD
    CLI["openpeec CLI → cli.py\n(version / doctor / check / run / examples)\n显式单位 --freq · --equipotential-ports · QA exit code 3"] --> PRE["precheck.py\n1-2s 版图体检\n(图层/浮空端口/管子/电阻/Dummy)"]
    CLI --> ROUTER["router.py\ninspect_gds() + solve()\n统一自动路由 + --no-afs 直算保证"]
    ROUTER --> STACK["stackup.py\nparse_proc_file()\nAST 白名单 .proc 解析 + 变更感知缓存"]
    ROUTER --> DISC["discovery.py\ndiscover_from_gds()\nnm GDS / 嵌套 AREF / PATH & 非矩形 / 3D 抽头"]
    ROUTER --> MESH["mesher.py\nbuild_gds_mesh() + validate_peec_mesh()\n厚金属边缘趋肤 + 宽过孔 + Case 2B/等电位宽端口"]

    MESH --> DEC{"自动引擎决策\nmode='auto'"}
    DEC -->|"紧凑器件\nGPU: MNA<=36k\nCPU: F,P<=2.2k"| DENSE["solver_dense.py\nGPUFullWaveBackend + compute_skin_impedance_delta\nDense LU + 远场 FP64 累加 + FP32-NaN 回退"]
    DEC -->|"中大规模 / CPU 常规\nGPU: 36k < MNA < 80k\nCPU: F or P > 2.2k"| HACA["solver_haca.py\nHMatrixGPU + Tiered Schur LU (MMD/COLAMD)\n严格 1.0x GMRES + 持久 AFS 树复用"]
    DEC -->|"超大规模 / 全芯片\nGPU: MNA >= 80k 或 --mode fmm"| FMM["solver_fmm.py + fmm.py\n2.5D ML-bbFMM v2.0 + kh_max 自适应 p_ord\n单槽工作缓冲 + 显存回收 (GPU CUDA)"]
    DEC -->|"重复阵列 MBF"| MBF["mbf.py\nsolve_unit_cell_gpu()\n3D Galerkin 宏基函数预解 (支持 port_defs)"]

    DENSE & HACA & FMM & MBF --> GREEN["green.py\nNLayerGreen\nN 层复轮廓 Sommerfeld + 宽面片 rho_grid"]
    GREEN & DENSE & HACA & FMM --> KERN["C++/OpenMP 内核 (_kernels.py, ABI v705)\n_fast_green / _fast_kernels / _haca_core (MADV_NOHUGEPAGE) / _fmm_p2p"]
    DENSE & HACA & FMM --> AFS["afs.py\nadaptive_frequency_sweep()\n高 Q 重构 + 因果极点防护 + 精确样本只读"]
    AFS --> POST["postprocess.py\ncompute_raw_sparam_metrics() + write_touchstone_snp()\n全精度无源/互易审计 + 无重叠拒绝虚假 RMS"]
```

---

## 2. 模块清单、行数与核心函数索引（18 个 Python + 4 个 C++，共 36,177 行；另含 4,510 行回归单测）

按推荐阅读顺序（**从外到内：入口 → 几何/物理基础 → 三大求解器 → 底层内核 → 回归测试**）排列：

### A. 入口、CLI 与运行时基础设施（2,420 行，建议 3 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `__init__.py` | 69 | 包顶层惰性导出 API 与版本号 `"0.7.5"` | `solve`, `precheck`, `inspect_gds`, `load_process`, `audit_sparams`, `compute_raw_sparam_metrics` |
| `__main__.py` | 5 | 支持 `python -m openpeec` | 调用 `cli.main()` |
| `_xp.py` | 179 | **GPU (CuPy) / CPU (NumPy+SciPy) 统一数组垫片** | `HAS_CUPY`, `cp`, `cpsp`, `lu_factor`, `lu_solve`, `device_summary()`, `FMM_GPU_REQUIRED_MSG` |
| `_kernels.py` | 142 | **多 ABI C++/OpenMP 动态库统一加载器 + ABI `v705` 握手校验** | `KERNEL_ABI_VERSION`, `verify_kernel_abi()`, `detect_abi_tag()`, `load_kernel()`, `kernel_status()` |
| `cli.py` | 1,364 | 统一平面 EM 命令行（显式 `Hz` 单位解析 + OOM 频点数拦截 + `--equipotential-ports` + 诚实质检汇总卡/退出码 `3`） | `cmd_version`, `cmd_doctor`, `cmd_check`, `cmd_run`, `cmd_examples`, `parse_freq_args`, `_infer_auto_ports` |
| `router.py` | 661 | **单软件统一路由总控**（`accuracy` 档位配置、`--no-afs` 直算透传、Dense / H-ACA / FMM / FullChip + AFS） | `inspect_gds()`, `solve()`, `_solve_mesh_haca_with_afs()` |

### B. 工艺解析、版图体检、阵列发现与网格划分（11,462 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `stackup.py` | 1,229 | AST 白名单 `.proc` 工艺栈解析器（公差名义值提取、变更感知缓存、首行 `layer infinity` 衬底保留） | `load_process()`, `parse_proc_file()`, `ParsedProcess` |
| `precheck.py` | 1,236 | 流片级 1–2 秒版图体检（图层、浮空端口、未扣管子/电阻、Dummy/SealRing、不存在的 `-p` 阻断） | `precheck()`, `filter_gds_clutter()`, `PrecheckReport` |
| `discovery.py` | 1,328 | 层次/拍平 GDS 阵列发现（nm 单位缩放、嵌套 `AREF`、非矩形/立柱与亚 50 nm 保留、45° 细长线覆盖、非 D4 安全回退、3D 抽头） | `discover_from_gds()`, `_extract_cell_taps()`, `DiscoveryResult`, `DiscoveredArchetype` |
| `mesher.py` | 7,669 | 三层自适应 PEEC/MPIE 建网 + **厚金属边缘趋肤、无历史依赖材质缓存、岛屿作用域过孔合并、分布式宽过孔、Case 2B/等电位宽边端口与 `validate_peec_mesh` 审计** | `build_gds_mesh()`, `_heal_cmp_slots_layer()`, `_lookup_via_area_table()`, `_wide_via_subcuts()`, `_extract_parallel_angled_strips()`, `_skin_z_ratio()`, `validate_peec_mesh()` |

### C. 多层格林函数、后处理与自适应扫频（2,214 行，建议 2 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `green.py` | 857 | 任意 N 层有耗衬底全波 Sommerfeld 格林函数（复轮廓防振荡、有耗介质复 `C_inf`、宽面片对角 `rho_grid` 边界扩展） | `NLayerGreen`, `batch_eval_green_tables()`, `build_cubic_spline_coeffs()` |
| `afs.py` | 872 | 高 Q 重构自适应频扫（Loewner/AAA + 因果 RHP 极点防护 + 精确样本只读不钳位 + `gmres_converged` 聚合） | `adaptive_frequency_sweep()`, `enforce_strict_passivity_reciprocity()` |
| `postprocess.py` | 485 | Touchstone 1.0/2.0 `.sNp` 读写（默认 `MA` + `R z0` 透传）+ 全精度原始指标审计 + 无频点重叠保护 | `compute_raw_sparam_metrics()`, `read_touchstone_snp()`, `write_touchstone_snp()`, `audit_sparams()` |

### D. 三大求解引擎与 MBF 宏基函数（14,845 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `mbf.py` | 1,064 | MOM 原型单元精确 3D 预求解 & Galerkin 宏基函数（支持显式 `port_defs`） | `solve_unit_cell_gpu()`, `solve_rf_mom_substructure_gpu()` |
| `solver_dense.py` | 2,614 | **稠密全波求解器**（GPU CUDA + CPU OpenMP）+ 复趋肤阻抗 + **远场 FP64 累加 GPU 内核 + FP32-NaN 回退 + 统一 `afs.py` 频扫** | `GPUFullWaveBackend`, `compute_skin_impedance_delta()`, `solve_mesh_dense_gpu()`, `parse_port_specs()`, `build_port_merge_and_excitation()` |
| `solver_haca.py` | 5,529 | **零稠密方向解耦 H-ACA 求解器**（物理半展宽包围盒分类、零拷贝别名根治、分层 Schur LU `MMD_AT_PLUS_A`/`COLAMD` 排序、持久 AFS 树复用、严格 `1.0x` GMRES 判定） | `HMatrixGPU`, `HACAFullWaveBackend`, `StaticZGroupHACA`, `StaticPaugHACA`, `solve_mesh_haca_gpu()`, `solve_fullchip_haca()` |
| `fmm.py` | 3,149 | **2.5D GPU 多层核无关 Chebyshev FMM v2.0 算子**（`kh_max` 自适应 `p_ord`、单槽工作缓冲、显存回收、动态 `green.eps_at()`） | `FMMQuadtree2D`, `FMMOperatorGPU`, `StaticZGroupFMM`, `StaticPaugFMM` |
| `solver_fmm.py` | 2,489 | **ML-bbFMM v2.0 求解器集成**（全芯片浮空岛正则化、GMRES `max_krylov_mb` 列分批、严格 `1.0x` 收敛门禁与全芯片 MBF） | `solve_mesh_fmm_gpu()`, `solve_fullchip_fmm()` |

### E. C++/OpenMP 底层加速内核（`openpeec/kernels/`，5,236 行，ABI `v705`）

| 文件 | 行数 | 职责 | 编译产物（本地构建，不入库） |
|---|---:|---|---|
| `_fast_green.cpp` | 630 | 64 点复轮廓 Hankel / Sommerfeld 积分 OpenMP 批量计算（ABI `v705`） | `prebuilt/<abi>/_fast_green.so` |
| `_fast_kernels.cpp` | 934 | Hoer-Love 远场防抵消互感、`exact_rect_G4` 闭式平行板电位、Wilton/Ghosh、CPU Dense 装配（ABI `v705`） | `prebuilt/<abi>/_fast_kernels.so` |
| `_haca_core.cpp` | 2,551 | H-ACA 近场/远场装配、`MADV_NOHUGEPAGE` 防 THP 停顿、行分条 OpenMP 矩阵向量乘、块对角求逆（ABI `v705`） | `prebuilt/<abi>/_haca_core.so` |
| `_fmm_p2p.cpp` | 1,121 | FMM 对称上三角近场 P2P 静态几何预计算与频点装配（ABI `v705`） | `prebuilt/<abi>/_fmm_p2p.so` |

### F. 100% 自包含回归测试套件（`tests/`，4,510 行，79 项单测）

| 文件 | 行数 | 测试数 | 职责 |
|---|---:|---:|---|
| `tests/test_p0_regression.py` | 870 | 18 | 合成几何 P0-1 ~ P0-16、P1-9 同名多焊盘并联与 $t/\delta > 1.2$ 薄金属门禁 |
| `tests/test_p1_regression.py` | 2,960 | 48 | 复 Sommerfeld 轮廓、有耗 `C_inf`、AST 安全解析、H-ACA/FMM 内存与树复用、Touchstone/QA 门禁、宽端口边界、Demo QA 门禁等 |
| `tests/test_review_5findings.py` | 680 | 13 | 5 项独立代码审计修复（A1 格林表 `rho_grid`、A2 GDS discovery、A3 缓存无历史依赖、A4 显式 Hz/亚 Hz 解析、A5 `--no-afs` 与严格 `1.0x` GMRES 收敛门禁） |

> **跨平台 ABI 机制**：`openpeec/kernels/build.sh` 按宿主 glibc 与 GCC 版本自动构建到 `openpeec/kernels/prebuilt/<abi>/`（自动选择 `-std=c++11` 或 `-std=c++17`），`_kernels.py` 运行时自动匹配并强制校验 `openpeec_kernel_abi_version() == 705`，避免旧共享库导致的 `CXXABI` / 结构体偏移冲突。

---

## 3. 核心物理公式与三大求解器调用链

### 3.1 统一 PEEC/MPIE 频域方程（MNA 形式）

对于任意三维多层导体网络，OpenPEEC 在每个频点 $\omega = 2\pi f$ 组装并求解完全对称的修正节点分析（MNA）系统：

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

- **$Z_f(\omega) = R_{\text{eff}}(\omega) + j X_{\text{eff}}(\omega) + j\omega L_f \cos(k_A R) + \text{rad} + \Delta G_A^{xx}(\rho, z_i, z_j) \cdot (\mathbf{l}_i \cdot \mathbf{l}_j)$**：
  - **Kramers-Kronig 因果复趋肤阻抗（`compute_skin_impedance_delta`）**：对厚金属表层与边缘丝条统一计算交流电阻 $R_{\text{eff}}(\omega)$ 与内电感修正 $X_{\text{eff}}(\omega)$，在 Dense（CUDA & OpenMP）、H-ACA 与 FMM 全部引擎的对角项中一致注入；
  - **Hoer-Love 静态互感（P0-1 加固）**：远场共线丝条自动切换高精度数值积分避免浮点灾难性抵消；
  - 层内 z-split 垂直连接丝与端口虚丝设为 `length <= 1e-8 m`，强制 $L_{zz}=0, \text{dot}=0$（纯串联电阻）；
  - 高频辐射项采用 Bochner 正定 sinc 形式保证无源。
- **$P(\omega) = c_\infty P_0 + \Delta G_\phi(\rho, z_i, z_j)$**：
  - 平行且近距离矩形面片采用 **4D 解析闭式势函数 `exact_rect_G4`**，消除超薄 MIM 介质（如 40 nm Si₃N₄）数值积分误差；
  - 有耗介质栈采用复静态常数 $c_\infty$ 与扩展对角 `rho_grid` 样条表，确保宽面片自电位严格为正。
- **端口激励与诚实后处理（`mesher.py`, `solver_dense.py`, `postprocess.py`）**：
  - 宽边端口支持均匀电流密度权重（默认）与 `--equipotential-ports` 等电位边界；
  - 由端口电压提取 $S = E_{\text{ports}}^T V - I_p$，在任何对称化/后处理前经 `compute_raw_sparam_metrics` 记录全精度原始 `rec_raw_max` 与 `sv_raw_max`。

### 3.2 三大求解器如何通过 `router.solve()` 统一调度

```text
router.solve(gds, proc, freqs, mode="auto", accuracy="standard", ...)
  │
  ├─ 1. inspect_gds()             → 统计多边形、层次深度、调用 discovery.py 识别重复 MOM
  │
  ├─ 2. 精度档位解析 (accuracy="standard" | "high"):
  │    ├─ standard                → 紧凑 DOF + 全量普适物理（宽过孔/共形斜边/边缘趋肤/宽边端口）
  │    └─ high                    → 加密网格与趋肤分层（流片签核与高频耦合精细提取）
  │
  ├─ 3. 路由选择 (mode="auto"):
  │    ├─ 重复旁路阵列 (n_caps >= 4)      → solve_fullchip_haca() (或 --mode fmm → solve_fullchip_fmm())
  │    ├─ 单颗独立 MOM 单元               → solve_unit_cell_gpu() (透传 port_defs, GPU CUDA / CPU OpenMP)
  │    └─ 任意版图 build_gds_mesh() + validate_peec_mesh() 后:
  │         ├─ GPU: MNA <= 36k            → solve_mesh_dense_gpu()  (CUDA Dense LU + 远场 FP64 + NaN 回退)
  │         ├─ GPU: 36k < MNA < 80k       → solve_mesh_haca_gpu()   (GPU H-ACA + 持久 AFS 树 + 严格 GMRES)
  │         ├─ GPU: MNA >= 80k            → solve_mesh_fmm_gpu()    (GPU 2.5D ML-bbFMM v2.0 + M2L SVD)
  │         ├─ CPU: F <= 2.2k & P <= 2.2k → solve_mesh_dense_gpu()  (OpenMP Dense + SciPy LU)
  │         └─ CPU: F > 2.2k or P > 2.2k  → solve_mesh_haca_gpu()   (OpenMP H-ACA + 分层 Schur LU / GMRES)
  │
  └─ 4. 频扫与诚实质检:
       ├─ CLI 频点数 >= 25 (未指定 --no-afs) → 包裹 afs.adaptive_frequency_sweep()（高 Q 精化 + 精确样本只读）
       ├─ 指定 --no-afs / afs=False         → 禁用一切插值，逐频点直接求解
       └─ 输出标准 Touchstone .sNp + 打印诚实质检汇总卡（违规返回退出码 3）
```

---

## 4. 快速二次开发与回归验证指引

- **运行全部 79 项自包含回归单测**：`pytest -q tests/`
- **修改版图图层/工艺解析**：看 `openpeec/stackup.py`（`parse_proc_file`）与 `openpeec/discovery.py`
- **修改网格细分、边缘趋肤、宽过孔、宽边端口或拓扑审计**：看 `openpeec/mesher.py`
- **修改复趋肤阻抗模型或 Dense/远场内核**：看 `openpeec/solver_dense.py`
- **修改 H-ACA / FMM 求解器与严格收敛判定**：看 `openpeec/solver_haca.py`、`openpeec/fmm.py`、`openpeec/solver_fmm.py`
- **修改诚实质检指标或 Touchstone I/O**：看 `openpeec/postprocess.py`、`openpeec/afs.py`、`openpeec/cli.py`
- **修改底层 C++ 内核**：同步更新 `openpeec/kernels/*.cpp` 后在目标机器重新执行 `bash openpeec/kernels/build.sh`
