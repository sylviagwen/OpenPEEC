# OpenPEEC v0.7.3 源码阅读指南（15 分钟通读地图）

> **面向读者**：OpenPEEC 开发者、电磁算法研究者与开源贡献者  
> **版本**：`0.7.3`（采用开源 SemVer `0.7.x` 编号；单器件 + 全芯片统一入口、GPU CUDA + CPU OpenMP 双后端、`--accuracy standard|high` 双档、16 项 P0 加固 + 诚实质检体系 + 宽边分布端口）  
> **仓库地址**：`https://github.com/sylviagwen/OpenPEEC`

---

## 1. 一张图看懂全库数据流与统一入口

OpenPEEC v0.7.3 坚持**单一软件、单一入口**原则：无论输入是单颗螺旋电感、超薄 MIM 电容、200 GHz 亚太赫兹巴伦，还是包含大规模旁路 MOM 阵列的全芯片级射频前端版图，都经由同一套管线完成解析、体检、共形建网、复趋肤阻抗装配、矩阵压缩求解、诚实物理质检与 Touchstone 输出。

```mermaid
flowchart TD
    CLI["openpeec CLI → cli.py\n(version / doctor / check / run / examples)\n--accuracy standard|high · QA exit code 3"] --> PRE["precheck.py\n1-2s 版图体检\n(图层/浮空端口/管子/电阻/Dummy)"]
    CLI --> ROUTER["router.py\ninspect_gds() + solve()\n统一自动路由 + 精度档位解析"]
    ROUTER --> STACK["stackup.py\nparse_proc_file()\n纯文本 EMX .proc 解析 (含首行 infinity 衬底)"]
    ROUTER --> DISC["discovery.py\ndiscover_from_gds()\nPATH/多边形保留 + 3D 连通抽头 MOM 发现"]
    ROUTER --> MESH["mesher.py\nbuild_gds_mesh() + validate_peec_mesh()\n分布式宽过孔 + 共形斜边 + Case 2B 宽边分布端口 + t/delta 门禁"]

    MESH --> DEC{"自动引擎决策\nmode='auto'"}
    DEC -->|"紧凑器件\nGPU: MNA<=36k\nCPU: F,P<=2.2k"| DENSE["solver_dense.py\nGPUFullWaveBackend + compute_skin_impedance_delta\nDense LU + FP32-NaN 自动回退 FP64 + z0 透传"]
    DEC -->|"中大规模 / CPU 常规\nGPU: 36k < MNA < 80k\nCPU: F or P > 2.2k"| HACA["solver_haca.py\nHMatrixGPU + Block-LDU GMRES\n45° 累加修复 + CPU near_blocks 拷贝隔离"]
    DEC -->|"超大规模 / 全芯片\nGPU: MNA >= 80k 或 --mode fmm"| FMM["solver_fmm.py + fmm.py\n2.5D ML-bbFMM v2.0 + M2L SVD\n互斥 H/Z 分组 + 累加修复 (GPU CUDA)"]
    DEC -->|"重复阵列 MBF"| MBF["mbf.py\nsolve_unit_cell_gpu()\n3D Galerkin 宏基函数预解 (支持 emx_ports)"]

    DENSE & HACA & FMM & MBF --> GREEN["green.py\nNLayerGreen\nN 层 Sommerfeld 格林函数"]
    GREEN & DENSE & HACA & FMM --> KERN["C++/OpenMP 内核 (_kernels.py)\n_fast_green / _fast_kernels (Hoer-Love 远场修复)\n_haca_core / _fmm_p2p"]
    DENSE & HACA & FMM --> AFS["afs.py\nadaptive_frequency_sweep()\n精确样本只读不钳位 + Loewner/AAA 扫频"]
    AFS --> POST["postprocess.py\ncompute_raw_sparam_metrics() + write_touchstone_snp()\n输出 .sNp + 诚实 rec_raw / sv_raw / n_clamped 审计"]
```

---

## 2. 模块清单、行数与核心函数索引（18 个 Python + 4 个 C++，共 31,206 行）

按推荐阅读顺序（**从外到内：入口 → 几何/物理基础 → 三大求解器 → 底层内核 → 回归测试**）排列：

### A. 入口、CLI 与运行时基础设施（2,225 行，建议 3 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `__init__.py` | 65 | 包顶层惰性导出 API 与版本号 `"0.7.3"`（新增 `compute_raw_sparam_metrics`） | `solve`, `precheck`, `inspect_gds`, `load_process`, `audit_sparams`, `compute_raw_sparam_metrics` |
| `__main__.py` | 5 | 支持 `python -m openpeec` | 调用 `cli.main()` |
| `_xp.py` | 179 | **GPU (CuPy) / CPU (NumPy+SciPy) 统一数组垫片** | `HAS_CUPY`, `cp`, `cpsp`, `lu_factor`, `lu_solve`, `device_summary()`, `FMM_GPU_REQUIRED_MSG` |
| `_kernels.py` | 117 | **多 ABI C++/OpenMP 动态库统一加载器**（自动识别宿主 glibc ABI） | `detect_abi_tag()`, `load_kernel()`, `kernel_status()` |
| `cli.py` | 1,211 | EMX 友好命令行 + **v0.7.3 诚实质检汇总卡（`sv_raw_max` / `rec_raw_max` / `n_clamped` / 退出码 `3`）** | `cmd_version`, `cmd_doctor`, `cmd_check`, `cmd_run`, `cmd_examples`, `parse_freq_args`, `_infer_auto_ports` |
| `router.py` | 648 | **单软件统一路由总控**（`accuracy` 档位配置、Dense / H-ACA / FMM / FullChip + AFS + `emx_ports` 透传） | `inspect_gds()`, `solve()`, `_solve_mesh_haca_with_afs()` |

### B. 工艺解析、版图体检、阵列发现与网格划分（10,238 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `stackup.py` | 872 | 纯文本 EMX `.proc` 解析器（导体/过孔面积表/首行 `layer infinity` 衬底保留） | `load_process()`, `parse_proc_file()`, `ParsedProcess` |
| `precheck.py` | 1,103 | 流片级 1–2 秒版图体检（图层、浮空端口、未扣管子/电阻、Dummy/SealRing） | `precheck()`, `filter_gds_clutter()`, `PrecheckReport` |
| `discovery.py` | 1,136 | 层次/拍平 GDS 阵列发现（支持 GDS `PATH` 与非矩形保留 + 3D 连通分量抽头定位） | `discover_from_gds()`, `_extract_cell_taps()`, `DiscoveryResult`, `DiscoveredArchetype` |
| `mesher.py` | 7,127 | 三层自适应 PEEC/MPIE 建网 + **分布式宽过孔、共形斜边、Case 2B 宽边 Cut-Cell/斜边分布端口、同层占位槽缝保护、真实过孔面积查表、$t/\delta$ 薄金属门禁与自动 `validate_peec_mesh` 审计** | `build_gds_mesh()`, `_heal_cmp_slots_layer()`, `_lookup_via_area_table()`, `_wide_via_subcuts()`, `_extract_parallel_angled_strips()`, `_skin_z_ratio()`, `validate_peec_mesh()`, `audit_mesh_topology()` |

### C. 多层格林函数、后处理与自适应扫频（1,654 行，建议 2 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `green.py` | 717 | 任意 N 层有耗衬底 Michalski-Zheng 全波 Sommerfeld 格林函数 + 三次样条 | `NLayerGreen`, `batch_eval_green_tables()`, `build_cubic_spline_coeffs()` |
| `afs.py` | 592 | 通用自适应频扫（Loewner/AAA + **v0.7.3 精确 EM 样本只读不钳位** + `rec_raw_max` / `sv_raw_max` / `n_clamped` 统计） | `adaptive_frequency_sweep()`, `enforce_strict_passivity_reciprocity()` |
| `postprocess.py` | 345 | Touchstone 1.0/2.0 `.sNp` 读写 + **对称化前/钳位前原始指标计算** + 参考对标 S-RMS 审计 | `compute_raw_sparam_metrics()`, `read_touchstone_snp()`, `write_touchstone_snp()`, `audit_sparams()` |

### D. 三大求解引擎与 MBF 宏基函数（12,617 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `mbf.py` | 1,048 | MOM 原型单元精确 3D 预求解 & Galerkin 宏基函数（支持显式 `emx_ports`） | `solve_unit_cell_gpu()`, `solve_rf_mom_substructure_gpu()` |
| `solver_dense.py` | 2,586 | **稠密全波求解器**（GPU CUDA + CPU OpenMP）+ 复趋肤阻抗 + **FP32-LU NaN 自动回退 FP64 + OOM 回退透传 `z0`** | `GPUFullWaveBackend`, `compute_skin_impedance_delta()`, `solve_mesh_dense_gpu()`, `parse_emx_port_specs()`, `build_port_merge_and_excitation()` |
| `solver_haca.py` | 4,483 | **零稠密方向解耦 H-ACA 求解器** + Block-LDU / Nodal-Schur GMRES（修复 45° X/Y 累加与 CPU `near_blocks` 拷贝隔离） | `HMatrixGPU`, `StaticZGroupHACA`, `StaticPaugHACA`, `solve_mesh_haca_gpu()`, `solve_fullchip_haca()` |
| `fmm.py` | 2,561 | **2.5D GPU 多层核无关 Chebyshev FMM v2.0 算子**（P2M→M2M→M2L SVD→L2L→L2P + P2P） | `FMMQuadtree2D`, `FMMOperatorGPU`, `StaticZGroupFMM`, `StaticPaugFMM` |
| `solver_fmm.py` | 1,939 | **ML-bbFMM v2.0 求解器集成**（修复斜向丝条互斥 `'H'` 分组与 `+=` 累加 + 全芯片 MBF + Block-GMRES） | `solve_mesh_fmm_gpu()`, `solve_fullchip_fmm()` |

### E. C++/OpenMP 底层加速内核（`openpeec/kernels/`，4,472 行）

| 文件 | 行数 | 职责 | 编译产物（本地构建，不入库） |
|---|---:|---|---|
| `_fast_green.cpp` | 621 | 64 点 Hankel / Sommerfeld 积分 OpenMP 批量计算 | `prebuilt/<abi>/_fast_green.so` |
| `_fast_kernels.cpp` | 926 | **Hoer-Love 远场防抵消互感**、`exact_rect_G4` 闭式平行板电位、Wilton/Ghosh、CPU Dense 装配 | `prebuilt/<abi>/_fast_kernels.so` |
| `_haca_core.cpp` | 2,019 | H-ACA 近场/远场装配（含 Hoer-Love 远场防抵消与 `x_eff` 对角复趋肤）、方向投影、CPU OpenMP 矩阵向量乘与块对角求逆 | `prebuilt/<abi>/_haca_core.so` |
| `_fmm_p2p.cpp` | 906 | FMM 对称上三角近场 P2P 静态几何预计算（含 Hoer-Love 远场防抵消、`exact_rect_G4` & 零长保护）与频点装配 | `prebuilt/<abi>/_fmm_p2p.so` |

### F. 100% 自包含回归测试套件（`tests/`）

| 文件 | 行数 | 职责 |
|---|---:|---|
| `tests/test_p0_regression.py` | ~860 | 18 项自包含合成几何回归测试（覆盖 P0-1 ~ P0-16、P1-9 同名多焊盘并联与 $t/\delta > 1.2$ 薄金属门禁），支持 `python3 tests/test_p0_regression.py` 或 `pytest` |

> **跨平台 ABI 机制**：`openpeec/kernels/build.sh` 按宿主 glibc 与 GCC 版本自动构建到 `openpeec/kernels/prebuilt/<abi>/`（自动选择 `-std=c++11` 或 `-std=c++17`，支持旧版 EL7 与现代 Linux 发行版），`_kernels.py` 运行时自动匹配或读取 `OPENPEEC_KERNEL_DIR`，避免 `CXXABI` / `GLIBC` 冲突。

---

## 3. 核心物理公式、v0.7.3 诚实质检与三大求解器调用链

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
  - **Kramers-Kronig 因果复趋肤阻抗（`compute_skin_impedance_delta`）**：对厚金属表层丝条统一计算交流电阻 $R_{\text{eff}}(\omega)$ 与内电感修正 $X_{\text{eff}}(\omega)$，在 Dense（CUDA & OpenMP）、H-ACA 与 FMM 全部引擎的对角项中一致注入；
  - **Hoer-Love 静态互感（P0-1 加固）**：远场共线丝条自动切换高精度数值积分避免浮点灾难性抵消；
  - 层内 z-split 垂直连接丝与端口虚丝设为 `length <= 1e-8 m`，在所有 4 个内核及 FMM `W_all` 中强制 $L_{zz}=0, \text{dot}=0$（仅保留纯串联电阻）；
  - 高频辐射项采用 Bochner 正定 sinc 形式保证无源。
- **$P(\omega) = c_\infty P_0 + \Delta G_\phi(\rho, z_i, z_j)$**：
  - 平行且近距离矩形面片采用 **4D 解析闭式势函数 `exact_rect_G4`**（覆盖全部 C++/OpenMP 与 CUDA 内核），消除超薄 MIM 介质（如 40 nm Si₃N₄）数值积分误差；
  - 其余近场采用对称 3×3 GL + Wilton 精确内积分，自项/同轴项采用 Ghosh 矩形距离 PDF 积分。
- **几何建模与端口激励（`mesher.py`, `solver_dense.py`）**：
  - **分布式面积加权宽过孔（`_wide_via_subcuts`）** + **严格内接共形斜边（`_extract_parallel_angled_strips`）** + **$\delta(f_{\max})$ 非均匀 2D 趋肤分层（`_skin_z_ratio` + $t/\delta > 1.2$ 薄金属门禁）**；
  - **Case 2B 宽边 Cut-Cell / 斜边分布端口**：对切割网格及 45°/斜边上的宽边界标签（`> 16 µm`）采用半单元边界丝条与功率共轭均匀电流权重 `port_weights`（$I_k = w_k I_p,\ V_p = \sum w_k V_k$），消除单节点寄生扩展阻抗；
  - 由解得端口电压直接提取散射矩阵：$S = E_{\text{ports}}^T V - I_p$，并在任何对称化/后处理前经 `compute_raw_sparam_metrics` 记录原始 `rec_raw_max` 与 `sv_raw_max`。

### 3.2 三大求解器如何通过 `router.solve()` 统一调度

```text
router.solve(gds, proc, freqs, mode="auto", accuracy="standard", ...)
  │
  ├─ 1. inspect_gds()             → 统计多边形、层次深度、调用 discovery.py 识别重复 MOM
  │
  ├─ 2. 精度档位解析 (accuracy="standard" | "high"):
  │    ├─ standard                → 紧凑 DOF + 全量普适物理（宽过孔/共形斜边/复趋肤/Case 2B 分布端口）
  │    └─ high                    → 加密网格与趋肤分层（流片签核与高频耦合精细提取）
  │
  ├─ 3. 路由选择 (mode="auto"):
  │    ├─ 重复旁路阵列 (n_caps >= 4)      → solve_fullchip_haca() (或 --mode fmm → solve_fullchip_fmm())
  │    ├─ 单颗独立 MOM 单元               → solve_unit_cell_gpu() (透传 emx_ports, GPU CUDA / CPU OpenMP)
  │    └─ 任意版图 build_gds_mesh() + validate_peec_mesh() 后:
  │         ├─ GPU: MNA <= 36k            → solve_mesh_dense_gpu()  (CUDA Dense LU + FP32-NaN 回退)
  │         ├─ GPU: 36k < MNA < 80k       → solve_mesh_haca_gpu()   (GPU H-ACA + Block-LDU GMRES)
  │         ├─ GPU: MNA >= 80k            → solve_mesh_fmm_gpu()    (GPU 2.5D ML-bbFMM v2.0 + M2L SVD)
  │         ├─ CPU: F <= 2.2k & P <= 2.2k → solve_mesh_dense_gpu()  (OpenMP Dense + SciPy LU)
  │         └─ CPU: F > 2.2k or P > 2.2k  → solve_mesh_haca_gpu()   (OpenMP H-ACA + SuperLU/GMRES)
  │
  └─ 4. 频扫与诚实质检:
       ├─ CLI 频点数 >= 25 (未指定 --no-afs) → 包裹 afs.adaptive_frequency_sweep()（精确样本只读不钳位）
       └─ 输出标准 Touchstone .sNp + 打印诚实质检汇总卡（违规返回退出码 3）
```

---

## 4. 快速二次开发与回归验证指引

- **运行 18 项自包含回归单测（`< 4 s`）**：`python3 tests/test_p0_regression.py`（或 `pytest tests/test_p0_regression.py`）
- **修改版图图层/工艺解析**：看 `openpeec/stackup.py`（`parse_proc_file`）
- **修改网格细分、宽过孔、共形斜边、Case 2B 分布端口、趋肤门禁或拓扑审计**：看 `openpeec/mesher.py`
- **修改复趋肤阻抗模型或 Dense 回退逻辑**：看 `openpeec/solver_dense.py`（`compute_skin_impedance_delta`）
- **修改诚实质检指标或 Touchstone I/O**：看 `openpeec/postprocess.py`（`compute_raw_sparam_metrics`）、`openpeec/afs.py`、`openpeec/cli.py`
- **修改介质栈格林函数 / 近场核**：同步检查 `green.py`、`_fast_green.cpp`、`_fast_kernels.cpp`、`_haca_core.cpp`、`_fmm_p2p.cpp` 和 `solver_dense.py` 中的 `_CUDA_SRC`，修改后在目标机器重新执行 `bash openpeec/kernels/build.sh`
