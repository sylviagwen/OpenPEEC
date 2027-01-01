# OpenPEEC v7.2.0 源码阅读指南（15 分钟通读地图）

> **面向读者**：OpenPEEC 开发者、电磁算法研究者与开源贡献者  
> **版本**：`7.2.0`（单器件 + 全芯片统一入口、GPU CUDA + CPU OpenMP 双后端、`--accuracy standard|high` 双档）  
> **仓库地址**：`https://github.com/sylviagwen/OpenPEEC`

---

## 1. 一张图看懂全库数据流与统一入口

OpenPEEC v7.2.0 坚持**单一软件、单一入口**原则：无论输入是单颗螺旋电感、超薄 MIM 电容、200 GHz 亚太赫兹巴伦，还是包含大规模旁路 MOM 阵列的全芯片级射频前端版图，都经由同一套管线完成解析、体检、共形建网、复趋肤阻抗装配、矩阵压缩求解与 Touchstone 输出。

```mermaid
flowchart TD
    CLI["openpeec CLI → cli.py\n(version / doctor / check / run / examples)\n--accuracy standard|high"] --> PRE["precheck.py\n1-2s 版图体检\n(图层/浮空端口/管子/电阻/Dummy)"]
    CLI --> ROUTER["router.py\ninspect_gds() + solve()\n统一自动路由 + 精度档位解析"]
    ROUTER --> STACK["stackup.py\nparse_proc_file()\n纯文本 EMX .proc 解析"]
    ROUTER --> DISC["discovery.py\ndiscover_from_gds()\n自动识别重复 MOM / RF-MOM 阵列"]
    ROUTER --> MESH["mesher.py\nbuild_gds_mesh() + audit_mesh_topology()\n分布式宽过孔 + 共形斜边 + delta(fmax) 趋肤分层"]

    MESH --> DEC{"自动引擎决策\nmode='auto'"}
    DEC -->|"紧凑器件\nGPU: MNA<=36k\nCPU: F,P<=2.2k"| DENSE["solver_dense.py\nGPUFullWaveBackend + compute_skin_impedance_delta\nDense LU (CUDA / OpenMP)"]
    DEC -->|"中大规模 / CPU 常规\nGPU: 36k < MNA < 80k\nCPU: F or P > 2.2k"| HACA["solver_haca.py\nHMatrixGPU + Block-LDU GMRES\n(CUDA / OpenMP)"]
    DEC -->|"超大规模 / 全芯片\nGPU: MNA >= 80k 或 --mode fmm"| FMM["solver_fmm.py + fmm.py\n2.5D ML-bbFMM v2.0 + M2L SVD\n(GPU CUDA)"]
    DEC -->|"重复阵列 MBF"| MBF["mbf.py\nsolve_unit_cell_gpu()\n3D Galerkin 宏基函数预解"]

    DENSE & HACA & FMM & MBF --> GREEN["green.py\nNLayerGreen\nN 层 Sommerfeld 格林函数"]
    GREEN & DENSE & HACA & FMM --> KERN["C++/OpenMP 内核 (_kernels.py)\n_fast_green / _fast_kernels\n_haca_core / _fmm_p2p"]
    DENSE & HACA & FMM --> AFS["afs.py\nadaptive_frequency_sweep()\n严格无源 Loewner/AAA 扫频"]
    AFS --> POST["postprocess.py\nwrite_touchstone_snp() + audit_sparams()\n输出 .sNp + 无源/互易质检"]
```

---

## 2. 模块清单、行数与核心函数索引（18 个 Python + 4 个 C++，共 29,963 行）

按推荐阅读顺序（**从外到内：入口 → 几何/物理基础 → 三大求解器 → 底层内核**）排列：

### A. 入口、CLI 与运行时基础设施（2,139 行，建议 3 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `__init__.py` | 65 | 包顶层惰性导出 API 与版本号 `"7.2.0"` | `solve`, `precheck`, `inspect_gds`, `load_process`, `audit_sparams` |
| `__main__.py` | 5 | 支持 `python -m openpeec` | 调用 `cli.main()` |
| `_xp.py` | 179 | **GPU (CuPy) / CPU (NumPy+SciPy) 统一数组垫片** | `HAS_CUPY`, `cp`, `cpsp`, `lu_factor`, `lu_solve`, `device_summary()`, `FMM_GPU_REQUIRED_MSG` |
| `_kernels.py` | 117 | **多 ABI C++/OpenMP 动态库统一加载器**（自动识别宿主 glibc ABI） | `detect_abi_tag()`, `load_kernel()`, `kernel_status()` |
| `cli.py` | 1,184 | EMX 友好命令行（含 `--accuracy standard\|high`）+ 防呆门禁 | `cmd_version`, `cmd_doctor`, `cmd_check`, `cmd_run`, `cmd_examples`, `parse_freq_args`, `_infer_auto_ports` |
| `router.py` | 589 | **单软件统一路由总控**（`accuracy` 档位配置、Dense / H-ACA / FMM / FullChip + AFS） | `inspect_gds()`, `solve()`, `_solve_mesh_haca_with_afs()` |

### B. 工艺解析、版图体检、阵列发现与网格划分（9,634 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `stackup.py` | 868 | 纯文本 EMX `.proc` 解析器（导体/过孔/表驱动蚀刻与 `ohms/via`） | `load_process()`, `parse_proc_file()`, `ParsedProcess` |
| `precheck.py` | 1,103 | 流片级 1–2 秒版图体检（图层、浮空端口、未扣管子/电阻、Dummy/SealRing） | `precheck()`, `filter_gds_clutter()`, `PrecheckReport` |
| `discovery.py` | 971 | 层次/拍平 GDS 自动识别重复旁路 MOM 与细间距 RF MOM 原型 | `discover_from_gds()`, `DiscoveryResult`, `DiscoveredArchetype` |
| `mesher.py` | 6,692 | 三层自适应 PEEC/MPIE 建网 + **v7.2 分布式面积加权宽过孔、严格内接共形斜边、$\delta(f_{\max})$ 非均匀趋肤分层** + 拓扑门禁 | `build_gds_mesh()`, `_wide_via_subcuts()`, `_extract_parallel_angled_strips()`, `_has_keyhole_slit()`, `_skin_z_ratio()`, `audit_mesh_topology()` |

### C. 多层格林函数、后处理与自适应扫频（1,530 行，建议 2 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `green.py` | 711 | 任意 N 层有耗衬底 Michalski-Zheng 全波 Sommerfeld 格林函数 + 三次样条 | `NLayerGreen`, `batch_eval_green_tables()`, `build_cubic_spline_coeffs()` |
| `afs.py` | 557 | 通用严格无源自适应频扫（Loewner/AAA + 奇异值无源/互易强制投影） | `adaptive_frequency_sweep()`, `enforce_strict_passivity_reciprocity()` |
| `postprocess.py` | 262 | Touchstone 1.0/2.0 `.sNp` 读写、端口对齐与重叠频点 S-RMS 审计 | `read_touchstone_snp()`, `write_touchstone_snp()`, `audit_sparams()` |

### D. 三大求解引擎与 MBF 宏基函数（12,279 行，建议 5 分钟）

| 模块 | 行数 | 职责 | 核心函数 / 类 |
|---|---:|---|---|
| `mbf.py` | 981 | MOM 原型单元精确 3D 预求解 & Galerkin 宏基函数（MBF）提取（GPU + CPU） | `solve_unit_cell_gpu()`, `solve_rf_mom_substructure_gpu()` |
| `solver_dense.py` | 2,501 | **稠密全波求解器**（GPU CUDA + CPU OpenMP）+ **v7.2 统一 Kramers-Kronig 复趋肤阻抗**与端口合并激励 | `GPUFullWaveBackend`, `compute_skin_impedance_delta()`, `solve_mesh_dense_gpu()`, `parse_emx_port_specs()`, `build_port_merge_and_excitation()` |
| `solver_haca.py` | 4,353 | **零稠密方向解耦 H-ACA 求解器** + Block-LDU / Nodal-Schur GMRES（GPU + CPU，同步接入复趋肤 `x_eff`） | `HMatrixGPU`, `StaticZGroupHACA`, `StaticPaugHACA`, `solve_mesh_haca_gpu()`, `solve_fullchip_haca()` |
| `fmm.py` | 2,561 | **2.5D GPU 多层核无关 Chebyshev FMM v2.0 算子**（P2M→M2M→M2L SVD→L2L→L2P + P2P，同步支持复趋肤 `x_eff`） | `FMMQuadtree2D`, `FMMOperatorGPU`, `StaticZGroupFMM`, `StaticPaugFMM` |
| `solver_fmm.py` | 1,883 | **ML-bbFMM v2.0 求解器集成**（任意网格 + 全芯片 MBF + 柔性 Block-GMRES + AFS，同步接入复趋肤 `x_eff`） | `solve_mesh_fmm_gpu()`, `solve_fullchip_fmm()` |

### E. C++/OpenMP 底层加速内核（`openpeec/kernels/`，4,381 行）

| 文件 | 行数 | 职责 | 编译产物（本地构建，不入库） |
|---|---:|---|---|
| `_fast_green.cpp` | 617 | 64 点 Hankel / Sommerfeld 积分 OpenMP 批量计算 | `prebuilt/<abi>/_fast_green.so` |
| `_fast_kernels.cpp` | 890 | Hoer-Love 互感、`exact_rect_G4` 闭式平行板电位、Wilton/Ghosh、CPU Dense `Z_f`（含 v7.2 `x_eff` 内感抗）/`P_tot` 装配 | `prebuilt/<abi>/_fast_kernels.so` |
| `_haca_core.cpp` | 2,006 | H-ACA 近场/远场装配（含 v7.2 `x_eff` 对角复趋肤）、方向投影 (`HX`/`HY`/`Z`)、CPU OpenMP 矩阵向量乘与块对角求逆 | `prebuilt/<abi>/_haca_core.so` |
| `_fmm_p2p.cpp` | 868 | FMM 对称上三角近场 P2P 静态几何预计算（含 `exact_rect_G4` & 零长保护）与频点装配（含 v7.2 `x_eff`） | `prebuilt/<abi>/_fmm_p2p.so` |

> **跨平台 ABI 机制**：`openpeec/kernels/build.sh` 按宿主 glibc 与 GCC 版本自动构建到 `openpeec/kernels/prebuilt/<abi>/`（自动选择 `-std=c++11` 或 `-std=c++17`，支持旧版 EL7 与现代 Linux 发行版），`_kernels.py` 运行时自动匹配或读取 `OPENPEEC_KERNEL_DIR`，避免 `CXXABI` / `GLIBC` 冲突。

---

## 3. 核心物理公式、v7.2.0 精度升级与三大求解器调用链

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
  - **v7.2.0 Kramers-Kronig 因果复趋肤阻抗（`compute_skin_impedance_delta`）**：对厚金属表层丝条统一计算交流电阻 $R_{\text{eff}}(\omega)$ 与内电感修正 $X_{\text{eff}}(\omega)$，在 Dense（CUDA & OpenMP）、H-ACA 与 FMM 全部引擎的对角项中一致注入；
  - 静态电感 $L_f$ 采用精确 Hoer-Love 矩形截面公式；
  - 层内 z-split 垂直连接丝与端口虚丝设为 `length <= 1e-8 m`，在所有 4 个内核及 FMM `W_all` 中强制 $L_{zz}=0, \text{dot}=0$（仅保留纯串联电阻）；
  - 高频辐射项采用 Bochner 正定 sinc 形式保证严格无源。
- **$P(\omega) = c_\infty P_0 + \Delta G_\phi(\rho, z_i, z_j)$**：
  - 平行且近距离矩形面片采用 **4D 解析闭式势函数 `exact_rect_G4`**（覆盖 `_fast_kernels.cpp`、`_haca_core.cpp`、`_fmm_p2p.cpp`、`solver_dense.py` CUDA），消除超薄 MIM 介质（如 40 nm Si₃N₄）数值积分误差；
  - 其余近场采用对称 3×3 GL + Wilton 精确内积分，自项/同轴项采用 Ghosh 矩形距离 PDF 积分。
- **v7.2.0 几何建模三项改进（`mesher.py`）**：
  - **分布式面积加权宽过孔（`_wide_via_subcuts`）**：对跨度 $> 2.2\ \mu\text{m}$ 或面积 $> 4\ \mu\text{m}^2$ 的宽过孔/过孔阵列取消单点等势 hub 坍缩，在上下金属面注入匹配子网格并按面积加权分配多根垂直过孔柱与正交水平抽头；
  - **严格内接共形斜边（`_extract_parallel_angled_strips` / `_has_keyhole_slit`）**：对 45°/任意角斜线及带键槽环路多边形进行布尔拆解，提取共形斜带消除阶梯锯齿；
  - **$\delta(f_{\max})$ 几何非均匀 2D 趋肤分层（`_skin_z_ratio`）**：依据导体电导率与最高求解频点趋肤深度动态确定非均匀厚度分层比例。
- **功率共轭端口激励（`build_port_merge_and_excitation`）**：
  - 支持 EMX 多引脚参考地（如 `P1=RFIN:GN,GS`）与宽导体边缘均匀电流权重 `port_weights`（$I_k = w_k I_p,\ V_p = \sum w_k V_k$），保证严格互易（$S = S^T$）与无源性（$\sigma_{\max}(S) \le 1$）。
  - 由解得端口电压直接提取散射矩阵：$S = E_{\text{ports}}^T V - I_p$。

### 3.2 三大求解器如何通过 `router.solve()` 统一调度

```text
router.solve(gds, proc, freqs, mode="auto", accuracy="standard", ...)
  │
  ├─ 1. inspect_gds()             → 统计多边形、层次深度、调用 discovery.py 识别重复 MOM
  │
  ├─ 2. 精度档位解析 (accuracy="standard" | "high"):
  │    ├─ standard                → 紧凑 DOF + 全量 v7.2 普适物理（宽过孔/共形斜边/复趋肤）
  │    └─ high                    → 加密网格与趋肤分层（流片签核与高频耦合精细提取）
  │
  ├─ 3. 路由选择 (mode="auto"):
  │    ├─ 重复旁路阵列 (n_caps >= 4)      → solve_fullchip_haca() (或 --mode fmm → solve_fullchip_fmm())
  │    ├─ 单颗独立 MOM 单元               → solve_unit_cell_gpu() (GPU CUDA / CPU OpenMP)
  │    └─ 任意版图 build_gds_mesh() 建网后:
  │         ├─ GPU: MNA <= 36k            → solve_mesh_dense_gpu()  (CUDA Dense LU)
  │         ├─ GPU: 36k < MNA < 80k       → solve_mesh_haca_gpu()   (GPU H-ACA + Block-LDU GMRES)
  │         ├─ GPU: MNA >= 80k            → solve_mesh_fmm_gpu()    (GPU 2.5D ML-bbFMM v2.0 + M2L SVD)
  │         ├─ CPU: F <= 2.2k & P <= 2.2k → solve_mesh_dense_gpu()  (OpenMP Dense + SciPy LU)
  │         └─ CPU: F > 2.2k or P > 2.2k  → solve_mesh_haca_gpu()   (OpenMP H-ACA + SuperLU/GMRES)
  │
  └─ 4. 频扫策略:
       ├─ CLI 频点数 >= 25 (未指定 --no-afs) → 自动包裹 afs.adaptive_frequency_sweep() (仅实解 ~6-11 频点)
       └─ 其余情况                           → 逐频点直接求解，写标准 Touchstone .sNp
```

---

## 4. 快速二次开发与代码定位指引

- **修改版图图层/工艺解析**：看 `openpeec/stackup.py`（`parse_proc_file`）
- **修改网格细分、宽过孔子网格、共形斜边、趋肤分层、端口贴边或拓扑审计**：看 `openpeec/mesher.py`（`build_gds_mesh`、`_wide_via_subcuts`、`_extract_parallel_angled_strips`、`_skin_z_ratio`、`audit_mesh_topology`）
- **修改复趋肤阻抗模型**：看 `openpeec/solver_dense.py`（`compute_skin_impedance_delta`），修改后 Dense / H-ACA / FMM 引擎自动同步生效
- **修改介质栈格林函数 / Sommerfeld 积分**：看 `openpeec/green.py` + `openpeec/kernels/_fast_green.cpp`
- **修改近场电位 / 互感核**：同步检查 `_fast_kernels.cpp`、`_haca_core.cpp`、`_fmm_p2p.cpp` 和 `solver_dense.py` 中的 `_CUDA_SRC`，修改后在目标机器重新执行 `bash openpeec/kernels/build.sh`
- **修改自动路由阈值、`--accuracy` 档位参数或新增 CLI 选项**：看 `openpeec/router.py` 与 `openpeec/cli.py`
- **修改预检规则（浮空端口、未扣管子、Dummy 命名）**：看 `openpeec/precheck.py`
