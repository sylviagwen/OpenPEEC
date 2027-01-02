[English](CHANGELOG.md) | **简体中文**

# 更新日志（Changelog）

本文件记录 **OpenPEEC** 的全部重要版本变更。OpenPEEC 遵循语义化版本规范（`0.7.x`）。

---

## [0.7.5] — 2027-01-02

### 缺陷修复与 Issue 关闭
- **显式 `--freq` 单位解析与亚 Hz 精度修复（Fixes #1）**：
  - 修复 `_parse_single_freq_hz`，确保带显式无前缀 `Hz` 单位的频点（例如 `1Hz`、`1000000000Hz`、`1Hz:3Hz:1Hz`）不再被误读为 `GHz`；无单位裸数字继续默认 `GHz`。
  - 修复亚 Hz 扫频端点精度，并在内存分配前新增频点数量上限拦截，防止超大规模扫频触发 OOM。
- **5 项关键代码审计修复（`tests/test_review_5findings.py`）**：
  - **格林函数表 `rho_grid` 覆盖范围（`green.py`、`solver_dense.py`、`solver_haca.py`）**：按宽面片等效半径单调扩展对角/同轴 `rho_grid` 端点范围，杜绝原生 Dense 与 H-ACA 内核中的负自电位系数（`P_ii < 0`）。
  - **GDS 阵列发现几何与变换保真度（`discovery.py`）**：修复纳米单位 GDS 缩放、嵌套 `AREF` 变换、非矩形/立柱单元面积统计、亚 50 nm 正交多边形保留、45° 细长走线内接覆盖，以及缩放或非 D4 旋转时的安全回退。
  - **无历史依赖的工艺栈与网格缓存（`mesher.py`、`stackup.py`）**：消除跨调用材质/网格缓存历史依赖，并在工艺栈记忆化中追踪 `ParsedProcess` 原地修改。
  - **亚 Hz 频点端点解析（`cli.py`）**：确保离散列表与 `start:stop:step` 扫频精确保留亚 Hz 端点及显式 `Hz`/`kHz`/`MHz`/`GHz`/`THz` 单位。
  - **严格 `1.0x` GMRES 收敛门禁、`--no-afs` 全点直算与质检/Touchstone 告警（`solver_haca.py`、`solver_fmm.py`、`router.py`、`afs.py`、`postprocess.py`、`cli.py`）**：强制执行 `<= 1.0x` GMRES 容差收敛检查，将 `gmres_converged` 透传至 AFS 汇总与 Touchstone 质检头；确保 `--no-afs` / `afs=False` 完全关闭旧式 Dense 插值实现逐点直算；参考与仿真频点网格无重叠时拒绝构造虚假 `rms_all` 指标。

### 物理建模与数值增强
- **厚金属边缘趋肤效应建模（`mesher.py`、`solver_dense.py`）**：改进边缘电流趋肤离散，并在 Dense、H-ACA 与 FMM 求解器中统一因果复趋肤阻抗；新增 `n_x_clamped` 透明遥测与零电感垂直连接丝防护。
- **宽端口边界条件选项（`cli.py`、`mesher.py`、`solver_dense.py`）**：在默认均匀电流密度宽边端口激励外，新增 `--equipotential-ports` 命令行选项以支持等电位宽边端口边界。
- **高 Q 自适应扫频（`afs.py`）**：重构高 Q Loewner/AAA 自适应加密并加入因果右半平面极点防护，消除通带假谷，同时保持精确 EM 样本严格只读且不钳位（`protected_indices`）。
- **GPU 远场 FP64 累加内核（`solver_dense.py`、`fmm.py`）**：新增远场 GPU 相互作用 FP64 累加、通过 `green.eps_at()` 动态查询介电常数（移除硬编码介电常数），以及 `kh_max` 自适应 FMM 切比雪夫阶数（`p_ord`）。
- **复 Sommerfeld 轮廓与有耗介质静态尾项（`green.py`、`_fast_green.cpp`）**：稳定 100–200 GHz 变形对角 Hankel-64 复轮廓积分，并提取有耗介质的复静态尾项 `C_inf`。
- **严格内核 ABI 握手校验（`_kernels.py`、`openpeec/kernels/*.cpp`）**：新增导出的 `openpeec_kernel_abi_version()`（`ABI v705`），加载时强制校验以防止旧共享库引发静默崩溃。
- **安全 `.proc` 表达式求值与拓扑门禁（`stackup.py`、`precheck.py`、`mesher.py`）**：采用 AST 白名单与公差名义值剥离加固 `.proc` 解析，新增岛屿作用域过孔合并、短路/死端口拒绝、顶层金属标签优先及严格的 `demos/` 质检校验（`audit_demo_qa` / `verify_demo_outputs`）。

### 内存与性能优化
- **H-ACA `MADV_NOHUGEPAGE` 防护（`_haca_core.cpp`）**：防止 Linux 透明大页整理导致的大规模 H-ACA 内存分配停顿。
- **CPU/GPU 零拷贝缓冲别名根治与行分条矩阵向量乘（`solver_haca.py`、`_haca_core.cpp`）**：根治零拷贝缓冲别名，并将 CPU `_haca_core.cpp` 矩阵向量乘改为行分条累加（移除每线程整向量 `Y_local` 临时分配）。
- **分层 CPU/GPU Schur LU 排序与持久 AFS 树复用（`solver_haca.py`）**：为 CPU/GPU Schur 补 LU 分解选用 `MMD_AT_PLUS_A` / `COLAMD` 填充削减排序，大幅降低 CPU 峰值内存的同时保持全波求解吞吐，并配合 AFS 期间单次构建复用静态 H-ACA 树。
- **FMM 显存回收与全精度无源审计（`fmm.py`、`solver_fmm.py`、`postprocess.py`）**：新增单槽工作缓冲、显式 GPU 显存回收、GMRES `max_krylov_mb` 列分批、Touchstone 1.0 默认 `MA` + `R z0` 透传以及全精度未钳位无源/互易审计。

### 验证结果
- **79 / 79 项自包含合成回归单测（`tests/`）**：由 18 项扩展至 **79** 项单元测试（`test_p0_regression.py` + `test_p1_regression.py` + `test_review_5findings.py`），在 CUDA GPU 与 CPU OpenMP 宿主机上均以 `0` 失败、`0` 警告通过。

---

## [0.7.3] — 2027-01-01

- 全面解决全部 16 项代码审计 P0 缺陷（`tests/test_p0_regression.py`，18/18 合成回归单测通过）。
- 引入对称化前原始互易性（`rec_raw_max`）、精确样本未钳位无源性（`sv_raw_max`）、AFS 精确样本只读保护（`protected_indices`）以及质检违规返回退出码 `3`。
- 新增 Case 2B 宽切面 / 斜边界分布式端口支持。
- 新增 100% 开源 Apache-2.0 IHP SG13G2 可复现 Demo 套件（`demos/`），对标真实晶圆 VNA 实测与开源 AWS Palace 3D FEM，并附中英文双语 300 DPI 展示海报。
