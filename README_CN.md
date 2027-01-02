<div align="center">

<p><a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong></p>

# OpenPEEC

**面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的开源全波 2.5D/3D PEEC/MPIE 电磁求解器**  
**Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver for RF, mmWave, Sub-THz & Analog IC**

[![版本](https://img.shields.io/badge/version-v0.7.5-2563EB.svg)](https://github.com/sylviagwen/OpenPEEC/releases/tag/v0.7.5)
[![协议](https://img.shields.io/badge/license-Apache--2.0-10B981.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB.svg)](pyproject.toml)
[![后端](https://img.shields.io/badge/backend-CUDA%20GPU%20%2B%20CPU%20OpenMP-7C3AED.svg)](docs/CODE_READING_GUIDE_CN.md)
[![单测](https://img.shields.io/badge/pytest-79%2F79%20PASS-059669.svg)](tests/)
[![IHP SG13G2](https://img.shields.io/badge/IHP%20SG13G2-70%2F70%20PASS-059669.svg)](demos/README_CN.md)

<br/>

<img src="docs/assets/openpeec_ihp_social_hero.png" alt="OpenPEEC v0.7.5 IHP SG13G2 中文基准总览" width="96%"/>

<sub>
300 DPI 海报 — 中文版：<a href="docs/assets/openpeec_ihp_social_hero.png">横版总览 (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_xhs_portrait.png">竖版信息卡 (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card.png">亚太赫兹与 MIM 专题 (16:9)</a> &nbsp;|&nbsp; English: <a href="docs/assets/openpeec_ihp_social_hero_en.png">Hero (16:9)</a> · <a href="docs/assets/openpeec_ihp_social_portrait_en.png">Portrait (3:4)</a> · <a href="docs/assets/openpeec_ihp_social_mmwave_card_en.png">Sub-THz &amp; MIM (16:9)</a>
</sub>

</div>

---

## 核心概览

**OpenPEEC v0.7.5** 提供**单器件到全芯片统一入口**的全波 2.5D/3D PEEC/MPIE 电磁提取引擎：直接输入标准 **GDSII 版图** 与纯文本 **`.proc` 工艺栈**，一键输出标准 **Touchstone `.sNp`** S 参数，并透明打印对称化前原始互易偏差（`rec_raw_max`）与未钳位原始无源奇异值（`sv_raw_max`）诚实质检卡——全面覆盖单颗螺旋电感、40 nm 超薄 MIM 电容、200 GHz D-Band 巴伦以及包含大规模旁路阵列的全芯片级射频前端，原生支持单卡 NVIDIA CUDA GPU 与多核 CPU OpenMP。

> **版本说明**：OpenPEEC 采用标准开源语义化版本（`0.7.x`），当前最新正式版本为 **`v0.7.5`**。完整版本演进记录详见 [`CHANGELOG_CN.md`](CHANGELOG_CN.md)。

---

## v0.7.5 核心更新

在 `v0.7.3` 数值加固与诚实质检体系基础上，**`v0.7.5`** 修复了 Issue `#1`、解决了 5 项深度代码审计问题、升级了高 Q / 厚金属物理建模，并带来显著的 CPU/GPU 内存与内核性能提升——全部通过 **79/79** 项自包含回归单测（`0` 失败、`0` 警告）：

1. **CLI `--freq` 显式单位解析修复与 OOM 前置拦截（Fixes [#1](https://github.com/sylviagwen/OpenPEEC/issues/1)）**：
   - 修复 `_parse_single_freq_hz`，确保带显式 `Hz` 单位的输入（`1Hz`、`1000000000Hz`、`1Hz:3Hz:1Hz`）严格按 Hz 解析，无单位裸数字继续默认 GHz；同时新增前置频点数量检查，在内存分配前拦截超大规模频点扫描以防止 OOM。
2. **5 项关键代码审计修复（`tests/test_review_5findings.py`）**：
   - **格林函数表对角 `rho_grid` 范围扩展（`green.py`、`solver_dense.py`、`solver_haca.py`）**：按宽面片等效半径单调扩展对角/同轴 `rho_grid` 边界，杜绝原生 Dense 与 H-ACA 内核中的负自电位系数（`P_ii < 0`）。
   - **GDS 阵列发现几何与变换保真度（`discovery.py`）**：修复纳米单位 GDS 缩放、嵌套 `AREF` 变换、非矩形/立柱面积统计、亚 50 nm 正交多边形保留、45° 细长线内接覆盖，以及缩放或非 D4 旋转的安全回退。
   - **无历史依赖的工艺栈与网格缓存（`mesher.py`、`stackup.py`）**：消除跨调用材质/网格缓存历史依赖，并在工艺栈记忆化中追踪 `ParsedProcess` 原地修改。
   - **亚 Hz 频段端点精度（`cli.py`）**：在离散列表与 `start:stop:step` 区间扫频中精确保留亚 Hz 端点与显式单位后缀。
   - **严格 `1.0x` GMRES 收敛门禁、`--no-afs` 全点直算与诚实质检透传（`solver_haca.py`、`solver_fmm.py`、`router.py`、`afs.py`、`postprocess.py`、`cli.py`）**：强制执行 `<= 1.0x` GMRES 容差收敛判定，将 `gmres_converged` 透传至 AFS 与 Touchstone 质检头；确保 `--no-afs` / `afs=False` 完全禁用旧式 Dense 插值实现逐点直算；参考与仿真频点无重叠时拒绝构造虚假 `rms_all`。
3. **物理建模与数值增强**：
   - **厚金属边缘趋肤与因果复趋肤阻抗（`mesher.py`、`solver_dense.py`）**：升级厚金属边缘趋肤离散，在 Dense/H-ACA/FMM 中统一注入因果复趋肤阻抗，稳定 100–200 GHz 复 Sommerfeld 轮廓积分，并提取有耗介质复 `C_inf`。
   - **宽端口等电位边界选项（`--equipotential-ports`）**：在默认均匀电流密度宽边端口之外新增等电位宽边端口模式。
   - **高 Q 自适应扫频（`afs.py`）**：重构高 Q Loewner/AAA 自适应加密并加入因果右半平面极点防护，消除通带假谷，同时保持精确 EM 样本严格只读（`protected_indices`）。
   - **GPU 远场 FP64 累加内核与强制 ABI `v705` 握手（`solver_dense.py`、`fmm.py`、`_kernels.py`）**：新增远场 FP64 累加、动态 `green.eps_at()` 介电查表、`kh_max` 自适应 FMM 切比雪夫阶数，并在加载时强制校验 `openpeec_kernel_abi_version() == 705`。
4. **内存与性能优化**：
   - **H-ACA `MADV_NOHUGEPAGE` 防护（`_haca_core.cpp`）**：防止 Linux 透明大页整理导致的大规模 H-ACA 内存停顿。
   - **零拷贝缓冲别名根治与行分条 CPU 矩阵向量乘（`solver_haca.py`、`_haca_core.cpp`）**：根治 CPU/GPU 零拷贝缓冲别名，消除每线程整向量 `Y_local` 临时分配。
   - **分层 CPU/GPU Schur LU 排序与 AFS 静态树持久复用（`solver_haca.py`）**：采用 `MMD_AT_PLUS_A` / `COLAMD` 填充削减排序显著压低 CPU 峰值内存，同时在 AFS 扫频中单次构建并全程复用 H-ACA 静态树。
   - **FMM 显存显式回收与全精度无源审计（`fmm.py`、`solver_fmm.py`、`postprocess.py`）**：引入单槽工作缓冲、GMRES `max_krylov_mb` 列分批、显式显存回收、Touchstone 1.0 默认 `MA` + `R z0` 透传以及全精度无源/互易审计。

### 开源验证总览（`v0.7.5`）

| 开源回归 / IHP SG13G2 基准套件 | 开源 / 晶圆实测验证结果 | 诚实质检遥测 | 说明 |
|---|---:|---|---|
| **自包含回归单测套件（`tests/`）** | **`79 / 79 PASS`** | `0` 失败 · `0` 警告 | 18 P0 + 48 P1/P2/性能 + 13 项审计 A1–A5 单测（GPU & CPU） |
| **IHP SG13G2 全量压测套件（70 算例）** | **`70 / 70 PASS`** | `0` 飞线/断桥 · `0` 浮空口 | 严格未钳位 / 对称化前原始质检（`n_clamped = 0`） |
| **`Demo 01` 6.2 nH 真实流片硅基螺旋电感（`0.5–14 GHz`）** | **`2.92%`** vs Palace 3D FEM · **`4.55%`** vs VNA | `sv_max = 0.9916` · `rec_max = 0` | GPU `17.7 s`（`0.38 GB` VRAM）/ 4 核 CPU `22.2 s` |
| **`Demo 02` 100–200 GHz D-Band 亚太赫兹巴伦** | **`0.175 dB`** max `\|ΔS21\|` vs Palace AMR5 | `sv_max = 0.9559` · `rec_max = 0` | `0.128 dB` RMS `\|ΔS21\|`，`4.26%` S-RMS，`1.12 GB` VRAM |
| **`Demo 03` 40 nm 超薄 MIM 巴伦（`7,811` 多边形）** | **`2.22%`** S-RMS vs Palace AMR2 | `sv_max = 0.9407` · `max \|ΔS21\| = 0.131 dB` | 解析 4D `G4` + GPU FMM v2.0（26 点 AFS 仅 `115.2 s`） |
| **`Demo 04` 64 旁路 MOM（`3,840` 指）+ 双级射频芯片** | **`77.7 s`**（50 点 AFS + MBF） | `sv_max = 0.9934` · `rec_max = 0` | 单卡 RTX 4090：`3.86 GB` RAM / `1.67 GB` VRAM |

<div align="center">
<img src="docs/assets/openpeec_ihp_social_mmwave_card.png" alt="OpenPEEC 亚太赫兹 200 GHz、40nm MIM 与 70/70 验证专题图" width="96%"/>
</div>

---

## 三步快速上手

> **支持平台**：配备 GCC（`g++` + OpenMP）与 Python 3.8+ 的 Linux x86_64/aarch64 主机。纯 CPU 工作站通过 OpenMP 原生运行 Dense 与 H-ACA；配备 NVIDIA CUDA GPU + CuPy 即可解锁 GPU Dense/H-ACA 与 **2.5D ML-bbFMM v2.0**。

### 第一步：克隆并安装 Python 包

```bash
git clone https://github.com/sylviagwen/OpenPEEC.git
cd OpenPEEC
pip install -e .

# 可选：安装对应 CUDA 版本的 CuPy 以启用 NVIDIA GPU 与 FMM v2.0 加速
pip install cupy-cuda12x
```

### 第二步：编译本地 C++/OpenMP 内核

```bash
bash openpeec/kernels/build.sh
```

该脚本自动匹配宿主 glibc / GCC ABI，构建 4 个导出 ABI `v705` 的本地加速共享库（`_fast_green.so`、`_fast_kernels.so`、`_haca_core.so`、`_fmm_p2p.so`）。

### 第三步：环境自检、回归测试与首次全波求解

```bash
# 1. 2 秒环境体检、ABI v705 校验与物理自检
openpeec --version
openpeec doctor

# 2. 运行全部 79 项自包含合成几何回归测试
pytest -q tests/

# 3. 1 秒版图健康检查（图层匹配、浮空端口、未扣有源器件、Dummy Fill）
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc

# 4. 1–50 GHz 宽带全波求解（默认 --accuracy standard + AFS）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p

# 5. 流片签核高精档（--accuracy high，支持显式 Hz 单位如 --freq 1Hz,1MHz,1GHz）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p
```

或者一键运行内置开源快速验证脚本：

```bash
bash examples/run_examples.sh
```

---

## 开源可复现基准套件（IHP SG13G2）

全部 4 项展示基准位于 [`demos/`](demos/README_CN.md)，均采用 100% 开源 Apache-2.0 IHP SG13G2 `.proc` 工艺栈、GDSII 版图、真实晶圆 VNA 实测与开源 AWS Palace 3D FEM 参考 Touchstone、完整实测记录（[`demos/results/benchmark_summary.json`](demos/results/benchmark_summary.json)）、独立诚实质检脚本（`audit_demo_qa` / `verify_demo_outputs`）以及双语 300 DPI 绘图脚本（[`demos/plot_social_showcase.py`](demos/plot_social_showcase.py)）。

| # | 基准结构 | 频点网格 | OpenPEEC 耗时与内存 | 开源 / 实测精度与物理质检 | 一键复现命令 |
|---|---|---|---:|---|---|
| **01** | **6.2 nH 真实流片硅基螺旋电感** | `0.5–14 GHz`（28 点） | GPU `17.7 s`（`1.77 GB` RAM / `0.38 GB` VRAM）<br>4 核 CPU `22.2 s`（`1.23 GB` RAM） | **`2.92%`** S-RMS vs Palace 3D FEM<br>**`4.55%`** vs 晶圆 VNA · `sv_max=0.9916` | `python3 demos/demo_01_silicon_spiral_vna/run.py` |
| **02** | **100–200 GHz 亚太赫兹 D-Band 巴伦** | `100–200 GHz`（26 点） | GPU `110.8 s`（6 AFS 采样）<br>`3.57 GB` RAM / `1.12 GB` VRAM | **`0.175 dB`** max `\|ΔS21\|` vs Palace AMR5<br>**`4.26%`** S-RMS · `sv_max=0.9559` | `python3 demos/demo_02_dband_balun_200g/run.py` |
| **03** | **40 nm 超薄 MIM 巴伦**（`7,811` 多边形） | `17–22 GHz`（6 点 / 26 点 AFS） | GPU `115.2 s`（26 点 AFS）<br>`4.14 GB` RAM / `1.84 GB` VRAM | **`2.22%`** S-RMS vs Palace 3D FEM AMR2<br>**`0.131 dB`** max `\|ΔS21\|` · `sv_max=0.9407` | `python3 demos/demo_03_mim_balun_40nm/run.py` |
| **04** | **64 旁路 MOM（`3,840` 指）+ 双级射频芯片** | `0.3–15.0 GHz`（50 点） | GPU `77.7 s`（6 AFS + MBF）<br>`3.86 GB` RAM / `1.67 GB` VRAM | 全芯片 `480 × 507 µm`（`7.08 pF` MOM 阵列）<br>`sv_max=0.9934` · 严格无源且互易 | `python3 demos/demo_04_high_bypass_chip_scale/run.py` |

一键顺序运行全部 4 项基准并重新生成中英文 300 DPI 海报：

```bash
python3 demos/run_all_demos.py
python3 demos/plot_social_showcase.py --lang both
```

---

## 独立第三方开源硅基盲测（`em-reference-suite`，0.01–240 GHz）

为在不调参、不掩盖边界缺陷的前提下端到端验证 **OpenPEEC v0.7.5**，我们对第三方开源零 NDA 基准仓库 [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) 中的全部 **8 颗硅基片上无源版图** 完成了独立盲测——覆盖 **SPARX160 80–240 GHz 亚太赫兹无源器件**（4 颗版图，高达 135.8k MNA 未知数）与 **IHP SG13G2 130 nm SiGe BiCMOS 无源器件**（4 颗版图，0.01–200 GHz）——严格对标**真实硅片 VNA 实测**与**开源 [`awslabs/palace`](https://github.com/awslabs/palace) 3D FEM**。

- **完整报告、消融实验与复现指南**：[`docs/benchmarks/em_reference_suite_v075/README_CN.md`](docs/benchmarks/em_reference_suite_v075/README_CN.md)（[English](docs/benchmarks/em_reference_suite_v075/README.md)）
- **开源 `.proc` 工艺栈**：[`docs/benchmarks/em_reference_suite_v075/stackups/`](docs/benchmarks/em_reference_suite_v075/stackups/)（`sparx_sg13g2_nosub.proc`、`ihp_sg13g2_planar.proc`、`ihp_sg13g2_barefloor.proc`）
- **机器可读遥测与指标 JSON**：[`docs/benchmarks/em_reference_suite_v075/oss_8layouts_v075_summary.json`](docs/benchmarks/em_reference_suite_v075/oss_8layouts_v075_summary.json)

### OpenPEEC v0.7.5 vs. 开源 AWS Palace 3D FEM：速度、内存与未知数对比

严格只采用**经核实的公开上游实测数字**（零杜撰、零外推；OpenPEEC CPU 采用 **8 线程 OpenMP**，AWS Palace 参考采用 **16 核工作站**）：

<div align="center">
<img src="docs/assets/fig_oss_speedup_ram_vs_palace_v075_cn.png" alt="OpenPEEC v0.7.5 vs. 开源 AWS Palace 3D FEM 速度、内存与未知数实测对比" width="96%"/>
</div>

<br/>

| 基准与频段 | OpenPEEC v0.7.5（8 线程 CPU） | 公开 AWS Palace 3D FEM（16 核工作站） | 经核实的速度 / 内存 / 精度优势 |
|---|---|---|---|
| **`ihp_sg13g2_line880`**<br>`0.5–110 GHz` | `20,974` DOF · **`49.1 s`**（AFS）/ `73.4 s`（直算）<br>**`0.52–0.57 GB`** RAM | Order-2：`589k` DOF，`1,409.7 s`<br>Order-3（收敛基准）：`1.72M` DOF，**`6,163.3 s`**，**`17.0 GB`** | 对比 Order-3 **快 `123×`（核时省 `~246×`）、省 `33×` 内存、少 `82×` 未知数**（对比 Order-2 也快 `28.7×`）；对比 Palace **`2.30%`**、对比 VNA **`3.10%`** |
| **`ihp_sg13g2_l6n2`**<br>OP `0.1–50 GHz` vs Pal `0–14 GHz` | `32,461` DOF · **`111 s`** *（频宽更宽 3.6×）*<br>**`1.18 GB`** RAM | 体积 2 µm 平面：`1.16M` DOF，`461 s`，`16.48 GB`<br>体积 2 µm 共形：`1.44M` DOF，`1,317 s`，`21.19 GB`<br>体积 1 µm 签核：`2.88M` DOF，**`2,085 s`**，**`39.82 GB`** | 在更宽 `3.6×` 的频段上**快 `4.1×–18.6×`、省 `14×–34×` 内存、少 `36×–89×` 未知数**；0.1–15G 对比 VNA **`1.85%`** |
| **`ihp_sg13g2_transformer`**<br>`0.01–200 GHz`（5 端口） | `13,596` DOF · **`69.6 s`**<br>**`0.65 GB`** RAM | 表面阻抗 1 µm *（Q 偏高 +23–30%）*：`582k` DOF，`81 s`，`6.0 GB`（`Qp=12.43`）<br>体趋肤 `'solve_inside_skin'` 1 µm *（真 Q 金标）*：`1.45M` DOF，**`300 s`**（`Qp=9.53, Qs=9.21`）；3 轮 AMR **`31 min / 21.3 GB`** | 直接命中 1.45M-DOF 体趋肤金标至 **`0.5%`（`Qp=9.48 vs. 9.53`）与 `1.6%`（`Qs=9.36 vs. 9.21`）**，同时**少 `107×` 未知数、壁钟快 `4.3×`（核时省 `8.6×`）、内存省 `~10×–33×`** |
| **`SPARX160` 四件套与 `l2n0`** | `wpd`：**`13.4 s / 0.17 GB`**（CPU 8T）<br>`core`（135.8k DOF）：**`11m 56s / 3.61 GB VRAM`**（RTX 4090） | 上游未公开精确耗时/内存（`SG13CMOS_SPARX` README 原文注明 `wpd` 是回归最慢步骤、默认跳过，`core` 耗时约为其余三子块总和的 `20×`、默认 `make all` 不跑） | 诚实未绘入柱状图；全 8 布局精确遥测详见 `oss_8layouts_v075_summary.json` |

### 全 8 颗版图 S 参数与关键射频指标对比图

<div align="center">
<img src="docs/assets/fig_oss_sparx160_80_240g_v075.png" alt="OpenPEEC v0.7.5 盲测 — SPARX160 亚太赫兹套件（80–240 GHz）" width="96%"/>
<br/>
<sub><b>A 组 — SPARX160 亚太赫兹硅基套件（80–240 GHz，IHP SG13G2 BEOL）</b>：OpenPEEC v0.7.5（实线）vs. AWS Palace 3D FEM（虚线）。</sub>
<br/><br/>
<img src="docs/assets/fig_oss_ihp_sg13g2_4layouts_v075.png" alt="OpenPEEC v0.7.5 盲测 — IHP SG13G2 130 nm 开源硅基套件" width="96%"/>
<br/>
<sub><b>B 组 — IHP SG13G2 130 nm SiGe BiCMOS 套件（0.01–200 GHz）</b>：OpenPEEC v0.7.5 vs. 晶圆实测 VNA 与 AWS Palace 3D FEM。</sub>
</div>

<br/>

### 8 颗版图盲测核心汇总表（`v0.7.5`）

| 分组 / 版图 | 端口与频段 | 未知数 / 设备 | 耗时与峰值内存 | 对比开源参考精度 | 物理与诚实质检亮点 |
|---|---|---:|---:|---|---|
| **SPARX160** `sparx160_blc`<br>*（90° 分支线耦合器）* | 4 口 · `80–240 GHz` | 25.0k · CPU 8T | `98.4 s` · `0.82 GB` | **`2.38%`** S-RMS vs. Palace（相位中位差 `1.47°`） | @160G 正交相位 `Δφ = 87.8° vs. 86.6°` · `sv_raw = 0.9951` · `n_clamped = 0` |
| **SPARX160** `sparx160_bpf`<br>*（发夹耦合线带通滤波器）* | 2 口 · `80–240 GHz` | 51.9k · CPU 8T | `400.8 s` · `2.20 GB` | **`4.74%`** S-RMS（`0.38 dB` RMSE > −40 dB） | **中心频率 `f0 = 158.4 GHz` 与 `3 dB 带宽 = 20.8 GHz`（`150.4–171.2 GHz`）与 Palace 完全精确重合** |
| **SPARX160** `sparx160_core`<br>*（六端口接收机核心）* | 7 口 · `80–240 GHz` | **135.8k** · RTX 4090 | `715.9 s` · `3.61 GB` VRAM | `P2_G` 局部修复后全频段 **`4.24%`**（通带 **`3.59%`**）*（原始 `8.34%`）* | 原始盲测暴露 `V076-BUG-01`；局部化 `P2_G` 使 `S22` RMS 骤降 **`10.4×`**（`33.6% -> 3.22%`），4 路 RF 峰值精确对齐 `158.4 GHz` |
| **SPARX160** `sparx160_wpd`<br>*（威尔金森功分器）* | 3 口 · `80–240 GHz` | 6.5k · CPU 8T | **`13.4 s`** · `0.17 GB` | 原始 S-RMS `7.73%`（相位中位差 `2.49°`） | 干净 `92.5%` 功率守恒；上游 `published/palace.s3p` P2/P3 端口悬空 65%（`Re(Z22)=17.6 vs. 4.2 Ω`，`Re(Z11)` 吻合至 `0.01 Ω`） |
| **IHP SG13G2** `ihp_sg13g2_line880`<br>*（880 µm 微带线）* | 2 口 · `0.5–110 GHz` | 21.0k · CPU 8T | **`49.1 s`** AFS / `73.4 s` `--no-afs`<br>`0.52–0.57 GB` | 对比 Palace **`2.30%`** · 对比 VNA **`3.10%`** *（裸底面）* | 较 Palace Order-3（`6,163.3 s`, `17.0 GB`）**快 `123×`、省 `33×` 内存**；AFS 暴露 `V076-BUG-02`（`--no-afs` 干净返回 `exit=0`） |
| **IHP SG13G2** `ihp_sg13g2_transformer`<br>*（中心抽头 30 GHz 变压器）* | 5 口 · `0.01–200 GHz` | 13.6k · CPU 8T | `69.6 s` · `0.65 GB` | **`1.22%`**（60G）/ **`1.52%`**（110G）/ **`2.65%`**（200G） | `k = 0.7018 vs. 0.7079` · **严格服从直流欧姆定律**（10 MHz `Rp = 5.33 Ω`、`Rs = 3.87 Ω`，匹配解析 `5.04–5.30 / 3.72–3.87 Ω` 与 1.45M-DOF 体趋肤金标） |
| **IHP SG13G2** `ihp_sg13g2_l2n0`<br>*（2 nH 螺旋电感）* | 1 口差分 · `0.1–50 GHz` | 16.4k · CPU 8T | `11.5–14.6 s` · `0.42 GB` | 裸底面对比 VNA `Sdd11`-RMS **`2.48%`** | **干净夹逼晶圆 VNA 自谐振点**：`23.72 < VNA 25.57 < 25.79 GHz` · `Q_pk = 23.55 vs. 23.52` |
| **IHP SG13G2** `ihp_sg13g2_l6n2`<br>*（6.2 nH 四匝螺旋电感）* | 2 口 · `0.1–50 GHz` | 32.5k · CPU 8T | `110.5–112.2 s` · `1.18 GB` | 裸底面 0.1–15G 对比 VNA **`1.85%`** | **干净夹逼晶圆 VNA 自谐振点**：`10.20 < VNA 11.07 < 11.35 GHz` · `L@1G = 5.033 vs. 5.009 nH` |

### 坦诚披露并排入 `v0.7.6` 的 2 项已知缺陷

本次盲测如实暴露了 **`v0.7.5` 的 2 项真实缺陷**，均已完成根因定位并排入 **`v0.7.6`** 修复（详见[完整报告第 8 节](docs/benchmarks/em_reference_suite_v075/README_CN.md#8-诚实缺陷审计与-v076-修复路线图)）：

1. **`V076-BUG-01`（高优先级 — `openpeec/mesher.py` 未共享长地边端口过抓）**：在 `sparx160_core` 中，地标签 `P2_G` 距一条未共享的 `263.44 µm` Metal5 地平面边界仅 `0.10 µm`，导致 `mesher.py` Case 1B/Case 2 将 `P2_G` 挂载到横跨整边的 45 个节点（160 GHz 下 `> λ_g/4`），而非匹配 `7.2 µm` 信号线宽（`S22` RMS 高达 `33.62%`）。将 `P2_G` 向内移 `3.0 µm` 即可恢复局部附着，使 `S22` RMS 骤降 **`10.4×`**（`3.22%`），全 7×7 S-RMS 由 `8.34%` 降至 `4.24%`。**`v0.7.6` 修复方案**：按配对信号端口宽度窗口限制 `:ref` 地边附着跨度。
2. **`V076-BUG-02`（中优先级 — `openpeec/afs.py` 与 CLI 质检门禁在极低损致密非均匀网格上的误报）**：在 `ihp_sg13g2_line880`（0.5 GHz 附近 `sv_raw = 0.999999`，419 点非均匀网格）上，有理插值 `1.3e-6` 的舍入微过冲（`sv_interp_raw = 1.0000013`）触发 `n_clamped = 3` 与硬性 `exit = 3` 质检失败，且 `B6` 极值扫描器卡死在 `-45 dB` `|S11|` 谷点。使用 `--no-afs` 直算可干净退出（`exit = 0`，`n_clamped = 0`）并与 AFS 吻合至 `0.001 dB`。**`v0.7.6` 修复方案**：对近无损钳位点引入数值舍入容差（`1e-4`），并防止 `B6` 重复选中已采样索引。

---

## 核心架构导览

OpenPEEC 通过统一的自动路由入口（`openpeec.router.solve`）无缝整合单器件提取与全芯片多器件仿真：

```mermaid
flowchart LR
    IN["GDSII + .proc"] --> PRE["precheck.py\n1-2s 版图体检"]
    IN --> STACK["stackup.py\nAST 白名单 .proc 解析"]
    PRE & STACK --> DISC["discovery.py\nPATH/非矩形 + 3D MOM 抽头"]
    DISC --> MESH["mesher.py\n宽过孔 + 边缘趋肤\n+ Case 2B / 等电位宽端口"]
    MESH --> ROUTE{"router.py\nmode='auto'\naccuracy='standard|high'"}
    ROUTE -->|"紧凑器件\nGPU MNA<=36k"| DENSE["solver_dense.py\nCUDA / OpenMP Dense LU\n+ 远场 FP64 + NaN 回退"]
    ROUTE -->|"中大规模 / CPU"| HACA["solver_haca.py\n零稠密 H-ACA\n+ 分层 Schur LU + 严格 GMRES"]
    ROUTE -->|"全芯片规模\nGPU MNA>=80k"| FMM["fmm.py + solver_fmm.py\n2.5D ML-bbFMM v2.0\n+ M2L SVD + MBF"]
    DENSE & HACA & FMM --> GREEN["green.py + C++/OpenMP 内核\nABI v705 Sommerfeld + 4D G4"]
    DENSE & HACA & FMM --> AFS["afs.py\n高 Q 精确样本只读 AFS"]
    AFS --> OUT["postprocess.py\nTouchstone .sNp + 诚实质检 (rc=3)"]
```

### 核心技术支柱

- **全波 N 层 Sommerfeld 格林函数（`green.py`、`_fast_green.cpp`）**：支持任意多层有耗硅、SOI 与 BEOL 介质栈，变形对角 Hankel-64 复轮廓确保 100–200 GHz 稳定积分，支持有耗介质复静态尾项 `C_inf` 与宽面片单调 `rho_grid` 样条扩展。
- **4D 解析闭式平行板电位（`exact_rect_G4`）与远场防抵消 Hoer-Love 互感**：彻底消除超薄介质（如 40 nm Si₃N₄ MIM 电容）上的数值积分崩溃，在全部 ABI `v705` C++/OpenMP 与 CUDA 内核中避免远场共线互感灾难性抵消。
- **厚金属边缘趋肤、分布式宽过孔与宽边端口（`mesher.py`、`solver_dense.py`）**：精细刻画 3D 过孔电流扩展、斜边走线、厚金属边缘趋肤效应、均匀电流密度或 `--equipotential-ports` 等电位宽边端口、$t/\delta$ 门控薄金属 Z 分层，并在 Dense/H-ACA/FMM 三大引擎中一致注入因果复趋肤阻抗。
- **零稠密方向解耦 H-ACA（`solver_haca.py`、`_haca_core.cpp`）**：融合 `MADV_NOHUGEPAGE` 防护、行分条 OpenMP 矩阵向量乘、分层 `MMD_AT_PLUS_A`/`COLAMD` Schur LU 排序、AFS 持久静态树复用以及严格 `1.0x` GMRES 收敛审计。
- **2.5D GPU ML-bbFMM v2.0 + 宏基函数 MBF（`fmm.py`、`solver_fmm.py`、`mbf.py`、`_fmm_p2p.cpp`）**：跨层 Tucker + 典范半平面 M2L SVD 压缩、`kh_max` 自适应切比雪夫阶数、单槽工作缓冲、柔性块 GMRES 及重复旁路 MOM 宏基函数复用。
- **诚实自适应频扫与物理质检门禁（`afs.py`、`postprocess.py`、`cli.py`）**：高 Q 共轭对称 Loewner/AAA 插值、因果 RHP 极点防护、精确 EM 样本严格只读（`protected_indices`）、全精度 `rec_raw_max`/`sv_raw_max` 遥测，违规即返回退出码 `3`。

---

## 已知适用范围与限制

1. **平面 2.5D 分层衬底**：OpenPEEC 采用 2.5D 多层平面 Sommerfeld 格林函数，面向 DC–200 GHz 平面 CMOS / BiCMOS / SOI 互连与片上无源器件。非平面 3D 介质腔体、键合线/焊球封装与天线远场辐射方向图不在适用范围内——此类问题请配合全 3D FEM 求解器（如 AWS Palace）。
2. **仅限无源结构提取**：仿真前需先将有源器件（MOS/BJT）与高阻多晶硅电阻从版图中扣除并在接口处打端口标签（`openpeec check` 会主动告警并定位未扣单元）。
3. **`--mode fmm` 需要 NVIDIA CUDA GPU**：2.5D ML-bbFMM v2.0 目前依赖 NVIDIA CUDA GPU（`cupy`）；纯 CPU 主机上 `--mode auto` 会无缝调用物理公式完全等价的 OpenMP Dense 与 H-ACA。
4. **仅支持纯文本 `.proc` 工艺栈**：不支持加密或私有二进制工艺文件格式。
5. **无局部地参考的单端端口**：未显式指定局部回流地（`:ref`）的端口采用无穷远回流语义，高频下物理上可能出现 `sv_raw_max > 1.005`；用于电路仿真的无源 S 参数提取请显式指定局部回流地（`-p P1=SIG:GND`）。

---

## 仓库目录结构

```text
OpenPEEC/
├── README.md / README_CN.md           # 中英文双语项目总览、基准展示与快速上手
├── CHANGELOG.md / CHANGELOG_CN.md     # 中英文版本变更日志（v0.7.5, v0.7.3）
├── LICENSE                            # Apache License 2.0
├── pyproject.toml                     # PEP 621 打包配置与 `openpeec` 命令行入口
├── requirements.txt                   # 核心 Python 依赖（及可选 CuPy/Matplotlib）
├── openpeec/                          # OpenPEEC v0.7.5 Python + C++/OpenMP 求解引擎
│   ├── cli.py                         # 统一 CLI、显式单位 --freq 与诚实质检（退出码 3）
│   ├── router.py                      # 统一自动路由 + --accuracy standard|high 双档
│   ├── stackup.py                     # AST 白名单纯文本 .proc 工艺栈解析器
│   ├── precheck.py                    # 1–2 秒版图体检与冗余图形过滤
│   ├── discovery.py                   # 重复 MOM 与 RF-MOM 阵列原型发现
│   ├── mesher.py                      # 自适应 PEEC/MPIE 网格器（宽过孔、边缘趋肤、Case 2B 端口）
│   ├── green.py                       # N 层有耗衬底 Sommerfeld 格林函数
│   ├── mbf.py                         # 3D Galerkin 宏基函数预解器
│   ├── solver_dense.py                # GPU CUDA + CPU OpenMP 稠密求解器 + 远场 FP64
│   ├── solver_haca.py                 # 零稠密 H-ACA + 分层 Schur LU + 严格 GMRES
│   ├── fmm.py & solver_fmm.py         # 2.5D GPU ML-bbFMM v2.0 + M2L SVD 求解器
│   ├── afs.py                         # 高 Q Loewner/AAA AFS（精确样本只读）
│   ├── postprocess.py                 # Touchstone .sNp 读写与全精度诚实质检
│   ├── _xp.py & _kernels.py           # GPU/CPU 数组垫片与 ABI v705 内核加载器
│   └── kernels/                       # 4 个 C++/OpenMP 底层内核（ABI v705）+ build.sh
├── tests/
│   ├── test_p0_regression.py          # 18 项自包含合成几何 P0 回归单测
│   ├── test_p1_regression.py          # 48 项自包含 P1/P2/性能/质检回归单测
│   └── test_review_5findings.py       # 13 项自包含代码审计（A1–A5）回归单测
├── docs/
│   ├── USER_GUIDE.md / USER_GUIDE_CN.md               # 中英文用户指南、质检退出码 3 与排错手册
│   ├── CODE_READING_GUIDE.md / CODE_READING_GUIDE_CN.md # 中英文架构与数学源码导读
│   ├── assets/                                        # 300 DPI 中英文海报与盲测/加速对比图
│   └── benchmarks/
│       └── em_reference_suite_v075/                   # 中英文 8 布局盲测完整报告、JSON 与开源 .proc
├── examples/                                          # 轻量级双器件快速示例（IHP SG13G2，中英文）
└── demos/                                             # 完整 4 基准 IHP SG13G2 可复现套件（中英文）
```

---

## 文档导航

- **[变更日志（`CHANGELOG_CN.md`）](CHANGELOG_CN.md)**（[English](CHANGELOG.md)）— `v0.7.5` 与 `v0.7.3` 完整更新说明。
- **[用户上手指南（`docs/USER_GUIDE_CN.md`）](docs/USER_GUIDE_CN.md)**（[English](docs/USER_GUIDE.md)）— 安装配置、`v0.7.5` 升级点、诚实质检（`sv_raw_max`、`rec_raw_max`、退出码 `3`）、`--accuracy standard|high`、`--equipotential-ports`、参数速查与报错排查。
- **[源码阅读指南（`docs/CODE_READING_GUIDE_CN.md`）](docs/CODE_READING_GUIDE_CN.md)**（[English](docs/CODE_READING_GUIDE.md)）— 完整数据流图、模块行数索引、MNA 方程、自动路由逻辑与回归测试指引。
- **[开源可复现 Demo 套件（`demos/README_CN.md`）](demos/README_CN.md)**（[English](demos/README.md)）— 全部 4 项 IHP SG13G2 基准的配置、硬件口径、诚实质检与一键复现命令。
- **[快速上手示例（`examples/README_CN.md`）](examples/README_CN.md)**（[English](examples/README.md)）— 轻量级 IHP SG13G2 螺旋电感与 MIM 电容体验示例。
- **[8 布局开源硅基盲测报告（`docs/benchmarks/em_reference_suite_v075/README_CN.md`）](docs/benchmarks/em_reference_suite_v075/README_CN.md)**（[English](docs/benchmarks/em_reference_suite_v075/README.md)）— `SPARX160`（80–240 GHz）与 `IHP SG13G2`（0.01–200 GHz）完整盲测报告、AWS Palace 速度/内存/未知数实测对比、消融实验、`v0.7.6` 缺陷路线图、脱敏遥测 JSON 及开源 [`.proc` 工艺栈（`docs/benchmarks/em_reference_suite_v075/stackups/`）](docs/benchmarks/em_reference_suite_v075/stackups/)。

---

## 开源致谢

- **8 布局开源硅基盲测套件**：版图、YAML 工艺栈定义与整理后的开源参考数据集源自 [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite)。
- **SPARX160 160 GHz 亚太赫兹接收机无源器件**：开源版图源自林茨约翰内斯·开普勒大学 [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX)（Apache-2.0 / SHL-2.1）。
- **IHP SG13G2 工艺栈与开源硅基 PDK**：衍生自开源 [`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 130 nm SiGe BiCMOS PDK（Apache-2.0）。
- **IHP SG13G2 VNA 与 3D FEM 参考算例（`demo_01`–`demo_03` 及 B 组）**：衍生自 [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) 中的开源电磁验证工作流（GPL-3.0）。
- **开源 3D FEM 参考求解器**：全部 3D 有限元参考 S 参数由开源 [`awslabs/palace`](https://github.com/awslabs/palace)（Apache-2.0）生成。
- **零 NDA 合规政策**：本仓库包含 **100% 开源代码、工艺栈、版图、单元测试与参考数据**，零私有晶圆厂 PDK 内容、零闭源商业工具数据。

---

## 开源协议与引用

OpenPEEC 基于 **[Apache License 2.0](LICENSE)** 协议开源。

```bibtex
@software{openpeec_2027,
  author       = {Sylvia Gwen},
  title        = {{OpenPEEC v0.7.5}: Unified Full-Wave 2.5D/3D PEEC/MPIE Electromagnetic Solver with Thick-Metal Skin Modeling, Wide-Edge Ports, GPU ML-bbFMM v2.0, and Honest QA},
  year         = {2027},
  version      = {0.7.5},
  url          = {https://github.com/sylviagwen/OpenPEEC},
  license      = {Apache-2.0}
}
```
