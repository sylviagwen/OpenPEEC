[English](USER_GUIDE.md) | **简体中文**

# OpenPEEC v0.7.5 用户上手指南

> **版本**：`OpenPEEC v0.7.5`（采用开源 SemVer `0.7.x` 编号体系，详见 [`CHANGELOG_CN.md`](../CHANGELOG_CN.md)）  
> **开源协议**：`Apache License 2.0`  
> **定位**：面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的全波 2.5D/3D PEEC/MPIE 电磁仿真器（支持标准 GDSII + 纯文本 `.proc` 工艺栈，单器件与全芯片级仿真统一入口，支持 NVIDIA CUDA GPU 加速与多核 CPU OpenMP）

---

## 一、安装与 1 分钟配置

### 1. 环境要求
- **操作系统**：Linux (`x86_64` / `aarch64`)，配备支持 OpenMP 的 C++ 编译器（`g++ >= 4.8.5`，推荐 `g++ >= 8`）
- **Python**：`Python >= 3.8`（核心依赖：`numpy`, `scipy`, `gdstk`）
- **GPU（可选，推荐用于全芯片级与 FMM 求解）**：NVIDIA CUDA GPU + 对应版本 `cupy`（如 `cupy-cuda12x`）；无 GPU 的纯 CPU 服务器或工作站可直接运行 OpenMP Dense 与 H-ACA 求解器，物理公式等价。

### 2. 安装 Python 包与编译 C++/OpenMP 内核

```bash
git clone https://github.com/sylviagwen/OpenPEEC.git
cd OpenPEEC

# 安装 OpenPEEC 及命令行入口 `openpeec`
pip install -e .

# （可选）在 NVIDIA CUDA GPU 机器上安装 CuPy 以启用 GPU 与 FMM v2.0 加速
pip install cupy-cuda12x

# 编译 4 个本地 C++/OpenMP 底层加速内核（导出 ABI v705，自动匹配宿主 glibc / GCC ABI）
bash openpeec/kernels/build.sh
```

### 3. 运行环境体检与 79 项自包含回归测试

```bash
openpeec --version
openpeec doctor
pytest -q tests/
```

看到 `[OK] OpenPEEC 0.7.5 is healthy and ready to use on ...!` 以及 `79 passed`（0 warnings）即说明 Python 依赖、4 个 ABI `v705` C++/OpenMP 内核、GPU/CPU 后端与全部回归自检均已就绪。

---

## 二、v0.7.5 核心升级与诚实质检体系

`v0.7.5` 在保持全部公开 CLI/API 向后兼容的前提下，聚焦物理建模精度、大规模内存与性能优化、5 项代码审计修复及 CLI 频点解析修复（Fixes `#1`）：

1. **`--freq` 显式单位解析修复与超大频点数 OOM 前置拦截（Fixes `#1`）**：
   - 修复 `_parse_single_freq_hz`：`1Hz`、`1000000000Hz`、`1Hz:3Hz:1Hz` 等带显式 `Hz` 单位的频点严格按 Hz 解析，无单位裸数字仍默认 GHz；同时精确支持亚 Hz 端点并拦截可能导致 OOM 的超大频点扫描。
2. **5 项深度代码审计修复 + 79 项自包含回归单测（`tests/`）**：
   - 修正格林函数表对角/同轴 `rho_grid` 范围，杜绝宽面片在原生 Dense/H-ACA 内核中的负自电位系数；
   - 修正 GDS `discovery.py` 的纳米单位缩放、嵌套 `AREF` 变换、非矩形/立柱面积统计、亚 50 nm 图形保留、45° 细长线覆盖及非 D4 旋转/缩放安全回退；
   - 消除 `mesher.py` / `stackup.py` 缓存历史依赖并追踪 `ParsedProcess` 原地修改；
   - 强制执行严格 `1.0x` GMRES 收敛判定、`--no-afs` 禁用旧式 Dense 插值实现全点直算、无频点重叠时拒绝构造虚假 `rms_all`，并将 `gmres_converged` 透传至 AFS 与 Touchstone QA 汇总卡。
3. **物理建模与宽端口边界增强**：
   - 升级厚金属边缘趋肤效应建模、100–200 GHz 复 Sommerfeld 轮廓稳定积分与有耗介质复 `C_inf` 提取；
   - 新增 `--equipotential-ports` 选项支持等电位宽边端口（默认采用均匀电流密度宽边端口）；
   - 重构高 Q 自适应扫频（AFS）并加入因果右半平面极点防护，消除通带假谷；新增 GPU 远场 FP64 累加内核与强制 ABI `v705` 握手校验。
4. **内存与性能优化**：
   - `_haca_core.cpp` 加入 `MADV_NOHUGEPAGE` 防 Linux THP 停顿，采用行分条（row-strip）OpenMP 矩阵向量乘消除每线程整向量分配，根治 CPU/GPU 零拷贝缓冲别名；
   - 分层 Schur LU 排序策略（`MMD_AT_PLUS_A` / `COLAMD`）大幅降低 CPU 峰值内存，并支持 AFS 期间 H-ACA 静态树单次构建复用与 FMM 显存显式回收。
5. **诚实质检汇总卡（QA Summary）与退出码 `3`**：
   - 直接暴露对称化前原始互易偏差 `rec_raw_max` / `rec_raw_abs` 与精确 EM 样本未钳位最大奇异值 `sv_raw_max`；
   - AFS 对精确 EM 样本严格只读保护（绝不静默钳位），`n_clamped` 仅记录有理插值点投影修正数；
   - 如检测到非有限值、AFS/GMRES 未收敛、显式地参考端口 `sv_raw_max > 1.005` 或 `rec_raw_max > 1e-2`，打印 `[QA FAIL]` 并返回退出码 **`3`**。
6. **统一 `--accuracy standard|high` 双档参数**：

| 档位 | CLI 参数 | 适用场景 | 开源 IHP SG13G2 参考表现 |
|---|---|---|---|
| **标准档（默认）** | `--accuracy standard`（可省略） | **日常迭代、参数扫描、批量提取与常规全芯片提取** | 70/70 全通过（`0` 钳位）；覆盖硅片 VNA 实测（`4.55%` S-RMS）与开源 AWS Palace 3D FEM 对标（40 nm MIM 巴伦 `2.22%` S-RMS、D-Band `0.175 dB` max `\|ΔS21\|`） |
| **高精档（签核）** | `--accuracy high` | **流片签核（Tapeout Signoff）、毫米波/D-Band 巴伦、厚金属高 Q 电感精细验证** | 进一步加密网格、波长上限面板与趋肤分层并收紧 H-ACA/FMM/GMRES 容差，耗时约为标准档 `1.5×–2.5×` |

---

## 三、三步走实战示例（内置开源 IHP SG13G2 示例）

查看内置 Apache-2.0 IHP SG13G2 示例路径与一键命令：

```bash
openpeec examples
```

### Step 1：版图快速体检（1–2 秒，建议每次求解前先跑）

```bash
openpeec check examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc
```

`openpeec check` 会在 1–2 秒内自动检查：
- 金属层 / 过孔层与 `.proc` 是否匹配、原始过孔数；
- 端口标签位置及是否存在**浮空 / 未打过孔端口**（如顶层焊盘缺少向下连接的过孔）；
- 是否残留**未扣干净的有源器件（MOS/BJT）或多晶硅电阻**；
- 是否包含 Dummy Fill / Seal Ring / 旁路 MOM 阵列；
- 预估自由度、推荐引擎与内存/耗时。

### Step 2：预检建网与规模摸底（`--dry-run`，不启动求解）

```bash
openpeec run examples/inductor_50g.gds --proc examples/ihp_sg13g2.proc --dry-run
```

会输出精确的**端口映射表**、精确网格自由度（Nodes / Filaments / Panels / MNA DOF）、Post-Mesh 拓扑门禁（`air_bridges=0 / broken_bridges=0 / open_ports=0`）以及选定引擎与预估耗时。

### Step 3：正式全波扫频求解（自动 AFS 加速 + 诚实质检卡 + 输出 `.sNp`）

```bash
# 示例 1：50 GHz 螺旋电感 1–50 GHz 日常迭代（默认 --accuracy standard）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p

# 示例 2：流片签核高精档（--accuracy high）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p

# 示例 3：带显式多地参考端口的模块（标准 -p 语法）
openpeec run my_rf_block.gds \
  --proc /path/to/your_stackup.proc \
  --top my_top_cell \
  -p P1=RFIN:RFIN_GN,RFIN_GS \
  -p P2=RFOUT:RFOUT_GN,RFOUT_GS \
  --accuracy high \
  --freq 0:90:1 \
  --out ./my_rf_block.s2p
```

求解结束后会自动输出**诚实质检汇总卡（QA Summary）**：端口顺序、输出 `.sNp` 路径、频点数（含 AFS 精确点数、`converged`、`n_clamped`）、精度档位、原始无源性 `sv_raw_max`、对称化前原始互易性 `rec_raw_max`、峰值 RAM/VRAM 与总耗时。全部通过返回退出码 `0`，质检违规返回退出码 `3`。

---

## 四、常用命令行参数速查表

| 需求 | OpenPEEC 参数 | 说明 |
|---|---|---|
| 指定顶层 Cell | `--top CELL_NAME` | 指定顶层单元名（省略时若唯一顶层自动识别） |
| 工艺文件 | `--proc xxx.proc` | 纯文本 `.proc` 工艺栈（可附加 `--definitions-file`） |
| 频率区间 | `--freq 0:90:1` | `起始:终止:步进`（裸数字默认 GHz；支持显式 `Hz`/`kHz`/`MHz`/`GHz`/`THz` 单位，如 `1Hz:3Hz:1Hz`） |
| 离散频点列表 | `--freq 1Hz,500MHz,10GHz` | 逗号分隔频点（支持显式 `Hz`/`kHz`/`MHz`/`GHz`/`THz` 单位，裸数字默认 GHz） |
| 线性均匀频点 | `--fmin 0 --fmax 90 --nfreq 91` | 等价 `0:90:1` |
| 显式端口映射 | `-p P1=IN:GND -p P2=OUT:GND` | 标准信号/地参考映射语法，支持多地引脚 `P1=IN:GN,GS` |
| 等电位宽端口 | `--equipotential-ports` | 宽边端口采用等电位边界条件（默认采用均匀电流密度宽边端口） |
| 输出 Touchstone | `-o out.s2p` / `--out out.s2p` | 输出标准 Touchstone `.sNp` 文件（可选 `--ref-snp` 与外部参考对标） |
| 端口阻抗 | `--z0 50` | 默认 `50` Ohm（支持自定义参考阻抗，含回退路径透传） |
| 精度档位 | `--accuracy standard\|high` | 默认 `standard`（日常迭代）；`high` 用于流片签核与高频耦合精细提取 |
| 求解引擎 | `--mode auto\|dense\|haca\|fmm` | 默认 `auto` 自动切换；`fmm` 需要 NVIDIA CUDA GPU |
| 计算设备 | `--device auto\|gpu\|cpu` | 默认 `auto`（有足够空闲显存自动用 GPU，否则平滑切 CPU） |
| 线程数 | `--threads 8` | 默认内建礼貌限核保护（`<=32` 核主机默认 `4`，`>=64` 核默认 `8`） |
| 关闭自动 AFS | `--no-afs` | 完全关闭 AFS 与插值，对每个请求频点执行直接全波求解 |
| 强制开启 AFS | `--afs` | 当频点数 `> 6` 时强制启用 AFS |
| 跳过预检阻断 | `--skip-check` | 强制忽略 `precheck` 阻断告警继续仿真 |
| 仅建网体检 | `--dry-run` | 只跑体检 + 建网 + 拓扑检查，不启动求解 |

---

## 五、端口标注规范与常见报错排查

### 端口标注规范
1. **自动识别规则**（省略 `-p` 时）：
   - 若版图标签成对命名为 `P1_S` / `P1_G`、`P2_S` / `P2_G`（或 `*_SIG` / `*_GND`），OpenPEEC 会**自动配对**为 `P1=P1_S:P1_G`、`P2=P2_S:P2_G`；
   - 其他命名会按自然排序识别为参考全局地的单端端口；
   - **建议**：射频/毫米波结构尽量使用 `-p P1=SIG:GND` 显式指定本地回流地参考，并在求解前核对打印出的**端口映射表**。
2. **端口标签放置**：标签原点必须落在对应金属图形内部或边缘上（且图层号匹配 `.proc` 金属层或标准 pin 层）；宽边界端口（`> 16 µm`）自动启用分布激励（默认均匀电流密度，或使用 `--equipotential-ports` 切换等电位）；同名多焊盘（如多个 `GND`）自动并联接入。

### 常见报错与快速修复

| 现象 / 报错关键词 | 原因 | 解决方法 |
|---|---|---|
| `[QA FAIL]` 且退出码为 `3` | 求解结果触发诚实物理质检告警（`sv_raw_max > 1.005`、`rec_raw_max > 1e-2`、AFS/GMRES 未收敛或出现 NaN/Inf） | 检查端口地参考是否漏接、是否存在浮空金属或极端网格畸变；可尝试 `--accuracy high` 或 `--no-afs` 排查 |
| `FLOATING / 浮空端口 (vias=0)` | 端口打在顶层焊盘金属上，但导出 GDS 缺少向下连接过孔 | 将端口标签下移到下层已连通金属，或在版图中补齐连接过孔 |
| `Unstripped active transistor cells` | 仿真版图未扣掉 MOS/BJT 有源器件 | 在版图编辑器中先将有源器件/多晶硅电阻移除并在接口处打端口标签；如确需忽略可加 `--skip-check` |
| `GDS 中未匹配到任何 .proc 金属层` | GDS 图层号/Datatype 与 `.proc` 不一致，或选错工艺文件 | 核对导出 Layer Map 和 `--proc` 文件；查看 `openpeec check` 打印的未映射层号 |
| `FMM v2.0 引擎当前需要 NVIDIA CUDA GPU` | 在纯 CPU 主机上显式传了 `--mode fmm` | 去掉 `--mode fmm` 改用默认 `--mode auto`（或 `--mode haca`），或在 CUDA GPU 节点运行 |
| `Failed to load OpenPEEC C++ kernel` / `ABI version mismatch` | 尚未编译或本地共享库与 ABI `v705` 不匹配 | 在仓库根目录重新运行 `bash openpeec/kernels/build.sh` |
| `存在 N 个候选顶层 Cell` | GDS 中包含多个顶级单元 | 添加 `--top <目标Cell名>` 指定 |
| 需要查看完整报错堆栈 | 默认隐藏冗长 Python Traceback | 在命令末尾加上 `--debug` 重新运行 |

---

## 六、硬件选用建议与内建资源保护

| 场景类型 | 推荐硬件 | 推荐模式 | 说明 |
|---|---|---|---|
| **单电感、变压器、Balun、MIM/MOM 电容、常规无源网络** | 多核 CPU 工作站 / 服务器，或任意 NVIDIA GPU | `--mode auto`（默认） | 纯 4 核 CPU 即可在 ~20 秒级完成 6.2 nH 硅片螺旋电感 28 点全波扫频 |
| **超大规模版图、多端口射频前端、高密度旁路电容阵列、`--accuracy high` 大网格** | NVIDIA CUDA GPU（推荐 `>= 12 GB` VRAM） | `--mode auto` 或 `--mode fmm` | 启用 GPU 2.5D ML-bbFMM v2.0 + 宏基函数（MBF）+ AFS |
| **共享服务器批量扫参** | 多核共享节点 | `--threads 4` ~ `8` | 避免与同机其他任务争抢内存带宽 |

> **内建防呆保护**：OpenPEEC 启动时会自动锁定 `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`（防止 OpenMP + BLAS 嵌套线程爆炸），并在根分区 `/` 使用率 `>= 92%` 时自动将临时文件与 CUDA 编译缓存改道至内存盘 tmpfs（`/dev/shm`，退出自动清理），保护系统盘安全。

---

## 七、已知限制（诚实告知）

1. **有源器件与高阻多晶硅电阻需手动扣除**：与同类无源 EM 提取器一致，仿真前需先在版图中扣掉 MOS/BJT/高阻 Poly 电阻并在切割处打端口标签（`openpeec check` 会主动定位未扣单元坐标）。
2. **`--mode fmm`（ML-bbFMM v2.0）目前需要 NVIDIA CUDA GPU**：在纯 CPU 节点上，默认 `--mode auto` 会自动使用 OpenMP Dense / H-ACA，物理公式完全等价。
3. **非平面 3D 介质 / 封装键合线 / 远场天线辐射**：OpenPEEC 基于 2.5D 多层平面 Sommerfeld 格林函数，适用常规平面 CMOS / BiCMOS / SOI 工艺 DC–200 GHz 互连与无源结构（在开源 IHP SG13G2 70/70 基准与 8 布局盲测套件中覆盖 `0.01–240 GHz`）；若涉及非平面 3D 介质腔体、焊球封装或天线远场方向图，建议配合全 3D FEM 求解器（如 AWS Palace）。
4. **工艺 `.proc` 仅支持纯文本格式**：不支持加密二进制工艺文件。

---

## 八、问题反馈与贡献

欢迎在 GitHub [Issues](https://github.com/sylviagwen/OpenPEEC/issues) 提交 Bug 报告、精度对比案例或 Pull Request。提交 Issue 时建议附上以下信息（请勿上传任何受商业 NDA 保护的版图或 `.proc` 文件）：

```text
1. 命令与参数：例如 openpeec run demo.gds --proc ihp_sg13g2.proc --accuracy standard --freq 1:50:1 -o out.s2p
2. 现象描述：报错信息 / 质检汇总卡（sv_raw_max / rec_raw_max）/ 精度差异（如 L 或 Q 偏差 X%，频段 XX–XX GHz）
3. 环境自检输出：粘贴 `openpeec --version`、`openpeec doctor` 和 `openpeec check ...` 输出
4. 最小开源复现：可公开的 GDS / .proc / 参考 .sNp（如基于 IHP SG13G2）
5. 如遇程序异常退出：附加 `--debug` 重跑并附上最后 30 行日志
```
