# OpenPEEC v7.2.0 用户上手指南 / User Guide

> **版本**：`OpenPEEC v7.2.0`  
> **开源协议**：`Apache License 2.0`  
> **定位**：面向 RF / 毫米波 / 亚太赫兹 / 模拟 IC 的全波 2.5D/3D PEEC/MPIE 电磁仿真器（支持标准 GDSII + 纯文本 EMX `.proc` 工艺栈，单器件与全芯片级仿真统一入口，支持 NVIDIA CUDA GPU 加速与多核 CPU OpenMP）

---

## 一、安装与 1 分钟配置

### 1. 环境要求
- **操作系统**：Linux (`x86_64` / `aarch64`)，配备支持 OpenMP 的 C++ 编译器（`g++ >= 4.8.5`，推荐 `g++ >= 8`）
- **Python**：`Python >= 3.8`（核心依赖：`numpy`, `scipy`, `gdstk`）
- **GPU（可选，推荐用于全芯片级与 FMM 求解）**：NVIDIA CUDA GPU + 对应版本 `cupy`（如 `cupy-cuda12x`）；无 GPU 的纯 CPU 服务器或工作站可直接运行 OpenMP Dense 与 H-ACA 求解器，精度一致。

### 2. 安装 Python 包与编译 C++/OpenMP 内核

```bash
git clone https://github.com/sylviagwen/OpenPEEC.git
cd OpenPEEC

# 安装 OpenPEEC 及命令行入口 `openpeec`
pip install -e .

# （可选）在 NVIDIA CUDA GPU 机器上安装 CuPy 以启用 GPU 与 FMM v2.0 加速
pip install cupy-cuda12x

# 编译 4 个本地 C++/OpenMP 底层加速内核（自动匹配宿主 glibc / GCC ABI）
bash openpeec/kernels/build.sh
```

### 3. 运行 2 秒环境体检

```bash
openpeec version
openpeec doctor
```

看到 `[OK] OpenPEEC 7.2.0 is healthy and ready to use on ...!` 即说明 Python 依赖、4 个 C++/OpenMP 内核、GPU/CPU 后端与内置 2 端口微带线全波物理自检全部通过。

---

## 二、v7.2.0 核心精度升级与 `--accuracy standard|high` 双档指南

`v7.2.0` 在保持全部 CLI/API 向后兼容的前提下，引入了四项面向全波精度的底层升级：

1. **分布式面积加权宽过孔模型**：宽过孔阵列/过孔条（跨度 `> 2.2 µm` 或面积 `> 4 µm²`）不再坍缩为单点等势节点，自动在上下金属层注入匹配子网格与正交微抽头，保持精确直流电导与三维磁场耦合；
2. **严格内接共形斜边（45° / 任意角）**：自动提取复杂多边形中的平行斜带并进行共形剖分，消除八角/斜角螺旋电感与巴伦的阶梯锯齿误差；
3. **$\delta(f_{\max})$ 几何非均匀 2D 趋肤 + Kramers-Kronig 因果复趋肤阻抗**：按最高频点趋肤深度动态非均匀分层，并在 Dense（CUDA/OpenMP）、H-ACA 与 FMM 全部引擎中统一注入复趋肤内感抗 $X_{\text{eff}}(\omega)$ 与交流电阻 $R_{\text{eff}}(\omega)$；
4. **统一 `--accuracy standard|high` 双档参数**：

| 档位 | CLI 参数 | 适用场景 | 开源 IHP SG13G2 参考表现 |
|---|---|---|---|
| **标准档（默认）** | `--accuracy standard`（可省略） | **日常迭代、参数扫描、批量提取与常规全芯片提取** | 紧凑自由度下全量开启 v7.2 普适物理修复；70/70 全通过，Tier A 平均 S-RMS `1.23% → 0.99%`（`A01` 硅片电感 `0.98% → 0.33%`、`A14` 50 Ω GSG `1.59% → 0.69%`） |
| **高精档（签核）** | `--accuracy high` | **流片签核（Tapeout Signoff）、毫米波/D-Band 巴伦、厚金属高 Q 电感精细验证** | 进一步加密网格与趋肤分层，压低超宽带/高频耦合误差（`A03` 140–170 GHz D-Band 巴伦 `2.15% → 1.33%`、`A12` 八角电感 `1.08% → 0.27%`），耗时约为标准档 `1.5×–2.5×` |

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

### Step 3：正式全波扫频求解（自动 AFS 加速 + 输出标准 `.sNp`）

```bash
# 示例 1：50 GHz 螺旋电感 1–50 GHz 日常迭代（默认 --accuracy standard）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --freq 1:50:1 \
  --out ./inductor_50g_std.s2p \
  --emx-ref examples/inductor_50g_emx_ref.s2p

# 示例 2：流片签核高精档（--accuracy high）
openpeec run examples/inductor_50g.gds \
  --proc examples/ihp_sg13g2.proc \
  --accuracy high \
  --freq 1:50:1 \
  --out ./inductor_50g_high.s2p \
  --emx-ref examples/inductor_50g_emx_ref.s2p

# 示例 3：带显式多地参考端口的模块（兼容 EMX -p 语法）
openpeec run my_rf_block.gds \
  --proc /path/to/your_stackup.proc \
  --top my_top_cell \
  -p P1=RFIN:RFIN_GN,RFIN_GS \
  -p P2=RFOUT:RFOUT_GN,RFOUT_GS \
  --accuracy high \
  --freq 0:90:1 \
  --out ./my_rf_block.s2p
```

求解结束后会自动输出**质检汇总卡（QA Summary）**：端口顺序、输出 `.sNp` 路径、频点数、精度档位、无源性 `sv_max`（`<= 1.0` PASS）、互易性 `rec_max`、峰值 RAM/VRAM 与总耗时。

---

## 四、常用参数与 EMX 对照速查表

| 需求 | OpenPEEC 参数 | EMX 等价概念 / 说明 |
|---|---|---|
| 指定顶层 Cell | `--top CELL_NAME` | EMX 第二个位置参数（省略时若唯一顶层自动识别） |
| 工艺文件 | `--proc xxx.proc` | EMX `.proc` 纯文本工艺栈（可附加 `--definitions-file`） |
| 频率区间（GHz） | `--freq 0:90:1` | `起始:终止:步进`（默认单位 GHz） |
| 离散频点列表 | `--freq 0.1,1,10,50,90` | 逗号分隔频点（支持 `K`/`M`/`G`/`T` 单位，如 `500M,1G,20G`） |
| 线性均匀频点 | `--fmin 0 --fmax 90 --nfreq 91` | 等价 `0:90:1` |
| 显式端口映射 | `-p P1=IN:GND -p P2=OUT:GND` | 完全兼容 EMX `-p` 语法，支持多地引脚 `P1=IN:GN,GS` |
| 输出 Touchstone | `-o out.s2p` / `--out out.s2p` | 等价 EMX `-s out.s2p` |
| 端口阻抗 | `--z0 50` | 默认 `50` Ohm |
| 精度档位（v7.2 新增） | `--accuracy standard\|high` | 默认 `standard`（日常迭代）；`high` 用于流片签核与高频耦合精细提取 |
| 求解引擎 | `--mode auto\|dense\|haca\|fmm` | 默认 `auto` 自动切换；`fmm` 需要 NVIDIA CUDA GPU |
| 计算设备 | `--device auto\|gpu\|cpu` | 默认 `auto`（有足够空闲显存自动用 GPU，否则平滑切 CPU） |
| 线程数 | `--threads 8` | 默认内建礼貌限核保护（`<=32` 核主机默认 `4`，`>=64` 核默认 `8`） |
| 关闭自动 AFS | `--no-afs` | 频点数 `>= 25` 时默认自动开启严格无源 AFS；加 `--no-afs` 逐点求解 |
| 强制开启 AFS | `--afs` | 当频点数 `> 6` 时强制启用严格无源 AFS |
| 跳过预检阻断 | `--skip-check` | 强制忽略 `precheck` 阻断告警继续仿真 |
| 仅建网体检 | `--dry-run` | 只跑体检 + 建网 + 拓扑检查，不启动求解 |

---

## 五、端口标注规范与常见报错排查

### 端口标注规范
1. **自动识别规则**（省略 `-p` 时）：
   - 若版图标签成对命名为 `P1_S` / `P1_G`、`P2_S` / `P2_G`（或 `*_SIG` / `*_GND`），OpenPEEC 会**自动配对**为 `P1=P1_S:P1_G`、`P2=P2_S:P2_G`；
   - 其他命名会按自然排序识别为参考全局地的单端端口；
   - **建议**：射频/毫米波结构尽量使用 `-p P1=SIG:GND` 显式指定本地回流地参考，并在求解前核对打印出的**端口映射表**。
2. **端口标签放置**：标签原点必须落在对应金属图形内部或边缘上（且图层号匹配 `.proc` 金属层或标准 pin 层）。

### 常见报错与快速修复

| 现象 / 报错关键词 | 原因 | 解决方法 |
|---|---|---|
| `FLOATING / 浮空端口 (vias=0)` | 端口打在顶层焊盘金属上，但导出 GDS 缺少向下连接过孔 | 将端口标签下移到下层已连通金属，或在版图中补齐连接过孔 |
| `Unstripped active transistor cells` | 仿真版图未扣掉 MOS/BJT 有源器件 | 在版图编辑器中先将有源器件/多晶硅电阻移除并在接口处打端口标签；如确需忽略可加 `--skip-check` |
| `GDS 中未匹配到任何 .proc 金属层` | GDS 图层号/Datatype 与 `.proc` 不一致，或选错工艺文件 | 核对导出 Layer Map 和 `--proc` 文件；查看 `openpeec check` 打印的未映射层号 |
| `FMM v2.0 引擎当前需要 NVIDIA CUDA GPU` | 在纯 CPU 主机上显式传了 `--mode fmm` | 去掉 `--mode fmm` 改用默认 `--mode auto`（或 `--mode haca`），或在 CUDA GPU 节点运行 |
| `Failed to load OpenPEEC C++ kernel` | 尚未编译当前平台的 C++/OpenMP 动态库 | 在仓库根目录运行 `bash openpeec/kernels/build.sh` |
| `存在 N 个候选顶层 Cell` | GDS 中包含多个顶级单元 | 添加 `--top <目标Cell名>` 指定 |
| 需要查看完整报错堆栈 | 默认隐藏冗长 Python Traceback | 在命令末尾加上 `--debug` 重新运行 |

---

## 六、硬件选用建议与内建资源保护

| 场景类型 | 推荐硬件 | 推荐模式 | 说明 |
|---|---|---|---|
| **单电感、变压器、Balun、MIM/MOM 电容、常规无源网络** | 多核 CPU 工作站 / 服务器，或任意 NVIDIA GPU | `--mode auto`（默认） | 纯 4 核 CPU 即可在 20 秒级完成 6.2 nH 硅片螺旋电感 28 点全波扫频 |
| **超大规模版图、多端口射频前端、高密度旁路电容阵列、`--accuracy high` 大网格** | NVIDIA CUDA GPU（推荐 `>= 12 GB` VRAM） | `--mode auto` 或 `--mode fmm` | 启用 GPU 2.5D ML-bbFMM v2.0 + 宏基函数（MBF）+ 严格无源 AFS |
| **共享服务器批量扫参** | 多核共享节点 | `--threads 4` ~ `8` | 避免与同机其他任务争抢内存带宽 |

> **内建防呆保护**：OpenPEEC 启动时会自动锁定 `OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`（防止 OpenMP + BLAS 嵌套线程爆炸），并在根分区 `/` 使用率 `>= 92%` 时自动将临时文件与 CUDA 编译缓存改道至 `/dev/shm`（退出自动清理），保护系统盘安全。

---

## 七、已知限制（诚实告知）

1. **有源器件与高阻多晶硅电阻需手动扣除**：与同类无源 EM 提取器一致，仿真前需先在版图中扣掉 MOS/BJT/高阻 Poly 电阻并在切割处打端口标签（`openpeec check` 会主动定位未扣单元坐标）。
2. **`--mode fmm`（ML-bbFMM v2.0）目前需要 NVIDIA CUDA GPU**：在纯 CPU 节点上，默认 `--mode auto` 会自动使用 OpenMP Dense / H-ACA，物理公式完全等价。
3. **非平面 3D 介质 / 封装键合线 / 远场天线辐射**：OpenPEEC 基于 2.5D 多层平面 Sommerfeld 格林函数，适用常规平面 CMOS / BiCMOS / SOI 工艺 DC–200 GHz 互连与无源结构（在开源 IHP SG13G2 70/70 基准与实测套件中覆盖 `0.3–200 GHz`）；若涉及非平面 3D 介质腔体、焊球封装或天线远场方向图，建议配合全 3D FEM 求解器（如 AWS Palace）。
4. **工艺 `.proc` 仅支持纯文本 EMX 格式**：不支持加密二进制工艺文件。

---

## 八、问题反馈与贡献

欢迎在 GitHub [Issues](https://github.com/sylviagwen/OpenPEEC/issues) 提交 Bug 报告、精度对比案例或 Pull Request。提交 Issue 时建议附上以下信息（请勿上传任何受商业 NDA 保护的版图或 `.proc` 文件）：

```text
1. 命令与参数：例如 openpeec run demo.gds --proc ihp_sg13g2.proc --accuracy standard --freq 1:50:1 -o out.s2p
2. 现象描述：报错信息 / 精度差异（如 L 或 Q 偏差 X%，频段 XX–XX GHz）
3. 环境自检输出：粘贴 `openpeec version`、`openpeec doctor` 和 `openpeec check ...` 输出
4. 最小开源复现：可公开的 GDS / .proc / 参考 .sNp（如基于 IHP SG13G2）
5. 如遇程序异常退出：附加 `--debug` 重跑并附上最后 30 行日志
```
