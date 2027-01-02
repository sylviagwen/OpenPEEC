[English](README.md) | **简体中文**

# OpenPEEC v0.7.5 开源硅基片上无源器件盲测报告
## 8 颗零 NDA 射频 / 亚太赫兹片上版图（`SPARX160` 80–240 GHz + `IHP SG13G2`）

> [!IMPORTANT]
> **100% 开源与零 NDA 合规声明**：本基准评测涉及的全部版图、工艺栈定义与参考 S 参数数据集均独家源自公开开源仓库 [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite)（上游来源：林茨约翰内斯·开普勒大学 [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) Apache-2.0 / SHL-2.1、[`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) Apache-2.0 及 [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) GPL-3.0）。所有参考对标严格采用**真实流片晶圆 VNA 实测数据**与**开源 [`awslabs/palace`](https://github.com/awslabs/palace) 3D FEM**（Apache-2.0，以及公开的 openEMS 数据）。全流程未使用任何受商业 NDA 约束的私有工艺文件或闭源商业 EDA 数据。

---

## 1. 核心结论与求解器版本口径

我们使用未做任何魔改的 **OpenPEEC v0.7.5** 命令行入口（`python3 -m openpeec.cli run` / `openpeec run`，原生 C++/OpenMP 内核 ABI `v705`），对 [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) 中的全部 **8 颗开源硅基片上无源版图** 进行了诚实的端到端盲测验证：

- **A 组 — SPARX160 亚太赫兹接收机套件（80–240 GHz，IHP SG13G2 后端金属栈）**：`sparx160_core`（7 端口六端口接收机核心，135.8k 未知数）、`sparx160_blc`（4 端口 90° 分支线耦合器）、`sparx160_bpf`（2 端口发夹型耦合线带通滤波器）以及 `sparx160_wpd`（3 端口威尔金森功分器）。
- **B 组 — IHP SG13G2 130 nm 开源 SiGe BiCMOS 套件（0.01–200 GHz）**：`ihp_sg13g2_l2n0`（2 nH 八边形螺旋电感）、`ihp_sg13g2_l6n2`（6.2 nH 四匝八边形螺旋电感）、`ihp_sg13g2_line880`（880 µm TopMetal2/Metal1 微带线）以及 `ihp_sg13g2_transformer`（5 端口中心抽头 30 GHz 变压器）。

### 核心亮点汇总

1. **亚太赫兹频段（80–240 GHz）精度与无源性**：
   - `sparx160_blc`：80–240 GHz 全频段对比 AWS Palace 3D FEM 达 **`2.38%` 复 S 参数均方根误差（S-RMS）**（相位误差中位数 `1.47°`，160 GHz 正交相位 `87.8° vs. 86.6°`），8 线程 CPU 仅耗时 **`98.4 s`**、峰值内存 **`0.82 GB`**。
   - `sparx160_bpf`：全频段 **`4.74%` S-RMS**、幅值 RMSE **`0.38 dB`**（> −40 dB），**中心频率（`158.4 GHz`）与 3 dB 带宽（`20.8 GHz`，`150.4–171.2 GHz`）与 Palace 3D FEM 完全精确一致**。
   - `sparx160_core`（135,751 MNA 未知数，7 端口，单卡 NVIDIA RTX 4090）：原始盲测诚实暴露了 `v0.7.5` 的一项地平面长边端口过抓缺陷（`V076-BUG-01`，原始 S-RMS **`8.34%`**）。仅将 `P2_G` 标签向内移 `3.0 µm` 隔离该缺陷后，Port-2 `S22` RMS 骤降 **`10.4×`**（`33.62% -> 3.22%`），全 7×7 80–240 GHz S-RMS 近乎腰斩至 **`4.24%`**（145–175 GHz 通带内 **`3.59%`**，4 路 RF 检波峰值全部精确对齐 `158.4 GHz`，正交检波相位偏差 `-2.9°` 至 `-4.7°`，耗时 **`715.9 s` / `3.61 GB` 显存**）。
   - `sparx160_wpd`：8 线程 CPU 仅 **`13.4 s` / `0.17 GB` 内存**，原始 S-RMS **`7.73%`**（相位误差中位数 `2.49°`）。经 Z 矩阵与功率守恒分解证实：差异源自**上游 Palace 端口定义瑕疵**（`published/palace.s3p` 在 80–240 GHz 全频段存在 25.2%–27.2% 的与频率无关异常功耗，因其 7.2 µm 宽的 P2/P3 垂直集总端口片在 2.51 µm 宽 TopMetal2 支臂外悬空 65%，在 P2/P3 注入了 `+13.35 Ω` 寄生端口电阻，而 `Re(Z11)` 与 OpenPEEC 吻合至 `0.01 Ω`）。
2. **IHP SG13G2 硅片实测拟合与经核实的 AWS Palace 速度 / 内存优势**：
   - `ihp_sg13g2_line880`（0.5–110 GHz）：裸底面（bare-floor）平面栈下对比 AWS Palace 3D FEM 达 **`2.30%` S-RMS**、对比晶圆实测 VNA 达 **`3.10%` S-RMS**；8 线程 CPU 耗时 **`49.1 s`（AFS）/ `73.4 s`（直算）**、峰值内存 **`0.52–0.57 GB`**、`20,974` 未知数 —— 较上游收敛基准 AWS Palace v0.19.0 Order-3（16 核 Ryzen 9 5950X：`6,163.3 s`、`17.0 GB`、`1,718,208` 未知数）**壁钟快 `123×`（核时省 `~246×`）、省 `33×` 内存、少 `82×` 未知数**（较 Order-2 也快 **`28.7×`**）。
   - `ihp_sg13g2_l6n2`（6.2 nH 四匝螺旋电感）：8 线程 CPU 在更宽的 `0.1–50 GHz` 频段仅耗时 **`111 s`**、内存 **`1.18 GB`**、`32,461` 未知数 —— 较上游 16 核 AWS Palace v0.18 仅扫 `0–14 GHz` 的实测（`461–2,085 s`、`16.48–39.82 GB`、`1.16M–2.88M` 未知数）**快 `4.1×–18.6×`、省 `14×–34×` 内存、少 `36×–89×` 未知数**。
   - `ihp_sg13g2_transformer`（0.01–200 GHz，5 端口）：全 5×5 S 矩阵对比 Palace 3D FEM 达 **`1.22%`（0.01–60 GHz）**、**`1.52%`（0.01–110 GHz）**、**`2.65%`（0.01–200 GHz）**（`k = 0.7018 vs. 0.7079`，`Lp = 742.4 vs. 749.1 pH`），耗时 **`69.6 s` / `0.65 GB` / `13,596` 未知数**。我们的 10 MHz 直流欧姆定律审计（`Rp = 5.33 Ω`、`Rs = 3.87 Ω` 精准吻合解析值 `5.04–5.30 Ω` / `3.72–3.87 Ω`）与上游 Volker Mühlhaus 的 1.45M-DOF 体趋肤 `'solve_inside_skin'` 金标研究（Palace 0.20.0：`Qp = 9.53, Qs = 9.21`，`300 s`；3 轮 AMR `31 min / 21.3 GB`）双向印证：OpenPEEC 仅用 **`107×` 更少未知数、`4.3×` 更少壁钟（核时省 `8.6×`）及 `~10×–33×` 更少内存**，便直接命中体趋肤真实 Q 金标至 **`0.5%`（`Qp = 9.48 vs. 9.53`）** 与 **`1.6%`（`Qs = 9.36 vs. 9.21`）**。
   - `ihp_sg13g2_l2n0` 与 `ihp_sg13g2_l6n2`（对比真实硅片 VNA）：OpenPEEC 平面化（`SiO2 = 15.73 µm`）与裸底面（`SiO2 = 12.73 µm`）双栈干净夹逼 3D 共形 TopMetal2 钝化层的真实自谐振频率（`l2n0` SRF：`23.72 < VNA 25.57 < 25.79 GHz`，裸底面 `Sdd11-RMS = 2.48%`、`Q_pk = 23.55 vs. 23.52`；`l6n2` SRF：`10.20 < VNA 11.07 < 11.35 GHz`，裸底面 `0.1–15 GHz S-RMS = 1.85%`、`L@1G = 5.033 vs. 5.009 nH`）。
3. **零遮掩暴露并定位 2 项 `v0.7.6` 待修缺陷**：本次盲测如实捕获并定位了 2 项 `v0.7.5` 真实缺陷：`V076-BUG-01`（`openpeec/mesher.py` 在 `sparx160_core` 未共享长地边上过抓 45 节点）与 `V076-BUG-02`（`ihp_sg13g2_line880` 极低损微带线 419 点非均匀网格上，AFS 有理插值 `1.3e-6` 舍入微过冲触发 `exit=3` 质检误报及 `B6` 极值扫描停滞）。

---

## 2. 全 8 颗版图盲测总成绩单

### 表 2.1 — 网格规模、收敛性、原始无源/互易性与计算资源占用

8 颗版图全部通过 `--dry-run` 拓扑门禁（**`air_bridges = 0`**、**`broken_bridges = 0`**、**`open_ports = 0`**）并全部满足严格 GMRES 收敛（**`gmres_converged = True`**，`max_res <= 9.99e-7`）。CPU 算例运行于 **AMD EPYC（每作业 8 线程 OpenMP，`OPENBLAS_NUM_THREADS=1`）**；135.8k 未知数的 `sparx160_core` 运行于单卡 **NVIDIA RTX 4090（24 GB 显存，4 线程 CPU）**。

| # | 版图 | 端口数 | 频段 (GHz) | 节点 | 电流丝 | 电荷面片 | MNA 未知数 | 引擎 / 设备 | AFS（采样 / 收敛） | `gmres_max_res` | `sv_raw_max` | `rec_raw_max` | `n_clamped` | 耗时 (s) | 峰值 RAM / VRAM |
|---|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `sparx160_core`（原始） | 7 | 80–240 | 33,168 | 77,493 | 25,090 | 135,751 | H-ACA / RTX 4090 | 开（33 / True） | `9.73e-7` | `0.979187` | `1.31e-7` | 0 | 804.4 | 8.07 GB / 3.57 GB |
| 1b | `sparx160_core`（`P2_G` 局部） | 7 | 80–240 | 33,168 | 77,493 | 25,090 | 135,751 | H-ACA / RTX 4090 | 开（30 / True） | `9.79e-7` | `0.979183` | `9.42e-8` | 0 | 715.9 | 8.21 GB / 3.61 GB |
| 2 | `sparx160_blc` | 4 | 80–240 | 5,896 | 14,380 | 4,724 | 25,000 | H-ACA / CPU 8T | 开（9 / True） | `9.78e-7` | `0.995129` | `9.54e-8` | 0 | 98.4 | 0.82 GB / — |
| 3 | `sparx160_bpf` | 2 | 80–240 | 13,206 | 27,734 | 10,992 | 51,932 | H-ACA / CPU 8T | 开（17 / True） | `9.18e-7` | `0.979285` | `1.40e-7` | 0 | 400.8 | 2.20 GB / — |
| 4 | `sparx160_wpd` | 3 | 80–240 | 1,666 | 3,374 | 1,508 | 6,548 | H-ACA / CPU 8T | 开（9 / True） | `8.86e-7` | `0.997474` | `2.84e-8` | 0 | 13.4 | 0.17 GB / — |
| 5 | `ihp_sg13g2_l2n0`（1 口差分） | 1（差分） | 0.1–50 | 3,543 | 8,819 | 4,016 | 16,378 | H-ACA / CPU 8T | 开（9 / True） | `9.99e-7` | `0.983459` | `0.00e+0` | 0 | 14.6 | 0.42 GB / — |
| 5b | `ihp_sg13g2_l2n0`（裸底面） | 1（差分） | 0.1–50 | 3,543 | 8,819 | 4,016 | 16,378 | H-ACA / CPU 8T | 开（8 / True） | `9.73e-7` | `0.984568` | `0.00e+0` | 0 | 11.5 | 0.42 GB / — |
| 6 | `ihp_sg13g2_l6n2`（平面化） | 2 | 0.1–50 | 7,080 | 17,655 | 7,726 | 32,461 | H-ACA / CPU 8T | 开（10 / True） | `9.03e-7` | `0.999348` | `5.50e-8` | 0 | 112.2 | 1.18 GB / — |
| 6b | `ihp_sg13g2_l6n2`（裸底面） | 2 | 0.1–50 | 7,080 | 17,655 | 7,726 | 32,461 | H-ACA / CPU 8T | 开（10 / True） | `9.45e-7` | `0.999388` | `4.09e-8` | 0 | 110.5 | 1.18 GB / — |
| 7 | `ihp_sg13g2_line880`（AFS）* | 2 | 0.5–110 | 4,812 | 11,902 | 4,260 | 20,974 | H-ACA / CPU 8T | 开（12 / False）* | `9.76e-7` | `1.000000` | `9.01e-8` | 3* | 49.1 | 0.52 GB / — |
| 7b | `ihp_sg13g2_line880`（`--no-afs`） | 2 | 0.5–110 | 4,812 | 11,902 | 4,260 | 20,974 | H-ACA / CPU 8T | 关（23 点直算） | `9.77e-7` | `1.000000` | `1.07e-6` | 0 | 73.4 | 0.57 GB / — |
| 8 | `ihp_sg13g2_transformer` | 5 | 0.01–200 | 2,939 | 6,923 | 3,734 | 13,596 | H-ACA / CPU 8T | 开（12 / True） | `9.47e-7` | `1.000000` | `4.80e-8` | 0 | 69.6 | 0.65 GB / — |

*\*注 `#7`：`ihp_sg13g2_line880` 的 AFS 模式因 `V076-BUG-02`（平面化 `sv_interp_raw = 1.000001` / 裸底面 `1.000014`，在 0.5–1.5 GHz 处 `n_clamped = 3`）返回退出码 `3`；直接求解 `--no-afs`（`#7b`）干净返回 `exit = 0`（`n_clamped = 0`），且与 AFS 结果吻合至 `0.001 dB`。*

### 表 2.2 — 对比开源参考的定量 S 参数与射频关键指标（FoM）

| 版图 | 参考来源 | 频段（精确对齐点数） | 复 S-RMS (%) | `max \|dS\|` | RMSE dB (> −40 dB) | 相位中位误差 (deg) | 核心射频指标汇总（OpenPEEC vs. 参考） |
|---|---|---|---:|---:|---:|---:|---|
| `sparx160_core`（原始） | Palace 3D FEM | 80–240 GHz (101) | **8.34%** | 0.7331 | 1.99 dB | 6.87° | 原始触发 `V076-BUG-01`（`P2_G` 导致 `S22` RMS 33.6%）；RF 峰值 `158.4/158.4 GHz` |
| `sparx160_core`（`P2_G` 局部） | Palace 3D FEM | 80–240 GHz (101) / 145–175 (19) | **4.24%** / **3.59%** | 0.1788 / 0.1069 | 1.57 / 1.16 dB | 3.15° / 3.76° | `S22` RMS `3.22%`；`S62` `-6.36/-6.49 dB`；`S77` `-11.53/-11.62 dB`；6 端口相位偏差 `-2.9°..-4.7°` |
| `sparx160_blc` | Palace 3D FEM | 80–240 GHz (101) | **2.38%** | 0.0503 | 0.75 dB | 1.47° | @160G：`S31=-3.09/-3.13`、`S21=-4.51/-4.75`、`S41=-16.42/-16.17 dB`、`Δφ=87.8°/86.6°` |
| `sparx160_bpf` | Palace 3D FEM | 80–240 GHz (101) | **4.74%** | 0.1048 | 0.38 dB | 3.42° | 中心频率精确 `f0=158.4/158.4 GHz`、3 dB 带宽精确 `20.8/20.8 GHz`；峰值 `|S21|=-9.11/-9.87 dB` |
| `sparx160_wpd` | Palace 3D FEM | 80–240 GHz (101) | **7.73%** | 0.1540 | 1.43 dB | 2.49° | @160G：`S21=-3.35/-4.42 dB`、`∠S21=-88.3°/-90.9°`；上游 Palace 65% 端口悬空（`Re(Z22)=17.6 vs 4.2 Ω`） |
| `ihp_sg13g2_l2n0`（平面 / 裸底） | VNA `die_x2y7` | 0.1–50 GHz (201, `Sdd11`) | **6.31%** / **2.48%** | 0.1963 / 0.1253 | 0.04 / 0.04 dB | 0.18° / 0.27° | `L@1G=1.664/1.674 nH`、`Q_pk=23.55/23.52`、`SRF: 23.72 < VNA 25.57 < 25.79 GHz` |
| `ihp_sg13g2_l6n2`（平面 / 裸底） | VNA `ihp.s2p` | 0.1–15 GHz (162) / 0.1–50 (201) | **2.74% / 1.85%** (15G) | 0.1259 / 0.0801 | 2.65 / 1.39 dB | 0.26° / 0.53° | `L@1G=5.033/5.009 nH`、`Q_pk=15.52/15.96`、`SRF: 10.20 < VNA 11.07 < 11.35 GHz` |
| `ihp_sg13g2_line880`（平面 / 裸底） | Palace 3D FEM | 0.5–110 GHz (201) | **4.41%** / **2.30%** | 0.1171 / 0.0433 | 1.63 / 1.90 dB | 6.31° / 2.50° | @40G：`|S21|=-0.38/-0.39 dB`、`Z0=53.3/52.5 Ω`、`ε_eff=3.48/3.59`；**比 Palace 快 123×** |
| `ihp_sg13g2_line880`（平面 / 裸底） | VNA `ihp.s2p` | 0.5–110 GHz (220) | **6.41%** / **3.10%** | 0.1785 / 0.0676 | 2.90 / 4.20 dB | 5.57° / 2.15° | @110G：`|S21|=-0.98/-0.89 dB`（Palace `-0.76`）、`∠S21=144.1°/145.0°` |
| `ihp_sg13g2_transformer` | Palace 3D FEM | 0.01–60 / 110 / 200 GHz (202) | **1.22% / 1.52% / 2.65%** | 0.0266 / 0.0434 / 0.1069 | 0.35 / 0.30 / 0.55 dB | 0.85° / 1.14° / 1.53° | @30G：`Lp=742/749`、`Ls=970/986 pH`、`k=0.7018/0.7079`；`Qp=9.48` 命中体趋肤金标 `9.53`（`0.5%`） |

---

## 3. OpenPEEC v0.7.5 vs. 开源 AWS Palace 3D FEM：速度、内存与未知数实测对比

以下全部 AWS Palace 壁钟耗时、峰值内存与未知数（DOF）均**严格逐字采自公开上游实测日志**，绝不外推或杜撰任何上游未公布秒数的算例。

![OpenPEEC v0.7.5 vs. 开源 AWS Palace 3D FEM 速度、内存与未知数实测对比](../../assets/fig_oss_speedup_ram_vs_palace_v075_cn.png)

### 表 3.1 — 经核实的上游实测计算开销对比（OpenPEEC v0.7.5 vs. AWS Palace 3D FEM）

> **硬件口径透明披露**：OpenPEEC CPU 算例统一使用 **8 线程 OpenMP**（AMD EPYC，`OPENBLAS_NUM_THREADS=1`）；公开 AWS Palace 基准运行于 **16 核工作站**（`ihp_sg13g2_line880`：16 核 AMD Ryzen 9 5950X，Palace v0.19.0；`ihp_sg13g2_l6n2` 与 `ihp_sg13g2_transformer`：16 核工作站 `hpz2`，Palace v0.18 / v0.20.0）。由于 OpenPEEC 仅使用了一半 CPU 线程，**核时（core-seconds）节省倍率约为壁钟加速倍率的 2 倍**。

| 基准与频段 | 求解器 / 配置 | 未知数 (DOF) | 壁钟耗时 | 峰值 RAM | 相对 Palace 的加速与节省 | 上游数据来源 |
|---|---|---:|---:|---:|---|---|
| **`ihp_sg13g2_line880`**<br>`0.5–110 GHz` | **OpenPEEC v0.7.5**（8 线程 CPU，AFS / 直算） | **20,974** | **49.1 s** / 73.4 s | **0.52–0.57 GB** | 基准（对比 Palace `2.30%`，对比 VNA `3.10%`） | 本归档实测 |
| | AWS Palace v0.19.0 Order-2（16 核 Ryzen 9 5950X） | 589,204 | 1,409.7 s (23.5 m) | — *(未公布)* | **壁钟快 `28.7×`**、**少 `28.1×` 未知数** | `em-reference-suite` `line880/palace/meta.yaml` |
| | AWS Palace v0.19.0 Order-3 *(收敛基准)* | 1,718,208 | **6,163.3 s** (1h 43m) | **17.0 GB** | **壁钟快 `123×`**（核时省 `~246×`）、**省 `33×` 内存**、**少 `82×` 未知数** | `em-reference-suite` `line880/palace/meta.yaml` |
| **`ihp_sg13g2_l6n2`**<br>OP `0.1–50 GHz` vs Pal `0–14 GHz` | **OpenPEEC v0.7.5**（8 线程 CPU，频宽更宽 3.6×） | **32,461** | **111 s** (1m 51s) | **1.18 GB** | 基准（0.1–15G 对比 VNA `1.85%`） | 本归档实测 |
| | AWS Palace v0.18 体积 2 µm 平面（16 核 `hpz2`） | 1,163,958 | 461 s (7m 41s) | 16.48 GB | **快 `4.1×`**、**省 `14×` 内存**、**少 `36×` 未知数** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| | AWS Palace v0.18 体积 2 µm 共形（16 核） | 1,442,856 | 1,317 s (21m 57s) | 21.19 GB | **快 `11.9×`**、**省 `18×` 内存**、**少 `44×` 未知数** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| | AWS Palace v0.18 体积 1 µm 签核共形 | 2,875,590 | **2,085 s** (34m 45s) | **39.82 GB** | **快 `18.6×`**、**省 `34×` 内存**、**少 `89×` 未知数** | `gds2palace_ihp_sg13g2` `more_accurate_models_L6n2_v2` |
| **`ihp_sg13g2_transformer`**<br>`0.01–200 GHz`（5 端口） | **OpenPEEC v0.7.5**（8 线程 CPU，标准档） | **13,596** | **69.6 s** | **0.65 GB** | 直接命中 1.45M-DOF 体趋肤金标 Q 至 **`0.5% / 1.6%`**（`Qp=9.48, Qs=9.36`） | 本归档实测 |
| | AWS Palace v0.20.0 1 µm 表面阻抗 *(Q 偏高 +23–30%)* | 581,542 | 81 s | 6.0 GB | `Qp=12.43, Qs=11.34`（直流电阻偏低 ~40%）；**省 `9.2×` 内存**、**少 `43×` 未知数** | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |
| | AWS Palace v0.20.0 1 µm `'solve_inside_skin'` *(体趋肤真 Q 金标)* | 1,450,000 | **300 s** (5m) | — *(3轮 AMR: 21.3 GB)* | **壁钟快 `4.3×`**（核时省 `8.6×`）、**少 `107×` 未知数**（`Qp=9.53, Qs=9.21, k=0.710`） | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |
| | AWS Palace v0.20.0 3 轮 AMR（16 核 `hpz2`） | — | **1,860 s** (31m) | **21.3 GB** | **快 `26.7×`**、**省 `33×` 内存** | `gds2palace_ihp_sg13g2` `mesh_convergence_transformer` |

### 关于 `SPARX160` 四件套与 `ihp_sg13g2_l2n0` 的上游耗时说明

上游仓库未公开 `ihp_sg13g2_l2n0` 与 `SPARX160` 四件套的精确秒数或峰值内存，因此上述对比图严格未将其绘入。据 [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) 官方 README 原文记载：
- `wpd`（威尔金森功分器）的 3D FEM 仿真是其回归测试中**最慢的一步**，默认跳过；而 OpenPEEC v0.7.5 在 8 线程 CPU 上扫完 80–240 GHz 仅需 **`13.4 s` / `0.17 GB` 内存**。
- 7 端口完整接收机核心 `core` 的 3D FEM 耗时约为其余三个子模块（`blc` + `bpf` + `wpd`）总耗时的 **`20 倍`**，因此默认 `make all` 不予运行；而 OpenPEEC v0.7.5 在单卡 **NVIDIA RTX 4090** 上求解全部 135,751 个未知数仅需 **`11m 56s`（`715.9 s`）与 `3.61 GB` 显存**。

---

## 4. 工艺栈忠实转录与端口映射审计

[`./stackups/`](./stackups/) 目录下的全部 `.proc` 工艺栈文件均严格逐项转录自 `milanofthe/em-reference-suite/stacks/` 中的开源 YAML 定义，未对任何介电常数、厚度或电导率做人为拟合调参：

1. **[`./stackups/sparx_sg13g2_nosub.proc`](./stackups/sparx_sg13g2_nosub.proc)**（源自 `stacks/sparx_sg13g2_nosub.yaml`，用于全部 4 颗 SPARX160 版图）：
   - 底部与顶部均为开放空气边界（`layer infinity 1`，位于 `z < 0` 与 `z > 18.1303 µm`，已验证 `NLayerGreen` 启用 `bottom_bc = INF`）。
   - 无耗 BEOL 氧化层总厚 `17.7303 µm`（`2.0 µm` 间隔氧化层 + `15.7303 µm` SiO2，$\varepsilon_r = 4.1$），顶部覆盖 `0.40 µm` Si3N4 钝化层（$\varepsilon_r = 6.6$）。
   - 精确金属高度（`z = 3.04..16.2303 µm`）、金属电导率（`Metal1` 21.64、`Metal2–Metal5` 23.19、`TopMetal1` 27.80、`TopMetal2` 30.30 MS/m）及过孔电导率（`Via1–Via4` 1.66、`TopVia1` 2.191、`TopVia2` 3.143 MS/m）。注：Palace 对过孔设置了横向 0.1× 各向异性电导率（`[0.1σ, 0.1σ, σ]`），而 OpenPEEC 过孔丝条仅承载体纵向电流，直接使用精确纵向电导率 `σ`。
2. **[`./stackups/ihp_sg13g2_planar.proc`](./stackups/ihp_sg13g2_planar.proc) 与 [`./stackups/ihp_sg13g2_barefloor.proc`](./stackups/ihp_sg13g2_barefloor.proc)**（源自 `stacks/ihp_sg13g2.yaml` 与 `stacks/ihp_sg13g2_transformer.yaml`）：
   - 顶部与底部均为开放空气边界（`layer infinity 1`），`180.0 µm` 体硅衬底（$\varepsilon_r = 11.9$，$\sigma = 2.0\ \text{S/m} = 50\ \Omega\cdot\text{cm}$）、`3.75 µm` 外延层 EPI（$\varepsilon_r = 11.9$，$\sigma = 5.0\ \text{S/m} = 20\ \Omega\cdot\text{cm}$）、理想局部地 `SUBGND`（`L250T0`，`z = 180.0..183.75 µm`，$\sigma = 10^{10}\ \text{S/m}$）与 `0.40 µm` Si3N4 钝化层（$\varepsilon_r = 6.6$）。
   - **平面化 vs. 3D 共形钝化透明双界验证**：`stacks/ihp_sg13g2.yaml` 在 `12.7303 µm` 氧化层底面上的 `3.0 µm` 厚 `TopMetal2` 表面定义了 3D 共形氧化壳（顶厚 `1.9 µm`、侧壁 `0.6 µm`）。由于 OpenPEEC 采用 2.5D 平面分层格林函数，我们不做任何介电常数凑数，而是直接跑完两个物理边界：（1）**平面化（Planarized）**（`SiO2 = 15.7303 µm`，对应 `ihp_sg13g2_transformer.yaml` 与 `em-reference-suite` 平面化规则）；（2）**裸底面（Bare-floor）**（`SiO2 = 12.7303 µm`，让 `TopMetal2` 上半暴露于空气中）。
3. **GDS 图层与非导电标记层审计**：
   - 上游 GDS 文件中包含 `case.yaml` `ignore_layers` 明确列出的非导电标记/开槽层：`L67T24`（`sparx160_core`/`sparx160_bpf` 中的 712 个 Metal5 开槽标记，仅映射 `Metal5 = L67T0` 即自动忽略）、`L75T0`（`l2n0` 电感外框）、`L27T0`（`l6n2` 标记）以及端口标记图形 `L201T0..L207T0`。
   - 零导体多边形修改：仅在 `case.yaml` 指定的精确端口线段中点、对应信号与回流金属层上放置 GDS 文本标签（`P{k}_S`, `P{k}_G`），由 `python3 -m openpeec.cli run` 原生映射全部端口：
     - `sparx160_wpd` `P2`/`P3`：上游标记层（`L202T0`、`L203T0`）在 `x = 155.52 µm` 处跨度 `y = ±[76.01, 83.21]`，超出 `2.51 µm` 宽的 TopMetal2 支臂（`y = ±[77.10, 79.61]`）；我们将标签精确置于 TopMetal2 支臂截面中心 `(155.52, ±78.355)`。
     - `sparx160_core` `P7`：共面 Metal1 电阻缝隙端口（宽 `0.62 µm`、缝隙 `2.20 µm`），在 `L8T0` 上将 `P7_S`（正）置于 `(729.51, 269.34)`、`P7_G`（负）置于 `(727.31, 269.34)`，完整保留极性。
     - `ihp_sg13g2_l2n0`：`layout.gds` 中无地平面多边形（`reference: common_node`）。遵循 `em-reference-suite` 官方建议，主评测采用严格无源的单端口串联差分激励（`-p P1=P1_S:P2_S`），并额外补充无地参考双端口消融（`-p P1=P1_S -p P2=P2_S --allow-nonpassive-unreferenced`）。

---

## 5. A 组深度解析：SPARX160 亚太赫兹硅基套件（80–240 GHz）

![SPARX160 80-240 GHz OpenPEEC v0.7.5 vs AWS Palace 3D FEM](../../assets/fig_oss_sparx160_80_240g_v075.png)

### 5.1 `sparx160_core`（7 端口 160 GHz 六端口接收机核心 — 135,751 MNA 未知数）

`sparx160_core` 在 `730.9 × 772.2 µm` 芯片面积上（240 GHz 时电尺寸约 `0.83 λ_g`）集成了发夹带通滤波器（`P1` RF 输入）、分支线耦合器、威尔金森功分器（`P2` LO 输入）、四路正交检波输出（`P3–P6`）以及 Metal1 共面端接端口（`P7`）。

- **捕获并证实 `v0.7.5` 严重缺陷（`V076-BUG-01`）**：
  - 求解前 3D 端口附着审计发现：`Metal5` 上的 `P2_G`（`721.36, 502.86`）距离 Metal5 地平面一条**未与其他端口共享的 `263.44 µm` 长竖直外边界**（`x = 721.46, y = 277.90..541.34`）仅 `0.10 µm`。由于 `_edge_shared_by_other_port == False`，`mesher.py` Case 1B/Case 2 将 `P2_G` 分散挂载到了**横跨整个 `263.44 µm` 边界（160 GHz 下超过 $\lambda_g / 4$！）的 45 个节点上**，而非匹配 `P2_S` 的 `7.2 µm` 线宽。
  - **原始盲测**（严格按 `case.yaml` 坐标）：全 7×7 S-RMS 为 **`8.34%`**，误差高度集中于 Port 2（`P2` 列 S-RMS **`15.82%`**，`S22` RMS **`33.62%`**，`S22@160G = -10.43 dB` vs. Palace `-16.32 dB`）。
  - **对照消融（`sparx160_core_p2g_local`）**：仅将 **`P2_G`** 向内移动 `3.0 µm` 至 `(718.36, 502.86)`（刚好越过 `edge_dist_lim = 2.65 µm`），即恢复为 `P2_S` 正下方的紧凑 2 节点局部回流附着，结果立竿见影：
    - `S22` RMS 骤降 **`10.4×`**（`33.62% -> 3.22%`，`S22@160G = -17.09 vs. -16.32 dB`）；
    - `P2` 列 S-RMS 骤降 **`6.7×`**（`15.82% -> 2.35%`）；
    - 80–240 GHz 全 7×7 S-RMS 近乎腰斩（**`8.34% -> 4.24%`**），145–175 GHz 通带 S-RMS 降至 **`3.59%`**（`RMSE = 1.16 dB`，`med_deg = 3.15°`）；
    - 160 GHz 四路 LO-检波通路与 Palace 吻合在 **`0.13–0.30 dB`** 内（`S32: -7.43/-7.73`、`S42: -10.42/-10.69`、`S52: -7.11/-7.33`、`S62: -6.36/-6.49 dB`），四路 RF-检波峰值全部精确对齐 **`158.4 GHz`**，六端口正交相位星座 `arg(S_k1 / S_k2)` 在 `P3..P6` 偏差仅 **`-2.93°` 至 `-4.67°`**，微型 `0.62 µm` Metal1 共面端接端口 `P7` 列 S-RMS 达 **`2.03%`**（`S77@160G = -11.53 vs. -11.62 dB`，仅差 `0.09 dB`）。
- **残余 `+1.1 dB` RF 通路偏差（`S31..S61`）**：由 `P1` 进入的 RF 信号直通片上发夹 BPF（`sparx160_bpf`），直接继承第 5.3 节分析的 `+0.78 dB` 滤波器通带损耗差异。

### 5.2 `sparx160_blc`（4 端口 90° 分支线耦合器 — 25,000 MNA 未知数）

- **优异的 D 波段 / 亚太赫兹相关性**：80–240 GHz 全频段（101 点）对比 AWS Palace 3D FEM，OpenPEEC v0.7.5 实现 **`2.38%` 复 S-RMS**、最大误差 `0.0503`、幅值 RMSE `0.75 dB`（> −40 dB）、相位误差中位数 **`1.47°`**；8 线程 CPU 仅耗时 **`98.4 s`**、内存 **`0.82 GB`**（9 个 AFS 精确样本，`sv_raw_max = 0.9951`，`rec = 9.5e-8`，`n_clamped = 0`）。
- **160 GHz 耦合器核心指标（OpenPEEC vs. Palace）**：
  - 直通 `|S21|`：`-4.51` vs. `-4.75 dB`（`+0.24 dB`） | 耦合 `|S31|`：`-3.09` vs. `-3.13 dB`（`+0.04 dB`）
  - 回波损耗 `|S11|`：`-22.31` vs. `-20.67 dB` | 隔离度 `|S41|`：`-16.42` vs. `-16.17 dB`
  - 幅度不平衡度 `||S21| - |S31||`：`1.41` vs. `1.62 dB` | 正交相位 `arg(S21/S31)`：**`87.79°` vs. `86.59°`**（仅差 `+1.20°`）。
- **端口模型消融（`--equipotential-ports`）**：结果精确一致至小数点后 3 位（`2.376%` vs. `2.376%`），因 `7.2 µm` TopMetal2 微带宽度小于 `mesher.py` 的 `16.0 µm` 均匀源阈值，默认即为等电位端口。

### 5.3 `sparx160_bpf`（2 端口发夹型耦合线带通滤波器 — 51,932 MNA 未知数）

- **中心频率与带宽完全精确吻合**：OpenPEEC v0.7.5 与 Palace 3D FEM 在 **`f0 = 158.4 GHz`**（1.6 GHz 步长网格零偏移）与 **`3 dB 带宽 = 20.8 GHz`（`150.4–171.2 GHz`）** 上完全重合；全频段 S-RMS **`4.74%`**、通带与边带 `RMSE_dB (> -40 dB) = 0.38 dB`（最大 `0.89 dB`，中位相位误差 `3.42°`），耗时 **`400.8 s` / `2.20 GB`**（17 个 AFS 采样，`sv_raw_max = 0.9793`，`n_clamped = 0`）。
- **通带损耗诊断（`-9.11 dB` vs. Palace `-9.87 dB`）**：在 9 个关键频点（`100.8–219.2 GHz`）运行 `--accuracy high` 得 158.4 GHz 峰值 **`-9.09 dB`**（相对 `standard` 仅变化 `0.02 dB`），证实 OpenPEEC 网格已收敛。160 GHz 下 `3.0 µm` TopMetal2 趋肤深度为 $\delta = 0.229\ \mu\text{m}$（$t/\delta = 13.1$），`+0.78 dB` 损耗差（无载 Q 约高 `8%`）源于 OpenPEEC 分级体丝趋肤离散与 Palace 2D Leontovich 表面阻抗边界条件（未做 AMR）在紧耦合 `2.5 µm` 发夹谐振器上的建模差异（`V076-PHYS-04`）。

### 5.4 `sparx160_wpd`（3 端口威尔金森功分器 — 6,548 MNA 未知数）

- **原始指标与上游参考瑕疵发现（`UPSTREAM-REF-01`）**：
  - OpenPEEC 仅用 **`13.4 s` / `0.17 GB`**（9 个 AFS 采样，`sv_raw_max = 0.9975`）即给出物理自洽的功分器响应（160 GHz：`S11 = -27.77 dB`、`S21 = -3.35 dB`、`S31 = -3.36 dB`，在理想 `-3.01 dB` 分功基础上仅 `0.34 dB` 导体损耗；无外接隔离电阻的 `S32 = -7.05 dB`；`∠S21 = -88.34°` vs. Palace `-90.89°`，相位差 `2.55°`）。`--accuracy high`（`-3.38 dB`）与 `--equipotential-ports`（`-3.35 dB`）吻合至 `0.03 dB`。
  - 对比 `published/palace.s3p`（`S21 = -4.42 dB`）的表面 S-RMS 为 **`7.73%`**。为何 Palace 在**整个** 80–240 GHz 频段都多出 `1.07 dB` 插损？
  - **基于功率守恒与 Z 矩阵的第一性原理证明**：
    - OpenPEEC 端口 1 功率和 $\sum_{k=1}^3 |S_{k1}|^2$ 为 **`93.2%`（80G）→ `92.5%`（160G）→ `92.4%`（240G）**（正常导体损耗约 `7.5%`）；而 `published/palace.s3p` 为 **`74.8%`（80G）→ `73.3%`（160G）→ `72.8%`（240G）**——在公开 `config.json` 明确无介质损耗且无隔离电阻的情况下，却出现与频率无关的 **25%–27% 异常损耗**！
    - 转为 80 GHz Z 矩阵：端口 1（`7.2 µm` 端口配 `7.2 µm` 走线）**`Re(Z11) = 0.82 Ω`（OpenPEEC）vs. `0.83 Ω`（Palace）**——**精确吻合至 `0.01 Ω`**！但在端口 2 和 3（`port_information.json` 中 `7.2 µm` 端口片跨接在仅 **`2.51 µm` 宽**的 TopMetal2 支臂上），**`Re(Z22) = 4.22 Ω`（OpenPEEC）vs. `17.57 Ω`（Palace）**——由于 **65%（`4.69 / 7.20 µm`）的 50 Ω 集总端口电阻片悬空在裸 SiO2 上方未接触顶层金属**，注入了 **`+13.35 Ω` 与频率无关的寄生端口电阻**（240 GHz 时为 `20.62 vs. 6.43 Ω`）。

---

## 6. B 组深度解析：IHP SG13G2 130 nm 开源硅基套件

![IHP SG13G2 4-Layout OpenPEEC v0.7.5 vs VNA & Palace 3D FEM](../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png)

### 6.1 `ihp_sg13g2_l2n0`（2 nH 八边形螺旋电感 — 16,378 MNA 未知数）

- **对比晶圆实测 VNA（`die_x2y7` 与 `die_x5y8`）的干净共形钝化夹逼**：
  - **实测 VNA 晶圆离散度**：`L@1G = 1.674 / 1.672 nH`、`Q_pk = 23.52 / 23.11 @ 9.05 GHz`、**`SRF = 25.565 / 25.417 GHz`**。
  - **OpenPEEC 平面化栈（`SiO2 = 15.73 µm`）**：`L@1G = 1.665 nH`（`-0.5%`）、`Q_pk = 22.64 @ 9.63 GHz`、**`SRF = 23.715 GHz`**（相对 VNA `-7.2%`，比 IHP 公开的平面 openEMS 结果 `22.7 GHz` 更贴近 VNA）、`Sdd11-RMS = 6.31%`（`14.6 s / 0.42 GB`）。
  - **OpenPEEC 裸底面栈（`SiO2 = 12.73 µm`）**：`L@1G = 1.664 nH`（`-0.6%`）、**`Q_pk = 23.55 @ 10.25 GHz`（相对 VNA 仅 `+0.1%`！）**、**`SRF = 25.794 GHz`（`+0.9%`）**、**`Sdd11-RMS = 2.48%`**（对比 `die_x5y8` 为 `2.92%`，耗时 **`11.5 s / 0.42 GB`**）。
- **单端口差分 vs. 无地参考双端口消融**：无地参考运行 `-p P1=P1_S -p P2=P2_S --allow-nonpassive-unreferenced` 得到完全相同的差分阻抗（`L = 1.664 nH`、`Q_pk = 22.65`、`SRF = 23.714 GHz`、`Sdd11-RMS = 6.31%`）与 `2-port S-RMS = 6.58%`，同时如期打印无穷远回流无源性提示（`sv_raw_max = 1.385`），印证 `em-reference-suite` 对浮空电感推荐单端口串联差分提取的合理性。

### 6.2 `ihp_sg13g2_l6n2`（6.2 nH 四匝八边形螺旋电感 — 32,461 MNA 未知数）

- **对比晶圆实测 VNA（`ihp.s2p`）呈现完全一致的物理夹逼**：
  - **晶圆实测 VNA**：`L@1G = 5.009 nH`、`Q_pk = 15.96 @ 4.71 GHz`、**`SRF = 11.070 GHz`**。
  - **OpenPEEC 平面化栈（`SiO2 = 15.73 µm`）**：`L@1G = 5.040 nH`（`+0.6%`）、`Q_pk = 14.72 @ 4.57 GHz`、**`SRF = 10.196 GHz`**、`0.1–15 GHz S-RMS = 2.74%`（`0.1–50 GHz = 12.95%`，主要受 `2× SRF` 以上高阶谐振主导），耗时 **`112.2 s / 1.18 GB`**。
  - **OpenPEEC 裸底面栈（`SiO2 = 12.73 µm`）**：`L@1G = 5.033 nH`（`+0.5%`）、**`Q_pk = 15.52 @ 5.02 GHz`（`-2.8%`）**、**`SRF = 11.353 GHz`（`+2.5%`）**、**`0.1–15 GHz S-RMS = 1.85%`**（`0.1–50 GHz = 10.55%`，耗时 **`110.5 s / 1.18 GB`**）。
- 两颗螺旋电感呈现教科书级第一性原理规律：真实 3D 共形氧化壳（`3 µm` 高 TopMetal2 匝间包含 `0.6 µm` 侧壁氧化层 + 空气沟槽）严格位于平面化（`10.20 / 23.72 GHz`）与裸底面（`11.35 / 25.79 GHz`）双界之间，且因空气沟槽主导匝间边缘电容而更靠近裸底面界。
- **计算效率对比**：OpenPEEC 在 8 线程 CPU 上扫 `0.1–50 GHz` 仅需 **`111 s / 1.18 GB / 32.5k DOF`**，较上游 16 核 AWS Palace v0.18 仅扫 `0–14 GHz` 的体积网格算例（`461–2,085 s`、`16.48–39.82 GB`、`1.16M–2.88M DOF`）**快 `4.1×–18.6×`、省 `14×–34×` 内存**。

### 6.3 `ihp_sg13g2_line880`（880 µm TopMetal2/Metal1 微带线 — 20,974 MNA 未知数，0.5–110 GHz）

- **三方对标（OpenPEEC vs. AWS Palace 3D FEM vs. 晶圆实测 VNA）**：
  - **裸底面栈**：对比 AWS Palace 3D FEM **`2.30%` S-RMS**（201 点精确对齐，`med_deg = 2.50°`，`max|dS| = 0.0433`），对比实测 VNA **`3.10%` S-RMS**（220 点，`med_deg = 2.15°`）。
  - **平面化栈**：对比 Palace **`4.41%`**、对比 VNA **`6.41%`**（TopMetal2 上方铺满 SiO2 使 $\varepsilon_{\text{eff}}$ 从 `3.48` 升至 `3.78`，110 GHz 相位滞后约 7°）。
  - **40 GHz 与 110 GHz 传输线核心指标**：
    - @40 GHz：`|S21| = -0.380 dB`（OpenPEEC 裸底）vs. `-0.392 dB`（Palace）vs. `-0.416 dB`（VNA）；`Z0 = 53.34`（裸底）/ `51.25`（平面）vs. `52.54`（Palace）vs. `50.49 Ω`（VNA）；`ε_eff = 3.48`（裸底）/ `3.78`（平面）vs. `3.59`（Palace）vs. `3.54`（VNA）。
    - @110 GHz：`|S21| = -0.976 dB`（OpenPEEC）vs. `-0.755 dB`（Palace）vs. **`-0.889 dB`（VNA）**；`∠S21 = 144.06°`（OpenPEEC 裸底）vs. `142.19°`（Palace）vs. **`144.96°`（VNA）**。直接 `--no-afs` 与 `--accuracy high`（`-0.992 dB`）证实 100–110 GHz 轻微损耗滚降是无限大硅衬底中收敛的衬底模物理（$\lambda_{\text{Si}} = 790\ \mu\text{m}$），反而**比横向截断至 `±195 µm` 的 Palace 盒体（`-0.76 dB`）更贴近晶圆实测 VNA（`-0.89 dB`）**。
- **计算效率对比上游 Palace 实测**（`cases/ihp_sg13g2_line880/references/palace/meta.yaml`）：
  - **AWS Palace v0.19.0（Order-3，1.72M 未知数，16 核 Ryzen 9 5950X）**：**`6,163.3 s`（1.71 小时）**、**`17.0 GB` RAM**（Order-2：`1,409.7 s`，589k 未知数）。
  - **OpenPEEC v0.7.5（H-ACA CPU，21.0k 未知数，8 线程）**：**`49.1 s`**（AFS）/ **`73.4 s`**（23 点直算 `--no-afs`）、**`0.52–0.57 GB` RAM** → 相对 Order-3 **壁钟快 `123×`（核时省 `~246×`）、省 `33×` 内存**！

### 6.4 `ihp_sg13g2_transformer`（5 端口 30 GHz 中心抽头变压器 — 13,596 MNA 未知数，0.01–200 GHz）

- **200 GHz 超宽带全 5×5 S 矩阵精度**：10 MHz 至 200 GHz 全部 202 个精确频点、全部 25 个 S 矩阵元素上，OpenPEEC 实现 **`1.22%` S-RMS（0.01–60 GHz）**、**`1.52%`（0.01–110 GHz）** 与 **`2.65%`（0.01–200 GHz）**（幅值 RMSE `0.55 dB`，中位相位误差 `1.53°`），8 线程 CPU 仅耗时 **`69.6 s` / `0.65 GB`**（`sv_raw_max = 1.000000`，`rec = 4.8e-8`，`n_clamped = 0`）。运行 `--accuracy high`（`187.4 s / 1.71 GB`）确认已充分收敛（`1.19%` @ 60G、`1.48%` @ 110G、`2.75%` @ 200G）。
- **30 GHz 变压器指标**：`Lp = 742.4 pH` vs. Palace `749.1 pH`（`-0.9%`）、`Ls = 969.6 pH` vs. `986.3 pH`（`-1.7%`）、**`k = 0.7018` vs. `0.7079`（`-0.86%`）**、`|Sdd21| = -4.04` vs. `-3.78 dB`。
- **直流欧姆定律证明与上游 1.45M-DOF 体趋肤金标印证（`UPSTREAM-REF-02`）**：
  - 30 GHz 下 OpenPEEC 给出 **`Qp = 9.48`**（高精档 `9.74`）/ **`Qs = 9.36`**（高精档 `9.64`），而 `published/palace.s5p` 为 `12.46` / `11.43`。
  - **10 MHz 纯直流审计**：按 GDS 多边形由欧姆定律 $R = \rho L / A$ 精确解析得初级 **`5.04–5.30 Ω`**、次级 **`3.72–3.87 Ω`**。**OpenPEEC v0.7.5 @ 10 MHz 给出 `Rp = 5.33 Ω`、`Rs = 3.87 Ω`（严格服从直流欧姆定律）**；而 `published/palace.s5p` 仅为 `3.19 Ω` / `2.24 Ω`（偏低 ~40%，因 `gds2palace` 将单层厚度的表面阻抗边界条件并联加在金属盒体的上下两面，在 $\delta \gg t$ 时使薄层直流电阻近似减半）。
  - **上游独立实验双向印证（`VolkerMuehlhaus/gds2palace_ihp_sg13g2`, `mesh_convergence_transformer/README.md`）**：上游作者将 1 µm 表面阻抗模型（`581,542` 未知数，`81 s`，`6.0 GB`，`Qp = 12.43, Qs = 11.34`）切换为 1 µm 体网格趋肤求解 `'solve_inside_skin'`（**`1,450,000` 未知数，`300 s`** @ 16 核 `hpz2`；3 轮 AMR **`31 min / 21.3 GB`**）后，Palace 真实 Q 金标立即回落至 **`Qp = 9.53, Qs = 9.21, Lp = 0.753 nH, k = 0.710`**——与 OpenPEEC 仅用 **13.6k 未知数、`69.6 s`、`0.65 GB`** 算出的结果在 `Qp` 上吻合至 **`0.5%`**、在 `Qs` 上吻合至 **`1.6%`**！

---

## 7. 对照消融实验汇总

| 消融算例 | 基准对比 | 实验结果 | 核心结论 |
|---|---|---|---|
| `sparx160_core_p2g_local` | 对比 `sparx160_core` 原始 | `8.34% -> 4.24%`（`S22`：`33.6% -> 3.22%`） | 确证 `V076-BUG-01`（263 µm 未共享长地边过抓） |
| `sparx160_blc_equipot` | 对比默认均匀电流 | `2.376%` vs. `2.376%`（完全一致） | `7.2 µm`（`<= 16 µm`）窄微带端口默认即为等电位 |
| `sparx160_wpd_equipot` / `_high` | 对比默认标准档 | `7.729%` / `7.622%`（`S21`：`-3.35` vs `-3.38 dB`） | 证实 OpenPEEC 已收敛（`0.03 dB`）及 Palace 悬空端口伪影 |
| `sparx160_bpf_high_9f` | 对比默认标准档 | 峰值 `|S21|`：`-9.09` vs. `-9.11 dB` | `0.02 dB` 网格收敛；`+0.78 dB` 源自体趋肤与表面阻抗差异 |
| `line880_noafs_23f`（裸底/平面） | 对比 419 点 AFS | `exit=0`（`n_clamped=0`），吻合至 `0.001 dB` | 证实 `V076-BUG-02` 纯属 AFS 质检与终止判定缺陷，求解器本身精确 |
| `line880_planar_high_12f` | 对比标准档 | `@110G |S21|: -0.992 vs -0.989 dB` | 证实 100–110 GHz 衬底模损耗滚降为已收敛物理现象 |
| `ihp_sg13g2_transformer_high` | 对比标准档 | `S-RMS(60G): 1.19% vs 1.22%`；`Qp: 9.74 vs 9.48` | 已完全收敛，吻合 1.45M-DOF 体趋肤金标 |
| `ihp_sg13g2_l2n0_2p` | 对比单端口串联差分 | `L=1.664 nH`、`SRF=23.714 GHz`（差分阻抗完全一致） | 无地参考双端口有 `sv_raw=1.385`（无穷远回流）；单口差分严格无源 |

---

## 8. 诚实缺陷审计与 `v0.7.6` 修复路线图

> [!WARNING]
> 本次盲测如实暴露了 **2 项 OpenPEEC v0.7.5 真实软件缺陷**（`V076-BUG-01`、`V076-BUG-02`）与 **2 项物理建模边界**（`V076-PHYS-03`、`V076-PHYS-04`），无一遮掩或拟合凑数。

1. **`V076-BUG-01`（高优先级 — `openpeec/mesher.py` Case 1B / Case 2）**：
   - **根因**：当 `:ref` 地参考标签（如 `sparx160_core` 的 `P2_G`）落在距未共享长地平面边界（`run_span = 263.44 µm > 16 µm`）`edge_dist_lim = 2.65 µm` 以内时，`mesher.py` 将整条地平面外边界视作宽波端口边（横跨 45 节点、`> λ_g/4`），导致端口回流电感与 `S22` 严重失真（`33.6%` RMS）。
   - **`v0.7.6` 修复方案**：将配对信号端口宽度 `w_sig` 传入 `_attach_label_location`；当 `is_ref_pin` 附着到 `run_span > max(2.5 * w_sig, 16.0 µm)` 的长地边时，将地边网格附着严格限制在 `best_proj` 附近 `±max(0.6 * w_sig, 4.0 µm)` 的局部窗口内。
2. **`V076-BUG-02`（中优先级 — `openpeec/afs.py` 第 665–765 行与 CLI 质检门禁）**：
   - **根因**：在近无损传输线近直流端（`ihp_sg13g2_line880` 的 `sv_raw = 0.999999`），有理插值 `1.3e-6` 的浮点舍入微过冲（`sv_interp_raw = 1.0000013`）触发 `n_clamped = 3` 并导致硬性 `exit = 3` 质检失败；同时在致密非均匀合并频点网格（419 点，最小步长 `0.0025 GHz`）上，`B6` 极值扫描器卡死在 `-45 dB` 的 `|S11|` 深谷并在 `13/40` 样本处提前退出（尽管此时 `est_max_srms = 3.8e-4 < tol = 1e-3`）。
   - **`v0.7.6` 修复方案**：对近无损插值点的微弱舍入过冲设置数值容差（`sv_interp_raw <= 1.0 + 1e-4` 不触发 QA FAIL），并在 `unverified_extremum_idx` 中过滤已采样索引，且当 `est_max_srms < 0.5 * tol` 时跳过深于 `-35 dB` 的 `|S11|` 谷点。
3. **`V076-PHYS-03`（物理边界 — 3D 共形钝化层）**：
   - 平面 2.5D 格林函数无法显式划分厚金属（`3 µm` `TopMetal2`）螺旋匝间的 3D 共形氧化层空气沟槽；平面化与裸底面双界已可将晶圆实测 SRF 稳定夹逼在 `[-8%, +2.5%]` 内。后续可探索按线距/厚比（`s / t`）估算等效平面氧化层厚度。
4. **`V076-PHYS-04`（$t/\delta > 10$ 亚太赫兹趋肤校准）**：
   - 在 160 GHz 耦合线谐振器（`sparx160_bpf`，`$t/\delta = 13.1$`）上，OpenPEEC 收敛通带插损（`-9.09 dB`）比 Palace 2D 表面阻抗边界（`-9.87 dB`）低 `0.78 dB`。后续拟以标准 160 GHz 耦合线谐振器对比独立体网格 3D FEM 参考，核查 150 GHz 以上 `mesher.py` 侧壁角隅趋肤加密需求。

---

## 9. 复现步骤、归档清单与上游开源致谢

### 9.1 本归档目录文件清单

- [`README_CN.md`](./README_CN.md) / [`README.md`](./README.md) — 本 8 颗版图盲测完整报告（简体中文 / English）。
- [`oss_8layouts_v075_summary.json`](./oss_8layouts_v075_summary.json) — 机器可读汇总 JSON，含全部 CLI 命令、网格/未知数统计、求解器与 AFS 遥测、未钳位无源（`sv_raw_max`）、对称化前互易（`rec_raw_max`）及全部定量误差与消融结果。
- [`stackups/sparx_sg13g2_nosub.proc`](./stackups/sparx_sg13g2_nosub.proc) — 开源 IHP SG13G2 无硅衬底 BEOL 工艺栈（转录自 `milanofthe/em-reference-suite` `stacks/sparx_sg13g2_nosub.yaml`）。
- [`stackups/ihp_sg13g2_planar.proc`](./stackups/ihp_sg13g2_planar.proc) — 开源 IHP SG13G2 130 nm BEOL + 183.75 µm 硅衬底平面化钝化工艺栈（转录自 `stacks/ihp_sg13g2.yaml` 与 `stacks/ihp_sg13g2_transformer.yaml`）。
- [`stackups/ihp_sg13g2_barefloor.proc`](./stackups/ihp_sg13g2_barefloor.proc) — 开源 IHP SG13G2 裸底面 `SiO2 = 12.7303 µm` 工艺栈（转录自 `stacks/ihp_sg13g2.yaml`），用于平面 vs. 共形钝化透明夹逼验证。
- 300 DPI 高清对比图：[`../../assets/fig_oss_speedup_ram_vs_palace_v075_cn.png`](../../assets/fig_oss_speedup_ram_vs_palace_v075_cn.png)、[`../../assets/fig_oss_sparx160_80_240g_v075.png`](../../assets/fig_oss_sparx160_80_240g_v075.png) 与 [`../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png`](../../assets/fig_oss_ihp_sg13g2_4layouts_v075.png)。

### 9.2 逐步复现指南

1. **安装 OpenPEEC v0.7.5 并编译 ABI `v705` C++/OpenMP 本地内核**：
   ```bash
   git clone https://github.com/sylviagwen/OpenPEEC.git
   cd OpenPEEC
   pip install -e .
   bash openpeec/kernels/build.sh
   openpeec doctor
   ```
2. **拉取上游开源版图与参考 S 参数数据集**：
   ```bash
   git clone https://github.com/milanofthe/em-reference-suite.git
   ```
   各算例目录 `em-reference-suite/cases/<case_name>/` 包含原始 `layout.gds`、端口坐标与 `ignore_layers` 定义（`case.yaml`）以及 `references/palace/` 与 `references/measured/` 下的开源参考 Touchstone 文件。
3. **在 `case.yaml` 端口中点添加 GDS 文本标签**（零导体多边形改动，详见第 4 节关于 `sparx160_wpd`、`sparx160_core` `P7` 与 `ihp_sg13g2_l2n0` 的端口说明），直接调用 [`./stackups/`](./stackups/) 下的 `.proc` 文件运行 `openpeec`。代表性复现命令（完整命令列表见 [`oss_8layouts_v075_summary.json`](./oss_8layouts_v075_summary.json)）：
   ```bash
   # 示例 1：SPARX160 90° 分支线耦合器（80–240 GHz，8 线程 CPU，约 98 s）
   python3 -m openpeec.cli run ./layouts/sparx160_blc.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/sparx_sg13g2_nosub.proc \
     --top sparx_blc_em_sim --freq 80:240:1.6 --afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G \
     -o ./outputs/sparx160_blc.s4p

   # 示例 2：SPARX160 7 端口六端口核心（80–240 GHz，135.8k DOF，单卡 RTX 4090，约 716 s）
   python3 -m openpeec.cli run ./layouts/sparx160_core_p2g_local.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/sparx_sg13g2_nosub.proc \
     --top sparx_core_em_sim --freq 80:240:1.6 --afs --mode haca --device gpu --threads 4 \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G \
     -p P5=P5_S:P5_G -p P6=P6_S:P6_G -p P7=P7_S:P7_G \
     -o ./outputs/sparx160_core_p2g_local_gpu.s7p

   # 示例 3：IHP SG13G2 5 端口 30 GHz 变压器（0.01–200 GHz，8 线程 CPU，约 70 s）
   python3 -m openpeec.cli run ./layouts/ihp_sg13g2_transformer.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/ihp_sg13g2_planar.proc \
     --top Transformer_IMN --freq 0.01,0.02,1:200:1 --afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G -p P3=P3_S:P3_G -p P4=P4_S:P4_G -p P5=P5_S:P5_G \
     -o ./outputs/ihp_sg13g2_transformer.s5p

   # 示例 4：IHP SG13G2 880 µm 微带线（0.5–110 GHz，8 线程 CPU，直算 --no-afs）
   python3 -m openpeec.cli run ./layouts/ihp_sg13g2_line880.gds \
     --proc docs/benchmarks/em_reference_suite_v075/stackups/ihp_sg13g2_barefloor.proc \
     --top ihp_sg13g2_line880 --freq 0.5,1,5:110:5 --no-afs --threads 8 --device cpu \
     -p P1=P1_S:P1_G -p P2=P2_S:P2_G \
     -o ./outputs/ihp_sg13g2_line880_barefloor.s2p
   ```

### 9.3 上游开源项目与许可协议致谢

| 上游开源项目 | 在本基准中的角色 | 开源协议 |
|---|---|---|
| [`milanofthe/em-reference-suite`](https://github.com/milanofthe/em-reference-suite) | 标准化 8 布局硅基基准套件、YAML 工艺栈、`line880` Palace 耗时日志与整理后的参考数据集 | 开源基准聚合套件 |
| [`iic-jku/SG13CMOS_SPARX`](https://github.com/iic-jku/SG13CMOS_SPARX) | 160 GHz 亚太赫兹六端口接收机无源版图（`core`、`blc`、`bpf`、`wpd`） | Apache-2.0 / SHL-2.1 |
| [`IHP-GmbH/IHP-Open-PDK`](https://github.com/IHP-GmbH/IHP-Open-PDK) | IHP SG13G2 130 nm SiGe BiCMOS 开源 PDK 工艺栈参数与实测硅片数据 | Apache-2.0 |
| [`VolkerMuehlhaus/gds2palace_ihp_sg13g2`](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2) | 开源 IHP SG13G2 无源 GDS 版图（`l2n0`、`l6n2`、`line880`、`transformer`）及 Palace `l6n2` / `transformer` 体趋肤耗时与内存实测 | GPL-3.0 |
| [`awslabs/palace`](https://github.com/awslabs/palace) | 生成全部 3D 有限元参考 S 参数的开源全波 3D FEM 求解器 | Apache-2.0 |
