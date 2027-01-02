[English](README.md) | **简体中文**

# OpenPEEC v0.7.5 — 开源 IHP SG13G2 可复现 Demo 套件

基于 **IHP SG13G2 130 nm SiGe BiCMOS 开源 PDK**（Apache-2.0 工艺栈）与公开硅片 / 3D FEM 基准构建的 100% 开源、零 NDA、一键可复现电磁验证套件。

> `results/benchmark_summary.json` 中记录以及 300 DPI 展示海报中绘制的每一项精度、壁钟耗时与峰值内存指标，均在**完全相同的开源 GDSII 版图、`.proc` 工艺栈与频点网格**上实测获得，将 **OpenPEEC** 与**开源 AWS Palace 3D FEM** 及**真实流片晶圆 VNA 实测数据**直接对标，并完整记录全芯片单卡 GPU 资源占用与物理质检遥测。

---

## 300 DPI 双语视觉海报（中文版 & English）

**中文版**：
- **16:9 横版总览海报**：[`results/openpeec_ihp_social_hero.png`](results/openpeec_ihp_social_hero.png)
- **3:4 竖版信息卡**：[`results/openpeec_ihp_social_xhs_portrait.png`](results/openpeec_ihp_social_xhs_portrait.png)
- **16:9 亚太赫兹与 70/70 验证专题卡**：[`results/openpeec_ihp_social_mmwave_card.png`](results/openpeec_ihp_social_mmwave_card.png)

**English Edition**：
- **16:9 Hero Poster**：[`results/openpeec_ihp_social_hero_en.png`](results/openpeec_ihp_social_hero_en.png)
- **3:4 Portrait Card**：[`results/openpeec_ihp_social_portrait_en.png`](results/openpeec_ihp_social_portrait_en.png)
- **16:9 Sub-THz & 40 nm MIM Card**：[`results/openpeec_ihp_social_mmwave_card_en.png`](results/openpeec_ihp_social_mmwave_card_en.png)

---

## Demo 基准目录

| # | 目录 | 基准结构 | 频点网格 | 内置参考数据 | 核心亮点 |
|---|---|---|---|---|---|
| 1 | `demo_01_silicon_spiral_vna/` | 真实流片 6.2 nH 八边形螺旋电感（`TopMetal2`） | `0.5–14 GHz`（28 点） | 晶圆实测 VNA + AWS Palace 3D FEM | 对比 Palace 3D FEM **`2.92%`** S-RMS；对比真实硅片 VNA **`4.55%`**；GPU **`17.7 s`**（`0.38 GB` VRAM）/ 4 核 CPU **`22.2 s`**（`1.23 GB` RAM） |
| 2 | `demo_02_dband_balun_200g/` | 100–200 GHz 亚太赫兹 D-Band 边耦合巴伦 | `100–200 GHz`（26 点） | AWS Palace 3D FEM (AMR5) | 对比 3D FEM 最大 `\|ΔS21\|` 仅 **`0.175 dB`**（`0.128 dB` RMS、**`4.26%`** S-RMS）；GPU **`110.8 s`**（`1.12 GB` VRAM） |
| 3 | `demo_03_mim_balun_40nm/` | 40 nm 超薄 Si₃N₄ MIM 巴伦（7,811 多边形） | `17–22 GHz`（6 点 / 26 点 AFS） | AWS Palace 3D FEM (AMR2) | 4D 解析 `G4` + GPU FMM v2.0 实现 **`2.22%`** S-RMS（最大 `\|ΔS21\|` **`0.131 dB`**），26 点 AFS 仅 **`115.2 s`**（**`4.14 GB`** RAM / **`1.84 GB`** VRAM） |
| 4 | `demo_04_high_bypass_chip_scale/` | 64 单元平铺旁路 MOM（**3,840** 根 `0.35 µm` 细指，`7.08 pF`）+ 双级射频螺旋电感 + 7 层 SealRing | `0.3–15.0 GHz`（50 点） | 开源 GDS 生成脚本（`gdstk`）+ 实测 GPU Touchstone | 原型 MBF + GPU 2.5D ML-bbFMM v2.0 + 无源 AFS：**`77.7 s`**（6 个 AFS 采样）· **`3.86 GB` RAM** · **`1.67 GB` VRAM** · `sv_max = 0.9934` · 严格无源且互易 |

---

## 一键快速复现

顺序运行全部 4 项 Demo 并重新渲染中英文 300 DPI 海报：

```bash
python3 demos/run_all_demos.py
```

或单独运行任意一项基准：

```bash
# Demo 01：真实硅片 VNA 螺旋电感（CPU 与 GPU 均运行极快）
python3 demos/demo_01_silicon_spiral_vna/run.py

# Demo 02：100-200 GHz 亚太赫兹 D-Band 巴伦
python3 demos/demo_02_dband_balun_200g/run.py

# Demo 03：40 nm MIM 巴伦（7,811 多边形）
python3 demos/demo_03_mim_balun_40nm/run.py

# Demo 04：64 旁路（3,840 指）全芯片级射频前端
python3 demos/demo_04_high_bypass_chip_scale/run.py

# 从 benchmark_summary.json 重新渲染全部 6 张中英文 300 DPI 海报
python3 demos/plot_social_showcase.py --lang both
```

从头重新生成 Demo 04 开源 GDSII 版图：

```bash
python3 demos/demo_04_high_bypass_chip_scale/generate_ihp_rf_bypass_chip.py \
  --out demos/demo_04_high_bypass_chip_scale/ihp_64bypass_rf_chip.gds
```

---

## 开源致谢与硬件口径

- **工艺栈（`stackup/ihp_sg13g2.proc`）**：衍生自开源 [IHP-GmbH/IHP-Open-PDK](https://github.com/IHP-GmbH/IHP-Open-PDK) SG13G2 工艺栈（Apache-2.0）。
- **晶圆 VNA 与 AWS Palace 3D FEM 参考基准（`demo_01`–`demo_03`）**：衍生自开源电磁验证仓库 [VolkerMuehlhaus/gds2palace_ihp_sg13g2](https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2)（GPL-3.0）。
- **全芯片旁路射频前端（`demo_04`）**：由 `gdstk` 严格基于开源 IHP SG13G2 金属/过孔图层程序化生成（`generate_ihp_rf_bypass_chip.py`）。
- **参考测试硬件口径**：
  - OpenPEEC GPU：`1× RTX 4090 GPU (24 GB VRAM)` + `4 核宿主机 CPU`（`OMP_NUM_THREADS=4`）
  - OpenPEEC CPU：`4 核桌面级 CPU`（OpenMP，`CUDA_VISIBLE_DEVICES=""`）
