[English](README.md) | **简体中文**

# OpenPEEC v0.7.5 开源快速示例（IHP SG13G2，Apache-2.0）

本目录下全部文件均基于 100% 开源的 **IHP SG13G2** BiCMOS PDK（Apache-2.0 协议）构建，**零私有晶圆厂工艺内容**。

## 文件清单

| 文件 | 说明 | 端口配置 | 备注 |
|---|---|---|---|
| `ihp_sg13g2.proc` | IHP SG13G2 纯文本 `.proc` 工艺栈 | — | 130 nm SiGe BiCMOS |
| `inductor_50g.gds` | 50 GHz 带外框方形螺旋电感（`TopMetal2`） | 2（`P1=P1_S:P1_G`, `P2=P2_S:P2_G`） | 1–50 GHz 宽带 AFS + 诚实物理质检 |
| `mim_280f.gds` | 标称 280 fF 带过孔阵列 MIM 电容 | 1（`P1=P1_S:P1_G`） | 0.1–20 GHz 40 nm Si₃N₄ MIM 提取 |
| `run_examples.sh` | 一键自检验证脚本（顺序执行 doctor + check + solve + QA） | — | 全量质检通过返回退出码 `0` |

## 常用体验命令

```bash
# 1. 2 秒环境与物理内核自检
openpeec doctor

# 2. 1 秒版图健康检查
openpeec check inductor_50g.gds --proc ihp_sg13g2.proc

# 3. 仅建网与拓扑预检（不启动求解）
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc --dry-run

# 4. 1–50 GHz 全波宽带求解（自动无源 AFS + 诚实质检）
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc \
    --freq 1:50:1 --out ./inductor_50g.s2p

# 5. MIM 电容求解（0.1–20 GHz）
openpeec run mim_280f.gds --proc ihp_sg13g2.proc \
    --freq 0.1,1,5,10,20 --out ./mim_280f.s1p
```
