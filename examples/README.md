**English** | [简体中文](README_CN.md)

# OpenPEEC v0.7.5 Open-Source Examples (IHP SG13G2, Apache-2.0)

All files in this directory are derived from the 100% open-source **IHP SG13G2** BiCMOS PDK (Apache-2.0 License) with **zero proprietary foundry content**.

## Contents

| File | Description | Ports | Notes |
|---|---|---|---|
| `ihp_sg13g2.proc` | IHP SG13G2 plain-text `.proc` stackup | — | 130 nm SiGe BiCMOS |
| `inductor_50g.gds` | 50 GHz framed square spiral inductor (`TopMetal2`) | 2 (`P1=P1_S:P1_G`, `P2=P2_S:P2_G`) | 1–50 GHz broadband AFS + physical QA |
| `mim_280f.gds` | 280 fF nominal MIM capacitor with via array | 1 (`P1=P1_S:P1_G`) | 0.1–20 GHz 40 nm Si₃N₄ MIM extraction |
| `run_examples.sh` | One-click verification script (runs doctor + check + solve + QA) | — | Exits `0` on full QA pass |

## Quick Commands

```bash
# 1. 2-second environment & physics self-test
openpeec doctor

# 2. Layout health check (1 s)
openpeec check inductor_50g.gds --proc ihp_sg13g2.proc

# 3. Mesh & topology dry-run (no solve)
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc --dry-run

# 4. Full 1-50 GHz broadband solve with automatic Passive AFS & honest QA
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc \
    --freq 1:50:1 --out ./inductor_50g.s2p

# 5. MIM capacitor solve (0.1-20 GHz)
openpeec run mim_280f.gds --proc ihp_sg13g2.proc \
    --freq 0.1,1,5,10,20 --out ./mim_280f.s1p
```
