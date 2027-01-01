# OpenPEEC v0.7.3 Open-Source Examples (IHP SG13G2, Apache-2.0)

All files in this directory are derived from the 100% open-source **IHP SG13G2** BiCMOS PDK (Apache-2.0 License) with **zero proprietary/commercial foundry content**.

## Contents

| File | Description | Ports | Expected S-RMS vs EMX |
|---|---|---|---:|
| `ihp_sg13g2.proc` | IHP SG13G2 plain-text EMX/OpenPEEC stackup | — | — |
| `inductor_50g.gds` | 50 GHz framed square spiral inductor (TopMetal2) | 2 (`P1=P1_S:P1_G`, `P2=P2_S:P2_G`) | `~0.27%` |
| `inductor_50g_emx_ref.s2p` | EMX 25.20 reference S-parameters (0.5–50 GHz) | 2 | Golden Ref |
| `mim_280f.gds` | 280 fF nominal MIM capacitor with via array | 1 (`P1=P1_S:P1_G`) | `~1.27%` |
| `mim_280f_emx_ref.s1p` | EMX 25.20 reference S-parameters (0.1–20 GHz) | 1 | Golden Ref |
| `run_examples.sh` | One-click verification script (runs check + dry-run + solve) | — | — |

## Quick Commands

```bash
# 1. 2-second environment & physics self-test
openpeec doctor

# 2. Layout health check (1 s)
openpeec check inductor_50g.gds --proc ihp_sg13g2.proc

# 3. Mesh & topology dry-run (no solve)
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc --dry-run

# 4. Full 1-50 GHz broadband solve with automatic Passive AFS
openpeec run inductor_50g.gds --proc ihp_sg13g2.proc \
    --freq 1:50:1 --out ./inductor_50g.s2p --emx-ref ./inductor_50g_emx_ref.s2p

# 5. MIM capacitor solve (0.1-20 GHz)
openpeec run mim_280f.gds --proc ihp_sg13g2.proc \
    --freq 0.1,1,5,10,20 --out ./mim_280f.s1p --emx-ref ./mim_280f_emx_ref.s1p
```
