# Consolidated Finite-Shot Noise & CMA-ES Comparison

### Part I: Finite-Shot Scaling (SIGMA-QGD)

| Shot Budget ($M$) | TFIM (10q) | TFIM (12q) | XXZ (10q) | XXZ (12q) |
| :--- | :---: | :---: | :---: | :---: |
| Noiseless | 0.0079 ± 0.0022 | 0.0107 ± 0.0008 | 1.4246 ± 0.7059 | 2.0440 ± 0.8044 |
| 100 shots | 0.4841 ± 0.1043 | 0.5885 ± 0.1672 | 2.1526 ± 0.7181 | 2.4211 ± 0.8145 |
| 500 shots | 0.1781 ± 0.0452 | 0.2460 ± 0.1282 | 1.8319 ± 0.7135 | 2.1928 ± 0.7583 |
| 1,000 shots | 0.1397 ± 0.0502 | 0.1600 ± 0.0920 | 1.4235 ± 0.4356 | 2.3705 ± 0.8342 |
| 5,000 shots | 0.0800 ± 0.1044 | 0.0573 ± 0.0230 | 1.5110 ± 0.6907 | 2.3058 ± 0.8690 |
| 10,000 shots | 0.0355 ± 0.0127 | 0.0391 ± 0.0095 | 1.3483 ± 0.5936 | 1.6992 ± 0.7281 |

### Part II: Budget-Matched CMA-ES vs. SIGMA-QGD ($M=1024$ Shots)

| Regime | Circuit Budget | SIGMA-QGD Gap | CMA-ES Gap | Wilcoxon $p$ | Ratio (CMA/SIGMA) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TFIM ($n=10$, $p=30$) | 12,200 | 0.1334 ± 0.0330 | 0.5119 ± 0.0610 | 6.10e-05 | 3.84× |
| TFIM ($n=12$, $p=36$) | 14,600 | 0.1367 ± 0.0665 | 0.6829 ± 0.0419 | 6.10e-05 | 5.00× |
| XXZ ($n=10$, $p=30$) | 12,200 | 1.5503 ± 0.5990 | 2.0751 ± 0.8653 | 0.0181 | 1.34× |
| XXZ ($n=12$, $p=36$) | 14,600 | 2.1581 ± 0.7987 | 2.2944 ± 0.8489 | 0.6387 | 1.06× |

### Part III: Finite-Shot Baseline Comparison ($M=1024$ Shots, 15 Seeds)

| Regime | Optimizer | Circuits | Gap Mean ± Std ($J=1$) | $p_{\text{Holm}}$ vs. SIGMA | Direction |
| :--- | :--- | :---: | :---: | :---: | :--- |
| TFIM 10q | SIGMA-QGD v9.0 | 12,200 | 0.1334 ± 0.0319 | --- | (ref) |
| TFIM 10q | Adam | 12,200 | 0.2194 ± 0.0945 | 0.012816 | SIGMA better |
| TFIM 10q | AdaBelief | 12,200 | 0.2109 ± 0.0969 | 0.020508 | SIGMA better |
| TFIM 10q | Diag-QNG | 18,400 | 0.0819 ± 0.0664 | 0.030151 | Baseline better |
| XXZ 10q | SIGMA-QGD v9.0 | 12,200 | 1.5503 ± 0.5787 | --- | (ref) |
| XXZ 10q | Adam | 12,200 | 1.8980 ± 0.7831 | 0.054198 | SIGMA better |
| XXZ 10q | AdaBelief | 12,200 | 1.8470 ± 0.8112 | 0.189208 | SIGMA better |
| XXZ 10q | Diag-QNG | 18,400 | 1.7032 ± 0.7309 | 0.678772 | SIGMA better |

### Part IV: Theory G Measurement Variance Scaling ($M \cdot \mathrm{Var}$)

| Shot Budget ($M$) | TFIM 10q | TFIM 12q | XXZ 10q | XXZ 12q |
| :--- | :---: | :---: | :---: | :---: |
| 100 shots | 18.69 | 21.18 | 22.99 | 26.49 |
| 500 shots | 18.46 | 22.52 | 20.49 | 29.81 |
| 1,000 shots | 17.06 | 23.22 | 21.35 | 24.14 |
| 5,000 shots | 17.81 | 25.87 | 22.25 | 27.99 |
| 10,000 shots | 17.74 | 21.87 | 21.34 | 27.60 |
