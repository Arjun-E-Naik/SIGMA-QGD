# SIGMA-QGD Experimental Revalidation Protocol & Kaggle Execution Guide

## 1. Seed Allocation & Parameter Locking Policy (Zero Leakage)

| Stage / Family | `seed_offset` | `n_seeds` | Seed Indices | Role |
| :--- | :---: | :---: | :--- | :--- |
| **Stage 0: `lr_sweep` [DONE]** | `1000` | `15` | `1000..1014` | Disjoint LR grid (`{0.001, 0.005, 0.01, 0.05, 0.1}`) across all 7 LR-capable optimizers (`sigma_data/lr_sweep_results`) |
| **Stage 2: `sensitivity` [DONE]** | `1000` | `15` | `1000..1014` | Disjoint 1D sweeps over $c \in \{0.5, 1, 2, 4, 6\}$ and $\lambda_{\text{reg}} \in \{0.0005, 0.001, 0.005, 0.01, 0.05\}$ at tuned $\eta^*$; locked universal $(c=0.5, \lambda_{\text{reg}}=0.005)$ |
| **Stage 3A: `benchmark` [DONE]** | `0` | `20` | `0..19` | Final paired comparison across 10 standard optimizers (`SIGMA-QGD` **#1 on 4/4 regimes**) |
| **Stage 3B: `diagnostics` [DONE]** | `0` | `15` | `0..14` | Experiments B, C, D verified Theories A–F (`gamma_t > 0` on `99.0%–99.9%`, Welford err `<1e-15`, XXZ 12q `21.5x` off-diag) |
| **Stage 3C: `ablation` [DONE]** | `0` | `15` | `0..14` | Full Welford beats Sliding/EMA `2x–10x` on TFIM; Sliding helps `12%–15%` mean on XXZ (`S_between=45.4%`) |
| **Stage 3D: `scaling` [DONE]** | `0` | `15` | `0..14` | Multi-size ($n \in \{6,8,10,12\}$): TFIM `17.7x` lead at `12q`; XXZ `r=3->6` drops gap `2.044 -> 1.522` |
| **Stage 3E: `shot_noise` [3/4 DONE]** | `0` | `15` | `0..14` | TFIM `10q/12q` & XXZ `10q` DONE; run chunked `shot_noise_xxz_12q_p{1,2,3}` (`workers: auto`) |
| **Stage 3F: `cma_sigma` [3/4 DONE]** | `0` | `15` | `0..14` | Budget-matched at $M=1024$ shots (`cma_sigma_xxz_12q` running) |
| **Stage 3G: `shot_noise_baselines` [NEXT]** | `0` | `15` | `0..14` | `SIGMA-QGD` vs `Adam`, `AdaBelief`, `Diag-QNG` at $M=1024$ (`10q` TFIM & XXZ, parallel) |
| **Stage 3H: `chemistry` (`LiH 6q`, `H4 8q`) [NEXT]** | `1000..1014` / `0..19` | `15` / `20` | Disjoint | Pure PennyLane `dhf` molecular Hamiltonians (`lr_sweep_chem_*` $\to$ `benchmark_chem_*`, parallel) |

---

## 2. Tuned Learning Rates Locked from Stage 0 (`RE_RUN_RESULTS`, Seeds `1000..1014`)

| Optimizer | TFIM 10q | TFIM 12q | XXZ 10q | XXZ 12q |
| :--- | :---: | :---: | :---: | :---: |
| **SIGMA-QGD v9.0** | `0.1` | `0.05` | `0.1` | `0.05` |
| **Adam** | `0.1` | `0.1` | `0.05` | `0.1` |
| **AdaBelief** | `0.1` | `0.1` | `0.1` | `0.1` |
| **RMSProp** | `0.05` | `0.01` | `0.05` | `0.1` |
| **Yogi** | `0.1` | `0.1` | `0.05` | `0.1` |
| **Diag-Hessian** | `0.1` | `0.1` | `0.05` | `0.05` |
| **Diag-QNG** | `0.1` | `0.1` | `0.05` | `0.05` |

---

## 3. Kaggle Run Sequence

### Step 1 — Sensitivity Sweep [DONE] (Disjoint Validation Seeds `1000..1014`)
Universal parameters locked from the 4 completed Kaggle sensitivity sweeps: **`multiplier = 0.5`** (strictly lowest mean gap on all 4/4 regimes) and **`lambda_reg = 0.005`**, already applied across `sigma_qgd/style.py`, `sigma_qgd/`, and all Stage 3 YAMLs.

### Step 2 — Core Evaluation & Theory Proofs (`0..19` / `0..14`) [NEXT: Start with `benchmark_*`]

#### Main Benchmark (20 seeds: `0..19`)
```bash
python scripts/run_experiment.py --config configs/benchmark_tfim_10q.yaml
python scripts/run_experiment.py --config configs/benchmark_tfim_12q.yaml
python scripts/run_experiment.py --config configs/benchmark_xxz_10q.yaml
python scripts/run_experiment.py --config configs/benchmark_xxz_12q.yaml
```

#### Theory Diagnostics — Experiments B, C, D (15 seeds: `0..14`)
```bash
python scripts/run_experiment.py --config configs/diagnostics_tfim_10q.yaml
python scripts/run_experiment.py --config configs/diagnostics_tfim_12q.yaml
python scripts/run_experiment.py --config configs/diagnostics_xxz_10q.yaml
python scripts/run_experiment.py --config configs/diagnostics_xxz_12q.yaml
```

#### Component, Sliding-Window & EMA Ablations (15 seeds: `0..14`)
```bash
python scripts/run_experiment.py --config configs/ablation_tfim_10q.yaml
python scripts/run_experiment.py --config configs/ablation_tfim_12q.yaml
python scripts/run_experiment.py --config configs/ablation_xxz_10q.yaml
python scripts/run_experiment.py --config configs/ablation_xxz_12q.yaml
```

#### Scaling & XXZ Depth Expressivity Check (15 seeds: `0..14`)
```bash
python scripts/run_experiment.py --config configs/scaling_tfim.yaml
python scripts/run_experiment.py --config configs/scaling_xxz.yaml
```

#### Finite-Shot Noise Robustness & Measurement Variance Scaling (15 seeds: `0..14`)
```bash
python scripts/run_experiment.py --config configs/shot_noise_tfim_10q.yaml
python scripts/run_experiment.py --config configs/shot_noise_tfim_12q.yaml
python scripts/run_experiment.py --config configs/shot_noise_xxz_10q.yaml
python scripts/run_experiment.py --config configs/shot_noise_xxz_12q.yaml
```

#### Optional: CMA-ES Budget-Matched Comparison (15 seeds: `0..14`)
```bash
python scripts/run_experiment.py --config configs/cma_sigma_tfim_10q.yaml
python scripts/run_experiment.py --config configs/cma_sigma_tfim_12q.yaml
python scripts/run_experiment.py --config configs/cma_sigma_xxz_10q.yaml
python scripts/run_experiment.py --config configs/cma_sigma_xxz_12q.yaml
```
