# SIGMA-QGD Master Plan & Checkpoint Tracker (QIP Publication)

> **Purpose:** Persistent, single-source-of-truth project roadmap and live checkpoint tracker for full revalidation, Kaggle execution, consolidated analysis, and Springer *Quantum Information Processing* (QIP) manuscript revision.
> *(Kept permanently at workspace root—never overwritten by transient plan artifacts—and updated whenever new Kaggle results land.)*

**Last Updated:** 2026-12-09
**Overall Checkpoint Handoff:** [CHECKPOINT.md](file:///c:/Users/arjun/Downloads/mysigma/CHECKPOINT.md) *(self-contained context for new sessions/models/accounts)*
**Baseline Freeze Tag:** `baseline-freeze-v9` (`00a3313`)
**Locked Kaggle Package:** `sigma_kaggle_run.zip` *(all planned Kaggle & local runs finished)*

---

## Live Progress Dashboard

| Phase | Track | Seeds | Status | Key Outcome / Drop Location |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 0** | Baseline Git Freeze & Audit | — | **DONE** | Tagged `baseline-freeze-v9`; audited in [reports/algorithm_audit.md](file:///c:/Users/arjun/Downloads/mysigma/reports/algorithm_audit.md) |
| **Phase 1** | Standardize Baselines & Fix Bugs | — | **DONE** | Removed `H-QNG` & `SRAdam`; fixed `Diag-QNG`, `QN-SPSA`, `SPSA`, `Diag-Hessian`, `scaling`, `sensitivity`, `run_summaries` |
| **Phase 2** | Mathematical Theory Revalidation (Theories A–H) | — | **DONE** | Re-derived rigorous proofs matching `SigmaQGD` in [reports/theory_revalidation.md](file:///c:/Users/arjun/Downloads/mysigma/reports/theory_revalidation.md) |
| **Phase 3A** | LR Sweep (`lr_sweep_*`) | `1000..1014` (15) | **DONE** | Locked `OPTIMAL_LRS_BY_REGIME` in [sigma_qgd/style.py](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd/style.py); stored in [sigma_data/lr_sweep_results/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/lr_sweep_results) |
| **Phase 3B** | Sensitivity Sweep (`sensitivity_*`) | `1000..1014` (15) | **DONE** | Locked universal **`c = 0.5, lambda_reg = 0.005`** (`4/4` regimes best); figure/table generated in [figures/](file:///c:/Users/arjun/Downloads/mysigma/figures) |
| **Phase 3C** | Workspace Cleanup & Zip Rebuild | — | **DONE** | Outdated files moved to [unwanted_data/](file:///c:/Users/arjun/Downloads/mysigma/unwanted_data); junction `sigma_results` removed; zip rebuilt |
| **Phase 4A** | Main Benchmarks (`benchmark_*`) | `0..19` (20) | **DONE** | **#1 on 4/4 regimes** (`0.0078`, `0.0119`, `1.5496`, `1.9370`); consolidated figs/tables in [figures/](file:///c:/Users/arjun/Downloads/mysigma/figures) & [sigma_data/benchmark_results/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/benchmark_results) |
| **Phase 4B** | Theory Diagnostics (`diagnostics_*`, Exp B/C/D) | `0..14` (15) | **DONE** | Verified Theories A–F (`99.0%–99.9%` $\gamma_t>0$, Welford error $<10^{-15}$, XXZ 12q $21.5\times$ off-diag); stored in [sigma_data/Diagnostics/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/Diagnostics) |
| **Phase 4C** | Component & Window Ablations (`ablation_*`) | `0..14` (15) | **DONE** | Full Welford beats No-Precond (`55.51x`/`56.56x` TFIM, `1.32x` XXZ 10q), No-Mom, Sliding/EMA on TFIM (`4/4` uploaded) → `sigma_data/ablation_results/data/` |
| **Phase 4D** | Qubit & Depth Scaling (`scaling_*`) | `0..14` (15) | **DONE** | TFIM `12q`: `0.0107` vs Adam `0.1895` (`17.7x`, $p=6.1\times 10^{-5}$); XXZ depth $r=3\to 6$: `2.044 -> 1.522 Ha` → `sigma_data/scaling_results/data/` |
| **Phase 4E** | Finite-Shot Robustness (`shot_noise_*`, Theory G) | `0..14` (15) | **DONE** | All 4 regimes complete (`XXZ 12q` chunks merged, 90 rows); $M\cdot \mathrm{Var}$ holds across 4/4 regimes → [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data) |
| **Phase 4F** | CMA-ES Budget-Matched Check (`cma_sigma_*`) | `0..14` (15) | **DONE** | All 4/4 regimes complete: SIGMA beats CMA-ES on 4/4 means (`3.84x` / `5.00x` TFIM, $p=6.1\times 10^{-5}$; `1.34x` / `1.06x` XXZ) → [sigma_data/sigma_cma_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/sigma_cma_results/data) |
| **Phase 4G** | Finite-Shot Baselines (`shot_noise_baselines_*`, $M=1024$) | `0..14` (15) | **DONE** | TFIM 10q (`SIGMA 0.1334` beats `Adam 0.2194` & `AdaBelief 0.2109`, $p_{\text{Holm}}\le 0.0205$; `Diag-QNG 0.0819` at 50.8% more circuits) & XXZ 10q (`SIGMA #1`: `1.5503` vs `Diag-QNG 1.7032`, `AdaBelief 1.8470`, `Adam 1.8980`) → [sigma_data/shotnoise_benchmarks/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shotnoise_benchmarks) |
| **Phase 4H** | Molecular Chemistry VQE (`chem_*`, LiH 6q & H4 8q) | `1000..1014` & `0..19` | **DONE** | All `4/4` complete: `LiH` (`SIGMA 8/20 chem acc, beats Diag-QNG p_Holm=0.0447`), `H4` (**#1** `0.3348 Ha`, beats `Diag-QNG p_Holm=0.0012`) → [sigma_data/chemical_runs/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/chemical_runs) |
| **Phase 4I** | Targeted Extensions (`Diag-Hessian-{Abs,Sqrt}`, `6q` QFI, `H4/LiH` sens, Cross-Cov, Safeguard) | `0..19` / `0..14` | **DONE** | All `6` regimes complete (`diag_hessian_variants_summary.csv`), `6q` QFI check (`curvature_qfi_6q_summary.csv`), `chem` sens, adaptive cross-cov (`<0.71%`), safeguard (`2.0414` vs `2.0440`) → [sigma_data/revision/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/revision) |
| **Phase 5** | Regenerate Consolidated Figures & Tables + Unit Cleanup | — | **DONE** | All 10 consolidated figures + CSV/MD/TeX tables (`J=1` spin units + chemistry `Ha`) generated and synced to [figures/](file:///c:/Users/arjun/Downloads/mysigma/figures) & [QIP/figures/](file:///c:/Users/arjun/Downloads/mysigma/QIP/figures) |
| **Phase 6** | Fresh QIP Submission Polish, Math Verification & PDF Compilation | — | **DONE** | Cleaned rebuttal files from `QIP/`, corrected Fubini–Study $g_{ii}$ vs $F_{Q,ii}$, Log-OLS slopes ($b_1, b_2$), fixed-$\eta=0.2$ prose, Prop 5/6 & Thm 1 scopes; compiled [QIP/main.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.pdf) (`30` pp. total / Conclusion p. `26`) & [QIP/main_standard.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main_standard.pdf) (`24` pp. total); `audit_manuscript.py` `0` issues; `24/24` tests passing |

---

## Locked Hyperparameters & Zero-Leakage Protocol

### Seed Isolation Policy
- **Disjoint Tuning Seeds (`1000..1014`, 15 seeds):** Used **only** for `lr_sweep` and `sensitivity`. Completely disjoint from all evaluation runs.
- **Main Benchmark (`0..19`, 20 seeds):** Paired evaluation across 10 standard optimizers (`SIGMA-QGD v9.0` + 9 standard baselines).
- **Theory Diagnostics, Ablations, Scaling, Shot Noise, CMA-ES (`0..14`, 15 seeds):** Paired evaluation on unseen seeds `0..14`.

### Locked Tuned Parameters (`OPTIMAL_LRS_BY_REGIME` + Universal SIGMA-QGD Preconditioner)
- **Universal `SIGMA-QGD v9.0` Preconditioner (locked from Phase 3B Sensitivity):**
  - `multiplier (c) = 0.5` *(strictly lowest mean gap on **4/4** regimes: TFIM 10q `0.0083`, TFIM 12q `0.0106`, XXZ 10q `1.4705`, XXZ 12q `1.7167` — cutting TFIM 12q gap by `2.21x` and XXZ 12q by `0.256 Ha` vs. `c=1.0`, putting SIGMA-QGD `0.267 Ha` ahead of `Diag-QNG` on XXZ 12q).*
  - `lambda_reg = 0.005` *(universal balance verified across 4/4 regimes without per-benchmark tuning).*
- **Regime-Specific Optimal Learning Rates (locked from Phase 3A LR Sweep):**

| Optimizer | TFIM 10q | TFIM 12q | XXZ 10q | XXZ 12q | LiH 6q | H4 8q | Implementation Standard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SIGMA-QGD v9.0** | `0.1` | `0.05` | `0.1` | `0.05` | `0.1` | `0.1` | `sigma_qgd.py` (`c=0.5, lambda_reg=0.005`) |
| **Adam** | `0.1` | `0.1` | `0.05` | `0.1` | `0.1` | `0.05` | Kingma & Ba (ICLR 2015) |
| **AdaBelief** | `0.1` | `0.1` | `0.1` | `0.1` | `0.1` | `0.1` | Zhuang et al. (NeurIPS 2020) |
| **RMSProp** | `0.05` | `0.01` | `0.05` | `0.1` | `0.1` | `0.1` | Tieleman & Hinton (2012) |
| **Yogi** | `0.1` | `0.1` | `0.05` | `0.1` | `0.1` | `0.1` | Zaheer et al. (NeurIPS 2018) |
| **Diag-Hessian** | `0.1` | `0.1` | `0.05` | `0.05` | `0.1` | `0.1` | Mari et al. (PRA 2021) + LM damping |
| **Diag-QNG** | `0.1` | `0.1` | `0.05` | `0.05` | `0.1` | `0.1` | Stokes et al. (Quantum 2020) |
| **COBYLA / SPSA / QN-SPSA / CMA-ES** | N/A | N/A | N/A | N/A | N/A | N/A | Standard SciPy / Spall (1998) / Gacon et al. (2021) / `cma` |

---

## Detailed Checkpoints by Phase

### Phase 0–2: Audit, Code Standardization & Theory Alignment `[COMPLETED]`
- [x] Freeze initial baseline at `baseline-freeze-v9` (`00a3313`).
- [x] Remove non-standard `H-QNG` (`hamiltonian_qng.py`) and custom `SRAdam` from registry and configs.
- [x] Fix `DiagQNG` (`supports_lr=True`), `QNSPSA` (isolated `default_rng`, spectral SPD regularization `sqrt(F^2)+lambda*I`, `allowed_increase=0.0`), `SPSA` (isolated `default_rng`), and `DiagHessian` citation (Mari et al. 2021 + LM).
- [x] Add `"full"`, `"sliding"`, and `"ema"` window modes to `VarianceEngine` in [sigma_qgd.py](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd/optimizers/sigma_qgd.py) + `CostEvaluator.full_hessian` + batched `ShotNoiseCostEvaluator` + sparse `eigsh` in `exact_gs`.
- [x] Re-derive and align mathematical framework (`Theories A–H`) in [reports/theory_revalidation.md](file:///c:/Users/arjun/Downloads/mysigma/reports/theory_revalidation.md).
- [x] Upgrade `hessian_corr.py` (Exp B: $\Sigma_g \approx H\Sigma_\theta H^\top$ & normalized $Q_i$; Exp C: exact grouped Welford $S_{\text{within}} + S_{\text{between}}$; Exp D: descent inner product $\langle \mathbf{d}_t, \mathbf{g}_t \rangle$, $\gamma_t$, clipping rate).

### Phase 3: Disjoint Hyperparameter Locking & Workspace Hygiene `[COMPLETED]`
- [x] Run `lr_sweep_{tfim,xxz}_{10q,12q}.yaml` on Kaggle (`seed=1000..1014`), verify `525` unique rows per CSV, and archive 16 files to [sigma_data/lr_sweep_results/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/lr_sweep_results).
- [x] Fix `ParameterLogger.run_summary_csv` TFIM-overwrite bug, `resolve_optimizer_lr` override priority, `scaling.py` & `sensitivity.py` duplicate executions, and `trajectories_*.npz` merging.
- [x] Run `sensitivity_{tfim,xxz}_{10q,12q}.yaml` on Kaggle (`seed=1000..1014`) and archive outputs into [sigma_data/sensitivity_sweep_results/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/sensitivity_sweep_results).
- [x] Lock universal `multiplier = 0.5, lambda_reg = 0.005` across `style.py`, `sigma_qgd.py`, all experiment runners (incl. `scaling.py`), and all 23 downstream `configs/*.yaml`.
- [x] Generate consolidated sensitivity artifacts ([fig_sensitivity_consolidated.pdf](file:///c:/Users/arjun/Downloads/mysigma/figures/fig_sensitivity_consolidated.pdf), [table_sensitivity_consolidated.csv](file:///c:/Users/arjun/Downloads/mysigma/figures/table_sensitivity_consolidated.csv)).
- [x] Clean workspace into [unwanted_data/](file:///c:/Users/arjun/Downloads/mysigma/unwanted_data), remove `sigma_results` junction, verify tests (`21/21` main, `10/10` circuit counts, `8/8` stats), and build [sigma_kaggle_run.zip](file:///c:/Users/arjun/Downloads/mysigma/sigma_kaggle_run.zip).

---

### Phase 4: Production Kaggle Experiments `[COMPLETED — ALL PHASES 4A–4H DONE]`

#### Phase 4A — Main Benchmark (`seed = 0..19`, 20 seeds) `[COMPLETED]`
*Outcome: `SIGMA-QGD v9.0` (`c=0.5, lambda_reg=0.005`) ranked #1 lowest mean energy gap on **4/4 regimes** (`TFIM 10q: 0.0078 ± 0.0021 Ha`, `TFIM 12q: 0.0119 ± 0.0035 Ha`, `XXZ 10q: 1.5496 ± 0.7895 Ha`, `XXZ 12q: 1.9370 ± 0.7741 Ha`) using `12,200 / 14,600` circuits (`33.6%–33.7%` fewer than `Diag-QNG`'s `18,400 / 22,000`), beating all 9 baselines on TFIM 10q/12q ($p_{\text{Holm}} = 1.8\times 10^{-5}$), 8/9 on XXZ 10q (tied w/ `AdaBelief` at $1.5525$, $p_{\text{Holm}} = 0.349$), and beating `Diag-QNG` by `0.281 Ha` (`1.937` vs `2.218`) on XXZ 12q ($p_{\text{Holm}} < 0.05$ vs `COBYLA/SPSA/QN-SPSA/AdaBelief/Yogi`; $p_{\text{raw}}=0.0136$ vs `Adam`/`Diag-Hessian`).*
- [x] Run `configs/benchmark_tfim_10q.yaml` → saved in [sigma_data/benchmark_10q/TFIM/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/benchmark_10q/TFIM)
- [x] Run `configs/benchmark_tfim_12q.yaml` → saved in [sigma_data/benchmark_12q/TFIM/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/benchmark_12q/TFIM)
- [x] Run `configs/benchmark_xxz_10q.yaml` → saved in [sigma_data/benchmark_10q/XXZ/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/benchmark_10q/XXZ)
- [x] Run `configs/benchmark_xxz_12q.yaml` → saved in [sigma_data/benchmark_12q/XXZ/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/benchmark_12q/XXZ)

#### Phase 4B — Theoretical Diagnostics: Exp B, C, D (`seed = 0..14`, 15 seeds) `[COMPLETED]`
*Outcome (Empirically Verifying Theories A–F): (1) Exact grouped Welford identity (Theory B) holds to `<= 8.5e-16` relative error; within-window share at $w=20$ shifts from `99.1%` (TFIM 10q) → `92.4%` (TFIM 12q) → `79.2%` (XXZ 10q) → `54.6%` (XXZ 12q, showing `45.4%` macroscopic drift). (2) Normalized curvature $\rho(Q_i, |H_{ii}|) = 0.564 / 0.607$ and OLS $R^2 = 0.887 / 0.802$ on TFIM 10q/12q confirm Theories A & C, whereas XXZ 12q reaches `21.5x` off-diagonal Hessian coupling (`norm_Q_spearman = -0.095`), directly verifying Theory C's off-diagonal breakdown threshold. (3) Preconditioned descent remains positive on `99.0%–99.9%` of post-warmup steps (`gamma_t > 0` on `99.01%–99.88%`, `clip <= 0.10%`, `cond <= 99.0`), confirming Theories D–E even under XXZ off-diagonal coupling.*
- [x] Run `configs/diagnostics_tfim_10q.yaml` → saved in [sigma_data/Diagnostics/TFIM_10q_12q/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/Diagnostics/TFIM_10q_12q)
- [x] Run `configs/diagnostics_tfim_12q.yaml` → saved in [sigma_data/Diagnostics/TFIM_10q_12q/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/Diagnostics/TFIM_10q_12q)
- [x] Run `configs/diagnostics_xxz_10q.yaml` → saved in [sigma_data/Diagnostics/XXZ_10q_12q/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/Diagnostics/XXZ_10q_12q)
- [x] Run `configs/diagnostics_xxz_12q.yaml` → saved in [sigma_data/Diagnostics/XXZ_10q_12q/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/Diagnostics/XXZ_10q_12q)

#### Phase 4C — Component, Window & EMA Ablations (`seed = 0..14`, 15 seeds) `[COMPLETED]`
*Outcome: Removing preconditioning degrades gap by `55.51x`/`56.56x` on TFIM 10q/12q ($p_{\text{Holm}}=0.000488$) and `1.32x` on XXZ 10q ($p_{\text{Holm}}=0.000488$); removing momentum degrades TFIM by `60.06x`/`49.82x`. Sliding windows (`w=10/20/30`) and EMA (`w=20`) hurt significantly on TFIM (`2.02x–10.05x`), while on XXZ (with `45.4%` macroscopic drift) differences from Full Welford are statistically indistinguishable ($p_{\text{Holm}} \ge 0.333$), validating Full Welford as the single universal default.*
- [x] Run `configs/ablation_tfim_10q.yaml` → saved in [sigma_data/ablation_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/ablation_results/data)
- [x] Run `configs/ablation_tfim_12q.yaml` → saved in [sigma_data/ablation_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/ablation_results/data)
- [x] Run `configs/ablation_xxz_10q.yaml` → saved in [sigma_data/ablation_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/ablation_results/data)
- [x] Run `configs/ablation_xxz_12q.yaml` → saved in [sigma_data/ablation_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/ablation_results/data)

#### Phase 4D — System Size & Depth Scaling (`seed = 0..14`, 15 seeds) `[COMPLETED]`
*Outcome: On TFIM ($r=3$), SIGMA-QGD stays nearly flat from $n=6\to 12$ (`0.0098 -> 0.0059 -> 0.0079 -> 0.0107 Ha`) while Adam diverges (`0.0259 -> 0.1895 Ha`, `17.7x` worse at 12q, $p=6.1\times 10^{-5}, d=-1.831$). Doubling XXZ 12q ansatz depth $r=3\to 6$ drops SIGMA-QGD gap from `2.0440` to `1.5218 Ha` (`0.522 Ha` gain, still beating Adam `1.9855 Ha`), confirming the ~1.5–2.0 Ha floor is an ansatz-expressivity ceiling.*
- [x] Run `configs/scaling_tfim.yaml` → saved in [sigma_data/scaling_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/scaling_results/data)
- [x] Run `configs/scaling_xxz.yaml` → saved in [sigma_data/scaling_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/scaling_results/data)

#### Phase 4E — Finite-Shot Noise Robustness (`seed = 0..14`, 15 seeds) `[COMPLETED]`
*Outcome: All 4 regimes (`TFIM 10q/12q`, `XXZ 10q/12q`) complete after merging 3 parallel `XXZ 12q` chunks (`90` rows, seeds `0..14`). On TFIM, exact gap decreases monotonically with $M$ (`100 -> 10000`: `0.4841 -> 0.0355` at 10q, `0.5885 -> 0.0391` at 12q). On XXZ 10q/12q at $M=10000$, SIGMA-QGD reaches `1.3483` / `1.6992 Ha` (even lower than noiseless `1.4246` / `2.0440` due to stochastic noise escaping local plateaus). Theory G scaling $M \cdot \mathrm{Var} \approx \text{const}$ holds across 4/4 regimes (`17.06–18.69` TFIM 10q, `21.18–25.87` TFIM 12q, `20.49–22.99` XXZ 10q, `24.14–29.81` XXZ 12q).*
- [x] Run `configs/shot_noise_tfim_10q.yaml` → saved in [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)
- [x] Run `configs/shot_noise_tfim_12q.yaml` → saved in [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)
- [x] Run `configs/shot_noise_xxz_10q.yaml` → saved in [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)
- [x] Run parallel chunks `configs/shot_noise_xxz_12q_p{1,2,3}.yaml` → merged via `scripts/merge_shot_noise.py` → [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)

#### Phase 4F — CMA-ES Budget-Matched Comparison (`seed = 0..14`, 15 seeds) `[COMPLETED]`
*Outcome (`M=1024` shots, budget-matched): SIGMA-QGD beats CMA-ES on all 4/4 regimes (`TFIM 10q`: `0.1334 vs 0.5119 Ha`, `3.84x`, $p=6.10\times 10^{-5}$; `TFIM 12q`: `0.1367 vs 0.6829 Ha`, `5.00x`, $p=6.10\times 10^{-5}$; `XXZ 10q`: `1.5503 vs 2.0751 Ha`, `1.34x`, $p=0.0181$; `XXZ 12q`: `2.1581 vs 2.2944 Ha`, `1.06x`, $p=0.6387$).*
- [x] Run `configs/cma_sigma_{tfim_10q,tfim_12q,xxz_10q,xxz_12q}.yaml` → saved in [sigma_data/sigma_cma_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/sigma_cma_results/data)

#### Phase 4G — Finite-Shot Baseline Comparison (`M=1024` shots, `seed = 0..14`) `[COMPLETED]`
*Outcome: On `TFIM 10q` (`M=1024`), `SIGMA-QGD v9.0` (`0.1334 ± 0.0319 Ha`, `12,200` circuits) significantly outperforms budget-matched `Adam` (`0.2194 ± 0.0945`, $p_{\text{Holm}}=0.0128$) and `AdaBelief` (`0.2109 ± 0.0969`, $p_{\text{Holm}}=0.0205$), while `Diag-QNG` reaches `0.0819 ± 0.0664 Ha` by spending `18,400` circuits (`+50.8%` more shots, $p_{\text{Holm}}=0.0302$). On `XXZ 10q` (`M=1024`), `SIGMA-QGD v9.0` wins **#1 overall** (`1.5503 ± 0.5787 Ha`, `12,200` circuits) vs `Diag-QNG` (`1.7032`, `18,400` circuits, $p_{\text{Holm}}=0.6788$), `AdaBelief` (`1.8470`, $p_{\text{Holm}}=0.1892$), and `Adam` (`1.8980`, $p_{\text{raw}}=0.0181, p_{\text{Holm}}=0.0542$).*
- [x] Run `configs/shot_noise_baselines_tfim_10q.yaml` → saved in [sigma_data/shotnoise_benchmarks/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shotnoise_benchmarks) & [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)
- [x] Run `configs/shot_noise_baselines_xxz_10q.yaml` → saved in [sigma_data/shotnoise_benchmarks/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shotnoise_benchmarks) & [sigma_data/shot_noise_results/data/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/shot_noise_results/data)

#### Phase 4H — Molecular Chemistry VQE Track (`LiH` 6q & `H4` 8q) `[COMPLETED — 4/4 DONE]`
*Outcome:*
- *`LiH (6q)` LR sweep (`1000..1014`):* all 7 methods chose `lr=0.1`; `SIGMA-QGD v9.0` #1 (`0.0613 ± 0.0709 Ha`).
- *`LiH (6q)` Benchmark (`0..19`, 20 seeds, 10 optimizers):* `Diag-Hessian` `0.0798 ± 0.0724` and `SIGMA-QGD v9.0` `0.0969 ± 0.0934` are statistically tied ($p_{\text{Holm}}=1.0$), with `SIGMA-QGD v9.0` achieving the **highest chemical-accuracy rate (`8/20 = 40%` < 1.6 mHa, min `0.0002 Ha`)** vs `AdaBelief` (`6/20`, `0.1077`), `Diag-Hessian`/`Adam` (`4/20`), `Yogi` (`2/20`, `0.1381`), and `Diag-QNG` (`0/20`, `0.1625`, beaten significantly by SIGMA at $p_{\text{Holm}}=0.0447, d=-0.680$ with `33.9%` fewer circuits).
- *`H4 (8q)` LR sweep (`1000..1014`):* `SIGMA-QGD v9.0` **#1 by wide margin** (`0.2623 ± 0.2134 Ha` at `lr=0.1`); `Adam` selected `0.05`. Locked `("h4", 8)` into [sigma_qgd/style.py](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd/style.py).
- *`H4 (8q)` Benchmark (`0..19`, 20 seeds, 10 optimizers):* `SIGMA-QGD v9.0` ranked **#1 overall** (`0.3348 ± 0.2684 Ha`, `9,800` circuits) vs `Diag-Hessian 0.3445`, `AdaBelief 0.3773`, `RMSProp 0.3947`, `Adam 0.4279`, `Yogi 0.4315`, `COBYLA 0.6533` ($p_{\text{Holm}}=0.0029$), `Diag-QNG 0.7449` (`14,800` circuits, $p_{\text{Holm}}=0.0012, d=-1.199$), `QN-SPSA 1.1489` ($p_{\text{Holm}}=8.0\times 10^{-5}$), and `SPSA 2.1558` ($p_{\text{Holm}}=1.8\times 10^{-5}$).
- [x] Run `configs/lr_sweep_chem_lih.yaml` → saved in [sigma_data/chemical_runs/lr_sweep_Lih/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/chemical_runs/lr_sweep_Lih)
- [x] Run `configs/benchmark_chem_lih.yaml` → saved in [sigma_data/chemical_runs/LiH_run/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/chemical_runs/LiH_run)
- [x] Run `configs/lr_sweep_chem_h4.yaml` → saved in [sigma_data/chemical_runs/H4_lr_sweep/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/chemical_runs/H4_lr_sweep)
- [x] Run `configs/benchmark_chem_h4.yaml` → saved in [sigma_data/chemical_runs/H4_run/](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/chemical_runs/H4_run)

---

### Phase 5: Consolidated Analysis & Figure/Table Generation `[COMPLETED]`
- [x] Verify completed consolidated generators support subfolder/flat inputs cleanly and reflect updated 10-optimizer baseline set (no `H-QNG`/`SRAdam`, updated `(c=0.5, lambda_reg=0.005)`):
  - [x] `scripts/generate_consolidated_lr_sweep.py` *(15-seed LR sweep figure + tables generated)*
  - [x] `scripts/generate_consolidated_sensitivity.py` *(updated & verified)*
  - [x] `scripts/generate_consolidated_benchmark.py` → outputs to `sigma_data/benchmark_results/` & `figures/` *(vector convergence + boxplots + Pareto + tables generated)*
  - [x] `scripts/generate_consolidated_hessian.py` → outputs to `sigma_data/hessian_results/`, `sigma_data/Diagnostics/`, & `figures/` *(3-panel Exp B+C+D figure + tables generated)*
  - [x] `scripts/generate_consolidated_ablation.py` → generated `figures/fig_ablation_consolidated.{png,pdf}` & tables *(4/4 complete)*
  - [x] `scripts/generate_consolidated_scaling.py` → generated `figures/fig_scaling_consolidated.{png,pdf}` & tables *(2/2 complete)*
  - [x] `scripts/generate_consolidated_shot_cma.py` → generated `figures/fig_shot_noise_cma_consolidated.{png,pdf}` & 4-part unified tables *(4/4 Shot-Noise + 4/4 CMA + 2/2 Shot Baselines + 4/4 Variance Scaling)*
  - [x] `scripts/generate_consolidated_chemistry.py` → generated `figures/fig_chemistry_consolidated.{png,pdf}` & tables *(`LiH 6q` + `H4 8q` complete)*
- [x] Copied all 10 final regenerated PDF/PNG figures into [QIP/figures/](file:///c:/Users/arjun/Downloads/mysigma/QIP/figures).

### Phase 6: Fresh QIP Submission Polish, Audit & Final Package `[COMPLETED]`
- [x] Removed revision rebuttal files (`RESPONSE_TO_REVIEWERS.md`, `response_to_reviewers.*`) from `QIP/` so the directory is strictly a clean fresh initial journal submission.
- [x] Updated [QIP/main.tex](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.tex), [QIP/main_standard.tex](file:///c:/Users/arjun/Downloads/mysigma/QIP/main_standard.tex), [QIP/references.bib](file:///c:/Users/arjun/Downloads/mysigma/QIP/references.bib), and [QIP/README_QIP.md](file:///c:/Users/arjun/Downloads/mysigma/QIP/README_QIP.md):
  - [x] Unified acronym expansion (*Stochastic Iterative Gradient-variance Momentum Accumulation for Quantum Gradient Descent*), Algorithm 1 (`c=0.5, lambda_reg=0.005`), and Nomenclature table.
  - [x] Theoretical section presents Propositions 1–6, Theorem 1 (explicit conditional deterministic scope + minimum/quantile negative-margin audit + zero-extra-circuit classical descent safeguard), and Corollaries 1–2 (exact $S_{\text{within}}+S_{\text{between}}$, adaptive cross-covariance $C_{\mathrm{adapt},i}(t)$, and post-warmup scale equivariance).
  - [x] Spin-chain results standardized to coupling units ($J=1$ / $J_{xy}=1$), Hartree (`Ha`/`mHa`) strictly reserved for molecular chemistry (`LiH`, `H4`), and AI clichés / inline prose multipliers / stacked percentage ranges removed.
- [x] Corrected QFI ($F_{Q,ij}$) vs. Fubini–Study metric ($g_{ij}=\frac{1}{4}F_{Q,ij}$), verified the $\pi$-shift identity on $R_Y$-CNOT circuits (`max |g_ii_shift - g_ii_fd| = 2.87e-11`), explained XXZ 12q $\rho=-0.0955$ vs Log-OLS $R^2=0.6354$ via [extract_log_ols_stats.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/extract_log_ols_stats.py) ($b_1=-0.6903$, $b_2=+0.9743$), fixed $\eta=0.2$ interpretation and XXZ table header `($J_{xy}=1$)`, removed inaccurate `"Hartree--Fock-aligned"` wording, and refined Prop 5 (raw/unclipped scope), Prop 6 (conditional vs fixed-rate implementation), Thm 1 (stationarity vs $E_0$), baseline $\lambda_{\text{reg}}$ disclosures, and `references.bib`.
- [x] Compiled [QIP/main.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.pdf) (**30 pages total**, Section 7 Conclusion on **page 26**) and [QIP/main_standard.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main_standard.pdf) (**24 pages total**, Section 7 Conclusion on **page 21**) via 4-pass MiKTeX (`pdflatex -> bibtex -> pdflatex -> pdflatex`) with zero undefined references/citations or `???` BibTeX entries (pre-edit backup stored in `unwanted_data/pre_math_revision_backup/`).
- [x] Verified style/unit audit (`audit_manuscript.py`: `Total issues flagged: 0`) and full unit/integration test suite (`scripts/run_tests.py`: `24/24 tests passed`).

---

## Execution Status (All Experiments Complete — Zero Pending Runs)
- **All Kaggle and local production experiments (Phases 3–4I) are complete.** No further simulation runs are queued.
- For complete handoff instructions (file map, locked hyperparameters, verified numbers, verification commands, and remaining Git/portal submission steps) for any new model, session, or account, see **[CHECKPOINT.md](file:///c:/Users/arjun/Downloads/mysigma/CHECKPOINT.md)**.
