# SIGMA-QGD Project Checkpoint & Session Handoff

> **Purpose:** Self-contained overall checkpoint for any new AI model, session, or account opening `c:\Users\arjun\Downloads\mysigma`. Read this file first together with [MASTER_PLAN.md](file:///c:/Users/arjun/Downloads/mysigma/MASTER_PLAN.md) and [QIP/README_QIP.md](file:///c:/Users/arjun/Downloads/mysigma/QIP/README_QIP.md) to inherit the complete project context without re-running finished experiments.

**Checkpoint Timestamp:** `2026-12-09`  
**Target Venue:** *Quantum Information Processing* (Springer Nature, Journal no. `11128`) — **Fresh Initial Submission**  
**Manuscript Title:** *SIGMA-QGD: Full-History Gradient-Variance Preconditioning for Variational Quantum Eigensolvers Without Quantum Metric Overhead*  
**Authors:** Arjun E. Naik (ORCID: `0009-0001-0681-5396`), Jitendra Tembhurne (IIIT Nagpur, India)  
**Overall Project Status:** **COMPLETE & SUBMISSION-READY** (all simulations, diagnostics, consolidated figures/tables, unit tests, style audits, and Springer QIP PDFs are finished; zero pending Kaggle or local experiment runs remain).

---

## 1. Current State Summary (What Is Already Done)

1. **Optimizer & Codebase (`sigma_qgd/`):**
   - Implemented and standardized `SIGMA-QGD v9.0` (*Stochastic Iterative Gradient-variance Momentum Accumulation for Quantum Gradient Descent*) in [sigma_qgd.py](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd/optimizers/sigma_qgd.py), using clipped parameter-shift gradients, online Bessel-corrected full-history Welford variance, bias-corrected momentum, and diagonal preconditioning $F_i(t) = c\widehat{\sigma}_i^2(t) + \lambda_{\mathrm{reg}}$ with universal locked parameters **`c = 0.5`** and **`lambda_reg = 0.005`** ([style.py](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd/style.py)).
   - Standardized the 10-optimizer benchmark suite (`SIGMA-QGD v9.0`, `Adam`, `AdaBelief`, `RMSProp`, `Yogi`, `Diag-Hessian`, `Diag-QNG`, `COBYLA`, `SPSA`, `QN-SPSA`) plus budget-matched `CMA-ES` and positive-definite diagonal Hessian variants (`Diag-Hessian-Abs` using $|H_{ii}|+\lambda$, `Diag-Hessian-Sqrt` using $\sqrt{H_{ii}^2+\lambda^2}$). Non-standard `H-QNG` and `SRAdam` were permanently removed.
   - Circuit budget per step (`2p + 1` with unshifted energy tracking for SIGMA-QGD and `Diag-Hessian*`, vs `3p + 2` for `Diag-QNG`) is verified by [test_circuit_counts.py](file:///c:/Users/arjun/Downloads/mysigma/tests/test_circuit_counts.py).

2. **All Experimental Campaigns (`sigma_data/`) — 100% Finished:**
   - **Disjoint Hyperparameter Tuning (`seeds 1000..1014`, 15 seeds):**
     - `lr_sweep` across all 6 Hamiltonians (`TFIM 10q/12q`, `XXZ 10q/12q`, `LiH 6q`, `H4 8q`) plus extended $\eta=0.2$ and `Diag-Hessian-{Abs,Sqrt}` LR sweeps (`sigma_data/lr_sweep_results/`, `sigma_data/chemical_runs/`, `sigma_data/revision/`).
     - `sensitivity` sweeps over $(c, \lambda_{\mathrm{reg}})$ on all 4 spin chains (`seeds 1000..1014`) and both chemistry Hamiltonians (`seeds 1000..1009`), confirming $(c=0.5, \lambda_{\mathrm{reg}}=0.005)$ (`sigma_data/sensitivity_sweep_results/`, `sigma_data/revision/`).
   - **20-Seed Main Benchmarks (`seeds 0..19`, 10 optimizers across 6 regimes):**
     - `TFIM 10q` ($J=1$): SIGMA-QGD mean gap **`0.0078 ± 0.0021`** (`sigma_data/benchmark_10q/TFIM/`).
     - `TFIM 12q` ($J=1$): SIGMA-QGD mean gap **`0.0119 ± 0.0035`** (`sigma_data/benchmark_12q/TFIM/`).
     - `XXZ 10q` ($J_{xy}=1$): SIGMA-QGD mean gap **`1.5496 ± 0.7895`** (`sigma_data/benchmark_10q/XXZ/`).
     - `XXZ 12q` ($J_{xy}=1$): SIGMA-QGD mean gap **`1.9370 ± 0.7741`** (`sigma_data/benchmark_12q/XXZ/`).
     - `LiH 6q` (STO-3G, $\mathrm{Ha}$): SIGMA-QGD **`0.0969 ± 0.0934 Ha`** with **`8/20`** chemical accuracy ($< 1.6\text{ mHa}$), vs `Diag-Hessian` `0.0798 ± 0.0724 Ha` (`4/20`, $p_{\mathrm{Holm}}=1.0$) (`sigma_data/chemical_runs/LiH_run/`).
     - `H4 8q` (linear STO-3G, $\mathrm{Ha}$): SIGMA-QGD **`0.3348 ± 0.2684 Ha`** (**#1** mean, vs `Diag-Hessian 0.3445`, `Diag-QNG 0.7449` at $p_{\mathrm{Holm}}=0.0012$) (`sigma_data/chemical_runs/H4_run/`).
   - **Positive-Definite Diagonal Hessian Comparisons (`seeds 0..19`, 6 regimes):**
     - Completed `Diag-Hessian-Abs` and `Diag-Hessian-Sqrt` across all 6 regimes (`sigma_data/revision/diag_hessian_variants_summary.csv`): SIGMA-QGD outperforms positive-part, $|H_{ii}|+\lambda$, and $\sqrt{H_{ii}^2+\lambda^2}$ significantly on `TFIM 10q/12q` ($p_{\mathrm{Holm}} = 5.72\times 10^{-6}$) and `XXZ 10q` ($p_{\mathrm{Holm}} \le 0.0215$).
   - **Theory Diagnostics, 6q Curvature/Fubini–Study, Safeguard & Margins (`sigma_data/Diagnostics/`, `sigma_data/revision/`):**
     - Exact grouped Welford decomposition error $\le 8.50 \times 10^{-16}$.
     - Curvature alignment $\rho(Q_i, |H_{ii}|)$: positive on `TFIM 10q` (`0.5639`), `TFIM 12q` (`0.6066`), and `XXZ 10q` (`0.3136`), breaking down on `XXZ 12q` (`-0.0955`) under strong off-diagonal Hessian coupling. Log-OLS (`scripts/extract_log_ols_stats.py`, [log_ols_slope_summary.csv](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/revision/log_ols_slope_summary.csv)) shows XXZ 12q $R^2=0.6354 \pm 0.0722$ comes from trajectory contraction ($b_2 = +0.9743 \pm 0.0929$) while partial curvature slope turns negative ($b_1 = -0.6903 \pm 0.3116$, `14/15` seeds negative).
     - 6-qubit validation ([verify_6q_curvature_qfi.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/verify_6q_curvature_qfi.py), `curvature_qfi_6q_summary.csv`): $Q_i$ correlates positively with both $|H_{ii}|$ (`0.4212` TFIM, `0.3805` XXZ Pearson) and $H_{ii}^2$ (`0.4083` TFIM, `0.3878` XXZ Pearson), while diagonal Fubini–Study metric $g_{ii} = \frac{1}{4}F_{Q,ii} \equiv 0.25$ ($F_{Q,ii} \equiv 1.0$) identically on real-amplitude $R_Y$-CNOT manifolds.
     - Negative-margin quantiles ([negative_margins_summary.csv](file:///c:/Users/arjun/Downloads/mysigma/sigma_data/revision/negative_margins_summary.csv)): $\gamma_t > 0$ holds on `99.01%–99.88%` of steps (`max_neg_streak <= 3`); a zero-extra-circuit classical descent safeguard on `XXZ 12q` gives `2.0414` vs canonical `2.0440` ($J_{xy}=1$ units).
   - **Ablations, Scaling, Finite-Shot, CMA-ES, & Adaptive Cross-Covariance:**
     - `ablation_results/data/` (`4/4` regimes, `15` seeds): Full Welford + preconditioning + momentum validated.
     - `scaling_results/data/` (`TFIM` `6..12q` $r=3$, `XXZ` depth $r=3 \to 6$).
     - `shot_noise_results/data/` & `shotnoise_benchmarks/` (`4/4` shot sweeps merged + $M=1024$ baselines on `TFIM 10q` & `XXZ 10q`).
     - `sigma_cma_results/data/` (`4/4` budget-matched CMA-ES comparisons at $M=1024$).
     - `adaptive_crosscov_summary_rev_crosscov_{tfim,xxz}_10q.csv`: directly measures adaptive trajectory–noise cross-covariance $C_{\mathrm{adapt},i}(t)$ across `100..10000` shots (fractional contribution $< 0.71\%$ on TFIM 10q and $< 0.48\%$ on XXZ 10q; identity check error $\le 1.11 \times 10^{-16}$).

3. **Consolidated Figures, Tables & Compiled Manuscripts:**
   - All 10 consolidated figures + CSV/MD/LaTeX tables live in [figures/](file:///c:/Users/arjun/Downloads/mysigma/figures) and synced into [QIP/figures/](file:///c:/Users/arjun/Downloads/mysigma/QIP/figures).
   - Clean Springer QIP manuscripts compiled via 4-pass MiKTeX (`pdflatex -> bibtex -> pdflatex -> pdflatex`):
     - [QIP/main.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.pdf): **30 pages total** (`1,393,863` bytes; Section 7 Conclusion on **page 26**, under the 30-page body limit excluding References).
     - [QIP/main_standard.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main_standard.pdf): **24 pages total** (`1,264,190` bytes; Section 7 Conclusion on **page 21**).
     - Zero undefined references/citations and zero `???` entries in `.bbl` (pre-revision snapshots saved in `unwanted_data/pre_math_revision_backup/`).

---

## 2. Critical Rules & User Decisions (DO NOT VIOLATE IN FUTURE SESSIONS)

1. **Fresh Initial Submission Framing ONLY:**
   - The user explicitly confirmed this is a **fresh initial submission** to Springer QIP (`RESPONSE_TO_REVIEWERS.md` and `QIP/response_to_reviewers.*` were intentionally deleted).
   - **Never** add rebuttal language, AI-review-reactive phrases (`"unlike earlier claims"`, `"revalidated"`, `"exp b/c/d"`, `"theories a–h"`), or AI clichés in `.tex` prose.
2. **Canonical Acronym Expansion:**
   - Always expand **SIGMA-QGD** as: *Stochastic Iterative Gradient-variance Momentum Accumulation for Quantum Gradient Descent* (never the old `"Sampled Iterative Gradient Moment Adaptation..."` phrasing).
3. **Strict Physical Units Policy:**
   - Spin chains (`TFIM` $J=1$, `XXZ` $J_{xy}=1$) MUST use dimensionless / coupling units ($J=1$ / $J_{xy}=1$), **never** Hartree (`Ha` / `mHa`).
   - Hartree (`Ha` / `mHa`) applies **exclusively** to molecular Hamiltonians (`LiH 6q`, linear `H4 8q`).
4. **Prose Style & Length Discipline:**
   - Avoid inline multiplier expressions (`21.5x`, `55.5×`) and stacked hyphenated percentage ranges (`99.01%–99.88%`) in body prose.
   - Keep `QIP/main.pdf` body + Declarations strictly **$\le 30$ pages excluding References**.
   - Preserve all careful theoretical framing: Propositions 1–6, Theorem 1 (conditional deterministic scope + negative-margin audit), Corollaries 1–2, exact Proposition 5 cross-covariance term $C_{\mathrm{adapt},i}(t)$, and post-warmup Proposition 6 scale equivariance.

---

## 3. Repository Map & Key Verification Commands

| Area | Key Paths |
| :--- | :--- |
| **Core Package** | [sigma_qgd/](file:///c:/Users/arjun/Downloads/mysigma/sigma_qgd) (`optimizers/`, `problems/`, `experiments/`, `core/`, `style.py`) |
| **Configs** | [configs/](file:///c:/Users/arjun/Downloads/mysigma/configs) (`benchmark_*.yaml`, `lr_sweep_*.yaml`, `sensitivity_*.yaml`, `diagnostics_*.yaml`, `ablation_*.yaml`, `scaling_*.yaml`, `shot_noise_*.yaml`, `cma_sigma_*.yaml`, `rev_*.yaml`) |
| **Consolidated Scripts** | [scripts/generate_consolidated_*.py](file:///c:/Users/arjun/Downloads/mysigma/scripts) (`ablation`, `benchmark`, `chemistry`, `hessian`, `lr_sweep`, `scaling`, `sensitivity`, `shot_cma`) |
| **Audit & Diagnostics** | [scripts/audit_manuscript.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/audit_manuscript.py), [scripts/run_tests.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/run_tests.py), [scripts/verify_6q_curvature_qfi.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/verify_6q_curvature_qfi.py), [scripts/extract_negative_margins.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/extract_negative_margins.py), [scripts/analyze_revision_diag_bench.py](file:///c:/Users/arjun/Downloads/mysigma/scripts/analyze_revision_diag_bench.py) |
| **QIP Submission** | [QIP/main.tex](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.tex), [QIP/main_standard.tex](file:///c:/Users/arjun/Downloads/mysigma/QIP/main_standard.tex), [QIP/references.bib](file:///c:/Users/arjun/Downloads/mysigma/QIP/references.bib), [QIP/sn-jnl.cls](file:///c:/Users/arjun/Downloads/mysigma/QIP/sn-jnl.cls), [QIP/sn-mathphys.bst](file:///c:/Users/arjun/Downloads/mysigma/QIP/sn-mathphys.bst), [QIP/figures/](file:///c:/Users/arjun/Downloads/mysigma/QIP/figures) |
| **Reports & Plans** | [MASTER_PLAN.md](file:///c:/Users/arjun/Downloads/mysigma/MASTER_PLAN.md), [reports/algorithm_audit.md](file:///c:/Users/arjun/Downloads/mysigma/reports/algorithm_audit.md), [reports/experimental_protocol.md](file:///c:/Users/arjun/Downloads/mysigma/reports/experimental_protocol.md), [reports/theory_revalidation.md](file:///c:/Users/arjun/Downloads/mysigma/reports/theory_revalidation.md) |
| **Legacy Archive** | [unwanted_data/](file:///c:/Users/arjun/Downloads/mysigma/unwanted_data) (archived old scripts/data/drafts — do not cite or include in builds) |

### Standard Verification Commands (PowerShell 5.1, run from `c:\Users\arjun\Downloads\mysigma`)
```powershell
# 1. Verify manuscript prose, units, and banned-phrase audit (must print "Total issues flagged: 0")
.venv\Scripts\python.exe scripts\audit_manuscript.py

# 2. Verify full Python unit & integration suite (24/24 tests passing)
.venv\Scripts\python.exe scripts\run_tests.py

# 3. 4-pass MiKTeX compile for Springer QIP manuscript + standard article build
Push-Location QIP
pdflatex -interaction=nonstopmode main.tex > $null; bibtex main; pdflatex -interaction=nonstopmode main.tex > $null; pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main_standard.tex > $null; bibtex main_standard; pdflatex -interaction=nonstopmode main_standard.tex > $null; pdflatex -interaction=nonstopmode main_standard.tex
Pop-Location
```

---

## 4. What Remains for Submission / Optional Cleanups

- **Git Repository State:** Many modified/untracked files (`MASTER_PLAN.md`, `CHECKPOINT.md`, `QIP/*`, `figures/*`, `configs/*`, `scripts/*`, `sigma_data/*`) are currently in the working tree relative to commit `00a3313` (`HEAD`). When ready to publish the repository snapshot referenced in the paper (`github.com/Arjun-E-Naik/SIGMA-QGD`), stage, commit, and push cleanly (verify `.gitignore` excludes build/cache clutter as intended).
- **Journal Portal Upload (`QIP/`):** Submit [QIP/main.tex](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.tex), [QIP/sn-jnl.cls](file:///c:/Users/arjun/Downloads/mysigma/QIP/sn-jnl.cls), [QIP/sn-mathphys.bst](file:///c:/Users/arjun/Downloads/mysigma/QIP/sn-mathphys.bst), [QIP/references.bib](file:///c:/Users/arjun/Downloads/mysigma/QIP/references.bib), the `QIP/figures/` files, and compiled [QIP/main.pdf](file:///c:/Users/arjun/Downloads/mysigma/QIP/main.pdf) to Springer Nature *Quantum Information Processing*.
- **No pending code or experiment work remains** unless post-submission peer review requests new experiments later.
