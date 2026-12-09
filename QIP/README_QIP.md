# Quantum Information Processing (QIP) Submission Package

This directory (`QIP/`) contains the self-contained manuscript and figure package formatted for **Quantum Information Processing** (Springer Nature, Journal no. `11128`, ISSN: `1570-0755` / `1573-1332`).

- Official Journal Portal: [https://link.springer.com/journal/11128](https://link.springer.com/journal/11128)
- Public Code & Data Repository: [https://github.com/Arjun-E-Naik/SIGMA-QGD](https://github.com/Arjun-E-Naik/SIGMA-QGD)

---

## 1. Directory Structure

```text
QIP/
├── main.tex                    # Official Springer Nature class (sn-jnl) manuscript
├── main_standard.tex           # Standard LaTeX article version
├── sn-jnl.cls                  # Springer Nature document class
├── sn-mathphys.bst             # Springer Nature Physical Sciences BibTeX style
├── references.bib              # Complete BibTeX bibliography with DOIs & URLs
├── figures/                    # Vector PDF and 300+ DPI PNG figures
│   ├── fig_ablation_consolidated.pdf / .png
│   ├── fig_benchmark_boxplots_consolidated.pdf / .png
│   ├── fig_benchmark_convergence_consolidated.pdf / .png
│   ├── fig_benchmark_efficiency_consolidated.pdf / .png
│   ├── fig_chemistry_consolidated.pdf / .png
│   ├── fig_hessian_correlation_consolidated.pdf / .png
│   ├── fig_lr_sweep_consolidated.pdf / .png
│   ├── fig_scaling_consolidated.pdf / .png
│   ├── fig_sensitivity_consolidated.pdf / .png
│   └── fig_shot_noise_cma_consolidated.pdf / .png
└── README_QIP.md               # This submission guide
```

---

## 2. Summary of Theoretical Results in the Manuscript

| Item | Manuscript Title | Statement Summary |
| :--- | :--- | :--- |
| **Proposition 1** | Trajectory Covariance--Hessian Matrix Identity | $\Sigma_g = H\Sigma_\theta H^\top + H\Sigma_{\theta r} + \Sigma_{r\theta} H^\top + \Sigma_r$ with spectral bound and off-diagonal coupling counterexample. |
| **Proposition 2** | Exact Full-History Welford Decomposition | Algebraic partitioning $(t-1)\hat{\sigma}_{\text{full},i}^2(t) = S_{\text{within},i} + S_{\text{between},i}$ separating local dispersion from macroscopic drift. |
| **Corollary 1** | Coordinate Curvature Residual Bound | Residual bound retaining $|H_{ii}(\boldsymbol{\theta}^*)|$ with Bessel factor $w/(w-1)$ and dimensionless off-diagonal coupling threshold $\rho_i$. |
| **Proposition 3** | Unified Preconditioner Boundedness | Uniform bounds $F_{\min} I \preceq D_t \preceq F_{\max} I$ with $F_{\min} \equiv \min(1, \lambda_{\text{reg}})$ and $F_{\max} \equiv \max(1, 2cG_{\max}^2 + \lambda_{\text{reg}})$. |
| **Proposition 4** | Exact Descent Criterion and Margin Condition | Necessary and sufficient descent condition incorporating clipping factor $\alpha_t$ and descent margin factor $\gamma_t$. |
| **Theorem 1** | Conditional Deterministic Stationarity Rate | $\min_{1 \le t \le T} \|\nabla E(\boldsymbol{\theta}_{t-1})\|_2^2 = \mathcal{O}(1/T)$ under $L_g$-smoothness, uniform margin $\gamma_0 > 0$, and small step bound. |
| **Proposition 5** | Finite-Shot Sample-Variance Decomposition Under Adaptive Coupling | Exact filtration decomposition splitting raw/unclipped noisy variance into trajectory variance, $\mathcal{O}(M^{-1})$ measurement variance, and causal adaptive cross-covariance $\mathcal{C}_{\text{adapt},i}(t)$ (with non-adaptive Corollary 2). |
| **Proposition 6** | Conditional Post-Warmup Hamiltonian Scale Equivariance | Conditional post-warmup parameter invariance under $H \mapsto aH$ with $\lambda'_{\text{reg}} = a^2\lambda_{\text{reg}}$, scaled clipping threshold, warmup rate $\eta'_{\text{warm}} = \eta_0/a$, and active rate $\eta'_0 = a\eta_0$ (contrasted with fixed-rate implementation). |
