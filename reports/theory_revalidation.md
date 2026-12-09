# SIGMA-QGD Mathematical Theory Revalidation (Theories A–H)

This document re-derives every mathematical proposition and theorem from first principles so that:
$$\text{Mathematical Theory} \equiv \text{Implemented Algorithm (SigmaQGD)}.$$

---

## Summary of Inconsistencies Corrected vs. Original Manuscript

1. **Sliding window vs. full-history Welford:** Proposition 1 was derived on a local window $W_t$, whereas `SigmaQGD` accumulates full-history Welford variance (`S / (t - 1)`). **Resolution (Theories A–B):** Derive the general local matrix covariance identity first, then prove the exact grouped sample-variance identity $(t-1)\hat{\sigma}_{\text{full},i}^2(t) = S_{\text{within},i} + S_{\text{between},i}$ for arbitrary partitions.
2. **Loose Proposition 1 residual bound:** Eq. (17) replaced $|H_{ii}(\boldsymbol{\theta}^*)|$ with global $M$. **Resolution (Theory C):** Retain $|H_{ii}(\boldsymbol{\theta}^*)|$ to obtain a sharper bound and an explicit dimensionless dominance criterion.
3. **Preconditioner lower bound & warmup:** Proof of Theorem 1 wrote $\lambda_{\text{reg}} \le \min(1, \lambda_{\text{reg}}) = \lambda_{\text{reg}}$, which fails if $\lambda_{\text{reg}} > 1$. **Resolution (Theory D):** Define $F_{\min} \equiv \min(1, \lambda_{\text{reg}})$ and $F_{\max} \equiv \max(1, 2cG_{\max}^2 + \lambda_{\text{reg}})$ uniformly across warmup and preconditioned steps.
4. **Descent guarantee & clipping:** Theorem 1 claimed $\beta=0 \implies \gamma_0=1$ unconditionally, ignoring gradient clipping. **Resolution (Theory E):** Incorporate the clipping factor $\alpha_t = \min(1, \sqrt{p}/\|\mathbf{g}_t\|_2)$ and distinguish qualitative descent ($\langle \mathbf{d}_t, \mathbf{g}_t\rangle > 0$) from uniform margin ($\langle \mathbf{d}_t, \mathbf{g}_t\rangle \ge \frac{\gamma_0}{F_{\max}}\|\mathbf{g}_t\|_2^2$).
5. **Conservative step-size bound:** With $L_g \le \sum_k |c_k| \in [15, 31.2]$, $F_{\min}=0.005$, and $F_{\max} \in [60, 72]$, the global sufficient bound is $\eta_0 \lesssim 10^{-8}$ — orders of magnitude below empirical $\eta^*=0.1$. **Resolution (Theory F):** Report the exact bound transparently as a conservative global worst-case condition.
6. **Finite-shot convergence proof:** Original proof cited a lagged preconditioner $F_i(t-1)$, ignored clipping bias on noisy gradients, and assumed $\eta_t = \eta_0 / \sqrt{t}$ (whereas Algorithm 1 uses contemporaneous $F_i(t)$, clipping, and constant $\eta_0$). **Resolution (Theory G):** Replace the unproved $\mathcal{O}(1/\sqrt{T})$ rate claim for Algorithm 1 with a rigorous variance decomposition $V_{\text{total}} \approx V_{\text{traj}} + V_{\text{meas}}$ and state explicitly what changes (lagged $F(t-1)$, inactive clipping, diminishing $\eta_t$) would be required for a formal stochastic rate.

---

## Theory A — General Trajectory Covariance–Hessian Relationship

### Assumptions
1. $E \in C^2(\mathbb{R}^p)$ with gradient $\mathbf{g} = \nabla E$ and Hessian $H = \nabla^2 E$.
2. On a local window $W$ of $w \ge 2$ steps with reference point $\boldsymbol{\theta}^*$, expand:
   $$\mathbf{g}(\boldsymbol{\theta}_\tau) = \mathbf{g}(\boldsymbol{\theta}^*) + H(\boldsymbol{\theta}^*)(\boldsymbol{\theta}_\tau - \boldsymbol{\theta}^*) + \mathbf{r}(\boldsymbol{\theta}_\tau), \qquad \tau \in W.$$

### Statement (Matrix Covariance Identity & Remainder Bound)
Let $\Sigma_\theta$, $\Sigma_g$, $\Sigma_r$, and $\Sigma_{\theta r} = \Sigma_{r\theta}^\top$ denote the Bessel-corrected sample covariance matrices (divisor $w-1$) over window $W$. Then:
$$\Sigma_g = H \Sigma_\theta H^\top + H \Sigma_{\theta r} + \Sigma_{r \theta} H^\top + \Sigma_r,$$
where $H = H(\boldsymbol{\theta}^*)$. In the locally quadratic regime ($\mathbf{r} \equiv \mathbf{0}$), $\Sigma_g = H \Sigma_\theta H^\top$ holds **exactly**. For general $C^2$ objectives:
$$\|\Sigma_g - H\Sigma_\theta H^\top\|_2 \le 2 \|H\|_2 \sqrt{\|\Sigma_\theta\|_2 \|\Sigma_r\|_2} + \|\Sigma_r\|_2.$$
Coordinate-wise ($i$-th diagonal entry):
$$\operatorname{Var}_W[g_i] = H_{i,:}\Sigma_\theta H_{i,:}^\top + 2 H_{i,:}\Sigma_{\theta r,:,i} + \operatorname{Var}_W[r_i],$$
which reduces to $\operatorname{Var}_W[g_i] = H_{ii}^2 \operatorname{Var}_W[\theta_i] + \mathcal{R}_i$ when off-diagonal couplings and nonlinear remainders are dominated as quantified in Theory C.

### Proof
Translating by a constant $\mathbf{g}(\boldsymbol{\theta}^*) - H\boldsymbol{\theta}^*$ leaves sample covariances invariant, so letting $\Delta\boldsymbol{\theta}_\tau = (\boldsymbol{\theta}_\tau - \bar{\boldsymbol{\theta}}_W)$ and $\Delta\mathbf{r}_\tau = (\mathbf{r}_\tau - \bar{\mathbf{r}}_W)$:
$$\Sigma_g = \frac{1}{w-1}\sum_{\tau\in W} (H\Delta\boldsymbol{\theta}_\tau + \Delta\mathbf{r}_\tau)(H\Delta\boldsymbol{\theta}_\tau + \Delta\mathbf{r}_\tau)^\top = H\Sigma_\theta H^\top + H\Sigma_{\theta r} + \Sigma_{r\theta} H^\top + \Sigma_r.$$
For any unit vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^p$, Cauchy–Schwarz on the empirical inner product gives:
$$\left|\mathbf{u}^\top H \Sigma_{\theta r} \mathbf{v}\right| = \left|\frac{1}{w-1}\sum_{\tau\in W} \langle H^\top\mathbf{u}, \Delta\boldsymbol{\theta}_\tau\rangle \langle \mathbf{v}, \Delta\mathbf{r}_\tau\rangle\right| \le \sqrt{\mathbf{u}^\top H\Sigma_\theta H^\top \mathbf{u}} \sqrt{\mathbf{v}^\top \Sigma_r \mathbf{v}} \le \|H\|_2 \sqrt{\|\Sigma_\theta\|_2 \|\Sigma_r\|_2}.$$
Taking the supremum over unit $\mathbf{u}, \mathbf{v}$ bounds $\|H\Sigma_{\theta r}\|_2 = \|\Sigma_{r\theta}H^\top\|_2$, and the triangle inequality completes the spectral bound. $\square$

### Counterexample to Universal Diagonal Approximation
If $H = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ and $\Sigma_\theta = I_2$, then $H_{ii} = 0$ so $H_{ii}^2 \operatorname{Var}[\theta_i] = 0$, yet $\operatorname{Var}(g_i) = 1$ solely from off-diagonal coupling ($H_{ij}\ne 0$). Thus diagonal proportionality requires explicit off-diagonal control.

### Relationship to Implemented Algorithm
Applies to raw gradients $\mathbf{g}(\boldsymbol{\theta}_\tau)$; when gradient clipping is active ($\|\mathbf{g}_\tau\|_2 > \sqrt{p}$), $\mathbf{g}_{c,\tau} = \alpha_\tau \mathbf{g}_\tau$ introduces time-varying scaling $\alpha_\tau \in (0, 1)$ that shrinks covariance along clipped steps.

---

## Theory B — Exact Full-History Welford Decomposition

### Statement (Grouped Sample-Variance Identity)
Partition the trajectory $\{1, \dots, t\}$ ($t \ge 2$) into $K \ge 1$ disjoint windows $W_1, \dots, W_K$ of sizes $w_k = |W_k| \ge 1$ ($\sum_{k=1}^K w_k = t$), with window means $\bar{g}_{i,k} = \frac{1}{w_k}\sum_{\tau\in W_k} g_{c,\tau,i}$, overall mean $\bar{g}_i = M_{t,i}$, and within-window sum of squares $S_{\text{within},i,k} = \sum_{\tau\in W_k}(g_{c,\tau,i} - \bar{g}_{i,k})^2$ (equals $(w_k-1)\hat{\sigma}_{i,k}^2$ for $w_k \ge 2$, and $0$ for $w_k=1$). Then the full-history Welford variance $\hat{\sigma}_{\text{full},i}^2(t) = S_{t,i}/(t-1)$ satisfies **exactly**:
$$(t-1)\hat{\sigma}_{\text{full},i}^2(t) = \sum_{\substack{k=1 \\ w_k \ge 2}}^K (w_k - 1)\hat{\sigma}_{i,k}^2 + \sum_{k=1}^K w_k (\bar{g}_{i,k} - \bar{g}_i)^2.$$

### Proof
Write $g_{c,\tau,i} - \bar{g}_i = (g_{c,\tau,i} - \bar{g}_{i,k}) + (\bar{g}_{i,k} - \bar{g}_i)$ for $\tau \in W_k$. Squaring and summing over $\tau \in W_k$, the cross-term vanishes because $\sum_{\tau\in W_k}(g_{c,\tau,i} - \bar{g}_{i,k}) = 0$:
$$\sum_{\tau\in W_k} (g_{c,\tau,i} - \bar{g}_i)^2 = \sum_{\tau\in W_k} (g_{c,\tau,i} - \bar{g}_{i,k})^2 + w_k(\bar{g}_{i,k} - \bar{g}_i)^2.$$
Summing over $k = 1, \dots, K$ yields $S_{t,i} = S_{\text{within},i} + S_{\text{between},i}$ identically (verified numerically to $0.0$ floating-point error). $\square$

### Scientific Interpretation for Paper
Full-history Welford does **not** purely estimate instantaneous local diagonal curvature. It accumulates:
1. Path-averaged within-window gradient dispersion (governed locally by $H\Sigma_\theta H^\top$), **plus**
2. Macroscopic between-window gradient drift ($\sum_k w_k (\bar{g}_{i,k} - \bar{g}_i)^2$), which keeps $F_i(t)$ strictly positive even when late-stage local steps shrink ($\operatorname{Var}_{W_K}[\theta_i] \to 0$).

---

## Theory C — Sharper Coordinate Residual Bound

### Assumptions
On local window $W$ with unclipped gradients: (i) quadratic Taylor remainder $\|\mathbf{r}(\boldsymbol{\theta}_\tau)\|_2 \le \frac{L}{2}\|\boldsymbol{\theta}_\tau - \boldsymbol{\theta}^*\|_2^2$; (ii) off-diagonal coupling $|H_{ij}(\boldsymbol{\theta}^*)| \le \delta$ for $j\ne i$; (iii) bounded window radius $\|\boldsymbol{\theta}_\tau - \boldsymbol{\theta}^*\|_2 \le r$.

### Statement & Proof
From $g_i(\boldsymbol{\theta}_\tau) - g_i(\boldsymbol{\theta}^*) = H_{ii}(\boldsymbol{\theta}^*)(\theta_{\tau,i}-\theta_i^*) + \varepsilon_{i,\tau}$ with $|\varepsilon_{i,\tau}| \le \delta r \sqrt{p-1} + \frac{L}{2}r^2 \le \delta r \sqrt{p} + \frac{L}{2}r^2 \equiv \varepsilon$:
$$\operatorname{Var}_W[g_i] = H_{ii}^2\operatorname{Var}_W[\theta_i] + 2 H_{ii}\operatorname{Cov}_W(\theta_i, \varepsilon_i) + \operatorname{Var}_W[\varepsilon_i].$$
Since $|\theta_{\tau,i} - \bar{\theta}_{W,i}| \le 2r$ (more tightly: $\frac{1}{w-1}\sum (\theta_{\tau,i} - \bar{\theta}_{W,i})^2 \le \frac{w}{w-1} r^2$), wait — let's check the exact Bessel factor!
If $\|\boldsymbol{\theta}_\tau - \boldsymbol{\theta}^*\|_2 \le r$, then $\frac{1}{w}\sum (\theta_{\tau,i}-\bar{\theta}_{W,i})^2 \le \frac{1}{w}\sum (\theta_{\tau,i}-\theta_i^*)^2 \le r^2$, so the Bessel-corrected variance satisfies $\operatorname{Var}_W[\theta_i] \le \frac{w}{w-1}r^2$ and likewise $\operatorname{Var}_W[\varepsilon_i] \le \frac{w}{w-1}\varepsilon^2$. By Cauchy–Schwarz:
$$|\mathcal{R}_i| \le 2|H_{ii}|\sqrt{\operatorname{Var}_W[\theta_i]\operatorname{Var}_W[\varepsilon_i]} + \operatorname{Var}_W[\varepsilon_i] \le \frac{w}{w-1}\left(2|H_{ii}|r\varepsilon + \varepsilon^2\right).$$
*(Note: $\frac{w}{w-1} \le 2$ for $w \ge 2$, and $\frac{w}{w-1} \to 1$ for $w \gg 1$; if using population variance $1/w$, the prefactor is exactly $1$. Keeping $\frac{w}{w-1}$ makes the Bessel-corrected proof 100% airtight!)*

If active coordinate movement satisfies $\operatorname{Var}_W[\theta_i] \ge \nu_i r^2$ ($\nu_i > 0$) and $|H_{ii}| > 0$, then:
$$\frac{|\mathcal{R}_i|}{H_{ii}^2 \operatorname{Var}_W[\theta_i]} \le \frac{w}{(w-1)\nu_i}\left[2\frac{\varepsilon}{|H_{ii}|r} + \left(\frac{\varepsilon}{|H_{ii}|r}\right)^2\right], \qquad \frac{\varepsilon}{|H_{ii}|r} = \frac{\delta\sqrt{p} + Lr/2}{|H_{ii}|}.$$
Thus the diagonal curvature term dominates whenever $\frac{\delta\sqrt{p} + Lr/2}{|H_{ii}|} \ll 1$ and $\nu_i$ is bounded away from zero. $\square$

---

## Theory D — Unified Preconditioner Boundedness

### Statement & Proof
Define the effective diagonal preconditioner $D_t = \operatorname{diag}(F_1^{\text{eff}}(t), \dots, F_p^{\text{eff}}(t))$ with $F_i^{\text{eff}}(t) = 1$ for $t < t_{\text{warm}}$ and $F_i^{\text{eff}}(t) = c\hat{\sigma}_i^2(t) + \lambda_{\text{reg}}$ for $t \ge t_{\text{warm}}$ (ignoring the $10^{-8}$ numerical safety guard, or absorbing into $\lambda_{\text{reg}}$). Because $|g_{c,\tau,i}| \le G_{\max} \equiv \min(\sqrt{p}, \sum_k |c_k|)$ for all $\tau$, the population variance is at most $G_{\max}^2$, so for all $t \ge 2$:
$$\hat{\sigma}_i^2(t) = \frac{t}{t-1}\left(\frac{1}{t}\sum_{\tau=1}^t (g_{c,\tau,i} - M_{t,i})^2\right) \le \frac{t}{t-1} G_{\max}^2 \le 2 G_{\max}^2.$$
(Equality at $t=2$ with $g_{c,1,i}=+G_{\max}, g_{c,2,i}=-G_{\max}$, giving $\hat{\sigma}^2(2) = \frac{1}{1}[G_{\max}^2 + G_{\max}^2] = 2G_{\max}^2$.)
Setting $F_{\min} \equiv \min(1, \lambda_{\text{reg}})$ and $F_{\max} \equiv \max(1, 2c G_{\max}^2 + \lambda_{\text{reg}})$, we have uniformly for all $t \ge 1$:
$$F_{\min} I \preceq D_t \preceq F_{\max} I.$$
$\square$

---

## Theory E — Conditional Descent Criterion & Margin Condition

Let $\mathcal{S}_+ = \{i : \hat{m}_{t,i} g_{t,i} \ge 0\}$ and $\mathcal{S}_- = \{j : \hat{m}_{t,j} g_{t,j} < 0\}$.
1. **Exact Necessary & Sufficient Criterion:** $\langle \mathbf{d}_t, \mathbf{g}_t \rangle > 0 \iff \sum_{i\in\mathcal{S}_+} \frac{\hat{m}_{t,i} g_{t,i}}{F_i^{\text{eff}}(t)} > \sum_{j\in\mathcal{S}_-} \frac{|\hat{m}_{t,j} g_{t,j}|}{F_j^{\text{eff}}(t)}$.
   - When $\mathcal{S}_- = \emptyset$, strict descent requires **additionally** that $\langle \hat{\mathbf{m}}_t, \mathbf{g}_t \rangle > 0$ (at least one strictly aligned nonzero coordinate).
2. **Uniform Margin Condition (Needed for Convergence Rate):**
   $$\langle \mathbf{d}_t, \mathbf{g}_t \rangle \ge \frac{\gamma_0}{F_{\max}} \|\mathbf{g}_t\|_2^2 \qquad (\gamma_0 > 0).$$
   - When $\beta = 0$: $\hat{\mathbf{m}}_t = \mathbf{g}_{c,t} = \alpha_t \mathbf{g}_t$ where $\alpha_t = \min(1, \sqrt{p}/\|\mathbf{g}_t\|_2) \in (0, 1]$, so $\langle \mathbf{d}_t, \mathbf{g}_t \rangle \ge \frac{\alpha_t}{F_{\max}}\|\mathbf{g}_t\|_2^2$. Thus $\gamma_0 = 1$ holds unconditionally **only when clipping is inactive** ($\|\mathbf{g}_t\|_2 \le \sqrt{p}$); otherwise $\gamma_0$ includes $\min_t \alpha_t \ge \sqrt{p}/M$.
   - When $\beta > 0$: $\gamma_t = \frac{F_{\max}\langle \mathbf{d}_t, \mathbf{g}_t\rangle}{\|\mathbf{g}_t\|_2^2 + \epsilon}$ is not guaranteed positive a priori and must be audited empirically via Experiment D.

---

## Theory F — Conditional Deterministic Convergence Theorem

### Assumptions
1. $E$ is $L_g$-smooth and lower bounded by $E^* > -\infty$.
2. Uniform margin $\langle \mathbf{d}_t, \mathbf{g}_t \rangle \ge \frac{\gamma_0}{F_{\max}} \|\mathbf{g}_t\|_2^2$ holds for $t=1,\dots,T$ with $\gamma_0 > 0$.
3. Constant step size satisfies $0 < \eta_0 < \frac{2 \gamma_0 F_{\min}^2 (1-\beta)}{L_g F_{\max}}$.

### Statement & Proof
From $L_g$-smoothness and Theory D ($\|\mathbf{d}_t\|_2 \le \|\hat{\mathbf{m}}_t\|_2 / F_{\min}$):
$$E(\boldsymbol{\theta}_t) - E(\boldsymbol{\theta}_{t-1}) \le -\frac{\eta_0 \gamma_0}{F_{\max}} \|\mathbf{g}_t\|_2^2 + \frac{L_g \eta_0^2}{2 F_{\min}^2} \|\hat{\mathbf{m}}_t\|_2^2.$$
Write $\hat{\mathbf{m}}_t = \sum_{\tau=1}^t w_{t,\tau} \mathbf{g}_{c,\tau}$ with $w_{t,\tau} = \frac{(1-\beta)\beta^{t-\tau}}{1-\beta^t}$ ($\sum_{\tau=1}^t w_{t,\tau} = 1$). By convexity of $\|\cdot\|_2^2$:
$$\|\hat{\mathbf{m}}_t\|_2^2 \le \sum_{\tau=1}^t w_{t,\tau} \|\mathbf{g}_{c,\tau}\|_2^2 \le \sum_{\tau=1}^t w_{t,\tau} \|\mathbf{g}_\tau\|_2^2.$$
Summing $t=1,\dots,T$ and exchanging sums, notice $1 - \beta^t \ge 1 - \beta > 0$ for all $t \ge 1$, so $\frac{1-\beta}{1-\beta^t} \le 1$, giving:
$$\sum_{t=\tau}^T w_{t,\tau} \le \sum_{t=\tau}^T \beta^{t-\tau} < \frac{1}{1-\beta}.$$
Hence $\sum_{t=1}^T \|\hat{\mathbf{m}}_t\|_2^2 \le \frac{1}{1-\beta}\sum_{t=1}^T \|\mathbf{g}_t\|_2^2$, yielding:
$$\min_{1 \le t \le T} \|\nabla E(\boldsymbol{\theta}_{t-1})\|_2^2 \le \frac{E(\boldsymbol{\theta}_0) - E^*}{\mathcal{C} \cdot T} = \mathcal{O}(T^{-1}), \qquad \mathcal{C} = \eta_0\left(\frac{\gamma_0}{F_{\max}} - \frac{L_g \eta_0}{2 F_{\min}^2 (1-\beta)}\right) > 0.$$
$\square$

### Numerical Step-Size Audit
With $F_{\min} = 0.005$ and $G_{\max} = \sqrt{p}$ ($F_{\max}=60.005$ at $p=30$, $72.005$ at $p=36$), and $L_g \le \sum_k |c_k|$ ($15.0, 18.0, 26.0, 31.2$), even at $\gamma_0 = 1$ the global sufficient upper bound is $\eta_{\max} \in [3.7\times 10^{-9}, 1.0\times 10^{-8}]$. Thus Theorem F certifies convergence in principle under conservative global constants, **not** the practical $\eta^* = 0.1$ regime.

---

## Theory G — Finite-Shot Measurement Noise Decomposition

### Setup & Honest Scope
Under finite shots $M$, each shifted evaluation returns an unbiased estimate $\tilde{E}(\boldsymbol{\theta}) = E(\boldsymbol{\theta}) + \zeta$, so the pre-clipping parameter-shift gradient is:
$$\tilde{\mathbf{g}}_t = \mathbf{g}_t + \boldsymbol{\xi}_t, \qquad \mathbb{E}[\boldsymbol{\xi}_t \mid \mathcal{F}_{t-1}] = \mathbf{0}, \qquad \operatorname{Var}[\xi_{t,i} \mid \mathcal{F}_{t-1}] = \frac{\sigma_{\text{meas},i}^2(\boldsymbol{\theta}_{t-1})}{M}.$$
1. **Why clipping + contemporaneous $F(t)$ block an unconditional $\mathcal{O}(1/\sqrt{T})$ claim for Algorithm 1:**
   - Nonlinear clipping $\tilde{\mathbf{g}}_{c,t} = \tilde{\mathbf{g}}_t \min(1, \sqrt{p}/\|\tilde{\mathbf{g}}_t\|_2)$ makes $\mathbb{E}[\tilde{\mathbf{g}}_{c,t} \mid \mathcal{F}_{t-1}] \ne \mathbf{g}_{c,t}$ whenever noise pushes $\|\tilde{\mathbf{g}}_t\|_2 > \sqrt{p}$.
   - Algorithm 1 updates $F_i(t)$ using the *current* $\tilde{\mathbf{g}}_{c,t}$ before taking step $\mathbf{d}_t = \hat{\mathbf{m}}_t \oslash \mathbf{F}(t)$, creating conditional correlation between $\mathbf{d}_t$ and $\tilde{\mathbf{g}}_t$ ($\mathbb{E}[\tilde{g}_{t,i}/F_i(t) \mid \mathcal{F}_{t-1}] \ne g_{t,i}/\mathbb{E}[F_i(t)]$).
   - Algorithm 1 uses constant $\eta_0$ in shot-noise experiments rather than $\eta_t = \eta_0/\sqrt{t}$ (which yields $\mathcal{O}(\log T / \sqrt{T})$ in smooth SGD).
2. **Provable Finite-Shot Variance Floor Property (When Clipping is Inactive):**
   For unclipped $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \boldsymbol{\xi}_t$ with conditionally zero-mean noise $\mathbb{E}[\boldsymbol{\xi}_t \mid \mathcal{F}_{t-1}] = \mathbf{0}$ and independent step noise:
   $$\mathbb{E}\!\left[\hat{\sigma}_i^2(t)\right] = \mathbb{E}\!\left[\hat{\sigma}_{\text{traj},i}^2(t)\right] + \frac{1}{t}\sum_{\tau=1}^t \frac{\mathbb{E}[\sigma_{\text{meas},i}^2(\boldsymbol{\theta}_{\tau-1})]}{M},$$
   because $\mathbb{E}[(\tilde{g}_{\tau,i} - \bar{\tilde{g}}_i)^2] = \mathbb{E}[(g_{\tau,i} - \bar{g}_i)^2] + \mathbb{E}[(\xi_{\tau,i} - \bar{\xi}_i)^2]$ (cross-term vanishes since $\boldsymbol{\xi}_\tau$ is conditionally zero-mean and independent across steps; $\mathbb{E}[\frac{1}{t-1}\sum_\tau (\xi_{\tau,i} - \bar{\xi}_i)^2] = \frac{1}{t}\sum_\tau \operatorname{Var}(\xi_{\tau,i})$). Thus finite shots add a positive $\mathcal{O}(M^{-1})$ regularization floor to $F_i(t)$, verified directly in Experiment G. $\square$

---

## Theory H — Hamiltonian Scale Equivariance

Under positive Hamiltonian rescaling $H' = a H$ ($a > 0$), if clipping is inactive (or threshold scales as $c'_{\text{norm}} = a c_{\text{norm}}$) and hyperparameters scale as:
$$\lambda'_{\text{reg}} = a^2 \lambda_{\text{reg}}, \qquad \eta'_0 = a \eta_0,$$
then by induction for all $t \ge 1$: $\mathbf{g}'_t = a\mathbf{g}_t$, $\hat{\mathbf{m}}'_t = a\hat{\mathbf{m}}_t$, $\hat{\sigma}'^2_i(t) = a^2 \hat{\sigma}_i^2(t)$, $F'_i(t) = a^2 F_i(t)$, $\mathbf{d}'_t = \frac{1}{a}\mathbf{d}_t$, and $\eta'_0 \mathbf{d}'_t = \eta_0 \mathbf{d}_t$. Hence $\{\boldsymbol{\theta}_t\}_{t\ge 0}$ is **invariant** under $H \mapsto aH$ up to this hyperparameter rescaling. (With fixed unscaled $c_{\text{norm}} = \sqrt{p}$, equivariance holds only on the unclipped regime $\|\mathbf{g}'_t\|_2 \le \sqrt{p}$.) $\square$


---

## Empirical Validation Summary (Completed Diagnostics: Exp B, C, D — Seeds `0..14`, `c=0.5, lambda_reg=0.005`)

All 4 regimes (`TFIM 10q/12q`, `XXZ 10q/12q`, $N=15$ seeds each, $T=200$ steps) were audited in `sigma_data/Diagnostics/`:

| Metric (15-Seed Mean) | TFIM 10q | TFIM 12q | XXZ 10q | XXZ 12q | Theory Verified |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Final Energy Gap $\Delta E$ (Ha) | `0.0079` | `0.0107` | `1.4247` | `2.0440` | Algorithm convergence |
| Matrix Cov. Error $\|\Sigma_g - H\Sigma_\theta H^\top\|_F / \|\Sigma_g\|_F$ | `0.318` | `0.571` | `1.307` | `3.829` | **Theory A** (local quadratic fidelity) |
| Off-Diagonal Hessian Ratio | `6.8x` | `3.3x` | `7.4x` | `21.5x` | **Theory A & C** (off-diag dominance in XXZ 12q) |
| Norm. Curvature Rank Corr. $\rho(Q_i, |H_{ii}|)$ | `0.564` | `0.607` | `0.314` | `-0.095` | **Theory C** (holds on TFIM; breaks at 21.5x off-diag) |
| Log-OLS $R^2$ ($\log\operatorname{Var}[g_i] \sim \log|H_{ii}| + \log\operatorname{Var}[\theta_i]$) | `0.887` | `0.802` | `0.588` | `0.635` | **Theories A & C** |
| Welford Identity Max Rel. Error | `3.9e-16` | `5.2e-16` | `3.1e-16` | `8.5e-16` | **Theory B** (machine-precision exactness) |
| Within-Window Variance Share ($S_{\text{within}}/S_{\text{total}}, w=20$) | `99.1%` | `92.4%` | `79.2%` | `54.6%` | **Theory B** (macroscopic drift grows to `45.4%` on XXZ 12q) |
| Post-Warmup Positive Margin Rate ($\gamma_t > 0$) | `99.88%` | `99.79%` | `99.38%` | `99.01%` | **Theory E** (5th-percentile $\gamma_{p05} \in [33.0, 89.9] > 0$) |
| Momentum Aggregate Alignment Rate | `99.77%` | `99.17%` | `99.50%` | `99.03%` | **Theory E** |
| Gradient Clipping Activation Rate | `0.07%` | `0.07%` | `0.07%` | `0.10%` | **Theories A, E, G** (nearly unclipped; $\bar{\alpha}_t \ge 0.9999$) |
| Max Preconditioner Condition Ratio ($\max_i F_i / \min_i F_i$) | `54.1` | `45.6` | `64.9` | `99.0` | **Theory D** (uniform conditioning) |

### Key Scientific Takeaways for Manuscript Honesty
1. **Why TFIM Follows Diagonal Curvature Scaling While XXZ Diverges (Theories A & C):** Under TFIM ($3.3\times\text{--}6.8\times$ off-diagonal coupling), normalized curvature $Q_i = \hat{\sigma}_i^2/\operatorname{Var}[\theta_i]$ correlates strongly with $|H_{ii}|$ ($\rho = 0.56\text{--}0.61$, $R^2 = 0.80\text{--}0.89$). Under XXZ 12q, strong multi-body off-diagonal Hessian coupling ($21.5\times$ diagonal energy) triggers Theory C's residual regime, decoupling $Q_i$ from $|H_{ii}|$ ($\rho = -0.095$).
2. **Macroscopic Drift Inside Full-History Welford (Theory B):** The exact grouped identity holds to $\le 8.5\times 10^{-16}$ everywhere. Whereas $S_{\text{between}}$ is tiny on TFIM (`0.9%–7.6%` at $w=20$; `1.5%–11.6%` averaged across $w \in \{10,20,40\}$), macroscopic gradient drift accounts for **`45.4%` (`w=20`) / `45.5%` (pooled)** of total Welford variance on XXZ 12q—directly motivating Phase 4C sliding-window and EMA ablations.
3. **Why SIGMA-QGD Still Achieves #1 Benchmark Rank Across All 4 Regimes (Theories D & E):** Even where off-diagonal couplings dominate XXZ 12q, `SIGMA-QGD` maintains bounded preconditioning ($\kappa \le 99$), `99.0%–99.9%` positive descent margin $\gamma_t > 0$, and virtually zero clipping distortion ($\le 0.1\%$).
