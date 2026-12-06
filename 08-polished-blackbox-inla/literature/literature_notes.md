# Literature Notes & Positioning: Exact-Polished Black-Box Generalized INLA

## 1. Problem Landscape & Positioning

Hierarchical Bayesian models with high-dimensional latent fields $x \in \mathbb{R}^{d_x}$ and low-dimensional hyperparameters $\theta \in \mathbb{R}^{d_\theta}$ ($d_\theta \ll d_x$) sit at the center of applied statistics—from multilevel regressions (e.g., Eight Schools; Rubin 1981) and generalized linear mixed models (GLMMs) to spatial/spatiotemporal Gaussian Markov random fields (Rue & Held 2005). Standard gradient-based MCMC samplers such as HMC/NUTS (Hoffman & Gelman 2014; Carpenter et al. 2017; Cabezas et al. 2024) suffer severe geometric pathologies on hierarchical funnels (Neal 2003; Betancourt & Girolami 2015), where posterior curvature varies by orders of magnitude across $\theta$. While centered/non-centered reparameterization (Papaspiliopoulos, Roberts & Sköld 2007; Gorinova, Moore & Hoffman 2020) partially mitigates funnel geometry, it still forces MCMC to explore the full $d = d_\theta + d_x$ joint space and fails when data informativeness varies heterogeneously across latent blocks.

Two major research traditions have emerged to marginalize out $x$ via nested Laplace approximations, yet **neither provides a purely black-box, asymptotically exact, self-diagnosing inference engine**:

| Method Family | Representative Works | Requires Explicit $(\theta, x)$ Split / DSL? | Handles General Black-Box $\log p(z)$? | Asymptotically Exact? | Built-in Failure Diagnostic? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **R-INLA & Modern INLA** | Rue et al. (2009, 2017); Van Niekerk et al. (2023, 2024) | **Yes** (GMRF + R-INLA DSL) | No | No (persistent Laplace / VB gap) | No |
| **TMB & AGHQ** | Skaug & Fournier (2006); Kristensen et al. (2016); Stringer et al. (2023); Bilodeau et al. (2024) | **Yes** (`random` block declared in C++/TMB) | Partially (needs user split) | Only as $n \to \infty$ (fixed-$n$ Laplace bias remains) | No |
| **Embedded Laplace in Stan** | Margossian et al. (2020); Margossian (2023) | **Yes** (user declares LGM block & covariance) | Partially (Stan LGM signature) | Only on $\theta$ under Laplace surrogate; bias in $p(x \mid \theta, y)$ remains | $\widehat{R}$ on $\theta$, not on $x$ Laplace error |
| **MCMC-INLA & IS-INLA** | Gómez-Rubio & Rue (2018); Berild et al. (2022) | **Yes** (R-INLA sub-models) | No | Only for non-LGM parameters $\theta_c$; conditional INLA bias remains | ESS on $\theta_c$ only |
| **Black-Box VI / Pathfinder** | Kucukelbir et al. (2017); Giordano et al. (2018); Zhang et al. (2022) | **No** (black-box $\log p, \nabla \log p$) | **Yes** | Only with PSIS polishing (often $\hat{k} > 0.7$ on funnels) | PSIS $\hat{k}$ (Yao et al. 2018; Vehtari et al. 2024) |
| **Exact-Polished Black-Box INLA (Ours)** | **This paper** | **No** (automatic curvature-coupling partition) | **Yes** | **Yes** (PSIS / Stein-CV / delayed-acceptance MCMC polishing) | **Yes** (joint PSIS $\hat{k}$ + quadratic/Schur exactness test) |

---

## 2. Detailed Synthesis of Prior Art & Structural Gaps

### 2.1 INLA, Extended LGMs, and Adaptive Quadrature
- **Foundational INLA:** Rue, Martino & Chopin (2009) introduced nested Laplace approximations for latent Gaussian models, approximating $p(\theta \mid y) \propto p(\theta, x^*(\theta), y) / \tilde{p}_G(x^*(\theta) \mid \theta, y)$ and integrating over $\theta$ via grid or central composite design (CCD) points. Subsequent reviews and modernizations (Rue et al. 2017; Van Niekerk et al. 2023) replaced the third-order simplified Laplace latent correction with a low-rank variational Bayes (VB) mean shift (Van Niekerk & Rue 2024), achieving major speedups on sparse GMRFs.
- **AGHQ & Extended LGMs:** Building on Tierney & Kadane (1986) and Liu & Pierce (1994), Stringer, Brown & Stafford (2023) and Bilodeau, Stringer & Tang (2024) generalized INLA to *extended* LGMs using TMB (Skaug & Fournier 2006; Kristensen et al. 2016) and adaptive Gauss–Hermite quadrature (AGHQ) over $\theta$, proving stochastic convergence rates as sample size $n \to \infty$.
- **Gap 1 (No Automatic Block Discovery):** Every existing INLA / TMB / AGHQ implementation requires the user to manually partition parameters into hyperparameters $\theta$ and latent variables $x$, and often restricts $p(x \mid \theta)$ to a sparse GMRF. In black-box probabilistic programming (Stan, BlackJAX, `posteriordb`), users supply only $\log p(z)$ and its derivatives. Naive coordinate selection (e.g., picking coordinates with largest joint-mode Laplace variance) fails silently when scale hyperparameters are not the highest-variance coordinates at the joint mode.
- **Gap 2 (Persistent Finite-Sample Laplace Gap):** Shun & McCullagh (1995) showed that standard Laplace approximations break down when latent dimension $d_x$ grows with sample size ($d_x / n \not\to 0$). Even with low-rank VB mean corrections (Van Niekerk & Rue 2024), INLA and AGHQ remain biased approximations with no finite-sample exactness guarantee and no built-in diagnostic flagging when $p(x \mid \theta, y)$ is strongly skewed or heavy-tailed.

### 2.2 Embedded Laplace, Adjoint Differentiation, and Hybrid INLA-MCMC/IS
- **Embedded Laplace in Stan:** Margossian, Vehtari, Simpson & Agrawal (2020) and Margossian (2023) embedded a Laplace approximation inside HMC/NUTS using an adjoint differentiation rule for $\nabla_\theta \log \tilde{p}(y \mid \theta)$, enabling HMC over thousands of hyperparameters. However, it still requires declaring the latent Gaussian block explicitly and samples from the *approximate* marginal $\tilde{p}(\theta \mid y)$ rather than correcting the inner Laplace error.
- **MCMC-INLA & IS-INLA:** Gómez-Rubio & Rue (2018) and Berild et al. (2022) used MCMC or importance sampling over a small subset of non-INLA parameters $\theta_c$, calling R-INLA inside each evaluation. While this expands the class of models R-INLA can fit, it does *not* eliminate the inner Laplace approximation bias on $x$, nor does it operate on arbitrary black-box log-densities.
- **Exact Polishing via Pseudo-Marginal & Delayed-Acceptance MCMC:** Andrieu & Roberts (2009) established exact MCMC when unbiased importance-sampled marginal likelihood estimates replace exact marginals, while Christen & Fox (2005) introduced delayed-acceptance MCMC to screen proposals with a fast surrogate before evaluating the exact target. Combining a black-box nested-Laplace joint proposal $q(\theta, x) = q(\theta)\, q(x \mid \theta)$ with PSIS / defensive IS or delayed-acceptance / independent Metropolis–Hastings (IMH) directly removes *both* the $\theta$-quadrature error and the $x$-Laplace error.

### 2.3 Defensive Importance Sampling, Active Quadrature, PSIS, and Control Variates
- **PSIS & $\hat{k}$ Diagnostics:** Vehtari et al. (2024) formalized Pareto-smoothed importance sampling (PSIS) and showed that the generalized Pareto shape parameter $\hat{k}$ reliably diagnoses finite variance ($\hat{k} < 0.5$) and practical usability ($\hat{k} < 0.7$) of importance weights, extending the variational evaluation framework of Yao et al. (2018).
- **Pathfinder & Fast Proposals:** Zhang et al. (2022) introduced Pathfinder, fitting low-rank normal approximations along L-BFGS optimization paths and combining multi-path draws via PSIS. On hierarchical funnels and heavy-tailed posteriors, Gaussian proposals along an optimization path systematically underestimate tail mass, yielding $\hat{k} \gg 0.7$ and collapsing IS-ESS.
- **Defensive Mixtures, AMIS, QMC & Stein Control Variates:** Owen & Zhou (2000) proved that defensive mixtures with heavy-tailed (e.g., Student-$t$) components prevent unbounded importance weights. Veach & Guibas (1995), Cornuet et al. (2012), and Elvira et al. (2019) established balance-heuristic multiple importance sampling (MIS) and adaptive MIS (AMIS). Scrambled Sobol quasi-Monte Carlo (Owen 1995) and zero-variance Stein control functionals (Oates, Girolami & Chopin 2017; Briol et al. 2019) further reduce quadrature variance by reusing already-computed target gradients $\nabla \log p(z)$.

---

## 3. Exact Scientific Contribution & Technical Architecture

Our method unifies these four strands into a single black-box algorithm requiring only $\log p(z)$ and its derivatives:

1. **Automatic Curvature-Coupling Block Discovery:**
   - Rather than assuming a user-supplied $(\theta, x)$ split or relying on joint-mode variance alone, detect the hyperparameter block $\theta$ via **third-order Hessian sensitivity** (directional derivatives of $\log\det H(z)$ / Frobenius norm of $\partial_{z_i} H(z)$ via reverse-over-forward AD / Hessian-vector products).
   - Coordinates whose perturbation strongly changes the curvature of the remaining block are automatically assigned to $\theta$; coordinates with weak self- and cross-third derivatives form the conditionally near-Gaussian latent block $x$.
   - **Exact Linear-Gaussian Fast Path:** When a cheap randomized curvature-constancy test confirms $\nabla^2_{xx} \log p(\theta, x)$ is constant in $x$ (quadratic conditional), Schur-complement contraction $S = H_{\theta\theta} - H_{\theta x} H_{xx}^{-1} H_{x\theta}$ integrates $x$ out **analytically in $O(d)$ gradient calls** with zero Laplace error.

2. **Two-Stage Adaptive Quadrature & Defensive Joint Proposal $q(\theta, x)$:**
   - Maximize the integrated log-posterior $g(\theta) = \log p(\theta, x^*(\theta)) - \tfrac{1}{2}\log\det H_{xx}(\theta)$ (seeded from multi-start L-BFGS-B) so the proposal is centered on the *marginal* mode rather than the biased joint mode.
   - Build a tractable, normalized defensive multivariate Student-$t$ mixture $q(\theta)$ via two-stage active/adaptive importance quadrature (warped scrambled Sobol points + balance-heuristic MIS, adding local components at high log-discrepancy nodes).
   - Pair $q(\theta)$ with a conditionally heavy-tailed or Laplace-fitted $q(x \mid \theta)$ centered at $x^*(\theta)$ with local precision $H_{xx}(\theta)$ (inflated / Student-$t$ tail-protected) so the joint proposal density $\log q(\theta, x) = \log q(\theta) + \log q(x \mid \theta)$ is **exact and closed-form**.

3. **Exact Polishing & Self-Certification:**
   - **Stage A (PSIS + Stein Control Variates):** Draw $( \theta_m, x_m ) \sim q(\theta, x)$ (using scrambled Sobol QMC where applicable), evaluate exact joint importance weights $w_m = p(\theta_m, x_m) / q(\theta_m, x_m)$, compute Pareto $\hat{k}$ (Vehtari et al. 2024), and apply Stein control variates (Oates et al. 2017) reusing $\nabla \log p$ to sharpen posterior moments and $\log \hat{Z}$.
   - **Stage B (Exact MCMC Polishing Fallback):** Whenever $\hat{k} \ge 0.7$ (indicating non-Gaussianity in $p(x \mid \theta, y)$ or residual tail mismatch), seamlessly polish using $q(\theta, x)$ as an independent Metropolis–Hastings / delayed-acceptance proposal (Christen & Fox 2005) or marginalized preconditioned HMC, guaranteeing asymptotic exactness.

---

## 4. Key Baselines, Benchmarks & Quantitative Targets to Beat

To make an airtight, referee-proof empirical case, our benchmark suite should span synthetic hierarchical stress tests and real `posteriordb` models (Magnusson et al. 2025):

### 4.1 Target Posteriors
1. **Linear-Gaussian Hierarchical Model** ($d_\theta \in \{4, 6\}$, $d_x \in \{20, 40, 100\}$): Verifies exact Schur-complement fast path (analytic ground truth, zero bias, orders-of-magnitude higher ESS/s than NUTS).
2. **Eight Schools (Centered & Non-Centered)** (Rubin 1981; $d = 10$): Classic funnel stress test where joint Laplace fails catastrophically and centered NUTS struggles with divergences.
3. **Hierarchical Logistic Regression / GLMM** ($d \in \{18, 50, 100\}$): Non-Gaussian likelihood where conditional $p(x \mid \theta, y)$ is skewed/non-quadratic, exposing pure-INLA / pure-Laplace bias that exact polishing eliminates.
4. **Neal's Funnel** (Neal 2003; $d \in \{10, 20\}$): Pure curvature-coupling benchmark testing automatic hyperparameter discovery (must automatically identify the log-scale coordinate $\theta_1$!) and defensive Student-$t$ tail coverage.
5. **High-Dimensional Spatial/Temporal LGM & `posteriordb` Subset** (e.g., Poisson GLMM / `radon` / `eight_schools` / `pilots` from `posteriordb`, with verified reference draws).

### 4.2 Baselines to Compare Against
1. **NUTS / HMC** (BlackJAX; Cabezas et al. 2024; Hoffman & Gelman 2014): Gold-standard exact baseline; report wall time, target log-density/gradient evaluations, split-$\widehat{R}$, bulk/tail split-ESS (Vehtari et al. 2021), and divergences on centered funnels.
2. **Multi-Path Pathfinder + PSIS** (Zhang et al. 2022): Fast black-box quasi-Newton VI + PSIS baseline; expect high $\hat{k} > 0.7$ and collapsed IS-ESS on funnels and hierarchical models.
3. **ADVI (Mean-Field & Full-Rank)** (Kucukelbir et al. 2017): Standard black-box VI baseline; expect severe variance underestimation and $\hat{k} \gg 0.7$.
4. **Unpolished Black-Box Generalized INLA** (Laplace + Gauss–Hermite grid, no polishing): Fast deterministic baseline; expect persistent finite-sample moment/quantile bias on non-Gaussian GLMMs and no $\hat{k}$ certificate.
5. **Oracle-Split Embedded Laplace / AGHQ** (Stringer et al. 2023; Margossian et al. 2020): Upper bound on what user-specified $(\theta, x)$ Laplace achieves without joint exact polishing.

### 4.3 Quantitative Success Criteria
- **Automatic Partition Accuracy:** Correctly identifies the true hyperparameter(s) $\theta$ on 100% of hierarchical and funnel benchmarks without user annotations.
- **Moment & Quantile Accuracy:** Strictly beats unpolished Black-Box INLA, ADVI, and Pathfinder on standardized mean, variance, and 5%/95% quantile RMSE against ground-truth / `posteriordb` reference draws, matching NUTS accuracy within Monte Carlo SE.
- **Diagnostic Certification:** Achieves Pareto $\hat{k} < 0.7$ (target $\hat{k} < 0.5$) across all hierarchical/funnel targets where Pathfinder and ADVI fail ($\hat{k} > 0.7$), with higher IS-ESS per target evaluation.
- **Computational Efficiency:** Achieves $10\times$–$100\times$ fewer target evaluations (and lower wall-clock time) than NUTS at matched accuracy on hierarchical models, and exact $O(d)$ convergence on linear-Gaussian models.
- **Marginal Likelihood ($\log Z$):** Produces calibrated, unbiased $\log \hat{Z}$ estimates (verified via constant-shift invariance and exact analytical ground truth where available), which neither NUTS nor unpolished INLA-without-polishing certifies.

---

## 5. Anticipated Reviewer Objections & Preemptive Defenses

1. *"How does automatic partitioning behave when there is no clean hyperparameter/latent separation (e.g., dense correlated non-hierarchical posteriors)?"*
   - **Defense:** Graceful degradation. If the curvature-coupling spectrum has no spectral gap (or $d_\theta$ exceeds a budget cap $k_{\max}$), the algorithm sets $d_\theta = d$ (no latent marginalization, reducing to two-stage defensive Student-$t$ AMIS-QMC + PSIS/MCMC polishing) or caps $d_\theta \le k_{\max}$ and relies on exact joint PSIS/MCMC polishing to absorb any non-Gaussianity left in $x$, with $\hat{k}$ explicitly flagging any residual mismatch.
2. *"Nested inner optimization $x^*(\theta)$ and $\log\det H_{xx}(\theta)$ scale as $O(d_x^3)$ for dense Hessians!"*
   - **Defense:** Explicitly analyze dense vs. sparse/structured scaling. For moderate $d_x$ ($d_x \lesssim 200$), exact dense Cholesky with warm-started Newton/L-BFGS along nearest-neighbor $\theta$ paths is sub-second in JAX (`jit`/`vmap`). For larger $d_x$, note natural extensions to sparse Cholesky (Rue & Held 2005; Kristensen et al. 2016) or low-rank / diagonal-plus-low-rank curvature approximations, whose approximation error is still *exactly corrected* by the outer PSIS/MCMC polish.
3. *"Isn't IS-INLA (Berild et al. 2022) or Embedded Laplace (Margossian et al. 2020) already doing this?"*
   - **Defense:** Draw a sharp, verifiable distinction: (a) both require the user to manually specify the LGM split and model structure; (b) neither corrects the *inner* conditional Laplace error on $p(x \mid \theta, y)$ because both evaluate importance weights or HMC acceptance ratios against the *Laplace-approximated* marginal $\tilde{p}(\theta \mid y)$ rather than the *exact joint* density $p(\theta, x, y)$. Our joint proposal $q(\theta, x) = q(\theta)\, q(x \mid \theta)$ evaluates exact joint weights $p(\theta, x, y) / q(\theta, x)$, eliminating both layers of approximation error simultaneously.
4. *"Finite-sample adaptive bias in two-stage AMIS?"*
   - **Defense:** Either freeze the proposal $q(\theta, x)$ after the planning/adaptation stage and evaluate PSIS / Stein-CV / IMH on an *independent* execution batch (zero adaptive bias, strictly valid unbiased $\hat{Z}$), or report both frozen-proposal and balance-heuristic MIS diagnostics explicitly.
