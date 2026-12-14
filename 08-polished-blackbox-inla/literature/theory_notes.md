# Theory, Foundations & Reviewer Preemption Notes (Paper 08)

Reference notes for *Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization*. All citations below are verified in [theory_and_reviewer_preemption.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/08-polished-blackbox-inla/literature/theory_and_reviewer_preemption.bib).

---

## 1. Theoretical Foundations Mapped to Paper 08

### 1.1 Laplace Asymptotics & High-Dimensional Breakdown
- **Tierney & Kadane (1986)** (`tierney1986accurate`): Establishes $O(n^{-1})$ relative error for Laplace marginal density approximations and $O(n^{-2})$ for posterior expectations (via cancellation of $O(n^{-1})$ terms in ratios) when latent dimension $d_x$ is fixed and $n \to \infty$.
- **Shun & McCullagh (1995)** (`shun1995laplace`): Shows that when $d_x$ grows with $n$, the standard Laplace error scales as $O(d_x^2 / n)$ (or $O(d_x / n)$ for certain structured models), failing to vanish when $d_x \asymp n$. This motivates *joint* importance weighting over $(\theta, x)$ rather than relying on unpolished nested Gaussian Laplace on GLMMs (e.g., Poisson $d=42, 202$).
- **Ogden (2017)** (`ogden2017asymptotic`) & **Bilodeau, Stringer & Tang (2024)** (`bilodeau2024aghq`): Ogden characterizes when naive inference with an approximate likelihood (e.g., Laplace) retains first-order asymptotic validity; Bilodeau et al. derive stochastic convergence rates for adaptive Gauss-Hermite quadrature (AGHQ) and Laplace marginalization. Together they delineate the regime where Laplace + outer quadrature suffices versus where inner-Laplace bias requires joint debiasing (Theorem 1).

### 1.2 Automatic Partitioning, Star Coloring & Cholesky/Schur Complexity
- **Hutchinson (1990)** (`hutchinson1990stochastic`): Justifies using $R=8$ Rademacher ($\pm 1$) vectors for the global curvature-coupling probe $c_i^{\text{probe}}$, giving an unbiased stochastic estimator of quadratic forms $(S v_r)^\top H(z) (S v_r)$ at $O(R)$ HVP cost independent of $d$.
- **Coleman & Moré (1984)** (`coleman1984hessian`) & **Gebremedhin, Manne & Pothen (2005)** (`gebremedhin2005coloring`): Star coloring (no bichromatic $P_4$) enables direct symmetric Hessian recovery in $\chi_g$ HVPs without substitution.
  - *BibTeX note*: `manuscript/references.bib` currently cites `coleman1984estimation` with the 1983 *SIAM J. Numer. Anal.* Jacobian paper metadata (`10.1137/0720013`) under a Hessian title; the actual 1984 Hessian paper is `coleman1984hessian` in *Mathematical Programming* 28(3):243–270 (`10.1007/BF02612334`).
- **Davis (2006)** (`davis2006direct`), **George & Liu (1981)** (`george1981computer`), **Rue & Held (2005)** (`rue2005gmrf`): Sparse Cholesky with fill-reducing ordering (e.g., nested dissection) reduces factorization of $d_x \times d_x$ GMRF precisions from $O(d_x^3)$ to $O(d_x^{3/2})$ (2D) or $O(d_x)$ (1D/banded), whereas Paper 08's Theorem 3 fast path currently materializes $H_{xx}$ and pays $O(d_x^3)$ for dense Cholesky.

### 1.3 Importance Sampling Scaling, Defensive Mixtures & PSIS Diagnostics
- **Chatterjee & Diaconis (2018)** (`chatterjee2018sample`) & **Agapiou et al. (2017)** (`agapiou2017importance`): Prove that the required importance sample size $M$ scales as $\exp(\mathrm{KL}(p \| q))$ (or via $\chi^2$-divergence / intrinsic dimension). Whenever $q(x \mid \theta)$ has a non-vanishing per-coordinate discrepancy on non-Gaussian conditionals, $\mathrm{KL}(p \| q)$ grows linearly in $d_x$, explaining why ESS drops on Poisson $d=202$ ($\hat{k} \in [0.62, 0.85]$) while remaining healthy at $d=42$.
- **Owen & Zhou (2000)** (`owen2000safe`): Justifies the frozen defensive Student-$t$ mixture $q(\theta)$ and $0.85 \mathcal{N} + 0.15 t_8$ conditional $q(x \mid \theta)$ to stabilize tails against unbounded weight spikes.
- **Vehtari et al. (2024)** (`vehtari2024psis`) & **Yao et al. (2018)** (`yao2018vi`): Ground the Pareto $\hat{k}$ thresholds ($\hat{k} < 0.5$ finite variance; $0.5 \le \hat{k} < 0.7$ pre-asymptotic/caution; $\hat{k} \ge 0.7$ infinite variance / unreliable IS) used to detect Laplace tail underdispersion and trigger escalation.

### 1.4 Scrambled QMC, Stein Control Variates & MCMC Escalation
- **Owen (1995, 1997)** (`owen1995scrambled`, `owen1997monte`): Scrambled $(t,m,s)$-nets preserve uniform one-point marginals (underpinning Theorem 2's conditional unbiasedness of $\hat{Z}$) and achieve $o(M^{-1})$ variance for smooth integrands; clipping to $[10^{-12}, 1 - 10^{-12}]$ breaks exact uniformity as noted in Section "Scope of the Guarantees".
- **Oates, Girolami & Chopin (2017)** (`oates2017control`) & **South et al. (2023)** (`south2023regularized`): Ground the split-half Stein control variate $\hat{\mu}_j^{\text{Stein}}$ (Proposition 1) and explain why regularization/clipping ($\hat{\beta}_{j,f} \in [0,1]$) is needed in finite samples.
- **Mengersen & Tweedie (1996)** (`mengersen1996rates`): Theorem 2.1 proves IMH is geometrically (uniformly) ergodic *if and only if* $w(z) = \tilde{p}(z)/q(z)$ is essentially bounded above. When $\hat{k} \ge 0.7$ signals unbounded tail weights, IMH loses geometric ergodicity—explaining the poor IMH ESS (6.2–15.1) on Poisson $d=202$.
- **Livingstone et al. (2019)** (`livingstone2019geometric`): Establishes geometric ergodicity of HMC under tail-growth conditions where IMH fails, theoretically justifying the switch from IMH to Laplace-preconditioned NUTS.

---

## 2. Anticipated Reviewer Objections & Preemptions

1. **"Your joint importance weights still suffer from the curse of dimensionality as $d_x$ grows."**
   - *Preemption*: Concede via **Chatterjee & Diaconis (2018)** and **Agapiou et al. (2017)**: on non-Gaussian conditionals, $\mathrm{KL}(p\|q)$ scales with $d_x$, which is *precisely* what the paper observes on Poisson $d=202$ ($\hat{k} \in [0.62, 0.85]$). Emphasize that (a) on Gaussian conditionals (Theorem 3), conditional weight variance is identically zero regardless of $d_x$, and (b) when $\hat{k} \ge 0.7$ (or $\hat{k} \ge 0.5$ with $\mathrm{ESS}/M < 0.05$), the algorithm detects the breakdown via **Vehtari et al. (2024)** and escalates to Laplace-preconditioned NUTS (**Livingstone et al. 2019**).

2. **"Why not use IMH instead of NUTS for escalation, since IMH reuses your frozen proposal?"**
   - *Preemption*: Cite **Mengersen & Tweedie (1996)**: IMH is geometrically ergodic iff $\operatorname{ess\,sup} \tilde{p}/q < \infty$. Escalation is triggered *specifically* when PSIS $\hat{k}$ indicates heavy/unbounded weight tails—the exact regime where IMH loses geometric ergodicity and sticks at high-weight states (observed empirically on Poisson $d=202$: IMH ESS 6.2–15.1 vs. Laplace-NUTS ESS 76.0–77.5).

3. **"Why materialize a dense $d_x \times d_x$ Hessian and pay $O(d_x^3)$ for Cholesky if you already use sparse coloring?"**
   - *Preemption*: Acknowledge via **Davis (2006)** and **George & Liu (1981)** that sparse Cholesky / nested dissection is required for spatial GMRFs with $d_x > 10^4$ (already noted in Discussion). Clarify that for $d_x \le 200$ in JAX/XLA, $\chi_g$-HVP star coloring eliminates the $O(d_x)$-pass AD bottleneck while dense batched Cholesky avoids irregular sparse-solve control flow on GPU/CPU vector units.

4. **"Your automatic partition ($c^{\text{probe}}, c^{\text{sym}}, k_{\max}=8$) and 2-point sparsity probe have no formal correctness guarantees."**
   - *Preemption*: Frame explicitly as a heuristic discovery layer (Section "Scope of the Guarantees"): even if a coordinate is misclassified or an edge is missed, any normalized finite proposal $q$ still satisfies Theorems 1, 2, and 4 (unbiased $\hat{Z}$, a.s. consistency of $\hat{I}_M$, and IMH invariance), though Theorem 3's zero-variance cancellation is lost and $\hat{k}$ will flag degraded proposal quality.

5. **"Can PSIS $\hat{k}$ miss multimodal or tail failures, and is split-half Stein unbiased after PSIS?"**
   - *Preemption*: Cite **Yao et al. (2018)** and the paper's own 30-case adversarial study (Section "What the diagnostics missed"): $\hat{k}$ is a local tail diagnostic on the sampled pool and cannot detect an unvisited separated mode. Likewise, Proposition 1 is a population identity; finite-sample bias from shared PSIS smoothing and self-normalization remains unquantified (cf. **South et al. 2023**).
