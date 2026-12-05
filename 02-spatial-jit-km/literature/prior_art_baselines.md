# Prior Art & Baselines: Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC

This document synthesizes verified prior art and direct baselines for **Paper 2: Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC** (fusing Harlequin #105 Spatial Tracing-JIT, #84 Krylov-Magnus Exponential HMC, and #20 Mixed-Precision `bf16`-Force / `fp64`-State HMC). Every citation below has been verified against published proceedings, journals, or arXiv records.

---

## 1. Literature Clusters

### 1.1 Locally Adaptive Step-Size & Reversible HMC
* **WALNUTS — Within-Orbit Adaptive Leapfrog NUTS** (`bou-rabee2026walnuts`): Bou-Rabee, Carpenter, Kleppe, and Liu (*JMLR*, 2026; arXiv:2506.18746) generalize NUTS by introducing a macro/micro timescale framework that adapts the leapfrog step size *within* a single trajectory. At fixed macro-time intervals, WALNUTS selects the largest dyadic micro-step size keeping local energy error below a threshold, preserving detailed balance via biased progressive state selection and reversible orbit construction.
* **Locally Adaptive Step Sizes for HMC** (`tran2026locally`): Tran, Kleppe, and Bou-Rabee (arXiv:2610.16506, 2026) formalize locally adaptive step-size procedures for HMC, NUTS, GHMC, and kinetic Langevin samplers using Hamiltonian, embedded-flow, and multi-resolution error criteria, relying on GIST-style reversibility corrections to handle reversibility breakdown.
* **GIST & Local Step-Size NUTS** (`bou-rabee2026gist`, `bou-rabee2024localgist`): Bou-Rabee, Carpenter, and Marsden (*Statistics Surveys*, 2026; arXiv:2404.15253) unify adaptive path-length HMC via Gibbs Self-Tuning (GIST), treating tuning parameters as auxiliary variables. Bou-Rabee, Carpenter, Kleppe, and Marsden (arXiv:2408.08259, 2024) extend GIST to local step-size adaptivity in NUTS, requiring conditional step-size probabilities in the acceptance ratio to preserve reversibility.
* **NGRHMC ("Connecting the Dots")** (`kleppe2022connecting`): Kleppe (*JCGS*, 2022; arXiv:2005.01285) uses state-dependent event rates and adaptive Runge-Kutta-Nyström ODE integrators on continuous PDMP trajectories without Metropolis corrections, trading exact MH invariance for negligible numerical bias.

### 1.2 Delayed Rejection HMC (DR-HMC)
* **DR-HMC** (`modi2024delayed`): Modi, Barnett, and Carpenter (*Bayesian Analysis*, 19(3):815–842, 2024) address multiscale targets by falling back to geometrically smaller leapfrog step sizes when an initial HMC proposal is rejected, preserving detailed balance via delayed-rejection Metropolis acceptance ratios.
* **DR-G-HMC** (`turok2024sampling`): Turok, Modi, and Carpenter (AISTATS; arXiv:2406.02741, 2024) extend delayed rejection to single-step Generalized HMC, sequentially shrinking step sizes upon rejection to navigate abrupt curvature changes without NUTS tree-building.

### 1.3 Exponential & Splitting Geometric Integrators for HMC
* **Exponential Integration for HMC** (`chao2015exponential`): Chao, Solomon, Michels, and Sha (*ICML*, PMLR 37:1142–1151, 2015) split stiff Hamiltonians using a **global Gaussian approximation** to isolate stiff oscillatory modes, integrating the linear/Gaussian part analytically via an exponential integrator and correcting nonlinear deviations via variation of constants.
* **Optimal Splitting & Processed Integrators** (`blanes2014numerical`, `blanes2021symmetrically`, `bou-rabee2018geometric`): Blanes, Casas, and Sanz-Serna (*SIAM J. Sci. Comput.*, 2014) and Blanes, Calvo, Casas, and Sanz-Serna (*SIAM J. Sci. Comput.*, 2021) design multi-stage splitting and symmetrically processed integrators that minimize finite-step-size energy errors in HMC compared to standard velocity Verlet. Bou-Rabee and Sanz-Serna (*Acta Numerica*, 2018) survey geometric integration theory for HMC.

### 1.4 Mixed-Precision & Hardware-Aware MCMC
* **Mixed-Precision MCMC Bounds** (`solinas2026neural`): Solinas, Valenti, Bou-Rabee, and Wiersema (*ICML*, PMLR 306:114287–114310, 2026; arXiv:2601.20782) derive general analytical bounds on the asymptotic bias of Metropolis-Hastings MCMC under reduced floating-point precision, validating half-precision sampling for Neural Quantum States (4×–20× GPU speedups).
* **Hardware-Accelerated & Vectorized Adaptive HMC** (`sountsov2024running`, `hoffman2021chees`, `sountsov2022snaper`): Sountsov, Carroll, and Hoffman (arXiv:2411.04260, 2024) analyze mapping MCMC onto GPUs/TPUs. Hoffman, Radul, and Sountsov (*AISTATS*, PMLR 130:3907–3915, 2021) introduce **ChEES-HMC** and Sountsov and Hoffman introduce **SNAPER-HMC** (`tfp.experimental.mcmc`) to adapt trajectory lengths across SIMD-parallel chains without dynamic tree control flow. Notably, these accelerator pipelines warn that implicit low-precision (`bfloat16`) matmuls inside leapfrog steps degrade energy conservation unless higher precision is enforced.

### 1.5 Riemannian Manifold HMC & GPU-Vectorized MCMC
* **RMHMC** (`girolami2011riemann`): Girolami and Calderhead (*JRSSB*, 73(2):123–214, 2011) equip parameter space with a position-dependent Riemannian metric (e.g., Fisher Information Matrix) and use a semi-explicit symplectic integrator for non-separable Hamiltonians, incurring $O(d^3)$ metric inversion/derivative costs per step.
* **SoftAbs RMHMC** (`betancourt2013general`): Betancourt (*GSI*, LNCS 8085:327–334, 2013; arXiv:1212.4693) regularizes indefinite Hessians via a smooth absolute value ($\lambda \coth(\alpha \lambda)$) on eigenvalues, requiring full $O(d^3)$ eigendecomposition per step.
* **BlackJAX & Vectorized FSM MCMC** (`cabezas2024blackjax`, `dance2025efficiently`): Cabezas, Corenflos, Lao, and Louf (arXiv:2402.10797, 2024) provide composable JAX-native MCMC primitives. Dance, Glaser, Orbanz, and Adams (*ICML*, PMLR 267; arXiv:2503.17405, 2025) reformulate adaptive MCMC (including NUTS and delayed rejection) as **Finite State Machines (FSMs)** to eliminate `vmap` lockstep synchronization stalls on GPUs, achieving up to 10× wall-clock speedups.

---

## 2. Exact Comparison Table vs. Direct Baselines

| Method | Spatial Adaptation Mechanism | Integrator Class | Reversibility / Detailed Balance | Precision Regime | Stiffness / Curvature Complexity | GPU Vectorization | Primary Limitation Addressed by Our Work |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **WALNUTS** (`bou-rabee2026walnuts`) | Within-orbit dyadic micro-step size $\epsilon_i$ at macro intervals | Homogeneous (Verlet / Leapfrog only) | Biased progressive selection + reversible micro-step schedule / GIST-style checks | Homogeneous (`fp64` or `fp32`) | Scalar step-size shrinkage; still $O(\kappa^{1/2})$ steps in stiff directions | Poor (`vmap` stalls on dynamic tree + variable micro-steps) | Cannot switch integrator class; homogeneous precision; dynamic tree divergence |
| **DR-HMC** (`modi2024delayed`) | Rejection-triggered fallback to geometrically smaller $\epsilon$ | Homogeneous (Verlet / Leapfrog only) | Delayed-rejection MH acceptance ratios across stages | Homogeneous (`fp64` or `fp32`) | Wastes rejected full-trajectory work before shrinking $\epsilon$ | Moderate (improved via FSMs in `dance2025efficiently`) | Reactive (only adapts *after* rejection); homogeneous precision; no exponential stiffness handling |
| **Chao et al. Exp-HMC** (`chao2015exponential`) | Static/global Gaussian splitting (no spatial switching) | Exponential integrator (global linear + variation of constants) | Time-reversible exponential splitting + MH correction | Homogeneous (`fp64` or `fp32`) | Requires global Gaussian covariance $O(d^3)$ or fixed global approximation | High (fixed control flow) | Global Gaussian approximation fails when stiffness is *spatially localized* or state-dependent |
| **RMHMC / SoftAbs** (`girolami2011riemann`, `betancourt2013general`) | Continuous position-dependent metric $G(\theta)$ | Implicit / semi-explicit generalized leapfrog | Symplectic + reversible fixed-point iterations | Homogeneous (`fp64`) | $O(d^3)$ dense Hessian/FIM factorization + fixed-point solves per step | Poor (sequential implicit solves + $O(d^3)$ memory) | Prohibitive $O(d^3)$ scaling in high dimensions |
| **Spatial-JIT KM-HMC (Ours)** | Spatial Tracing-JIT regime switching between standard and stiff zones | **Heterogeneous**: Leapfrog (flat) $\leftrightarrow$ Shifted Krylov-Magnus (stiff) | **Fast-Set Closure**: symmetric regime partition $\implies$ **zero reverse-check** overhead | **Heterogeneous**: `bf16` force/HVP matvecs + `fp64` canonical state & MH | **Local matrix-free $O(md)$** shifted Krylov-Magnus; zero Lanczos truncation bias | High (batched Krylov / JIT-compiled spatial kernels) | — |

---

## 3. Exact Novelty Boundary

Paper 2 occupies a strictly distinct intersection that none of the prior baselines achieve simultaneously:

1. **Heterogeneous Precision (`bf16` Force / `fp64` State):**
   All direct HMC baselines (WALNUTS, DR-HMC, Chao et al. Exp-HMC, RMHMC, SoftAbs) assume homogeneous floating-point precision (`fp64` or `fp32`), and accelerator MCMC guides (`sountsov2024running`, `hoffman2021chees`) explicitly warn against `bfloat16` inside leapfrog integration. While `solinas2026neural` bound asymptotic bias for half-precision MH sampling in Variational Monte Carlo for quantum states, they do not couple `bf16` force/Hessian-vector-product (HVP) evaluations with `fp64` canonical phase-space state accumulation and exact `fp64` Hamiltonian MH acceptance.

2. **Integrator Class Switching (Not Merely Step-Size Adaptation):**
   WALNUTS (`bou-rabee2026walnuts`), DR-HMC (`modi2024delayed`), DR-G-HMC (`turok2024sampling`), and Tran et al. (`tran2026locally`) all remain within a **single integrator class** (explicit symplectic leapfrog) and adapt only the scalar step size $\epsilon$. In stiff regimes (e.g., $\kappa \gg 1$), shrinking $\epsilon$ scales work as $O(\kappa^{1/2})$. Conversely, Chao et al. (`chao2015exponential`) use an exponential integrator **globally** via a fixed Gaussian approximation. Our Spatial Tracing-JIT dynamically switches **integrator class** per trajectory segment—using cheap `bf16`-force leapfrog in well-conditioned regions and invoking local exponential Krylov-Magnus integration only when entering stiff/high-curvature regions.

3. **Fast-Set Closure with Zero Reverse-Check Overhead:**
   Reversible adaptive step-size methods (WALNUTS, GIST-NUTS `bou-rabee2024localgist`, `tran2026locally`) must either perform explicit backward-orbit reversibility checks (which can cause rejections/recomputation) or augment the MH acceptance ratio with conditional step-size selection probabilities. By enforcing **Fast-Set Closure**—a symmetric spatial regime predicate invariant under momentum reversal $(q, p) \mapsto (q, -p)$ and trajectory endpoint closure—our method guarantees exact time-reversibility by construction with **zero reverse-check** evaluations.

4. **Local Matrix-Free $O(md)$ Shifted Krylov-Magnus with Zero Lanczos Truncation Bias:**
   RMHMC (`girolami2011riemann`) and SoftAbs (`betancourt2013general`) require $O(d^3)$ dense metric inversion or eigendecomposition, and Chao et al. (`chao2015exponential`) rely on a global Gaussian covariance. Our inner stiff solver operates **locally and matrix-free** in $O(md)$ time ($m \ll d$ Krylov dimension) using shifted Krylov-Magnus propagation, while eliminating Lanczos/Krylov truncation bias from the Metropolis-Hastings target invariance.
