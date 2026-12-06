# Literature Notes & Positioning: Paper 10 — Coalescence Engineering for Unbiased Parallel HMC

## 1. Research Problem & Core Positioning

Modern accelerator hardware (GPUs/TPUs via JAX and BlackJAX) makes running thousands of parallel Markov chains cheap, whereas running a single chain sequentially for $10^5$ steps remains wall-clock bottlenecked. Parallel MCMC faces a fundamental statistical obstacle: **finite-time burn-in bias** does not vanish when averaging $R$ independent short chains.

Two competing paradigms address the many-short-chains regime:
1. **Heuristically tuned parallel HMC with diagnostics** (ChEES-HMC, Hoffman et al. 2021; MEADS, Hoffman & Sountsov 2022; adaptive MALT, Riou-Durand et al. 2023; Nested $\hat{R}$, Margossian et al. 2025): achieve fast wall-clock mixing on GPUs, but provide no finite-sample unbiasedness guarantee; any residual initialization bias is amplified by $\sqrt{R}$ in RMSE as parallelism $R$ grows.
2. **Unbiased MCMC via couplings and the Glynn--Rhee telescoping estimator** (Glynn & Rhee 2014; Jacob, O'Leary & Atchadé 2020; Heng & Jacob 2019): eliminates initialization bias *exactly* in finite time by running coupled pairs $(X_t, Y_{t-L})$ until exact coalescence $\tau = \inf\{t \ge L : X_t = Y_{t-L}\}$ and averaging $R$ independent unbiased replicates.

**Paper 10's positioning:** Existing coupled HMC methods (Heng & Jacob 2019; Xu et al. 2021) establish proof-of-concept unbiased HMC, while probability theory (Bou-Rabee, Eberle & Zimmer 2020; Bou-Rabee & Eberle 2021, 2023) proves contraction rates for two-scale and reflection couplings. However, **a large practical gap remains between theoretical coupling constructions and high-throughput, low-variance unbiased parallel HMC on anisotropic, curved, and real-world Bayesian posteriors** (e.g., `posteriordb`, Neal's funnel, Rosenbrock valleys). Paper 10 bridges this gap via **coalescence engineering**: systematically designing pilot-conditioned frozen preconditioning, two-scale whitened reflection--maximal MALA + synchronous HMC mixtures, and $L$-lag / control-variate variance reduction so that exact finite-sample unbiasedness is preserved without sacrificing GPU-parallel efficiency.

---

## 2. Literature Synthesis by Stream

### Stream A: Unbiased Estimation via Couplings & Glynn--Rhee Telescoping
- **Foundations:** Propp & Wilson (1996) introduced Coupling From The Past (CFTP) for exact sampling, which requires monotonicity/bounding chains unavailable for general continuous posteriors. McLeish (2011), Glynn & Rhee (2014), and Rhee & Glynn (2015) developed randomized telescoping debiasing estimators.
- **Unbiased MCMC Framework:** Jacob, O'Leary & Atchadé (2020, *JRSSB*) unified coupled chains with the time-averaged Glynn--Rhee estimator:
  $$H_{k:m}(X, Y) = \frac{1}{m - k + 1} \sum_{t=k}^{m} h(X_t) + \sum_{t=k+1}^{\tau - 1} \min\!\left(1, \frac{t - k}{m - k + 1}\right)\bigl(h(X_t) - h(Y_{t-1})\bigr).$$
  Provided $X_0, Y_0 \sim \pi_0$ identically, both marginals follow the exact $\pi$-invariant kernel $P$, the chains stay faithful ($X_t = Y_{t-1}$ for all $t \ge \tau$), and $\mathbb{E}[\tau] < \infty$ with moment conditions on $h$, $\mathbb{E}[H_{k:m}] = \pi(h)$ **exactly**.
- **Extensions:** Vanetti & Doucet (2020, discussion of Jacob et al. 2020) and Biswas, Jacob & Vanetti (2019, *NeurIPS*) introduced **$L$-lag couplings** ($X_t$ paired with $Y_{t-L}$), yielding both non-asymptotic TV upper bounds and lower-variance unbiased estimators when $L$ is matched to the mixing time. Craiu & Meng (2022, *Statistica Sinica*) combined $L$-lag couplings with control variates ("Double Happiness") to further deflate estimator variance. Middleton et al. (2020), Jacob, Lindsten & Schön (2020), van den Boom et al. (2022), and Ruzayqat, Chada & Jasra (2023) extended unbiased couplings to intractable targets, particle filters, and underdamped Langevin dynamics.

### Stream B: Coupled HMC & Contraction Theory
- **Heng & Jacob (2019, *Biometrika*):** First practical unbiased HMC algorithm. Uses a mixture kernel combining **synchronously coupled HMC** (shared momentum and integration time, probability $1-\gamma$) with a **maximal-coupled random-walk Metropolis (RWMH)** kernel (probability $\gamma$) to achieve exact coalescence once synchronous HMC brings the chains close. *Limitation:* RWMH coalescence degrades rapidly with dimension $d$ and anisotropy, and unpreconditioned synchronous HMC struggles when curvature varies strongly across coordinates.
- **Bou-Rabee, Eberle & Zimmer (2020, *Ann. Appl. Probab.*):** Proved quantitative Wasserstein contraction for HMC using a **two-scale coupling** that switches between synchronous coupling (when chains are close or in contractive regions) and reflection coupling of the initial momenta (when chains are far apart / in non-convex regions).
- **Bou-Rabee & Eberle (2021, *SPDE:AC*; 2023, *Bernoulli*) & Bou-Rabee & Schuh (2023, *EJP*):** Extended two-scale couplings to **preconditioned HMC** in infinite dimensions and established explicit mixing-time guarantees for unadjusted HMC; Mangoubi & Smith (2021) analyzed continuous HMC contraction on strongly log-concave targets; Durmus & Eberle (2024) quantified high-dimensional asymptotic bias of inexact MCMC, underscoring why Metropolis-adjusted exactness matters in high $d$.
- **Xu, Fjelde, Sutton & Ge (2021, *AISTATS*):** Constructed couplings for **multinomial HMC** (bridging toward NUTS-style trajectory sampling) using optimal transport for multinomial index selection. Achieved smaller meeting times and higher hyperparameter robustness than Heng & Jacob (2019) on 1,000D Gaussians, logistic regression, and log-Gaussian Cox processes, though optimal-transport multinomial coupling adds per-step complexity and still requires careful preconditioning on curved targets.

### Stream C: Reflection--Maximal Couplings & Metropolis--Hastings Coupling Optimality
- **Continuous & Discrete Reflection Couplings:** Lindvall & Rogers (1986) and Eberle (2016, *PTRF*; Eberle, Guillin & Zimmer 2019; Eberle & Majka 2019) established reflection couplings as the sharp tool for dimension-free contraction of diffusions and Langevin chains. Thorisson (2000) provides the general mathematical framework.
- **Maximal Couplings of MH:** Wang, O'Leary & Jacob (2021, *AISTATS*) analyzed maximal couplings of Metropolis--Hastings kernels (including reflection--maximal proposals paired with common-uniform acceptance) and showed how proposal coupling geometry governs meeting probabilities in high dimensions.
- **High-Dimensional Diagnostics:** Biswas, Bhattacharya, Jacob & Johndrow (2022, *JRSSB*) and Biswas & Mackey (2024, *JASA*) demonstrated that well-engineered couplings yield tight, non-asymptotic TV and Wasserstein convergence bounds even at $d \sim 10^4\text{--}10^5$.

### Stream D: HMC Preconditioning, Parallel Samplers & Benchmarks
- **HMC / MALA Foundations:** Duane et al. (1987), Roberts & Tweedie (1996), Roberts & Rosenthal (1998), Neal (2011), Girolami & Calderhead (2011), Beskos et al. (2013), Hoffman & Gelman (2014), Bou-Rabee & Sanz-Serna (2017), Betancourt (2017).
- **Many-Short-Chains GPU Samplers:** Hoffman, Radul & Sountsov (2021, ChEES-HMC), Hoffman & Sountsov (2022, MEADS), Riou-Durand et al. (2023, adaptive MALT), and Margossian et al. (2025, Nested $\hat{R}$). These define the modern parallel-HMC compute model (vectorized fixed-length or randomized trajectories in JAX/BlackJAX) that Paper 10 targets—while upgrading from asymptotically biased short chains to **exact finite-sample unbiasedness**.
- **Ecosystem & Benchmarks:** Stan (Carpenter et al. 2017), JAX (Bradbury et al. 2018), BlackJAX (Cabezas et al. 2024), Neal's funnel (Neal 2003), and `posteriordb` (Magnusson et al. 2025).

---

## 3. Identified Research Gaps

1. **RWMH Coalescence Bottleneck in Heng & Jacob (2019):** Pairing synchronous HMC with isotropic RWMH maximal coupling forces either tiny RWMH steps (high acceptance, tiny meeting probability) or large RWMH steps (vanishing acceptance in $d \ge 10$). Replacing RWMH with **whitened, gradient-informed two-scale reflection--maximal MALA** uses exact score geometry to align proposal means before reflection--maximal coupling.
2. **Anisotropy & Scale-Mismatch in Coupled HMC:** Without preconditioning, synchronous HMC contracts slowly along stiff directions and reflection MALA's whitened mean gap $\beta = (L^{-1}(x - y) + d_x - d_y)/\sigma$ is inflated by condition number $\kappa(\Sigma)$. A **pilot-conditioned frozen Cholesky preconditioner** $L = \mathrm{chol}(\Sigma_0)$ with shrunk covariance and pilot-matched step scales resolves anisotropy while **strictly preserving unbiasedness** via the law of total expectation (conditioning on the pilot $\mathcal{F}_{\text{pilot}}$).
3. **Single-Scale vs. Two-Scale Coalescence:** A single MALA step size $\sigma$ faces a trade-off: small $\sigma$ gives high MH acceptance when $\|L^{-1}(x-y)\|$ is small, whereas larger $\sigma$ is needed to bridge meso-scale gaps when chains sit in slightly separated regions of a curved valley. A **two-scale reflection--maximal MALA** mixture $(\sigma_{\text{small}}, \sigma_{\text{big}})$ paired with synchronous preconditioned HMC decouples macro-contraction (HMC), meso-bridging ($\sigma_{\text{big}}$), and micro-coalescence ($\sigma_{\text{small}}$).
4. **Silent Unbiasedness Violations in Ad-Hoc Engineering:** Practical attempts to speed up coalescence frequently break exact unbiasedness—e.g., pair-rescue teleports, truncating the Glynn--Rhee sum at a hard cap, adapting step sizes/preconditioners during the coupled phase, mismatched $X_0, Y_0$ marginals, or inconsistent gradient clipping that breaks leapfrog volume preservation/reversibility. Paper 10 codifies a **formal exactness contract** and automated statistical verification suite (all-coordinate $z$-score tests on rotated Gaussians and analytic targets).
5. **Vectorized Parallelism & Cost-Variance Trade-off:** On GPUs/CPUs, naive `vmap` over variable-length meeting times $\tau_r$ suffers from **straggler overhead** ($\max_{r \le R} \tau_r$). Analyzing tail behavior of $\tau$, tuning $(k, m, L)$, and combining $L$-lag / control variates (Craiu & Meng 2022) with early-masking or asynchronous batching in JAX/BlackJAX is largely unexplored in the unbiased HMC literature.

---

## 4. Exact Key Results & Baselines to Beat

### Primary Baselines for Experimental Comparison
1. **Heng & Jacob (2019) Coupled HMC (`HJ19`):** Synchronous HMC + maximal-coupled RWMH mixture, with lag $L = 1$ and $L > 1$.
2. **Single-Scale Coupled Preconditioned MALA (`R-MALA`):** Reflection--maximal MALA without synchronous HMC contraction (baseline ablation).
3. **Unpreconditioned / Isotropic Coupled HMC + Reflection MALA (`Iso-CHMC`):** Ablation isolating the effect of pilot-conditioned Cholesky whitening.
4. **Multinomial Coupled HMC (`Xu21`, Xu et al. 2021):** Where applicable on moderate-to-high dimensional targets (e.g., 100D–1000D Gaussians, logistic regression).
5. **Biased Many-Short-Chains HMC (`BlackJAX` / ChEES-HMC / NUTS):** Matched gradient-evaluation budget to demonstrate the bias--variance crossover where unbiased parallel HMC beats biased short chains in RMSE as replicate count $R$ increases.

### Quantitative Targets & Metrics
- **Meeting Time $\tau$:** Mean, median, 95th/99th percentile (tail heaviness governs GPU straggler cost and Glynn--Rhee variance).
  - *Internal prototype benchmark reference (for engineering calibration, not cited as external prior art):* On our multi-target synthetic suite (including 10D Rosenbrock and ill-conditioned targets), moving from unpreconditioned coupled MALA to pilot-conditioned synchronous HMC + two-scale whitened reflection MALA reduced mean meeting time from $128.8 \to 72.5$ (held-in) and $153.2 \to 17.5$ (held-out), and RMSE from $35.18 \to 21.15$ (held-in) and $30.82 \to 1.21$ (held-out). Paper 10 aims to push curved-valley (Rosenbrock, Neal's funnel) meeting times and RMSE substantially lower via randomized trajectory lengths, $L$-lag coupling, and control variates.
- **Unbiasedness Verification (Exactness Gate):** Multi-replicate $t$-test / $z$-score across all coordinates on randomized rotated Gaussians and analytic targets (no truncation, no rescue resets, finite $\tau$, zero systematic bias).
- **Efficiency Metrics:**
  - Gradient evaluations per effective independent unbiased replicate ($\text{E}[\text{grad evals}] \times \text{Var}(H_{k:m})$ — asymptotic variance--cost product, Glynn & Rhee 2014).
  - Wall-clock throughput on vectorized JAX execution as parallelism $R \in \{16, 64, 256, 1024\}$ scales.
- **Benchmark Suite:**
  - *Synthetic geometry stress tests:* Ill-conditioned rotated Gaussians ($d \in \{10, 50, 100, 500\}$), 10D Rosenbrock banana valley, Neal's 10D funnel (Neal 2003), heavy-tailed Student-$t$ ($d = 10$).
  - *Real-world Bayesian posteriors (`posteriordb`, Magnusson et al. 2025):* Eight Schools (centered & non-centered), German Credit / Pima Bayesian logistic regression, hierarchical Radon / linear mixed models, and log-Gaussian Cox process.
