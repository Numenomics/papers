# Prior Art & Empirical Baselines Notes (`15-cascade`)

Currently [manuscript/references.bib](../manuscript/references.bib) has only 3 entries (`hoffman2014nuts`, `vehtari2021rank`, `delmoral2006sequential`). The 22 verified entries in [prior_art_baselines.bib](prior_art_baselines.bib) cover the missing prior art and empirical baselines for both [manuscript/main.typ](../manuscript/main.typ) and [manuscript/coupled.typ](../manuscript/coupled.typ).

## 1. Mapping to `manuscript/main.typ`

### Section: *From the reference distribution to the posterior* (lines 25–43)
- **Pilot proposal fitting & basin search** (line 25: *"The pilot searches for distinct basins and fits local approximations with a defensive tail component."*):
  - `@zhang2022pathfinder` — Pathfinder: parallel quasi-Newton variational inference along optimization trajectories, fitting local multivariate normal approximations and combining them via importance resampling.
  - `@hesterberg1995weighted` — Defensive mixture distributions to bound importance weights and prevent infinite variance.
  - `@owen2000safe` — Safe and effective importance sampling (defensive mixtures combined with control variates).
  - `@cornuet2012adaptive` — Adaptive multiple importance sampling (AMIS), updating mixture proposals across iterations while reusing past samples.
  - `@vehtari2024psis` — Pareto smoothed importance sampling (PSIS) for stabilizing importance weights and diagnosing tail heaviness ($\hat{k}$).
- **Adaptive SMC, CESS tempering, & frozen-schedule replay** (lines 27–41; currently cites only `@delmoral2006sequential` on line 40):
  - `@delmoral2012adaptive` — Theoretical analysis (FCLTs, concentration) of ESS-triggered adaptive resampling in SMC.
  - `@zhou2016toward` — Introduces Conditional Effective Sample Size (CESS) for choosing temperature increments $\beta_t - \beta_{t-1}$ (directly referenced on line 40: *"The pilot chooses increments using conditional effective sample size."*).
  - `@beskos2016convergence` — WLLN and CLT for adaptive SMC (adapting tempering parameters/kernels from sample history).
  - `@buchholz2021adaptive` — Adaptive tuning of HMC kernels (step size, trajectory length, mass matrix) inside SMC.
  - `@dau2022wastefree` — Waste-free SMC: recycling all intermediate MCMC rejuvenation states as particles rather than discarding them, a key contrast/complement to Cascade's frozen-schedule SMC and stationary-chain handoff.

### Section: *What finished within the deadline?* (lines 74–95)
- **Benchmark suite & samplers** (lines 76–78):
  - `@magnusson2025posteriordb` — `posteriordb` standardized Bayesian model and reference-draw benchmark suite (context for the 24-entry posterior suite and Neal's 10D funnel).
  - `@neal2003slice` — Introduces Neal's 10D funnel (`v ~ N(0, 9)`, `x_j | v ~ N(0, exp(v))`) referenced on lines 76 and 102.
  - `@seyboldt2026preconditioning` — Fisher-divergence mass-matrix adaptation (`FisherGM`) underlying `nutpie` (line 78).
  - `@carpenter2017stan` — Stan / CmdStan reference for HMC/NUTS baselines in `posteriordb`.
- **Convergence diagnostics** (line 92: *"Cascade reports the larger of nested and split diagnostics on stationary runs."*):
  - `@margossian2025nested` — Nested $\widehat{R}$ for many short chains / superchains, complementing `@vehtari2021rank` (rank-normalized split $\widehat{R}$).

### Section: *Stopping rules and Gaussian elimination* (lines 96–105)
- `@neal2003slice` — Analytic Gaussian elimination vs. joint sampling on Neal's 10D funnel (line 102).

---

## 2. Mapping to `manuscript/coupled.typ`

### Section: *The construction* & *What survives Metropolis correction?* (lines 5–42)
- **Independence Metropolis-Hastings (IMH)** (line 7, 39):
  - `@tierney1994markov` — Foundational ergodicity and transition-kernel theory for independence Metropolis-Hastings.
- **Stratification, antithetic variates, & RQMC** (lines 37–39):
  - `@owen2013monte` — Comprehensive reference on antithetic variates, Latin hypercube sampling, and randomized quasi-Monte Carlo (RQMC) variance reduction.
  - `@gerber2015sequential` — Sequential Quasi-Monte Carlo (SQMC), embedding RQMC point sets into SMC particle populations.

### Section: *Relation to earlier work* (lines 43–49)
- Line 45 currently uses raw hyperlinks for Craiu & Meng (2005) and Choromanski et al. (2019). Replace with formal citations:
  - `@craiu2005multiprocess` — Antithetic coupling of parallel Markov chains (`arXiv:math/0505631`).
  - `@choromanski2019unifying` — Orthogonal Monte Carlo variance reduction (ICML 2019).
- Also relevant to add alongside them:
  - `@craiu2007acceleration` — Antithetic and stratified/QMC proposals in Multiple-Try Metropolis (MTM), directly related to coupled proposal blocks before acceptance.
  - `@owen2013monte` and `@gerber2015sequential` — Broader RQMC/stratification context.

### Section: *Does the extra step explain the gain?* (lines 51–76)
- **Benchmark targets & evaluation metrics** (lines 56–61):
  - `@neal2003slice` — 10D funnel target and neck event probabilities (lines 56, 59).
  - `@gretton2012kernel` — Three-scale Gaussian-kernel Maximum Mean Discrepancy (MMD) used as the kernel discrepancy metric (line 61).
