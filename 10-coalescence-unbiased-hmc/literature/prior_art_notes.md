# Prior Art & Empirical Baselines: CE-HMC (Paper 10)

Concise synthesis of the 24 verified references in `prior_art_baselines.bib`, organized by how they position and stress-test **Coalescence Engineering for Unbiased Parallel HMC (CE-HMC)**.

---

## 1. Unbiased MCMC & Debiasing Foundations
- **Glynn & Rhee (2014)** (`glynn2014exact`): Establishes the telescoping-sum debiasing identity for Markov chain equilibrium expectations under geometric ergodicity and moment conditions. CE-HMC's Proposition 1 adapts this conditionally on the frozen pilot $\sigma$-algebra $\mathcal{F}_{\text{pilot}}$.
- **Jacob, O'Leary & Atchadé (2020)** (`jacob2020unbiased`): Operationalizes Glynn–Rhee debiasing via faithful couplings of MCMC kernels ($X_t, Y_{t-L}$), introducing time-averaged estimators $H_{k:m}$ and parallel unbiased estimation.
- **Middleton et al. (2020)** (`middleton2020unbiased`): Extends unbiased MCMC to intractable targets and analyzes polynomial-tail meeting regimes—relevant to CE-HMC's caveat on Student-$t$ and hierarchical posteriors where geometric meeting tails are not proved.
- **Pollock et al. (2020)** (`pollock2020quasi`): Quasi-stationary Monte Carlo and the ScaLE algorithm provide an alternative exact/unbiased paradigm via killed diffusions and SMC without Metropolis–Hastings accept–reject steps, serving as a conceptual contrast to coupled-chain debiasing.

## 2. Coupled HMC, Multiscale & Dimension-Free Theory
- **Heng & Jacob (2019)** (`heng2019unbiased`): Primary empirical baseline (**HJ19** / **Precond-HJ19** in CE-HMC). Combines synchronous HMC (shared momentum and randomized leapfrog) with a maximally coupled random-walk Metropolis (RWMH) kernel to enable exact coalescence. CE-HMC replaces the RWMH coalescence kernel with two-scale reflection-maximal MALA in whitened coordinates, achieving $1.65\times$–$5.62\times$ lower variance$\times$cost on anisotropic Gaussians and Student-$t$ in matched-pilot comparisons.
- **Bou-Rabee, Eberle & Zimmer (2020)** (`bourabee2020coupling`): Proves quantitative Wasserstein contraction for HMC using a two-scale / reflection-type coupling on momenta and positions.
- **Bou-Rabee & Eberle (2021, 2023); Bou-Rabee & Schuh (2023)** (`bourabee2021twoscale`, `bourabee2023mixing`, `bourabee2023meanfield`): Establish dimension-free mixing and two-scale coupling guarantees for preconditioned and unadjusted HMC in infinite-dimensional and mean-field regimes, motivating CE-HMC's preconditioned two-scale design.
- **Camrud et al. (2023)** (`camrud2023second`): Derives second-order quantitative coupling bounds for unadjusted generalized HMC (GHMC).
- **Xu et al. (2021)** (`xu2021couplings`): Couples multinomial trajectory selection in HMC (NUTS-style) rather than fixed/randomized leapfrog counts; noted in CE-HMC as an unimplemented comparator.
- **Ruzayqat, Chada & Jasra (2023); Chada et al. (2023)** (`ruzayqat2023unbiased`, `chada2023unbiased`): Extend unbiased coupled estimation to underdamped/kinetic Langevin dynamics (including inexact-gradient regimes).

## 3. Reflection-Maximal Couplings & High-Dimensional Scaling
- **Eberle (2016)** (`eberle2016reflection`): Foundational contraction theory for reflection couplings of diffusions.
- **Wang, O'Leary & Jacob (2021)** (`wang2021maximal`): Formalizes maximal and reflection-maximal couplings for Metropolis–Hastings kernels, directly underpinning CE-HMC's scale-invariant reflection-maximal MALA step.
- **Papp & Sherlock (2025)** (`papp2025scalable`): Shows that standard reflection couplings fail to contract at optimal high-dimensional RWM scaling on non-spherical/anisotropic targets unless step sizes are shrunk, proposing low-rank modifications to synchronous couplings. This theoretical bottleneck directly explains why isotropic/unpreconditioned coupled samplers stall on anisotropic targets ($\kappa = 10^4$) and reinforces CE-HMC's reliance on affine/Hessian/QTM preconditioning.

## 4. $L$-Lag Couplings, Control Variates & Streaming Memory
- **Biswas, Jacob & Vanetti (2019)** (`biswas2019estimating`): Introduces $L$-lag couplings for total variation convergence diagnostics and the multiplicity-weight regrouping that enables CE-HMC's $O(d+p)$ streaming estimator (Remark 1). Note CE-HMC's warning: censored batches must return trivial TV bound $1$ rather than substituting the cap $\tau_{\max}$.
- **Craiu & Meng (2022)** (`craiu2022double`): Demonstrates variance reduction for $L$-lag coupled estimators via control variates fitted on pilot/auxiliary information.
- **Oates, Girolami & Chopin (2017); South et al. (2023)** (`oates2017control`, `south2023regularized`): Develop Stein/zero-variance control functionals and ridge-regularized ZV-CV for high dimensions, directly informing CE-HMC's frozen Phase-1 degree-1 and degree-2 Langevin–Stein control variates (which cut variance without extra Phase-2 gradient calls).

## 5. Parallel Many-Chain & Multimodal Baselines
- **Hoffman, Radul & Sountsov (2021); Hoffman & Sountsov (2022)** (`hoffman2021adaptive`, `hoffman2022tuning`): ChEES-HMC and MEADS tune parallel many-chain HMC on accelerators without removing initialization bias.
- **Margossian et al. (2025)** (`margossian2025nested`): Nested $\hat{R}$ diagnoses convergence of many short parallel chains, complementing CE-HMC's bias-elimination and single-pair leverage diagnostics.
- **Syed et al. (2022)** (`syed2022nonreversible`): Non-reversible parallel tempering provides a scalable baseline for multimodal targets where CE-HMC's single-basin pilot and fast intra-mode coalescence can mask missing modes and produce misleadingly small median meeting times.
