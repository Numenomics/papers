# Prior Art & Empirical Baselines Synthesis (Paper 08)

Reference bibliography: [prior_art_baselines.bib](file:///home/m0hawk/.t3/worktrees/numenomics/t3-28597157-3883d57f53c3f5f7/papers/08-polished-blackbox-inla/literature/prior_art_baselines.bib) (24 verified entries).

## 1. Classical & Modern INLA (Deterministic Marginalization)
- **Rue, Martino & Chopin (2009)** (`rue2009inla`) and **Rue et al. (2017)** (`rue2017inla`) established INLA for latent Gaussian models (LGMs), integrating out $x \in \mathbb{R}^{d_x}$ via nested Laplace approximations over a low-dimensional hyperparameter grid/CCD in $\theta \in \mathbb{R}^{d_\theta}$.
- **Chiuchiolo, Van Niekerk & Rue (2022)** (`chiuchiolo2022extended`) extended the simplified Laplace strategy with 4th-order expansions and extended skew-normal fits for skewed marginals.
- **Van Niekerk et al. (2023)** (`vanniekerk2023inla`) and **Van Niekerk & Rue (2024)** (`vanniekerk2024lowrank`) modernized R-INLA by replacing costly per-marginal Laplace steps with a low-rank variational Bayes correction to the conditional Gaussian mean.
- **Gap vs. Paper 08:** All R-INLA variants require explicit LGM specification (Gaussian prior on $x$, user-declared $\theta$ vs. $x$ split) and remain approximate when conditionals are strongly non-Gaussian or $d_x$ grows (`shun1995laplace`). Paper 08 discovers $(I_\theta, I_x)$ automatically from $\ell(z) = \log \tilde{p}(z)$ and targets the exact joint posterior via importance weights $w = \tilde{p}/q$.

## 2. Extended Gaussian Quadrature (`aghq`)
- **Stringer, Brown & Stafford (2023)** (`stringer2023aghq`) and **Bilodeau, Stringer & Tang (2024)** (`bilodeau2024aghq`) generalize Tierney–Kadane (`tierney1986accurate`) and INLA to *extended* LGMs using adaptive Gauss–Hermite quadrature (`aghq`) over $\theta$ combined with an inner Laplace approximation for $x \mid \theta$.
- **Gap vs. Paper 08:** `aghq` assumes a user-supplied $(\theta, x)$ partition and relies on the inner Laplace approximation without joint $( \theta, x )$ importance polishing, so inner-Laplace bias persists on non-Gaussian conditionals.

## 3. AD-Laplace: TMB & Stan Embedded Laplace
- **Skaug & Fournier (2006)** (`skaug2006automatic`, ADMB-RE) and **Kristensen et al. (2016)** (`kristensen2016tmb`, `TMB`) combine automatic differentiation, sparse Hessian coloring, and inner Laplace approximations for marginal likelihoods, with optional importance sampling checks in `TMB`.
- **Margossian et al. (2020)** (`margossian2020embedded`) and **Margossian (2023)** (`margossian2023general`) embed an adjoint-differentiated Laplace approximation inside Stan's HMC (`laplace_marginal`), scaling to high-dimensional hyperparameters without requiring manual 3rd-order likelihood derivatives.
- **Gap vs. Paper 08:** Both `TMB` and Stan `laplace_marginal` require the user to specify the latent block $x$ and (in Stan) sample $\theta$ against the *approximate* Laplace marginal rather than polishing the joint $(\theta, x)$ target.

## 4. Hybrid INLA-MCMC, IS-INLA, and Corrected ILA
- **Gómez-Rubio & Rue (2018)** (`gomezrubio2018mcmcinla`) and **Berild et al. (2022)** (`berild2022isinla`) wrap INLA inside MCMC or importance sampling over an *outer* subset of parameters, leaving the remaining latent field approximated by INLA.
- **Lai, Margossian & Sheldon (2026)** (`lai2026corrected`, NeurIPS 2026 Spotlight) is the closest recent methodological relative: it corrects the Integrated Laplace Approximation (ILA) for LGMs via importance sampling (with RQMC, pseudo-marginalization, and AD-HMC) to recover asymptotic exactness.
- **Distinction of Paper 08:** Paper 08 (i) operates as a black box on $\ell(z)$ using third-derivative/symmetric curvature-coupling probes for automatic $(I_\theta, I_x)$ partitioning and 2-probe greedy star coloring for sparse $H_{xx}$, (ii) pairs a frozen defensive Student-$t$ mixture (`owen2000safe`) with PSIS $\hat{k}$ diagnostics (`vehtari2024psis`) and split-half Stein control variates (`oates2017control`), and (iii) escalates to 4-chain Laplace-preconditioned NUTS when $\hat{k}$ or ESS triggers.

## 5. Black-Box Marginalization & Empirical Baselines
- **Automatically Marginalized MCMC:** **Lai et al. (2023)** (`lai2023automatically`) automatically detect and marginalize tractable latent variables in probabilistic programs at the graph/IR level; Paper 08 instead detects latent blocks numerically from $\nabla^3 \ell(z)$ on any differentiable log-density and handles non-conjugate conditionals via Laplace + joint IS/NUTS.
- **Fast VI & Compiled NUTS Baselines:** Paper 08 benchmarks against **Pathfinder** (`zhang2022pathfinder`), **BlackJAX** (`cabezas2024blackjax`), **CmdStan**, and **nutpie** via **BridgeStan** (`roualdes2023bridgestan`; Fisher-divergence preconditioning in `seyboldt2026fisher`). Note that Paper 08's current empirical section omits direct head-to-head runs against R-INLA, TMB, `aghq`, Stan `laplace_marginal`, and `lai2026corrected`.
