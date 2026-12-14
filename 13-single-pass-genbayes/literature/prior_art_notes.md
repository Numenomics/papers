# Prior Art & Empirical Baselines Notes — Paper 13 (`13-single-pass-genbayes`)

Synthesis of verified primary sources in [`prior_art_baselines.bib`](prior_art_baselines.bib) (25 entries) and how they map to the claims, baselines, and positioning of *Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges*.

## 1. Generalized Bayes & Learning-Rate Selection Baselines

- **Foundations & Tempered/Loss-Based Posteriors**: `bissiri2016general` formalizes coherent belief updating with general additive losses $\pi_\eta(\theta \mid y) \propto \pi(\theta)\exp(-\eta L(\theta))$. Related contraction, robustness, and divergence formulations include fractional posteriors (`bhattacharya2019bayesian`), coarsened posteriors (`miller2019robust`), general divergence updating (`jewson2018principles`), Generalized Variational Inference (`knoblauch2022optimization`, Rule of Three), and intractable-likelihood generalized Bayes (`matsubara2022robust`).
- **Plug-in / Single-Fit Learning-Rate Methods**:
  - `holmes2017assigning`: matches expected information gain between the power likelihood and prior/data-based Fisher-information diagnostics.
  - `lyddon2019general`: introduces the loss-likelihood bootstrap and the precision-trace criterion $\eta_{\text{Lyddon}} = \operatorname{tr}(H B^{-1} H) / \operatorname{tr}(H)$ (where $B = \sum_i g_i g_i^\top$). In Paper 13's experiments, this undercovers under misspecification and high dimension (dropping to $5.0\%$ joint coverage at $d = 50$) because it matches precision traces rather than covariance Mahalanobis traces ($\eta^* = d / \operatorname{tr}(H^{-1} J)$).
- **Iterative / Resampling-Based Calibration**:
  - `grunwald2017inconsistency` (**SafeBayes**): selects $\eta$ by minimizing cumulative posterior-randomized or prequential log-loss across a grid of learning rates; requires many sequential or grid-wide posterior fits.
  - `syring2019calibrating` (**GPC**): calibrates $\eta$ via Robbins–Monro stochastic approximation so bootstrap credible ellipsoids achieve nominal frequentist coverage; requires repeated MCMC fits over bootstrap resamples (3.3×–3.7× slower than MBAR in Experiment 1, though moving-block GPC outperforms Bartlett HAC on AR(1) serial data: $90.0\%$ vs. $71.7\%$ joint coverage).
  - `wu2023comparison`: systematically compares SafeBayes, GPC, information-matching (`holmes2017assigning`, `lyddon2019general`), and cross-validation baselines, highlighting the trade-off between frequentist coverage accuracy and computational cost.
  - `mclatchie2025predictive`: shows that predictive criteria (e.g., LOO/CV ELPD) can drive $\eta$ toward small values under misspecification/overdispersion rather than targeting parameter coverage, explaining why 5-fold CV selects $\eta \approx 0.04$ in Experiment 1.

## 2. Misspecified Asymptotics & Sandwich Adjustments

- **Sandwich Covariance & Post-Hoc Warping**:
  - `muller2013risk` and `ribatet2012bayesian`: establish that under misspecification, standard Bayes has higher asymptotic frequentist risk and propose post-hoc affine warping $\tilde{\theta} = \hat{\mu} + C(\theta - \hat{\mu})$ with $C = \hat{\Sigma}_{\text{sand}}^{1/2} \hat{\Sigma}(1)^{-1/2}$ (used as the Sandwich-Warp baseline in Experiment 4).
  - `shaby2014open` (**Open-Faced Sandwich**, *newly surfaced vs. `manuscript/references.bib`*): adjusts MCMC draws from a misspecified or estimating-function posterior using a sandwich transformation around the posterior mode/mean—a direct methodological sibling to `ribatet2012bayesian` and `muller2013risk` for full-covariance correction when scalar tempering suffers from anisotropy.
  - `chandler2007inference` and `royall2003interpreting` (*newly surfaced*): foundational composite/independence likelihood adjustments using sandwich matrices for clustered data and robust evidence under misspecification, complementing `ribatet2012bayesian` and CR1 cluster-robust inference.

## 3. Temperature-Ladder Reweighting, MBAR, WHAM & Bridge Sampling

- **Multistate Reweighting & Asymptotics**:
  - `shirts2008statistically` (**MBAR**): derives the statistically optimal (semiparametric Cramér–Rao efficient) estimator pooling samples across multiple equilibrium states / inverse temperatures without histogram binning, generalizing Bennett's acceptance ratio and `meng1996simulating` bridge sampling.
  - `kumar1992weighted` (**WHAM**, *newly surfaced*): the classic histogram-based predecessor to MBAR for pooling umbrella/temperature ladders; MBAR removes WHAM's bin-discretization bias in continuous parameter spaces.
  - `li2023understanding`: establishes the asymptotic error decomposition and long-run covariance CLT for MBAR under correlated MCMC draws, directly supporting Theorem 1(a).
- **Thermodynamic Integration, Power Posteriors & Stepping-Stone Sampling**:
  - `gelman1998simulating`: unifies importance sampling, bridge sampling, and path sampling (thermodynamic integration, used to initialize MBAR free energies in Paper 13).
  - `friel2008marginal` and `xie2011improving` (*newly surfaced*): power-posterior thermodynamic integration and stepping-stone importance sampling across temperature ladders $\eta_1 < \dots < \eta_M$ for marginal likelihoods. Unlike stepping-stone sampling (which chains local pairwise ratios along the ladder), MBAR pools all $M$ anchors simultaneously into a single global mixture $q_{\text{MBAR}}$.
  - `vehtari2024pareto` (**PSIS**): Pareto-smoothed importance sampling diagnostics ($\hat{k} < 0.7$) used to audit weight stability along the entire $\eta$ path and detect single-anchor importance-sampling collapse.

## 4. Gap Summary Relative to `manuscript/references.bib`

The existing `manuscript/references.bib` already covers the core Generalized Bayes (`bissiri2016general`, `grunwald2017inconsistency`, `holmes2017assigning`, `lyddon2019general`, `syring2019calibrating`, `wu2023comparison`, `knoblauch2022optimization`, `matsubara2022robust`, `mclatchie2025predictive`) and MBAR (`shirts2008statistically`, `meng1996simulating`, `gelman1998simulating`, `li2023understanding`, `vehtari2024pareto`) citations. Six verified complementary entries (`shaby2014open`, `chandler2007inference`, `royall2003interpreting`, `kumar1992weighted`, `friel2008marginal`, `xie2011improving`) are surfaced in `prior_art_baselines.bib` to round out Related Work comparisons on open-faced sandwich MCMC, independence-likelihood clustering, WHAM, and power-posterior/stepping-stone ladders.
