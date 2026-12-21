# Literature Review: Sampling, Adaptation, Multimodal Bridges, Variance Reduction, and Posterior Evaluation for Cascade v0.6 / v0.6.1

**Target paper:** Flagship journal paper announcing **Cascade v0.6 / v0.6.1** (`Numenomics`), a formally verified, two-layer (Layer-1 black-box `Adaptive-WALNUTS` + Layer-2 always-on white-box `ModelGraph` IR) Bayesian posterior inference engine in Rust.  
**Verification standard:** Every bibliographic record below was checked against primary sources (arXiv, publisher DOI pages, PMLR, JMLR, Project Euclid, JSS, Oxford Academic, Taylor & Francis, Springer, Cambridge, CRC Press, Zenodo). Authorship, years, venues, volumes, pages, and DOIs reflect verified primary metadata; any preprint-only status or advance-publication split is noted explicitly.

---

## Part A: Thematic Synthesis and Technical Gaps Closed by Cascade v0.6 / v0.6.1

### 1. Adaptive HMC, NUTS, Mass-Matrix Preconditioning, and Local Step-Size Adaptation

#### State of the Art
Modern general-purpose Bayesian computation rests on Hamiltonian Monte Carlo (HMC) and its dynamic-trajectory extension, the No-U-Turn Sampler (NUTS) [@hoffman2014nuts], whose geometric foundations—the high-dimensional typical set, symplectic phase-space volume conservation, and energy-error diagnostics—were systematized by Betancourt [@betancourt2017conceptual] and operationalized at scale in Stan [@carpenter2017stan]. Standard Stan-style adaptation couples dual-averaging step-size control with expanding-window sample-covariance estimation of a global Euclidean metric $M$. While diagonal metrics scale linearly in dimension $d$, they fail whenever posterior parameters exhibit strong off-diagonal correlations; conversely, dense sample-covariance estimation suffers a severe estimation-variance bottleneck once $d$ exceeds a few dozen, forcing practical engines to impose hard fallbacks (a "$d > 64$ diagonal cliff") that leave moderate-to-high-dimensional correlated targets unpreconditioned.

Three recent methodological streams attempt to overcome global-Euclidean NUTS limitations:

1. **Gradient-informed and structured mass-matrix adaptation.** Sample variance uses only positions $\theta$ and ignores the score $\nabla \log \pi(\theta)$ already evaluated at every leapfrog step. Seyboldt, Carlson, and Carpenter [@seyboldt2026fisher] formulate linear preconditioning as minimizing the **Fisher divergence** between the preconditioned target and a standard normal, combining both draws and gradients into closed-form diagonal, dense, and diagonal-plus-low-rank (DPLR) estimators implemented in `nutpie` / `nuts-rs` [@seyboldt2025nutpie]. Across 114 `posteriordb` models, diagonal Fisher preconditioning improves median ESS/eval by $1.3\times$ over variance-based diagonal adaptation, and low-rank-plus-diagonal adaptation achieves a $4\times$ median gain [@seyboldt2026fisher]. Beyond linear metrics, `nutpie` also exposes experimental normalizing-flow adaptation (`nutpie[nnflow]`, minimizing Fisher divergence in JAX), extending the neural-transport preconditioning paradigm of NeuTra-HMC [@hoffman2019neutra], though neural flows incur high warmup overhead, GPU dependencies, and opaque inverse-Jacobian behavior on ill-conditioned tails.
2. **Local step-size adaptation within HMC orbits.** Global step-size HMC breaks down on multi-scale geometries (e.g., Neal's funnel, hierarchical centered parameterizations, stochastic volatility) where curvature varies by orders of magnitude across the typical set. Riemannian Manifold HMC (RMHMC) [@girolami2011rmhmc] addresses varying curvature via position-dependent metrics $G(\theta)$, but requires third-order derivatives or expensive implicit generalized leapfrog fixed-point iterations. **WALNUTS** (Within-Orbit Adaptive Leapfrog NUTS) [@bourabee2025walnuts] resolves this bottleneck without Hessians by dynamically selecting local leapfrog step sizes from a dyadic schedule along each orbit while preserving detailed balance via exact reversibility weighting.
3. **Vectorized, ensemble-adapted, and microcanonical samplers.** To exploit SIMD and GPU accelerators, Hoffman, Radul, and Sountsov [@hoffman2021chees] introduced **ChEES-HMC** (adapting shared trajectory lengths without NUTS's warp-divergent recursive tree branching), and Hoffman and Sountsov [@hoffman2022meads] introduced **MEADS** (Ensemble-Chain Adaptation for Generalized HMC, which pools statistics across parallel chains without freezing adaptation). Along a related kinetic-Langevin axis, Riou-Durand et al. [@rioudurand2023malt] developed adaptive tuning for **Metropolis Adjusted Langevin Trajectories (MALT)** (building on Riou-Durand & Vogrinc, `arXiv:2202.13230`), applying Metropolis correction to whole Langevin trajectories to avoid momentum flips. Independently, Robnik and Seljak introduced **Microcanonical Langevin Monte Carlo (MCLMC)** [@robnik2024mclmc] (generalizing Microcanonical HMC) for fast high-dimensional unadjusted exploration, and Robnik, Cohn-Gordon, and Seljak subsequently introduced **MAMS** (*Metropolis Adjusted Microcanonical Hamiltonian Monte Carlo*) [@robnik2025mams] to restore asymptotic exactness via Metropolis-Hastings correction. *(Note for manuscript precision: MALT is due to Riou-Durand et al., whereas MCLMC and MAMS are due to Robnik, Seljak, and collaborators.)* Modern composable ecosystems—**NumPyro** [@phan2019numpyro] (JIT-compiled iterative NUTS over JAX effect handlers) and **BlackJAX** [@cabezas2024blackjax] (stateless kernel atoms in JAX)—implement several of these kernels, but delegate structural reparameterization, metric-regime switching, and formal invariant verification entirely to the user.

#### Technical Gaps Closed by Cascade v0.6 / v0.6.1
- **Eliminating the $d > 64$ diagonal cliff without neural-flow fragility:** Cascade v0.6 Layer-1 (`Adaptive-WALNUTS`) employs continuous draw-and-gradient Fisher geometric-mean adaptation with regularized dense Fisher SPD metrics up to $d \le 100$ (when warmup history supports $n \ge 6d$) and a balanced high-rank Block-Diagonal + Low-Rank (`BdLr`, up to rank 36 with a 50/50 stiff/wide eigenspace split) metric above that regime, governed by `cargo-anneal`-verified control schedules (`v06_warmup_stage_end`, `v06_dplr_rank_budget`).
- **Local step-size adaptation + exact structural funnel elimination:** Rather than forcing black-box WALNUTS [@bourabee2025walnuts] to carry the full burden of hierarchical funnels alone, Cascade v0.6 pairs bounded, strictly frozen-in-production WALNUTS (with verified halving caps `v06_effective_halving_cap` and warmup-only split-half-gated `MultiParentFunnel` / rotation-equivariant `SubspaceFunnel` diffeomorphisms) with **Layer-2 always-on white-box IR** (`stanc3 --debug-mir` $\to$ `ModelGraph`). When IR is available, Pass 0 (affine peeling), Pass 1 (exact lower-triangular scale-location non-centering), and Pass 2 (certified conditional-Gaussian Schur collapse) remove structural curvature algebraically before sampling begins, falling back seamlessly to Layer-1 black-box WALNUTS when only an oracle is supplied.

---

### 2. Multimodal, Tempered, and Multi-Chart Bridges

#### State of the Art
Single-chain gradient-based MCMC exhibits exponentially slow mixing across low-density energy barriers, leading to silent mode omission even when within-mode diagnostics look healthy [@yao2022stacking]. Classical remedies fall into four families:

1. **Sequential Monte Carlo (SMC) samplers.** Del Moral, Doucet, and Jasra [@delmoral2006smc] established a general framework for bridging a tractable reference distribution $\pi_0$ to a complex target $\pi_T$ through a sequence of intermediate tempered densities via importance resampling and MCMC rejuvenation; Chopin and Papaspiliopoulos [@chopin2020smc] synthesize modern adaptive tempering, waste-free SMC, and unbiased marginal-likelihood estimation. However, SMC particle degeneracy scales poorly when the initial reference is far from isolated high-dimensional modes.
2. **Non-Reversible Parallel Tempering (NRPT).** Reversible random-walk swap schedules in parallel tempering incur $O(N^2)$ round-trip diffusion time across $N$ temperature ladders. Syed, Bouchard-Côté, Deligiannidis, and Doucet [@syed2022nrpt] proved that alternating deterministic even-odd (DEO) non-reversible swaps achieve $O(N)$ ballistic round-trip scaling, quantified by a Global Communication Barrier ($\Lambda$) that dictates optimal temperature spacing. Surjanovic, Syed, Bouchard-Côté, and Campbell [@surjanovic2022varpt] further reduced $\Lambda$ by replacing diffuse prior references with a fitted variational reference distribution.
3. **Tail-lightening variable transformations for geometric ergodicity.** Heavy-tailed posteriors (e.g., Cauchy or low-$\nu$ Student-$t$ priors/likelihoods) violate geometric ergodicity for random-walk and fixed-metric gradient samplers. Johnson and Geyer [@johnson2012variable] proved that smooth isotropic diffeomorphisms with sub-exponentially growing derivatives transform heavy-tailed targets into light-tailed (super-exponential) densities on which standard MCMC kernels recover geometric ergodicity.
4. **Defensive mixtures and multi-mode scoring.** When constructing importance or jump proposals across multiple local approximations, thin-tailed Gaussian proposals risk infinite importance-weight variance. Owen and Zhou [@owen2000safe] proved that adding a positive defensive mixture weight $\alpha > 0$ on a heavy-tailed or dominating component guarantees bounded weight ratios and prevents variance explosion. Similarly, multimodal adaptive MCMC frameworks [@pompe2020multimodal] combine mode discovery with local covariance adaptation and mode-jumping kernels, but face a crucial pathology in real statistical models: naive MAP-height mode scoring can be fooled by **zero-volume spikes or dead local traps** (e.g., collapsed HMM regimes or funnel necks whose point density $\log \pi(\hat\theta)$ is arbitrarily high despite negligible posterior probability mass).

#### Technical Gaps Closed by Cascade v0.6 / v0.6.1
- **Entropy-adjusted Laplace ELBO trap pruning vs. genuine multimodal routing:** Cascade v0.6's Phase-0 parallel multi-start scout (`scout.rs`) scores every discovered basin using a **scale-invariant, entropy-adjusted Laplace ELBO**—formally proved exact for Gaussians in Lean 4 (`entropyAdjustedElbo_eq_log_Z`)—rather than raw log-density height. Spurious dead local traps separated by more than `DEAD_TRAP_ELBO_GAP_NATS` ($15$ nats, $< 3.1 \times 10^{-7}$ mass ratio) are pruned by the `cargo-anneal`-verified predicate `v06_basin_elbo_dominates`, preventing wasted bridge budget on zero-volume spikes while preserving genuine equal-mass separated basins for `MultiChartBridge` / NRPT-style exploration and tempered ($\beta = 0.25 \to 1$) warmup explorers.
- **Frozen defensive Student-$t$ + Gaussian mixture proposals:** For multi-chart importance integration, Cascade v0.6 enforces Owen–Zhou defensive mixtures with a verified minimum defensive weight floor (`MIN_DEFENSIVE_ALPHA_BPS = 200`, i.e., $\alpha \ge 2\%$, checked by `v06_defensive_alpha_bps_valid`) using heavy-tailed Student-$t$ ($\nu = 3$, scale $2.5\times$) components, combined with Johnson–Geyer-style tail awareness and Pareto-smoothed weight diagnostics (`HZ-PSIS`) [@vehtari2024psis].

---

### 3. Output Contracts, RQMC, and Antithetic / Control-Variate Variance Reduction

#### State of the Art
For numerical integration of posterior expectations $\mathbb{E}_\pi[h(\theta)]$ and marginal likelihoods $Z$, pure i.i.d. or Markov-chain Monte Carlo converges at the canonical $O(N^{-1/2})$ root-mean-square error rate. Three classical variance-reduction families break this barrier:

1. **Randomized Quasi-Monte Carlo (RQMC) and scrambled nets.** Owen [@owen1995randomly; @owen1997scrambled] introduced nested uniform scrambling of $(t,m,s)$-nets and $(t,s)$-sequences, proving that for smooth integrands on $[0,1]^s$ the variance improves from $O(N^{-1})$ to $O(N^{-3} (\log N)^{s-1})$ while preserving exact unbiasedness for every single point and enabling valid error bars across $R_0$ independent randomizations (extended to extensible randomized Halton sequences in [@owen2017rhalton]). Gerber and Chopin [@gerber2015sqmc] lifted RQMC into **Sequential Quasi-Monte Carlo (SQMC)**, replacing pseudo-random draws inside SMC with Hilbert-curve-sorted scrambled nets to achieve $o(N^{-1/2})$ convergence in Bayesian filtering and static inference.
2. **Antithetic coupling.** Craiu and Meng [@craiu2005antithetic] generalized classical antithetic variates to multiprocess parallel MCMC via negatively correlated couplings across chains, achieving substantial variance reductions for symmetric and monotone expectations.
3. **Stein / zero-variance control variates.** Mira, Solgi, and Imparato [@mira2013zv] introduced zero-variance MCMC estimators using polynomial Stein operators driven by the score $\nabla \log \pi(\theta)$ already computed by HMC/MALA. Oates, Girolami, and Chopin [@oates2017control] generalized this to nonparametric **control functionals** in reproducing kernel Hilbert spaces, achieving super-root-$N$ integration rates without additional target evaluations.

#### Why Negatively Correlated / RQMC Draws Violate an i.i.d.-Draw Contract
A subtle but foundational statistical soundness defect arises whenever a probabilistic programming engine silently substitutes antithetic pairs, RQMC scrambled nets, or control-variate-reweighted points into an API whose caller expects an independent (or weakly positively correlated ergodic Markov-chain) sample batch:

- **Corrupted downstream uncertainty quantification:** Downstream consumers routinely pass returned posterior draws into rank-based diagnostics ($\widehat{R}$, bulk/tail ESS) [@vehtari2021rank], empirical quantile/tail-probability estimators, posterior predictive checks, or nested Monte Carlo loops assuming exchangeability or Markov-chain asymptotics. Negatively correlated antithetic pairs bias standard sample-variance and lag-$k$ autocorrelation estimators downward, causing naive ESS formulas to over-report effective sample size or misstate MCSE; conversely, RQMC points are *jointly dependent* across the entire point set of size $M$, so treating individual RQMC points as i.i.d. draws breaks bootstrap resampling, empirical CDF confidence bands, and any nonlinear $U$-statistic.
- **Unbiasedness requires replicate-level aggregation:** Honest uncertainty quantification for RQMC + antithetic importance estimation requires $R_0$ independent digital shifts (replicates), computing the grand estimator and replicate-level MCSE across the $R_0$ independent batches rather than treating the $R_0 \times M$ points as independent draws [@owen1995randomly; @owen2017rhalton].

#### Technical Gaps Closed by Cascade v0.6 / v0.6.1
- **Formally enforced `OutputContract` separation:** Cascade v0.6 makes this statistical boundary an explicit, type-level and formally verified contract (`OutputContract::IndependentBatch` vs. `OutputContract::IntegralEstimate`), enforced at runtime by the `cargo-anneal`-verified guard `numenomics_kernels::v06_output_contract_allows_rqmc`.
  - Under `OutputContract::IndependentBatch` (the default), antithetic pairing and digital-shift RQMC sequences are **statically forbidden** (`tag = 0` rejected before any draw is generated); the engine emits only fresh MCMC draws or exact conditional-Gaussian lifts.
  - Under `OutputContract::IntegralEstimate` (`tag = 1`), the engine unlocks frozen two-round defensive Student-$t$ + Gaussian mixture importance sampling driven by XOR digital-shift Sobol RQMC nets (`v06_sobol_digital_shift_xor`) with antithetic reflection across $R_0 = 8$ independent replicates, reporting honest replicate-level MCSE (`std(mean_r) / sqrt(R_0)`), combined Kish ESS, Paper-14 HZ-PSIS $\hat{k}$ [@vehtari2024psis], and explicit normalization provenance (`is_absolute_evidence`) so relative unnormalized integrals are never misrepresented as absolute marginal likelihoods.

---

### 4. Convergence Diagnostics, Bayesian Workflow, and Rigorous Posterior Evaluation

#### State of the Art
Evaluating a general-purpose posterior inference engine requires disentangling **model quality**, **inference accuracy**, and **diagnostic sensitivity to silent failures**:

1. **Bayesian workflow and model taxonomies.** Gelman et al. [@gelman2020workflow] codified iterative Bayesian workflow—spanning prior predictive checks, computational validation, posterior predictive checks, and model expansion—building on applied pedagogical corpora such as McElreath's *Statistical Rethinking* [@mcelreath2020rethinking] and Gelman, Hill, and Vehtari's *Regression and Other Stories* [@gelman2020ros]. Bürkner, Scholz, and Radev [@buerkner2023pad] unified Bayesian models and workflows under the **PAD taxonomy** (joint distribution $P$, approximator $A$, and data $D$), cleanly separating *model-specification* choices from *posterior-approximation* algorithms. Scholz and Bürkner further analyzed how predictive performance tracks causal explanation in causally consistent Bayesian GLMs [@scholz2025prediction] and quantified how posterior accuracy and calibration behave under model misspecification [@scholz2023misspecification].
2. **Modern convergence diagnostics and their blind spots.** Classical Gelman–Rubin $\widehat{R}$ fails on heavy-tailed posteriors with infinite variance and misses scale-only disagreements between chains. Vehtari, Gelman, Simpson, Carpenter, and Bürkner [@vehtari2021rank] introduced **rank-normalized, folded, split-$\widehat{R}$** alongside **bulk-ESS** and **tail-ESS** (targeting 5th/95th quantile accuracy), establishing the modern convergence standard. For accelerator-era regimes running hundreds or thousands of very short chains, Margossian et al. [@margossian2025nested] introduced **Nested $\widehat{R}$** (grouping chains into superchains to detect non-stationarity when within-chain length is small), complementing Sountsov, Carroll, and Hoffman's [@sountsov2024modern] analysis of parallel MCMC pitfalls on GPUs/TPUs. For multivariate or non-Euclidean failures, Lambert and Vehtari's classifier-based $R^*$ (`Bayesian Analysis`, 2022, `10.1214/20-BA1252`) detects joint distributional discrepancies missed by univariate marginals.
3. **Stacking, diagnostic failures, and Simulation-Based Calibration.** When chains fail to mix across separated modes, Yao, Vehtari, Simpson, and Gelman [@yao2018stacking] and Yao, Vehtari, and Gelman [@yao2022stacking] demonstrated that predictive **stacking** outperforms naive equal-weight pooling and exposes the "curse and blessing" of multimodal posteriors—where standard within-chain diagnostics appear converged on a single mode while the overall posterior is catastrophically biased. For importance-weighted approximations, Vehtari et al. [@vehtari2024psis] established **Pareto Smoothed Importance Sampling (PSIS)**, where the fitted generalized Pareto tail index $\hat{k}$ provides a continuous, finite-sample reliability diagnostic ($\hat{k} > 0.7$ signaling unreliable importance weights). Finally, **Simulation-Based Calibration (SBC)** [@modrak2025sbc] tests posterior approximators over prior-predictive ensembles, proving that the choice of scalar test quantities—especially joint log-density and parameter-interaction functionals—decisively governs sensitivity to silent algorithmic bugs.
4. **Standardized benchmarking and silent-failure studies (2024–2026).** Magnusson et al. [@magnusson2025posteriordb] released **`posteriordb`** (AISTATS 2025), a curated database of Bayesian models, datasets, and gold-standard reference draws for reproducible sampler evaluation. Concurrently, Blessing et al. [@blessing2024beyond] (ICML 2024) conducted a large-scale benchmark of variational and sampling methods, proving that ELBO-only metrics routinely mask severe mode collapse and under-dispersion—echoing a broader 2024–2026 consensus that sampler benchmarks must measure full-posterior discrepancy, tail calibration, and compute-normalized error rather than isolated ESS numbers or unverified self-diagnostics.

#### Technical Gaps Closed by Cascade v0.6 / v0.6.1
- **Compute-bound textbook evaluation with analytically equivalent reparameterized gold references:** Many `posteriordb` and textbook models from *Statistical Rethinking* [@mcelreath2020rethinking] and *Regression and Other Stories* [@gelman2020ros] exhibit centered hierarchical funnels, strong covariate collinearity, or multimodality where an un-reparameterized NUTS run *itself* silently fails to converge—making raw NUTS draws unreliable as ground truth. Cascade v0.6's evaluation protocol (aligned with the PAD separation of $P$ vs. $A$ [@buerkner2023pad]) pairs **compute-bound** evaluation (strictly metered gradient evaluations `max_evals`, accounting for HVPs at 2 grad-equivs) with **analytically equivalent reparameterized gold references** (non-centered / whitened exact reparameterizations run to extreme ESS with verified rank-$\widehat{R} < 1.005$ and zero divergences), preventing circularity when benchmarking black-box vs. white-box samplers.
- **Honest abstention and zero silent soundness degradation:** Where conventional engines silently emit under-converged chains or uncertified coupling bounds, Cascade v0.6 exposes explicit abstention pathways (e.g., `require_coupled_burnin` refusing to claim TV guarantees without a valid target domination bound, and `IntegralEstimate` gating `absolute_log_z_hat` on exact normalization provenance), turning silent sampling failures into auditable, machine-checked contract violations.

---

### Summary Matrix: Literature Gaps vs. Cascade v0.6 / v0.6.1 Contributions

| Theme | Key Prior Works | Unresolved Gap in Existing Engines | Cascade v0.6 / v0.6.1 Solution |
| :--- | :--- | :--- | :--- |
| **Preconditioning & Local Step Size** | @hoffman2014nuts; @carpenter2017stan; @seyboldt2026fisher; @bourabee2025walnuts; @robnik2025mams | $d > 64$ diagonal metric cliff; either global step size (fails on funnels) or expensive RMHMC/neural flows; no algebraic IR integration | Draw+gradient Fisher adaptation (dense SPD $d \le 100$ + balanced rank-36 `BdLr`) + bounded WALNUTS + always-on Layer-2 `ModelGraph` IR (affine peeling, non-centering, Schur collapse) |
| **Multimodal & Heavy-Tail Bridges** | @delmoral2006smc; @syed2022nrpt; @surjanovic2022varpt; @johnson2012variable; @owen2000safe | Raw MAP-height clustering chases zero-volume funnel spikes / dead traps; thin-tailed proposals suffer infinite IS variance | Phase-0 scout with Lean-proved entropy-adjusted Laplace ELBO + Anneal-verified dead-trap pruning (`15` nats) + Owen–Zhou defensive Student-$t$ ($\alpha \ge 2\%$) mixtures |
| **Variance Reduction & Output Contracts** | @owen1995randomly; @owen1997scrambled; @gerber2015sqmc; @craiu2005antithetic; @mira2013zv; @oates2017control | Antithetic/RQMC draws silently returned in i.i.d.-draw APIs corrupt downstream $\widehat{R}$, ESS, quantiles, and bootstraps | Formally verified `OutputContract` split: `IndependentBatch` forbids RQMC/antithetics; `IntegralEstimate` runs frozen 2-round digital-shift Sobol RQMC + antithetics with $R_0 = 8$ replicate MCSE & HZ-PSIS $\hat{k}$ |
| **Diagnostics & Benchmarking** | @buerkner2023pad; @vehtari2021rank; @margossian2025nested; @magnusson2025posteriordb; @yao2022stacking; @modrak2025sbc; @blessing2024beyond | Self-referential benchmarks miss silent mode/funnel failures; unnormalized integrals confused with marginal likelihoods | Compute-bound metered evaluation on textbook & `posteriordb` suites against analytically equivalent reparameterized gold references + explicit abstention & provenance tracking |

---

## Part B: Verified BibTeX Bibliography (44 Entries)

Every entry below has been verified against primary publisher/arXiv metadata. Verification notes and primary URLs/DOIs are included as comments above each entry.

```bibtex
% ==============================================================================
% 1. Adaptive HMC, NUTS, Mass-Matrix & Local Step-Size Adaptation
% ==============================================================================

% Verified: JMLR Vol. 15, Issue 47, pp. 1593-1623 (2014).
% URL: https://jmlr.org/papers/v15/hoffman14a.html
@article{hoffman2014nuts,
  author  = {Hoffman, Matthew D. and Gelman, Andrew},
  title   = {The {No-U-Turn} Sampler: Adaptively Setting Path Lengths in {Hamiltonian} {Monte} {Carlo}},
  journal = {Journal of Machine Learning Research},
  year    = {2014},
  volume  = {15},
  number  = {47},
  pages   = {1593--1623},
  url     = {https://jmlr.org/papers/v15/hoffman14a.html}
}

% Verified: arXiv:1701.02434 [stat.ME] (v1 Jan 2017; v2 Jul 2018).
% URL: https://arxiv.org/abs/1701.02434
@misc{betancourt2017conceptual,
  author        = {Betancourt, Michael},
  title         = {A Conceptual Introduction to {Hamiltonian} {Monte} {Carlo}},
  year          = {2017},
  eprint        = {1701.02434},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/1701.02434}
}

% Verified: Journal of Statistical Software, Vol. 76, Issue 1, pp. 1-32 (2017).
% DOI: https://doi.org/10.18637/jss.v076.i01
@article{carpenter2017stan,
  author  = {Carpenter, Bob and Gelman, Andrew and Hoffman, Matthew D. and Lee, Daniel and Goodrich, Ben and Betancourt, Michael and Brubaker, Marcus and Guo, Jiqiang and Li, Peter and Riddell, Allen},
  title   = {{Stan}: A Probabilistic Programming Language},
  journal = {Journal of Statistical Software},
  year    = {2017},
  volume  = {76},
  number  = {1},
  pages   = {1--32},
  doi     = {10.18637/jss.v076.i01}
}

% Verified: JRSS Series B, Vol. 73, Issue 2, pp. 123-214 (2011).
% DOI: https://doi.org/10.1111/j.1467-9868.2010.00765.x
@article{girolami2011rmhmc,
  author  = {Girolami, Mark and Calderhead, Ben},
  title   = {{Riemann} Manifold {Langevin} and {Hamiltonian} {Monte} {Carlo} Methods},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2011},
  volume  = {73},
  number  = {2},
  pages   = {123--214},
  doi     = {10.1111/j.1467-9868.2010.00765.x}
}

% Verified: arXiv:1903.03704 [stat.CO] (Mar 2019).
% URL: https://arxiv.org/abs/1903.03704
@misc{hoffman2019neutra,
  author        = {Hoffman, Matthew D. and Sountsov, Pavel and Dillon, Joshua V. and Langmore, Ian and Tran, Dustin and Vasudevan, Srinivas},
  title         = {{NeuTra}-lizing Bad Geometry in {Hamiltonian} {Monte} {Carlo} Using Neural Transport},
  year          = {2019},
  eprint        = {1903.03704},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/1903.03704}
}

% Verified: arXiv:2603.18845 [stat.CO] (Mar 2026). Formal paper for nutpie's Fisher-divergence
% diagonal, dense, and low-rank-plus-diagonal mass-matrix adaptation.
% URL: https://arxiv.org/abs/2603.18845
@misc{seyboldt2026fisher,
  author        = {Seyboldt, Adrian and Carlson, Eliot L. and Carpenter, Bob},
  title         = {Preconditioning {Hamiltonian} {Monte} {Carlo} by Minimizing {Fisher} Divergence},
  year          = {2026},
  eprint        = {2603.18845},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2603.18845}
}

% Verified: Zenodo software archive for nutpie v0.16.0 (2025); repository pymc-devs/nutpie
% (includes experimental Fisher-divergence normalizing-flow adaptation nutpie[nnflow]).
% DOI: https://doi.org/10.5281/zenodo.17302767
@software{seyboldt2025nutpie,
  author    = {Seyboldt, Adrian and {PyMC Developers}},
  title     = {nutpie},
  version   = {v0.16.0},
  year      = {2025},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.17302767},
  url       = {https://github.com/pymc-devs/nutpie}
}

% Verified: arXiv:2506.18746 [stat.CO] (Jun 2025). Introduces WALNUTS.
% URL: https://arxiv.org/abs/2506.18746
@misc{bourabee2025walnuts,
  author        = {Bou-Rabee, Nawaf and Carpenter, Bob and Kleppe, Tore Selland and Liu, Sifan},
  title         = {The Within-Orbit Adaptive Leapfrog {No-U-Turn} Sampler},
  year          = {2025},
  eprint        = {2506.18746},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2506.18746}
}

% Verified: AISTATS 2021, PMLR Vol. 130, pp. 3907-3915 (2021). Introduces ChEES-HMC.
% URL: https://proceedings.mlr.press/v130/hoffman21a.html
@inproceedings{hoffman2021chees,
  author    = {Hoffman, Matthew D. and Radul, Alexey and Sountsov, Pavel},
  title     = {An Adaptive-{MCMC} Scheme for Setting Trajectory Lengths in {Hamiltonian} {Monte} {Carlo}},
  booktitle = {Proceedings of the 24th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {130},
  pages     = {3907--3915},
  year      = {2021},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v130/hoffman21a.html}
}

% Verified: AISTATS 2022, PMLR Vol. 151, pp. 7799-7813 (2022). Introduces MEADS / ECA-GHMC.
% URL: https://proceedings.mlr.press/v151/hoffman22a.html
@inproceedings{hoffman2022meads,
  author    = {Hoffman, Matthew D. and Sountsov, Pavel},
  title     = {Tuning-Free Generalized {Hamiltonian} {Monte} {Carlo}},
  booktitle = {Proceedings of the 25th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {151},
  pages     = {7799--7813},
  year      = {2022},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v151/hoffman22a.html}
}

% Verified: AISTATS 2023, PMLR Vol. 206, pp. 8102-8116 (2023); arXiv:2210.12200.
% Builds on Riou-Durand & Vogrinc (2022), arXiv:2202.13230 (MALT).
% URL: https://arxiv.org/abs/2210.12200
@inproceedings{rioudurand2023malt,
  author        = {Riou-Durand, Lionel and Sountsov, Pavel and Vogrinc, Jure and Margossian, Charles C. and Power, Sam},
  title         = {Adaptive Tuning for {Metropolis} Adjusted {Langevin} Trajectories},
  booktitle     = {Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series        = {Proceedings of Machine Learning Research},
  volume        = {206},
  pages         = {8102--8116},
  year          = {2023},
  publisher     = {PMLR},
  eprint        = {2210.12200},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2210.12200}
}

% Verified: 6th Symposium on Advances in Approximate Bayesian Inference (AABI 2024),
% PMLR Vol. 253, pp. 111-126 (2024); arXiv:2303.18221. Introduces MCLMC.
% URL: https://proceedings.mlr.press/v253/robnik24a.html
@inproceedings{robnik2024mclmc,
  author    = {Robnik, Jakob and Seljak, Uro{\v{s}}},
  title     = {Fluctuation Without Dissipation: Microcanonical {Langevin} {Monte} {Carlo}},
  booktitle = {Proceedings of the 6th Symposium on Advances in Approximate Bayesian Inference (AABI)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {253},
  pages     = {111--126},
  year      = {2024},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v253/robnik24a.html}
}

% Verified: NeurIPS 2025 (Advances in Neural Information Processing Systems 38); arXiv:2503.01707.
% Introduces MAMS (Metropolis Adjusted Microcanonical HMC).
% URL: https://arxiv.org/abs/2503.01707
@inproceedings{robnik2025mams,
  author        = {Robnik, Jakob and Cohn-Gordon, Reuben and Seljak, Uro{\v{s}}},
  title         = {{Metropolis} Adjusted Microcanonical {Hamiltonian} {Monte} {Carlo}},
  booktitle     = {Advances in Neural Information Processing Systems},
  volume        = {38},
  year          = {2025},
  eprint        = {2503.01707},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2503.01707}
}

% Verified: arXiv:2402.10797 [stat.CO] (Feb 2024).
% URL: https://arxiv.org/abs/2402.10797
@misc{cabezas2024blackjax,
  author        = {Cabezas, Alberto and Corenflos, Adrien and Lao, Junpeng and Louf, R{\'e}mi},
  title         = {{BlackJAX}: Composable {Bayesian} Inference in {JAX}},
  year          = {2024},
  eprint        = {2402.10797},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2402.10797}
}

% Verified: arXiv:1912.11554 [stat.ML] (Dec 2019); presented at NeurIPS 2019 Workshop on
% Program Transformations for Machine Learning.
% URL: https://arxiv.org/abs/1912.11554
@misc{phan2019numpyro,
  author        = {Phan, Du and Pradhan, Neeraj and Jankowiak, Martin},
  title         = {Composable Effects for Flexible and Accelerated Probabilistic Programming in {NumPyro}},
  year          = {2019},
  eprint        = {1912.11554},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ML},
  url           = {https://arxiv.org/abs/1912.11554}
}

% ==============================================================================
% 2. Multimodal, Tempered, and Multi-Chart Bridges
% ==============================================================================

% Verified: JRSS Series B, Vol. 68, Issue 3, pp. 411-436 (2006).
% DOI: https://doi.org/10.1111/j.1467-9868.2006.00553.x
@article{delmoral2006smc,
  author  = {Del Moral, Pierre and Doucet, Arnaud and Jasra, Ajay},
  title   = {Sequential {Monte} {Carlo} Samplers},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2006},
  volume  = {68},
  number  = {3},
  pages   = {411--436},
  doi     = {10.1111/j.1467-9868.2006.00553.x}
}

% Verified: JRSS Series B, Vol. 84, Issue 2, pp. 321-350 (2022).
% DOI: https://doi.org/10.1111/rssb.12464
@article{syed2022nrpt,
  author  = {Syed, Saifuddin and Bouchard-C{\^o}t{\'e}, Alexandre and Deligiannidis, George and Doucet, Arnaud},
  title   = {Non-Reversible Parallel Tempering: A Scalable Highly Parallel {MCMC} Scheme},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2022},
  volume  = {84},
  number  = {2},
  pages   = {321--350},
  doi     = {10.1111/rssb.12464}
}

% Verified: NeurIPS 2022 (Advances in Neural Information Processing Systems 35), pp. 565-577 (2022);
% arXiv:2206.00080.
% URL: https://arxiv.org/abs/2206.00080
@inproceedings{surjanovic2022varpt,
  author        = {Surjanovic, Nikola and Syed, Saifuddin and Bouchard-C{\^o}t{\'e}, Alexandre and Campbell, Trevor},
  title         = {Parallel Tempering with a Variational Reference},
  booktitle     = {Advances in Neural Information Processing Systems},
  volume        = {35},
  pages         = {565--577},
  year          = {2022},
  eprint        = {2206.00080},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2206.00080}
}

% Verified: Springer Series in Statistics (2020). Hardcover ISBN 978-3-030-47844-5.
% DOI: https://doi.org/10.1007/978-3-030-47845-2
@book{chopin2020smc,
  author    = {Chopin, Nicolas and Papaspiliopoulos, Omiros},
  title     = {An Introduction to Sequential {Monte} {Carlo}},
  series    = {Springer Series in Statistics},
  publisher = {Springer International Publishing},
  address   = {Cham},
  year      = {2020},
  isbn      = {978-3-030-47844-5},
  doi       = {10.1007/978-3-030-47845-2}
}

% Verified: The Annals of Statistics, Vol. 40, Issue 6, pp. 3050-3076 (2012).
% DOI: https://doi.org/10.1214/12-AOS1048
@article{johnson2012variable,
  author  = {Johnson, Leif T. and Geyer, Charles J.},
  title   = {Variable Transformation to Obtain Geometric Ergodicity in the Random-Walk {Metropolis} Algorithm},
  journal = {The Annals of Statistics},
  year    = {2012},
  volume  = {40},
  number  = {6},
  pages   = {3050--3076},
  doi     = {10.1214/12-AOS1048}
}

% Verified: JASA, Vol. 95, Issue 449, pp. 135-143 (2000).
% DOI: https://doi.org/10.2307/2669533
@article{owen2000safe,
  author  = {Owen, Art B. and Zhou, Yi},
  title   = {Safe and Effective Importance Sampling},
  journal = {Journal of the American Statistical Association},
  year    = {2000},
  volume  = {95},
  number  = {449},
  pages   = {135--143},
  doi     = {10.2307/2669533}
}

% Verified: The Annals of Statistics, Vol. 48, Issue 5, pp. 2930-2952 (2020).
% DOI: https://doi.org/10.1214/19-AOS1916
@article{pompe2020multimodal,
  author  = {Pompe, Emilia and Holmes, Chris and {\L}atuszy{\'n}ski, Krzysztof},
  title   = {A Framework for Adaptive {MCMC} Targeting Multimodal Distributions},
  journal = {The Annals of Statistics},
  year    = {2020},
  volume  = {48},
  number  = {5},
  pages   = {2930--2952},
  doi     = {10.1214/19-AOS1916}
}

% ==============================================================================
% 3. Output Contracts, RQMC, and Antithetic / Control-Variate Variance Reduction
% ==============================================================================

% Verified: Lecture Notes in Statistics, Vol. 106, pp. 299-317, Springer (1995).
% DOI: https://doi.org/10.1007/978-1-4612-2552-2_19
@incollection{owen1995randomly,
  author    = {Owen, Art B.},
  title     = {Randomly Permuted $(t,m,s)$-Nets and $(t,s)$-Sequences},
  booktitle = {Monte Carlo and Quasi-Monte Carlo Methods in Scientific Computing},
  editor    = {Niederreiter, Harald and Shiue, Peter J.-S.},
  series    = {Lecture Notes in Statistics},
  volume    = {106},
  pages     = {299--317},
  publisher = {Springer},
  address   = {New York},
  year      = {1995},
  doi       = {10.1007/978-1-4612-2552-2_19}
}

% Verified: The Annals of Statistics, Vol. 25, Issue 4, pp. 1541-1562 (1997).
% DOI: https://doi.org/10.1214/aos/1031594731
@article{owen1997scrambled,
  author  = {Owen, Art B.},
  title   = {Scrambled Net Variance for Integrals of Smooth Functions},
  journal = {The Annals of Statistics},
  year    = {1997},
  volume  = {25},
  number  = {4},
  pages   = {1541--1562},
  doi     = {10.1214/aos/1031594731}
}

% Verified: arXiv:1706.02808 [stat.CO] (Jun 2017).
% URL: https://arxiv.org/abs/1706.02808
@misc{owen2017rhalton,
  author        = {Owen, Art B.},
  title         = {A Randomized {Halton} Algorithm in {R}},
  year          = {2017},
  eprint        = {1706.02808},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/1706.02808}
}

% Verified: JRSS Series B, Vol. 77, Issue 3, pp. 509-579 (2015).
% DOI: https://doi.org/10.1111/rssb.12104
@article{gerber2015sqmc,
  author  = {Gerber, Mathieu and Chopin, Nicolas},
  title   = {Sequential Quasi {Monte} {Carlo}},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2015},
  volume  = {77},
  number  = {3},
  pages   = {509--579},
  doi     = {10.1111/rssb.12104}
}

% Verified: The Annals of Statistics, Vol. 33, Issue 2, pp. 661-697 (2005).
% DOI: https://doi.org/10.1214/009053604000001075
@article{craiu2005antithetic,
  author  = {Craiu, Radu V. and Meng, Xiao-Li},
  title   = {Multiprocess Parallel Antithetic Coupling for Backward and Forward {Markov} Chain {Monte} {Carlo}},
  journal = {The Annals of Statistics},
  year    = {2005},
  volume  = {33},
  number  = {2},
  pages   = {661--697},
  doi     = {10.1214/009053604000001075}
}

% Verified: Statistics and Computing, Vol. 23, Issue 5, pp. 653-662 (2013).
% DOI: https://doi.org/10.1007/s11222-012-9344-6
@article{mira2013zv,
  author  = {Mira, Antonietta and Solgi, Reza and Imparato, Daniele},
  title   = {Zero Variance {Markov} Chain {Monte} {Carlo} for {Bayesian} Estimators},
  journal = {Statistics and Computing},
  year    = {2013},
  volume  = {23},
  number  = {5},
  pages   = {653--662},
  doi     = {10.1007/s11222-012-9344-6}
}

% Verified: JRSS Series B, Vol. 79, Issue 3, pp. 695-718 (2017).
% DOI: https://doi.org/10.1111/rssb.12185
@article{oates2017control,
  author  = {Oates, Chris J. and Girolami, Mark and Chopin, Nicolas},
  title   = {Control Functionals for {Monte} {Carlo} Integration},
  journal = {Journal of the Royal Statistical Society: Series B (Statistical Methodology)},
  year    = {2017},
  volume  = {79},
  number  = {3},
  pages   = {695--718},
  doi     = {10.1111/rssb.12185}
}

% ==============================================================================
% 4. Convergence Diagnostics, Bayesian Workflow, Benchmarking, and Evaluation
% ==============================================================================

% Verified: arXiv:2011.01808 [stat.ME] (Nov 2020).
% URL: https://arxiv.org/abs/2011.01808
@misc{gelman2020workflow,
  author        = {Gelman, Andrew and Vehtari, Aki and Simpson, Daniel and Margossian, Charles C. and Carpenter, Bob and Yao, Yuling and Kennedy, Lauren and Gabry, Jonah and B{\"u}rkner, Paul-Christian and Modr{\'a}k, Martin},
  title         = {{Bayesian} Workflow},
  year          = {2020},
  eprint        = {2011.01808},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/2011.01808}
}

% Verified: Statistics Surveys, Vol. 17, pp. 216-310 (2023); originally arXiv:2209.02439.
% Introduces the PAD (P, A, D) Bayesian model taxonomy.
% DOI: https://doi.org/10.1214/23-SS145
@article{buerkner2023pad,
  author  = {B{\"u}rkner, Paul-Christian and Scholz, Maximilian and Radev, Stefan T.},
  title   = {Some Models Are Useful, but How Do We Know Which Ones? Towards a Unified {Bayesian} Model Taxonomy},
  journal = {Statistics Surveys},
  year    = {2023},
  volume  = {17},
  pages   = {216--310},
  doi     = {10.1214/23-SS145}
}

% Verified: Journal of Statistical Computation and Simulation, Vol. 95, Issue 6, pp. 1226-1249 (2025);
% originally arXiv:2210.06927.
% DOI: https://doi.org/10.1080/00949655.2024.2449534
@article{scholz2025prediction,
  author  = {Scholz, Maximilian and B{\"u}rkner, Paul-Christian},
  title   = {Prediction Can Be Safely Used as a Proxy for Explanation in Causally Consistent {Bayesian} Generalized Linear Models},
  journal = {Journal of Statistical Computation and Simulation},
  year    = {2025},
  volume  = {95},
  number  = {6},
  pages   = {1226--1249},
  doi     = {10.1080/00949655.2024.2449534}
}

% Verified: arXiv:2311.09081 [stat.ME] (Nov 2023); preprint-only as of verification.
% DOI: https://doi.org/10.48550/arXiv.2311.09081
@misc{scholz2023misspecification,
  author        = {Scholz, Maximilian and B{\"u}rkner, Paul-Christian},
  title         = {Posterior Accuracy and Calibration Under Misspecification in {Bayesian} Generalized Linear Models},
  year          = {2023},
  eprint        = {2311.09081},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  doi           = {10.48550/arXiv.2311.09081},
  url           = {https://arxiv.org/abs/2311.09081}
}

% Verified: Bayesian Analysis, Vol. 16, Issue 2, pp. 667-718 (2021).
% DOI: https://doi.org/10.1214/20-BA1221
@article{vehtari2021rank,
  author  = {Vehtari, Aki and Gelman, Andrew and Simpson, Daniel and Carpenter, Bob and B{\"u}rkner, Paul-Christian},
  title   = {Rank-Normalization, Folding, and Localization: An Improved {$\widehat{R}$} for Assessing Convergence of {MCMC} (with Discussion)},
  journal = {Bayesian Analysis},
  year    = {2021},
  volume  = {16},
  number  = {2},
  pages   = {667--718},
  doi     = {10.1214/20-BA1221}
}

% Verified: Bayesian Analysis, Vol. 20, Issue 4, pp. 1587-1614 (Dec 2025; Advance Publication 2024).
% DOI: https://doi.org/10.1214/24-BA1453
@article{margossian2025nested,
  author  = {Margossian, Charles C. and Hoffman, Matthew D. and Sountsov, Pavel and Riou-Durand, Lionel and Vehtari, Aki and Gelman, Andrew},
  title   = {Nested {$\widehat{R}$}: Assessing the Convergence of {Markov} Chain {Monte} {Carlo} When Running Many Short Chains},
  journal = {Bayesian Analysis},
  year    = {2025},
  volume  = {20},
  number  = {4},
  pages   = {1587--1614},
  doi     = {10.1214/24-BA1453}
}

% Verified: AISTATS 2025, PMLR Vol. 258, pp. 1198-1206 (2025); arXiv:2407.04967.
% URL: https://proceedings.mlr.press/v258/magnusson25a.html
@inproceedings{magnusson2025posteriordb,
  author    = {Magnusson, M{\aa}ns and Torgander, Jakob and B{\"u}rkner, Paul-Christian and Zhang, Lu and Carpenter, Bob and Vehtari, Aki},
  title     = {{posteriordb}: Testing, Benchmarking and Developing {Bayesian} Inference Algorithms},
  booktitle = {Proceedings of the 28th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {258},
  pages     = {1198--1206},
  year      = {2025},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v258/magnusson25a.html}
}

% Verified: Bayesian Analysis, Vol. 13, Issue 3, pp. 917-1007 (2018).
% DOI: https://doi.org/10.1214/17-BA1091
@article{yao2018stacking,
  author  = {Yao, Yuling and Vehtari, Aki and Simpson, Daniel and Gelman, Andrew},
  title   = {Using Stacking to Average {Bayesian} Predictive Distributions (with Discussion)},
  journal = {Bayesian Analysis},
  year    = {2018},
  volume  = {13},
  number  = {3},
  pages   = {917--1007},
  doi     = {10.1214/17-BA1091}
}

% Verified: JMLR, Vol. 23, Issue 79, pp. 1-45 (2022).
% URL: https://www.jmlr.org/papers/v23/20-1412.html
@article{yao2022stacking,
  author  = {Yao, Yuling and Vehtari, Aki and Gelman, Andrew},
  title   = {Stacking for Non-Mixing {Bayesian} Computations: The Curse and Blessing of Multimodal Posteriors},
  journal = {Journal of Machine Learning Research},
  year    = {2022},
  volume  = {23},
  number  = {79},
  pages   = {1--45},
  url     = {https://www.jmlr.org/papers/v23/20-1412.html}
}

% Verified: Chapman & Hall / CRC Press, 2nd edition (2020). Hardcover ISBN 978-0-367-13991-9.
% DOI: https://doi.org/10.1201/9780429029608
@book{mcelreath2020rethinking,
  author    = {McElreath, Richard},
  title     = {Statistical Rethinking: A {Bayesian} Course with Examples in {R} and {Stan}},
  edition   = {2nd},
  publisher = {Chapman and Hall/CRC},
  address   = {Boca Raton, FL},
  year      = {2020},
  isbn      = {978-0-367-13991-9},
  doi       = {10.1201/9780429029608}
}

% Verified: Cambridge University Press (2020). Hardback ISBN 978-1-107-02398-7.
% DOI: https://doi.org/10.1017/9781139161879
@book{gelman2020ros,
  author    = {Gelman, Andrew and Hill, Jennifer and Vehtari, Aki},
  title     = {Regression and Other Stories},
  publisher = {Cambridge University Press},
  address   = {Cambridge},
  year      = {2020},
  isbn      = {978-1-107-02398-7},
  doi       = {10.1017/9781139161879}
}

% Verified: JMLR, Vol. 25, Issue 72, pp. 1-58 (2024).
% URL: https://jmlr.org/papers/v25/19-556.html
@article{vehtari2024psis,
  author  = {Vehtari, Aki and Simpson, Daniel and Gelman, Andrew and Yao, Yuling and Gabry, Jonah},
  title   = {{Pareto} Smoothed Importance Sampling},
  journal = {Journal of Machine Learning Research},
  year    = {2024},
  volume  = {25},
  number  = {72},
  pages   = {1--58},
  url     = {https://jmlr.org/papers/v25/19-556.html}
}

% Verified: Bayesian Analysis, Vol. 20, Issue 2, pp. 461-488 (2025).
% DOI: https://doi.org/10.1214/23-BA1404
@article{modrak2025sbc,
  author  = {Modr{\'a}k, Martin and Moon, Angie H. and Kim, Shinyoung and B{\"u}rkner, Paul-Christian and Huurre, Niko and Faltejskov{\'a}, Kate{\v{r}}ina and Gelman, Andrew and Vehtari, Aki},
  title   = {Simulation-Based Calibration Checking for {Bayesian} Computation: The Choice of Test Quantities Shapes Sensitivity},
  journal = {Bayesian Analysis},
  year    = {2025},
  volume  = {20},
  number  = {2},
  pages   = {461--488},
  doi     = {10.1214/23-BA1404}
}

% Verified: arXiv:2411.04260 [stat.CO] (Nov 2024).
% URL: https://arxiv.org/abs/2411.04260
@misc{sountsov2024modern,
  author        = {Sountsov, Pavel and Carroll, Colin and Hoffman, Matthew D.},
  title         = {Running {Markov} Chain {Monte} {Carlo} on Modern Hardware and Software},
  year          = {2024},
  eprint        = {2411.04260},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2411.04260}
}

% Verified: ICML 2024, PMLR Vol. 235, pp. 4205-4229 (2024).
% URL: https://proceedings.mlr.press/v235/blessing24a.html
@inproceedings{blessing2024beyond,
  author    = {Blessing, Denis and Jia, Xiaogang and Esslinger, Johannes and Vargas, Francisco and Neumann, Gerhard},
  title     = {Beyond {ELBO}s: A Large-Scale Evaluation of Variational Methods for Sampling},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {235},
  pages     = {4205--4229},
  year      = {2024},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v235/blessing24a.html}
}
```
