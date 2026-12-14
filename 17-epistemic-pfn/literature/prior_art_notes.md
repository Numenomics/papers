# Prior Art & Empirical Baselines for Paper 17 (`17-epistemic-pfn`)

This note synthesizes the 24 verified primary sources in `prior_art_baselines.bib` across five research threads directly relevant to **Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks** (`DeFinettiEpistemicPFN` / `NumenomicsPFN` / `NumenomicsPFNAuto` / `NumenomicsPFNDyadic`).

---

## 1. Prior-Data Fitted Networks & Tabular Foundation Models

- **PFNs & TabPFN v1/v2** (`muller2022transformers`, `hollmann2023tabpfn`, `hollmann2025tabpfn`):
  Müller et al. (ICLR 2022) introduced Prior-Data Fitted Networks (PFNs), training Transformers on synthetic prior draws to amortize posterior predictive inference in a single forward pass. Hollmann et al. (ICLR 2023; *Nature* 2025) scaled this to tabular classification and regression (`TabPFN` v1 and v2). Crucially, standard PFNs emit **factorized marginal bar distributions** $\prod_{j=1}^m q_\phi(y^*_j \mid x^*_j, D)$ without cross-query covariance, which understates variance on multi-horizon sums and counterfactual contrasts.
- **Statistical theory of PFNs** (`nagler2023statistical`):
  Nagler (ICML 2023) analyzed PFNs from a frequentist perspective as "pre-tuned, untrained predictors," proving $O(1/n)$ variance reduction via attention averaging while showing that bias vanishes only when predictions remain localized around test covariates.
- **Epistemic ICL** (`braun2026epicl`):
  `EpICL` (Braun et al., 2026) extracts epistemic/aleatoric splits and joint predictive draws from frozen `TabPFN v2` or `TabICL` backbones via warped Student-$t$ heads, latent formulations, or copula coupling (`EpiCopula`). In Paper 17's paired benchmarks, `EpICL` trades closed-form joint densities and sub-millisecond CPU latency for black-box tabular generality (`NumenomicsPFN` is 281x–5,611x faster and wins on joint NLL/energy across 8–9/9 continuous families).

**Gap addressed by Paper 17:** Rather than recovering joint dependence post-hoc from marginal bar predictions or multi-step rollouts, `DeFinettiEpistemicPFN` conditions analytically (exact NIG/Laplace/GP Schur algebra) and emits projective joint laws directly.

---

## 2. Neural Processes & Joint Predictive Consistency

- **Foundational NPs & Attention** (`garnelo2018conditional`, `garnelo2018neural`, `kim2019attentive`, `nguyen2022tnp`):
  Conditional Neural Processes (Garnelo et al., ICML 2018) assume conditional independence across targets given context; Neural Processes (Garnelo et al., 2018) add a global latent variable to induce dependence at the cost of approximate variational inference; Attentive NPs (Kim et al., ICLR 2019) and Transformer NPs (Nguyen & Grover, ICML 2022) mitigate underfitting via cross-attention, yet still rely on learned weights to approximate precision solves and Schur complements.
- **Dependent & Autoregressive NPs** (`bruinsma2021gaussian`, `markou2022practical`, `bruinsma2023autoregressive`):
  Gaussian Neural Processes (Bruinsma et al., AABI 2021; Markou et al., ICLR 2022) parameterize tractable joint Gaussian predictive covariances via neural kernel features. Autoregressive CNPs (Bruinsma et al., ICLR 2023) recover non-Gaussian multi-modal joint predictives by chaining standard CNPs autoregressively at test time, at the cost of query-order dependence and $m$ sequential forward passes.

**Gap addressed by Paper 17:** `EllipticalMixture` guarantees exact permutation/deletion projectivity (`gaussian_schur_projectivity`) and closed-form linear contrast moments without autoregressive ordering sensitivity, while `NumenomicsPFNDyadic` provides a discrete $2^{24}$-ticket De Finetti representation with Lomax power-law tails.

---

## 3. Epistemic Neural Networks & Joint Multi-Input Evaluation

- **Why Joint Predictions Matter for Decisions** (`wen2022from`):
  Wen et al. (2022) proved formally that marginal calibration is insufficient for downstream combinatorial optimization, sequential prediction, and multi-armed bandits—motivating Paper 17's cumulative-lift and ROAS counterfactual decision benchmarks.
- **The Neural Testbed & Epinets** (`osband2022neural`, `osband2023epistemic`):
  Osband et al. (NeurIPS 2022; NeurIPS 2023) established the Neural Testbed for evaluating joint predictive distributions across multiple inputs and introduced Epistemic Neural Networks (epinets), separating a base network from an epistemic index network $z$ so joint queries share a common epistemic draw.

**Connection to Paper 17:** `DeFinettiEpistemicPFN` shares the epistemic-index philosophy (shared mixture component $H$ and Student scale $T_H$ in `EllipticalMixture`; shared state index $r$ in `NumenomicsPFNDyadic`), while anchoring the base predictor in exact Bayesian linear/GP algebra and bounding residual log-regret via an 80/20 baseline floor.

---

## 4. Martingale Posteriors & Predictive Resampling

- **Martingale Posterior Distributions** (`fong2023martingale`):
  Fong, Holmes & Walker (JRSS-B 2023) reframe Bayesian inference around predictive distributions over unobserved future data $Y_{n+1:\infty}$ via Doob's martingale convergence theorem and predictive resampling, bypassing explicit parameter priors when a coherent predictive machine is available.
- **Martingale Diagnostics for In-Context Learning** (`falck2024is`):
  Falck, Wang & Holmes (ICML 2024) test whether in-context learning satisfies the martingale property required of exchangeable Bayesian predictors, showing that standard LLMs systematically violate martingale coherence.

**Connection to Paper 17:** `DeFinettiEpistemicPFN` enforces projectivity and exchangeability structurally (via De Finetti finite-state mixtures and elliptical process restrictions) rather than relying on unconstrained sequence attention.

---

## 5. Distributional GBDTs, GPs & Bayesian Model Averaging Baselines

- **Distributional & Uncertainty-Aware GBDTs** (`duan2020ngboost`, `prokhorenkova2018catboost`, `malinin2021uncertainty`, `sprangers2021probabilistic`):
  `NGBoost` (Duan et al., ICML 2020) fits natural-gradient parametric marginals (used directly as a Track 1 & Track 2 baseline in Paper 17, with comonotonic pairing for media contrasts). `CatBoost` (Prokhorenkova et al., NeurIPS 2018), virtual ensembles (Malinin et al., ICLR 2021), and `PGBM` (Sprangers et al., KDD 2021) provide tree-based epistemic/aleatoric uncertainty, but still lack closed-form cross-query joint predictive densities.
- **Classical Bayesian & Structural Baselines** (`rasmussen2006gaussian`, `hoeting1999bayesian`, `abadie2010synthetic`):
  Exact Gaussian Process conditioning (Rasmussen & Williams, 2006), Bayesian Model Averaging (Hoeting et al., *Statistical Science* 1999), and Synthetic Control (Abadie et al., *JASA* 2010) underpin Paper 17's analytical conditioning banks (`Gp::fit`, `auto_discover` hierarchical BMA, and `simplex_donors` with AR(1) residuals).
