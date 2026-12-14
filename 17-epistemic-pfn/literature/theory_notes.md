# Theory, Foundations & Reviewer Preemption Notes (`17-epistemic-pfn`)

These notes map the theoretical foundations and anticipated reviewer objections for `DeFinettiEpistemicPFN` ([manuscript/main.typ](../manuscript/main.typ)) to verified primary sources in [theory_and_reviewer_preemption.bib](./theory_and_reviewer_preemption.bib) and [manuscript/references.bib](../manuscript/references.bib).

---

## 1. De Finetti Exchangeability, Predictive Constructions & Projective Consistency

* **Core theoretical basis:** Under Bruno de Finetti's representation theorem (`definetti1937prevision`), Kallenberg's symmetry and invariance framework (`kallenberg2005probabilistic`), and Aldous–Hoover / Kingman paintbox representations for partially exchangeable arrays and partitions (`aldous1981representations`, `kingman1978representation`), a coherent joint predictive law over query sets $x^*_{1:m}$ must be **projective** (invariant to marginalization/deletion of unobserved queries and to query permutation).
* **Predictive Bayesian nonparametrics:** Fortini & Petrone (`fortini2012predictive`, `fortini2025exchangeability`) and Fong, Holmes & Walker (`fong2023martingale`) formalize Bayesian learning directly via predictive distributions satisfying exchangeability/martingale consistency, bypassing explicit infinite-dimensional prior specification when predictive laws are constructed coherently.
* **Connection to `DeFinettiEpistemicPFN`:**
  * Equation `@eq:definetti` (`NumenomicsPFNDyadic`) is an explicit finite-state De Finetti mixture whose conditional emissions $q_{r,j}(y^*_j \mid x^*_j, D, s)$ depend only on query $j$'s own covariates and the shared context state, guaranteeing exact marginal deletion invariance (`epistemic_projective`).
  * Equation `@eq:continuous-process` (`EllipticalMixture`) is a finite mixture of elliptical scale-mixture processes (`cambanis1981elliptically`) whose scatter matrices $\Sigma_h = F_h F_h^\top + D_h$ come either from row-wise parametric projections or exact GP Schur complements (`rasmussen2006gaussian`, `gaussian_schur_projectivity`), guaranteeing Kolmogorov projective consistency across arbitrary subsets and permutations of $x^*_{1:m}$.

### Anticipated Reviewer Objections & Preemptions
1. **"Why do you need *two* output representations (`EllipticalMixture` and `NumenomicsPFNDyadic`)?"**
   * *Preemption:* Neither subsumes the other. `NumenomicsPFNDyadic` gives exact discrete integer mass accounting ($M = 2^{24}$ tickets), closed-form $O(K)$ CRPS, and 64/128-bit integer total-variation certificates (`integer_tv_iff`, `omitted_family_tv`), but because emissions are conditionally independent given the finite latent index $r$, it cannot represent zero-variance noiseless duplicate atoms when within-state dispersion is positive (`duplicate_latent_independent_emission_gap`). Conversely, `EllipticalMixture` represents exact singular low-rank support ($d_{h,j} = 0$ on `latent = true`) and closed-form linear contrast variances `@eq:continuous-linear-var`, without discrete ticket certificates.

---

## 2. Why Marginal PFNs Fail Joint/Counterfactual Queries & Rollout Order-Dependence

* **Marginal sufficiency fallacy:** Standard PFNs (`muller2022transformers`, `hollmann2025tabpfn`) and their statistical theory (`nagler2023statistical`) establish convergence of one-dimensional marginals $q_\phi(y^*_j \mid x^*_j, D)$. Wen et al. (`wen2022predictions`) and Osband et al. (`osband2022evaluating`, `osband2023epistemic`) prove that matching 1D marginals is insufficient for downstream decisions (e.g., cumulative lift or ROAS over a media schedule), where cross-query covariance governs decision regret.
* **Autoregressive rollout & martingale violations:** Autoregressive ICL/PFN rollouts (`braun2026epicl`, `bruinsma2023autoregressive`) factorize $q(y^*_{1:m} \mid x^*_{1:m}, D) = \prod_{j=1}^m q_\phi(y^*_j \mid x^*_j, y^*_{<j}, x^*_{<j}, D)$. Falck, Wang & Holmes (`falck2024martingale`) show that standard transformer ICL violates the **martingale property** required for coherent Bayesian updating, inducing **query-order dependence** and inconsistent epistemic uncertainty scaling. Ye et al. (`ye2024exchangeable`) analyze when exchangeable sequence models can quantify epistemic uncertainty over latent concepts, highlighting the exact gap when non-exchangeable autoregressive approximations are used.
* **Analytical conditioning vs. pure attention:** Handing linear-algebraic Bayesian conditioning (Cholesky/QR precision solves, GP Schur complements, Laplace evidence) to attention layers (`nguyen2022tnp`, `chang2025ace`, `gloeckler2024simformer`) forces learned weights to approximate exact algebra. `DeFinettiEpistemicPFN` computes the analytical posterior state to machine precision and restricts learned MLPs to bounded residual adjustments.

### Anticipated Reviewer Objections & Preemptions
2. **"Why not just use autoregressive `EpICL` or Gaussian copulas (`EpiCopula`) on top of `TabPFN v2`?"**
   * *Preemption:* Autoregressive rollouts are order-dependent, violate martingale consistency (`falck2024martingale`), lack closed-form joint densities, and cost $281\times$–$5611\times$ more wall time (`tab:sota-track1`). Gaussian copulas (`EpiCopula`) cannot represent exact non-Gaussian tail dependence or singular noiseless duplicate atoms (`blind_duplicate_latent`), and 1D rank-stratum coupling (`PriorLabsTabPFNBalanced`) suffers $+ \infty$ joint NLL (`tab:sota-track1`) and negative dependence gain on non-collinear geometries (`tab:coupling`).
3. **"Isn't comparing `NumenomicsPFN` (with declared priors/kernels) against `TabPFN v2` / `EpICL` (raw tables) apples-to-oranges?"**
   * *Preemption:* Acknowledge explicitly (as `main.typ` does): Track 1 tests *amortized structural Bayesian inference* against both `ExactBayesOracle`/`NumPyHMC` and pretrained tabular baselines given the same visible features/lags; Track 2 (`NumenomicsPFNAuto`, `tab:blind`) removes all structural tags, timestamps, and group IDs to test fair raw-tabular blind discovery.

---

## 3. Multivariate Proper Scoring Rules & Singular-Support Degeneracy

* **Proper scoring rules:** Gneiting & Raftery (`gneiting2007strictly`) establish strict propriety of the logarithmic score and the Energy Score (`gneiting2008assessing`), while Ferro (`ferro2014fair`) derives the unbiased $S(S-1)$ off-diagonal U-statistic estimator for finite-ensemble Energy Scores (used for all decoded laws in `apin`).
* **Complementarity of Energy, Variogram & Dawid–Sebastiani:** The Energy Score is strictly proper for all distributions with finite first moment, but can be relatively insensitive to correlation misspecification compared to the log-score (`tab:sota-track1` `Grouped pooling`, where `TabPFN v2` edges out `ExactBayesOracle` in finite-sample Energy Score while losing by $0.023$ nats/response in joint NLL). Scheuerer & Hamill (`scheuerer2015variogram`) introduce the variogram score specifically to sharpen sensitivity to pairwise dependence; Dawid & Sebastiani (`dawid1999coherent`) provide the proper moment-based score using only mean and covariance.
* **Singular-support / low-rank degeneracy:** As formalized in `arjovsky2017towards` for KL divergence on low-dimensional manifolds (and implicit in `gneiting2007strictly` regarding dominating measures), ambient Lebesgue log-score is undefined or $+\infty$ whenever the true or predicted law concentrates on a lower-dimensional subspace—such as `Duplicate latent` (`latent = true` with repeated covariates) or rank-deficient `PriorLabsTabPFNBalanced` strata. On such singular tasks, Energy Score remains well-defined and strictly proper, justifying omitting ambient joint NLL (`--`) on `blind_duplicate_latent`.

### Anticipated Reviewer Objections & Preemptions
4. **"Why train on smooth dyadic bar log-likelihood instead of Energy Score or Variogram Score, and why omit ambient joint NLL on `blind_duplicate_latent`?"**
   * *Preemption:* Training on smooth block bar log-likelihood directly minimizes KL divergence (`conditional_log_score`) and avoids the $O(S^2)$ sample variance of Energy Score gradients; we note the alignment gap to `EllipticalMixture` in Limitations. On `blind_duplicate_latent`, noiseless duplicate queries lie on a diagonal subspace of Lebesgue measure zero (`main.typ` §2.1 & `tab:blind`), so ambient Lebesgue density does not exist (`arjovsky2017towards`), making Energy Score the principled strictly proper metric.
5. **"Why does the 80/20 protected mixture $P_{\text{rel}} = (1 - \eta) P_{\text{base}} + \eta P_{\text{res}}$ prevent catastrophic log-loss?"**
   * *Preemption:* Analogous to defensive importance sampling mixtures (`owen2000safe`), mixing with fixed weight $1 - \eta = 0.80$ bounds pointwise block log-regret by $-\ln(1 - \eta) \approx 0.2231$ nats (`protected_mixture_log_regret_bound`) whenever $P_{\text{base}} > 0$, ensuring learned residuals cannot collapse density support.

---

## 4. Conformal Prediction & Split/Exchangeable Joint Trajectory Coverage

* **Finite-sample split conformal foundations:** Vovk, Gammerman & Shafer (`vovk2005algorithmic`) and Lei et al. (`lei2018distribution`) guarantee $(1 - \alpha)$ finite-sample marginal coverage under **exchangeability** between calibration and test tasks.
* **Multi-target & trajectory extensions:** Stankeviciūtė, Alaa & van der Schaar (`stankeviciute2021conformal`) extend conformal prediction to multi-horizon time-series trajectories (typically via Bonferroni or supremum nonconformity scores); Messoudi, Destercke & Rousseau (`messoudi2021copula`, `messoudi2022ellipsoidal`) construct copula-based and ellipsoidal multi-target conformal regions that respect cross-target covariance rather than axis-aligned boxes.
* **Breakdown under distribution shift:** Tibshirani et al. (`tibshirani2019conformal`) show that when calibration and test tasks are **not exchangeable** (covariate or prior shift), unweighted split conformal loses its finite-sample coverage guarantee unless reweighted by likelihood ratios.

### Anticipated Reviewer Objections & Preemptions
6. **"Why do `val` (`Gaussian process`) and `holdout` (`Interrupted series`) in `tab:calibration` report `transfer` without a conformal guarantee?"**
   * *Preemption:* Because calibration uses $25$ tasks from `dev` families only, exchangeability (`vovk2005algorithmic`, `lei2018distribution`) holds strictly for within-family `dev` evaluations (`NIG linear`, `BMA quadratic`, `Grouped pooling`, verified by `dyadic_order_rank`), whereas cross-family `val`/`holdout` evaluations violate exchangeability (`tibshirani2019conformal`) and are therefore honestly reported as empirical `transfer` coverage without claiming a conformal theorem.
