# Real-World Bayesian Case Study Scout: Maximilian Scholz Public Repositories

Catalog of Bayesian models, datasets, likelihood families, hierarchical structures, and parameter dimensions across four public repositories/OSF projects by Maximilian Scholz, evaluated for real-world case studies and Colab-GPU smoke tests in **Papers 6, 7, 8, and 10**.

---

## Executive Summary & Top 3 Colab-GPU Smoke-Test Candidates

| Rank | Candidate Model & Dataset | Source | Data Size & Structure | Likelihood & Hierarchy | Unconstrained $d$ | Best Paper Match(es) | Why It Fits |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | **Linespots Hierarchical Beta / NegBinomial GLMM (`M1`–`M4` on `AUROC` / `EXAM` / `EInspectF`)** | `sims1253/linespots-analysis` (`Paper/data/full_evaluation.csv`, `RQ1_analysis_report.Rmd`) | **Real-world** ($N = 480$ valid rows; 32 OSS projects, 8 languages, 2 algorithms; 139 KB CSV) | `Beta(logit)` or `negbinomial(log)` with nested/cross-classified `(1 \| Project) + (1 \| language)` | $4 \to 47$ (`M4`: 4 fixed + 32 Project + 8 language + 2 SDs + $\phi$) | **Papers 7, 8, 10** (and **Paper 6** via `M1`–`M4` ladder) | Real-world non-Gaussian GLMM with genuine scale-location funnels (8 languages $\Rightarrow$ author needed `adapt_delta = 0.999, max_treedepth = 15`); textbook 40D conditionally Gaussian latent block + 7D hyperparameter block for Paper 8; clean $d = 47$ anisotropic target for Paper 10. |
| **2** | **Linespots Runtime 16-Model Comparison Graph (`M1`–`M4` $\times$ 4 Likelihoods)** | `sims1253/linespots-analysis` (`Paper/data/full_evaluation.csv`, `RQ2_analysis_report.Rmd`) | **Real-world** ($N = 480$ valid rows; same dataset, positive response `Runtime`) | 4 competing families: `lognormal`, `shifted_lognormal`, `mixture(lognormal, lognormal)`, `mixture(shifted_lognormal, shifted_lognormal)` $\times$ 4 nested covariate/RE structures | $4 \to 48$ (single-comp); $9 \to 97$ (2-comp mixtures) | **Paper 6** (primary); **Paper 7** (shifted-lognormal/RE funnel) | Exact real-world **16-model nested + non-nested model graph** on a single dataset, directly paralleling Paper 6's 16-model benchmark. The 8 single-component models (`ln1`–`ln4`, `sln1`–`sln4`, $d \le 48$) make a fast, clean smoke test; adding `mln1`–`mln4` introduces genuine multimodality/label-switching. |
| **3** | **Bodyfat Gamma-Log Regression (`bodyfat.txt`)** | `osf.io/ad7qu` $\leftrightarrow$ `sims1253/implicit-priors` (`case_1/gamma_case_study.qmd`, `case_1/bodyfat.txt`) | **Real-world** ($N = 251$ after `siri > 1`; $K = 13$ anthropometric predictors; 23 KB TXT) | `Gamma(log)` (`y ~ 1 + X1 + ... + X13`) across 4 prior regimes (weakly-informative to vague/flat) | $d = 15$ (1 intercept + 13 slopes + shape) | **Paper 10** (primary smoke test), **Paper 7** (ridge/affine whitening), **Paper 6** (prior/subset graph) | Ultra-lightweight ($N = 251, d = 15$), zero-dependency real-world dataset with severe predictor collinearity (`weight`, `chest`, `abdomen`, `hip`, `thigh`) producing strong posterior anisotropy and curved log-link ridges—ideal for rapid Colab-GPU smoke tests of preconditioned coalescence (Paper 10) and local flattening (Paper 7). |

> **Stretch / Heavy Benchmark (Not Smoke-Test):** `implicit-priors` **Case 2** ($n = 100, p = 250$ R2D2 shrinkage regression, $d \approx 502$, `cons_D2 = 0.01`) is an extreme $p > n$ funnel stress test for **Paper 7**, and **Case 3** (`gdsem` 4-factor heteroscedastic mediation SEM, $d \approx 340$) is a compelling future latent-block target for **Paper 8**. By contrast, `osf.io/tmdcf` and `osf.io/xgkzv` are **purely synthetic** GLM simulation studies (and huge $O(10^4)$-parameter simulation meta-regressions in `xgkzv`), making them lower priority than `linespots-analysis` and `implicit-priors/case_1` for *real-world* case studies.

---

## Cross-Repository Overview

| Repository / OSF | Associated Paper | Data Type | Primary Models | Best Fit for Our Papers |
| :--- | :--- | :--- | :--- | :--- |
| [github.com/sims1253/linespots-analysis](https://github.com/sims1253/linespots-analysis) | *An empirical study of Linespots: A novel past-fault algorithm* (plus MSc thesis) | **Real-world** (empirical SE benchmarks) | 44 `brms` GLMMs: `Beta`, `negbinomial`, `zero_inflated_beta`, `lognormal`, `shifted_lognormal`, 2-component mixtures; nested `(1\|Project) + (1\|language)` | **Papers 6, 7, 8, 10** (strongest overall match) |
| [osf.io/ad7qu](https://osf.io/ad7qu) $\rightarrow$ [github.com/sims1253/implicit-priors](https://github.com/sims1253/implicit-priors) | *Generative Bayesian Modeling with Implicit Priors* (Fazio, Scholz, Aguilar, Bürkner, arXiv:2408.06504) | **Mixed** (Case 1: real `bodyfat`; Cases 2–3: synthetic / classic SEM) | Case 1: `Gamma(log)` ($d=15$); Case 2: R2D2 $p>n$ shrinkage ($d \approx 502$); Case 3: `brms` heteroscedastic mediation SEM & `blavaan` `poldem` SEM | **Papers 7, 8, 10** (Case 1 smoke test; Cases 2–3 stretch) |
| [osf.io/tmdcf](https://osf.io/tmdcf) $\rightarrow$ [github.com/sims1253/ms_calibration](https://github.com/sims1253/ms_calibration) | *Posterior accuracy and calibration under misspecification in Bayesian GLMs* (Scholz & Bürkner) | **Synthetic** (simulated GLMs + AUC meta-GLM) | 7 double-bounded & 8 lower-bounded GLM families $\times$ 5 causal formulas ($d=4\text{--}6$ each); non-hierarchical `Beta` meta-GLM (`m_auc`) | **Paper 6** (non-nested likelihood/formula graph template, synthetic) |
| [osf.io/xgkzv](https://osf.io/xgkzv) | *Prediction Can Be Safely Used as a Proxy for Explanation in Causally Unbiased Bayesian GLMs* (Scholz & Bürkner, JSCS 2025) | **Synthetic** (re-analyzes exact same `full_sim_result.RDS` as `tmdcf`) | 10 massive hierarchical `brms` meta-regressions (`gaussian` / `bernoulli`, correlated random slopes per `dataset_id`, 0.8–1.2 GB `.rds` fits, `threading(20)`) | Not suited for fast smoke tests (huge synthetic meta-regressions) |

---

## Detailed Catalog

### 1. `github.com/sims1253/linespots-analysis`

- **URL:** `https://github.com/sims1253/linespots-analysis` (default branch: `master`)
- **Datasets:**
  - `Paper/data/full_evaluation.csv` (138.7 KB): **486 rows** total, **480 valid rows** after dropping 6 rows with `FixCount == 0`. Crossed experimental design over **2 algorithms** (`Linespots`: 240, `Bugspots`: 240), **32 open-source projects** (e.g., `mysql-server`, `woocommerce`, `angular`, `discourse`, `bootstrap`), **8 programming languages** (`Java`: 120, `JavaScript`: 72, `TypeScript`: 66, `C`: 54, `Python`: 48, `C++`: 42, `PHP`: 42, `Ruby`: 36), and **3 future horizons** (`500`, `1000`, `1500` commits). Continuous standardized covariates: `LOC`, `FixCount`, `Origin`. Outcomes: `AUROC`, `EXAM`, `AUCEC1`, `AUCEC5`, `EInspectF`, `EInspect10`, `EInspect100`, `Runtime`.
  - `Thesis/data.csv` (5.7 MB): **780 rows**, 42 columns (earlier MSc thesis evaluation with additional weighting schemes; models in `Thesis/rq1/gauss.R`, `rq2/rq2.R`, `rq4/rq4.R` are mostly Gaussian/Beta precursors to the cleaner Paper models).
- **Models in `Paper/Report/RQ1_analysis_report.Rmd` (28 `brms` models):**
  - Every outcome is evaluated across the same 4-model nested ladder:
    - `M1`: `y ~ 1 + Algorithm + LOC`
    - `M2`: `y ~ 1 + Algorithm + LOC + FixCount`
    - `M3`: `y ~ 1 + Algorithm + LOC + FixCount + (1 | Project)` (32 random intercepts + $\sigma_{\text{Project}}$)
    - `M4`: `y ~ 1 + Algorithm + LOC + FixCount + (1 | Project) + (1 | language)` (32 Project + 8 language random intercepts + 2 SDs)
  - Families & parameter counts across `M1`–`M4`:
    - `AUROC`, `EXAM` — `Beta()` (logit link + $\phi$): $d \in \{4, 5, 38, 47\}$. Priors: `Intercept ~ N(-2, 1)` (or `N(-1, 1)`), `b ~ N(0, 0.25)` (or `0.15`), `sd ~ Weibull(2, 1)`, `phi ~ N(50, 20)`.
    - `EInspectF`, `EInspect10`, `EInspect100` — `negbinomial()` (log link + shape): $d \in \{4, 5, 38, 47\}$.
    - `AUCEC1`, `AUCEC5` — `zero_inflated_beta()` (logit link + $\phi$ + `zi`): $d \in \{5, 6, 39, 48\}$.
  - **Sampling diagnostics note:** The author explicitly configured `adapt_delta = 0.999, max_treedepth = 15` across `RQ1` and `RQ2`, confirming nontrivial funnel/curvature geometry in Stan/NUTS.
- **Models in `Paper/Report/RQ2_analysis_report.Rmd` (16 `brms` models on `Runtime`):**
  - Same 4-model covariate/hierarchical ladder `M1`–`M4` crossed with 4 likelihood families:
    1. `lognormal()` ($d \in \{4, 5, 38, 47\}$)
    2. `shifted_lognormal()` (+ non-decision time `ndt`; $d \in \{5, 6, 39, 48\}$)
    3. `mixture(lognormal(), lognormal())` (two-component mixture with separate `mu1, mu2`, `sigma1, sigma2`, mixing weight `theta`; $d \in \{9, 11, 77, 95\}$)
    4. `mixture(shifted_lognormal(), shifted_lognormal())` (with `ndt1 ~ U(0, 0.005)`, `ndt2 ~ U(0, 210)`, `sd ~ Gamma(0.1, 0.01)`; $d \in \{11, 13, 79, 97\}$)
- **Paper Matches:**
  - **Paper 6 (FEP Model Graph):** `RQ2` provides an authentic 16-model (or 8-model single-component) non-nested + nested graph on real `Runtime` data; `RQ1` provides clean 4-model nested hierarchical ladders.
  - **Paper 7 (Compiler-Pass Reparam HMC):** `mauroc4` / `mexam4` (`Beta`, $d=47$) and `mEInspectF4` (`negbinomial`, $d=47$) have classic two-level `(1|Project) + (1|language)` funnels with small group count ($J_{\text{lang}} = 8$).
  - **Paper 8 (Polished Black-Box INLA):** `mauroc4` / `mexam4` / `mEInspectF4` partition naturally into a 40D conditionally near-Gaussian latent block $x = (u_{\text{Project}}, u_{\text{language}})$ and a 7D hyperparameter block $\theta = (\beta_0, \beta_{\text{Alg}}, \beta_{\text{LOC}}, \beta_{\text{Fix}}, \log\phi, \log\sigma_{\text{Proj}}, \log\sigma_{\text{Lang}})$, testing both automatic block discovery and PSIS/exact polishing under non-Gaussian (`Beta`/`NegBin`) likelihoods.
  - **Paper 10 (Unbiased Parallel HMC):** `mauroc3` ($d=38$) and `mauroc4` ($d=47$) are moderate-dimensional, anisotropic, non-Gaussian real posteriors ideal for measuring meeting-time scaling and parallel variance reduction.

---

### 2. `osf.io/ad7qu` $\leftrightarrow$ `github.com/sims1253/implicit-priors`

- **OSF Status:** `https://api.osf.io/v2/nodes/ad7qu/files/osfstorage/` currently contains **0 files** (project metadata shell titled *"Generative Bayesian Modeling with Implicit Priors"*). All code and data are hosted at **`https://github.com/sims1253/implicit-priors`** (`master` branch).
- **Case 1 — Bodyfat Gamma Regression (`case_1/gamma_case_study.qmd`, `case_1/bodyfat.txt`):**
  - **Dataset:** Real-world bodyfat dataset (`bodyfat.txt`, 23.4 KB, 252 rows; **$N = 251$** after `siri > 1`). Response `y = siri` (body fat %, positive); **$K = 13$** standardized anthropometric predictors (`age`, `weight`, `height`, `neck`, `chest`, `abdomen`, `hip`, `thigh`, `knee`, `ankle`, `biceps`, `forearm`, `wrist`).
  - **Model:** `brm(bf(y ~ ., center = FALSE), family = Gamma("log"))`, **$d = 15$** unconstrained parameters (intercept + 13 slopes + `log(shape)`). Also fitted with observation weights `bf(y | weights(weight_var) ~ ., center = FALSE)` across 4 prior tiers (`weakly-informative`, `very-weakly-informative`, `vague`, `flat`).
  - **Paper Matches:** Fast, real-world $d = 15$ smoke test for **Paper 10** (collinear predictors $\Rightarrow$ strong anisotropy/ridges), **Paper 7** (affine + nonlinear ridge flattening), and **Paper 6** (prior-sensitivity or covariate-subset graph).
- **Case 2 — High-Dimensional R2D2 Shrinkage (`case_2/sim_intercept-only/`, `case_2/sim_nonzero-betas/`):**
  - **Dataset:** Synthetic ($n = 100, p = 250$, standard normal design $X$).
  - **Model:** `brm(y | weights(w) ~ 0 + X1 + ... + X250, family = gaussian())` with `R2D2(mean_R2 = 0.95, prec_R2 = 1, cons_D2 = 0.01)` prior on $\beta$ and `student_t(1, 0, 1)` on $\sigma$. **$d \approx 502$** (250 slopes, 250-simplex $\phi$, $R^2$, $\sigma$). Required `warmup = 10000, adapt_delta = 0.95` in `cmdstanr`.
  - **Paper Matches:** Severe $p > n$ hierarchical shrinkage funnel—strong future stress benchmark for **Paper 7** (too heavy for a first smoke test).
- **Case 3 — Latent-Variable SEMs (`case_3/R/simulation_conditions.R`):**
  - **Models:**
    1. `gdsem` (`brms` multivariate `mi()` model): 4 latent factors `x1..x4`, 12 observed indicators `y1i1..y4i3`, heteroscedastic mediation `x4 | mi() ~ 0 + mi(x1) + mi(x2) + mi(x3)` with `sigma ~ mi(x1) + mi(x2) + mi(x3)`, $N = 75$, $d \approx 340$ (including $4N = 300$ latent factor scores).
    2. `poldem` (`blavaan` SEM): Bollen's Political Democracy 3-factor SEM (`ind60`, `dem60`, `dem65`, 11 indicators, 5 residual correlations, $N = 75$).
  - **Paper Matches:** `gdsem` is an interesting non-standard latent-block target for **Paper 8**, but synthetic and higher porting friction than `linespots`.

---

### 3. `osf.io/tmdcf` $\leftrightarrow$ `github.com/sims1253/ms_calibration`

- **OSF Contents:** `double-bounded.zip` (282.5 MB, 21 entries) and `lower-bounded.zip` (387.7 MB, 28 entries). Scripts and Rmd reports are mirrored verbatim in **`https://github.com/sims1253/ms_calibration`** (`master` branch); OSF adds the large `.RDS` simulation outputs (`full_sim_result.RDS`, `m_auc.RDS`).
- **Underlying Simulation Models (`sims_double_bounded.R`, `sims_lower_bounded.R`):**
  - **Dataset:** Purely synthetic DAG ($x, z_1, z_2, z_3, z_4 \to y$), $N = 100$ per dataset, 200 datasets per condition.
  - **Formulas (5 causal adjustment sets):** `y ~ x + z1 + z2`, `y ~ x + z2`, `y ~ x + z1`, `y ~ x + z1 + z2 + z3`, `y ~ x + z1 + z2 + z4` ($d = 4\text{--}6$ per model, non-hierarchical).
  - **Likelihood families:**
    - *Double-bounded (7 families)*: `beta`, `kumaraswamy`, `logitnormal`, `cauchitnormal`, `cloglognormal`, `simplex`, `gaussian` across `logit`, `cauchit`, `cloglog`, `identity` links.
    - *Lower-bounded (8 families)*: `gamma`, `weibull`, `lognormal`, `softplusnormal`, `frechet`, `betaprime`, `gompertz`, `gaussian` across `log`, `softplus`, `identity` links (via `sims1253/bayesfam`).
- **Meta-Analysis Models (`db-analysis.Rmd`, `lb-analysis.Rmd`):**
  - `m1`: `brm(auc ~ 1 + fit_link + fit_family + data_link + data_family + shape + formula + fit_link*data_link + fit_family*data_family, family = Beta())` — fixed-effects interaction Beta GLM ($d \approx 50\text{--}80$) fit to aggregated simulation AUCs.
- **Paper Matches:** The multi-family $\times$ multi-formula grid is a clean conceptual template for **Paper 6** (non-nested likelihood/link comparison on a single dataset), but because the data are synthetic and each GLM is tiny ($d \le 6$), `linespots-analysis` (`RQ2`) is strictly superior for a real-world case study.

---

### 4. `osf.io/xgkzv`

- **OSF Contents:** `manuscript.pdf`, `result_supplement.pdf`, `likelihood_link_discussion.pdf`, and two simulation folders (`double_bounded_simulation/`, `lower_bounded_simulation/`).
- **Dataset:** Re-uses the **exact same** `full_sim_result.RDS` files as `osf.io/tmdcf` (byte-identical: 265,832,805 B and 364,710,351 B).
- **Models (10 `brms` hierarchical meta-regressions, 0.80–1.24 GB `.rds` fits):**
  - Continuous (`log(abs_bias)`, `log(p_sd)`, `log(rmse_s)`): `gaussian()` with
    `y ~ 1 + formula*data_link_transformed*shape + relative_delta_elpd_loo_s:formula:data_link_transformed:shape + (1 + formula + relative_delta_elpd_loo_s:formula | dataset_id)`
  - Binary (`sig95` for `fpr`, `tpr`): `bernoulli()` with uncorrelated random effects `(... || dataset_id)`.
  - Required `threads = threading(20)` and 1 chain in `cmdstanr` due to massive row counts and thousands of `dataset_id` groups ($d \sim 10^4$).
- **Paper Matches:** **Not recommended** for Colab-GPU smoke tests (synthetic simulation meta-data, extreme scale, multi-hundred-MB `.RDS` dependency).

---

## Porting Notes for Colab-GPU Smoke Tests (JAX fp64)

1. **`linespots` `mauroc4` / `mexam4` (`Beta` GLMM, $N=480, d=47$):** Download `full_evaluation.csv` (139 KB) directly via raw GitHub URL, drop `FixCount == 0` ($N=480$), z-score `LOC` and `FixCount`, integer-encode `Project` ($0..31$) and `language` ($0..7$). Log-density is ~25 lines of pure JAX (`jax.scipy.special.gammaln` for Beta log-pdf + Weibull/Normal priors). Trivial to test both centered and non-centered parameterizations in Papers 7, 8, and 10.
2. **`linespots` `Runtime` 8-model / 16-model graph (`RQ2`, $N=480$):** Same CSV, positive response `Runtime`. Start with the 8 single-component models (`lognormal` and `shifted_lognormal` $\times$ `M1`–`M4`, $d \in [4, 48]$) for Paper 6's FEP perturbation graph, then optionally add `mln1`–`mln4` (`mixture(lognormal, lognormal)`) to test cycle-closure under multimodality.
3. **`implicit-priors` `bodyfat` Gamma-log GLM ($N=251, d=15$):** Download `bodyfat.txt` (23 KB), filter `siri > 1`, z-score the 13 predictors. Log-density is ~15 lines of JAX; compiles and runs in seconds on Colab T4/L4 for Paper 10 / Paper 7 smoke tests.
