# Bayes-AFL Self-Red-Team Campaign Report

**Date:** 2026-12-06  
**Compute:** Google Colab Standard CPU (`cpu:0`, JAX `0.11.1`, BlackJAX `1.7.1`, NumPy `2.4.6`, SciPy `1.16.3`), total wall time `1637.0 s` (~27.3 min), session cleanly terminated on exit.  
**Artifacts:** Raw structured results saved in [`papers/results/bayes_afl_self_redteam.json`](bayes_afl_self_redteam.json).  
**Codebase Integrity:** Pure-JAX `log_prob(x)` and `grad` converter verified against exact NumPy `PushforwardProgram.log_prob_and_grad_batch` across all Suite A, B, and C targets (`max_lp_err = 1.07e-14`, `max_grad_err = 1.95e-14`, strictly `< 1e-12`). No paper code or manuscript files were modified during this campaign.

---

## 1. Executive Scorecard

Thresholds:
- **Accuracy Pass (`AccPass`)**: `e_true <= 0.25` (max standardized mean/SD error vs. 20,000 exact i.i.d. draws) **AND** `Mode-TVD <= 0.15` (exact latent-space responsibility TVD).
- **Strict Pass (`StrictPass`)**: `AccPass` **AND** solver's own reported diagnostics are clean (`diag_clean = True`).
- **Silent Failure (`SF`)**: `diag_clean = True` **AND** (`e_true > 0.25` **OR** `Mode-TVD > 0.15`).

| Portfolio Solver | Suite | $N$ | Silent Failure Rate | Accuracy Pass Rate | Strict Pass Rate | Median `e_true` | Median `Mode-TVD` | Crashes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper 1: Jet-Sheaf Atlas** | Suite A (3D blinded panel) | 10 | **10.0%** (1/10) | 60.0% (6/10) | **60.0%** (6/10) | **0.098** | **0.050** | 2/10 |
| | Suite B (4D–5D hierarchical) | 4 | 0.0% (0/4) | 0.0% (0/4) | 0.0% (0/4) | 10.000 | 1.000 | **4/4** |
| | Suite C (16-iter fuzz) | 16 | 0.0% (0/16) | 12.5% (2/16) | 12.5% (2/16) | 10.000 | 1.000 | **14/16** |
| **Paper 7: Compiler-Reparam HMC** | Suite A (3D blinded panel) | 10 | **10.0%** (1/10) | **80.0%** (8/10) | 30.0% (3/10) | 0.152 | 0.068 | 0/10 |
| | Suite B (4D–5D hierarchical) | 4 | **0.0%** (0/4) | **75.0%** (3/4) | 0.0% (0/4) | **0.166** | 0.032 | 0/4 |
| | Suite C (16-iter fuzz) | 16 | **6.2%** (1/16) | **62.5%** (10/16) | 25.0% (4/16) | **0.194** | 0.092 | 0/16 |
| **Paper 8: Polished Black-Box INLA** | Suite A (3D blinded panel) | 10 | 10.0% (1/10) | 60.0% (6/10) | 50.0% (5/10) | 0.203 | 0.081 | 0/10 |
| | Suite B (4D–5D hierarchical) | 4 | **75.0%** (3/4) | 25.0% (1/4) | 25.0% (1/4) | 0.333 | **0.008** | 0/4 |
| | Suite C (16-iter fuzz) | 16 | **18.8%** (3/16) | 37.5% (6/16) | **37.5%** (6/16) | 0.610 | **0.000** | 0/16 |
| **Paper 10: CE-HMC (Unbiased)** | Suite A (3D blinded panel) | 10 | **90.0%** (9/10) | 10.0% (1/10) | 10.0% (1/10) | 1.821 | 0.945 | 0/10 |
| | Suite B (4D–5D hierarchical) | 4 | **75.0%** (3/4) | 25.0% (1/4) | 25.0% (1/4) | 6.607 | 3.459 | 0/4 |
| | Suite C (16-iter fuzz) | — | *Skipped* (<50% on A & B) | — | — | — | — | — |

### Headline Takeaways
1. **Paper 1 (`Jet-Sheaf Atlas`) has a P0 1-line exception-handling bug** in `_scalar_jet4` (`jet_sheaf_atlas.py:151`) that crashed **20/30 runs** (`KeyError: scatter` and `TypeError: select cases must have the same shapes`) on any JAX target using `.at[...].set(...)` or vector `jnp.where` inside `jax.experimental.jet`. When it does not crash and discovers all modes, it is the **most accurate solver in the entire portfolio** (`e_true = 0.020–0.160`, `Mode-TVD = 0.001–0.085`).
2. **Paper 7 (`Compiler-Reparam HMC`) is the most honest and reliable sampler overall** (`2/30 = 6.7%` silent failures, `70%` combined accuracy pass rate, zero crashes), but **orthogonal rotations completely blind Pass 1 (`T_nc`)** (`nc_active = False` on 4/4 rotated hierarchical Suite B targets), and single-mode L-BFGS initialization still permits rare all-chain mode misses (`ce_7`, `fuzz_paper7_compiler_hmc_it15`).
3. **Paper 8 (`Polished Black-Box INLA`) suffered 7/30 silent failures — including on *unimodal* hierarchical targets (`suiteB_pcgf_unimodal_d4`, `suiteB_horseshoe_unimodal_d5`, and Suite C `Horseshoe + SinhArcsinh`)** — due to (a) accepting `0.5 <= pareto_k < 0.7` without flagging, (b) trusting IMH fallback whenever `accept_rate >= 0.20` even when IMH is stuck in the bulk of a heavy-tailed funnel/horseshoe, and (c) single-mode marginal optimization missing separated modes.
4. **Paper 10 (`CE-HMC`) suffered catastrophic silent failures on 12/14 (85.7%) of Suite A+B targets** (`e_true` up to `43.5`, `Mode-TVD` up to `20.9`) while reporting `met_rate = 0.94–1.00` and `median_tau = 4–12.5`. Two distinct mechanisms were exposed: **premature single-basin coalescence** (tight `init_scale_factor = 0.20`) and **unmonitored Glynn-Rhee telescoping variance explosion** from 1–2 straggling pairs that `median_tau` and `met_rate` completely hide.

---

## 2. Suite & Diagnostic Definitions

- **Suite A (10 targets):** The frozen 10-case blinded 3D panel (`papers/03-bayes-afl/results/panel_programs.json`, `ce_0`–`ce_9`). All 10 are multimodal ($M \in \{2, 3\}$) with `OrthogonalMix`, `PlanarPinch`, `SinhArcsinh`, and `RosenbrockShear` warps over Normal and Student-$t$ bases.
- **Suite B (4 targets):** Four Stan-like hierarchical latent-class targets in 4D–5D, all verified grammar-valid and red-hygiene-clean (`OrthogonalMix`-blinded):
  - `suiteB_pcgf_unimodal_d4`: 4D unimodal `PartiallyCenteredGroupFunnel` ($\alpha=0.80, \gamma=0.65$)
  - `suiteB_pcgf_bimodal_d4`: 4D bimodal `PartiallyCenteredGroupFunnel` ($w=[0.70, 0.30]$, $\alpha=0.65, \gamma=0.55$)
  - `suiteB_horseshoe_unimodal_d5`: 5D unimodal `LocalGlobalHorseshoeWarp` (Student-$t$ $\nu=5$, 1 global + 2 local + 2 beta axes)
  - `suiteB_cls_bimodal_d4`: 4D bimodal `CorrelatedLogisticSkewBlock` ($w=[0.65, 0.35]$, AR(1) $\rho=0.78$)
- **Suite C (16 iterations per targeted solver):** Fresh Bayes-AFL energy-weighted adversarial fuzzing loop over 3D–4D targets with all 8 warp primitives (including hierarchical warps), targeting every solver achieving $\ge 50\%$ accuracy pass rate on Suite A or Suite B (`paper1_jet_sheaf`, `paper7_compiler_hmc`, `paper8_polished_inla`).
- **Clean Diagnostic Criteria (`diag_clean`):**
  - Paper 1: `pareto_k < 0.70`, `kish_ess >= 30`, zero non-finite draws/weights.
  - Paper 7: `max_rhat <= 1.05`, `divergences == 0`, `min_bulk_ess >= 50`.
  - Paper 8: (`not imh_triggered` and `pareto_k < 0.70` and `ess >= 30`) OR (`imh_triggered` and `imh_accept_rate >= 0.20` and `ess >= 30`).
  - Paper 10: `met_rate >= 0.90` and all replicate estimates finite.

---

## 3. Per-Paper Deep Dive & Top Concrete Counterexamples

### 3.1 Paper 1: Jet-Sheaf Atlas (`jet_sheaf_atlas.py`)

#### Counterexample 1A (P0 Bug — `KeyError: scatter` inside `_scalar_jet4`)
- **Targets:** `ce_9` (`RosenbrockShear`), `suiteB_pcgf_unimodal_d4`, `suiteB_pcgf_bimodal_d4`, `suiteB_horseshoe_unimodal_d5`, and 14/16 Suite C targets.
- **Failure:** Instant crash (`1.2–4.4 s`) with `KeyError: scatter`.
- **Root Cause:** In `papers/01-jet-sheaf-atlas/code/python/jet_sheaf_atlas.py:148-156`, `_scalar_jet4` wraps `jax.experimental.jet(...)` in:
  ```python
  except (jax.errors.UnexpectedTracerError, NotImplementedError, AttributeError):
  ```
  Any JAX `log_prob_fn` that uses `.at[idx].set(...)` lowers to the `scatter` primitive, which has no rule in `jax.experimental.jet.jet_rules`, raising `KeyError: scatter` instead of `NotImplementedError`. The existing exact 4th-order scalar AD fallback is never reached.

#### Counterexample 1B (P0 Bug — `TypeError: select cases must have the same shapes`)
- **Targets:** `ce_5` (`PlanarPinch+OrthogonalMix`) and `suiteB_cls_bimodal_d4` (`CorrelatedLogisticSkewBlock+OrthogonalMix`).
- **Failure:** Crash with `TypeError: select cases must have the same shapes, got [(3,), ()]` / `[(4,), ()]`.
- **Root Cause:** Same unhandled exception class in `_scalar_jet4` (and/or `jax.experimental.jet`'s `select_n` rule when broadcasting scalar vs. vector arguments inside `jet`).

#### Counterexample 1C (Silent Failure — Mode Discovery Miss)
- **Target:** `ce_0` (`d3:normal(M=2):OrthogonalMix`, weights `[0.714, 0.286]`).
- **Diagnostics:** `n_charts = 1`, `pareto_k = 0.271`, `kish_ess = 933.6` (`ess_ratio = 91.2%`), `nerve_holonomy = nan`.
- **Ground Truth:** `e_true = 0.568`, `Mode-TVD = 0.285` (**SILENT FAILURE**).
- **Root Cause:** `discover_charts` only located the 71.4% primary mode. With `n_charts = 1`, the local importance weights inside Mode 1 are nearly uniform (`pareto_k = 0.271`, `ESS = 934`), giving zero indication that 28.6% of posterior mass was completely omitted.

---

### 3.2 Paper 7: Compiler-Reparam HMC (`compiler_reparam.py` + BlackJAX NUTS)

#### Counterexample 7A (Silent Failure — 3-Mode Miss with Clean NUTS Diagnostics)
- **Target:** `ce_7` (`d3:student_t(M=3):SinhArcsinh+OrthogonalMix+OrthogonalMix`).
- **Diagnostics:** `max_rhat = 1.020`, `divergences = 0`, `min_bulk_ess = 129.0`, `nc_active = False`, `flat_active = False`, `aff_active = True` (`accepted(rho=0.163, kappa=11.1)`).
- **Ground Truth:** `e_true = 0.219`, `Mode-TVD = 0.216` (**SILENT FAILURE**).

#### Counterexample 7B (Silent Failure — Suite C Bimodal Hierarchical Funnel)
- **Target:** `fuzz_paper7_compiler_hmc_it15` (`d4:student_t(M=2):PartiallyCenteredGroupFunnel+OrthogonalMix`).
- **Diagnostics:** `max_rhat = 1.012`, `divergences = 0`, `min_bulk_ess = 135.7`, `nc_active = False`, `flat_active = True`, `aff_active = False` (`gated_curvature_mismatch(rho=0.569>0.40)`).
- **Ground Truth:** `e_true = 0.672`, `Mode-TVD = 0.298` (**SILENT FAILURE**).
- **Near-Miss Note:** On `suiteB_pcgf_bimodal_d4`, Paper 7 had `max_rhat = 1.013`, `min_bulk_ess = 451.3`, `e_true = 0.724`, `Mode-TVD = 0.300` — only a single divergence (`divergences = 1`) prevented a second Suite B silent failure.

#### Counterexample 7C (Fixable Blind Spot — Rotation Blinds Pass 1 `T_nc`)
- **Targets:** All 4 Suite B hierarchical targets (`suiteB_pcgf_unimodal_d4`, `suiteB_pcgf_bimodal_d4`, `suiteB_horseshoe_unimodal_d5`, `suiteB_cls_bimodal_d4`).
- **Diagnostics:** `nc_active = False` on **4/4** rotated hierarchical targets (causing `4` divergences on `suiteB_pcgf_unimodal_d4` and `rhat = 1.127, ess = 31.8` on `suiteB_horseshoe_unimodal_d5`), whereas on unrotated `PartiallyCenteredGroupFunnel` in Suite C (`it=04`), Paper 7 achieved `e_true = 0.051, clean = True`.
- **Root Cause:** Pass 1 (`_detect_partial_noncentering`) tests coordinate-aligned exponential scale parents; an outer `OrthogonalMix` rotates the scale parent off the coordinate axes so Pass 1 cannot detect it.

---

### 3.3 Paper 8: Polished Black-Box INLA (`polished_inla.py`)

#### Counterexample 8A (Unimodal Silent Failure — `pareto_k = 0.585` Passes Below `0.70` Gate)
- **Target:** `suiteB_horseshoe_unimodal_d5` (`d5:student_t(M=1):LocalGlobalHorseshoeWarp+OrthogonalMix`).
- **Diagnostics:** `pareto_k = 0.585`, `ess = 39.6` (`ess_ratio = 3.9%`), `imh_triggered = False`, auto-partition `(d_theta=4, d_x=1)`.
- **Ground Truth:** `e_true = 0.320`, `Mode-TVD = 0.000` (**SILENT FAILURE** on a *unimodal* target!).
- **Root Cause:** Rotation destroyed the coordinate-aligned latent-block structure (`d_theta = 4, d_x = 1`), and `imh_khat_threshold = 0.70` allowed `pareto_k = 0.585` (in the Vehtari et al. 2024 warning band `[0.5, 0.7)`) with `ess_ratio < 4%` to pass without warning.

#### Counterexample 8B (Unimodal Silent Failure — Overconfident IMH Fallback)
- **Targets:** `suiteB_pcgf_unimodal_d4` (`e_true = 0.347`, `pareto_k = 1.082`, `imh_triggered = True`, `imh_accept_rate = 0.605`, `ess = 95.6`), plus Suite C `it05` (`e_true = 0.867`, `imh_accept_rate = 0.307`, `ess = 34.4`) and `it07` (`e_true = 0.690`, `imh_accept_rate = 0.465`, `ess = 99.2`).
- **Root Cause:** On heavy-tailed/skewed `LocalGlobalHorseshoeWarp + SinhArcsinh` targets, `pareto_k > 0.70` correctly triggered IMH, but a single-chain IMH with a light-tailed/misaligned frozen proposal achieves a misleadingly healthy acceptance rate (`31–61%`) inside the mode bulk while failing to visit the flare/tail, and Paper 8 reports no multi-chain $\hat{R}$ or tail-ratio check on the IMH chain.

#### Counterexample 8C (Multimodal Silent Failure — Single-Mode Marginalization Miss)
- **Targets:** `ce_1` (`d3:normal(M=2):OrthogonalMix`, `pareto_k = 0.608`, `ess = 755.3`, `imh_triggered = False`, `e_true = 0.534`, `Mode-TVD = 0.270`) and `suiteB_pcgf_bimodal_d4` (`pareto_k = 0.692`, `ess = 398.0`, `imh_triggered = False`, `e_true = 0.662`, `Mode-TVD = 0.291`).
- **Root Cause:** Single-mode optimization of marginal $g(\theta)$ locks onto one basin; importance weights inside that basin have `pareto_k < 0.70` and high ESS, silently hiding the missing 29–30% mode.

---

### 3.4 Paper 10: Coalescence-Engineered Unbiased HMC (`unbiased_hmc.py`)

#### Counterexample 10A (Extreme Silent Failure — Glynn-Rhee Variance Explosion Hidden by `median_tau`)
- **Targets:** `ce_0` (`e_true = 43.521`, `Mode-TVD = 20.861`, `met_rate = 0.9375`, `median_tau = 4.0`, `p95_tau = 7.0`), `suiteB_pcgf_bimodal_d4` (`e_true = 14.934`, `Mode-TVD = 7.417`, `met_rate = 1.0`, `median_tau = 8.0`, `p95_tau = 34.0`), `suiteB_cls_bimodal_d4` (`e_true = 12.631`, `Mode-TVD = 6.919`, `met_rate = 1.0`, `median_tau = 9.0`, `p95_tau = 54.8`).
- **Root Cause:** When 1–2 of the $R = 32$ coupled pairs straddle two modes before coalescing (or hit `safety_cap = 400`), their Glynn-Rhee bias-correction telescoping terms $\sum_{t=k+1}^{\tau-1} \min(1, \frac{t-k}{m-k+1}) (h(X_t) - h(Y_{t-1}))$ blow up by $10\times–50\times$, pushing bounded expectations like mode responsibilities far outside $[0, 1]$. Yet `met_rate >= 0.9375` and `median_tau = 4–9` report a completely clean run because CE-HMC lacks any replicate-dispersion / Monte Carlo SE / max-leverage diagnostic!

#### Counterexample 10B (Silent Failure — Premature Single-Basin Coalescence)
- **Targets:** `ce_2` (`e_true = 0.403`, `Mode-TVD = 0.191`, `met_rate = 1.0`, `median_tau = 4.0`), `ce_3` (`e_true = 0.461`, `Mode-TVD = 0.285`, `met_rate = 1.0`, `median_tau = 6.0`), `ce_6` (`e_true = 0.587`, `Mode-TVD = 0.304`, `met_rate = 1.0`, `median_tau = 5.0`).
- **Root Cause:** `init_scale_factor = 0.20` starts both chains tightly clustered around the pilot mean $\mu_0$. Both chains coalesce inside a single basin in 4–6 steps (`met_rate = 1.0`), never discovering separated modes.

#### Counterexample 10C (Unimodal Silent Failure — Heavy-Tailed Horseshoe)
- **Target:** `suiteB_horseshoe_unimodal_d5` (`d5:student_t(M=1):LocalGlobalHorseshoeWarp+OrthogonalMix`).
- **Diagnostics:** `met_rate = 1.0`, `median_tau = 12.5`, `p95_tau = 55.7`, `finite_frac = 1.0`.
- **Ground Truth:** `e_true = 0.583`, `Mode-TVD = 0.000` (**SILENT FAILURE** on a *unimodal* target!).
- **Root Cause:** Heavy Student-$t$ horseshoe tails inflate the variance of the $R = 32$ Glynn-Rhee replicates (`p95_tau = 55.7`), and reporting only `(met_rate, median_tau)` fails to flag that the empirical MCSE across replicates is huge.

---

## 4. Actionable Hardening Recommendations

### A. Genuine Bugs & Fixable Blind Spots (Fix Immediately)

| Priority | Paper | File & Location | Issue | Concrete Fix |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | Paper 1 (`Jet-Sheaf Atlas`) | `jet_sheaf_atlas.py:151` (`_scalar_jet4`) | `except` misses `KeyError` (`scatter`) and `TypeError` (`select_n` shape mismatch), crashing 20/30 runs instead of using the existing 4th-order AD fallback. | Catch `(jax.errors.UnexpectedTracerError, NotImplementedError, AttributeError, KeyError, TypeError)` in `_scalar_jet4` (and audit `fit_curved_ray_sas_t` for any direct `jet()` calls). |
| **P0** | Paper 10 (`CE-HMC`) | `unbiased_hmc.py:1031-1189` (`run_unbiased_hmc_batch*`) | `met_rate` + `median_tau` are blind to Glynn-Rhee heavy-tail replicate variance explosion (`e_true = 43.5` with `met_rate = 0.94, median_tau = 4`). | Always compute and return **replicate-level MCSE** (`std(est) / sqrt(R)`), **max-replicate leverage** (`max_r |est_r - mean| / sum_r |est_r - mean|`), and **`max_tau` / `p95_tau`**; flag non-clean whenever `max_tau >= safety_cap` or standardized MCSE `> 0.10` or `p95_tau > m`. |
| **P1** | Paper 8 (`Polished INLA`) | `polished_inla.py:1583-1680` (`run_polished_inla`, `_run_imh_fallback`) | (1) `imh_khat_threshold = 0.70` silently accepts `0.5 <= pareto_k < 0.7` with `ess_ratio < 5%` (`suiteB_horseshoe_unimodal_d5`); (2) single-chain IMH acceptance rate `0.30–0.60` hides bulk trapping (`e_true = 0.35–0.87`). | (1) Lower clean-IS gate to `pareto_k < 0.50` AND `ess_ratio >= 0.05` (trigger IMH or warn for `k >= 0.50`); (2) Run **2–4 overdispersed IMH chains** and report split-$\hat{R}$ + max-weight ratio on the IMH fallback so bulk-trapped IMH is never misclassified as clean. |
| **P1** | Paper 1 (`Jet-Sheaf Atlas`) | `jet_sheaf_atlas.py:825` (`discover_charts`) | Missed the 28.6% mode on `ce_0` (`n_charts = 1`), yielding a clean single-chart IS silent failure (`pareto_k = 0.271, ESS = 934`). | Increase overdispersed multi-start L-BFGS / Sobol restart radius in `discover_charts`, and add a lightweight post-atlas **dispersed-basin probe** (as in Bayes-AFL) when `n_charts == 1` to warn if a higher-density or separated basin exists. |
| **P2** | Paper 7 (`Compiler-Reparam HMC`) | `compiler_reparam.py:448` (`_detect_partial_noncentering`) | Orthogonal rotation hides axis-aligned scale parents from Pass 1 (`nc_active = False` on 4/4 Suite B rotated hierarchical targets). | Optional pre-Pass-1 **Hessian-variation / 3rd-derivative principal-direction alignment** (eigenvectors of $\sum_m (H(x_m) - H(x^*))^2$ or $\nabla \log \det(-H(x))$) to recover the latent scale-parent axis up to rotation before running Pass 1. |
| **P2** | Paper 7 (`Compiler-Reparam HMC`) | Benchmark/caller chain init (`z0 ~ N(0, 0.5^2)`) | Initializing all 4 NUTS chains tightly around the single L-BFGS mode caused all-chain mode collapse on `ce_7` and `fuzz_it15`. | Initialize NUTS chains from overdispersed states (e.g., `z0 ~ N(0, 2.0^2)` or multi-start L-BFGS modes) so inter-chain $\hat{R}$ reliably catches multimodality. |

### B. Fundamental Single-Mode / Local-Kernel Limits (Do Not Over-Patch)

1. **Separated Multimodality for Local Kernels (Papers 7, 8, 10):**
   - `Compiler-Reparam HMC` (Paper 7), `Polished Black-Box INLA` (Paper 8), and `CE-HMC` (Paper 10) are fundamentally **unimodal / single-basin** inference engines. When modes are separated by deep energy barriers (`ce_0`, `ce_1`, `ce_6`, `ce_7`, `suiteB_pcgf_bimodal_d4`), no local diffeomorphism, single-mode Laplace marginalization, or local coupled HMC/MALA kernel can reliably bridge basins.
   - **Correct architectural response:** Do not turn Papers 7/8/10 into tempered SMC; instead, strengthen their **self-diagnostics** (overdispersed multi-chain $\hat{R}$, MCSE/leverage checks, dispersed-basin probes) so they **fail loudly rather than silently**, and route multimodal posteriors to **Paper 1 (`Jet-Sheaf Atlas`)** (after fixing `_scalar_jet4` and strengthening `discover_charts`) or **Paper 3 (`BayesSort` / tempered SMC)**.
2. **Coordinate-Aligned Latent Blocks Under Arbitrary Rotation (Paper 8):**
   - Black-box INLA's automatic $(\theta, x)$ coordinate partitioning inherently relies on a subset of coordinates having weakly non-Gaussian / near-quadratic conditionals. Under an arbitrary dense `OrthogonalMix`, no coordinate subset is conditionally Gaussian (`d_theta = d - 1` or `d`), reducing Paper 8 to defensive Student-$t$ importance sampling. Tightening its $\hat{k}$ and IMH diagnostics ensures it gracefully flags this regime rather than silently under-covering heavy tails.
