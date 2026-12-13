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
1. **Paper 1 (`Jet-Sheaf Atlas`) raised an unhandled exception in `_scalar_jet4`** (`jet_sheaf_atlas.py:151`) on **20/30 runs** (`KeyError: scatter` and `TypeError: select cases must have the same shapes`) when a JAX target used `.at[...].set(...)` or vector `jnp.where` inside `jax.experimental.jet`. (This exception tuple was subsequently widened in `01-jet-sheaf-atlas`.) On targets where it completed and located all basins, its standardized error was `e_true = 0.020–0.160` (`Mode-TVD = 0.001–0.085`).
2. **Paper 7 (`Compiler-Reparam HMC`) recorded the lowest silent-failure count in this run** (`2/30 = 6.7%` silent failures, `70%` combined accuracy pass rate, zero crashes), though orthogonal rotations blinded coordinate-aligned Pass 1 (`T_nc`) (`nc_active = False` on 4/4 rotated hierarchical Suite B targets), and single-mode L-BFGS initialization permitted all-chain mode misses on `ce_7` and `fuzz_paper7_compiler_hmc_it15`.
3. **Paper 8 (`Polished Black-Box INLA`) recorded 7/30 silent failures — including unimodal hierarchical targets (`suiteB_pcgf_unimodal_d4`, `suiteB_horseshoe_unimodal_d5`, and Suite C `Horseshoe + SinhArcsinh`)** — from (a) accepting `0.5 <= pareto_k < 0.7` without warning, (b) treating IMH fallback as clean whenever `accept_rate >= 0.20` even when single-chain IMH remained trapped in the bulk of a heavy-tailed funnel or horseshoe, and (c) single-mode marginal optimization missing separated modes.
4. **Paper 10 (`CE-HMC`) recorded silent failures on 12/14 (85.7%) of Suite A+B targets** (`e_true` up to `43.5`, `Mode-TVD` up to `20.9`) while reporting `met_rate = 0.94–1.00` and `median_tau = 4–12.5`. Two mechanisms accounted for these failures: premature single-basin coalescence (`init_scale_factor = 0.20`) and unmonitored Glynn-Rhee telescoping variance from one or two straggling pairs that `median_tau` and `met_rate` do not expose.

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

## 3. Per-Paper Findings and Concrete Counterexamples

### 3.1 Paper 1: Jet-Sheaf Atlas (`jet_sheaf_atlas.py`)

#### Counterexample 1A (`KeyError: scatter` inside `_scalar_jet4`)
- **Targets:** `ce_9` (`RosenbrockShear`), `suiteB_pcgf_unimodal_d4`, `suiteB_pcgf_bimodal_d4`, `suiteB_horseshoe_unimodal_d5`, and 14/16 Suite C targets.
- **Failure:** Runtime crash (`1.2–4.4 s`) with `KeyError: scatter`.
- **Root Cause:** At campaign time (`2026-12-06`), `_scalar_jet4` wrapped `jax.experimental.jet(...)` in:
  ```python
  except (jax.errors.UnexpectedTracerError, NotImplementedError, AttributeError):
  ```
  Any JAX `log_prob_fn` that uses `.at[idx].set(...)` lowers to the `scatter` primitive, which has no rule in `jax.experimental.jet.jet_rules`, raising `KeyError: scatter` instead of `NotImplementedError`. The 4th-order scalar AD fallback was therefore bypassed. *(Subsequently patched in `01-jet-sheaf-atlas/code/python/jet_sheaf_atlas.py`.)*

#### Counterexample 1B (`TypeError: select cases must have the same shapes`)
- **Targets:** `ce_5` (`PlanarPinch+OrthogonalMix`) and `suiteB_cls_bimodal_d4` (`CorrelatedLogisticSkewBlock+OrthogonalMix`).
- **Failure:** Crash with `TypeError: select cases must have the same shapes, got [(3,), ()]` / `[(4,), ()]`.
- **Root Cause:** Unhandled `TypeError` in `_scalar_jet4` when `jax.experimental.jet`'s `select_n` rule encountered broadcast scalar and vector arguments. *(Subsequently patched alongside `KeyError` in `_scalar_jet4`.)*

#### Counterexample 1C (Silent Failure — Mode Discovery Miss)
- **Target:** `ce_0` (`d3:normal(M=2):OrthogonalMix`, weights `[0.714, 0.286]`).
- **Diagnostics:** `n_charts = 1`, `pareto_k = 0.271`, `kish_ess = 933.6` (`ess_ratio = 91.2%`), `nerve_holonomy = nan`.
- **Ground Truth:** `e_true = 0.568`, `Mode-TVD = 0.285` (**SILENT FAILURE**).
- **Root Cause:** `discover_charts` only located the 71.4% primary mode. With `n_charts = 1`, the local importance weights inside Mode 1 are nearly uniform (`pareto_k = 0.271`, `ESS = 934`), giving no indication that 28.6% of posterior mass was omitted.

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
- **Near-Miss Note:** On `suiteB_pcgf_bimodal_d4`, Paper 7 had `max_rhat = 1.013`, `min_bulk_ess = 451.3`, `e_true = 0.724`, `Mode-TVD = 0.300`; a single divergence (`divergences = 1`) prevented a second Suite B silent failure.

#### Counterexample 7C (Structural Blind Spot — Rotation Blinds Pass 1 `T_nc`)
- **Targets:** All 4 Suite B hierarchical targets (`suiteB_pcgf_unimodal_d4`, `suiteB_pcgf_bimodal_d4`, `suiteB_horseshoe_unimodal_d5`, `suiteB_cls_bimodal_d4`).
- **Diagnostics:** `nc_active = False` on **4/4** rotated hierarchical targets (yielding `4` divergences on `suiteB_pcgf_unimodal_d4` and `rhat = 1.127, ess = 31.8` on `suiteB_horseshoe_unimodal_d5`), whereas on unrotated `PartiallyCenteredGroupFunnel` in Suite C (`it=04`), Paper 7 recorded `e_true = 0.051, clean = True`.
- **Root Cause:** Pass 1 (`_detect_partial_noncentering`) tests coordinate-aligned exponential scale parents; an outer `OrthogonalMix` rotates the scale parent off the coordinate axes so Pass 1 does not trigger.

---

### 3.3 Paper 8: Polished Black-Box INLA (`polished_inla.py`)

#### Counterexample 8A (Unimodal Silent Failure — `pareto_k = 0.585` Passes Below `0.70` Gate)
- **Target:** `suiteB_horseshoe_unimodal_d5` (`d5:student_t(M=1):LocalGlobalHorseshoeWarp+OrthogonalMix`).
- **Diagnostics:** `pareto_k = 0.585`, `ess = 39.6` (`ess_ratio = 3.9%`), `imh_triggered = False`, auto-partition `(d_theta=4, d_x=1)`.
- **Ground Truth:** `e_true = 0.320`, `Mode-TVD = 0.000` (**SILENT FAILURE** on a unimodal target).
- **Root Cause:** Rotation destroyed the coordinate-aligned latent-block structure (`d_theta = 4, d_x = 1`), and `imh_khat_threshold = 0.70` allowed `pareto_k = 0.585` (in the Vehtari et al. 2024 `[0.5, 0.7)` pre-asymptotic band) with `ess_ratio < 4%` to pass without warning.

#### Counterexample 8B (Unimodal Silent Failure — Single-Chain IMH Fallback)
- **Targets:** `suiteB_pcgf_unimodal_d4` (`e_true = 0.347`, `pareto_k = 1.082`, `imh_triggered = True`, `imh_accept_rate = 0.605`, `ess = 95.6`), plus Suite C `it05` (`e_true = 0.867`, `imh_accept_rate = 0.307`, `ess = 34.4`) and `it07` (`e_true = 0.690`, `imh_accept_rate = 0.465`, `ess = 99.2`).
- **Root Cause:** On heavy-tailed or skewed `LocalGlobalHorseshoeWarp + SinhArcsinh` targets, `pareto_k > 0.70` triggered IMH, but a single-chain IMH with a light-tailed frozen proposal maintained a `31–61%` acceptance rate inside the mode bulk without visiting the tail, and no multi-chain $\hat{R}$ or tail-ratio check gated the IMH output.

#### Counterexample 8C (Multimodal Silent Failure — Single-Mode Marginalization Miss)
- **Targets:** `ce_1` (`d3:normal(M=2):OrthogonalMix`, `pareto_k = 0.608`, `ess = 755.3`, `imh_triggered = False`, `e_true = 0.534`, `Mode-TVD = 0.270`) and `suiteB_pcgf_bimodal_d4` (`pareto_k = 0.692`, `ess = 398.0`, `imh_triggered = False`, `e_true = 0.662`, `Mode-TVD = 0.291`).
- **Root Cause:** Single-mode optimization of marginal $g(\theta)$ locks onto one basin; importance weights inside that basin have `pareto_k < 0.70` and high ESS, masking the missing 29–30% mode.

---

### 3.4 Paper 10: Coalescence-Engineered Unbiased HMC (`unbiased_hmc.py`)

#### Counterexample 10A (Silent Failure — Glynn-Rhee Variance Hidden by `median_tau`)
- **Targets:** `ce_0` (`e_true = 43.521`, `Mode-TVD = 20.861`, `met_rate = 0.9375`, `median_tau = 4.0`, `p95_tau = 7.0`), `suiteB_pcgf_bimodal_d4` (`e_true = 14.934`, `Mode-TVD = 7.417`, `met_rate = 1.0`, `median_tau = 8.0`, `p95_tau = 34.0`), `suiteB_cls_bimodal_d4` (`e_true = 12.631`, `Mode-TVD = 6.919`, `met_rate = 1.0`, `median_tau = 9.0`, `p95_tau = 54.8`).
- **Root Cause:** When one or two of the $R = 32$ coupled pairs straddle two modes before coalescing (or hit `safety_cap = 400`), their Glynn-Rhee bias-correction telescoping terms $\sum_{t=k+1}^{\tau-1} \min(1, \frac{t-k}{m-k+1}) (h(X_t) - h(Y_{t-1}))$ inflate by $10\times–50\times$, pushing bounded expectations such as mode responsibilities outside $[0, 1]$. Meanwhile `met_rate >= 0.9375` and `median_tau = 4–9` pass a clean diagnostic rule that omits replicate-level MCSE, max-replicate leverage, and `max_tau`.

#### Counterexample 10B (Silent Failure — Premature Single-Basin Coalescence)
- **Targets:** `ce_2` (`e_true = 0.403`, `Mode-TVD = 0.191`, `met_rate = 1.0`, `median_tau = 4.0`), `ce_3` (`e_true = 0.461`, `Mode-TVD = 0.285`, `met_rate = 1.0`, `median_tau = 6.0`), `ce_6` (`e_true = 0.587`, `Mode-TVD = 0.304`, `met_rate = 1.0`, `median_tau = 5.0`).
- **Root Cause:** `init_scale_factor = 0.20` starts both chains near the pilot mean $\mu_0$. Both chains coalesce inside one basin in 4–6 steps (`met_rate = 1.0`), missing separated modes.

#### Counterexample 10C (Unimodal Silent Failure — Heavy-Tailed Horseshoe)
- **Target:** `suiteB_horseshoe_unimodal_d5` (`d5:student_t(M=1):LocalGlobalHorseshoeWarp+OrthogonalMix`).
- **Diagnostics:** `met_rate = 1.0`, `median_tau = 12.5`, `p95_tau = 55.7`, `finite_frac = 1.0`.
- **Ground Truth:** `e_true = 0.583`, `Mode-TVD = 0.000` (**SILENT FAILURE** on a unimodal target).
- **Root Cause:** Heavy Student-$t$ horseshoe tails inflate the dispersion of the $R = 32$ Glynn-Rhee replicates (`p95_tau = 55.7`), which `(met_rate, median_tau)` alone does not flag.

---

## 4. Post-Campaign Status and Structural Scope

1. **Patched vs. open diagnostic gaps:**
   - **Paper 1 (`_scalar_jet4` fallback):** `_scalar_jet4` in `01-jet-sheaf-atlas/code/python/jet_sheaf_atlas.py` was updated after this run to catch `KeyError` and `TypeError` and fall back to 4th-order scalar AD. Single-chart mode misses (`ce_0`, Counterexample 1C) remain a documented limitation of finite-budget mode search.
   - **Paper 7 (`Compiler-Reparam HMC`):** Coordinate-aligned Pass 1 (`T_nc`) remains intentionally restricted to axis-aligned scale parents in `07-compiler-reparam-hmc`; rotated funnels and multi-basin initialization sensitivity are documented in the manuscript.
   - **Paper 8 (`Polished Black-Box INLA`):** Counterexamples 8A–8C (`0.5 <= pareto_k < 0.7` acceptance, single-chain IMH bulk trapping, and single-mode marginalization) are cited and analyzed in `08-polished-blackbox-inla/manuscript/main.typ`.
   - **Paper 10 (`CE-HMC`):** Counterexamples 10A–10C (safety-cap censoring bias, Glynn-Rhee straggler leverage, and tight single-basin initialization) are cited and analyzed in `10-coalescence-unbiased-hmc/manuscript/main.typ`.
2. **Scope of single-basin methods:**
   - Papers 7, 8, and 10 target unimodal or locally connected posteriors. Separated basins (`ce_0`, `ce_1`, `ce_6`, `ce_7`, `suiteB_pcgf_bimodal_d4`) require explicit multi-basin discovery or tempering (as in Paper 1's multi-chart proposal, Paper 3's tempered SMC baseline, or the `L1` multi-basin discovery stage in Paper 16), paired with replicate-dispersion and overdispersed multi-chain diagnostics so local methods flag out-of-regime targets rather than reporting clean convergence.
