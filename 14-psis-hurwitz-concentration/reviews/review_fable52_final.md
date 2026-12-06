# Paper 14 — Adversarial referee report (Fable 5.2, final)

**Manuscript:** `manuscript/main.typ` (working tree of 2026-12-06 23:33, 480 lines)
**Standard applied:** JMLR / NeurIPS / JRSS-B

| Verdict | Major | Minor |
|---|---:|---:|
| **Major Revision** | 4 | 18 |

The mathematics is in better shape than the framing. I re-derived every theorem and found no false statement. The four major issues are about what the paper claims on top of the mathematics: the empirical case for `HZ-PSIS` is reported selectively, "sharp concentration" is not shown, the diagnostic result is a comparison against the paper's own discarded heuristic, and several listed contributions restate known results. All four can be fixed by rewriting and by reporting data that is already archived. No new experiments are strictly required.

## How I checked

- Re-derived by hand: Theorem 1 (all parts), Proposition 1, Theorem 2 (all parts, including the Fisher contraction and the Fréchet clipping argument), Proposition 2, Theorem 3 (pole expansion, frontier inversion, Chernoff and Bernstein steps, sandwich), Theorem 4 (projection integral, Student-t coefficient, Gaussian expansion).
- Recomputed with `mpmath` and Monte Carlo, independent of the paper's evaluators: the Euler-Maclaurin expansion, `δ*(k)` and `δ_M*(k)`, the pole expansion, `F_cap(k)` and `Var Φ_k(Y)`, exact against asymptotic oracle variance up to `S = 10^8`, the Chebyshev error, and the tail-weight example at line 319.
- Recomputed every number I could find in Sections 7.1 to 7.4 from `results/*.csv`.
- Ran the unit tests (17 passed) and compiled `main.typ` to a scratch PDF (compiles).
- Ran a new stress test of the concentration bound: `S ∈ {50, 200, 1000}`, `k ∈ {0.3, 0.5, 0.7, 0.9}`, 200,000 replicates, thresholds at 0.5 to 4 standard deviations.

Not checked: the numbered equations cited from Drees, Ferreira and de Haan (2004), and the section number cited from Vehtari et al. (2024). I had no access to either paper.

---

## Major Issues

### M1. The evidence for `HZ-PSIS` is reported selectively, and the abstract and Discussion do not match the archive

The abstract (line 12) says the experiments "isolate how uncapping and Hurwitz debiasing jointly improve RMSE". The Discussion (lines 465 to 467) concedes only a "slight" loss at `k = 0.50, S = 50,000` (4.4% and 5.8%). The archived results show a broader and larger penalty.

**(a) `S = 50,000` is the most favourable sample size for the light-tail penalty.** In `exp3_hz_psis_benchmark.csv`, `HZ-PSIS (Offset)` has higher scalar-`Z` RMSE than standard PSIS in 36 of the 39 cells with `k ≤ 0.6`. The penalty peaks at the sample sizes practitioners use:

| Family | k | S | PSIS / HZ RMSE | HZ RMSE increase |
|---|---:|---:|---:|---:|
| Student-t | 0.30 | 500 | 0.842 | +19% |
| Student-t | 0.50 | 2,000 | 0.844 | +18% |
| Gaussian | 0.50 | 10,000 | 0.870 | +15% |
| Pareto | 0.60 | 10,000 | 0.892 | +12% |
| Pareto | 0.60 | 100,000 | 0.909 | +10% |
| Pareto | 0.70 | 100,000 | 0.986 | +1% |

`HZ-PSIS (Analytic)` is worse still: +27% on Student-t at `k = 0.50, S = 2,000`. The `k = 0.60` rows are archived but absent from Table 4 and from the text. These are the cells where PSIS is considered reliable (`k < 0.7`), so this is the regime most users are in.

**(b) Table 2 hides the same effect.** `exp1_m_cancellation.csv` contains fitted columns `emp_psis_rmse` and `emp_hz_rmse` that the table omits. At `k = 0.60, S = 10,000` fitted `HZ-PSIS` is worse than PSIS at `M = 300` (0.0760 against 0.0696) and at `M = 1,000` (0.0724 against 0.0654). The caption instead advertises a "20.0x" reduction, which holds only for the oracle with known `k`. The fitted gain in that same cell (`k = 0.90, M = 2,000`) is 1.44x.

**(c) The simulated Bayesian benchmarks all go the wrong way at `S = 10,000`.** The abstract cites "two simulated Bayesian polishing benchmarks" as support. In `exp4_real_bayesian.csv`:

| Benchmark | PSIS RMSE | HZ Offset RMSE | Paired difference (combined SE) | HZ Analytic RMSE |
|---|---:|---:|---:|---:|
| LogReg Diag-Hess | 0.0238 | 0.0273 | +0.00348 (0.00161), significant | 0.0309 (+30%) |
| LogReg 0.85² Laplace | 0.0179 | 0.0193 | +0.00140 (0.00106) | 0.0200 |
| Radon t4 | 0.0109 | 0.0119 | +0.00097 (0.00066) | 0.0120 |

Line 448 leads with the bias shift and never says in plain words that `HZ-PSIS` has significantly higher RMSE on Diag-Hess. The Discussion mentions only Radon, the one case where the difference is not significant, and omits logistic regression.

**(d) The frontier gain reverses at the stricter tolerance.** Line 379 reports only `ε = 0.10`. At `ε = 0.05` the `HZ-PSIS` crossing is below the capped-PSIS crossing for `S ≤ 2,000` (differences −0.0138, −0.0267, −0.0046 at `S = 100, 500, 2,000` in `exp2_phase_boundary.csv`). Also, the "within 0.0016" theory-to-simulation agreement holds for `ε = 0.10` only. At `ε = 0.05, S = 100` the gap is 0.0136.

**(e) The self-normalised `tanh` target loses in every cell.** `HZ-PSIS (Offset)` is worse than PSIS at all 28 `(k, S)` cells (ratios 0.71 to 0.99). The text discloses the `k = 0.80` case, but the abstract does not mention this failure mode at all.

**Required.** State in the abstract and Discussion that `HZ-PSIS` raises RMSE for `k ≲ 0.6` (by 10% to 19% at `S ≤ 10,000`), for sign-changing self-normalised integrands, and on all three polishing benchmarks at `S = 10,000`. Add the `k = 0.60` rows to Table 4, the fitted columns to Table 2, and a PSIS/HZ ratio table over all `S`. Either make the method conditional on `k̂` and evaluate that rule (the Discussion already admits this has not been done), or restrict the recommendation to `k̂ ≳ 0.75`.

### M2. "Sharp finite-sample concentration" is claimed in the title and not shown

Theorem 3, Part 2 is correct. I found no violation in the archive or in 40 new test points. The problem is the gap between that result and what the title, abstract and Conclusion say about it.

1. **Nothing establishes sharpness.** There is no matching lower bound. The constant `c` in `2 exp(−c t² / V_oracle)` is not given. Where the empirical frequency is nonzero, the archived bound exceeds it by 5x to 220x (medians 11x to 39x by `k`). In my stress test the bound is 8.5x to 20x too large at 2 standard deviations (0.29 to 0.51 against about 0.03) and 21x to 230x too large at 4 standard deviations. A bound of 0.3 to 0.5 at 2 SD is close to uninformative.
2. **"0/120 violations" is weak evidence.** In `exp2_tail_concentration.csv`, 76 of the 120 points have an empirical frequency of exactly zero, so they cannot violate any positive bound. Four more have a bound equal to 1. At most 40 points test anything. The abstract, the Figure 2 caption, line 391 and the Conclusion all cite 0/120 without this qualification.
3. **The result is one-sided and centred on `g(u_0)`.** "Concentration" (abstract, line 39, Conclusion) suggests two-sided control around the target. The theorem bounds the upper tail around a deterministic centre that sits below `Z` by the full Hurwitz bias (about 23% of `Z` at `k = 0.85, S = 2,000`). The lower tail is not bounded. It is not negligible: I measured `P(Ẑ − g(u_0) < −2 SD)` between 0.003 and 0.02.
4. **The comparison with raw IS in Figure 2b is not like for like.** Raw IS is centred on `Z`. Oracle PSIS is centred on its own conditional mean. The figure shows that PSIS has a lighter upper tail around a biased centre, which follows from the construction.
5. The condition "whenever `p* < p_1`" (line 225) is always true because `u* > u_0` gives `p* < p_0 < p_1`. Remove it.

**Required.** Drop "Sharp" from the title, or prove a lower bound of matching order. Say "upper-tail bound around `g(u_0)`" wherever "concentration" now appears. Add the lower-tail bound: the same Chernoff and Bernstein steps apply. Report the bound-to-frequency ratio, and replace "0/120" with the count of informative points.

### M3. The diagnostic result compares the Fisher buffer against the paper's own discarded heuristic, and the buffer is a re-thresholding of `k̂`

For a fixed `S`, `k̂_Fisher(z) = k̂_std + z (1 + max(k̂_std, 0)) / √M` is a continuous, strictly increasing function of `k̂_std`. So `k̂_Fisher(z) ≥ 0.7` is the same event as `k̂_std ≥ (0.7 − z/√M) / (1 + z/√M)`. Sweeping `z` therefore traces exactly the ROC curve of the standard `k̂` with a moving cutoff. The "matched-false-alarm comparison" of Experiment 4A is a comparison of plain `k̂_std` against the composite GMR and inner-tail heuristic, and its finding is that the paper's proposed second-order diagnostic does not beat `k̂_std`.

The manuscript never says this. The abstract states that the buffer "lowers false-safe rates on Pareto and Gaussian ratios" and does not name the comparator. A reader will take the comparator to be standard `k̂` at 0.7, against which the buffer lowers false-safe rates only by raising false alarms. Contribution 4, Algorithm 2's heading, the Discussion and the Conclusion all present the buffer as a recommendation.

**Required.** State the equivalence. Name the comparator in the abstract. Reframe the section as a negative result for the composite diagnostic. If a recommendation is still wanted, it is a lower cutoff for `k̂`, and it needs a stated target false-alarm rate and an evaluation across `S`, because the cutoff depends on `M`.

### M4. Several listed contributions restate known results or repair a problem that standard implementations do not have

1. **Scale equivariance (abstract, contribution 4, lines 311 and 477).** The paper says practical Zhang-Stephens implementations break scale equivariance through an absolute tolerance on `|θ̂|`. The reference estimator builds its grid as `1/x_max + (1 − √(m/(j − 1/2))) / (3 x_q)`, which is equivariant by construction. I confirmed this in the ArviZ-derived implementation installed in this workspace (`blackjax/diagnostics.py`, `_gpdfit`). I found no absolute test on `θ̂` there. The only such test I found is `abs(theta) > 1e-12` in this paper's own code. Either show a reproducible failure in `loo` or ArviZ, or remove the claim. "Scale-equivariant `HZ-PSIS`" should not be a headline property.
2. **Theorem 4, Part 1.** The bias factor is the known GPD-MLE bias `(γ + 1) / ((1 − ρ′)(1 + γ − ρ′))` of Drees, Ferreira and de Haan (2004) and de Haan and Ferreira (2006, Theorem 3.4.2), with `ρ′ = −ρ` and the second-order function rescaled by `−(k − ρ)/k` for Hall's parametrisation. I confirmed the algebra. That makes it a corollary. "We derive the exact signed Hall GPD-MLE bias factor" (line 40) should become "we specialise".
3. **Proposition 2.** The exponent `S^(2ρ/(1 + 2ρ))` is Hall's (1982) optimal order for tail-index estimation. The proposition assumes both the bias order and the variance order and then equates them. Cite the classical result and present this as a remark. The observation that `ρ = 1/2` reproduces the `√S` exponent of the `3√S` rule has no explanatory content, since no reason is given why `ρ = 1/2` would be typical.
4. **Related Work, line 46.** The last sentence lists what Vehtari et al. did not derive. It reads as positioning by enumeration. State what they proved and let the contribution list speak.

---

## Minor Issues

**Mathematics**

1. **Clipping variance law, lines 150 to 165 and 363.** The law is correct, but the experiment does not verify it. `ora_cap_var / th_cap_var_lead` at `S = 200,000` is 9.2, 3.2, 1.5, 1.4 and 1.3 for `k = 0.60, 0.70, 0.80, 0.85, 0.90`. At `k = 0.60` the measured variance is nine times the leading term, and by the theorem's own constants the leading term dominates only for `M` far above `10^8`. The text reports only that the clipped bias share "stays below" `F_cap(k)`, which the theorem does not imply at finite `S`. At `k = 0.70` the clipped share exceeds the uncapped share at every `S` (0.844 against 0.834 at `S = 200,000`), the reverse of the asymptotic ordering. Report the ratio and state the `M^(1−2k)` correction.
2. **Equation `oracle-var-asym`, line 135.** Convergence is very slow near `k = 1`. Exact over asymptotic variance at `k = 0.90` is 0.32, 0.45 and 0.55 at `S = 10^4, 10^6, 10^8`. The cause is `1 + k Q_M = (1 − k)^(−1) + k ζ(k, 1/2) M^(k−1) + …`. State the relative correction `O(M^(−(1−k)))` beside the display.
3. **Proof of Theorem 2, Part 1, line 173.** `Var(g(u))` is obtained by a delta-method step and `E[v(u)]` is replaced by `v(u_0)`, with no remainder control. Both steps need moment bounds for `P^(−k)` and `log P` under the Beta law. They hold and are routine. Write them, because the `k = 1/2` claim depends on an `o(1)` remainder after the −4 and +4 cancel. My numerical check supports the claim: exact over `log(S/M)/S` is 0.984, 0.996 and 0.999.
4. **Theorem 3, Part 1, lines 216 to 219.** `k*(S; ε)` is defined as "the solution" of the relative-bias equation. Existence and uniqueness are assumed, since monotonicity in `k` of the exact relative bias is not shown. "Satisfies uniformly as `S → ∞`" does not say uniform in what. State the range of `ε` and `c_M`.
5. **Proposition 1, Part 2, line 113.** The factor `(1 + O(M^(−1)))` is not uniform as `k → 0`, because `δ*(k) − 1/2 → 0`. State that `k` is fixed.
6. **Equation `gauss-keff`, lines 278 to 282.** The expansion is correct as `L → ∞`. It is then used to explain behaviour at `L ≈ 1.0` to `1.6`, the experimental thresholds. There the formula gives 0.567 against an exact local slope of 0.628 (`k = 0.70, S = 10,000`) and 0.514 against 0.776 (`k = 0.90`). The neglected negative wing carries 23% to 43% of the tail mass for `k ≥ 0.70`, because `b = μ_p (1 − k)` is small. The sign of the effect survives. Label the explanation heuristic and mention the two-wing mixture.
7. **Line 319, "`O(10^(−4) S^(k−1))` residual".** The residual coefficient `ζ(k, δ_Cheb(k))` is `7.9 × 10^(−4)` at `k = 0.70`, `4.9 × 10^(−3)` at `k = 0.90` and `1.5 × 10^(−2)` at `k = 0.96`, because `∂_δ ζ(k, δ)` grows like `δ^(−k−1)`. State it as a relative residual (below `10^(−3)` of the midpoint bias).
8. **Equation `v-plug`, lines 145 to 149 and 363.** It is derived for the integrated mean `u + σ̂/(1 − k̂)`, not for the midpoint sum that PSIS uses, and it overshoots the measured variance by 4x to 26x at `k ≥ 0.80`. The text discloses the ratio. Say also at the theorem that the formula describes the `GPD Mean` baseline, and that for midpoint PSIS it holds only once `M^(1−k) ≫ log M`.

**Empirical fidelity and methodology**

9. **No Monte Carlo uncertainty in Table 4 or the frontier table.** The CSV carries paired SEs that the manuscript does not use. Two of the three `k = 0.70` ratios quoted at line 416 are within noise: Gaussian 1.028 (paired difference −0.00065 ± 0.00086) and Student-t 0.974 (+0.00013 ± 0.00016). The headline Pareto `k = 0.80` gain is 1.53x at `S = 50,000` (`R = 400`) and 1.47x at `S = 100,000` (`R = 250`). Frontier shifts are quoted to four decimals from 250 to 600 replicates with no SE.
10. **Best-variant reporting.** Line 412 quotes `Offset` where it wins (`k = 0.80`) and `Analytic` where it wins (`k = 0.85, 0.90` at `S = 100,000`). At `S = 100,000, k = 0.80` `Analytic` gives 1.12x against 1.47x for `Offset`. Report both for every cell or choose a default.
11. **Baselines.** Truncated IS (Ionides 2008) is cited and not benchmarked. Moment matching (Paananen et al. 2021), the standard remedy when `k̂ > 0.7`, appears only in the limitations. `c_reg = 1.5` and `k_eval ≤ 0.96` have no sensitivity analysis and were set on the same families used for evaluation.
12. **Eight Schools.** (i) On the standard data `HZ-PSIS` improves no single school significantly. Schools 3, 4, 5 and 8 are worse by 1.9 to 2.6 paired SEs. The 1.34x gain in Total LOO comes from eight same-sign PSIS biases adding up. Say so. (ii) The 1.53x and 1.77x gains are in a stress case with `E[k̂] > 1`, where the PSIS workflow tells the user to stop, and where Algorithm 1 falls back to capped PSIS whenever `k̂ ≥ 1`. With a mean `k̂` of 1.012 on School 1 that must be frequent. Report how often. (iii) Draws are i.i.d. from a grid posterior, not MCMC. State that `r_eff = 1`.
13. **Replicate counts.** `R = 150` for the polishing benchmarks at `S = 10,000` is not stated in the text or in Table 5.
14. **Table 5.** The column `HZ-PSIS (SE)` holds a paired RMSE difference with its SE. Rename it.
15. **Line 400, "`S ∈ [500, 100000]`" across three families.** `S = 100,000` was run for Pareto only.
16. **Tail length.** The paper uses `floor` in `M = min(⌊S/5⌋, ⌊3√S⌋)`. To my recollection `loo` uses a ceiling. The difference is one draw and does not affect conclusions, but line 441 says "matching Stan's `loo` package verbatim". Check and qualify.
17. **Provenance.** `main.pdf` (16:41) is older than `main.typ` (23:33, 34 insertions and 30 deletions uncommitted). `exp1_hurwitz_scaling.csv` (06:06) is from a later partial run than the other CSVs (05:00 to 05:44). Rebuild the PDF and record one run identifier for all results.

**Prose and remaining LLM tells**

18. The text is correct but hard to read, and several patterns mark it as machine-drafted:
    - **Intensifiers.** "exact" or "exactly" appears 120 times, "identically" 20, "strictly" 18, "directly" 13. Most can go. "The factors `M^1 · M^(−k) · M^(k−1) = 1` cancel identically" (line 85) describes ordinary cancellation. "Exact" is applied to asymptotic statements ("exact leading oracle bias frontier", "exact polynomial extreme-tail bound").
    - **Abstract.** Roughly 400 rendered words in one paragraph, with a final sentence of more than 100 words and three nested parentheses. Cut to 200 words and move the crossing details to Section 7.
    - **Title and subtitle.** Two stacked triads. "Sharp" is unsupported (M2). "Phase Transitions" names a change of rate at `k = 1/2`, and nothing is shown about a transition.
    - **Inflated verbs.** "independently certifying" for unit tests (line 350), "certify exponential … concentration" (line 477), "verbatim", "vastly exceeds".
    - **Repeated stock phrase.** "preferable on simplicity and parsimony" appears four times.
    - **Sentence 350.** One sentence of about 150 words lists the unit tests. Move it to an appendix table.
    - **Parenthesis load.** Many sentences carry three or more parentheticals (lines 233, 274, 319, 379, 412, 432). Split them.
    - **"Note that"** opens ten sentences. Delete the phrase.
    - **Typography as emphasis.** Bold italics inside running results ("*0 empirical point-estimate violations out of 120*", "*hurts*", "*both*") and backticks around nearly every number.
    - **Section openers that announce.** Lines 125, 208 and 463 preview what follows instead of stating it.
    - **Line 256.** "Theorems 1 through 3 partition the `(k, S)` plane" overstates: regime II is an oracle statement and regime III is a bias threshold, not a proven risk regime.

---

## Verified Strengths

1. **Theorem 1 and Proposition 1 are correct.** I re-derived the bias identity, the Beta law and gamma ratio, the Euler-Maclaurin coefficients (including `+k/24` at the midpoint), the `M`-cancellation, and the properties of `δ*(k)` and `δ_M*(k)`. Numerically, the expansion error scales as `M^(−3)`, `δ*` matches `mpmath` root finding to 8 digits, and `(δ_M* − δ*) M^k` is constant in `M`.
2. **Theorem 2 is correct.** The total-variance decomposition, all three asymptotic constants, the −4/+4 cancellation at `k = 1/2`, the closed-form check `2.589125`, the Fisher contraction and the Fréchet clipping limit all hold. My Monte Carlo gives `F_cap = 0.903, 0.945, 0.976, 0.987, 0.994` and `Var Φ = 0.216, 0.284, 0.363, 0.407, 0.453`, matching line 184.
3. **Theorem 3 is a valid bound.** The pole expansion, the frontier inversion, the exact binomial event, the monotonicity of the truncated variance (Popoviciu argument) and the sandwich are sound. There are no violations in the archive and none in my 40 additional points.
4. **Theorem 4's algebra is right.** The projection integral evaluates to the stated factor. The Student-t coefficient `(n − m)[m + 2(n + 1)/(n + 2)]/2` and `ρ = 2/n` are correct. The `k M/(M + 1)` expectation in Algorithm 2's caveat is correct.
5. **Reported numbers reproduce.** Tables 1 to 5 and every in-text figure I recomputed match the CSVs: bias and variance ratio ranges, all log-log slopes, squared-bias shares, the `V_plug` ratios, the frontier differences, the Wilson counts (18, 12, 18, 17), the tail-quantile ratios, the Experiment 3 percentages and ratios, the ROC summary with bootstrap SEs, and the Eight Schools and polishing figures. I found no transcription error.
6. **The oracle laws are well supported empirically.** Bias ratios of 0.981 to 1.018 for `k ≥ 0.70` and variance ratios of 0.917 to 1.058 across five decades of `S` are convincing.
7. **Honest scoping in several places.** The paper separates oracle from fitted estimators, states that Theorem 4 does not cover the Student-t experiments, discloses that `V_plug` fails at finite `M`, propagates reference-sample uncertainty into paired differences, and reports the `tanh` failure. The ablation `PSIS_Uncapped_Cap096` is a well-chosen control.
8. **Code quality.** Tests pass (17 of 17), the manuscript compiles, and the PSIS baseline follows the same Zhang-Stephens grid, profile weights, prior shrinkage and capping rule as the installed ArviZ-derived implementation (compared by reading both).
