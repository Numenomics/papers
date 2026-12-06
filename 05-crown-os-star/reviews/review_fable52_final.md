# Review of Paper 05: *CROWN-Accelerated Piecewise-Tilted OS\* Exact Sampling*

**Reviewer:** Claude Fable 5.2, adversarial top-venue pass (JMLR / NeurIPS / JRSS-B standard)
**Date:** 2026-12-06
**Manuscript:** `manuscript/main.typ` (working-tree version, 456 lines; line numbers below refer to it)
**Audited:** all nine `results/*.csv|json` files, all nine `results/tables/*.typ`, `code/python/*.py`, prior reviews in `reviews/`

## Verdict: Major Revision

The real-arithmetic theory is correct, the tables match the archived data, and the samplers and enclosures survive every independent check I ran. The paper is still not ready, for four reasons:

1. One headline claim is wrong. The verifier does not run at "0.9x to 5.0x the speed" of the `float64` pass. The figure comes from timing JAX compilation.
2. The method the paper is named after has no isolated ablation, and at the 16D headline configuration it changes nothing.
3. The `d = 100` and `d = 502` headlines rest on problems that are prior-dominated or structurally two- to six-dimensional, and the obvious baselines for such problems are missing.
4. Theorem 4 is a claim about a 2,929-line NumPy program, supported by a three-sentence proof and a host-dependent `libm` assumption. "Machine-certified" promises more than that.

None of this needs new theory. It needs corrected claims, honest ablations, harder benchmarks and a restated Theorem 4.

## What I ran

All checks used the project interpreter (`harlequin/.venv`, NumPy 2.5.5, JAX 0.12.1, CPU, AVX2 only). Scripts are in the session scratchpad and were not added to the repository.

| Check | Result |
|---|---|
| Recomputed every table cell and prose number in Sections 4.1 to 4.9 from the CSVs | All match at display precision. Totals 249 / 890,880 / 121,422 and 1,374,208 are correct. |
| `test_all_regressions.py` | Exit 0, prints "ALL 35 … PASSED". |
| Rebuilt four partitions with the shipped code (4D, 8D, 16D logistic, 6D correlated logistic) | Enclosure endpoints reproduce the archived values to all 17 digits. |
| Nested quadrature reference for the sparse-hub models (2D outer trapezoid, 1D inner trapezoid, two grid sizes agreeing to 1e-6) | `d = 52` logistic −140.5887, `d = 52` Student-t −216.0615, `d = 502` logistic −1350.0439, `d = 502` Student-t −2029.4386. Each lies inside its certified enclosure. |
| Sparse-hub sampler at `d = 52` with 65,536 proposals, accepted draws compared with quadrature posterior moments | Logistic: mean z-scores −0.67, −0.53; SD ratios 1.004, 1.002; plug-in log Z −140.593 ± 0.004. Student-t: z-scores −0.29, −1.10; plug-in −216.089 ± 0.014. No sign of bias. |
| Prior importance sampling reference (5 × 2,000,000 or 5 × 400,000 draws) for the logistic, GP and Student-t targets | Every reference value lies inside its enclosure and agrees with the archived plug-in estimate. Details under Major Issue 3. |
| Cold versus warm timing of the `float64` evidence pass against the verifier | See Major Issue 1. |
| α-optimisation on versus off, all else equal | See Major Issue 2. |

## Major Issues

### 1. The verifier speed claim is a compilation artifact (lines 12, 40, 375, 451; Table 5 column `vs. fp64`)

`run_scaleup_bench.py:108-114` times the first call to `compute_certified_evidence_bounds`, which includes XLA compilation, against the NumPy verifier. I repeated both calls three times on partitions built by the shipped code:

| Target | `float64` evidence pass, calls 1 / 2 / 3 (s) | Verifier, calls 1 / 2 / 3 (s) |
|---|---|---|
| Logistic 4D, K = 128 | 1.456 / 0.008 / 0.007 | 1.04 / 0.97 / 0.96 |
| Logistic 16D, K = 128 | 1.283 / 0.015 / 0.013 | 1.14 / 1.16 / 1.14 |

Once compiled, the `float64` pass takes 7 to 15 ms. The verifier takes about one second every time, so it is roughly 75 to 140 times slower. The statement "the verifier runs at 0.9x to 5.0x the speed of the JAX `float64` evidence pass" appears in the abstract, contribution 4, Section 4.6 and the conclusion, and it is false as a statement about the two algorithms.

**Action.** Report cold and warm times separately. Remove the speed-ratio claim from the abstract, contribution 4 and the conclusion. The honest summary is that certification costs about 1 to 4 s per partition, or 5% to 31% of build time.

A related overstatement sits in the same sentences. "Strictly tighter enclosures" means ΔW between −1.1e-10 and −5.9e-10 nats on enclosures that are 0.05 to 121 nats wide. That is the removed `1e-12` pad and nothing else. State the magnitude wherever the claim is made, or drop it.

### 2. α-CROWN, the named method, has no isolated ablation and is a no-op at the headline configuration (lines 12, 39, 287, 301; Tables 1 and 3)

The method called "α-CROWN-OS\*" bundles four things: rotation `Q`, affine fusion, variance-weighted splitting and α tangent optimisation. Section 4.4 separates `Q` from the rest. Nothing separates α from the split rule.

Two pieces of evidence show this matters.

First, the archived data already contain the answer for 16D. The Table 5 row "LogReg (16D, Q, K=512)" is built with `alpha_top_m=0` (`run_scaleup_bench.py:95-106`). Its `float64` enclosure is [−75.02304801475532, −15.135201081158394]. The Table 1 row "16D (K=512) alpha-CROWN-OS\*" is built with `alpha_top_m=24` and has exactly the same endpoints, digit for digit.

Second, I rebuilt partitions with rotation and variance splitting held fixed and α switched on and off:

| Target (K = 128, rotated, variance split) | α off: [log L, log U], width | α on: [log L, log U], width |
|---|---|---|
| Logistic 4D | [−17.6554, −16.0815], 1.574 | [−17.7572, −16.1009], 1.656 |
| Logistic 8D | [−38.1821, −15.6233], 22.559 | [−36.8942, −15.8131], 21.081 |
| Logistic 16D | [−92.4397, −15.0213], 77.418 | identical to all 17 digits |
| Correlated logistic 6D | [−29.4001, −18.1933], 11.207 | [−27.9999, −18.2052], 9.795 |

The "α on" column reproduces the archived Table 1 and Table 3 values exactly. So α does nothing at 16D, widens the 4D enclosure by 5% (the upper bound gains 0.02 nats and the lower bound loses 0.10), and narrows the 8D and 6D enclosures by 7% and 13%. The abstract sentence "full-d α-CROWN-OS\* reaches 12.83% acceptance at d = 16 (K = 512)" credits a component that contributed nothing to that number. Contribution 3 and Theorem 2 are built around that component.

**Action.** Add a factorial ablation (`Q` × split rule × α, plus lower-bound α where used) for every row of Tables 1 and 2. Name the methods by what they contain. Explain why α is inert at 16D. If the gains come from `Q` and the split rule, say so in the abstract and the contribution list.

### 3. The dimension headlines rest on prior-dominated or structurally low-dimensional problems, and the baselines that expose this are missing (lines 12, 41, 43, 386-400, 415-437)

**Logistic regression at `d = 16` to `100`.** `N = 24` is fixed and the design is scaled by `1/√d` (`run_scaleup_bench.py:245-271`), so the trace of `X Xᵀ` stays near 24 at every `d`. The likelihood depends on at most 24 directions, each weakly. Every one of these targets has log Z within about two nats of `24·log(1/2) = −16.64`, the value for a likelihood that carries no information. Plain importance sampling from the prior confirms it:

| Target | Prior-IS log Z (± SD over 5 replicates) | Prior-IS ESS / n | Paper's enclosure, width |
|---|---|---|---|
| Logistic 12D (Table 1) | −16.145 ± 0.005 | 3.2% | [−68.86, −13.76], 55.1 |
| Logistic 16D isotropic | −17.180 ± 0.004 | 10.3% | [−75.03, −15.13], 59.9 |
| Logistic 100D isotropic | −16.805 ± 0.010 | 3.2% | [−17.960, −15.067], 2.89 |
| Logistic 100D AR(1) | −16.824 ± 0.003 | 6.9% | [−18.829, −15.841], 2.99 |
| Logistic 100D low-rank | −16.902 ± 0.003 | 12.3% | 55.15 |
| Logistic 100D factor + noise | −14.600 ± 0.004 | 1.8% | 47.36 |
| RBF-GP 100D, N = 24 | −14.209 ± 0.001 | 17.0% | [−15.398, −14.138], 1.26 |
| RBF-GP 100D, N = 100 | −68.986 ± 0.004 | 7.3% | [−71.240, −68.771], 2.47 |
| Student-t 100D low-rank | −10.022 ± 0.004 | 22.0% | 5.53 |
| Student-t 100D factor + noise | −11.925 ± 0.009 | 4.3% | 6.89 |

A one-line estimator gets log Z to about 0.005 nats in under a second on problems where the paper reports 1.3 to 60 nats of enclosure width. Prior importance sampling gives neither exact draws nor a certificate, so it does not replace the method. It does show that these benchmarks say nothing about scaling with dimension. Line 287 concedes the point for Table 1 in one sentence. The 100D section does not concede it at all.

**"100D dense GP classification."** The RBF kernel with lengthscale 0.35 on [0, 1] puts 99.58% of prior variance in four eigen-directions and 99.76% in six. The target is four- to six-dimensional with 94 nearly inert coordinates. Line 400 says `r = 4` "captures almost all likelihood curvature", which is the same fact presented as a result.

**"`d = 502` hierarchical" models.** The model is a random-intercept GLM with two global coefficients, one scalar intercept per group and a known random-effect variance (`sparse_hub_crown.py:1254-1257`, `sigma_m = 0.5` fixed). There is no hyperparameter in the hub, so there is no funnel. The integral is a 2D integral of a product of 500 1D integrals. My uncertified nested quadrature gives log Z = −1350.0439 at `d = 502`, stable to 1e-6 across grids, against a certified width of 3.52 nats that takes 232 s. A certified version of the same nested quadrature (interval or Taylor-model arithmetic) is the natural baseline and would very likely be far tighter. NUTS at `d = 502` is another missing baseline.

**Action.**
- Add concentrated regimes: `N = 10d` or larger with an unscaled design, GP lengthscale sweeps down to where the effective rank exceeds `r`, hub dimension `d_g > 2`, block dimension `d_loc > 1`, and an unknown variance component in the hub.
- Report an effective dimension for every target, for example the prior-IS ESS fraction or the number of Hessian eigenvalues above one.
- Add baselines: prior importance sampling, nested or bridge sampling for evidence, NUTS at 100D and 502D, and nested quadrature for the hub model.
- State in the abstract that the 100D and 502D results hold for a rank-limited likelihood and a two-dimensional hub.

### 4. Theorem 4 and the "machine-certified" label promise more than is shown (lines 208-225, 250-260, 366-382, 447)

Theorems 1 to 3 are statements about mathematical objects. Theorem 4 is a statement about `certified_ieee754.py`. Four gaps follow.

**(a) The proof is an assertion.** It says every operation "is enclosed outward". Nothing is proved about the pieces that carry the risk: the Kummer series remainder at K = 36, the bracketing property and the regime boundaries of the three continued fractions, the Taylor truncation constant 7.3e-19, the double-double peak sum and its fallback at 1e140, the floating-point evaluation of the Higham bound itself, and the closed-form `tanh` critical point. Each needs a stated lemma with a proof or a reference.

**(b) The `libm` hypothesis is host-dependent and described inconsistently.** Line 213 says the verifier evaluates `exp`, `log`, `log1p` and `tanh` "strictly through NumPy's glibc `libm`/`libmvec` kernels". The code computes `tanh` with `math.tanh` through `np.frompyfunc` (`certified_ieee754.py:192-205`), as line 447 says. As far as I know NumPy does not call glibc `libmvec`. Which kernel `np.exp`, `np.log` and `np.log1p` use depends on NumPy's own CPU dispatch: scalar `libm` on this AVX2 machine, NumPy's bundled SIMD kernels on AVX-512 machines. The 4-ULP margin is therefore an assumption about an unidentified kernel, and the verifier does not check at run time which one it got. Record the dispatch and glibc version in the certificate, and test the margin against a multiprecision oracle on the host that produced the tables.

**(c) Several certificate inputs are not certified.** The `blr` ceiling is computed in round-to-nearest `float64` on 10,000 subintervals with a `1e-10` pad (lines 353, 368), which contradicts "zero heuristic padding" for that row. The QR reduction, the rotation `Q` and the GP Cholesky factor are taken as exact. Lines 260 and 368 disclose this. The abstract and conclusion do not: they state enclosures for "`posteriordb` `blr`" and "GP classification" without qualification.

**(d) The evidence for correctness is testing.** The wave-3 review found two defects in the certified sparse-hub evaluator the day before this draft: an inward bound when local priors differ, and an invalid interval operation in the Student-t secant. Both are fixed and regression-tested. They show that the verifier is validated by tests and counterexamples, which is a weaker thing than "machine-certified" suggests to a reader from the verification community.

Also note that the Table 5 partitions are built with `alpha_top_m=0`, so no α-optimised partition from Tables 1 or 2 has been certified. The certified GMM and Student-t widths (5.80 and 22.90 nats) are wider than the `float64` α rows in Table 2 (4.6 and 14.2 nats).

**Action.** Restate Theorem 4 as a conditional result with numbered assumptions and an appendix of per-primitive lemmas. Rename "machine-certified" to something like "outward-rounded binary64 enclosure". Better still, cross-check the archived partitions against an independent interval library (Arb or MPFI) and report the comparison.

### 5. The sparse-hub claims "lossless" and "remains O(1)" are not supported (lines 12, 43, 419-437, 443)

**"Lossless."** The construction replaces each local slope by a shared slope and adds the box maximum of the residual to the intercept. That is a relaxation. It loses tightness in proportion to slope spread times box radius, summed over `M` blocks. It is sound, and it introduces no cross-block approximation, which may be what was meant. "Lossless" appears in the abstract, contribution 7, the figure caption and the discussion, and it is the wrong word.

**"Remains O(1)" (line 435).** The claim is that the summed curvature error stays bounded because the posterior contracts as `M^(-1/2)`. No argument is given, and the table contradicts it. From `M = 50` to `M = 500`, logistic acceptance falls from 50.7% to 18.4% and width grows from 1.51 to 3.52 nats, while the budget grows from 128/32 to 256/48 cells. Student-t acceptance falls from 8.1% to 0.12% (5 draws in 4,096) and width grows from 5.33 to 13.39 nats. At a fixed budget the decline would be steeper.

**"Exact i.i.d. hierarchical sampling up to d = 502" (contribution 7).** Section 4.9 correctly says "empirical `float64` acceptance" and line 421 correctly notes the rounding residual in the proposal-density correction (`np.maximum(0.0, …)` at `sparse_hub_crown.py:1157`). Contribution 7 and the module docstring still say "exact". Five accepted draws at `d = 502` Student-t do not demonstrate a sampler.

**Action.** Replace "lossless" with "sound" or "decoupled". Either prove a bound on the summed residual as a function of `M`, box radius and `K_g`, or delete the O(1) sentence and report scaling at a fixed budget. Make contribution 7 match Section 4.9.

### 6. Baselines and statistical protocol (lines 347-362; Table 4; all tables)

**The SMC baseline is miscalibrated.** With the prior-IS references above, the SMC estimates are off by 1.29 nats in 12D (−14.86 against −16.145 ± 0.005) and by 0.17 nats in 4D (−16.63 against −16.457 ± 0.001). On QR `blr` the SMC estimate lies 0.47 nats above the upper enclosure endpoint. The cause is the configuration: 512 particles, five random-walk steps with a fixed step, and a `N(0, 2.5² I)` base instead of the prior (`run_sota_posteriordb.py:78-121`). Line 360 reports the 12D gap as a neutral 1.36-nat difference from the plug-in estimate. With a reference value it is plainly SMC error, and the OS\* plug-in (−16.216, SE 0.05) is the one that is right. A tuned SMC would be a fair baseline. This one is a strawman, even if unintended.

**No reference log Z except on the GMM.** The paper never shows that an enclosure contains the truth on a non-trivial target other than the 4D GMM. The reference values in this review can be reproduced in seconds and should be added to Tables 1, 4, 6, 7 and 9.

**One dataset, one partition per configuration.** The "3 sampling seeds" share a dataset and a partition, so they measure only Monte Carlo noise in the acceptance count. There are no dataset replicates and no intervals. Several comparisons rest on very few draws: 6.7x from 15 against 101 draws (line 318), 10 against 18 draws on the ReLU BNN, 5 draws at `d = 502`. The non-monotone acceptance in Table 1 (9.68% at 12D, 12.03% at 16D) is dataset noise that replication would average out.

**`blr` is one-dimensional after the reparameterisation.** Under the exact QR bijection, `o` depends on `u` only through `−‖β‖²/200` (line 351). Five of six coordinates are conditionally Gaussian up to a negligible term. "98.6% acceptance on 6D `posteriordb` `blr`" in the abstract needs that qualifier.

**Action.** Tune SMC (prior as base, adaptive kernel, more particles, several seeds with bias and SD) or remove it. Add reference log Z columns. Replicate over at least five datasets per configuration and report intervals. Qualify the `blr` headline.

### 7. "Automated over `jaxpr` graphs" does not cover the results beyond `d = 16` (lines 5-6, 12, 35-37, 227-238, 262-267, 415-421)

The automated bound propagation of contribution 1 produces Tables 1 to 5. The larger results come from three special-purpose pipelines:

- **Active subspace, log-concave case.** The upper envelope is the tangent plane of a concave function at a box-specific point (line 233). That is the classical multivariate adaptive-rejection envelope with a Gaussian tilt. CROWN is used only for the lower bound. Likelihoods are hard-coded to logistic.
- **Active subspace, Student-t case.** Line 238 says the surrogate `ψ(z)` is "passed directly" to the partition builder. The code cannot trace `ψ` because the gradient contains a division by a variable, which the propagator does not support. It replaces the gradient quadratic term with a global constant (`active_subspace_crown.py:456-486`, `c_res_upper`). The lower bound uses a second matrix `P₋` and drops a non-negative term (line 488). Neither step is in the manuscript. Both are sound, and I checked the acceptance ratio at lines 571-595 against the derivation.
- **Sparse hub and non-Gaussian priors.** Per-likelihood bounds are hand-written for three likelihoods with `d_loc = 1` hard-coded (`sparse_hub_crown.py:166-584`, `:1251`).

**Action.** Scope the automation claim to Sections 4.1 to 4.6. Describe the Student-t surrogate and its lower bound as implemented. Say plainly that the 100D log-concave upper envelope is a concavity tangent, and cite the multivariate adaptive-rejection literature for it.

## Minor Issues

**Theory and exposition**

1. **Theorem 1 proof (lines 105-112).** Case (2) covers unary primitives only. `max(v, c)` and two-argument `logaddexp` are listed in the same primitive class. Say that `logaddexp` reduces to an affine map plus `softplus`. State that nodes are eliminated in reverse topological order so that a node with several consumers has its full cotangent before elimination.
2. **Forward reference (line 114).** "Theorems 1 and 2 hold in exact real arithmetic" appears before Theorem 2 is stated.
3. **Theorem 2 title (line 126).** "Unconditional" soundness is conditional on exact arithmetic and on sound forward intervals. Part 2 says that the minimum of sound bounds is sound and no larger than any one of them. Make it a remark.
4. **"Closed form" (lines 12, 38, 147).** The `float64` path uses 16-point Gauss-Legendre quadrature in the low-decay regime. That is accurate and not closed form.
5. **Active-subspace enclosures cannot converge.** The lower surrogate loses `½ log det(I + ¼EᵀE)` and the upper envelope has a Jensen gap in `w`. Neither shrinks with `K`. For isotropic 100D the log-det term is 1.85 of the 2.89 nats, and for AR(1) it is 0.96 of 2.99 (`half_logdet_cert_hi` in `ieee754_100d_results.csv`). Say this next to Proposition 5, as line 194 does for the tail.
6. **Proposition 5 proof (line 245).** "Its exact `w`-marginal equals `U(B_k)`" should say that the `w`-marginal is the `r`-dimensional envelope whose integral over `B_k` is `U(B_k)`.
7. **Line 31.** The `O(exp(d w ‖∇o‖))` penalty needs a derivation or a reference.

**Numbers, captions and scope**

8. **"Certified" used for `float64` enclosures.** Contribution 5 (line 41), the Figure 4 caption (line 390) and lines 398-400 call the active-subspace enclosures "certified". Only the five rows of Table 6 are outward-rounded. The Student-t and 16D rows are `float64`.
9. **Table 7 omits six of the 33 runs.** The `r = 8` rows for AR(1) and isotropic designs (widths 24 to 51 nats) are in the CSV and missing from the table, while the caption says 33 runs. The low-rank and factor rows shown use `r = 8` and have widths of 38 to 55 nats, which the prose does not mention.
10. **Violation tolerances differ by suite.** The non-Gaussian and active-subspace suites count a lower violation only below `−1e-9` (`nongaussian_prior_crown.py:678, 891`; `active_subspace_crown.py:305, 621`). The archived `min_lower_gap` is −7.1e-15 in both Laplace runs. Line 447 pools strict and tolerance-based counts into "zero violations across 1,374,208 checked proposals". State the tolerance per suite.
11. **Line 267 is contradicted by the data.** It says the outer radius is chosen "so exterior tail mass … does not dominate Z". For the ν = 3 prior the tail envelope mass is −12.19 against log Ẑ = −13.92, and 9,471 of 16,384 proposals (58%) are tail draws. For the Cauchy prior it is 16,243 of 16,384.
12. **Line 411, "Laplace priors match Gaussian-prior efficiency".** No Gaussian run on the same data exists. The Laplace targets use `N = 20`, the Gaussian ones `N = 24`.
13. **Abstract mixes two `blr` runs.** Width 0.0476 is from `K = 128`, acceptance 98.6% from `K = 64`. The `K = 64` run has the smaller width (0.0469). Say what limits the width, since refinement does not.
14. **Line 375, "recovers 100% of inherited parent-plane tightness".** No run without provenance is reported, so the percentage has no basis.
15. **Regression-suite count (line 366).** The enumeration sums to 32. The suite reaches 35 by including three wave-3 follow-up tests that the text does not list. There are 28 test functions.
16. **Core tables come from an unarchived library version.** `bench_summary.json` and `sota_posteriordb.json` record `crown_os_star.py` SHA-256 `c6e23b39…`. The shipped file is `29e73f45…`, and none of the three most recent commits of that file (`400e11e`, `d16c1f1`, `b5a5945`) has the archived hash. Line 281 discloses mixed revisions. My four rebuilds reproduced the archived enclosures exactly, so I do not think the numbers are stale. Regenerate all suites from one tagged revision anyway. Line 281 also omits Section 4.9 from its provenance list.
17. **`main.pdf` is older than `main.typ`** (16:41 against 23:33 on 6 December). Rebuild before circulation.
18. **Sparse-hub radii are undocumented.** `R_g` runs from 19 to 65 prior SDs and is set from the log-likelihood at the mode (`sparse_hub_crown.py:1357-1361`). `R_loc = 14`. Neither is in the manuscript.
19. **`Draws/s` has three definitions.** End-to-end in Tables 1 to 3, sampling stage only in Tables 7 and 8, absent in Table 9. Dense GP at 100D is 6,771 draws/s by the sampling-stage definition and about 160 end-to-end (6,651 draws over 6.0 + 26.4 + 7.3 + 1.0 s). Use one definition or show both.
20. **Table 2 displays an upper endpoint of 0.01** on the unrefined BNN rows, above the ceiling `M_global = 0`. It is the `1e-12` pad rounded up to two decimals. Show more digits or print 0.00.
21. **Section 4.4.** Rotation alone widens the enclosure at 6D (16.84 to 18.48 nats) and 8D (32.40 to 37.91). The text reports only the acceptance gain.
22. **Table 5 configuration.** State that these partitions use variance splitting, midpoint cuts and no α-optimisation, which is why the `float64` columns differ from Tables 1 and 2.
23. **Enclosure widths of 20 to 120 nats** (Table 1 from 8D up, Table 5 16D rows) carry no information for model comparison. Say so where they are reported.

**Related work**

24. Missing: guaranteed posterior and evidence bounds for probabilistic programs using interval and linear bounds (Beutner, Ong and Zaiser, PLDI 2022, and follow-ups), which is the closest prior work to the certified-enclosure contribution. Missing: multivariate adaptive rejection for log-concave densities (Leydold 1998; Görür and Teh 2011; Evans and Swartz 1998), which the 100D tangent envelope instantiates. Missing: verified integration with Taylor models. No empirical comparison with A\* sampling is given although Section 3.5 argues against it.

## Prose and Remaining LLM-isms

The uncommitted diff already removed bold labels and several participle chains. What remains:

1. **Abstract (line 12).** One paragraph of 522 words with about 45 numerals, a 40-word parenthesis of implementation details, and code identifiers (`sign = +1`, `nextafter`, `jaxpr`). A reader cannot find the claim. Cut to about 200 words: the idea, the guarantee and its conditions, one or two representative results with their caveats.
2. **Conclusion (line 453).** One sentence of 161 words that repeats the abstract's numbers. Line 283 defines four methods in one sentence of about 130 words.
3. **The "zero X" tic.** "Zero" occurs 42 times: zero burn-in, zero discretization bias, zero truncation bias, zero heuristic padding or `SOUND_EPS` (five times), zero approximation gap, zero IBP overestimation, zero extra constants, zero volume tolerance, zero orthogonality inflation, "Zero-cancellation projection upper bound". Most are emphasis. Keep the ones that state a checked count.
4. **Intensifiers.** "Exact" or "exactly" 141 times, "strictly" 18, "directly" 19, "certif-" 76. Many "exact" uses are false as written: "exact tangent/secant piecewise-exponential Student-t" is a two-sided bracket (lines 42, 266), "exact alternating Laplace continued fractions" are truncated at fixed depth, "exact `float64` box masses" are rounded. "Strictly" adds nothing in "keeps CROWN strictly on the log-likelihood", "strictly orthonormal", "evaluates … strictly through".
5. **Promotional terms.** "Lossless", "unconditional", "machine-certified", "end-to-end" (six times), "eliminates heuristic padding", "a clear polynomial-tail scaling boundary" (line 413), "covers a wide range of target structures" (line 453).
6. **Coined title-case names used as if standard.** "Core-Shell 1D-factorized", "Lossless Global-Hub + Local-Block Sparse CROWN-OS\*", "Active-Subspace / Orthogonal-Complement CROWN-OS\*", and "JC-CROWN-OS\*" (lines 398, 400, Table 7), where "JC" is never defined. Define each once in lower case and reuse it.
7. **Bold emphasis inside sentences.** "*that selected slope*" (line 99), "*both*" (line 353), bold lead-ins inside Theorem 2.
8. **Contribution list (lines 37-43).** Each item is a paragraph. Contribution 4 is an inventory of implementation techniques. State what the reader gets, and move the inventory to Section 3.6.
9. **Hard-coded cross-references.** "Section 3.6", "Section 4.5", "Table 2's", "Proposition 4", "Theorem 4 and Section 3.7.1" are typed by hand. They are correct today. Use labels.
10. **Notation.** "2.40x" should use a multiplication sign. "Population acceptance ratio" (line 345) is used without definition. `M` denotes the α batch size, the number of prior segments and the number of local blocks. `K` denotes box count and the Kummer truncation index.

## Verified Strengths

1. **The real-arithmetic theory is correct.** I checked Propositions 1 to 5 and Theorems 1 to 3 line by line and found no error. That includes the crossing-`tanh` argument (the selected slope makes the bisection point an exact stationary point, so the intercept is sound whatever the bisection accuracy), the proposal-density correction for outward-rounded mixture weights, the smoothness lower bound with the dropped non-negative term, and the Student-t curvature constant `(ν+1)/(8ντ²)`.
2. **The `d = 100` certification argument is correct and neat.** The polar-factor bound `ε/(1+√(1−ε))`, the best-approximation bound on `‖b*‖²` that avoids orthogonality inflation, the Loewner domination of the residual Gram matrix, and the Weyl bound with a polar-corrected eigenvector residual all check out.
3. **The manuscript matches its data.** Every table cell, count, ratio and outward-rounded endpoint I recomputed from the nine result files agrees with the text. The errors found in earlier rounds (GMM log Z, the 0.24-nat arithmetic, unbiased log Ẑ, the draw count at `d = 502`) are fixed.
4. **The archived results reproduce.** Four partitions rebuilt with the shipped code match the archived enclosures to all 17 digits, and the regression suite passes.
5. **Every enclosure I could test contains the truth.** Ten prior-IS references and four nested-quadrature references all fall inside the reported intervals, including the certified `d = 502` logistic enclosure and all five certified 100D enclosures.
6. **The sparse-hub sampler is unbiased as far as I can measure.** At `d = 52`, with 33,160 and 4,843 accepted draws, posterior means, SDs and the plug-in evidence agree with quadrature within Monte Carlo error. The wave-3 defects are fixed.
7. **Negative results are reported.** The text states that IBP matches CROWN on the GMM, that the BNN acceptance barely beats prior rejection, that α lowers throughput in Section 4.4, that NUTS is faster on smooth targets, that Cauchy and 6D Student-t priors fail, and that prior rejection under the ceiling already gives 16.2% on `blr`. The `float64` rejection step is labelled as such throughout Section 4.
8. **The engineering is careful.** Disjoint log-slab tail masses, local-coordinate box integration, ancestor-box provenance, exact guillotine coverage checks, Gumbel-max categorical draws for tiny tail weights, and a regression suite built from reviewers' counterexamples are all sound practice.

## Summary of required changes

| # | Change | Effort |
|---|---|---|
| 1 | Remove the verifier speed claim and report cold and warm timings | Small |
| 2 | Factorial ablation isolating α; rename or re-credit the method | Medium |
| 3 | Harder benchmarks, effective-dimension reporting, prior-IS / quadrature / NUTS baselines | Large |
| 4 | Restate Theorem 4 with assumptions and lemmas; drop "machine-certified"; independent interval cross-check | Medium |
| 5 | Replace "lossless"; prove or delete the O(1) claim; align contribution 7 with Section 4.9 | Small |
| 6 | Tune or drop SMC; add reference log Z; dataset replicates with intervals | Medium |
| 7 | Scope the automation claim; document the Student-t surrogate as implemented | Small |
