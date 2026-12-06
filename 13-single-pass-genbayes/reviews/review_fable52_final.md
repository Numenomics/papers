# Review: "Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges" (Paper 13)

Reviewer: Claude Fable 5.2 (adversarial top-venue review, JMLR / NeurIPS / JRSS-B standard)
Date: 2026-12-06
Manuscript: `manuscript/main.typ` (388 lines). Line numbers below refer to that file.

| Verdict | Major | Minor |
|---|---|---|
| **Major Revision** | 5 | 17 |

## Summary of the submission

The paper selects a generalized-Bayes learning rate η by sampling M tempered posteriors in one vectorised NUTS call, pooling the draws with MBAR weights, and solving `R(η) = d⁻¹ tr(Σ̂(η)⁻¹ Σ̂_sand(η)) = 1` on the interior `[η_1, η_M]`. It offers HC2, Bartlett HAC and CR1 meats, PSIS diagnostics, a consistency theorem, a weight-boundedness and anchor-spacing theorem, and four experiments.

## What I checked

- Every proof step in Theorems 1 and 2 and Proposition 1, by hand.
- Every number in the abstract, Section 4 prose, figure captions and Tables 1 to 5 against the paper-local CSVs, recomputed independently with pandas (not through `analyze.R`).
- `code/python/mbar_bridge.py` (PSIS, meat matrix, path calibration) and the baseline implementations in `samplers.py`; benchmark wiring in `run_bench.py`.
- The test suite: `19 passed in 46.46s`.

The reported numbers are faithful to the CSVs. I found no fabricated or mis-transcribed headline figure. The problems are in what the numbers are taken to show, in one estimator bias the paper has not noticed, and in how the theory is described.

---

## Major Issues

### M1. The selected rate carries a systematic Monte Carlo bias of order (d+2)/N_eff, and it confounds the d = 50 coverage result

`R(η)` inverts a weighted sample covariance (Eq. `eq-ratio`, line 110). For a covariance estimated from N_eff effective draws in dimension d, `E[Σ̂⁻¹] ≈ Σ⁻¹ · N_eff/(N_eff − d − 2)`. So `R(η)` is biased upward, the root `η̂` is biased downward, and intervals are too wide. The paper never mentions this. The results files show it clearly.

Evidence from `results/exp1_calibration.csv`, where the exact conjugate path has zero Monte Carlo error:

| Regime | mean η̂_MBAR / η̂_ExactPath | share of datasets with ratio < 1 |
|---|---|---|
| R0 | 0.985 | 72% |
| R1 | 0.983 | 70% |
| R2 | 0.983 | 78% |
| R3 | 0.985 | 70% |
| R4 | 0.984 | 70% |

The predicted factor at d = 8 and Kish ESS of about 800 is (800 − 10)/800 = 0.987. The match is close in all five regimes. The manuscript reports only the mean absolute difference (line 299), which hides the sign.

Evidence from `results/exp2_highdim.csv` (Poisson):

| d | Method | Kish ESS | mean η̂ / η̂_SameMeat | datasets below plug-in | marginal coverage |
|---|---|---|---|---|---|
| 5 | M=5 | 2151 | 0.971 | 18/20 | 95.0% |
| 15 | M=5 | 1264 | 0.896 | 20/20 | 94.7% |
| 30 | M=5 | 872 | 0.826 | 20/20 | 96.5% |
| 50 | M=5 | 459 | 0.741 | 20/20 | 97.0% |
| 50 | M=6 | 879 | 0.800 | 20/20 | 95.8% |
| 50 | M=3 | 31 | 0.353 | 20/20 | 98.4% |

At d = 50, η̂ from M = 6 exceeds η̂ from M = 5 on 20 of 20 datasets (mean ratio 1.079, Wilcoxon p = 1.9e-6). Same data, same meat, same target; only the Monte Carlo budget changed. The Wishart-inverse prediction for that ratio is 1.061. The selected rate therefore depends on the number of draws, and marginal coverage falls toward nominal as ESS rises (98.4%, 97.0%, 95.8%).

Consequences:

1. The headline claim of "competitive or higher observed joint coverage relative to same-meat MAP plug-in" at d = 50 (abstract line 11, line 321, conclusion line 384) is confounded. Part of the gap between MBAR and plug-in (18/20 and 19/20 vs. 14/20) is over-tempering from this bias, not "finite-sample posterior geometry". The M = 3 row makes the point: 19 of 20 calibrations fail PSIS, yet joint coverage is 90% because η̂ collapsed to 0.070.
2. Proposition 1(a) (line 250) gives the error as `O_p(r_n + n^(-1/2) + N_eff^(-1/2))`. It needs a bias term `O(d/N_eff)`. This term dominates the stated Monte Carlo term whenever d exceeds about √N_eff, which is the d = 30 and d = 50 regime.
3. The direct-refit audits cannot detect the bias. They compare bridge draws and fresh NUTS draws at the same η̂.

Required: (a) state the bias and its order; (b) add a correction, for example multiply `R` by `(N_eff − d − 2)/N_eff`, or match `tr(Σ̂ Σ̂_sand⁻¹)` in a form that does not invert the Monte Carlo matrix, and show which works; (c) report a draw-budget sensitivity study (S = 400, 1600, 6400 per anchor) at d = 30 and d = 50; (d) rerun the d = 50 comparison against plug-in after correction; (e) report the signed η̂ difference against Exact Path in Experiment 1.

### M2. The paper's own baseline matches the method at lower cost, and the framing does not say so

`Same-Meat Plug-In` uses `η = d / tr(H⁻¹ J)` at the MLE with the identical meat, then one NUTS refit. In every experiment it gives coverage that is statistically indistinguishable from the bridge:

| Setting | MBAR (marg / joint, ms) | Same-Meat Plug-In (marg / joint, ms) |
|---|---|---|
| Exp 1 R1 | 95.4 / 95.0, 131 | 95.2 / 95.0, 72 |
| Exp 1 R2 | 95.4 / 95.0, 134 | 95.0 / 96.7, 74 |
| Exp 1 R3 | 89.8 / 71.7, 137 | 89.8 / 71.7, 68 |
| Exp 1 R4 | 94.4 / 93.3, 164 | 94.0 / 93.3, 88 |
| Poisson d=30 (M=5) | 96.5 / 95.0, 801 | 95.5 / 90.0, 283 |
| Poisson d=50 (M=6) | 95.8 / 95.0, 1989 | 94.2 / 70.0, 657 |
| Boston | 93.8 / 90.0, 397 | 93.0 / 87.5, 279 |
| Epilepsy splits (cluster) | 85.4 / 42.5, 259 | 84.2 / 42.5, 142 |

The closed-form `Same-Meat Exact` does the same in 0.7 to 1.0 ms on the conjugate problems. The only place the bridge is ahead is d = 50, where no paired test reaches 0.05 (p = 0.125 and 0.0625, six comparisons, no multiplicity adjustment) and where M1 offers a non-flattering explanation.

The manuscript is candid about each fact in isolation (lines 299 and 321). The framing is not:

- The abstract (line 11) and introduction (line 35) say plug-in ratios "ignore finite-sample posterior geometry, leverage, and serial or cluster correlation". The same-meat plug-in ignores none of leverage, serial correlation or clustering. What separates the methods is the meat, and the meat is not the paper's computational contribution.
- Every headline speedup (3.3x to 4.3x, 4.3x to 5.8x, 8.1x) is measured against CV and GPC. Against the baseline that solves the same equation, the bridge is 1.8x to 3.0x **slower**.
- Line 372 claims calibrated generalized Bayes "at nearly the cost of a single standard MCMC fit". The CSVs give 1.9x Standard Bayes at d = 8 (132 vs. 69 ms), 2.9x at d = 50 with M = 5 (1782 vs. 617 ms) and 3.2x with M = 6. Delete or correct this sentence.
- "Single-pass" means M × 2 chains in one `vmap` call. The gradient-evaluation cost scales with M. Report total gradient evaluations per method beside wall time, since the wall-time comparison depends on 12 idle cores.

Required: an experiment in which the path selector beats the plug-in by a margin that survives M1 and a paired test. Natural candidates are strong priors, small n/d, or posteriors that are clearly non-Gaussian at the selected η. If no such regime exists, the paper should be reframed as a diagnostic and path-visualisation tool whose rate agrees with the plug-in, and the abstract should lead with that.

### M3. The theory is correct where it is checkable but is described as stronger than it is

I verified the algebra of Theorem 2(a), 2(b) and 2(c), the envelope bound `C_1 = M max(1, e^(−f_M))` in Theorem 1(a), the HAC rate arithmetic, the cluster counterexample, and the 85.6% example in Proposition 1(c). I found no algebraic error. The concerns are about scope.

**Theorem 1(b) assumes its conclusion in pieces.** The hypotheses (lines 153 to 157) include uniform posterior-mean and posterior-covariance convergence over the interval, uniform Hessian convergence, and, for each mode, "regularity ensuring" consistency of the meat at the fitted mean. The joint-sequence clause assumes the Monte Carlo errors are `o_p(n^(-1/2))` and `o_p(n^(-1))`. What is left to prove is one substitution and a continuous-mapping step. That is an acceptable modular statement, but "we prove ... sequential large-sample convergence" in the abstract and contribution 3 should become "we show, under high-level uniform Bernstein-von Mises and meat-consistency conditions, that ...". No primitive conditions are verified for any model in Section 4.

**The theorem does not cover the implemented estimator.** The implementation uses PSIS-smoothed weights, a 0.75 leverage cap, a clipped ρ̂, a largest-reliable-upward-bracket rule, and (in `calibrate_path_from_bridge`, lines 1142 to 1148 of `mbar_bridge.py`) a fallback that accepts a downward crossing as `calibrated_interior`. The manuscript describes only upward crossings (line 116). Either remove the downward fallback or document it; it is not consistent with the monotone limit used in the proof.

**The Andrews citation is wrong for a data-driven bandwidth.** Lines 155 and 173 cite Andrews (1991) Theorems 1 and 2 for a bandwidth built from ρ̂. To my reading those theorems treat nonrandom bandwidth sequences and kernel optimality; automatic bandwidths are his Theorem 3, under extra conditions on the plug-in parameter estimates. The estimator here also departs from Andrews (pooled scalar ρ̂ in whitened coordinates, clip at 0.90, the Newey-West 1994 `4(n/100)^(2/9)` floor, a cap at n/4, kernel width `b_n + 1`). Cite the right result and state which conditions the modified rule satisfies. The `n^(2/9)` floor should be attributed to Newey and West (1994), which is not in the bibliography.

**Theorem 2(c) is a sufficient condition whose constants are fitted to the experiments.**

- `C_0 = 1.6` has no derivation. With it, the rule returns M = 3 exactly up to d ≤ 8.6, and Experiment 1 uses M = 3 at d = 8. Explain the choice or admit it was chosen to reproduce the configuration already in use.
- The guarantee is weak. Limiting ESS fraction ≥ `1/(M e^(C_0))` is 6.7% at M = 3, 4.0% at M = 5 and 3.4% at M = 6. The bound grows with M, which is an artefact of bounding χ² by the supremum. `theorem2_bound` in the CSV is 31,397 for M = 3 at d = 50. State these numbers.
- The hypothesis `sup_t t² Var_{π_t}(L) ≤ d_eff/2` is never checked. It is directly estimable from the anchor draws (`η_k² Var(L_m)` at each anchor), yet `d_eff = d` is assumed for the Poisson and Binomial GLMs. Report the estimate per anchor in Experiment 2.
- Line 323 says "Empirical overlap aligns with Theorem 2's anchor schedule". The data show M = 3 passing at d = 15 and at Binomial d = 20, where the rule demands 4, and M = 5 passing at d = 50, where it demands 6. M = 4 is never run. The results are compatible with sufficiency and say nothing about the √d rate or the log-span dependence. Reword, and add a sweep over M ∈ {2,…,8} with d up to at least 200 if the scaling claim is to stand.
- √d temperature spacing is established in the tempering literature (annealed importance sampling, parallel tempering, SMC samplers). None of it is cited. Position Theorem 2(c) against that work and state what is new (the non-asymptotic Young/Hoeffding route).

**Theorem 2(b) is not a finite-sample certificate.** It gives population `k(η) ≤ 0` for any connected bridge. The M = 3 runs at d = 30 and d = 50 have that property and show k̂ up to 2.64. The paper says so at line 380; the abstract's "we prove that interior MBAR bridge weights are uniformly bounded" should carry the same caveat, because the bound `M·exp(G_k)` can be astronomically large.

### M4. Negative results are absent from the abstract and conclusion, and one advertised mode has no ground-truth validation

- **HAC.** R3 is the only serial-dependence experiment. The bridge reaches 89.8% marginal and 71.7% joint (43/60). Moving-block GPC reaches 94.2% and 90.0% (54/60). The 11-dataset gap in joint coverage is well outside noise. The abstract says the bridge "matches both an exact conjugate path comparator and a closed-form same-meat comparator", which is true and omits that all three undercover. One configuration (n = 150, ρ = 0.75) cannot support a general HAC claim. Add a sweep over n and ρ, and state the R3 result in the abstract.
- **CR1.** Cluster mode is tested only on the epilepsy data, where truth is unknown. There is no simulated clustered regime. Split agreement there is 85.4% marginal and 42.5% joint, and line 344 concedes that the causes cannot be separated. Add a simulated clustered GLM with known θ* and G ∈ {15, 30, 60, 120}.
- **Epilepsy.** Line 344 says the cluster interval for `Trt` matches the CR1 Wald interval "closely". The MBAR interval `[-0.704, -0.006]` excludes zero and the Wald interval `[-0.703, 0.009]` includes it, so the inferential conclusion differs. The other coefficients are wider than Wald by 10% (`Intercept`), 20% (`log(base/4)`), 19% (`log(age)`) and 128% (`V4`). `Trt` is the best case, not the typical one.
- **"Certified".** The word appears five times for draws that pass k̂ < 0.7, an SPD check and a root residual. Those are heuristics. Experiment 1's own LOO audit shows k̂ < 0.7 with a 307-nat ELPD error. Replace "certified" with "diagnostic-passing".
- **"Calibrated".** Solving `R(η) = 1` matches one trace. Proposition 1(c) and Experiment 4b show a coordinate at 46.7% coverage. The title and abstract should say "trace-calibrated" or state the limitation in the first three sentences.

### M5. Baseline selection and budgets make the speed and accuracy comparisons hard to interpret

- **Missing: sandwich-adjusted posteriors.** Curvature adjustment (Ribatet et al. 2012), Müller's sandwich posterior (2013) and the open-faced sandwich adjustment need one η = 1 fit plus an affine map, cost nothing extra, and repair the anisotropy that scalar tempering cannot. The paper cites the first two as future work (line 376). They are the most direct competitors and must be in Experiments 1, 2 and 4b. The epilepsy table already shows the CR1 Wald interval doing better than the bridge on `V4`.
- **Missing: fix the model.** In R1, R2, R4, the Poisson GLMs and epilepsy, the misspecification is a dispersion parameter held fixed (σ = 1; Poisson for negative-binomial data). A referee will ask for standard Bayes with unknown σ, a negative-binomial or quasi-Poisson fit, and a patient random effect for epilepsy. Without these the experiments show that η can stand in for a missing dispersion parameter, which is a narrower finding than the introduction suggests.
- **GPC is truncated.** `run_syring_martin_gpc` uses 16 bootstrap replicates and 5 Robbins-Monro steps (line 268 discloses this). Sixteen replicates give coverage in steps of 6.25%, so a 95% target cannot be resolved. The step constant 2.8 moves log η by −2.66 on the first all-miss iteration, landing at η ≈ 0.070, inside the range where the answers lie. The quoted 3.3x to 3.7x is a property of this budget. Report GPC at a faithful budget (B ≥ 200, run to convergence) and at a matched-gradient budget, and say which is which.
- **CV answers a different question.** With a fixed-variance working model, predictive CV must choose the smallest η, and it does (0.040 in every misspecified setting). The paper knows this (lines 124 and 301). It is therefore not a meaningful accuracy baseline, and "4.3x to 5.8x faster than CV" compares against a method nobody would pick for coverage. Also, CV at d = 50 was run on 10 of 20 datasets and at d ∈ {20, 30} on 15; the paired speedups rest on those subsets. A fair CV-family baseline would reuse a bridge per fold (5 bridge fits instead of 45 chains).
- **Unequal sampler settings.** Baselines use 4 chains × 500 draws. Bridge anchors use 2 chains × 400. The bridge has the worst convergence numbers in the study: split-R̂ up to 1.0315 and minimum bulk ESS 365 to 582, against R̂ ≤ 1.016 and minimum bulk ESS ≥ 1166 for the MCMC baselines (Experiments 1 and 2). R̂ above 1.01 fails the threshold recommended in the paper's own reference for that diagnostic, and two chains give split-R̂ little power. Run at least 4 chains per anchor or justify the choice and state the threshold used.

---

## Minor Issues

1. **Coverage includes non-passing fits.** Every benchmark call sets `resample_on_failure=True` (`run_bench.py`). The Experiment 1 coverage figures therefore include the 5 boundary fits (all covered, at clamped η). State this at line 297 and give coverage on the 295 passing fits. Table 2 handles this properly with `Val/Pass/N`.
2. **Path-max k̂ of exactly 0.00.** For Poisson d = 15, M = 3, `max_k_path` is exactly 0.0 on all 20 datasets. This is the `flat_top` sentinel in `psis_smooth_detailed` (k̂ set to 0 when the top tail is tied), reached at the grid endpoints. It is not a GPD estimate. Flag sentinel values in Table 2 and Figure 3.
3. **Experiment 2 audit omits the worst coordinate.** Line 305 gives the Experiment 1 single-coordinate maximum (15.87%). Line 321 gives no such figure for Experiment 2, where it is 23.0% (d = 50, M = 5) and 19.8% (M = 6).
4. **"Comparable to MCSE" is not a test.** Coordinate-wise width error is 3.1% to 4.9% against a direct-NUTS MCSE of 2.2% to 2.7%. Mean L2 error is about 2x to 2.4x the direct-NUTS MCSE (0.239 vs. 0.098 at d = 50). The CSV column `mean_max_z_mcse` averages 3.4 to 5.7 with a maximum of 7.6 and is not reported. These values are plausible once bridge-side Monte Carlo error is included, but the manuscript gives no bridge-side MCSE. Add one and report the z column.
5. **PSIS-LOO cost is undisclosed.** `MBAR_PSIS_LOO` rows have wall time 534 to 606 ms, against 131 to 164 ms for the bridge and 550 to 669 ms for brute-force CV. The "single-pass" LOO costs about as much as the CV it is meant to replace. Report it.
6. **LOO agreement is close to vacuous.** The 80/80 agreement on misspecified regimes is agreement that both methods pick the lower boundary 0.04. On R0, the only regime with an interior optimum, agreement is 14/20.
7. **`d = 25` does not exist.** Contribution 2 (line 42) and line 244 cite M = 5 at d = 25. No experiment uses d = 25.
8. **Rounding.** Line 297 gives RMSE "0.081 vs. 0.082"; both are 0.0815 in the CSV. Line 323 gives ESS 880 where Table 2 prints 879.
9. **Proposition 1(a), `η_M = 1`.** With the root on the boundary the selector returns `boundary_high` about half the time and emits no draws by default. The statement that the calibrated posterior "attains" the standard-Bayes covariance needs that qualification.
10. **"Smoothly" at line 102.** The Bartlett weight enters continuously with a kink, not smoothly. The positive-semidefiniteness claim is correct (a triangle kernel with real bandwidth is positive definite on the integers); cite that fact in place of "Fejér spectral weights".
11. **Theorem 1(a)(i).** The semiparametric efficiency of the MBAR/reverse-logistic estimator is a cited result. Say "which is known to achieve" instead of listing it among things proved. State the function class for which the chain CLT is assumed.
12. **Theorem 1(b), HC2.** The hypothesis is i.i.d. sampling. R2 is heteroskedastic with a fixed design and R3 is dependent. Say which experiments fall inside the theorem.
13. **Line 35.** Kallioinen et al. (2024) propose power-scaling sensitivity diagnostics, not single-anchor reweighting as a calibration method. Describe the single-anchor scheme as a strawman of your own construction.
14. **Line 27.** Frazier et al. (2020, ABC) and Frazier et al. (2023, synthetic likelihood) are weak support for a sentence about undercoverage of standard credible intervals.
15. **Discussion, first limitation (line 374).** The pilot-then-local-bridge scheme for d > 100 uses the plug-in rate as its centre and a window that shrinks as d^(-1/2). It is the plug-in with a narrow sanity band, and it is untested. Either run it or cut it.
16. **Experiment 4b.** The prose reports only r = 8. Noisy-coordinate coverage is already 80.0% at r = 2 and 83.3% at r = 4.
17. **Reproducibility note.** `results/` contains no raw draws, so the `d_eff` check in M3 and the debiasing check in M1 cannot be done by a reader. Save per-anchor `L_m` vectors for Experiment 2.

### Prose and remaining machine-writing tells

The technical content is clear once found, but the text reads as a log of defences against earlier reviews. Specific patterns:

- **Abstract.** 463 words in one paragraph, with nested parentheticals carrying p-values, residual tolerances and method lists. Cut to about 200 words. Move `< 10^(-11)`, McNemar counts and bandwidth names out.
- **Line 268.** One 393-word paragraph of provenance counts (871 draw sets, 912 calls, 1,022 rows). Move it to an appendix table.
- **Intensifier load.** "strictly" 18 times, "exact/exactly" 52, "explicit/explicitly" 14, "identical/identically" 10, "certified" 5. Examples: "strictly affine invariant", "strictly continuous", "strictly interior", "strictly via Cholesky", "mathematically positive semi-definite", "cancels identically". Most can be deleted with no loss of meaning.
- **"Zero" as emphasis.** "zero additional MCMC runs", "zero transductive leakage", "zero integer-lag or threshold jump discontinuities", "*zero* valid ellipsoids", "zero cap hits".
- **Review residue.** Phrases that answer objections the reader never saw: "without artificially capping ESS at the nominal draw count" (line 60), "instead of falling back to a non-congruent Euclidean pseudoinverse" (line 112), "instead of coarse geometric interpolation" (line 116), "eliminating spurious negative-distance passes" (line 323), "nonfinite MBAR inputs guarded prior to overlap eigendecomposition" (lines 70 and 119). State what the method does; drop what it no longer does.
- **API flags in the method section.** `resample_on_boundary`, `resample_on_failure`, `samples_psand = None`, `pass_flag = True` (lines 117 to 119) belong in a software appendix.
- **Dramatic verbs.** "plunges" (368), "collapses" (342, 344), "pins" (301), "restores" (297), "lifts" (344), "cannot rescue" (323).
- **Sales sentence.** Line 372: "combining exact semiparametric bridge reweighting with finite-sample, dependence-aware sandwich geometry and automatic PSIS tail certification". Three stacked claims, each contested above.
- **Bold-italic emphasis in running text**: `*871 distinct anchor draw sets*`, `*continuous-window*`, `*strictly continuous*`, `*exact*`, `*zero*`, `*both*`.
- **Contribution list.** Each of the four items is a paragraph with embedded citations and rates. One sentence each.
- **Name inflation.** "affine-invariant precision-whitened continuous-window Bartlett HAC" appears in near-full form about ten times. Define it once and call it "the HAC meat".

---

## Verified Strengths

- **Numerical fidelity is high.** I recomputed every figure quoted in Section 4 and Tables 1 to 5 from the CSVs: coverage, widths, selected rates, PSIS failure shares, paired speedups, McNemar counts and p-values, LOO audit figures (including the −307.31 and −131.15 nat cases), direct-refit errors, the 871 / 912 / 1,022 provenance counts, 875 interior fits, 5 boundary and 32 PSIS failures, maximum MBAR residual 9.09e-13, maximum interior root residual 1.65e-5, and R̂ maxima. Apart from the two rounding slips in Minor 8, all match.
- **Theorem 2 is correct.** The χ² identity, the Young-inequality supremum bound, the concavity step with `h(t) = ψ(t) + (d_eff/2) log t`, the Hoeffding step, and the anchor thresholds 8.6, 19.4, 34.6 and 54.0 all check. The route is short and requires neither Gaussianity nor log-concavity.
- **Theorem 1(a) is sound** as a fixed-data uniform law: the convexity envelope, the bracketing argument and the cancellation of `Z(η)/Z(η_1)` are right.
- **Proposition 1(b) and 1(c) are correct and useful**, including the lopsided-cluster counterexample and the 100% / 85.6% example.
- **The Bartlett window with real bandwidth is positive semidefinite and continuous in η**, as claimed, and the whitened PSD guard is affine equivariant.
- **The comparator design in Experiment 1 is honest.** Including an exact conjugate path and a same-meat plug-in is what exposes M1 and M2. Few papers include the baseline that undercuts them.
- **Failure handling is real.** Status codes, withheld draws on failure, spectral-gap reporting and the M = 3 failure rows at d = 30 and d = 50 are in the code and the tables. The remark that a converged MBAR residual does not imply overlap is correct and well illustrated.
- **Limits are tested.** Experiments 4a and 4b and the exact-LOO audit document where scalar tempering and PSIS-LOO break.
- **Code quality.** The 19 tests pass. The PSIS implementation handles negative shapes, flat tops and degenerate spikes separately, and the Mahalanobis and ratio routines refuse singular inputs.

## Recommendation

Major Revision. The engineering is careful and the reporting is honest at the level of individual numbers. Acceptance at a top venue needs: the Monte Carlo bias in η̂ identified and corrected (M1); a regime where the bridge beats the same-meat plug-in, or a reframing around diagnostics (M2); theory statements scaled back to what is shown, with the anchor rule validated or relabelled as a heuristic (M3); the HAC and cluster shortfalls stated up front with ground-truth simulations (M4); and sandwich-adjustment and dispersion-model baselines added, with GPC run at a defensible budget (M5).
