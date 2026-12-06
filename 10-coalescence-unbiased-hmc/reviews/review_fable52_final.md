# Referee report on Paper 10: Coalescence Engineering for Unbiased Parallel HMC

Reviewer: Claude Fable 5.2 (independent final review, 2026-12-06)
Manuscript reviewed: `manuscript/main.typ` as it stands in the working tree (uncommitted edits, 23:34), compiled by me to a scratch PDF (17 pages).

## Verdict: Major Revision

The sampler is correct as far as I can check it. The coupled kernel preserves both marginals, the streaming estimator is algebraically right, and every number I traced from the text to `results/` matches. The earlier Astra rounds closed the implementation defects they raised, and I found no new ones.

The paper is not ready for JMLR, NeurIPS or JRSS-B because its empirical case does not support its claims. The baseline is not a fair rendering of Heng and Jacob, the gain is not attributed to the components the paper presents as new, the estimator settings and initial law favor the proposed method and are not disclosed, everything rests on one seed, and the scaling experiment's "+2.5σ shift" is in fact about 88 posterior standard deviations in Mahalanobis distance. Theorem 1 is correct but thin, and its tail assumption is very likely false on one of the nine benchmark targets.

Counts: 8 major issues, 18 minor issues.

## What I checked

- Read `main.typ`, `unbiased_hmc.py` and `run_bench.py` in full, and the assertion thresholds in `test_unbiased_hmc.py`.
- Re-derived Proposition 1 (coupled MALA and HMC marginals, faithfulness) and Proposition 2 (multiplicity weights, including the integer ceiling in the code for negative arguments) by hand against the code.
- Recomputed every ratio quoted in the abstract and in Sections 4.1 to 4.3 from the CSVs. All match to the printed precision.
- Recomputed medians, met counts and mean gradient counts for all 40 main rows from the 2,560 raw records in `meeting_times.csv`. No mismatches. 324 records are unfinished, as the round-two review reported.
- Bootstrapped 95% intervals for each median meeting time from the raw records (2,000 resamples), to see which comparisons survive sampling noise.
- Computed the true Mahalanobis size of the scaling experiment's initial shift on the 20D Gaussian.
- Compiled the manuscript and inspected rendered pages for figure and reference defects.
- Ran `test_unbiased_hmc.py` on CPU with the Harlequin interpreter: see "Test run" at the end.

I did not rerun the benchmarks or the reference NUTS chains.

## Major Issues

### M1. The HJ19 baseline is not a fair or faithful rendering of Heng and Jacob (Section 4, lines 173 to 175; `run_bench.py` 587 to 633)

The comparator carries the paper's headline ratios (117×, 22.2×, 479×), so its configuration matters more than anything else in the evaluation. Four choices handicap it.

1. **Trajectory length is fixed at 5 ± 1 leapfrog steps for every method and target.** Unpreconditioned synchronous HMC contracts only when the integration time is matched to the target's scales, and Heng and Jacob tune step size and trajectory length for contraction. On a κ = 10⁴ Gaussian, five steps at a step size limited by the smallest scale cannot traverse the largest. The baseline is slow by construction.
2. **The mixture weight and random-walk scales are the paper's own, not HJ19's.** The baseline spends half its iterations on random-walk Metropolis with scales 0.95ε and 2.40ε tied to the HMC step size. As I recall the original paper, it uses a small mixture weight on the random-walk kernel (about 1/20) and a very small proposal scale (about 10⁻³) whose only job is to trigger exact meeting once HMC has contracted the chains. The authors should check this against the source and either reproduce it or justify the departure.
3. **The baseline's pilot is far weaker.** It is 4 chains × 120 iterations of 4-step isotropic HMC from N(0, 0.25² I), costing 1,686 to 2,326 gradients, against a window-adapted NUTS pilot costing 6,311 to 154,034 gradients for CE-HMC. Its mean estimate μ₀ is likely off-center, so baseline pairs also pay burn-in that CE-HMC pairs do not.
4. **Nothing in HJ19 forbids a mass matrix.** The natural baseline, HJ19's kernel with the same frozen Cholesky factor and the same NUTS pilot, is absent.

The results themselves show the baseline is broken, not merely slower. On `posteriordb` `blr`, a six-dimensional near-Gaussian linear regression, both unpreconditioned methods meet in 6 of 64 pairs within 1,000 iterations. No competently tuned coupled HMC fails on that target.

**Action.** Add (a) HJ19 with the shared frozen preconditioner and NUTS pilot, (b) HJ19 tuned as in the original paper (trajectory length, mixture weight, random-walk scale) per target, and (c) the multinomial-HMC coupling of Xu et al. (2021), which the introduction cites as the stronger prior method and then never runs. Rename the current comparator to something that does not carry Heng and Jacob's names unless it follows their tuning.

### M2. The gain is not attributed to the components presented as new, and the one ablation is reported selectively (lines 173, 206)

The only clean ablation is `Iso-CHMC` against `HJ19`, which swaps random-walk for reflection-maximal MALA under the isotropic pilot. Line 206 reports three targets where MALA wins. The full table is mixed:

| Target | Iso-CHMC τ₅₀ (met) | HJ19 τ₅₀ (met) | Median 95% bootstrap intervals |
|---|---:|---:|---|
| 20D Gaussian | 122.5 (79.7%) | 169.0 (82.8%) | [68, 215] vs [110, 277], overlapping |
| 50D Gaussian | 310.5 (70.3%) | 248.0 (78.1%) | HJ19 is faster; omitted from the text |
| 10D Student-t | 42.0 | 44.5 | indistinguishable |
| BLR | >1000 (9.4%) | >1000 (9.4%) | tie |
| Linespots CP | 93.5 | 170.5 | [78, 112] vs [136, 225], separated |

On realized error HJ19 beats Iso-CHMC on Eight Schools (1.29 vs 3.45), Student-t (2.08 vs 3.72) and the 50D Gaussian (1.16 vs 1.37). The claim that the comparison "isolates two-scale reflection-maximal MALA over RWMH" in MALA's favor holds on the two Linespots targets and Bodyfat and nowhere else.

Everything else compares the full CE-HMC pipeline with the weak baseline, so preconditioning, a better μ₀, a 13 to 77 times larger pilot budget and the kernel are confounded. The manuscript says so at line 173, but the abstract and conclusion still credit "coalescence engineering" as a whole. A dense preconditioner from a NUTS warmup is standard practice, not a contribution.

The lag discussion (line 206) is selective in the same way. It quotes three targets where L = 10 reduces variance. On Linespots CP the per-replicate variance rises from 0.166 to 0.410, and realized error also rises on Eight Schools (0.0294 to 0.0468), BLR (0.0315 to 0.0371) and Bodyfat (0.0241 to 0.0326). On CP the Stein-adjusted lagged estimator (0.319) is still worse than the plain L = 1 estimator.

Affine CE-HMC is also worse than unpreconditioned Iso-CHMC on Rosenbrock (τ₅₀ 263 vs 52, met 82.8% vs 90.6%). Global whitening hurts on the curved target. The text presents this row only as motivation for QTM and never says so.

**Action.** Add a 2 × 2 ablation under the *same* NUTS pilot: {identity, Cholesky} metric × {RWMH, reflection MALA}, plus single-scale against two-scale MALA. Report all nine targets for every ablation claim, with intervals.

### M3. Estimator settings favor CE-HMC, are undisclosed, and the headline error ratios compare the wrong quantity (lines 175, 200, 210, 219)

The main benchmark uses (k, m) = (20, 80), or (25, 100) on Rosenbrock, for every method. These values appear nowhere in the manuscript. The standard guidance (Jacob, O'Leary and Atchadé) is to set k near a high quantile of the meeting time and m at several times k. Here k = 20 suits CE-HMC (τ₉₀ of 13 to 106) and is far below the baselines' meeting times (τ₅₀ of 29 to over 1,000). With k ≪ τ the bias-correction term is a long sum of large differences, so baseline variance explodes: per-replicate standardized variance is 513 for HJ19 on Eight Schools and 928 on Linespots CP, even though every pair met. The 43.9× and 64.7× "lower realized error" claims on those two targets therefore measure a mis-set window, not the kernel.

Three further problems with the error comparisons:

- **Ratios against cap-truncated runs are not comparisons between estimators.** A truncated partial sum is neither unbiased nor an estimator anyone would use. The 83.1×, 479×, 72.2×, 70.7×, 376× and 53.9× figures divide by such quantities. The daggers disclose this, but the abstract still leads with two of them.
- **"Realized error" is one draw.** It is the error of a single 64-pair batch mean. Ratios of two such draws are very noisy. The standard figure of merit for unbiased MCMC is variance times cost; the CSV already holds it (`var_cost_product`) and the manuscript never uses it.
- **The column is mislabeled.** Table 1 and Table 2 call this quantity "Std. Err."; it is a standardized RMSE against a reference, not a standard error.

**Action.** State (k, m, L) per target. Tune (k, m) per method by the standard rule, or sweep them. Compare methods on variance × cost with intervals, restricted to configurations that are uncapped or fully met. Remove error ratios against truncated runs from the abstract.

### M4. One pilot seed and one rollout seed per row; no uncertainty anywhere in Table 1 (Section 4)

Each row is one frozen pilot and one batch of 64 pairs. No interval accompanies any τ quantile, met rate, gradient count or error. Met rates such as 79.7% against 82.8% differ by two pairs out of 64. Bootstrap intervals I computed from `meeting_times.csv` show how loose the medians are: affine CE-HMC on Rosenbrock has τ₅₀ = 263 with interval [110, 525].

Pilot-to-pilot variability is the quantity Theorem 1 integrates over, and it is never measured. A reader cannot tell whether τ₅₀ = 8.5 on Bodyfat is typical or a good draw of the 280-sample covariance estimate. This matters most at d = 47, where a 47 × 47 covariance is fit from 320 autocorrelated draws.

**Action.** Repeat every row over at least 10 independent pilots and report the spread across pilots separately from the spread within a pilot.

### M5. The main-benchmark initial law is tightly underdispersed, and its scale is not disclosed (line 49; `build_pilot_from_samples`, `init_scale_factor=0.20`)

Phase 2 starts both chains from N(μ₀, 0.2² L Lᵀ): within a fifth of a posterior standard deviation of the pilot mean. The manuscript writes s₀ without ever giving its value for the main benchmark; 0.2 appears only for the scaling experiment.

Unbiasedness does not depend on this choice, but the meaning of the meeting times does. Two chains started 0.2 whitened units from the same center are already close, so a τ₅₀ of 6 to 13 says little about how the kernel behaves from a realistic start, and such meeting times cannot be read as mixing diagnostics. The baselines start from N(μ_iso, 0.04 I) around a different and worse center, so the initial laws also differ between methods.

The manuscript's own Section 5 tells practitioners to "use an overdispersed π₀" and names `init_scale_factor = 1.0`. None of the nine main benchmarks does this.

**Action.** Disclose s₀. Rerun the main table at s₀ = 1 (and preferably larger), and report sensitivity of τ quantiles and variance to s₀.

### M6. The scaling experiment's bias is manufactured, and its text and caption overstate what the figure shows (Section 4.3, lines 223 to 235, Figure 3)

**The shift is not 2.5σ.** The code adds 2.5 marginal standard deviations to every coordinate at once. On a rotated Gaussian with κ = 10⁴ this vector has a large component along the narrow directions. I computed its Mahalanobis length under the true covariance of the 20D target: **about 88 posterior standard deviations.** The caption's "+2.5σ initialization shift" and the code comment "a realistic initialization offset" are both wrong. An 18-step chain cannot recover from 88 SDs, so the short-chain plateau is built into the design. With the method's own default start (centered at μ₀, scale 0.2), short chains from the same pilot would show almost no bias.

**The comparison then shows unbiased estimation losing where it matters.** On Bodyfat at R = 512, CE-HMC (L-lag) has RMSE 0.389 against 0.0945 for short-chain NUTS. Matching NUTS would need roughly 512 × (0.389/0.0945)² ≈ 8,700 pairs. CE-HMC (L = 1) ends at 3.17 posterior SDs of error. The text discloses the numbers, but the caption says both CE-HMC variants "track the O(1/√R) slope", and in the Bodyfat panel the L = 1 curve is flat from R = 16 to R = 128 and sits on the biased-HMC plateau. The conclusion's "tracks O(1/√R) scaling past the bias plateau of short parallel chains" is true only for the 20D Gaussian.

**The design cannot test the rate.** All R values are bootstrap resamples (40 of them) from one fixed pool of 512. The error at R = 512 includes the fixed pool mean's own error, which is why the gain is 9.2× and not 11.3×. Line 235 says the results "match Theorem 1's conditional scaling rate on a fixed pool"; Theorem 1 says nothing about resampling a fixed pool, and a 6.71× gain is not a match.

**Action.** Report the Mahalanobis size of the shift, or shift by a stated Mahalanobis distance. Add the unshifted case. Draw independent replicates for each R. Correct the caption and the conclusion.

### M7. Cost accounting omits the comparison that decides whether the method is worth using (lines 175, 204)

- **The pilot dominates.** On the 50D Gaussian the pilot costs 154,034 gradients and 64 rollouts cost about 30,400 in total, so 84% of the budget is a sequential adaptive NUTS run. On Linespots NCP the pilot is 71,526 against 22,500. The paper's premise is that sequential chains are the wall-clock bottleneck on accelerators, yet its own method begins with one. There is no baseline that simply spends the same total budget on NUTS, which is what a practitioner would otherwise do.
- **"Amortized" cost is reported at R = 64 only.** Dividing a fixed pilot by 64 is arbitrary. Report the break-even R.
- **Logical gradient counts are not vectorized cost.** Under `jax.vmap`, both branches of every `cond` execute and the batch runs until its slowest pair finishes. From the raw records the maximum per-pair count is 1.2 to 4.2 times the mean for CE-HMC rows (1,604 against 384 on Linespots NCP with lag). The manuscript mentions straggler cost and inactive branches in one parenthesis and then reports only the logical mean.
- **No accelerator and no wall-clock evidence.** The abstract and introduction motivate the work by "modern accelerators" and "thousands of chains". Every run is on CPU at R ≤ 512, and the `wall_s` column in the CSV is unused (it includes compilation, so it could not be used as is).

**Action.** Add an equal-total-budget NUTS comparison, a break-even analysis in R, vectorized cost (max-based), and either GPU wall-clock results or a retreat from the accelerator framing.

### M8. Theorem 1 is correct but thin, and its assumptions are unverified or likely false on the benchmarks (lines 51 to 74, 88, 167)

- **The result is a corollary.** Given conditional unbiasedness from Jacob, O'Leary and Atchadé, the tower property gives the mean and the law of total variance gives the variance, with the between-pilot term zero because the conditional mean is constant. Assumption (iv) is assumed, not derived; it does not follow from (i) to (iii) because the constants C, δ and D are random. "We prove that sharing one frozen pilot ... introduces zero O(1) variance floor" in the abstract oversells a two-line argument. Present it as a proposition and say what it does not cover: the realized conditional variance for the one pilot the user actually has can be arbitrarily large.
- **The geometric meeting tail (iii) very likely fails on the Student-t targets.** Random-walk and Langevin Metropolis kernels are not geometrically ergodic for polynomial-tailed targets, and fixed-step HMC is not either. The benchmark (ν = 5) and the verification test (ν = 6) are therefore outside the theorem. Middleton et al. (2020) relax the assumption to polynomial tails; that paper is in `references.bib` and is not cited. Line 74 says the conclusions on "real-world targets" are conditional on the assumptions, which understates the problem for a synthetic target where the assumption is known to be doubtful.
- **Nothing is verified for the QTM pullback.** Pulling a density back through a quadratic map changes its tails (a Gaussian-tailed target acquires quartic-exponent tails in u wherever the fit does not cancel). Fixed-step HMC is unstable there and its geometric ergodicity is not assured. "Preserves exact Theorem 1 unbiasedness regardless of map approximation error" (line 33) should read "provided the pullback kernel still satisfies the assumptions".
- **"Contractive" is in the kernel's name and no contraction result is stated or proved.** Proposition 1 proves marginal preservation and faithfulness only. Nothing shows that the chains meet in finite time, which is exactly assumption (iii).
- **Unbiasedness is conditional on never re-tuning.** If a user reruns the pilot, changes s₀ or adjusts the cap after seeing meeting times, the conditioning argument no longer applies. The hyperparameters fixed in the code (0.95, 2.40, p_big = 0.35, drift cap 1.5, QTM thresholds 0.05 and 0.04, s₀ = 0.2) were presumably chosen while looking at these benchmarks. That does not threaten unbiasedness on a fresh run, but it does mean the reported performance is in-sample for CE-HMC and out-of-sample for the baselines. Say so.

## Minor Issues

1. **Undisclosed settings.** The manuscript omits T₀ = 5, p_big = 0.35, shrinkage λ = 0.15, the QTM ridge penalties (10⁻², 10⁻¹), the Stein ridge (0.25 and 0.10), the priors for Bodyfat and Linespots, and the fact that the multimodal sweep uses hand-set step sizes (0.35, 0.35, 0.95) with no pilot. A reader cannot reproduce Table 1 from the text.
2. **Notation collisions.** L is both the Cholesky factor and the lag, sometimes in one sentence ("L-whitened", "L-lag"). π is the target and the QTM permutation. T is the leapfrog count and the transport map. κ is the condition number and the drift cap. η is the moment exponent, the covariance jitter and the linear predictor. C is the cap, the tail constant and the control-variate matrix. Rename.
3. **Algorithm 1, step 5(c).** As typeset, the increment t ← t + 1 sits inside the conditional, so a pair that has met stalls at t = m. The code increments unconditionally. Move the increment out.
4. **Reference noise floor.** Reference means come from NUTS runs with minimum ESS 2,096 to 4,562, so reference error is about 0.015 to 0.022 posterior SDs. CE-HMC's realized errors on those targets are 0.024 to 0.053. The quoted errors and the z-scores are partly reference noise. The caption says reference uncertainty is omitted; the text should say the CE-HMC errors are near the floor. R-hat and ESS are not given for the two `posteriordb` references, and `posteriordb`'s own reference draws are not used.
5. **Wording of exactness tests.** Tests assert max |z| < 3.5 at R = 256, which can detect only gross bias. "Preserve exact mean and variance" (line 165) and "passes uncapped R = 256 exactness checks" (abstract) should say that no bias was detected at that sample size.
6. **QTM scope.** Rosenbrock (child = parent² + noise) lies inside the map's model class. "Ordering-agnostic" rests on one permutation and one seed, and the text concedes the ordering is not equivariant. The sinusoidal test perturbs the same quadratic ridge by 0.35 sin(2x). QTM is never applied to a target without a quadratic valley, so there is no evidence it is harmless by default. Change "generalizes to" in the abstract to "was also tested on".
7. **Missing transport-map literature.** Preconditioning MCMC through a fitted transport map has direct precedents (Parno and Marzouk 2018; Hoffman et al. 2019, NeuTra). Neither is cited.
8. **No related-work section, and 27 of 45 bibliography entries are uncited.** These include NUTS (which the pilot uses), Stan, Middleton et al. (2020) and the Bou-Rabee and Eberle mixing papers.
9. **Stein intervals.** The bootstrap intervals are conditional on one pilot and 64 pairs, and they are lopsided (NCP: 0.651 in [0.619, 0.761]), which suggests one or two heavy replicates drive the variance. Report the leverage diagnostic the paper itself recommends in Section 5.
10. **BLR sentence (line 200).** "Both unpreconditioned baselines ... (22.2× higher restricted rollout cost)" applies to HJ19 only; Iso-CHMC is 21.4×.
11. **Multimodal sweep.** With 48 pairs the met rate is not monotone in separation (52.1% at δ = 3.0, 60.4% at δ = 3.5). Say this is sampling noise, or raise R.
12. **Results predate the current code.** The CSVs are stamped 04:19; `run_bench.py` was modified at 04:34 and `unbiased_hmc.py` at 16:13. The changes I can identify (initialization retry keys, fractional short-chain gradient means) should not move the reported numbers, except that the scaling table's 54, 55, 499 and 2,027 gradients per replicate are truncated integers from the older code. Regenerate before submission.
13. **Stale PDF.** `manuscript/main.pdf` (16:41) is older than `main.typ` (23:34, uncommitted).
14. **Rendering defects.** Cross-references print twice ("Table Table 2", "Figure Figure 3") throughout. Figure 2's title is clipped ("Across All 9 Benchma"). Inline counts render as stacked fractions (5/5, 28/28). The Section 4.3 heading sets O(1/√R) as a display fraction. Figure 3's Bodyfat panel has a "0.00" tick on a log axis because the ribbon is clamped at 10⁻⁴. Page 9 is mostly blank.
15. **Tables use code notation.** "tau_50", "k=1e4" and "Grads/Rep" should be τ₅₀, κ = 10⁴ and a defined cost unit.
16. **Novelty of Proposition 2.** The text credits Biswas et al. and Jacob et al. for the multiplicity formulation. Given that, it is an implementation note, and "Proposition" overstates it.
17. **Section 3 disagrees with the current test suite in two places.** Line 165 reports max |z| = 1.15 for the half-space initialization test; the suite now prints 1.11 (the median of 7.0 still matches). Lines 37 and 163 call it a "ten-test" suite verifying "ten exactness invariants"; the file has 12 test functions and prints 15 pass lines. The rare-initialization and leverage-diagnostic tests are not described.
18. **Prose and remaining machine-writing tells.**
    - "Exact" and its forms appear 51 times, "zero" 20 times, "identical" 16 times. Most are intensifiers: "exact zero-tolerance overlap ratios", "exact whitened mean gap", "exact Voronoi boundary", "exact BlackJAX warmup leapfrog steps", "strictly constant", "identically zero", "exact Theorem 1 unbiasedness". Keep the word for the one claim that needs it.
    - Coined labels stand in for description: "coalescence engineering", "macro-contraction", "micro-coalescence", "meso-bridging", "three-regime contractive whitened mixture kernel", "zero-cost-rollout", "exactness gate". Say what each thing is.
    - The abstract is one paragraph of about 330 words and some 25 numbers. Line 200 is a single paragraph with more than 40 numbers. Move the numbers to tables and state findings.
    - Signposting by "First, ... Second, ... Third, ..." recurs in the introduction, Section 3 and Section 5.
    - Code identifiers appear as prose: `safety_cap=None`, `init_scale_factor = 1.0`, `p95_tau`, `fit_triangular_quadratic_map`, `_reflection_maximal_proposal`, `step_coupled`.
    - Hype: "turns unbiased coupled HMC into a practical parallel estimator" (conclusion) contradicts Sections 4.3 and 5. "This design reaches 100% coalescence" omits "within the cap, for 64 pairs, with QTM on Rosenbrock". "Remains a natural next step" is a stock closer.
    - "We address this through *coalescence engineering*:" is a staged reveal. The Section 4.3 title uses the same colon-and-versus construction.

## Verified Strengths

- **The coupled MALA step is correct.** With whitened gap β = (L⁻¹(x − y) + d(x) − d(y))/σ, the code accepts the common proposal with log-probability −Zᵀβ − ½‖β‖² and otherwise reflects Z about β/‖β‖. This is the reflection-maximal coupling of two unit-covariance Gaussians. The Y-chain acceptance ratio uses the correct forward and reverse drifts in both the coincident and the reflected branch, with a common uniform. Clipping the drift keeps it a deterministic function of the state, so each marginal is a valid Metropolis-Hastings kernel.
- **The HMC step is correct.** The whitened leapfrog is a composition of shears, hence volume-preserving and reversible even with the sanitized gradient. Rejecting any trajectory that visits a non-finite point is symmetric under reversal. The step count is drawn independently of the state.
- **Faithfulness holds bit for bit.** A coincident accepted proposal copies position, log-density and gradient, and after meeting both chains are advanced by one marginal step and copied.
- **Proposition 2 and its implementation agree.** The weight formula is right, the integer ceiling is right for negative arguments, the L = 1 special case matches Jacob et al., and the lagged estimator in line 124 is equivalent to the form in Biswas et al.
- **Theorem 1 is true as stated**, under its assumptions.
- **Uncapped mode is honest.** With `safety_cap=None` the loop runs until the pair has met and the window is complete, and initialization retries without limit. The manuscript reserves the unbiasedness claim for this mode and marks capped rows clearly.
- **Numerical fidelity is very good.** Every ratio and value I checked in the abstract and Section 4 matches the CSVs (the one mismatch I found is in Section 3, minor issue 17): for example 856.5/8.5 = 101, 5437/264 = 20.6, 466/22.5 = 20.7, 575.2/34.7 = 16.6, 3.4395/0.0531 = 64.7, 21.8354/0.0456 = 479, 17.538/0.0466 = 376, 27.2305/0.5047 = 53.9, and 153,628 + 402 + 4 = 154,034. The Stein diagnostics match the JSON. The summary CSV matches the raw meeting-time records for all 40 rows.
- **Analytic references are right.** Rosenbrock means and variances (Var(x²) = 6 for x ~ N(1, 1)), the sinusoidal-valley mean 2 + 0.35 sin(2) e⁻², and the Student-t covariance scaling are all correct.
- **Paired Stein comparisons are genuinely paired.** They reuse the pilot and rollout key, and the code asserts identical meeting times.
- **Limitations are reported with numbers.** The multimodal failure, the Bodyfat scaling loss to short-chain NUTS, and the 50D pilot cost are all in the text.

## Test run

`test_unbiased_hmc.py` exited with status 0 and printed `ALL VERIFICATION TESTS PASSED.` (CPU, Harlequin interpreter, current working-tree code).

Every figure quoted in Section 3 that the suite prints was reproduced, with one exception:

| Check | Manuscript | Suite output |
|---|---|---|
| Streaming vs brute force, 7 windows | < 10⁻¹² | pass at < 10⁻¹² |
| Half-space initialization | τ₅₀ = 7.0, max \|z\| = 1.15 | τ₅₀ = 7.0, max \|z\| = **1.11** |
| Marginal faithfulness, N = 4096 | 0.62 | 0.62 |
| 10D Gaussian, L = 1 | 8.0, 2.07, 1.07 | 8.0, 2.07, 1.07 |
| 10D Gaussian, L = 5 | 14.0, 2.20, 1.48 | 14.0, 2.20, 1.48 |
| Misspecified pilot | 10.0, 0.95 | 10.0, 0.95 |
| Student-t (ν = 6) | 12.0, 1.23 | 12.0, 1.23 |
| QTM inversion and log-determinant | 3.55 × 10⁻¹⁵, 0.00 | 3.55 × 10⁻¹⁵, 0.00 |
| QTM Rosenbrock, fitted / perturbed | 31.5, 2.52 / 37.0, 0.97 | 31.5, 2.52 / 37.0, 0.97 |
| Stein CV, fitted / perturbed | 13.0, 1.43 / 14.0, 2.09 | 13.0, 1.43 / 14.0, 2.09 |

The suite does not print the "32/32 keys" count for absorbing equality, so I did not confirm that figure beyond the test passing.

