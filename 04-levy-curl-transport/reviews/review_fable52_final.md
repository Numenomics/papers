# Final adversarial review — Paper 04, Lévy-Curl Transport

Reviewer: Claude Fable 5.2 (review sub-agent). Date: 2026-12-06.
Standard applied: JMLR / NeurIPS / JRSS-B.
Scope: `manuscript/main.typ` (457 lines, uncommitted working copy), `code/python/`, `results/`. Line numbers refer to `main.typ`.

## Verdict: Major Revision

The three theorems are correct as stated, and every number I checked in the five tables and the prose matches the saved CSV/JSON files. The reporting of negative results is unusually candid.

The paper still does not meet a top-venue bar, for four reasons:

1. The two components in the title (Lévy noise, curl gauge) show no benefit in the paper's own matched controls. Pooled over all nine targets, Lévy noise wins 24 of 72 paired comparisons and curl wins 36 of 72.
2. The implemented "Lévy" kernel takes smaller steps than the Brownian kernel, not larger. The Lévy-versus-Gaussian contrast is confounded with a step-size reduction.
3. The external baselines are not budget-matched or tuned, and the abstract's headline ratios rest on them.
4. On the shifted Cauchy target, the estimator has infinite variance by construction, which the paper does not state.

What I did not do: I did not rerun any sampler. All checks use the saved runs and a reading of the drivers. I could not check the `posteriordb` reference values, the `blr` scale claims (line 444), or the PSIS-versus-BlackJAX equivalence claim.

---

## Major Issues

### M1. The title components have no demonstrated effect (lines 11, 381–386, 416–422, 454)

I recomputed the paired per-seed `|log Ẑ|` comparisons for the matched 2×2 cross on all nine targets (five in `bench_results.csv`, four in `stress_suite.csv`).

| Contrast | Main suite (5 targets × 4 seeds) | Stress suite (4 × 4) | Pooled wins |
|---|---|---|---|
| Lévy vs. Gaussian, no curl | 5 / 20 | 7 / 16 | 12 / 36 |
| Lévy vs. Gaussian, with curl | 8 / 20 | 4 / 16 | 12 / 36 |
| Curl vs. no curl, Gaussian noise | 9 / 20 | 8 / 16 | 17 / 36 |
| Curl vs. no curl, Lévy noise | 11 / 20 | 8 / 16 | 19 / 36 |

Lévy noise wins 33% of paired comparisons. Curl wins 50%.

The abstract and Figure 4 caption highlight the two favourable 4/4 results on `aniso_rot_gauss_10d`. The same 16 component-isolation comparisons in the stress suite contain two 0/4 results that the text does not report as such:

- Lévy vs. Gaussian with curl on `student_t_far6_10d`: 0/4, mean difference +0.129.
- Lévy vs. Gaussian without curl on `twisted_banana_10d`: 0/4, mean difference +0.546.

The main suite adds a third: Lévy vs. Gaussian without curl on `neals_funnel_10d` is 0/4 (+0.755 ± 0.217). Line 386 reports only the favourable curl-under-Lévy 4/4 on that target.

With four seeds, a 4/4 result has a one-sided sign-test p-value of 0.0625. Across 24 stress comparisons, about three all-or-nothing outcomes are expected by chance; seven were observed, four favourable and three unfavourable. The "substitutes rather than additive complements" reading (lines 11, 418) is a post-hoc story fitted to four seeds: the combined variant (0.212) is indistinguishable from the control (0.196).

Required:
- Run at least 20–30 seeds and report confidence intervals or a paired test with a multiplicity correction.
- Report every paired contrast of the 2×2 cross in one table, including the unfavourable ones.
- Either retitle and reframe the paper around what the data support (the adaptive base, Fisher-Rao schedule and partial resampling package, plus Laplace preconditioning), or produce a target class where Lévy noise or curl wins reproducibly.

### M2. The implemented "Lévy" kernel shrinks steps; the contrast is confounded (lines 93–95, 348, 422)

The innovation variance is `σ² = 2 Δt^(2/α) τ_cap`. At K = 24, the factor `Δt^(2/α − 1)` is 0.30 at α = 1.45 and 0.51 at α = 1.65. I simulated the CMS sampler with the paper's caps:

| α | cap | P(τ > cap) | E[σ²] / Brownian | median σ² / Brownian | max σ² / Brownian |
|---|---|---|---|---|---|
| 1.45 | 3.5 | 14.7% | 0.41 | 0.27 | 1.05 |
| 1.45 | 6.0 | 9.4% | 0.50 | 0.27 | 1.80 |
| 1.65 | 3.5 | 8.7% | 0.64 | 0.45 | 1.78 |
| 1.65 | 6.0 | 5.0% | 0.72 | 0.45 | 3.06 |

On heavy-tailed targets Phase 1 sets the cap near 3.7 (`tau_cap` mean 3.72–3.75 in `bench_results.csv`). The first "Lévy" step then has at most about 1.1× the Brownian variance and a median of 0.27×.

Consequences:

- The text's descriptions are wrong for the implemented kernel: "widen finite-step exploration across scales" (line 95), "aggressive early exploration" (code docstring), "large jumps incur O(σ_k³) Langevin discretization variance" (line 422). There are no large jumps.
- The Lévy-versus-Gaussian cross compares two different step-size schedules. Any gain on `aniso_rot_gauss_10d` may come from smaller early steps alone.
- The title's "heavy-tailed" does not describe the transition kernel. Line 95 concedes this in one clause; the title, abstract and contribution 1 do not.

Required: add a Gaussian control with deterministic per-step variance matched to `E[σ_k²]` of the Lévy schedule. Report the fraction of capped draws. Correct the prose at lines 95 and 422. The `O(σ_k³)` claim needs a derivation or removal; the "Consequently" that follows it at line 422 does not follow.

### M3. External baselines are neither budget-matched nor tuned (lines 11, 404, 426–430, 442–446, 454)

**SMC.** `run_blackjax_adaptive_smc_weighted` in `local_metrics.py` uses a fixed isotropic random-walk proposal with standard deviation `0.5/√d` (0.158 at d = 10), five steps per temperature, N = 512, and an untuned `N(0, 2.5² I)` prior. The proposal is not scaled to the particle cloud.

- Budget: on `student_t_10d` SMC takes 4.75 temperatures on average, about 12,000 density evaluations with no gradients. Lévy-Curl uses 51,200 value-and-gradient evaluations. The paper never states the SMC evaluation counts.
- Mixing: on `blr` (posterior scales 0.001–0.077) a 0.158 step is accepted almost never. On the Cauchy target five steps move each coordinate by about 0.35 against scales of 0.5–2 and a shift of 3.5.

The abstract's "6.4× to 12.3× over SMC" and "1.355 (BlackJAX Adaptive SMC…)" compare against a sampler that barely moves. The scope note at line 430 does not repair a headline claim. Even so, this SMC beats the origin-centred method on `neals_funnel_10d` and ties it on `eight_schools` (1.056 vs. 1.163), and Adaptive Lévy-Curl wins only 1/4 paired seeds against it on `twisted_banana_10d`, where line 420 says the bridges are "still outperforming" it.

**Laplace t5 importance sampling.** The K = 0 control uses N = 1,024 density evaluations. The bridge uses 51,200 gradient evaluations plus the same BFGS and Hessian work. The budget-matched control is N ≈ 51,200 or more.

**No neural or gradient-based competitor.** Table 1 lists CMCD, NETS and SCLD as direct competitors; none is run. There is no AIS or SMC with a MALA or HMC kernel, although the method itself is gradient-based. The conclusion defers this to future work; for a top venue it is the main experiment.

**NUTS.** Gradient-evaluation counts are computed by the wrapper and then dropped.

Required: a tuned SMC (proposal scaled to particle covariance, or MALA/HMC kernel, N and steps set to 51,200 gradient-equivalent evaluations), budget-matched Laplace IS, at least one of CMCD/SCLD/NETS at matched budget, and an evaluation-count column for every method. Remove the SMC ratios from the abstract until then.

### M4. No variance guarantee; infinite variance on the Cauchy headline (lines 153–159, 192–217, 278–305, 416)

Theorems 1 and 3 give unbiasedness of `Ẑ_N` and nothing about its second moment. The paper should say so next to each theorem.

For the shifted Cauchy target the problem is concrete. The adaptive base is clamped to `ν_0 ∈ [2.2, 3.5]` (line 153). The forward kernel has bounded scale (M2) and a tamed, bounded drift, so the terminal marginal `q_K` keeps the base's tail index `ν_0`. For the path estimator without cloning, `E[W | x_K] = p̃(x_K)/q_K(x_K) ~ r^(ν_0 − ν)`, and by conditional Jensen

`E[W²] ≥ ∫ r^(2(ν_0 − ν)) r^(−(ν_0 + d)) r^(d−1) dr = ∫ r^(ν_0 − 2ν − 1) dr`,

which diverges when `ν_0 ≥ 2ν`. With ν = 1 and ν_0 ≥ 2.2, the variance is infinite. The implied weight tail index `(ν_0 − ν)/ν_0 ≈ 0.55` agrees with the observed `k̂` of 0.46–0.71 in Table 4. This is my derivation, not a result checked numerically; the authors should confirm or refute it. Partial cloning does not obviously change it.

So the abstract's Cauchy result ("cuts RMSE … to 0.077–0.152") is a four-seed RMSE of an estimator whose population RMSE in Z is infinite. Line 159 notes that the base has lighter tails than a ν = 1.5 target but does not draw the consequence. For ν = 1.5 the condition `ν_0 < 3` holds at the observed `ν_0 ≈ 2.26`, so those targets are fine.

Required: state the finite-variance condition; either let `ν_0` fall below `2ν` on such targets or drop the Cauchy claim from the abstract; report `ν_0` for the stress runs (the stress CSV has no `base_df` column).

Related gap: the 16/16 negative `log Ẑ` errors of the adaptive variants on Rosenbrock (bias −1.8 to −2.3 nats at N = 1,024) mean that `E[Ẑ] = Z` holds only through rare large values. The paper says this (Jensen remark, line 305), but the guarantee has little practical content in that regime and the abstract should not lead with it.

### M5. The unbiasedness check is weak, and the conclusion calls it verification (lines 11, 448, 454)

The check runs 64 replicates at N = 64 on `blr`, one plan, giving `1.057 ± 0.058`. That excludes a bias larger than roughly 12–17%. It is run on the easiest target (ESS 75%, near-Gaussian after preconditioning), where little cloning happens. It does not exercise frequent cloning, gradient clipping, taming or `α_k < 2` in a hard regime.

Line 448 says "consistent with"; the conclusion (line 454) says "verified". Use the weaker word in both places.

Required: a test with thousands of replicates on a low-dimensional target with a closed-form Z, forced frequent cloning (large `λ_k`), small N, and both `α_k < 2` and clipping active. Report the standard error. The "−2×10⁶ shift" check at line 217 has no script or output in `code/` or `results/`; add it or remove the sentence.

### M6. The abstract and conclusion select favourable numbers (lines 11, 454)

Each item below is disclosed somewhere in the body but omitted where the claim is made.

- **`blr`.** "Reduces RMSE from 256.5 to 0.108" compares against a configuration that cannot work (origin-centred base against posterior scales of 10⁻³). K = 0 Laplace IS reaches 0.015 on the same target with 1,024 evaluations: seven times lower error at about one fiftieth of the cost. `Laplace + Adapt. Gauss` reaches 0.057. On `low_dim_gauss_mix` IS is also best. The abstract mentions IS only on the one target where the bridge wins.
- **`eight_schools`.** "Lowest observed RMSE (0.474) compared with … Laplace + Adaptive Gaussian (1.359)". Seed 1 contributes 92.8% of the Gaussian bridge's squared error. On the other three seeds the Gaussian bridge has RMSE 0.42 and Lévy-Curl 0.54. The paired count is 2/4. The ranking is one outlier.
- **Cauchy.** "Dynamic α_k < 2 further reduces bias (−0.117 → −0.030 with curl)" (line 416). In the no-curl pair the bias goes from −0.016 to −0.068 and RMSE doubles (0.077 → 0.152). Lévy wins 1/4 in both pairs.
- **Cauchy and far mixture.** Figure 4's caption says heavy-tailed bases "dominate". The `Full-Gaussian + WFR` baseline differs in tails and in location/scale calibration (in code, `use_gaussian_base=True` disables base adaptation), so tails are not isolated. On `student_t_far6_10d` the headline method wins 2/4 against it.
- **`student_t_10d`.** "Adding curl improves RMSE under both Gaussian and Lévy noise" (line 382): 2/4 paired wins in each case.
- **ESS.** "Raises terminal ESS by 1.5× to 68×" (Figure 1 caption, line 394). The 68× is Rosenbrock, 0.18% → 12.5%, with 6.7% ancestor survival and −2.15 nats bias. The paper's own argument (line 388) is that terminal ESS after cloning is not evidence of accuracy. The caption contradicts the text.

Required: rewrite the abstract to about 200 words (it is 533) and state the component-level null result, the IS result on `blr`, and the funnel loss.

### M7. Theorems 1 and 3 are standard identities presented as contributions; Theorem 2 does not bear on the algorithm (lines 40–42, 192–302)

- **Theorem 1** is the extended-space AIS / SMC-sampler identity (Neal 2001; Del Moral, Doucet and Jasra 2006) with one auxiliary variable per step. The proof uses nothing about stability, α, or subordination: it holds for any mixing law `P_k`. Contribution 1 should say that the construction is an instance of the known identity. Table 1's "Exact finite-K Girsanov" against "Path Girsanov" and "Jarzynski" for CMCD, NETS and SCLD suggests those methods are biased at finite K. Their discrete kernel-ratio weights are unbiased too, as line 70 concedes for SCLD.
- **Theorem 3** is unbiasedness of resampling with auxiliary weights `a_i ∝ w_i^λ` and corrected weights `w_i/a_i`. This is in the auxiliary-particle-filter and tempered-resampling literature. Cite it and call the operator partial or tempered resampling. The "Wasserstein-Fisher-Rao" label (57 occurrences) is not earned; line 74 admits the operator is not a discretization of a WFR flow.
- **Theorem 2, part 1** requires `log p_0, ℓ ∈ C⁴` with bounded derivatives of orders 1–4, `κ_tame = 0`, no clipping, fixed `τ_k`, and `h → 0`. Bounded gradients exclude every light-tailed target in the paper (GMM, Rosenbrock, funnel, both Gaussians, the banana, all `posteriordb` models) and any Gaussian base. The implementation uses `κ_tame = 0.35`. The paper's regime is K = 24. Nothing in the algorithm or experiments uses the result.
- **Theorem 2, part 2** is the fact that the trace of a skew matrix times a symmetric matrix is zero. It implies that the curl contributes nothing to the leading-order mean of `log G_k`, only a zero-mean fluctuation. The theory therefore gives no mechanism by which curl would reduce weight variance, which matches M1.
- **Name.** "Liouville cancellation" suggests something cancels. The theorem shows `E[log G_k]` equals `h` times the continuity-equation residual, which vanishes only for a velocity field solving that equation.

Required: restate contributions 1 and 3 as applications of known identities with citations; move Theorem 2 to an appendix with a plain name and an explicit list of which experimental targets satisfy its hypotheses (only the Student-t family).

### M8. Scale of the evidence (Section 5)

Every experiment has d ≤ 10, K = 24, N = 1,024, one planning budget, four seeds. There is no sweep over K, N, d, planning iterations, `τ_max`, `κ_tame`, curl rank, or `λ_max`. The method has more than 30 hand-set constants (lines 97, 153, 165, 176, 180). The paper does not say how they were chosen or on which targets; if they were tuned on the five benchmark targets, the ablation is in-sample. State the tuning protocol and add held-out targets, or mark the stress suite as the held-out set if it was.

The learned control gets 32 Adam steps in total on 128 particles. Report the learned norms of `J̃_k`, the MLP drift and `tanh(α_s)`, so a reader can tell whether the curl is active at all.

---

## Minor Issues

### Mathematics

1. **Theorem 2 proof, `R_trap` (line 254).** The bound `C(h² + …)` is said to depend only on uniform derivative bounds. The `h²` term comes from `½ h² β''(t)(ℓ − log p_0)(x)`, and `ℓ − log p_0` is unbounded under the hypotheses. The constant depends on `x`. Say "for fixed x".
2. **Theorem 2, uniformity in τ (line 269).** The proof notes non-uniformity over an uncapped law. With the cap, the bound is uniform on `[τ_min, τ_max]`; state that, since it is the implemented case.
3. **Consistency (lines 217, 305).** Line 217 says a law of large numbers "holds under independent or antithetically paired transitions". Line 305 says independence alone does not guarantee one. No LLN is proved for partial systematic resampling. Systematic resampling is known to need ordering conditions for consistency (Gerber, Chopin and Whiteley, 2019). Reconcile the two sentences and cite the condition, or state consistency as an assumption.
4. **Antithetic siblings (line 178).** "Systematic resampling places cloned siblings in adjacent slots, [so] antithetic pairing drives cloned copies in opposite directions." Two copies land in the same pair `(2m−1, 2m)` only when the first copy is in an odd slot. Soften to "often".
5. **Theorem 1 proof (line 205).** The statement assumes `p_0 > 0`; the proof says "everywhere". Make the statement match.
6. **"Three exact operators" (line 87).** The cloning step is unbiased in expectation, not exact. The word "exact" appears 56 times; most uses should be "unbiased" or deleted.
7. **Base calibration (line 153).** The code adds a `0.1 I` ridge to the base covariance before clamping (`_adapt_base_distribution`). The text omits it.
8. **Fisher-Rao statistic (line 176).** The Winsorized, clamped, EMA-blended statistic is far from `Var(ΔE)`. "Empirical Fisher-Rao" overstates it; "a robust energy-spread heuristic" is accurate.

### Numerical fidelity

9. **Wall-time range.** The abstract and conclusion give 0.28–0.69 s; line 392 gives 0.32–0.69 s for `Adaptive Lévy-Curl + WFR`. The 0.28 is the minimum over all four adaptive variants. Define the range once. The timings are means of three single-shot runs and vary by 2× for the same configuration across targets (0.29 s vs. 0.69 s); say they are indicative. They exclude 6.7–10.7 s of compilation, which dominates a single use.
10. **`β_{K/2}` (line 392).** The ranges quoted are per-target means for one variant, not ranges over seeds or variants. The funnel value (0.373) is omitted.
11. **Rounding.** Line 385 gives the Rosenbrock paired SD as 1.373; the rows give 1.372. Line 388 gives 15.2 active cloning steps; the mean is 15.25.
12. **Gradient safeguard (line 345).** Of 14,884 activations, 9,729 come from `Lévy Only` and `Lévy + Curl` on Rosenbrock. Say so; each adaptive variant triggers it about 100 times on Rosenbrock and 270–380 times on the funnel.
13. **Twisted banana (line 420).** "Still outperforming BlackJAX SMC" rests on one SMC seed (−2.71). SMC has the smaller bias (−0.591 vs. −0.851) and wins 3/4 paired seeds against the headline method.
14. **Reproducibility.** `make bench` runs only `run_bench.py`. Add targets for the stress and external drivers. Record `base_df`, `tau_cap`, `alpha_end` and evaluation counts in `stress_suite.csv` and `sota_posteriordb.csv`.

### Methodology

15. **Two names for one configuration.** `Adapt. Gauss (No Curl)` in Table 2 and `t-Base Gauss (No Curl)` in Table 4 are the same settings. Use one name.
16. **Laplace versus origin-centred configurations (line 444).** They differ in base scale (1.25 vs. 1.6) and `ν_0` (3.0 vs. 2.5) as well as preconditioning. This is disclosed; it still means the "256.5 → 0.108" contrast is not a single-factor comparison.
17. **`aniso_rot_gauss_10d`.** A κ = 400 Gaussian is solved exactly by the paper's own Laplace preconditioner. Report that row, or explain why the stress test withholds it.
18. **Common random numbers.** All methods share plan and execution keys per seed, which is good for pairing. State it in Section 5.1.
19. **1-SWD on infinite-variance targets.** For ν = 1.5 the estimate against 1,024 reference draws is noisy (exact-vs-exact 0.375 ± 0.058; method SDs up to 0.70). Do not rank methods on it there.

### Prose and remaining LLM-isms

20. **Abstract.** 533 words, one paragraph, about 40 numbers. Cut to the claim, the method in one sentence, and three results including one negative.
21. **Title and coinages.** "Heavy-Tailed Subordinated Lévy Bridges with Skew-Symmetric Curl Gauges", "Feynman-Kac partial WFR reaction operator", "conditional-expectation Liouville cancellation", "Zero-BPTT off-policy training", "curl-gauge straightening", "Matrix-SL". Each has a plain equivalent: bounded Gaussian scale mixture, partial resampling, mean log-weight expansion, training on detached rollouts, skew-symmetric drift term.
22. **Intensifiers.** "strictly" 19 times, "identically" 9, "directly" 9 ("shows directly", "flagged directly", "apply directly"). Most can go. "Strictly matched", "strictly inside Phase 1", "strictly positive … almost everywhere" (which is self-contradictory: either positive almost everywhere or strictly positive).
23. **Contribution list (lines 40–43).** Four bold-italic run-in headings, each a three-item stack ("Low-rank skew-symmetric curl-gauge straightening, antithetic coupling, and proportional partial WFR cloning"). Each bullet runs 80–150 words with nested parentheses. Give one sentence per contribution.
24. **Parenthesis overload.** Lines 95, 217, 350, 416 and 446 carry four to eight parentheticals per sentence. Line 350's PSIS description is unreadable. Split or move to an appendix.
25. **Workshop leakage.** `curv_loss`, `n_nonfinite_lp = 0`, `cpu:0`, "shipped JAX ports", "our cloning caveat", "(seeds = 0, 1, 2, 3)", a repository path (`papers/results/colab_walltime_bench.json`), and code-style method labels in running text. Line 450 describes a "historical" GPU run with different settings and a known timing flaw; delete the paragraph.
26. **Mechanism language without mechanism.** "Drives the dominant improvement" (381), "isolates the mechanism" (416), "acting as substitutes" (11, 418), "clarify where each component helps" (454). With four seeds these should read "is associated with".
27. **Overloaded table.** Table 5 (`sota_posteriordb.typ`) has columns "1-SWD / RMS z", "TVD / SD err" and "RMSE / log Z (RMSE)". Split into an analytical table and a `posteriordb` table. The "Diagnostic" column mixes `k̂`, step counts, post-resampling ESS and R-hat; SMC's 89–97% ESS is not comparable to the bridge ESS beside it.
28. **Related-work table caption.** "Direct … competitors" for methods that are never run. Say "related methods".
29. **Conclusion.** One 330-word paragraph that restates the abstract number for number. Shorten and lead with the limitation.
30. **No em dashes, no "delve"-class vocabulary, no rhetorical questions.** That part of earlier cleanup held.

---

## Verified Strengths

- **Theorem 1 is correct.** I rechecked the telescoping and the Tonelli/Fubini step. The identity holds for any measurable drift, taming, clipping and mixing law, as claimed. The positivity discussion at line 217 is right.
- **Theorem 2's expansion is correct at fixed x and τ.** I rederived the quadratic-form decomposition, the three pieces, and the exponent bookkeeping (`3 − 2/α`, `2 − 1/α`, `1 + 2/α`). Part 2 is correct.
- **Theorem 3 is correct,** including for `F_k`-measurable (adaptive) `λ_k` and arbitrary within-step coupling.
- **The code implements the stated estimator.** `_run_bridge_scan` uses the raw target log-density in the weight, clips only the proposal gradient, evaluates forward and backward drifts with the same `(L_k, η_k, Δt_k)`, and carries cached values through cloning. `wfr_partial_clone` matches equation (wfr). Plan and execution keys are distinct. Non-finite target values raise in both phases. The CMS formula is the correct Kanter representation, and `σ² = 2Δt^(2/α)τ` gives the stated characteristic function for the uncapped law.
- **Laplace preconditioning is an exact change of variables** with the Jacobian applied, and the eigenvalue clamp in the text matches the code.
- **Tables match artifacts.** From the CSVs I recomputed `log Z` RMSE, bias and mean ESS for all 40 rows of Table 2 and all 24 rows of Table 4, the post-JIT column of Table 3, and every displayed mean ± SD in Tables 5 and 6 (36 and 9 rows). All agree at displayed precision. I did not recompute the 1-SWD, `k̂` and TVD columns of Tables 2–4 row by row. I also confirmed: 160 runs, 4,096,000 execution evaluations, 51,200 per run, 0 non-finite values, 14,884 clip events, every quoted paired win count and mean ± SD, the `α_K` values per seed, cloning-step means, pre-clone ESS and `k̂` values, the per-seed `k̂` exceedances, the 92.8% seed-1 share, the ESS ratios, all exact-vs-exact 1-SWD baselines, the NUTS mode-occupancy record, and the 64-replicate check (`1.0570 ± 0.0582`, z = 0.98).
- **Candid negative reporting in the body.** The paper states that matched Gaussian bridges do as well on the five main targets, that the funnel is lost to SMC and NUTS and to the fixed variant, that Laplace IS beats the bridge on two of three `posteriordb` models, and that terminal `k̂` and ESS are unreliable after cloning. The ancestor-survival diagnostic and Figure 3 are a useful contribution in their own right.
- **Quadrature references** for `eight_schools` and `blr` are derived correctly from the marginalised models, and the normalising-constant convention is disclosed.

---

## Counts

Major: 8. Minor: 30.
