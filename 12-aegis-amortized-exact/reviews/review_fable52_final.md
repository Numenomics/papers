# Paper 12 (Aegis-ABI) — adversarial top-venue review (Fable 5.2, final)

**Verdict — Major Revision**
**Major issues — 8** · **Minor issues — 17**

Reviewed: `manuscript/main.typ` (406 lines), all of `results/` (JSON, CSVs, generated tables), `code/python/` benchmark and package sources. Line references are to `main.typ`.

What I ran: the 17 unit tests pass (`pytest -q code/python/tests`, 0.93 s). I recomputed the headline statistics for Tasks 1–5, Experiment 2 and the sbibm study from `exp1_gauntlet.json`, `exp2_pcpfn_edits.csv`, `exp2_pcpfn_ood.csv`, `sbibm_bayesflow_eval.csv` and `sbibm_bayesflow_per_obs.csv`. I did not rerun any GPU benchmark.

## Summary assessment

The proofs are correct as stated, and almost every number in the manuscript matches the archive (two small exceptions, Minor 1–2). The paper does not fail on arithmetic. It fails on what the arithmetic is said to show:

- The three "formal results" are a known counterexample, textbook facts and standard Hodge linear algebra. None of them bounds the error of anything the pipeline returns.
- Every headline accuracy win compares a method that evaluates the exact likelihood at inference time against baselines that do not. The matching likelihood-using baseline is missing.
- The "certificate" does not track posterior error in the simulator-only path, and in Task 3 it catches 6 of 21 failures. The repair there comes from always applying importance weighting.
- The sbibm study does not use `sbibm`, relaxes the paper's own "unified" gate, and reports "Pass" where 3 of 5 coordinates leave the standard SBC band.

A JMLR or NeurIPS referee would ask for these to be fixed before judging novelty. Most fixes are reframing plus two or three added baselines, so I rate this Major Revision and not Reject.

## Major Issues

### M1. The simulator-only "certificate" does not certify posterior accuracy (L101–105, L277, title, abstract)

In the simulator-only path the gate sees only prior-ratio weights `p_new/q_0` (eq. `w-sim`). Those weights carry no information about the amortization error `p_{q0}(θ|y) / q_φ(θ|s(y))`, which L105 itself names as the missing factor. So a "certified" simulator-only result is certified for prior overlap only. The archive shows the consequence:

- `power_alpha_0p25`: accepted 5/5 at mean ESS 98.6%, `k̂ = -0.13`, yet W1 = 0.334, the worst non-stress setting (`task2b_rows`).
- The six refused runs have mean ungated W1 = 0.114. The 54 accepted runs have mean W1 = 0.159. The gate refuses runs that are on average more accurate than those it accepts.
- Accepted-only mean (0.1590) is worse than ungated (0.1544). L277 says gating is "improving gated accuracy on the refused priors" and cites the two priors where this holds; the caption of Table 2 shows it reverses on the other two (Shifted 0.1413 vs 0.1288, Bimodal 0.1590 vs 0.1434).

Theorem 2(1) argues that global SBC cannot guarantee local accuracy. The simulator-only path then offers no local accuracy check at all.

Action: rename the simulator-only output ("overlap-gated", not "certified"), state in the abstract and L57 that the gate does not audit amortization error there, and drop "improving gated accuracy". If a local check is wanted, add one that needs no likelihood (for example ℓ-C2ST, already cited at L69) and report it.

### M2. Task 3 does not demonstrate Theorem 2, and the certificate is not what repairs the failures (L282–298, Fig. 1 caption, Table 1)

Three separate problems.

1. *The repair is unconditional importance sampling, not certification.* Of 21 pre-repair failures, the gate escalates 6. The other 15 stay on Tier 1 and 14 of them pass because exact-likelihood PSIS weights are applied to every dataset (`crosstab`: `pre1_esc0_post0 = 14`). At its operating threshold the gate has 29% recall on failing proposals. The headline "21/50 → 1/50" is the DINGO-IS recipe (cited at L69); Layer 2's routing adds 6 of the 20 repairs. The one remaining failure is undetected.
2. *The detector is not distinguishable from the baselines.* Joint AUC 0.836 `[0.716, 0.931]` vs Summary-MMD 0.824 `[0.696, 0.933]` vs `-log(ESS/M)` 0.828. The paired ΔAUC interval `[0.000, 0.033]` includes zero. At 20% FPR the joint certificate has lower recall than MMD (57.1% vs 61.9%, Table 1). The manuscript reports these honestly at L296, but the abstract and L57 still present the joint certificate as a contribution over `k̂`, when the data say ESS alone does the work and MMD does as well with no likelihood.
3. *The mechanism is not the one in Theorem 2(1).* Theorem 2(1) is about averaging over `y`. In Task 3 the pre-repair local 95% coverage is fine in every stratum (95.6, 96.7, 95.5, 98.1, 96.8%), and zero of the 21 failures is triggered by the coverage criterion; all are sliced-W1 > 0.11. Coordinate-rank SBC tests calibration, so it would pass these datasets even if run locally. The failure it misses is distributional shape, which is a statement about the test quantity. Modrák et al. (cited for the theorem) recommend adding a likelihood-based test quantity for exactly this case, and the likelihood here is tractable. The SBC run uses the two coordinates only (L284).

Also: the 42% failure rate comes from a sample that deliberately over-represents the top 2% of the prior predictive (30 of 50 datasets from q98, q99.5 and hand-built leverage points). In Bulk and q90 the rate is 1/20. The abstract quotes "21/50" without saying the sample is stratified.

Action: (a) add the ablation "OT-CFM + discrete-Jacobian PSIS on all datasets, no gate, no Tier 2" and report how many failures remain; (b) rerun global SBC with the joint log-likelihood as a test quantity and report whether it still passes; (c) report a prior-predictive-weighted failure rate; (d) change "demonstrating Theorem 2" in the Fig. 1 caption to wording the data support; (e) say "stratified, tail-enriched" in the abstract.

### M3. Likelihood-using Aegis is compared with likelihood-free baselines, and the matching baseline is absent (L255–257, L276–277, Tables 1, 2, 7)

Task 1, Task 2A, Experiment 2 and the sbibm study all give Aegis exact likelihood evaluations at inference time and give OT-CFM / BayesFlow none. L255 concedes the gain "reflects pairing ... with online exact-likelihood importance polishing", which is correct, and makes the "-37.6%" in the abstract a statement about information, not method.

- The natural baseline is a standard fixed-prior flow plus PSIS. Table 2 contains it by accident: on Tight Normal (the Task 1 prior scale) the narrow flow plus reweighting reaches W1 = 0.017 against Aegis 0.013. Task 1 needs this row: `N(0,I)`-trained RealNVP + exact-likelihood PSIS, same gate.
- *Latency.* "5.17 ms vs 8.63 ms, 1.7x faster" compares medians. Twenty percent of datasets escalate at 28–56 ms. From `task1_records` the mean end-to-end latency is 10.75 ms for Aegis and 8.73 ms for OT-CFM, so Aegis is slower on average. "265x faster than NUTS" is likewise a Tier-1 median. The end-to-end median (5.17 ms) is also lower than the cached-summary median (6.36 ms), which can only come from the different timer endpoints listed at L255; clocks with different endpoints should not be compared across methods.
- *Per-prior retraining baseline.* `bench_gpu_exp1.py:1108–1115` retrains each prior for 1,800 steps on a fixed pool of 8,192 parameter draws. Aegis's flow gets 3,000 steps and 768,000 fresh simulations. The manuscript reports the retraining wall time (35.8 s) but not this budget.
- *The simulator-only headline is one prior.* In Task 2B the retrained OT-CFM beats Aegis on 10 of 12 priors (Table 2). The mean favours Aegis (0.154 vs 0.185) only because the baseline fails on Cauchy (0.686). Excluding Cauchy: retrained 0.1395 (L277), Aegis ≈ 0.150. The same holds in 4D for the baseline mean (0.1448 with Cauchy, 0.0637 without). The abstract quotes `W1 = 0.1590` with no baseline beside it.

Action: add the NPE+PSIS baseline to Tasks 1 and 2A; report mean and 90th-percentile latency next to medians; state the retraining budget; give the simulator-only comparison per prior and say plainly that retraining wins on most priors when the 34 s is affordable.

### M4. The sbibm / BayesFlow section overstates what was run (L366–389, Table 8, Fig. 6)

1. *Not sbibm.* `run_sbibm_bayesflow_eval.py` never imports `sbibm`. The four tasks are reimplemented, the 15 test observations are freshly simulated (`:795–796`), and all reference posteriors are self-generated. The numbers are therefore not comparable with published sbibm C2ST values. "Canonical", "upstream" and "direct comparison on canonical `sbibm`" (L366–368) should go, or the 10 canonical observations and stored reference posteriors should be used.
2. *The gate is not the paper's gate.* L167 and L246 say unified thresholds `τ_k = 0.5`, `τ_ess = 0.15`, `M_min = 150` are fixed "across every experiment in Section 4". This section, which is in Section 4, uses `k̂ ≤ 0.7`, `ESS_smooth ≥ 5%`, `ESS_raw ≥ 1%` and calls `psis_log_weights` directly, not `joint_local_certificate` (`:675–716`). L374 states the looser thresholds, so the manuscript contradicts itself. Under the unified gate every one of the 15 `slcp` observations would escalate (the six "accepted" ones have ESS 7.2–10.2% of M = 1,500, i.e. about 110–150 effective draws resampled into 1,000), as would three further `bernoulli_glm` observations (ESS 9.8, 10.7, 11.9%) and one `two_moons` observation (10.3%).
3. *Tier 2 does not repair `slcp`.* The nine escalated observations have mean C2ST 0.666 and a worst case of 0.823, against 0.819 for the raw CouplingFlow on the same nine. L389 attributes this to "observation difficulty and the finite 1,000-particle budget". Whatever the cause, the "escalate to exact sampling" story is not supported on the one multimodal task.
4. *Reference and method share a sampler on `slcp`.* The reference posterior and Aegis Tier 2 both call `tempered_smc_demh` (`:268`, `:729`). The reference adds a symmetry trick and a larger budget, but the comparison is one SMC configuration against another. `bernoulli_glm` was given an independent NUTS reference for this reason; `slcp` needs the same.
5. *SBC "Pass".* Table 8 prints "Pass" for Aegis on `slcp` from a Bonferroni KS + DKW test on 200 trials. The standard simultaneous band in Fig. 6B has only 2/5 coordinates inside. On `bernoulli_glm` the in-band counts are 9/10 (CouplingFlow), 10/10 (OT-CFM), 9/10 (Aegis), so Aegis is no better than the baselines by that test. Also, 83.5% of Aegis's `slcp` SBC trials are prior-initialised SMC runs, so that SBC result audits the SMC sampler and says nothing about amortization.
6. *Inference cost is in the archive but not in the paper.* `sbibm_bayesflow_eval.csv` gives per-observation inference time of 46 ms (Aegis) vs 5.7 ms (CouplingFlow) on `bernoulli_glm`, and 231 vs 124 ms on `slcp`. L374 says equal simulations "do not imply equal inference-time cost" and then omits the cost.

Action: either use the `sbibm` package or retitle the section; apply the unified gate or remove the "every experiment" claim; add inference time to Table 8; report the simultaneous-band result in the table; use an independent `slcp` reference.

### M5. The theory is correct but does not support the word "guarantees" (L75–77, L109–156, L202–226)

I checked each proof line by line; see Verified Strengths. The issue is content and positioning.

- *Theorem 2(1)* is the prior-returning counterexample from Modrák et al. §3.4, as the "cf." concedes. It is an example, not a new theorem.
- *Theorem 2(2)* says bounded weights can have low ESS. The proof is one application of Cauchy–Schwarz. L69 describes this as "proving why `k̂` alone misses over-dispersed proposals". Vehtari et al. (2024) already instruct users to report ESS alongside `k̂`.
- *Theorem 2(3)* lists textbook facts (unbiased `Ẑ`, Jensen, SNIS CLT, SMC consistency) and one tautology: a kernel assumed Harris-ergodic converges. Its last sentences describe which experiment is "presented as an empirical adaptive variant" and name a status string. That is not a mathematical statement. The implemented Tier 2 (adaptive, systematic resampling) is explicitly outside the result.
- *Theorem 1* bounds the second moment of `p_new/q_0` under the exact reference posterior `p_{q0}(·|y)`. The algorithm draws from `q_φ`, and in the tractable path uses weights `L^η p_new / q_φ`, whose second moment is `∫ L^{2η} p_new² / q_φ`. Its finiteness depends on the tails of the fitted flow (Student-`t_6` base through affine couplings), which the theorem does not address. The result therefore governs neither return contract as implemented. Part 2 is also loose: over a solid cone the integral already diverges for `α_new ≤ (ν_0 + 2)/4`, the complement of Part 1, but the theorem states only `α_new ≤ (ν_0 + 1)/4`.
- *Theorem 3* is the Jiang et al. Hodge decomposition plus linear algebra on `K_K`. It proves nothing about OOD detection: there is no result that an out-of-distribution input produces nonzero holonomy. The MSE reduction it guarantees is 0.45% in Task 5 (8.507 → 8.469).

No statement in the paper bounds the error of a Tier-1 output conditional on passing the gate. L139 notes that conditioning on the gate "can induce selection bias" and leaves it there. For a paper titled "Certified", that is the theorem a referee will look for.

Action: demote Theorem 2(1) and 2(3) to remarks with citations; restate Theorem 1 for `q_φ` under an explicit tail assumption on the flow, and tighten Part 2; rename the section (it currently promises "Theoretical Guarantees" and "formal guarantees", L75–77); either prove a gate-conditional error statement or say that the certificate is a heuristic diagnostic.

### M6. Experiment 2 is mostly in-distribution, and the Laplace comparison is selectively reported (L343–357, Table 6)

- *"Six unseen model edits", "zero-shot".* The training sampler (`bench_gpu_exp2.py:341–352`) draws likelihood family from all four, prior family from all three, `p ∈ {2,3,4,5,6,8}`, prior scale in `[0.25, 2.5]`, likelihood scale in `[0.5, 2]`. Edits (a), (b), (d), (e) are ordinary points of that distribution (edit (a) sits on the boundary `τ = 2.5`). Only (f), held-out `p = 7`, and the outliers in (c) are outside it. The labels "Prior swap" and "Lik swap" describe a swap relative to nothing the network was restricted to.
- *"5 independent test datasets per edit".* Each edit uses one hand-picked `θ*` plus `N(0, 0.15²)` jitter (`:810`). The datasets are not draws from the prior, and five jittered copies of one parameter give little coverage.
- *Laplace latency is omitted.* `exp2_pcpfn_edits.csv` records `laplace_ms` of 6.2–13.1 across the six edits: faster than Aegis on (a), (b), (c), (e) (6.2–7.7 ms vs 8.4–11.3 ms), slower on (d) and (f) (12.8 and 13.1 ms vs 9.1 and 10.5 ms), and needing no 216.7 s pretraining. Table 6 shows latency for Aegis, CFM-retrain and NUTS only. Laplace is also more accurate on (a) and (b). The paper's 229x and 580x ratios are against the two slow baselines.
- *Edit (d) is a strawman.* A Laplace approximation with an `ε = 10⁻⁶` smoothed `ℓ1` prior has Hessian entries of order `10⁶` at the kink; `|Δ log Z| = 7.95` measures the smoothing constant. The paper says so (L343, L357) but still includes (d) in the cross-edit Laplace mean (0.0224; 0.0109 without it).
- RMSE differences of 0.002–0.004 on edits (b), (c), (e) are at the scale of the NUTS reference's Monte Carlo error, and no standard errors appear in the text although the CSV has them.

Action: describe (a)–(e) as in-distribution program draws; evaluate on prior-sampled parameters; add Laplace latency to Table 6; drop (d) from the Laplace mean or use a proper baseline; print standard errors.

### M7. Layer 3: narrow scope, heuristic rule, and a calibration claim the table contradicts (L176–190, L302–318, L398)

- *Scope.* The `η`-amortization identity holds only for additive Gaussian noise with known, parameter-free `σ`. The calibrator also needs `f_t(θ̂_0)`, the simulator's mean function, and `σ²` (eq. `ar1-hac`). The abstract and L58 present Layer 3 as general "self-healing" for amortized inference. Calling noise inflation "simulation-based Gaussian coarsening" also borrows more from Miller and Dunson than is delivered: their power posterior is an approximation to a relative-entropy coarsening.
- *L398: "Scalar tempering provides calibrated uncertainty under misspecification."* Table 4 joint coverage under misspecification is 92%, 64%, 100%, 72%. None is calibrated; R3 over-covers at median `η = 0.049` (a twentyfold variance inflation), R2 and R4 under-cover. The headline "82.0%" is the average of over- and under-coverage and equals none of the four regimes.
- *R4 gets worse in RMSE* (0.643 → 0.705), which the paper reports. Together with R3, the method is widening intervals; "self-healing" and "repairing" overstate that.
- *The rule is hand-built.* Clip at ±0.88, bandwidth 6, half-variance floor, the factor 4 in eq. `eta-star`: no derivation, no sensitivity analysis, and no statement that they were fixed before R1–R4 were seen.
- *"Exact" finite-sample control.* The order-statistic gate gives a conservative marginal bound (≤ 5% averaged over calibration draws), correctly derived. The supporting evidence is 2/50 false alarms, whose 95% interval is roughly 0.5–14%. "Exact" (L186, L315) should be "conservative, marginal".
- *"Oracle GB"* is exact HMC at Aegis's own `η̂*`. It checks the flow's approximation of the tempered target. It is not an oracle for the choice of `η`, and the column name suggests it is.

Action: state the Gaussian-noise scope in the abstract; delete or reverse the "calibrated" sentence; report per-regime coverage in the abstract in place of the average; add a sensitivity table for the constants; add a competing learning-rate rule (e.g. the `η̂_trace` or `η̂_LHW` already implemented in `calibrator.py`) as a baseline.

### M8. Task 5 and the suite as a whole lack uncertainty quantification; the headline comparison picks the weakest baseline (L322–339, Table 5, abstract)

- Every result in the paper is one training seed. Task 5 has 100 test datasets per condition and reports no intervals. Differences such as Hybrid 0.985 vs Summary-MMD 0.976 (M6), or Hodge accuracy 69% vs Softmax 63% (standard error about 4.7 points each), are not resolved at this sample size. L337 says "exceeding".
- The abstract's "from 100% and 29% down to 4% and 1%" compares Softmax with no usable flag against Aegis Hybrid. It mixes two effects: the pairwise model is less confident to begin with (raw 32% and 16%), and the flag. Table 5 shows Summary-MMD alone gives 9% on M6 at no pairwise cost, Evidential gives 0% on M6 and 6% on shift, and holonomy alone gives 0% on shift.
- The "prespecified primary" Hybrid rule is worse than holonomy alone on shift (AUC 0.950 vs 0.975; TPR at 5% FPR 72% vs 91%; flag rate 62% vs 82%). The paper says "trading off slightly". A 19-point TPR drop is not slight. Prespecification is asserted in a JSON field written by the benchmark itself; there is no registration, and round-1 review notes show the Task 5 calibration splits were revised after results were seen. Describe it as the chosen rule.
- Hybrid evaluates two networks (pairwise graph plus Softmax embedding, about 60k parameters). Baselines get 30k. L324 notes this in a parenthesis; the "matched budget" language around it should go.
- ID accuracy is 69% against a Bayes oracle of 80%. The classifiers being audited are weak, which limits what the OOD results mean.
- Condition D (single-edge faults, AUROC 0.9998) is an injected synthetic fault of the form the matched filter is derived for. It confirms the algebra, not a use case.

Action: at least five training seeds for Tasks 1–5 with intervals; bootstrap intervals on all AUCs and rates; put the Summary-MMD and Evidential numbers next to the Softmax ones wherever the 100% → 4% claim appears.

## Minor Issues

1. **Condition E value.** L339 and L399 give `max |ΔH| = 7.77e-16`. The archive has `6.661338147750939e-16` (`exp1_gauntlet.json`, `exp1_colab.log`). The string `7.77e-16` occurs nowhere in `results/`.
2. **Dataset 38.** L298 and L396 give `SW1 = 0.111704`, excess `0.001704`. The archive has `0.11177585759` (excess 0.001776) in both the JSON and `task3_local_sbc.csv`.
3. **L105, "only under exact amortization".** Exact amortization is sufficient for `E_{q_φ}[p_new/q_0] = Z_new/Z_0`, not necessary. Write "under" or "in general only under".
4. **L129.** "virtually no draws from `q_0` land near +9": the draws come from `q_φ(·|y)`, not `q_0`. The collapse is because the posterior approximation has no mass near +9.
5. **Theorem 1 proof, Part 2 (L126).** The lower bound mixes `(1 + θ²)` and `(1 + θ²/(ν_0 s_0²))` factors. They are comparable up to a constant, but the constant should appear.
6. **Theorem 2 proof (L153).** "yet collapses at most as `q(S)/p(S)² → 0`" is hard to parse. State the inequality: ESS fraction ≤ `q(S)/p(S)²`.
7. **L167.** With `τ_ess = 0.15` and `M ≥ 1,000`, the condition `ESS_eff ≥ min(150, 0.5M)` is implied by the fraction test. Say when it binds or remove it.
8. **L162, "guaranteeing exact scale equivariance".** Floating-point normalization gives equivariance to rounding error. Drop "exact".
9. **Task 3 speed claim (L298).** "108x faster" than a NUTS configuration that fails on 39 of 50 datasets is not a meaningful speed comparison. Table 1 also lists that NUTS run under "Reference (NUTS/Exact)"; the reference is the quadrature grid.
10. **Failure cutoff 0.11.** No justification is given. From the records: at 0.10 the counts are 26 → 1, at 0.08 they are 29 → 4, at 0.06 they are 40 → 11. The direction is robust; report the sweep.
11. **Task 5 reference accuracy.** The `M_4` evidence reference differs by up to 0.101 nats between budgets (L322). The claimed MSE and MAE reductions (0.038 and 0.005) are smaller than that reference error on edges touching `M_4`.
12. **Table 2 stress row.** "0/1" accepted and "0%" ESS use a different denominator from the `x/5` rows above. Label it.
13. **MDN PSIS-LOO.** `r = 0.458`, MAE 2.03 nats on a 0.9-nat range means the estimate is uninformative, and it is biased low on all 12 settings. The paper says "noisier". Either remove the feature from the abstract's list of capabilities or call it unusable in its current form.
14. **L255.** The `q_0`-reference flow's raw W1 of 0.2848 is against the `N(0,I)` posterior, a different target. It is labelled correctly, but as the "Layer 1 Raw" row of Table 7 it reads as an ablation. It is not one.
15. **Abstract.** 502 words, 30-plus numbers, two status strings. Venues cap at 150–250. Status strings (16 occurrences in the manuscript, including inside Theorem 2 and Algorithm 1) and function names belong in an appendix or the README.
16. **Front matter.** `venue: "Working Preprint"`; the AI disclosure names assistant models. Check both against target-venue policy.
17. **Prose and AI tells.** Specific patterns to remove:
    - *Intensifiers.* "exact" 80 times, "strictly" 23, "explicit(ly)" 15, "directly" 12, "zero-" compounds 21. Examples: "strictly separate return contracts", "set strictly to `None`", "strictly held out", "strictly stratified", "exact same".
    - *Branding.* "Self-Healing", "Aegis", "The Global SBC Illusion", "gauntlet", "leak-free", "hallucination" in field names. "Self-healing" in particular claims a repair that Table 4 does not show.
    - *Emphasis.* Thirteen bold-wrapped numbers and frequent mid-sentence italics ("*never*", "*both*", "*all `6/6` escalated datasets pass*").
    - *Defensive parentheticals written to a reviewer*, e.g. L278 "(the archived benchmark CSV logged the raw ungated diagnostic `-269.0121` prior to our return-contract update ...)", L343 on which two runs finished at which gradient norm, L364 "no metrics are copied across unrelated experiments". These read as responses to earlier review rounds and should move to a changelog.
    - *Stock framing.* "summarize three concrete findings", "show four results", "frame the latency comparison strictly by exact workload", "Sharp accuracy gains", "exact-indistinguishable", "lifts ... sharply".
    - *Sentence length.* L257, L277, L298, L343 and L357 are single paragraphs of 200–400 words with nested parentheses. Split them and move per-dataset detail to tables.
    - *Title and subtitle* stack seven technical nouns. Shorten.

## Verified Strengths

- **Proofs check out as stated.** Theorem 1: the integrability exponent, the threshold `α_new > (ν_0 + 2)/4`, and the 1D reduction `ν_new > ν_0/2` with logarithmic divergence at equality. Theorem 2(1): PIT and rank uniformity, and `TV = 1 − ε`. Theorem 2(2): the Cauchy–Schwarz bound and `1 + Var ≤ B`. Theorem 3: I verified `DᵀD = K·I − BBᵀ` entry by entry for all three shared-vertex orientations, `L⁺` and `P_grad = BBᵀ/K` on `K_K`, the kernel characterisation, the bridge condition, the matched-filter equality case, the cosine bound `1/(K−2)`, and the `K_3` tie at `(1/3, 1/3, 1/3)`.
- **The order-statistic gate is derived correctly.** `k = ⌈401 × 0.975⌉ = 391`, giving per-channel error `1 − 391/401 = 2.49% ≤ 2.5%`. The paper correctly declines to claim the same guarantee for Task 5's stratified cutoffs.
- **Numbers trace to the archive.** Apart from Minor 1–2, every figure I checked matches: Task 1 means, medians, tier counts and the 265x ratio; Task 2A/2B summaries, the 54/60 and 46/60 counts and per-prior rows; Task 3 strata, crosstab, AUCs, Tier-2 diagnostics and quadrature checks; Task 4 per-regime values and the four-regime averages (84.1/82.0, 60.2/20.0, 61.4/22.0); Task 5 detector table; Experiment 2 means (RMSE 0.0066, `|Δ log Z|` 0.0094, 229x, 580x) and the mirror-mode shift of −0.6938 nats; sbibm table entries and the `slcp` / `bernoulli_glm` subgroup means.
- **Honest negative results.** The paper reports the mirror-mode blind spot with a measured `−log 2` evidence error, the NUTS reference failing 39/50 in Task 3, R4's RMSE getting worse, the near-useless MDN-LOO, the tied AUCs in Task 3, and the `K_3` localisation failure. Few submissions do this.
- **Return contracts are separated cleanly.** The distinction between tractable-likelihood weights and prior-ratio weights, the statement that the latter never yields `log Z_new`, and the observation that tempering cannot be done by prior-ratio reweighting are all correct and useful.
- **Edge-case handling in the diagnostic code is careful** and tested: nonfinite vs zero-mass weights, the sparse-tail guard against smoothing away a dominant particle, and refusal paths. All 17 tests pass.
- **Reproducibility.** Raw logs, parsed JSON, tidy CSVs, generated tables and the exact benchmark scripts are all in the paper directory, which is what made this audit possible.
