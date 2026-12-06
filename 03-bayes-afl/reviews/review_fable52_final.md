# Review of Paper 03: "Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference"

Reviewer: Claude Fable 5.2 (adversarial review at JMLR / NeurIPS / JRSS-B standard)
Date: 2026-12-06
Manuscript: `manuscript/main.typ` (383 lines). Line references below are to that file.

## Verdict: Major Revision

The reported numbers match the stored results almost everywhere, and the three core propositions are correct.
The problem is what the numbers are evidence of.
Four of the paper's headline claims are not supported by its own code and results:

1. Most cross-library "silent failures" are on targets the authors wrote by hand, not targets the fuzzer found.
2. Two of the four cross-library suites have no solvability evidence, and the stored results that contradict solvability are not reported.
3. The MCMC failures depend on an initialisation that breaks the precondition of $\hat R$, and the SMC and Pathfinder failures are scored against diagnostics that are either home-made or fit to floating-point noise.
4. Delta-shrinking does not preserve the failure, so most "shrunk counterexamples" are no longer counterexamples.

None of this needs new theory. It needs re-scoped claims, a few controls, and replicate seeds.

### What I checked and how

- I recomputed every count and rate in the abstract, Sections 4.2 to 4.9, and Tables 1 to 8 from `results/*.csv` and `results/*.json`.
- I read `code/python/bayes_afl.py`, `run_bench.py`, `run_sota_posteriordb.py` and the relevant parts of `run_hier_fuzz.py` against the manuscript's description of each procedure.
- I read the installed BlackJAX 1.7.1 source for `smc/base.py` and `smc/tempered.py` to check how the returned weights relate to the returned particles.
- I ran two small checks of my own (script not saved in the repository): a null calibration of `evaluate_against_exact` on the ten frozen panel targets (200 exact i.i.d. replicates each at N = 340, 400, 1600), and a `PlanarPinch` round-trip sweep over bias.
- I did not rerun any benchmark campaign. I did not verify bibliography entries against external sources.

---

## Major Issues

### M1. Sixty-five of the 115 blinded cross-library runs use hand-written targets, presented as fuzzer findings

`build_oracle_solvable_redteam`, `build_hierarchical_latent_class_suite` and `build_stress_redteam_suite` (`run_sota_posteriordb.py` L912 to L1148) construct the `os_*`, `stan_*_lc_*` and `rt_*` targets from literal means, weights and warp parameters. No fuzzing campaign produced them.

The manuscript calls these "four blinded Bayes-AFL suites" (L336) and "red-team targets". The abstract reports "14/20 (70%) runs fail silently on oracle-solvable red-team targets" and "6/15 (40%)" without saying the targets are hand-built. The conclusion says of Bayes-AFL that "it finds ... a 5-for-5 simultaneous silent failure in 4D" (L380).

That 5-for-5 target, `rt_0_deep_valley_4d`, is a two-component Gaussian mixture with no warps: weights (0.70, 0.30), component standard deviations 0.50 and 0.35, centres about 5.2 apart. `rt_1_hidden_pocket_6d`, `os_0_gauss_3d` and `os_1_gauss_4d` are also warp-free mixtures.

Only Section 4.9 admits, in passing, that the hierarchical latent-class targets were "hand-built" (L365).

**Action.** State the provenance of every suite in the abstract, Section 4.8 and the table captions. Do not attribute hand-built targets to Bayes-AFL. Either report only the frozen fuzzed panel (6/50 silent) as the fuzzer's cross-library result, or run the fuzzer directly against BlackJAX and NumPyro.

### M2. The paper's own solvability requirement is not met for two suites, and contradicting results are omitted

The introduction says a fuzzer without a solvability filter "will game the objective by synthesizing ... universally intractable targets" (L34). The cross-library evidence then does the following.

- **Stress suite (30 runs, 21 silent, including the 5-for-5).** Targets pass Red Hygiene only. No oracle gate is run and no solver in the paper is shown to solve any of them. No tested sampler reaches an accuracy pass on any of the six targets (0/30).
- **Hierarchical latent-class suite (15 runs, 6 silent).** `results/sota_posteriordb.json` → `hierarchical_confirm` stores a 1,024-particle SMC check for all three targets. The manuscript reports only the favourable one (`stan_corr_logit_lc_4d`, $e = 0.173$, L355). The other two are:
  - `stan_pcgf_lc_4d`: $e = 0.294$, TVD $= 0.212$, $\hat k = 0.614$. This is a flagged failure.
  - `stan_horseshoe_lc_5d`: $e = 0.544$, TVD $= 0.299$, $\hat k = 0.000$. The "oracle" itself fails silently.

  No solver anywhere in the results gets below $e = 0.46$ on `stan_horseshoe_lc_5d`. Its two "silent failures" are therefore failures on a target with no solvability witness.
- **Oracle-solvable suite.** The admitting rule is "either orientation passes" at $\tau_{orc} = 0.35$. For `os_2_funnel_3d` the unblinded witness scores 0.314, above $\tau_{err}$, and all five tested samplers fail it ($e \ge 0.77$).
- **3D campaign.** Three of the 18 accepted witnesses score in $[0.25, 0.35]$ (disclosed, L240). Two of those three are witnessed by `pathfinder_is` (0.3153 and 0.2508). That is Diagonal Laplace IS, the same algorithm as BayesSort Gen-1's Stage 1, which had just failed on the target. A fresh run of the failing algorithm that still fails $\tau_{err}$ is not a solvability witness.

**Action.** Gate every suite, report every stored confirmation result, and count only targets with a witness below $\tau_{err}$ from a solver family different from the one under test. Under that rule the 3D headline is 15/96 against 6/96.

### M3. The MCMC silent failures follow from the initialisation, and seed dependence is not measured

Split-$\hat R$ is defined for chains started from points overdispersed relative to the target. Neither MCMC setup does this.

- **Internal Local HMC.** All four chains start at the same scouted mode plus $0.15\,\mathcal N(0, I)$ jitter (`bayes_afl.py` L1451 to L1452, called with `scout["modes"][0]` in `run_bench.py` L145 to L148). The run is 65 warmup and 85 sampling iterations per chain with 8 leapfrog steps. The manuscript says only "Local HMC (4 chains, diagonal mass preconditioning)" (L219). With this setup $\hat R$ cannot see a second mode by construction.
- **BlackJAX and NumPyro NUTS.** Four chains start from $\mathcal N(0, I)$ (`run_sota_posteriordb.py` L1168). Before blinding, the hand-built targets put the majority mode at the origin and the minority mode 4 to 5.4 units away with scale 0.22 to 0.40. Blinding shifts by $1.5\,\mathcal N(0, I)$. All chains therefore start in or near the majority basin.
- **Other solvers get more information.** BlackJAX SMC starts from $\mathcal N(0, 2.5^2 I)$, the 1,024-particle check from $\mathcal N(0, 4^2 I)$, internal Tempered SMC from a mixture with 65% of its mass at 12 scouted modes, and Gen-3 from a multi-start probe.

That chains started in one basin report $\hat R \approx 1$ on a separated mixture is a textbook result, and the manuscript cites it (L28). The experiments reproduce it. They do not show a new failure class.

The results also show the outcome is a property of the seed, not the target. `ce_0` and `ce_1` are the same unblinded density under different rotations:

| Solver | `ce_0` | `ce_1` |
|---|---|---|
| BlackJAX NUTS (diag) | flagged pass ($\hat R = 1.53$) | silent fail ($\hat R = 1.006$) |
| BlackJAX NUTS (dense) | flagged pass | flagged fail |
| Local HMC | silent fail | flagged fail |
| BlackJAX MPF | flagged fail | silent fail |

The abstract's lead example is `ce_1`. Every (solver, target) cell in the paper is one run.

**Action.** Describe the initialisation of every solver in the manuscript. Add an initialisation-scale sweep for NUTS (for example 1, 2.5 and 5 times the identity) and at least 20 replicate seeds per cell with interval estimates. Report silent-failure probability per target, not a single outcome.

### M4. The SMC and Pathfinder diagnostics are inconsistent, and some values are numerical noise

- **Pathfinder $\hat k$ is fit to rounding error when weights are uniform.** `pareto_khat` returns 0 only if centred log-weights are within $10^{-12}$ absolute (`bayes_afl.py` L55). Six Multi-Path Pathfinder runs have ESS ratio 1.000 (weights uniform to display precision) and report $\hat k$ = 8.52 (`ce_0`), 0.08 (`ce_1`), 3.02 (`os_0`), 5.69 (`os_1`), 0.00 (`rt_0`) and 0.82 (`rt_1`). For `rt_1` the BlackJAX estimator in the `k_hat_bj` column returns `inf`. These values decide the label: `ce_1` and `rt_0` are "silent", the other four "flagged". The MPF rows of Tables 6 and 7, the `ce_1` MPF example in L353 and the MPF leg of the 5-for-5 are therefore arbitrary.
- **Standalone Tempered SMC and Gen-3 are scored by different rules.** Gen-3 is charged the worst $\hat k$ over all tempering stages. Standalone `run_tempered_smc` is called with the default `track_max_khat=False` (`run_bench.py` L156) and reports the final-stage value only. When the last stage resamples, `log_w` is reset to zero and $\hat k$ is exactly 0.0, which is what the results show for `ce_0`, `ce_2`, `ce_3` and `ce_4`. The "Strict Pass" columns of Tables 2 and 3 are not comparable between these two solvers. The sentence that $\hat k$ "remained below 0.205 across all 12 pre-resampling stages" for `ce_7` (L272) has no counterpart in `results/`.
- **Stage $\hat k$ is not a recognised SMC convergence diagnostic.** BlackJAX does not compute it. Adaptive tempering chooses each step to hit an ESS target, which keeps incremental weights well behaved by design. The manuscript half-concedes this at L357. In addition `max_stage_khat` starts at 0.0 (`run_sota_posteriordb.py` L764), so the reported value cannot be negative.
- **"Raw-IS" Pathfinder bypasses PSIS**, which is the estimator the library ships (disclosed at L334). It is not a production configuration.

**Action.** Use one stage-$\hat k$ rule for every SMC variant. Treat near-uniform weights with a relative tolerance and report $\hat k$ as "not applicable" there. Drop "production" for the SMC and raw-IS configurations, or score them with the diagnostics their users actually read (ESS trajectory, acceptance rates, PSIS $\hat k$ after smoothing).

### M5. The guided-versus-random headline is confounded and not significant, yet the abstract states it without qualification

The body is honest: the comparison "measures the combined effect of curated seeding and energy-guided mutation" and $p \approx 0.25$ (L242). The abstract, contribution 2 and Figure 1 still present 18/96 against 6/96 as the fuzzer's result.

Further evidence from the results that seeding carries the effect:

- All 18 guided solvable silent failures have $M \ge 2$ (`bench_summary.json` → `oracle_witnesses`). One of the two curated seeds is a separated bimodal mixture with weights (0.75, 0.25). Three of the six random hits are unimodal.
- In seed 2 the first hit is at iteration 3, the first mutation after the two seeds (`fuzz_trace.csv`).
- `random_program` draws 45% unimodal bases and places mixture means uniformly in $[-3.5, 3.5]^3$ with scales 0.35 to 1.35, so its components often overlap. The two arms sample different target populations.
- Random AST visits more bitmap states (26.7 against 20.7). No ablation isolates branch rarity, signature novelty, the silent margin or the oracle multiplier.

Nothing in the paper shows that coverage guidance helps. The title claims it.

**Action.** Add (a) uniform-parent mutation from the same $S_0$, (b) Random AST with $S_0$ injected, (c) one-term-removed ablations of $E(P)$, each with at least 20 seeds. Until then, remove the comparison from the abstract or attach the caveat.

### M6. Delta-shrinking does not preserve the failure, and it shows the warps are mostly irrelevant

The acceptance rule is `silent_fail or e_true >= 0.80 * orig_e` on one stochastic run, with a 3-check or 4-check cap, and the final program is never re-tested for silence (`run_bench.py` L363 to L379). The manuscript discloses the rule (L192). It does not report the consequence:

- **Frozen 3D panel.** BayesSort Gen-1, the solver the cases were found against, fails silently on 3 of 10 (`ce_0`, `ce_1`, `ce_5`), is flagged on 6, and passes strictly on `ce_7`. `ce_0` and `ce_1` are the same density. The claim "from 30% to 0%" is 3 runs on 2 distinct densities going to 0.
- **Hierarchical campaign.** Of the four shrunk targets in Table 8, none is a silent failure for any of the three solvers. Gen-1 passes `hce_0` strictly. The abstract nevertheless pairs "discovers 9/72 ... silent failures" with "delta-shrinks deformation intensity by 48.9%". L374 says the targets "expose complementary failure modes" and describes BlackJAX runs "caught only by 1 divergence". By Definition 1 those are flagged failures. The diagnostics worked.
- **What shrinking found.** Seven of the ten panel targets have no nonlinear warp (four `Identity`, three `OrthogonalMix` only). Five of the six cross-library silent failures on the panel are on those plain mixtures. `ce_0`, `ce_1` and `ce_2` share identical base means and weights, as do `ce_4`/`ce_5` and `ce_6`/`ce_7`, so the panel holds six distinct mixture geometries, not ten.

The honest summary of Sections 4.3 and 4.4 is that the failures come from separated minority modes in the base mixture and that the pushforward warps contribute little. The manuscript should say this. It bears directly on contribution 1.

Two smaller points. The procedure is a single greedy deletion pass followed by two scaling trials. It is not `ddmin`, which refines partitions. Proposition 4 (L184 to L190) is correct but describes a procedure the experiments do not run, under a monotonicity assumption the results contradict.

**Action.** Re-evaluate every shrunk target with replicate seeds on the original solver and report how many remain silent. Use "candidate" for those that do not. Rename the procedure. Move Proposition 4 to an appendix or delete it.

### M7. The BayesSort Gen-3 claims are in-sample, not compute-matched, and partly measured against the authors' own earlier version

- **Tuned on the test sets.** Gen-3 was hardened on the frozen counterexamples (contribution 4, L41). L325 then describes how an "uncalibrated" Gen-3 escalated all six Tier B targets and how the thresholds ($\hat k < 0.35$, $\hat k < 0.45$, $\nu = 2.5$ and $3.0$) were set so that two of them exit early. Tier B is the calibration set. "Non-fuzzed transfer evaluation" is not held-out evaluation.
- **No compute-matched baseline.** On the panel Gen-3 uses 34,232 mean evaluations against 17,966 for Tempered SMC. SMC's single silent failure is `ce_7` at $e = 0.2554$ against a threshold of 0.25. On Tier B, SMC also reaches 6/6 strict passes at 17,968 evaluations against Gen-3's 24,066. There is no SMC run at Gen-3's budget. The paper names this control as future work for the 8D experiment only (L293).
- **"8.7x to 9.7x cheaper" has the wrong comparator.** It compares calibrated Gen-3 with uncalibrated Gen-3. Local HMC passes both of those posteriors strictly at 5,252 and 5,249 evaluations, so the saving against the simplest baseline is 1.8x and 1.5x. The uncalibrated figures (25,804; 34,602; 32,934) and the "31,833" in L291 are not in `results/`.
- **Zero silent failures is partly bought with alarms.** Gen-3 raises an alarm on 4 of 10 accurate panel runs and 3 of 4 accurate hierarchical runs. A solver that always alarms has no silent failures. The paper needs the alarm rate on correct runs as a headline quantity beside the silent rate.
- **The abstract omits the 8D result.** Under direct attack Gen-3 fails silently on 4/24, the same as Gen-1 (Table 4). L291 frames this as "cutting solvable silent hits by 55.6% relative to Gen-2".
- **Table 6** compares Gen-3 at about 34,000 evaluations, tuned on this panel, with NUTS at about 18,000 under a fixed 300/400 schedule, and concludes Gen-3 is "leading every standalone production sampler" (L361).

**Action.** Freeze Gen-3, then evaluate on fresh fuzzed targets and fresh non-fuzzed models. Add compute-matched SMC and NUTS. Report alarm specificity. Put the 8D result in the abstract.

### M8. Single-run threshold classification with no uncertainty, and many calls sit on the boundary

My null check gives $e_{true}$ for exact i.i.d. draws a mean of about 0.09, a 95th percentile of about 0.15 and a maximum of 0.245 (N = 340 to 400, panel targets). Correlated MCMC draws will sit higher. Against that floor these calls are not resolvable from one run:

| Call | Value | Threshold |
|---|---|---|
| Tempered SMC "strict pass" on the Tier B funnel | $e = 0.2488$ | 0.25 |
| Tempered SMC "silent fail" on `ce_7` | $e = 0.2554$ | 0.25 |
| Gen-3 "accuracy pass" on `hce_2` | $e = 0.2414$ | 0.25 |
| Oracle witnesses | $e = 0.2508$, $0.2517$ | 0.25 |
| MPF "silent" on `ce_4` | $\hat k = 0.476$, $e = 0.295$ | 0.50, 0.25 |
| Gen-1 "flagged" on `hce_3` | $\hat k = 0.513$ | 0.50 |

Three of these rows feed headline numbers. The second gives Tempered SMC its "10% silent". The fourth counts toward 18/96. The fifth is one of the two runs that put MPF among the "4 of 5 configurations"; the other, `ce_1`, is the noise-driven case in M4.

**Action.** Replicate seeds, report the null distribution of $e_{true}$ per suite, and give intervals on every rate. With $n = 10$, 4 or 3 targets, percentages should be replaced by counts.

---

## Minor Issues

### Mathematics and definitions

1. **L115.** "All four remaining primitives have closed-form inverses." There are seven remaining primitives.
2. **Definition 1, L79.** "Flagged pass (false alarm)" is wrong for cases such as BlackJAX NUTS on `ce_0`: occupancy `[0, 400, 0, 0]`, $\hat R = 1.53$. The chains did not mix. The run passes on accuracy only because one chain in four landed in a mode of weight 0.286. The alarm is correct. Rename the category and report these lucky-allocation passes separately.
3. **Proposition 3 and the "unconditionally certifies" phrasing (L10, L158, L378).** The result is that bounded-slope maps preserve second moments. It is correct and elementary. The campaign statistics built on it are true by construction: `run_hier_fuzz.py` mutates with `hierarchical_only=True` on Gaussian bases, so "72/72 certified $q = 1$" and "9/9 retain a hierarchical warp" could not have come out otherwise.
4. **Red Hygiene never rejects anything.** Pass rate is 100% in every campaign because mutation clips to bounds first. The gate is untested as a filter. Say so, or include an unclipped arm.
5. **Mode-TVD.** Proposition 2 is correct. The quantity measures base-component responsibilities, which are modes only when components are separated. For $M = 1$ it is identically zero. "Exact" should not suggest it measures posterior error.
6. **$e_{true}$ composition.** In my null check NED is about 0.002, and a sampler that draws perfectly from the majority mode alone scores NED 0.21 to 0.24, below threshold. NED is nearly inert in the max. $e_{true}$ is in effect $\max(\text{NQE}, \text{TVD})$. Either rescale NED or drop it.
7. **Different error metrics across suites (L139).** Tier A uses NQE and latent TVD. Tier B and the static suite use $0.5 \cdot$ SWD and nearest-centroid TVD. `posteriordb` uses moment errors. One $\tau_{err} = 0.25$ is applied to all three. Rates are not comparable across suites, and the text compares them (L353).
8. **Heavy-tailed normalisation.** $\rho_Y$ is a sample second moment from 800 draws. It has infinite variance when $\nu < 4q$, for example `rt_4_sinh_skew_5d` ($t_{3.5}$, $q = 1.4$). Use a robust scale.
9. **Algorithm 1, line 8.** The code reverts to the unshrunk program when the shrunk one fails the gate, and never re-checks silence. The algorithm box should match.
10. **Definition 2 wording.** "Smooth $C^1$ bijections" mixes two regularity classes. All eight primitives are $C^\infty$. Say that.

### Numerical fidelity and reporting

11. **Undocumented baseline settings.** The manuscript omits: Local HMC 65/85 iterations and same-mode initialisation; Tempered SMC 240 particles, 2 rejuvenation moves, mode-seeded mixture reference; the 12-start scout given to every standalone solver. The code and README call Diagonal Laplace IS `pathfinder_is`.
12. **Table 6 medians.** Warmup and sampling medians are taken independently and do not sum to the total (8,150 + 11,024 against 19,387; 26,580 + 26,256 against 60,906). The "42% to 47%" warmup share (L359) is a ratio of independent medians. Compute the share per run and report its median.
13. **Static suite.** Tempered SMC was not run on it (five solvers, not six). Gen-3 fails accuracy on two of four static targets at about 34,000 evaluations. Table 1's static row is mostly "n/a" and adds nothing.
14. **$\hat k$ estimator.** The custom estimator has no prior regularisation and differs from BlackJAX's by up to 0.13 on the same weights (`os_0` SMC: 0.039 against 0.170; `os_3`: 0.255 against 0.385). The `k_hat_bj` column exists. Report whether any label changes under it.
15. **L353.** `blr` error is 0.0275 in the CSV and "0.027" in the text.
16. **Timing precision.** "77.00 seconds", "57.70 seconds", "855.19 seconds" are single wall-clock measurements. Round them. The dimensional-scaling figures are per-machine and the conclusion should not end on them.
17. **Bibliography.** I did not verify entries externally. Three recent ones should carry a DOI or arXiv identifier so readers can: `zhang2026bayesianfuzzing`, `jarma2026bayesianworkflow`, `christensen2025probtest`.

### Prose and remaining machine-writing tells

18. **Abstract (L10).** About 370 words and 40 numbers in one paragraph. Cut to the problem, the method, and three results with their caveats.
19. **Subtitle.** "Exposing and Hardening Algorithmic Silent Failures via Exact Pushforward Diffeomorphisms" stacks five terms of art. A plain subtitle would do.
20. **"Exact".** Used about 60 times, often with no content ("exact target evaluations", "exact unit direction", "exact evaluation counts"). Keep it where it distinguishes analytic from estimated quantities.
21. **"Strictly".** "Strictly passing", "sum strictly", "strictly invariant", "solves it strictly". Most can go.
22. **Formulaic caveat openers.** "Three caveats clarify" (L133), "Proposition 3 has two scope boundaries" (L168), "Two methodological caveats apply" (L242), "Two experimental-unit caveats apply" (L293), "Three limitations remain" (L378). Vary or merge them.
23. **Epithets.** "Calibrated Gen-3" appears more than ten times. "Wired into" four times. The three primitive names are listed in full four times (L10, L355, L365, L378).
24. **Sentence length.** The Gen-3 item (L222) is one sentence of about 190 words. L336 and L355 are similar. Split them, and move parameter lists to a table.
25. **Review-response residue in running text.** Parenthetical pre-emptions read as a changelog: "(rather than `blackjax.vi.multipathfinder.sample`'s PSIS-resampled estimator; ...)", "compiler reuse or VJP recomputation can alter raw kernel entries", "without guaranteeing minimality or strict failure preservation", "down from 31,833 before unimodal calibration". Move them to an implementation appendix.
26. **Implementation leakage.** `jax.effects_barrier()`, `custom_vjp`, `jax.debug.callback`, `adapt_info.info.num_integration_steps` do not belong in the main text.
27. **Overclaiming verbs.** "Eliminates" (three runs on two densities), "leading every standalone production sampler" (L361), "generalize across libraries" (L353, from 6/50 single runs), "unconditionally certifies".
28. **"Note that"** at L139, L152 and L304 can be deleted without loss.
29. **Section 5.** The conclusion restates the abstract's numbers. Use it to say what the reader should and should not conclude.

---

## Verified Strengths

1. **Numbers match the artifacts.** I reproduced from the CSV and JSON files: the 6/50, 14/20, 6/15 and 21/30 silent counts and every per-solver cell of Tables 6 and 7; all six rows of Table 2; all of Table 3 and the Gen-1/Gen-2/Gen-3 Tier B means (7,588; 14,929; 24,066); Table 4 and its per-seed counts; Table 5; the campaign statistics (18/19, 6/12, 97.2%, 70.8%, 9/9 and 11/12 backfill, bitmap and signature means and SDs); the Welch test ($t = 1.55$, df $\approx 2.2$, $p \approx 0.25$); the delta-shrinking aggregates (15→9 warps, 3.300→1.293 intensity, 0.886; 10→8, 7.14→3.65, 0.908); and the cost ratios (8.2x, 1.9x, 6.0x, 5.0x, 26.9%). The only mismatches are the unreproducible legacy figures in M4 and M7 and the rounding in minor issue 15.
2. **Propositions 1 to 3 are correct as stated.** Each primitive is a global diffeomorphism under the Definition 2 bounds. I checked the `SinhArcsinh` growth bound, the induction for the product exponent, and the $\nu > 2q$ moment condition. The $t_5$ counterexample at L168 is right. Proposition 2's unbiasedness and consistency arguments hold.
3. **`PlanarPinch` inversion is sound beyond the manuscript's check.** The manuscript tests $b = 0$ only. My sweep over $\alpha \in \{\pm 0.65, \pm 0.85\}$, 25 biases in $[-1.2, 1.2]$ and 20,001 points in $[-12, 12]$ gave a worst round-trip error of $1.8 \times 10^{-15}$.
4. **The error metric has no false positives at the null.** In 6,000 exact-sample replicates across the ten panel targets, none reached 0.25. A majority-mode-only sampler scores 0.56 to 0.62. The threshold separates the gross failures the paper cares about. The boundary cases in M8 are the exception.
5. **BlackJAX SMC is scored correctly.** In 1.7.1, `smc.base.step` resamples, moves at the previous temperature and then weights, so the final particles and weights form a valid weighted sample at $\beta = 1$. The runner uses them that way.
6. **Code matches the described procedure** for the attack fitness, silent margin, energy weight, bitmap key, Red Hygiene checks and oracle gate order and budgets. Versions stated in the manuscript match the environment.
7. **The body is candid.** It discloses $\tau_{orc} > \tau_{err}$, the non-significant comparison, the seeding confound, the pseudo-replication in the 8D campaigns, and the relaxed shrinking predicate. The fault is that the abstract, contributions and conclusion do not carry these caveats.
8. **The frozen panel is serialised losslessly** and shared by the internal and production runners, with JAX and NumPy densities agreeing to $2 \times 10^{-15}$. This is good practice and makes the audit above possible.

---

## Recommendation to the authors

The defensible paper is narrower than the one submitted. It has an exactly sampleable target grammar with a latent-space mass metric, a diagnostic-versus-error predicate, and a small frozen panel on which standard samplers with default-like initialisation report clean diagnostics while missing a mode. That is a useful testing harness.

It is not yet evidence that coverage guidance works, that the hierarchical warps matter, that shrinking isolates causes, or that BayesSort Gen-3 beats a compute-matched SMC. Each of those needs the control named above before it can be claimed.
