# Review: "Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo" (Paper 11)

Reviewer: Claude Fable 5.2 (adversarial top-venue review, JMLR / NeurIPS / JRSS-B standard)
Date: 2026-12-06
Reviewed: `manuscript/main.typ` (391 lines, commit `b509f3c`), `results/*.csv`, `results/*.json`, `results/tables/*.typ`, `code/python/bench_colab_gpu.py`, `code/python/bench_osf_megascale.py`

## Verdict: Major Revision

The mathematics is correct as stated, and the numbers in the manuscript match the result files almost without exception. I found no fabricated or mistranscribed figure.

The paper still does not clear a top-venue bar, for three reasons:

1. The headline comparisons omit the baselines that decide whether the method is useful: vmapped multi-chain HMC at the same batch width, an independence sampler on the same Laplace fit, and a precomputed affine draft.
2. The abstract, introduction, discussion and conclusion describe a six-benchmark paper whose best scheduling gain is 1.58x. Section 4.6 then reports a seventh benchmark with 3.38x, won by the schedule the rest of the paper advises against.
3. Several "validations" are algebraic identities or are conditioned on the quantity they claim to predict, and the convergence gate is looser than the reference the paper cites for it.

The theory is sound but thin. Lemma 1, Theorem 1 and Proposition 1 restate known results (surrogate-trajectory HMC, prefetching replay correctness, state-dependent proposals needing a Hastings correction). Theorem 2 is a tail-sum identity plus a cost model. The contribution therefore rests on the empirical section, which is where the problems are.

What I could not verify:
- I did not rerun any GPU benchmark.
- `pytest` is not installed in this environment, so the `float64` unit-test claims (`0.00e+00` coupling, L171, L351) are unverified by me.
- I did not re-render the figures. Figure captions were checked against the CSVs only.
- Three in-text numbers have no counterpart in the CSVs I read: the in-scan costs "~0.044 ms" (L280) and "~0.12 ms" (L299), and "92.4% post-warmup draft agreement" on the Poisson GLMM (L294).

---

## Major Issues

### M1. The decisive baseline is missing: batched chains at the same batch width (L33, L258, L292–302, L373)

All four chains of every sampler are run one after another, each as its own compiled call (`bench_colab_gpu.py` L1650–1665 for NUTS, L1866–1876 for the surrogate family). `total_4chain_warm_s` is four times the single-chain time plus setup. The Bulk-ESS/s figures divide pooled ESS by that sequential total.

No GPU practitioner runs HMC chains sequentially. The paper's own microbenchmark shows why. In `roofline.csv`, `vmap(value_and_grad)` on `logreg_100k_d128` costs 0.449 ms at B = 1 and 1.088 ms at B = 31 (12.8x per-evaluation efficiency). From those two numbers:

| Configuration on `logreg_100k_d128` | Aggregate transitions/s | Source |
|---|---|---|
| Binary-Tree D = 5, one chain | about 5,330 | measured (1,750 / 0.328 s) |
| Exact HMC, L = 5, 31 vmapped chains | about 5,700 | my estimate: 31 / (5 × 1.088 ms) |
| Serial Surrogate HMC, 31 vmapped chains | about 33,000 | my estimate: 31 per tree-sized batch (0.924 ms) |

With the measured ESS per draw (0.445 for HMC, 0.603 for Tree), 31 vmapped exact-HMC chains reach roughly 2,000 Bulk-ESS/s against Tree's 2,571. The "15.7x over tuned HMC" in the abstract compares a 31-wide batched sampler with an unbatched one. These estimates use standalone dispatch timings and need to be measured, but they are large enough that the headline cannot stand without them.

The paper's defence is single-chain latency (L33, L373). That defence does not fit the reported metric. Multi-chain Bulk-ESS/s is a throughput metric. The surrogate chains also have no adaptation, so their "warmup" is 350 burn-in steps from starts 0.5 to 1.5 Laplace SDs away from the MAP. The latency case is asserted but never demonstrated.

Required:
- Add vmapped C-chain exact HMC, NUTS and Serial Surrogate HMC at C = 31 (and C = 8) to Table 2 and to the OSF table.
- Report a latency metric separately (wall time to a fixed R-hat or ESS target from dispersed starts) if latency is the claim.
- State in the abstract that the baselines are single unbatched chains.

### M2. Every experiment uses a quadratic surrogate, which makes two cheaper alternatives available and untested (L35, L63, L261–266, L377)

All six benchmarks and the OSF run use a Laplace surrogate (`_make_laplace_surrogate`, L893–903). For a quadratic surrogate:

**(a) The L-step leapfrog is a fixed affine map.** `(q_L, p_L) = A^L (q − μ, p)` with `A` known after Phase 1. One 2d × 2d matrix-vector product replaces 16 sequential ones. The implementation instead runs 12 to 16 sequential d × d matvecs per draft. From the K-sweep in `scaling.csv` I estimate the draft at about 0.10 ms of the 0.29 ms serial step on `logreg`, and about 0.084 ms of 0.122 ms (roughly 70%) on `curved_student_t`. Drafting is the term that binds the break-even condition (Eq. 6) and that sinks Linear-Lookahead. A precomputed draft would change every Factor-2 number, the Poisson 0.91x result, and the Tree-versus-Linear ranking.

**(b) The proposal is a Gaussian autoregressive kernel.** Surrogate HMC on a quadratic is `q' = μ + A_qq (q − μ) + A_qp p`. The Hamiltonian framing adds nothing in any reported experiment. The natural competitor is independence Metropolis-Hastings (or importance sampling with Pareto smoothing) using the same Laplace Gaussian. Its proposals do not depend on the current state, so B batched evaluations verify B transitions with no speculation and no waste, against log2(B + 1) for the tree. In the regime where the paper's method works (acceptance 0.90 to 0.96 on `logreg`, `poisson_glmm`, OSF), this baseline is likely to dominate. Where it would fail (`curved`, MLP, 8-Schools), the proposed method is slow or unresolved too.

**(c) Dense preconditioning is free and unused.** The surrogate already multiplies by the dense `H_MAP` at every leapfrog step, yet all samplers use `M⁻¹ = diag(H_MAP)⁻¹`. On OSF the surrogate methods accept 96% of proposals but reach a pooled minimum bulk ESS of only 291 to 312 from 5,600 draws (about 5%), with a preconditioned condition number of 77.5. Covertype fails the gate for the same reason, which the paper concedes (L377). A Cholesky mass matrix from `H_MAP` costs nothing extra and should be given to every sampler.

Required: add (a), (b) and (c) as baselines or ablations. Also test at least one non-quadratic frozen surrogate, or restrict the claims at L35, L63 and L377 to Laplace surrogates.

### M3. The front and back matter contradict Section 4.6 (L12, L46, L371, L381, L387 versus L355–367)

Section 4.6 (OSF, N = 1,152,000) was added without updating the rest of the paper.

- The abstract, contribution list and conclusion say "6 benchmarks" and give the scheduling gain as "peaking at 1.58x" and "up to 1.58x". Section 4.6 reports 3.38x for Linear-Lookahead and 2.05x for Binary-Tree.
- The abstract gives Linear-Lookahead as "0.30x to 1.31x". The paper's best result (3.38x, 112.76x over NUTS) belongs to Linear-Lookahead.
- The practical rule (L381) tells readers to deploy Binary-Tree and to "consider Linear-Lookahead (K = 8) only when" agreement is high. On the only million-row target, Linear wins by 1.64x.
- L364 says the table "confirms both theoretical scaling predictions". No prediction was registered. Section 4.6 reports no in-kernel batch latencies and no crossover `q*` for OSF, so "Consistent with Theorem 2" (L365) is post hoc. From the reported times I get roughly 3.8 ms per Tree batch and 3.3 ms per Linear batch, hence a crossover near q ≈ 0.80. The paper should compute and report this.
- Delayed Acceptance is silently dropped ("five samplers", L364). The surrogate step size (0.14, L = 16) is copied from `logreg` and is not stated.
- The z-tests in the OSF table use the timed NUTS run as the reference. Sections 4.1 to 4.5 use an independent reference run. The caption says so; the text at L367 should too.

Required: rewrite the abstract, contributions, discussion and conclusion so that they describe the paper that now exists, including the fact that the ranking of the two schedules reverses with N.

### M4. Two of the three "validations" of Theorem 2 are not validations (L12, L332–334, L387)

**Survival identity.** `Pool tau` and `1 + Σ Ŝ_j` are computed from the same batch counts. Their agreement to 2 × 10⁻¹⁵ is an arithmetic identity on one sample. It confirms that the counters are consistent. It says nothing about the chain. The abstract and conclusion present it as an empirical finding ("confirms the batch-weighted prefix-survival identity to floating-point precision on every row").

**Cost-model transfer.** The "held-out" prediction is the geometric formula evaluated at the agreement rate measured on the held-out run, divided by the baseline batch latency. I confirmed this from `surrogate_stress.csv`: 5.7888 / 2.1605 ms = 2,679 steps/s at η = 0.025. The only thing transferred is the assumption that a statically compiled kernel has a batch time independent of the surrogate. That is true by construction, and it is still off by 3.9% to 7.1% in one direction. The Tree "prediction" is the calibration value itself (5,406.2 on every row). The manuscript words this carefully ("conditional on measured held-out agreement"), but "validates end-to-end batch-cost predictions" (L44) and "validates ... within 5.9% median error" (L12, L387) claim more than was done.

**Crossover.** Both predicted crossings (q* = 0.956 and 0.937) lie above the highest measured agreement (0.909). The paper says so. The consequence is that Part 3 of Theorem 2 is never tested in Section 4.4. The OSF run is the only place where Linear beats Tree, and there no prediction is made (see M3).

Required:
- Describe the identity check as an implementation consistency check and remove it from the abstract.
- Predict throughput from a short pilot's agreement rate, then test on a separate run.
- Include at least one perturbation level above q*. A better-than-Laplace surrogate, or the OSF target, would do.

### M5. The convergence gate is looser than the cited standard, and one headline claim depends on it (L12, L258, L300, L349)

The gate is R-hat < 1.02 and pooled minimum bulk ESS ≥ 100. Vehtari et al. (2021), cited for the diagnostics, recommend R-hat < 1.01 and bulk and tail ESS above 100 per chain (400 for four chains).

- `curved_student_t` passes at R-hat 1.0167 to 1.0176 with bulk ESS 229 to 232 and tail ESS 82 to 83 for the three coupled surrogate samplers. Timed NUTS on `covtype` fails at 1.0201. The threshold sits between the two.
- Under the cited standard, `curved_student_t` is unresolved. That removes the claim of "recovering skewed non-Gaussian posteriors despite biased Laplace surrogates" (L12) and leaves two resolved large-N targets out of four.
- The paper has no tail-ESS gate, yet Table 5 reports tail ESS 82 to 83 beside a "max |z| = 2.09" pass.
- The z-test pass rule (at least 90% of coordinates under 2.5 and maximum under 4.5; code L806) is not stated in the manuscript. `covtype` Linear "passes" with max |z| = 3.51 and R-hat 1.32, which shows the test has little power at these ESS values.
- The `covtype` reference itself has R-hat 1.013.
- "Dispersed starts" are `w_MAP + s · sd_MAP · ξ` with s set per target to 1.5, 1.2, 1.0, 1.2, 1.0 and 0.5 (code L1022–1507). The manuscript does not report these values. A scale of 0.5 to 1.5 marginal Laplace SDs is not overdispersed, so R-hat has reduced power to detect non-convergence.

Required: adopt the cited thresholds or justify the looser ones in advance; report the per-target dispersion scales; run `curved_student_t` and `covtype` long enough to pass the standard gate, or reclassify them.

### M6. Surrogate hyperparameters are hand-set per target, undisclosed, and charged zero tuning time (L268–271)

The surrogate step size is a hard-coded constant per target: 0.14, 0.22, 0.095, 0.14, 0.12, 0.22 (CSV column `tuned_step_size`; code L1020 and following). `L_draft` is 16, 14 or 12. `tune_warm_ms` and `tune_cold_ms` are 0.0 for all four surrogate samplers. The manuscript gives `L_draft` but never states the step sizes or how either value was chosen. The CSV column name suggests tuning that did not happen inside the timed protocol.

The exact baselines are treated differently:
- They are charged 0.03 to 3.3 s of warm tuning.
- HMC's step size is clipped at 0.55, and the clip binds on two targets at 91% and 98% acceptance (disclosed, L270). The baseline is under-tuned exactly where it is compared on ESS/s.
- HMC's trajectory length comes from a heuristic, not a search (disclosed).

Required: state the step sizes and the selection procedure; either tune the surrogate step size inside the timed protocol or charge the offline search; remove the binding clips or show they do not matter.

### M7. "Exact" is not delivered in the arithmetic that was benchmarked (title, L12, L171, L351, L379)

All timed runs are `float32`. Remark 1 notes that at |log p̃| ≈ 10⁵ one ULP is about 8 × 10⁻³. On OSF, |log p̃| is several times 10⁵, so one ULP is about 0.03 to 0.06 nats. The paper does not report this value. Every accept/reject decision therefore uses a log-ratio with rounding noise of that order. This is a perturbed Metropolis-Hastings kernel, with consequences beyond "occasional threshold flips".

- Table 5 shows the coupled trajectories decorrelate completely: maximum coordinate differences of 0.39 to 1.98 and first flips as early as step 18. Theorem 1's pathwise coupling does not describe the benchmarked sampler.
- Agreement with NUTS is tested only by z-tests at ESS 230 to 3,400. At ESS around 300, a bias of 0.1 posterior SD is within two MCSE.
- The remedy the paper recommends (MAP-centred log-likelihood differences, or `float64`) is not implemented or timed.

Required: implement centred differences `ℓ(q) − ℓ(w_MAP)` accumulated per observation, or run one large-N target in `float64`, and report cost and flag agreement. Otherwise qualify "Exact" in the title and abstract as a real-arithmetic property.

### M8. The Roofline motivation is not supported by the paper's own control (L31, L277–280)

Table 1 attributes 8.6x to 21.4x batching "efficiency" to amortised memory bandwidth. The N = 8 control (`eight_schools_ncp`) shows 29.6x at B = 31 and 116.8x at B = 127 in the same table, with a B = 1 time of 0.094 ms and no data to read. That is fixed dispatch cost. For `curved_student_t`, B = 1 costs 0.118 ms, of which about 0.09 ms is the same fixed cost. A 12.8 MB matrix at 320 GB/s needs 0.04 ms.

Other problems with the microbenchmark:
- It is one pass of 40 iterations with no replicates.
- B = 31 is padded to 32, so B = 31 and B = 32 run the same GEMM. The timings agree on `logreg` (0.691 versus 0.689 ms) but differ by 17% on `curved_student_t` (0.273 versus 0.234 ms) and 40% on `poisson_glmm` (0.566 versus 0.403 ms). The quoted three-digit ratios sit on noise of that size.
- On `eight_schools`, value-and-gradient at B = 63 (0.110 ms) is faster than log-density alone (0.134 ms).
- The "4 MB L2 cache" figure for the T4 and the ratios built on it (12.8x, 69.1x) have no source.

The paper concedes that standalone timings overstate in-scan cost (L280) but keeps the 8.6x to 21.4x range in the introduction as the motivating fact. Required: replace Table 1 with in-scan latencies and replicate SDs, subtract the N = 8 dispatch floor, and drop the cache-size ratios or cite a source.

---

## Minor Issues

**Mathematics**

1. **Theorem 2, Parts 2 and 3, are a model, not a theorem (L193–207).** The statement contains "modeled to first order by ≈". The "if and only if" conditions are rearrangements inside that model. Demote them to a cost model or proposition and keep the tail-sum identity as the theorem.
2. **Batch-start stationarity is assumed, not shown (L193, L213).** The Linear batch-start chain is an embedded chain at stopping times. Its stationary law is not π, because batch starts over-represent states that follow a mismatch. `E[τ]` and `S_j` in Eq. 4 are expectations under that law, while the measured all-step match rate is under π. State this and either prove existence or cite a renewal argument.
3. **Proposition 1, Part 1 (L232, L241).** The proof holds θ fixed at the start state for all four leapfrog steps. The statement ("as a function of the current state q inside Eq. 2") can be read as reselecting at every step. Say which. The counterexample is correct (I checked A² = −I). It is degenerate: the kernel on q ≥ 0 is the identity. Say that too.
4. **Proposition 1, Part 2, and Lemma 1, Part 1,** are standard. Cite them as known, and stop listing "sufficiency of two-phase freezing" as a contribution (L45).
5. **Sufficient condition in Theorem 2, Part 3 (L207).** For D = 5 and K = 16 it gives q < 0.533 against a true crossover of 0.956. Note that the bound is loose.
6. **Notation collisions.**
   - `q` is both position and match probability. Eq. 3 (L178) defines `q_k` by conditioning on `q_k`.
   - `K` is kinetic energy and lookahead width.
   - `d` is dimension and tree level.
   - `D` is depth and the Jacobian operator.
   - `S` is survival probability, speedup and Parareal sweep count.
   - `B` is batch size, a measurable set and a batch count.
7. **Algorithm 1 uses `jax.lax.while_loop` in the code (L217–219).** Novelty item 2 (L64) calls both kernels "static". Only the tree kernel is.
8. **The O(Kd) / O(Dd) PRNG memory point is stated four times** (L12, L64, L116, L139). It is a property of any counter-based PRNG, and the tree stores O(2^D d) proposals anyway.
9. **Fig. 4 caption (L341).** "Exact quadratic mean w_MAP + H⁻¹ g_MAP" implies the MAP gradient is not zero, that is, the fixed 10-step Newton fit did not converge. Report the gradient norm at the fit (0.035 on OSF) and say that the surrogate keeps the linear term.

**Empirical fidelity and fairness**

10. **Delayed Acceptance versus Lemma 1 (L298, L335).** DA acceptance exceeds Serial Surrogate on four of six main targets (`covtype` 0.663 versus 0.651; `curved` 0.583 versus 0.561; MLP; 8-Schools 0.077 versus 0.063). The text cites only `logreg` as "consistent with Lemma 1". DA uses a different three-way key split (code L113), so its chain is independent of the serial one and all these gaps are sampling noise, including the `logreg` one. Report all six or none. Note also that DA cannot screen here, because the surrogate energy error is near zero and Stage 1 passes 97% to 99% of proposals. It is a weak comparator by construction.
11. **The Linear kernel carries bookkeeping the other kernels do not.** Survival counters, match flags and conditional scatter writes into the full chain buffer all sit inside the timed loop (code L217–300). On `eight_schools` a Linear batch costs about 0.58 ms against 8 × 0.044 ms = 0.35 ms for the eight serial steps it replaces. The "10.6x faster than Linear" (L302) and the 0.30x on `curved` (L294) partly measure this. Time an uninstrumented Linear kernel.
12. **Differences inside timing noise are reported as findings.**
    - Scaling on `curved`: Tree at "1.04x, 1.07x, 1.04x" with a "peak at D = 4" (L316, Fig. 2 caption). The across-chain SD is 13% to 15% of the mean with three chains (`scaling.csv`: 0.138 ± 0.020 s).
    - `eight_schools`: "0.088 s vs 0.077 s" (L302). The serial SD is 0.026 s.
13. **The abstract's Bulk-ESS/s sentence is selective (L12).** It gives "up to 15.7x ... than tuned HMC" for the three resolved targets. On the third (`curved`), Tree reaches 294 against HMC's 808, which is 0.36x. The body says this (L300). The abstract should give the range.
14. **Cold timings reverse Factor 2 and are not in the abstract.** Cold four-chain totals on `logreg`: Tree 17.19 s, Serial Surrogate 14.13 s, Linear 13.63 s. Compilation is about 13 times the warm Tree sampling time at this run length. One sentence in the abstract should say that the scheduling gain is a warm-kernel result.
15. **All timings come from a single session** on a shared Colab T4. The ± values are across chains inside one session. Repeat across sessions.
16. **"Mega-Scale Real-World" (L355).** The OSF archive is the output table of a simulation study. It is a large dataset. Calling it real-world overstates.
17. **Parareal HMC** is described as a route (L78) and never measured. Say so or cut it.
18. **Predictive-probability prefetching** (Strid; Angelino et al.) allocates nodes by predicted acceptance and interpolates between the two schedules studied here. Only the two extremes are compared. Add it or list it as a limitation.

**Prose and remaining LLM tells**

19. **The abstract is 474 words in one paragraph with more than 20 numeric ranges.** Cut it to about 200 words and four numbers.
20. **Revision history leaks into the text.** Readers have not seen the earlier drafts these phrases answer:
    - "repaired smooth unclipped" (L302, L377)
    - "Removing the artificial ESS cap reveals" (L298)
    - "uncapped" (8 times)
    - "exact *unclipped*" (L264, L266)
    - "real NVIDIA Tesla T4 GPU" (L258)
    - "rather than reusing timed draws" (L258)
21. **Defensive parentheticals written for reviewers.** Examples: "(sufficient (not necessary))" (L233); "(distinct from measured zero divergences on BlackJAX)" (L271); "(not independent GEMM threshold flips)" (Table 5 caption); "(which holds for i.i.d. matches ..., not automatically from a constant marginal acceptance rate)" (L188). Move the content into plain sentences or delete it.
22. **Word inflation.** "Exact" or "exactly" appears 151 times, "strictly" 13 times, "pure parallel-in-time" 11 times. Examples to cut: "strictly proper Bayesian Bernoulli logistic regression", "treated strictly as", "exact same full post-warmup batches".
23. **Code identifiers and raw variable dumps in prose.** Examples: `Serial Surr`, `unres.`, `0.00e+00`, `bulk_ess_min = 8,011.5`, `1st Diff/Flip`, `log_prob_batch`, `cuda:0`. Use words in the text and keep identifiers for the tables.
24. **126 bold spans.** Mid-sentence bolding of numbers (L295, L316, L333–334, L357, L365–366) reads as sales emphasis. Bolded title-case run-in heads with colons open every list item.
25. **Title-case lists as theorem and section titles.** "Exact Invariance with Zero Exact Integration Gradients and Peskun Ordering over Delayed Acceptance"; "Surrogate Degradation Stress Test, Prefix Survival, and Cost-Model Validation"; "Mega-Scale Real-World Validation". Shorten them.
26. **Stock triads and list-of-credentials sentences.** "unresolved, non-convex, and small-N boundaries" appears three times. L387 opens with five stacked qualifiers before the verb. L46 is a 90-word sentence listing protocol features.
27. **Loose verbs.** "We verify exact detailed balance" (L12, L43) for a proved lemma. "Our analysis verifies" (L385). "@tab:osf-megascale confirms both theoretical scaling predictions" (L364). "validate all three parts of Theorem 2" (L332; see M4). "1.97x to 4.15x longer" (L31) means 1.97 to 4.15 times as long.
28. **Jargon as texture.** "serial GDDR6 memory round-trips" (L33); "cuBLAS tile alignment" (L271); "anti-symplectic momentum flip" (three times).
29. **Results bullets** (L298–302) run 120 to 180 words each with nested parentheses. Split them, and move per-target numbers that are already in Table 2 out of the prose.

---

## Verified Strengths

1. **Numerical fidelity is high.** I recomputed the following from the CSV and JSON files and found no mismatch.
   - Roofline ranges: 1.97x to 4.15x, 8.6x to 15.7x, 15.2x to 21.4x.
   - All Factor-1 and Factor-2 ranges, the eight-row combined ranges, and the warm and cold totals with their ratios (1.85x, 4.97x, 8.06x, 9.19x).
   - Bulk-ESS/s ratios: 15.7x, 20.3x, 1.66x, 15.0x, 19.2x, 1.58x.
   - Every scaling number in Section 4.3.
   - Stress test: all `Pool tau` values and geometric errors; transfer error 5.9% median and 7.1% maximum (recomputed row by row); crossovers q* = 0.956 and 0.937 (solved independently); the 7.8x, 10.9x and 1.57x ratios.
   - Fig. 4: 0.56 SD and 0.38 MCSE.
   - Proposition 1 ablation: z = −18.64.
   - Every OSF ratio.
2. **The proofs are correct.**
   - Lemma 1: leapfrog reversibility, the involution argument, DA detailed balance, the identity min(1,x)·min(1,y) = min(1, x, y, xy), and the strictness condition all check.
   - Theorem 1: both inductions are sound, including horizon truncation and level-shared draws.
   - Theorem 2, Part 1: correct.
   - Proposition 1: the matrix computation and the flux argument are right.
3. **The code matches the algorithms.** The tree kernel implements Algorithm 2 with heap indexing and level-shared draws. The linear kernel commits through the first mismatch as specified. All samplers draw randomness inside the timed kernel through `fold_in`, so the three coupled samplers consume identical draws.
4. **Cold costs are charged evenly.** The exact baselines are charged cold Phase 1, tuning and compilation on the same basis as the surrogate samplers. I reconstructed the cold totals from their components.
5. **The two-factor decomposition is the right design.** It shows that most of the speedup over HMC and NUTS (5.9x to 8.5x and 19.7x to 56.4x) comes from the surrogate kernel, and that scheduling adds 0.91x to 1.58x on the six-benchmark suite. The paper says this plainly in Section 5.
6. **Failures are reported.** The paper includes the MLP and 8-Schools controls; `covtype` is gated out of the ESS displays; Poisson is reported at 0.91x; the Linear slowdowns are shown; the `float32` flag-difference audit, the extrapolated crossovers, and HMC's 2.7x ESS/s advantage on `curved_student_t` are all stated.
7. **Reproducibility artefacts are good.** The repository holds per-chain draws and flag archives with hashes, the run log, environment versions (JAX 0.11.1, BlackJAX 1.7.1, Tesla T4, confirmed in `colab_t4_run.log`), and R-generated tables that match the CSVs.
8. **The related-work section credits its sources accurately.** It attributes the full tree to Brockwell, level-shared draws and approximate-path prefetching to Strid, and replay to Angelino et al., and the "novelty boundaries" paragraph is candid about what is inherited.
