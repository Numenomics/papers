# Review: "Exact-Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization" (Paper 08)

Reviewer: Claude Fable 5.2, adversarial top-venue review (JMLR / NeurIPS / JRSS-B standard).
Date: 2026-12-06.
Scope: `manuscript/main.typ` (343 lines), `code/python/`, `results/*.csv|json`, `results/tables/*.typ`.

## Verdict: Major Revision

The implementation is careful and almost every number in the manuscript reproduces from the archived CSV/JSON files.
The paper is still not acceptable at a top venue, for three reasons.

1. The headline d = 202 results were produced by an older version of the code than the one the manuscript describes. The manuscript states that the two versions make identical decisions. The archived data and a rerun show that they do not.
2. The evidence does not support the central claims. Polishing changes nothing on four of seven benchmarks and gives no significant gain on the real-data benchmark. NUTS is more accurate on every benchmark where polishing is active. The IMH fallback made the estimate worse in every run where it fired.
3. Two baselines are not credible (Pathfinder, "Unpolished INLA"), the natural competitors are missing (R-INLA, TMB, `aghq`, Stan embedded Laplace), and the sample size M differs by target and is never stated.

What I did: read the whole manuscript; recomputed every quoted ratio and mean from `bench_summary.csv`, `bench_runs.csv`, `bench_results.json` and `colab_sota_nuts.csv`; read the sampler, the star coloring, the IMH gate, the Stein CV and the benchmark harness; fuzz-tested the star-coloring recovery on 3,000 random graphs; reran `Poisson GLMM (d=202)` seed 0 with the current code.
I did not rerun the full benchmark or the Colab comparison.

---

## Major Issues

### M1. The d = 202 headline numbers come from superseded code, and the manuscript says otherwise

Line 131 says the joint gate (IMH when k̂ ≥ 0.7, or when k̂ ≥ 0.5 and ESS/M < 0.05) preserves "identical trigger decisions across all seven archived benchmarks". This is false.

- `bench_runs.csv`, `poisson_glmm_d202`, Polished INLA, seed 0: `pareto_k = 0.6589`, `ess_ratio = 0.0186`, `imh_triggered = 0`. The gate in `polished_inla.py:1577-1594` fires on these values (0.659 ≥ 0.5 and 0.0186 < 0.05).
- `colab_sota_nuts.csv`, same target and seed: `pareto_k = 0.65891` (identical to five digits), `imh_triggered = 1`, error 0.114.
- My rerun of this target and seed with the current `polished_inla.py` and the harness settings (M = 1536, M₁ = 96): k̂ = 0.65891, `imh_triggered = True`, IMH acceptance 0.279, min ESS 6.19, `imh_max_rhat` = 1.29, mean z-error 0.114, 51,677 evaluations, 27.3 s. The archive has no fallback, error 0.043, 27,430 evaluations and 13.4 s for the same seed.
- File times agree: `results/bench_*.csv|json` were written at 13:01, `polished_inla.py` was last modified at 16:14. The archived seed-2 run also has `imh_max_rhat = null`, so it predates the four-chain fallback of line 132.

Consequences:

- Line 323 attributes "IMH on 2/3 seeds" to "the 2-vCPU VM". The k̂ values are identical on both machines. The cause is the code revision, not the hardware.
- Under the algorithm the paper describes, the d = 202 result is 2/3 fallbacks and a mean z-error of 0.080 (the Colab row), not 1/3 and 0.059. The improvement over Unpolished INLA is 2.9x, not 4.0x. Evaluations rise to about 43k (2.4x fewer than NUTS, not 3.0x), and wall time rises with them.
- Affected text: abstract (line 17), Table 1 caption (line 245), Fig. 2 caption (line 255), lines 262, 264, 270, 275, 331, 339, and `tab_main_benchmark.typ`, `tab_op_counts.typ`, `tab_partition_diagnostics.typ`.

Action: rerun the complete local benchmark with the released code, regenerate all tables and figures, and delete the "identical trigger decisions" sentence. Record a code hash in `bench_results.json` so this cannot recur.

### M2. The IMH fallback has no supporting evidence, and the evidence there is goes against it

The fallback is presented as a safety mechanism (abstract, lines 50, 130-132, Theorem 4, conclusion). The archive contains three fallback runs, all on d = 202:

| Run | k̂ | Error without IMH (same seed) | Error with IMH | IMH min ESS |
|---|---|---|---|---|
| local seed 2 (old code, 1 chain) | 0.850 | not archived | 0.103 | 87 of 1536 |
| Colab seed 0 (4 chains) | 0.659 | 0.043 (Stein), 0.104 (raw PSIS) | 0.114 | 6.2 of 1536 |
| Colab seed 2 (4 chains) | 0.850 | not archived | 0.096 | 15.1 of 1536 |

On the one seed where both estimates exist, the fallback raised the error from 0.043 to 0.114. A minimum ESS of 6 across four chains of 384 steps, with split-R̂ of 1.29 in my rerun, is a failed run, not a rescue. The manuscript reports none of this: `imh_max_rhat`, acceptance rate and chain ESS appear in no table.

There is also a theoretical mismatch that the paper does not mention. IMH is uniformly ergodic only when w = p̃/q is bounded (Mengersen and Tweedie, 1996). When w is unbounded the chain is not even geometrically ergodic and sticks at high-weight states. A large k̂ is evidence of exactly that regime. The fallback therefore switches to IMH in the case where IMH is known to behave worst, with the same proposal that just failed. Theorem 4 (invariance) is correct but says nothing about this. The chains also discard no burn-in after a start that is only approximately from p (line 203 concedes the start).

Action: either remove the fallback from the contribution list, or show that it helps. That needs paired comparisons (PSIS/Stein estimate against IMH estimate on the same pool) over many seeds and targets, reported R̂ and ESS for every fallback run, and a statement of the ergodicity condition. The title of Theorem 4 should drop "k-hat-Gated"; the gate plays no role in the statement or proof.

### M3. The evidence does not support the claims made for polishing, and weight degeneracy in d_x is missing from the limitations

- On four of seven targets (Linear-Gaussian, both Eight Schools, BLR) the Polished and Unpolished rows in `bench_summary.csv` are identical in every accuracy, log Ẑ, k̂ and ESS field. The conditional is Gaussian, so polishing is a no-op by Theorem 3. These targets test a 1-D or 2-D importance sampler over θ, not the paper's contribution. The manuscript should say so in plain words.
- On Linespots, the only real-data target, polishing gives no measurable gain: 0.035 ± 0.007 (Stein) against 0.038 ± 0.007 unpolished, raw polished PSIS is worse at 0.041, and on seed 2 polished (0.0356) loses to unpolished (0.0326). The reference itself has RMS standardized MCSE 0.019 and maximum 0.028, so differences of 0.003 to 0.008 cannot be resolved. Line 304 calls this "improving over Unpolished INLA".
- NUTS is more accurate on every target where polishing is active: d = 42, 0.026 against 0.044; d = 202, 0.021 against 0.059 (0.080 under current code); Linespots, 0.030 against 0.035. The abstract reports only the speed side of these comparisons.
- Three seeds cannot carry the quoted ratios. For log Z at d = 42 the claim "cuts |Δ log Z| by 1.6x" compares 0.047 ± 0.039 with 0.075 ± 0.003; on seed 1 the polished error (0.085) exceeds the unpolished one (0.079). Polishing here trades a small stable bias for a tenfold larger spread.
- "Eliminates Unpolished INLA's inner-Laplace bias" (Fig. 1 caption, line 250) and "removes both outer quadrature error and inner Laplace bias" (lines 15, 50, 125) are statements about an estimator's expectation. The observed errors after polishing are still 2 to 4 times those of NUTS.
- "Scales to d = 202" (lines 48, 331, 339) is not what the data show. At d = 202 all three seeds have k̂ between 0.62 and 0.85 and Kish ESS of 29, 184 and 87 out of 1536. At d = 42 the ESS fraction is 0.17 to 0.39. This is the expected behaviour: log w is a sum of d_x per-coordinate Laplace remainders, so its variance grows linearly in d_x and ESS falls exponentially. One shared χ² scale for a 201-dimensional t₈ component cannot defend against independent per-coordinate deviations. This is the main limitation of the method and Section 5 does not list it. The paper cites Shun and McCullagh (1995) for the same effect in the introduction.

Action: at least 20 to 30 seeds with confidence intervals and paired tests; an ESS-against-d_x curve on the Poisson family (for example d_x = 10, 20, 40, 80, 160, 320); a limitations paragraph on weight degeneracy; and accuracy comparisons with NUTS stated next to every speed comparison.

### M4. Speed claims: the framing in the abstract and conclusion is not supported by the paper's own second experiment

- The local runs take 2 to 26 s and include JIT compilation. BlackJAX BLR needs 4.6 s for 71k gradients of a 6-D model, which is almost all compilation. "1.9x to 3.5x faster than BlackJAX NUTS" therefore mostly compares two XLA compile times plus an arbitrary NUTS budget (4 × (500 + 500), chains under `vmap`, which forces every chain to the deepest tree at each step on CPU).
- The Colab section shows compiled NUTS sampling 5 to 40 times faster than Polished INLA once compiled (d = 42: 0.25 s against 9.72 s) with equal or better accuracy on four of six targets. The abstract and conclusion do not mention this experiment at all. They should.
- Stan compilation is paid once per model and cached across data sets and sessions. JAX JIT is paid in every process. "Single-shot cold start" is a legitimate use case, but it is narrow and the text should say that it favours the JIT method.
- Timing spread is large and the ratios are quoted without it. NUTS at d = 42 is 12.5 ± 5.9 s because seed 0 took 19.3 s and the others 9.4 s and 8.8 s. Without seed 0 the ratio is 2.6x, not 3.3x.
- Line 266 says Polished INLA "uses 3.0x to 18.8x fewer total evaluations than NUTS across all seven benchmarks". For d = 42 the ratio is 71.5k / 27.0k = 2.6x. The lower bound is wrong.
- "Total evaluations" adds log-density calls, gradients and HVPs as if they cost the same. A forward-over-reverse HVP costs about two gradients. On Linespots 75% of the count is HVPs; in gradient equivalents the advantage is about 3.4x, not 6.0x, and at d = 202 about 2x, not 3.0x. Report gradient-equivalent cost, or keep the three counts separate and drop the ratios.
- The Phase-0 partition step costs O(d) third-order passes (line 73) and two dense Hessians (line 92). This fixed cost should be stated beside the χ-HVP compression claims, which are per-Hessian only.

### M5. Baselines and protocol

- **Pathfinder is almost certainly misconfigured.** It has mean z-error 0.98 and k̂ = 2.5 on `blr`, a 6-D near-Gaussian regression posterior, and ESS between 2.6 and 14 of 1024 on every target. A working Pathfinder gets k̂ < 0.7 on that model. `_run_pathfinder_metered` calls `bj_pf.approximate` with default settings (30 L-BFGS iterations from N(0, 0.3²) starts in the unconstrained space) and never checks convergence. "Outperforms 8-path Pathfinder by 1 to 2 orders of magnitude" (line 250) and the sentence in line 43 rest on this baseline. Fix it (more iterations, convergence check, the reference multi-path importance resampling) or remove it.
- **"Unpolished INLA" is not INLA.** It is a plain nested Gaussian approximation. R-INLA uses simplified-Laplace or variational mean corrections for the latent marginals (van Niekerk et al. 2023, cited in line 38), which target the 0.25 z-error this baseline shows on the Poisson GLMM. Rename it "nested Gaussian Laplace" and stop reading its error as INLA's error.
- **The natural competitors are absent.** The introduction positions the method against R-INLA, TMB, `aghq` and Stan's embedded Laplace. None is run. A Poisson GLMM with 40 or 200 iid effects is a textbook case for all four. Without one of them the paper cannot support "corrects inner-Laplace bias" as an advance over existing practice.
- **M is never stated and differs by target.** `run_bench.py:828-829` uses M = 1536 for the two Poisson GLMMs and 1024 elsewhere, and M₁ = 128 or 96 by dimension. The manuscript gives neither number anywhere. A method sold as black-box should run with one default, and the paper must state it.
- **Budgets are not matched.** NUTS gets 2,000 draws at min ESS 22 to 920; INLA gets 1,024 or 1,536 weighted draws at ESS 29 to 900. The NUTS runs are also short of convergence by the usual standard (max R̂ up to 1.087 at d = 202 locally, 1.08 on Colab). Either match on a target accuracy and report cost, or give an accuracy-against-cost curve for each method.
- **The partition heuristic is evaluated only on the seven models it was tuned on.** Line 70 says the `c^sym` score was added to fix Linespots. The thresholds (10⁻⁴, 1.5, k_max = 8, R = 8, the floors and clips) have no held-out test. A black-box claim needs models not used in development: random slopes, correlated or crossed effects, non-hierarchical targets, d_θ > 8, and at least one case where the heuristic picks a bad split, with the diagnostics a user would see.

### M6. "Exact" is claimed for a configuration that is not the one benchmarked, and the theory is elementary

- Theorems 1 to 4 and Proposition 1 are the consistency of self-normalized importance sampling, unbiasedness of the IS evidence estimate, the Gaussian integral, IMH detailed balance and the Stein identity. All are textbook. The proofs are correct, but "Theoretical Guarantees" for this algorithm would be statements about the partition heuristic, the weight variance as d_x grows, or the fallback. There are none.
- The execution notes (lines 163, 174, 214) concede that the default runner uses scrambled Sobol points, PSIS-smoothed weights and Stein-adjusted means, to which Theorems 1 and 2 do not apply as stated, and that Theorem 2 fails under the clipping in `_sample_mvt_qmc`. The configuration that the theorems cover (`use_qmc = False`, raw weights) appears in no benchmark. The title, the method name and about fifty uses of "exact" claim more than this.
- Theorems 1, 2 and 4 treat q(x | θ) as a fixed density. In the code it is defined by the output of a damped Newton solver with a step cap, six halvings and an iteration limit (`eval_batch`). The construction is still valid because the same computed x*(θ) and H(θ) are used to draw and to evaluate, and each draw's iteration depends only on its own θ. The paper should state this as an assumption: x*(θ) and L(θ) are deterministic measurable functions of θ given the frozen Phase-1 state. Non-converged solves are neither counted nor reported.
- Line 96 claims the weights "remain mathematically exact even if a near-zero off-diagonal were thresholded". This is true only in the sense that any finite SPD matrix gives a valid proposal. With a missing edge the compressed recovery is not the Hessian with one entry dropped: the missing value is added into other recovered entries, including diagonals. Then g(θ) is no longer the Laplace marginal, Theorem 3 no longer holds, and the proposal can be poor. Say this, and report a periodic dense check during sampling, not only the Phase-1 check.
- The sparsity probe uses two nearby points. Structure that depends on the region of θ or x (branches, `where`, saturating links) can be missed, and the abstract's "exact wherever the frozen graph contains all nonzero edges" gives the user no way to know.

---

## Minor Issues

Numerical and reporting:

1. Fig. 2 caption (line 255): "remains below the k = 0.5 finite-variance threshold on six of seven targets". Only the seed means do. `Poisson GLMM (d=42)` seed 1 has k̂ = 0.542. Centered Eight Schools has k̂ of -1.05, -0.85 and +0.30, an across-seed SD of 0.72 that deserves a comment.
2. BridgeStan parity is "≤ 9.3e-10" in line 310 and "≤ 9.4e-10" in the Table caption (line 315). The archived maximum is 9.313e-10. That value is exactly 2⁻³⁰ for both log-density and gradient on `blr`, while every other model agrees to 10⁻¹³. This points to a float32-rounded constant in the BLR data path. Find it.
3. `colab_sota_nuts.json` carries parity entries for three targets that belong to other papers (`gmm_4mode_10d`, `neals_funnel_10d`, `oscillator_12d_kappa1e6`). Strip them from the paper-local file.
4. Line 258: the centered and non-centered log Ẑ "agree to 0.00005 nats". I confirm the means differ by 4.6e-5, but each mean has a standard error near 0.002. The agreement to that precision is chance; state agreement within Monte Carlo error.
5. The Colab INLA accuracy cells for five targets are bit-identical to the local ones (same seeds, deterministic CPU arithmetic). Say so, or readers will take them for independent replications.
6. Line 301: "20.5% off-diagonal density". A K₄ of fixed effects fully coupled to 8 language and 32 project intercepts, with each project coupled to its language, gives 198 edges and 20.9%. Explain the four missing edges or correct the figure.
7. The two tables and the Colab experiment use different NUTS budgets (500/500 against 400/600). State why.
8. The Linespots reference is itself BlackJAX NUTS. Mention that this favours the NUTS rows.
9. Line 264: "Stein control variates reduce empirical mean error across all four unconstrained targets". At d = 202 the seed-2 value is an IMH mean with no Stein adjustment, so the 0.094 to 0.059 average mixes estimators. Linespots (0.041 to 0.035, SD 0.006 to 0.007) is within noise.
10. No tests of Stein CV without self-normalized PSIS weights, of the mixture weights (0.70/0.30, α = 0.15, ν, scale factors) or of R = 8 probes. These constants need an ablation or a sensitivity statement.

Mathematical and methodological:

11. Line 78 does not say what happens when more than k_max scores pass the threshold and no gap reaches log 1.5. The code (`_spectral_gap_select`) then takes the top 8. On any non-Gaussian GLMM every latent coordinate passes the 10⁻⁴ threshold, so this branch decides the partition. Describe it.
12. Line 80: "If A and B or d ≤ 2" needs brackets.
13. Lines 90 and 93-95 use χ both for the star chromatic number (a graph invariant) and for the number of colours the greedy heuristic returns. They coincide on the seven benchmarks (cliques give matching lower bounds) but not in general. Use separate symbols.
14. Line 94: the direct-recovery property is Coleman and Moré (1984); cite it and Gebremedhin, Manne and Pothen, "What color is your Jacobian?" (2005). TMB and CppAD already detect sparsity and compress Hessians of the random-effect block automatically. The paper presents this step as new without saying so.
15. Prior art on importance-sampling correction of a Laplace or Gaussian latent approximation is missing: Shephard and Pitt (1997), Durbin and Koopman (1997), Richard and Zhang (2007), and TMB's importance sampler (Skaug and Fournier 2006 is cited only as a Laplace reference). Line 41 implies that no existing method corrects the inner conditional.
16. Line 82: the third test point θ = 0 is arbitrary in unconstrained coordinates and breaks the reparameterization invariance discussed in line 76.
17. Proposition 1 assumes p is continuously differentiable. The Poisson guard (-∞ for x > 700) and the Linespots guard (-∞ outside |·| ≤ 30) make the benchmark targets discontinuous. The effect is negligible; say so.
18. Line 201: the delayed-acceptance remark is unproven and not implemented (no occurrence in the code). Remove it or move it to future work.
19. Theorem 1 says "strictly positive" q, the section preamble (line 148) says q > 0 where p̃ > 0. Use one condition.
20. Line 147 announces "four mathematical properties"; five results follow.
21. Lines 225-226: say plainly that Eight Schools and BLR are sampled in unconstrained coordinates and scored in constrained ones. "Evaluated in constrained space" reads as if the sampler ran there.
22. Algorithm 1 step 6 describes a single IMH chain and the k̂ ≥ 0.7 gate. The code runs four chains and the joint gate.
23. Line 109: give the blend formula (`ess/(ess + 4 d_θ)` clipped to [0.25, 0.90]) and the fact that Sobol points are used only when d_θ ≤ 32.

Prose and remaining LLM tells:

24. The fourth abstract sentence (line 14) is about 85 words. The fifth ends in a list whose items do not share a verb ("yielding conditionally unbiased … likelihoods … , split-half Stein control variates, … diagnostics, and an … fallback"). Split both.
25. Intensifiers used as proof: "exact" and "exactly" about fifty times, "strictly proper" twelve times, "genuinely" three times (lines 98, 101, 177), "automatically", "directly", "explicitly". Cut all that do not change the meaning. "Unlogged" should be "untransformed" or simply Ẑ.
26. Noun stacks: "outer-loop active-set vectorized damped Newton inner solver" (four occurrences), "dual global-and-diagonal third-order curvature-coupling heuristics", "Star-Colored Sparse Polished INLA".
27. Hype in headings and labels: "Uncontended Cross-Engine Comparison: Compiled SOTA NUTS vs. Polished INLA" (line 307), "state-of-the-art" (line 309), "severe" (line 260), "fails" (line 262), "eliminates" (line 250), "beats" (lines 250, 258).
28. Patch-note layering in lines 130-132: three consecutive sentences each amend the previous one ("Whenever…", "To guard against… the reference implementation further enforces…", "When triggered, the fallback splits…"). Write the gate and the fallback once. "Phase 1" is used throughout with no Phase 0 or Phase 2 defined.
29. Defensive parentheticals that answer earlier reviewers inside the method text: "(no Jacobian mismatch)", "(rather than guessing)", "(not a balance-weighted mixture, so results are specific to this implementation and do not generalize…)", "rather than being silently zeroed". Move the content to a protocol table.
30. Numbers are set in code font with ASCII operators (`4.5x`, `+/-`, `<=`). Use ×, ± and ≤ in text type. Line 233 says "1.0k + fit" and the Table 1 caption says "1.0 + fit".
31. Line 43: "systematically miss hierarchical funnel tails, yielding k̂ ≫ 0.7" is a universal claim supported by one questionable baseline (M5). Soften or cite.
32. Section 3's italic run-in paragraphs ("*Execution note.*", "*Numerical and practical scope.*", "*Invariance vs. stationarity.*", "*Finite-sample scope.*") are longer than the theorems they qualify. Fold them into one "Scope of the guarantees" subsection.

---

## Verified Strengths

- **Arithmetic fidelity.** Apart from the items above, every number I checked in the abstract, Section 4 and the captions reproduces from the archive: all Table 1 and Table 4 cells, the 13.1x / 18.8x / 6.0x evaluation ratios, the 1.9x to 3.5x wall-time range, the 5.8x and 4.0x error ratios (for the archived run), the cold-start totals and the "five of six" count in the Colab section, the Linespots reference diagnostics, and the quadrature convergence figures. The 5/6 cold-start result at d = 202 is reported straight, including that both compiled engines win there.
- **Star-coloring recovery is correct.** The property claimed in line 94 follows from the no-bichromatic-P₄ condition. `_build_sparse_recovery_plan` checks it per edge and raises on violation. My fuzz test (3,000 random graphs, 4 to 29 vertices, density 0.03 to 0.6) found no violation and exact recovery of every random symmetric matrix on the pattern.
- **Proofs are correct as stated.** Theorems 1 to 4 and Proposition 1 hold under their hypotheses. The Sobol sampler preserves one-point marginals (scrambled points, multinomial component counts, prefix truncation), matching the hypothesis of Theorem 2 apart from the disclosed clipping.
- **Proposal densities are implemented correctly.** The θ mixture, the Gaussian and Gaussian-plus-t conditional densities, the handling of -∞ target values against non-finite proposal values, and log Ẑ computed from the diagnostic pool on both branches all match the text.
- **Reference values are well validated.** Quadrature references are refined at three resolutions with reported differences; the BridgeStan parity check before timing is good practice.
- **Several caveats are already disclosed:** Jensen bias of log Ẑ, the IID standard-error formula under QMC, the half-Cauchy constant convention, the incompatibility of Kish ESS and autocorrelation ESS, uninstrumented Pathfinder fit cost, and the warm-against-cold split in the Colab table.
- **The idea is worth a paper.** Automatic (θ, x) discovery from third-order structure, with exact joint weights as a diagnostic for the nested approximation, is useful if the evidence in M1 to M5 is supplied.
