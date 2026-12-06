# Review: "Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Overlap-Synchronized Local Atlases"

- **Reviewer:** Claude Fable 5.2 (adversarial top-venue review, JMLR / NeurIPS / JRSS-B standard)
- **Date:** 2026-12-06
- **Reviewed:** `manuscript/main.typ` (379 lines, working tree with uncommitted edits), `results/*.csv|json`, `results/tables/*.typ`, `code/python/*.py`, and the external modules the code imports (`harlequin/shared/metrics.py`, `harlequin/shared/targets.py`, `papers/shared/python/sota_and_posteriordb.py`).
- **Method:** I re-aggregated every archived CSV independently and compared the means, SDs and per-seed values with the text and tables. I re-derived each proposition and theorem by hand. I read the code paths behind the claims I flag. I did not rerun any benchmark (no JAX environment in this session) and did not compile the Typst source.

## Verdict: **Major Revision**

The mathematics is correct as stated and the reported numbers match the archived files almost everywhere. That is not the problem. The problem is the distance between what the paper says it evaluates and what the archived runs exercise:

1. No reported result uses the overlap-synchronization machinery that the title and contribution 2 are built on.
2. The headline curved-target results come from a single ELBO-trained triangular transport map. That is a normalizing flow, in a paper that claims to be flow-free, and both analytical curved benchmarks lie inside the map family.
3. The NUTS comparisons are not cost-matched, and the Colab table leaves out the one metric that is shared with Jet-Sheaf on the funnel, where the archived numbers favour NUTS by 3x to 4.4x.

These three points change the paper's claims, not only its wording. They are fixable with new ablations, cost accounting and reframing, so I recommend major revision and not rejection.

---

## Major Issues

### M1. The overlap/sheaf machinery never acts in any reported result

**Where:** title (line 5), contribution 2 (line 41), Section 3.3 (lines 135-170), Table 3 (lines 301-304), Theorem 2 (lines 206-217).

**Evidence.** In `results/bench_results.csv`, every `jet_sheaf_pou` and `jet_sheaf_mis` row, on all six targets and all five seeds, has `n_nerve_edges = 0`, `n_nerve_triangles = 0`, `n_holonomy_splits = 0`, `n_ridge_spawns = 0`, `n_acg_tilted = 0`. In `results/sota_posteriordb.csv` all four `posteriordb` models run with `n_charts = 1`. The executed samplers reduce to three cases:

| Case | Targets | What runs |
|---|---|---|
| One affine chart | Student-t, 100D Gaussian, `blr`, `low_dim_gauss_mix` | Single-origin radial IS; `rho = 1` |
| M separated charts, no edges | both GMMs | PoU is numerically a hard assignment; the Laplacian solve returns the unary estimates |
| One curved chart | Rosenbrock, funnel, both Eight Schools | A single fitted transport map; the atlas is discarded |

Consequences:

- **Bridge ratios, the Laplacian solve, the cycle residual, ridge spawning, bridge splitting and ACG tilting have no empirical support.** The paper concedes this for the GMMs (line 283) but not for the paper as a whole.
- **PoU and MIS weights are identical in every reported row.** Theorem 2 is therefore never demonstrated, and neither is the cost trade-off in contribution 3. MIS costs 1.50 s against 0.09 s on the 4-mode GMM and 2.58 s against 0.16 s on the 8-mode GMM for the same numbers.
- **RQMC and ACG do not change the weights on four of six targets.** `jet_sheaf_pou`, `jet_sheaf_iso_pou` and `single_origin_jet` have the same ESS and `log_z_hat` to all archived digits on Student-t and the 100D Gaussian (and PoU equals Iso PoU on both GMMs), because the whitened radial profile does not depend on direction there. The only measured effect is an SWD change of about 0.02, which is within one to two seed SDs.
- **The overlap graph operates only in the `Iso PoU` control on Rosenbrock and the funnel**, with 15 edges, 20 triangles and cycle residuals of 5.0 and 3.07. That control reaches 0.8% and 9.4% ESS. The one place the synchronization runs is a place where the method fails.
- **Table 3's zeros on curved targets are hard-coded, not measured.** When the curved chart is adopted, `plan_atlas` builds a new `FrozenAtlas` with `n_ridge_spawns=0`, `n_acg_tilted=0`, `n_nerve_edges=0` (`code/python/jet_sheaf_atlas.py:1551-1555`). Whatever spawning or tilting occurred on the straight-ray atlas before it was discarded is not recorded. The caption should say so.

**Required.** Either add targets with genuinely overlapping charts where bridges, the cycle residual, spawning, ACG and the PoU-versus-MIS difference each demonstrably fire and help, with one-switch-at-a-time ablations, or cut Section 3.3 to a short description, drop "Overlap-Synchronized" from the title and contribution 2, and state plainly that these components are untested. An obvious candidate is a curved target at d > 30, where the curved gate is off and the straight-ray atlas must carry the result.

### M2. The curved chart is a normalizing flow, the benchmarks lie inside its family, and no ablation isolates the radial jets

**Where:** abstract (line 11, "without normalizing flows"), line 35 ("normalizing-flow-free architecture"), Section 3.4 (lines 172-185), results (line 306), limitations (line 370).

**(a) The claim is wrong in substance.** `Psi_k` (eq. curved_psi) is a parametric triangular diffeomorphism with a closed-form Jacobian, trained by maximizing a reparameterized ELBO over `2d + 2d(d-1)` parameters. That is a one-layer autoregressive flow, or equivalently a triangular transport map fitted by reverse KL. Related work cites none of the relevant literature: triangular transport maps for Bayesian inference, flow-based importance sampling, flow-preconditioned HMC (NeuTra), warp bridge sampling and Warp-U bridge sampling, or adaptive Student-t mixture importance sampling (AdMit, M-PMC). Warp-U in particular combines mixture-based transformations with bridge sampling and is close prior art for the paper's stated aim.

**(b) Both analytical curved benchmarks are exactly or almost exactly realizable by the family, in the natural coordinate order.** From `harlequin/shared/targets.py`:

- Rosenbrock is `x_even = 1 + z_e`, `x_odd = x_even^2 + z_o/5`. This is exactly `mu + C z + W z^2` with strictly lower-triangular `C` and `W`.
- Neal's funnel is `v = 3 z_1`, `x_i = exp(v/2) z_i`, with `v` first. This is the scale term `exp(alpha_i(z_1))`, up to the mild `tanh` saturation at `c_max = 12`.

The paper calls the `t_5` baseline "declared non-oracle" (line 257) but does not disclose that its own map family contains the exact transport for both curved benchmarks. The comparison has the same character as the Gaussian baseline on the Gaussian target, which the paper does flag. Note also that 57.9% ESS on a target the family represents exactly means the optimizer, not the family, is the limit. That deserves a sentence.

**(c) No ablation isolates the radial jets on curved targets.** The only control, `Iso PoU`, switches off curved fitting, RQMC, ACG, spawning and splitting at once (acknowledged at line 306). The missing baseline is the same fitted `Psi` with a plain Gaussian or `t_5` base and ordinary importance weights. Without it, the 83.7%, 57.9%, 76.2% and 40.5% ESS figures cannot be credited to "radial Taylor-mode collapse". They may be due entirely to the transport map. A small generic flow (for example RealNVP plus IS) at matched gradient budget is the other baseline a referee will ask for.

**Required.** Remove the flow-free claim, cite and position against the transport-map and warp-bridge literature, disclose realizability, add the map-with-Gaussian-base ablation, and add at least one curved target that is not triangular-polynomial in its given coordinates. The rotation remark at line 308 argues only that capacity is preserved under rotation. It reports no rotated-target experiment.

### M3. NUTS comparisons are not cost-matched; the conclusion drawn from them does not follow

**Where:** lines 312-328, Tables 4a/4b, the Colab table (lines 330-350), abstract and conclusion ("lower moment error than BlackJAX NUTS", and at line 376 "than NUTS and Pathfinder" with no qualifier).

**(a) Wall time is archived but left out of Tables 4a and 4b.** Three-seed means from `results/sota_posteriordb.csv`:

| Model | Jet-Sheaf wall (s) | BlackJAX NUTS wall (s) |
|---|---|---|
| `blr` (6D) | 31.1 | 8.6 |
| `low_dim_gauss_mix` (5D) | 29.8 | 11.9 |
| `eight_schools_noncentered` | 24.4 | 8.6 |
| `eight_schools_centered` | 48.7 | 8.3 |
| `neals_funnel_10d` | 33.3 | 10.3 |

The compiled engines sample in 0.19 to 0.36 s after a one-off Stan compile. The introduction's motivation is inference "in seconds" (line 29). Main-suite wall times are 62 s for the 100D Gaussian and 84 s for Rosenbrock.

**(b) Gradient-evaluation counts are never reported.** The comparison is framed as "matched N = 1,024 draws", but Jet-Sheaf's planning phase is far larger than its draw count. From the code defaults: up to 32 L-BFGS-B runs of 250 iterations, dense Hessians, a 768-draw probe, Gaussian VI at up to 2 starts x 100 iterations x 256 draws, and the curved ELBO at up to 2 bases x 180 iterations x 512 draws. My estimate from those settings is 2 x 10^5 to 3 x 10^5 gradient-equivalent evaluations on curved targets. This is an upper-bound estimate from iteration caps, not a measured count. The Colab CSV records 2.6 x 10^4 (nutpie) and 4.4 x 10^4 (CmdStan) leapfrog steps in total on `eight_schools_centered`. The paper should instrument and report the actual counts.

**(c) The "lower moment error" finding is Monte Carlo noise from short NUTS runs.** With `Min-ESS` near 100, the expected RMS z-error of a correct sampler is about `1/sqrt(100) = 0.1`. The observed NUTS values of 0.07 to 0.11 are what an unbiased short chain produces. Given Jet-Sheaf's wall time, any of the three NUTS engines would deliver one to two orders of magnitude more draws. The differences are also not significant at three seeds: 0.063 +/- 0.020 (Jet-Sheaf) against 0.071 +/- 0.034 (nutpie), 0.077 +/- 0.019 (CmdStan), 0.106 +/- 0.053 (BlackJAX). On `eight_schools_noncentered` the text says "lower than NUTS's" for 0.032 +/- 0.014 against 0.035 +/- 0.008, while `SD err` is worse (0.046 against 0.034).

**(d) NUTS is run in a configuration known to fail, with no standard remedy tried.** The settings are `target_accept = 0.8`, 250 or 400 warmup iterations, and the centered parameterization. Raising `adapt_delta` or non-centering is the textbook fix. The four-mode GMM result is an inherent property of local MCMC, not a tuning failure, yet line 328 presents all of this as "NUTS failures under standard default tuning".

**(e) Evidence baselines are missing.** For `log Z` the natural competitors are bridge sampling from NUTS draws (the paper cites `bridgesampling`), tempered SMC or AIS, and nested sampling. None is run. Pathfinder without PSIS is not a serious evidence baseline.

**Required.** Report wall time and measured gradient counts for every method in Tables 4a, 4b and the Colab table. Add an equal-cost comparison. Replace "lower moment error than NUTS" with a statement the data support. Add at least one evidence baseline.

### M4. The Colab table omits the shared metric on the funnel, and the archived values reverse a claim in the text

**Where:** lines 324, 328, table at lines 330-350; `results/colab_sota_nuts.csv`.

Line 324 claims that on `neals_funnel_10d` "Jet-Sheaf achieves lower distributional error than both BlackJAX wrappers", citing SWD 8.40 +/- 0.61 against 9.20 +/- 0.83 for BlackJAX NUTS. The Colab CSV has an `swd` column for the same target:

| Sampler | Funnel SWD (3-seed mean +/- SD) |
|---|---|
| CmdStan 2.40.0 | 1.90 +/- 0.80 |
| nutpie 0.16.11 | 2.81 +/- 0.61 |
| Jet-Sheaf (PoU) | 8.40 +/- 0.61 |
| BlackJAX NUTS | 9.20 +/- 0.83 |

For the funnel rows the Colab table prints `RMS z` and `SD err` instead of SWD. Jet-Sheaf has no archived `RMS z` or `SD err` on the funnel (those columns are NaN for analytical targets in `sota_posteriordb.csv`), so the funnel rows of the Colab table have no Jet-Sheaf counterpart at all, while the one metric that is shared is left out.

Two readings are possible. Either the two SWD figures use the same definition, and compiled NUTS beats Jet-Sheaf on the funnel by 3x to 4.4x, or the definitions differ in reference size or quantile scheme. I could not determine which, because **the script that produced `colab_sota_nuts.csv` is not in the repository**: no file contains the string `swd_asinh` except the output files themselves. The paper must report funnel SWD for all engines with a stated common definition, or explain the difference, and archive the script. The phrase "both BlackJAX wrappers" at line 324 is accurate as written but reads as selective once the compiled engines are in the paper.

A related point: the two R-hat columns are different statistics. Table 4a gives 7.12 for BlackJAX on the GMM and the Colab table gives 1.53 to 1.60 on the same target. The second is a folded rank-normalized split R-hat, according to `papers/results/colab_sota_nuts_bakeoff.md`. The paper defines neither.

### M5. Signed evidence errors show a systematic low bias on every curved target

**Where:** abstract, lines 306, 324, 326; Proposition 4.

The paper reports only `|log Z error|`. The signed values in the archives:

| Target | Runs with `log Z_hat` below truth | Signed values |
|---|---|---|
| `neals_funnel_10d` | 5 of 5 | mean -0.0136, SD 0.0100 (t = -3.0) |
| `rosenbrock_10d` | 4 of 5 | mean -0.0247 |
| `eight_schools_centered` | 3 of 3 | -0.016, -0.051, -0.151 against the -32.0045 reference |

That is 12 of 13 runs below truth. A two-sided sign test gives p = 0.003. Jensen bias at these ESS values would be of order 10^-3, so it does not explain this. The pattern is what a right-skewed weight distribution produces: the estimator is unbiased in expectation (Proposition 4) but typically low, because rare large weights carry the missing mass. This is the same defect the introduction attributes to `1/M` Pathfinder weighting (line 31). It is consistent with per-seed `khat` up to 0.88 and with the paper's own observation that seed 2 of `eight_schools_centered` has the highest Kish ESS (67.6%) and the worst error (0.151).

The abstract makes this harder to see. It gives the quadrature reference beside the non-centered estimate ("-32.010 vs. -32.004") but prints "-32.077" for the centered model with no reference, although the reference is the same number.

**Required.** Report signed errors and their sign pattern. Say in the abstract and conclusion that unbiasedness in expectation does not give typical-case accuracy on curved or unbounded targets. Test whether the weight variance is finite on `eight_schools_centered`, which lies outside Theorem 1, for example by tracking `khat` and `log Z_hat` as N grows.

### M6. Important baselines are weak or absent, and the abstract selects the comparator that loses

**Where:** lines 251-258, 363, abstract.

- **The Gaussian and `t_5` baselines use the mode-Hessian scale, which the paper's own analysis shows is wrong.** Line 35 derives the Laplace shell shift `0.5 log(1 + d/nu)`, which I verified: the radial mode sits at `r = sqrt(d)` in the scale metric, and the mode Hessian is `(nu + d)/nu` times the inverse scale. At d = 500, nu = 3 the baseline's scale is too small by a factor of about 13 in radius. The 0.1% to 0.2% ESS and `|log Z error|` up to 144 in Table 5 measure that scale error, not a limit of fixed-df mixtures. One scalar scale fit per chart, which is what the first Halley step provides, would remove most of the gap. A scale-matched `t` baseline and a baseline with df chosen from pilot draws are required.
- **"Flat Multi-Path Laplace" is not Pathfinder.** It uses Laplace covariances at converged modes, not ELBO-selected L-BFGS covariances along the path. The real BlackJAX Pathfinder reaches 10.2% ESS on Student-t against 1.6% for this stand-in. Calling it "Pathfinder-style" (line 255) is too generous.
- **Classical radial methods are cited as the direct ancestors (line 49) but not run.** Adaptive radial-based direction sampling inverts the radial CDF pointwise and would be exact on every elliptical target. The jet proposal has a built-in loss of about 10% on such targets: 89.7% on an exact Gaussian and 91.6% on an exact Student-t.
- **The abstract quotes the loser.** "89.7% ESS on a 100D ill-conditioned Gaussian (29.6% for `t_5` balance)" omits that Gaussian balance reaches 100.0% on that target. The abstract also says balance heuristics "collapse to 0.1% to 0.2% ESS" at d = 500 without limiting this to the heavy-tailed targets. On `Spiked Gauss` the DPLR Gaussian balance beats DPLR Jet-Atlas at every dimension:

| d | DPLR Gauss Balance ESS | DPLR Jet-Atlas ESS | Gauss Balance err | Jet-Atlas err |
|---|---|---|---|---|
| 100 | 75.6% | 73.2% | 0.022 | 0.014 |
| 250 | 78.2% | 72.6% | 0.009 | 0.035 |
| 500 | 82.7% | 75.8% | 0.012 | 0.048 |

  At d = 500 the balance baseline's execution time is also 6.4x lower (0.071 s against 0.457 s). Result 2 at line 363 does not mention any of this.
- **Stage 0 initialization favours Jet-Sheaf beyond what the caveat at line 312 says.** The starts are the origin plus N(0, 2^2) and N(0, 5^2) draws (`jet_sheaf_atlas.py:859-866`), not points "across [-15, 15]^d". Every benchmark target is centered within a few units of the origin. NUTS and Pathfinder get `init_scale` 0.5 to 1.5.

### M7. The high-dimensional headline hides a deteriorating diagnostic and the cost of DPLR

**Where:** line 362 (result 1), line 363 (result 2), abstract, limitations (line 371).

- **Result 1 claims the five-step solver "maintains high-d heavy-tailed radial accuracy" on the strength of 81.4% ESS. The same row of Table 5 shows mean `khat = 1.23`.** The trend for `Dense Jet-Atlas` on `Spiked t (nu=3)` is:

| d | ESS | `khat` |
|---|---|---|
| 100 | 90.7% | -1.85 |
| 250 | 90.5% | 0.36 |
| 500 | 81.4% | 1.23 |

  On `Spiked t-Mix` the `khat` sequence is -1.46, -1.23, 0.60. By the paper's own guide a value above 0.7 is unreliable. The radial fit is visibly degrading with dimension and d = 500 looks like the edge of the working range, not evidence that the method scales. The text does not mention the `khat` value.
- **DPLR's speed is bought with accuracy the abstract does not report.** At d = 500, dense against DPLR: ESS 89.5 / 81.4 / 86.8% against 75.8 / 68.4 / 77.5%, and `|log Z error|` 0.007 / 0.009 / 0.007 against 0.048 / 0.026 / 0.031, which is 3x to 7x worse. At d = 100 DPLR is slower than dense on `Spiked Gauss` (0.131 s against 0.096 s).
- **"2.54x to 3.28x faster end-to-end" is not end-to-end.** It is correct arithmetic on factor plus plan plus execution time with supplied centers. Stage 0 discovery is excluded (disclosed at line 354), and discovery dominates wall time in the main suite (61 of 62 s at d = 100). The claim "scales to 500D heavy-tailed multimodal posteriors" in the conclusion depends on being handed the mode locations.
- **`run_auto_atlas` and the `Spread` gate are never run by any archived driver** (disclosed at line 354). The 89.5% "fallback" figure is the dense run, not the dispatcher. The gate separates two families of synthetic spectra. It has not been tested on a real posterior.
- **The custom `khat` estimator is unreliable where it matters.** Table 5 prints `khat = 0.10` and `0.11` for `DPLR t_5 Balance` at d = 500, in rows with 0.2% ESS and `|log Z error|` of 3.9 to 4.9. An estimator that returns 0.1 on fully collapsed weights cannot support the "`khat = 0.27`" and "`khat = 0.08`" figures quoted at line 363. Validate the implementation against ArviZ or `loo` on the archived weights, or use the reference implementation.

---

## Minor Issues

### Mathematical statements

1. **Theorem 1, scope parenthetical (line 119).** "(... and also the benchmark Neal's funnel after writing `x = e^{v/2} z`)" misleads in two ways. The funnel satisfies the envelope in its original coordinates: I checked that the density is bounded and its tails decay faster than any polynomial. After the substitution the target is a Gaussian, which is a different density. More importantly, every archived funnel run uses a curved chart, which the theorem does not cover, as line 133 itself says. Either delete the parenthetical or say that the theorem covers only the straight-ray atlas on the funnel, which is not the configuration reported.
2. **Theorem 1, "nu >= 1" (line 119).** Every multivariate Student-t with `nu > 0` satisfies the envelope. The restriction is unexplained.
3. **Theorem 1 is qualitative.** The bound's constants grow like `exp(d S_0)` over the clamp range. "Dominates" in the abstract and conclusion should be "has bounded weights and finite variance", and the paper should say the bound carries no rate. One fact worth stating: the proposal is polynomial in `s`, so in `r` it behaves like `r^{-1} (log r)^{-(eta delta + 1)}` and has no finite positive moment. That explains the overflow remark at line 178.
4. **Proposition 4 cites Proposition 2 for normalization of `q_k` (line 223).** Proposition 2 covers only the angular factor. Normalization of the full density is the unnumbered identity at line 116, and for curved charts it also needs `Psi_k` to be a global bijection. That holds (I checked: each coordinate is affine in `z_i` with positive slope given `z_{<i}`), but it is asserted and not proved. Make both a lemma.
5. **PoU is undefined for a curved atlas.** Eq. pou uses `(mu_k, L_k)`. For curved charts the code sets `L = I`, `M = 1`, `rho = 1`. The theory section reads as if curved charts live inside the atlas, when in fact the atlas is replaced. State this in Section 3.4.
6. **Proposition 3 is trivial.** The cocycle identity is a telescoping sum of the definition, and positive-definiteness follows from adding a positive diagonal. It is correct. Call it a remark. Also state that the bridge is a one-shot plug-in at `r^0` with self-normalized pilot weights, not the iterated Meng-Wong estimator.
7. **Section 3 defines `L_k` as a lower-triangular Cholesky factor (line 57), but the DPLR factor (line 191) is a symmetric square root.** Harmless for the results; fix the definition.
8. **`Var(log w) ~ (d/2) CV^2`** (line 364) is given with no derivation or reference.
9. **Notation is overloaded.** `mu_k` is the chart origin and the Ritz values (eq. dplr). `Q_k` is the Haar rotation, the curved-chart rotation and the Lanczos basis. `k` is the chart index and the DPLR rank. `A_k` is the ACG factor and the curved scale matrix. `s` is the log-radius, `s_k` the log-scale and the Hessian-variation score. `tau` is the SAS scale, `tau_ov` and the Eight Schools scale. `c_max` is the ACG bound and the `tanh` cap. `M_k(u)` sits beside `M`.

### Numerical fidelity

10. **Speedup ratios are computed from rounded table values.** From the CSV: Rosenbrock ESS gain is 69.8x, not 72.4x. Funnel ESS gain over Gaussian balance is 35.9x, not 36.4x. Funnel `|log Z|` reduction is 30.3x, not 29.4x. Rosenbrock `|log Z|` reduction is 127.5x, not 126x (line 306).
11. **"0.02 s warmed Phase 2 execution" on the funnel (line 306) is the MIS copy's time,** which runs second on a warm cache. The PoU row is 1.56 +/- 3.44 s. Similarly, "18.25 to 19.79 s" is the range of two method means, each with a seed SD of 10 to 12 s.
12. **"Zero overhead on healthy targets" (abstract) is true only of the curved fit.** `blr` (6D, one straight chart) takes 31.1 s and `low_dim_gauss_mix` 29.8 s.
13. **`low_dim_gauss_mix` `log Z_hat = -2123.516` has no reference value,** unlike `blr` and Eight Schools. Say so.
14. **RMS z values near 0.02 to 0.03 are at the sampling floor** for about 1,000 draws scored against finite `posteriordb` reference draws. State the reference sample size and its Monte Carlo error.
15. **The funnel SWD of 8.4 to 11.2 is dominated by the extreme quantiles.** The metric interpolates quantiles "including both extremes" against 4,000 reference draws of a target whose conditional SD reaches `e^{4.5}`. The paper concedes there is no reference-versus-reference baseline (line 260). Add that baseline, or use the `asinh`-transformed SWD already computed in the Colab file.
16. **Provenance.** All three local result JSONs record `git_commit: d16c1f1`. Between that commit and the commit that added the results (b5a5945), `jet_sheaf_atlas.py` grew by about 1,900 lines (curved charts, DPLR). The results came from an uncommitted tree, and the recorded hash does not identify the code. One further two-token change to an exception list was made after the results; it is harmless.
17. **Reproducibility.** The Colab script is not archived (see M4). `run_bench.py` imports `shared.metrics` and `shared.targets` from the separate `harlequin` repository, so the paper directory is not self-contained as `README.md` says. The `Makefile` has no targets for the SOTA or high-d drivers. `README.md` still carries the old title ("Sheaf-Glued"), and the docstring of `fit_ray_sas_t` still says "2 scalar 4th-order jax.jet calls".
18. **Undisclosed Stage 0 heuristic.** Endpoints more than 25 nats below the best log-density are discarded (`jet_sheaf_atlas.py:900`). In high dimensions this can remove a broad mode with large mass. Disclose it next to the other Stage 0 constants.
19. **Bibliography.** Line 49 describes Bilodeau et al. (2024) as analysing "adaptive Bayesian quadrature". The cited paper is about adaptive (Gauss-Hermite) quadrature in Bayesian inference, which is a different method. I could not verify the 2026 arXiv entries (`egea2026multimodal`, `hartmann2026beyond`) or the pinned library versions; they post-date what I can check.
20. **Three seeds for the `posteriordb`, Colab and high-d panels, and five for the main suite,** support no ranking claim between methods whose SDs overlap. Report intervals or drop the comparative wording.

### Prose and remaining LLM tells

21. **The abstract is 477 words in one paragraph with more than 40 numbers.** It reads as a results table. Cut it to about 200 words: one sentence each on problem, method, guarantee, best result and main limitation.
22. **The component inventory is repeated in full at least five times** (abstract, lines 35-37, contribution list, Algorithm 1, the method list at line 252, conclusion). "Five-step/five damped Halley" appears 12 times and "pilot-gated" 8 times. Name each component once and then refer to it by a short name.
23. **Intensifiers are used as filler.** "exact/exactly" appears 62 times, "strictly" 18, "identically" 11, "zero" 37. Phrases such as "strictly positive-definite", "reduces identically", "exact marginal", "strictly unbiased" and "exact same draws" add nothing where the mathematics already says it. Calling the method an "exact importance sampling engine" while every posterior summary is self-normalized (consistent, not unbiased) invites objection.
24. **Sales verbs and hype.** "jump to", "lift", "fix the main geometric failure" (line 306), "close both ... gaps" (line 324), "tight 2.3% seed-to-seed SD", "zero overhead", "SOTA" 11 times including two section and table titles, and "the clearest controlled test". "External SOTA reference points" should be "Comparison with NUTS and Pathfinder".
25. **Reviewer-reply residue is left in the text.** These sentences answer an earlier referee and mean nothing to a new reader: "(the scout covariance `cov_init` computed by the planner is not consumed by this routine)" (line 181); "(the archived benchmark CSVs record downstream ESS and accuracy, not fitted bases or winning initializers)" (line 184); "note as a failure-path detail that the shared Pathfinder wrapper drops nonfinite weights ..." (line 312); "Declared non-oracle" (line 257); "per-run numerical failure counts were not archived" (line 354). Move the real limitations to the limitations section and delete the rest.
26. **Sentences are overloaded with nested parentheses.** Lines 88, 92, 108, 168, 239, 260 and 326 each run past 150 words with three or more parenthetical asides. Line 260 defines five metrics and three caveats in one sentence. Split them, and move implementation constants to an appendix table.
27. **Stock patterns.** "This paper makes four contributions:" followed by a numbered list of bold inventories; bold run-in headings with a colon in the results list at lines 362-364; "Equation X does two things. First, ... Second, ..." (line 80); "confirming that ..." (line 281); "@tab:highd shows three results:".
28. **Stale terminology.** The paper renamed "holonomy" to "cycle residual", but Table 3's column is still headed `Holonomy`, the equation label is `eq:holonomy`, and the table file is `tab3_cech_nerve.typ`. "Sheaf" survives in the method name, in "sheaf-localized log-density" (line 103) and in `eq:sheaf_lap`, although line 166 concedes the object is an ordinary weighted graph Laplacian. Since the sheaf is constant and the machinery is untested (M1), the name promises more than the paper delivers.
29. **Shorthand never defined for the reader:** `Curved = 0.0`, `M = 1.0` as seed means, `Iso PoU`, "Phase 1" against "Stage 0/1/2" (two numbering schemes for the same pipeline), "Tier 2" in code comments.

---

## Verified Strengths

1. **Every table value and nearly every in-text number matches the archives.** I recomputed all group means and SDs from `bench_results.csv` (210 runs), `sota_posteriordb.csv` (84 runs), `highd_dplr_bench.csv` (216 runs) and `colab_sota_nuts.csv` (18 runs). Tables 1 to 5 and the Colab table agree to displayed precision. Per-seed claims check out: funnel `khat = 0.88` on seed 2; Eight Schools centered seed 2 at 67.6% ESS with error 0.1511; per-seed MAEs of 0.0054, 0.0129 and 0.0726; counts 215,040 = 210 x 1,024 and 294 = 210 + 84; overlapping seeds identical across Table 1 and Table 4a; parity bound 3.6e-14 for the three Colab targets; all DPLR timing ratios (2.54x to 3.28x, 2.9x to 5.8x, 2.3x to 3.4x); the `Spread` ranges. The only numerical slips are the rounded ratios in minor issue 10.
2. **The formal results are correct.** I re-derived:
   - Proposition 1 (PoU decomposition and extended-space unbiasedness);
   - Proposition 2 (ACG density, normalization and bounds);
   - the SAS Jacobian and the curvature identity `-(1 + delta^2/eta)/tau^2 = -kappa_2/beta_infl^2`;
   - Theorem 1's tail orders `|s|^{-(eta delta + 1)}` and its compactness argument;
   - the Meng-Wong plug-in identity behind `Delta_hat_ij`;
   - Theorem 2 (law of total variance);
   - Proposition 4 (linearity over exact marginals under stratified counts, a shared Haar rotation and antithetic pairs);
   - the triangular bijectivity and log-determinant of `Psi_k`;
   - the DPLR factor, quadratic form and determinant;
   - the shell shift `0.5 log(1 + d/nu) = 2.56` at d = 500, nu = 3;
   - the parameter count `2d + 2d(d-1)`.

   I found no error in a proof. My objections concern scope and attribution, not correctness.
3. **The plan/execute split is implemented as stated.** `execute_frozen_atlas` uses only `exec_key`, the allocation is a deterministic function of the frozen atlas, and the curved gate returns either the curved or the base atlas before any Phase 2 draw. The use of an independent Haar rotation to restore exact marginal uniformity after clipping the Sobol points is a sound and neat argument.
4. **The paper is unusually candid about several limits.** It states that Gaussian balance beats the method on all Gaussian targets, that both GMMs have zero overlap edges, that Theorem 1 does not cover curved charts (with a correct explicit counterexample, which I verified), that `eight_schools_centered` lies outside the theorem, that Theorem 2 does not order the stratified RQMC estimator, that Kish ESS is not an independent-draw count, that negative `khat` does not certify coverage (with a concrete counterexample from its own data), and that the high-d driver neither times discovery nor runs the dispatcher. The Major Issues above concern what these disclosures do not reach.
5. **The log-radius jet proposal is a real and well-supported contribution on elliptical heavy-tailed targets.** On 10D Student-t (nu = 2.5) it gives 91.6% ESS against 4.7% for a fixed-`t_5` mixture and 10.2% for BlackJAX Pathfinder, with tight seed variation, and the single-origin ablation attributes the gain to the radial fit correctly. This result stands on its own, subject to the scale-matched baseline requested in M6.
6. **The cross-engine check was worth doing,** and its log-density and gradient parity with BridgeStan is documented. Its presentation needs the corrections in M3 and M4.

---

## What would change the recommendation

Recommended minimum for resubmission, in order of importance:

1. One-switch-at-a-time ablations on targets where overlaps exist, or removal of the untested machinery from the title and contributions (M1).
2. The fitted map with a Gaussian base as an ablation, a non-triangular curved target, and removal of the flow-free claim with proper related work (M2).
3. Wall time and measured gradient counts in every comparison table, an equal-cost NUTS comparison, and one evidence baseline (M3).
4. Funnel SWD for all engines under one stated definition, with the Colab script archived (M4).
5. Signed evidence errors and an honest statement about typical-case bias on curved targets (M5).
6. Scale-matched heavy-tailed baselines and corrected abstract framing (M6, M7).

With items 1 to 3 done, the paper would be a sound, narrower contribution: a radial Taylor-mode proposal for elliptical heavy-tailed targets, combined with a transport-map front end for curved ones.
