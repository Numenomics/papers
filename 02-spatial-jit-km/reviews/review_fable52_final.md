# Review: Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC (Paper 02)

Reviewer: Claude Fable 5.2 (adversarial final-round review, JMLR / NeurIPS / JRSS-B standard)
Date: 2026-12-06
Manuscript: `manuscript/main.typ` (working tree, 516 lines). Line numbers below refer to this file.

## Verdict: Major Revision

The exactness theory is correct in exact arithmetic and the implementation matches it.
Every table number I recomputed from `results/` reproduces.
The paper is not acceptable yet because the empirical claims in the abstract are stronger than the archived data supports:

- The standard-target "wins" come from the modeled cost denominator, on chains that have not converged.
- The stiff-target wins rely on hand-set, target-specific configuration (some of it undisclosed) against default-configured, vmapped NUTS.
- The NUTS comparison is reported selectively.

None of this needs new theory. It needs re-scoped claims, three or four additional baseline runs, and a shorter abstract.

What I did: read the full manuscript; recomputed group means and ratios for Tables 1 to 6 and the Colab table from the raw CSV/JSON; read the kernel (`spatial_jit_km_hmc.py`, about lines 135 to 1200 and the ChEES planner) against Theorems 1 and 2; read the benchmark runners for baseline configuration.
I did not rerun any benchmark or the test suite, and I did not check bibliography entries against external sources.

---

## Major Issues

### M1. The standard-target headline gains are a cost-model artifact measured on non-converged chains

Affected: abstract l.16, l.64, Fig. 1 caption l.323, l.334-336, l.361, l.369-371, Table 1, Table 3.

The abstract says the cascade "beats a matched-guard 2-level reversible leapfrog baseline by 1.47x to 2.88x across all five standard targets" and "lifts minimum ESS ... by 1.69x to 2.25x over the 2-tier ablation".
From `results/bench_results.csv` (3-seed means):

| Target | KM-MP Min-ESS | Std HMC Min-ESS | KM-MP R-hat | KM-MP cost/step | HMC cost/step |
|---|---:|---:|---:|---:|---:|
| Neal's Funnel | 11.5 | 18.4 | 1.38 | 2.56 | 5.00 |
| Stiff Quartic Funnel | 16.6 | 25.0 | 1.23 | 3.99 | 5.00 |
| Rosenbrock | 6.6 | 8.4 | 1.79 | 2.78 | 5.00 |
| Ill-Cond. Gaussian 100D | 5.1 | 4.9 | 2.19 | 2.59 | 5.00 |
| Eight Schools | 830.8 | 813.2 | 1.01 | 2.28 | 5.00 |

- KM-MP has lower raw Min-ESS than fixed-step HMC on three of five targets. Every reported win is the ratio of modeled costs.
- On the 100D Gaussian all four samplers sit at Min-ESS 4.9 to 5.1 with R-hat 2.2 to 2.5. That is the estimator floor for 4 unmixed chains (the frozen oscillator baselines report 4.3). The "2.02x" and "1.99x" there, and the "1.69x" ablation gain (l.371, Min-ESS 5.1 vs 5.1), contain no mixing information at all.
- Seed-to-seed SDs overlap: 2.73 ± 1.21 vs 2.30 ± 1.54 on Neal's Funnel, 2.68 ± 1.27 vs 3.12 ± 1.29 on Stiff Quartic. With n = 3 no ordering is established.
- l.302 admits Standard HMC is billed 5 gradients per 4-step trajectory. With endpoint caching the Neal's Funnel result reverses (2.30 × 1.25 = 2.88 > 2.73). Caching KM-MP as well leaves about 1.05x by my estimate.

Line 336 concedes "limiting ranking precision", but the abstract, Fig. 1 caption and l.334 still say "beats".

Required:
1. Run long enough for R-hat < 1.05 and Min-ESS > 100 on every target, or drop the non-converged targets from ratio claims.
2. Use at least 10 seeds and report paired per-seed ratios with intervals.
3. Bill all samplers with endpoint caching.
4. Report raw Min-ESS next to every ESS/1kG ratio in the text.

### M2. The bf16 cost model is unmeasured, and the emulation pairs bf16 price with fp64 accuracy

Affected: l.14-16, l.311-317, l.427, Table 4, Limitations l.511.

1. **The 0.25x weight has no measurement or citation behind it.** No native bf16 kernel is ever run. The relevant accelerator baseline is fp32, not fp64, which bounds the realistic discount near 2x.
2. **The emulation is optimistic on accuracy.** `make_bf16_log_prob` (`run_bench.py:295-302`) casts the bf16 input back to fp64 and evaluates the target in fp64. Only I/O is quantized. A native bf16 log-density accumulates rounding inside every sum, `exp` and `log`. Tier-1 admission rates (74% to 90%) and acceptance are therefore upper bounds for the kernel whose cost is being billed. Line 311 mentions the emulation but not the direction of the bias.
3. **The curvature probe is billed at 0.25 gradients** (`spatial_jit_km_hmc.py:1889-1898`). It is a forward-mode JVP of a gradient, which costs roughly 2 to 3 gradient evaluations. Endpoint densities are excluded entirely.
4. **The discount is not specific to this method.** Proposition 1 covers any leapfrog. The paper's own "Pure bf16-Force HMC" shows this and beats KM-MP by 1.74x to 4.56x. NUTS with bf16 forces and fp64 endpoint energies is equally valid, so the fair NUTS baseline under the modeled metric is bf16-force NUTS. Table 4 bills NUTS at 1.0 per gradient and KM at about 1.25 per 4-leapfrog segment.
5. **Table 4 has no weight-sensitivity analysis.** The fused Tier-1 segment costs 1.25 modeled units and about 6 under the paper's uniform scheme. By my estimate that puts `KM-ChEES-MultiSeg` at about 0.4 vs NUTS 0.40 on Neal's Funnel, about 0.7 vs 1.62 on Stiff Quartic, about 0.9 vs 2.07 on centered Eight Schools, and about 50 vs 68 on non-centered. "Beats diagonal NUTS in modeled ESS/1kG on all five targets" (l.19, l.427) holds only under the 0.25x assumption on four of five. Measured CPU ESS/s already favors NUTS on those four (l.435).

Required:
1. Add the realistic-HVP and uniform columns to Table 4.
2. Add a bf16-force NUTS row, or state plainly that the modeled metric compares a discounted method to an undiscounted one.
3. Either measure a native bf16 or fp32 kernel on an accelerator, or move the modeled metric out of the abstract.

### M3. Stiff-target results use hand-set, target-specific configuration, part of it undisclosed

Affected: l.17, l.20, l.300-301, l.340-345, l.409, l.466-467, Tables 1, 4, 5.

- **Oracle flag.** `is_extreme_stiff=True` is passed only for the oscillator (`run_sota_posteriordb.py:1402`). It hard-codes `h_stiff = 0.20`, `tau = (50, 200)`, `sigma_a = 1.5` and a unit preconditioner, disables step-size dual averaging, and skips threshold and anchor calibration (`spatial_jit_km_hmc.py:2119-2135, 2354, 2414-2449`). The 256D and 300D plans are hard-coded the same way (`run_sota_posteriordb.py:726-742`). The manuscript lists the values (l.301, l.269) but never says the automated Phase-1 pipeline is bypassed. The automated pipeline is never shown on a stiff target.
- **Undisclosed exact starts and oracle variances in Table 1.** In `run_bench.py:1065-1071` the oscillator chains for all samplers start from exact target draws, and the preconditioner is the variance of 1,200 exact reference draws. Lines 288 and 300 describe pilot calibration and do not mention this. The 24.84x, 129.92x and 6.27x figures come from this setup.
- **Optimizer pre-relaxation for KM only.** KM-MP gets 40 L-BFGS-B iterations or 30 clipped-GD steps before warmup (l.466-467). NUTS starts cold. "Matched cold starts" (l.465, Table 5 caption) is inaccurate.
- **The stiff benchmarks are the integrator's best case.** In both oscillators the stiff block is exactly Gaussian with a globally constant Hessian, so the residual has zero curvature in the stiff subspace and Lanczos recovers it to 0.0003 degrees. The Always-KM control (l.344) shows switching contributes nothing there. Only the 300D wall has state-dependent stiffness, and Tier 3 runs 18% of the time on it.
- **No resonance analysis.** Exact-rotation-plus-kick splittings have known resonance instabilities at omega·h near multiples of pi when the residual has curvature along stiff modes. Here omega·h reaches 200 rad. Line 283 gives a half-trace formula but stops short of the consequence.

Required:
1. Run the automated pipeline (`is_extreme_stiff=False`) on the 12D and 256D oscillators and the 300D wall and report what it gives.
2. Disclose exact starts and oracle variances, or rerun Table 1 from cold starts.
3. Add a target with non-quadratic, state-dependent stiff directions where Tier 3 carries most of the work.
4. Discuss resonance and cite the mollified-impulse literature.

### M4. NUTS and locally adaptive baselines are weaker than presented

Affected: l.82, l.303, l.409, l.432-438, l.469-482, Tables 4, 5, Colab table.

1. **Executor asymmetry, and a factual error at l.409.** The text says all samplers are "executed with per-chain `jax.lax.scan`". NUTS runs under `jax.jit(jax.vmap(_run_sample))` (`run_sota_posteriordb.py:138`), which is lockstep across chains. KM runs under true-branching `lax.map`. The paper itself argues (l.271, l.312) that vmap wastes work on CPU. This biases every NUTS wall-time number: 9.6 vs 749.4 ESS/s, 2.2 vs 782.5, 99.3 vs 1032.3.
2. **Saturated tree depth.** On the 12D oscillator BlackJAX NUTS uses 1.953M gradients for 1,920 draws, 1,017 per draw, which is the default cap of 1,023. nutpie (996 per draw) and CmdStan are capped too. This is not disclosed, and no tuned-depth result is given.
3. **The 383.1x headline uses the weakest of three diagonal NUTS implementations.** BlackJAX reaches Min-ESS 65.9; nutpie reaches 271.1 on the same target (600 draws vs 480). Against nutpie the ratio is 114x.
4. **Cross-hardware ratios.** The "32x" and "101x" ESS/s ratios (l.438) divide a workstation sampling-only figure by a 2-vCPU Colab warmup-plus-sampling figure. The parenthetical caveat does not make the ratio meaningful. Remove it.
5. **The Colab script is not in the repository.** I found no script that writes `results/colab_sota_nuts.{csv,json}` under `papers/`. The JSON does not record `target_accept`, tree depth, or adaptation settings. I could not verify that `wall_s` covers warmup plus sampling as l.438 states; the column is named `warmed_ess_per_s`.
6. **The right baseline for rotated low-rank stiffness is missing.** nutpie's low-rank mass-matrix adaptation targets exactly this structure. So does Exponential HMC with a learned covariance, which l.298 concedes would solve the oscillator. Neither is run.
7. **"Dense NUTS times out" is a budget, not a scaling result.** One seed, a 120 s wall budget that includes process spawn, JAX import and compilation (`run_sota_posteriordb.py:696-715`). An O(d³) factorization at d = 256 takes milliseconds. "3-Tier KM-MP scales linearly in d" (l.477) rests on two dimensions and no dense-NUTS completion time.
8. **On the 300D wall, diagonal NUTS mixes better per draw.** Min-ESS 408.1 and R-hat 1.018 vs KM-MP 308.0 and 1.032. `max_u_mean_err` is `NaN` for every NUTS row in `high_d_stiff.csv`, so the paper never checks whether NUTS is biased. Line 481 reports KM's moment error (0.045) alone. The "50.0% divergences" are energy-error rejections at a wall with negligible mass, which is the same mechanism l.487 credits to Pure bf16 HMC. KM's own acceptance is 0.63 with a 14% bounce rate. "Diagonal NUTS stalls or diverges" (l.64, l.507) is not supported on this target.
9. **Named competitors are never run.** WALNUTS and DR-HMC motivate the paper (l.44-49, Table at l.75-76) and are replaced by a custom "2-Level Reversible Leapfrog" (l.303). WALNUTS has a public implementation. Beating a self-built stand-in does not support the positioning.
10. **Timing quality.** KM sampling times are single-shot at 0.18 to 0.45 s and vary 2.4x across seeds (0.428, 0.179, 0.238 s on 256D). Table 1 wall times use n = 2.

Required:
1. Run NUTS per-chain. Correct l.409.
2. Add dense NUTS to completion, nutpie low-rank, and WALNUTS.
3. Compute moment errors for NUTS on the wall.
4. Commit the Colab script.
5. Headline the strongest baseline, and repeat timings.

### M5. Table 4 is reported selectively

Affected: abstract l.19, l.416, l.427-428.

- **"2.13x to 6.38x".** The 6.38x is Stiff Quartic Funnel, 60.0 / 9.4. The 9.4 averages (0, 11.3, 16.9), where the 0 is the frozen-chain convention on seed 0. The caption says so; the abstract does not. Excluding it the range is 2.13x to about 4.3x.
- **Centered Eight Schools.** The claim that `KM-ChEES-MultiSeg` beats NUTS on R-hat, Max z, RMS z and Max SD Err comes from one NUTS seed (seed 2: 116 divergences, Min-ESS 17.8). On seeds 0 and 1 NUTS has higher Min-ESS (109.4 and 148.4 vs 73.9 and 108.3) and on seed 0 better Max z (0.094 vs 0.128) and RMS z (0.036 vs 0.067).
- **Stiff Quartic Funnel SWD.** NUTS is better (0.077 vs 0.114). Line 427 lists Min-ESS and R-hat for this target and omits SWD. It reports SWD on the targets where KM wins.
- **Non-centered Eight Schools.** NUTS has better Max z (0.041 vs 0.049) and Max SD Err (0.047 vs 0.053).
- **Neither sampler has converged on the funnels.** R-hat 1.10 vs 1.18 at Min-ESS 40 vs 18.

"Beats or matches diagonal NUTS in Min-ESS and posterior moment accuracy" (l.19) should become a per-target, per-metric statement with seed-level spread.

### M6. Exactness is proved only in exact arithmetic, and the empirical stationarity evidence has little power

Affected: subtitle l.6, l.13, l.118-122, l.165, l.238-242, l.375-392, Table 2.

1. **Scope of the title claim.** "Exact Target Invariance" is unqualified in the subtitle. The paper's own example (l.120) shows a forward/reverse guard disagreement in IEEE arithmetic with a 3.9e-4 momentum round-trip error. No bound on the resulting stationary bias is given. Give a perturbation bound or put "in exact arithmetic" in the title claim.
2. **The 0/2,000 check (l.121) cannot detect the failure it follows.** The event needs a drift to land within one fp64 ulp of a bf16 cell boundary, about 1e-13 per evaluation by my estimate.
3. **The stress test passes a broken sampler.** The broken-guard control passes on Rosenbrock (p = 0.195). The SWD and mean tolerances pass every broken control: `stress_test.csv` has `gate_pass=True` on all seven rows, including the two rows Table 2 marks FAIL. The FAIL label is added in `analyze.R:171` from the p-value alone. The tolerances were relaxed per target (0.62 / 0.85, `run_bench.py:852-853`) and discriminate nothing.
4. **Low power.** 128 chains, 40 steps, 199 permutations. Exact-guard p-values of 0.120 and 0.155 against control p-values of 0.015 and 0.005 are a thin margin, with no multiplicity correction. p = 0.005 is the floor and should read p ≤ 0.005.
5. **Stationarity is not ergodicity.** Line 242 says ergodicity is not proved. The kernel B never moves mass between tiers and reverse-membership bounces reach 15% to 31% (Table 2, l.404). Reducibility or very slow tier crossing is a real risk, and it is what the frozen isotropic chains in Table 6 show. This belongs in Limitations.
6. **Novelty of Theorem 1.** It is a three-line consequence of "T is an involution and the predicate is symmetric under it". Involutive MCMC with state-dependent acceptance sets is established. Calling it the "Recursive Nested Closure Theorem" and listing it first among the contributions overstates it. A lemma is the right level.

Required:
1. Replace the tolerance gates with a calibrated test: many more chains, a longer horizon, and a power estimate from the broken control.
2. Add a floating-point bias bound or qualify the title.
3. State the reducibility risk in Limitations.

---

## Minor Issues

### Mathematics

1. **Theorem 2 hypotheses (l.202).** "Continuously differentiable on the proposal domain" is too weak and too vague. The proof needs U finite and C¹ on all of R^d so that `Phi_KM(·; a)` is a bijection, and it needs the Hessian-vector product to exist at a. State how non-finite proposals are handled inside the theorem; rejecting them is fine but the symmetry argument should say so.
2. **Eigenvector selection.** `W_m(a)` comes from `eigh` and is not unique at degenerate Ritz values. Any deterministic measurable selection works. Say so.
3. **Orthonormality in floating point.** The exact-flow and unit-Jacobian claims need the rows of `W_m` orthonormal. The code does a single CGS pass (`spatial_jit_km_hmc.py:482-484`). Add a second pass or report measured orthogonality loss at m = 10, d = 100 to 300.
4. **HANRA-v2 has no stated result.** Lines 279 and 507 claim "exact skew-detailed balance". It follows from Theorem 2 for any positive measurable r(a | q, p), and the code computes both densities correctly (`:935-985`). Add a one-line corollary and note that the closed-form log-determinant needs orthonormal rows.
5. **"Nested" is unused.** The proofs need no relation between (tau_1, ΔH_1) and (tau_2, ΔH_2). Either say the guards may be arbitrary or drop "nested".
6. **Line 345.** From unrounded means the trajectory-matched ratio is 13.331 / 0.4752 = 28.05x. The text says 27.9x, which divides by the rounded 0.48.
7. **Line 95.** bf16 has an 8-bit significand. The spacing is 2⁻⁷ and the rounding error is at most 2⁻⁸. "Loses roughly 2⁻⁷ per addition" confuses the two.
8. **O(κ^(-1/3)) heuristic.** It is untested; l.501 admits both regimes share one spectrum. Remove it from the abstract (l.21) and Limitations (l.512), or test it over a range of κ.

### Empirical

9. **Sensitivity grid (l.394-404).** Tier 3 runs on 1.3% to 3.7% of steps. Cells at p20 are identical to three decimals across all three sigma_a multipliers (Min-ESS 8.349, R-hat 1.517), and p80 at 0.5x and 2.0x match too (12.829). "Varies little with sigma_a" is vacuous. Efficiency rises monotonically with tau_1, which says the method does best when its machinery is used least. One target only. Run the grid on a target with real Tier-3 occupancy.
10. **Unarchived numbers.** I found no result file for the `KM-ChEES-MultiSeg` stationarity check (l.412) or the d = 16 HANRA values (l.491: +0.078, 2.946). Neither has a standard error. Archive them.
11. **Multiplicative funnel (l.489-501, Table 6).** Single seed. KM starts at exact draws with no warmup while NUTS adapts for 300 steps. Anchor widths differ by variant. With R-hat 1.65 to 2.13, Min-ESS 5 to 7, and one chain with zero crossings in both HANRA runs, "rescues stuck chains" (l.21) is too strong. "Produces gate crossings where the isotropic anchor produces none" is what the data shows.
12. **Diagnostics.** The custom ESS is capped at N and is used at Min-ESS of 5 to 40, where no estimator is reliable. Cross-check against ArviZ on the archived draws. `R-hat` columns are means over seeds; report the maximum too.
13. **Divergences.** `Div.` is reported for NUTS and `--` for KM. Put KM's acceptance, bounce and non-finite reject rates in the same tables.
14. **Per-target special cases.** The 100D Gaussian uses q0.80 and a capped step (l.135, l.301), and n_mid is 4 instead of 3 on the oscillator. Say how these were chosen and whether the test metric informed the choice.
15. **Reproducibility.** `make bench` runs only `run_bench.py`. The README does not mention `run_sota_posteriordb.py`, the high-D runs, or the Colab runs.

### Related work and references

16. Missing: Split HMC (Shahbaba et al. 2014), the closest prior for "analytic Gaussian flow plus residual kicks"; mollified-impulse and Gautschi-type integrators and their resonance analysis; multiple-time-stepping HMC; nutpie low-rank adaptation; delayed-acceptance and surrogate-gradient HMC beyond the single Rasmussen citation.
17. nutpie, Stan/CmdStan and BridgeStan are benchmarked but not cited.
18. `references.bib` has two WALNUTS entries (`bou-rabee2026walnuts`, `bourabee2025walnuts`). I did not verify the 2026 entries (`tran2026locally` arXiv:2610.16506, `solinas2026neural`, the venue for `bou-rabee2026gist`) against external sources. Check them before submission. Line 54 describes `solinas2026neural` as a bound on discrete Metropolis-Hastings bias; confirm that matches the paper.
19. `@moler2003nineteen` (matrix exponentials) is cited at l.188 for a symmetric tridiagonal eigensolve. Cite an eigensolver reference.
20. Table at l.77: the Exp-HMC O(d³) covariance is a one-time cost, not per step. The paper's own entry omits the n_stiff + 1 residual gradients.

### Prose and remaining AI-writing tells

21. **Abstract (l.11-22).** About 650 words and more than 40 numbers. A reader cannot find the claim. Cut to under 250 words: the method, the theorem, one stiff-target result with its caveat, one negative result.
22. **Revision-history leakage.** "(now with matched ΔH = 0.9)" (l.334); "addresses both low-dimensional critiques" (l.476); "reconciled fused-segment cost convention" (l.421, l.433); "older unfused `vmap` executor" (l.315); "archived multi-seed runs" (l.434-435). These answer earlier reviewers, not the reader.
23. **Stacked intensifiers.** "strictly", "identically", "exact" and "zero" with emphasis appear dozens of times, for example "preserving π(z) identically" three times in l.209-235 and "*zero* reverse checks" at l.151, l.152, l.166. State each once.
24. **Coined names for small objects.** "Recursive Nested Closure Theorem", "1-HVP Rayleigh-Quotient Curvature Proxy", "Hessian-Aligned Newton-Damped Reversible Anchor (HANRA-v2)", "Midpoint-Targeted Auxiliary-Anchor Shifted Krylov-Magnus". "v2" of what? There is no v1 in the paper.
25. **Title metaphor.** Nothing in the method is just-in-time compilation. "Spatial-JIT" and "deoptimization" are borrowed labels for state-dependent integrator selection and are never defined. "Magnus" is disclaimed at l.174. Rename, or define on first use.
26. **Code identifiers used as prose.** `ou_rho_outer = 0` (l.265), `is_extreme_stiff` (l.269), `anchor_mode = "hessian_aligned"`, `has_failure = true`, target slugs in the Colab table. Numbers in code font throughout Section 3.4 while Section 3.2 uses math font.
27. **Sales language.** "SOTA" (l.436, l.460), "dominates" (l.431, l.435), "rescues", "eliminates", "closes the gap", "true-branching", "Validated diagnostics" (l.306).
28. **Inconsistent names.** "Spatial-JIT 3-Tier KM-MP", "3-Tier KM-MP", "KM-MP", "3-Tier Cascade (Ours)" for one method; "2-Level Reversible Leapfrog" in text and `dr_adaptive_hmc` in data.
29. **Captions restate results.** Fig. 1, Fig. 5, the Colab table and Table 6 captions repeat the text's numbers. Captions should say what is plotted.
30. **Overlong sentences.** l.14, l.19, l.20, l.21, l.271, l.412, l.435, l.438 and l.510 each carry four to eight nested parentheticals. Split them.
31. **Discussion (l.505-507).** "Scope of contribution" restates the abstract. Use the space for what the negative results imply: the paper's evidence supports "bf16-force leapfrog with fp64 endpoints is exact and cheap" (Proposition 1) and "a Krylov exponential integrator inside an involutive kernel handles fixed-subspace stiffness". It does not support the three-tier cascade as a combination.

---

## Verified Strengths

1. **The proofs are correct in exact arithmetic.** Proposition 1, Theorem 1 and Theorem 2 hold as stated, up to the hypothesis tightening in Minor 1-2. The Tier-3 argument works because tier membership is a deterministic function of z alone and the anchor enters only through a fiberwise involution with the r-ratio.
2. **The implementation matches the theory.** In `spatial_jit_km_prerefresh_step_fused` (`:863-1136`) Tier 2 checks only w ∉ F1, and Tier 3 checks w ∉ F1 then w ∉ F2. The reverse anchor density is evaluated at (q', −p'). Short-circuits agree with the predicates. The Hamiltonian split uses the same masked operator in both parts (`:561-574`). The force-gradient coefficients (2h/3, h³/36) are right, and that kick is a gradient field, so it is volume-preserving.
3. **Tables reproduce from raw data.** I recomputed every entry I checked in Tables 1 to 6 and the Colab table; they match to the printed precision. That includes 24.84x, 129.92x, 6.27x, 359.1x, 305.4x, 10.4x, 383.1x, the 1.47x to 2.88x and 1.69x to 2.25x ranges, the K_max lists, the per-step operation counts (l.313), the cost-weight variants (15.93x, 14.12x), and the warm ESS/s figures. The one discrepancy is Minor 6.
4. **Negative results are reported.** Pure bf16-Force HMC beating the method on all standard targets, uniform weights reversing the gains, dense NUTS winning at d = 12, the sharp-gate failure with the initialization artifact in P(z > 0.8) explained, and moderate-target CPU ESS/s trailing NUTS.
5. **Attribution controls on the oscillator are well designed.** Always-KM reproduces the cascade exactly (214.4 / 292.6 / 292.9 per seed), the trajectory-matched HMC control isolates integrator cost from trajectory length, and the Lanczos principal-angle check is archived.
6. **Stuck-chain handling is conservative.** Frozen chains get ESS = 0 and R-hat = ∞ instead of being averaged away.
7. **The broken-guard control is the right experiment**, even though its current power is low (M6).
8. **Log-density parity between BridgeStan and JAX** is archived (max 2.9e-11 on this paper's three Colab targets).
9. **Proposition 1 is useful on its own.** It is simple and, by the paper's own evidence, the most practically valuable piece.

---

## What would change the verdict

Accept-level evidence would be:

1. Converged, 10-seed paired comparisons with raw ESS and at least two cost schemes.
2. The automated pipeline on stiff targets from cold starts.
3. Per-chain NUTS, dense NUTS to completion, nutpie low-rank, and WALNUTS as baselines.
4. A stiff target with state-dependent, non-quadratic stiff directions.
5. A stationarity test with demonstrated power.
6. A 250-word abstract whose claims each survive items 1 to 5.

If items 1 to 3 show the cascade does not beat bf16-force leapfrog or low-rank NUTS, the honest paper is a shorter one about Proposition 1 and the anchored Krylov integrator, and that paper could be accepted.
