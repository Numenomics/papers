# Paper 06 final adversarial review (Fable 5.2)

**Manuscript:** `manuscript/main.typ` (working tree, uncommitted edits on top of `be455df`)
**Verdict: Major Revision**

The arithmetic is clean: every headline number I checked reproduces from `results/`, and the 11 Python tests pass. The verdict rests on what the numbers are taken to show. The chasm and mode-drop headlines claim more than the experiments establish, the real-data results favour the independent baseline in every case, the archived results come from two different versions of the estimator, and the theorems do not cover the implemented method.

Line numbers refer to `manuscript/main.typ`.

## Major Issues

### M1. Cycle closure cannot validate the chasm crossing, yet `Q/df = 1.03` is presented as if it does

Lines 12, 358–362, 383, 389. The 16-model island and the four `M_12345` models are joined by exactly two edges (both Tier C; `n_tier_c = 2` in every row of `sblrc_20model_chasm.csv`). Two edges that separate the graph are a 2-edge cut, which the paper's own tie analysis (line 198) shows have identical cycle-matrix columns up to sign. Every cycle therefore contains both edges or neither, and cycle closure tests only their difference. An error common to both edges is a shift `B b` with `b` constant on the `M_12345` side, which line 381 already lists as invisible.

The archive shows this is the error that occurs. In the linear arm, RMSE / max error is 0.580 in all three replicates, which equals `sqrt(64/190)`: one offset on the 64 cut-crossing pairs and nothing else. A common error of about 300 nats produced a maximum holonomy of only 4.31 and `Q/df = 2.29` in replicate 1. In the HMC arm the ratio is 0.51–0.55, so the remaining 0.2-nat error is still mostly that offset, and `Q/df = 1.03` says nothing about it. The same structure holds on Linespots (two `M1 -> M2` Tier C edges; linear-arm ratio 0.654 = `sqrt(12/28)`).

What remains as an internal check on these edges is `z_bi`, which alarms in 6/6 adaptive runs (10.2–23.7) and in 12/12 runs on the synthetic hard edge. A threshold that fires whenever Tier C does real work does not separate a 0.2-nat result from a 2.5-nat one. The pipeline also has no response to the alarm, because both adaptive arms run with `max_refine_rounds = 0` (line 355). The refinement loop that the method section presents as a core component is switched off in the headline results.

Required:
- Remove `Q/df` from every chasm and Linespots accuracy claim, or state next to it that the statistic is blind to the common crossing error.
- Report signed forward, reverse and pooled errors per chasm edge against the reference.
- Make hard cuts 3-edge-connected, or add an estimator of the crossing that does not share the failure mode, and show that the diagnostic then responds.
- Inflate the Tier C edge variance by the squared forward-reverse discrepancy, or justify why a 13-SE disagreement leaves the reported variance unchanged.

### M2. The 1,783x and 501x ratios are not ablations, and the HMC configuration was tuned on the test replicates

Lines 12, 358–360, 373, 383, 389.

- The denominator is the authors' own failed configuration. The arms differ in schedule, kernel, rejuvenation count (3 vs. 16 RMH or 6x4 HMC), refinement budget, and cost. The HMC arm uses 16.2x the evaluations of the linear arm (15,896,917 vs. 978,261). The refinement loop upgrades one edge per round for three rounds, so the linear arm cannot bring both chasm edges to 128 steps. The text says "full configurations", but the abstract and conclusion still lead with the ratio.
- Git history shows the HMC arm was changed between `b5a5945` and `be455df` from `target_ess = 0.85, n_rejuv = 4` to `0.92, 6`. On the same three replicates and seeds, RMSE moved from 0.3245 to 0.1055 and the headline from 603x to 1,783x, at twice the evaluations. That is selection against ground truth on the reported data. A paper whose fourth theorem is about adaptive-bias leakage should not report it as a result.

Required: fix the configuration, then evaluate on fresh seeds and more replicates. Add matched arms (linear ladder with the same kernel, rejuvenation and step count; adaptive ladder with the linear arm's kernel). Report absolute error and cost, and drop the ratio to a broken baseline from the abstract.

### M3. The independent baseline wins every real-data benchmark, and the abstract obscures this

| Benchmark | Best FEP RMSE | Indep. Warp-III RMSE | FEP / Warp-III evaluations |
|---|---|---|---|
| 16-model `sblrc` | 0.0341 | 0.0093 | 4.2x |
| 20-model chasm | 0.1055 | 0.0144 | 388x |
| Linespots | 0.0960 | 0.0122 | 262x |

- The abstract reports the 16-model lattice only against BlackJAX SMC and omits both independent bridges (line 12). For Linespots it says independent bridge sampling "remains cheaper"; it is 7.9x more accurate and 262x cheaper.
- The TVD "wins" are noise. Per-replicate TVD on the chasm lattice is 6.8e-5, 2.26e-4, 2.97e-4 for FEP and 3.48e-4, 3.19e-4, 7.7e-6 for Warp-III. The 1.14x ratio of three-sample means has no support, and neither does 0.00002 vs. 0.00003 on Linespots.
- FEP TVD is identical to six digits across the linear, RMH and HMC arms, including the arm with 188-nat RMSE. It depends only on the four `M_12345` models and has nothing to do with Tier C. The abstract sentence "achieves 1.14x lower posterior TVD" (line 12) and the matching sentences at 362, 373 and 383 should go.
- The only accuracy win over independent bridging is the synthetic family, where the Rosenbrock block has an identical density in every model and cancels exactly. The factored baseline, which uses that same knowledge, beats FEP by 6x (0.0039 vs. 0.0238). The coupled control is the relevant evidence and is small (6 models, 12 seeds, one coupling form).

Required: state the real-data outcome plainly in the abstract, and build the positive case on coupled, non-factorable shared structure at realistic scale.

### M4. The mode-drop results are engineered and the R-hat comparison is unfair

Lines 12, 291–298, 389.

- "Genuine, un-injected" overstates. The SMC fault is created by forcing one edge to unidirectional Tier C, which the router never selects. The NUTS fault is created by starting all four chains in one mode. The bias is at least 1.05 nats against edge standard errors of a few hundredths, so detection is guaranteed (minimum holonomy 9.7 and 12.8).
- Only one vertex is corrupted. Pilot draws and the other seven vertices use exact draws. If the same sampler trapped every bimodal model, each edge would estimate `log(w_j Z_j / w_i Z_i)`, a coherent shift `B b` with `b_m = log w_m`, and holonomy would detect none of them. This is the realistic case, since models that share multimodal structure usually share the sampler. The limitation at line 381 does not make this connection.
- R-hat cannot detect a mode that no chain visits, and its use presumes overdispersed starts. The 19/24 split-R-hat exceedances are noise from 128-draw chains, not detections. "5/24 silent drops missed by split-R-hat" therefore misdescribes both numbers.
- The models are 4-D Gaussian mixtures with equal dimension, so the dimension-lifting machinery is not exercised.

Required: add the all-vertices-trapped condition, use overdispersed initialisation for the R-hat arm (or drop the comparison), describe the faults as configured, and remove the "5/24" claim from the abstract and conclusion.

### M5. The archived results come from two versions of the estimator, and §3.2 contradicts §4.8

`model_fep_graph.py` was last modified on Dec 6 at 12:24, when `_split_bidirectional_init_pools` replaced first-half slicing of the execution array. Only the chasm benchmark was rerun afterwards (13:00). `bench_results.csv`, `tier_c_bidirectional.csv` (01:03), `sota_posteriordb.*` (01:05) and `linespots_8model.*` (03:10/03:49) predate the change. Table 3, Figure 4 and all Tier C edges in Table 9 are therefore not reproducible from the current code.

The manuscript carries both descriptions. Lines 122 and 128 say all four replicates per direction come from the first chain. Lines 355 and 360 say replicates are partitioned across both chains. The first is true of the Linespots archive, the second of the code and the chasm archive.

`sota_posteriordb.json` also contains a stale `chasm_scope_boundary_note` (RMSE ~242.9, chi2/df 5.88), and `manuscript/main.pdf` (16:41) is older than `main.typ` (23:36).

Required: rerun every benchmark from one commit, record the hash in each JSON, and make §3.2 describe the code.

### M6. The theorems are classical and do not cover the implemented estimator

- Theorem 1 is Tonelli applied to the pseudo-prior identity of Carlin–Chib and Godsill. Theorem 2 is Aitken/Gauss–Markov with a singular design. Theorem 3 is the mean-shift outlier model. These are correct (I rederived the BAR influence functions, the Schur-complement identity, `M_Omega = C^T (C Sigma C^T)^-1 C`, the bridge condition, and the equality condition in Part 2). They should be propositions with attribution, not the paper's "theoretical guarantees".
- Theorem 2 Part 3 requires `N Sigma_hat -> V`. Line 175 concedes the implementation violates this. The abstract's "finite-sample approximation" (line 12) is wrong: shrinkage `alpha = 0.08` does not vanish with N, so the working covariance is asymptotically misspecified. The reported standard errors and `Q` are then not asymptotically calibrated. A sandwich covariance `A Sigma_IF A^T` or `alpha_N -> 0` would fix this at no cost.
- Theorem 4 concludes only consistency. Consistency does not need sample splitting and says nothing about the validity of intervals, `Q`, or blame scores after selection, so the title "Zero Adaptive-Bias Leakage" and the phrase "avoiding any selective-inference leakage" (line 213) are not what is proved. Its hypothesis `N^-1 Omega_hat -> Omega_lim > 0` is also false for the implementation: with fixed variance floors `Sigma_hat` tends to a constant, so `N^-1 Omega_hat -> 0`. The conclusion still holds, because any weight matrix with bounded condition number gives consistency; the hypothesis should say that.
- Nothing is proved about Tier C pooling, the HAC estimator, `z_bi`, or the refinement loop, which are the components the headline experiments depend on.

### M7. Cycles and full covariance are not shown to improve accuracy at matched cost

- The spanning-tree comparison (line 249) is not budget-matched. In Table 1 the tree at N = 512 (43,366 evaluations) gives 0.0546 against the cyclic graph's 0.0516 at N = 256 (43,098). The tree at N = 1024 (86,426) gives 0.0341 against the cyclic graph's 0.0403 at 73,421. Per density evaluation, the paper's own cost metric, the cycles buy no accuracy. On `sblrc`, 2.2x the calls give a 1.65x gain on three replicates with overlapping spread.
- Generalized GLS beats diagonal GLS on RMSE in only 9/20 seeds at every budget, ties on localization at every magnitude (Table 2), and on `sblrc` the lag-0 variant (0.0669) beats HAC (0.0706). The influence-function covariance, contribution (ii), has no accuracy evidence.

Required: present cycles as a diagnostic cost, with matched-evaluation comparisons, and either show a regime where full covariance helps or reduce the claim.

### M8. Uncertainty quantification is not calibrated where the method is used

- The calibration study has 40 trials on one pilot plan. Test size 5.0% is 2/40 (95% interval 0.6–16.9%). Under AR(1) with HAC it is 6/40 = 15% (5.7–29.8%), with 89.5% coverage. "Recovers" (line 255) and "substantially restores" (line 379) are too strong.
- The likely cause is the bandwidth, not the regularisation named at line 379. With 128-draw chains, `B = 5`. For a statistic with the chain's own autocorrelation (rho = 0.7), Bartlett weights capture a long-run factor of 3.38 out of 5.67. Use a data-driven bandwidth, batch means, or an initial-sequence estimator.
- Under i.i.d. draws, mean `Q/df` falls to 0.86 and 0.78 at N = 512 and 1024 (about 2.2 SE below 1 over 200 df), which suggests the working covariance becomes conservative.
- On Linespots, `Q/df = 1.59` over 21 df has p ≈ 0.04, and replicate 1 (2.13 on 7 df) has p ≈ 0.04. It is reported as if it passed.
- All real-data claims rest on three replicates. Table 6 reports 0.0341 ± 0.0406.

## Minor Issues

1. **Missing prior art.** Chen and Shao (1997) on normalizing-constant ratios across different dimensions is the direct precedent for Theorem 1 and the lifted bridge. Crooks (2000) and Shirts et al. (2003) give BAR on forward and reverse nonequilibrium work, the principled alternative to averaging two log estimates. Neal (2001) AIS, and the model-switch path-sampling line (Lartillot and Philippe 2006; Baele et al. 2013), which already estimates pairwise Bayes factors by tempering between models, are also absent.
2. **Baselines.** Table 1 lists "Independent Tempered SMC" at 57–72 nats RMSE with no comment; fix or remove it. BlackJAX SMC starts from `N(0, 3^2 I)` or a diagonal Gaussian with 512 particles and is not budget-matched (FEP uses 3.2x its evaluations on Linespots). No nested sampling, product-space or RJMCMC, or MBAR baseline appears, although the related work positions the method against them.
3. **Cost accounting.** A gradient is counted as one evaluation in the HMC arm and in the "7.01x fewer total calls" claim (line 345). Wall times include JIT in some columns and not others. Table 1's `Time (s)` mixes full-pipeline time (Gen. GLS) with solve-only time (Diag. GLS).
4. **Rounded-ratio drift** (line 249). From the archive the TVD ratios are 12.5x, 15.8x and 39.1x, not 12.6x, 16.0x and 38.6x.
5. **Unarchived numbers.** 36 edges / 17 cycles, `K ≈ 90` and `≈ 128`, the two `log Z` values, the sigma modes and 80.7-fold contraction, the `1.6e-7` eigenvalues, the Linespots tier counts (8 of 14; 11–12 of 14), and the four Jacobian shifts are not in `results/`.
6. **R-hat threshold.** Line 351 reports max R-hat 1.0143 as acceptable, while §4.4 treats 1.01 as the pass threshold.
7. **Line 136.** `g` is undefined. With the log-space `h` of line 121 the derivative is -1; `-g' = mu_f` holds only for the unlogged difference.
8. **Line 186.** "Deleting edge k (holding Omega fixed)" reads as using `Omega_{-k,-k}`; the identity needs `(Sigma_{-k,-k})^-1`.
9. **Algorithm 1** (line 207) omits the bidirectional Tier A check and the Warp-III trial described at lines 120–121.
10. **Theorem 1** needs joint measurability of `q` in `(theta_P, theta_S)`.
11. **Incremental attachment** (line 332). The 8.09x saving is against rebuilding the whole graph four times. The final graphs differ (31 vs. 25 edges) and there are three seeds.
12. **Linespots** (line 366). `u` is used before it is defined. Because the shifted target is not a generative density, the 0.9977 "posterior probability" and the TVD metric measure integration accuracy only; say so where TVD is reported.
13. **Pilot routing** uses the same pilot draws to fit pseudo-priors and to measure overlap, so routing is optimistic. The `var = NaN -> 1.0` GLS fallback in `assemble_edge_covariance` is undocumented.
14. **Notation collisions.** `C` (cycle, cycle matrix, mixture count, chain count), `M` (model count, model, `M_Omega`), `B` (incidence, bandwidth), `L` (Laplacian, Cholesky, chain length), `u` (Rosenbrock block, `Omega r`, Beta variable), `beta` (coefficients, temperature), `delta` (bias, shift).
15. **Rendering.** Line 351 `` `${1,2,3,4,5}` `` prints a stray dollar sign. Line 360 `` `max z_e^"bi" > 3.0` `` prints Typst source. Line 226 cites `run_bench.py:135-184`, which no longer matches (the function starts at 141); line references to code do not belong in the paper.

### Prose and AI tells

- The abstract is one 525-word paragraph with more than 40 numbers. Cut it to the method, one synthetic result, the real-data outcome, and the diagnostic limits.
- Stock intensifiers: "strictly" 15 times, "exact/exactly" 32 times (including two theorem titles), "severe" 6 times, "silent" 7 times, "genuine", "real un-injected" 5 times. Table 7's column header "Organic Sampler Proof" should be "Sampler evidence".
- Name inflation: "Generalized DiffNet GLS Laplacian solver" is GLS on a graph, and DiffNet concerns allocation rather than the estimator. The subtitle's "Bidirectional Holonomy Diagnostics" merges two different statistics.
- Code in prose: `tier_b_mode = "warp3_adaptive"`, `max_refine_rounds = 0`, `reached_target = False`, numbers in code font, and `->` arrows (`188.02 -> 0.1055`).
- Revision residue: "avoiding the oversized `1e-5` ridge that distorted..." (line 362), "Naive vs. Safe" (Table 7), "safety fix".
- Defensive framing: the section title "Related work and novelty boundaries", "We credit @...", "We address all five problems", and "Four practical limitations remain" followed by a fifth ("In addition").
- Sentences such as lines 120–122 and 128 run past 100 words with nested parentheses; split them.

## Verified Strengths

- **Numbers match the archive.** I recomputed the abstract and body figures for Tables 1–9 from the CSV/JSON files: 6.6x, 6.4x, 44.4x, 29.0x, the coupled-control gains, the calibration rates, the Tier C bias/SD/RMSE, 23/36 and 47/48, 8.68x, 18.0x, 20.6x, 7.01x, 1,783x, 254x, 388x, 501x, 278.7x, 30.5x and 72.6x all reproduce. The only drift is item 4 above.
- **Tests pass.** 11/11 in `test_model_fep_graph.py` under the Harlequin environment.
- **The algebra is correct.** Theorems 1–3, the ridge residual-covariance identity in the pseudo-prior fit, the BAR and direct-IS influence functions, and the structural-tie result all check out.
- **Evaluation counts include Phase 1.** `plan_evals` covers pilot routing, Warp-III trials and ladder discovery, and on the synthetic benchmark the independent baselines are matched to that total.
- **Pilot/execution separation is implemented**, and the same pilot and execution chains are given to the graph and the independent bridges.
- **The tie analysis is a real contribution.** Computing equivalence classes from the cycle matrix and reporting unique, tied and shortlist rates separately is more careful than usual practice. M1 applies that analysis to the paper's own headline.
- **Negative results are reported.** The factored baseline, the Gen-vs-Diag null, the single-mode pilot failure, the persistent `z_bi` alarms, the Linespots empirical-Bayes caveat and the starting distributions of the SMC baselines are all in the text. The problem is that the abstract and conclusion do not reflect them.
- **`_combine_loeo_and_bi_z` is numerically stable** for large scores, so the refinement argmax does not saturate.
