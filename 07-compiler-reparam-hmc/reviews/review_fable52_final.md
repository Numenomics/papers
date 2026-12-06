# Review: "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo" (Paper 07)

Reviewer: Claude Fable 5.2 (adversarial top-venue review, JMLR / NeurIPS / JRSS-B standard)
Date: 2026-12-06
Scope: `manuscript/main.typ` audited against `results/` and `code/`. Line numbers refer to `main.typ`.

## Verdict: Major Revision

The arithmetic in the paper is clean: every number I checked in the text and in Tables 1 to 5 reproduces from the checked-in CSV/JSON files, the 17 tests pass, and the derivative identities are correct. The problems are in what the numbers mean. One pass of the pipeline demonstrably harms the flagship `posteriordb` target, the headline ratios depend on a 600-draw horizon and on non-converged baselines, the wall-clock bake-off cannot support its claims, and the scope claim ("arbitrary unconstrained `log_prob` callables") fails under small changes of syntax, units and rotation. None of this is fatal to the idea, but the abstract and conclusion do not survive as written.

What I ran (paper code unmodified, `harlequin/.venv`, JAX 0.12.1, BlackJAX 1.7.1):

- `pytest code/python/test_compiler_reparam.py`: 17 passed.
- `compile_reparameterization` on 15 variants of the paper's own synthetic targets (compile only; results in Major 5).
- `eight_schools_centered` with the paper's harness (`run_nuts_on_density`, seeds 7/107/207, 4 chains, 600 draws), once with the paper configuration and once with `enable_flat=False` (results in Major 1).

---

## Major Issues

### 1. Pass 2a causes the Eight Schools divergences, and nothing guards it (L194, L226, L264)

The paper reports 153 residual divergences on `eight_schools_centered` and says that testing whether disabling Pass 2a helps "remains open" (L264). I ran that test. My rerun of the paper configuration reproduces the published numbers exactly.

| Configuration | Divergences (seeds 0/1/2) | Bulk ESS/1k total grads (mean) | Max R-hat | Max abs(z) (mean) |
|---|---|---|---|---|
| Paper config (Pass 2a on, edge `9 -> 0`, q = -2.85) | 83 / 39 / 31 = 153 | 10.88 | 1.006 | 0.061 |
| Pass 2a disabled (`enable_flat=False`) | 0 / 2 / 0 = 2 | 40.26 | 1.004 | 0.037 |

Pass 2a fits a quadratic shear from `log tau` to a single school effect (coordinate 0 only) on a model that has no ridge. It costs a factor of 3.7 in efficiency and produces 98.7% of the divergences. Without it, the compiler on the centered model beats diagonal NUTS on the hand-written non-centered model (40.3 versus 32.69), which is a much stronger result than the one in the paper.

The same spurious edge appears on an Eight-Schools-like model with Student-t(4) random effects (`9 -> 0`, q = -3.17), so this is not a one-off. The Colab run is worse (271 divergences, 7.84 ESS/1kG, L255).

Actions:
- Add a per-pass ablation table for all 11 targets (Pass 1 only, Pass 1 + 2b, full).
- Give Pass 2a an accept/reject gate, for example require that the edge lowers `rho_aff` or the score-nonlinearity residual, and never fit an edge whose parent is a detected scale parent.
- Rewrite L264. The divergences are a defect in Pass 2a, not an open question.

### 2. The headline ratios depend on the 600-draw horizon, the warmup asymmetry and failed baselines (L10, L176, L222-228, L274)

(a) Horizon. Baselines spend 18% to 90% of their gradients in a fixed 400-step warmup, and the compiler gets 150 steps on 8 of 11 targets. With only 600 draws per chain, "ESS per total gradient" mostly measures warmup cost. Sampling-phase efficiency (min bulk ESS per 1,000 sampling gradients, computed from `bench_results.csv`):

| Target | Compiler | NUTS dense | Laplace + NUTS | Compiler / dense | Paper's total-cost ratio vs dense |
|---|---|---|---|---|---|
| `linespots_beta_glmm` | 41.2 | 45.9 | fails | 0.90 | 2.7 |
| `bodyfat_gamma` | 168.8 | 192.0 | 279.0 | 0.88 | 1.7 |
| `ill_cond_gaussian_100d` | 79.9 | 59.3 | 107.8 | 1.35 | 10.9 |
| `blr` | 175.7 | 9.5 | 206.9 | 18.5 | 24.8 |
| `mixed_hierarchical_funnel` | 119.3 | 37.0 | 33.6 | 3.2 | 9.0 |

On both real-world case studies dense NUTS is the more efficient sampler once warmup is paid, so the lower end of "1.7x to 5,414x over dense NUTS" inverts for longer chains. The compiler at W = 150 is also 15% to 39% less efficient per sampling gradient than ungated Laplace at W = 400 on all three affine-only targets, which means the 150-step tier ships a worse-tuned sampler. Report sampling-phase efficiency next to total cost, and show the break-even chain length.

(b) Non-converged denominators. The 582x, 1,366x, 1,719x and 5,414x figures divide by ESS estimates of 13 to 47 from chains with R-hat between 1.13 and 1.65. Those estimates are not meaningful quantities. L182 concedes this only for R-hat >= 1.4, a threshold far above the 1.01 of the cited Vehtari et al. (2021); the 10D funnel baselines (1.126 to 1.197) and `eight_schools_centered` diagonal NUTS (1.144) fall under it and are still used as denominators. Remove these ratios from the abstract and conclusion and report "baseline did not converge in budget".

(c) The affine-only gains belong to Laplace preconditioning. On `ill_cond_gaussian_100d`, `blr` and `bodyfat_gamma` the compiler is within noise of, or worse than, plain Laplace + NUTS (L242 says so). Yet 54.6x, 24.1x and 17.2x count toward the "5.1x to 1,719x" compiler range in the abstract.

(d) Baseline tuning. 400 warmup steps is below the Stan default of 1,000, and dense NUTS on a 6D regression reaching 5.5 ESS/1k means its metric never adapted. No baseline was run with a raised `adapt_delta`, a Pathfinder or L-BFGS initialisation, or the compiler's W = 150.

(e) Unreported wall-clock losses in the local suite. `bodyfat_gamma`: compiler 428.8 ESS/s versus dense NUTS 863.9 and Laplace 1,113.9; L228 says the compiler is "beating" dense NUTS. `eight_schools_noncentered`: 134.9 versus 174.3 (0.77x). The local ESS/s column is in any case dominated by a 3 to 5 s JIT constant (Laplace on `eight_schools_noncentered` has 2.5x lower gradient efficiency and 1.5x higher ESS/s), so it should be dropped or replaced by warmed timings.

### 3. The four-engine bake-off does not support its wall-clock claims (L10, L251-255, L276, Table 5)

(a) The timings are not trustworthy at this scale. On `eight_schools_noncentered` the compiler and BlackJAX run the identical computation (same draws, same min ESS 1,685 / 1,189 / 1,300), yet "warmed" wall times are 0.563 / 1.147 / 0.269 s versus 0.110 / 0.108 / 0.091 s. The paired control therefore shows a 4.6x apparent speedup with no algorithmic difference. L253 mentions this in a subordinate clause; it is in fact a calibration failure for every BlackJAX comparison, including the two targets where BlackJAX is the "fastest baseline" (4.5x and 15.9x). The other BlackJAX rows also show 2x within-engine spread (Rosenbrock 3.20 / 1.90 / 1.62 s).

(b) Fixed overheads dominate. Five of six targets finish in 0.07 to 2.6 s. For CmdStan, the timer in `run_cmdstan_bench.py` wraps process launch and CSV round-trip. 273x on a 0.13 s run is not a throughput measurement. Use at least 10^4 draws, repeated timings, and report spread.

(c) Backend and method are confounded. On `bodyfat_gamma`, BlackJAX and `nutpie` have the same gradient efficiency (7.8 versus 7.1) and differ 3.6x in ESS/s. "57.1x over `nutpie`" is roughly 16x method times 3.6x backend. L251 says the design "separates" these effects; it does not. Only compiler versus BlackJAX, or gradient counts, are like-for-like.

(d) "Outperforms on all 6" (L10, L253, L276). The sixth is 1.06x with seed ranges that overlap ([10,989, 15,247] versus [10,250, 14,233]), on a target where the compiler is the identity. That is a tie between JAX and Rust. On gradient efficiency the compiler loses to `nutpie` there (0.76x, L255).

(e) Selective cold-run comparison (L255). The sentence compares "Phase 1 plus warmed sampling, excluding XLA JIT" for the compiler against full C++ build plus sampling for Stan and `nutpie`, and omits BlackJAX. On that same metric BlackJAX beats the compiler on three of six targets: `eight_schools_centered` 403.9 versus 43.3, `eight_schools_noncentered` 2,953 versus 619, `bodyfat_gamma` 1,223.8 versus 402.8. Also, a Stan build is reused across data sets, while Phase 1 depends on the posterior and must rerun for every data set, so "one-time per-model compilation" (L251) does not describe Phase 1.

(f) Reproducibility. No script in the repository produces `colab_sota_nuts_bakeoff.csv` (only `code/R/analyze.R` reads it). I cannot check how "warmed" was measured, how `nutpie` and CmdStan were initialised, or the stated density parity. The VM is one physical core with two threads running four chains (per `papers/results/colab_sota_nuts_bakeoff.md`); L251 says only "2 vCPUs".

(g) Cross-environment instability. `eight_schools_centered` moves from 10.88 ESS/1k and 153 divergences (JAX 0.12.1) to 7.84 and 271 (JAX 0.11.1), and the BlackJAX baseline from 0.65 to 1.17. Three seeds do not resolve these ratios.

### 4. Convergence and accuracy evidence is weaker than presented (L170-188, Table 3)

(a) Initialisation is asymmetric and undisclosed. `run_nuts_on_density` draws `init_pos ~ N(0, 0.25 I)` in the coordinates of the density it is given. For the compiler and Laplace runs that is z-space, so chains start within half a posterior standard deviation of the Phase-1 mode. Baselines start at `N(0, 0.25 I)` in raw unconstrained space. This is a warm start for the compiler, and under-dispersed starts blunt split-R-hat, the paper's only convergence evidence on four targets. The `overdispersed_init` option advertised at L270 is never used in the benchmark. State the initialisation, and rerun with over-dispersed starts in theta-space for all methods.

(b) The flagship 100D funnel (1,719x / 5,414x) and the 12D mixed funnel have no accuracy check at all. Both are synthetic; a long reference run is cheap.

(c) The funnel accuracy metric is uninformative. Table 3 shows a maximum SD error of 0.371 (10D) and 0.752 (20D) for the compiler, with no comment in the text. With `v ~ N(0, 9)` the fourth moment of a child is `3 exp(18)`, so the relative error of a sample variance from 7,200 independent draws is about 180%. Check instead the `v` marginal and the standardised children `x_i exp(-v/2)`, or quantiles.

(d) The compiler's own R-hat exceeds 1.01 on `hierarchical_funnel_100d_2parent` (1.012), `mixed_hierarchical_funnel` (1.010), and in Colab on `eight_schools_centered` (1.017) and `linespots_beta_glmm` (1.012), with divergences on three of these. "Exact" appears 37 times in the manuscript; exact invariance of the kernel does not make a run with 153 to 271 divergences unbiased.

### 5. Scope is overclaimed; detection is brittle to syntax, units and rotation (L10, L31, L66, L274)

Compile-only checks with the paper's code:

| Variant of a paper target | Outcome |
|---|---|
| Neal's funnel, scale written `softplus(v)` | All 10 coordinates tainted, Pass 1 finds nothing, identity map |
| Neal's funnel, scale written `jnp.power(10, v/2)` | No `exp` primitive, Pass 1 skipped, identity map |
| Rosenbrock, each pair rotated by 10 degrees (or 45) | No edges, `rho_aff` = 39.6, identity map |
| Cubic ridge `y = x^3` | Identity map |
| Mixed funnel, data in units x 0.01 (priors rescaled) | Data-poor lambda = 0.586 instead of 1.00, anchor -2.48 where equivariance requires about -4.45, W = 400 |
| Mixed funnel, data in units x 100 | Anchor hits the `[-4, 4]` clip (true value about 4.77) |

Falling back to the identity is safe, but these results contradict "arbitrary unconstrained log-density functions". The method needs an axis-aligned log-scale coordinate, written with `exp`, with posterior mass within a few units of the origin. The paper proves permutation equivariance (Proposition 2) and is silent on the lack of translation, scale and rotation equivariance, which matter more in practice.

Related points:

- "White-box dataflow taint analysis" (L33, L66) is a presence check for `exp` plus one numerical gradient of the `exp` inputs at one point. Everything else is black-box derivative probing. For log-link GLMs it narrows nothing: on `bodyfat_gamma` all 15 coordinates are tainted and Phase 1 spends 27 Hessians (999 gradient equivalents) to conclude that Pass 1 is off.
- The implementation has roughly 20 constants that the manuscript does not state: ratio threshold 1.15, consistency tolerance 0.05, alpha range [0.15, 3.0], snapping alpha to {0.5, 1, 1.5, 2} within 10^-3, snapping location weights to +/-1 within 0.02, the hub rule (at least 3 children, 2 negative couplings, 1.5 x median A), the 8-candidate cap, the -0.25 screening threshold, a second ridge criterion `t_ij / (2 P_ii) > 0.15`, and L-BFGS iteration caps of 35, 60 and 100.
- All thresholds, stated and unstated, were set on the same 11 targets that are reported. The gate at 0.40 sits between 0.344 and 0.549. There is no held-out model. Evaluate on a frozen configuration against a broad `posteriordb` sweep and report the fraction of models helped, unchanged and harmed.
- Four of the six synthetic targets (both Neal funnels, Rosenbrock, the Gaussian) lie exactly in the map family: the pullback is exactly standard normal (`rho_aff` about 10^-15, q = 1.0000, alpha snapped to 0.5). They show the passes are implemented correctly. They are not evidence of performance on realistic posteriors.

### 6. Theorem 2 does not establish what its title says (L74-97, L103)

- "Optimal" refers to stationarity of one diagonal Hessian entry with respect to `u_k` at one point. The funnel pathology is the dependence between child and parent, that is the off-diagonal terms in `(u_i, u_k)` and `(u_i, u_m)`, which the theorem does not consider. No optimality criterion is stated, such as condition number of the pullback Hessian or a divergence to a Gaussian. Either prove a statement about such a criterion or rename the result.
- The map applies the full location weight `c_im` (1 in every benchmark) whatever lambda is. For intermediate shrinkage this combines full location non-centring with partial scale non-centring. The partial non-centring results the paper cites weight the location by the same shrinkage fraction. The claim at L97 that the theorem "recovers the classical Bayesian shrinkage factor" needs a derivation or a precise pointer.
- The deployed algorithm (L103) does not use lambda*: it snaps to alpha above f = 0.80 and to 0 below f = 0.08. In 10 of 11 benchmarks every lambda is alpha or 0. The interior formula is exercised only on `linespots_beta_glmm` (lambda in [0.12, 0.21]), which has no reference posterior and where the compiler has 17 divergences against 0 for diagonal NUTS. The theorem's regime is therefore untested. A simple fix: sweep `sigma_y` in the mixed funnel through the intermediate range and compare lambda* against lambda in {0, alpha} and against a grid optimum.
- `B_i` is read from Hessians at `t e_k` with all other coordinates at 0. For non-Gaussian likelihoods `B_i` depends on the linear predictor, and the origin of unconstrained space can be far from the posterior. The assumption that `P_ii` depends on `theta` only through `theta_k` should be in the theorem statement and discussed for the Beta GLMM.

### 7. Missing comparisons

- Hand-written non-centring is what practitioners do. The paper has the data (NUTS on NCP: 32.69; compiler on CP: 10.88) and avoids the comparison at L186 on the grounds that the coordinates differ. Compare on the shared constrained quantities (`theta_j`, `mu`, `tau`).
- No empirical comparison with the methods the introduction positions against: VIP, NeuTra or another flow, Pathfinder initialisation, or normalising-flow adaptation in `nutpie`. Only Laplace, which the compiler contains, is compared.

---

## Minor Issues

1. Theorem 1 (L45-62) is the change-of-variables formula. It bundles a cost claim ("O(d^2)") into a theorem. It assumes C^1 maps, but HMC needs the gradient of `log|det DT|`, so C^2. "Smooth, surjective diffeomorphism" (L10, L31) is redundant. The Linespots density is not smooth (`clip` on the Beta mean), so the standing assumption at L37 fails for one benchmark; say so next to the theorem.
2. Proposition 1 proof (L124): "Both remainder conditions are necessary" is supported by an example that violates only the third-derivative condition. The conditions are sufficient, not necessary.
3. Proposition 2 (L144-150) assumes equivariance of Passes 1 and 2a and proves the easy remainder. "Exact deterministic" holds in exact arithmetic; the tests use 10^-6. The proof says L-BFGS; the code calls SciPy L-BFGS-B with an iteration cap.
4. Mode finding never checks convergence (`res.success` is ignored). `ill_cond_gaussian_100d` and `linespots_beta_glmm` use 105 and 111 evaluations against a 100-iteration cap. Indefinite Hessians are clipped to the floor without a warning.
5. Gate condition at L140: "`rho_aff <= 0.40` (and `kappa >= 2.0` or `||w*||/sqrt(d) >= 0.5`)" is ambiguous; the Algorithm box (L161) has the right form.
6. Cost weights (L182): `grad(trace(H))` at 2d gradients is optimistic for a third-order quantity (closer to 6d). Raw counts are reported, which helps; state that the weights are lower bounds.
7. L251: "Exact log-density parity ... <= 4.0 x 10^-5" contradicts itself. Float64 parity should be near 10^-10; explain the gap (dropped constants, data rounding). No parity artefact is in `results/`.
8. L176 gives JAX 0.12.1, L251 gives JAX 0.11.1. Say that the two suites ran on different versions.
9. The Linespots response is clipped to `[1e-5, 1 - 1e-5]` in `models.py`; L188 mentions only the clip on the mean.
10. ESS is uncapped up to 10 S (L182). Several headline values exceed the number of draws (for example 4,828 from 2,400 draws on `bodyfat_gamma` at W = 400). State how often this happens; "antithetic bulk trajectories" (L228, L242) is asserted without evidence.
11. Three seeds; no intervals in the text. Ratios are ratios of three-seed means.
12. Table 3 omits Laplace + NUTS although the text discusses its accuracy failures.
13. Provenance: `bench_results.json` records `git_rev: d16c1f1`, a commit that predates the paper's code (first committed in `b5a5945`). `results/cmdstan_sota_bench.*` is a superseded local run still in the directory. `README.md` says the manuscript is "to be authored" and describes an independence-MH step that does not exist.
14. L253: "restoring R-hat = 1.017" on `eight_schools_centered`. 1.017 is above 1.01, with 271 divergences.
15. L280 (AI disclosure): "All mathematical derivations ... were audited and verified programmatically" overstates what a test suite can verify. Say who checked the proofs.

### Prose and remaining AI-writing tells

16. Abstract (L10) is 334 words, with 12 thresholds and version numbers. Cut to about 150 words and move constants to the method section.
17. L33 (261 words) and L251 (266 words) are single paragraphs. L222-228 carry about 30 numbers each and repeat the tables. Keep one or two numbers per target in the text.
18. Inflated or loaded terms: "exact" (37 uses), "white-box" (10), "restoring" (10), "zero-overhead" (L45), "Optimal" (L74), "SOTA" (L259), "uncontended ... idle" (7 uses, repeated in abstract, body, caption and conclusion), "collapses" (5), "identity restoration control". Use plain descriptions.
19. Stacked noun strings: "approximate Laplace-marginalized mode anchoring", "3-gradient empirical score-discrepancy gate", "total-cost-accounted minimum rank-normalized split bulk-ESS".
20. Closing sentence at L276 ("thus provide large, backend-complementary gains") is a slogan and not supported by the bake-off design. Delete or replace with the measured gradient-efficiency result.
21. Abstract: "outperforms ... on all 6 ... and 1.06x parity" says two different things in one sentence.
22. Section 4.4 title names two engines; the section compares four.

---

## Verified Strengths

- Numerical fidelity is high. I recomputed from `bench_results.csv`, `compiler_summary.csv`, `ablation_warmup.csv` and `colab_sota_nuts_bakeoff.csv` every ESS/1k value, ratio, R-hat, divergence count and wall time quoted in L194-255 and found no transcription error. Table 5 matches the CSV for all 24 rows; the compile-time ranges and the 3.68x to 512x and 3.85x to 273x ranges are correct as arithmetic.
- The local benchmark is reproducible. My rerun of `eight_schools_centered` returned the published divergences (83 / 39 / 31) and 10.88 ESS/1k exactly.
- The 17-test suite passes and covers round-trip inversion, log-Jacobian against `jacfwd`, target invariance, and the diagnostics.
- The derivations are correct as stated: the four-point recovery of `(alpha_i, A_i, B_i)`, the formula for lambda*, the log-Jacobian of `T_nc`, the identities `T_cpp = -4bq` and `Q_pppp = 24 b q^2`, the multi-child splitting condition with its worked example, and the unit Jacobian of `T_flat`.
- Phase separation is sound. `T` is frozen before sampling and the code samples the unpenalised pullback; the marginalisation penalty is used only in Phase 1.
- Total-cost accounting charges Phase-1 work and records raw primitive counts next to the weighted totals.
- The paired identity control on `eight_schools_noncentered` (same callable, same seeds, identical draws) is good practice. It is also what exposed the timing artefact in Major 3(a).
- The manuscript volunteers counterexamples for its own heuristics: the `rho_aff = 0` quartic example, the stationary-point taint miss, tie-breaking, and the warmup ablation that attributes the affine-only gains to the schedule.
- The core idea has merit. With Pass 2a disabled, automatic non-centring of centered Eight Schools from a bare log-density beats NUTS on the hand-written non-centered model on gradient efficiency, with 2 divergences in 7,200 draws. That result, properly ablated and tested on held-out models, is the paper.
