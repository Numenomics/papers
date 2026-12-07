#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Fuzzing Bayesian Samplers with Invertible Pushforward ASTs",
  subtitle: "Silent Failures, Init Traps, and What Actually Broke",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    Split-$Rhat$ and Pareto $khat$ can both look clean while a Bayesian sampler misses an entire mode. To study these *algorithmic silent failures* without running slow reference MCMC inside an inner loop, we built Bayes-AFL: a pushforward diffeomorphism AST with analytical log-densities, gradients, fast i.i.d. reference draws, and a latent-space component-mass discrepancy (Mode-TVD). Across three 32-iteration 3D CPU campaigns, seeded Bayes-AFL finds 18/96 solvable silent failures (15/96 at $e_"true" < 0.25$ from a distinct solver family) versus 6/96 for unguided Random AST sampling, but curated seeding confounds the contrast and the difference is not statistically significant ($p approx 0.25$). On 115 cross-library runs in BlackJAX and NumPyro, 6/50 fuzzed 3D panel runs fail silently (4/5 configurations), while three hand-written suites trigger silent failures in 14/20 oracle-solvable, 6/15 hierarchical, and 21/30 unverified stress runs. Most of those failures trace back to single-basin or $cal(N)(0, I)$ initialization on separated mixtures rather than nonlinear warps (7/10 frozen panel targets have no nonlinear warp). We document what the harness revealed, how `numenomics`'s Rust port upgraded shrinking to full Zeller `ddmin` with mixture-component pruning and non-vacuous `checks_run > 0` guards, and what remains open.
  ],
  keywords: (
    "Bayesian inference",
    "fuzzing",
    "silent failures",
    "normalizing flows",
    "delta debugging",
  ),
  bib-path: "/03-bayes-afl/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.2pt)

= Why Fuzz Bayesian Samplers?

Convergence diagnostics such as rank-normalized split-$Rhat$ @vehtari2021rhat and PSIS Pareto $khat$ @vehtari2024psis share a structural blind spot. When all chains start inside one basin of a multimodal posterior, split-$Rhat$ stays near $1.00$ despite severe bias @pompe2020framework; when a Laplace or variational proposal misses an isolated mode or heavy tail, $khat$ inspects only the sampled support and can stay below $0.50$. We call this an *algorithmic silent failure*: a solver reports clean diagnostics ($Rhat <= 1.05$ with zero divergences, or $khat <= 0.50$) while its posterior discrepancy exceeds $tau_"err" = 0.25$.

Testing for silent failures requires a dynamic target space. Static corpora (`posteriordb` @magnusson2025posteriordb, Inference Gym @sountsov2020inferencegym) cluster in familiar geometries, whereas syntactic PPL fuzzers like ProbFuzz @dutta2018probfuzz and Storm @dutta2019storm focus on compiler/runtime bugs or cross-PPL discrepancies, and Simulation-Based Calibration (SBC) @talts2018sbc @modrak2025sbc checks rank exchangeability averaged over a single fixed model. Building an evolutionary fuzzer for posterior geometry hits three practical walls:
1. Reference MCMC inside the fuzzing loop is too slow ($10^5$ draws per candidate).
2. Unconstrained error maximization synthesizes numerically broken or universally intractable traps.
3. Stacked warps hide which geometric feature caused a failure.

Bayes-AFL addresses these with an invertible pushforward AST, latent-space Mode-TVD, an Oracle Solvability Gate, and budgeted AST shrinking—paired with an adaptive 3-stage router (BayesSort) evolved across three generations. This note summarizes the harness, reports candidly what worked and what did not, and details the Rust upgrades in `numenomics`.

= The Pushforward AST and Mode-TVD Harness

Instead of mutating PPL source code, Bayes-AFL mutates a typed pushforward program $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 12]$:
- *Base mixture $B$:* $M in [1, 5]$ components ($pi_m >= 0.05$, $mu_m in [-6, 6]^D$, $sigma_m in [0.1, 5.0]^D$) from diagonal Gaussian or independent Student-$t$ ($nu >= 2.5$).
- *Smooth $C^infinity$ warps $T_k$ ($K <= 6$, capped at $5$ during mutation):* five core primitives (`FunnelWarp`, `RosenbrockShear`, `SinhArcsinh`, `PlanarPinch`, `OrthogonalMix`) plus three Stan-like hierarchical primitives (`PartiallyCenteredGroupFunnel`, `LocalGlobalHorseshoeWarp`, `CorrelatedLogisticSkewBlock`).
- *Arbitrary offset $c in RR$:* hidden log-normalizing constant.

Every primitive except `PlanarPinch` has a closed-form inverse (`PlanarPinch` inverts its 1D projection $g(s) = s + alpha tanh(s + b)$ via 8 Newton steps to $< 2 times 10^(-15)$ error). Drawing $z tilde B$ and setting $theta = (T_K compose dots.c compose T_1)(z)$ yields fast i.i.d. reference draws, analytical log-densities via change of variables, and analytical VJP gradients (verified against central differences to $4.52 times 10^(-9)$ and against `jax.grad` to $1.04 times 10^(-12)$).

*Latent-space Mode-TVD.* Nearest-centroid mode assignment breaks down when nonlinear warps bend modes around one another. Because $T^(-1)$ is known, we pull weighted solver draws back to latent space $z_n = T^(-1)(theta_n)$ and evaluate soft Bayes responsibilities $r_m(z) = pi_m p_m(z) / p_B(z)$:
$ hat(pi)_m := sum_(n=1)^N tilde(w)_n r_m(T^(-1)(theta_n)), quad "TVD"_("mode") := 1/2 sum_(m=1)^M |hat(pi)_m - pi_m|. $
Mode-TVD is unbiased for exact i.i.d. draws and consistent for ergodic MCMC or self-normalized IS, even when components overlap. It is identically zero when $M = 1$, so Tier A pairs it with shape metrics against $N_"ref" = 800$ exact draws: $e_"true" := max("NED", "NQE", "TVD"_("mode"))$ (in practice governed by NQE and Mode-TVD, since NED sits near $0.002$ on exact draws and $0.21$--$0.24$ on single-mode collapse). Tier B and Static suites replace NQE with $0.5 dot "SWD"$ and nearest-centroid TVD, while `posteriordb` uses $max("RMS mean z-error", "RMS SD rel. error")$; rates are therefore not directly comparable across suites.

*Hygiene, Solvability, and Coverage Scheduling.* Each candidate passes a Red Hygiene gate (bounds, round-trip error $<= 10^(-4)$, Jacobian check, 99th-percentile gradient norm $<= 500$, 64-sample covariance eigenvalues in $[10^(-4), 10^4]$)—though because mutation clips to bounds first, Red Hygiene passes 100% of candidates in every campaign and is untested as an adversarial filter. Silent failures then enter an Oracle Solvability Gate ($e_"true" <= tau_"orc" = 0.35$) backed by a 16-start mode scout, Diagonal Laplace IS (400 draws), and either Tempered SMC (280 particles, 14 stages) or Local HMC. Using $tau_"orc" = 0.35 > tau_"err" = 0.25$ is a practical solvability ceiling rather than a strict dominance proof. Parent selection hashes solver behavior into a 6-tuple diagnostic bitmap and weights parents by branch rarity, signature novelty, dual-mode attack fitness, silent-failure margin, and oracle feedback.

= What Actually Happened in Fuzzing and Cross-Library Runs

All core CPU experiments ran on an AMD Ryzen 9 5900X (`code/python/run_bench.py`, ~77 s; `run_hier_fuzz.py`, ~58 s; `run_sota_posteriordb.py`, ~855 s).

== Coverage Guidance Did Not Beat Random AST

@tab-campaign and @fig-discovery compare 3 seeds $times$ 32 iterations ($96$ evaluations) of seeded Bayes-AFL in 3D against unguided Random AST sampling and a 4-target 10D static suite.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Seeded Bayes-AFL vs. unguided Random AST in $D = 3$ (mean $plus.minus$ SD across 3 seeds, 32 iterations each) and the 4-target 10D static suite.],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 96%),
  caption: [3D fuzzing progress over 32 iterations (mean $plus.minus$ SE across 3 seeds). Seeded Bayes-AFL finds 18/96 solvable silent failures (15/96 at $e_"true" < 0.25$ from a distinct solver family) vs. 6/96 for Random AST ($p approx 0.25$, confounded by $S_0$ seeding).],
) <fig-discovery>

Seeded Bayes-AFL finds 18/96 solvable silent failures (per-seed `11, 4, 3`, 94.7% oracle pass rate on silent hits) versus 6/96 for Random AST (per-seed `3, 1, 2`, 50.0% oracle pass rate), while Random AST visits more raw bitmap tuples ($26.7 plus.minus 2.1$ vs. $20.7 plus.minus 3.1$). Two facts keep us from claiming coverage guidance works:
1. *Seeding confound:* Bayes-AFL starts from two curated seeds $S_0$ (including a displaced $(0.75, 0.25)$ bimodal mixture, and all 18 guided hits have $M >= 2$), whereas Random AST draws 45% unimodal bases without $S_0$.
2. *No statistical significance:* With 3 seeds and high variance (11/18 hits in seed 0), the difference is not significant ($p approx 0.25$, Welch $t$-test). Furthermore, three of the 18 witnesses sit in $[0.25, 0.35]$ and two are witnessed by `pathfinder_is` (the same Diagonal Laplace IS family as Gen-1 Stage 1), leaving 15/96 vs. 6/96 under a distinct-family $e_"true" < 0.25$ rule.

== Budgeted Shrinking and the Frozen 3D Panel

On up to 4 promoted silent counterexamples per campaign, the Python runner runs a *budgeted greedy shrinking* pass (backward warp deletion plus $0.5 times$ and $0.75 times$ intensity trials, capped at 3 checks in 3D and 4 in 4D–5D). Across 11 promoted 3D cases, it cuts aggregate warps from 15 to 9 ($-40.0%$) and deformation intensity from $3.300$ to $1.293$ ($-60.8%$, @fig-shrinking). Crucially, the runner accepts `silent_fail or e_true >= 0.80 * orig_e` on one stochastic run and never re-tests silence afterward. On the 4D–5D hierarchical campaign (`run_hier_fuzz.py`, 72 evaluations, 9/72 solvable silent failures), shrinking four candidates (`hce_0`–`hce_3`) cuts warps from 10 to 8 and intensity by $48.9%$, yet blinded re-evaluation yields *0/12 silent failures* across Gen-1, BlackJAX NUTS, and Gen-3 (@tab-hier-fuzz).

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 96%),
  caption: [Budgeted greedy shrinking (3-check cap) across 11 promoted 3D counterexamples (7/11 simplified, 4/11 unchanged).],
) <fig-shrinking>

#figure(
  include "../results/tables/tab8_hier_fuzz.typ",
  caption: [Blinded re-evaluation of the four shrunk 4D–5D hierarchical candidates (`hce_0`–`hce_3`, all $q = 1.0$): 0/12 silent failures.],
) <tab-hier-fuzz>

The resulting frozen 10-case 3D panel (`results/panel_programs.json`) exposes the real culprit: *7/10 panel targets carry no nonlinear warp* (4 `Identity`, 3 `OrthogonalMix` only), and the 10 cases span only 6 distinct base mixture geometries (`ce_0`/`ce_1`/`ce_2` share base means and weights, as do `ce_4`/`ce_5` and `ce_6`/`ce_7`). On this panel (@tab-taxonomy, @fig-taxonomy), Diagonal Laplace IS fails silently on 4/10, Local HMC on 1/10 (`ce_0`, all 4 chains initialized at the first scouted mode $+ 0.15 cal(N)(0, I)$), Tempered SMC on 1/10 (`ce_7` at $e = 0.2554$, scored on its final stage only), and BayesSort Gen-1/Gen-2 on 3/10 (`ce_0`, `ce_1`, `ce_5`). Hardening BayesSort to Gen-3 (Phase-0 multi-start mode probe, spectral inverse-Hessian, chord valley test, and centered-prior SMC) yields 0/10 silent failures and 10/10 accuracy passes at 34,232 mean evaluations ($1.9 times$ standalone SMC), at the cost of flagging 4/10 accurate runs (`khat > 0.50`, leaving 6/10 strict passes). Under direct 8D fuzzing (24 evals/gen, @tab-coevolution), Gen-3 still commits 4/24 solvable silent failures (matching Gen-1's 4/24 and improving on Gen-2's 9/24) while raising accuracy passes to 15/24 (62.5%). On the 6-target Tier B calibration set (in-sample for Gen-3), Gen-3 achieves 6/6 strict passes at 24,066 mean evals vs. 17,968 for standalone SMC (also 6/6 strict).

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Single-run four-way outcomes on the frozen 10-case 3D panel (6 distinct mixture geometries). Standalone SMC scores its final stage only; Gen-3 scores its worst stage.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 96%),
  caption: [Four-way outcome breakdown on the frozen 3D panel. Gen-3 eliminates silent failures on the panel (0/10) at 34,232 mean evaluations while flagging 4/10 accurate runs.],
) <fig-taxonomy>

#figure(
  include "../results/tables/tab4_coevolution_redteam.typ",
  caption: [Direct 8D Bayes-AFL red-teaming (3 seeds $times$ 8 iterations $= 24$ evaluations per generation).],
) <tab-coevolution>

== Cross-Library Silent Failures: Initialization Traps and Hand-Written Suites

We ported all targets to pure JAX (matching NumPy to $< 2.7 times 10^(-15)$) and benchmarked five BlackJAX 1.7.1 / NumPyro 0.22.0 configurations across 121 single runs (@tab-sota-pdb, @tab-cross-redteam, @fig-cross-library):
- *Fuzzed 3D panel (50 runs):* 6/50 silent failures across 4/5 configurations. Single-run outcomes depend heavily on rotation and seed: `ce_0` and `ce_1` share the same unblinded density, yet BlackJAX NUTS (diag) flips from flagged pass on `ce_0` ($Rhat = 1.53$) to silent failure on `ce_1` ($Rhat = 1.006$, $e = 0.581$, `"TVD" = 0.286`). Why? All NUTS chains initialize from $cal(N)(0, I)$ while blinding shifts by $1.5 cal(N)(0, I)$ from an origin-centered majority mode—trapping chains in one basin.
- *Hand-written suites (65 runs, not fuzzer-discovered):* 14/20 silent on Oracle-Solvable Red-Team (including 4/4 for dense NUTS, though `os_0`/`os_1` are warp-free mixtures and `os_2_funnel_3d` has unblinded witness $0.314 > tau_"err"$), 6/15 silent on Stan-like hierarchical latent-class (where 1,024-particle SMC confirms only `stan_corr_logit_lc_4d` at $e = 0.173$; `stan_pcgf_lc_4d` flags at $e = 0.294, khat = 0.614$ and `stan_horseshoe_lc_5d` fails silently at $e = 0.544, khat = 0.000$), and 21/30 silent on the unverified Stress suite (0/30 accuracy passes, no oracle gate).
- *Diagnostic noise:* Raw-IS Multi-Path Pathfinder (bypassing PSIS) fits `pareto_khat` to rounding noise whenever weights are uniform ($"ESS"/N = 1.000$), producing arbitrary values (`0.00` to `8.52`) that flip silent/flagged labels on `ce_1` and `rt_0`. On `posteriordb`, BlackJAX NUTS (diag) commits 0/3 silent failures (`blr` $0.0275$, `low_dim_gauss_mix` $0.0222$, `eight_schools_centered` $0.0509$ flagged with 63 divergences).

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Five-sampler cross-library benchmark on the fuzzed 3D panel (50 runs) and three `posteriordb` models (6 runs).],
) <tab-sota-pdb>

#figure(
  include "../results/tables/tab7_cross_library_redteam.typ",
  caption: [Cross-library silent-failure rates across three hand-written suites (65 runs; not fuzzer-discovered).],
) <tab-cross-redteam>

#figure(
  image("../results/figures/fig5_cross_library_silent.svg", width: 96%),
  caption: [Cross-library silent-failure rates (Panel A) and mean reported evaluation budgets on the 3D panel (Panel B).],
) <fig-cross-library>

= How `numenomics` Upgraded the Fuzzer in Rust

Porting Bayes-AFL to Rust (`crates/numenomics-algo/src/bayes_afl.rs`) gave us a chance to fix three structural bugs in the Python prototype:
1. *Full Zeller `ddmin` + mixture-component pruning (`shrink_failing_program`, lines 2899–2995):* Instead of a single greedy backward pass capped at 3 checks, the Rust port runs true partition-refining `ddmin` over diffeomorphism layers (trying complement drops with `n_chunks` doubling on failure, plus dropping the final layer if 1 remains), *then* prunes redundant mixture components when $K > 1$ (re-normalizing weights and checking grammar bounds), and finally shrinks warp intensities toward identity at factors `0.5` and `0.75`—reverting to the original program if Red Hygiene fails.
2. *Non-vacuous `checks_run > 0` guard (lines 3647–3685):* If every candidate is rejected by hygiene (`checks_run = total_evaluated - hygiene_rejected == 0`), the Rust harness refuses to report `passed = true` (`passed = checks_run > 0 && findings.is_empty()`) and emits an explicit `"inconclusive: 0 of N candidates passed hygiene (checks_run=0)"` refusal.

= Next Steps

To turn this harness from a diagnostic prototype into a rigorous falsification tool, four concrete upgrades are needed:
1. *Stein-audited targets (`#50`):* Add kernelized Stein discrepancy / score-based audits so targets without closed-form pushforward inverses can still be checked for mode and tail collapse.
2. *Statistical `ddmin`:* Replace single-run `reproduces_failure` checks inside `shrink_failing_program` with replicate-seeded confirmation so shrunk candidates actually preserve silent-failure probability.
3. *Stronger oracles (`#06`/`#22`):* Enforce $tau_"orc" < tau_"err"$ using a solver family distinct from the target under test, and run matched-$S_0$, 20+ seed ablations with overdispersed NUTS initialization sweeps.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
