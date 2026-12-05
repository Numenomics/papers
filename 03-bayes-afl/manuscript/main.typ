#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference",
  subtitle: "Exposing and Hardening Algorithmic Silent Failures via Exact Pushforward Diffeomorphisms",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  abstract: [
    Standard Bayesian convergence diagnostics such as split-$Rhat$ and Pareto-smoothed importance sampling ($khat$) can report clean convergence while a sampler misses entire modes or distorts posterior mass. On a 3D two-component Gaussian mixture discovered by our fuzzer, four window-adapted BlackJAX NUTS chains achieve split-$Rhat = 1.006$, zero divergences, and minimum ESS $285.2$, yet miss component weights by $0.272$ in total variation distance ($e_"true" = 0.551$). We introduce Bayes-AFL, a coverage-guided adversarial fuzzer that searches for compact, oracle-verified target densities triggering such algorithmic silent failures in MCMC, importance sampling, and adaptive routers. Bayes-AFL mutates a constructive pushforward diffeomorphism abstract syntax tree (AST) with exact analytical log-densities, exact gradients, and fast i.i.d. reference draws. Inverting draws back to the latent base yields exact soft Bayes responsibilities and a consistent latent-space Mode-TVD metric. To filter out degenerate or intractable targets, candidates pass empirical numerical hygiene checks and an Oracle Solvability Gate requiring at least one reference solver to succeed within budget, followed by budgeted Delta-Shrinking (`ddmin`) to simplify promoted targets. Across three 32-iteration 3D CPU campaigns, seeded coverage-guided Bayes-AFL finds 18/96 (18.8%, $6.00 plus.minus 4.36$ per run) oracle-verified silent failures versus 6/96 (6.2%, $2.00 plus.minus 1.00$ per run) for unguided Random AST sampling, with a 94.7% (18/19) silent-failure Oracle Gate pass rate (vs. 50.0%, 6/12). Delta-Shrinking removes 33.3% of warps and 53.9% of total deformation intensity across 11 promoted counterexamples. Co-evolving our adaptive router (BayesSort) to Gen-3 adds a Phase-0 overdispersed mode-probe, multi-diagnostic disagreement checks, and direct escalation to centered-prior Tempered SMC. On 10 shrunk 3D counterexamples, Gen-3 cuts silent failures from 50% (Gen-1) and 10% (Gen-2) to 0% (90% accuracy pass, 60% strict zero-alarm pass, mean $e_"true" = 0.136$), trading higher evaluation cost (32,575 mean evaluations) for reliability. Across six non-fuzzed Tier B test densities, Gen-3 achieves 6/6 strict passes and zero silent failures (matching standalone Tempered SMC and Gen-2 on accuracy pass at higher evaluation cost).
  ],
  keywords: (
    "Bayesian inference",
    "coverage-guided fuzzing",
    "silent failures",
    "normalizing flows",
    "delta debugging",
    "algorithm selection",
  ),
  bib-path: "/03-bayes-afl/manuscript/references.bib",
)

#show table: set par(justify: false)
#show table: set text(size: 8.2pt)

= Introduction

Applied Bayesian workflows depend on general-purpose inference engines such as NUTS @hoffman2014nouturn, Pathfinder @zhang2022pathfinder, and Sequential Monte Carlo (SMC) @delmoral2006sequential. Practitioners judge whether an inference run succeeded using post-hoc convergence diagnostics, primarily rank-normalized split-$Rhat$ @vehtari2021rhat, nested $Rhat$ @margossian2024nestedrhat, and Pareto-smoothed importance sampling shape $khat$ @vehtari2024psis @yao2018yes. These diagnostics catch many sampling defects, yet they share a structural blind spot. When all Markov chains are trapped inside one basin of a multimodal posterior, split-$Rhat$ can report $Rhat approx 1.00$ despite severe posterior bias @pompe2020framework. Similarly, when a local Laplace or variational proposal misses an isolated mode or an unmodeled heavy tail, $khat$ can remain below $0.5$ because the diagnostic only inspects importance ratios over the sampled support @vehtari2024psis.

We call this failure mode an *algorithmic silent failure*: a solver emits clean convergence diagnostics while its posterior approximation suffers large error against the true target distribution. Static benchmark suites such as `posteriordb` @magnusson2025posteriordb, Inference Gym @sountsov2020inferencegym, and BridgeStan @roualdes2023bridgestan cannot systematically expose silent failures in newly tuned samplers or adaptive routers. As Instance Space Analysis (ISA) has shown for optimization and machine learning @smithmiles2023instance @bischl2016aslib, fixed suites cluster in familiar regions of problem space, and algorithms tuned on a fixed corpus can overfit to known geometries while remaining brittle elsewhere.

Prior automated testing methods for probabilistic programming address related but distinct problems. *ProbFuzz* @dutta2018probfuzz generates probabilistic programs from parameterized templates to find compiler, API, runtime, and cross-PPL statistical accuracy bugs across Stan, Pyro, and Edward, and *Storm* @dutta2019storm reduces crashing and inaccurate programs via delta debugging. Cross-PPL accuracy checks still miss algorithmic silent failures when every standard local sampler shares the same geometric blind spot. *Simulation-Based Calibration* (SBC) @geweke2004getting @cook2006validation @talts2018sbc @modrak2025sbc checks rank exchangeability of parameter or data-dependent test quantities averaged over prior-predictive draws on a single fixed model, whereas red-teaming an inference engine requires adaptive search over individual posterior geometries under an explicit diagnostic-versus-error predicate. Conversely, recent work on Bayesian-guided software fuzzing @zhang2026bayesianfuzzing operates in the opposite direction, using Bayesian program analysis to guide conventional binary fuzzers toward reachable code bugs.

Building an evolutionary fuzzer for Bayesian inference faces three technical barriers. First, evaluating posterior error normally requires long reference MCMC runs (often $10^5$ draws per candidate), which makes inner-loop evolutionary search slow. Second, a naive fuzzer maximizing solver error will game the objective by synthesizing numerically unstable or universally intractable targets (such as extreme tails or modes separated by $10^6$ standard deviations) that no finite-budget algorithm can solve. Third, raw mutated posteriors contain stacked transformations that obscure which geometric feature contributed to the failure.

We address these barriers with Bayes-AFL, a coverage-guided adversarial fuzzer paired with an adaptive escalation router (BayesSort, introduced here across three co-evolved generations). We make four contributions:

1. *Constructive pushforward diffeomorphism AST with exact latent Mode-TVD.* We represent candidate targets as compositions of invertible, smooth warps applied to a Gaussian or Student-$t$ mixture base @rezende2015variational @dinh2017density @papamakarios2021normalizing @marzouk2016sampling. Every mutated program provides exact analytical log-densities, exact analytical gradients, and fast i.i.d. reference draws. Inverting draws back to the latent base yields exact soft Bayes responsibilities and a consistent latent-space component-mass discrepancy (Mode-TVD).
2. *Energy-guided diagnostic-bitmap fuzzing.* Following greybox fuzzers such as AFL @zalewski2014afl and AFL++ @fioraldi2020aflpp, Bayes-AFL hashes solver behavior (routing stage, diagnostic regime, silent-failure indicator, base family, multimodality, and primary warp) into a coverage bitmap and schedules parent mutations using a continuous silent-failure margin weighted by branch rarity, signature novelty, and oracle solvability feedback.
3. *Oracle Solvability Gate and budgeted Delta-Shrinking (`ddmin`).* Every counterexample must pass numerical hygiene checks and an Oracle Solvability Gate witnessing that a reference solver reaches bounded error within budget. Promoted counterexamples are simplified by budgeted Delta-Shrinking @zeller2002simplifying @dutta2019storm, pruning redundant warps and scaling remaining warp intensities toward identity.
4. *Three-generation co-evolution and non-fuzzed transfer evaluation.* Bayes-AFL counterexamples drive hardening of BayesSort across three generations. Adding a Phase-0 overdispersed mode-probe, Laplace-residual checks, and multi-diagnostic disagreement in Gen-3 reduces silent failures on 10 shrunk 3D counterexamples from 50% (Gen-1) and 10% (Gen-2) to 0% (Gen-3), and we evaluate transfer and evaluation-cost trade-offs across six non-fuzzed Tier B test densities and production BlackJAX solvers.

= Related Work and Positioning

Automated validation of Bayesian computation spans five distinct areas. @tab-positioning summarizes how Bayes-AFL differs from each line of work.

#figure(
  table(
    columns: 5,
    align: (left, left, left, left, left),
    stroke: none,
    inset: (x: 4.5pt, y: 4pt),
    table.hline(stroke: 1.0pt),
    table.header([*Dimension*], [*ProbFuzz / Storm*], [*SBC*], [*`posteriordb`*], [*Bayes-AFL (Ours)*]),
    table.hline(stroke: 0.6pt),
    [Primary goal], [Compiler, runtime & cross-PPL accuracy bugs], [Average rank calibration], [Reusable reference benchmarking], [Adaptive silent-failure search],
    [Model space], [Template holes / fixed], [Single fixed model], [~120 static models], [Dynamic pushforward AST],
    [Ground truth], [Cross-PPL checks / crashes], [Prior-posterior rank tests], [Reference MCMC draws], [Exact forward + Mode-TVD],
    [Minimization], [Syntactic `ddmin` (Storm)], [None], [None], [Budgeted AST + intensity `ddmin`],
    [Solvability], [Unconstrained], [Assumed well-posed], [No finite-budget gate], [Oracle Solvability Gate],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning of Bayes-AFL against PPL testing @dutta2018probfuzz @dutta2019storm, Simulation-Based Calibration @talts2018sbc @modrak2025sbc, and static benchmark suites @magnusson2025posteriordb.],
) <tab-positioning>

*PPL testing, debugging, and verified compilation.* ProbFuzz @dutta2018probfuzz uncovered 67 compiler, runtime, and cross-PPL statistical accuracy bugs in Edward, Pyro, and Stan by instantiating program templates. Storm @dutta2019storm applied delta debugging to minimize both crashing and inaccurate probabilistic programs, SixthSense @dutta2022sixthsense trained classifiers on code motifs to predict non-convergence, ASTRA @huang2023astra analyzed robustness transformations, ProbCompCert @tassarotti2023probcompcert formally verified density compilation in Coq, and ProbTest @christensen2025probtest bounded unit-test counts for stochastic programs. A recent artifact study of mutation testing in Bayesian workflows @jarma2026bayesianworkflow found that syntactic code mutations mostly trigger runtime errors or leave posteriors unchanged. Bayes-AFL avoids syntactic mutation altogether by mutating a semantic diffeomorphism AST whose targets are always valid smooth densities.

*SBC and convergence diagnostics.* Joint-distribution tests @geweke2004getting and SBC @cook2006validation @talts2018sbc @modrak2025sbc validate an inference algorithm on average over prior-predictive draws for a fixed model, with recent extensions adding data-dependent test quantities to detect prior-returning bugs @modrak2025sbc. Convergence diagnostics such as split-$Rhat$ @vehtari2021rhat, nested $Rhat$ @margossian2024nestedrhat, and PSIS $khat$ @vehtari2024psis @yao2018yes diagnose mixing or tail heaviness from finite draws without ground truth. Bayes-AFL tests those exact diagnostics adversarially across a dynamic model space.

*Algorithm selection, ISA, and known solver pathologies.* Rice's algorithm selection framework @rice1976algorithm, meta-learning @smithmiles2009cross, ASlib @bischl2016aslib, and Instance Space Analysis @smithmiles2023instance advocate mapping algorithm footprints across synthetic instances that fill uncovered regions of feature space. Known Bayesian inference pathologies include hierarchical funnels @neal2003slice @betancourt2015hamiltonian @betancourt2017conceptual, heavy-tailed ergodicity loss @livingstone2019geometric, curved Rosenbrock ridges @pagani2022n, and isolated multimodal basins @pompe2020framework. Bayes-AFL synthesizes minimal combinations of these pathologies automatically, adapting coverage-guided fuzzing @zalewski2014afl @fioraldi2020aflpp and property-based shrinking @claessen2000quickcheck @maciver2019hypothesis @zeller2002simplifying to continuous posterior geometry.

= Methodology and Theoretical Guarantees

Let $p(theta)$ be a target probability density on $RR^D$ with unnormalized log-density $ell(theta) = log ptilde(theta)$ and exact normalizing constant $Z = integral ptilde(theta) dif theta$. An inference solver $cal(A)$ queries $(ell(theta), nabla ell(theta))$ through a metered oracle and returns weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ together with scalar convergence diagnostics (such as split-$Rhat$ for multi-chain MCMC or Pareto-$khat$ for importance sampling).

#definition(title: "Algorithmic Silent Failure and Four-Way Outcomes")[
  Given an estimated posterior discrepancy $e(cal(A), p) >= 0$, an error threshold $tau_"err" > 0$, and diagnostic acceptance ceilings $tau_R > 1$ (for MCMC) and $tau_k > 0$ (for importance sampling), solver $cal(A)$ emits a *clean diagnostic* if $Rhat <= tau_R$ (and zero divergences for NUTS) or $khat <= tau_k$, and a *diagnostic alarm* otherwise. Combining error and diagnostics yields four disjoint outcomes:
  1. *Strict clean pass:* $e(cal(A), p) < tau_"err"$ with a clean diagnostic.
  2. *Flagged pass (false alarm):* $e(cal(A), p) < tau_"err"$ with a diagnostic alarm. We refer to the union of strict clean pass and flagged pass ($e < tau_"err"$) as an *accuracy pass*.
  3. *Flagged failure:* $e(cal(A), p) >= tau_"err"$ with a diagnostic alarm.
  4. *Algorithmic silent failure:* $e(cal(A), p) >= tau_"err"$ with a clean diagnostic.
  In our experiments, we set $tau_"err" = 0.25$, $tau_R = 1.05$, and $tau_k = 0.50$.
]

== Constructive Pushforward Diffeomorphism AST

To avoid the reference-MCMC bottleneck while guaranteeing smooth, normalizable densities, Bayes-AFL defines a typed Tier A abstract syntax tree (AST) of pushforward diffeomorphisms.

#definition(title: "Constructive Pushforward Diffeomorphism AST")[
  A *pushforward program* $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 12]$ consists of:
  1. A tractable base mixture $B$ on $RR^D$ with $M in [1, 5]$ components, weights $pi in Delta^(M-1)$ ($pi_m >= 0.05$), means $mu_m in [-6, 6]^D$, scales $sigma_m in [0.1, 5.0]^D$, and component family either diagonal Gaussian or independent Student-$t$ ($nu >= 2.5$).
  2. A finite sequence of $K <= 6$ smooth $C^1$ bijections $T_k : RR^D -> RR^D$ (capped at $K <= 5$ during mutation) drawn from five typed primitives with Tier A validation bounds (and tighter mutation clipping bounds in parentheses):
     - smoothly capped `FunnelWarp`: $y_j = x_j exp(0.5 alpha dot 3.5 tanh(x_a / 3.5))$ for $j != a$, $|alpha| <= 1.5$ (mutation $|alpha| <= 1.15$);
     - volume-preserving `RosenbrockShear`: $y_j = x_j + alpha(x_a^2 - b)$ for $j != a$, $|alpha| <= 0.8$;
     - elementwise `SinhArcsinh`: $y_j = sinh(delta_j arcsinh(x_j) + epsilon_j)$ with $|epsilon_j| <= 1.8$ and $delta_j in [0.4, 2.2]$ (mutation $delta_j in [0.55, 1.85]$);
     - rank-1 `PlanarPinch`: $y = x + alpha tanh(u^top x + b) u$ with $norm(u)_2 = 1$ and $|alpha| <= 0.85$ (mutation $|alpha| <= 0.65$);
     - rigid `OrthogonalMix`: $y = Q x + t$ with $max_(i,j) |(Q^top Q - I_D)_(i j)| <= 10^(-4)$.
  3. An arbitrary hidden log-normalizing offset $c in RR$.
  The target random variable is $theta = T(z) := (T_K compose dots.c compose T_1)(z)$ for $z tilde B$.
]

#proposition(title: "Pushforward Diffeomorphism Exactness")[
  For every pushforward program $P = (B, (T_1, dots, T_K), c)$ satisfying the Tier A validation bounds, the composite map $T = T_K compose dots.c compose T_1$ is a global $C^1$-diffeomorphism on $RR^D$. Consequently:
  1. Drawing $z tilde B$ and setting $theta = T(z)$ produces exact i.i.d. samples from the pushforward density $p_P$.
  2. The unnormalized log-density $ell_P(theta) = log p_B(T^(-1)(theta)) - sum_(k=1)^K log |det J_(T_k)(z_(k-1))| + c$, where $z_k = T_k(z_(k-1))$ and $z_0 = T^(-1)(theta)$, equals $log p_P(theta) + c$ everywhere on $RR^D$.
]

#proof[
  Each primitive warp is a global $C^1$-diffeomorphism under the Tier A validation bounds. `FunnelWarp` has a triangular Jacobian with strictly positive diagonal entries ($1$ on coordinate $a$ and $exp(0.5 alpha dot 3.5 tanh(x_a / 3.5)) > 0$ on $j != a$, giving determinant $exp((D-1) dot 0.5 alpha dot 3.5 tanh(x_a / 3.5)) > 0$), and `RosenbrockShear` has a unit-diagonal triangular Jacobian ($det = 1$). `SinhArcsinh` is strictly increasing and surjective coordinatewise since $delta_j >= 0.4 > 0$. `OrthogonalMix` is a rigid isometry with $|det Q| = 1$. For `PlanarPinch`, the scalar projection $g(s) = s + alpha tanh(s + b)$ along $u$ satisfies $g'(s) = 1 + alpha "sech"^2(s + b) >= 1 - |alpha| >= 0.15 > 0$ for $|alpha| <= 0.85$ and differs from the identity by at most $|alpha|$, so $g$ is a smooth bijection from $RR$ onto $RR$ with Jacobian determinant $1 + alpha "sech"^2(u^top x + b) > 0$. Because compositions of global $C^1$-diffeomorphisms are global $C^1$-diffeomorphisms, the change-of-variables formula holds globally on $RR^D$.
]

In our numerical evaluator, `PlanarPinch` inverts $g(s)$ via 8 undamped Newton steps from $s_0 = s_y$ (checked on four sampled round-trips during hygiene rather than bracketed to a certified global tolerance). All four remaining primitives have closed-form inverses.

== Exact Latent-Space Component-Mass Discrepancy (Mode-TVD)

On multimodal posteriors, nearest-centroid assignment in warped space $theta$ suffers from boundary bias whenever nonlinear warps bend modes around one another or components overlap. Because $T^(-1)$ is exact, Bayes-AFL maps weighted solver draws back to latent space and scores component-mass recovery using exact soft Bayes responsibilities.

#proposition(title: "Consistency of Exact Latent-Space Mode-TVD")[
  Let $P = (B, T, c)$ be a pushforward program with $M >= 2$ base mixture components $p_B(z) = sum_(m=1)^M pi_m p_m(z)$. Define the soft posterior responsibility vector $r_m(z) := pi_m p_m(z) / p_B(z)$ for $m in \{1, dots, M\}$. For weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ with normalized weights $tilde(w)_n = w_n / sum_j w_j$, define the latent-space estimated component weights and Mode-TVD by
  $ hat(pi)_m := sum_(n=1)^N tilde(w)_n r_m(T^(-1)(theta_n)), quad "TVD"_("mode") := 1/2 sum_(m=1)^M |hat(pi)_m - pi_m|. $
  For exact i.i.d. draws from $p_P$, $hat(pi)_m$ is finite-sample unbiased ($EE[hat(pi)_m] = pi_m$). More generally, if the draws come from a consistent self-normalized importance sampler or ergodic Markov chain targeting $p_P$, then $hat(pi)_m ->^p pi_m$ and $"TVD"_("mode") ->^p 0$ as $N -> infinity$, even when mixture components overlap arbitrarily.
]

#proof[
  Under the exact target $theta tilde p_P$, the pullback $z = T^(-1)(theta)$ has exact distribution $p_B$. Taking the expectation of the responsibility vector gives
  $ EE_(theta tilde p_P)[r_m(T^(-1)(theta))] = EE_(z tilde p_B)[r_m(z)] = integral_(RR^D) (pi_m p_m(z)) / p_B(z) p_B(z) dif z = pi_m integral_(RR^D) p_m(z) dif z = pi_m. $
  Since $0 <= r_m(z) <= 1$ is bounded, the law of large numbers for consistent self-normalized importance sampling and ergodic MCMC implies $hat(pi)_m ->^p pi_m$ for every $m$, so $"TVD"_("mode") ->^p 0$ (and $EE["TVD"_("mode")] -> 0$ by bounded convergence).
]

Two caveats clarify the scope of Mode-TVD. First, because $"TVD"_("mode")$ is a convex nonnegative function of $hat(pi)$, its finite-sample expectation is strictly positive even under exact i.i.d. draws (and self-normalized weights introduce finite-sample ratio bias). Second, under an incorrect sampling law $Q != p_P$, $hat(pi)_m$ converges to $EE_(theta tilde Q)[r_m(T^(-1)(theta))]$, which can equal $pi_m$ on degenerate symmetric laws (for example, concentrating at the midpoint of two equal-weight components). We therefore treat $"TVD"_("mode")$ as a component-mass discrepancy paired with shape-sensitive metrics rather than a standalone test.

To capture both unimodal shape distortion and multimodal collapse in one scale-free metric on Tier A, we draw $N_"ref" = 800$ exact reference samples $Y$ (with RMS radius $rho_Y = sqrt(EE[norm(Y - bar(Y))_2^2])$) and resample solver draws to size $N_"ref"$:
- *Normalized Energy Distance (NED):* energy distance on up to 400 draws per sample divided by $rho_Y$.
- *Normalized Quantile Error (NQE):* mean across 32 random unit directions of the RMS standardized error across 19 empirical quantiles ($0.05$ to $0.95$).
- *Normalized 2-Sliced Wasserstein Distance (SWD):* 64-projection 2-SWD divided by $rho_Y / sqrt(D)$.
On Tier A pushforward targets, we define $e_"true" := max("NED", "NQE", "TVD"_("mode"))$. On the Static Suite and Tier B test densities (where exact latent-space pushforward inverses are generally unavailable), our runner replaces NQE with $0.5 dot "SWD"$ and uses nearest-centroid mode TVD: $e_"true" := max("NED", "TVD", 0.5 dot "SWD")$. We report normalized SWD alongside $e_"true"$ across suites.

== Oracle Solvability Gate and Red Hygiene

Without a solvability filter, adversarial fuzzing degenerates into finding numerically unstable densities or intractable traps. Bayes-AFL applies two sequential checks:

1. *Red Hygiene Gate.* Checks Tier A validation bounds, bijection round-trip error $max |T^(-1)(T(z)) - z| <= 10^(-4)$ on 4 exact draws, numerical Jacobian log-determinant agreement within $10^(-4)$ at one draw, finite log-densities and gradients on 64 exact draws, 99th-percentile sample gradient norm $<= 500$, and 64-sample empirical covariance eigenvalues in $[10^(-4), 10^4]$.
2. *Oracle Solvability Gate.* Runs a fixed-budget reference oracle $cal(O)$ on $P$. Rather than running every primitive unconditionally, our implementation inspects the target's known component count $M$ and scout behavior to branch between preconditioned HMC (for unimodal targets, $M = 1$) and Tempered SMC (for multimodal targets, $M > 1$), recording the best single-run witness error.

#definition(title: "Oracle Solvability Gate")[
  A hygiene-passing program $P$ passes the *Oracle Solvability Gate* with practical solvability ceiling $tau_"orc" = 0.35$ if the reference oracle run produces a witness solver $cal(A)^* in cal(O)$ achieving $e_"true"(cal(A)^*, P) <= tau_"orc"$ within its fixed evaluation budget.
]

Note that our benchmark uses $tau_"orc" = 0.35 > tau_"err" = 0.25$ as a practical solvability ceiling rather than a strict differential dominance guarantee: on a borderline instance, a witness could score $0.30$ while the failing target scored $0.26$. Establishing strict differential solvability (that the witness strictly outperforms the failing solver) requires enforcing $tau_"orc" <= tau_"err"$ or $e_"true"(cal(A)^*, P) < e_"true"(cal(A), P)$ on fresh replicate seeds.

#proposition(title: "Smoothness, Moment Conditions, and Oracle Witness")[
  Let $P = (B, (T_1, dots, T_K), c)$ be a hygiene-passing Tier A pushforward program.
  1. *Smoothness and conditional finite variance:* $p_P$ is a smooth, normalizable density on $RR^D$ with exact analytical log-density and VJP gradients. In addition, $p_P$ has finite population second moments whenever $B$ is a Gaussian mixture (since every Tier A warp has at most polynomial growth for Gaussian tails, and `FunnelWarp` is smoothly capped by $tanh$), or when $B$ is a Student-$t$ mixture with degrees of freedom $nu$ satisfying $nu > 4$ if `RosenbrockShear` is present and $nu > 2 delta_"max"$ if `SinhArcsinh` with maximum tail parameter $delta_"max"$ is present (and $nu > 2$ under `FunnelWarp`, `PlanarPinch`, and `OrthogonalMix` alone).
  2. *Oracle witness:* If $P$ passes the Oracle Solvability Gate, then at least one finite-budget reference run $cal(A)^* in cal(O)$ achieved estimated discrepancy $e_"true"(cal(A)^*, P) <= tau_"orc"$ on that realization.
]

#proof[
  Smoothness and normalizability follow directly from Proposition 1 because $T$ is a global $C^1$-diffeomorphism pushing forward the normalized density $p_B$. For finite second moments: `OrthogonalMix` is affine, `PlanarPinch` differs from the identity by at most $|alpha| <= 0.85$, and `FunnelWarp` scales coordinates by at most $exp(1.75 |alpha|)$ because $|3.5 tanh(x_a / 3.5)| <= 3.5$; all three preserve finite moments of every order. `RosenbrockShear` adds $alpha(x_a^2 - b)$, whose square grows as $x_a^4$, so finite second moments require finite fourth moments of the input coordinate ($nu > 4$ for Student-$t$, automatic for Gaussian). `SinhArcsinh` obeys $|sinh(delta arcsinh(x) + epsilon)| = O(|x|^delta)$ as $|x| -> infinity$, so finite second moments require $EE[|X|^(2 delta)] < infinity$ ($nu > 2 delta_"max"$ for Student-$t$, automatic for Gaussian). Part 2 holds by definition of the Oracle Solvability Gate.
]

We explicitly emphasize two scope boundaries of Proposition 3. First, our unconstrained Tier A grammar allows Student-$t$ bases with $nu >= 2.5$ alongside `RosenbrockShear` or `SinhArcsinh` with $delta_j$ up to $2.2$, so a hygiene-passing Student-$t$ target can have infinite population second moments (for instance, a $t_3$ base under `RosenbrockShear`). The 64-sample covariance eigenvalue check and 99th-percentile gradient check in Red Hygiene are empirical numerical-stability filters, not population-moment certificates or uniform Lipschitz bounds. Second, the Oracle Solvability Gate verifies a single stochastic run at its own budget; a failed gate leaves untried solvers unresolved, and confirming strict dominance near $tau_"err"$ requires fresh replicate seeds.

== Energy-Guided Coverage Mutation and Budgeted Delta-Shrinking (`ddmin`)

Bayes-AFL maintains an evolutionary corpus $cal(C)$, a branch-hit counter $h(b)$ indexed by the *diagnostic coverage bitmap*
$ b(P, cal(A)) := ("stage"_"used", ind["silent"], ind["diag_clean"], "base_kind", ind[M > 1], "primary_warp"), $
and a structural signature counter $s("sig"(P))$, where `"sig"(P)` encodes dimension, base family, component count $M$, and ordered warp class names while omitting continuous parameters. (Note that Stage-3 SMC bitmap entries check $Rhat$ when present and fall back to $khat$ for silent classification.) To steer search toward silent-failure boundaries, we define the dual-mode attack fitness
$ F(P) := (3 - "stage") dot 0.5 e_"true" + cases(max(e_"true" - 0.12, 0) & "if stage" < 3, 0.15 e_"true" & "if stage" = 3) + 0.35 dot ind["silent"] + 0.25 dot ind["stage"=3] dot min("evals" / 15000, 1.5), $
and the continuous *silent-failure margin*
$ M_"silent"(P) := q_"diag"(P) dot max(max(e_"true", "TVD"_("mode")) - 0.10, 0) + 0.50 dot ind["silent"], $
where the diagnostic quietness $q_"diag" in [0, 1]$ is $"clip"((0.70 - khat)/0.70, 0, 1)$ for importance-sampling stages and $"clip"((1.15 - Rhat)/0.15, 0, 1)$ for multi-chain MCMC. At each iteration, Bayes-AFL samples a parent $P in cal(C)$ with probability proportional to its *energy-guided scheduling weight*
$ E(P) = 1 / (1 + h(b(P, cal(A)))) dot 1 / sqrt(1 + s("sig"(P))) dot (0.15 + max(F(P), 0) + 2.5 M_"silent"(P)) dot gamma_"orc"(P), $
where $gamma_"orc"(P) in \{1.5, 1.0, 0.25\}$ up-weights oracle-verified solvable parents and down-weights unsolvable traps. Each Bayes-AFL campaign initializes from two curated seeds $S_0$ (a strongly warped unimodal target and a displaced 2-component mixture with weights $(0.75, 0.25)$ and a `RosenbrockShear`), then applies one of eight structured AST mutation operators: perturbing warp parameters, inserting a new warp at the head, pruning a warp, swapping the primary warp, flipping between Gaussian and Student-$t$ bases, splitting or perturbing mixture modes, collapsing to a strongly warped unimodal target, or perturbing base moments and trailing rotations.

For up to the top four promoted counterexamples per campaign, Bayes-AFL runs *Delta-Shrinking* (`ddmin`) @zeller2002simplifying. An idealized two-stage procedure first runs greedy backward warp deletion ($i = K, dots, 1$), removing $T_i$ whenever the reduced program passes Red hygiene and preserves predicate $psi$, and then tests joint intensity scaling ($0.5 times$ and $0.75 times$) toward identity, followed by a final Oracle Solvability Gate check.

#proposition(title: "Idealized Greedy Pruning Termination and Fixed-Intensity 1-Minimality")[
  Let $P$ have $K$ warps and satisfy a deterministic failure predicate $psi(P)$. In the idealized unconstrained backward deletion pass (at fixed warp intensities, before intensity scaling), greedy deletion terminates in at most $K$ candidate checks with a reduced program $P_"prune"$ satisfying $psi(P_"prune")$ and $|"warps"(P_"prune")| <= K$. If $psi$ and Red hygiene are monotone under warp deletion at fixed intensities, then $P_"prune"$ is 1-minimal with respect to warp deletion: removing any single remaining warp violates $psi$ or Red hygiene. Testing joint intensity scaling factors $(0.5, 0.75)$ afterwards adds at most 2 checks and never increases warp count or $\|alpha\|_1$.
]

#proof[
  The backward deletion loop inspects each index $i in \{K, dots, 1\}$ once, so it executes at most $K$ candidate checks and only updates the program when $psi$ and hygiene hold. Under fixed-intensity monotonicity, any warp $T_j$ retained during the backward pass failed deletion against a superset of the final warp list and therefore cannot be deleted from $P_"prune"$ without violating $psi$ or hygiene. The subsequent scaling loop tests at most two factors $(0.5, 0.75)$ and stops at the first acceptance.
]

We explicitly distinguish this idealized property from our benchmark implementation in two ways. First, joint intensity scaling after backward deletion can change warp parameters so that a previously necessary warp becomes removable; certifying 1-minimality after scaling requires re-testing single deletions on the scaled warps. Second, to keep campaign runtime fast, our benchmark script caps Delta-Shrinking at a *3-check budget* per counterexample, evaluates a stochastic solver, uses a relaxed acceptance predicate (`silent_fail` or $e_"true" >= 0.80 dot e_"orig"$), and logs the pre-shrinking solver metrics alongside the shrunk AST. In our experiments, Delta-Shrinking therefore operates as a practical best-effort structural compressor rather than a certified 1-minimal fixpoint preserving silence on every step.

#algorithm(title: "Bayes-AFL Coverage-Guided Adversarial Fuzzing")[
  *Input:* Target solver $cal(A)$, iteration budget $T$, initial seeds $S_0$, oracle portfolio $cal(O)$. \
  *Initialize:* Corpus $cal(C) <- emptyset$, branch-hit map $h <- emptyset$, promoted set $cal(P) <- emptyset$. \
  1. *For* $t = 1, dots, T$ *do*: \
  2. #h(1.2em) *If* $t <= |S_0|$ *then* $P <- S_0[t]$ *else* sample parent $P_"par" in cal(C)$ proportional to $E(P_"par")$ and set $P <- "Mutate"(P_"par")$. \
  3. #h(1.2em) *If not* $"RedHygiene"(P)$ *then continue*. \
  4. #h(1.2em) Evaluate $cal(A)$ on $P$; compute estimated $e_"true"$, $"TVD"_("mode")$, diagnostics $(Rhat, khat)$, and bitmap $b <- b(P, cal(A))$. \
  5. #h(1.2em) Update $h[b] <- h[b] + 1$; compute fitness $F(P)$ with novelty bonus $0.12 / sqrt(h[b])$; append $(P, F, b)$ to $cal(C)$. \
  6. #h(1.2em) *If* $"SilentFailure"(P, cal(A))$ *and* $"OracleSolvable"(P, cal(O))$ *then* add $P$ to $cal(P)$. \
  7. *For* up to the top 4 counterexamples $P in cal(P)$ *do*: $P^* <- "DeltaShrink"(P, psi)$ (3-check budget); verify $"OracleSolvable"(P^*, cal(O))$. \
  *Return:* Simplified solvable counterexamples $\{P^*\}$ and diagnostic coverage trace.
]

= Experimental Evaluation

All core experiments run on CPU in 82.06 seconds via `code/python/run_bench.py`, and the additional BlackJAX and `posteriordb` comparison runs in 172.79 seconds via `code/python/run_sota_posteriordb.py`. Before launching campaigns, `run_bench.py` verifies analytical vector-Jacobian product (VJP) gradients against central finite differences on four points of a mutated Tier A program and one point per Tier B model (maximum error $4.52 times 10^(-9)$). (We note that two Tier B models clip a log-scale coordinate outside $plus.minus 12$ in the quadratic term while differentiating the unclipped expression, so gradient exactness holds within the clipped interior.) Our local split-$Rhat$ diagnostic uses ordinal rank normalization without folding, whereas BlackJAX NUTS also reports folded rank-normalized $Rhat$ and divergence counts.

== Experimental Setup

We evaluate three target-generation strategies against our adaptive 3-stage escalation router (*BayesSort*, introduced here across three co-evolved generations):
- *Bayes-AFL (ours):* Seeded coverage-guided AST mutation in $D = 3$ with silent-failure-margin energy scheduling, Red hygiene, Oracle Solvability Gate, and budgeted Delta-Shrinking across 3 random seeds ($T = 32$ iterations per seed, 96 evaluations total), starting from the two curated seeds $S_0$.
- *Random AST Fuzzing (ablation):* Unguided sampling of fresh valid Tier A pushforward programs in $D = 3$ (1 to 3 warps, without $S_0$) with identical budget ($3 times 32$ evaluations) and the same Oracle Solvability Gate.
- *Static Benchmark Suite:* Four classic exact-sampleable 10D benchmark targets (`neals_funnel_10d`, `rosenbrock_10d`, `gmm_4mode_10d`, and `student_t_10d`).

To test closed-loop co-evolution, we compare three generations of the BayesSort router alongside standalone *Local HMC* (4 chains, diagonal mass preconditioning), *Diagonal Laplace IS* (a single diagonal Gaussian importance proposal around a scouted mode), and *Tempered SMC* (12-stage adaptive tempering with HMC rejuvenation).
- *BayesSort Gen-1* gates Stage 1 (Diagonal Laplace IS) and Stage 2 (Student-$t$ tail-repair IS) early exits solely on $khat < 0.70$ and $"ESS"/N >= 0.03$.
- *BayesSort Gen-2* adds two post-proposal soundness audits motivated by Gen-1 silent failures: an outer-shell log-density envelope audit at $6 sigma$ along 10 whitened directions and a dispersed multiscale basin audit from 8 radial shells ($1.5 sigma$ to $12 sigma$), plus strict planning-versus-execution RNG separation.
- *BayesSort Gen-3* addresses remaining silent within-mode trapping before committing to any local solver via three coupled mechanisms: (i) a *Phase-0 overdispersed multi-start MAP/gradient-basin probe* combining multiscale Gaussian and heavy-tailed Student-$t$ starts, a 5-point chord valley test ($0.35$-nat barrier), a translation-invariant antipodal radial sweep, and a 48-evaluation overdispersed Student-$t$ Laplace-residual probe that detects compact low-solid-angle secondary modes; (ii) *multi-diagnostic disagreement* comparing Gaussian Laplace IS against defensive Student-$t$ IS on mean shift, log-variance ratio, and joint $khat < 0.50$; and (iii) *direct escalation* to higher-step centered-prior Tempered SMC (300 particles, 18 tempering stages) that tracks the worst-case pre-resampling Pareto $khat$ across stages so particle collapse cannot hide behind post-resampling weight resets.

On final taxonomy evaluation, every shrunk counterexample is wrapped in a fresh random orthogonal isometry, translation shift, and hidden log-normalizing constant so no solver can exploit coordinate alignment.

== Coverage-Guided Discovery vs. Random AST and Static Suites

@tab-campaign and @fig-discovery summarize 3D fuzzing performance across the three seeds.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Comparison of seeded coverage-guided Bayes-AFL against unguided Random AST fuzzing in $D = 3$ (mean $plus.minus$ SD across 3 seeds, 32 iterations each) and the 4-target 10D static benchmark suite. Oracle Pass (Silent) reports pass rates strictly on silent failures without high-fitness backfill.],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 100%),
  caption: [Fuzzing progress in $D = 3$ over 32 iterations (mean $plus.minus$ SE across 3 seeds). Panel A: Seeded coverage-guided Bayes-AFL discovers 18/96 solvable silent failures versus 6/96 for unguided Random AST search. Panel B: Random AST visits more raw bitmap states by sampling uniformly, whereas Bayes-AFL concentrates mutation energy near silent-failure boundaries.],
) <fig-discovery>

Seeded coverage-guided Bayes-AFL discovers 18/96 solvable silent failures (18.8%, mean $6.00 plus.minus 4.36$ SD per 32-iteration run; per-seed counts 11, 4, 3; $5.00 plus.minus 2.65$ unique silent signatures) versus 6/96 for unguided Random AST sampling (6.2%, mean $2.00 plus.minus 1.00$ SD per run; per-seed counts 3, 1, 2; $2.00 plus.minus 1.00$ unique signatures). On silent failures alone, Bayes-AFL achieves a 94.7% (18/19) Oracle Solvability Gate pass rate versus 50.0% (6/12) for Random AST (when high-fitness non-silent backfill checks are included, the checked oracle pass rates are 97.2% vs. 70.8%). Panel B of @fig-discovery shows the corresponding trade-off: Random AST visits more raw bitmap tuples ($25.7 plus.minus 2.1$ SD vs. $21.7 plus.minus 3.2$ SD) by spreading evaluations uniformly across non-failing warp families, while Bayes-AFL concentrates mutations near silent-failure boundaries.

Two methodological caveats apply to @tab-campaign. First, because Bayes-AFL starts from the two curated seeds $S_0$ (including a displaced 25% bimodal mixture) while Random AST draws fresh programs without $S_0$, this comparison measures the combined effect of curated seeding and energy-guided mutation rather than coverage scheduling in isolation. Second, with 3 seeds and high between-seed variance (61% of Bayes-AFL hits occur in seed 0), the difference in mean solvable silent counts is not statistically significant ($p approx 0.25$, two-sample Welch $t$-test); larger seed counts and an unguided-mutation arm starting from the same $S_0$ are needed to isolate scheduling gains with statistical power.

== Budgeted Delta-Shrinking Compression

Across the 11 promoted solvable silent counterexamples from Bayes-AFL, budgeted Delta-Shrinking (3-check cap) reaches a mean AST node compression ratio of 0.902, pruning aggregate warp count from 15 to 10 (a 33.3% reduction; mean 1.36 to 0.91 warps) and cutting aggregate deformation intensity from 3.784 to 1.744 (a 53.9% reduction; mean 0.344 to 0.159), followed by a final Oracle Solvability Gate check on any changed target (@fig-shrinking).

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 100%),
  caption: [Budgeted Delta-Shrinking (`ddmin`, 3-check cap) structural compression across 11 promoted solvable silent counterexamples. Pruning warps and halving deformation intensities simplifies each counterexample AST.],
) <fig-shrinking>

Three compressed examples illustrate how shrinking simplifies raw fuzzed ASTs (noting that our runner logs pre-shrinking solver metrics and permits the 80%-error-retention fallback, so these examples demonstrate structural compression rather than certified causal isolation of silence). In seed 0 (slot 1), the raw counterexample `d3:normal(M=2):PlanarPinch` (4 nodes, intensity 0.433; pre-shrink Gen-1 $khat = -0.170$, $"TVD" = 0.713$, $e_"true" = 1.233$) was stripped of `PlanarPinch` down to `d3:normal(M=2):Identity` (3 nodes, 0 warps). In seed 1 (slot 2), Delta-Shrinking reduced the 6-node stacked program `d3:normal(M=3):SinhArcsinh+OrthogonalMix` (intensity 0.719) to `d3:normal(M=3):Identity` (4 nodes, 0 warps). In seed 2 (slot 0), `d3:normal(M=2):RosenbrockShear` retained its shear warp at halved intensity ($0.236 -> 0.118$) because deleting the shear failed the acceptance check.

== Solver Failure Taxonomy and Three-Generation Co-Evolution

To map solver footprints and measure co-evolutionary hardening across generations, we evaluate all six inference methods on a 10-case panel of shrunk 3D counterexamples wrapped in random orthogonal isometries. Because the panel selection rule keeps the first 8 promoted cases regardless of signature before deduplicating the rest, the 10-case panel contains 9 unique structural signatures (two pre-blinding entries share the same unblinded 2-mode Gaussian density `d3:normal(M=2):Identity`, evaluated under independent random rotations). @tab-taxonomy and @fig-taxonomy report the full four-way outcome breakdown, distinguishing *accuracy pass* ($e_"true" < 0.25$) from *strict clean pass* ($e_"true" < 0.25$ and zero diagnostic alarm).

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Solver failure taxonomy across 10 shrunk 3D counterexamples (9 unique signatures) under random isometry blinding. Acc. Pass counts $e_"true" < 0.25$; Strict Pass additionally requires $Rhat <= 1.05$ and $khat <= 0.50$.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 100%),
  caption: [Four-way outcome breakdown across six solvers on 10 shrunk 3D counterexamples. Diagonal Laplace IS and unhardened BayesSort Gen-1 fail silently on half of all counterexamples; BayesSort Gen-3 eliminates silent failures (0%) and reaches 90% accuracy pass (60% strict clean pass) at 32,575 mean evaluations.],
) <fig-taxonomy>

Each solver family has a distinct failure footprint:
- *Diagonal Laplace IS* is cheapest (845 mean evaluations) but achieves 0% accuracy pass and fails silently on 50% of counterexamples (mean $e_"true" = 0.758$, mean Mode-TVD $= 0.485$) because its single diagonal Gaussian proposal locks onto one mode with low $khat$.
- *Local HMC* (4 chains, 5,248 evaluations) flags 50% of failures via elevated $Rhat$, reaches 40% accuracy pass (0% strict clean pass, because all four low-error runs still trigger $Rhat > 1.05$), and commits a 10% silent failure when all chains stay inside one basin ($Rhat <= 1.05$, mean Mode-TVD $= 0.208$).
- *Tempered SMC* (17,964 evaluations) reaches 70% accuracy pass and 70% strict clean pass (mean $e_"true" = 0.221$, mean Mode-TVD $= 0.077$), yet commits 20% silent failures when origin-centered priors miss shifted modes and post-resampling weight resets mask particle collapse.
- *BayesSort Gen-1 $arrow.r$ Gen-2 $arrow.r$ Gen-3* reduces silent failures across generations while increasing evaluation cost. Unhardened Gen-1 fails silently on 50% of counterexamples (20% acc. / 20% strict pass, mean $e_"true" = 0.688$, 3,720 evals). Gen-2's outer-shell and dispersed-basin audits cut silent failures to 10% and raise passes to 80% acc. / 70% strict (mean $e_"true" = 0.226$, 14,254 evals). Gen-3 brings silent failures to 0%, raises accuracy pass to 90% (60% strict pass, with 3 low-error runs flagged by worst-case pre-resampling $khat > 0.50$), cuts mean $e_"true"$ to 0.136, and cuts mean Mode-TVD to 0.039, at a cost of 32,575 mean evaluations ($8.8 times$ Gen-1, $1.8 times$ standalone Tempered SMC). On the 4-target 10D static benchmark suite, Gen-3 likewise cuts silent failures from 25% (Gen-1 and Gen-2, both silently failing on `rosenbrock_10d`) to 0% by escalating to Stage 3 on all 4 targets (25,822 to 34,018 evals), achieving 2/4 accuracy passes (0/4 strict passes, as `gmm_4mode_10d` has $khat = 0.527$ and `student_t_10d` has $khat = 0.693$) and 2/4 flagged failures (`neals_funnel_10d` $e = 0.387$, `rosenbrock_10d` $e = 0.312$).

== Closed-Loop Two-Player Co-Evolution (Direct 8D Red-Teaming)

To test Gen-3 under direct adaptive search in higher dimensions, we run identical Bayes-AFL budgets (3 seeds $times$ 8 iterations $= 24$ evaluations per generation, where the first 2 iterations are fixed 8D hybrid seeds leaving 6 mutation steps per seed) directly against BayesSort Gen-1, Gen-2, and Gen-3 in 8D. @tab-coevolution and Panel A of @fig-coevolution-scaling report the results.

#figure(
  include "../results/tables/tab4_coevolution_redteam.typ",
  caption: [Direct 8D Bayes-AFL red-teaming of BayesSort Gen-1, Gen-2, and Gen-3 under identical budgets (3 seeds $times$ 8 iterations $= 24$ evaluations each, 6 mutations per seed). Both oracle-qualified (solvable) and raw silent-failure counts are shown alongside mean evaluations.],
) <tab-coevolution>

#figure(
  image("../results/figures/fig4_coevolution_scaling.svg", width: 100%),
  caption: [Direct 8D red-teaming and dimensional scaling. Panel A: Under direct 8D Bayes-AFL red-teaming (24 evals/generation), Gen-3 records 4.2% solvable silent failures (12.5% raw) and 70.8% accuracy pass. Panel B: Measured mean exact pushforward ground-truth latency on CPU grows from 25.06 ms (4D) to 39.92 ms/candidate (12D).],
) <fig-coevolution-scaling>

Two observations and two caveats follow from @tab-coevolution:
- *Adaptive attacks expose intermediate Stage-3 blind spots.* Although Gen-2 improves accuracy pass (45.8% vs. 29.2%) and cuts mean $e_"true"$ (0.268 vs. 0.397) over Gen-1 in 8D, adaptive fuzzing discovers more solvable silent failures against Gen-2 (9/24, 37.5%; 10/24 raw) than Gen-1 (4/24, 16.7%; 4/24 raw). Escalating shifted 8D hybrids to uncentered Tempered SMC whose post-resampling reset outputs $khat = 0.0$ creates a new silent Stage-3 failure mode.
- *Gen-3 lowers observed silent counts at higher evaluation cost.* Against Gen-3, Bayes-AFL finds 1/24 (4.2%) solvable silent failures and 3/24 (12.5%) raw silent failures (a 75% reduction in solvable hits and 25% reduction in raw hits relative to Gen-1), while raising accuracy pass to 70.8% and cutting mean $e_"true"$ to 0.206 and mean Mode-TVD to 0.107. However, Gen-3 averages 32,198 evaluations per candidate versus 3,459 for Gen-1 ($9.3 times$ higher).
- *Sample-size and adaptive-sequence caveats.* With only 24 evaluations per generation (6 mutations per seed), the Gen-3 vs. Gen-1 solvable silent difference (1/24 vs. 4/24) is not statistically significant (Fisher's exact $p = 0.35$). Because each generation faces its own adaptive mutation trajectory rather than a frozen union of targets, these rates measure closed-loop discovery difficulty rather than paired cross-evaluation on identical targets.

== Dimensional Scaling (4D to 12D)

To measure the CPU cost of exact pushforward ground-truth evaluation as dimension grows, we run Bayes-AFL across $D in \{4, 8, 12\}$ (2 seeds $times$ 8 iterations $= 16$ evaluations per dimension) and time every ground-truth component per candidate (@tab-dim-scaling and Panel B of @fig-coevolution-scaling).

#figure(
  include "../results/tables/tab5_dim_scaling.typ",
  caption: [Measured CPU timing of Bayes-AFL exact ground-truth evaluation from 4D to 12D (mean across 2 seeds $times$ 8 iterations per dimension).],
) <tab-dim-scaling>

Across $D = 4, 8, 12$, measured mean exact pushforward sampling plus analytical gradient evaluation on 800 draws stays between 0.76 and 1.14 ms/candidate, and Red hygiene stays between 0.85 and 1.14 ms/candidate. Total measured mean ground-truth overhead (sampling, gradients, NED, NQE, SWD, exact latent Mode-TVD, and hygiene) grows from 25.06 ms (4D) to 31.62 ms (8D) to 39.92 ms/candidate (12D), consistent with fixed overhead plus linear dimensional growth (with mean full-iteration wall time 128.76 ms at 12D including solver execution). This avoids running reference MCMC inside the fuzzing loop. Because each dimension runs only 16 evaluations across 2 seeds, the observed solvable silent-failure discovery rates (12.5%, 6.2%, 43.8%) are noisy small-sample measurements rather than an established dimensional trend.

== Transfer and Cost Evaluation on Six Non-Fuzzed Tier B Models

To evaluate how the routers behave outside the fuzzing loop, we test all six solvers on six non-fuzzed Tier B test densities with verified analytical gradients and high-accuracy reference draws. To be transparent about model provenance, three of the six targets are synthetic or data-free test densities constructed without regression data, and three are hierarchical or data-conditioned posteriors:
1. *Centered Funnel Prior (6D, synthetic):* Data-free 6D Neal's funnel prior @neal2003slice with exact generative draws.
2. *Bimodal Gaussian Mix (4D, synthetic):* Plain 4D 2-component isotropic Gaussian mixture from the Tier A base family with asymmetric weights $(0.65, 0.35)$ and no regression data.
3. *Rotated Student-$t$ (5D, synthetic):* Rotated heavy-tailed Student-$t$ ($nu = 3$) density from the Tier A grammar with no regression data.
4. *Global-Scale Shrinkage (6D, hierarchical):* Normal-means shrinkage posterior with one shared Gaussian log-scale ($log tau^2 tilde cal(N)(-0.5, 1.4^2)$) rather than local half-Cauchy horseshoe scales, scored against a finite jittered-grid reference.
5. *Correlated Bayesian Logistic Regression (5D, data-conditioned):* Binary regression ($N = 64$) under AR(1) covariates ($rho = 0.85$), scored against resampled importance-proposal reference draws.
6. *Bimodal Prior-Data Conflict (4D, data-conditioned):* Conflicting heavy-tailed Student-$t$ ($nu = 2.5$) prior and likelihood yielding two separated basins, scored against resampled importance-proposal reference draws.

@tab-tierb reports results for Diagonal Laplace IS, Local HMC, Tempered SMC, and BayesSort Gen-3, including exact evaluation counts and strict four-way outcomes.

#figure(
  include "../results/tables/tab3_tier_b_transfer.typ",
  caption: [Evaluation across six non-fuzzed Tier B test densities (`syn.` denotes synthetic data-free densities; others are hierarchical or data-conditioned). Evals reports exact target evaluations, and Outcome distinguishes Strict pass from Flagged pass ($Rhat > 1.05$ or $khat > 0.50$).],
) <tab-tierb>

Comparing all six solvers (including BayesSort Gen-1 and Gen-2 from the same benchmark run) clarifies both the transfer behavior and its cost:
- *Silent failures appear on the synthetic bimodal target, not the data-conditioned ones.* On *Bimodal Gaussian Mix (4D)*, both Diagonal Laplace IS ($khat = -0.008$, $"TVD" = 0.350$) and Local HMC ($Rhat = 1.013$, $"TVD" = 0.350$, $e_"true" = 0.484$) fail silently. On the data-conditioned models (*Corr. Logistic Reg* and *Prior-Data Conflict*), neither Local HMC nor Diagonal Laplace IS commits a silent failure; note that Local HMC on *Prior-Data Conflict (4D)* incurs $Rhat = 1.176 > 1.05$ with $e_"true" = 0.090$, making it a *flagged pass* rather than a strict clean pass.
- *Gen-3 matches Tempered SMC and Gen-2 on accuracy pass while incurring higher evaluation cost.* Across all six Tier B models, *Gen-1* achieves 5/6 accuracy pass (2/6 strict pass, 0 silent, 1,452 to 19,442 evals, mean 6,136); *Gen-2* achieves 6/6 accuracy pass (4/6 strict pass, 0 silent, 1,640 to 19,437 evals, mean 11,273); standalone *Tempered SMC* achieves 6/6 strict pass (0 silent, 17,963 to 17,970 evals, mean 17,968); and *Gen-3* achieves 6/6 strict pass (0 silent, $e_"true" in [0.073, 0.208]$). However, Gen-3 escalates to Stage 3 on *all 6/6* models, spending 25,804 to 34,624 evaluations per model (mean 32,934, $1.8 times$ standalone Tempered SMC and $2.9 times$ Gen-2). Thus, on Tier B, Gen-3 improves strict zero-alarm passes over Gen-2 (6/6 vs. 4/6) but shows no accuracy-pass advantage over Gen-2 or standalone Tempered SMC, highlighting that Phase-0 escalation thresholds are currently conservative on unimodal targets.

== Production SOTA Solvers (BlackJAX) and `posteriordb` Comparison

To verify that Bayes-AFL's counterexamples also expose failures in production inference libraries, we evaluate two BlackJAX solvers via `code/python/run_sota_posteriordb.py`:
- *BlackJAX Window-Adapted NUTS* @hoffman2014nouturn: 4 parallel chains with Stan-style mass-matrix and step-size window adaptation, origin-centered initialization (`init_scale = 1.0`), and compact sampling budgets (300 warmup and 400 sampling steps per chain on the 10 shrunk 3D counterexamples; 400 warmup and 500 sampling steps on `posteriordb`).
- *BlackJAX Multi-Path Pathfinder (MPF)* @zhang2022pathfinder: a paper-specific wrapper pooling 8 parallel quasi-Newton variational paths (1,024 samples total) scored with per-path importance ratios and PSIS Pareto $khat$ @vehtari2024psis.

We port the 10 shrunk 3D counterexamples to exact JAX log-densities (verified against our analytical NumPy log-densities and gradients on two points per unblinded program to maximum error $3.33 times 10^(-15)$). Note that because the BlackJAX runner advances its isometry RNG stream only for rotations whereas the internal taxonomy also advances it during solver calls, the first counterexample's rotation is paired while subsequent rotations differ independently. For static reference points, we also run both BlackJAX solvers on three `posteriordb` models @magnusson2025posteriordb (`eight_schools_centered` 10D, `low_dim_gauss_mix` 5D, and `blr` 6D), scored against published reference moments via $max("RMS mean z-error", "RMS SD rel. error")$ with threshold $tau_"err" = 0.25$. Because this moment metric differs from $e_"true"$ on Tier A and three models are a small subset of `posteriordb`, we compare outcome categories rather than taking error ratios across suites. Note also that BayesSort Gen-3 was evaluated on the 10 shrunk counterexamples but not on `posteriordb`. @tab-sota-pdb reports the results.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Production BlackJAX Window-Adapted NUTS and Multi-Path Pathfinder (MPF) on Bayes-AFL's 10 shrunk 3D counterexamples versus three static `posteriordb` models. Outcomes distinguish Silent fail, Accuracy pass ($e < 0.25$), and Strict clean pass ($e < 0.25$, $Rhat <= 1.05$, $khat <= 0.50$, 0 divergences). Error is mean $e_"true"$ on Bayes-AFL and mean RMS moment error on `posteriordb`.],
) <tab-sota-pdb>

Three findings stand out from @tab-sota-pdb:
- *Concrete silent failure in production BlackJAX NUTS.* On the three `posteriordb` models, BlackJAX NUTS achieves 100% accuracy pass (3/3) and 66.7% strict clean pass (2/3), with 0% silent failure: `eight_schools_centered` recovers posterior moments within 0.073 but emits 64 divergences and $Rhat = 1.090$ (a flagged pass), while `low_dim_gauss_mix` ($Rhat = 1.000$, error 0.040) and `blr` ($Rhat = 1.019$, error 0.038) pass strictly. On Bayes-AFL's 10 shrunk 3D counterexamples, BlackJAX NUTS achieves 70% accuracy pass (7/10) but only 40% strict clean pass (4/10), because three low-error runs still trigger $Rhat > 1.05$ (including one with $Rhat = 1.551$ and minimum ESS 2.5). Most importantly, NUTS commits a verified silent failure (1/10) on the minimal 2-mode Gaussian counterexample `d3:normal(M=2):Identity`: all four chains remain in one basin with $Rhat = 1.006 <= 1.05$, zero divergences, and minimum ESS 285.2, while incurring $"TVD"_("mode") = 0.272$ and $e_"true" = 0.551$. (On the duplicate unblinded density under a different random rotation and initialization, NUTS instead flagged the failure with $Rhat = 1.121$, showing sensitivity to initialization and orientation.)
- *BlackJAX MPF achieves 0% strict clean pass across both panels.* Under the $khat <= 0.50$ rule, 8-path BlackJAX MPF records 0% silent failures, 0% strict pass on `posteriordb` (0/3 acc. pass, 3/3 flagged), and 10% accuracy pass / 0% strict pass on Bayes-AFL (the sole low-error run has $khat = 0.673 > 0.50$). On the two 2-mode Gaussian counterexamples, all 8 paths collapse onto a single component with $"ESS"/N = 1.000$ (1,024/1,024 effective draws) and $"TVD"_("mode") = 0.286$ ($e_"true" = 0.505$), while reporting extreme $khat$ values (6.470 and 3.760). Because uniform effective sample size paired with very large $khat$ can reflect a numerical PSIS tail-fit instability on nearly constant log-weights rather than reliable heavy-tail detection, raw log-weight tail diagnostics should be verified before relying on $khat$ to catch single-mode collapse in MPF.
- *Hardened routing vs. standalone production solvers on shrunk counterexamples.* On the 10 shrunk 3D counterexamples, BayesSort Gen-3 achieves 0% silent failure, 90% accuracy pass, and 60% strict clean pass (mean $e_"true" = 0.136$, mean $"TVD"_("mode") = 0.039$, median $khat = 0.128$), ahead of BlackJAX NUTS (10% silent, 70% acc., 40% strict) and BlackJAX MPF (0% silent, 10% acc., 0% strict), though at 32,575 mean evaluations compared to NUTS's compact 4-chain budget.

= Limitations and Conclusion

Bayes-AFL has four main boundaries that guide future work. First, our current Tier A grammar covers $D in [2, 12]$ with up to 5 mixture components and 6 warps; as Proposition 3 establishes, guaranteeing finite population second moments requires restricting Student-$t$ bases to $nu > max(4, 2 delta_"max")$ when `RosenbrockShear` or `SinhArcsinh` is present, and scaling to $D >= 50$ will require sparse or low-rank coupling warps. Second, our benchmark uses a practical oracle tolerance $tau_"orc" = 0.35 > tau_"err" = 0.25$ and a 3-check shrinking budget with an 80%-error fallback; strict differential solvability and certified 1-minimality require $tau_"orc" <= tau_"err"$, fresh-seed confirmation, and post-scaling deletion passes. Third, the campaign and 8D co-evolution benchmarks use small seed and iteration budgets (3 seeds, and 6 mutations per seed in 8D) and pair curated seeding $S_0$ with coverage guidance, so larger seeded ablations and frozen-target cross-evaluations are needed to establish statistical significance. Fourth, BayesSort Gen-3 currently eliminates silent failures largely by escalating conservatively to Stage-3 Tempered SMC (25k to 35k evaluations, including all 6/6 Tier B models); tightening Phase-0 escalation thresholds for unimodal targets and benchmarking against production Adaptive SMC on a broader `posteriordb` suite remain important next steps.

By combining a constructive pushforward diffeomorphism AST, exact latent-space Mode-TVD, an Oracle Solvability Gate, silent-failure-margin energy scheduling, and budgeted Delta-Shrinking, Bayes-AFL turns silent-failure hunting into an automated, reproducible workflow. Even in 3D, it surfaces concrete, exportable silent failures in both internal samplers and production BlackJAX NUTS ($Rhat = 1.006$, zero divergences, $"TVD"_("mode") = 0.272$), keeps exact ground-truth evaluation under 40 ms/candidate up to 12D, and provides an actionable adversarial testbed for developing and auditing hardened Bayesian inference routers.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
