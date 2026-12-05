#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference",
  subtitle: "Exposing and Hardening Algorithmic Silent Failures via Exact Pushforward Diffeomorphisms",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  abstract: [
    Bayesian inference engines still rely on static benchmark suites such as `posteriordb`, Eight Schools, and Neal's funnel. Static benchmarks hide algorithmic blind spots, and standard convergence diagnostics such as split-$Rhat$ and Pareto-smoothed importance sampling ($khat$) can report clean convergence while a sampler misses entire modes or distorts posterior mass. We introduce Bayes-AFL, a coverage-guided adversarial fuzzer that searches for minimal, provably solvable target densities triggering algorithmic silent failures in MCMC, importance sampling, and adaptive inference routers. Bayes-AFL mutates a constructive pushforward diffeomorphism abstract syntax tree (AST) that provides exact analytical densities, exact gradients, and millisecond i.i.d. reference draws by construction. From the exact inverse map, we compute exact latent-space Mode-TVD via soft Bayes responsibilities, detecting mode collapse with zero asymptotic bias even when components overlap. To prevent the fuzzer from gaming fitness with intractable or degenerate traps, every counterexample must pass numerical hygiene checks and an Oracle Solvability Gate proving that at least one reference solver succeeds within budget. An energy-guided corpus scheduler prioritizes mutating seeds with high continuous silent-failure margin (quiet diagnostics paired with large exact error), and promoted counterexamples are minimized by Delta-Shrinking (`ddmin`). Across three 32-iteration CPU campaigns, Bayes-AFL discovers 3.00 times more solvable silent failures than unguided random AST fuzzing (18.8% vs. 6.2% per evaluation; 5.00 vs. 2.00 unique silent signatures per run) while maintaining a 97.2% Oracle Solvability Gate pass rate (vs. 70.8% for random search). Delta-Shrinking removes 33.1% of warps and 53.8% of deformation intensity on average. Co-evolving our adaptive router (BayesSort) across three generations produces BayesSort Gen-3, which adds a Phase-0 overdispersed mode-probe, multi-diagnostic disagreement checks, and direct escalation to centered-prior Tempered SMC. On shrunk counterexamples, Gen-3 cuts silent failures from 50% (Gen-1) and 10% (Gen-2) to 0% (90% clean pass, mean $e_"true" = 0.136$). Under direct closed-loop 8D red-teaming on asymmetric multimodal-funnel hybrids, Gen-3 cuts solvable silent failures by 75.0% relative to Gen-1 (16.7% to 4.2%) and 88.9% relative to Gen-2 (37.5% to 4.2%) while lifting clean passes to 70.8%. Scaling dimension from 4D to 12D, exact pushforward ground-truth evaluation grows sub-linearly from 25.1 to 39.9 ms/candidate (with exact sampling and gradients under 1.2 ms), avoiding the reference-MCMC bottleneck while discovering 43.8% solvable silent failures in 12D. Across an expanded six-model Tier B applied Bayesian suite, BayesSort Gen-3 achieves 6/6 clean passes and zero silent failures.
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

Prior automated testing methods for probabilistic programming address orthogonal problems. *ProbFuzz* @dutta2018probfuzz generates probabilistic programs from parameterized templates to find compiler, API, and runtime crashes across Stan, Pyro, and Edward. Differential testing across probabilistic programming languages (PPLs) fails to catch algorithmic silent failures when every standard local sampler shares the same geometric blind spot. *Simulation-Based Calibration* (SBC) @geweke2004getting @cook2006validation @talts2018sbc @modrak2025sbc checks marginal or joint calibration averaged over prior-predictive datasets on a single fixed model, whereas red-teaming an inference engine requires searching across posterior geometries for worst-case silent failures. Conversely, recent work on Bayesian-guided software fuzzing @zhang2026bayesianfuzzing operates in the opposite direction, using Bayesian program analysis to guide conventional binary fuzzers toward reachable code bugs.

Building an evolutionary fuzzer for Bayesian inference faces three technical barriers. First, evaluating true posterior error normally requires long reference MCMC runs (often $10^5$ draws per candidate), which makes inner-loop evolutionary search prohibitively slow. Second, a naive fuzzer maximizing solver error will game the objective by synthesizing numerically degenerate or universally intractable targets (such as infinite-variance tails or modes separated by $10^6$ standard deviations) that no finite-budget algorithm can solve. Third, raw mutated posteriors contain stacked transformations that obscure which geometric feature actually caused the failure.

We solve all three barriers with Bayes-AFL, a coverage-guided adversarial fuzzer paired with an adaptive escalation router (BayesSort). We make four contributions:

1. *Constructive pushforward diffeomorphism AST with exact latent Mode-TVD.* We represent candidate targets as compositions of invertible, smooth warps applied to a Gaussian or Student-$t$ mixture base @rezende2015variational @dinh2017density @papamakarios2021normalizing @marzouk2016sampling. Every mutated program provides exact analytical log-densities, exact analytical gradients, and millisecond i.i.d. reference draws. Inverting draws back to the latent base yields exact soft Bayes responsibilities and an asymptotically unbiased latent-space Mode-TVD metric.
2. *Energy-guided diagnostic-bitmap fuzzing.* Following greybox fuzzers such as AFL @zalewski2014afl and AFL++ @fioraldi2020aflpp, Bayes-AFL hashes solver behavior (routing stage, diagnostic regime, silent-failure indicator, base family, multimodality, and primary warp) into a coverage bitmap and schedules parent mutations using a continuous silent-failure margin weighted by branch rarity, signature novelty, and oracle solvability feedback.
3. *Oracle Solvability Gate and Delta-Shrinking (`ddmin`).* Every counterexample must pass numerical hygiene checks and an Oracle Solvability Gate proving that at least one reference primitive solves the target cleanly within budget. Promoted counterexamples are minimized by Delta-Shrinking @zeller2002simplifying @dutta2019storm, pruning redundant warps and halving warp intensities toward identity while preserving the silent failure.
4. *Three-generation co-evolution and six-model Tier B transfer.* Bayes-AFL counterexamples drive hardening of BayesSort across three generations. Adding a Phase-0 overdispersed mode-probe, Laplace-residual checks, and multi-diagnostic disagreement in Gen-3 reduces silent failures from 50% (Gen-1) and 10% (Gen-2) to 0% (Gen-3), and the hardened router transfers across six applied Bayesian models.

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
    [Primary goal], [Compiler & runtime bugs], [Average calibration], [Static benchmarking], [Algorithmic silent failures],
    [Model space], [Template holes / fixed], [Single fixed model], [~120 static models], [Dynamic pushforward AST],
    [Ground truth], [Cross-PPL / crashes], [Prior-posterior ranks], [Long reference MCMC], [Exact forward + Mode-TVD],
    [Minimization], [Syntactic `ddmin` (Storm)], [None], [None], [Continuous + AST `ddmin`],
    [Solvability], [Unconstrained], [Assumed well-posed], [Curated solvable], [Oracle Solvability Gate],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning of Bayes-AFL against PPL testing @dutta2018probfuzz @dutta2019storm, Simulation-Based Calibration @talts2018sbc @modrak2025sbc, and static benchmark suites @magnusson2025posteriordb.],
) <tab-positioning>

*PPL testing, debugging, and verified compilation.* ProbFuzz @dutta2018probfuzz uncovered 67 compiler and runtime bugs in Edward, Pyro, and Stan by instantiating program templates. Storm @dutta2019storm applied delta debugging to minimize crashing probabilistic programs, SixthSense @dutta2022sixthsense trained classifiers on code motifs to predict non-convergence, ASTRA @huang2023astra analyzed robustness transformations, ProbCompCert @tassarotti2023probcompcert formally verified density compilation in Coq, and ProbTest @christensen2025probtest bounded unit-test counts for stochastic programs. A recent artifact study of mutation testing in Bayesian workflows @jarma2026bayesianworkflow found that syntactic code mutations mostly trigger runtime errors or leave posteriors unchanged. Bayes-AFL avoids syntactic mutation altogether by mutating a semantic diffeomorphism AST whose targets are always valid smooth densities.

*SBC and convergence diagnostics.* Joint-distribution tests @geweke2004getting and SBC @cook2006validation @talts2018sbc @modrak2025sbc validate an inference algorithm on average over prior-predictive draws for a fixed model, with recent extensions adding data-dependent test quantities to detect prior-returning bugs @modrak2025sbc. Convergence diagnostics such as split-$Rhat$ @vehtari2021rhat, nested $Rhat$ @margossian2024nestedrhat, and PSIS $khat$ @vehtari2024psis @yao2018yes diagnose mixing or tail heaviness from finite draws without ground truth. Bayes-AFL tests those exact diagnostics adversarially across a dynamic model space.

*Algorithm selection, ISA, and known solver pathologies.* Rice's algorithm selection framework @rice1976algorithm, meta-learning @smithmiles2009cross, ASlib @bischl2016aslib, and Instance Space Analysis @smithmiles2023instance advocate mapping algorithm footprints across synthetic instances that fill uncovered regions of feature space. Known Bayesian inference pathologies include hierarchical funnels @neal2003slice @betancourt2015hamiltonian @betancourt2017conceptual, heavy-tailed ergodicity loss @livingstone2019geometric, curved Rosenbrock ridges @pagani2022n, and isolated multimodal basins @pompe2020framework. Bayes-AFL synthesizes minimal combinations of these pathologies automatically, adapting coverage-guided fuzzing @zalewski2014afl @fioraldi2020aflpp and property-based shrinking @claessen2000quickcheck @maciver2019hypothesis @zeller2002simplifying to continuous posterior geometry.

= Methodology and Theoretical Guarantees

Let $p(theta)$ be a target probability density on $RR^D$ with unnormalized log-density $ell(theta) = log ptilde(theta)$ and exact normalizing constant $Z = integral ptilde(theta) dif theta$. An inference solver $cal(A)$ queries $(ell(theta), nabla ell(theta))$ through a metered oracle and returns weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ together with scalar convergence diagnostics (such as split-$Rhat$ for multi-chain MCMC or Pareto-$khat$ for importance sampling).

#definition(title: "Algorithmic Silent Failure")[
  Given an exact posterior discrepancy functional $e(cal(A), p) >= 0$, an error threshold $tau_"err" > 0$, and diagnostic acceptance ceilings $tau_R > 1$ (for MCMC) and $tau_k > 0$ (for importance sampling), solver $cal(A)$ commits an *algorithmic silent failure* on target $p$ if $e(cal(A), p) >= tau_"err"$ while its emitted diagnostic passes: $Rhat <= tau_R$ for multi-chain MCMC, or $khat <= tau_k$ for importance sampling. In our experiments, we set $tau_"err" = 0.25$, $tau_R = 1.05$, and $tau_k = 0.50$.
]

== Constructive Pushforward Diffeomorphism AST

To eliminate the reference-MCMC bottleneck while guaranteeing smooth, well-posed densities, Bayes-AFL defines a typed Tier A abstract syntax tree (AST) of pushforward diffeomorphisms.

#definition(title: "Constructive Pushforward Diffeomorphism AST")[
  A *pushforward program* $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 12]$ consists of:
  1. A tractable base mixture $B$ on $RR^D$ with $M in [1, 5]$ components, weights $pi in Delta^(M-1)$ ($pi_m >= 0.05$), means $mu_m in [-6, 6]^D$, scales $sigma_m in [0.1, 5.0]^D$, and component family either diagonal Gaussian or independent Student-$t$ ($nu >= 2.5$).
  2. A finite sequence of $K <= 6$ smooth $C^1$ bijections $T_k : RR^D -> RR^D$ drawn from five typed primitives: smoothly capped `FunnelWarp` ($y_j = x_j exp(0.5 alpha dot 3.5 tanh(x_a / 3.5))$ for $j != a$), volume-preserving `RosenbrockShear` ($y_j = x_j + alpha(x_a^2 - b)$ for $j != a$), elementwise `SinhArcsinh` ($y_j = sinh(delta_j arcsinh(x_j) + epsilon_j)$ with $delta_j > 0$), rank-1 `PlanarPinch` ($y = x + alpha tanh(u^top x + b) u$ with $|alpha| < 1$ and $norm(u)_2 = 1$), and rigid `OrthogonalMix` ($y = Q x + t$ with $Q^top Q = I_D$).
  3. An arbitrary hidden log-normalizing offset $c in RR$.
  The target random variable is $theta = T(z) := (T_K compose dots.c compose T_1)(z)$ for $z tilde B$.
]

#proposition(title: "Pushforward Diffeomorphism Exactness")[
  For every pushforward program $P = (B, (T_1, dots, T_K), c)$ satisfying the Tier A parameter bounds, the composite map $T = T_K compose dots.c compose T_1$ is a global $C^1$-diffeomorphism on $RR^D$. Consequently:
  1. Drawing $z tilde B$ and setting $theta = T(z)$ produces exact i.i.d. samples from the pushforward density $p_P$.
  2. The unnormalized log-density $ell_P(theta) = log p_B(T^(-1)(theta)) - sum_(k=1)^K log |det J_(T_k)(z_(k-1))| + c$, where $z_k = T_k(z_(k-1))$ and $z_0 = T^(-1)(theta)$, equals $log p_P(theta) + c$ everywhere on $RR^D$.
]

#proof[
  Each primitive warp is a global $C^1$-diffeomorphism under the Tier A bounds: `FunnelWarp` and `RosenbrockShear` have triangular Jacobians with strictly positive diagonals ($exp((D-1) dot 0.5 alpha dot 3.5 tanh(x_a / 3.5)) > 0$ and $1$, respectively); `SinhArcsinh` is strictly increasing coordinatewise since $delta_j >= 0.4 > 0$; `OrthogonalMix` has $|det Q| = 1$; and `PlanarPinch` satisfies $dif / (dif s) (s + alpha tanh(s + b)) = 1 + alpha "sech"^2(s + b) >= 1 - |alpha| > 0$ for $|alpha| <= 0.85 < 1$, ensuring a unique inverse along $u$ (recovered to machine precision by 8 damped Newton steps) and strictly positive Jacobian determinant $1 + alpha "sech"^2(u^top x + b)$. Because compositions of global $C^1$-diffeomorphisms are global $C^1$-diffeomorphisms, the change-of-variables formula holds globally on $RR^D$, yielding both exact i.i.d. sampling and exact unnormalized log-density evaluation.
]

== Exact Latent-Space Mode-Weight TVD

On multimodal posteriors, nearest-centroid mode assignment in warped space $theta$ suffers from boundary bias whenever nonlinear warps bend modes around one another or components overlap. Because $T^(-1)$ is exact, Bayes-AFL maps weighted solver draws back to latent space and scores mode recovery using exact soft Bayes responsibilities.

#proposition(title: "Exact Latent-Space Mode-TVD Unbiasedness")[
  Let $P = (B, T, c)$ be a pushforward program with $M >= 2$ base mixture components $p_B(z) = sum_(m=1)^M pi_m p_m(z)$. Define the soft posterior responsibility vector $r_m(z) := pi_m p_m(z) / p_B(z)$ for $m in \{1, dots, M\}$. For weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ with normalized weights $tilde(w)_n = w_n / sum_j w_j$, define the latent-space estimated component weights and Mode-TVD by
  $ hat(pi)_m := sum_(n=1)^N tilde(w)_n r_m(T^(-1)(theta_n)), quad "TVD"_("mode") := 1/2 sum_(m=1)^M |hat(pi)_m - pi_m|. $
  If the draws come from a consistent self-normalized importance sampler or ergodic Markov chain targeting $p_P$, then $hat(pi)_m ->^p pi_m$ and $"TVD"_("mode") ->^p 0$ as $N -> infinity$, even when mixture components overlap arbitrarily.
]

#proof[
  Under the exact target $theta tilde p_P$, the pullback $z = T^(-1)(theta)$ has exact distribution $p_B$. Taking the expectation of the responsibility vector gives
  $ EE_(theta tilde p_P)[r_m(T^(-1)(theta))] = EE_(z tilde p_B)[r_m(z)] = integral_(RR^D) (pi_m p_m(z)) / p_B(z) p_B(z) dif z = pi_m integral_(RR^D) p_m(z) dif z = pi_m. $
  Since $0 <= r_m(z) <= 1$ is bounded, the law of large numbers for consistent self-normalized importance sampling and ergodic MCMC implies $hat(pi)_m ->^p pi_m$ for every $m$, so $"TVD"_("mode") ->^p 0$.
]

To capture both unimodal shape distortion and multimodal collapse in one scale-free metric, we combine normalized energy distance (NED), standardized 5% to 95% quantile error across 32 random projections (NQE), and exact latent Mode-TVD into $e_"true" := max("NED", "NQE", "TVD"_("mode"))$. We also report normalized 2-Sliced Wasserstein Distance ($SWD$) alongside $e_"true"$.

== Oracle Solvability Gate and Red Hygiene

Without a solvability constraint, adversarial fuzzing degenerates into finding numerically broken densities or impossible multi-basin traps. Bayes-AFL enforces two sequential filters:

1. *Red Hygiene Gate.* Verifies Tier A bounds, bijection round-trip accuracy $max |T^(-1)(T(z)) - z| <= 10^(-4)$, numerical Jacobian log-determinant consistency within $10^(-4)$, finite log-densities and gradients on 64 exact draws, 99th-percentile gradient norm $<= 500$, and empirical covariance eigenvalues in $[10^(-4), 10^4]$.
2. *Oracle Solvability Gate.* Evaluates a fixed portfolio $cal(O)$ of reference solvers (Pathfinder-IS, preconditioned HMC, and Tempered SMC) on the candidate target $P$.

#definition(title: "Oracle Solvability Gate")[
  A hygiene-passing program $P$ passes the *Oracle Solvability Gate* with tolerance $tau_"orc" = 0.35$ if there exists at least one witness solver $cal(A)^* in cal(O)$ achieving $e_"true"(cal(A)^*, P) <= tau_"orc"$ within its fixed evaluation budget.
]

#proposition(title: "Oracle Solvability Soundness and Non-Triviality")[
  Every counterexample $P$ admitted by Bayes-AFL is (a) a smooth, normalizable density with finite second moments and bounded local Lipschitz constant on its typical set, and (b) provably solvable to accuracy $tau_"orc"$ by a finite-budget solver $cal(A)^* in cal(O)$. Any silent failure of a target solver $cal(A)$ on $P$ therefore witnesses an actionable algorithmic or routing defect in $cal(A)$, not an unsolvable target pathology.
]

#proof[
  Part (a) follows directly from Proposition 1 and the Red Hygiene Gate: bounded covariance eigenvalues $[10^(-4), 10^4]$ and $nu >= 2.5$ guarantee finite second moments and non-degenerate support, while the bijection and Jacobian checks guarantee exact evaluation of $ell_P$ and $nabla ell_P$. Part (b) holds by construction of the Oracle Solvability Gate: admission requires an explicit witness $cal(A)^* in cal(O)$ with $e_"true"(cal(A)^*, P) <= tau_"orc"$. When $cal(A)$ fails silently ($e_"true"(cal(A), P) >= tau_"err"$ with clean diagnostics), the pair $(cal(A), cal(A)^*)$ forms a constructive differential witness that $P$ is tractable within budget.
]

== Energy-Guided Coverage Mutation and Delta-Shrinking (`ddmin`)

Bayes-AFL maintains an evolutionary corpus $cal(C)$, a branch-hit counter $h(b)$ indexed by the *diagnostic coverage bitmap*
$ b(P, cal(A)) := ("stage"_"used", ind["silent"], ind["diag_clean"], "base_kind", ind[M > 1], "primary_warp"), $
and a structural signature counter $s("sig"(P))$. To steer search toward silent-failure boundaries instead of benign or flagged regions, we define each corpus entry's continuous *silent-failure margin*
$ M_"silent"(P) := q_"diag"(P) dot max(max(e_"true", "TVD"_("mode")) - 0.10, 0) + 0.50 dot ind["silent"], $
where the diagnostic quietness $q_"diag" in [0, 1]$ measures how far the emitted diagnostic sits below its alarm ceiling: $"clip"((0.70 - khat)/0.70, 0, 1)$ for importance-sampling stages and $"clip"((1.15 - Rhat)/0.15, 0, 1)$ for multi-chain MCMC. At each iteration, Bayes-AFL samples a parent $P in cal(C)$ with probability proportional to its *energy-guided scheduling weight*
$ E(P) = 1 / (1 + h(b(P, cal(A)))) dot 1 / sqrt(1 + s("sig"(P))) dot (0.15 + max(F(P), 0) + 2.5 M_"silent"(P)) dot gamma_"orc"(P), $
where $F(P)$ is the dual-mode attack fitness rewarding false confidence and false escalation, and $gamma_"orc"(P) in \{1.5, 1.0, 0.25\}$ up-weights oracle-verified solvable parents and down-weights unsolvable traps. One of eight structured AST mutation operators then modifies $P$: perturbing warp parameters, inserting a new warp at the head, pruning a warp, swapping the primary warp, flipping between Gaussian and Student-$t$ bases, splitting or perturbing mixture modes, collapsing to a strongly warped unimodal target, or perturbing base moments and trailing rotations.

When a solvable silent counterexample $P$ is promoted, Bayes-AFL runs *Delta-Shrinking* (`ddmin`) @zeller2002simplifying. First, it performs greedy backward warp deletion: for $i = K, dots, 1$, it removes $T_i$ if the reduced program passes Red hygiene and preserves the failure predicate $psi(P')$ (silent failure or at least $80%$ of original error). Second, it tests halving ($0.5 times$) and $0.75 times$ scaling of all remaining warp intensities toward the identity map, followed by a final Oracle Solvability Gate check.

#proposition(title: "Delta-Shrinking Termination and 1-Minimality")[
  Let $P$ have $K$ warps and satisfy failure predicate $psi(P)$. If $psi$ is evaluated deterministically and the shrink budget allows $K + 2$ checks, Delta-Shrinking terminates in at most $K + 2$ evaluations with a reduced program $P^*$ satisfying $psi(P^*)$, $|"warps"(P^*)| <= K$, and $\|alpha(P^*)\|_1 <= \|alpha(P)\|_1$. If the backward pruning pass is monotone under warp deletion, $P^*$ is 1-minimal: deleting any single remaining warp violates $psi$ or Red hygiene.
]

#proof[
  The backward deletion loop inspects each index $i in \{K, dots, 1\}$ once, strictly decreasing the remaining index on every step, so it executes at most $K$ predicate evaluations. The intensity-scaling loop tests two factors $(0.5, 0.75)$ and breaks upon the first acceptance, executing at most 2 evaluations. Thus total evaluations are at most $K + 2$. Acceptance only updates the current program when $psi$ and Red hygiene hold, preserving $psi(P^*)$ and never increasing warp count or intensity. Under monotonicity, any warp $T_j$ retained during the backward pass failed deletion against a superset of the final warp list and therefore cannot be deleted from $P^*$ without breaking $psi$ or hygiene.
]

#algorithm(title: "Bayes-AFL Coverage-Guided Adversarial Fuzzing")[
  *Input:* Target solver $cal(A)$, iteration budget $T$, initial seeds $S_0$, oracle portfolio $cal(O)$. \
  *Initialize:* Corpus $cal(C) <- emptyset$, branch-hit map $h <- emptyset$, promoted set $cal(P) <- emptyset$. \
  1. *For* $t = 1, dots, T$ *do*: \
  2. #h(1.2em) *If* $t <= |S_0|$ *then* $P <- S_0[t]$ *else* sample parent $P_"par" in cal(C)$ proportional to $E(P_"par")$ and set $P <- "Mutate"(P_"par")$. \
  3. #h(1.2em) *If not* $"RedHygiene"(P)$ *then continue*. \
  4. #h(1.2em) Evaluate $cal(A)$ on $P$; compute exact $e_"true"$, $"TVD"_("mode")$, diagnostics $(Rhat, khat)$, and bitmap $b <- b(P, cal(A))$. \
  5. #h(1.2em) Update $h[b] <- h[b] + 1$; compute fitness $F(P)$ with novelty bonus $0.12 / sqrt(h[b])$; append $(P, F, b)$ to $cal(C)$. \
  6. #h(1.2em) *If* $"SilentFailure"(P, cal(A))$ *and* $"OracleSolvable"(P, cal(O))$ *then* add $P$ to $cal(P)$. \
  7. *For* each top counterexample $P in cal(P)$ *do*: $P^* <- "DeltaShrink"(P, psi)$; verify $"OracleSolvable"(P^*, cal(O))$. \
  *Return:* Minimal solvable counterexamples $\{P^*\}$ and diagnostic coverage trace.
]

= Experimental Evaluation

All experiments run on CPU in 82.06 seconds total via our reproducible benchmark runner (`code/python/run_bench.py`), which verifies analytical vector-Jacobian product (VJP) gradients on stacked Tier A ASTs and all six Tier B models against central finite differences before launching campaigns (verified maximum error $4.52 times 10^(-9)$).

== Experimental Setup

We evaluate three target-generation strategies against our adaptive 3-stage escalation router (*BayesSort*):
- *Bayes-AFL (ours):* Coverage-guided AST mutation with silent-failure-margin energy scheduling, Red hygiene, Oracle Solvability Gate, and Delta-Shrinking across 3 random seeds ($T = 32$ iterations per seed, 96 evaluations total).
- *Random AST Fuzzing (ablation):* Unguided sampling of valid Tier A pushforward programs with identical budget ($3 times 32$ evaluations) and the same Oracle Solvability Gate, isolating the value of energy-guided coverage feedback.
- *Static Benchmark Suite:* Four classic exact-sampleable 10D benchmark targets (`neals_funnel_10d`, `rosenbrock_10d`, `gmm_4mode_10d`, and `student_t_10d`).

To test closed-loop co-evolution, we compare three generations of the BayesSort router alongside standalone *Local HMC* (4 chains, diagonal mass preconditioning), *Pathfinder IS* (diagonal Laplace importance sampling), and *Tempered SMC* (12-stage adaptive tempering with HMC rejuvenation).
- *BayesSort Gen-1* gates Stage 1 (Pathfinder IS) and Stage 2 (Student-$t$ tail-repair IS) early exits solely on $khat < 0.70$ and $"ESS"/N >= 0.03$.
- *BayesSort Gen-2* adds two post-proposal soundness audits motivated by Gen-1 silent failures: an outer-shell log-density envelope audit at $6 sigma$ along 10 whitened directions and a dispersed multiscale basin audit from 8 radial shells ($1.5 sigma$ to $12 sigma$), plus strict planning-versus-execution RNG separation.
- *BayesSort Gen-3* addresses remaining silent within-mode trapping before committing to any local solver via three coupled mechanisms: (i) a cheap *Phase-0 overdispersed multi-start MAP/gradient-basin probe* combining multiscale Gaussian and heavy-tailed Student-$t$ starts, a 5-point chord valley test ($0.35$-nat barrier), a translation-invariant antipodal radial sweep, and a 48-evaluation overdispersed Student-$t$ Laplace-residual probe that detects compact low-solid-angle secondary modes; (ii) *multi-diagnostic disagreement* comparing Gaussian Laplace IS against defensive Student-$t$ IS on mean shift, log-variance ratio, and joint $khat < 0.50$; and (iii) *direct escalation* to higher-step centered-prior Tempered SMC (300 particles, 18 tempering stages) that tracks the worst-case pre-resampling Pareto $khat$ across stages so particle collapse cannot hide behind post-resampling weight resets.

On final taxonomy evaluation, every shrunk counterexample is wrapped in a fresh random orthogonal isometry, translation shift, and hidden log-normalizing constant so no solver can exploit coordinate alignment.

== Coverage-Guided Discovery vs. Random AST and Static Suites

@tab-campaign and @fig-discovery summarize fuzzing performance across the three seeds.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Comparison of Bayes-AFL against unguided Random AST fuzzing (mean across 3 seeds, 32 iterations each) and the 4-target static benchmark suite.],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 100%),
  caption: [Fuzzing progress over 32 iterations (mean $plus.minus$ SE across 3 seeds). Panel A: Energy-guided Bayes-AFL discovers 3.00 times more solvable silent failures than unguided Random AST search. Panel B: Random AST visits more benign raw bitmap states by sampling uniformly, whereas Bayes-AFL concentrates mutation energy on high-margin silent-failure boundaries.],
) <fig-discovery>

Energy-guided Bayes-AFL discovers 3.00 times more solvable silent failures per campaign than unguided Random AST fuzzing: 18.8% of evaluations (mean 6.00 solvable silent failures per 32-iteration run, 5.00 unique silent signatures) versus 6.2% for Random AST (mean 2.00 per run, 2.00 unique signatures). Bayes-AFL also maintains a 97.2% Oracle Solvability Gate pass rate (100% on seeds 1 and 2, 91.7% on seed 0), compared to 70.8% for Random AST (50.0% to 87.5%). Unguided random AST sampling often drifts into unsolvable extreme warps, whereas prioritizing corpus seeds with high silent-failure margin and verified oracle solvability keeps mutations near tractable failure boundaries. Panel B of @fig-discovery shows the corresponding trade-off: Random AST visits more raw bitmap tuples (25.7 vs. 21.7) by spreading evaluations uniformly across non-failing warp families, while Bayes-AFL concentrates evaluations on unique solvable silent failures.

== Delta-Shrinking Minimality

Across the 11 promoted solvable silent counterexamples from Bayes-AFL, Delta-Shrinking reaches a mean AST node compression ratio of 0.902, pruning mean warp count from 1.36 to 0.91 (removing 33.1% of warps) and cutting mean deformation intensity from 0.344 to 0.159 (a 53.8% intensity reduction), while preserving both silent failure and oracle solvability (@fig-shrinking).

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 100%),
  caption: [Delta-Shrinking (`ddmin`) complexity reduction across 11 promoted solvable silent counterexamples. Pruning redundant warps and halving deformation intensities isolates the minimal geometric cause of each failure.],
) <fig-shrinking>

Three shrunk reproducers show how minimization isolates failure causes. In seed 0 (slot 1), the raw fuzzed counterexample `d3:normal(K=2):PlanarPinch` (4 nodes, intensity 0.433) caused BayesSort Gen-1 to fail silently ($khat = -0.170$, $"TVD" = 0.713$, $e_"true" = 1.233$); Delta-Shrinking stripped `PlanarPinch` down to `d3:normal(K=2):Identity` (3 nodes, 0 warps), showing that the displaced minority mode alone triggered false confidence. In seed 1 (slot 2), Delta-Shrinking reduced the 6-node stacked program `d3:normal(K=3):SinhArcsinh+OrthogonalMix` (intensity 0.719) to `d3:normal(K=3):Identity` (4 nodes, 0 warps). Conversely, in seed 2 (slot 0), `d3:normal(K=2):RosenbrockShear` kept its shear warp at halved intensity ($0.236 -> 0.118$) because deleting the shear removed the silent failure, confirming that curvature actively contributed to mode trapping.

== Solver Failure Taxonomy and Three-Generation Co-Evolution

To map solver footprints and measure co-evolutionary hardening across generations, we evaluate all six inference methods on 10 deduplicated shrunk minimal counterexamples wrapped in random orthogonal isometries. @tab-taxonomy and @fig-taxonomy report the breakdown into silent failures, flagged failures, and clean passes.

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Solver failure taxonomy across 10 shrunk minimal counterexamples under random isometry blinding. Co-evolutionary hardening reduces BayesSort silent failures from 50% (Gen-1) and 10% (Gen-2) to 0% (Gen-3), while raising clean passes to 90%.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 100%),
  caption: [Outcome breakdown across six solvers on 10 shrunk counterexamples. Pathfinder IS and unhardened BayesSort Gen-1 fail silently on half of all counterexamples; BayesSort Gen-3 eliminates every silent failure (0%) and achieves 90% clean passes.],
) <fig-taxonomy>

Each solver family has a distinct failure footprint:
- *Pathfinder IS* is cheapest (845 target evaluations) but achieves 0% clean passes and fails silently on 50% of counterexamples (mean $e_"true" = 0.758$, mean Mode-TVD $= 0.485$) because its diagonal Laplace proposal locks onto a single mode with low $khat$.
- *Local HMC* (4 chains, 5,248 evaluations) flags 50% of failures via elevated $Rhat$, yet still suffers a 10% silent-failure rate when all chains initialize inside one basin ($Rhat <= 1.05$, mean Mode-TVD $= 0.208$).
- *Tempered SMC* (17,964 evaluations) reaches 70% clean passes (mean $e_"true" = 0.221$, mean Mode-TVD $= 0.077$), but still commits 20% silent failures when origin-centered priors miss shifted modes and post-resampling weight resets mask particle collapse.
- *BayesSort Gen-1 $arrow.r$ Gen-2 $arrow.r$ Gen-3* hardens monotonically across generations. Unhardened Gen-1 fails silently on 50% of counterexamples (20% clean pass, mean $e_"true" = 0.688$, mean Mode-TVD $= 0.396$). Gen-2's outer-shell and dispersed-basin audits cut silent failures to 10% and raise clean passes to 80% (mean $e_"true" = 0.226$, mean Mode-TVD $= 0.099$). Gen-3's Phase-0 overdispersed mode-probe, Laplace-residual check, and direct centered-prior SMC escalation bring silent failures to 0%, raise clean passes to 90%, cut mean $e_"true"$ to 0.136, and cut mean Mode-TVD to 0.039 (an 80% reduction in Mode-TVD relative to Local HMC and 90% relative to Gen-1). On the 4-target static benchmark suite, Gen-3 likewise cuts silent failures from 25% (Gen-1 and Gen-2, both silently failing on `rosenbrock_10d`) to 0%.

== Closed-Loop Two-Player Co-Evolution (Direct 8D Red-Teaming)

To test whether Gen-3 holds up under direct adversarial search in higher dimensions, we run identical Bayes-AFL fuzzing budgets (3 seeds $times$ 8 iterations $= 24$ evaluations per generation) directly against BayesSort Gen-1, Gen-2, and Gen-3 in 8D, seeded with asymmetric multimodal + funnel-neck hybrids (`FunnelWarp` and `RosenbrockShear` composed with rotated 2-component normal and Student-$t$ mixtures). @tab-coevolution and Panel A of @fig-coevolution-scaling report the adversarial robustness progression.

#figure(
  include "../results/tables/tab4_coevolution_redteam.typ",
  caption: [Closed-loop two-player co-evolution: direct Bayes-AFL red-teaming of BayesSort Gen-1, Gen-2, and Gen-3 in 8D under identical fuzzing budgets (3 seeds $times$ 8 iterations $= 24$ evaluations each).],
) <tab-coevolution>

#figure(
  image("../results/figures/fig4_coevolution_scaling.svg", width: 100%),
  caption: [Closed-loop adversarial robustness and dimensional scaling. Panel A: Under direct 8D Bayes-AFL red-teaming, Gen-3 cuts solvable silent failures to 4.2% (+75.0% robustness gain vs. Gen-1, +88.9% vs. Gen-2) while lifting clean passes to 70.8%. Panel B: Exact pushforward ground-truth latency scales sub-linearly from 25.1 ms (4D) to 39.9 ms/candidate (12D), avoiding the reference-MCMC bottleneck.],
) <fig-coevolution-scaling>

Two results follow from @tab-coevolution:
- *Adaptive attacks expose intermediate blind spots.* Although Gen-2 improves clean passes (45.8% vs. 29.2%) and cuts mean $e_"true"$ (0.268 vs. 0.397) over Gen-1 in 8D, direct adaptive fuzzing discovers more solvable silent failures against Gen-2 (37.5%, 9/24) than Gen-1 (16.7%, 4/24). Because Gen-2's audits escalate shifted 8D hybrids to uncentered Tempered SMC whose post-resampling weight reset outputs $khat = 0.0$, Bayes-AFL converts Gen-1's flagged failures (54.2%) into silent Stage-3 failures in Gen-2.
- *Gen-3 improves adversarial robustness while leaving a non-trivial game.* Direct 8D red-teaming against Gen-3 reduces solvable silent failures to 4.2% (1/24), a 75.0% reduction relative to Gen-1 and an 88.9% reduction relative to Gen-2, while raising clean passes to 70.8%, cutting mean $e_"true"$ by 48.2% ($0.397 -> 0.206$), and cutting mean Mode-TVD by 60.4% ($0.271 -> 0.107$). Bayes-AFL still uncovers one residual solvable silent failure in 8D (4.2%), showing that closed-loop fuzzing continues to surface actionable targets for later router generations.

== Dimensional Scaling (4D to 12D)

To verify that the constructive pushforward AST eliminates the 100k-draw reference-MCMC bottleneck as dimension grows, we run Bayes-AFL across $D in \{4, 8, 12\}$ (2 seeds $times$ 8 iterations per dimension) and time every ground-truth component per candidate (@tab-dim-scaling and Panel B of @fig-coevolution-scaling).

#figure(
  include "../results/tables/tab5_dim_scaling.typ",
  caption: [Dimensional scaling of Bayes-AFL from 4D to 12D (mean across 2 seeds $times$ 8 iterations per dimension). Exact ground-truth evaluation remains under 40 ms/candidate even in 12D.],
) <tab-dim-scaling>

Across a $3 times$ increase in dimension from 4D to 12D, exact pushforward sampling plus analytical gradient evaluation on 800 draws stays nearly constant at 0.76 to 1.14 ms/candidate, and Red hygiene stays at 0.85 to 1.14 ms/candidate. Total exact ground-truth overhead (sampling, gradients, NED, NQE, SWD, exact latent Mode-TVD, and hygiene) scales sub-linearly from 25.06 ms (4D) to 31.62 ms (8D) to 39.92 ms/candidate (12D), a $1.59 times$ increase for $3 times$ the dimension and orders of magnitude faster than $10^5$-draw reference MCMC per candidate. Across all dimensions, Bayes-AFL keeps a 100% hygiene pass rate and reaches a 43.8% solvable silent-failure discovery rate with 100% Oracle Gate pass in 12D.

== Real-World Transfer to Six Tier B Applied Bayesian Models

To test whether adversarial hardening on synthetic Tier A diffeomorphisms transfers to realistic applied Bayesian posteriors, we evaluate Pathfinder IS, Local HMC, Tempered SMC, and BayesSort Gen-3 on an expanded suite of six Tier B models with verified analytical gradients and high-accuracy reference draws:
1. *Centered Hierarchical Funnel (6D):* Eight-Schools-style hierarchical normal funnel @neal2003slice with exact generative reference draws.
2. *Bimodal Mixture Regression (4D):* Label-switched 2-component regression posterior with known asymmetric weights $(0.65, 0.35)$.
3. *Student-$t$ Robust Regression (5D):* Rotated heavy-tailed Student-$t$ ($nu = 3$) posterior with correlated coordinates.
4. *Sparse Horseshoe Regression (6D):* Global-local shrinkage posterior with one strong signal and four sparse zeros, creating an asymmetric shrinkage funnel with exact conjugate-marginal reference draws.
5. *Correlated Bayesian Logistic Regression (5D):* Binary regression ($N = 64$) under AR(1) covariates ($rho = 0.85$), producing a tilted, skewed posterior ridge.
6. *Bimodal Prior-Data Conflict (4D):* Conflicting heavy-tailed Student-$t$ ($nu = 2.5$) prior and likelihood yielding two well-separated basins.

@tab-tierb summarizes transfer performance across all six models.

#figure(
  include "../results/tables/tab3_tier_b_transfer.typ",
  caption: [Transfer evaluation across six realistic Tier B applied Bayesian models. Silent failures isolated in Tier A reappear on Tier B (Pathfinder IS and Local HMC both fail silently on Bimodal Mixture Regression), whereas BayesSort Gen-3 achieves 6/6 clean passes and zero silent failures.],
) <tab-tierb>

The silent failure modes isolated in Tier A recur directly on realistic Tier B models:
- On *Bimodal Mixture Regression (4D)*, both Pathfinder IS ($khat = -0.008$, $"TVD" = 0.350$) and Local HMC ($Rhat = 1.013$, $"TVD" = 0.350$, $e_"true" = 0.484$) fail silently. BayesSort Gen-3 detects both basins in Phase-0, escalates directly to centered-prior SMC, and passes cleanly with $"TVD" = 0.003$ and $e_"true" = 0.073$.
- On *Centered Hierarchical Funnel (6D)*, *Student-$t$ Regression (5D)*, *Sparse Horseshoe (6D)*, *Correlated Logistic (5D)*, and *Prior-Data Conflict (4D)*, Pathfinder IS fails across every model (0/6 clean passes overall, $e_"true" in [0.280, 0.736]$), while Local HMC flags the funnel ($Rhat = 1.398$, $e_"true" = 0.286$).
- Across all six applied models, BayesSort Gen-3 achieves 6/6 clean passes and zero silent failures, with $e_"true" in [0.073, 0.208]$ and Mode-TVD $<= 0.028$ on both bimodal posteriors, confirming that hardening against shrunk Tier A counterexamples transfers to applied Bayesian models.

== Production SOTA Solvers (BlackJAX) and `posteriordb` Comparison

To verify that Bayes-AFL's counterexamples also expose failures in production inference libraries and to contrast static benchmarks against fuzzed targets, we evaluate two BlackJAX reference solvers via `code/python/run_sota_posteriordb.py`:
- *BlackJAX Window-Adapted NUTS* @hoffman2014nouturn: 4 parallel chains with Stan-style mass-matrix and step-size window adaptation (300 warmup and 400 sampling steps per chain on shrunk counterexamples; 400 warmup and 500 sampling steps on `posteriordb` models).
- *BlackJAX Multi-Path Pathfinder (MPF)* @zhang2022pathfinder: 8 parallel quasi-Newton variational paths drawing 1,024 samples total, scored with exact self-normalized importance weights and PSIS Pareto $khat$ @vehtari2024psis.

We port each of the 10 deduplicated shrunk counterexamples (under the same random isometry blinding as @tab-taxonomy) to exact JAX log-densities (verified against our analytical NumPy log-densities and gradients to maximum error $3.33 times 10^(-15)$). For a domain-matched static baseline, we run both BlackJAX solvers on three `posteriordb` reference models @magnusson2025posteriordb: `eight_schools_centered` (10D hierarchical funnel), `low_dim_gauss_mix` (5D ordered Gaussian mixture), and `blr` (6D Bayesian linear regression). On `posteriordb`, we score draws against published reference means and standard deviations using $max("RMS mean z-error", "RMS SD rel. error")$ with the same $tau_"err" = 0.25$ threshold. @tab-sota-pdb reports the results.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Production BlackJAX Window-Adapted NUTS and Multi-Path Pathfinder (MPF) on Bayes-AFL's 10 shrunk minimal counterexamples versus three static `posteriordb` models. Error is mean $e_"true"$ on Bayes-AFL and mean $max("RMS mean z-error", "RMS SD rel. error")$ on `posteriordb`.],
) <tab-sota-pdb>

Three findings stand out from @tab-sota-pdb:
- *Static `posteriordb` misses silent failures that Bayes-AFL exposes in production NUTS.* BlackJAX Window-Adapted NUTS passes 3/3 `posteriordb` models (100% clean pass, 0% silent failure, mean error 0.050, median $Rhat = 1.019$). On `eight_schools_centered`, NUTS emits 64 divergences and $Rhat = 1.090$ while still recovering posterior moments within 0.073; on `low_dim_gauss_mix`, Stan's ordering constraint removes label-switching multimodality ($Rhat = 1.000$, error 0.040). On Bayes-AFL's 10 shrunk counterexamples, however, production BlackJAX NUTS drops to 70% clean pass (7/10), flags 20% (2/10), and commits a 10% silent failure (1/10) on the minimal 2-mode Gaussian counterexample `d3:normal(K=2):Identity`: all four chains stay in one basin with $Rhat = 1.006 <= 1.05$, zero divergences, and minimum ESS 285.2, while incurring $"TVD"_("mode") = 0.272$ and $e_"true" = 0.551$. Mean error rises fourfold from 0.050 on `posteriordb` to 0.206 (mean $"TVD"_("mode") = 0.114$) on the fuzzed counterexamples.
- *Multi-Path Pathfinder converts silent $khat$ failures into flagged failures, yet still fails 9/10 counterexamples.* Under the $khat <= 0.50$ diagnostic rule, 8-path BlackJAX MPF commits 0% silent failures on both `posteriordb` (0/3 pass, 3/3 flagged, median $khat = 1.132$, mean error 0.826) and Bayes-AFL's shrunk counterexamples (1/10 pass, 9/10 flagged, median $khat = 0.992$, mean $e_"true" = 0.420$, mean $"TVD"_("mode") = 0.239$). Even so, on two shrunk 2-mode Gaussian counterexamples, all 8 paths collapse onto a single component with $"ESS"/N = 1.000$ (1,024/1,024 effective draws) and $"TVD"_("mode") = 0.286$ ($e_"true" = 0.505$); only small importance-weight bumps in the far tail of the captured mode push $khat$ above 0.50, so any workflow checking effective sample size without $khat$ would miss the mode collapse.
- *Hardened routing beats standalone production solvers on shrunk counterexamples.* On the same 10 counterexamples, BayesSort Gen-3 achieves 90% clean pass and 0% silent failure (mean $e_"true" = 0.136$, mean $"TVD"_("mode") = 0.039$), ahead of both production BlackJAX Window-Adapted NUTS (70% pass, 10% silent) and BlackJAX MPF (10% pass, 0% silent).

= Limitations and Conclusion

Bayes-AFL has two main boundaries. First, our current Tier A grammar covers dimensions $D in [2, 12]$ with up to 5 mixture components and 6 warps; while exact ground-truth evaluation stays under 40 ms/candidate at 12D, scaling constructive pushforward fuzzing to $D >= 50$ requires sparse or low-rank coupling warps and tighter evaluation budgets for the Oracle Solvability Gate. Second, the Oracle Solvability Gate certifies solvability relative to its fixed reference portfolio $cal(O)$, and BayesSort Gen-3's extra reliability trades higher evaluation cost when Phase-0 escalates to Tempered SMC; tightening Phase-0 thresholds for strictly unimodal targets can reduce average evaluations without losing adversarial robustness.

By combining a constructive pushforward diffeomorphism AST, exact latent-space Mode-TVD, an Oracle Solvability Gate, silent-failure-margin energy scheduling, and Delta-Shrinking, Bayes-AFL turns silent-failure hunting into an automated, reproducible red-team loop. It finds 3.00 times more solvable silent failures than random AST search, removes over half of deformation intensity during shrinking, keeps exact ground-truth evaluation under 40 ms up to 12D, and drives three-generation closed-loop hardening in BayesSort that eliminates silent failures on shrunk counterexamples (50% to 0%), cuts direct 8D red-team silent failures by 75.0% (16.7% to 4.2%), and passes all six applied Bayesian models.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
