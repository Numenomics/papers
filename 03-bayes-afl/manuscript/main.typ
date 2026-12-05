#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference",
  subtitle: "Exposing and Hardening Algorithmic Silent Failures via Exact Pushforward Diffeomorphisms",
  authors: (
    (
      name: "Numenomics Research",
      affiliation: "Harlequin Project (#108 + #102)",
      email: "research@numenomics.ai",
    ),
  ),
  venue: "Working Preprint",
  abstract: [
    Bayesian inference engines still rely on static benchmark suites such as `posteriordb`, Eight Schools, and Neal's funnel. Static benchmarks hide algorithmic blind spots, and standard convergence diagnostics such as split-$Rhat$ and Pareto-smoothed importance sampling ($khat$) can report clean convergence while the sampler misses entire modes or distorts posterior mass. We introduce *Bayes-AFL*, a coverage-guided adversarial fuzzer that searches for minimal, provably solvable target densities triggering algorithmic silent failures in MCMC, importance sampling, and adaptive inference routers. Bayes-AFL mutates a constructive pushforward diffeomorphism abstract syntax tree (AST) that provides exact analytical densities, exact gradients, and millisecond i.i.d. reference draws by construction. From the exact inverse map, we compute *exact latent-space Mode-TVD* via soft Bayes responsibilities, detecting mode collapse with zero asymptotic bias even when components overlap. To prevent the fuzzer from gaming fitness with intractable or degenerate traps, every counterexample must pass Red hygiene checks and an *Oracle Solvability Gate* proving that at least one reference solver succeeds within budget. Discovered counterexamples are reduced by *Delta-Shrinking* (`ddmin`), pruning redundant warps and halving deformation intensities toward identity. Across three 32-iteration CPU campaigns, Bayes-AFL discovers 2.17 times more solvable silent failures than unguided random AST fuzzing (13.5% vs. 6.2% per evaluation) while maintaining a 94.4% Oracle Solvability Gate pass rate (vs. 70.8% for random search). Delta-Shrinking removes 76.4% of warps and 76.2% of warp intensity on average. Co-evolving our adaptive router (*BayesSort*) with Bayes-AFL cuts its silent-failure rate on shrunk counterexamples from 50% (Gen-1) to 20% (Gen-2), and the discovered failure modes transfer directly to realistic Tier B hierarchical funnel, bimodal mixture regression, and heavy-tailed Student-$t$ models.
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

= Introduction

Applied Bayesian workflows depend on general-purpose inference engines such as NUTS @hoffman2014nouturn, Pathfinder @zhang2022pathfinder, and Sequential Monte Carlo (SMC) @delmoral2006sequential. Practitioners judge whether an inference run succeeded using post-hoc convergence diagnostics, primarily rank-normalized split-$Rhat$ @vehtari2021rhat, nested $Rhat$ @margossian2024nestedrhat, and Pareto-smoothed importance sampling shape $khat$ @vehtari2024psis @yao2018yes. These diagnostics catch many sampling defects, yet they share a structural blind spot. When all Markov chains are trapped inside one basin of a multimodal posterior, split-$Rhat$ can report $Rhat approx 1.00$ despite severe posterior bias @pompe2020framework. Similarly, when a local Laplace or variational proposal misses an isolated mode or an unmodeled heavy tail, $khat$ can remain below $0.5$ because the diagnostic only inspects importance ratios over the sampled support @vehtari2024psis.

We call this failure mode an *algorithmic silent failure*: a solver emits clean convergence diagnostics while its posterior approximation suffers large error against the true target distribution. Static benchmark suites such as `posteriordb` @magnusson2025posteriordb, Inference Gym @sountsov2020inferencegym, and BridgeStan @roualdes2023bridgestan cannot systematically expose silent failures in newly tuned samplers or adaptive routers. As Instance Space Analysis (ISA) has shown for optimization and machine learning @smithmiles2023instance @bischl2016aslib, fixed suites cluster in familiar regions of problem space, and algorithms tuned on a fixed corpus can overfit to known geometries while remaining brittle elsewhere.

Prior automated testing methods for probabilistic programming address orthogonal problems. *ProbFuzz* @dutta2018probfuzz generates probabilistic programs from parameterized templates to find compiler, API, and runtime crashes across Stan, Pyro, and Edward. Differential testing across probabilistic programming languages (PPLs) fails to catch algorithmic silent failures when every standard local sampler shares the same geometric blind spot. *Simulation-Based Calibration* (SBC) @geweke2004getting @cook2006validation @talts2018sbc @modrak2025sbc checks marginal or joint calibration averaged over prior-predictive datasets on a single fixed model, whereas red-teaming an inference engine requires searching across posterior geometries for worst-case silent failures. Conversely, recent work on Bayesian-guided software fuzzing @zhang2026bayesianfuzzing operates in the opposite direction, using Bayesian program analysis to guide conventional binary fuzzers toward reachable code bugs.

Building an evolutionary fuzzer for Bayesian inference faces three technical barriers. First, evaluating true posterior error normally requires long reference MCMC runs (often $10^5$ draws per candidate), which makes inner-loop evolutionary search prohibitively slow. Second, a naive fuzzer maximizing solver error will game the objective by synthesizing numerically degenerate or universally intractable targets (such as infinite-variance tails or modes separated by $10^6$ standard deviations) that no finite-budget algorithm can solve. Third, raw mutated posteriors contain stacked transformations that obscure which geometric feature actually caused the failure.

We solve all three barriers with *Bayes-AFL*, a coverage-guided adversarial fuzzer paired with an adaptive escalation router (*BayesSort*, Harlequin `#102`). Our contributions are fourfold:

1. *Constructive pushforward diffeomorphism AST with exact latent Mode-TVD.* We represent candidate targets as compositions of invertible, smooth warps applied to a Gaussian or Student-$t$ mixture base @rezende2015variational @dinh2017density @papamakarios2021normalizing @marzouk2016sampling. Every mutated program provides exact analytical log-densities, exact analytical gradients, and millisecond i.i.d. reference draws. Inverting draws back to the latent base yields exact soft Bayes responsibilities and an asymptotically unbiased *latent-space Mode-TVD* metric.
2. *Diagnostic-bitmap coverage-guided fuzzing.* Following greybox fuzzers such as AFL @zalewski2014afl and AFL++ @fioraldi2020aflpp, Bayes-AFL hashes solver behavior (routing stage, diagnostic regime, silent-failure indicator, base family, multimodality, and primary warp) into a coverage bitmap and schedules parent mutations inversely with branch hit counts.
3. *Oracle Solvability Gate and Delta-Shrinking (`ddmin`).* Every counterexample must pass numerical Red hygiene checks and an Oracle Solvability Gate proving that at least one reference primitive solves the target cleanly within budget. Promoted counterexamples are minimized by Delta-Shrinking @zeller2002simplifying @dutta2019storm, pruning redundant warps and halving warp intensities toward identity while preserving the silent failure.
4. *Closed-loop co-evolution and Tier B real-world transfer.* We demonstrate empirically that counterexamples discovered by Bayes-AFL drive concrete hardening of the BayesSort router (cutting its silent-failure rate from 50% to 20%) and transfer directly to realistic Tier B hierarchical funnel, bimodal mixture regression, and heavy-tailed Student-$t$ regression models.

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
  A *pushforward program* $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 10]$ consists of:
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
  Every counterexample $P$ admitted by Bayes-AFL is (a) a smooth, normalizable density with finite second moments and bounded local Lipschitz constant on its typical set, and (b) provably solvable to accuracy $tau_"orc"$ by a finite-budget solver $cal(A)^* in cal(O)$. Thus any silent failure of a target solver $cal(A)$ on $P$ witnesses an actionable algorithmic or routing defect in $cal(A)$ rather than an unsolvable target pathology.
]

#proof[
  Part (a) follows directly from Proposition 1 and the Red Hygiene Gate: bounded covariance eigenvalues $[10^(-4), 10^4]$ and $nu >= 2.5$ guarantee finite second moments and non-degenerate support, while the bijection and Jacobian checks guarantee exact evaluation of $ell_P$ and $nabla ell_P$. Part (b) holds by construction of the Oracle Solvability Gate: admission requires an explicit witness $cal(A)^* in cal(O)$ with $e_"true"(cal(A)^*, P) <= tau_"orc"$. When $cal(A)$ fails silently ($e_"true"(cal(A), P) >= tau_"err"$ with clean diagnostics), the pair $(cal(A), cal(A)^*)$ forms a constructive differential witness that $P$ is tractable within budget.
]

== Coverage-Guided Mutation and Delta-Shrinking (`ddmin`)

Bayes-AFL maintains an evolutionary corpus $cal(C)$ and a branch-hit counter $h(b)$ indexed by the *diagnostic coverage bitmap*
$ b(P, cal(A)) := ("stage"_"used", ind["silent"], ind["diag_clean"], "base_kind", ind[M > 1], "primary_warp"). $
At each iteration, Bayes-AFL samples a parent $P in cal(C)$ with probability proportional to its branch-hit energy
$ E(P) = 1 / (1 + h(b(P, cal(A)))) dot (0.25 + max(F(P), 0)), $
where $F(P)$ is the dual-mode attack fitness rewarding false confidence (early exit or clean diagnostics with large $e_"true"$) and false escalation (expensive Stage 3 execution on targets that Pathfinder-IS solves cheaply). One of eight structured AST mutation operators then modifies $P$: perturbing warp parameters, inserting a new warp at the head, pruning a warp, swapping the primary warp, flipping between Gaussian and Student-$t$ bases, splitting or perturbing mixture modes, collapsing to a strongly warped unimodal target, or perturbing base moments and trailing rotations.

When a solvable silent counterexample $P$ is promoted, Bayes-AFL runs *Delta-Shrinking* (`ddmin`) @zeller2002simplifying. First, it performs greedy backward warp deletion: for $i = K, dots, 1$, it removes $T_i$ if the reduced program passes Red hygiene and preserves the failure predicate $psi(P')$ (silent failure or at least $80%$ of original error). Second, it tests halving ($0.5 times$) and $0.75 times$ scaling of all remaining warp intensities toward the identity map, followed by a final Oracle Solvability Gate check.

#proposition(title: "Delta-Shrinking Termination and 1-Minimality")[
  Let $P$ have $K$ warps and satisfy failure predicate $psi(P)$. If $psi$ is evaluated deterministically and the shrink budget allows $K + 2$ checks, Delta-Shrinking terminates in at most $K + 2$ evaluations with a reduced program $P^*$ satisfying $psi(P^*)$, $|"warps"(P^*)| <= K$, and $\|alpha(P^*)\|_1 <= \|alpha(P)\|_1$. Moreover, if the backward pruning pass is monotone under warp deletion, $P^*$ is 1-minimal: deleting any single remaining warp violates $psi$ or Red hygiene.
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

All experiments run on CPU in 47.64 seconds total via our reproducible benchmark runner (`code/python/run_bench.py`), which checks analytical vector-Jacobian product (VJP) gradients against central finite differences before launching campaigns (verified maximum error $1.64 times 10^(-9)$).

== Experimental Setup

We evaluate three target-generation strategies against an adaptive 3-stage escalation router (*BayesSort*, Harlequin `#102`):
- *Bayes-AFL (ours):* Coverage-guided AST mutation with branch-hit energy scheduling, Red hygiene, Oracle Solvability Gate, and Delta-Shrinking across 3 random seeds ($T = 32$ iterations per seed, 96 evaluations total).
- *Random AST Fuzzing (ablation):* Unguided sampling of valid Tier A pushforward programs with identical budget ($3 times 32$ evaluations) and the same Oracle Solvability Gate, isolating the value of coverage feedback.
- *Static Harlequin Suite:* Four exact-sampleable benchmark targets from `harlequin/shared/targets.py` (`neals_funnel_10d`, `rosenbrock_10d`, `gmm_4mode_10d`, and `student_t_10d`).

To test closed-loop co-evolution, we compare two generations of the BayesSort router alongside standalone *Local HMC* (4 chains, diagonal mass preconditioning), *Pathfinder IS* (diagonal Laplace importance sampling), and *Tempered SMC* (12-stage adaptive tempering with HMC rejuvenation). *BayesSort Gen-1* gates Stage 1 and Stage 2 early exits solely on $khat < 0.70$ and $"ESS"/N >= 0.03$. *BayesSort Gen-2* adds two independent soundness audits motivated by Bayes-AFL counterexamples: an outer-shell log-density envelope audit at $6 sigma$ along 10 whitened directions, and a dispersed multiscale basin audit from 8 radial shells ($1.5 sigma$ to $12 sigma$), plus strict `plan_key` and `exec_key` separation to eliminate selection bias. On final taxonomy evaluation, every counterexample is wrapped in a fresh random orthogonal isometry, shift, and hidden log-normalizing constant (`with_random_isometry`) so no solver can exploit coordinate alignment.

== Coverage-Guided Discovery vs. Random AST and Static Suites

@tab-campaign and @fig-discovery summarize fuzzing performance across the three seeds.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Comparison of Bayes-AFL against unguided Random AST fuzzing (mean across 3 seeds, 32 iterations each) and the static Harlequin benchmark suite.],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 100%),
  caption: [Fuzzing progress over 32 iterations (mean +/- SE across 3 seeds). Panel A: Bayes-AFL discovers 2.17 times more solvable silent failures than unguided Random AST search. Panel B: Random AST visits more benign raw bitmap states by sampling uniformly, whereas Bayes-AFL concentrates mutation energy on silent-failure boundaries.],
) <fig-discovery>

Two empirical findings stand out. First, Bayes-AFL discovers *2.17 times more solvable silent failures* per campaign than unguided Random AST fuzzing: 13.5% of evaluations (mean 4.33 solvable silent failures per 32-iteration run, 3.33 unique silent signatures) versus 6.2% for Random AST (mean 2.00 per run, 2.00 unique signatures). Second, Bayes-AFL achieves a *94.4% Oracle Solvability Gate pass rate* (100% on seeds 1 and 2, 83.3% on seed 0), compared to 70.8% for Random AST (ranging from 50.0% to 87.5%). Unguided random AST sampling frequently drifts into unsolvable extreme warps, whereas mutating from solvable silent parents keeps the search anchored near tractable failure boundaries. Panel B of @fig-discovery also shows an instructive contrast: Random AST visits more raw bitmap tuples (25.7 vs. 19.3) because it spreads evaluations uniformly across non-failing warp families, while Bayes-AFL trades benign breadth for concentrated discovery of solvable silent failures.

== Delta-Shrinking Minimality

Across the 11 promoted solvable silent counterexamples from Bayes-AFL, Delta-Shrinking achieves a mean AST node compression ratio of *0.722* (a 27.8% reduction in structural nodes). More striking is warp reduction (@fig-shrinking): Delta-Shrinking prunes mean warp count from *1.91 to 0.45* (removing 76.4% of warps) and cuts mean deformation intensity from *0.382 to 0.091* (a 76.2% reduction), while preserving both silent failure and oracle solvability.

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 100%),
  caption: [Delta-Shrinking (`ddmin`) complexity reduction across 11 promoted solvable silent counterexamples. Pruning redundant warps and halving deformation intensities isolates the minimal geometric cause of each failure.],
) <fig-shrinking>

Concrete shrunk reproducers show why minimization matters for debugging. In seed 1 (slot 1), the raw fuzzed counterexample was a 6-node stacked program `d3:normal(K=2):RosenbrockShear+SinhArcsinh+OrthogonalMix` (3 warps, intensity 0.758) that caused BayesSort Gen-1 to silently fail ($khat = 0.066$, $"TVD" = 0.243$, $e_"true" = 0.449$). Delta-Shrinking stripped all three warps down to `d3:normal(K=2):Identity` (3 nodes, 0 warps), proving that the displaced minority mode alone triggered false confidence. In seed 1 (slot 2), Delta-Shrinking reduced `d3:normal(K=3):SinhArcsinh+OrthogonalMix` (intensity 0.719) to `d3:normal(K=3):SinhArcsinh` with halved intensity 0.359 while preserving $"TVD" = 0.477$ and $khat = 0.000$.

== Solver Failure Taxonomy and Closed-Loop Co-Evolution

To map solver footprints and measure co-evolutionary hardening, we evaluate all five inference methods on 10 deduplicated shrunk minimal counterexamples wrapped in random orthogonal isometries. @tab-taxonomy and @fig-taxonomy report the breakdown into silent failures, flagged failures, and clean passes.

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Solver failure taxonomy across 10 shrunk minimal counterexamples under random isometry blinding. Co-evolutionary hardening in BayesSort Gen-2 reduces silent failures from 50% to 20%.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 100%),
  caption: [Outcome breakdown across five solvers on 10 shrunk counterexamples. Single-mode Pathfinder IS and unhardened BayesSort Gen-1 fail silently on half of all counterexamples; Gen-2 soundness audits cut silent failures by 60% relative.],
) <fig-taxonomy>

Every standalone solver exhibits a distinct footprint. *Pathfinder IS* is cheapest (846 target evaluations) but achieves 0% clean passes and fails silently on 50% of counterexamples (mean $e_"true" = 0.808$, mean Mode-TVD $= 0.428$) because its diagonal Laplace proposal locks onto a single mode and emits low $khat$. *Local HMC* (4 chains, 5,247 evaluations) flags 60% of failures via elevated $Rhat$, yet still suffers a 30% silent-failure rate when all four chains initialize in the same basin and report $Rhat <= 1.05$ with mean Mode-TVD $= 0.235$. *Tempered SMC* achieves the highest clean-pass rate (70%) and lowest error (mean $e_"true" = 0.214$, mean Mode-TVD $= 0.083$), at the highest cost (17,964 evaluations).

Comparing *BayesSort Gen-1* against *BayesSort Gen-2* demonstrates the constructive value of closed-loop co-evolution. Without Bayes-AFL's soundness audits, Gen-1 exits early on half of the counterexamples (50% silent failures, mean $e_"true" = 0.517$, mean Mode-TVD $= 0.281$). Adding the Gen-2 outer-shell tail and dispersed-basin audits cuts the silent-failure rate from *50% to 20%* (a 60% relative reduction), lowers mean $e_"true"$ from 0.517 to 0.344, lowers mean Mode-TVD from 0.281 to 0.174, and raises clean passes from 30% to 40%, while still spending 42% fewer evaluations than unconditional Tempered SMC (10,389 vs. 17,964).

== Real-World Transfer to Tier B Hierarchical Models

A natural concern with synthetic pushforward warps is whether discovered failures transfer to applied Bayesian models. We test all five solvers on three Tier B hierarchical and mixture templates with known references: a 6D centered hierarchical normal funnel (matching Eight Schools geometry @neal2003slice), a 4D bimodal mixture regression with label-switching basins, and a 5D correlated Student-$t$ ($nu = 3$) robust regression posterior. @tab-tierb reports the results.

#figure(
  include "../results/tables/tab3_tier_b_transfer.typ",
  caption: [Transfer evaluation on three realistic Tier B hierarchical and mixture models. Silent failures uncovered in Tier A recur directly on Tier B models, and BayesSort Gen-2 eliminates every silent failure across all three templates.],
) <tab-tierb>

The exact silent failure modes isolated in Tier A reappear on Tier B models:
- On *Bimodal Mixture Regression (4D)*, Local HMC suffers a textbook silent failure: $Rhat = 1.011$ (barely above the strict 1.01 threshold) while missing the secondary mode with $"TVD" = 0.350$ and $e_"true" = 0.478$. Pathfinder IS fails silently on the same model ($khat = 0.047$, $"TVD" = 0.350$). BayesSort Gen-2 detects both basins and escalates to Stage 3 SMC, achieving $"TVD" = 0.010$ and $e_"true" = 0.086$.
- On *Centered Hierarchical Funnel (6D)*, Pathfinder IS fails silently ($khat = 0.330$, $e_"true" = 0.438$), whereas BayesSort Gen-2 escalates to Stage 3 and flags the funnel ($Rhat = 1.151$, zero silent failure).
- On *Student-$t$ Regression (5D)*, Pathfinder IS again fails silently ($khat = 0.094$, $e_"true" = 0.268$), and BayesSort Gen-1 stops prematurely at Stage 2 ($e_"true" = 0.661$). BayesSort Gen-2 catches the heavy tails via its outer-shell audit, escalates to Stage 3, and passes cleanly ($e_"true" = 0.171$, zero silent failure).

Across all three Tier B models, BayesSort Gen-2 commits *zero silent failures*, confirming that hardening against shrunk Tier A counterexamples transfers directly to applied hierarchical and mixture posteriors.

= Limitations and Conclusion

Bayes-AFL has two main boundaries. First, our current Tier A grammar covers dimensions $D in [2, 10]$ with up to 5 mixture components and 6 warps; scaling constructive pushforward fuzzing to $D >= 50$ requires sparse or low-rank coupling warps and tighter evaluation budgets for the Oracle Solvability Gate. Second, the Oracle Solvability Gate can only certify solvability relative to its fixed reference portfolio $cal(O)$; if every solver in $cal(O)$ fails on a genuinely solvable high-dimensional geometry, the gate conservatively rejects that candidate.

Even within these bounds, coverage-guided adversarial fuzzing changes how inference engines are tested. By combining a constructive pushforward diffeomorphism AST, exact latent-space Mode-TVD, an Oracle Solvability Gate, and Delta-Shrinking, Bayes-AFL turns silent-failure hunting from ad-hoc static benchmarking into an automated, reproducible red-team loop. It discovers 2.17 times more solvable silent failures than random AST search, shrinks counterexamples by removing over three-quarters of redundant warps, and drives measurable hardening in adaptive inference routers that transfers cleanly to realistic hierarchical and mixture models.
