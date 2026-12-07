#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Bayes-AFL: Coverage-Guided Adversarial Fuzzing for Bayesian Inference",
  subtitle: "Adversarial Pushforward Test Suites for Bayesian Diagnostics and Adaptive Routers",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  abstract: [
    Standard Bayesian convergence diagnostics such as split-$Rhat$ and Pareto-smoothed importance sampling ($khat$) can report clean convergence while a sampler misses entire modes. We introduce Bayes-AFL, a coverage-guided adversarial fuzzer that mutates a constructive pushforward diffeomorphism abstract syntax tree (AST) with five core warps and three Stan-like hierarchical primitives (`PartiallyCenteredGroupFunnel`, `LocalGlobalHorseshoeWarp`, and `CorrelatedLogisticSkewBlock`). Inverting draws back to the latent base yields analytical log-densities, gradients, and a latent-space component-mass discrepancy (Mode-TVD). Across three 32-iteration 3D CPU campaigns, seeded Bayes-AFL finds 18/96 solvable silent failures (15/96 at $e_"true" < 0.25$) versus 6/96 for unguided Random AST sampling; however, curated seeding confounds this contrast and the difference is not statistically significant ($p approx 0.25$). In a 4D to 5D hierarchical campaign (72 evaluations), Bayes-AFL finds 9/72 solvable silent failures and compresses four candidates by 48.9% in deformation intensity without guaranteeing failure preservation (0/12 silent failures under blinded re-evaluation). Hardening our adaptive router (BayesSort) to Gen-3 yields 0/10 silent failures on 10 shrunk 3D counterexamples (vs. 3/10 for Gen-1/Gen-2; 10/10 accuracy pass, 6/10 strict pass, 4/10 accurate runs flagged) and 6/6 strict passes on its Tier B calibration set, though under direct 8D fuzzing Gen-3 still fails silently on 4/24 targets (matching Gen-1). Across 115 cross-library runs in BlackJAX and NumPyro, 6/50 fuzzed 3D panel runs fail silently (4/5 configurations), while three hand-written suites trigger silent failures in 14/20 oracle-solvable runs, 6/15 hierarchical runs (one lacking a 1,024-particle SMC witness), and 21/30 unverified stress runs.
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

Prior automated testing methods for probabilistic programming target different goals. *ProbFuzz* @dutta2018probfuzz generates probabilistic programs from parameterized templates to find compiler, API, runtime, and statistical accuracy bugs across Stan, Pyro, and Edward (comparing either against another PPL or against an exact analytical result when available), and *Storm* @dutta2019storm reduces crashing and inaccurate programs via delta debugging. Differential cross-PPL accuracy checks still miss algorithmic silent failures when every standard local sampler shares the same geometric blind spot. *Simulation-Based Calibration* (SBC) @geweke2004getting @cook2006validation @talts2018sbc @modrak2025sbc checks rank exchangeability of parameter or data-dependent test quantities averaged over prior-predictive draws on a single fixed model, whereas red-teaming an inference engine requires adaptive search over individual posterior geometries under an explicit diagnostic-versus-error predicate. Bayesian-guided software fuzzing @zhang2026bayesianfuzzing works in the opposite direction, using Bayesian program analysis to guide binary fuzzers toward reachable code bugs.

Building an evolutionary fuzzer for Bayesian inference runs into three obstacles. First, evaluating posterior error normally requires long reference MCMC runs (often $10^5$ draws per candidate), which makes inner-loop evolutionary search slow. Second, a naive fuzzer maximizing solver error will game the objective by synthesizing numerically unstable or universally intractable targets (such as extreme tails or modes separated by $10^6$ standard deviations) that no finite-budget algorithm can solve. Third, raw mutated posteriors contain stacked transformations that obscure which geometric feature contributed to the failure.

We address these obstacles with Bayes-AFL, a coverage-guided adversarial fuzzer paired with an adaptive escalation router (BayesSort). BayesSort is co-evolved across three generations and builds on fast quasi-Newton initialization ideas such as Pathfinder-to-MCMC @zhang2022pathfinder by adding diagnostic-gated escalation across IS, HMC, and Tempered SMC. Our work makes four contributions:

1. *Constructive pushforward diffeomorphism AST with latent Mode-TVD.* We represent candidate targets as compositions of invertible, smooth warps applied to a Gaussian or Student-$t$ mixture base @rezende2015variational @dinh2017density @papamakarios2021normalizing @marzouk2016sampling. Every mutated program provides analytical log-densities, analytical gradients, and fast i.i.d. reference draws. Inverting draws back to the latent base yields soft Bayes responsibilities and a consistent latent-space component-mass discrepancy (Mode-TVD).
2. *Energy-guided diagnostic-bitmap fuzzing.* Following greybox fuzzers such as AFL @zalewski2014afl and AFL++ @fioraldi2020aflpp, Bayes-AFL hashes solver behavior (routing stage, diagnostic regime, silent-failure indicator, base family, multimodality, and primary warp) into a coverage bitmap and schedules parent mutations using a continuous silent-failure margin weighted by branch rarity, signature novelty, and oracle solvability feedback. In our 3D comparison, this mechanism is paired with curated seeds $S_0$, so the observed discovery difference ($18/96$ vs. $6/96$, $p approx 0.25$) reflects the combined effect of seeding and energy scheduling.
3. *Oracle Solvability Gate and budgeted greedy shrinking.* Every counterexample must pass numerical hygiene checks and an Oracle Solvability Gate witnessing that a reference solver reaches bounded error within budget. Promoted counterexamples are compressed by a budgeted greedy backward-pruning and intensity-scaling pass @zeller2002simplifying @dutta2019storm.
4. *Three-generation co-evolution and cross-library evaluation.* Bayes-AFL counterexamples drive hardening of BayesSort across three generations. Adding a Phase-0 overdispersed mode-probe, Laplace-residual checks, and multi-diagnostic disagreement in Gen-3 reduces silent failures on 10 frozen shrunk 3D counterexamples from 3/10 (Gen-1 and Gen-2) to 0/10 (Gen-3), though at roughly twice the evaluation budget of standalone Tempered SMC and with 4/10 accurate runs flagged. We evaluate transfer across six Tier B calibration densities, direct 8D red-teaming, and five BlackJAX and NumPyro configurations on both the fuzzed 3D panel and three hand-written cross-library suites.

= Related Work and Positioning

@tab-positioning compares Bayes-AFL with existing probabilistic programming test suites, calibration checks, and static benchmarks.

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
    [Ground truth], [Cross-PPL / exact checks / crashes], [Prior-posterior rank tests], [Reference MCMC draws], [Pushforward draws + Mode-TVD],
    [Minimization], [Syntactic `ddmin` (Storm)], [None], [None], [Budgeted AST + intensity shrinking],
    [Solvability], [Unconstrained], [Assumed well-posed], [No finite-budget gate], [Oracle Solvability Gate],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Positioning of Bayes-AFL against PPL testing @dutta2018probfuzz @dutta2019storm, Simulation-Based Calibration @talts2018sbc @modrak2025sbc, and static benchmark suites @magnusson2025posteriordb.],
) <tab-positioning>

*PPL testing, debugging, and verified compilation.* ProbFuzz @dutta2018probfuzz uncovered 67 compiler, runtime, and cross-PPL statistical accuracy bugs in Edward, Pyro, and Stan by instantiating program templates. Storm @dutta2019storm applied delta debugging to minimize both crashing and inaccurate probabilistic programs, SixthSense @dutta2022sixthsense trained classifiers on code motifs to predict non-convergence, ASTRA @huang2023astra analyzed robustness transformations, ProbCompCert @tassarotti2023probcompcert formally verified density compilation in Coq, and ProbTest @christensen2025probtest bounded unit-test counts for stochastic programs. A recent artifact study of mutation testing in Bayesian workflows @jarma2026bayesianworkflow found that syntactic code mutations mostly trigger runtime errors or leave posteriors unchanged. Bayes-AFL avoids syntactic mutation altogether by mutating a semantic diffeomorphism AST whose targets are always valid smooth densities.

*SBC and convergence diagnostics.* Joint-distribution tests @geweke2004getting and SBC @cook2006validation @talts2018sbc @modrak2025sbc validate an inference algorithm on average over prior-predictive draws for a fixed model, with recent extensions adding data-dependent test quantities to detect prior-returning bugs @modrak2025sbc. Convergence diagnostics such as split-$Rhat$ @vehtari2021rhat, nested $Rhat$ @margossian2024nestedrhat, and PSIS $khat$ @vehtari2024psis @yao2018yes diagnose mixing or tail heaviness from finite draws without ground truth. Bayes-AFL tests those diagnostics adversarially across a dynamic model space.

*Algorithm selection, ISA, and known solver pathologies.* Rice's algorithm selection framework @rice1976algorithm, meta-learning @smithmiles2009cross, ASlib @bischl2016aslib, and Instance Space Analysis @smithmiles2023instance advocate mapping algorithm footprints across synthetic instances that fill uncovered regions of feature space. Known Bayesian inference pathologies include hierarchical funnels @neal2003slice @betancourt2015hamiltonian @betancourt2017conceptual, heavy-tailed ergodicity loss @livingstone2019geometric, curved Rosenbrock ridges @pagani2022n, and isolated multimodal basins @pompe2020framework. Bayes-AFL synthesizes compact combinations of these pathologies automatically, adapting coverage-guided fuzzing @zalewski2014afl @fioraldi2020aflpp and property-based shrinking @claessen2000quickcheck @maciver2019hypothesis @zeller2002simplifying to continuous posterior geometry.

= Methodology and Theoretical Guarantees

Let $p(theta)$ be a target probability density on $RR^D$ with unnormalized log-density $ell(theta) = log ptilde(theta)$ and exact normalizing constant $Z = integral ptilde(theta) dif theta$. An inference solver $cal(A)$ queries $(ell(theta), nabla ell(theta))$ through a metered oracle and returns weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ together with scalar convergence diagnostics (such as split-$Rhat$ for multi-chain MCMC or Pareto-$khat$ for importance sampling).

#definition(title: "Algorithmic Silent Failure and Four-Way Outcomes")[
  Given an estimated posterior discrepancy $e(cal(A), p) >= 0$, an error threshold $tau_"err" > 0$, and diagnostic acceptance ceilings $tau_R > 1$ (for multi-chain MCMC) and $tau_k > 0$ (for importance sampling and SMC), solver $cal(A)$ emits a *clean diagnostic* if its applicable diagnostic is finite and satisfies $Rhat <= tau_R$ (plus zero post-warmup divergences for MCMC) or $khat <= tau_k$, and a *diagnostic alarm* otherwise (missing or non-finite required diagnostics count as an alarm; ESS has no acceptance threshold here). Combining error and diagnostics yields four disjoint outcomes:
  1. *Strict clean pass:* $e(cal(A), p) < tau_"err"$ with a clean diagnostic.
  2. *Flagged accuracy pass:* $e(cal(A), p) < tau_"err"$ with a diagnostic alarm. Some flagged accuracy passes are false alarms on well-mixed runs, while others are genuine non-mixing alarms that pass accuracy only by lucky chain allocation (for instance, all four chains landing in a single mode whose weight happens to match the target within $tau_"err"$). We refer to the union of strict clean pass and flagged accuracy pass ($e < tau_"err"$) as an *accuracy pass*.
  3. *Flagged failure:* $e(cal(A), p) >= tau_"err"$ with a diagnostic alarm.
  4. *Algorithmic silent failure:* $e(cal(A), p) >= tau_"err"$ with a clean diagnostic.
  In our experiments, we set $tau_"err" = 0.25$, $tau_R = 1.05$, and $tau_k = 0.50$.
]

== Constructive Pushforward Diffeomorphism AST

To avoid the reference-MCMC bottleneck while guaranteeing smooth, normalizable densities, Bayes-AFL defines a typed Tier A abstract syntax tree (AST) of pushforward diffeomorphisms.

#definition(title: "Constructive Pushforward Diffeomorphism AST")[
  A *pushforward program* $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 12]$ consists of:
  1. A tractable base mixture $B$ on $RR^D$ with $M in [1, 5]$ components, weights $pi in Delta^(M-1)$ ($pi_m >= 0.05$), means $mu_m in [-6, 6]^D$, scales $sigma_m in [0.1, 5.0]^D$, and component family either diagonal Gaussian or independent Student-$t$ ($nu >= 2.5$).
  2. A finite sequence of $K <= 6$ smooth $C^infinity$ bijections $T_k : RR^D -> RR^D$ (capped at $K <= 5$ during mutation) drawn from five core primitives (searched by our 3D fuzzing campaigns) plus three Stan-like hierarchical primitives (used in both 4D to 5D AST mutation and hand-built latent-class verification targets) with Tier A validation bounds (mutation clipping bounds in parentheses):
     - smoothly capped `FunnelWarp`: $y_j = x_j exp(0.5 alpha dot 3.5 tanh(x_a / 3.5))$ for $j != a$, $|alpha| <= 1.5$ (mutation $|alpha| <= 1.15$);
     - volume-preserving `RosenbrockShear`: $y_j = x_j + alpha(x_a^2 - b)$ for $j != a$, $|alpha| <= 0.8$ (mutation $|alpha| <= 0.50$, $b in [0.3, 1.5]$);
     - elementwise `SinhArcsinh`: $y_j = sinh(delta_j arcsinh(x_j) + epsilon_j)$ with $|epsilon_j| <= 1.8$ (mutation $|epsilon_j| <= 1.25$) and $delta_j in [0.4, 2.2]$ (mutation $delta_j in [0.55, 1.85]$);
     - rank-1 `PlanarPinch`: $y = x + alpha tanh(u^top x + b) u$ with unit direction $norm(u)_2 = 1$ and $|alpha| <= 0.85$ (mutation $|alpha| <= 0.65$, $|b| <= 1.2$);
     - rigid `OrthogonalMix`: $y = Q x + t$ with orthogonal matrix $Q^top Q = I_D$ (generated via QR decomposition in code and checked numerically to $max_(i,j) |(Q^top Q - I_D)_(i j)| <= 10^(-4)$);
     - Stan-like `PartiallyCenteredGroupFunnel`: couples distinct hyper-location $x_(a_mu)$ and hyper-log-scale $x_(a_tau)$ axes ($a_mu != a_tau$) into a disjoint group subset $cal(G) subset.eq \{1, dots, D\} without \{a_mu, a_tau\}$ via $y_j = gamma x_(a_mu) + exp(alpha c tanh(x_(a_tau) / c) + log sigma_0) x_j$ ($j in cal(G)$, $|alpha|, |gamma| <= 1.35$, $|log sigma_0| <= 1.5$, $c = 3.5$);
     - regularized `LocalGlobalHorseshoeWarp`: couples global log-scale $x_(a_tau)$ and local log-scales $x_(a_(lambda_m))$ into coefficients $x_(a_(beta_m))$ on pairwise disjoint coordinate indices $a_tau, \{a_(lambda_m)\}, \{a_(beta_m)\}$ with smooth slab regularization $log tilde(sigma)_m = u_m - 1/2 "softplus"(2(u_m - log c_"slab"))$ where $u_m = alpha_tau c tanh(x_(a_tau)/c) + s_tau + alpha_lambda c tanh(x_(a_(lambda_m))/c)$ and $y_(a_(beta_m)) = tilde(sigma)_m x_(a_(beta_m))$ ($alpha_tau, alpha_lambda in [0, 1.35]$, $log c_"slab" in [-0.5, 3.0]$, $|s_tau| <= 2.0$);
     - collinear `CorrelatedLogisticSkewBlock`: applies an elementwise bi-Lipschitz bent-linear hyperbola $u_j = a_j x_j + b_j (sqrt(x_j^2 + epsilon^2) - epsilon)$ with $a_j = (s_j^+ + s_j^-)/2$, $b_j = (s_j^+ - s_j^-)/2$ ($s_j^+, s_j^- in [0.2, 3.5]$, $epsilon >= 0.1$) followed by AR(1) ($|rho| <= 0.95$) or equicorrelated ($-1/(D-1) < rho <= 0.95$, ensuring positive definiteness) Cholesky mixing $y = L(rho) u$.
  3. An arbitrary hidden log-normalizing offset $c in RR$.
  The target random variable is $theta = T(z) := (T_K compose dots.c compose T_1)(z)$ for $z tilde B$.
]

#proposition(title: "Pushforward Diffeomorphism Exactness")[
  For every ideal pushforward program $P = (B, (T_1, dots, T_K), c)$ satisfying Definition 2 (with exact orthogonal matrices $Q^top Q = I_D$ and unit directions $norm(u)_2 = 1$), the composite map $T = T_K compose dots.c compose T_1$ is a global $C^1$-diffeomorphism on $RR^D$. Consequently:
  1. Drawing $z tilde B$ and setting $theta = T(z)$ produces exact i.i.d. samples from the pushforward density $p_P$.
  2. The unnormalized log-density $ell_P(theta) = log p_B(T^(-1)(theta)) - sum_(k=1)^K log |det J_(T_k)(z_(k-1))| + c$, where $z_k = T_k(z_(k-1))$ and $z_0 = T^(-1)(theta)$, equals $log p_P(theta) + c$ everywhere on $RR^D$.
]

#proof[
  Each primitive warp is a global $C^1$-diffeomorphism under Definition 2. `FunnelWarp`, `PartiallyCenteredGroupFunnel`, and `LocalGlobalHorseshoeWarp` all have triangular Jacobians with strictly positive diagonal entries (since bounded $tanh$ and slab-regularized softplus scales remain strictly positive everywhere), and `RosenbrockShear` has a unit-diagonal triangular Jacobian ($det = 1$). `SinhArcsinh` is strictly increasing and surjective coordinatewise since $delta_j >= 0.4 > 0$. `CorrelatedLogisticSkewBlock` composes a strictly positive-derivative hyperbola ($phi'_j(x_j) = a_j + b_j x_j / sqrt(x_j^2 + epsilon^2) >= min(s_j^+, s_j^-) >= 0.2 > 0$, with exact closed-form quadratic inverse) with an invertible lower-triangular Cholesky factor $L(rho)$ ($det L(rho) > 0$). `OrthogonalMix` is a rigid isometry with $Q^(-1) = Q^top$ and $|det Q| = 1$. For `PlanarPinch`, normalizing any nonzero direction to $norm(u)_2 = 1$ gives the scalar projection $g(s) = s + alpha tanh(s + b)$ along $u$, which satisfies $g'(s) = 1 + alpha "sech"^2(s + b) >= 1 - |alpha| >= 0.15 > 0$ for $|alpha| <= 0.85$ and differs from the identity by at most $|alpha|$, so $g$ is a smooth bijection from $RR$ onto $RR$ with Jacobian determinant $1 + alpha "sech"^2(u^top x + b) > 0$. Because compositions of global $C^1$-diffeomorphisms are global $C^1$-diffeomorphisms, the change-of-variables formula holds globally on $RR^D$.
]

In our numerical evaluator, `PlanarPinch` normalizes nonzero $u$ to unit length and inverts $g(s)$ via 8 undamped Newton steps from $s_0 = s_y$ (a finite grid check of 100,001 points in $[-10, 10]$ at $alpha = plus.minus 0.85, b = 0$ yields maximum reconstruction error below $2 times 10^(-15)$, and hygiene verifies 4 sampled round-trips). All seven remaining primitives have closed-form inverses (QR-generated rotations in code are orthogonal up to floating-point precision; imported near-orthogonal matrices passing the $10^(-4)$ tolerance are inverted via transpose).

== Latent-Space Component-Mass Discrepancy (Mode-TVD)

On multimodal posteriors, nearest-centroid assignment in warped space $theta$ suffers from boundary bias whenever nonlinear warps bend modes around one another or components overlap. Because $T^(-1)$ is known analytically, Bayes-AFL maps weighted solver draws back to latent space and scores component-mass recovery using soft Bayes responsibilities.

#proposition(title: "Consistency of Latent-Space Mode-TVD")[
  Let $P = (B, T, c)$ be a pushforward program with $M >= 2$ base mixture components $p_B(z) = sum_(m=1)^M pi_m p_m(z)$. Define the soft posterior responsibility vector $r_m(z) := pi_m p_m(z) / p_B(z)$ for $m in \{1, dots, M\}$. For weighted draws $\{(theta_n, w_n)\}_{n=1}^N$ with normalized weights $tilde(w)_n = w_n / sum_j w_j$, define the latent-space estimated component weights and Mode-TVD by
  $ hat(pi)_m := sum_(n=1)^N tilde(w)_n r_m(T^(-1)(theta_n)), quad "TVD"_("mode") := 1/2 sum_(m=1)^M |hat(pi)_m - pi_m|. $
  For exact i.i.d. draws from $p_P$ with equal weights $tilde(w)_n = 1/N$ (or normalized weights independent of the draws), $hat(pi)_m$ is finite-sample unbiased ($EE[hat(pi)_m] = pi_m$). More generally, if the weighted empirical measure $sum_(n=1)^N tilde(w)_n delta_(theta_n)$ converges weakly in probability to $p_P$ (as for consistent self-normalized importance sampling or equal-weight ergodic MCMC targeting $p_P$), then $hat(pi)_m ->^p pi_m$ and $"TVD"_("mode") ->^p 0$ as $N -> infinity$, even when mixture components overlap arbitrarily.
]

#proof[
  Under the exact target $theta tilde p_P$, the pullback $z = T^(-1)(theta)$ has distribution $p_B$. Taking the expectation of the responsibility vector gives
  $ EE_(theta tilde p_P)[r_m(T^(-1)(theta))] = EE_(z tilde p_B)[r_m(z)] = integral_(RR^D) (pi_m p_m(z)) / p_B(z) p_B(z) dif z = pi_m integral_(RR^D) p_m(z) dif z = pi_m. $
  With equal weights (or weights independent of i.i.d. draws), linearity of expectation gives $EE[hat(pi)_m] = pi_m$. Since $0 <= r_m(z) <= 1$ is bounded and continuous, convergence in probability of the weighted empirical expectations to $EE_(p_P)$ implies $hat(pi)_m ->^p pi_m$ for every $m$, so $"TVD"_("mode") ->^p 0$ (and $EE["TVD"_("mode")] -> 0$ by bounded convergence).
]

Mode-TVD measures base-component responsibilities, which correspond to distinct modes only when components are well separated, and is identically zero when $M = 1$; it does not measure full posterior error on its own. Moreover, because $"TVD"_("mode")$ is a convex nonnegative function of $hat(pi)$, its finite-sample expectation is positive whenever $hat(pi)$ can differ from $pi$, and draw-dependent self-normalized weights introduce finite-sample ratio bias. If a weighted empirical law converges to an incorrect distribution $Q != p_P$, $hat(pi)_m$ converges to $EE_(theta tilde Q)[r_m(T^(-1)(theta))]$, which can equal $pi_m$ on degenerate symmetric laws (such as concentrating at the midpoint of two equal-weight components). Finally, missing a separated minority component of mass below $0.25$ can yield $"TVD"_("mode") < 0.25$, so Mode-TVD is paired with shape-sensitive metrics.

To capture both unimodal shape distortion and multimodal collapse in one scale-free metric on Tier A, we draw $N_"ref" = 800$ exact reference samples $Y$ (with RMS radius $rho_Y = sqrt(EE[norm(Y - bar(Y))_2^2])$; note that when $nu <= 4 q$, such as $t_(3.5)$ under $q = 1.4$ in `rt_4_sinh_skew_5d`, the population variance of $rho_Y$ is infinite). For non-uniform weights (tested after centering log-weights with absolute tolerance $10^(-12)$ and zero relative tolerance), we resample solver draws with replacement to size $N_"ref"$; for uniform weights, we subsample without replacement only when $N > N_"ref"$ (leaving fewer than $800$ draws when $N < 800$). Mode-TVD always uses the original weighted draws without resampling:
- *Normalized Energy Distance (NED):* zero-truncated U-statistic energy distance on up to 400 draws per sample divided by $rho_Y$.
- *Normalized Quantile Error (NQE):* mean across 32 random unit directions of the RMS error across 19 empirical quantiles ($0.05$ to $0.95$), standardized by each reference projection's sample SD.
- *Normalized 2-Sliced Wasserstein Distance (SWD):* 64-projection 2-SWD divided by $rho_Y / sqrt(D)$.
On Tier A pushforward targets, we define $e_"true" := max("NED", "NQE", "TVD"_("mode"))$ (in practice, NED is near $0.002$ on exact draws and $0.21$ to $0.24$ even on single-mode collapse, so $e_"true"$ is governed by NQE and Mode-TVD). On the Static Suite and Tier B test densities (where latent-space pushforward inverses are generally unavailable), our runner replaces NQE with $0.5 dot "SWD"$ and uses nearest-centroid mode TVD: $e_"true" := max("NED", "TVD", 0.5 dot "SWD")$. On `posteriordb`, error is $max("RMS mean z-error", "RMS SD rel. error")$. Because the three discrepancy definitions differ, pass rates are not directly comparable across Tier A, Tier B/Static, and `posteriordb`.

== Oracle Solvability Gate and Red Hygiene

Without a solvability filter, adversarial fuzzing degenerates into finding numerically unstable densities or intractable traps. Bayes-AFL applies two sequential checks:

1. *Red Hygiene Gate.* Checks Tier A validation bounds, bijection round-trip error $max |T^(-1)(T(z)) - z| <= 10^(-4)$ on 4 exact draws, numerical Jacobian log-determinant agreement within $10^(-4)$ at one draw, finite log-densities and gradients on 64 exact draws, 99th-percentile sample gradient norm $<= 500$, and 64-sample empirical covariance eigenvalues in $[10^(-4), 10^4]$.
2. *Oracle Solvability Gate.* Runs a fixed-budget reference oracle $cal(O)$ on $P$. Specifically, our implementation first runs a 16-start mode scout and attempts Diagonal Laplace IS (400 draws), returning early if $e_"true" <= tau_"orc"$. If Diagonal Laplace IS fails, the gate runs Tempered SMC (280 particles, 14 temperatures) whenever the scout detects $> 1$ basin or $M > 1$, and preconditioned Local HMC (4 chains, 80 warmup / 100 samples) otherwise, recording the witness solver and single-run error.

#definition(title: "Oracle Solvability Gate")[
  A hygiene-passing program $P$ passes the *Oracle Solvability Gate* with practical solvability ceiling $tau_"orc" = 0.35$ if the reference oracle run produces a witness solver $cal(A)^* in cal(O)$ achieving $e_"true"(cal(A)^*, P) <= tau_"orc"$ within its fixed evaluation budget.
]

Our benchmark uses $tau_"orc" = 0.35 > tau_"err" = 0.25$ as a practical solvability ceiling rather than a differential dominance guarantee: on a borderline instance, a witness can score in $[0.25, 0.35]$ while the failing target scores above $0.25$. Establishing differential solvability requires $tau_"orc" < tau_"err"$ from a solver family distinct from the one under test, confirmed on fresh replicate seeds. Furthermore, because mutation operators clip parameters to Tier A bounds before checking, Red Hygiene passes 100% of generated candidates in every campaign and is untested as an adversarial filter.

#proposition(title: "Smoothness, Compositional Moment Conditions, and Oracle Witness")[
  Let $P = (B, (T_1, dots, T_K), c)$ be an ideal hygiene-passing Tier A pushforward program. Define the per-warp polynomial growth exponent $q_k$ by
  $ q_k := cases(2 & "if" T_k "is RosenbrockShear,", max(1, max_j delta_(k,j)) & "if" T_k "is SinhArcsinh,", 1 & "if" T_k "is FunnelWarp, PlanarPinch, OrthogonalMix, or any of the three Stan-like hierarchical warps,") $
  and let $q := product_(k=1)^K q_k$ (with $q = 1$ when $K = 0$).
  1. *Smoothness and compositional finite variance:* $p_P$ is a smooth, normalizable density on $RR^D$ with analytical log-density and VJP gradients. Moreover, $p_P$ has finite population second moments ($EE[norm(theta)_2^2] < infinity$) whenever $B$ is a Gaussian mixture, or whenever $B$ is a Student-$t$ mixture with degrees of freedom $nu > 2 q$. In particular, any finite composition of the three Stan-like hierarchical warps (with `OrthogonalMix`, `FunnelWarp`, or `PlanarPinch`) has $q = 1$ and guarantees finite second moments for every Gaussian or Student-$t$ ($nu > 2$) base.
  2. *Oracle witness:* If $P$ passes the Oracle Solvability Gate, then at least one finite-budget reference run $cal(A)^* in cal(O)$ achieved estimated discrepancy $e_"true"(cal(A)^*, P) <= tau_"orc"$ on that realization.
]

#proof[
  Smoothness and normalizability follow from Proposition 1 because $T$ is a global $C^1$-diffeomorphism pushing forward the normalized density $p_B$. For finite second moments, we show by induction on $k = 0, dots, K$ that $norm((T_k compose dots.c compose T_1)(z))_infinity <= C_k (1 + norm(z)_infinity)^(Q_k)$ for a constant $C_k > 0$ and $Q_k := product_(j=1)^k q_j$. The base case $k = 0$ holds with $C_0 = 1, Q_0 = 1$. For the inductive step, each primitive satisfies $norm(T_k(x))_infinity <= a_k (1 + norm(x)_infinity)^(q_k)$: `OrthogonalMix` is affine ($q_k = 1$); `PlanarPinch` perturbs $x$ by at most $|alpha| <= 0.85$ ($q_k = 1$); `FunnelWarp`, `PartiallyCenteredGroupFunnel`, and `LocalGlobalHorseshoeWarp` apply bounded $tanh$/slab scales and linear couplings ($q_k = 1$); `CorrelatedLogisticSkewBlock` has globally bounded slopes $max(s_j^+, s_j^-) <= 3.5$ composed with linear $L(rho)$ ($q_k = 1$); `RosenbrockShear` adds $alpha(x_a^2 - b)$, which is bounded by $a_k (1 + norm(x)_infinity)^2$ ($q_k = 2$); and `SinhArcsinh` satisfies $|sinh(delta_j arcsinh(x_j) + epsilon_j)| <= e^(|epsilon_j|) (1 + 2|x_j|)^(delta_j) <= a_k (1 + norm(x)_infinity)^(max(1, max_j delta_(k,j)))$ ($q_k = max(1, max_j delta_(k,j))$). Composing the bounds gives
  $ norm(T_k(x))_infinity <= a_k (1 + C_(k-1) (1 + norm(z)_infinity)^(Q_(k-1)))^(q_k) <= C_k (1 + norm(z)_infinity)^(Q_(k-1) q_k), $
  completing the induction. At $k = K$, $norm(T(z))_2^2 <= D norm(T(z))_infinity^2 <= D C_K^2 (1 + norm(z)_infinity)^(2 q)$. Every Gaussian mixture has finite moments of all orders, so $EE[norm(T(z))_2^2] < infinity$. For a Student-$t$ mixture with degrees of freedom $nu$, $(1 + norm(z)_infinity)^(2 q) <= (D + 1)^(2 q) (1 + sum_(j=1)^D |z_j|^(2 q))$, whose expectation is finite whenever $nu > 2 q$. Part 2 holds by definition of the Oracle Solvability Gate.
]

Two scope boundaries apply to Proposition 3. First, the product condition $nu > 2 q$ is sufficient, not necessary (for example, opposite `RosenbrockShear` warps on the same axis can cancel), while our unconstrained Tier A grammar allows Student-$t$ bases with $nu >= 2.5$ alongside stacked `RosenbrockShear` or `SinhArcsinh` warps where $nu <= 2 q$ (for example, two consecutive `SinhArcsinh` warps with $delta = 1.8$ give $q = 3.24$, requiring $nu > 6.48$, so a $t_5$ base has infinite population variance even though its 64-sample covariance passes Red Hygiene). The 64-sample covariance eigenvalue check and 99th-percentile gradient check in Red Hygiene filter for empirical numerical stability; they do not certify population moments or uniform Lipschitz bounds. Second, the Oracle Solvability Gate verifies a single stochastic run at its own budget; a failed gate leaves untried solvers unresolved, and confirming dominance near $tau_"err"$ requires fresh replicate seeds.

== Energy-Guided Coverage Mutation and Budgeted Greedy Shrinking

Bayes-AFL maintains an evolutionary corpus $cal(C)$, a branch-hit counter $h(b)$ indexed by the *diagnostic coverage bitmap*
$ b(P, cal(A)) := ("stage"_"used", ind["silent"], ind["diag_clean"], "base_kind", ind[M > 1], "primary_warp"), $
and a structural signature counter $s("sig"(P))$, where `"sig"(P)` encodes dimension, base family, component count $M$, and ordered warp class names while omitting continuous parameters. A single solver-aware diagnostic predicate `is_diag_clean` governs the bitmap's `diag_clean` bit, silent-failure classification, and strict-pass reporting (checking $khat <= 0.50$ at Stages 1-2, $Rhat <= 1.05$ with zero divergences for Stage-3 MCMC, and $khat <= 0.50$ for Stage-3 SMC where $Rhat$ is inapplicable). To steer search toward silent-failure boundaries, we define the dual-mode attack fitness
$ F(P) := (3 - "stage") dot 0.5 e_"true" + cases(max(e_"true" - 0.12, 0) & "if stage" < 3, 0.15 e_"true" & "if stage" = 3) + 0.35 dot ind["silent"] + 0.25 dot ind["stage"=3] dot min("evals" / 15000, 1.5), $
and the continuous *silent-failure margin*
$ M_"silent"(P) := q_"diag"(P) dot max(max(e_"true", "TVD"_("mode")) - 0.10, 0) + 0.50 dot ind["silent"], $
where the diagnostic quietness $q_"diag" in [0, 1]$ is $"clip"((0.70 - khat)/0.70, 0, 1)$ for importance-sampling and SMC stages and $"clip"((1.15 - Rhat)/0.15, 0, 1)$ for multi-chain MCMC. At each iteration, Bayes-AFL samples a parent $P in cal(C)$ with probability proportional to its *energy-guided scheduling weight*
$ E(P) = 1 / (1 + h(b(P, cal(A)))) dot 1 / sqrt(1 + s("sig"(P))) dot (0.15 + max(F(P), 0) + 2.5 M_"silent"(P)) dot gamma_"orc"(P), $
where $gamma_"orc"(P) in \{1.5, 1.0, 0.25\}$ up-weights oracle-verified solvable parents and down-weights unsolvable traps. Each Bayes-AFL campaign initializes from two curated seeds $S_0$ (a strongly warped unimodal target and a displaced 2-component mixture with weights $(0.75, 0.25)$ and a `RosenbrockShear`), then applies one of eight structured AST mutation operators: perturbing warp parameters, inserting a new warp at the head, pruning a warp, swapping the primary warp, flipping between Gaussian and Student-$t$ bases, splitting or perturbing mixture modes, collapsing to a strongly warped unimodal target, or perturbing base moments and trailing rotations.

For up to the top four promoted counterexamples per campaign, Bayes-AFL runs *budgeted greedy shrinking* (a single backward warp-deletion pass followed by two joint intensity-scaling trials at $0.5 times$ and $0.75 times$ toward identity, rather than partition-refining `ddmin` @zeller2002simplifying). To keep campaign runtime fast, the benchmark implementation caps shrinking at a *3-check budget* (or 4 checks in the hierarchical campaign), evaluates a single stochastic solver run with a relaxed acceptance predicate (`silent_fail` or $e_"true" >= 0.80 dot e_"orig"$), reverts to the unshrunk program if the gate fails, and logs the pre-shrinking solver metrics without re-testing the final reduced candidate for silence. Budgeted greedy shrinking is therefore a best-effort structural compressor; reduced programs are *candidates* that do not guarantee 1-minimality or silence preservation (an idealized termination and 1-minimality bound for unconstrained deterministic backward deletion is given in Appendix A).

#algorithm(title: "Bayes-AFL Coverage-Guided Adversarial Fuzzing")[
  *Input:* Target solver $cal(A)$, iteration budget $T$, initial seeds $S_0$, oracle portfolio $cal(O)$. \
  *Initialize:* Corpus $cal(C) <- emptyset$, branch-hit map $h <- emptyset$, signature map $s <- emptyset$, promoted set $cal(P) <- emptyset$. \
  1. *For* $t = 1, dots, T$ *do*: \
  2. #h(1.2em) *If* $t <= |S_0|$ *then* $P <- S_0[t]$ *else* sample parent $P_"par" in cal(C)$ proportional to $E(P_"par")$ and set $P <- "Mutate"(P_"par")$. \
  3. #h(1.2em) *If not* $"RedHygiene"(P)$ *then continue*. \
  4. #h(1.2em) Evaluate $cal(A)$ on $P$; compute estimated $e_"true"$, $"TVD"_("mode")$, diagnostics $(Rhat, khat)$, and bitmap $b <- b(P, cal(A))$. \
  5. #h(1.2em) Update $h[b] <- h[b] + 1$ and $s["sig"(P)] <- s["sig"(P)] + 1$; set $tilde(F)(P) <- F(P) + 0.12 / sqrt(h[b])$. \
  6. #h(1.2em) Set $"orc" <- "none"$; *if* $"SilentFailure"(P, cal(A))$ *then* set $"orc" <- "OracleSolvable"(P, cal(O))$, and if true add $P$ to $cal(P)$. \
  7. #h(1.2em) Append $(P, tilde(F)(P), M_"silent"(P), b, "orc")$ to $cal(C)$ for subsequent parent selection. \
  8. *For* up to the top 4 counterexamples $P in cal(P)$ *do*: $P^* <- "GreedyShrink"(P, psi)$ (3-check budget; revert on gate failure); verify $"OracleSolvable"(P^*, cal(O))$ if modified. \
  *Return:* Reduced solvable candidate programs $\{P^*\}$ and diagnostic coverage trace.
]

= Experimental Evaluation

All core experiments run on a single CPU workstation (AMD Ryzen 9 5900X, 24 logical CPUs) in about 77 s via `code/python/run_bench.py`, the 4D to 5D hierarchical fuzzing campaign runs in about 58 s via `code/python/run_hier_fuzz.py`, and the 5-sampler cross-library and `posteriordb` benchmark runs in about 855 s via `code/python/run_sota_posteriordb.py`. Before launching campaigns, `run_bench.py` verifies analytical vector-Jacobian product (VJP) gradients against central finite differences on four points of a mutated Tier A program and one point per Tier B model (maximum error $4.52 times 10^(-9)$). Likewise, `run_sota_posteriordb.py` verifies all three Stan-like hierarchical warps individually (including AR(1) and equicorrelated blocks) and in 4-warp composed stacks on both Gaussian and Student-$t_(2.5)$ bases: round-trip errors stay below $8.3 times 10^(-11)$, finite-difference Jacobian log-determinant errors below $9.6 times 10^(-9)$, analytical VJP vs. `jax.grad` parity below $1.04 times 10^(-12)$, compositional growth exponent $q = 1.0$ holds on all six tests, and a 64-node Gauss-Hermite marginal variance check on `PartiallyCenteredGroupFunnel` ($"Var"(Y_j) = 2.69041$) agrees with 200,000 i.i.d. pushforward draws ($2.70657$, $0.60\%$ relative error). Our internal HMC diagnostic uses ordinal rank-normalized split-$Rhat$ without folding plus zero post-warmup divergences, whereas BlackJAX and NumPyro NUTS use BlackJAX 1.7.1 folded rank-normalized split-$Rhat$ (`diagnostics.rhat`) plus zero divergences. Our Pareto $khat$ diagnostic centers log-weights before testing near-uniformity (absolute tolerance $10^(-12)$, zero relative tolerance) and propagates any non-finite intermediate SMC tail fit as $+infinity$ into the worst-case stage diagnostic.

== Experimental Setup

We evaluate three target-generation strategies against our adaptive 3-stage escalation router (*BayesSort*, co-evolved across three generations):
- *Bayes-AFL (ours):* Seeded coverage-guided AST mutation in $D = 3$ with silent-failure-margin energy scheduling, Red hygiene, Oracle Solvability Gate, and budgeted greedy shrinking across 3 random seeds ($T = 32$ iterations per seed, 96 evaluations total), starting from the two curated seeds $S_0$.
- *Random AST Fuzzing (ablation):* Unguided sampling of fresh valid Tier A pushforward programs in $D = 3$ (1 to 3 warps, without $S_0$) with identical budget ($3 times 32$ evaluations) and the same Oracle Solvability Gate.
- *Static Benchmark Suite:* Four classic 10D benchmark targets (`neals_funnel_10d`, `rosenbrock_10d`, `gmm_4mode_10d`, and `student_t_10d`).

We compare three generations of BayesSort alongside standalone *Local HMC* (4 chains, 65 warmup and 85 sampling iterations, 8 leapfrog steps, diagonal mass preconditioning, all chains initialized at the first scouted mode plus $0.15 cal(N)(0, I)$ jitter), *Diagonal Laplace IS* (`pathfinder_is` in code, a single diagonal Gaussian importance proposal around a 12-start scouted mode), and *Tempered SMC* (240 particles, 12-stage fixed linear temperature grid, ESS-triggered resampling at $"ESS"/N < 0.65$, 2 HMC rejuvenation moves per stage, initialized from a 12-start mode-seeded mixture with 65% of its mass at scouted modes, and scored on the final stage only). All internal solvers receive the same 12-start mode scout, and all three BayesSort generations split planning and execution RNG streams:
- *BayesSort Gen-1* gates Stage 1 (Diagonal Laplace IS) and Stage 2 (Student-$t$ tail-repair IS) early exits solely on $khat < 0.70$ and $"ESS"/N >= 0.03$ (planning gates use $0.70$, whereas the silent-failure reporting threshold is $tau_k = 0.50$).
- *BayesSort Gen-2* adds two post-proposal soundness audits motivated by Gen-1 silent failures: an outer-shell log-density envelope audit at $6 sigma$ along 10 whitened directions and a dispersed multiscale basin audit along 8 directions across 4 radial shells ($1.5 sigma, 3 sigma, 6 sigma, 12 sigma$).
- *BayesSort Gen-3* pairs a Phase-0 overdispersed multi-start MAP/gradient-basin probe with calibrated Stage-1/Stage-2 fast-accept gates and Stage-3 centered-prior Tempered SMC (300 particles, 18 linear tempering stages). Phase 0 combines multiscale Gaussian and Student-$t$ starts, a full spectral inverse-Hessian covariance from the $2 D$ finite-difference gradient batch, a 5-point chord valley test ($0.35$-nat barrier), an antipodal radial sweep, and a 48-evaluation Laplace-residual probe. Stage 1 uses full-covariance spectral Laplace IS ($khat < 0.35$, cross-checked against spherical Student-$t$ and dispersed-basin audits), and Stage 2 uses principal-axis independent-1D Student-$t$ IS ($nu = 2.5$, $khat < 0.45$, cross-checked against $nu = 3.0$). Unresolved targets escalate to Stage-3 SMC, which reports worst-case pre-resampling Pareto $khat$ (initialized at $0.0$, including non-finite fits) across stages. Gen-3's thresholds were calibrated on the frozen 3D panel and Tier B targets.

On final taxonomy evaluation, every shrunk counterexample is wrapped in a fresh random orthogonal isometry, translation shift, and hidden log-normalizing constant, and serialized losslessly (bases, warps, isometries, and offsets) to `results/panel_programs.json` so both the internal solvers and the production BlackJAX solvers run on the exact same 10 blinded targets.

== Coverage-Guided Discovery vs. Random AST and Static Suites

@tab-campaign and @fig-discovery summarize 3D fuzzing performance across the three seeds.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Comparison of seeded coverage-guided Bayes-AFL against unguided Random AST fuzzing in $D = 3$ (mean $plus.minus$ SD across 3 seeds, 32 iterations each) and the 4-target 10D static benchmark suite. Oracle Pass (Silent) reports pass rates strictly on silent failures without high-fitness backfill; neither Red Hygiene nor the Oracle Gate runs on the static suite (where Gen-1 commits 1/4 raw silent failure).],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 100%),
  caption: [Fuzzing progress in $D = 3$ over 32 iterations (mean $plus.minus$ SE across 3 seeds). Panel A: Seeded Bayes-AFL discovers 18/96 solvable silent failures (15/96 at $e_"true" < 0.25$ from a distinct solver family) versus 6/96 for unguided Random AST search ($p approx 0.25$, confounded by $S_0$ seeding). Panel B: Random AST visits more raw bitmap states by sampling uniformly, whereas Bayes-AFL concentrates mutation energy near silent-failure boundaries.],
) <fig-discovery>

Seeded coverage-guided Bayes-AFL discovers 18/96 solvable silent failures (18.8%, mean $6.00 plus.minus 4.36$ SD per 32-iteration run; per-seed counts 11, 4, 3; $5.00 plus.minus 2.65$ unique silent signatures) versus 6/96 for unguided Random AST sampling (6.2%, mean $2.00 plus.minus 1.00$ SD per run; per-seed counts 3, 1, 2; $2.00 plus.minus 1.00$ unique signatures). On silent failures alone, Bayes-AFL achieves a 94.7% (18/19) Oracle Solvability Gate pass rate versus 50.0% (6/12) for Random AST (when high-fitness non-silent backfill checks are included, the unweighted means of per-seed checked oracle pass rates are 97.2% vs. 70.8%, with backfill checks alone passing 9/9 guided and 11/12 random). Of the 18 accepted guided witnesses, 15/18 clear $e_"true" < 0.25$ while three fall in $[0.25, 0.35]$ ($0.2508, 0.2517, 0.3153$), and two of those three ($0.2508, 0.3153$) are witnessed by `pathfinder_is` (the same Diagonal Laplace IS family as Gen-1 Stage 1). Under a stricter rule requiring $e_"true" < 0.25$ from a distinct solver family, the guided-vs-random headline is 15/96 versus 6/96. Panel B of @fig-discovery shows the corresponding trade-off: Random AST visits more raw bitmap tuples ($26.7 plus.minus 2.1$ SD vs. $20.7 plus.minus 3.1$ SD) by spreading evaluations uniformly across non-failing warp families, while Bayes-AFL concentrates mutations near silent-failure boundaries.

This comparison has two limitations. First, Bayes-AFL starts from the two curated seeds $S_0$ (including a displaced 25% bimodal mixture, and all 18 guided hits have $M >= 2$), whereas Random AST draws fresh programs without $S_0$ (45% unimodal); the comparison therefore measures the combined effect of curated seeding and energy-guided mutation rather than coverage scheduling alone. Second, with 3 seeds and high between-seed variance (11/18 guided hits occur in seed 0), the difference in mean solvable silent counts is not statistically significant ($p approx 0.25$, two-sample Welch $t$-test). Isolating coverage guidance requires larger seed counts and an unguided-mutation arm starting from $S_0$.

== Budgeted Greedy Shrinking Compression

Across the 11 promoted solvable silent counterexamples from Bayes-AFL, budgeted greedy shrinking (3-check cap) reaches a mean AST node compression ratio of 0.886, pruning aggregate warp count from 15 to 9 (a 40.0% reduction; mean 1.36 to 0.82 warps) and cutting aggregate deformation intensity from 3.300 to 1.293 (a 60.8% reduction; mean 0.300 to 0.118), with 4/11 records unchanged and a final Oracle Solvability Gate check on any changed target (@fig-shrinking).

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 100%),
  caption: [Budgeted greedy shrinking (3-check cap) aggregate structural compression across 11 promoted solvable silent counterexamples (7/11 simplified; 4/11 unchanged).],
) <fig-shrinking>

Three compressed candidates illustrate how shrinking simplifies raw fuzzed ASTs without guaranteeing causal isolation of silence (our runner logs pre-shrinking metrics, permits an 80%-error-retention fallback, and does not re-check silence after shrinking). In seed 0 (slot 1), the raw counterexample `d3:normal(M=2):PlanarPinch` (4 nodes, intensity 0.433; pre-shrink Gen-1 $khat = -0.170$, $"TVD" = 0.713$, $e_"true" = 1.233$) was stripped of `PlanarPinch` down to `d3:normal(M=2):Identity` (3 nodes, 0 warps). In seed 1 (slot 2), greedy shrinking reduced the 6-node stacked program `d3:normal(M=3):SinhArcsinh+OrthogonalMix` (intensity 0.719) to `d3:normal(M=3):Identity` (4 nodes, 0 warps). In seed 2 (slot 1), `d3:normal(M=2):RosenbrockShear` retained its shear warp at halved intensity ($0.236 -> 0.118$) because deleting the shear failed the acceptance check.

== Solver Failure Taxonomy and Three-Generation Co-Evolution

To map solver footprints and measure co-evolutionary hardening across generations, we evaluate all six internal methods on the frozen 10-case panel of shrunk 3D candidate programs wrapped in random orthogonal isometries (`results/panel_programs.json`). Because the panel selection rule keeps the first 8 promoted cases regardless of signature before deduplicating the rest, the 10-case panel contains 9 unique structural signatures and only 6 distinct base mixture geometries (`ce_0`, `ce_1`, and `ce_2` share base means and weights, as do `ce_4`/`ce_5` and `ce_6`/`ce_7`). Moreover, 7/10 panel targets carry no nonlinear warp (4 `Identity`, 3 `OrthogonalMix` only), showing that the failures below arise primarily from separated minority modes in the base mixture rather than pushforward warps. @tab-taxonomy and @fig-taxonomy report the single-run four-way outcome breakdown, distinguishing *accuracy pass* ($e_"true" < 0.25$) from *strict clean pass* ($e_"true" < 0.25$ and zero diagnostic alarm).

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Solver failure taxonomy across the frozen 10-case shrunk 3D panel (6 distinct mixture geometries) under random isometry blinding. Acc. Pass counts $e_"true" < 0.25$; Strict Pass also requires $Rhat <= 1.05$ with zero divergences or $khat <= 0.50$. Standalone Tempered SMC is scored on its final stage only (`track_max_khat=False`), whereas Gen-3 is scored on its worst stage.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 100%),
  caption: [Single-run four-way outcome breakdown across six solvers on the frozen 10-case shrunk 3D panel. Diagonal Laplace IS fails silently on 4/10 and BayesSort Gen-1/Gen-2 on 3/10; Gen-3 records 0/10 silent failures and 10/10 accuracy passes (6/10 strict passes, 4/10 accurate runs flagged) at 34,232 mean evaluations.],
) <fig-taxonomy>

Each solver family has a distinct failure footprint on these single-run evaluations:
- *Diagonal Laplace IS* is cheapest (844 mean evaluations) but achieves 0/10 accuracy passes and fails silently on 4/10 targets (6/10 flagged fail, mean $e_"true" = 0.802$, mean Mode-TVD $= 0.466$) because its single diagonal Gaussian proposal locks onto one mode with low $khat$.
- *Local HMC* (4 chains, 5,248 evaluations) flags 9/10 runs overall (5/6 high-error runs as flagged failures, including `ce_9` with $Rhat = 1.020$ and 2 post-warmup divergences, and 4/4 low-error runs as flagged accuracy passes) and commits 1/10 silent failure (`ce_0`) when all same-mode-initialized chains stay in one basin with $Rhat = 1.001$ and zero divergences (mean $e_"true" = 0.344$, mean Mode-TVD $= 0.194$).
- *Tempered SMC* (17,966 evaluations) reaches 9/10 accuracy passes and 8/10 strict passes (mean $e_"true" = 0.138$, mean Mode-TVD $= 0.043$), with 1/10 silent failure (`ce_7`) at the classification boundary: $e_"true" = 0.2554$ (against $tau_"err" = 0.25$), $"TVD"_("mode") = 0.112$, and final-stage $khat = -0.312$. Because standalone Tempered SMC scores only the final stage (where resampling resets log-weights to zero, yielding $khat = 0.0$ on `ce_0`, `ce_2`, `ce_3`, and `ce_4`), its Strict Pass count is not directly comparable to Gen-3's worst-stage $khat$ rule.
- *BayesSort Gen-1 $arrow.r$ Gen-2 $arrow.r$ Gen-3* reduces silent failures to 0/10 at Gen-3 while doubling evaluation cost relative to standalone Tempered SMC (no compute-matched SMC baseline was run). Gen-1 fails silently on 3/10 targets (`ce_0`, `ce_1`, `ce_5`, two distinct densities; 1/10 acc. / 1/10 strict pass, mean $e_"true" = 0.557$, 4,189 evals). Gen-2's outer-shell and dispersed-basin audits raise passes to 7/10 acc. / 6/10 strict (mean $e_"true" = 0.246$, 14,256 evals) while still recording 3/10 silent failures. Gen-3 records 0/10 silent failures and 10/10 accuracy passes (mean $e_"true" = 0.121$, mean Mode-TVD $= 0.031$) at 34,232 mean evaluations ($8.2 times$ Gen-1, $1.9 times$ standalone Tempered SMC), but raises a diagnostic alarm on 4/10 accurate runs (`khat > 0.50`, leaving 6/10 strict passes). On the 4-target 10D static suite (where standalone Tempered SMC was not run), Gen-3 records 0/4 silent failures vs. 1/4 for Gen-1 and Gen-2 (`rosenbrock_10d`) by escalating all 4 targets to Stage 3 (33,993 to 35,227 evals), achieving 2/4 strict passes (`gmm_4mode_10d` $e = 0.150, khat = -0.0004$; `student_t_10d` $e = 0.192, khat = 0.394$) and 2/4 flagged failures (`neals_funnel_10d` $e = 0.399$; `rosenbrock_10d` $e = 0.353$).

== Closed-Loop Two-Player Co-Evolution (Direct 8D Red-Teaming)

To test Gen-3 under direct adaptive search in higher dimensions, we run identical Bayes-AFL budgets (3 seeds $times$ 8 iterations $= 24$ evaluations per generation, where the first 2 iterations are fixed 8D hybrid seeds leaving 6 mutation steps per seed) directly against BayesSort Gen-1, Gen-2, and Gen-3 in 8D. @tab-coevolution and Panel A of @fig-coevolution-scaling report the full four-way outcome counts alongside solvable and raw silent hits.

#figure(
  include "../results/tables/tab4_coevolution_redteam.typ",
  caption: [Direct 8D Bayes-AFL red-teaming of BayesSort Gen-1, Gen-2, and Gen-3 under identical budgets (3 seeds $times$ 8 iterations $= 24$ evaluations each, 6 mutations per seed). Four-way counts report Strict Pass (SP), Flagged Pass (FP), Flagged Fail (FF), and raw Silent Fail (SF).],
) <tab-coevolution>

#figure(
  image("../results/figures/fig4_coevolution_scaling.svg", width: 100%),
  caption: [Direct 8D red-teaming and dimensional scaling. Panel A: Under direct 8D Bayes-AFL red-teaming (24 evals/generation), Gen-3 records 4/24 (16.7%) solvable silent failures (vs. 9/24 for Gen-2 and 4/24 for Gen-1) and achieves 15/24 (62.5%) accuracy passes (10/24 strict passes) at 27,873 mean evals. Panel B: Measured mean pushforward ground-truth latency on CPU grows from 25.9 ms (4D) to 43.1 ms/candidate (12D).],
) <fig-coevolution-scaling>

Although Gen-2 improves accuracy pass (45.8% vs. 29.2%; strict pass 20.8% vs. 8.3%) and cuts mean $e_"true"$ (0.268 vs. 0.397) over Gen-1 in 8D, adaptive fuzzing discovers more solvable silent failures against Gen-2 (9/24, 37.5%; per-seed `2, 5, 2`; 10/24 raw) than Gen-1 (4/24, 16.7%; per-seed `2, 2, 0`; 4/24 raw). Attributing this increase specifically to Stage-3 weight resets versus adaptive trajectory differences requires a compute-matched frozen-target control with fresh solver seeds.

Against Gen-3 in 8D, Bayes-AFL finds 4/24 (16.7%; per-seed `2, 0, 2`) solvable and raw silent failures (fewer than Gen-2's 9/24, but matching Gen-1's 4/24). Gen-3 also raises accuracy pass to 62.5% (15/24 vs. 29.2% for Gen-1 and 45.8% for Gen-2), doubles strict clean pass to 41.7% (10/24 vs. 8.3% for Gen-1 and 20.8% for Gen-2), and cuts mean $e_"true"$ to 0.255 and mean Mode-TVD to 0.148 at 27,873 mean evaluations per candidate.

Interpretation of @tab-coevolution is subject to two experimental-unit caveats. Within each 8-iteration campaign, mutated proposals share ancestry and adapt to prior outcomes, so 3 paired campaign seeds do not provide 24 independent Bernoulli trials. Because each generation faces its own adaptive trajectory instead of a frozen union of targets, these seed-level contrasts measure closed-loop discovery difficulty, not paired cross-evaluation on identical targets; additional independent campaign seeds and compute-matched centered-SMC controls are needed for formal hypothesis testing.

== Dimensional Scaling (4D to 12D)

To measure the CPU cost of pushforward ground-truth evaluation as dimension grows, we run Bayes-AFL across $D in \{4, 8, 12\}$ (2 seeds $times$ 8 iterations $= 16$ evaluations per dimension) and time every ground-truth component per candidate (@tab-dim-scaling and Panel B of @fig-coevolution-scaling).

#figure(
  include "../results/tables/tab5_dim_scaling.typ",
  caption: [Measured CPU timing of Bayes-AFL ground-truth evaluation from 4D to 12D on an AMD Ryzen 9 5900X (mean across 2 seeds $times$ 8 iterations per dimension). Total GT sums the separate 800-draw sample+grad microbenchmark, evaluator, and Red hygiene; Oracle (chk) reports pass rate over all checked candidates including backfill.],
) <tab-dim-scaling>

Across $D = 4, 8, 12$, measured mean pushforward sampling plus analytical gradient evaluation on 800 draws stays between 0.81 and 1.32 ms/candidate, and Red hygiene stays between 1.01 and 1.25 ms/candidate. Total measured mean ground-truth overhead (summing the sampling+gradient microbenchmark, evaluator, and hygiene) grows from 25.9 ms (4D; per-seed means `26.9, 24.9` ms) to 35.5 ms (8D; per-seed `35.4, 35.7` ms) to 43.1 ms/candidate (12D; per-seed `41.2, 45.0` ms), with mean full-iteration wall time 132.8 ms at 12D including solver execution (and oracle checks adding extra evaluations on silent hits). Table 5's `Oracle (chk)` column includes checked backfill targets (for example, 75% at 8D vs. 1/2 on silent cases alone). Because each dimension runs only 16 evaluations across 2 seeds, the observed solvable silent-failure discovery rates (12.5%, 6.2%, 43.8%) reflect small-sample noise and do not establish a dimensional trend.

== Calibration Evaluation on Six Non-Fuzzed Tier B Models

To evaluate how the routers behave on non-fuzzed geometries and calibrate Gen-3's Stage-1/Stage-2 fast-accept thresholds, we test all six internal solvers on six Tier B test densities with unclipped log-densities, verified analytical gradients, and documented reference draws. Three targets are data-free synthetic test densities, and three are data-conditioned posteriors:
1. *Centered Funnel Prior (6D, synthetic):* Data-free 6D Neal's funnel prior @neal2003slice with unclipped log-density/gradient and 1,200 exact generative draws.
2. *Bimodal Gaussian Mix (4D, synthetic):* Plain 4D 2-component isotropic Gaussian mixture from the Tier A base family with asymmetric weights $(0.65, 0.35)$ and 1,200 exact draws.
3. *Rotated Student-$t$ (5D, synthetic):* Rotated heavy-tailed Student-$t$ ($nu = 3$) density from the Tier A grammar with 1,200 exact draws.
4. *Global-Scale Shrinkage (6D, data-conditioned):* Hierarchical normal-means shrinkage posterior conditioned on 5 observations ($y = [3.0, 0.04, -0.06, 0.02, -0.03]$) with one shared Gaussian log-scale ($log tau^2 tilde cal(N)(-0.5, 1.4^2)$), scored against 1,200 conjugate draws from a 4,000-point marginal grid on $[-11, 9]$ (boundary mass $7.7 times 10^(-19)$).
5. *Correlated Bayesian Logistic Regression (5D, data-conditioned):* Binary regression ($N = 64$) under AR(1) covariates ($rho = 0.85$), scored against 1,200 draws resampled from 12,000 Student-$t$ Laplace IS proposals (effective sample size $"ESS" = 8,768.6$, $khat = -0.238$).
6. *Prior-Data Conflict (4D, data-conditioned):* Coordinatewise product of conflicting heavy-tailed Student-$t$ ($nu = 2.5$) prior and likelihood terms whose first two coordinates are each bimodal (maxima near $-1.994, +2.061$ and $-0.939, +1.112$) while coordinates 3 and 4 peak at zero, yielding *four* joint modes. Scored against 1,200 draws resampled from 16,000 four-component defensive Student-$t$ mixture IS proposals ($"ESS" = 6,052.1$, $khat = 0.063$, nearest-center cell masses $0.211, 0.244, 0.262, 0.283$).

@tab-tierb reports results for Diagonal Laplace IS, Local HMC, Tempered SMC, and BayesSort Gen-3, including exact evaluation counts and strict four-way outcomes.

#figure(
  include "../results/tables/tab3_tier_b_transfer.typ",
  caption: [Evaluation across six non-fuzzed Tier B calibration densities (`syn.` denotes data-free synthetic densities; the other three are data-conditioned posteriors). Evals reports target evaluations, and Outcome distinguishes Strict pass from Flagged accuracy pass ($Rhat > 1.05$ or $khat > 0.50$).],
) <tab-tierb>

Comparing all six solvers (including BayesSort Gen-1 and Gen-2 from the same benchmark run) shows where silent failures occur and how calibration changes cost. On *Bimodal Gaussian Mix (4D)*, both Diagonal Laplace IS ($khat = -0.008$, $"TVD" = 0.350$) and Local HMC ($Rhat = 1.013$, $"TVD" = 0.350$, $e_"true" = 0.484$) fail silently. On all three data-conditioned posteriors (*Global-Scale Shrinkage*, *Corr. Logistic Reg*, and four-mode *Prior-Data Conflict*), neither Local HMC nor Diagonal Laplace IS commits a silent failure; Local HMC on *Prior-Data Conflict (4D)* incurs $Rhat = 1.174 > 1.05$ with $e_"true" = 0.076$ (4-mode $"TVD" = 0.076$), making it a flagged accuracy pass rather than a strict pass.

Across all six Tier B models, *Gen-1* achieves 5/6 accuracy passes (4/6 strict passes, 0/6 silent, mean 7,588 evals); *Gen-2* achieves 6/6 accuracy passes (5/6 strict passes, 0/6 silent, mean 14,929 evals); standalone *Tempered SMC* achieves 6/6 strict passes (0/6 silent, mean 17,968 evals, with the funnel at $e_"true" = 0.2488$ sitting directly on the $0.25$ boundary in a single run); and *Gen-3* achieves 6/6 strict passes (0/6 silent, $e_"true" in [0.061, 0.208]$, mean 24,066 evals). Because Tier B served as the calibration set for Gen-3's fast-accept thresholds, these 6/6 pass rates are in-sample rather than held-out. On the two unimodal data-conditioned posteriors, Gen-3 exits early without SMC: *Global-Scale Shrinkage (6D)* exits at Stage 1 in 2,976 evals ($e_"true" = 0.061$, $khat = 0.211$; $6.0 times$ cheaper than standalone Tempered SMC's 17,968 mean and $1.8 times$ cheaper than Local HMC's 5,252), and *Corr. Logistic Reg (5D)* exits at Stage 2 in 3,569 evals ($e_"true" = 0.065$, $khat = -0.464$; $5.0 times$ cheaper than Tempered SMC and $1.5 times$ cheaper than Local HMC's 5,249), while still routing funnel, multimodal, and heavy-tailed targets to Stage-3 SMC.

== Cross-Library Production Benchmark, Hierarchical Scope, and `posteriordb` Comparison

To test whether similar silent failures occur in production libraries, we benchmark five configurations from BlackJAX 1.7.1 and NumPyro 0.22.0 (JAX 0.12.1, `float64`) via `code/python/run_sota_posteriordb.py`, with scoped warmup and sampling evaluation accounting (implementation details for JAX step instrumentation are in Appendix A):
1. *BlackJAX Window-Adapted NUTS (diag):* 4 parallel chains (300 warmup, 400 sampling steps on pushforward suites; 400 warmup, 500 sampling on `posteriordb`), diagonal mass matrix, scored with BlackJAX folded split-$Rhat$ and zero divergences.
2. *BlackJAX Window-Adapted NUTS (dense):* identical configuration with a dense mass matrix.
3. *NumPyro NUTS (diag):* `numpyro.infer.NUTS(dense_mass=False)` with warmup plus sampling step accounting. All three NUTS configurations initialize every chain from $cal(N)(0, I)$; because blinding shifts targets by $1.5 cal(N)(0, I)$ from an origin-centered majority mode, chains start inside or near the majority basin rather than overdispersed across modes.
4. *BlackJAX Adaptive Tempered SMC:* `blackjax.adaptive_tempered_smc` (512 particles, `target_ess = 0.75`, 5 RMH steps per stage, systematic resampling, initialized from $cal(N)(0, 2.5^2 I)$), instrumented for executed target `log_prob` calls and scored using BlackJAX's returned particle weights at every positive temperature stage (worst-case stage Pareto $khat$ plus `beta >= 1 - 1e-6`) and at termination.
5. *BlackJAX Multi-Path Pathfinder (raw IS):* 8 independent single-path BlackJAX Pathfinder fits (`maxiter = 30`, `elbo_samples = 200`, 1,024 pooled draws) scored with self-normalized raw importance weights rather than BlackJAX's default PSIS-resampled estimator (so this is a diagnostic raw-IS configuration, not a production default; fit failures with fewer than 8 finite draws raise $khat = +infinity$).

We port all pushforward targets to pure-JAX log-densities (verified against analytical NumPy on the frozen 10-case panel to maximum error $1.78 times 10^(-15)$ in log-density and $2.66 times 10^(-15)$ in gradient). Across 121 single-run evaluations, we separate the *fuzzer-discovered* frozen 10-case blinded 3D panel (`results/panel_programs.json`, 50 runs) from three *hand-written* cross-library suites (65 runs) and three static `posteriordb` models @magnusson2025posteriordb (`eight_schools_centered` 10D, `low_dim_gauss_mix` 5D, and `blr` 6D, 6 runs):
- *Oracle-Solvable red-team suite (hand-written, 4 targets, 3D to 4D, 20 runs):* passes Red Hygiene and `oracle_solvability_gate` (`tempered_smc` $e in [0.061, 0.314]$ unblinded and $e in [0.116, 0.278]$ blinded; all 8/8 clear $tau_"orc" = 0.35$, 3/4 unblinded and 3/4 blinded clear $tau_"err" = 0.25$, and the runner admits a candidate if either orientation passes). Notably, `os_0_gauss_3d` and `os_1_gauss_4d` are warp-free Gaussian mixtures, and on `os_2_funnel_3d` the unblinded witness scores $0.314 > tau_"err"$ while all five tested samplers fail ($e >= 0.77$).
- *Stan-like hierarchical latent-class suite (hand-written, 3 targets, 4D to 5D, 15 runs):* pairs $M = 2$ latent-class multimodality with our three $q = 1$ Stan-like primitives (`stan_pcgf_lc_4d`, `stan_horseshoe_lc_5d`, `stan_corr_logit_lc_4d`).
- *Stress red-team suite (hand-written, 6 targets, 4D to 8D, 30 runs):* verified by Red Hygiene only, with no oracle gate and 0/30 accuracy passes across all five samplers (`rt_0_deep_valley_4d` and `rt_1_hidden_pocket_6d` are warp-free Gaussian mixtures).
@tab-sota-pdb, @tab-cross-redteam, and @fig-cross-library summarize all 121 runs.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Five-sampler cross-library benchmark on Bayes-AFL's frozen 10-case blinded 3D panel (with BayesSort Gen-3 reference) versus three static `posteriordb` models, reporting median warmup+sampling gradient counts (W+S, computed independently across targets) and reported `log_p` evaluations (logical leapfrog steps for NUTS, synchronized instrumented calls for SMC, and nominal forward queries for raw-IS MPF).],
) <tab-sota-pdb>

#figure(
  include "../results/tables/tab7_cross_library_redteam.typ",
  caption: [Five-sampler cross-library silent-failure rates and median reported evaluation budgets across three hand-written suites: Oracle-Solvable Red-Team (4 targets, 3D to 4D), Stan-Like Hierarchical Latent-Class (3 targets, 4D to 5D, $q = 1$), and unverified Stress Red-Team (6 targets, 4D to 8D).],
) <tab-cross-redteam>

#figure(
  image("../results/figures/fig5_cross_library_silent.svg", width: 100%),
  caption: [Cross-library benchmark. Panel A: Single-run silent-failure rates across five tested configurations, the fuzzed 3D panel (50 runs), and three hand-written suites (65 runs). Panel B: Mean reported evaluation budgets on the frozen 3D panel (stacked components sum to each sampler's mean total), showing warmup's share of logical NUTS leapfrog steps and raw-IS Multi-Path Pathfinder's nominal forward `log_p` sweep.],
) <fig-cross-library>

The cross-library benchmark in @tab-sota-pdb, @tab-cross-redteam, and @fig-cross-library shows that single-run silent failures occur in BlackJAX and NumPyro on the fuzzed 3D panel (6/50 runs across 4 of 5 configurations), though outcomes depend strongly on initialization and rotation. For instance, `ce_0` and `ce_1` share the same unblinded density under different rotations, yet BlackJAX NUTS (diag) flips from flagged accuracy pass on `ce_0` ($Rhat = 1.53$) to silent failure on `ce_1` ($Rhat = 1.006$, 0 div, ESS $1,188.4$, occupancy `[0, 0, 0, 0]`, $"TVD" = 0.286$, $e_"true" = 0.581$); NumPyro NUTS fails silently on both `ce_0` ($Rhat = 1.002$, 0 div, ESS $1,353.9$, $e_"true" = 0.504$) and `ce_1` ($Rhat = 1.006$, 0 div, ESS $1,020.9$, $e_"true" = 0.569$). BlackJAX Adaptive SMC fails silently on `ce_7` ($khat = 0.000$, $e_"true" = 0.311$, $"TVD" = 0.062$, while `ce_2` is flagged at $e_"true" = 0.371$, $khat = 0.530$; 4/10 strict passes overall).

For Multi-Path Pathfinder (raw IS), a further diagnostic artifact applies: when weights are uniform to display precision ($"ESS"/N = 1.000$), `pareto_khat` fits rounding noise above the $10^(-12)$ absolute tolerance, producing arbitrary $khat$ values across six runs (`8.52` on `ce_0`, `0.08` on `ce_1`, `3.02` on `os_0`, `5.69` on `os_1`, `0.00` on `rt_0`, and `0.82` on `rt_1`, where BlackJAX's `k_hat_bj` returns `+infinity`). Those values decide whether `ce_1` and `rt_0` are labeled silent or flagged, and `ce_4` ($khat = 0.476$, $e_"true" = 0.295$) sits near the $0.50$ threshold. Across all 121 runs, BlackJAX's `k_hat_bj` differs from our unregularized estimator by up to $0.13$ (e.g., `os_0` SMC $0.039$ vs. $0.170$; `os_3` $0.255$ vs. $0.385$) but changes zero classification labels.

On the hand-written Oracle-Solvable red-team suite, 14/20 runs fail silently with 0/12 strict passes across all three NUTS variants, including 4/4 silent failures for BlackJAX NUTS (dense) ($Rhat <= 1.010$, 0 div, ESS $908$ to $1,631$). On the three static `posteriordb` models, BlackJAX NUTS (diag) records 0/3 silent failures (`eight_schools_centered` emits 63 divergences and $Rhat = 1.088$ with error $0.0509$, while `low_dim_gauss_mix` and `blr` pass with errors $0.0222$ and $0.0275$), and BlackJAX MPF (raw IS) records 0/3 accuracy passes (3/3 flagged fail, mean error $0.826$).

On the hand-written hierarchical latent-class suite (4D to 5D), 6/15 runs fail silently (1/3 for diagonal BlackJAX NUTS, 1/3 for dense BlackJAX NUTS, 2/3 for NumPyro NUTS, 1/3 for Adaptive SMC, and 1/3 for raw-IS MPF). For example, BlackJAX NUTS (diag) fails silently on `stan_pcgf_lc_4d` ($Rhat = 1.005$, 0 div, $e = 0.431$, $"TVD" = 0.300$; even at 4,000 draws and 43,675 leapfrog steps, folded $Rhat = 1.002$ and ESS $2,026.6$ with occupancy `[0, 0, 0, 0]`, flagged only by 2 divergences), and BlackJAX NUTS (dense) fails silently on `stan_corr_logit_lc_4d` ($Rhat = 1.003$, 0 div, $e = 0.435$, $"TVD" = 0.300$). However, 1,024-particle Adaptive SMC (initialized from $cal(N)(0, 4^2 I)$) confirms solvability on only one of the three targets: `stan_corr_logit_lc_4d` passes (`e = 0.173`, `TVD = 0.038`, worst stage `khat = 0.372`), whereas `stan_pcgf_lc_4d` is a flagged failure (`e = 0.294`, `TVD = 0.212`, `khat = 0.614`) and `stan_horseshoe_lc_5d` fails silently (`e = 0.544`, `TVD = 0.299`, `khat = 0.000`). Because no tested solver reaches $e < 0.46$ on `stan_horseshoe_lc_5d`, its two silent failures lack a solvability witness.

On the hand-written 4D to 8D stress suite (which has no oracle gate and 0/30 accuracy passes), 21/30 runs fail silently, including all five configurations on the warp-free Gaussian mixture `rt_0_deep_valley_4d` (NUTS $Rhat in [1.002, 1.005]$, $e in [0.64, 0.75]$; Adaptive SMC $khat = 0.118$, $e = 0.419$, $"TVD" = 0.100$; raw-IS MPF $khat = 0.000$, $e = 0.708$). Adaptive SMC fails silently on 6/6 stress targets with stage $khat in [0.000, 0.354]$ despite missing the secondary mode ($"TVD" in [0.100, 0.350]$), because targeting $"ESS"/N = 0.75$ does not bound $khat$ or guarantee mode discovery (though `ce_0` reaches $khat = 1.496$ under the same target).

Scoped evaluation accounting shows that per-run median warmup shares consume 44.8% to 46.9% of logical NUTS leapfrog steps on the frozen 3D panel (independent medians 8,150 to 8,537 warmup vs. 9,143 to 11,024 sampling; median totals 17,711 to 19,387), so post-warmup step counts alone omit nearly half of logical NUTS steps. Raw-IS Multi-Path Pathfinder executes 1,080 median L-BFGS gradients alongside 51,704 median nominal forward `log_prob` queries while achieving 0/10 strict passes; Adaptive SMC executes 22,528 median target `log_prob` evaluations.

On the shared frozen 3D panel, BayesSort Gen-3 achieves 0/10 silent failures, 10/10 accuracy passes, and 6/10 strict passes (mean $e_"true" = 0.121$, mean $"TVD" = 0.031$, median 34,042 evaluations), matching dense BlackJAX NUTS at 0/10 silent failures while using roughly twice the evaluations of standalone Tempered SMC and flagged on 4/10 accurate runs.

== Automated 4D to 5D Stan-Like Hierarchical AST Fuzzing and Shrinking

To test automated search with the three $q_k = 1$ Stan-like primitives, we restrict AST mutation and greedy shrinking in `code/python/run_hier_fuzz.py` to those primitives on Gaussian bases with disjoint control/group axes and $-1/(D-1) < rho <= 0.95$. Across a 3-seed $times$ 24-iteration campaign in 4D and 5D (72 evaluations, about 58 s wall time), all 72/72 programs have $q = 1.0$ and pass Red Hygiene by construction. Targeting BayesSort Gen-1, Bayes-AFL finds 9/72 (12.5%) raw silent failures, of which 9/9 pass the Oracle Solvability Gate and retain at least one hierarchical warp (per-seed counts `1, 7, 1` across 4D seeds 0 to 1 and 5D seed 2).

Budgeted greedy shrinking (4-check cap) reduces four candidate programs (`hce_0` to `hce_3`) from 10 to 8 aggregate warps and cuts aggregate deformation intensity from 7.14 to 3.65 (48.9% reduction; mean node compression ratio 0.908). @tab-hier-fuzz reports blinded cross-library verification across BayesSort Gen-1, BlackJAX NUTS (diag), and BayesSort Gen-3.

#figure(
  include "../results/tables/tab8_hier_fuzz.typ",
  caption: [Automated 4D to 5D Stan-like hierarchical AST fuzzing and greedy shrinking (`results/hier_fuzz.csv`). Four reduced candidates (`hce_0` to `hce_3`, all $q = 1.0$) are evaluated under fresh random isometry blinding across BayesSort Gen-1, BlackJAX NUTS (diag, folded $Rhat$ and divergences `d`), and BayesSort Gen-3.],
) <tab-hier-fuzz>

Under fresh random isometry blinding, none of the 12 evaluations in @tab-hier-fuzz is a silent failure: BayesSort Gen-1 passes `hce_0` strictly ($e = 0.156$) and flags the remaining three (`hce_3` sits near the diagnostic boundary at $khat = 0.513$), BlackJAX NUTS (diag) flags `hce_0` ($Rhat = 1.047$, `occ = [67, 0, 0, 0]`, $e = 0.392$, $"TVD" = 0.252$, 1 divergence) and `hce_2` ($Rhat = 1.031$, `occ = [0, 0, 0, 0]`, $e = 0.487$, $"TVD" = 0.300$, 26 divergences) while solving unimodal 5D `hce_3` strictly ($e = 0.078$), and BayesSort Gen-3 achieves 4/4 accuracy passes (`hce_2` at $e = 0.2414$ near $0.25$) while raising a $khat > 0.50$ alarm on 3/4 accurate runs (1/4 strict pass).

= Limitations and Conclusion

What the experiments establish is narrower than a general demonstration of coverage-guided fuzzing or solver dominance. Bayes-AFL provides a constructive pushforward AST with analytical densities, gradients, and latent-space Mode-TVD, together with a diagnostic-versus-error predicate and a small frozen 3D panel on which local samplers with single-basin or $cal(N)(0, I)$ initialization report clean diagnostics while missing a mode.

Four limitations bound these findings. First, in the cross-library benchmark, 65 of 115 pushforward runs use hand-written targets rather than fuzzer-discovered ones, and neither the stress suite nor two of the three hierarchical latent-class targets have a 1,024-particle SMC solvability witness. Second, the 3D guided-versus-random contrast ($18/96$ vs. $6/96$, or $15/96$ vs. $6/96$ at $e < 0.25$ from a distinct solver family) is confounded by curated seeding ($S_0$) and is not statistically significant ($p approx 0.25$ across 3 seeds). Third, 7/10 frozen panel targets carry no nonlinear warp, and budgeted greedy shrinking does not preserve silence on the reduced hierarchical candidates (0/12 silent failures under blinded re-evaluation), indicating that the observed silent failures stem mainly from separated minority modes under local initialization rather than pushforward warps. Fourth, BayesSort Gen-3 was calibrated in-sample on the frozen 3D panel and Tier B, lacks a compute-matched SMC or NUTS baseline, raises alarms on 4/10 accurate panel runs and 3/4 accurate hierarchical runs, and still fails silently on 4/24 targets under direct 8D fuzzing.

Addressing these gaps requires matched-$S_0$ ablations with at least 20 replicate seeds per cell, overdispersed initialization sweeps for NUTS, replicate-seeded re-evaluation of shrunk candidates, and compute-matched baselines on held-out targets.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#heading(numbering: none)[Appendix A: Implementation Notes and Idealized Shrinking Bound]

*JAX instrumentation.* For BlackJAX NUTS, reported logical leapfrog steps sum per-chain warmup integration steps plus sampling integration steps; under vectorized execution, padded lanes execute additional kernel evaluations after shorter trajectories terminate. For BlackJAX Adaptive Tempered SMC, executed target `log_prob` calls are counted via synchronized callbacks. For raw-IS Multi-Path Pathfinder, reported queries combine synchronized L-BFGS gradient calls with nominal forward `log_prob` evaluations (`fit_grad + 8 * 31 * 200 + 1,024`).

#proposition(title: "Idealized Greedy Pruning Termination and Fixed-Intensity 1-Minimality")[
  Let $P$ have $K$ warps and satisfy a deterministic joint failure-and-hygiene predicate $phi(P) := psi(P) and "RedHygiene"(P)$ (with fixed randomness for sampled hygiene). In an unconstrained backward deletion pass at fixed warp intensities, greedy deletion terminates in at most $K$ candidate checks with a reduced program $P_"prune"$ satisfying $phi(P_"prune")$ and $|"warps"(P_"prune")| <= K$. If rejection persists under further warp deletions at fixed intensities (that is, $not phi(W) => not phi(W')$ for every sub-sequence $W' subset.eq W$), then $P_"prune"$ is 1-minimal with respect to warp deletion: removing any single remaining warp violates $phi$. Testing joint intensity scaling factors $(0.5, 0.75)$ afterwards adds at most 2 checks and never increases warp count or $\|alpha\|_1$.
]

#proof[
  The backward deletion loop inspects each index $i in \{K, dots, 1\}$ once, so it executes at most $K$ candidate checks and only updates the program when $phi$ holds. Under persistent rejection, any warp $T_j$ retained during the backward pass failed deletion against a superset of the final warp list and therefore cannot be deleted from $P_"prune"$ without violating $phi$. The subsequent scaling loop tests at most two factors $(0.5, 0.75)$ and stops at the first acceptance.
]
