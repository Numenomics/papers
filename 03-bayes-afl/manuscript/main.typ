#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Fuzzing Bayesian Samplers with Invertible Pushforward ASTs",
  subtitle: "When four chains miss the same component",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Technical Note",
  abstract: [
    Four BlackJAX NUTS chains agreed ($Rhat = 1.006$) while missing a Gaussian component with 28.6% of the probability mass. Bayes-AFL makes such misses measurable by generating targets with known mixture weights and direct reference samplers. Across five BlackJAX and NumPyro configurations, 6/50 runs on the frozen 3D panel failed silently. Seven of the ten targets needed no nonlinear transformation. We counted 18/96 silent failures that passed a reference check in the seeded search and 6/96 in random search. With three seeds and different starting distributions ($p approx 0.25$), we cannot isolate the effect of coverage feedback. We report the hand-written stress tests separately.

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

= When agreement hides a missing component

On `ce_0`, one of four chains spent all 400 draws in the smaller component. The other three never visited it. Pooled draws gave that component 25% of the mass, close to its true 28.6%, even though the chains disagreed ($Rhat = 1.53$). On `ce_1`, a new coordinate system and seed for the same density, all four missed it. Rank-normalized split-$Rhat$ @vehtari2021rhat can approach $1.00$ when chains share a basin @pompe2020framework. Pareto $khat$ @vehtari2024psis has a related limitation. The observed weights can look benign even when a proposal misses an isolated mode or heavy tail.

We call a run a *silent failure* if its error reaches $tau_"err" = 0.25$ and its diagnostics pass. For MCMC we require $Rhat <= 1.05$ and zero divergences. For weighted runs we require $khat <= 0.50$. A run below the error threshold earns a strict pass if the diagnostics pass and a flagged pass otherwise. A flagged pass can reflect genuine non-mixing, as on `ce_0`. High error with an alarm counts as a flagged failure.

ProbFuzz @dutta2018probfuzz checks generated programs for crashes and accuracy errors. Storm @dutta2019storm reduces failing programs. Simulation-based calibration @talts2018sbc @modrak2025sbc checks ranks across simulated datasets for a given model. Alongside fixed targets from posteriordb @magnusson2025posteriordb and Inference Gym @sountsov2020inferencegym, we wanted to vary the geometry itself. Running reference MCMC for $10^5$ draws at every mutation would dominate the search. An invertible transformation @papamakarios2021normalizing lets us sample each new target directly.

= Generating and scoring targets

Bayes-AFL represents each target as an abstract syntax tree (AST) $P = (B, (T_1, dots, T_K), c)$ in dimension $D in [2, 12]$. The base $B$ has $M in [1, 5]$ diagonal Gaussian or independent Student-$t$ components ($nu >= 2.5$), with $pi_m >= 0.05$, $mu_m in [-6, 6]^D$ and $sigma_m in [0.1, 5.0]^D$. The offset $c in RR$ hides the log normalizer.

The grammar allows $K <= 6$ smooth $C^infinity$ warps $T: RR^D -> RR^D$ ($y = T(x)$), and mutation caps the stack at $5$. Five warps form the core set:
- *Funnel warp* ($|alpha| <= 1.5$, conditioning axis $a$): with $s(x_a) = 1.75 alpha tanh(x_a / 3.5)$, $y_a = x_a$ and $y_j = e^(s(x_a)) x_j$ for $j != a$. Its inverse divides $y_j$ by $e^(s(y_a))$, $log |det J_T (x)| = (D - 1) s(x_a)$, and bounded $s$ gives polynomial growth exponent $p(T) = 1$.
- *Rosenbrock shear* ($|alpha| <= 0.8$, offset $c_0 in RR$, axis $a$): $y_a = x_a$ and $y_j = x_j + alpha (x_a^2 - c_0)$ for $j != a$. Its inverse subtracts $alpha (y_a^2 - c_0)$, $log |det J_T (x)| = 0$, and $p(T) = 2$ when $alpha != 0$ ($1$ when $alpha = 0$).
- *Sinh-arcsinh* ($|beta_j| <= 1.8$, $tau_j in [0.4, 2.2]$): $u_j = tau_j op("arsinh")(x_j) + beta_j$ and $y_j = sinh(u_j)$, with inverse $x_j = sinh((op("arsinh")(y_j) - beta_j) / tau_j)$, $log |det J_T (x)| = sum_(j=1)^D [log cosh(u_j) + log tau_j - 1/2 log(1 + x_j^2)]$, and $p(T) = max(1, max_j tau_j)$.
- *Planar pinch* (unit $u in RR^D$, $|alpha| <= 0.85$, bias $b in RR$): $y = x + alpha tanh(u^top x + b) u$. Along $u$, $g(s) = s + alpha tanh(s + b)$ satisfies $g'(s) = 1 + alpha op("sech")^2(s + b) >= 1 - |alpha| >= 0.15 > 0$, so $g$ is a $C^infinity$ bijection of $RR$ with $x = y - (u^top y - g^(-1)(u^top y)) u$, $log |det J_T (x)| = log g'(u^top x)$, and $p(T) = 1$.
- *Orthogonal mix* ($Q^top Q = I_D$, optional shift $b in RR^D$): $y = Q x + b$, with inverse $x = Q^top (y - b)$, $log |det J_T (x)| = 0$, and $p(T) = 1$.

The hierarchical experiments add three linear-growth warps ($p(T) = 1$, cap $c = 3.5$):
- *Partially centered group funnel* (distinct $a_mu, a_tau$, group $G subset.eq {1, dots, D} backslash {a_mu, a_tau}$, $|alpha|, |gamma| <= 1.35$, $|ell_0| <= 1.5$): with $ell(x_(a_tau)) = alpha c tanh(x_(a_tau) / c) + ell_0$, $y_j = gamma x_(a_mu) + e^(ell(x_(a_tau))) x_j$ for $j in G$ and $y_k = x_k$ otherwise, inverted by $x_j = e^(-ell(y_(a_tau))) (y_j - gamma y_(a_mu))$ with $log |det J_T (x)| = |G| ell(x_(a_tau))$.
- *Local–global horseshoe warp* (global axis $a_tau$, disjoint pairs $(a_(lambda,m), a_(beta,m))$, $alpha_tau, alpha_lambda in [0, 1.35]$, $ell_"slab" in [-0.5, 3.0]$, $|s_tau| <= 2.0$): with $u_m = alpha_tau c tanh(x_(a_tau) / c) + s_tau + alpha_lambda c tanh(x_(a_(lambda,m)) / c)$ and $tilde(ell)_m = u_m - 1/2 log(1 + e^(2(u_m - ell_"slab")))$, $y_(a_(beta,m)) = e^(tilde(ell)_m) x_(a_(beta,m))$ and other coordinates stay fixed, inverted by multiplying $y_(a_(beta,m))$ by $e^(-tilde(ell)_m)$ with $log |det J_T (x)| = sum_m tilde(ell)_m$.
- *Correlated logistic skew block* ($s_j^+, s_j^- in [0.2, 3.5]$, $epsilon >= 0.1$, correlation Cholesky factor $L(rho)$ with AR(1) $|rho| <= 0.95$ or equicorrelated $-1/(D - 1) < rho <= 0.95$): with $a_j = 1/2 (s_j^+ + s_j^-)$, $b_j = 1/2 (s_j^+ - s_j^-)$, and $phi_j(x_j) = a_j x_j + b_j (sqrt(x_j^2 + epsilon^2) - epsilon)$, sets $y = L(rho) phi(x)$. Because $phi_j'(x_j) = a_j + b_j x_j / sqrt(x_j^2 + epsilon^2) in [min(s_j^+, s_j^-), max(s_j^+, s_j^-)] subset.eq [0.2, 3.5]$, each $phi_j$ is bi-Lipschitz with closed-form inverse $x_j = (a_j w_j - b_j sqrt(w_j^2 + s_j^+ s_j^- epsilon^2)) / (s_j^+ s_j^-)$ for $w = L(rho)^(-1) y + b epsilon$, and $log |det J_T (x)| = log det L(rho) + sum_(j=1)^D log phi_j'(x_j)$.

Since each layer satisfies $norm(T_k (x)) <= C_k (1 + norm(x)^(p(T_k)))$, the composition satisfies $norm(T(z)) <= C (1 + norm(z)^q)$ with $q = product_(k=1)^K p(T_k)$. Under a Student-$t(nu)$ base, $2 q < nu$ guarantees finite second moments $E[norm(T(Z))^2] < infinity$; under a Gaussian base, all polynomial moments are finite for every $q$. The hierarchical campaign used Gaussian bases and $q = 1$ layers throughout.

To sample, draw $z tilde B$ and set $theta = (T_K compose dots.c compose T_1)(z)$. The change-of-variables formula gives the log density. We compute its gradient by vector–Jacobian products. Maximum discrepancies were $4.52 times 10^(-9)$ against central differences in the core checks and $1.04 times 10^(-12)$ against automatic differentiation in JAX in the hierarchical checks.

Only the planar pinch needs a numerical inverse. It solves $g(s) = s + alpha tanh(s + b)$ along one direction. With $alpha = 0.4$, $b = 0$ and integer inputs from $-2$ to $2$, eight Newton steps from $g(s)$ recovered $s$ to within $2 times 10^(-15)$. This spot check gives no uniform error bound.

== Measuring component mass

A warped component can curve around its neighbor. To avoid assigning draws to the nearest center, we map them back to $z_n = T^(-1)(theta_n)$. Let $r_m(z) = pi_m p_m(z) / p_B(z)$ be component $m$'s posterior responsibility and $tilde(w)_n$ the normalized solver weights. We estimate the component masses and their total variation distance by
$ hat(pi)_m := sum_(n=1)^N tilde(w)_n r_m(T^(-1)(theta_n)), quad "TVD"_("mode") := 1/2 sum_(m=1)^M |hat(pi)_m - pi_m|. $
For exact i.i.d. draws, $E_B[r_m(Z)] = pi_m$ by integration. This makes the component estimate unbiased. The absolute values in Mode-TVD introduce finite-sample bias. Under ergodic sampling or consistent self-normalized importance sampling, the estimate converges even when components overlap. Components need not correspond to separate modes, and Mode-TVD vanishes for $M = 1$.

Tier A compares resampled draws with $N_"ref" = 800$ independent reference draws. Its score is $e_"true" := max("NED", "NQE", "TVD"_("mode"))$. NED normalizes energy distance by the reference RMS radius. NQE averages standardized RMS quantile errors over 32 directions and 19 quantiles from 5% to 95%. In spot checks NED was about $0.002$ for exact draws and $0.21$–$0.24$ for single-component collapse. NQE and Mode-TVD usually decided the label. Heavy tails make the reference scale noisy. Tier B and the static suite use $0.5 dot "SWD"$ (sliced Wasserstein distance) in place of NQE and nearest-centroid TVD in place of responsibilities. The posteriordb score is $max("RMS mean z-error", "RMS SD rel. error")$. We compare rates within each scoring rule.

== Which candidates enter the search?

The numerical checks cover grammar bounds, round-trip error $<= 10^(-4)$, the Jacobian, a 99th-percentile gradient norm $<= 500$ and covariance eigenvalues in $[10^(-4), 10^4]$ on 64 draws. Mutation clips parameters first. All candidates passed, so these campaigns tell us little about rejection quality.

A silent failure qualifies if a reference run achieves $e_"true" <= tau_"orc" = 0.35$. After a 16-start mode search, the runner tries diagonal Laplace importance sampling (IS, 400 draws). If needed it tries tempered SMC (280 particles, 14 stages) for multiple basins or components and local HMC otherwise. Since $tau_"orc" > tau_"err"$, a qualifying reference can itself fail accuracy.

The coverage bitmap records the router stage, silent-failure and clean-diagnostic indicators, base family, presence of multiple components and primary warp. Selection favors rare branches and new program signatures. Fitness rewards both inaccurate early exits and expensive Stage 3 calls. The scheduler also uses the failure margin and reference feedback.

= Search results and solver comparisons

On an AMD Ryzen 9 5900X, the 3D pushforward campaign took 77 seconds, the 4D–5D hierarchical campaign took 58 seconds and the cross-library suite including real posteriors took 855 seconds of wall time.

== Seeding and coverage changed together

@tab-campaign and @fig-discovery compare 3 seeds $times$ 32 iterations ($96$ evaluations) of seeded Bayes-AFL in 3D against unguided Random AST sampling and a 4-target 10D static suite.

#figure(
  include "../results/tables/tab1_campaign_comparison.typ",
  caption: [Seeded Bayes-AFL vs. unguided Random AST in $D = 3$ (mean $plus.minus$ SD across 3 seeds, 32 iterations each) and the 4-target 10D static suite.],
) <tab-campaign>

#figure(
  image("../results/figures/fig1_fuzz_discovery.svg", width: 96%),
  caption: [3D fuzzing progress over 32 iterations (mean $plus.minus$ SE across 3 seeds). Seeded Bayes-AFL finds 18/96 qualifying silent failures (15/96 at witness error $< 0.25$) vs. 6/96 for Random AST ($p approx 0.25$, confounded by $S_0$ seeding).],
) <fig-discovery>

The reference check admitted 18/19 silent failures (94.7%) in the guided runs and 6/12 (50.0%) in random search. The counts by seed were 11, 4, 3 and 3, 1, 2 respectively. Seed 0 alone accounted for 11/18 guided hits. Random search visited more bitmap states ($26.7 plus.minus 2.1$ versus $20.7 plus.minus 3.1$).

The guided search started with two curated targets $S_0$, including a separated mixture with weights $(0.75, 0.25)$. All 18 hits had $M >= 2$. Random AST sampled unimodal bases with probability 45%. A Welch $t$-test on three campaign counts per method gives $p approx 0.25$. Even with more seeds, this design would confound seeding with coverage.

Three guided witnesses scored in $[0.25, 0.35]$. Two used the same diagonal Laplace IS routine as Gen-1 at Stage 1. Requiring $e_"true" < 0.25$ leaves 15/96 versus 6/96. One of the 15 also used diagonal Laplace IS ($0.2383$). Excluding that routine leaves 14/96 versus 6/96. The witness records omit the failing stage, so we cannot verify a distinct-family count.

== What survived shrinking?

The greedy search simplifies up to 4 silent failures per campaign (backward warp deletion plus $0.5 times$ and $0.75 times$ intensity trials, capped at 3 checks in 3D and 4 in 4D–5D). Across 11 promoted 3D cases, it cuts aggregate warps from 15 to 9 ($-40.0%$) and deformation intensity from $3.300$ to $1.293$ ($-60.8%$, @fig-shrinking). We accept a reduction if a single run fails silently or retains at least 80% of the original error. If the reduced target fails the numerical checks or the reference check, we restore the parent. The stored witness belongs to the parent. There is no final check for silence before blinding.

In the 4D–5D hierarchical campaign (9/72 qualifying silent failures), shrinking four candidates (`hce_0`–`hce_3`) cuts warps from 10 to 8 and intensity by $48.9%$, yet blinded re-evaluation yields *0/12 silent failures* across Gen-1, BlackJAX NUTS, and Gen-3 (@tab-hier-fuzz).

#figure(
  image("../results/figures/fig3_delta_shrinking.svg", width: 96%),
  caption: [Budgeted greedy shrinking (3-check cap) across 11 promoted 3D candidates (7/11 simplified, 4/11 unchanged).],
) <fig-shrinking>

#figure(
  include "../results/tables/tab8_hier_fuzz.typ",
  caption: [Blinded re-evaluation of the four shrunk 4D–5D hierarchical candidates (`hce_0`–`hce_3`, all $q = 1.0$): 0/12 silent failures.],
) <tab-hier-fuzz>

== The frozen 3D panel

Seven of ten targets in the frozen 3D panel have no nonlinear warp (4 unchanged, 3 with only orthogonal mixing). There are six distinct sets of means and weights. Cases `ce_0`, `ce_1` and `ce_2` share one set, as do the pairs `ce_4`/`ce_5` and `ce_6`/`ce_7`. Base families can differ within a set.

Each standalone solver starts with a 12-start scout (@tab-taxonomy, @fig-taxonomy). Diagonal Laplace IS failed silently on 4/10. Local HMC started all 4 chains at the first mode $+ 0.15 cal(N)(0, I)$ and ran 65 warmup and 85 sampling iterations. Its only silent failure was `ce_0`. Tempered SMC used a proposal mixture centered in part on scouted modes, 240 particles, 12 temperatures and two rejuvenation moves. Its one silent failure, `ce_7`, scored $0.2554$, just above the cutoff.

BayesSort Gen-1 and Gen-2 each failed silently on 3/10 (`ce_0`, `ce_1`, `ce_5`). Gen-3 probes multiple starts, estimates covariance from the Hessian spectrum and checks for a density valley between candidate modes. It can route directly to SMC with a centered prior. All ten runs met the accuracy threshold, but four raised alarms ($khat > 0.50$), leaving 6/10 strict passes. Gen-3 averaged 34,232 evaluations, $1.9 times$ the 17,966 for standalone SMC. Standalone SMC reports the final stage's $khat$, which may be zero after resampling. Gen-3 uses the worst stage. This difference affects strict passes.

On the six Tier B calibration targets both achieved 6/6 strict passes (24,066 versus 17,968 mean evaluations). Gen-3 failed accuracy on two of four static 10D cases. Standalone SMC did not run on that suite. In direct 8D searches (@tab-coevolution), Gen-3 had 15/24 accuracy passes (62.5%) and 4/24 qualifying silent failures, compared with 4/24 for Gen-1 and 9/24 for Gen-2. Each generation faced its own search.

#figure(
  include "../results/tables/tab2_solver_taxonomy.typ",
  caption: [Single-run four-way outcomes on the frozen 10-case 3D panel (6 distinct sets of means and weights). Standalone SMC scores its final stage only; Gen-3 scores its worst stage.],
) <tab-taxonomy>

#figure(
  image("../results/figures/fig2_solver_taxonomy.svg", width: 96%),
  caption: [Four-way outcome breakdown on the frozen 3D panel. Gen-3 averaged 34,232 evaluations, with 0/10 silent failures and 4/10 flagged passes.],
) <fig-taxonomy>

#figure(
  include "../results/tables/tab4_coevolution_redteam.typ",
  caption: [Direct 8D Bayes-AFL red-teaming (3 seeds $times$ 8 iterations $= 24$ evaluations per generation).],
) <tab-coevolution>

== Five configurations across two libraries

We ran 121 comparisons with BlackJAX 1.7.1 and NumPyro 0.22.0 (@tab-sota-pdb, @tab-cross-redteam, @fig-cross-library). On two draws per frozen target, the JAX and NumPy log densities and gradients differed by less than $2.7 times 10^(-15)$.

The three NUTS configurations @hoffman2014nouturn shared four initial positions per synthetic target, drawn from $cal(N)(0, I)$, with 300 warmup and 400 retained iterations per chain. Blinding appends an orthogonal map, a shift drawn from $1.5 cal(N)(0, I)$ and a hidden log offset. BlackJAX adaptive SMC used 512 particles with initial scale 2.5. Our multi-path Pathfinder variant @zhang2022pathfinder used eight starts at scale 1.5 and 1,024 samples with raw importance weights.

*Frozen panel.* Four of the five configurations contributed to the 6/50 silent failures. Five of those six occurred on mixtures without nonlinear warps. On `ce_1`, diagonal BlackJAX NUTS reported $Rhat = 1.006$, zero divergences and $e = 0.581$. Mode-TVD was $0.286$, almost exactly the missing weight. The change from `ce_0` is consistent with sensitivity to starting positions. Blinding and solver randomness changed together, so we cannot assign the difference to either one.

*Hand-written targets.* The other 65 synthetic runs came from three suites. The “Oracle-Solvable” suite admitted a reference success in either orientation. It produced 14/20 silent failures, including 4/4 for dense NUTS. Cases `os_0` and `os_1` have no warps. The unblinded witness for `os_2_funnel_3d` scored $0.314 > tau_"err"$. On the ungated stress suite, 21/30 runs failed silently and 0/30 passed accuracy.

The hierarchical latent-class suite had 6/15 silent failures. A separate 1,024-particle SMC check at initial scale 4 passed on `stan_corr_logit_lc_4d` ($e = 0.173$, $khat = 0.372$), flagged `stan_pcgf_lc_4d` ($e = 0.294, khat = 0.614$) and failed silently on `stan_horseshoe_lc_5d` ($e = 0.544, khat = 0.000$). We have no accurate witness for the last case.

*Reference models.* The six posteriordb runs paired diagonal BlackJAX NUTS and raw-IS Pathfinder on three models. NUTS had 0/3 silent failures. Errors were $0.0275$ on `blr`, $0.0222$ on `low_dim_gauss_mix` and $0.0509$ on `eight_schools_centered`, where 63 divergences triggered an alarm.

*Diagnostic sensitivity.* Stage $khat$ is a heuristic for SMC. Adaptive SMC uses returned particle weights for scoring and the worst stage for its alarm. Six raw-IS Pathfinder runs had $"ESS"/N = 1.000$ at displayed precision, yet their fitted $khat$ ranged from 0.00 to 8.52. Tiny weight differences can determine the label, including the silent failures on `ce_1` and `rt_0`. Substituting the archived BlackJAX estimates wherever both fits were recorded changed no decisions at 0.50.

The cost columns count logical NUTS integration steps, synchronized SMC target calls and nominal Pathfinder queries. These units do not measure equal amounts of work. Across the frozen cases, the median per-run warmup shares were 44.8% for diagonal BlackJAX, 46.8% for dense BlackJAX and 46.9% for NumPyro. The tables take medians separately for warmup, sampling and total steps, so the first two need not sum to the third.

#figure(
  include "../results/tables/tab6_sota_posteriordb.typ",
  caption: [Five cross-library configurations on the fuzzed 3D panel (50 runs) and three posteriordb models (6 runs).],
) <tab-sota-pdb>

#figure(
  include "../results/tables/tab7_cross_library_redteam.typ",
  caption: [Cross-library silent-failure rates across three hand-written suites (65 runs).],
) <tab-cross-redteam>

#figure(
  image("../results/figures/fig5_cross_library_silent.svg", width: 96%),
  caption: [Cross-library silent-failure rates (Panel A) and mean reported evaluation budgets on the 3D panel (Panel B).],
) <fig-cross-library>

= Alternative search and evaluation protocols

A shorter search tested the Gen-2 BayesSort router. Each split starts with two targets and makes six mutations. The harness blinds three returned targets and scores attack fitness plus branch diversity. The recorded scores were 0.317 held in and 0.334 held out, against random baselines of 0.237 and 0.293. A single check accepts a reduction if it retains at least 85% of the parent’s fitness. These scores and the paper's 32-iteration discovery counts answer different questions.

A separate search protocol lets the evaluator choose the solver under test. Its default reference check uses defensive mixture IS after 12 starts, then, if needed, a proposal centered on transformed base means for mixtures. This second check has access to information withheld from the solver. Tests cover inverse maps, gradients, mode collapse, rejection of degenerate inputs, deterministic search and refusal on invalid dimensions. A campaign passes only if it tests at least one candidate and finds no failures. If no candidate clears the numerical checks, the result is inconclusive.

In that callback harness, candidate reduction begins with the complement step of delta debugging @zeller2002simplifying, distinct from the single-step greedy reducer used in our 4D–5D hierarchical campaign above. It drops chunks of layers, doubles the partition count on failure and tries removing a lone remaining layer. It then prunes mixture components while $M > 1$, renormalizes weights and tries intensity factors 0.5 and 0.75. Failed final hygiene restores the parent. The replay accepts any failure class on one seed. It can turn a silent failure into a flagged one and does not repeat the solvability check on the child.

An alternative blinding scheme draws a random orthogonal matrix $Q$, log-uniform scales $s_i in [0.5, 2]$ and shifts $b_i in [-2, 2]$ for each case and parameter block. A salt fixes the random draws for replay. The map $u = Q "diag"(s) z + b$ has log absolute Jacobian determinant $sum_i log s_i$.

For a held-out functional with true value $mu$, let $Q_0$ be the solver estimate and $A, B$ two unbiased reference estimates from independent samples. If $A, B, Q_0$ are mutually independent and have finite second moments, then
$ E[(Q_0 - A)(Q_0 - B)] = E[(Q_0 - mu)^2]. $
Thus the product estimates mean squared error without bias. Mechanized proofs in Lean 4 establish this split-reference risk identity and the change-of-variables formula for specific transformations. The proofs do not certify the numerical AST evaluator or eliminate finite-sample error in Mode-TVD.

A follow-up evaluated selected solvers on the same ten 3D and four 4D–5D targets and ran a 16-iteration search. With moments measured against 20,000 reference draws and a separate Mode-TVD limit of 0.15, Compiler-Reparam HMC failed silently on 2/30 runs, which we count separately from the five configurations above.

= What the panel can establish

The panel gives a reproducible example of agreement inside one basin. Each solver–target cell is one run, and several targets share a base. The counts cannot estimate the probability of failure on a new model. A useful follow-up would hold $S_0$ fixed across uniform and coverage-weighted parent selection, run 20 or more seeds, vary NUTS starting scales and give SMC the same budget as Gen-3. Each reduction should reproduce the original failure class across seeds and retain an independent witness with $tau_"orc" < tau_"err"$. For targets without an accessible inverse, a kernelized Stein discrepancy could supplement the existing checks. Its sensitivity to isolated modes would need separate testing.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
