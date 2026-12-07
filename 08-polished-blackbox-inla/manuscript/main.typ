#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Integrated Nested Laplace Approximations (INLA) accelerate hierarchical Bayesian inference by marginalizing high-dimensional latent blocks $x$ given low-dimensional hyperparameters $theta$, but require manual partitioning in a specialized modeling language and incur inner-Laplace bias on non-Gaussian conditionals. We present Polished Black-Box Generalized INLA, an automatic-differentiation solver requiring only an unnormalized log-density. A third-order curvature-coupling heuristic separates $theta$ from $x$ and activates a one-step Schur-complement path on quadratic conditionals, while two-point sparsity probing and greedy star coloring compress inner Hessian evaluation from $d_x$ to $chi_g$ Hessian-vector products. Joint importance weighting against a frozen defensive Student-$t$ proposal removes inner-Laplace and outer-quadrature bias in expectation, yields conditionally unbiased untransformed marginal likelihoods, supports split-half Stein control variates, and escalates to Laplace-preconditioned NUTS when Pareto $hat(k)$ diagnostics flag heavy tails. Across seven benchmarks up to $d = 202$, star coloring compresses sparse inner Hessians by 4.5x to 100.5x and polishing reduces Poisson GLMM inner-Laplace mean error by 5.5x to 6.4x. However, polishing is a no-op on Gaussian-conditional targets, yields no resolvable gain on a 47-dimensional real-data GLMM, and compiled NUTS engines remain 5x to 40x faster once compiled.
  ],
  keywords: (
    "INLA",
    "Laplace approximation",
    "importance sampling",
    "PSIS",
    "Stein control variates",
    "hierarchical Bayesian models",
  ),
  bib-path: "/08-polished-blackbox-inla/manuscript/references.bib",
)

#show figure: set block(breakable: true)

= Introduction

Hierarchical Bayesian models pair high-dimensional latent effects $x in RR^(d_x)$ with low-dimensional hyperparameters $theta in RR^(d_theta)$ ($d_theta << d_x$), as in multilevel regressions @rubin1981schools, generalized linear mixed models (GLMMs), and Gaussian Markov random fields (GMRFs) @rue2005gmrf. Gradient MCMC samplers such as NUTS @hoffman2014nuts @carpenter2017stan @cabezas2024blackjax explore the full $(d_theta + d_x)$-dimensional joint space and suffer divergent transitions on hierarchical funnels @neal2003slice @betancourt2015hierarchical. Reparameterization @papaspiliopoulos2007parametrization @gorinova2020autoreparam reduces funnel curvature but still samples all $d_x$ latent coordinates.

Nested Laplace methods instead integrate $x$ out conditionally on $theta$: INLA @rue2009inla @rue2017inla @vanniekerk2023inla @vanniekerk2024lowrank, TMB @skaug2006automatic @kristensen2016tmb, adaptive Gauss-Hermite quadrature (AGHQ) @tierney1986accurate @liu1994gausshermite @stringer2023aghq @bilodeau2024aghq, and Stan embedded Laplace @margossian2020embedded @margossian2023general. Two barriers limit them as black-box solvers: users must manually declare the $(theta, x)$ split in a specialized DSL, and non-Gaussian conditionals or growing $d_x$ @shun1995laplace introduce inner-Laplace bias in moments and marginal likelihood $Z = integral p(theta, x, y) dif theta dif x$. Classical importance corrections @shephard1997likelihood @durbin1997monte @richard2007efficient @kristensen2016tmb address specific latent models, while hybrid MCMC-INLA @gomezrubio2018mcmcinla and IS-INLA @berild2022isinla correct only an outer subset against the Laplace surrogate. Black-box variational methods like ADVI @kucukelbir2017advi @giordano2018lrvb and Pathfinder @zhang2022pathfinder need no manual split, yet Gaussian path approximations often miss funnel tails, yielding high PSIS Pareto $hat(k)$ @yao2018vi @vehtari2024psis.

We present Polished Black-Box Generalized INLA, a JAX solver requiring only an unnormalized log-density $ell(z) = log tilde(p)(z)$ on $RR^d$. It combines four pieces: (i) a third-order curvature-coupling heuristic separating $theta$ from $x$ plus a three-point quadratic-conditional check activating a one-step Schur-complement fast path; (ii) Phase-1 two-point sparsity probing and greedy star coloring @coleman1984estimation @gebremedhin2005coloring compressing symmetric $H_(x x)$ from $d_x$ to $chi_g$ HVPs; (iii) a frozen two-stage defensive Student-$t$ proposal $q(theta, x) = q(theta) q(x | theta)$ @owen2000safe around the Laplace marginal mode; and (iv) joint importance weighting $w = tilde(p) / q$ removing inner-Laplace and outer-quadrature bias in expectation, yielding conditionally unbiased $hat(Z)$, supporting split-half Stein control variates @oates2017control, and escalating to Laplace-preconditioned NUTS under a joint $hat(k)$ and ESS gate. We benchmark against a plain nested Gaussian Laplace baseline (Unpolished INLA, distinct from `R-INLA`'s simplified-Laplace/variational corrections @vanniekerk2023inla), `BlackJAX` NUTS, and `BlackJAX` 8-path Pathfinder across seven models up to $d = 202$, plus compiled `nutpie` and `CmdStan` (`R-INLA`, `TMB`, `aghq`, and Stan embedded Laplace are not benchmarked here).

= Method

Let $p(z) = tilde(p)(z) / Z$ on $RR^d$ have log-density $ell(z) = log tilde(p)(z)$ and normalizing constant $Z = integral exp(ell(z)) dif z$, partitioned as $z = (theta, x)$ with $I_theta union.sq I_x = {1, dots, d}$, $d_theta = |I_theta|$, $d_x = |I_x|$.

== Automatic Curvature-Coupling Partitioning

Perturbing a hyperparameter $theta_i$ (such as $log tau$, $log phi$, or a shared slope) shifts curvature $H(z) = -nabla^2 ell(z)$ across many latent coordinates, whereas conditionally Gaussian $x_j$ have zero pure third derivatives and GLMM random effects alter mainly their own diagonal $H_(j j)$. Starting from an L-BFGS-B point $z_0$ with local scales $s_i = max(H_(i i)(z_0), 10^(-4))^(-1/2)$, $S = "diag"(s)$, we probe at $z_("probe") = z_0 + 0.15 S xi$ ($xi ~ cal(N)(0, I_d)$) using $R = 8$ Rademacher vectors $v_r in {-1, +1}^d$ and quadratic forms $psi_r(z) = (S v_r)^top H(z) (S v_r) = -(S v_r)^top "jvp"(nabla ell, z, S v_r)$. One reverse-mode gradient per probe gives the global coupling score ($2 R = 16$ HVP equivalents regardless of $d$):
$ c_i^("probe") = sqrt(frac(1, R) sum_(r=1)^R (s_i frac(partial psi_r(z_("probe")), partial z_i))^2). $
Because small-group variance hyperparameters (e.g., 8 languages alongside 32 projects) can be diluted in $c^("probe")$, we also compute the dimensionless diagonal-Hessian sensitivity $M_(j, i) = |s_i (partial H_(j j)(z_0) / partial z_i) \/ H_(j j)(z_0)|$ ($2 d$ HVP equivalents) and symmetric score
$ c_i^("sym") = sqrt(sum_(j != i) M_(j, i)^2 + sum_(j != i) M_(i, j)^2 + M_(i, i)^2), $
capturing outgoing modulation, incoming funnel curvature, and self-curvature. For each score vector, coordinates with $c_i <= 10^(-4) max_j c_j$ enter $x$; if more than $k_("max") = 8$ exceed that floor, we cut at the largest log-ratio gap $>= log(1.5)$ within $k in {1, dots, k_("max")}$ (defaulting to the top 8 if none). The hyperparameter set is $I_theta = I_theta^("probe") union I_theta^("sym")$ (capped at $k_("max")$ by median-normalized score), falling back to $I_x = emptyset$ if $max_j c_j^("probe") < 10^(-6)$ and $max_j c_j^("sym") < 10^(-6)$, or $d <= 2$. Finite probes, curvature floor $10^(-4)$, scale clipping $[10^(-3), 10^2]$, and tie-breaking make discovery a heuristic.

Given $(I_theta, I_x)$, a three-point curvature-constancy test checks $H_(x x)(theta, x) v$ at $x_0$ and $x_0 + delta$ ($delta_j ~ cal(N)(0, max(0.5 s_j, 0.3)^2)$) across $theta in {theta_0, theta_0 + 0.5 bold(1), bold(0)}$. If the maximum relative change is below $10^(-6)$, we enable the Schur-complement fast path (a false positive still yields a valid normalized proposal when finite, though Theorem 3 no longer applies). Phase-0 setup costs $O(d)$ third-order passes plus two dense Hessians.

== Sparsity Detection, Star Coloring, and Conditional Laplace Engine

For any $theta$, let $x^*(theta) = arg max_x ell(theta, x)$ and $H_(x x)(theta) = -nabla^2_(x x) ell(theta, x^*(theta)) = L_(x x)(theta) L_(x x)(theta)^top$. Dense $H_(x x)$ requires $d_x$ HVPs per evaluation, whereas hierarchical Hessians are structurally sparse: diagonal ($chi_* = 1$), arrowhead ($chi_* = 2$), tridiagonal AR(1) ($chi_* = 3$), or nested multi-group GLMMs like Linespots ($chi_* = 6$).

In Phase 1, we evaluate dense $H_(x x)$ at $(theta_0, x_0)$ and a perturbed $(theta_1, x_1)$ ($2 d_x$ HVPs once), take the union of nonzeros $|H_(i j)| > 10^(-10) sqrt(|H_(i i) H_(j j)|)$, and run largest-degree-first greedy star coloring @coleman1984estimation @gebremedhin2005coloring into $chi_g$ classes (no bichromatic $P_4$; $chi_g = chi_*$ on all seven benchmarks). Star coloring enables 1-to-1 gather/scatter recovery of symmetric $H_(x x)$ in $chi_g$ batched HVPs without triangular substitution (as in `TMB`/`CppAD` @kristensen2016tmb). Whenever $d_x >= 4$ and $chi_g < 0.5 d_x$, we freeze this $chi_g$-HVP sparse Hessian (verified to $< 10^(-15)$ relative error vs. dense AD on Linespots, Poisson $d = 202$, and AR(1)). Any dropped structural edge would alias into other entries and invalidate Theorem 3, though any finite SPD factor still defines a valid proposal.

We attempt an unregularized SPD Cholesky factorization of $H_(x x)$, falling back to progressive jitter ($10^(-10)$, $10^(-5)$, eigenvalue floor $10^(-4)$) only on non-finite factors. The conditional Laplace log-marginal is
$ g(theta) = ell(theta, x^*(theta)) + frac(d_x, 2) log(2 pi) - sum_(j=1)^(d_x) log (L_(x x)(theta))_(j j). $
On constant SPD quadratic conditionals, one Newton step from any $x_0$ gives $x^*(theta) = x_0 + H_(x x)(theta)^(-1) nabla_x ell(theta, x_0)$ in $O(d_x^2)$ triangular solves, followed by direct $ell(theta, x^*(theta))$ evaluation. On non-Gaussian conditionals, the $chi_g$-HVP Hessian drives a batched damped Newton solver (128-point chunks, step cap, six backtracking halvings, iteration cap).

== Frozen Defensive Proposal, Polishing, and Laplace-Preconditioned NUTS Escalation

To avoid joint-MAP funnel collapse, we maximize $g(theta)$ via BFGS for $hat(theta)_g$ and compute $H_g = -nabla^2_theta g(hat(theta)_g)$ by central differences ($Sigma_g = H_g^(-1) = L_0 L_0^top$). A single pilot stage of $M_1$ draws (scrambled Sobol QMC @owen1995scrambled for $d_theta <= 32$, else PRNG) from $q_0(theta) = t_5(hat(theta)_g, 1.25^2 Sigma_g)$ weighted by $exp(g - log q_0)$ produces blended $(mu_1, L_1)$ with weight $alpha_"blend" = "clip"("ESS"/("ESS" + 4 d_theta), 0.25, 0.90)$, freezing the defensive Student-$t$ mixture @owen2000safe:
$ q(theta) = 0.70 \, t_7(theta; mu_1, 1.10^2 L_1 L_1^top) + 0.30 \, t_3(theta; hat(theta)_g, 1.60^2 L_0 L_0^top). $
Conditioned on $theta$, $q(x | theta) = cal(N)(x^*(theta), H_(x x)(theta)^(-1))$ on the quadratic fast path, and otherwise
$ q(x | theta) = 0.85 \, cal(N)(x; x^*(theta), H_(x x)(theta)^(-1)) + 0.15 \, t_8(x; x^*(theta), 1.15^2 H_(x x)(theta)^(-1)). $
Both factors are normalized in closed form. Drawing $M$ fresh pairs $(theta_m, x_m) ~ q(theta, x)$ gives joint log-weights
$ log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m), $
the untransformed marginal likelihood $hat(Z) = M^(-1) sum_(m=1)^M w_m$, and PSIS $(tilde(w)_m, hat(k))$ @vehtari2024psis (handling negative, near-zero, and positive $hat(k)$, and returning NaN on ties or small pools). Because $log w_m$ evaluates $ell(theta_m, x_m)$ rather than $g(theta_m)$, it removes inner-Laplace and outer-quadrature bias in expectation. Passing the IS gate, we apply split-half cross-fitted Stein control variates @oates2017control reusing $s(z_m) = nabla ell(z_m)$:
$ hat(mu)_j^("Stein") = sum_(m=1)^M tilde(w)_m (z_(m, j) + hat(c)_(j, "fold"(m)) s_j(z_m)), quad hat(c)_(j, f) = hat(beta)_(j, f) hat(sigma)_(j, f)^2, $
with $hat(beta)_(j, f) in [0, 1]$ and $hat(sigma)_(j, f)^2$ fit on the complementary half-sample.

Whenever $hat(k) >= 0.7$ or ($hat(k) >= 0.5$ and $"ESS"/M < 0.05$), we escalate to MCMC rather than trusting high-variance weights. Fresh-IID independence Metropolis-Hastings (IMH) loses geometric ergodicity when $w = tilde(p)/q$ is unbounded @mengersen1996rates, sticking at high-weight states (degrading Poisson $d = 202$ seed 0 from 0.043 to 0.114, min ESS 6.2, $hat(R) = 1.29$). Our default therefore uses *Laplace-preconditioned NUTS escalation*: four parallel NUTS chains warm-started from weighted diagnostic-pool draws with the IS-pool diagonal inverse mass matrix, 120 dual-averaging step-size adaptation steps, and $M/4$ sampling steps per chain (preserving pre-escalation $log hat(Z)$ and metering all escalation gradients). Pre-solve $\|z\|_2^2$ caching and parallel IMH scan details appear in Appendix B.

#algorithm(title: "Polished Black-Box Generalized INLA")[
  *Input:* Log-density $ell(z)$ on $RR^d$, pilot size $M_1$, sample size $M$.
  1. Find $z_0$ via L-BFGS-B; compute $c^("probe")$ ($R = 8$) and $c^("sym")$; set $I_theta = I_theta^("probe") union I_theta^("sym")$, $I_x = {1, dots, d} without I_theta$.
  2. Run 3-point curvature-constancy test for the quadratic fast path; probe 2-point sparsity and greedy star-color $H_(x x)$ to freeze a $chi_g$-HVP sparse Hessian if $d_x >= 4$ and $chi_g < 0.5 d_x$.
  3. Maximize $g(theta)$ via BFGS for $(hat(theta)_g, Sigma_g)$; run $M_1$ pilot draws to fit and freeze $q(theta)$.
  4. Draw $M$ fresh pairs from $q(theta, x)$ (with $O(d_x)$ pre-solve $\|z\|_2^2$ caching); compute $log w_m = ell(theta_m, x_m) - log q(theta_m, x_m)$, $hat(Z)$, and PSIS $(tilde(w), hat(k))$.
  5. *If* $hat(k) < 0.5$ or ($hat(k) < 0.7$ and $"ESS"/M >= 0.05$) or $hat(k)$ is tied: return PSIS moments, split-half Stein mean $hat(mu)^("Stein")$, and $log hat(Z)$. *Else*: escalate to 4 Laplace-preconditioned NUTS chains (120-step step-size adaptation, $M/4$ draws/chain), returning chain moments, ESS, $max hat(R)$, and pre-escalation $log hat(Z)$.
]

= Theoretical Guarantees

Assume $0 < Z < infinity$, $q(theta, x) > 0$ wherever $tilde(p)(theta, x) > 0$, and the inner solver $theta mapsto (x^*(theta), L_(x x)(theta))$ is a deterministic measurable map given frozen Phase-1 state. Proofs appear in Appendix A.

#theorem(title: "Joint Debiasing for Conditionally IID Raw Importance Sampling")[
  Let $q(theta, x) = q(theta) q(x | theta)$ be normalized and frozen before execution, and let $(theta_m, x_m)_(m=1)^M$ be drawn conditionally IID from $q$ with $w_m = tilde(p)(theta_m, x_m) / q(theta_m, x_m)$. For any $p$-integrable $f$, $hat(I)_M(f) = (sum_m w_m f(z_m)) / (sum_m w_m) -> EE_p[f(Z)]$ a.s. as $M -> infinity$ with zero inner-Laplace or outer-quadrature bias. If $EE_q[w(Z)^2(1 + f(Z)^2)] < infinity$, then $sqrt(M)(hat(I)_M(f) - EE_p[f(Z)]) arrow.r^d cal(N)(0, sigma_f^2)$.
]

#theorem(title: "Conditional Finite-Sample Unbiasedness of Untransformed Marginal Likelihood")[
  If $q(theta, x)$ is frozen after the pilot and $(theta_m, x_m)_(m=1)^M$ have one-point marginal $q$ conditional on the pilot (e.g., IID or unclipped scrambled Sobol QMC @owen1995scrambled), then $hat(Z) = M^(-1) sum_(m=1)^M w(theta_m, x_m)$ satisfies $EE[hat(Z) | "pilot"] = Z$ for every finite $M >= 1$.
]

#theorem(title: "Schur-Complement Reduction for Constant SPD Quadratic Conditionals")[
  If $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is constant in $x$ on $RR^(d_x)$ for every $theta$ and solved via unregularized SPD $H_(x x) = L_(x x) L_(x x)^top$ with no missing edges, then: (i) one Newton step from any $x_0$ recovers $x^*(theta)$; (ii) $g(theta) = log tilde(p)(theta)$ identically; and (iii) with $q(x | theta) = cal(N)(x^*(theta), H_(x x)(theta)^(-1))$, $w(theta, x) = tilde(p)(theta) / q(theta)$ has zero conditional variance regardless of $d_x$.
]

#theorem(title: "Independence Metropolis-Hastings Detailed Balance")[
  For frozen $q$ with $q(z) > 0$ wherever $tilde(p)(z) > 0$ and $w = tilde(p)/q$, the fresh-IID IMH kernel with acceptance $min(1, w(z')/w(z))$ satisfies detailed balance with respect to $p(theta, x | y)$.
]

#proposition(title: "Population Stein Identity and Diagonal-Gaussian Cancellation")[
  If $p$ is continuously differentiable with integrable score and $integral nabla tilde(p)(z) dif z = 0$, then $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$ for any fixed $c_j in RR$. If $p = cal(N)(mu, "diag"(sigma_1^2, dots, sigma_d^2))$, then $c_j = sigma_j^2$ yields $z_j + sigma_j^2 partial_j ell(z) = mu_j$ identically.
]

== Scope of the Guarantees <sec:scope>

Four gaps separate idealized hypotheses from the implementation: (1) default runs use clipped scrambled Sobol QMC ($[10^(-12), 1 - 10^(-12)]$), PSIS smoothing $tilde(w)_m$, and split-half Stein CV, and Theorem 2 covers $hat(Z)$ rather than $log hat(Z)$ (Jensen bias), so we report empirical across-seed SDs; (2) Theorem 4 proves IMH invariance at stationarity, not geometric ergodicity when $w$ is unbounded @mengersen1996rates; (3) Proposition 1 is a population identity rather than a finite-sample unbiasedness theorem for self-normalized PSIS + Stein, and overflow guards introduce negligible-mass boundary discontinuities; and (4) none of the theorems bound weight variance as $d_x$ grows or certify partition recovery (tested empirically below).

= Empirical Evaluation

== Benchmarks and Protocol

We evaluate four black-box methods across 3 seeds in 64-bit JAX on CPU ($M = 1536, M_1 = 96$ on Poisson GLMMs; $M = 1024, M_1 = 128$ elsewhere) on seven models up to $d = 202$ (quadrature convergence checks and full priors in Appendix B): (1) *Linear-Gaussian Hierarchy ($d = 52$)* (50 latent effects, exact conditional + 160-point GH truth); (2) *Poisson GLMM ($d = 42$)* (40 random effects, overflow-safe $x_j <= 700$, $129 times 129$ 2D + 160-point GH truth, $log Z^* = -55.9652$); (3) *Sparse Poisson GLMM ($d = 202$)* (200 random effects, $129 times 129$ + 160-point GH truth, $log Z^* = -252.0824$); (4-5) *Eight Schools Centered & Non-Centered ($d = 10$)* (PosteriorDB @rubin1981schools @magnusson2025posteriordb, half-Cauchy $+log 2$ omitted); (6) *BLR ($d = 6$)* (PosteriorDB, half-Normal $+log 2$ omitted); and (7) *Linespots Beta GLMM ($d = 47$)* ($N = 480$, 32 projects, 8 languages, 4 fixed effects, 3 scale/dispersion hyperparameters; reference from a 4-chain `BlackJAX` NUTS run with $max hat(R) = 1.0028$, min ESS 1,260.9, RMS standardized MCSE 0.0193, which favors NUTS).

We compare under synchronized cold-start wall time (including XLA JIT): *Polished INLA* (Stein CV on unconstrained targets; raw constrained PSIS on PosteriorDB targets), *Unpolished INLA* (plain nested Gaussian Laplace baseline, distinct from `R-INLA`), *BlackJAX NUTS* (4 chains, 500 warmup + 500 sampling locally; 400 + 600 on cloud VM; diagonal mass), and *BlackJAX Pathfinder (8-path)* (default 30 L-BFGS steps, 128 draws/path, component-wise IS, uninstrumented fit cost; failed on all seven targets including 6D BLR at $hat(k) = 2.52$). Accuracy uses RMS standardized mean error $"RMSE"_z$, RMS relative SD error, and $|log hat(Z) - log Z^*|$ (mean ± across-seed SD); raw operation counts appear in @tab_ops (Appendix B).

== Main Benchmark Results

@tab_main, @fig_acc, @fig_k, and @fig_stein summarize accuracy, $log hat(Z)$, PSIS $hat(k)$, Stein ablations, and cold-start wall times across all seven benchmarks.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.43em); #include "../results/tables/tab_main_benchmark.typ"],
  caption: [Three-seed benchmark summary (mean ± across-seed SD) across seven targets and four methods (Unpolished INLA = nested Gaussian Laplace). Polished INLA rows note Stein CV (Stein), mixed Stein/IMH (Poisson $d = 202$: baseline gate escalated 1/3 seeds; joint gate escalates 2/3, raising IMH mean error to 0.080), or constrained PSIS. Wall times include XLA JIT.],
) <tab_main>

#figure(
  image("../results/figures/fig_accuracy_overview.svg", width: 82%),
  caption: [RMS standardized mean error (log scale, mean ± 1 SD). Polished INLA beats BlackJAX NUTS on Linear-Gaussian, centered Eight Schools, and BLR (all Gaussian-conditional no-op polishing targets), trails NUTS on Poisson GLMMs and Linespots, and cuts inner-Laplace bias on both Poisson GLMMs.],
) <fig_acc>

#figure(
  image("../results/figures/fig_pareto_k.svg", width: 82%),
  caption: [PSIS Pareto $hat(k)$ (mean ± 1 SD). Seed means stay below 0.5 on six of seven targets (Poisson $d = 42$ seed 1 hits 0.542; centered Eight Schools SD 0.72 reflects -1.05, -0.85, +0.30). Poisson $d = 202$ triggers escalation on 2/3 seeds under the joint gate.],
) <fig_k>

*Gaussian-conditional targets.* On Linear-Gaussian ($d = 52$), centered/non-centered Eight Schools, and BLR, polishing is a no-op by Theorem 3 (testing 1D/2D outer IS rather than inner polishing), activating the Schur fast path with zero jitter across all 21 runs and compressing sparse inner Hessians ($chi_g = 1/50$, $1/8$, $2/9$; BLR dense $5/5$). On Linear-Gaussian, Polished INLA cuts evaluations 13.1x (4.9k vs. 64.5k) and wall time 3.4x (2.8 s vs. 9.6 s) with $0.009 plus.minus 0.002$ mean error (vs. NUTS $0.021$) and 0.003 nats $|Delta log Z|$. On centered Eight Schools, `BlackJAX` NUTS suffers 109.7 divergences and $0.106$ mean error (91.6k evals, 7.1 s), while Polished INLA achieves $0.025$ error in 4.9k evals (18.8x fewer) and 2.1 s (3.3x faster), with centered and non-centered $log hat(Z)$ agreeing to 0.000 nats ($-32.0063$). On BLR, Polished INLA beats NUTS in mean error (0.029 vs. 0.057) and wall time (2.4 s vs. 4.6 s, 1.9x).

*Poisson GLMM ($d = 42$) and Poisson GLMM ($d = 202$) with Laplace-preconditioned NUTS escalation.* On Poisson $d = 42$, star coloring compresses the arrowhead Hessian 20.5x ($chi_g = 2/41$), cutting evals 2.6x (27.0k vs. 71.5k) and wall time 3.3x (3.8 s vs. 12.5 s). Joint polishing plus Stein CV cuts Nested Gaussian Laplace bias 5.8x in @tab_main ($0.252 -> 0.044$; 6.4x to $0.039$ in @tab_poisson_tier2) and $|Delta log Z|$ from 0.075 to 0.047 nats (0.030 in @tab_poisson_tier2), though still trailing NUTS ($0.026$). On Poisson $d = 202$, star coloring achieves 100.5x HVP compression ($chi_g = 2/201$), but weight variance triggers the joint gate on 2/3 seeds (0 and 2; $hat(k) = 0.71$). @tab_poisson_tier2 compares escalation and conditional-proposal variants: sticky IMH degrades seed 0 to 0.114 (min ESS 6.2, $max hat(R) = 1.293$) and averages $0.080 plus.minus 0.044$ in 25.7 s. Switching to our default *Laplace-preconditioned NUTS escalation* cuts seed 0 by 3.35x to 0.034 ($max hat(R) <= 1.047$), achieving a 3-seed mean of $0.043 plus.minus 0.019$ (5.5x below Nested Gaussian Laplace at 0.235), SD error 0.055 (vs. 0.094 IMH), 60.0k evals (1.78x fewer than standalone `BlackJAX` NUTS at 106.5k), and 18.6 s while keeping $|Delta log Z| = 0.070$ nats. A coordinatewise independent $t_8$ conditional fails in high $d_x$ ($hat(k) = 3.27$, $|Delta log Z| = 2.22$ nats).

#figure(
  text(size: 7.8pt)[#table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    inset: (x: 4pt, y: 3pt),
    [*Target*], [*Variant*], [*Mean $z$-Err*], [*$|Delta log Z|$*], [*$hat(k)$*], [*Esc.*], [*ESS*], [*Evals / Time*],
    [Poisson $d = 42$], [Shared-$t_8$ + IMH], [0.039 ± 0.007], [0.030 ± 0.018], [0.39], [0/3], [585.8], [26.6k / 8.6 s],
    [Poisson $d = 42$], [Shared-$t_8$ + Laplace-NUTS], [0.039 ± 0.007], [0.030 ± 0.018], [0.39], [0/3], [585.8], [26.6k / 7.7 s],
    [Poisson $d = 42$], [Coord-$t_8$ + Laplace-NUTS], [0.050 ± 0.029], [0.076 ± 0.071], [0.58], [3/3], [72.0], [56.7k / 18.2 s],
    [Poisson $d = 202$], [Shared-$t_8$ + IMH], [0.080 ± 0.044], [0.070 ± 0.054], [0.71], [2/3], [68.5], [43.6k / 25.7 s],
    [Poisson $d = 202$], [Shared-$t_8$ + Laplace-NUTS (default)], [0.043 ± 0.019], [0.070 ± 0.054], [0.71], [2/3], [112.6], [60.0k / 18.6 s],
    [Poisson $d = 202$], [Coord-$t_8$ + Laplace-NUTS], [0.030 ± 0.009], [2.218 ± 2.039], [3.27], [3/3], [58.4], [99.2k / 20.8 s],
  )],
  caption: [Conditional-proposal and escalation comparison on Poisson GLMM ($d = 42, 202$; 3 seeds, $M_1 = 96, M = 1536$, pre-solve $\|z\|_2^2$ caching). Laplace-preconditioned NUTS cuts $d = 202$ mean $z$-error 1.86x ($0.080 -> 0.043$, 5.5x below Nested Gaussian Laplace) and wall time ($25.7 -> 18.6$ s) under the 2/3 gate.],
) <tab_poisson_tier2>

#figure(
  image("../results/figures/fig_stein_ablation.svg", width: 82%),
  caption: [Nested Gaussian Laplace, raw Polished INLA, Polished INLA + split-half Stein CV, and BlackJAX NUTS on exact-truth targets. Stein CV cuts Linear-Gaussian error 4.1x; polishing + Stein cuts Poisson error 5.8x at $d = 42$ and 4.0x at $d = 202$ (2.9x under 2/3-IMH gate).],
) <fig_stein>

Across all targets, split-half Stein CV cuts Linear-Gaussian error 4.1x ($0.036 -> 0.009$) and Poisson $d = 42$ error from 0.061 to 0.044, while Linespots lies within noise ($0.041 -> 0.035$; @fig_stein). Locally, Polished INLA finishes 1.9x to 3.5x faster than `BlackJAX` NUTS on six of seven targets (2.1 to 11.4 s vs. 4.6 to 26.3 s) with 2.6x to 18.8x fewer unweighted evaluations (~2x to 3.4x on HVP-heavy targets when counting 1 HVP as ~2 gradients; @tab_ops in Appendix B).

== Automatic Partitioning, Sparsity Compression, and Linespots Case Study

@tab_part reports discovered $(d_theta, d_x)$ splits, star-coloring compression ($chi_g / d_x$), Schur detection, $hat(k)$, escalations, and NUTS divergences. On the real-world 47D Linespots Beta GLMM (32 projects vs. 8 languages, 480 observations), $I_theta^("probe")$ misses the smaller 8-language scale $log sigma_("lang")$ on all 3 seeds, whereas $I_theta^("sym")$ recovers all 3 hyperparameters ($log phi, log sigma_("proj"), log sigma_("lang")$) on 3/3 seeds, leaving 44 inner coordinates. Phase-1 probing detects the nested block-arrowhead pattern (20.5% density) and greedy star-colors it with $chi_g = 6$ (4 fixed effects, 1 color for all 8 languages, 1 for all 32 projects), cutting per-Hessian HVPs 7.3x to $1.3 times 10^(-16)$ relative error. Polished INLA runs 2.3x faster than `BlackJAX` NUTS ($11.4 plus.minus 0.7$ s vs. $26.3 plus.minus 3.1$ s; 36.0k unweighted evals vs. 214.6k gradients, ~3.4x in gradient equivalents). However, its accuracy ($0.035 plus.minus 0.007$ Stein mean error, $0.028$ SD error, $hat(k) = -0.04$, 0 escalations) gives no resolvable gain over Nested Gaussian Laplace ($0.038 plus.minus 0.007$ mean, $0.032$ SD, within the 0.0193 reference MCSE) and trails `BlackJAX` NUTS ($0.030$); default Pathfinder fails (1.183 error, $hat(k) = 2.59$).

#figure(
  text(size: 7.8pt)[#set par(leading: 0.44em); #include "../results/tables/tab_partition_diagnostics.typ"],
  caption: [Heuristic partition discovery, Phase-1 star-coloring compression ($chi_g / d_x$), and diagnostics across all seven benchmarks (Pareto $hat(k)$ mean ± SD; NUTS divergences count sampling transitions only).],
) <tab_part>

== Cross-Engine Comparison with Compiled NUTS

On an idle 2-vCPU cloud VM, we compared Polished INLA (joint-gate IMH configuration) against Rust `nutpie` 0.16.11 (BridgeStan 2.9.0) and C++ `CmdStan` 2.40.0 (4 chains, 3 seeds, 400 warmup / 600 sampling) on six models (@tab_colab), after verifying Stan-vs-JAX parity to $<= 9.4 times 10^(-10)$ in log-density and gradient.

#figure(
  text(size: 7.2pt)[#set par(leading: 0.42em); #include "../results/tables/tab_colab_sota_nuts.typ"],
  caption: [Idle 2-vCPU cloud VM cross-engine benchmark (3 seeds; 4 chains, 400/600 for `nutpie` 0.16.11 and `CmdStan` 2.40.0). Compilation reports one-time C++ build time (JIT for Polished INLA is included in sampling time). BridgeStan-vs-JAX parity ($<= 9.4 times 10^(-10)$) held on all six models.],
) <tab_colab>

Once C++ compilation (15.9 to 26.6 s for `CmdStan`; 28.8 to 41.7 s for `nutpie`, amortizable across datasets) is paid, compiled `nutpie` and `CmdStan` sample 5x to 40x faster than JIT-inclusive Polished INLA on all six models (0.18 to 1.96 s on five targets, 19.3/36.9 s on Linespots vs. 4.89 to 44.74 s) with equal or better accuracy on four of six targets. Including one-time C++ compilation (single-shot cold start), Polished INLA is faster on five of six targets including Linespots (44.7 s vs. 56.6 s `nutpie` and 60.1 s `CmdStan`), losing only on Poisson $d = 202$ (35.26 s vs. 17.84 s `CmdStan`, 29.96 s `nutpie`). On centered Eight Schools, both `nutpie` (10.7 divergences, $hat(R) = 1.063$, 0.071 error) and `CmdStan` (32.3 divergences, $hat(R) = 1.048$, 0.077 error) struggle with the funnel, whereas Polished INLA achieves 0.025 error ($hat(k) = -0.53$) plus $log hat(Z)$. On Poisson $d = 202$, compiled `nutpie` (0.017 error) and `CmdStan` (0.037) outperform Polished INLA (0.080 under IMH, $hat(k) = 0.71$). Polished INLA's practical edge over compiled NUTS is thus single-shot cold-start speed on five of six models, divergence-free centered funnels, $log hat(Z)$, and Pareto $hat(k)$ diagnostics.

= Discussion, Limitations, and Conclusion

Polished Black-Box Generalized INLA automates $(theta, x)$ partitioning and inner-Hessian star coloring from an unconstrained log-density alone. Across seven benchmarks up to $d = 202$, star coloring compresses sparse inner Hessians by 4.5x to 100.5x, polishing cuts Poisson GLMM inner-Laplace mean error by 5.5x to 6.4x, and Polished INLA runs 1.9x to 3.5x faster than `BlackJAX` NUTS in JIT-inclusive CPU wall time on six targets using 2.6x to 18.8x fewer unweighted evaluations. At $d = 202$, replacing sticky IMH ($0.080$ error, 25.7 s) with Laplace-preconditioned NUTS escalation cuts mean error 1.86x to $0.043 plus.minus 0.019$ (18.6 s, 60.0k evals, $max hat(R) <= 1.047$).

Five limitations define the method's boundaries. First, *weight degeneracy in $d_x$*: on non-Gaussian conditionals, $log w$ sums $d_x$ Laplace remainders, shrinking Kish ESS (0.17 to 0.39 at $d = 42$; 29 to 184 of 1,536 at $d = 202$, $hat(k) in [0.62, 0.85]$), while polishing is a no-op on Gaussian-conditional targets and yields no resolvable gain on Linespots ($0.035$ vs. $0.038$). Second, *escalation cost and compiled-engine speed*: Laplace-preconditioned NUTS adds ~46k to 51k gradients on escalated seeds (though 1.78x fewer total evals than standalone NUTS), and compiled `nutpie`/`CmdStan` remain 5x to 40x faster once compiled; delayed-acceptance HMC @christen2005delayed @margossian2020embedded or pseudo-marginal MCMC @andrieu2009pseudomarginal are natural next steps. Third, *heuristic tuning and missing baselines*: partition thresholds ($10^(-4)$, 1.5, $k_("max") = 8$, $R = 8$) had no held-out sweep on crossed or random-slope models, and `R-INLA`, `TMB`, `aghq`, and Stan embedded Laplace remain unbenchmarked. Fourth, *outer dimension and multimodality*: Student-$t$ importance quadrature degrades for $d_theta > 8$ and single-mode centering misses isolated modes (requiring multi-start MIS @veach1995mis @cornuet2012amis @elvira2019gmis). Fifth, *dense Cholesky*: factorization remains $O(d_x^3)$ on the materialized matrix; sparse/banded Cholesky is needed for $d_x > 10^4$ spatial GMRFs.

#heading(numbering: none)[AI Assistance Disclosure]

This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.

#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix A: Proofs

*Proof of Theorem 1.* Conditioned on the frozen pilot, $(theta_m, x_m)_(m=1)^M$ are IID from normalized $q(theta, x)$. For any measurable $h$ with $EE_p[|h(Z)|] < infinity$, $EE_q[w(Z) h(Z)] = integral.double (tilde(p)(z)/q(z)) h(z) q(z) dif z = Z \, EE_p[h(Z)]$. The SLLN on numerator ($h = f$) and denominator ($h = 1$) gives $hat(I)_M(f) -> EE_p[f(Z)]$ a.s., with no assumption that $q(x | theta) = p(x | theta, y)$ or $g(theta) = log p(theta, y)$. Under finite second moments, the bivariate CLT and delta method on $(u, v) mapsto u/v$ give asymptotic normality. $square$

*Proof of Theorem 2.* Freezing $q$ makes it conditionally deterministic; by linearity of expectation and one-point marginal law $q$, $EE[hat(Z) | "pilot"] = M^(-1) sum_(m=1)^M EE_q[tilde(p)(z_m)/q(z_m)] = integral.double tilde(p)(z) dif z = Z$. $square$

*Proof of Theorem 3.* When $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is constant in $x$, the quadratic expansion around $x^*(theta)$ is exact: $ell(theta, x) = ell(theta, x^*(theta)) - 1/2 (x - x^*(theta))^top H_(x x)(theta) (x - x^*(theta))$. An unregularized SPD solve gives $nabla_x ell(theta, x_0) = -H_(x x)(theta)(x_0 - x^*(theta))$, proving (i). Integrating $exp(ell(theta, x))$ over $RR^(d_x)$ yields $(2 pi)^(d_x/2) |H_(x x)(theta)|^(-1/2) exp(ell(theta, x^*(theta))) = exp(g(theta))$, proving (ii). Canceling the quadratic form in $ell(theta, x) - log q(x | theta)$ yields $g(theta) = log tilde(p)(theta)$, independent of $x$, proving (iii). $square$

*Proof of Theorem 4.* For $z != z'$, $K(z, z') = q(z') min(1, w(z')/w(z))$, so $p(z) K(z, z') = Z^(-1) q(z) q(z') min(w(z), w(z')) = p(z') K(z', z)$, establishing detailed balance and invariance of $p$. $square$

*Proof of Proposition 1.* Integration by parts gives $EE_p[partial_j ell(Z)] = Z^(-1) integral partial_j tilde(p)(z) dif z = 0$, so $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$. For $cal(N)(mu, "diag"(sigma_j^2))$, $partial_j ell(z) = -(z_j - mu_j)/sigma_j^2$, giving $z_j + sigma_j^2 partial_j ell(z) = mu_j$ identically. $square$

= Appendix B: Implementation, Benchmark Specs, and Operation Counts

*Precision-Cholesky caching and parallel IMH scan.* (i) When sampling $delta = L_(x x)^(-top) z$ from standard normal $z$ (with optional Student-$t$ multiplier $tau_m$), caching $\|z\|_2^2$ in $O(d_x)$ before the triangular solve gives $(x - x^*)^top H_(x x)(x - x^*) = tau_m^2 \|z\|_2^2$ directly, avoiding an $O(d_x^2)$ product $L_(x x)^top delta$ during $log q(x | theta)$ scoring. (ii) When fresh-IID IMH is invoked, all $M$ independent proposals $(z'_m, log w'_m, u_m)$ are evaluated in parallel across deterministic per-index RNG substreams ahead of a single $O(M)$ sequential accept/reject scan, matching sequential chains bit-for-bit.

*Benchmark reference checks and Linespots priors.* (1) Linear-Gaussian ($d = 52$): $x_j ~ cal(N)(mu, tau^2)$, $y_j ~ cal(N)(x_j, 0.8^2)$, $mu ~ cal(N)(0, 2^2)$, $log tau ~ cal(N)(0, 0.7^2)$; refining 80 to 160 GH nodes shifts $log Z^*$ by $5.0 times 10^(-5)$ nats and max standardized mean by $2.6 times 10^(-4)$. (2) Poisson GLMM ($d = 42$): $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.3, 0.5^2)$, $y_j ~ "Poisson"(exp(x_j))$, $-infinity$ for $x_j > 700$; $129 times 129$ on $[-4, 2.5] times [-4, 2]$ vs. $97 times 97$ and $65 times 65$ shifts $|Delta log Z^*| <= 6.4 times 10^(-6)$ nats, max mean $3.6 times 10^(-5)$. (3) Poisson GLMM ($d = 202$): $log sigma ~ cal(N)(-0.5, 0.4^2)$, $129 times 129$ on $[-3.5, 2] times [-3.5, 1.5]$; refinement confirms $|Delta log Z^*| approx 1.10 times 10^(-7)$ nats, max mean $8.41 times 10^(-7)$. (4) Linespots ($d = 47$): logit-link $"Beta"(mu phi, (1 - mu) phi)$ on $N = 480$ positive-fix rows; $beta_0 ~ cal(N)(-1, 1^2)$, $beta_("alg"), beta_("loc"), beta_("fix") ~ cal(N)(0, 0.25^2)$, $log phi ~ cal(N)(log 50, 0.75^2)$, $sigma_("proj"), sigma_("lang") ~ "Weibull"(2, 1)$ on log scale with $+log sigma$ Jacobian; overflow guard sets $-infinity$ outside $|log phi|, |log sigma|, |eta| <= 30$ with $10^(-12)$ Beta shape floor; 4-chain NUTS reference (1,200 + 1,500 steps/chain, 0 divergences, median ESS 3,092.1, max MCSE 0.0282, 53.9 s).

#figure(
  text(size: 7.4pt)[#set par(leading: 0.42em); #include "../results/tables/tab_op_counts.typ"],
  caption: [Separate raw target operation counts (log-density, gradient, HVP) and synchronized cold-start wall times (mean ± SD). NUTS counts warmup + sampling steps plus 4 init gradients; Pathfinder fit evals are uninstrumented.],
) <tab_ops>
