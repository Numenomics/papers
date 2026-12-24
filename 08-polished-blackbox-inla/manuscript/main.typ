#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    A latent Gaussian model can have hundreds of random effects and only a few parameters that govern their joint scale. We use third derivatives of an unnormalized log density to choose which coordinates to integrate out. Two numerical Hessian probes and greedy star coloring reduce the cost of each sparse Hessian from $d_x$ to $chi_g$ Hessian-vector products. We fit a Student-$t$ mixture to the approximate marginal and weight fresh draws against the full joint density. With exact proposal marginals, the mean raw weight is conditionally unbiased for the normalizing constant. The implementation uses clipped scrambled points and reports its logarithm.

    Across seven targets up to $d = 202$, sparse Hessians required 4.5 to 100.5 times fewer products. On two Poisson models, standardized mean error fell by factors of 5.5 to 6.4 relative to nested Gaussian Laplace. The larger model required NUTS on two of three seeds. BlackJAX NUTS had lower mean error on both models and on a 47-dimensional real-data model, where we could not resolve a gain from polishing. On four Gaussian-conditional models the conditional correction cancels. In a separate six-model comparison, compiled NUTS ran faster on every target when we excluded compilation. Charging for one build reversed the ranking on five targets.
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

Hierarchical Bayesian models pair high-dimensional latent effects $x in RR^(d_x)$ with low-dimensional hyperparameters $theta in RR^(d_theta)$ ($d_theta << d_x$), as in multilevel regressions @rubin1981schools, generalized linear mixed models (GLMMs), and Gaussian Markov random fields (GMRFs) @rue2005gmrf. Gradient MCMC samplers such as NUTS @hoffman2014nuts @carpenter2017stan @cabezas2024blackjax explore the full $(d_theta + d_x)$-dimensional joint space and can encounter divergent transitions on hierarchical funnels @neal2003slice @betancourt2015hierarchical. Reparameterization @papaspiliopoulos2007parametrization @gorinova2020autoreparam reduces funnel curvature but still samples all $d_x$ latent coordinates.

Nested Laplace methods instead integrate $x$ out conditionally on $theta$: INLA @rue2009inla @rue2017inla @vanniekerk2023inla @vanniekerk2024lowrank, TMB @skaug2006automatic @kristensen2016tmb, adaptive Gauss-Hermite quadrature (AGHQ) @tierney1986accurate @liu1994gausshermite @stringer2023aghq @bilodeau2024aghq, and Stan embedded Laplace @margossian2020embedded @margossian2023general. In these workflows the user typically specifies the $(theta, x)$ split. Non-Gaussian conditionals or growing $d_x$ @shun1995laplace can introduce inner-Laplace bias in moments and marginal likelihood $Z = integral p(theta, x, y) dif theta dif x$. Classical importance corrections @shephard1997likelihood @durbin1997monte @richard2007efficient @kristensen2016tmb address specific latent models, while hybrid MCMC-INLA @gomezrubio2018mcmcinla and IS-INLA @berild2022isinla correct only an outer subset against the Laplace surrogate. Black-box variational methods like ADVI @kucukelbir2017advi @giordano2018lrvb and Pathfinder @zhang2022pathfinder need no manual split, yet Gaussian path approximations often miss funnel tails, yielding high PSIS Pareto $hat(k)$ @yao2018vi @vehtari2024psis.

Our JAX implementation starts from an unnormalized log-density $ell(z) = log tilde(p)(z)$ on $RR^d$. We use third derivatives to choose the split and a three-point test to identify candidates for a one-step Schur solve. Two sparsity probes and greedy star coloring @coleman1984estimation @gebremedhin2005coloring reduce the cost of evaluating $H_(x x)$. We then freeze a defensive proposal $q(theta, x) = q(theta) q(x | theta)$ @owen2000safe. The weights $w = tilde(p) / q$ target the joint density even when the conditional Gaussian fit is poor. We study how split-half Stein control variates @oates2017control and a switch to Laplace-preconditioned NUTS affect the estimated means.

== Other ways to handle latent blocks

One way to choose the outer integral is to select two coordinates by their Laplace variances and use Gauss–Hermite quadrature. Another is to construct a Schur proposal at the joint mode, using a supplied partition or one estimated by finite differences. In this variant, the funnel and Eight Schools use supplied partitions. The sampler draws fresh independence Metropolis–Hastings (IMH) proposals if the estimated tail index reaches 0.7 or a defined tail fit fails a quality check. It flags $0.5 <= hat(k) < 0.7$ as a warning and skips IMH when the index is undefined. All Polished INLA timings here use the JAX method described below.

When the factor graph is known, we can collect the factors involving a block. If their joint log density is quadratic in that block with positive definite precision, completing the square integrates the block out analytically.

Interior Laplace transport keeps the block in the state. After warmup, the sampler freezes a linear approximation to the conditional mode and uses it to recenter the block. It can then alternate Hamiltonian Monte Carlo with conditional sampling and importance resampling (CSIR). In a CSIR update the current state competes with fresh candidates for resampling. Only the fresh candidates contribute to the unbiased estimate of block evidence. At stationarity the incumbent already follows the conditional target, so including its weight can bias the estimate upward. Proofs mechanized in Lean 4 (`Cascade.Transforms.IltTransport`, `Cascade.Kernels.BlockCsir`, and `Cascade.Transforms.SchurHoisting`) establish the change of variables, invariance for a fixed candidate count, and unbiasedness of the fresh-candidate estimate. They give no guarantee about the numerical partition or tail diagnostics used here.

= Method

Let $p(z) = tilde(p)(z) / Z$ on $RR^d$ have log-density $ell(z) = log tilde(p)(z)$ and normalizing constant $Z = integral exp(ell(z)) dif z$, partitioned as $z = (theta, x)$ with $I_theta union.sq I_x = {1, dots, d}$, $d_theta = |I_theta|$, $d_x = |I_x|$.

== Automatic Curvature-Coupling Partitioning

Perturbing a hyperparameter $theta_i$ (such as $log tau$, $log phi$, or a shared slope) shifts curvature $H(z) = -nabla^2 ell(z)$ across many latent coordinates, whereas conditionally Gaussian $x_j$ have zero pure third derivatives and GLMM random effects alter mainly their own diagonal $H_(j j)$. Starting from an L-BFGS-B point $z_0$ with local scales $s_i = max(H_(i i)(z_0), 10^(-4))^(-1/2)$, $S = "diag"(s)$, we probe at $z_("probe") = z_0 + 0.15 S xi$ ($xi ~ cal(N)(0, I_d)$) using $R = 8$ Rademacher vectors $v_r in {-1, +1}^d$ and quadratic forms $psi_r(z) = (S v_r)^top H(z) (S v_r) = -(S v_r)^top "jvp"(nabla ell, z, S v_r)$. One reverse-mode gradient per probe gives the global coupling score at a cost of $2 R = 16$ HVP equivalents regardless of $d$.
$ c_i^("probe") = sqrt(frac(1, R) sum_(r=1)^R (s_i frac(partial psi_r(z_("probe")), partial z_i))^2). $
Because small-group variance hyperparameters (e.g., 8 languages alongside 32 projects) can be diluted in $c^("probe")$, we also compute the dimensionless diagonal-Hessian sensitivity $M_(j, i) = |s_i (partial H_(j j)(z_0) / partial z_i) \/ H_(j j)(z_0)|$ ($2 d$ HVP equivalents) and symmetric score
$ c_i^("sym") = sqrt(sum_(j != i) M_(j, i)^2 + sum_(j != i) M_(i, j)^2 + M_(i, i)^2), $
capturing outgoing modulation, incoming funnel curvature, and self-curvature. Each selector excludes coordinates with $c_i <= 10^(-4) max_j c_j$ from its own candidate set. If more than $k_("max") = min(8, d - 1)$ exceed that floor, we cut at the largest log-ratio gap $>= log(1.5)$ within $k in {1, dots, k_("max")}$ (keeping the top $k_("max")$ if none). The hyperparameter set is $I_theta = I_theta^("probe") union I_theta^("sym")$ (capped at $k_("max")$ by median-normalized score), falling back to $I_x = emptyset$ if $d <= 2$ or if both $max_j c_j^("probe") < 10^(-6)$ and $max_j c_j^("sym") < 10^(-6)$. Finite probes, curvature floor $10^(-4)$, scale clipping $[10^(-3), 10^2]$, and tie-breaking make discovery a heuristic.

Given $(I_theta, I_x)$, a three-point curvature-constancy test checks $H_(x x)(theta, x) v$ at $x_0$ and $x_0 + delta$ ($delta_j ~ cal(N)(0, max(0.5 s_j, 0.3)^2)$) across $theta in {theta_0, theta_0 + 0.5 bold(1), bold(0)}$. If the maximum relative change is below $10^(-6)$, we enable the Schur-complement fast path (a false positive still yields a valid normalized proposal when finite, though Theorem 3 no longer applies). Partition setup costs $O(d)$ third-order passes plus two dense Hessians.

== Sparsity Detection, Star Coloring, and Conditional Laplace Engine

For any $theta$, let $x^*(theta) = arg max_x ell(theta, x)$ and $H_(x x)(theta) = -nabla^2_(x x) ell(theta, x^*(theta)) = L_(x x)(theta) L_(x x)(theta)^top$. Dense $H_(x x)$ requires $d_x$ HVPs per evaluation, whereas hierarchical Hessians are structurally sparse: diagonal ($chi_* = 1$), arrowhead ($chi_* = 2$), tridiagonal AR(1) ($chi_* = 3$), or nested multi-group GLMMs like Linespots ($chi_* = 6$).

We evaluate dense $H_(x x)$ at $(theta_0, x_0)$ and a perturbed $(theta_1, x_1)$ ($2 d_x$ HVPs once), take the union of nonzeros $|H_(i j)| > 10^(-10) sqrt(|H_(i i) H_(j j)|)$, and run largest-degree-first greedy star coloring @coleman1984estimation @gebremedhin2005coloring into $chi_g$ classes (no bichromatic $P_4$). The greedy count $chi_g$ need not be the minimum $chi_*$. Star coloring enables 1-to-1 gather/scatter recovery of symmetric $H_(x x)$ in $chi_g$ batched HVPs without triangular substitution (as in `TMB`/`CppAD` @kristensen2016tmb). Whenever $d_x >= 4$ and $chi_g < 0.5 d_x$, we freeze this $chi_g$-HVP sparse Hessian (verified to $< 10^(-15)$ relative error vs. dense AD on Linespots, Poisson $d = 202$, and AR(1)). An edge that vanishes at both probes can reappear later and contaminate other recovered entries. We do not repeat dense checks during sampling. A finite SPD factor still defines a normalized proposal, but Theorem 3 then need not apply.

We attempt an unregularized SPD Cholesky factorization of $H_(x x)$, falling back to progressive jitter ($10^(-10)$, $10^(-5)$, eigenvalue floor $10^(-4)$) only on non-finite factors. The conditional Laplace log-marginal is
$ g(theta) = ell(theta, x^*(theta)) + frac(d_x, 2) log(2 pi) - sum_(j=1)^(d_x) log (L_(x x)(theta))_(j j). $
On constant SPD quadratic conditionals, one Newton step from any $x_0$ gives $x^*(theta) = x_0 + H_(x x)(theta)^(-1) nabla_x ell(theta, x_0)$ in $O(d_x^2)$ triangular solves, followed by direct $ell(theta, x^*(theta))$ evaluation. On non-Gaussian conditionals, the $chi_g$-HVP Hessian drives a batched damped Newton solver (128-point chunks, step cap, six backtracking halvings, iteration cap).

== Frozen Defensive Proposal, Polishing, and Laplace-Preconditioned NUTS Escalation

To avoid joint-MAP funnel collapse, we maximize $g(theta)$ via BFGS for $hat(theta)_g$ and compute $H_g = -nabla^2_theta g(hat(theta)_g)$ by central differences ($Sigma_g = H_g^(-1) = L_0 L_0^top$). A single pilot stage of $M_1$ draws (scrambled Sobol QMC @owen1995scrambled for $d_theta <= 32$, else PRNG) from $q_0(theta) = t_5(hat(theta)_g, 1.25^2 Sigma_g)$ weighted by $exp(g - log q_0)$ gives the weighted mean $mu_1$. We blend the pilot covariance with $Sigma_g$ to obtain $L_1 L_1^top$, assigning the pilot weight $alpha_"blend" = "clip"("ESS"/("ESS" + 4 d_theta), 0.25, 0.90)$. We then freeze the defensive Student-$t$ mixture @owen2000safe.
$ q(theta) = 0.70 \, t_7(theta; mu_1, 1.10^2 L_1 L_1^top) + 0.30 \, t_3(theta; hat(theta)_g, 1.60^2 L_0 L_0^top). $
Conditioned on $theta$, $q(x | theta) = cal(N)(x^*(theta), H_(x x)(theta)^(-1))$ on the quadratic fast path, and otherwise
$ q(x | theta) = 0.85 \, cal(N)(x; x^*(theta), H_(x x)(theta)^(-1)) + 0.15 \, t_8(x; x^*(theta), 1.15^2 H_(x x)(theta)^(-1)). $
Both factors are normalized in closed form. Drawing $M$ fresh pairs $(theta_m, x_m) ~ q(theta, x)$ gives joint log-weights
$ log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m), $
the untransformed marginal likelihood $hat(Z) = M^(-1) sum_(m=1)^M w_m$, and PSIS $(tilde(w)_m, hat(k))$ @vehtari2024psis (handling negative, near-zero, and positive $hat(k)$, and returning NaN on ties or small pools). The conditional solver uses the same computed center and factor to draw and score each point, even when Newton iteration stops early. For runs that retain the weighted sample, we reuse $s(z_m) = nabla ell(z_m)$ in a split-half Stein estimate @oates2017control.
$ hat(mu)_j^("Stein") = sum_(m=1)^M tilde(w)_m (z_(m, j) + hat(c)_(j, "fold"(m)) s_j(z_m)), quad hat(c)_(j, f) = hat(beta)_(j, f) hat(sigma)_(j, f)^2, $
with $hat(beta)_(j, f) in [0, 1]$ and $hat(sigma)_(j, f)^2$ fit on the complementary half-sample.

== Diagnostics and fallback

We compute Kish ESS as $1 / sum_m (w_m / sum_i w_i)^2$ before smoothing. For finite $hat(k)$ we switch to MCMC if $hat(k) >= 0.7$ or if $hat(k) >= 0.5$ and $"ESS"/M < 0.05$. The entire interval $0.5 <= hat(k) < 0.7$ warrants caution, including cases with enough ESS to keep the weighted sample. For a generalized Pareto tail the population second moment requires $k < 0.5$. A fitted shape cannot establish this condition. A tied or undersized tail gives an undefined shape and bypasses escalation.

With a latent block, the default fallback draws four starting points with replacement using raw weights. The PSIS-weighted coordinate variances give the diagonal inverse mass matrix. Each NUTS chain adapts its step size for 120 steps and retains $M/4$ draws at the budgets used here. We count the fallback gradients and keep the original $log hat(Z)$. The alternative IMH kernel draws fresh IID candidates from the frozen proposal. If $w = tilde(p)/q$ is unbounded, this kernel loses geometric ergodicity @mengersen1996rates and can stay at a high-weight state for many steps. When $I_x = emptyset$, the code skips the conditional fit and pilot, centers both Student components at $z_0$ and uses IMH for any escalation. Appendix B describes the parallel scan.

#algorithm(title: "Polished Black-Box Generalized INLA")[
  *Input:* Log-density $ell(z)$ on $RR^d$, pilot size $M_1$, sample size $M$.
  1. Find $z_0$ via L-BFGS-B; compute $c^("probe")$ ($R = 8$) and $c^("sym")$; set $I_theta = I_theta^("probe") union I_theta^("sym")$, $I_x = {1, dots, d} without I_theta$.
  2. If $I_x = emptyset$, use the full-dimensional mixture and IMH rule above. Otherwise run the 3-point curvature-constancy test for the quadratic fast path; probe 2-point sparsity and greedy star-color $H_(x x)$ to freeze a $chi_g$-HVP sparse Hessian if $d_x >= 4$ and $chi_g < 0.5 d_x$.
  3. Maximize $g(theta)$ via BFGS for $(hat(theta)_g, Sigma_g)$; run $M_1$ pilot draws to fit and freeze $q(theta)$.
  4. Draw $M$ fresh pairs from $q(theta, x)$ (with $O(d_x)$ pre-solve $\|z\|_2^2$ caching); compute $log w_m = ell(theta_m, x_m) - log q(theta_m, x_m)$, $hat(Z)$, and PSIS $(tilde(w), hat(k))$.
  5. *If* $hat(k) < 0.5$ or ($hat(k) < 0.7$ and $"ESS"/M >= 0.05$) or $hat(k)$ is undefined: return PSIS moments, split-half Stein mean $hat(mu)^("Stein")$, and $log hat(Z)$. *Else*: escalate to 4 Laplace-preconditioned NUTS chains (120-step step-size adaptation, $M/4$ draws/chain), returning chain moments, ESS, $max hat(R)$, and pre-escalation $log hat(Z)$.
]

= Theoretical Guarantees

Assume $0 < Z < infinity$, $q(theta, x) > 0$ wherever $tilde(p)(theta, x) > 0$, and the inner solver $theta mapsto (x^*(theta), L_(x x)(theta))$ is a deterministic measurable map given frozen pilot and sparsity pattern. Proofs appear in Appendix A.

#theorem(title: "Joint Debiasing for Conditionally IID Raw Importance Sampling")[
  Let $q(theta, x) = q(theta) q(x | theta)$ be normalized and frozen before execution, and let $(theta_m, x_m)_(m=1)^M$ be drawn conditionally IID from $q$ with $w_m = tilde(p)(theta_m, x_m) / q(theta_m, x_m)$. For any $p$-integrable $f$, $hat(I)_M(f) = (sum_m w_m f(z_m)) / (sum_m w_m) -> EE_p[f(Z)]$ a.s. as $M -> infinity$ even when the conditional Laplace approximation is inexact. If $EE_q[w(Z)^2(1 + f(Z)^2)] < infinity$, then $sqrt(M)(hat(I)_M(f) - EE_p[f(Z)]) arrow.r^d cal(N)(0, sigma_f^2)$.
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

Theorem 1 concerns raw IID weights. The default sampler clips scrambled Sobol coordinates to $[10^(-12), 1 - 10^(-12)]$, changing the proposal marginals required by Theorem 2. The solver rejects runs with fewer than eight finite log weights. The theorem covers neither selection on successful runs nor $log hat(Z)$, which also incurs Jensen bias. We report across-seed SDs because the IID standard error ignores dependence within a scramble.

Both Stein folds share the same PSIS fit and scramble. Proposition 1 gives a population identity and leaves finite-sample bias from smoothing and self-normalization unresolved. The hard domain guards on the GLMMs also require a separate boundary-flux argument. Theorem 4 gives invariance for fresh IMH proposals. A weighted starting draw need not be stationary. None of these results bounds weight variance as $d_x$ grows or establishes that the probes recover the intended partition.

= Empirical Evaluation

== Benchmarks and Protocol

We ran four methods on CPU in float64 JAX with seeds 0, 1 and 2. The main benchmark uses $M = 1536$ for both Poisson GLMMs and $M = 1024$ elsewhere. The pilot has $M_1 = 128$ for $d <= 50$ and $M_1 = 96$ otherwise. The separate Poisson comparison uses $M_1 = 96$ at both dimensions.

The seven targets are a linear Gaussian hierarchy ($d = 52$, 50 latent effects), two Poisson GLMMs ($d = 42, 202$, 40 and 200 random effects, $log Z^* = -55.9652, -252.0824$), centered and non-centered Eight Schools ($d = 10$) and Bayesian linear regression (BLR, $d = 6$) from PosteriorDB @rubin1981schools @magnusson2025posteriordb, and the Linespots EXAM Beta GLMM ($d = 47$). For Linespots we use a longer BlackJAX NUTS run as the reference ($max hat(R) = 1.0028$, minimum ESS 1,260.9, RMS MCSE 0.0193). Shared sampler errors could favor the NUTS comparison. Appendix B gives priors and reference checks.

All methods sample unconstrained coordinates. We transform PosteriorDB draws to the common constrained scale before scoring and use PSIS means there. Elsewhere we report Stein means unless a chain supplies the estimate. The “Unpolished INLA” rows use nested Gaussian Laplace without the latent corrections in R-INLA @vanniekerk2023inla. BlackJAX NUTS uses four diagonal-mass chains with 500 warmup and 500 retained iterations each. The cloud protocol allocates the same 1,000 iterations as 400 and 600.

The BlackJAX Pathfinder comparison uses eight paths, 30 L-BFGS steps by default and 128 draws per path. Each draw uses its own path density in the denominator. The runner smooths the pooled weights with PSIS before scoring moments. We did not check optimizer convergence or count fit evaluations. The large tail estimates on all seven models, including $hat(k) = 2.52$ on 6D BLR, limit what this configuration tells us about other Pathfinder implementations.

We report RMS standardized mean error, RMS relative SD error and $|log hat(Z) - log Z^*|$. Wall times include JIT compilation as incurred in a shared process. Budgets differ across methods and do not match on accuracy. The totals in @tab_ops add log-density calls, gradients and HVPs with unit weights despite their different costs.

== Main Benchmark Results

The local benchmark in @tab_main uses the $hat(k) >= 0.7$ IMH escalation threshold. On Poisson $d = 202$, only seed 2 switched to IMH, giving mean error 0.059 across seeds. The joint $(hat(k), "ESS")$ rule also switches seed 0 ($hat(k) = 0.659$, ESS fraction 0.0186). With that rule the mean error was 0.080 for IMH and 0.043 for the Laplace-preconditioned NUTS fallback (@tab_poisson_tier2). The change in decisions follows from the escalation rule, even with the same seeds.

#figure(
  text(size: 7.4pt)[#set par(leading: 0.43em); #include "../results/tables/tab_main_benchmark.typ"],
  caption: [Main local benchmark (mean ± SD over three seeds, using the $hat(k) >= 0.7$ IMH threshold). On Poisson $d = 202$, seeds 0 and 1 use Stein means and seed 2 uses IMH. Pathfinder uses component-wise IS with PSIS smoothing. Wall times include XLA JIT as incurred.],
) <tab_main>

#figure(
  image("../results/figures/fig_accuracy_overview.svg", width: 82%),
  caption: [RMS standardized mean error (log scale, mean ± 1 SD). Polished INLA has lower mean error than BlackJAX NUTS on Linear-Gaussian, centered Eight Schools, and BLR (all Gaussian-conditional no-op polishing targets), trails NUTS on Poisson GLMMs and Linespots, and reduces mean error relative to nested Gaussian Laplace on both Poisson GLMMs.],
) <fig_acc>

#figure(
  image("../results/figures/fig_pareto_k.svg", width: 82%),
  caption: [PSIS Pareto $hat(k)$ (mean ± 1 SD). Seed means stay below 0.5 on six of seven targets (Poisson $d = 42$ seed 1 hits 0.542; centered Eight Schools SD 0.72 reflects -1.05, -0.85, +0.30). Poisson $d = 202$ triggers escalation on 2/3 seeds under the joint gate.],
) <fig_k>

*Gaussian conditionals.* All 12 polished runs on the linear Gaussian hierarchy, both Eight Schools parameterizations and BLR used the one-step solve without jitter. The conditional weight cancels by Theorem 3. The remaining error comes from estimating moments with a one- or two-dimensional outer integral and conditional draws. The ratios $chi_g / d_x$ were $1/50$, $1/8$ and $2/9$ on the first three targets. BLR used a dense Hessian ($5/5$).

On the linear Gaussian model, Polished INLA took 2.8 s against 9.6 s for BlackJAX NUTS (3.4×). The unweighted operation counts were 4.9k and 64.5k (13.1×). Mean errors were $0.009 plus.minus 0.002$ and $0.021$, respectively, with $|Delta log Z| = 0.003$ nats for Polished INLA. On centered Eight Schools, NUTS averaged 109.7 divergences and $0.106$ mean error in 7.1 s. Polished INLA gave $0.025$ in 2.1 s (3.3×) with 4.9k operations against 91.6k (18.8×). The two parameterizations gave $log hat(Z)$ near $-32.0063$, agreeing within Monte Carlo error. On non-centered Eight Schools NUTS had lower error (0.022 versus 0.029). On BLR Polished INLA had lower error (0.029 versus 0.057) and took 2.4 s against 4.6 s (1.9×).

*Poisson models.* At $d = 42$ the arrowhead Hessian needed two products instead of 41 (20.5×). Polished INLA used 27.0k operations against 71.5k for NUTS (2.6×) and took $3.8 plus.minus 0.7$ s against $12.5 plus.minus 5.9$ s (3.3×). The mean error fell from 0.252 for nested Gaussian Laplace to 0.044 with joint weights and Stein adjustment (5.8×) and to 0.039 in the separate pilot comparison (6.4×). NUTS gave 0.026. The absolute log evidence error fell from $0.075 plus.minus 0.003$ to $0.047 plus.minus 0.039$ nats (0.030 in @tab_poisson_tier2), but the spread increased. On seed 1 the error rose from 0.079 to 0.085.

At $d = 202$, coloring reduced the product count from 201 to two (100.5×). The joint rule sent seeds 0 and 2 to MCMC. IMH increased the seed 0 error from 0.043 to 0.114. The two IMH runs had minimum ESS 6.2 and 15.1, with maximum split $hat(R)$ of 1.293 and 1.220. Switching to Laplace-preconditioned NUTS reduced seed 0 error to 0.034 (3.35×). The two NUTS runs had minimum ESS 76.0 and 77.5 and maximum split $hat(R)$ of 1.043 and 1.047.

Across three seeds the default gave $0.043 plus.minus 0.019$ mean error, 5.5 times below nested Gaussian Laplace at 0.235. SD error fell from 0.094 for IMH to 0.055. Standalone BlackJAX NUTS was more accurate (0.021) and faster (8.3 s versus 18.6 s), despite a 1.78× higher operation count (106.5k versus 60.0k). Both fallbacks retained $|Delta log Z| = 0.070$ nats. Independent coordinatewise $t_8$ scales gave poor weights ($hat(k) = 3.27$, $|Delta log Z| = 2.22$ nats) even though NUTS supplied all three final means.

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
  caption: [Conditional-proposal and escalation comparison on Poisson GLMM ($d = 42, 202$; 3 seeds, $M_1 = 96, M = 1536$, pre-solve $\|z\|_2^2$ caching). Laplace-preconditioned NUTS cuts $d = 202$ mean $z$-error 1.86x ($0.080 -> 0.043$, 5.5x below Nested Gaussian Laplace) and wall time ($25.7 -> 18.6$ s) when two seeds escalated. ESS averages raw Kish ESS on retained pools and minimum chain ESS on escalations. These measure different quantities.],
) <tab_poisson_tier2>

#figure(
  image("../results/figures/fig_stein_ablation.svg", width: 82%),
  caption: [Nested Gaussian Laplace, PSIS means, Polished INLA with split-half Stein CV, and BlackJAX NUTS against numerical references. The $d = 202$ series share the same IMH mean on seed 2. Stein CV cuts Linear-Gaussian error 4.1x; polishing + Stein cuts Poisson error 5.8x at $d = 42$ and 4.0x at $d = 202$ (2.9x under 2/3-IMH gate).],
) <fig_stein>

In @fig_stein the Stein adjustment reduced linear Gaussian error from 0.036 to 0.009 (4.1×) and Poisson $d = 42$ error from 0.061 to 0.044. Across six targets the local JIT-inclusive times were 1.9 to 3.5 times shorter than for BlackJAX NUTS (2.1 to 11.4 s versus 4.6 to 26.3 s). Unweighted counts differed by factors of 2.6 to 18.8. Counting an HVP as roughly two gradients reduces the ratios on HVP-heavy targets to about 2 to 3.4 (@tab_ops).

== Automatic Partitioning, Sparsity Compression, and Linespots Case Study

The 480 Linespots observations span 32 projects in eight languages. On all three seeds, $I_theta^("probe")$ missed the language scale $log sigma_("lang")$. The symmetric score selected $log phi$, $log sigma_("proj")$ and $log sigma_("lang")$, leaving 44 inner coordinates (@tab_part). The design allows 198 off-diagonal pairs (six among fixed effects, 160 between fixed and random effects, and 32 project–language pairs). Counting both triangles gives 20.5% of all $44^2$ entries, or 20.9% of off-diagonal entries. Four fixed effects used four colors, the languages shared a fifth and the projects a sixth. This reduced HVPs by a factor of 7.3 with relative error $1.3 times 10^(-16)$ against dense differentiation.

Polished INLA took $11.4 plus.minus 0.7$ s against $26.3 plus.minus 3.1$ s for BlackJAX NUTS (2.3×), with 36.0k operations against 214.6k gradients (about 3.4× in gradient equivalents). No seed escalated and mean $hat(k)$ was $-0.04$. The mean error was 0.041 before Stein adjustment and $0.035 plus.minus 0.007$ after it, compared with $0.038 plus.minus 0.007$ for nested Gaussian Laplace. SD errors were 0.028 and 0.032. With reference MCSE 0.0193 we cannot resolve a gain. NUTS gave mean error 0.030 and Pathfinder 1.183 ($hat(k) = 2.59$).

#figure(
  text(size: 7.8pt)[#set par(leading: 0.44em); #include "../results/tables/tab_partition_diagnostics.typ"],
  caption: [Heuristic partition discovery, star-coloring compression ($chi_g / d_x$), and diagnostics across all seven benchmarks (Pareto $hat(k)$ mean ± SD; fallback counts use the $hat(k) >= 0.7$ threshold and NUTS divergences count sampling transitions only).],
) <tab_part>

== Cross-Engine Comparison with Compiled NUTS

On an idle 2-vCPU cloud VM, we compared Polished INLA (joint-gate IMH configuration) against Rust `nutpie` 0.16.11 (BridgeStan 2.9.0) and C++ `CmdStan` 2.40.0 (4 chains, 3 seeds, 400 warmup / 600 sampling) on six models (@tab_colab), after verifying Stan-vs-JAX parity to $<= 9.4 times 10^(-10)$ in log-density and gradient.

#figure(
  text(size: 7.2pt)[#set par(leading: 0.42em); #include "../results/tables/tab_colab_sota_nuts.typ"],
  caption: [Idle 2-vCPU cloud VM cross-engine benchmark (3 seeds; 4 chains, 400/600 for `nutpie` 0.16.11 and `CmdStan` 2.40.0). Compilation reports one-time C++ build time (JIT for Polished INLA is included in sampling time). BridgeStan-vs-JAX parity ($<= 9.4 times 10^(-10)$) held on all six models.],
) <tab_colab>

With the C++ builds cached, both engines ran faster than JIT-inclusive Polished INLA on all six models. On five targets their times ranged from 0.18 to 1.96 s (roughly 14× to 39× faster). On Linespots, nutpie took 19.31 s and CmdStan 36.90 s against 44.74 s, only 2.3× and 1.2× faster. Both engines had lower mean error on four targets. The cloud runs reuse the local seeds. Five targets have identical Polished INLA accuracy results across machines, so they provide no independent replication.

A single build cost 15.9 to 26.6 s for CmdStan and 28.8 to 41.7 s for nutpie. Including that cost put Polished INLA ahead on five targets, including Linespots (44.7 s against 56.6 s and 60.1 s). Poisson $d = 202$ was the exception. CmdStan took 17.84 s and nutpie 29.96 s against 35.26 s for Polished INLA. Their mean errors were 0.037 and 0.017 against 0.080 with IMH ($hat(k) = 0.71$).

On centered Eight Schools, nutpie averaged 10.7 divergences ($hat(R) = 1.063$, error 0.071) and CmdStan 32.3 ($hat(R) = 1.048$, error 0.077). The weighted estimate had error 0.025 ($hat(k) = -0.53$). Divergences are inapplicable to importance sampling.

A separate cloud experiment used the Linespots AUROC response and a Gamma precision prior. Its mean $hat(k)$ was 1.017 and all three runs switched to IMH, with mean ESS 3.3 and mean error 0.6012. That experiment uses a different likelihood and reference from the EXAM analysis here.

= Discussion and limitations

== What the diagnostics missed

We tested the single-chain IMH fallback under the $hat(k) >= 0.7$ rule on 30 adversarial cases. We constructed targets by applying invertible transformations to distributions we could sample exactly. The test included ten three-dimensional multimodal targets, four rotated hierarchical targets in four or five dimensions and 16 iterations of energy-guided fuzzing. For each case we compared the estimates with 20,000 exact reference draws. We used a cutoff of 0.25 for standardized moment error and 0.15 for the total variation distance between estimated and reference mode probabilities, computed by averaging mode responsibilities.

Seven of the 30 cases passed the diagnostics despite exceeding at least one error cutoff. We selected these cases to expose failure mechanisms, so the count does not estimate the failure rate of the current NUTS fallback.

On rotated horseshoe targets, the old rule retained pre-asymptotic estimates in the range $0.5 <= hat(k) < 0.7$. In five dimensions the partition left only one latent coordinate. The fit gave $hat(k) = 0.585$ with ESS 39.6 (3.9% of the pool). The current joint rule would escalate this case, though it still accepts estimates in that range when the ESS fraction reaches 5%.

We accepted IMH runs with acceptance at least 0.20 and ESS at least 30. On heavy-tailed funnels and horseshoes, single chains accepted 31–61% of proposals while remaining in the bulk of the distribution and missing the tails. A unimodal funnel gave acceptance 0.605 and ESS 95.6 despite error 0.347.

A proposal centered on a single marginal optimum can miss a separated mode. On a two-mode target, $hat(k) = 0.608$ and ESS 755.3 accompanied a mode-mass total variation error of 0.270. Even four fallback chains may start in the same basin when they draw from one pool. To check for missing mass, compare tail quantiles and mode occupancy across runs from dispersed starting points.

== Where the method helps

The largest gains over nested Gaussian Laplace occurred on the two Poisson models. Conditional weighting cancels on the four Gaussian cases, and Linespots shows no resolvable gain. As $d_x$ grows, $log w$ accumulates conditional Laplace remainders. Kish ESS fractions ranged from 0.17 to 0.39 at $d = 42$. At $d = 202$ the first two pools had ESS 29 and 184 out of 1,536, and across all seeds $hat(k) in [0.62, 0.85]$. NUTS added about 46k to 51k gradients on each escalated seed. Delayed acceptance @christen2005delayed @margossian2020embedded and pseudo-marginal MCMC @andrieu2009pseudomarginal remain alternatives for future comparisons.

Three seeds at fixed budgets give descriptive error ratios. We have no held-out sweep of the partition thresholds ($10^(-4)$, 1.5, $k_("max") = 8$, $R = 8$), mixture scales or Stein settings. Crossed effects, random slopes and larger outer spaces ($d_theta > 8$) remain untested. The cap can leave nonlinear coordinates inside the latent block. Dispersed proposals could improve coverage of separated modes @veach1995mis @cornuet2012amis @elvira2019gmis. The experiments omit R-INLA, TMB, `aghq` and Stan embedded Laplace.

Star coloring saves Hessian-vector products after setup. We still materialize the matrix and spend $O(d_x^3)$ on dense Cholesky factorization. Spatial GMRFs with $d_x > 10^4$ would need sparse or banded solves. For repeated fits, the compiled NUTS engines had lower sampling times throughout the six-model comparison.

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

*Caching and parallel IMH.* Caching $\|z\|_2^2$ in $O(d_x)$ ahead of $delta = L_(x x)^(-top) z$ gives $(x - x^*)^top H_(x x)(x - x^*) = tau_m^2 \|z\|_2^2$ directly. When IMH runs, all $M$ proposals $(z'_m, log w'_m, u_m)$ evaluate in parallel before an $O(M)$ sequential accept/reject scan.

*Model priors and reference checks.* Both Poisson references use equal weights on endpoint-inclusive outer grids and Gauss–Hermite integration over random effects $x_j ~ cal(N)(mu, sigma^2)$. Both targets restrict $|log sigma| <= 30$. Grid refinements check evidence and means only. (1) Linear-Gaussian ($d = 52$): $x_j ~ cal(N)(mu, tau^2)$, $y_j ~ cal(N)(x_j, 0.8^2)$, $mu ~ cal(N)(0, 2^2)$, $log tau ~ cal(N)(0, 0.7^2)$; 80-to-160 GH shift $5.0 times 10^(-5)$ nats ($log Z^*$), $2.6 times 10^(-4)$ (mean). (2) Poisson ($d = 42$): $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.3, 0.5^2)$, $y_j ~ "Poisson"(exp(x_j))$ ($-infinity$ for $x_j > 700$); $129 times 129$ vs. $97 times 97, 65 times 65$ shift $<= 6.4 times 10^(-6)$ nats, $3.6 times 10^(-5)$ mean. (3) Poisson ($d = 202$): $log sigma ~ cal(N)(-0.5, 0.4^2)$, $129 times 129$ shift $1.10 times 10^(-7)$ nats, $8.41 times 10^(-7)$ mean. (4) PosteriorDB Eight Schools ($d = 10$) and BLR ($d = 6$) omit half-Cauchy/half-Normal $+log 2$ constants. (5) Linespots ($d = 47$): logit-link $"Beta"(mu phi, (1 - mu) phi)$ on $N = 480$ rows; $beta_0 ~ cal(N)(-1, 1^2)$, $beta_("alg"), beta_("loc"), beta_("fix") ~ cal(N)(0, 0.25^2)$, $log phi ~ cal(N)(log 50, 0.75^2)$, $sigma_("proj"), sigma_("lang") ~ "Weibull"(2, 1)$ (+log Jacobian), $|log phi|, |log sigma|, |eta| <= 30$, $10^(-12)$ shape floor; 4-chain NUTS ref (1,200 + 1,500 steps, median ESS 3,092.1, max MCSE 0.0282, 53.9 s).

#figure(
  text(size: 7.4pt)[#set par(leading: 0.42em); #include "../results/tables/tab_op_counts.typ"],
  caption: [Raw target operation counts (`logp`, `grad`, `HVP`) and JIT-inclusive times (mean ± SD). Pathfinder fit evaluations are uninstrumented.],
) <tab_ops>
