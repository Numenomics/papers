#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Integrated Nested Laplace Approximations (INLA) and adaptive Gauss-Hermite quadrature speed up hierarchical Bayesian inference by marginalizing latent blocks $x$ given low-dimensional hyperparameters $theta$. Existing implementations require users to declare the $(theta, x)$ split in a specialized modeling language, and finite-sample Laplace error in $p(x | theta, y)$ can bias moments and marginal likelihoods. We present Polished Black-Box Generalized INLA, a JAX algorithm taking only an unnormalized log-density $log tilde(p)(z)$ and its automatic derivatives. First, a third-order curvature-coupling heuristic separates $theta$ from $x$ and activates a one-step Schur-complement fast path when $p(x | theta, y)$ appears quadratic. Second, Phase 1 probes inner Hessian sparsity at two points and applies greedy star coloring to compress symmetric Hessian evaluation from $d_x$ Hessian-vector products to $chi_g$ colors when $chi_g < 0.5 d_x$, then freezes a defensive Student-$t$ mixture $q(theta)$ and conditional proposal $q(x | theta)$. Third, joint importance weights $w = tilde(p)(theta, x) / q(theta, x)$ remove inner-Laplace and outer-quadrature bias in expectation, yielding unbiased untransformed marginal likelihoods $hat(Z)$ under IID or unclipped QMC marginals, split-half Stein control variates, PSIS $hat(k)$ diagnostics, and a Laplace-preconditioned NUTS escalation when the $hat(k)$/ESS gate triggers.

    Across seven benchmarks up to $d = 202$, star coloring compresses inner Hessians by `4.5×` to `100.5×` on six sparse targets. Under JIT-inclusive local CPU timings, Polished INLA finishes `1.9×` to `3.5×` faster than BlackJAX NUTS on six targets using `2.6×` to `18.8×` fewer unweighted evaluations. However, polishing is a no-op on the four Gaussian-conditional targets, gives no resolvable gain on the 47D real-data Linespots GLMM (`0.035 ± 0.007` vs. `0.038 ± 0.007`), and trails standalone NUTS in accuracy on the non-Gaussian targets. On local reruns of the two Poisson GLMMs with the released code, Polished INLA achieves `0.039 ± 0.007` mean $z$-error at $d = 42$ (`0.030` nats $|Delta log Z|$, `0/3` escalations). At $d = 202$, weight variance triggers escalation on `2/3` seeds (`k-hat = 0.71`): whereas legacy independence Metropolis-Hastings (IMH) degraded mean $z$-error to `0.080 ± 0.044` (seed 0: `0.114`, min ESS `6.2`, $hat(R) = 1.29$), replacing it with Laplace-preconditioned NUTS escalation cuts mean $z$-error `1.86×` to `0.043 ± 0.019` (seed 0: `0.034`, min ESS `76.0`, $hat(R) = 1.04$) in `18.6s` (faster than IMH's `25.7s`) using `60.0k` evaluations (`1.78×` fewer than standalone NUTS). In a cross-engine comparison, compiled `nutpie` and `CmdStan` sample `5×` to `40×` faster than JIT-inclusive Polished INLA once compiled.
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

= Introduction

Hierarchical Bayesian models pair a high-dimensional vector of latent effects $x in RR^(d_x)$ with a low-dimensional vector of hyperparameters $theta in RR^(d_theta)$, where $d_theta << d_x$.
Examples include multilevel regressions @rubin1981schools, generalized linear mixed models (GLMMs), and Gaussian Markov random fields (GMRFs) @rue2005gmrf.
General-purpose gradient MCMC samplers such as the No-U-Turn Sampler (NUTS) @hoffman2014nuts @carpenter2017stan @cabezas2024blackjax explore the full $(d_theta + d_x)$-dimensional joint space and frequently suffer divergent transitions on hierarchical funnels @neal2003slice @betancourt2015hierarchical.
Reparameterization @papaspiliopoulos2007parametrization @gorinova2020autoreparam reduces funnel curvature, yet still requires MCMC to sample all $d_x$ latent coordinates.

Nested Laplace methods take a different route by integrating $x$ out conditionally on $theta$.
INLA @rue2009inla @rue2017inla @vanniekerk2023inla @vanniekerk2024lowrank, Template Model Builder (TMB) @skaug2006automatic @kristensen2016tmb, adaptive Gauss-Hermite quadrature (AGHQ) @tierney1986accurate @liu1994gausshermite @stringer2023aghq @bilodeau2024aghq, and embedded Laplace in Stan @margossian2020embedded @margossian2023general all exploit this structure.
Two limitations block their use as general black-box solvers.
First, every existing INLA, TMB, AGHQ, and embedded Laplace implementation requires the user to declare which parameters belong to $theta$ and which belong to $x$, often within a restricted GMRF or latent-Gaussian domain-specific language.
Second, when $p(x | theta, y)$ is skewed or $d_x$ grows with sample size @shun1995laplace, the inner Laplace approximation introduces bias in both latent moments and the marginal likelihood $Z = integral p(theta, x, y) dif theta dif x$. While importance-sampling corrections of Gaussian or Laplace latent approximations have a long history in state-space and random-effects models @shephard1997likelihood @durbin1997monte @richard2007efficient @kristensen2016tmb, hybrid MCMC-INLA @gomezrubio2018mcmcinla and IS-INLA @berild2022isinla correct only an outer parameter subset against the Laplace surrogate rather than weighting the full joint space.

Fast black-box variational methods such as ADVI @kucukelbir2017advi @giordano2018lrvb and Multi-Path Pathfinder @zhang2022pathfinder require no manual split, yet Gaussian approximations along optimization paths can miss hierarchical funnel tails, yielding high PSIS Pareto $hat(k)$ @yao2018vi @vehtari2024psis and low effective sample sizes when poorly tuned or initialized.

We combine automatic latent-block marginalization with joint importance polishing in a black-box JAX algorithm that takes only an unnormalized log-density $ell(z) = log tilde(p)(z)$ on $RR^d$.
The algorithm has four components.
First, a third-order Hessian coupling heuristic combines global Rademacher quadratic-form probes with per-coordinate symmetric diagonal-Hessian sensitivity to identify both large-group and small-group hyperparameters $theta$, followed by a randomized three-point curvature-constancy check that activates an unregularized one-step Schur-complement fast path when $p(x | theta, y)$ appears quadratic in $x$.
Second, in Phase 1, a two-point structural sparsity probe and greedy star coloring @coleman1984estimation @gebremedhin2005coloring reduce symmetric $H_(x x)$ evaluation from $d_x$ HVPs to $chi_g$ HVPs whenever $chi_g < 0.5 d_x$, enabling a batched damped Newton mode finder up to $d = 202$.
Third, after maximizing the Laplace-integrated marginal $g(theta)$, a two-stage adaptive scheme constructs and freezes a normalized defensive Student-$t$ mixture $q(theta)$ @owen2000safe with a closed-form normalized conditional mixture $q(x | theta)$.
Fourth, evaluating joint importance weights $w(theta, x) = tilde(p)(theta, x) / q(theta, x)$ removes outer quadrature error and inner Laplace bias in expectation, yields conditionally unbiased untransformed marginal likelihoods $hat(Z)$, reduces empirical moment error via split-half Stein control variates @oates2017control, and triggers an independence Metropolis-Hastings (IMH) fallback with fresh IID proposals under a joint $hat(k)$ and ESS gate.
We evaluate this pipeline against a plain nested Gaussian Laplace baseline (termed `Unpolished INLA` in archived tables, distinct from R-INLA's simplified-Laplace and variational corrections @vanniekerk2023inla), BlackJAX NUTS, and BlackJAX 8-path component-wise Pathfinder across seven targets up to $d = 202$, plus a cross-engine comparison against compiled `nutpie` and `CmdStan` (noting that R-INLA, TMB, `aghq`, and Stan embedded Laplace are not benchmarked here).

= Method

Let $p(z) = tilde(p)(z) / Z$ be a target posterior on $RR^d$ with unnormalized log-density $ell(z) = log tilde(p)(z)$ and unknown normalizing constant $Z = integral exp(ell(z)) dif z$.
We write a coordinate partition as $z = (theta, x)$ with index sets $I_theta union.sq I_x = {1, dots, d}$, $d_theta = |I_theta|$, and $d_x = |I_x|$.

== Automatic Curvature-Coupling Partitioning

In a hierarchical model, perturbing a hyperparameter $theta_i$ (such as a log scale $log tau$, a dispersion parameter $log phi$, or a globally shared regression slope) changes the local curvature $H(z) = -nabla^2 ell(z)$ across many latent coordinates.
By contrast, perturbing a conditionally Gaussian latent variable $x_j$ produces zero third-order curvature change, while perturbing a random effect in a non-Gaussian GLMM alters only its own diagonal entry $H_(j j)$.

To detect this coupling without user annotations, we first locate an interior reference point $z_0$ using L-BFGS-B and compute local coordinate scales $s_i = max(H_(i i)(z_0), 10^(-4))^(-1/2)$, $S = "diag"(s_1, dots, s_d)$.
At a mildly nudged point $z_("probe") = z_0 + 0.15 S xi$ ($xi ~ cal(N)(0, I_d)$), we draw $R = 8$ Rademacher probes $v_r in {-1, +1}^d$ and define the scalar quadratic form
$ psi_r(z) = (S v_r)^top H(z) (S v_r) = -(S v_r)^top "jvp"(nabla ell, z, S v_r). $
One reverse-mode gradient pass of $psi_r$ yields all $d$ directional curvature derivatives simultaneously.
We define the global curvature-coupling score for coordinate $i$ as
$ c_i^("probe") = sqrt(frac(1, R) sum_(r=1)^R (s_i frac(partial psi_r(z_("probe")), partial z_i))^2), $
costing $2 R = 16$ HVP-equivalent passes regardless of $d$.
In multi-group hierarchies where a secondary variance hyperparameter governs a small subset of latent effects (for example, 8 language intercepts alongside 32 project intercepts), its global quadratic-form score can be diluted by the remaining coordinates.
To capture small-group and self-curved hyperparameters without losing global cross-coupling sensitivity, we also compute the dimensionless diagonal-Hessian sensitivity matrix at $z_0$,
$ M_(j, i) = lr(|s_i frac(partial H_(j j)(z_0), partial z_i) \/ H_(j j)(z_0)|), $
via $d$ reverse-over-forward passes ($2 d$ HVP equivalents, comparable to two Hessian evaluations), and define the per-coordinate symmetric curvature score
$ c_i^("sym") = sqrt(sum_(j != i) M_(j, i)^2 + sum_(j != i) M_(i, j)^2 + M_(i, i)^2). $
The three terms capture outgoing curvature modulation onto other coordinates, incoming funnel curvature from latent groups, and local self-curvature non-Gaussianity, respectively.
In idealized arithmetic without floors, clipping, or probe randomness, the dimensionless forms of $c^("probe")$ and $c^("sym")$ are equivariant to coordinate permutations and diagonal rescalings; in practice, the finite Rademacher probe draw, diagonal curvature floor $10^(-4)$, scale clipping $[10^(-3), 10^2]$, unscaled shift, and cap tie-breaking make partition discovery a heuristic.
Note also that conditional Gaussianity eliminates pure third derivatives in $x$, whereas mixed third derivatives (such as $partial H_(x x) / partial theta$) remain large for variance hyperparameters.
For each score vector, we select high-coupling coordinates by sorting in descending order $c_(pi(1)) >= dots >= c_(pi(d))$: coordinates with $c_i <= 10^(-4) max_j c_j$ are assigned to $x$. If more than $k_("max") = 8$ coordinates exceed that threshold, we place the cut at the largest log-ratio gap $log(c_(pi(k)) / c_(pi(k+1))) >= log(1.5)$ within $k in {1, dots, k_("max")}$; if no gap reaches $log(1.5)$ (as occurs on non-Gaussian GLMMs where every latent coordinate exceeds $10^(-4)$), the selector keeps the top $k_("max") = 8$ coordinates.
The final hyperparameter set is the union $I_theta = I_theta^("probe") union I_theta^("sym")$ (capped at $k_("max")$ by median-normalized score if needed), and we archive both $I_theta^("probe")$ and $I_theta^("sym")$ separately for diagnostics.
If $(max_j c_j^("probe") < 10^(-6) "and" max_j c_j^("sym") < 10^(-6)) "or" d <= 2$, the algorithm falls back to $I_theta = {1, dots, d}$ and $I_x = emptyset$.

Once $(I_theta, I_x)$ is chosen, we apply a heuristic three-point curvature-constancy test for whether $p(x | theta, y)$ is quadratic in $x$: we evaluate the conditional Hessian-vector product $H_(x x)(theta, x) v$ at $x_0$ and $x_0 + delta$ along one random direction $v$ and displacement $delta_j ~ cal(N)(0, max(0.5 s_j, 0.3)^2)$ at each of three hyperparameter points $theta in {theta_0, theta_0 + 0.5 bold(1), bold(0)}$.
Testing at shifted and zero hyperparameters helps prevent funnel-neck prior precision from masking non-Gaussian likelihood curvature, though evaluating at $theta = 0$ breaks reparameterization invariance and finite-point probes cannot rule out non-quadraticity vanishing on those three hyperplanes.
If the maximum relative change is below $10^(-6)$, the algorithm enables the Schur-complement fast path; even in the event of a false positive, the resulting Gaussian conditional still defines a valid normalized proposal for joint importance sampling when finite, though its zero-variance and exact-marginal claims no longer apply. Together, partition discovery and sparsity probing incur a fixed Phase-0 setup cost of $O(d)$ third-order passes plus two dense Hessians before any sparse compression takes effect.

== Automatic Sparsity Detection, Star Coloring, and Conditional Laplace Engine

For any $theta in RR^(d_theta)$, let $x^*(theta) = arg max_x ell(theta, x)$ and $H_(x x)(theta) = -nabla^2_(x x) ell(theta, x^*(theta))$ with lower Cholesky factor $L_(x x)(theta)$ ($H_(x x) = L_(x x) L_(x x)^top$).
Computing a dense $d_x times d_x$ inner Hessian via reverse-over-forward AD requires $d_x$ Hessian-vector products per evaluation, which becomes a bottleneck on multi-group GLMMs ($d_x = 44$ on Linespots) and high-dimensional hierarchies ($d_x = 201$).
Yet hierarchical inner Hessians are structurally sparse: independent random effects are diagonal (star chromatic number $chi_* = 1$), random effects with a shared intercept form an arrowhead graph ($chi_* = 2$), 1D AR(1) GMRFs are tridiagonal ($chi_* = 3$), and nested multi-group GLMMs such as Linespots (4 fixed effects, 8 language intercepts, 32 project intercepts) have $chi_* = 6$.

In Phase 1, before proposal construction and polishing, we evaluate the dense $H_(x x)$ at $(theta_0, x_0)$ and at a second randomly perturbed point $(theta_1, x_1)$ (costing $2 d_x$ HVPs once), and form the symmetrized structural adjacency graph from the union of nonzeros exceeding $|H_(i j)| > 10^(-10) sqrt(|H_(i i) H_(j j)|)$ so accidental zeros at a single point do not drop a structural edge.
We then run largest-degree-first greedy star coloring @coleman1984estimation @gebremedhin2005coloring, which partitions $\{1, dots, d_x\}$ into $chi_g$ greedy color classes $C_1, dots, C_(chi_g)$ such that every two-colored induced subgraph is a collection of stars (no bichromatic $P_4$). (On our seven benchmarks, $chi_g = chi_*$, though greedy coloring can exceed $chi_*$ on general graphs.)
Under a star coloring, every diagonal entry satisfies $H_(i i) = (H V)_(i, c(i))$ and every off-diagonal edge $(i, j)$ has at least one endpoint with a unique neighbor of the other's color, permitting 1-to-1 vectorized gather/scatter recovery of the symmetric matrix $H_(x x)$ in $chi_g$ HVPs via `jax.vmap(hvp)(V)` without triangular substitution (a sparse-AD strategy also used in TMB and CppAD @kristensen2016tmb).
Whenever $d_x >= 4$ and $chi_g < 0.5 d_x$, we activate this frozen $chi_g$-HVP sparse Hessian (verified to match dense `jax.hessian` to $< 10^(-15)$ relative error at the test point on Linespots, Poisson $d = 202$, and AR(1) GMRFs); otherwise we retain dense AD.
Because the coloring is frozen before sampling and used identically for sampling and density evaluation, any finite SPD matrix still defines a valid importance proposal $q(x | theta)$; however, if a nonzero off-diagonal entry is thresholded out, compressed recovery aliases that missing value into other entries including diagonals, so $g(theta)$ is no longer the Laplace marginal and Theorem 3 does not apply.

To preserve the quadratic-conditional structure on positive-definite Hessians, we first attempt an unregularized SPD Cholesky factorization of $H_(x x)$; only when that fails (non-finite factor) do we fall back to a progressive jitter ladder ($10^(-10)$, $10^(-5)$, then eigenvalue floor $10^(-4)$) and increment a logged `jitter_count` flag.
The conditional Laplace log-marginal is
$ g(theta) = ell(theta, x^*(theta)) + frac(d_x, 2) log(2 pi) - sum_(j=1)^(d_x) log (L_(x x)(theta))_(j j). $
When $H_(x x)(theta)$ is constant in $x$ and SPD without jitter, one Newton step from any $x_0$ gives $x^*(theta) = x_0 + H_(x x)(theta)^(-1) nabla_x ell(theta, x_0)$ using $O(d_x^2)$ triangular solves (`scipy.linalg.solve_triangular`), followed by direct evaluation of $ell(theta, x^*(theta))$ to avoid catastrophic cancellation in steep funnel necks.
For non-Gaussian conditionals, the $chi_g$-HVP sparse Hessian enables a batched damped Newton solver over fixed-size chunks (`chunk_size = 128`, padding only the tail chunk to avoid XLA recompilation) with a step cap, six backtracking halvings, and an iteration limit; unconverged solves are not separately tallied.

== Marginal Mode and Frozen Defensive Joint Proposal

Optimizing the joint log-density $ell(theta, x)$ collapses onto the narrow neck of hierarchical funnels.
We instead maximize the marginalized objective $g(theta)$ via BFGS to obtain the marginal mode $hat(theta)_g$ and compute the local Hessian $H_g = -nabla^2_theta g(hat(theta)_g)$ by vectorized central differences, yielding $Sigma_g = H_g^(-1)$ with Cholesky factor $L_0$.

To construct a heavy-tailed outer proposal without adaptive bias, we run a single pilot stage of $M_1$ draws (using scrambled Sobol QMC @owen1995scrambled when $d_theta <= 32$ and PRNG draws otherwise) from $q_0(theta) = t_5(hat(theta)_g, 1.25^2 Sigma_g)$, compute importance weights proportional to $exp(g(theta_m) - log q_0(theta_m))$, and form a blended empirical mean $mu_1$ and Cholesky scale $L_1$ using weight $alpha_"blend" = "clip"("ESS" / ("ESS" + 4 d_theta), 0.25, 0.90)$.
We then freeze a two-component defensive Student-$t$ mixture @owen2000safe:
$ q(theta) = 0.70 \, t_7(theta; mu_1, 1.10^2 L_1 L_1^top) + 0.30 \, t_3(theta; hat(theta)_g, 1.60^2 L_0 L_0^top). $
Conditioned on $theta$, the proposal $q(x | theta)$ is $cal(N)(x^*(theta), H_(x x)(theta)^(-1))$ on the quadratic fast path, and otherwise the closed-form defensive mixture
$ q(x | theta) = (1 - alpha) cal(N)(x; x^*(theta), H_(x x)(theta)^(-1)) + alpha \, t_(nu_x)(x; x^*(theta), c_x^2 H_(x x)(theta)^(-1)), $
with $alpha = 0.15$, $nu_x = 8$, and $c_x = 1.15$.
Both $q(theta)$ and $q(x | theta)$ have closed-form normalized densities, so $log q(theta, x) = log q(theta) + log q(x | theta)$ requires no unknown normalizing constants.

== Joint Polishing, Stein Control Variates, and Laplace-Preconditioned NUTS Escalation

Drawing $M$ fresh samples $(theta_m, x_m) ~ q(theta, x)$ from the frozen proposal, we evaluate joint log-importance weights
$ log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m). $
Legitimate zero target density ($ell(z_m) = -infinity$) maps to $log w_m = -infinity$ ($w_m = 0$), whereas non-finite proposal draws/densities or `NaN`/$+infinity$ weight ratios raise an error.
This yields the untransformed marginal likelihood estimator $hat(Z) = M^(-1) sum_(m=1)^M exp(log w_m)$ and PSIS Pareto tail index $hat(k)$ with smoothed normalized weights $tilde(w)_m$ @vehtari2024psis.
Our `psis_smooth` routine applies GPD order-statistic quantiles across all finite fitted shapes $hat(k)$ (negative, near-zero via $-hat(sigma) log(1 - u)$ for $|hat(k)| < 10^(-6)$, and positive), and reports `NaN` rather than `0.0` when the sample is too small or upper-tail excesses are tied.
We distinguish the population finite-variance threshold ($k < 0.5$ for an ordinary GPD tail) from the Vehtari et al. (2024) empirical diagnostic gate ($hat(k) < 0.7$); no finite sample certifies finite variance or rules out unsampled heavy tails.
Because $log w_m$ uses the joint log-density $ell(theta_m, x_m)$ rather than the Laplace surrogate $g(theta_m)$, it removes outer quadrature error and inner conditional Laplace bias in expectation.

When the diagnostic pool passes the importance-sampling gate, we compute posterior moments using $tilde(w)_m$ and apply a split-half cross-fitted Stein control variate @oates2017control reusing the target score $s(z_m) = nabla ell(z_m)$:
$ hat(mu)_j^("Stein") = sum_(m=1)^M tilde(w)_m (z_(m, j) + hat(c)_(j, "fold"(m)) s_j(z_m)), quad hat(c)_(j, f) = hat(beta)_(j, f) hat(sigma)_(j, f)^2, $
where the multiplier $hat(c)_(j, f)$ (both the variance scale $hat(sigma)_(j, f)^2$ and the clipped damping coefficient $hat(beta)_(j, f) in [0, 1]$) is fit on the complementary half-sample (noting that $tilde(w)_m$ is smoothed once across the full draw pool before slicing, and that QMC halves share scrambled randomness).

To guard against low-ESS heavy-tailed targets whenever $hat(k) >= 0.7$ or ($hat(k) >= 0.5$ and $"ESS" / M < 0.05$), an earlier revision of the algorithm fell back to four fresh-IID independence Metropolis-Hastings (IMH) chains using the same proposal $q$. However, by @mengersen1996rates, IMH is uniformly ergodic only when $w = tilde(p) / q$ is bounded; when $w$ is unbounded (precisely the regime flagged by large $hat(k)$), IMH loses geometric ergodicity, sticks at high-weight states, and degraded `Poisson GLMM (d=202)` seed 0 from `0.043` to `0.114` (min ESS `6.2`, $hat(R) = 1.29$). Our released default therefore replaces sticky IMH with a *Laplace-preconditioned NUTS escalation*: four parallel NUTS chains warm-started from weighted draws of the diagnostic pool, preconditioned with the diagonal inverse mass matrix estimated from the Laplace/IS pool, running a short 120-step dual-averaging step-size adaptation followed by $M / 4$ sampling steps per chain (preserving the pre-escalation IS $log hat(Z)$ separately and metering all escalation gradients into `grad_evals`). We retain the fresh-IID IMH path as an explicit ablation option (`fallback_mode = "imh"`).

*Implementation remark (precision-Cholesky caching and parallel IMH scan).* Two systems optimizations backported from the companion Rust core (`polished_inla.rs`) eliminate avoidable overhead during proposal scoring and optional IMH polishing: (i) when drawing $delta = L_(x x)^(-top) z$ from a standard normal $z$ (with optional Student-$t$ multiplier $tau_m$), caching the squared norm $\|z\|_2^2$ in $O(d_x)$ time *before* the triangular solve yields the exact Mahalanobis quadratic form $(x - x^*)^top H_(x x) (x - x^*) = tau_m^2 \|z\|_2^2$ directly, eliminating the $O(d_x^2)$ matrix-vector product $L_(x x)^top delta$ when scoring $log q(x | theta)$; and (ii) whenever the optional fresh-IID IMH polish is invoked, all $M$ independent proposals $(z'_m, log w'_m, u_m)$ can be evaluated embarrassingly in parallel across deterministic per-index RNG substreams ahead of a single $O(M)$ sequential accept/reject scan, guaranteeing bit-identical chains relative to sequential execution.

#algorithm(title: "Polished Black-Box Generalized INLA")[
  *Input:* Unnormalized log-density $ell(z)$ on $RR^d$, pilot size $M_1$, sample size $M$.
  1. Find interior point $z_0$ via L-BFGS-B; compute global probe scores $c^("probe")$ ($R = 8$) and diagonal-Hessian scores $c^("sym")$, and set $I_theta = I_theta^("probe") union I_theta^("sym")$, $I_x = {1, dots, d} without I_theta$.
  2. Run the heuristic three-point curvature-constancy test on $H_(x x)(theta, x)$ to set `is_quadratic_x`, and probe the two-point sparsity pattern + greedy star coloring of $H_(x x)$ to freeze a $chi_g$-HVP sparse Hessian whenever $d_x >= 4$ and $chi_g < 0.5 d_x$.
  3. Maximize $g(theta)$ via BFGS to obtain $(hat(theta)_g, Sigma_g)$; run $M_1$ pilot draws to fit and freeze $q(theta)$.
  4. Draw $M$ fresh pairs $theta_m ~ q(theta)$, $x_m ~ q(x | theta_m)$ (using $O(d_x)$ pre-solve $\|z\|_2^2$ caching); compute joint weights $log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m)$.
  5. Compute $hat(Z) = M^(-1) sum_m w_m$ and PSIS $(tilde(w), hat(k))$.
  6. *If* $hat(k) < 0.5$ or ($hat(k) < 0.7$ and $"ESS"/M >= 0.05$) or $hat(k)$ is tied: return PSIS moments, split-half Stein mean $hat(mu)^("Stein")$, and $log hat(Z)$.
     *Else*: escalate to 4 Laplace-preconditioned NUTS chains warm-started from weighted diagnostic-pool draws (using the IS-pool diagonal inverse mass matrix and 120-step step-size adaptation), returning chain moments, autocorrelation ESS, `max_rhat`, and pre-escalation $log hat(Z)$.
]

= Theoretical Guarantees

We establish five mathematical properties of the algorithm under explicit sampling-law hypotheses and summarize how execution choices relate to each guarantee in @sec:scope.
Throughout, assume $tilde(p)$ is integrable ($0 < Z < infinity$), $q(theta, x) > 0$ wherever $tilde(p)(theta, x) > 0$, and the inner solver maps $theta mapsto (x^*(theta), L_(x x)(theta))$ are deterministic measurable functions of $theta$ given the frozen Phase-1 state (including the damped Newton step cap, six backtracking halvings, and iteration limit).

#theorem(title: "Joint Debiasing for Conditionally IID Raw Importance Sampling")[
  Let $q(theta, x) = q(theta) q(x | theta)$ be a normalized joint density frozen prior to the execution stage with $q(theta, x) > 0$ wherever $tilde(p)(theta, x) > 0$, and let $(theta_m, x_m)_(m=1)^M$ be drawn *conditionally IID* from $q(theta, x)$ given the pilot, with raw weights $w_m = tilde(p)(theta_m, x_m) / q(theta_m, x_m)$.
  For any $p$-integrable function $f: RR^d -> RR$, the raw self-normalized estimator $hat(I)_M(f) = (sum_(m=1)^M w_m f(z_m)) / (sum_(m=1)^M w_m)$ converges almost surely to $EE_p[f(Z)]$ as $M -> infinity$, with zero residual inner-Laplace or outer-quadrature bias.
  If $EE_q[w(Z)^2 (1 + f(Z)^2)] < infinity$, then $sqrt(M)(hat(I)_M(f) - EE_p[f(Z)]) arrow.r^d cal(N)(0, sigma_f^2)$.
]
#proof[
  Conditioned on the frozen pilot, $(theta_m, x_m)_(m=1)^M$ are IID with normalized density $q(theta, x)$.
  For any measurable $h$ with $EE_p[|h(Z)|] < infinity$,
  $ EE_q[w(Z) h(Z)] = integral.double frac(tilde(p)(theta, x), q(theta, x)) h(theta, x) q(theta, x) dif theta dif x = Z \, EE_p[h(Z)]. $
  Applying the strong law of large numbers to both numerator ($h = f$) and denominator ($h = 1$) gives $hat(I)_M(f) -> (Z EE_p[f]) / Z = EE_p[f]$ almost surely.
  Under finite second moments, the bivariate IID CLT and the delta method applied to $(u, v) mapsto u / v$ at $(Z EE_p[f], Z)$ yield asymptotic normality.
  No assumption is made that $q(x | theta) = p(x | theta, y)$ or that $g(theta) = log p(theta, y)$.
]

#theorem(title: "Conditional Finite-Sample Unbiasedness of Untransformed Marginal Likelihood")[
  Let $q(theta, x)$ be frozen after the pilot stage and let $(theta_m, x_m)_(m=1)^M$ have one-point marginal distribution $q(theta, x)$ conditional on the pilot (e.g., IID draws, or ideal unclipped scrambled Sobol QMC with multinomial component counts @owen1995scrambled).
  Then the *untransformed* raw estimator $hat(Z) = M^(-1) sum_(m=1)^M w(theta_m, x_m)$ satisfies $EE[hat(Z) | "pilot"] = Z$ identically for every finite $M >= 1$.
]
#proof[
  By linearity of expectation and the one-point marginal law $q$,
  $ EE[hat(Z) | "pilot"] = frac(1, M) sum_(m=1)^M EE_q[frac(tilde(p)(theta_m, x_m), q(theta_m, x_m))] = integral.double tilde(p)(theta, x) dif theta dif x = Z. $
  Freezing $q$ after the pilot stage makes $q$ conditionally deterministic during execution, preventing adaptive importance sampling bias.
]

#theorem(title: "Schur-Complement Reduction for Constant SPD Quadratic Conditionals")[
  Suppose $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is independent of $x$ and strictly negative-definite on all of $RR^(d_x)$ for every $theta$, and that the linear solve uses the unregularized SPD factor $H_(x x)(theta) = L_(x x)(theta) L_(x x)(theta)^top$ (zero jitter) without missing structural edges.
  Then for every $theta$:
  (i) one Newton step from any $x_0 in RR^(d_x)$ recovers the conditional mode $x^*(theta)$;
  (ii) $g(theta) = log integral tilde(p)(theta, x) dif x = log tilde(p)(theta)$ identically; and
  (iii) with $q(x | theta) = cal(N)(x^*(theta), H_(x x)(theta)^(-1))$, the joint weight reduces to $w(theta, x) = tilde(p)(theta) / q(theta)$, independent of $x$ and with zero conditional variance regardless of $d_x$.
]
#proof[
  When $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is constant in $x$ on $RR^(d_x)$, the second-order Taylor expansion of $ell(theta, x)$ around $x^*(theta)$ is exact:
  $ ell(theta, x) = ell(theta, x^*(theta)) - frac(1, 2)(x - x^*(theta))^top H_(x x)(theta) (x - x^*(theta)). $
  With an unregularized SPD solve, $nabla_x ell(theta, x_0) = -H_(x x)(theta)(x_0 - x^*(theta))$, proving (i).
  Integrating $exp(ell(theta, x))$ over $x in RR^(d_x)$ yields $(2 pi)^(d_x / 2) |H_(x x)(theta)|^(-1/2) exp(ell(theta, x^*(theta))) = exp(g(theta))$, proving (ii).
  Finally, $log q(x | theta) = -frac(d_x, 2) log(2 pi) + frac(1, 2) log |H_(x x)(theta)| - frac(1, 2)(x - x^*(theta))^top H_(x x)(theta)(x - x^*(theta))$, so $ell(theta, x) - log q(x | theta) = g(theta) = log tilde(p)(theta)$, cancelling all $x$-dependence and proving (iii).
]

#theorem(title: "Independence Metropolis-Hastings Detailed Balance")[
  Let $q(theta, x)$ be a frozen joint proposal with $q(z) > 0$ wherever $tilde(p)(z) > 0$ and density ratio $w(z) = tilde(p)(z) / q(z)$.
  The independence Metropolis-Hastings transition kernel that draws a *fresh IID proposal* $z' ~ q$ at each step and accepts with probability $alpha(z -> z') = min(1, w(z') / w(z))$ satisfies detailed balance with respect to the joint posterior $p(theta, x | y)$, so $p$ is invariant under the kernel.
]
#proof[
  For any $z != z'$, the transition density is $K(z, z') = q(z') min(1, w(z') / w(z))$.
  Multiplying by $p(z) = tilde(p)(z) / Z = Z^(-1) q(z) w(z)$ gives
  $ p(z) K(z, z') = Z^(-1) q(z) q(z') min(w(z), w(z')), $
  which is symmetric in $(z, z')$.
  Thus $p(z) K(z, z') = p(z') K(z', z)$, proving invariance of $p$.
]

#proposition(title: "Population Stein Identity and Diagonal-Gaussian Cancellation")[
  Assume $p$ is continuously differentiable with integrable score and vanishing boundary flux $integral nabla tilde(p)(z) dif z = 0$.
  For any fixed (or evaluation-independent) multiplier $c_j in RR$, $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$.
  Moreover, if $p(z) = cal(N)(mu, "diag"(sigma_1^2, dots, sigma_d^2))$, then setting $c_j = sigma_j^2$ (variance with $beta_j = 1$) gives $z_j + sigma_j^2 partial_j ell(z) = mu_j$ identically.
]
#proof[
  Integration by parts gives $EE_p[partial_j ell(Z)] = Z^(-1) integral partial_j tilde(p)(z) dif z = 0$, so $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$ for any fixed $c_j$.
  For $cal(N)(mu, "diag"(sigma_1^2, dots, sigma_d^2))$, $partial_j ell(z) = -(z_j - mu_j) / sigma_j^2$, so $z_j + sigma_j^2 partial_j ell(z) = mu_j$.
]

== Scope of the Guarantees <sec:scope>

The benchmarked implementation differs from the idealized hypotheses of Theorems 1–4 and Proposition 1 in four ways.
First, Theorems 1 and 2 apply to conditionally IID draws (`use_qmc = False`) and raw weights $w_m$, whereas the default runner uses scrambled Sobol QMC (when $d_theta <= 32$, with uniform coordinates clipped to $[10^(-12), 1 - 10^(-12)]$, which truncates extreme Student-$t$ tails), PSIS tail smoothing $tilde(w)_m$, and split-half Stein CV. Theorem 2 also applies only to the untransformed $hat(Z)$, not to $log hat(Z)$ (which has Jensen bias), and the IID delta-method SE $(1/"ESS" - 1/M)^(1/2)$ ignores QMC covariance, so we report empirical across-seed SDs.
Second, Theorem 4 proves invariance of $p$ once at stationarity, not geometric ergodicity: warm-starting $z_0$ from the diagnostic pool without discarding burn-in does not make the initial law $p$, and by @mengersen1996rates IMH is not geometrically ergodic when $w(z)$ is unbounded (the regime where $hat(k)$ is large).
Third, Proposition 1 is a population identity rather than a finite-sample unbiasedness theorem for self-normalized PSIS + Stein estimates, and the overflow guards on Poisson ($x_j > 700$) and Linespots ($|log phi|, |log sigma|, |eta| <= 30$) introduce boundary discontinuities with negligible typical-set mass.
Fourth, the results above do not bound weight variance as $d_x$ grows or guarantee partition recovery; we examine weight degeneracy empirically in Section 4.

= Empirical Evaluation

== Benchmarks and Protocol

We evaluate four black-box methods across three random seeds (`0, 1, 2`) on seven hierarchical and regression posteriors up to $d = 202$ in 64-bit JAX on CPU. We use proposal sample size $M = 1536$ and pilot size $M_1 = 96$ on the two Poisson GLMMs, and $M = 1024$, $M_1 = 128$ on the remaining five targets:

1. *Linear-Gaussian Hierarchy ($d = 52$):* 50 latent effects $x_j ~ cal(N)(mu, tau^2)$ with observations $y_j ~ cal(N)(x_j, 0.8^2)$ and priors $mu ~ cal(N)(0, 2^2)$, $log tau ~ cal(N)(0, 0.7^2)$. Conditional integration over $(x, mu)$ is analytic; outer integration over $log tau$ uses 160-point Gauss-Hermite quadrature. Refining from 80 to 160 nodes shifts $log Z^*$ by `5.0e-5` nats and the largest standardized reference mean by `2.6e-4`, well below benchmark estimator errors.
2. *Poisson GLMM ($d = 42$):* 40 random effects $x_j ~ cal(N)(mu, sigma^2)$ with priors $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.3, 0.5^2)$ and overflow-safe low-count Poisson observations $y_j ~ "Poisson"(exp(x_j))$ (`y_j * x_j - exp(x_j) - gammaln(y_j + 1)` with `-inf` for `x_j > 700` and no rate cap, guaranteeing a finite normalizing constant). Reference $log Z^* = -55.9652$, means, and SDs are computed via dense $129 times 129$ 2D midpoint quadrature over $(mu, log sigma) in [-4.0, 2.5] times [-4.0, 2.0]$ coupled with 160-point Gauss-Hermite integration over each $x_j$. Convergence checks against both coarser order ($97 times 97$, 160 GH on $[-2.5, 1.5] times [-2.5, 1.2]$) and $65 times 65$, 80 GH show $|Delta log Z^*| <= 6.4 times 10^(-6)$ nats and maximum standardized mean difference `3.6e-5` (archived in `bench_results.json`).
3. *High-Dimensional Sparse Poisson GLMM ($d = 202$):* 200 random effects $x_j ~ cal(N)(mu, sigma^2)$ with priors $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.5, 0.4^2)$ and overflow-safe Poisson observations $y_j ~ "Poisson"(exp(x_j))$. Numerical reference $log Z^* = -252.0824$, means, and SDs are computed via an equal-weight $129 times 129$ endpoint-inclusive 2D grid over $[-3.5, 2.0] times [-3.5, 1.5]$ with 160-point Gauss-Hermite inner quadrature; refining from $65 times 65$, 80 GH and $97 times 97$, 160 GH confirms largest observed $|Delta log Z^*| approx 1.10 times 10^(-7)$ nats and maximum standardized mean difference `8.41e-7`.
4. *Eight Schools, Centered and Non-Centered ($d = 10$):* Classic `posteriordb` hierarchical funnels @rubin1981schools @magnusson2025posteriordb sampled in unconstrained coordinates and evaluated in constrained space against published reference draws. Both ports evaluate a full Cauchy density restricted to $tau > 0$, omitting the additive $+log 2$ normalizing constant of a half-Cauchy prior (so reported $log hat(Z)$ values follow that convention and check parameterization consistency rather than an independent evidence ground truth).
5. *Bayesian Linear Regression (`blr`, $d = 6$):* `posteriordb` regression model sampled in unconstrained coordinates and evaluated in constrained space; its positive-scale prior uses a full Normal density restricted to $sigma > 0$, omitting the $+log 2$ half-Normal constant.
6. *Linespots Hierarchical Beta GLMM ($d = 47$):* Real-world software engineering benchmark (`full_evaluation.csv`, filtered to `FixCount > 0`, $N = 480$ rows across 32 open-source projects and 8 programming languages) modeling `EXAM` scores with a logit-link $"Beta"(mu phi, (1 - mu) phi)$ likelihood, 3 outer nonlinear scale/dispersion hyperparameters (`log_phi, log_sd_proj, log_sd_lang`), and 44 inner coordinates (`32 Project + 8 language` random intercepts and 4 fixed effects for intercept, `Linespots` algorithm indicator, and population-standardized `LOC` and `FixCount`). Priors are proper on $RR^(47)$: $beta_0 ~ cal(N)(-1, 1^2)$, $beta_("alg"), beta_("loc"), beta_("fix") ~ cal(N)(0, 0.25^2)$, $log phi ~ cal(N)(log 50, 0.75^2)$ directly on the unconstrained log scale, and $sigma_("proj"), sigma_("lang") ~ "Weibull"(2, 1)$ transformed to log scale with $+log sigma$ Jacobian; an overflow guard assigns $-infinity$ outside $|log phi|, |log sigma|, |eta| <= 30$ with a $10^(-12)$ Beta shape floor. Reference moments are computed from a 4-chain BlackJAX NUTS run (1,200 warmup + 1,500 sampling steps per chain; $max hat(R) = 1.0028$, $min "ESS" = 1260.9$, median ESS `3092.1`, `0` divergences, max standardized MCSE `0.0282`, RMS standardized MCSE `0.0193`, `53.9s` wall time; all archived in `bench_results.json`), which favors NUTS in accuracy comparisons on this target.

We compare four methods under common synchronized cold-start timing endpoints (each run includes JAX JIT compilation, sampling/weighting, diagnostics, and moment estimation):
- *Polished Black-Box INLA* (`Polished INLA`): full pipeline with defensive normal/$t$ conditional mixture on non-quadratic targets and split-half Stein CV on unconstrained targets (`Linear-Gaussian`, `Poisson GLMM`, `Linespots`); on constrained `posteriordb` targets (`Eight Schools`, `BLR`), evaluation scores the raw constrained-space PSIS mean (labeled in @tab_main).
- *Nested Gaussian Laplace* (`Unpolished INLA` in archived tables): identical partition and $q(theta)$, weighting only by the Laplace surrogate $g(theta)$ and drawing $x$ from the Gaussian conditional without joint polishing or Stein CV. Unlike R-INLA's simplified-Laplace or variational mean corrections @vanniekerk2023inla, this is a plain nested Gaussian baseline.
- *BlackJAX NUTS*: 4 chains under `vmap` on CPU, 500 warmup + 500 sampling steps locally (2,000 draws; vs. 400 warmup + 600 sampling steps in the Colab cross-engine runs), diagonal mass matrix, counting warmup integration steps, sampling integration steps, and the 4 warmup initialization gradients. Reported NUTS divergences count sampling transitions only; on `Poisson GLMM (d=202)`, NUTS $max hat(R)$ reaches `1.087` locally (`1.08` on Colab).
- *BlackJAX Pathfinder (8-path)*: 8 independent L-BFGS paths using `blackjax.vi.pathfinder` defaults (30 L-BFGS iterations from $cal(N)(0, 0.3^2)$ starts without convergence checks) drawing 128 samples per path (1,024 total), weighted by each path's own proposal density (component-wise IS rather than multi-path importance resampling). Because BlackJAX's `PathfinderInfo` does not expose optimizer/line-search/ELBO evaluation counts, we report `1.0k + fit` (uninstrumented fit cost). Under these default settings, Pathfinder failed on every target including 6D `blr` ($hat(k) = 2.52$).

Accuracy is measured on identical posterior observables and coordinates via RMS standardized mean error $"RMSE"_z = (d^(-1) sum_j ((hat(mu)_j - mu_j^*) / sigma_j^*)^2)^(1/2)$, RMS relative SD error $(d^(-1) sum_j (hat(sigma)_j / sigma_j^* - 1)^2)^(1/2)$, and $|log hat(Z) - log Z^*|$ where reference $log Z^*$ is available.
All `±` intervals report across-seed sample SDs over the 3 seeds.
We avoid comparing Kish importance-sampling ESS/s against NUTS min-coordinate autocorrelation ESS/s, as those numerators measure incompatible quantities; instead we compare matched-observable accuracy alongside synchronized wall-clock times and separate raw operation counts (`logp`, `grad`, `HVP`).

== Main Benchmark Results

@tab_main, @fig_acc, @fig_k, and @tab_ops summarize accuracy, marginal likelihood error, PSIS diagnostics, separate raw operation counts, and synchronized cold-start wall-clock times across all seven targets.

#figure(
  include "../results/tables/tab_main_benchmark.typ",
  caption: [Three-seed benchmark summary (mean ± across-seed sample SD) across all seven targets and four methods (`Unpolished INLA` denotes the nested Gaussian Laplace baseline). Polished INLA rows label whether the reported mean uses unconstrained Stein CV (`Stein`), mixed Stein CV and IMH fallback (`Stein / IMH` on `Poisson GLMM (d=202)`, where the local archive used an earlier gate with `1/3` IMH fallbacks: seeds 0 and 1 Stein CV `0.043`/`0.031`, seed 2 IMH `0.103`; under the current joint gate, seed 0 also triggers IMH, raising mean error to `0.080`), or constrained-space PSIS (`PSIS`). Pathfinder fit evaluations are uninstrumented (`1.0k + fit`). Wall times include JAX JIT compilation.],
) <tab_main>

#figure(
  image("../results/figures/fig_accuracy_overview.svg", width: 96%),
  caption: [RMS standardized posterior mean error (log scale, mean ± 1 across-seed SD) across seven benchmarks. Polished INLA achieves lower error than BlackJAX NUTS on Linear-Gaussian, centered Eight Schools, and BLR (all Gaussian-conditional targets where polishing is a no-op), trails NUTS on Poisson GLMM (`d=42`, `d=202`) and Linespots, and reduces nested Gaussian Laplace inner-Laplace bias on both Poisson GLMMs.],
) <fig_acc>

#figure(
  image("../results/figures/fig_pareto_k.svg", width: 96%),
  caption: [PSIS Pareto $hat(k)$ diagnostics (mean ± 1 across-seed SD) across seven benchmarks. Seed *means* remain below `0.5` on six of seven targets (though `Poisson GLMM (d=42)` seed 1 reaches `0.542`, and centered Eight Schools has across-seed SD `0.72` from `-1.05`, `-0.85`, and `+0.30`). On `Poisson GLMM (d=202)`, `1/3` seeds triggered IMH in the earlier local archive (`2/3` under the current joint gate).],
) <fig_k>

On the four Gaussian-conditional hierarchies (`Linear-Gaussian (d=52)`, `Eight Schools (Centered)`, `Eight Schools (Non-Centered)`, and `BLR`), the conditional is Gaussian, so polishing is a no-op by Theorem 3 (the Polished and Unpolished rows in @tab_main are identical in accuracy, $log hat(Z)$, $hat(k)$, and ESS; these four targets test the 1D/2D outer importance sampler over $theta$ rather than inner polishing). Heuristic partitioning isolates the nonlinear hyperparameters on all seeds, activates the Schur-complement fast path with zero Cholesky jitter interventions (`jitter_count = 0` across all 21 Polished INLA runs), and compresses inner Hessians on the three sparse quadratic targets ($chi_g = 1 / 50$ on Linear-Gaussian, $chi_g = 1 / 8$ on centered Eight Schools, $chi_g = 2 / 9$ on non-centered Eight Schools) while leaving dense 5-dimensional `BLR` uncolored ($chi_g = 5$). On `Linear-Gaussian (d=52)`, total target evaluations drop to `4.9k` (`13.1×` fewer than NUTS `64.5k`) and wall time to `2.8s` vs. NUTS `9.6s` (`3.4×` faster) with `0.009 ± 0.002` Stein mean $z$-error (vs. NUTS `0.021 ± 0.007`) and `0.003` nats $|Delta log Z|$. On `Eight Schools (Centered)`, BlackJAX NUTS suffers `109.7` sampling divergences per run and `0.106 ± 0.046` mean error across `91.6k` gradient evaluations (`7.1s`), whereas Polished INLA achieves `0.025 ± 0.003` error in `4.9k` evaluations (`18.8×` fewer) and `2.1s` (`3.3×` faster). On `BLR`, Polished INLA achieves `0.029 ± 0.014` mean error and `0.013 ± 0.007` SD error vs. NUTS `0.057 ± 0.020` and `0.020 ± 0.004` in `2.4s` vs. `4.6s` (`1.9×` faster, where NUTS's `4.6s` is largely XLA JIT compilation). Centered (`-32.0063 ± 0.0038`) and non-centered (`-32.0063 ± 0.0025`) Eight Schools $log hat(Z)$ estimates agree within their ~`0.002`-nat Monte Carlo standard error.

On `Poisson GLMM (d=42)`, star coloring compresses the arrowhead inner Hessian ($40$ random effects plus linear intercept $mu$) from $d_x = 41$ to $chi_g = 2$ (`20.5×` HVP compression), cutting total evaluations to `27.0k` (`2.6×` fewer than NUTS `71.5k`) and wall time to `3.8 ± 0.7s` vs. NUTS `12.5 ± 5.9s` (`3.3×` faster; NUTS seed 0 took `19.3s` vs. `9.4s` and `8.8s`, a `2.6×` ratio without seed 0). Nested Gaussian Laplace (`Unpolished INLA`) exhibits inner-Laplace bias (`0.252 ± 0.007` mean $z$-error and `0.075 ± 0.003` nats in $|Delta log Z|$); joint polishing plus Stein CV cuts mean error `5.8×` to `0.044 ± 0.014` (still above NUTS `0.026 ± 0.008`) and $|Delta log Z|$ to `0.047 ± 0.039` nats (though on seed 1, polished error `0.085` exceeds unpolished `0.079`, trading a small bias for larger variance; `Pareto k = 0.43 ± 0.12`, Kish ESS fraction `0.17`–`0.39`, `0/3` IMH fallbacks; @fig_lz, @fig_stein).

On `Poisson GLMM (d=202)`, Phase-1 star coloring detects $chi_g = 2$ out of $d_x = 201$ (`100.5×` HVP compression). Because the original local archive (`bench_runs.csv`) predated the joint `ESS/M < 0.05` gate (`1/3` IMH fallbacks, `0.059` error), we reran both `Poisson GLMM (d=42)` and `Poisson GLMM (d=202)` across all three seeds (`0, 1, 2`, $M_1 = 96, M = 1536$) with the released code (`results/tier2_poisson_fixes.json`), comparing legacy sticky IMH, our new default Laplace-preconditioned NUTS escalation, and a coordinatewise whitened Student-$t_8$ conditional proposal (`coordwise_t`) in @tab_poisson_tier2.

#figure(
  table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    [*Target*], [*Variant*], [*Mean $z$-Err*], [*$|Delta log Z|$*], [*$hat(k)$*], [*Esc.*], [*ESS*], [*Evals / Time*],
    [`Poisson d=42`], [`shared_t + imh`], [`0.039 ± 0.007`], [`0.030 ± 0.018`], [`0.39`], [`0/3`], [`585.8`], [`26.6k / 8.6s`],
    [`Poisson d=42`], [`shared_t + laplace_nuts`], [`0.039 ± 0.007`], [`0.030 ± 0.018`], [`0.39`], [`0/3`], [`585.8`], [`26.6k / 7.7s`],
    [`Poisson d=42`], [`coordwise_t + laplace_nuts`], [`0.050 ± 0.029`], [`0.076 ± 0.071`], [`0.58`], [`3/3`], [`72.0`], [`56.7k / 18.2s`],
    [`Poisson d=202`], [`shared_t + imh` (legacy)], [`0.080 ± 0.044`], [`0.070 ± 0.054`], [`0.71`], [`2/3`], [`68.5`], [`43.6k / 25.7s`],
    [`Poisson d=202`], [`shared_t + laplace_nuts` (default)], [`0.043 ± 0.019`], [`0.070 ± 0.054`], [`0.71`], [`2/3`], [`112.6`], [`60.0k / 18.6s`],
    [`Poisson d=202`], [`coordwise_t + laplace_nuts`], [`0.030 ± 0.009`], [`2.218 ± 2.039`], [`3.27`], [`3/3`], [`58.4`], [`99.2k / 20.8s`],
  ),
  caption: [Released-code local rerun on `Poisson GLMM (d=42, d=202)` (3 seeds, $M_1 = 96, M = 1536$, pre-solve $\|z\|_2^2$ caching). Replacing sticky IMH with Laplace-preconditioned NUTS escalation cuts `d=202` mean $z$-error `1.86×` (`0.080 -> 0.043`, `5.5×` below Nested Gaussian Laplace) and wall time (`25.7s -> 18.6s`) under the consistent `2/3` gate.],
) <tab_poisson_tier2>

In @tab_poisson_tier2, on `Poisson GLMM (d=42)` the released code achieves `0.039 ± 0.007` mean $z$-error (`6.4×` below Nested Gaussian Laplace `0.252`) and `0.030 ± 0.018` nats $|Delta log Z|$ (`0/3` escalations, `26.6k` evals, `7.7s`). On `Poisson GLMM (d=202)` under the consistent `2/3` escalation gate (seeds 0 and 2), legacy sticky IMH degrades seed 0 to `0.114` error (min ESS `6.2`, `max_rhat = 1.293`) and seed 2 to `0.096` (min ESS `15.1`, `max_rhat = 1.220`), averaging `0.080 ± 0.044` in `25.7s`. Switching to Laplace-preconditioned NUTS escalation rescues both escalated seeds—cutting seed 0 `3.35×` to `0.034` (min ESS `76.0`, `max_rhat = 1.043`) and seed 2 to `0.065` (min ESS `77.5`, `max_rhat = 1.047`)—for a 3-seed mean of `0.043 ± 0.019` (`5.5×` below Nested Gaussian Laplace `0.235`), SD relative error `0.055` (vs. `0.094` for IMH), `60.0k` total evaluations (`1.78×` fewer than standalone BlackJAX NUTS `106.5k`), and `18.6s` wall time while preserving `|Delta log Z| = 0.070 ± 0.054` nats. By contrast, replacing the defensive Gaussian + shared-$t_8$ conditional with a pure product of independent whitened 1D $t_8$ densities (`coordwise_t`) worsens radial weight variance in high $d_x$ (`k-hat = 0.58` at $d = 42$, `3.27` at $d = 202$, degrading $|Delta log Z|$ to `2.22` nats), confirming why `shared_t` plus Laplace-preconditioned NUTS escalation is preferred.

Split-half Stein control variates reduce empirical mean error on `Linear-Gaussian (d=52)` (`4.1×`, from `0.036 ± 0.004` to `0.009 ± 0.002`) and `Poisson GLMM (d=42)` (`0.061` to `0.044`); at `d=202` the archived `0.094` to `0.059` drop mixes Stein CV (seeds 0, 1) with IMH (seed 2), and on `Linespots (d=47)` (`0.041 ± 0.006` to `0.035 ± 0.007`) the change lies within noise (@fig_stein).

@fig_eff and @tab_ops compare matched-observable accuracy against synchronized end-to-end wall-clock time and separate raw operation counts. Polished INLA finishes `1.9×` to `3.5×` faster than BlackJAX NUTS in JIT-inclusive local CPU wall time on six of seven targets (`2.1s` to `11.4s` vs. `4.6s` to `26.3s`) and uses `2.6×` to `18.8×` fewer unweighted total evaluations (`logp + grad + HVP`); counting a forward-over-reverse HVP as ~2 gradients reduces these ratios (e.g., from `6.0×` to ~`3.4×` on `Linespots` where 75% of calls are HVPs, and from `3.0×` to ~`2×` at `d=202`).

#figure(
  image("../results/figures/fig_logz_ablation.svg", width: 96%),
  caption: [Marginal likelihood error $|log hat(Z) - log Z^*|$ on exact-truth targets up to $d = 202$. Joint polishing reduces Poisson GLMM inner-Laplace error on $d = 42$ (`0.075` to `0.047` nats) and $d = 202$ (`0.128` to `0.070` nats in the local archive), whereas default 8-path Pathfinder errs by `12.3` to `39.3` nats.],
) <fig_lz>

#figure(
  image("../results/figures/fig_stein_ablation.svg", width: 96%),
  caption: [Empirical comparison of Nested Gaussian Laplace (`Unpolished INLA`), raw Polished INLA, Polished INLA with split-half Stein CV, and BlackJAX NUTS on exact-truth targets. Stein CV cuts Linear-Gaussian error `4.1×`; polishing plus Stein CV cuts Poisson GLMM error `5.8×` at $d = 42$ and `4.0×` at $d = 202$ (`2.9×` under the current `2/3`-IMH gate).],
) <fig_stein>

#figure(
  image("../results/figures/fig_efficiency.svg", width: 96%),
  caption: [Matched-observable posterior mean accuracy vs. synchronized cold-start wall-clock time (including JIT compilation and diagnostics, mean ± 1 across-seed SD) for Polished INLA and BlackJAX NUTS across all seven benchmarks.],
) <fig_eff>

#figure(
  include "../results/tables/tab_op_counts.typ",
  caption: [Separate raw target operation counts (`logp`, `grad`, `HVP`) and synchronized cold-start wall-clock times (mean ± 1 across-seed SD). NUTS counts warmup + sampling leapfrog steps plus 4 initialization gradients; Pathfinder fit evaluations are uninstrumented (`1.0k + fit`).],
) <tab_ops>

== Automatic Partitioning, Sparsity Compression, and the Real-World Linespots Case Study

@tab_part reports the discovered $(d_theta, d_x)$ split, star-coloring chromatic number $chi_g / d_x$, Schur-complement detection, PSIS $hat(k)$, IMH trigger count, and NUTS sampling divergences across all seven models.

#figure(
  include "../results/tables/tab_partition_diagnostics.typ",
  caption: [Heuristic curvature-coupling partition discovery, Phase-1 star-coloring compression ($chi_g / d_x$), and diagnostic summary across all seven benchmarks. `Pareto k` is mean ± 1 across-seed SD; `NUTS Divs` counts sampling transitions only.],
) <tab_part>

The `Linespots Beta GLMM (d=47)` tests imbalanced multi-group partitioning (32 project intercepts vs. 8 language intercepts), automatic sparsity compression, and non-Gaussian inner Laplace scaling over 480 Beta observations.
Across all `3/3` seeds, the archived `theta_probe` selector identifies only `2` coordinates (`log_phi` and `log_sd_proj`, indices `44, 45`), diluting the 8-group language scale `log_sd_lang` (index `46`).
The symmetric diagonal-Hessian selector `theta_sym` recovers all `3` nonlinear scale and dispersion coordinates (`[44, 45, 46]`) on `3/3` seeds, leaving `44` inner coordinates (`32` project intercepts, `8` language intercepts, and `4` fixed effects).

Phase-1 two-probe sparsity detection identifies the nested block-arrowhead structure of the $44 times 44$ inner Hessian (`20.5%` off-diagonal density, with 4 near-zero fixed-effect/intercept entries below the $10^(-10)$ threshold relative to the `20.9%` theoretical `198`-edge graph) and greedy star-colors it with $chi_g = 6$ colors (4 colors for fixed effects, 1 shared color for all 8 language intercepts, 1 shared color for all 32 nested project intercepts), matching dense `jax.hessian` to `1.3e-16` relative error at the test point while cutting per-Hessian HVPs by `7.3×`.
With batched damped Newton, Polished INLA finishes in `11.4 ± 0.7s` vs. BlackJAX NUTS `26.3 ± 3.1s` (`2.3×` faster in JIT-inclusive CPU wall time) using `3.3k logp + 5.6k grad + 27.2k HVP = 36.0k` unweighted evaluations (`6.0×` fewer than NUTS's `214.6k` gradients, or ~`3.4×` in gradient equivalents).

With all three scale and dispersion hyperparameters marginalized in $theta$, Polished INLA achieves `0.035 ± 0.007` Stein mean $z$-error (`0.041 ± 0.006` raw PSIS) and `0.028 ± 0.001` SD relative error. This provides no resolvable gain over Nested Gaussian Laplace (`0.038 ± 0.007` mean, `0.032 ± 0.005` SD, within the `0.0193` RMS reference MCSE) and trails BlackJAX NUTS (`0.030 ± 0.005` mean, `0.029 ± 0.007` SD), with low empirical tail index (`Pareto k = -0.04 ± 0.06`, `0/3` IMH fallbacks, `0` jitter).
Default Pathfinder fails (`1.183` mean $z$-error, $hat(k) = 2.59$).

== Cross-Engine Comparison with Compiled NUTS

To separate algorithmic properties from JAX-vs-JAX runtime overhead, we also benchmarked Polished INLA (running the current joint-gate code) on an idle 2-vCPU Google Colab VM against two compiled NUTS engines: Rust `nutpie 0.16.11` (Fisher-divergence diagonal adaptation via `bridgestan 2.9.0`) and C++ `CmdStan 2.40.0` (`diag_e`), using 4 chains across 3 seeds (`400` warmup and `600` sampling iterations) on six models from @tab_main (`poisson_glmm_d42`, `poisson_glmm_d202`, `eight_schools_centered`, `eight_schools_noncentered`, `blr`, and `linespots_beta_glmm_d47`).
Every `.stan` specification was verified to match the JAX `log_prob` and gradient to `max |Delta log p| <= 9.4e-10` and `max |Delta grad| <= 9.4e-10` via BridgeStan before timing (archived max `9.313e-10 = 2^(-30)` on `blr`, and `10^(-13)` on the other five models).
@tab_colab reports one-time C++ compilation time separately from warmed sampling wall time, alongside posterior accuracy, NUTS divergences, rank-normalized split-$hat(R)$, and Polished INLA Pareto $hat(k)$. Note that the Colab Polished INLA accuracy cells on the five non-`d=202` targets are bit-identical to the local ones because both run the same seeds in deterministic CPU arithmetic.

#figure(
  text(size: 7.4pt)[#include "../results/tables/tab_colab_sota_nuts.typ"],
  caption: [Uncontended 2-vCPU Google Colab cross-engine benchmark (3 seeds; 4 chains, 400 warmup / 600 sampling for `nutpie 0.16.11` and `CmdStan 2.40.0`; 3 seeds for Polished INLA). `Comp. (s)` reports one-time Stan/BridgeStan C++ compilation time (`JIT` for Polished INLA, whose XLA compilation is included in `Sample (s)`). BridgeStan-vs-JAX log-density and gradient parity (`<= 9.4e-10`) was verified on all six models.],
) <tab_colab>

Once C++ compilation (`15.9s` to `26.6s` for CmdStan; `28.8s` to `41.7s` for `nutpie`, which can be amortized across datasets whereas JAX JIT runs per process) is paid, compiled `nutpie` and `CmdStan` sample `5×` to `40×` faster than JIT-inclusive Polished INLA on all six models (`0.18s` to `1.96s` on the five synthetic/`posteriordb` targets and `19.31s` / `36.90s` on `Linespots`, vs. `4.89s` to `44.74s` for INLA) with equal or better accuracy on four of six targets (@tab_colab).
When one-time C++ compilation is charged once (single-shot cold-start wall time), Polished INLA is faster than both compiled engines on five of six targets (`4.89s` to `44.74s` vs. `16.4s` to `60.1s` for CmdStan and `29.2s` to `56.6s` for `nutpie`), including `Linespots (d=47)` (`44.7s` vs. `56.6s` for `nutpie` and `60.1s` for `CmdStan`), whereas on `Poisson GLMM (d=202)` both CmdStan (`17.84s` total) and `nutpie` (`29.96s` total) finish faster than Polished INLA (`35.26s`).

On `Eight Schools (Centered, d=10)`, both `nutpie 0.16.11` (`10.7` divergences/run, $hat(R) = 1.063$, `0.071` mean $z$-error, `0.068` SD error) and `CmdStan 2.40.0` (`32.3` divergences/run, $hat(R) = 1.048$, `0.077` mean $z$-error, `0.067` SD error) suffer funnel divergences and roughly `3×` higher mean error than Polished INLA (`0.025` mean $z$-error, `0.030` SD error, Pareto $hat(k) = -0.53$, plus $log hat(Z)$).

On `Poisson GLMM (d=202)`, compiled `nutpie` (`1.20s` warmed / `29.96s` cold, `0.017` mean $z$-error) and `CmdStan` (`1.96s` warmed / `17.84s` cold, `0.037` mean $z$-error) outperform Polished INLA (`35.26s` including JIT, `0.080` mean $z$-error, mean $hat(k) = 0.71$); here the `2/3` IMH fallback count reflects the updated joint gate rather than the 2-vCPU hardware (`pareto_k` values are identical across machines, with Colab seed 2 yielding `0.096` error and `15.1` min ESS across 4 IMH chains).
Polished INLA's practical advantages over compiled NUTS are therefore limited to single-shot cold-start speed on five of six models without C++ compilation, avoiding leapfrog funnel divergences on centered hierarchies such as Eight Schools, providing $log hat(Z)$, and supplying Pareto $hat(k)$ importance-weight diagnostics.

= Limitations and Future Work

The current algorithm has five main limitations.
First, *weight degeneracy as $d_x$ grows*: on non-Gaussian conditionals, $log w$ sums $d_x$ per-coordinate Laplace remainders, so weight variance grows with $d_x$ and Kish ESS falls (`0.17`–`0.39` fraction at $d = 42$; `29`, `184`, and `87` of `1,536` at $d = 202$, $hat(k) in [0.62, 0.85]$). A single shared $t_8$ conditional scale cannot defend against independent per-coordinate deviations in $d_x = 201$.
Second, *escalation cost and IMH ergodicity*: when $w = tilde(p) / q$ is unbounded, fresh-IID IMH loses geometric ergodicity @mengersen1996rates and degraded `Poisson GLMM (d=202)` seed 0 to `0.114` (`max_rhat = 1.29`). Replacing IMH with Laplace-preconditioned NUTS escalation resolves that degradation (`0.043 ± 0.019` mean $z$-error, `max_rhat <= 1.047`), though it adds ~`46k`–`51k` gradient evaluations on escalated seeds (still `1.78×` fewer total evaluations than standalone NUTS). Integrating two-stage delayed-acceptance HMC @christen2005delayed @margossian2020embedded or pseudo-marginal MCMC @andrieu2009pseudomarginal remains promising future work.
Third, *heuristic tuning and missing baselines*: all partition thresholds (`10^-4`, `1.5`, `k_max = 8`, `R = 8`) were set on the seven benchmarked models with no held-out sweep on crossed, correlated, or random-slope models, and our benchmarks omit R-INLA, TMB, `aghq`, and Stan's embedded Laplace.
Fourth, *outer dimension and multimodality*: two-stage Student-$t$ importance quadrature over $theta$ degrades when $d_theta$ is large ($d_theta > 8$), and centering $q(theta)$ on a single local mode $hat(theta)_g$ can miss isolated modes in $p(theta | y)$ (which would require multi-start optimization with multiple importance sampling @veach1995mis @cornuet2012amis @elvira2019gmis).
Fifth, *dense Cholesky factorization*: although Phase-1 star coloring reduces inner Hessian AD to $chi_g$ HVPs, our Cholesky factorization still operates on the materialized $d_x times d_x$ matrix in $O(d_x^3)$ time; pairing star-colored Hessians with a sparse or banded Cholesky solver would extend scaling to $d_x > 10^4$ spatial GMRFs.

= Conclusion

Polished Black-Box Generalized INLA automates $(theta, x)$ partitioning and inner-Hessian star coloring from an unconstrained log-density $ell(z)$ and its derivatives. Across seven benchmarks up to $d = 202$, star coloring compresses inner Hessians by `4.5×` to `100.5×` on six sparse targets, and Polished INLA finishes `1.9×` to `3.5×` faster than BlackJAX NUTS in JIT-inclusive local CPU wall time on six targets using `2.6×` to `18.8×` fewer unweighted evaluations.

At the same time, the benchmarks reveal clear boundaries: polishing is a no-op on the four Gaussian-conditional targets, gives no resolvable gain on the 47D real-data Linespots GLMM (`0.035 ± 0.007` vs. `0.038 ± 0.007`), and trails standalone NUTS in accuracy on the non-Gaussian targets. At $d = 202$, weight variance triggers escalation on `2/3` seeds (`k-hat = 0.71`): replacing legacy sticky IMH (`0.080 ± 0.044` mean $z$-error, `25.7s`) with Laplace-preconditioned NUTS escalation cuts mean $z$-error `1.86×` to `0.043 ± 0.019` (`18.6s`, `60.0k` evals, `max_rhat <= 1.047`). Once C++ compilation is paid, compiled `nutpie` and `CmdStan` sample `5×` to `40×` faster than JIT-inclusive Polished INLA with equal or better accuracy on four of six targets.

#heading(numbering: none)[AI Assistance Disclosure]

This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
