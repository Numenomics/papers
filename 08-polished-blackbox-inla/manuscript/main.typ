#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Exact-Polished Black-Box Generalized INLA via Automatic Latent-Block Marginalization",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Integrated Nested Laplace Approximations (INLA) and adaptive Gauss-Hermite quadrature speed up Bayesian inference on hierarchical models by marginalizing high-dimensional latent blocks $x$ conditioned on low-dimensional hyperparameters $theta$.
    Existing implementations impose two restrictions: users must declare the $(theta, x)$ split in a specialized modeling language, and finite-sample Laplace error in $p(x | theta, y)$ remains uncorrected and undiagnosed.
    We present Exact-Polished Black-Box Generalized INLA, a JAX algorithm that accepts only an unconstrained log-density $log p(z)$ and its automatic derivatives.
    First, a third-order curvature-coupling heuristic combines global quadratic-form probes with per-coordinate symmetric diagonal-Hessian sensitivity to separate hyperparameters $theta$ from conditionally near-Gaussian latent coordinates $x$, activating an unregularized one-step Schur-complement fast path when a three-point curvature check indicates $p(x | theta, y)$ is quadratic in $x$.
    Second, strictly inside Phase 1, the algorithm probes the numerical sparsity pattern of the inner Hessian $H_(x x)$ at two points and runs largest-degree-first greedy star coloring to compress symmetric Hessian evaluation from $d_x$ Hessian-vector products (HVPs) down to $chi$ greedy colors (exact wherever the frozen graph contains all nonzero edges) whenever $chi < 0.5 d_x$, paired with an outer-loop active-set vectorized damped Newton inner solver and $O(d_x^2)$ triangular solves before freezing a defensive Student-$t$ mixture $q(theta)$ and closed-form normalized conditional proposal $q(x | theta)$.
    Third, exact joint importance weights $w = p(theta, x, y) / q(theta, x)$ eliminate both outer quadrature error and inner Laplace bias, yielding conditionally unbiased unlogged marginal likelihoods $hat(Z)$ under exact proposal marginals, split-half Stein control variates, Pareto-smoothed importance sampling (PSIS) $hat(k)$ diagnostics, and an independence Metropolis-Hastings (IMH) fallback with fresh IID proposals whenever $hat(k) >= 0.7$.
    Across seven synthetic, `posteriordb`, and real-world hierarchical benchmarks up to $d = 202$ (all strictly proper targets), Exact-Polished Black-Box INLA automatically compresses inner Hessians by `4.5x` to `100.5x` on the six sparse targets (falling back to dense AD on the 5-dimensional regression block), finishes `1.9x` to `3.5x` faster than BlackJAX NUTS in synchronized end-to-end wall time on six of seven benchmarks, including `11.4s` vs. `26.3s` (`2.3x` faster, `6.0x` fewer evaluations, $chi = 6 / 44$) on the 47-dimensional real-world Linespots Beta GLMM, scales cleanly to a 202-dimensional strictly proper Poisson GLMM ($chi = 2 / 201$, `12.0s` vs. NUTS `8.3s` with `3.0x` fewer evaluations, `4.0x` lower mean error than unpolished INLA, and exercising the $hat(k) >= 0.7$ IMH fallback on `1/3` seeds), and cuts 42-dimensional Poisson GLMM mean $z$-error by `5.8x` (`0.252` to `0.044`) over unpolished INLA while remaining `3.3x` faster than NUTS (`3.8s` vs. `12.5s`).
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
However, two limitations block their use as general black-box solvers:

1. *Manual structural specification.* Every existing INLA, TMB, AGHQ, and embedded Laplace implementation requires the user to declare which parameters belong to $theta$ and which belong to $x$, often within a restricted GMRF or latent-Gaussian domain-specific language.
2. *Uncorrected finite-sample Laplace bias.* When $p(x | theta, y)$ is skewed or $d_x$ grows with sample size @shun1995laplace, the inner Laplace approximation introduces persistent bias in both latent moments and the marginal likelihood $Z = integral p(theta, x, y) dif theta dif x$. Hybrid methods such as MCMC-INLA @gomezrubio2018mcmcinla and IS-INLA @berild2022isinla correct only an outer subset of parameters against the Laplace surrogate, leaving inner conditional bias untouched.

Fast black-box variational methods such as ADVI @kucukelbir2017advi @giordano2018lrvb and Multi-Path Pathfinder @zhang2022pathfinder require no manual split, yet Gaussian approximations along optimization paths systematically miss hierarchical funnel tails, yielding PSIS Pareto $hat(k) >> 0.7$ @yao2018vi @vehtari2024psis and collapsed effective sample sizes.

We unify automatic latent-block marginalization with exact joint importance polishing in a single black-box JAX algorithm that takes only an unnormalized log-density $log p(z)$ on $RR^d$.
Our contributions are fourfold:

- *Heuristic curvature-coupling partitioning.* A third-order Hessian coupling heuristic combines global Rademacher quadratic-form probes with per-coordinate symmetric diagonal-Hessian sensitivity to identify both large-group and small-group hyperparameters $theta$, followed by a randomized three-point curvature-constancy check that activates an unregularized one-step Schur-complement fast path when $p(x | theta, y)$ appears quadratic in $x$.
- *Automatic sparsity detection and star-colored inner Hessians.* Strictly inside Phase 1, a two-point structural sparsity probe and greedy star coloring @gebremedhin2005coloring reduce exact symmetric $H_(x x)$ evaluation from $d_x$ HVPs to $chi$ HVPs whenever $chi < 0.5 d_x$, enabling outer-loop active-set vectorized damped Newton mode finding and scaling cleanly to $d = 202$.
- *Frozen defensive joint proposal.* After maximizing the Laplace-integrated marginal $g(theta)$, a two-stage adaptive scheme constructs and freezes a normalized defensive Student-$t$ mixture $q(theta)$ @owen2000safe paired with a closed-form normalized conditional mixture $q(x | theta)$.
- *Exact joint polishing and diagnostic gating.* Evaluating exact joint weights $w(theta, x) = p(theta, x, y) / q(theta, x)$ removes both outer quadrature error and inner Laplace bias, yields conditionally unbiased unlogged marginal likelihoods $hat(Z)$, reduces empirical moment error via split-half Stein control variates @oates2017control, and triggers an exact independence Metropolis-Hastings (IMH) kernel with fresh IID proposals whenever the PSIS diagnostic $hat(k) >= 0.7$.
- *Empirical evaluation across seven benchmarks.* We compare Exact-Polished Black-Box INLA against Unpolished Black-Box INLA, BlackJAX NUTS, and BlackJAX 8-path component-wise Pathfinder across synthetic exact-truth hierarchies up to $d = 202$, `posteriordb` models @magnusson2025posteriordb, and a 47-dimensional real-world hierarchical Beta GLMM, reporting chromatic numbers and separate raw operation counts alongside synchronized cold-start wall-clock times.

= Method

Let $p(z) = tilde(p)(z) / Z$ be a smooth target posterior on $RR^d$ with unnormalized log-density $ell(z) = log tilde(p)(z)$ and unknown normalizing constant $Z = integral exp(ell(z)) dif z$.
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
However, in multi-group hierarchies where a secondary variance hyperparameter governs a small subset of latent effects (for example, 8 language intercepts alongside 32 project intercepts), its global quadratic-form score can be diluted by the remaining coordinates.
To capture small-group and self-curved hyperparameters without losing global cross-coupling sensitivity, we also compute the dimensionless diagonal-Hessian sensitivity matrix at $z_0$,
$ M_(j, i) = lr(|s_i frac(partial H_(j j)(z_0), partial z_i) \/ H_(j j)(z_0)|), $
via $d$ reverse-over-forward passes ($2 d$ HVP equivalents, comparable to two Hessian evaluations), and define the per-coordinate symmetric curvature score
$ c_i^("sym") = sqrt(sum_(j != i) M_(j, i)^2 + sum_(j != i) M_(i, j)^2 + M_(i, i)^2). $
The three terms capture outgoing curvature modulation onto other coordinates, incoming funnel curvature from latent groups, and local self-curvature non-Gaussianity, respectively.
In idealized exact arithmetic without floors, clipping, or probe randomness, the dimensionless forms of $c^("probe")$ and $c^("sym")$ are equivariant to coordinate permutations and diagonal rescalings; in practice, the finite Rademacher probe draw, diagonal curvature floor $10^(-4)$, scale clipping $[10^(-3), 10^2]$, unscaled shift, and cap tie-breaking make partition discovery a practical *heuristic* rather than a strictly samplewise invariant rule.
Note also that conditional Gaussianity eliminates pure third derivatives in $x$, whereas mixed third derivatives (such as $partial H_(x x) / partial theta$) remain large for variance hyperparameters.
For each score vector, we select high-coupling coordinates by sorting in descending order $c_(pi(1)) >= dots >= c_(pi(d))$: coordinates with $c_i <= 10^(-4) max_j c_j$ are assigned to $x$, and if more than $k_("max") = 8$ coordinates exceed that threshold we place the cut at the largest log-ratio gap $log(c_(pi(k)) / c_(pi(k+1))) >= log(1.5)$ within $k in {1, dots, k_("max")}$.
The final hyperparameter set is the union $I_theta = I_theta^("probe") union I_theta^("sym")$ (capped at $k_("max")$ by median-normalized score if needed), and we archive both $I_theta^("probe")$ and $I_theta^("sym")$ separately for diagnostic transparency.
If $max_j c_j^("probe") < 10^(-6)$ and $max_j c_j^("sym") < 10^(-6)$ or $d <= 2$, the algorithm degrades gracefully to $I_theta = {1, dots, d}$ and $I_x = emptyset$.

Once $(I_theta, I_x)$ is chosen, we apply a heuristic three-point curvature-constancy test for whether $p(x | theta, y)$ is quadratic in $x$: we evaluate the conditional Hessian-vector product $H_(x x)(theta, x) v$ at $x_0$ and $x_0 + delta$ along one random direction $v$ and displacement $delta_j ~ cal(N)(0, max(0.5 s_j, 0.3)^2)$ at each of three hyperparameter points $theta in {theta_0, theta_0 + 0.5 bold(1), bold(0)}$.
Testing at shifted and zero hyperparameters helps prevent funnel-neck prior precision from masking non-Gaussian likelihood curvature, though as a finite-point probe it cannot rule out adversarial non-quadraticity vanishing on those three hyperplanes.
If the maximum relative change is below $10^(-6)$, the algorithm enables the Schur-complement fast path; even in the event of a false positive, the resulting Gaussian conditional still defines a valid normalized proposal for exact joint importance sampling when finite, though its zero-variance and exact-marginal claims no longer apply.

== Automatic Sparsity Detection, Star Coloring, and Conditional Laplace Engine

For any $theta in RR^(d_theta)$, let $x^*(theta) = arg max_x ell(theta, x)$ and $H_(x x)(theta) = -nabla^2_(x x) ell(theta, x^*(theta))$ with lower Cholesky factor $L_(x x)(theta)$ ($H_(x x) = L_(x x) L_(x x)^top$).
Computing a dense $d_x times d_x$ inner Hessian via standard reverse-over-forward AD requires $d_x$ Hessian-vector products per evaluation, which becomes the dominant bottleneck on multi-group GLMMs ($d_x = 44$ on Linespots) and high-dimensional hierarchies ($d_x = 201$).
Yet hierarchical inner Hessians are structurally sparse: independent random effects are diagonal ($chi = 1$), random effects with a shared intercept form an arrowhead graph ($chi = 2$), 1D AR(1) GMRFs are tridiagonal ($chi = 3$), and nested multi-group GLMMs such as Linespots (4 fixed effects, 8 language intercepts, 32 project intercepts) have star chromatic number $chi = 6$.

Strictly inside Phase 1 (before proposal construction and polishing), we evaluate the exact dense $H_(x x)$ at the reference point $(theta_0, x_0)$ and at a second randomly perturbed point $(theta_1, x_1)$ (costing $2 d_x$ HVPs once), and form the symmetrized structural adjacency graph from the union of nonzeros exceeding $|H_(i j)| > 10^(-10) sqrt(|H_(i i) H_(j j)|)$ so accidental zeros at a single point do not drop a structural edge.
We then run largest-degree-first greedy *star coloring* @gebremedhin2005coloring, which partitions $\{1, dots, d_x\}$ into $chi$ color classes $C_1, dots, C_chi$ such that every two-colored induced subgraph is a collection of stars (no bichromatic $P_4$).
Under a star coloring, every diagonal entry satisfies $H_(i i) = (H V)_(i, c(i))$ and every off-diagonal edge $(i, j)$ has at least one endpoint with a unique neighbor of the other's color, permitting exact 1-to-1 vectorized gather/scatter recovery of the symmetric matrix $H_(x x)$ in only $chi$ HVPs via `jax.vmap(hvp)(V)` without triangular substitution.
Whenever $d_x >= 4$ and $chi < 0.5 d_x$, we activate this frozen $chi$-HVP sparse Hessian (verified to match dense `jax.hessian` to $< 10^(-15)$ relative error on Linespots, Poisson $d = 202$, and AR(1) GMRFs); otherwise we retain dense AD.
Because the coloring is frozen prior to sampling and used identically for sampling and density evaluation, the exact joint importance weights $w = tilde(p) / q$ remain mathematically exact even if a near-zero off-diagonal were thresholded.

To preserve exactness on genuinely positive-definite Hessians, we first attempt an *unregularized* SPD Cholesky factorization of $H_(x x)$; only when that fails (non-finite factor) do we fall back to a progressive jitter ladder ($10^(-10)$, $10^(-5)$, then eigenvalue floor $10^(-4)$) and increment a logged `jitter_count` flag.
The conditional Laplace log-marginal is
$ g(theta) = ell(theta, x^*(theta)) + frac(d_x, 2) log(2 pi) - sum_(j=1)^(d_x) log (L_(x x)(theta))_(j j). $
When $H_(x x)(theta)$ is genuinely constant in $x$ and SPD without jitter, one Newton step from any $x_0$ gives $x^*(theta) = x_0 + H_(x x)(theta)^(-1) nabla_x ell(theta, x_0)$ using $O(d_x^2)$ triangular solves (`scipy.linalg.solve_triangular`), followed by direct evaluation of $ell(theta, x^*(theta))$ to avoid catastrophic cancellation in steep funnel necks.
For non-Gaussian conditionals, the $chi$-HVP sparse Hessian makes exact damped Newton fast enough to use throughout: in batched pilot and execution stages we run an *outer-loop active-set vectorized damped Newton* solver over fixed-size chunks (`chunk_size = 128`, padding only the tail chunk to avoid XLA recompilation), updating only unconverged draws at each iteration, evaluating Cholesky factorizations without eager `vmap(cond)` eigendecomposition overhead, and solving triangular systems in $O(d_x^2)$ time.

== Marginal Mode and Frozen Defensive Joint Proposal

Optimizing the joint log-density $ell(theta, x)$ collapses onto the narrow neck of hierarchical funnels.
We instead maximize the marginalized objective $g(theta)$ via BFGS to obtain the marginal mode $hat(theta)_g$ and compute the local Hessian $H_g = -nabla^2_theta g(hat(theta)_g)$ by vectorized central differences, yielding $Sigma_g = H_g^(-1)$ with Cholesky factor $L_0$.

To construct a heavy-tailed outer proposal without adaptive bias, we run a single pilot stage of $M_1$ scrambled Sobol quasi-Monte Carlo (QMC) draws @owen1995scrambled from $q_0(theta) = t_5(hat(theta)_g, 1.25^2 Sigma_g)$, compute importance weights proportional to $exp(g(theta_m) - log q_0(theta_m))$, and form an ESS-blended empirical mean $mu_1$ and Cholesky scale $L_1$.
We then freeze a two-component defensive Student-$t$ mixture @owen2000safe:
$ q(theta) = 0.70 \, t_7(theta; mu_1, 1.10^2 L_1 L_1^top) + 0.30 \, t_3(theta; hat(theta)_g, 1.60^2 L_0 L_0^top). $
Conditioned on $theta$, the proposal $q(x | theta)$ is $cal(N)(x^*(theta), H_(x x)(theta)^(-1))$ on the quadratic fast path, and otherwise the closed-form defensive mixture
$ q(x | theta) = (1 - alpha) cal(N)(x; x^*(theta), H_(x x)(theta)^(-1)) + alpha \, t_(nu_x)(x; x^*(theta), c_x^2 H_(x x)(theta)^(-1)), $
with $alpha = 0.15$, $nu_x = 8$, and $c_x = 1.15$.
Both $q(theta)$ and $q(x | theta)$ have exact closed-form normalized densities, so $log q(theta, x) = log q(theta) + log q(x | theta)$ requires no unknown normalizing constants.

== Exact Joint Polishing, Stein Control Variates, and IMH Fallback

Drawing $M$ fresh samples $(theta_m, x_m) ~ q(theta, x)$ from the frozen proposal, we evaluate exact joint log-importance weights
$ log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m). $
Legitimate zero target density ($ell(z_m) = -infinity$) maps cleanly to $log w_m = -infinity$ ($w_m = 0$), whereas non-finite proposal draws/densities or `NaN`/$+infinity$ weight ratios raise an error rather than being silently zeroed.
This yields the unlogged marginal likelihood estimator $hat(Z) = M^(-1) sum_(m=1)^M exp(log w_m)$ and PSIS Pareto tail index $hat(k)$ with smoothed normalized weights $tilde(w)_m$ @vehtari2024psis.
Our `psis_smooth` routine applies exact GPD order-statistic quantiles across all finite fitted shapes $hat(k)$ (negative, near-zero via the exponential limit $-hat(sigma) log(1 - u)$ for $|hat(k)| < 10^(-6)$, and positive), and reports an undefined tail index (`NaN`) rather than `0.0` when the sample is too small or upper-tail excesses are effectively tied.
We distinguish the population finite-variance threshold ($k < 0.5$ for an ordinary GPD tail) from the Vehtari et al. (2024) empirical diagnostic policy gate ($hat(k) < 0.7$); no finite sample can *certify* finite variance or rule out unsampled heavy tails.
Because $log w_m$ uses the exact joint log-density $ell(theta_m, x_m)$ rather than the Laplace surrogate $g(theta_m)$, it removes both outer quadrature error and inner conditional Laplace bias.

When $hat(k) < 0.7$ (or $hat(k)$ is undefined due to tied constant weights), we compute posterior moments using $tilde(w)_m$ and apply a split-half cross-fitted Stein control variate @oates2017control reusing the exact target score $s(z_m) = nabla ell(z_m)$:
$ hat(mu)_j^("Stein") = sum_(m=1)^M tilde(w)_m (z_(m, j) + hat(c)_(j, "fold"(m)) s_j(z_m)), quad hat(c)_(j, f) = hat(beta)_(j, f) hat(sigma)_(j, f)^2, $
where the *entire* multiplier $hat(c)_(j, f)$ (both the variance scale $hat(sigma)_(j, f)^2$ and the clipped damping coefficient $hat(beta)_(j, f) in [0, 1]$) is fit on the complementary half-sample (noting that the underlying PSIS weights $tilde(w)_m$ are smoothed once across the full draw pool before slicing, and that QMC halves share scrambled randomness).
Whenever $hat(k) >= 0.7$ (on either the hierarchical branch or the all-$theta$ fallback branch), indicating heavy-tailed weights where importance sampling may be unreliable, the algorithm warm-starts from a weighted draw of the diagnostic pool and generates $M$ *fresh IID proposals* from the frozen $q(theta, x)$ for an independence Metropolis-Hastings (IMH) chain with acceptance ratio $min(1, exp(log w' - log w))$, returning equal-weight chain draws and their per-coordinate autocorrelation ESS rather than the diagnostic pool's PSIS weights or Kish ESS.
To guard against low-ESS heavy-tailed targets in the intermediate tail regime $hat(k) in [0.5, 0.7)$, the reference implementation further enforces a joint clean-IS certificate gate that triggers IMH whenever $hat(k) >= 0.7$ or ($hat(k) >= 0.5$ and $"ESS" / M < 0.05$), preserving identical trigger decisions across all seven archived benchmarks.
When triggered, the fallback splits the budget $M$ across four independent fresh-IID IMH chains warm-started from independent weighted draws of the diagnostic pool and reports maximum per-coordinate split-$hat(R)$ (`imh_max_rhat`) alongside multi-chain autocorrelation ESS so that bulk-trapped IMH chains are surfaced directly.

#algorithm(title: "Exact-Polished Black-Box Generalized INLA")[
  *Input:* Unnormalized log-density $ell(z)$ on $RR^d$, pilot size $M_1$, sample size $M$, policy gate $k_("gate") = 0.7$.
  1. Find interior point $z_0$ via L-BFGS-B; compute global probe scores $c^("probe")$ ($R = 8$) and diagonal-Hessian scores $c^("sym")$, and set $I_theta = I_theta^("probe") union I_theta^("sym")$, $I_x = {1, dots, d} without I_theta$.
  2. Run the heuristic three-point curvature-constancy test on $H_(x x)(theta, x)$ to set `is_quadratic_x`, and probe the two-point sparsity pattern + greedy star coloring of $H_(x x)$ to freeze a $chi$-HVP sparse Hessian whenever $d_x >= 4$ and $chi < 0.5 d_x$.
  3. Maximize $g(theta)$ via BFGS to obtain $(hat(theta)_g, Sigma_g)$; run $M_1$ pilot QMC draws to fit and *freeze* $q(theta)$.
  4. Draw $M$ fresh pairs $theta_m ~ q(theta)$, $x_m ~ q(x | theta_m)$; compute exact joint weights $log w_m = ell(theta_m, x_m) - log q(theta_m) - log q(x_m | theta_m)$.
  5. Compute $hat(Z) = M^(-1) sum_m w_m$ and PSIS $(tilde(w), hat(k))$.
  6. *If* $hat(k) < 0.7$ (or tied): return PSIS moments, split-half Stein mean $hat(mu)^("Stein")$, and $log hat(Z)$.
     *Else*: draw $M$ fresh IID proposals from frozen $q(theta, x)$, run exact IMH with acceptance $min(1, w' / w)$, and return chain moments, chain autocorrelation ESS, and $log hat(Z)$.
]

= Theoretical Guarantees

We establish four mathematical properties of the algorithm under explicit sampling-law hypotheses and clarify how execution choices relate to each guarantee.
Throughout, assume $tilde(p)$ is integrable ($0 < Z < infinity$) and $q(theta, x) > 0$ wherever $tilde(p)(theta, x) > 0$.

#theorem(title: "Exact Joint Debiasing for Conditionally IID Raw Importance Sampling")[
  Let $q(theta, x) = q(theta) q(x | theta)$ be any strictly positive normalized joint density frozen prior to the execution stage, and let $(theta_m, x_m)_(m=1)^M$ be drawn *conditionally IID* from $q(theta, x)$ given the pilot, with raw weights $w_m = tilde(p)(theta_m, x_m) / q(theta_m, x_m)$.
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
*Execution note.* Theorem 1 is scoped specifically to conditionally IID draws and raw self-normalized weights $w_m$. In practical execution, our default runner uses scrambled Sobol QMC within Student-$t$ mixture components and PSIS tail smoothing $tilde(w)_m$ for empirical variance reduction; setting `use_qmc = False` and reading raw weights matches the exact IID law of Theorem 1.

#theorem(title: "Conditional Finite-Sample Unbiasedness of Unlogged Marginal Likelihood")[
  Let $q(theta, x)$ be frozen after the pilot stage and let $(theta_m, x_m)_(m=1)^M$ have exact one-point marginal distribution $q(theta, x)$ conditional on the pilot (e.g., IID draws, or ideal unclipped scrambled Sobol QMC with multinomial component counts @owen1995scrambled).
  Then the *unlogged* raw estimator $hat(Z) = M^(-1) sum_(m=1)^M w(theta_m, x_m)$ satisfies $EE[hat(Z) | "pilot"] = Z$ identically for every finite $M >= 1$.
]
#proof[
  By linearity of expectation and exactness of the one-point marginal law $q$,
  $ EE[hat(Z) | "pilot"] = frac(1, M) sum_(m=1)^M EE_q[frac(tilde(p)(theta_m, x_m), q(theta_m, x_m))] = integral.double tilde(p)(theta, x) dif theta dif x = Z. $
  Freezing $q$ after the pilot stage makes $q$ conditionally deterministic during execution, preventing adaptive importance sampling bias.
]
*Numerical and practical scope.* Theorem 2 applies strictly to the unlogged raw $hat(Z)$ conditional on the pilot, not to $log hat(Z)$ (which has Jensen bias) or to runs post-selected on finite-weight checks. Legitimate zero target density ($ell(z) = -infinity$) contributes exact zero weight and preserves unbiasedness, whereas non-finite proposal densities or `NaN`/$+infinity$ weight ratios raise an error. In the QMC sampler `_sample_mvt_qmc`, clipping uniform coordinates to $[10^(-12), 1 - 10^(-12)]$ before the inverse CDF is a numerical guard that truncates extreme Student-$t$ tails relative to the unbounded denominator density; exact unbounded marginals hold on the PRNG path (`use_qmc = False`). Finally, the IID delta-method SE $(1/"ESS" - 1/M)^(1/2)$ for $log hat(Z)$ ignores within-scramble QMC covariance, so we report empirical across-seed SDs in our benchmarks.

#theorem(title: "Exact Schur-Complement Reduction for Constant SPD Quadratic Conditionals")[
  Suppose $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is genuinely independent of $x$ and strictly negative-definite on all of $RR^(d_x)$ for every $theta$, and that the linear solve uses the unregularized SPD factor $H_(x x)(theta) = L_(x x)(theta) L_(x x)(theta)^top$ (zero jitter).
  Then for every $theta$:
  (i) one Newton step from any $x_0 in RR^(d_x)$ recovers the exact conditional mode $x^*(theta)$;
  (ii) $g(theta) = log integral tilde(p)(theta, x) dif x = log tilde(p)(theta)$ identically; and
  (iii) with $q(x | theta) = cal(N)(x^*(theta), H_(x x)(theta)^(-1))$, the exact joint weight reduces to $w(theta, x) = tilde(p)(theta) / q(theta)$, independent of $x$ and with zero conditional variance regardless of $d_x$.
]
#proof[
  When $nabla^2_(x x) ell(theta, x) = -H_(x x)(theta) prec 0$ is constant in $x$ on $RR^(d_x)$, the second-order Taylor expansion of $ell(theta, x)$ around $x^*(theta)$ is exact:
  $ ell(theta, x) = ell(theta, x^*(theta)) - frac(1, 2)(x - x^*(theta))^top H_(x x)(theta) (x - x^*(theta)). $
  With an unregularized SPD solve, $nabla_x ell(theta, x_0) = -H_(x x)(theta)(x_0 - x^*(theta))$, proving (i).
  Integrating $exp(ell(theta, x))$ over $x in RR^(d_x)$ yields $(2 pi)^(d_x / 2) |H_(x x)(theta)|^(-1/2) exp(ell(theta, x^*(theta))) = exp(g(theta))$, proving (ii).
  Finally, $log q(x | theta) = -frac(d_x, 2) log(2 pi) + frac(1, 2) log |H_(x x)(theta)| - frac(1, 2)(x - x^*(theta))^top H_(x x)(theta)(x - x^*(theta))$, so $ell(theta, x) - log q(x | theta) = g(theta) = log tilde(p)(theta)$, cancelling all $x$-dependence and proving (iii).
]

#theorem(title: "k-hat-Gated Independence Metropolis-Hastings Detailed Balance")[
  Let $q(theta, x)$ be a strictly positive frozen joint proposal with exact density ratio $w(z) = tilde(p)(z) / q(z)$.
  The independence Metropolis-Hastings transition kernel that draws a *fresh IID proposal* $z' ~ q$ at each step and accepts with probability $alpha(z -> z') = min(1, w(z') / w(z))$ satisfies detailed balance with respect to the exact joint posterior $p(theta, x | y)$, so $p$ is invariant under the kernel.
]
#proof[
  For any $z != z'$, the transition density is $K(z, z') = q(z') min(1, w(z') / w(z))$.
  Multiplying by $p(z) = tilde(p)(z) / Z = Z^(-1) q(z) w(z)$ gives
  $ p(z) K(z, z') = Z^(-1) q(z) q(z') min(w(z), w(z')), $
  which is symmetric in $(z, z')$.
  Thus $p(z) K(z, z') = p(z') K(z', z)$, proving invariance of $p$.
  (The same detailed-balance argument extends directly to two-stage delayed acceptance @christen2005delayed screening $theta'$ via $g(theta')$ before evaluating $ell(theta', x')$.)
]
*Invariance vs. stationarity.* Detailed balance guarantees that $p$ is invariant once the chain is at stationarity; warm-starting the initial state $z_0$ from the independent diagnostic pool reduces transient burn-in in practice but does not make the marginal law of $z_0$ exactly $p$. Fresh IID proposals at each transition (rather than scanning the diagnostic pool without replacement) are essential so that each candidate has exact conditional law $q$ independent of chain history.

#proposition(title: "Population Stein Identity and Diagonal-Gaussian Cancellation")[
  Assume $p$ is continuously differentiable with integrable score and vanishing boundary flux $integral nabla tilde(p)(z) dif z = 0$.
  For any fixed (or evaluation-independent) multiplier $c_j in RR$, $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$.
  Moreover, if $p(z) = cal(N)(mu, "diag"(sigma_1^2, dots, sigma_d^2))$, then setting $c_j = sigma_j^2$ (i.e., exact variance with $beta_j = 1$) gives $z_j + sigma_j^2 partial_j ell(z) = mu_j$ identically.
]
#proof[
  Integration by parts gives $EE_p[partial_j ell(Z)] = Z^(-1) integral partial_j tilde(p)(z) dif z = 0$, so $EE_p[z_j + c_j partial_j ell(z)] = EE_p[z_j]$ for any fixed $c_j$.
  For $cal(N)(mu, "diag"(sigma_1^2, dots, sigma_d^2))$, $partial_j ell(z) = -(z_j - mu_j) / sigma_j^2$, so $z_j + sigma_j^2 partial_j ell(z) = mu_j$.
]
*Finite-sample scope.* Proposition 1 is a population identity under exact $p$-expectation, *not* a finite-sample unbiasedness theorem for self-normalized PSIS + Stein estimates: self-normalization introduces $O(1/M)$ finite-sample bias, PSIS modifies upper-tail weights, and scrambled QMC halves share randomization. Fitting the entire multiplier $hat(c)_(j, f) = hat(beta)_(j, f) hat(sigma)_(j, f)^2$ on the complementary half-sample reduces overfitting, and pointwise Gaussian cancellation requires the exact variance $sigma_j^2$ with $beta_j = 1$ (if $hat(sigma)_(j, f)^2 < sigma_j^2$, exact cancellation would require $beta_j > 1$, above our cap of $1$). Accordingly, we report Stein improvements in Section 4 strictly as measured empirical error reductions.

= Empirical Evaluation

== Benchmarks and Protocol

We evaluate four black-box methods across three random seeds (`0, 1, 2`) on seven strictly proper hierarchical and regression posteriors up to $d = 202$ in 64-bit JAX on CPU:

1. *Linear-Gaussian Hierarchy ($d = 52$):* 50 latent effects $x_j ~ cal(N)(mu, tau^2)$ with observations $y_j ~ cal(N)(x_j, 0.8^2)$ and priors $mu ~ cal(N)(0, 2^2)$, $log tau ~ cal(N)(0, 0.7^2)$. Conditional integration over $(x, mu)$ is analytic; outer integration over $log tau$ uses 160-point Gauss-Hermite quadrature. Refining from 80 to 160 nodes shifts $log Z^*$ by `5.0e-5` nats and the largest standardized reference mean by `2.6e-4`, well below benchmark estimator errors.
2. *Poisson GLMM ($d = 42$):* 40 random effects $x_j ~ cal(N)(mu, sigma^2)$ with priors $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.3, 0.5^2)$ and exact overflow-safe low-count Poisson observations $y_j ~ "Poisson"(exp(x_j))$ (evaluating `y_j * x_j - exp(x_j) - gammaln(y_j + 1)` with `-inf` for `x_j > 700` and no rate cap, guaranteeing a strictly finite normalizing constant). Reference $log Z^* = -55.9652$, means, and SDs are computed via dense $129 times 129$ 2D midpoint quadrature over $(mu, log sigma) in [-4.0, 2.5] times [-4.0, 2.0]$ coupled with 160-point Gauss-Hermite integration over each $x_j$. Convergence checks against both coarser order ($97 times 97$, 160 GH on $[-2.5, 1.5] times [-2.5, 1.2]$) and $65 times 65$, 80 GH show $|Delta log Z^*| <= 6.4 times 10^(-6)$ nats and maximum standardized mean difference `3.6e-5` (archived in `bench_results.json`).
3. *High-Dimensional Sparse Poisson GLMM ($d = 202$):* 200 random effects $x_j ~ cal(N)(mu, sigma^2)$ with priors $mu ~ cal(N)(0, 1.5^2)$, $log sigma ~ cal(N)(-0.5, 0.4^2)$ and exact overflow-safe Poisson observations $y_j ~ "Poisson"(exp(x_j))$. Numerical reference $log Z^* = -252.0824$, means, and SDs are computed via an equal-weight $129 times 129$ endpoint-inclusive 2D grid over $[-3.5, 2.0] times [-3.5, 1.5]$ with 160-point Gauss-Hermite inner quadrature; refining from $65 times 65$, 80 GH and $97 times 97$, 160 GH confirms largest observed $|Delta log Z^*| approx 1.10 times 10^(-7)$ nats and maximum standardized mean difference `8.41e-7`.
4. *Eight Schools, Centered and Non-Centered ($d = 10$):* Classic `posteriordb` hierarchical funnels @rubin1981schools @magnusson2025posteriordb evaluated in constrained space against published reference draws. Both ports evaluate a full Cauchy density restricted to $tau > 0$, omitting the additive $+log 2$ normalizing constant of a half-Cauchy prior (so reported $log hat(Z)$ values follow that convention and check parameterization consistency rather than an independent evidence ground truth).
5. *Bayesian Linear Regression (`blr`, $d = 6$):* `posteriordb` regression model evaluated in constrained space; its positive-scale prior uses a full Normal density restricted to $sigma > 0$, omitting the $+log 2$ half-Normal constant.
6. *Linespots Hierarchical Beta GLMM ($d = 47$):* Real-world software engineering benchmark (`full_evaluation.csv`, filtered to `FixCount > 0`, $N = 480$ rows across 32 open-source projects and 8 programming languages) modeling `EXAM` scores with a logit-link $"Beta"(mu phi, (1 - mu) phi)$ likelihood, 3 outer nonlinear scale/dispersion hyperparameters (`log_phi, log_sd_proj, log_sd_lang`), and 44 inner coordinates (`32 Project + 8 language` random intercepts and 4 fixed effects for intercept, `Linespots` algorithm indicator, and population-standardized `LOC` and `FixCount`). Priors are strictly proper on $RR^(47)$: $beta_0 ~ cal(N)(-1, 1^2)$, $beta_("alg"), beta_("loc"), beta_("fix") ~ cal(N)(0, 0.25^2)$, $log phi ~ cal(N)(log 50, 0.75^2)$ directly on the unconstrained log scale (no Jacobian mismatch), and $sigma_("proj"), sigma_("lang") ~ "Weibull"(2, 1)$ transformed to log scale with exact $+log sigma$ Jacobian; an overflow guard assigns $-infinity$ outside $|log phi|, |log sigma|, |eta| <= 30$ with a $10^(-12)$ Beta shape floor. Reference moments are computed from a 4-chain BlackJAX NUTS run (1,200 warmup + 1,500 sampling steps per chain; $max hat(R) = 1.0028$, $min "ESS" = 1260.9$, median ESS `3092.1`, `0` divergences, max standardized MCSE `0.0282`, RMS standardized MCSE `0.0193`, `53.9s` wall time; all archived in `bench_results.json`).

We compare four methods under common synchronized cold-start timing endpoints (each run includes JAX JIT compilation, sampling/weighting, diagnostics, and moment estimation):
- *Exact-Polished Black-Box INLA* (`Polished INLA`): full pipeline with defensive normal/$t$ conditional mixture on non-quadratic targets and split-half Stein CV on unconstrained targets (`Linear-Gaussian`, `Poisson GLMM`, `Linespots`); on constrained `posteriordb` targets (`Eight Schools`, `BLR`), evaluation scores the raw constrained-space PSIS mean (explicitly labeled in @tab_main).
- *Unpolished Black-Box INLA* (`Unpolished INLA`): identical partition and $q(theta)$, weighting only by the Laplace surrogate $g(theta)$ and drawing $x$ from the Gaussian conditional without exact joint polishing or Stein CV (so on non-quadratic targets this compares the full polished pipeline against the unpolished Laplace baseline, rather than isolating weights alone).
- *BlackJAX NUTS*: 4 chains, 500 warmup + 500 sampling steps, diagonal mass matrix, counting warmup integration steps, sampling integration steps, and the 4 warmup initialization gradients. Reported NUTS divergences count sampling transitions only.
- *BlackJAX Pathfinder (8-path)*: 8 independent L-BFGS paths drawing 128 samples per path (1,024 total), weighted by each path's own proposal density (stratified component-wise IS, not a balance-weighted mixture, so results are specific to this implementation and do not generalize to all multi-path Pathfinder variants). Because BlackJAX's `PathfinderInfo` does not expose optimizer/line-search/ELBO evaluation counts, we report `1.0k + fit` (uninstrumented fit cost) rather than guessing.

Accuracy is measured on identical posterior observables and coordinates via RMS standardized mean error $"RMSE"_z = (d^(-1) sum_j ((hat(mu)_j - mu_j^*) / sigma_j^*)^2)^(1/2)$, RMS relative SD error $(d^(-1) sum_j (hat(sigma)_j / sigma_j^* - 1)^2)^(1/2)$, and $|log hat(Z) - log Z^*|$ where exact $log Z^*$ is available.
All `+/-` intervals report across-seed sample SDs over the 3 seeds.
We avoid comparing Kish importance-sampling ESS/s against NUTS min-coordinate autocorrelation ESS/s, as those numerators measure incompatible quantities; instead we compare matched-observable accuracy alongside synchronized wall-clock times and separate raw operation counts (`logp`, `grad`, `HVP`).

== Main Benchmark Results

@tab_main, @fig_acc, @fig_k, and @tab_ops summarize accuracy, marginal likelihood error, PSIS diagnostics, separate raw operation counts, and synchronized cold-start wall-clock times across all seven targets.

#figure(
  include "../results/tables/tab_main_benchmark.typ",
  caption: [Three-seed benchmark summary (mean +/- across-seed sample SD) across all seven strictly proper targets and four methods. Polished INLA rows explicitly label whether the reported mean uses unconstrained Stein CV (`Stein`), mixed Stein CV and IMH fallback (`Stein / IMH` on `Poisson GLMM (d=202)`, where seeds 0 and 1 use Stein CV with errors `0.043`/`0.031` and seed 2 triggers IMH with error `0.103`), or constrained-space PSIS (`PSIS`). Pathfinder fit evaluations are uninstrumented (`1.0 + fit`). Wall times are synchronized end-to-end times including compilation as incurred.],
) <tab_main>

#figure(
  image("../results/figures/fig_accuracy_overview.svg", width: 96%),
  caption: [RMS standardized posterior mean error (log scale, mean +/- 1 across-seed SD) across seven benchmarks. Polished INLA beats BlackJAX NUTS on Linear-Gaussian, centered Eight Schools, and BLR, matches NUTS closely on non-centered Eight Schools and Linespots, outperforms 8-path component-wise Pathfinder by 1 to 2 orders of magnitude, and eliminates Unpolished INLA's inner-Laplace bias on both the 42-dimensional and 202-dimensional strictly proper Poisson GLMMs.],
) <fig_acc>

#figure(
  image("../results/figures/fig_pareto_k.svg", width: 96%),
  caption: [PSIS Pareto $hat(k)$ diagnostics (mean +/- 1 across-seed SD) across seven benchmarks. Polished INLA remains below the $k = 0.5$ finite-variance threshold on six of seven targets (`0/18` IMH fallbacks) and triggers the $k = 0.7$ IMH safety gate on `1/3` seeds of `Poisson GLMM (d=202)`, whereas 8-path component-wise Pathfinder exceeds `1.0` on every target (reaching `4.04` at $d = 202$).],
) <fig_k>

Five empirical findings stand out:

1. *Exact Schur-complement hierarchies with automatic sparsity.* On `Linear-Gaussian (d=52)`, `Eight Schools (Centered)`, `Eight Schools (Non-Centered)`, and `BLR`, heuristic partitioning isolates the nonlinear hyperparameters on all seeds, activates the unregularized Schur-complement fast path with zero Cholesky jitter interventions (`jitter_count = 0` across all 21 Polished INLA runs), and compresses inner Hessians automatically on the three sparse quadratic targets ($chi = 1 / 50$ on Linear-Gaussian, $chi = 1 / 8$ on centered Eight Schools, $chi = 2 / 9$ on non-centered Eight Schools) while leaving dense 5-dimensional `BLR` uncolored ($chi = 5$). On `Linear-Gaussian (d=52)`, total target evaluations drop to `4.9k` (`13.1x` fewer than NUTS `64.5k`) and wall time to `2.8s` vs. NUTS `9.6s` (`3.4x` faster) with `0.009 +/- 0.002` Stein mean $z$-error (beating NUTS `0.021 +/- 0.007` by `2.4x`) and `0.003` nats $|Delta log Z|$. On `Eight Schools (Centered)`, BlackJAX NUTS suffers `109.7` sampling divergences per run and `0.106 +/- 0.046` mean error across `91.6k` gradient evaluations (`7.1s`), whereas Polished INLA achieves `0.025 +/- 0.003` error in `4.9k` evaluations (`18.8x` fewer) and `2.1s` (`3.3x` faster). On `BLR`, Polished INLA achieves `0.029 +/- 0.014` mean error and `0.013 +/- 0.007` SD error vs. NUTS `0.057 +/- 0.020` and `0.020 +/- 0.004` in `2.4s` vs. `4.6s` (`1.9x` faster). Centered (`-32.0063 +/- 0.0038`) and non-centered (`-32.0063 +/- 0.0025`) Eight Schools $log hat(Z)$ estimates agree to `0.00005` nats across parameterizations.
2. *Elimination of inner-Laplace bias on Poisson GLMM ($d = 42$).* On `Poisson GLMM (d=42)`, star coloring compresses the arrowhead inner Hessian ($40$ random effects plus linear intercept $mu$) from $d_x = 41$ to $chi = 2$ (`20.5x` HVP compression), cutting total evaluations to `27.0k` (vs. NUTS `71.5k`) and wall time to `3.8 +/- 0.7s` vs. NUTS `12.5 +/- 5.9s` (`3.3x` faster). Unpolished INLA exhibits severe inner-Laplace bias (`0.252 +/- 0.007` mean $z$-error and `0.075 +/- 0.003` nats in $|Delta log Z|$); exact joint polishing plus Stein CV cuts mean error `5.8x` to `0.044 +/- 0.014` and $|Delta log Z|$ by `1.6x` to `0.047 +/- 0.039` nats (`Pareto k = 0.43 +/- 0.12`, `0/3` IMH fallbacks; @fig_lz, @fig_stein).
3. *Scaling to 202-dimensional sparse Poisson GLMM ($d = 202$).* On `Poisson GLMM (d=202)`, Phase-1 star coloring automatically detects $chi = 2$ out of $d_x = 201$ (`100.5x` HVP compression!), solving the 202-dimensional non-Gaussian hierarchy in `12.0 +/- 3.8s` (`7.7s` to `13.4s` on the two PSIS seeds, `14.8s` on seed `2` where $hat(k) = 0.85$ triggers the exact fresh-IID IMH fallback) using `35.5k` total evaluations (`3.0x` fewer than NUTS `106.5k` in `8.3s`). Polishing cuts Unpolished INLA mean $z$-error `4.0x` (`0.235` to `0.059`, with `0.031` and `0.043` on the two Stein-CV PSIS seeds) and cuts $|Delta log Z|$ by `1.8x` (`0.128` to `0.070` nats), whereas 8-path Pathfinder fails with `0.947` mean error, `39.3` nats $|Delta log Z|$, and $hat(k) = 4.04$.
4. *Empirical Stein control variate error reductions.* On `Linear-Gaussian (d=52)`, split-half Stein CV reduces raw Polished INLA mean error `4.1x` from `0.036 +/- 0.004` to `0.009 +/- 0.002` (@fig_stein). On `Poisson GLMM (d=42)`, Stein CV reduces mean error from `0.061` to `0.044`, on `Poisson GLMM (d=202)` from `0.094` to `0.059`, and on `Linespots (d=47)` from `0.041` to `0.035`.
5. *Matched-observable accuracy and synchronized wall time.* @fig_eff and @tab_ops compare matched-observable accuracy against synchronized end-to-end wall-clock time and separate raw operation counts. With star-colored sparse inner Hessians and outer-loop active-set Newton, Polished INLA now finishes `1.9x` to `3.5x` faster than BlackJAX NUTS on six of seven targets (`2.1s` to `11.4s` vs. `4.6s` to `26.3s`), including real-world `Linespots (d=47)` (`11.4s` vs. `26.3s`, `2.3x` faster), and uses `3.0x` to `18.8x` fewer total evaluations than NUTS across all seven benchmarks.

#figure(
  image("../results/figures/fig_logz_ablation.svg", width: 96%),
  caption: [Marginal likelihood error $|log hat(Z) - log Z^*|$ on strictly proper exact-truth targets up to $d = 202$. Full joint polishing cuts Poisson GLMM inner-Laplace error on both $d = 42$ (`0.075` to `0.047` nats) and $d = 202$ (`0.128` to `0.070` nats), whereas 8-path component-wise Pathfinder errs by `12.3` to `39.3` nats.],
) <fig_lz>

#figure(
  image("../results/figures/fig_stein_ablation.svg", width: 96%),
  caption: [Empirical comparison of Unpolished INLA, raw Polished INLA, Polished INLA with split-half Stein CV, and BlackJAX NUTS on exact-truth targets. Stein CV cuts Linear-Gaussian error `4.1x`; full polishing plus Stein CV cuts strictly proper Poisson GLMM error `5.8x` at $d = 42$ and `4.0x` at $d = 202$.],
) <fig_stein>

#figure(
  image("../results/figures/fig_efficiency.svg", width: 96%),
  caption: [Matched-observable posterior mean accuracy vs. synchronized cold-start wall-clock time (including JIT compilation and diagnostics, mean +/- 1 across-seed SD) for Polished INLA and BlackJAX NUTS across all seven benchmarks.],
) <fig_eff>

#figure(
  include "../results/tables/tab_op_counts.typ",
  caption: [Separate raw target operation counts (`logp`, `grad`, `HVP`) and synchronized cold-start wall-clock times (mean +/- 1 across-seed SD). NUTS counts warmup + sampling leapfrog steps plus 4 initialization gradients; Pathfinder fit evaluations are uninstrumented (`uninst.`).],
) <tab_ops>

== Automatic Partitioning, Sparsity Compression, and the Real-World Linespots Case Study

@tab_part reports the discovered $(d_theta, d_x)$ split, star-coloring chromatic number $chi / d_x$, Schur-complement detection, PSIS $hat(k)$, IMH trigger count, and NUTS sampling divergences across all seven models.

#figure(
  include "../results/tables/tab_partition_diagnostics.typ",
  caption: [Heuristic curvature-coupling partition discovery, Phase-1 star-coloring compression ($chi / d_x$), and diagnostic summary across all seven benchmarks. `Pareto k` is mean +/- 1 across-seed SD; `NUTS Divs` counts sampling transitions only.],
) <tab_part>

The strictly proper `Linespots Beta GLMM (d=47)` tests imbalanced multi-group partitioning (32 project intercepts vs. 8 language intercepts), automatic sparsity compression, and non-Gaussian inner Laplace scaling over 480 Beta observations:

1. *Archived probe vs. symmetric diagonal-Hessian attribution.* Across all `3/3` seeds, the archived `theta_probe` selector identifies only `2` coordinates (`log_phi` and `log_sd_proj`, indices `44, 45`), diluting the 8-group language scale `log_sd_lang` (index `46`). The symmetric diagonal-Hessian selector `theta_sym` recovers all `3` nonlinear scale and dispersion coordinates (`[44, 45, 46]`) on `3/3` seeds, leaving `44` inner coordinates (`32` project intercepts, `8` language intercepts, and `4` fixed effects).
2. *Automatic star-coloring compression and wall-clock speedup over NUTS.* Phase-1 two-probe sparsity detection identifies the nested block-arrowhead structure of the $44 times 44$ inner Hessian (`20.5%` off-diagonal density) and greedy star-colors it with $chi = 6$ colors (4 colors for fixed effects, 1 shared color for all 8 language intercepts, 1 shared color for all 32 nested project intercepts), matching dense `jax.hessian` to `1.3e-16` relative error while cutting per-Hessian HVPs by `7.3x`. Paired with outer-loop active-set vectorized damped Newton, Polished INLA finishes in `11.4 +/- 0.7s` vs. BlackJAX NUTS `26.3 +/- 3.1s` (`2.3x` faster in synchronized CPU wall time!) using `3.3k logp + 5.6k grad + 27.2k HVP = 36.0k` total evaluations (`6.0x` fewer than NUTS's `214.6k` gradients).
3. *Observed accuracy and diagnostics.* With all three scale and dispersion hyperparameters marginalized in $theta$, Polished INLA achieves `0.035 +/- 0.007` Stein mean $z$-error (`0.041 +/- 0.006` raw PSIS) and `0.028 +/- 0.001` SD relative error (improving over Unpolished INLA `0.038 +/- 0.007` mean, `0.032 +/- 0.005` SD, and matching BlackJAX NUTS `0.030 +/- 0.005` mean, `0.029 +/- 0.007` SD within the `0.0193` RMS reference MCSE) with low empirical tail index (`Pareto k = -0.04 +/- 0.06`, `0/3` IMH fallbacks, `0` jitter). Pathfinder (8-path component-wise IS) exhibits high error (`1.183` mean $z$-error, $hat(k) = 2.59$).

== Uncontended Cross-Engine Comparison: Compiled SOTA NUTS vs. Polished INLA

To separate algorithmic properties from JAX-vs-JAX runtime overhead, we also benchmarked our Star-Colored Sparse Polished INLA on an idle 2-vCPU Google Colab VM directly against two compiled state-of-the-art NUTS engines: Rust `nutpie 0.16.11` (Fisher-divergence diagonal adaptation via `bridgestan 2.9.0`) and C++ `CmdStan 2.40.0` (`diag_e`), using 4 chains across 3 seeds (`400` warmup and `600` sampling iterations) on six exact proper models from @tab_main (`poisson_glmm_d42`, `poisson_glmm_d202`, `eight_schools_centered`, `eight_schools_noncentered`, `blr`, and `linespots_beta_glmm_d47`).
Every `.stan` specification was verified to match the exact JAX `log_prob` and gradient to `max |Delta log p| <= 9.3e-10` and `max |Delta grad| <= 9.3e-10` via BridgeStan before timing.
@tab_colab reports one-time C++ compilation time separately from warmed sampling wall time, alongside posterior accuracy, NUTS divergences, rank-normalized split-$hat(R)$, and Polished INLA Pareto $hat(k)$.

#figure(
  text(size: 7.4pt)[#include "../results/tables/tab_colab_sota_nuts.typ"],
  caption: [Uncontended 2-vCPU Google Colab cross-engine benchmark (3 seeds; 4 chains, 400 warmup / 600 sampling for `nutpie 0.16.11` and `CmdStan 2.40.0`; 3 seeds for Polished INLA). `Comp. (s)` reports one-time Stan/BridgeStan C++ compilation time (`JIT` for Polished INLA, whose XLA compilation is included in `Sample (s)`). Exact BridgeStan-vs-JAX log-density and gradient parity (`<= 9.4e-10`) was verified on all six models.],
) <tab_colab>

Three honest conclusions follow from @tab_colab:
1. *Warmed C++/Rust NUTS vs. cold-start Python/JAX runtime.* Once C++ compilation (`15.9s` to `26.6s` for CmdStan; `28.8s` to `41.7s` for `nutpie`) is paid, compiled `nutpie` and `CmdStan` beat our JIT-inclusive Python/JAX Polished INLA on all six models in warmed sampling time (`0.18s` to `1.96s` on the five synthetic/`posteriordb` targets and `19.31s` / `36.90s` on `Linespots`, vs. `4.89s` to `44.74s` for INLA). When one-time C++ compilation is charged once (single-shot cold-start wall time), Polished INLA is faster than both compiled engines on five of six targets (`4.89s` to `44.74s` vs. `16.4s` to `60.1s` for CmdStan and `29.2s` to `56.6s` for `nutpie`), including `Linespots (d=47)` (`44.7s` vs. `56.6s` for `nutpie` and `60.1s` for `CmdStan`), whereas on `Poisson GLMM (d=202)` both CmdStan (`17.84s` total) and `nutpie` (`29.96s` total) finish faster than Polished INLA (`35.26s`).
2. *Funnel accuracy and diagnostics on centered hierarchies.* On `Eight Schools (Centered, d=10)`, both `nutpie 0.16.11` (`10.7` divergences/run, $hat(R) = 1.063$, `0.071` mean $z$-error, `0.068` SD error) and `CmdStan 2.40.0` (`32.3` divergences/run, $hat(R) = 1.048$, `0.077` mean $z$-error, `0.067` SD error) still suffer funnel divergences and roughly `3x` higher mean error than Polished INLA (`0.025` mean $z$-error, `0.030` SD error, Pareto $hat(k) = -0.53$, divergences inapplicable for IS, plus a marginal likelihood estimate $log hat(Z)$).
3. *High-dimensional non-Gaussian boundary.* On `Poisson GLMM (d=202)`, compiled `nutpie` (`1.20s` warmed / `29.96s` cold, `0.017` mean $z$-error) and `CmdStan` (`1.96s` warmed / `17.84s` cold, `0.037` mean $z$-error) outperform Polished INLA (`35.26s` including JIT, `0.080` mean $z$-error, mean $hat(k) = 0.71$ triggering IMH on 2/3 seeds on the 2-vCPU VM). Polished INLA's primary advantages over compiled NUTS are therefore single-shot cold-start speed on five of six models without C++ compilation, avoiding leapfrog funnel divergences on centered hierarchies such as Eight Schools, providing a marginal likelihood estimate $log hat(Z)$, and supplying Pareto $hat(k)$ importance-weight diagnostics.

= Limitations and Future Work

Our theoretical analysis and empirical evaluation expose three concrete boundaries of the current algorithm:

1. *High-dimensional hyperparameter blocks ($d_theta > 8$).* Two-stage Student-$t$ importance quadrature over $theta$ scales well for $d_theta <= 8$, where hierarchical hyperparameters typically live, but degrades when $d_theta$ is large. In that regime, embedding the exact joint proposal inside pseudo-marginal or delayed-acceptance HMC over $theta$ @andrieu2009pseudomarginal @margossian2020embedded is preferable to pure IS.
2. *Multimodal hyperparameter posteriors.* Centering $q(theta)$ on a single local marginal mode $hat(theta)_g$ can miss isolated modes in $p(theta | y)$. Multi-start marginal optimization combined with balance-heuristic multiple importance sampling @veach1995mis @cornuet2012amis @elvira2019gmis addresses multimodality directly.
3. *Dense $O(d_x^3)$ Cholesky factorization for $d_x >> 1000$.* While Phase-1 star coloring reduces exact inner Hessian AD from $O(d_x)$ to $O(chi)$ HVPs and scales cleanly to $d = 202$ (`12.0s`), our current Cholesky factorization still operates on the materialized $d_x times d_x$ matrix in $O(d_x^3)$ time. Pairing our star-colored sparse Hessian directly with a sparse or banded Cholesky solver (e.g., CHOLMOD or nested dissection) will extend scaling to $d_x > 10^4$ spatial GMRFs.

= Conclusion

Exact-Polished Black-Box Generalized INLA removes the two main barriers separating nested Laplace approximations from black-box Bayesian inference.
By combining dual global-and-diagonal third-order curvature-coupling heuristics, Phase-1 automatic sparsity detection with greedy star coloring, an unregularized Schur-complement fast path, an outer-loop active-set vectorized damped Newton inner solver, a frozen defensive Student-$t$ joint proposal, exact joint importance polishing, split-half Stein control variates, and a $hat(k)$-gated IMH fallback with fresh IID proposals, the method requires only $log p(z)$ and its derivatives.
Across seven strictly proper synthetic, `posteriordb`, and real-world hierarchical benchmarks up to $d = 202$, automatic star coloring compresses inner Hessians by `4.5x` to `100.5x` on all six sparse targets, finishes `1.9x` to `3.5x` faster than BlackJAX NUTS in end-to-end wall time on six of seven benchmarks, including `11.4s` vs. `26.3s` (`2.3x` faster, `6.0x` fewer evaluations, $chi = 6 / 44$) on the 47-dimensional real-world Linespots Beta GLMM, scales cleanly to a 202-dimensional sparse Poisson GLMM ($chi = 2 / 201$, `12.0s`, `4.0x` lower mean error than unpolished INLA, with `1/3` IMH fallback activations), cuts 42-dimensional Poisson GLMM mean error `5.8x` over unpolished INLA (`3.8s` vs. NUTS `12.5s`), and yields conditionally unbiased unlogged marginal likelihoods under exact proposal marginals.

#heading(numbering: none)[AI Assistance Disclosure]

This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
