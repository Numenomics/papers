#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Euclidean Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) struggle on posteriors whose local curvature varies across the typical set, such as hierarchical funnels and curved ridges. Existing remedies force a trade-off between manual probabilistic-program rewrites, expensive per-step Riemannian or locally adaptive integrators, and high-budget black-box normalizing flows. We present a white-box compiler-pass reparameterization pipeline that operates directly on traced automatic-differentiation computation graphs (`jaxpr`) of arbitrary unconstrained log-density functions. In a strictly frozen Phase 1 prior to sampling, the compiler composes three exact, conditionally permutation-equivariant layers into a single unbounded diffeomorphism $T = T_"nc" compose T_"flat" compose T_"aff" : RR^d -> RR^d$: (1) white-box `jaxpr` dataflow taint analysis and second-order probing to construct per-child optimal partial non-centering maps with approximate Laplace-marginalized mode anchoring; (2) a unit-Jacobian depth-1 quadratic ridge-flattening layer identified from third- and fourth-order derivatives; and (3) symmetric square-root Laplace whitening paired with a 3-gradient empirical score-discrepancy gate ($rho_"aff" <= 0.40$) and tiered lightweight warmup (150 steps when $rho_"aff" <= 0.10$, 400 otherwise). Because $T$ is smooth, surjective, and frozen before Phase 2, standard Euclidean NUTS in flattened coordinates preserves exact post-warmup target invariance with zero per-step adaptation overhead. Across 11 benchmarks spanning synthetic pathologies (up to a 100-dimensional two-parent mixed hierarchical funnel), `posteriordb`, and two real-world case studies (a 47-dimensional hierarchical Beta GLMM and a 15-dimensional collinear Gamma regression), total-cost-accounted evaluation charging all Phase-1 probes, subgraph AD calls, and warmup initializations/steps yields 1.00x (identity restoration control) on non-centered Eight Schools and 5.1x to 1,719x gains in minimum bulk ESS per 1,000 gradients over diagonal NUTS (1.7x to 5,414x over dense NUTS) across the remaining 10 targets, with matched warmup ablations separating geometric from warmup-budget effects. In an uncontended 4-engine comparison on an idle AMD EPYC 7B12 VM against `nutpie 0.16.11` (Rust with Fisher-divergence adaptation), `CmdStan 2.40.0` (C++), and `BlackJAX NUTS`, Compiler-Reparam HMC outperforms the fastest baseline in warmed bulk ESS/s on all 6 benchmarked targets (3.85x to 273x on non-trivial geometries and 1.06x parity on non-centered Eight Schools).
  ],
  keywords: (
    "Hamiltonian Monte Carlo",
    "NUTS",
    "Automatic Reparameterization",
    "Partial Non-Centering",
    "Compiler Passes",
    "Measure Transport",
  ),
  bib-path: "/07-compiler-reparam-hmc/manuscript/references.bib",
)

= Introduction

Hamiltonian Monte Carlo (HMC) @duane1987hybrid @neal2011mcmc @betancourt2017conceptual and the No-U-Turn Sampler (NUTS) @hoffman2014nuts are standard inference engines in modern probabilistic programming systems such as Stan @carpenter2017stan, NumPyro @phan2019numpyro, and BlackJAX @cabezas2024blackjax. Euclidean HMC integrates Hamilton's equations with a constant mass matrix, which works well when the target log-density has nearly constant curvature across its typical set. When local curvature changes by orders of magnitude, as in centered hierarchical funnels @neal2003slice @betancourt2015hamiltonian or curved nonlinear ridges, a single global step size cannot resolve both high-curvature necks and wide tails. The sampler then suffers divergent transitions, poor effective sample size (ESS), and biased tail estimates.

Prior work tackles this geometric barrier along four distinct lines, each with a sharp practical cost:
+ *Symbolic probabilistic-program reparameterization:* Classical theory characterizes centered versus non-centered parameterizations (CP vs. NCP) and partial non-centering @roberts1997updating @papaspiliopoulos2003noncentered @papaspiliopoulos2007general @yu2011center. Automated tools such as SlicStan @gorinova2019slicstan and Variationally Inferred Parameterization (VIP) @gorinova2020automatic learn partial non-centering from high-level generative syntax, and Pyro/NumPyro expose manual effect handlers @bingham2019pyro @phan2019numpyro. These methods require a generative probabilistic-programming AST with explicit location-scale primitives and cannot inspect compiled `log_prob(theta)` callables or flatten non-hierarchical curved ridges.
+ *Riemannian and locally adaptive integrators:* Riemannian Manifold HMC @girolami2011riemann @betancourt2013general @brofos2021evaluating adapts a position-dependent metric tensor at every leapfrog step, at $O(d^3)$ cost per step. Delayed Rejection HMC @modi2024delayed, `autoMALA` @bironlattes2024automala, and within-orbit adaptive NUTS (WALNUTS) @bourabee2025walnuts adapt step sizes locally without reparameterization, paying extra rejected or sub-stepped gradient evaluations throughout sampling.
+ *Black-box transport maps and normalizing flows:* Triangular transport maps @marzouk2016sampling @parno2018transport @baptista2024representation and Neural Transport HMC (NeuTra) @hoffman2019neutra @gabrie2022adaptive warp geometry using learned bijections. Generic flows require $10^3$ to $10^5$ upfront variational gradient evaluations to learn structure that is already explicit in the computation graph, and bounded or poorly regularized flows can distort funnel tails.
+ *Linear mass-matrix and score preconditioning:* Pathfinder @zhang2022pathfinder and Fisher-divergence preconditioning in `nutpie` @seyboldt2026fisher achieve strong linear whitening across `posteriordb` @magnusson2025posteriordb, but affine maps cannot flatten state-dependent curvature in funnels or ridges.

*Our contribution.* We bridge symbolic reparameterization and measure transport with a white-box compiler pass that inspects the traced automatic-differentiation graph (`jaxpr`) @frostig2018compiling of an arbitrary JAX `log_prob` callable. Operating strictly in a frozen Phase 1 prior to sampling, the compiler synthesizes an explicit, smooth, surjective diffeomorphism $T = T_"nc" compose T_"flat" compose T_"aff" : RR^d -> RR^d$ with closed-form inverse and exact log-Jacobian determinant (conditionally permutation-equivariant under tie-free, full-axis conditions). Phase 2 executes plain Euclidean NUTS in the flattened coordinates $z = T^(-1)(theta)$ with zero per-step adaptation overhead and exact post-warmup target invariance.

Specifically, we make four contributions:
+ *White-box `jaxpr` taint analysis and closed-form partial non-centering (Pass 1):* By tracing which input coordinates flow into exponential primitives (`exp`), the compiler isolates candidate scale parents in one reverse-mode subgraph pass and analytically extracts per-child prior precision $A_i$, likelihood precision $B_i$, scale exponent $alpha_i$, and location-parent weights $c_(i m)$ under a local exponential-plus-constant precision model. It then computes the curvature-flattening partial non-centering exponent $lambda_i^* in [0, alpha_i]$ at a Laplace-marginalized scale anchor, mitigating joint-MAP collapse into funnel necks.
+ *Third/fourth-order ridge identification with depth-1 safety (Pass 2a):* For $d <= 40$, a score-nonlinearity gate skips near-Gaussian targets in 3 gradient evaluations. On curved ridges, centered second-difference screening ($h = 10^(-4)$) followed by exact third- and fourth-order directional derivatives identifies directed quadratic couplings $u_c = w_c + q u_p^2$ with unit Jacobian ($log |det D T_"flat"| = 0$), capped at DAG depth 1 to prevent $2^L$ polynomial explosion.
+ *Symmetric square-root whitening, empirical Pass-3 gate, and tiered warmup (Pass 2b / Pass 3):* Regularized symmetric square-root whitening $S = Sigma^(1/2)$ replaces order-dependent Cholesky factors, preserving conditional permutation equivariance. A 3-gradient permutation-invariant score-discrepancy probe $rho_"aff"$ uses empirical heuristic thresholds to disable $T_"aff"$ when $rho_"aff" > 0.40$ (restoring the identity map on non-centered MAP-inflation failures) and to select lightweight 150-step warmup when $rho_"aff" <= 0.10$.
+ *Total-cost-accounted empirical evaluation with matched ablations:* Charging every Phase-1 subgraph AD pass, probe, L-BFGS step, Hessian evaluation, warmup initialization, and leapfrog gradient to the denominator, we benchmark against diagonal NUTS, dense NUTS, and ungated Laplace-preconditioned NUTS across 11 models, including a paired identity control on `eight_schools_noncentered` and matched $W = 150$ versus $W = 400$ warmup ablations.

= Method and Theoretical Guarantees

Let $pi(theta) prop exp(ell(theta))$ be a smooth target density on $RR^d$ with computable log-density $ell(theta) = log p(theta)$ and exact automatic-differentiation derivatives. Our compiler constructs a frozen diffeomorphism $T : RR^d -> RR^d$, mapping flattened coordinates $z$ to target coordinates $theta = T(z)$, as the three-layer composition
$
  theta = T(z) = (T_"nc" compose T_"flat" compose T_"aff")(z),
  quad z mapsto^(T_"aff") w mapsto^(T_"flat") u mapsto^(T_"nc") theta.
$ <eq:comp>

== Exact Target Invariance and Phase Separation

#theorem(title: "Diffeomorphism Exactness and Zero-Overhead Phase Separation")[
  Suppose $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^1$-diffeomorphisms from $RR^d$ onto $RR^d$ whose parameters are frozen at the end of Phase 1. Define the pullback log-density
  $
    ell_z(z) = ell(T(z)) + log |det D T(z)|,
  $
  where $log |det D T(z)| = log |det D T_"aff"(z)| + log |det D T_"flat"(T_"aff"(z))| + log |det D T_"nc"(T_"flat"(T_"aff"(z)))|$.
  Then any Markov kernel $K$ that leaves $pi_z(d z) prop exp(ell_z(z)) d z$ invariant induces an exact stationary distribution $T_\# pi_z = pi$ on $RR^d$. Moreover, because $T$ is frozen before Phase 2, no diminishing-adaptation condition is required and every Phase-2 HMC/NUTS step incurs only $O(d^2)$ deterministic transformation cost.
]

#proof[
  Because $T_"nc"$, $T_"flat"$, and $T_"aff"$ are each smooth bijections onto $RR^d$ with nonsingular Jacobians everywhere (the compiler removes all scale and location parents from the child set, ridge shears have unit determinant, and the eigenvalue-clipped symmetric affine factor is invertible), their composition $T$ is a global $C^1$-diffeomorphism on $RR^d$. By the change-of-variables formula, for any measurable set $A subset RR^d$,
  $
    integral_(T^(-1)(A)) exp(ell_z(z)) d z
    = integral_(T^(-1)(A)) exp(ell(T(z))) |det D T(z)| d z
    = integral_A exp(ell(theta)) d theta.
  $
  Hence $Z_z = integral_(RR^d) exp(ell_z(z)) d z = Z$, and if $Z ~ pi_z$, then $T(Z) ~ pi$. Stationarity applies to the fixed post-warmup Markov kernel $K$ (window adaptation still modifies step size and mass matrix during discarded warmup). Freezing $T$ eliminates adaptation bias during sampling, though ergodicity still depends on regularity properties of the target $ell_z$.
]

== Pass 1: White-Box `jaxpr` Taint Analysis and Optimal Partial Non-Centering

*Static graph inspection and taint filtering.* Given a JAX callable `log_prob`, Pass 1 traces its intermediate representation `jaxpr` @frostig2018compiling at $theta = 0$ (zero target gradient evaluations). If no exponential primitive (`exp`, `exp2`, `expm1`) appears anywhere in the `jaxpr` or its nested sub-expressions, Pass 1 terminates immediately with $T_"nc" = "Id"$ at zero gradient cost. When exponential primitives are present, Pass 1 constructs a sub-`jaxpr` returning the inputs of top-level `exp`-family equations and evaluates one reverse-mode subgraph gradient at $x_"probe" = 0.13 bold(1)$ (metered explicitly as 1 subgraph AD evaluation). Coordinates with zero gradient at $x_"probe"$ are pruned. This heuristic point probe can miss stationary or canceling dependencies: for example, on $-exp((x_0 - 0.13)^2 + x_1) - ||x||^2$, the derivative with respect to $x_0$ vanishes at $x_0 = 0.13$, so the probe returns only coordinate 1; likewise, nested sub-`jaxpr` `exp` nodes are detected by the presence check while input extraction inspects top-level equations. On the 47-dimensional Linespots Beta GLMM (where `jax.nn.sigmoid` lowers to `logistic` rather than `exp`), this taint pass narrows 47 coordinates down to 3 candidates ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$) in 1 subgraph AD call.

*Analytical precision decomposition.* Consider a centered hierarchical group with log-scale parent $theta_k$, optional location parent $theta_m$ (weight $c_(i m)$), and child $theta_i$ whose local diagonal precision follows the exponential-plus-constant form
$
  P_(i i)(theta) = -(partial^2 ell)/(partial theta_i^2)(theta) = A_i exp(-2 alpha_i theta_k) + B_i.
$
Evaluating the negative Hessian $P(t e_k)$ at four axis points $t in {-2, -1, 0, +1}$ along candidate axis $e_k$ cancels $B_i$ in consecutive differences $Delta_i(t) = P_(i i)(t e_k) - P_(i i)((t+1) e_k) = A_i (1 - e^(-2 alpha_i)) e^(-2 alpha_i t)$. Under this assumed local form, $r_i = Delta_i(-2) / Delta_i(-1) = Delta_i(-1) / Delta_i(0) = e^(2 alpha_i)$ recovers $alpha_i = 1/2 log r_i$, $A_i = Delta_i(-1) / (e^(2 alpha_i) - 1)$, and $B_i = max(P_(i i)(0) - A_i, 0)$; these four probes identify the parameters under the assumed form but cannot verify that form globally. Location-parent hubs (such as the global mean $mu$ in Eight Schools) are separated from children by their multi-child negative off-diagonal couplings in $P(-2 e_k) - P(-1 e_k)$, and each child's location weight is recovered via $c_(i m) = -(P_(i m)(-2 e_k) - P_(i m)(-1 e_k)) / Delta_i(-2)$.

#theorem(title: "Optimal Local Curvature-Flattening Partial Non-Centering")[
  Let child $theta_i$ have local diagonal precision $P_(i i)(theta) = A_i e^(-2 alpha_i theta_k) + B_i$ with $A_i > 0, B_i >= 0$, and define the partial non-centering bijection
  $
    theta_i = c_(i m) u_m + exp(lambda_i (u_k - c_k)) u_i,
    quad theta_k = u_k, quad theta_m = u_m,
  $ <eq:pnc>
  centered at reference scale $c_k in RR$. The transformed diagonal precision $tilde(P)_(i i)(u) = -(partial^2 ell_u)/(partial u_i^2)$ satisfies
  $
    lr((partial log tilde(P)_(i i))/(partial u_k) |)_(u_k = c_k) = 0
    quad <==> quad
    lambda_i^* = alpha_i (A_i e^(-2 alpha_i c_k)) / (A_i e^(-2 alpha_i c_k) + B_i) in [0, alpha_i].
  $ <eq:lambda_opt>
]

#proof[
  Under @eq:pnc, $partial theta_i / partial u_i = exp(lambda_i (u_k - c_k))$ is independent of $u_i$, so the diagonal precision transforms as $tilde(P)_(i i)(u) = exp(2 lambda_i (u_k - c_k)) P_(i i)(theta) = exp(2 lambda_i (u_k - c_k)) (A_i e^(-2 alpha_i u_k) + B_i)$. Taking logarithms and differentiating with respect to $u_k$ gives
  $
    (partial log tilde(P)_(i i))/(partial u_k)
    = 2 lambda_i - 2 alpha_i (A_i e^(-2 alpha_i u_k)) / (A_i e^(-2 alpha_i u_k) + B_i).
  $
  Setting this derivative to zero at $u_k = c_k$ yields @eq:lambda_opt uniquely.
]

Theorem 2 recovers the classical Bayesian shrinkage factor of @papaspiliopoulos2007general directly from automatic differentiation without generative PPL annotations: data-poor children ($B_i << A_i e^(-2 alpha_i c_k)$) receive $lambda_i^* -> alpha_i$ (full non-centering), whereas data-rich children ($B_i >> A_i e^(-2 alpha_i c_k)$) receive $lambda_i^* -> 0$ (staying centered to avoid inverted funnels).

*Approximate Laplace-marginalized scale anchoring and deployed exponent rules.* A failure mode of joint MAP estimation on hierarchical models is that centered coordinates collapse toward the neck ($tau -> 0$), while non-centered coordinates inflate $tau -> infinity$ to shrink standardized effects toward zero. To obtain an anchor $c_k$ closer to the marginal scale mode, Pass 1 maximizes the diagonal-block Laplace-marginalized objective in fully non-centered coordinates,
$
  ell_"marg"(u) = ell_"full_nc"(u) - 1/2 sum_i log(A_i + B_i e^(2 alpha_i u_(k(i)))),
$ <eq:marg>
and clips the resulting anchor to $c_k in [-4, 4]$. Two approximations enter @eq:marg: replacing the child-block log-determinant by the sum of diagonal log-precisions assumes a diagonal child precision block, and for nonlinear likelihoods (such as the Linespots Beta GLMM) integrating out children via their local curvature is itself a Laplace approximation; moreover, a marginal mode need not coincide with a typical posterior draw. Scale parents whose marginal Laplace standard deviation satisfies $alpha_k sigma_k < 0.20$ are gated off. For remaining children, the deployed algorithm computes the prior precision fraction $f_i = A_i e^(-2 alpha_i c_k) / (A_i e^(-2 alpha_i c_k) + B_i)$, drops children with $f_i < 0.08$ (leaving them centered), snaps children with $f_i > 0.80$ to full non-centering ($lambda_i = alpha_i$), and otherwise sets $lambda_i = alpha_i f_i$. When any detected hierarchical children remain centered or partially centered ($lambda_i < alpha_i$), the same diagonal volume penalty is retained during Phase-1 mode and Hessian estimation for Pass 2b (and that penalized Hessian is passed to the Pass-2a nonlinearity check alongside the unpenalized score $nabla ell_u$); Phase-2 sampling always targets the exact unpenalized pullback density.

The Pass-1 bijection $T_"nc"$ has exact $O(d)$ inverse $u_i = exp(-lambda_i (theta_k - c_k)) (theta_i - c_(i m) theta_m)$ and exact log-Jacobian determinant $log |det D T_"nc"(u)| = sum_i lambda_i (u_(k(i)) - c_(k(i)))$.

== Pass 2a: Third/Fourth-Order Ridge Flattening with Depth-1 Safety

After Pass 1 produces $ell_u(u)$, Pass 2a first applies a dimension guard: for $d > 40$ (including `linespots_beta_glmm` at $d=47$ and `ill_cond_gaussian_100d` at $d=100$), Pass 2a exits immediately before evaluating any score residual. For $2 <= d <= 40$, Pass 2a checks whether significant nonlinear curvature remains via a permutation-equivariant two-point score-nonlinearity test around $u^*$ (3 gradient evaluations); targets with relative score residual below $0.25$ skip Pass 2a.

When the gate triggers, Pass 2a screens the third-derivative slice $T_(i, j, j) = -(partial^3 ell_u)/(partial u_j^2 partial u_i)(u^*)$ via centered second finite differences of the score along each coordinate axis at step size $h = 10^(-4)$ ($2 d$ gradient evaluations), detecting strongly asymmetric directed couplings $j -> i$ where $|T_(i, j, j)| > 5 (|T_(j, i, i)| + 10^(-3))$. Exact nested directional AD is then applied only to selected edges to extract $q$.

#proposition(title: "Local Third/Fourth-Order Ridge Recovery and Exact Unit Jacobian")[
  Suppose $-ell_u(u) = b (u_c - q u_p^2)^2 + R(u)$ in a neighborhood of $u^*$, where the remainder $R$ satisfies both $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$ and $(partial^4 R)/(partial u_p^4)(u^*) = 0$, and $T_(c, p, p)(u^*) = -4 b q != 0$. Then at $u^*$,
  $
    T_(c, p, p) = -(partial^3 ell_u)/(partial u_p^2 partial u_c) = -4 b q,
    quad
    Q_(p, p, p, p) = -(partial^4 ell_u)/(partial u_p^4) = 24 b q^2,
  $
  so $q = -Q_(p, p, p, p) / (6 T_(c, p, p))$ independently of the ridge stiffness $b$. When a parent $p$ has $m > 1$ children $c_1, dots, c_m$, $Q_(p, p, p, p) = 24 sum_(r=1)^m b_r q_r^2$, so equal splitting $q_r = -Q_(p, p, p, p) / (6 m T_(c_r, p, p))$ recovers each $q_r$ exactly precisely when the products $b_r q_r^2$ are constant across $r$ (for example, $(b_1, q_1) = (4, 1)$ and $(b_2, q_2) = (1, 2)$ recover both coefficients exactly despite distinct stiffnesses and coefficients). Note that this derivative identity governs the raw ratio before deployed edge selection, clipping to $[-5, 5]$, and dropping magnitudes $|hat(q)| <= 0.15$. Independently of whether the fitted coefficients $hat(q)_(p -> c)$ are exact, for any acyclic edge set $E$ assigning at most one parent $p(c)$ to each child $c$, the map $T_"flat"$ defined by $u_c = w_c + hat(q)_(p(c) -> c) u_(p(c))^2$ (and $u_j = w_j$ for non-children) has unit triangular Jacobian, hence $log |det D T_"flat"(w)| = 0$ identically, with exact $O(d)$ inverse $w_c = u_c - hat(q)_(p(c) -> c) u_(p(c))^2$. Restricting $E$ to DAG depth 1 (no node is both parent and child) bounds the polynomial degree of $T_"flat"$ by 2 and prevents $2^L$ floating-point overflow on deep chains.
]

#proof[
  Expanding $b(u_c - q u_p^2)^2 = b u_c^2 - 2 b q u_c u_p^2 + b q^2 u_p^4$ and using $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$ and $(partial^4 R)/(partial u_p^4)(u^*) = 0$ yields $T_(c,p,p) = -4 b q != 0$ and $Q_(p,p,p,p) = 24 b q^2$, so $-Q_(p,p,p,p)/(6 T_(c,p,p)) = q$. (Both remainder conditions are necessary: adding a bounded term $epsilon sin(u_c) cos(u_p)$ leaves $Q_(p,p,p,p)$ unchanged at the origin while perturbing $T_(c,p,p)$.) For the Jacobian, ordering coordinates topologically makes $D T_"flat"(w)$ unit lower-triangular with unit diagonal for any finite coefficients $hat(q)_(p -> c)$, giving $det D T_"flat"(w) = 1$ identically. At DAG depth 1, every parent satisfies $u_p = w_p$, so $u_c = w_c + hat(q) w_p^2$ has total degree at most 2.
]

== Pass 2b and Pass 3: Symmetric Whitening, Empirical Score Gate, and Tiered Warmup

Pass 2b locates the mode $w^*$ of the flattened density (with the diagonal Laplace marginalization penalty active only if Pass 1 left centered/partially centered hierarchical children) and computes the regularized precision $P = -1/2 (H(w^*) + H(w^*)^T)$ with eigenvalues clipped to $[max(10^(-4), 10^(-6) lambda_"max"), 10^8]$. Rather than a lower-triangular Cholesky factor, which depends on coordinate ordering, Pass 2b constructs the symmetric positive-definite square root
$
  S = V "diag"(lambda_j^(-1/2)) V^T,
  quad w = T_"aff"(z) = w^* + S z,
  quad log |det D T_"aff"(z)| = -1/2 sum_(j=1)^d log lambda_j.
$

*Pass-3 empirical score-discrepancy gate.* On already non-centered hierarchical models with heavy-tailed scale priors (such as `eight_schools_noncentered`), joint-MAP estimation inflates the log-scale mode well above the posterior typical set, causing local curvature $P(w^*)$ to over-shrink standardized effects and introduce spurious off-diagonal couplings. Pass 3 evaluates the candidate whitened pullback score $nabla ell_z(z)$ at $z = 0$ and $z = plus.minus u_bold(1)$, where $u_bold(1) = bold(1) / sqrt(d)$ (3 gradient evaluations), and measures the discrepancy against the standard-normal score $-z$:
$
  rho_"aff" = sqrt(1/2 sum_(s in {-1, +1}) ||nabla ell_z(s u_bold(1)) - nabla ell_z(0) + s u_bold(1)||_2^2).
$ <eq:rho_aff>
While an exact Gaussian pullback satisfies $rho_"aff" = 0$, the converse does *not* hold: $rho_"aff" = 0$ neither certifies Gaussianity nor guarantees no harm. For example, on $ell(x) = -||v||^2/2 - 10^4 (v_1 - v_2)^4$ with $v = x - (2, 2)$, the quartic term and its score vanish identically along $plus.minus u_bold(1)$, yielding $rho_"aff" = 0$ and selecting $W = 150$ regardless of how large the quartic stiffness grows. Moreover, subtracting $nabla ell_z(0)$ in @eq:rho_aff hides any constant score offset, and the probe norm $||plus.minus u_bold(1)||_2 = 1$ differs from the $sqrt(d)$ root-mean-square radius of a $d$-dimensional standard Gaussian. Accordingly, we treat $rho_"aff" <= 0.40$ (and $kappa(P) >= 2.0$ or $||w^*||_2 / sqrt(d) >= 0.5$) strictly as an *empirical heuristic gate* for retaining $T_"aff"$ versus setting $T_"aff" = "Id"$.

*Tiered lightweight warmup.* Similarly, Phase 2 uses $rho_"aff" <= 0.10$ as an empirical heuristic threshold for selecting a three-tier warmup schedule: (Tier 1) if $T_"aff"$ is active and $rho_"aff" <= 0.10$, run 150 window-adaptation warmup steps; (Tier 2) if $T_"aff"$ is active with $0.10 < rho_"aff" <= 0.40$, retain 400 warmup steps; (Tier 3) if $T_"aff"$ is gated off ($rho_"aff" > 0.40$), retain 400 warmup steps. When all three passes are inactive ($T = "Id"$), the benchmark harness bypasses the wrapper and passes the original `log_prob` callable directly to NUTS. All Phase-1 and Phase-2 warmup gradients remain fully charged in total-cost accounting, and Section 3 separates geometric gains from warmup-budget reductions via matched $W = 150$ versus $W = 400$ ablations.

#proposition(title: "Conditional Permutation Equivariance")[
  Let $Pi$ be any $d times d$ permutation matrix and let $tilde(ell)(tilde(theta)) = ell(Pi^T tilde(theta))$. Suppose that (i) $d <= 64$ so Pass 1 uses exact full-axis `grad(-trace(H))` screening rather than fixed Rademacher probes, and (ii) Passes 1 and 2a produce unique-maximum, equivariant parent/edge selections with no exact ties (so $tilde(T)_"nc"(Pi u) = Pi T_"nc"(u)$ and $tilde(T)_"flat"(Pi w) = Pi T_"flat"(w)$). Then Pass 2b and Pass 3 preserve exact deterministic permutation equivariance: $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ and $T_(tilde(ell))(Pi z) = Pi T_ell(z)$ for all $z in RR^d$.
]

#proof[
  Conditional on equivariant Pass-1 and Pass-2a maps, the flattened log-density satisfies $tilde(ell)_w(Pi w) = ell_w(w)$. L-BFGS initialized at $0$ is equivariant under orthogonal transformations, so $tilde(w)^* = Pi w^*$, $tilde(P) = Pi P Pi^T$, and the unique positive-definite square root satisfies $(Pi P Pi^T)^(-1/2) = Pi P^(-1/2) Pi^T$, giving $tilde(T)_"aff"(Pi z) = Pi T_"aff"(z)$. In Pass 3, because $Pi u_bold(1) = u_bold(1)$ for every permutation matrix $Pi$ and the Euclidean norm is orthogonally invariant, $nabla tilde(ell)_z(s u_bold(1)) = Pi nabla ell_z(s u_bold(1))$ and $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ identically. Hence the gate decision, warmup tier, and composed map commute with $Pi$.
]

*Scope and counterexamples.* Unconditional deterministic permutation equivariance does *not* hold when conditions (i) or (ii) fail. On the symmetric 3D target $ell(x, y, c) = -(x^2 + y^2)/2 - 4(c - x^2 - y^2)^2$ (invariant under exchanging $x$ and $y$), Pass 2a's strict-inequality maximum in edge selection picks the first maximal candidate `((0, 2, 1.0),)`. Swapping coordinates 0 and 1 therefore changes which physical parent enters the shear, and subsequent symmetric affine whitening cannot restore the broken exchange symmetry. Pass 1 similarly breaks exact ties by coordinate iteration order, and for $d > 64$ its 6 fixed-seed Rademacher probes do not permute with coordinates. Crucially, however, *exact pushforward to the target* holds unconditionally by Theorem 1: regardless of tie-breaking or dimension, the frozen pullback always satisfies $T_\# pi_z = pi$.

#algorithm(title: "White-Box Compiler-Pass Reparameterization Pipeline")[
  *Input:* Traceable JAX log-density `log_prob`, dimension $d$. \
  *Phase 1 (Frozen Compilation; all gradient evaluations metered):*
  + Trace `jaxpr` at $0$. If no `exp`-family primitive exists, set $T_"nc" = "Id"$ (0 grads). Otherwise run 1-pass `jaxpr` taint analysis to obtain candidate scale parents $cal(S)_"exp"$.
  + Probe $P(t e_k)$ at $t in {-2, -1, 0, +1}$ for $k in cal(S)_"exp"$; extract $(alpha_i, A_i, B_i, c_(i m))$, maximize @eq:marg to estimate $(c_k, sigma_k)$, gate by $alpha_k sigma_k >= 0.20$, and assemble $T_"nc"$ using @eq:lambda_opt.
  + Compute mode $u^*$ and Hessian $H_u$ of $ell_u$ (using Laplace marginalization if centered/partial children remain).
  + Run 3-grad score-nonlinearity gate; if triggered, identify depth-1 directed ridges via $q = -Q_(p,p,p,p)/(6 T_(c,p,p))$ to assemble unit-Jacobian $T_"flat"$.
  + Fit candidate symmetric square-root whitening $T_"aff"(z) = w^* + S z$ in $w$-space; evaluate the 3-grad Pass-3 discrepancy $rho_"aff"$ @eq:rho_aff. If $rho_"aff" > 0.40$ (or $kappa(P) < 2$ and $||w^*||_2/sqrt(d) < 0.5$), set $T_"aff" = "Id"$. Freeze $T = T_"nc" compose T_"flat" compose T_"aff"$ and set warmup $W = 150$ if $T_"aff"$ is active with $rho_"aff" <= 0.10$, else $W = 400$.
  *Phase 2 (Exact Sampling):*
  + Run standard window-adapted Euclidean NUTS ($W$ warmup steps) on $ell_z(z) = ell(T(z)) + log |det D T(z)|$; return $theta = T(z)$.
]

= Verification and Experimental Setup

== Unit Verification Suite

Before running MCMC benchmarks, a 17-test verification suite (`test_compiler_reparam.py`) checks mathematical, accounting, and diagnostic invariants in `float64` across synthetic funnels, mixed hierarchical funnels (12D and 100D two-parent), Rosenbrock, ill-conditioned Gaussians, and `posteriordb` models:
+ *Round-trip invertibility:* $||T^(-1)(T(z)) - z||_infinity <= 10^(-13)$ and scaled $||T(T^(-1)(theta)) - theta||_infinity / max(1, ||theta||_infinity) <= 10^(-13)$ across all targets.
+ *Jacobian parity:* Analytical $log |det D T(z)|$ matches `jax.jacfwd` to $<= 10^(-11)$ and central finite differences to $<= 10^(-6)$.
+ *Target invariance:* $|ell_z(T^(-1)(theta)) - log |det D T(T^(-1)(theta))| - ell(theta)| <= 10^(-11)$.
+ *Conditional permutation equivariance and gate invariance:* On tie-free targets with $d <= 64$ (including `eight_schools_centered` and `eight_schools_noncentered`), random coordinate permutations $Pi$ satisfy $||T_(tilde(ell))(Pi z) - Pi T_ell(z)||_infinity <= 10^(-6)$ and $|rho_"aff"(tilde(ell)) - rho_"aff"(ell)| <= 10^(-6)$ with identical active pass counts and warmup tiers.
+ *Selective multi-parent detection, identity bypass, and `GradCounter`:* On the 12D mixed funnel, Pass 1 assigns $lambda_i = 1.00$ to all 5 data-poor groups and $lambda_i = 0$ to all 5 data-rich groups; on the 100D two-parent funnel, `jaxpr` taint isolates coordinates `(98, 99)` out of 100, non-centers all 88 data-poor children, and leaves all 8 data-rich children centered; on `eight_schools_noncentered`, Pass 3 detects $rho_"aff" = 0.549 > 0.40$, disables $T_"aff"$, sets `is_identity = True`, and meters the Pass-1 subgraph AD evaluation (skipped when `enable_nc = False`).
+ *Convergence diagnostics:* Validates average-tie ranking on repeated states, `NaN` reporting and `diag_invalid_coords` tracking on stuck constant chains, and `ESS > C N` on negatively correlated antithetic AR(1) chains.

== Benchmark Suite and Total-Cost Accounting

We evaluate four samplers in BlackJAX (v1.7.1, JAX v0.12.1, CPU `float64`) across 3 random seeds, each with 4 parallel chains and 600 post-warmup draws (2,400 draws per seed, 7,200 retained transitions across 3 seeds, target acceptance rate 0.8); baselines use 400 window-adaptation warmup steps, while Compiler-Reparam + NUTS uses its Pass-3 tiered warmup schedule (150 steps when $T_"aff"$ is active and $rho_"aff" <= 0.10$, 400 steps otherwise):
+ *NUTS (Diag):* Standard BlackJAX window-adapted NUTS with diagonal mass matrix.
+ *NUTS (Dense):* Standard BlackJAX window-adapted NUTS with dense mass matrix.
+ *Laplace + NUTS:* Ungated affine-only symmetric square-root Laplace preconditioning ($T_"aff"$ alone, Pass-1 inspection skipped, 400 warmup) + diagonal NUTS.
+ *Compiler-Reparam + NUTS:* Full white-box compiler ($T_"nc" compose T_"flat" compose T_"aff"$ with empirical Pass-3 gate and tiered warmup) + diagonal NUTS. When `is_identity` is true (all three passes inactive, as on `eight_schools_noncentered`), the harness bypasses the wrapper and passes the exact same `log_prob` callable and initial states as NUTS (Diag) as a paired identity control.

*Total-cost accounting and diagnostics.* Every Phase-1 target evaluation is charged in weighted gradient-evaluation equivalents: 1 `value_and_grad` call = 1 grad, 1 `jaxpr` subgraph taint AD pass = 1 grad, 1 nested directional AD call = 4 grads, 1 full $d times d$ Hessian or `grad(trace(H))` = $2 d$ grads. Because these weights are conventions, `bench_results.json` and `compiler_summary.csv` also record raw primitive counts (`plain_grad`, `hessian`, `trace_hess_grad`, `subgraph_ad`, `directional_ad`). Phase-2 warmup accounting includes the 4 initial `value_and_grad` evaluations (1 per chain) alongside all warmup leapfrog steps; `total_grad_evals = compile_grad_evals + warmup_grad_evals + sampling_grad_evals`, charged once per 4-chain seed. Wall-clock times include initialization, JIT compilation, adaptation, sampling, and inverse mapping (synchronized before stopping the timer), and can vary with fixed method order, cache state, and CPU load; we therefore report effective draws per second (`ESS/s`) alongside total wall time. Convergence and efficiency follow Vehtari et al. (2021) @vehtari2021rank: average-tie rank normalization (`scipy.stats.rankdata(..., method="average")`), folded split-$hat(R)$, Geyer's initial monotone positive sequence bulk-ESS without an artificial `ESS <= C N` cap (allowing antithetic chains to exceed $C N$, bounded at $10 C N$), and 5%/95% quantile tail-ESS. Constant or non-finite coordinates yield `NaN` and are tallied in `diag_invalid_coords` rather than substituted with arbitrary constants. Speedup ratios against baselines with $hat(R) >= 1.4$ (or `NaN` from stuck chains) reflect baseline failure under the fixed budget rather than time to equal accuracy.

*Eleven benchmark targets and estimands:*
+ *Synthetic pathologies (6):* 10D and 20D Neal's centered funnel (exact marginal child SD $exp(2.25)$ from $EE[exp(v)]$ for $v ~ cal(N)(0, 9)$); 12D mixed hierarchical funnel (5 data-poor groups with $sigma_y = 10$ and 5 data-rich groups with $sigma_y = 0.05$); 100D two-parent mixed hierarchical funnel (96 group effects across two families: 48 data-poor in Family A, 40 data-poor and 8 data-rich with $sigma_y = 0.1$ in Family B, plus 2 location hubs and 2 log-scale parents); 10D block Rosenbrock (five coupled 2D banana pairs, $b = 50$, with exact analytic marginals $X ~ cal(N)(1, 1)$ and $Y | X ~ cal(N)(X^2, 1/100)$ giving means $(1, 2)$ and variances $(1, 6.01)$); and 100D rotated ill-conditioned Gaussian ($kappa = 10^4$, exact covariance reference).
+ *`posteriordb` (3):* `eight_schools_centered` ($d=10$), `eight_schools_noncentered` ($d=10$), and Bayesian linear regression `blr` ($d=6$), scored against published reference moments @magnusson2025posteriordb (reporting both standardized mean error $|hat(mu)_i - mu_i| / sigma_i$ and relative SD error $|hat(sigma)_i - sigma_i| / sigma_i$). Both Eight Schools targets include positive-scale Jacobians; accuracy on `eight_schools_noncentered` reconstructs the 8 school effects to match the reference parameter names, whereas MCMC diagnostics operate on raw unconstrained target coordinates (so CP and NCP efficiency rankings reflect raw target spaces rather than a single shared scientific estimand).
+ *Real-world case studies (2):* (a) *Linespots Hierarchical Beta GLMM* ($d = 47$, $N = 480$ records retained with `FixCount > 0` across 32 open-source projects and 8 programming languages, centered random intercepts `(1 | Project) + (1 | language)`, logit link with modeled Beta mean clipped to $[10^(-7), 1 - 10^(-7)]$ introducing link kinks at extreme predictors, and positive-scale Jacobians); and (b) *Bodyfat Gamma-log GLM* ($d = 15$, $N = 249$ observations retained with `siri > 1`, 13 standardized collinear anthropometric predictors, and Gamma rate parameterized as shape divided by modeled mean). Neither real-world dataset has an independent ground-truth reference posterior.

= Results

== White-Box Compiler Pass Behavior

@tab:passes summarizes the passes triggered, Pass-3 score discrepancy $rho_"aff"$, selected warmup tier, and Phase-1 compilation cost across all 11 targets. On the 100D ill-conditioned Gaussian and 10D Rosenbrock, `jaxpr` inspection detects the absence of `exp` primitives and skips Pass 1 at zero gradient cost; on `ill_cond_gaussian_100d` ($d=100$) and `linespots_beta_glmm` ($d=47$), Pass 2a is skipped immediately by the $d > 40$ dimension guard before evaluating any score residual. On the 12D mixed funnel, Pass 1 non-centers the 5 data-poor groups ($lambda = 1.00$) while leaving the 5 data-rich groups centered. On the 100D two-parent hierarchical funnel, `jaxpr` taint isolates the 2 log-scale parents out of 100 coordinates, non-centers all 88 data-poor children across both families ($lambda = 1.00$), and keeps all 8 data-rich children centered in 1,957 total compile gradient equivalents (3.41 s; 1 subgraph AD, 6 directional AD, 9 Hessians, 132 plain grads). On the real-world 47D Linespots Beta GLMM, `jaxpr` taint isolates the 3 exponential coordinates ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$), keeps the 32 well-identified project random effects centered, and applies selective partial non-centering ($lambda in [0.12, 0.21]$) to 7 of the 8 language groups (leaving Java, with 120 rows, centered). Across all 11 targets, the empirical Pass-3 gate separates `eight_schools_noncentered` ($rho_"aff" = 0.549 > 0.40$, gated off to exact identity) from the other 10 targets ($rho_"aff" in [0.000, 0.344]$), and selects lightweight 150-step warmup on the 8 targets with $rho_"aff" <= 0.10$ while retaining 400-step warmup on `linespots_beta_glmm` ($rho_"aff" = 0.129$) and `eight_schools_centered` ($rho_"aff" = 0.344$). Total Phase-1 compilation costs range from 117 to 1,957 gradient equivalents (0.44 s to 4.23 s).

#figure(
  include "../results/tables/table1_compiler_passes.typ",
  caption: [White-box compiler pass activations, Pass-3 score discrepancy $rho_"aff"$, warmup tier $W$, and metered Phase-1 gradient/wall-time costs across all 11 benchmark targets.],
) <tab:passes>

== Total-Cost-Accounted Sampling Efficiency

@fig:bulk, @fig:tail, @fig:speedup, and @tab:main report 3-seed total-cost-accounted efficiency, effective draws per second (`ESS/s`), convergence, divergences, and wall-clock time across all 11 targets.

#figure(
  image("../results/figures/fig1_ess_per_1k_grads.svg", width: 100%),
  caption: [Total-cost-accounted minimum rank-normalized split bulk-ESS per 1,000 total gradients (mean +/- SD across 3 seeds, log scale). All Phase-1 compiler probes, subgraph AD calls, L-BFGS steps, Hessians, and Phase-2 warmup initializations/steps are charged to the denominator.],
) <fig:bulk>

#figure(
  image("../results/figures/fig2_tail_ess.svg", width: 100%),
  caption: [Total-cost-accounted minimum rank-normalized split tail-ESS (5%/95% quantiles) per 1,000 total gradients across all 11 benchmarks.],
) <fig:tail>

#figure(
  image("../results/figures/fig3_speedup.svg", width: 100%),
  caption: [Total-cost efficiency ratio of Compiler-Reparam + NUTS relative to NUTS (Diag) and NUTS (Dense). On `eight_schools_noncentered`, the ratio is 1.00x (paired identity control); all 10 remaining targets exceed 1.7x.],
) <fig:speedup>

Key quantitative findings:
+ *Hierarchical funnels and 100D multi-parent scaling (`neals_funnel_10d`, `neals_funnel_20d`, `mixed_hierarchical_funnel`, `hierarchical_funnel_100d_2parent`):* On 10D and 20D Neal's funnel, standard diagonal and dense NUTS fail to converge under the fixed budget ($hat(R) in [1.126, 1.545]$, 0.07 to 0.23 bulk ESS/1k grads) and ungated Laplace NUTS collapses into the funnel neck ($hat(R) = 2.785$ in 10D; stuck constant chains yielding `NaN` across all 20 coordinates and 3 seeds in 20D). Compiler-Reparam + NUTS achieves 100.90 (10D, 440.9 ESS/s) and 93.44 (20D, 501.5 ESS/s) bulk ESS/1k total grads with 0 divergences and $hat(R) <= 1.006$, a *582x to 1,366x* ratio over diagonal NUTS and *432x to 1,239x* over dense NUTS (reflecting baseline non-convergence under this budget). On the 12D mixed hierarchical funnel, selective partial non-centering achieves 92.55 bulk ESS/1k grads (425.9 ESS/s, 0 divergences, $hat(R) = 1.010$), outperforming diagonal NUTS (9.78, *9.5x*), dense NUTS (10.28, *9.0x*), and Laplace NUTS (18.98, *4.9x*). On the 100D two-parent mixed hierarchical funnel, diagonal NUTS (0.03 bulk ESS/1k, 1,129 divergences, $hat(R) = 1.649$), dense NUTS (0.01 bulk ESS/1k, 34.77 s wall time, $hat(R) = 1.388$), and Laplace NUTS (0.00 bulk ESS/1k, $hat(R) = 3.545$) all fail to mix, whereas Compiler-Reparam + NUTS achieves *56.50 bulk ESS/1k total grads* (29.12 tail ESS/1k, 366.0 ESS/s, $hat(R) = 1.012$, 3 residual divergences out of 7,200 draws: `[3, 0, 0]` across seeds) in 7.10 s, a *1,719x* ratio over diagonal NUTS and *5,414x* in gradients (*4.9x* in wall time) over dense NUTS.
+ *Curved ridges (`rosenbrock_10d`) and global anisotropy (`ill_cond_gaussian_100d`):* On 10D Rosenbrock, Pass 2a detects all 5 quadratic ridge edges ($q = 1.0000$) in 117 total compile gradients, delivering 108.78 bulk ESS/1k grads (503.2 ESS/s, 0 divergences, $hat(R) = 1.008$), a *157x* speedup over diagonal NUTS (0.69) and *259x* over dense NUTS (0.42), while ungated Laplace NUTS diverges (535 divergences, $hat(R) = 1.611$, 0.02 bulk ESS/1k). Against the exact Rosenbrock marginals (means `(1, 2)`, variances `(1, 6.01)`), Compiler-Reparam + NUTS reduces max $|z|$ error from 0.100 (diag) to 0.032 and max relative SD error from 0.135 to 0.058. On the 100D rotated Gaussian ($kappa = 10^4$), Compiler-Reparam + NUTS skips Passes 1 and 2a and achieves 62.39 bulk ESS/1k grads (840.3 ESS/s) in 3.15 s wall time, beating diagonal NUTS (1.14, *54.6x*) and dense NUTS (5.74 in 26.46 s, *10.9x* in gradients and *8.4x* in wall time).
+ *`posteriordb` models, paired identity control, and reference accuracy (@tab:acc):* On `eight_schools_centered`, diagonal NUTS suffers 220 divergences ($hat(R) = 1.144$, max $|z| = 0.159$) and Laplace NUTS collapses ($hat(R) = 2.650$). Compiler-Reparam + NUTS achieves 10.88 bulk ESS/1k grads (50.0 ESS/s, *16.8x* over diagonal NUTS, *13.2x* over dense NUTS), $hat(R) = 1.006$, max $|z| = 0.061$ (RMS 0.028), and max SD error 0.073, though it retains 153 residual divergences out of 7,200 draws (`[83, 39, 31]` across seeds, vs. 37 for dense NUTS). On `eight_schools_noncentered` (paired identity control), ungated Laplace NUTS degrades to 12.91 bulk ESS/1k (12 divergences) due to joint-MAP scale inflation; Pass 3 detects $rho_"aff" = 0.549 > 0.40$, disables $T_"aff"$, and bypasses the wrapper to run the exact `nuts_diag` callable and trajectories, restoring *32.55 bulk ESS/1k grads* (1 divergence `[0, 1, 0]`, $hat(R) = 1.007$, max $|z| = 0.038$) versus 32.69 for diagonal NUTS (*0.996x*, paying only the 164 compile gradients while eliminating the 2.5x Laplace regression). On `blr`, Compiler-Reparam + NUTS achieves 136.13 bulk ESS/1k grads (*24.1x* over diagonal NUTS, *24.8x* over dense NUTS, max $|z| = 0.030$, max SD error 0.033); however, because Phase-1 compilation takes 2.43 s on this cheap 6D model, total wall time is 5.25 s (513.9 ESS/s) versus 3.10 s (137.2 ESS/s) for diagonal NUTS and 2.92 s (1,050.4 ESS/s) for Laplace NUTS.
+ *Real-world case studies (`linespots_beta_glmm`, `bodyfat_gamma`):* On the 47D Linespots Beta GLMM, naive Laplace NUTS collapses into the centered project-effect neck ($hat(R) = 2.335$, 0.00 ESS/1k). Retaining 400-step warmup ($rho_"aff" = 0.129 > 0.10$) alongside selective partial non-centering on the 7 data-poor language groups and approximate Laplace-marginalized anchoring, Compiler-Reparam + NUTS achieves *23.57 bulk ESS/1k total grads* (16.69 tail ESS/1k, 109.9 ESS/s, $hat(R) = 1.008$) in 10.80 s, beating diagonal NUTS (4.61 in 17.38 s, *5.1x* in gradients) and dense NUTS (8.68 in 72.74 s, *2.7x* in gradients and *6.7x* in wall time), while retaining 17 residual divergences (`[2, 12, 3]` across seeds, vs. 0 for diagonal and 30 for dense NUTS). On the 15D collinear Bodyfat Gamma-log regression ($rho_"aff" = 0.047 <= 0.10$), Compiler-Reparam + NUTS achieves 124.03 bulk ESS/1k and 66.88 tail ESS/1k (428.8 ESS/s, 0 divergences, $hat(R) = 1.005$) in 6.65 s, beating diagonal NUTS (7.21, *17.2x*) and dense NUTS (72.56, *1.7x*), while ungated Laplace NUTS at $W = 400$ attains higher bulk ESS/1k (158.17) due to antithetic bulk trajectories but lower tail ESS/1k (45.96).

#figure(
  include "../results/tables/table2_main_benchmarks.typ",
  caption: [Full 3-seed total-cost-accounted benchmark results across all 11 targets and 4 samplers (4 chains, 600 sampling draws per seed; baselines use 400 warmup steps, Compiler-Reparam + NUTS uses Pass-3 tiered warmup). `(inv)` on Max Rhat indicates invalid/constant coordinates (`diag_invalid_coords > 0`).],
) <tab:main>

#figure(
  include "../results/tables/table3_accuracy_and_realworld.typ",
  caption: [Distributional accuracy against exact or `posteriordb` reference moments (Max / RMS standardized mean error $|hat(mu)_i - mu_i| / sigma_i$ and Max relative SD error $|hat(sigma)_i - sigma_i| / sigma_i$) alongside real-world case study efficiency (no ground-truth reference available).],
) <tab:acc>

== Matched Warmup-Budget Ablation

Because Pass 3 reduces warmup from $W = 400$ to $W = 150$ on targets with $rho_"aff" <= 0.10$, @tab:ablation compares identical maps at both $W = 150$ and $W = 400$ across five Tier-1 targets to separate geometric gains from warmup-budget reductions. On the two nonlinear pathologies (`neals_funnel_10d` and `rosenbrock_10d`), ungated Laplace NUTS fails at *both* $W = 150$ and $W = 400$ (0.01 to 0.02 bulk ESS/1k), whereas Compiler-Reparam succeeds at $W = 400$ (81.54 and 93.82 bulk ESS/1k) and gains an additional 16% to 24% from $W = 150$ (100.90 and 108.78). Conversely, on the three affine-only targets (`ill_cond_gaussian_100d`, `blr`, `bodyfat_gamma`), matched-budget Compiler-Reparam and Laplace NUTS perform nearly identically once Pass-1/2a probing overhead is accounted for: on `blr`, the 136.13 vs. 121.25 difference against default Laplace ($W = 400$) comes from the $W = 150$ schedule (`laplace_nuts_w150` achieves 140.19); on `bodyfat_gamma`, $W = 400$ produces stronger antithetic bulk mixing (152.39 to 158.17 bulk ESS/1k) while $W = 150$ improves tail ESS/1k (66.88 to 71.44 vs. 45.96 to 53.93).

#figure(
  include "../results/tables/table4_warmup_ablation.typ",
  caption: [Matched warmup-budget ablation ($W = 150$ vs. $W = 400$) separating geometric reparameterization gains from warmup-budget reductions across five Tier-1 targets (3 seeds).],
) <tab:ablation>

== Head-to-Head Comparison with CmdStan 2.40.0 and nutpie 0.16.11

To separate geometric reparameterization gains from backend runtime differences under uncontended conditions, we ran a matched 4-engine comparison on a dedicated idle Google Colab CPU VM (AMD EPYC 7B12, 2 vCPUs, 12 GB RAM, Linux 6.6.159+, `x86_64`) across six representative targets (@tab:cmdstan). The four engines are `nutpie 0.16.11` (compiled Rust NUTS with Fisher-divergence mass-matrix adaptation @seyboldt2026fisher via `bridgestan 2.9.0`), `CmdStan 2.40.0` @carpenter2017stan (`metric = "diag_e"`, `cmdstanpy 1.3.2`), `BlackJAX 1.7.1` NUTS (`diag`, JAX 0.11.1 CPU `float64`), and `Compiler-Reparam HMC`. All four engines ran 4 parallel chains across 3 random seeds (600 post-warmup draws per chain, 7,200 retained draws per target, target acceptance 0.8), with 400 warmup steps for all three baselines and Pass-3 tiered warmup (`150` on `neals_funnel_20d`, `rosenbrock_10d`, and `bodyfat_gamma`; `400` on the remaining three targets) for Compiler-Reparam HMC. Exact log-density parity between every `.stan` model and its JAX counterpart was verified on posterior probe points ($|Delta ell| <= 4.0 times 10^(-5)$), all Phase-1 compiler, warmup, and sampling gradient evaluations remain charged to `Bulk ESS/1kG`, and all diagnostics use the identical tie-aware rank-normalized code @vehtari2021rank. To compare sampling speed on equal footing, @tab:cmdstan reports warmed sampling wall time (`Warmed Wall (s)`) and warmed throughput (`Warmed Bulk ESS/s`) for all four engines, while one-time per-model compilation times are disclosed separately: `nutpie`/BridgeStan C++ compilation takes 15.63 s to 24.34 s; `CmdStan` `stanc`/`g++` compilation takes 7.73 s to 15.58 s; `BlackJAX NUTS` XLA JIT compilation takes 5.75 s to 9.19 s; and `Compiler-Reparam HMC` incurs 2.15 s to 16.26 s for Phase-1 compiler passes plus 5.80 s to 9.55 s for XLA JIT (8.43 s to 25.80 s combined).

@tab:cmdstan yields two main conclusions:
+ *Warmed throughput gains over the fastest SOTA baseline on all 6 targets:* Among standard NUTS engines, `nutpie 0.16.11` is the fastest baseline on 4 of 6 targets (`neals_funnel_20d`, `rosenbrock_10d`, `eight_schools_noncentered`, and `linespots_beta_glmm`), while `BlackJAX NUTS` leads the baselines on `eight_schools_centered` and `bodyfat_gamma`. Compiler-Reparam HMC beats the fastest of `nutpie`, `CmdStan`, and `BlackJAX` on *all 6 targets* in warmed `Bulk ESS/s`: *16,555.4* vs. 60.6 (`nutpie`) on `neals_funnel_20d` (*273x* over the fastest baseline, restoring $hat(R) = 1.004$ where all three baselines fail with $hat(R) >= 1.292$); *32,320.7* vs. 902.9 (`nutpie`) on `rosenbrock_10d` (*35.8x*, 0 divergences); *1,821.9* vs. 403.9 (`BlackJAX`) and 99.7 (`nutpie`) on `eight_schools_centered` (*4.5x* over `BlackJAX`, *18.3x* over `nutpie`, restoring $hat(R) = 1.017$ vs. $1.246$ for `nutpie` and $1.262$ for `CmdStan`); *13,528.0* vs. 12,739.5 (`nutpie`) on `eight_schools_noncentered` (*1.06x* parity via Pass-3 identity restoration, while `BlackJAX` recorded higher elapsed sampling times on seeds 0 and 1 despite identical draws); *19,415.3* vs. 1,223.8 (`BlackJAX`), 486.8 (`CmdStan`), and 340.3 (`nutpie`) on `bodyfat_gamma` (*15.9x* over `BlackJAX`, *39.9x* over `CmdStan`, *57.1x* over `nutpie`, 0 divergences); and *250.3* vs. 65.0 (`nutpie`) and 50.7 (`CmdStan`) on `linespots_beta_glmm` (*3.85x* over `nutpie`, *4.94x* over `CmdStan`).
+ *Gradient efficiency, honest caveats, and end-to-end compile overhead:* In total-cost-accounted `Bulk ESS/1kG`, Compiler-Reparam HMC achieves *3.68x to 512x* gains over the best SOTA baseline on the five non-trivial geometries (93.03 vs. 0.18 on `neals_funnel_20d`, 108.78 vs. 0.89 on `rosenbrock_10d`, 7.84 vs. 1.17 on `eight_schools_centered`, 122.74 vs. 7.99 on `bodyfat_gamma`, and 24.11 vs. 6.55 on `linespots_beta_glmm`). Three honest limitations appear clearly in @tab:cmdstan: (1) on the already-well-conditioned `eight_schools_noncentered`, `nutpie`'s Fisher-divergence mass-matrix adaptation attains higher per-gradient efficiency (*50.22* vs. *38.03* `Bulk ESS/1kG`, 0.76x) because Compiler-Reparam's Pass-3 gate restores the identity map and falls back to standard diagonal BlackJAX warmup; (2) Compiler-Reparam HMC retains *13* residual divergences on `linespots_beta_glmm` (vs. 0 for all three baselines) and *271* on `eight_schools_centered` in this Colab run (vs. 75 for `nutpie`, 89 for `BlackJAX`, 289 for `CmdStan`, and 153 in the local 11-benchmark suite in @tab:main); and (3) one-time end-to-end compile plus sampling times (8.54 s to 30.92 s including Phase-1 and XLA JIT) sit in the same range as `CmdStan` (8.52 s to 30.59 s) and `nutpie`/BridgeStan (16.13 s to 32.78 s), though charging Phase-1 compilation plus warmed sampling (excluding XLA JIT) leaves Compiler-Reparam ahead on `neals_funnel_20d` (512.0 vs. 0.5 for `nutpie` and 2.7 for `CmdStan` full cold-run), `rosenbrock_10d` (910.1 vs. 27.9 and 79.4), `bodyfat_gamma` (402.8 vs. 24.1 and 78.5), and `linespots_beta_glmm` (59.9 vs. 17.6 and 24.8), and including XLA JIT compilation preserves all four cold-run wins over `nutpie` and `CmdStan`.

#figure(
  include "../results/tables/table5_cmdstan_comparison.typ",
  caption: [Head-to-head 4-engine SOTA NUTS comparison on an idle AMD EPYC 7B12 VM (2 vCPUs, 12 GB RAM; 4 chains, 3 seeds, 600 sampling draws per chain per seed). Warmed sampling wall time and warmed `Bulk ESS/s` exclude one-time compilation (`nutpie`/BridgeStan: 15.63 s to 24.34 s; `CmdStan`: 7.73 s to 15.58 s; `BlackJAX` XLA JIT: 5.75 s to 9.19 s; `Compiler-Reparam HMC`: 2.15 s to 16.26 s Phase-1 plus 5.80 s to 9.55 s XLA JIT), while `Bulk ESS/1kG` charges all Phase-1 compiler, warmup, and sampling gradients.],
) <tab:cmdstan>

= Limitations and Honest Failure Modes

A practical compiler pass must make its boundaries explicit:
+ *Residual divergences and non-Gaussian tail curvature:* While the Pass-3 gate ($rho_"aff" <= 0.40$) restores identity-level performance on `eight_schools_noncentered` ($12.91 -> 32.55$ bulk ESS/1k, 1 divergence), residual divergences remain on `eight_schools_centered` (153 of 7,200 transitions, `[83, 39, 31]` across seeds, vs. 37 for dense NUTS), `linespots_beta_glmm` (17 of 7,200, `[2, 12, 3]`, vs. 0 for diagonal NUTS), and `hierarchical_funnel_100d_2parent` (3 of 7,200, `[3, 0, 0]`, $hat(R) = 1.012$). Small mean errors do not eliminate divergence warnings; investigating whether disabling Pass 2a on `eight_schools_centered` or pairing frozen reparameterizations with locally adaptive integrators reduces these residual divergences remains important future work.
+ *Empirical nature of Pass-3 thresholds and conditional equivariance:* As shown in Section 2, $rho_"aff" = 0$ does not certify Gaussianity (quartic perturbations orthogonal to $bold(1)$ yield $rho_"aff" = 0$), and deterministic permutation equivariance can break on exact parent ties or for $d > 64$ fixed Rademacher probes. Similarly, Pass-1 point-probe tainting can miss stationary inputs at $x_"probe" = 0.13 bold(1)$.
+ *Deep chained nonlinear ridges:* Capping Pass 2a at DAG depth 1 is essential for numerical stability because composing $L$ quadratic layers yields a polynomial of degree $2^L$ that overflows floating-point arithmetic during leapfrog trajectories. Deeply chained nonlinear ridges (depth $L >= 2$) and ridges in $d > 40$ therefore remain outside Pass 2a's scope; handling them requires bounded or spline-based monotone triangular maps @baptista2024representation.
+ *Multimodality, small-model compilation overhead, and high dimension:* Unimodal Laplace whitening cannot bridge disconnected modes. In practice, pairing frozen single-mode affine whitening with overdispersed multi-chain starts (`init_scale = 2.0`) allows split-$hat(R)$ to flag isolated modes rather than silently collapsing all chains into a single basin. On very cheap low-dimensional targets like `blr` ($d=6$), compilation overhead makes total wall time longer than diagonal NUTS (5.25 s vs. 3.10 s) even though gradient efficiency improves 24x and `ESS/s` improves 3.7x. While the 100D two-parent funnel compiles in 3.41 s (1,957 gradient equivalents), for $d >> 200$ exact $d times d$ Hessians become expensive; replacing Pass 2b with low-rank-plus-diagonal Fisher-divergence preconditioning @seyboldt2026fisher scales linearly in $d$ while preserving exact composition with Pass 1.

= Conclusion

White-box inspection of traced automatic-differentiation graphs unlocks exact, automatic geometric reparameterization for arbitrary unconstrained `log_prob` callables without requiring generative PPL syntax, Riemannian integrators, or expensive neural flow training. By combining `jaxpr` dataflow taint analysis, closed-form curvature-flattening partial non-centering with approximate Laplace-marginalized anchoring, depth-1 third/fourth-order ridge flattening, symmetric square-root whitening, and an empirical 3-gradient Pass-3 gate with tiered warmup into a strictly frozen Phase-1 diffeomorphism, standard Euclidean NUTS restores identity-level performance (1.00x) on non-centered Eight Schools while achieving 5.1x to 1,719x total-cost-accounted bulk ESS per 1,000 gradients over diagonal NUTS (1.7x to 5,414x over dense NUTS) across the remaining 10 synthetic, `posteriordb`, and real-world hierarchical benchmarks up to $d = 100$. In an uncontended 4-engine comparison on an idle AMD EPYC 7B12 VM against `nutpie 0.16.11`, `CmdStan 2.40.0`, and `BlackJAX NUTS`, Compiler-Reparam HMC beats the fastest baseline in warmed bulk ESS/s on all 6 targets (3.85x to 273x on non-trivial geometries and 1.06x parity on non-centered Eight Schools), showing that white-box compiler reparameterizations deliver large, backend-complementary gains alongside state-of-the-art compiled NUTS engines.

= AI Assistance Disclosure

Portions of the code implementation, benchmark scripting, statistical analysis, and manuscript drafting were assisted by large language models, specifically Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical derivations, experimental protocols, verification tests, and reported results were audited and verified programmatically against the generated artifacts.
