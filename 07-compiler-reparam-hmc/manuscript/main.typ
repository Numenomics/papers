#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "White-Box Compiler-Pass Reparameterization and Local Flattening for Hamiltonian Monte Carlo",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Euclidean Hamiltonian Monte Carlo (HMC) and the No-U-Turn Sampler (NUTS) struggle on posteriors with varying local curvature, such as hierarchical funnels and curved ridges. Existing remedies require generative probabilistic-program syntax, expensive per-step metric adaptation, or high-budget normalizing flows. We present a compiler-pass reparameterization pipeline that inspects traced automatic-differentiation graphs (`jaxpr`) of JAX `log_prob` callables with `exp`-family scale structure or axis-aligned quadratic ridges. Before sampling, Phase 1 composes three frozen layers into a diffeomorphism $T = T_"nc" compose T_"flat" compose T_"aff" : RR^d -> RR^d$: (1) `jaxpr` taint analysis and second-order probing for partial non-centering; (2) depth-1 quadratic ridge flattening from third- and fourth-order derivatives; and (3) symmetric square-root Laplace whitening with an empirical score-discrepancy gate and tiered warmup. Because $T$ is frozen before Phase 2, Euclidean NUTS in $z = T^(-1)(theta)$ preserves post-warmup target invariance without per-step adaptation overhead.

    Across 11 benchmarks (600 sampling draws per chain) charging all Phase-1 probes and warmup to total cost, the pipeline matches diagonal NUTS (`1.00x`) on non-centered Eight Schools, outperforms converged diagonal NUTS by `5.1x` to `157x` (`1.7x` to `259x` over converged dense NUTS) in minimum bulk ESS per 1,000 gradients, and resolves four funnel/centered-hierarchical targets where baselines fail to converge under the 400-step warmup budget (`10.88` to `100.90` ESS/1k). However, sampling-phase efficiency on the two real-world case studies is `0.88x` to `0.90x` of dense NUTS once warmup is paid, affine-only gains come from Laplace preconditioning plus shorter warmup, and ungated Pass 2a causes `153` divergences on centered Eight Schools (`2` when disabled, raising ESS/1k from `10.88` to `40.26`). In a 4-engine comparison against `nutpie 0.16.11`, `CmdStan 2.40.0`, and `BlackJAX NUTS`, the method leads on 5 of 6 targets in gradient efficiency and warmed throughput and ties `nutpie` (`1.06x`, `0.76x` in gradients) on non-centered Eight Schools.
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

Existing approaches address varying curvature in four ways, each with a practical trade-off. Classical reparameterization theory characterizes centered versus non-centered parameterizations (CP vs. NCP) and partial non-centering @roberts1997updating @papaspiliopoulos2003noncentered @papaspiliopoulos2007general @yu2011center; automated tools such as SlicStan @gorinova2019slicstan and Variationally Inferred Parameterization (VIP) @gorinova2020automatic learn partial non-centering from high-level generative syntax, and Pyro and NumPyro expose manual effect handlers @bingham2019pyro @phan2019numpyro. These methods require a generative probabilistic-programming AST with explicit location-scale primitives, so they cannot inspect compiled `log_prob(theta)` callables or flatten non-hierarchical curved ridges. Riemannian Manifold HMC @girolami2011riemann @betancourt2013general @brofos2021evaluating instead adapts a position-dependent metric tensor at every leapfrog step at $O(d^3)$ cost per step, while Delayed Rejection HMC @modi2024delayed, `autoMALA` @bironlattes2024automala, and within-orbit adaptive NUTS (WALNUTS) @bourabee2025walnuts adapt step sizes locally without reparameterization, paying extra rejected or sub-stepped gradient evaluations throughout sampling.

Two further lines of work warp target geometry directly. Triangular transport maps @marzouk2016sampling @parno2018transport @baptista2024representation and Neural Transport HMC (NeuTra) @hoffman2019neutra @gabrie2022adaptive learn black-box bijections, but generic flows require $10^3$ to $10^5$ upfront variational gradient evaluations to learn structure already present in the computation graph, and bounded or poorly regularized flows can distort funnel tails. Linear mass-matrix and score preconditioners such as Pathfinder @zhang2022pathfinder and Fisher-divergence preconditioning in `nutpie` @seyboldt2026fisher achieve strong linear whitening across `posteriordb` @magnusson2025posteriordb, yet affine maps cannot flatten state-dependent curvature in funnels or ridges.

We take a compiler-pass approach that inspects the traced automatic-differentiation graph (`jaxpr`) @frostig2018compiling of a JAX `log_prob` callable. Rather than handling arbitrary black-box densities uniformly, the passes target axis-aligned `exp`-family scale coordinates and axis-aligned quadratic ridges with posterior mass near the origin (within the anchor clip range). In a frozen Phase 1 before sampling, the compiler constructs an explicit $C^2$-diffeomorphism $T = T_"nc" compose T_"flat" compose T_"aff" : RR^d -> RR^d$ with closed-form inverse and log-Jacobian determinant (conditionally permutation-equivariant under tie-free, full-axis conditions). Phase 2 then runs Euclidean NUTS in the flattened coordinates $z = T^(-1)(theta)$ with no per-step adaptation overhead and post-warmup target invariance.

The pipeline has four parts. First, Pass 1 checks the `jaxpr` for `exp`-family primitives, evaluates one reverse-mode subgraph gradient of their inputs to isolate candidate scale parents, and estimates per-child prior precision $A_i$, likelihood precision $B_i$, scale exponent $alpha_i$, and location-parent weights $c_(i m)$ under a local exponential-plus-constant precision model. It then sets a partial non-centering exponent $lambda_i^* in [0, alpha_i]$ at a Laplace-marginalized scale anchor to avoid joint-MAP collapse into funnel necks.

Second, for $d <= 40$, Pass 2a applies a 3-gradient score-nonlinearity gate that skips near-Gaussian targets. On curved ridges, it screens coordinates with centered second differences ($h = 10^(-4)$) and uses third- and fourth-order directional derivatives to fit directed quadratic couplings $u_c = w_c + q u_p^2$ with unit Jacobian ($log |det D T_"flat"| = 0$), capped at DAG depth 1 to prevent $2^L$ polynomial growth.

Third, Pass 2b and Pass 3 replace order-dependent Cholesky factors with regularized symmetric square-root whitening $S = Sigma^(1/2)$ to preserve conditional permutation equivariance. A 3-gradient permutation-invariant score-discrepancy probe $rho_"aff"$ disables $T_"aff"$ when $rho_"aff" > 0.40$ (avoiding non-centered MAP-inflation failures) and selects 150-step warmup when $rho_"aff" <= 0.10$.

Fourth, we evaluate the pipeline under total-cost accounting that charges every Phase-1 subgraph AD pass, probe, L-BFGS-B step, Hessian evaluation, warmup initialization, and leapfrog gradient to the denominator. We compare against diagonal NUTS, dense NUTS, and ungated Laplace-preconditioned NUTS across 11 models, with a paired control on `eight_schools_noncentered` and matched $W = 150$ versus $W = 400$ warmup ablations.

= Method and Theoretical Guarantees

Let $pi(theta) prop exp(ell(theta))$ be a smooth target density on $RR^d$ with computable log-density $ell(theta) = log p(theta)$ and automatic-differentiation derivatives. (One benchmark, `linespots_beta_glmm`, is only piecewise smooth because its Beta mean and response are clipped to interior intervals.) Our compiler constructs a frozen diffeomorphism $T : RR^d -> RR^d$, mapping flattened coordinates $z$ to target coordinates $theta = T(z)$, as the three-layer composition
$
  theta = T(z) = (T_"nc" compose T_"flat" compose T_"aff")(z),
  quad z mapsto^(T_"aff") w mapsto^(T_"flat") u mapsto^(T_"nc") theta.
$ <eq:comp>

== Target Invariance and Phase Separation

#theorem(title: "Diffeomorphism Invariance and Phase Separation")[
  Suppose $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^2$-diffeomorphisms from $RR^d$ onto $RR^d$ whose parameters are frozen at the end of Phase 1. Define the pullback log-density
  $
    ell_z(z) = ell(T(z)) + log |det D T(z)|,
  $
  where $log |det D T(z)| = log |det D T_"aff"(z)| + log |det D T_"flat"(T_"aff"(z))| + log |det D T_"nc"(T_"flat"(T_"aff"(z)))|$.
  Then any Markov kernel $K$ that leaves $pi_z(d z) prop exp(ell_z(z)) d z$ invariant induces the stationary distribution $T_\# pi_z = pi$ on $RR^d$. Moreover, because $T$ is frozen before Phase 2, no diminishing-adaptation condition is required.
]

#proof[
  Because $T_"nc"$, $T_"flat"$, and $T_"aff"$ are $C^2$ bijections onto $RR^d$ with nonsingular Jacobians everywhere (the compiler removes all scale and location parents from the child set, ridge shears have unit determinant, and the eigenvalue-clipped symmetric affine factor is invertible), their composition $T$ is a global $C^2$-diffeomorphism on $RR^d$ (ensuring that $nabla ell_z$ exists for HMC/NUTS). By the change-of-variables formula, for any measurable set $A subset RR^d$,
  $
    integral_(T^(-1)(A)) exp(ell_z(z)) d z
    = integral_(T^(-1)(A)) exp(ell(T(z))) |det D T(z)| d z
    = integral_A exp(ell(theta)) d theta.
  $
  Hence $Z_z = integral_(RR^d) exp(ell_z(z)) d z = Z$, and if $Z ~ pi_z$, then $T(Z) ~ pi$. Stationarity applies to the fixed post-warmup Markov kernel $K$ (window adaptation still modifies step size and mass matrix during discarded warmup), with $O(d^2)$ deterministic transformation cost per Phase-2 step. Freezing $T$ eliminates adaptation bias during sampling, though ergodicity still depends on regularity properties of the target $ell_z$.
]

== Pass 1: `jaxpr` Taint Analysis and Partial Non-Centering

Given a JAX callable `log_prob`, Pass 1 traces its intermediate representation `jaxpr` @frostig2018compiling at $theta = 0$ (zero target gradient evaluations). If no exponential primitive (`exp`, `exp2`, `expm1`) appears in the `jaxpr` or its nested sub-expressions, Pass 1 exits with $T_"nc" = "Id"$ at zero gradient cost. When exponential primitives are present, Pass 1 constructs a sub-`jaxpr` returning the inputs of top-level `exp`-family equations and evaluates one reverse-mode subgraph gradient at $x_"probe" = 0.13 bold(1)$ (metered explicitly as 1 subgraph AD evaluation), pruning coordinates with zero gradient. Thus, taint analysis is an `exp`-presence check plus one numerical gradient at a single point. This point probe can miss stationary or canceling dependencies: for example, on $-exp((x_0 - 0.13)^2 + x_1) - ||x||^2$, the derivative with respect to $x_0$ vanishes at $x_0 = 0.13$, so the probe returns only coordinate 1; nested sub-`jaxpr` `exp` nodes are detected by the presence check while input extraction inspects top-level equations. On the 47-dimensional Linespots Beta GLMM (where `jax.nn.sigmoid` lowers to `logistic` rather than `exp`), this pass narrows 47 coordinates to 3 candidates ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$) in 1 subgraph AD call; conversely, on log-link GLMs such as `bodyfat_gamma`, `exp` depends on all 15 coordinates, so tainting prunes nothing and Phase 1 spends 27 Hessians (999 gradient equivalents) before turning Pass 1 off.

For analytical precision decomposition, consider a centered hierarchical group with log-scale parent $theta_k$, optional location parent $theta_m$ (weight $c_(i m)$), and child $theta_i$ whose local diagonal precision follows the exponential-plus-constant form
$
  P_(i i)(theta) = -(partial^2 ell)/(partial theta_i^2)(theta) = A_i exp(-2 alpha_i theta_k) + B_i.
$
Evaluating the negative Hessian $P(t e_k)$ at four axis points $t in {-2, -1, 0, +1}$ along candidate axis $e_k$ cancels $B_i$ in consecutive differences $Delta_i(t) = P_(i i)(t e_k) - P_(i i)((t+1) e_k) = A_i (1 - e^(-2 alpha_i)) e^(-2 alpha_i t)$. Under this assumed local form, $r_i = Delta_i(-2) / Delta_i(-1) = Delta_i(-1) / Delta_i(0) = e^(2 alpha_i)$ recovers $alpha_i = 1/2 log r_i$, $A_i = Delta_i(-1) / (e^(2 alpha_i) - 1)$, and $B_i = max(P_(i i)(0) - A_i, 0)$; these four probes identify the parameters under the assumed form but cannot verify that form globally. In the deployed implementation, candidates require a ratio threshold of $1.15$, consistency tolerance $0.05$, and $alpha_i in [0.15, 3.0]$ (snapped to $\{0.5, 1, 1.5, 2\}$ within $10^(-3)$), capped at 8 candidates. Location-parent hubs (such as the global mean $mu$ in Eight Schools) are separated from children by requiring at least 3 children, 2 negative couplings in $P(-2 e_k) - P(-1 e_k)$, and coupling magnitude exceeding $1.5$ times the median; each child's location weight $c_(i m) = -(P_(i m)(-2 e_k) - P_(i m)(-1 e_k)) / Delta_i(-2)$ is snapped to $plus.minus 1$ within $0.02$.

#theorem(title: "1D Diagonal Curvature-Stationarity Partial Non-Centering")[
  Let child $theta_i$ have local diagonal precision $P_(i i)(theta) = A_i e^(-2 alpha_i theta_k) + B_i$ with $A_i > 0, B_i >= 0$, assuming $P_(i i)$ depends on $theta$ only through $theta_k$. Define the partial non-centering bijection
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

Theorem 2 establishes stationarity of a single diagonal Hessian entry $tilde(P)_(i i)$ with respect to $u_k$ at $u_k = c_k$; it does not govern off-diagonal child-parent couplings $(u_i, u_k)$ or $(u_i, u_m)$ or minimize a global condition number. Note also that @eq:pnc applies the full location weight $c_(i m)$ regardless of $lambda_i$, whereas classical partial non-centering @papaspiliopoulos2007general weights location by the same shrinkage fraction. The resulting fraction $A_i e^(-2 alpha_i c_k) / (A_i e^(-2 alpha_i c_k) + B_i)$ nevertheless behaves qualitatively like Bayesian shrinkage: data-poor children ($B_i << A_i e^(-2 alpha_i c_k)$) receive $lambda_i^* -> alpha_i$ (full non-centering), whereas data-rich children ($B_i >> A_i e^(-2 alpha_i c_k)$) receive $lambda_i^* -> 0$ (staying centered). Because $B_i$ is read from Hessians at $t e_k$ with all other coordinates at zero, non-Gaussian likelihoods whose $B_i$ depends on the linear predictor (such as `linespots_beta_glmm`) rely on the origin being near the posterior mode.

Joint MAP estimation on hierarchical models fails in both parameterizations: centered coordinates collapse toward the neck ($tau -> 0$), while non-centered coordinates inflate $tau -> infinity$ to shrink standardized effects toward zero. To obtain an anchor $c_k$ closer to the marginal scale mode, Pass 1 maximizes the diagonal-block Laplace-marginalized objective in fully non-centered coordinates using SciPy L-BFGS-B (capped at 60 iterations, and 35 or 100 in other Phase-1 fits, without checking `res.success`),
$
  ell_"marg"(u) = ell_"full_nc"(u) - 1/2 sum_i log(A_i + B_i e^(2 alpha_i u_(k(i)))),
$ <eq:marg>
and clips the resulting anchor to $c_k in [-4, 4]$. Two approximations enter @eq:marg: replacing the child-block log-determinant by the sum of diagonal log-precisions assumes a diagonal child precision block, and for nonlinear likelihoods (such as the Linespots Beta GLMM) integrating out children via their local curvature is itself a Laplace approximation; a marginal mode also need not coincide with a typical posterior draw. Scale parents whose marginal Laplace standard deviation satisfies $alpha_k sigma_k < 0.20$ are gated off. For remaining children, the deployed algorithm computes the prior precision fraction $f_i = A_i e^(-2 alpha_i c_k) / (A_i e^(-2 alpha_i c_k) + B_i)$, drops children with $f_i < 0.08$ (leaving them centered), snaps children with $f_i > 0.80$ to full non-centering ($lambda_i = alpha_i$), and otherwise sets $lambda_i = alpha_i f_i$. Because 10 of 11 benchmarks snap every child to $0$ or $alpha_i$, the interior formula @eq:lambda_opt is exercised only on `linespots_beta_glmm` ($lambda in [0.12, 0.21]$). When any detected hierarchical children remain centered or partially centered ($lambda_i < alpha_i$), the same diagonal volume penalty is retained during Phase-1 mode and Hessian estimation for Pass 2b (and that penalized Hessian is passed to the Pass-2a nonlinearity check alongside the unpenalized score $nabla ell_u$); Phase-2 sampling always targets the unpenalized pullback density.

The Pass-1 bijection $T_"nc"$ has $O(d)$ inverse $u_i = exp(-lambda_i (theta_k - c_k)) (theta_i - c_(i m) theta_m)$ and log-Jacobian determinant $log |det D T_"nc"(u)| = sum_i lambda_i (u_(k(i)) - c_(k(i)))$.

== Pass 2a: Third/Fourth-Order Ridge Flattening with Depth-1 Safety

After Pass 1 produces $ell_u(u)$, Pass 2a first applies a dimension guard: for $d > 40$ (including `linespots_beta_glmm` at $d=47$ and `ill_cond_gaussian_100d` at $d=100$), Pass 2a exits before evaluating any score residual. For $2 <= d <= 40$, Pass 2a checks for remaining nonlinear curvature via a permutation-equivariant two-point score-nonlinearity test around $u^*$ (3 gradient evaluations); targets with relative score residual below $0.25$ skip Pass 2a.

When the gate triggers, Pass 2a screens the third-derivative slice $T_(i, j, j) = -(partial^3 ell_u)/(partial u_j^2 partial u_i)(u^*)$ via centered second finite differences of the score along each coordinate axis at step size $h = 10^(-4)$ ($2 d$ gradient evaluations), detecting strongly asymmetric directed couplings $j -> i$ where $|T_(i, j, j)| > 5 (|T_(j, i, i)| + 10^(-3))$ and $|T_(i, j, j)| / (2 P_(i i)) > 0.15$. Nested directional AD is then applied only to selected edges to extract $q$.

#proposition(title: "Local Third/Fourth-Order Ridge Recovery and Unit Jacobian")[
  Suppose $-ell_u(u) = b (u_c - q u_p^2)^2 + R(u)$ in a neighborhood of $u^*$, where the remainder $R$ satisfies both $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$ and $(partial^4 R)/(partial u_p^4)(u^*) = 0$, and $T_(c, p, p)(u^*) = -4 b q != 0$. Then at $u^*$,
  $
    T_(c, p, p) = -(partial^3 ell_u)/(partial u_p^2 partial u_c) = -4 b q,
    quad
    Q_(p, p, p, p) = -(partial^4 ell_u)/(partial u_p^4) = 24 b q^2,
  $
  so $q = -Q_(p, p, p, p) / (6 T_(c, p, p))$ independently of the ridge stiffness $b$. When a parent $p$ has $m > 1$ children $c_1, dots, c_m$, $Q_(p, p, p, p) = 24 sum_(r=1)^m b_r q_r^2$, so equal splitting $q_r = -Q_(p, p, p, p) / (6 m T_(c_r, p, p))$ recovers each $q_r$ when the products $b_r q_r^2$ are constant across $r$ (for example, $(b_1, q_1) = (4, 1)$ and $(b_2, q_2) = (1, 2)$ recover both coefficients despite distinct stiffnesses and coefficients). Note that this derivative identity governs the raw ratio before deployed edge selection, clipping to $[-5, 5]$, and dropping magnitudes $|hat(q)| <= 0.15$. Independently of whether the fitted coefficients $hat(q)_(p -> c)$ are exact, for any acyclic edge set $E$ assigning at most one parent $p(c)$ to each child $c$, the map $T_"flat"$ defined by $u_c = w_c + hat(q)_(p(c) -> c) u_(p(c))^2$ (and $u_j = w_j$ for non-children) has unit triangular Jacobian, hence $log |det D T_"flat"(w)| = 0$ identically, with $O(d)$ inverse $w_c = u_c - hat(q)_(p(c) -> c) u_(p(c))^2$. Restricting $E$ to DAG depth 1 (no node is both parent and child) bounds the polynomial degree of $T_"flat"$ by 2 and prevents $2^L$ floating-point overflow on deep chains.
]

#proof[
  Expanding $b(u_c - q u_p^2)^2 = b u_c^2 - 2 b q u_c u_p^2 + b q^2 u_p^4$ and using $(partial^3 R)/(partial u_p^2 partial u_c)(u^*) = 0$ and $(partial^4 R)/(partial u_p^4)(u^*) = 0$ yields $T_(c,p,p) = -4 b q != 0$ and $Q_(p,p,p,p) = 24 b q^2$, so $-Q_(p,p,p,p)/(6 T_(c,p,p)) = q$. Both remainder conditions are sufficient; dropping the third-derivative condition (for example, adding $epsilon sin(u_c) cos(u_p)$) leaves $Q_(p,p,p,p)$ unchanged at the origin while perturbing $T_(c,p,p)$. For the Jacobian, ordering coordinates topologically makes $D T_"flat"(w)$ unit lower-triangular with unit diagonal for any finite coefficients $hat(q)_(p -> c)$, giving $det D T_"flat"(w) = 1$ identically. At DAG depth 1, every parent satisfies $u_p = w_p$, so $u_c = w_c + hat(q) w_p^2$ has total degree at most 2.
]

== Pass 2b and Pass 3: Symmetric Whitening, Empirical Score Gate, and Tiered Warmup

Pass 2b locates the mode $w^*$ of the flattened density via SciPy L-BFGS-B (capped at 100 iterations without checking `res.success`; `ill_cond_gaussian_100d` and `linespots_beta_glmm` reach 105 and 111 evaluations against this cap) with the diagonal Laplace marginalization penalty active only if Pass 1 left centered or partially centered hierarchical children. It then computes the regularized precision $P = -1/2 (H(w^*) + H(w^*)^T)$ with eigenvalues clipped to $[max(10^(-4), 10^(-6) lambda_"max"), 10^8]$ (indefinite Hessians are clipped to the floor without warning). Rather than a lower-triangular Cholesky factor, which depends on coordinate ordering, Pass 2b constructs the symmetric positive-definite square root
$
  S = V "diag"(lambda_j^(-1/2)) V^T,
  quad w = T_"aff"(z) = w^* + S z,
  quad log |det D T_"aff"(z)| = -1/2 sum_(j=1)^d log lambda_j.
$

On already non-centered hierarchical models with heavy-tailed scale priors (such as `eight_schools_noncentered`), joint-MAP estimation inflates the log-scale mode above the posterior typical set, causing local curvature $P(w^*)$ to over-shrink standardized effects and introduce spurious off-diagonal couplings. Pass 3 evaluates the candidate whitened pullback score $nabla ell_z(z)$ at $z = 0$ and $z = plus.minus u_bold(1)$, where $u_bold(1) = bold(1) / sqrt(d)$ (3 gradient evaluations), and measures the discrepancy against the standard-normal score $-z$:
$
  rho_"aff" = sqrt(1/2 sum_(s in {-1, +1}) ||nabla ell_z(s u_bold(1)) - nabla ell_z(0) + s u_bold(1)||_2^2).
$ <eq:rho_aff>
An exact Gaussian pullback has $rho_"aff" = 0$, but the converse fails: $rho_"aff" = 0$ neither certifies Gaussianity nor guarantees no harm. For example, on $ell(x) = -||v||^2/2 - 10^4 (v_1 - v_2)^4$ with $v = x - (2, 2)$, the quartic term and its score vanish identically along $plus.minus u_bold(1)$, yielding $rho_"aff" = 0$ and selecting $W = 150$ regardless of how large the quartic stiffness grows. Subtracting $nabla ell_z(0)$ in @eq:rho_aff also hides any constant score offset, and the probe norm $||plus.minus u_bold(1)||_2 = 1$ differs from the $sqrt(d)$ root-mean-square radius of a $d$-dimensional standard Gaussian. We therefore treat the condition ($rho_"aff" <= 0.40$ and either $kappa(P) >= 2.0$ or $||w^*||_2 / sqrt(d) >= 0.5$) as an empirical heuristic gate for retaining $T_"aff"$ versus setting $T_"aff" = "Id"$ (and setting $T_"aff" = "Id"$ whenever $rho_"aff" > 0.40$, or both $kappa(P) < 2.0$ and $||w^*||_2 / sqrt(d) < 0.5$).

Phase 2 uses $rho_"aff" <= 0.10$ as an empirical heuristic threshold for a three-tier warmup schedule: (Tier 1) if $T_"aff"$ is active and $rho_"aff" <= 0.10$, run 150 window-adaptation warmup steps; (Tier 2) if $T_"aff"$ is active with $0.10 < rho_"aff" <= 0.40$, retain 400 warmup steps; (Tier 3) if $T_"aff"$ is gated off, retain 400 warmup steps. When all three passes are inactive ($T = "Id"$), the benchmark harness bypasses the wrapper and passes the original `log_prob` callable directly to NUTS. All Phase-1 and Phase-2 warmup gradients remain charged in total-cost accounting, and Section 3 separates geometric gains from warmup-budget reductions via matched $W = 150$ versus $W = 400$ ablations.

#proposition(title: "Conditional Permutation Equivariance")[
  Let $Pi$ be any $d times d$ permutation matrix and let $tilde(ell)(tilde(theta)) = ell(Pi^T tilde(theta))$. Suppose that (i) $d <= 64$ so Pass 1 uses full-axis `grad(-trace(H))` screening rather than fixed Rademacher probes, and (ii) Passes 1 and 2a produce unique-maximum, equivariant parent/edge selections with no ties (so $tilde(T)_"nc"(Pi u) = Pi T_"nc"(u)$ and $tilde(T)_"flat"(Pi w) = Pi T_"flat"(w)$). Then in exact arithmetic (tested to $10^(-6)$ tolerance under iteration-capped L-BFGS-B), Pass 2b and Pass 3 preserve permutation equivariance: $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ and $T_(tilde(ell))(Pi z) = Pi T_ell(z)$ for all $z in RR^d$.
]

#proof[
  Conditional on equivariant Pass-1 and Pass-2a maps, the flattened log-density satisfies $tilde(ell)_w(Pi w) = ell_w(w)$. Uncapped L-BFGS initialized at $0$ is equivariant under orthogonal transformations, so $tilde(w)^* = Pi w^*$, $tilde(P) = Pi P Pi^T$, and the unique positive-definite square root satisfies $(Pi P Pi^T)^(-1/2) = Pi P^(-1/2) Pi^T$, giving $tilde(T)_"aff"(Pi z) = Pi T_"aff"(z)$. (The deployed implementation calls SciPy L-BFGS-B with iteration caps.) In Pass 3, because $Pi u_bold(1) = u_bold(1)$ for every permutation matrix $Pi$ and the Euclidean norm is orthogonally invariant, $nabla tilde(ell)_z(s u_bold(1)) = Pi nabla ell_z(s u_bold(1))$ and $rho_"aff"(tilde(ell)) = rho_"aff"(ell)$ identically. Hence the gate decision, warmup tier, and composed map commute with $Pi$.
]

Unconditional permutation equivariance does not hold when conditions (i) or (ii) fail. On the symmetric 3D target $ell(x, y, c) = -(x^2 + y^2)/2 - 4(c - x^2 - y^2)^2$ (invariant under exchanging $x$ and $y$), Pass 2a's strict-inequality maximum in edge selection picks the first maximal candidate `((0, 2, 1.0),)`. Swapping coordinates 0 and 1 therefore changes which physical parent enters the shear, and subsequent symmetric affine whitening cannot restore the broken exchange symmetry. Pass 1 similarly breaks ties by coordinate iteration order, and for $d > 64$ its 6 fixed-seed Rademacher probes do not permute with coordinates. Furthermore, the pipeline lacks translation, scale, and rotation equivariance: rewriting Neal's funnel scale as `softplus(v)` or `jnp.power(10, v/2)`, rotating Rosenbrock pairs by 10 degrees, or formulating a cubic ridge $y = x^3$ causes Passes 1 and 2a to fall back to the identity map, while rescaling data units by $0.01$ or $100$ shifts the Pass-1 shrinkage $lambda$ and pushes the scale anchor toward the `[-4, 4]` clip. By Theorem 1, pushforward to the target still holds unconditionally: regardless of tie-breaking, dimension, or fallback, the frozen pullback satisfies $T_\# pi_z = pi$.

#algorithm(title: "Compiler-Pass Reparameterization Pipeline")[
  *Input:* Traceable JAX log-density `log_prob`, dimension $d$. \
  *Phase 1 (Frozen Compilation; all gradient evaluations metered):*
  + Trace `jaxpr` at $0$. If no `exp`-family primitive exists, set $T_"nc" = "Id"$ (0 grads). Otherwise run 1-pass `jaxpr` taint analysis to obtain candidate scale parents $cal(S)_"exp"$.
  + Probe $P(t e_k)$ at $t in {-2, -1, 0, +1}$ for $k in cal(S)_"exp"$; extract $(alpha_i, A_i, B_i, c_(i m))$, maximize @eq:marg to estimate $(c_k, sigma_k)$, gate by $alpha_k sigma_k >= 0.20$, and assemble $T_"nc"$ using @eq:lambda_opt.
  + Compute mode $u^*$ and Hessian $H_u$ of $ell_u$ (using Laplace marginalization if centered/partial children remain).
  + Run 3-grad score-nonlinearity gate; if triggered, identify depth-1 directed ridges via $q = -Q_(p,p,p,p)/(6 T_(c,p,p))$ to assemble unit-Jacobian $T_"flat"$.
  + Fit candidate symmetric square-root whitening $T_"aff"(z) = w^* + S z$ in $w$-space; evaluate the 3-grad Pass-3 discrepancy $rho_"aff"$ @eq:rho_aff. If $rho_"aff" > 0.40$ (or $kappa(P) < 2$ and $||w^*||_2/sqrt(d) < 0.5$), set $T_"aff" = "Id"$. Freeze $T = T_"nc" compose T_"flat" compose T_"aff"$ and set warmup $W = 150$ if $T_"aff"$ is active with $rho_"aff" <= 0.10$, else $W = 400$.
  *Phase 2 (Sampling):*
  + Run standard window-adapted Euclidean NUTS ($W$ warmup steps) on $ell_z(z) = ell(T(z)) + log |det D T(z)|$; return $theta = T(z)$.
]

= Verification and Experimental Setup

== Unit Verification Suite

Before running MCMC benchmarks, a 17-test verification suite (`test_compiler_reparam.py`) checks mathematical, accounting, and diagnostic invariants in `float64` across synthetic funnels, mixed hierarchical funnels (12D and 100D two-parent), Rosenbrock, ill-conditioned Gaussians, and `posteriordb` models. Across all targets, round-trip invertibility holds to $||T^(-1)(T(z)) - z||_infinity <= 10^(-13)$ and scaled $||T(T^(-1)(theta)) - theta||_infinity / max(1, ||theta||_infinity) <= 10^(-13)$, analytical $log |det D T(z)|$ matches `jax.jacfwd` to $<= 10^(-11)$ and central finite differences to $<= 10^(-6)$, and target invariance satisfies $|ell_z(T^(-1)(theta)) - log |det D T(T^(-1)(theta))| - ell(theta)| <= 10^(-11)$. On tie-free targets with $d <= 64$ (including `eight_schools_centered` and `eight_schools_noncentered`), random coordinate permutations $Pi$ satisfy $||T_(tilde(ell))(Pi z) - Pi T_ell(z)||_infinity <= 10^(-6)$ and $|rho_"aff"(tilde(ell)) - rho_"aff"(ell)| <= 10^(-6)$ with identical active pass counts and warmup tiers.

The suite also verifies selective multi-parent detection, identity bypass, gradient accounting (`GradCounter`), and convergence diagnostics. On the 12D mixed funnel, Pass 1 assigns $lambda_i = 1.00$ to all 5 data-poor groups and $lambda_i = 0$ to all 5 data-rich groups; on the 100D two-parent funnel, `jaxpr` taint isolates coordinates `(98, 99)` out of 100, non-centers all 88 data-poor children, and leaves all 8 data-rich children centered; on `eight_schools_noncentered`, Pass 3 detects $rho_"aff" = 0.549 > 0.40$, disables $T_"aff"$, sets `is_identity = True`, and meters the Pass-1 subgraph AD evaluation (skipped when `enable_nc = False`). Diagnostic tests verify average-tie ranking on repeated states, `NaN` reporting and `diag_invalid_coords` tracking on stuck constant chains, and `ESS > C N` on negatively correlated antithetic AR(1) chains.

== Benchmark Suite and Total-Cost Accounting

We evaluate four samplers in BlackJAX (v1.7.1, JAX v0.12.1, CPU `float64`) across 3 random seeds, each with 4 parallel chains and 600 post-warmup draws (2,400 draws per seed, 7,200 retained transitions across 3 seeds, target acceptance rate 0.8). Reported ratios are ratios of 3-seed means. Baselines use 400 window-adaptation warmup steps (below Stan's 1,000-step default, and without raised `adapt_delta`, Pathfinder/L-BFGS initialization, or $W = 150$), while Compiler-Reparam + NUTS uses its Pass-3 tiered warmup schedule (150 steps when $T_"aff"$ is active and $rho_"aff" <= 0.10$, 400 steps otherwise):
+ *NUTS (Diag):* Standard BlackJAX window-adapted NUTS with diagonal mass matrix.
+ *NUTS (Dense):* Standard BlackJAX window-adapted NUTS with dense mass matrix.
+ *Laplace + NUTS:* Ungated affine-only symmetric square-root Laplace preconditioning ($T_"aff"$ alone, Pass-1 inspection skipped, 400 warmup) + diagonal NUTS.
+ *Compiler-Reparam + NUTS:* Full compiler pipeline ($T_"nc" compose T_"flat" compose T_"aff"$ with Pass-3 gate and tiered warmup) + diagonal NUTS. When `is_identity` is true (all three passes inactive, as on `eight_schools_noncentered`), the harness bypasses the wrapper and passes the same `log_prob` callable and initial states as NUTS (Diag) as a paired control.

Chain initialization is asymmetric across methods: `run_nuts_on_density` draws `init_pos` from $cal(N)(0, 0.25 I)$ in the coordinates of the density passed to it. For Compiler-Reparam + NUTS and Laplace + NUTS, this is $z$-space, starting chains within 0.5 posterior standard deviations of the Phase-1 mode, whereas baselines start from $cal(N)(0, 0.25 I)$ in raw unconstrained space (the `overdispersed_init` option is not used in the benchmarks). Every Phase-1 target evaluation is charged in weighted gradient-evaluation equivalents: 1 `value_and_grad` call = 1 grad, 1 `jaxpr` subgraph taint AD pass = 1 grad, 1 nested directional AD call = 4 grads, 1 full $d times d$ Hessian or `grad(trace(H))` = $2 d$ grads (a lower bound for third-order `grad(trace(H))`, which costs closer to $6 d$). Because these weights are conventions, `bench_results.json` and `compiler_summary.csv` also record raw primitive counts (`plain_grad`, `hessian`, `trace_hess_grad`, `subgraph_ad`, `directional_ad`). Phase-2 warmup accounting includes the 4 initial `value_and_grad` evaluations (1 per chain) alongside all warmup leapfrog steps; `total_grad_evals = compile_grad_evals + warmup_grad_evals + sampling_grad_evals`, charged once per 4-chain seed. Wall-clock times include initialization, JIT compilation, adaptation, sampling, and inverse mapping (synchronized before stopping the timer), and are dominated on fast runs by a 3 to 5 s XLA JIT constant. Convergence and efficiency follow Vehtari et al. (2021) @vehtari2021rank: average-tie rank normalization (`scipy.stats.rankdata(..., method="average")`), folded split-$hat(R)$ (targeting $hat(R) <= 1.01$), Geyer's initial monotone positive sequence bulk-ESS capped at $10 C N$ rather than $C N$ (allowing negatively autocorrelated chains to exceed $C N$, e.g. 4,828 from 2,400 draws on `bodyfat_gamma` at $W = 400$), and 5%/95% quantile tail-ESS. Constant or non-finite coordinates yield `NaN` and are tallied in `diag_invalid_coords`. Speedup ratios against baselines with $hat(R) > 1.01$ (or `NaN` from stuck chains) reflect baseline non-convergence under the fixed budget rather than time to equal accuracy.

The benchmark suite spans 11 targets across three groups. Six synthetic pathologies test funnels, ridges, and anisotropy: 10D and 20D Neal's centered funnel (exact marginal child SD $exp(2.25)$ from $EE[exp(v)]$ for $v ~ cal(N)(0, 9)$); 12D mixed hierarchical funnel (5 data-poor groups with $sigma_y = 10$ and 5 data-rich groups with $sigma_y = 0.05$); 100D two-parent mixed hierarchical funnel (96 group effects across two families: 48 data-poor in Family A, 40 data-poor and 8 data-rich with $sigma_y = 0.1$ in Family B, plus 2 location hubs and 2 log-scale parents); 10D block Rosenbrock (five coupled 2D banana pairs, $b = 50$, with analytic marginals $X ~ cal(N)(1, 1)$ and $Y | X ~ cal(N)(X^2, 1/100)$ giving means $(1, 2)$ and variances $(1, 6.01)$); and 100D rotated ill-conditioned Gaussian ($kappa = 10^4$, exact covariance reference). Note that four of these six synthetic targets (both Neal funnels, Rosenbrock, and the Gaussian) lie inside the compiler's exact map family ($rho_"aff" approx 10^(-15)$, $q = 1.0000$, $alpha = 0.5$), verifying pass implementation rather than realistic posterior performance.

Three `posteriordb` models (`eight_schools_centered` at $d=10$, `eight_schools_noncentered` at $d=10$, and Bayesian linear regression `blr` at $d=6$) are scored against published reference moments @magnusson2025posteriordb, reporting both standardized mean error $|hat(mu)_i - mu_i| / sigma_i$ and relative SD error $|hat(sigma)_i - sigma_i| / sigma_i$. Both Eight Schools targets include positive-scale Jacobians; accuracy on `eight_schools_noncentered` reconstructs the 8 school effects to match the reference parameter names, whereas MCMC diagnostics operate on raw unconstrained target coordinates.

Two real-world case studies have no independent ground-truth reference posterior: the Linespots Hierarchical Beta GLMM ($d = 47$, $N = 480$ records retained with `FixCount > 0` across 32 open-source projects and 8 programming languages, centered random intercepts `(1 | Project) + (1 | language)`, logit link with modeled Beta mean clipped to $[10^(-7), 1 - 10^(-7)]$ and response clipped to $[10^(-5), 1 - 10^(-5)]$ introducing link kinks, and positive-scale Jacobians), and the Bodyfat Gamma-log GLM ($d = 15$, $N = 249$ observations retained with `siri > 1`, 13 standardized collinear anthropometric predictors, and Gamma rate parameterized as shape divided by modeled mean).

= Results

== Compiler Pass Behavior

@tab:passes summarizes the passes triggered, Pass-3 score discrepancy $rho_"aff"$, selected warmup tier, and Phase-1 compilation cost across all 11 targets. On the 100D ill-conditioned Gaussian and 10D Rosenbrock, `jaxpr` inspection detects the absence of `exp` primitives and skips Pass 1 at zero gradient cost; on `ill_cond_gaussian_100d` ($d=100$) and `linespots_beta_glmm` ($d=47$), Pass 2a is skipped by the $d > 40$ dimension guard before evaluating any score residual. On the 12D mixed funnel, Pass 1 non-centers the 5 data-poor groups ($lambda = 1.00$) while leaving the 5 data-rich groups centered. On the 100D two-parent hierarchical funnel, `jaxpr` taint isolates the 2 log-scale parents out of 100 coordinates, non-centers all 88 data-poor children across both families ($lambda = 1.00$), and keeps all 8 data-rich children centered in 1,957 total compile gradient equivalents (3.41 s; 1 subgraph AD, 6 directional AD, 9 Hessians, 132 plain grads). On the real-world 47D Linespots Beta GLMM, `jaxpr` taint isolates the 3 exponential coordinates ($log sigma_"Proj"$, $log sigma_"Lang"$, $log phi$), keeps the 32 well-identified project random effects centered, and applies selective partial non-centering ($lambda in [0.12, 0.21]$) to 7 of the 8 language groups (leaving Java, with 120 rows, centered).

Across all 11 targets, the empirical Pass-3 gate separates `eight_schools_noncentered` ($rho_"aff" = 0.549 > 0.40$, gated off to identity) from the other 10 targets ($rho_"aff" in [0.000, 0.344]$). It selects lightweight 150-step warmup on the 8 targets with $rho_"aff" <= 0.10$, while retaining 400-step warmup on `linespots_beta_glmm` ($rho_"aff" = 0.129$) and `eight_schools_centered` ($rho_"aff" = 0.344$). Total Phase-1 compilation costs range from 117 to 1,957 gradient equivalents (0.44 s to 4.23 s).

#figure(
  include "../results/tables/table1_compiler_passes.typ",
  caption: [Compiler pass activations, Pass-3 score discrepancy $rho_"aff"$, warmup tier $W$, and metered Phase-1 gradient/wall-time costs across all 11 benchmark targets.],
) <tab:passes>

== Total-Cost and Sampling-Phase Efficiency

@fig:bulk, @fig:tail, @fig:speedup, and @tab:main report 3-seed total-cost-accounted efficiency, effective draws per second (`ESS/s`), convergence, divergences, and wall-clock time across all 11 targets.

#figure(
  image("../results/figures/fig1_ess_per_1k_grads.svg", width: 100%),
  caption: [Total-cost-accounted minimum rank-normalized split bulk-ESS per 1,000 total gradients (mean +/- SD across 3 seeds, log scale). All Phase-1 compiler probes, subgraph AD calls, L-BFGS-B steps, Hessians, and Phase-2 warmup initializations/steps are charged to the denominator.],
) <fig:bulk>

#figure(
  image("../results/figures/fig2_tail_ess.svg", width: 100%),
  caption: [Total-cost-accounted minimum rank-normalized split tail-ESS (5%/95% quantiles) per 1,000 total gradients across all 11 benchmarks.],
) <fig:tail>

#figure(
  image("../results/figures/fig3_speedup.svg", width: 100%),
  caption: [Total-cost efficiency ratio of Compiler-Reparam + NUTS relative to NUTS (Diag) and NUTS (Dense). On `eight_schools_noncentered`, the ratio is 1.00x (paired control); ratios on non-converged baselines ($hat(R) > 1.01$) reflect baseline failure under the 600-draw horizon.],
) <fig:speedup>

On the hierarchical funnels (`neals_funnel_10d`, `neals_funnel_20d`, `mixed_hierarchical_funnel`, `hierarchical_funnel_100d_2parent`), diagonal and dense NUTS fail to converge under the fixed budget on 10D and 20D Neal's funnel ($hat(R) in [1.126, 1.545]$, 0.07 to 0.23 bulk ESS/1k grads), and ungated Laplace NUTS fails into the funnel neck ($hat(R) = 2.785$ in 10D; stuck constant chains yielding `NaN` across all 20 coordinates and 3 seeds in 20D). Compiler-Reparam + NUTS achieves 100.90 (10D, 440.9 ESS/s) and 93.44 (20D, 501.5 ESS/s) bulk ESS/1k total grads with 0 divergences and $hat(R) <= 1.006$. On the 12D mixed hierarchical funnel, selective partial non-centering achieves 92.55 bulk ESS/1k grads (425.9 ESS/s, 0 divergences, $hat(R) = 1.010$), outperforming diagonal NUTS (9.78, 9.5x), dense NUTS (10.28, 9.0x), and Laplace NUTS (18.98, 4.9x). On the 100D two-parent mixed hierarchical funnel, diagonal NUTS (0.03 bulk ESS/1k, 1,129 divergences, $hat(R) = 1.649$), dense NUTS (0.01 bulk ESS/1k, 34.77 s wall time, $hat(R) = 1.388$), and Laplace NUTS (0.00 bulk ESS/1k, $hat(R) = 3.545$) all fail to mix, whereas Compiler-Reparam + NUTS achieves 56.50 bulk ESS/1k total grads (29.12 tail ESS/1k, 366.0 ESS/s, $hat(R) = 1.012$, 3 residual divergences `[3, 0, 0]`) in 7.10 s. Neither `mixed_hierarchical_funnel` nor `hierarchical_funnel_100d_2parent` has a ground-truth accuracy check in @tab:acc, and on 10D/20D Neal's funnel the large max SD errors (`0.371` and `0.752`) reflect the infinite-kurtosis regime of $v ~ cal(N)(0, 9)$ (child fourth moment $3 e^(18)$, giving ~180% sample-variance relative error at 7,200 draws) rather than sampler bias.

On curved ridges (`rosenbrock_10d`) and global anisotropy (`ill_cond_gaussian_100d`), Pass 2a detects all 5 quadratic ridge edges ($q = 1.0000$) in 117 compile gradients on 10D Rosenbrock, producing 108.78 bulk ESS/1k grads (503.2 ESS/s, 0 divergences, $hat(R) = 1.008$), a 157x gain over diagonal NUTS (0.69) and 259x over dense NUTS (0.42), while ungated Laplace NUTS diverges (535 divergences, $hat(R) = 1.611$, 0.02 bulk ESS/1k). Against the Rosenbrock marginals (means `(1, 2)`, variances `(1, 6.01)`), Compiler-Reparam + NUTS reduces max $|z|$ error from 0.100 (diag) to 0.032 and max relative SD error from 0.135 to 0.058. On the 100D rotated Gaussian ($kappa = 10^4$), Compiler-Reparam + NUTS skips Passes 1 and 2a and achieves 62.39 bulk ESS/1k grads (840.3 ESS/s) in 3.15 s wall time, beating diagonal NUTS (1.14, 54.6x) and dense NUTS (5.74 in 26.46 s, 10.9x in gradients and 8.4x in wall time); this gain is due to Pass 2b Laplace preconditioning and $W = 150$.

On the `posteriordb` models (@tab:acc), diagonal NUTS suffers 220 divergences on `eight_schools_centered` ($hat(R) = 1.144$, max $|z| = 0.159$) and Laplace NUTS fails ($hat(R) = 2.650$). Compiler-Reparam + NUTS achieves 10.88 bulk ESS/1k grads (50.0 ESS/s, 13.2x over dense NUTS at 0.82), $hat(R) = 1.006$, max $|z| = 0.061$ (RMS 0.028), and max SD error 0.073, but retains 153 residual divergences out of 7,200 draws (`[83, 39, 31]` across seeds, vs. 37 for dense NUTS). Post-hoc diagnosis shows that Pass 2a causes these divergences: it fits a spurious quadratic shear (`edge 9 -> 0`, $q = -2.85$) from $log tau$ to a single school effect on a model with no ridge. Re-running `eight_schools_centered` with Pass 2a disabled (`enable_flat = False`) cuts divergences from 153 to 2 (`[0, 2, 0]`) and raises bulk ESS/1k total grads from 10.88 to 40.26 ($hat(R) = 1.004$, max $|z| = 0.037$), outperforming diagonal NUTS on the hand-coded non-centered model (`32.69`, 1 divergence) on the shared constrained parameters ($theta_j, mu, tau$). On `eight_schools_noncentered` (paired control), ungated Laplace NUTS degrades to 12.91 bulk ESS/1k (12 divergences); Pass 3 detects $rho_"aff" = 0.549 > 0.40$, disables $T_"aff"$, and bypasses the wrapper, matching diagonal NUTS at 32.55 vs. 32.69 bulk ESS/1k (0.996x, 1 divergence `[0, 1, 0]`, $hat(R) = 1.007$, max $|z| = 0.038$), though local wall-clock throughput is lower (`134.9` vs. `174.3` ESS/s, `0.77x`) due to compilation overhead. On `blr`, Compiler-Reparam + NUTS achieves 136.13 bulk ESS/1k grads (24.1x over diagonal NUTS, 24.8x over dense NUTS, max $|z| = 0.030$, max SD error 0.033); however, dense NUTS on 6D `blr` failed to adapt in 400 steps (`5.48` ESS/1k), `blr` gains come from Laplace preconditioning + $W = 150$, and Phase-1 compilation (2.43 s) makes total wall time slower than all baselines (`5.25 s` vs. `2.72 s` to `3.10 s`).

On the two real-world case studies (`linespots_beta_glmm`, `bodyfat_gamma`), naive Laplace NUTS fails into the centered project-effect neck on the 47D Linespots Beta GLMM ($hat(R) = 2.335$, 0.00 ESS/1k). Retaining 400-step warmup ($rho_"aff" = 0.129 > 0.10$) alongside selective partial non-centering on the 7 data-poor language groups and Laplace-marginalized anchoring, Compiler-Reparam + NUTS achieves 23.57 bulk ESS/1k total grads (16.69 tail ESS/1k, 109.9 ESS/s, $hat(R) = 1.008$) in 10.80 s, beating diagonal NUTS (4.61 in 17.38 s, 5.1x) and dense NUTS (8.68 in 72.74 s, 2.7x in gradients and 6.7x in wall time), while retaining 17 residual divergences (`[2, 12, 3]` vs. 0 for diagonal and 30 for dense NUTS). On the 15D collinear Bodyfat Gamma-log regression ($rho_"aff" = 0.047 <= 0.10$), Compiler-Reparam + NUTS achieves 124.03 bulk ESS/1k and 66.88 tail ESS/1k (0 divergences, $hat(R) = 1.005$) in 6.65 s, beating diagonal NUTS (7.21, 17.2x) and dense NUTS (72.56, 1.7x) in gradients, but losing to both dense NUTS (`863.9` vs. `428.8` ESS/s) and ungated Laplace NUTS (`1,113.9` ESS/s, `158.17` ESS/1k) in local wall time and bulk gradient efficiency.

Because chains have only 600 sampling draws, total-cost ratios are sensitive to warmup cost. @tab:sampling separates sampling-phase efficiency (min bulk ESS per 1,000 sampling gradients) from total-cost ratios on five converged targets. Once warmup is paid, dense NUTS is more efficient per sampling gradient than Compiler-Reparam + NUTS on both real-world case studies (`0.90x` on `linespots_beta_glmm`, `0.88x` on `bodyfat_gamma`), so the `2.7x` and `1.7x` total-cost gains invert for longer chains. Likewise, on all three affine-only targets (`ill_cond_gaussian_100d`, `blr`, `bodyfat_gamma`), the `W = 150` tier ships a sampler that is 15% to 39% less efficient per sampling gradient than ungated Laplace at `W = 400`.

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 6pt, y: 4.5pt),
    table.hline(stroke: 1.0pt),
    table.header([*Target*], [*Compiler*], [*NUTS (Dense)*], [*Laplace + NUTS*], [*Compiler / Dense*], [*Total-Cost Ratio*]),
    table.hline(stroke: 0.6pt),
    [`linespots_beta_glmm`], [41.2], [45.9], [fails], [0.90x], [2.7x],
    [`bodyfat_gamma`], [168.8], [192.0], [279.0], [0.88x], [1.7x],
    [`ill_cond_gaussian_100d`], [79.9], [59.3], [107.8], [1.35x], [10.9x],
    [`blr`], [175.7], [9.5], [206.9], [18.5x], [24.8x],
    [`mixed_hierarchical_funnel`], [119.3], [37.0], [33.6], [3.2x], [9.0x],
    table.hline(stroke: 1.0pt),
  ),
  caption: [Sampling-phase efficiency (min bulk ESS per 1,000 sampling gradients) vs. total-cost ratio against NUTS (Dense) at 600 sampling draws.],
) <tab:sampling>

#figure(
  include "../results/tables/table2_main_benchmarks.typ",
  caption: [Full 3-seed total-cost-accounted benchmark results across all 11 targets and 4 samplers (4 chains, 600 sampling draws per seed; baselines use 400 warmup steps, Compiler-Reparam + NUTS uses Pass-3 tiered warmup). `(inv)` on Max Rhat indicates invalid/constant coordinates (`diag_invalid_coords > 0`).],
) <tab:main>

#figure(
  include "../results/tables/table3_accuracy_and_realworld.typ",
  caption: [Distributional accuracy against `posteriordb` or analytic reference moments (omitting `Laplace + NUTS`, `mixed_hierarchical_funnel`, and `hierarchical_funnel_100d_2parent`) alongside real-world case study efficiency (no ground-truth reference available).],
) <tab:acc>

== Matched Warmup-Budget Ablation

Because Pass 3 reduces warmup from $W = 400$ to $W = 150$ on targets with $rho_"aff" <= 0.10$, @tab:ablation compares identical maps at both $W = 150$ and $W = 400$ across five Tier-1 targets to separate geometric gains from warmup-budget reductions. On the two nonlinear pathologies (`neals_funnel_10d` and `rosenbrock_10d`), ungated Laplace NUTS fails at both $W = 150$ and $W = 400$ (0.01 to 0.02 bulk ESS/1k), whereas Compiler-Reparam succeeds at $W = 400$ (81.54 and 93.82 bulk ESS/1k) and gains an additional 16% to 24% from $W = 150$ (100.90 and 108.78). On the three affine-only targets (`ill_cond_gaussian_100d`, `blr`, `bodyfat_gamma`), matched-budget Compiler-Reparam and Laplace NUTS perform nearly identically once Pass-1/2a probing overhead is accounted for: on `blr`, the 136.13 vs. 121.25 difference against default Laplace ($W = 400$) comes from the $W = 150$ schedule (`laplace_nuts_w150` achieves 140.19); on `bodyfat_gamma`, $W = 400$ produces higher bulk ESS/1k (152.39 to 158.17) while $W = 150$ improves tail ESS/1k (66.88 to 71.44 vs. 45.96 to 53.93).

#figure(
  include "../results/tables/table4_warmup_ablation.typ",
  caption: [Matched warmup-budget ablation ($W = 150$ vs. $W = 400$) separating geometric reparameterization gains from warmup-budget reductions across five Tier-1 targets (3 seeds).],
) <tab:ablation>

== Head-to-Head Comparison with CmdStan 2.40.0, nutpie 0.16.11, and BlackJAX

We also ran a 4-engine comparison on an idle Google Colab CPU VM (AMD EPYC 7B12, 1 physical core with 2 vCPU threads running 4 parallel chains, 12 GB RAM, Linux 6.6.159+, `x86_64`) across six targets (@tab:cmdstan). The four engines are `nutpie 0.16.11` (Rust NUTS with Fisher-divergence adaptation @seyboldt2026fisher via `bridgestan 2.9.0`), `CmdStan 2.40.0` @carpenter2017stan (`metric = "diag_e"`, `cmdstanpy 1.3.2`), `BlackJAX 1.7.1` NUTS (`diag`, JAX 0.11.1 CPU `float64` rather than 0.12.1 locally), and `Compiler-Reparam HMC`. All four engines ran 4 chains across 3 seeds (600 post-warmup draws per chain, target acceptance 0.8), with 400 warmup steps for baselines and Pass-3 tiered warmup (`150` on `neals_funnel_20d`, `rosenbrock_10d`, and `bodyfat_gamma`; `400` on the rest) for Compiler-Reparam HMC. Log-density parity between `.stan` and JAX models was checked on posterior probe points ($|Delta ell| <= 4.0 times 10^(-5)$, reflecting dropped normalizing constants and data rounding).

@tab:cmdstan reports warmed sampling wall time (`Warmed Wall (s)`) and warmed throughput (`Warmed Bulk ESS/s`), while compilation times are reported separately: `nutpie`/BridgeStan C++ compilation takes 15.63 s to 24.34 s; `CmdStan` takes 7.73 s to 15.58 s; `BlackJAX NUTS` XLA JIT takes 5.75 s to 9.19 s; and `Compiler-Reparam HMC` incurs 2.15 s to 16.26 s for Phase 1 plus 5.80 s to 9.55 s for XLA JIT (8.43 s to 25.80 s combined). Crucially, comparing JAX wall times against Rust or C++ confounds backend runtime with algorithmic geometry (for instance, on `bodyfat_gamma`, `BlackJAX` and `nutpie` achieve nearly identical gradient efficiency, `7.82` vs. `7.10`, yet differ `3.6x` in `ESS/s`). Moreover, five of six targets finish in 0.07 to 2.6 s, where fixed overheads such as `CmdStan` process launch and CSV round-trips matter, and on the paired `eight_schools_noncentered` control (identical draws and min ESS across seeds), `BlackJAX` recorded `4.6x` higher warmed wall time (`0.563 / 1.147 / 0.269 s` vs. `0.110 / 0.108 / 0.091 s`), exposing a timing calibration artifact that affects every `BlackJAX` wall-time comparison. Only `Bulk ESS/1kG` and like-for-like JAX comparisons are free of cross-backend confounding.

With those caveats noted, Compiler-Reparam HMC leads the fastest baseline in warmed `Bulk ESS/s` on 5 of 6 targets: `16,555.4` vs. `60.6` (`nutpie`) on `neals_funnel_20d` (273x, $hat(R) = 1.004$ where all three baselines fail to converge at $hat(R) >= 1.292$); `32,320.7` vs. `902.9` (`nutpie`) on `rosenbrock_10d` (35.8x, 0 divergences); `1,821.9` vs. `403.9` (`BlackJAX`) and `99.7` (`nutpie`) on `eight_schools_centered` (4.5x over `BlackJAX`, 18.3x over `nutpie`, though with $hat(R) = 1.017$ and `271` divergences vs. `10.88` ESS/1k and `153` divergences locally on JAX 0.12.1); `19,415.3` vs. `1,223.8` (`BlackJAX`) and `340.3` (`nutpie`) on `bodyfat_gamma` (0 divergences); and `250.3` vs. `65.0` (`nutpie`) and `50.7` (`CmdStan`) on `linespots_beta_glmm` (3.85x over `nutpie`). On `eight_schools_noncentered`, it ties `nutpie` (`13,528.0` vs. `12,739.5` ESS/s, `1.06x` with overlapping seed ranges).

In total-cost-accounted `Bulk ESS/1kG`, Compiler-Reparam HMC leads on the five non-trivial geometries (`93.03` vs. `0.18` on `neals_funnel_20d`, `108.78` vs. `0.89` on `rosenbrock_10d`, `7.84` vs. `1.17` on `eight_schools_centered`, `122.74` vs. `7.99` on `bodyfat_gamma`, and `24.11` vs. `6.55` on `linespots_beta_glmm`). Three limitations also appear in @tab:cmdstan. First, on `eight_schools_noncentered`, `nutpie`'s Fisher-divergence adaptation attains higher gradient efficiency (`50.22` vs. `38.03` `Bulk ESS/1kG`, `0.76x`) because Pass 3 falls back to standard diagonal BlackJAX warmup. Second, Compiler-Reparam HMC retains 13 residual divergences on `linespots_beta_glmm` ($hat(R) = 1.012$, vs. 0 for all baselines) and 271 on `eight_schools_centered` ($hat(R) = 1.017$). Third, Stan and `nutpie` C++ builds are reusable across datasets, whereas Phase 1 reruns per posterior; under Phase 1 plus warmed sampling (excluding XLA JIT) against full cold runs, `BlackJAX` beats Compiler-Reparam on 3 of 6 targets (`eight_schools_centered` `403.9` vs. `43.3`, `eight_schools_noncentered` `2,953` vs. `619`, `bodyfat_gamma` `1,223.8` vs. `402.8`), while Compiler-Reparam leads `nutpie` and `CmdStan` on `neals_funnel_20d`, `rosenbrock_10d`, `bodyfat_gamma`, and `linespots_beta_glmm`.

#figure(
  include "../results/tables/table5_cmdstan_comparison.typ",
  caption: [Head-to-head 4-engine NUTS comparison on an idle AMD EPYC 7B12 VM (1 physical core / 2 vCPU threads, 12 GB RAM; 4 chains, 3 seeds, 600 sampling draws per chain per seed). Warmed sampling wall time and `Warmed Bulk ESS/s` exclude one-time compilation (`nutpie`/BridgeStan: 15.63 s to 24.34 s; `CmdStan`: 7.73 s to 15.58 s; `BlackJAX` XLA JIT: 5.75 s to 9.19 s; `Compiler-Reparam HMC`: 2.15 s to 16.26 s Phase-1 plus 5.80 s to 9.55 s XLA JIT), while `Bulk ESS/1kG` charges all Phase-1 compiler, warmup, and sampling gradients.],
) <tab:cmdstan>

= Limitations and Failure Modes

Although the Pass-3 gate ($rho_"aff" <= 0.40$) avoids the Laplace regression on `eight_schools_noncentered` ($12.91 -> 32.55$ bulk ESS/1k, 1 divergence), residual divergences and slightly elevated $hat(R)$ remain on `eight_schools_centered` (153 of 7,200 transitions, `[83, 39, 31]` across seeds, vs. 37 for dense NUTS; 271 and $hat(R) = 1.017$ on Colab), `linespots_beta_glmm` (17 of 7,200, `[2, 12, 3]`, vs. 0 for diagonal NUTS; 13 and $hat(R) = 1.012$ on Colab), and `hierarchical_funnel_100d_2parent` (3 of 7,200, `[3, 0, 0]`, $hat(R) = 1.012$). On `eight_schools_centered`, this is a defect in Pass 2a rather than an open question: Pass 2a fits a spurious quadratic shear (`edge 9 -> 0`, $q = -2.85$) from $log tau$ to a single school effect on a model with no ridge, and disabling Pass 2a cuts divergences from 153 to 2 while raising bulk ESS/1k from 10.88 to 40.26. Adding an accept/reject gate to Pass 2a (requiring the edge to lower $rho_"aff"$ or the score-nonlinearity residual, and forbidding edges whose parent is a detected scale parent) and running a per-pass ablation across all 11 targets remain to be completed.

Several components rely on finite probes and empirical thresholds. As shown in Section 2, $rho_"aff" = 0$ does not certify Gaussianity (quartic perturbations orthogonal to $bold(1)$ yield $rho_"aff" = 0$), deterministic permutation equivariance can break on ties or for $d > 64$ fixed Rademacher probes, and Pass-1 point-probe tainting can miss stationary inputs at $x_"probe" = 0.13 bold(1)$. The method is not equivariant to translation, scale, or rotation: non-`exp` scale functions (`softplus`, `jnp.power`), rotated ridges, cubic ridges, and rescaled data units cause Passes 1 and 2a to fall back to the identity or shift $lambda$ against the `[-4, 4]` anchor clip. Furthermore, all heuristic constants and thresholds (including the `0.40` Pass-3 gate sitting between `0.344` and `0.549`) were set on the 11 reported targets with no held-out `posteriordb` sweep.

Pass 2a is capped at DAG depth 1 to prevent floating-point overflow during leapfrog trajectories, since composing $L$ quadratic layers produces a polynomial of degree $2^L$. Deeply chained nonlinear ridges (depth $L >= 2$) and ridges in $d > 40$ therefore remain outside Pass 2a's scope and require bounded or spline-based monotone triangular maps @baptista2024representation. Finally, unimodal Laplace whitening cannot bridge disconnected modes; our benchmarks also omit empirical comparisons against VIP, NeuTra, Pathfinder initialization, and normalizing-flow adaptation in `nutpie`. On cheap low-dimensional targets like `blr` ($d=6$), compilation overhead makes total wall time longer than diagonal NUTS (5.25 s vs. 3.10 s) even though gradient efficiency improves 24x. While the 100D two-parent funnel compiles in 3.41 s (1,957 gradient equivalents), exact $d times d$ Hessians become expensive for $d >> 200$; replacing Pass 2b with low-rank-plus-diagonal Fisher-divergence preconditioning @seyboldt2026fisher would scale linearly in $d$ while preserving composition with Pass 1.

= Conclusion

Inspecting traced `jaxpr` computation graphs enables automatic geometric reparameterization of JAX `log_prob` callables that exhibit axis-aligned `exp`-family scale structure or axis-aligned quadratic ridges. Combining `jaxpr` taint analysis, 1D diagonal curvature-stationarity partial non-centering with Laplace-marginalized anchoring, depth-1 third/fourth-order ridge flattening, symmetric square-root whitening, and an empirical Pass-3 gate with tiered warmup into a frozen Phase-1 diffeomorphism lets Euclidean NUTS match diagonal NUTS (`1.00x`) on non-centered Eight Schools, outperform converged diagonal NUTS by `5.1x` to `157x` (`1.7x` to `259x` over converged dense NUTS) in total-cost-accounted bulk ESS per 1,000 gradients across 600-draw chains, and mix on four funnel/centered-hierarchical targets where baselines fail to converge under the 400-step warmup budget (`10.88` to `100.90` ESS/1k).

At the same time, the evaluation identifies clear boundaries: on the two real-world case studies, dense NUTS has higher sampling-phase efficiency once warmup is paid (`0.90x` on `linespots_beta_glmm`, `0.88x` on `bodyfat_gamma`); gains on affine-only targets (`ill_cond_gaussian_100d`, `blr`, `bodyfat_gamma`) come from Laplace preconditioning and shorter warmup; and ungated Pass 2a degrades `eight_schools_centered` (`153` divergences vs. `2` when disabled, `10.88` vs. `40.26` ESS/1k). In a 4-engine comparison against `nutpie 0.16.11`, `CmdStan 2.40.0`, and `BlackJAX NUTS`, Compiler-Reparam HMC leads on 5 of 6 targets in gradient efficiency (`3.68x` to `512x` in `Bulk ESS/1kG`) and warmed `Bulk ESS/s` (`3.85x` to `273x`) while tying `nutpie` on `eight_schools_noncentered` (`1.06x` in `ESS/s`, `0.76x` in `Bulk ESS/1kG`).

= AI Assistance Disclosure

Portions of the code implementation, benchmark scripting, statistical analysis, and manuscript drafting were assisted by large language models, specifically Gemini 4 Neon and Gemini 4 Hydrogen. The 17-test verification suite checks numerical invertibility, Jacobian determinants against `jacfwd`, target invariance, and diagnostic accounting in `float64`, while mathematical proofs and benchmark artifacts were reviewed by the author.
