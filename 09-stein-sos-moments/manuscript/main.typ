#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Standard Bayesian methods such as Markov chain Monte Carlo and variational inference do not return deterministic finite-time containment intervals for posterior expectations or $log Z$. On multimodal posteriors with deep barriers, local samplers can trap in one mode even when $hat(R) = 1.000$ suggests convergence. We develop a sampling-free method enclosing $EE_p[f(X)]$ and $log Z$ for unnormalized densities $p(x) prop exp(V(x))$ on $K = [-1, 1]^d$, and for heavy-tailed Student-$t$ posteriors on $RR^d$ admitting product Jacobi compactification. Pairing boundary-vanishing first-order Stein moment equations with the Lasserre Moment-SOS semidefinite hierarchy eliminates $Z$ and boundary integrals. We prove uniqueness of the Stein equations on $K$, monotonicity and strong duality of the hierarchy, and a posteriori dual sum-of-squares verification via factored Gram matrices and outward-rounded dyadic rational arithmetic. Extensions address deep barriers via basin partitioning, sparse chains and grids via chordal cliques, non-polynomial potentials via total-variation transfer, $log Z$ via thermodynamic integration, and unbounded moments via fractional programs. Validated adaptive quadrature wins for $d <= 2$ but returns vacuous $[-1, 1]$ enclosures on a $3 times 3$ loopy grid ($d = 9$), where sparse Stein-SOS certifies width 0.228 in 1.47 s.
  ],
  keywords: (
    "Bayesian inference",
    "Lasserre hierarchy",
    "sum-of-squares optimization",
    "Stein's method",
    "certified enclosures",
    "semidefinite programming",
  ),
  bib-path: "/09-stein-sos-moments/manuscript/references.bib",
)

= Introduction

Computing posterior expectations
$ EE_p[f(X)] = 1 / Z integral_K f(x) exp(V(x)) dif x, quad Z = integral_K exp(V(x)) dif x $ <eq:target>
from an unnormalized log-density $V : K -> RR$ is the central numerical task of Bayesian inference. When $V$ is non-concave, the posterior can exhibit multiple modes, ridges, or strong skew, and standard inference methods provide no finite-time global containment guarantees.

Markov chain Monte Carlo methods such as NUTS @hoffman2014no are asymptotically exact under ergodicity, yet chains initialized in one basin of a deep-barrier posterior can mix locally and report $hat(R) approx 1.00$ while missing substantial mass elsewhere. Variational inference @blei2017variational returns point estimates without moment error bounds, and computational Stein methods @gorham2015measuring @liu2016kernelized @oates2017control @anastasiou2023stein avoid $Z$ but remain sample-based. Validated interval and Taylor-model quadrature @makino2003taylor @moore2009introduction @tucker2011validated give rigorous enclosures on compact boxes and outperform moment-SDP relaxations on low-dimensional ($d <= 2$) and treewidth-1 chain targets, but general box subdivision scales as $O(h^(-d))$.

We pair boundary-vanishing Stein moment identities @stein1972bound @ley2017stein with the Lasserre Moment-SOS hierarchy @lasserre2001global @lasserre2002bounds @parrilo2003semidefinite @henrion2020moment to compute sampling-free, $Z$-free certified bounds on posterior expectations over $K = [-1, 1]^d$ and compactifiable domains on $RR^d$. Related moment-SDP methods appear in stationary SDE/CME bounds via second-order Fokker-Planck generators @kuntz2016bounding @fantuzzi2016bounds @ghusinga2017exact @dowdy2018bounds @kuntz2021stationary, Stokes-constrained exponential integrals @tacchi2022stokes, and the Schwinger-Dyson bootstrap @lin2020bootstraps @kazakov2022analytic. Targeting unnormalized Bayesian posteriors, we prove Stein uniqueness on $K$ (Theorem 1), hierarchy convergence and strong duality (Theorem 2), and rational dual SOS verification @jansson2008rigorous @roux2018validating (Theorem 3). We extend the framework to chordal-clique sparsity @lasserre2006convergent @waki2006sums @magron2023sparse (Theorem 4), non-polynomial total-variation transfer @atar1997exponential (Theorem 5), Dual-SOS thermodynamic integration for $log Z$ (Proposition 1), and boundary-weighted rational compactification with Chebyshev Charnes-Cooper fractional SDPs for unbounded Student-$t$ posteriors (Proposition 2). Proofs and low-level verification details appear in Appendices A and B.

= Methodology and Theoretical Guarantees

Let $K = [-1, 1]^d$, let $NN_0^d$ denote multi-indices with $|alpha| = sum_(i=1)^d alpha_i$, and let $bold(v)_r(x) in RR^(s(r))$ be the monomial basis of degree at most $r$, where $s(r) = binom(d + r, r)$. For a truncated moment vector $m = (m_alpha)_(|alpha| <= 2r) in RR^(s(2r))$, the *moment matrix* $M_r(m) in SS^(s(r))$ has entries $(M_r(m))_(alpha, beta) = m_(alpha + beta)$, and for $g_i(x) = 1 - x_i^2$, the *localizing matrix* $M_(r-1)(g_i m) in SS^(s(r-1))$ has entries $(M_(r-1)(g_i m))_(alpha, beta) = m_(alpha + beta) - m_(alpha + beta + 2 e_i)$.

== Boundary-Vanishing Stein Moment Identities

For a polynomial log-density $V in RR[x]$ of degree $d_V$ defining $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$, define for each coordinate $i in {1, dots, d}$ and $beta in NN_0^d$ the boundary-vanishing test polynomial $u_(i, beta)(x) = (1 - x_i^2) x^beta$ and its first-order Stein image
$ cal(T)_i(x^beta) := partial_i ((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta partial_i V(x) in RR[x], $ <eq:stein>
which has degree at most $|beta| + d_V + 1$.

#theorem(title: "Stein Moment Identities")[
  Let $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$ with $V in RR[x]$.
  1. $EE_p[cal(T)_i(x^beta)] = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$.
  2. Conversely, if $mu$ is any Borel probability measure supported on $K$ satisfying $integral_K cal(T)_i(x^beta) dif mu(x) = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$, then $mu = p(x) dif x$.
]

== Primal Moment and Dual SOS Hierarchy

For $f(x) = sum_(|alpha| <= 2r) c_alpha x^alpha$ and relaxation order $r >= r_0 := max(ceil(deg(f) \/ 2), ceil((d_V + 1) \/ 2))$, collect all Stein identities $cal(T)_i(x^beta)$ with $|beta| <= 2r - 2 - deg(partial_i V)$ (taking $deg(0) := 0$) into $A_r m = 0$. The primal order-$r$ Stein-Lasserre SDP for the lower bound is
$ underline(rho)_r(f) = inf_(m in RR^(s(2r))) { c^top m : m_0 = 1, A_r m = 0, M_r(m) succ.eq 0, M_(r-1)((1 - x_i^2) m) succ.eq 0 space forall i = 1, dots, d }, $ <eq:primal>
with upper bound $overline(rho)_r(f) = -underline(rho)_r(-f)$. Its Lagrangian dual maximizes $gamma in RR$ over $lambda in RR^(K_r)$ and PSD Gram matrices $Q_0 in SS_+^(s(r))$, $Q_1, dots, Q_d in SS_+^(s(r-1))$ subject to
$ f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) = bold(v)_r(x)^top Q_0 bold(v)_r(x) + sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x). $ <eq:dual>

#theorem(title: "Hierarchy Convergence and Duality")[
  For every $f in RR[x]$ and every relaxation order $r >= r_0$:
  1. $underline(rho)_r(f) <= underline(rho)_(r+1)(f) <= EE_p[f(X)] <= overline(rho)_(r+1)(f) <= overline(rho)_r(f)$.
  2. Slater's condition holds strictly for @eq:primal at every $r >= r_0$, the feasible set is compact, the primal value is finite, and the dual optimum is attained with zero duality gap.
  3. $lim_(r -> infinity) underline(rho)_r(f) = lim_(r -> infinity) overline(rho)_r(f) = EE_p[f(X)]$.
]

== A Posteriori Verified Dual SOS Certificates

Floating-point conic solvers @goulart2024clarabel terminate with nonzero residuals, so primal optima can slightly overshoot $EE_p[f(X)]$. Following verified-SDP certification @jansson2008rigorous @roux2018validating, we certify every bound directly from dual variables.

#theorem(title: "Verified Dual SOS Certificate")[
  Let $(gamma, lambda, {B_ell}_(ell=0)^d)$ be any candidate dual tuple and real factor matrices from an arbitrary numerical solver, and set $Q_ell := B_ell B_ell^top$ in exact arithmetic (so $Q_ell succ.eq 0$ identically). Define the monomial-basis residual
  $ r(x) := f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) - bold(v)_r(x)^top Q_0 bold(v)_r(x) - sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x) = sum_(|alpha| <= 2r) r_alpha x^alpha. $ <eq:residual>
  Then, independently of solver convergence or primal feasibility,
  $ gamma - norm(r)_1 <= EE_p[f(X)], quad norm(r)_1 := sum_(|alpha| <= 2r) |r_alpha|. $ <eq:cert>
]

In execution, our verifier extracts PSD factors $B_ell$, converts binary64 coefficients of $V, f, gamma, lambda, B_ell$ to exact dyadic rationals, reconstructs every $cal(T)_k(x)$ without pruning, evaluates $Q_ell = B_ell B_ell^top$, $r(x)$, $norm(r)_1$, and $gamma - norm(r)_1$ in exact dyadic arithmetic, and rounds final endpoints outward to binary64. Three algebraic refinements (surjective Stein inversion, lower-triangular Cholesky factors $L_ell$, and post-factorization multiplier re-solve) accelerate verification and cut $norm(r)_1$ by $29%$ to $38%$ without weakening Theorem 3 (Appendix B).

== Correlative Sparsity and Chordal Clique Decomposition

Dense Lasserre SDPs scale as $s(r) = binom(d + r, r)$, becoming expensive beyond $d approx 4$. Let $G_V = ([d], E_V)$ be the *correlative sparsity graph* of $V(x)$, with edge $(i, j)$ whenever $x_i$ and $x_j$ co-occur in a monomial of $V$.

#theorem(title: "Correlative Sparsity Decomposition")[
  Let $G_V$ be the correlative sparsity graph of $V(x)$ on $K = [-1, 1]^d$.
  1. If $G_V$ decomposes into connected components $C_1, dots, C_M$, then $p(x) = product_(m=1)^M p_m(x_(C_m))$ factors. For any additive $f(x) = sum_(m=1)^M f_m(x_(C_m))$, solving $M$ independent order-$r$ Stein-Lasserre SDPs of block sizes $binom(|C_m| + r, r)$ yields the exact same finite-order optimum as the global dense order-$r$ SDP.
  2. If $G_V$ is connected and covered by variable subsets (e.g., maximal cliques of a chordal extension @lasserre2006convergent @waki2006sums) $I_1, dots, I_p$, restrict moments to $cal(A)_"sparse" = union_(k=1)^p {alpha : op("supp")(alpha) subset.eq I_k, |alpha| <= 2r}$, impose clique PSD blocks $M_r(m; I_k) succ.eq 0$ and $M_(r-1)((1 - x_i^2) m; I_k) succ.eq 0$ ($i in I_k$), and enforce all Stein identities $cal(T)_i(x^beta)$ whose monomials lie in $cal(A)_"sparse"$. Then for any objective $f$ supported in $cal(A)_"sparse"$, every finite-$r$ primal and dual SOS bound (Theorem 3) remains valid, reducing maximal PSD block size from $binom(d + r, r)$ to $max_k binom(|I_k| + r, r)$.
]

On a chain $I_k = {k, k + 1}$, any univariate test polynomial $x_i^(beta_i)$ produces a Stein image $cal(T)_i(x_i^(beta_i))$ supported in $cal(A)_"sparse"$, coupling neighboring cliques without increasing clique size.

== Certified Non-Polynomial Transfer and Thermodynamic Integration

For smooth non-polynomial log-densities, we fit a polynomial surrogate $hat(V) in RR[x]$ on $K$ and enclose $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$ using outward-rounded Chebyshev-basis interval arithmetic in first-order mean-value form (Appendix B; conditional on a $2$-ULP math-library accuracy bound for elementary kernels, removable via MPFI or Arb).

#theorem(title: "Total-Variation Expectation Transfer")[
  Let $V : K -> RR$ be measurable and bounded, let $hat(V) in RR[x]$ satisfy $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, and let $hat(p)(x) prop exp(hat(V)(x))$ on $K$. For any bounded observable $f : K -> [f_min, f_max]$ with oscillation $op("osc")(f) := f_max - f_min$,
  $ |EE_p[f(X)] - EE_(hat(p))[f(X)]| <= op("osc")(f) tanh(delta_V / 2) <= delta_V / 2 op("osc")(f). $ <eq:transfer>
  This classical Birkhoff-Hilbert transfer bound @atar1997exponential is sharp and attained by a two-level measurable partition of $K$.
]

Coupling Theorem 3 with thermodynamic integration turns $Z$-free moment enclosures into certified bounds for $log Z$.

#proposition(title: "Certified log Z via Thermodynamic Integration")[
  Consider $p_beta(x) = Z(beta)^(-1) exp(V_0(x) + beta ell(x))$ on $K = [-1, 1]^d$ for $beta in [0, 1]$, with known $log Z(0)$ and polynomial $V_0, ell in RR[x]$. Let $0 = beta_0 < beta_1 < dots < beta_M = 1$ be any grid, let $[underline(v)_j, overline(v)_j]$ be Theorem 3 verified dual SOS enclosures for $mu(beta_j) := EE_(p_(beta_j))[ell(X)]$, and define the monotone envelopes $tilde(underline(v))_j := max_(0 <= i <= j) underline(v)_i$ and $tilde(overline(v))_j := min_(j <= i <= M) overline(v)_i$. Then, unconditionally for polynomial $V_0, ell$,
  $ log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(underline(v))_j <= log Z(1) <= log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(overline(v))_(j+1). $ <eq:ti-logz>
  Moreover, if $V$ is non-polynomial and $hat(V) = V_0 + ell in RR[x]$ satisfies $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, then (conditional on the $delta_V$ bound)
  $ underline(log hat(Z)) - delta_V <= log Z <= overline(log hat(Z)) + delta_V. $ <eq:ti-transfer>
]

Total width separates into the $O(1 \/ M)$ Riemann discretization gap, the fixed-order SDP node width, and $2 delta_V$. All tempered potentials, rational $log Z(0)$ enclosures, and Riemann sums are assembled in exact rational arithmetic before outward binary64 rounding (Appendix B).

== Rational Compactification on Unbounded Domains

To certify unbounded posteriors $pi(u) prop exp(U(u))$ on $RR^d$ without truncation, apply the coordinatewise bijection
$ u_i = psi(x_i) := (s x_i) / (1 - x_i^2), quad (dif u_i) / (dif x_i) = s (1 + x_i^2) / (1 - x_i^2)^2, quad x in (-1, 1)^d, $ <eq:ratmap>
with scale $s > 0$. Whenever the pull-back density admits the *product Jacobi form*
$ p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x)), quad alpha_i > -1, $ <eq:weighted-dens>
with smooth bounded $W$ on $[-1, 1]^d$, the Jacobi weights absorb the boundary singularities. This holds for univariate Student-$t_nu$ mixtures ($alpha = nu - 1$) and smoothly coupled products of Student-$t_nu$ marginals, though not for isotropic multivariate $t_nu$ or super-quadratic Gaussian tails (where $W -> -infinity$ as $|x_i| -> 1^-$ and $delta_W = infinity$).

#proposition(title: "Boundary-Weighted Stein Operator and Unbounded Moments")[
  Let $p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x))$ on $K = [-1, 1]^d$ with $alpha_i > -1$ and $W in RR[x]$ (smooth non-polynomial $W$ enters via Theorem 5 with surrogate $hat(W)$ and error $delta_W$). Define
  $ cal(T)_i^((alpha))(x^beta) := beta_i x^(beta - e_i) - (beta_i + 2 + 2 alpha_i) x^(beta + e_i) + (1 - x_i^2) x^beta partial_i W(x) in RR[x]. $ <eq:weighted-stein>
  Then:
  1. $EE_p[cal(T)_i^((alpha))(x^beta)] = 0$ for all $i, beta$, and Theorems 1 through 5 hold verbatim.
  2. Under @eq:ratmap and @eq:weighted-dens, whenever $alpha_i - k > -1$ for $k in {1, 2}$,
  $ EE_pi[U_i^k] = (EE_(tilde(p))[(s X_i)^k]) / (EE_(tilde(p))[(1 - X_i^2)^k]), $ <eq:raw-ratio>
  where $tilde(p)$ shares $W(x)$ with shifted weight $tilde(alpha)_i = alpha_i - k > -1$.
]

Applying Theorem 5 separately to the numerator and denominator of @eq:raw-ratio before interval division inflates width $4$ to $5$ times, and high-degree monomials ill-condition the SDP. Two refinements resolve both issues:
- *Chebyshev moment/SOS basis:* Representing $m_k = EE_p[T_k(X)]$ keeps multiplication $T_i T_j = 1 / 2 (T_(i+j) + T_(|i-j|))$ and Stein differentiation $(1 - x^2) T_k'(x) = (k \/ 2)(T_(k-1) - T_(k+1))$ exact dyadic, and Theorem 3 holds verbatim with $norm(r)_(1, "Cheb") := sum_k |r_k|$.
- *Charnes-Cooper fractional Stein-SOS SDP:* Homogenizing @eq:primal by $t = 1 \/ EE_(tilde(p))[(1 - X_i^2)^k] > 0$ replaces $m_0 = 1$ with $chevron.l (1 - x_i^2)^k, tilde(m) chevron.r = 1$ while preserving $A_r tilde(m) = 0$ and PSD cones. Its dual solves $(s x_i)^k - gamma (1 - x_i^2)^k - sum_ell lambda_ell cal(T)_ell^((tilde(alpha)))(x) in "SOS"$. Applying Theorem 5 once to $g_gamma(x) := (s x_i)^k - gamma (1 - x_i^2)^k$ and dividing by a certified lower bound $underline(D)_(tilde(p)) <= EE_(tilde(p))[(1 - X_i^2)^k]$ yields
$ EE_pi[U_i^k] >= gamma - (norm(r)_1 + op("osc")(g_gamma) tanh(delta_W \/ 2)) / underline(D)_(tilde(p)), $ <eq:charnes-cooper>
with the upper bound obtained symmetrically from $-(s x_i)^k$.

= Experimental Evaluation

We implement the solver in Python using Clarabel @goulart2024clarabel (gap and feasibility tolerances $10^(-10)$, max 400 iterations) with dyadic rational dual verification (Theorem 3), archiving Experiment 1 dual certificates for independent replay. Numerical references (labeled Truth in tables) use 1D adaptive quadrature (tolerance $10^(-13)$), 2D 80-node tensor Gauss-Legendre quadrature, 64-node transfer-matrix integration for $d in {6, 8, 10}$ chains, 16/24-node tensor-network contraction for the $3 times 3$ grid, and closed-form Student-$t$ moments. All displayed intervals are outward-rounded in decimal from computed binary64 endpoints. Across all six experiments, 113 certified rows are evaluated (80 unconditional dyadic-rational polynomial bounds and 33 non-polynomial bounds conditional on the 2-ULP math-library bound; 105 distinct non-trivial bounds after excluding 4 re-solved Experiment 2 rows, 2 duplicate $d = 2$ rows, and 2 unconstrained $r = 2$ rows); every single interval contains its reference value.

== Experiment 1: Hierarchy Convergence and Dual Certification

We test dense Stein-Lasserre relaxations across $r in {2, 3, 4, 5, 6, 8, 10}$ (1D skewed quartic, $r = 2 < r_0 = 3$ as baseline), $r in {3, 4, 5, 6, 8, 10}$ (1D bimodal targets), and $r in {3, 4, 5, 6}$ (2D) on four polynomial log-densities on $[-1, 1]^d$:
- *1D Skewed Quartic:* $V(x) = -2 x^4 - 1.5 x^3 + 0.5 x^2 + 1.2 x$.
- *1D Bimodal ($Delta V_"sym" = 1.76$, tilted drops $1.21, 2.39$):* $V(x) = -6 x^4 + 6.5 x^2 + 0.8 x$.
- *1D Deep Bimodal ($Delta V_"sym" = 10.9$, tilted drops $10.52, 11.26$):* $V(x) = -36 x^4 + 39.6 x^2 + 0.5 x$.
- *2D Coupled Quartic:* $V(x_1, x_2) = -3 x_1^4 + 2.5 x_1^2 + 0.6 x_1 - 3 x_2^4 + 2.5 x_2^2 - 0.5 x_2 + 1.5 x_1 x_2$.

#figure(
  image("../results/figures/fig1_convergence.svg", width: 76%),
  caption: [Certified dual SOS width vs. relaxation order $r$ on 1D and 2D polynomial targets.],
) <fig:conv>

#figure(
  include "../results/tables/tab1_convergence.typ",
  caption: [Representative Experiment 1 certified bounds (outward-rounded to 5 decimals; selected $norm(r)_1 <= 5.0 times 10^(-8)$, full 50-row range $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$). Every $Q_ell = B_ell B_ell^top succ.eq 0$ in exact arithmetic and every enclosure contains the reference.],
) <tab:conv>

@fig:conv and @tab:conv exhibit two regimes. On the unimodal skewed quartic, $EE[x]$ width contracts from $4.18 times 10^(-1)$ ($r = 3$) to $3.10 times 10^(-5)$ ($r = 10$, $[0.11346, 0.11350]$ around $0.11348$) in $0.030$ s; on the moderate double-well ($Delta V_"sym" = 1.76$), width drops from $1.01$ ($r = 4$) to $6.62 times 10^(-3)$ ($r = 10$) in $0.049$ s. On the deep double-well ($Delta V_"sym" = 10.9$, saddle-to-mode ratio $exp(-10.9) approx 1.8 times 10^(-5)$), low-degree polynomials cannot separate mode weights, leaving $EE[x] in [-0.7241, +0.7313]$ while certifying $EE[x^2]$ to width $1.09 times 10^(-2)$ ($[0.53084, 0.54173]$). On the 2D coupled quartic, $r = 6$ certifies $EE[x_1]$ to width $0.111$ and $EE[x_1^2]$ to $0.021$ in $1.5$ to $1.8$ s.

== Experiment 2: Multimodal Trapping and Basin Partitioning

We compare Stein-SOS against 4-chain BlackJAX NUTS (800 warmup, 1500 draws, local vs. diffuse initialization on $x = tanh(u)$, split-ESS 95% MC intervals) and BlackJAX Adaptive Tempered SMC (8 replicates of 512 particles, target ESS $0.75$, 5 fixed-step HMC steps at $0.15$, $z = 1.96$; using $t_7 = 2.365$ widens intervals by $20.7%$ without changing the 2D miss) on the two 1D bimodal targets and a 2D deep bimodal target $V(x_1, x_2) = -24(x_1^2 - 0.55)^2 - 24(x_2^2 - 0.55)^2 + 0.7 x_1 - 0.5 x_2 + 4.0 x_1 x_2$ (dominant diagonal modes $16.65$ and $16.96$ nats above $(0, 0)$). BlackJAX wall times ($12.5$ to $62.8$ s) include JAX JIT compilation, so we make no sampling-speedup claims.

#figure(
  include "../results/tables/tab2_mcmc_comparison.typ",
  caption: [Multimodal comparison on $EE[x_1]$ (outward-rounded to 4 decimals). Diffuse NUTS traps on 1D deep bimodal ($hat(R) = 1.000$) and fixed-step SMC misses on 2D deep bimodal; unpartitioned Stein-SOS encloses all three targets.],
) <tab:mcmc>

In @tab:mcmc, NUTS mixes on the moderate barrier ($hat(R) = 1.002$, width $0.084$ to $0.087$), while Stein-SOS ($r = 10$) certifies width $0.0066$ in $0.050$ s. On the 1D deep barrier (reference $+0.2570$), diffuse NUTS traps all four chains in the positive mode ($[+0.7270, +0.7343]$, $hat(R) = 1.000$, error $0.4736$), local NUTS fails to mix ($hat(R) = 9.414$), Adaptive SMC encloses the reference to width $0.068$ ($[0.2068, 0.2749]$), and unpartitioned Stein-SOS returns $[-0.7241, +0.7313]$ (width $1.455$). On the 2D deep barrier (reference $+0.1257$), NUTS fails to mix ($hat(R) > 7.2$) and fixed-step SMC misses ($[+0.1386, +0.1776]$), while unpartitioned Stein-SOS encloses $[-0.7574, +0.7699]$ in $0.72$ s.

*Basin-Partitioned Stein-SOS.* Splitting $K = [-1, 1]$ at $x = 0$ into $K_- = [-1, 0]$ and $K_+ = [0, 1]$ via exact dyadic maps $x = 1 / 2 (y minus.plus 1)$, certifying each unimodal basin's conditional mean $mu_plus.minus$ ($r = 10$) and Dual-SOS TI $log tilde(Z)_plus.minus$ ($r = 8$), and combining via pure-rational mixture arithmetic $EE_p[f] = (1 - w_+) mu_- + w_+ mu_+$ with $w_+ = sigma(log tilde(Z)_+ - log tilde(Z)_-)$ resolves the metastability plateau (@tab:basin). Rescaling immediately certifies $mu_plus.minus$ to width $2.4 times 10^(-5)$. Without symmetry assumptions ($V_0 equiv 0$), general basin TI ($M = 100$) cuts $EE[x]$ width $47.0 times$ to $0.0310$ ($[+0.2414, +0.2724]$, $2.2 times$ tighter than SMC) and tightens $log Z$ $12.3 times$ to $0.0488$ in $2.55$ s. Exploiting the reflection-symmetric reference $V_0 = V_"even"$ (where $log Z_+(0) = log Z_-(0)$ cancels), relative basin TI ($M = 20$) cuts width $11{,}108 times$ to $1.31 times 10^(-4)$ ($[+0.25697, +0.25711]$, $w_+ in [0.67422, 0.67430]$) in $0.52$ s.

#figure(
  include "../results/tables/tab7_basin_partition.typ",
  caption: [Basin-partitioned Stein-SOS on 1D deep bimodal ($Delta V_"sym" = 10.9$, reference $EE[x] = +0.25702$, $log Z = +10.05435$; exact dyadic arithmetic, $norm(r)_1 <= 5.1 times 10^(-8)$).],
) <tab:basin>

== Experiment 3: Certified Non-Polynomial Transfer

We evaluate Theorem 5 on two 2D smooth non-polynomial targets on $[-1, 1]^2$: (1) *2D Bayesian Logistic Regression* with $n = 8$ binary observations, $V(x) = -1 / 2 (x_1^2 + x_2^2) - sum_(j=1)^8 log(1 + exp(-y_j w_j^top x))$; and (2) *2D Student-$t$ + Trigonometric*, $V(x) = -2.0 log(1 + 1.5(x_1 - 0.25)^2 + 1.5(x_2 + 0.2)^2) + 0.8 cos(1.5 x_1) - 0.6 x_1 x_2$. Surrogates $hat(V)$ of degrees $d_(hat(V)) in {2, 4, 6}$ are fit on Chebyshev-Lobatto nodes and $delta_V$ is enclosed on a $64 times 64$ grid ($55$ to $203$ ms across all 18 conditional rows).

#figure(
  include "../results/tables/tab3_nonpoly_transfer.typ",
  caption: [Interval-certified non-polynomial transfer for $EE[x_1]$ (all 18 target-degree-observable rows contain the reference, conditional on the 2-ULP math-library bound; outward-rounded to 4 decimals).],
) <tab:nonpoly>

In @tab:nonpoly, total certified width on 2D logistic regression drops from $0.100$ ($d_(hat(V)) = 2$) to $0.0133$ ($d_(hat(V)) = 4$, $delta_V = 5.16 times 10^(-3)$, $0.48$ s) and $9.50 times 10^(-3)$ ($d_(hat(V)) = 6$, $delta_V = 3.34 times 10^(-3)$, $[0.3108, 0.3204]$ around $0.3159$, $3.74$ s). On the steeper Student-$t$ trigonometric target, $delta_V$ falls from $0.704$ to $0.0564$, cutting total width from $1.353$ to $0.115$ ($[0.0907, 0.2057]$ around $0.1488$). In both cases, Chebyshev-basis interval evaluation avoids monomial wrapping and surrogate accuracy governs total width.

== Experiment 4: Chordal-Clique Sparsity and Loopy $3 times 3$ Grid Crossover

We test Theorem 4 on skewed cubic Markov chains on $[-1, 1]^d$ ($d in {2, 4, 6, 8, 10}$), $V(x) = sum_(i=1)^d (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.8 sum_(i=1)^(d-1) x_i x_(i+1)$ ($b_i = +0.7$ odd, $-0.5$ even), targeting interior marginal $EE[x_(floor(d \/ 2) + 1)]$ against 64-node transfer-matrix integration. At $r = 4$, chordal-sparse moment and block counts grow linearly in $d$ with maximal PSD block fixed at $15 times 15$. At $d = 10$, dense Lasserre requires $43{,}758$ moments and a $1{,}001 times 1{,}001$ block, whereas sparse Stein-SOS uses $333$ moments ($131 times$ fewer) and $27$ blocks of size $<= 15 times 15$, certifying $[-0.2624, -0.1126]$ around $-0.1978$ in $2.40$ s (residual $< 4 times 10^(-7)$). Dropping cross-clique Stein identities incurs a relaxation penalty: at $d = 4, r = 3$, sparse width is $0.2196$ ($0.12$ s) vs. dense $0.1464$ ($5.93$ s), and chain widths stall near $0.14$ to $0.15$ for $d >= 6$, where transfer-matrix quadrature is far tighter.

*Loopy $3 times 3$ Grid ($d = 9$, Treewidth 3) vs. Validated Quadrature.* To map the crossover beyond treewidth-1 chains, we test a $3 times 3$ lattice on $[-1, 1]^9$ (12 edges), $V(x) = sum_(i=1)^9 (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.6 sum_((i, j) in E_"grid") x_i x_j$, targeting center vertex $EE[x_5]$ (reference $-0.03945$, verified to $5.6 times 10^(-16)$ across 16- and 24-node tensor-network contraction), against validated adaptive first-order mean-value Taylor quadrature (60,000-box budget). Dense Lasserre ($d = 9, r = 4$) needs $24{,}310$ moments and a $715 times 715$ block. Edge-clique Stein-SOS ($r = 4$, $409$ moments, max block $15 times 15$) certifies $EE[x_5] in [-0.1392, +0.0891]$ (width $0.2282$, residual $2.84 times 10^(-7)$) in $1.47$ s; $2 times 2$ plaquette cliques ($r = 3$, $735$ moments, max block $35 times 35$) tighten $r = 3$ from $0.4299$ to $0.2615$ ($9.43$ s), and automatic chordal extension ($r = 3$, 6 cliques of size $<= 4$) gives $0.3108$ ($8.21$ s). In @tab:grid, adaptive Taylor quadrature wins by orders of magnitude for $d <= 2$ ($10^(-8)$ to $5.7 times 10^(-4)$ width in $0.15$ to $0.27$ s), but returns a vacuous $[-1, 1]$ enclosure ($2.000$ width; $log Z$ width $7.106$) after $60{,}001$ box evaluations on the $d = 9$ grid where sparse Stein-SOS certifies width $0.2282$.

#figure(
  include "../results/tables/tab8_grid_and_crossover.typ",
  caption: [Crossover between validated adaptive Taylor quadrature (60,000 box evaluations) and Stein-SOS on $EE[x_i]$ across $d in {1, 2, 9}$. Quadrature wins for $d <= 2$ but returns vacuous $[-1, 1]$ on the $d = 9$ grid where sparse Stein-SOS certifies width $0.2282$ in $1.47$ s.],
) <tab:grid>

== Experiment 5: Certified $log Z$ via Dual-SOS Thermodynamic Integration

We evaluate Proposition 1 across five targets (1D/2D polynomial posteriors from Experiment 1 and 2D Bayesian logistic regression from Experiment 3 with $d_(hat(V)) = 4, delta_V = 5.16 times 10^(-3)$). Across all 13 grid configurations (11 unconditional, 2 conditional), every enclosure contains its reference and every SDP block minimum eigenvalue diagnostic is positive ($3.9 times 10^(-14)$ to $3.8 times 10^(-11)$).

#figure(
  include "../results/tables/tab5_certified_logz.typ",
  caption: [Representative sampling-free certified $log Z$ enclosures from Experiment 5 (outward-rounded to 4 decimals). All 13 configurations contain the reference, including the 10.9-nat deep bimodal barrier and non-polynomial 2D logistic regression (conditional on $delta_V$).],
) <tab:logz>

In @tab:logz, Riemann discretization contracts at $O(1 \/ M)$ while fixed-order SDP node width stays near $5.0 times 10^(-4)$ on the 1D skewed quartic (total width $0.0207$ at $M = 10$ to $0.0056$ at $M = 40$, $[+0.5636, +0.5692]$ in $1.23$ s); uniform grids slightly outperform greedy adaptive grids at $M = 20$ ($0.01061$ vs. $0.01136$ on skewed quartic; $0.0318$ vs. $0.0348$ on moderate bimodal). On the 10.9-nat deep bimodal target, adaptive TI ($M = 30$) certifies $log Z in [+9.7068, +10.3054]$ (width $0.5985$, $0.440$ from SDP node width) in $3.86$ s because $EE_(p_beta)[V]$ is nearly mode-symmetric. In 2D, adaptive TI ($M = 16$) certifies the coupled quartic to width $0.1423$ ($6.44$ s) and 2D logistic regression ($r = 5$) to $[-3.7955, -3.6508]$ (width $0.1446$, $9.56$ s).

== Experiment 6: Unbounded $RR^d$ Student-$t$ Posteriors and Charnes-Cooper SDP

We test Proposition 2 without domain truncation on three heavy-tailed posteriors (all 13 rows conditional on the 2-ULP math-library bound for $delta_W$): (1) *1D Shifted Student-$t_3(0.7, 1.2)$* ($s = 2.0, alpha = 2$); (2) *1D Bimodal Student-$t_3$ Mixture* $0.6 t_3(-2.0, 0.8) + 0.4 t_3(+2.5, 0.9)$ ($s = 3.0, alpha = 2$); and (3) *2D Coupled Student-$t_3$* $pi(u) prop (1 + (u_1 - 0.5)^2 \/ 3)^(-2) (1 + (u_2 + 0.4)^2 \/ 3)^(-2) exp(0.6 h(u_1) h(u_2))$ with $h(u) = u \/ sqrt(1 + u^2)$ ($s = 2.0, alpha = (2, 2)$).

#figure(
  include "../results/tables/tab9_cheb_charnes_cooper.typ",
  caption: [Chebyshev moment/SOS basis and Charnes-Cooper fractional SDP vs. monomial separate-ratio certification on Experiment 6 unbounded Student-$t_3$ targets (256 box subdivisions; outward-rounded to 4 decimals). All enclosures contain the reference.],
) <tab:cheb_cc>

Across all 13 Experiment 6 configurations, every enclosure contains its analytical or quadrature reference. With monomial separate-ratio certification, Chebyshev-basis interval evaluation certifies $delta_W = 0.0142$ ($d_(hat(W)) = 8$) on 1D Student-$t_3(0.7, 1.2)$, enclosing $EE[U] in [+0.6440, +0.7552]$ ($0.09$ s) and $EE[U^2] in [+4.6083, +5.0262]$ around $+4.8100$ ($0.08$ s), and $delta_W = 0.0640$ ($64 times 64$ grid, $d_(hat(W)) = 8, r = 6$) on 2D coupled Student-$t_3$, enclosing $EE[X_1] in [-0.0586, +0.2758]$ ($1.43$ s) and raw $EE[U_1] in [-0.4415, +1.0616]$ around $+0.4065$ ($2.68$ s). On the 1D bimodal mixture, however, raising monomial degree $10 -> 14 -> 16$ degrades conditioning catastrophically ($EE[X]$ residual $1.3 times 10^(-7) -> 5.1 times 10^(-3) -> 2.2 times 10^(-1)$; $EE[U]$ width $4.87 -> 6.24 -> 6.57$). Switching to the Chebyshev moment basis and Charnes-Cooper fractional SDP (@eq:charnes-cooper, @tab:cheb_cc) tightens 1D shifted $EE[U]$ $1.16 times$ to $0.0955$ ($[+0.6511, +0.7467]$, residual $7.7 times 10^(-9)$ vs. $7.0 times 10^(-6)$) and restores monotone contraction on the bimodal mixture with residuals $<= 1.3 times 10^(-6)$: at degree 16, $EE[X]$ contracts $4.31 times$ to $0.3044$ and raw $EE[U]$ contracts $4.60 times$ to $1.4268$ ($[-0.8910, +0.5360]$, cleanly excluding both modes at $-2.0$ and $+2.5$) in $0.51$ s.

= Discussion, Limitations, and Conclusion

Pairing boundary-vanishing first-order Stein identities with the Lasserre Moment-SOS hierarchy yields sampling-free, $Z$-free certified enclosures for posterior expectations, $log Z$, and unbounded Student-$t$ moments, with every interval across all benchmarks enclosing its reference value. Five practical boundaries govern where the method applies:
1. *Quadrature crossover:* As @tab:grid shows, validated adaptive Taylor quadrature and transfer-matrix integration outperform moment-SDP relaxations by orders of magnitude on $d <= 2$ and treewidth-1 chains. Stein-SOS becomes advantageous on non-separable moderate-dimensional or loopy sparse models (such as the $d = 9$ coupled grid) where box subdivision faces $O(h^(-d))$ blowup.
2. *Unbounded compactification:* Proposition 2 avoids truncation only when the rational pull-back has product Jacobi form @eq:weighted-dens with smooth bounded $W$ on $[-1, 1]^d$. Isotropic multivariate $t_nu$ and super-quadratic Gaussian tails ($W -> -infinity$ as $|x_i| -> 1^-$, giving $delta_W = infinity$) require tail-matched bijections or compact box truncation $[-R, R]^d$ with analytic tail bounds.
3. *Dimensional scaling and deep barriers:* Dense PSD blocks grow as $binom(d + r, r)$, restricting dense relaxations to $d <= 4$ at moderate $r$. Across deep barriers ($Delta V >= 10$), unpartitioned low-degree polynomials cannot resolve $O(e^(-Delta V))$ saddle density, requiring saddle-hyperplane basin partitioning (@tab:basin) or higher $r$.
4. *Basis conditioning:* Monomial moments ill-condition at high surrogate degree $d_(hat(V))$ ($r_0 >= ceil((d_(hat(V)) + 1) \/ 2)$). Chebyshev moments and Charnes-Cooper fractional SDPs fix this in 1D (@tab:cheb_cc); extending the Chebyshev basis to sparse multivariate cliques is a direct next step.
5. *Math-library assumption:* Polynomial certificates are unconditional in dyadic rational arithmetic for binary64-represented inputs, whereas non-polynomial bounds assume $2$-ULP accuracy of elementary math kernels when enclosing $delta_V, delta_W$. Replacing vectorized kernels with validated multi-precision interval arithmetic (MPFI or Arb) removes this assumption.

= AI Assistance Disclosure

Portions of the software implementation, experimental harness, and manuscript drafting were developed with assistance from Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs were checked by reading, and all verification tests and reported experimental results were checked against numerical quadrature, closed-form analytical moments, and exact rational dual certificates.

= Appendix A: Proofs

*Proof of Theorem 1.* _(1) Soundness._ For fixed $x_(-i) in [-1, 1]^(d-1)$, the product rule gives $cal(T)_i(x^beta) exp(V(x)) = partial_i ((1 - x_i^2) x^beta exp(V(x)))$. Integrating over $x_i in [-1, 1]$ vanishes at $x_i = plus.minus 1$; integrating over $x_(-i)$ and dividing by $Z$ gives $EE_p[cal(T)_i(x^beta)] = 0$.

_(2) Uniqueness._ Fix $i$ and set $q_k(x) = x_i^(2k+1)$ for $k in NN_0$. By hypothesis,
$ 0 = integral_K ((2k + 1) x_i^(2k) (1 - x_i^2) - 2 x_i^(2k+2) + (1 - x_i^2) x_i^(2k+1) partial_i V(x)) dif mu(x). $
On $[-1, 1]$, $0 <= (2k + 1) x_i^(2k)(1 - x_i^2) <= 2$ (peaking at $x_i^2 = k \/ (k + 1)$) and converges pointwise to $0$, as does the uniformly bounded term $(1 - x_i^2) x_i^(2k+1) partial_i V(x)$. Dominated convergence as $k -> infinity$ gives $0 = -2 mu({x in K : |x_i| = 1})$, hence $mu(partial K) = 0$. Next, define the finite positive Borel measure $nu := exp(-V) mu$ on $U = (-1, 1)^d$. For any $q in RR[x]$, setting $phi = (1 - x_i^2) q exp(V)$ gives $integral_U partial_i phi dif nu = integral_K cal(T)_i(q) dif mu = 0$. For any $psi in C_c^infinity(U)$, $eta := psi exp(-V) \/ (1 - x_i^2) in C_c^infinity(U)$ vanishes at $x_i = -1$. Approximating $partial_i eta$ uniformly on $K$ by polynomials $p_n$ via Weierstrass and setting $q_n(x) := integral_(-1)^(x_i) p_n(x_1, dots, t, dots, x_d) dif t$ yields $q_n -> eta$ and $partial_i q_n -> partial_i eta$ uniformly on $K$, giving $integral_U partial_i psi dif nu = 0$ for all $psi in C_c^infinity(U)$ and all $i$. Thus $nabla nu = 0$ distributionally on connected $U$, so $nu = c dif x$; $mu(partial K) = 0$ and $mu(K) = 1$ force $c = Z^(-1)$ and $mu = p(x) dif x$. #h(1fr) $square$

*Proof of Theorem 2.* _(1)_ The true moment vector $m^*$ satisfies $m_0^* = 1$, $A_r m^* = 0$ (Theorem 1), and $q^top M_r(m^*) q = integral_K q^2 p dif x >= 0$ (likewise for each localizing matrix), so $underline(rho)_r(f) <= EE_p[f] <= overline(rho)_r(f)$. Truncating order-$(r + 1)$ feasible vectors to degree $<= 2r$ gives monotonicity.

_(2)_ Since $p > 0$ on $(-1, 1)^d$ and nonzero polynomials vanish on measure zero, $q^top M_r(m^*) q > 0$ and $q^top M_(r-1)((1 - x_i^2) m^*) q > 0$ for all $q != 0$. Thus $m^*$ is strictly feasible in ${m : m_0 = 1, A_r m = 0}$, giving Slater's condition @boyd2004convex. Compactness of the primal feasible set (part 3) ensures a finite primal optimum and attained dual optimum with zero duality gap.

_(3)_ Diagonal entries of $M_(r-1)((1 - x_i^2) m^((r))) succ.eq 0$ imply $m_(2 alpha)^((r)) <= m_0^((r)) = 1$, and Cauchy-Schwarz on $M_r(m^((r))) succ.eq 0$ gives $|m_alpha^((r))| <= 1$. Zero-padding optimal $m^((r))$ into $[-1, 1]^(NN_0^d)$ and applying Tychonoff's theorem gives a coordinatewise subsequential limit $m^((infinity))$ satisfying $m_0^((infinity)) = 1$, all PSD constraints, and $A_r m^((infinity)) = 0$ for all $r >= r_0$. Because $sum_(i=1)^d (1 - x_i^2) = d - norm(x)_2^2$ satisfies Putinar's Archimedean condition @putinar1993positive, $m^((infinity))$ is represented by a unique Borel probability measure $mu$ on $K$, which equals $p(x) dif x$ by Theorem 1. Monotonicity from part 1 extends convergence to the full sequences. #h(1fr) $square$

*Proof of Theorem 3.* Since $Q_ell = B_ell B_ell^top succ.eq 0$ and $1 - x_i^2 >= 0$ on $K$, the SOS terms in @eq:residual are pointwise nonnegative on $K$, so $f(x) >= gamma + sum_k lambda_k cal(T)_k(x) + r(x)$. Taking expectations under $p$ annihilates $sum_k lambda_k cal(T)_k(x)$ by Theorem 1, and $|x^alpha| <= 1$ on $K$ gives $|EE_p[r(X)]| <= sum_alpha |r_alpha| = norm(r)_1$. #h(1fr) $square$

*Proof of Theorem 4.* _(1)_ With no cross-component edges, $V(x) = sum_m V_m(x_(C_m))$ and $p$ factors across components. Restricting any dense feasible $m$ to $C_j$ yields feasible $m^((j))$, lower-bounding the dense optimum by the sum of component optima. Conversely, lifting feasible component vectors via $m_alpha := product_j m^((j))_(alpha | C_j)$ yields $m_0 = 1$, $M_r(m)$ as a principal submatrix of $times.o.big_j M_r(m^((j))) succ.eq 0$, each localizing matrix as a principal submatrix of a PSD Kronecker product, and factored Stein equations that vanish, proving equality of finite-order optima.

_(2)_ Every clique block $M_r(m; I_k)$ is a principal submatrix of $M_r(m)$, and retained Stein equations are a subset of Theorem 1's identities. Hence the true restricted moments are feasible, and the dual sparse SOS polynomial is nonnegative on $K$, so Theorem 3 applies on $cal(A)_"sparse"$ (without claiming sparse uniqueness or asymptotic convergence on connected graphs). #h(1fr) $square$

*Proof of Theorem 5.* For $delta_V > 0$, let $a := exp(delta_V) > 1$, $h(x) := exp(V(x) - hat(V)(x)) in [a^(-1), a]$, and $m := EE_(hat(p))[h]$. By total-variation duality, $|EE_p[f] - EE_(hat(p))[f]| <= op("osc")(f) EE_(hat(p))[|h - m|] \/ (2 m)$. Convexity of $t |-> |t - m|$ on $[a^(-1), a]$ bounds the numerator by the two-endpoint distribution with mean $m$ placing mass $q = (m - a^(-1)) \/ (a - a^(-1))$ at $a$ and $1 - q$ at $a^(-1)$, giving
$ (EE_(hat(p))[|h - m|]) / (2 m) <= (q (1 - q) (a^2 - 1)) / (q (a^2 - 1) + 1) = 1 / (a^2 - 1) (a^2 + 1 - t - a^2 / t), $
where $t := q(a^2 - 1) + 1 in [1, a^2]$. By AM-GM, $t + a^2 \/ t >= 2a$ (attained at $t = a$, $q = (a + 1)^(-1)$), yielding $(a - 1) \/ (a + 1) = tanh(delta_V \/ 2) <= delta_V \/ 2$. Equality holds on a two-set partition of $hat(p)$-mass $(a + 1)^(-1)$ where $(V - hat(V), f) = (+delta_V, f_max)$ and $(-delta_V, f_min)$ on its complement. #h(1fr) $square$

*Proof of Proposition 1.* Differentiating $log Z(beta)$ gives $(dif \/ dif beta) log Z(beta) = mu(beta)$ and $mu'(beta) = op("Var")_(p_beta)(ell(X)) >= 0$, so $mu$ is non-decreasing on $[0, 1]$. Hence $tilde(underline(v))_j <= mu(beta_j) <= mu(beta) <= mu(beta_(j+1)) <= tilde(overline(v))_(j+1)$ on $[beta_j, beta_(j+1)]$; integrating and summing yields @eq:ti-logz. For non-polynomial $V$, integrating $e^(-delta_V) e^(hat(V)) <= e^V <= e^(+delta_V) e^(hat(V))$ gives $|log Z - log hat(Z)| <= delta_V$, yielding @eq:ti-transfer without per-$beta$ transfer inflation. #h(1fr) $square$

*Proof of Proposition 2.* _(1)_ Since $partial_i ((1 - x_i^2)^(alpha_i + 1) x^beta exp(W)) = (1 - x_i^2)^(alpha_i) cal(T)_i^((alpha))(x^beta) exp(W)$ and $(1 - x_i^2)^(alpha_i + 1) = 0$ at $x_i = plus.minus 1$ for $alpha_i > -1$, integration by parts eliminates boundary terms. Uniqueness follows as in Theorem 1: testing $x_i^(2k+1)$ excludes face mass via $-2(1 + alpha_i) != 0$ for $alpha_i > -1$, and setting $dif nu := exp(-W) w^(-1) dif mu$ with $w(x) := product_j (1 - x_j^2)^(alpha_j)$ and $eta := psi exp(-W) \/ (w (1 - x_i^2)) in C_c^infinity(U)$ gives $nabla nu = 0$ on $U$. The Jacobi factor $w(x)$ cancels in $dif p \/ dif hat(p) prop exp(W - hat(W))$, preserving Theorems 2 through 5. _(2)_ Substituting $u_i^k = s^k x_i^k (1 - x_i^2)^(-k)$ and factoring $(1 - x_i^2)^(alpha_i) = (1 - x_i^2)^(alpha_i - k) (1 - x_i^2)^k$ in the denominator integral yields @eq:raw-ratio. #h(1fr) $square$

= Appendix B: Implementation and Verification Details

*Exact Dual Verification Refinements.* Three algebraic optimizations accelerate Theorem 3 certification without weakening rigor:
1. *Surjective Stein inversion ($Q = 0$):* When $A_(1..) g = f_(1..)$ is directly solvable (e.g., top-down triangular back-substitution for affine/Gaussian Stein operators), setting $Q_ell = 0$ bypasses the SDP and yields zero-width certificates in $O(deg(f)^2)$ time (on 1D $cal(N)(0.7, 1.2^2)$ moments $EE[X], EE[X^2], EE[X^4]$, dyadic residuals $7.3 times 10^(-17)$ to $1.5 times 10^(-15)$ in $0.05$ to $0.07$ ms).
2. *Lower-triangular Cholesky Gram factor $L_ell$:* Extracting $L_ell$ via zero-pivot Cholesky-Banachiewicz on each PSD-projected dual block ($L_(i j) = 0$ for $j > i$, $L_(i i) >= 0$) halves stored factor entries ($1.83 times$ to $1.92 times$ measured reduction on 1D $r = 10$ and 2D $r = 6$) and cuts exact dyadic multiply-adds in $L_ell L_ell^top$ from $m^2(m + 1) \/ 2$ to $m(m + 1)(m + 2) \/ 6$ ($2.52 times$ to $2.77 times$ measured, asymptotically $3 times$).
3. *Post-factorization multiplier re-solve:* After forming $s(x)$ from $L_ell L_ell^top$, re-solving $A_(1..)^top lambda approx (f - s)_(1..)$ and resetting $gamma = (f - s - sum_k lambda_k cal(T)_k)_0$ absorbs Gram-clipping error into the Stein nullspace, reducing $norm(r)_1$ by $29%$ to $38%$ across all four Experiment 1 targets.

*Chebyshev Interval Arithmetic and Rational TI Assembly.* To avoid monomial wrapping at high surrogate degrees, we convert $hat(V)$ and its partial derivatives to the Chebyshev basis in rational arithmetic before outward-rounding coefficients, then evaluate $T_m(B)$ via $cos(m arccos(B))$ with outward-rounded range reduction on $B subset.eq [-1, 1]$. Elementary kernels ($exp, log, sin, arccos$) are widened by $2$ IEEE-754 binary64 ULPs outward (assuming platform/NumPy SIMD kernels stay within $2$ ULPs on bounded arguments). For Theorem 5, $op("osc")(f) tanh(delta_V \/ 2)$ is upper-bounded in pure rational arithmetic via Taylor polynomial with Lagrange remainder and upward-rounded dyadic squaring. For Proposition 1 with $V_0 equiv 0$, $log Z(0) = d log 2$ is enclosed via a pure-rational series for $log 2 = 2 op("atanh")(1 \/ 3)$, $mu(0)$ is computed rationally under $op("Unif")([-1, 1]^d)$, and tempered potentials and Riemann sums are assembled rationally before outward binary64 rounding.
