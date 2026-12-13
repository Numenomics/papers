#import "../../shared/typst/paper.typ": *
#import "../../shared/typst/protocol.typ": *

#show: paper.with(
  title: "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    We bound posterior expectations on $[-1,1]^d$ without sampling or evaluating the normalizing constant $Z$. Integration by parts gives linear constraints on moments. A semidefinite solver proposes a sum-of-squares certificate, and a rational check bounds the effect of its residual. We also bound $log Z$ by thermodynamic integration and treat Student-$t$ laws that admit product Jacobi weights after compactification. Of 113 benchmark rows, 80 use rational verification for the represented polynomial inputs and 33 assume a 2-ULP error bound for elementary functions. All contain their numerical references. On a $3 times 3$ grid ($d = 9$), sparse Stein-SOS enclosed the center mean to width 0.228 in 1.47 s. Adaptive Taylor quadrature returned $[-1,1]$ there and narrower intervals than Stein-SOS for $d <= 2$.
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
from an unnormalized log-density $V : K -> RR$ can be difficult when several modes contribute to the integral. A chain may explore one mode thoroughly and still give a poor estimate of the mean.

In our deep double well, four NUTS chains @hoffman2014no stayed in the positive mode even though $hat(R) = 1.000$. The Monte Carlo interval missed the reference mean by nearly half a unit. Variational estimates @blei2017variational and sample-based Stein diagnostics @gorham2015measuring @liu2016kernelized @oates2017control @anastasiou2023stein also provide no deterministic interval for this mean. Validated quadrature @makino2003taylor @moore2009introduction @tucker2011validated can give such intervals on compact boxes. Subdividing each axis at resolution $h$ takes $O(h^(-d))$ boxes.

We use Stein identities @stein1972bound @ley2017stein as linear constraints in a Lasserre moment relaxation @lasserre2001global @lasserre2002bounds @parrilo2003semidefinite @henrion2020moment. The integration by parts is closely related to Stokes constraints in volume computation @tacchi2022stokes. The Schwinger-Dyson bootstrap also combines integration by parts with moment positivity @lin2020bootstraps @kazakov2022analytic. Stationary moment bounds for diffusions and chemical master equations use generator identities @kuntz2016bounding @fantuzzi2016bounds @ghusinga2017exact @dowdy2018bounds @kuntz2021stationary.

On the cube, the full family of Stein identities rules out mass on the boundary and determines the posterior uniquely. This gives convergence of the dense hierarchy. At a fixed order we can check the solver's dual candidate directly @jansson2008rigorous @roux2018validating, even when the interval remains wide. We use clique restrictions @lasserre2006convergent @waki2006sums @magron2023sparse for sparse models and the classical total-variation bound @atar1997exponential for polynomial approximations. The same checks apply at each temperature in a calculation of $log Z$ and after a change of variables for certain heavy-tailed laws.

= Methodology and Theoretical Guarantees

Let $K = [-1, 1]^d$, let $NN_0^d$ denote multi-indices with $|alpha| = sum_(i=1)^d alpha_i$, and let $bold(v)_r (x) in RR^(s(r))$ be the monomial basis of degree at most $r$, where $s(r) = binom(d + r, r)$. For a truncated moment vector $m = (m_alpha)_(|alpha| <= 2r) in RR^(s(2r))$, the *moment matrix* $M_r (m) in SS^(s(r))$ has entries $(M_r (m))_(alpha, beta) = m_(alpha + beta)$, and for $g_i (x) = 1 - x_i^2$, the *localizing matrix* $M_(r-1) (g_i m) in SS^(s(r-1))$ has entries $(M_(r-1) (g_i m))_(alpha, beta) = m_(alpha + beta) - m_(alpha + beta + 2 e_i)$.

== Boundary-Vanishing Stein Moment Identities

For a polynomial log-density $V in RR[x]$ of degree $d_V$ defining $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$, define for each coordinate $i in {1, dots, d}$ and $beta in NN_0^d$ the boundary-vanishing test polynomial $u_(i, beta)(x) = (1 - x_i^2) x^beta$ and its first-order Stein image
$ cal(T)_i (x^beta) := partial_i ((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta partial_i V(x) in RR[x], $ <eq:stein>
which has degree at most $|beta| + d_V + 1$.

#theorem(title: "Stein Moment Identities")[
  Let $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$ with $V in RR[x]$.
  1. $EE_p[cal(T)_i (x^beta)] = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$.
  2. Conversely, if $mu$ is any Borel probability measure supported on $K$ satisfying $integral_K cal(T)_i (x^beta) dif mu(x) = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$, then $mu = p(x) dif x$.
]

== Primal Moment and Dual SOS Hierarchy

We use superscripts $-$ and $+$ for lower and upper endpoints. For $f(x) = sum_(|alpha| <= 2r) c_alpha x^alpha$ and relaxation order $r >= r_0 := max(ceil(deg(f) \/ 2), ceil((d_V + 1) \/ 2))$, collect all Stein identities $cal(T)_i (x^beta)$ with $|beta| <= 2r - 2 - deg(partial_i V)$ (taking $deg(0) := 0$) into $A_r m = 0$. The primal order-$r$ Stein-Lasserre SDP for the lower bound is
$ rho^-_r (f) = inf_(m in RR^(s(2r))) { c^top m : m_0 = 1, A_r m = 0, M_r (m) succ.eq 0, M_(r-1) ((1 - x_i^2) m) succ.eq 0 space forall i = 1, dots, d }, $ <eq:primal>
with upper bound $rho^+_r (f) = -rho^-_r (-f)$. Its Lagrangian dual maximizes $gamma in RR$ over $lambda in RR^(K_r)$ and PSD Gram matrices $Q_0 in SS_+^(s(r))$, $Q_1, dots, Q_d in SS_+^(s(r-1))$ subject to
$ f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k (x) = bold(v)_r (x)^top Q_0 bold(v)_r (x) + sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1) (x)^top Q_i bold(v)_(r-1) (x). $ <eq:dual>

#theorem(title: "Hierarchy Convergence and Duality")[
  For every $f in RR[x]$ and every relaxation order $r >= r_0$:
  1. $rho^-_r (f) <= rho^-_(r+1) (f) <= EE_p[f(X)] <= rho^+_(r+1) (f) <= rho^+_r (f)$.
  2. Slater's condition holds strictly for @eq:primal at every $r >= r_0$, the feasible set is compact, the primal value is finite, and the dual optimum is attained with zero duality gap.
  3. $lim_(r -> infinity) rho^-_r (f) = lim_(r -> infinity) rho^+_r (f) = EE_p[f(X)]$.
]

== A Posteriori Verified Dual SOS Certificates

Floating-point conic solvers @goulart2024clarabel terminate with nonzero residuals, so primal optima can slightly overshoot $EE_p[f(X)]$. Following verified-SDP certification @jansson2008rigorous @roux2018validating, we certify every bound directly from dual variables.

#theorem(title: "Verified Dual SOS Certificate")[
  Let $(gamma, lambda, {B_ell}_(ell=0)^d)$ be any candidate dual tuple and real factor matrices from an arbitrary numerical solver, and set $Q_ell := B_ell B_ell^top$ in exact arithmetic (so $Q_ell succ.eq 0$ identically). Define the monomial-basis residual
  $ r(x) := f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k (x) - bold(v)_r (x)^top Q_0 bold(v)_r (x) - sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1) (x)^top Q_i bold(v)_(r-1) (x) = sum_(|alpha| <= 2r) r_alpha x^alpha. $ <eq:residual>
  Then, independently of solver convergence or primal feasibility,
  $ gamma - norm(r)_1 <= EE_p[f(X)], quad norm(r)_1 := sum_(|alpha| <= 2r) |r_alpha|. $ <eq:cert>
]

In execution, our verifier extracts PSD factors $B_ell$, converts binary64 coefficients of $V, f, gamma, lambda, B_ell$ to exact dyadic rationals, reconstructs every $cal(T)_k (x)$ without pruning, evaluates $Q_ell = B_ell B_ell^top$, $r(x)$, $norm(r)_1$, and $gamma - norm(r)_1$ in exact dyadic arithmetic, and rounds final endpoints outward to binary64. Appendix B compares factor storage and residuals for alternative candidate constructions.

== Correlative Sparsity and Chordal Clique Decomposition

Dense Lasserre SDPs scale as $s(r) = binom(d + r, r)$, becoming expensive beyond $d approx 4$. Let $G_V = ([d], E_V)$ be the *correlative sparsity graph* of $V(x)$, with edge $(i, j)$ whenever $x_i$ and $x_j$ co-occur in a monomial of $V$.

#theorem(title: "Correlative Sparsity Decomposition")[
  Let $G_V$ be the correlative sparsity graph of $V(x)$ on $K = [-1, 1]^d$.
  1. If $G_V$ decomposes into connected components $C_1, dots, C_M$, then $p(x) = product_(m=1)^M p_m (x_(C_m))$ factors. For any additive $f(x) = sum_(m=1)^M f_m (x_(C_m))$, solving $M$ independent order-$r$ Stein-Lasserre SDPs of block sizes $binom(|C_m| + r, r)$ yields the exact same finite-order optimum as the global dense order-$r$ SDP.
  2. If $G_V$ is connected and covered by variable subsets (e.g., maximal cliques of a chordal extension @lasserre2006convergent @waki2006sums) $I_1, dots, I_p$, restrict moments to $cal(A)_"sparse" = union_(k=1)^p {alpha : op("supp")(alpha) subset.eq I_k, |alpha| <= 2r}$, impose clique PSD blocks $M_r (m; I_k) succ.eq 0$ and $M_(r-1) ((1 - x_i^2) m; I_k) succ.eq 0$ ($i in I_k$), and enforce all Stein identities $cal(T)_i (x^beta)$ whose monomials lie in $cal(A)_"sparse"$. Then for any objective $f$ supported in $cal(A)_"sparse"$, every finite-$r$ primal and dual SOS bound (Theorem 3) remains valid, reducing maximal PSD block size from $binom(d + r, r)$ to $max_k binom(|I_k| + r, r)$.
]

On a chain $I_k = {k, k + 1}$, any degree-eligible univariate test polynomial $x_i^(beta_i)$ produces a Stein image $cal(T)_i (x_i^(beta_i))$ supported in $cal(A)_"sparse"$, coupling neighboring cliques without increasing clique size. In the sparse implementation we enumerate tests on cliques containing $i$ and retain only images with representable moments. Connected graphs carry no sparse convergence claim here.

== Certified Non-Polynomial Transfer and Thermodynamic Integration

For smooth non-polynomial log-densities, we fit a polynomial surrogate $hat(V) in RR[x]$ on $K$ and enclose $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$ using outward-rounded Chebyshev-basis interval arithmetic in first-order mean-value form (Appendix B, conditional on a $2$-ULP math-library accuracy bound for elementary kernels, removable via MPFI or Arb).

#theorem(title: "Total-Variation Expectation Transfer")[
  Let $V : K -> RR$ be measurable and bounded, let $hat(V) in RR[x]$ satisfy $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, and let $hat(p)(x) prop exp(hat(V)(x))$ on $K$. For any bounded observable $f : K -> [f_min, f_max]$ with oscillation $op("osc")(f) := f_max - f_min$,
  $ |EE_p[f(X)] - EE_(hat(p))[f(X)]| <= op("osc")(f) tanh(delta_V / 2) <= delta_V / 2 op("osc")(f). $ <eq:transfer>
  This classical Birkhoff-Hilbert transfer bound @atar1997exponential is sharp and attained by a two-level measurable partition of $K$.
]

Coupling Theorem 3 with thermodynamic integration turns $Z$-free moment enclosures into certified bounds for $log Z$.

#proposition(title: "Certified log Z via Thermodynamic Integration")[
  Consider $p_beta (x) = Z(beta)^(-1) exp(V_0 (x) + beta ell(x))$ on $K = [-1, 1]^d$ for $beta in [0, 1]$, with known $log Z(0)$ and polynomial $V_0, ell in RR[x]$. Let $0 = beta_0 < beta_1 < dots < beta_M = 1$ be any grid, let $[v^-_j, v^+_j]$ be Theorem 3 verified dual SOS enclosures for $mu(beta_j) := EE_(p_(beta_j))[ell(X)]$, and define the monotone envelopes $tilde(v^-)_j := max_(0 <= i <= j) v^-_i$ and $tilde(v^+)_j := min_(j <= i <= M) v^+_i$. Then, unconditionally for polynomial $V_0, ell$,
  $ log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(v^-)_j <= log Z(1) <= log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(v^+)_(j+1). $ <eq:ti-logz>
  Moreover, if $V$ is non-polynomial and $hat(V) = V_0 + ell in RR[x]$ satisfies $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, then (conditional on the $delta_V$ bound)
  $ (log hat(Z))^- - delta_V <= log Z <= (log hat(Z))^+ + delta_V. $ <eq:ti-transfer>
]

Write $h = max_j (beta_(j+1) - beta_j)$. With exact node values the Riemann gap is at most $h (mu(1) - mu(0))$. This gives $O(1 \/ M)$ when $h = O(1 \/ M)$, as on a uniform grid. At fixed SDP order, node uncertainty can persist even as $h$ tends to zero. Surrogate transfer adds $2 delta_V$ to the width. We form the tempered potentials and Riemann sums rationally and enclose the base normalizer before rounding outward (Appendix B).

== Rational Compactification on Unbounded Domains

To certify unbounded posteriors $pi(u) prop exp(U(u))$ on $RR^d$ without truncation, apply the coordinatewise bijection
$ u_i = psi(x_i) := (s x_i) / (1 - x_i^2), quad (dif u_i) / (dif x_i) = s (1 + x_i^2) / (1 - x_i^2)^2, quad x in (-1, 1)^d, $ <eq:ratmap>
with scale $s > 0$. Whenever the pull-back density admits the *product Jacobi form*
$ p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x)), quad alpha_i > -1, $ <eq:weighted-dens>
with smooth bounded $W$ on $[-1, 1]^d$, the Jacobi weights absorb the boundary singularities. For univariate Student-$t_nu$ mixtures with common $nu$, the Jacobian leaves $alpha = nu - 1$. For products, any coupling must also extend smoothly to the closed cube after substitution. The isotropic multivariate $t_nu$ generally lacks this product form. Gaussian tails leave an unbounded negative remainder under this map.

#proposition(title: "Boundary-Weighted Stein Operator and Unbounded Moments")[
  Let $p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x))$ on $K = [-1, 1]^d$ with $alpha_i > -1$ and $W in RR[x]$ (smooth non-polynomial $W$ enters via Theorem 5 with surrogate $hat(W)$ and error $delta_W$). Define
  $ cal(T)_i^((alpha)) (x^beta) := beta_i x^(beta - e_i) - (beta_i + 2 + 2 alpha_i) x^(beta + e_i) + (1 - x_i^2) x^beta partial_i W(x) in RR[x]. $ <eq:weighted-stein>
  1. $EE_p[cal(T)_i^((alpha)) (x^beta)] = 0$ for all $i, beta$, and Theorems 1 through 5 apply with the weighted operator and the same Jacobi weights for both laws in Theorem 5.
  2. Under @eq:ratmap and @eq:weighted-dens, whenever $alpha_i - k > -1$ for $k in {1, 2}$,
  $ EE_pi[U_i^k] = (EE_(tilde(p))[(s X_i)^k]) / (EE_(tilde(p))[(1 - X_i^2)^k]), $ <eq:raw-ratio>
  where $tilde(p)$ shares $W(x)$ with shifted weight $tilde(alpha)_i = alpha_i - k > -1$.
]

Bounding the numerator and denominator separately can produce a wide ratio interval. In our examples the raw mean interval can be $4$ to $5$ times as wide as the interval for the compact coordinate. We use two changes to study conditioning and the effect of division.
- *Chebyshev moment/SOS basis:* Representing $m_k = EE_p[T_k (X)]$ keeps multiplication $T_i T_j = 1 / 2 (T_(i+j) + T_(|i-j|))$ and Stein differentiation $(1 - x^2) T_k'(x) = (k \/ 2)(T_(k-1) - T_(k+1))$ exact dyadic, and Theorem 3 holds verbatim with $norm(r)_(1, "Cheb") := sum_k |r_k|$.
- *Charnes-Cooper fractional Stein-SOS SDP:* Homogenizing @eq:primal by $t = 1 \/ EE_(tilde(p))[(1 - X_i^2)^k] > 0$ replaces $m_0 = 1$ with $chevron.l (1 - x_i^2)^k, tilde(m) chevron.r = 1$ while preserving $A_r tilde(m) = 0$ and PSD cones. Its dual solves $(s x_i)^k - gamma (1 - x_i^2)^k - sum_ell lambda_ell cal(T)_ell^((tilde(alpha))) (x) in "SOS"$. Applying Theorem 5 once to $g_gamma (x) := (s x_i)^k - gamma (1 - x_i^2)^k$ and dividing by a certified positive lower bound $0 < D^-_(tilde(p)) <= EE_(tilde(p))[(1 - X_i^2)^k]$ yields
$ EE_pi[U_i^k] >= gamma - (norm(r)_1 + op("osc")(g_gamma) tanh(delta_W \/ 2)) / D^-_(tilde(p)), $ <eq:charnes-cooper>
with the upper bound obtained symmetrically from $-(s x_i)^k$.

= Experimental Evaluation

We used Clarabel @goulart2024clarabel with absolute gap, relative gap and feasibility tolerances of $10^(-10)$ and a 400-iteration limit. Each polynomial coefficient denotes the binary64 value passed to the verifier, so a printed coefficient such as $1.2$ denotes its nearest binary64 representation. The Experiment 1 archive contains both sets of multipliers and Gram factors for each row. The main CSVs omit solver termination codes. A small dual residual alone cannot establish that the solver met its stopping criteria.

Numerical references use 1D adaptive quadrature (tolerance $10^(-13)$), 2D 80-node tensor Gauss-Legendre quadrature, 64-node transfer-matrix integration for $d in {6, 8, 10}$ chains, 16/24-node tensor-network contraction for the $3 times 3$ grid, and closed-form Student-$t$ moments. Displayed certificate intervals are outward-rounded in decimal from computed binary64 endpoints.

The six main runs record 113 deterministic rows. The 80 polynomial rows use rational verification. The 33 conditional rows comprise 18 in Experiment 3, 2 in Experiment 5 and 13 in Experiment 6. Removing 4 repeat solves in Experiment 2, 2 duplicate $d = 2$ rows and 2 baseline rows with no Stein constraints at $r = 2$ leaves 105 rows. Every recorded interval contains its reference. The benchmark checks this before writing results, so agreement is a regression check. Supplementary basin, grid, basis and factorization comparisons are outside these counts.

== Experiment 1: Hierarchy Convergence and Dual Certification

For the double wells, $Delta V_"sym"$ denotes the peak height above the origin after omitting the linear tilt. We also give the two drops to the intervening minimum of the tilted log-density. We test dense Stein-Lasserre relaxations across $r in {2, 3, 4, 5, 6, 8, 10}$ (1D skewed quartic, $r = 2 < r_0 = 3$ as baseline), $r in {3, 4, 5, 6, 8, 10}$ (1D bimodal targets), and $r in {3, 4, 5, 6}$ (2D) on four polynomial log-densities on $[-1, 1]^d$:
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
  caption: [Representative Experiment 1 certified bounds (outward-rounded to 5 decimals, selected $norm(r)_1 <= 5.0 times 10^(-8)$, full 50-row range $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$). Every $Q_ell = B_ell B_ell^top succ.eq 0$ in exact arithmetic and every enclosure contains the reference.],
) <tab:conv>

In @fig:conv and @tab:conv, the barrier height affects the two moments differently. On the unimodal skewed quartic, $EE[x]$ width contracts from $4.18 times 10^(-1)$ ($r = 3$) to $3.10 times 10^(-5)$ ($r = 10$, $[0.11346, 0.11350]$ around $0.11348$) in $0.030$ s. On the moderate double-well ($Delta V_"sym" = 1.76$), width drops from $1.01$ ($r = 4$) to $6.62 times 10^(-3)$ ($r = 10$) in $0.049$ s.

On the deep double-well ($Delta V_"sym" = 10.9$, untilted saddle-to-mode ratio $exp(-10.9) approx 1.8 times 10^(-5)$), low-degree polynomials cannot separate mode weights, leaving $EE[x] in [-0.7241, +0.7313]$ while certifying $EE[x^2]$ to width $1.09 times 10^(-2)$ ($[0.53084, 0.54173]$). Four deep-well residuals exceed $10^(-7)$, for the mean at orders 5, 8 and 10 and the second moment at order 8.

On the 2D coupled quartic, $r = 6$ certifies $EE[x_1]$ to width $0.111$ and $EE[x_1^2]$ to $0.021$ in $1.5$ to $1.8$ s.

== Experiment 2: Multimodal Trapping and Basin Partitioning

We compare Stein-SOS against 4-chain BlackJAX NUTS (800 warmup, 1500 draws, local vs. diffuse initialization on $x = tanh(u)$, split-ESS 95% MC intervals) and #smc-protocol(particles: 512, ess: "0.75", kernel: "5 HMC moves of 5 leapfrog steps each at 0.15", init: "8 replicates", extra: [$z = 1.96$, $t_7 = 2.365$ widens intervals by $20.7%$ without changing the 2D miss]) on the two 1D bimodal targets and a 2D deep bimodal target $V(x_1, x_2) = -24(x_1^2 - 0.55)^2 - 24(x_2^2 - 0.55)^2 + 0.7 x_1 - 0.5 x_2 + 4.0 x_1 x_2$ (dominant modes $16.65$ and $16.96$ nats above $(0, 0)$). BlackJAX wall times ($12.5$ to $62.8$ s) include XLA compilation. We compare these particular runs without inferring relative speeds or equating nominal 95% Monte Carlo intervals with containment guarantees.

#figure(
  include "../results/tables/tab2_mcmc_comparison.typ",
  caption: [Multimodal comparison on $EE[x_1]$ (outward-rounded to 4 decimals). Diffuse NUTS traps on 1D deep bimodal ($hat(R) = 1.000$) and fixed-step SMC misses on 2D deep bimodal. Unpartitioned Stein-SOS encloses all three targets.],
) <tab:mcmc>

In @tab:mcmc, NUTS mixes on the moderate barrier ($hat(R) = 1.002$, width $0.084$ to $0.087$), while Stein-SOS ($r = 10$) certifies width $0.0066$ in $0.050$ s.

On the 1D deep barrier (reference $+0.2570$), diffuse NUTS traps all four chains in the positive mode ($[+0.7270, +0.7343]$, $hat(R) = 1.000$, error $0.4736$), local NUTS fails to mix ($hat(R) = 9.414$), Adaptive SMC encloses the reference to width $0.068$ ($[0.2067, 0.2750]$), and unpartitioned Stein-SOS returns $[-0.7241, +0.7313]$ (width $1.455$).

On the 2D deep barrier (reference $+0.1257$), NUTS fails to mix ($hat(R) > 7.2$) and fixed-step SMC misses ($[+0.1386, +0.1776]$), while unpartitioned Stein-SOS encloses $[-0.7574, +0.7699]$ in $0.72$ s.

*Basin partitioning.* We split $[-1,1]$ at zero and map each half back to the cube with $x = 1 / 2 (y plus.minus 1)$. The two conditional means $mu_plus.minus$ have widths of about $2.4 times 10^(-5)$ at $r = 10$. The remaining uncertainty comes mainly from the mixture weight. We bound each $log tilde(Z)_plus.minus$ at $r = 8$ and combine the results by rational interval arithmetic using
$ EE_p[f] = (1 - w_+) mu_- + w_+ mu_+, quad w_+ = sigma(log tilde(Z)_+ - log tilde(Z)_-). $

Without symmetry assumptions ($V_0 equiv 0$), general basin TI ($M = 100$) cuts $EE[x]$ width $47.0 times$ to $0.0310$ ($[+0.2414, +0.2724]$) and tightens $log Z$ $12.3 times$ to $0.0488$ in $2.55$ s. With the reflection-symmetric reference $V_0 = V_"even"$, the two base log normalizers cancel. Relative basin TI ($M = 20$) cuts width $11{,}108 times$ to $1.31 times 10^(-4)$ ($[+0.25697, +0.25711]$, $w_+ in [0.67422, 0.67430]$) in $0.52$ s.

#figure(
  include "../results/tables/tab7_basin_partition.typ",
  caption: [Basin-partitioned Stein-SOS on 1D deep bimodal ($Delta V_"sym" = 10.9$, reference $EE[x] = +0.25702$, $log Z = +10.05435$, exact rational arithmetic, $norm(r)_1 <= 5.11 times 10^(-8)$). The unpartitioned time covers the mean alone (Experiment 1). Its separate $log Z$ run took 3.86 s.],
) <tab:basin>

== Experiment 3: Certified Non-Polynomial Transfer

We evaluate Theorem 5 on two 2D smooth non-polynomial targets on $[-1, 1]^2$: (1) *2D Bayesian Logistic Regression* with $n = 8$ binary observations, $V(x) = -1 / 2 (x_1^2 + x_2^2) - sum_(j=1)^8 log(1 + exp(-y_j w_j^top x))$, and (2) *2D Student-$t$ + Trigonometric*, $V(x) = -2.0 log(1 + 1.5(x_1 - 0.25)^2 + 1.5(x_2 + 0.2)^2) + 0.8 cos(1.5 x_1) - 0.6 x_1 x_2$. For the logistic model, the design matrix and labels are
$ W = mat(1.2, -0.8, 0.9, -1.3, 0.4, -0.6, 1.5, -0.3; 0.5, 1.1, -0.7, -0.4, 1.4, -1.2, -0.2, 0.9)^top, $
$ y = (1, 1, -1, -1, 1, -1, 1, 1)^top, quad w_j^top = W_(j, dot). $
Surrogates $hat(V)$ of degrees $d_(hat(V)) in {2, 4, 6}$ are fit on Chebyshev-Lobatto nodes and $delta_V$ is enclosed over $64 times 64$ boxes ($55$ to $203$ ms across all 18 conditional rows).

#figure(
  include "../results/tables/tab3_nonpoly_transfer.typ",
  caption: [Interval-certified non-polynomial transfer for $EE[x_1]$ (all 18 target-degree-observable rows contain the reference, conditional on the 2-ULP math-library bound, outward-rounded to 4 decimals).],
) <tab:nonpoly>

In @tab:nonpoly, total certified width on 2D logistic regression drops from $0.100$ ($d_(hat(V)) = 2$) to $0.0133$ ($d_(hat(V)) = 4$, $delta_V = 5.16 times 10^(-3)$, $0.48$ s) and $9.50 times 10^(-3)$ ($d_(hat(V)) = 6$, $delta_V = 3.34 times 10^(-3)$, $[0.3108, 0.3204]$ around $0.3159$, $3.74$ s). On the steeper Student-$t$ trigonometric target, $delta_V$ falls from $0.704$ to $0.0564$, cutting total width from $1.353$ to $0.115$ ($[0.0907, 0.2057]$ around $0.1488$). In both cases, Chebyshev-basis interval evaluation avoids monomial wrapping and surrogate accuracy governs total width.

== Experiment 4: Sparse chains and a $3 times 3$ grid

We test Theorem 4 on skewed cubic Markov chains on $[-1, 1]^d$ ($d in {2, 4, 6, 8, 10}$), $V(x) = sum_(i=1)^d (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.8 sum_(i=1)^(d-1) x_i x_(i+1)$ ($b_i = +0.7$ odd, $-0.5$ even), targeting interior marginal $EE[x_(floor(d \/ 2) + 1)]$ against 64-node transfer-matrix integration. At $r = 4$, chordal-sparse moment and block counts grow linearly in $d$ with maximal PSD block fixed at $15 times 15$. At $d = 10$, dense Lasserre requires $43{,}758$ moments and a $1{,}001 times 1{,}001$ block, whereas sparse Stein-SOS uses $333$ moments ($131 times$ fewer) and $27$ blocks of size $<= 15 times 15$, certifying $[-0.2624, -0.1126]$ around $-0.1978$ in $2.40$ s (residual $< 4 times 10^(-7)$). Dropping cross-clique Stein identities incurs a relaxation penalty: at $d = 4, r = 3$, sparse width is $0.2196$ ($0.12$ s) vs. dense $0.1464$ ($5.93$ s), and chain widths stall near $0.14$ to $0.15$ for $d >= 6$, where transfer-matrix quadrature is far tighter.

*Grid with treewidth 3.* We test a $3 times 3$ lattice on $[-1, 1]^9$ (12 edges), $V(x) = sum_(i=1)^9 (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.6 sum_((i, j) in E_"grid") x_i x_j$, targeting center vertex $EE[x_5]$ (reference $-0.03945$, with a difference of $5.6 times 10^(-16)$ across 16- and 24-node tensor-network contraction), against adaptive first-order mean-value Taylor quadrature (60,000-box budget). Dense Lasserre ($d = 9, r = 4$) needs $24{,}310$ moments and a $715 times 715$ block. Edge-clique Stein-SOS ($r = 4$, $409$ moments, max block $15 times 15$) certifies $EE[x_5] in [-0.1392, +0.0891]$ (width $0.2282$, residual $2.84 times 10^(-7)$) in $1.47$ s. At $r = 3$, $2 times 2$ plaquette cliques ($735$ moments, max block $35 times 35$) reduce the width from $0.4299$ to $0.2615$ ($9.43$ s), and automatic chordal extension (6 cliques of size $<= 4$) gives $0.3108$ ($8.21$ s).

In @tab:grid, adaptive Taylor quadrature reports narrower intervals for $d <= 2$ ($10^(-8)$ to $5.7 times 10^(-4)$ width in $0.15$ to $0.27$ s), but returns a vacuous $[-1, 1]$ enclosure ($2.000$ width, $log Z$ width $7.106$) after $60{,}001$ box evaluations on the $d = 9$ grid where sparse Stein-SOS certifies width $0.2282$. The quadrature code clips exponentials, truncates small-argument series and pads the sums heuristically. Its widths describe this implementation and budget. They do not establish rigorous quadrature error bounds.

#figure(
  include "../results/tables/tab8_grid_and_crossover.typ",
  caption: [Reported widths for $EE[x_i]$ at $d in {1, 2, 9}$. Adaptive Taylor quadrature used a budget of 60,000 box evaluations. Its intervals are numerical estimates. The low-dimensional SOS entries use the comparison script’s fixed reference widths and times. Sparse Stein-SOS certified width $0.2282$ on the grid in $1.47$ s.],
) <tab:grid>

== Experiment 5: Certified $log Z$ via Dual-SOS Thermodynamic Integration

We evaluate Proposition 1 across five targets (1D/2D polynomial posteriors from Experiment 1 and 2D Bayesian logistic regression from Experiment 3 with $d_(hat(V)) = 4, delta_V = 5.16 times 10^(-3)$). Across all 13 grid configurations (11 unconditional, 2 conditional), every enclosure contains its reference and every SDP block minimum eigenvalue diagnostic is positive ($3.9 times 10^(-14)$ to $3.8 times 10^(-11)$).

#figure(
  include "../results/tables/tab5_certified_logz.typ",
  caption: [Representative sampling-free certified $log Z$ enclosures from Experiment 5 (outward-rounded to 4 decimals). All 13 configurations contain the reference, including the 10.9-nat deep bimodal barrier and non-polynomial 2D logistic regression (conditional on $delta_V$).],
) <tab:logz>

In @tab:logz, uniform-grid Riemann discretization contracts at $O(1 \/ M)$ while fixed-order SDP node width stays near $5.0 times 10^(-4)$ on the 1D skewed quartic (total width $0.0207$ at $M = 10$ to $0.0056$ at $M = 40$, $[+0.5636, +0.5692]$ in $1.23$ s). Uniform grids slightly outperform greedy adaptive grids at $M = 20$ ($0.01061$ vs. $0.01136$ on skewed quartic, $0.0318$ vs. $0.0348$ on moderate bimodal). On the 10.9-nat deep bimodal target, adaptive TI ($M = 30$) certifies $log Z in [+9.7068, +10.3054]$ (width $0.5985$, $0.440$ from SDP node width) in $3.86$ s because $EE_(p_beta)[V]$ is nearly mode-symmetric. In 2D, adaptive TI ($M = 16$) certifies the coupled quartic to width $0.1423$ ($6.44$ s) and 2D logistic regression ($r = 5$) to $[-3.7955, -3.6508]$ (width $0.1446$, $9.56$ s).

== Experiment 6: Unbounded $RR^d$ Student-$t$ Posteriors and Charnes-Cooper SDP

We test Proposition 2 without domain truncation on three heavy-tailed posteriors (all 13 rows conditional on the 2-ULP math-library bound for $delta_W$): (1) *1D Shifted Student-$t_3 (0.7, 1.2)$* ($s = 2.0, alpha = 2$). (2) *1D Bimodal Student-$t_3$ Mixture* $0.6 t_3 (-2.0, 0.8) + 0.4 t_3 (+2.5, 0.9)$ ($s = 3.0, alpha = 2$). and (3) *2D Coupled Student-$t_3$* $pi(u) prop (1 + (u_1 - 0.5)^2 \/ 3)^(-2) (1 + (u_2 + 0.4)^2 \/ 3)^(-2) exp(0.6 h(u_1) h(u_2))$ with $h(u) = u \/ sqrt(1 + u^2)$ ($s = 2.0, alpha = (2, 2)$).

#figure(
  include "../results/tables/tab9_cheb_charnes_cooper.typ",
  caption: [Chebyshev moment/SOS basis and Charnes-Cooper fractional SDP vs. monomial separate-ratio certification on Experiment 6 unbounded Student-$t_3$ targets (256 box subdivisions, outward-rounded to 4 decimals). All enclosures contain the reference.],
) <tab:cheb_cc>

Across all 13 Experiment 6 configurations, every enclosure contains its analytical or quadrature reference. With monomial separate-ratio certification, Chebyshev-basis interval evaluation certifies $delta_W = 0.0142$ ($d_(hat(W)) = 8$) on 1D Student-$t_3 (0.7, 1.2)$, enclosing $EE[U] in [+0.6440, +0.7552]$ ($0.09$ s) and $EE[U^2] in [+4.6083, +5.0262]$ around $+4.8100$ ($0.08$ s), and $delta_W = 0.0640$ ($64 times 64$ grid, $d_(hat(W)) = 8, r = 6$) on 2D coupled Student-$t_3$, enclosing $EE[X_1] in [-0.0586, +0.2758]$ ($1.43$ s) and raw $EE[U_1] in [-0.4415, +1.0616]$ around $+0.4065$ ($2.68$ s).

In the original 512-box mixture run, raising the degree from 10 to 14 reduced $delta_W$ from $0.175$ to $0.090$ while widening the raw mean interval from $4.80$ to $6.19$. In the separate 256-box comparison, raising monomial degree $10 -> 14 -> 16$ increases the residual ($EE[X]$ residual $1.3 times 10^(-7) -> 5.1 times 10^(-3) -> 2.2 times 10^(-1)$, $EE[U]$ width $4.87 -> 6.24 -> 6.57$).

Switching to the Chebyshev moment basis and Charnes-Cooper fractional SDP (@eq:charnes-cooper, @tab:cheb_cc) tightens 1D shifted $EE[U]$ $1.16 times$ to $0.0955$ ($[+0.6511, +0.7467]$, residual $7.7 times 10^(-9)$) and restores monotone contraction on the bimodal mixture with residuals $<= 1.3 times 10^(-6)$. At degree 16, $EE[X]$ contracts $4.31 times$ to $0.3044$ and raw $EE[U]$ contracts $4.60 times$ to $1.4268$ ($[-0.8910, +0.5360]$, excluding both component locations $-2.0$ and $+2.5$) in $0.51$ s. The $7.0 times 10^(-6)$ monomial residual for the shifted law refers to $EE[X]$. The fractional method gave a slightly wider interval for $EE[U^2]$ ($0.4257$ versus $0.4178$).

= Discussion and limitations

For the deep double well, low-order bounds on the second moment were useful even when the mean remained poorly determined. The basin split helped because both conditional means were easy to bound and the even reference let us cancel the common normalizer. Dense blocks still grow as $binom(d + r, r)$. In practice we use dense relaxations around $d <= 4$ at moderate orders. The chain results show the price of smaller blocks when we discard mixed tests. The grid comparison in @tab:grid gives one example where the remaining constraints are informative.

The rational map in Proposition 2 requires a smooth bounded Jacobi remainder. Other tails may need a different map or truncation to $[-R,R]^d$ with bounds on both omitted mass and omitted observable integrals. The Chebyshev basis improved the one-dimensional mixture results in @tab:cheb_cc. Its effect on sparse multivariate problems remains open.

The surrogate error calculation still uses $n^d$ boxes for $n$ subdivisions per axis. The conditional rows rely on elementary function accuracy that the benchmark does not prove. A validated implementation using MPFI or Arb would need to recompute these errors and the resulting intervals.

= AI Assistance Disclosure

Gemini 4 Neon and Gemini 4 Hydrogen assisted with the software, benchmarks and manuscript drafts. We checked the proofs in Appendix A by reading. Numerical checks used quadrature, closed-form moments and rational replay of the archived Experiment 1 certificates.

= Appendix A: Proofs

*Proof of Theorem 1.* The product rule gives $cal(T)_i (x^beta) exp(V(x)) = partial_i ((1 - x_i^2) x^beta exp(V(x)))$. Integration in $x_i$ gives zero because the boundary values vanish. Integration in the other coordinates proves the identity.

For uniqueness, take $q_k (x) = x_i^(2k+1)$. Then
$ 0 = integral_K ((2k + 1) x_i^(2k) (1 - x_i^2) - 2 x_i^(2k+2) + (1 - x_i^2) x_i^(2k+1) partial_i V(x)) dif mu(x). $
The first term lies between 0 and 2 and tends pointwise to zero, including on the faces. The last term also tends to zero and is bounded by the supremum of $|partial_i V|$. Dominated convergence gives $-2 mu({|x_i| = 1}) = 0$ for every $i$, hence $mu(partial K) = 0$.

On $U = (-1,1)^d$ set $dif nu = exp(-V) dif mu$. Given $psi in C_c^infinity(U)$, extend $eta = psi exp(-V) \/ (1 - x_i^2)$ by zero near the boundary. Approximate $partial_i eta$ uniformly by polynomials and integrate them in coordinate $i$ from $-1$ to $x_i$. The resulting polynomials converge uniformly to $eta$ and their $i$th derivatives converge uniformly to $partial_i eta$. Passing to the limit in the Stein identity gives $integral_U partial_i psi dif nu = 0$. Thus $nabla nu = 0$ distributionally on the connected open cube. It follows that $nu = c dif x$, and normalization gives $mu = p(x) dif x$. #h(1fr) $square$

*Proof of Theorem 2.* The true moments $m^*$ satisfy $m_0^* = 1$, $A_r m^* = 0$ and all PSD constraints. Truncating a feasible vector at order $r+1$ gives one at order $r$, proving nesting. For $q != 0$, both $q^top M_r (m^*) q$ and the corresponding localizing quadratic forms are positive because $p$ and each $1-x_i^2$ are positive in the interior.

Localizing diagonals give $0 <= m_(2 beta + 2 e_i) <= m_(2 beta)$ for $|beta| <= r-1$. Iteration bounds every moment diagonal by one. Cauchy-Schwarz in the moment matrix then gives $|m_alpha| <= 1$. The feasible set is closed and bounded, so the optimum is finite. Strict feasibility and Slater's theorem @boyd2004convex give equality of primal and dual values and dual attainment.

Take a coordinatewise convergent subsequence of optimizers by diagonal extraction. Its limit satisfies all moment, localizing and Stein constraints. Since $sum_i (1 - x_i^2) = d - norm(x)_2^2$, Putinar's theorem @putinar1993positive gives a representing probability measure on $K$. Theorem 1 identifies every such limit with the posterior. Both monotone sequences of optimal values therefore converge to its expectation. #h(1fr) $square$

*Proof of Theorem 3.* Since $Q_ell = B_ell B_ell^top succ.eq 0$ and $1 - x_i^2 >= 0$ on $K$, $f(x) >= gamma + sum_k lambda_k cal(T)_k (x) + r(x)$. Take expectations and apply Theorem 1 and $|EE_p[r(X)]| <= norm(r)_1$. #h(1fr) $square$

*Proof of Theorem 4.* The potential splits into a sum over components, so the density factors. Restriction maps each dense feasible vector to feasible component vectors. Conversely, define $m_alpha := product_j m^((j))_(alpha | C_j)$. The global moment block is a principal submatrix of the Kronecker product of the component blocks. For the $i$th localizer replace the block containing $i$ by its localizing matrix and restrict to total degree at most $r-1$. Both constructions preserve positivity. Each mixed Stein equation factors into a component equation times moments on the other components. The lift preserves additive objectives, proving equality at each order.

For overlapping cliques the true moments still satisfy every retained equation and PSD constraint. Each clique sum of squares is nonnegative on the cube, so Theorem 3 applies to any representable objective. #h(1fr) $square$

*Proof of Theorem 5.* The case $delta_V=0$ is immediate. Otherwise let $a := exp(delta_V)$, $h := exp(V - hat(V)) in [a^(-1), a]$, $m := EE_(hat(p))[h]$ and $t := a m$. Bound $|h-m|$ by the secant of $z |-> |z-m|$ between $a^(-1)$ and $a$. Taking expectations and using AM-GM gives
$ (EE_(hat(p))[|h-m|]) / (2 m) <= (a^2 + 1 - t - a^2 / t) / (a^2 - 1) <= (a-1)/(a+1) = tanh(delta_V \/ 2) <= delta_V \/ 2. $
The left side is total variation. Multiplying by the oscillation gives @eq:transfer. For equality in the sharp bound, take $h=a$ on a set of surrogate probability $1/(a+1)$ and $h=a^(-1)$ elsewhere. Then $m=1$ and $t=a$. Take $f$ at its maximum on that set and its minimum elsewhere. #h(1fr) $square$

*Proof of Proposition 1.* $(dif \/ dif beta) log Z(beta) = mu(beta)$ with $mu'(beta) = op("Var")_(p_beta)(ell(X)) >= 0$, so integrating monotone envelopes over $[beta_j, beta_(j+1)]$ gives @eq:ti-logz, while $e^(-delta_V) e^(hat(V)) <= e^V <= e^(+delta_V) e^(hat(V))$ gives @eq:ti-transfer. #h(1fr) $square$

*Proof of Proposition 2.* Write $w = product_j (1-x_j^2)^(alpha_j)$. The boundary factor $(1-x_i^2)^(alpha_i+1)$ vanishes at both faces. In the odd-power test of Theorem 1 the limiting coefficient of face mass is now $-2(1+alpha_i) != 0$. For $psi in C_c^infinity(U)$ use $eta = psi exp(-W) \/ (w (1-x_i^2))$. The same integrated polynomial approximation gives uniform convergence of the weighted Stein images on $K$, since the coefficients in @eq:weighted-stein are bounded. Hence $dif nu = exp(-W) w^(-1) dif mu$ has zero distributional gradient on $U$. The remaining arguments use interior positivity and the common weight. For the ratio, substitute $u_i^k = s^k x_i^k (1-x_i^2)^(-k)$ and cancel the normalizer of the shifted law. Its integrability follows from $alpha_i-k > -1$. #h(1fr) $square$

= Appendix B: Implementation and verification

== Replaying a cube certificate

For each quartic in Experiment 1 we check $x_1$ and $x_1^2$ at every reported order, and also $x_1 x_2$ in two dimensions. This gives $2(7+6+6) + 3 dot 4 = 50$ distinct certificates. Each contains a constant, multipliers and Gram factors for each of $f$ and $-f$. Since each partial derivative of the potential has degree three, we enumerate the tests by coordinate and then by increasing total degree $|beta| <= 2r-5$, breaking ties lexicographically. At $r=2$ the list is empty.

For each sign the checker validates the test indices, rebuilds @eq:stein from the stated potential and evaluates @eq:residual exactly from the stored factors and multipliers. Write $b(f)$ for $gamma - norm(r)_1$ rounded down to binary64. The interval is $[b(f), -b(-f)]$. We round each residual norm up and take the larger of the two. All 100 outward-rounded endpoints and all 50 maximum residual norms matched the recorded binary64 values without rerunning the solver. Only Experiment 1 has archived certificates for this check.

In a separate Python comparison, lower-triangular Cholesky factors reduced the count of independent entries by $1.83 times$–$1.92 times$ and dyadic multiply-adds by $2.52 times$–$2.77 times$ (asymptotically $3 times$). The triangular Python loop nevertheless took longer in all four cases. With the SOS polynomial $s$ fixed, we refit the multipliers by least squares on the nonconstant coefficients of $f-s$ and set $gamma$ to cancel the constant residual. This reduced $norm(r)_1$ by $29%$–$38%$.

== Bounding the surrogate error between grid points

A smooth bump supported in a ball that misses all validation points can have arbitrary height without changing a single sampled residual. Theorem 5 needs a bound over the whole cube. For $e = V - hat(V)$ and each box $B$ with center $c$, the mean-value theorem gives
$ sup_(x in B) |e(x)| <= |e(c)| + sum_i (sup_(x in B) |x_i - c_i|) (sup_(x in B) |partial_i e(x)|). $
We enclose the center value and the derivative ranges by interval arithmetic and take the largest upper bound over all boxes.

We convert $hat(V)$ and its partial derivatives to the Chebyshev basis rationally. Evaluation of $T_m (B)$ uses $cos(m arccos(B))$. The interval code widens NumPy's exponential, logarithm, sine and inverse cosine results by two binary64 steps in each direction. This assumes a 2-ULP error bound for the kernels actually dispatched. The archived results do not identify the NumPy version or CPU dispatch. For transfer we bound $op("osc")(f) tanh(delta_V \/ 2)$ rationally using a Taylor expansion with a Lagrange remainder. For the uniform base we enclose $log Z(0) = d log 2$ using $log 2 = 2 op("atanh")(1 \/ 3)$ and integrate polynomial moments at $beta=0$ exactly.

== A separate certificate on the real line

For a polynomial observable $h$ on $RR$, take the Stein operator $A g = p_1 g' + p_0 g$, where $p_1$ is a positive constant and $p_0$ has odd degree and negative leading coefficient. The potential $V(x) = p_1^(-1) integral_0^x p_0 (t) dif t$ has even degree and negative leading coefficient. For $p(x) = exp(V(x)) \/ Z$, every polynomial times $exp(V)$ vanishes at both ends, and $EE_p[A g] = 0$.

For each $f in {h,-h}$, first try to write $f = c + A g$ for a constant $c$ and polynomial $g$, with zero SOS slack. Then $EE_p[f] = c$. For linear $p_0$, the leading term of $A(x^j)$ has degree $j+1$ and nonzero coefficient. Thus $A$ is surjective modulo constants. Starting at degree $deg(f)$, subtract a multiple of $A(x^j)$ to cancel each successive nonconstant term. With dense coefficient vectors, these updates cost $O(deg(f)^2)$ operations in total. For higher-degree $p_0$ some low-degree terms may remain. If inversion fails, the alternating direction method of multipliers searches for a certificate with SOS slack.

The Python inversion test for $cal(N)(0.7,1.2^2)$ gave coefficient residuals of $7.3 times 10^(-17)$–$1.5 times 10^(-15)$ in $0.05$–$0.07$ ms. A coefficient norm alone cannot bound the expectation of the residual on $RR$.

The verifier checks that the certificate identifies the requested target and has the required form, then checks the operator and triangular factors $L_±$. With $s_± = m^top L_± L_±^top m$ for the monomial vector $m$, it reconstructs
$ d_- = h - A g_- - s_-, quad d_+ = h + A g_+ + s_+. $
The verifier represents each finite binary64 input as a signed integer times a power of two, using base-$2^32$ limbs. Addition, subtraction and multiplication are exact. Conversion to binary64 uses at most the three highest limbs, allowing an extra unit in the upper magnitude bound if discarded limbs are nonzero.

For each nonzero coefficient at $k >= 1$, the verifier requires an outward upper bound $R_(±,k) >= |d_(±,k)|$ within tolerance and a supplied $M_k >= EE_p[|X|^k]$. It checks that the supplied numbers are finite and nonnegative. Their validity as moment bounds is a premise. The returned interval rounds outward from
$ [d_(-,0) - sum_(k >= 1) R_(-,k) M_k, quad d_(+,0) + sum_(k >= 1) R_(+,k) M_k]. $
Indeed, $s_± = norm(L_±^top m)_2^2 >= 0$, so $EE_p[d_-] <= EE_p[h] <= EE_p[d_+]$. Each nonconstant term contributes at most $R_(±,k) M_k$ in absolute expectation. The verifier returns its computed endpoints only if all checks pass and the claimed interval contains both endpoints.

== Scope of the machine proofs

For the one-dimensional law above, the Lean 4 proofs establish exact dyadic addition, subtraction and multiplication, nonnegativity of the Gram forms, integrability of polynomial multiples of $exp(V)$ and their decay at both ends of the line. In particular $0 < Z < infinity$, and integrating $A g exp(V) = p_1 (g exp(V))'$ gives the Stein identity. Given the coefficient bounds, absolute moment bounds and endpoint inequalities above, the proofs show that the claimed interval contains $Z^(-1) integral_RR h(x) exp(V(x)) dif x$.

Separate Lean 4 proofs show that interval operations preserve containment provided the lower and upper rounding functions bound each exact result from below and above, respectively. They also justify retaining any number of leading limbs. If a nonnegative integer mantissa is $N = q b^j + a$ with $b = 2^32$ and $0 <= a < b^j$, discarding $j$ limbs gives the lower bound $q b^j$. The upper bound is the same when $a=0$ and $(q+1)b^j$ otherwise. Negation reverses these bounds.

Kani uses the CBMC bounded model checker on copies of the binary64 interval routines. The checks cover outward widening of the rounded endpoints and propagation of NaNs for addition, subtraction, multiplication and squaring. A separate check verifies the integer bounds when four limbs are reduced to three. These checks and the Lean proofs leave the full Rust execution, the multidimensional Python hierarchy and the NumPy elementary function assumption outside their scope.
