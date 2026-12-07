#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Standard Bayesian algorithms, including Markov chain Monte Carlo (MCMC), Hamiltonian Monte Carlo (NUTS), and variational inference (VI), do not return deterministic finite-time containment intervals for posterior expectations or log normalizing constants $log Z$. On multimodal posteriors with deep low-density barriers, local samplers can trap in one mode while diagnostics such as $hat(R) = 1.000$ indicate convergence. We develop a sampling-free method that encloses $EE_p[f(X)]$ and $log Z$ for unnormalized densities $p(x) prop exp(V(x))$ on $K = [-1, 1]^d$, as well as heavy-tailed Student-$t$ posteriors on $RR^d$ admitting a product Jacobi compactification. The method pairs boundary-vanishing first-order Stein moment equations with the Lasserre Moment-SOS semidefinite programming (SDP) hierarchy, eliminating $Z$ and boundary integrals. We establish uniqueness of the Stein equations on $K$, monotonicity and strong duality of the SDP hierarchy, and a posteriori dual sum-of-squares (SOS) verification using factored Gram matrices and dyadic rational arithmetic with outward binary64 rounding. We extend the formulation with basin-partitioned mixture certification for deep barriers, chordal-clique sparsity on chains ($d <= 10$) and loopy $3 times 3$ grids ($d = 9$, treewidth 3), a classical total-variation transfer bound $op("osc")(f) tanh(delta_V \/ 2)$ using Chebyshev-basis interval enclosures $delta_V$, Dual-SOS thermodynamic integration for $log Z$, and Chebyshev-basis Charnes-Cooper fractional SDPs for unbounded Student-$t$ moments on $RR^d$. Mapping the crossover against validated adaptive Taylor quadrature shows quadrature wins for $d <= 2$ ($10^(-8)$ to $10^(-4)$ width) but collapses to vacuous $[-1, 1]$ enclosures at $d = 9$, where sparse Stein-SOS certifies width $0.228$ in $1.47$ s. All certified intervals contain their numerical or closed-form reference values.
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
from an unnormalized log-density $V : K -> RR$ is the central numerical problem of Bayesian statistics. When $V$ is non-concave, the posterior can have multiple modes, ridges, or strong skew, and existing inference methods do not certify global expectations on such targets.

Markov chain Monte Carlo methods, including the No-U-Turn Sampler (NUTS) @hoffman2014no, are asymptotically exact under ergodicity, but give no finite-time global containment guarantee. When modes are separated by deep low-density barriers, chains initialized in one basin can mix locally and report $hat(R) approx 1.00$ while missing substantial mass elsewhere. Variational inference @blei2017variational replaces sampling with optimization, returning point estimates without moment error bounds. Computational Stein methods @gorham2015measuring @liu2016kernelized @oates2017control @anastasiou2023stein use the score $nabla V$ without knowing $Z$, but remain sample-based. Validated interval and Taylor-model quadrature @makino2003taylor @moore2009introduction @tucker2011validated give rigorous enclosures on compact boxes; on low-dimensional ($d <= 2$) and treewidth-1 chain targets, validated quadrature and rigorous transfer-matrix integration are typically faster and orders of magnitude tighter than moment-SDP relaxations, though general box subdivision scales as $O(h^(-d))$.

This paper combines Stein's method @stein1972bound @ley2017stein with the Lasserre Moment-SOS hierarchy @lasserre2001global @lasserre2002bounds @parrilo2003semidefinite @henrion2020moment to compute sampling-free, $Z$-free certified bounds on posterior expectations over compact semi-algebraic domains, taking $K = [-1, 1]^d$ as the canonical domain. Related moment-SDP formulations appear in three lines of prior work. First, moment-SDP bounds for stationary distributions of polynomial stochastic differential equations and chemical master equations @kuntz2016bounding @fantuzzi2016bounds @ghusinga2017exact @dowdy2018bounds @kuntz2021stationary apply second-order Fokker-Planck generators (giving degree $|gamma| + d_V - 2$ on monomials $x^gamma$, comparable to first-order Stein identities of degree $|beta| + d_V + 1$) and require growth conditions on unbounded spaces. Second, Lasserre and collaborators @tacchi2022stokes use linear constraints from Stokes' theorem with boundary-vanishing fields to compute volumes and exponential integrals on semi-algebraic sets, including correlatively sparse variants. Third, the Schwinger-Dyson bootstrap @lin2020bootstraps @kazakov2022analytic combines integration-by-parts identities for $exp(-V)$ integrals with moment-matrix positivity on unbounded domains. Our focus is Bayesian inference with unnormalized densities, pairing boundary-vanishing Stein identities on $K$ with rational dual SOS verification @jansson2008rigorous @roux2018validating, non-polynomial transfer, thermodynamic integration, and compactified unbounded Student-$t$ moments.

We establish the uniqueness half of Theorem 1 (ruling out spurious boundary mass on $partial K$), monotonicity, strict feasibility, strong duality, and asymptotic convergence of the primal-dual SDP hierarchy (Theorem 2), and a posteriori dual SOS verification using factored Gram matrices $Q_ell = B_ell B_ell^top$ and dyadic rational arithmetic with outward binary64 rounding (Theorem 3). We extend the hierarchy to chordal-clique correlative sparsity @lasserre2006convergent @waki2006sums @magron2023sparse on Markov chains up to $d = 10$ (Theorem 4). For smooth non-polynomial log-densities approximated by a polynomial surrogate $hat(V)$ with Chebyshev-basis interval sup-norm error $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$, we use the classical total-variation transfer bound $|EE_p[f] - EE_(hat(p))[f]| <= op("osc")(f) tanh(delta_V \/ 2)$ @atar1997exponential (Theorem 5). Coupling Theorem 3 with thermodynamic integration yields certified enclosures for $log Z$ with $plus.minus delta_V$ transfer (Proposition 1), and a boundary-weighted Stein operator under rational compactification $u_i = s x_i \/ (1 - x_i^2)$ certifies raw unbounded moments on $RR^d$ for product Jacobi densities such as Student-$t$ posteriors (Proposition 2).

= Methodology and Theoretical Guarantees

Let $K = [-1, 1]^d$, let $NN_0^d$ denote $d$-dimensional multi-indices, and let $|alpha| = sum_(i=1)^d alpha_i$. For a degree $r >= 1$, let $bold(v)_r(x) in RR^(s(r))$ be the monomial basis of degree at most $r$, where $s(r) = binom(d + r, r)$. Given a truncated moment sequence $m = (m_alpha)_(|alpha| <= 2r) in RR^(s(2r))$, the *moment matrix* $M_r(m) in SS^(s(r))$ has entries $(M_r(m))_(alpha, beta) = m_(alpha + beta)$, and for each defining polynomial $g_i(x) = 1 - x_i^2$, the *localizing matrix* $M_(r-1)(g_i m) in SS^(s(r-1))$ has entries $(M_(r-1)(g_i m))_(alpha, beta) = m_(alpha + beta) - m_(alpha + beta + 2 e_i)$.

== Boundary-Vanishing Stein Moment Identities

For a polynomial log-density $V in RR[x]$ of degree $d_V$ defining $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$, define for each coordinate $i in {1, dots, d}$ and multi-index $beta in NN_0^d$ the boundary-vanishing test polynomial $u_(i, beta)(x) = (1 - x_i^2) x^beta$ and its first-order Stein image
$ cal(T)_i(x^beta) := partial_i ((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta partial_i V(x) in RR[x]. $ <eq:stein>
Note that $deg(cal(T)_i(x^beta)) <= |beta| + d_V + 1$.

#theorem(title: "Stein Moment Identities")[
  Let $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$ with $V in RR[x]$.
  1. $EE_p[cal(T)_i(x^beta)] = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$.
  2. Conversely, if $mu$ is any Borel probability measure supported on $K$ satisfying $integral_K cal(T)_i(x^beta) dif mu(x) = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$, then $mu = p(x) dif x$.
]

#proof[
  *(1) Soundness.* For fixed $x_(-i) in [-1, 1]^(d-1)$, the product rule gives
  $ cal(T)_i(x^beta) exp(V(x)) = partial_i ((1 - x_i^2) x^beta exp(V(x))). $
  Integrating over $x_i in [-1, 1]$ yields $[(1 - x_i^2) x^beta exp(V(x))]_(x_i = -1)^(x_i = 1) = 0$. Integrating over $x_(-i)$ and dividing by $Z$ gives $EE_p[cal(T)_i(x^beta)] = 0$.

  *(2) Uniqueness.* First, we show $mu$ places zero mass on the boundary $partial K = union_(i=1)^d {x in K : x_i = plus.minus 1}$. Fix $i$ and consider the polynomial sequence $q_k(x) = x_i^(2k+1)$ for $k in NN_0$. Since $q_k$ is a polynomial, the hypothesis gives
  $ 0 = integral_K cal(T)_i(x_i^(2k+1)) dif mu(x) = integral_K ((2k + 1) x_i^(2k) (1 - x_i^2) - 2 x_i^(2k+2) + (1 - x_i^2) x_i^(2k+1) partial_i V(x)) dif mu(x). $
  On $[-1, 1]$, we have $0 <= (2k + 1) x_i^(2k)(1 - x_i^2) <= 2$ for all $k >= 0$ (since the maximum on $[-1, 1]$ occurs at $x_i^2 = k \/ (k + 1)$, giving $((2k + 1) \/ (k + 1)) (1 - 1 \/ (k + 1))^k <= 2$), and it converges pointwise to $0$ everywhere on $[-1, 1]$. Likewise, $(1 - x_i^2) x_i^(2k+1) partial_i V(x) -> 0$ pointwise on $K$ and is uniformly bounded. By the dominated convergence theorem, taking $k -> infinity$ leaves
  $ 0 = -2 lim_(k -> infinity) integral_K x_i^(2k+2) dif mu(x) = -2 mu({x in K : |x_i| = 1}), $
  so $mu(partial K) = 0$.

  Next, define the finite positive Borel measure $nu := exp(-V) mu$ on the open cube $U = (-1, 1)^d$. For any polynomial $q in RR[x]$, setting $phi(x) = (1 - x_i^2) q(x) exp(V(x))$ gives
  $ integral_U (partial_i ((1 - x_i^2) q(x)) + (1 - x_i^2) q(x) partial_i V(x)) exp(V(x)) dif nu(x) = integral_K cal(T)_i(q) dif mu = 0, $
  which simplifies to $integral_U partial_i phi(x) dif nu(x) = 0$. For any smooth compactly supported test function $psi in C_c^infinity(U)$, the quotient $eta(x) := psi(x) exp(-V(x)) \/ (1 - x_i^2)$ lies in $C_c^infinity(U)$ and vanishes on the face $x_i = -1$. Approximating $partial_i eta$ uniformly on $K$ by polynomials $p_n$ via the Weierstrass theorem and setting $q_n(x) := integral_(-1)^(x_i) p_n(x_1, dots, t, dots, x_d) dif t$ yields polynomials such that $q_n -> eta$ and $partial_i q_n -> partial_i eta$ uniformly on $K$. Passing to the limit yields $integral_U partial_i psi dif nu = 0$ for every $psi in C_c^infinity(U)$ and every $i = 1, dots, d$. Thus the distributional gradient $nabla nu$ vanishes on the connected open set $U$, so $nu = c dif x$ for a constant $c > 0$. Since $mu(partial K) = 0$ and $mu(K) = 1$, we obtain $c = Z^(-1)$ and $mu = p(x) dif x$.
]

== The Primal Moment and Dual SOS Hierarchy

For a polynomial observable $f(x) = sum_(|alpha| <= 2r) c_alpha x^alpha$ and relaxation order $r >= r_0 := max(ceil(deg(f) \/ 2), ceil((d_V + 1) \/ 2))$ (using the global degree $d_V = deg(V)$), we collect all Stein identities $cal(T)_i(x^beta)$ whose per-coordinate degree satisfies $|beta| <= 2r - 2 - deg(partial_i V)$ (taking $deg(0) := 0$, so $|beta| <= 2r - 2$ when $partial_i V equiv 0$, which still exhausts all test monomials as $r -> infinity$) into the linear system $A_r m = 0$. The primal order-$r$ Stein-Lasserre SDP for the lower bound is
$ underline(rho)_r(f) = inf_(m in RR^(s(2r))) { c^top m : m_0 = 1, A_r m = 0, M_r(m) succ.eq 0, M_(r-1)((1 - x_i^2) m) succ.eq 0 space forall i = 1, dots, d }, $ <eq:primal>
with the upper bound given by $overline(rho)_r(f) = -underline(rho)_r(-f)$. The Lagrangian dual of @eq:primal maximizes $gamma in RR$ over $lambda in RR^(K_r)$ and PSD Gram matrices $Q_0 in SS_+^(s(r))$, $Q_1, dots, Q_d in SS_+^(s(r-1))$ subject to the polynomial identity
$ f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) = bold(v)_r(x)^top Q_0 bold(v)_r(x) + sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x). $ <eq:dual>

#theorem(title: "Hierarchy Convergence and Duality")[
  For every $f in RR[x]$ and every relaxation order $r >= r_0$:
  1. $underline(rho)_r(f) <= underline(rho)_(r+1)(f) <= EE_p[f(X)] <= overline(rho)_(r+1)(f) <= overline(rho)_r(f)$.
  2. Slater's condition holds strictly for @eq:primal at every $r >= r_0$, the feasible set is compact, the primal value is finite, and the dual optimum is attained with zero duality gap.
  3. $lim_(r -> infinity) underline(rho)_r(f) = lim_(r -> infinity) overline(rho)_r(f) = EE_p[f(X)]$.
]

#proof[
  *(1)* The true moment vector $m^*$ of $p$ satisfies $m_0^* = 1$, $A_r m^* = 0$ by Theorem 1, and $q^top M_r(m^*) q = integral_K q(x)^2 p(x) dif x >= 0$ (and similarly for each localizing matrix). Hence $m^*$ is feasible at every $r$, giving $underline(rho)_r(f) <= EE_p[f(X)] <= overline(rho)_r(f)$. Restricting any feasible vector of order $r + 1$ to degree $<= 2r$ preserves all order-$r$ constraints, giving monotonicity.

  *(2)* Because $p(x) > 0$ on $(-1, 1)^d$ and a nonzero polynomial vanishes only on a set of Lebesgue measure zero, we have $q^top M_r(m^*) q = integral_K q(x)^2 p(x) dif x > 0$ and $q^top M_(r-1)((1 - x_i^2) m^*) q = integral_K (1 - x_i^2) q(x)^2 p(x) dif x > 0$ for all $q != 0$. Thus $m^*$ is strictly feasible in the affine subspace ${m : m_0 = 1, A_r m = 0}$, so Slater's condition holds @boyd2004convex. As shown in part 3, the primal feasible set is bounded (and closed), hence compact; therefore the primal optimum is finite and the dual optimum is attained with zero duality gap.

  *(3)* For any feasible $m^((r))$ at order $r$, the diagonal entries of $M_(r-1)((1 - x_i^2) m^((r))) succ.eq 0$ imply $m_(2 alpha)^((r)) <= m_0^((r)) = 1$, and Cauchy-Schwarz on $M_r(m^((r))) succ.eq 0$ gives $|m_alpha^((r))| <= 1$ for every $|alpha| <= 2r$. Embedding each optimal $m^((r))$ into $[-1, 1]^(NN_0^d)$ by zero-padding and applying Tychonoff's theorem yields a subsequential coordinatewise limit $m^((infinity))$ with $m_0^((infinity)) = 1$, $M_r(m^((infinity))) succ.eq 0$, $M_(r-1)((1 - x_i^2) m^((infinity))) succ.eq 0$, and $A_r m^((infinity)) = 0$ for all $r >= r_0$. Because $sum_(i=1)^d (1 - x_i^2) = d - norm(x)_2^2$ satisfies Putinar's Archimedean condition @putinar1993positive, $m^((infinity))$ is represented by a unique Borel probability measure $mu$ on $K$. Since $mu$ satisfies all Stein identities of Theorem 1, $mu = p(x) dif x$. Every convergent subsequence has the same limit $p(x) dif x$, and the sequences $underline(rho)_r(f)$ and $overline(rho)_r(f)$ are monotone by part 1, so the full sequences converge to $EE_p[f(X)]$.
]

== A Posteriori Verified Dual SOS Certificates

Floating-point conic solvers @goulart2024clarabel terminate with small primal and dual residuals. Primal optima can therefore slightly overshoot the true expectation if constraints are violated by solver tolerance. Following verified-SDP certification @jansson2008rigorous @roux2018validating, we certify every bound directly from the dual variables.

#theorem(title: "Verified Dual SOS Certificate")[
  Let $(gamma, lambda, {B_ell}_(ell=0)^d)$ be any candidate dual tuple and real factor matrices returned by an arbitrary numerical solver, and set $Q_ell := B_ell B_ell^top$ in exact arithmetic (so $Q_ell succ.eq 0$ identically). Define the monomial-basis polynomial residual
  $ r(x) := f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) - bold(v)_r(x)^top Q_0 bold(v)_r(x) - sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x) = sum_(|alpha| <= 2r) r_alpha x^alpha. $ <eq:residual>
  Then, independently of solver convergence or primal feasibility,
  $ gamma - norm(r)_1 <= EE_p[f(X)], quad norm(r)_1 := sum_(|alpha| <= 2r) |r_alpha|. $ <eq:cert>
]

#proof[
  Since $Q_ell = B_ell B_ell^top succ.eq 0$ and $1 - x_i^2 >= 0$ on $K = [-1, 1]^d$, the SOS terms in @eq:residual are pointwise nonnegative on $K$. Rearranging @eq:residual gives
  $ f(x) >= gamma + sum_(k=1)^(K_r) lambda_k cal(T)_k(x) + r(x) quad forall x in K. $
  Taking expectations under $p$ annihilates $sum_k lambda_k cal(T)_k(x)$ by Theorem 1. Finally, because $|x^alpha| <= 1$ for all $x in [-1, 1]^d$, we have $|EE_p[r(X)]| <= sup_(x in K) |r(x)| <= sum_alpha |r_alpha| = norm(r)_1$, yielding @eq:cert.
]

In numerical execution, floating-point eigendecomposition reconstruction and round-to-nearest residual assembly can introduce tiny negative principal minors or absorb small residuals into large offsets. To avoid both defects, our verifier extracts a binary64 factor matrix $B_ell := U op("diag")(sqrt(max(mu, 0)))$ from each symmetrized dual block and forms $Q_ell := B_ell B_ell^top$ in exact dyadic rational arithmetic. Floating-point coefficients of $V$ and $f$ are converted to exact dyadic rationals (`Fraction(fval)`), so the resulting certificates hold for the binary64-represented polynomials (which differ from printed decimal coefficients such as $1.2$ or $39.6$ by at most $~ 10^(-16)$). The verifier checks every Stein index $(i, beta) in {1, dots, d} times NN_0^d$ and reconstructs every Stein polynomial $cal(T)_k(x)$ directly from $(V, alpha)$ without coefficient pruning. It accumulates $r(x)$, $norm(r)_1$, and $gamma - norm(r)_1$ in exact dyadic rational arithmetic and rounds the lower and upper endpoints outward to binary64. For Experiment 1, we archive $(gamma, lambda)$ and ${B_ell}$ (`results/data/certificates_exp1.npz`) for independent replay.

*Implementation Optimizations for Exact Dual Verification.* Three algebraic optimizations (also deployed in a portable pure-Rust implementation) reduce solver and verification cost without weakening Theorem 3:
1. *Surjective Stein-inversion fast path ($Q = 0$):* When the non-constant Stein system $A_(1..) g = f_(1..)$ is directly solvable (e.g., via top-down triangular back-substitution for affine/Gaussian Stein operators), setting $Q_ell = 0$ bypasses the SDP completely and yields a zero-width certificate in $O(deg(f)^2)$ time (on 1D $cal(N)(0.7, 1.2^2)$ moments $EE[X], EE[X^2], EE[X^4]$, this achieves exact dyadic residuals $7.3 times 10^(-17)$ to $1.5 times 10^(-15)$ in $0.05$ to $0.07$ ms).
2. *Strictly lower-triangular Cholesky Gram factor $L$:* Extracting $L_ell$ via zero-pivot Cholesky-Banachiewicz on the PSD-projected dual block ($L_(i j) = 0$ for $j > i$, $L_(i i) >= 0$) instead of a dense eigendecomposition factor $B_ell$ halves the stored factor entries ($m(m+1) \/ 2$ vs $m^2$; measured $1.83 times$ to $1.92 times$ reduction on 1D $r = 10$ and 2D $r = 6$ targets) and reduces exact dyadic multiply-adds in forming $L_ell L_ell^top$ from $m^2(m+1)\/2$ to $m(m+1)(m+2)\/6$ (measured $2.52 times$ to $2.77 times$ fewer operations, asymptotically $3 times$).
3. *Post-factorization multiplier re-solve:* After forming the realized SOS polynomial $s(x)$ from $L_ell L_ell^top$, re-solving the least-squares system $A_(1..)^top lambda approx (f - s)_(1..)$ and resetting $gamma = (f - s - sum_k lambda_k cal(T)_k)_0$ absorbs Gram-clipping error into the Stein nullspace before exact dyadic verification, cutting $norm(r)_1$ by $29%$ to $38%$ across all four Experiment 1 targets (recorded in `exp_tier1_rust_backport.csv`).

== Correlative Sparsity and Chordal Clique Decomposition

Dense Lasserre SDPs scale as $s(r) = binom(d + r, r)$, which becomes expensive beyond $d approx 4$. Many Bayesian models have sparse interaction graphs (chains, grids, hierarchical factor graphs). Let $G_V = ([d], E_V)$ be the *correlative sparsity graph* of $V(x)$, containing edge $(i, j)$ whenever $x_i$ and $x_j$ co-occur in a monomial of $V$.

#theorem(title: "Correlative Sparsity Decomposition")[
  Let $G_V$ be the correlative sparsity graph of $V(x)$ on $K = [-1, 1]^d$.
  1. If $G_V$ decomposes into connected components $C_1, dots, C_M$, then $p(x) = product_(m=1)^M p_m(x_(C_m))$ factors. For any additive observable $f(x) = sum_(m=1)^M f_m(x_(C_m))$, solving $M$ independent order-$r$ Stein-Lasserre SDPs of block sizes $binom(|C_m| + r, r)$ yields the same finite-order optimum as the global dense order-$r$ SDP.
  2. If $G_V$ is connected and covered by variable subsets (e.g., maximal cliques of a chordal extension @lasserre2006convergent @waki2006sums) $I_1, dots, I_p$, restrict the moment variables to $cal(A)_"sparse" = union_(k=1)^p {alpha : op("supp")(alpha) subset.eq I_k, |alpha| <= 2r}$, impose clique PSD blocks $M_r(m; I_k) succ.eq 0$ and $M_(r-1)((1 - x_i^2) m; I_k) succ.eq 0$ ($i in I_k$), and enforce all Stein identities $cal(T)_i(x^beta)$ whose monomials lie in $cal(A)_"sparse"$. Then for any objective $f$ whose monomials each lie in $cal(A)_"sparse"$, every finite-$r$ primal and dual SOS bound (Theorem 3) remains valid, reducing maximal PSD block size from $binom(d + r, r)$ to $max_k binom(|I_k| + r, r)$.
]

#proof[
  *(1)* When $G_V$ has no edges between components, $V(x) = sum_m V_m(x_(C_m))$ and $exp(V(x)) = product_m exp(V_m(x_(C_m)))$ on $K = product_m [-1, 1]^(|C_m|)$, so $p$ is a product measure. Restricting any globally feasible order-$r$ moment vector $m$ to each component $C_j$ produces feasible component moment vectors $m^((j))$, showing the sum of component optima is a lower bound on the dense optimum. Conversely, given any truncated feasible component moment vectors $m^((1)), dots, m^((M))$ of order $r$, define the lifted global moment vector $m_alpha := product_(j=1)^M m^((j))_(alpha | C_j)$ for $|alpha| <= 2r$. Then $m_0 = 1$, the global moment matrix $M_r(m)$ is a principal submatrix of the Kronecker product $times.o.big_(j=1)^M M_r(m^((j))) succ.eq 0$, and for $i in C_k$ the localizing matrix $M_(r-1)((1 - x_i^2) m)$ is a principal submatrix of $M_(r-1)((1 - x_i^2) m^((k))) times.o times.o.big_(j != k) M_(r-1)(m^((j))) succ.eq 0$. Moreover, each global Stein equation for $i in C_k$ factors into a component Stein identity on $C_k$ multiplied by the product of moments on the remaining components, so it vanishes. Thus $m$ is globally feasible with the same additive objective, establishing equality of finite-order SDP optima.

  *(2)* Every clique moment matrix $M_r(m; I_k)$ is a principal submatrix of $M_r(m)$, and every retained Stein equation is a subset of the identities from Theorem 1. Therefore the true moment vector restricted to $cal(A)_"sparse"$ is feasible for the sparse SDP, and every eligible objective is well-defined on $cal(A)_"sparse"$. In the dual, the sparse SOS polynomial is a sum of nonnegative clique SOS forms, so Theorem 3 applies on $cal(A)_"sparse"$. Part 2 is a finite-order relaxation remark: it does not require the running intersection property and does not claim sparse uniqueness or asymptotic convergence on connected graphs.
]

On a sparse chain $I_k = {k, k + 1}$, for an interior variable $i$, the partial derivative $partial_i V(x) = v_i'(x_i) + partial_i w_(i-1,i)(x_(i-1), x_i) + partial_i w_(i,i+1)(x_i, x_(i+1))$ is a sum of clique-supported terms. Any univariate test polynomial $x_i^(beta_i)$ therefore produces a Stein image $cal(T)_i(x_i^(beta_i))$ whose monomials all lie in $cal(A)_"sparse"$, coupling neighboring cliques directly through the Stein equations without expanding the clique size.

== Certified Non-Polynomial Potential Transfer

To handle smooth non-polynomial log-densities (such as Bayesian logistic regression or Student-$t$ posteriors), we fit a polynomial surrogate $hat(V) in RR[x]$ on $K$ and enclose $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$ using outward-rounded IEEE-754 interval arithmetic @moore2009introduction @makino2003taylor in first-order mean-value form over a box subdivision of $K$. At higher surrogate degrees, Legendre-to-monomial conversion produces large alternating coefficients that cause severe interval wrapping in the monomial basis. We avoid this by computing the partial derivatives of $hat(V)$ and converting both $hat(V)$ and its partial derivatives to the Chebyshev basis in rational arithmetic before outward-rounding each Chebyshev coefficient. We then evaluate $T_m(B)$ via $cos(m arccos(B))$ with outward-rounded interval range reduction on $B subset.eq [-1, 1]$. Non-dyadic target parameters and elementary expressions (including `logsumexp`) are enclosed in interval arithmetic at construction; for vectorized box evaluation of $delta_V$, the elementary kernels (`exp`, `log`, `sin`, `arccos`) are widened by two IEEE-754 binary64 ULPs outward, assuming the platform `libm`/NumPy implementation (including any SIMD vector kernels) is accurate within $2$ ULPs on the bounded argument ranges evaluated.

#theorem(title: "Total-Variation Expectation Transfer")[
  Let $V : K -> RR$ be measurable and bounded, let $hat(V) in RR[x]$ satisfy $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, and let $hat(p)(x) prop exp(hat(V)(x))$ on $K$. For any bounded observable $f : K -> [f_min, f_max]$ with oscillation $op("osc")(f) := f_max - f_min$,
  $ |EE_p[f(X)] - EE_(hat(p))[f(X)]| <= op("osc")(f) tanh(delta_V / 2) <= delta_V / 2 op("osc")(f). $ <eq:transfer>
  This classical Birkhoff-Hilbert transfer bound @atar1997exponential is sharp and attained by a two-level measurable partition of $K$.
]

#proof[
  If $delta_V = 0$, then $p = hat(p)$ and both sides of @eq:transfer vanish; assume $delta_V > 0$ and set $a := exp(delta_V) > 1$. Let $h(x) := exp(V(x) - hat(V)(x)) in [a^(-1), a]$ and $m := EE_(hat(p))[h] in [a^(-1), a]$. By the total-variation representation of expectation differences for bounded observables,
  $ |EE_p[f] - EE_(hat(p))[f]| <= op("osc")(f) d_"TV"(p, hat(p)) = op("osc")(f) (EE_(hat(p))[|h - m|]) / (2 m). $
  Because $t |-> |t - m|$ is convex on $[a^(-1), a]$, it is bounded above by the secant line connecting $(a^(-1), m - a^(-1))$ and $(a, a - m)$. Taking expectations under $hat(p)$ replaces $h$ by the two-endpoint distribution with the same mean $m$, placing mass $q = (m - a^(-1)) \/ (a - a^(-1)) in [0, 1]$ at $a$ and mass $1 - q$ at $a^(-1)$. Substituting $m = q a + (1 - q) a^(-1)$ gives
  $ (EE_(hat(p))[|h - m|]) / (2 m) <= (q (1 - q) (a - a^(-1))) / (q a + (1 - q) a^(-1)) = (q (1 - q) (a^2 - 1)) / (q (a^2 - 1) + 1). $
  Setting $t := q(a^2 - 1) + 1 in [1, a^2]$ gives $q(1 - q)(a^2 - 1)^2 = (t - 1)(a^2 - t)$, so the right-hand side equals
  $ 1 / (a^2 - 1) (a^2 + 1 - t - a^2 / t). $
  By AM-GM, $t + a^2 \/ t >= 2a$ with equality at $t = a$ (i.e., $q = (a + 1)^(-1) in (0, 1)$), yielding
  $ |EE_p[f] - EE_(hat(p))[f]| <= op("osc")(f) (a - 1)^2 / (a^2 - 1) = op("osc")(f) (a - 1) / (a + 1) = op("osc")(f) tanh(delta_V / 2). $
  Equality is realized by partitioning $K$ into a measurable subset of $hat(p)$-mass $(a + 1)^(-1)$ where $(V - hat(V), f) = (+delta_V, f_max)$ and its complement where $(V - hat(V), f) = (-delta_V, f_min)$. Finally, $tanh(z) <= z$ for $z >= 0$ gives the linear upper bound.
]

Theorems 3 and 5 give a certified procedure for non-polynomial posteriors: solve the Stein-Lasserre SDP for $hat(p)$, compute the rational dual SOS interval $[underline(rho)_"cert"(hat(p)), overline(rho)_"cert"(hat(p))]$, bound $op("osc")(f) tanh(delta_V \/ 2)$ from above in rational arithmetic (via a Taylor polynomial with Lagrange remainder and upward-rounded dyadic squaring, requiring no `libm` assumption), and apply directed outward binary64 rounding to both transferred endpoints so large-magnitude offsets cannot absorb the shift. For polynomial targets, the certificates are unconditional in dyadic rational arithmetic for the binary64-represented inputs. For non-polynomial targets, the transferred interval is certified conditional on the $2$-ULP `libm`/NumPy accuracy bound for computing $delta_V$ (which can be removed by substituting validated multi-precision interval arithmetic such as `MPFI` or `Arb`).

== Certified Normalizing Constants via Dual-SOS Thermodynamic Integration

Because the Stein identities $A_r m = 0$ are homogeneous, the SDP hierarchy bounds expectations without knowing $Z$. Coupling Theorem 3 with thermodynamic integration turns these moment enclosures into deterministic bounds for $log Z$.

#proposition(title: "Certified log Z via Thermodynamic Integration")[
  Consider the tempered family $p_beta(x) = Z(beta)^(-1) exp(V_0(x) + beta ell(x))$ on $K = [-1, 1]^d$ for $beta in [0, 1]$, with known $log Z(0)$ and polynomial $V_0, ell in RR[x]$. Let $0 = beta_0 < beta_1 < dots < beta_M = 1$ be any grid, let $[underline(v)_j, overline(v)_j]$ be Theorem 3 verified dual SOS enclosures for $mu(beta_j) := EE_(p_(beta_j))[ell(X)]$, and define the monotone envelopes
  $ tilde(underline(v))_j := max_(0 <= i <= j) underline(v)_i, quad tilde(overline(v))_j := min_(j <= i <= M) overline(v)_i. $
  Then, unconditionally for polynomial $V_0, ell$,
  $ log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(underline(v))_j <= log Z(1) <= log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(overline(v))_(j+1). $ <eq:ti-logz>
  Moreover, if $V$ is non-polynomial and $hat(V) = V_0 + ell in RR[x]$ satisfies $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, then (conditional on the $delta_V$ bound)
  $ underline(log hat(Z)) - delta_V <= log Z <= overline(log hat(Z)) + delta_V. $ <eq:ti-transfer>
]

#proof[
  Differentiating $log Z(beta) = log integral_K exp(V_0(x) + beta ell(x)) dif x$ gives $(dif \/ dif beta) log Z(beta) = mu(beta)$ and $mu'(beta) = op("Var")_(p_beta)(ell(X)) >= 0$, so $mu$ is non-decreasing on $[0, 1]$. Consequently, $underline(v)_i <= mu(beta_i) <= mu(beta_j)$ for all $i <= j$ and $mu(beta_j) <= mu(beta_i) <= overline(v)_i$ for all $i >= j$, establishing $tilde(underline(v))_j <= mu(beta_j) <= tilde(overline(v))_j$. For every $beta in [beta_j, beta_(j+1)]$, monotonicity yields $tilde(underline(v))_j <= mu(beta_j) <= mu(beta) <= mu(beta_(j+1)) <= tilde(overline(v))_(j+1)$. Integrating over $[beta_j, beta_(j+1)]$ and summing from $j = 0$ to $M - 1$ gives @eq:ti-logz. For non-polynomial $V$, integrating $e^(-delta_V) e^(hat(V)(x)) <= e^(V(x)) <= e^(+delta_V) e^(hat(V)(x))$ over $K$ and taking logarithms gives $|log Z - log hat(Z)| <= delta_V$, yielding @eq:ti-transfer without incurring per-$beta$ Theorem 5 transfer inflation.
]

When $V_0 equiv 0$, $log Z(0) = d log 2$ is enclosed via a rational series bound on $log 2 = 2 op("atanh")(1 \/ 3)$ (requiring no `libm` assumption) and $mu(0)$ is computed in rational arithmetic under $op("Unif")([-1, 1]^d)$; in general, the TI verifier requires an explicit base enclosure $[underline(log Z)(0), overline(log Z)(0)]$ or rational $log Z(0)$ rather than an uncertified floating-point scalar. All tempered potentials $V_0 + beta ell$ and Riemann sums in @eq:ti-logz are assembled in rational arithmetic before outward binary64 rounding. The total width of @eq:ti-logz and @eq:ti-transfer separates into three components: (i) the Riemann discretization gap, bounded for monotone node values by $max_j (beta_(j+1) - beta_j) [mu(1) - mu(0)]$ and contracting at rate $O(1 \/ M)$ on uniform grids (note that since $op("Var")_(p_beta)(ell)$ is itself a polynomial expectation, a certified trapezoid or Taylor quadrature rule could reduce discretization error to $O(1 \/ M^2)$ where discretization dominates); (ii) the fixed-order SDP node width, which can remain positive as $M -> infinity$ unless $r$ is also increased; and (iii) the non-polynomial transfer $2 delta_V$. We also test greedy adaptive bisection splitting the subinterval maximizing $(beta_(j+1) - beta_j)(tilde(overline(v))_(j+1) - tilde(underline(v))_j)$, though at equal $M$ it does not always beat uniform grids.

== Rational Compactification on Unbounded Domains

To extend certification from $K = [-1, 1]^d$ to unbounded posteriors $pi(u) prop exp(U(u))$ on $RR^d$, apply the coordinatewise rational bijection
$ u_i = psi(x_i) := (s x_i) / (1 - x_i^2), quad (dif u_i) / (dif x_i) = s (1 + x_i^2) / (1 - x_i^2)^2, quad x in (-1, 1)^d, $ <eq:ratmap>
with scale $s > 0$. Whenever the pull-back density on $(-1, 1)^d$ admits the *product Jacobi form*
$ p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x)), quad alpha_i > -1, $ <eq:weighted-dens>
with $W(x)$ smooth and bounded on the closed cube $[-1, 1]^d$, the explicit Jacobi weights absorb the boundary singularities. This form holds for univariate Student-$t_nu$ densities and finite mixtures thereof (with $alpha = nu - 1$), as well as products of Student-$t_nu$ marginals coupled by interactions whose pull-back under @eq:ratmap extends smoothly to $[-1, 1]^d$ (such as $h(u_1) h(u_2)$ with $h(u) = u \/ sqrt(1 + u^2)$). However, polynomial tail decay alone does not imply @eq:weighted-dens with smooth finite $W$ on $[-1, 1]^d$ (for example, an isotropic bivariate $t_nu$ density or an oscillatory coupling $exp(sin u_1 sin u_2)$ does not factor into a product Jacobi boundary weight with smooth $W$ on all faces).

#proposition(title: "Boundary-Weighted Stein Operator and Unbounded Moments")[
  Let $p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x))$ on $K = [-1, 1]^d$ with $alpha_i > -1$ and $W in RR[x]$ (non-polynomial smooth $W$ enters via Theorem 5 with surrogate $hat(W)$ and error $delta_W$). Define the boundary-weighted first-order Stein operator
  $ cal(T)_i^((alpha))(x^beta) := beta_i x^(beta - e_i) - (beta_i + 2 + 2 alpha_i) x^(beta + e_i) + (1 - x_i^2) x^beta partial_i W(x) in RR[x]. $ <eq:weighted-stein>
  Then:
  1. $EE_p[cal(T)_i^((alpha))(x^beta)] = 0$ for all $i$ and $beta$, and Theorems 1 through 5 hold verbatim (the Jacobi factor cancels in the Radon-Nikodym derivative of Theorem 5 when $W$ is approximated by $hat(W)$).
  2. Under @eq:ratmap and @eq:weighted-dens, whenever $alpha_i - k > -1$ for $k in {1, 2}$, the raw unbounded moment on $RR^d$ satisfies
  $ EE_pi[U_i^k] = (EE_(tilde(p))[(s X_i)^k]) / (EE_(tilde(p))[(1 - X_i^2)^k]), $ <eq:raw-ratio>
  where $tilde(p)$ has the same smooth log-potential $W(x)$ and shifted boundary weight $tilde(alpha)_i = alpha_i - k > -1$ on coordinate $i$.
]

#proof[
  *(1)* Because $partial_i ((1 - x_i^2)^(alpha_i + 1) x^beta exp(W(x))) = (1 - x_i^2)^(alpha_i) cal(T)_i^((alpha))(x^beta) exp(W(x))$ and $(1 - x_i^2)^(alpha_i + 1)$ vanishes at $x_i = plus.minus 1$ whenever $alpha_i > -1$, integration by parts eliminates all boundary terms. For uniqueness, the odd-power test $q_k(x) = x_i^(2k+1)$ excludes face mass via $-2(1 + alpha_i) != 0$ for all $alpha_i > -1$ (including negative admissible exponents $alpha_i in (-1, 0)$). On the open cube $U = (-1, 1)^d$, define $w(x) := product_j (1 - x_j^2)^(alpha_j)$ and the locally finite Borel measure $dif nu := exp(-W(x)) w(x)^(-1) dif mu(x)$. For $psi in C_c^infinity(U)$, setting $eta := psi exp(-W) \/ (w (1 - x_i^2)) in C_c^infinity(U)$ and $q_n(x) = integral_(-1)^(x_i) p_n(x_1, dots, t, dots, x_d) dif t$ with $p_n -> partial_i eta$ uniformly on $K$ yields $cal(T)_i^((alpha))(q_n) w exp(W) -> partial_i psi$ uniformly on $K$. Passing to the limit against $mu$ gives $integral_U partial_i psi dif nu = 0$ for all $psi in C_c^infinity(U)$, hence $mu = p(x) dif x$. Strict feasibility, dual SOS verification, sparsity, and Theorem 5 transfer carry over because $w(x)$ cancels in $dif p \/ dif hat(p) prop exp(W - hat(W))$.
  *(2)* Substituting $u_i^k = s^k x_i^k (1 - x_i^2)^(-k)$ into $integral_(RR^d) u_i^k pi(u) dif u$ and factoring $(1 - x_i^2)^(alpha_i) = (1 - x_i^2)^(alpha_i - k) (1 - x_i^2)^k$ in the denominator integral yields @eq:raw-ratio, with strictly positive denominator whenever $alpha_i - k > -1$ and $W$ is bounded.
]

Certifying both numerator and denominator of @eq:raw-ratio with Theorems 3 and 5 and applying outward-rounded interval division gives bounds on $EE_pi[U_i]$ and $EE_pi[U_i^2]$ over all of $RR^d$ without domain truncation, conditional on the $2$-ULP `libm`/NumPy accuracy bound for $delta_W$ and provided the computed denominator enclosure has a strictly positive lower endpoint (otherwise the ratio remains unresolved). Applying Theorem 5 separately to the numerator and denominator before interval division is valid but loose, which is the main reason raw $EE[U]$ intervals are $4$ to $5$ times wider than $EE[X]$ intervals. Two refinements remove both this ratio inflation and high-degree monomial ill-conditioning:
- *Chebyshev moment/SOS basis:* Representing moments $m_k = EE_p[T_k(X)]$ in the Chebyshev basis keeps all algebraic identities exact dyadic via $T_i T_j = 1 / 2 (T_(i+j) + T_(|i-j|))$ and $(1 - x^2) T_k'(x) = (k \/ 2)(T_(k-1) - T_(k+1))$. Because $|T_k(x)| <= 1$ on $[-1, 1]$, Theorem 3 verification holds verbatim with $norm(r)_(1, "Cheb") := sum_k |r_k| >= sup_(x in [-1, 1]) |r(x)|$.
- *Charnes-Cooper fractional Stein-SOS SDP:* Homogenizing @eq:primal by $t = 1 \/ EE_(tilde(p))[(1 - X_i^2)^k] > 0$ replaces $m_0 = 1$ with $chevron.l (1 - x_i^2)^k, tilde(m) chevron.r = 1$ while preserving the homogeneous Stein constraints $A_r tilde(m) = 0$ and PSD cones. Its dual directly solves $(s x_i)^k - gamma (1 - x_i^2)^k - sum_ell lambda_ell cal(T)_ell^((tilde(alpha)))(x) in "SOS"$, eliminating separate numerator/denominator SDP slack. Applying Theorem 5 once to the combined observable $g_gamma(x) := (s x_i)^k - gamma (1 - x_i^2)^k$ and dividing by a certified lower bound $underline(D)_(tilde(p)) <= EE_(tilde(p))[(1 - X_i^2)^k]$ yields
$ EE_pi[U_i^k] >= gamma - (norm(r)_1 + op("osc")(g_gamma) tanh(delta_W \/ 2)) / underline(D)_(tilde(p)), $ <eq:charnes-cooper>
with the upper bound obtained symmetrically from $-(s x_i)^k$.
Under @eq:ratmap, Gaussian-type super-quadratic tails satisfy $U(psi(x)) -> -infinity$ faster than $log psi'(x) -> +infinity$ as $|x_i| -> 1^-$, so $W$ is unbounded below on $[-1, 1]^d$ and any polynomial surrogate has $delta_W = infinity$ (whereas specific maps can compactify particular exponential-tail laws, e.g., $x = tanh u$ maps $op("sech")^2 u$ to Uniform). Certifying Gaussian-type unbounded targets therefore uses compact box truncation $[-R, R]^d$ combined with analytic tail bounds.

= Experimental Evaluation

We implement the Stein-Lasserre solver in Python using Clarabel @goulart2024clarabel (`tol_gap_abs = tol_gap_rel = tol_feas = 1e-10`, `max_iter = 400`) with dyadic rational dual verification (Theorem 3), and archive Experiment 1 dual multipliers and Gram factors (`results/data/certificates_exp1.npz`) for independent replay. We compare every certified enclosure against high-precision numerical references: adaptive quadrature (`scipy.integrate.quad` with `epsabs = epsrel = 1e-13`) in 1D, 80-node tensor Gauss-Legendre quadrature in 2D, 64-node Gauss-Legendre forward-backward transfer-matrix integration for Markov chains in $d = 6, 8, 10$, and closed-form analytical Student-$t$ moments (Tables 2, 4, 5, and 6 label these reference values `Truth`). Every interval displayed in tables and prose is outward-rounded in decimal and checked against the binary64 endpoints in the CSV files. Across all six experiments, there are 113 certified rows in total: 80 polynomial or pure-moment bounds certified unconditionally in dyadic rational arithmetic (for binary64-represented inputs), and 33 non-polynomial bounds (18 in Experiment 3, 2 logistic rows in Experiment 5, and 13 in Experiment 6) conditional on the 2-ULP `libm`/NumPy accuracy bound. Of the 113 rows, 4 Experiment 2 rows re-solve Experiment 1 problems with identical endpoints, 2 Experiment 4 `Dense` rows at $d = 2$ duplicate the sparse rows, and 2 Experiment 1 rows at $r = 2$ have zero Stein equations (returning $[-1, 1]$ and $[0, 1]$), leaving 105 distinct non-trivial bounds. As a software and reference regression check, all 113 intervals contain their reference values.

== Experiment 1: Hierarchy Convergence and Dual Certification

We evaluate dense Stein-Lasserre relaxations across orders $r in {2, 3, 4, 5, 6, 8, 10}$ on the 1D skewed quartic (with $r = 2 < r_0 = 3$ serving as an unconstrained-Stein baseline), $r in {3, 4, 5, 6, 8, 10}$ on the two 1D bimodal targets, and $r in {3, 4, 5, 6}$ in 2D on four polynomial log-densities on $[-1, 1]^d$:
- *1D Skewed Quartic:* $V(x) = -2 x^4 - 1.5 x^3 + 0.5 x^2 + 1.2 x$.
- *1D Bimodal (symmetric quartic barrier proxy $Delta V_"sym" = 1.76$):* $V(x) = -6 x^4 + 6.5 x^2 + 0.8 x$ (tilted modal-to-saddle drops $1.21$ and $2.39$).
- *1D Deep Bimodal (symmetric barrier proxy $Delta V_"sym" = 10.9$):* $V(x) = -36 x^4 + 39.6 x^2 + 0.5 x$ (tilted modal-to-saddle drops $10.52$ and $11.26$).
- *2D Coupled Quartic:* $V(x_1, x_2) = -3 x_1^4 + 2.5 x_1^2 + 0.6 x_1 - 3 x_2^4 + 2.5 x_2^2 - 0.5 x_2 + 1.5 x_1 x_2$.

#figure(
  image("../results/figures/fig1_convergence.svg", width: 98%),
  caption: [Certified dual SOS enclosure width versus relaxation order $r$ on 1D and 2D polynomial log-densities. Unimodal and moderate-barrier targets contract geometrically, whereas deep-barrier $EE[x_1]$ remains on a metastability plateau while $EE[x_1^2]$ tightens to $1.09 times 10^(-2)$.],
) <fig:conv>

#figure(
  include "../results/tables/tab1_convergence.typ",
  caption: [Representative certified bounds from Experiment 1 (outward-rounded to 5 decimals). Every selected dual SOS residual $norm(r)_1$ is below $5.0 times 10^(-8)$ (full 50-row Experiment 1 range: $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$), every factored Gram matrix satisfies $Q_ell = B_ell B_ell^top succ.eq 0$ in exact arithmetic, and every enclosure contains the quadrature reference value.],
) <tab:conv>

@fig:conv and @tab:conv show two distinct regimes. On the unimodal skewed quartic posterior, the certified width for $EE[x]$ drops from $4.18 times 10^(-1)$ at $r = 3$ to $3.10 times 10^(-5)$ at $r = 10$ ($[0.11346, 0.11350]$ around reference $0.11348$) in $0.030$ seconds. On the moderate asymmetric double-well ($Delta V_"sym" approx 1.76$, tilted drops $1.21$ and $2.39$), width contracts from $1.01$ at $r = 4$ to $6.62 times 10^(-3)$ at $r = 10$ ($[0.31904, 0.32567]$) in $0.049$ seconds.

On the deep double-well ($Delta V_"sym" approx 10.9$, tilted drops $10.52$ and $11.26$), the saddle-to-mode density ratio is $exp(-10.9) approx 1.8 times 10^(-5)$, so low-degree polynomials cannot separate the two mode weights. Stein-SOS returns $[-0.7241, +0.7313]$ for $EE[x]$ while certifying $EE[x^2]$ to width $1.09 times 10^(-2)$ ($[0.53084, 0.54173]$ around reference $0.53795$). On the 2D coupled quartic posterior, $r = 6$ certifies $EE[x_1]$ to width $0.111$ ($[0.07307, 0.18375]$) and $EE[x_1^2]$ to width $0.021$ in $1.5$ to $1.8$ seconds. Across the Table 1 selection, dual SOS residuals $norm(r)_1$ lie between $5.9 times 10^(-10)$ and $5.0 times 10^(-8)$; across all 50 rows of Experiment 1, they range from $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$, with four high-order deep-barrier rows exceeding $10^(-7)$ (still yielding valid outward-rounded enclosures under Theorem 3).

== Experiment 2: Multimodal Trapping Against BlackJAX NUTS and Adaptive SMC

We compare Stein-SOS against 4-chain BlackJAX NUTS (800 warmup and 1500 posterior draws per chain, without tempering, on $x = tanh(u)$ using $log op("sech")^2 u = 2(log 2 - |u| - log(1 + e^(-2|u|)))$) under local initialization near the negative mode and diffuse initialization, reporting 95% Monte Carlo intervals using split-ESS and between-chain standard errors. We also compare against BlackJAX Adaptive Tempered SMC (8 independent replicates of 512 particles, target ESS $0.75$, 5 fixed-step HMC mutation steps per temperature at step size $0.15$ without adaptation), computing normalized-weight particle estimators per replicate. Note that the CSV and table SMC intervals use normal $z = 1.96$ with $n = 8$ replicates rather than $t_7 = 2.365$; using $t_7$ widens those intervals by $20.7%$ without changing the 2D miss (`[0.1346, 0.1815]` still excludes $0.1257$). Because the BlackJAX harness starts its timer before Python-looped chain compilation, reported NUTS ($34.6$ to $62.8$ s) and SMC ($12.5$ to $13.3$ s) wall times are dominated by JAX JIT compilation rather than steady-state sampling cost, so we do not claim sampling speedups from those timings. We test three multimodal targets: the 1D moderate bimodal target ($Delta V_"sym" = 1.76$), the 1D deep bimodal target ($Delta V_"sym" = 10.9$), and a 2D deep bimodal target with $V(x_1, x_2) = -24(x_1^2 - 0.55)^2 - 24(x_2^2 - 0.55)^2 + 0.7 x_1 - 0.5 x_2 + 4.0 x_1 x_2$, whose two dominant diagonal modes near $(-0.74, -0.74)$ and $(+0.74, +0.74)$ sit approximately $16.65$ and $16.96$ nats above $(0, 0)$ (with two lower off-diagonal local maxima near $(-0.706, 0.708)$ and $(0.720, -0.718)$).

#figure(
  image("../results/figures/fig2_multimodal_trapping.svg", width: 98%),
  caption: [Comparison of quadrature reference values (dashed lines), Stein-SOS enclosures, BlackJAX NUTS (local and diffuse initialization, split-ESS MC intervals), and 8-replicate weighted Adaptive Tempered SMC across three multimodal targets.],
) <fig:mcmc>

#figure(
  include "../results/tables/tab2_mcmc_comparison.typ",
  caption: [Multimodal comparison on $EE[x_1]$ (all intervals outward-rounded to 4 decimals; `Truth` denotes quadrature reference values). Diffuse-initialized NUTS traps all four chains in one mode on the 1D deep bimodal target ($hat(R) = 1.000$, missing the reference by $0.4736$), and 8-replicate weighted SMC misses the 2D deep bimodal reference. Stein-SOS encloses the reference on all three targets, though its 1D and 2D deep-barrier intervals span most of $[-1, 1]$.],
) <tab:mcmc>

@fig:mcmc and @tab:mcmc highlight both the strength and the limit of low-order Stein-SOS on multimodal posteriors. On the 1D moderate bimodal target (reference $+0.3225$), NUTS mixes across the barrier under both initializations ($hat(R) = 1.002$) with 95% MC intervals of width $0.084$ to $0.087$, Adaptive SMC gives width $0.037$, and Stein-SOS ($r = 10$) certifies $[+0.3190, +0.3257]$ (width $0.0066$) in $0.050$ s.

On the 1D deep bimodal target (reference $+0.2570$), diffuse-initialized NUTS traps all four chains in the positive mode during warmup and reports $[+0.7270, +0.7343]$ (absolute error $0.4736$) with $hat(R) = 1.000$, while locally initialized NUTS splits across modes without mixing ($hat(R) = 9.414$). Here Adaptive SMC outperforms unpartitioned Stein-SOS on interval tightness: SMC encloses the reference with width $0.068$ ($[0.2068, 0.2749]$, error $0.016$), whereas unpartitioned Stein-SOS returns $[-0.7241, +0.7313]$ (width $1.455$), which covers the reference by declining to resolve the mode weights. On the 2D deep bimodal target (reference $+0.1257$), both NUTS initializations fail to mix ($hat(R) = 7.250$ and $7.289$, with normal-approximation intervals extending outside $[-1, 1]$), and 8-replicate fixed-step SMC misses the reference ($[+0.1386, +0.1776]$, error $0.0324$), while unpartitioned Stein-SOS returns a wide enclosing interval ($[-0.7574, +0.7699]$, width $1.527$) in $0.72$ s.

=== Basin-Partitioned Stein-SOS on Deep Barriers

To resolve the deep-barrier metastability plateau without raising global polynomial degree, we split $K = [-1, 1]$ at the saddle hyperplane $x = 0$ into $K_- = [-1, 0]$ and $K_+ = [0, 1]$, rescale each half-box to $[-1, 1]$ via the exact dyadic affine maps $x = 1 / 2 (y minus.plus 1)$ (Jacobian $1 / 2$), certify each unimodal basin's conditional moments $mu_plus.minus$ ($r = 10$) and Dual-SOS TI log-normalizing constants $log tilde(Z)_plus.minus$ ($r = 8$) separately, and combine them via exact rational mixture arithmetic $EE_p[f] = (1 - w_+) mu_- + w_+ mu_+$ where $w_+ = sigma(log tilde(Z)_+ - log tilde(Z)_-)$ (the common $-log 2$ Jacobian cancels identically; $exp$, $sigma$, and $op("logaddexp")$ are enclosed via pure-rational Taylor bounds with zero `libm` assumption).

#figure(
  include "../results/tables/tab7_basin_partition.typ",
  caption: [Basin-partitioned Stein-SOS on the 1D deep bimodal target ($Delta V_"sym" = 10.9$, reference $EE[x] = +0.25702$, $log Z = +10.05435$; recorded in `exp_tier1_basin_partition.csv`). Every bound is unconditionally certified in exact dyadic rational arithmetic with maximum residual $norm(r)_1 <= 5.1 times 10^(-8)$ and contains the reference.],
) <tab:basin>

As shown in @tab:basin, rescaling to each unimodal basin immediately certifies the conditional means to $2.4 times 10^(-5)$ width ($EE_-[x] in [-0.72394, -0.72390]$, $EE_+[x] in [+0.73094, +0.73097]$). Without assuming any symmetry ($V_0 equiv 0$), general basin-partitioned Dual-SOS TI ($M = 100$) collapses the near-vacuous $[-0.7241, +0.7313]$ interval by $47.0 times$ to $[+0.2414, +0.2724]$ (width $0.0310$, $2.2 times$ tighter than Adaptive SMC's $0.068$) while tightening $log Z$ from $0.5985$ to $0.0488$ ($12.3 times$ tighter) in $2.55$ s. When $V = V_"even" + V_"odd"$ admits a reflection-symmetric reference $V_0 = V_"even"$ (so $log Z_+(0) = log Z_-(0)$ cancels identically), relative basin TI ($M = 20$) collapses the width by $11{,}108 times$ to $1.31 times 10^(-4)$ ($[+0.25697, +0.25711]$, $w_+ in [0.67422, 0.67430]$) in $0.52$ s.

== Experiment 3: Certified Non-Polynomial Transfer

We evaluate Theorem 5 on two smooth non-polynomial 2D posteriors on $[-1, 1]^2$:
1. *2D Bayesian Logistic Regression:* standard Gaussian prior with $n = 8$ binary observations, $V(x) = -1 / 2 (x_1^2 + x_2^2) - sum_(j=1)^8 log(1 + exp(-y_j w_j^top x))$.
2. *2D Student-$t$ + Trigonometric:* $V(x) = -2.0 log(1 + 1.5(x_1 - 0.25)^2 + 1.5(x_2 + 0.2)^2) + 0.8 cos(1.5 x_1) - 0.6 x_1 x_2$.

For surrogate degrees $d_(hat(V)) in {2, 4, 6}$, we fit $hat(V)$ on Chebyshev-Lobatto nodes and enclose $delta_V$ via outward-rounded interval arithmetic in mean-value form on a $64 times 64$ grid ($55$ to $203$ milliseconds for fitting plus interval certification across all 18 conditional rows).

#figure(
  image("../results/figures/fig3_nonpoly_transfer.svg", width: 98%),
  caption: [Decomposition of total certified width for $EE[x_1]$ into surrogate SDP width and Theorem 5 transfer inflation $2 op("osc")(f) tanh(delta_V \/ 2)$ as surrogate degree $d_(hat(V))$ increases.],
) <fig:nonpoly>

#figure(
  include "../results/tables/tab3_nonpoly_transfer.typ",
  caption: [Interval-certified non-polynomial transfer results for $EE[x_1]$ (all 18 target-degree-observable rows contain the reference value, conditional on the 2-ULP `libm`/NumPy bound; intervals outward-rounded to 4 decimals).],
) <tab:nonpoly>

In @fig:nonpoly and @tab:nonpoly, the total certified width on 2D Bayesian logistic regression drops from $0.100$ at $d_(hat(V)) = 2$ to $0.0133$ at $d_(hat(V)) = 4$ ($delta_V = 5.16 times 10^(-3)$, total time $0.48$ s) and $9.50 times 10^(-3)$ at $d_(hat(V)) = 6$ ($delta_V = 3.34 times 10^(-3)$, $[0.3108, 0.3204]$ around reference $0.3159$, total time $3.74$ s). On the steeper Student-$t$ trigonometric target, $delta_V$ falls from $0.704$ ($d_(hat(V)) = 2$) to $0.0564$ ($d_(hat(V)) = 6$), reducing total certified width from $1.353$ to $0.115$ ($[0.0907, 0.2057]$ around reference $0.1488$). In both cases, Chebyshev-basis interval evaluation avoids monomial-basis wrapping and surrogate accuracy controls bound width.

== Experiment 4: Chordal-Clique Sparsity Scaling

We evaluate Theorem 4 on a skewed cubic Markov chain posterior on $[-1, 1]^d$ for $d in {2, 4, 6, 8, 10}$:
$ V(x) = sum_(i=1)^d (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.8 sum_(i=1)^(d-1) x_i x_(i+1), $
with alternating linear biases $b_i = +0.7$ for odd $i in {1, dots, d}$ and $b_i = -0.5$ for even $i$ (corresponding to even/odd 0-based array indices in code), targeting the interior marginal $EE[x_(floor(d \/ 2) + 1)]$ (0-based coordinate $floor(d \/ 2)$).

#figure(
  image("../results/figures/fig4_chordal_scaling.svg", width: 92%),
  caption: [Maximal PSD block dimension at relaxation order $r = 4$ for Chordal-Sparse Stein-SOS versus Dense Lasserre as dimension grows from $d = 2$ to $d = 10$.],
) <fig:chordal>

#figure(
  include "../results/tables/tab4_chordal_scaling.typ",
  caption: [Chordal-clique scaling at $r = 4$ on skewed Markov chains ($d = 2$ to $d = 10$). Dense counts are analytical values $binom(d + 2r, 2r)$ and $binom(d + r, r)$; every sparse bound is verified against 64-node Gauss-Legendre transfer-matrix integration (`Truth`; intervals outward-rounded to 4 decimals).],
) <tab:chordal>

In @fig:chordal and @tab:chordal, the chordal-sparse formulation's moment count and number of PSD blocks grow linearly in $d$ at fixed order $r = 4$ while maximal PSD block size stays constant at $15 times 15$. At $d = 10$ and $r = 4$, a dense Lasserre relaxation requires $43{,}758$ moment variables and a $1{,}001 times 1{,}001$ PSD moment matrix, which is expensive for interior-point solvers (though accessible to first-order methods). Chordal-clique decomposition reduces the problem to $333$ moments ($131 times$ fewer) and $27$ PSD blocks of maximal size $15 times 15$, solving and certifying in rational arithmetic in $2.40$ seconds with residual below $4 times 10^(-7)$ and enclosure $[-0.2624, -0.1126]$ around reference $-0.1978$.

However, chordal sparsity incurs a relaxation-width penalty. At $d = 4, r = 3$ (reported in `exp4_chordal_scaling.csv`), the dense relaxation gives width $0.1464$ ($[-0.0310, +0.1154]$) in $5.93$ s, whereas the sparse relaxation widens by $50%$ to $0.2196$ ($[-0.0496, +0.1700]$) in $0.12$ s. This occurs because for an interior variable $i$, only univariate test monomials $x_i^(beta_i)$ keep their Stein images inside $cal(A)_"sparse"$, dropping cross-clique identities; consequently, sparse widths stall near $0.14$ to $0.15$ for $d >= 6$. Moreover, on treewidth-1 chains, rigorous transfer-matrix quadrature gives far tighter enclosures than $0.15$.

=== Loopy $3 times 3$ Coupled Grid ($d = 9$, Treewidth 3) and Validated Quadrature Crossover

To test a loopy non-treewidth-1 model and map the exact crossover against validated quadrature, we construct a $3 times 3$ coupled lattice on $[-1, 1]^9$ (12 edges, treewidth 3):
$ V(x) = sum_(i=1)^9 (-0.8 x_i^3 - 1.5 x_i^2 + b_i x_i) + 0.6 sum_((i, j) in E_"grid") x_i x_j, $
targeting the degree-4 center vertex $EE[x_5]$ (reference $-0.03945$, verified to $5.6 times 10^(-16)$ across 16- and 24-node tensor-network contraction). Dense Lasserre at $d = 9, r = 4$ requires $24{,}310$ moments and a $715 times 715$ PSD block. Sparse Stein-SOS with edge cliques ($r = 4$, $409$ moments, max block $15 times 15$) certifies $EE[x_5] in [-0.1392, +0.0891]$ (width $0.2282$, residual $2.84 times 10^(-7)$) in $1.47$ s; overlapping $2 times 2$ plaquette cliques ($r = 3$, $735$ moments, max block $35 times 35$) tighten $r = 3$ from $0.4299$ (edge cliques) to $0.2615$ ($[-0.0918, +0.1698]$) in $9.43$ s, and automatic chordal extension ($r = 3$, 6 cliques of size $<= 4$) gives width $0.3108$ in $8.21$ s (`exp_tier1_3x3_grid.csv`).

We also benchmark a validated adaptive first-order mean-value Taylor quadrature baseline (following Harlequin `#51`, using closed-form 1D exponential surrogate integrals and worst-first branch-and-bound with a $60{,}000$-box budget) across $d in {1, 2, 9}$.

#figure(
  include "../results/tables/tab8_grid_and_crossover.typ",
  caption: [Crossover between validated adaptive Taylor quadrature (60,000 box evaluations) and Stein-SOS on $EE[x_i]$ across $d in {1, 2, 9}$ (`exp_tier1_quadrature_crossover.csv`). Quadrature wins decisively for $d <= 2$ but suffers exponential $O(h^(-9))$ box growth on the non-separable $3 times 3$ grid, returning a vacuous $[-1, 1]$ enclosure where sparse Stein-SOS certifies width $0.2282$ in $1.47$ s.],
) <tab:grid>

@tab:grid maps the crossover quantitatively: for $d = 1$ and $d = 2$, adaptive Taylor quadrature achieves $10^(-8)$ to $5.7 times 10^(-4)$ width in $0.15$ to $0.27$ s, outperforming Stein-SOS by orders of magnitude. On the non-separable loopy $3 times 3$ grid ($d = 9$), however, $60{,}001$ adaptive box evaluations still leave a vacuous $[-1, 1]$ enclosure for $EE[x_5]$ (width $2.000$) and width $7.106$ for $log Z$, whereas sparse Stein-SOS produces a non-trivial, exact-dyadic dual certificate of width $0.2282$ in $1.47$ s.

== Experiment 5: Certified $log Z$ via Dual-SOS Thermodynamic Integration

We evaluate Proposition 1 across five targets spanning 1D and 2D polynomial posteriors (from Experiment 1) and the 2D non-polynomial Bayesian logistic regression posterior (from Experiment 3, using $d_(hat(V)) = 4$ with $delta_V = 5.16 times 10^(-3)$). Across all 13 grid configurations (11 unconditional polynomial rows and 2 conditional logistic rows), all intervals contain the reference values, and every SDP block's minimum eigenvalue diagnostic is positive ($3.9 times 10^(-14)$ to $3.8 times 10^(-11)$).

#figure(
  image("../results/figures/fig5_certified_logz.svg", width: 92%),
  caption: [Certified $log Z$ enclosure width versus tempering grid size $M$ on 1D targets, showing $O(1 \/ M)$ contraction of the Riemann discretization gap alongside the fixed-order SDP node width.],
) <fig:logz>

#figure(
  include "../results/tables/tab5_certified_logz.typ",
  caption: [Representative sampling-free certified $log Z$ enclosures from Experiment 5 (outward-rounded to 4 decimals; `Truth` denotes quadrature reference values). All 13 configurations contain the reference, including the 10.9-nat deep bimodal barrier and non-polynomial 2D logistic regression (conditional on $delta_V$).],
) <tab:logz>

@fig:logz and @tab:logz show $O(1 \/ M)$ contraction of the Riemann discretization component while the fixed-order SDP node component remains near $5.0 times 10^(-4)$ on the skewed quartic across $M = 10, 20, 40$. On the 1D skewed quartic target, certified width contracts from $0.0207$ ($M = 10$, $0.47$ s) to $0.0056$ ($M = 40$, $[+0.5636, +0.5692]$ around reference $+0.5665$, $1.23$ s). On the 1D moderate bimodal target, $M = 40$ certifies $log Z in [+1.9565, +1.9733]$ (width $0.0167$) in $2.09$ s. Comparing uniform and greedy adaptive grids at equal $M = 20$ (`exp5_certified_logz.csv`), uniform grids are slightly tighter on both 1D targets ($0.01061$ vs $0.01136$ on the skewed quartic; $0.0318$ vs $0.0348$ on the moderate bimodal target).

On the 10.9-nat deep bimodal barrier (where $EE[x]$ has width $1.455$), adaptive Dual-SOS TI ($M = 30$) certifies $log Z in [+9.7068, +10.3054]$ (width $0.5985$ around $+10.0543$) in $3.86$ s because the TI integrand $EE_(p_beta)[V]$ is nearly mode-symmetric, so unresolved mode weights barely affect it; $0.440$ of the $0.599$ width comes from SDP node width rather than discretization. In 2D, adaptive TI ($M = 16$) certifies the coupled quartic to $[+2.0115, +2.1539]$ (width $0.1423$) in $6.44$ s and 2D Bayesian logistic regression ($r = 5$) to $[-3.7955, -3.6508]$ around reference $-3.7216$ (width $0.1446$) in $9.56$ s.

== Experiment 6: Unbounded $RR^d$ Student-$t$ Posteriors

We evaluate Proposition 2 on three unbounded heavy-tailed posteriors over $RR^d$ without domain truncation, comparing against closed-form analytical Student-$t$ moments and 80-node Gauss-Legendre quadrature (all 13 rows are conditional on the 2-ULP `libm`/NumPy bound for $delta_W$):
1. *1D Shifted Student-$t_3(0.7, 1.2)$ on $RR$* ($s = 2.0$, $alpha = 2$).
2. *1D Unbounded Bimodal Student-$t_3$ Mixture on $RR$:* $0.6 t_3(-2.0, 0.8) + 0.4 t_3(+2.5, 0.9)$ ($s = 3.0$, $alpha = 2$).
3. *2D Coupled Unbounded Student-$t_3$ Posterior on $RR^2$:* $pi(u_1, u_2) prop (1 + (u_1 - 0.5)^2 \/ 3)^(-2) (1 + (u_2 + 0.4)^2 \/ 3)^(-2) exp(0.6 h(u_1) h(u_2))$ with $h(u) = u \/ sqrt(1 + u^2)$ ($s = 2.0$, $alpha = (2, 2)$).

#figure(
  include "../results/tables/tab6_unbounded_student_t.typ",
  caption: [Unbounded $RR^d$ certification via boundary-weighted rational compactification (Proposition 2; intervals outward-rounded to 4 decimals, conditional on the 2-ULP `libm`/NumPy bound for $delta_W$; `Truth` denotes analytical or quadrature reference values). All 13 configurations contain the reference.],
) <tab:unbounded>

As shown in @tab:unbounded, Chebyshev-basis interval evaluation certifies $delta_W = 0.0142$ at degree $8$ on the 1D Student-$t_3(0.7, 1.2)$ target, enclosing both raw unbounded moments: $EE[U] in [+0.6440, +0.7552]$ (width $0.1111$ around analytical mean $+0.7000$, $0.09$ s) and $EE[U^2] in [+4.6083, +5.0262]$ (width $0.4178$ around $+4.8100$, $0.08$ s). On the 1D unbounded bimodal Student-$t_3$ mixture at degree $10$ ($r = 12$), monomial separate-ratio certification encloses $EE[X] in [-0.4091, +0.3187]$ ($0.15$ s) and raw $EE[U] in [-2.3866, +2.4184]$ around $-0.2000$ ($0.36$ s), a wide bound spanning both modes at $-2.0$ and $+2.5$. Raising the surrogate degree in the monomial basis from $10$ to $14$ ($r = 14$) halves $delta_W$ ($0.1755$ to $0.0896$) yet widens both enclosures ($EE[X]$: $0.7277$ to $0.8090$; $EE[U]$: $4.8049$ to $6.1854$), indicating monomial-basis ill-conditioning at degree-28 moments. On the 2D coupled Student-$t_3$ posterior ($d_(hat(W)) = 8$, $r = 6$), Chebyshev-basis interval evaluation gives $delta_W = 0.0640$ on a $64 times 64$ grid, enclosing $EE[X_1] in [-0.0586, +0.2758]$ ($1.43$ s) and raw $EE[U_1] in [-0.4415, +1.0616]$ around reference $+0.4065$ ($2.68$ s).

=== Chebyshev Moment Basis and Charnes-Cooper Fractional Certification

Replacing the monomial moment basis with the Chebyshev basis and replacing separate numerator/denominator division with the Charnes-Cooper fractional SDP (@eq:charnes-cooper) resolves both the high-degree conditioning blowup and ratio inflation (@tab:cheb_cc).

#figure(
  include "../results/tables/tab9_cheb_charnes_cooper.typ",
  caption: [Chebyshev moment/SOS basis and Charnes-Cooper fractional SDP vs. monomial separate-ratio certification on Experiment 6 unbounded Student-$t_3$ targets (`exp_tier1_cheb_charnes_cooper.csv`, `n_subdiv = 256`; outward-rounded to 4 decimals). All enclosures contain the analytical or quadrature reference.],
) <tab:cheb_cc>

On the 1D shifted Student-$t_3(0.7, 1.2)$ target at degree $8$ ($r = 10$), Charnes-Cooper tightens raw $EE[U]$ from $0.1111$ to $0.0955$ ($[+0.6511, +0.7467]$, $1.16 times$ tighter, residual $7.7 times 10^(-9)$ vs $7.0 times 10^(-6)$). On the 1D bimodal Student-$t_3$ mixture, whereas the monomial basis degrades catastrophically as degree grows from $10 -> 14 -> 16$ ($EE[X]$ residual $1.3 times 10^(-7) -> 5.1 times 10^(-3) -> 2.2 times 10^(-1)$; $EE[U]$ width $4.87 -> 6.24 -> 6.57$), the Chebyshev + Charnes-Cooper formulation maintains exact dyadic residuals $<= 1.3 times 10^(-6)$ and contracts monotonically: $EE[X]$ width drops from $0.6285 -> 0.3634 -> 0.3044$ ($4.31 times$ tighter than monomial at degree 16) and raw $EE[U]$ drops from $3.3522 -> 1.7548 -> 1.4268$ ($[-0.8910, +0.5360]$, $4.60 times$ tighter, cleanly excluding both modes at $-2.0$ and $+2.5$) in $0.51$ s.

= Discussion and Limitations

The main practical boundary of the method is mapped quantitatively in @tab:grid: on low-dimensional ($d <= 2$) and treewidth-1 chain targets, validated adaptive Taylor quadrature and rigorous transfer-matrix integration produce tighter enclosures faster than moment-SDP relaxations. Stein-SOS is best viewed as a $Z$-free algebraic moment method with independently replayable rational dual certificates, whose crossover advantage emerges on non-separable moderate-dimensional or loopy sparse models (such as the $d = 9$ coupled grid) where general box quadrature faces exponential $O(h^(-d))$ growth.

Second, Proposition 2 removes domain truncation only when the rational pull-back has the product Jacobi form @eq:weighted-dens with smooth bounded $W$ on $[-1, 1]^d$, such as univariate Student-$t$ mixtures and smoothly coupled products of Student-$t$ marginals. Polynomial tails alone (such as isotropic multivariate $t_nu$) do not take this product form, and Gaussian-type super-quadratic tails induce $W(x) -> -infinity$ as $|x_i| -> 1^-$, so $delta_W = infinity$ for any polynomial surrogate. Certifying such targets requires a tail-matched bijection or compact box truncation $[-R, R]^d$ with analytic tail bounds.

Third, without correlative sparsity, PSD block size grows as $binom(d + r, r)$, limiting dense Stein-SOS to $d <= 4$ at moderate $r$. When modes are separated by deep barriers ($Delta V >= 10$), unpartitioned low-degree polynomials cannot resolve exponentially small saddle density $O(e^(-Delta V))$, requiring saddle-hyperplane basin partitioning (@tab:basin) or higher relaxation order.

Fourth, in the monomial basis, raising the surrogate degree $d_(hat(V))$ increases $r_0 >= ceil((d_(hat(V)) + 1) \/ 2)$ and degrades SDP conditioning; switching to the Chebyshev moment basis and Charnes-Cooper fractional formulation resolves this in 1D (@tab:cheb_cc), and extending the Chebyshev basis to higher-dimensional sparse cliques is a direct engineering next step. Finally, non-polynomial bounds depend on a $2$-ULP `libm`/NumPy accuracy assumption (which can vary across SIMD vector kernels) for $delta_V$ and $delta_W$; replacing those kernels with validated multi-precision arithmetic such as `MPFI` or `Arb` would remove this assumption.

= Conclusion

Combining boundary-vanishing first-order Stein moment equations with the Lasserre Moment-SOS hierarchy yields a sampling-free method for certified bounds on posterior expectations and normalizing constants. Using factored PSD Gram matrices and dyadic rational dual SOS verification (accelerated by surjective Stein inversion, lower-triangular Cholesky factors, and post-factorization multiplier re-solves), basin-partitioned mixture certification for deep barriers, chordal-clique sparsity on chains and loopy $3 times 3$ grids, Chebyshev-basis non-polynomial transfer, Dual-SOS thermodynamic integration, and Chebyshev Charnes-Cooper fractional SDPs for unbounded Student-$t$ moments, the method encloses posterior expectations, $log Z$, and raw unbounded moments across all benchmarks with every certified interval containing its numerical or analytical reference value.

= AI Assistance Disclosure

Portions of the software implementation, experimental harness, and manuscript drafting were developed with assistance from Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs were checked by reading, and all verification tests and reported experimental results were checked against numerical quadrature, closed-form analytical moments, and exact rational dual certificates.
