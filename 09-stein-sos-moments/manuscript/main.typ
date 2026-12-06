#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Sampling-Free Certified Global Posterior Inference via Stein-Constrained Lasserre Moment-SOS Hierarchies",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Standard Bayesian inference algorithms, including Markov chain Monte Carlo (MCMC), Hamiltonian Monte Carlo (HMC/NUTS), and variational inference (VI), do not provide deterministic, finite-time global containment certificates for posterior expectations or normalizing constants. On multimodal targets separated by low-density barriers, local samplers can remain trapped in a single basin while standard diagnostics indicate convergence. We develop a sampling-free framework that encloses posterior expectations $EE_p[f(X)]$ and log normalizing constants $log Z$ of unnormalized Gibbs densities $p(x) prop exp(V(x))$ on compact semi-algebraic domains $K = [-1, 1]^d$, as well as heavy-tailed posteriors on all of $RR^d$ admitting a product Jacobi compactification, by coupling boundary-vanishing first-order Stein moment identities with the Lasserre Moment-SOS semidefinite programming (SDP) hierarchy. Because the normal component of test fields $(1 - x_i^2) x^beta e_i$ vanishes on the faces $x_i = plus.minus 1$ of $partial K$, integration by parts eliminates boundary integrals and yields exact linear moment equations independent of $Z$. We establish: (1) soundness and measure-theoretic uniqueness of the boundary-vanishing Stein identities; (2) monotonicity, strict feasibility, strong duality, and asymptotic exactness of the Stein-Lasserre SDP hierarchy; (3) an a posteriori verified dual sum-of-squares (SOS) certificate verified in exact dyadic rational arithmetic with factored PSD Gram matrices and outward binary64 rounding, valid regardless of solver tolerances; (4) chordal-clique correlative sparsity decomposition scaling to $d = 10$ with constant maximal PSD block size; (5) a sharp Radon-Nikodym transfer bound $op("osc")(f) tanh(delta_V \/ 2)$ via Chebyshev-basis interval enclosures $delta_V$; (6) sampling-free certified $log Z$ bounds via monotone-envelope Dual-SOS thermodynamic integration with exact $plus.minus delta_V$ transfer; and (7) zero-truncation certification of raw unbounded moments on $RR^d$ for heavy-tailed Student-$t$ posteriors via a boundary-weighted Stein operator and rational compactification. Across 113 certified bounds spanning multimodal quartic densities, Bayesian logistic regression, 10-dimensional Markov chains, normalizing constants, and unbounded Student-$t$ posteriors, the method achieves zero containment violations against high-precision numerical quadrature and closed-form moments while exposing multimodal trapping where NUTS fails with $hat(R) = 1.000$.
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
from an unnormalized log-density $V : K -> RR$ is the central numerical problem of Bayesian statistics. When $V$ is non-concave, the posterior exhibits multiple modes, ridges, or strong skew, creating a fundamental certification gap across existing inference paradigms.

Markov chain Monte Carlo methods, and especially the No-U-Turn Sampler (NUTS) @hoffman2014no, are asymptotically exact under ergodicity, yet offer no finite-time global containment guarantee. When modes are separated by deep low-density barriers, chains initialized in one basin can mix well locally and report $hat(R) approx 1.00$ while missing substantial probability mass elsewhere. Variational inference @blei2017variational trades sampling for optimization, but returns biased, mode-seeking point estimates without rigorous error bounds on posterior moments. Computational Stein methods @gorham2015measuring @liu2016kernelized @oates2017control @anastasiou2023stein exploit the score $nabla V$ without knowing $Z$, yet remain sample-based: a finite sample that misses a mode cannot produce a global deterministic interval enclosing $EE_p[f(X)]$. Validated interval and Taylor-model quadrature @makino2003taylor @moore2009introduction @tucker2011validated provide rigorous enclosures on compact boxes, but suffer from exponential $O(h^(-d))$ box proliferation unless the integrand is additively separable.

This paper bridges Stein's method @stein1972bound @ley2017stein and the Lasserre Moment-SOS hierarchy @lasserre2001global @lasserre2002bounds @parrilo2003semidefinite @henrion2020moment to obtain sampling-free, globally certified bounds on posterior expectations over compact semi-algebraic domains, taking $K = [-1, 1]^d$ as the canonical domain. Related moment-SDP bounds have been developed for stationary distributions of polynomial stochastic differential equations and chemical master equations on unbounded spaces @kuntz2016bounding @fantuzzi2016bounds @ghusinga2017exact @dowdy2018bounds @kuntz2021stationary. Those formulations rely on second-order Fokker-Planck generators that double the polynomial degree and require growth conditions at infinity. By contrast, Bayesian posteriors on compact domains admit *first-order* boundary-vanishing Stein identities requiring only $nabla V$. This cuts the degree overhead in half, guarantees strict interior feasibility (Slater's condition) at every relaxation order, and pairs naturally with verified dual SOS rounding @jansson2008rigorous @roux2018validating and interval-certified non-polynomial transfer.

Our contributions are sevenfold:
1. *Characterization (Theorem 1):* We prove that the boundary-vanishing first-order Stein moment equations $EE_p[cal(T)_i(x^beta)] = 0$ are both sound and uniquely characterizing on $K = [-1, 1]^d$, ruling out spurious boundary mass on $partial K$.
2. *Convergent Hierarchy (Theorem 2):* We establish monotonicity, strict primal feasibility, zero duality gap, and asymptotic exactness of the Stein-Lasserre moment SDP hierarchy.
3. *A Posteriori Verified Dual SOS Certificates (Theorem 3):* We show how to extract factored PSD Gram matrices $Q_ell = B_ell B_ell^top$ from any numerical conic solver and deduct the exact rational monomial $ell_1$ polynomial residual $norm(r)_1$ with outward binary64 rounding, yielding unconditionally valid, independently replayable bounds independent of solver tolerances.
4. *Chordal-Clique Sparsity (Theorem 4):* We extend the hierarchy via Lasserre-Waki correlative sparsity @lasserre2006convergent @waki2006sums @magron2023sparse, reducing the maximal PSD block size on $d = 10$ Markov chains at $r = 4$ from $1001 times 1001$ to $15 times 15$ while retaining verified dual SOS certificates.
5. *Certified Non-Polynomial Transfer (Theorem 5):* For smooth non-polynomial log-densities approximated by a polynomial surrogate $hat(V)$ with outward-rounded Chebyshev-basis interval sup-norm bound $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$, we prove the sharp transfer inequality $|EE_p[f] - EE_(hat(p))[f]| <= op("osc")(f) tanh(delta_V \/ 2)$.
6. *Sampling-Free Certified $log Z$ (Proposition 1):* Coupling Theorem 3 with monotone-envelope Riemann thermodynamic integration yields unconditionally certified enclosures $[underline(log Z), overline(log Z)]$ with exact $plus.minus delta_V$ transfer for non-polynomial potentials.
7. *Zero-Truncation Unbounded $RR^d$ Certification (Proposition 2):* Extending Theorem 1 to Jacobi boundary weights $product_i (1 - x_i^2)^(alpha_i)$ ($alpha_i > -1$) under the rational compactification $u_i = s x_i \/ (1 - x_i^2)$ certifies raw unbounded moments $EE_pi[U_i]$ and $EE_pi[U_i^2]$ on all of $RR^d$ for heavy-tailed Student-$t$ posteriors without domain truncation.

= Methodology and Theoretical Guarantees

Let $K = [-1, 1]^d$, let $NN_0^d$ denote $d$-dimensional multi-indices, and let $|alpha| = sum_(i=1)^d alpha_i$. For a degree $r >= 1$, let $bold(v)_r(x) in RR^(s(r))$ be the monomial basis of degree at most $r$, where $s(r) = binom(d + r, r)$. Given a truncated moment sequence $m = (m_alpha)_(|alpha| <= 2r) in RR^(s(2r))$, the *moment matrix* $M_r(m) in SS^(s(r))$ has entries $(M_r(m))_(alpha, beta) = m_(alpha + beta)$, and for each defining polynomial $g_i(x) = 1 - x_i^2$, the *localizing matrix* $M_(r-1)(g_i m) in SS^(s(r-1))$ has entries $(M_(r-1)(g_i m))_(alpha, beta) = m_(alpha + beta) - m_(alpha + beta + 2 e_i)$.

== Boundary-Vanishing Stein Moment Identities

For a polynomial log-density $V in RR[x]$ of degree $d_V$ defining $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$, define for each coordinate $i in {1, dots, d}$ and multi-index $beta in NN_0^d$ the boundary-vanishing test polynomial $u_(i, beta)(x) = (1 - x_i^2) x^beta$ and its first-order Stein image
$ cal(T)_i(x^beta) := partial_i ((1 - x_i^2) x^beta) + (1 - x_i^2) x^beta partial_i V(x) in RR[x]. $ <eq:stein>
Note that $deg(cal(T)_i(x^beta)) <= |beta| + d_V + 1$.

#theorem(title: "Exactness and Uniqueness of Boundary-Vanishing Stein Identities")[
  Let $p(x) = Z^(-1) exp(V(x))$ on $K = [-1, 1]^d$ with $V in RR[x]$.
  1. *Soundness:* $EE_p[cal(T)_i(x^beta)] = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$.
  2. *Uniqueness:* Conversely, if $mu$ is any Borel probability measure supported on $K$ satisfying $integral_K cal(T)_i(x^beta) dif mu(x) = 0$ for all $i in {1, dots, d}$ and all $beta in NN_0^d$, then $mu = p(x) dif x$.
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

For a polynomial observable $f(x) = sum_(|alpha| <= 2r) c_alpha x^alpha$ and relaxation order $r >= r_0 := max(ceil(deg(f) \/ 2), ceil((d_V + 1) \/ 2))$, collect all Stein identities $cal(T)_i(x^beta)$ with $|beta| <= 2r - 2 - deg(partial_i V)$ (taking $deg(0) := 0$, so $|beta| <= 2r - 2$ when $partial_i V equiv 0$, which still exhausts all test monomials as $r -> infinity$) into the linear system $A_r m = 0$. The primal order-$r$ Stein-Lasserre SDP for the lower bound is
$ underline(rho)_r(f) = inf_(m in RR^(s(2r))) { c^top m : m_0 = 1, A_r m = 0, M_r(m) succ.eq 0, M_(r-1)((1 - x_i^2) m) succ.eq 0 space forall i = 1, dots, d }, $ <eq:primal>
with the upper bound given by $overline(rho)_r(f) = -underline(rho)_r(-f)$. The Lagrangian dual of @eq:primal maximizes $gamma in RR$ over $lambda in RR^(K_r)$ and PSD Gram matrices $Q_0 in SS_+^(s(r))$, $Q_1, dots, Q_d in SS_+^(s(r-1))$ subject to the polynomial identity
$ f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) = bold(v)_r(x)^top Q_0 bold(v)_r(x) + sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x). $ <eq:dual>

#theorem(title: "Monotonicity, Strong Duality, and Global Convergence")[
  For every $f in RR[x]$ and every relaxation order $r >= r_0$:
  1. *Nested Enclosures:* $underline(rho)_r(f) <= underline(rho)_(r+1)(f) <= EE_p[f(X)] <= overline(rho)_(r+1)(f) <= overline(rho)_r(f)$.
  2. *Strong Duality:* Slater's condition holds strictly for @eq:primal at every $r >= r_0$, so strong duality holds with zero duality gap.
  3. *Asymptotic Exactness:* $lim_(r -> infinity) underline(rho)_r(f) = lim_(r -> infinity) overline(rho)_r(f) = EE_p[f(X)]$.
]

#proof[
  *(1) Nested Enclosures.* The true moment vector $m^*$ of $p$ satisfies $m_0^* = 1$, $A_r m^* = 0$ by Theorem 1, and $q^top M_r(m^*) q = integral_K q(x)^2 p(x) dif x >= 0$ (and similarly for each localizing matrix). Hence $m^*$ is feasible at every $r$, giving $underline(rho)_r(f) <= EE_p[f(X)] <= overline(rho)_r(f)$. Restricting any feasible vector of order $r + 1$ to degree $<= 2r$ preserves all order-$r$ constraints, giving monotonicity.

  *(2) Strong Duality.* Because $p(x) > 0$ on $(-1, 1)^d$ and a nonzero polynomial vanishes only on a set of Lebesgue measure zero, we have $q^top M_r(m^*) q = integral_K q(x)^2 p(x) dif x > 0$ and $q^top M_(r-1)((1 - x_i^2) m^*) q = integral_K (1 - x_i^2) q(x)^2 p(x) dif x > 0$ for all $q != 0$. Thus $m^*$ is strictly feasible in the affine subspace ${m : m_0 = 1, A_r m = 0}$, so Slater's condition holds @boyd2004convex and the duality gap is zero.

  *(3) Asymptotic Exactness.* For any feasible $m^((r))$ at order $r$, the diagonal entries of $M_(r-1)((1 - x_i^2) m^((r))) succ.eq 0$ imply $m_(2 alpha)^((r)) <= m_0^((r)) = 1$, and Cauchy-Schwarz on $M_r(m^((r))) succ.eq 0$ gives $|m_alpha^((r))| <= 1$ for every $|alpha| <= 2r$. Embedding each optimal $m^((r))$ into $[-1, 1]^(NN_0^d)$ by zero-padding and applying Tychonoff's theorem yields a subsequential coordinatewise limit $m^((infinity))$ with $m_0^((infinity)) = 1$, $M_r(m^((infinity))) succ.eq 0$, $M_(r-1)((1 - x_i^2) m^((infinity))) succ.eq 0$, and $A_r m^((infinity)) = 0$ for all $r >= r_0$. Because $sum_(i=1)^d (1 - x_i^2) = d - norm(x)_2^2$ satisfies Putinar's Archimedean condition @putinar1993positive, $m^((infinity))$ is represented by a unique Borel probability measure $mu$ on $K$. Since $mu$ satisfies all Stein identities of Theorem 1, $mu = p(x) dif x$, so $lim_(r -> infinity) underline(rho)_r(f) = c^top m^((infinity)) = EE_p[f(X)]$.
]

== A Posteriori Verified Dual SOS Certificates

Floating-point conic solvers @goulart2024clarabel terminate with small primal and dual residuals. Primal optima can therefore slightly overshoot the true expectation if constraints are violated by solver tolerance. Following verified-SDP certification @jansson2008rigorous @roux2018validating, we certify every bound directly from the dual variables.

#theorem(title: "A Posteriori Verified Dual SOS Certificate")[
  Let $(gamma, lambda, {Q_ell}_(ell=0)^d)$ be any candidate dual tuple returned by an arbitrary numerical solver, where each $Q_ell$ has been symmetrized and projected onto the PSD cone ($lambda_min(Q_ell) >= 0$). Define the monomial-basis polynomial residual
  $ r(x) := f(x) - gamma - sum_(k=1)^(K_r) lambda_k cal(T)_k(x) - bold(v)_r(x)^top Q_0 bold(v)_r(x) - sum_(i=1)^d (1 - x_i^2) bold(v)_(r-1)(x)^top Q_i bold(v)_(r-1)(x) = sum_(|alpha| <= 2r) r_alpha x^alpha. $ <eq:residual>
  Then, unconditionally and independently of solver convergence or primal feasibility,
  $ gamma - norm(r)_1 <= EE_p[f(X)], quad norm(r)_1 := sum_(|alpha| <= 2r) |r_alpha|. $ <eq:cert>
]

#proof[
  Since $Q_ell succ.eq 0$ and $1 - x_i^2 >= 0$ on $K = [-1, 1]^d$, the SOS terms in @eq:residual are pointwise nonnegative on $K$. Rearranging @eq:residual gives
  $ f(x) >= gamma + sum_(k=1)^(K_r) lambda_k cal(T)_k(x) + r(x) quad forall x in K. $
  Taking expectations under $p$ annihilates $sum_k lambda_k cal(T)_k(x)$ by Theorem 1. Finally, because $|x^alpha| <= 1$ for all $x in [-1, 1]^d$, we have $|EE_p[r(X)]| <= sup_(x in K) |r(x)| <= sum_alpha |r_alpha| = norm(r)_1$, yielding @eq:cert.
]

In numerical execution, floating-point eigendecomposition reconstruction and round-to-nearest residual assembly can introduce tiny negative principal minors or absorb small residuals into large offsets. To eliminate these defects, our verifier extracts a binary64 factor matrix $B_ell := U op("diag")(sqrt(max(mu, 0)))$ from each symmetrized dual block and defines the certificate Gram matrix as the *exact* product $Q_ell := B_ell B_ell^top$, which satisfies $v^top Q_ell v = norm(B_ell^top v)_2^2 >= 0$ identically in exact arithmetic. It validates every Stein index $(i, beta) in {1, dots, d} times NN_0^d$, reconstructs every Stein polynomial $cal(T)_k(x)$ directly from the original input $(V, alpha)$ with zero coefficient pruning, accumulates every monomial coefficient of $r(x)$, $norm(r)_1$, and $gamma - norm(r)_1$ in exact dyadic rational arithmetic, and rounds the resulting lower and upper endpoints strictly outward to binary64. For Experiment 1, the candidate multipliers $(gamma, lambda)$ and Gram factors ${B_ell}$ are persisted (`results/data/certificates_exp1.npz`) so an independent checker can replay every certificate.

== Correlative Sparsity and Chordal Clique Decomposition

Dense Lasserre SDPs scale as $s(r) = binom(d + r, r)$, which becomes intractable beyond moderate dimension. Many Bayesian models, however, have sparse interaction graphs (chains, grids, hierarchical factor graphs). Let $G_V = ([d], E_V)$ be the *correlative sparsity graph* of $V(x)$, containing edge $(i, j)$ whenever $x_i$ and $x_j$ co-occur in a monomial of $V$.

#theorem(title: "Correlative Sparsity and Chordal Clique Factorization")[
  Let $G_V$ be the correlative sparsity graph of $V(x)$ on $K = [-1, 1]^d$.
  1. *Connected-Component Factorization:* If $G_V$ decomposes into connected components $C_1, dots, C_M$, then $p(x) = product_(m=1)^M p_m(x_(C_m))$ factors exactly. For any additive observable $f(x) = sum_(m=1)^M f_m(x_(C_m))$, solving $M$ independent order-$r$ Stein-Lasserre SDPs of block sizes $binom(|C_m| + r, r)$ yields the exact same finite-order optimum as the global dense order-$r$ SDP.
  2. *Chordal Clique Sparsity:* If $G_V$ is connected and admits a chordal extension with maximal cliques $I_1, dots, I_p$ satisfying the running intersection property @lasserre2006convergent @waki2006sums, restrict the moment variables to $cal(A)_"sparse" = union_(k=1)^p {alpha : op("supp")(alpha) subset.eq I_k, |alpha| <= 2r}$, impose clique PSD blocks $M_r(m; I_k) succ.eq 0$ and $M_(r-1)((1 - x_i^2) m; I_k) succ.eq 0$ ($i in I_k$), and enforce all Stein identities $cal(T)_i(x^beta)$ whose monomials lie in $cal(A)_"sparse"$. Then for any objective $f$ whose monomials each lie in $cal(A)_"sparse"$ (i.e., are supported on at least one clique $I_k$), every finite-$r$ primal and dual SOS bound (Theorem 3) remains unconditionally valid, while reducing the maximal PSD block size from $binom(d + r, r)$ to $max_k binom(|I_k| + r, r)$.
]

#proof[
  *(1)* When $G_V$ has no edges between components, $V(x) = sum_m V_m(x_(C_m))$ and $exp(V(x)) = product_m exp(V_m(x_(C_m)))$ on $K = product_m [-1, 1]^(|C_m|)$, so $p$ is a product measure. Restricting any globally feasible order-$r$ moment vector $m$ to each component $C_j$ produces feasible component moment vectors $m^((j))$, showing the sum of component optima is a lower bound on the dense optimum. Conversely, given any truncated feasible component moment vectors $m^((1)), dots, m^((M))$ of order $r$, define the lifted global moment vector $m_alpha := product_(j=1)^M m^((j))_(alpha | C_j)$ for $|alpha| <= 2r$. Then $m_0 = 1$, the global moment matrix $M_r(m)$ is a principal submatrix of the Kronecker product $times.o.big_(j=1)^M M_r(m^((j))) succ.eq 0$, and for $i in C_k$ the localizing matrix $M_(r-1)((1 - x_i^2) m)$ is a principal submatrix of $M_(r-1)((1 - x_i^2) m^((k))) times.o times.o.big_(j != k) M_(r-1)(m^((j))) succ.eq 0$. Moreover, each global Stein equation for $i in C_k$ factors into a valid component Stein identity on $C_k$ multiplied by the product of moments on the remaining components, so it vanishes identically. Thus $m$ is globally feasible with the same additive objective, establishing equality of finite-order SDP optima.

  *(2)* Every clique moment matrix $M_r(m; I_k)$ is a principal submatrix of $M_r(m)$, and every retained Stein equation is a subset of the exact identities from Theorem 1. Therefore the true moment vector restricted to $cal(A)_"sparse"$ is feasible for the sparse SDP, and every eligible objective is well-defined on $cal(A)_"sparse"$. In the dual, the sparse SOS polynomial is a sum of nonnegative clique SOS forms, so Theorem 3 applies verbatim on $cal(A)_"sparse"$. Note that Part 2 establishes finite-order containment for eligible objectives without claiming sparse uniqueness or asymptotic exactness on connected graphs.
]

Notice a crucial detail for sparse chains $I_k = {k, k + 1}$: for an interior variable $i$, the partial derivative $partial_i V(x) = v_i'(x_i) + partial_i w_(i-1,i)(x_(i-1), x_i) + partial_i w_(i,i+1)(x_i, x_(i+1))$ is a *sum* of clique-supported terms. Hence any univariate test polynomial $x_i^(beta_i)$ produces a Stein image $cal(T)_i(x_i^(beta_i))$ whose monomials all lie in $cal(A)_"sparse"$, coupling neighboring cliques directly through the Stein equations without expanding the clique size.

== Certified Non-Polynomial Potential Transfer

To handle smooth non-polynomial log-densities (such as Bayesian logistic regression or Student-$t$ posteriors), we fit a polynomial surrogate $hat(V) in RR[x]$ on $K$ and certify a rigorous sup-norm bound $delta_V >= sup_(x in K) |V(x) - hat(V)(x)|$ using outward-rounded IEEE-754 interval arithmetic @moore2009introduction @makino2003taylor in first-order mean-value form over a box subdivision of $K$. To mitigate monomial-basis interval wrapping at higher surrogate degrees (where Legendre-to-monomial conversion produces large alternating coefficients), we compute the partial derivatives of $hat(V)$ and convert both $hat(V)$ and its partial derivatives to the Chebyshev basis in exact rational arithmetic before outward-rounding each Chebyshev coefficient, evaluating $T_m(B)$ via $cos(m arccos(B))$ with outward-rounded interval range reduction on $B subset.eq [-1, 1]$. Non-dyadic target parameters and elementary expressions (including `logsumexp`) are enclosed in interval arithmetic at construction; for vectorized box evaluation of $delta_V$, the elementary kernels (`exp`, `log`, `sin`, `arccos`) are widened by two IEEE-754 binary64 ULPs outward, assuming the platform `libm`/NumPy implementation is accurate within $2$ ULPs on the bounded argument ranges evaluated.

#theorem(title: "Sharp Certified Expectation Transfer for Non-Polynomial Potentials")[
  Let $V : K -> RR$ be measurable and bounded, let $hat(V) in RR[x]$ satisfy $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, and let $hat(p)(x) prop exp(hat(V)(x))$ on $K$. For any bounded observable $f : K -> [f_min, f_max]$ with oscillation $op("osc")(f) := f_max - f_min$,
  $ |EE_p[f(X)] - EE_(hat(p))[f(X)]| <= op("osc")(f) tanh(delta_V / 2) <= delta_V / 2 op("osc")(f). $ <eq:transfer>
  This bound is sharp and attained by a two-level measurable partition of $K$.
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

Combining Theorems 3 and 5 yields a certified pipeline for non-polynomial posteriors: solve the Stein-Lasserre SDP for $hat(p)$, compute the unconditionally exact rational dual SOS interval $[underline(rho)_"cert"(hat(p)), overline(rho)_"cert"(hat(p))]$, compute a provable exact rational upper bound on $op("osc")(f) tanh(delta_V \/ 2)$ (via Taylor polynomial with Lagrange remainder and upward-rounded dyadic squaring, requiring no `libm` assumption), and apply directed outward binary64 rounding to both transferred endpoints so that large-magnitude offsets cannot absorb the shift. Thus, for polynomial targets the certificates are unconditionally exact in rational arithmetic, while for non-polynomial targets the transferred interval is certified conditional on the $2$-ULP `libm`/NumPy accuracy bound stated above for computing $delta_V$ (which can be removed by substituting validated multi-precision interval arithmetic such as `MPFI` for the scalar surrogate kernels).

== Certified Normalizing Constants via Dual-SOS Thermodynamic Integration

Because the Stein identities $A_r m = 0$ are homogeneous, the SDP hierarchy certifies expectations without knowing $Z$. Coupling Theorem 3 with thermodynamic integration turns these moment enclosures into deterministic, sampling-free certificates for the log normalizing constant $log Z$.

#proposition(title: "Sampling-Free Certified log Z via Monotone-Envelope Thermodynamic Integration")[
  Consider the tempered family $p_beta(x) = Z(beta)^(-1) exp(V_0(x) + beta ell(x))$ on $K = [-1, 1]^d$ for $beta in [0, 1]$, with known $log Z(0)$ and polynomial $V_0, ell in RR[x]$. Let $0 = beta_0 < beta_1 < dots < beta_M = 1$ be any grid, let $[underline(v)_j, overline(v)_j]$ be Theorem 3 verified dual SOS enclosures for $mu(beta_j) := EE_(p_(beta_j))[ell(X)]$, and define the monotone envelopes
  $ tilde(underline(v))_j := max_(0 <= i <= j) underline(v)_i, quad tilde(overline(v))_j := min_(j <= i <= M) overline(v)_i. $
  Then, unconditionally,
  $ log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(underline(v))_j <= log Z(1) <= log Z(0) + sum_(j=0)^(M-1) (beta_(j+1) - beta_j) tilde(overline(v))_(j+1). $ <eq:ti-logz>
  Moreover, if $V$ is non-polynomial and $hat(V) = V_0 + ell in RR[x]$ satisfies $sup_(x in K) |V(x) - hat(V)(x)| <= delta_V$, then
  $ underline(log hat(Z)) - delta_V <= log Z <= overline(log hat(Z)) + delta_V. $ <eq:ti-transfer>
]

#proof[
  Differentiating $log Z(beta) = log integral_K exp(V_0(x) + beta ell(x)) dif x$ gives $(dif \/ dif beta) log Z(beta) = mu(beta)$ and $mu'(beta) = op("Var")_(p_beta)(ell(X)) >= 0$, so $mu$ is non-decreasing on $[0, 1]$. Consequently, $underline(v)_i <= mu(beta_i) <= mu(beta_j)$ for all $i <= j$ and $mu(beta_j) <= mu(beta_i) <= overline(v)_i$ for all $i >= j$, establishing $tilde(underline(v))_j <= mu(beta_j) <= tilde(overline(v))_j$. For every $beta in [beta_j, beta_(j+1)]$, monotonicity yields $tilde(underline(v))_j <= mu(beta_j) <= mu(beta) <= mu(beta_(j+1)) <= tilde(overline(v))_(j+1)$. Integrating over $[beta_j, beta_(j+1)]$ and summing from $j = 0$ to $M - 1$ gives @eq:ti-logz. For non-polynomial $V$, integrating $e^(-delta_V) e^(hat(V)(x)) <= e^(V(x)) <= e^(+delta_V) e^(hat(V)(x))$ over $K$ and taking logarithms gives $|log Z - log hat(Z)| <= delta_V$, yielding @eq:ti-transfer without incurring per-$beta$ Theorem 5 transfer inflation.
]

When $V_0 equiv 0$, $log Z(0) = d log 2$ is enclosed via an exact rational series bound on $log 2 = 2 op("atanh")(1 \/ 3)$ (requiring no `libm` assumption) and $mu(0)$ is computed in exact rational arithmetic under $op("Unif")([-1, 1]^d)$; in general, the TI verifier requires an explicit base enclosure $[underline(log Z)(0), overline(log Z)(0)]$ or exact rational $log Z(0)$ rather than an uncertified floating-point scalar. All tempered potentials $V_0 + beta ell$ and Riemann sums in @eq:ti-logz are assembled in exact rational arithmetic before outward binary64 rounding. The total width of @eq:ti-logz and @eq:ti-transfer separates into three components: (i) the Riemann discretization gap, bounded for exact monotone node values by $max_j (beta_(j+1) - beta_j) [mu(1) - mu(0)]$ and contracting at rate $O(1 \/ M)$ whenever $max_j (beta_(j+1) - beta_j) = O(1 \/ M)$ (as on uniform grids); (ii) the fixed-order SDP node width, which can remain positive as $M -> infinity$ unless $r$ is also increased; and (iii) the non-polynomial transfer $2 delta_V$. Greedy adaptive bisection splits the subinterval maximizing $(beta_(j+1) - beta_j)(tilde(overline(v))_(j+1) - tilde(underline(v))_j)$, focusing refinement where discretization and node uncertainty are largest.

== Zero-Truncation Rational Compactification on Unbounded Domains

To extend sampling-free certification from $K = [-1, 1]^d$ to unbounded posteriors $pi(u) prop exp(U(u))$ on all of $RR^d$, apply the coordinatewise rational bijection
$ u_i = psi(x_i) := (s x_i) / (1 - x_i^2), quad (dif u_i) / (dif x_i) = s (1 + x_i^2) / (1 - x_i^2)^2, quad x in (-1, 1)^d, $ <eq:ratmap>
with scale $s > 0$. Whenever the pull-back density on $(-1, 1)^d$ admits the *product Jacobi form*
$ p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x)), quad alpha_i > -1, $ <eq:weighted-dens>
with $W(x)$ smooth and bounded on the entire closed cube $[-1, 1]^d$, boundary singularities are absorbed completely into the explicit Jacobi weights. This form holds exactly for univariate Student-$t_nu$ densities and finite mixtures thereof (with $alpha = nu - 1$), as well as products of Student-$t_nu$ marginals coupled by interactions whose pull-back under @eq:ratmap extends smoothly to $[-1, 1]^d$ (such as the benchmark coupling $h(u_1) h(u_2)$ with $h(u) = u \/ sqrt(1 + u^2)$). By contrast, polynomial tail decay alone does not automatically imply @eq:weighted-dens with smooth finite $W$ on $[-1, 1]^d$ (for example, an isotropic bivariate $t_nu$ density or an oscillatory coupling $exp(sin u_1 sin u_2)$ does not factor into a product Jacobi boundary weight with smooth $W$ on all faces).

#proposition(title: "Boundary-Weighted Stein Operator and Zero-Truncation Raw Moments on R^d")[
  Let $p(x) prop (product_(i=1)^d (1 - x_i^2)^(alpha_i)) exp(W(x))$ on $K = [-1, 1]^d$ with $alpha_i > -1$ and $W in RR[x]$. Define the boundary-weighted first-order Stein operator
  $ cal(T)_i^((alpha))(x^beta) := beta_i x^(beta - e_i) - (beta_i + 2 + 2 alpha_i) x^(beta + e_i) + (1 - x_i^2) x^beta partial_i W(x) in RR[x]. $ <eq:weighted-stein>
  Then:
  1. *Exact Preservation:* $EE_p[cal(T)_i^((alpha))(x^beta)] = 0$ for all $i$ and $beta$, and Theorems 1 through 5 hold verbatim (with the Jacobi factor canceling in the Radon-Nikodym derivative of Theorem 5 when $W$ is approximated by $hat(W)$ with sup-norm error $delta_W$).
  2. *Zero-Truncation Raw Unbounded Moments:* Under @eq:ratmap and @eq:weighted-dens, whenever $alpha_i - k > -1$ for $k in {1, 2}$, the raw unbounded moment on all of $RR^d$ satisfies the exact polynomial ratio identity
  $ EE_pi[U_i^k] = (EE_(tilde(p))[(s X_i)^k]) / (EE_(tilde(p))[(1 - X_i^2)^k]), $ <eq:raw-ratio>
  where $tilde(p)$ has the same smooth log-potential $W(x)$ and shifted boundary weight $tilde(alpha)_i = alpha_i - k > -1$ on coordinate $i$.
]

#proof[
  *(1)* Because $partial_i ((1 - x_i^2)^(alpha_i + 1) x^beta exp(W(x))) = (1 - x_i^2)^(alpha_i) cal(T)_i^((alpha))(x^beta) exp(W(x))$ and $(1 - x_i^2)^(alpha_i + 1)$ vanishes at $x_i = plus.minus 1$ whenever $alpha_i > -1$, integration by parts eliminates all boundary terms. For uniqueness, the odd-power test $q_k(x) = x_i^(2k+1)$ excludes face mass via $-2(1 + alpha_i) != 0$ for all $alpha_i > -1$ (including negative admissible exponents $alpha_i in (-1, 0)$). On the open cube $U = (-1, 1)^d$, define the locally finite Borel measure $dif nu := exp(-W(x)) (product_j (1 - x_j^2)^(-alpha_j)) dif mu(x)$; approximating $psi exp(-W) (1 - x_i^2)^(-1) product_j (1 - x_j^2)^(-alpha_j) in C_c^infinity(U)$ in the interior as in Theorem 1 and passing to the limit in the bounded-coefficient identity against $mu$ gives $integral_U partial_i psi dif nu = 0$ for all $psi in C_c^infinity(U)$, hence $mu = p(x) dif x$. Strict feasibility, dual SOS verification, sparsity, and Theorem 5 transfer carry over verbatim because $product_i (1 - x_i^2)^(alpha_i)$ cancels in $dif p \/ dif hat(p) prop exp(W - hat(W))$.
  *(2)* Substituting $u_i^k = s^k x_i^k (1 - x_i^2)^(-k)$ into $integral_(RR^d) u_i^k pi(u) dif u$ and factoring $(1 - x_i^2)^(alpha_i) = (1 - x_i^2)^(alpha_i - k) (1 - x_i^2)^k$ in the denominator integral immediately yields @eq:raw-ratio, with strictly positive denominator whenever $alpha_i - k > -1$ and $W$ is bounded.
]

Certifying both numerator and denominator of @eq:raw-ratio with Theorems 3 and 5 and applying outward-rounded interval division gives unconditionally valid bounds on $EE_pi[U_i]$ and $EE_pi[U_i^2]$ over all of $RR^d$ with zero truncation, provided the computed denominator enclosure has a verified strictly positive lower endpoint (otherwise the ratio remains unresolved and requires a higher relaxation order or finer surrogate). By contrast, under the rational map @eq:ratmap, Gaussian-type super-quadratic tails satisfy $U(psi(x)) -> -infinity$ faster than $log psi'(x) -> +infinity$ as $|x_i| -> 1^-$, so $W$ is unbounded below on $[-1, 1]^d$ and any polynomial surrogate has $delta_W = infinity$ (whereas specific maps can compactify particular exponential-tail laws, e.g., $x = tanh u$ maps $op("sech")^2 u$ to Uniform). Certifying Gaussian-type unbounded targets therefore uses compact box truncation $[-R, R]^d$ combined with analytic tail-mass bounds for bounded observables (or tail-moment bounds for unbounded observables).

= Experimental Evaluation

We implement the Stein-Lasserre engine in Python using Clarabel @goulart2024clarabel as the interior-point conic solver (tolerance $10^(-10)$) with exact dyadic rational dual verification (Theorem 3) and persist raw Experiment 1 dual multipliers and Gram factors (`results/data/certificates_exp1.npz`) for independent replay. We compare every certified enclosure against high-precision numerical reference values (adaptive quadrature `scipy.integrate.quad` with `epsabs = epsrel = 1e-13` in 1D, 80-node tensor Gauss-Legendre quadrature in 2D, and 64-node Gauss-Legendre forward-backward transfer-matrix integration for Markov chains in $d = 6, 8, 10$) and closed-form analytical Student-$t$ moments. Every interval displayed in tables and prose is strictly outward-rounded in decimal (lower endpoint rounded down, upper endpoint rounded up) and automatically verified by exact rational comparison against the exact IEEE-754 binary64 endpoints in the underlying CSV files. Across all six experiments (113 certified bounds in total), we observe *zero containment violations*.

== Experiment 1: Hierarchy Convergence and A Posteriori Dual Certification

We evaluate dense Stein-Lasserre relaxations across orders $r in {2, dots, 10}$ in 1D (with $r = 2 < r_0 = 3$ serving as an unconstrained-Stein baseline relaxation) and $r in {3, 4, 5, 6}$ in 2D on four exact polynomial posteriors on $[-1, 1]^d$:
- *1D Skewed Quartic:* $V(x) = -2 x^4 - 1.5 x^3 + 0.5 x^2 + 1.2 x$.
- *1D Bimodal (symmetric quartic barrier proxy $Delta V_"sym" = 1.76$):* $V(x) = -6 x^4 + 6.5 x^2 + 0.8 x$ (tilted modal-to-saddle drops $1.21$ and $2.39$).
- *1D Deep Bimodal (symmetric barrier proxy $Delta V_"sym" = 10.9$):* $V(x) = -36 x^4 + 39.6 x^2 + 0.5 x$ (tilted modal-to-saddle drops $10.52$ and $11.26$).
- *2D Coupled Quartic:* $V(x_1, x_2) = -3 x_1^4 + 2.5 x_1^2 + 0.6 x_1 - 3 x_2^4 + 2.5 x_2^2 - 0.5 x_2 + 1.5 x_1 x_2$.

#figure(
  image("../results/figures/fig1_convergence.svg", width: 98%),
  caption: [Certified dual SOS enclosure width versus relaxation order $r$ on 1D and 2D exact polynomial posteriors. Unimodal and moderate-barrier targets collapse geometrically, while deep-barrier $EE[x_1]$ exhibits an honest metastability plateau while $EE[x_1^2]$ tightens to $1.09 times 10^(-2)$.],
) <fig:conv>

#figure(
  include "../results/tables/tab1_convergence.typ",
  caption: [Representative certified bounds from Experiment 1 (outward-rounded to 5 decimals). Every selected dual SOS residual $norm(r)_1$ is below $5.0 times 10^(-8)$ (full 50-row Experiment 1 range: $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$), every factored Gram matrix satisfies $Q_ell = B_ell B_ell^top succ.eq 0$ in exact arithmetic, and every enclosure contains the high-precision quadrature reference.],
) <tab:conv>

@fig:conv and @tab:conv reveal two distinct regimes. On the unimodal skewed quartic posterior, the certified width for $EE[x]$ collapses by more than four orders of magnitude from $4.18 times 10^(-1)$ at $r = 3$ to $3.10 times 10^(-5)$ at $r = 10$ (`[0.11346, 0.11350]` around reference $0.11348$) in $0.030$ seconds. On the moderate asymmetric double-well (symmetric barrier proxy $Delta V_"sym" approx 1.76$, tilted drops $1.21$ and $2.39$), the width contracts from $1.01$ at $r = 4$ to $6.62 times 10^(-3)$ at $r = 10$ (`[0.31904, 0.32567]`) in $0.049$ seconds. On the deep double-well ($Delta V_"sym" approx 10.9$, tilted drops $10.52$ and $11.26$), the relative saddle-to-mode density ratio is $exp(-10.9) approx 1.8 times 10^(-5)$, so low-degree polynomials cannot separate the two modes' relative weights; Stein-SOS honestly reports `[-0.7241, +0.7313]` for $EE[x]$ while still certifying $EE[x^2]$ to width $1.09 times 10^(-2)$ (`[0.53084, 0.54173]` around reference $0.53795$). On the 2D coupled quartic posterior, $r = 6$ certifies $EE[x_1]$ to width $0.111$ (`[0.07307, 0.18375]`) and $EE[x_1^2]$ to width $0.021$ in $1.5$ to $1.8$ seconds. Across the Table 1 selection, dual SOS residuals $norm(r)_1$ lie between $5.9 times 10^(-10)$ and $5.0 times 10^(-8)$ (and across all 50 rows of Experiment 1, between $1.13 times 10^(-11)$ and $3.15 times 10^(-6)$, with four high-order deep-barrier rows above $10^(-7)$).

== Experiment 2: Multimodal Trapping Against BlackJAX NUTS and Adaptive SMC

We compare Stein-SOS against 4-chain BlackJAX NUTS (800 warmup and 1500 posterior draws per chain on the unconstrained map $x = tanh(u)$ using the exact overflow-free log-Jacobian $log op("sech")^2 u = 2(log 2 - |u| - log(1 + e^(-2|u|)))$) under both local initialization near the negative mode and diffuse initialization, reporting 95% Monte Carlo intervals using split-ESS and between-chain standard errors. We also compare against BlackJAX Adaptive Tempered SMC (8 independent replicates of 512 particles, target ESS $0.75$, 5 HMC mutation steps per temperature), computing normalized-weight particle estimators per replicate and estimating uncertainty across the 8 independent runs. We test three multimodal targets: the 1D moderate bimodal target ($Delta V_"sym" = 1.76$), the 1D deep bimodal target ($Delta V_"sym" = 10.9$), and a 2D deep bimodal target with $V(x_1, x_2) = -24(x_1^2 - 0.55)^2 - 24(x_2^2 - 0.55)^2 + 0.7 x_1 - 0.5 x_2 + 4.0 x_1 x_2$, whose two dominant diagonal modes near $(-0.74, -0.74)$ and $(+0.74, +0.74)$ sit approximately $16.65$ and $16.96$ nats above the origin $(0, 0)$ (with two lower off-diagonal local maxima near $(-0.706, 0.708)$ and $(0.720, -0.718)$).

#figure(
  image("../results/figures/fig2_multimodal_trapping.svg", width: 98%),
  caption: [Comparison of high-precision quadrature reference values (dashed lines), Stein-SOS certified enclosures, BlackJAX NUTS (local and diffuse initialization, split-ESS MC intervals), and 8-replicate weighted Adaptive Tempered SMC across three multimodal targets.],
) <fig:mcmc>

#figure(
  include "../results/tables/tab2_mcmc_comparison.typ",
  caption: [Multimodal comparison on $EE[x_1]$ (all intervals outward-rounded to 4 decimals). Diffuse-initialized NUTS traps all four chains in one mode on the 1D deep bimodal target ($hat(R) = 1.000$, missing the reference by $0.4736$), and 8-replicate weighted SMC misses the 2D deep bimodal reference. Stein-SOS achieves 100% containment with zero RNG and sub-second runtime.],
) <tab:mcmc>

@fig:mcmc and @tab:mcmc highlight the practical value of deterministic certification. On the 1D moderate bimodal target (reference $+0.3225$), NUTS mixes across the barrier under both initializations ($hat(R) = 1.002$) and covers the reference, but requires $34.6$ to $52.7$ seconds and produces 95% MC intervals of width $0.084$ to $0.087$; Stein-SOS ($r = 10$) certifies `[+0.3190, +0.3257]` (width $0.0066$, $> 12 times$ tighter) in $0.05$ seconds ($> 690 times$ faster). On the 1D deep bimodal target (reference $+0.2570$), diffuse-initialized NUTS traps all four chains in the positive mode during warmup and reports `[+0.7270, +0.7343]` (absolute error $0.4736$) with $hat(R) = 1.000$, a silent false-convergence failure, while locally initialized NUTS splits across modes without mixing ($hat(R) = 9.414$). On the 2D deep bimodal target (reference $+0.1257$), both NUTS initializations fail to mix across modes ($hat(R) = 7.250$ and $7.289$, with normal-approximation intervals extending outside $[-1, 1]$), and 8-replicate weighted Adaptive SMC misses the reference (`[+0.1386, +0.1776]`, absolute error $0.0324$) in $12.49$ seconds. Stein-SOS never produces a false interval: it either pins down the global expectation tightly or explicitly exposes the metastable weight uncertainty in under a second.

== Experiment 3: Certified Non-Polynomial Transfer

We evaluate Theorem 5 on two smooth non-polynomial 2D posteriors on $[-1, 1]^2$:
1. *2D Bayesian Logistic Regression:* standard Gaussian prior with $n = 8$ binary observations, $V(x) = -1 / 2 (x_1^2 + x_2^2) - sum_(j=1)^8 log(1 + exp(-y_j w_j^top x))$.
2. *2D Student-$t$ + Trigonometric:* $V(x) = -2.0 log(1 + 1.5(x_1 - 0.25)^2 + 1.5(x_2 + 0.2)^2) + 0.8 cos(1.5 x_1) - 0.6 x_1 x_2$.

For surrogate degrees $d_(hat(V)) in {2, 4, 6}$, we fit $hat(V)$ on Chebyshev-Lobatto nodes and certify $delta_V$ via outward-rounded interval arithmetic in mean-value form on a $64 times 64$ grid (taking $55$ to $203$ milliseconds for fitting plus interval certification across all 18 rows).

#figure(
  image("../results/figures/fig3_nonpoly_transfer.svg", width: 98%),
  caption: [Decomposition of total certified width for $EE[x_1]$ into surrogate SDP width and Theorem 5 transfer inflation $2 op("osc")(f) tanh(delta_V \/ 2)$ as surrogate degree $d_(hat(V))$ increases.],
) <fig:nonpoly>

#figure(
  include "../results/tables/tab3_nonpoly_transfer.typ",
  caption: [Interval-certified non-polynomial transfer results for $EE[x_1]$ (all 18 target-degree-observable combinations achieve 100% containment; intervals outward-rounded to 4 decimals).],
) <tab:nonpoly>

As shown in @fig:nonpoly and @tab:nonpoly, the total certified width on 2D Bayesian logistic regression drops from $0.100$ at $d_(hat(V)) = 2$ to $0.0133$ at $d_(hat(V)) = 4$ ($delta_V = 5.16 times 10^(-3)$, total time $0.48$ seconds) and $9.50 times 10^(-3)$ at $d_(hat(V)) = 6$ ($delta_V = 3.34 times 10^(-3)$, `[0.3108, 0.3204]` around reference $0.3159$, total time $3.74$ seconds). On the steeper Student-$t$ trigonometric target, $delta_V$ falls by more than an order of magnitude from $0.704$ ($d_(hat(V)) = 2$) to $0.0564$ ($d_(hat(V)) = 6$), reducing total certified width from $1.353$ to $0.115$ (`[0.0907, 0.2057]` around reference $0.1488$). In both cases, Chebyshev-basis interval evaluation mitigates monomial-basis wrapping and confirms that surrogate approximation accuracy is the primary lever for non-polynomial targets.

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
  caption: [Chordal-clique scaling at $r = 4$ on skewed Markov chains ($d = 2$ to $d = 10$). Dense counts are exact analytical values $binom(d + 2r, 2r)$ and $binom(d + r, r)$; every sparse bound is verified against 64-node Gauss-Legendre transfer-matrix integration (intervals outward-rounded to 4 decimals).],
) <tab:chordal>

@fig:chordal and @tab:chordal confirm that the chordal-sparse formulation's moment count and number of PSD blocks grow linearly in $d$ at fixed order $r = 4$ while the maximal PSD block size stays constant at $15 times 15$. At $d = 10$ and $r = 4$, a dense Lasserre relaxation requires $43{,}758$ moment variables and a $1{,}001 times 1{,}001$ PSD moment matrix, which is intractable for interior-point solvers. Chordal-clique decomposition reduces the problem to $333$ moments ($131 times$ fewer) and $27$ small PSD blocks of maximal size $15 times 15$ ($66.7 times$ smaller matrix dimension), solving and certifying in exact rational arithmetic in $2.40$ seconds with a verified dual SOS residual below $4 times 10^(-7)$ and outward-rounded certified enclosure `[-0.2624, -0.1126]` around reference $-0.1978$.

== Experiment 5: Sampling-Free Certified $log Z$ via Dual-SOS Thermodynamic Integration

We evaluate Proposition 1 across five targets spanning 1D and 2D exact polynomial posteriors (from Experiment 1) and the 2D non-polynomial Bayesian logistic regression posterior (from Experiment 3, using $d_(hat(V)) = 4$ with certified $delta_V = 5.16 times 10^(-3)$). Across all 13 grid configurations, we observe *zero containment violations*, and every SDP block's minimum eigenvalue diagnostic is strictly positive (between $3.9 times 10^(-14)$ and $3.8 times 10^(-11)$).

#figure(
  image("../results/figures/fig5_certified_logz.svg", width: 92%),
  caption: [Certified $log Z$ enclosure width versus tempering grid size $M$ on 1D targets, showing $O(1 \/ M)$ contraction of the Riemann discretization gap alongside the fixed-order SDP node width.],
) <fig:logz>

#figure(
  include "../results/tables/tab5_certified_logz.typ",
  caption: [Representative sampling-free certified $log Z$ enclosures from Experiment 5 (outward-rounded to 4 decimals). All 13 configurations contain the high-precision quadrature reference, including the 10.9-nat deep bimodal barrier and non-polynomial 2D logistic regression with exact $plus.minus delta_V$ transfer.],
) <tab:logz>

@fig:logz and @tab:logz confirm $O(1 \/ M)$ contraction of the Riemann discretization component (while the fixed-order SDP node component remains near $5.0 times 10^(-4)$ on the skewed quartic across $M = 10, 20, 40$). On the 1D skewed quartic target, certified width contracts from $0.0207$ ($M = 10$, $0.47$ seconds) to $0.0056$ ($M = 40$, `[+0.5636, +0.5692]` around reference $+0.5665$, $1.23$ seconds). On the 1D moderate bimodal target, $M = 40$ certifies $log Z in [+1.9565, +1.9733]$ (width $0.0167$) in $2.09$ seconds. Notably, even on the 10.9-nat deep bimodal barrier (where $EE[x]$ has metastable width $1.455$), adaptive Dual-SOS TI ($M = 30$) certifies $log Z in [+9.7068, +10.3054]$ (width $0.5985$ around $+10.0543$) in $3.86$ seconds because $V(x)$ is dominated by its even part. In 2D, adaptive TI ($M = 16$) certifies the coupled quartic to `[+2.0115, +2.1539]` (width $0.1423$) in $6.44$ seconds and 2D Bayesian logistic regression ($r = 5$) to `[-3.7955, -3.6508]` around reference $-3.7216$ (width $0.1446$) in $9.56$ seconds.

== Experiment 6: Zero-Truncation Certification on Unbounded $RR^d$ Student-$t$ Posteriors

We evaluate Proposition 2 on three unbounded heavy-tailed posteriors over all of $RR^d$ with *zero domain truncation*, comparing against closed-form analytical Student-$t$ moments and 80-node Gauss-Legendre quadrature:
1. *1D Shifted Student-$t_3(0.7, 1.2)$ on $RR$* ($s = 2.0$, $alpha = 2$).
2. *1D Unbounded Bimodal Student-$t_3$ Mixture on $RR$:* $0.6 t_3(-2.0, 0.8) + 0.4 t_3(+2.5, 0.9)$ ($s = 3.0$, $alpha = 2$).
3. *2D Coupled Unbounded Student-$t_3$ Posterior on $RR^2$:* $pi(u_1, u_2) prop (1 + (u_1 - 0.5)^2 \/ 3)^(-2) (1 + (u_2 + 0.4)^2 \/ 3)^(-2) exp(0.6 h(u_1) h(u_2))$ with $h(u) = u \/ sqrt(1 + u^2)$ ($s = 2.0$, $alpha = (2, 2)$).

#figure(
  include "../results/tables/tab6_unbounded_student_t.typ",
  caption: [Zero-truncation unbounded $RR^d$ certification via boundary-weighted rational compactification (Proposition 2; intervals outward-rounded to 4 decimals). Every compactified moment $EE[X]$ and raw unbounded moment $EE[U], EE[U^2]$ achieves 100% containment (13/13 configurations, 0 violations).],
) <tab:unbounded>

As shown in @tab:unbounded, Chebyshev-basis interval evaluation certifies $delta_W = 0.0142$ at degree $8$ on the 1D Student-$t_3(0.7, 1.2)$ target, yielding tight zero-truncation enclosures for both raw unbounded moments: $EE[U] in [+0.6440, +0.7552]$ (width $0.1111$ around exact analytical mean $+0.7000$, $0.09$ seconds) and $EE[U^2] in [+4.6083, +5.0262]$ (width $0.4178$ around exact $+4.8100$, $0.08$ seconds). On the 1D unbounded bimodal Student-$t_3$ mixture, Proposition 2 certifies both $EE[X] in [-0.4091, +0.3187]$ ($0.15$ seconds) and raw $EE[U] in [-2.3866, +2.4184]$ around exact $-0.2000$ ($0.36$ seconds). On the 2D coupled Student-$t_3$ posterior ($d_(hat(W)) = 8$, $r = 6$), Chebyshev-basis interval evaluation certifies $delta_W = 0.0640$ on a $64 times 64$ grid, enclosing $EE[X_1] in [-0.0586, +0.2758]$ ($1.43$ seconds) and raw $EE[U_1] in [-0.4415, +1.0616]$ around reference $+0.4065$ ($2.68$ seconds).

= Discussion and Limitations

Four structural limitations define the intended scope of this method:
1. *Unbounded Domains and Tail Classes:* Proposition 2 removes domain truncation entirely for unbounded posteriors whose rational pull-back admits the product Jacobi form @eq:weighted-dens with smooth bounded $W$ on $[-1, 1]^d$ (such as univariate Student-$t$ mixtures and smoothly coupled products of Student-$t$ marginals). However, polynomial tails alone (such as isotropic multivariate $t_nu$) do not automatically take this product form, and under rational or $tanh$ compactifications Gaussian-type super-quadratic tails induce a boundary singularity $W(x) -> -infinity$ as $|x_i| -> 1^-$, causing $delta_W = infinity$ for any polynomial surrogate on $[-1, 1]^d$. Certifying such targets therefore requires either a tail-matched bijection or compact box truncation $[-R, R]^d$ combined with analytic tail-mass bounds (for bounded observables) or tail-moment bounds (for unbounded observables).
2. *Dense Dimension Scaling:* Without correlative sparsity, PSD block size grows as $binom(d + r, r)$. Dense Stein-SOS is practical for $d <= 4$ at moderate $r$, positioning the method as a Tier-1 global audit oracle and ground-truth verifier for low-dimensional or graphically sparse models rather than a drop-in replacement for HMC in dense $d = 1000$ problems.
3. *Metastability Barrier:* As Experiment 1 demonstrates, when modes are separated by extreme barriers ($Delta V >= 10$), finite-order polynomial test functions cannot resolve exponentially small saddle density $O(e^(-Delta V))$. While Stein-SOS fails *safely* by keeping the interval wide rather than returning a biased point estimate, tightening such targets requires higher $r$, piecewise-domain partitioning, or tempering.
4. *Surrogate Degree Trade-Off:* In Theorem 5 and Proposition 2, increasing the polynomial surrogate degree $d_(hat(V))$ reduces $delta_V$ rapidly, but raises the minimum relaxation order $r >= ceil((d_(hat(V)) + 1) \/ 2)$. Choosing $d_(hat(V))$ balances interval transfer width against SDP block size.

= Conclusion

Coupling boundary-vanishing first-order Stein moment identities with the Lasserre Moment-SOS hierarchy yields a sampling-free, globally certified Bayesian inference engine for posterior expectations and normalizing constants. Through exact dyadic rational dual SOS verification with factored PSD Gram matrices, chordal-clique sparsity, Chebyshev-basis non-polynomial transfer with directed outward rounding, monotone-envelope thermodynamic integration, and boundary-weighted rational compactification, the framework encloses posterior expectations, $log Z$, and raw unbounded Student-$t$ moments with zero containment violations across 113 benchmarks while exposing multimodal trapping where local MCMC samplers can fail silently.

= AI Assistance Disclosure

Portions of the software implementation, experimental harness, and manuscript drafting were developed with assistance from Gemini 4 Neon and Gemini 4 Hydrogen. All mathematical proofs, verification tests, and reported experimental results were independently checked against high-precision numerical quadrature, closed-form analytical moments, and exact rational dual certificates.
