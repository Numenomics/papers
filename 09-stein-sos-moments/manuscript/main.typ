#import "../../shared/typst/paper.typ": *

// The IEEE style parses the J. Chem. Phys. article number as an integer page.
#show bibliography: it => {
  show "p. 34109": "Art. 034109"
  it
}
#show bibliography: set text(size: 9pt)
#show bibliography: set par(leading: 0.52em)
#show: paper.with(
  title: "Stein certificates for posterior expectations on a box",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    We derive deterministic bounds on posterior expectations of polynomials when the log density is polynomial on a compact box.
    A floating-point solution of a semidefinite program can violate the equalities that justify the bound.
    We impose first-order Stein identities with boundary-vanishing tests in a moment hierarchy and check the dual Gram factors and polynomial residual in exact dyadic rational arithmetic.
    All 113 intervals contained their reference values (105 distinct nontrivial bounds), with 80 unconditional checks for the represented inputs and 33 conditional on host math errors of at most two units in the last place.
    The dense bounds converge, but the sparse construction guarantees only containment at each order and gave an interval of width $0.2282$ that straddled zero on a nine-dimensional grid.
  ],
  keywords: ("posterior expectations", "Stein identities", "moment problems", "sum-of-squares certificates"),
  bib-path: "/09-stein-sos-moments/manuscript/references.bib",
)

= Introduction

Suppose a decision depends on the sign of a posterior mean. An interval that excludes zero can settle the decision even when it gives few accurate digits. Conversely, a Monte Carlo estimate can have the wrong sign and a small standard error if the sample misses a mode. We ask when we can bound the expectation directly from the unnormalized density and how to check the resulting interval independently of the numerical optimizer.

After an affine change of coordinates, let $K = [-1,1]^d$ and write $p(x)$ for the posterior density $p(x ∣ y)$ given fixed data $y$. For polynomials $V$ and $f$, our target is
$ mu_f = EE_p[f(X)], quad p(x) = exp(V(x)) / Z, quad Z = integral_K exp(V(x)) dif x. $ <eq:target>
The endpoints bound a fixed integral. They describe numerical uncertainty about $mu_f$, whereas a posterior credible interval describes uncertainty about $f(X)$. Validated quadrature can bound the numerator and denominator separately @moore2009introduction. We avoid both integrals by imposing linear equations on moments of the normalized distribution.

The equations follow from the density form of Stein's method @ley2017stein. Computational methods also use zero-mean functions to reduce Monte Carlo variance @oates2017control. Here we optimize over moments that satisfy the equations, using the moment and sum-of-squares (SOS) relaxations of Lasserre @lasserre2001global @lasserre2002bounds. Related integration-by-parts constraints arise in the computation of Gaussian and exponential measures of sets @lasserre2017gaussian and in the matrix integral bootstrap @lin2020bootstraps. Tacchi, Lasserre, and Henrion (online 2022) @tacchi2022stokes use Stokes constraints to compute the Lebesgue volume of semialgebraic sets.

For a stationary diffusion with generator $cal(L)$, the weak stationary Fokker–Planck equation gives $EE[cal(L)q] = 0$ for suitable tests $q$. Kuntz et al. @kuntz2016bounding use such equations to bound stationary averages of polynomial diffusions. Fantuzzi et al. @fantuzzi2016bounds derive SOS bounds on long-time averages and stationary expectations. For jump processes, Kuntz et al. bound stationary distributions of the chemical master equation @kuntz2019bounding and review truncation methods for continuous-time Markov chains @kuntz2021stationary. In our problem the density specifies the score $nabla V$ directly. We can choose a test in each coordinate separately and remove the boundary term on the two corresponding faces.

We prove that these polynomial tests determine the probability law on the closed box, including its boundary. This gives convergence for the dense hierarchy. At any finite order a separate argument converts an approximate dual solution into an interval that a reader can check by polynomial arithmetic. We examine how much precision remains when we restrict the moments to cliques or approximate the log density by a polynomial. The same intervals also bound normalizing constants and selected moments on unbounded domains.

= Methods

== First-order Stein identities on the closed box

Let $g_i(x) = 1-x_i^2$ and let $e_i$ denote the $i$th coordinate vector. For a polynomial $q$, define
$ cal(T)_i q = partial_i (g_i q) + g_i q partial_i V. $ <eq:stein>
Only the normal component of the test field $g_i q e_i$ must vanish on the boundary. For example, with $q=1$ the identity below gives $2 EE_p[X_i] = EE_p[(1-X_i^2) partial_i V(X)]$.

#theorem(title: "Characterization on the box")[
  A Borel probability measure $mu$ on $K$ equals $p(x) dif x$ if and only if
  $ integral_K cal(T)_i (x^beta) dif mu(x) = 0 quad "for all" i=1,dots,d "and" beta in NN_0^d. $ <eq:identities>
]

#proof[
  Since $exp(V) cal(T)_i q = partial_i (g_i q exp(V))$, integration in $x_i$ gives zero at both endpoints. Integration over the other coordinates proves necessity.

  Conversely, take $q=x_i^(2k+1)$. The image is
  $ (2k+1)x_i^(2k)g_i - 2x_i^(2k+2) + g_i x_i^(2k+1) partial_i V. $
  The first term is bounded by 2 uniformly in $k$ and tends to zero everywhere, including on the faces. The last term also tends to zero and $partial_i V$ is bounded. Dominated convergence therefore gives $-2 mu({x : |x_i|=1})=0$. Repeating this argument for each $i$ excludes all boundary mass.

  On $U=(-1,1)^d$ take $psi in C_c^infinity(U)$ and extend $q=psi exp(-V)/g_i$ by zero near the boundary. We may use this $q$ in @eq:identities. Indeed, approximate $partial_i q$ uniformly on $K$ by polynomials and integrate them from $-1$ to $x_i$. The resulting polynomials and their $i$th derivatives converge uniformly to $q$ and $partial_i q$, respectively. Thus $integral_U partial_i psi exp(-V) dif mu=0$ for each $i$. The measure $exp(-V) mu$ has zero distributional gradient on the connected open box, so it is a constant multiple of Lebesgue measure there. Normalization determines the constant.
]

== The dense moment hierarchy

For $alpha in NN_0^d$ write $|alpha|=sum_i alpha_i$. Let $v_r$ contain all monomials of degree at most $r$ in graded lexicographic order, so its length is $s(r)=binom(d+r,r)$. For a vector $m=(m_alpha)_(|alpha|<=2r)$ define the linear functional $L_m(x^alpha)=m_alpha$. The moment and localizing matrices are
$ M_r(m) = L_m(v_r v_r^top), quad M_(r-1)(g_i m)=L_m(g_i v_(r-1) v_(r-1)^top), $
where $L_m$ acts entrywise. Positive semidefiniteness of these matrices requires $L_m$ to be nonnegative on squares and on squares weighted by $g_i$, up to the indicated degrees.

Take $r >= r_0 = max(1, ceil(deg(f) / 2), ceil((deg(V)+1)/2))$, with degree zero for the zero polynomial in these cutoffs. Let $T_k$ enumerate $cal(T)_i(x^beta)$ for $|beta| <= 2r-2-deg(partial_i V)$ and let $A_r m$ collect $L_m(T_k)$. This degree rule includes every fixed test eventually. The lower semidefinite program (SDP) and its upper counterpart are
$ L_r(f) &= min_m L_m(f) \
  &quad "subject to" quad m_0=1, quad A_r m=0, \
  &quad M_r(m) succ.eq 0, quad M_(r-1)(g_i m) succ.eq 0 quad (1 <= i <= d), \
  U_r(f) &= -L_r(-f). $ <eq:primal>
The dual maximizes $gamma$ over real multipliers $lambda_k$ and positive semidefinite matrices $Q_0,dots,Q_d$ subject to the polynomial identity
$ f - gamma - sum_k lambda_k T_k = S_Q, quad
 S_Q = v_r^top Q_0 v_r + sum_(i=1)^d g_i v_(r-1)^top Q_i v_(r-1). $ <eq:dual>

#theorem(title: "Dense convergence and duality")[
  For $r >= r_0$, the feasible set of @eq:primal is compact and contains a strictly feasible point. Both optima are attained with zero duality gap. Moreover,
  $ L_r(f) <= L_(r+1)(f) <= mu_f <= U_(r+1)(f) <= U_r(f), quad
    lim_(r -> infinity) L_r(f) = lim_(r -> infinity) U_r(f) = mu_f. $
]

#proof[
  The true moments satisfy the equalities by Theorem 1. Every nonzero polynomial has positive squared integral against $p$ and against $g_i p$, since these densities are positive in the interior. This gives strict feasibility. Truncation preserves feasibility and gives the inequalities.

  For $|alpha|<=r$ and $alpha_i>0$, the diagonal entries of the moment and localizing matrices give $0 <= m_(2 alpha) <= m_(2 alpha-2 e_i) <= 1$ by induction from $m_0=1$. Every other entry has absolute value at most one by the two-by-two principal minors. Each moment through degree $2r$ occurs as an entry. Thus the closed feasible set is compact, and Slater's condition gives dual attainment and equality of values @boyd2004convex.

  Choose minimizers at increasing orders. A diagonal subsequence converges coordinatewise to a full moment sequence. Its functional is nonnegative on all sums of squares weighted by $1,g_1,dots,g_d$. Since $sum_i g_i = d-norm(x)_2^2$, the quadratic module is Archimedean. Putinar's theorem @putinar1993positive gives a representing probability measure on $K$. Every fixed Stein equation holds in the limit, so Theorem 1 identifies this measure with the posterior. The subsequence of objective values tends to $mu_f$, hence so does the monotone sequence. Apply the same argument to $-f$.
]

== Exact checks of approximate dual solutions

A numerical solver need only supply candidate coefficients. Following work on rigorous SDP bounds and validation of polynomial certificates @jansson2008rigorous @roux2018validating, we account for the entire error in the polynomial identity. In particular, we do not infer positive semidefiniteness from a numerical eigenvalue tolerance.

#theorem(title: "Dual Gram certificate")[
  Choose any real $gamma$, multipliers $lambda_k$, and factors $B_j$ with the required row dimensions. Set $Q_j=B_j B_j^top$ and write
  $ R = f-gamma-sum_k lambda_k T_k-S_Q = sum_alpha R_alpha x^alpha. $
  Then
  $ mu_f >= gamma - norm(R)_1, quad norm(R)_1 = sum_alpha |R_alpha|. $ <eq:cert>
]

#proof[
  Each Gram term is a squared norm with nonnegative weight on $K$. The Stein terms integrate to zero, and $|x^alpha|<=1$ bounds the expectation of the residual in absolute value by $norm(R)_1$.
]

We apply @eq:cert to $f$ and $-f$ separately. To obtain candidate factors, we symmetrize each numerical Gram matrix, replace negative eigenvalues by zero, and scale the eigenvectors by the square roots of the remaining eigenvalues. The residual includes the change from this projection. For binary64 inputs we interpret every finite coefficient of $V,f,gamma,lambda$ and the factors as its exact dyadic rational value. The verifier differentiates $V$ again, reconstructs the Stein images without dropping small terms, and forms the Gram products and residual exactly. It rounds the two endpoints outward to binary64. The guarantee applies to the represented coefficients. A decimal parameter with a different intended exact value needs its own error bound. Solver termination affects interval width, and Theorem 2 concerns the exact optima. Intervals from separate numerical solves need not be nested.

=== Scope of the Lean 4 proofs

The file `SteinSosCert.lean` treats a univariate operator $a q' + b q$ on $RR$ with $a>0$ constant and $b$ an odd-degree polynomial with negative leading coefficient. For the density with log derivative $b/a$, Lean proves integrability, decay at infinity, and the polynomial Stein identity. It proves nonnegativity of the univariate Gram sum of squares and soundness of the lower and upper bounds given residual coefficient and absolute moment bounds. A separate theorem, `dyadicExactRepr`, proves that `DyadicRat` addition, subtraction, and multiplication agree with real arithmetic.

These results do not verify the Python implementation or the archived certificates in Lean. Here we prove the box characterization, multidimensional hierarchy, and transfer inequality mathematically, and check finite instances numerically. Lean does not verify the box localizers, the convergence argument, or the accuracy of the host math library.

== Sparse cliques at a fixed order

Join two variables when they occur in a common monomial of $V$. We use sets of variables $I_1,dots,I_p$ that cover the vertices, for example maximal cliques after chordal completion @waki2006sums @lasserre2006convergent. Store a single moment for each index in
$ cal(A)_r = union_(j=1)^p {alpha : |alpha|<=2r, op("supp")(alpha) subset.eq I_j}. $
Thus overlapping cliques share their moments. Within each clique impose the moment matrix and the localizers for its coordinates. For $i in I_j$ try tests supported on $I_j$ with the dense degree cutoff. Retain the equation only if every monomial of its image belongs to $cal(A)_r$. On a chain with pairwise interactions, a test depending only on $x_i$ can involve both neighbors in its image, one edge at a time.

#theorem(title: "Finite-order containment for cliques")[
  If all monomials of $f$ belong to $cal(A)_r$, the sparse lower and upper optima enclose $mu_f$. Theorem 3 applies with the sum of the clique Gram polynomials in place of $S_Q$. The largest moment block has side length $max_j binom(|I_j|+r,r)$.
]

#proof[
  Restrict the true moments to $cal(A)_r$. Each required matrix is a principal submatrix of a dense matrix, and every retained equation holds. Each clique Gram polynomial is nonnegative on $K$, so the residual argument in Theorem 3 still applies.
]

A fixed cover may omit the same mixed tests at every order. The proof of Theorem 2 then cannot identify a limiting joint law. We make no convergence claim for overlapping cliques, even for a chordal graph.

A separate equality holds for disjoint connected components and an additive objective. The posterior factors over components. Restriction maps any feasible dense vector to feasible component vectors. Conversely, form each mixed moment as the product of its component moments. The dense moment and localizing matrices are principal submatrices of Kronecker products of the corresponding component matrices, with one localizing factor for a localizer. Each mixed Stein equation factors into a component equation times moments on the other components. The dense optimum therefore equals the sum of the component optima at the same order.

== Transfer to a nonpolynomial log density

Let $hat(p)$ have polynomial log potential $hat(V)$ on the same box. If $norm(V-hat(V))_infinity <= delta$, the log density ratio has oscillation at most $2 delta$ because the normalizing constants contribute only an additive constant. This oscillation is the Hilbert projective distance. We use the sharp Birkhoff–Hilbert bound on total variation @cohen2023hyperbolic.

#theorem(title: "Expectation transfer")[
  For a bounded measurable $f$, let $op("osc")(f)=sup_K f-inf_K f$. Then
  $ |EE_p[f]-EE_(hat(p))[f]| <= op("osc")(f) tanh(delta/2) <= op("osc")(f) delta/2. $ <eq:transfer>
  The same bound holds for densities with respect to a common finite base measure.
]

#proof[
  The case $delta=0$ is immediate. Otherwise set $a=exp(-delta)$, $b=exp(delta)$, $h=exp(V-hat(V))$, and $m=EE_(hat(p))[h]$. Since $a<=h<=b$, the chord of $t mapsto |t-m|$ on $[a,b]$ lies above its graph. Taking expectations gives
  $ d_"TV"(p,hat(p)) = (EE_(hat(p))[|h-m|])/(2m)
    <= ((b-m)(m-a))/(m(b-a))
    <= (sqrt(b)-sqrt(a))/(sqrt(b)+sqrt(a)) = tanh(delta/2). $
  The second inequality follows from $m+a b/m >= 2 sqrt(a b)$. Equality holds for a two-valued $h in {a,b}$ with mean $sqrt(a b)$, which one can realize on a nonatomic space. An indicator of the upper level attains the expectation bound. In general, subtract $inf_K f$ and scale by the oscillation for nonconstant $f$.
]

For a surrogate of total degree $n$, we fit a Legendre expansion by least squares on a tensor grid of $n+2$ Chebyshev–Lobatto nodes per axis. The fit alone gives no uniform guarantee. On each subbox $B$ with center $c$ we enclose the error $D=V-hat(V)$ by
$ D(B) subset.eq D(c) + sum_i (B_i-c_i) partial_i D(B). $
We convert polynomial coefficients to the Chebyshev basis in rational arithmetic, bound the derivatives by interval arithmetic, and take the largest absolute endpoint over all boxes as $delta$. The computation assumes that the host math library evaluates the required transcendental functions within two units in the last place (2 ULPs). We widen their results accordingly. This is an assumption on the implementation, independent of the mathematical inequality in Theorem 5.

Given $delta$, we compute an upper bound on $tanh(delta/2)$ by rational arithmetic. For $delta<40$, halve $delta$ until $s<=1/16$, bound $exp(s)$ by its degree-12 Taylor sum plus $2s^13/13!$, and square back with upward rounding to 100 fractional bits. For $delta>=40$ we use 1. We then widen both endpoints of the surrogate interval by the error in @eq:transfer.

== Normalizing constants and conditional means

For polynomial $V_0$ and $ell$, let $p_beta$ have log potential $V_0+beta ell$ and normalizer $Z(beta)$. Thermodynamic integration @gelman1998simulating reduces the change in $log Z$ to expectations of $ell$.

#proposition(title: "Bounds by monotone integration")[
  For a grid $0=beta_0<dots<beta_M=1$, suppose $[l_j,u_j]$ contains $EE_(p_(beta_j))[ell]$. Set $a_j=max_(i<=j) l_i$, $b_j=min_(i>=j) u_i$, and $Delta_j=beta_(j+1)-beta_j$. Then
  $ sum_(j=0)^(M-1) Delta_j a_j <= log Z(1) - log Z(0) <= sum_(j=0)^(M-1) Delta_j b_(j+1). $ <eq:ti>
]

#proof[
  Compactness permits differentiation under the integral. The first derivative of $log Z(beta)$ is $EE_(p_beta)[ell]$ and its derivative is $op("Var")_(p_beta)(ell)>=0$. The integrand on each cell therefore lies between $a_j$ and $b_(j+1)$.
]

With exact node values the gap is at most $max_j Delta_j$ times the total increase of the integrand, hence $O(1/M)$ on a uniform grid. Increasing $M$ alone cannot remove uncertainty at the nodes. Our adaptive rule bisects the cell with largest $Delta_j (b_(j+1)-a_j)$. For $V_0=0$ we use exact uniform moments and enclose $log Z(0)=2d op("atanh")(1/3)$ by a rational series with a tail bound. We form the tempered coefficients and the sums in @eq:ti in rational arithmetic. If $norm(V-(V_0+ell))_infinity<=delta$, integration of the pointwise density bounds gives $|log Z-log Z(1)|<=delta$.

In one dimension we can also split the box at zero. Map $y in [-1,1]$ to $x=(y-1)/2$ or $x=(y+1)/2$. Write $mu_-$ and $mu_+$ for the conditional means and $Z_-$ and $Z_+$ for the two masses before normalization. Then
$ mu_f=(1-w_+)mu_-+w_+ mu_+, quad w_+ = 1/(1+exp(log Z_- - log Z_+)). $
The equal Jacobians cancel in the ratio. When the base potential is even, the two base masses are equal, so @eq:ti bounds the log ratio without evaluating either base mass. This choice gives no absolute normalizer unless we also bound the common base mass.

== A change of variables for selected unbounded moments

Let $U$ have density $pi$ on $RR^d$. We use $U_i=s X_i/g_i(X)$ for $s>0$. The derivative in coordinate $i$ is $s(1+x_i^2)/g_i^2$. We require the transformed density, including this Jacobian, to have the form
$ p(x) prop exp(W(x)) product_i g_i(x)^(alpha_i), quad alpha_i > -1, $ <eq:weighted>
where $W$ extends to a smooth bounded function on the closed box. A univariate Student-$t_nu$ density gives $alpha=nu-1$. Gaussian tails under this map leave an unbounded log remainder.

#proposition(title: "Weighted identities and moment ratios")[
  For polynomial $W$, Theorems 1–3 hold for @eq:weighted with
  $ cal(T)_i^((alpha)) q = g_i partial_i q - 2(1+alpha_i)x_i q + g_i q partial_i W. $
  For $k in {1,2}$ and $alpha_i-k> -1$, let $tilde(p)$ have exponent $alpha_i-k$ in coordinate $i$ and otherwise agree with @eq:weighted. Then
  $ EE_pi[U_i^k] = (EE_(tilde(p))[N])/(EE_(tilde(p))[D]), quad N=(s X_i)^k, quad D=g_i(X)^k. $ <eq:ratio>
]

#proof[
  The factor $g_i^(1+alpha_i)$ vanishes at both faces. In the boundary argument of Theorem 1 the limiting coefficient becomes $-2(1+alpha_i)$, which is nonzero. On the interior divide the test by the smooth positive weight as well as by $g_i exp(W)$. The moment and Gram arguments use only interior positivity and the identities. Absorbing $g_i^(-k)$ into the common weight in both integrals proves @eq:ratio.
]

For a nonpolynomial $W$, Theorem 5 applies with the shifted Jacobi weight and error $delta_W$. One approach bounds numerator and denominator separately and divides the intervals when the denominator lower bound is positive. Alternatively the Charnes–Cooper transformation @charnes1962programming rescales the moments by $1/EE_(tilde(p))[D]$ and replaces $m_0=1$ by $L_m(D)=1$. The dual residual now uses $N-gamma D$ in place of $f-gamma$. If $0<underline(D)<=EE_(tilde(p))[D]$ after transfer, Theorems 3 and 5 give
$ EE_pi[U_i^k] >= gamma -
 (norm(R)_1 + op("osc")(N-gamma D) tanh(delta_W/2))/underline(D). $
The upper bound follows by negating $N$. In one dimension we also use Chebyshev polynomials $C_j(x)=cos(j arccos(x))$ as the moment basis. The rule $2C_i C_j=C_(i+j)+C_(|i-j|)$ preserves dyadic arithmetic. Since $|C_j|<=1$ on the interval, we can sum the absolute residual coefficients in this basis.

== Numerical protocol

We used Clarabel @goulart2024clarabel through Python with absolute and relative gap tolerances and feasibility tolerance $10^(-10)$ and a limit of 400 iterations for the main experiments. For Experiment 1, we archived the factors, multipliers, and intercepts for both endpoints of all 50 intervals. To replay a certificate, enumerate tests by coordinate and then by total degree, breaking ties lexicographically by the exponents. Use the same monomial order for the Gram rows, with the unweighted block first and the localizers in coordinate order. An independent check in rational arithmetic reproduced all 100 binary64 endpoints. For the other experiments we have only the reported intervals. The run records omit the exact package versions and hardware, so we treat times as descriptive.

We computed numerical references by adaptive quadrature in one dimension (absolute and relative tolerances $10^(-13)$), tensor Gauss–Legendre quadrature in two dimensions (80 nodes per axis), and forward–backward quadrature on chains (64 nodes). For the grid we contracted row tensors at 16 and 24 nodes per axis and used the latter result. Analytic moments supplied the references for the univariate Student-$t$ means and second moment. Agreement with a numerical reference checks the implementation but does not prove containment. We round reported enclosure endpoints outward and compute widths before display rounding.

= Results

All 113 intervals in the six main experiments contained their reference values (113/113). Experiments 1 through 6 contributed 50, 6, 18, 13, 13, and 13 checks, respectively. Only the six Stein-SOS rows enter the count in Experiment 2. Four repeat first- and second-moment calculations from Experiment 1. The dense and sparse programs coincide in two rows of Experiment 4, and two order-2 controls in Experiment 1 have no Stein equations. Removing these eight rows leaves 105 distinct nontrivial bounds across repeated configurations of a focused set of target families.

Of the original 113 checks, 80 are unconditional for the represented polynomial inputs in exact dyadic rational arithmetic, with rational bounds for the integration sums. The other 33 depend on the 2-ULP assumption. They comprise all 18 surrogate expectations, two logistic log normalizers, and 13 transformed Student-$t$ results. The supplemental comparisons of basin partitions, the grid, quadrature, Gram factorizations, and fractional programs are outside these counts.

== Dense bounds for quartic log densities

In Experiment 1 we used three univariate potentials and one bivariate potential,
$ V_1(x) &= -2x^4-1.5x^3+0.5x^2+1.2x, \
  V_2(x) &= -6x^4+6.5x^2+0.8x, \
  V_3(x) &= -36x^4+39.6x^2+0.5x, \
  V_4(x) &= sum_(i=1)^2 (-3x_i^4+2.5x_i^2) + 0.6x_1-0.5x_2+1.5x_1 x_2. $
For $V_1,V_2,V_3$ we bounded the first two moments at orders 3, 4, 5, 6, 8, and 10, with order 2 as a control for $V_1$. For $V_4$ we bounded the first two moments of $X_1$ and the cross moment $EE[X_1 X_2]$ at orders 3 through 6.

#figure(
  image("../results/figures/fig1_convergence.svg", width: 97%),
  caption: [Width of the verified interval by relaxation order, on a logarithmic scale. Points correspond to individual solves for the mean (left) and second moment (right). The barrier labels refer to the even parts of $V_2$ and $V_3$.],
) <fig:conv>

#figure(
  [#set text(size: 8.5pt)
   #show "1D Skewed Quartic": [$V_1$]
   #show "1D Bimodal (barrier = 1.8)": [$V_2$]
   #show "1D Deep Bimodal (barrier = 10.9)": [$V_3$]
   #show "2D Coupled Quartic": [$V_4$]
   #show "||r||_1": [$norm(R)_1$]
   #show "E[x^2]": [$EE[X^2]$]
   #show "E[x1]": [$EE[X_1]$]
   #show "E[x]": [$EE[X]$]
   #include "../results/tables/tab1_convergence.typ"],
  kind: table, supplement: [Table],
  caption: [Selected dense intervals. The residual column gives the larger coefficient norm for the two endpoints. The reference values come from quadrature.],
) <tab:conv>

The effect of order depended on the observable (@fig:conv and @tab:conv). For the skewed quartic $V_1$ the mean interval narrowed from $0.418$ at order 3 to $3.10 times 10^(-5)$ at order 10, giving $[0.11346,0.11350]$ around $0.11348$ in $0.030$ s. On $V_2$, the width fell from $1.01$ at order 4 to $0.00662$ at order 10 in $0.049$ s. The even parts of $V_2$ and $V_3$ have barriers of $1.76$ and $10.9$ log units. At order 10 the deeper well gave $[0.53084,0.54173]$ for the second moment but $[-0.7241,0.7313]$ for the mean. Both modes have similar squared coordinates, so the second moment is less sensitive to their relative masses.

For $V_4$ the order-6 widths were $0.111$ for the mean, $0.0212$ for the second moment, and $0.0355$ for the cross moment. The larger of the two endpoint residual norms ranged from $1.13 times 10^(-11)$ to $3.15 times 10^(-6)$ across the 50 rows. A small residual can thus accompany a wide interval.

In four supplemental lower-bound calculations, triangular factors cut the number of stored entries by $1.83 times$ to $1.92 times$ and the dyadic operation count by $2.52 times$ to $2.77 times$. Verification nevertheless took longer in all four cases. For $V_4$ the time rose from $14.28$ to $41.37$ ms. Refitting the multipliers by least squares after factorization reduced the residual norms by $29%$ to $38%$ relative to the original factors.

== Multimodal posteriors and basin weights

Experiment 2 compared $V_2$ and $V_3$ at order 10 and a bivariate potential at order 5,
$ V_5(x) = -24 sum_(i=1)^2 (x_i^2-0.55)^2 + 0.7x_1 - 0.5x_2 + 4x_1 x_2. $
We ran the No-U-Turn sampler (NUTS) @hoffman2014no in BlackJAX on $x=tanh(u)$ with the log Jacobian. Each of four chains used 800 warmup iterations and 1,500 retained draws. Local starts clustered near the negative mode (seed 42). Diffuse starts used $-0.75,-0.25,0.25,0.75$ in one dimension and the four sign combinations of $0.75$ in two dimensions (seed 43). We report ordinary split $hat(R)$ and the larger of two standard errors. One uses the effective sample size from split chains and the other uses the variation among the four chain means. The records omit folded rank-normalized diagnostics, bulk and tail effective sample sizes, divergences, and evaluation counts.

Adaptive tempered sequential Monte Carlo (SMC) started from a standard normal on the unconstrained scale. We used 512 particles with systematic resampling, a target effective sample fraction of $0.75$, and five Hamiltonian updates per stage, each with five leapfrog steps of size $0.15$ and identity mass matrix. Standard errors came from eight independent weighted estimates (seeds 123 through 130). Both sampling methods use nominal 95% intervals of the form estimate $plus.minus 1.96$ standard errors. BlackJAX times include compilation and warmup where applicable. These runs do not establish relative sampling speeds or coverage rates.

#figure(
  [#set text(size: 8.4pt)
   #show "1D Bimodal (barrier 1.8)": [$V_2$]
   #show "1D Deep Bimodal (barrier 10.9)": [$V_3$]
   #show "2D Deep Bimodal": [$V_5$]
   #show "Truth": "Ref."
   #show "R-hat": [$hat(R)$]
   #include "../results/tables/tab2_mcmc_comparison.typ"],
  kind: table, supplement: [Table],
  caption: [First moments for three bimodal targets. The reference column gives quadrature estimates. For Stein-SOS the error is the absolute difference between the interval midpoint and the reference. Only the sampling intervals use estimated standard errors. Times include compilation for BlackJAX.],
) <tab:mcmc>

All four intervals included the mean for $V_2$ (@tab:mcmc). For $V_3$, diffuse NUTS gave $[0.7270,0.7343]$ with $hat(R)=1.000$ despite an absolute error of $0.4736$. Local starts gave $hat(R)=9.414$. SMC included the reference $0.2570$ in an interval of width $0.0682$, while the unpartitioned deterministic interval had width $1.4553$. For $V_5$, both NUTS runs had $hat(R)>7.2$ and the Stein-SOS interval spanned $[-0.7574,0.7699]$. The SMC interval $[0.1386,0.1776]$ missed $0.1257$. Replacing $1.96$ by the $t_7$ quantile $2.365$ widens it by $20.7%$ and still misses the reference. Every second-moment interval included its reference.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: none, inset: (x: 4pt, y: 4pt),
    table.hline(),
    table.header([Base potential], [$M$], [Mean interval], [Width], [Interval for $log Z$], [Time (s)]),
    table.hline(stroke: 0.5pt),
    [Zero], [40], [$[0.2198,0.2927]$], [0.0728], [$[9.9952,10.1103]$], [1.02],
    [Zero], [100], [$[0.2414,0.2724]$], [0.0310], [$[10.0289,10.0778]$], [2.55],
    [Even part], [10], [$[0.25694,0.25714]$], [$1.87 times 10^(-4)$], [n/a], [0.34],
    [Even part], [20], [$[0.25697,0.25711]$], [$1.31 times 10^(-4)$], [n/a], [0.52],
    table.hline(),
  ),
  caption: [Partition at zero for $V_3$. The reference mean is $0.25702$ and the reference log normalizer is $10.05435$. The even base cancels in the ratio of basin masses, so those runs give only relative normalizers.],
) <tab:basin>

For $V_3$ we then bounded the conditional means at order 10 and integrated at order 8 on uniform grids within each half (@tab:basin). With a uniform base and $M=100$, the mean interval was 47 times narrower than the unpartitioned interval. Using the even part of $V_3$ as the base and $M=20$, we obtained $[0.67422,0.67430]$ for the probability of the positive half and $[0.25697,0.25711]$ for the mean. This calculation uses symmetry of the base density only. The target retains the linear tilt.

== Error from a polynomial surrogate

In Experiment 3 we used a standard bivariate normal prior restricted to $K$ and eight logistic regression observations. Writing $a_j=y_j w_j$ for the signed covariates, we used
$ V(x) &= -norm(x)_2^2/2 - sum_(j=1)^8 log(1+exp(-a_j^top x)), \
 [a_1,dots,a_8] &= mat(1.2,-0.8,-0.9,1.3,0.4,0.6,1.5,-0.3; 0.5,1.1,0.7,0.4,1.4,1.2,-0.2,0.9). $

#block(sticky: true)[The second log potential combined a Student-$t$ kernel with a cosine,]
$ V(x) = -2 log(1+1.5(x_1-0.25)^2+1.5(x_2+0.2)^2) + 0.8 cos(1.5x_1) - 0.6 x_1 x_2. $
We bounded the expectations of $X_1,X_2,X_1^2$ for degree and order pairs $(2,5),(4,5),(6,6)$. Bounding the approximation error on $64 times 64$ boxes and fitting the surrogate took 55 to 203 ms.

#figure(
  [#set text(size: 8.4pt)
   #show "Non-Poly Target": "Target"
   #show "2D Bayesian Logistic Regression": "Logistic"
   #show "2D Student-t + Trigonometric": [Student-$t$ + cosine]
   #show "delta_V": [$delta$]
   #show "Certified Enclosure (E[x1])": [Interval for $EE[X_1]$]
   #include "../results/tables/tab3_nonpoly_transfer.typ"],
  kind: table, supplement: [Table],
  caption: [Intervals for $EE[X_1]$ after transfer under the 2-ULP assumption. The surrogate width excludes the two endpoint corrections in @eq:transfer. Times include fitting, error estimation, and the SDP calculation.],
) <tab:nonpoly>

For logistic regression the degree-2 surrogate gave the narrowest interval for its own mean and the widest interval for the target mean (@tab:nonpoly). With degree 6 the surrogate width was $0.00282$ and the total width was $0.00950$ around the reference $0.3159$. For the second target, increasing the degree from 2 to 6 reduced the error bound from $0.704$ to $0.0564$. Even at degree 6 the transfer contributed about $0.113$ of the total width $0.115$ around $0.1488$.

== Sparse chains and a nine-dimensional grid

For a graph with edge set $E$ we used
$ V(x) = sum_(i=1)^d (-0.8x_i^3-1.5x_i^2+b_i x_i) + c sum_((i,j) in E) x_i x_j, $
with $b_i=0.7$ for odd indices and $-0.5$ otherwise. Experiment 4 used chains of length $d in {2,4,6,8,10}$, coupling $c=0.8$, and observable $X_(d/2+1)$. We used edge cliques at orders 3 and 4.

For $d=2$ the sparse and dense intervals agreed at both orders. At $d=4$ and order 3 the sparse width was $0.2196$ in $0.12$ s, compared with $0.1464$ in $5.93$ s for the dense program. The order-4 sparse widths ranged from $0.138$ to $0.150$ for $d>=6$. At $d=10$ the sparse program used 333 moments and 27 blocks of side at most 15. The dense formulation would require 43,758 moments and a block of side 1,001. In $2.40$ s the sparse program returned $[-0.2624,-0.1126]$ around $-0.1978$.

We next used a $3 times 3$ grid with 12 horizontal and vertical edges, row-major indexing, and $c=0.6$. The center mean $EE[X_5]$ was approximately $-0.03945$ by tensor contraction. At order 3 the interval widths were $0.4299$ for edges, $0.2615$ for four overlapping $2 times 2$ squares, and $0.3108$ for the six cliques from minimum-degree chordal completion. The last two calculations took $9.43$ and $8.21$ s. At order 4 the edge formulation used 409 moments and a maximum block side of 15, compared with 24,310 moments and side 715 for the dense formulation.

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, left, right, right),
    stroke: none, inset: (x: 4pt, y: 4pt),
    table.hline(),
    table.header([Target], [Quad. width], [Time (s)], [Stein-SOS], [Width], [Time (s)]),
    table.hline(stroke: 0.5pt),
    [$V_1$], [$1.03 times 10^(-8)$], [0.16], [Dense, $r=10$], [$3.10 times 10^(-5)$], [0.03],
    [$V_2$], [$1.85 times 10^(-8)$], [0.15], [Dense, $r=10$], [0.00662], [0.05],
    [$V_3$], [$4.17 times 10^(-8)$], [0.15], [Two halves, $M=100$], [0.0310], [2.55],
    [$V_4$], [$5.73 times 10^(-4)$], [0.27], [Dense, $r=6$], [0.111], [1.80],
    [Grid], [2.000], [0.48], [Edges, $r=4$], [0.2282], [1.47],
    [Grid], [2.000], [0.48], [Squares, $r=3$], [0.2615], [9.43],
    table.hline(),
  ),
  caption: [Widths for the first coordinate mean on the quartic targets and the center mean on the grid. Both grid rows use the same adaptive Taylor quadrature run. For $V_4$ we use the measured dense solve time of $1.80$ s from Experiment 1. The comparison script lists a preset $1.54$ s.],
) <tab:grid>

We compared these results with an implementation of validated adaptive Taylor quadrature (@tab:grid). It uses first-order interval bounds, splits boxes with the largest uncertainty in $Z$, and stops at a nominal 60,000 box evaluations, 10 s, or width $10^(-10)$. The code uses seed 42 for the initial log shift and widens floating-point sums by $3 times 10^(-12)$ times their absolute value plus $10^(-15)$. We have no proof that this allowance covers all rounding errors in the quadrature implementation.

Quadrature returned narrower intervals on all four low-dimensional targets. On the grid, after 60,001 box evaluations it returned the full range $[-1,1]$ of width $2.0$ and a $log Z$ interval of width $7.106$. The order-4 edge calculation gave $[-0.1392,0.0891]$ in $1.47$ s, with width $0.2282$ and residual norm $2.84 times 10^(-7)$. The interval still straddles zero. None of the four clique configurations determined the sign of the center mean.

== Normalizing constants

In Experiment 5 we integrated from the uniform base to $V_1$ through $V_4$ and to the degree-4 logistic surrogate. The log normalizers refer to the displayed potentials, which omit any additive prior normalization constant. Adaptive grids started with four equal cells and an extra node at $0.1$ for $V_3$ only. The logistic intervals include the additional error $delta=0.00516$ to the precision shown.

#figure(
  [#set text(size: 8.6pt)
   #show "1D Skewed Quartic": [$V_1$]
   #show "1D Bimodal (barrier 1.8)": [$V_2$]
   #show "1D Deep Bimodal (barrier 10.9)": [$V_3$]
   #show "2D Coupled Quartic": [$V_4$]
   #show "2D Logistic Reg. (non-poly)": "Logistic"
   #show "delta_V": [$delta$]
   #show "Certified [log Z_lo, log Z_hi]": [Interval for $log Z$]
   #show "Truth": "Ref."
   #include "../results/tables/tab5_certified_logz.typ"],
  kind: table, supplement: [Table],
  caption: [Selected intervals for $log Z$ from 13 grid and order configurations. The two logistic results depend on the 2-ULP assumption. The reference column gives numerical quadrature values.],
) <tab:logz>

On $V_1$ the width fell from $0.0207$ to $0.0056$ as the uniform grid grew from 10 to 40 cells (@tab:logz). The node intervals contributed about $0.00050$ throughout. At 20 cells the uniform grid gave smaller widths than adaptive refinement for both $V_1$ ($0.01061$ versus $0.01136$) and $V_2$ ($0.0318$ versus $0.0348$). For $V_3$, node uncertainty accounted for $0.440$ of the total width $0.5985$. On $V_4$, the 10-cell uniform grid gave width $0.1511$ and the 16-cell adaptive grid gave $0.1423$. Holding the logistic grid budget at 16 cells and increasing the order from 4 to 5 reduced the width from $0.2045$ to $0.1446$.

== Student-$t$ moments after transformation

In Experiment 6 we used a Student-$t_3$ distribution with location $0.7$ and scale $1.2$, the mixture $0.6 t_3(-2,0.8) + 0.4 t_3(2.5,0.9)$, and the coupled density
$ pi(u) prop (1+(u_1-0.5)^2/3)^(-2) (1+(u_2+0.4)^2/3)^(-2) exp(0.6 h(u_1) h(u_2)), $
where $h(u)=u/sqrt(1+u^2)$. We used $s=3$ for the mixture and $s=2$ for the other two targets. Each Jacobi exponent was 2. We used 256 subintervals for the shifted distribution, 512 for the mixture, and $64 times 64$ boxes for the coupled density.

With separate numerator and denominator bounds, the degree-8 surrogate at order 10 gave $[0.6440,0.7552]$ for the shifted mean and $[4.6083,5.0262]$ for the second moment, whose analytic value is $4.81$. For the coupled density at degree 8 and order 6 we obtained $[-0.0586,0.2758]$ for $EE[X_1]$ and $[-0.4415,1.0616]$ for $EE[U_1]$ around $0.4065$. For the mixture the width for $EE[U]$ increased from $4.8049$ to $6.1854$ as the degree rose from 10 to 14.

#figure(
  [#set text(size: 8pt)
   #include "../results/tables/tab9_cheb_charnes_cooper.typ"],
  kind: table, supplement: [Table],
  caption: [Selected univariate results with 256 subintervals and the 2-ULP assumption. The third column gives surrogate degree and relaxation order. Gain is the width with monomials and separate division divided by the Chebyshev width. We use the fractional program only for moments of $U$.],
) <tab:cheb_cc>

The supplemental comparison used 256 subintervals for both distributions, so its mixture widths differ from those in Experiment 6. With monomials the residual for $EE[X]$ grew from $1.35 times 10^(-7)$ at degree 10 to $0.221$ at degree 16. At degree 16 the Chebyshev calculation reduced the width for $EE[X]$ from $1.3108$ to $0.3044$ (@tab:cheb_cc). For $EE[U]$ the fractional program gave $[-0.8910,0.5360]$ in $0.51$ s, still wide relative to the mean of $-0.2$. For the shifted distribution the change had little effect on $EE[X]$ at either degree. At degree 8 it narrowed the interval for $EE[U]$ from $0.1111$ to $0.0955$ but widened the interval for $EE[U^2]$ from $0.4178$ to $0.4257$.

= Discussion

For a polynomial log density on a box, a candidate dual solution can answer a question about a posterior expectation without evaluating the density at any point during verification. The cost of checking the answer depends on the sizes of the Gram factors and polynomial expansions. Its precision also depends on which moment constraints we can afford. On the deep double well, the small residual at order 10 left most of the possible range of the mean unresolved. Estimating the two basin masses separately changed the result because the relative mass was the main source of uncertainty. That calculation required a useful partition and benefited from a symmetric base measure.

For the low-dimensional quartics, direct quadrature gave the smallest reported widths. The chain structure also permits an efficient transfer-matrix calculation, although we used it only for numerical references. The nine-dimensional grid illustrates a narrower use for sparse certificates. They ruled out much of the range of the mean at a budget where the implemented box subdivision gave no information about it. One grid and one quadrature implementation do not establish a dimension threshold. A comparison with quadrature that exploits the grid structure would address a different computational question.

The dense convergence theorem gives no rate. For a fixed sparse cover, increasing the order may never settle the sign of a mean. Nonpolynomial targets also require a uniform approximation bound. Subdivision with $n$ cells per coordinate costs $n^d$ boxes, and the host-library assumption remains even when the polynomial certificate is exact. A validated implementation of the elementary functions would remove that assumption. For unbounded moments one must also verify the boundary form in @eq:weighted and obtain a positive lower bound for the denominator. Without it, a narrow interval on the transformed scale gives little information about the original mean.

#heading(numbering: none)[AI assistance disclosure]

The author used Gemini 4 Neon and Gemini 4 Hydrogen for parts of the software, experimental harness, and manuscript draft, and OpenAI Codex for manuscript revision and numerical cross-checks.
