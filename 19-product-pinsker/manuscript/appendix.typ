#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

= The hypergraph input and Lemma 1 <app-lebedev>

== Lebedev's theorem

For a $k$-uniform hypergraph $cal(F) subset binom([n], k)$ write $d_i (cal(F))$ for the degree of vertex $i$ and $s(cal(F)) = sum_i d_i (cal(F))^2$ for its _score_. Let $P_k (n, e)$ be the largest score of a $k$-uniform family with $e$ edges on $n$ vertices. Lebedev @lebedev2026sum defines a recursive quantity $Q_k (n,e)$ as follows. Let $a$ be the largest integer with $binom(a,k) <= e$, put $t = e - binom(a,k)$ and $d = binom(a-1, k-1)$, and let
$ W_k (e) = a d^2 + 2(k-1) t d + t^2 + Q_(k-1)(a, t), $
$ Q_k (n, e) = max {W_k (e), n D_1^2 - 2 k e' D_1 + W_k (e')}, quad e' = binom(n,k) - e, quad D_1 = binom(n-1, k-1). $
The first expression is the score of a complete family on $a$ vertices together with $t$ edges that contain one further vertex, whose links form an extremal $(k-1)$-uniform family. The second is the score of the complement of such a family. Theorem 1.1 of @lebedev2026sum states that for each fixed $k >= 1$ there is $n_0 (k)$ such that $P_k (n, e) = Q_k (n, e)$ for all $n >= n_0 (k)$ and $0 <= e <= binom(n,k)$.

We use only Theorem 1.1. Corollary 1.2 of @lebedev2026sum concerns the edge numbers at which a given construction is the unique maximizer and is not needed. Lebedev's statement concerns integer degrees and an exact recursion. The continuous profile below, with exponent $2 - 1 slash k$, is our consequence of it.

== From the recursion to a continuous profile

Normalize the score by $sigma(cal(F)) = s(cal(F)) slash (n D_1^2)$ and the edge count by the density $v = abs(cal(F)) slash binom(n,k)$. Since $sum_i d_i = k abs(cal(F))$ and $n D_1 = k binom(n,k)$, the normalized degrees $d_i slash D_1$ have average $v$. Let
$ phi_k (v) = max {v^(2 - 1 slash k), 2 v - 1 + (1 - v)^(2 - 1 slash k)}, quad 0 <= v <= 1. $

#lemma(title: "Degree profile")[
  Let $k >= 1$ and $n >= max(n_0 (k), k)$. Every $k$-uniform family $cal(F)$ on $n$ vertices with edge density $v$ satisfies $sigma(cal(F)) <= phi_k (v) + 3 k slash n$.
]

#proof[
  For $k = 1$ the degrees are zero or one, so $sigma(cal(F)) = v = phi_1 (v)$. Let $k >= 2$ and $e = abs(cal(F))$. By Theorem 1.1, $s(cal(F)) <= P_k (n,e) = Q_k (n,e)$. We bound the two branches of $Q_k$.

  _Direct branch._ Put $q = binom(a,k) slash binom(n,k) <= v$. The identity $a binom(a-1, k-1) = k binom(a,k)$ gives $a d^2 slash (n D_1^2) = q^2 n slash a$. Sampling $k$ vertices without replacement, all of them lie in a fixed set of $a$ vertices with probability $q = product_(i < k) (a-i) slash (n-i) <= (a slash n)^k$. Hence $q^(1 slash k) <= a slash n$ and $q^2 n slash a <= q^(2 - 1 slash k) <= v^(2 - 1 slash k)$. For the other terms, $d <= D_1$. If $a = n$ then $t = 0$. Otherwise $t < binom(a+1,k) - binom(a,k) = binom(a, k-1) <= D_1$. The term $Q_(k-1)(a,t)$ is the score of a $(k-1)$-uniform family with $t$ edges, by the construction that defines the recursion. Every $r$-uniform family with $t$ edges has score at most $sum_i d_i t = r t^2$, since each degree is at most $t$. Therefore
  $ 2(k-1) t d + t^2 + Q_(k-1)(a,t) <= (2(k-1) + 1 + (k-1)) D_1^2 <= 3 k D_1^2, $
  which contributes at most $3 k slash n$ after normalization.

  _Reflected branch._ Complementation replaces $d_i$ by $D_1 - d_i$, so the reflected expression normalizes to $1 - 2(1-v) + W_k (e') slash (n D_1^2)$. The direct estimate at density $1 - v$ bounds this by $2 v - 1 + (1-v)^(2 - 1 slash k) + 3 k slash n$.
]

The Lean module `DegreeLimit.lean` proves Lemma 2 with the same error $3 k slash n$, taking Theorem 1.1 as the hypothesis `Overlap.MainClaim`. The module `AppliedOverlap.lean` discharges this hypothesis with Lebedev's formal proof.

== Proof of Lemma 1

Fix $m >= 2$; the case $m = 1$ is trivial because $g = ind_E$ and $Var g = u(1-u) = b(1-b)$. Let $X_1, X_2, dots$ be independent with the given law. For $n >= m$ let $cal(F)_n$ be the random family of $m$-subsets $S subset [n]$ for which $(X_i)_(i in S) in E$. This is well defined because $E$ is symmetric. Write $U_n$ for its edge density and $d_i$ for the degree of vertex $i$, and put $D_1 = binom(n-1, m-1)$.

_Density._ $EE U_n = u$. Two edges on disjoint index sets are independent, and two independent uniform $m$-subsets of $[n]$ intersect with probability at most $m^2 slash n$. Hence $Var U_n <= m^2 slash n$ and $U_n -> u$ in $L^2$.

_Degrees._ By Fubini's theorem on the product space, the section $g(x) = integral ind_E (x, x_2, dots, x_m) dif Q^(⊗(m-1))$ is measurable and satisfies $EE[ind_((X_j)_(j in S) in E) | X_i] = g(X_i)$ almost surely for every $m$-subset $S$ containing $i$, so $EE[d_i slash D_1 | X_i] = g(X_i)$. Jensen's inequality and exchangeability give
$ EE g(X_1)^2 = 1/n sum_(i=1)^n EE g(X_i)^2 <= EE[1/n sum_(i=1)^n (d_i / D_1)^2] = EE sigma(cal(F)_n) <= EE phi_m (U_n) + (3 m) / n $
for $n >= max(n_0 (m), m)$, because Lemma 2 applies pathwise to $cal(F)_n$ for every realization once $n >= max(n_0 (m), m)$. The function $phi_m$ is continuous and bounded on $[0,1]$, so $EE phi_m (U_n) -> phi_m (u)$ and $EE g(X_1)^2 <= phi_m (u)$.

_Branches._ Let $alpha = 2 - 1 slash m in [1, 2)$ and $h(u) = u^alpha - (1-u)^alpha - (2u - 1)$. Then $h(1 slash 2) = h(1) = 0$ and $h''(u) = alpha(alpha - 1)(u^(alpha - 2) - (1-u)^(alpha - 2)) <= 0$ on $[1 slash 2, 1]$ because $alpha - 2 < 0$. So $h >= 0$ there and $phi_m (u) = u^alpha$ for $u >= 1 slash 2$. By the symmetry $u <-> 1 - u$ of the two branches, $phi_m (u) = 2u - 1 + (1-u)^alpha$ for $u <= 1 slash 2$. In both cases $phi_m (u) - u^2 = b^alpha - b^2$ with $b = max(u, 1-u)$. Subtracting $u^2$ proves @eq-lemma1.

_Equality._ If $E$ is the event that all observations fall in a set of probability $r$, then $u = r^m$, $g(x) = r^(m-1) ind(x "in the set")$ and $EE g^2 = r^(2m-1) = u^alpha$. The complement has $g$ replaced by $1 - g$ and the same variance.~$square$

The argument uses only the limit $n -> infinity$ at fixed $m$, so the threshold $n_0 (m)$ of Theorem 1.1 imposes no restriction on $m$. It applies to atoms and to arbitrary ties.

== Two consequences

Write $z = 1 slash m$ and
$ F_z (b) = b^2 (b^(-z) - 1) / z, quad f(u)^2 = F_z (max(u, 1-u)), quad b_0 = (1 - z slash 2)^(1 slash z), quad eta_m^2 = F_z (b_0) = b_0^2 / (2 - z), $
with $F_0 (b) = -b^2 log b$ at $z = 0$. Lemma 1 reads $m Var g <= f(u)^2$. Differentiation shows that $F_z$ is maximized at $b_0$, so $0 <= f <= eta_m$. At fixed $b$, $F_z (b)$ increases with $z$ by the exponential series, so $eta_m$ decreases in $m$. For $z <= 1 slash 2$ we have $b_0 >= 9 slash 16$ and $eta_m < 0.46$. The uniform constant $m Var g <= (1 - 1 slash (2m))^(2m-1) slash 2 = eta_m^2$ is proved in Lean as `globalInequality`.

Take a centered sum $S$ of $m$ iid real variables with $Var S = 1$ and apply Lemma 1 to the event ${S > t}$, $t >= 0$. Cauchy--Schwarz against one summand gives $EE(S - t)_+ <= sqrt(F_z (b)) - t(1 - b)$ with $b = max(p, 1-p)$ and $p = Pr(S > t)$. Equality is attained by two-point summands built from the projection of an all-in-one-cell event. Thus two-point laws are extremal for the expected excess, and the largest value of $EE abs(S)$ is $2 eta_m$. Li and Prokhorov @li2024semiparametric already state this two-point reduction for iid sums with given first two moments and give the centered constant. Our finite-alphabet proof (`binaryTailComparison`, `sharpAbsoluteMoment` in Lean) is an independent check of that fact. We do not infer bounds on exceedance probabilities from it.

= Proof of Theorem 1 <app-thm1>

Throughout, $z = 1 slash m$ and $y, Lambda, a, b, M$ are as in @eq-params. Write $p_star = (1-a)^m$ and $q_star = (1-b)^m = p_star slash M$. We also use $alpha = e^(-(1-z)Lambda)$, $lambda = (1-a)^(m-1) slash y$ and
$ phi.alt(x) = integral_0^1 e^(u x) dif u, $
equal to $(e^x - 1) slash x$ for $x != 0$.

== Calculus for the candidate

The identities in @eq-params admit the continuation
$ a / z = (Lambda phi.alt(z Lambda)) / (e^y - 1), quad c = Lambda (1 - (y phi.alt(z Lambda)) / (e^y - 1)), quad log p_star = -a/z integral_0^1 (dif u) / (1 - u a), $ <eq-continuation>
which includes $z = 0$ by continuity. The inequalities $2 sinh(y slash 2) > y$ and $tanh(y slash 2) < y slash 2$ give $0 < Lambda < y slash 2$ and $0 < Lambda' = 1 slash y - 1 slash (e^y - 1) < 1 slash 2$. The ratio $y phi.alt(z Lambda) slash (e^y - 1)$ decreases strictly in $y$, because $1 slash y - 1 slash (1 - e^(-y)) < -1 slash 2$ and $phi.alt' slash phi.alt <= 1$. It falls from one to zero, since $phi.alt(z Lambda) <= M < 1 + y$. Hence $c$ increases smoothly from zero to infinity with positive derivative, which proves the bijection claimed after @eq-params.

Two further identities follow from the definitions: $(1-a) slash (1-b) = e^(z Lambda)$, so $q_star = p_star slash M$, and $b - a = y alpha b (1-b)$. The cost of the two-cell pair is $m kl(a,b) = m[a(z Lambda - y) + (1-a) z Lambda] = Lambda - m a y$. At the candidate the gradients in $(a,b)$ of the gap $(1-a)^m - (1-b)^m$ and of the cost $m kl(a,b)$ are $m lambda y (-1, alpha)$ and $m y(-1, alpha)$. They are proportional, and the candidate curve has slope $dif T_m slash dif c = lambda$.

== The case of one observation

For $m = 1$ take a test with $Q(B) = p$ and $P(B) = p - d$ that attains the distance $d > 0$. By the chain rule for divergence, $KL(Q ∥ P) >= kl(p, p - d)$, with equality if and only if the two conditional laws agree on $B$ and on its complement. Minimizing over $d < p <= 1$, the cost diverges at $p = d$, and its derivative tends to $+infinity$ at $p = 1$. Writing $y$ for the log odds ratio of $p$ and $p - d$, the derivative in $p$ is $y - p(1 - e^(-y)) slash (p - d)$. A zero gives $p slash (p - d) = M$ and @eq-params with $p = 1 - a$. Uniqueness and the full range follow from B.1. This is the result of @fedotov2003refinements.

For $m >= 2$ a binary law of the whole batch need not be an iid power, so the same reduction does not apply. The remaining sections treat $m >= 2$.

== Ordering the binary probabilities

For $u > -1$ define
$ R_0 (u) = integral_0^1 (1+u)^t dif t, quad S_0 (u) = integral_0^1 (1 + u) / (1 + t u) dif t. $
Their integrands are strictly concave in $u$ for $0 < t < 1$, so both functions are strictly concave with value one and derivative $1 slash 2$ at zero. Evaluation gives $R_0 (e^(-y) - 1) = 1 slash M$ and $S_0 (e^y - 1) = M$. The secant slopes from zero of $S_0^z$ on the positive side and of $R_0^z$ on the negative side are $a$ and $b$. For $0 < z <= 1$ these powers are still strictly concave. Hence $a$ decreases and $b$ increases in $y$ from the common value $z slash 2$, and
$ p_star >= b_0 >= q_star. $ <eq-order>
At fixed $y$, $a slash z$ and $a$ increase in $z$, so $p_star$ decreases by @eq-continuation, and so do $q_star$ and the candidate gap.

For $0 < z <= 1 slash 2$, $-y a' <= M a$ and $a <= (z slash 2) e^(-(1-z) y slash 2)$, using $e^y - 1 >= y e^(y slash 2)$ and $Lambda < y slash 2$. Thus
$ y (dif log lambda) / (dif y) <= -1 + ((m-1) M a) / (1-a) <= -1 + (1+y)/2 e^(-y slash 4) < 0, $
since the last positive term is at most $2 e^(-3 slash 4) < 1$. At $m = 1$, $lambda = 1 slash y$. The slope $lambda$ therefore decreases strictly in $y$, hence in $c$, and $T_m$ is strictly concave, with $-T''_m$ bounded below by a positive constant on compact budget intervals uniformly in $m$. The continuation @eq-continuation passes smoothly to $z = 0$, where $b_0 = e^(-1 slash 2)$.

== Existence of a maximizing pair <app-compact>

Write $v(c')$ for the candidate formula as a function of the cost. Fix $m >= 2$. Let $mu = Q + P$, $N = {dif Q slash dif mu = 0}$, let $P_perp$ be the restriction of $P$ to $N$ and $P_0 = P - P_perp$. Off $N$ put $X = log(dif P_0 slash dif Q)$, defined $Q$-almost surely. The singular mass is $sigma = 1 - EE_Q e^X$ and $c' = m KL(Q ∥ P) = -m EE_Q X$. We use the test
$ A_0 = {sum_i X_i < 0}, quad p = Q^(⊗ m)(A_0), quad q = P^(⊗ m)(A_0), quad T = p - q, $
which excludes all outcomes with a singular coordinate. Every integrable law of $X$ under $Q$ with $EE_Q e^X <= 1$ arises from some pair, by adding one singular outcome.

Suppose that $sup (T - v(c')) > 0$. Along a maximizing sequence the costs stay bounded because $v -> 1$. The laws of $X$ are tight by the bounded negative first moments and $EE_Q e^X <= 1$, and $EE_Q X ind_(X > K) <= K e^(-K)$ for $K >= 1$. The cost is therefore lower semicontinuous under weak convergence and the constraint $EE_Q e^X <= 1$ is closed. The quantity $T = EE_(Q^(⊗ m)) [1 - e^(sum X_i)]_+$ is weakly continuous in the law of $X$ because $(1 - e^(sum x_i))_+$ is bounded and continuous and weak convergence passes to finite products. Hence the supremum is attained, and at a positive excess the cost is positive. Once the inequality is proved, the same argument applied at a pair with equality at positive cost shows that it is a global maximizer of the excess.

For the stability proof in @app-stability we allow an extra term $-nu m H_alpha$ with $nu >= 0$, $0 < alpha <= 1$ fixed, and a smooth increasing charge of the cost in place of $v(c')$. We write $ell > 0$ for the derivative of the charge at the maximizing pair. In the main proof $nu = 0$ and $ell = lambda$ at the actual cost. In all the variations below the old test $A_0$ gives a lower bound on the new distance.

== First variations <app-variations>

_Equivalence._ If $sigma > 0$, put $Q_h = (1-h) Q + h P_perp slash sigma$. The distance falls by at most $m h$ and the weighted test changes by at most $h$. The marginal divergence changes by
$ (1-h) log(1-h) - h KL(Q ∥ P) + h log(h slash sigma), $
whose right derivative at $h = 0$ is $-infinity$. This contradicts maximality, so $sigma = 0$ and the laws are equivalent.

_A new atom._ Add a point of masses $h$ and $h e^x$ under $Q$ and $P$, $x > 0$, scaling the existing parts down proportionally. The old test, excluding every tuple with the new point, gives a gap derivative $m(e^x q - p)$. The cost derivative is $m(chi(x) - c' slash m)$. The old contribution to the weighted test is at most $(1-h) H_alpha$, and the new part is at most $alpha h e^x$. Therefore
$ (ell - q + nu alpha) e^x >= ell (1 + x + c' slash m) - p. $ <eq-atom>

_The density with the test fixed._ Take $x = p slash ell$ in @eq-atom at a positive gap. Then $ell - q - nu alpha >= ell e^(-p slash ell) - 2 nu alpha$, whose right side has a uniform positive lower bound for $ell$ in a compact positive interval and small $nu$. Next take $P_h = (1 + h omega) P$ for bounded $omega$ with $EE_P omega = 0$. Write $W = dif Q slash dif P$ and let $g$ be the probability of $A_0$ under $P^(⊗ m)$ conditional on one coordinate. The fixed-test gap and the total cost have derivatives $-m EE_P g omega$ and $-m EE_P W omega$. For $nu = 0$, taking both signs of $omega$ gives $g = q + ell(W - 1)$ almost surely. For $nu > 0$ the right derivative of $H_alpha$ is $alpha EE_P [ind_(W < alpha) omega + ind_(W = alpha) omega_+]$. With $U = ell W - g - nu alpha ind_(W < alpha)$ we get $EE_P U omega <= nu alpha EE_P ind_(W = alpha) omega_+$. Taking $omega$ as a difference of normalized indicators of two sets of positive measure shows that the essential supremum of $U - nu alpha ind_(W = alpha)$ on any set is at most the essential infimum of $U$ on any other. Hence for some constant $beta$
$ g = ell W - beta - nu alpha tau, quad ind_(W < alpha) <= tau <= ind_(W <= alpha). $
In particular $W$ is bounded, $beta >= ell - q - nu alpha$, and for two independent copies $abs(g - g') >= ell abs(W - W')$ because the increments of $tau$ have the opposite sign. Put $kappa = (q + nu alpha) slash ell$. For $nu = 0$, and for the small penalties of @app-stability, $kappa < 1$. Lemma 1, applied under $P^(⊗ m)$ to $A_0$, gives
$ W >= 1 - kappa, quad m Var_P W <= f(q)^2 / ell^2. $ <eq-support>

== Spending the divergence budget

Let $A = z f(q)^2 slash (kappa ell^2)$ and
$ h(kappa, A) = integral_0^1 (1 - u) / ((1 - kappa u)(1 + A u)) dif u. $
Interpolate $w log w$ by a quadratic that agrees with it at $1 - kappa$ and agrees in value and derivative at $1 + A$. The error has the sign of $-(w - 1 + kappa)(w - 1 - A)^2$ because the third derivative of $w log w$ is negative. The interpolant has a positive quadratic coefficient. Its expectation is largest at the largest variance $kappa A$ allowed by @eq-support, attained with masses $A slash (kappa + A)$ and $kappa slash (kappa + A)$ at the two nodes. There
$ EE_P W log W = (A(1-kappa) log(1-kappa) + kappa(1+A) log(1+A)) / (kappa + A) = kappa A h(kappa, A). $
Since $c' = m KL(Q ∥ P) = m EE_P W log W$, multiplying by $m ell^2$ gives
$ ell^2 c' <= f(q)^2 h(kappa, A). $ <eq-budget>
No differentiation of the optimal test was needed, and the inequality includes atoms on a tie. For $nu = 0$ put $w = 1 slash lambda$, so that $kappa = q w$ and $A = z w f(q)^2 slash q$.

== A tilt that keeps the event above one half <app-tilt>

Choose $0 < t < 2 slash 3$ by $phi.alt(t y slash 2) = 2(M - 1) slash y$ and write $j = e^(t y slash 2) = 1 + t(M-1)$. To see that $t$ exists and decreases in $y$, compare
$ (phi.alt(t y slash 2) - 1) / y = (2(M - 1 - y slash 2)) / y^2. $
The left side increases in both arguments and tends to $t slash 4$ as $y -> 0$. With $u = y slash 2$ the right side equals $(u cosh u - sinh u) slash (2 u^2 sinh u)$, which decreases from $1 slash 6$. Indeed its numerator and denominator have positive power series starting at degree three with coefficient ratios $1 slash [2(2n+3)]$, $n >= 0$, strictly decreasing, and pairing higher and lower powers in the derivative proves the claim. Thus $t$ decreases from $2 slash 3$. Also $phi.alt(t y slash 2) < 2$, so $t y slash 2 < 1.3$ and $j < 4$.

#lemma(title: "Two contacts")[
  For every real $u$,
  $ (e^(t u slash 2) - 1)^2 <= B_y chi(u), quad B_y = (1 - e^(-t y slash 2))^2 / chi(-y) = (t(j-1)) / (j^2 (1 - e^(-y))), $
  with equality exactly at $u = 0$ and $u = -y$. The constant $B_y$ decreases in $y$ and tends to $2 slash 9$ as $y -> 0$.
]

#proof[
  The choice of $t$ gives equal values and equal derivatives of both sides at $0$ and $-y$. The second derivative of the difference is a combination of three distinct exponentials. Divide by the lowest one and differentiate. Two terms remain, with at most one zero. Counting multiplicities with Rolle's theorem, the difference has at most four zeros. Both contacts are double zeros, and the difference is positive in the right tail, so it is positive away from the contacts. The ratio $B_y$ decreases in $y$ because the left side increases with $t$ at each fixed $u != 0$.
]

Put $Z = e^(t X slash 2)$ and let $theta$ be the angle between $1$ and $Z$ in $L^2(Q)$. The distance from $1$ to the span of $Z$ is at most its distance to $Z$. With $EE_Q chi(X) = c' slash m - sigma$, Lemma 3 gives
$ sin^2 theta <= EE_Q (1 - Z)^2 <= B_y c' slash m. $ <eq-angle>

#lemma(title: "Scalar crossing")[
  Let $m >= 2$, take the cost $c' = c$ and $w = 1 slash lambda$. If $p >= q + p_star - q_star$, $0 < q w < 1$ and @eq-budget holds with $nu = 0$, $ell = lambda$, then
  $ p > 1/2 + 2 sqrt(m) eta_m theta. $
  The conclusion holds with a positive margin at the candidate, uniformly in $m >= 2$ for $c$ in compact positive intervals.
]

@app-crossing reduces Lemma 4 to a scalar inequality in $(y, z)$, proves it analytically for $y <= 1 slash 128$ and $y >= 16$, and verifies the middle range by exact interval arithmetic.

== The sharp bound <app-sharp>

Assume $p > 1 slash 2 + 2 sqrt(m) eta_m theta$. Let $s_u = (L_u^2 Q)^(⊗ m)(A_0)$ along the unit-speed arc of square roots from $1$ to $Z slash norm(Z)_2$,
$ L_u = (sin(theta - u) + sin(u) Z slash norm(Z)_2) / sin(theta), quad 0 <= u <= theta. $
When $theta > 0$ the arc stays positive and its square is differentiable in $L^1$. With $g_u$ the probability of $A_0$ conditional on one coordinate under the new law,
$ s'_u = 2 m integral (g_u - s_u) L_u L'_u dif Q. $
Since $⟨L_u, L'_u⟩ = 0$, Cauchy--Schwarz and Lemma 1 give $abs(s'_u) <= 2 sqrt(m) f(s_u) <= 2 sqrt(m) eta_m$. Thus $s_u > 1 slash 2$ along the arc, and with $d = 1 slash (2m)$ we get $abs((arccos(s_u^d))') <= 1$. Indeed on this branch the variance factor is $s_u^2 (s_u^(-1 slash m) - 1)$. If $p = 1$ the event has full measure along the arc, and a zero angle uses only the endpoint.

Integrating, using the cosine addition formula and multiplying by $norm(Z)_2$, Hölder's inequality on $A_0$ gives the left inequality below. The intermediate moment is $(EE_(Q^(⊗ m)) ind_(A_0) e^(t sum X_i))^d$, which is valid with singular mass outside $A_0$. Two-dimensional Cauchy--Schwarz gives the right inequality for every constant $B$:
$ p^((1-t) d) q^(t d) >= p^d EE_Q Z - sqrt(1 - p^(2d)) sd_Q Z >= B p^d - norm(Z - B)_2. $ <eq-holder>
Set $L = e^(-t z Lambda slash 2)$, $B = L j$, $K = (B - L) p_star^d$, $A_y = j^2 B_y$ and
$ Psi_y (u) = A_y chi(u - y) - j^2 (e^(t(u-y) slash 2) - 1)^2. $
By Lemma 3 this function has double zeros at $0$ and $y$ and is positive elsewhere. Subtract the second moment from its value $K^2$ under the binary experiment. Direct expansion, allowing $c' != c$, gives
$ Delta = K^2 - norm(Z - B)_2^2 = L^2 [EE_Q Psi_y (X + z Lambda) + A_y (e^(z Lambda - y) sigma + (c - c') / m)]. $ <eq-Delta>
Using $sqrt(K^2 - Delta) <= K - Delta slash (2K)$ and $n = 1 slash (t d)$, @eq-holder yields
$ q >= p [B - K p^(-d) + Delta / (2 K p^d)]_+^n. $ <eq-qlower>
For $c' <= c$ we drop the nonnegative $Delta$ term. The resulting function of $p$ has value $q_star$ and derivative $(1 + (j-1) slash t) slash M = 1$ at $p_star$, and it is strictly convex wherever positive. With $U = j - (j-1)(p_star slash p)^d > 0$, its second derivative is
$ (n d (j - U) U^(n-2)) / (M p) [(1-d) U + (n-1) d (j - U)] > 0. $
The slope vanishes at the cutoff of the positive part. Hence the function lies above its tangent at $p_star$, which is $p - (p_star - q_star)$, and $p - q <= p_star - q_star$.

#remark(title: "The branch condition is needed")[
  The first inequality of @eq-holder can fail without $p > 1 slash 2$. Take $m = 2$, a cell $S$ with $Q(S) = 4 slash 5$, and likelihood ratios $1001 slash 1000$ on $S$ and $249 slash 250$ off it. The optimal test is $A_0 = (S times S)^c$ with $p = 9 slash 25$ and $q = 1 - (1001 slash 1250)^2$. At $t = 1 slash 2$ one checks $(p q)^(1 slash 8) < sqrt(3 slash 5)(4h + l) slash 5 - sqrt(2 slash 5) dot 2(h - l) slash 5$ with $h = (1001 slash 1000)^(1 slash 4)$, $l = (249 slash 250)^(1 slash 4)$. The same event shows that the direct branch of Lemma 1 alone is not enough: with $r = 4 slash 5$ and the complement, $u = 9 slash 25$ and $EE g^2 - u^(3 slash 2) = 2 slash 125 > 0$. The checker `product_review` verifies both facts in exact arithmetic.
]

== Equality and conclusion

Suppose the excess $T - v(c')$ had a positive supremum. Take a maximizing pair (B.4) and put $c = c'$. Appendices B.5 and B.6 give @eq-budget and the probability constraints of Lemma 4. Lemma 4 gives the branch condition of B.8, and B.8 then gives $T <= v(c)$, a contradiction. Hence $T <= T_m (c')$, and since $T_m$ is increasing, $T <= T_m (c)$ whenever $c' <= c$.

At a pair with equality and positive cost the same argument applies, because the excess is now maximal at zero. The tangent in B.8 is strict away from $p_star$, so equality forces $Delta = 0$. By @eq-Delta, $sigma = 0$ and $X$ takes only the values $-z Lambda$ and $y - z Lambda$, the double zeros of $Psi_y$. The normalization $EE_Q e^X = 1$ fixes their probabilities at $1 - a$ and $a$. Equality also forces $c' = c$ because $T_m$ is strictly increasing. Conversely, every pair of this form has $TV(Q^(⊗ m), P^(⊗ m)) = (1-a)^m - (1-b)^m$, since its likelihood ratio depends only on the count $J$. This proves Theorem 1.~$square$

= The scalar crossing lemma <app-crossing>

== Reduction to two variables

Use the notation of @eq-params for $m >= 2$ or its limit, and set
$ kappa_star = (1-a)(1 - e^(-y)), quad A_star = e^(z Lambda) - 1, quad w = 1/lambda = y (1-a) / p_star. $
At the binary candidate $W = dif Q slash dif P$ takes the values $1 - kappa_star$ and $1 + A_star$. Direct substitution gives $kappa_star = q_star w$ and $A_star slash kappa_star = q_star^(-z) - 1$, and the variance is $kappa_star A_star = z w^2 F_z (q_star)$. Consequently @eq-budget with $nu = 0$, $ell = lambda$ and $c' = c$ reads
$ F_z (q_star) h(kappa_star, A_star) = c / w^2 <= f(q)^2 h(q w, z w f(q)^2 / q). $ <eq-scalar>
All identities extend to $z = 0$ by continuity. The left side uses the exact branch of the binary experiment, and only the right side needs an upper bound.

Let $u = B_y c$, $J = z u$, $v = p_star - q_star$ and, for $J < 1$,
$ Q_0 = 1/2 - v + 2 eta_m sqrt(u) (1 + J / (6(1 - J))). $
It suffices to show that @eq-scalar and $0 < q w < 1$ imply
$ J < 1, quad q > Q_0. $ <eq-goal>
Indeed, the coefficients of the arcsine series after the linear term decrease from $1 slash 6$, which gives $arcsin x <= x(1 + x^2 slash (6(1 - x^2)))$ for $0 <= x < 1$. Combined with @eq-angle and $p >= q + v$ this yields Lemma 4. For the uniform statement note that the reciprocal ranks $z = 1 slash m$ accumulate only at zero, which is included. The strict comparison at the candidate is continuous in the cost and in $z$ on this compact set.

_Eliminating $q$._ If $Q_0 > 0$ and $q <= Q_0$, put $rho_0 = 1 - (1 - Q_0 - b_0)_+^2 slash eta_m^2$. The curvature $F''_z$ equals $-2$ at $b_0$ and decreases for $b >= b_0$, also at $z = 0$. Hence $f(q)^2 slash eta_m^2 <= rho_0$. Divide the right side of @eq-scalar by $eta_m^2$. It is at most
$ rho_0 h(min(1, w Q_0), z w eta_m^2 rho_0 slash Q_0). $ <eq-rho0>
Indeed $s h(kappa, c_0 s)$ increases in $s >= 0$ for fixed $kappa, c_0 >= 0$, directly from the integral. We replace the normalized variance by its upper bound in both positions at once, then increase $kappa$ and decrease the coefficient of $s$. Replacing the two occurrences by separate upper bounds would not be justified.

== The two tails

Let $delta = log(b_0 slash q_star)$. By @eq-order, $0 <= delta <= Lambda$. Evaluation gives
$ (F_z (q_star)) / eta_m^2 = e^(-2 delta) [1 + 2 delta phi.alt(z delta)] >= e^(-2 delta)(1 + 2 delta + z delta^2) >= 1 - 2 delta^2. $ <eq-tailratio>
The middle expression decreases in $delta$ and increases in $z$. The last step integrates the derivative of $e^(-2 delta)(1 + 2 delta)$.

_Small log odds, $0 < y <= 1 slash 128$._ Since $tanh(y slash 2) < y slash 2$, $M >= 1 + y slash 2$, hence $1 - y slash (e^y - 1) = 1 + y - M <= y slash 2$. Then @eq-continuation gives $c <= y^2 slash 4$, $u <= y^2 slash 18$, $J < 1 slash 100$ and $Q_0 < 0.515$. Also $q_star >= (9 slash 16) e^(-y slash 2) > 0.555$ and $A_star < 0.01$. If $q <= 0.515$, replace $f(q)^2 slash eta_m^2$ by one in both places on the right of the normalized @eq-scalar. Then $z w eta_m^2 slash q >= z w F_z (q_star) slash q_star = A_star$, also at $z = 0$. Moreover $kappa_star - q w > 0.04 y$ since $w >= y$. Integrating $u(1-u) slash (1 + A_star)$ shows $partial_kappa h(kappa, A_star) >= 1 slash (6(1 + A_star))$. The normalized right side is therefore smaller than $h(kappa_star, A_star)$ by more than $0.04 y slash (6 dot 1.01) > y^2 slash 2$, which contradicts @eq-tailratio because $delta <= y slash 2$ and $h <= 1$. This proves @eq-goal.

_Large log odds, $y >= 16$._ Then $a slash z <= (y slash 2) e^(y slash 4) slash (e^y - 1) < 1 slash 1000$ by @eq-continuation and logarithmic differentiation. Bernoulli's inequality gives $p_star >= 1 - a slash z > 0.999$, and $M > y$ gives $v > 0.936$. The definitions and Lemma 3 imply $u <= log(1+y) slash (y - 1) < 1 slash 5$ by monotonicity on this tail. Hence $J < 1 slash 10$, the correction after $1 slash 2 - v$ in $Q_0$ is less than $0.436$ because $eta_m < 0.46$, and $Q_0 < 0$. All decimal bounds stand for rationals.

== An integer interval cover <app-cover>

On the closed strip $1 slash 128 <= y <= 16$ we verify @eq-goal by interval arithmetic. The checker is `code/checks/crossing/check.py`. It starts from the eleven doubling intervals in $y$ and the full set of ranks $m >= 2$ together with $z = 0$. A box encloses $[l, r]$ in $y$ and $[a_1, b_1]$ in $z$. Every comparison rounds outward, and no lower bound is ever substituted where an upper bound is needed.

+ _Corners._ Use $(l, b_1)$ for lower bounds on $v$ and $kappa_star$, $(r, a_1)$ for an upper bound on $c$, and $(r, b_1)$ for upper bounds on $A_star$ and $-log q_star$. Lower and upper values of $-log p_star$ come from $(r, a_1)$ and $(l, b_1)$, by B.1 and B.3. Use separate endpoint bounds in $w = y exp((1-z)(-log p_star))$, the two endpoints in $z$ for $eta_m^2$, and $a_1$ for an upper bound on $b_0$.
+ _Angle._ The largest $B_y$ on the box is $B_l$. Put $T_0 = 2(M(l) - 1) slash l$ and $x = t(l) l slash 2$. Start with the upper root $l slash 3$. In seventeen bisection steps accept a smaller upper bound only when a lower degree-ten series bound for $phi.alt$ there reaches an upper bound for $T_0$. Use $1 - e^(-x) = x T_0 slash (1 + x T_0)$ and Lemma 3, with the independent cap $2 slash 9$.
+ _Reduction._ Bound $u$ and $J$ above and require $J < 1$. Combine with an upper bound on $eta_m^2$ and a lower bound on $v$ to bound $Q_0$ above. If $Q_0 <= 0$ the box passes. Otherwise bound $delta$ above with the upper $-log q_star$ and lower $-log b_0$. With this $delta$ and $z = a_1$ take the middle lower bound of @eq-tailratio and multiply by $h$ at the lower $kappa_star$ and upper $A_star$.
+ _Comparison._ In @eq-rho0 use the upper $Q_0$ and the upper $rho_0$ computed from the upper $eta_m^2$ and $b_0$. Increase the first argument of $h$ using the upper $w$. In the second argument use $a_1$, the lower $w$, the lower $eta_m^2$ and the upper $Q_0$. Use the same upper $rho_0$ inside and outside $h$. Require the upper result to lie strictly below the preceding lower bound.
+ _Splitting._ With $S = 2^80$ and scaled integer endpoints, split $y$ at the integer midpoint if the rank is fixed or $(r - l) S > (b_1 - a_1) l$. Otherwise split the integer ranks after $floor(2 S slash (a_1 + b_1))$. Round reciprocal endpoints outward and include zero in the unbounded child. Reject any unresolved box at depth 36.

All primitive bounds use integers in units of $2^(-80)$. For $0 <= x <= 16$, $exp(x slash 16)$ is evaluated by its series through degree 25, with twice the next term as a bound on the remainder, and squared four times with outward rounding. For $x >= 1$ the logarithm uses five enclosing square roots, $u = (x^(1 slash 32) - 1) slash (x^(1 slash 32) + 1) <= 1 slash 4$, and $64 sum_(j <= 20) u^(2j+1) slash (2j+1)$ with remainder at most $128 u^43$. The function $h$ is evaluated by partial fractions,
$ (kappa + A) h(kappa, A) = ((1-kappa) log(1-kappa)) / kappa + ((1+A) log(1+A)) / A, $
with continuous limits at $kappa = 1$ and $A = 0$. The passing certificate has 10,925 accepted leaves and 21,839 box tests including parents, with maximum depth 22. A second certificate (`code/checks/crossing_joint`) uses a joint variance and divergence estimate and closes 2,798 boxes with 5,589 tests, covering all real reciprocal ranks in $[0, 1 slash 2]$. It proves a different sufficient condition for the same branch. This completes the proof of Lemma 4.~$square$

= Proofs of Proposition 1 and Theorem 2 <app-poisson>

_Proposition 1, part 1._ Continuity, monotonicity and strict concavity follow from B.1 and B.3. As $y -> infinity$, $a -> 0$ and $M -> infinity$, so $T_m (c) -> 1$.

_Part 2._ Hold the two probabilities $e^(-x) > e^(-s)$ of the event ${J = 0}$ fixed, $0 < x < s$. A two-cell realization at rank $m = 1 slash z$ costs
$ C_z (x, s) = kl(e^(-z x), e^(-z s)) / z = integral_x^s (1 - (1 - e^(-z x)) / (1 - e^(-z u))) dif u, $ <eq-Cz>
as one sees by differentiating in $s$ and using equality at $s = x$. At each $u > x$ the integrand decreases strictly in $z$, because $w slash (e^(z w) - 1)$ decreases in $w$. At a smaller batch size one can therefore keep the same two probabilities, which costs strictly less, and spend the rest of the budget on decreasing $e^(-s)$. This strictly increases the gap, so $T_m (c) < T_(m') (c)$ for $m' < m$.

_Part 3._ As $c arrow.b 0$ we have $y -> 0$, and B.1 gives $a -> z slash 2$, $m a -> 1 slash 2$. To first order $b - a = a(e^(y - z Lambda) - 1) = a y (1 - a) + O(y^2)$ because $Lambda = y slash 2 + O(y^2)$ and $z slash 2 = a + o(1)$. Then $T_m (c) = m(1-a)^(m-1)(b-a)(1 + O(y)) = (1-a)^m y slash 2 (1 + o(1))$ and $c = m(b-a)^2 slash (2 a(1-a)) (1 + O(y)) = y^2 (1-a) slash 4 (1 + o(1))$. Eliminating $y$ gives $T_m (c)^2 slash c -> (1 - 1 slash (2m))^(2m-1)$. The same computation at $z = 0$ gives $V(c) slash sqrt(c) -> e^(-1 slash 2)$.~$square$

The limit in part 3 can also be read off the small-perturbation regime directly. For Bernoulli laws $a$ and $b = a + delta$, the test ${J = 0}$ gives $m(1-a)^(m-1) delta$ to first order while $m kl(a,b) tilde m delta^2 slash (2 a(1-a))$. Maximizing $m a (1-a)^(2m-1)$ over $a$ gives $a = 1 slash (2m)$, the same cell as in the equality case of Lemma 1.

_Theorem 2._ At $z = 0$, @eq-Cz reads $C_0 (x, s) = s - x - x log(s slash x) = KL(Pois(x) ∥ Pois(s))$. With $Y$, $A$ and $B$ as in Theorem 2, @eq-continuation at $z = 0$ gives $A = lim m a$ and $B = lim m b$, and
$ lim_(m -> infinity) T_m (c) = e^(-A) - e^(-B) = V(c). $
This is the TV distance between Poisson counts with means $A$ and $B$; the test accepts $Q$ at zero. For any pair of Poisson laws with means $x, s >= 0$, $Pois(x)$ is the law of a sum of $m$ independent $Pois(x slash m)$ counts and $m KL(Pois(x slash m) ∥ Pois(s slash m)) = KL(Pois(x) ∥ Pois(s))$. Data processing gives $TV(Pois(x), Pois(s)) <= T_m (KL(Pois(x) ∥ Pois(s)))$ for every $m$, hence $<= V(KL(Pois(x) ∥ Pois(s)))$. So no Poisson pair within the budget beats $V(c)$. We make no claim about general infinitely divisible limit experiments.

Uniformly on compact budget intervals the solution of @eq-continuation is smooth through $z = 0$. Expanding @eq-Cz gives $C_z (x, s) = C_0 (x, s)(1 - z x slash 2) + O(z^2)$. At $(A, B)$ the gradients of the gap $e^(-x) - e^(-s)$ and of the limiting cost are proportional with factor $V'(c) = e^(-A) slash Y$. Differentiating the active constraint in $z$ and then the gap gives @eq-expansion.~$square$

= Proof of Theorem 3 <app-stability>

Fix a compact $I subset (0, infinity)$ and the reference budget $c in I$ with $y, Lambda, a, b, alpha, lambda$ as before. Let $c'$ be the actual cost, $e_0 = c' - c$,
$ R_c = e_0 + m y (H_star - H_alpha), quad G_c = T_m (c) + lambda e_0 - T. $
We prove $G_c asymp_I R_c + min(e_0^2, abs(e_0))$. Theorem 3 follows by adding $lambda(c - c')$ and using $R_c + c - c' = m y (H_star - H_alpha)$ when $c' <= c$.

== An exact residual

Put $U = X + z Lambda$. For a label $i in {0, 1}$ that assigns any singular mass to the upper cell, expanding $m EE_Q chi(U - y i) + m e^(z Lambda - y) sigma$ with $y alpha = e^(z Lambda)(1 - e^(-y))$ and $y alpha b = e^(z Lambda) - 1$ gives exactly $e_0 + m y [H_star - (alpha P(i = 1) - Q(i = 1))]$. Since $chi(U) - chi(U - y) = e^U (1 - e^(-y)) - y$, the minimizing label is $i = ind(X > (1-z) Lambda)$ on the ordinary part, and either label works on a tie. Hence
$ R_c = m EE_Q min(chi(U), chi(U - y)) + m e^(z Lambda - y) sigma >= 0. $ <eq-residual>
Uniform strict concavity (B.3) gives $G_c >= T_m (c) + lambda e_0 - T_m (c') >= C_I min(e_0^2, abs(e_0))$. At rank one $R_c = y G_c$, which proves the claim for $m = 1$.

== A local estimate on the good branch

For $m >= 2$, at $c' = c$ and under the branch condition of B.8, @eq-Delta and @eq-qlower imply $G_c >= C_I R_c$ directly. The function $Psi_y (u)$ is comparable to $min(chi(u), chi(u - y))$ uniformly on the line: the ratio has positive limits at the two double contacts and at both tails, uniformly in $y$ on compact sets. The derivative in $Delta$ of the right side of @eq-qlower at zero is bounded below by a uniform multiple of $m$. Indeed $p >= 1 slash 2$, $2^d < 6 slash 5$ and $j < 4$ give $U_0 = j - (j-1)(p_star slash p)^d > 2 slash 5$ with $U_0 = 1 + O_I (1 slash m)$, and $(L U_0)^(n-1)$ is bounded below because $L^n = 1 slash M$ and $n asymp_I m$. Convexity in $Delta$ proves the estimate.

== From local to global

Suppose no positive multiple of $R_c$ bounds $G_c$ uniformly. For $epsilon arrow.b 0$ choose ranks and reference budgets in $I$ at which the supremum of
$ -G_c + epsilon R_c = T - T_m (c) - (lambda - epsilon) e_0 + epsilon m y (H_star - H_alpha) $
is positive. It is attained at each rank: $H_alpha = alpha - EE_Q min(1, alpha e^X)$ is weakly continuous in the law of $X$, $lambda - epsilon$ stays uniformly positive, and $m y H_star$ is bounded since $m a$ and $m b$ are. Apply B.4. At a maximizer $(lambda - epsilon) e_0 <= 1 + epsilon m y H_star$, so $e_0$ and $R_c$ are bounded and $G_c -> 0$, hence $e_0 -> 0$ and $p - q - T_m (c) -> 0$.

Use B.5 and B.6 with $nu = epsilon y$ and $ell = lambda - epsilon$. The gap stays positive, and @eq-atom gives $kappa <= 1 - delta$ eventually for a uniform $delta > 0$. Since $log W <= W - 1$, @eq-support gives $c' <= m EE_P (W-1)^2 <= f(q)^2 slash ell^2$. As $f(q)^2 <= q(1-q)$, $q$ stays away from zero and one. Take a convergent subsequence of $z, c, c', p, q$. At the limit $z = 0$ or $z = 1 slash m$ for an integer $m >= 2$, @eq-budget becomes the cost constraint of Lemma 4, and $p = q + T_m (c)$. The strict comparison of Appendix C and continuity give the branch condition for all late terms, using @eq-angle at the actual cost $c'$. The local estimate gives $G_(c') >= C_I R_(c')$.

To return to the reference budget $c$ in @eq-residual, keep the minimizing labels for $c'$. The upper label has probability $O_I (1 slash m)$ under $Q$ because its log cutoff is uniformly positive and $m EE_Q chi(X) <= c'$. The reference log levels move by $O_I ((z + i) abs(e_0))$ by smooth inversion. For bounded $b'$, $chi(a' + b') <= C(chi(a') + b'^2)$ by Taylor expansion near zero and the two tails. Thus $R_c <= C'_I (R_(c') + e_0^2)$, and the tangent loss $G_c - G_(c')$ controls $e_0^2$. This contradicts the positivity of $-G_c + epsilon R_c$.

== The reverse comparison

If $abs(e_0) >= 1$, then $G_c = O_I (abs(e_0))$. Otherwise let $r$ and $s$ be the probabilities under $Q$ and $P$ of the minimizing upper cell in @eq-residual. For $m >= 2$, $m(r + s)$ is bounded, since $chi(X)$ dominates a positive multiple of $1 + e^X$ on this cell and $m sigma <= c'$. Put $L_i = y i - z Lambda$. The inequality $(e^(u slash 2) - 1)^2 <= chi(u)$ gives
$ m integral (sqrt(dif P) - e^(L_i slash 2) sqrt(dif Q))^2 <= C_I R_c, $
with square roots of densities against any common dominating measure. Restricting to the upper cell and using the reverse triangle inequality for square roots gives $m abs(s - e^(y - z Lambda) r) <= C'_I sqrt(R_c)$. The exact residual identity gives $m[(r - a) - alpha (s - b)] = (R_c - e_0) slash y$. The factor $alpha e^(y - z Lambda) = e^y slash M$ is uniformly separated from one. Since $R_c$ is bounded, the two comparisons imply
$ m (abs(r - a) + abs(s - b)) <= C''_I (sqrt(R_c) + abs(e_0)). $ <eq-cells>
The test of no upper labels gives $T >= (1-r)^m - (1-s)^m$. Its first-order change from the candidate gap is $lambda(e_0 - R_c)$, and each second derivative is bounded by $m^2$. Taylor's theorem and @eq-cells give $G_c <= C(R_c + e_0^2)$.~$square$

= Proof of Theorem 4 <app-fixed>

We keep the notation of Appendices B and E: $z = 1 slash m$, $y, Lambda, a, b, alpha, lambda$ at the budget $c$, $X = log(dif P_0 slash dif Q)$ and singular mass $sigma$. All bounds are uniform for $c in I$. Write $L_K$ for the output law of a selector $K$ and $T = TV(Q^(⊗ m), P^(⊗ m))$ for the pair at hand.

== The lower bound

Take $(r, s) in cal(C)$ and a pair whose likelihood ratio is constant on a cell of probabilities $r$ under $Q$ and $s$ under $P$ and constant on its complement. Every output misses the cell whenever the pool does, which has probability $(1-r)^(m+k)$, while $P^(⊗ m)$ misses it with probability $(1-s)^m$. This lower bound holds for informed selectors as well. At $r = 0 < s < 1$ the pair is not equivalent, but equivalent two-cell pairs with slightly larger $r$ approach the same gap at lower cost. The maximum over $cal(C)$ exists by compactness.

== Reduction to near-maximal inputs

#lemma(title: "Protection rules")[
  Let $K$ be any rule that keeps one index chosen by some measurable procedure, fills the other $m - 1$ places uniformly without replacement and shuffles. Then $R_K <= T + k slash (m+k)$. Moreover $B_(m,k)(c) >= T_m (c) - O_I (rho)$. Consequently, along any sequence with $rho -> 0$ on which such a rule has risk at least $B_(m,k)(c)$, the deficit $gamma = T_m (c) - T$ is $O_I (rho)$.
]

#proof[
  Couple $K$ with a uniform subset of $m$ indices. If the protected index is absent from the subset, replace a uniformly chosen member by it. By symmetry this produces the conditional law of $K$ given the protected index, and the replacement happens with probability $k slash (m+k)$. Uniform sampling has output law $Q^(⊗ m)$, which proves the first claim. The second follows by evaluating the objective in @eq-Bmk at the optimal $(a, b)$ of Theorem 1: $(1-a)^(m+k) >= (1-a)^m (1 - k a)$ and $m a$ is bounded on $I$. The third combines the two with $T <= T_m (c)$.
]

It therefore suffices to study sequences with $gamma = O(rho)$.

== The cost of variation within a cell

Use the minimizing labels $i$ of @eq-residual, with cell probabilities $r$ and $s$ under $Q$ and $P$. This partition is used only in the proof. By Theorem 3 and @eq-cells,
$ c - c' = O(gamma), quad m(abs(r - a) + abs(s - b)) = O(sqrt(gamma)). $
Define the cost, the total low log gap and the log odds of the two actual cells,
$ c_B = m kl(r, s), quad d_B = m log((1-r) / (1-s)), quad Y = log((s(1-r)) / (r(1-s))). $
For small $gamma$ both cells have positive probability. $Y$ and $d_B$ differ from $y$ and $Lambda$ by $O(sqrt(gamma))$, and $d_B$ and $Y - d_B$ stay bounded away from zero. With $u_i = i Y - z d_B$ the within-cell cost is
$ F := c' - c_B = m EE_Q chi(X - u_i) + m e^(-u_1) sigma = O(gamma). $ <eq-within>
Each reference level minimizes its own cell's cost, as one checks by differentiating $e^(-u) P(i) + u Q(i)$ in $u$ on that cell and comparing with @eq-residual.

The binned law $hat(P) = e^(u_i) Q$ has the same cell masses as $P$. With conditional laws $Q_i$, $P_i$ and label masses $r_i$, $s_i$, the chain rule gives $F = m sum_i r_i KL(Q_i ∥ P_i)$ and $m KL(hat(P) ∥ P) = m sum_i s_i KL(Q_i ∥ P_i) <= max_i e^(u_i) F$. Let $L' = e^(sum_j X_j)$ and $J$ the number of high observations. Bounding the squared Hellinger distance by the divergence,
$ EE_(Q^(⊗ m)) (sqrt(L') - e^((Y J - d_B) slash 2))^2 <= C_I F. $ <eq-hellinger>
The tests $A_0$ and ${J = 0}$ disagree with $Q^(⊗ m)$-probability $O(F)$, because the binned square root stays separated from one. In particular $p = p_B + O(F)$ with $p_B = (1-r)^m$. Write $q_B = (1-s)^m$.

For small $gamma$ and $m >= 2$ we also need a nearby exact pair. Mix the conditional laws $Q_i$ with the upper probabilities $a$ and $b$. This gives a pair of Theorem 1 on the same space. Coupling the labels costs at most $m abs(r - a)$ and $m abs(s - b)$ for the two products, and replacing $P^(⊗ m)$ by $hat(P)^(⊗ m)$ costs $O(sqrt(F))$, singular mass included. Both original products are thus within $O_I (sqrt(gamma))$ in TV of a maximizing pair. A comparison centered at the global maximizer would lose order $rho^2$, so the next lemma keeps the label probability fixed at the observed $r$.

#lemma(title: "Fixed-cell improvement")[
  Hold $r$ fixed and choose $overline(s) >= s$ with $m kl(r, overline(s)) = c$. There is a uniform $kappa_1 > 0$ such that along every sequence of Lemma 5, eventually
  $ T <= (1-r)^m - (1 - overline(s))^m - kappa_1 (F + c - c'). $
]

#proof[
  Use $t$ and $j$ from Appendix B.7 with $Y$ in place of $y$. The branch condition of B.8 holds eventually: at the raw optimizer @eq-budget holds because its two-point variance equals $F_z (q_star) slash lambda^2$ after multiplying by $m$, which is at most $f(q_star)^2 slash lambda^2$. The right side of @eq-budget increases with that variance (Appendix C.1), and the uniform strict margin of Lemma 4, @eq-hellinger, the closeness of $r, s$ to $a, b$ and continuity give $p > 1 slash 2 + 2 sqrt(m) eta_m theta$ through @eq-angle.

  Use the notation of B.8 with $d_B$ in place of $Lambda$ and $p_B$ in place of $p_star$, so $L = e^(-t z d_B slash 2)$ and $K = L(j - 1) p_B^d$. Subtracting the actual binary experiment, the computation leading to @eq-Delta gives
  $ Delta / L^2 = EE_Q Psi_Y (X + z d_B) + A_Y (e^(z d_B - Y) sigma - F / m), $
  using $c_B = d_B - m r Y$. The label cut in the variable $X + z d_B$ lies at $(1-z) Lambda + z d_B$, uniformly inside $(0, Y)$. Hence $Psi_Y (X + z d_B) >= c_1 chi(X - u_i)$ for some $c_1 > 0$: at the one relevant contact on each side the ratio has a positive limit by the double zero, and at both infinities it tends to $A_Y$. With @eq-within, after reducing $c_1$ if necessary, $Delta slash L^2 >= (-A_Y + c_1) F slash m$.

  Inequality @eq-qlower remains valid when $Delta < 0$. At $Delta = 0$ its right side is convex in $p$, with value $q_B$ and slope $e^(-d_B) M(Y) = 1 + O(sqrt(gamma))$ at $p_B$, so its tangent costs only $O(F sqrt(gamma))$ in the gap. Next take the tangent in $Delta$ at zero with $p$ fixed. Its slope is
  $ D_1 (p) = (n p^(1-d)) / (2 K) (B - K p^(-d))^(n-1), $
  whose logarithmic derivative $(1-d) slash p + (n-1) d K p^(-d-1) slash (B - K p^(-d))$ is $O_I (1)$, since $n d = 1 slash t$ and the denominator is $L(1 + O_I (1 slash m))$ near $p_B$. Hence $D_1 (p) slash D_1 (p_B) = 1 + O_I (F)$. Inserting $K$, $A_Y = t(j-1) slash (1 - e^(-Y))$ and $L^n = e^(-d_B)$ gives
  $ D_1 (p_B) L^2 A_Y / m = (p_B^(1-z) e^(-d_B)) / (1 - e^(-Y)) = (1-s)^m s / (s - r) =: Gamma, $
  the ratio of the derivatives in $s$ of the binned gap and cost at fixed $r$. Both $Gamma$ and $D_1 (p_B) slash m$ are bounded above and away from zero. Combining the two tangents,
  $ T <= p_B - q_B + (Gamma - (c_1 D_1 (p_B) L^2) / m) F + O_I (F^2 + F sqrt(gamma)). $
  Spending $d_0 = F + c - c'$ to move from $s$ to $overline(s)$ increases the binned gap by $Gamma d_0 + O_I (d_0^2)$; differentiate in $m s$ with $m r$ fixed, using that the cost derivative stays positive. The difference is at least a uniform positive multiple of $d_0$, because $F <= d_0 = O(gamma)$ and $gamma -> 0$.
]

== Protecting one proposal without knowing the cells

First consider an auxiliary rule that knows the labels. It protects an index chosen uniformly among the high labels if any occur, and uniformly among all indices otherwise, then fills and shuffles. Let $g$ be its output density against $Q^(⊗ m)$. Given a pool, the probability of keeping a given subset relative to uniform sampling is $(1 + rho)$ times the conditional chance that the protected index lies in the subset. By exchangeability we may take the first $m$ indices and integrate out the other $k$:
$ 0 <= g <= 1 + rho, quad g = (1-r)^k " on " {J = 0}. $
The second identity holds because if all kept labels are low, every spare must also be low. Put $l = 1 - (1-r)^k = O(rho)$ and compute TV as the integral of $(g - L')_+$ against $Q^(⊗ m)$. On ${J = 0}$ the difference from $(1 - L')_+$ is $-l$ except for a loss of at most $l$ on ${L' > 1 - l}$. On ${J >= 1}$ the difference is at most $rho ind_(L' < 1 + rho)$. Both exceptional events have probability $O(F)$ by @eq-hellinger. The label rule thus has risk at most
$ T - (1-r)^m [1 - (1-r)^k] + O(rho F). $ <eq-labelrisk>

_The tie band._ Put $h = rho^(1 slash 4)$. If every candidate has $abs(X - u_i) <= h slash 3$ for its own label, the indices within $h$ of the largest log weight are exactly the high observations when there are any, and all indices otherwise, because $Y$ stays bounded below. By @eq-within, a union bound and $inf_(abs(x) >= h slash 3) chi(x) >= c_3 h^2$, the exceptional pools have probability $O(F slash h^2)$. On such a pool couple the two rules by the replacement procedure of Lemma 5, using the same uniform subset and a common final shuffle. The conditional probability of disagreement is at most $2 k slash (m+k)$. On regular pools use a common protected index. The added cost is $O(F slash h^2 dot rho) = O(F sqrt(rho))$. This factor from the coupling is what makes the band width $rho^(1 slash 4)$ work.

_Conclusion._ By Lemma 6 and @eq-labelrisk, the risk of the actual rule is at most
$ (1-r)^(m+k) - (1 - overline(s))^m - kappa_1 (F + c - c') + O(F sqrt(rho)). $
The last two terms sum to a negative number unless $F = 0$ and $c' = c$, once $rho$ is small. Since $(r, overline(s)) in cal(C)$, the risk is at most $B_(m,k)(c)$ along every sequence that would violate Theorem 4, a contradiction.~$square$

For this rule equality forces two constant likelihood ratios by @eq-within and a maximizing split. Other optimal rules need not have the same equality cases.

== How much do the spares buy

Let $x_0 = -m log(1-a)$ and $s_0 = -m log(1-b)$. For $x$ near $x_0$ let $s(x) > x$ solve $C_z (x, s(x)) = c$ in @eq-Cz. For small $rho$ every binary maximizer in @eq-Bmk lies in this neighborhood: its raw empty-cell gap is at least $T_m (c) - O(rho)$, @eq-cells identifies its upper outcome with the minimizing upper cell, and a singular upper outcome at zero proposal probability cannot be near optimal. The objective is $f_rho (x) = e^(-(1+rho) x) - e^(-s(x))$. Let $Y(x) = log((e^(z s) - 1) slash (e^(z x) - 1))$. Implicit differentiation of @eq-Cz gives $s'(x) = M(Y)$. With $r = 1 - e^(-z x)$ and $b' = 1 - e^(-z s)$, $Y'(x) = z(M(Y) slash b' - 1 slash r)$. At the raw optimum $b slash a = e^(y - z Lambda) > M(y)$ for $m >= 2$ since $Lambda < y slash 2$, and therefore
$ K_0 = -f''_0 (x_0) = e^(-x_0)(M(y) - 1) - e^(-s_0) M'(y) Y'(x_0) > 0. $
Smoothness and positivity extend uniformly through $z = 0$ by @eq-Cz. The maximizer is therefore unique for small $rho$, and perturbing its first-order condition gives $x_star = x_0 - rho e^(-x_0)(1 - x_0) slash K_0 + O_I (rho^2)$. Taylor expansion of the objective yields @eq-Bexp. Our script evaluates @eq-Bexp against direct maximization and finds the remainder divided by $rho^3$ below $0.1$ on the grid reported in @sec-fixed.
