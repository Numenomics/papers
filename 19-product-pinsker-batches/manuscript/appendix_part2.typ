#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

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
The last two terms sum to a negative number unless $F = 0$ and $c' = c$, once $rho$ is small. Since $(r, overline(s)) in cal(C)$, the risk is at most $B_(m,k)(c)$ along every sequence that would violate Theorem 4, a contradiction. $square$

For this rule equality forces two constant likelihood ratios by @eq-within and a maximizing split. Other optimal rules need not have the same equality cases.

== How much do the spares buy

Let $x_0 = -m log(1-a)$ and $s_0 = -m log(1-b)$. For $x$ near $x_0$ let $s(x) > x$ solve $C_z (x, s(x)) = c$ in @eq-Cz. For small $rho$ every binary maximizer in @eq-Bmk lies in this neighborhood: its raw empty-cell gap is at least $T_m (c) - O(rho)$, @eq-cells identifies its upper outcome with the minimizing upper cell, and a singular upper outcome at zero proposal probability cannot be near optimal. The objective is $f_rho (x) = e^(-(1+rho) x) - e^(-s(x))$. Let $Y(x) = log((e^(z s) - 1) slash (e^(z x) - 1))$. Implicit differentiation of @eq-Cz gives $s'(x) = M(Y)$. With $r = 1 - e^(-z x)$ and $b' = 1 - e^(-z s)$, $Y'(x) = z(M(Y) slash b' - 1 slash r)$. At the raw optimum $b slash a = e^(y - z Lambda) > M(y)$ for $m >= 2$ since $Lambda < y slash 2$, and therefore
$ K_0 = -f''_0 (x_0) = e^(-x_0)(M(y) - 1) - e^(-s_0) M'(y) Y'(x_0) > 0. $
Smoothness and positivity extend uniformly through $z = 0$ by @eq-Cz. The maximizer is therefore unique for small $rho$, and perturbing its first-order condition gives $x_star = x_0 - rho e^(-x_0)(1 - x_0) slash K_0 + O_I (rho^2)$. Taylor expansion of the objective yields @eq-Bexp. Our script evaluates @eq-Bexp against direct maximization and finds the remainder divided by $rho^3$ below $0.1$ on the grid reported in @sec-fixed.

= Proofs for projected deletion <app-deletion>

In this appendix and the next, $Q$ and $P$ are equivalent, $W = dif P slash dif Q$, $L = log W$ and $D = KL(Q ∥ P) = EE_Q chi(L)$.

== Proof of Theorem 5

Let $n = m+1$ and fix the pool. First use the signed masses $a_i slash n$. Under a uniform choice of the omitted index, weight the outcome by its score. Integrating out the omitted candidate gives the signed density $1 + log Z + m D$ against $Q^(⊗ m)$, where $Z = exp(sum_(i=1)^m L_i)$. Each omitted index contributes the same integral, and the omitted observation has mean log weight $-D$. The target density is $Z$. Since $Z - 1 - log Z >= 0$ has expectation $m D$, the half-$L^1$ error of the signed density is at most $m D$.

For a fixed pool, the half-$L^1$ distance of the probability vector $p$ from the signed masses is $n^(-1) sum_i (-a_i)_+$ when $p$ puts zero on negative entries and takes exactly the necessary mass from positive ones. Both projected deletion and proportional clipping do this, and in general any $p$ with $n p_i <= (a_i)_+$ does. Averaging over pools cannot increase the error. Under the range condition, $a_i = 1 + sum_(j != i) (L_j - L_i) >= 0$, which proves $R <= m D$.

In general let $S = {i : a_i < 0}$, $b = abs(S)$, $z_i = n ind_(i in S) - b$ and $C = n(n-1) slash 2 + 1$. Then
$ sum_i (-a_i)_+ = sum_i z_i L_i - b, quad sum_i z_i^2 = n b (n - b). $
If $b > 0$ then $1 <= b < n <= C$. For every $z >= -b$ and real $x$,
$ z x <= C chi(x) + z^2 / (2 (C - b)). $ <eq-young>
The maximum of $z x - C chi(x)$ over $x$ is $(C + z) log(1 + z slash C) - z$. As a function of $z$ its value and derivative vanish at zero and its second derivative is at most $1 slash (C - b)$ on $z >= -b$. Since $2(C - b) - n(n - b) = (n-2)(b-1) >= 0$, summing the quadratic term of @eq-young costs at most $b$. Hence $sum_i (-a_i)_+ <= C sum_i chi(L_i)$, also when $b = 0$. Dividing by $n$ and taking expectations, the total error is at most $(C + m) D = (m+1)(m+2) D slash 2$.

For several groups, independence and the product coupling inequality give $R <= D sum_j (l_j + 1)(l_j + 2) slash 2 = D(sum_j l_j^2 + 3m + 2k) slash 2$, before or after the final shuffle. Balancing minimizes this bound. With $b = m mod k$, $sum_j l_j^2 = m^2 slash k + b(1 - b slash k)$. $square$

The Lean modules `Deletion.lean` and `Projection.lean` prove the one-spare bound and the range bound for finite supports. They fix the position of the designated spare and swap the omitted index into it; the final shuffle preserves the guarantee.

_Errors in the log weights._ Let $p$ and $p'$ be projected probabilities for two log vectors on the same group, $u = p - p'$ and $Delta = ell - ell'$. Since $((x)_+ - (y)_+)^2 <= ((x)_+ - (y)_+)(x - y)$ and $sum_i u_i = 0$, for any common shift $c$,
$ sum_i u_i^2 <= -sum_i u_i (Delta_i - c) <= 1/2 (sum_i u_i^2 + sum_i (Delta_i - c)^2). $
The extra TV cost is at most $sqrt(n) norm(Delta - c)_2 slash 2$, and centering at the midpoint gives $n (max Delta - min Delta) slash 4$. Charges add across groups.

== Proof of Proposition 2

_Part 1._ Take $m = 256$, $k = 1$, $p = 1 slash 2048$, $d = 1 slash 1024$, $H = 1 + d$ and $B = 1 - a$ with $a = p d slash (1-p)$. Integrating the derivatives of $w - 1 - log w$ above and below one gives $D <= epsilon_0 = p d^2 slash 2 + (1-p) a^2 slash (2(1-a)) = 2097151 slash 9002796913262592$. Theorem 5 gives $R < 7.72281 dot 10^(-6)$ for every pair with $D <= epsilon_0$. Priority sampling keeps the $m$ largest $W_i slash U_i$. The output has no high label if the pool has none, or if it has exactly one high with uniform $u$ and every low has uniform below $B u slash H$, which has probability $(B slash H)^m slash (m+1)$. Two or more highs cannot all be discarded. Subtracting the target probability of no high,
$ R_"priority" >= (1-p)^m [1 - p + p (B slash H)^m - B^m] > 1.245609 dot 10^(-5). $
On this pair $m log(H slash B) <= m(H slash B - 1) <= 1$, so the range bound applies and the ratio exceeds 208. The checker `deletion` verifies these rational inequalities, and the Lean theorem `comparison256` checks the categorical version.

_Part 2._ VAROPT drops one item with inclusion probabilities proportional to the weights, capped at one. Distinct product-weight resampling @thams2023testing selects a subset with probability proportional to the product of its weights, so with one spare it deletes in proportion to the reciprocal weight. With one high among $m+1$ items the probabilities of discarding it are
$ q_V = (1 - (m H) / (H + m B))_+, quad q_D = B / (B + m H). $
For either $q$, the excess probability of no high output is $(1-p)^m [1 - p + (m+1) p q - B^m]$. Its right derivative in $d$ at $d = 0$ is $p(1-p)^(m-1) m slash (m+1)$ for VAROPT and $p(1-p)^(m-1) m^2 slash (m+1)$ for product weights, both positive, while $D = O(d^2)$. On the pair of part 1 the two excesses exceed $6.92 m epsilon_0$ and $1800 m epsilon_0$. For projected deletion on this family, the range condition holds when $m d <= 1 - p$ approximately, and then $R <= m D$.

_Part 3._ In a group of size $n$ put $delta = 1 slash n$ and $beta' = 1 - delta$. Compare $p_i = (t - L_i)_+$ with $q_i = (1 - c' exp(L_i slash beta'))_+$, where $c'$ normalizes. We claim $TV(p, q) <= 6 sum_i chi(L_i)$. Use the trial multiplier $c_0 = beta' exp((delta - t) slash beta')$. The inequality $e^x >= 1 + x$ gives $q_i^0 <= p_i$ for the trial masses, hence $q_i >= q_i^0$ after normalization. For $p_i > 0$, $p_i - q_i^0 <= beta' chi((delta - p_i) slash beta')$, and the difference vanishes for $p_i = 0$. Since $chi(x) <= x^2$ for $x <= 1$ and $delta slash beta' <= 1$,
$ TV(p, q) <= sum_i (p_i - q_i^0) <= beta'^(-1) sum_i (p_i - delta)^2. $
The stability inequality above, against a constant log vector, gives $sum_i (p_i - delta)^2 <= sum_i (delta - p_i) L_i$. Apply @eq-young with $z = delta - p_i >= -beta'$ and $C = 1 + beta'$, and absorb the half square. This gives the claim since $2(1 + beta') slash beta' <= 6$. Averaging, coupling and shuffling, the two output laws differ by at most $6(m+k) D$. $square$

= Proof of Theorem 6 <app-informed>

== Notation

In this appendix we work under $Q$ and write $h^circle.small = h - EE h$. Let $a_0 = 3 slash 16$ and
$ Y = max(L, -a_0), quad U = Y - L, quad X = Y - EE Y, quad sigma^2 = EE X^2. $
Taylor's inequality gives $chi(v) >= (1 slash 2 - a_0 slash 6) v^2$ for $v >= -a_0$, and $chi$ decreases on $(-infinity, 0]$, so $sigma^2 <= EE Y^2 <= (32 slash 15) D$. Put $x = m sigma^2$ and $t = m D$. Choose $beta$ with $EE (beta - Y)_+ = r = k slash m$ and define
$ H = (Y - beta)_+, quad w = (beta - Y)_+ / r. $
Then $EE w = 1$, $w H = 0$, $Var w <= sigma^2 slash r^2$ and $X = H^circle.small + r (1 - w)$.

== The lower bound for the informed selector

Let $S_j = sum_(i <= j) H_i$, $phi(s) = ind_(s > m EE H)$ and $V_j = EE phi(S_j)$. Under the signed density $1 + sum_(i <= m) X_i$ this event has mass
$ V_m + JJ(H) + k (V_m - V_(m-1)), $
because $EE[w_1 phi(S_m)] = V_(m-1)$ by $w_1 H_1 = 0$. The target density differs from the signed density by $chi(log Z) - t - sum_i U_i^circle.small$. The last sum, with its minus sign, has nonnegative integral on the event by monotone covariance in each coordinate. So the target mass is at least the display minus $t$. Every selector's probability of the event is at most $V_(m+k)$, since the marks are nonnegative and a selector can only keep marks present in the pool.

For $j >= 2$ the second difference $V_j - 2 V_(j-1) + V_(j-2)$ equals $EE[phi(S_j)(1 - w_1)(1 - w_2)]$. Averaging over all pairs, distinct centered pair products are orthogonal even when they share an index. Centering the indicator and Cauchy--Schwarz bound the second difference by $Var(w) slash (2 sqrt(binom(j, 2)))$. The error of the first-order extrapolation is $sum_(a=1)^k (k + 1 - a)(V_(m+a) - 2 V_(m+a-1) + V_(m+a-2))$. Hence
$ R_star >= JJ(H) - t - ((1 + 1 slash k) x) / (2 sqrt(2)) >= JJ(H) - 3 t. $

== Integrating out the deleted observation

Fix a group of $n$ iid scores $Y_i$ with variance $sigma^2$, and let deletion use these scores. Put $delta = 1 slash n$, $F(v) = Pr(Y <= v)$, $F_v (y) = (v - y)_+$, $b(v) = EE F_v (Y)$, $S(v) = sum_i F_v (Y_i)$ and $u(v) = n b(v)$. The population and empirical thresholds satisfy $u(theta) = 1$ and $S(T) = 1$. Let $g$ be the density of the ordered group output against the product proposal. Given the first $n - 1$ observations write $EE_z$ for integration over an independent proposal with score $z = Y_n$. Then $g = n EE_z F_T (z)$: integrating any bounded test over the $n$ choices of deleted index, the contributions agree by exchangeability and uniform ordering, also with ties.

Put $R = S(theta) - 1$ and $v_i = F_theta (Y_i) - R slash n$. These signed masses sum to one. With $G(y) = min(y, theta)$ we have $EE R = 0$, $EE R^2 = n Var G(Y)$ and
$ g_0 = n EE_z v_n = 1 + sum_(i=1)^(n-1) G(Y_i)^circle.small. $

#lemma(title: "Projection estimate")[
  With $H_theta = (Y - theta)_+$,
  $ 1/2 norm(g - g_0)_1 <= 2 n Var G(Y) + EE H_theta <= 2 n sigma^2 - 3 EE H_theta. $
]

#proof[
  Let $Z(v) = sum_i (ind_(Y_i <= v) - F(v))$ and use oriented integrals
  $ cal(B)(v) = integral_v^theta Z(w) dif w, quad cal(A) = n EE_z integral_T^theta (ind_(z <= w) - F(w)) dif w. $
  Since $cal(B)(T) = R + u(T) - 1$, subtracting the formulas for the two densities gives the exact identity $g - g_0 = EE_z cal(B)(T) - cal(A)$. All interchanges are valid because $min_i Y_i <= T <= min_i Y_i + 1$ and the integrands are bounded for fixed $n$.

  The term $cal(A)$ is nonnegative given the retained observations. Raising $z$ weakly increases $T$, so for fixed $w$ the coefficient $ind_(w < theta) - ind_(w < T)$ is nonincreasing in $z$. Its covariance with $ind_(z <= w)$ is nonnegative by the independent-copy covariance identity. Hence $norm(g - g_0)_1 slash 2 = EE(g - g_0)_+ <= EE (cal(B)(T))_+$. Integrating out the deleted proposal before taking absolute values matters here. Averaging absolute changes of the individual masses would lose this cancellation.

  _A martingale in the cutoff._ For $u(v) > 0$ let $M(v) = Z(v) slash (n F(v))$. Reveal each score strictly above $v$ and, for the others, only that they lie at or below $v$. As $v$ decreases this information grows. The conditional expectation $N(v) = EE[R | cal(G)_v]$ equals $cal(B)(v) + u(v) M(v)$ for $v <= theta$ and $M(v)$ for $v >= theta$. For $v <= theta$ the difference $S(theta) - S(v)$ is revealed and each surviving observation contributes $b(v) slash F(v)$ on average to $S(v)$. For $v >= theta$ only survivors contribute to $S(theta)$, each with conditional mean $delta slash F(v)$. This holds with ties.

  _A maximal bound._ Visit a finite grid of cutoffs in decreasing order and then reveal $R$. If $K$ is the largest absolute conditional expectation on the grid, stopping at the first crossing of $s$ gives $s Pr(K >= s) <= EE[abs(R) ind_(K >= s)]$. Integration gives $EE K^2 <= 2 EE[K abs(R)]$, and Cauchy--Schwarz gives $EE K^2 <= 4 EE R^2$. Nested grids with dense union and right continuity give the same bound for $K = sup_(u(v) > 0) abs(N(v))$. Almost surely $u(T) > 0$, since $T$ exceeds the sampled minimum. This is the standard Doob argument for the ratio process $Z(v) slash F(v)$; Wellner @wellner1978limit studies the limit theory of the same ratio of empirical to true distribution functions. The inequality above is our own short derivation and not taken from that paper.

  _Either side of the threshold._ If $T <= theta$, use $u' = n F$ and $cal(B)' = -Z$ almost everywhere. Then $(cal(B) slash u)' = -u' N slash u^2$, and integrating from $T$ to $theta$ with $cal(B)(theta) = 0$ gives $abs(cal(B)(T)) <= K (1 - u(T))$. If $cal(B)(T) > 0$ then $1 - u(T) <= R$, so $(cal(B)(T))_+ <= K abs(R)$. If $T >= theta$, the identity $dif S = (1 + M) dif u$ on this interval gives
  $ cal(B)(T) = -integral_theta^T M dif S + integral_theta^T M^2 dif u <= K abs(R) + integral_theta^infinity M^2 dif u, $
  since $N = M$ there and $S(T) - S(theta) = -R$. By Tonelli the last integral has mean $integral_theta^infinity (1 - F(v)) dif v = EE H_theta$. Finally $EE[K abs(R)] <= 2 EE R^2 = 2 n Var G(Y)$. For the second inequality, $Cov(G(Y), H_theta) = delta EE H_theta$ because $F_theta (Y) H_theta = 0$, so $n Var Y >= n Var G + 2 EE H_theta$.
]

== From one group to all outputs

For group $j$ choose $theta_j$ with $b(theta_j) = delta_j = 1 slash n_j$ and write $G_j (y) = min(y, theta_j)$. By Lemma 7 the group density satisfies $g_j = 1 + T_j + V_j$ with $T_j = sum_(i in "block" j) G_j (Y_i)^circle.small$, $EE T_j = 0$, $norm(T_j)_2^2 <= l_j sigma^2$ and $norm(V_j)_1 slash 2 <= 2 n_j sigma^2 - 3 EE H$, using $delta_j <= r$, hence $theta_j <= beta$ and $(Y - theta_j)_+ >= H$.

_Multiplying signed approximations._ Telescope the product to replace each $g_j$ by $1 + T_j$. Each density has unit $L^1$ norm and every subproduct of the signed factors has $L^1$ norm at most $product_j (1 + norm(T_j)_2^2)^(1 slash 2) <= e^(x slash 2)$. Averaging the bounds from an order and its reverse, the two exponents for each replaced term are nonnegative and sum to at most $x slash 2$, so convexity bounds the average multiplier by $(1 + e^(x slash 2)) slash 2$. The half-$L^1$ cost is at most $(1 + e^(x slash 2))(1 + r) x - 3 k EE H$. Products of centered $T_j$ over different index sets are orthogonal, so dropping all terms of degree two or more costs at most
$ 1/2 sqrt(product_j (1 + norm(T_j)_2^2) - 1 - sum_j norm(T_j)_2^2) <= 1/2 sqrt(e^x - 1 - x). $ <eq-higher>
For $k = 1$ the first charge is $2(1 + r) x - 3 EE H$ and the second is zero.

_A common threshold._ Uniform shuffling contracts $L^1$ and turns the linear terms into the sum over output positions of the centered score $sum_j (l_j slash m) G_j (Y)$. Subtracting from $1 + sum_i X_i$ leaves the centered version of a weighted average of $(Y - theta_j)_+$. For $b(v) > 0$, Cauchy--Schwarz applied to $F_v (Y)$ on ${Y <= v}$ gives $(1 - F(v)) slash F(v) <= sigma^2 slash b(v)^2$, and integration yields
$ EE[(Y - theta_j)_+ - H] <= sigma^2 integral_(theta_j)^beta (b'(v)) / (b(v)^2) dif v = sigma^2 (n_j - m slash k). $
After centering, replacing all thresholds costs at most $x sum_j (l_j slash m)(n_j - m slash k) = x (1 + r Var_j l_j) <= (1 + r slash 4) x$, with equality $x$ for one spare. The remaining mark has cost $JJ(H)$.

== The negative log tail and the constants

Raising one score by $h >= 0$ lowers its deletion probability and weakly raises the others. If the index is among $j$ active ones, the rate of decrease is $1 - 1 slash j$, and zero if it is inactive. Continuity and finitely many linear pieces handle ties. So the categorical TV changes by at most $(1 - 1 slash n) h$, and replacing $L$ by $Y$ costs at most $m EE U$ over all groups. The half-$L^1$ error of $1 + sum_i X_i$ against the target is at most $max(t, m EE U)$: the difference is the difference of the centered versions of the nonnegative variables $chi(log Z)$ and $sum_i U_i$, and shifting the one with smaller mean equalizes the means.

If $t >= 1 slash 12$, the upper and regret bounds hold trivially because $R_A <= 1$. If $r >= 1 slash 4$, Theorem 5 gives $R_A <= (1 slash (2r) + 3 slash 2 + 9 r slash 8) t <= (37 slash 8) t$. Assume now $r <= 1 slash 4$ and $t <= 1 slash 12$, so $x <= 8 slash 45$. The telescoping multiplier is at most $43 slash 41$ by $e^z <= 1 slash (1 - z)$, and the right side of @eq-higher is at most $3 x slash 8$ by $e^x - 1 - x <= x^2 slash (2(1 - x slash 3))$. The construction above therefore costs at most $c x - 3 k EE H$ beyond $JJ(H)$, with $c = 63 slash 16$ for $k = 1$ and $c = 65 slash 16$ for $k >= 2$.

Write $B' = 32 slash 15$ and $A' = 1 + B' c$. Then $c Y^2 + U <= (A' - 1) chi(L)$ and $c Y^2 + 2 U <= A' chi(L)$. For $L >= -a_0$ use $Y^2 <= B' chi(L)$. For $L = -z <= -a_0$ the square is fixed at $a_0^2$ while the derivative of $chi(-z)$ is at least $a_0 - a_0^2 slash 2$, which gives the first inequality since $(A' - 1)(a_0 - a_0^2 slash 2) > 1$. For the second, use $chi(-z) >= 11 z^2 slash 24$ and $2 a_0 - c a_0^2 >= 24 slash (11 A')$ on $[a_0, 1 slash 4]$, and above $1 slash 4$ the slope times $A'$ is at least $7 A' slash 32 > 2$. Taking expectations, with the first bound if $m EE U <= t$ and the second otherwise,
$ R_A <= JJ(H) + A'' t - 3 k EE H, quad A'' = 47 slash 5 " for " k = 1, quad A'' = 29 slash 3 " for " k >= 2. $
With the lower bound, the regret coefficient is at most $A'' + 1 + B'(1 + 1 slash k) slash (2 sqrt(2)) < 12$ in each case. The checker `constants` verifies these rational inequalities. $square$

= Proofs of Theorems 7 and 8 and Propositions 3 and 4 <app-transition>

== Two limits of the comparison

_A rare observation._ Take one spare and a label of proposal mass $m^(-4)$ and target mass $m^(-2)$. Then $D tilde m^(-2)$, and every selector has error at least $(1 - m^(-4))^(m+1) - (1 - m^(-2))^m tilde 1 slash m tilde m D$, from the event that the output contains the label. Yet $H$ is a $1$-Lipschitz function of $L$, so $JJ(H) = O(m^(-3) log m)$. An $o(m D)$ remainder in approximating $R_star$ by $JJ(H)$ is therefore impossible uniformly. This does not settle the regret of the projected rule itself.

_Proportional clipping._ Take $k = 1$, let $B$ be uniform on ${-2, 0, 2}$ and $L = B slash m - log EE e^(B slash m)$, so $m D tilde 4 slash (3 m)$. For large $m$ the score of the previous appendix is $X = B slash m$, the centered values of $m H$ are $(-1 slash 2, -1 slash 2, 1)$ with variance $1 slash 2$, and Theorem 6 with the central limit theorem gives $sqrt(m) R_A -> (1 slash 2)^(1 slash 2) slash sqrt(2 pi)$ and the same limit for $sqrt(m) R_star$. For proportional clipping let $n = m + 1$, $v(b) = (m slash n - b)_+$, $a_1 = EE v(B)$ and $u = n^(-1) sum_i B_i$. The deletion masses are proportional to $(m slash n + u - B_i)_+$, and on ${abs(u) <= 1 slash 4}$ the active labels are exactly $-2$ and $0$. Outside this event the cost is $O(1 slash m)$ by Chebyshev. Expanding the reciprocal of the normalizer about $a_1$ and integrating out the deleted observation, the output density is $1 - (n a_1)^(-1) sum_(i <= m)(v(B_i) - a_1) + O_(L^1)(1 slash m)$. The centered residual per coordinate, multiplied by $m$, tends to $B - 1 + (1 - B)_+ slash (4 slash 3)$, with values $(-3 slash 4, -1 slash 4, 1)$ and variance $13 slash 24$. Hence $R_"proportional" slash R_star -> sqrt(13 slash 12) > 1$. Projected deletion avoids this loss because solving for the threshold changes the deletion probabilities on the two lower labels. This is why Theorem 6 is stated for the projection.

== The residual mark

For $v >= 0$ define
$ cal(M)(v) = max_(0 <= eta <= 1) (1 + eta slash m)^(-m) (sqrt(2 m D eta) - v eta). $ <eq-calM>

#lemma(title: "Residual mark")[
  For every $v >= 0$, $JJ((L - v)_+) <= cal(M)(v)$. No second moment of $L$ is assumed.
]

#proof[
  Put $U' = (L - v)_+$ and $E = {sum_i U'_i < m EE U'}$. Let $p$, $b$ and $g$ be as in Lemma 1 for this event, conditioning on the observation that determines $L$. Put $u = (p - g)_+ ind_(U' > 0)$, $beta_2 = EE u^2$ and $eta = m beta_2 slash b^2$. The negative part of the centered sum gives
  $ JJ(U') = m EE[U'(p - g)] <= m sqrt(2 D beta_2) - m v beta_2 slash b, $
  using $EE(L_+)^2 <= 2 D$ from $chi(x) >= x^2 slash 2$ for $x >= 0$, and $EE u >= beta_2 slash b$ from $0 <= u <= b$. By Lemma 1, $b <= (1 + eta slash m)^(-m)$ and $eta <= m(2^(1 slash m) - 1) <= 1$, using $(1 + 1 slash m)^m >= 2$. The factor multiplying $b$ is nonnegative, which gives the claim.
]

Lean proves Lemma 8 for finite alphabets as `logResidualInequality`.

== Proof of Theorem 8

_The threshold._ Assume $m D <= 1 slash 16$. Since $r > 0$, the threshold $beta$ of @eq-mark is strictly above $-a_0$, so $H = (L - beta)_+$. If $beta >= 0$, Lemma 8 gives $JJ(H) <= cal(M)(beta)$. If $-a_0 < beta < 0$, put $z' = -beta$. Then $H$ differs by a constant from $V' = max(L, -z')$ and $EE V'^2 <= 2 D slash (1 - z' slash 3)$. The argument of Lemma 8 applied to the centered sum of $V'$, without restricting to positive values, gives $JJ(V') <= (1 - z' slash 3)^(-1 slash 2) cal(M)(0) <= (1 + z') cal(M)(0)$, and $cal(M)(0) <= sqrt(m D slash 2) <= 1 slash 2$. The same binomial inequality shows that $cal(M)$ is nonincreasing with Lipschitz constant $1 slash 2$. In either case
$ JJ(H) <= cal(M)(r) + 1/2 (r - beta)_+ <= cal(M)(r) + 1/2 (EE H + D), $
using $r - beta = EE H - EE Y$ and $EE Y >= -D$. The saving $-3 k EE H$ in Appendix H.5 covers the mark charge, and for $r <= 1 slash 4$, $m D <= 1 slash 16$,
$ R_A <= cal(M)(r) + (29 slash 3 + 1 slash (2 m)) m D. $ <eq-RA-M>

_Upper bound._ At a maximizer of @eq-calM with $v = r$ the bracket is nonnegative and at most $m D slash (2 r)$ by completing a square. Since $0 <= eta - m log(1 + eta slash m) <= eta^2 slash (2m)$, replacing the prefactor by $e^(-eta)$ costs at most $eta^2 slash (2 m (1 + eta)) dot m D slash (2 r) <= m D slash (8 k)$. With $m >= 4 k$ the combined coefficient in @eq-RA-M is at most $29 slash 3 + 1 slash 8 + 1 slash 8 < 10$, and $max_eta e^(-eta)(sqrt(2 m D eta) - r eta) <= F(r, s)$ for $D <= epsilon$. Testing $lambda = min(1, (s slash r)^2) slash 2$ in @eq-F shows $F(r,s) >= e^(-1 slash 2) min(s, s^2 slash r) slash 2$, which gives the relative remainder $O(r + s)$.

_The maximizer._ In @eq-F write $delta = s^2 slash r^2$. The maximum is positive and attained at an interior $lambda < 1 slash 2$, where $sqrt(2 delta) = sqrt(lambda)(1 - lambda) slash (1 slash 2 - lambda)$. The right side increases strictly from zero to infinity. Equivalently, for the unique $y > 1$,
$ (y - 1)(1 + y)^2 = 4 delta y, quad lambda = (y - 1) / (2 y), quad F(r, s) = r lambda y e^(-lambda). $
These relations give $y <= 1 + 2 sqrt(delta)$.

_Lower bound._ Take a high label with proposal mass $p = lambda slash (m+1)$ and likelihood ratio $1 + z''$, $z'' = r(1 + y) <= 2 r + 2 s <= 1$, and low ratio $1 - a$ with $a = p z'' slash (1 - p)$. Since $lambda z''^2 = 2 m epsilon$, the rational inequalities of Proposition 2 give
$ D <= (p z''^2) / 2 (1 + p / (1 - p(1 + z''))) <= epsilon m / (m+1) (1 + 1/(2m)) <= epsilon. $
When all candidates are low, no output contains a high label. Every selector therefore errs by at least
$ (1-p)^m [(1-p)^k - (1-a)^m] >= (1-p)^m [m a - k p - (m a)^2 slash 2]. $
Here $m a - k p >= lambda r y m slash (m+1)$, $m a <= lambda z''$ and $(m a)^2 slash (2 lambda r y) <= z'' slash 2$. Finally $(1 - p)^m >= exp(-m p slash (1 - p)) >= e^(-lambda)$ and $1 slash (m+1) + z'' slash 2 <= 2 r + s$. $square$

_Proof of Proposition 3._ For the symmetric event $E$ in Lemma 8, the functions $g(X_i) - p$ are orthogonal and their sum is the first-order projection of $ind_E - p$. Hence $m Var g(X_1) <= p(1-p) = b(1-b)$, as one sees by expanding the expected square after subtracting the sum from the centered indicator; each cross term equals $Var g(X_1)$. With this bound in place of Lemma 1, the proof of Lemma 8 gives $eta <= (1-b) slash b$, that is $b <= 1 slash (1 + eta)$, with no upper limit on $eta$. Then @eq-calM is replaced by
$ sup_(eta >= 0) (sqrt(2 m D eta) - v eta) / (1 + eta) = U(v, sqrt(m D)). $
With $eta = x^2$, the left side is the largest Rayleigh quotient of the symmetric $2 times 2$ matrix with diagonal $(0, -v)$ and off-diagonal entries $sqrt(m D slash 2)$ over vectors $(1, x)$ with $x >= 0$. A top eigenvector has nonnegative entries because the off-diagonal entries are positive, so the supremum equals the largest eigenvalue $U(v, sqrt(m D))$. The replacement still has Lipschitz constant $1 slash 2$ and value $sqrt(m D slash 2)$ at zero, so the threshold and mark charges remain valid, and $29 slash 3 + 1 slash (2m) <= 235 slash 24$ for $m >= 4$.

For the comparison with $F$, scale $s$ to one and write $rho' = r slash s$. Let $eta$ and $lambda$ maximize the rational and the exponential expressions. They satisfy $rho' = (1 - eta) slash sqrt(2 eta)$ and $rho' = (1 - 2 lambda) slash ((1 - lambda) sqrt(2 lambda))$. The first right side is strictly decreasing and exceeds the second at the same argument in $(0, 1 slash 2]$, so $eta > lambda$. Differentiating the logarithm of each optimum in $rho'$ gives $-sqrt(x) slash (sqrt(2) - rho' sqrt(x))$ at the corresponding maximizer $x$, which is smaller at $eta$. So $U slash F$ decreases in $rho'$ from $sqrt(e slash 2)$ at zero. The opposite inequality $F <= U$ follows from $1 + lambda <= e^lambda$. $square$

== Proof of Proposition 4

Let $T'$ be the lowest kept priority score in units of $W slash U$, and $1 slash u = EE_Q min(1, W slash T')$ the survival probability of an independent score. The scores have no atoms, so $1 slash u$ is distributed as the maximum of $m + 1$ independent uniforms. Conditional on $T'$ and on the index of the minimum, the other observations are independent with density multiplier $u min(1, W slash T') = min(u, W slash b')$ against $Q$, where $b' = T' slash u <= 1$ because $EE W = 1$. The density shortfall against $W$ is exactly $(W - u)_+$. Coupling the $m$ outputs and averaging over the threshold gives $R_"priority" <= m EE_Q EE_u (W - u)_+$, and for $w >= 1$,
$ EE_u (w - u)_+ = integral_1^w (1 - t^(-m-1)) dif t <= (m + 1)(w - 1 - log w). $ <eq-priority>
The left side vanishes for $w < 1$. This gives $R_"priority" <= m (m+1) D$. The reduction of continuous priority sampling to this conditional description is a written argument; Lean checks the categorical version.

For the converse put $h = (m^3 epsilon)^(1 slash 4)$, $w = 1 + h slash m$ and $p = 2(1 - h) h^2 slash m$. Give a high label proposal mass $p$ and ratio $w$, with the low ratio normalized. The bound used in Proposition 2 is at most $epsilon$ eventually, since $p = O(h^2)$ and $p (w-1)^2 slash 2 = (1 - h) epsilon$. Conditional on $u$, the probability of a high output is $p w - p (w - u)_+$. If $u >= w$ all weights lie below the cap and the conditional law is exact. For $u < w$ the high ratio is capped at $u$, and the event of at least one high output has shortfall at least
$ m (1 - p w)^(m-1) p EE_u (w - u)_+ >= m (1 - p w)^(m-1) p ((m+1)(w-1)^2) / (2 w^(m+2)), $
by bounding the derivative of the integrand in @eq-priority from below. Since $m p -> 0$ and $w^(m+2) -> 1$, the two bounds match. The ratio statement follows from Theorem 5. $square$

== Proof of Theorem 7

Write $n = m + 1$, $tau = m epsilon$ and $d = sqrt(2 n epsilon) <= 2 sqrt(tau) <= 1 slash 64$. A low region of proposal mass $p$ has raw weight $1 - d$ and its complement weight one. Its target probability is $q = p(1-d) slash (1 - p d)$, and the log normalizer is $log(1 - p d)$. Use $p' = 1 slash (4n)$ or $p'' = 3 slash (4n)$. Differentiating in $d$ gives
$ D = log(1 - p d) - p log(1 - d) <= (p(1-p) d^2) / (2(1-d)^2) <= (3 epsilon) / (4 (1-d)^2) < epsilon. $
Let $F_(m,q)$ be the binomial distribution function and $B_p (j)$ the probability of $j$ lows in the pool. Given $j$ lows, let $a_j$ be the probability of deleting a low, with $a_0 = 0$. Only the pool count $j$ can cross the cut between $j - 1$ and $j$ by a deletion, so the output distribution function minus the target one at that cut equals $B_p (j)(a_j - h_j (p))$ with
$ h_j (p) = (F_(m,q)(j-1) - F_(n,p)(j-1)) / (B_p (j)) = j/n + (j(n-j))/n integral_0^d (1-u)^(j-1) / (1 - p u)^n dif u. $ <eq-hj>
At $d = 0$ uniform deletion gives $j slash n$. Differentiating the binomial distribution function in $q$ gives $-j binom(m,j) q^(j-1)(1-q)^(m-j)$ by telescoping, and substitution and integration give @eq-hj, with $h_n = 1$.

_The informed selector._ It deletes a low with probability $min(1, h_j (p))$ for $j >= 1$, chooses uniformly within the indicated type and shuffles. The conditional laws within types match, and clipping each signed cut moves mass only between adjacent counts, so its TV error is at most $sum_(j >= 1) B_p (j)(h_j (p) - 1)_+$. Since $(1 - p d)^n >= 1 - n p d >= 3 slash 4$, $h_j (p) <= j slash n + 2 j (n-j) d slash n$. Clipping occurs only for $j > 1 slash (2d)$ and costs at most $2 j d$ there. On these counts $j - 3 > 1 slash (3d)$, so $2 j d <= 54 d^4 j(j-1)(j-2)(j-3)$, and the fourth factorial moment of the binomial count gives $R_star <= 54 d^4 n^4 p^4 <= 54 dot 16 (3 slash 4)^4 tau^2 < 384 tau^2$. This includes $n < 4$, where the excess is zero.

_The selector cannot tell the two masses apart._ From @eq-hj and the derivative of $(1 - p u)^(-n)$,
$ h_1 (p'') - h_1 (p') >= (n-1)(p'' - p') d^2 / 2 = tau / 2. $
Also $B_p (1) = n p (1-p)^(n-1) >= 3 slash 16$ in both cases. If $a_1$ is the same in both experiments, one of the two cut discrepancies is at least $3 tau slash 64$.

To make the proposal law fixed and diffuse, take $Q$ uniform on $[0,1]$ and a positive integer $M'$ divisible by $4 n$. Partition $[0,1]$ into $M'$ equal cells and choose exactly $p M'$ of them uniformly as low. For each partition the pool is iid uniform and its low count has the required binomial law. Except on an event of probability at most $binom(n, 2) slash M'$, all sampled locations lie in different cells. Given distinct cells and one low draw, choose the common shift $C = log(1 - p d)$ so that the visible log weights are $log(1 - d)$ on the low cell and $0$ elsewhere. Then the joint law of the visible locations and weight vector is the same for both values of $p$: each of the $n$ singleton label patterns has the same chance given the locations, and that chance depends only on $p$, $M'$ and $n$. So the selector has a common $a_1$ on this event. Write $cal(C)'$ for the event of distinct cells, $I$ for deleting a low and $a = Pr(I | cal(C)', J = 1)$. Averaged over the partition, the signed error at the first cut is
$ B_p (1)(a - h_1 (p)) + Pr(I, J = 1, cal(C)'^c) - a Pr(J = 1, cal(C)'^c), $
and the last two terms together are at most $Pr(cal(C)'^c)$ in absolute value. The average TV is at least the absolute value of this mean. Choose $M'$ with $binom(n,2) slash M' <= tau slash 256$. For one of the two masses the average regret is at least $3 tau slash 64 - tau slash 256 - 384 tau^2 >= tau slash 32$, and some fixed partition attains at least this value. $square$
