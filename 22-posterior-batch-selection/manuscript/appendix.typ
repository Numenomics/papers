#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

= Proofs for projected deletion and separation <app-deletion>

Throughout Appendices A--C, $Q$ and $P$ are equivalent probability measures on a standard Borel space, $W = dif P slash dif Q$, $L = log W$, and $D = KL(Q ∥ P) = EE_Q chi(L) < infinity$, where $chi(x) = e^x - 1 - x$ as in @eq-chi.

== Proof of Theorem 1 <app-thm1>

Let $n = m + 1$ and fix the pool $Y_1, dots, Y_n$. First replace the deletion probabilities by the signed masses $a_i slash n$, where $a_i = 1 + sum_(j=1)^n L_j - n L_i$. Under a uniform choice of the omitted index, weight the resulting ordered $m$-tuple by its score $a_i$. Integrating out the omitted candidate gives the signed density $1 + log Z + m D$ against $Q^(⊗ m)$, where $Z = exp(sum_(i=1)^m L_i)$: each of the $n$ omitted positions contributes the same integral by symmetry, and the omitted observation satisfies $EE_Q L = -D$. The target density is $Z$. Because $Z - 1 - log Z = chi(log Z) >= 0$ has expectation $m D$, the half-$L^1$ distance between this signed density and $Z$ is at most $m D$.

For a fixed pool, the half-$L^1$ distance between a probability vector $p$ and the signed masses $a_i slash n$ equals $n^(-1) sum_(i=1)^n (-a_i)_+$ whenever $p$ puts zero mass on indices with $a_i < 0$ and satisfies $n p_i <= (a_i)_+$ for every $i$. Both projected deletion and proportional clipping satisfy $n p_i <= (a_i)_+$. Averaging over pools cannot increase half-$L^1$ error by convexity. Under the range condition, $a_i = 1 + sum_(j != i) (L_j - L_i) >= 0$ almost surely, so the clipping cost vanishes and $R_A (P, Q) <= m D$.

In general, let $S = {i : a_i < 0}$, $b = abs(S)$, $z_i = n ind_(i in S) - b$, and $C = n(n - 1) slash 2 + 1$. Then
$ sum_(i=1)^n (-a_i)_+ = sum_(i=1)^n z_i L_i - b, quad sum_(i=1)^n z_i^2 = n b (n - b). $
If $b > 0$, then $1 <= b < n <= C$ (since $sum_i a_i = n > 0$ forbids $b = n$). For every $z >= -b$ and every real $x$,
$ z x <= C chi(x) + z^2 / (2 (C - b)). $ <eq-young>
Indeed, the supremum of $z x - C chi(x)$ over real $x$ equals $(C + z) log(1 + z slash C) - z$. As a function of $z$, its value and first derivative vanish at $z = 0$ and its second derivative $1 slash (C + z)$ is at most $1 slash (C - b)$ on $z >= -b$. Because $2(C - b) - n(n - b) = (n - 2)(b - 1) >= 0$, summing the quadratic term of @eq-young over $i = 1, dots, n$ yields at most $b$. Hence $sum_i (-a_i)_+ <= C sum_i chi(L_i)$, which also holds trivially when $b = 0$. Dividing by $n$ and taking expectations gives
$ R_A (P, Q) <= (m + C) D = ((m + 1)(m + 2)) / 2 D. $

For $1 <= k <= m$ disjoint groups of sizes $n_j = l_j + 1$, independence across groups and the product coupling inequality yield
$ R_A (P, Q) <= D sum_(j=1)^k ((l_j + 1)(l_j + 2)) / 2 = D / 2 (sum_(j=1)^k l_j^2 + 3 m + 2 k), $
both before and after the final uniform shuffle (which contracts TV). Balancing the group sizes so that $l_j$ differ by at most one minimizes $sum_j l_j^2$, attaining $m^2 slash k + b_0 (1 - b_0 slash k)$ where $b_0 = m mod k$. #h(1fr) $square$

The Lean modules `Foundations/Posterior/Deletion.lean` and `Projection.lean` formalize the one-spare bound and the range bound for finite supports; they fix the position of the omitted slot and swap the deleted index into it, and the final uniform shuffle preserves the guarantee.

_Perturbations in the log weights._ Let $p$ and $p'$ be projected deletion probabilities for two log-weight vectors $ell$ and $ell'$ on the same group of size $n$, with $u = p - p'$ and $Delta = ell - ell'$. Since $((x)_+ - (y)_+)^2 <= ((x)_+ - (y)_+)(x - y)$ and $sum_i u_i = 0$, the threshold shift cancels and for any common constant $c$,
$ sum_(i=1)^n u_i^2 <= -sum_(i=1)^n u_i (Delta_i - c) <= 1/2 (sum_(i=1)^n u_i^2 + sum_(i=1)^n (Delta_i - c)^2). $
Thus $norm(u)_2 <= norm(Delta - c)_2$, so the extra TV cost $1/2 norm(u)_1$ is at most $sqrt(n) norm(Delta - c)_2 slash 2$. Choosing $c$ at the midpoint of $Delta$ bounds this by $n (max Delta - min Delta) slash 4$. Charges add across groups.

== Proof of Proposition 1

_Part 1._ Take $m = 256$, $k = 1$, $p = 1 slash 2048$, $d = 1 slash 1024$, $H = 1 + d$, and $B = 1 - a$ with $a = p d slash (1 - p)$. Integrating the derivative $(w - 1) slash w$ of $w - 1 - log w$ above and below $w = 1$ gives
$ D <= epsilon_0 = (p d^2) / 2 + ((1 - p) a^2) / (2 (1 - a)) = 2097151 / 9002796913262592. $
Theorem 1 bounds the projected-deletion risk by $(257 dot 258 slash 2) epsilon_0 < 7.72281 dot 10^(-6)$ for every pair with $D <= epsilon_0$. Priority sampling keeps the $m$ largest values of $W_i slash U_i$. The output contains no high label if either the pool contains none, or the pool contains one high label with uniform $u$ and all $m$ low labels have uniforms below $B u slash H$, an event of probability $(B slash H)^m slash (m + 1)$. Two or more high labels cannot all be discarded. Subtracting the target probability $(1 - p H)^m = (1 - p)^m B^m$ of no high label gives
$ R_"priority" >= (1 - p)^m [1 - p + p (B slash H)^m - B^m] > 1.245609 dot 10^(-5). $
On this pair $m log(H slash B) <= m (H slash B - 1) <= 1$, so Theorem 1's range bound gives $R_A <= m D$, and the same-input ratio exceeds $208$. The exact checker `code/checks/deletion` verifies these rational inequalities, and `Posterior.LogDelete.comparison256` (in `Foundations/Posterior/Deletion.lean`) formalizes the categorical version.

_Part 2._ With one spare, VAROPT assigns inclusion probabilities $min(1, tau W_i)$ summing to $m$ and deletes one item with complementary probability. Distinct product-weight resampling @thams2023testing selects an $m$-subset with probability proportional to the product of its weights, so with one spare it deletes index $i$ with probability proportional to $1 slash W_i$. When the pool contains one high item among $m + 1$ draws, the probabilities of deleting it are
$ q_V = (1 - (m H) / (H + m B))_+, quad q_D = B / (B + m H). $
For either deletion probability $q$, the excess probability of outputting no high label equals $(1 - p)^m [1 - p + (m + 1) p q - B^m]$. Its right derivative in $d$ at $d = 0$ is $p (1 - p)^(m - 1) m slash (m + 1)$ for VAROPT and $p (1 - p)^(m - 1) m^2 slash (m + 1)$ for product weights. Both derivatives are strictly positive, while $D = O(d^2)$ as $d arrow.b 0$, so both rules have risk of order at least $sqrt(D)$. On the pair of part 1, the two excesses exceed $6.92 m epsilon_0$ and $1800 m epsilon_0$. Meanwhile, projected deletion satisfies the range condition once $m log(H slash B) <= 1$ and therefore has risk at most $m D$.

_Part 3._ In a group of size $n$, put $delta = 1 slash n$ and $beta' = 1 - delta$. Compare $p_i = (t - L_i)_+$ with $q_i = (1 - c' exp(L_i slash beta'))_+$, where $c'$ normalizes $sum_i q_i = 1$. We claim $TV(p, q) <= 6 sum_i chi(L_i)$. Set the trial multiplier $c_0 = beta' exp((delta - t) slash beta')$ and trial masses $q_i^0 = (1 - c_0 exp(L_i slash beta'))_+$. Because $e^x >= 1 + x$, we have $1 - c_0 exp(L_i slash beta') <= 1 - beta' (1 + (delta - t + L_i) slash beta') = t - L_i$, so $q_i^0 <= p_i$ for every $i$. Since $sum_i q_i^0 <= 1 = sum_i q_i$, normalization forces $c' <= c_0$ and hence $q_i >= q_i^0$. For $p_i > 0$, substituting $L_i = t - p_i$ gives $p_i - q_i^0 <= beta' chi((delta - p_i) slash beta')$, while $p_i - q_i^0 = 0$ when $p_i = 0$. Because $chi(x) <= x^2$ for all $x <= 1$ and $(delta - p_i) slash beta' <= delta slash beta' <= 1$,
$ TV(p, q) <= sum_(i=1)^n (p_i - q_i^0) <= 1 / beta' sum_(i=1)^n (p_i - delta)^2. $
Applying the log-perturbation inequality of @app-thm1 with $ell' = 0$ (whose projection is the uniform vector $delta$) gives $sum_i (p_i - delta)^2 <= sum_i (delta - p_i) L_i$. Applying @eq-young with $z = delta - p_i >= -beta'$ and $C = 1 + beta'$ yields
$ sum_(i=1)^n (p_i - delta)^2 <= (1 + beta') sum_(i=1)^n chi(L_i) + 1/2 sum_(i=1)^n (p_i - delta)^2. $
Absorbing the half-square gives $TV(p, q) <= (2 (1 + beta') slash beta') sum_i chi(L_i) <= 6 sum_i chi(L_i)$, because $beta' >= 1 slash 2$ for $n >= 2$. Averaging over pools, coupling across groups, and shuffling show that the two joint output laws differ by at most $6 (m + k) D$ in TV. #h(1fr) $square$

#pagebreak(weak: true)
= Proof of Theorem 2 <app-informed>

== Notation

Throughout this appendix all expectations are under $Q$, and we write $h^circle.small = h - EE h$. Set $a_0 = 3 slash 16$ and
$ Y = max(L, -a_0), quad U = Y - L >= 0, quad X = Y - EE Y, quad sigma^2 = EE X^2. $
Taylor's inequality gives $chi(v) >= (1 slash 2 - a_0 slash 6) v^2 = (15 slash 32) v^2$ for $v >= -a_0$, and $chi$ decreases on $(-infinity, 0]$, so $sigma^2 <= EE Y^2 <= (32 slash 15) D$. Write $x = m sigma^2$ and $t = m D$. Choose the unique $beta$ satisfying $EE (beta - Y)_+ = r = k slash m$ as in @eq-mark, and define
$ H = (Y - beta)_+, quad w = (beta - Y)_+ / r. $
Then $EE w = 1$, $w H = 0$, $Var w <= sigma^2 slash r^2$, and $X = H^circle.small + r (1 - w)$.

== The lower bound for the informed selector

Put $S_j = sum_(i <= j) H_i$, $phi(s) = ind_(s > m EE H)$, and $V_j = EE phi(S_j)$. Under the signed density $1 + sum_(i=1)^m X_i$, the event ${S_m > m EE H}$ has mass
$ V_m + JJ(H) + k (V_m - V_(m - 1)), $
because $EE[w_1 phi(S_m)] = EE[w_1 phi(S_m - H_1)] = V_(m - 1)$ using $w_1 H_1 = 0$ and independence. The target density $Z = exp(sum_(i=1)^m L_i)$ differs from $1 + sum_(i=1)^m X_i$ by $chi(log Z) - t - sum_(i=1)^m U_i^circle.small$. Because $H_i$ is nondecreasing in $L_i$ and $U_i$ is nonincreasing in $L_i$, monotone covariance in each coordinate gives $EE[-U_i^circle.small phi(S_m)] >= 0$, while $chi(log Z) >= 0$. Hence the target probability of ${S_m > m EE H}$ is at least the display above minus $t$. Meanwhile, because the marks $H_i$ are nonnegative and any selector must pick $m$ elements from a pool of $m + k$ draws, the output sum of marks never exceeds $S_(m+k)$, so every selector assigns probability at most $V_(m + k)$ to the event.

For $j >= 2$, the second difference $V_j - 2 V_(j - 1) + V_(j - 2)$ equals $EE[phi(S_j)(1 - w_1)(1 - w_2)]$, again using $w_i H_i = 0$. Averaging over all $binom(j, 2)$ index pairs, distinct products $(1 - w_a)(1 - w_b)$ are pairwise orthogonal even when they share an index, because $EE(1 - w_i) = 0$. Centering $phi(S_j)$ (which has variance at most $1 slash 4$) and applying Cauchy--Schwarz yields
$ abs(V_j - 2 V_(j - 1) + V_(j - 2)) <= (Var w) / (2 sqrt(binom(j, 2))). $
Summing the telescoping identity $V_(m + k) - V_m - k(V_m - V_(m - 1)) = sum_(a=1)^k (k + 1 - a)(V_(m + a) - 2 V_(m + a - 1) + V_(m + a - 2))$ and using $binom(m + a, 2) >= m^2 slash 2$ together with $sum_(a=1)^k (k + 1 - a) = k(k + 1) slash 2$ gives
$ R_star (P, Q) >= JJ(H) - t - ((1 + 1 slash k) x) / (2 sqrt(2)) >= JJ(H) - 3 t. $

== Integrating out the deleted observation

Fix a single group of $n$ iid scores $Y_1, dots, Y_n$ with variance $sigma^2$, and suppose projected deletion acts on these scores. Set $delta = 1 slash n$, $F(v) = Pr(Y <= v)$, $F_v (y) = (v - y)_+$, $b(v) = EE F_v (Y)$, $S(v) = sum_(i=1)^n F_v (Y_i)$, and $u(v) = n b(v)$. The population and empirical thresholds satisfy $u(theta) = 1$ and $S(T) = 1$. Let $g$ be the density of the ordered group output against $Q^(⊗ (n - 1))$. Given the retained draws $Y_1, dots, Y_(n - 1)$, write $EE_z$ for expectation over an independent draw with score $z = Y_n$. Then $g = n EE_z F_T (z)$: integrating any bounded test function over the $n$ possible deleted indices, all $n$ contributions agree by exchangeability and the uniform shuffle (including when ties occur).

Put $R = S(theta) - 1$ and define the signed masses $v_i = F_theta (Y_i) - R slash n$, which sum to one. With $G(y) = min(y, theta) = theta - F_theta (y)$, we have $EE R = 0$, $EE R^2 = n Var G(Y)$, and the linear approximation
$ g_0 = n EE_z v_n = 1 + sum_(i=1)^(n - 1) G(Y_i)^circle.small. $

#block(breakable: false)[
  #lemma(title: "Projection estimate")[
    With $H_theta = (Y - theta)_+$,
    $ 1/2 norm(g - g_0)_1 <= 2 n Var G(Y) + EE H_theta <= 2 n sigma^2 - 3 EE H_theta. $
  ]
]

#proof[
  Put $Z(v) = sum_(i=1)^n (ind_(Y_i <= v) - F(v))$ and define the oriented integrals
  $ cal(B)(v) = integral_v^theta Z(w) dif w, quad cal(A) = n EE_z integral_T^theta (ind_(z <= w) - F(w)) dif w. $
  Because $S'(w) = sum_i ind_(Y_i <= w)$ and $u'(w) = n F(w)$ almost everywhere, we have $cal(B)(T) = (S(theta) - S(T)) - (u(theta) - u(T)) = R + u(T) - 1$. Subtracting $g_0 = n EE_z (F_theta (z) - R slash n)$ from $g = n EE_z F_T (z)$ yields the exact identity $g - g_0 = EE_z cal(B)(T) - cal(A)$. All interchanges are justified because $min_i Y_i <= T <= min_i Y_i + 1$ and the integrands are bounded for fixed $n$.

  We first show $cal(A) >= 0$ pointwise given the retained draws. Increasing $z$ weakly increases the empirical threshold $T$, so for fixed $w$ the function $ind_(w < theta) - ind_(w < T)$ is nonincreasing in $z$. Its covariance with the nonincreasing indicator $ind_(z <= w)$ is therefore nonnegative. Integrating over $w$ gives $cal(A) >= 0$, and hence
  $ 1/2 norm(g - g_0)_1 = EE(g - g_0)_+ <= EE (cal(B)(T))_+. $
  Integrating out the deleted observation before taking positive parts yields this cancellation.

  _A martingale in the cutoff._ For $u(v) > 0$ put $M(v) = Z(v) slash (n F(v))$. Let $cal(G)_v$ be the $sigma$-algebra generated by revealing every score strictly above $v$ and, for scores at or below $v$, revealing only the event ${Y_i <= v}$. As $v$ decreases, $cal(G)_v$ grows. The conditional expectation $N(v) = EE[R | cal(G)_v]$ equals $cal(B)(v) + u(v) M(v)$ for $v <= theta$ and $M(v)$ for $v >= theta$. Indeed, when $v <= theta$ the increment $S(theta) - S(v)$ is $cal(G)_v$-measurable and each of the $n F(v) + Z(v)$ observations at or below $v$ contributes conditional mean $b(v) slash F(v)$ to $S(v)$; when $v >= theta$, only those at or below $v$ can contribute to $S(theta)$, each with conditional mean $delta slash F(v)$. Both formulas hold with ties.

  _A maximal bound._ Traverse any finite grid of cutoffs in decreasing order and reveal $R$ at the end. Let $K_"grid"$ be the maximum of $abs(N(v))$ on the grid. Stopping at the first crossing of a level $s > 0$ gives $s Pr(K_"grid" >= s) <= EE[abs(R) ind_(K_"grid" >= s)]$. Integrating over $s > 0$ gives $EE K_"grid"^2 <= 2 EE[K_"grid" abs(R)]$, and Cauchy--Schwarz yields $EE K_"grid"^2 <= 4 EE R^2$. Taking nested grids with dense union and right continuity gives the same bound for $K = sup_(u(v) > 0) abs(N(v))$. Almost surely $u(T) > 0$, since $T$ strictly exceeds the sampled minimum. This is the standard Doob $L^2$ argument applied to the ratio process $Z(v) slash F(v)$; Wellner @wellner1978limit studies limit theorems for the same empirical-to-true distribution ratio, whereas the finite-sample bound here is our own short derivation.

  _Either side of the threshold._ When $T <= theta$, differentiating $cal(B) slash u$ almost everywhere gives $(cal(B) slash u)' = -u' N slash u^2$. Integrating from $T$ to $theta$ with $cal(B)(theta) = 0$ yields $abs(cal(B)(T)) <= K (1 - u(T))$. Whenever $cal(B)(T) > 0$, we have $1 - u(T) <= R$, so $(cal(B)(T))_+ <= K abs(R)$. When $T >= theta$, we have $N = M$ and $dif S = (1 + M) dif u$ on $[theta, T]$, which gives
  $ cal(B)(T) = -integral_theta^T M dif S + integral_theta^T M^2 dif u <= K abs(R) + integral_theta^infinity M^2 dif u, $
  because $S(T) - S(theta) = -R$. By Tonelli's theorem, the final integral has expectation $n^(-1) integral_theta^infinity ((1 - F(v)) slash F(v)) dot n F(v) dif v = integral_theta^infinity (1 - F(v)) dif v = EE H_theta$. Combining both cases gives $EE(cal(B)(T))_+ <= EE[K abs(R)] + EE H_theta <= 2 EE R^2 + EE H_theta = 2 n Var G(Y) + EE H_theta$. For the second inequality, $F_theta (Y) H_theta = 0$ implies $Cov(G(Y), H_theta) = Cov(theta - F_theta (Y), H_theta) = (EE F_theta (Y))(EE H_theta) = delta EE H_theta$, and therefore $n sigma^2 = n Var(G(Y) + H_theta) >= n Var G(Y) + 2 EE H_theta$, which gives $2 n Var G(Y) + EE H_theta <= 2 n sigma^2 - 3 EE H_theta$.
]

== From one group to all outputs

For group $j$ of size $n_j = l_j + 1$, choose $theta_j$ with $b(theta_j) = delta_j = 1 slash n_j$ and put $G_j (y) = min(y, theta_j)$. By Lemma 1, the group output density satisfies $g_j = 1 + T_j + V_j$, where $T_j = sum_(i in "group" j) G_j (Y_i)^circle.small$, $EE T_j = 0$, $norm(T_j)_2^2 <= l_j sigma^2$, and $1/2 norm(V_j)_1 <= 2 n_j sigma^2 - 3 EE H$ (using $delta_j <= r$, so $theta_j <= beta$ and $(Y - theta_j)_+ >= H$).

_Multiplying signed approximations._ Telescope the product $product_j g_j - product_j (1 + T_j)$ one factor at a time. Each true density $g_j$ has unit $L^1$ norm, and any subproduct of signed factors has $L^1$ norm bounded by its $L^2$ norm $product_j (1 + norm(T_j)_2^2)^(1 slash 2) <= e^(x slash 2)$. Averaging the telescope in the forward order and the reverse order pairs each replaced term $V_j$ with two nonnegative exponents summing to at most $x slash 2$, so convexity bounds the average multiplier by $(1 + e^(x slash 2)) slash 2$. Summing over $j$ gives half-$L^1$ cost at most $(1 + e^(x slash 2))(1 + r) x - 3 k EE H$. Next, products of centered $T_j$ over distinct subsets of groups are mutually orthogonal, so dropping all terms of degree two or more costs at most
$ 1/2 sqrt(product_(j=1)^k (1 + norm(T_j)_2^2) - 1 - sum_(j=1)^k norm(T_j)_2^2) <= 1/2 sqrt(e^x - 1 - x). $ <eq-higher>
When $k = 1$, the first charge reduces to $2(1 + r) x - 3 EE H$ and the higher-order charge is zero.

_Aligning thresholds._ Uniform shuffling contracts $L^1$ and maps $1 + sum_j T_j$ to $1 + sum_(i=1)^m overline(G)(Y_i)^circle.small$, where $overline(G) = sum_j (l_j slash m) G_j$. Subtracting this from $1 + sum_(i=1)^m X_i$ leaves the centered sum of $sum_j (l_j slash m) (Y - theta_j)_+$. For any $v$ with $b(v) > 0$, Cauchy--Schwarz applied to $F_v (Y) = F_v (Y) ind_(Y <= v)$ gives
$ b(v)^2 = (EE[F_v (Y) ind_(Y <= v)])^2 <= F(v) EE F_v (Y)^2, $
and since $EE[F_v (Y) (1 - ind_(Y <= v))] = 0$, the identity $Var(F_v (Y)) = EE F_v (Y)^2 - b(v)^2 <= sigma^2$ gives $(1 - F(v)) slash F(v) <= sigma^2 slash b(v)^2$. Integrating $b'(v) = F(v)$ from $theta_j$ to $beta$ yields
$ EE[(Y - theta_j)_+ - H] = integral_(theta_j)^beta (1 - F(v)) dif v <= sigma^2 integral_(theta_j)^beta (b'(v)) / (b(v)^2) dif v = sigma^2 (n_j - m / k). $
Because centering at most doubles $L^1$ error, replacing each $(Y - theta_j)_+$ by $H$ adds half-$L^1$ cost at most
$ m sigma^2 sum_(j=1)^k (l_j / m) (n_j - m / k) = x (1 + r Var_j l_j) <= (1 + r / 4) x, $
with exact coefficient $x$ when $k = 1$. The remaining linear discrepancy has half-$L^1$ norm $JJ(H)$.

== The negative log tail and the constants

Raising a single log score in a group of size $n$ by $h >= 0$ lowers its deletion probability and weakly raises all others. If the score belongs to $j$ active indices, its probability decreases at rate $1 - 1 slash j <= 1 - 1 slash n$, and at rate $0$ if inactive; continuity handles regime changes and ties. Thus the categorical deletion law moves by at most $(1 - 1 slash n) h$ in TV. Replacing $L$ by $Y = L + U$ across all $k$ groups therefore costs at most $m EE U$ in TV. Meanwhile, the half-$L^1$ distance between $1 + sum_(i=1)^m X_i$ and the target density $Z$ is at most $max(t, m EE U)$: their difference equals $(chi(log Z) - t) - (sum_i U_i - m EE U)$, the difference of two nonnegative random variables shifted to zero mean, so shifting the one with smaller mean upward equalizes the means without exceeding the larger mean.

If $t >= 1 slash 12$, both the upper bound and the regret bound hold trivially because $R_A <= 1$. If $r >= 1 slash 4$, Theorem 1 gives $R_A <= (1 slash (2 r) + 3 slash 2 + 9 r slash 8) t <= (37 slash 8) t$. Assume now $r <= 1 slash 4$ and $t <= 1 slash 12$, so $x <= (32 slash 15) t <= 8 slash 45$. Then $e^(x slash 2) <= 1 slash (1 - x slash 2) <= 45 slash 41$, so $(1 + e^(x slash 2)) slash 2 <= 43 slash 41$, and @eq-higher is at most $3 x slash 8$ via $e^x - 1 - x <= x^2 slash (2(1 - x slash 3))$. Combining the telescoping, higher-order, and threshold-alignment charges shows that the output density differs from $1 + sum_i X_i$ by at most $JJ(H) + c x - 3 k EE H$ in half-$L^1$, with $c = 63 slash 16$ for $k = 1$ and $c = 65 slash 16$ for $k >= 2$.

Set $B' = 32 slash 15$ and $A' = 1 + B' c$. We claim the pointwise inequalities
$ c Y^2 + U <= (A' - 1) chi(L), quad c Y^2 + 2 U <= A' chi(L). $
For $L >= -a_0$, $U = 0$ and $Y^2 <= B' chi(L)$ gives both bounds. For $L = -z <= -a_0$, $Y^2 = a_0^2$ is constant while $chi'(-z) = 1 - e^(-z) >= a_0 - a_0^2 slash 2$, so the first inequality holds because $(A' - 1)(a_0 - a_0^2 slash 2) > 1$. For the second inequality, on $z in [a_0, 1 slash 4]$ we have $chi(-z) >= 11 z^2 slash 24$ and the minimum of $A' (11 slash 24) z^2 - 2 z + (2 a_0 - c a_0^2)$ is nonnegative, while for $z >= 1 slash 4$ the slope satisfies $A' (1 - e^(-1 slash 4)) >= 7 A' slash 32 > 2$. Taking expectations, using the first inequality if $m EE U <= t$ and the second otherwise, yields
$ R_A (P, Q) <= JJ(H) + A'' t - 3 k EE H, quad A'' = 47 / 5 " for " k = 1, quad A'' = 29 / 3 " for " k >= 2. $ <eq-RA-saving>
Combining @eq-RA-saving with the informed lower bound gives regret coefficient at most $A'' + 1 + B'(1 + 1 slash k) slash (2 sqrt(2)) < 12$ in both cases. The exact rational checker `code/checks/constants` verifies every numerical inequality in this subsection. #h(1fr) $square$

= Proofs of Theorems 3 and 4 and Proposition 2 <app-transition>

== Two limits of the comparison <app-limits>

_A rare observation._ Take $k = 1$ and a cell of proposal mass $m^(-4)$ and target mass $m^(-2)$. Then $D tilde m^(-2)$, and every selector errs by at least $(1 - m^(-4))^(m + 1) - (1 - m^(-2))^m tilde 1 slash m tilde m D$ on the event that the batch contains the cell. Yet $H$ is $1$-Lipschitz in $L$, giving $JJ(H) = O(m^(-3) log m)$. Thus an $o(m D)$ remainder in approximating $R_star$ by $JJ(H)$ is impossible uniformly.

_Proportional clipping._ Take $k = 1$, let $B$ be uniform on ${-2, 0, 2}$, and set $L = B slash m - log EE[e^(B slash m)]$, so $m D tilde 4 slash (3 m)$. For large $m$, the truncated score of @app-informed is $X = B slash m$, the centered values of $m H$ are $(-1 slash 2, -1 slash 2, 1)$ with variance $1 slash 2$, and Theorem 2 with the central limit theorem gives $sqrt(m) R_A -> (1 slash 2)^(1 slash 2) slash sqrt(2 pi)$ and the same limit for $sqrt(m) R_star$. For proportional clipping, put $n = m + 1$, $v(b) = (m slash n - b)_+$, $a_1 = EE v(B) = 4 slash 3 + O(m^(-1))$, and $u = n^(-1) sum_(i=1)^n B_i$. The deletion probabilities are proportional to $(m slash n + u - B_i)_+$, so on ${abs(u) <= 1 slash 4}$ the active values are exactly $-2$ and $0$, while the complement has probability $O(1 slash m)$ by Chebyshev's inequality. Expanding the reciprocal normalizer around $a_1$ and integrating out the deleted observation yields the output density $1 - (n a_1)^(-1) sum_(i=1)^m (v(B_i) - a_1) + O_(L^1)(1 slash m)$. Multiplied by $m$, the centered residual per coordinate converges to $B - 1 + (1 - B)_+ slash (4 slash 3)$, which takes values $(-3 slash 4, -1 slash 4, 1)$ with variance $13 slash 24$. Hence $R_"proportional" slash R_star -> sqrt(13 slash 12) > 1$. Projected deletion avoids this loss because solving for the simplex threshold adjusts the deletion weights on the two lower states.

== The residual mark

For $v >= 0$, recall $U(v, s) = (sqrt(v^2 + 2 s^2) - v) slash 2$ from @eq-F and define
$ cal(M)(v) = max_(0 <= eta <= 1) (1 + eta / m)^(-m) (sqrt(2 m D eta) - v eta). $ <eq-calM>

#lemma(title: "Residual mark")[
  For every $v >= 0$ and every equivalent pair $(P, Q)$ with $D < infinity$ (with no second-moment assumption on $L$),
  + _(Unconditional.)_ $JJ((L - v)_+) <= U(v, sqrt(m D))$.
  + _(Via the symmetric-event variance bound.)_ Assuming the symmetric-event inequality $m Var Pr(E | X_1) <= m b^2 (b^(-1 slash m) - 1)$ of @scholz2026pinsker (derived from Theorem 1.1 of @lebedev2026sum), $JJ((L - v)_+) <= cal(M)(v)$.
]

#proof[
  Put $U' = (L - v)_+$ and let $E = {sum_(i=1)^m U'_i < m EE U'}$ be the symmetric event that the sum lies below its mean. Write $p = Pr(E)$, $b = max(p, 1 - p)$, and $g(x) = Pr(E | X_1 = x)$. Set $u = (p - g)_+ ind_(U' > 0)$, $beta_2 = EE u^2$, and $eta = m beta_2 slash b^2$. Evaluating $JJ(U')$ from the negative part of the centered sum gives
  $ JJ(U') = m EE[U' (p - g)] <= m EE[L_+ u] - m v EE u <= m sqrt(2 D beta_2) - (m v beta_2) / b, $
  using Cauchy--Schwarz with $EE(L_+)^2 <= 2 D$ (from $chi(x) >= x^2 slash 2$ for $x >= 0$), and $EE u >= beta_2 slash b$ (from $0 <= u <= b$). Factoring out $b$ yields
  $ JJ(U') <= b (sqrt(2 m D eta) - v eta). $ <eq-J-factor>

  For part 1, the centered functions $g(X_i) - p$ are mutually orthogonal and their sum is the first-order projection of $ind_E - p$. Expanding $EE[(ind_E - p - sum_(i=1)^m (g(X_i) - p))^2] >= 0$ gives $m Var g(X_1) <= p(1 - p) = b(1 - b)$. Since $beta_2 <= Var g(X_1)$, we obtain $eta <= (1 - b) slash b$, or equivalently $b <= 1 slash (1 + eta)$ for all $eta >= 0$. Substituting into @eq-J-factor gives
  $ JJ(U') <= sup_(eta >= 0) (sqrt(2 m D eta) - v eta) / (1 + eta). $
  Setting $eta = x^2$, the right side is the supremum of the Rayleigh quotient of the symmetric $2 times 2$ matrix with diagonal $(0, -v)$ and off-diagonal entries $sqrt(m D slash 2)$ over vectors $(1, x)$ with $x >= 0$. Because the off-diagonal entries are nonnegative, a top eigenvector has nonnegative coordinates, so the supremum equals the largest eigenvalue $U(v, sqrt(m D))$.

  For part 2, replacing $m Var g(X_1) <= b(1 - b)$ by the sharper inequality $m Var g(X_1) <= m b^2 (b^(-1 slash m) - 1)$ yields $eta <= m (b^(-1 slash m) - 1)$, that is $b <= (1 + eta slash m)^(-m)$, together with $eta <= m (2^(1 slash m) - 1) <= 1$ because $b >= 1 slash 2$ and $(1 + 1 slash m)^m >= 2$. Since the bracket in @eq-J-factor is nonnegative whenever $JJ(U') > 0$, substituting this bound on $b$ gives $JJ(U') <= cal(M)(v)$.
]

For finite alphabets, `AppliedOverlap.lean` formalizes part 2 of Lemma 2 as `logResidualInequality`.

== Proof of Theorem 4

_Threshold reduction._ Assume $r <= 1 slash 4$ and $m D <= 1 slash 16$. Write $Psi(v)$ for either $U(v, sqrt(m D))$ (in part 1) or $cal(M)(v)$ (in part 3). Both functions are nonincreasing on $[0, infinity)$ with $Psi(0) <= sqrt(m D slash 2) <= 1 slash 2$ and Lipschitz constant at most $1 slash 2$: for $U$, $abs(partial U slash partial v) = (1 - v slash sqrt(v^2 + 2 m D)) slash 2 <= 1 slash 2$, and for $cal(M)$, the slope at any $eta in [0, 1]$ has magnitude $eta (1 + eta slash m)^(-m) <= 1 slash 2$ because $(1 + 1 slash m)^m >= 2$.

Because $r > 0$, the threshold $beta$ of @eq-mark is strictly greater than $-a_0 = -3 slash 16$, so $H = (L - beta)_+$. If $beta >= 0$, Lemma 2 gives $JJ(H) <= Psi(beta)$. If $-a_0 < beta < 0$, put $z' = -beta > 0$. Then $H$ differs by a constant from $V' = max(L, -z')$, which satisfies $EE V'^2 <= 2 D slash (1 - z' slash 3)$. Repeating the proof of Lemma 2 for $V'$ without restricting to positive values yields $JJ(V') <= (1 - z' slash 3)^(-1 slash 2) Psi(0) <= (1 + z') Psi(0) <= Psi(0) + z' slash 2$. Combining both signs of $beta$ with the $1 slash 2$-Lipschitz property of $Psi$ gives
$ JJ(H) <= Psi(r) + 1/2 (r - beta)_+ <= Psi(r) + 1/2 (EE H + D), $
because $r - beta = EE H - EE Y$ and $EE Y >= EE L = -D$. Inserting this into @eq-RA-saving, the negative term $-3 k EE H$ absorbs $1/2 EE H$, leaving
$ R_A (P, Q) <= Psi(r) + (29 / 3 + 1 / (2 m)) m D. $ <eq-RA-Psi>

_Part 1 (direct bound and comparison)._ Because $r = k slash m <= 1 slash 4$ with $k >= 1$ forces $m >= 4$, we have $29 slash 3 + 1 slash (2 m) <= 235 slash 24$. Setting $Psi = U$ in @eq-RA-Psi and using $D <= epsilon$ proves $R_A <= U(r, s) + (235 slash 24) s^2$.

To compare $U$ and $F$, scale $s = 1$ by homogeneity and set $rho' = r slash s >= 0$. Clearly $F(r, s) <= U(r, s)$ because $1 + lambda <= e^lambda$. Let $eta > 0$ and $lambda in (0, 1 slash 2]$ maximize the rational and exponential expressions for $U(rho', 1)$ and $F(rho', 1)$. Their first-order conditions are
$ rho' = (1 - eta) / sqrt(2 eta), quad rho' = (1 - 2 lambda) / ((1 - lambda) sqrt(2 lambda)). $
For every $x in (0, 1 slash 2]$, the first right-hand side exceeds the second, and it decreases strictly in $x$, which forces $eta > lambda$. Differentiating $log U(rho', 1)$ and $log F(rho', 1)$ with respect to $rho'$ by the envelope theorem gives $-sqrt(x) slash (sqrt(2) - rho' sqrt(x))$ evaluated at $x = eta$ and $x = lambda$ respectively. Because this derivative decreases strictly in $x$, the ratio $U(rho', 1) slash F(rho', 1)$ decreases strictly in $rho'$ from $U(0, 1) slash F(0, 1) = (1 slash sqrt(2)) slash (1 slash sqrt(e)) = sqrt(e slash 2)$ at $rho' = 0$ toward $1$ as $rho' -> infinity$.

_Part 3 (sharp upper bound)._ Set $Psi = cal(M)$ in @eq-RA-Psi. At a maximizer $eta in [0, 1]$ of @eq-calM with $v = r$, completing the square bounds the bracket $sqrt(2 m D eta) - r eta$ by $m D slash (2 r)$. Because $0 <= eta - m log(1 + eta slash m) <= eta^2 slash (2 m)$, replacing $(1 + eta slash m)^(-m)$ by $e^(-eta)$ changes the value by at most
$ (eta^2) / (2 m (1 + eta)) dot (m D) / (2 r) <= (m D) / (8 k), $
using $eta^2 slash (1 + eta) <= 1 slash 2$ on $[0, 1]$ and $m r = k$. Since $m >= 4 k >= 4$, the coefficient in @eq-RA-Psi increases by at most $1 slash 8$, and $29 slash 3 + 1 slash 8 + 1 slash 8 < 10$. Hence $R_A <= F(r, s) + 10 s^2$. Evaluating @eq-F at $lambda = min(1, (s slash r)^2) slash 2$ gives $F(r, s) >= e^(-1 slash 2) min(s, s^2 slash r) slash 2$, which implies $s^2 = O((r + s) F(r, s))$ and hence $R_A <= F(r, s)(1 + O(r + s))$.

_Part 2 (unconditional minimax lower bound)._ Write $delta = s^2 slash r^2 > 0$. The maximum in @eq-F is strictly positive and attained at an interior point $lambda in (0, 1 slash 2)$ solving $sqrt(2 delta) = sqrt(lambda)(1 - lambda) slash (1 slash 2 - lambda)$. Setting $y = 1 slash (1 - 2 lambda) > 1$ gives the equivalent algebraic system
$ (y - 1)(1 + y)^2 = 4 delta y, quad lambda = (y - 1) / (2 y), quad F(r, s) = r lambda y e^(-lambda), $
from which $(y - 1)^2 <= 4 delta$ and hence $y <= 1 + 2 sqrt(delta)$.

Consider a two-cell experiment in $cal(C)$ with high-cell proposal mass $p = lambda slash (m + 1)$ and likelihood ratio $1 + z''$, where $z'' = r(1 + y) <= 2 r + 2 s <= 1$, and low-cell ratio $1 - a$ with $a = p z'' slash (1 - p)$. Note that $lambda z''^2 = r^2 lambda (1 + y)^2 = 2 r^2 delta = 2 m epsilon$ and $p(1 + z'') <= 1 slash (m + 1) <= 1 slash 5$. By the rational divergence bound of Proposition 1,
$ D <= (p z''^2) / 2 (1 + p / (1 - p(1 + z''))) <= epsilon m / (m + 1) (1 + 1 / (2 m)) <= epsilon. $
When all $m + k$ pool draws land in the low cell, no selector can return a high draw. Subtracting the target probability of zero high draws gives
$ RR_(m, k)(cal(C)) >= (1 - p)^m [(1 - p)^k - (1 - a)^m] >= (1 - p)^m [m a - k p - ((m a)^2) / 2]. $
Here $m a - k p >= lambda r y m slash (m + 1)$, $m a <= lambda z''$, and $(m a)^2 slash (2 lambda r y) <= z'' slash 2$. Finally, $(1 - p)^m >= exp(-m p slash (1 - p)) >= e^(-lambda)$ and $1 slash (m + 1) + z'' slash 2 <= 2 r + s$, proving $RR_(m, k)(cal(C)) >= (1 - 2 r - s) F(r, s)$. #h(1fr) $square$

== Proof of Proposition 2

Let $T' = min_(1 <= i <= m + 1) (W_i slash U_i)$ be the deleted item's priority score, which separates the $m$ kept items from the omitted one. Let $1 slash u = EE_Q min(1, W slash T')$ be the survival probability of an independent draw exceeding $T'$. Because $W_i slash U_i$ has a continuous distribution, the survival probabilities $1 slash u_i$ are iid uniform on $(0, 1)$, so $1 slash u$ is distributed as the maximum of $m + 1$ independent uniforms (hence $Pr(u >= t) = t^(-m - 1)$ for $t >= 1$). Conditional on $T'$ and on the identity of the omitted index, the $m$ retained draws are independent with density $u min(1, W slash T') = min(u, W slash b')$ against $Q$, where $b' = T' slash u <= 1$ because $EE_Q W = 1$. The pointwise density shortfall relative to $W$ is therefore at most $(W - u)_+$. Coupling the $m$ independent retained draws to $P^(⊗ m)$ and averaging over $u$ yields $R_"priority" <= m EE_Q EE_u (W - u)_+$. For $w >= 1$,
$ EE_u (w - u)_+ = integral_1^w (1 - t^(-m - 1)) dif t <= (m + 1)(w - 1 - log w), $ <eq-priority>
while the left side vanishes for $w < 1$. Taking expectations over $W$ gives $R_"priority" <= m(m + 1) D$.

For the matching lower bound along $0 < m^3 epsilon -> 0$, put $h = (m^3 epsilon)^(1 slash 4) -> 0$, $w = 1 + h slash m$, and $p = 2(1 - h) h^2 slash m$. Take a two-cell pair in $cal(C)$ with high-cell proposal mass $p$, high ratio $w$, and normalized low ratio. Since $p = O(h^2)$ and $p (w - 1)^2 slash 2 = (1 - h) epsilon$, the rational divergence bound of Proposition 1 stays at most $epsilon$ eventually. Conditional on $u$, each retained draw lands in the high cell with probability $p w - p (w - u)_+$ (exact when $u >= w$, capped at $u$ when $u < w$). On the event that at least one output is high, subtracting the conditional output probability from the target probability gives shortfall at least
$ m (1 - p w)^(m - 1) p EE_u (w - u)_+ >= m (1 - p w)^(m - 1) p ((m + 1)(w - 1)^2) / (2 w^(m + 2)), $
by bounding the derivative of the integrand in @eq-priority from below by $(m + 1) t^(-m - 2) >= (m + 1) w^(-m - 2)$ on $[1, w]$. Since $m p -> 0$ and $w^(m + 2) -> 1$, this lower bound is asymptotic to $m(m + 1) epsilon$, matching the upper bound. Dividing by Theorem 1's bound $(m + 1)(m + 2) epsilon slash 2$ gives the ratio statement. #h(1fr) $square$

== Proof of Theorem 3 <app-thm3>

Write $n = m + 1$, $tau = m epsilon <= 2^(-15)$, and $d = sqrt(2 n epsilon) <= 2 sqrt(tau) <= 1 slash 64$. Give a low region proposal mass $p$ and raw weight $1 - d$, and its complement raw weight $1$. Its target mass is $q = p(1 - d) slash (1 - p d)$, and the log normalizer is $log(1 - p d)$. Consider the two values $p' = 1 slash (4 n)$ and $p'' = 3 slash (4 n)$. Differentiating $D$ twice in $d$ gives
$ D = log(1 - p d) - p log(1 - d) <= (p (1 - p) d^2) / (2 (1 - d)^2) <= (3 epsilon) / (4 (1 - d)^2) < epsilon. $

Let $F_(m, q)$ be the $Bin(m, q)$ distribution function and $B_p (j) = binom(n, j) p^j (1 - p)^(n - j)$ the pool low-count probability. Given $j$ low draws in the pool, let $a_j$ be the probability that a selector deletes a low draw (with $a_0 = 0$). Because deleting one item changes the low count by at most one, only pool count $j$ can cross the cut between $j - 1$ and $j$, so the output distribution function minus $F_(m, q)$ at $j - 1$ equals $B_p (j) (a_j - h_j (p))$, where
$ h_j (p) = (F_(m, q)(j - 1) - F_(n, p)(j - 1)) / (B_p (j)) = j / n + (j (n - j)) / n integral_0^d ((1 - u)^(j - 1)) / ((1 - p u)^n) dif u. $ <eq-hj>
Indeed, at $d = 0$ uniform deletion gives $h_j (p) = j slash n$; differentiating $F_(m, q)(j - 1)$ with respect to $q$ gives $-j binom(m, j) q^(j - 1)(1 - q)^(m - j)$ by telescoping, and substituting $q(u) = p(1 - u) slash (1 - p u)$ integrates to @eq-hj (with $h_n (p) = 1$).

_The informed selector._ Knowing $p$, the informed selector deletes a low draw with probability $min(1, h_j (p))$ for $j >= 1$, chooses uniformly within the selected label class, and shuffles. Conditional laws inside each label class match $P$ and $Q$, and clipping $h_j (p)$ at $1$ moves probability mass only between adjacent counts, so
$ R_star (P, Q) <= sum_(j=1)^n B_p (j) (h_j (p) - 1)_+. $
Because $(1 - p d)^n >= 1 - n p d >= 3 slash 4$, @eq-hj yields $h_j (p) <= j slash n + 2 j (n - j) d slash n$. Clipping can occur only when $j > 1 slash (2 d)$ and adds at most $2 j d$ there. For $j > 1 slash (2 d) >= 32$, we have $j - 3 > 1 slash (3 d)$, so $2 j d <= 54 d^4 j(j - 1)(j - 2)(j - 3)$. Taking expectations via the fourth factorial moment of $Bin(n, p)$ gives
$ R_star (P, Q) <= 54 d^4 n^4 p^4 <= 54 dot 16 (3 / 4)^4 tau^2 < 384 tau^2, $
which holds trivially for $n < 4$ as well since $h_j (p) <= 1$ there.

_Indistinguishability without the normalizing constant._ From @eq-hj and the derivative of $(1 - p u)^(-n)$ in $p$,
$ h_1 (p'') - h_1 (p') >= (n - 1)(p'' - p') d^2 / 2 = tau / 2. $
Moreover, $B_p (1) = n p (1 - p)^(n - 1) >= 3 slash 16$ for both $p'$ and $p''$. Thus if a selector uses the same deletion probability $a_1$ in both experiments, one of the two cut discrepancies $B_p (1) abs(a_1 - h_1 (p))$ is at least $3 tau slash 64$.

To realize this on a fixed diffuse proposal $Q = "Unif"[0, 1]$, choose a positive integer $M'$ divisible by $4 n$, partition $[0, 1]$ into $M'$ equal subintervals, and select $p M'$ of them uniformly at random as the low region. For every realized partition, the pool is iid uniform and its low count $J$ follows $Bin(n, p)$. Outside a collision event $cal(C)'^c$ of probability at most $binom(n, 2) slash M'$, all $n$ pool points fall in distinct subintervals. Choose the shift $C = log(1 - p d)$ so that the visible shifted log weights are $log(1 - d)$ on the low region and $0$ on its complement. Conditional on $cal(C)'$ and $J = 1$, every one of the $n$ singleton patterns of log weights is equally likely given the pool locations, identically under $p'$ and $p''$. Consequently, the selector's conditional probability $a = Pr(I | cal(C)', J = 1)$ of deleting the unique low draw is the same for both values of $p$, where $I$ denotes the event of deleting a low draw. Averaged over the random partition, the signed error at the first cut equals
$ B_p (1)(a - h_1 (p)) + Pr(I, J = 1, cal(C)'^c) - a Pr(J = 1, cal(C)'^c), $
whose last two terms have combined magnitude at most $Pr(cal(C)'^c)$. Because the average TV is at least the absolute value of this mean, choosing $M'$ so that $binom(n, 2) slash M' <= tau slash 256$ ensures that for one of $p'$ or $p''$, the average regret is at least
$ 3 / 64 tau - 1 / 256 tau - 384 tau^2 >= tau / 32, $
using $tau <= 2^(-15)$. Hence at least one fixed partition attains regret at least $tau slash 32$. #h(1fr) $square$
