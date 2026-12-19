#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

#show: paper.with(
  title: "Sharp Pinsker bounds for iid products and minimax selection of posterior batches",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working preprint",
  date: "December 2026",
  abstract: [
    Suppose we draw $m+k$ proposals from an approximation $Q$ to a posterior $P$, can compute the weights $dif P slash dif Q$ only up to a constant, and want to return $m$ of the proposals as a batch that behaves like $m$ independent posterior draws.
    How close can the joint law of the batch be to $P^(⊗ m)$ if all we know is that $D = KL(Q ∥ P)$ satisfies $m D <= c$?
    We first solve the testing problem behind this question.
    For every batch size $m$ and budget $c$ we find the largest total variation distance between $Q^(⊗ m)$ and $P^(⊗ m)$, show that a two-cell experiment attains it and characterize equality.
    The largest distance decreases strictly in $m$ to the value for two Poisson counts, with an explicit $1 slash m$ correction.
    For $m=1$ our formula reduces to the sharp bound of Fedotov, Harremoës and Topsøe.
    For $m >= 2$ the proof uses a variance bound for symmetric events, which we derive from a recent hypergraph degree theorem of Lebedev.
    We then study selection.
    At a fixed positive budget and a small spare fraction $k slash m$, a rule that keeps one proposal near the largest log weight attains the exact minimax error.
    That error is the probability that the pool misses a rare region minus its target probability for the batch.
    When the budget vanishes, a rule that deletes one proposal per group with probabilities from a simplex projection of the log weights has joint error at most $(m+1)(m+2)D slash 2$ with one spare.
    It stays within $12 m D$ of a selector that knows both laws and attains the sharp worst-case transition.
    VAROPT and product-weight resampling can have error of order $sqrt(D)$ on the same inputs.
  ],
  keywords: ("Pinsker inequality", "product measures", "total variation", "importance resampling", "Poisson limit", "minimax selection", "posterior sampling"),
  bib-path: "/19-product-pinsker-batches/manuscript/references.bib",
)

#set math.equation(supplement: none)
#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(el.numbering, ..counter(math.equation).at(el.location())))
  } else { it }
}

= Introduction <sec-intro>

Variational inference, Laplace fits and other approximations give us a distribution $Q$ from which we can draw cheaply. If we can evaluate the unnormalized posterior density, importance weights $w prop dif P slash dif Q$ correct $Q$ toward the posterior $P$. The normalizing constant is unknown, so the weights are known only up to a common factor. Pareto-smoothed importance sampling uses the tail of these weights to judge whether the correction can be trusted @vehtari2024pareto @yao2018evaluating.

Many steps of a Bayesian workflow need draws rather than weights. Rank-based calibration checks place a simulated parameter among $m$ posterior draws. Posterior predictive checks and downstream tests consume a batch of $m$ draws as if they were independent. Sampling importance resampling @smith1992sampling @gordon1993novel turns weighted proposals into such a batch, and several resampling schemes are available @douc2005comparison @gerber2019negative. None of them returns $m$ draws whose joint law is exactly $P^(⊗ m)$. We ask how close this joint law can be.

We measure the error in total variation (TV) between the law of the whole ordered batch and $P^(⊗ m)$, averaged over fresh pools. This loss controls every event of the batch at once, for example the event that several rank statistics fall in the same extreme bin. The selector sees $m+k$ fresh proposals and their log weights up to an unknown shift. As quantitative information we assume a bound on the divergence $KL(Q ∥ P)$ of the proposal from the target. Variational inference minimizes this divergence @minka2005divergence @dhaka2021challenges. Throughout the paper $Q$ is the proposal, $P$ the target and the divergence is $KL(Q ∥ P) = EE_Q log(dif Q slash dif P)$.

A testing problem governs what any selector can achieve. Every selector returns members of the pool. Suppose $P$ gives a region much more mass than $Q$ does. If the pool contains no proposal from that region, no selector can return one. The size of this unavoidable error depends on how far apart $Q^(⊗ m)$ and $P^(⊗ m)$ can be when the total divergence $m KL(Q ∥ P)$ is at most $c$. Pinsker's inequality applied to the product gives the bound $sqrt(c slash 2)$ for every $m$. For $m=1$ the exact answer is the sharp lower bound on divergence at fixed variation of Fedotov, Harremoës and Topsøe @fedotov2003refinements. For $m >= 2$ the problem changes because the joint law must be a product of identical factors. If we collapse the batch to the outcome of a single test, we lose this product structure.

== Contributions

Part I of the paper solves this extremal problem. Theorem 1 gives the exact value $T_m (c)$ of the largest TV distance between $Q^(⊗ m)$ and $P^(⊗ m)$ under $m KL(Q ∥ P) <= c$, for every $m >= 1$ and $c > 0$. A two-cell experiment attains it. The best test asks whether the batch contains any observation from the cell that $P$ favors. We also characterize all pairs that attain the bound. $T_m (c)$ decreases strictly in $m$ to the value $V(c)$ for two Poisson counts, and $T_m (c) = V(c) + c A V'(c) slash (2m) + O(m^(-2))$ for an explicit $A$ (Theorem 2). At small budgets $T_m (c) tilde (1-1 slash (2m))^(m-1 slash 2) sqrt(c)$, so the ratio of $T_m (c)$ to Pinsker's bound $sqrt(c slash 2)$ tends to $sqrt(2 slash e) approx 0.858$ as $m$ grows. A stability theorem (Theorem 3) says that a pair whose product distance is close to the maximum is close to optimal for one weighted test of a _single_ observation.

The proof for $m >= 2$ rests on a bound for the variance of the conditional probability of a symmetric event given one observation (Lemma 1). We derive it from the theorem of Lebedev @lebedev2026sum on the largest sum of squared degrees in a uniform hypergraph. Lebedev states his theorem for integer rank. The exponent $2-1 slash m$ in our bound comes from the density of a complete subhypergraph, and Appendix A gives the derivation.

Part II applies these results to selection. Theorem 4 gives the exact minimax error at a fixed positive budget $c$ and a small spare fraction $rho = k slash m$,
$ B_(m,k)(c) = max {(1-r)^(m+k) - (1-s)^m : 0 <= r <= s <= 1, m kl(r,s) <= c}, $
where $kl$ is the binary divergence. A rule that keeps one proposal whose log weight lies within $rho^(1 slash 4)$ of the largest one, and fills the other places uniformly, attains this error. It needs neither $c$ nor the normalizing constant. When the budget vanishes we study a different rule, which deletes one proposal from each small group. The deletion probabilities are the Euclidean projection of the negative log weights onto the probability simplex. With one spare the joint error is at most $(m+1)(m+2)D slash 2$ for every pair with $D = KL(Q ∥ P)$ finite (Theorem 5). For $1 <= k <= m$ the rule is within $12 m D$ of the best selector that knows both laws (Theorem 6). With one spare, no selector that sees only the pool and relative weights can improve the order $m D$ uniformly (Theorem 7). As the spare fraction and $m D$ tend to zero, the worst-case error of the rule matches a sharp transition curve (Theorem 8). VAROPT @cohen2008varopt and product-weight resampling @thams2023testing can have error of order $sqrt(D)$, and with one spare the leading worst-case error of priority sampling @duffield2007priority is larger by the factor $2m slash (m+2)$.

Lebedev's theorem enters Theorems 1--4 and the sharp constant in Theorem 8. The finite bound, the comparison with the informed selector, and a version of the transition that loses at most a factor $sqrt(e slash 2)$ do not use it. Parts of the argument are checked in Lean 4 and by exact rational arithmetic. The rest are written proofs. @sec-status lists which is which.

== Outline

@sec-related reviews related work. @sec-setting fixes notation and the selection problem. @sec-part1 states the results of Part I and outlines the proof of Theorem 1. @sec-fixed and @sec-deletion state the selection results at fixed and vanishing budget. @sec-numerics illustrates them with exact calculations. @sec-discussion discusses what a posterior application requires, the scope of the guarantees and the status of the proofs. Appendices A--I contain the proofs.

= Related work <sec-related>

== Pinsker-type inequalities and products

For one pair of laws, the largest variation distance at a given divergence is known exactly. Fedotov, Harremoës and Topsøe @fedotov2003refinements give the sharp lower bound on divergence in terms of variation distance. Our Theorem 1 at $m=1$ is their result after converting the $L^1$ convention to TV, and we use it as the base case. Guntuboyina, Saha and Schiebinger @guntuboyina2014sharp show that optimizing one $f$-divergence under finitely many $f$-divergence constraints reduces to a small finite-dimensional problem. Sason and Verdú @sason2016fdivergence survey such inequalities. Berend, Harremoës and Kontorovich @berend2014minimum study the reverse question of the smallest divergence outside a variation ball. Mullhaupt and Peng @mullhaupt2025neyman bound the Neyman--Pearson region by $f$-divergences and note that hockey-stick coefficients factor under products. Their bound is not the exact product curve.

For products of possibly different factors, Kontorovich @kontorovich2024tensorization bounds the TV of a product between the $ell^2$ and $ell^1$ norms of the marginal TV distances. Kontorovich @kontorovich2026homogenization compares a product with the product of averaged marginals, and Avital, Kontorovich, Vershynin and Zou @avital2026analytic characterize TV between finite products up to universal constants. These results hold for general products and lose constants. Ours is exact but only covers identical factors and a divergence budget. If the factors could differ, one could spend the whole budget on the first factor and recover the $m=1$ curve, so identical factors are essential.

Poisson limits of product experiments are classical @lecam1960approximation @barbour1992poisson. Sharp constants for Poisson and binomial approximation @roos2001sharp @ehm1991binomial and entropy versions of the law of small numbers @kontoyiannis2005entropy @harremoes2010thinning concern the distance between a sum and one approximating law. Pandey, Maleki and Kulkarni @pandey2025privacy characterize limits of trade-off functions of product experiments and treat a Bernoulli model with a Poisson limit (their Corollary 9). The occurrence of a Poisson limit is therefore known. We identify the extremal limit experiment at a fixed divergence and the $1 slash m$ correction.

Li and Prokhorov @li2024semiparametric prove that two-point laws are extremal for the expected excess of an iid sum with given first two moments. Lemma 1 implies a two-point reduction of this kind for the centered constant. We discuss the connection in Appendix A.

== Selecting draws from a pool

Sampling importance resampling @smith1992sampling and its sequential versions @gordon1993novel resample a weighted pool. Comparisons of resampling schemes @douc2005comparison @gerber2019negative study variance and convergence of estimates. Survey sampling offers many unequal-probability designs without replacement @chao1982general @deville1998splitting, and weighted reservoir sampling @efraimidis2006reservoir draws keys from the weights. Priority sampling @duffield2007priority keeps the $m$ largest ratios $w_i slash U_i$ with independent uniforms $U_i$, and VAROPT @cohen2008varopt minimizes the variance of subset-sum estimates. These designs target subset-sum estimation rather than the joint law of the selected values. Thams, Saengkyongam, Pfister and Peters @thams2023testing resample distinct points with probability proportional to the product of their weights to transfer tests under distribution shift. They need a finite second moment of the weights and a resample size $m = o(sqrt(n))$.

For a single output, Block and Polyanskiy @block2023sample determine the TV achievable by approximate rejection sampling from $n$ proposals under an $f$-divergence constraint. Their constraint is $D_f (P ∥ Q)$, the divergence of the target from the proposal, which is the reverse of ours. Shin, Pang and Jun @shin2026uniform give a parameter-free single-output sampler, Uniform Race. Hu et al. @hu2025multidraft express the optimal acceptance rate in multi-draft speculative decoding as a subset-selection problem. Jiang, Austern, Dobriban and Klusowski @jiang2026attribute select several outputs of a generative model to match attribute proportions, with a count-conditional criterion. Sample amplification @axelrod2019sample @axelrod2022statistical asks the inverse question of producing more samples than were observed, without weights. Our Theorem 4 extends the missing-region obstruction known for one output to the joint law of $m$ distinct outputs. The deletion rule of @sec-deletion uses the classical Euclidean projection onto the simplex @wang2013projection @martins2016sparsemax.

== Importance sampling and the direction of the divergence

Chatterjee and Diaconis @chatterjee2018sample show that importance sampling needs a sample size of about $exp(KL(P ∥ Q))$ to estimate expectations, with $P$ the target and $Q$ the sampling law. Agapiou, Papaspiliopoulos, Sanz-Alonso and Stuart @agapiou2017importance relate the cost to intrinsic-dimension quantities, and Owen and Zhou @owen2000safe discuss safe mixtures. These results use $KL(P ∥ Q)$ or moments of the weights. Our constraint is $KL(Q ∥ P)$, the exclusive divergence that variational methods minimize @minka2005divergence @domke2018importance @burda2016importance. The two directions can differ arbitrarily. A heavy-tailed target can give a small $KL(Q ∥ P)$ and an infinite $KL(P ∥ Q)$. Our guarantees concern bounded test functions of the batch through TV, so they do not contradict the exponential sample sizes needed for unbounded integrands.

= Setting <sec-setting>

== Notation

All logarithms are natural. For probability measures $Q,P$ on a common measurable space, $TV(Q,P) = sup_B abs(Q(B) - P(B))$ is half the $L^1$ distance between densities against any dominating measure. If $Q << P$, $KL(Q ∥ P) = EE_Q log (dif Q slash dif P)$, and $KL(Q ∥ P) = infinity$ otherwise. We write $kl(a,b) = a log(a slash b) + (1-a) log((1-a) slash (1-b))$ for Bernoulli laws and
$ chi(x) = e^x - 1 - x >= 0. $ <eq-chi>
If $Q$ and $P$ are equivalent, $W = dif P slash dif Q$ and $L = log W$, then $EE_Q e^L = 1$, so $KL(Q ∥ P) = -EE_Q L = EE_Q chi(L)$. We write $Q^(⊗ m)$ for the law of $m$ independent draws from $Q$.

In Part I the names $Q$ and $P$ are symmetric: TV is symmetric, so the largest distance under $m KL(Q ∥ P) <= c$ equals the largest distance under $m KL(P ∥ Q) <= c$ after swapping the names. The direction matters only for which law puts more mass on the rare cell. In Part II the direction matters, because the proposals come from $Q$.

== The selection problem <sec-problem>

#definition(title: "Selectors and joint risk")[
  Let $Q$ and $P$ be equivalent probability measures on a standard Borel space, $W = dif P slash dif Q$ and $D = KL(Q ∥ P) < infinity$. A pool consists of $N = m+k$ independent draws $Y_1, dots, Y_N$ from $Q$, with $k >= 1$. A _selector_ is a measurable randomized rule that sees the pool and the shifted log weights $ell_i = log W(Y_i) + C$ for an unknown common constant $C$. It may also know $m$, $k$ and $Q$. It returns $m$ distinct indices, and an independent uniform permutation orders the selected values. The values may coincide. Write $A in Omega^m$ for the output and define the _joint risk_
  $ R_A (P,Q) = TV(Law(A), P^(⊗ m)), $
  where the law of $A$ averages over the pool and the internal randomness. An _informed selector_ also knows $P$, $Q$ and $C$ but must still return members of the pool. Its smallest risk is $R_star (P,Q)$. The minimax risk over a class $cal(C)$ of pairs is $RR_(m,k)(cal(C)) = inf_A sup_((P,Q) in cal(C)) R_A (P,Q)$.
]

Four features of this definition limit what the guarantees say. The risk is unconditional. For a fixed realized pool and a diffuse target, the conditional law of the output is discrete and its conditional TV from $P^(⊗ m)$ equals one. The pool is fresh. Reusing a cached pool, adaptive proposals and a random stopping budget need separate arguments. The cap of $m+k$ evaluations is hard. Finally, a bound in terms of $D$ is useful only if we can certify an upper bound on $D$. @sec-application discusses this last point.

Lower bounds need classes that are rich enough. We call a class _binary-rich_ if it contains, for every pair of Bernoulli laws with finite divergence, a pair with the same likelihood-ratio law. With an atomless proposal, such pairs can be realized as two-cell partitions of a fixed proposal. Upper bounds hold for every pair.

= Part I: the extremal product curve <sec-part1>

== The exact curve

For $y > 0$ and a positive integer $m$ define
$ M(y) = y / (1 - e^(-y)), quad Lambda(y) = log M(y), quad
  a = (e^(Lambda slash m) - 1) / (e^y - 1), quad b = a e^(y - Lambda slash m), quad
  c = Lambda - m a y. $ <eq-params>
The map $y |-> c$ is a smooth increasing bijection of $(0, infinity)$ onto itself (Appendix B.1). For a budget $c > 0$ we therefore choose $y$ by the last equation and evaluate $a$, $b$ and $M$ at this $y$.

#theorem(title: "Sharp product Pinsker bound")[
  For every positive integer $m$ and every $c > 0$,
  $ T_m (c) := sup {TV(Q^(⊗ m), P^(⊗ m)) : m KL(Q ∥ P) <= c} = (1-a)^m - (1-b)^m = (1 - 1/M) (1-a)^m, $
  where the supremum runs over all pairs of probability measures on all measurable spaces. The supremum is attained. A pair with $m KL(Q ∥ P) <= c$ attains it if and only if $m KL(Q ∥ P) = c$, the laws are equivalent, and there is an event $S$ with $Q(S) = a$ and $P(S) = b$ such that $dif P slash dif Q$ is constant on $S$ and constant on its complement. For $m = 1$ this is the bound of Fedotov, Harremoës and Topsøe @fedotov2003refinements.
]

The extremal experiment has two cells. On the upper cell $S$ the likelihood ratio is $b slash a = e^(y - Lambda slash m) > 1$, on its complement it is $(1-b) slash (1-a) = e^(-Lambda slash m) < 1$. Let $J$ count the observations of a batch that fall in $S$. The log likelihood ratio of $P^(⊗ m)$ to $Q^(⊗ m)$ is $y J - Lambda$. Since $0 < Lambda < y$, only the event ${J = 0}$ favors $Q^(⊗ m)$, and the TV distance is $Q^(⊗ m)(J=0) - P^(⊗ m)(J=0) = (1-a)^m - (1-b)^m$. The cost $m kl(a,b)$ of this pair is $Lambda - m a y$, the last expression in @eq-params. The best test thus asks whether the batch contains even one observation from the cell that $P$ favors. In the selection problem of Part II this cell is the region that the pool can miss.

At $m = 1$, substituting $y = 2 t$ turns @eq-params into the parametric curve of @fedotov2003refinements with the variation distance halved. Our script `curves.py` confirms this identity to $4 dot 10^(-16)$ at six values of $t$.

#proposition(title: "Shape of the curve")[
  + The function $c |-> T_m (c)$ is continuous, strictly increasing and strictly concave on $[0, infinity)$, with $T_m (0) = 0$ and $T_m (c) -> 1$ as $c -> infinity$.
  + For every $c > 0$ the sequence $T_m (c)$ decreases strictly in $m$.
  + As $c arrow.b 0$, $T_m (c) slash sqrt(c) -> (1 - 1 slash (2m))^(m - 1 slash 2)$.
]

The constant in part 3 decreases from $1 slash sqrt(2)$ at $m = 1$ to $e^(-1 slash 2)$. Since Pinsker's inequality gives $T_m (c) <= sqrt(c slash 2)$ for every $m$, the ratio of the exact curve to Pinsker's bound at small budgets is $sqrt(2) (1 - 1 slash (2m))^(m - 1 slash 2)$. It equals one at $m = 1$, $0.919$ at $m = 2$ and tends to $sqrt(2 slash e) approx 0.858$. The constant also equals $sqrt(2 m Var g)$ for the extremal variance in Lemma 1 below, attained by the event that all $m$ observations fall in a cell of probability $1 - 1 slash (2m)$. The script `curves.py` checks the limit in part 3 for $m in {1, 2, 4, 16, 256}$ and for $V$. At $c = 10^(-6)$ the relative error is below $2 dot 10^(-4)$.

== A variance bound for symmetric events

The key tool controls how strongly a symmetric event of a batch can depend on a single observation.

#lemma(title: "Symmetric events")[
  Let $X_1, dots, X_m$ be independent with a common law on a measurable space, and let $E$ be an event of $(X_1, dots, X_m)$ that is invariant under permutations of the coordinates. Write $u = Pr(E)$, $b = max(u, 1-u)$ and $g(x) = Pr(E | X_1 = x)$. Then
  $ m Var g(X_1) <= m b^2 (b^(-1 slash m) - 1). $ <eq-lemma1>
  Equality holds when $E$ is the event that all $m$ observations fall in a fixed set of probability $u^(1 slash m) >= 2^(-1 slash m)$, or the complement of such an event.
]

The right side is at most $b(1-b)$, the bound we would get from projecting the indicator of $E$ onto sums of functions of one coordinate (Appendix I.3 uses that weaker bound). Lemma 1 improves it in a way that matters near $u = 1 slash 2$. Its proof labels the vertices of a large complete hypergraph with independent draws and keeps the $m$-sets whose labels satisfy $E$. The normalized degree of a vertex then estimates $g$ at its label, and $EE g^2$ becomes the average squared degree. Lebedev @lebedev2026sum, Theorem 1.1, gives the exact maximum of the sum of squared degrees of an $m$-uniform hypergraph with a given number of edges, for each fixed $m$ and all sufficiently many vertices. His theorem gives this maximum through a recursion, and the exponent $2 - 1 slash m$ is not part of his statement. We derive it in Lemma 2 (Appendix A) from the recursion: a complete subhypergraph of edge density $v$ spans a fraction $v^(1 slash m)$ of the vertices, so its normalized degree-square average is $v^(2 - 1 slash m)$, and the remaining edges contribute $O(m slash n)$. The derivation is formalized in Lean for finite alphabets (@sec-status).

== Poisson limit and the first correction

Let $Y > 0$ solve $Lambda(Y) - A Y = c$ with $A = Lambda(Y) slash (e^Y - 1)$, and put $B = A e^Y$. These are the limits of $m a$ and $m b$ as $m -> infinity$ at fixed $c$.

#theorem(title: "Poisson limit")[
  For every $c > 0$, $T_m (c)$ decreases to
  $ V(c) = e^(-A) - e^(-B), $
  the TV distance between Poisson counts with means $A$ under $Q$ and $B$ under $P$. This pair has $KL(Pois(A) ∥ Pois(B)) = c$, and no pair of Poisson laws with divergence at most $c$ has a larger distance. Uniformly for $c$ in a compact interval $I subset (0, infinity)$,
  $ T_m (c) = V(c) + (c A V'(c)) / (2m) + O_I (m^(-2)), quad V'(c) = e^(-A) / Y. $ <eq-expansion>
]

The $1 slash m$ correction in @eq-expansion is positive. Its coefficient is small at large budgets, where the upper cell becomes rare and the binomial counts are already close to Poisson. At $c = 2$, for example, $T_1 (2) = 0.86515$ and $V(2) = 0.86483$. At small budgets $V(c) tilde sqrt(c slash e)$, the same leading constant as in Proposition 1.

== Stability

For the reference budget $c$ let $y$, $Lambda$, $a$, $b$ be as in @eq-params and put $alpha = e^(-(1 - 1 slash m) Lambda)$. For a pair $(Q,P)$ with total cost $c' = m KL(Q ∥ P)$ define the scaled hockey-stick quantities
$ H_alpha = sup_B (alpha P(B) - Q(B)), quad H_star = alpha b - a, $
where $B$ ranges over events of a _single_ observation. The two-cell experiment of Theorem 1 has $H_alpha = H_star$.

#theorem(title: "Stability")[
  Let $I subset (0, infinity)$ be compact. There are constants $0 < kappa_I <= K_I < infinity$ such that for all $m >= 1$, $c in I$ and all pairs with $c' <= c$,
  $ kappa_I m y (H_star - H_alpha) <= T_m (c) - TV(Q^(⊗ m), P^(⊗ m)) <= K_I m y (H_star - H_alpha). $
  More precisely, with $lambda$ the slope of $T_m$ at $c$ and $e_0 = c' - c$ of either sign, the tangent loss $G = T_m (c) + lambda e_0 - TV(Q^(⊗ m), P^(⊗ m))$ satisfies $G asymp_I e_0 + m y (H_star - H_alpha) + min(e_0^2, abs(e_0))$.
]

A pair that nearly attains the product bound is thus nearly optimal for one weighted test of one observation. The constants are uniform in $m$ but not explicit. Theorem 3 drives the proof of Theorem 4. There we need to know that a near-maximal pair is close to a two-cell experiment, with errors that do not grow with $m$.

== How the proof of Theorem 1 works <sec-proof-idea>

At $m = 1$ a binary reduction suffices. Apply a test that attains the distance and use the chain rule for divergence. For $m >= 2$ the reduction fails because an arbitrary binary law of the whole batch need not be a product. We instead argue by contradiction at a pair that maximizes the excess of the product distance over the candidate curve. Appendix B gives the details. Compactness gives a maximizing pair (B.4). The first variations at this pair show that the laws are equivalent and constrain the likelihood ratio $W = dif Q slash dif P$ in two ways (B.5). Moving mass to a new atom bounds the ratio below. Perturbing the density with the optimal test held fixed makes the conditional test probability $g$ of one observation an affine function of $W$. Lemma 1 then bounds the variance of $W$, and an interpolation of $w log w$ converts this bound into a lower bound on the divergence that the pair must spend (B.6).

The second ingredient is a tilt. With $X = log(dif P slash dif Q)$ and $Z = e^(t X slash 2)$, we move the square root of the density of $Q$ along a short arc toward $Z$ and follow the probability of the optimal test (B.7, B.8). A two-contact inequality, $(e^(t u slash 2) - 1)^2 <= B_y chi(u)$ with equality at $u = 0$ and $u = -y$, bounds the angle of the arc by the divergence. Lemma 1 bounds the speed at which the test probability changes along the arc. This bound has two branches. It is useful only on the branch where the probability stays above one half. Hölder's inequality and a moment identity then compare the pair with the binary candidate and give $TV <= T_m (c)$.

The branch condition is the delicate point. We reduce it to a scalar inequality in $y$ and $m$ (Lemma 4 in Appendix C). Analytic estimates cover $y <= 1 slash 128$ and $y >= 16$. On the strip $1 slash 128 <= y <= 16$ we verify the inequality by an integer interval cover with 10,925 accepted boxes, covering every $m >= 2$ and the limit $m = infinity$ simultaneously. A second, independently derived certificate proves a different sufficient condition for the same branch with 5,589 tests. The product review checker in our code verifies by exact arithmetic that the branch condition cannot be dropped: there is a pair with $Pr(E) < 1 slash 2$ that violates the inequality used on the good branch.

= Part II: selection at a fixed positive budget <sec-fixed>

We now return to the selection problem of @sec-problem with a fixed positive total budget $m KL(Q ∥ P) <= c$. The spare fraction is $rho = k slash m$. In this section the target may have a part that is singular to $Q$. The selector then sees $log(dif P_0 slash dif Q)$ for the absolutely continuous part $P_0$, shifted by an unknown constant.

#theorem(title: "Exact minimax error at fixed budget")[
  Let $I subset (0, infinity)$ be compact. There is $rho_I > 0$ such that for all $m, k$ with $0 < rho = k slash m < rho_I$ and all $c in I$,
  $ inf_A sup_(m KL(Q ∥ P) <= c) R_A (P,Q) = B_(m,k)(c) := max_((r,s) in cal(C)) [(1-r)^(m+k) - (1-s)^m], $ <eq-Bmk>
  where $cal(C) = {(r,s) : 0 <= r <= s <= 1, m kl(r,s) <= c}$. The lower bound holds even for informed selectors. The following rule attains the minimax value: choose one index uniformly among those whose log weight is within $rho^(1 slash 4)$ of the largest log weight, keep it, fill the other $m-1$ places by sampling uniformly without replacement from the remaining indices, and shuffle.
]

The lower bound comes from the missing cell. Take a two-cell pair whose upper cell has probability $r$ under $Q$ and $s$ under $P$. Every output misses this cell whenever the pool misses it, which happens with probability $(1-r)^(m+k)$. The target misses it with probability $(1-s)^m$. The difference is a lower bound on the TV distance for every selector, and $B_(m,k)(c)$ is the largest such difference within the budget.

The upper bound is harder. Uniform sampling without replacement already achieves the joint law $Q^(⊗ m)$ exactly, so any rule that protects one index and fills uniformly has risk at most $TV(Q^(⊗ m), P^(⊗ m)) + O(rho)$. The work is to show that the protected index recovers exactly the right amount. Theorem 3 shows that any input on which the rule could exceed $B_(m,k)(c)$ is close to a two-cell experiment. Appendix F then compares the rule with one that knows the cells, charges variation of the likelihood ratio within each cell to the divergence (Lemma 6), and shows that a near-tie band of width $rho^(1 slash 4)$ identifies the upper cell except on an event of small cost.

Three remarks limit Theorem 4. First, $rho_I$ is existential. The proof is by compactness and does not give a numerical cutoff for given integers $m$ and $k$. Second, the proof needs a band of positive width. With zero width an arbitrarily small variation within a cell decides which index is protected, and the coupling of Appendix F.4 no longer applies. Working notes suggest that protecting only the strict maximum can fail in a three-cell model, but we have not verified a concrete example, and we leave this question open. Third, at very small budgets the band can contain every index, and the rule reduces to uniform subsampling. The small-budget regime is the subject of @sec-deletion.

Expanding the optimization in @eq-Bmk around the optimum of Theorem 1 shows how much a few spare proposals buy. Let $x_0 = -m log(1-a)$ and $s_0 = -m log(1-b)$ at the optimizer of Theorem 1. Uniformly for $c in I$,
$ B_(m,k)(c) = T_m (c) - rho x_0 e^(-x_0) + rho^2 / 2 [x_0^2 e^(-x_0) + (e^(-2 x_0)(1 - x_0)^2) / K_0] + O_I (rho^3), $ <eq-Bexp>
with a positive constant $K_0$ given in Appendix F.5. As $m -> infinity$, $x_0 -> A$ from Theorem 2, so to first order $k$ spare proposals reduce the worst-case error by $k A e^(-A) slash m$. The script `curves.py` confirms that the remainder in @eq-Bexp is of order $rho^3$ for $c in {0.3, 1}$, $m in {200, 2000}$ and $rho$ between $0.01$ and $0.04$.

#remark(title: "Jointly small budget and spare fraction")[
  When $c$ and $rho$ tend to zero together, the band of width $rho^(1 slash 4)$ eventually contains all indices. A separate written argument in our research notes shows that the grouped projection rule of @sec-deletion then attains the same value $B_(m,k)(c)$ when $c slash rho^2 -> 0$ or tends to a positive limit, and that the grouping assertion fails at the fixed fraction $rho = 5 slash 9$. That argument uses a quantitative rounding estimate (`tailRounding` in `Rounding.lean`, ranks at least 32). We do not reproduce or rely on it here.
]

= Part II: projected deletion at a vanishing budget <sec-deletion>

== The rule

#algorithm(title: "Projected deletion")[
  _Input:_ a pool $Y_1, dots, Y_(m+k)$ from $Q$ with shifted log weights $ell_1, dots, ell_(m+k)$, where $1 <= k <= m$.
  + Split the pool deterministically into $k$ disjoint groups. Group $j$ has $n_j = l_j + 1$ indices, and the group sizes $l_j$ sum to $m$ and differ by at most one.
  + In each group, find the unique $t$ with $sum_i (t - ell_i)_+ = 1$, the sum running over the group. Delete one index of the group, index $i$ with probability $p_i = (t - ell_i)_+$, independently across groups.
  + Return the $m$ surviving values in uniformly random order.
]

The common shift of the log weights moves $t$ by the same amount and leaves the probabilities unchanged, so the rule needs no normalizing constant. Sorting the group's log weights as $ell_((1)) <= dots <= ell_((n))$, $t$ equals $t_j = (1 + sum_(i <= j) ell_((i))) slash j$ for the first $j$ with $t_j <= ell_((j+1))$, where $ell_((n+1)) = infinity$. The vector $p$ is the Euclidean projection of $-ell$ onto the probability simplex @wang2013projection @martins2016sparsemax. The rule takes $O(N log(2 + m slash k))$ operations for $N = m+k$ and needs no estimate of the divergence. For example, with relative log weights $(-1 slash 2, 0, 1)$ the threshold is $t = 1 slash 4$. The rule never deletes the third candidate and deletes the other two with probabilities $3 slash 4$ and $1 slash 4$.

For one group of size $n$ define the signed scores $a_i = 1 + sum_j ell_j - n ell_i$, which sum to $n$. At $t = (1 + sum_j ell_j) slash n$ the positive parts already have mass at least one, so $n p_i <= (a_i)_+$. A simpler rule, _proportional clipping_, deletes index $i$ with probability $(a_i)_+ slash sum_j (a_j)_+$. It satisfies the same inequality and shares the finite guarantee below. Appendix I.1 explains why we prefer the projection for the comparison with the informed selector.

== A finite bound

#theorem(title: "Finite joint error")[
  Take $k = 1$ and a pool of $n = m+1 >= 2$ fresh proposals. For any deletion probabilities with $n p_i <= (a_i)_+$, in particular for projected deletion and proportional clipping,
  $ R_A (P,Q) <= ((m+1)(m+2)) / 2 D. $
  If the essential range of $log W$ has width at most $1 slash m$, then $R_A (P,Q) <= m D$. For $1 <= k <= m$ and balanced groups, $R_A (P,Q) <= D (sum_j l_j^2 + 3 m + 2 k) slash 2$.
]

The bound has no assumption on the tails of the weights. It holds for unbounded ratios and infinite weight variance as long as $D < infinity$. The proof (Appendix G.1) integrates out the deleted proposal. Under uniform deletion weighted by the scores $a_i slash n$, the signed density of the output against $Q^(⊗ m)$ is $1 + log Z + m D$ with $Z = exp(sum_(i <= m) L_i)$. Since $Z - 1 - log Z >= 0$ has mean $m D$, this signed density is within $m D$ of the target. Clipping the negative scores costs at most $(m(m+1) slash 2 + 1) D$ more, by a one-line convexity bound.

== Comparison with other designs

The next proposition compares projected deletion with classical designs. It uses a two-cell family. The proposal puts mass $p$ on a high cell with likelihood ratio $H = 1 + d$ and mass $1 - p$ on a low cell with ratio $1 - p d slash (1 - p)$.

#proposition(title: "Separation")[
  + Take $m = 256$, $k = 1$ and $epsilon_0 = 2097151 slash 9002796913262592$. Every pair with $D <= epsilon_0$ has projected-deletion risk below $7.72281 dot 10^(-6)$. On the two-cell pair with $p = 1 slash 2048$ and $d = 1 slash 1024$, which has $D <= epsilon_0$, priority sampling has risk above $1.245609 dot 10^(-5)$.
  + For fixed $m$ and $p$, VAROPT applied to the weights and distinct product-weight resampling have risk at least a positive multiple of $d$ as $d arrow.b 0$, while $D tilde p d^2 slash 2$. Their risk is therefore of order $sqrt(D)$ on this family. Projected deletion has risk at most $m D$ there.
  + Let $q$ be the VAROPT deletion law applied to the weights raised to the power $1 slash (1 - 1 slash n)$ in a group of size $n$. Then the joint laws of this power-adjusted VAROPT and of projected deletion differ by at most $6 (m+k) D$ in TV.
]

Part 1 is a statement about worst-case bounds. On the given pair the stronger range bound of Theorem 5 applies, and projected deletion is more than 208 times better than priority. Our exact computation in `selection.py` gives $4.60 dot 10^(-8)$ for projected deletion on that pair. Part 2 shows that designs built for subset-sum estimation can be poor for the joint law. Part 3 shows that a small modification of VAROPT reaches the same leading guarantee.

== Comparison with an informed selector

The informed selector knows both laws but must still pick from the pool. Its risk $R_star$ is the natural benchmark on each instance. To state the comparison we define a truncated score. Under $Q$ let $L = log W$ and
$ Y = max(L, -3 slash 16), quad r = k / m, quad EE(beta - Y)_+ = r, quad H = (Y - beta)_+, $ <eq-mark>
and for a function $h$ of one observation let $JJ(h) = 1/2 EE abs(sum_(i=1)^m (h(X_i) - EE h))$ with $X_i$ independent from $Q$. The threshold $beta$ exists and is unique. Write $t = m D$.

#theorem(title: "Informed comparison")[
  For projected deletion $A$, $1 <= k <= m$ and every pair with $D < infinity$,
  $ JJ(H) - 3 t <= R_star (P,Q) <= R_A (P,Q) <= JJ(H) + 12 t, quad R_A (P,Q) - R_star (P,Q) <= 12 t. $
]

The comparison is additive. On an easy instance the informed risk can vanish, and then Theorem 6 only gives $R_A <= 12 t$. The leading term $JJ(H)$ measures the mark that the proposals overrepresent beyond the spare budget $r$. Both selectors pay it. The upper bound expands the output density of one group to first order (Lemma 7) and controls the remainder with a maximal inequality for a martingale in the deletion threshold (Appendix H). Lebedev's theorem is not used.

#theorem(title: "The order of the regret is sharp")[
  Take $m >= 1$, $k = 1$ and $0 < tau = m epsilon <= 2^(-15)$. For every selector $A$ with the information of @sec-problem there are a target $P$ and a shift $C$, with $Q$ uniform on $[0,1]$ and $D <= epsilon$, for which $R_A (P,Q) - R_star (P,Q) >= tau slash 32$.
]

The selector does not know the normalizing constant, so it cannot tell which of two hidden cell masses generated the pool. The informed selector knows the mass and deletes accordingly. The lower bound applies to the stated information model. An algorithm that knows the normalizer, or a target formula that reveals the volume of the hidden cell, is not covered.

== The sharp transition

Let $r = k slash m$ and $s = sqrt(m epsilon)$ and define
$ F(r,s) = max_(lambda >= 0) e^(-lambda) (s sqrt(2 lambda) - r lambda). $ <eq-F>

#theorem(title: "Transition")[
  For $0 < r, s <= 1 slash 4$ and every binary-rich class $cal(C)$ with $D <= epsilon$,
  $ (1 - 2 r - s) F(r,s) <= RR_(m,k)(cal(C)) <= sup_((P,Q) in cal(C)) R_A (P,Q) <= F(r,s) + 10 s^2, $
  where $A$ is projected deletion. In particular the worst-case risk of projected deletion is $F(r,s)(1 + O(r + s))$ uniformly as $r, s -> 0$. Only the upper bound uses Lemma 1.
]

Two regimes meet in $F$. If $s^2 slash r^2 -> 0$, then $F(r,s) tilde s^2 slash (2 r) = m^2 epsilon slash (2 k)$. The lower bound then comes from a rare high cell that the pool can miss. If $s slash r -> infinity$, then $F(r,s) tilde s slash sqrt(e)$, the small-budget value of $V$ from Theorem 2. The spares are then too few to help. The lower bound uses a high cell of proposal mass $lambda slash (m+1)$ and ratio $1 + r(1 + y)$, with $lambda, y$ from the maximizer of @eq-F.

#proposition(title: "A bound without the hypergraph theorem")[
  In the range of Theorem 8, $R_A <= U(r,s) + (235 slash 24) s^2$ with $U(r,s) = (sqrt(r^2 + 2 s^2) - r) slash 2$, and $F(r,s) <= U(r,s) <= sqrt(e slash 2) F(r,s)$.
]

The proof replaces Lemma 1 by the bound $m Var g <= b(1-b)$. It loses at most the factor $sqrt(e slash 2) approx 1.17$ in the leading term and gives the same leading behavior $s^2 slash (2r)$ when $s slash r -> 0$.

#proposition(title: "Priority sampling with one spare")[
  Let $k = 1$ and consider a binary-rich class with $D <= epsilon$. Along every sequence with $0 < m^3 epsilon -> 0$, including fixed $m$ with $epsilon -> 0$, the worst-case risk of priority sampling is asymptotic to $m (m+1) epsilon$. Its ratio to the worst-case risk of projected deletion is at least $(1 - o(1)) 2 m slash (m + 2)$, which tends to two.
]

#remark(title: "Bounded likelihood ratios")[
  Under a uniform bound $W <= M$ instead of a divergence bound, the least favorable inputs and the good rules change. For one output, Shin, Pang and Jun @shin2026uniform show that keeping the largest ratio $W_i slash U_i$ attains the exact minimax error $(1 - 1 slash M)^n$ with $n$ proposals. Priority sampling generalizes this rule to $m$ outputs. In that regime it behaves differently from the divergence regime studied here, where Proposition 4 shows a factor two loss. We do not develop the bounded-ratio regime, nor the regimes of a fixed or shrinking two-sided ratio bound and of two-sided control of the log ratio. Each has its own least favorable experiment, and results for one do not transfer to another.
]

= Exact illustrations <sec-numerics>

All figures are computed without simulation. @fig-curve shows $T_m (c)$ for $m in {1, 2, 4, 16}$ and the Poisson limit $V(c)$. The curves are close in absolute terms. The right panel divides them by Pinsker's bound $min(1, sqrt(c slash 2))$. At small budgets the ratio tends to $sqrt(2)(1 - 1 slash (2m))^(m - 1 slash 2)$ by Proposition 1. The kink at $c = 2$ comes from the cap at one in Pinsker's bound. Our script also searched for pairs on three and four letters that exceed $T_m (c)$ at their own budget, with 120 random starts across seven combinations of $m$ and $c$. The largest excess was $4.1 dot 10^(-15)$, consistent with rounding.

#figure(
  image("../results/fig_extremal_curve.pdf", width: 100%, alt: "Two panels. Left: the largest total variation as a function of the total budget c for m equal to 1, 2, 4 and 16 and the Poisson limit, with the Pinsker bound dotted. Right: the same curves divided by the Pinsker bound, between 0.86 and 1."),
  caption: [The largest TV distance $T_m (c)$ between $Q^(⊗ m)$ and $P^(⊗ m)$ under $m KL(Q ∥ P) <= c$ (left) and its ratio to Pinsker's bound $min(1, sqrt(c slash 2))$ (right). The black line is the Poisson limit $V(c)$. At $m = 1$ the ratio tends to one as $c -> 0$. For larger $m$ it tends to $sqrt(2)(1 - 1 slash (2m))^(m - 1 slash 2)$, which approaches $sqrt(2 slash e) approx 0.858$.],
) <fig-curve>

@fig-m shows the dependence on $m$ at three budgets. The first-order expansion @eq-expansion is accurate from about $m = 4$ on. At $m = 4000$, the scaled gap $m(T_m (c) - V(c))$ agrees with $c A V'(c) slash 2$ to four significant digits at $c in {0.1, 0.5, 2}$.

#figure(
  image("../results/fig_batch_size.pdf", width: 100%, alt: "Three panels for budgets 0.1, 0.5 and 2. The exact curve decreases with batch size toward the Poisson limit. The first-order approximation is close from about m equal to 4."),
  caption: [$T_m (c)$ as a function of the batch size $m$ (solid, points at selected $m$), the first-order approximation $V(c) + c A V'(c) slash (2m)$ from Theorem 2 (dashed) and the Poisson limit $V(c)$ (dotted). The vertical scales differ between panels.],
) <fig-m>

@fig-selection compares selectors on the two-cell family of Proposition 2 with $p = 1 slash (2(m+1))$, $m in {16, 128}$ and one spare. With identical laws within each cell, the joint TV equals the TV between the laws of the number of high outputs, which we compute in 60-digit arithmetic. For small $d$, projected deletion and power-adjusted VAROPT have error proportional to $D$, and their curves nearly coincide. Priority sampling is also linear in $D$ but larger, and VAROPT and product-weight resampling decay only like $sqrt(D)$. The informed optimum is zero for small $d$ and becomes positive once the log-ratio range exceeds about $1 slash m$, when the pool can miss the high cell. From that point projected deletion attains the informed optimum on this family, and all designs approach it as $d$ grows. The dotted line is the bound of Theorem 5.

#figure(
  image("../results/fig_selection_exact.pdf", width: 100%, alt: "Two log-log panels for m equal to 16 and 128. Projected deletion and power-adjusted VAROPT lie lowest with slope one; priority has slope one but is higher; VAROPT and product-weight resampling have slope one half. All curves meet the informed optimum at large divergence."),
  caption: [Exact joint TV of one-spare selectors against $D = KL(Q ∥ P)$ on a two-cell family. The high cell has proposal mass $p = 1 slash (2(m+1))$ and likelihood ratio $1 + d$ with $10^(-5) <= d <= 1$. Both axes are logarithmic, and points mark integer powers of ten in $d$. The informed optimum is drawn only where it is positive. The dotted line is the bound $(m+1)(m+2) D slash 2$ of Theorem 5.],
) <fig-selection>

@fig-transition shows the transition curve $F$ of Theorem 8 and the bound $U$ of Proposition 3 after dividing by $s$. Both depend on $r$ and $s$ only through $r slash s$. The direct bound loses at most $sqrt(e slash 2)$, and the loss vanishes when $r slash s$ is large.

#figure(
  image("../results/fig_transition.pdf", width: 70%, alt: "Log-log plot of the sharp transition F and the direct bound U, divided by s, against r over s. Both are flat near 0.6 to 0.7 for small r over s and decrease like s over 2r for large r over s."),
  caption: [The sharp worst-case transition $F(r,s)$ from Theorem 8 and the bound $U(r,s)$ from Proposition 3 that does not use Lemma 1, both divided by $s = sqrt(m epsilon)$, against $r slash s$ with $r = k slash m$. Dotted lines show the scaled limits $1 slash sqrt(e)$ and $s slash (2r)$.],
) <fig-transition>

= Discussion <sec-discussion>

== What a posterior application requires <sec-application>

To use these results we need draws from a fixed proposal, reliable log weights up to a constant, a hard cap on evaluations and a reason to care about the joint law of the batch. Neither rule needs tuning. A numerical guarantee also needs a certified upper bound on $D = KL(Q ∥ P)$. A variational objective without a bound on the evidence does not provide one, and a range of observed weights does not certify a global bound.

In some settings the bound is easy to prove. Suppose $P$ tilts $Q$ by a likelihood $e^ell$, so that $D = log EE_Q exp(ell - EE_Q ell)$. If the log likelihood lies in a known interval of width $b$ on the whole support, then the second derivative of the cumulant generating function is at most $b^2 slash 4$ under every tilt, and $D <= b^2 slash 8$. For a Gaussian proposal $X tilde N(0, I)$ and $ell = a^top X - norm(B X - y)^2 slash 2$, completing the square gives with $H = B^top B$ and $g = a + B^top y$
$ D = 1/2 (tr H - log det(I + H) + g^top (I + H)^(-1) g) <= 1/4 norm(H)_F^2 + 1/2 norm(g)^2, $
using $z - log(1 + z) <= z^2 slash 2$ for $z >= 0$. Here exact conditioning is available, so the example only shows how one can prove the premise.

Theorem 5 suggests a simple budget calculation. With one spare and a certified $D <= epsilon$, the joint error is at most $(m+1)(m+2) epsilon slash 2$, which falls below $0.01$ for $m = 100$ when $epsilon <= 1.9 dot 10^(-6)$. With $k$ balanced spares the bound is roughly $m^2 epsilon slash (2k)$, matching the leading term of Theorem 8 when $k$ is small. A batch of independent draws thus needs a divergence that shrinks like $k slash m^2$. This is much smaller than what an accurate single expectation requires, because joint TV controls every event of the batch.

== Scope

All guarantees concern the unconditional law of one fresh invocation. They say nothing about the conditional law given a realized pool, about reuse of a cached pool, about correlated or adaptive proposals, or about the states of a Markov chain. The constants in Theorems 3 and 4 are existential. The lower bounds in Theorems 4, 7 and 8 use classes that contain two-cell experiments, which a structured posterior family may exclude. Theorem 7 assumes that the selector does not know the normalizing constant.

The paper combines a probability result (Part I) with a statistical application (Part II). Part I and Theorem 4 form a self-contained information-theoretic contribution. The projected-deletion results do not depend on Part I except through Lemma 1 in Theorem 8. They could appear separately in a methods journal.

== Status of the proofs <sec-status>

The research behind this paper used AI-assisted drafting and internal review. Those reviews are not peer review. We separate three kinds of evidence.

_Checked in Lean 4._ The project `pudding/overlap` (Lean 4.24.0) imports Lebedev's formal development of his Theorem 1.1 as the term `Overlap.exact_all`. For finite alphabets it proves the degree profile of Lemma 2 (`ProductEvents.degreeControl` in `DegreeLimit.lean`) and Lemma 1 (`projectionInequality` in `AppliedOverlap.lean`) with its uniform constant (`globalInequality`). It also proves Lemma 8, which gives the upper bound of Theorem 8 (`logResidualInequality`), and the two-point reduction for expected excess (`binaryTailComparison`, `sharpAbsoluteMoment`). According to the recorded replay, Lebedev's development passed 371 stages with 32,206 declarations and none skipped. The project `pudding/lean` (Lean 4.37.0) contains the modules `Foundations/Posterior/Deletion.lean` and `Projection.lean`. They prove the one-spare bound of Theorem 5 for finite supports (`LogProject.projectionBound`, `anyBatch`), the range bound, the existence of the threshold and the charge for perturbed log weights. They also prove the $m = 256$ comparison of Proposition 2 after a categorical reduction of priority sampling. We did not rebuild either development for this draft. Lean was not installed on the machine used to write it.

_Checked by exact arithmetic._ The scripts in `code/checks` use integers and rationals only. They verify the integer interval cover for Lemma 4 and an independent second cover, the example of Remark 3, and the selection probabilities of the rule in Theorem 4 on 684 finite pools. They also verify the rational inequalities behind the constants of Proposition 2, Theorems 6 to 8 and Proposition 4, and the behavior of projected deletion on finite rows with ties and clipping. The scripts in `code/python` add floating-point and 60-digit consistency checks. None of these checks proves a general statement.

_Written arguments._ The following are written proofs: Lemma 1 on general measurable spaces (Appendix A), the variational part of the proof of Theorem 1 (Appendix B), Proposition 1, Theorems 2 to 4, the continuous-space and grouped versions of Theorem 5, Theorems 6 to 8, and Propositions 3 and 4. So is the reduction of continuous priority sampling to its categorical version. These arguments have had internal review only, not external peer review.

== Open problems

The cutoff $rho_I$ in Theorem 4 and the constants in Theorem 3 should be made effective. The minimax risk for a fixed positive spare fraction, such as $rho = 1$, is open. For bounded ratios and for two-sided control of the log weights the extremal experiments differ from ours, and the analogue of Theorem 1 for those constraints is open. Finally, Lemma 1 depends on a recent preprint. An independent proof of the variance bound for symmetric events, without hypergraphs, would make Part I self-contained.

= Reproducibility

The code is in `code/` of the paper directory. `bash code/checks/run_all.sh` runs the exact checkers and writes transcripts to `results/checks/`. `code/python/curves.py` and `code/python/selection.py` compute the curves and the selector comparison, and `code/R/make_figures.R` draws the figures from the resulting CSV files. `code/README.md` describes each script.

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1")

#include "appendix_part1.typ"
#include "appendix_part2.typ"
