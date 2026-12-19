#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

#show: paper.with(
  title: "Sharp Pinsker Bounds for IID Products and Minimax Selection at Fixed Divergence",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working preprint",
  date: "December 2026",
  abstract: [
    For every batch size $m >= 1$ and total divergence budget $c > 0$, we determine the exact largest total variation distance $T_m (c)$ between $m$-fold product measures $Q^(⊗ m)$ and $P^(⊗ m)$ subject to $m KL(Q ∥ P) <= c$.
    A two-cell experiment attains $T_m (c)$, and we characterize all pairs that achieve equality.
    At $m = 1$ the formula recovers the sharp Pinsker refinement of Fedotov, Harremoës and Topsøe.
    As $m$ increases, $T_m (c)$ decreases strictly to the total variation distance $V(c)$ between two Poisson counts, with an explicit positive $O(1 slash m)$ correction.
    At small budgets $T_m (c) slash sqrt(c)$ approaches $(1 - 1 slash (2m))^(m - 1 slash 2)$; as $m -> infinity$, the ratio to Pinsker's bound $sqrt(c slash 2)$ drops to $sqrt(2 slash e) approx 0.858$.
    We also prove a uniform quantitative stability theorem showing that any pair near $T_m (c)$ is close to optimal for a single weighted test of one observation.
    For $m >= 2$ our proofs rely on a variance bound for symmetric events of iid observations, which we derive from Theorem 1.1 of Lebedev's hypergraph preprint (`arXiv:2612.24469v1`).
    As a statistical application, we find the exact minimax total variation error of selecting $m$ draws without replacement from $m+k$ weighted proposals under a fixed total divergence $m KL(Q ∥ P) <= c$ and a small spare fraction $rho = k slash m$.
    A rule that protects one proposal whose log weight lies within $rho^(1 slash 4)$ of the maximum, and fills the remaining places uniformly, attains this minimax error without knowing $c$ or the normalizing constant.
  ],
  keywords: ("Pinsker inequality", "product measures", "total variation", "Poisson limit", "quantitative stability", "minimax selection", "importance resampling"),
  bib-path: "/19-product-pinsker/manuscript/references.bib",
)

#set math.equation(supplement: none)
#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(el.numbering, ..counter(math.equation).at(el.location())))
  } else { it }
}

= Introduction <sec-intro>

Pinsker's inequality bounds the total variation distance between two probability measures in terms of their Kullback--Leibler divergence: $TV(Q, P) <= sqrt(KL(Q ∥ P) slash 2)$. Applied to $m$-fold independent products $Q^(⊗ m)$ and $P^(⊗ m)$ under a total divergence budget $m KL(Q ∥ P) <= c$, tensorization of the divergence gives $TV(Q^(⊗ m), P^(⊗ m)) <= sqrt(c slash 2)$ for every $m >= 1$. For a single observation ($m = 1$), Fedotov, Harremoës and Topsøe @fedotov2003refinements determined the exact largest total variation distance at every budget $c > 0$. For $m >= 2$, collapsing the product to the outcome of an optimal binary test destroys the iid product structure, so single-letter convexification no longer yields the sharp bound.

This extremal question arises directly in Bayesian computation. Variational inference, Laplace fits and other approximations produce a proposal $Q$ from which we can draw cheaply, while the posterior $P$ is available only through unnormalized importance weights $w prop dif P slash dif Q$ @vehtari2024pareto @yao2018evaluating. Variational methods typically minimize the exclusive divergence $KL(Q ∥ P) = EE_Q log(dif Q slash dif P)$ @minka2005divergence @dhaka2021challenges. Many downstream checks, such as rank-based calibration or posterior predictive tests, require a batch of $m$ draws that behave like independent samples from $P$, as produced by sampling importance resampling @smith1992sampling @gordon1993novel. Suppose we draw $m + k$ fresh proposals from $Q$, observe their shifted log weights, and return $m$ distinct proposals whose joint law we evaluate in total variation against $P^(⊗ m)$. If $P$ assigns much more mass to a rare cell than $Q$ does, any selector fails whenever the pool misses that cell. The worst-case size of this unavoidable error depends on how far apart $Q^(⊗ m)$ and $P^(⊗ m)$ can be under $m KL(Q ∥ P) <= c$.

== Main results

This paper solves the iid product testing problem for every $m >= 1$ and $c > 0$, proves uniform stability around the extremal pairs, and applies both results to fixed-divergence batch selection.

First, Theorem 1 gives the exact supremum $T_m (c)$ of $TV(Q^(⊗ m), P^(⊗ m))$ subject to $m KL(Q ∥ P) <= c$ over all measurable spaces. A two-cell experiment attains $T_m (c)$, and we characterize every pair that achieves equality. The optimal test asks whether the $m$-sample batch contains any observation from the cell that $P$ favors. At $m = 1$ the formula coincides with @fedotov2003refinements. Proposition 1 shows that $c |-> T_m (c)$ is continuous, strictly increasing and strictly concave, that $T_m (c)$ decreases strictly in $m$ for every $c > 0$, and that $T_m (c) slash sqrt(c) -> (1 - 1 slash (2m))^(m - 1 slash 2)$ as $c arrow.b 0$. The ratio to Pinsker's bound $sqrt(c slash 2)$ therefore drops from $1$ at $m = 1$ to $0.919$ at $m = 2$ and approaches $sqrt(2 slash e) approx 0.858$ as $m -> infinity$.

Second, Theorem 2 identifies the large-$m$ limit: $T_m (c)$ decreases to $V(c)$, the total variation distance between two Poisson counts of divergence $c$, and no Poisson pair within the budget has a larger distance. On compact budget intervals $I subset (0, infinity)$, $T_m (c) = V(c) + c A V'(c) slash (2m) + O_I (m^(-2))$, where $A > 0$ is the lower Poisson mean.

Third, Theorem 3 proves uniform quantitative stability on compact budget intervals: any pair $(Q, P)$ with $m KL(Q ∥ P) <= c$ whose product distance is close to $T_m (c)$ must be close to optimal for a single weighted hockey-stick test on one observation, with constants uniform in $m$.

Fourth, Theorem 4 applies Theorems 1 and 3 to posterior batch selection at a fixed positive budget $c in I$ and a small spare fraction $rho = k slash m$. The exact minimax joint total variation risk equals
$ B_(m,k)(c) = max {(1-r)^(m+k) - (1-s)^m : 0 <= r <= s <= 1, m kl(r,s) <= c}, $
where $kl$ is the Bernoulli divergence. A selector that keeps one proposal whose log weight lies within $rho^(1 slash 4)$ of the largest log weight, fills the other $m - 1$ places uniformly without replacement and shuffles attains $B_(m,k)(c)$ without knowing $c$ or the normalizing constant. Expanding $B_(m,k)(c)$ around $T_m (c)$ shows that $k$ spare proposals reduce the worst-case error by $k x_0 e^(-x_0) slash m + O_I (rho^2)$, where $x_0 > 0$ is the optimal empty-cell exponent and $x_0 -> A$ as $m -> infinity$.

For $m >= 2$, our proof rests on Lemma 1, a sharp variance bound for the conditional probability of a symmetric event given one coordinate. We derive Lemma 1 from Theorem 1.1 of Lebedev @lebedev2026sum on the largest sum of squared degrees in a uniform hypergraph. Because @lebedev2026sum is an unrefereed preprint (`arXiv:2612.24469v1`, 15 December 2026), every result in this paper for $m >= 2$ (Lemma 1 and Theorems 1--4) is conditional on its Theorem 1.1. The Lean 4 replay and exact rational certificates discussed in @sec-status record what has been mechanically verified.

When the total budget $c$ shrinks toward zero, the $rho^(1 slash 4)$ tie band eventually covers the whole pool and the protection rule reduces to uniform subsampling. A companion paper on posterior batch selection under reverse KL treats that vanishing-budget regime using projected log-weight deletion, with finite-sample joint error bounds and uniform regret against an informed selector.

== Outline

@sec-related reviews related work on Pinsker inequalities, product measures, Poisson limits and weighted selection. @sec-setting fixes notation and defines the selection problem. @sec-extremal states Theorems 1--3, Proposition 1 and Lemma 1, and outlines the proof of Theorem 1. @sec-fixed presents Theorem 4 and the small-$rho$ expansion of $B_(m,k)(c)$. @sec-numerics reports exact numerical curves and falsification checks. @sec-discussion discusses certifying the divergence premise, the scope of the guarantees, the status of the proofs and open problems. Appendices A--F contain the complete proofs.

= Related work <sec-related>

== Pinsker-type inequalities and product measures

For a single pair of distributions, the sharp relation between total variation and KL divergence was established by Fedotov, Harremoës and Topsøe @fedotov2003refinements. Our Theorem 1 at $m = 1$ matches their parametric curve after converting $L^1$ distance to TV, and we use their result as the base case. Guntuboyina, Saha and Schiebinger @guntuboyina2014sharp show that optimizing one $f$-divergence under finitely many $f$-divergence constraints reduces to a small finite-dimensional problem; Sason and Verdú @sason2016fdivergence survey $f$-divergence inequalities, including the hockey-stick family used in our stability bound. Berend, Harremoës and Kontorovich @berend2014minimum study the reverse question of minimizing KL divergence outside an $L^1$ ball. Mullhaupt and Peng @mullhaupt2025neyman bound the Neyman--Pearson region by $f$-divergences and note that hockey-stick quantities factor under products, without determining the exact product Pinsker curve.

For products of possibly distinct marginals, Kontorovich @kontorovich2025tensorization bounds product TV between the $ell^2$ and $ell^1$ norms of the marginal TV distances. Kontorovich @kontorovich2026homogenization compares a heterogeneous product with the product of averaged marginals, and Avital, Kontorovich, Vershynin and Zou @avital2026analytic characterize product TV up to universal constants through a single scalar equation. Those results cover general inhomogeneous products at the cost of universal constants. Our Theorems 1--3 give the exact curve and uniform stability, but require identical factors and a divergence budget; with non-identical factors one could place the entire budget on the first coordinate and recover the $m = 1$ bound.

Poisson limits of rare-event products are classical @lecam1960approximation @barbour1992poisson. Sharp constants for Poisson and binomial approximation @roos2001sharp @ehm1991binomial and entropy formulations of the law of small numbers @kontoyiannis2005entropy @harremoes2010thinning bound the distance between a sum of indicators and a single approximating law. In differential privacy, Pandey, Maleki and Kulkarni @pandey2025privacy characterize limits of trade-off functions of product experiments and obtain a Poisson limit for a Bernoulli model (their Corollary 9). The appearance of a Poisson limit is therefore known; Theorem 2 identifies the extremal Poisson experiment at fixed KL divergence and the exact $1 slash m$ correction.

For iid real sums with given first two moments, Li and Prokhorov @li2024semiparametric prove that two-point laws maximize expected excess above a threshold and compute the centered absolute-moment constant. Lemma 1 implies the same two-point reduction as a corollary (Appendix A.4), while applying to arbitrary symmetric measurable events on any measurable space.

== Selection from a weighted pool and divergence direction

Sampling importance resampling @smith1992sampling @gordon1993novel converts weighted proposals into unweighted draws. For a single output ($m = 1$), Block and Polyanskiy @block2023sample characterize the TV error of approximate rejection sampling from $n$ proposals under an $f$-divergence constraint $D_f (P ∥ Q)$ of the target from the proposal. Shin, Pang and Jun @shin2026uniform construct a parameter-free single-output sampler, Uniform Race, matching the optimal threshold. In multi-draft speculative decoding, Hu et al. @hu2025multidraft formulate the optimal acceptance rate as a subset-selection problem. Jiang, Austern, Dobriban and Klusowski @jiang2026attribute select multiple outputs from a generative model to match categorical attribute proportions under a count-conditional criterion. Theorem 4 extends the single-output missing-cell obstruction to the exact minimax joint TV risk of $m$ distinct outputs under a fixed budget on $m KL(Q ∥ P)$.

The direction of the KL divergence separates our setting from classical importance-sampling sample-size theory. Chatterjee and Diaconis @chatterjee2018sample show that estimating expectations by importance sampling requires roughly $exp(KL(P ∥ Q))$ proposals, where $P$ is the target and $Q$ is the proposal; Agapiou, Papaspiliopoulos, Sanz-Alonso and Stuart @agapiou2017importance relate the cost to intrinsic-dimension quantities. Block and Polyanskiy @block2023sample likewise constrain $D_f (P ∥ Q)$. Our budget constrains the exclusive divergence $KL(Q ∥ P)$ minimized by variational inference @minka2005divergence @dhaka2021challenges. The two directions can differ arbitrarily: a heavy-tailed target can have small $KL(Q ∥ P)$ and infinite $KL(P ∥ Q)$. Because total variation controls only bounded test functions of the batch, our bounds do not conflict with the exponential sample sizes needed for unbounded integrands.

= Setting and notation <sec-setting>

== Notation

All logarithms are natural. For probability measures $Q$ and $P$ on a common measurable space, $TV(Q,P) = sup_B abs(Q(B) - P(B))$ is half the $L^1$ distance between their densities with respect to any dominating measure. If $Q << P$, we write $KL(Q ∥ P) = EE_Q log (dif Q slash dif P)$, and $KL(Q ∥ P) = infinity$ otherwise. We write $kl(a,b) = a log(a slash b) + (1-a) log((1-a) slash (1-b))$ for Bernoulli laws and
$ chi(x) = e^x - 1 - x >= 0. $ <eq-chi>
If $Q$ and $P$ are equivalent, $W = dif P slash dif Q$ and $L = log W$, then $EE_Q e^L = 1$, so $KL(Q ∥ P) = -EE_Q L = EE_Q chi(L)$. We write $Q^(⊗ m)$ for the law of $m$ independent draws from $Q$.

In @sec-extremal the roles of $Q$ and $P$ are symmetric up to naming: since TV is symmetric, maximizing $TV(Q^(⊗ m), P^(⊗ m))$ under $m KL(Q ∥ P) <= c$ gives the same value as under $m KL(P ∥ Q) <= c$ after swapping the two laws. The direction determines only which law assigns larger mass to the rare cell. In @sec-fixed the direction is fixed because proposals are drawn from $Q$.

== The selection problem <sec-problem>

#definition(title: "Selectors and joint risk")[
  Let $Q$ and $P$ be probability measures on a standard Borel space $Omega$ with $KL(Q ∥ P) < infinity$, and let $P_0$ be the part of $P$ absolutely continuous with respect to $Q$, with density $W = dif P_0 slash dif Q$. A pool consists of $N = m+k$ independent draws $Y_1, dots, Y_N$ from $Q$, with $k >= 1$. A _selector_ is a measurable randomized rule that observes the pool and the shifted log weights $ell_i = log W(Y_i) + C$ for an unknown common constant $C$. It may also know $m$, $k$ and $Q$. It returns $m$ distinct indices, and an independent uniform permutation orders the selected values (which may coincide). Write $A in Omega^m$ for the output and define the _joint risk_
  $ R_A (P,Q) = TV(Law(A), P^(⊗ m)), $
  where the law of $A$ averages over the pool and the selector's internal randomness. An _informed selector_ also knows $P$, $Q$ and $C$ but must still return members of the pool. Its smallest risk is $R_star (P,Q)$. The minimax risk over a class $cal(C)$ of pairs is $RR_(m,k)(cal(C)) = inf_A sup_((P,Q) in cal(C)) R_A (P,Q)$.
]

Four scope restrictions are built into Definition 1. First, the risk is unconditional: given a fixed realized pool and a diffuse target, the conditional output law is discrete and sits at total variation distance one from $P^(⊗ m)$. Second, the pool is fresh, so reusing cached draws or adapting $Q$ requires separate analysis. Third, the evaluation cap of $m+k$ proposals is hard. Fourth, applying a bound in terms of $KL(Q ∥ P)$ requires certifying an upper bound on that divergence (@sec-application).

Lower bounds require classes that contain binary experiments. We call a class _binary-rich_ if, for every pair of Bernoulli laws with finite divergence, it contains a pair with the same likelihood-ratio distribution. On an atomless proposal space, such pairs arise as two-cell partitions of $Q$. All upper bounds hold without restriction.

= The extremal product curve <sec-extremal>

== The exact curve

For $y > 0$ and a positive integer $m$, define
$ M(y) = y / (1 - e^(-y)), quad Lambda(y) = log M(y), quad
  a = (e^(Lambda slash m) - 1) / (e^y - 1), quad b = a e^(y - Lambda slash m), quad
  c = Lambda - m a y. $ <eq-params>
The map $y |-> c$ is a smooth, strictly increasing bijection of $(0, infinity)$ onto itself (Appendix B.1). Given a budget $c > 0$, we choose the unique $y > 0$ solving the last equation in @eq-params and evaluate $a$, $b$ and $M$ there.

#theorem(title: "Sharp product Pinsker bound")[
  For every positive integer $m$ and every $c > 0$,
  $ T_m (c) := sup {TV(Q^(⊗ m), P^(⊗ m)) : m KL(Q ∥ P) <= c} = (1-a)^m - (1-b)^m = (1 - 1/M) (1-a)^m, $
  where the supremum runs over all pairs of probability measures on all measurable spaces. The supremum is attained. A pair with $m KL(Q ∥ P) <= c$ attains it if and only if $m KL(Q ∥ P) = c$, the laws are equivalent, and there is an event $S$ with $Q(S) = a$ and $P(S) = b$ such that $dif P slash dif Q$ is constant on $S$ and constant on its complement. For $m = 1$ this is the bound of Fedotov, Harremoës and Topsøe @fedotov2003refinements.
]

The extremal experiment has two cells. On the upper cell $S$ the likelihood ratio is $b slash a = e^(y - Lambda slash m) > 1$; on its complement it is $(1-b) slash (1-a) = e^(-Lambda slash m) < 1$. Let $J$ count how many of the $m$ observations fall in $S$. The log likelihood ratio of $P^(⊗ m)$ to $Q^(⊗ m)$ is $y J - Lambda$. Because $0 < Lambda < y$, only the event ${J = 0}$ favors $Q^(⊗ m)$, so the total variation distance equals $Q^(⊗ m)(J=0) - P^(⊗ m)(J=0) = (1-a)^m - (1-b)^m$. The divergence cost $m kl(a,b)$ is $Lambda - m a y$, matching @eq-params. The optimal test therefore asks whether the batch contains any observation from the cell favored by $P$.

At $m = 1$, substituting $y = 2 t$ turns @eq-params into the parametric curve of @fedotov2003refinements with the $L^1$ distance halved. Our script `curves.py` confirms this match to $4.4 dot 10^(-16)$ across six values of $t$.

#proposition(title: "Shape of the curve")[
  + The function $c |-> T_m (c)$ is continuous, strictly increasing and strictly concave on $[0, infinity)$, with $T_m (0) = 0$ and $T_m (c) -> 1$ as $c -> infinity$.
  + For every $c > 0$ the sequence $T_m (c)$ decreases strictly in $m$.
  + As $c arrow.b 0$, $T_m (c) slash sqrt(c) -> (1 - 1 slash (2m))^(m - 1 slash 2)$.
]

The small-budget constant in part 3 decreases from $1 slash sqrt(2)$ at $m = 1$ to $e^(-1 slash 2)$ as $m -> infinity$. Dividing by Pinsker's bound $sqrt(c slash 2)$ gives $sqrt(2) (1 - 1 slash (2m))^(m - 1 slash 2)$, which equals $1$ at $m = 1$, $0.919$ at $m = 2$, and tends to $sqrt(2 slash e) approx 0.858$. The small-budget limit $(1 - 1 slash (2m))^(m - 1 slash 2)$ equals $sqrt(2 m Var g)$ for the extremal variance in Lemma 1 below, attained when all $m$ observations must fall in a set of probability $1 - 1 slash (2m)$. In `curves.py`, the relative error against part 3 at $c = 10^(-6)$ is below $2 dot 10^(-4)$ for $m in {1, 2, 4, 16, 256}$ and for the limit $V$.

== A variance bound for symmetric events

The proof for $m >= 2$ depends on controlling how strongly a symmetric event of an iid batch can vary with a single coordinate.

#lemma(title: "Symmetric events")[
  Let $X_1, dots, X_m$ be independent with a common law on a measurable space, and let $E$ be an event of $(X_1, dots, X_m)$ that is invariant under permutations of the coordinates. Write $u = Pr(E)$, $b = max(u, 1-u)$ and $g(x) = Pr(E | X_1 = x)$. Then
  $ m Var g(X_1) <= m b^2 (b^(-1 slash m) - 1). $ <eq-lemma1>
  Equality holds when $E$ is the event that all $m$ observations fall in a fixed set of probability $u^(1 slash m) >= 2^(-1 slash m)$, or the complement of such an event.
]

The Efron--Stein / Hoeffding projection bound gives only $m Var g(X_1) <= b(1-b)$. Lemma 1 sharpens that bound, with the largest gain near $u = 1 slash 2$. To prove it, we label the vertices of a large complete $m$-uniform hypergraph with iid draws and keep the $m$-subsets whose labels satisfy $E$. The normalized degree of each vertex estimates $g$ at its label, so $EE g^2$ is bounded by the normalized sum of squared degrees. Theorem 1.1 of Lebedev @lebedev2026sum gives the exact maximum sum of squared degrees of an $m$-uniform hypergraph with a given edge count for every fixed $m$ and all $n >= n_0 (m)$, via an integer recursion. The continuous exponent $2 - 1 slash m$ is not part of Lebedev's statement; Lemma 2 in Appendix A derives the degree profile $phi_m (v) + 3 m slash n$ from his recursion, and sending $n -> infinity$ at fixed $m$ yields Lemma 1 on arbitrary measurable spaces without any threshold on $m$. Because this step imports Theorem 1.1 of @lebedev2026sum (`arXiv:2612.24469v1`), Lemma 1 and all results derived from it for $m >= 2$ (Theorems 1--4) are conditional on that theorem.

== Poisson limit and the first correction

Let $Y > 0$ solve $Lambda(Y) - A Y = c$ with $A = Lambda(Y) slash (e^Y - 1)$, and set $B = A e^Y$. These are the limits of $m a$ and $m b$ as $m -> infinity$ at fixed $c$.

#theorem(title: "Poisson limit")[
  For every $c > 0$, $T_m (c)$ decreases to
  $ V(c) = e^(-A) - e^(-B), $
  the TV distance between Poisson counts with means $A$ under $Q$ and $B$ under $P$. This pair has $KL(Pois(A) ∥ Pois(B)) = c$, and no pair of Poisson laws with divergence at most $c$ has a larger distance. Uniformly for $c$ in a compact interval $I subset (0, infinity)$,
  $ T_m (c) = V(c) + (c A V'(c)) / (2m) + O_I (m^(-2)), quad V'(c) = e^(-A) / Y. $ <eq-expansion>
]

The $1 slash m$ correction in @eq-expansion is positive. It is small at large budgets, where the upper cell is rare and the binomial counts are already close to Poisson: at $c = 2$, $T_1 (2) = 0.86515$ while $V(2) = 0.86483$. At small budgets $V(c) tilde sqrt(c slash e)$, matching the $m -> infinity$ limit of Proposition 1, part 3.

== Quantitative stability

For a reference budget $c > 0$, let $y$, $Lambda$, $a$, $b$ be given by @eq-params and set $alpha = e^(-(1 - 1 slash m) Lambda)$. For any pair $(Q,P)$ with total divergence $c' = m KL(Q ∥ P)$, define the single-observation scaled hockey-stick quantities
$ H_alpha = sup_B (alpha P(B) - Q(B)), quad H_star = alpha b - a, $
where $B$ ranges over measurable events of a _single_ observation. The two-cell maximizer of Theorem 1 satisfies $H_alpha = H_star$.

#theorem(title: "Stability")[
  Let $I subset (0, infinity)$ be compact. There are constants $0 < kappa_I <= K_I < infinity$ such that for all $m >= 1$, $c in I$ and all pairs with $c' <= c$,
  $ kappa_I m y (H_star - H_alpha) <= T_m (c) - TV(Q^(⊗ m), P^(⊗ m)) <= K_I m y (H_star - H_alpha). $
  More precisely, with $lambda$ the slope of $T_m$ at $c$ and $e_0 = c' - c$ of either sign, the tangent loss $G = T_m (c) + lambda e_0 - TV(Q^(⊗ m), P^(⊗ m))$ satisfies $G asymp_I e_0 + m y (H_star - H_alpha) + min(e_0^2, abs(e_0))$.
]

Any pair whose product distance is close to $T_m (c)$ is therefore close to optimal for one weighted test on a single observation. The constants $kappa_I$ and $K_I$ are uniform in $m$ but existential. Theorem 3 is the main input to Theorem 4, where we need near-maximal pairs to be close to two-cell experiments with errors that do not grow with $m$.

== Proof overview for Theorem 1 <sec-proof-idea>

At $m = 1$, applying the optimal binary test and the chain rule for KL divergence suffices. For $m >= 2$, an arbitrary binary law of the whole batch need not be an iid product, so we argue by contradiction at a pair that maximizes the excess $TV(Q^(⊗ m), P^(⊗ m)) - T_m (c')$. Appendix B carries out this program in full.

First, compactness yields a maximizing pair (Appendix B.4). First variations show that the laws are equivalent and constrain the inverse likelihood ratio $W = dif Q slash dif P$ in two ways (Appendix B.5): adding a new atom bounds $W$ below, while perturbing the density with the optimal test $A_0$ fixed makes the single-coordinate conditional test probability $g$ an affine function of $W$. Lemma 1 bounds $m Var_P W$, and quadratic Hermite interpolation of $w log w$ turns this variance bound into a lower bound on the divergence budget @eq-budget (Appendix B.6).

Second, with $X = log(dif P slash dif Q)$ and $Z = e^(t X slash 2)$, we move the square root of the proposal density along a unit-speed arc from $1$ to $Z slash norm(Z)_2$ and track the probability of $A_0$ (Appendices B.7--B.8). A two-contact inequality, $(e^(t u slash 2) - 1)^2 <= B_y chi(u)$ with double zeros at $u = 0$ and $u = -y$ (Lemma 3), bounds the arc length $theta$ by the divergence. Lemma 1 bounds the speed along the arc, giving a sharp differential inequality provided the event probability stays above $1 slash 2$ throughout the arc. Hölder's inequality and a second-moment comparison with the two-cell candidate then imply $TV(Q^(⊗ m), P^(⊗ m)) <= T_m (c)$, and strict convexity of the resulting tangent characterizes equality (Appendix B.9).

The delicate step is verifying that the probability stays above $1 slash 2$. Lemma 4 reduces this branch condition to a scalar inequality in $(y, 1 slash m)$ (Appendix C). Analytic estimates prove it for $y <= 1 slash 128$ and $y >= 16$. On the strip $1 slash 128 <= y <= 16$, an integer interval cover (`code/checks/crossing/check.py`) certifies all $m >= 2$ and $m = infinity$ simultaneously with 10,925 accepted leaves. An independent closed-interval certificate (`code/checks/crossing_joint/check.py`) verifies a different sufficient condition for the same branch in 5,589 tests. As Remark 2 (Appendix B.8) and the exact checker `product_review` show, the branch condition cannot be dropped: there is an explicit pair at $m = 2$ with $Pr(A_0) < 1 slash 2$ that violates the unguarded tilt inequality.

= Application: minimax selection at fixed divergence <sec-fixed>

We now apply Theorems 1 and 3 to the batch-selection problem of @sec-problem under a fixed positive total divergence budget $m KL(Q ∥ P) <= c$, with spare fraction $rho = k slash m$. As in Definition 1, $P$ may have a singular part relative to $Q$, and the selector sees the shifted log density $log(dif P_0 slash dif Q) + C$ of the absolutely continuous part $P_0$.

#theorem(title: "Exact minimax error at fixed budget")[
  Let $I subset (0, infinity)$ be compact. There is $rho_I > 0$ such that for all $m, k$ with $0 < rho = k slash m < rho_I$ and all $c in I$,
  $ inf_A sup_(m KL(Q ∥ P) <= c) R_A (P,Q) = B_(m,k)(c) := max_((r,s) in cal(C)) [(1-r)^(m+k) - (1-s)^m], $ <eq-Bmk>
  where $cal(C) = {(r,s) : 0 <= r <= s <= 1, m kl(r,s) <= c}$. The lower bound holds even for informed selectors. The following rule attains the minimax value: choose one index uniformly among those whose log weight lies within $rho^(1 slash 4)$ of the largest log weight, keep it, fill the other $m-1$ places by sampling uniformly without replacement from the remaining indices, and shuffle.
]

The lower bound comes from missing a rare cell. For a two-cell pair whose upper cell has probabilities $r$ under $Q$ and $s$ under $P$, every selector misses the cell whenever the entire pool of $m+k$ proposals misses it, an event of probability $(1-r)^(m+k)$. Under $P^(⊗ m)$ the batch misses the cell with probability $(1-s)^m$, so the difference lower-bounds the joint TV risk of every selector, informed or not.

For the upper bound, uniform subsampling without replacement produces $Q^(⊗ m)$ exactly, so protecting any single index and filling uniformly has risk at most $TV(Q^(⊗ m), P^(⊗ m)) + k slash (m+k)$ (Lemma 5 in Appendix F). Hence any input where the rule could exceed $B_(m,k)(c)$ has deficit $T_m (c) - TV(Q^(⊗ m), P^(⊗ m)) = O_I (rho)$. Theorem 3 forces such an input to lie close to a two-cell experiment. Appendix F charges variation of the log likelihood ratio within each cell to the within-cell divergence $F$ (Lemma 6) and couples the near-tie selector to an auxiliary rule that knows the cells. With band width $h = rho^(1 slash 4)$, exceptional pools have probability $O(F slash h^2)$ while the replacement coupling costs at most $2 rho$, giving a combined extra cost of $O(F sqrt(rho))$ that is absorbed by Lemma 6 once $rho$ is small.

Three limitations govern Theorem 4. First, the cutoff $rho_I$ is existential because the proof uses compactness through Theorem 3. Second, the coupling requires a positive band width: with zero width, an arbitrarily small perturbation within the low cell can decide which index is protected. Whether protecting only the strict maximum fails in a three-cell model remains open. Third, as #box[$c -> 0$], the $rho^(1 slash 4)$ band eventually covers every proposal in the pool and the rule collapses to uniform subsampling. The vanishing-budget regime calls for a different rule, simplex-projected log-weight deletion, developed in the companion paper on posterior batch selection under reverse KL.

Expanding @eq-Bmk around the optimizer $(a, b)$ of Theorem 1 quantifies the value of a small spare fraction. Let $x_0 = -m log(1-a)$. Uniformly for $c in I$,
$ B_(m,k)(c) = T_m (c) - rho x_0 e^(-x_0) + rho^2 / 2 [x_0^2 e^(-x_0) + (e^(-2 x_0)(1 - x_0)^2) / K_0] + O_I (rho^3), $ <eq-Bexp>
with $K_0 > 0$ given explicitly in Appendix F.5. As $m -> infinity$, $x_0 -> A$ from Theorem 2, so to first order $k$ spare proposals reduce the worst-case risk by $k A e^(-A) slash m$. Our script `curves.py` evaluates @eq-Bexp against direct maximization of @eq-Bmk across $c in {0.3, 1}$, $m in {200, 2000}$ and $rho in {0.01, 0.02, 0.04}$, finding the remainder divided by $rho^3$ below $0.1$.

#remark(title: "Jointly small budget and spare fraction")[
  When $c$ and $rho$ tend to zero together, the tie band of width $rho^(1 slash 4)$ no longer separates the cells. Separate working notes analyze a grouped simplex-projection deletion rule (developed in the companion paper for the vanishing-budget regime) and argue that it attains $B_(m,k)(c)$ when $c slash rho^2$ stays bounded, while failing at the fixed fraction $rho = 5 slash 9$. That argument relies on a quantitative rounding estimate (`tailRounding` in `Rounding.lean`, requiring ranks at least 32). We neither reproduce nor rely on it here.
]

= Exact illustrations <sec-numerics>

The script `code/python/curves.py` computes both figures deterministically without Monte Carlo simulation, and `code/R/make_figures.R` renders them. @fig-curve plots $T_m (c)$ for $m in {1, 2, 4, 16}$ alongside the Poisson limit $V(c)$ and Pinsker's bound $min(1, sqrt(c slash 2))$. Although the absolute curves sit close together at moderate budgets, dividing by Pinsker's bound (right panel) shows the gap between $m = 1$ and larger batches: as #box[$c -> 0$] the ratio tends to $sqrt(2)(1 - 1 slash (2m))^(m - 1 slash 2)$ by Proposition 1, approaching $sqrt(2 slash e) approx 0.858$. The kink at $c = 2$ reflects the cap at one in Pinsker's bound.

#figure(
  image("../results/fig_extremal_curve.pdf", width: 100%, alt: "Two panels. Left: the largest total variation as a function of the total budget c for m equal to 1, 2, 4 and 16 and the Poisson limit, with the Pinsker bound dotted. Right: the same curves divided by the Pinsker bound, between 0.86 and 1."),
  caption: [The largest TV distance $T_m (c)$ between $Q^(⊗ m)$ and $P^(⊗ m)$ under $m KL(Q ∥ P) <= c$ (left) and its ratio to Pinsker's bound $min(1, sqrt(c slash 2))$ (right). The black line is the Poisson limit $V(c)$. At $m = 1$ the ratio tends to one as $c -> 0$. For larger $m$ it tends to $sqrt(2)(1 - 1 slash (2m))^(m - 1 slash 2)$, which approaches $sqrt(2 slash e) approx 0.858$.],
) <fig-curve>

@fig-m tracks $T_m (c)$ across batch sizes $m$ from $1$ to $1000$ at three budgets. The first-order expansion @eq-expansion of Theorem 2 is visually accurate from about $m = 4$ onward. At $m = 4000$, the scaled gap $m(T_m (c) - V(c))$ matches $c A V'(c) slash 2$ to four significant digits at $c in {0.1, 0.5, 2}$ (relative errors $5.1 dot 10^(-5)$, $5.2 dot 10^(-5)$ and $1.6 dot 10^(-4)$).

#figure(
  image("../results/fig_batch_size.pdf", width: 100%, alt: "Three panels for budgets 0.1, 0.5 and 2. The exact curve decreases with batch size toward the Poisson limit. The first-order approximation is close from about m equal to 4."),
  caption: [$T_m (c)$ as a function of the batch size $m$ (solid, points at selected $m$), the first-order approximation $V(c) + c A V'(c) slash (2m)$ from Theorem 2 (dashed) and the Poisson limit $V(c)$ (dotted). The vertical scales differ between panels.],
) <fig-m>

As a numerical falsification check, `curves.py` also maximizes $TV(Q^(⊗ m), P^(⊗ m))$ over pairs on three- and four-letter alphabets using Nelder--Mead from 120 random starts in total across seven $(m, c)$ cells. The largest excess above $T_m (c)$ was $4.1 dot 10^(-15)$, consistent with floating-point rounding.

= Discussion <sec-discussion>

== Certifying the divergence and scope <sec-application>

Applying Theorem 1 or Theorem 4 to a posterior approximation requires a known upper bound on $D = KL(Q ∥ P)$. Standard variational objectives optimize $D$ only up to the unknown log marginal likelihood, and observed importance weights on a finite pool cannot certify a global bound on $D$. In some settings we can bound $D$ analytically. Suppose $P$ tilts $Q$ by an unnormalized likelihood $e^ell$, so that $D = log EE_Q exp(ell - EE_Q ell)$. If $ell$ lies in a known interval of width $b$ on the support of $Q$, the second derivative of the cumulant generating function is at most $b^2 slash 4$ under every tilt, giving $D <= b^2 slash 8$. For a Gaussian proposal $X tilde N(0, I)$ and quadratic log likelihood $ell = a^top X - norm(B X - y)^2 slash 2$, completing the square with $H = B^top B$ and $g = a + B^top y$ gives
$ D = 1/2 (tr H - log det(I + H) + g^top (I + H)^(-1) g) <= 1/4 norm(H)_F^2 + 1/2 norm(g)^2, $
using $z - log(1 + z) <= z^2 slash 2$ for $z >= 0$.

Four scope limits apply. In Theorem 4, the risk is unconditional over one fresh pool of $m+k$ iid proposals and says nothing about conditional error given a realized pool, reused pools, adaptive proposals or Markov chain states. The constants $kappa_I, K_I$ in Theorem 3 and the cutoff $rho_I$ in Theorem 4 are existential. The minimax lower bound in Theorem 4 requires a binary-rich class, which a tightly constrained parametric family could exclude. Finally, every result for $m >= 2$ depends on Theorem 1.1 of Lebedev @lebedev2026sum (`arXiv:2612.24469v1`).

== Status of the proofs <sec-status>

The research behind this paper used AI-assisted drafting and internal audit. Internal audit is not peer review. We distinguish three kinds of evidence.

_Checked in Lean 4._ The project `pudding/overlap` (Lean 4.24.0, commit `b3ae422`) was rebuilt locally from the pinned `arXiv:2612.24469v1` source archive (SHA-256 `5c95814c…ff966f`). The upstream replay passed all 371 stages, 788 modules, 32,206 declarations, and 1,404 endpoints with zero skips, importing Lebedev's Theorem 1.1 as `Overlap.exact_all`. On top of `Overlap.exact_all`, all 12 local modules (115 declarations including private lemmas, compiled with warnings as errors; transfer log byte-for-byte identical to `audit/verified.txt`) prove Lemma 2 (`ProductEvents.degreeControl` in `DegreeLimit.lean`), Lemma 1 for finite alphabets (`projectionInequality` in `AppliedOverlap.lean`), its uniform constant (`globalInequality`), the two-point expected-excess consequences (`binaryTailComparison`, `sharpAbsoluteMoment`), the rank-$>= 6$ two-alternative rounding inequality (`sharpRounding` in `AppliedOverlap.lean`), and the rank-$>= 32$ quantitative rounding estimate (`tailRounding` in `Rounding.lean`) mentioned in Remark 1. The project `pudding/lean` (Lean 4.37.0, commit `b3ae422`) was likewise rebuilt locally (`lake build Foundations`, `Foundations/Audit.lean`, and `-DwarningAsError=true`), verifying all 8 declarations in `Foundations/Posterior/Poisson.lean` (`Posterior.PoissonBudget`: `tangent`, `square`, `optimum`, `stability`, `scalarIdentity`, `decompose`, `finiteUpper`, `parameter`) for a finite weighted jump decomposition in the Poisson-budget limit, separate from the hypergraph transfer and rare-jump identification. Every audited declaration in both builds uses zero forbidden tokens and depends only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

_Checked by exact arithmetic._ Four standard-library Python checkers in `code/checks/` use exact integers and rationals only. They verify the integer interval cover for Lemma 4 (`crossing/`, 10,925 accepted leaves) and an independent second closed-interval cover (`crossing_joint/`, 5,589 tests); the small-case optimal event, the counterexample of Remark 2 showing the branch condition cannot be dropped, the fixed-cell cost slope of Lemma 6, and a replay of the interval cover (`product_review/`); and an exhaustive finite audit of the protection rule of Theorem 4 across 684 finite pools, 340 count laws and two adverse inputs (`protect/`). The script `code/python/curves.py` adds double-precision consistency checks and a 3- and 4-letter falsification search. None of these scripts replaces the analytic proofs.

_Written arguments._ The following are written proofs: Lemma 1 on general measurable spaces (Appendix A), the variational and tilt proofs of Theorem 1 (Appendix B), the analytic tails of Lemma 4 (Appendix C.2), Proposition 1 and Theorem 2 (Appendix D), Theorem 3 (Appendix E), and Theorem 4 with its small-$rho$ expansion (Appendix F). All have undergone line-by-line internal verification, not external peer review.

== Open problems

Five questions remain open. First, the constants $kappa_I, K_I$ in Theorem 3 and the spare-fraction cutoff $rho_I$ in Theorem 4 should be made effective. Second, it is open whether protecting only the strict maximum log weight (zero tie-band width) attains $B_(m,k)(c)$ or fails in a three-cell model. Third, the minimax selection risk at a fixed positive spare fraction such as $rho = 1$ is unknown. Fourth, under uniform likelihood-ratio bounds or two-sided control of the log ratio, the extremal experiments change, and the product analogue of Theorem 1 under those constraints is open. Fifth, Lemma 1 currently enters through Lebedev's hypergraph theorem; a direct probabilistic proof of @eq-lemma1 without hypergraphs would make the paper self-contained.

= Reproducibility <sec-repro>

The code lives in `code/`. Running `bash code/checks/run_all.sh` executes the four exact checkers (plus the cover replay) and writes transcripts to `results/checks/`. Running `uv run -q --with numpy --with scipy python code/python/curves.py` generates the CSV files and consistency log in `results/`, and `Rscript code/R/make_figures.R` renders @fig-curve and @fig-m. `code/README.md` documents each script, and `Makefile` wraps the `verify`, `analyze`, `pdf` and `html` targets.

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

#include "appendix.typ"
