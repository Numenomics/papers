#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Minimax optimality of bridge sampling under adaptive allocation",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  date: "December 2026",
  abstract: [
    Bridge sampling estimates a marginal likelihood from posterior draws and from evaluations of the unnormalized posterior at draws from a normalized reference. We ask how well any procedure can do with a fixed budget of these two operations, and how it should split the budget. In our oracle model, the reference is known and free to simulate. Each paid action either evaluates the unnormalized posterior at any point or returns a fresh posterior draw together with its location and density value. Let $I$ be the harmonic overlap of posterior and reference. With $2n$ actions of equal price, the local minimax probability that the error in the log evidence exceeds $h sqrt(2(1-I)\/(n I))$ tends to $2 Phi(-h)$. The infimum runs over all adaptive estimators that see coordinates, and balanced Bennett acceptance ratio attains the limit. This answers, in the local asymptotic sense, a question that Micaletto (2026) left open. A finite-confidence bound requires $n >= "kl"(1-delta parallel delta)\/(10 I t^2)$. With unequal prices and only a lower bound on the overlap, equal numbers of draws and probes remain minimax. If the exact overlap is known, separate centering of the two scores changes the optimal split. At overlap $1\/2$ and a price ratio of 9 to 1, the optimum buys about 12.83 probes per posterior draw and lowers the worst-case squared scale times budget from 20 to 11.01. For a stationary reversible chain with a certified absolute spectral gap $gamma$, the price of a posterior draw is multiplied by $(2-gamma)\/gamma$. Exact finite-budget computations confirm the constants.
  ],
  keywords: ("bridge sampling", "marginal likelihood", "Bayes factors", "local asymptotic minimax", "adaptive design", "Bennett acceptance ratio"),
  bib-path: "/21-bridge-minimax/manuscript/references.bib",
)

#let Var = math.op("Var")
#let Cov = math.op("Cov")
#let kl = math.op("kl")
#let KL = math.op("KL")
#let TV = math.op("TV")
#let Bern = math.op("Bern")
#let tab(body) = {
  set text(size: 9pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 3.5pt))
  body
}

= Introduction

Bayes factors compare models by the ratio of their marginal likelihoods @kass1995bayes. In a Bayesian workflow we often fit several candidate models with Markov chain Monte Carlo (MCMC) and then estimate each marginal likelihood, or evidence, from the posterior draws @gelman2020bayesian @schad2023workflow. Bridge sampling is a common choice for this step @meng1996simulating @gronau2017tutorial @gronau2020bridgesampling. It combines posterior draws with draws from a reference distribution whose normalizing constant we know, and it needs the unnormalized posterior density at both sets of points.

Both ingredients cost computation. A posterior draw costs sampler time. Evaluating the unnormalized posterior at a reference draw costs one likelihood evaluation, which may be cheap or expensive depending on the model. With a fixed budget we must decide how many of each to buy. We may also ask whether an estimator other than bridge sampling could use the budget better. It could, for example, evaluate the density at chosen points, look at the coordinates of the draws, or decide after each step what to buy next.

Micaletto @micaletto2026overlap recently gave finite-sample theory for the optimal bridge estimator. The error depends on the overlap between posterior and reference, and moments of the importance ratios cannot replace it. Micaletto also proved lower bounds for the optimal bridge estimator in particular families and wrote @micaletto2026overlap[§3.4, p. 8]: "A minimax lower bound over all estimators that use both samples remains open; Block and Shetty (2026) treat the setting with proposal samples only."

We give such a bound in an explicit oracle model. A normalized reference density $q$ is known and free to simulate and evaluate. Each paid action either evaluates the unnormalized posterior $f = Z p$ at any point or returns a fresh posterior draw with its location and the value of $f$ there. Write $I = integral 2 p q \/ (p+q)$ for the harmonic overlap. Our contributions are:

+ a local asymptotic minimax theorem at equal prices. Over all adaptive estimators that see coordinates, the smallest worst-case probability that the log-evidence error exceeds $h sqrt(2(1-I)\/(n I))$ after $2n$ actions tends to $2 Phi(-h)$. Balanced Bennett acceptance ratio (BAR) @bennett1976efficient @meng1996simulating attains it (Theorem 1). A finite-confidence bound accompanies it (Theorem 2);
+ the optimal split at unequal prices. With only a lower bound on the overlap, equal numbers of posterior draws and probes are minimax at every price ratio, and the common rule of equal spending can double the worst-case variance (Theorem 3). If the exact overlap is supplied, a separately centered score changes the optimal split (Theorem 4);
+ an extension to a stationary reversible target chain with a certified absolute spectral gap $gamma$. The price of a posterior draw is multiplied by $(2-gamma)\/gamma$, and this is sharp against adaptive estimators (Theorem 5);
+ exact finite-budget computations and simulations that check the constants, with code in `code/`.

Classical semiparametric efficiency bounds @gill1988large @kong2003theory @tan2004likelihood do not resolve this question because they treat the baseline measure as unknown, fix the sample counts in advance, and restrict attention to regular or estimating-equation estimators. In our oracle model $q$ is known, probing is adaptive, and the infimum runs over all estimators. The results are worst-case statements over a large class. The class contains posteriors with arbitrarily fine structure, and our lower bounds use such posteriors. For smooth targets, evaluations at chosen points can do better than any Monte Carlo rate, and our bounds say nothing about that case (@sec-discussion).

@sec-setting defines the oracle model and the bounded score behind BAR. @sec-equal treats equal prices and explains why coordinates and adaptivity do not help. @sec-unequal treats unequal prices, and @sec-markov dependent draws. @sec-related relates the results to semiparametric efficiency theory, to query lower bounds and to the literature on allocation in free-energy estimation. @sec-discussion discusses scope and the status of the proofs. The appendices contain the proofs.

= Setting <sec-setting>

== The oracle model

Let $(cal(X), lambda)$ be a measure space and $q$ a probability density with respect to $lambda$. The target is a nonnegative integrable function $f$ with $Z = integral f dif lambda in (0, infinity)$. Write $theta = log Z$ and $p = f \/ Z$. We call $theta$ the log evidence.

#definition(title: "Experiment")[
  Simulation from $q$, evaluation of $q$ and all other computation are free. There are two paid actions.
  - A _probe_ at a point $x in cal(X)$ chosen by the algorithm costs $c_q > 0$ and returns $f(x)$.
  - A _target call_ costs $c_p > 0$ and returns the next element $X$ of a target stream together with $f(X)$.
  In the independent case the target stream is an i.i.d. sequence from $p$. In @sec-markov it is a stationary Markov chain. The stream is independent of the algorithm's randomness, and every target call advances it by one step, including the first. An algorithm $cal(A)$ may randomize, interleave the two actions in any order based on everything it has seen, and stop at any time, provided the total price never exceeds the budget $B$ on any path. At the end it returns an estimate $hat(theta)$.
]

The algorithm sees exact coordinates. It does not see source code, gradients, sampler state or intermediate densities, and it cannot reset or fork the target stream. Probes at reference draws are what bridge sampling uses, but the algorithm may probe anywhere.

== Overlap and the bounded score

Write $m = (p+q)\/2$ and
$ J = J(f) = integral (2 p q)/(p+q) dif lambda in [0, 1], quad V_J = 1 - J, $
with $0\/0 = 0$. With equal sampling fractions, $J$ is the overlap of Micaletto @micaletto2026overlap[Definition 2], and $2(1-J)\/(n J)$ is the asymptotic variance of the optimal bridge estimator of Meng and Wong @meng1996simulating with $n$ draws from each density. For a trial value $c$ of the log evidence define the bounded score
$ v_c = (f - e^c q)/(f + e^c q) in [-1, 1], quad v = v_theta = (p - q)/(p + q). $ <score>
On the support of $m$ the density ratios are $p\/m = 1 + v$ and $q\/m = 1 - v$. Define the asymmetry
$ z = EE_m [v (1 - v^2)] \/ J. $

#lemma(title: "Moments of the score")[
  If $J > 0$, the score satisfies the following identities and $abs(z) <= V_J$.
  #align(center, tab(table(
    columns: 3,
    align: (left, center, center),
    table.hline(),
    [], [Under $p$], [Under $q$],
    table.hline(stroke: .5pt),
    [Mean of $v$], [$V_J$], [$-V_J$],
    [Variance of $v$], [$J(V_J - z)$], [$J(V_J + z)$],
    [Mean of $-partial_c v_c$ at $c = theta$], [$J(1+z)\/2$], [$J(1-z)\/2$],
    table.hline(),
  )))
]

The proof is a direct expansion using $EE_m v = 0$ and $EE_m v^2 = V_J$ (@app-upper). Since $-partial_c v_c = (1 - v_c^2)\/2$, the score is decreasing in $c$.

Given $n_p$ target observations $X_i$ and $n_q$ probes at independent reference draws $Y_k tilde q$, a weight $alpha in (0, 1)$, $beta = 1 - alpha$ and a centering constant $V$, the _centered score estimator_ is the root $hat(theta)$ in $c$ of
$ S(c) = alpha (1/n_p sum_(i=1)^(n_p) v_c (X_i) - V) + beta (1/n_q sum_(k=1)^(n_q) v_c (Y_k) + V). $ <centred>
If there is no unique finite root it returns a fixed fallback value. With $alpha = 1\/2$ the centering constant cancels. With $alpha = 1\/2$ and $n_p = n_q$, the root solves $sum_i v_c (X_i) + sum_k v_c (Y_k) = 0$. This is Bennett's acceptance ratio @bennett1976efficient with equal sample sizes, which is also the optimal bridge estimator of Meng and Wong with equal sampling fractions @meng1996simulating. We call it balanced BAR.

== Classes and risk

Fix $0 < I < 1$ and write $V = 1 - I$. The _floor class_ $cal(C)_"F" (I)$ contains all targets $f$ with $J(f) >= I$. The _exact class_ $cal(C)_"E" (I)$ contains the targets with $J(f) = I$, and in that class the value $I$ is given to the algorithm. For a radius $r$ the risk of $cal(A)$ at $f$ is
$ R(cal(A), f; r) = Pr_f (abs(hat(theta) - theta) > r). $
Our lower bounds use $cal(X) = [0, 1]$ with Lebesgue measure and $q equiv 1$, and smooth, strictly positive targets. The upper bounds hold for every $(cal(X), lambda, q)$. We do not restrict smoothness or the size of density ratios, so the classes contain targets with arbitrarily fine structure. A fixed finite domain of known size would allow exhaustive evaluation, and smooth targets would allow quadrature. Both would change the problem.

= Equal prices <sec-equal>

== Main results

#theorem(title: "Local minimax risk at equal prices")[
  Let $c_p = c_q = 1$ and $B = 2n$. Let $I = I_n in (0, 1)$ with $n I (1 - I) -> infinity$, and put $r_n = h sqrt(2 (1-I)\/(n I))$ for a fixed $h > 0$. Then
  $ lim_(n -> infinity) inf_(cal(A)) sup_(f in cal(C)) R(cal(A), f; r_n) = 2 Phi(-h) $
  for both $cal(C) = cal(C)_"F" (I)$ and $cal(C) = cal(C)_"E" (I)$. The infimum runs over all algorithms in Definition 1. Balanced BAR with $n$ target draws and $n$ probes at independent reference draws attains the limit: $limsup_n sup_(f in cal(C)_"F" (I)) R("BAR", f; r_n) <= 2 Phi(-h)$.
]

Supplying the exact overlap does not lower the limit at equal prices. The statement is a local asymptotic minimax statement in the sense of Hájek @hajek1972local: no estimator, regular or not, adaptive or not, beats the Gaussian limit of balanced BAR on the hard local family. The constant $2 Phi(-h)$ is the two-sided one. A two-point argument alone would give $Phi(-h)$.

#theorem(title: "Finite confidence")[
  Let $c_p = c_q = 1$, $0 < I <= 1\/2$, $0 < t < 1\/2$ and $0 < delta < 1\/2$. Suppose an algorithm uses at most $2n$ actions and satisfies $Pr_f (abs(hat(theta) - theta) <= t) >= 1 - delta$ for every $f in cal(C)_"E" (I)$ on $cal(X) = [0, 1]$ with $q equiv 1$. Then
  $ n >= (kl(1 - delta parallel delta))/(10 I t^2), quad kl(1 - delta parallel delta) = (1 - 2 delta) log((1 - delta)/delta). $
]

The bound has the form of the change-of-measure lower bounds for adaptive sampling @kaufmann2016complexity @garivier2019explore. The constant 10 comes from crude inequalities. On a grid of $I <= 1\/2$ and $d <= 1\/2$, the per-action divergence in the proof never exceeds $1.14 I d^2$ (`code/verify_constants.py`), so the constant could be lowered to about $2.3$. As $delta -> 0$ the bound reads $delta >= exp(-10 n I t^2 (1 + o(1)))$ for every estimator. The exponent is linear in sample size times overlap, as in Micaletto's concentration bound for the optimal bridge estimator @micaletto2026overlap[Theorem 6].

The proofs have two parts. We first show that, for a hard family of targets, an algorithm that sees coordinates is no better than one that sees only coin flips (@sec-coins). We then show that adaptive allocation of coin flips does not help when both actions carry the same information per unit price (@sec-adaptivity). The upper bound uses only the moments in Lemma 1.

== Why coordinates do not help <sec-coins>

Consider the following construction. Let $a, b in (0, 1)$. Split $[0, 1]$ into $L^2$ equal cells. Most cells carry a low baseline value of $f$. A fraction close to $b$ of the cells carries a plateau of height about 1, and a fraction of order $1\/L$ carries a plateau of height about $L$. The plateaus are smooth bumps, and we solve two linear equations for the exact fractions so that $Z = b\/a$ and $J = 2 a b\/(a + b)$ hold exactly. A target draw then lands in a middle cell with probability close to $a$ and in a high cell otherwise. A probe at a new cell finds a middle cell with probability close to $b$. Finally we permute the cells uniformly at random.

Given everything an algorithm has seen, the cells it has not visited are still uniformly permuted, because the likelihood of the history depends on the permutation only through the types of visited cells. A new probe therefore behaves like a Bernoulli($b$) coin and a new target draw like a Bernoulli($a$) coin. The exceptions are repeat visits, baseline mass and partial cells, and their total probability over $N$ calls is $O((N+1)^2\/L)$. This gives the following reduction, proved in @app-coins.

#lemma(title: "From coordinates to coins")[
  Fix a finite set $Lambda$ of pairs $(a, b) in (0,1)^2$ and a bound $N$ on the number of paid calls. In the _coin experiment_ at $(a, b)$, each probe returns an independent Bernoulli($b$) bit and each target call an independent Bernoulli($a$) bit. For each $L$ there are smooth positive targets $f_(a,b,L,sigma)$ on $[0, 1]$ with $q equiv 1$, indexed by permutations $sigma$, with $Z = b\/a$ and $J = 2 a b\/(a+b)$, such that every algorithm $cal(A)$ in the oracle model can be simulated by an algorithm $cal(A)'$ in the coin experiment with
  $ sup_((a,b) in Lambda) TV(cal(L)_(sigma tilde "unif") (hat(theta)_(cal(A))), cal(L)_"coin" (hat(theta)_(cal(A)'))) <= C_Lambda (N+1)^2 \/ L. $
]

The same holds for the chain experiment of @sec-markov, with triples $(a, b, r)$ and target bits that follow a stationary two-state chain (@app-coins). For each budget we let $L -> infinity$ before anything else. The order of limits matters. At coarse resolution the coordinates can be very informative. We checked this with an exact computation in a simpler construction on $[0, 2)$. The reference $q$ is uniform on $[0, 1)$. The target equals 1 on $b L$ of the $L$ cells of length $1\/L$ in $[0, 1)$, and $L$ on $L(Z - b)$ of the $L^2$ cells of length $L^(-2)$ in $[1, 2)$, with cells permuted within each half. Each occupied cell then carries the same target mass. We computed the smallest Bayes risk of the sign of $theta$ over all adaptive strategies with $n = 12$ equal-price calls, for the two hypotheses $(a, b) = (2\/3, 2\/5)$ and $(2\/5, 2\/3)$. Both have overlap $1\/2$ and log evidence $plus.minus log(5\/3)$ (@fig-coins). With $L = 15$ first-half cells, probing twelve distinct cells separates six occupied cells from ten with certainty, so the coordinate experiment has zero error. As $L$ grows the error rises to the adaptive coin error $0.167657$, and $L$ times the advantage of coordinates stays between $2.50$ and $2.72$. The best fixed coin design has error $0.167967$, and the balanced fixed design $0.177826$.

#figure(
  image("../results/fig_coin_vs_coordinate.pdf", width: 100%, alt: "The Bayes error with coordinates rises from 0 at L = 15 to the coin error 0.1677. L times the gap stays near 2.6."),
  caption: [Smallest Bayes probability of a wrong sign over all adaptive strategies with 12 equal-price calls that see exact coordinates and may probe anywhere, against the number of first-half cells $L$ (left). The dashed line is the smallest error over adaptive strategies in the coin experiment. The right panel shows $L$ times the difference. Exact rational arithmetic (`code/coin_vs_coordinate.py`).],
) <fig-coins>

== Why adaptivity does not help <sec-adaptivity>

In the coin experiment at equal prices we move along the exact-overlap path
$ a(x) = I (1 + e^(-x))/2, quad b(x) = I (1 + e^x)/2, $
for which $log(b\/a) = x$ and $2 a b \/(a + b) = I$ for every $x$. At $x = 0$ both actions carry the same Fisher information about $x$, namely $I\/(4V)$. The total information after $2n$ actions is therefore close to $n I \/(2 V)$ whatever the algorithm does. The log-likelihood ratio between neighboring parameter values is a martingale with bounded increments and an almost deterministic quadratic variation, so it is asymptotically normal uniformly over policies (@app-lower). A uniform prior on $M$ points spaced just over two radii apart, together with a charging argument for the minima of adjacent likelihoods, gives the lower bound $(1 - 1\/M) 2 Phi(-h - eta)$, and we let $M -> infinity$ and $eta -> 0$.

@fig-curve shows the finite-$n$ picture. The two-point Bayes risk with any allocation is computed by backward induction over all adaptive policies. Its advantage over the balanced design shrinks from $0.0019$ at $n = 32$ to $0.0002$ at $n = 256$ for $I = 1\/2$, and from $0.0105$ to $0.0035$ for $I = 0.2$, and both approach $Phi(-h)$. The 32-point bound approaches $(31\/32) 2 Phi(-h)$ and balanced BAR approaches $2 Phi(-h)$ from above.

#figure(
  image("../results/fig_minimax_curve.pdf", width: 100%, alt: "Lower bounds rise toward their limits and balanced BAR falls toward 2 Phi(-1) = 0.317 as n grows."),
  caption: [Finite-$n$ lower bounds and the risk of balanced BAR on the hard local family at radius $r_n = sqrt(2(1-I)\/(n I))$ ($h = 1$). Two-point and 32-point bounds are Bayes risks of classifying grid points spaced $2.002 r_n$ apart under a uniform prior. Open circles minimize over all adaptive allocations of the $2n$ calls. The dashed line is $2 Phi(-1)$. Dotted lines are the grid limits $Phi(-1.001)$ and $(31\/32) 2 Phi(-1.001)$. The 32-point grid fits the exact-overlap path only for $n >= 2048$. Balanced BAR is evaluated at the two grid points of the two-point family, exactly (`code/minimax_curve.py`).],
) <fig-curve>

= Unequal prices <sec-unequal>

Let the prices $c_p, c_q > 0$ be fixed and the budget $B -> infinity$. In this section the target draws are independent. We state the results with effective prices $d_p$ and $d_q$, which equal $c_p$ and $c_q$ here and change in @sec-markov. Put $s = d_p + d_q$.

== An overlap floor

#theorem(title: "Overlap floor")[
  Let $I = I_B in (0, 1)$ with $B I (1 - I) -> infinity$ and put
  $ K_"F" = (2 (1 - I) s)/I. $
  Then for every $h > 0$
  $ lim_(B -> infinity) inf_(cal(A)) sup_(f in cal(C)_"F" (I)) R(cal(A), f; h sqrt(K_"F" \/ B)) = 2 Phi(-h). $
  Balanced weights $alpha = 1\/2$ with $n_q = floor(B\/s)$ and $n_p = floor(d_p B \/(s c_p))$ attain the limit. With independent draws this means equal counts, $n_p = n_q = floor(B\/(c_p + c_q))$. For a design that spends the share $w$ of the budget on target draws, $n_p = floor(w B\/c_p)$, BAR with $alpha = 1\/2$ has the worst-case squared scale
  $ K(w) = (2 (1 - I))/I max(d_p/w, d_q/(1-w)), $
  which is minimized only at equal effective counts ($n_p = n_q$ for independent draws).
]

The worst case for a fixed share is a linear function of $z$, and the adversary pushes $z$ to $plus.minus V$. Equal counts are the only allocation for which the variance does not depend on $z$. At $I = 1\/2$ and prices $9:1$, equal counts give $K_"F" = 20$ and equal spending gives $K(1\/2) = 36$. As the price ratio grows, equal spending loses a factor approaching 2. The lower bound uses a different path from the one in @sec-equal: it moves the overlap slightly above the floor and balances the information per unit price of the two actions (@app-lower).

Bennett's equal-time rule therefore fails in the minimax sense. Hahn and Then @hahn2009characteristic attribute to Bennett @bennett1976efficient the recommendation to spend equal computer time on both directions, and show that for a fixed pair of distributions its asymptotic mean squared error is within a factor 2 of the instance-optimal allocation. Under an overlap floor, the worst case of equal spending is up to twice the minimax value. We have read Hahn and Then but not Bennett's original paper, so we attribute this account of Bennett's recommendation to them.

== Exact overlap

If the exact overlap $J = I$ is known, the two endpoint scores can be centered separately at $plus.minus V$, and the adversary loses the freedom that made equal counts necessary. Define the information per unit price of a target draw and a probe,
$ P(z) = (I (1 + z)^2)/(4 d_p (V - z)), quad Q(z) = (I (1 - z)^2)/(4 d_q (V + z)), quad -V < z < V. $
$P$ increases and $Q$ decreases, so they cross at a unique point $z^*$.

#theorem(title: "Exact overlap")[
  Let $I = I_B$ with $B I (1 - I) -> infinity$ and $K_"E" = 1\/P(z^*)$. Then for every $h > 0$
  $ lim_(B -> infinity) inf_(cal(A)) sup_(f in cal(C)_"E" (I)) R(cal(A), f; h sqrt(K_"E" \/ B)) = 2 Phi(-h). $
  The centered score estimator (@centred) with centering constant $V = 1 - I$ attains it with target share
  $ w = (-Q'(z^*))/(P'(z^*) - Q'(z^*)), $
  counts $n_p = floor(w B\/c_p)$, $n_q = floor((B - c_p n_p)\/c_q)$, and weights
  $ alpha : beta = (w (1 + z^*))/(d_p (V - z^*)) : ((1 - w)(1 - z^*))/(d_q (V + z^*)). $
  We have $K_"E" <= K_"F"$, with equality if and only if $d_p = d_q$.
]

The proof of attainment rests on an envelope argument (@app-upper). For weights $alpha, beta$ and share $w$, the inverse of budget times asymptotic variance is $D(z)^2 \/ N(z)$, where
$ D(z) = I/2 [alpha (1 + z) + beta (1 - z)], quad N(z) = I [(alpha^2 d_p (V - z))/w + (beta^2 d_q (V + z))/(1 - w)]. $
By the Cauchy–Schwarz inequality $D^2 \/ N <= w P + (1 - w) Q$, with equality at $z^*$ for the stated weights. The left side is convex in $z$ and the right side is stationary at $z^*$ for the stated $w$, so the minimum over $z$ of $D^2\/N$ equals $P(z^*)$. Conversely, the hard local family sits at $z^*$, where both actions carry information $P(z^*) = Q(z^*)$ per unit price.

#proposition(title: "Prescribed share")[
  If the algorithm must spend the share $w in (0, 1)$ of the budget on target draws, the statements of Theorem 4 hold with $K_w = 1 \/ min_z [w P(z) + (1-w) Q(z)]$, and the weights evaluated at the minimizer $z_w$. At $w = d_p\/s$ the minimizer is $z_w = 0$ and $K_w = K_"F"$.
]

At $I = 1\/2$ and prices $9:1$ we obtain $z^* = 0.257961$, $w = 0.412345$, $alpha = 0.292737$ and $K_"E" = 11.01244$. The design buys $(1 - w) c_p \/(w c_q) = 12.83$ probes per target draw. Calibrated equal spending has $K_(1\/2) = 11.15248$. Most of the gain over $K_"F" = 20$ therefore comes from knowing the overlap, and a smaller part from optimizing the split. @fig-cost shows the constants across price ratios.

The supplied overlap is real external information. If an estimate from the same run replaces it, the centering is biased. In the exact computation below, centering at $0.55$ when the true overlap is $0.5$ raised the tail probability at $B = 4000$ from $0.051$ to $0.435$. Between the two classes lies the case of an overlap known to an interval. If the interval has width $o(sqrt(I V\/B))$, the exact design keeps its guarantee. If the width is of larger order than $sqrt(I V \/B)$, the floor design is minimax. We give the argument in @app-lower. The sharp risk for an interval of width proportional to $sqrt(I V\/B)$ is open.

#figure(
  image("../results/fig_cost_dichotomy.pdf", width: 100%, alt: "Equal spending inflates the worst case up to a factor 2 relative to equal counts; with exact overlap the optimal design buys many more probes when draws are expensive."),
  caption: [Worst-case squared scale relative to equal counts (top) and probes bought per target draw (bottom), against the price ratio $c_p\/c_q$, for three overlap values. Equal counts and equal spending refer to balanced BAR under an overlap floor. The exact-overlap designs use the centered score of Theorem 4 and Proposition 1. The dotted vertical line marks the ratio $9$ used in the text (`code/unequal_cost.py`).],
) <fig-cost>

== Exact finite-budget check

To check these constants without Monte Carlo error we use the two-cell instances of @sec-coins, where the score takes three values and the estimator has the closed form
$ e^(hat(theta)) = (2 beta y + (alpha - beta) I)/(2 alpha x - (alpha - beta) I), $
with $x$ and $y$ the hit frequencies of target draws and probes. A missing root counts as an error. @fig-tails shows exact tail probabilities at $B = 4000$, $I = 1\/2$, prices $9:1$ and the tolerance $1.96 sqrt(K\/B)$ of each experiment, at the hard center of each class. The nominal value is $2 Phi(-1.96) = 0.050$. Under the floor, equal counts give $0.051$ and equal spending $0.128$. Under exact overlap, the optimal design gives $0.051$, calibrated equal spending $0.052$ and balanced BAR with equal counts $0.147$. These are tail probabilities at single hard centers, not maxima over the class.

#figure(
  image("../results/fig_tail_probabilities.pdf", width: 100%, alt: "Dot plot of exact tail probabilities. Minimax designs are close to 0.05; equal spending under the floor is 0.128; a wrong overlap or ignoring dependence gives about 0.44 to 0.49."),
  caption: [Exact probability that the log-evidence error exceeds $1.96 sqrt(K\/B)$ at $B = 4000$, overlap $1\/2$ and effective prices $9:1$, at the hard center $z = -0.4$ of the floor class (top) and $z = z^*$ of the exact class (bottom). Independent draws use prices $9:1$. The chain uses prices $1:1$ and gap $0.2$, so $(2 - gamma)\/gamma = 9$. The dashed line is the nominal $0.05$. The bottom row of the top panel uses the independent-sampling tolerance for the chain (`code/unequal_cost.py`).],
) <fig-tails>

The two-cell instances have a score with three values. To check the variance formula when the score takes a continuum of values, we simulated the estimators with $q = N(0, 1)$ and Gaussian posteriors, at $B = 4000$, prices $9:1$ and 4000 replications (@tab-gauss). The exact-overlap design received the overlap computed by quadrature. Budget times mean squared error agrees with the prediction $N(z)\/D(z)^2$ to within 5%, and within 2.5 Monte Carlo standard errors. The table also shows that a minimax design need not be best for a given instance. At $z = 0.192$ equal spending beats equal counts.

#figure(
  tab(table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    table.hline(),
    table.header([Posterior], [$J$], [$z$], [Equal counts], [Equal spending], [Exact overlap], [Prediction]),
    table.hline(stroke: .5pt),
    [$N(0, 0.35^2)$], [0.709], [0.192], [8.58 (0.19)], [3.78 (0.09)], [4.06 (0.09)], [8.20, 3.86, 3.97],
    [$N(1, 1)$], [0.796], [0.000], [5.16 (0.11)], [5.29 (0.12)], [2.25 (0.05)], [5.13, 5.13, 2.30],
    [$N(0, 3^2)$], [0.691], [$-0.206$], [9.36 (0.21)], [13.88 (0.31)], [4.30 (0.10)], [8.94, 13.72, 4.25],
    [$N(1.5, 0.6^2)$], [0.480], [0.234], [21.96 (0.50)], [14.45 (0.32)], [12.48 (0.28)], [21.70, 13.92, 12.07],
    table.hline(),
  )),
  caption: [Budget times mean squared error of the log-evidence estimate (Monte Carlo standard error) for three designs, with reference $N(0,1)$, $B = 4000$, prices $9:1$ and 4000 replications. The last column gives $N(z)\/D(z)^2$ for the three designs in order. The design-level worst cases are $K_"F"$ and $K(1\/2)$ under the floor $J$, and $K_"E"$ (`code/unequal_cost.py`).],
) <tab-gauss>

= Dependent target draws <sec-markov>

In practice the posterior draws come from MCMC. Suppose the target stream is a single stationary Markov chain with invariant law $p$, reversible, with absolute spectral gap at least $gamma in (0, 1]$: the transition operator has norm at most $1 - gamma$ on the mean-zero functions in $L^2(p)$. The algorithm knows $gamma$ but not the kernel, cannot choose or reset the state, and pays for every transition, including the first draw from stationarity. Put
$ kappa = (2 - gamma)/gamma, quad d_p = kappa c_p, quad d_q = c_q. $

#theorem(title: "Stationary reversible chains")[
  In this experiment, Theorems 3 and 4 and Proposition 1 hold with effective prices $d_p = kappa c_p$ and $d_q = c_q$, in the classes of all such chains whose invariant law satisfies the overlap condition. The attaining designs buy $n_p = floor(w B\/c_p)$ actual transitions, where $w$ is the target share computed with effective prices. In particular, under an overlap floor the minimax design buys $kappa$ target transitions per probe.
]

The factor $kappa$ is the largest integrated autocorrelation time that a function can have under a reversible chain with absolute spectral gap $gamma$. This follows from the spectral theorem @kipnis1986central @rudolf2012explicit. Micaletto records the factor as $c_+$ in his equation (5) @micaletto2026overlap. In the proof of his Theorem 18, a two-state chain attains it for the target-side score of the optimal bridge estimator with balanced fixed samples. The upper bound in Theorem 5 therefore follows from known variance bounds. What is new is the matching lower bound over all adaptive estimators, and the observation that the factor falls on the target price alone. In the hard chain the transition law moves with the evidence. A two-state chain with a fixed gap would reveal too much through its transition counts. We keep the product of the switching odds fixed instead, which makes the information per transition exactly $r\/(2 - r)$ times the information of an independent draw, for a chain with eigenvalue $1 - r$. A strategy may try to buy target calls while the chain sits in an informative state, but the purchased states always form a prefix of one hidden stream, and a maximal inequality over prefixes controls their information (@app-markov).

The assumptions are strong. A trace diagnostic cannot certify stationarity or a spectral gap. The `bridgesampling` package replaces the posterior sample size in the bridge weights by an estimated effective sample size @gronau2020bridgesampling, which is the practical counterpart of $d_p = kappa c_p$. The theorem needs a certified bound instead. In the exact computation, using the independent-sampling tolerance for a chain with gap $0.2$ gave a tail probability of $0.494$ instead of $0.05$ (@fig-tails). Paid warm-up of unknown length, free restarts, access to the kernel and a vanishing gap all change the experiment.

= Relation to earlier work <sec-related>

== Bridge sampling and allocation

Bennett @bennett1976efficient introduced the acceptance ratio estimator and its optimal weighting. Meng and Wong @meng1996simulating derived the bridge function that minimizes the first-order relative mean squared error and the iteration that computes the optimal estimator. Our upper bounds are their estimator, with a modified centering under exact overlap. Shirts et al. showed that BAR is the maximum-likelihood estimator for work data @shirts2003equilibrium, and noise-contrastive estimation with one free parameter gives the same estimator @gutmann2012noise. Hahn and Then @hahn2009characteristic showed that the asymptotic mean squared error of BAR is convex in the ratio of sample sizes, derived the cost-optimal ratio for a given pair of distributions and proposed re-estimating it during sampling. Their optimum depends on the instance. Ours is a worst case over an overlap class, and the lower bound covers every estimator. Self-adjusted mixture sampling @tan2017optimally and Times Square sampling @predescu2024times adapt the allocation across states during sampling. Predescu et al. show lower variance than MBAR per retained update for an estimator that samples from an evidence-dependent joint law. Our oracle charges every draw, so their comparison and our bounds use different accounting, and we make no claim about their method.

Warp transformations raise the overlap before bridging @meng2002warp @wang2022warp, and ratio importance sampling uses a third density @chen1997monte. These methods change the instance or the oracle. Our bounds price a given overlap. Wong et al. @wong2020properties showed that fitting the reference on the same posterior draws biases the estimate, so a fitted reference is known and free in our sense only after sample splitting. Micaletto and Vehtari @micaletto2025bridge give diagnostics for the Monte Carlo error of bridge sampling.

== Semiparametric efficiency

Monte Carlo integration with several unnormalized densities is a biased-sampling model @vardi1985empirical. Gill, Vardi and Wellner @gill1988large[Theorem 3.1 and Remark 3.1, p. 1089] proved a convolution theorem for regular estimators in this model, with fixed weight functions and fixed sampling fractions. Kong et al. @kong2003theory treated the baseline measure as unknown and obtained the bridge and multistate estimators as maximum-likelihood estimators, with their asymptotic covariance. If the baseline measure were known, the integral could be computed directly, and their statistical formulation deliberately ignores that information. Tan @tan2004likelihood showed that, with independent draws, the likelihood estimator has the smallest asymptotic variance among estimating-equation estimators. For dependent simulation output, Greenwood, McKeague and Wefelmeyer @greenwood1998information proved information bounds for Gibbs samplers, again for regular estimators under fixed designs.

Our setting differs in three ways. First, the information: these theories use only density ratios at the draws and treat the base measure as unknown, while our algorithm knows $q$ and sees coordinates. Second, the design: they fix the sample sizes in advance, while our algorithm chooses each action from the past and may probe anywhere. Third, the estimators: they compare regular or estimating-equation estimators, while our lower bound covers all estimators. Theorem 1 says that the extra information and freedom do not help in the worst case, and the reason is the lack of smoothness in the class: the hard targets hide their structure at a scale that no finite budget resolves. Conversely, the efficiency theories cover many states and general functionals, which we do not.

Our proof uses the classical route through local asymptotic normality @hajek1972local @lecam1986asymptotic @vandervaart1998asymptotic, the multiple-hypothesis reduction @tsybakov2009introduction and a martingale central limit theorem for adaptively chosen experiments. Hirano and Porter @hirano2023asymptotic give asymptotic representation theorems for batched adaptive experiments. In our problem the two actions carry the same information per unit price at the hard center, so the adaptive structure collapses and a direct argument suffices. This is an equalization in the spirit of Chernoff's sequential design @chernoff1959sequential.

== Query lower bounds

Beretta and Tětek @beretta2024better proved upper and lower bounds that match up to constants for estimating the total weight of a finite population, with proportional samples and with a hybrid of uniform and proportional samples. In their lower-bound proofs, samples that agree up to a relabeling of elements are indistinguishable. Our permuted cells are a continuum version of this device, with an exact overlap constraint and a sharp constant. Block and Shetty @block2026partition characterized the sample complexity of estimating a partition function to multiplicative accuracy from independent proposal samples with the density ratio evaluated at those samples. Their setting has one source, no adaptivity and no target draws, and it seeks rates. Computer scientists call an oracle that combines draws and density evaluations a dual access model @canonne2014testing. For importance sampling alone, about $exp(KL)$ samples are necessary and sufficient @chatterjee2018sample. For smooth, strongly log-concave targets with gradient queries, Ge et al. @ge2020estimating proved query lower bounds. Our class has no smoothness constraint. Allahyar @allahyar2026local reports, in a preprint that has not been peer reviewed, a local asymptotic minimax bound for log-evidence estimators that use the likelihood sequence of an ideal nested sampling run. That oracle differs from ours.

== Several models

#remark(title: "Multistate overlap identity")[
  Consider $k$ states sampled in fixed proportions $w$, with $D = "diag"(w)$, and suppose a draw reveals only which of $m$ cells it falls in, where state $i$ puts probability $P_(i t)$ on cell $t$, with positive mixture weights $P^top w > 0$. Put $M = "diag"(P^top w)$, $F = M - P^top D P$ and the overlap Laplacian $H = D - D P M^(-1) P^top D$. If $H$ has rank $k - 1$, then every zero-sum contrast $c$ satisfies
  $ (P^top c)^top F^+ (P^top c) = c^top H^+ c - c^top D^(-1) c. $
  The right side has the form of the asymptotic covariance of the multistate likelihood estimator of Kong et al. @kong2003theory and Tan @tan2004likelihood for a contrast of log normalizing constants, times the total number of draws. For $k = 2$ and $w = (1\/2, 1\/2)$ both sides equal $4(1 - J)\/J$, which is $2n$ times the bridge variance $2(1 - J)\/(n J)$. The identity is a population form of their covariance formulas and of the matrix identities in Appendix D of Shirts and Chodera @shirts2008statistically. We claim nothing new for it. We checked it on 480 random designs, with relative error below $10^(-12)$.
]

The overlap Laplacian is the natural object for allocation across many models, as in Bayes-factor graphs @scholz06bayesfactorgraph and MBAR bridges along a temperature path @scholz13mbar @li2023understanding. Micaletto proposes its spectral gap as the multistate analogue of $I$ @micaletto2026overlap. An adaptive, all-estimator lower bound for several models is open. A plausible route hides cell volumes under common log tilts and reduces to a categorical information bound, but we have not proved it.

= Discussion <sec-discussion>

== What the results recommend

When the only overlap information is a lower bound, buy equal numbers of posterior draws and density evaluations, or $kappa$ chain transitions per evaluation for a chain with certified gap $gamma$, and use balanced BAR. This holds whatever the prices. Equal spending can cost up to a factor 2 in worst-case variance. When a trustworthy exact overlap is available from outside the run, the separately centered design of Theorem 4 can do much better when posterior draws are expensive. These are worst-case recommendations. For a known instance a different split may be better (@tab-gauss), as Hahn and Then showed for BAR @hahn2009characteristic.

== Limitations

The oracle is idealized. The reference must be known exactly and cost nothing to simulate and evaluate, and the only paid operations are evaluations of $f$ and target draws. Methods that use intermediate densities, such as annealed importance sampling, nested sampling, sequential Monte Carlo or power posteriors @neal2001annealed @skilling2006nested @delmoral2006sequential @friel2008marginal, lie outside the oracle, and so do gradient-based methods. The classes contain targets with arbitrarily fine structure, and the lower bounds need it. With a smoothness constraint, probes at chosen points could beat the Monte Carlo rate, so our results do not describe smooth posteriors. The results are asymptotic apart from Theorem 2, and they concern tail probabilities at a fixed multiple of the scale. They make no claim about the mean squared error, which a rare missing root can make infinite. Finally, the overlap is rarely known in practice. The floor class asks only for a lower bound, but even that is an assumption about the posterior.

Open problems include the sharp risk when the overlap is known to an interval of width proportional to $sqrt(I V\/B)$, classes with bounded smoothness, an adaptive lower bound for several models, and the finite-sample optimality of anytime-valid decisions based on Bennett's bounded score.

== Status of the proofs <sec-status>

The proofs in the appendices have been checked line by line and against the numerical scripts, but they have not undergone external peer review. We list what we verified and where an error would most likely sit.

- Lemma 1, the envelope argument behind Theorem 4 and Proposition 1, the information identity for the two-state chain (Lemma 6) and the prefix maximal inequality (Lemma 7) are short calculations that we checked line by line and numerically (`code/verify_constants.py`).
- The reduction from coordinates to coins (Lemma 2) is checked at the level of the argument in @app-coins. We did not track the constants in $O((N+1)^2\/L)$ for the smooth construction, and the exact computation in @fig-coins covers only the simpler two-half construction with 12 calls.
- The martingale central limit step (Lemma 4) follows the standard conditional characteristic function argument. We state the uniformity over policies and check that every error term depends only on the largest log-odds increment and the total information, but we do not write out every $epsilon$.
- The uniformity when $I_B -> 0$ or $I_B -> 1$ rests on the bounds $a, b asymp I$ and $1 - a, 1 - b asymp V$ along the local paths, and on the fact that $z^*\/V$, $z_w\/V$ and $w$ stay in compact subsets of $(-1, 1)$ and $(0, 1)$. We proved these bounds, but this is the part of the argument with the most bookkeeping.
- For Theorem 5, the central limit theorem for the upper bound uses a blocking argument with a fourth-moment bound that we derive from the spectral gap (Lemma 8). The lower bound combines the chain version of Lemma 2, the information identity and the prefix inequality. We consider this the least tested part of the paper. The exact tail computations for the chain (@fig-tails) agree with the theory at single centers but do not test the minimax statement.
- The statement about intervals of supplied overlap in @sec-unequal is a sketch. It covers only the two extreme regimes.

The numerical checks confirm constants, closed forms and finite instances. They cannot confirm a minimax limit.

== Code

All computations use Python with NumPy and SciPy, and the figures use R with ggplot2. The scripts in `code/` regenerate every number in the paper. `code/README.md` lists them with their run times.

#v(1em)

#set heading(numbering: "A.1", supplement: "Appendix")
#counter(heading).update(0)

= Score estimators and upper bounds <app-upper>

#emph[Proof of Lemma 1.] On the support of $m$ we have $p = m(1 + v)$ and $q = m(1 - v)$. Hence $EE_m v = integral (p - q)\/2 = 0$ and
$ EE_m v^2 = integral ((p - q)^2)/(2(p + q)) = integral ((p + q)^2 - 4 p q)/(2 (p + q)) = 1 - J. $
Then $EE_p v = EE_m [(1 + v) v] = V_J$ and $EE_q v = -V_J$. Further $EE_p v^2 = V_J + EE_m v^3$ and $EE_m v^3 = EE_m v - J z = -J z$, so $Var_p v = V_J - J z - V_J^2 = J(V_J - z)$. The case of $q$ is symmetric. For the derivative, $-partial_c v_c = 2 e^c q f\/(f + e^c q)^2 = (1 - v_c^2)\/2$. At $c = theta$, $1 - v^2 = 4 p q\/(p+q)^2$ and $EE_m (1 - v^2) = J$, so $EE_p (1 - v^2)\/2 = (J + EE_m [v(1 - v^2)])\/2 = J(1+z)\/2$, and $EE_q$ gives $J(1 - z)\/2$. Nonnegative variances give $abs(z) <= V_J$. #h(1fr) $square$

#lemma(title: "Uniform asymptotic normality of the score root")[
  For each $B$ let an instance $f_B$, counts $n_p, n_q$, a weight $alpha_B$ and a centering constant be given, and let $r_B -> 0$. Assume (i) $EE S(theta) = 0$; (ii) $alpha_B$ stays in a compact subset of $(0, 1)$; (iii) $J min(n_p, n_q) -> infinity$; and (iv) with $D$ the mean of $-S'(theta)$ and $sigma^2$ an upper bound on $Var S(theta)$, we have $h sigma\/D <= (1 + o(1)) r_B$, and along every subsequence where $sigma\/(D r_B)$ does not tend to $0$ we have $sigma min(n_p, n_q) -> infinity$. The target draws are i.i.d. from $p$, or a stationary reversible chain with absolute spectral gap at least a fixed $gamma > 0$, and the probes are at independent reference draws. Then $limsup_B Pr(abs(hat(theta) - theta) > r_B) <= 2 Phi(-h)$.
]

#proof[
  _Root and monotonicity._ Each $v_c$ is nonincreasing in $c$, and strictly decreasing at points where $f > 0$ and $q > 0$. As $c -> -infinity$, $v_c -> 1$ where $f > 0$ and $v_c -> -1$ where $f = 0 < q$. Target draws have $f > 0$ almost surely, so $S(-infinity) = alpha I' + beta (2 hat(Q) - I')$, where $I' = 1 - V$ is the centering overlap and $hat(Q)$ is the fraction of probes with $f > 0$. By Lemma 1, condition (i) gives $(alpha - beta)(V_J - V) = 0$, so either $alpha = beta = 1\/2$ (where $I'$ cancels and $S(-infinity) = hat(Q)$) or $I' = J$. Since $2 p q\/(p + q) <= 2 q$ on $\{f > 0\}$, we have $Q = q(f > 0) >= J\/2$. In either case $EE S(-infinity) >= 2 min(alpha, beta) Q$ (and equals $Q$ when $alpha = 1\/2$), while its standard deviation is at most $2 sqrt(Q \/ n_q)$. By (ii), (iii) and Chebyshev's inequality, $S(-infinity) > 0$ with probability tending to one. Symmetrically, $S(+infinity) = alpha(I' - 2 hat(P)) - beta I'$ with $hat(P)$ the fraction of target draws where $q > 0$ and $P = p(q > 0) >= J\/2$, so $EE S(+infinity) <= -2 min(alpha, beta) P$ and $S(+infinity) < 0$ with probability tending to one; for the chain we use the variance bound below for the indicator. On the event $S(-infinity) > 0 > S(+infinity)$, at least one observation must have both $f > 0$ and $q > 0$ (otherwise $S$ would be constant), so $S$ is strictly decreasing and has a unique finite root. On this event, $hat(theta) > theta + r$ implies $S(theta + r) > 0$ and $hat(theta) < theta - r$ implies $S(theta - r) < 0$.

  _Linearization._ Let $hat(D)(c) = -S'(c)$. Writing $u = e^c q\/f$, the summand $(1 - v_c^2)\/2 = 2u\/(1+u)^2$ changes by a factor in $[e^(-abs(t)), e^(abs(t))]$ when $c$ moves by $t$. Hence $S(theta + r) <= S(theta) - r e^(-r) hat(D)(theta)$ and $S(theta - r) >= S(theta) + r e^(-r) hat(D)(theta)$.

  _The derivative concentrates._ By Lemma 1, $EE hat(D)(theta) = D = (J\/2)[alpha(1 + z) + beta(1 - z)] >= J min(alpha, beta)$. The summands of $hat(D)$ lie in $[0, 1\/2]$, so $Var_p ((1 - v^2)\/2) <= EE_p (1 - v^2)\/4 = J(1+z)\/4$ and similarly under $q$. With the variance factor $kappa = (2-gamma)\/gamma$ for the chain (see below) we get $Var hat(D)(theta) \/ D^2 <= C kappa \/(J min(n_p, n_q)) -> 0$ by (ii) and (iii).

  _Variance under the chain._ For a centered $g in L^2(p)$ and a stationary chain whose operator $P$ has norm at most $1 - gamma$ on mean-zero functions, $abs(Cov(g(X_0), g(X_k))) = lr(| chevron.l g, P^k g chevron.r |) <= (1 - gamma)^k EE_p g^2$, so $Var sum_(i=1)^n g(X_i) <= n EE_p g^2 (1 + 2 sum_(k >= 1) (1 - gamma)^k) = kappa n EE_p g^2$.

  _Central limit step._ Combining, $Pr(hat(theta) - theta > r_B) <= Pr(S(theta) >= (1 - epsilon) r_B D) + o(1)$ for each $epsilon > 0$, and similarly for the lower tail. Pass to a subsequence along which $Var S(theta) \/ sigma^2$ converges to some $tau^2 in [0, 1]$ and $sigma\/(D r_B)$ either tends to $0$ or stays bounded below. If $sigma\/(D r_B) -> 0$, or if $tau = 0$, Chebyshev's inequality makes both tails vanish. Otherwise $sigma min(n_p, n_q) -> infinity$ by (iv), and $S(theta)\/sqrt(Var S(theta))$ is asymptotically standard normal. For independent draws this is the Lindeberg theorem, since the summands of $S$ are bounded by $2 max(alpha\/n_p, beta\/n_q)$. For the chain, split $S(theta) = T_B + R_B$ into its independent target and reference parts and pass to a further subsequence along which $Var(T_B)\/Var S(theta) -> lambda_T in [0, 1]$. Whenever $lambda_T > 0$, the variance bound $Var(T_B) <= alpha^2 kappa Var_p(v)\/n_p$ implies $n_p Var_p(v) >= n_p^2 Var(T_B)\/(alpha^2 kappa) -> infinity$, so Lemma 8 applied to $(v - V_J)\/2$ gives $T_B\/sqrt(Var T_B) => N(0, 1)$; if $lambda_T = 0$ then $T_B\/sqrt(Var S(theta)) -> 0$ in probability. The reference part $R_B$ is handled symmetrically by Lindeberg, and independence gives $S(theta)\/sqrt(Var S(theta)) => N(0, 1)$. Then each tail is at most $Phi(-(1 - epsilon) h \/ tau) + o(1) <= Phi(-(1 - epsilon) h) + o(1)$, and we let $epsilon -> 0$. Since every subsequence has a further subsequence with this bound, it holds for the whole sequence.
]

#emph[Upper bounds in Theorems 1, 3, 4 and 5.] Apply Lemma 3 to a sequence of instances that comes within $1\/B$ of the supremum of the risk over the class. This gives the uniform upper bound. It remains to verify (i)–(iv).

_Floor._ With $alpha = 1\/2$, $EE S(theta) = (V_J - V_J)\/2 = 0$ for every $J$. With $n_p = floor(d_p B\/(s c_p))$ and $n_q = floor(B\/s)$, using $n_p \/ kappa$ in place of $n_p$ for the chain,
$ B sigma^2 = (1 + o(1)) J/4 [(V_J - z) s + (V_J + z) s] = (1 + o(1)) J V_J s\/2, quad D = J\/2, $
so $B sigma^2\/D^2 = (1 + o(1)) 2 V_J s\/J <= (1 + o(1)) K_"F"$ because $J >= I$ and $V_J\/J$ decreases in $J$. Also $r_B^2 = h^2 2 V s\/(B I) <= 2 h^2 s\/(B I V) -> 0$. If $sigma\/(D r_B)$ does not tend to $0$ along a subsequence, then $V_J I\/(J V)$ stays bounded below there, so $B J V_J >= c B I V (J\/I) -> infinity$ and $sigma min(n_p, n_q) -> infinity$. Condition (iii) holds since $J >= I$ and $B I -> infinity$. For a general share $w$ and $alpha = 1\/2$ the same computation gives $B sigma^2\/D^2 = [(V_J - z) d_p\/w + (V_J + z) d_q\/(1 - w)]\/J$, which is linear in $z$ and maximal at $z = plus.minus V_J$. This gives $K(w)$ in Theorem 3. The supremum is approached by two-cell instances with $b -> 1$ or $a -> 1$, so it is the worst case of that design.

_Exact overlap._ With $J = I$ and centering constant $V = 1 - I$, Lemma 1 gives $EE S(theta) = alpha(V - V) + beta(-V + V) = 0$. Ignoring rounding, $B sigma^2 = N(z)$ and the mean derivative is $D(z)$. Write $D(z) = (I\/2)[alpha (1 + z) + beta(1 - z)]$ and apply the Cauchy–Schwarz inequality to the pairs $alpha sqrt(d_p (V - z)\/w)$, $(1 + z) sqrt(w\/(d_p (V - z)))$ and $beta sqrt(d_q (V + z)\/(1 - w))$, $(1 - z) sqrt((1-w)\/(d_q (V + z)))$:
$ D(z)^2 <= N(z) [w P(z) + (1 - w) Q(z)]. $ <envelope>
Equality holds when $alpha d_p (V - z)\/w$ and $beta d_q (V + z)\/(1 - w)$ are proportional to $1 + z$ and $1 - z$, which is the weight rule of Theorem 4 at $z = z^*$. The function $D^2\/N = sup_y (2 y D - y^2 N)$ is a supremum of functions affine in $z$, hence convex. At $z^*$ it touches the differentiable upper bound $w P + (1 - w) Q$, so their derivatives agree there. The choice of $w$ makes $w P'(z^*) + (1 - w) Q'(z^*) = 0$. A convex function with zero derivative at $z^*$ attains its minimum there, so $D^2 \/ N >= P(z^*) = 1\/K_"E"$ on $(-V, V)$, and by continuity at the endpoints. Hence $B sigma^2\/D^2 <= K_"E"$ for every instance in the class. For Proposition 1 the same argument holds at the minimizer $z_w$ of $w P + (1 - w) Q$. Since $P$ and $Q$ are strictly convex, $z_w$ is unique.

That $K_"E" <= K_"F"$: at $w = d_p\/s$ the minimizer is $z_w = 0$ and $w P(0) + (1 - w) Q(0) = I\/(2 V s) = 1\/K_"F"$. Any design's minimum over $z$ of $D^2\/N$ is at most its value at $z^*$, which is at most $w P(z^*) + (1 - w) Q(z^*) = P(z^*)$. So no score design beats $K_"E"$, and the floor design gives $1\/K_"F" <= P(z^*)$. If $d_p != d_q$, the derivative of $min_z [w P + (1 - w) Q]$ in $w$ at $w = d_p\/s$ is $P(0) - Q(0) != 0$, so $K_"E" < K_"F"$.

_Uniformity in $I$._ Write $z = x V$. The crossing equation $P = Q$ is $d_q (1 + x V)^2 (1 + x) = d_p (1 - x V)^2 (1 - x)$. For $x in [0, 1]$ the left side is at least $d_q$ and the right side at most $d_p (1 - x)$, so the crossing has $x^* < 1 - d_q\/d_p$ when $d_p > d_q$, and symmetrically. Hence $abs(z^*)\/V <= 1 - min(d_p, d_q)\/max(d_p, d_q)$ for all $V$. Similarly, for Proposition 1 with fixed $w in (0, 1)$, the stationarity equation $w P'(z_w) + (1 - w) Q'(z_w) = 0$ becomes $(w\/d_p)(1 + x V)(1 + (2 - x) V)\/(1 - x)^2 = ((1 - w)\/d_q)(1 - x V)(1 + (2 + x) V)\/(1 + x)^2$, which bounds $(1 - x_w)^2 >= w d_q\/(4(1 - w) d_p)$ for $x_w >= 0$ and symmetrically for $x_w <= 0$, so $z_w\/V$ also stays in a compact subset of $(-1, 1)$ uniformly in $V$. Substituting $P = Q$ into the formula for $w$ gives
$ w = (2\/(1 - z^*) + 1\/(V + z^*))/(2\/(1 + z^*) + 1\/(V - z^*) + 2\/(1 - z^*) + 1\/(V + z^*)). $
Multiplying numerator and denominator by $V$ shows that both parts stay bounded above and below by positive constants depending only on $d_p, d_q$, so $w$ stays in a compact subset of $(0, 1)$ uniformly in $V$, and the same rescaling shows that $alpha$ does as well. Consequently $K_"E" asymp V\/I$, condition (ii) holds, and rounding the counts is negligible. Since $(V - z) + (V + z) = 2 V$, we have $N(z) asymp I V$ uniformly in $z$, so $sigma min(n_p, n_q) asymp sqrt(B I V) -> infinity$, giving (iii) and (iv). The numerical check gives $abs(z^*)\/V <= 0.8$ for prices $9:1$ over $I in [10^(-6), 1 - 10^(-6)]$.

= From coordinates to coins <app-coins>

#emph[Proof of Lemma 2.] We give the construction for the chain experiment of @sec-markov, which contains the independent case as $r = 1$. Fix the finite set $Lambda$ of triples $(a, b, r)$ with $a, b in (0, 1)$ and $r in [gamma, 1]$, and let $Z = b\/a$ and $J = 2 a b\/(a + b)$.

_Construction._ Let $L$ be large, $delta = 1\/L$, and split $[0, 1]$ into $L^2$ cells of length $L^(-2)$. Let $rho$ be a $C^infinity$ function on $[0, 1]$ with values in $[0, 1]$, equal to zero near $0$ and $1$ and equal to one outside a set of length $2\/L$, and put $mu = integral_0^1 rho >= 1 - 2\/L$. On a cell, in its rescaled coordinate $t in [0, 1]$, consider the profiles $delta$ (baseline), $delta + (1 - delta) rho(t)$ (middle) and $delta + (L - delta) rho(t)$ (high). With $g_Z (y) = 2 y\/(y + Z)$, the overlap of a target $f$ with $q equiv 1$ is $integral_0^1 g_Z (f)$. Put $G_H = integral_0^1 [g_Z (delta + (H - delta) rho(t)) - g_Z (delta)] dif t$. Choose volume fractions $U$ and $W$ of middle and high cells from the linear equations
$ delta + mu [(1 - delta) U + (L - delta) W] = Z, quad g_Z (delta) + G_1 U + G_L W = J. $
In the unknowns $(U, L W)$ the coefficient matrix is $mat(1, 1; 2\/(1 + Z), 0) + O(1\/L)$ and the right side is $(Z, J) + O(1\/L)$, because $G_1 = 2\/(1+Z) + O(1\/L)$ and $G_L \/L <= 2\/L$. Hence $U = J(1 + Z)\/2 + O(1\/L) = b + O(1\/L)$ and $L W = Z - b + O(1\/L)$, and $Z - b = b(1 - a)\/a > 0$. For large $L$ both are positive and $U + W < 1$. Use $floor(L^2 U)$ whole middle cells and, if needed, one cell whose bump is compressed horizontally to the remaining fraction $phi$, with profile $delta + (1 - delta) rho(t\/phi)$ on $[0, phi)$ and $delta$ elsewhere. Do the same for high cells. Compression multiplies both excess integrals by $phi$, so $Z$ and $J$ hold exactly. All profiles equal $delta$ near cell boundaries, so the target is $C^infinity$ and at least $delta$ everywhere. Finally permute the cells by a uniformly random $sigma$.

Every whole middle cell carries target mass $(1 + O(1\/L))\/(L^2 Z)$, and every whole high cell mass $(1 + O(1\/L))\/(L Z)$. The whole middle cells carry total mass $a_L = a + O(1\/L)$, the whole high cells $1 - a + O(1\/L)$, and baseline and compressed cells $O(1\/L)$. Color whole middle cells $1$ and all other cells $0$. The kernel moves the color by the two-state chain with $Pr(0 -> 1) = r a_L$ and $Pr(1 -> 0) = r(1 - a_L)$, and then draws a fresh position from $p$ conditioned on the new color. Its invariant law is $p$, and it is reversible because $p(dif x) K(x, dif y) = pi_(c(x)) P_(c(x) c(y)) p(dif x | c(x)) p(dif y | c(y))$ is symmetric. Functions of the color span the eigenvalues $1$ and $1 - r$, and functions with zero conditional mean given the color are mapped to zero. So the absolute spectral gap is $r >= gamma$. For $r = 1$ the positions are independent draws from $p$.

_A more informative oracle._ Whenever a paid call touches a cell, reveal its type and, for a compressed cell, its fraction. Then $f$ on that cell is known and later probes there are free. An algorithm for the original oracle can be run in this one with the same output, so lower bounds transfer.

_Exchangeability._ Given the history, which consists of the actions, positions, returned values, revealed types and the algorithm's randomness, the conditional law of $sigma$ is uniform over the permutations that agree with the revealed types. Indeed, the probability of each probe value, of each target position given the previous one, and of each action given the past depends on $sigma$ only through the types of visited cells, and the prior is uniform.

_Coupling._ Let $k <= N$ be the number of calls so far, and $v_k <= k$ the number of distinct visited cells. A probe at an unvisited cell finds a middle cell with probability $(floor(L^2 U) - m_k)\/(L^2 - v_k) = b + O(1\/L)$, where $m_k$ is the number of visited middle cells, and a high or compressed cell with probability $O(1\/L)$. A target call first moves the color. Given color 1, the position lies in a uniformly chosen whole middle cell, and the probability that this cell was visited before is $O(k\/L^2)$. Given color 0, the position lies in a whole high cell except with probability $O(1\/L)$, and in a visited high cell with probability $O(k\/L)$. By exchangeability, a fresh cell of a given type has a uniformly distributed index among the unvisited cells. The coin algorithm $cal(A)'$ therefore simulates the oracle as follows. For a probe at an already visited cell it computes $f$ from the cached type without making a coin call. For a probe at an unvisited cell it draws a Bernoulli($b$) bit and declares the cell middle or baseline. For a target call it reads the next state of its coin chain, with stationary probability $a$, and declares a fresh whole middle or high cell. It draws a uniform unvisited index and an offset from the corresponding profile, and computes $f$ from the type. The total variation between the simulated and the true transcript is at most the sum over calls of the exceptional probabilities and of the differences between $a_L, U$ and $a, b$, which is $C_Lambda (N + 1)^2\/L$. #h(1fr) $square$

= The lower bound in the coin experiment <app-lower>

Let $x$ denote displacement in log evidence from a center $theta_c$, and let $(a(x), b(x), r(x))$ be a path with $log(b\/a) = theta_c + x$. Fix $M$, $eta > 0$ and the grid $x_j = (j - (M + 1)\/2) Delta$ with $Delta = 2(h + eta) sqrt(K\/B)$.

_Padding._ An algorithm that stops early can be extended by calls whose results it ignores, until the unused budget is less than the smaller price. Its estimate and error probability do not change. We may therefore assume that the spent budget lies in $(B - min(c_p, c_q), B]$. Under a prescribed share we pad to the prescribed counts.

_Increments._ Include the algorithm's randomness in the transcript. Under either of two neighboring grid points the algorithm uses the same rule given the past, so the log-likelihood ratio $Lambda = sum_i Y_i$ sums only the contributions of the observations. For a Bernoulli observation with probability $t_i$ under the left point and log-odds change $e_i$, put $D_i = t_i (1 - t_i) e_i^2$. Then, given the past,
$ EE[Y_i] = -D_i\/2 + O(abs(e_i) D_i), quad Var(Y_i) = D_i, quad abs(Y_i) <= abs(e_i). $

#lemma(title: "Normality uniformly over policies")[
  Suppose $max_i abs(e_i) -> 0$ and $sum_i D_i -> D_0$ in probability, both uniformly over policies. Then $Lambda$ converges in law to $N(-D_0\/2, D_0)$ under the left point, uniformly over policies, and the affinity $integral min(dif P_j, dif P_(j+1))$ tends to $2 Phi(-sqrt(D_0)\/2)$.
]

#proof[
  Since $D_i$ is measurable with respect to the past before observation $i$, stopping at the last index $tau$ with $sum_(i=1)^tau D_i <= D_0 + 1$ defines a stopping time, and changes $Lambda$ only on an event of vanishing probability. For real $lambda$, a Taylor expansion with the displayed moments gives $EE[e^(i lambda Y_i) | "past"] = 1 - (i lambda + lambda^2) D_i\/2 + O((1 + abs(lambda)^3) abs(e_i) D_i)$. Let $Pi_k$ be the product of these conditional characteristic functions up to $k$. Then $e^(i lambda Lambda_k)\/Pi_k$ is a martingale with mean one up to $tau$, and $abs(Pi_tau)$ is bounded below by a positive constant depending only on $lambda$ and $D_0$. Put $c = exp(-(i lambda + lambda^2) D_0\/2)$. Since $EE[e^(i lambda Lambda_tau)\/Pi_tau] = 1$, we have $abs(EE e^(i lambda Lambda_tau) - c) = abs(EE[e^(i lambda Lambda_tau) (1 - c\/Pi_tau)]) <= EE abs(1 - c\/Pi_tau)$. Because $Pi_tau = exp(-(i lambda + lambda^2) sum_(i=1)^tau D_i \/2 + o(1))$ tends in probability to $c$ uniformly over policies and $1 - c\/Pi_tau$ is uniformly bounded, $EE e^(i lambda Lambda) -> c$ uniformly over policies. Finally $integral min(dif P_j, dif P_(j+1)) = EE_j min(1, e^Lambda)$, and $min(1, e^y)$ is bounded and continuous, so the limit is $EE min(1, e^G)$ with $G tilde N(-D_0\/2, D_0)$, which equals $2 Phi(-sqrt(D_0)\/2)$.
]

#lemma(title: "Many hypotheses")[
  Let $L_1, dots, L_M$ be likelihoods of the transcript at the grid points. If the intervals of radius $r$ around the grid points are disjoint, every algorithm satisfies
  $ max_j Pr_j (abs(hat(theta) - theta_j) > r) >= 1/M sum_(j=1)^(M-1) integral min(L_j, L_(j+1)). $
]

#proof[
  An estimate within $r$ of $theta_j$ identifies $j$, so the maximum risk is at least the Bayes error of classifying the index under a uniform prior, which is $(1\/M) integral (sum_j L_j - max_j L_j)$. Pointwise, let $k$ be an index of the maximum and charge the minimum of each adjacent pair to the member of the pair farther from $k$. Each index other than $k$ is charged at most once, so $sum_(j != k) L_j >= sum_(j=1)^(M-1) min(L_j, L_(j+1))$.
]

_Assembly._ With $Delta = 2(h + eta) sqrt(K\/B)$, the intervals of radius $h sqrt(K\/B)$ are disjoint. If the information per unit price of both actions equals $(1 + o(1))\/K$ uniformly on the grid, padding gives $sum_i D_i = (1 + o_P (1)) B Delta^2 \/K -> 4(h + eta)^2 = D_0$ for every policy, and Lemma 4 gives the affinity $2 Phi(-h - eta)$ for each adjacent pair. Lemmas 2 and 5 then give, for each $B$ and after letting $L -> infinity$,
$ liminf_(B -> infinity) inf_(cal(A)) sup_(f in cal(C)) R(cal(A), f; h sqrt(K\/B)) >= (1 - 1\/M) 2 Phi(-h - eta). $
We let $M -> infinity$ and $eta -> 0$. The permutation prior is a mixture of deterministic instances, so the supremum over the class is at least the average risk under the prior. It remains to give the paths and to check $max abs(e_i) -> 0$.

_Equal prices and exact overlap._ Take $a = I(1 + e^(-(theta_c + x)))\/2$ and $b = I(1 + e^(theta_c + x))\/2$, which keep $J = I$ exactly. At the center $theta_c = log[(1 - z^*)\/(1 + z^*)]$ we have $a = I\/(1 - z^*)$, $b = I\/(1 + z^*)$, $dot(a)\/a = -(1 + z^*)\/2$ and $dot(b)\/b = (1 - z^*)\/2$. The information per draw is $dot(a)^2\/(a(1 - a)) = I(1 + z^*)^2\/(4 (V - z^*))$, using $1 - a = (V - z^*)\/(1 - z^*)$. Per unit price this is $P(z^*)$, and the probe gives $Q(z^*) = P(z^*)$. At equal prices $z^* = 0$ and $K = 4 V\/I$ per unit price, which with $B = 2 n$ gives the radius of Theorem 1. Under a prescribed share we use $z_w$, and the padded counts make $sum D_i$ deterministic up to $o(1)$.

_Overlap floor._ Put $J_0 = I + I V (B I V)^(-1\/4)$, $V_0 = 1 - J_0$, $z_0 = V_0 (d_q - d_p)\/s$ and
$ a = J_0/(1 - z_0) e^(-x d_p\/s), quad b = J_0/(1 + z_0) e^(x d_q\/s). $
Then $log(b\/a)$ increases by $x$. Since $V_0 - z_0 = 2 V_0 d_p\/s$ and $V_0 + z_0 = 2 V_0 d_q\/s$, the information per unit price is $(1 + o(1)) J_0\/(2 V_0 s) = (1 + o(1))\/K_"F"$ for both actions. Along the grid the overlap changes by $O(I abs(x)) = O(sqrt(I V\/B))$, which is $o(J_0 - I)$ because $(J_0 - I)\/sqrt(I V\/B) = (B I V)^(1\/4) -> infinity$. So every grid point lies in the floor class.

_Size of the increments._ On both paths $a, b asymp I$ and $1 - a, 1 - b asymp V$ uniformly on the grid, because $abs(x) = O(sqrt(V\/(B I)))$ and $I abs(x) = o(V)$ when $B I V -> infinity$. The log-odds derivatives are $O(1\/V)$, so $abs(e_i) = O(Delta\/V) = O((B I V)^(-1\/2)) -> 0$. The information varies over the grid by a relative $O(abs(x) + I abs(x)\/V) = O((B I V)^(-1\/2)) = o(1)$, which gives the required uniformity.

_Intervals of supplied overlap._ Suppose only $J in [I, I + epsilon_B]$ is supplied. If $epsilon_B = o(sqrt(I V\/B))$, the exact design centered at $V = 1 - I$ has score bias at most $epsilon_B$, which is negligible on the stochastic scale $sqrt(I V\/B)$ of the score, and the variance-to-squared-derivative ratio is at most $K_"E"$ since $J >= I$ and $V_J <= V$; the exact subclass supplies the lower bound. If $epsilon_B \/ sqrt(I V \/B) -> infinity$, the floor path with slack $min(epsilon_B\/2, I V (B I V)^(-1\/4))$ stays inside the interval and the floor bound applies. We have not checked the intermediate regime.

= Proof of Theorem 2 <app-finite>

Take $0 < t < d <= 1\/2$ and the exact path at $theta = plus.minus d$. The hit probabilities $A = I(1 + e^(-d))\/2$ and $C = I(1 + e^d)\/2$ swap between the two hypotheses, and $C - A = I sinh d$. Apply Lemma 2 on $Lambda = \{(A, C), (C, A)\}$ with $N = 2n$: for each $L$, the simulated coin algorithm $cal(A)'_L$ satisfies $Pr_(P_+)(hat(theta)_(cal(A)'_L) > 0) >= 1 - delta - epsilon_L$ and $Pr_(P_-)(hat(theta)_(cal(A)'_L) > 0) <= delta + epsilon_L$, where $epsilon_L = C_Lambda (2n + 1)^2\/L -> 0$ as $L -> infinity$, because an estimate within $t < d$ of $plus.minus d$ has the right sign. In the coin experiment, the chain rule for relative entropy with adaptive actions gives
$ KL(P_+ parallel P_-) <= 2 n max(kl(A parallel C), kl(C parallel A)). $
Use $kl(u parallel v) <= (u - v)^2\/(v(1 - v))$. Since $I <= 1\/2$ and $d <= 1\/2$, we have $A >= I(1 + e^(-1\/2))\/2 >= 0.80 I$, $A <= I <= 1\/2$ and $C <= (1 + e^(1\/2))\/4 <= 0.663$. Hence $A(1 - A) >= 0.40 I$ and $C(1 - C) >= 0.337 I$. With $sinh d <= 1.043 d$ for $d <= 1\/2$, both divergences are at most $1.09 I^2 d^2\/(0.337 I) <= 5 I d^2$. For $L$ large enough that $delta + epsilon_L < 1\/2$, binary data processing gives $kl(1 - delta - epsilon_L parallel delta + epsilon_L) <= KL(P_+ parallel P_-) <= 10 n I d^2$. Letting $L -> infinity$ and then $d arrow.b t$ proves the claim. #h(1fr) $square$

= Dependent target draws <app-markov>

#lemma(title: "Information of a two-state chain")[
  Let a two-state chain have $Pr(0 -> 1) = u = r a$ and $Pr(1 -> 0) = ell = r(1 - a)$, with stationary probability $a$ of state 1 and eigenvalue $1 - r$. Along a smooth path in a parameter, with dots for derivatives, every path with stationary probability $a$ satisfies $(1 - a) dot(u) - a dot(ell) = r dot(a)$, and the stationary information per transition satisfies
  $ (1 - a) dot(u)^2/(u (1 - u)) + a dot(ell)^2/(ell(1 - ell)) >= r/(2 - r) dot(a)^2/(a (1 - a)), $
  with equality if and only if $u\/(1 - u) dot ell\/(1 - ell)$ is constant along the path.
]

#proof[
  Differentiating $a = u\/(u + ell)$ and using $u + ell = r$ gives the constraint. By the Cauchy–Schwarz inequality, the minimum of the quadratic form under this linear constraint is $(r dot(a))^2 \/[(1 - a) u(1 - u) + a ell(1 - ell)]$. The denominator equals $r a (1 - a)(2 - r)$, which gives the bound. The minimizer has $dot(u) = T u(1 - u)$ and $dot(ell) = -T ell(1 - ell)$ with $T = dot(a)\/(a(1 - a)(2 - r))$, which means that the log odds of $u$ and of $ell$ move in opposite directions at the same rate. That is, their product is constant.
]

#lemma(title: "Prefixes of a hidden stream")[
  Let $(xi_i)_(i >= 0)$ be the stationary chain of Lemma 6 with $r >= gamma$, let $g$ be a function on $\{0, 1\}$ and $G = g - EE g$. Then
  $ EE max_(m <= N) abs(sum_(i=0)^(m-1) G(xi_i))^2 <= (8 N Var g(xi_0) + 8 norm(G)_infinity^2)\/gamma^2. $
]

#proof[
  On two states every centered function is an eigenfunction, so $EE[G(xi_i) | xi_(i-1)] = (1 - r) G(xi_(i-1))$. The differences $d_i = G(xi_i) - (1 - r) G(xi_(i-1))$ form a martingale difference sequence with $EE d_i^2 <= Var g$, and summing gives $r sum_(i=0)^(m-1) G(xi_i) = sum_(i=1)^m d_i + G(xi_0) - G(xi_m)$. Doob's $L^2$ maximal inequality bounds the martingale term by $4 N Var g$, and $(x + y)^2 <= 2x^2 + 2y^2$ gives the claim.
]

_Lower bound in Theorem 5._ By Lemma 2 in its chain form we work in the coin experiment in which target calls reveal successive states of the two-state chain. We use the paths of @app-lower with $d_p = kappa c_p$ and choose $r$ along the path so that the odds product of Lemma 6 stays constant. For $gamma = 1$ take $r equiv 1$. Otherwise start at $r_0 = gamma + (B I V)^(-1\/4) < 1$ for large $B$. Since $r |-> (r a\/(1 - r a)) (r(1 - a)\/(1 - r(1 - a)))$ increases continuously from $0$ to $1$ on $(0, 1)$ for every $a in (0, 1)$, holding the product constant at its center value in $(0, 1)$ defines a unique smooth $r(x) in (0, 1)$ along the path. Lemma 6 gives $abs(dot(r)) <= abs(T) [u(1 - u) + ell(1 - ell)] = O(1\/V)$ since $abs(dot(a)) = O(a)$ and $2 - r >= 1$, so over the grid $r$ moves by $O(Delta\/V) = O((B I V)^(-1\/2))$, which is less than the slack. The gap therefore stays at least $gamma$, and $r\/(2 - r) = (1 + o(1)) \/kappa$. At equality in Lemma 6, a transition from state $xi$ contributes $D_i = (1 + o(1)) Delta^2 T^2 g(xi)$ with $g(0) = u(1 - u)$ and $g(1) = ell(1 - ell)$, and the stationary mean of $T^2 g$ is $r dot(a)^2 \/((2 - r) a (1 - a)) = (1 + o(1)) dot(a)^2\/(kappa a (1-a))$. Per unit of actual price this equals the probe information per unit price, as in @app-lower.

The quadratic variation of the target part is $(1 + o(1)) Delta^2 T^2 sum_(i < m - 1) g(xi_i)$ plus the first call, where $m$ is the random number of target calls. Whatever the interleaving, the purchased states form a prefix of one stream generated in advance. Since $Var g <= a(1 - a) = O(I V)$, Lemma 7 gives $max_(m <= C B) abs(sum_(i<m) (g(xi_i) - EE g)) = O_P (sqrt(B I V) + 1)$ uniformly over policies. Multiplying by $Delta^2 T^2 = O(1\/(B I V))$ makes the deviation $o_P (1)$. The first target call is a stationary draw and contributes $O(I Delta^2\/V) = O(1\/B) = o(1)$. So $sum_i D_i -> D_0$ uniformly over policies, and the assembly in @app-lower applies. The increments are $O(Delta\/V)$ as before.

#lemma(title: "Central limit theorem under a spectral gap")[
  For each $n$ let $(X_i)$ be a stationary chain with a reversible transition operator of norm at most $1 - gamma$ on mean-zero functions, with $gamma > 0$ fixed, and let $g_n$ be centered with $abs(g_n) <= 1$ and $tau_n^2 = Var g_n (X_0)$. If $n tau_n^2 -> infinity$, then $S_n = sum_(i=1)^n g_n (X_i)$ satisfies $S_n \/ sqrt(Var S_n) => N(0, 1)$, and $Var S_n >= c_gamma n tau_n^2$ for large $n$.
]

#proof[
  _Mixing._ If $F$ is measurable with respect to $(X_i)_(i <= s)$ and $G$ with respect to $(X_i)_(i >= s + k)$, the Markov property gives $EE[F G] = EE[F phi(X_(s+k))]$ with $phi = EE[G | X_(s+k) = dot]$, and then $EE[F phi(X_(s + k))] = EE[F (P^k phi)(X_s)]$. If $F$ is centered, replacing $phi$ by $phi - EE phi$ shows $abs(Cov(F, G)) <= (1 - gamma)^k norm(F)_2 norm(G)_2$.

  _Variance._ By the spectral theorem, $Var S_n = integral [n (1 + x)\/(1 - x) - 2 x (1 - x^n)\/(1 - x)^2] mu_g (dif x)$ for the spectral measure $mu_g$ of $g_n$, supported in $[-(1-gamma), 1 - gamma]$ with mass $tau_n^2$. The first term is at least $n tau_n^2 gamma\/(2 - gamma)$, and the second is bounded by $2 tau_n^2\/gamma^2$.

  _Fourth moments._ For a block of length $l$, $EE (sum_(i=1)^l g(X_i))^4 <= C_gamma (l tau^2 + l^2 tau^4)$. To see this, order four indices $i_1 <= i_2 <= i_3 <= i_4$ with gaps $d_1 = i_2 - i_1$, $d_2 = i_3 - i_2$, $d_3 = i_4 - i_3$, write $g_r = g(X_(i_r))$, and split at the largest gap. If one side is a single index, the mixing bound gives at most $(1 - gamma)^"gap" norm(g)_infinity^2 tau^2$. If both sides have two indices, the expectation is at most $abs(EE[g_1 g_2] EE[g_3 g_4]) + (1 - gamma)^(d_2) tau^2 <= (1 - gamma)^(d_1 + d_3) tau^4 + (1 - gamma)^(d_2) tau^2$. Summing over index configurations gives the bound.

  _Blocking._ Use blocks of length $l = floor(sqrt(n))$ separated by gaps of length $k = ceil(A log n)$ with $(1 - gamma)^k <= n^(-2)$. The discarded indices consist of $O(sqrt(n))$ gap runs of length $k$ plus a final remainder of length less than $l + k$, totaling $O(sqrt(n) log n)$ indices, so their sum has variance $O(sqrt(n) log n tau^2) = o(n tau^2)$ by the mixing bound. Applying the mixing bound successively to complex exponentials shows that the characteristic function of the retained sum differs from the product over blocks by at most $sqrt(n) n^(-2) -> 0$. The covariances between retained blocks sum to $o(n tau^2)$. For independent copies of the blocks, Lyapunov's ratio is $O((n\/l)(l tau^2 + l^2 tau^4)\/(n tau^2)^2) = O(1\/(n tau^2) + l\/n) -> 0$.
]

_Upper bound in Theorem 5._ Lemma 3 holds with the variance factor $kappa$, and with Lemma 8 for the target score in the central limit step. The calculations of @app-upper then go through with $d_p = kappa c_p$, because they use only the variance bound $kappa EE_p g^2\/n_p$ and the moments of Lemma 1. The target mean of $v$ equals $V_J$ because the chain is stationary.
