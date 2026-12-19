#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "What One Simulated Truth per Dataset Can Certify: Sharp Limits of Quantitative Simulation-Based Calibration",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working preprint",
  date: "December 2026",
  abstract: [
    Simulation-based calibration (SBC) checks a Bayesian computation by fitting the model to data simulated from the model itself. Each simulated dataset comes with one exact posterior draw, the parameter value that generated it. Rank uniformity uses this draw to answer a yes-or-no question. We ask which quantitative error statements the same draw can support.
    When the joint density and the density of the approximation can be evaluated, a bounded score built from the truth and $S$ approximate draws needs no normalizing constant, and its expectation bounds the total variation (TV) distance from above whenever the density ratio has a first moment. A companion score bounds TV from below.
    Over unrestricted finite models with joint simulation, a known prior and any fixed number of adaptive likelihood queries, a mean TV of at most $a$ cannot be told apart from a mean TV of at least $b$ when $b<2a-a^2$, and no estimator of the mean TV has worst-case absolute error below $1/8$. At a fixed dataset under a moment bound $EE_Q W^r <= C$ with $1<r<=2$, every nonnegative score that never underestimates TV in expectation has worst-case upward bias of order $S^(-(r-1)/r)$, and our score attains this order.
    For black-box samplers, two reference chains started at the simulated truth give a conservative estimate of squared error without any mixing requirement, and the ordinary SBC rank yields a lower score at no extra cost. A retrospective reanalysis of 30,720 archived sampler runs shows where these guarantees clear a budget, where they abstain, and where they flag a missed mode that standard convergence diagnostics passed.
  ],
  keywords: ("simulation-based calibration", "total variation", "minimax lower bounds", "Bayesian workflow", "MCMC diagnostics", "e-values"),
  bib-path: none,
)

#let TV = math.op("TV")
#let Var = math.op("Var")
#let Cov = math.op("Cov")
#let Prb = math.op("Pr")
#let AUC = math.op("AUC")
#let sgn = math.op("sign")
#let ind = math.bb("1")
#let corollary-counter = counter("corollary")
#let corollary(title: none, body) = {
  corollary-counter.step()
  block(width: 100%, inset: (x: 10pt, y: 8pt), radius: 3pt, fill: rgb("#f7f9fc"),
    stroke: (left: 2.5pt + rgb("#2b6cb0")), breakable: true,
    [#text(weight: "bold", fill: rgb("#2b6cb0"))[Corollary #context corollary-counter.display()]#if title != none [ #text(weight: "bold")[(#title)]]. #body])
}
#let tab(body) = {
  set text(size: 9pt)
  set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 3.2pt))
  body
}

= Introduction <sec-intro>

Simulation-based calibration (SBC) is a standard check of a Bayesian computation @cook2006 @talts2018 @modrak2025. We draw a parameter value $theta_0$ from the prior $p(theta)$, simulate a dataset $y$ from the likelihood $p(y | theta_0)$, fit the model to $y$, and record the rank of $theta_0$ among draws from the fitted approximation. Because $(theta_0, y)$ is a draw from the joint distribution, $theta_0$ is an exact draw from the posterior $p(theta | y)$. If the approximation is exact, the ranks are uniform. In a Bayesian workflow @gelman2020workflow we run SBC before we trust a model implementation or an inference algorithm, and we often rerun it while we adjust the simulation distribution @fazio2024primed.

Suppose SBC passes. What have we learned? Rank uniformity is a statement about calibration on average over the prior predictive distribution. It does not tell us how far the approximation is from the posterior, and it says nothing in particular about the dataset we will analyze. An approximation that ignores the data and returns the prior passes SBC for every parameter. Test quantities that depend on the data remove this blind spot; with the density ratio as test quantity, SBC detects every discrepancy @modrak2025. Even then, practitioners need a quantitative error bound, because an approximation that misplaces five percentage points of posterior probability may be acceptable for one analysis and useless for another.

In this paper we ask which quantitative error statements one simulated truth per dataset can support, and where the limits lie. We study two access models. In the first, we can evaluate the joint density $p(theta, y)$ and the density $q(theta | y)$ of the approximation at any point, but not the marginal likelihood $p(y)$. Variational approximations, Laplace approximations and normalizing-flow posteriors fall into this case. In the second, the approximation is a black-box sampler such as Markov chain Monte Carlo (MCMC). It returns draws but no density. We can, however, run a Markov kernel that leaves the posterior invariant, for example a Metropolis–Hastings step that uses the model's density.

We make the following contributions.

+ For evaluable densities we define a score $U$ in $[0,1]$ from the truth and $S$ draws of the approximation. The unknown marginal likelihood cancels, and $EE U$ bounds the total variation distance $TV(P_y, Q_y)$ from above whenever the density ratio has a first moment. A companion score $L$ bounds it from below. The truth-index experiment behind both scores is the multiclass construction of Yao and Domke @yao2023discriminative and the conditional importance sampling kernel @andrieu2010particle. The bounded TV bracket is new (@sec-scores).
+ We prove a limit that applies to every procedure in this access model (@sec-limit). Over unrestricted finite models, with joint simulation, a known prior, and any finite number of adaptive likelihood queries or queries that reveal the whole likelihood function of a parameter value, a mean TV $D<=a$ cannot be told apart from $D>=b$ when $b<2a-a^2$. No estimator of $D$ has worst-case absolute error below $1/8$. A simple two-item score attains both limits. The range $[D, 2D-D^2)$ of its expectation is the Gini–Hoover interval of Melot @melot2024gini. Our contribution is the matching lower bound against all likelihood queries. The $1/8$ floor disappears once the marginal likelihood is known.
+ At a fixed dataset with $EE_Q W^r <= C$ and $1<r<=2$, where $W$ is the density ratio, every nonnegative score that never underestimates TV in expectation has worst-case upward bias at least of order $S^(-(r-1)/r)$ in the number $S$ of density evaluations (@sec-rates). The score $U$ attains this order, with the upper bound following from the inequality of von Bahr and Esseen @vonbahr1965inequalities. The matching lower bound is new; we also discuss a provisional extension to signed scores.
+ For black-box samplers we start two reference branches at the simulated truth (@sec-blackbox). The product of their errors estimates the squared error of a reported posterior expectation conservatively, and it needs no mixing. Applied at the returned draws, the identity audits the Cramér–von Mises loss of the returned empirical distribution function. A tangent bound turns the ordinary SBC rank into a lower score at no extra cost, while without any reference kernel the worst-case absolute error for mean CDF loss again hits a $1\/8$ floor.
+ We rerun an archived study with evaluable densities and conduct a retrospective reanalysis of 30,720 archived runs of the Cascade sampler (@sec-evidence). The reanalysis shows a budget that the audit clears for two populations, abstentions on accurate runs in a funnel, and a missed mode that a standard convergence screen passed in 509 of 512 long runs.

Throughout, a guarantee concerns an average over datasets simulated from the model. None of our results certifies the dataset we eventually analyze. This limitation is known @modrak2025 @sailynoja2025posterior @barber2021limits, and @sec-limit shows how strong it is even for population averages.

= Setting and related work <sec-setting>

== Notation

We use the notation of our earlier work on SBC @fazio2024primed. The model has prior $p(theta)$ and likelihood $p(y | theta)$. A simulated dataset $y$ is generated from $p(y | theta_0)$ with $theta_0$ drawn from $p(theta)$. We call $theta_0$ the simulated truth. Let $P_y$ denote the exact posterior with density $p(theta | y)$, and $Q_y$ the approximation we want to check, which plays the role of $p_a (theta | y)$ in @fazio2024primed. The approximation may depend on $y$ and on independent randomness, but not on $theta_0$. We assume $P_y << Q_y$.

When densities are available, the unnormalized density ratio is
$ f_y (theta) = p(theta, y) / q(theta | y), quad Z_y = EE_(Q_y) f_y = p(y), quad W_y = f_y / Z_y = (d P_y)/(d Q_y). $ <ratio>
The normalizer $Z_y$ is the marginal likelihood. We assume we can evaluate $f_y$ but not $Z_y$. The total variation distance at dataset $y$ is
$ delta_y = TV(P_y, Q_y) = sup_A abs(P_y (A) - Q_y (A)) = EE_(Q_y) (1 - W_y)_+ = EE_(Q_y) (W_y - 1)_+ , $ <tv>
and its average over the prior predictive distribution is $D = EE delta_Y$. The quantity $D$ is the TV distance between the joint laws $p(y) p(theta | y)$ and $p(y) q(theta | y)$. A bound on $D$ bounds the error $abs(Prb(theta_0 in A_Y) - Q_Y (A_Y))$ of any region rule $y |-> A_y$, for example the coverage error of credible sets, and by Markov's inequality the fraction of datasets with $delta_y > t$ is at most $D \/ t$. We drop the subscript $y$ when the dataset is fixed. We write $J$ for the number of simulated datasets and $S$ for the number of draws from the approximation per dataset, as in SBC.

== Related work

The SBC procedure goes back to Cook, Gelman and Rubin @cook2006 @gelman2017correction. Talts et al. @talts2018 replaced posterior quantiles with ranks among $S$ draws, which are exactly uniform for an exact sampler. Säilynoja et al. @sailynoja2022 gave simultaneous confidence bands for the empirical distribution function of the ranks. Modrák et al. @modrak2025 showed that the sensitivity of SBC depends on the test quantity and proved that SBC with the density ratio as test quantity passes only if the approximation equals the posterior almost everywhere (their Theorem 6). That theorem is a completeness statement with no rate or error size; our upper score $U$ provides a quantitative counterpart. Posterior SBC @sailynoja2025posterior simulates truths from the fitted posterior given the observed data and so checks calibration near that dataset. Primed priors @fazio2024primed choose the simulation distribution without real data. Every guarantee in this paper is relative to the simulation distribution, so both methods change what our guarantees refer to.

Yao and Domke @yao2023discriminative frame calibration checking as classification. Their Example 4 places the truth among $M$ draws of the approximation and asks a classifier to find it. Their Equation 10 gives the oracle class probabilities, which are the normalized density ratios $pi_i$ of our bag. They show that classification ability bounds a divergence from below and that a multiclass divergence approaches the Kullback–Leibler divergence as $M$ grows. We adopt the same experiment and density-ratio oracle without claiming either as new. Classifier two-sample tests @lopezpaz2016c2st @bansal2025conformalc2st test equality of two distributions, and local versions check a single observation in simulation-based inference @zhao2021diagnostics @linhart2023lc2st. At one draw per class, the optimal classifier's area under the curve (AUC) relates to TV through the Gini mean difference @hand2001simple @reid2011information. Domke @domke2021symmetric estimates a symmetric Kullback–Leibler divergence averaged over simulations. Lemos et al. @lemos2023tarp give a coverage test that is necessary and sufficient for exactness, and Hermans et al. @hermans2021trust show that many simulation-based inference methods are overconfident.

Bidirectional Monte Carlo @grosse2015sandwich @grosse2016bdmc runs reverse annealing from an exact simulated posterior draw and bounds a symmetrized divergence for annealed importance sampling. AIDE @cusumanotowner2017aide bounds a symmetrized divergence between two inference algorithms using auxiliary variables. Our black-box audit also starts reference runs at the truth, but targets the squared error and empirical distribution loss of a sampler whose output density is unknown. Starting Markov chains at a point from the target to obtain exact tests goes back to Besag and Clifford @besag1989generalized. Geweke @geweke2004 and Gandy and Scott @gandy2020unit test posterior simulators and kernels for exactness. The two-branch identity in @sec-blackbox is a pick-freeze second moment @janon2014asymptotic @goda2017pickfreeze with the truth held fixed, and it is the covariance computation behind split-reference risk estimates @scholz2026splitreference.

The bag score uses the invariance of the conditional importance sampling kernel inside particle Gibbs @andrieu2010particle @andrieu2018uniform and of multi-proposal Metropolis–Hastings @calderhead2014general. Our hidden-table lower bound is a collision construction. Classical coincidence-based tests @paninski2008coincidence and closeness testing @batu2013testing @chan2014optimal @valiant2011testing show that collisions drive sample complexity. Canonne and Rubinfeld @canonne2014aggregated study dual access, where a tester may also query exact probabilities. Their oracle returns normalized probabilities, whereas ours leaves the marginal likelihood unknown, so their upper bounds do not apply. Impossibility results of a similar flavor are classical in nonparametric inference @bahadur1956nonexistence @donoho1988onesided, and Barber et al. @barber2021limits show that distribution-free conditional coverage is impossible. For nonsmooth functionals, polynomial approximation gives logarithmic rate gains @caililow2011 @jiao2018l1 @polyanskiy2026dualizing. Nonnegativity constraints on unbiased estimators are studied for Bernoulli factories @keane1994bernoulli @nacu2005fast and for general estimators @jacob2015nonnegative; our rate lower bound likewise stems from a nonnegativity constraint. To combine bounded scores across datasets we use test supermartingales and Ville's inequality @ville1939 @shafer2011test @waudbysmith2024betting @ramdas2022gametheoretic.

= Bounded scores from one truth <sec-scores>

Fix a dataset $y$. Draw the truth $theta_0 ~ P$ and $S >= 1$ independent draws $theta^((1)), ..., theta^((S))$ from $Q$, independent of $theta_0$. Put $N = S+1$. We place the $N$ points in a uniformly random order and call the result the bag $(z_0, ..., z_S)$. We evaluate $f$ at every point of the bag and set
$ pi_i = f(z_i) / (sum_(j=0)^S f(z_j)), quad i = 0, ..., S. $
The normalizer $Z$ cancels in $pi_i$, and the denominator is positive almost surely because $theta_0 ~ P$ and $P(f = 0) = 0$. In SBC terms, the bag is the rank experiment with the density ratio attached to each draw.

#proposition(title: "Truth index")[
  Conditional on the bag, the position of the truth has probabilities $pi_0, ..., pi_S$. The bag has density $overline(W) = N^(-1) sum_i W(z_i)$ with respect to $Q^N$.
]

This is the oracle of Yao and Domke @yao2023discriminative (their Equation 10) and the invariance of the conditional importance sampling kernel @andrieu2010particle read backwards. The proof is in @app-scores. For any function $g$ with values in $[0,1]$, the signed bag functional
$ B_S (g) = N/S sum_(i=0)^S (pi_i - 1/N) g(z_i) $ <bagfun>
is the conditional expectation, given the bag, of $g(theta_0) - g(theta^((1)))$, because the first comparison draw is uniform among the remaining positions. Hence $EE B_S (g) = P g - Q g$. Taking the largest value over $g$ inside the bag gives our upper score.

#definition(title: "Upper and lower bag scores")[
  The upper score is
  $ U_S = N/S sum_(i=0)^S (pi_i - 1/N)_+ . $
  For $S >= 2$ let $t_(i j)$ be the mean of the $N-2$ unnormalized values $f(z_k)$, $k in.not {i, j}$. The lower score is
  $ L_S = 1/S sum_(i != j: thin f(z_i) > t_(i j) >= f(z_j)) (pi_i - pi_j). $
]

#theorem(title: "A bounded TV bracket")[
  Assume $EE_Q W < oo$, which holds since $EE_Q W = 1$. Let $W_0, W_1, ..., W_S$ be independent copies of $W(theta)$ with $theta ~ Q$, and let $overline(W)_(1:S)$ be the mean of $W_1, ..., W_S$.
  + $0 <= U_S <= 1$, and $0 <= L_S <= U_S$ for $S >= 2$, on every bag.
  + $EE U_S = EE (W_0 - overline(W)_(1:S))_+ = 1/2 EE abs(W_0 - overline(W)_(1:S)) >= delta$.
  + For $S >= 2$, $EE L_S = EE[(W_0 - 1) ind{W_0 > overline(W)_(1:S-1)}] <= delta$.
  + $EE U_S - delta <= 1/2 EE abs(overline(W)_(1:S) - 1)$ and $delta - EE L_S <= EE abs(overline(W)_(1:S-1) - 1)$. Both bounds tend to zero as $S -> oo$ by the law of large numbers in $L^1$.
]

On any two-valued weight law, $EE U_S = delta$ for every $S$, so omitting the factor $N\/S$ would make $U_S$ underestimate TV. The lower score is the conditional version of a split-sample check. Before shuffling, we use $S-1$ of the approximate draws as pilots to choose the region $A = {W > overline(W)_"pilot"}$, and score $ind_A (theta_0) - ind_A (theta^((1)))$. Its mean given the pilots is $P(A) - Q(A) <= delta$. Conditioning on the bag and summing both orders of each pair gives $L_S$. Only the expectations bracket $delta$; a single bag can have equal weights even when $delta$ is large.

#remark(title: "Known normalizer")[
  If $Z_y$ is known, then $W(theta_0)$ is known and $(1 - 1\/W(theta_0))_+$ lies in $[0,1]$ with $EE_P (1 - 1\/W)_+ = EE_Q (W - 1)_+ = delta$. This score is exactly unbiased, so averages over datasets estimate $D$ at rate $J^(-1\/2)$ with no further error. Every limitation in @sec-limit and @sec-rates comes from the unknown marginal likelihood.
]

With one approximate draw ($S=1$) the upper score is $U_1 = abs(pi_0 - pi_1)$. Its expectation $g = 1/2 EE_(Q times.o Q) abs(W - W')$ is the Gini mean difference of the weight, and $delta = EE_Q (1 - W)_+$ is its Hoover (Pietra) index @hoover1936measurement @eliazar2010pietra.

#proposition(title: "Two-item score, after Melot")[
  Let $g = EE U_1$. Then $delta <= g <= 2 delta - delta^2$, and $g = 2 AUC - 1$, where $AUC = Prb(W(theta) > W(theta')) + 1/2 Prb(W(theta) = W(theta'))$ for independent $theta ~ P$ and $theta' ~ Q$. For each $delta in (0,1)$ the attainable values of $g$ fill $[delta, 2 delta - delta^2)$. Averaging over datasets, $D <= EE g_Y <= 2D - D^2$.
]

The sharp interval is Proposition 4.2 of Melot @melot2024gini. The upper end is a supremum that no single weight law attains. We give the short proof of the two inequalities in @app-scores because the lower bound of @sec-limit matches them.

To combine scores across independent datasets we use bounded bets @waudbysmith2024betting.

#lemma(title: "Bounded bets across datasets")[
  Let $X_1, X_2, ...$ be scores from independent simulated datasets with values in $[ell, b]$, and let $ell < u < b$ and $lambda in [0,1]$. If $EE[X_j | X_1, ..., X_(j-1)] >= u$ for all $j$, then $E_J = product_(j <= J) {1 + lambda (u - X_j) \/ (b - u)}$ is a nonnegative supermartingale with $E_0 = 1$, and $Prb(sup_J E_J >= 1\/alpha) <= alpha$. If instead $EE[X_j | X_1, ..., X_(j-1)] <= u$, the same holds for $product_(j <= J) {1 + lambda (X_j - u) \/ (u - ell)}$.
]

The second statement follows from the first applied to $-X_j$. Ville's inequality @ville1939 gives the bound uniformly over $J$, so we may monitor the product and stop when it is large. Because $EE U_S >= delta_y$ at every dataset, the hypothesis $D >= u$ implies $EE U_S >= u$, and a large product against it is evidence that $D < u$. Symmetrically, $L_S$ tests $D <= u$. Inverting these monotone tests in $u$ gives confidence sequences for $D$ from above and below. The stopping rule must act across independent datasets; enlarging a single bag until its score looks favorable breaks the supermartingale property.

= What simulated datasets can certify <sec-limit>

By Proposition 2 the expected two-item score $g$ lies between $D$ and $2D - D^2$, so knowing $g$ exactly still leaves $D$ uncertain by up to $1\/4$. No procedure can do better under this access model, even when it queries the likelihood anywhere and adaptively. We first formalize the allowed requests.

#definition(title: "Simulation and likelihood access")[
  The procedure knows the prior $p(theta)$ and the approximation $Q_y$ for every $y$, including its density, and it may draw from $Q_y$ at no cost. It may make the following requests in any adaptive order: (i) a joint simulation, which returns a fresh pair $(theta_0, y) ~ p(theta, y)$; (ii) a point query, which returns $p(y | theta)$ for a chosen pair $(theta, y)$; (iii) a forward-image query, which returns the whole function $y |-> p(y | theta)$ for a chosen $theta$. A budget $T$ bounds the total number of requests.
]

Point queries suffice to compute $f_y$ at any point, so every score of @sec-scores is available. A forward-image query is at least as informative as any number of point queries at the same $theta$. The marginal likelihood $p(y)$ is not available, except by summing $p(y | theta) p(theta)$ over all parameter values, which costs as many requests as there are values.

The construction uses two finite models with the same prior and the same approximation. Fix $d in (0,1)$, put $c = 1 - d$, and let $s >= 2$ and $H$ be integers with $s$ dividing $H$. The parameter takes a common value $kappa$ with prior mass $c$ or one of $H$ special values $1, ..., H$ with mass $d \/ H$ each. The data are a row $y in {1, ..., H}$. Under the common value the row is uniform. Under a special value $ell$ the row is $phi(ell)$ for a map $phi$ from special values to rows. The approximation is the prior, $Q_y = p(theta)$ for every $y$. In model A the map $phi$ is a uniformly random bijection. In model B it is a uniformly random balanced map: its image has $H\/s$ rows and each of them has exactly $s$ preimages. The maps are drawn once and then fixed.

#block(breakable: false)[#theorem(title: "Hidden tables")[
  For every fixed map, the mean posterior TV in the two models is
  $ D_A = d (1 - 1/H), quad D_B = d [c (1 - 1/s) + 1 - (c + s d)/H]. $ <tables>
  For any procedure with at most $T < H$ requests, the total variation distance between its transcripts under A and under B, each averaged over the random map, is at most
  $ ((s-1) T (T-1)) / (2 (H - T)). $ <collision>
]]

As $s -> oo$ and $H\/s -> oo$, $D_A -> d$ while $D_B -> 2d - d^2$, and the bound @collision tends to zero when $H$ grows faster than $s T^2$. The two models therefore sit at opposite ends of the Gini–Hoover interval. The two-item score has the same expectation under both, close to $2d - d^2$, which is the upper end for model A and the lower end for model B (@fig-region).

The idea of the proof is that every request reveals the image of at most one special value. Under A, the image of a new special value is uniform over the rows not yet seen. Under B the same holds unless the image coincides with a row already seen, which happens with probability at most $j (s-1) \/ (H - j)$ when $j$ images are known. The two runs can be coupled until such a collision, and the union bound over requests gives @collision. The full proof is in @app-limit. A single row of data per simulation looks the same under both models, and for special values the likelihood is a 0–1 table that queries rarely hit in a revealing way. This is the classical difficulty of detecting collisions with few samples @paninski2008coincidence, embedded in a joint Bayesian model.

#figure(
  image("../results/fig_region.pdf", width: 82%, alt: "Shaded region between g = D and g = 2D - D^2. Triangles for model A lie near the upper curve, circles for model B near the diagonal, joined by horizontal dotted lines."),
  caption: [Mean posterior TV $D$ against the expected two-item score $g = EE U_1$. The shaded region is the Gini–Hoover interval; its upper boundary $g = 2D - D^2$ (dashed) is a supremum. Points show the exact values for the hidden tables of Theorem 2 with $d in {0.2, 0.5, 0.8}$ and $H = s^3$. Model A (triangles) approaches the upper curve and model B (circles) approaches the diagonal as $s$ grows. Dotted lines join the two models at $s = 64$; they have almost the same $g$ but different $D$. No procedure with a fixed budget can tell them apart.],
) <fig-region>

Corollary 1 translates Theorem 2 into testing and estimation limits. The upper bounds hold for every model with $P_y << Q_y$; the lower bounds use the finite models above.

#block(breakable: false)[#corollary(title: "Testing boundary and estimation floor")[
  Fix $0 < a < 1$ and a budget $T$.
  + If $b < 2a - a^2$, then for every $epsilon > 0$ there is a pair of finite model families (one with $D <= a$ and one with $D >= b$, depending on $(a, b, T, epsilon)$ but not on the test) such that for every test using at most $T$ requests, the average type I error on the first family plus the average type II error on the second is at least $1 - epsilon$. In particular, for every such test there exist finite models with $D <= a$ and $D >= b$ on which its type I plus type II error is at least $1 - epsilon$.
  + If $b > 2a - a^2$, then for any $J >= 1$ the test that compares the mean of $J$ independent two-item scores with $(b + 2a - a^2)\/2$ has type I and type II error at most $exp{-J (b - 2a + a^2)^2 \/ 2}$ for every model, using $3J$ requests.
  + Every estimator $hat(D)$ that uses at most $T$ requests has $sup EE abs(hat(D) - D) >= 1\/8$, where the supremum runs over finite models. Conversely, for any $J >= 1$, the estimator that subtracts $1\/8$ from the mean of $J$ two-item scores and clips the result to $[0,1]$ has $EE abs(hat(D) - D) <= 1\/8 + 1\/(2 sqrt(J))$ for every model.
]]

At the boundary $b = 2a - a^2$ our construction gives $D_B$ below $b$ by $O(1\/s + s\/H)$, so part 1 would need a modified construction that remains indistinguishable under whole-function forward-image queries. We have not verified one and leave the boundary case open.

The floor is uniform over models whose size grows with the budget. On any fixed finite model, enough requests enumerate the likelihood table and give $D$ exactly. The corollary therefore concerns procedures that do not exploit structure, in the same sense as the classical results of Bahadur and Savage @bahadur1956nonexistence and Donoho @donoho1988onesided. Real posteriors have structure, such as smooth likelihoods, and a procedure that uses it can do better. The corollary rules out a generic SBC-type audit, one that treats the model as a simulator plus a likelihood evaluator and comes with a uniform guarantee. Remark 1 shows where the floor comes from: with the marginal likelihood known, the same budget estimates $D$ at rate $J^(-1\/2)$.

The corollary is about population averages. For a single observed dataset the situation is worse, since nothing in the simulation experiment refers to that dataset unless the simulation distribution is moved to it @sailynoja2025posterior.

= Rates at a fixed dataset <sec-rates>

The $1\/8$ floor concerns averages over datasets of unrestricted models. We now fix the dataset, so that $P$, $Q$ and $f$ are fixed, and ask how fast a score can approach $delta$ as the number of density evaluations grows. Without further assumptions there is no uniform rate, because $EE abs(overline(W)_S - 1)$ can decay arbitrarily slowly for heavy-tailed weights. We therefore assume a moment bound on the density ratio,
$ cal(M)_(r, C) = {(Q, f) : EE_Q W^r <= C}, quad 1 < r <= 2, quad C > 1. $
The procedure observes the truth $theta_0 ~ P$ and $f(theta_0)$, knows $Q$ and may draw from it, and may evaluate $f$ at $S$ further points chosen adaptively. It returns a score $T$. We call $T$ honest on $cal(M)_(r,C)$ if $EE T >= delta$ for every member of the class, and we measure its worst-case upward bias $sup_(cal(M)_(r,C)) (EE T - delta)$. The score $U_S$ uses exactly $S$ further evaluations, at the approximate draws, and it is honest on every instance with a finite first moment.

#theorem(title: "Optimal bias of nonnegative honest scores")[
  Let $e_S$ be the infimum of $sup_(cal(M)_(r,C)) (EE T - delta)$ over all procedures with $S$ evaluations whose score $T$ takes values in a bounded subset of $[0, oo)$ and is honest on $cal(M)_(r,C)$. Then
  $ e_S <= sup_(cal(M)_(r,C)) (EE U_S - delta) <= 1/2 (4C)^(1\/r) S^(-(r-1)\/r) $
  for every $S$, and
  $ liminf_(S -> oo) S^((r-1)\/r) e_S >= 0.0981 ((C-1)/4)^(1\/r). $
]

The upper bound follows from part 4 of Theorem 1 and the inequality of von Bahr and Esseen @vonbahr1965inequalities. The matching lower bound is our main contribution here; its proof (@app-rates) builds a family of instances on a uniform $Q$. A known region of mass $d$ has ratio zero, and the rest of the space is cut into many equal cells. On a hidden fraction $p$ of these cells the ratio is $1 + H$, on the others it is $1$. With $H$ of order $S^(1\/r)$ and $d = H\/(S + H)$, the instances lie in the moment class, and $delta$ has a kink at $p = 1\/S$. As the number of cells grows, each evaluation reveals one fresh Bernoulli bit, and the expected score, multiplied by a known positive factor, becomes a polynomial in a reparametrized $p$ with nonnegative coefficients. The coefficients are nonnegative because the score is. A signed combination of five parameter values whose power moments are all nonnegative then shows that such a polynomial cannot follow the kink closely from above, and the shortfall is a fixed fraction of $d$. Exact rational arithmetic in `check_exact.py` verifies the certificate and its constant. The argument uses only that the score is nonnegative and bounded, and it holds even when honesty is required only on the class.

@fig-rates shows the bounds for $C = 2$. On the hard family, the bias of $U_S$ lies between the two bounds and decays at the same rate. At $r = 2$ it exceeds the certified lower bound by about a factor of four.

#figure(
  image("../results/fig_rates.pdf", width: 100%, alt: "Two log-log panels for r = 3/2 and r = 2. Three parallel decreasing lines: the upper bound, the bias of U on the hard family, and the lower bound for any nonnegative score."),
  caption: [Worst-case upward bias at a fixed dataset under $EE_Q W^r <= 2$, against the number $S$ of approximate draws. Dashed: the bound $1/2 (4C)^(1\/r) S^(-(r-1)\/r)$ for $U_S$. Solid: the bias of $U_S$ on the hard family of Theorem 3 with $H = 1/2 S^(1\/r)$ (which satisfies $EE_Q W^r <= 2$ for both $r = 3\/2$ and $r = 2$), maximized over the hidden fraction. Dash-dotted: the finite-$S$ value of the certificate, a lower bound for every nonnegative honest score on the same family. Computed in `curves.py`.],
) <fig-rates>

#remark(title: "Signed scores (provisional)")[
  If scores may be negative, the positivity argument fails. A written argument in our research notes indicates that bounded signed scores improve the order to $S^(-(r-1)\/r) (log S)^(-1\/r)$ for $1 < r <= 2$, so $(S log S)^(-1\/2)$ at $r = 2$, and that for $r > 2$ both nonnegative and signed scores attain $(S log S)^(-1\/2)$. The lower bound would follow from the best polynomial approximation of $x_+$ @caililow2011, and the upper bound from a Chebyshev-type construction in the spirit of Jiao et al. @jiao2018l1. The version that stays honest outside the moment class is a long existence argument with large constants. We have not verified these arguments and do not claim the signed rates.
]

A finite example illustrates the trade-off between bias and variance for signed scores. Take $Q$ uniform on 6,800 labels, a known zero set of 400 labels, and the promise that an unknown number $k in {0, ..., 200}$ of the remaining 6,400 labels have raw ratio 5 while the others have ratio 1. The largest value of $EE_Q W^2$ in this family is $119\/81$. The procedure sees the truth and 64 further evaluations. After a random relabeling, the number of high labels among the truth and the evaluated labels is a sufficient statistic (proved in @app-lp), so the best score is a table of 66 values. Two linear programs give the best tables. A dual certificate, checked in exact arithmetic, brackets the optimal worst-case bias (@tab-lp). Allowing negative scores lowers the worst-case bias by at least 23.86%. At $k = 100$ the standard deviation of the signed score is 0.157 against 0.085, so matching the precision of the nonnegative score needs about 3.37 times as many independent bags. For comparison, $U_(64)$ has bias 0.0248 at $k = 100$. Both optimized tables rely on the promise. At $k = 400$, outside the family but with $EE_Q W^2 = 1.7$, the true TV is 0.191, the nonnegative table has expectation 0.160, and the signed table has expectation $-0.052$.

#figure(
  tab[#table(
    columns: 4,
    align: (left, right, right, right),
    table.hline(),
    [Score range], [Optimal worst-case bias], [SD at $k = 100$], [Mean at $k = 400$ (TV 0.191)],
    table.hline(stroke: 0.5pt),
    [$[0, 1]$], [$[0.005281961, 0.005281972]$], [0.0854], [0.1600],
    [$[-1, 1]$], [$[0.004021595, 0.004021606]$], [0.1569], [$-0.0516$],
    table.hline(),
  )],
  caption: [Finite contest with 64 adaptive evaluations. Brackets are certified by exact rational arithmetic (`lp_contest/check.py`). The last column lies outside the promised family.],
) <tab-lp>

= Black-box samplers: two branches from the truth <sec-blackbox>

Most samplers in practice (such as MCMC, adaptive MCMC with early stopping, and multi-stage samplers like the Cascade engine of @sec-evidence) return draws without an evaluable output density, so the bag scores do not apply. We can still use the simulated truth if we have a Markov kernel that leaves the posterior invariant, which is the case whenever we can evaluate the unnormalized posterior density. The kernel need not mix well, and it may differ from the one the production sampler uses.

Fix a dataset $y$. The production run uses $y$ and its own randomness and produces an output $O$: the returned draws together with everything else it recorded, such as adaptation, warmup and the reported estimates. Since $O$ does not depend on $theta_0$ given $y$, the truth is still an exact posterior draw given both,
$ theta_0 | (y, O) ~ P_y. $ <frozen>
All choices below may depend on $(y, O)$ but must be fixed before we look at $theta_0$. Let $h$ be a bounded function and $a = a(y, O)$ the reported estimate of $P h$.

#theorem(title: "Paired branches")[
  Let $A$ and $B$ be two estimates of $P h$ that are conditionally independent given $(y, O, theta_0)$ and have the same conditional mean $m(theta_0) = EE[A | y, O, theta_0] = EE[B | y, O, theta_0]$ with $EE_P m = P h$. Under @frozen,
  $ EE[(A - a)(B - a) | y, O] = (P h - a)^2 + Var_P (m(theta_0)) >= (P h - a)^2. $
  The condition on $m$ holds when $A$ and $B$ are weighted averages of $h$ (with weights summing to one, fixed given $(y, O)$) along two independent runs of a $P$-invariant Markov kernel, both started at $theta_0$.
]

The proof is two lines (@app-blackbox). The excess $Var_P (m(theta_0))$ measures how much the branches still remember their start. If they mix, it vanishes. If they stay near the start, it is large, and the audit is conservative but does not fail. Squaring the average $(A + B)\/2$ instead of multiplying would add the within-branch variance, and squaring the single-truth error $h(theta_0) - a$ adds the full variance $Var_P h$. The construction is the pick-freeze estimator of a variance of a conditional expectation @janon2014asymptotic @goda2017pickfreeze with the truth frozen, and it parallels the shared-reference covariance in our split-reference analysis @scholz2026splitreference. That analysis needs two unbiased references. Here unbiasedness comes for free from invariance and the exact start, and the price is the nonnegative excess.

Two simple counterexamples show why both conditions are necessary. Let $theta_0$ be a fair bit, $a = 0$, $A = theta_0$ and $B = 1 - theta_0$. Both maps preserve the fair law, yet $A B = 0$ while the squared error is $1\/4$, so the two branches must have the same conditional mean. If the production run sees the truth and reports $a = h(theta_0)$, two branches that stay put give a product of zero, while the true squared error of a fair indicator is $1\/4$. The production run must not see the truth, so that @frozen holds.

== The returned empirical distribution

Applying the identity at many thresholds audits the whole returned marginal. Let $x_1 <= dots.c <= x_N$ be the sorted returned values of a prespecified scalar function of $theta$, for example one coordinate, with ties kept. Let $F$ be its posterior distribution function, which we assume continuous, $G$ the empirical distribution function of the returned values, and $a_i = (i - 1\/2)\/N$. We measure the error by the unscaled Cramér–von Mises loss
$ cal(R) = integral (G - F)^2 dif F. $
Two reference branches give estimates $A_i, B_i in [0,1]$ of $F(x_i)$, nondecreasing in $i$, for example their empirical distribution functions at the returned values.

#block(breakable: false)[#proposition(title: "Loss of the returned distribution")[
  + $cal(R) = 1\/(12 N^2) + N^(-1) sum_(i=1)^N (F(x_i) - a_i)^2$.
  + The cross score $S_times = 1\/(12 N^2) + N^(-1) sum_i (A_i - a_i)(B_i - a_i)$ satisfies $EE[S_times | y, O] = cal(R) + N^(-1) sum_i Var_P (m_i (theta_0)) >= cal(R)$ under the conditions of Theorem 4 at each threshold, and $abs(S_times) <= 1\/3$ always.
]]

The production draws may be dependent, adaptively generated or too few. None of this affects the validity of Proposition 3, because all of it is absorbed into $O$. Even ideal independent draws have expected loss $1\/(6N)$, so the loss includes ordinary Monte Carlo error. A bound on the mean of $cal(R)$ over datasets bounds a root mean squared error in probability units, averaged over thresholds, datasets and production randomness. It does not bound the worst threshold, a rare tail, a joint law, or the error at a particular dataset.

== A free lower score from the SBC rank

The single-truth version of the score replaces both branches by the indicator $H_i = ind{theta_0 <= x_i}$, where we write $theta_0$ for the prespecified scalar coordinate of the truth. Writing $R$ for the number of returned values strictly below the truth (which coincides with the usual SBC rank @talts2018 @fazio2024primed almost surely since $F$ is continuous), the score is
$ S_1 = 1/(12 N^2) + 1/N sum_i (H_i - a_i)^2 = 1/12 + (R/N - 1/2)^2. $
It overestimates $cal(R)$ by $N^(-1) sum_i F(x_i)(1 - F(x_i))$, which can be as large as $1\/4$, so it is a poor upper score. A tangent bound turns it into a lower score.

#proposition(title: "Rank lower score")[
  For every real $eta$,
  $ L_eta = eta (S_1 - (2 + eta)/12) + (1 - eta)^2 / (12 N^2) $
  satisfies $cal(R) - EE[L_eta | y, O] = N^(-1) sum_i (F(x_i) - a_i - eta (1\/2 - a_i))^2 >= 0$. For every $eta >= 0$, $L_eta >= -eta (1 + eta)\/12$.
]

The score is a function of the rank alone, so archived SBC ranks give it at no extra cost. It detects one failure shape, an excess of extreme ranks, which a returned sample that is too narrow or misses a mode produces, and it does not distinguish which tail is wrong. Suppose the sampler returns an exact sample from one component of a well-separated mixture and misses a component of mass $q$ above it. Then $F(x_i) approx (1 - q) a_i$, so $cal(R) approx q^2\/3$, while $EE L_eta approx (2 q eta - eta^2)\/12$. The best direction recovers a quarter of the loss. For $q = 0.3$ and $eta = 1\/6$ this gives $EE L_eta approx 0.0060$ against $cal(R) approx 0.03$.

The scores combine across datasets with Lemma 1. To clear a budget we test $EE cal(R) >= u$ with the upper bet on $S_times$, using $b = 1\/3$. To flag a failure we test $EE cal(R) <= u$ with the lower bet on $L_eta$, using $ell = -eta(1 + eta)\/12$. Inverting the tests in $u$ gives an upper and a lower confidence limit for the mean loss of a given sampler configuration.

Without any reference kernel, only joint simulations and production outputs are available. The single-truth score $S_1$ then encounters the same $1\/8$ estimation floor as in Corollary 1.

#block(breakable: false)[#proposition(title: "No-evaluator limit for empirical CDF loss")[
  Suppose an auditor observes $J$ independent triples $(theta_0^((j)), y^((j)), O^((j)))$ from the joint model and production sampler, with no access to the likelihood or any reference kernel.
  + Subtracting $1\/8$ from the mean of $J$ single-truth scores $S_1$ and clipping to $[0, 1\/3]$ yields an estimator $hat(R)$ with $EE abs(hat(R) - EE cal(R)) <= 1\/8 + 1\/(8 sqrt(J))$ for every model with continuous marginal $F$.
  + Conversely, every estimator $hat(R)$ based on $J$ such triples has $sup EE abs(hat(R) - EE cal(R)) >= 1\/8$, where the supremum runs over models with continuous marginal $F$, even when the production sampler returns a single fixed point $x_1 = 1\/2$.
]]

The proof (@app-blackbox) compares two models with uniform prior on $(0, 1)$ and $K$ blocks: one where the data bit is independent of the parameter (loss $1\/12$) and one where it reveals the half of $(0, 1)$ masked by a hidden fair bit per block (loss $1\/3$). Until a block repeats, the two joint laws coincide, giving a Le Cam floor of $(1\/3 - 1\/12)\/2 = 1\/8$. Thus rank-only scores can flag severe failures through $L_eta$, but without a reference kernel they cannot clear accurate samplers below $1\/8$.

= Retrospective evidence <sec-evidence>

Both studies in this section come from an archive of earlier exploratory work. We reran the first study from its archived script and obtained output identical to the archived record. For the second we did not rerun the sampler. We reanalyzed the stored per-run scores, checked them against their call counters and the rank lattice, and recomputed every number reported here (`replay.py`).

== Evaluable densities: a covariance sign error

The first study checks the TV bracket on an error that marginal checks cannot see. In a regression with two coefficients and an observed design sign $S_d = plus.minus 1$, the exported approximation has the exact posterior mean and both exact marginal variances, but the sign of the posterior correlation is flipped. The design is chosen so that $delta_y = d$ exactly for every dataset. Each trial uses up to 512 datasets with 31 approximate draws each, and sequential tests of $D <= 0.05$ and $D >= 0.05$ based on $L$ and $U$, each at level 0.025 by Ville's inequality. We count decisions in 600 independent trials.

With $d = 0.06$ the bracket declared $D > 0.05$ in all 600 trials, after 39.4 datasets on average. With $d = 0.03$ it declared $D < 0.05$ in all 600 trials, after 243.2 datasets. At the boundary $d = 0.05$ it made no declaration within 512 datasets. Rank tests on the individual coefficients rejected exactness in 25 to 37 of 600 trials for every $d$, close to their nominal 5% level, because every marginal is correct. A rank test on the density ratio detected the error in 587 of 600 trials at $d = 0.06$, confirming that the ratio is the right test quantity @modrak2025, though a rank test alone cannot say whether the error exceeds the 0.05 tolerance. In a Poisson random-intercept model with genuine Laplace fits, where numerical quadrature gives $D approx 0.0518$, the bracket declared $D > 0.05$ in only 3 of 600 trials and abstained otherwise. The bracket was too wide to decide a case this close to the tolerance at this budget.

The study also illustrates a critical implementation failure: if the routine that evaluates the target density silently evaluates the approximation instead, all weights are equal and $U = 0$. At a true TV of 0.10 the procedure cleared the tolerance deterministically after 92 datasets. The bag scores therefore require an implementation of the joint density that is independent of the approximation.

== Black-box samplers: 30,720 archived Cascade runs

The second study applies the paired audit to Cascade @scholz2026cascade, the multi-stage MCMC engine of the `numenomics` library (version 0.5), run unchanged. It uses four populations with four real coordinates each. Gaussian has independent normal means with normal noise. Logit has logit-transformed probabilities with eight Bernoulli observations each. Funnel is a funnel with an informative observation of the scale coordinate. Remote mixture adds a shift of 48 to the first coordinate with probability 0.3, so the posterior has a distant second component with weight 0.3. Each population was run at caps of 2,200, 7,000 and 18,000 target density evaluations, on 2,048 calibration datasets and 512 separate held-out datasets per population and cap. The audited quantity is the first coordinate, and the loss $cal(R)$ of Proposition 3 was computed from the analytic posterior distribution function for evaluation only.

Three pairs of reference branches were run from each truth: global independence Metropolis–Hastings (IMH) in the fitted coordinates, conditional importance resampling with 64 proposals per branch, and IMH on the audited coordinate alone. Each IMH branch ran 64 transitions and used its last 32 states; its pooled comparator squared the error of all 128 states at equal cost, while the pooled resampling comparator inserted the truth once among 128 proposals. Global IMH and conditional importance resampling shared one pool of 129 extra target evaluations per non-empty run (the truth plus 64 proposals per branch), and coordinate IMH charged another 129. The archived menu had 84 upper tests (four populations, three caps, seven upper scores including $S_1$) with the bet fraction $lambda = 0.95$ and a Bonferroni split of $alpha = 0.05$. The archive records that the menu was fixed before the panel was summarized. We added 12 lower tests based on $L_(1\/6)$ with $lambda = 1\/4$, after we had seen the earlier results. All decisions below use the resulting 96-test split and the risk threshold $u = 0.0025$, which corresponds to a root mean squared error of 0.05 in probability units. Because the lower tests and $eta$ were chosen with knowledge of the results, these are retrospective decisions. A prospective familywise guarantee requires a menu fixed before fresh calibration data.

#figure(
  tab[#table(
    columns: 9,
    align: (left, right, right, right, right, right, right, right, left),
    table.hline(),
    [Population], [Cap], [Calls], [Held-out loss (SE)], [Cross upper], [Pooled upper], [Rank lower], [Screen], [Decision],
    table.hline(stroke: 0.5pt),
    [Gaussian], [2,200], [1,000], [2.82 (0.10)], [4.17], [5.39], [–], [0], [abstain],
    [Gaussian], [7,000], [6,311], [0.68 (0.03)], [1.81], [3.28], [–], [0], [clear],
    [Gaussian], [18,000], [15,047], [0.17 (0.01)], [1.41], [2.82], [–], [509 (0)], [clear],
    [Logit], [2,200], [1,051], [3.09 (0.11)], [4.62], [6.36], [–], [0], [abstain],
    [Logit], [7,000], [3,536], [0.79 (0.03)], [2.08], [3.80], [–], [0], [clear],
    [Logit], [18,000], [11,450], [0.19 (0.01)], [1.48], [3.19], [–], [300 (0)], [clear],
    [Funnel], [2,200], [1,897], [12.50 (0.86)], [109.55], [110.55], [–], [0], [abstain],
    [Funnel], [7,000], [4,719], [0.80 (0.03)], [19.21], [23.56], [–], [0], [abstain],
    [Funnel], [18,000], [16,522], [0.20 (0.01)], [15.68], [20.01], [–], [401 (0)], [abstain],
    [Remote mixture], [2,200], [988], [31.56 (0.33)], [244.44], [244.80], [4.18], [0], [fail],
    [Remote mixture], [7,000], [6,310], [30.39 (0.18)], [243.85], [244.23], [3.87], [0], [fail],
    [Remote mixture], [18,000], [15,047], [30.05 (0.08)], [243.75], [244.09], [3.84], [509 (509)], [fail],
    table.hline(),
  )],
  caption: [Retrospective replay. Losses and limits are in units of $10^(-3)$; the threshold is 2.5. Calls are mean online target evaluations on held-out datasets. Cross upper is the smallest of three one-sided upper confidence limits for the mean loss from the paired branches; pooled upper is the same for the pooled comparators; rank lower is the lower confidence limit from $L_(1\/6)$ (– if none). All limits use the 96-test Bonferroni split. Screen counts held-out runs out of 512 that passed $hat(R) < 1.01$, bulk and tail ESS at least 400 and no divergences; in parentheses, how many of those had loss above the threshold.],
) <tab-replay>

#figure(
  image("../results/fig_replay.pdf", width: 100%, alt: "Four panels, one per population, with call caps on the vertical axis and mean squared CDF loss on a log axis. Bars run from the rank lower limit to the cross-branch upper limit and are colored by decision."),
  caption: [Retrospective replay of the Cascade archive. Bars run from the rank lower confidence limit (left edge of the axis if there is none) to the cross-branch upper limit, colored by the decision. Diamonds show the held-out mean loss, open squares the pooled upper limit. The dotted line is the threshold 0.0025.],
) <fig-replay>

@tab-replay and @fig-replay summarize the replay. The paired audit cleared the 7,000 cap for the Gaussian and logit populations. No pooled comparator cleared any cap, and the smallest upper limit from the single-truth score $S_1$ was above 0.19. On held-out data the cleared configurations had mean losses of 0.00068 and 0.00079, well below the threshold. The guarantee concerns the mean, and 13 and 17 of the 512 held-out runs individually exceeded 0.0025.

Clearing the shorter cap saved 58% of the online calls for the Gaussian population and 69% for the logit population, relative to the 18,000 cap. Fitting and auditing all three caps on the calibration datasets cost 47.4 and 34.5 million target evaluations. Against a policy that always runs the 18,000 cap with no calibration, the calibration pays for itself after about 5,422 and 4,357 future datasets. The archive records 5,423 and 4,358, computed from rounded means. The funnel and remote populations cost another 48.9 and 47.4 million evaluations without clearing any cap. If those failed studies are charged against the two successes, the savings disappear at these volumes, and a fixed 7,000 cap justified by other means would have been cheaper still.

The audit abstained on the funnel at every cap, although the held-out loss at 18,000 was 0.0002, below the threshold by a factor of twelve. The best upper limit was 0.0157. Reference branches started at one truth in a funnel move slowly, so the excess $Var_P (m(theta_0))$ in Theorem 4 dominates. Abstention is the correct behavior of a conservative audit in this case, and it is also its main practical cost: a refusal says nothing about whether the production run is good.

The remote mixture shows the failure the audit is meant to catch. At 18,000 calls, 509 of 512 held-out runs passed a standard screen of rank-normalized split $hat(R)$ below 1.01 @vehtari2021rank, bulk and tail effective sample size of at least 400, and no divergences. All 509 had loss above the threshold, with mean loss 0.030, close to the value $0.3^2\/3 = 0.03$ for a sample from the main component only. The upper limits stayed near 0.24 and the audit never cleared. With the rank lower score the replay also certifies the failure: the lower confidence limits are between 0.0038 and 0.0042 at all three caps, above the threshold. The mean of $L_(1\/6)$ at the long cap was 0.0058, close to the two-component prediction of @sec-blackbox. The rank lower score missed the inaccurate short runs of the other populations. Its single direction detects missing mass, not small errors of location or scale.

= Discussion <sec-discussion>

One simulated truth per dataset supports quantitative error bounds, subject to sharp information-theoretic limits. With evaluable densities, the bag scores give a bounded bracket for the mean TV over simulated datasets, with no normalizer and no moment assumption beyond the first. With only simulations and likelihood queries, no procedure can estimate the mean TV better than within $1\/8$ uniformly over models, and the two-item score is already optimal in that sense. At a fixed dataset under a moment bound, the bias of nonnegative honest scores cannot fall faster than $S^(-(r-1)\/r)$, and the bag score attains that order. For black-box samplers, two branches from the truth give a conservative audit of squared error without any mixing requirement.

For a Bayesian workflow @gelman2020workflow we draw the following practical conclusions. First, run ordinary SBC with data-dependent test quantities @modrak2025. If the density ratio is available, use it as a test quantity. Second, if the approximation has an evaluable density, report the lower and upper bag scores averaged over datasets, with confidence sequences from Lemma 1, and state the tolerance in advance. Keep the density of the target in an implementation that is independent of the approximation, because a shared bug makes the bracket collapse to zero. Third, for MCMC and other black-box samplers, the paired audit can justify a computational budget for a model class on average. Expect it to abstain when the posterior geometry makes short reference branches from a single point unreliable, as in the funnel. The rank lower score is free whenever SBC ranks are recorded, and it can turn an abstention into a documented failure when a mode is missed. Fourth, none of these statements refers to the dataset that will be analyzed. Posterior SBC @sailynoja2025posterior and primed priors @fazio2024primed move the simulation distribution toward the relevant region. The guarantees then hold for that distribution.

Our lower bounds are worst-case statements over unstructured models whose size grows with the budget. They rule out generic audits with uniform guarantees, not specialized audits that exploit smoothness, low dimension or conjugacy; constructing such structured audits with honest guarantees remains open. The rates of @sec-rates concern bias at a fixed number of evaluations per dataset. They do not settle the more relevant question of the total budget: a practitioner pays for simulated datasets, fits and density evaluations, and a larger bag reduces bias but leaves fewer datasets. The finite contest of @tab-lp shows that a smaller bias can cost more in variance than it gains. A minimax analysis that charges all of these costs, and compares with multilevel designs, is the next step. Finally, the Cascade evidence is retrospective, comes from one engine and four synthetic populations, and the lower tests were added after the results were known.

== Status of the proofs <sec-status>

We distinguish four levels of evidence (@tab-status). Mechanized Lean 4 proofs live in `pudding/lean/src/Foundations/QuantitativeSbc.lean` (Lean 4.37.0, commit `b3ae422`, 37 audited theorems under `Foundations.QuantitativeSbc`), rebuilt locally and audited via `Foundations/Audit.lean` with zero warnings, zero `sorry` or `native_decide`, and only standard axioms (`propext`, `Classical.choice`, `Quot.sound`). They formalize Proposition 4 (`rankLowerScore_gap`, `rankLowerScore_ge`), both directions of Proposition 5 on finite laws and the exact $K$-block hidden-bit transcript space (`prop5_upper`, `model2Law_eq_model1Law_of_injective`, `collision_prob_le`, `tv_model1_model2_le`, `prop5_lower_lecam`), universal nonnegativity of the Theorem 3 cone-certificate moments (`cone_moments_small`, `cone_moments_nonneg` for all $k >= 0$), and Appendix E's exact Fisher–Neyman sufficiency factorization, marginal law, LP weak duality, and kernel-verified rational contest separation (`contest_string_factorization`, `contest_marginal_law`, `contest_sufficiency_reduction`, `contest_nonneg_lower_bound`, `contest_signed_upper_bound`, `contest_signed_beats_nonneg`). Exact-arithmetic Python checks evaluate finite identities and inequalities in rational arithmetic; they confirm algebra and constants but do not prove general statements. Written proofs are given in the appendices; they cover all remaining theorems (including the continuous-space transfer and adaptive oracle bounds) and were checked line by line during drafting, not externally refereed. For the optional-stopping step we rely on Ville's inequality @ville1939. An AI-generated Lean formalization of this inequality exists @ville_lean_formal; we cite it only as a supporting check, and it does not cover our construction of the bets.

#figure(
  tab[#table(
    columns: (0.95fr, 0.95fr, 1.35fr, 1.15fr),
    align: (left, left, left, left),
    table.hline(),
    [Result], [Written proof], [Lean 4 (`pudding`)], [Exact-arithmetic check (`check_exact.py`, `lp_contest/check.py`)],
    table.hline(stroke: 0.5pt),
    [Proposition 1, Theorem 1], [@app-scores], [None], [Index law, $EE U_S$, $EE L_S$, ordering $0<=L<=U$ on random finite laws, $S <= 3$],
    [Remark 1, Proposition 2], [@app-scores; interval due to @melot2024gini], [None], [Unbiasedness; Gini–Hoover bounds and AUC identity],
    [Lemma 1], [@app-scores; standard @waudbysmith2024betting], [None], [None],
    [Theorem 2], [@app-limit], [None], [$D_A$, $D_B$; collision hazards by enumerating all balanced maps for $H <= 8$],
    [Corollary 1, parts 1–3], [@app-limit], [None], [Le Cam value $1\/8$],
    [Corollary 1, boundary $b = 2a - a^2$], [Not proved], [None], [None],
    [Theorem 3, upper bound], [@app-rates; von Bahr–Esseen], [None], [Figure 2 values],
    [Theorem 3, lower bound], [@app-rates], [Universal cone moments $forall k >= 0$ (`cone_moments_nonneg`)], [Certificate moments, constant $> 0.09817$, finite-$S$ values],
    [Remark 2, signed rates], [Not verified (provisional)], [None], [None],
    [Finite contest (@tab-lp)], [@app-lp (exact sufficiency factorization)], [Sufficiency, marginal law, LP duality & certified separation (`contest_signed_beats_nonneg`)], [Count law, primal feasibility and dual bound],
    [Theorem 4, Propositions 3–5], [@app-blackbox], [Prop. 4 (`rankLowerScore_gap`, `rankLowerScore_ge`); Prop. 5 finite upper & $K$-block Le Cam floor (`prop5_upper`, `prop5_lower_lecam`)], [Loss identity with ties, rank form, $L_eta$ identity, $abs(S_times) <= 1\/3$, branch identity on a 3-state chain, no-evaluator $1\/8$ gap],
    table.hline(),
  )],
  caption: [Status of each result.],
) <tab-status>

== Reproducibility

Run `make` in the paper directory. The target `check` runs `code/check_exact.py` and `code/lp_contest/check.py` with Python 3.14 and the standard library only. The target `replay` runs `code/replay.py` on the archived file `trials.csv.gz` (SHA-256 `8a66e673…dc8c3c`), which the script verifies before use; it takes about five seconds. The target `curves` writes the data for Figures 1 and 2 with NumPy and SciPy, and `analyze` draws all figures with R and ggplot2 from the CSV files in `results/`. The target `pdf` compiles this manuscript with Typst. `code/lp_contest/solve.py` recomputes the linear programs with SciPy 1.18; on our machine it reproduced the stored certificate byte for byte, but the exact check is authoritative. The evaluable-density study was rerun from its archived script with NumPy 2.5; the output, stored in `results/archive_m15/`, is identical to the archived record. The Cascade runs themselves were not repeated; they used commit `fdd737d` of the numenomics engine and a fixed root seed recorded in the archive.

#bibliography("references.bib", title: "References", style: "ieee")

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

= Proofs for Section 3 <app-scores>

*Proposition 1.* Generate the bag by applying a uniformly random permutation $sigma$ of ${0, ..., S}$ to $(theta_0, theta^((1)), ..., theta^((S)))$, so that the truth sits at $I = sigma(0)$ and the comparison draw $theta^((1))$ sits at $J = sigma(1)$. Conditional on $sigma$, the vector $z = (z_0, ..., z_S)$ has density $W(z_I)$ with respect to $Q^N$, because $theta_0$ has density $W$ with respect to $Q$ and the remaining $S$ draws are independent from $Q$. With respect to the product of counting measure on $sigma$ and $Q^N$ on $z$, the pair $(sigma, z)$ therefore has density $(N!)^(-1) W(z_(sigma(0)))$. Summing over all $N!$ permutations gives the bag density $overline(W) = N^(-1) sum_i W(z_i)$, which is positive almost surely since $P(W = 0) = 0$. Dividing shows that given $z$, the probability of a permutation $sigma$ depends only on $sigma(0)$, so $Prb(I = i | z) = W(z_i) \/ sum_j W(z_j) = f(z_i)\/sum_j f(z_j) = pi_i$ (as $Z$ cancels), and conditional on $(z, I = i)$ the remaining $S$ points are uniformly permuted. In particular, the ordered pair $(I, J)$ has conditional probability $pi_i \/ S$ for each $j != i$, whence $EE[g(theta_0) - g(theta^((1))) | z] = sum_i pi_i g(z_i) - sum_i (1 - pi_i) g(z_i)\/S = (N\/S) sum_i (pi_i - 1\/N) g(z_i)$.

*Theorem 1, part 1.* Let $cal(A) = {i : pi_i > 1\/N}$ and $cal(B)$ its complement, and put $u = sum_(i in cal(A)) (pi_i - 1\/N)$. Since the $pi_i$ sum to one, also $u = sum_(j in cal(B)) (1\/N - pi_j)$. Hence
$ sum_(i in cal(A), j in cal(B)) (pi_i - pi_j) = abs(cal(B)) u + abs(cal(A)) u = N u, $
so $U_S = (N\/S) u = S^(-1) sum_(cal(A) times cal(B)) (pi_i - pi_j)$. For $S >= 2$, if $f(z_i) > t_(i j) >= f(z_j)$, then $N (overline(f) - f(z_j)) = (f(z_i) - f(z_j)) + (N - 2)(t_(i j) - f(z_j)) > 0$ and $N (f(z_i) - overline(f)) = (f(z_i) - f(z_j)) + (N - 2)(f(z_i) - t_(i j)) > 0$, so $f(z_j) < overline(f) < f(z_i)$ and hence $i in cal(A)$ and $j in cal(B)$. Thus every pair in $L_S$ also appears in $U_S$, and its term is positive. This gives $0 <= L_S <= U_S$. Finally $u <= 1 - 1\/N$ whenever $cal(A)$ is nonempty (and $u = 0$ otherwise), so $U_S <= (N\/S)(1 - 1\/N) = 1$.

*Part 2.* By Proposition 1, $EE U_S = EE_(Q^N) [overline(W) U_S]$ where the expectation is over $N$ independent draws from $Q$ with weights $W_0, ..., W_S$. Since $pi_i = W_i \/ (N overline(W))$, we have $overline(W) (pi_i - 1\/N)_+ = N^(-1) (W_i - overline(W))_+$ and $overline(W) U_S = S^(-1) sum_i (W_i - overline(W))_+$. By exchangeability, $EE U_S = (N\/S) EE (W_0 - overline(W))_+$, and $W_0 - overline(W) = (S\/N)(W_0 - overline(W)_(1:S))$. This gives $EE U_S = EE (W_0 - overline(W)_(1:S))_+$. The random variable $W_0 - overline(W)_(1:S)$ has mean zero, so its positive part has expectation equal to half its absolute expectation. For the inequality, $x |-> (w - x)_+$ is convex, and Jensen's inequality conditional on $W_0$ gives $EE[(W_0 - overline(W)_(1:S))_+ | W_0] >= (W_0 - 1)_+$. Taking expectations gives $EE_Q (W - 1)_+ = delta$.

*Part 3.* Before shuffling, label the truth $theta_0$, the comparison draw $theta^((1))$ and the pilots $theta^((2)), ..., theta^((S))$. Let $M$ be the mean of $W$ over the pilots and $A = {W > M}$. Given the pilots, $EE[ind_A (theta_0) - ind_A (theta^((1)))] = P(A) - Q(A) = EE_Q [(W - 1) ind{W > M}]$. Conditioning on the bag instead, the truth and the comparison draw occupy positions $(i, j)$ with probability $pi_i \/ S$, and the pilots are the other positions, so the threshold is $t_(i j)$ on the scale of $f$. Hence the conditional expectation of the score given the bag is
$ 1/S sum_(i != j) pi_i (ind{f(z_i) > t_(i j)} - ind{f(z_j) > t_(i j)}). $
Grouping the two orders of each unordered pair gives $(pi_i - pi_j)(ind_i - ind_j)\/S$, which is nonzero only if exactly one of the two values exceeds the threshold. This is $L_S$. The pointwise inequality $(W - 1) ind{W > M} <= (W - 1)_+$ gives $EE L_S <= delta$.

*Part 4.* For real $w$ and $x$, $(w - x)_+ <= (w - 1)_+ + (1 - x)_+$, and $EE (1 - overline(W)_(1:S))_+ = 1/2 EE abs(overline(W)_(1:S) - 1)$ since the mean is one. For the lower score, $(W - 1)_+ - (W - 1) ind{W > M}$ vanishes unless $W$ lies between 1 and $M$, and then it is at most $abs(M - 1)$. The law of large numbers in $L^1$ holds because $W$ is integrable.

*Remark 1.* $EE_P (1 - 1\/W)_+ = EE_Q [W (1 - 1\/W)_+] = EE_Q (W - 1)_+ = delta$, using that $P$ has density $W$ with respect to $Q$ and gives no mass to ${W = 0}$.

*Proposition 2.* The lower bound is part 2 of Theorem 1 with $S = 1$. For the upper bound, $1/2 abs(w - w') = (w + w')\/2 - min(w, w')$, so $g = 1 - EE min(W, W')$. For nonnegative $w$ and $w'$, $min(w, w') >= min(1, w) min(1, w')$: if both are at least 1 the right side is 1, if one is below 1 the right side is at most that one, and if both are below 1 the product is at most each factor. Independence gives $EE min(W, W') >= (EE min(1, W))^2 = (1 - delta)^2$, and so $g <= 2 delta - delta^2$. For the AUC, $2 ind{w > w'} + ind{w = w'} = 1 + sgn(w - w')$, so $2 AUC - 1 = EE_(Q times.o Q)[W (1 + sgn(W - W'))] - 1 = EE[W sgn(W - W')]$. Exchanging $W$ and $W'$ and averaging gives $1/2 EE[(W - W') sgn(W - W')] = g$. The average over datasets follows from Jensen's inequality, because $x |-> 2x - x^2$ is concave on $[0,1]$. That every value in $[delta, 2delta - delta^2)$ is attained is Proposition 4.2 of @melot2024gini.

*Lemma 1.* Each factor is at least $1 - lambda >= 0$ because $X_j <= b$, and its conditional mean is $1 + lambda (u - EE[X_j | dots.c])\/(b - u) <= 1$. Hence $E_J$ is a nonnegative supermartingale with $E_0 = 1$, and Ville's inequality @ville1939 gives $Prb(sup_J E_J >= 1\/alpha) <= alpha$. The second product is the first applied to $-X_j in [-b, -ell]$ with level $-u$.

= Proofs for Section 4 <app-limit>

*Theorem 2, the values of $D$.* Fix a map $phi$ and a row $y$ with $k = abs(phi^(-1)(y))$ preimages. The predictive mass of the row is $(c + k d)\/H$, and the posterior puts mass $c\/(c + k d)$ on the common value and $d\/(c + k d)$ on each preimage. Since $Q_y$ is the prior, the density ratio is $1\/(c + k d)$ on the common value, $H\/(c + k d)$ on each preimage and $0$ elsewhere. In model A every row has $k = 1$, and $c + d = 1$, so
$ delta_y = 1/2 [0 + (d - d\/H) + (H - 1) d \/ H] = d (1 - 1/H). $
In model B, a row outside the image ($k = 0$) has posterior mass one on the common value and $delta_y = d$. A row in the image has $k = s$. Put $z = c + s d = 1 + d(s - 1)$ and note $1 < z <= s <= H$. Then $P_y (kappa) = c\/z < c = Q_y (kappa)$, $P_y (ell) = d\/z >= d\/H = Q_y (ell)$ on the $s$ preimages, and $P_y (ell) = 0 < d\/H$ on the other $H - s$ special values, so
$ delta_y = sum_(ell in phi^(-1)(y)) (P_y (ell) - Q_y (ell)) = s (d/z - d/H). $
There are $H\/s$ image rows of predictive mass $z\/H$ (total mass $z\/s$) and $H - H\/s$ other rows of mass $c\/H$ (total mass $c(1 - 1\/s)$). Hence
$ D_B = z/s dot s (d/z - d/H) + c (1 - 1/s) dot d = d (1 - z/H) + c d (1 - 1/s), $
which is @tables. Neither value depends on which bijection or balanced map is used.

*Theorem 2, the transcripts.* Given any adaptive randomized procedure $cal(P)$ using at most $T$ requests, define a modified procedure $cal(P)'$ that runs $cal(P)$ with the same internal randomness (including any free draws from the known $Q_y = p(theta)$), forwards every joint simulation and forward-image query unchanged, and replaces every point query $(theta, y)$ by a forward-image query at $theta$, evaluating the returned function at $y$ to feed $cal(P)$. Then $cal(P)'$ uses at most $T$ requests (simulations and forward-image queries only), and the transcript of $cal(P)$ is a deterministic function of the transcript of $cal(P)'$. By the data-processing inequality for TV distance, it suffices to bound the transcript TV of $cal(P)'$.

Under $cal(P)'$, let $U$ collect all internal randomness, independent of $phi$. The likelihood of the common value $kappa$ is uniform and known, so queries at $kappa$ reveal nothing about $phi$, and simulations drawing $theta = kappa$ produce $y ~ "Unif"{1, ..., H}$ independently of $phi$ under both models. A forward-image query at a special value $ell$ returns $phi(ell)$, and a simulation drawing a special value $ell$ returns $(ell, phi(ell))$. Thus each request reveals the image of at most one new special value, and if $S_(t-1)$ is the set of special values revealed before request $t$, then $j = abs(S_(t-1)) <= t - 1$.

Let $H_(t-1)$ be the history $(U, R_1, ..., R_(t-1))$ up to step $t - 1$, and let $E_(t-1)$ be the event that the $j$ revealed images ${phi(ell) : ell in S_(t-1)}$ are distinct. By induction on $t$, the probability of any history $H_(t-1)$ given $phi$ equals $ind{phi "is consistent with" S_(t-1)}$ times a factor that does not depend on $phi$: at each step, the choice of request is a deterministic function of $H_(t-1)$, common-value draws and repeated queries do not depend on $phi$, and revealing a new special value restricts $phi$ to maps matching the observed image. Hence, conditional on $H_(t-1)$ on the event $E_(t-1)$, the map $phi$ is uniform over all bijections (under A) or balanced $s$-to-1 maps (under B) consistent with the $j$ revealed pairs. For $E_(t-1)$ to have positive probability under B we must have $j <= H\/s$. When $j <= H\/s$, under A the image of a new special value $ell in.not S_(t-1)$ is uniform over the $H - j$ unused rows. Under B, each of the $j$ used rows has $s - 1$ preimages left among the $H - j$ unrevealed values. By exchangeability of these values, $ell$ maps to a given used row with probability $(s - 1)\/(H - j)$, so it hits a used row with probability $j(s - 1)\/(H - j)$ (which equals $1$ when $j = H\/s$). Any permutation of the unused rows preserves the set of consistent maps, so conditional on not hitting a used row, $phi(ell)$ is uniform over the $H - j$ unused rows. We verified both facts by enumerating all balanced maps for $H <= 8$.

Couple the transcripts of $cal(P)'$ under A and B step by step, sharing $U$ and the simulated parameter draws (and the uniform row whenever $theta = kappa$). Before the first collision under B, the two histories agree and $E_(t-1)$ holds (since A produces distinct images), so $j <= min(t - 1, H\/s)$. Whenever a new special value is revealed, draw its image under B; if it does not hit a used row, assign the same image under A (which has the exact conditional law under A), and otherwise let the two runs continue independently. Let $tau$ be the first step $t in {1, ..., T}$ at which a collision occurs under B ($tau = oo$ if none). Then the transcripts agree unless $tau <= T$, so their TV distance is at most
$ Prb(tau <= T) &= sum_(t = 1)^T EE[ind{tau > t - 1} Prb(tau = t | H_(t-1))] <= sum_(t = 1)^T ((t-1)(s-1))/(H - t + 1) \
  &<= ((s-1))/(H - T) sum_(t=1)^T (t - 1) = ((s-1) T (T-1))/(2(H - T)). $
(When $T > H\/s$, the term at $t = H\/s + 1$ already equals $1$, so the sum exceeds $1$ and bounds TV trivially.)

*Corollary 1, part 1.* Take $d = a$, so that $D_A <= a$. Since $D_B -> 2a - a^2 > b$ as $s -> oo$ and $H\/s -> oo$, we can choose $s$ and then $H$ such that $D_B >= b$ and @collision is at most $epsilon$. For any test $psi$ with values in ${0, 1}$, the averages over random maps satisfy $EE_A psi + EE_B (1 - psi) >= 1 - epsilon$ by the definition of TV distance. Since $EE_A psi$ is the average of the type I error over bijections and $EE_B (1 - psi)$ the average of the type II error over balanced maps, there are fixed maps whose error sum is at least $1 - epsilon$.

*Part 2.* By Proposition 2, $D <= a$ implies $EE U_1 <= 2D - D^2 <= 2a - a^2$, and $D >= b$ implies $EE U_1 >= b$. The scores lie in $[0,1]$ and are independent across datasets, so Hoeffding's inequality bounds each error by $exp(-2 J (b - 2a + a^2)^2\/4)$. Each dataset uses one simulation and two point queries.

*Part 3.* Let $hat(D)$ be any estimator. Since $abs(hat(D) - D_A) + abs(hat(D) - D_B) >= D_B - D_A$, Le Cam's two-point argument @tsybakov2009introduction gives $EE_A abs(hat(D) - D_A) + EE_B abs(hat(D) - D_B) >= (D_B - D_A)(1 - epsilon)$, where $epsilon$ bounds @collision. The left side is an average over maps, so some fixed map has risk at least $(D_B - D_A)(1 - epsilon)\/2$. With $d = 1\/2$ this tends to $(2d - d^2 - d)\/2 = 1\/8$. For the upper bound, $g_Y - delta_Y in [0, delta_Y - delta_Y^2] subset [0, 1\/4]$ by Proposition 2, so $abs(EE U_1 - 1\/8 - D) <= 1\/8$. The mean of $J$ independent scores in $[0,1]$ has standard deviation at most $1\/(2 sqrt(J))$, and clipping to $[0,1]$ does not increase the error because $D in [0,1]$.

= Proof of Theorem 3 <app-rates>

*Upper bound.* By part 4 of Theorem 1 and Lyapunov's inequality, $EE U_S - delta <= 1/2 (EE abs(overline(W)_(1:S) - 1)^r)^(1\/r)$. The von Bahr–Esseen inequality @vonbahr1965inequalities for independent centered summands and $1 <= r <= 2$ gives $EE abs(sum_(i <= S) (W_i - 1))^r <= 2 S EE abs(W - 1)^r$. For $w >= 0$, $abs(w - 1)^r <= max(w, 1)^r <= w^r + 1$, so $EE abs(W - 1)^r <= C + 1 <= 2C$. Together, $EE abs(overline(W)_(1:S) - 1)^r <= 4 C S^(1 - r)$, which gives the stated bound.

*Lower bound, the family.* Fix $S >= 2$, put $m = S + 1$, $c_0 = ((C - 1)\/4)^(1\/r)$, $H = c_0 S^(1\/r)$ and $d = H\/(S + H)$. Let $Q$ be uniform on $[0, 1)$. The ratio is $f = 0$ on $[0, d)$. Divide $[d, 1)$ into $M$ cells of equal length. For a set $Gamma$ of $p M$ cells, let $f = 1 + H$ on the cells in $Gamma$ and $f = 1$ on the others. Then $Z = (1 - d)(1 + H p)$ and
$ Z delta = d Z + (1 - d)(1 - p)(Z - 1)_+ , quad EE_Q W^r = (1 - d) Z^(-r) {(1 - p) + p (1 + H)^r}, $ <family>
because on the high cells $W = (1 + H)\/Z >= 1$. Both quantities depend on $p$ only. We use the parameter $y >= 0$ with $p = y\/(S - 1 + y)$, so that $Z = 1$ exactly at $y = 1$.

*Tilting.* Consider any procedure with $S$ evaluations and score $T in [0, B_T]$. Let $overline(EE)_p$ denote expectation with $Gamma$ drawn uniformly among sets of size $p M$. Honesty and the bias bound hold for every $Gamma$, so $delta <= overline(EE)_p T <= delta + e$, where $e$ is the worst-case bias over the class. Since $P$ has density $(1 - d) f \/ Z$ with respect to the uniform law on $[d, 1)$,
$ Z overline(EE)_p T = (1 - d) EE[(1 + H xi_0) T], $
where on the right the truth is replaced by a uniform point $theta_0$ on $[d, 1)$ and $xi_0$ is the indicator that its cell lies in $Gamma$. Let $U$ denote all internal randomness of the procedure, independent of $(theta_0, Gamma)$, and let $(b_1, ..., b_M)$ be a uniformly random permutation of $p M$ ones and $(1 - p) M$ zeros, independent of $(U, theta_0)$. We realize the tilted experiment lazily: assign bit $b_1$ to the cell containing $theta_0$ (so $xi_0 = b_1$ and $f(theta_0) = 1 + H b_1$), and as the procedure makes its $S$ adaptive queries, return $0$ on $[0, d)$, return the cached value on any previously visited cell, and assign the next unused bit $b_r$ whenever a new cell is entered. By exchangeability of the $M$ cells under a uniformly random $Gamma$, this lazy simulation has the exact same joint law of $(U, theta_0, T)$ as drawing $Gamma$ first. Because at most $m = S + 1$ cells are visited, $T$ is a deterministic function of $(U, theta_0, b_1, ..., b_m)$, and the law of $(U, theta_0)$ does not depend on $p$. Setting $tau(b) = EE[T | (b_1, ..., b_m) = b]$ therefore gives $tau(b) in [0, B_T]$ independent of $p$, with $Z overline(EE)_p T = (1 - d) EE[(1 + H b_1) tau(b_1, ..., b_m)]$.

*Independent bits.* Drawing $m$ cell indices uniformly with replacement from ${1, ..., M}$, the draws are distinct with probability at least $1 - m(m-1)\/(2M)$. Conditional on distinctness, their indicators in $Gamma$ have the exact law of $(b_1, ..., b_m)$ without replacement, whereas unconditionally they are independent $"Bernoulli"(p)$ bits. Coupling the two laws to agree on the distinctness event yields
$ abs(Z overline(EE)_p T - Phi(p)) <= (1 - d)(1 + H) B_T m^2 \/ (2M), $
where
$ Phi(p) = (1 - d) sum_(b in {0,1}^m) p^(abs(b)) (1 - p)^(m - abs(b)) (1 + H b_1) tau(b). $
With $p = y\/(S - 1 + y)$ and $kappa(y) = (1 + y\/(S - 1))^m$,
$ kappa(y) Phi(p) = sum_b (1 - d)(1 + H b_1) tau(b) (S - 1)^(-abs(b)) y^(abs(b)) = sum_(k=0)^m alpha_k y^k, quad alpha_k >= 0. $
The coefficients are nonnegative because $tau$ is.

*Certificate.* Take the nodes $y = (0, 3\/5, 1, 7\/5, 2)$ and integer weights $w = (884, -3875, 5082, -2375, 284)$. The power moments $sum_i w_i y_i^k$ are $0, 0, 168, 0, 0$ for $k = 0, ..., 4$ and $27384\/25$ for $k = 5$. For $k >= 6$ the last term dominates the two negative ones: $284 dot 2^k > 3875 (3\/5)^k + 2375 (7\/5)^k$ holds at $k = 6$, and the ratio of the right side to $2^k$ decreases in $k$. So all moments are nonnegative, and $sum_i w_i kappa(y_i) Phi(p_i) = sum_k alpha_k sum_i w_i y_i^k >= 0$. Put $Psi_i = kappa(y_i) Z_i delta_i$. At nodes with $w_i > 0$ use $Z_i overline(EE)_(p_i) T <= Z_i (delta_i + e)$, and at nodes with $w_i < 0$ use $Z_i overline(EE)_(p_i) T >= Z_i delta_i$. Choosing $M$ as a multiple of the denominators of the $p_i$ and letting $M -> oo$ removes the coupling error, and we obtain
$ e >= e_S^"cert" = (- sum_i w_i Psi_i)/(sum_(i: w_i > 0) w_i kappa(y_i) Z_i). $
This requires the five instances to lie in $cal(M)_(r, C)$. The exact values of $e_S^"cert"$ for $r = 2$, $C = 2$ and $S = 64, 256, 1024, 4096$ are $0.0890 d$, $0.0940 d$, $0.0962 d$ and $0.0972 d$ (`check_exact.py`), and @fig-rates plots them for $r = 3\/2$ and $r = 2$.

*Limit.* As $S -> oo$, $kappa(y) -> e^y$. From $1 - d = S\/(S + H)$ we get $Z - 1 = d (S y \/(S - 1 + y) - 1)$, so $Z -> 1$ and $(Z - 1)\/d -> y - 1$. By @family, $Z delta \/ d -> 1 + (y - 1)_+ = max(1, y)$. Moreover $p (1 + H)^r -> y c_0^r$, so $EE_Q W^r -> 1 + y c_0^r <= 1 + (C - 1)\/2 < C$ at every node, and the instances lie in the class for all large $S$. Hence
$ liminf_(S -> oo) e_S / d >= (- sum_i w_i e^(y_i) max(1, y_i))/(sum_(i : w_i > 0) w_i e^(y_i)) > 0.09817, $
where the last inequality is checked in exact rational arithmetic with Taylor bounds for the exponentials. Finally $d S^((r - 1)\/r) = c_0 S \/ (S + c_0 S^(1\/r)) -> c_0$.

= Proofs for Section 6 <app-blackbox>

*Theorem 4.* By conditional independence, $EE[(A - a)(B - a) | y, O, theta_0] = (m(theta_0) - a)^2$. By @frozen, $theta_0 ~ P$ given $(y, O)$, so the expectation is $EE_P (m - a)^2 = (EE_P m - a)^2 + Var_P (m) = (P h - a)^2 + Var_P (m)$. For the sufficient condition, if $A = sum_t omega_t h(theta_t)$ along a chain with $P$-invariant kernel $K$ started at $theta_0$, with weights $omega_t$ summing to one and fixed given $(y, O)$, then $m = sum_t omega_t K^t h$ and $EE_P m = sum_t omega_t EE_P K^t h = P h$ by invariance.

*Proposition 3, part 1.* Put $u_i = F(x_i)$, $u_0 = 0$ and $u_(N+1) = 1$. Since $F$ is continuous, $integral (G - F)^2 dif F = integral_0^1 (G(F^(-1)(t)) - t)^2 dif t$, and $G(F^(-1)(t)) = i\/N$ for $t in [u_i, u_(i+1))$. Ties give empty intervals. Hence
$ cal(R) = 1/3 sum_(i=0)^N [(u_(i+1) - i/N)^3 - (u_i - i/N)^3]. $
The terms at $u_0$ and $u_(N+1)$ vanish. Collecting the two terms that contain $u_k$ for $1 <= k <= N$ and writing $v = u_k - a_k$ gives $1/3 [(v + 1\/(2N))^3 - (v - 1\/(2N))^3] = v^2\/N + 1\/(12 N^3)$. Summing over $k$ proves the claim.

*Part 2.* Theorem 4 at each threshold, with $h_i = ind{theta <= x_i}$ and $P h_i = F(x_i)$, gives the expectation. For the bound, define for a nondecreasing vector $A in [0,1]^N$ the vector $v(A) in RR^(N+1)$ with entries $(A_i - a_i)\/sqrt(N)$ and a last entry $1\/(sqrt(12) N)$. Then $S_times = chevron.l v(A), v(B) chevron.r$, and $norm(v(A))^2$ equals the loss of part 1 with $u_i = A_i$. The squared norm is a sum of squares of affine functions of $A$ and therefore convex. A nondecreasing vector in $[0,1]^N$ is a convex combination of the step vectors $(0, ..., 0, 1, ..., 1)$, so the maximum is attained at a step vector with $j$ zeros, where $norm(v)^2 = 1\/12 + (j\/N - 1\/2)^2 <= 1\/3$. The Cauchy–Schwarz inequality gives $abs(S_times) <= 1\/3$.

*Proposition 4.* With $H_i in {0, 1}$ and a step at the rank, the representation $S_1 = 1\/12 + (R\/N - 1\/2)^2$ is the computation just made. Taking $A_i = B_i = H_i$ in Theorem 4 gives $EE[S_1 | y, O] = cal(R) + N^(-1) sum_i F(x_i)(1 - F(x_i))$. For a direction vector $d_i$ fixed given $(y, O)$,
$ EE[1/(12N^2) + 1/N sum_i {2 d_i (H_i - a_i) - d_i^2}] = cal(R) - 1/N sum_i (F(x_i) - a_i - d_i)^2, $
because $(p - a)^2 - (p - a - d)^2 = 2 d (p - a) - d^2$. Take $d_i = eta (1\/2 - a_i)$. Using $H_i^2 = H_i$, $2(1\/2 - a_i)(H_i - a_i) = (H_i - a_i)^2 - a_i (1 - a_i)$. With $c_N = 1\/(12 N^2)$ we have $N^(-1) sum_i a_i (1 - a_i) = 1\/6 + c_N$ and $N^(-1) sum_i (1\/2 - a_i)^2 = 1\/12 - c_N$. Substituting,
$ c_N + eta (S_1 - c_N - 1/6 - c_N) - eta^2 (1/12 - c_N) = eta (S_1 - (2 + eta)/12) + (1 - eta)^2 c_N = L_eta. $
Since $S_1 >= 1\/12$, for $eta >= 0$ we get $L_eta >= eta (1\/12 - (2 + eta)\/12) = -eta(1 + eta)\/12$.

*Proposition 5.* For part 1, Proposition 4 gives $EE[S_1 | y, O] - cal(R) = N^(-1) sum_i F(x_i)(1 - F(x_i)) in [0, 1\/4]$, so $abs(EE S_1 - 1\/8 - EE cal(R)) <= 1\/8$. Since $S_1 in [1\/12, 1\/3]$ has range $1\/4$, its variance is at most $(1\/4)^2 \/ 4 = 1\/64$, so the mean $overline(S)_1$ of $J$ independent copies satisfies $EE abs(overline(S)_1 - EE S_1) <= 1\/(8 sqrt(J))$. Because $cal(R) = norm(v(F(x)))^2 in [0, 1\/3]$ by Proposition 3, clipping $overline(S)_1 - 1\/8$ to $[0, 1\/3]$ cannot increase the error, giving $EE abs(hat(R) - EE cal(R)) <= 1\/8 + 1\/(8 sqrt(J))$.

For part 2, fix $K >= 1$, let $theta ~ "Unif"(0, 1)$, let the data be $y = (k, b)$ with $k ~ "Unif"{1, ..., K}$ independent of $theta$ and $b in {0, 1}$, and let the production sampler always return the single point $x_1 = 1\/2$ ($N = 1$, $a_1 = 1\/2$). In model 1, $b ~ "Bernoulli"(1\/2)$ independently of $(theta, k)$, so $P_y = "Unif"(0, 1)$, $F_y (1\/2) = 1\/2$, and $cal(R)_y = 1\/12$ by Proposition 3. In model 2, draw independent fair bits $s_1, ..., s_K in {0, 1}$ once and freeze them, and set $b = ind{theta > 1\/2} plus.o s_k$ (addition modulo 2). For every $y = (k, b)$, $P_y$ is uniform on $(0, 1\/2)$ or $(1\/2, 1)$, so $F_y (1\/2) in {0, 1}$ and $cal(R)_y = 1\/12 + (1\/2)^2 = 1\/3$ for every fixed bit table. Since $O$ is constant, the auditor sees only $(theta_0^((j)), k^((j)), b^((j)))$ for $j = 1, ..., J$. Conditional on the event that $k^((1)), ..., k^((J))$ are distinct, the hidden bits $s_(k^((1))), ..., s_(k^((J)))$ are independent fair bits independent of the truths, so the $b^((j))$ are independent fair bits independent of the truths, identical in law to model 1. The probability of a block repeat is at most $J(J - 1)\/(2K)$, so the TV distance between the $J$-sample transcript laws under model 1 and model 2 (averaged over $s_1, ..., s_K$) is at most $J(J - 1)\/(2K)$. By Le Cam's two-point bound @tsybakov2009introduction, every estimator $hat(R)$ has worst-case error at least $(1\/3 - 1\/12)(1 - J(J - 1)\/(2K))\/2 = (1\/8)(1 - J(J - 1)\/(2K))$. Letting $K -> oo$ gives $sup EE abs(hat(R) - EE cal(R)) >= 1\/8$.

= The finite contest <app-lp>

Let $Q$ be uniform on 6,800 labels, of which a known set of 400 has ratio 0. Among the other $J = 6400$ labels, an unknown set $Gamma$ of $k$ labels has ratio $5$ and the rest ratio 1, with $k in {0, ..., 200}$. The procedure sees the truth $theta_0$ with its ratio and evaluates 64 further labels adaptively. Any evaluation in the zero set or at a previously seen label returns a known value, so a procedure can simulate it from memory and spend the unused query on an arbitrary unrevealed nonzero label at the end, ignoring the answer. We may therefore assume that the procedure always observes $m = 65$ distinct nonzero labels: the truth followed by 64 distinct new nonzero labels, with high-label indicators $(B_0, B_1, ..., B_(64)) in {0, 1}^m$ and sum $B = sum_(i=0)^(64) B_i$.

Draw $Gamma$ uniformly among all $binom(J, k)$ subsets of size $k$. Under this prior, $Prb(B_0 = 1 | k) = 5k\/(J + 4k)$ and $Prb(B_0 = 0 | k) = (J - k)\/(J + 4k)$, and conditional on $B_0$ the truth $theta_0$ is uniform on ${1, ..., J}$ while the remaining $J - 1$ labels contain $k - B_0$ uniformly random high labels. By the lazy-revelation argument of @app-rates, conditional on $(U, theta_0, B_0)$ (where $U$ is the procedure's internal randomness), the indicators $(B_1, ..., B_(64))$ are drawn without replacement from $k - B_0$ ones among $J - 1$ entries, independently of $(U, theta_0)$. For any bit string $(b_0, b_1, ..., b_(64)) in {0, 1}^m$ with sum $b$, multiplying $Prb(B_0 = b_0 | k)$ by the probability of the ordered sequence $(b_1, ..., b_(64))$ and cancelling factorials gives
$ Prb(B_0 = b_0, ..., B_(64) = b_(64) | k) = (1 + 4 b_0) dot (J)/(J + 4k) dot (k! (J - k)! (J - m)!)/((k - b)! (J - k - m + b)! J!). $
Summing over the $binom(m - 1, b - 1)$ strings with $b_0 = 1$ and $binom(m - 1, b)$ strings with $b_0 = 0$ yields the marginal law
$ Prb(B = b | k) = (binom(k, b) binom(J - k, m - b))/binom(J, m) dot (J (m + 4 b))/(m (J + 4 k)). $
Dividing the two displays shows that $Prb(B_0 = b_0, ..., B_(64) = b_(64) | B = b, k) = (1 + 4 b_0) \/ [binom(m, b) (m + 4 b)\/m]$, which does not depend on $k$. Since $(U, theta_0)$ is independent of $k$ and each adaptive query is a deterministic function of $(U, theta_0)$ and the preceding bits, the entire transcript given $B = b$ has a law independent of $k$. Thus $B$ is an exact sufficient statistic for $k$: for any score $T in [t_"min", 1]$, $t_b = EE_k [T | B = b] in [t_"min", 1]$ does not depend on $k$ and satisfies $EE_k T = sum_b Prb(B = b | k) t_b$. Conversely, sampling 64 distinct fresh nonzero labels uniformly without replacement achieves the exact law $Prb(B = b | k)$ for every fixed high set $Gamma$ of size $k$. The checker verifies the law of $B$ against direct enumeration over the type of the truth for every $k$ and $b$. The optimal worst-case bias therefore solves the linear program
$ min e quad "subject to" quad 0 <= sum_b Prb(B = b | k) t_b - delta_k <= e, quad k = 0, ..., 200, quad t_b in [t_"min", 1], $
with $t_"min" = 0$ or $-1$. For signed weights $w_k$ on the constraints with $sum_k (w_k)_+ > 0$, $(sum_b min(t_"min" (p^top w)_b, (p^top w)_b) - w^top delta) \/ sum_k (w_k)_+$ is a lower bound on the optimal value. The stored certificate gives a primal table, mixed with the constant 1 at weight $10^(-8)$, and a dual vector. The checker verifies all primal constraints and the dual bound in exact rational arithmetic.
