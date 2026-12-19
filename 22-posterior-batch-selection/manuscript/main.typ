#import "../../shared/typst/paper.typ": *
#import "macros.typ": *

#show: paper.with(
  title: "Minimax Posterior Batch Selection under Reverse KL via Projected Log-Weight Deletion",
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working preprint",
  date: "December 2026",
  abstract: [
    Suppose we draw $m + k$ fresh proposals from an approximation $Q$ to a posterior $P$, evaluate the unnormalized log weights $log(dif P slash dif Q) + C$ up to an unknown shift $C$, and select $m$ of the proposals to form a batch that behaves like $m$ independent draws from $P$.
    We measure error by the total variation distance between the joint law of the ordered batch and $P^(⊗ m)$, averaged over fresh pools, under a bound on the reverse Kullback--Leibler divergence $D = KL(Q ∥ P)$ of the proposal from the target.
    We study projected log-weight deletion, which splits the pool into $k$ balanced groups, deletes one index per group with probabilities given by the Euclidean projection of the negative log weights onto the probability simplex, and shuffles the $m$ survivors.
    The rule requires neither $D$ nor the normalizing constant and runs in $O((m + k) log(2 + m slash k))$ operations.
    For every pair with $D < infinity$, its joint error is at most $(m + 1)(m + 2) D slash 2$ with one spare and at most $D (sum_j l_j^2 + 3 m + 2 k) slash 2$ with $k$ balanced spares.
    For every $1 <= k <= m$, its joint error stays within $12 m D$ of the best selector that knows both $P$ and $Q$, and with one spare no selector without the normalizing constant can improve the order $m D$ uniformly.
    In contrast, VAROPT and distinct product-weight resampling can incur error of order $sqrt(D)$ on the same inputs, and with one spare priority sampling loses a factor approaching two.
    As $r = k slash m$ and $s = sqrt(m epsilon)$ vanish, the worst-case risk follows an explicit transition curve $F(r, s)$: projected deletion matches it unconditionally up to a factor at most $sqrt(e slash 2)$, and attains the exact curve if we supply a symmetric-event variance bound from our companion paper.
    In a Bayesian logistic regression with Laplace proposals, exact quadrature and Rao--Blackwellized Monte Carlo estimates show both regimes: at $N = 5000$, projected deletion cuts batch error more than twelvefold under a non-vacuous guarantee; at $N = 50$, the bound is vacuous and small-spare selection cannot repair a crude Laplace fit.
  ],
  keywords: ("importance resampling", "reverse KL divergence", "total variation", "minimax selection", "simplex projection", "posterior sampling"),
  bib-path: "/22-posterior-batch-selection/manuscript/references.bib",
)

#set math.equation(supplement: none)
#show ref: it => {
  let el = it.element
  if el != none and el.func() == math.equation {
    link(el.location(), numbering(el.numbering, ..counter(math.equation).at(el.location())))
  } else { it }
}

= Introduction <sec-intro>

Variational inference, Laplace fits, and other fast approximations produce a proposal distribution $Q$ from which we can draw cheaply. When we can evaluate the unnormalized posterior density, importance weights $W prop dif P slash dif Q$ correct $Q$ toward $P$, up to an unknown normalizing constant. Diagnostics such as Pareto-smoothed importance sampling inspect the upper tail of these weights to judge whether weighted expectations can be trusted @vehtari2024pareto @yao2018evaluating.

Many stages of a Bayesian workflow need unweighted draws rather than weights. Simulation-based calibration places a simulated parameter among $m$ posterior draws to compute rank statistics. Posterior predictive checks and downstream tests consume a batch of $m$ draws as if they were independent replicates from $P$. Sampling importance resampling @smith1992sampling @gordon1993novel turns weighted proposals into a batch of draws, and several resampling designs reduce Monte Carlo variance @douc2005comparison @gerber2019negative. None of these rules returns $m$ draws whose joint law is exactly $P^(⊗ m)$ from a finite pool. We ask how close the joint law of a selected batch can get to $P^(⊗ m)$ when the pool holds $m + k$ fresh proposals.

We measure error by the total variation (TV) distance between the joint law of the ordered $m$-batch and $P^(⊗ m)$, averaged over fresh pools and internal randomness. Whole-batch TV controls every event of the batch at once, including joint events such as several rank statistics landing in the same extreme bin. The selector sees the $m + k$ proposals and their shifted log weights $ell_i = log(dif P slash dif Q)(Y_i) + C$ for an unknown constant $C$. We control proposal quality through the reverse Kullback--Leibler divergence $D = KL(Q ∥ P) = EE_Q log(dif Q slash dif P)$ of the proposal from the target. Variational inference directly minimizes this divergence @minka2005divergence @dhaka2021challenges. The direction matters: importance-sampling sample complexity @chatterjee2018sample and single-output approximate rejection sampling @block2023sample constrain the forward divergence $KL(P ∥ Q)$ or $D_f (P ∥ Q)$ of the target from the proposal, which can be infinite even when $KL(Q ∥ P)$ is small.

== Contributions

We propose and analyze _projected log-weight deletion_ (Algorithm 1). Given $m + k$ proposals with $1 <= k <= m$, the rule partitions the pool deterministically into $k$ disjoint groups whose retained counts $l_j$ sum to $m$ and differ by at most one. Inside each group of size $n_j = l_j + 1$, it deletes one index with probabilities $p_i = (t - ell_i)_+$ where $t$ is the unique threshold making $sum_i p_i = 1$, and returns the $m$ survivors in uniformly random order. The vector $p$ is the Euclidean projection of $-ell$ onto the probability simplex @wang2013projection @martins2016sparsemax. Because adding a constant to $ell$ shifts $t$ by the same amount, the rule needs neither the normalizing constant nor an estimate of $D$, and it runs in $O((m + k) log(2 + m slash k))$ operations.

Theorem 1 gives an unconditional finite-sample bound: with one spare ($k = 1$), projected deletion achieves joint TV at most $(m + 1)(m + 2) D slash 2$ for every equivalent pair $(P, Q)$ with $D < infinity$, without bounded weights or finite weight variance. When the essential range of $log(dif P slash dif Q)$ has width at most $1 slash m$, the bound tightens to $m D$. With $k$ balanced spares, the bound becomes $D (sum_j l_j^2 + 3 m + 2 k) slash 2$, scaling like $m^2 D slash (2 k)$.

Propositions 1 and 2 separate projected deletion from classical unequal-probability designs. On an explicit two-cell benchmark at $m = 256$ and $k = 1$, Theorem 1's worst-case bound beats the actual error of priority sampling @duffield2007priority by a factor above $1.61$, and on the same input projected deletion has TV error more than $208$ times smaller. As $m^3 epsilon -> 0$ with one spare, the worst-case risk of priority sampling is asymptotic to $m(m + 1) epsilon$, losing a factor of $2 m slash (m + 2) -> 2$ relative to projected deletion (Proposition 2). Both VAROPT @cohen2011varopt and distinct product-weight resampling @thams2023testing can incur joint TV of order $sqrt(D)$ on the same two-cell family where projected deletion achieves $m D$. Raising the weights in a group of size $n$ to the power $1 slash (1 - 1 slash n)$ before applying VAROPT closes this gap up to $6(m + k) D$ (Proposition 1, part 3).

Theorems 2 and 3 compare projected deletion to an _informed_ selector that knows both $P$ and $Q$ as well as the normalizing constant. For every $1 <= k <= m$ and every pair with $D < infinity$, projected deletion stays within an additive $12 m D$ of the optimal informed risk $R_star$ (Theorem 2). With one spare and $m epsilon <= 2^(-15)$, no selector without the normalizing constant can improve the order $m epsilon$ uniformly: worst-case regret is at least $m epsilon slash 32$ (Theorem 3).

Theorem 4 characterizes the vanishing-budget worst-case transition in $r = k slash m$ and $s = sqrt(m epsilon)$ for $0 < r, s <= 1 slash 4$. Over any binary-rich class with $D <= epsilon$, the minimax risk is at least $(1 - 2 r - s) F(r, s)$ for the explicit curve $F(r, s) = max_(lambda >= 0) e^(-lambda)(s sqrt(2 lambda) - r lambda)$, while projected deletion satisfies the direct bound $U(r, s) + (235 slash 24) s^2$ with $U(r, s) = (sqrt(r^2 + 2 s^2) - r) slash 2$. Because $F <= U <= sqrt(e slash 2) thin F$ with $U slash F -> 1$ as $r slash s -> infinity$, projected deletion is minimax-optimal up to at most $sqrt(e slash 2) approx 1.166$ unconditionally and exact when $s slash r -> 0$. Importing a symmetric-event variance lemma from our companion paper @scholz2026pinsker tightens $U(r, s)$ to $F(r, s) + 10 s^2$.

Theorems 1--3, Propositions 1--2, the minimax lower bound of Theorem 4, and the direct upper bound $U(r, s)$ of Theorem 4 are self-contained and do not depend on Lebedev's hypergraph preprint @lebedev2026sum. Only the $sqrt(e slash 2)$ refinement from $U(r, s)$ to $F(r, s)$ in Theorem 4, part 3, relies on the symmetric-event variance bound proved in @scholz2026pinsker from Theorem 1.1 of @lebedev2026sum.

We pair the theory with exact 60-digit two-cell evaluations, transition plots, and a two-dimensional Bayesian logistic regression using Laplace proposals. Exact 2D Gauss--Hermite quadrature and Rao--Blackwellized joint densities let us estimate whole-batch TV directly across sample sizes $N in {50, 200, 1000, 5000}$, showing both where the small-divergence theory works well ($N = 5000$) and where it signals that a better proposal is needed ($N = 50$).

== Outline

@sec-setting defines the selection model, fixes the reverse-KL convention, and surveys related work. @sec-method presents projected deletion and states Theorems 1--4 and Propositions 1--2, together with a brief contrast against fixed-budget, bounded-ratio, and other divergence regimes. @sec-numerics reports the exact two-cell comparison, the transition curves, and the Bayesian logistic regression experiment. @sec-discussion discusses practical requirements, scope limits, the status of the proofs, and open problems. @sec-repro summarizes the code. @app-deletion, @app-informed, and @app-transition contain the complete proofs.

= Setting and related work <sec-setting>

== Notation and the direction of divergence

All logarithms are natural. For probability measures $Q$ and $P$ on a common measurable space $(Omega, cal(F))$, the total variation distance is $TV(Q, P) = sup_(B in cal(F)) abs(Q(B) - P(B))$, which equals half the $L^1$ distance between densities against any dominating measure. If $Q << P$, the reverse Kullback--Leibler divergence of $Q$ from $P$ is $KL(Q ∥ P) = EE_Q log(dif Q slash dif P)$, and $KL(Q ∥ P) = infinity$ otherwise. We write $kl(a, b) = a log(a slash b) + (1 - a) log((1 - a) slash (1 - b))$ for the divergence between Bernoulli laws and
$ chi(x) = e^x - 1 - x >= 0. $ <eq-chi>
Throughout this paper $Q$ is the proposal, $P$ is the target, and the divergence budget constrains $D = KL(Q ∥ P)$. When $Q$ and $P$ are equivalent, we write $W = dif P slash dif Q$ for the likelihood ratio and $L = log W$ for the log weight. Then $EE_Q e^L = 1$, so $KL(Q ∥ P) = -EE_Q L = EE_Q chi(L)$. We write $Q^(⊗ m)$ and $P^(⊗ m)$ for the laws of $m$ independent draws from $Q$ and $P$.

The direction $KL(Q ∥ P)$ is the exclusive divergence minimized by standard variational inference @minka2005divergence @domke2018importance @burda2016importance. By contrast, classical importance-sampling sample complexity @chatterjee2018sample requires a pool of size roughly $exp(KL(P ∥ Q))$ to estimate expectations accurately, while Agapiou et al. @agapiou2017importance relate cost to intrinsic-dimension functionals and Owen and Zhou @owen2000safe analyze safe mixture proposals under moment assumptions on $W$. Likewise, Block and Polyanskiy @block2023sample characterize single-output approximate rejection sampling under $D_f (P ∥ Q)$, target from proposal. A heavy-tailed target $P$ can have small $KL(Q ∥ P)$ alongside infinite $KL(P ∥ Q)$ and infinite weight variance. Our bounds control total variation, and hence all bounded test functions of the batch, solely through $KL(Q ∥ P)$, which does not contradict the exponential sample sizes needed for unbounded integrands under $KL(P ∥ Q)$.

== The batch selection problem <sec-problem>

#definition(title: "Selectors and joint risk")[
  Let $Q$ and $P$ be equivalent probability measures on a standard Borel space $Omega$, $W = dif P slash dif Q$, and $D = KL(Q ∥ P) < infinity$. A pool consists of $m + k$ independent draws $Y_1, dots, Y_(m + k)$ from $Q$, with $k >= 1$. A _selector_ is a measurable randomized rule that observes the pool and the shifted log weights $ell_i = log W(Y_i) + C$ for an unknown common constant $C$. It may also know $m$, $k$, and $Q$. It returns $m$ distinct indices, and an independent uniform permutation orders the selected values (the values themselves may coincide). Write $A in Omega^m$ for the output and define the _joint risk_
  $ R_A (P, Q) = TV(Law(A), P^(⊗ m)), $
  where $Law(A)$ averages over both the fresh pool and the selector's internal randomness. An _informed selector_ also knows $P$, $Q$, and $C$, but must still return $m$ distinct members of the pool; its smallest risk is $R_star (P, Q)$. The minimax risk over a class $cal(C)$ of pairs is $RR_(m, k)(cal(C)) = inf_A sup_((P, Q) in cal(C)) R_A (P, Q)$.
]

Four features of Definition 1 limit what these guarantees say. First, the risk is unconditional: for a fixed realized pool and a diffuse target $P$, the conditional law of the output is discrete and its conditional TV distance to $P^(⊗ m)$ equals one. Second, the pool is fresh; reusing a cached pool, adapting the proposal across iterations, or stopping at a random sample size requires a separate analysis. Third, the evaluation cap of $m + k$ log-weight calls is hard. Fourth, converting a theoretical bound into a numerical certificate requires an upper bound on $D$; we return to this point in @sec-application.

Lower bounds require classes that are rich enough. We call a class $cal(C)$ _binary-rich_ if for every pair of Bernoulli laws with finite divergence in the class's budget, $cal(C)$ contains a pair $(P, Q)$ whose likelihood ratio has the same distribution. Whenever $Q$ is atomless, any two-cell partition of $Omega$ realizes such a pair. All upper bounds hold for every equivalent pair $(P, Q)$, with no richness restriction.

== Related work <sec-related>

Sampling importance resampling @smith1992sampling and its sequential particle-filter counterparts @gordon1993novel resample a weighted pool to approximate posterior draws. Theoretical comparisons of multinomial, residual, stratified, and systematic resampling @douc2005comparison @gerber2019negative analyze variance reduction and negative association for estimators rather than whole-batch total variation of distinct selections. In survey sampling, unequal-probability designs without replacement @chao1982general @deville1998splitting and weighted reservoir sampling @efraimidis2006reservoir select fixed-size subsets matching target inclusion probabilities. Priority sampling @duffield2007priority retains the $m$ items maximizing $W_i slash U_i$ for independent $U_i tilde "Unif"(0, 1)$, and VAROPT @cohen2011varopt achieves variance-optimal subset-sum estimation. Because those designs optimize linear subset sums rather than the joint density of the selected batch, their behavior under whole-batch TV differs from projected deletion (Propositions 1 and 2).

Thams, Saengkyongam, Pfister, and Peters @thams2023testing resample $m$ distinct points with probability proportional to the product of their weights to transfer hypothesis tests under covariate shift. Their guarantees require a finite second moment of the weights and $m = o(sqrt(n))$; when the spare count is small, product-weight resampling can lose an order of magnitude in $D$ (Proposition 1, part 2).

Selection from weighted pools also arises in single-output sampling and generative models. For a single output ($m = 1$), Block and Polyanskiy @block2023sample characterize approximate rejection sampling under $D_f (P ∥ Q)$, and Shin, Pang, and Jun @shin2026uniform introduce Uniform Race, a parameter-free single-output sampler that is minimax-optimal under bounded likelihood ratios. Hu et al. @hu2025multidraft formulate the optimal acceptance rate in multi-draft speculative decoding as a subset-selection problem, and Jiang, Austern, Dobriban, and Klusowski @jiang2026attribute select multiple outputs from generative models to match attribute proportions under a count-conditional criterion. Sample amplification @axelrod2020sample @axelrod2024statistical asks the inverse question of generating more samples than were observed from an unknown distribution without weights.

In our companion paper @scholz2026pinsker, we solve the extremal Pinsker problem for iid product measures $Q^(⊗ m)$ and $P^(⊗ m)$ at a fixed positive total budget $m KL(Q ∥ P) <= c$, and characterize minimax batch selection when $c > 0$ stays fixed while $k slash m -> 0$. That regime requires a different rule (protecting one proposal near the maximum log weight) and relies on the symmetric-event variance bound derived from Lebedev's hypergraph degree theorem @lebedev2026sum. This paper develops the vanishing-budget method using Euclidean simplex projection @wang2013projection @martins2016sparsemax, where every result except the $sqrt(e slash 2)$ refinement in Theorem 4, part 3, stands independently of @lebedev2026sum.

= Projected log-weight deletion and minimax theory <sec-method>

== The rule <sec-rule>

#algorithm(title: "Projected deletion")[
  _Input:_ a pool $Y_1, dots, Y_(m+k)$ from $Q$ with shifted log weights $ell_1, dots, ell_(m+k)$, where $1 <= k <= m$.
  + Partition the pool deterministically into $k$ disjoint groups. Group $j$ has $n_j = l_j + 1$ indices, where the integers $l_1, dots, l_k >= 1$ sum to $m$ and differ by at most one.
  + In each group, find the unique real number $t$ satisfying $sum_i (t - ell_i)_+ = 1$, where the sum runs over the indices in that group. Independently across groups, delete one index from the group, choosing index $i$ with probability $p_i = (t - ell_i)_+$.
  + Return the $m$ surviving values in uniformly random order.
]

Adding any common constant $C$ to every $ell_i$ shifts $t$ to $t + C$ and leaves every $p_i = (t - ell_i)_+$ unchanged, so the rule does not need the normalizing constant. Inside a group of size $n$ with sorted log weights $ell_((1)) <= dots <= ell_((n))$, the threshold equals $t_j = (1 + sum_(i <= j) ell_((i))) slash j$ for the smallest index $j in {1, dots, n}$ satisfying $t_j <= ell_((j+1))$, with $ell_((n+1)) = infinity$. Equivalently, $p$ is the Euclidean projection of $-ell$ onto the probability simplex @wang2013projection @martins2016sparsemax. Computing the projection across all $k$ groups takes $O((m + k) log(2 + m slash k))$ operations and requires no tuning parameters and no estimate of $D$. As a small example, if a group of three proposals has relative log weights $(-1 slash 2, 0, 1)$, the threshold is $t = 1 slash 4$: the rule never deletes the highest-weight candidate and deletes the other two with probabilities $3 slash 4$ and $1 slash 4$.

For one group of size $n$, define the signed scores
$ a_i = 1 + sum_(j=1)^n ell_j - n ell_i, $
which satisfy $sum_(i=1)^n a_i = n$. At the trial value $t_0 = (1 + sum_j ell_j) slash n$, the positive parts $(t_0 - ell_i)_+ = (a_i)_+ slash n$ already sum to at least one, so the true simplex threshold satisfies $t <= t_0$ and therefore $n p_i <= (a_i)_+$ for every $i$. A simpler alternative, _proportional clipping_, deletes index $i$ with probability $(a_i)_+ slash sum_j (a_j)_+$. It satisfies the same inequality $n p_i <= (a_i)_+$ and therefore shares the finite-sample guarantee of Theorem 1 below. However, @app-limits shows that proportional clipping fails to match the informed selector's leading risk, losing a factor $sqrt(13 slash 12)$ on a three-point example where projected deletion is asymptotically exact.

== A finite joint-error bound <sec-finite>

#theorem(title: "Finite joint error")[
  Let $k = 1$ and let $Y_1, dots, Y_n$ be $n = m + 1 >= 2$ fresh proposals from $Q$. For any deletion probabilities satisfying $n p_i <= (a_i)_+$, and in particular for projected deletion and proportional clipping,
  $ R_A (P, Q) <= ((m + 1)(m + 2)) / 2 D. $
  If the essential range of $log W$ has width at most $1 slash m$, then $R_A (P, Q) <= m D$. For $1 <= k <= m$ and balanced groups of retained sizes $l_1, dots, l_k$,
  $ R_A (P, Q) <= D / 2 (sum_(j=1)^k l_j^2 + 3 m + 2 k). $
]

Theorem 1 places no moment or tail condition on the likelihood ratio $W$; it holds for unbounded weights with infinite variance whenever $D = KL(Q ∥ P) < infinity$. With $b = m mod k$, balancing yields $sum_j l_j^2 = m^2 slash k + b(1 - b slash k)$, so the grouped bound scales as $m^2 D slash (2 k)$ when $k$ is small relative to $m$.

The proof in @app-thm1 is elementary. Weighting uniform deletion of one index by the signed masses $a_i slash n$ and integrating out the deleted proposal yields the signed output density $1 + log Z + m D$ against $Q^(⊗ m)$, where $Z = exp(sum_(i=1)^m L_i)$. Because $Z - 1 - log Z >= 0$ has expectation $m D$, the half-$L^1$ distance between this signed density and $Z$ is at most $m D$. Replacing the signed masses by any probability vector $p$ with $n p_i <= (a_i)_+$ costs $n^(-1) sum_i (-a_i)_+$ per pool, which vanishes under the range condition and is bounded in general by $(m(m + 1) slash 2 + 1) D$ via a single convex-duality inequality for $chi$. Independence across groups and the product coupling inequality give the multi-spare bound. @app-thm1 also records a perturbation bound: if the log weights in a group of size $n$ are computed with additive error vector $Delta$, the extra TV cost is at most $sqrt(n) norm(Delta - c)_2 slash 2$ for any shift $c$, and at most $n (max Delta - min Delta) slash 4$.

== Separation from classical designs <sec-separation>

To compare projected deletion with classical unequal-probability designs, consider a two-cell family in which $Q$ assigns mass $p$ to a high cell with likelihood ratio $H = 1 + d$ and mass $1 - p$ to a low cell with ratio $B = 1 - p d slash (1 - p)$.

#proposition(title: "Separation")[
  + Take $m = 256$, $k = 1$, and $epsilon_0 = 2097151 slash 9002796913262592 approx 2.3294 dot 10^(-10)$. Every pair with $D <= epsilon_0$ has projected-deletion risk below $7.72281 dot 10^(-6)$. On the two-cell pair with $p = 1 slash 2048$ and $d = 1 slash 1024$, which satisfies $D <= epsilon_0$, priority sampling @duffield2007priority has risk above $1.245609 dot 10^(-5)$.
  + For fixed $m >= 1$ and $p in (0, 1)$, both VAROPT @cohen2011varopt applied to the weights $W_i$ and distinct product-weight resampling @thams2023testing have risk at least a positive multiple of $d$ as $d arrow.b 0$, while $D tilde p d^2 slash 2$. Their risk is therefore of order $sqrt(D)$ on this family, whereas projected deletion has risk at most $m D$.
  + Let $q$ be the VAROPT deletion law applied to the power-adjusted weights $W_i^(1 slash (1 - 1 slash n))$ in a group of size $n$. Across balanced groups, the joint output laws of power-adjusted VAROPT and projected deletion differ by at most $6 (m + k) D$ in TV.
]

Part 1 separates worst-case guarantees: priority sampling on one explicit pair exceeds $1.61$ times the global Theorem 1 bound for projected deletion across all pairs with $D <= epsilon_0$. On that specific pair the range condition of Theorem 1 also holds, and the exact calculation in `code/python/selection.py` gives projected-deletion TV $4.60 dot 10^(-8)$, more than $208$ times smaller than priority sampling. Part 2 explains why subset-sum designs misbehave for joint batch accuracy: with one spare, unmodified VAROPT makes marginal inclusion probabilities proportional to $W_i$, which distorts the joint density of the $m$ retained draws by a first-order factor in $d$ instead of canceling it. Part 3 shows that raising the weights to $1 slash (1 - 1 slash n)$ aligns the first-order deletion probabilities with simplex projection and recovers the same $O(D)$ behavior up to $6(m + k) D$.

== Comparison with an informed selector <sec-informed>

An informed selector knows both $P$ and $Q$ (and the normalizing constant), yet it must still select $m$ distinct points from the pool. Its minimal risk $R_star (P, Q)$ is the instance-wise benchmark. To relate projected deletion to $R_star$, truncate the log weight $L = log W$ from below at $-3 slash 16$: under $Q$, define
$ Y = max(L, -3 slash 16), quad r = k / m, quad EE(beta - Y)_+ = r, quad H = (Y - beta)_+. $ <eq-mark>
The threshold $beta$ exists and is unique because $v |-> EE(v - Y)_+$ increases continuously from $0$ to $infinity$ on $(-3 slash 16, infinity)$. For any integrable function $h$ of one observation, write $JJ(h) = 1/2 EE abs(sum_(i=1)^m (h(X_i) - EE h))$ with $X_1, dots, X_m$ independent from $Q$, and let $t = m D$.

#theorem(title: "Informed comparison")[
  For projected deletion $A$, every $1 <= k <= m$, and every equivalent pair $(P, Q)$ with $D < infinity$,
  $ JJ(H) - 3 t <= R_star (P, Q) <= R_A (P, Q) <= JJ(H) + 12 t, quad R_A (P, Q) - R_star (P, Q) <= 12 t. $
]

The leading functional $JJ(H)$ measures the log-weight excess above the spare budget $r = k slash m$: even an informed selector cannot delete enough low-weight points to compensate for $H$. Both $R_star$ and $R_A$ pay $JJ(H)$ to first order, and their gap is at most $12 m D$. @app-informed proves Theorem 2 by expanding the Rao--Blackwellized output density of one group around the population threshold and controlling the nonlinear remainder via a Doob $L^2$ maximal inequality for a martingale indexed by the decreasing cutoff. Because the comparison is additive, on easy instances where $R_star = 0$ Theorem 2 reduces to $R_A <= 12 m D$. @app-limits shows that an $o(m D)$ approximation of $R_star$ by $JJ(H)$ is impossible uniformly.

The next theorem shows that the additive regret rate $m D$ cannot be improved uniformly by any selector that does not know the normalizing constant.

#theorem(title: "The order of the regret is sharp")[
  Take $m >= 1$, $k = 1$, and $0 < tau = m epsilon <= 2^(-15)$. For every selector $A$ under the information model of Definition 1, there exist a target $P$ and a shift $C$, with $Q = "Unif"[0, 1]$ and $D <= epsilon$, such that
  $ R_A (P, Q) - R_star (P, Q) >= tau / 32. $
]

The construction in @app-thm3 hides a low-weight region of proposal mass either $1 slash (4(m+1))$ or $3 slash (4(m+1))$ inside a fine random partition of $[0, 1]$, choosing the shift $C$ so that the visible log weights are identical in both cases when one draw lands in the low region. Without knowing the normalizing constant, no selector can distinguish the two hidden masses from the pool, whereas an informed selector adjusts its deletion probability to the true mass and achieves $R_star < 384 tau^2$. This lower bound is specific to Definition 1's information model; an algorithm that knows the normalizing constant, or a parametric density formula whose shape reveals the hidden volume, is outside its scope.

== Worst-case transition and priority sampling <sec-transition>

We now determine the worst-case risk over the class $D <= epsilon$ as the spare fraction $r = k slash m$ and the root total budget $s = sqrt(m epsilon)$ both vanish. Define the transition curve $F$ and the closed-form algebraic envelope $U$ by
$ F(r, s) = max_(lambda >= 0) e^(-lambda) (s sqrt(2 lambda) - r lambda), quad U(r, s) = (sqrt(r^2 + 2 s^2) - r) / 2. $ <eq-F>

#theorem(title: "Worst-case transition")[
  Let $0 < r = k slash m <= 1 slash 4$ and $0 < s = sqrt(m epsilon) <= 1 slash 4$, let $cal(C)$ be any binary-rich class of equivalent pairs with $D <= epsilon$, and let $A$ denote projected deletion.
  + _(Direct upper bound, unconditional.)_
    $ sup_((P, Q) in cal(C)) R_A (P, Q) <= U(r, s) + 235 / 24 s^2, $
    and $F(r, s) <= U(r, s) <= sqrt(e slash 2) thin F(r, s)$, with $U(r, s) slash F(r, s)$ decreasing in $r slash s$ from $sqrt(e slash 2) approx 1.166$ at $r slash s = 0$ to $1$ as $r slash s -> infinity$.
  + _(Minimax lower bound, unconditional.)_
    $ RR_(m, k)(cal(C)) >= (1 - 2 r - s) F(r, s). $
  + _(Sharp upper bound, via the symmetric-event variance lemma.)_ Assuming the symmetric-event variance bound $m Var Pr(E | X_1) <= m b^2 (b^(-1 slash m) - 1)$ (where $b = max(Pr(E), 1 - Pr(E))$) proved in @scholz2026pinsker from Theorem 1.1 of @lebedev2026sum,
    $ sup_((P, Q) in cal(C)) R_A (P, Q) <= F(r, s) + 10 s^2. $
    In particular, the worst-case risk of projected deletion equals $F(r, s)(1 + O(r + s))$ uniformly as $r, s -> 0$.
]

Two regimes meet inside $F(r, s)$ and $U(r, s)$. When $s slash r -> 0$ (meaning $m^2 epsilon << k^2$), spares are plentiful enough to absorb typical weight fluctuations, and both $F(r, s)$ and $U(r, s)$ behave like $s^2 slash (2 r) = m^2 epsilon slash (2 k)$, matching the leading scaling of Theorem 1. The lower bound comes from a rare high-weight cell that the pool can miss altogether. When $s slash r -> infinity$, spares are too few to help: $F(r, s) tilde s slash sqrt(e)$, matching the small-budget Poisson limit of the raw product TV in @scholz2026pinsker, while the direct bound $U(r, s) tilde s slash sqrt(2)$ loses only the factor $sqrt(e slash 2)$ relative to $F$. Parts 1 and 2 of Theorem 4 rely only on the elementary orthogonal projection inequality $m Var Pr(E | X_1) <= b(1 - b)$ for a symmetric event $E$, without hypergraph theory.

With one spare, priority sampling loses a sharp factor approaching two in the same vanishing-budget regime.

#proposition(title: "Priority sampling with one spare")[
  Let $k = 1$ and let $cal(C)$ be a binary-rich class with $D <= epsilon$. Along every sequence with $0 < m^3 epsilon -> 0$ (in particular, for fixed $m$ as $epsilon -> 0$), the worst-case risk of priority sampling @duffield2007priority is asymptotic to $m (m + 1) epsilon$. Its ratio to the worst-case risk of projected deletion is at least $(1 - o(1)) 2 m slash (m + 2)$, which approaches $2$ as $m$ grows.
]

#remark(title: "Fixed positive budgets, bounded ratios, and other regimes")[
  The optimality of projected deletion is specific to the vanishing-budget reverse-KL regime. When the total budget $m D <= c$ stays fixed and positive while the spare fraction $rho = k slash m -> 0$, our companion paper @scholz2026pinsker shows that the exact minimax error is $B_(m, k)(c) = max {(1 - r)^(m+k) - (1 - s)^m : 0 <= r <= s <= 1, m kl(r, s) <= c}$. A different rule attains it: protect one proposal within $rho^(1 slash 4)$ of the largest log weight and fill the remaining $m - 1$ slots uniformly. Under a uniform upper bound $W <= M$ instead of a divergence budget, Shin, Pang, and Jun @shin2026uniform show for $m = 1$ that Uniform Race (keeping the largest ratio $W_i slash U_i$) attains the exact minimax error $(1 - 1 slash M)^n$; priority sampling generalizes that rule to $m$ outputs and behaves well in the bounded-ratio class even though it loses a factor of two under reverse KL (Proposition 2). Likewise, keeping a fixed positive spare fraction (such as $k = m$), imposing a fixed or shrinking two-sided ratio bound, or controlling higher log-weight moments each yield different least-favorable experiments, and minimax guarantees from one constraint class do not transfer to another.
]

= Numerical illustrations and Bayesian logistic regression <sec-numerics>

== Exact two-cell comparison <sec-num-twocell>

@fig-selection compares one-spare selectors on the two-cell family of Proposition 1 with high-cell proposal mass $p = 1 slash (2(m + 1))$, batch sizes $m in {16, 128}$, and likelihood ratio $H = 1 + d$ across $10^(-5) <= d <= 1$. Because $Q$ and $P$ agree conditionally inside each cell, the whole-batch TV equals the TV between the laws of the number of high outputs, which `code/python/selection.py` evaluates in 60-digit arithmetic with no Monte Carlo sampling.

#figure(
  image("../results/fig_selection_exact.pdf", width: 100%, alt: "Two log-log panels for m equal to 16 and 128. Projected deletion and power-adjusted VAROPT lie lowest with slope one; priority has slope one but is higher; VAROPT and product-weight resampling have slope one half. All curves meet the informed optimum at large divergence."),
  caption: [Exact joint TV of one-spare selectors against $D = KL(Q ∥ P)$ on the two-cell family with $p = 1 slash (2(m + 1))$ and $H = 1 + d$ ($10^(-5) <= d <= 1$). Both axes are logarithmic, and markers show integer powers of ten in $d$. The informed optimum is plotted where it is positive. The dotted line is Theorem 1's bound $(m + 1)(m + 2) D slash 2$.],
) <fig-selection>

For small $d$, projected deletion, proportional clipping, and power-adjusted VAROPT all scale linearly in $D$ (fitted log-log slopes $1.000$ at both $m = 16$ and $m = 128$), and the curves of projected deletion and power-adjusted VAROPT nearly overlap. Priority sampling also decays linearly in $D$ (slopes $0.999$ and $0.995$) but sits well above projected deletion. Unmodified VAROPT and distinct product-weight resampling decay only like $sqrt(D)$ (slopes $0.497$--$0.500$). The informed optimum vanishes for small $d$ and turns positive once the log-ratio range exceeds about $1 slash m$, at which point the pool can miss the high cell; projected deletion matches the informed optimum from that point onward, and all selectors merge as $d$ grows. At the Proposition 1 benchmark ($m = 256$, $p = 1 slash 2048$, $d = 1 slash 1024$, $D = 2.3279 dot 10^(-10)$), exact arithmetic gives joint TV $4.601 dot 10^(-8)$ for projected deletion and proportional clipping, $1.221 dot 10^(-8)$ for power-adjusted VAROPT, $4.132 dot 10^(-7)$ for VAROPT, $1.246 dot 10^(-5)$ for priority sampling, and $1.074 dot 10^(-4)$ for product-weight resampling, against Theorem 1's global bound $7.723 dot 10^(-6)$.

== The worst-case transition curve <sec-num-transition>

@fig-transition plots the sharp transition curve $F(r, s)$ and the unconditional envelope $U(r, s)$ of Theorem 4 after dividing by $s = sqrt(m epsilon)$. Both ratios depend on $(r, s)$ only through $r slash s$. Across 121 log-spaced ratios in $[10^(-3), 10^3]$, `code/python/transition.py` confirms that $U(r, s) slash F(r, s)$ decreases monotonically from $sqrt(e slash 2) approx 1.1658$ (attaining $1.1656$ at $r slash s = 10^(-3)$) down to $1.0000$ at $r slash s = 10^3$, where both curves match the rare-cell asymptote $s slash (2 r)$.

#figure(
  image("../results/fig_transition.pdf", width: 72%, alt: "Log-log plot of the sharp transition F and the Lebedev-free bound U, divided by s, against r over s. Both are flat near 0.6 to 0.7 for small r over s and decrease like s over 2r for large r over s."),
  caption: [The sharp transition curve $F(r, s)$ and the unconditional bound $U(r, s)$ of Theorem 4, both divided by $s = sqrt(m epsilon)$, as functions of $r slash s$ where $r = k slash m$. Dotted lines show the scaled asymptotes $1 slash sqrt(e)$ and $s slash (2 r)$.],
) <fig-transition>

== Bayesian logistic regression with Laplace proposals <sec-num-logistic>

We next test projected deletion on a two-dimensional Bayesian logistic regression with intercept and slope $theta = (beta_0, beta_1)$, Gaussian prior $N(0, 2^2 I_2)$, covariate $x_i tilde N(0, 1)$, and binary outcomes $y_i tilde "Bernoulli"("logit"^(-1)(beta_0 + beta_1 x_i))$ generated under $theta_"true" = (-0.6, 1.2)$. Using one nested sequence of observations at sample sizes $N in {50, 200, 1000, 5000}$, we compute the Laplace proposal $Q = N(hat(theta)_"MAP", H^(-1))$ by Newton--Raphson, where $H$ is the negative log-posterior Hessian at the mode.

Because $d = 2$, two-dimensional Gauss--Hermite quadrature in Laplace-whitened coordinates evaluates the exact log normalizing constant $log Z$ and exact reverse divergence $D = KL(Q ∥ P)$ (as well as forward $KL(P ∥ Q)$ and marginal $TV(Q, P)$). Comparing order-45 and order-65 grids confirms agreement to better than $2.9 dot 10^(-14)$ at every sample size. For batch size $m = 16$, we consider $k = 1$ spare (one group of size $17$) and $k = 4$ spares (four balanced groups of retained size $l = 4$, group size $5$). Inside any single group of size $l + 1$, integrating out the deleted candidate $Y_0 tilde Q$ against the 2D quadrature law gives the exact Rao--Blackwellized output density
$ g_A (y_1, dots, y_l) = (l + 1) EE_(Y_0 tilde Q) [p_"del" (Y_0 ; Y_0, y_1, dots, y_l)] $
against $Q^(⊗ l)$. We derive closed-form piecewise expressions for $p_"del"$ under projected deletion, priority sampling, VAROPT, and power-adjusted VAROPT (verified against direct definitions to below $2.2 dot 10^(-16)$ in `code/python/logistic_example.py`). At each sample size $N$, we draw one shared set of 4,000 independent batches from $Q^(⊗ 16)$. For $k = 1$, averaging $1/2 abs(g_A - Z_"batch")$ over those batches gives a Monte Carlo estimate of the whole-batch joint TV. For $k = 4$, multiplying the four exact group densities gives the exact pre-shuffle grouped density $g_"pre"$, and averaging $1/2 abs(g_"pre" - Z_"batch")$ over the same 4,000 batches estimates the pre-shuffle grouped joint TV, which upper-bounds the shuffled joint TV by data processing and pairs directly with Theorem 1's grouped bound $k(l + 1)(l + 2) D slash 2 = 60 D$.

@tbl-logistic and @fig-logistic report the results across both regimes.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (right, right, right, right, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (top: 1pt, bottom: 0.6pt) } else if y == 8 { (bottom: 1pt) } else { none },
    inset: (x: 4.5pt, y: 4pt),
    [*$N$*], [*$D = KL(Q ∥ P)$*], [*$k$*], [*Raw $Q$*], [*Proj. del.*], [*Pow-VAR*], [*Priority*], [*VAROPT*], [*Thm. 1*],
    [$50$], [$3.36 dot 10^(-2)$], [$1$], [$0.3809$], [$0.3062$], [$0.3022$], [$0.3059$], [$0.3026$], [$5.14$],
    [$50$], [$3.36 dot 10^(-2)$], [$4$], [$0.3809$], [$0.2572$], [$0.2427$], [$0.2483$], [$0.2446$], [$2.02$],
    [$200$], [$1.50 dot 10^(-2)$], [$1$], [$0.2647$], [$0.1832$], [$0.1803$], [$0.1818$], [$0.1809$], [$2.30$],
    [$200$], [$1.50 dot 10^(-2)$], [$4$], [$0.2647$], [$0.1396$], [$0.1264$], [$0.1328$], [$0.1290$], [$0.902$],
    [1,000], [$2.07 dot 10^(-3)$], [$1$], [$0.0981$], [$0.0504$], [$0.0487$], [$0.0510$], [$0.0489$], [$0.317$],
    [1,000], [$2.07 dot 10^(-3)$], [$4$], [$0.0981$], [$0.0207$], [$0.0175$], [$0.0281$], [$0.0252$], [$0.124$],
    [5,000], [$4.59 dot 10^(-4)$], [$1$], [$0.0448$], [$0.0139$], [$0.0136$], [$0.0167$], [$0.0136$], [$0.0702$],
    [5,000], [$4.59 dot 10^(-4)$], [$4$], [$0.0448$], [$0.00358$], [$0.00259$], [$0.00747$], [$0.00927$], [$0.0275$],
  ),
  caption: [Monte Carlo estimates of joint total variation for batch size $m = 16$ in 2D Bayesian logistic regression with Laplace proposal $Q$ across sample sizes $N$ and spare counts $k in {1, 4}$ (4,000 shared independent batches per sample size $N$, using exact Rao--Blackwellized group densities). For $k = 4$, selector entries estimate the pre-shuffle grouped TV, which upper-bounds the shuffled joint TV. Exact $D = KL(Q ∥ P)$ is computed by 2D Gauss--Hermite quadrature. The rightmost column reports Theorem 1's finite bound ($153 D$ for $k = 1$; $60 D$ for $k = 4$). Monte Carlo standard errors are at most $0.0147$ at $N = 50$ and $0.00064$ at $N = 5000$.],
) <tbl-logistic>

#figure(
  image("../results/fig_logistic_laplace.pdf", width: 100%, alt: "Two log-log panels for k equal to 1 spare and k equal to 4 spares across sample sizes N from 50 to 5,000. At N equal to 50 all selectors remain around 0.24 to 0.31 and the Theorem 1 bound is above 1. By N equal to 5,000 with 4 spares, projected deletion and power-adjusted VAROPT drop to 0.0036 and 0.0026, well below priority sampling, VAROPT, raw Laplace, and the non-vacuous Theorem 1 bound of 0.0275."),
  caption: [Monte Carlo estimates of joint total variation for $m = 16$ draws from a Laplace proposal in 2D Bayesian logistic regression (exact Rao--Blackwellized group densities averaged over 4,000 batches per $N$), with $95%$ Monte Carlo error bars and Theorem 1's finite bound (dotted). Left: $k = 1$ spare (whole-batch joint TV). Right: $k = 4$ spares (pre-shuffle grouped joint TV, upper-bounding the shuffled risk). The dashed line marks $TV = 1$, above which the certificate is vacuous.],
) <fig-logistic>

At $N = 5000$, the posterior is close to Gaussian ($D = 4.59 dot 10^(-4)$, marginal $TV(Q, P) = 0.00739$), yet raw Laplace draws still accumulate an estimated whole-batch joint TV of $0.04478$ (SE $0.00064$) across $m = 16$ draws. Adding $k = 4$ spares and applying projected deletion cuts the estimated pre-shuffle grouped joint TV (and hence the shuffled joint TV) more than twelvefold to $0.00358$ (SE $0.00013$), less than half the error of priority sampling ($0.00747$) and $2.6$ times smaller than unmodified VAROPT ($0.00927$), while Theorem 1 provides a non-vacuous worst-case guarantee of $0.02754$. Power-adjusted VAROPT (Proposition 1, part 3) reaches $0.00259$, slightly below projected deletion on this smooth unimodal posterior because its exponential weight curve tracks smooth Gaussian-like log weights with minimal clipping.

At $N = 50$, the posterior skewness is substantial ($D = 0.03361$, $KL(P ∥ Q) = 0.03927$, $m^2 D approx 8.6$). Here Theorem 1's certificate is vacuous ($5.14$ for $k = 1$ and $2.02$ for $k = 4$), and every selector stays around $0.24$--$0.31$, only modestly below raw Laplace ($0.38$). At $N = 200$ ($D = 0.01504$), the $k = 4$ bound just becomes nontrivial ($0.902$) while estimated error sits near $0.13$--$0.14$. When Theorem 1's bound is vacuous, a few spares cannot fix the Laplace approximation; the workflow needs a richer proposal or Markov chain Monte Carlo.

= Discussion <sec-discussion>

== What a posterior application requires <sec-application>

Applying projected deletion requires cheap independent draws from a fixed proposal $Q$, reliable unnormalized log weights $log W + C$, a hard cap of $m + k$ evaluations, and a reason to care about whole-batch joint accuracy rather than a single scalar expectation. The algorithm itself needs no tuning and no normalizing constant. Obtaining a numerical guarantee from Theorem 1 or Theorem 4, however, requires a certified upper bound on $D = KL(Q ∥ P)$. Standard variational lower bounds (ELBO) without a matching upper bound on the log evidence do not certify $D$, and the sample range of observed log weights on a finite pool does not certify a global bound.

In structured settings an analytical bound on $D$ is available. Suppose $P$ tilts $Q$ by a likelihood factor $e^ell$, so that $D = log EE_Q exp(ell - EE_Q ell)$. If $ell$ is known to lie in an interval of width $b$ across the entire support of $Q$, then the second derivative of the cumulant generating function is at most $b^2 slash 4$ under every tilt, giving $D <= b^2 slash 8$. As a second example, if $Q$ is standard Gaussian $X tilde N(0, I)$ and $ell(X) = a^top X - norm(B X - y)^2 slash 2$, completing the square with $H = B^top B$ and $g = a + B^top y$ yields
$ D = 1/2 (tr H - log det(I + H) + g^top (I + H)^(-1) g) <= 1/4 norm(H)_F^2 + 1/2 norm(g)^2, $
by $z - log(1 + z) <= z^2 slash 2$ for $z >= 0$. Exact conditioning is available in that Gaussian model, so the example illustrates how a bound on $D$ can be proved without computing the normalizer numerically.

Theorem 1 also yields a direct sizing rule. With one spare and $D <= epsilon$, certifying joint error below $0.01$ for $m = 100$ draws requires $(m + 1)(m + 2) epsilon slash 2 <= 0.01$, or $epsilon <= 1.9 dot 10^(-6)$. With $k$ balanced spares the requirement relaxes to roughly $m^2 epsilon slash (2 k) <= 0.01$, matching the leading $s^2 slash (2 r)$ asymptote of Theorem 4. Certifying a whole batch of independent draws thus requires $D$ to scale like $k slash m^2$, far tighter than the $D = O(1)$ tolerance that suffices for a single bounded expectation, because joint TV guards every event of the $m$-tuple simultaneously.

== Scope <sec-scope>

Every guarantee in this paper applies to the unconditional law of one fresh pool draw. The results say nothing about the conditional law given a realized pool, about reusing a cached pool across multiple analyses, about adaptive or correlated proposals, or about correlated draws from a Markov chain. The minimax lower bounds in Theorems 3 and 4 use classes that contain two-cell experiments; narrower structured posterior families (such as smooth log-concave posteriors with Laplace proposals, as in @sec-num-logistic) can achieve smaller actual risk than the worst-case bound. Theorem 3 assumes that the selector does not know the normalizing constant.

== Status of the proofs <sec-status>

The research behind this paper used AI-assisted drafting and internal verification. Those internal checks are not external peer review. We separate three levels of verification.

_Mechanized in Lean 4._ In the `pudding/lean` repository (Lean 4.37.0, commit `b3ae422`), the modules `Foundations/Posterior/Deletion.lean` (42 declarations under `Posterior.LogDelete`) and `Foundations/Posterior/Projection.lean` (23 declarations under `Posterior.LogProject`) were rebuilt locally (`lake build Foundations`, `Foundations/Audit.lean`, and `-DwarningAsError=true`). They formalize the finite-support one-spare bound of Theorem 1 (`LogProject.projectionBound`, `anyBatch`), the range bound $m D$ (`projectedNoClip`, `LogDelete.noClip`), existence and canonical form of the simplex threshold (`thresholdExists`, `form`), the log-perturbation stability charge (`stability`, `testStability`, `rangeStability`), and the $m = 256$ categorical separation of Proposition 1 (`finite256`, `separation`, `sameBinary`, `LogDelete.comparison256`). Separately, the `pudding/overlap` repository (Lean 4.24.0, commit `b3ae422`) was rebuilt locally from the pinned `arXiv:2612.24469v1` archive (371 stages, 788 modules, 32,206 declarations, 1,404 endpoints, zero skips for `Overlap.exact_all`; 12 local modules and 115 declarations matching `audit/verified.txt` byte-for-byte), formalizing for finite alphabets the symmetric-event variance lemma and Lemma 2's `logResidualInequality`, which enter only the $sqrt(e slash 2)$ refinement in Theorem 4, part 3. Every audited declaration in both builds uses zero forbidden tokens and depends only on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).

_Checked by exact arithmetic._ The scripts in `code/checks/` (`deletion` and `constants`) use exact integer and rational arithmetic with no floating-point approximation and all pass with exit status $0$ (transcripts in `results/checks/`). They verify projected and proportional deletion on 3,900 finite rows with ties and clipping, deterministic group boundaries, the $m = 256$ rational inequalities of Proposition 1, the rational constants $47 slash 5$, $29 slash 3$, and $12$ of Theorem 2, the $13 slash 12$ limit for proportional clipping, the binary converse of Proposition 2, and the CDF cuts of Theorem 3. The scripts in `code/python/` add 60-digit exact evaluations (`selection.py`), transition checks (`transition.py`), and the Gauss--Hermite and Rao--Blackwellized logistic regression checks (`logistic_example.py`). None of these finite checks proves a general analytic theorem.

_Written proofs._ The continuous-space and multi-group extensions of Theorem 1, parts 2--3 of Proposition 1, Theorems 2 and 3, parts 1 and 2 of Theorem 4, the continuous-to-categorical reduction of priority sampling in Proposition 2, and the continuous-space extension of Theorem 4, part 3 (given the symmetric-event lemma of @scholz2026pinsker) are written mathematical proofs in Appendices A--C. They have undergone internal line-by-line review but not external peer review.

== Open problems <sec-open>

Four questions remain open. First, the minimax risk under reverse KL at a fixed positive spare fraction, such as $k = m$ ($r = 1$), is unknown; Theorem 4 covers only $r, s <= 1 slash 4$ and @scholz2026pinsker covers fixed $c > 0$ with $r -> 0$. Second, the additive constant $12$ in the oracle comparison of Theorem 2 is unlikely to be sharp, and whether an instance-adaptive rule can achieve smaller regret on smooth log-concave posteriors is open. Third, practical upper bounds on $KL(Q ∥ P)$ for moderate-dimensional posteriors would widen the reach of Theorem 1's certificate. Finally, an elementary proof of the symmetric-event variance bound in @scholz2026pinsker without hypergraph degree theory would make Theorem 4, part 3 as self-contained as the rest of this paper.

= Reproducibility <sec-repro>

All code and generated outputs live in the paper directory `papers/22-posterior-batch-selection/`. Running `bash code/checks/run_all.sh` executes the exact rational checkers and records transcripts in `results/checks/`. Running `code/python/selection.py`, `code/python/transition.py`, and `code/python/logistic_example.py` writes the CSV tables and logs in `results/`, and `Rscript code/R/make_figures.R` renders Figures 1--3 directly from those CSV files. `code/README.md` and the `Makefile` document every command.

#pagebreak()
#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

#include "appendix.typ"
