#import "../../shared/typst/paper.typ": *

#show: paper.with(
  title: "Joint Posterior Predictive Approximation with Epistemic Prior-Fitted Networks",
  subtitle: "Analytic candidate banks, dyadic Lomax bars and unbiased joint scoring",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  date: "December 2026",
  bib-path: none,
  abstract: [
    Standard tabular prior-fitted networks predict each query point marginally. That works for single-row prediction, yet fails when a decision depends on several future responses together, such as cumulative post-intervention lift over twelve weeks or incremental return on ad spend across a campaign window. We describe an epistemic prior-fitted network (`DeFinettiEpistemicPFN`) that represents the joint posterior predictive distribution as a projective mixture over shared latent states. The model first updates an explicit bank of conjugate, logistic and robust working regressions on the context, extracts their leading posterior covariance directions as signed antipodal state shifts, and then trains two small residual networks to adjust the state weights and Lomax-tailed bar logits. Separating noiseless structural contrasts from noisy future observations cuts counterfactual media-mix return-on-ad-spend error tenfold. At deployment, an anchoring map on the $2^24$ dyadic grid enforces strictly positive cell probabilities, exact $2^48$-denominator marginals and integer total-variation witnesses; its eight discrete scalar Rust kernels are verified against captured MIR with `cargo-anneal` alongside fifteen Lean 4 theorems. We also analyze a training-free marginal transport (`BalancedCoupling`) and correct three biases in joint predictive evaluation: Monte Carlo V-statistic concentration bias on continuous laws, row-sharing bias in marginal-shuffle controls and non-exchangeable cross-family conformal thresholds. Across ten benchmark families, warm Rust inference takes $1.0$ to $24.7$ ms per dataset ($8.3 times$ to $1314 times$ faster than standalone Hamiltonian Monte Carlo), while showing clear accuracy limits under tenfold covariate extrapolation and fixed-knot Gaussian process approximation.
  ],
  keywords: (
    "prior-fitted networks",
    "amortized Bayesian inference",
    "joint posterior predictive distribution",
    "proper scoring rules",
    "causal impact",
    "marketing mix modeling",
    "formal verification",
  ),
)

#show table: set text(size: 8.2pt)
#show table: set par(justify: false)

#let data = json("tables.json")

= Why marginal predictions fail on joint decisions

Suppose an analyst observes pre-intervention weekly sales and wants the posterior predictive distribution of cumulative lift over $m = 12$ post-intervention weeks @brodersen2015inferring. Even in the simplest case where an unknown baseline offset carries posterior variance $tau^2$ and each future week adds independent observation noise of variance $sigma^2$, the future counterfactual vector $Y^*_(1:m)$ has equicorrelated entries:
$ op("Var")(Y^*_j) = tau^2 + sigma^2, quad op("Cov")(Y^*_j, Y^*_l) = tau^2 quad (j != l). $
Summing across the twelve-week window gives
$ op("Var")(sum_(j=1)^m Y^*_j) = m (tau^2 + sigma^2) + m (m - 1) tau^2 = m sigma^2 + m^2 tau^2. $
A predictor that matches every one-dimensional marginal $cal(N)(0, tau^2 + sigma^2)$ while treating the twelve queries as conditionally independent given the training context assigns variance $m (tau^2 + sigma^2)$ to the sum. When level uncertainty equals weekly noise ($tau = sigma$) over $m = 12$ weeks, the independent product understates the variance of cumulative lift by a factor of $24 / 156$, shrinking nominal $90%$ intervals to roughly $50%$ empirical coverage.

Applied Bayesian workflows in Stan and PyMC exist largely to keep this joint epistemic coupling intact across multi-period forecasts, grouped partial-pooling regressions and counterfactual media-mix budgets @hoffman2014nuts @jin2017bayesian. The price is runtime: fitting Hamiltonian Monte Carlo from scratch takes tens of milliseconds on small linear models and several seconds to minutes once nonlinear media adstock and Hill saturation enter the likelihood. Prior-Fitted Networks (PFNs) @muller2022transformers @hollmann2025tabpfn amortize posterior predictive inference into a single forward pass trained on synthetic draws from a prior, yet standard tabular PFNs emit factorized marginal bar distributions $product_(j=1)^m q_phi (y^*_j | x^*_j, D)$ and cannot score joint trajectories or linear contrasts without sequential autoregressive rollouts.

Recent neural-process and amortized-inference models recover joint structure through non-diagonal query attention in Transformer Neural Processes @nguyen2022tnp, explicit latent tokens in Amortized Conditioning Engines (ACE) @chang2025ace or score-based diffusion over graph marginals in Simformer @gloeckler2024simformer. Those models hand all of Bayesian conditioning to general-purpose attention layers. When context sizes, covariate scales or prior precisions span several orders of magnitude, purely neural conditioners spend capacity approximating weighted least squares and log-determinant evidence ratios that exact linear algebra already gives in closed form.

We split the problem along that boundary:
+ Solve the tractable linear, logistic and robust working-precision updates analytically on the context across a candidate bank of feature designs and nonlinear warps, without reading query labels.
+ Propagate shared parameter uncertainty across queries through a projective De Finetti latent-state mixture seeded by signed antipodal directions of the posterior covariance, leaving two small residual multilayer perceptrons to adjust for non-Gaussian likelihoods, heavy tails and model misspecification.
+ Quantize deployed state weights and Lomax-tailed bar conditionals onto an exact $2^24$ dyadic integer grid whose discrete scalar Rust kernels are verified against captured MIR.

= De Finetti mixtures over an analytic candidate bank

== Projective latent-state mixtures

Let $D = {(x_i, y_i, w_i)}_(i=1)^n$ be the observed context with relative measurement precisions $w_i > 0$, let $s$ be visible prior metadata, and let $x^*_(1:m) = (x^*_1, dots, x^*_m)$ be a block of $m >= 1$ query designs. Under a meta-prior $p(theta, D, y^*_(1:m) | x^*_(1:m), s)$, minimizing expected block negative log-likelihood over a predictive family $q_phi (y^*_(1:m) | x^*_(1:m), D, s)$ minimizes expected forward Kullback--Leibler divergence to the true joint posterior predictive distribution.

#proposition(title: "Conditional block log-score decomposition")[
  Let $C = (D, x^*_(1:m), s)$ and let $p_* (dot | C)$ denote the true joint posterior predictive density or mass function of $Y^*_(1:m)$ given $C$. For any normalized predictive law $q(dot | C)$ with finite cross-entropy,
  $ bb(E)_(C, Y^*_(1:m)) [-ln q(Y^*_(1:m) | C)] = H(Y^*_(1:m) | C) + bb(E)_C [D_"KL" (p_* (dot | C) || q(dot | C))], $
  with unique optimum $q = p_*$ almost everywhere in $C$.
]

Learned autoregressive chain factorizations $product_(j=1)^m q_phi (y^*_j | x^*_j, y^*_(<j), x^*_(<j), D)$ without consistency constraints are sensitive to query ordering: permuting the query batch can change the implied joint law and the marginal assigned to query $j$, and evaluating $q_j$ for $j > 1$ requires integrating over earlier query responses. Following De Finetti's representation of exchangeable sequences @definetti1937prevision, we write the block predictive law as a finite mixture over $R$ shared latent states whose gate weights depend only on the context and whose emissions factorize conditionally across queries:
$ q(y^*_(1:m) | x^*_(1:m), D, s) = sum_(r=1)^R alpha_r (D, s) product_(j=1)^m q_r (y^*_j | x^*_j, D, s), $ <eq:definetti>
where $alpha_r (D, s) > 0$, $sum_(r=1)^R alpha_r (D, s) = 1$, and each conditional density or mass function $q_r (dot | x^*_j, D, s)$ integrates to one.

Because every factor $l != j$ integrates to one, the marginal law of query $j$,
$ q_j (y^*_j | x^*_j, D, s) = sum_(r=1)^R alpha_r (D, s) q_r (y^*_j | x^*_j, D, s), $
is bitwise invariant to permuting, duplicating or dropping other queries in the block whenever the row kernel for $q_r (dot | x^*_j, D, s)$ reads only $(x^*_j, D, s)$. Conditioning on the shared state index $r$ still couples distinct queries whenever the conditional means $mu_(r,j) = bb(E)[Y^*_j | r]$ vary with $r$. By the law of total covariance, any linear decision functional $L = a_0 + sum_(j=1)^m a_j Y^*_j$ has exact mean and variance
$ bb(E)[L] = a_0 + sum_(r=1)^R alpha_r mu_(r,a), quad op("Var")(L) = sum_(r=1)^R alpha_r sum_(j=1)^m a_j^2 v_(r,j) + sum_(r=1)^R alpha_r (mu_(r,a) - macron(mu)_a)^2, $ <eq:linear-moments>
where $v_(r,j) = op("Var")(Y^*_j | r)$, $mu_(r,a) = sum_(j=1)^m a_j mu_(r,j)$ and $macron(mu)_a = sum_(r=1)^R alpha_r mu_(r,a)$. Evaluating @eq:linear-moments takes $O(R m)$ operations without Monte Carlo draws.

== Solving the conjugate core before learning the residual

Suppose the visible specification supplies $H >= 1$ candidate designs ${(X_h, Q_h, mu_(0,h), P_(0,h), a_(0,h), b_(0,h), pi_h)}_(h=1)^H$ with prior weights $pi_h > 0$. A single linear model uses $H = 1$; a media-mix model over a grid of adstock decays and Hill half-saturation points @jin2017bayesian or a discrete model-averaging problem supplies $H > 1$ precomputed feature matrices aligned with the context and query rows.

For each candidate $h$, conditioning on the context solves the weighted ridge system
$ P_h = P_(0,h) + X_h^top W X_h, quad hat(beta)_h = mu_(0,h) + P_h^(-1) X_h^top W (y - X_h mu_(0,h)), $
with $W = op("diag")(w_1, dots, w_n)$. When $P_h$ is well conditioned, we factor $P_h = L_h L_h^top$ by Cholesky decomposition; when collinearity drops a Cholesky diagonal entry below $10^(-5)$ of the largest diagonal scale, we factor the stacked matrix $mat(delim: "[", L_(0,h)^top; W^(1/2) X_h)$ by Householder QR instead of adding an arbitrary ridge penalty. With residual energy $E_h = (y - X_h hat(beta)_h)^top W (y - X_h hat(beta)_h) + (hat(beta)_h - mu_(0,h))^top P_(0,h) (hat(beta)_h - mu_(0,h))$, shape $a_h = a_(0,h) + n / 2$ and scale $b_h = b_(0,h) + E_h / 2$, the observation-space marginal log-evidence $ln p(y | X_h)$ is exact for both unknown Normal-Inverse-Gamma variance and known Gaussian noise $sigma_h$. For Bernoulli contexts we run five damped iteratively reweighted least-squares updates around the prior precision; for continuous contexts we also compute a two-step Student-$t(4)$ working-weight fit $hat(beta)_(h,"rob")$ so the query features expose outlier pull on $hat(beta)_h$.

To assign $R_h = 2 K_h$ latent states to candidate $h$, we whiten the context rows $tilde(x)_(h,i) = L_h^(-1) x_(h,i)$ and extract the $K_h$ leading unit eigenvectors $v_(h,1), dots, v_(h,K_h)$ of the whitened Gram matrix $sum_(i=1)^n w_i tilde(x)_(h,i) tilde(x)_(h,i)^top$, orienting each eigenvector by its largest-magnitude entry so permuting context rows cannot flip state signs. For query $j$ with whitened design $u_(h,j) = L_h^(-1) q_(h,j)$ and baseline variance scale $kappa_h$ ($sigma_h^2$ for known noise, $b_h / (a_h - 1)$ when $a_h > 1$, and $b_h / a_h$ otherwise), the $k$-th antipodal state pair shifts the query mean by
$ Delta_(h, 2k - 1, j) = -sqrt(K_h kappa_h) chevron.l u_(h,j), v_(h,k) chevron.r, quad Delta_(h, 2k, j) = +sqrt(K_h kappa_h) chevron.l u_(h,j), v_(h,k) chevron.r, $
and returns the uncaptured subspace variance $o_(h,j) = max(0, norm(u_(h,j))_2^2 - sum_(k=1)^(K_h) chevron.l u_(h,j), v_(h,k) chevron.r^2)$ to the within-state emission variance:
$ v_(h,"cond",j) = kappa_h (w_(q,j)^(-1) + o_(h,j)). $ <eq:variance-split>
Adding the uniform-pair between-state variance $frac(1, 2 K_h) sum_(r=1)^(2 K_h) Delta_(h,r,j)^2 = kappa_h sum_(k=1)^(K_h) chevron.l u_(h,j), v_(h,k) chevron.r^2$ to $v_(h,"cond",j)$ recovers the exact conjugate marginal variance $kappa_h (w_(q,j)^(-1) + norm(u_(h,j))_2^2)$ for any rank $K_h >= 0$, while preserving all cross-query covariances along the captured $K_h$ posterior axes.

Two residual networks with 16 hidden units refine this analytic baseline. A context-only gate network maps a 16-feature summary token $t_(h,r)$ to a log-weight adjustment added to the analytic log-evidence offset $ln pi_h + ln p(y | X_h) - ln R_h$. A row-wise emission head maps the 32-feature vector $(t_(h,r), z_(h,r,j))$ (containing whitened leverage, kernel-weighted local context residual moments, same-group shrinkage summaries and the robust-minus-conjugate prediction difference) to cell logit residuals added to a logistic-CDF discretization of the state's baseline location and scale. Meta-training minimizes the smooth block negative log-likelihood of @eq:definetti with clipped `AdamW`.

== Noiseless structural contrasts versus noisy observations

Counterfactual budget questions introduce a distinction that ordinary regression interfaces miss. Predicting next quarter's observed revenue in a marketing mix model requires including future demand-shock variance $kappa_h w_(q,j)^(-1)$. Estimating incremental return on ad spend (ROAS) between an alternative spend plan $x^((1))$ and baseline spend $x^((0))$, however, targets the noiseless expectation difference
$ Delta mu_j = (phi_h (x_j^((1))) - phi_h (x_j^((0))))^top beta_h = (Delta q_(h,j))^top beta_h $
divided by incremental spend, where additive observation noise cancels.

Treating $Delta q_(h,j)$ as a noisy observable query breaks both scale and variance. @eq:variance-split adds observation variance $kappa_h w_(q,j)^(-1)$ to a noiseless linear functional of $beta_h$. Worse, standardizing the output by the mean and standard deviation of historical revenue $y_(1:n)$ centers the bar grid near total revenue (around $2.0$ with spread $1.0$), whereas weekly lift from a $20%$ channel shift has magnitude $0.01$ to $0.05$. Every state's contrast distribution falls inside a single interior bar twenty times wider than the effect being estimated.

When the visible specification sets `latent = true`, `DeFinettiEpistemicPFN` omits $w_(q,j)^(-1)$ from @eq:variance-split (flooring standardized conditional scale at $10^(-3)$, one two-hundred-fiftieth of a bar width, when $o_(h,j) = 0$) and standardizes each query $j$ by its analytic mixture contrast mean and epistemic standard deviation across the candidate bank:
$ mu_("lat",j) = sum_(h=1)^H w_h (Delta q_(h,j))^top hat(beta)_h, quad sigma_("lat",j) = sqrt(sum_(h=1)^H w_h (kappa_h norm(u_(h,j))_2^2 + ((Delta q_(h,j))^top hat(beta)_h - mu_("lat",j))^2)), $
with $w_h prop pi_h p(y | X_h)$. Because $(mu_("lat",j), sigma_("lat",j))$ depends only on the context and query $j$'s own row, per-query contrast scaling keeps exact query-permutation and query-deletion invariance. In our media-mix benchmarks, enabling `latent = true` cut `NumenomicsPFN` counterfactual ROAS continuous ranked probability score (CRPS) from $0.446$ to $0.045$--$0.056$.

= Heavy-tailed Lomax bars, dyadic tickets and BalancedCoupling

== Piecewise-uniform bars with Lomax wings

Bounded Riemann bars assign zero density outside $[b_0, b_K]$, and half-normal edge bars @muller2022transformers penalize heavy-tailed Student-$t$ outliers quadratically. On a standardized knot grid $b_0 < b_1 < dots < b_K$ (32 equal interior bars on $[-4, 4]$ by default), we assign uniform conditional density $m_i / (b_i - b_(i-1))$ on each interior bar $[b_(i-1), b_i)$ for $i in {1, dots, K}$ and Pareto/Lomax tail densities with scales $lambda_L, lambda_R > 0$ and integer tail exponents $nu_L, nu_R >= 2$ on the two wings:
$ f(u) = cases(
  m_0 frac(nu_L, lambda_L) (1 + frac(b_0 - u, lambda_L))^(-nu_L - 1) & "if" u < b_0 ",",
  frac(m_i, b_i - b_(i-1)) & "if" b_(i-1) <= u < b_i ",",
  m_(K+1) frac(nu_R, lambda_R) (1 + frac(u - b_K, lambda_R))^(-nu_R - 1) & "if" u >= b_K "."
) $ <eq:lomax-bar>
Exponents $nu >= 2$ ensure finite means everywhere; $nu >= 3$ ensures finite closed-form within-cell variance $lambda^2 nu / ((nu - 1)^2 (nu - 2))$ for @eq:linear-moments, while `linear_moments` returns `None` for variance whenever a positive-mass wing has $nu = 2$. Every quantile inverts in closed form via `expm1`, and integrating the squared cumulative distribution error gives an exact $O(K)$ closed-form CRPS: each interior bar contributes two cubic pieces split at $op("clamp")(u, b_(i-1), b_i)$, and a wing of mass $p$, scale $lambda$, exponent $nu > 1$ and exceedance $x >= 0$ contributes
$ C_"wing" (p, lambda, nu, x) = frac(p^2 lambda, 2 nu - 1) + x + frac(2 p lambda, nu - 1) ((1 + x / lambda)^(1 - nu) - 1). $

For observable continuous tasks (`latent = false`), we fit an order-invariant affine response scale $y = mu_D + sigma_D u$ from sorted context outcomes alone, falling back to the declared prior center and scale when $n = 0$ or when all context outcomes are equal.

#proposition(title: "Positive affine pushforward equivariance")[
  If context outcomes, prior mean predictions and prior scale parameters undergo a positive affine transformation $y mapsto c + s y$ ($s > 0$), context-only standardization produces identical standardized tokens and cell masses, shifting predicted quantiles to $c + s Q(p)$, scaling CRPS by $s$ and shifting log-densities by $-ln s$.
]

Context-only scaling carries a real trade-off that shows up in our model-averaging stress test (`pfn_bma_v1`): when context covariates lie inside $[-0.2, 0.2]$ so $sigma_D$ is narrow, queries that extrapolate tenfold to $x^* in {plus.minus 1.5, plus.minus 2.0}$ produce standardized responses $|u| > 4$ inside a single Lomax wing, losing interior bar resolution even when the latent state weights identify the true quadratic sign.

== Positivity-preserving $2^24$-dyadic anchoring and integer TV witnesses

Floating-point softmax probabilities can underflow to zero, yielding infinite log-loss in the tails and letting summation order create small inconsistencies between density evaluation, cumulative distribution queries and random draws. At deployment we map any $K$-cell distribution ($1 <= K <= M$) with monotone floored cumulative prefixes $0 = C_0 <= C_1 <= dots <= C_K = M$ onto the dyadic denominator $M = 2^24 = "16,777,216"$ via
$ A_i = i + floor(frac((M - K) C_i, M)), quad d_i = A_(i+1) - A_i, $ <eq:dyadic-anchor>
computed in 64-bit integer arithmetic by the right shift `i + (((M - K) * c_i) >> 24)`.

Since $C_i <= C_(i+1)$ and $0 <= (M - K) C_i < 2^48$, the shift formula cannot overflow 64-bit unsigned integers, satisfies $A_0 = 0$ and $A_K = M$, enforces $d_i >= 1$ in every cell (a $2^(-24)$ positivity floor), and partitions the ticket space ${0, 1, dots, M - 1}$ into disjoint half-open intervals $[A_i, A_(i+1))$. Applying @eq:dyadic-anchor to both gate counts $g_r$ and state-conditional cell counts $d_(r,j,i)$ represents every marginal cell probability $sum_(r=1)^R g_r d_(r,j,i) / M^2$ as an exact integer numerator over $M^2 = 2^48$.

When a downstream application demands a certified error bound on a finite outcome partition, we can check the network's dyadic table against an independently computed discrete target without trusting any learned weight. Given unnormalized target bin masses $N_i$ with total $Z = sum_i N_i > 0$ and released counts $Q_i$ with total $S = sum_i Q_i > 0$, finite-partition total variation equals
$ op("TV")(p, q) = frac(1, 2) sum_i abs(frac(N_i, Z) - frac(Q_i, S)) = frac(sum_i abs(S N_i - Q_i Z), 2 S Z). $
We first divide $(N, Z)$ and $(Q, S)$ by their greatest common divisors; whenever the reduced totals satisfy $Z, S <= M$ (such as $M$-ticket tables or $M^2$-denominator marginals whose common factor reduces to at most $M$, returning `UnsupportedScale` otherwise) and the rational tolerance $A / B$ has $1 <= B <= 32767$, testing $op("TV")(p, q) <= A / B$ reduces to the overflow-free 64-bit integer test $B D <= 2 A S Z$ with $D = sum_i |S N_i - Q_i Z|$. If the candidate bank omits peripheral model families whose unnormalized evidence is bounded above by $U >= Z_"omit"$ while retained evidence satisfies $L <= Z_"ret"$, the full-posterior finite-event distance is bounded by $(D L + 2 S Z U) / (2 S Z (L + U))$, verified in 128-bit integer arithmetic.

== BalancedCoupling and its orthogonal-query limit

Can we turn $m$ one-dimensional dyadic marginals $d_j in bb(N)^K$ ($sum_i d_(j,i) = M$) into a joint $R$-state table (@eq:definetti) with uniform gates $g_r = M / R$ ($R | M$) that introduces cross-query dependence without training any parameters and without altering a single marginal ticket?

#theorem(title: "Exact marginal conservation of BalancedCoupling")[
  Fix $R >= 1$ dividing $M$, a dyadic cell-count vector $d = (d_1, dots, d_K)$ with $d_i >= 1$ and $sum_(i=1)^K d_i = M$, a state permutation $pi$ of ${0, dots, R - 1}$ obtained by sorting query state scores $s_(0,j), dots, s_(R-1,j)$, and a coupling strength $rho in [0, 1]$. Set $w_i = floor(rho (d_i - 1))$, $W = sum_(i=1)^K w_i$ and $B_i = R sum_(l < i) w_l$, and define
  $ T_(pi(u), i) = d_i - w_i + abs([u W, (u + 1) W) inter [B_i, B_(i+1))) $
  for $u in {0, dots, R - 1}$ and $i in {1, dots, K}$. Every entry satisfies $T_(r,i) >= 1$, every state row sums to $sum_(i=1)^K T_(r,i) = M$, and the uniform mixture over the $R$ rows reproduces the original marginal exactly:
  $ sum_(r=0)^(R-1) T_(r,i) = R d_i, quad frac(1, M^2) sum_(r=0)^(R-1) frac(M, R) T_(r,i) = frac(d_i, M). $
]

#proof[
  Since $w_i <= d_i - 1$, $T_(r,i) >= d_i - w_i >= 1$. For fixed rank $u$, the intervals ${[B_i, B_(i+1))}_(i=1)^K$ partition $[0, R W)$, so summing their intersections with $[u W, (u + 1) W) subset.eq [0, R W)$ yields length $W$ and $sum_i T_(pi(u), i) = sum_i d_i - W + W = M$. For fixed cell $i$, the $R$ intervals ${[u W, (u + 1) W)}_(u=0)^(R-1)$ partition $[0, R W) supset.eq [B_i, B_(i+1))$, so summing their intersections over $u$ yields $B_(i+1) - B_i = R w_i$ and $sum_r T_(r,i) = R (d_i - w_i) + R w_i = R d_i$.
]

Selecting $rho in {0, 1/8, dots, 1}$ per query to match the analytic variance across state means gives a training-free joint predictor (`BalancedCoupling`) whose marginals match its $rho = 0$ independent counterpart ticket for ticket.

Testing `BalancedCoupling` across diverse designs reveals a sharp geometric limitation. Along an interrupted time series where future weeks load onto the same trend and seasonal directions, `BalancedCoupling` lowers both joint energy and cumulative-lift CRPS relative to `DiagonalPFN`. On four-query isotropic Normal-Inverse-Gamma regression (`pfn_nig_v1`), however, `BalancedCoupling` *worsens* per-response joint negative log-likelihood by $0.121$ nats compared with its own marginals (@tab:coupling). Sorting $R = 8$ states along query 1 confines each state to a $1 / 8$ quantile band of $Y^*_1$. When query 2 points along an orthogonal posterior direction, the true joint density of $(Y^*_1, Y^*_2)$ is roughly circular, yet eight states can occupy at most eight of the sixty-four $(1/8) times (1/8)$ quantile squares, leaving the other fifty-six squares near the $1 - rho$ floor. `DeFinettiEpistemicPFN` avoids this support starvation because each latent state keeps smooth conditional dispersion $v_(h,"cond",j)$ rather than partitioning a 1D marginal into narrow quantile bands.

= Three traps in evaluating joint predictive approximations

Comparing explicit predictive laws against Markov chain Monte Carlo particle tables exposed three evaluation biases that distort rankings if left uncorrected.

== Monte Carlo V-statistic bias on continuous predictive laws

For a predictive distribution $P$ on $RR^m$ and realized outcome $y in RR^m$, the energy score @gneiting2007strictly
$ op("ES")(P, y) = bb(E)_(X tilde.op P) norm(X - y)_2 - frac(1, 2) bb(E)_(X, X' tilde.op P) norm(X - X')_2 $ <eq:energy>
is strictly proper whenever $P$ has finite first moment. When a sampler such as `NumPyHMC` or `Laplace` submits a discrete weighted particle distribution $hat(P) = sum_(s=1)^S w_s delta_(X_s)$, the exact energy score of $hat(P)$ is the empirical V-statistic $sum_s w_s norm(X_s - y)_2 - frac(1, 2) sum_(s,t) w_s w_t norm(X_s - X_t)_2$, including the $s = t$ zero diagonal; duplicating every particle at half weight leaves the score unchanged.

When a method instead submits a continuous or discrete bar law $P$ (`JointPredictiveLaw` or `AnalyticLaw`) and the *referee* draws $S$ independent samples $X_1, dots, X_S tilde.op P$ to estimate @eq:energy, plugging those draws into the V-statistic divides $S(S - 1)$ nonzero off-diagonal distances by $S^2$, giving expectation
$ bb(E)[accent(op("ES"), hat)_"V" (X_(1:S), y)] = op("ES")(P, y) + frac(1, 2 S) bb(E)_(X, X' tilde.op P) norm(X - X')_2. $
The extra $+frac(1, 2S) bb(E) norm(X - X')_2$ term penalizes spread and breaks strict propriety at finite $S$ @ferro2014fair. Under standard-normal truth $Y tilde.op cal(N)(0, 1)$ with $S = 16$ referee draws, an under-dispersed forecast $cal(N)(0, 0.885^2)$ achieves a better expected V-statistic score than the true law $cal(N)(0, 1)$. Averaging the pair term over the $S(S - 1)$ off-diagonal pairs ($S >= 2$) restores exact unbiasedness $bb(E)[accent(op("ES"), hat)_"U" (X_(1:S), y)] = op("ES")(P, y)$ for both multivariate energy and 1D sampled decision CRPS ($0.5588$ at $sigma = 1$ versus $0.5606$ at $sigma = 0.885$ across 20,000 paired trials). Our referee applies this off-diagonal U-statistic to referee-sampled IID draws from decoded laws and prior-only negative controls, while keeping the exact weighted V-statistic for submitted `ParticleLaw` tables.

== Row-sharing bias in marginal-shuffle controls

To check whether a joint law improves on its own marginals, it is common to form a marginal-shuffle baseline by randomly permuting each column of an $S times m$ sample matrix. Applying the off-diagonal U-statistic to column-permuted rows fails unbiasedness because the permuted rows are dependent: when coordinates $1$ and $2$ are correlated under $P$, permuted row $1$ can draw coordinate $1$ from original sample $a$ while permuted row $2$ draws coordinate $2$ from that same sample $a$.

On our two-state correlated Bernoulli fixture on ${0, 1}^2$ with uniform state weights and conditional marginals $(15/16, 1/16)$ and $(1/16, 15/16)$, the product of marginals $P_1 times.o P_2$ is uniform on ${0, 1}^2$, with exact energy score $(2 + sqrt(2)) / 8 approx 0.426777$ at $y = (0, 1)$. Exact enumeration over all $S = 2$ draw pairs and column permutations gives expected U-statistic shuffled energy $0.449659$. Sampling $S$ fresh independent rows directly from the product of marginals $product_(j=1)^m P_j$ before applying the U-statistic restores exact expectation $(2 + sqrt(2)) / 8 = 0.426776695dots$ for all $S >= 2$.

== Exchangeability boundaries for split conformal trajectory thresholds

Simultaneous trajectory coverage across $m$ queries can be calibrated using one scalar nonconformity score per task,
$ S(q, y^*_(1:m)) = max_(1 <= j <= m) max(Q_j (alpha / 2) - y^*_j, y^*_j - Q_j (1 - alpha / 2)), $
where $Q_j$ is the $j$-th marginal quantile of $q$. For dyadic miscoverage $alpha = a / M$ ($1 <= a < M$) and $n$ calibration tasks ($1 <= n < 2^32$), the order-statistic rank
$ k = ceil(frac((n + 1)(M - a), M)) = (n + 1) - floor(frac((n + 1) a, M)) $
(evaluated as `(n + 1) - (((n + 1) * a) >> 24)`) guarantees finite-sample coverage $bb(P)(S(q, Y^*_(n+1)) <= S_((k))) >= 1 - alpha$ whenever $(S_1, dots, S_n, S_(n+1))$ are exchangeable @lei2018distribution.

Separate random number streams do not make tasks from different generative families exchangeable. Calibrating $S_((k))$ on 400 conjugate linear-regression tasks (`pfn_nig_v1`) and evaluating on 400 Gaussian-process tasks (`pfn_gp_v1`) at nominal $90%$ coverage yields $84.25%$ empirical coverage because an eight-knot linear bank misses short-lengthscale Gaussian-process variation between knots. Our harness therefore draws calibration tasks from the matched family when evaluating a single registered `dev` target (reporting `calibrated_trajectory_coverage` with `conformal_guarantee = true`), and keeps held-out `val` and `holdout` labels untouched during setup by calibrating on `dev` only and reporting `transfer_trajectory_coverage` (`conformal_guarantee = false`).

= Ten-family empirical evaluation

We evaluate `DeFinettiEpistemicPFN` (`NumenomicsPFN`, implemented in Rust and driven over a persistent `numenomics.pfn_worker.v1` JSON Lines subprocess) across ten synthetic and semi-synthetic task families in `apin` (`apin.pfn_ppd.v1`). To prevent meta-training leakage, the split registry assigns structural `family_key` groups with zero overlap across seven public `dev` targets (`pfn_nig_v1`, `pfn_bma_v1`, `pfn_pool_v1`, `pfn_glmm_v1`, `pfn_mmm_grid_v1`, `pfn_mmm_v1`, `pfn_robust_v1`), one `val` target (`pfn_gp_v1`) and two `holdout` targets (`pfn_its_v1`, `pfn_synth_v1`). Six Grade A targets admit closed-form exact joint posterior predictive distributions (`ExactBayesOracle`: multivariate Student-$t$, finite Student-$t$ mixtures and exact Gaussian-process Schur complements). Four non-conjugate Grade C targets (logistic grouped GLMM, positive nonlinear two-channel MMM with continuous adstock/Hill priors, heteroscedastic Student-$t$ regression and simplex-donor synthetic control with AR(1) errors) have exact ground-truth trajectories and counterfactual contrasts without an analytical posterior oracle, and are quarantined from reference-normalized `open_score` aggregation.

Both learned PFN contenders (`NumenomicsPFN` and the Python `DiagonalPFN` baseline) train under meter on the same $256$ tasks drawn round-robin from the seven `dev` families (`batch_size = 16`, giving $16$ clipped `AdamW` steps in $0.9$--$1.3$ seconds on CPU for `NumenomicsPFN`), and never access `val` or `holdout` tasks during training or calibration. Evaluation runs $K = 25$ paired tasks per family ($K = 10$ for `NumPyHMC` on the two 104-week media-mix families) with $S = 256$ predictive draws. Every contender completed all tasks with zero failures.

#figure(
  text(size: 7.5pt)[
    #{
      let rows = ()
      for r in data.energy_table {
        rows.push([#r.label])
        rows.push([#r.split / #r.grade])
        rows.push([#r.energy.ExactBayesOracle])
        rows.push([#r.energy.ConjugateRidge])
        rows.push([#r.energy.DiagonalPFN])
        rows.push([#r.energy.BalancedCoupling])
        rows.push([#r.energy.NumenomicsPFN])
        rows.push([#r.energy.NumPyHMC])
        rows.push([#r.pfn_ms])
        rows.push([#r.hmc_ms (#r.speedup)])
      }
      table(
        columns: (1.68fr, 0.90fr, 0.65fr, 0.65fr, 0.70fr, 0.72fr, 0.70fr, 0.65fr, 0.74fr, 1.32fr),
        align: (left, center, right, right, right, right, right, right, right, right),
        table.header(
          [Family], [Split], [Oracle], [Ridge], [DiagPFN], [Balanced], [NumPFN], [HMC], [PFN ms], [HMC ms],
        ),
        ..rows,
      )
    }
  ],
  caption: [Mean joint predictive energy score (lower is better; unbiased off-diagonal U-statistic on decoded laws, exact empirical score on `NumPyHMC` particles) and warm per-task inference time across all ten families (`seed = 42`, $256$ mixed `dev` training tasks, $256$ draws). Two dashes mark Grade C families without an analytical posterior oracle.],
) <tab:energy>

Once conditioned on a dataset, `NumenomicsPFN` scores and samples an entire query block in $1.02$ to $4.48$ ms on single-candidate families and $24.68$ ms on the 16-candidate media-mix warp bank (@tab:energy, where each task runs `32` latent states across $104$ context weeks and $12$ forecast weeks plus a second pass for the paired spend contrast). That is $8.3 times$ to $91.3 times$ faster than standalone `NumPyHMC` on linear and generalized linear models, $323.5 times$ faster on held-out synthetic control with autoregressive errors ($2.10$ ms versus $680.4$ ms) and $1313.9 times$ faster on nonlinear two-channel marketing mix modeling ($4.48$ ms versus $5.89$ seconds per dataset).

On the 16-candidate media-mix bank (`pfn_mmm_grid_v1`), `NumenomicsPFN` achieves the lowest joint energy in the comparison ($1.0884$, slightly ahead of `ExactBayesOracle` at $1.0940$ and `NumPyHMC` at $1.1038$ under 256-draw Monte Carlo evaluation). On logistic grouped partial pooling (`pfn_glmm_v1`), `NumenomicsPFN` ($0.997$ in $1.19$ ms) beats both `DiagonalPFN` ($1.010$) and `NumPyHMC` ($1.003$ in $109.0$ ms).

#figure(
  text(size: 8.0pt)[
    #{
      let rows = ()
      for r in data.decisions {
        rows.push([#r.family])
        rows.push([#r.method])
        rows.push([#r.decision_crps])
        rows.push([#r.energy])
        rows.push([#r.cov90])
        rows.push([#r.warm_ms])
        rows.push([#r.open_score])
      }
      table(
        columns: (1.5fr, 1.35fr, 0.9fr, 0.9fr, 0.8fr, 0.85fr, 0.85fr),
        align: (left, left, right, right, right, right, right),
        table.header(
          [Family], [Method], [Decision CRPS], [Joint energy], [Cov90], [Warm ms], [Open score],
        ),
        ..rows,
      )
    }
  ],
  caption: [Counterfactual decision accuracy on the four media-mix and quasi-experimental causal families. Decision CRPS scores incremental return on ad spend on the two MMM families (`latent = true`) and cumulative 12-period post-intervention lift on interrupted time series and synthetic control.],
) <tab:decisions>

On the four counterfactual decision tasks (@tab:decisions), `NumenomicsPFN` matches `DiagonalPFN` and `BalancedCoupling` on 16-warp media-mix ROAS CRPS ($0.0564$ versus $0.0567$ and $0.0568$) and beats 10-task `NumPyHMC` ($0.0605$) in one-eighth the wall time ($24.68$ ms versus $204.99$ ms), with $93.0%$ empirical coverage at the nominal $90%$ level. On held-out `Interrupted series` (`pfn_its_v1`), both `NumenomicsPFN` ($1.4981$) and `BalancedCoupling` ($1.4391$) improve cumulative 12-period lift CRPS over `DiagonalPFN` ($1.5204$), which drops cross-period parameter covariance. On held-out `Synthetic control` (`pfn_synth_v1`), where true donor weights lie on the simplex and errors follow an unmodeled AR(1) process, `NumenomicsPFN` reaches $1.3449$ cumulative-lift CRPS in $2.10$ ms, beating `ConjugateRidge` ($1.3919$), `BalancedCoupling` ($1.3935$) and `DiagonalPFN` ($1.4196$) zero-shot. Sampling the exact nonlinear simplex-AR and continuous-Hill likelihoods with `NumPyHMC` lowers decision CRPS further to $1.2267$ on `pfn_synth_v1` and $0.0520$ on `pfn_mmm_v1`, at $323 times$ and $1314 times$ the runtime.

#figure(
  text(size: 8.0pt)[
    #{
      let rows = ()
      for r in data.coupling {
        rows.push([#r.family])
        rows.push([#r.method])
        rows.push([#r.marginal_nll])
        rows.push([#r.joint_nll])
        rows.push([#r.dependence_gain])
        rows.push([#r.energy])
        rows.push([#r.shuffle_energy])
      }
      table(
        columns: (1.35fr, 1.35fr, 0.9fr, 0.9fr, 0.95fr, 0.85fr, 0.95fr),
        align: (left, left, right, right, right, right, right),
        table.header(
          [Family], [Method], [Marg. NLL], [Joint NLL], [Dep. gain], [Energy], [Prod. energy],
        ),
        ..rows,
      )
    }
  ],
  caption: [Marginal versus per-response joint negative log-likelihood (nats; dependence gain is $"Marg. NLL" - "Joint NLL"$) and joint energy versus independent product-marginal energy across four Grade A geometries.],
) <tab:coupling>

Comparing marginal and joint log-likelihoods (@tab:coupling) confirms both geometric effects from Sections 2 and 3. On `NIG linear`, where queries span antipodal and orthogonal feature directions, `BalancedCoupling` preserves sharp 1D marginals ($1.3516$ versus $1.3501$ exact) while losing $0.1214$ nats per response in joint log-likelihood ($1.4730$) from one-dimensional quantile-band concentration. On `BMA quadratic` (`pfn_bma_v1`, where context covariates stay in $[-0.2, 0.2]$ and queries extrapolate tenfold to ${plus.minus 1.5, plus.minus 2.0}$ under an unknown $plus.minus x^2$ curvature sign), `DiagonalPFN` has zero dependence gain ($2.0342$ marginal and joint NLL), whereas `NumenomicsPFN` gains $+0.5485$ nats per response from its shared bimodal latent states ($4.4705$ down to $3.9220$, versus $+0.7465$ for `ExactBayesOracle`) and beats its own independent product on energy ($4.6264$ versus $4.8610$). Its higher absolute NLL on `pfn_bma_v1` ($3.9220$) and `pfn_nig_v1` ($1.4730$) reflects two concrete limits of this prototype: $16$ shared `AdamW` updates across seven `dev` families leave residual bar widths slightly over-dispersed relative to exact Student-$t$ tails, and context-only `ResponseScale` on `pfn_bma_v1` maps the tenfold-extrapolated queries beyond $[-4, 4]$ into the coarse Lomax wings.

On the held-out `Gaussian process` validation target (`pfn_gp_v1`, @tab:energy), all fixed-bank linear methods (`ConjugateRidge`, `DiagonalPFN`, `BalancedCoupling` and `NumenomicsPFN` at $0.510$--$0.519$) trail `ExactBayesOracle` ($0.187$) and `NumPyHMC` ($0.192$), because eight fixed inducing knots across $[-2, 2]$ cannot resolve short-lengthscale RBF or Matérn fluctuations between knots.

#figure(
  text(size: 8.2pt)[
    #{
      let rows = ()
      for r in data.calibration {
        rows.push([#r.family])
        rows.push([#r.split])
        rows.push([#r.pit_ks])
        rows.push([#r.pit_w1])
        rows.push([#r.raw_traj])
        rows.push([#r.post_traj])
        rows.push([#r.regime])
      }
      table(
        columns: (1.5fr, 0.8fr, 0.85fr, 0.85fr, 1.0fr, 1.0fr, 1.0fr),
        align: (left, center, right, right, right, right, center),
        table.header(
          [Family], [Split], [PIT KS], [PIT $W_1$], [Raw 90% traj.], [Post-cal. traj.], [Guarantee],
        ),
        ..rows,
      )
    }
  ],
  caption: [First-query probability integral transform (PIT) Kolmogorov--Smirnov and Wasserstein-1 distances to $op("Uniform")(0, 1)$, alongside raw and post-threshold simultaneous 90% trajectory coverage for `NumenomicsPFN` ($25$ calibration tasks). Only single-family `dev` evaluations carry a split-conformal guarantee.],
) <tab:calibration>

For simultaneous $90%$ trajectory intervals (@tab:calibration), calibrating on $25$ exchangeable `dev` tasks from the matched family raises block coverage on `NIG linear` and `Grouped pooling` from $0.680$ and $0.440$ to $0.920$ and $0.960$ under a finite-sample conformal guarantee. On `Gaussian process` (`val`) and `Interrupted series` (`holdout`), calibration stays restricted to `dev` tasks so no holdout labels are touched during setup, and the report marks the resulting coverage `transfer` rather than conformal.

= Conclusion and next steps

Letting closed-form conjugate and working-precision updates handle conditioning while a De Finetti residual mixture learns heavy-tailed and misspecified corrections gives millisecond joint posterior predictives without discarding cross-query covariance. Separating noiseless structural contrasts (`latent = true`) from noisy future observations matters whenever a PFN scores a counterfactual media-mix or policy change.

Our negative results point directly to the next engineering steps. Adopting leverage-aware per-query analytic scaling on observable tasks (matching the contrast path) will keep high-leverage extrapolation queries such as `pfn_bma_v1` inside the interior bar grid while preserving query-order projectivity. Training beyond $16$ mixed CPU steps and expanding the candidate bank with adaptive spectral or Nyström features should close much of the gap on `pfn_gp_v1` and nonlinear `pfn_mmm_v1`. Where an exact target likelihood is available and the finite-event witness or importance diagnostics detect misspecification outside the candidate bank, the latent-state mixture can warm-start importance sampling or short Hamiltonian Monte Carlo polishing.

#heading(level: 1, numbering: none)[Appendix A. Formal verification scope]

Formal verification in `pudding` covers two layers: Lean 4 proofs of the probability and scoring identities (`CascadeVNext.PriorFittedNetworkSpec` and `CascadeVNext.PriorFittedNetwork`) and captured-MIR equivalence proofs for the eight discrete scalar Rust kernels (`numenomics-sbi::pfn_kernels`, SHA-256 `777c70e3...9a31e89`) checked by `cargo-anneal` under `linux_bwrap` (`ExecSeal Tier 1`).

All fifteen Lean 4 theorems pass `Phase3Audit` using only `propext`, `Classical.choice` and `Quot.sound` (`0 sorry`):
+ *Scoring and projectivity*: conditional block log-score KL decomposition (`conditional_log_score`), query-permutation equivariance (`set_predict_equivariant`), marginal deletion invariance of De Finetti mixtures (`epistemic_projective`) and total covariance decomposition (`epistemic_covariance_sum`).
+ *Lomax bar calculus*: nonnegativity and unit integral of the Lomax-winged bar density (`bar_law`), partition log-regret decomposition (`partition_log_regret`), closed-form CRPS integrals on linear segments and Lomax wings (`crps_linear_piece`, `crps_lomax_wing`) and positive affine pushforward equivariance (`positive_affine_predictive`).
+ *Dyadic accounting, transport and witnesses*: positivity and exact sum conservation $sum_i d_i = M$ of the $2^24$-dyadic anchoring map (`dyadic_anchor_simplex`), unique half-open ticket ownership (`unique_ticket`), split-conformal dyadic rank validity (`dyadic_order_rank`), integer total-variation acceptance equivalence (`integer_tv_iff`), omitted-family total-variation bound (`omitted_family_tv`) and exact marginal conservation of `BalancedCoupling` (`balanced_coupling_preserves_marginals`).

For the Rust implementation, `cargo-anneal` captures the compiler's Mid-Level Intermediate Representation for all eight functions in `pfn_kernels.rs` (`context_key`, `prefix_step`, `positive_endpoint`, `mass_delta`, `owns_ticket`, `conformal_rank`, `tv_term` and `tv_accept`) and replays their specification proofs across 4,387 kernel declarations (`0 sorry`). Continuous integration also runs two negative Rust mutants (`m5_pfn_owns_ticket_rust`, which changes `t < hi` to `t <= hi`, and `m6_pfn_tv_accept_rust`, which weakens `b * d <= 2 * a * s * z`) and confirms that both fail in the `audit` phase with `proof_failed`.

These proofs do not cover IEEE-754 floating-point roundoff in `faer` Cholesky/QR solves or `ResMlp` evaluations, `AdamW` training convergence, or prior misspecification outside the candidate bank when no independent omitted-evidence upper bound $U$ is supplied.

#bibliography("references.bib", title: "References", style: "ieee")

#heading(level: 1, numbering: none)[Availability]

Companion open-source repositories contain the #link("https://github.com/Numenomics/numenomics")[Rust `numenomics-sbi::pfn` engine and `pfn_worker`], #link("https://github.com/Numenomics/pudding")[Lean 4 and `cargo-anneal` MIR proofs], and #link("https://github.com/Numenomics/apin")[`apin_eval.pfn_ppd` benchmark suite].

#heading(level: 1, numbering: none)[AI Assistance Disclosure]

This work was developed with research, formal verification, implementation and drafting assistance from automated AI coding and reasoning systems.
