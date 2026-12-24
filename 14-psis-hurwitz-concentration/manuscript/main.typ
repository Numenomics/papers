#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: [#set par(justify: false)
    #set text(hyphenate: false)
    Midpoint Bias and Clipping in Pareto‑Smoothed~Importance~Sampling],
  authors: ((name: "Maximilian Scholz"),),
  venue: "Working Preprint",
  abstract: [
    We derive the finite-sample bias and variance of an oracle version of Pareto-smoothed importance sampling (PSIS) for independent Pareto weights. Replacing the largest $M$ of $S$ weights by midpoint quantiles discards information about the sample maximum, which clipping then reintroduces. By conditioning on the threshold order statistic, we show that the leading midpoint bias is independent of $M$ and that clipping contributes a Fréchet variance term of order $S^(2k-2)$ for tail index $1/2 < k < 1$. In 91 comparisons of normalizing constant estimates, an exploratory fitted correction increased root mean squared error over fitted PSIS by more than 5% in 0 of 39 cells at $k <= 0.6$, 5 of 13 at $k = 0.7$, and 0 of 39 at $k >= 0.8$, with a maximum increase of 12.64%. The oracle admits a unique unbiased offset at each $M$, but correcting the normalizing constant can increase the error of a self-normalized estimate.
  ],
  keywords: ("importance sampling", "order statistics", "Hurwitz zeta function", "extreme value theory", "leave-one-out cross-validation"),
  bib-path: none,
)

#set text(hyphenate: true)
#show table: set text(size: 8pt)
#show heading.where(level: 2): set block(above: 9pt, below: 5pt)
#show heading.where(level: 1): set block(above: 12pt, below: 6pt)
#show table: set par(justify: false)
#set table(inset: (x: 4pt, y: 3pt), stroke: none)
#show figure: set block(spacing: 0.7em)
#show raw: set text(size: 8pt)
#let bias = $op("Bias")$
#let mse = $op("MSE")$
#let rmse = $op("RMSE")$
#let mid = $Zhat_"mid"$
#let capped = $Zhat_"cap"$
#let oracle = $Zhat_delta$

= Introduction

When we leave an observation out of a Bayesian model, we can often estimate its predictive density using draws from the full posterior @vehtari2017practical. The importance ratio for each draw is proportional to the reciprocal likelihood of the omitted observation. A draw that predicts the observation poorly can therefore receive most of the weight. Whether a central limit theorem applies to a case-deletion estimate depends on the moments of these ratios and on the function we average @epifani2008case.

Pareto-smoothed importance sampling (PSIS) fits a generalized Pareto distribution (GPD) to excesses over a high threshold. It replaces the largest ratios by fitted midpoint quantiles and limits each replacement to the largest observed ratio @vehtari2024psis. These two steps use the sample maximum differently. If we knew the conditional tail distribution, we could compute all the replacement quantiles from the threshold alone. Clipping them would still require the maximum. How much bias does the midpoint approximation introduce, and how does clipping change the variance?

We answer both questions for $S$ independent Pareto weights with lower endpoint $a$ and extreme value index $0<k<1$. As the number $M$ of replacements grows, the leading midpoint bias in the estimated normalizing constant is $a (2^k-1) zeta(k) S^(k-1)$, where $zeta$ is the Riemann zeta function. Its coefficient is negative and independent of $M$. For fixed $1/2<k<1$ and $M/S -> 0$, the uncapped variance has order $S^(2k-2) M^(1-2k)$. Clipping removes the decreasing factor $M^(1-2k)$ from the leading variance.

We derive finite-sample probability bounds for the uncapped oracle and find the unique quantile offset that removes its bias. We then assess a fitted approximation to the limiting offset on normalizing constants and self-normalized estimates. The distinction matters in leave-one-out cross-validation (LOO), where changing a weight affects both sums in the predictive density.

= Related work

== What the tail diagnostic measures

#cite(<koopman2009testing>, form: "prose") use extreme value methods to test moment assumptions behind importance sampling. For Pareto weights the variance ceases to exist at $k=1/2$. For a finite sample of $S$ draws, #cite(<vehtari2024psis>, form: "prose") recommend a warning threshold of $min(1-1/(log_10 S),0.7)$. Their analysis of a truncated Pareto mean gives a bias magnitude of order $S^(k-1)$. We derive the coefficient for midpoint replacement and separate the effect of the random cap. Appendix B shows why a 10% relative bias tolerance gives the same sample size term to first order. This calculation uses the true shape. It does not justify the fixed cutoff of 0.7.

The interpretation of a warning depends on the application. In variational inference (VI), #cite(<yao2018yes>, form: "prose") use the tail of the posterior-to-approximation ratio to diagnose the joint approximation. In LOO, each omitted observation defines a separate target. For large data sets, #cite(<magnusson2019bayesian>, form: "prose") combine posterior approximations with subsampling observations. Their subsequent difference estimator uses inexpensive approximations for all observations and estimates the total correction on a subsample @magnusson2020loo. We evaluate every observation in Eight Schools, so the variability in our LOO comparison comes from the posterior draws.

== Which weights change

Truncated importance sampling limits the raw weights at a common threshold @ionides2008truncated. Transformations of large weights also affect subsequent proposals in population Monte Carlo @koblents2015population. Power regularization in adaptive importance sampling replaces $W$ by $W^eta$ in the proposal update @korba2022adaptive. In our comparison we hold the draws fixed. Clipping at the sample maximum would leave every raw weight unchanged. It affects PSIS only when a replacement quantile exceeds that maximum.

We can also change the sampling distribution. A defensive mixture bounds the ratios if one component dominates the target up to a constant @hesterberg1995weighted. Mixture proposals can be combined with control variates @owen2000safe, and the choice of denominator in multiple importance sampling depends on how we sample from the proposals @elvira2019generalized. These methods can change which regions we visit. Changing the plotting positions leaves the sampled locations fixed.

= Methods

== The Pareto oracle

Let $theta_s$ be independent draws from a proposal density $q$ that is positive on the support of an unnormalized density $ptilde$. Write $W_s = ptilde(theta_s)/q(theta_s)$, $Z = EE_q [W]$, and $p = ptilde/Z$. In the oracle model,
$
  PP(W > w) = (w/a)^(-1/k) quad (w >= a > 0), quad 0 < k < 1, quad Z = a/(1-k).
$
Here $k$ is the extreme value index. The mean exists throughout this range, whereas the variance is infinite for $k >= 1/2$.

Order the weights increasingly and fix $1 <= M < S$. The threshold $u = W_((S-M))$ belongs to the lower sum $B = S^(-1) sum_(i=1)^(S-M) W_((i))$. For $0 < delta < 1$, the oracle replaces the $j$th smallest weight above $u$ by $u(1-(j-delta)/M)^(-k)$. Indexing the same quantiles from the largest down gives
$
  oracle = B + M/S u Q_M (k,delta), quad
  Q_M (k,delta) = 1/M sum_(m=0)^(M-1) ((m+delta)/M)^(-k).
$ <eq:oracle>
We denote the midpoint estimate by $mid = Zhat_(1/2)$. The clipped oracle $capped$ takes the minimum of each midpoint replacement and $W_((S))$. Both use the true $k$. A fitted smoother instead estimates the shape and scale of the excesses $W_((S-M+j))-u$.

== Midpoint bias and the choice of offset

#block(breakable: false)[
#theorem(title: "Bias of the uncapped oracle")[
  Put $C = 1/(1-k)$. For any admissible $S,M,k,delta$,
  $
    bias(oracle) = M/S EE[u] (Q_M (k,delta)-C), quad
    EE[u] = a (Gamma(S+1) Gamma(M+1-k))/(Gamma(S+1-k) Gamma(M+1)).
  $ <eq:bias>
  For all $M >= 1$ and $0 < k < 1$, $Q_M (k,1/2) < 1/(1-k)$. Thus the midpoint bias is strictly negative. For fixed $k$ and $delta$, as $M -> infinity$,
  $
    Q_M (k,delta) - C &= zeta(k,delta) M^(k-1) + (delta-1/2)/M \
      &quad - k/(2M^2) (delta^2-delta+1/6) + O(M^(-3)).
  $ <eq:em>
  In particular, with $b_k = zeta(k,1/2) = (2^k-1) zeta(k)$,
  $
    bias(mid) = a S^(k-1) (b_k + O(M^(-1))).
  $ <eq:leading>
]
]

#proof[
  Write $W_s = a U_s^(-k)$ for independent standard uniforms. The uniform order statistic $P = (u/a)^(-1/k) = U_((M+1))$ has the $op("Beta")(M+1,S-M)$ distribution @david2003order. Its negative moments give
  $
    EE[u^r] = a^r (Gamma(S+1) Gamma(M+1-r k))/(Gamma(S+1-r k) Gamma(M+1)) quad (r k < M+1).
  $ <eq:moments>
  Given $u$, the unordered upper observations are independent Pareto draws with scale $u$, independent of the lower observations. Each has conditional mean $C u$. Subtracting the expectation of the raw sample mean gives @eq:bias.

  The midpoint rule strictly underestimates the integral of $x^(-k)$ on each subinterval of $[0,1]$ by strict convexity. On the first subinterval the singularity is integrable since $k < 1$. Summing gives $Q_M (k,1/2) < C$.

  For the expansion, we extend the finite sum identity $M^(1-k) Q_M = zeta(k,delta)-zeta(k,M+delta)$ from $k>1$ by analytic continuation @apostol1976introduction and expand the second Hurwitz zeta function by Euler–Maclaurin summation @olver2010nist. The first three terms in powers of $M+delta$ are $(M+delta)^(1-k)/(k-1)$, $(M+delta)^(-k)/2$, and $k(M+delta)^(-k-1)/12$. Expansion in $1/M$ gives @eq:em. At the midpoint the $1/M$ term vanishes and the next coefficient is $k/24$. Since $EE[u]=a(S/M)^k (1+O(M^(-1)))$ by the gamma ratio expansion, the powers of $M$ in the leading term cancel.
]

#block(breakable: false)[The cancellation concerns the leading term and depends on the model. If $W=b+Y$ for Pareto $Y$ and $b>0$, applying the unshifted rule to $W$ adds $b(M/S)(Q_M-1)$ to the bias for $Y$. This term can dominate @eq:leading when $M asymp S^gamma$ and $gamma>k$. Using the correct conditional quantiles $b+(u-b)(1-p_j)^(-k)$ at $p_j=(j-delta)/M$ removes the extra term.]

The midpoint probabilities $(j-1/2)/M$ coincide with the plotting positions of the type 5 sample quantile in #cite(<hyndman1996sample>, form: "prose"). We use them in the opposite direction. We evaluate a known quantile function on a grid and choose the grid to integrate that function exactly.

#proposition(title: "Finite and limiting offsets")[
  For each $M >= 1$ and $0 < k < 1$ there is exactly one $delta_M^* (k) in (0,1/2)$ with $Q_M (k,delta_M^*)=C$. The corresponding oracle is unbiased. The equation $zeta(k,delta^*)=0$ also has a unique solution in $(0,1/2)$, and for fixed $k$,
  $
    delta_M^* = delta^* + O(M^(-k)), quad
    bias(Zhat_(delta^*)) = a S^(k-1) M^(-k) (delta^*-1/2 + O(M^(-1))).
  $
]

#proof[
  The finite sum is continuous and strictly decreasing in $delta>0$. Its first summand diverges as $delta arrow.b 0$, and the midpoint inequality gives the other endpoint. For the limiting equation, $partial_delta zeta(k,delta)=-k zeta(k+1,delta)<0$ and $zeta(k,delta)=delta^(-k)+zeta(k,1+delta)$. The alternating zeta series gives $zeta(k)<0$ for $0<k<1$, hence $b_k<0$. These signs establish existence and uniqueness. On a closed interval around $delta^*$ inside $(0,1/2)$, @eq:em gives uniform convergence of $M^(1-k) (Q_M-C)$ to $zeta(k,delta)$ with error $O(M^(-k))$. The derivative of the limit stays away from zero there. Bracketing the finite root and applying the mean value theorem gives the offset rate. Substitution in @eq:bias gives the remaining bias.
]

For $Z$, the finite root replaces the tail sum by its conditional expectation $M C u$. We can evaluate this sum without solving for the individual quantiles. Their positions matter for a ratio.

== Exact variance and clipping at the sample maximum

We set $a=1$ for the remaining oracle results. For other scales multiply means by $a$ and variances by $a^2$. Put $n=S-M-1$, $p_0=M/S$, $u_0=p_0^(-k)$, and $Q=Q_M (k,delta)$. Given $u$, the $n$ unordered draws strictly below it have conditional mean $m(u)$ and variance $v(u)$, where
$
  m(u) = (1-P^(1-k))/((1-k)(1-P)), quad
  v(u) = (integral_P^1 x^(-2k) dif x)/(1-P)-m(u)^2.
$
Extend these functions continuously to $u=1$. The conditional mean of the oracle is
$
  g(u) = (n m(u)+(1+M Q)u)/S.
$ <eq:g>

#theorem(title: "Oracle variance")[
  For finite $S$ and $M$ the variance is
  $
    V_delta = Var(oracle) = n/S^2 EE[v(u)] + Var(g(u)).
  $ <eq:var>
  For fixed $k,delta$, let $M -> infinity$ and $M/S -> 0$. Then
  $
    V_delta tilde.op cases(
      k^2 / ((1-k)^2 (1-2k) S) & 0 < k < 1/2,
      log(S/M)/S & k=1/2,
      (1/(2k-1)+C^2) S^(2k-2) M^(1-2k) & 1/2 < k < 1.
    )
  $ <eq:rates>
  In the last case the relative remainder is $O(M^(-(1-k)) + (M/S)^(2k-1))$.

  Let $E tilde.op op("Exp")(1)$, $Y=E^(-k)$, and $Phi_k (y)=sum_(m=0)^infinity ((m+1/2)^(-k)-y)_+$, with $x_+=max(x,0)$. For midpoint smoothing,
  $
    bias(capped) &= S^(k-1) (b_k-EE[Phi_k (Y)] + o(1)), \
    Var(capped) &= S^(2k-2) (Var(Phi_k (Y)) + o(1)) quad (k>1/2).
  $ <eq:clip>
  The variance constant is finite and positive. For $k <= 1/2$, $Var(capped) tilde.op V_(1/2)$.
]

The proof in Appendix A gives a closed form for @eq:var. For $k>1/2$, the relative contribution of the finite body, $O((M/S)^(2k-1))$, can decay slowly near $1/2$. Near $1$, the quadrature error $O(M^(-(1-k)))$ can decay slowly instead. We use exact moments in the numerical comparisons.

For $1/2 < k < 1$, the squared bias of $mid$ accounts for a fraction of mean squared error (MSE) tending to one. The clipped oracle has a different limit,
$
  (bias(capped)^2)/(mse(capped)) -> (b_k-EE[Phi_k (Y)])^2 / ((b_k-EE[Phi_k (Y)])^2 + Var(Phi_k (Y))) < 1.
$ <eq:share>
The variance ratio of clipped to uncapped estimates grows as a constant times $M^(2k-1)$. At $k=1/2$ the uncapped standard deviation is of order $sqrt(log(S/M)/S)$, so the squared-bias share tends to zero for both oracles. The same holds for $k<1/2$.

== Deviations from the conditional mean

For ordinary importance sampling, the second moment of the normalized weight controls finite-sample bounds on the bias and MSE of self-normalized estimates of bounded functions @agapiou2017importance. Information-theoretic lower bounds give necessary sample sizes for accurate importance sampling @sanzalonso2018importance. In particular, #cite(<chatterjee2018sample>, form: "prose") relate the required sample size to $exp(D_"KL" (p || q))$ and fluctuations of the log ratio under $p$. We can compare the chi-squared and Kullback–Leibler divergences directly in our oracle model. Since $p/q=W/Z=(1-k)U^(-k)$ for a standard uniform $U$ under $q$, integration gives
$
  chi^2(p || q) = cases(k^2/(1-2k) quad & k<1/2, infinity quad & k>=1/2),
  quad D_"KL" (p || q) = log(1-k)+k/(1-k).
$
The second moment bound becomes vacuous at $k=1/2$, while the relative entropy remains finite for every $k<1$.

The threshold $u_0$ is the population quantile with exceedance probability $p_0$. We center at $g_0=g(u_0)$, which can differ from both $EE[oracle]$ and $Z$. Define $p(x)=x^(-1/k)$ for $x>=1$, $p_1=(M+1)/S$, and
$
  D(q || p) = q log(q/p)+(1-q)log((1-q)/(1-p)),
$
with the usual continuous extension in $q$ at the endpoints. Write $A(x)=exp(-S D(p_1 || p(x)))$ for $x>u_0$ and $L(x)=exp(-S D(p_0 || p(x)))$ for $1<x<u_0$. For a residual deviation $r>0$ and bound $d>0$, set
$
  H(x,d,r) = exp(-(S^2 r^2)/(2 n v(x) + (2 S d r)/3)).
$

#theorem(title: "Two-sided bounds for the uncapped oracle")[
  Fix $t>0$, $0<eta<1$, and $r=(1-eta)t$. Let $x_+>u_0$ solve $g(x_+)=g_0+eta t$. Then
  $
    PP(oracle-g_0>t) <= A(x_+) + H(x_+,x_+-1,r).
  $ <eq:upper>
  The lower tail is empty for $t>=g_0-g(1)$. Otherwise let $g(x_-)=g_0-eta t$, with $1<x_-<u_0$. For any $x_h>u_0$,
  $
    PP(oracle-g_0 < -t) <= L(x_-) + A(x_h) + H(x_h,m(x_h)-1,r).
  $ <eq:lower>
  At fixed $S,M,k,delta$, the upper probability is $Theta(t^(-(M+1)/k))$ as $t -> infinity$.

  For fixed $k,delta$ and $M -> infinity$, $M/S -> 0$, consider sequences with $t/sqrt(V_delta) -> infinity$ and $t=o(p_0 u_0)$. For some $c>0$ and all sufficiently large $S$,
  $
    PP(|oracle-g_0|>t) <= 4 exp(-c t^2/V_delta).
  $ <eq:moderate>
]

To use these bounds for $Z$, we must account for the distance between the two centers. Splitting the population integral at $u_0$ gives $Z=(1-p_0)m(u_0)+p_0 C u_0$, so
$
  g_0-Z = p_0 u_0 (Q-C) + (u_0-m(u_0))/S.
$ <eq:center>
Thus a bound on $PP(|oracle-g_0|>t)$ also bounds $PP(|oracle-Z|>t+|g_0-Z|)$. Even at the unbiased finite offset the second term in @eq:center remains. It accounts for the observation fixed at the threshold. For the midpoint and $k>1/2$, the distance between centers is of order $S^(k-1)$ and exceeds the standard deviation by a factor of order $M^(k-1/2)$.

The last bound applies only in the stated moderate-deviation range. At $k < 1/2$ this range requires $sqrt(S) p_0^(1-k) -> infinity$. At $k=1/2$ it requires $M/log(S/M) -> infinity$. The polynomial upper tail precludes a global sub-Gaussian bound. Variance-based deviation guarantees for mean estimators such as Catoni's require a finite variance @catoni2012challenging. Under weaker moment assumptions the attainable rates change @lugosi2019mean. Our argument uses the full conditional Pareto law. Appendix B proves Theorem 3 and derives a separate approximation for the relative bias near $k=1$.

== Self-normalized PSIS ratios

For an integrable function $h$, let $N=EE_q [W h(theta)]$, $mu=N/Z$, and $hat(N)=S^(-1) sum_s tilde(W)_s h(theta_s)$, where $Zhat=S^(-1) sum_s tilde(W)_s$. Write $Delta_N=hat(N)-N$ and $Delta_Z=Zhat-Z$. For $Z,Zhat>0$, subtracting the ratios gives
$
  hat(N)/Zhat - mu = (hat(N)-mu Zhat)/Zhat = (Delta_N-mu Delta_Z)/Zhat.
$ <eq:ratio>
For ordinary self-normalized importance sampling, a first-order expansion of the ratio gives the asymptotic variance of the error scaled by $sqrt(S)$ as $EE_q[W^2 (h(theta)-mu)^2]/Z^2$ when the joint second moments exist @owen2013monte @chopin2020introduction. The usual effective sample size based on standardized weights @kong1992note assigns the same value to every $h$ on a common sample. It cannot capture the dependence on $h$ in this variance @elvira2022rethinking.

We can keep the denominator random throughout. Write $D_h=Delta_N-mu Delta_Z$. Provided the expectations exist, @eq:ratio gives
$
  bias(hat(N)/Zhat) &= (EE[D_h])/Z - 1/Z EE[(D_h Delta_Z)/Zhat], \
  mse(hat(N)/Zhat) &= EE[D_h^2/Zhat^2].
$ <eq:risk>
With raw weights the first term in the bias vanishes. Smoothing can change both terms. A common multiplicative error in the two sums cancels exactly. Finite-sample confidence bounds for self-normalized off-policy evaluation also address the random denominator directly @kuzborskij2021confident. Theorem 3 controls only the denominator of the oracle ratio.

#remark(title: "A correction that quadruples squared error")[
  Take $(N,Z)=(5/2,3)$, so $mu=5/6$. The body contributes $(0,1)$ and the tail observation has $h=1$. A tail weight $w$ gives $(hat(N),Zhat)=(w,1+w)$. At $w=3$, $Delta_N=1/2$ and $Delta_Z=1$, so $|Delta_N-mu Delta_Z|=1/3 < 1/2$. Reducing $w$ to $2$ makes $Delta_Z=0$. The two errors are
  $
    3/4 - 5/6 = -1/12, quad 2/3 - 5/6 = -1/6.
  $
  The squared error increases from $1/144$ to $1/36$. Under a point mass on these estimates the errors equal their biases, so removing denominator bias also quadruples ratio MSE.
]

The example is algebraic. It makes no claim about how often a fitted smoother changes the weights this way. For LOO, the predictive density computed by the normalized weighting rule in _loo_ depends on both sums in @eq:ratio with $h(theta)=p(y_i | theta)$ @vehtari2017practical @vehtari2024psis. When we reweight VI draws, each posterior functional has its own numerator. A correction assessed on $Z$ alone therefore needs separate evaluation on the predictive density or posterior expectation of interest.

*Scope of formal verification.* In Lean 4.37.0, `Cascade/Certificates/PsisFiniteSample.lean` (namespace `Cascade.PsisFiniteSample`) proves the strict midpoint inequality (`psis_midpoint_strict_underestimation`) and existence and uniqueness of the finite root (`psis_zero_bias_offset_exists_unique`). The same file proves @eq:ratio (`snis_ratio_error_decomp`) and the strict reversal in the example (`snis_unnormalized_debiasing_reversal`). The factor of four follows from the displayed fractions. All four proofs use only the standard axioms `propext`, `Classical.choice`, and `Quot.sound`. We give mathematical proofs here for the probabilistic identities, Euler–Maclaurin expansion, variance limits and concentration bounds. The Lean file does not formalize these results or the fitted procedure.

== Estimating the tail

For distributions in a maximum domain of attraction, the excess over a sufficiently high threshold admits a GPD approximation after scaling @balkema1974residual @pickands1975statistical. In a peaks-over-threshold fit, lowering the threshold supplies more observations but can increase the approximation error @smith1987estimating. The Pareto oracle removes this tradeoff. Its excess distribution is exactly GPD with shape $k$ and scale $k u$ at every threshold.

Even with an exact GPD, estimates of extreme quantiles depend on the fitting method. #cite(<hosking1987parameter>, form: "prose") compare likelihood, moment and probability-weighted moment estimators in finite samples. Denote the GPD quantile by
$
  G(p;k,sigma) = sigma ((1-p)^(-k)-1)/k,
$
with value $-sigma log(1-p)$ at $k=0$. We use the empirical Bayes estimator of #cite(<zhang2009new>, form: "prose") with the shape shrinkage of #cite(<vehtari2024psis>, form: "prose"). Appendix C treats maximum likelihood separately.

The distinction affects the variance even on exact Pareto samples. For any scale-equivariant smoother using only the threshold and upper observations, let $H_M$ be the average replacement divided by $u$. Conditional Pareto scaling makes $H_M$ independent of $(B,u)$. If $EE[H_M^2]<infinity$, conditioning on $(B,u)$ gives
$
  Var(B+p_0 u H_M) = Var(B+p_0 u EE[H_M]) + p_0^2 EE[u^2] Var(H_M).
$ <eq:fitvar>
The uncapped oracle uses a constant $H_M=Q$. Neither the distribution of a fitted $H_M$ nor its second moment follows from the oracle calculation.

== An exploratory fitted correction

We call the fitted rule Gated HZ-PSIS, where HZ refers to the Hurwitz zeta function. It interpolates between capped fitted PSIS and an uncapped fit with a shifted plotting position. We tuned the smoothstep function and its constants on the benchmark grid. They are heuristic choices. In particular, $s=(1+khat)/sqrt(M)$ supplies a scale for the transition, without a confidence interval interpretation for this empirical Bayes fit.

#block(breakable: false)[
#algorithm(title: "Exploratory correction for fitted weights")[
  1. Set $M=min(floor(S/5),floor(3 sqrt(S)))$. Return the original weights if $M<5$. Otherwise retain the lower weights, compute $u$ and sort the excesses $x_j$ in increasing order. Return the original weights if $x_M=0$.
  2. Fit the GPD to $x_j/x_M$, rescale the estimated scale by $x_M$, and shrink the unadjusted shape $k_0$ to $khat=(M k_0+5)/(M+10)$. Compute $c_j=min(u+G((j-1/2)/M;khat,hat(sigma)),W_((S)))$.
  3. Use $c_j$ for a signed integrand or $khat in.not (0,1)$. Otherwise set $s=(1+khat)/sqrt(M)$, $v=clip((khat-0.5 s-0.68)/0.12,0,1)$, and $alpha=v^2 (3-2v)$. If $alpha=0$, use $c_j$.
  4. Set $r=(1-khat)/(1.5 s)$, $lambda=r^2/(1+r^2)$, and $k_e=min(khat,0.96)$. With $d(k)$ the numerical approximation to $delta^* (k)$, compute
     $
       delta_r &= (1-lambda)/2 + lambda d(max(0,min(khat,1-0.5 s))), \
       a_j &= u+G((j-delta_r)/M;k_e,hat(sigma)).
     $
     Replace the upper weights by $(1-alpha)c_j+alpha a_j$ and restore the original ordering.
]
]

The gate uses the estimated shape. We group simulation results by the true shape. In particular, the gate can activate on a sample generated with $k=0.7$, and it returns to capped PSIS if $khat >= 1$. For a signed integrand, equality with PSIS follows by construction.

== Simulation design

We compare estimates on the same draws within each replicate. For a target $T$ we report $rmse=(R^(-1) sum_(r=1)^R (hat(T)_r-T)^2)^(1/2)$ and relative RMSE $rmse/abs(T)$. An RMSE increase above 5% means that the ratio of the method's RMSE to fitted capped PSIS RMSE exceeds $1.05$ before rounding. This is a descriptive cutoff. We estimate Monte Carlo standard errors (SEs) of differences by the paired delta method, retaining the covariance of the two squared errors.

For the oracle study we draw $W=U^(-k)$ at $k in {0.30,0.50,0.60,0.70,0.80,0.85,0.90}$ and use the tail length in Algorithm 1. We also vary $M$ at fixed $S$. To compare bias and RMSE crossings, we vary $k$ from $0.30$ to $0.94$ in steps of $0.02$ and linearly interpolate the first crossing of each relative error tolerance. For the probability bounds we draw 5,000 samples of size 2,000 at each of $k=0.30,0.50,0.70,0.85$ and compare tail frequencies with the bounds on 30 logarithmically spaced deviations per shape.

We use the same seven shapes as in the oracle study for three families of weights. The first is Pareto with unit scale. For the second we draw $theta$ from $Normal(0,1)$ and use the density ratio for a $Normal(0.5,(1-k)^(-1))$ target, with variance as the second parameter. For the third we draw from $t_10$ and target $t_(10(1-k))$. Both density ratios have $Z=1$. For Gaussian draws we also estimate $EE_p [theta^2]$ and $EE_p [tanh(theta)]$. For Student draws we estimate $PP_p (|theta|>1)$. We compute the reference for $tanh$ by adaptive quadrature and the other two from the target variance and distribution function.

In addition to raw weights, we use truncation at $sqrt(S) bar(W)$ (TIS) @ionides2008truncated. We compare the gate with the uncapped shifted quantiles $a_j$, with and without clipping at the sample maximum, and with midpoint quantiles using either $khat$ or $k_e$. A further comparison rescales the midpoint excesses at $k_e$ so their average moves a fraction $lambda$ toward $hat(sigma)/(1-k_e)$. For $Z$ we also substitute this last mean directly. For $tanh$ we smooth $W h_+$ and $W h_-$ separately and divide the difference of the sums by the sum of smoothed $W$, with $h_+=max(h,0)$ and $h_-=max(-h,0)$ @vehtari2024psis.

== Bayesian examples

We use the Eight Schools data @rubin1981estimation with $y_i | theta_i tilde.op Normal(theta_i,s_i^2)$ and $theta_i | mu,tau tilde.op Normal(mu,tau^2)$. We assign $mu tilde.op Normal(0,5^2)$ and a half-Cauchy prior of scale 5 to $tau$. In a separate high-leverage stress case we change only $(y_1,s_1)$ from $(28,15)$ to $(48,9)$. After integrating out the school effects, we evaluate full and leave-one-out marginal likelihoods by quadrature. We sample the hyperparameters independently from the normalized quadrature weights and the school effects from their conditional normal distributions. For each school we smooth inverse likelihoods and compute the log of the normalized predictive density. The total is the sum of the eight log predictive densities.

We also estimate $log Z$ and a posterior mean using Gaussian proposals for two simulated models. In a six-parameter logistic regression we use either the reciprocal diagonal of the negative log posterior Hessian $H$ at the mode or $0.85^2 H^(-1)$ as the proposal covariance. In a 22-parameter hierarchical model with Student-$t_4$ group effects we use the Laplace approximation. These examples assess importance sampling after a Gaussian approximation. We did not fit a variational family or run Markov chains. Appendix D gives budgets, seeds, and model details.

= Results

== Oracle moments and tail probabilities

At $S=10,000$, we varied $M$ from 100 to 2,000. The empirical bias divided by the leading term in @eq:leading ranged from 0.955 to 1.016. Over the same 16 cells, the ratio of empirical to exact variance ranged from 0.929 to 1.072. Replacing the midpoint by the exact finite root reduced RMSE by a factor of up to 20.0 in this oracle experiment.

#figure(
  image("../results/figures/fig1_hurwitz_bias_variance.svg", width: 100%,
    alt: "The leading absolute bias stays constant as the tail length grows. The standard deviation falls. Squared bias accounts for a larger share of error at higher tail indices."),
  caption: [Midpoint smoothing of Pareto weights. Top, points summarize 1,200 replicates at $S=10,000$. Lines give the leading absolute bias from @eq:leading and the exact standard deviation from @eq:var of the uncapped oracle, both relative to $Z$. Bars show $± 1.96$ Monte Carlo SEs for absolute bias and often lie within the points. Both axes are logarithmic. Bottom, empirical squared-bias shares for the oracle and fitted smoothers with $M$ as in Algorithm 1. The horizontal axis is logarithmic. The dotted line indicates equal contributions of squared bias and variance.],
) <fig:moments>

For $k >= 0.70$ and $500 <= S <= 200,000$, empirical bias divided by exact bias ranged from 0.981 to 1.018, and empirical variance divided by exact variance ranged from 0.927 to 1.053. Across all seven shapes at these sample sizes the variance ratios ranged from 0.917 to 1.058. The estimated decay exponents of absolute bias were 0.297, 0.201, 0.150 and 0.100 for $k=0.70,0.80,0.85,0.90$, respectively. We obtained these estimates by regressing log absolute bias on $log S$ and changing the sign of the slope. The predicted exponents are $1-k$. For the three largest shapes, the fitted RMSE exponents changed from 0.211, 0.154 and 0.103 for capped PSIS to 0.269, 0.226 and 0.140 for the ungated offset.

At $S=200,000$ the squared-bias share for the uncapped oracle reached 0.978 at $k=0.80$ and 0.998 at $k=0.90$ (@fig:moments). The limiting shares for the clipped oracle from @eq:share are 0.902, 0.945, 0.976, 0.987 and 0.994 at $k=0.60,0.70,0.80,0.85,0.90$, respectively. Thus the asymptotic change in variance order can coexist with a large squared-bias share.

#figure(
  image("../results/figures/fig2_phase_diagram_concentration.svg", width: 100%,
    alt: "Oracle bias and RMSE crossings approach one another as sample size grows. The upper and lower oracle tail frequencies fall below the corresponding bounds."),
  caption: [Top, values of $k$ at which relative absolute bias or RMSE reaches each tolerance. We use exact moments for the uncapped oracle and simulated RMSE for capped PSIS and the gate. Sample size is on a log scale. Bottom, tail frequencies about $g_0$ for the uncapped midpoint oracle at $S=2,000$ with pointwise 95% Wilson intervals from 5,000 replicates. Solid and dashed lines give the upper and lower probability bounds. The dotted line gives the upper tail frequency of the raw mean about $Z$. Both axes are logarithmic. We omit zero frequencies and cut off the display at $10^(-4)$.],
) <fig:tails>

At a 10% tolerance, the empirical and exact oracle RMSE crossings differed by at most 0.0016 in $k$ (@fig:tails). Bias and RMSE crossings differed most at small sample sizes. For $S=100$ they were 0.663 and 0.603, respectively. At $S=100,000$ they were 0.831 and 0.830. The gate changed the fitted 10% RMSE crossing by $-0.0013$ at $S=500$, $+0.0228$ at $S=50,000$ and $+0.0332$ at $S=100,000$. At the stricter 5% tolerance it lowered the crossing at both larger sample sizes.

None of the 120 empirical frequencies for each of the upper, lower and two-sided events exceeded its corresponding bound. Restricting attention to positive frequencies and bounds strictly between zero and one leaves 40 upper, 33 lower and 24 two-sided comparisons. The bounds ranged from 5.9 to 374.2 times the observed frequencies. These comparisons check the implementation and illustrate the slack in the inequalities (@fig:tails). The frequencies at different thresholds reuse the same draws. At $k=0.70$ and $0.85$, the empirical 99.5th percentile of absolute relative error for raw importance sampling was 5.1 to 10.5 times that of the two fitted smoothers (PSIS and the ungated offset).

== Fitted estimates of the normalizing constant

Across 91 comparisons for $Z$, the gated correction increased RMSE by more than 5% in 0 of 39 cells at $k<=0.6$, 5 of 13 at $k=0.7$, and 0 of 39 at $k>=0.8$. The 5% threshold hides smaller changes (@fig:benchmark). At $k<=0.6$ we observed 14 ties and 25 increases, with a median change of $+0.59%$ and a maximum of $+4.24%$. At $k=0.7$ the gate increased RMSE in 12 of 13 cells.

#figure(
  image("../results/figures/fig3_hz_psis_benchmark.svg", width: 100%,
    alt: "At k equal to 0.7 the gate increases RMSE on the largest Pareto and Gaussian samples. At k equal to 0.8 the ungated offset reduces RMSE in all three families."),
  caption: [Differences in relative RMSE for $Z$ across 250 to 1,000 replicates per point. We subtract the relative RMSE of capped PSIS from that of truncation (TIS) or shifted quantiles (HZ). Values below the dotted line favor the indicated method. Bars span $± 1.96$ paired Monte Carlo SEs. Vertical scales vary by row. Sample size is on a log scale. Only the Pareto experiment includes $S=100,000$.],
) <fig:benchmark>

#let bench = csv("../results/exp3_hz_psis_benchmark.csv", row-type: dictionary)
#let scalar = bench.filter(r => r.target == "Z")
#let gated = scalar.filter(r => r.method == "HZ_PSIS_Gated")
#let losses = gated.filter(r => float(r.rmse_ratio_vs_psis) > 1.05)
#assert(gated.len() == 91 and losses.len() == 5 and losses.all(r => r.k == "0.7"))
#let rounded(x, digits) = {
  let parts = str(calc.round(float(x), digits: digits)).split(".")
  let fraction = parts.at(1, default: "")
  parts.first() + "." + fraction + "0" * (digits - fraction.len())
}
#figure(
  table(
    columns: 7, align: (left, right, right, right, right, right, right),
    table.hline(),
    table.header([Family], [$S$], [$R$], [PSIS], [Gated], [Increase], [Paired SE]),
    table.hline(stroke: 0.45pt),
    ..losses.map(r => {
      let ref = scalar.find(b => b.method == "PSIS" and b.family == r.family and b.k == r.k and b.S == r.S)
      (r.family, r.S, r.R, rounded(ref.rmse, 5), rounded(r.rmse, 5),
        [#rounded(100 * (float(r.rmse_ratio_vs_psis) - 1), 2)%], rounded(r.paired_rmse_diff_se, 5))
    }).flatten(),
    table.hline(),
  ),
  caption: [All increases above 5% for $Z$, each at $k=0.7$. The PSIS and gated columns give RMSE in units of $Z$. The last column gives the Monte Carlo SE of their difference in the same units.],
) <tab:losses>

On Pareto weights at $k=0.7$, the gate increased RMSE relative to capped PSIS by 7.3%, 9.7% and 12.64% at $S=10,000$, $50,000$ and $100,000$, respectively (@tab:losses). The largest loss occurred even though the absolute estimated bias fell from 0.06345 to 0.04707. Relative RMSE rose from 2.663% to 3.000%. On Gaussian ratios the corresponding increases at $S=10,000$ and $50,000$ were 6.92% and 8.15%.

#let groups = (
  gated.filter(r => float(r.k) <= 0.6),
  gated.filter(r => float(r.k) == 0.7),
  gated.filter(r => float(r.k) >= 0.8),
)
#assert(groups.map(g => g.len()) == (39, 13, 39))
#let comparisons = (
  ("HZ_PSIS_Gated", "Gated offset"),
  ("HZ_PSIS_Reg", "Ungated offset"),
  ("HZ_PSIS_Capped", "Clipped offset"),
  ("PSIS_Uncapped", "Uncapped midpoint"),
  ("PSIS_Uncapped_Cap096", "Uncapped midpoint, limited shape"),
  ("HZ_PSIS_Analytic", "Rescaled excesses"),
  ("GPD_TailMean", "Direct GPD mean"),
  ("TIS", "Truncation"),
)
#figure(
  table(
    columns: 7, align: (left, right, right, right, right, right, right),
    table.hline(),
    table.header([], ..groups.enumerate().map(((i, g)) => table.cell(colspan: 2, align: center)[#(($k<=0.6$, $k=0.7$, $k>=0.8$).at(i)) (#g.len())]),
      [Method], ..([Median], [Losses]) * 3),
    table.hline(stroke: 0.45pt),
    ..comparisons.map(((id, name)) => {
      let rows = scalar.filter(r => r.method == id)
      (name,) + groups.map(g => {
        let ks = g.map(r => r.k).dedup()
        let x = rows.filter(r => ks.contains(r.k)).map(r => float(r.rmse_ratio_vs_psis)).sorted()
        assert(x.len() == g.len())
        (rounded(x.at(calc.floor(x.len()/2)), 3), str(x.filter(y => y > 1.05).len()))
      }).flatten()
    }).flatten(),
    table.hline(),
  ),
  caption: [Median RMSE ratio to capped fitted PSIS for $Z$ and count of ratios above 1.05. Each combination of family, shape and sample size has equal weight. Parentheses give the number of cells.],
) <tab:comparisons>

At $k>=0.8$, the gate reduced RMSE in 37 of 39 cells. The exceptions were Student ratios at $k=0.8$, with increases of 1.02% and 0.65% at $S=10,000$ and $50,000$. At $S=50,000$ the ratio of PSIS RMSE to gated RMSE ranged from 1.17 to 1.31 on Pareto weights and from 1.05 to 1.24 on Gaussian ratios. It reached 1.16 on Student ratios at $k=0.9$. On Pareto weights at $S=100,000$ the range was 1.21 to 1.42.

Other choices performed better on parts of the grid (@tab:comparisons). The ungated offset reduced RMSE in all 39 heavy-tail cells but increased it by more than 5% in 21 of the 39 cells at $k<=0.6$. Clipping the offset at the sample maximum yielded no increases above 5% across this grid. At $k=0.7$ even the uncapped midpoint improved on capped PSIS in all 13 cells. Selecting a rule by these counts would reuse the data on which we tuned the gate.

For Pareto weights at $k=0.90$ and $S=50,000$, relative RMSE was 39.13% for TIS, 29.72% for PSIS and 25.35% for the gate. The direct GPD mean gave 35.76%. Raw importance sampling gave 56.00% in these replicates. Across the settings in @fig:benchmark, the empirical RMSE of the raw mean ranged from 1.07 to 75.72 times that of PSIS. These ratios describe the particular replicates we drew. For $k>=1/2$ the raw mean has infinite population MSE in all three families. In the Gaussian case the quadratic term in the log second-moment integrand is $(k-1/2) theta^2$, and at equality the nonzero linear term gives divergence. For Student ratios the integrand is asymptotic to a constant times $abs(theta)^(10(2k-1)-1)$ in the tails.

== Self-normalized estimates

For the Gaussian second moment, the gate reduced RMSE in 14 of 28 cells, tied in four and increased it in ten. At $S=50,000$ relative RMSE fell from 24.19% to 21.96% for $k=0.80$ and from 48.85% to 43.92% for $k=0.90$. At $k=0.70$ it rose from 12.48% to 12.95%. For the Student tail probability we observed 15 reductions, four ties and nine increases.

For $tanh(theta)$ the ungated offset increased RMSE in all 28 cells, by up to 40%. The signed fallback reproduced PSIS in all 28. Smoothing the positive and negative contributions separately with PSIS reduced RMSE in all 28 cells relative to smoothing only the weights. Applying the gate to these separate sums increased RMSE in five cells relative to weight-only PSIS.

== Tail diagnostics

At $S=10,000$ and true $k=0.7$, mean $khat$ was 0.688 on Pareto weights, 0.671 on Gaussian ratios and 0.604 on Student ratios. The corresponding proportions below 0.7 were 56.9%, 62.3% and 84.9%. On Student ratios the proportion reached 93.6% at $S=50,000$.

#figure(
  image("../results/figures/fig4_second_order_diagnostics.svg", width: 100%,
    alt: "At a fixed false-alarm rate, adjusting the threshold generally misses fewer warnings on Pareto and Gaussian ratios. The differences are smaller on Student ratios."),
  caption: [Tail diagnostics at $S=10,000$. Top, means over 1,000 replicates with $± 1.96$ Monte Carlo SEs. We use $z=1$ for both adjustments in Appendix D. Dotted lines indicate equality with $k$ and the warning threshold of 0.7. Bottom, the proportion of missed warnings for the adjusted threshold minus that for the composite diagnostic at matched false-alarm rates. The legend gives the calibration and evaluation shapes. Bars span $± 1.96$ paired bootstrap SEs. Values below the dotted zero line favor the adjusted threshold.],
) <fig:diagnostics>

We compared a change in the threshold for $khat$ with a composite diagnostic that also uses the inner half of the tail (Appendix D). At a 5% false-alarm rate under $k=0.50$, the proportions missed at $k=0.70$ were 27.70% versus 34.56% on Pareto weights, 51.84% versus 55.48% on Gaussian ratios and 48.40% versus 48.26% on Student ratios. Paired bootstrap SEs of the differences were 1.96, 1.97 and 2.23 percentage points. The ordering depended on the operating point (@fig:diagnostics). For example, calibrating at $k=0.65$ and evaluating at $k=0.75$ gave 71.77% versus 70.61% on Pareto weights at 5% false alarms.

== Leave-one-out prediction and Gaussian approximation

On standard Eight Schools, total LOO RMSE was 0.0297 nats for PSIS and 0.0296 for the gate at $S=10,000$ (@tab:bayes). Mean $khat$ by school ranged from 0.460 to 0.564. The gated estimate had slightly higher pointwise RMSE for five schools. TIS and the ungated offset both gave lower total RMSE than the gate.

#figure(
  include "../results/tables/tab5_real_bayesian.typ",
  caption: [RMSE in nats for log predictive densities and $log Z$ at $S=10,000$. We used 200 replicates for Eight Schools and 150 for each simulated model. HZ denotes the shifted fit with or without the gate. Parentheses give paired SEs for gated minus capped PSIS, including reference uncertainty for $log Z$. For total LOO the last column averages the maximum $khat$ across schools within each replicate. Hi-Lev denotes the high-leverage stress case.],
) <tab:bayes>

In the high-leverage stress case, the mean $khat$ for school 1 was 1.012 and 56% of replicates had $khat>=1$ for that school. Total RMSE was 0.4719 for PSIS, 0.3793 for the gate, 0.3077 for the ungated offset and 0.9633 for TIS. The ratio of PSIS to gated RMSE was 1.24. At $S=2,000$, the same comparison was 0.7693 versus 0.7502 in the stress case and 0.0560 versus 0.0558 on the original data.

#figure(
  image("../results/figures/fig5_real_bayesian.svg", width: 100%,
    alt: "The gated offset changes total leave-one-out error little for the original schools and reduces it for the high-leverage data. It increases log evidence error for the diagonal logistic proposal."),
  caption: [Paired RMSE differences at $S=10,000$ for Eight Schools log predictive densities (top) and simulated log marginal likelihoods (bottom). Each point gives the method's RMSE minus capped PSIS RMSE. Values left of the dotted line favor the indicated method. Horizontal intervals span $± 1.96$ Monte Carlo SEs and include reference uncertainty for $log Z$. The horizontal scales vary by panel.],
) <fig:bayesian>

For the diagonal logistic proposal, the gate increased $log Z$ RMSE by 0.00312 nats (paired SE 0.00108) at $S=10,000$ (@fig:bayesian). RMSE for the first slope's posterior mean rose from 0.0115 to 0.0141. With the scaled Laplace proposal, $log Z$ RMSE changed from 0.0179 to 0.0181. For the hierarchical model both methods gave 0.0109. The unshrunk pilot shape estimates ranged from 0.419 to 0.585, even though the two logistic proposals had moment cutoffs corresponding to indices of 0.993 and 0.996 (Appendix D).

= Discussion

For exact Pareto weights, increasing $M$ changes the threshold and the spacing of the replacement quantiles in opposite directions. The leading midpoint error in the normalizing constant is therefore independent of $M$. A practitioner who knows the tail law can integrate the upper weights conditionally. If the practitioner instead clips the midpoint quantiles, the sample maximum reenters the estimate. Its Fréchet limit explains why clipping changes the order of the variance when $k>1/2$.

These conclusions rely on independent draws and an exact conditional Pareto law. With a fitted tail, increasing $M$ also changes the threshold at which we approximate the excess distribution. For the Student ratios, $M$ grows too quickly for the finite-shift likelihood limit in Appendix C. For the shifted Gaussian ratios, the local tail index approaches its limit only logarithmically. The likelihood limit of #cite(<drees2004maximum>, form: "prose") gives no conditional risk bound for the empirical Bayes fit @zhang2009new.

For Student ratios at $k=0.7$, increasing $S$ from 10,000 to 50,000 moved the mean of $khat$ from 0.604 to 0.611. Its standard deviation fell from 0.089 to 0.061. The estimates concentrated more tightly below the warning threshold, so the proportion below 0.7 increased even as the mean approached the true value. This comparison describes the diagnostic at its boundary. It gives no estimate of the probability of missing a posterior mode.

We tuned the exploratory gate on the benchmark grid. RMSE increases above 5% occurred in 0 of 39 comparisons at $k<=0.6$, 5 of 13 at $k=0.7$ and 0 of 39 at $k>=0.8$. The largest increase was 12.64%. These counts describe the tuning grid. An out-of-sample comparison should freeze the gate and all constants before drawing new samples, include new proposal families, and evaluate the intended functional. The clipped offset merits inclusion given its results on the same grid.

In Eight Schools, changing one observation altered both the size of the LOO error and the ordering of the estimators. On the original data, truncation gave a smaller total RMSE than either capped PSIS or the gate. In the stress case its RMSE was more than twice that of the gate. For school 1, $khat>=1$ in 56% of replicates. The gate returned capped PSIS in all of them. We would check the predictive density for that school by refitting the model without it @vehtari2017practical or by adapting the draws to the leave-one-out posterior through moment matching @paananen2021implicitly.

For VI, a more flexible approximation can improve the effectiveness of importance sampling @dhaka2021challenges. Our Gaussian examples isolate the effect of changing weights after the approximation has been fixed. Even for a fixed proposal, the sum of the weights tells us little about the error in a particular posterior mean. In @eq:risk a weight change matters through the centered integrand $h(theta)-mu$. This dependence explains why we evaluate the correction separately for each posterior quantity.

#heading(level: 1, numbering: none)[Appendix A. Proof of Theorem 2]

*Conditional variance.* Given $u$, the body consists of the threshold itself and $n$ draws from the law of $W$ given $W<u$. Only their sum varies. The law of total variance gives @eq:var. The oracle and threshold second moments exist since $2k<M+1$ and $oracle$ is bounded above by a finite multiple of $u$.

*An exact expression.* Write $T=B+p_0 C u$, $d=p_0 (Q-C)$, and $m_r=EE[u^r]$. Thus $oracle=T+d u$. We first compute the variance of $T$, the conditional expectation of the raw mean given the body. Put $J=sum_(i=1)^(S-M) EE[W_((i))^2]$. In the square of the raw sum, the expected sum over ordered pairs of distinct observations is $S(S-1)C^2$. Conditional on the body, the upper observations are independent with mean $C u$. Replacing them by this mean preserves the expectation of all cross products. The new upper diagonal contributes $M C^2 m_2$. This argument avoids the possibly infinite second moment of a raw upper observation. Consequently,
$
  Var(T) = (J + C^2 (M m_2-S))/S^2.
$ <eq:vt>
For $r=M+1,dots,S$, let $e_r=EE[U_((r))^(-2k)]$. Beta integration gives $(r-2k)e_r=(r-1)e_(r-1)$ whenever $r>M+1$, and $(S-2k)e_S=S$. Summing $(1-2k)e_r=(r-2k)e_r-(r-1)e_r$ telescopes. At $2k=1$ use $e_r=S/(r-1)$ directly. Hence
$
  J=cases((S-M m_2)/(1-2k) & k != 1/2,
          S sum_(j=M)^(S-1) 1/j & k=1/2).
$
Also $S EE[T u]=n EE[u m(u)]+(1+M C)m_2$. For $n>0$, integrating $n P^b/(1-P)$ against the beta density gives $(S+b) EE[P^b]$ for $b>-(M+1)$. Applying this with $b=-k,1-2k$ and using $(S+1-2k)EE[P^(1-2k)]=(M+1-2k)m_2$ yields
$
  Cov(T,u) = (k C)/S (m_2-m_1), quad
  V_delta = Var(T) + 2d Cov(T,u) + d^2 (m_2-m_1^2).
$ <eq:closed>
For $n=0$, substitution of $T=(1+M C)u/S$ and @eq:moments gives the same formula.

*Rates.* By @eq:moments, $m_r=u_0^r (1+O(1/M))$ for $r=1,2$, so $Var(u)=O(u_0^2/M)$. Define $D_S=M u_0^2/S^2=S^(2k-2)M^(1-2k)$. Since $d=O(p_0 M^(k-1))$, the two corrections in @eq:closed are $O(D_S M^(k-1))$ and $O(D_S M^(2k-2))$. For $k != 1/2$, @eq:vt reduces to
$
  Var(T) = (C^2 + 1/(2k-1)) (M m_2/S^2 - 1/S).
$
For $k>1/2$ the subtracted term relative to $D_S$ is exactly $(M/S)^(2k-1)$. For $k<1/2$, $D_S=o(1/S)$ and $1/(1-2k)-C^2=k^2/((1-k)^2 (1-2k))$. At $k=1/2$, $M m_2=S$ and the harmonic sum gives $Var(T)=(log(S/M)+O(1/M))/S$. These identities prove @eq:rates.

*Clipping loss.* Write $Y_M=W_((S))/(u M^k)$ and $T_M=Y_M^(-1/k)$. Given the body, $T_M$ is $M$ times the minimum of $M$ independent standard uniforms. Its survival function is $(1-x/M)_+^M <= exp(-x)$ for $x>=0$. Thus $T_M$ is independent of the body and converges in distribution to $E$. The limit $Y=E^(-k)$ has Fréchet distribution function $exp(-y^(-1/k))$ for $y>0$.

Since $T_M<=M$, all terms with $m>=M$ in $Phi_k (Y_M)$ vanish. The loss is exactly
$
  mid-capped = (u M^k)/S Phi_k (Y_M).
$
The positive terms have $m+1/2<T_M$. An integral comparison bounds their sum by a constant depending on $k$ times $1+T_M^(1-k)$. The exponential tail bound gives uniform integrability of the squares and hence convergence of both moments. The limit has positive variance because it vanishes for $E<=1/2$ and is positive otherwise. By independence and @eq:moments, the mean and variance of the loss are asymptotic to $S^(k-1) EE[Phi_k (Y)]$ and $S^(2k-2) Var(Phi_k (Y))$. The smaller variance is negligible relative to the larger one in each regime of @eq:rates. Cauchy–Schwarz bounds the covariance by the geometric mean of the variances, proving @eq:clip and the claim for $k<=1/2$. #h(1fr) $square$

#heading(level: 1, numbering: none)[Appendix B. Tail bounds and the bias near the pole]

*Proof of Theorem 3.* The function $m(x)$ increases with $x$, so $g$ is strictly increasing and unbounded. For the Pareto density $f$ and distribution function $F$,
$
  v'(x)= f(x)/F(x) ((x-m(x))^2-v(x)).
$
The decreasing density on $[1,x]$ puts the mean below $(1+x)/2$, whereas $v(x)<=(x-1)^2/4$ by the bounded support. Thus $v$ increases as well.

The event $u>x$ requires at least $M+1$ exceedances of $x$. The event $u<x$ requires at most $M$. The corresponding binomial Chernoff bounds are $A(x)$ for $x>u_0$ and $L(x)$ for $x<u_0$ @boucheron2013concentration. Conditional on $u<=x_+$ and on the value of $u$, the upper event requires the centered sum of the $n$ lower draws to exceed $S r$. Each summand is bounded above by $x_+-1$, and their total conditional variance is at most $n v(x_+)$. The one-sided Bernstein inequality gives @eq:upper. For the lower event, remove $u<x_-$ and $u>x_h$. On the remaining interval the negative centered draws are bounded above by $m(x_h)-1$. Applying the same inequality gives @eq:lower. If $n=0$ the centered sum is zero.

The deterministic inequalities
$
  (n+(1+M Q)u)/S <= oracle <= (S-M+M Q)/S u
$ <eq:sandwich>
give the support floor $g(1)=(S-M+M Q)/S$, which the estimate approaches when $u$ approaches one. They also bound the upper probability between two binomial survival probabilities. For fixed $M,S$, as $x -> infinity$,
$
  PP(u>x) tilde.op binom(S,M+1) x^(-(M+1)/k).
$
Both thresholds obtained by solving @eq:sandwich for $u$ are asymptotically proportional to $t$. This proves the claimed upper-tail order.

For @eq:moderate take $eta=1/2$ and $x_h=x_+$. On $[u_0/2,2u_0]$, $g'(x) asymp p_0$ for large $S$. Indeed, $m'(x)=f(x)(x-m(x))/F(x)=O(p_0)$ there and $(1+M Q)/S asymp p_0$. Since $t=o(p_0 u_0)$, both roots lie in this interval, $|x_±-u_0| asymp t/p_0$ and $|p(x_±)-p_0| asymp t/u_0$. A Taylor bound for binary relative entropy at comparable probabilities yields
$
  S D(p_0 || p(x_±)) >= c_1 S t^2/(p_0 u_0^2) = c_1 t^2/D_S.
$
For the upper event, replacing $p_0$ by $p_1$ only increases the divergence. By @eq:rates, $D_S=O(V_delta)$. The truncated second moment gives $v(x_+)=O(S V_delta)$ in all three regimes, and $u_0 t=o(p_0 u_0^2)=o(S V_delta)$. Both Bernstein exponents are therefore bounded below by a positive constant times $t^2/V_delta$. Counting the shared event $u>x_+$ once leaves two threshold events and two conditional deviations. This gives @eq:moderate. #h(1fr) $square$

*Relative bias near $k=1$.* Let $h=1-k$ and $M asymp S^gamma$ for fixed $0<gamma<1$. The Laurent expansion at the pole gives
$
  h b_(1-h) = -1 + (2 log 2 + gamma_E) h + O(h^2),
$
where $gamma_E$ is Euler's constant. The remainder in the midpoint expansion after removing the pole is uniform for $k$ in a left neighborhood of one. Indeed, the Euler–Maclaurin remainder after the first derivative term is bounded by a constant times $M^(-2)$ in $Q_M$ using the integral of the absolute second derivative on $[M+1/2,infinity)$. The gamma ratio expansion is uniform there as well. Hence
$
  abs(bias(mid))/Z = S^(-h) (1-(2 log 2+gamma_E)h + O(h^2+M^(-1))).
$
For fixed $0<epsilon<1$, substituting $h=c/(log S)$ gives a limit of $exp(-c)$. Choosing constants on either side of $log(1/epsilon)$ brackets a root by continuity. Taking logs shows that any such root satisfies
$
  h = (log(1/epsilon))/(log S+2 log 2+gamma_E) + O((log S)^(-3)).
$
This local argument does not require global uniqueness. For $epsilon=0.10$, the first-order approximation to $k$ coincides with the sample size term in $min(1-1/(log_10 S),0.7)$ from #cite(<vehtari2024psis>, form: "prose"). The oracle calculation concerns relative bias at a fixed true shape. It provides no calibration for a decision based on $khat$.

#heading(level: 1, numbering: none)[Appendix C. Maximum likelihood under a second-order tail model]

Second-order regular variation describes how the scaled excess law approaches its limit @dehaan1996generalized @dehaan2006extreme. We use a Hall-type expansion @hall1982simple and write $rho>0$ for the magnitude of the negative second-order exponent. With $U(t)=F^(-1) (1-1/t)$,
$
  U(t)=c_0 t^k (1+A(t)/rho+o(|A(t)|)), quad A(t)=b t^(-rho),
$
where $c_0,k,rho>0$ and $b != 0$. Suppose $M -> infinity$, $M/S -> 0$ and $sqrt(M) A(S/M) -> lambda$ finite. For $rho != k$, the regular sequence of local GPD likelihood roots in Theorem 2.1 of #cite(<drees2004maximum>, form: "prose") satisfies
$
  sqrt(M)(khat_"MLE"-k) arrow.r^d
  Normal(-lambda ((k-rho)(1+k))/(k(1+rho)(1+k+rho)),(1+k)^2).
$ <eq:mle>
To see this, subtract $U(t)$ from $U(t/x)$ and divide by $c_0 k t^k$. The leading term is $(x^(-k)-1)/k$ and the coefficient of $A(t)$ is $Psi(x)=(x^(rho-k)-1)/(k rho)$. Equation (10) of #cite(<drees2004maximum>, form: "prose") gives the coefficient of $lambda$ as
$
  (1+k)^2/k integral_0^1 (x^k-(2k+1)x^(2k)) Psi(x) dif x
  = -((k-rho)(1+k))/(k(1+rho)(1+k+rho)).
$
For $rho=k$ the second term in $U$ is constant and $Psi$ vanishes. An exact translation leaves all excesses unchanged sample by sample. If a remainder $o(1)$ remains, couple the samples by common uniforms. The smallest upper quantile argument is asymptotic in probability to $S/M$, so the maximum perturbation of normalized excesses is $o_P ((S/M)^(-k))=o_P (M^(-1/2))$. Near the true positive shape and unit normalized scale, the GPD scores have bounded derivatives in the normalized excess. The same perturbation bound therefore holds for the average score. For a regular root with nonsingular limiting information, the local score expansion preserves the centered limit.

The mean in @eq:mle is a shift in a limiting distribution. An expansion of the expectation would need moment control. The empirical Bayes fit in Algorithm 1 has a different estimating rule. Even for likelihood fitting, the usual delta method for the conditional mean describes local fluctuations. In coordinates (shape, scale divided by its true value), the limiting covariance has entries $(1+k)^2$, $-(1+k)$ and $2(1+k)$ for the shape variance, covariance and scale variance, respectively @drees2004maximum. Applying the gradient $(k/(1-k)^2,k/(1-k))$ of the tail mean divided by $u$ gives a local variance contribution on the scale
$
  (k^2 (1+k)(1-k+2k^2))/(1-k)^4 S^(2k-2) M^(1-2k).
$
The fitted midpoint sum is finite at shape one, whereas the integrated GPD mean has a pole there. At $S=200,000$, empirical uncapped midpoint variance under the empirical Bayes fit divided by the sum of oracle variance and this local contribution was 0.232 at $k=0.80$ and 0.039 at $k=0.90$. The local approximation overstated the variance in both cases.

For Student ratios with proposal $t_n$ and target $t_m$, $m=n(1-k)$, the density ratio is proportional in the tails to
$
  |x|^(n-m) (1+(n(n+1)-m(m+1))/(2x^2)+O(x^(-4))).
$
The proposal survival probability for $|X|$ is proportional to $x^(-n) (1-n^2 (n+1)/(2(n+2)x^2)+O(x^(-4)))$. On inversion, the coefficient of the inverse squared leading quantile in the ratio becomes $(n-m)(m+2(n+1)/(n+2))/2>0$. Thus $rho=2/n$ and $b>0$. At $n=10$ and $M asymp sqrt(S)$, $sqrt(M) A(S/M) asymp S^(0.15)$ diverges. The experiment lies outside the finite-$lambda$ regime.

For the Gaussian ratios, $log W=c+k theta^2/2+b theta$ with $b=0.5(1-k)$. The right branch dominates the survival probability. Writing $L=log w$, the normal Mills expansion gives
$
  -(dif log w)/(dif log PP(W>w)) = k + (b k)/sqrt(2k L) + (b^2-k^2)/(2L) + O(L^(-3/2)).
$
The correction decays logarithmically in $w$, outside the stated Hall model. Neither example justifies using @eq:mle to correct the empirical Bayes shape in the benchmark.

Finally, suppose a fitted estimator has residual bias of order $(M/S)^(1-k+rho)$ after quadrature correction and variance of order $S^(2k-2)M^(1-2k)$ with $k>1/2$. Balancing squared bias and variance gives $M asymp S^(2rho/(1+2rho))$ and RMSE of order $S^(-(1-k+rho)/(1+2rho))$. The same power of $S$ arises when we balance $M^(-1/2)$ against $(M/S)^rho$ in tail-index estimation. The rate bounds of #cite(<hall1984best>, form: "prose") and the adaptive procedures of #cite(<hall1985adaptive>, form: "prose") concern estimation of parameters of regular variation. Minimax bounds for the extreme value index depend on the class of tail approximations @drees2001minimax. Transferring a rate to the integral requires both assumed orders and a nonzero residual bias coefficient. An exact translation illustrates why the latter can fail.

#heading(level: 1, numbering: none)[Appendix D. Reproducibility]

*Computation.* The accompanying `code/python/run_experiments.py` generates the CSV files and `code/python/psis_theory.py` implements the estimators. The archived run records 649.87 seconds with 16 workers. It does not record package versions. We ran the 19 numerical tests with Python 3.13.16, NumPy 2.5.5 and SciPy 1.18.1. We checked the four formal statements with Lean 4.37.0. All simulation seeds below initialize NumPy's `default_rng`. Each task uses a separate seed, incremented by one in the indicated order.

#figure(
  table(
    columns: 4, align: (left, left, left, right),
    table.hline(),
    table.header([Experiment], [$S$ in thousands], [Replicates in order], [First seed]),
    table.hline(stroke: 0.45pt),
    [Oracle moments], [0.1, 0.5, 2, 10, 50, 200], [2000, 2000, 2000, 1000, 1000, 400], [10001],
    [Varying $M$], [10], [1200], [10043],
    [Error crossings], [0.1, 0.5, 2, 10, 50, 100], [600, 600, 600, 500, 350, 250], [20001],
    [Tail probabilities], [2], [5000], [25000],
    [Fitted weights], [0.5, 2, 10, 50, 100], [1000, 1000, 800, 400, 250], [30001],
    [Diagnostics], [2, 10, 50], [1000, 1000, 500], [41001],
    table.hline(),
  ),
  caption: [Simulation budgets per shape and family. Only Pareto draws use the largest fitted-weight budget. In the diagnostic experiment we use $S=10,000$ alone at $k=0.65$ and $0.75$.],
) <tab:budgets>

For the moment study, loop over increasing $k$, then increasing $S$ (@tab:budgets). For the fixed-size study use $k=0.6,0.7,0.8,0.9$, then $M=100,300,1000,2000$. For crossings, loop over $S$ first, then $k$, with tolerances 0.05, 0.10 and 0.20 on the same estimates. The tail study loops over increasing $k$ with relative deviations from 0.015 to 0.35 for $k<=0.5$ and 0.04 to 1.5 otherwise. The fitted and diagnostic experiments loop over Pareto, Gaussian and Student draws in that order, then increasing $k$ and $S$.

*Numerical details.* We evaluate the oracle variance using the independent exponential spacings of $log W$ in Rényi’s representation @renyi1953theory. For $i<=j<=S-M$, $W_((j))/W_((i))$ is independent of $W_((i))$, giving $Cov(W_((i)),W_((j)))=Var(W_((i))) EE[W_((j))]/EE[W_((i))]$. The closed form in Appendix A agrees with the 58 archived variances to within $9.4 times 10^(-11)$ relative error. For @eq:share we integrate against the exponential density on successive intervals between half-integers up to 35.5. For the probability bounds we take the smaller of the exact binomial bound from @eq:sandwich and the optimized Bernstein bound, capped at one. We use 37 equally spaced values of $eta$ on $[0.05,0.95]$ for the upper tail and 25 for the lower. For the latter we set
$
  log(x_h/u_0)=b max(log(u_0/x_-),0.25 k/sqrt(M)), quad
  b in {0.15,0.35,0.7,1.2,2,3.5}.
$

For the empirical Bayes fit, write $z_j=x_j/x_M$ and take $z_q$ at rank $floor(M/4+0.5)$, using the first positive value if necessary. Put $J=30+floor(sqrt(M))$. For $i=1,dots,J$ set
$
  t_i = 1+(1-sqrt(J/(i-0.5)))/(3 z_q), quad
  K(t)=1/M sum_j log(1-t z_j), quad A(t)=-K(t)/t.
$
Use the continuous limit $A(0)=bar(z)$. Average the valid $t_i$ with weights proportional to $exp(-M(log A(t_i)+K(t_i)+1))$. For the resulting $bar(t)$ use $k_0=K(bar(t))$ and $hat(sigma)=x_M A(bar(t))$. We approximate $delta^* (k)/(1-k)$ on $[0,0.995]$ by interpolation at the 11 mapped roots of the Chebyshev polynomial of degree 11. Multiplying the interpolant by $1-k$ gives $d(k)$. We use $d(0)=1/2$ and Newton iteration above 0.995. The limits $delta^* (k) -> 1/2$ as $k arrow.b 0$ and $delta^* (k) tilde.op 1-k$ as $k arrow.t 1$ follow from $zeta(0,delta)=1/2-delta$ and $(delta^*)^(-k) = 1/(1-k)+O(1)$ as $k arrow.t 1$. On 50,000 evenly spaced points the largest absolute offset error was $7.43 times 10^(-5)$ near $k=0.02014$. This grid check gives no uniform error bound.

*Diagnostic study.* We use $k=0.40,0.50,0.65,0.70,0.75,0.80,0.90$. Given the unshrunk fit, define $T_j=log(1+k_0 x_j/hat(sigma))$ and $K=(sum_j T_j^2)/(2 sum_j T_j)$ for $k_0>10^(-4)$ and positive scale and mean spacing. Otherwise set $K=k_0$. Refit the top $max(20,floor(M/2))$ excesses above their own threshold to get the unshrunk $k_i$. The composite statistic is
$
  K + max(0,(k_i-k_0)/2) + z (1+max(K,0))/sqrt(M).
$
We compare it with $khat+z(1+max(khat,0))/sqrt(M)$ at threshold 0.7. At $S=10,000$, sweep $z$ from $-2$ to $2.5$ in steps of $0.1$. We interpolate the missed fraction at false-alarm rates 1%, 5% and 10% for calibration at $k=0.50$ and evaluation at $0.70,0.80$. For calibration at $0.65$ and evaluation at $0.75$ we use 5% and 10%. We resample calibration and evaluation replicates separately, keeping both methods paired within each sample, for 2,000 bootstrap draws (seed 49001).

*Bayesian examples.* For Eight Schools (seed 45001) the original outcomes are $(28,8,-3,7,-1,1,18,12)$ with standard errors $(15,10,16,11,9,11,10,18)$. We use 200 Gauss–Legendre nodes on $[-30,50]$ for $mu$ and 160 on $(0,pi/2)$ for $arctan(tau/5)$. We use 300 replicates at $S=2,000$ and 200 at $S=10,000$ for each data set. For the two simulated models the corresponding budgets are 300 and 150. Seeds 202612, 45102 and 45202 generate the simulated data, reference draws and proposal draws, respectively.

The logistic model uses 80 observations, an intercept and five standard normal predictors with correlation 0.75 between the first two predictors. We replace the first two predictor rows by $(3,-2.5,2,-1.5,1.5)$ and $(-2.8,2.4,-1.8,1.5,-1.5)$. We simulate Bernoulli responses with coefficients $(-0.3,1.1,-0.9,0.6,-0.4,0.3)$ and flip the first two outcomes. Independent $Normal(0,2.5^2)$ priors give an asymptotic moment cutoff index $k_"cut"=1-(lambda_"min" (V))/2.5^2$ for Gaussian proposal covariance $V$. Indeed, the quadratic precision in $ptilde^r q^(1-r)$ is $(r I)/2.5^2+(1-r)V^(-1)$ and the log likelihood grows at most linearly in absolute value. Positive definiteness gives a finite integral and a negative eigenvalue gives divergence on a cone. The boundary is $r=1/k_"cut"$, irrespective of integrability at equality.

In the simulated hierarchical model we draw 20 group sizes uniformly from the integers 2 through 11. The true effects are $1.4+0.45 t_4$, with the first two set to 2.95 and 2.65. Observed means have independent normal errors with standard deviations $0.75/sqrt(n_j)$. We fit effects with location $mu$ and scale $tau$ under a $t_4$ distribution, with independent priors $mu tilde.op Normal(1.4,1)$ and $log tau tilde.op Normal(-0.3,0.5^2)$. We find both models' modes by BFGS. For the hierarchical Hessian we use centered differences with step $10^(-4)$ and floor eigenvalues at $10^(-3)$ before inversion.

For logistic and hierarchical references we use 400,000 multivariate $t_3$ and 500,000 multivariate $t_4$ draws centered at the respective modes, with scale matrices $1.35^2 H^(-1)$ and $1.25^2 H^(-1)$. For each proposal an independent pilot uses the largest 1,000 of 200,000 weights. For log evidence, let $b_i,r_i$ denote estimated bias and RMSE of method $i$ relative to the reference. We add $(b_1/r_1-b_2/r_2)^2$ times the estimated reference variance to the conditional paired variance of the RMSE difference. These Monte Carlo SEs quantify sampling variability conditional on the experimental design. They exclude uncertainty from tuning on the same grid.

#heading(numbering: none)[AI assistance disclosure]
Gemini 4 Neon and Gemini 4 Hydrogen assisted with research, implementation and drafting. OpenAI Codex assisted with revision, mathematical derivations and numerical checks.

#pagebreak(weak: true)
#show bibliography: set text(size: 9pt)
#bibliography("references.bib", title: "References", style: "apa")
