#import "/shared/typst/paper.typ": *
#import "/shared/typst/notation.typ": *

#show: paper.with(
  title: "Finite-Sample Upper-Tail Bounds, Hurwitz-Zeta Bias Laws, and Second-Order Debiasing of Pareto-Smoothed Importance Sampling",
  subtitle: "Euler-Maclaurin Bias Laws, Non-Asymptotic Tail Bounds, and Matched Ablations",
  authors: (
    (name: "Maximilian Scholz"),
  ),
  venue: "Working Preprint",
  abstract: [
    Pareto-Smoothed Importance Sampling (PSIS) stabilizes heavy-tailed importance weights in Bayesian computation. We analyze the uncapped Pareto oracle PSIS estimator and its clipped and debiased variants. First, for power-tail weights $overline(F)(w) = (w / a)^(-1 / k)$ ($k in (0, 1)$), an order-statistic identity and Euler-Maclaurin expansion give an $M$-invariant leading midpoint bias $a (2^k - 1) zeta(k) S^(-(1 - k)) < 0$ and Beta-integrated variance scaling as $Theta(S^(2k - 2) M^(1 - 2k))$ for $k in (1 / 2, 1)$ ($log(S / M) / S$ at $k = 1 / 2$). Sample-maximum clipping adds a Fréchet clipping variance of order $Theta(S^(2k - 2))$ that keeps the clipped squared-bias share below $1$. Second, a near-pole expansion sharpens Vehtari et al.'s truncated-Pareto bias frontier, and conditional Bernstein, rank-$(M + 1)$ Chernoff, and order-statistic bounds give a one-sided upper-tail bound around the conditional mean $g(u_0)$ (40 non-trivial test points show 0/40 violations, with bounds 5.9x-220.3x above empirical frequencies). Third, specializing Drees, Ferreira, and de Haan (2004) to Hall's parameterization gives the signed GPD-MLE bias factor. We evaluate Hurwitz-Zeta Debiased PSIS (`HZ-PSIS`) and compare a composite second-order diagnostic against a one-sided Fisher buffer (a monotonic re-thresholding of $khat_"std"$). Across Monte Carlo studies, `HZ-PSIS` reduces scalar-$Z$ RMSE at $k >= 0.80$ (1.19x-1.63x) and Eight Schools Total LOO RMSE (1.34x-1.77x), but raises RMSE for $k <= 0.60$ (36/39 scalar-$Z$ cells, up to +19% at $S <= 10,000$), for sign-changing `tanh` targets (28/28 cells), and on all three simulated Bayesian polishing benchmarks at $S = 10,000$. The composite diagnostic fails to improve on re-thresholded $khat_"std"$.
  ],
  keywords: (
    "Pareto-smoothed importance sampling",
    "Hurwitz zeta function",
    "finite-sample concentration",
    "extreme value theory",
    "second-order regular variation",
    "Bayesian leave-one-out cross-validation",
    "importance sampling diagnostics",
  ),
  bib-path: "/14-psis-hurwitz-concentration/manuscript/references.bib",
)

#show table: set text(size: 7.8pt)
#show table: set par(justify: false)

= Introduction

Importance sampling (IS) estimates intractable normalizing constants $Z = integral ptilde(theta) dif theta$ and posterior expectations $mu = EE_p [h(theta)]$ using draws $theta_1, dots, theta_S tilde.op g$ weighted by $W_s = ptilde(theta_s) / g(theta_s)$ @geweke1989bayesian @tokdar2010importance @owen2013monte. In modern Bayesian computation, IS underpins leave-one-out cross-validation (LOO-CV) @gelfand1992model @vehtari2017practical @magnusson2019bayesian, variational inference (VI) assessment and polishing @yao2018yes @dhaka2021challenges, importance-weighted autoencoders @burda2016importance, and sequential Monte Carlo @kong1994sequential @chopin2020introduction. When the proposal $g$ has thinner tails than the target $p$, the weight distribution $F$ develops a regularly varying right tail $overline(F)(w) = PP(W > w) = L(w) w^(-1 / k)$ with tail index $k > 0$. For $k > 1 / 2$, the importance weight variance diverges (at the boundary $k = 1 / 2$, integrability depends on the slowly varying factor $L$, e.g., $w^(-2) (log w)^(-2)$ has finite variance), the classical central limit theorem fails, and raw IS suffers single-draw spikes @nagaev1979large @peruggia1997variability @epifani2008case @koopman2009testing.

Pareto-Smoothed Importance Sampling (PSIS) @vehtari2024psis stabilizes heavy-tailed importance weights by fitting a Generalized Pareto Distribution (GPD) @pickands1975statistical @balkema1974residual to the $M = min(floor(S / 5), floor(3 sqrt(S)))$ largest exceedances via empirical Bayes @zhang2009new, replacing those $M$ upper order statistics with deterministic GPD midpoint quantiles at $p_j = (j - 1 / 2) / M$, and clipping smoothed weights at the sample maximum $W_((S))$. Deployed across Stan @carpenter2017stan, ArviZ @kumar2019arviz, and the `loo` ecosystem @vehtari2017practical alongside MCMC diagnostics such as rank-normalized split-$Rhat$ @vehtari2021rank, PSIS reports the fitted shape parameter $khat$ as a diagnostic. Vehtari et al. @vehtari2024psis established asymptotic consistency for $k < 1$, derived the $S^(k - 1)$ bias scaling from a truncated-Pareto approximation in their Section 3.2.3, and calibrated the capped reliability threshold $k^*(S) = min(1 - 1 / log_10 S, 0.7)$. Meanwhile, non-asymptotic IS theory @chatterjee2018sample @agapiou2017importance @sanzalonso2018importance characterized sample-size requirements for *unsmoothed* IS in terms of Kullback-Leibler and $chi^2$ divergences, leaving exact finite-sample moments, concentration inequalities, clipping effects, and debiasing tradeoffs of Pareto smoothing open.

This paper develops a finite-sample analysis separating the uncapped Pareto oracle, sample-maximum-clipped PSIS, fitted uncapped midpoint PSIS, and Hurwitz-debiased variants. We make four contributions:

1. Using the order-statistic law $P = (W_((S - M)) / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$, we prove a finite-sample bias identity on $"Pareto"(a, k)$ weights and expand it via Euler-Maclaurin summation for the Hurwitz zeta function $zeta(k, delta)$ @apostol1976introduction @olver2010nist (Theorem 1 and Proposition 1). At midpoint quantiles $delta = 1 / 2$, the leading signed bias is $a (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0$ (with scale $a = c^k$ for tail $c w^(-1 / k)$), independent of $M$. Evaluating at the unique zero $delta^*(k)$ of $zeta(k, delta) = 0$ eliminates the $O(S^(-(1 - k)))$ term, leaving $O(S^(-(1 - k)) M^(-k))$, while the finite-$M$ root $delta_M^*(k)$ gives zero oracle bias for every finite $(S, M)$.
2. We derive the finite-sample variance of uncapped oracle PSIS, $n EE[v(u)] / S^2 + Var(g(u))$ integrated over $P tilde.op op("Beta")(M + 1, S - M)$ (evaluated via Rényi exponential-spacing moments), obtaining leading scaling $Theta(S^(2k - 2) M^(1 - 2k))$ for $k in (1 / 2, 1)$ and $log(S / M) / S$ at $k = 1 / 2$ (Theorem 2). For uncapped oracle PSIS under $M = 3 sqrt(S)$, $op("Bias")^2 / op("MSE") -> 1$ for $k in (1 / 2, 1)$, whereas sample-maximum clipping introduces an $O(S^(k - 1))$ Fréchet clipping loss with variance $Theta(S^(2k - 2))$, keeping the clipped oracle squared-bias share below $1$. We also note how Hall's (1982) optimal tail-length order $M_"opt"(S) asymp S^(2 rho / (1 + 2 rho))$ arises on the non-degenerate Hall subclass (Remark 1).
3. Building on Vehtari et al.'s Section 3.2.3 truncated-Pareto scaling, we derive the near-pole expansion $(1 - k)(2^k - 1) zeta(k) = -1 + (2 log 2 + gamma_E)(1 - k) + O((1 - k)^2)$, yielding the oracle relative-bias frontier $1 - log(1 / epsilon) / (log S + 2 log 2 + gamma_E) + O((log S)^(-3))$ (Theorem 3). Combining conditional Bernstein bounds, rank-$(M + 1)$ Binomial Chernoff bounds, and an order-statistic sandwich establishes a one-sided upper-tail bound and $O(t^(-(M + 1) / k))$ extreme-tail decay for uncapped oracle PSIS centered at $g(u_0)$.
4. We evaluate Hurwitz-Zeta Debiased PSIS (`HZ-PSIS`, using a degree-10 Chebyshev polynomial accurate to $<= 7.5 times 10^(-5)$ on $[0, 0.995]$; Algorithms 1 and 2) and specialize the normalized-excess GPD-MLE bias factor of Drees, Ferreira, and de Haan @drees2004maximum to Hall's parameterization, obtaining $-((k - rho) / k)(1 + k) / ((1 + rho)(1 + k + rho))$ (Theorem 4). We also benchmark a composite second-order diagnostic against the one-sided Fisher buffer $khat_"std" + z (1 + max(khat_"std", 0)) / sqrt(M)$, showing the latter is a monotonic re-thresholding of $khat_"std"$ that outperforms our composite heuristic.

Section 7 evaluates these predictions across Monte Carlo studies up to $S = 200,000$, self-normalized IS, Rubin's Eight Schools @rubin1981estimation, and three simulated Bayesian polishing benchmarks (logistic regression and a 22-dimensional hierarchical Student-$t_4$ Radon-style model @gelman2007data).

= Related Work

*Importance sampling concentration and effective sample size.* Classical IS diagnostics rely on the effective sample size $ESS = (sum W_s)^2 / sum W_s^2$ @kong1994sequential @martino2017effective, which Elvira et al. @elvira2022rethinking showed can mislead when weights have infinite variance. Chatterjee and Diaconis @chatterjee2018sample established non-asymptotic sample-size thresholds $S approx exp(KL(p || g))$ for raw IS via truncation arguments, while Agapiou et al. @agapiou2017importance and Sanz-Alonso @sanzalonso2018importance connected IS cost to $chi^2$ divergence and intrinsic dimension. Defensive mixtures @hesterberg1995weighted @owen2000safe and adaptive proposals @bugallo2017adaptive @paananen2021implicitly prevent heavy tails by modifying $g$. When $g$ is fixed (as in PSIS-LOO or post-hoc importance polishing), weight modification is required. Ionides @ionides2008truncated analyzed truncated importance sampling (TIS), clipping weights above a threshold to trade negative bias for finite variance. Koopman et al. @koopman2009testing introduced extreme-value tests for the $k < 1 / 2$ finite-variance boundary, and Peruggia @peruggia1997variability and Epifani et al. @epifani2008case studied case-deletion IS weight tails in linear models. Vehtari et al. @vehtari2017practical @vehtari2024psis replaced hard clipping with GPD tail smoothing, establishing consistency for $k < 1$ and deriving the $S^(k - 1)$ bias scaling via a truncated-Pareto approximation.

*Extreme value theory and second-order regular variation.* Peaks-over-threshold (POT) modeling rests on the Pickands-Balkema-de Haan theorem @balkema1974residual @pickands1975statistical and regular variation theory @bingham1987regular @embrechts1997modelling, with GPD estimation developed via probability-weighted moments @hosking1987parameter, maximum likelihood @smith1987estimating @davison1990models @grimshaw1993computing @drees2004maximum, and empirical Bayes profile likelihood @zhang2009new. Hill @hill1975simple introduced the log-spacing tail estimator, and Hall @hall1982simple and de Haan and Stadtmuller @dehaan1996generalized formalized second-order regular variation governing finite-sample tail-index bias. Subsequent work developed second-order parameter estimators @fragaalves2003new and reduced-bias tail estimators @peng1998asymptotically @caeiro2005direct @dehaan2006extreme @gomes2015extreme. Drees, Ferreira, and de Haan @drees2004maximum established the exact asymptotic distribution of GPD MLEs for normalized excesses with free scale, which we apply directly to Bayesian importance-ratio families.

= Estimator Taxonomy and Exact Hurwitz-Zeta Bias Law

Let $W_1, dots, W_S tilde.op^"i.i.d." F$ be positive importance weights with survival function $overline(F)(w) = PP(W > w)$ and finite mean $Z = EE[W] < infinity$. Let $W_((1)) <= dots <= W_((S))$ denote the order statistics. Fix tail length $M in {1, dots, S - 1}$ with nominal tail fraction $p_0 = M / S$, random threshold $u = W_((S - M))$, lower sum $B_(S, M) = S^(-1) sum_(i=1)^(S - M) W_((i))$, and upper exceedances $X_j = W_((S - M + j)) - u >= 0$ ($j = 1, dots, M$). Given plotting-position offset $delta in (0, 1)$, define
$
  p_j(delta) = (j - delta) / M, quad 1 - p_j(delta) = (M - j + delta) / M, quad j = 1, dots, M.
$ <eq:plotting-pos>
Because theoretical properties depend on whether tail parameters are known and whether smoothed weights are clipped at $W_((S))$, we distinguish five estimators explicitly throughout the paper:

1. *Uncapped Pareto Oracle PSIS*, $Zhat_"PSIS"^"oracle"(delta)$: defined on exact $"Pareto"(a, k)$ weights ($overline(F)(w) = (w / a)^(-1 / k)$ for $w >= a > 0$, $k in (0, 1)$, with $Z = a / (1 - k)$), where the conditional exceedance law above $u$ is exact $"GPD"(k, k u)$, replacing the top $M$ weights by $tilde(W)_((S - M + j)) = u (1 - p_j(delta))^(-k)$ with no cap:
   $
     Zhat_"PSIS"^"oracle"(delta) = B_(S, M) + M / S Q_M(k; delta) u, quad Q_M(k; delta) := 1 / M sum_(m=0)^(M - 1) ((m + delta) / M)^(-k).
   $ <eq:oracle-psis>
   Here $m = M - j$ re-indexes from the largest replaced quantile ($m = 0$) down to the threshold.
2. *Sample-Maximum-Clipped PSIS*, $Zhat_"PSIS"^"cap"(delta)$: applies Vehtari et al.'s @vehtari2024psis upper cap $tilde(W)_((S - M + j)) = min(u + F_"GPD"^(-1)(p_j(delta); khat, hat(sigma)), W_((S)))$, where $F_"GPD"^(-1)(p; k, sigma) = (sigma / k)((1 - p)^(-k) - 1)$ for $k != 0$ (and $-sigma log(1 - p)$ for $k = 0$). We distinguish the *clipped oracle* $Zhat_"PSIS"^"oracle, cap"(1 / 2)$ (known $(k, k u)$) from *standard fitted Vehtari PSIS* $Zhat_"PSIS"^"cap"(1 / 2)$ (scale-equivariant Zhang-Stephens fit with weakly informative prior shrinkage).
3. *Fitted Uncapped Midpoint PSIS*, $Zhat_"PSIS"^"uncap"(1 / 2)$: uses the identical Zhang-Stephens fit $(khat, hat(sigma))$ and midpoint grid $delta = 1 / 2$, omitting the upper cap at $W_((S))$.
4. *Hurwitz-Zeta Debiased PSIS (`HZ-PSIS Offset`)*: replaces $delta = 1 / 2$ with the SE-regularized Hurwitz offset $delta_"reg"(khat, M)$ (Algorithm 1), evaluated in both its uncapped default (`HZ-PSIS Offset`) and matched capped ablation (`HZ-PSIS Capped`).
5. *`HZ-PSIS (Analytic)` and Direct Integrated-GPD Tail Mean*: `HZ-PSIS (Analytic)` keeps midpoint quantiles and rescales all $M$ exceedances uniformly so their mean equals the SE-regularized blend $(1 - lambda) overline(q)_"mid" + lambda hat(sigma) / (1 - k_"eval")$ between the midpoint excess mean $overline(q)_"mid"$ and the integrated-GPD excess mean $hat(sigma) / (1 - k_"eval")$ (with $lambda in [0, 1]$ defined in Section 6.1). For scalar $Z$ only, the direct integrated-GPD baseline replaces the tail sum by $M(u + hat(sigma) / (1 - k_"eval"))$ (with $k_"eval" = min(khat, 0.96)$ on $0 < khat < 1$, falling back to capped midpoint otherwise) without per-draw weights.

Recall that the Hurwitz zeta function $zeta(s, a) = sum_(n=0)^infinity (n + a)^(-s)$ ("Re"$(s) > 1, a > 0$) admits a meromorphic continuation to $bb(C) without {1}$ with a simple pole of residue $1$ at $s = 1$, satisfying $zeta(s, 1 / 2) = (2^s - 1) zeta(s) < 0$ for $s in (0, 1)$ @apostol1976introduction @olver2010nist.

#theorem(title: "Exact Finite-Sample Hurwitz-Zeta Bias Law for Uncapped Oracle PSIS")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(a, k)$ ($overline(F)(w) = (w / a)^(-1 / k)$ on $[a, infinity)$, equivalently $c w^(-1 / k)$ with scale $a = c^k > 0$) with $k in (0, 1)$, $1 <= M < S$, and $delta in (0, 1)$. Then:
  1. *(Exact Finite-Sample Identity)* For every finite $S >= 2$ and $1 <= M < S$,
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(delta)) = M / S EE[W_((S - M))] ( Q_M(k; delta) - 1 / (1 - k) ),
     $ <eq:exact-bias-id>
     where $P := (W_((S - M)) / a)^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$ yields
     $
       EE[W_((S - M))] = a dot (Gamma(S + 1) Gamma(M + 1 - k)) / (Gamma(M + 1) Gamma(S + 1 - k)).
     $
  2. *(Euler-Maclaurin Expansion)* As $M -> infinity$,
     $
       Q_M(k; delta) - 1 / (1 - k) = zeta(k, delta) M^(k - 1) + (delta - 1 / 2) M^(-1) - k / 2 (delta^2 - delta + 1 / 6) M^(-2) + O(M^(-3)).
     $ <eq:em-expansion>
     At $delta = 1 / 2$, the $M^(-1)$ term vanishes and the $M^(-2)$ coefficient is $+k / 24$; by strict convexity of $x mapsto x^(-k)$, $Q_M(k; 1 / 2) < (1 - k)^(-1)$ for every finite $M >= 1$.
  3. *(Exact $M$-Cancellation at Midpoint $delta = 1 / 2$)* For fixed $k in (0, 1)$, as $M -> infinity$ with $M / S -> 0$, the factors $M^1 dot M^(-k) dot M^(k - 1) = 1$ cancel identically, yielding signed bias and relative bias
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2)) = a (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0,
     $ <eq:hurwitz-bias-law>
     $
       (op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))) / Z = (1 - k) (2^k - 1) zeta(k) S^(-(1 - k)) + O(S^(-(1 - k)) M^(-1)) < 0.
     $ <eq:hurwitz-rel-bias>
]

#proof[
  *Part 1.* Conditional on $u = W_((S - M))$, the $M$ upper order statistics have the joint law of order statistics of $M$ independent draws from $"Pareto"(u, k)$, whose conditional mean is $u / (1 - k)$. Hence $EE[S^(-1) sum_(j=1)^M W_((S - M + j)) | u] = (M / S) u / (1 - k)$, so $EE[B_(S, M)] + (M / S) EE[u] / (1 - k) = EE[Zhat_"IS"] = Z$ identically for all finite $(S, M)$. Subtracting $Z$ from $EE[Zhat_"PSIS"^"oracle"(delta)] = EE[B_(S, M)] + (M / S) Q_M(k; delta) EE[u]$ gives @eq:exact-bias-id. Since $U_i := (W_i / a)^(-1 / k) tilde.op^"i.i.d." op("Uniform")(0, 1)$ is strictly decreasing in $W_i$, the $M$ values strictly above $u$ map to $M$ values strictly below $P = (u / a)^(-1 / k)$, so $P = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$ has density $B(M + 1, S - M)^(-1) p^M (1 - p)^(S - M - 1)$. Evaluating $EE[W_((S - M))] = a EE[P^(-k)] = a B(M + 1 - k, S - M) / B(M + 1, S - M)$ yields the stated gamma ratio.

  *Part 2.* For $"Re"(s) > 1$, $sum_(m=0)^(M - 1) (m + delta)^(-s) = zeta(s, delta) - zeta(s, M + delta)$. By the Euler-Maclaurin expansion of $zeta(s, M + delta)$ (@olver2010nist, eq. 25.11.43, extended to $bb(C) without {1}$ by analytic continuation),
  $
    zeta(k, M + delta) = (M + delta)^(1 - k) / (k - 1) + 1 / 2 (M + delta)^(-k) + k / 12 (M + delta)^(-k - 1) + O(M^(-k - 3)).
  $
  Expanding $(M + delta)^(1 - k)$ and $(M + delta)^(-k)$ in powers of $M^(-1)$, negating, adding $zeta(k, delta)$, and multiplying by $M^(k - 1)$ gives @eq:em-expansion. By Jensen's inequality on each subinterval $[m / M, (m + 1) / M]$ for strictly convex $v mapsto v^(-k)$, $((m + 1 / 2) / M)^(-k) < M integral_(m / M)^((m + 1) / M) v^(-k) dif v$; summing over $m = 0, dots, M - 1$ proves $Q_M(k; 1 / 2) < (1 - k)^(-1)$ for all finite $M >= 1$.

  *Part 3.* By Stirling's ratio expansion, $Gamma(M + 1 - k) / Gamma(M + 1) = M^(-k)(1 + O(M^(-1)))$ and $Gamma(S + 1) / Gamma(S + 1 - k) = S^k (1 + O(S^(-1)))$, so $EE[W_((S - M))] = a (S / M)^k (1 + O(M^(-1)))$. Substituting $delta = 1 / 2$ (where $zeta(k, 1 / 2) = (2^k - 1) zeta(k) < 0$) into @eq:exact-bias-id yields @eq:hurwitz-bias-law, and dividing by $Z = a / (1 - k)$ yields @eq:hurwitz-rel-bias.
]

*Remark on scale and regular variation.* Multiplying all weights by $a > 0$ multiplies the signed bias @eq:hurwitz-bias-law (and its magnitude $|op("Bias")|$) by $a$ while leaving relative bias @eq:hurwitz-rel-bias scale-invariant. Theorem 1 requires an exact $"Pareto"(a, k)$ tail instead of only $L(w) -> c in (0, infinity)$: for instance, applying the same oracle replacement $u Q_M$ to a shifted Pareto $W = b + Y$ ($b > 0$, $Y tilde.op "Pareto"(1, k)$, where $L(w) -> 1$) adds an extra bias $b (M / S)(Q_M - 1)$, which exceeds $S^(k - 1)$ whenever $M = S^gamma$ with $k < gamma < 1$. Second-order deviations from exact Pareto tails are treated separately in Sections 4 and 6. Geometrically, the midpoint rule evaluates the largest replaced quantile at the nominal unconditional grid probability $p_0 dot (1 / (2 M)) = 1 / (2 S)$ (while the realized threshold survival $P tilde.op op("Beta")(M + 1, S - M)$ is random around $p_0$), explaining why $M$ cancels from the leading bias.

#proposition(title: "Unique Hurwitz-Zeta Zero and Exact Oracle Debiasing")[
  For every $k in (0, 1)$, the map $delta mapsto zeta(k, delta)$ is strictly decreasing on $(0, 1)$ with $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$ and $zeta(k, 1 / 2) < 0$. Consequently, on $"Pareto"(a, k)$ weights:
  1. There exists a unique asymptotic zero $delta^*(k) in (0, 1 / 2)$ solving $zeta(k, delta^*(k)) = 0$, satisfying $lim_(k arrow.b 0) delta^*(k) = 1 / 2$ and $lim_(k arrow.t 1) delta^*(k) / (1 - k) = 1$.
  2. Setting $delta = delta^*(k)$ cancels the $M^(k - 1)$ term in @eq:em-expansion, reducing uncapped oracle bias from $Theta(S^(-(1 - k)))$ to the nonzero remainder
     $
       op("Bias")(Zhat_"PSIS"^"oracle"(delta^*(k))) = a (delta^*(k) - 1 / 2) S^(-(1 - k)) M^(-k) (1 + O(M^(-1))) quad ("for fixed " k).
     $ <eq:hz-zero-bias>
     Under $M = 3 sqrt(S)$, this remainder decays as $O(S^(-(1 - k / 2)))$, which is faster than the $Theta(S^(-(3 / 4 - k / 2)))$ uncapped oracle standard deviation of Theorem 2 by a factor of $S^(-1 / 4)$ for every $k in (1 / 2, 1)$ (and is $o(S^(-1 / 2))$ for $k in (0, 1 / 2]$). Note that the $(1 + O(M^(-1)))$ factor is not uniform as $k -> 0$ because $delta^*(k) - 1 / 2 -> 0$.
  3. For every finite $M >= 1$, there exists a unique finite-$M$ root $delta_M^*(k) in (0, 1 / 2)$ solving $Q_M(k; delta_M^*(k)) = (1 - k)^(-1)$, satisfying $delta_M^*(k) = delta^*(k) + O(M^(-k))$ and achieving $op("Bias")(Zhat_"PSIS"^"oracle"(delta_M^*(k))) = 0$ (in the oracle arm, its tail sum equals the conditional tail mean $M u / (1 - k)$).
]

#proof[
  Differentiating the meromorphic continuation gives $partial / (partial delta) zeta(k, delta) = -k zeta(k + 1, delta) < 0$ since $k + 1 > 1$. From $zeta(k, delta) = delta^(-k) + zeta(k, 1 + delta)$, $lim_(delta arrow.b 0) zeta(k, delta) = +infinity$, while $zeta(k, 1 / 2) < 0$, establishing uniqueness of $delta^*(k) in (0, 1 / 2)$. Since $zeta(0, delta) = 1 / 2 - delta$, $lim_(k arrow.b 0) delta^*(k) = 1 / 2$; near $k = 1$, $zeta(k, 1 + delta) = (k - 1)^(-1) - psi(1 + delta) + O(1 - k)$ gives $delta^*(k) = (1 - k)(1 + O((1 - k) log(1 - k)))$. Substituting $zeta(k, delta^*(k)) = 0$ into @eq:em-expansion and @eq:exact-bias-id yields @eq:hz-zero-bias. For Part 3, $Q_M(k; delta)$ is continuous and strictly decreasing from $+infinity$ as $delta arrow.b 0$ to $Q_M(k; 1 / 2) < (1 - k)^(-1)$ (by Theorem 1, Part 2), giving a unique root $delta_M^*(k) in (0, 1 / 2)$ with identically zero oracle bias by @eq:exact-bias-id.
]

= Exact Beta-Integrated Variance, Clipping Law, and Tail-Length Tradeoff

We now establish the exact finite-sample variance of uncapped oracle PSIS, contrast it with sample-maximum-clipped PSIS via an exact Fréchet clipping law, and delimit the non-degenerate Hall subclass where an interior optimal tail length $M_"opt"(S)$ exists.

#theorem(title: "Exact Oracle Variance, Sample-Maximum Clipping Variance, and Bias Dominance")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $1 <= M < S$, $n = S - M - 1$, and $P = u^(-1 / k) = U_((M + 1)) tilde.op op("Beta")(M + 1, S - M)$. Let $mu_<(u) = EE[W | W < u] = (1 - P^(1 - k)) / ((1 - k)(1 - P))$, $v(u) = Var(W | W < u)$, and $g(u) = (n mu_<(u) + (1 + M Q_M(k; delta)) u) / S$. Then:
  1. *(Exact Finite-Sample Uncapped Oracle Variance)* For every finite $S >= 2$ and $1 <= M < S$,
     $
       Var(Zhat_"PSIS"^"oracle"(delta)) = n / S^2 EE[v(u)] + Var(g(u)),
     $ <eq:oracle-var-exact>
     where both expectations are taken over $P tilde.op op("Beta")(M + 1, S - M)$. (At $S = 2, M = 1, k = 0.75, delta = 1 / 2$, $n = 0$ and @eq:oracle-var-exact evaluates in closed form to $((1 + 2^(3 / 4)) / 2)^2 (4 - (8 / 5)^2) = 2.589125$.) As $M -> infinity$ with $M = c_M S^gamma$ ($0 < gamma < 1$),
     $
       Var(Zhat_"PSIS"^"oracle"(delta)) tilde.op cases(
         k^2 / ((1 - k)^2 (1 - 2k)) S^(-1) & "if " k in (0, 1 / 2),
         (log(S / M)) / S & "if " k = 1 / 2,
         ( 1 / (2k - 1) + 1 / (1 - k)^2 ) S^(2k - 2) M^(1 - 2k) & "if " k in (1 / 2, 1),
       )
     $ <eq:oracle-var-asym>
     with relative correction $O(M^(-(1 - k)))$ for $k in (1 / 2, 1)$ because $1 + k Q_M = (1 - k)^(-1) + k zeta(k, delta) M^(k - 1) + dots$ (convergence is slow near $k = 1$: at $k = 0.90$, exact over asymptotic variance is `0.32`, `0.45`, and `0.55` at $S = 10^4, 10^6, 10^8$).
  2. *(Uncapped Plug-In Fisher Contraction and Bias Dominance)* For a scale-equivariant fit $(khat, hat(sigma))$ on an exact Pareto tail, let $H = M^(-1) sum_(j=1)^M tilde(W)_((S - M + j)) / u$ be the normalized fitted tail mean (independent of $u$ and the lower sample). Whenever the second moment of $H$ exists, the fitted variance is
     $
       Var(Zhat_"PSIS"^"fit") = n / S^2 EE[v(u)] + p_0^2 EE[u^2] Var(H) + Var(g(u) + p_0 u (EE[H] - Q_M)).
     $ <eq:exact-fitted-var>
     Linearizing the integrated-mean functional $u + hat(sigma) / (1 - khat)$ (`GPD Mean` baseline) via the GPD MLE Fisher covariance $M^(-1) mat((1 + k)^2, -(1 + k); -(1 + k), 2(1 + k))$ yields the asymptotic plug-in variance term
     $
       V_"plug" = (k^2 (1 + k) (1 - k + 2 k^2)) / (1 - k)^4 S^(2k - 2) M^(1 - 2k), quad k in (1 / 2, 1),
     $ <eq:v-plug>
     sharing the $S^(2k - 2) M^(1 - 2k)$ scaling of @eq:oracle-var-asym; for midpoint PSIS, @eq:v-plug applies only once $M^(1 - k) >> log M$. Under $M = 3 sqrt(S)$, uncapped oracle standard deviation decays as $Theta(S^(-1 / 2))$ ($k < 1 / 2$), $Theta(sqrt(log(S / M) / S))$ ($k = 1 / 2$), and $Theta(S^(-(3 / 4 - k / 2)))$ ($k in (1 / 2, 1)$). Because $3 / 4 - k / 2 > 1 - k$ for $k in (1 / 2, 1)$, uncapped oracle midpoint PSIS is asymptotically bias-dominated: $op("Bias")^2 / op("MSE") -> 1$.
  3. *(Sample-Maximum Clipping Variance Law)* For sample-maximum-clipped oracle PSIS $Zhat_"PSIS"^"oracle, cap"(1 / 2) = Zhat_"PSIS"^"oracle"(1 / 2) - L_(S, M)$, write $Y_M := W_((S)) / (u M^k)$. Conditional on $u$, $Y_M arrow.r^d Y tilde.op op("Fréchet")(1 / k)$ ($PP(Y <= y) = exp(-y^(-1 / k))$, equivalently $Y = E^(-k)$ with $E tilde.op op("Exp")(1)$). Define the nondegenerate clipping functional
     $
       Phi_k(y) := sum_(m=0)^infinity ((m + 1 / 2)^(-k) - y)_+.
     $ <eq:clip-phi>
     Then $0 < EE[Phi_k(Y)] < infinity$ and $0 < Var(Phi_k(Y)) < infinity$, and as $M, S / M -> infinity$: for every $k in (0, 1)$,
     $
       op("Bias")(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = ( (2^k - 1) zeta(k) - EE[Phi_k(Y)] ) S^(k - 1) (1 + o(1)),
     $
     and for every $k in (1 / 2, 1)$,
     $
       Var(Zhat_"PSIS"^"oracle, cap"(1 / 2)) = Var(Phi_k(Y)) S^(2k - 2) (1 + o(1))
     $ <eq:clipped-var-law>
     (whereas at $k = 1 / 2$ the conditional body variance contributes the leading $log(S / M) / S$ term, and for $k in (0, 1 / 2)$ it contributes the leading $Var(W) / S$ term while the clipping variance is $o(S^(-1))$). Thus, for every $k in (1 / 2, 1)$, sample-maximum clipping inflates variance from $Theta(S^(2k - 2) M^(1 - 2k))$ to $Theta(S^(2k - 2))$ (a factor $M^(2k - 1) -> infinity$). Consequently, $op("Bias")^2 / op("MSE")$ for sample-maximum-clipped oracle PSIS does *not* converge to $1$, converging instead to the strictly sub-unit limit
     $
       F_"cap"(k) = ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 ) / ( ((2^k - 1) zeta(k) - EE[Phi_k(Y)])^2 + Var(Phi_k(Y)) ) < 1.
     $ <eq:clipped-share-limit>
]

#proof[
  *Part 1.* Conditional on $u = W_((S - M))$, the $n = S - M - 1$ *unordered* lower draws are i.i.d. from $"Pareto"(1, k)$ truncated to $[1, u]$ (their order statistics are dependent, but their sum equals the sum of unordered draws), while the threshold observation $u$ and smoothed tail $(M / S) Q_M u$ are deterministic functions of $u$. Applying the Law of Total Variance yields @eq:oracle-var-exact identically, with $Var(g(u))$ capturing the body-threshold covariance. Writing $u = p^(-k)$ with $p = P tilde.op op("Beta")(M + 1, S - M)$, we have $EE[P] = (M + 1) / (S + 1) = p_0 + O(S^(-1))$ and $Var(P) = (p_0 (1 - p_0) / S)(1 + O(M^(-1) + S^(-1)))$. Differentiating $g(p^(-k))$ directly gives
  $
    g'(p) = -(n / S) (p^(-k) - mu_<(p)) / (1 - p) - k ((1 + M Q_M) / S) p^(-k - 1),
  $
  whose threshold-observation term $-k u_0 / (S p_0) = -k u_0 / M$ is retained. Standard moment bounds for $P^(-k)$ and $log P$ under $P tilde.op op("Beta")(M + 1, S - M)$ control the delta-method remainder in $Var(g(u))$ and the replacement of $EE[v(u)]$ by $v(u_0)$ to $o(1)$ relative error. For $k in (1 / 2, 1)$, $v(u_0) = (S / M)^(2k - 1) / (2k - 1) (1 + o(1))$ gives $(n / S^2) EE[v(u)] tilde.op (2k - 1)^(-1) S^(2k - 2) M^(1 - 2k)$, while $g'(p_0) tilde.op -(1 - k)^(-1) u_0$ gives $Var(g(u)) tilde.op (1 - k)^(-2) S^(2k - 2) M^(1 - 2k)$. At $k = 1 / 2$, $m_2(u_0) = (log(S / M)) / (1 - p_0)$ and $mu_<(u_0) = 2(1 - p_0^(1 / 2)) / (1 - p_0) = 2 + o(1)$, so $v(u_0) = log(S / M) - 4 + o(1)$, giving $S dot (n / S^2) EE[v(u)] = log(S / M) - 4 + o(1)$; simultaneously $g'(p_0) tilde.op -2 u_0$ gives $S dot Var(g(u)) = 4 + o(1)$. The $-4$ and $+4$ constants cancel, leaving $Var(Zhat_"PSIS"^"oracle") tilde.op log(S / M) / S$. For $k in (0, 1 / 2)$, $v(u_0) -> Var(W)$ and $Var(g(u)) = o(S^(-1))$.

  *Part 2.* For exact Pareto weights, $(W_((S - M + j)) - u) / u$ is independent of $u$ and the lower draws, so a scale-equivariant fit produces a normalized tail statistic $H$ independent of $(u, B_(S, M))$. Conditioning on $u$ yields $EE[Var(Zhat_"PSIS"^"fit" | u)] = (n / S^2) EE[v(u)] + p_0^2 EE[u^2] Var(H)$ and $EE[Zhat_"PSIS"^"fit" | u] = g(u) + p_0 u (EE[H] - Q_M)$, establishing @eq:exact-fitted-var. Contracting the gradient $(M u_0 / S)(k / (1 - k)^2, k / (1 - k))$ of $(M / S)(u_0 + sigma / (1 - k))$ against the GPD Fisher covariance @smith1987estimating gives @eq:v-plug. Note that bridging @eq:v-plug to finite-sample variance of a practical fitted rule additionally requires moment convergence of $H$ (controlling finite-$M$ quantiles, rare $khat >= 1$ draws, and the Zhang-Stephens empirical Bayes shrinkage). Substituting $M = 3 sqrt(S)$ into @eq:oracle-var-asym yields the stated SD rates and uncapped bias dominance for $k in (1 / 2, 1)$.

  *Part 3.* Put $T_M := Y_M^(-1 / k) = M (W_((S)) / u)^(-1 / k)$. Conditional on $u$, $PP(T_M > x | u) = (1 - x / M)_+^M <= e^(-x)$ for all $x >= 0$ uniformly in $M$, so $Y_M arrow.r^d Y = E^(-k)$ ($E tilde.op op("Exp")(1)$). The clipping loss is
  $
    L_(S, M) = (u M^k) / S sum_(m=0)^(M - 1) ((m + 1 / 2)^(-k) - Y_M)_+ = (u M^k) / S Phi_(k, M)(Y_M).
  $
  Note $Phi_k(y) = 0$ for $y >= 2^k$ (which occurs with limiting probability $1 - e^(-1 / 2) approx 0.393$, so clipping occurs with probability $e^(-1 / 2) approx 0.607$) and is strictly positive and decreasing on $(0, 2^k)$. Comparing the finite sum with $integral_0^(T_M) x^(-k) dif x = T_M^(1 - k) / (1 - k)$ gives the uniform bound $0 <= Phi_(k, M)(Y_M) <= C_k (1 + T_M^(1 - k))$ for a constant $C_k$ independent of $M$. Since $PP(T_M > x | u) <= e^(-x)$ bounds all moments of $T_M^(1 - k)$ uniformly in $M$, both $Phi_(k, M)(Y_M)$ and $Phi_(k, M)(Y_M)^2$ are uniformly integrable, giving $EE[Phi_(k, M)(Y_M) | u] -> EE[Phi_k(Y)] in (0, infinity)$ and $Var(Phi_(k, M)(Y_M) | u) -> Var(Phi_k(Y)) in (0, infinity)$. Because $u = P^(-k)$ with $p_0 = M / S$, we have $u M^k / S = P^(-k) M^k / S = S^(k - 1) (P / p_0)^(-k) ->^P S^(k - 1)$ with normalized second moment $EE[(u M^k / S)^2] = S^(2k - 2)(1 + O(M^(-1)))$. Conditioning on $u$ yields $EE[L_(S, M)] = EE[Phi_k(Y)] S^(k - 1)(1 + o(1))$ for all $k in (0, 1)$, and $Var(L_(S, M)) = EE[Var(L_(S, M) | u)] + Var(EE[L_(S, M) | u]) = Var(Phi_k(Y)) S^(2k - 2)(1 + o(1)) + O(S^(2k - 2) M^(-1)) = Var(Phi_k(Y)) S^(2k - 2)(1 + o(1))$. For $k in (1 / 2, 1)$, $Var(Zhat_"PSIS"^"oracle"(1 / 2)) = O(S^(2k - 2) M^(1 - 2k)) = o(S^(2k - 2))$, so Cauchy-Schwarz bounds the covariance term by $|Cov(Zhat_"PSIS"^"oracle"(1 / 2), L_(S, M))| <= sqrt(Var(Zhat_"PSIS"^"oracle"(1 / 2)) Var(L_(S, M))) = O(S^(2k - 2) M^(1 / 2 - k)) = o(S^(2k - 2))$, establishing @eq:clipped-var-law and @eq:clipped-share-limit. For $k <= 1 / 2$, conditioning on $u$ leaves the lower draws independent of $L_(S, M)$, so the body variance from Part 1 remains leading ($log(S / M) / S$ at $k = 1 / 2$ and $Var(W) / S$ for $k < 1 / 2$) while $Var(L_(S, M)) = O(S^(2k - 2)) = o(S^(-1))$ for $k < 1 / 2$ and $O(S^(-1)) = o(log(S / M) / S)$ at $k = 1 / 2$.
]

Numeric evaluation of @eq:clip-phi via $Y = E^(-k)$ ($E tilde.op op("Exp")(1)$) yields $F_"cap"(k) = 0.902, 0.945, 0.976, 0.987, 0.994$ at $k = 0.60, 0.70, 0.80, 0.85, 0.90$ (with $Var(Phi_k(Y)) = 0.217, 0.285, 0.363, 0.406, 0.452$). Thus, although clipped oracle PSIS still has large squared-bias share at very heavy $k$, sample-maximum clipping changes the asymptotic variance order from $S^(2k - 2) M^(1 - 2k)$ to $S^(2k - 2)$.

We next examine when a bias-variance tradeoff in $M$ exists under Hall's second-order class. No universal interior optimum exists on the full Hall class: consider the *shifted Pareto* distribution $W = a + Y$ with $a > 0$ and $Y tilde.op "Pareto"(1, k)$. Its survival function is $w^(-1 / k)(1 + (a / k) w^(-1) + O(w^(-2)))$, which belongs to Hall's class with $d = a / k != 0$ and $rho = k$. Yet for every threshold $u > a + 1$, the exceedance $W - u | W > u$ is *exact* $"GPD"(k, k(u - a))$. A free-scale GPD fit absorbs the shift completely, so excess-GPD model-misspecification bias is identically zero and, in the asymptotic order of @eq:oracle-var-asym and @eq:v-plug, larger $M$ reduces the leading variance order without incurring a model-misspecification bias tradeoff. An interior optimum arises only when the fitted excess-mean misspecification bias itself is non-vanishing.

*Remark 1 (Hall's Optimal Tail-Length Order on the Non-Degenerate Subclass).* Suppose the weight survival function satisfies Hall's second-order condition @hall1982simple @dehaan1996generalized
$
  overline(F)(w) = c w^(-1 / k) (1 + d w^(-rho / k) + o(w^(-rho / k))), quad k in (1 / 2, 1), quad rho > 0, quad d != 0,
$ <eq:hall-class>
with $rho != k$ (excluding shifted Pareto laws where $rho = k$ and free-scale GPD excess bias vanishes). If an uncapped, midpoint-debiased GPD tail estimator has leading excess-mean misspecification bias $op("Bias")_"2nd" = Theta((M / S)^(1 - k + rho))$ and variance $Theta(S^(2k - 2) M^(1 - 2k))$ (as in @eq:oracle-var-asym and @eq:v-plug), equating squared bias to variance cancels $k$ and recovers Hall's (1982) @hall1982simple optimal tail-index order $M_"opt"(S) asymp S^((2 rho) / (1 + 2 rho))$, yielding RMSE $Theta(S^(-(1 - k + rho) / (1 + 2 rho)))$, an exponent gain of $rho (2k - 1) / (1 + 2 rho) > 0$ over the $S^(-(1 - k))$ midpoint-bias barrier.

= Oracle Bias Frontier and Non-Asymptotic Upper-Tail Bounds

Vehtari et al. (@vehtari2024psis, Section 3.2.3) derived the $S^(k - 1)$ relative-bias scaling from a truncated-Pareto approximation and calibrated the capped practical warning rule $min(1 - 1 / log_10 S, 0.7)$ at 10% error. Theorem 3 sharpens that scaling into the near-pole Hurwitz-zeta expansion for uncapped oracle PSIS and establishes a one-sided upper-tail bound around $g(u_0)$ with a polynomial extreme-tail bound.

#theorem(title: "Uniform Near-Pole Oracle Bias Frontier and One-Sided Upper-Tail Bound")[
  Let $W_1, dots, W_S tilde.op^"i.i.d." "Pareto"(1, k)$ with $k in (0, 1)$, $Z = (1 - k)^(-1)$, and $M = c_M S^gamma$ ($0 < gamma < 1$).
  1. *(Near-Pole Oracle Relative-Bias Frontier)* Put $h = 1 - k$. As $h arrow.b 0$,
     $
       h (2^(1 - h) - 1) zeta(1 - h) = -1 + (2 log 2 + gamma_E) h + O(h^2),
     $ <eq:pole-expansion>
     where $gamma_E approx 0.5772$ is the Euler-Mascheroni constant. Assuming existence and uniqueness of the solution $k^*(S; epsilon) = 1 - h^*(S; epsilon)$ to $|op("Bias")(Zhat_"PSIS"^"oracle"(1 / 2))| / Z = epsilon$, for any compact range of $epsilon in (0, 1)$ and $c_M > 0$ it satisfies uniformly as $S -> infinity$:
     $
       h^*(S; epsilon) = (log(1 / epsilon)) / (log S + 2 log 2 + gamma_E) + O((log S)^(-3)) = (log_10(1 / epsilon)) / (log_10 S) + O((log S)^(-2)).
     $ <eq:kstar-derivation>
     At $epsilon = 0.10$, the leading term $1 - 1 / log_10 S$ matches the uncapped formula of Vehtari et al. @vehtari2024psis (which they cap at $0.7$ in practice; e.g., $1 - 1 / log_10(2000) = 0.697$, while the uncapped oracle bias crossing is $0.763$ and fitted capped PSIS empirical RMSE crossing is $0.707$). Neither this oracle bias frontier nor a fitted RMSE crossing constitutes a risk guarantee conditional on observed $khat$.
  2. *(Non-Asymptotic One-Sided Upper-Tail Bound around $g(u_0)$)* Write $g(u) = EE[Zhat_"PSIS"^"oracle"(delta) | u]$, $u_0 = (S / M)^k$, $p_1 = (M + 1) / S$, and $p_0 = M / S$. For any $t > 0$ and any split $theta in (0, 1)$, let $u^* > u_0$ solve $g(u^*) - g(u_0) = theta t$, with $p^* = (u^*)^(-1 / k) < p_0 < p_1$. Then
     $
       PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= exp(-S D_"KL"(p_1 || p^*)) + exp( - (S^2 (1 - theta)^2 t^2) / (2 n v(u^*) + (2 / 3) S (u^* - 1) (1 - theta) t) ),
     $ <eq:psis-concentration>
     where $D_"KL"(q || p) = q log(q / p) + (1 - q) log((1 - q) / (1 - p))$. In addition, the order-statistic sandwich
     $
       (1 + M Q_M) / S u <= Zhat_"PSIS"^"oracle"(delta) <= (S - M + M Q_M) / S u
     $ <eq:order-sandwich>
     implies for every $t > 0$ and fixed $(S, M)$ the extreme-tail bound
     $
       PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= PP(op("Bin")(S, u_"sand"^(-1 / k)) >= M + 1) <= binom(S, M + 1) u_"sand"^(-(M + 1) / k) = O(t^(-(M + 1) / k)),
     $ <eq:extreme-sandwich>
     where $u_"sand" = S (g(u_0) + t) / (S - M + M Q_M)$. In the moderate-deviation regime $t / sqrt(V_"oracle") -> infinity$ with $t = o(p_0 u_0)$, @eq:psis-concentration yields sub-Gaussian upper-tail decay $PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= 2 exp(-c t^2 / V_"oracle")$ (for $c > 0$ depending on $k$ and $theta$). This bound is one-sided around the biased conditional mean $g(u_0)$ (which sits below $Z$ by the Hurwitz bias), does not bound the lower tail, and has no matching lower bound (non-trivial archived bounds exceed empirical frequencies by `5.9x` to `220.3x`). By contrast, for raw IS on $k in (1 / 2, 1)$ in the large-deviation regime $t >> S^(k - 1)$, Nagaev's big-jump equivalence @nagaev1979large gives $PP(Zhat_"IS" - Z > t) tilde.op S^(1 - 1 / k) t^(-1 / k)$.
]

#proof[
  *Part 1.* Using $zeta(1 - h) = -h^(-1) + gamma_E + O(h)$ and $2^(1 - h) - 1 = 2 e^(-h log 2) - 1 = 1 - 2 h log 2 + O(h^2)$, multiplying gives
  $
    h (2^(1 - h) - 1) zeta(1 - h) = (1 - 2 h log 2 + O(h^2))(-1 + gamma_E h + O(h^2)) = -1 + (2 log 2 + gamma_E) h + O(h^2),
  $
  establishing @eq:pole-expansion. To pass uniformly to $k = 1 - h(S) arrow.t 1$ with $h(S) asymp (log S)^(-1)$ and $M = c_M S^gamma -> infinity$, note that the exact finite-sample identity @eq:exact-bias-id gives relative bias
  $
    (1 - k) M / S EE[W_((S - M))] (Q_M(k; 1 / 2) - 1 / (1 - k)).
  $
  Stirling's expansion holds uniformly for $k in (0, 1)$ with relative error $O(M^(-1)) = o((log S)^(-3))$, while by Euler-Maclaurin the remainder in $h (Q_M(1 - h; 1 / 2) - h^(-1)) - h zeta(1 - h, 1 / 2) M^(-h)$ is $O(h M^(-2)) = o(M^(-h) (log S)^(-3))$. Thus the exact relative bias equals $|h (2^(1 - h) - 1) zeta(1 - h)| S^(-h) (1 + O(M^(-1)))$. Taking natural logarithms of $(1 - (2 log 2 + gamma_E) h + O(h^2)) e^(-h log S) = epsilon$ yields $h (log S + 2 log 2 + gamma_E) + O(h^2) = log(1 / epsilon)$, solving to @eq:kstar-derivation.

  *Part 2.* Decompose $Zhat_"PSIS"^"oracle"(delta) - g(u_0) = (B_(S, M) - EE[B_(S, M) | u]) + (g(u) - g(u_0))$. For any $theta in (0, 1)$,
  $
    PP(Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t) <= PP(g(u) - g(u_0) > theta t) + PP(B_(S, M) - EE[B_(S, M) | u] > (1 - theta) t, u <= u^*).
  $
  Because $g(u)$ is strictly increasing on $[1, infinity)$, $\{g(u) - g(u_0) > theta t\} = \{u > u^*\} = \{U_((M + 1)) < p^*\}$, which equals the exact binomial event $\{op("Bin")(S, p^*) >= M + 1\}$. By the Sanov-Chernoff bound @boucheron2013concentration, for $p^* < p_1 = (M + 1) / S$ this probability is at most $exp(-S D_"KL"(p_1 || p^*))$ (and since $D_"KL"(p || p^*)$ increases in $p > p^*$, at most $exp(-S D_"KL"(p_0 || p^*))$). For the second term, conditional on $u <= u^*$, $B_(S, M) - EE[B_(S, M) | u] = S^(-1) sum_(i=1)^n (Y_i - EE[Y_i])$ is an average of $n = S - M - 1$ independent centered random variables bounded in $[1 - u, u - 1]$ with $u - 1 <= u^* - 1$. Moreover, for $"Pareto"(1, k)$, $v(u) = Var(W | W < u)$ is strictly increasing in $u >= 1$: writing $v(u) = integral_1^u (w - mu_<(u))^2 f(w) dif w / F(u)$, differentiating gives $v'(u) = (f(u) / F(u)) [(u - mu_<(u))^2 - v(u)] > 0$ because $(u - mu_<(u))^2 > EE[(W - mu_<(u))^2 | W < u]$ holds for every random variable supported on $[1, u]$ whose right endpoint exceeds $mu_<(u) + op("SD")_<(u)$ (for $"Pareto"(1, k)$ with $k > 0$, the density is strictly decreasing on $[1, u]$, so the truncated mean lies below the midpoint $(1 + u) / 2$, ensuring $u - mu_<(u) > (u - 1) / 2 >= op("SD")_<(u)$ by Popoviciu's inequality). Thus $v(u) <= v(u^*)$ pointwise on $\{u <= u^*\}$, and conditional Bernstein's inequality @boucheron2013concentration gives the second summand in @eq:psis-concentration.

  In the moderate-deviation regime $t / sqrt(V_"oracle") -> infinity$ with $t = o(p_0 u_0)$ (which requires $sqrt(V_"oracle") = o(p_0 u_0)$, satisfied for all $k in (0, 1)$ under $M = 3 sqrt(S)$), since $|g'(p_0)| asymp u_0$, solving $g(u^*) - g(u_0) = theta t$ yields $(p_0 - p^*) / p_0 asymp t / (p_0 u_0) -> 0$, so $p^* / p_0 -> 1$. Expanding $g(u^*) - g(u_0) tilde.op |g'(p_0)| (p_0 - p^*)$ and $S D_"KL"(p_1 || p^*) tilde.op S (p_1 - p^*)^2 / (2 p_0)$ makes the first summand in @eq:psis-concentration at most $exp(-c_1 t^2 / V_"thresh")$. Simultaneously, $(n / S) v(u_0) / u_0$ scales as $p_0^(1 - k) = p_0 u_0$ ($k in (1 / 2, 1)$), $p_0^(1 / 2) log(S / M) >> p_0 u_0$ ($k = 1 / 2$), and $p_0^k >> p_0^(1 - k) = p_0 u_0$ ($k in (0, 1 / 2)$), so $t = o(p_0 u_0)$ ensures $(u^* - 1) t = o((n / S) v(u^*))$ across all $k in (0, 1)$, making the Bernstein denominator quadratic-dominated and bounding the second summand by $exp(-c_2 t^2 / V_"body")$. Since $V_"thresh", V_"body" <= V_"oracle"$, summing both bounds gives at most $2 exp(-c t^2 / V_"oracle")$ with $c = min(c_1, c_2)$. Note that for fixed $(S, M)$ and $t -> infinity$, the Bernstein denominator in @eq:psis-concentration grows as $t^2$ because $u^*$ grows linearly in $t$, so @eq:psis-concentration alone does not yield polynomial decay in $t$. Instead, since $1 <= W_((i)) <= u$ for all $i = 1, dots, S - M$, @eq:order-sandwich holds deterministically. Consequently $\{Zhat_"PSIS"^"oracle"(delta) - g(u_0) > t\} subset.eq \{u > u_"sand"\} = \{op("Bin")(S, u_"sand"^(-1 / k)) >= M + 1\}$, proving @eq:extreme-sandwich directly.
]

Theorems 1 through 3 divide the $(k, S)$ plane for $k in (0, 1)$ into three reference regimes: (I) *Sub-critical CLT* ($0 < k < 1 / 2$), where both raw IS and PSIS achieve $O(S^(-1 / 2))$ RMSE; (II) *PSIS variance-stabilized regime* ($1 / 2 <= k < k^*(S)$), an oracle statement where raw IS has infinite MSE on Pareto weights while uncapped oracle PSIS retains finite MSE and a sub-Gaussian upper-tail bound; and (III) *Bias-threshold regime* ($k^*(S) <= k < 1$), where midpoint bias exceeds $epsilon Z$. The boundary $k >= 1$ (infinite mean on Pareto weights) lies outside Theorems 1 through 3.

= Second-Order Bias of $khat$ and Debiased Algorithms

In Bayesian importance sampling, weights rarely follow an exact Pareto law. We next specialize the normalized-excess GPD-MLE bias theorem of Drees, Ferreira, and de Haan @drees2004maximum to Hall's parameterization and analyze our two algorithmic extensions.

#theorem(title: "Second-Order Bias of GPD Maximum Likelihood (Specialization to Hall's Class)")[
  Let $U(t) = F^(-1)(1 - 1 / t)$ satisfy Hall's second-order quantile condition @hall1982simple @dehaan1996generalized
  $
    U(t) = c_0 t^k (1 + A(t) / rho + o(|A(t)|)), quad A(t) = plus.minus b t^(-rho) quad (b > 0), quad k > 0, quad rho > 0,
  $ <eq:u-hall>
  with deterministic scale normalization $a(t) = c_0 k t^k$. Let $khat_"MLE"$ be the regular local root of the GPD maximum likelihood score equations (@drees2004maximum, eq. 7, Theorem 2.1, Corollary 2.1; see also @dehaan2006extreme, Theorem 3.4.2) fitted with free scale to the top $M$ exceedances above $u = W_((S - M))$ as $M -> infinity$, $M / S -> 0$, and $sqrt(M) A(S / M) -> lambda in RR$. Then:
  1. *(Normalized-Excess Asymptotic Bias)* Specializing @drees2004maximum (Theorem 2.1, Corollary 2.1) with second-order parameter $rho' = -rho$ and rescaled perturbation $Psi(x) = (x^(rho - k) - 1) / (k rho)$ ($rho != k$),
     $
       sqrt(M)(khat_"MLE" - k) arrow.r^d Normal( -lambda (k - rho) / k dot (1 + k) / ((1 + rho)(1 + k + rho)), (1 + k)^2 ).
     $ <eq:gpd-2nd-bias>
     When $A(t) > 0$, $khat_"MLE"$ is asymptotically biased downward if $k > rho$ and upward if $rho > k$. For a shifted Pareto $W = b + Y$ ($U(t) = c_0 t^k + b$, $rho = k$), subtracting $u = b + Y_((S - M))$ eliminates $b$ sample-by-sample, giving zero asymptotic bias. (Note that @eq:gpd-2nd-bias is a weak-convergence limit for the GPD MLE root and does not imply an expansion of $EE[khat]$ for the Zhang-Stephens empirical Bayes estimator without controlling its profile likelihood and $O(M^(-1))$ WIP shrinkage.)
  2. *(Asymptotic Tail Structure of Canonical Ratio Families)*
     - *Student-$t$ ratio* ($g = t_n$, $p = t_m$ with $n = nu_g$, $m = nu_p = n(1 - k)$, $k in (0, 1)$): $W(theta)$ belongs to Hall's class @eq:u-hall with $rho = 2 / n$ and $A(t) > 0$ (relative $x_0^(-2)$ coefficient $(n - m)[m + 2(n + 1) / (n + 2)] / 2 > 0$). Whenever $k > 2 / n$, $(k - rho) / k > 0$ gives negative asymptotic bias in @eq:gpd-2nd-bias.
     - *Shifted and scale-mismatched Gaussian ratio* ($g = Normal(0, 1)$, $p = Normal(mu_p, (1 - k)^(-1))$, $b = mu_p (1 - k)$): the weight tail carries slowly varying factors outside Hall's class @eq:u-hall. Putting $L = log w$, as $L -> infinity$ the local reciprocal hazard slope satisfies
       $
         k_"eff"(w) := -(dif log w) / (dif log overline(F)(w)) = k + (|b| k) / sqrt(2 k L) + (b^2 - k^2) / (2 L) + O(L^(-3 / 2)).
       $ <eq:gauss-keff>
       Heuristically, at the finite experimental thresholds $L approx 1.0$-$1.6$ (where the neglected negative wing still carries 23%-43% of tail mass for $k >= 0.70$, and @eq:gauss-keff gives `0.567` vs. local slope `0.628` at $k = 0.70$ and `0.514` vs. `0.776` at $k = 0.90$), $|b| = |mu_p|(1 - k)$ shrinks toward $0$ as $k$ grows while $-k^2 / (2 L)$ and WIP shrinkage pull downward, consistent with the observed transition from upward bias at $k = 0.50$ to downward bias at $k in [0.70, 0.80]$.
]

#proof[
  *Part 1.* Using the deterministic scale $a(t) = c_0 k t^k$ directly on @eq:u-hall avoids differentiating the $o(|A(t)|)$ remainder. For any $y > 0$, since $A(t y) = y^(-rho) A(t)$,
  $
    (U(t y) - U(t)) / a(t) - (y^k - 1) / k = A(t) (y^(k - rho) - 1) / (k rho) + o(|A(t)|).
  $
  In the variable $x = 1 / y in (0, 1)$ of Drees, Ferreira, and de Haan (@drees2004maximum, eq. 7, Theorem 2.1, Corollary 2.1; see also Theorem 3.4.2 of @dehaan2006extreme), the normalized excess perturbation per unit $A(t)$ is $Psi(x) = (x^(rho - k) - 1) / (k rho)$. When $rho != k$, $Psi(x) / (x^(-k) - 1)$ is nonconstant, so eq. (7) and Theorem 2.1 of @drees2004maximum apply directly; substituting $Psi(x)$ into the GPD-MLE shape projection (@drees2004maximum, eq. 10) gives the signed asymptotic bias coefficient
  $
    (1 + k)^2 / k integral_0^1 [x^k - (2k + 1) x^(2k)] Psi(x) dif x = -(k - rho) / k dot (1 + k) / ((1 + rho)(1 + k + rho)),
  $
  yielding @eq:gpd-2nd-bias directly for the regular local likelihood root. For an exact shifted Pareto $W = b + Y$ ($U(t) = c_0 t^k + b$), subtracting the threshold $u = b + Y_((S - M))$ yields $W_((S - M + j)) - u = Y_((S - M + j)) - Y_((S - M))$ identically on every sample, proving exact equality of the fitted shapes and the centered $Normal(0, (1 + k)^2)$ limit directly. Moreover, for any $U(t) = c_0 t^k + b + o(1)$ with bounded $sqrt(M) / (S / M)^k$, coupling the upper order statistics to $Y$ through common uniforms leaves uniform exceedance remainders $max_(1 <= j <= M) |Delta_j| = o_p(1)$, which after scaling by $a(S / M) = c_0 k (S / M)^k$ satisfy $max_(1 <= j <= M) |Delta_j| / a(S / M) = o_p((S / M)^(-k)) = o_p(M^(-1 / 2))$; because the GPD log-likelihood score derivatives with respect to normalized exceedances are uniformly bounded on $[0, infinity)$ in a neighborhood of $(k, 1)$, the normalized score perturbation is $o_p(M^(-1 / 2))$, preserving the same centered $Normal(0, (1 + k)^2)$ limit for the regular local root.

  *Part 2.* For $X tilde.op t_n$, $PP(|X| > x) = C x^(-n)(1 - n^2 (n + 1) x^(-2) / (2(n + 2)) + O(x^(-4)))$. Inverting at $1 / t$ with $x_0 = (C t)^(1 / n)$ gives the absolute proposal quantile $x(t) = x_0 [1 - n(n + 1) x_0^(-2) / (2(n + 2)) + O(x_0^(-4))]$. Substituting into the density ratio $W(x) prop x^(n - m)[1 + (n(n + 1) - m(m + 1)) x^(-2) / 2 + O(x^(-4))]$ yields total $x_0^(-2)$ relative coefficient
  $
    (n(n + 1) - m(m + 1)) / 2 - (n - m) (n(n + 1)) / (2(n + 2)) = (n - m) / 2 ( m + (2(n + 1)) / (n + 2) ) > 0,
  $
  with $x_0^(-2) prop t^(-2 / n)$, so $rho = 2 / n$ and $A(t) > 0$. For the shifted Gaussian ratio, $L = log W(theta) = c_0 + (k / 2) theta^2 + b theta$ gives $dif L / dif theta = k theta + b$ identically; assuming $b >= 0$ on the dominant wing $theta > 0$ without loss of generality, the Mills ratio gives $-dif log overline(F)(w) / dif theta = theta + theta^(-1) + O(theta^(-3))$, hence
  $
    k_"eff"(w) = (k theta + b) / (theta + theta^(-1) + O(theta^(-3))) = k + b / theta - k / theta^2 + O(theta^(-3)).
  $
  Inverting $L = (k / 2) theta^2 + b theta + c_0$ gives $theta^(-1) = sqrt(k / (2 L))(1 + b / sqrt(2 k L) + O(L^(-1)))$, and substitution yields @eq:gauss-keff.
]

Note that in our Monte Carlo experiments using Vehtari's schedule $M asymp sqrt(S)$, Student-$t$ with $n = 10$ ($rho = 0.2$) has $sqrt(M) A(S / M) asymp S^(1 / 4 - rho / 2) = S^(0.15) -> infinity$, which lies outside Theorem 4's finite-$lambda$ regime; those experiments are therefore finite-threshold diagnostic observations, not quantitative verifications of @eq:gpd-2nd-bias.

== Algorithm 1: Hurwitz-Zeta Debiased PSIS (`HZ-PSIS`)

*Dimensionless normalization.* To keep Zhang-Stephens @zhang2009new profile optimization numerically conditioned across weight scales, we normalize positive exceedances by $x_"max" = x_M$ into $tilde(x)_j = x_j / x_"max" in [0, 1]$ before fitting $(khat, tilde(sigma))$, evaluate `log1p(-theta * x_tilde)`, and rescale $hat(sigma) = tilde(sigma) x_"max"$.

*SE-regularized debiasing and engineering scope.* Although every finite-$M$ GPD quantile $F_"GPD"^(-1)(p_j; khat, hat(sigma))$ remains finite at $khat = 1$ (since $p_j < 1$), directly plugging estimated $khat$ into $delta^*(khat)$ without regularization amplifies variance as $khat$ approaches $1$ because $delta^*(k) tilde.op 1 - k$ pushes the top plotting position toward $1$, mirroring the $1 / (1 - k)$ pole of the integrated GPD excess mean. We instead define $op("SE")(khat) = (1 + khat) / sqrt(M)$, $op("SNR") = max(1 - khat, 0) / (c_"reg" op("SE")(khat))$ ($c_"reg" = 1.5$), and blending weight $lambda = op("SNR")^2 / (1 + op("SNR")^2) in [0, 1]$, setting
$
  delta_"reg"(khat, M) = (1 - lambda) dot 1 / 2 + lambda dot hat(delta)_"Cheb"(max(0, min(khat, 1 - 0.5 op("SE")(khat)))),
$ <eq:delta-reg>
and evaluating GPD quantiles at $p_j = (j - delta_"reg") / M$ with $k_"eval" = min(khat, 0.96)$ without sample-maximum clipping on $0 < khat < 1$. We precompute a degree-10 Chebyshev polynomial for $g(k) = delta^*(k) / (1 - k)$ on $[0, 0.995]$ with coefficients $c_(0..10) = (+0.65752321, +0.20234519, +0.06225501, +0.02542046, +0.01206707, +0.00632740, +0.00355059, +0.00207678, +0.00122682, +0.00069100, +0.00031244)$. On a 50,000-point grid over $[0, 0.995]$, $|hat(delta)_"Cheb"(k) - delta^*(k)| <= 7.5 times 10^(-5)$ (maximum $7.426 times 10^(-5)$ near $k = 0.0201$), avoiding root evaluations on $[0, 0.995]$ (inputs above $0.995$ fall back to Newton root finding).

*Scope of asymptotic guarantees.* With the fixed polynomial approximation and fixed evaluation cap $k_"eval" <= 0.96$, the approximation error leaves a relative residual below $10^(-3)$ of the midpoint bias for $k <= 0.90$ (the Hurwitz-zeta coefficient $partial_delta zeta(k, delta)$ grows as $delta^(-k - 1)$, giving residual coefficients $7.9 times 10^(-4)$ at $k = 0.70$, $4.9 times 10^(-3)$ at $k = 0.90$, and $1.5 times 10^(-2)$ at $k = 0.96$), and the fixed cap $0.96$ leaves an $O((M / S)^(1 - k))$ discrepancy for $k in (0.96, 1)$. Asymptotic debiasing across all $k in (0, 1)$ requires exact Newton evaluation (`exact_offset=True`) together with an $M$-dependent cap $k_"eval" arrow.t 1$. We also evaluate `HZ-PSIS (Analytic)`, which retains midpoint quantiles $p_j = (j - 1 / 2) / M$ (evaluated at $k_"eval"$) and multiplies all $M$ exceedances uniformly by $1 + lambda ( (hat(sigma) / (1 - k_"eval")) / overline(q)_"mid" - 1 )$, so its rescaled excess mean is the convex blend $(1 - lambda) overline(q)_"mid" + lambda hat(sigma) / (1 - k_"eval")$. Because `HZ-PSIS (Analytic)` blends toward the integrated excess mean with $lambda < 1$ while `HZ-PSIS (Offset)` uses $delta^*$, the two modes differ in both total tail mass and its allocation across upper ranks (at $k = 0.8, M = 300, sigma = k u$, their mean tail weights in units of $u$ are `4.6028` vs `4.3487`).

#algorithm(title: "Hurwitz-Zeta Debiased PSIS (HZ-PSIS)")[
  *Input:* Positive importance weights $w_1, dots, w_S$; regularization scale $c_"reg" = 1.5$; evaluation cap $k_"cap" = 0.96$.
  1. Set $M = min(floor(0.2 S), floor(3 sqrt(S)))$. *If* $S < 5$ or $M < 5$: return raw weights $w$ and $khat = 0$.
  2. Sort weights stably to obtain threshold $u = w_((S - M))$ and exceedances $x_j = w_((S - M + j)) - u$ ($j = 1, dots, M$). *If* $x_M <= 0$ (constant tail or ties): return raw weights $w$ and $khat = 0$.
  3. Normalize $tilde(x)_j = x_j / x_M$, fit $(khat, tilde(sigma))$ via Zhang-Stephens with Vehtari WIP shrinkage, and set $hat(sigma) = tilde(sigma) x_M$.
  4. *If* $khat <= 0$ *or* $khat >= 1$:
     - Set $tilde(w)_((S - M + j)) = min(u + F_"GPD"^(-1)((j - 0.5) / M; khat, hat(sigma)), w_((S)))$ for $j = 1, dots, M$ (non-decreasing; ties permitted when capped), and return.
  5. *Else* ($0 < khat < 1$):
     - Compute $op("SE")(khat) = (1 + khat) / sqrt(M)$, $op("SNR") = (1 - khat) / (c_"reg" op("SE")(khat))$, $lambda = op("SNR")^2 / (1 + op("SNR")^2)$, $k_"eff" = max(0, min(khat, 1 - 0.5 op("SE")(khat)))$, and $delta_"reg" = 0.5(1 - lambda) + lambda hat(delta)_"Cheb"(k_"eff")$.
     - Set $tilde(w)_((S - M + j)) = u + F_"GPD"^(-1)((j - delta_"reg") / M; min(khat, k_"cap"), hat(sigma))$ for $j = 1, dots, M$ (uncapped default; optionally apply $min(dot, w_((S)))$ for capped ablation).
  6. *Return:* Smoothed weights $tilde(w)_1, dots, tilde(w)_S$ in original draw order and diagnostic $khat$.
]

== Algorithm 2: Composite Second-Order Heuristic vs. Re-Thresholded $khat_"std"$

Theorem 4 explains why finite-threshold $khat_"std"$ often underestimates $k$ on non-Pareto ratios, producing high false-safe rates ($PP(khat < 0.7 | k >= 0.7)$). We originally considered a shift-invariant composite diagnostic combining an unshrunk GPD moment ratio on fitted log-spacings $T_j = log(1 + (khat_"raw" / hat(sigma)_"raw") x_j)$ (for $khat_"raw" > 10^(-4)$), $khat_"GMR" = (sum T_j^2) / (2 sum T_j)$, with a nested inner-tail fit on $M_"in" = max(20, floor(M / 2))$ exceedances (when $M_"in" < M - 2$, else $Delta_"in" = 0$), yielding $khat_"2nd" = khat_"GMR" + 0.5 Delta_"in"$ and
$
  khat_"safe"(z) = khat_"GMR" + max(0, 0.5 Delta_"in") + z (1 + max(khat_"GMR", 0)) / sqrt(M).
$
Two caveats apply: (i) because $T_j$ uses parameters fitted on the same exceedances, observations are dependent (even with exact exponential transforms, $EE[m_2 / (2 m_1)] = k M / (M + 1)$), and $0.5 Delta_"in"$ does not cancel a general $C(M / S)^rho$ Hall bias; and (ii) because $khat_"GMR"$ and $Delta_"in"$ share observations, $(1 + khat_"GMR") / sqrt(M)$ does not calibrate $khat_"safe"(z)$ to a nominal confidence level.

We benchmark $khat_"safe"(z)$ against the one-sided Fisher buffer
$
  khat_"Fisher"(z) = khat_"std" + z (1 + max(khat_"std", 0)) / sqrt(M)
$ <eq:k-fisher>
across matched false-alarm rates ($S < 5$, $M < 5$, or constant tails return $0$). For fixed $S$, $khat_"Fisher"(z)$ is a continuous, strictly increasing function of $khat_"std"$, so $khat_"Fisher"(z) >= 0.7$ is the same event as $khat_"std" >= (0.7 - z / sqrt(M)) / (1 + z / sqrt(M))$ (for $z >= 0$). Sweeping $z$ therefore traces the ROC curve of standard $khat_"std"$ with a moving cutoff; @eq:k-fisher lowers false-safe rates relative to $khat_"std" >= 0.7$ only by raising false alarms. Experiment 4A is thus a comparison of re-thresholded $khat_"std"$ against our composite heuristic $khat_"safe"(z)$, showing that the composite diagnostic does not beat $khat_"std"$.

= Empirical Verification and Bayesian Benchmarks

All code and unit tests are implemented in Python (`code/python/psis_theory.py`, `run_experiments.py`, `test_psis_theory.py`; 17/17 unit tests passing, summarized in Appendix A), and figures and tables are generated from unrounded experimental CSVs in R (`code/R/analyze.R`).

== Experiment 1: Exact Oracle Laws, Sample-Maximum Clipping, and $M$-Cancellation

We simulate exact $"Pareto"(1, k)$ weights across $k in {0.30, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90}$ and $S in {100, 500, 2000, 10000, 50000, 200000}$ ($R = 2,000$ for $S <= 2,000$, $R = 1,000$ for $S in {10000, 50000}$, $R = 400$ for $S = 200,000$). @tab:exp1 compares uncapped oracle empirical bias and variance against exact Theorem 1 (@eq:exact-bias-id) and exact Beta-integrated Theorem 2 (@eq:oracle-var-exact), alongside squared-bias shares for fitted uncapped midpoint and fitted max-clipped PSIS.

#figure(
  include "../results/tables/tab1_hurwitz_verification.typ",
  caption: [Exact $"Pareto"(1, k)$ verification of Theorems 1 and 2 across $S in [500, 200000]$. Each cell reports `B / V / F` for *uncapped oracle PSIS*: empirical-to-exact bias ratio `B`, empirical-to-exact Beta-integrated variance ratio `V`, and oracle $op("Bias")^2 / op("MSE")$ `F`. The rightmost two columns compare fitted uncapped midpoint (`Fit Uncap F`) and fitted max-clipped (`Fit Cap F`) squared-bias shares from $S = 500$ to $S = 200,000$. At $k = 0.30$, oracle bias is far below Monte Carlo noise, making `B` noisy (`0.35` to `2.78`) while `V` stays near `1.00`.],
) <tab:exp1>

For $k in [0.70, 0.90]$ across $S in [500, 200000]$, uncapped oracle bias matches @eq:exact-bias-id to ratios `0.981` to `1.018`, and empirical variance matches Beta-integrated @eq:oracle-var-exact to ratios `0.927` to `1.053` (overall across $k in [0.30, 0.90]$, `V` spans `0.917` to `1.058`). Log-log slopes over $S in [500, 200000]$ at $k = 0.70, 0.80, 0.85, 0.90$ are `0.297, 0.201, 0.150, 0.100` for uncapped oracle $|op("Bias")|$ (theory $1 - k = 0.30, 0.20, 0.15, 0.10$) and `0.362, 0.325, 0.303, 0.283` for oracle `HZ-PSIS` RMSE (approaching $3 / 4 - k / 2 = 0.40, 0.35, 0.325, 0.30$). Plug-in `HZ-PSIS` increases the finite-sample RMSE slope at $k = 0.80, 0.85, 0.90$ from `0.211, 0.154, 0.103` (capped PSIS) to `0.269, 0.226, 0.140`.

@fig:exp1 b illustrates Theorem 2, Part 3: for uncapped oracle PSIS, $op("Bias")^2 / op("MSE")$ climbs toward $1$ (`0.930 -> 0.978` at $k = 0.80$; `0.989 -> 0.998` at $k = 0.90$). For max-clipped oracle PSIS, $op("Bias")^2 / op("MSE")$ stays below the Fréchet limit $F_"cap"(k)$ at $k = 0.80, 0.90$ (`0.963 < 0.976` and `0.992 < 0.994`), though at $k = 0.70, S = 200,000$ the clipped share (`0.844`) slightly exceeds the uncapped share (`0.834`), reversing the asymptotic ordering because finite-$S$ clipping variance still carries a large $M^(1 - 2k)$ correction: at $S = 200,000$, measured over leading asymptotic clipping variance (`ora_cap_var / th_cap_var_lead`) is `9.23`, `3.23`, `1.52`, `1.40`, and `1.33` for $k = 0.60, 0.70, 0.80, 0.85, 0.90$. Testing @eq:v-plug at $S = 200,000$ shows that empirical variance of fitted uncapped and fitted capped PSIS divided by $V_"oracle" + V_"plug"$ is `0.232` and `0.221` at $k = 0.80$, and `0.039` and `0.0355` at $k = 0.90$, because at finite $M = 1,341$ the midpoint sum $Q_M(khat; 1 / 2)$ truncates the $1 / (1 - khat)$ pole.

In the 20-fold $M$-cancellation sweep at $S = 10,000$ ($R = 1,200$, $M in {100, 300, 1000, 2000}$; @fig:exp1 a and @tab:exp1b), uncapped oracle bias matches the $M$-invariant leading Hurwitz law to ratios `0.955` to `1.016` across all four $k$ values, while variance matches Beta-integrated theory to ratios `0.929` to `1.072`. Crucially, `exp1_m_cancellation.csv` also records the *fitted* estimators (`emp_psis_rmse` and `emp_hz_rmse` omitted from @tab:exp1b): at $k = 0.60$, fitted `HZ-PSIS` has higher RMSE than standard PSIS at $M = 300$ (`0.0760` vs `0.0696`), $M = 1,000$ (`0.0724` vs `0.0654`), and $M = 2,000$ (`0.0632` vs `0.0621`), and at $k = 0.90, M = 2,000$ the fitted RMSE reduction is `1.44x` (`3.5214` vs `2.4487`), compared with `20.0x` for the oracle with known $k$.

#figure(
  image("../results/figures/fig1_hurwitz_bias_variance.svg", width: 100%),
  caption: [Exact $M$-cancellation and uncapped vs. max-clipped squared-bias shares on $"Pareto"(1, k)$. (a) At $S = 10,000$, uncapped oracle $|op("Bias")| / Z$ tracks the horizontal $M$-invariant prediction $|(2^k - 1) zeta(k)| S^(-(1 - k)) / Z$ across a 20x sweep of $M$, while Beta-integrated $op("SD") / Z$ declines as $M^(1 / 2 - k)$. (b) Squared-bias share $op("Bias")^2 / op("MSE")$ comparing uncapped oracle, max-clipped oracle, fitted uncapped midpoint, and fitted max-clipped PSIS.],
) <fig:exp1>

#figure(
  include "../results/tables/tab2_m_cancellation.typ",
  caption: [Twenty-fold tail-length sweep at $S = 10,000$ ($R = 1,200$) for uncapped oracle PSIS verifying $M$-cancellation in @eq:hurwitz-bias-law (`B Ratio` = empirical / leading Hurwitz bias) and Beta-integrated variance (`V Ratio`). Removing midpoint bias via finite-$M$ root `HZ-Ora` reduces oracle RMSE up to `20.0x` at $k = 0.90, M = 2,000$; for fitted `HZ-PSIS` in the same cell, the archived gain is `1.44x` (`3.5214` vs `2.4487`), while at $k = 0.60$ fitted `HZ-PSIS` worsens RMSE at $M = 300, 1,000, 2,000$.],
) <tab:exp1b>

== Experiment 2: Phase Boundary $k^*(S; epsilon)$ and One-Sided Oracle Upper-Tail Bounds

We sweep $k in [0.30, 0.94]$ (grid spacing $0.02$, linear interpolation, $R = 250$ to $600$ replicates) across $S in {100, 500, 2000, 10000, 50000, 100000}$ and $epsilon in {0.05, 0.10, 0.20}$ (@fig:exp2 a and @tab:exp2a). At $epsilon = 0.10$, theoretical uncapped oracle RMSE crossings match empirical oracle crossings within `0.0016` (max `0.00151` at $S = 100$), and `HZ-PSIS` shifts the 10% empirical RMSE crossing outward over standard capped PSIS by `+0.0225` ($S = 2,000$), `+0.0318` ($S = 10,000$), `+0.0352` ($S = 50,000$), and `+0.0371` ($S = 100,000$). At the stricter tolerance $epsilon = 0.05$, however, this frontier gain reverses for $S <= 2,000$: the `HZ-PSIS` crossing sits *below* capped PSIS by `-0.0138` ($S = 100$), `-0.0267` ($S = 500$), and `-0.0046` ($S = 2,000$), and the theory-to-simulation gap at $S = 100$ is `0.0136`.

#figure(
  image("../results/figures/fig2_phase_diagram_concentration.svg", width: 100%),
  caption: [(a) Reliability frontier $k^*(S; epsilon)$ across $epsilon in {5\%, 10\%, 20\%}$ comparing $1 - log_10(1 / epsilon) / log_10 S$, oracle RMSE root, fitted capped PSIS, and `HZ-PSIS`. (b) Theorem 3 one-sided upper-tail event $PP((Zhat_"PSIS"^"oracle" - g(u_0)) / Z > t / Z)$ at $S = 2,000, R = 5,000$ for $k in {0.70, 0.85}$ over probabilities $>= 10^(-4)$ with 95% Wilson ribbons: empirical frequencies stay below Theorem 3's bound across all 40 non-trivial test points (with 76/120 points having zero empirical exceedances and 4/120 having bound $>= 1$), contrasted with Raw IS (centered on $Z$) and Nagaev's polynomial tail.],
) <fig:exp2>

#figure(
  include "../results/tables/tab3_phase_boundary.typ",
  caption: [Critical tail index $k^*(S; 0.10)$ where relative RMSE crosses 10% (linear interpolation on a 0.02 $k$-grid, $R = 250$-$600$). Oracle theory matches empirical oracle within `0.0016` at $epsilon = 0.10$ (`0.0136` at $epsilon = 0.05, S = 100$); `HZ-PSIS` pushes the 10% crossing outward by `+0.0225` to `+0.0371` for $S >= 2,000$, while at $epsilon = 0.05$ it sits below capped PSIS for $S <= 2,000$.],
) <tab:exp2a>

@fig:exp2 b tests Theorem 3's one-sided inequalities @eq:psis-concentration and @eq:extreme-sandwich on $PP((Zhat_"PSIS"^"oracle" - g(u_0)) / Z > t / Z)$ across $k in {0.30, 0.50, 0.70, 0.85}$ at $S = 2,000, R = 5,000$ (30 thresholds per $k$, 120 grid points total). Of the 120 points, 76 have zero empirical exceedances (`emp_ora_g0_upper = 0`) and 4 have a trivial bound $>= 1$, leaving 40 non-trivial test points. Across all 40 non-trivial points, empirical frequencies fall below Theorem 3's bound (`0/40` violations), but the bound is conservative, exceeding empirical frequencies by `5.9x` to `220.3x` (and 65 of 120 upper 95% Wilson endpoints exceed the bound because $R = 5,000$ has an upper Wilson floor of $7.68 times 10^(-4)$). Note also that @fig:exp2 b plots Raw IS centered on $Z$ whereas oracle PSIS is centered on its lower conditional mean $g(u_0)$ (below $Z$ by the Hurwitz bias), and Theorem 3 does not bound the lower tail. Separately, @tab:exp2b reports empirical operating characteristics for the *two-sided* relative error $|Zhat - Z| / Z$ of the *fitted* estimators: at $k = 0.70$ and $k = 0.85$, standard fitted PSIS reduces 99.5th-percentile relative error by `5.59x` (`120.5% -> 21.6%`) and `10.10x` (`436.5% -> 43.2%`), while `HZ-PSIS` achieves `5.11x` (`23.6%`) and `10.46x` (`41.7%`).

#figure(
  include "../results/tables/tab3b_tail_quantiles.typ",
  caption: [Empirical operating characteristics for fitted-estimator two-sided relative error $|Zhat - Z| / Z$ at $S = 2,000$ ($R = 5,000$) on $"Pareto"(1, k)$. These empirical quantile ratios (`Raw / PSIS`) are distinct from Theorem 3's one-sided oracle bound in @fig:exp2 b.],
) <tab:exp2b>

== Experiment 3: Matched Ablations Across Weight Families and Self-Normalized IS

To isolate removing the sample-maximum cap, applying the Hurwitz offset, applying $k_"eval" <= 0.96$ and the outside-$(0, 1)$ fallback, analytic rescaling, and direct GPD integration, we evaluate all matched estimators across three families over $k in [0.30, 0.90]$ and $S in [500, 50000]$ (plus $S = 100,000$ for Pareto only): (i) $"Pareto"(1, k)$; (ii) Shifted Gaussian $g = Normal(0, 1)$, $p = Normal(0.5, (1 - k)^(-1))$ with $Z = 1$, $h(theta) = theta^2$ ($EE_p[theta^2] = (1 - k)^(-1) + 0.25$), and $EE_p[tanh(theta)]$; and (iii) Student-$t$ ratio $g = t_10$, $p = t_(10(1 - k))$ with $Z = 1$ and $PP_p(|theta| > 1)$. For scalar $Z$ at $k >= 0.50$, `Raw IS` RMSE values are finite-replicate summaries where population MSE is infinite; every SNIS estimator with positive weights has finite population MSE at every finite $S$.

#figure(
  image("../results/figures/fig3_hz_psis_benchmark.svg", width: 100%),
  caption: [Matched ablation study for $Zhat$ across Exact Pareto, Shifted Gaussian, and Student-$t$ at $k = 0.70$ and $k = 0.80$: Raw IS, Standard PSIS (Cap), Fitted Midpoint PSIS (Uncap), `HZ-PSIS (Offset)`, and `HZ-PSIS (Analytic)`. `HZ-PSIS` helps at $k = 0.80$-$0.90$ but hurts RMSE at $k <= 0.60$ and on `tanh`.],
) <fig:exp3>

#figure(
  include "../results/tables/tab4_hz_psis_head_to_head.typ",
  caption: [Matched ablation relative RMSE at $S = 50,000$ ($R = 400$). For scalar $Z$ at $k >= 0.50$, `Raw IS` values are finite-replicate summaries where population MSE is infinite. `GPD Mean` is the direct integrated-GPD tail mean baseline (`n/a` for SNIS). Both uncapping and Hurwitz debiasing are needed at $k = 0.80$-$0.90$, whereas `HZ-PSIS` increases RMSE in 36/39 scalar-$Z$ cells with $k <= 0.60$ and in all 28/28 `tanh` cells (see text for $k = 0.60$ and paired SEs).],
) <tab:exp3>

@fig:exp3 and @tab:exp3 summarize the matched ablations. On Exact Pareto $Z$ at $k = 0.80, S = 50,000$, standard capped PSIS has `9.36%` RMSE (`-8.29%` bias), `PSIS Uncap` gives `8.42%`, matched `PSIS Uncap (Cap0.96)` gives `8.37%`, and `HZ Cap` gives `8.47%`; `HZ-PSIS (Offset)` lowers RMSE to `6.12%` (`-3.15%` bias, `1.53x` over PSIS; at $S = 100,000, R = 250$, `1.47x` for `Offset` vs. `1.12x` for `Analytic`). At $k = 0.90, S = 50,000$, `PSIS Uncap (Cap0.96)` is `28.35%` while `HZ-PSIS (Offset)` reaches `25.07%`. On Shifted Gaussian $Z$ at $k = 0.80$ and $0.90$, `HZ-PSIS (Offset)` improves over PSIS from `5.48%` to `4.07%` (`1.35x`) and `15.94%` to `11.96%` (`1.33x`); on Student-$t$ $Z$, from `1.51%` to `1.19%` (`1.27x`) and `7.64%` to `6.01%` (`1.27x`; `HZ Analytic` `5.52%`, `1.38x`). At $S = 100,000$ on Pareto $k = 0.85$ and $0.90$, `HZ Analytic` achieves `9.74%` (`1.59x`) and `17.23%` (`1.63x` over PSIS `28.14%`). Replacing the tail sum with `GPD Mean` incurs large RMSE increases at $k = 0.80$-$0.90$ (`18.23%` and `35.76%` on Pareto; `7.81%` and `24.90%` on Gaussian; `8.14%` on Student-$t$ at $k = 0.90$).

Outside the heavy-tail regime, `HZ-PSIS` generally *hurts* RMSE. In `exp3_hz_psis_benchmark.csv`, `HZ-PSIS (Offset)` has higher scalar-$Z$ RMSE than standard PSIS in 36 of 39 cells with $k <= 0.60$, with the largest penalties at practical sample sizes: `+19%` on Student-$t$ ($k = 0.30, S = 500$), `+18%` on Student-$t$ ($k = 0.50, S = 2,000$; `HZ Analytic` `+27%`), `+15%` on Gaussian ($k = 0.50, S = 10,000$), and `+12%` on Pareto ($k = 0.60, S = 10,000$). At $S = 50,000$, $k = 0.60$ relative RMSEs (`PSIS` vs. `HZ Offset` / `HZ Analytic`) are `1.43%` vs. `1.44%` / `1.46%` (Pareto), `1.22%` vs. `1.33%` / `1.37%` (Gaussian), and `0.20%` vs. `0.19%` / `0.19%` (Student-$t$); at $k = 0.50, S = 50,000$, `HZ Offset` increases RMSE by `+4.4%` on Pareto and `+5.8%` on Student-$t$. Even at $k = 0.70, S = 50,000$, only Pareto shows a clear gain (`3.46% -> 3.23%`, paired diff `-0.00775 +/- 0.00394`), whereas Gaussian (`2.40% -> 2.34%`, diff `-0.00065 +/- 0.00086`) and Student-$t$ (`0.46% -> 0.48%`, diff `+0.00013 +/- 0.00015`) are within Monte Carlo noise.

For SNIS, shifting $h(theta)$ by a constant $C$ leaves absolute error unchanged, so $h(theta) = 2 + tanh(theta)$ has the same errors as $tanh(theta)$. Whether debiasing helps SNIS depends on how $h(theta) - EE_p[h]$ correlates with the weight tails. For $h(theta) = theta^2$ on Shifted Gaussian ($h - EE_p[h] > 0$ on both wings), `HZ-PSIS` cuts RMSE at $k = 0.80$ from `24.19%` to `18.00%` (`1.34x`) and reaches `42.81%` (`Offset`) / `42.32%` (`Analytic`) at $k = 0.90$ (vs. PSIS `48.85%`). Conversely, for $h(theta) = tanh(theta)$, opposite-signed extreme wings cause `HZ-PSIS (Offset)` to have higher RMSE than standard PSIS in all 28 of 28 $(k, S)$ cells (`HZ / PSIS` ratios `1.01` to `1.40`; e.g., `20.62% -> 28.59%` at $k = 0.80, S = 50,000$, with `HZ Analytic` at `23.28%`).

== Experiment 4A: Diagnostic Calibration and Matched-False-Alarm Comparison

We evaluate standard $khat_"std"$, `k_hat_gmr`, `k_hat_2nd`, `k_hat_safe`, and the monotonic re-thresholding $khat_"Fisher"(z)$ in @eq:k-fisher across Exact Pareto, Shifted Gaussian, and Student-$t$ ($R = 1,000$ at $S = 10,000$, plus $R = 500$ at $S = 50,000$; @fig:exp4). Because $khat_"Fisher"(z) >= 0.7$ is equivalent to a lower cutoff on $khat_"std"$, this comparison tests whether the composite heuristic `k_hat_safe` beats re-thresholded $khat_"std"$.

#figure(
  image("../results/figures/fig4_second_order_diagnostics.svg", width: 100%),
  caption: [Diagnostic evaluation at $S = 10,000$ ($R = 1,000$). (a) Expected diagnostic values showing finite-threshold downward bias on Student-$t$ and the finite-threshold sign transition on Shifted Gaussian. (b) Matched-false-alarm ROC comparison sweeping $z in [-2.0, 2.5]$: false-safe rate at $k = 0.70$ (solid) and $k = 0.80$ (dashed) versus false-alarm rate at $k = 0.50$, comparing re-thresholded $khat_"std"$ (`Fisher`) against the composite GMR/inner-tail heuristic.],
) <fig:exp4>

At $S = 10,000$, standard $khat_"std"$ is nearly unbiased on Exact Pareto (`0.500, 0.688, 0.786` at $k = 0.50, 0.70, 0.80$), displays the finite-threshold sign transition on Shifted Gaussian (`0.534` at $k = 0.50$; `0.671` with `62.3%` false-safe at $k = 0.70$; `0.743` with `31.7%` false-safe at $k = 0.80$), and exhibits downward bias on Student-$t$ (`0.604`, bias `-0.096`, `84.9%` false-safe at $k = 0.70$; `0.683`, bias `-0.117`, `57.0%` false-safe at $k = 0.80$; at $S = 50,000, k = 0.70$, $khat_"std"$ remains false-safe in `468/500 = 93.6%` of replicates due to the slow $rho = 0.2$ rate).

*Matched-false-alarm ROC comparison (@fig:exp4 b).* Although `k_hat_safe` at $z = 1.0$ lowers false-safe rates relative to unbuffered $khat_"std" >= 0.7$ (`84.9% -> 43.7%` on Student-$t$ $k = 0.70$), sweeping $z$ to match false-alarm rates (with paired bootstrap SEs over $B = 2,000$ resamples) shows a negative result for the composite heuristic: it does not beat re-thresholded $khat_"std"$ (`khat_Fisher`):
- *Calibration at $k = 0.50$, evaluation at $k = 0.70$ ($S = 10,000$):* At 1% false alarms, false-safe rates (re-thresholded $khat_"std"$ vs. composite, diff `+/-` bootstrap SE) are `55.37%` vs `65.10%` (`-9.73 +/- 4.59` pp) on Pareto, `71.68%` vs `78.47%` (`-6.79 +/- 3.98` pp) on Gaussian, and `79.10%` vs `76.93%` (`+2.17 +/- 5.34` pp) on Student-$t$ (at 0.1% false alarms, where 1 of 1,000 calibration draws flags, Gaussian interpolation crosses to `95.0%` vs `89.6%`). At 5% false alarms, they are `27.70%` vs `34.56%` (`-6.86 +/- 1.96` pp) on Pareto, `51.84%` vs `55.48%` (`-3.64 +/- 1.97` pp) on Gaussian, and `48.40%` vs `48.26%` (`+0.14 +/- 2.23` pp) on Student-$t$. At 10% false alarms, re-thresholded $khat_"std"$ is lower across all three families: `17.65%` vs `20.95%` (`-3.30 +/- 1.43` pp) on Pareto, `40.18%` vs `44.37%` (`-4.18 +/- 1.85` pp) on Gaussian, and `35.84%` vs `36.88%` (`-1.04 +/- 1.54` pp) on Student-$t$.
- *Near-boundary comparison ($k = 0.65$ to $k = 0.75$, $S = 10,000$):* At 5% false alarms, false-safe rates are `71.77%` vs `70.61%` (`+1.16 +/- 2.34` pp) on Pareto, `79.38%` vs `83.64%` (`-4.26 +/- 2.05` pp) on Gaussian, and `76.17%` vs `75.50%` (`+0.67 +/- 1.81` pp) on Student-$t$; at 10% false alarms, re-thresholded $khat_"std"$ is lower across all three families (`58.67%` vs `62.65%`, `67.44%` vs `70.98%`, and `64.10%` vs `66.30%`).

Overall, the GMR transform and nested inner-tail fit add algorithmic complexity and inflate marginal SD (`0.105` vs `0.094` on Student-$t$ $k = 0.70$) without outperforming a simple lower cutoff on $khat_"std"$ (note that the equivalent cutoff $(0.7 - z / sqrt(M)) / (1 + z / sqrt(M))$ depends on $M$ and hence $S$).

== Experiment 4B: Bayesian Benchmarks (Eight Schools LOO and Simulated Polishing)

We evaluate all matched smoothing estimators on three Bayesian benchmarks (@fig:exp5 and @tab:exp5), reporting paired standard errors for between-method RMSE differences:

1. *Rubin's Eight Schools using Standard Normalized PSIS-LOO @rubin1981estimation.* Hierarchical normal model $theta_j | mu, tau tilde.op Normal(mu, tau^2)$, $mu tilde.op Normal(0, 5^2)$, $tau tilde.op "Half-Cauchy"(0, 5)$ on the standard dataset and a high-leverage outlier stress case ($y_1 = 48, sigma_1 = 9$). Reference $"elpd"_i = log p(y_i | y_(-i))$ uses 2D Gauss-Legendre quadrature (200 by 160 grid over $(mu, arctan(tau / 5))$, within $< 10^(-12)$ of 1D quadrature), and i.i.d. draws ($r_"eff" = 1$, $R = 200$ replicates at $S = 10,000$) are sampled from this grid posterior with tail length $M = min(floor(S / 5), floor(3 sqrt(S)))$ (Stan's `loo` uses ceiling, differing by one draw).
   - On *Standard Eight Schools Total LOO* ($S = 10,000$), standard capped PSIS-LOO achieves bias `+0.0229 +/- 0.0013` and RMSE `0.0297` nats (Raw LOO `0.1266`). `HZ-PSIS (Offset)` cuts bias to `+0.0079 +/- 0.0015` and Total LOO RMSE to `0.0222` (paired diff `-0.0075 +/- 0.0007`, `1.34x` gain over PSIS-LOO), and `HZ-PSIS (Analytic)` gives `0.0226` (`1.31x`). However, no single school improves significantly: Schools 3, 4, 5, and 8 are worse by `1.9` to `2.6` paired SEs, and the `1.34x` Total LOO gain comes from eight same-sign PSIS biases adding up.
   - On *High-Leverage Eight Schools* ($EE[khat_"std"] = 1.012 > 1$ on School 1, a regime where standard PSIS diagnostics flag failure and Algorithm 1 falls back to capped PSIS whenever $khat >= 1$), standard capped PSIS-LOO incurs `+0.3951 +/- 0.0183` total bias and `0.4719` total RMSE (School 1 RMSE `0.2502`). Uncapped midpoint (`PSIS Uncap`) worsens School 1 RMSE (`0.3130`, paired diff `+0.0628 +/- 0.0155`), whereas `HZ-PSIS (Offset)` reduces School 1 RMSE (`0.1977`, diff `-0.0525 +/- 0.0070`) and Total LOO RMSE (`0.3077`, `1.53x`), and `HZ-PSIS (Analytic)` gives `0.2662` (`1.77x`).
2. *Simulated Bayesian Logistic Regression Polishing ($d = 6, N = 80$, $R = 150$ replicates at $S = 10,000$).* Simulated dataset with $Normal(0, 2.5^2 I)$ prior, polished from (a) diagonal inverse-Hessian $op("diag")(1 / H_(j j))$ and (b) under-dispersed Laplace $0.85^2 H^(-1)$ against $S_"ref" = 400,000$ defensive $t_3$ draws (MC SE `0.00148` nats). Although 200,000-draw pilot fits give $khat_"pilot" approx 0.580$ and $0.585$, asymptotic cutoff indices are $k_0 = 0.99256$ and $0.99552$. At $S = 10,000$, `HZ-PSIS (Offset)` shifts $log Zhat$ upward (`+0.01117 +/- 0.00067` nats on Diag-Hess; `+0.00768 +/- 0.00040` on $0.85^2 H^(-1)$), but *increases* RMSE on both proposals: on Diag-Hess, `HZ-PSIS (Offset)` has `0.02725` RMSE vs. `0.02377` for standard PSIS (a statistically significant increase of `+0.00348` nats, combined SE `0.00161`, 95% CI `[+0.00032, +0.00664]`; `HZ-PSIS (Analytic)` is `0.03092`, `+30%`); on $0.85^2 H^(-1)$, `0.01935` vs. `0.01795` (`+0.00140 +/- 0.00106`, CI `[-0.00069, +0.00349]`; `HZ Analytic` `0.02002`).
3. *Simulated Multilevel Radon-Style Hierarchical Student-$t_4$ Model ($J = 20, d = 22$, $R = 150$ replicates at $S = 10,000$).* Polished from a 22D Laplace proposal against $S_"ref" = 500,000$ defensive $t_4$ draws (MC SE `0.00228` nats). Although $khat_"pilot" = 0.419$, $EE_q[W^2]$ diverges asymptotically. At $S = 10,000$ ($EE[khat_"std"] = 0.486$), `HZ-PSIS (Offset)` also has higher point RMSE (`0.01188` vs. `0.01090` for standard PSIS; `HZ Analytic` `0.01196`), with difference `+0.00097` nats (conditional SE `0.00031`, combined SE `0.00066`, 95% CI `[-0.00033, +0.00227]`). Thus `HZ-PSIS` increases RMSE across all three simulated polishing benchmarks at $S = 10,000$.

#figure(
  image("../results/figures/fig5_real_bayesian.svg", width: 100%),
  caption: [Bayesian validation at $S = 10,000$ across Rubin's Eight Schools (standard normalized PSIS-LOO, $R = 200$) and three simulated marginal-likelihood polishing benchmarks ($R = 150$: Logistic Regression $d = 6$ and Radon-style $t_4$ model $d = 22$).],
) <fig:exp5>

#figure(
  include "../results/tables/tab5_real_bayesian.typ",
  caption: [Bayesian benchmark RMSE summary at $S = 10,000$ (units: nats; $R = 200$ for Eight Schools, $R = 150$ for polishing). The `HZ-PSIS (SE)` column reports the paired RMSE difference `HZ (Off) - PSIS (Cap)` and its standard error (conditional replicate SE for Eight Schools; unconditional combined SE propagating MC reference uncertainty for LogReg and Radon). `HZ-PSIS` worsens RMSE on all three polishing benchmarks (significantly on `LogReg Diag-Hess`).],
) <tab:exp5>

= Discussion and Limitations

Our theoretical and empirical results separate where Hurwitz-zeta debiasing helps from where it hurts.

In light- and moderate-tail settings ($k <= 0.60$), midpoint bias is small compared with variance. `HZ-PSIS (Offset)` increases scalar-$Z$ RMSE relative to standard PSIS in 36 of 39 archived cells with $k <= 0.60$ (by `10%` to `19%` at $S <= 10,000$, and `4.4%` to `5.8%` at $k = 0.50, S = 50,000$), and raises RMSE on all three simulated Bayesian polishing benchmarks at $S = 10,000$ (significantly on `LogReg Diag-Hess`: `+0.00348 +/- 0.00161` nats). Similarly, for self-normalized integrands with sign cancellation (`tanh`), `HZ-PSIS (Offset)` increases RMSE in all 28 of 28 $(k, S)$ cells (`HZ / PSIS` ratios `1.01` to `1.40`).

In heavy-tail settings ($k >= 0.80$), combining uncapping with SE-regularized Hurwitz debiasing improves scalar-$Z$ RMSE across all three synthetic families by `1.19x` to `1.53x` at $S = 50,000$ (up to `1.63x` on Pareto at $S = 100,000$) and improves Eight Schools Total LOO RMSE by `1.34x` to `1.77x` (though on Standard Eight Schools no single school improves significantly, and on High-Leverage Eight Schools $EE[khat] > 1$ triggers Algorithm 1's fallback). Even here, gains are regime-dependent: at $k = 0.70, S = 50,000$, Gaussian and Student-$t$ differences lie within noise, and at $epsilon = 0.05$ the empirical RMSE frontier reverses for $S <= 2,000$. Consequently, we restrict any recommendation of `HZ-PSIS` to heavy-tailed scalar-$Z$ targets ($khat >= 0.75$) and positive-correlated LOO sums; an adaptive rule conditional on $khat$ remains unstudied.

For tail diagnostics, the Fisher buffer $khat_"std" + z (1 + max(khat_"std", 0)) / sqrt(M)$ is a monotonic re-thresholding of $khat_"std"$, and Experiment 4A shows that our composite GMR/inner-tail heuristic does not beat a simple lower cutoff on $khat_"std"$ (whose equivalent threshold depends on $M$ and $S$).

Four limitations remain. First, Theorems 1 through 3 apply to uncapped oracle PSIS on Pareto weights (with Theorem 2, Part 3 extending variance to clipped oracle PSIS); proving finite-sample bounds for plug-in Zhang-Stephens estimation under general second-order regular variation remains open. Second, Algorithm 1's default uses a degree-10 Chebyshev polynomial and fixed $k_"eval" <= 0.96$ cap; asymptotic debiasing across all $k in (0, 1)$ requires exact Newton evaluation and $k_"eval" arrow.t 1$. Third, neither Hurwitz debiasing nor weight smoothing rescues proposals with $k >= 1$ or slow second-order decay, where proposal adaptation @paananen2021implicitly, truncated IS @ionides2008truncated, or refitting is needed. Fourth, finite-threshold pilot fits $khat_"pilot"$ can underestimate asymptotic tail indices $k_0$ in high dimensions, confirming that $khat$ is a local finite-sample diagnostic rather than a proof of moment finiteness.

= Conclusion

We analyzed uncapped oracle PSIS, sample-maximum-clipped PSIS, and Hurwitz-debiased PSIS. On Pareto weights, uncapped oracle midpoint PSIS has an $M$-invariant negative Hurwitz-zeta bias $a (2^k - 1) zeta(k) S^(-(1 - k))$ and Beta-integrated variance scaling as $Theta(S^(2k - 2) M^(1 - 2k))$ for $k in (1 / 2, 1)$ ($log(S / M) / S$ at $k = 1 / 2$), while sample-maximum clipping adds a $Theta(S^(2k - 2))$ Fréchet variance that keeps the clipped squared-bias share below $1$. A near-pole expansion sharpens Vehtari et al.'s truncated-Pareto frontier, and conditional Bernstein, rank-$(M + 1)$ Chernoff, and order-statistic bounds give a one-sided upper-tail bound around $g(u_0)$ (verified on 40 non-trivial test points, with bounds 5.9x-220.3x above empirical frequencies). Specializing Drees, Ferreira, and de Haan (2004) to Hall's class gives the signed GPD-MLE bias factor. Empirically, `HZ-PSIS` improves heavy-tailed scalar-$Z$ ($k >= 0.80$) and Eight Schools Total LOO RMSE, but worsens RMSE for $k <= 0.60$, sign-changing `tanh` targets, and all three simulated polishing benchmarks at $S = 10,000$; meanwhile, Experiment 4A shows that our composite second-order diagnostic does not outperform a simple monotonic re-thresholding of $khat_"std"$.

#heading(numbering: none)[Appendix A: Unit Tests and Code Provenance]

The Python implementation (`code/python/psis_theory.py`, `run_experiments.py`, `test_psis_theory.py`) passes 17/17 unit tests covering Rényi spacing-moment oracle variance (`2.589125` at $S = 2, M = 1, k = 0.75$ and `283.7771` / `2983.36` at $S = 3, M = 1, k = 0.99, 0.999$), Law of Total Variance at $n = 1$ ($S = 200,000, M = 199,998, k = 0.002$), small-$k$ Gamma lower bound ($k = 10^(-11)$), Fréchet clipping variance and $k <= 1 / 2$ zero share limit, log-shape frontier bracketing ($epsilon = 10^(-30)$), shifted-Pareto translation invariance, $10^(plus.minus 18)$ scale equivariance, standard normalized PSIS-LOO, oracle concentration events including $n = 0$, continuous endpoint limits, JSON serialization, and edge-case handling.

#heading(numbering: none)[AI Assistance Disclosure]
This work was developed with research, implementation, and drafting assistance from Gemini 4 Neon and Gemini 4 Hydrogen.
